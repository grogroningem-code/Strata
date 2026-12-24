// engine/src/nemochonk/nc_tq_device.cuh - TQ2_T device helpers, activation quantizers, warp dot and
// batched (decode) MoE kernels; included only by nc_tq_kernels.cu.
#pragma once

#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"
#include "src/kernels/cuda/tq_lut_i8.cuh"

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ float tq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ __nv_bfloat16 tq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned short raw;
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        raw = (unsigned short)((bits >> 16) | 0x0040u);
    } else {
        unsigned int lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        raw = (unsigned short)(bits >> 16);
    }
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float tq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = tq_bf16_to_f32(tq_f32_to_bf16(c));
    return (c > 0.0f) ? tq_bf16_to_f32(tq_f32_to_bf16(c * c)) : 0.0f;
}

__device__ __forceinline__ float tq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int tq_warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float tq_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// Normalized 128-point Sylvester-Walsh-Hadamard transform within one warp:
// lane l holds values at offsets 32*k + l (k = 0..3) of the 128-element block.
__device__ __forceinline__ void tq_fwht128_warp(float (&v)[4], int lane) {
    #pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], st);
            v[k] = (lane & st) ? (o - v[k]) : (v[k] + o);
        }
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v[0] = (a0 + a2) * kInvSqrt128;
    v[1] = (a1 + a3) * kInvSqrt128;
    v[2] = (a0 - a2) * kInvSqrt128;
    v[3] = (a1 - a3) * kInvSqrt128;
}

__device__ __forceinline__ void tq_store_q8_block_32(float v, int blk, int lane,
                                                     uint8_t* act_img, int K, size_t dsz) {
    const bool any_bad = (tq_warp_sum_i32(!isfinite(v) ? 1 : 0) != 0);
    const float amax = tq_warp_max(fabsf(v));
    const bool live = !any_bad && amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = live ? fminf(127.0f, fmaxf(-127.0f, v * id)) : 0.0f;
    const int q = live ? __float2int_rn(r) : 0;
    const int sq = tq_warp_sum_i32(q);
    reinterpret_cast<int8_t*>(act_img)[(blk << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(act_img + K)[blk] = d;
        reinterpret_cast<float*>(act_img + K + dsz)[blk] = d * (float)sq;
    }
}

__device__ __forceinline__ uint32_t tq_warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (o > v) v = o;
    }
    return v;
}

// Rotated Q8_1 block writer: one scale over all 128 values, stored identically in all four
// 32-element sub-blocks. Abs-bit max catches NaN and Inf in the same reduction; the four
// per-32 int8 sums (|sum| <= 4064) are biased by +128 and packed two per uint32 so 32-lane
// addition never carries across bit 16 (3 warp reductions = 15 shuffles instead of 60).
__device__ __forceinline__ void tq_store_q8_block_128(const float (&v)[4], int qblk0, int lane,
                                                      uint8_t* act_img, int K, size_t dsz) {
    uint32_t ab = __float_as_uint(v[0]) & 0x7FFFFFFFu;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        const uint32_t bk = __float_as_uint(v[k]) & 0x7FFFFFFFu;
        if (bk > ab) ab = bk;
    }
    ab = tq_warp_max_u32(ab);
    const float amax = __uint_as_float(ab);
    const bool live = (ab < 0x7F800000u) && (amax >= 1e-30f);
    const float id = live ? (127.0f / amax) : 0.0f;

    int q[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float r = live ? fminf(127.0f, fmaxf(-127.0f, v[k] * id)) : 0.0f;
        q[k] = live ? __float2int_rn(r) : 0;
        reinterpret_cast<int8_t*>(act_img)[((qblk0 + k) << 5) + lane] = (int8_t)q[k];
    }
    const uint32_t p01 = (uint32_t)(q[0] + 128) | ((uint32_t)(q[1] + 128) << 16);
    const uint32_t p23 = (uint32_t)(q[2] + 128) | ((uint32_t)(q[3] + 128) << 16);
    const uint32_t s01 = (uint32_t)tq_warp_sum_i32((int)p01);
    const uint32_t s23 = (uint32_t)tq_warp_sum_i32((int)p23);
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        const int sq0 = (int)(s01 & 0xFFFFu) - 4096;
        const int sq1 = (int)(s01 >> 16) - 4096;
        const int sq2 = (int)(s23 & 0xFFFFu) - 4096;
        const int sq3 = (int)(s23 >> 16) - 4096;
        float* dp = reinterpret_cast<float*>(act_img + K) + qblk0;
        float* sp = reinterpret_cast<float*>(act_img + K + dsz) + qblk0;
        *reinterpret_cast<float4*>(dp) = make_float4(d, d, d, d);
        *reinterpret_cast<float4*>(sp) = make_float4(d * (float)sq0, d * (float)sq1, d * (float)sq2, d * (float)sq3);
    }
}

template <bool Smem, typename T>
__device__ __forceinline__ T tq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

// ============================================================================
// 1. Optional Prism Hadamard-128 + Q8_1 quantization of BF16 activations
//    1 warp per 128-element block (4 warps/CTA).
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_tq_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                           uint8_t* __restrict__ act_img,
                           int M, int K, size_t col_bytes, size_t dsz,
                           bool had_rotate,
                           const float* __restrict__ signs) {
    const int nblk128 = K >> 7;
    const int blk128_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk128_idx >= M * nblk128) return;

    const int t = blk128_idx / nblk128;
    const int b128 = blk128_idx - t * nblk128;
    const int c0 = b128 << 7;
    const __nv_bfloat16* row = x + (int64_t)t * K + c0;

    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = tq_bf16_to_f32(row[(k << 5) + lane]);
    }
    if (had_rotate) {
        if (signs != nullptr) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] *= __ldg(signs + c0 + (k << 5) + lane);
            }
        }
        tq_fwht128_warp(v, lane);
    }

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    const int qblk0 = b128 << 2;
    if (had_rotate) {
        tq_store_q8_block_128(v, qblk0, lane, xc, K, dsz);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tq_store_q8_block_32(v[k], qblk0 + k, lane, xc, K, dsz);
        }
    }
}

__global__ void __launch_bounds__(128, 8)
k_tq_gather_act_img(const uint8_t* __restrict__ src_img,
                    const int32_t* __restrict__ tok_ids,
                    uint8_t* __restrict__ dst_img,
                    int n_tasks, size_t col_bytes) {
    const size_t n16 = col_bytes >> 4;
    for (int task = blockIdx.y; task < n_tasks; task += gridDim.y) {
        const int tok = tok_ids[task];
        const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
        uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
            dst[i] = __ldg(src + i);
        }
    }
}

// ============================================================================
// 2. Core Warp Row-Dot Primitive for TQ2_T / TQK6 / TQK7 (KB in {6, 7, 8}, 2 + 4*KB B / 128w)
//    4 blocks per warp-iteration (8 lanes per 128-weight block, 16 weights/lane).
//    KB==8 stays byte-identical to original TQ2_T. KB in {6,7} loads only in-bounds 2-byte-aligned
//    uint16_t payload halfwords (12 for KB=6, 14 for KB=7) and shuffles 3 halfwords per lane.
// ============================================================================
template <int KB>
__device__ __forceinline__ void tq_decode_4x4(const uint8_t* blk, int l, int prev_lane, bool active,
                                              const uint16_t* __restrict__ s_lut, float& dw, int (&wq)[4]) {
    if constexpr (KB == 8) {
        uint32_t w01 = 0u, w23 = 0u;
        dw = 0.0f;
        if (active) {
            const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
            dw = __half2float(__ushort_as_half(dh)) * TQ_LUT_I8_SCALE;
            const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 2);
            w01 = (uint32_t)__ldg(qs16 + 2 * l + 0);
            w23 = (uint32_t)__ldg(qs16 + 2 * l + 1);
        }
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, w23 >> 8, prev_lane);
        if (!active) return;

        uint32_t st[4];
        st[0] = ((prev << 8) | (w01 & 0xFFu)) & 0x7FFFu;
        st[1] = __byte_perm(w01, 0u,  0x2201u) & 0x7FFFu;
        st[2] = __byte_perm(w01, w23, 0x2214u) & 0x7FFFu;
        st[3] = __byte_perm(w23, 0u,  0x2201u) & 0x7FFFu;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = st[i] * 0x9e3779b1u;
            wq[i] = (int)((uint32_t)s_lut[x >> 21] | ((uint32_t)s_lut[(x >> 10) & 2047u] << 16));
        }
    } else {
        constexpr int NH = 2 * KB;  // 12 halfwords for KB=6 (24 B), 14 halfwords for KB=7 (28 B)
        uint32_t u01 = 0u;
        dw = 0.0f;
        if (active) {
            const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
            dw = __half2float(__ushort_as_half(dh)) * TQ_LUT_I8_SCALE;
            const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 2);
            const uint32_t u0 = (uint32_t)__ldg(qs16 + l);
            const uint32_t u1 = (l < NH - 8) ? (uint32_t)__ldg(qs16 + 8 + l) : 0u;
            u01 = u0 | (u1 << 16);
        }
        const int off_lo = (28 - 4 * l) * KB;
        const int h0 = off_lo >> 4;
        const int h1 = (h0 + 1 < NH) ? (h0 + 1) : (h0 + 1 - NH);
        const int h2 = (h0 + 2 < NH) ? (h0 + 2) : (h0 + 2 - NH);
        const int base_lane = prev_lane & ~7;
        const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, u01, base_lane | (h0 & 7));
        const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, u01, base_lane | (h1 & 7));
        const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, u01, base_lane | (h2 & 7));
        if (!active) return;

        const uint64_t w0 = (h0 < 8) ? (p0 & 0xFFFFu) : (p0 >> 16);
        const uint64_t w1 = (h1 < 8) ? (p1 & 0xFFFFu) : (p1 >> 16);
        const uint64_t w2 = (h2 < 8) ? (p2 & 0xFFFFu) : (p2 >> 16);
        const uint64_t bits48 = w0 | (w1 << 16) | (w2 << 32);
        const int sh0 = off_lo - (h0 << 4);

        uint32_t st[4];
        st[3] = (uint32_t)(bits48 >> (sh0 + 0 * KB)) & 0x7FFFu;
        st[2] = (uint32_t)(bits48 >> (sh0 + 1 * KB)) & 0x7FFFu;
        st[1] = (uint32_t)(bits48 >> (sh0 + 2 * KB)) & 0x7FFFu;
        st[0] = (uint32_t)(bits48 >> (sh0 + 3 * KB)) & 0x7FFFu;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = st[i] * 0x9e3779b1u;
            wq[i] = (int)((uint32_t)s_lut[x >> 21] | ((uint32_t)s_lut[(x >> 10) & 2047u] << 16));
        }
    }
}

template <bool Smem>
__device__ __forceinline__ int tq_block_sum(const int (&wq)[4], float dw,
                                            const uint8_t* xc, int K, int q8_off, int qblk, float& scale) {
    const int4 qa = tq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + q8_off));
    const float da = tq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K) + qblk);
    int sumi = 0;
    sumi = STRATA_DP4A(wq[0], qa.x, sumi);
    sumi = STRATA_DP4A(wq[1], qa.y, sumi);
    sumi = STRATA_DP4A(wq[2], qa.z, sumi);
    sumi = STRATA_DP4A(wq[3], qa.w, sumi);
    scale = dw * da;
    return sumi;
}

template <bool Smem>
__device__ __forceinline__ float tq_block_term(const int (&wq)[4], float dw,
                                               const uint8_t* xc, int K, int q8_off, int qblk) {
    float scale;
    const int sumi = tq_block_sum<Smem>(wq, dw, xc, K, q8_off, qblk, scale);
    return scale * (float)sumi;
}

template <int KB, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_tq(const uint8_t* const (&wr)[R],
                                            int K,
                                            const uint16_t* __restrict__ s_lut,
                                            const uint8_t* __restrict__ xb,
                                            size_t cs,
                                            int nc,
                                            int lane,
                                            float (&acc)[R][NC]) {
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int nblk      = K >> 7;
    const int nblk_full = nblk & ~3;
    const int rem       = nblk & 3;
    const int b_lane    = lane >> 3;
    const int l         = lane & 7;
    const int prev_lane = (lane & ~7) | ((l + 7) & 7);

    #pragma unroll 1
    for (int b0 = 0; b0 < nblk_full; b0 += 4) {
        const int b      = b0 + b_lane;
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float dw;
            int wq[4];
            tq_decode_4x4<KB>(wr[r] + (size_t)b * BLK_BYTES, l, prev_lane, true, s_lut, dw, wq);
            if constexpr (NC == 1) {
                acc[r][0] += tq_block_term<Smem>(wq, dw, xb, K, q8_off, qblk);
            } else {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) acc[r][j] += tq_block_term<Smem>(wq, dw, xb + (size_t)j * cs, K, q8_off, qblk);
                }
            }
        }
    }

    // When R == 2 and rem == 2 (Nano w1 L=768, nblk=6), pack row 0 on lanes 0..15 and row 1 on
    // lanes 16..31 so all 32 lanes work in 1 pass, then shuffle row 1 back for bit-identical sum order.
    if constexpr (R == 2) {
        if (rem == 2) {
            const int b      = nblk_full + (b_lane & 1);
            const int qblk   = (b << 2) + (l >> 1);
            const int q8_off = (b << 7) + (l << 4);
            const uint8_t* blk = ((b_lane < 2) ? wr[0] : wr[1]) + (size_t)b * BLK_BYTES;
            float dw;
            int wq[4];
            tq_decode_4x4<KB>(blk, l, prev_lane, true, s_lut, dw, wq);
            // Hand over scale and integer sum separately: shuffling the product would round it before the add,
            // while the 4-block loop above fuses multiply and add (last-digit differences on real GPUs).
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (NC == 1 || j < nc) {
                    float s0;
                    const int   i0 = tq_block_sum<Smem>(wq, dw, xb + (size_t)j * cs, K, q8_off, qblk, s0);
                    const float s1 = __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                    const int   i1 = __shfl_xor_sync(0xFFFFFFFFu, i0, 16);
                    if (b_lane < 2) { acc[0][j] += s0 * (float)i0; acc[1][j] += s1 * (float)i1; }
                }
            }
            return;
        }
    }

    if (rem > 0) {
        const int b = nblk_full + b_lane;
        const bool active = (b < nblk);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float dw;
            int wq[4];
            tq_decode_4x4<KB>(active ? (wr[r] + (size_t)b * BLK_BYTES) : nullptr, l, prev_lane, active, s_lut, dw, wq);
            if (active) {
                if constexpr (NC == 1) {
                    acc[r][0] += tq_block_term<Smem>(wq, dw, xb, K, q8_off, qblk);
                } else {
                    #pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        if (j < nc) acc[r][j] += tq_block_term<Smem>(wq, dw, xb + (size_t)j * cs, K, q8_off, qblk);
                    }
                }
            }
        }
    }
}

// Fast bit-exact R=2 single-token warp dot:
// - Issues weight loads for BOTH rows together before __shfl_sync and s_lut lookups (2x MLP).
// - Loads activation int4 qa and float da ONCE per 4-block step and reuses them across both rows.
// - Preserves exact per-lane b0 = 0, 4, 8, ... FMA order and rem==2 packed 16-lane handoff.
template <int KB>
__device__ __forceinline__ void tq_decode_4x4_pair(const uint8_t* blk0, const uint8_t* blk1,
                                                   int l, int prev_lane, bool active,
                                                   const uint16_t* __restrict__ s_lut,
                                                   float (&dw)[2], int (&wq)[2][4]) {
    if constexpr (KB == 8) {
        uint32_t w01_0 = 0u, w23_0 = 0u, w01_1 = 0u, w23_1 = 0u;
        dw[0] = 0.0f;
        dw[1] = 0.0f;
        if (active) {
            const uint16_t dh0 = __ldg(reinterpret_cast<const uint16_t*>(blk0));
            const uint16_t dh1 = __ldg(reinterpret_cast<const uint16_t*>(blk1));
            const uint16_t* qs0 = reinterpret_cast<const uint16_t*>(blk0 + 2);
            const uint16_t* qs1 = reinterpret_cast<const uint16_t*>(blk1 + 2);
            w01_0 = (uint32_t)__ldg(qs0 + 2 * l + 0);
            w23_0 = (uint32_t)__ldg(qs0 + 2 * l + 1);
            w01_1 = (uint32_t)__ldg(qs1 + 2 * l + 0);
            w23_1 = (uint32_t)__ldg(qs1 + 2 * l + 1);
            dw[0] = __half2float(__ushort_as_half(dh0)) * TQ_LUT_I8_SCALE;
            dw[1] = __half2float(__ushort_as_half(dh1)) * TQ_LUT_I8_SCALE;
        }
        const uint32_t prev0 = __shfl_sync(0xFFFFFFFFu, w23_0 >> 8, prev_lane);
        const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, w23_1 >> 8, prev_lane);
        if (!active) return;

        uint32_t st0[4], st1[4];
        st0[0] = ((prev0 << 8) | (w01_0 & 0xFFu)) & 0x7FFFu;
        st0[1] = __byte_perm(w01_0, 0u,    0x2201u) & 0x7FFFu;
        st0[2] = __byte_perm(w01_0, w23_0, 0x2214u) & 0x7FFFu;
        st0[3] = __byte_perm(w23_0, 0u,    0x2201u) & 0x7FFFu;

        st1[0] = ((prev1 << 8) | (w01_1 & 0xFFu)) & 0x7FFFu;
        st1[1] = __byte_perm(w01_1, 0u,    0x2201u) & 0x7FFFu;
        st1[2] = __byte_perm(w01_1, w23_1, 0x2214u) & 0x7FFFu;
        st1[3] = __byte_perm(w23_1, 0u,    0x2201u) & 0x7FFFu;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x0 = st0[i] * 0x9e3779b1u;
            wq[0][i] = (int)((uint32_t)s_lut[x0 >> 21] | ((uint32_t)s_lut[(x0 >> 10) & 2047u] << 16));
            const uint32_t x1 = st1[i] * 0x9e3779b1u;
            wq[1][i] = (int)((uint32_t)s_lut[x1 >> 21] | ((uint32_t)s_lut[(x1 >> 10) & 2047u] << 16));
        }
    } else {
        constexpr int NH = 2 * KB;
        uint32_t u01_0 = 0u, u01_1 = 0u;
        dw[0] = 0.0f;
        dw[1] = 0.0f;
        if (active) {
            const uint16_t dh0 = __ldg(reinterpret_cast<const uint16_t*>(blk0));
            const uint16_t dh1 = __ldg(reinterpret_cast<const uint16_t*>(blk1));
            const uint16_t* qs0 = reinterpret_cast<const uint16_t*>(blk0 + 2);
            const uint16_t* qs1 = reinterpret_cast<const uint16_t*>(blk1 + 2);
            const uint32_t u0_0 = (uint32_t)__ldg(qs0 + l);
            const uint32_t u1_0 = (l < NH - 8) ? (uint32_t)__ldg(qs0 + 8 + l) : 0u;
            const uint32_t u0_1 = (uint32_t)__ldg(qs1 + l);
            const uint32_t u1_1 = (l < NH - 8) ? (uint32_t)__ldg(qs1 + 8 + l) : 0u;
            u01_0 = u0_0 | (u1_0 << 16);
            u01_1 = u0_1 | (u1_1 << 16);
            dw[0] = __half2float(__ushort_as_half(dh0)) * TQ_LUT_I8_SCALE;
            dw[1] = __half2float(__ushort_as_half(dh1)) * TQ_LUT_I8_SCALE;
        }
        const int off_lo = (28 - 4 * l) * KB;
        const int h0 = off_lo >> 4;
        const int h1 = (h0 + 1 < NH) ? (h0 + 1) : (h0 + 1 - NH);
        const int h2 = (h0 + 2 < NH) ? (h0 + 2) : (h0 + 2 - NH);
        const int base_lane = prev_lane & ~7;
        const uint32_t p0_0 = __shfl_sync(0xFFFFFFFFu, u01_0, base_lane | (h0 & 7));
        const uint32_t p1_0 = __shfl_sync(0xFFFFFFFFu, u01_0, base_lane | (h1 & 7));
        const uint32_t p2_0 = __shfl_sync(0xFFFFFFFFu, u01_0, base_lane | (h2 & 7));
        const uint32_t p0_1 = __shfl_sync(0xFFFFFFFFu, u01_1, base_lane | (h0 & 7));
        const uint32_t p1_1 = __shfl_sync(0xFFFFFFFFu, u01_1, base_lane | (h1 & 7));
        const uint32_t p2_1 = __shfl_sync(0xFFFFFFFFu, u01_1, base_lane | (h2 & 7));
        if (!active) return;

        const uint64_t b48_0 =
            ((uint64_t)((h0 < 8) ? (p0_0 & 0xFFFFu) : (p0_0 >> 16))) |
            ((uint64_t)((h1 < 8) ? (p1_0 & 0xFFFFu) : (p1_0 >> 16)) << 16) |
            ((uint64_t)((h2 < 8) ? (p2_0 & 0xFFFFu) : (p2_0 >> 16)) << 32);
        const uint64_t b48_1 =
            ((uint64_t)((h0 < 8) ? (p0_1 & 0xFFFFu) : (p0_1 >> 16))) |
            ((uint64_t)((h1 < 8) ? (p1_1 & 0xFFFFu) : (p1_1 >> 16)) << 16) |
            ((uint64_t)((h2 < 8) ? (p2_1 & 0xFFFFu) : (p2_1 >> 16)) << 32);
        const int sh0 = off_lo - (h0 << 4);

        uint32_t st0[4], st1[4];
        st0[3] = (uint32_t)(b48_0 >> (sh0 + 0 * KB)) & 0x7FFFu;
        st0[2] = (uint32_t)(b48_0 >> (sh0 + 1 * KB)) & 0x7FFFu;
        st0[1] = (uint32_t)(b48_0 >> (sh0 + 2 * KB)) & 0x7FFFu;
        st0[0] = (uint32_t)(b48_0 >> (sh0 + 3 * KB)) & 0x7FFFu;

        st1[3] = (uint32_t)(b48_1 >> (sh0 + 0 * KB)) & 0x7FFFu;
        st1[2] = (uint32_t)(b48_1 >> (sh0 + 1 * KB)) & 0x7FFFu;
        st1[1] = (uint32_t)(b48_1 >> (sh0 + 2 * KB)) & 0x7FFFu;
        st1[0] = (uint32_t)(b48_1 >> (sh0 + 3 * KB)) & 0x7FFFu;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x0 = st0[i] * 0x9e3779b1u;
            wq[0][i] = (int)((uint32_t)s_lut[x0 >> 21] | ((uint32_t)s_lut[(x0 >> 10) & 2047u] << 16));
            const uint32_t x1 = st1[i] * 0x9e3779b1u;
            wq[1][i] = (int)((uint32_t)s_lut[x1 >> 21] | ((uint32_t)s_lut[(x1 >> 10) & 2047u] << 16));
        }
    }
}

template <int KB>
__device__ __forceinline__ void warp_dot_tq_r2_fast(const uint8_t* w0, const uint8_t* w1,
                                                    int K,
                                                    const uint16_t* __restrict__ s_lut,
                                                    const uint8_t* __restrict__ xb,
                                                    int lane,
                                                    float (&acc)[2]) {
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int nblk      = K >> 7;
    const int nblk_full = nblk & ~3;
    const int rem       = nblk & 3;
    const int b_lane    = lane >> 3;
    const int l         = lane & 7;
    const int prev_lane = (lane & ~7) | ((l + 7) & 7);

    #pragma unroll 1
    for (int b0 = 0; b0 < nblk_full; b0 += 4) {
        const int b      = b0 + b_lane;
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const int4  qa   = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
        const float da   = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
        const size_t off = (size_t)b * BLK_BYTES;

        float dw[2];
        int wq[2][4];
        tq_decode_4x4_pair<KB>(w0 + off, w1 + off, l, prev_lane, true, s_lut, dw, wq);

        int s0 = 0, s1 = 0;
        s0 = STRATA_DP4A(wq[0][0], qa.x, s0);
        s1 = STRATA_DP4A(wq[1][0], qa.x, s1);
        s0 = STRATA_DP4A(wq[0][1], qa.y, s0);
        s1 = STRATA_DP4A(wq[1][1], qa.y, s1);
        s0 = STRATA_DP4A(wq[0][2], qa.z, s0);
        s1 = STRATA_DP4A(wq[1][2], qa.z, s1);
        s0 = STRATA_DP4A(wq[0][3], qa.w, s0);
        s1 = STRATA_DP4A(wq[1][3], qa.w, s1);
        acc[0] += (dw[0] * da) * (float)s0;
        acc[1] += (dw[1] * da) * (float)s1;
    }

    if (rem == 2) {
        const int b      = nblk_full + (b_lane & 1);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const uint8_t* blk = ((b_lane < 2) ? w0 : w1) + (size_t)b * BLK_BYTES;
        float dw;
        int wq[4];
        tq_decode_4x4<KB>(blk, l, prev_lane, true, s_lut, dw, wq);
        float s0;
        const int   i0 = tq_block_sum<false>(wq, dw, xb, K, q8_off, qblk, s0);
        const float s1 = __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
        const int   i1 = __shfl_xor_sync(0xFFFFFFFFu, i0, 16);
        if (b_lane < 2) { acc[0] += s0 * (float)i0; acc[1] += s1 * (float)i1; }
        return;
    }

    if (rem > 0) {
        const int b = nblk_full + b_lane;
        const bool active = (b < nblk);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const size_t off = (size_t)b * BLK_BYTES;
        float dw[2];
        int wq[2][4];
        tq_decode_4x4_pair<KB>(active ? (w0 + off) : nullptr, active ? (w1 + off) : nullptr,
                               l, prev_lane, active, s_lut, dw, wq);
        if (active) {
            const int4  qa = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
            const float da = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
            int s0 = 0, s1 = 0;
            s0 = STRATA_DP4A(wq[0][0], qa.x, s0);
            s1 = STRATA_DP4A(wq[1][0], qa.x, s1);
            s0 = STRATA_DP4A(wq[0][1], qa.y, s0);
            s1 = STRATA_DP4A(wq[1][1], qa.y, s1);
            s0 = STRATA_DP4A(wq[0][2], qa.z, s0);
            s1 = STRATA_DP4A(wq[1][2], qa.z, s1);
            s0 = STRATA_DP4A(wq[0][3], qa.w, s0);
            s1 = STRATA_DP4A(wq[1][3], qa.w, s1);
            acc[0] += (dw[0] * da) * (float)s0;
            acc[1] += (dw[1] * da) * (float)s1;
        }
    }
}

#if !defined(STRATA_USE_HIP)
// Compiler barrier keeping texture fetches scheduled ahead of shared-memory LUT loads.
__device__ __forceinline__ void tq_tex_fence() {
    asm volatile("" ::: "memory");
}

// Extract 4x 15-bit trellis states + block scales for R rows in parallel (KB in {6, 7, 8}).
template <int KB, int R>
__device__ __forceinline__ void tq_extract_st_rows(const uint8_t* const (&blk)[R],
                                                   int l,
                                                   int prev_lane,
                                                   bool active,
                                                   float (&dw)[R],
                                                   uint32_t (&st)[R][4]) {
    if constexpr (KB == 8) {
        uint32_t w01[R], w23[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            w01[r] = 0u;
            w23[r] = 0u;
            dw[r]  = 0.0f;
        }
        if (active) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk[r]));
                const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk[r] + 2);
                w01[r] = (uint32_t)__ldg(qs + 2 * l + 0);
                w23[r] = (uint32_t)__ldg(qs + 2 * l + 1);
                dw[r]  = __half2float(__ushort_as_half(dh)) * TQ_LUT_I8_SCALE;
            }
        }
        uint32_t pv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            pv[r] = __shfl_sync(0xFFFFFFFFu, w23[r] >> 8, prev_lane);
        }
        if (!active) return;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            st[r][0] = ((pv[r] << 8) | (w01[r] & 0xFFu)) & 0x7FFFu;
            st[r][1] = __byte_perm(w01[r], 0u,     0x2201u) & 0x7FFFu;
            st[r][2] = __byte_perm(w01[r], w23[r], 0x2214u) & 0x7FFFu;
            st[r][3] = __byte_perm(w23[r], 0u,     0x2201u) & 0x7FFFu;
        }
    } else {
        constexpr int NH = 2 * KB;
        uint32_t u01[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            u01[r] = 0u;
            dw[r]  = 0.0f;
        }
        if (active) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk[r]));
                const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk[r] + 2);
                const uint32_t u0 = (uint32_t)__ldg(qs + l);
                const uint32_t u1 = (l < NH - 8) ? (uint32_t)__ldg(qs + 8 + l) : 0u;
                u01[r] = u0 | (u1 << 16);
                dw[r]  = __half2float(__ushort_as_half(dh)) * TQ_LUT_I8_SCALE;
            }
        }
        const int off_lo = (28 - 4 * l) * KB;
        const int h0 = off_lo >> 4;
        const int h1 = (h0 + 1 < NH) ? (h0 + 1) : (h0 + 1 - NH);
        const int h2 = (h0 + 2 < NH) ? (h0 + 2) : (h0 + 2 - NH);
        const int base_lane = prev_lane & ~7;
        uint32_t p0[R], p1[R], p2[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            p0[r] = __shfl_sync(0xFFFFFFFFu, u01[r], base_lane | (h0 & 7));
            p1[r] = __shfl_sync(0xFFFFFFFFu, u01[r], base_lane | (h1 & 7));
            p2[r] = __shfl_sync(0xFFFFFFFFu, u01[r], base_lane | (h2 & 7));
        }
        if (!active) return;
        const int sh0 = off_lo - (h0 << 4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint64_t b48 =
                ((uint64_t)((h0 < 8) ? (p0[r] & 0xFFFFu) : (p0[r] >> 16))) |
                ((uint64_t)((h1 < 8) ? (p1[r] & 0xFFFFu) : (p1[r] >> 16)) << 16) |
                ((uint64_t)((h2 < 8) ? (p2[r] & 0xFFFFu) : (p2[r] >> 16)) << 32);
            st[r][3] = (uint32_t)(b48 >> (sh0 + 0 * KB)) & 0x7FFFu;
            st[r][2] = (uint32_t)(b48 >> (sh0 + 1 * KB)) & 0x7FFFu;
            st[r][1] = (uint32_t)(b48 >> (sh0 + 2 * KB)) & 0x7FFFu;
            st[r][0] = (uint32_t)(b48 >> (sh0 + 3 * KB)) & 0x7FFFu;
        }
    }
}

// Single-token TEX/SMEM split LUT evaluation: issues TexN/8 tex1Dfetch calls BEFORE SMEM loads,
// separated by tq_tex_fence(), and consumes texture results last so TEX and LSU overlap.
template <int R, int TexN>
__device__ __forceinline__ void tq_eval_rows_tex(const uint32_t (&st)[R][4],
                                                 const int4& qa,
                                                 const uint16_t* __restrict__ s16,
                                                 cudaTextureObject_t tex16,
                                                 int (&dot)[R]) {
    constexpr int S = 8 - TexN;
    constexpr int TV_N = (TexN > 0) ? TexN : 1;
    const int qv[4] = {qa.x, qa.y, qa.z, qa.w};
    uint32_t idx[R][8];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        dot[r] = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = st[r][k] * 0x9e3779b1u;
            idx[r][2 * k + 0] = x >> 21;
            idx[r][2 * k + 1] = (x >> 10) & 2047u;
        }
    }
    uint16_t tv[R][TV_N];
    uint16_t shalf[R];
    if constexpr (TexN > 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < TexN; ++m) {
                tv[r][m] = tex1Dfetch<uint16_t>(tex16, (int)idx[r][S + m]);
            }
        }
        tq_tex_fence();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (2 * k + 1 < S) {
                const int w = (int)((uint32_t)s16[idx[r][2 * k]] | ((uint32_t)s16[idx[r][2 * k + 1]] << 16));
                dot[r] = STRATA_DP4A(w, qv[k], dot[r]);
            } else if (2 * k < S) {
                shalf[r] = s16[idx[r][2 * k]];
            }
        }
    }
    if constexpr (TexN > 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (2 * k < S && 2 * k + 1 >= S) {
                    const int w = (int)((uint32_t)shalf[r] | ((uint32_t)tv[r][0] << 16));
                    dot[r] = STRATA_DP4A(w, qv[k], dot[r]);
                } else if (2 * k >= S) {
                    const int t0 = (2 * k >= S && (2 * k - S) < TV_N) ? (2 * k - S) : 0;
                    const int t1 = (2 * k + 1 >= S && (2 * k + 1 - S) < TV_N) ? (2 * k + 1 - S) : 0;
                    const int w = (int)((uint32_t)tv[r][t0] | ((uint32_t)tv[r][t1] << 16));
                    dot[r] = STRATA_DP4A(w, qv[k], dot[r]);
                }
            }
        }
    }
}

// Multi-token TEX/SMEM split LUT decode into w4[R][4] (decode once, reuse across 1..4 tokens).
template <int R, int TexN>
__device__ __forceinline__ void tq_decode_w4_tex(const uint32_t (&st)[R][4],
                                                 const uint16_t* __restrict__ s16,
                                                 cudaTextureObject_t tex16,
                                                 int (&w4)[R][4]) {
    constexpr int S = 8 - TexN;
    constexpr int TV_N = (TexN > 0) ? TexN : 1;
    uint32_t idx[R][8];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = st[r][k] * 0x9e3779b1u;
            idx[r][2 * k + 0] = x >> 21;
            idx[r][2 * k + 1] = (x >> 10) & 2047u;
        }
    }
    uint16_t tv[R][TV_N];
    uint16_t shalf[R];
    if constexpr (TexN > 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < TexN; ++m) {
                tv[r][m] = tex1Dfetch<uint16_t>(tex16, (int)idx[r][S + m]);
            }
        }
        tq_tex_fence();
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (2 * k + 1 < S) {
                w4[r][k] = (int)((uint32_t)s16[idx[r][2 * k]] | ((uint32_t)s16[idx[r][2 * k + 1]] << 16));
            } else if (2 * k < S) {
                shalf[r] = s16[idx[r][2 * k]];
            }
        }
    }
    if constexpr (TexN > 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (2 * k < S && 2 * k + 1 >= S) {
                    w4[r][k] = (int)((uint32_t)shalf[r] | ((uint32_t)tv[r][0] << 16));
                } else if (2 * k >= S) {
                    const int t0 = (2 * k >= S && (2 * k - S) < TV_N) ? (2 * k - S) : 0;
                    const int t1 = (2 * k + 1 >= S && (2 * k + 1 - S) < TV_N) ? (2 * k + 1 - S) : 0;
                    w4[r][k] = (int)((uint32_t)tv[r][t0] | ((uint32_t)tv[r][t1] << 16));
                }
            }
        }
    }
}

// Single-token warp dot with TEX/SMEM split (positive even R, KB in {6, 7, 8}).
template <int KB, int R, int TexN>
__device__ __forceinline__ void warp_dot_tq_tex(const uint8_t* const (&w)[R],
                                                int K,
                                                const uint16_t* __restrict__ s16,
                                                cudaTextureObject_t tex16,
                                                const uint8_t* __restrict__ xb,
                                                int lane,
                                                float (&acc)[R]) {
    static_assert(R > 0 && (R % 2) == 0, "warp_dot_tq_tex requires positive even R");
    static_assert(TexN >= 0 && TexN <= 8, "warp_dot_tq_tex requires TexN in [0, 8]");
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int nblk      = K >> 7;
    const int nblk_full = nblk & ~3;
    const int rem       = nblk & 3;
    const int b_lane    = lane >> 3;
    const int l         = lane & 7;
    const int prev_lane = (lane & ~7) | ((l + 7) & 7);

    #pragma unroll 1
    for (int b0 = 0; b0 < nblk_full; b0 += 4) {
        const int b      = b0 + b_lane;
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const int4  qa   = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
        const float da   = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
        const size_t off = (size_t)b * BLK_BYTES;

        const uint8_t* blks[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) blks[r] = w[r] + off;
        float dw[R];
        uint32_t st[R][4];
        tq_extract_st_rows<KB, R>(blks, l, prev_lane, true, dw, st);

        int dot[R];
        tq_eval_rows_tex<R, TexN>(st, qa, s16, tex16, dot);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] += (dw[r] * da) * (float)dot[r];
        }
    }

    if (rem == 2) {
        const int b      = nblk_full + (b_lane & 1);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const int4  qa   = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
        const float da   = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
        #pragma unroll
        for (int p = 0; p < R; p += 2) {
            const uint8_t* blk1[1] = { ((b_lane < 2) ? w[p] : w[p + 1]) + (size_t)b * BLK_BYTES };
            float dw1[1];
            uint32_t st1[1][4];
            tq_extract_st_rows<KB, 1>(blk1, l, prev_lane, true, dw1, st1);
            int dot1[1];
            tq_eval_rows_tex<1, TexN>(st1, qa, s16, tex16, dot1);
            const float s0 = dw1[0] * da;
            const float s1 = __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            const int   i1 = __shfl_xor_sync(0xFFFFFFFFu, dot1[0], 16);
            if (b_lane < 2) {
                acc[p + 0] += s0 * (float)dot1[0];
                acc[p + 1] += s1 * (float)i1;
            }
        }
        return;
    }

    if (rem > 0) {
        const int b = nblk_full + b_lane;
        const bool active = (b < nblk);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const size_t off = (size_t)b * BLK_BYTES;
        const uint8_t* blks[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) blks[r] = active ? (w[r] + off) : nullptr;
        float dw[R];
        uint32_t st[R][4];
        tq_extract_st_rows<KB, R>(blks, l, prev_lane, active, dw, st);
        if (active) {
            const int4  qa = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
            const float da = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
            int dot[R];
            tq_eval_rows_tex<R, TexN>(st, qa, s16, tex16, dot);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r] += (dw[r] * da) * (float)dot[r];
            }
        }
    }
}

// Multi-token (1..4 tokens/group) warp dot with TEX/SMEM split (decode once, reuse across tokens).
// Uses fixed unrolled 4-token loops so acc[R][4] and ids[4] stay strictly in registers (0 stack frame).
template <int KB, int R, int TexN>
__device__ __forceinline__ void warp_dot_tq_mt_tex(const uint8_t* const (&w)[R],
                                                   int K,
                                                   const uint16_t* __restrict__ s16,
                                                   cudaTextureObject_t tex16,
                                                   const uint8_t* __restrict__ img,
                                                   size_t cs,
                                                   const int (&ids)[4],
                                                   int cnt,
                                                   int lane,
                                                   float (&acc)[R][4]) {
    static_assert(R > 0 && (R % 2) == 0, "warp_dot_tq_mt_tex requires positive even R");
    static_assert(TexN >= 0 && TexN <= 8, "warp_dot_tq_mt_tex requires TexN in [0, 8]");
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int nblk      = K >> 7;
    const int nblk_full = nblk & ~3;
    const int rem       = nblk & 3;
    const int b_lane    = lane >> 3;
    const int l         = lane & 7;
    const int prev_lane = (lane & ~7) | ((l + 7) & 7);

    #pragma unroll 1
    for (int b0 = 0; b0 < nblk_full; b0 += 4) {
        const int b      = b0 + b_lane;
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const size_t off = (size_t)b * BLK_BYTES;

        const uint8_t* blks[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) blks[r] = w[r] + off;
        float dw[R];
        uint32_t st[R][4];
        tq_extract_st_rows<KB, R>(blks, l, prev_lane, true, dw, st);

        int w4[R][4];
        tq_decode_w4_tex<R, TexN>(st, s16, tex16, w4);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                const uint8_t* xb = img + (size_t)ids[t] * cs;
                const int4  qa = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
                const float da = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int s = STRATA_DP4A(w4[r][0], qa.x, 0);
                    s = STRATA_DP4A(w4[r][1], qa.y, s);
                    s = STRATA_DP4A(w4[r][2], qa.z, s);
                    s = STRATA_DP4A(w4[r][3], qa.w, s);
                    acc[r][t] += (dw[r] * da) * (float)s;
                }
            }
        }
    }

    if (rem == 2) {
        const int b      = nblk_full + (b_lane & 1);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        // Load qa/da once per token and reuse across all R/2 row pairs (only 1 row of w4/st1 is live here).
        int4  qa_rem[4] = {};
        float da_rem[4] = {};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                const uint8_t* xb = img + (size_t)ids[t] * cs;
                qa_rem[t] = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
                da_rem[t] = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
            }
        }
        #pragma unroll
        for (int p = 0; p < R; p += 2) {
            const uint8_t* blk1[1] = { ((b_lane < 2) ? w[p] : w[p + 1]) + (size_t)b * BLK_BYTES };
            float dw1[1];
            uint32_t st1[1][4];
            tq_extract_st_rows<KB, 1>(blk1, l, prev_lane, true, dw1, st1);
            int w4[1][4];
            tq_decode_w4_tex<1, TexN>(st1, s16, tex16, w4);

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < cnt) {
                    int i0 = STRATA_DP4A(w4[0][0], qa_rem[t].x, 0);
                    i0 = STRATA_DP4A(w4[0][1], qa_rem[t].y, i0);
                    i0 = STRATA_DP4A(w4[0][2], qa_rem[t].z, i0);
                    i0 = STRATA_DP4A(w4[0][3], qa_rem[t].w, i0);
                    const float s0 = dw1[0] * da_rem[t];
                    const float s1 = __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
                    const int   i1 = __shfl_xor_sync(0xFFFFFFFFu, i0, 16);
                    if (b_lane < 2) {
                        acc[p + 0][t] += s0 * (float)i0;
                        acc[p + 1][t] += s1 * (float)i1;
                    }
                }
            }
        }
        return;
    }

    if (rem > 0) {
        const int b = nblk_full + b_lane;
        const bool active = (b < nblk);
        const int qblk   = (b << 2) + (l >> 1);
        const int q8_off = (b << 7) + (l << 4);
        const size_t off = (size_t)b * BLK_BYTES;
        const uint8_t* blks[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) blks[r] = active ? (w[r] + off) : nullptr;
        float dw[R];
        uint32_t st[R][4];
        tq_extract_st_rows<KB, R>(blks, l, prev_lane, active, dw, st);
        if (active) {
            int w4[R][4];
            tq_decode_w4_tex<R, TexN>(st, s16, tex16, w4);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < cnt) {
                    const uint8_t* xb = img + (size_t)ids[t] * cs;
                    const int4  qa = __ldg(reinterpret_cast<const int4*>(xb + q8_off));
                    const float da = __ldg(reinterpret_cast<const float*>(xb + K) + qblk);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int s = STRATA_DP4A(w4[r][0], qa.x, 0);
                        s = STRATA_DP4A(w4[r][1], qa.y, s);
                        s = STRATA_DP4A(w4[r][2], qa.z, s);
                        s = STRATA_DP4A(w4[r][3], qa.w, s);
                        acc[r][t] += (dw[r] * da) * (float)s;
                    }
                }
            }
        }
    }
}
#endif  // !defined(STRATA_USE_HIP)

// Reference (pre-optimization) warp dot retained strictly for unit-test parity verification.
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_tq2_t_ref(const uint8_t* const (&wr)[R],
                                                   int K,
                                                   const uint16_t* __restrict__ s_lut,
                                                   const uint8_t* __restrict__ xb,
                                                   size_t cs,
                                                   int nc,
                                                   int lane,
                                                   float (&acc)[R][NC]) {
    const int nblk = K >> 7;
    const int b_lane = lane >> 3;
    const int l      = lane & 7;
    const int prev_idx = (4 * l + 31) & 31;

    #pragma unroll 1
    for (int b0 = 0; b0 < nblk; b0 += 4) {
        const int b = b0 + b_lane;
        if (b < nblk) {
            const int qblk   = (b << 2) + (l >> 1);
            const int q8_off = (b << 7) + (l << 4);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = wr[r] + (size_t)b * 34u;
                const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                const float dw = __half2float(__ushort_as_half(dh)) * TQ_LUT_I8_SCALE;
                const uint8_t* qs = blk + 2;
                const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(qs);

                const uint32_t w01 = (uint32_t)__ldg(qs16 + 2 * l + 0);
                const uint32_t w23 = (uint32_t)__ldg(qs16 + 2 * l + 1);
                const uint32_t prev = (uint32_t)__ldg(qs + prev_idx);
                const uint32_t b0_q = w01 & 0xFFu;
                const uint32_t b1_q = w01 >> 8;
                const uint32_t b2_q = w23 & 0xFFu;
                const uint32_t b3_q = w23 >> 8;

                uint32_t st[4];
                st[0] = ((prev << 8) | b0_q) & 0x7FFFu;
                st[1] = ((b0_q << 8) | b1_q) & 0x7FFFu;
                st[2] = ((b1_q << 8) | b2_q) & 0x7FFFu;
                st[3] = ((b2_q << 8) | b3_q) & 0x7FFFu;

                int wq[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t x = st[i] * 0x9e3779b1u;
                    wq[i] = (int)((uint32_t)s_lut[x >> 21] | ((uint32_t)s_lut[(x >> 10) & 2047u] << 16));
                }

                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < nc) acc[r][j] += tq_block_term<Smem>(wq, dw, xb + (size_t)j * cs, K, q8_off, qblk);
                }
            }
        }
    }
}

// ============================================================================
// 3. Batched (Decode) TQ2_T MoE Kernels
//    W1: 1 CTA per (128 output rows, task) -> fuses ClampedReLU2 + optional Hadamard-128 + Q8_1.
//    W2: 1 CTA per (8 output rows, task) -> atomicAdd into FP32 latent_accum.
// ============================================================================
template <int KB, bool UseRef = false>
__global__ void __launch_bounds__(256, 2)
k_tq_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                    const uint8_t* const* __restrict__ w1_ptrs,
                    const int32_t* __restrict__ tok_idx,
                    uint8_t* __restrict__ inter_act_img,
                    int n_tasks, int L, int I,
                    size_t l_cs,
                    size_t i_cs, size_t i_dsz,
                    float clamp_scale,
                    bool had_w2,
                    const float* __restrict__ had_w2_signs) {
    const int row_block = blockIdx.x * 128;
    if (row_block >= I) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ float s_rel[128];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb = (size_t)(L >> 7) * BLK_BYTES;

    for (int task = blockIdx.y; task < n_tasks; task += gridDim.y) {
        const int tok     = tok_idx[task];
        const uint8_t* xc = latent_act_img + (size_t)tok * l_cs;
        const uint8_t* base = w1_ptrs[task];

        #pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int local_r0 = ri * 16 + warp_id * 2;
            const int r0 = row_block + local_r0;
            const int r1 = r0 + 1;
            const uint8_t* wr[2] = {
                base + (size_t)((r0 < I) ? r0 : (I - 1)) * rb,
                base + (size_t)((r1 < I) ? r1 : (I - 1)) * rb
            };
            float acc[2][1] = {{0.0f}, {0.0f}};
            if constexpr (UseRef && KB == 8) warp_dot_tq2_t_ref<1, 2, false>(wr, L, s_lut, xc, l_cs, 1, lane, acc);
            else                             warp_dot_tq<KB, 1, 2, false>(wr, L, s_lut, xc, l_cs, 1, lane, acc);
            const float s0 = tq_warp_sum(acc[0][0]);
            const float s1 = tq_warp_sum(acc[1][0]);
            if (lane == 0) {
                s_rel[local_r0 + 0] = (r0 < I) ? tq_clamped_relu2(s0, clamp_scale) : 0.0f;
                s_rel[local_r0 + 1] = (r1 < I) ? tq_clamped_relu2(s1, clamp_scale) : 0.0f;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float v[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = s_rel[(k << 5) + lane];
            if (had_w2) {
                if (had_w2_signs != nullptr) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k] *= __ldg(had_w2_signs + row_block + (k << 5) + lane);
                    }
                }
                tq_fwht128_warp(v, lane);
            }
            uint8_t* dst = inter_act_img + (size_t)task * i_cs;
            const int qblk0 = row_block >> 5;
            if (had_w2) {
                tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                }
            }
        }
        __syncthreads();
    }
}

template <int KB, bool UseRef = false>
__global__ void __launch_bounds__(128, 4)
k_tq_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                    const uint8_t* const* __restrict__ w2_ptrs,
                    const int32_t* __restrict__ tok_idx,
                    const float* __restrict__ weights,
                    float* __restrict__ latent_accum,
                    int n_tasks, int L, int I,
                    size_t i_cs) {
    const int block_row0 = blockIdx.x * 8;
    if (block_row0 >= L) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane    = threadIdx.x & 31;
    const int row0    = block_row0 + warp_id * 2;
    if (row0 >= L) return;

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const size_t rb = (size_t)(I >> 7) * BLK_BYTES;
    const int r1 = (row0 + 1 < L) ? (row0 + 1) : (L - 1);

    for (int task = blockIdx.y; task < n_tasks; task += gridDim.y) {
        const int tok     = tok_idx[task];
        const float wt    = weights[task];
        const uint8_t* xc = inter_act_img + (size_t)task * i_cs;
        const uint8_t* base = w2_ptrs[task];

        const uint8_t* wr[2] = {
            base + (size_t)row0 * rb,
            base + (size_t)r1 * rb
        };

        float acc[2][1] = {{0.0f}, {0.0f}};
        if constexpr (UseRef && KB == 8) warp_dot_tq2_t_ref<1, 2, false>(wr, I, s_lut, xc, i_cs, 1, lane, acc);
        else                             warp_dot_tq<KB, 1, 2, false>(wr, I, s_lut, xc, i_cs, 1, lane, acc);

        const float s0 = tq_warp_sum(acc[0][0]);
        const float s1 = tq_warp_sum(acc[1][0]);
        if (lane == 0) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0], wt * s0);
            if (row0 + 1 < L) {
                atomicAdd(&latent_accum[(int64_t)tok * L + row0 + 1], wt * s1);
            }
        }
    }
}

}  // namespace

}  // namespace strata::nemochonk
