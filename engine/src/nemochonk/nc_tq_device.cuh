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
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        tq_store_q8_block_32(v[k], qblk0 + k, lane, xc, K, dsz);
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
// 2. Core Warp Row-Dot Primitive for TQ2_T (GGUF type 144, 34 B / 128 weights)
//    4 blocks per warp-iteration (8 lanes per 128-weight block, 16 weights/lane).
//    Uses smem-staged tq_lut_i8[2048] (4 KiB) and 4x __dp4a per lane per block.
// ============================================================================
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_tq2_t(const uint8_t* const (&wr)[R],
                                               int K,
                                               const uint16_t* __restrict__ s_lut,
                                               const uint8_t* __restrict__ xb,
                                               size_t cs,
                                               int nc,
                                               int lane,
                                               float (&acc)[R][NC]) {
    const int nblk = K >> 7;
    const int b_lane = lane >> 3;   // 0..3 (block within 4-block group)
    const int l      = lane & 7;    // 0..7 (16-weight chunk = 4 trellis steps)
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
                    if (j < nc) {
                        const uint8_t* xc = xb + (size_t)j * cs;
                        const int4 qa = tq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + q8_off));
                        const float da = tq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K) + qblk);
                        int sumi = 0;
                        sumi = STRATA_DP4A(wq[0], qa.x, sumi);
                        sumi = STRATA_DP4A(wq[1], qa.y, sumi);
                        sumi = STRATA_DP4A(wq[2], qa.z, sumi);
                        sumi = STRATA_DP4A(wq[3], qa.w, sumi);
                        acc[r][j] += (dw * da) * (float)sumi;
                    }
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

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb = (size_t)(L >> 7) * 34u;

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
            warp_dot_tq2_t<1, 2, false>(wr, L, s_lut, xc, l_cs, 1, lane, acc);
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
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
            }
        }
        __syncthreads();
    }
}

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

    const size_t rb = (size_t)(I >> 7) * 34u;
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
        warp_dot_tq2_t<1, 2, false>(wr, I, s_lut, xc, i_cs, 1, lane, acc);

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
