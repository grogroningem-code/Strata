// engine/src/nemochonk/nc_kvarn.cu - KVarN FWHT-256 append and sparse/full MQA attention for NemoChonk.
//
// Targets sm_75 (RTX 2080 Ti: <= 48 KiB static smem, no BF16 tensor cores, no cp.async), sm_89+, and STRATA_USE_HIP.
#include "nc_kvarn.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <float.h>

namespace strata::nemochonk {
namespace {

// Cross-SM (sm_75..sm_120) and HIP-safe bit-exact BF16 helpers (matches nc_kernels.cu).
__device__ __forceinline__ float kv_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(STRATA_USE_HIP)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 kv_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(STRATA_USE_HIP)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 kv_bf162_to_f32x2(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(STRATA_USE_HIP)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t kv_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = kv_f32_to_bf16(a);
    __nv_bfloat16 bb = kv_f32_to_bf16(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

__device__ __forceinline__ float kv_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float kv_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void kv_mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && !defined(STRATA_USE_HIP)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)b0;
#endif
}

// Orthonormal 256-point Walsh-Hadamard transform (H_256 / 16) across 32 lanes x 8 contiguous dims/lane.
// Lane `lane` holds elements [lane * 8 .. lane * 8 + 7]. Self-inverse: H_256(H_256(x)) = x.
__device__ __forceinline__ void d_warp_fwht256_8(float v[8], int lane) {
    // Stage 1..3 (strides 1, 2, 4): in-register 8-point FWHT.
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i],     b0 = v[i + 2];
        float a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    // Stage 4..8 (strides 8, 16, 32, 64, 128): 32-point warp-shuffle FWHT.
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = other + sign * v[j];
        }
    }
    // Orthonormal scaling: 1 / sqrt(256) = 1 / 16.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f;
    }
}

// Fused Q8_1 block store (matches d_store_q8_block_32x1 in nc_kernels.cu for wo_q8 decode fast path).
__device__ __forceinline__ void kv_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Fused BF16 -> FP32 + orthonormal FWHT-256 for K and V [T, 256] in one launch.
// Grid: T blocks; Block: 64 threads (warp 0 rotates K, warp 1 rotates V).
__global__ void k_kvarn_bf16_fwht256_f32(const __nv_bfloat16* __restrict__ k_in,
                                         const __nv_bfloat16* __restrict__ v_in,
                                         float* __restrict__ k_rot,
                                         float* __restrict__ v_rot,
                                         int T) {
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int is_v = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const __nv_bfloat16* src = (is_v ? v_in : k_in) + (int64_t)t * 256;
    float* dst               = (is_v ? v_rot : k_rot) + (int64_t)t * 256;

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float2 p01 = kv_bf162_to_f32x2(raw.x);
    const float2 p23 = kv_bf162_to_f32x2(raw.y);
    const float2 p45 = kv_bf162_to_f32x2(raw.z);
    const float2 p67 = kv_bf162_to_f32x2(raw.w);
    float v[8] = { p01.x, p01.y, p23.x, p23.y, p45.x, p45.y, p67.x, p67.y };

    d_warp_fwht256_8(v, lane);

    float4* dst4 = reinterpret_cast<float4*>(dst + lane * 8);
    dst4[0] = make_float4(v[0], v[1], v[2], v[3]);
    dst4[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// 16-Warp Shared-KV MQA FlashAttention reading directly from KVarN (sink/tail FP16 stage + 5/6-bit sealed codes).
// 16 warps (512 threads) = up to 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV tokens per tile.
// Static shared memory: s_k[8][256] + s_v[8][256] = 16,384 B (16 KiB, well under sm_75 48 KiB limit).
// __launch_bounds__(512, 1) gives 128 regs/thread on sm_75 to avoid local-memory spills.
__global__ void __launch_bounds__(512, 1)
k_mqa_attn_kvarn_mqa16(const __nv_bfloat16* __restrict__ q,
                       const strata::kernels::KvarnAttnPool* __restrict__ kp_desc,
                       const int32_t* __restrict__ sparse_idx,
                       int topk,
                       __nv_bfloat16* __restrict__ direct_out,
                       float* __restrict__ partial_out,
                       float* __restrict__ partial_ml,
                       int pos_start, int n_heads, int n_splits,
                       const int32_t* __restrict__ page_table,
                       float* __restrict__ direct_out_f32 = nullptr) {
    const int n_hg = (n_heads + 15) >> 4;  // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = (int)blockIdx.x / n_hg;
    const int hg   = (int)blockIdx.x % n_hg;
    const int sp   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;     // 0..511
    const int wid  = tid >> 5;             // 0..15 (local Q head)
    const int lane = tid & 31;             // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const bool active_q = (h < n_heads);
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];

    float qv[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (active_q) {
        const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
        const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
        const float2 q01 = kv_bf162_to_f32x2(qb.x);
        const float2 q23 = kv_bf162_to_f32x2(qb.y);
        const float2 q45 = kv_bf162_to_f32x2(qb.z);
        const float2 q67 = kv_bf162_to_f32x2(qb.w);
        qv[0] = q01.x * scale; qv[1] = q01.y * scale;
        qv[2] = q23.x * scale; qv[3] = q23.y * scale;
        qv[4] = q45.x * scale; qv[5] = q45.y * scale;
        qv[6] = q67.x * scale; qv[7] = q67.y * scale;
        d_warp_fwht256_8(qv, lane);
    }

    const strata::kernels::KvarnAttnPool kp = *kp_desc;
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d0       = (tid & 31) * 8;  // 0, 8, ..., 248

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0) {
            const int phys_blk = page_table ? __ldg(page_table + kv_pos) : kv_pos;
            float dec[8];
            strata::kernels::kv_kvarn_decode8(kp, is_v_loader != 0, 256, kv_pos, phys_blk, 0, ld_d0, dec);
            float4* dst = reinterpret_cast<float4*>((is_v_loader ? s_v[ld_tk] : s_k[ld_tk]) + ld_d0);
            dst[0] = make_float4(dec[0], dec[1], dec[2], dec[3]);
            dst[1] = make_float4(dec[4], dec[5], dec[6], dec[7]);
        }
        __syncthreads();

        if (active_q) {
            #pragma unroll 1
            for (int tk = 0; tk < cnt; ++tk) {
                const int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
                if (pos < 0) continue;

                const float4* kp4 = reinterpret_cast<const float4*>(s_k[tk] + lane * 8);
                const float4 k03 = kp4[0];
                const float4 k47 = kp4[1];
                float dot = qv[0] * k03.x + qv[1] * k03.y + qv[2] * k03.z + qv[3] * k03.w
                          + qv[4] * k47.x + qv[5] * k47.y + qv[6] * k47.z + qv[7] * k47.w;
                const float qk = kv_warp_reduce_sum(dot);

                const float new_max = fmaxf(m_max, qk);
                const float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
                const float p       = __expf(qk - new_max);

                const float4* vp4 = reinterpret_cast<const float4*>(s_v[tk] + lane * 8);
                const float4 v03 = vp4[0];
                const float4 v47 = vp4[1];

                acc[0] = fmaf(acc[0], alpha, p * v03.x);
                acc[1] = fmaf(acc[1], alpha, p * v03.y);
                acc[2] = fmaf(acc[2], alpha, p * v03.z);
                acc[3] = fmaf(acc[3], alpha, p * v03.w);
                acc[4] = fmaf(acc[4], alpha, p * v47.x);
                acc[5] = fmaf(acc[5], alpha, p * v47.y);
                acc[6] = fmaf(acc[6], alpha, p * v47.z);
                acc[7] = fmaf(acc[7], alpha, p * v47.w);
                l_sum  = fmaf(l_sum, alpha, p);
                m_max  = new_max;
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= inv_l;
        d_warp_fwht256_8(acc, lane);
        if (direct_out_f32 != nullptr) {
            float4* o4 = reinterpret_cast<float4*>(direct_out_f32 + (int64_t)th * 256 + lane * 8);
            o4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            o4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
        uint4 ob;
        ob.x = kv_f32x2_to_bf162_bits(acc[0], acc[1]);
        ob.y = kv_f32x2_to_bf162_bits(acc[2], acc[3]);
        ob.z = kv_f32x2_to_bf162_bits(acc[4], acc[5]);
        ob.w = kv_f32x2_to_bf162_bits(acc[6], acc[7]);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(po)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            const int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ half2 kv_h2(uint32_t bits) {
    half2 h;
    memcpy(&h, &bits, sizeof(h));
    return h;
}

// Rare FP32 decode for rows whose values leave the FP16 range; out of line so its registers don't weigh on the kernel.
__device__ __noinline__ uint4 kv_decode8_h2_clamped(const strata::kernels::KvarnAttnPool* kp, bool is_v, int cell, int phys_blk, int d0) {
    return strata::kernels::kv_kvarn_decode8_h2(*kp, is_v, 256, cell, phys_blk, 0, d0, -1);
}

// kv_kvarn_decode8_h2(kp, IS_V, 256, cell, phys_blk, 0, d0, stg_slot) in packed FP16: the codes and scales are at most FP16
// already, and format conversions (I2F, F2F) run at a quarter of the rate of HFMA2, two values per instruction.
// If any of the 8 values leaves the FP16 range, the FP32 path with its +-65504 clamp decodes them instead.
template <bool IS_V>
__device__ __forceinline__ uint4 kv_decode8_h2_packed(const strata::kernels::KvarnAttnPool& kp,
                                                      const strata::kernels::KvarnAttnPool* kp_desc, int cell, int phys_blk,
                                                      int d0, int stg_slot) {
    using namespace strata::kernels;
    if (stg_slot >= 0) {
        const uint16_t* stage = IS_V ? kp.v_kvarn_stage : kp.k_kvarn_stage;
        const size_t off = (((size_t)stg_slot * KVARN_GROUP + (size_t)(cell & (KVARN_GROUP - 1))) * (size_t)kp.n_head_kv) * 256u;
        return __ldg(reinterpret_cast<const uint4*>(stage + off + (size_t)d0));
    }
    const int bits = IS_V ? (int)kp.v_bits : (int)kp.k_bits;
    const int n_kv_heads = (int)kp.n_head_kv;
    const int sl    = d0 >> 7;
    const int d_in  = d0 & (KVARN_RECORD_DIM - 1);
    const int ps    = (int)kp.page_size;
    const int g     = cell >> 7;
    const size_t row_idx = (((size_t)phys_blk * (size_t)ps + (size_t)(cell & (ps - 1))) * (size_t)n_kv_heads) * 2u + (size_t)sl;
    const uint8_t* row_ptr = (IS_V ? kp.v_kvarn : kp.k_kvarn) + row_idx * (size_t)kv_kvarn_slice_bytes(bits);
    const int grp32 = d_in >> 5, sub8 = (d_in >> 3) & 3;
    uint64_t pack;
    if (bits == 5) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + grp32 * 20) + sub8;
        const uint32_t w_lo = __ldg(p32), w_hi = __ldg(p32 + 1);
        pack = (((uint64_t)w_hi << 32) | (uint64_t)w_lo) >> (sub8 * 8);
    } else if (bits == 4) {
        pack = (uint64_t)__ldg(reinterpret_cast<const uint32_t*>(row_ptr + (d_in >> 1)));
    } else {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + grp32 * 24) + sub8 + (sub8 >> 1);
        const uint32_t w_lo = __ldg(p32), w_hi = __ldg(p32 + 1);
        pack = (((uint64_t)w_hi << 32) | (uint64_t)w_lo) >> ((sub8 & 1) << 4);
    }
    const uint16_t* gm = kp.kvarn_grp_meta + (((size_t)g * (size_t)n_kv_heads) * 2u + (size_t)sl) * (size_t)(3 * KVARN_RECORD_DIM);
    const uint4 ga = __ldg(reinterpret_cast<const uint4*>(gm + (IS_V ? 2 * KVARN_RECORD_DIM : 0) + d_in));  // V: factor, K: scale
    const uint4 gb = IS_V ? make_uint4(0u, 0u, 0u, 0u) : __ldg(reinterpret_cast<const uint4*>(gm + KVARN_RECORD_DIM + d_in));  // K: zero point
    const uint32_t tw = __ldg(reinterpret_cast<const uint32_t*>(kp.kvarn_tok_meta + row_idx * 4) + (IS_V ? 1 : 0));
    const half2 t0 = kv_h2((tw & 0xFFFFu) * 0x10001u);                 // K: row factor, V: row scale
    const half2 t1 = kv_h2((tw >> 16) * 0x10001u);                     // V: row zero point
    const half2 k1024 = kv_h2(0x64006400u);
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t aw[4] = {ga.x, ga.y, ga.z, ga.w}, bw[4] = {gb.x, gb.y, gb.z, gb.w};
    uint32_t ow[4];
    uint32_t non_finite = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = (uint32_t)(pack >> (2 * j * bits));
        // 0x6400 is 1024.0 with a unit in the last place of 1: OR in the code, subtract 1024 (exact)
        const half2 q = __hsub2(kv_h2(0x64006400u | (c & mask) | (((c >> bits) & mask) << 16)), k1024);
        const half2 v = IS_V ? __hmul2(__hfma2(q, t0, t1), kv_h2(aw[j])) : __hmul2(__hfma2(q, kv_h2(aw[j]), kv_h2(bw[j])), t0);
        memcpy(&ow[j], &v, sizeof(v));
        non_finite |= (ow[j] & 0x7FFF7FFFu) + 0x04000400u;  // sets bit 15 / 31 if the half is Inf or NaN
    }
    if ((non_finite & 0x80008000u) != 0u) return kv_decode8_h2_clamped(kp_desc, IS_V, cell, phys_blk, d0);
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// FP16 Tensor-Core MQA FlashAttention for KVarN prefill (T > 16, n_splits == 1, sm_75+).
// 8 warps (256 threads), 16 Q heads x 32 KV rows per tile, head_dim = 256.
// Uses mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 with FP32 accumulation, per-head Q max-abs scaling,
// and tile-local online softmax (p_local = exp(s - tile_max) scaled by 256 into FP16 normal range).
// Static shared memory: 31,428 B (30.7 KiB -> 2 blocks/SM = 16 warps/SM on sm_75 with 64 KiB carveout).
// Extra VRAM: 0 bytes.
__global__ void __launch_bounds__(256, 2)
k_mqa_attn_kvarn_mqa16_tc(const __nv_bfloat16* __restrict__ q,
                          const strata::kernels::KvarnAttnPool* __restrict__ kp_desc,
                          const int32_t* __restrict__ sparse_idx,
                          int topk,
                          __nv_bfloat16* __restrict__ direct_out,
                          float* __restrict__ direct_out_f32,
                          int pos_start, int n_heads,
                          const int32_t* __restrict__ page_table) {
    const int n_hg   = (n_heads + 15) >> 4;
    const int t      = (int)blockIdx.x / n_hg;
    const int hg     = (int)blockIdx.x % n_hg;
    const int h_base = hg * 16;
    const int tid    = (int)threadIdx.x;  // 0..255
    const int wid    = tid >> 5;          // 0..7
    const int lane   = tid & 31;          // 0..31
    const int g      = lane >> 2;         // 0..7  (m16n8k8 groupID)
    const int tg     = lane & 3;          // 0..3  (m16n8k8 threadID_in_group)
    const int r0     = g;
    const int r1     = g + 8;
    const int c0     = tg * 2;
    const int c1     = c0 + 1;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const strata::kernels::KvarnAttnPool kp = *kp_desc;
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;

    union SMemKvOut {
        uint16_t kv[32][264];   // 16,896 B (stride 264 halves: 16B aligned, 0 bank conflicts)
        float    out[16][256];  // 16,384 B (reused in epilogue for inverse FWHT-256)
    };
    alignas(16) __shared__ SMemKvOut s_buf;
    alignas(16) __shared__ uint16_t s_q[16][264];     // 8,448 B
    __shared__ float    s_scores[2][16][32];          // 4,096 B (split-K=2 partial QK^T sums)
    alignas(16) __shared__ uint16_t s_p[16][40];      // 1,280 B (stride 40 halves: 0 bank conflicts)
    __shared__ float    s_qscale[16];
    __shared__ float    s_alpha[16];
    __shared__ float    s_beta[16];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ int32_t  s_pos[32];
    __shared__ int32_t  s_phys[32];
    __shared__ int32_t  s_stg[32];
    __shared__ int32_t  s_tile_any_valid;

    // 1. Load Q [16, 256], apply 1/sqrt(256) + FWHT-256, max-abs normalize per head into FP16 s_q.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h_loc = wid * 2 + i;
        const int h = h_base + h_loc;
        if (h < n_heads) {
            const float scale = 1.0f / 16.0f;
            const int64_t th = (int64_t)t * n_heads + h;
            const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + th * 256) + lane);
            const float2 q01 = kv_bf162_to_f32x2(qb.x);
            const float2 q23 = kv_bf162_to_f32x2(qb.y);
            const float2 q45 = kv_bf162_to_f32x2(qb.z);
            const float2 q67 = kv_bf162_to_f32x2(qb.w);
            float qv[8] = {
                q01.x * scale, q01.y * scale, q23.x * scale, q23.y * scale,
                q45.x * scale, q45.y * scale, q67.x * scale, q67.y * scale
            };
            d_warp_fwht256_8(qv, lane);

            bool has_nan = false;
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                has_nan = has_nan || (qv[j] != qv[j]);
                amax = fmaxf(amax, fabsf(qv[j]));
            }
            const bool head_nan = (__ballot_sync(0xFFFFFFFFu, has_nan) != 0u);
            amax = kv_warp_reduce_max(amax);
            const float qnan = __uint_as_float(0x7FC00000u);
            const float q_sc = head_nan ? qnan : ((amax >= 1e-30f) ? amax : 0.0f);
            const float inv_q = head_nan ? qnan : ((amax >= 1e-30f) ? (1.0f / amax) : 0.0f);

            uint4 qh;
            qh.x = strata::kernels::kv_kvarn_f32x2_to_h2_bits(qv[0] * inv_q, qv[1] * inv_q);
            qh.y = strata::kernels::kv_kvarn_f32x2_to_h2_bits(qv[2] * inv_q, qv[3] * inv_q);
            qh.z = strata::kernels::kv_kvarn_f32x2_to_h2_bits(qv[4] * inv_q, qv[5] * inv_q);
            qh.w = strata::kernels::kv_kvarn_f32x2_to_h2_bits(qv[6] * inv_q, qv[7] * inv_q);
            reinterpret_cast<uint4*>(s_q[h_loc])[lane] = qh;
            if (lane == 0) {
                s_qscale[h_loc] = q_sc;
                s_m[h_loc] = -FLT_MAX;
                s_l[h_loc] = 0.0f;
            }
        } else {
            reinterpret_cast<uint4*>(s_q[h_loc])[lane] = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) {
                s_qscale[h_loc] = 0.0f;
                s_m[h_loc] = -FLT_MAX;
                s_l[h_loc] = 0.0f;
            }
        }
    }

    // Running FP32 output accumulators: each warp owns 4 N=8 tiles (32 dims) across all 16 Q heads.
    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    __syncthreads();

    const int wid_n   = wid & 3;       // 0..3 -> KV rows [wid_n*8 .. wid_n*8+7] in QK^T
    const int wid_k   = wid >> 2;      // 0..1 -> K-dim half [0..127] or [128..255] in QK^T
    const int n_base  = wid_n * 8;
    const int k_start = wid_k * 128;
    const int d_warp  = wid * 32;      // output D columns [d_warp .. d_warp+31] in PV

    for (int base = 0; base < kv_len; base += 32) {
        const int cnt = min(32, kv_len - base);

        // 2a. Resolve row indices, page_table, and exact-stage slot once per KV row (warp 0).
        if (tid < 32) {
            const int pos = (tid < cnt) ? (sp_row ? __ldg(sp_row + base + tid) : (base + tid)) : -1;
            int phys = -1;
            int stg  = -1;
            if (pos >= 0) {
                phys = page_table ? __ldg(page_table + pos) : pos;
                int slot = -1;
                if (strata::kernels::kv_kvarn_is_exact(kp.kvarn_meta, pos >> 7, slot)) {
                    stg = slot;
                }
            }
            s_pos[tid]  = pos;
            s_phys[tid] = phys;
            s_stg[tid]  = stg;
            const unsigned valid_mask = __ballot_sync(0xFFFFFFFFu, pos >= 0);
            if (tid == 0) s_tile_any_valid = (valid_mask != 0u) ? 1 : 0;
        }
        __syncthreads();
        if (s_tile_any_valid == 0) {
            __syncthreads();
            continue;
        }

        // 2b. Decode K for 32 rows directly into FP16 s_buf.kv[32][264] (4 rows/warp).
        const int d0 = lane * 8;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            const int pos = s_pos[r];
            const uint4 kh = (pos >= 0)
                ? kv_decode8_h2_packed<false>(kp, kp_desc, pos, s_phys[r], d0, s_stg[r])
                : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(s_buf.kv[r])[lane] = kh;
        }
        __syncthreads();

        // 2c. S = Q @ K^T [16, 32] via m16n8k8 (split-K=2 across 8 warps, 16 MMAs/warp).
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        #pragma unroll
        for (int k = k_start; k < k_start + 128; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_q[r0] + k + c0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_q[r1] + k + c0);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_buf.kv[n_base + g] + k + c0);
            kv_mma_m16n8k8_f32_f16(sc0, sc1, sc2, sc3, a0, a1, b0);
        }
        s_scores[wid_k][r0][n_base + c0] = sc0;
        s_scores[wid_k][r0][n_base + c1] = sc1;
        s_scores[wid_k][r1][n_base + c0] = sc2;
        s_scores[wid_k][r1][n_base + c1] = sc3;
        __syncthreads();

        // 2d. Tile-wise online softmax (8 warps x 2 heads; 32 lanes = 32 KV rows).
        // s_buf.kv is unused here, so V decode follows immediately without an extra barrier.
        const bool valid_lane = (s_pos[lane] >= 0);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int h_loc = wid * 2 + i;
            const float qsc = s_qscale[h_loc];
            const float score = valid_lane
                ? ((s_scores[0][h_loc][lane] + s_scores[1][h_loc][lane]) * qsc)
                : -FLT_MAX;
            const bool tile_nan = (__ballot_sync(0xFFFFFFFFu, valid_lane && (score != score)) != 0u);
            const float qnan    = __uint_as_float(0x7FC00000u);
            const float tile_max = tile_nan ? qnan : kv_warp_reduce_max(score);
            const float prev_m   = s_m[h_loc];
            const float new_max  = (tile_nan || (prev_m != prev_m)) ? qnan : fmaxf(prev_m, tile_max);
            const float alpha    = (prev_m == -FLT_MAX) ? 0.0f : __expf(prev_m - new_max);
            const float p_loc    = valid_lane ? __expf(score - tile_max) : 0.0f;
            const float tile_l   = kv_warp_reduce_sum(p_loc);
            const float tile_sc  = __expf(tile_max - new_max);

            // Scale p_local in [0, 1] by 256 so weights down to 2^-22 stay full-precision FP16 normals.
            s_p[h_loc][lane] = __half_as_ushort(__float2half_rn(p_loc * 256.0f));
            if (lane == 0) {
                s_m[h_loc]     = new_max;
                s_l[h_loc]     = fmaf(s_l[h_loc], alpha, tile_l * tile_sc);
                s_alpha[h_loc] = alpha;
                s_beta[h_loc]  = tile_sc * (1.0f / 256.0f);
            }
        }

        // 2e. Decode V for 32 rows directly into FP16 s_buf.kv[32][264] (reusing K buffer).
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = wid * 4 + rr;
            const int pos = s_pos[r];
            const uint4 vh = (pos >= 0)
                ? kv_decode8_h2_packed<true>(kp, kp_desc, pos, s_phys[r], d0, s_stg[r])
                : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(s_buf.kv[r])[lane] = vh;
        }
        __syncthreads();

        // 2f. O = alpha * O + beta * (P_scaled @ V) [16, 256] via m16n8k8 (16 MMAs/warp).
        const float a_r0 = s_alpha[r0], a_r1 = s_alpha[r1];
        const float b_r0 = s_beta[r0],  b_r1 = s_beta[r1];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d_col = d_warp + nt * 8 + g;
            float ot0 = 0.0f, ot1 = 0.0f, ot2 = 0.0f, ot3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; k += 8) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_p[r0] + k + c0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_p[r1] + k + c0);
                const uint16_t v_lo = s_buf.kv[k + c0][d_col];
                const uint16_t v_hi = s_buf.kv[k + c1][d_col];
                const uint32_t b0 = static_cast<uint32_t>(v_lo) | (static_cast<uint32_t>(v_hi) << 16);
                kv_mma_m16n8k8_f32_f16(ot0, ot1, ot2, ot3, a0, a1, b0);
            }
            acc[nt][0] = fmaf(acc[nt][0], a_r0, ot0 * b_r0);
            acc[nt][1] = fmaf(acc[nt][1], a_r0, ot1 * b_r0);
            acc[nt][2] = fmaf(acc[nt][2], a_r1, ot2 * b_r1);
            acc[nt][3] = fmaf(acc[nt][3], a_r1, ot3 * b_r1);
        }
        __syncthreads();
    }

    // 3. Normalize into s_buf.out[16][256], apply inverse FWHT-256, and store BF16 (+ optional FP32).
    const float inv_l0 = (s_l[r0] != s_l[r0]) ? s_l[r0] : ((s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f);
    const float inv_l1 = (s_l[r1] != s_l[r1]) ? s_l[r1] : ((s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc = d_warp + nt * 8;
        s_buf.out[r0][dc + c0] = acc[nt][0] * inv_l0;
        s_buf.out[r0][dc + c1] = acc[nt][1] * inv_l0;
        s_buf.out[r1][dc + c0] = acc[nt][2] * inv_l1;
        s_buf.out[r1][dc + c1] = acc[nt][3] * inv_l1;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h_loc = wid * 2 + i;
        const int h = h_base + h_loc;
        if (h < n_heads) {
            const float4* src4 = reinterpret_cast<const float4*>(s_buf.out[h_loc] + lane * 8);
            const float4 v03 = src4[0];
            const float4 v47 = src4[1];
            float ov[8] = { v03.x, v03.y, v03.z, v03.w, v47.x, v47.y, v47.z, v47.w };
            d_warp_fwht256_8(ov, lane);

            const int64_t th = (int64_t)t * n_heads + h;
            if (direct_out_f32 != nullptr) {
                float4* o4 = reinterpret_cast<float4*>(direct_out_f32 + th * 256 + lane * 8);
                o4[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
                o4[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
            }
            uint4 ob;
            ob.x = kv_f32x2_to_bf162_bits(ov[0], ov[1]);
            ob.y = kv_f32x2_to_bf162_bits(ov[2], ov[3]);
            ob.z = kv_f32x2_to_bf162_bits(ov[4], ov[5]);
            ob.w = kv_f32x2_to_bf162_bits(ov[6], ov[7]);
            reinterpret_cast<uint4*>(direct_out + th * 256)[lane] = ob;
        }
    }
}

bool nc_kvarn_tc_ready(cudaStream_t stream) {
    // 0 = unchecked, 1 = unavailable (fallback to SIMT), 2 = ready.
    static std::atomic<uint8_t>  s_tc_state[32];
    static std::atomic<uint32_t> s_carveout_done{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;

    uint8_t st = s_tc_state[dev].load(std::memory_order_relaxed);
    if (st == 0u) {
        bool ok = false;
        if (nc_device_sm_version(dev) >= 75) {
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, k_mqa_attn_kvarn_mqa16_tc) == cudaSuccess) {
                // Ensure both loaded binary and compiled PTX target >= sm_75 so the MMA body is present
                // (catches compute_70 PTX JIT-compiled on an sm_75+ device).
                const bool bin_ok = (attr.binaryVersion >= 75) || (attr.binaryVersion == 0);
                const bool ptx_ok = (attr.ptxVersion >= 75) || (attr.ptxVersion == 0 && attr.binaryVersion >= 75);
                ok = bin_ok && ptx_ok && (attr.binaryVersion >= 75 || attr.ptxVersion >= 75);
            } else {
                (void)cudaGetLastError();
            }
        }
        st = ok ? 2u : 1u;
        s_tc_state[dev].store(st, std::memory_order_relaxed);
    }
    if (st != 2u) return false;

    const uint32_t bit = 1u << (unsigned)dev;
    if ((s_carveout_done.load(std::memory_order_relaxed) & bit) == 0u) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                                cap_status != cudaStreamCaptureStatusNone);
        if (!capturing) {
            if (cudaFuncSetAttribute(k_mqa_attn_kvarn_mqa16_tc,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
                s_carveout_done.fetch_or(bit, std::memory_order_relaxed);
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    return true;
}
#endif

// Split-K merge + inverse FWHT-256 + BF16 store (and optional fused Q8_1 activation store for T == 1).
// Grid: T * n_heads; Block: 256 threads; Shared memory: 1 KiB.
__global__ void k_mqa_attn_kvarn_merge(const float* __restrict__ partial_out,
                                       const float* __restrict__ partial_ml,
                                       __nv_bfloat16* __restrict__ out,
                                       int n_splits,
                                       uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = (int)blockIdx.x;
    const int d  = (int)threadIdx.x;

    __shared__ float s_buf[256];

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        const float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            const float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    s_buf[d] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    __syncthreads();

    if (d < 32) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = s_buf[d * 8 + j];
        d_warp_fwht256_8(v, d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_buf[d * 8 + j] = v[j];
    }
    __syncthreads();

    const __nv_bfloat16 ob = kv_f32_to_bf16(s_buf[d]);
    const int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        kv_store_q8_block_32x1(kv_bf16_to_f32(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

strata::kernels::QsaShapes make_nc_qsa_shapes(int head_dim) {
    strata::kernels::QsaShapes s{};
    s.n_head_kv = 1;
    s.head_dim  = head_dim;
    s.page_size = 1;
    return s;
}

}  // namespace

void nc_kvarn_init_state(const NcKvarnState& st, cudaStream_t stream) {
    if (!st.active()) return;
    strata::kernels::KvarnAttnPool kp{};
    kp.k_kvarn        = st.k_codes;
    kp.v_kvarn        = st.v_codes;
    kp.kvarn_tok_meta = st.tok_meta;
    kp.kvarn_grp_meta = st.grp_meta;
    kp.k_kvarn_stage  = st.k_stage;
    kp.v_kvarn_stage  = st.v_stage;
    kp.kvarn_meta     = st.meta;
    kp.k_bits         = (uint8_t)st.k_bits;
    kp.v_bits         = (uint8_t)st.v_bits;
    kp.n_head_kv      = 1;
    kp.page_size      = 1;
    strata::kernels::kv_kvarn_write_desc(st.desc, kp, (void*)stream);
    if (st.host_desc != nullptr && st.host_k_codes != nullptr) {
        strata::kernels::KvarnAttnPool kp_host = kp;
        kp_host.k_kvarn        = st.host_k_codes;
        kp_host.v_kvarn        = st.host_v_codes;
        kp_host.kvarn_tok_meta = st.host_tok_meta;
        strata::kernels::kv_kvarn_write_desc(st.host_desc, kp_host, (void*)stream);
    }
    strata::kernels::kv_kvarn_rewind(st.meta, 0, (void*)stream);
}

void nc_kvarn_rewind(const NcKvarnState& st, int upto_pos, cudaStream_t stream) {
    if (!st.active()) return;
    const strata::kernels::QsaShapes s = make_nc_qsa_shapes(st.head_dim);
    strata::kernels::KvarnBlockPtrs host{};
    host.k        = st.host_k_codes;
    host.v        = st.host_v_codes;
    host.tok_meta = st.host_tok_meta;
    strata::kernels::kv_kvarn_rewind_state(
        st.desc, host, st.k_stage, st.v_stage, st.meta,
        st.page_table, (int64_t)upto_pos, s, (void*)stream);
}

void nc_kvarn_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                     const NcKvarnState& st,
                     float* k_rot_scratch, float* v_rot_scratch,
                     int pos_start, int T, cudaStream_t stream) {
    if (T <= 0 || !st.active()) return;
    k_kvarn_bf16_fwht256_f32<<<(unsigned)T, 64, 0, stream>>>(k, v, k_rot_scratch, v_rot_scratch, T);

    strata::kernels::KvarnBlockPtrs vram{};
    vram.k        = st.k_codes;
    vram.v        = st.v_codes;
    vram.tok_meta = st.tok_meta;
    const strata::kernels::QsaShapes s = make_nc_qsa_shapes(st.head_dim);
    strata::kernels::KvarnBlockPtrs host{};
    host.k        = st.host_k_codes;
    host.v        = st.host_v_codes;
    host.tok_meta = st.host_tok_meta;
    strata::kernels::kv_kvarn_append_batch(
        vram, st.grp_meta, st.k_stage, st.v_stage, st.meta,
        st.page_table, (int64_t)pos_start, (int64_t)T,
        k_rot_scratch, v_rot_scratch,
        st.k_bits, st.v_bits, s, (void*)stream, host);
}

void nc_kvarn_write_scratch_desc(const NcKvarnState& st,
                                 strata::kernels::KvarnAttnPool* scratch_desc,
                                 uint8_t* scratch_k, uint8_t* scratch_v, uint16_t* scratch_tok_meta,
                                 cudaStream_t stream) {
    if (!st.active() || scratch_desc == nullptr) return;
    strata::kernels::KvarnAttnPool kp{};
    kp.k_kvarn        = scratch_k;
    kp.v_kvarn        = scratch_v;
    kp.kvarn_tok_meta = scratch_tok_meta;
    kp.kvarn_grp_meta = st.grp_meta;
    kp.k_kvarn_stage  = st.k_stage;
    kp.v_kvarn_stage  = st.v_stage;
    kp.kvarn_meta     = st.meta;
    kp.k_bits         = (uint8_t)st.k_bits;
    kp.v_bits         = (uint8_t)st.v_bits;
    kp.n_head_kv      = 1;
    kp.page_size      = 1;
    strata::kernels::kv_kvarn_write_desc(scratch_desc, kp, (void*)stream);
}

namespace {
void nc_mqa_attention_kvarn_impl(const __nv_bfloat16* q,
                                 const NcKvarnState& st,
                                 const int32_t* sparse_idx, int topk,
                                 __nv_bfloat16* out,
                                 float* split_out_scratch, float* split_ml_scratch,
                                 int pos_start, int T, int n_heads,
                                 cudaStream_t stream,
                                 uint8_t* out_act_q8,
                                 bool use_host_direct,
                                 const strata::kernels::KvarnAttnPool* desc_override,
                                 float* out_f32,
                                 bool allow_tc) {
    if (T <= 0 || !st.active()) return;
    const int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot  = n_heads * st.head_dim;

    int n_splits = 1;
    if (T <= 8) n_splits = 32;  // row-invariant split count for T=1 decode and T=2..6 MTP verify
    else if (T <= 16 && max_kv >= 512) n_splits = 4;
    if (out_f32 != nullptr && n_splits > 1) {
        std::fprintf(stderr, "[nc] FATAL: nc_mqa_attention_kvarn out_f32 is unsupported when n_splits > 1 (T=%d, n_splits=%d)\n",
                     T, n_splits);
        std::fflush(stderr);
        std::abort();
    }

    const int n_hg = (n_heads + 15) >> 4;
    const strata::kernels::KvarnAttnPool* active_desc =
        desc_override ? desc_override
                      : ((use_host_direct && st.host_desc != nullptr) ? st.host_desc : st.desc);
    const int32_t* active_pt = (use_host_direct || desc_override != nullptr) ? nullptr : st.page_table;

#if !defined(STRATA_USE_HIP)
    // T <= 16 stays byte-identical on the legacy SIMT path.
    if (allow_tc && T > 16 && n_splits == 1 && st.head_dim == 256 && nc_kvarn_tc_ready(stream)) {
        k_mqa_attn_kvarn_mqa16_tc<<<(unsigned)(T * n_hg), 256, 0, stream>>>(
            q, active_desc, sparse_idx, topk,
            out, out_f32, pos_start, n_heads, active_pt);
        if (out_act_q8 != nullptr) {
            nc_require_act_q8(false, "nc_mqa_attention_kvarn", T, K_tot);
        }
        return;
    }
#else
    (void)allow_tc;
#endif

    dim3 grid((unsigned)(T * n_hg), (unsigned)n_splits);
    k_mqa_attn_kvarn_mqa16<<<grid, 512, 0, stream>>>(
        q, active_desc, sparse_idx, topk,
        out, split_out_scratch, split_ml_scratch,
        pos_start, n_heads, n_splits, active_pt, out_f32);

    if (n_splits > 1) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
        if (out_act_q8 != nullptr) nc_require_act_q8(fuse_q8, "nc_mqa_attention_kvarn", T, K_tot);
        k_mqa_attn_kvarn_merge<<<(unsigned)(T * n_heads), 256, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, n_splits,
            fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
    } else if (out_act_q8 != nullptr) {
        nc_require_act_q8(false, "nc_mqa_attention_kvarn", T, K_tot);
    }
}
}  // namespace

void nc_mqa_attention_kvarn(const __nv_bfloat16* q,
                            const NcKvarnState& st,
                            const int32_t* sparse_idx, int topk,
                            __nv_bfloat16* out,
                            float* split_out_scratch, float* split_ml_scratch,
                            int pos_start, int T, int n_heads,
                            cudaStream_t stream,
                            uint8_t* out_act_q8,
                            bool use_host_direct,
                            const strata::kernels::KvarnAttnPool* desc_override,
                            float* out_f32) {
    nc_mqa_attention_kvarn_impl(
        q, st, sparse_idx, topk, out, split_out_scratch, split_ml_scratch,
        pos_start, T, n_heads, stream, out_act_q8, use_host_direct, desc_override, out_f32, true);
}

void nc_mqa_attention_kvarn_ref(const __nv_bfloat16* q,
                                const NcKvarnState& st,
                                const int32_t* sparse_idx, int topk,
                                __nv_bfloat16* out,
                                float* split_out_scratch, float* split_ml_scratch,
                                int pos_start, int T, int n_heads,
                                cudaStream_t stream,
                                uint8_t* out_act_q8,
                                bool use_host_direct,
                                const strata::kernels::KvarnAttnPool* desc_override,
                                float* out_f32) {
    nc_mqa_attention_kvarn_impl(
        q, st, sparse_idx, topk, out, split_out_scratch, split_ml_scratch,
        pos_start, T, n_heads, stream, out_act_q8, use_host_direct, desc_override, out_f32, false);
}

}  // namespace strata::nemochonk
