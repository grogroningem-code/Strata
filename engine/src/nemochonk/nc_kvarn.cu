// engine/src/nemochonk/nc_kvarn.cu - KVarN FWHT-256 append and sparse/full MQA attention for NemoChonk.
//
// Targets sm_75 (RTX 2080 Ti: <= 48 KiB static smem, no BF16 tensor cores, no cp.async), sm_89+, and STRATA_USE_HIP.
#include "nc_kvarn.cuh"

#include <cmath>
#include <cstdint>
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
                       const int32_t* __restrict__ page_table) {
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

void nc_mqa_attention_kvarn(const __nv_bfloat16* q,
                            const NcKvarnState& st,
                            const int32_t* sparse_idx, int topk,
                            __nv_bfloat16* out,
                            float* split_out_scratch, float* split_ml_scratch,
                            int pos_start, int T, int n_heads,
                            cudaStream_t stream,
                            uint8_t* out_act_q8,
                            bool use_host_direct) {
    if (T <= 0 || !st.active()) return;
    const int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot  = n_heads * st.head_dim;

    int n_splits = 1;
    if (T <= 8) n_splits = 32;  // row-invariant split count for T=1 decode and T=2..6 MTP verify
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    const int n_hg = (n_heads + 15) >> 4;
    dim3 grid((unsigned)(T * n_hg), (unsigned)n_splits);
    const strata::kernels::KvarnAttnPool* active_desc =
        (use_host_direct && st.host_desc != nullptr) ? st.host_desc : st.desc;
    const int32_t* active_pt = use_host_direct ? nullptr : st.page_table;
    k_mqa_attn_kvarn_mqa16<<<grid, 512, 0, stream>>>(
        q, active_desc, sparse_idx, topk,
        out, split_out_scratch, split_ml_scratch,
        pos_start, n_heads, n_splits, active_pt);

    if (n_splits > 1) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
        k_mqa_attn_kvarn_merge<<<(unsigned)(T * n_heads), 256, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, n_splits,
            fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
    }
}

}  // namespace strata::nemochonk
