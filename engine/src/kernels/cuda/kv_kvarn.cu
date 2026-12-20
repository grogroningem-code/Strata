// src/kernels/cuda/kv_kvarn.cu - KVarN KV cache quantization, append, and gather kernels.
//
// Adapted from Anbeeld/beellama.cpp (MIT license, commit 56969cd2, ggml/src/ggml-cuda/kvarn.cu and
// ggml/src/ggml-cpu/ops.cpp) and the KVarN paper (Variance-Normalized KV Cache Quantization).
//
// Shared-memory design for both sm_75 (RTX 2080 Ti, 48 KiB default / 64 KiB max) and sm_89 (RTX 4090 Laptop):
//   - Tile is cached in shared memory as uint16_t FP16 (32,768 B) + 7 x 128 floats (3,584 B) = 36,352 B (~35.5 KiB).
//   - Zero opt-in dynamic shared memory, zero global tile re-reads, and zero per-thread local/stack arrays
//     (satisfies tools/check_cuda_spills.py).
#include "strata/kernels/kv_kvarn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kG = KVARN_GROUP;           // 128
constexpr int kD = KVARN_RECORD_DIM;      // 128
constexpr int kIters = KVARN_SINKHORN_ITERS;  // 16
constexpr int kTileStride = kG + 2;       // 130 uint16_t = 260 B (65 banks -> 0 bank conflicts on row/col scans)

__device__ __forceinline__ int stage_slot_of(int g) {
    return g == 0 ? 0 : (1 + ((g - 1) % 3));
}

// Two-pass centered FP32 sample std over a 128-element column/row in shared memory.
// Uses cached inverse scales (sm_inv_r / sm_inv_c = expf(-log_s)) and factors the positive column/row
// scalar out of the loop, replacing 16,896 expf() calls/thread with 34 while matching BeeLlama's math.
__device__ __forceinline__ float col_sample_std(const uint16_t* __restrict__ sm_tile,
                                                const float* __restrict__ sm_inv_r,
                                                int col, float inv_c) {
    float sum = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kD; ++r) {
        sum += __half2float(__ushort_as_half(sm_tile[r * kTileStride + col])) * sm_inv_r[r];
    }
    const float mean = sum * (1.0f / (float) kD);
    float var_sum = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kD; ++r) {
        const float v = __half2float(__ushort_as_half(sm_tile[r * kTileStride + col])) * sm_inv_r[r];
        const float diff = v - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    return sqrtf(fmaxf(var_sum * (1.0f / (float) (kD - 1)), 0.0f)) * inv_c;
}

__device__ __forceinline__ float row_sample_std(const uint16_t* __restrict__ sm_tile,
                                                const float* __restrict__ sm_inv_c,
                                                int row, float inv_r) {
    float sum = 0.0f;
#pragma unroll 4
    for (int c = 0; c < kG; ++c) {
        sum += __half2float(__ushort_as_half(sm_tile[row * kTileStride + c])) * sm_inv_c[c];
    }
    const float mean = sum * (1.0f / (float) kG);
    float var_sum = 0.0f;
#pragma unroll 4
    for (int c = 0; c < kG; ++c) {
        const float v = __half2float(__ushort_as_half(sm_tile[row * kTileStride + c])) * sm_inv_c[c];
        const float diff = v - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    return sqrtf(fmaxf(var_sum * (1.0f / (float) (kG - 1)), 0.0f)) * inv_r;
}

// Core 128 x 128 KVarN Sinkhorn variance normalization + per-row asymmetric affine quantizer.
// Block: 128 threads (1 thread per row/col). Zero local arrays -> zero stack/local spills.
// Follows BeeLlama's kvarn.cu / ops.cpp exactly:
//   - unbiased sample std (n - 1 = 127), clamped to [1e-3, 1e3]
//   - log_s clamped to [-0.3, 10.0]
//   - evaluates identity candidate (log_r = log_c = 0) first, accepts iterates with imbalance <= best
// Stores quantized codes in token-major 4-cell-block order into every active destination
// (VRAM slots via page_table, authoritative host copy, prefill staging pool) and shared group vectors into grp_meta.
__device__ void kvarn_seal_tile_128x128(const uint16_t* __restrict__ stage_slot_base,
                                        uint8_t* __restrict__ vram_codes, uint16_t* __restrict__ vram_tok_meta,
                                        uint8_t* __restrict__ host_codes, uint16_t* __restrict__ host_tok_meta,
                                        uint8_t* __restrict__ stg_codes,  uint16_t* __restrict__ stg_tok_meta,
                                        uint16_t* __restrict__ grp_meta,
                                        const int32_t* __restrict__ page_table,
                                        int seal_g, bool is_v, int bits, int n_kv_heads, int head_dim,
                                        int page_size, int kvh, int slice,
                                        const float* __restrict__ rot_base = nullptr, int64_t pos0 = 0) {
    __shared__ uint16_t sm_tile[kD * kTileStride];
    __shared__ float sm_log_r[kD];
    __shared__ float sm_log_c[kG];
    __shared__ float sm_inv_r[kD];
    __shared__ float sm_inv_c[kG];
    __shared__ float sm_best_r[kD];
    __shared__ float sm_best_c[kG];
    __shared__ float sm_sd_r[kD];
    __shared__ float sm_sd_c[kG];
    __shared__ float sm_red[4][4];
    __shared__ float sm_best_imb;
    __shared__ int sm_take_best;

    const int tid = (int) threadIdx.x;  // 0..127
    const int d_base = slice * kD;

    // Load 128 x 128 tile into FP16 shared memory:
    //   K (is_v=false): row = d_in, col = tok
    //   V (is_v=true) : row = tok,  col = d_in
    if (!is_v) {
        const int d_in = tid;
        const int d = d_base + d_in;
#pragma unroll 4
        for (int tok = 0; tok < kG; ++tok) {
            const int64_t cell = (int64_t) seal_g * kG + tok;
            if (rot_base != nullptr && cell >= pos0) {
                const size_t src_off =
                    (((size_t) (cell - pos0) * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim) + (size_t) d;
                sm_tile[d_in * kTileStride + tok] = __half_as_ushort(__float2half_rn(rot_base[src_off]));
            } else {
                const size_t src_off =
                    (((size_t) tok * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim) + (size_t) d;
                sm_tile[d_in * kTileStride + tok] = stage_slot_base[src_off];
            }
        }
    } else {
        const int tok = tid;
        const int64_t cell = (int64_t) seal_g * kG + tok;
        if (rot_base != nullptr && cell >= pos0) {
            const size_t row_base =
                (((size_t) (cell - pos0) * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim) + (size_t) d_base;
#pragma unroll 4
            for (int d_in = 0; d_in < kD; ++d_in) {
                sm_tile[tok * kTileStride + d_in] = __half_as_ushort(__float2half_rn(rot_base[row_base + (size_t) d_in]));
            }
        } else {
            const size_t row_base =
                (((size_t) tok * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim) + (size_t) d_base;
#pragma unroll 4
            for (int d_in = 0; d_in < kD; ++d_in) {
                sm_tile[tok * kTileStride + d_in] = stage_slot_base[row_base + (size_t) d_in];
            }
        }
    }

    sm_log_r[tid] = 0.0f;
    sm_log_c[tid] = 0.0f;
    sm_inv_r[tid] = 1.0f;
    sm_inv_c[tid] = 1.0f;
    sm_best_r[tid] = 0.0f;
    sm_best_c[tid] = 0.0f;
    __syncthreads();

    // 4-warp parallel min/max reduction over sm_sd_c[0..127] and sm_sd_r[0..127] (bit-exact to serial loop).
    auto reduce_imbalance = [&](bool is_init) {
        float cmin = sm_sd_c[tid], cmax = cmin;
        float rmin = sm_sd_r[tid], rmax = rmin;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cmin = fminf(cmin, __shfl_xor_sync(0xffffffffu, cmin, off));
            cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
            rmin = fminf(rmin, __shfl_xor_sync(0xffffffffu, rmin, off));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        }
        const int w = tid >> 5, l = tid & 31;
        if (l == 0) {
            sm_red[w][0] = cmin; sm_red[w][1] = cmax;
            sm_red[w][2] = rmin; sm_red[w][3] = rmax;
        }
        __syncthreads();
        if (tid == 0) {
            float fcmin = sm_red[0][0], fcmax = sm_red[0][1];
            float frmin = sm_red[0][2], frmax = sm_red[0][3];
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                fcmin = fminf(fcmin, sm_red[i][0]); fcmax = fmaxf(fcmax, sm_red[i][1]);
                frmin = fminf(frmin, sm_red[i][2]); frmax = fmaxf(frmax, sm_red[i][3]);
            }
            const float imb = (fcmax / fmaxf(fcmin, 1e-8f)) + (frmax / fmaxf(frmin, 1e-8f));
            if (is_init) {
                sm_best_imb = imb;
                sm_take_best = 0;
            } else if (imb <= sm_best_imb) {
                sm_best_imb = imb;
                sm_take_best = 1;
            } else {
                sm_take_best = 0;
            }
        }
        __syncthreads();
    };

    // 0. Identity candidate (s_row = 1, s_col = 1), matching BeeLlama ops.cpp / kvarn.cu
    sm_sd_c[tid] = col_sample_std(sm_tile, sm_inv_r, tid, 1.0f);
    sm_sd_r[tid] = row_sample_std(sm_tile, sm_inv_c, tid, 1.0f);
    __syncthreads();
    reduce_imbalance(true);

#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
        // 1. Column variance pass (thread tid owns column c = tid)
        {
            const float lc = sm_log_c[tid];
            const float sd = fminf(fmaxf(col_sample_std(sm_tile, sm_inv_r, tid, sm_inv_c[tid]), 1e-3f), 1e3f);
            const float lc_new = fminf(fmaxf(lc + logf(sd), -0.3f), 10.0f);
            sm_log_c[tid] = lc_new;
            sm_inv_c[tid] = expf(-lc_new);
        }
        __syncthreads();

        // 2. Row variance pass (thread tid owns row r = tid)
        {
            const float lr = sm_log_r[tid];
            const float sd_unscaled = row_sample_std(sm_tile, sm_inv_c, tid, 1.0f);
            const float sd = fminf(fmaxf(sd_unscaled * sm_inv_r[tid], 1e-3f), 1e3f);
            const float lr_new = fminf(fmaxf(lr + logf(sd), -0.3f), 10.0f);
            const float inv_r_new = expf(-lr_new);
            sm_log_r[tid] = lr_new;
            sm_inv_r[tid] = inv_r_new;
            // sm_inv_c is unchanged in pass 2, so the post-update row std is sd_unscaled * inv_r_new.
            sm_sd_r[tid] = sd_unscaled * inv_r_new;
        }
        __syncthreads();

        // 3. Evaluate post-update imbalance (sm_sd_r already holds post-update row stds)
        sm_sd_c[tid] = col_sample_std(sm_tile, sm_inv_r, tid, sm_inv_c[tid]);
        __syncthreads();
        reduce_imbalance(false);

        if (sm_take_best) {
            sm_best_r[tid] = sm_log_r[tid];
            sm_best_c[tid] = sm_log_c[tid];
        }
        __syncthreads();
    }

    // Re-use sm_inv_r / sm_inv_c for final inverse scales (exp(-best_log))
    const float sr = expf(sm_best_r[tid]);
    const float sc = expf(sm_best_c[tid]);
    sm_inv_r[tid] = expf(-sm_best_r[tid]);
    sm_inv_c[tid] = expf(-sm_best_c[tid]);
    __syncthreads();

    // Pass 1: per-row [lo, hi] of balanced values
    const float inv_r = sm_inv_r[tid];
    float lo = 1e30f, hi = -1e30f;
#pragma unroll 4
    for (int c = 0; c < kG; ++c) {
        const float bal = __half2float(__ushort_as_half(sm_tile[tid * kTileStride + c])) * inv_r * sm_inv_c[c];
        lo = fminf(lo, bal);
        hi = fmaxf(hi, bal);
    }

    const int qmax_i = (1 << bits) - 1;
    const float qscale = fmaxf((hi - lo) / (float) qmax_i, 1e-10f);
    const int slices = head_dim / kD;
    const int slice_bytes = kv_kvarn_slice_bytes(bits);   // 64, 80, or 96 (multiples of 16 B)
    const size_t g_off = (((size_t) seal_g * (size_t) n_kv_heads + (size_t) kvh) * (size_t) slices + (size_t) slice) *
                         (size_t) (3 * kD);
    uint16_t* gm = grp_meta + g_off;

    if (!is_v) {
        // K: write per-dim scale & zp to resident grp_meta; quantize in place into disjoint row tid of sm_tile.
        gm[tid] = __half_as_ushort(__float2half_rn(sr * qscale));
        gm[kD + tid] = __half_as_ushort(__float2half_rn(sr * lo));
#pragma unroll 4
        for (int c = 0; c < kG; ++c) {
            const float bal = __half2float(__ushort_as_half(sm_tile[tid * kTileStride + c])) * inv_r * sm_inv_c[c];
            int q = (int) roundf((bal - lo) / qscale);
            q = max(0, min(qmax_i, q));
            sm_tile[tid * kTileStride + c] = (uint16_t) q;
        }
        __syncthreads();

        // Transpose role: thread tid now owns tok = tid and packs all 128 dims contiguously into slice_bytes.
        const int tok = tid;
        const int cell = seal_g * kG + tok;
        const int blk = cell / page_size;
        const int tok_in_blk = cell & (page_size - 1);
        const int phys = page_table ? page_table[blk] : blk;
        auto row_of = [&](int b) -> size_t {
            return (((size_t) b * (size_t) page_size + (size_t) tok_in_blk) * (size_t) n_kv_heads + (size_t) kvh) *
                   (size_t) slices + (size_t) slice;
        };
        const size_t r_id = row_of(blk);
        const size_t r_vram = phys >= 0 ? row_of(phys) : 0;
        uint32_t* vram_u32 = (vram_codes && phys >= 0) ? reinterpret_cast<uint32_t*>(vram_codes + r_vram * (size_t) slice_bytes) : nullptr;
        uint32_t* host_u32 = host_codes ? reinterpret_cast<uint32_t*>(host_codes + r_id * (size_t) slice_bytes) : nullptr;
        uint32_t* stg_u32  = stg_codes  ? reinterpret_cast<uint32_t*>(stg_codes  + r_id * (size_t) slice_bytes) : nullptr;

        const uint32_t kw = (uint32_t) __half_as_ushort(__float2half_rn(sc));  // {K.other[tok], 0}
        if (vram_tok_meta && phys >= 0) reinterpret_cast<uint32_t*>(vram_tok_meta + r_vram * 4)[0] = kw;
        if (host_tok_meta)              reinterpret_cast<uint32_t*>(host_tok_meta + r_id * 4)[0] = kw;
        if (stg_tok_meta)               reinterpret_cast<uint32_t*>(stg_tok_meta  + r_id * 4)[0] = kw;

        uint64_t acc = 0ull;
        int acc_bits = 0;
        int out_u32 = 0;
#pragma unroll 1
        for (int d_in = 0; d_in < kD; ++d_in) {
            const uint32_t q = (uint32_t) sm_tile[d_in * kTileStride + tok];
            acc |= ((uint64_t) q << acc_bits);
            acc_bits += bits;
            if (acc_bits >= 32) {
                const uint32_t word = (uint32_t) (acc & 0xFFFFFFFFull);
                if (vram_u32) vram_u32[out_u32] = word;
                if (host_u32) host_u32[out_u32] = word;
                if (stg_u32)  stg_u32[out_u32]  = word;
                ++out_u32;
                acc >>= 32;
                acc_bits -= 32;
            }
        }
    } else {
        // V: thread tid already owns tok = tid (row = tok, col = d_in). Write V.other[d_in] to grp_meta.
        gm[2 * kD + tid] = __half_as_ushort(__float2half_rn(sc));
        const int tok = tid;
        const int cell = seal_g * kG + tok;
        const int blk = cell / page_size;
        const int tok_in_blk = cell & (page_size - 1);
        const int phys = page_table ? page_table[blk] : blk;
        auto row_of = [&](int b) -> size_t {
            return (((size_t) b * (size_t) page_size + (size_t) tok_in_blk) * (size_t) n_kv_heads + (size_t) kvh) *
                   (size_t) slices + (size_t) slice;
        };
        const size_t r_id = row_of(blk);
        const size_t r_vram = phys >= 0 ? row_of(phys) : 0;
        uint32_t* vram_u32 = (vram_codes && phys >= 0) ? reinterpret_cast<uint32_t*>(vram_codes + r_vram * (size_t) slice_bytes) : nullptr;
        uint32_t* host_u32 = host_codes ? reinterpret_cast<uint32_t*>(host_codes + r_id * (size_t) slice_bytes) : nullptr;
        uint32_t* stg_u32  = stg_codes  ? reinterpret_cast<uint32_t*>(stg_codes  + r_id * (size_t) slice_bytes) : nullptr;

        const uint32_t v_sc_h = (uint32_t) __half_as_ushort(__float2half_rn(sr * qscale));
        const uint32_t v_zp_h = (uint32_t) __half_as_ushort(__float2half_rn(sr * lo));
        const uint32_t vw = v_sc_h | (v_zp_h << 16);  // {V.scale[tok], V.zp[tok]}
        if (vram_tok_meta && phys >= 0) reinterpret_cast<uint32_t*>(vram_tok_meta + r_vram * 4)[1] = vw;
        if (host_tok_meta)              reinterpret_cast<uint32_t*>(host_tok_meta + r_id * 4)[1] = vw;
        if (stg_tok_meta)               reinterpret_cast<uint32_t*>(stg_tok_meta  + r_id * 4)[1] = vw;

        uint64_t acc = 0ull;
        int acc_bits = 0;
        int out_u32 = 0;
#pragma unroll 1
        for (int c = 0; c < kG; ++c) {
            const float bal = __half2float(__ushort_as_half(sm_tile[tid * kTileStride + c])) * inv_r * sm_inv_c[c];
            int q = (int) roundf((bal - lo) / qscale);
            q = max(0, min(qmax_i, q));
            acc |= ((uint64_t) (uint32_t) q << acc_bits);
            acc_bits += bits;
            if (acc_bits >= 32) {
                const uint32_t word = (uint32_t) (acc & 0xFFFFFFFFull);
                if (vram_u32) vram_u32[out_u32] = word;
                if (host_u32) host_u32[out_u32] = word;
                if (stg_u32)  stg_u32[out_u32]  = word;
                ++out_u32;
                acc >>= 32;
                acc_bits -= 32;
            }
        }
    }
}

__global__ void kvarn_write_desc_kernel(KvarnAttnPool* dst, KvarnAttnPool val) {
    *dst = val;
}

__global__ void kvarn_stage_write_steps_kernel(uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                               int32_t* __restrict__ kvarn_meta,
                                               const int32_t* __restrict__ steps, int step_stride, int n,
                                               const float* __restrict__ k_rot, const float* __restrict__ v_rot,
                                               int n_kv_heads, int head_dim) {
    const int row_elems = n_kv_heads * head_dim;
    const int tok_i = (int) blockIdx.x;
    const int idx = (int) threadIdx.x + (int) blockIdx.y * (int) blockDim.x;
    if (tok_i >= n || idx >= row_elems) return;
    const int pos = steps[tok_i * step_stride + kStepPos];
    if (pos < 0) return;
    const int g = pos >> 7;
    const int tok = pos & (kG - 1);
    const int slot = stage_slot_of(g);
    const size_t dst = ((size_t) slot * kG + (size_t) tok) * (size_t) row_elems + (size_t) idx;
    const size_t src = (size_t) tok_i * (size_t) row_elems + (size_t) idx;
    k_stage[dst] = __half_as_ushort(__float2half_rn(k_rot[src]));
    v_stage[dst] = __half_as_ushort(__float2half_rn(v_rot[src]));
    if (idx == 0) {
        if (g >= 1) kvarn_meta[slot] = g;
        if (tok_i == n - 1) kvarn_meta[0] = g;
    }
}

// Graph-capturable seal kernel for verify/decode windows (n <= 16 -> crosses at most one 128-token boundary).
__global__ void kvarn_seal_steps_kernel(KvarnBlockPtrs vram, KvarnBlockPtrs host, uint16_t* __restrict__ grp_meta,
                                        const uint16_t* __restrict__ k_stage, const uint16_t* __restrict__ v_stage,
                                        const int32_t* __restrict__ page_table,
                                        const int32_t* __restrict__ steps, int step_stride, int n,
                                        int k_bits, int v_bits, int n_kv_heads, int head_dim, int page_size) {
    const int pos0 = steps[kStepPos];
    const int pos1 = steps[(n - 1) * step_stride + kStepPos];
    if (pos0 < 0 || pos1 < 0) return;
    int seal_g = -1;
    if ((pos1 & (kG - 1)) == (kG - 1)) seal_g = pos1 >> 7;
    else if ((pos0 >> 7) < (pos1 >> 7)) seal_g = pos0 >> 7;
    if (seal_g < 1) return;

    const int slices = head_dim / kD;
    const int per_side = n_kv_heads * slices;
    const int bid = (int) blockIdx.x;
    const bool is_v = bid >= per_side;
    const int local = is_v ? (bid - per_side) : bid;
    const int kvh = local / slices;
    const int sl = local % slices;
    const int bits = is_v ? v_bits : k_bits;
    const int slot = stage_slot_of(seal_g);
    const size_t slot_elems = (size_t) kG * (size_t) n_kv_heads * (size_t) head_dim;
    const uint16_t* stage_base = (is_v ? v_stage : k_stage) + (size_t) slot * slot_elems;
    kvarn_seal_tile_128x128(stage_base,
                            is_v ? vram.v : vram.k, vram.tok_meta,
                            is_v ? host.v : host.k, host.tok_meta,
                            nullptr, nullptr, grp_meta, page_table,
                            seal_g, is_v, bits, n_kv_heads, head_dim, page_size, kvh, sl);
}

__global__ void kvarn_stage_write_groups_kernel(KvKvarnAppendGroups groups,
                                                const int32_t* __restrict__ steps, int step_stride, int total_toks,
                                                const float* __restrict__ k_rot, const float* __restrict__ v_rot,
                                                int n_kv_heads, int head_dim) {
    const int row_elems = n_kv_heads * head_dim;
    const int row_pairs = row_elems >> 1;
    const int tok_i = (int) blockIdx.x;
    const int p_idx = (int) threadIdx.x + (int) blockIdx.y * (int) blockDim.x;
    if (tok_i >= total_toks || p_idx >= row_pairs) return;
    int gi = -1;
    for (int i = 0; i < groups.ng; ++i) {
        if (tok_i >= groups.group[i].first && tok_i < groups.group[i].first + groups.group[i].ntok) {
            gi = i;
            break;
        }
    }
    if (gi < 0) return;
    const auto& gr = groups.group[gi];
    const int pos = steps[tok_i * step_stride + kStepPos];
    if (pos < 0) return;
    const int g = pos >> 7;
    const int tok = pos & (kG - 1);
    const int slot = stage_slot_of(g);
    const size_t dst = ((size_t) slot * kG + (size_t) tok) * (size_t) row_elems + (size_t) (p_idx << 1);
    const size_t src = (size_t) tok_i * (size_t) row_elems + (size_t) (p_idx << 1);
    const uint32_t kpair = (uint32_t) __half_as_ushort(__float2half_rn(k_rot[src])) |
                           ((uint32_t) __half_as_ushort(__float2half_rn(k_rot[src + 1])) << 16);
    const uint32_t vpair = (uint32_t) __half_as_ushort(__float2half_rn(v_rot[src])) |
                           ((uint32_t) __half_as_ushort(__float2half_rn(v_rot[src + 1])) << 16);
    *reinterpret_cast<uint32_t*>(gr.k_stage + dst) = kpair;
    *reinterpret_cast<uint32_t*>(gr.v_stage + dst) = vpair;
    if (p_idx == 0) {
        if (g >= 1) gr.kvarn_meta[slot] = g;
        if (tok_i == gr.first + gr.ntok - 1) gr.kvarn_meta[0] = g;
    }
}

__global__ void kvarn_seal_groups_kernel(KvKvarnAppendGroups groups,
                                         const int32_t* __restrict__ steps, int step_stride,
                                         int n_kv_heads, int head_dim, int page_size) {
    const int gi = (int) blockIdx.y;
    if (gi >= groups.ng) return;
    const auto& gr = groups.group[gi];
    const int pos0 = steps[gr.first * step_stride + kStepPos];
    const int pos1 = steps[(gr.first + gr.ntok - 1) * step_stride + kStepPos];
    if (pos0 < 0 || pos1 < 0) return;
    int seal_g = -1;
    if ((pos1 & (kG - 1)) == (kG - 1)) seal_g = pos1 >> 7;
    else if ((pos0 >> 7) < (pos1 >> 7)) seal_g = pos0 >> 7;
    if (seal_g < 1) return;

    const int slices = head_dim / kD;
    const int per_side = n_kv_heads * slices;
    const int bid = (int) blockIdx.x;
    const bool is_v = bid >= per_side;
    const int local = is_v ? (bid - per_side) : bid;
    const int kvh = local / slices;
    const int sl = local % slices;
    const int bits = is_v ? (int) gr.v_bits : (int) gr.k_bits;
    const int slot = stage_slot_of(seal_g);
    const size_t slot_elems = (size_t) kG * (size_t) n_kv_heads * (size_t) head_dim;
    const uint16_t* stage_base = (is_v ? gr.v_stage : gr.k_stage) + (size_t) slot * slot_elems;
    kvarn_seal_tile_128x128(stage_base,
                            is_v ? gr.vram.v : gr.vram.k, gr.vram.tok_meta,
                            is_v ? gr.host.v : gr.host.k, gr.host.tok_meta,
                            nullptr, nullptr, gr.grp_meta, gr.page_table,
                            seal_g, is_v, bits, n_kv_heads, head_dim, page_size, kvh, sl);
}

__global__ void kvarn_stage_write_span_kernel(uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                              int32_t* __restrict__ kvarn_meta,
                                              int64_t pos_start, int count,
                                              const float* __restrict__ k_rot, const float* __restrict__ v_rot,
                                              int n_kv_heads, int head_dim) {
    const int row_elems = n_kv_heads * head_dim;
    const int tok_i = (int) blockIdx.x;
    const int idx = (int) threadIdx.x + (int) blockIdx.y * (int) blockDim.x;
    if (tok_i >= count || idx >= row_elems) return;
    const int pos = (int) (pos_start + tok_i);
    const int g = pos >> 7;
    const int tok = pos & (kG - 1);
    const int slot = stage_slot_of(g);
    const size_t dst = ((size_t) slot * kG + (size_t) tok) * (size_t) row_elems + (size_t) idx;
    const size_t src = (size_t) tok_i * (size_t) row_elems + (size_t) idx;
    k_stage[dst] = __half_as_ushort(__float2half_rn(k_rot[src]));
    v_stage[dst] = __half_as_ushort(__float2half_rn(v_rot[src]));
    if (tok_i == count - 1 && idx == 0) {
        if (g >= 1) kvarn_meta[slot] = g;
        kvarn_meta[0] = g;
    }
}

// Single-launch write of the surviving tail tokens [pos_start, pos_start + count) across at most 2 tail groups.
// Updates kvarn_meta only for groups actually touched by this span (preserving prior checkpoint rewind tags).
__global__ void kvarn_stage_write_tail_kernel(uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                              int32_t* __restrict__ kvarn_meta,
                                              int64_t pos_start, int count,
                                              const float* __restrict__ k_rot, const float* __restrict__ v_rot,
                                              int n_kv_heads, int head_dim) {
    const int row_elems = n_kv_heads * head_dim;
    const int tok_i = (int) blockIdx.x;
    const int idx = (int) threadIdx.x + (int) blockIdx.y * (int) blockDim.x;
    if (tok_i >= count || idx >= row_elems) return;
    const int pos = (int) (pos_start + tok_i);
    const int g = pos >> 7;
    const int tok = pos & (kG - 1);
    const int slot = stage_slot_of(g);
    const size_t dst = ((size_t) slot * kG + (size_t) tok) * (size_t) row_elems + (size_t) idx;
    const size_t src = (size_t) tok_i * (size_t) row_elems + (size_t) idx;
    k_stage[dst] = __half_as_ushort(__float2half_rn(k_rot[src]));
    v_stage[dst] = __half_as_ushort(__float2half_rn(v_rot[src]));
    if (tok_i == 0 && idx == 0) {
        const int g_first = (int) (pos_start >> 7);
        const int g_last = (int) ((pos_start + count - 1) >> 7);
        if (g_first >= 1) kvarn_meta[stage_slot_of(g_first)] = g_first;
        if (g_last >= 1) kvarn_meta[stage_slot_of(g_last)] = g_last;
        kvarn_meta[0] = g_last;
    }
}

__global__ void kvarn_rewind_kernel(int32_t* __restrict__ kvarn_meta, int32_t sg) {
    kvarn_meta[0] = sg;
    kvarn_meta[1] = -1;
    kvarn_meta[2] = -1;
    kvarn_meta[3] = -1;
}

// Single-block smart rewind to any token boundary `upto_cells`:
// - keeps exact FP16 stage slot intact when `kvarn_meta[slot(g_u)] == g_u` (zero loss);
// - otherwise, for non-128 `upto_cells` past sink, unseals `[g_u*128, upto_cells)` into `stage[slot(g_u)]`.
__global__ void kvarn_rewind_state_kernel(const KvarnAttnPool* __restrict__ desc, KvarnBlockPtrs host,
                                          uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                          int32_t* __restrict__ kvarn_meta, const int32_t* __restrict__ page_table,
                                          int64_t upto_cells, int n_kv_heads, int head_dim, int page_size) {
    const int tid = (int) threadIdx.x;
    if (upto_cells <= 0) {
        if (tid == 0) {
            kvarn_meta[0] = 0; kvarn_meta[1] = -1; kvarn_meta[2] = -1; kvarn_meta[3] = -1;
        }
        return;
    }
    const int g_u = (int) ((upto_cells - 1) >> 7);
    const int rem = (int) (upto_cells & (kG - 1));
    if (rem == 0 || g_u == 0) {
        if (tid == 0) {
            kvarn_meta[0] = g_u; kvarn_meta[1] = -1; kvarn_meta[2] = -1; kvarn_meta[3] = -1;
        }
        return;
    }
    const int s_u = stage_slot_of(g_u);
    __shared__ int s_exact;
    if (tid == 0) s_exact = (kvarn_meta[s_u] == g_u) ? 1 : 0;
    __syncthreads();
    if (!s_exact) {
        if (desc == nullptr || k_stage == nullptr || v_stage == nullptr) {
            if (tid == 0) {
                kvarn_meta[0] = g_u; kvarn_meta[1] = -1; kvarn_meta[2] = -1; kvarn_meta[3] = -1;
            }
            return;
        }
        KvarnAttnPool kp = *desc;
        kp.kvarn_meta = nullptr;   // force sealed-record decode for group g_u >= 1
        if (host.present()) {
            kp.k_kvarn = host.k;
            kp.v_kvarn = host.v;
            kp.kvarn_tok_meta = host.tok_meta;
        }
        for (int tok = 0; tok < rem; ++tok) {
            const int cell = g_u * kG + tok;
            const int blk = cell / page_size;
            const int phys = host.present() ? blk : (page_table ? page_table[blk] : blk);
            if (phys < 0) continue;
            for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                for (int d = tid; d < head_dim; d += (int) blockDim.x) {
                    const float kf = kv_kvarn_decode_elem(kp, false, head_dim, cell, phys, kvh, d);
                    const float vf = kv_kvarn_decode_elem(kp, true,  head_dim, cell, phys, kvh, d);
                    const size_t off = ((((size_t) s_u * kG + (size_t) tok) * (size_t) n_kv_heads + (size_t) kvh) *
                                        (size_t) head_dim) + (size_t) d;
                    k_stage[off] = __half_as_ushort(__float2half_rn(kf));
                    v_stage[off] = __half_as_ushort(__float2half_rn(vf));
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        kvarn_meta[0] = g_u;
        const int keep_prev = (s_exact && g_u >= 2) ? (g_u - 1) : -1;
        for (int s = 1; s <= 3; ++s) {
            if (s == s_u) kvarn_meta[s] = g_u;
            else if (keep_prev >= 1 && kvarn_meta[s] == keep_prev) {}
            else kvarn_meta[s] = -1;
        }
    }
}

// Seals all complete groups [seal_g0, seal_g0 + gridDim.y) of a prefill chunk in one launch (bit-identical to
// per-group sealing): tokens < pos0 read from untouched k_stage/v_stage; tokens >= pos0 read directly from k_rot/v_rot.
__global__ void kvarn_seal_batch_kernel(KvarnBlockPtrs vram, KvarnBlockPtrs host, KvarnBlockPtrs stage,
                                        uint16_t* __restrict__ grp_meta,
                                        const uint16_t* __restrict__ k_stage, const uint16_t* __restrict__ v_stage,
                                        const float* __restrict__ k_rot, const float* __restrict__ v_rot,
                                        const int32_t* __restrict__ page_table,
                                        int seal_g0, int64_t pos0, int k_bits, int v_bits,
                                        int n_kv_heads, int head_dim, int page_size) {
    const int slices = head_dim / kD;
    const int per_side = n_kv_heads * slices;
    const int bid = (int) blockIdx.x;
    const int seal_g = seal_g0 + (int) blockIdx.y;
    const bool is_v = bid >= per_side;
    const int local = is_v ? (bid - per_side) : bid;
    const int kvh = local / slices;
    const int sl = local % slices;
    const int bits = is_v ? v_bits : k_bits;
    const int slot = stage_slot_of(seal_g);
    const size_t slot_elems = (size_t) kG * (size_t) n_kv_heads * (size_t) head_dim;
    const uint16_t* stage_base = (is_v ? v_stage : k_stage) + (size_t) slot * slot_elems;
    kvarn_seal_tile_128x128(stage_base,
                            is_v ? vram.v : vram.k, vram.tok_meta,
                            is_v ? host.v : host.k, host.tok_meta,
                            is_v ? stage.v : stage.k, stage.tok_meta,
                            grp_meta, page_table,
                            seal_g, is_v, bits, n_kv_heads, head_dim, page_size, kvh, sl,
                            is_v ? v_rot : k_rot, pos0);
}

__global__ void kvarn_gather_step_kernel(const KvarnAttnPool* __restrict__ desc, const int32_t* __restrict__ page_table,
                                         const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                         int n_kv_heads, int head_dim, int page_size,
                                         uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    const int w = step[kStepWidth];
    const int sel_i = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (sel_i >= w || d >= head_dim) return;
    const int cell = ids[sel_i];
    const size_t out_off = ((size_t) sel_i * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim + (size_t) d;
    if (cell < 0) {
        k_out[out_off] = 0;
        v_out[out_off] = 0;
        return;
    }
    const int blk = cell / page_size;
    const int phys = page_table ? page_table[blk] : blk;
    const KvarnAttnPool kp = *desc;
    if (phys < 0 && (cell >> 7) != 0) {
        int dummy_slot = 0;
        if (!kv_kvarn_is_exact(kp.kvarn_meta, cell >> 7, dummy_slot)) {
            k_out[out_off] = 0;
            v_out[out_off] = 0;
            return;
        }
    }
    const float kf = kv_kvarn_decode_elem(kp, false, head_dim, cell, phys, kvh, d);
    const float vf = kv_kvarn_decode_elem(kp, true,  head_dim, cell, phys, kvh, d);
    k_out[out_off] = __half_as_ushort(__float2half_rn(kf));
    v_out[out_off] = __half_as_ushort(__float2half_rn(vf));
}

__global__ void kvarn_quantize_raw_kernel(const uint16_t* __restrict__ src_f16, uint8_t* __restrict__ dst_codes,
                                          uint16_t* __restrict__ dst_tok_meta, uint16_t* __restrict__ dst_grp_meta,
                                          bool is_v, int bits, int n_kv_heads, int head_dim) {
    const int slices = head_dim / kD;
    const int bid = (int) blockIdx.x;
    const int kvh = bid / slices;
    const int sl = bid % slices;
    kvarn_seal_tile_128x128(src_f16, dst_codes, dst_tok_meta, nullptr, nullptr, nullptr, nullptr,
                            dst_grp_meta, nullptr, 0, is_v, bits, n_kv_heads, head_dim, 4, kvh, sl);
}

__global__ void kvarn_dequantize_raw_kernel(const uint8_t* __restrict__ src_codes,
                                            const uint16_t* __restrict__ src_tok_meta,
                                            const uint16_t* __restrict__ src_grp_meta,
                                            float* __restrict__ dst_f32,
                                            bool is_v, int bits, int n_kv_heads, int head_dim) {
    const int tok = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (tok >= kG || kvh >= n_kv_heads || d >= head_dim) return;
    // Decode directly from the token-major sealed buffers (bypassing exact-sink check by setting cell = 128 + tok).
    KvarnAttnPool kp{};
    kp.k_kvarn = src_codes;
    kp.v_kvarn = src_codes;
    kp.kvarn_tok_meta = src_tok_meta;
    kp.kvarn_grp_meta = src_grp_meta - (size_t) n_kv_heads * (size_t) (head_dim / kD) * (size_t) (3 * kD);
    kp.k_bits = (uint8_t) bits;
    kp.v_bits = (uint8_t) bits;
    kp.n_head_kv = (uint8_t) n_kv_heads;
    kp.page_size = 4;
    const size_t dst_off = ((size_t) tok * (size_t) n_kv_heads + (size_t) kvh) * (size_t) head_dim + (size_t) d;
    dst_f32[dst_off] = kv_kvarn_decode_elem(kp, is_v, head_dim, kG + tok, tok >> 2, kvh, d);
}

void check_cuda(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void kv_kvarn_write_desc(KvarnAttnPool* dst, KvarnAttnPool val, void* stream) {
    if (dst == nullptr) return;
    kvarn_write_desc_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst, val);
    check_cuda("kv_kvarn_write_desc");
}

void kv_kvarn_append_steps(KvarnBlockPtrs vram, uint16_t* grp_meta,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, const int32_t* steps, int step_stride, int n,
                           const float* k_rot, const float* v_rot,
                           int k_bits, int v_bits, const QsaShapes& s, void* stream,
                           KvarnBlockPtrs host) {
    if (n <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int row_elems = (int) (s.n_head_kv * s.head_dim);
    const dim3 wgrid((unsigned) n, (unsigned) ((row_elems + 255) / 256));
    kvarn_stage_write_steps_kernel<<<wgrid, 256, 0, st>>>(
        k_stage, v_stage, kvarn_meta, steps, step_stride, n, k_rot, v_rot, (int) s.n_head_kv, (int) s.head_dim);
    const int slices = (int) (s.head_dim / kD);
    const int seal_blocks = (int) s.n_head_kv * slices * 2;
    kvarn_seal_steps_kernel<<<(unsigned) seal_blocks, kD, 0, st>>>(
        vram, host, grp_meta, k_stage, v_stage, page_table, steps, step_stride, n,
        k_bits, v_bits, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check_cuda("kv_kvarn_append_steps");
}

void kv_kvarn_append_step(KvarnBlockPtrs vram, uint16_t* grp_meta,
                          uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                          const int32_t* page_table, const int32_t* step,
                          const float* k_rot, const float* v_rot,
                          int k_bits, int v_bits, const QsaShapes& s, void* stream,
                          KvarnBlockPtrs host) {
    kv_kvarn_append_steps(vram, grp_meta, k_stage, v_stage, kvarn_meta, page_table, step, kStepCount, 1,
                          k_rot, v_rot, k_bits, v_bits, s, stream, host);
}

void kv_kvarn_append_groups(const KvKvarnAppendGroups& groups, const int32_t* steps, int step_stride,
                            const float* k_rot, const float* v_rot, int total_toks,
                            const QsaShapes& s, void* stream) {
    if (groups.ng <= 0 || total_toks <= 0) return;
    if (groups.ng > kKvKvarnMaxGroups) {
        std::fprintf(stderr, "kv_kvarn_append_groups: ng %d exceeds %d\n", groups.ng, kKvKvarnMaxGroups);
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    const int row_pairs = (int) ((s.n_head_kv * s.head_dim) >> 1);
    const dim3 wgrid((unsigned) total_toks, (unsigned) ((row_pairs + 255) / 256));
    kvarn_stage_write_groups_kernel<<<wgrid, 256, 0, st>>>(
        groups, steps, step_stride, total_toks, k_rot, v_rot, (int) s.n_head_kv, (int) s.head_dim);
    const int slices = (int) (s.head_dim / kD);
    const int seal_blocks = (int) s.n_head_kv * slices * 2;
    // One CTA per (slot, kv_head, slice, K/V): non-sealing CTAs exit in ~2 us; multiple sealing slots run in parallel.
    kvarn_seal_groups_kernel<<<dim3((unsigned) seal_blocks, (unsigned) groups.ng), kD, 0, st>>>(
        groups, steps, step_stride, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check_cuda("kv_kvarn_append_groups");
}

void kv_kvarn_append_batch(KvarnBlockPtrs vram, uint16_t* grp_meta,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, int64_t pos0, int64_t T,
                           const float* k_rot, const float* v_rot,
                           int k_bits, int v_bits, const QsaShapes& s, void* stream,
                           KvarnBlockPtrs host, KvarnBlockPtrs stage) {
    if (T <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int row_elems = (int) (s.n_head_kv * s.head_dim);
    const int slices = (int) (s.head_dim / kD);
    const int seal_blocks = (int) s.n_head_kv * slices * 2;
    // 1. Seal every complete group >= 1 finished by [pos0, pos0 + T) in ONE launch, before overwriting stage slots.
    const int64_t g_seal_first = std::max<int64_t>(1, pos0 >> 7);
    const int64_t g_seal_end = (pos0 + T) >> 7;
    if (g_seal_end > g_seal_first) {
        const dim3 sgrid((unsigned) seal_blocks, (unsigned) (g_seal_end - g_seal_first));
        kvarn_seal_batch_kernel<<<sgrid, kD, 0, st>>>(
            vram, host, stage, grp_meta, k_stage, v_stage, k_rot, v_rot, page_table,
            (int) g_seal_first, pos0, k_bits, v_bits, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    }
    // 2. Write only surviving stage tokens: sink group 0 (if touched) and the final 1-2 tail groups.
    if (pos0 < kG) {
        const int sink_count = (int) std::min<int64_t>(T, (int64_t) kG - pos0);
        const dim3 wgrid((unsigned) sink_count, (unsigned) ((row_elems + 255) / 256));
        kvarn_stage_write_span_kernel<<<wgrid, 256, 0, st>>>(
            k_stage, v_stage, kvarn_meta, pos0, sink_count, k_rot, v_rot,
            (int) s.n_head_kv, (int) s.head_dim);
    }
    const int64_t last_g = (pos0 + T - 1) >> 7;
    if (last_g >= 1) {
        const int64_t tail_lo = std::max<int64_t>(pos0, std::max<int64_t>(1, last_g - 1) << 7);
        const int64_t tail_hi = pos0 + T;
        const int tail_count = (int) (tail_hi - tail_lo);
        const int64_t tail_off = tail_lo - pos0;
        const dim3 wgrid((unsigned) tail_count, (unsigned) ((row_elems + 255) / 256));
        kvarn_stage_write_tail_kernel<<<wgrid, 256, 0, st>>>(
            k_stage, v_stage, kvarn_meta, tail_lo, tail_count,
            k_rot + (size_t) tail_off * (size_t) row_elems,
            v_rot + (size_t) tail_off * (size_t) row_elems,
            (int) s.n_head_kv, (int) s.head_dim);
    }
    check_cuda("kv_kvarn_append_batch");
}

void kv_kvarn_rewind(int32_t* kvarn_meta, int64_t upto_cells, void* stream) {
    if (kvarn_meta == nullptr) return;
    const int32_t sg = upto_cells > 0 ? (int32_t) ((upto_cells - 1) >> 7) : 0;
    kvarn_rewind_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(kvarn_meta, sg);
    check_cuda("kv_kvarn_rewind");
}

void kv_kvarn_rewind_state(const KvarnAttnPool* desc, KvarnBlockPtrs host,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, int64_t upto_cells,
                           const QsaShapes& s, void* stream) {
    if (kvarn_meta == nullptr) return;
    if (upto_cells <= 0 || (upto_cells & (kG - 1)) == 0 || ((upto_cells - 1) >> 7) == 0) {
        kv_kvarn_rewind(kvarn_meta, upto_cells, stream);
        return;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const unsigned threads = (unsigned) std::min<int64_t>(256, s.head_dim);
    kvarn_rewind_state_kernel<<<1, threads, 0, st>>>(
        desc, host, k_stage, v_stage, kvarn_meta, page_table, upto_cells,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check_cuda("kv_kvarn_rewind_state");
}

void kv_kvarn_gather_step(const KvarnAttnPool* desc, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s,
                          uint16_t* k_out, uint16_t* v_out, void* stream) {
    if (cap <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) cap, (unsigned) s.n_head_kv);
    kvarn_gather_step_kernel<<<grid, (unsigned) s.head_dim, 0, st>>>(
        desc, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_out, v_out);
    check_cuda("kv_kvarn_gather_step");
}

void kv_kvarn_quantize_group_raw(const uint16_t* src_f16, uint8_t* dst_codes,
                                 uint16_t* dst_tok_meta, uint16_t* dst_grp_meta,
                                 bool is_v, int bits, int n_kv_heads, int head_dim, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const int slices = head_dim / kD;
    kvarn_quantize_raw_kernel<<<(unsigned) (n_kv_heads * slices), kD, 0, st>>>(
        src_f16, dst_codes, dst_tok_meta, dst_grp_meta, is_v, bits, n_kv_heads, head_dim);
    check_cuda("kv_kvarn_quantize_group_raw");
}

void kv_kvarn_dequantize_group_raw(const uint8_t* src_codes, const uint16_t* src_tok_meta,
                                   const uint16_t* src_grp_meta, float* dst_f32,
                                   bool is_v, int bits, int n_kv_heads, int head_dim, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) kG, (unsigned) n_kv_heads);
    kvarn_dequantize_raw_kernel<<<grid, (unsigned) head_dim, 0, st>>>(
        src_codes, src_tok_meta, src_grp_meta, dst_f32, is_v, bits, n_kv_heads, head_dim);
    check_cuda("kv_kvarn_dequantize_group_raw");
}

}  // namespace strata::kernels
