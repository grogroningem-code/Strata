// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): BF16-TC on sm_80+, FP16-TC on sm_70+, FP32-SIMT on sm < 70 (Pascal)
bool nc_device_has_bf16_tc(int dev_id);
bool nc_use_fp32_prefill(int dev_id);
int  nc_device_sm_version(int dev_id);

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// Maximum row count routed to the direct DP4A / vectorized GEMV path before switching to dequant + cuBLAS.
// Covers up to 8 concurrent decode slots without blowing sm_75 register budgets; larger batches (e.g.
// speculative verify up to 48 rows or prefill) use Tensor Core cuBLAS.
inline constexpr int NC_KQUANT_GEMV_MAX_M = 8;

// Stop immediately if a caller passes a non-null out_act_q8 that the kernel cannot populate.
inline void nc_require_act_q8(bool ok, const char* where, int T, int K) {
    if (!ok) {
        std::fprintf(stderr, "[nc] FATAL %s: cannot fill non-null out_act_q8 (T=%d K=%d max_m=%d)\n",
                     where, T, K, NC_KQUANT_GEMV_MAX_M);
        std::fflush(stderr);
        std::abort();
    }
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
};

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// Test hook for STRATA_NC_GEMV4 comparison (-1 = env default, 0 = legacy, 1 = fast, 2 = R=2 only, 3 = R=4 for M=2..4).
void nc_kquant_set_gemv4_override(int mode);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false);

// sp-mega: conv1d+SiLU + recurrence + gated o-norm of one decode token (T = 1) in one launch (bit-identical to the three launches)
void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream);

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false);
size_t nc_gdp_wy_workspace_bytes_legacy(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill_legacy(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                              const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                              const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                              const float* A_log, const float* dt_bias,
                              float* ssm_state, __nv_bfloat16* out,
                              int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                              bool neg_exp_a_prebaked = false, bool hh_outer = false);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16    = 0,
    Q8_0    = 1,
    Q4_0    = 2,
    KVARN5  = 3,
    KVARN65 = 4,
    KVARN56 = 5,
};

inline bool nc_kv_is_kvarn(NcKvType kv_type) {
    return kv_type == NcKvType::KVARN5 ||
           kv_type == NcKvType::KVARN65 ||
           kv_type == NcKvType::KVARN56;
}

inline int nc_kv_kvarn_k_bits(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::KVARN65: return 6;
        case NcKvType::KVARN5:
        case NcKvType::KVARN56: return 5;
        default:                return 0;
    }
}

inline int nc_kv_kvarn_v_bits(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::KVARN56: return 6;
        case NcKvType::KVARN5:
        case NcKvType::KVARN65: return 5;
        default:                return 0;
    }
}

// Note: for asymmetric KVarN (KVARN65 / KVARN56), returns the larger (6-bit) row size as a safe upper bound.
// Callers allocating K and V separately should use nc_kv_k_row_bytes() / nc_kv_v_row_bytes().
inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0:    return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0:    return (size_t)(head_dim / 32) * 18u;
        case NcKvType::KVARN5:  return (size_t)head_dim * 5u / 8u;
        case NcKvType::KVARN65:
        case NcKvType::KVARN56: return (size_t)head_dim * 6u / 8u;
        case NcKvType::BF16:
        default:                return (size_t)head_dim * sizeof(uint16_t);
    }
}

// Minimum split-K scratch slots required by nc_mqa_attention / nc_mqa_attention_kvarn:
// T <= 8 uses n_splits = 32 (up to 8 * 32 = 256 slots), T <= 16 uses n_splits = 4 (64 slots), T > 16 uses 1.
inline size_t nc_mqa_min_split_slots(int Tmax) noexcept {
    return std::max<size_t>((size_t)std::max(Tmax, 1), 256u);
}

inline size_t nc_kv_k_row_bytes(int head_dim, NcKvType kv_type) {
    if (nc_kv_is_kvarn(kv_type)) return ((size_t)head_dim * (size_t)nc_kv_kvarn_k_bits(kv_type)) / 8u;
    return nc_kv_row_bytes(head_dim, kv_type);
}

inline size_t nc_kv_v_row_bytes(int head_dim, NcKvType kv_type) {
    if (nc_kv_is_kvarn(kv_type)) return ((size_t)head_dim * (size_t)nc_kv_kvarn_v_bits(kv_type)) / 8u;
    return nc_kv_row_bytes(head_dim, kv_type);
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0:    return "q8_0";
        case NcKvType::Q4_0:    return "q4_0";
        case NcKvType::KVARN5:  return "kvarn5";
        case NcKvType::KVARN65: return "kvarn65";
        case NcKvType::KVARN56: return "kvarn56";
        case NcKvType::BF16:
        default:                return "bf16";
    }
}

enum class NcIdxKvType : uint8_t {
    BF16   = 0,
    Q8     = 1, // per-row symmetric int8 (idx_dim int8s + float scale, 8-byte aligned)
    KVARN5 = 2, // sealed 128-token KVarN 5-bit groups (11,008 B/group = 86 B/token) + FP16 stage
};

inline constexpr int    NC_IDX_KVARN5_GROUP        = 128;
inline constexpr int    NC_IDX_KVARN5_STAGE_GROUPS = 3;
inline constexpr size_t NC_IDX_KVARN5_GROUP_BYTES  = 128u * 86u; // 11,008 B
inline constexpr int    NC_IDX_KVARN5_META_INTS    = 4; // [0]=num_sealed_groups, [1..3]=group tag per tail slot

inline int nc_idx_kvarn5_num_groups(int tokens) noexcept {
    return (tokens > 0) ? ((tokens + NC_IDX_KVARN5_GROUP - 1) / NC_IDX_KVARN5_GROUP) : 0;
}

inline size_t nc_idx_kv_row_bytes(int idx_dim, NcIdxKvType idx_kv_type) {
    switch (idx_kv_type) {
        case NcIdxKvType::KVARN5:
            return 86u; // 11,008 B per 128-token group (idx_dim == 128)
        case NcIdxKvType::Q8:
            // idx_dim int8 values + float scale (4 B), rounded up to 8-byte alignment (136 B for idx_dim=128)
            return (((size_t)idx_dim + sizeof(float) + 7u) & ~size_t(7u));
        case NcIdxKvType::BF16:
        default:
            return (size_t)idx_dim * 2u;
    }
}

inline size_t nc_idx_kv_buffer_bytes(int tokens, int idx_dim, NcIdxKvType idx_kv_type) noexcept {
    if (tokens <= 0) return 0u;
    if (idx_kv_type == NcIdxKvType::KVARN5) {
        return (size_t)nc_idx_kvarn5_num_groups(tokens) * NC_IDX_KVARN5_GROUP_BYTES;
    }
    return (size_t)tokens * nc_idx_kv_row_bytes(idx_dim, idx_kv_type);
}

inline const char* nc_idx_kv_type_name(NcIdxKvType idx_kv_type) {
    switch (idx_kv_type) {
        case NcIdxKvType::KVARN5: return "kvarn5";
        case NcIdxKvType::Q8:     return "q8";
        case NcIdxKvType::BF16:
        default:                  return "bf16";
    }
}

// Per-DSA-layer KVarN-5 indexer state (idx_dim == 128).
// groups aliases DsaCache::idx_k_cache (dev_alloc or elastic idx_vmm), rounded up to whole 128-token groups.
// stage and meta are small per-layer, per-slot device allocations owned by GpuCtx.
struct NcIdxKvarn5State {
    uint8_t*  groups  = nullptr; // [num_groups * 11,008 B] (Kvarn5Group)
    uint16_t* stage   = nullptr; // [3 * 128 * 128] FP16 rotated rows (tail ring, slot = g % 3)
    int32_t*  meta    = nullptr; // [4]: [0]=num_sealed_groups, [1..3]=group tag per tail slot (-1=invalid)
    int       max_ctx = 0;

    bool active() const noexcept {
        return groups != nullptr && stage != nullptr && meta != nullptr;
    }
};

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16,
                        void* host_k_cache = nullptr,
                        void* host_v_cache = nullptr,
                        const int32_t* page_table = nullptr);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, void* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           NcIdxKvType idx_kv_type = NcIdxKvType::BF16);

void nc_idx_kvarn5_init_state(const NcIdxKvarn5State& st, cudaStream_t stream);
void nc_idx_kvarn5_rewind(const NcIdxKvarn5State& st, int upto_pos, cudaStream_t stream);
void nc_idx_kvarn5_append(const __nv_bfloat16* k_idx, const NcIdxKvarn5State& st,
                          int pos_start, int T, cudaStream_t stream);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const void* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false, bool scores_only = false,
                         NcIdxKvType idx_kv_type = NcIdxKvType::BF16,
                         const NcIdxKvarn5State* idx_kvarn5 = nullptr,
                         float* idx_kvarn5_q_rot = nullptr);  // nc-fastmtp: scores_only leaves the selection to the caller

// Scratch size (uint32_t elements) for nc_dsa_indexer_topk:
//   T == 1: 2052 + max_ctx uint32_t
//   T > 1:  32 tokens x (2048 hist + 8 meta + 2048 gt_buf + 16384 eq_buf) = 655,616 uint32_t (~2.50 MiB)
inline constexpr size_t NC_DSA_TOPK_BATCH_SCRATCH_U32 = 32u * (2048u + 8u + 2048u + 16384u);
inline size_t nc_dsa_topk_scratch_u32(int max_ctx) noexcept {
    return std::max<size_t>((size_t)2052 + (size_t)std::max(max_ctx, 0), NC_DSA_TOPK_BATCH_SCRATCH_U32);
}

// nc-dsa-topk-test: direct wrappers over the score and top-k paths.
void nc_dsa_topk_from_scores(const float* scores, int kv_len, int topk,
                             int32_t* topk_out, uint32_t* topk_scratch, cudaStream_t stream);
void nc_dsa_topk_radix_from_scores(const float* scores, int kv_len, int topk,
                                   int32_t* topk_out, cudaStream_t stream);
void nc_dsa_topk_batch_from_scores(const float* scores, int score_stride, int pos_start, int T, int topk,
                                   int32_t* topk_out, uint32_t* topk_scratch, cudaStream_t stream);
void nc_dsa_topk_radix_batch_from_scores(const float* scores, int score_stride, int pos_start, int T, int topk,
                                         int32_t* topk_out, cudaStream_t stream);
void nc_dsa_indexer_scores_q8_ref(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                  const void* idx_k_cache, float* score_scratch,
                                  int pos_start, int T, int idx_heads, int idx_dim, cudaStream_t stream);
bool nc_dsa_indexer_scores_q8_tc(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                 const void* idx_k_cache, float* score_scratch,
                                 int pos_start, int T, int idx_heads, int idx_dim, cudaStream_t stream);
void nc_dsa_indexer_scores_kvarn5_ref(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                      const NcIdxKvarn5State& st, float* score_scratch,
                                      int pos_start, int T, int idx_heads, int idx_dim, cudaStream_t stream);
bool nc_dsa_indexer_scores_kvarn5_tc(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                     const NcIdxKvarn5State& st, float* q_rot_scratch, float* score_scratch,
                                     int pos_start, int T, int idx_heads, int idx_dim, cudaStream_t stream);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      bool use_tc = false,
                      const int32_t* page_table = nullptr,
                      bool host_direct = false);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group (0 = empty pad for GPU-side routing)
};

// GPU-side MoE routing (all E experts resident in local VRAM, T in 1..8, T * K <= 128):
// - T == 1: fill flat task arrays for nc_tq_experts_gpu_batched (no host round-trip).
// - T == 2..8: group T * K picks by ascending expert id and ascending (t, k) within each expert,
//   splitting runs at max_group_size and zero-filling trailing groups[n_groups..T*K-1].count = 0.
void nc_moe_route_t1_tasks(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint8_t* const* d_exp_w1_ptrs,
    const uint8_t* const* d_exp_w2_ptrs,
    int E, int K,
    const uint8_t** out_w1_ptrs,
    const uint8_t** out_w2_ptrs,
    int32_t* out_tok_idx,
    float* out_weights,
    cudaStream_t stream);

void nc_moe_route_group(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint8_t* const* d_exp_w1_ptrs,
    const uint8_t* const* d_exp_w2_ptrs,
    int T, int E, int K, int max_group_size,
    GpuExpertGroup* out_groups,
    int32_t* out_tok_ids,
    float* out_weights,
    int32_t* out_n_groups,
    cudaStream_t stream);

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_argmax_prob_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_prob, cudaStream_t stream);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// MTP verify rollback: every descriptor copies `bytes` from `hist + accepted * bytes` to `dst` (one launch per GPU
// instead of four cudaMemcpyAsync per GDP block). Byte-exact.
struct NcRollbackDesc {
    void* dst;
    const void* hist;
    unsigned long long bytes;
};
void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream);

// Gather `n_rows` contiguous rows of `row_bytes` bytes each from `src` at indices `d_ids[0..n_rows-1]` into `dst`.
void nc_gather_rows(const uint8_t* src, uint8_t* dst, const int32_t* d_ids,
                    int n_rows, size_t row_bytes, cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

// sp-trunk: fused T == 1 kernels of the MoE routed branch (nc_trunk_fused.inc); bit-identical to the unfused chains
void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream);

// Vectorized (uint4) BF16 <-> FP16 casts (byte-identical to scalar reference) and scalar reference launchers for unit tests.
void nc_kq_bf16_to_f16(const __nv_bfloat16* in, __half* out, int64_t n, cudaStream_t stream);
void nc_kq_f16_to_bf16(const __half* in, __nv_bfloat16* out, int64_t n, cudaStream_t stream);
void nc_kq_bf16_to_f16_ref(const __nv_bfloat16* in, __half* out, int64_t n, cudaStream_t stream);
void nc_kq_f16_to_bf16_ref(const __half* in, __nv_bfloat16* out, int64_t n, cudaStream_t stream);

}  // namespace strata::nemochonk
