// engine/src/nemochonk/nc_tq_kernels.cuh - host API of the TQ2_T/TQK6/TQK7 (GGUF types 144/145/146)
// + Prism Hadamard-128 routed-expert kernels in nc_tq_kernels.cu.
#pragma once

#include "nc_gguf.hpp"
#include "nc_kernels.cuh"

namespace strata::nemochonk {

// ---- Native CUDA TQ2_T / TQK6 / TQK7 (GGUF types 144/145/146) + Prism Hadamard-128 Routed Experts (sm_75+) ----
void nc_tq_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                                 int M, int K, bool had_rotate, const float* d_signs,
                                 cudaStream_t stream);

using NcTqBatchedFn = void (*)(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream);

using NcTqGroupedFn = void (*)(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream);

struct NcTqDispatch {
    NcTqBatchedFn batched = nullptr;
    NcTqGroupedFn grouped = nullptr;
    NcTqGroupedFn grouped_dyn = nullptr;
    bool valid() const noexcept { return batched != nullptr && grouped != nullptr && grouped_dyn != nullptr; }
};

// Resolve GPU kernel dispatch once per layer at load (returns invalid dispatch for unsupported pairs or TQK6/TQK7 on HIP).
NcTqDispatch nc_tq_resolve_dispatch(NcQuantType w1_qtype, NcQuantType w2_qtype) noexcept;

// Number of grouped trellis calls that ran on the sm_75+ INT8 tensor-core kernels so far (tests check it for a silent DP4A fallback).
uint64_t nc_tq_imma_launches() noexcept;

void nc_tq_experts_gpu_batched(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype = NcQuantType::TQ2_T,
    NcQuantType w2_qtype = NcQuantType::TQ2_T);

// Preconditions on d_groups[0..n_groups-1]:
//  - When dynamic_groups == false: every group has count >= 1, and if total_tasks == n_groups every group has count == 1.
//  - When dynamic_groups == true: trailing groups may have count == 0 (empty pad from GPU-side routing) and n_groups is an upper bound (e.g. T * K).
//  - If n_tokens <= 4, no group has count > 4.
//  - When latent_in == nullptr and had_w1 == true, latent_act_scratch must hold one scale per 128 values, stored four times,
//    as nc_tq_quant_bf16_to_act_img(..., had_rotate=true, ...) writes it.
void nc_tq_experts_gpu_grouped(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype = NcQuantType::TQ2_T,
    NcQuantType w2_qtype = NcQuantType::TQ2_T,
    bool dynamic_groups = false);

// Reference (DP4A) grouped launcher for unit-test parity & timing.
void nc_tq_experts_gpu_grouped_ref(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype = NcQuantType::TQ2_T,
    NcQuantType w2_qtype = NcQuantType::TQ2_T);

// Reference (pre-optimization) TQ2_T batched launcher for unit-test parity verification.
void nc_tq_experts_gpu_batched_ref(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    uint8_t* latent_act_scratch, uint8_t* inter_act_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs, cudaStream_t stream);

}  // namespace strata::nemochonk
