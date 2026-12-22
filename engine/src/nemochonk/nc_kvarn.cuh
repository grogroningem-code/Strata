// engine/src/nemochonk/nc_kvarn.cuh - KVarN KV cache integration for Mistral 5 NemoChonk (MQA, n_kv=1, d=256).
#pragma once

#include "nc_kernels.cuh"
#include "strata/kernels/kv_kvarn.hpp"

#include <cstdint>

namespace strata::nemochonk {

// Per-DSA-layer KVarN state (n_kv_heads = 1, head_dim = 256, flat page_size = 1).
// k_codes / v_codes alias DsaCache::k_cache / DsaCache::v_cache (backed by either dev_alloc or elastic NcVmmRange).
// tok_meta, grp_meta, k_stage, v_stage, meta, and desc are small static device allocations owned by GpuCtx.
struct NcKvarnState {
    uint8_t*  k_codes  = nullptr;   // [max_ctx * 2 * slice_bytes(k_bits)]
    uint8_t*  v_codes  = nullptr;   // [max_ctx * 2 * slice_bytes(v_bits)]
    uint16_t* tok_meta = nullptr;   // [max_ctx * 2 * 4] ({K.other, 0, V.scale, V.zp} per 128-dim slice)
    uint16_t* grp_meta = nullptr;   // [n_groups * 2 * 384] ({K.scale[128], K.zp[128], V.other[128]} per slice)
    uint16_t* k_stage  = nullptr;   // [4 * 128 * 256] FP16 rotated (slot 0 = sink, slots 1..3 = tail ring)
    uint16_t* v_stage  = nullptr;   // [4 * 128 * 256] FP16 rotated
    int32_t*  meta     = nullptr;   // [4]: [0]=stage_group, [1..3]=valid group tag per tail slot (-1=invalid)
    strata::kernels::KvarnAttnPool* desc = nullptr;  // device copy of KvarnAttnPool descriptor
    // Optional --kv-resident streaming fields (all nullptr when kv_resident == 0):
    uint8_t*  host_k_codes  = nullptr;   // pinned device-mapped full [max_ctx * 2 * slice_bytes(k_bits)]
    uint8_t*  host_v_codes  = nullptr;   // pinned device-mapped full [max_ctx * 2 * slice_bytes(v_bits)]
    uint16_t* host_tok_meta = nullptr;   // pinned device-mapped full [max_ctx * 2 * 4]
    const int32_t* page_table = nullptr; // [max_ctx] logical row -> VRAM slot
    strata::kernels::KvarnAttnPool* host_desc = nullptr;  // device KvarnAttnPool pointing to host arrays for prefill
    int k_bits   = 0;
    int v_bits   = 0;
    int head_dim = 0;
    int max_ctx  = 0;

    bool active() const noexcept {
        return desc != nullptr && k_bits > 0 && v_bits > 0;
    }
    bool streamed() const noexcept {
        return page_table != nullptr && host_k_codes != nullptr;
    }
};

// Publish KvarnAttnPool device descriptor and reset metadata to position 0 (stream-ordered).
void nc_kvarn_init_state(const NcKvarnState& st, cudaStream_t stream);

// Rewind KVarN metadata/stage to `upto_pos` (0, 128-aligned, or mid-group; unseals from sealed codes if evicted).
void nc_kvarn_rewind(const NcKvarnState& st, int upto_pos, cudaStream_t stream);

// Rotate BF16 K and V [T, 256] via orthonormal 256-pt FWHT into FP32 scratch, then append/seal into KVarN cache.
void nc_kvarn_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                     const NcKvarnState& st,
                     float* k_rot_scratch, float* v_rot_scratch,
                     int pos_start, int T, cudaStream_t stream);

// Update a per-GPU device KvarnAttnPool descriptor to read sealed codes / tok_meta from flat VRAM
// scratch pointers while reusing `st`'s VRAM grp_meta, sink/tail FP16 stage, and meta.
void nc_kvarn_write_scratch_desc(const NcKvarnState& st,
                                 strata::kernels::KvarnAttnPool* scratch_desc,
                                 uint8_t* scratch_k, uint8_t* scratch_v, uint16_t* scratch_tok_meta,
                                 cudaStream_t stream);

// Sparse/full MQA attention (NoPE, n_kv=1, d=256) reading directly from KVarN sink/tail FP16 stage + sealed codes.
// Rotates Q in registers (FWHT-256), attends in rotated space, and applies inverse FWHT-256 to output.
// Optional `out_f32` writes pre-BF16 FP32 output and is supported only when n_splits == 1.
void nc_mqa_attention_kvarn(const __nv_bfloat16* q,
                            const NcKvarnState& st,
                            const int32_t* sparse_idx, int topk,
                            __nv_bfloat16* out,
                            float* split_out_scratch, float* split_ml_scratch,
                            int pos_start, int T, int n_heads,
                            cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr,
                            bool use_host_direct = false,
                            const strata::kernels::KvarnAttnPool* desc_override = nullptr,
                            float* out_f32 = nullptr);

// Reference FP32 SIMT KVarN attention entrypoint (old kernel, used by tests).
void nc_mqa_attention_kvarn_ref(const __nv_bfloat16* q,
                                const NcKvarnState& st,
                                const int32_t* sparse_idx, int topk,
                                __nv_bfloat16* out,
                                float* split_out_scratch, float* split_ml_scratch,
                                int pos_start, int T, int n_heads,
                                cudaStream_t stream,
                                uint8_t* out_act_q8 = nullptr,
                                bool use_host_direct = false,
                                const strata::kernels::KvarnAttnPool* desc_override = nullptr,
                                float* out_f32 = nullptr);

}  // namespace strata::nemochonk
