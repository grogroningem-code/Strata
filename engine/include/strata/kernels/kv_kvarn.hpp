// include/strata/kernels/kv_kvarn.hpp - KVarN target KV cache (kvarn5 / kvarn65 / kvarn56; 4/5/6-bit K/V).
//
// Algorithm and tile format ported from Anbeeld/beellama.cpp (MIT license, commit 56969cd2) and the KVarN paper
// (Variance-Normalized KV Cache Quantization: Walsh-Hadamard rotation + 16-iteration alternating Sinkhorn
// column/row variance normalization + per-row asymmetric affine quantization + exact FP16 sink/tail).
//
// Token-major 4-cell-block layout (Slice 2 repack + Slice 4 --kv-resident streaming, bit-identical math):
//   - head_dim = 256 -> slices = 2 independent 128 x 128 tiles per KV head and 128-token group.
//   - Quantization math is identical to BeeLlama: K rows = dim_in_slice [0..127], V rows = tok_in_group [0..127].
//   - Both K and V store quantized codes in token-major order inside 4-cell indexer blocks (page_size = 4):
//       row_idx = (((phys_blk * page_size + tok_in_blk) * n_head_kv + kvh) * slices) + sl
//       k_kvarn[row_idx] : (128 * k_bits / 8) contiguous bytes (80 B for 5-bit / 1,280 B blk; 96 B for 6-bit / 1,536 B blk)
//       v_kvarn[row_idx] : (128 * v_bits / 8) contiguous bytes (80 B for 5-bit / 1,280 B blk; 96 B for 6-bit / 1,536 B blk)
//   - Per-token metadata (streamed alongside codes, 128 B per 4-cell block):
//       kvarn_tok_meta[row_idx * 4 + 0..3] = { K.other[tok], 0, V.scale[tok], V.zp[tok] }
//       (K writes u32[0], V writes u32[1]: disjoint aligned 32-bit stores, race-free).
//   - Per-group shared metadata (always resident in VRAM, 768 B per (group, kvh, sl) = 3,072 B/group):
//       kvarn_grp_meta[g_off +   0..127] = K.scale[0..127]
//       kvarn_grp_meta[g_off + 128..255] = K.zp[0..127]
//       kvarn_grp_meta[g_off + 256..383] = V.other[0..127]
//   - Stage buffer (FP16 rotated): [4][128][n_head_kv][head_dim]
//       slot 0 = permanent exact sink (group 0, tokens 0..127)
//       slots 1..3 = 3-slot rollback-safe tail ring (slot = 1 + ((g - 1) % 3) for g >= 1)
//   - Device metadata kvarn_meta[4]:
//       [0]    = current stage_group (highest group written by the latest append)
//       [1..3] = group index currently valid in tail slot 1..3 (-1 = invalid / rewound)
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#define STRATA_KVARN_HD __host__ __device__ __forceinline__
#else
#define STRATA_KVARN_HD inline
#endif

namespace strata::kernels {

constexpr int KVARN_GROUP = 128;          ///< tokens per quantized tile
constexpr int KVARN_RECORD_DIM = 128;     ///< channels per tile slice (head_dim=256 -> 2 slices)
constexpr int KVARN_SINKHORN_ITERS = 16;  ///< alternating Sinkhorn iterations
constexpr int KVARN_STAGE_GROUPS = 4;     ///< slot 0: permanent sink; slots 1..3: 3-slot rollback-safe tail ring
constexpr int KVARN_META_INTS = 4;        ///< [0]=stage_group, [1..3]=valid group tag per tail slot (-1 = invalid)

/// Pointer bundle for the 3 per-block KVarN arrays (VRAM slots, pinned host copy, or prefill staging pool).
struct KvarnBlockPtrs {
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    uint16_t* tok_meta = nullptr;
    STRATA_KVARN_HD bool present() const { return k != nullptr && v != nullptr && tok_meta != nullptr; }
};

/// Device-side pool descriptor for KVarN (pointed to by QsaAttnPools::kvarn so QsaAttnPools grows by only 8 bytes).
struct KvarnAttnPool {
    const uint8_t* k_kvarn = nullptr;
    const uint8_t* v_kvarn = nullptr;
    const uint16_t* kvarn_tok_meta = nullptr;
    const uint16_t* kvarn_grp_meta = nullptr;
    const uint16_t* k_kvarn_stage = nullptr;
    const uint16_t* v_kvarn_stage = nullptr;
    const int32_t* kvarn_meta = nullptr;
    uint8_t k_bits = 0;
    uint8_t v_bits = 0;
    uint8_t n_head_kv = 0;
    uint8_t page_size = 4;
};

STRATA_KVARN_HD int kv_kvarn_slice_bytes(int bits) {
    return (KVARN_RECORD_DIM * bits) / 8;   // 64 (4-bit), 80 (5-bit), 96 (6-bit)
}
STRATA_KVARN_HD int kv_kvarn_payload_bytes(int bits) {
    return (KVARN_RECORD_DIM * KVARN_GROUP * bits) / 8;
}
STRATA_KVARN_HD int kv_kvarn_meta_bytes() {
    return 3 * KVARN_RECORD_DIM * (int) sizeof(uint16_t);
}
STRATA_KVARN_HD int kv_kvarn_record_bytes(int bits) {
    return kv_kvarn_payload_bytes(bits) + kv_kvarn_meta_bytes();
}
STRATA_KVARN_HD int64_t kv_kvarn_num_groups(int64_t max_cells) {
    return (max_cells + KVARN_GROUP - 1) / KVARN_GROUP;
}
STRATA_KVARN_HD uint64_t kv_kvarn_block_code_bytes(const QsaShapes& s, int bits) {
    const int64_t slices = s.head_dim / KVARN_RECORD_DIM;
    return (uint64_t) s.page_size * (uint64_t) s.n_head_kv * (uint64_t) slices * (uint64_t) kv_kvarn_slice_bytes(bits);
}
STRATA_KVARN_HD uint64_t kv_kvarn_block_tok_meta_bytes(const QsaShapes& s) {
    const int64_t slices = s.head_dim / KVARN_RECORD_DIM;
    return (uint64_t) s.page_size * (uint64_t) s.n_head_kv * (uint64_t) slices * 4ull * sizeof(uint16_t);
}
STRATA_KVARN_HD uint64_t kv_kvarn_block_bytes(const QsaShapes& s, int k_bits, int v_bits) {
    return kv_kvarn_block_code_bytes(s, k_bits) + kv_kvarn_block_code_bytes(s, v_bits) +
           kv_kvarn_block_tok_meta_bytes(s);
}
STRATA_KVARN_HD uint64_t kv_kvarn_grp_meta_bytes(const QsaShapes& s, int64_t max_cells) {
    const int64_t n_groups = kv_kvarn_num_groups(max_cells);
    const int64_t slices = s.head_dim / KVARN_RECORD_DIM;
    return (uint64_t) n_groups * (uint64_t) s.n_head_kv * (uint64_t) slices *
           (uint64_t) (3 * KVARN_RECORD_DIM) * sizeof(uint16_t);
}
STRATA_KVARN_HD uint64_t kv_kvarn_stage_elems(const QsaShapes& s) {
    return (uint64_t) KVARN_STAGE_GROUPS * (uint64_t) KVARN_GROUP * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim;
}
STRATA_KVARN_HD uint64_t kv_kvarn_pool_bytes(const QsaShapes& s, int64_t slot_pages, int64_t max_cells,
                                             int k_bits, int v_bits) {
    const uint64_t blk_bytes = (uint64_t) slot_pages * kv_kvarn_block_bytes(s, k_bits, v_bits);
    const uint64_t grp_bytes = kv_kvarn_grp_meta_bytes(s, max_cells);
    const uint64_t stage_bytes = kv_kvarn_stage_elems(s) * sizeof(uint16_t) * 2ull;
    return blk_bytes + grp_bytes + stage_bytes + 256ull;   // + kvarn_meta[4] + KvarnAttnPool + alignment slack
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// True iff group `g` is currently served from the exact FP16 stage (sink slot 0 or valid tail slot 1..3).
__device__ __forceinline__ bool kv_kvarn_is_exact(const int32_t* __restrict__ kvarn_meta, int g, int& slot) {
    if (g == 0) { slot = 0; return true; }
    const int sg = kvarn_meta ? __ldg(kvarn_meta) : 0;
    if (g == sg || (g == sg - 1 && g >= 1)) {
        const int s = 1 + ((g - 1) % 3);
        if (kvarn_meta && __ldg(kvarn_meta + s) == g) {
            slot = s;
            return true;
        }
    }
    return false;
}

/// Decode one rotated element (cell, kvh, d) from exact FP16 sink/tail stage or its token-major sealed block.
__device__ __forceinline__ float kv_kvarn_decode_elem(const KvarnAttnPool& kp, bool is_v, int head_dim,
                                                      int cell, int phys_blk, int kvh, int d) {
    const int g = cell >> 7;
    const int tok = cell & (KVARN_GROUP - 1);
    const int n_kv_heads = (int) kp.n_head_kv;
    int stg_slot = 0;
    if (kv_kvarn_is_exact(kp.kvarn_meta, g, stg_slot)) {
        const uint16_t* stage = is_v ? kp.v_kvarn_stage : kp.k_kvarn_stage;
        const size_t off = ((((size_t) stg_slot * KVARN_GROUP + (size_t) tok) * (size_t) n_kv_heads + (size_t) kvh) *
                            (size_t) head_dim) + (size_t) d;
        return __half2float(__ushort_as_half(__ldg(stage + off)));
    }
    const int bits = is_v ? (int) kp.v_bits : (int) kp.k_bits;
    const int slices = head_dim / KVARN_RECORD_DIM;
    const int sl = d >> 7;
    const int d_in = d & (KVARN_RECORD_DIM - 1);
    const int ps = (int) kp.page_size;
    const int tok_in_blk = cell & (ps - 1);
    const size_t row_idx = (((size_t) phys_blk * (size_t) ps + (size_t) tok_in_blk) * (size_t) n_kv_heads +
                            (size_t) kvh) * (size_t) slices + (size_t) sl;
    const uint8_t* row_ptr = (is_v ? kp.v_kvarn : kp.k_kvarn) + row_idx * (size_t) kv_kvarn_slice_bytes(bits);
    const int bit_pos = d_in * bits;
    const int byte_pos = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    uint32_t raw = (uint32_t) __ldg(row_ptr + byte_pos);
    if (bit_off + bits > 8) raw |= ((uint32_t) __ldg(row_ptr + byte_pos + 1)) << 8;
    const uint32_t q = (raw >> bit_off) & ((1u << bits) - 1u);

    const size_t g_off = (((size_t) g * (size_t) n_kv_heads + (size_t) kvh) * (size_t) slices + (size_t) sl) *
                         (size_t) (3 * KVARN_RECORD_DIM);
    const uint16_t* gm = kp.kvarn_grp_meta + g_off;
    const uint32_t* tm32 = reinterpret_cast<const uint32_t*>(kp.kvarn_tok_meta + row_idx * 4);
    if (is_v) {
        const uint32_t vw = __ldg(tm32 + 1);
        const float sc = __half2float(__ushort_as_half((uint16_t) (vw & 0xFFFFu)));
        const float zp = __half2float(__ushort_as_half((uint16_t) (vw >> 16)));
        const float oth = __half2float(__ushort_as_half(__ldg(gm + 2 * KVARN_RECORD_DIM + d_in)));
        return fmaf((float) q, sc, zp) * oth;
    } else {
        const float sc = __half2float(__ushort_as_half(__ldg(gm + d_in)));
        const float zp = __half2float(__ushort_as_half(__ldg(gm + KVARN_RECORD_DIM + d_in)));
        const uint32_t kw = __ldg(tm32 + 0);
        const float oth = __half2float(__ushort_as_half((uint16_t) (kw & 0xFFFFu)));
        return fmaf((float) q, sc, zp) * oth;
    }
}

/// Fast 8-element contiguous decode for `d0 % 8 == 0` (exact byte boundary for 4/5/6-bit token-major codes).
/// `known_stg_slot`: -2 = check `kv_kvarn_is_exact`, -1 = known sealed, >= 0 = known exact FP16 stage slot.
__device__ __forceinline__ void kv_kvarn_decode8(const KvarnAttnPool& kp, bool is_v, int head_dim,
                                                 int cell, int phys_blk, int kvh, int d0, float* out,
                                                 int known_stg_slot = -2) {
    const int g = cell >> 7;
    const int tok = cell & (KVARN_GROUP - 1);
    const int n_kv_heads = (int) kp.n_head_kv;
    int stg_slot = known_stg_slot;
    const bool exact = (known_stg_slot == -2) ? kv_kvarn_is_exact(kp.kvarn_meta, g, stg_slot) : (known_stg_slot >= 0);
    if (exact) {
        const uint16_t* stage = is_v ? kp.v_kvarn_stage : kp.k_kvarn_stage;
        const size_t off = ((((size_t) stg_slot * KVARN_GROUP + (size_t) tok) * (size_t) n_kv_heads + (size_t) kvh) *
                            (size_t) head_dim) + (size_t) d0;
        const uint4 h4 = __ldg(reinterpret_cast<const uint4*>(stage + off));
        out[0] = __half2float(__ushort_as_half((uint16_t) (h4.x & 0xFFFFu)));
        out[1] = __half2float(__ushort_as_half((uint16_t) (h4.x >> 16)));
        out[2] = __half2float(__ushort_as_half((uint16_t) (h4.y & 0xFFFFu)));
        out[3] = __half2float(__ushort_as_half((uint16_t) (h4.y >> 16)));
        out[4] = __half2float(__ushort_as_half((uint16_t) (h4.z & 0xFFFFu)));
        out[5] = __half2float(__ushort_as_half((uint16_t) (h4.z >> 16)));
        out[6] = __half2float(__ushort_as_half((uint16_t) (h4.w & 0xFFFFu)));
        out[7] = __half2float(__ushort_as_half((uint16_t) (h4.w >> 16)));
        return;
    }
    const int bits = is_v ? (int) kp.v_bits : (int) kp.k_bits;
    const int slices = head_dim / KVARN_RECORD_DIM;
    const int sl = d0 >> 7;
    const int d_in = d0 & (KVARN_RECORD_DIM - 1);
    const int ps = (int) kp.page_size;
    const int tok_in_blk = cell & (ps - 1);
    const size_t row_idx = (((size_t) phys_blk * (size_t) ps + (size_t) tok_in_blk) * (size_t) n_kv_heads +
                            (size_t) kvh) * (size_t) slices + (size_t) sl;
    const uint8_t* row_ptr = (is_v ? kp.v_kvarn : kp.k_kvarn) + row_idx * (size_t) kv_kvarn_slice_bytes(bits);
    uint64_t pack = 0ull;
    const int grp32 = d_in >> 5;
    const int sub8 = (d_in >> 3) & 3;
    if (bits == 5) {
        // 32 dims = 20 bytes (4-byte aligned); 8 dims = 5 bytes across two 32-bit words.
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + grp32 * 20);
        const uint32_t w_lo = __ldg(p32 + sub8);
        const uint32_t w_hi = __ldg(p32 + sub8 + 1);
        pack = (((uint64_t) w_hi << 32) | (uint64_t) w_lo) >> (sub8 * 8);
    } else if (bits == 4) {
        pack = (uint64_t) __ldg(reinterpret_cast<const uint32_t*>(row_ptr + (d_in >> 1)));
    } else {
        // 32 dims = 24 bytes (4-byte aligned); 8 dims = 6 bytes at word offsets {0,1,3,4}, shifts {0,16,0,16}.
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + grp32 * 24);
        const int widx = sub8 + (sub8 >> 1);
        const uint32_t w_lo = __ldg(p32 + widx);
        const uint32_t w_hi = __ldg(p32 + widx + 1);
        pack = (((uint64_t) w_hi << 32) | (uint64_t) w_lo) >> ((sub8 & 1) << 4);
    }
    const uint32_t mask = (1u << bits) - 1u;
    const size_t g_off = (((size_t) g * (size_t) n_kv_heads + (size_t) kvh) * (size_t) slices + (size_t) sl) *
                         (size_t) (3 * KVARN_RECORD_DIM);
    const uint16_t* gm = kp.kvarn_grp_meta + g_off;
    const uint32_t* tm32 = reinterpret_cast<const uint32_t*>(kp.kvarn_tok_meta + row_idx * 4);
    if (is_v) {
        const uint32_t vw = __ldg(tm32 + 1);
        const float sc = __half2float(__ushort_as_half((uint16_t) (vw & 0xFFFFu)));
        const float zp = __half2float(__ushort_as_half((uint16_t) (vw >> 16)));
        const uint4 vo = __ldg(reinterpret_cast<const uint4*>(gm + 2 * KVARN_RECORD_DIM + d_in));
        auto dv = [&](int j, uint32_t w, int hi) {
            const float q = (float) ((pack >> (j * bits)) & mask);
            const uint16_t oh = hi ? (uint16_t) (w >> 16) : (uint16_t) (w & 0xFFFFu);
            return fmaf(q, sc, zp) * __half2float(__ushort_as_half(oh));
        };
        out[0] = dv(0, vo.x, 0); out[1] = dv(1, vo.x, 1);
        out[2] = dv(2, vo.y, 0); out[3] = dv(3, vo.y, 1);
        out[4] = dv(4, vo.z, 0); out[5] = dv(5, vo.z, 1);
        out[6] = dv(6, vo.w, 0); out[7] = dv(7, vo.w, 1);
    } else {
        const uint32_t kw = __ldg(tm32 + 0);
        const float oth = __half2float(__ushort_as_half((uint16_t) (kw & 0xFFFFu)));
        const uint4 ks = __ldg(reinterpret_cast<const uint4*>(gm + d_in));
        const uint4 kz = __ldg(reinterpret_cast<const uint4*>(gm + KVARN_RECORD_DIM + d_in));
        auto dk = [&](int j, uint32_t ws, uint32_t wz, int hi) {
            const float q = (float) ((pack >> (j * bits)) & mask);
            const uint16_t sh = hi ? (uint16_t) (ws >> 16) : (uint16_t) (ws & 0xFFFFu);
            const uint16_t zh = hi ? (uint16_t) (wz >> 16) : (uint16_t) (wz & 0xFFFFu);
            return fmaf(q, __half2float(__ushort_as_half(sh)), __half2float(__ushort_as_half(zh))) * oth;
        };
        out[0] = dk(0, ks.x, kz.x, 0); out[1] = dk(1, ks.x, kz.x, 1);
        out[2] = dk(2, ks.y, kz.y, 0); out[3] = dk(3, ks.y, kz.y, 1);
        out[4] = dk(4, ks.z, kz.z, 0); out[5] = dk(5, ks.z, kz.z, 1);
        out[6] = dk(6, ks.w, kz.w, 0); out[7] = dk(7, ks.w, kz.w, 1);
    }
}

__device__ __forceinline__ uint32_t kv_kvarn_f32x2_to_h2_bits(float a, float b) {
    const float ca = (a == a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : a;
    const float cb = (b == b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : b;
    const uint16_t ha = __half_as_ushort(__float2half_rn(ca));
    const uint16_t hb = __half_as_ushort(__float2half_rn(cb));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

/// Fast 8-element contiguous decode directly to 8 packed FP16 values (`uint4`) for `d0 % 8 == 0`.
/// Exact FP16 stage rows copy directly via one 128-bit load with zero conversion.
/// `known_stg_slot`: -2 = check `kv_kvarn_is_exact`, -1 = known sealed, >= 0 = known exact FP16 stage slot.
__device__ __forceinline__ uint4 kv_kvarn_decode8_h2(const KvarnAttnPool& kp, bool is_v, int head_dim,
                                                     int cell, int phys_blk, int kvh, int d0,
                                                     int known_stg_slot = -2) {
    const int g = cell >> 7;
    const int tok = cell & (KVARN_GROUP - 1);
    const int n_kv_heads = (int) kp.n_head_kv;
    int stg_slot = known_stg_slot;
    const bool exact = (known_stg_slot == -2) ? kv_kvarn_is_exact(kp.kvarn_meta, g, stg_slot) : (known_stg_slot >= 0);
    if (exact) {
        const uint16_t* stage = is_v ? kp.v_kvarn_stage : kp.k_kvarn_stage;
        const size_t off = ((((size_t) stg_slot * KVARN_GROUP + (size_t) tok) * (size_t) n_kv_heads + (size_t) kvh) *
                            (size_t) head_dim) + (size_t) d0;
        return __ldg(reinterpret_cast<const uint4*>(stage + off));
    }
    float dec[8];
    kv_kvarn_decode8(kp, is_v, head_dim, cell, phys_blk, kvh, d0, dec, -1);
    uint4 out_h4;
    out_h4.x = kv_kvarn_f32x2_to_h2_bits(dec[0], dec[1]);
    out_h4.y = kv_kvarn_f32x2_to_h2_bits(dec[2], dec[3]);
    out_h4.z = kv_kvarn_f32x2_to_h2_bits(dec[4], dec[5]);
    out_h4.w = kv_kvarn_f32x2_to_h2_bits(dec[6], dec[7]);
    return out_h4;
}
#endif

/// Asynchronously write a KvarnAttnPool descriptor into device memory (1-thread kernel, stream-ordered).
void kv_kvarn_write_desc(KvarnAttnPool* dst, KvarnAttnPool val, void* stream);

/// Graph-capturable append of 1 already-FWHT256-rotated token (position from device `step[kStepPos]`).
void kv_kvarn_append_step(KvarnBlockPtrs vram, uint16_t* grp_meta,
                          uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                          const int32_t* page_table, const int32_t* step,
                          const float* k_rot, const float* v_rot,
                          int k_bits, int v_bits, const QsaShapes& s, void* stream,
                          KvarnBlockPtrs host = {});

/// Graph-capturable append of `n` (1..16) already-FWHT256-rotated tokens from a verify/batch window.
void kv_kvarn_append_steps(KvarnBlockPtrs vram, uint16_t* grp_meta,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, const int32_t* steps, int step_stride, int n,
                           const float* k_rot, const float* v_rot,
                           int k_bits, int v_bits, const QsaShapes& s, void* stream,
                           KvarnBlockPtrs host = {});

/// Graph-capturable multi-slot grouped append + seal (all active batch slots in 2 launches instead of 2*ng).
inline constexpr int kKvKvarnMaxGroups = 16;
struct KvKvarnAppendGroups {
    struct Group {
        KvarnBlockPtrs vram{};
        KvarnBlockPtrs host{};
        uint16_t* grp_meta = nullptr;
        uint16_t* k_stage = nullptr;
        uint16_t* v_stage = nullptr;
        int32_t* kvarn_meta = nullptr;
        const int32_t* page_table = nullptr;
        int first = 0;
        int ntok = 0;
        uint8_t k_bits = 5;
        uint8_t v_bits = 5;
    };
    Group group[kKvKvarnMaxGroups] = {};
    int ng = 0;
};
static_assert(sizeof(KvKvarnAppendGroups) <= 2048, "CUDA kernel parameter budget");
void kv_kvarn_append_groups(const KvKvarnAppendGroups& groups, const int32_t* steps, int step_stride,
                            const float* k_rot, const float* v_rot, int total_toks,
                            const QsaShapes& s, void* stream);

/// Prefill append of `T` already-FWHT256-rotated tokens starting at `pos0`.
void kv_kvarn_append_batch(KvarnBlockPtrs vram, uint16_t* grp_meta,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, int64_t pos0, int64_t T,
                           const float* k_rot, const float* v_rot,
                           int k_bits, int v_bits, const QsaShapes& s, void* stream,
                           KvarnBlockPtrs host = {}, KvarnBlockPtrs stage = {});

/// Reset tail-slot tags to invalid (-1) and set stage_group for a state zero or 128-aligned checkpoint rewind.
void kv_kvarn_rewind(int32_t* kvarn_meta, int64_t upto_cells, void* stream);

/// Smart rewind to any token boundary `upto_cells` (128-aligned or open-group):
/// keeps exact FP16 stage slot intact when `kvarn_meta[slot(g_u)] == g_u`; otherwise unseals `[g_u*128, upto_cells)`
/// from sealed `host` (if streamed) or `desc` VRAM into `stage[slot(g_u)]` so continuation seals cleanly.
void kv_kvarn_rewind_state(const KvarnAttnPool* desc, KvarnBlockPtrs host,
                           uint16_t* k_stage, uint16_t* v_stage, int32_t* kvarn_meta,
                           const int32_t* page_table, int64_t upto_cells,
                           const QsaShapes& s, void* stream);

/// Gather + dequantize selected cells to FP16 `[cap][n_head_kv][head_dim]` (for `--no-capture` / `--dump-halves`).
void kv_kvarn_gather_step(const KvarnAttnPool* desc, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s,
                          uint16_t* k_out, uint16_t* v_out, void* stream);

/// Direct 1-group (128 tokens) token-major quantize/dequantize helpers for unit/parity tests.
void kv_kvarn_quantize_group_raw(const uint16_t* src_f16, uint8_t* dst_codes,
                                 uint16_t* dst_tok_meta, uint16_t* dst_grp_meta,
                                 bool is_v, int bits, int n_kv_heads, int head_dim, void* stream);
void kv_kvarn_dequantize_group_raw(const uint8_t* src_codes, const uint16_t* src_tok_meta,
                                   const uint16_t* src_grp_meta, float* dst_f32,
                                   bool is_v, int bits, int n_kv_heads, int head_dim, void* stream);

}  // namespace strata::kernels
