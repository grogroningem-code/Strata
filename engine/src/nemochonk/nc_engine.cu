// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_kvarn.cuh"
#include "nc_kv_stream.cuh"
#include "nc_tq_kernels.cuh"
#include "nc_copy_crew.hpp"
#include "nc_draft_vocab.hpp"
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

// INT8 Tensor Core (mma.sync m8n8k16) kernels exist on NVIDIA sm_75+ (Turing and newer); off on HIP.
static inline bool nc_imma_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 75;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, TQ2_T, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool is_tq2_t  = false;
    bool had_w1    = false;
    bool had_w2    = false;
    const float* h_had_w1_signs    = nullptr;
    const float* h_had_w2_signs    = nullptr;
    const float* d_had_w1_signs    = nullptr;
    const float* d_had_w2_signs    = nullptr;
    const float* peer_had_w1_signs = nullptr;
    const float* peer_had_w2_signs = nullptr;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    NcTqDispatch tq_dispatch;
    NcTqRowFn    tq_w1_cpu_fn = nullptr;
    NcTqRowFn    tq_w2_cpu_fn = nullptr;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Maintained count of experts resident in this GPU's VRAM (expert_to_slot[e] >= 0) and per-layer
    // device pointer tables [E] for GPU-side routing (updated only at load and when a slot changes).
    int vram_resident_count = 0;
    const uint8_t** d_exp_w1_ptrs = nullptr;
    const uint8_t** d_exp_w2_ptrs = nullptr;
    std::vector<const uint8_t*> h_exp_w1_ptrs;
    std::vector<const uint8_t*> h_exp_w2_ptrs;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }

    void set_expert_slot(int e, int new_slot, cudaStream_t upload_stream = nullptr) {
        if (e < 0 || (size_t)e >= expert_to_slot.size()) return;
        const int old_slot = expert_to_slot[(size_t)e];
        if (old_slot < 0 && new_slot >= 0) ++vram_resident_count;
        else if (old_slot >= 0 && new_slot < 0) --vram_resident_count;
        expert_to_slot[(size_t)e] = new_slot;
        if (d_exp_w1_ptrs != nullptr && d_exp_w2_ptrs != nullptr && (size_t)e < h_exp_w1_ptrs.size()) {
            const uint8_t* w1p = (new_slot >= 0 && d_expert_pool != nullptr) ? gpu_w1_p(new_slot, eb) : nullptr;
            const uint8_t* w2p = (new_slot >= 0 && d_expert_pool != nullptr) ? gpu_w2_p(new_slot, eb) : nullptr;
            if (h_exp_w1_ptrs[(size_t)e] != w1p || h_exp_w2_ptrs[(size_t)e] != w2p) {
                h_exp_w1_ptrs[(size_t)e] = w1p;
                h_exp_w2_ptrs[(size_t)e] = w2p;
                if (upload_stream != nullptr) {
                    cudaMemcpyAsync(d_exp_w1_ptrs + e, &h_exp_w1_ptrs[(size_t)e], sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, upload_stream);
                    cudaMemcpyAsync(d_exp_w2_ptrs + e, &h_exp_w2_ptrs[(size_t)e], sizeof(const uint8_t*),
                                    cudaMemcpyHostToDevice, upload_stream);
                } else {
                    cudaMemcpy(d_exp_w1_ptrs + e, &h_exp_w1_ptrs[(size_t)e], sizeof(const uint8_t*),
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(d_exp_w2_ptrs + e, &h_exp_w2_ptrs[(size_t)e], sizeof(const uint8_t*),
                               cudaMemcpyHostToDevice);
                }
            }
        }
    }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    // K/V row storage: when `streamed` is true, k_cache/v_cache hold the `resident_rows` VRAM pool
    // and host_k_cache/host_v_cache (backed by host_buf) hold the full [0, max_ctx) cache in pinned host RAM.
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcKvarnState kvarn;
    // Relevance-based resident KV streaming state (--kv-resident N)
    bool streamed = false;
    int  resident_rows = 0;
    size_t row_bytes_total = 0;  // bytes copied per missed row (K + V [+ KVarN tok_meta])
    NcPinnedHostBuf host_buf;
    void* host_k_cache = nullptr;
    void* host_v_cache = nullptr;
    NcKvStreamMap stream_map;
    NcKvCopyRuns  copy_runs;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_calls = 0;
    // Indexer K cache (always kept in VRAM)
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16;
    void* idx_k_cache = nullptr;
    NcVmmRange idx_vmm;
    NcIdxKvarn5State idx_kvarn5;
};

// Single indexed K/V access point per slot for DSA attention reads.
struct NcSlotKvView {
    NcKvType kv_type = NcKvType::BF16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* host_k_cache = nullptr;
    const void* host_v_cache = nullptr;
    const NcPinnedHostBuf* host_buf = nullptr;
    const NcKvarnState* kvarn = nullptr;
    const NcKvStreamMap* stream_map = nullptr;
    const NcKvCopyRuns*  copy_runs  = nullptr;
    uint64_t* prefill_scratch_rows = nullptr;
    uint64_t* prefill_scratch_calls = nullptr;
    int pos = 0;

    bool streamed() const noexcept {
        return stream_map != nullptr && stream_map->active();
    }
};

inline NcSlotKvView make_slot_kv_view(DsaCache& dc, int pos) noexcept {
    NcSlotKvView v;
    v.kv_type               = dc.kv_type;
    v.k_cache               = dc.k_cache;
    v.v_cache               = dc.v_cache;
    v.host_k_cache          = dc.host_k_cache;
    v.host_v_cache          = dc.host_v_cache;
    v.host_buf              = dc.streamed ? &dc.host_buf : nullptr;
    v.kvarn                 = &dc.kvarn;
    v.stream_map            = dc.streamed ? &dc.stream_map : nullptr;
    v.copy_runs             = dc.streamed ? &dc.copy_runs : nullptr;
    v.prefill_scratch_rows  = dc.streamed ? &dc.prefill_scratch_rows : nullptr;
    v.prefill_scratch_calls = dc.streamed ? &dc.prefill_scratch_calls : nullptr;
    v.pos                   = pos;
    return v;
}

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 80;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

#if !defined(STRATA_USE_HIP)
static __global__ void k_nc_debug_spin_cycles(uint64_t cycles) {
    const uint64_t t0 = clock64();
    while ((uint64_t)(clock64() - t0) < cycles) {}
}
#endif

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = NC_KQUANT_GEMV_MAX_M;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    static constexpr int GPU_ROUTE_MAX_T = 8;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t expert_stream = nullptr;
    cudaEvent_t  ev_expert_ready = nullptr;
    cudaEvent_t  ev_expert_done = nullptr;
    bool         expert_stream_pending = false;
    int          expert_stream_mode = 0;  // 0: off, 1: all T, 2: T == 1 only
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=NC_KQUANT_GEMV_MAX_M DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    uint8_t*       d_exp_glat_q8 = nullptr;  // dedicated MoE grouped latent Q8_1 scratch for expert_stream (T <= 8)
    uint8_t*       d_exp_inter_q8 = nullptr; // dedicated MoE intermediate Q8_1 scratch for expert_stream (T <= 8)
    std::unordered_map<int, float*> d_had_signs; // Prism Hadamard explicit sign vectors (width -> device float*)
    const float* had_signs_for(int width) const {
        auto it = d_had_signs.find(width);
        return (it != d_had_signs.end()) ? it->second : nullptr;
    }
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;
    size_t max_float_io = 0;   // same, only F16 and F32 weights

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;
    // promotions of the last prompt layer, launched when the next layer is queued
    MoeLayerWeights*  promo_later = nullptr;
    int               promo_later_T = 0;
    uint64_t          promo_later_lru = 0;
    std::vector<int>  promo_later_cands;

    // PCIe staging ring for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW).
    // Slots [0..1] are aliased by h_cold_stage/d_cold_stage/ev_cold_copy/ev_cold_compute so T <= 8 decode
    // and T in 9..31 keep their exact path without duplicating VRAM or pinned host memory.
    static constexpr int    COLD_STAGE_BUFS          = 2;
    static constexpr size_t COLD_RING_BYTES          = 96ULL << 20;  // total device ring VRAM cap incl. d_cold_stage[0..1]
    static constexpr int    COLD_RING_MAX_BUFS       = 7;            // max device ring slots (7 * 10 * 1.376 MB <= 96 MiB)
    static constexpr int    COLD_HOST_BUFS           = 4;            // pinned host staging buffers (>= 3 for fill/H2D overlap)
    static constexpr int    COLD_ROUND_SLOTS_MAX     = 10;           // experts per streaming round
    static constexpr int    COLD_COALESCE_MAX_ROUNDS = 3;            // max already-copied rounds joined into one launch
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = INT_MAX;
    bool            cold_dec_on = false;
    int             cold_ring_bufs = 0;
    int             cold_host_bufs = 0;
    int             cold_ring_cur = 0;
    int             cold_host_cur = 0;
    int             cold_launch_cur = 0;
    uint8_t*        h_cold_ring[COLD_HOST_BUFS] = {};
    uint8_t*        d_cold_ring[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_host_h2d[COLD_HOST_BUFS] = {};
    cudaEvent_t     ev_cold_ring_copy[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_ring_compute[COLD_RING_MAX_BUFS] = {};
    cudaEvent_t     ev_cold_launch_h2d[COLD_STAGE_BUFS] = {};
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};      // non-owning alias of h_cold_ring[0..1]
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};      // non-owning alias of d_cold_ring[0..1]
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};      // non-owning alias of ev_cold_ring_copy[0..1]
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};   // non-owning alias of ev_cold_ring_compute[0..1]

    struct ColdReadyRound {
        int base = 0;
        int n_exp = 0;
        int ring_slot = 0;
    };

    struct ColdStreamer {
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        bool running = false;
        bool stop = false;
        bool job_active = false;
        bool job_done = true;
        bool abort = false;
        bool job_error = false;
        std::string error_msg;
        const uint8_t* const* expert_srcs = nullptr;
        int n_total = 0;
        size_t eb_total = 0;
        int round_slots = 0;
        int copy_delay_ms = 0;
        int fault_mask = 0;
        bool ring_free[COLD_RING_MAX_BUFS] = {};
        std::vector<ColdReadyRound> ready_q;
        size_t ready_head = 0;
        ~ColdStreamer() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                abort = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
    };
    std::unique_ptr<ColdStreamer> cold_streamer;

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;
    float*         d_idx_kvarn5_q_rot = nullptr;
    float*         d_kvarn_k_rot = nullptr;
    float*         d_kvarn_v_rot = nullptr;

    // Per-GPU prefill K/V scratch for --kv-resident (shared across all DSA layers and slots on this GPU)
    uint8_t*  d_kv_scratch_k = nullptr;
    uint8_t*  d_kv_scratch_v = nullptr;
    uint16_t* d_kv_scratch_tok_meta = nullptr;
    strata::kernels::KvarnAttnPool* d_kv_scratch_kvarn_desc = nullptr;
    int       kv_scratch_max_rows = 0;
    size_t    kv_scratch_k_row_bytes = 0;
    size_t    kv_scratch_v_row_bytes = 0;
    size_t    kv_scratch_meta_row_bytes = 0;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> expert_graphs;
    std::unordered_set<uint64_t> expert_graph_bad;
    // Rollback descriptors live per-slot in Impl::SlotState (freed in NcEngine::unload).
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    bool            latents_on_host = false;   // h_latent_in holds the latents of the queued layer
    cudaEvent_t     ev_emb_h2d[2] = {};
    cudaEvent_t     ev_streams_in = nullptr;  // this card has taken over the previous card's wide streams
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    // Pinned host ring for async GPU-route expert IDs D2H (drained on existing step stream sync).
    static constexpr int ROUTE_IDS_RING = 128;
    static constexpr int ROUTE_IDS_MAX_ELEMS = 128;
    struct PendingRouteIds {
        MoeLayerWeights* moe = nullptr;
        int ring_slot = 0;
        int T = 0;
        int K = 0;
        int promote_thresh = 0;
    };
    int32_t* h_route_ids_ring = nullptr;
    int      route_ids_cur = 0;
    std::vector<PendingRouteIds> pending_route_ids;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    NcLinearWeight draft_output_w;
    std::vector<int32_t> h_draft_vocab;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    __nv_bfloat16* d_mtp_prev_h = nullptr; // [max_slots * H] scratch for batched lookup MTP catchup
    float*         d_logits = nullptr;
    int            logits_cap = 6;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    float*         d_cand_max = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    // Per-slot elastic DSA caches are tracked in Impl::SlotState.

    // Per-GPU reusable MoE expert buckets (owned by the stage thread driving this GPU)
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void abort_cold_stream() {
        if (cold_streamer) {
            std::unique_lock<std::mutex> lk(cold_streamer->mu);
            if (cold_streamer->job_active || !cold_streamer->job_done) {
                cold_streamer->abort = true;
                cold_streamer->cv.notify_all();
                cold_streamer->cv.wait(lk, [&]() { return !cold_streamer->job_active; });
            }
            cold_streamer->ready_q.clear();
            cold_streamer->ready_head = 0;
            for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) cold_streamer->ring_free[i] = true;
        }
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
    }

    void stop_cold_streamer() {
        if (!cold_streamer) return;
        {
            std::lock_guard<std::mutex> lk(cold_streamer->mu);
            cold_streamer->stop = true;
            cold_streamer->abort = true;
        }
        cold_streamer->cv.notify_all();
        if (cold_streamer->worker.joinable()) cold_streamer->worker.join();
        cold_streamer.reset();
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
    }

    void start_cold_streamer(NcCopyCrew* crew, std::mutex* crew_mu) {
        stop_cold_streamer();
        if (cold_ring_bufs < 3 || cold_host_bufs < 3 || cold_stage_slots <= 0 || !crew) return;
        auto st = std::make_unique<ColdStreamer>();
        for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) st->ring_free[i] = true;
        st->running = true;
        ColdStreamer* sp = st.get();
        st->worker = std::thread([this, sp, crew, crew_mu]() {
            (void)cudaSetDevice(dev_id);
            for (;;) {
                std::unique_lock<std::mutex> lk(sp->mu);
                sp->cv.wait(lk, [&]() { return sp->stop || (sp->job_active && !sp->job_done); });
                if (sp->stop) break;
                const uint8_t* const* srcs_all = sp->expert_srcs;
                const int n_total = sp->n_total;
                const size_t eb_total = sp->eb_total;
                const int rslots = sp->round_slots;
                const int delay_ms = sp->copy_delay_ms;
                const int fmask = sp->fault_mask;
                int n_rounds = (rslots > 0) ? ((n_total + rslots - 1) / rslots) : 0;
                if ((fmask & 4) && n_rounds > 0) --n_rounds;  // test fault: drop last round

                cudaError_t ce = cudaSetDevice(dev_id);
                if (ce != cudaSuccess) {
                    sp->job_error = true;
                    sp->error_msg = std::string("cold streamer cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    sp->job_done = true;
                    sp->job_active = false;
                    sp->cv.notify_all();
                    continue;
                }

                for (int ri = 0; ri < n_rounds; ++ri) {
                    const int rs = cold_ring_cur;
                    sp->cv.wait(lk, [&]() { return sp->stop || sp->abort || sp->ring_free[rs]; });
                    if (sp->stop || sp->abort) break;
                    sp->ring_free[rs] = false;
                    cold_ring_cur = (rs + 1) % cold_ring_bufs;
                    const int hb = cold_host_cur;
                    cold_host_cur = (hb + 1) % cold_host_bufs;
                    lk.unlock();

                    const int base = ri * rslots;
                    const int n_exp = std::min(rslots, n_total - base);
                    ce = cudaEventSynchronize(ev_cold_host_h2d[hb]);
                    if (ce == cudaSuccess) {
                        uint8_t* dsts[COLD_ROUND_SLOTS_MAX];
                        const uint8_t* srcs[COLD_ROUND_SLOTS_MAX];
                        for (int si = 0; si < n_exp; ++si) {
                            dsts[si] = h_cold_ring[hb] + (size_t)si * eb_total;
                            srcs[si] = srcs_all[base + si];
                        }
                        {
                            std::lock_guard<std::mutex> clk(*crew_mu);
                            crew->copy(dsts, srcs, n_exp, eb_total);
                        }
                        if ((fmask & 2) || (fmask == 0 && delay_ms > 0)) {
                            const int spin_ms = (fmask & 2) ? std::max(delay_ms, 5) : delay_ms;
#if !defined(STRATA_USE_HIP)
                            int khz = 0;
                            cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev_id);
                            k_nc_debug_spin_cycles<<<1, 1, 0, copy_stream>>>((uint64_t)spin_ms * (uint64_t)std::max(khz, 100000));
#else
                            std::this_thread::sleep_for(std::chrono::milliseconds(spin_ms));
#endif
                        }
                        if (!(fmask & 1)) {
                            ce = cudaStreamWaitEvent(copy_stream, ev_cold_ring_compute[rs], 0);
                        }
                        if (ce == cudaSuccess) {
                            ce = cudaMemcpyAsync(d_cold_ring[rs], h_cold_ring[hb],
                                                 (size_t)n_exp * eb_total, cudaMemcpyHostToDevice, copy_stream);
                        }
                        if (ce == cudaSuccess) ce = cudaEventRecord(ev_cold_host_h2d[hb], copy_stream);
                        if (ce == cudaSuccess) ce = cudaEventRecord(ev_cold_ring_copy[rs], copy_stream);
                    }

                    lk.lock();
                    if (ce != cudaSuccess) {
                        sp->job_error = true;
                        sp->error_msg = std::string("cold streamer CUDA copy error: ") + cudaGetErrorString(ce);
                        sp->ring_free[rs] = true;
                        break;
                    }
                    if (sp->stop || sp->abort) {
                        sp->ring_free[rs] = true;
                        break;
                    }
                    sp->ready_q.push_back({base, n_exp, rs});
                    sp->cv.notify_all();
                }

                sp->job_done = true;
                sp->job_active = false;
                sp->cv.notify_all();
            }
        });
        cold_streamer = std::move(st);
    }

    // Frees the staging buffers of missing experts; the engine then runs without them.
    void release_cold_stage() {
        stop_cold_streamer();
        auto drop = [&](auto*& p) {
            if (!p) return;
            allocs.erase(std::remove(allocs.begin(), allocs.end(), static_cast<void*>(p)), allocs.end());
            cudaFree(p);
            p = nullptr;
        };
        for (int i = 0; i < COLD_HOST_BUFS; ++i) {
            if (ev_cold_host_h2d[i]) { cudaEventDestroy(ev_cold_host_h2d[i]); ev_cold_host_h2d[i] = nullptr; }
            if (h_cold_ring[i])      { cudaFreeHost(h_cold_ring[i]); h_cold_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_RING_MAX_BUFS; ++i) {
            if (ev_cold_ring_copy[i])    { cudaEventDestroy(ev_cold_ring_copy[i]); ev_cold_ring_copy[i] = nullptr; }
            if (ev_cold_ring_compute[i]) { cudaEventDestroy(ev_cold_ring_compute[i]); ev_cold_ring_compute[i] = nullptr; }
            drop(d_cold_ring[i]);
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            ev_cold_copy[i] = nullptr;
            ev_cold_compute[i] = nullptr;
            h_cold_stage[i] = nullptr;
            d_cold_stage[i] = nullptr;
            if (ev_cold_launch_h2d[i]) { cudaEventDestroy(ev_cold_launch_h2d[i]); ev_cold_launch_h2d[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            drop(d_cold_groups[i]);
            drop(d_cold_tok[i]);
            drop(d_cold_wt[i]);
        }
        cold_stage_slots = 0;
        cold_stage_min_t = INT_MAX;
        cold_dec_on = false;
        cold_ring_bufs = 0;
        cold_host_bufs = 0;
        cold_stage_cur = 0;
        cold_ring_cur = 0;
        cold_host_cur = 0;
        cold_launch_cur = 0;
    }

    void free_all() {
        promo_later = nullptr;
        promo_later_cands.clear();
        latents_on_host = false;
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (expert_stream) { cudaStreamSynchronize(expert_stream); expert_stream_pending = false; }
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        release_cold_stage();
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        draft_output_w = NcLinearWeight{};
        h_draft_vocab.clear();
        d_had_signs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        logits_cap = 6;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        free_host(h_route_ids_ring);
        route_ids_cur = 0;
        pending_route_ids.clear();
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : expert_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        expert_graphs.clear();
        expert_graph_bad.clear();
        // per-slot d_rb_desc freed in NcEngine::unload()
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        if (ev_expert_ready) { cudaEventDestroy(ev_expert_ready); ev_expert_ready = nullptr; }
        if (ev_expert_done) { cudaEventDestroy(ev_expert_done); ev_expert_done = nullptr; }
        h2d_groups_pending = false;
        expert_stream_pending = false;
        for (int b = 0; b < 2; ++b) {
            if (ev_emb_h2d[b]) { cudaEventDestroy(ev_emb_h2d[b]); ev_emb_h2d[b] = nullptr; }
        }
        if (ev_streams_in) { cudaEventDestroy(ev_streams_in); ev_streams_in = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (expert_stream) { cudaStreamDestroy(expert_stream); expert_stream = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    std::unordered_map<int, float*> d_had_signs; // Prism Hadamard explicit sign vectors on peer GPU
    const float* had_signs_for(int width) const {
        auto it = d_had_signs.find(width);
        return (it != d_had_signs.end()) ? it->second : nullptr;
    }
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            d_had_signs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    uint16_t* h_emb_stage[2] = {};         // double-buffered pinned embedding staging
    int       emb_stage_gpu[2] = {-1, -1}; // GPU index whose ev_emb_h2d[b] guards h_emb_stage[b]
    float*    h_streams_bridge = nullptr;  // pinned
    int       streams_bridge_gpu = -1;     // card whose ev_streams_in guards h_streams_bridge
    int       debug_streams_in_delay_ms = 0;  // test only: the next card takes the wide streams this much later
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller
    bool gpu_route_on = false;
    bool elastic_resize_in_progress = false;
    int  debug_expert_stream_delay_ms = 0;
    int  debug_cold_stream_delay_ms = 0;
    int  debug_cold_stream_fault_mask = 0;
    std::mutex copy_crew_mu;

    static bool init_moe_gpu_route_table(GpuCtx& g, MoeLayerWeights& m, std::string& err) {
        const size_t E = m.expert_to_slot.size();
        int resident = 0;
        for (size_t e = 0; e < E; ++e) {
            if (m.expert_to_slot[e] >= 0) ++resident;
        }
        m.vram_resident_count = resident;
        m.d_exp_w1_ptrs = nullptr;
        m.d_exp_w2_ptrs = nullptr;
        m.h_exp_w1_ptrs.clear();
        m.h_exp_w2_ptrs.clear();
        if (!m.is_tq2_t || !m.tq_dispatch.valid() || m.d_expert_pool == nullptr || E == 0) {
            return true;
        }
        cudaSetDevice(g.dev_id);
        m.d_exp_w1_ptrs = g.dev_alloc<const uint8_t*>(E, err);
        if (!m.d_exp_w1_ptrs) return false;
        m.d_exp_w2_ptrs = g.dev_alloc<const uint8_t*>(E, err);
        if (!m.d_exp_w2_ptrs) return false;
        m.h_exp_w1_ptrs.assign(E, nullptr);
        m.h_exp_w2_ptrs.assign(E, nullptr);
        for (size_t e = 0; e < E; ++e) {
            const int sl = m.expert_to_slot[e];
            if (sl >= 0) {
                m.h_exp_w1_ptrs[e] = m.gpu_w1_p(sl, m.eb);
                m.h_exp_w2_ptrs[e] = m.gpu_w2_p(sl, m.eb);
            }
        }
        NC_CUDA_CHECK(cudaMemcpy(m.d_exp_w1_ptrs, m.h_exp_w1_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(m.d_exp_w2_ptrs, m.h_exp_w2_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        return true;
    }

    static void drain_pending_route_ids(GpuCtx& g, NcStats& stats) {
        if (g.pending_route_ids.empty() || g.h_route_ids_ring == nullptr) {
            g.pending_route_ids.clear();
            return;
        }
        for (const auto& item : g.pending_route_ids) {
            MoeLayerWeights& m = *item.moe;
            const int E = (int)m.expert_to_slot.size();
            const int T = item.T;
            const int K = item.K;
            if (T <= GpuCtx::SINGLE_D2H_MAX_T && item.promote_thresh > 0 && !m.expert_hits.empty()) {
                if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                    for (auto& h : m.expert_hits) h >>= 1;
                }
                m.heat_rows += (uint64_t)T;
            }
            const int32_t* h_ids = g.h_route_ids_ring + (size_t)item.ring_slot * GpuCtx::ROUTE_IDS_MAX_ELEMS;
            const int N = T * K;
            for (int i = 0; i < N; ++i) {
                const int e = h_ids[i];
                if (e < 0 || e >= E) continue;
                stats.total_expert_lookups++;
                if (T == 1 && (size_t)e < m.expert_hits.size()) m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                const int slot = m.expert_to_slot[(size_t)e];
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                }
            }
        }
        g.pending_route_ids.clear();
    }

    void drain_all_pending_route_ids(NcStats& stats) {
        for (auto& g : gpus) {
            drain_pending_route_ids(g, stats);
        }
    }

    static void discard_pending_route_ids(GpuCtx& g) {
        if (g.pending_route_ids.empty() && !g.expert_stream_pending) return;
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(g.dev_id);
        if (g.expert_stream_pending && g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
        if (!g.pending_route_ids.empty() && g.stream) {
            cudaStreamSynchronize(g.stream);
        }
        if (prev_dev >= 0 && prev_dev != g.dev_id) cudaSetDevice(prev_dev);
        g.pending_route_ids.clear();
    }

    void discard_all_pending_route_ids() {
        for (auto& g : gpus) {
            discard_pending_route_ids(g);
        }
    }

    struct ScopedPendingRouteGuard {
        Impl* impl = nullptr;
        GpuCtx* gpu = nullptr;
        bool armed = true;
        explicit ScopedPendingRouteGuard(Impl* im) : impl(im) {}
        explicit ScopedPendingRouteGuard(GpuCtx* g) : gpu(g) {}
        void dismiss() noexcept { armed = false; }
        ~ScopedPendingRouteGuard() {
            if (!armed) return;
            if (gpu) discard_pending_route_ids(*gpu);
            else if (impl) impl->discard_all_pending_route_ids();
        }
    };
    int  eff_kv_resident       = 0;     // active resident rows per DSA layer (0 when off or max_ctx <= kv_resident)
    bool eff_kv_resident_lazy  = false; // true when per-slot lazy host pinning is active
    int  eff_kv_resident_chunk = 0;     // page-aligned lazy host chunk size in rows

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. Bounded by `max_entries`; when full, syncs g.stream and clears the cache before capturing.
    // A capture that fails marks the key and runs eagerly. False only when a graph launch fails.
    template <class F>
    bool run_graph_cached(GpuCtx& g,
                          std::unordered_map<uint64_t, cudaGraphExec_t>& cache,
                          std::unordered_set<uint64_t>& bad,
                          size_t max_entries,
                          uint64_t key, F&& body, NcStats& stats, std::string& err) {
        auto it = cache.find(key);
        bool captured_now = false;
        if (it == cache.end()) {
            if (bad.count(key)) { body(); return true; }
            if (max_entries > 0 && cache.size() >= max_entries) {
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : cache) if (kv.second) cudaGraphExecDestroy(kv.second);
                cache.clear();
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            (void)cudaGetLastError();
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (cudaPeekAtLastError() == cudaErrorNoKernelImageForDevice) {
                if (graph) cudaGraphDestroy(graph);
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g.dev_id) + " (" + g.dev_name +
                      ", sm_" + std::to_string(g.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g.sm_version);
                return false;
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                bad.insert(key);
                stats.cuda_graph_failures++;
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = cache.emplace(key, exec).first;
            captured_now = true;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        if (captured_now) stats.cuda_graph_captures++;
        else              stats.cuda_graph_replays++;
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int tq_expert_count = 0;
    int sk_expert_count = 0;
    NcHadamardSpec hadamard;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]
    std::chrono::steady_clock::time_point eprof_saved_at{};
    uint64_t eprof_saved_hits = 0; // hits already in the file: an idle server does not write it again

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    struct SlotState {
        std::vector<GdpState> gdp_states;       // [num_gdp_layers]
        std::vector<DsaCache> dsa_caches;       // [num_dsa_layers]
        DsaCache mtp_cache;                     // MTP layer DSA cache (when mtp.loaded)
        int mtp_pos = 0;
        __nv_bfloat16* d_saved_last_h = nullptr; // [H] on last GPU
        int cur_pos = 0;
        std::vector<int> active_tokens;
        std::vector<PrefixCheckpoint> checkpoints;
        NcPrefixKvTracker prefix_kv;
        std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
        size_t suffix_synced_len = 0;
        double mtp_accept_ema = 0.70;
        int mtp_eff_depth = 3;
        int mtp_cooldown = 0;
        // Per-GPU MTP verify rollback descriptors for this slot's GDP blocks
        std::vector<NcRollbackDesc*> d_rb_desc;
        std::vector<int> n_rb_desc;
        std::vector<size_t> rb_max_bytes;
        // Per-GPU elastic VMM tracking for this slot's DSA caches
        std::vector<std::vector<DsaCache*>> elastic_dsas;
        std::vector<int> kv_mapped_tokens;
        // Per-GPU CUDA graph cache for this slot's single-slot decode/verify segments (freed with slot state)
        std::vector<std::unordered_map<uint64_t, cudaGraphExec_t>> seg_graphs;
        std::vector<std::unordered_set<uint64_t>> seg_graph_bad;
        // Debug hook for lazy host pinning tests: fail any registration exceeding this row (-1 = off)
        int kv_debug_fail_pos = -1;
        int kv_debug_fail_layer = -1;
    };

    void destroy_slot_graphs(SlotState& sl) {
        const size_t ng = std::min(sl.seg_graphs.size(), gpus.size());
        for (size_t gi = 0; gi < ng; ++gi) {
            auto& g = gpus[gi];
            if (!sl.seg_graphs[gi].empty()) {
                cudaSetDevice(g.dev_id);
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : sl.seg_graphs[gi]) {
                    if (kv.second) cudaGraphExecDestroy(kv.second);
                }
                sl.seg_graphs[gi].clear();
            }
            if (gi < sl.seg_graph_bad.size()) sl.seg_graph_bad[gi].clear();
        }
    }

    void destroy_all_graphs() {
        for (auto& sl : slots) destroy_slot_graphs(sl);
        for (auto& g : gpus) {
            if (!g.expert_graphs.empty()) {
                cudaSetDevice(g.dev_id);
                if (g.stream) cudaStreamSynchronize(g.stream);
                for (auto& kv : g.expert_graphs) {
                    if (kv.second) cudaGraphExecDestroy(kv.second);
                }
                g.expert_graphs.clear();
            }
            g.expert_graph_bad.clear();
        }
    }
    std::vector<SlotState> slots;

    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }
    static int64_t kv_chunks_for_idx(int tokens, int idx_dim, NcIdxKvType idx_kv_type, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)nc_idx_kv_buffer_bytes(tokens, idx_dim, idx_kv_type);
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->set_expert_slot(e, -1, g.stream);
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, k_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, v_row_b, gran);
        const int64_t ci = kv_chunks_for_idx(tokens, cfg.dsa_head_dim, dc.idx_kv_type, gran);
        auto take_fn = [&]() -> uint64_t {
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_kvarn_aux(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts,
                         uint16_t* host_tok_meta_ptr, std::string& err) {
        if (!nc_kv_is_kvarn(dc.kv_type)) return true;
        const size_t slices   = (size_t)(cfg.head_dim / strata::kernels::KVARN_RECORD_DIM);
        const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
        const size_t stage_el = (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg.head_dim;
        const size_t vram_rows = dc.streamed ? (size_t)dc.resident_rows : (size_t)opts.max_ctx;
        auto& kv = dc.kvarn;
        kv.k_codes  = static_cast<uint8_t*>(dc.k_cache);
        kv.v_codes  = static_cast<uint8_t*>(dc.v_cache);
        kv.k_bits   = nc_kv_kvarn_k_bits(dc.kv_type);
        kv.v_bits   = nc_kv_kvarn_v_bits(dc.kv_type);
        kv.head_dim = cfg.head_dim;
        kv.max_ctx  = opts.max_ctx;
        if (!(kv.tok_meta = g.dev_alloc<uint16_t>(vram_rows * slices * 4u, err))) return false;
        if (!(kv.grp_meta = g.dev_alloc<uint16_t>(n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM, err))) return false;
        if (!(kv.k_stage  = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(kv.v_stage  = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(kv.meta     = g.dev_alloc<int32_t>(strata::kernels::KVARN_META_INTS, err))) return false;
        if (!(kv.desc     = g.dev_alloc<strata::kernels::KvarnAttnPool>(1, err))) return false;
        if (dc.streamed) {
            kv.host_k_codes  = static_cast<uint8_t*>(dc.host_k_cache);
            kv.host_v_codes  = static_cast<uint8_t*>(dc.host_v_cache);
            kv.host_tok_meta = host_tok_meta_ptr;
            kv.page_table    = dc.stream_map.page_table;
            if (!(kv.host_desc = g.dev_alloc<strata::kernels::KvarnAttnPool>(1, err))) return false;
        }
        nc_kvarn_init_state(kv, g.stream);
        return true;
    }

    bool alloc_idx_kvarn5_aux(GpuCtx& g, DsaCache& dc, const NcEngineOpts& opts, std::string& err) {
        if (dc.idx_kv_type != NcIdxKvType::KVARN5) return true;
        auto& ik = dc.idx_kvarn5;
        ik.groups  = static_cast<uint8_t*>(dc.idx_k_cache);
        ik.max_ctx = opts.max_ctx;
        const size_t stage_el = (size_t)NC_IDX_KVARN5_STAGE_GROUPS *
                                (size_t)NC_IDX_KVARN5_GROUP * 128u;
        if (!(ik.stage = g.dev_alloc<uint16_t>(stage_el, err))) return false;
        if (!(ik.meta  = g.dev_alloc<int32_t>(NC_IDX_KVARN5_META_INTS, err))) return false;
        nc_idx_kvarn5_init_state(ik, g.stream);
        return true;
    }

    static NcKvType resolve_layer_kv_type(int dsa_layer_idx, const NcEngineOpts& opts) {
        if (dsa_layer_idx >= 0 && dsa_layer_idx < (int)opts.kv_type_layers.size()) {
            return opts.kv_type_layers[(size_t)dsa_layer_idx];
        }
        return opts.kv_type;
    }

    static NcIdxKvType resolve_layer_idx_kv_type(int dsa_layer_idx, const NcEngineOpts& opts) {
        if (dsa_layer_idx >= 0 && dsa_layer_idx < (int)opts.idx_kv_type_layers.size()) {
            return opts.idx_kv_type_layers[(size_t)dsa_layer_idx];
        }
        return opts.idx_kv_type;
    }

    bool alloc_dsa_cache(GpuCtx& g, int gi, SlotState& sl, DsaCache& dc, const NcConfig& cfg,
                         const NcEngineOpts& opts, int active_kv_resident,
                         NcKvType layer_kv_type, NcIdxKvType layer_idx_kv_type, std::string& err) {
        dc.kv_type = layer_kv_type;
        dc.idx_kv_type = layer_idx_kv_type;
        const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t idx_buf_b = nc_idx_kv_buffer_bytes(opts.max_ctx, cfg.dsa_head_dim, dc.idx_kv_type);
        if (active_kv_resident > 0) {
            dc.streamed = true;
            dc.resident_rows = active_kv_resident;
            const bool is_kvarn = nc_kv_is_kvarn(dc.kv_type);
            const size_t slices = is_kvarn ? (size_t)(cfg.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
            const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
            dc.row_bytes_total = k_row_b + v_row_b + tok_meta_row_b;

            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)active_kv_resident * k_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)active_kv_resident * v_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>(idx_buf_b, err))) return false;

            const size_t map_b = nc_kv_stream_map_bytes(opts.max_ctx, active_kv_resident);
            uint8_t* map_arena = g.dev_alloc<uint8_t>(map_b, err);
            if (!map_arena) return false;
            dc.stream_map = nc_kv_stream_bind_map(map_arena, opts.max_ctx, active_kv_resident);
            nc_kv_stream_reset(dc.stream_map, g.stream);

            uint16_t* host_tok_meta_ptr = nullptr;
            if (eff_kv_resident_lazy) {
                const size_t row_b[3] = { k_row_b, v_row_b, tok_meta_row_b };
                const int n_reg = is_kvarn ? 3 : 2;
                if (!nc_kv_pinned_reserve_lazy(opts.max_ctx, eff_kv_resident_chunk, row_b, n_reg, dc.host_buf, err)) {
                    return false;
                }
                uint8_t* hdev = dc.host_buf.dev_ptr;
                dc.host_k_cache = hdev + dc.host_buf.reg_off[0];
                dc.host_v_cache = hdev + dc.host_buf.reg_off[1];
                host_tok_meta_ptr = is_kvarn
                    ? reinterpret_cast<uint16_t*>(hdev + dc.host_buf.reg_off[2])
                    : nullptr;
            } else {
                auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
                const size_t hk_bytes = align16((size_t)opts.max_ctx * k_row_b);
                const size_t hv_bytes = align16((size_t)opts.max_ctx * v_row_b);
                const size_t hm_bytes = is_kvarn ? align16((size_t)opts.max_ctx * tok_meta_row_b) : 0u;
                const size_t total_host_b = hk_bytes + hv_bytes + hm_bytes;
                if (!nc_kv_pinned_alloc(total_host_b, dc.host_buf, err)) return false;

                uint8_t* hdev = dc.host_buf.dev_ptr;
                dc.host_k_cache = hdev;
                dc.host_v_cache = hdev + hk_bytes;
                host_tok_meta_ptr = is_kvarn
                    ? reinterpret_cast<uint16_t*>(hdev + hk_bytes + hv_bytes)
                    : nullptr;
            }

            if (!alloc_kvarn_aux(g, dc, cfg, opts, host_tok_meta_ptr, err)) return false;
            if (!alloc_idx_kvarn5_aux(g, dc, opts, err)) return false;

            dc.copy_runs = NcKvCopyRuns{};
            dc.copy_runs.src[0] = static_cast<const uint8_t*>(dc.host_k_cache);
            dc.copy_runs.dst[0] = static_cast<uint8_t*>(dc.k_cache);
            dc.copy_runs.len[0] = (int)k_row_b;
            dc.copy_runs.src[1] = static_cast<const uint8_t*>(dc.host_v_cache);
            dc.copy_runs.dst[1] = static_cast<uint8_t*>(dc.v_cache);
            dc.copy_runs.len[1] = (int)v_row_b;
            dc.copy_runs.n = 2;
            if (is_kvarn) {
                dc.copy_runs.src[2] = reinterpret_cast<const uint8_t*>(host_tok_meta_ptr);
                dc.copy_runs.dst[2] = reinterpret_cast<uint8_t*>(dc.kvarn.tok_meta);
                dc.copy_runs.len[2] = (int)tok_meta_row_b;
                dc.copy_runs.n = 3;
            }
            return true;
        }
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * k_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * v_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>(idx_buf_b, err))) return false;
            if (!alloc_kvarn_aux(g, dc, cfg, opts, nullptr, err)) return false;
            return alloc_idx_kvarn5_aux(g, dc, opts, err);
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * k_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * v_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)idx_buf_b)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<void*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        if (!alloc_kvarn_aux(g, dc, cfg, opts, nullptr, err)) return false;
        if (!alloc_idx_kvarn5_aux(g, dc, opts, err)) return false;
        sl.elastic_dsas[(size_t)gi].push_back(&dc);
        sl.kv_mapped_tokens[(size_t)gi] = std::max(sl.kv_mapped_tokens[(size_t)gi], init_tok);
        return true;
    }

    // KVarN keeps the rows of a group that is not full yet only in its uncompressed stage. A reset gives those rows
    // up, so checkpoints that end inside such a group cannot be restored any more.
    // kv_tokens / mtp_kv_tokens cover every row written so far: a group they cover fully has been compressed.
    static void drop_unsealed_checkpoints(SlotState& sl) {
        auto uses_kvarn = [](const DsaCache& dc) {
            return nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5;
        };
        if (!uses_kvarn(sl.mtp_cache) && std::none_of(sl.dsa_caches.begin(), sl.dsa_caches.end(), uses_kvarn)) return;
        auto lost = [](int cp_pos, size_t written) {
            return (cp_pos & 127) != 0 && written < (size_t)(cp_pos | 127) + 1;
        };
        sl.checkpoints.erase(
            std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                return lost(c.pos, sl.prefix_kv.kv_tokens.size()) ||
                       lost(c.mtp_pos, sl.prefix_kv.mtp_kv_tokens.size());
            }),
            sl.checkpoints.end());
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->set_expert_slot(c, sl, g.stream);
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped_slot(SlotState& sl, int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        struct ScopedResize { bool& f; explicit ScopedResize(bool& x) : f(x) { f = true; } ~ScopedResize() { f = false; } } resize_guard(elastic_resize_in_progress);
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (sl.elastic_dsas[(size_t)gi].empty() || target <= sl.kv_mapped_tokens[(size_t)gi]) continue;
            drain_elastic_gpu(g);
            drain_pending_route_ids(g, stats);
            for (DsaCache* dc : sl.elastic_dsas[(size_t)gi]) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err)) return false;
            }
            sl.kv_mapped_tokens[(size_t)gi] = target;
        }
        return true;
    }

    void shrink_kv_to_init_slot(SlotState& sl, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        struct ScopedResize { bool& f; explicit ScopedResize(bool& x) : f(x) { f = true; } ~ScopedResize() { f = false; } } resize_guard(elastic_resize_in_progress);
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (sl.elastic_dsas[(size_t)gi].empty() || sl.kv_mapped_tokens[(size_t)gi] <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            drain_pending_route_ids(g, stats);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : sl.elastic_dsas[(size_t)gi]) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t k_row_b = nc_kv_k_row_bytes(cfg.head_dim, dc->kv_type);
                const size_t v_row_b = nc_kv_v_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, k_row_b);
                shrink_one(dc->v_vmm, v_row_b);
                {
                    const int64_t keep = kv_chunks_for_idx(init_tok, cfg.dsa_head_dim, dc->idx_kv_type, gran);
                    for (int64_t c = dc->idx_vmm.chunks() - 1; c >= keep; --c) {
                        uint64_t h = dc->idx_vmm.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                }
            }
            sl.kv_mapped_tokens[(size_t)gi] = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)sl.prefix_kv.kv_tokens.size() > init_tok) sl.prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)sl.prefix_kv.mtp_kv_tokens.size() > init_tok) sl.prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            sl.checkpoints.erase(
                std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                sl.checkpoints.end());
        }
    }

    struct KvPinSnapshot {
        int slot_idx = -1;
        std::vector<int> prev_chunks;
    };

    KvPinSnapshot snapshot_kv_host_pinned_slot(int slot_idx) const {
        KvPinSnapshot snap;
        if (slot_idx < 0 || slot_idx >= (int)slots.size()) return snap;
        snap.slot_idx = slot_idx;
        const auto& sl = slots[(size_t)slot_idx];
        snap.prev_chunks.reserve(sl.dsa_caches.size() + 1u);
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy) snap.prev_chunks.push_back(dc.host_buf.pinned_chunks);
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy) {
            snap.prev_chunks.push_back(sl.mtp_cache.host_buf.pinned_chunks);
        }
        return snap;
    }

    void restore_kv_host_pinned_slot(const KvPinSnapshot& snap) {
        if (snap.slot_idx < 0 || snap.slot_idx >= (int)slots.size()) return;
        auto& sl = slots[(size_t)snap.slot_idx];
        size_t k = 0;
        for (auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy && k < snap.prev_chunks.size()) {
                nc_kv_pinned_shrink_chunks(dc.host_buf, snap.prev_chunks[k++]);
            }
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy && k < snap.prev_chunks.size()) {
            nc_kv_pinned_shrink_chunks(sl.mtp_cache.host_buf, snap.prev_chunks[k++]);
        }
    }

    bool ensure_kv_host_pinned_slot(int slot_idx, int need_rows, std::string& err) {
        if (!eff_kv_resident_lazy || eff_kv_resident <= 0 || need_rows <= 0) return true;
        if (slot_idx < 0 || slot_idx >= (int)slots.size()) return true;
        auto& sl = slots[(size_t)slot_idx];

        std::vector<DsaCache*> caches;
        caches.reserve(sl.dsa_caches.size() + 1u);
        for (auto& dc : sl.dsa_caches) {
            if (dc.streamed && dc.host_buf.lazy) caches.push_back(&dc);
        }
        if (mtp.loaded && sl.mtp_cache.streamed && sl.mtp_cache.host_buf.lazy) {
            caches.push_back(&sl.mtp_cache);
        }
        if (caches.empty()) return true;

        std::vector<int> prev_chunks(caches.size(), 0);
        for (size_t i = 0; i < caches.size(); ++i) {
            prev_chunks[i] = caches[i]->host_buf.pinned_chunks;
        }
        for (size_t i = 0; i < caches.size(); ++i) {
            std::string inner_err;
            const int layer_fail_pos =
                (sl.kv_debug_fail_layer < 0 || sl.kv_debug_fail_layer == (int)i)
                    ? sl.kv_debug_fail_pos : -1;
            if (!nc_kv_pinned_ensure_rows(caches[i]->host_buf, need_rows, layer_fail_pos, inner_err)) {
                for (size_t j = i; j > 0; --j) {
                    nc_kv_pinned_shrink_chunks(caches[j - 1]->host_buf, prev_chunks[j - 1]);
                }
                err = "no pinned RAM left for slot " + std::to_string(slot_idx) +
                      " at position " + std::to_string(need_rows);
                if (!inner_err.empty()) err += " (" + inner_err + ")";
                return false;
            }
        }
        return true;
    }

    // Caller must synchronize all GPU streams accessing `sl` before calling.
    void shrink_kv_host_pinned_slot(SlotState& sl, int keep_rows, bool force_exact) {
        if (!eff_kv_resident_lazy || eff_kv_resident <= 0) return;
        constexpr int kHysteresisChunks = 1;
        bool any_shrunk = false;
        int new_extent = 0;

        auto shrink_dc = [&](DsaCache& dc) {
            if (!dc.streamed || !dc.host_buf.lazy || dc.host_buf.chunk_rows <= 0) return;
            const int clamped = std::max(0, std::min(keep_rows, dc.host_buf.max_rows));
            const int need_chunks = (clamped > 0)
                ? ((clamped + dc.host_buf.chunk_rows - 1) / dc.host_buf.chunk_rows) : 0;
            const int target_chunks = force_exact
                ? need_chunks
                : std::min(dc.host_buf.total_chunks, need_chunks + kHysteresisChunks);
            if (dc.host_buf.pinned_chunks > target_chunks) {
                nc_kv_pinned_shrink_chunks(dc.host_buf, target_chunks);
                const int dc_extent = std::min(dc.host_buf.max_rows, target_chunks * dc.host_buf.chunk_rows);
                new_extent = any_shrunk ? std::min(new_extent, dc_extent) : dc_extent;
                any_shrunk = true;
            }
        };

        for (auto& dc : sl.dsa_caches) shrink_dc(dc);
        if (mtp.loaded) shrink_dc(sl.mtp_cache);

        if (any_shrunk) {
            if ((int)sl.prefix_kv.kv_tokens.size() > new_extent) sl.prefix_kv.kv_tokens.resize((size_t)new_extent);
            if ((int)sl.prefix_kv.mtp_kv_tokens.size() > new_extent) sl.prefix_kv.mtp_kv_tokens.resize((size_t)new_extent);
            sl.checkpoints.erase(
                std::remove_if(sl.checkpoints.begin(), sl.checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > new_extent || c.mtp_pos > new_extent;
                }),
                sl.checkpoints.end());
        }
    }

    uint64_t slot_kv_pinned_bytes(const SlotState& sl) const {
        uint64_t sum = 0;
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed) sum += (uint64_t)dc.host_buf.pinned_bytes;
        }
        if (mtp.loaded && sl.mtp_cache.streamed) sum += (uint64_t)sl.mtp_cache.host_buf.pinned_bytes;
        return sum;
    }

    uint64_t slot_kv_reserved_bytes(const SlotState& sl) const {
        uint64_t sum = 0;
        for (const auto& dc : sl.dsa_caches) {
            if (dc.streamed) sum += (uint64_t)dc.host_buf.bytes;
        }
        if (mtp.loaded && sl.mtp_cache.streamed) sum += (uint64_t)sl.mtp_cache.host_buf.bytes;
        return sum;
    }

    static constexpr size_t kMaxCheckpoints = 4;

    static void sync_suffix_and_append(SlotState& sl, const std::vector<int>& committed, int pending_token) {
        if (!sl.suffix_drafter) return;
        if (committed.size() < sl.suffix_synced_len) {
            sl.suffix_drafter->reset();
            sl.suffix_synced_len = 0;
        }
        for (size_t i = sl.suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) sl.suffix_drafter->append((int32_t)committed[i]);
        }
        sl.suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            sl.suffix_drafter->append((int32_t)pending_token);
            sl.suffix_synced_len += 1;
        }
    }

    std::unique_ptr<BatchSamplePool> emb_pool;  // built on the first long prompt

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        constexpr int ROWS = 64;
        if (T < 4 * ROWS) {
            stage_token_embedding_rows(ids, 0, T, H, V, dst_bf16);
            return;
        }
        if (!emb_pool) {
            const int hw = (int)std::thread::hardware_concurrency();
            emb_pool = std::make_unique<BatchSamplePool>(std::clamp(hw / 2, 1, 8));
        }
        emb_pool->run((size_t)((T + ROWS - 1) / ROWS), [&](size_t k) {
            const int t0 = (int)k * ROWS;
            stage_token_embedding_rows(ids, t0, std::min(T, t0 + ROWS), H, V, dst_bf16);
        });
    }

    void stage_token_embedding_rows(const int* ids, int t0, int t1, int H, int V, uint16_t* dst_bf16) const {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = t0; t < t1; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            float stack_tmp[4096];
            std::vector<float> heap_tmp;
            float* tmp = stack_tmp;
            if (H > 4096) {
                heap_tmp.resize((size_t)H);
                tmp = heap_tmp.data();
            }
            for (int t = t0; t < t1; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tmp, H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            }
        }
    }

    PeerCtx peer;
    bool peer_direct_signal = false;

    // Two-stage 2-GPU decode pipeline (--pipeline 1): one worker thread per GPU stage, double-buffered handoff.
    struct PipeWorker {
        std::thread thr;
        std::mutex mu;
        std::condition_variable cv_go;
        std::condition_variable cv_done;
        std::function<void()> task;
        bool busy = false;
        bool stop = false;

        void start() {
            stop = false;
            busy = false;
            thr = std::thread([this]() {
                while (true) {
                    std::function<void()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || busy; });
                        if (stop && !busy) return;
                        fn = std::move(task);
                    }
                    if (fn) fn();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        task = nullptr;
                        busy = false;
                    }
                    cv_done.notify_one();
                }
            });
        }

        void launch(std::function<void()> fn) {
            {
                std::lock_guard<std::mutex> lk(mu);
                task = std::move(fn);
                busy = true;
            }
            cv_go.notify_one();
        }

        void wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return !busy; });
        }

        void shutdown() {
            if (!thr.joinable()) return;
            wait();
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_one();
            thr.join();
        }
    };

    struct PipeGroupMeta {
        int buf = 0;
        std::vector<int> slot_ids;
        std::vector<int> tok_ids;
        std::vector<int> logit_row_of_item;
        std::vector<int> argmax_row_of_item;
        std::vector<int> filt_row_of_item;
        std::vector<int> d_logit_row_of_item;
        int n_full_logits = 0;
        int n_argmax = 0;
        int n_filt = 0;
        bool d2h_pending = false;
    };

    struct PipeState {
        bool eligible = false;
        bool fallback_logged = false;
        int max_rows = 0;
        int pf_piece_rows = 0;
        std::function<bool()> pf_yield;  // set_prefill_yield
        size_t extra_vram_g1_bytes = 0;

        float*   d_streams[2] = {};      // [max(max_rows, pf_piece_rows) * R * H] on GPU1 ([0] aliases g1.d_streams)
        float*   h_bridge[2] = {};       // pinned host [max(max_rows, pf_piece_rows) * R * H], only when !p2p && dev0 != dev1
        bool     h_bridge_owned[2] = {}; // false when aliasing impl_->h_streams_bridge
        float*   d_logits[2] = {};       // [0] aliases g1.d_logits; [1] owned via g1.dev_alloc [max_rows * V]
        float*   h_logits[2] = {};       // pinned host [max_rows * V]
        static constexpr int kPipeMaxCand = 1024;
        static constexpr int kPipeArgmaxPad = 64; // nc_argmax_f32 uses 33 scratch slots
        int32_t* d_argmax_id[2] = {};    // [max_rows] on GPU1 (owned via g1.dev_alloc)
        float*   d_argmax_val[2] = {};   // [max_rows] on GPU1 (owned via g1.dev_alloc)
        int32_t* h_argmax_id[2] = {};    // pinned host [max_rows]
        float*   d_cand_max[2] = {};     // [max_rows * kPipeArgmaxPad] on GPU1
        int32_t* d_cand_cnt[2] = {};     // [max_rows] on GPU1
        float*   d_cand_val[2] = {};     // [max_rows * kPipeMaxCand] on GPU1
        int32_t* d_cand_id[2] = {};      // [max_rows * (kPipeMaxCand + kPipeArgmaxPad)] on GPU1
        int32_t* h_cand_cnt[2] = {};     // pinned host [max_rows]
        float*   h_cand_val[2] = {};     // pinned host [max_rows * kPipeMaxCand]
        int32_t* h_cand_id[2] = {};      // pinned host [max_rows * (kPipeMaxCand + kPipeArgmaxPad)]
        cudaStream_t fallback_copy_stream = nullptr; // non-blocking stream on GPU1 for overflow/NaN fallback D2H

        cudaEvent_t ev_s0_done[2] = {};
        cudaEvent_t ev_s1_logits[2] = {};
        cudaEvent_t ev_d2h_done[2] = {};
        cudaEvent_t ev_s0_t0 = nullptr, ev_s0_t1 = nullptr;
        cudaEvent_t ev_s1_t0 = nullptr, ev_s1_t1 = nullptr;

        PipeWorker w0;
        PipeWorker w1;

        bool s0_launched = false;
        bool s1_launched = false;
        bool s0_ok = true;
        bool s1_ok = true;
        std::string s0_err;
        std::string s1_err;
        NcStats s0_stats;
        NcStats s1_stats;
        float s0_last_ms = 0.0f;
        float s1_last_ms = 0.0f;

        std::vector<int> s0_slot_ids;
        std::vector<uint8_t> slot_half_stepped;
        std::atomic<int> inject_err_stage{-1};

        PipeGroupMeta s1_meta;
        PipeGroupMeta d2h_meta[2];

        uint64_t s0_ticks = 0;
        uint64_t s1_ticks = 0;
        uint64_t overlap_ticks = 0;
        uint64_t pf_overlap_ticks = 0;
        double s0_ms_sum = 0.0;
        double s1_ms_sum = 0.0;

        void sync_pending_d2h(int buf) {
            if (buf < 0 || buf > 1) return;
            if (d2h_meta[buf].d2h_pending) {
                if (ev_d2h_done[buf]) cudaEventSynchronize(ev_d2h_done[buf]);
                d2h_meta[buf].d2h_pending = false;
            }
        }

        void shutdown_and_free(int dev0, int dev1) {
            w0.shutdown();
            w1.shutdown();
            if (dev0 >= 0) {
                cudaSetDevice(dev0);
                for (int b = 0; b < 2; ++b) {
                    if (ev_s0_done[b]) { cudaEventDestroy(ev_s0_done[b]); ev_s0_done[b] = nullptr; }
                }
                if (ev_s0_t0) { cudaEventDestroy(ev_s0_t0); ev_s0_t0 = nullptr; }
                if (ev_s0_t1) { cudaEventDestroy(ev_s0_t1); ev_s0_t1 = nullptr; }
            }
            if (dev1 >= 0) {
                cudaSetDevice(dev1);
                for (int b = 0; b < 2; ++b) {
                    if (ev_s1_logits[b]) { cudaEventDestroy(ev_s1_logits[b]); ev_s1_logits[b] = nullptr; }
                    if (ev_d2h_done[b])  { cudaEventDestroy(ev_d2h_done[b]);  ev_d2h_done[b] = nullptr; }
                }
                if (ev_s1_t0) { cudaEventDestroy(ev_s1_t0); ev_s1_t0 = nullptr; }
                if (ev_s1_t1) { cudaEventDestroy(ev_s1_t1); ev_s1_t1 = nullptr; }
                if (fallback_copy_stream) { cudaStreamDestroy(fallback_copy_stream); fallback_copy_stream = nullptr; }
            }
            for (int b = 0; b < 2; ++b) {
                if (h_bridge[b])    {
                    if (h_bridge_owned[b]) cudaFreeHost(h_bridge[b]);
                    h_bridge[b] = nullptr;
                    h_bridge_owned[b] = false;
                }
                if (h_logits[b])    { cudaFreeHost(h_logits[b]);    h_logits[b] = nullptr; }
                if (h_argmax_id[b]) { cudaFreeHost(h_argmax_id[b]); h_argmax_id[b] = nullptr; }
                if (h_cand_cnt[b])  { cudaFreeHost(h_cand_cnt[b]);  h_cand_cnt[b] = nullptr; }
                if (h_cand_val[b])  { cudaFreeHost(h_cand_val[b]);  h_cand_val[b] = nullptr; }
                if (h_cand_id[b])   { cudaFreeHost(h_cand_id[b]);   h_cand_id[b] = nullptr; }
                d_streams[b] = nullptr;
                d_logits[b] = nullptr;
                d_argmax_id[b] = nullptr;
                d_argmax_val[b] = nullptr;
                d_cand_max[b] = nullptr;
                d_cand_cnt[b] = nullptr;
                d_cand_val[b] = nullptr;
                d_cand_id[b] = nullptr;
                d2h_meta[b] = PipeGroupMeta{};
            }
            s0_slot_ids.clear();
            slot_half_stepped.clear();
            inject_err_stage.store(-1, std::memory_order_relaxed);
            s1_meta = PipeGroupMeta{};
            eligible = false;
            fallback_logged = false;
            max_rows = 0;
            pf_piece_rows = 0;
            extra_vram_g1_bytes = 0;
            s0_launched = s1_launched = false;
            s0_ok = s1_ok = true;
            s0_err.clear();
            s1_err.clear();
            s0_stats.reset();
            s1_stats.reset();
            s0_last_ms = s1_last_ms = 0.0f;
            s0_ticks = s1_ticks = overlap_ticks = pf_overlap_ticks = 0;
            s0_ms_sum = s1_ms_sum = 0.0;
        }
    };
    bool drafter_configured = false; // fixed at load(): true if MTP or lookup drafting was configured
    PipeState pipe;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;
    std::unique_ptr<NcCopyCrew> copy_crew;  // copies missing experts into page-locked buffers

    ~Impl() {
        for (int b = 0; b < 2; ++b) {
            if (h_emb_stage[b]) cudaFreeHost(h_emb_stage[b]);
        }
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.vram_resident_count = 0;
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return init_moe_gpu_route_table(g, m, err);
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if (qt == NcQuantType::F16 || qt == NcQuantType::F32) g.max_float_io = std::max(g.max_float_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if (qt == NcQuantType::F16 || qt == NcQuantType::F32) g.max_float_io = std::max(g.max_float_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true,
                                  bool had_w1 = false, bool had_w2 = false, const NcHadamardSpec* had_spec = nullptr) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
            if (!src.has(bpref + ".ffn_pre_exp_norm.weight")) {
                err = "missing required tensor " + bpref + ".ffn_pre_exp_norm.weight for wide-shortcut MoE layer";
                return false;
            }
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        } else if (cfg.mtp_shortcut_moe && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        m.is_kquant = false;
        m.is_tq2_t  = false;
        m.had_w1 = false;
        m.had_w2 = false;
        m.h_had_w1_signs = m.h_had_w2_signs = nullptr;
        m.d_had_w1_signs = m.d_had_w2_signs = nullptr;
        m.peer_had_w1_signs = m.peer_had_w2_signs = nullptr;

        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else if (nc_qtype_is_tq(q1) && nc_qtype_is_tq(q2)) {
            if (L <= 0 || I <= 0 || (L % 128) != 0 || (I % 128) != 0) {
                err = "TQ trellis experts require positive expert_latent_dim (" + std::to_string(L) +
                      ") and expert_hidden_dim (" + std::to_string(I) + ") divisible by 128 in " + bpref;
                return false;
            }
            m.tq_dispatch  = nc_tq_resolve_dispatch(q1, q2);
            m.tq_w1_cpu_fn = nc_tq_resolve_cpu_row_fn(q1);
            m.tq_w2_cpu_fn = nc_tq_resolve_cpu_row_fn(q2);
            if (!m.tq_dispatch.valid() || !m.tq_w1_cpu_fn || !m.tq_w2_cpu_fn) {
                err = "unsupported trellis expert pair (" + std::string(nc_qtype_name(q1)) + ", " +
                      std::string(nc_qtype_name(q2)) + ") on this backend in " + bpref;
                return false;
            }
            m.is_tq2_t = true;
            m.w1_qtype = q1;
            m.w2_qtype = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            tq_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        if (had_w1 || had_w2) {
            if (!m.is_tq2_t) {
                err = "prism.hadamard rotation is only supported for TQ2_T/TQK6/TQK7 routed experts (got " +
                      std::string(nc_qtype_name(q1)) + "/" + std::string(nc_qtype_name(q2)) + " in " + bpref + ")";
                return false;
            }
            m.had_w1 = had_w1;
            m.had_w2 = had_w2;
            if (had_spec && had_spec->active && had_spec->explicit_signs) {
                if (m.had_w1) {
                    m.h_had_w1_signs = had_spec->signs_for(L);
                    m.d_had_w1_signs = g.had_signs_for(L);
                    if (!m.h_had_w1_signs || !m.d_had_w1_signs) {
                        err = "missing prism.hadamard sign vector for width " + std::to_string(L) + " in " + bpref;
                        return false;
                    }
                }
                if (m.had_w2) {
                    m.h_had_w2_signs = had_spec->signs_for(I);
                    m.d_had_w2_signs = g.had_signs_for(I);
                    if (!m.h_had_w2_signs || !m.d_had_w2_signs) {
                        err = "missing prism.hadamard sign vector for width " + std::to_string(I) + " in " + bpref;
                        return false;
                    }
                }
            }
        }

        const ExpertFmt slice_fmt = m.is_tq2_t ? ExpertFmt::TQ2_T
                                  : (m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4);
        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = slice_fmt;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.vram_resident_count = 0;
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true,
                                  bool had_w1 = false, bool had_w2 = false, const NcHadamardSpec* had_spec = nullptr) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut, had_w1, had_w2, had_spec);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant || m.is_tq2_t) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return init_moe_gpu_route_table(g, m, err);
    }

    struct DsaPrePtrs {
        const __nv_bfloat16* p_q  = nullptr;
        const __nv_bfloat16* p_k  = nullptr;
        const __nv_bfloat16* p_v  = nullptr;
        const __nv_bfloat16* p_ik = nullptr;
        const __nv_bfloat16* p_iw = nullptr;
    };

    static DsaPrePtrs dsa_pre_ptrs(const GpuCtx& g, const DsaWeights& d, const NcConfig& cfg, int T) noexcept {
        DsaPrePtrs out;
        out.p_q  = g.d_dsa_q;
        out.p_k  = g.d_dsa_k;
        out.p_v  = g.d_dsa_v;
        out.p_ik = g.d_idx_k;
        out.p_iw = g.d_idx_w;
        if (T == 1) {
            const int q_dim     = cfg.n_heads * cfg.head_dim;
            const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
            const int idx_k_dim = cfg.dsa_head_dim;
            if (d.fused_in_mode == 5) {
                out.p_q  = g.d_dsa_fused;
                out.p_k  = out.p_q  + q_dim;
                out.p_v  = out.p_k  + kv_dim;
                out.p_ik = out.p_v  + kv_dim;
                out.p_iw = out.p_ik + idx_k_dim;
            } else if (d.fused_in_mode == 4) {
                out.p_q  = g.d_dsa_fused;
                out.p_k  = out.p_q  + q_dim;
                out.p_ik = out.p_k  + kv_dim;
                out.p_iw = out.p_ik + idx_k_dim;
            }
        }
        return out;
    }

    static bool dsa_wo_q8_on(const DsaWeights& d, const DsaCache& c, const NcConfig& cfg,
                             int pos_start, int T, bool sparse_active) noexcept {
        const int mqa_max_kv = sparse_active ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = nc_kv_is_kvarn(c.kv_type)
            ? (T == 1)
            : ((cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512));
        return (T == 1 && mqa_uses_merge && (cfg.head_dim & 31) == 0 && nc_qtype_is_kquant(d.wo.qtype));
    }

    // Position-free DSA prefix (capturable in CUDA graphs): QKV/idx projections, idx_k norm, and
    // when sparse_active is true, idx_w_proj + idx_q norm + idx_wq_b.
    void run_dsa_mixer_pre(GpuCtx& g, const DsaWeights& d, const NcConfig& cfg,
                           const __nv_bfloat16* x_in, int T, bool sparse_active,
                           const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= NC_KQUANT_GEMV_MAX_M && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T != 1) {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T != 1) {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const DsaPrePtrs ptrs = dsa_pre_ptrs(g, d, cfg, T);
        nc_layernorm_bf16(ptrs.p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);

        if (sparse_active) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
        }
    }

    // Position-dependent DSA core (always eager): KV append, idx_k append, indexer top-k, and MQA attention.
    void run_dsa_mixer_core(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                            int pos_start, int T, bool sparse_active, bool wo_q8_on) {
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;
        const DsaPrePtrs ptrs = dsa_pre_ptrs(g, d, cfg, T);

        if (nc_kv_is_kvarn(c.kv_type)) {
            nc_kvarn_append(ptrs.p_k, ptrs.p_v, c.kvarn, g.d_kvarn_k_rot, g.d_kvarn_v_rot, pos_start, T, g.stream);
        } else if (c.streamed) {
            nc_kv_cache_append(ptrs.p_k, ptrs.p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type,
                               c.host_k_cache, c.host_v_cache, c.stream_map.page_table);
        } else {
            nc_kv_cache_append(ptrs.p_k, ptrs.p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        }
        if (c.idx_kv_type == NcIdxKvType::KVARN5) {
            nc_idx_kvarn5_append(g.d_idx_kn, c.idx_kvarn5, pos_start, T, g.stream);
        } else {
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, c.idx_kv_type);
        }

        const int32_t* sparse_ptr = nullptr;
        if (sparse_active) {
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    ptrs.p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch,
                                    (c.idx_kv_type == NcIdxKvType::Q8 || c.idx_kv_type == NcIdxKvType::KVARN5) ? nc_imma_ok(g.sm_version) : nc_tc_ok(g.sm_version),
                                    false, c.idx_kv_type,
                                    (c.idx_kv_type == NcIdxKvType::KVARN5) ? &c.idx_kvarn5 : nullptr,
                                    g.d_idx_kvarn5_q_rot);
            }
            sparse_ptr = g.d_idx_topk;
        }

        uint8_t* wo_q8 = wo_q8_on ? g.d_act_q8 : nullptr;
        run_dsa_slot_kv_attention(g, make_slot_kv_view(c, pos_start), cfg,
                                  ptrs.p_q, sparse_ptr, g.d_dsa_o, T, wo_q8);
    }

    // Position-free DSA suffix (capturable in CUDA graphs): output projection d.wo.
    void run_dsa_mixer_post(GpuCtx& g, const DsaWeights& d, __nv_bfloat16* x_out, int T, bool wo_q8_on) {
        uint8_t* wo_q8 = wo_q8_on ? g.d_act_q8 : nullptr;
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const bool sparse_active = (pos_start + T > cfg.dsa_topk);
        const bool wo_q8_on = dsa_wo_q8_on(d, c, cfg, pos_start, T, sparse_active);
        run_dsa_mixer_pre(g, d, cfg, x_in, T, sparse_active, x_q8_pre);
        run_dsa_mixer_core(g, d, c, cfg, pos_start, T, sparse_active, wo_q8_on);
        run_dsa_mixer_post(g, d, x_out, T, wo_q8_on);
    }

    // Single indexed K/V attention read entry point per slot (separates K/V row access from indexer K).
    void run_dsa_slot_kv_attention(GpuCtx& g, const NcSlotKvView& kv, const NcConfig& cfg,
                                   const __nv_bfloat16* p_q, const int32_t* sparse_ptr,
                                   __nv_bfloat16* d_out, int T, uint8_t* wo_q8) {
        if (!kv.streamed()) {
            if (nc_kv_is_kvarn(kv.kv_type)) {
                nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                       d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos, T, cfg.n_heads, g.stream, wo_q8);
            } else {
                nc_mqa_attention(p_q, kv.k_cache, kv.v_cache, sparse_ptr, cfg.dsa_topk,
                                 d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version));
            }
            return;
        }

        // Prefill chunks (T > 8): stage [0, pos + T) once into per-GPU VRAM scratch when the cost
        // rule favors bulk H2D over scattered host_direct reads; otherwise fall back to host_direct.
        // For KVarN with pos + T <= KVARN_STAGE_GROUPS * KVARN_GROUP (512), all reads hit the VRAM
        // FP16 stage, so skip the copy.
        if (T > 8) {
            const int n_rows = kv.pos + T;
            const bool is_kvarn = nc_kv_is_kvarn(kv.kv_type);
            const bool kvarn_in_vram_stage =
                is_kvarn && (n_rows <= strata::kernels::KVARN_STAGE_GROUPS * strata::kernels::KVARN_GROUP);
            const bool scratch_layout_ok =
                !kvarn_in_vram_stage &&
                kv.host_buf != nullptr && kv.copy_runs != nullptr &&
                g.d_kv_scratch_k != nullptr && g.d_kv_scratch_v != nullptr &&
                (size_t)kv.copy_runs->len[0] <= g.kv_scratch_k_row_bytes &&
                (size_t)kv.copy_runs->len[1] <= g.kv_scratch_v_row_bytes &&
                (!is_kvarn || (g.d_kv_scratch_tok_meta != nullptr &&
                               g.d_kv_scratch_kvarn_desc != nullptr &&
                               (size_t)kv.copy_runs->len[2] <= g.kv_scratch_meta_row_bytes));
            if (scratch_layout_ok &&
                nc_kv_should_stage_prefill(kv.pos, T, cfg.dsa_topk, g.kv_scratch_max_rows)) {
                uint8_t* dst[3] = {
                    g.d_kv_scratch_k,
                    g.d_kv_scratch_v,
                    is_kvarn ? reinterpret_cast<uint8_t*>(g.d_kv_scratch_tok_meta) : nullptr,
                };
                if (nc_kv_stage_host_to_scratch(*kv.host_buf, *kv.copy_runs, dst, n_rows, g.stream)) {
                    if (kv.prefill_scratch_rows)  *kv.prefill_scratch_rows  += static_cast<uint64_t>(n_rows);
                    if (kv.prefill_scratch_calls) *kv.prefill_scratch_calls += 1u;
                    if (is_kvarn) {
                        nc_kvarn_write_scratch_desc(*kv.kvarn, g.d_kv_scratch_kvarn_desc,
                                                    g.d_kv_scratch_k, g.d_kv_scratch_v,
                                                    g.d_kv_scratch_tok_meta, g.stream);
                        nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                               d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                               kv.pos, T, cfg.n_heads, g.stream, wo_q8,
                                               /*use_host_direct=*/false, g.d_kv_scratch_kvarn_desc);
                    } else {
                        nc_mqa_attention(p_q, g.d_kv_scratch_k, g.d_kv_scratch_v, sparse_ptr, cfg.dsa_topk,
                                         d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                         kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                         nc_tc_ok(g.sm_version), /*page_table=*/nullptr, /*host_direct=*/false);
                    }
                    return;
                }
            }
            if (is_kvarn) {
                nc_mqa_attention_kvarn(p_q, *kv.kvarn, sparse_ptr, cfg.dsa_topk,
                                       d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos, T, cfg.n_heads, g.stream, wo_q8, /*use_host_direct=*/true);
            } else {
                nc_mqa_attention(p_q, kv.host_k_cache, kv.host_v_cache, sparse_ptr, cfg.dsa_topk,
                                 d_out, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version), /*page_table=*/nullptr, /*host_direct=*/true);
            }
            return;
        }

        // Decode / MTP-verify (T <= 8): resolve selected rows into the VRAM resident pool and attend
        // through page_table. If T * dsa_topk > n_slots, sub-batch so each resolve fits in n_slots
        // (n_splits is invariant across T <= 8, preserving bit-identical logits).
        const int n_slots = kv.stream_map->n_slots;
        const int sub_T = (sparse_ptr == nullptr || T * cfg.dsa_topk <= n_slots)
            ? T
            : std::max(1, n_slots / std::max(1, cfg.dsa_topk));
        const int q_dim = cfg.n_heads * cfg.head_dim;

        for (int t0 = 0; t0 < T; t0 += sub_T) {
            const int tc = std::min(sub_T, T - t0);
            const int32_t* sp_sub = sparse_ptr ? (sparse_ptr + (size_t)t0 * cfg.dsa_topk) : nullptr;
            nc_kv_stream_resolve(*kv.stream_map, *kv.copy_runs, sp_sub, kv.pos + t0, tc, cfg.dsa_topk, g.stream);
            uint8_t* sub_wo_q8 = (t0 == 0 && tc == T) ? wo_q8 : nullptr;
            if (nc_kv_is_kvarn(kv.kv_type)) {
                nc_mqa_attention_kvarn(p_q + (size_t)t0 * q_dim, *kv.kvarn, sp_sub, cfg.dsa_topk,
                                       d_out + (size_t)t0 * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                                       kv.pos + t0, tc, cfg.n_heads, g.stream, sub_wo_q8, /*use_host_direct=*/false);
            } else {
                nc_mqa_attention(p_q + (size_t)t0 * q_dim, kv.k_cache, kv.v_cache, sp_sub, cfg.dsa_topk,
                                 d_out + (size_t)t0 * q_dim, g.d_attn_split_o, g.d_attn_split_ml,
                                 kv.pos + t0, tc, cfg.n_heads, cfg.head_dim, g.stream, sub_wo_q8, kv.kv_type,
                                 nc_tc_ok(g.sm_version), kv.stream_map->page_table, /*host_direct=*/false);
            }
        }
    }

    // Batched DSA mixer across multiple active slots: dense QKV/idx/wo projections run ONCE over T_total,
    // while K/V append, indexer top-k, and sparse MQA attention execute per slot via NcSlotKvView.
    void run_dsa_mixer_batch(GpuCtx& g, const DsaWeights& d, int dsa_idx, bool is_mtp_cache,
                             const std::vector<int>& slot_ids, const std::vector<int>& row_offs,
                             const std::vector<int>& row_cnts, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T_total,
                             const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_total <= NC_KQUANT_GEMV_MAX_M && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_total, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_total, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T_total, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T_total, idx_k_dim, cfg.dsa_norm_eps, g.stream);

        bool any_sparse = false;
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            const auto& sl = slots[(size_t)slot_ids[i]];
            const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
            if (pos_s + row_cnts[i] > cfg.dsa_topk) { any_sparse = true; break; }
        }
        if (any_sparse) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T_total, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T_total, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            auto& sl = slots[(size_t)slot_ids[i]];
            DsaCache& c = is_mtp_cache ? sl.mtp_cache : sl.dsa_caches[(size_t)dsa_idx];
            const int pos_s = is_mtp_cache ? sl.mtp_pos : sl.cur_pos;
            const int off = row_offs[i];
            const int cnt = row_cnts[i];

            if (nc_kv_is_kvarn(c.kv_type)) {
                nc_kvarn_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                c.kvarn, g.d_kvarn_k_rot, g.d_kvarn_v_rot, pos_s, cnt, g.stream);
            } else if (c.streamed) {
                nc_kv_cache_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                   c.k_cache, c.v_cache, pos_s, cnt, cfg.head_dim, g.stream, c.kv_type,
                                   c.host_k_cache, c.host_v_cache, c.stream_map.page_table);
            } else {
                nc_kv_cache_append(p_k + (size_t)off * kv_dim, p_v + (size_t)off * kv_dim,
                                   c.k_cache, c.v_cache, pos_s, cnt, cfg.head_dim, g.stream, c.kv_type);
            }
            if (c.idx_kv_type == NcIdxKvType::KVARN5) {
                nc_idx_kvarn5_append(g.d_idx_kn + (size_t)off * idx_k_dim, c.idx_kvarn5, pos_s, cnt, g.stream);
            } else {
                nc_idx_k_cache_append(g.d_idx_kn + (size_t)off * idx_k_dim, c.idx_k_cache, pos_s, cnt, idx_k_dim, g.stream, c.idx_kv_type);
            }

            const int32_t* sparse_ptr = nullptr;
            if (pos_s + cnt > cfg.dsa_topk) {
                for (int t0 = 0; t0 < cnt; t0 += GpuCtx::IDX_TILE) {
                    const int tc = std::min(GpuCtx::IDX_TILE, cnt - t0);
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)(off + t0) * idx_q_stride,
                                        p_iw + (size_t)(off + t0) * idx_w_dim,
                                        c.idx_k_cache,
                                        g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                        pos_s + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch,
                                        (c.idx_kv_type == NcIdxKvType::Q8 || c.idx_kv_type == NcIdxKvType::KVARN5) ? nc_imma_ok(g.sm_version) : nc_tc_ok(g.sm_version),
                                        false, c.idx_kv_type,
                                        (c.idx_kv_type == NcIdxKvType::KVARN5) ? &c.idx_kvarn5 : nullptr,
                                        g.d_idx_kvarn5_q_rot);
                }
                sparse_ptr = g.d_idx_topk;
            }

            run_dsa_slot_kv_attention(g, make_slot_kv_view(c, pos_s), cfg,
                                      p_q + (size_t)off * q_dim, sparse_ptr,
                                      g.d_dsa_o + (size_t)off * q_dim, cnt, nullptr);
        }

        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T_total, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= NC_KQUANT_GEMV_MAX_M && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            const NcLinearWeight* lws[6] = {&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta};
            __nv_bfloat16* outs[6] = {g.d_gdp_q, g.d_gdp_k, g.d_gdp_v, g.d_gdp_gate, g.d_gdp_decay, g.d_gdp_beta};
            if (T == 1 && x_q8 != nullptr && (cfg.dim & 255) == 0) {
                NcQuantType qts[6];
                const uint8_t* ws_p[6];
                __nv_bfloat16* cs_p[6];
                int ns_p[6];
                int n_fused = 0;
                bool fused_mask[6] = {};
                for (int i = 0; i < 6; ++i) {
                    if (nc_kquant_multi_t1_qtype_ok(lws[i]->qtype)) {
                        qts[n_fused]  = lws[i]->qtype;
                        ws_p[n_fused] = lws[i]->raw;
                        cs_p[n_fused] = outs[i];
                        ns_p[n_fused] = lws[i]->N;
                        fused_mask[i] = true;
                        n_fused++;
                    }
                }
                if (n_fused >= 2) {
                    nc_kquant_linear_multi_t1(n_fused, qts, ws_p, cs_p, ns_p, x_q8, cfg.dim, g.stream);
                    for (int i = 0; i < 6; ++i) {
                        if (!fused_mask[i]) {
                            nc_linear(g.cublas, x_in, *lws[i], outs[i], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                        }
                    }
                } else {
                    for (int i = 0; i < 6; ++i) {
                        nc_linear(g.cublas, x_in, *lws[i], outs[i], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                    }
                }
            } else {
                for (int i = 0; i < 6; ++i) {
                    nc_linear(g.cublas, x_in, *lws[i], outs[i], T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                }
            }
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // The compact WY path beats k_gdp_recurrence_warp128x8 from 512 tokens on Turing and Ada:
        // 1.21 vs 1.52 ms on RTX 2080 Ti, 0.75 vs 1.87 ms on RTX 4090 Laptop (T = 512, 24 heads).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 512;
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= NC_KQUANT_GEMV_MAX_M && (cfg.gdp_v_head_dim & 31) == 0 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Batched GDP mixer across multiple active slots: dense input/output projections and o_norm run ONCE over
    // T_total, while conv1d + gated delta recurrence execute per slot against each slot's GdpState.
    void run_gdp_mixer_batch(GpuCtx& g, const GdpWeights& w, int gdp_idx,
                             const std::vector<int>& slot_ids, const std::vector<int>& row_offs,
                             const std::vector<int>& row_cnts, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T_total,
                             const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T_total <= NC_KQUANT_GEMV_MAX_M && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T_total, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_total, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T_total == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T_total, g.stream);
            }
        } else {
            const NcLinearWeight* lws[6] = {&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta};
            __nv_bfloat16* outs[6] = {g.d_gdp_q, g.d_gdp_k, g.d_gdp_v, g.d_gdp_gate, g.d_gdp_decay, g.d_gdp_beta};
            if (T_total == 1 && x_q8 != nullptr && (cfg.dim & 255) == 0) {
                NcQuantType qts[6];
                const uint8_t* ws_p[6];
                __nv_bfloat16* cs_p[6];
                int ns_p[6];
                int n_fused = 0;
                bool fused_mask[6] = {};
                for (int i = 0; i < 6; ++i) {
                    if (nc_kquant_multi_t1_qtype_ok(lws[i]->qtype)) {
                        qts[n_fused]  = lws[i]->qtype;
                        ws_p[n_fused] = lws[i]->raw;
                        cs_p[n_fused] = outs[i];
                        ns_p[n_fused] = lws[i]->N;
                        fused_mask[i] = true;
                        n_fused++;
                    }
                }
                if (n_fused >= 2) {
                    nc_kquant_linear_multi_t1(n_fused, qts, ws_p, cs_p, ns_p, x_q8, cfg.dim, g.stream);
                    for (int i = 0; i < 6; ++i) {
                        if (!fused_mask[i]) {
                            nc_linear(g.cublas, x_in, *lws[i], outs[i], T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                        }
                    }
                } else {
                    for (int i = 0; i < 6; ++i) {
                        nc_linear(g.cublas, x_in, *lws[i], outs[i], T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                    }
                }
            } else {
                for (int i = 0; i < 6; ++i) {
                    nc_linear(g.cublas, x_in, *lws[i], outs[i], T_total, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
                }
            }
        }

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 512;

        for (size_t i = 0; i < slot_ids.size(); ++i) {
            auto& st = slots[(size_t)slot_ids[i]].gdp_states[(size_t)gdp_idx];
            const int off = row_offs[i];
            const int cnt = row_cnts[i];
            const bool rec = record_gdp_hist && (cnt <= 6) && (st.ssm_hist != nullptr);

            nc_gdp_conv1d_silu_qkv(p_q + (size_t)off * dq, g.d_gdp_q_c + (size_t)off * dq, st.q_conv, w.q_conv1d, dq,
                                   p_k + (size_t)off * dk, g.d_gdp_k_c + (size_t)off * dk, st.k_conv, w.k_conv1d, dk,
                                   p_v + (size_t)off * dv, g.d_gdp_v_c + (size_t)off * dv, st.v_conv, w.v_conv1d, dv,
                                   cnt, g.stream,
                                   rec ? st.q_conv_hist : nullptr,
                                   rec ? st.k_conv_hist : nullptr,
                                   rec ? st.v_conv_hist : nullptr);

            const bool use_wy = (cnt >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                                 cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                 cfg.gdp_num_householder == 3);
            if (!use_wy ||
                !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                                   g.d_gdp_q_c + (size_t)off * dq, g.d_gdp_k_c + (size_t)off * dk, g.d_gdp_v_c + (size_t)off * dv,
                                   p_d + (size_t)off * dd, p_b + (size_t)off * db,
                                   w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + (size_t)off * dg,
                                   cnt, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                   cfg.is_gguf, cfg.gdp_hh_outer)) {
                nc_gdp_recurrence(g.d_gdp_q_c + (size_t)off * dq, g.d_gdp_k_c + (size_t)off * dk, g.d_gdp_v_c + (size_t)off * dv,
                                  p_d + (size_t)off * dd, p_b + (size_t)off * db,
                                  w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + (size_t)off * dg,
                                  cnt, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                  cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                  rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
            }
        }

        uint8_t* onorm_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && (cfg.gdp_v_head_dim & 31) == 0 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T_total, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);
        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T_total, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        int  cold_dec_buf = -1;
        bool wait_promo_ev = false;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool defer_task_pkt_h2d = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
        GpuCtx* cold_stream_gpu = nullptr;
        std::vector<const uint8_t*> cold_stream_srcs;

        MoeDispatchPlan() = default;
        MoeDispatchPlan(const MoeDispatchPlan&) = delete;
        MoeDispatchPlan& operator=(const MoeDispatchPlan&) = delete;
        ~MoeDispatchPlan() {
            if (cold_stream_gpu != nullptr) {
                cold_stream_gpu->abort_cold_stream();
                cold_stream_gpu = nullptr;
            }
        }
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m, cudaStream_t upload_stream = nullptr) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.set_expert_slot(c, sl, upload_stream);
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    bool can_gpu_route(const MoeLayerWeights& m, const NcConfig& cfg, int T, bool in_cuda_graph) const noexcept {
#if defined(STRATA_USE_HIP)
        (void)m; (void)cfg; (void)T; (void)in_cuda_graph;
        return false;
#else
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        return gpu_route_on &&
               !in_cuda_graph &&
               !capturing &&
               !elastic_resize_in_progress &&
               m.peer_vram_slots == 0 &&
               m.d_peer_expert_pool == nullptr &&
               m.is_tq2_t &&
               m.tq_dispatch.valid() &&
               m.d_exp_w1_ptrs != nullptr &&
               m.d_exp_w2_ptrs != nullptr &&
               !m.promo_in_flight &&
               m.vram_resident_count == E &&
               E > 0 &&
               T >= 1 && T <= GpuCtx::GPU_ROUTE_MAX_T &&
               K > 0 && T * K <= GpuCtx::ROUTE_IDS_MAX_ELEMS;
#endif
    }

    static bool use_expert_stream(const GpuCtx& g, int T) noexcept {
#if defined(STRATA_USE_HIP)
        (void)g; (void)T;
        return false;
#else
        if (!g.expert_stream || !g.ev_expert_ready || !g.ev_expert_done) return false;
        if (!g.d_exp_glat_q8 || !g.d_exp_inter_q8) return false;
        if (g.expert_stream_mode == 1) return true;
        if (g.expert_stream_mode == 2) return T == 1;
        return false;
#endif
    }

    void wait_peer_after_error(const GpuCtx& g, int n_peer_tasks) {
        if (!peer.active() || n_peer_tasks <= 0) return;
        if (!peer_direct_signal) { cudaEventSynchronize(peer.done_ev); return; }
        cudaSetDevice(peer.dev_id);  // done_ev is not recorded with direct signals
        cudaStreamSynchronize(peer.stream);
        cudaSetDevice(g.dev_id);
    }

    // The crew takes one caller at a time; the streamer threads and the engine threads of all cards share it.
    void copy_crew_locked(uint8_t* const* dst, const uint8_t* const* src, int n, size_t bytes) {
        std::lock_guard<std::mutex> lk(copy_crew_mu);
        copy_crew->copy(dst, src, n, bytes);
    }

    // Test only: positive = delay the experts, negative = delay the router before them (each side of a missing wait).
    void debug_expert_stream_delay(const GpuCtx& g, int delay_ms, cudaStream_t s) const {
#if !defined(STRATA_USE_HIP)
        if (delay_ms <= 0) return;
        int khz = 0;
        (void)cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, g.dev_id);
        k_nc_debug_spin_cycles<<<1, 1, 0, s>>>((uint64_t)delay_ms * (uint64_t)std::max(khz, 100000));
#endif
    }

    static void launch_tq_experts_gpu_route(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                                            int T, uint8_t* glat_q8, uint8_t* inter_q8, cudaStream_t s) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int K = cfg.num_experts_per_tok;
        if (T == 1) {
            m.tq_dispatch.batched(
                g.d_latent_in, 1,
                g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt,
                g.d_moe_lat_q8, inter_q8, g.d_latent_accum,
                K, L, I, cfg.clamp_scale,
                m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, s);
        } else {
            const int max_tasks = T * K;
            m.tq_dispatch.grouped_dyn(
                g.d_latent_in, T,
                g.d_groups, max_tasks, max_tasks,
                g.d_task_tok, g.d_task_wt,
                g.d_moe_lat_q8, glat_q8, inter_q8, g.d_latent_accum,
                L, I, cfg.clamp_scale,
                m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, s);
        }
    }

    // GPU-side MoE routing phase 1 (zero host sync, skips latent bf16->f32 and latent D2H):
    // queues router linear, top-k, down_proj, task/group builder kernel, and async IDs D2H to pinned ring.
    void queue_moe_gpu_route(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                             const __nv_bfloat16* shortcut_in, int T,
                             const uint8_t* shortcut_q8, NcStats& stats, int promote_thresh) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        if ((int)g.pending_route_ids.size() >= GpuCtx::ROUTE_IDS_RING) {
            cudaStreamSynchronize(g.stream);
            drain_pending_route_ids(g, stats);
        }

        debug_expert_stream_delay(g, -debug_expert_stream_delay_ms, g.stream);
        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        if (T == 1) {
            nc_moe_router_topk_t1_tasks(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                                        m.d_exp_w1_ptrs, m.d_exp_w2_ptrs,
                                        E, K, cfg.routed_scale, cfg.router_bias_in_score_space,
                                        g.d_w1_ptrs, g.d_w2_ptrs, g.d_task_tok, g.d_task_wt, g.stream);
            nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        } else {
            nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                               T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
            nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
            const int max_g = (L > 1024) ? 4 : 8;
            nc_moe_route_group(g.d_topk_ids, g.d_topk_wts, m.d_exp_w1_ptrs, m.d_exp_w2_ptrs,
                               T, E, K, max_g, g.d_groups, g.d_task_tok, g.d_task_wt, nullptr, g.stream);
        }

        if (g.h_route_ids_ring != nullptr) {
            const int rslot = g.route_ids_cur;
            g.route_ids_cur = (rslot + 1) % GpuCtx::ROUTE_IDS_RING;
            cudaMemcpyAsync(g.h_route_ids_ring + (size_t)rslot * GpuCtx::ROUTE_IDS_MAX_ELEMS,
                            g.d_topk_ids, (size_t)T * (size_t)K * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, g.stream);
            g.pending_route_ids.push_back({&m, rslot, T, K, promote_thresh});
        }
        stats.gpu_route_layers++;
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
#if !defined(STRATA_USE_HIP)
        if (use_expert_stream(g, T)) {
            cudaEventRecord(g.ev_expert_ready, g.stream);
            cudaStreamWaitEvent(g.expert_stream, g.ev_expert_ready, 0);
            debug_expert_stream_delay(g, debug_expert_stream_delay_ms, g.expert_stream);
            launch_tq_experts_gpu_route(g, m, cfg, T, g.d_exp_glat_q8, g.d_exp_inter_q8, g.expert_stream);
            cudaEventRecord(g.ev_expert_done, g.expert_stream);
            g.expert_stream_pending = true;
            stats.expert_stream_layers++;
        }
#endif
    }

    // GPU-side MoE routing phase 2: run TQ2_T experts from device-built task/group arrays + latent norm + up_proj.
    void finish_moe_gpu_route(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                              __nv_bfloat16* routed_out, int T) {
        const int L = cfg.expert_latent_dim;
        if (g.expert_stream_pending) {
            cudaStreamWaitEvent(g.stream, g.ev_expert_done, 0);
            g.expert_stream_pending = false;
        } else {
            launch_tq_experts_gpu_route(g, m, cfg, T, g.d_moe_glat_q8, g.d_moe_inter_q8, g.stream);
        }

        uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // True when every expert of this layer runs on this card: it lives there or is copied there for the piece.
    bool latents_stay_on_card(const GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg, int T) const {
        if (capturing || peer.active()) return false;  // a recorded graph always copies them
        if (m.vram_resident_count == cfg.num_experts && !m.promo_in_flight) return true;
        if (!cold_experts_go_to_card(g, m, T)) return false;
        for (const auto& s : m.slices)
            if (s.fmt != ExpertFmt::MXFP4 && s.fmt != ExpertFmt::KQUANT && s.fmt != ExpertFmt::TQ2_T) return false;
        return true;
    }

    static bool cold_experts_go_to_card(const GpuCtx& g, const MoeLayerWeights& m, int T) {
        return (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
               !m.pinned_mxfp4_no_host && !m.slices.empty() &&
               (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT || m.slices[0].fmt == ExpertFmt::TQ2_T);
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m, g.stream);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= NC_KQUANT_GEMV_MAX_M && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            g.latents_on_host = !latents_stay_on_card(g, m, cfg, T);
            if (g.latents_on_host)
                cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan, bool use_expert_graph = false) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        if (g.promo_later != nullptr) {
            if (T < 32 && g.promo_later_cands.size() > 1) g.promo_later_cands.resize(1);  // keep the first written token quick
            launch_promotions(g, *g.promo_later, g.promo_later_cands, g.promo_later_lru, g.promo_later_T, stats);
            g.promo_later = nullptr;
        }
        cudaEventSynchronize(g.ev_router);
        if (!g.pending_route_ids.empty()) {
            drain_pending_route_ids(g, stats);
        }

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.cold_dec_buf = -1;
        plan.wait_promo_ev = false;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.defer_task_pkt_h2d = (use_expert_graph && plan.use_task_pkt);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        const bool fmt_gpu_cold_ok = !m.pinned_mxfp4_no_host && !m.slices.empty() &&
            (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT || m.slices[0].fmt == ExpertFmt::TQ2_T);
        const bool use_cold_dec = (T <= 8) && g.cold_dec_on && g.cold_stage_slots > 0 && fmt_gpu_cold_ok;
        uint8_t* cold_dst[NcCopyCrew::MAX_BLOCKS];  // cold_stage_slots <= 32
        const uint8_t* cold_src[NcCopyCrew::MAX_BLOCKS];
        bool promo_launched_inline = false;
        auto try_inline_promote = [&](int e, int& out_slot) -> bool {
            if (promo_launched_inline || promote_thresh <= 0 || m.pinned_mxfp4_no_host ||
                m.vram_slots <= 0 || m.promo_in_flight || m.promo_ev == nullptr ||
                (int)m.expert_hits[(size_t)e] < promote_thresh) {
                return false;
            }
            const int ri = g.promo_ring_cur;
            if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) return false;
            const uint64_t safe_ts_cap = std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int victim_slot = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int sl = 0; sl < m.vram_slots; ++sl) {
                if (m.slot_to_expert[(size_t)sl] < 0) { victim_slot = sl; break; }
                if (m.slot_last_use[(size_t)sl] <= safe_ts_cap && m.slot_last_use[(size_t)sl] < best_ts) {
                    best_ts = m.slot_last_use[(size_t)sl];
                    victim_slot = sl;
                }
            }
            if (victim_slot < 0) return false;
            const int old_e = m.slot_to_expert[(size_t)victim_slot];
            if (old_e >= 0) m.set_expert_slot(old_e, -1, g.stream);
            m.slot_to_expert[(size_t)victim_slot] = -1;
            uint8_t* const promo_dst = g.h_promo_ring[ri];
            const uint8_t* const promo_src = m.host_w1_p(e);
            copy_crew_locked(&promo_dst, &promo_src, 1, m.eb.total());
            cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb), g.h_promo_ring[ri], m.eb.total(),
                            cudaMemcpyHostToDevice, g.copy_stream);
            cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
            g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
            cudaEventRecord(m.promo_ev, g.copy_stream);
            m.promo_cands[0] = e;
            m.promo_slots[0] = victim_slot;
            m.promo_count = 1;
            m.promo_in_flight = true;
            m.expert_hits[(size_t)e] = 0;
            stats.lru_promotions++;
            stats.inline_promotions++;
            plan.wait_promo_ev = true;
            promo_launched_inline = true;
            out_slot = victim_slot;
            return true;
        };

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            int cold_buf = -1;
            int cold_staged = 0;
            const int pkt_slot = plan.defer_task_pkt_h2d ? 0 : g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                if (!plan.defer_task_pkt_h2d) g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            if (use_cold_dec) {
                // An inline promotion must not evict an expert that a later k of this token needs.
                for (int k = 0; k < K; ++k) {
                    const int e = h_tids[k];
                    if (e >= 0 && e < E && m.expert_to_slot[(size_t)e] >= 0)
                        m.slot_last_use[(size_t)m.expert_to_slot[(size_t)e]] = m.lru_clock + 1;
                }
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    const auto ef = m.slices[(size_t)e].fmt;
                    const bool e_gpu_ok = use_cold_dec &&
                        (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T);
                    int promo_sl = -1;
                    bool staged_on_gpu = false;
                    const uint8_t *cw1p = nullptr, *cw1s = nullptr, *cw2p = nullptr, *cw2s = nullptr;
                    if (e_gpu_ok && try_inline_promote(e, promo_sl)) {
                        cw1p = m.gpu_w1_p(promo_sl, m.eb);
                        cw1s = m.gpu_w1_s(promo_sl, m.eb);
                        cw2p = m.gpu_w2_p(promo_sl, m.eb);
                        cw2s = m.gpu_w2_s(promo_sl, m.eb);
                        staged_on_gpu = true;
                        stats.pcie_cold_experts++;
                    } else if (e_gpu_ok && cold_staged < g.cold_stage_slots) {
                        if (cold_staged == 0) {
                            cold_buf = g.cold_stage_cur;
                            g.cold_stage_cur = (cold_buf + 1) % GpuCtx::COLD_STAGE_BUFS;
                            cudaEventSynchronize(g.ev_cold_compute[cold_buf]);
                            cudaEventSynchronize(g.ev_cold_host_h2d[cold_buf]);  // a streamed copy may still read this buffer
                        }
                        const size_t off = (size_t)cold_staged * m.eb.total();
                        cold_dst[cold_staged] = g.h_cold_stage[cold_buf] + off;
                        cold_src[cold_staged] = m.host_w1_p(e);
                        const uint8_t* db = g.d_cold_stage[cold_buf] + off;
                        cw1p = db;
                        cw1s = db + m.eb.w1_packed;
                        cw2p = cw1s + m.eb.w1_scale;
                        cw2s = cw2p + m.eb.w2_packed;
                        ++cold_staged;
                        staged_on_gpu = true;
                        stats.pcie_cold_experts++;
                    }
                    if (staged_on_gpu) {
                        if (hp) {
                            hp->w1_ptrs[gcnt] = cw1p;
                            hp->s1_ptrs[gcnt] = cw1s;
                            hp->w2_ptrs[gcnt] = cw2p;
                            hp->s2_ptrs[gcnt] = cw2s;
                            hp->tok_idx[gcnt] = 0;
                            hp->weights[gcnt] = wt;
                        } else {
                            g.h_w1_ptrs[gcnt] = cw1p;
                            g.h_s1_ptrs[gcnt] = cw1s;
                            g.h_w2_ptrs[gcnt] = cw2p;
                            g.h_s2_ptrs[gcnt] = cw2s;
                            g.h_task_tok[gcnt] = 0;
                            g.h_task_wt[gcnt]  = wt;
                        }
                        ++gcnt;
                    } else {
                        CpuExpertGroup cg;
                        cg.fmt       = ef;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = 1;
                        cg.token_idx[0] = 0;
                        cg.weight[0]    = wt;
                        cg.had_w1       = m.had_w1;
                        cg.had_w2       = m.had_w2;
                        cg.had_w1_signs = m.h_had_w1_signs;
                        cg.had_w2_signs = m.h_had_w2_signs;
                        cg.w1_tq_fn     = m.tq_w1_cpu_fn;
                        cg.w2_tq_fn     = m.tq_w2_cpu_fn;
                        plan.cpu_groups.push_back(cg);
                    }
                    if (promo_sl < 0 && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            if (cold_staged > 0) {
                copy_crew_locked(cold_dst, cold_src, cold_staged, m.eb.total());
                cudaMemcpyAsync(g.d_cold_stage[cold_buf], g.h_cold_stage[cold_buf],
                                (size_t)cold_staged * m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[cold_buf], g.copy_stream);
                plan.cold_dec_buf = cold_buf;
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    if (!plan.defer_task_pkt_h2d) {
                        cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                        cudaMemcpyHostToDevice, g.stream);
                    }
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                g.gpu_buckets[(size_t)e].clear();
                if (peer.active()) g.peer_buckets[(size_t)e].clear();
                g.cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        g.gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        g.peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        g.cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::TQ2_T)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!g.cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::TQ2_T) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const bool tq2_imma_shape = (m.is_tq2_t && (cfg.expert_latent_dim & 127) == 0 && (cfg.expert_hidden_dim & 127) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const size_t max_gpu_g  = (T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64
                                    : (T > 8 && nc_imma_ok(g.sm_version) && tq2_imma_shape) ? 128 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64
                                    : (T > 8 && peer.active() && nc_imma_ok(peer.sm_version) && tq2_imma_shape) ? 128 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            int cold_buf = -1, cold_staged = 0;
            const bool use_pcie_cold = cold_experts_go_to_card(g, m, T);
            for (int e = 0; e < E; ++e) {
                const auto& gb = g.gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = g.peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = g.cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    const auto ef = m.slices[(size_t)e].fmt;
                    const bool ef_gpu_ok = (ef == ExpertFmt::MXFP4 || ef == ExpertFmt::KQUANT || ef == ExpertFmt::TQ2_T);
                    int promo_sl = -1;
                    if (use_cold_dec && ef_gpu_ok && !plan.promote_candidates.empty() &&
                        plan.promote_candidates[0] == e && try_inline_promote(e, promo_sl)) {
                        for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.gpu_w1_p(promo_sl, m.eb);
                            grp.w1_scale   = m.gpu_w1_s(promo_sl, m.eb);
                            grp.w2_packed  = m.gpu_w2_p(promo_sl, m.eb);
                            grp.w2_scale   = m.gpu_w2_s(promo_sl, m.eb);
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            g_grps_dst[grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                g_toks_dst[tok_off + j] = cb[i + j].first;
                                g_wts_dst[tok_off + j]  = cb[i + j].second;
                            }
                            tok_off += c;
                        }
                        stats.pcie_cold_experts++;
                    } else if (use_cold_dec && ef_gpu_ok && cold_staged < g.cold_stage_slots) {
                        if (cold_staged == 0) {
                            cold_buf = g.cold_stage_cur;
                            g.cold_stage_cur = (cold_buf + 1) % GpuCtx::COLD_STAGE_BUFS;
                            cudaEventSynchronize(g.ev_cold_compute[cold_buf]);
                            cudaEventSynchronize(g.ev_cold_host_h2d[cold_buf]);  // a streamed copy may still read this buffer
                        }
                        const size_t off = (size_t)cold_staged * m.eb.total();
                        cold_dst[cold_staged] = g.h_cold_stage[cold_buf] + off;
                        cold_src[cold_staged] = m.host_w1_p(e);
                        const uint8_t* db = g.d_cold_stage[cold_buf] + off;
                        const uint8_t* cw1s = db + m.eb.w1_packed;
                        const uint8_t* cw2p = cw1s + m.eb.w1_scale;
                        const uint8_t* cw2s = cw2p + m.eb.w2_packed;
                        ++cold_staged;
                        for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = db;
                            grp.w1_scale   = cw1s;
                            grp.w2_packed  = cw2p;
                            grp.w2_scale   = cw2s;
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            g_grps_dst[grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                g_toks_dst[tok_off + j] = cb[i + j].first;
                                g_wts_dst[tok_off + j]  = cb[i + j].second;
                            }
                            tok_off += c;
                        }
                        stats.pcie_cold_experts++;
                    } else if (use_pcie_cold && ef_gpu_ok) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                        stats.pcie_cold_experts++;
                    } else {
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            cg.had_w1       = m.had_w1;
                            cg.had_w2       = m.had_w2;
                            cg.had_w1_signs = m.h_had_w1_signs;
                            cg.had_w2_signs = m.h_had_w2_signs;
                            cg.w1_tq_fn     = m.tq_w1_cpu_fn;
                            cg.w2_tq_fn     = m.tq_w2_cpu_fn;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            if (T > 8 && tq2_imma_shape) {
                if (grp_cnt > 1 && nc_imma_ok(g.sm_version)) {
                    std::sort(g_grps_dst, g_grps_dst + grp_cnt,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
                if (p_grp_cnt > 1 && peer.active() && nc_imma_ok(peer.sm_version)) {
                    std::sort(p_grps_dst, p_grps_dst + p_grp_cnt,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
            }
            if (cold_staged > 0) {
                copy_crew_locked(cold_dst, cold_src, cold_staged, m.eb.total());
                cudaMemcpyAsync(g.d_cold_stage[cold_buf], g.h_cold_stage[cold_buf],
                                (size_t)cold_staged * m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[cold_buf], g.copy_stream);
                plan.cold_dec_buf = cold_buf;
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
            // The MTP callers do not check for a failed copy, so their one layer keeps the two-buffer path.
            if (T >= 32 && &m != &mtp.moe && !plan.cold_pcie.empty() && g.cold_ring_bufs >= 3 &&
                g.cold_streamer && g.cold_streamer->running && !(debug_cold_stream_fault_mask & 8)) {
                std::sort(plan.cold_pcie.begin(), plan.cold_pcie.end(),
                          [](const auto& a, const auto& b) {
                              if (a.second.size() != b.second.size()) return a.second.size() > b.second.size();
                              return a.first < b.first;
                          });
                plan.cold_stream_srcs.resize(plan.cold_pcie.size());
                for (size_t ci = 0; ci < plan.cold_pcie.size(); ++ci) {
                    plan.cold_stream_srcs[ci] = m.host_w1_p(plan.cold_pcie[ci].first);
                }
                cudaEventRecord(g.ev_cold_host_h2d[0], g.copy_stream);
                cudaEventRecord(g.ev_cold_host_h2d[1], g.copy_stream);
                if (debug_cold_stream_fault_mask & 2) {
                    const size_t rbytes = (size_t)g.cold_stage_slots * m.eb.total();
                    for (int ri = 0; ri < g.cold_ring_bufs; ++ri) {
                        cudaMemsetAsync(g.d_cold_ring[ri], 0x5A, rbytes, g.stream);
                    }
                }
                {
                    auto& st = *g.cold_streamer;
                    std::lock_guard<std::mutex> lk(st.mu);
                    st.expert_srcs = plan.cold_stream_srcs.data();
                    st.n_total = (int)plan.cold_pcie.size();
                    st.eb_total = m.eb.total();
                    st.round_slots = g.cold_stage_slots;
                    st.copy_delay_ms = debug_cold_stream_delay_ms;
                    st.fault_mask = debug_cold_stream_fault_mask;
                    st.abort = false;
                    st.job_error = false;
                    st.error_msg.clear();
                    st.ready_q.clear();
                    st.ready_head = 0;
                    for (int ri = 0; ri < g.cold_ring_bufs; ++ri) st.ring_free[ri] = true;
                    st.job_done = false;
                    st.job_active = true;
                }
                g.cold_streamer->cv.notify_all();
                plan.cold_stream_gpu = &g;
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.batched(
                        peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        m.had_w1, m.peer_had_w1_signs, m.had_w2, m.peer_had_w2_signs, peer.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.grouped(
                        peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale,
                        m.had_w1, m.peer_had_w1_signs, m.had_w2, m.peer_had_w2_signs, peer.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty() && !single_d2h && !g.latents_on_host) {  // not foreseen by latents_stay_on_card
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaStreamSynchronize(g.stream);
            g.latents_on_host = true;
        }
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Async LRU promotion batch over the pinned ring and g.copy_stream.
    void launch_promotions(GpuCtx& g, MoeLayerWeights& m, const std::vector<int>& cands, uint64_t pre_chunk_lru, int T, NcStats& stats) {
        if (!cands.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)cands.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? pre_chunk_lru
                                                   : std::min(pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = cands[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.set_expert_slot(old_e, -1, g.stream);
                m.slot_to_expert[(size_t)victim_slot] = -1;
                uint8_t* const pdst = g.h_promo_ring[ri];
                const uint8_t* const psrc = m.host_w1_p(cand);
                copy_crew_locked(&pdst, &psrc, 1, m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Phase 3a: run GPU routed experts (optional T == 1 CUDA graph with fixed packet slot 0),
    // merge peer + CPU cold experts, and launch async LRU promotion on copy_stream.
    bool finish_moe_experts(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T,
                            NcStats& stats, MoeDispatchPlan& plan,
                            int block_idx = -1, bool use_expert_graph = false, std::string* err = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            if (plan.wait_promo_ev && m.promo_ev != nullptr) {
                cudaStreamWaitEvent(g.stream, m.promo_ev, 0);
            }
            if (plan.cold_dec_buf >= 0) {
                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[plan.cold_dec_buf], 0);
            }
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            auto launch_batched_t1 = [&]() {
                if (plan.defer_task_pkt_h2d) {
                    cudaMemcpyAsync(g.d_task_pkt + plan.pkt_slot, g.h_task_pkt + plan.pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, g.stream);
                }
                if (m.is_tq2_t) {
                    m.tq_dispatch.batched(
                        g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale,
                        m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                        dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
                }
            };

            if (!plan.use_grouped_gpu) {
                if (use_expert_graph && plan.defer_task_pkt_h2d && block_idx >= 0 && err != nullptr) {
                    const uint64_t ekey = ((uint64_t)(uint32_t)block_idx << 8) | (uint64_t)(uint32_t)plan.n_gpu_tasks;
                    const size_t max_eg = std::max<size_t>(256, blocks.size() * (size_t)GpuTaskPacket::MAX_K);
                    if (m.is_tq2_t) nc_tq_warm_tex(g.stream);
                    if (!run_graph_cached(g, g.expert_graphs, g.expert_graph_bad, max_eg, ekey,
                                          launch_batched_t1, stats, *err)) {
                        // Leave nothing running that still reads or writes the shared staging buffers.
                        if (plan.cpu_async_started) {
                            cpu_pool->wait_groups_async();
                            plan.cpu_async_started = false;
                        }
                        cudaStreamSynchronize(g.copy_stream);
                        cudaStreamSynchronize(g.stream);
                        wait_peer_after_error(g, plan.n_peer_tasks);
                        return false;
                    }
                } else {
                    launch_batched_t1();
                }
            } else if (m.is_tq2_t) {
                m.tq_dispatch.grouped(
                    g.d_latent_in, T,
                    dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                    dg_toks, dg_wts,
                    g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                    L, I, cfg.clamp_scale,
                    m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
            } else if (m.is_kquant) {
                nc_kquant_experts_gpu_grouped(
                    m.w1_qtype, m.w2_qtype, (T <= NC_KQUANT_GEMV_MAX_M) ? nullptr : g.d_latent_in, T,
                    dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                    dg_toks, dg_wts, g.d_moe_inter,
                    g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
            if (plan.cold_dec_buf >= 0) {
                cudaEventRecord(g.ev_cold_compute[plan.cold_dec_buf], g.stream);
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && !m.is_tq2_t && (L & 31) == 0 && (I & 31) == 0);
            const bool tq2_imma_cold = (m.is_tq2_t && T > 8 && nc_tc_ok(g.sm_version) && (L & 127) == 0 && (I & 127) == 0);
            const size_t max_cg = tq2_imma_cold ? 128u
                                : ((m.is_kquant || m.is_tq2_t) ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u));
            if (plan.cold_stream_gpu != nullptr) {
                auto& st = *g.cold_streamer;
                const int fmask = debug_cold_stream_fault_mask;
                const int max_coalesce = (fmask & 1) ? 1 : GpuCtx::COLD_COALESCE_MAX_ROUNDS;
                bool first_cold_launch = true;
                std::vector<GpuCtx::ColdReadyRound> batch;
                batch.reserve((size_t)max_coalesce);
                for (;;) {
                    batch.clear();
                    {
                        std::unique_lock<std::mutex> lk(st.mu);
                        st.cv.wait(lk, [&]() { return st.ready_head < st.ready_q.size() || st.job_error || st.job_done; });
                        if (st.job_error) {
                            const std::string em = st.error_msg;
                            lk.unlock();
                            g.abort_cold_stream();
                            plan.cold_stream_gpu = nullptr;
                            if (plan.cpu_async_started) {
                                cpu_pool->wait_groups_async();
                                plan.cpu_async_started = false;
                            }
                            wait_peer_after_error(g, plan.n_peer_tasks);
                            if (err) *err = em;
                            return false;
                        }
                        if (st.ready_head >= st.ready_q.size() && st.job_done) break;
                        batch.push_back(st.ready_q[st.ready_head++]);
                        while ((int)batch.size() < max_coalesce && st.ready_head < st.ready_q.size()) {
                            const int next_rs = st.ready_q[st.ready_head].ring_slot;
                            if (cudaEventQuery(g.ev_cold_ring_copy[next_rs]) == cudaSuccess) {
                                batch.push_back(st.ready_q[st.ready_head++]);
                            } else {
                                break;
                            }
                        }
                    }

                    const int lb = g.cold_launch_cur;
                    g.cold_launch_cur ^= 1;
                    cudaEventSynchronize(g.ev_cold_launch_h2d[lb]);

                    int c_grps = 0, c_toks = 0;
                    for (const auto& r : batch) {
                        uint8_t* d_stage_base = g.d_cold_ring[r.ring_slot];
                        for (int si = 0; si < r.n_exp; ++si) {
                            const auto& toks = plan.cold_pcie[(size_t)(r.base + si)].second;
                            const size_t off = (size_t)si * m.eb.total();
                            const uint8_t* dw1_p = d_stage_base + off;
                            const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                            const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                            const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                            for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                                const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                                GpuExpertGroup grp;
                                grp.w1_packed  = dw1_p;
                                grp.w1_scale   = dw1_s;
                                grp.w2_packed  = dw2_p;
                                grp.w2_scale   = dw2_s;
                                grp.tok_offset = c_toks;
                                grp.count      = c;
                                g.h_cold_groups[lb][c_grps++] = grp;
                                for (int j = 0; j < c; ++j) {
                                    g.h_cold_tok[lb][c_toks + j] = toks[ti + j].first;
                                    g.h_cold_wt[lb][c_toks + j]  = toks[ti + j].second;
                                }
                                c_toks += c;
                            }
                        }
                    }
                    if (tq2_imma_cold && c_grps > 1) {
                        std::sort(g.h_cold_groups[lb], g.h_cold_groups[lb] + c_grps,
                                  [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                    }

                    if (!(fmask & 2)) {
                        for (const auto& r : batch) {
                            cudaStreamWaitEvent(g.stream, g.ev_cold_ring_copy[r.ring_slot], 0);
                        }
                    }
                    cudaMemcpyAsync(g.d_cold_groups[lb], g.h_cold_groups[lb], (size_t)c_grps * sizeof(GpuExpertGroup),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_cold_tok[lb], g.h_cold_tok[lb], (size_t)c_toks * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_cold_wt[lb], g.h_cold_wt[lb], (size_t)c_toks * sizeof(float),
                                    cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_cold_launch_h2d[lb], g.stream);

                    if (fmask & 1) {
                        debug_expert_stream_delay(g, std::max(debug_cold_stream_delay_ms, 5), g.stream);
                    }
                    if (m.is_tq2_t) {
                        const __nv_bfloat16* tq_lat_in = (first_cold_launch && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                        m.tq_dispatch.grouped(
                            tq_lat_in, T,
                            g.d_cold_groups[lb], c_grps, c_toks,
                            g.d_cold_tok[lb], g.d_cold_wt[lb],
                            g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale,
                            m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                    } else if (m.is_kquant) {
                        const __nv_bfloat16* kq_lat_in = (first_cold_launch && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                        nc_kquant_experts_gpu_grouped(
                            m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                            g.d_cold_groups[lb], c_grps, c_toks,
                            g.d_cold_tok[lb], g.d_cold_wt[lb], g.d_moe_inter,
                            g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream);
                    } else {
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, g.d_cold_groups[lb], c_grps,
                            g.d_cold_tok[lb], g.d_cold_wt[lb], g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                    }
                    first_cold_launch = false;

                    for (const auto& r : batch) {
                        cudaEventRecord(g.ev_cold_ring_compute[r.ring_slot], g.stream);
                    }
                    {
                        std::lock_guard<std::mutex> lk(st.mu);
                        for (const auto& r : batch) st.ring_free[r.ring_slot] = true;
                    }
                    st.cv.notify_all();
                }

                bool had_err = false;
                std::string em;
                {
                    std::unique_lock<std::mutex> lk(st.mu);
                    st.cv.wait(lk, [&]() { return !st.job_active; });
                    had_err = st.job_error;
                    if (had_err) em = st.error_msg;
                }
                plan.cold_stream_gpu = nullptr;
                if (fmask & 2) cudaStreamSynchronize(g.copy_stream);
                if (had_err) {
                    g.abort_cold_stream();
                    if (plan.cpu_async_started) {
                        cpu_pool->wait_groups_async();
                        plan.cpu_async_started = false;
                    }
                    wait_peer_after_error(g, plan.n_peer_tasks);
                    if (err) *err = em;
                    return false;
                }
            } else {
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);
                cudaEventSynchronize(g.ev_cold_host_h2d[buf]);    // streamed prefill shares these buffers
                cudaEventSynchronize(g.ev_cold_launch_h2d[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                const uint8_t* srcs[32];  // cold_stage_slots <= 32
                for (int si = 0; si < n_exp; ++si) srcs[si] = m.host_w1_p(plan.cold_pcie[(size_t)(base + si)].first);
                uint8_t* dsts[32];
                for (int si = 0; si < n_exp; ++si) dsts[si] = h_stage_base + (size_t)si * m.eb.total();
                copy_crew_locked(dsts, srcs, n_exp, m.eb.total());
                for (int si = 0; si < n_exp; ++si) {
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                if (tq2_imma_cold && c_grps > 1) {
                    std::sort(g.h_cold_groups[buf], g.h_cold_groups[buf] + c_grps,
                              [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.ev_cold_launch_h2d[buf], g.stream);
                if (m.is_tq2_t) {
                    const __nv_bfloat16* tq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    m.tq_dispatch.grouped(
                        tq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf],
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale,
                        m.had_w1, m.d_had_w1_signs, m.had_w2, m.d_had_w2_signs, g.stream);
                } else if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        if (T >= 32) {
            // The copy to the staging buffer would keep the card waiting here; the next layer runs it behind queued work.
            g.promo_later = &m;
            g.promo_later_T = T;
            g.promo_later_lru = plan.pre_chunk_lru;
            g.promo_later_cands = plan.promote_candidates;
        } else {
            launch_promotions(g, m, plan.promote_candidates, plan.pre_chunk_lru, T, stats);
        }
        return true;
    }

    // Phase 3b: position-free MoE tail (latent RMSNorm -> up_proj), capturable in next segment graph.
    void finish_moe_tail(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                         __nv_bfloat16* routed_out, int T) {
        const int L = cfg.expert_latent_dim;
        uint8_t* lat_q8 = (T <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 3 (combined): used by eager / batch / pipelined / MTP paths.
    bool finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan, std::string* err = nullptr) {
        if (!finish_moe_experts(g, m, cfg, T, stats, plan, -1, false, err)) return false;
        finish_moe_tail(g, m, cfg, routed_out, T);
        return true;
    }

    void sync_emb_stage(int buf = 0) {
        if (buf < 0 || buf > 1) return;
        const int gi = emb_stage_gpu[buf];
        if (gi >= 0 && gi < (int)gpus.size()) {
            auto& g = gpus[(size_t)gi];
            if (g.ev_emb_h2d[buf]) cudaEventSynchronize(g.ev_emb_h2d[buf]);
            emb_stage_gpu[buf] = -1;
        }
    }

    void mark_emb_stage_in_flight(GpuCtx& g, int buf = 0) {
        if (buf < 0 || buf > 1) return;
        if (g.ev_emb_h2d[buf]) {
            cudaEventRecord(g.ev_emb_h2d[buf], g.stream);
            for (size_t i = 0; i < gpus.size(); ++i) {
                if (&gpus[i] == &g) { emb_stage_gpu[buf] = (int)i; break; }
            }
        }
    }

    // Every path that writes h_streams_bridge (ps.h_bridge[0] is the same memory) calls this first.
    void sync_streams_bridge() {
        if (streams_bridge_gpu >= 0) cudaEventSynchronize(gpus[(size_t)streams_bridge_gpu].ev_streams_in);
        streams_bridge_gpu = -1;
    }

    // Hands the wide streams of card gi - 1 to card gi. The next piece overwrites h_streams_bridge (or, with P2P, the
    // previous card's d_streams) while card gi may still be one piece behind, so the copy into card gi must end first.
    bool pass_streams_to_card(int gi, size_t sbytes, std::string& err) {
        auto& g = gpus[(size_t)gi];
        auto& gprev = gpus[(size_t)(gi - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gprev.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gprev.stream));
        if (p2p_pair[(size_t)gi]) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            debug_expert_stream_delay(g, debug_streams_in_delay_ms, g.stream);
            NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            NC_CUDA_CHECK(cudaEventRecord(g.ev_streams_in, g.stream));
            NC_CUDA_CHECK(cudaStreamWaitEvent(gprev.stream, g.ev_streams_in, 0));
        } else {
            sync_streams_bridge();
            NC_CUDA_CHECK(cudaMemcpy(h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            debug_expert_stream_delay(g, debug_streams_in_delay_ms, g.stream);
            NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaEventRecord(g.ev_streams_in, g.stream));
            streams_bridge_gpu = gi;
        }
        return true;
    }

    // Per-slot MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch_slot(SlotState& sl, GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                            int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                            bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        sync_emb_stage();
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage[0]);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage[0], (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        mark_emb_stage_in_flight(gl);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool use_gpu_route = can_gpu_route(m.moe, cfg, T, false);
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_shortcut, T, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        sl.prefix_kv.on_mtp_write(sl.mtp_pos, tok_ids, T, is_speculative_draft, sl.checkpoints);
        run_dsa_mixer(gl, m.dsa, sl.mtp_cache, cfg, gl.d_normed, gl.d_mixer_out, sl.mtp_pos, T);
        sl.mtp_pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_ffn_in, T, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        if (use_gpu_route) {
            finish_moe_gpu_route(gl, m.moe, cfg, gl.d_routed_out, T);
        } else {
            sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step_slot(SlotState& sl, GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                           __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                           bool is_speculative_draft = false) {
        run_mtp_batch_slot(sl, gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }

    // Batched 1-token MTP draft step across multiple active slots simultaneously.
    void run_mtp_draft_multi(GpuCtx& gl, const NcConfig& cfg,
                             const std::vector<int>& slot_ids, const std::vector<int>& tok_ids,
                             const std::vector<const __nv_bfloat16*>& prev_h_ptrs,
                             __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh,
                             NcStats& stats, bool is_speculative_draft) {
        const int M = (int)slot_ids.size();
        if (M <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        sync_emb_stage();
        stage_token_embeddings(tok_ids.data(), M, H, cfg.vocab_size, h_emb_stage[0]);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage[0], (size_t)M * H * 2, cudaMemcpyHostToDevice, gl.stream);
        mark_emb_stage_in_flight(gl);
        for (int i = 0; i < M; ++i) {
            cudaMemcpyAsync(gl.d_mtp_res + (size_t)i * H, prev_h_ptrs[(size_t)i],
                            (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, M, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.norm_h, gl.d_ffn_in, M, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, M, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, M, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)M * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, M, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool use_gpu_route = can_gpu_route(m.moe, cfg, M, false);
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, M, H, cfg.norm_eps, gl.stream);
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_shortcut, M, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, M);
        }

        std::vector<int> row_offs((size_t)M);
        std::vector<int> row_cnts((size_t)M, 1);
        for (int i = 0; i < M; ++i) {
            row_offs[(size_t)i] = i;
            auto& sl = slots[(size_t)slot_ids[(size_t)i]];
            sl.prefix_kv.on_mtp_write(sl.mtp_pos, &tok_ids[(size_t)i], 1, is_speculative_draft, sl.checkpoints);
        }
        run_dsa_mixer_batch(gl, m.dsa, 0, true, slot_ids, row_offs, row_cnts, cfg,
                            gl.d_normed, gl.d_mixer_out, M, nullptr);
        for (int i = 0; i < M; ++i) {
            slots[(size_t)slot_ids[(size_t)i]].mtp_pos += 1;
        }

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)M * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, M, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            if (use_gpu_route) queue_moe_gpu_route(gl, m.moe, cfg, gl.d_ffn_in, M, nullptr, stats, promote_thresh);
            else queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, M);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, M);
        if (use_gpu_route) {
            finish_moe_gpu_route(gl, m.moe, cfg, gl.d_routed_out, M);
        } else {
            sync_and_dispatch_moe(gl, m.moe, cfg, M, has_sc && overlap_cpu, promote_thresh, stats, plan);
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, M, stats, plan);
        }

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)M * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)M * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, M, H, cfg.norm_eps, gl.stream);
        }
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

// Counts of the profile that was loaded (aged by 1/8) plus the hits since then. Repeated calls write the same base, so a
// server can save while it runs: a killed process then still leaves a profile for the next start.
void NcEngine::save_expert_profile(double min_gap_s) {
    if (!impl_ || impl_->eprof_path.empty() || cfg_.num_moe_layers <= 0 || cfg_.num_experts <= 0) return;
    const auto now = std::chrono::steady_clock::now();
    if (min_gap_s > 0.0 && std::chrono::duration<double>(now - impl_->eprof_saved_at).count() < min_gap_s) return;
    std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
    if (impl_->eprof_counts.size() == merged.size())
        for (size_t i = 0; i < merged.size(); ++i) merged[i] = impl_->eprof_counts[i] * 7u / 8u;
    uint64_t hits = 0;
    int moe_idx = 0;
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = bw.moe.profile_hits[(size_t)e];
                hits += h;
                merged[(size_t)moe_idx * cfg_.num_experts + e] += h;
            }
        }
        moe_idx++;
    }
    impl_->eprof_saved_at = now;
    if (hits == impl_->eprof_saved_hits) return;
    Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    impl_->eprof_saved_hits = hits;
}

void NcEngine::unload() {
    if (!impl_) return;
    if (impl_->pipe.s0_ticks > 0 || impl_->pipe.s1_ticks > 0) {
        const double avg0 = impl_->pipe.s0_ticks ? (impl_->pipe.s0_ms_sum / (double)impl_->pipe.s0_ticks) : 0.0;
        const double avg1 = impl_->pipe.s1_ticks ? (impl_->pipe.s1_ms_sum / (double)impl_->pipe.s1_ticks) : 0.0;
        const int d0 = impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : 0;
        const int d1 = impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : 0;
        std::fprintf(stderr,
                     "[nc] pipeline stats: stage0(GPU%d)=%.2f ms/tick (%llu ticks) | stage1(GPU%d)=%.2f ms/tick (%llu ticks) | overlap=%llu ticks (prefill=%llu)\n",
                     d0, avg0, (unsigned long long)impl_->pipe.s0_ticks,
                     d1, avg1, (unsigned long long)impl_->pipe.s1_ticks,
                     (unsigned long long)impl_->pipe.overlap_ticks,
                     (unsigned long long)impl_->pipe.pf_overlap_ticks);
        std::fflush(stderr);
    }
    impl_->pipe.shutdown_and_free(
        impl_->gpus.size() >= 1 ? impl_->gpus[0].dev_id : -1,
        impl_->gpus.size() >= 2 ? impl_->gpus[1].dev_id : -1);
    for (auto& g : impl_->gpus) {
        if (g.stream && !g.pending_route_ids.empty()) {
            cudaSetDevice(g.dev_id);
            cudaStreamSynchronize(g.stream);
        }
        Impl::drain_pending_route_ids(g, stats_);
    }
    save_expert_profile();
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream || g.expert_stream) {
            cudaSetDevice(g.dev_id);
            if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
            if (g.expert_stream) { cudaStreamSynchronize(g.expert_stream); g.expert_stream_pending = false; }
        }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& sl : impl_->slots) {
        impl_->destroy_slot_graphs(sl);
        for (size_t gi = 0; gi < sl.d_rb_desc.size() && gi < impl_->gpus.size(); ++gi) {
            if (sl.d_rb_desc[gi]) {
                cudaSetDevice(impl_->gpus[gi].dev_id);
                cudaFree(sl.d_rb_desc[gi]);
                sl.d_rb_desc[gi] = nullptr;
            }
        }
        for (auto& dc : sl.dsa_caches) {
            nc_kv_pinned_free(dc.host_buf);
            dc.k_vmm.release();
            dc.v_vmm.release();
            dc.idx_vmm.release();
        }
        nc_kv_pinned_free(sl.mtp_cache.host_buf);
        sl.mtp_cache.k_vmm.release();
        sl.mtp_cache.v_vmm.release();
        sl.mtp_cache.idx_vmm.release();
    }
    impl_->slots.clear();
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    for (int b = 0; b < 2; ++b) {
        if (impl_->h_emb_stage[b]) { cudaFreeHost(impl_->h_emb_stage[b]); impl_->h_emb_stage[b] = nullptr; }
        impl_->emb_stage_gpu[b] = -1;
    }
    impl_->streams_bridge_gpu = -1;
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->copy_crew.reset();
    impl_->emb_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->hadamard = NcHadamardSpec{};
    impl_->tq_expert_count = 0;
    impl_->debug_cold_stream_delay_ms = 0;
    impl_->debug_cold_stream_fault_mask = 0;
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

// Pinned host-to-card copy speed in GB/s of the current device (two 16 MiB copies, about 2 ms), 0 if it cannot be measured.
static double nc_probe_h2d_gbps(cudaStream_t stream) {
    double gbps = 0.0;
    constexpr size_t PROBE_B = 16ULL << 20;
    void *h_pr = nullptr, *d_pr = nullptr;
    if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
        std::memset(h_pr, 0, PROBE_B);
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        cudaEventCreate(&pe0);
        cudaEventCreate(&pe1);
        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
        cudaEventRecord(pe0, stream);
        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
        cudaEventRecord(pe1, stream);
        cudaEventSynchronize(pe1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
        {
            // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
            // (warm copy first, then three timed 16 MiB copies, all synchronized).
            (void)cudaStreamSynchronize(stream);
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, stream);
            (void)cudaStreamSynchronize(stream);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
        }
#endif
        gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
    if (d_pr) cudaFree(d_pr);
    if (h_pr) cudaFreeHost(h_pr);
    if (gbps == 0.0) (void)cudaGetLastError();  // a failed allocation is not an error of the caller
    return gbps;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    if (opts.max_slots < 1 || opts.max_slots > 8) {
        err = "invalid --parallel/--slots value " + std::to_string(opts.max_slots) + " (must be 1..8)";
        return false;
    }
    if (opts.kv_resident < 0) {
        err = "invalid --kv-resident value " + std::to_string(opts.kv_resident) + " (must be >= 0)";
        return false;
    }
    if (opts.kv_resident > 0 && opts.kv_resident_chunk <= 0) {
        err = "invalid --kv-resident-chunk value " + std::to_string(opts.kv_resident_chunk) + " (must be > 0)";
        return false;
    }
    if (opts.elastic && opts.kv_resident > 0) {
        err = "--elastic and --kv-resident cannot be combined: --kv-resident keeps a fixed VRAM resident pool "
              "backed by pinned host RAM, while --elastic dynamically maps full KV in CUDA VMM. "
              "Use --kv-resident without --elastic.";
        return false;
    }
    opts_ = opts;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) {
#if defined(STRATA_USE_HIP)
            std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
#else
            std::fprintf(stderr, "[nc] --cuda-graph: coalesced decode / verify segments and T=1 experts run as CUDA graphs\n");
#endif
        }
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
        if (!parse_nc_hadamard_from_gguf(impl_->gguf, cfg_, impl_->hadamard, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    const int n_dsa_with_mtp = cfg_.num_dsa_layers + ((opts.load_mtp && cfg_.has_mtp) ? 1 : 0);
    if (!opts.kv_type_layers.empty() &&
        (int)opts.kv_type_layers.size() != cfg_.num_dsa_layers &&
        (int)opts.kv_type_layers.size() != n_dsa_with_mtp) {
        err = "--kv-layers expects " + std::to_string(cfg_.num_dsa_layers) +
              (n_dsa_with_mtp > cfg_.num_dsa_layers ? (" or " + std::to_string(n_dsa_with_mtp)) : "") +
              " entries (one per DSA layer, MTP last), got " + std::to_string(opts.kv_type_layers.size());
        return false;
    }
    if (!opts.idx_kv_type_layers.empty() &&
        (int)opts.idx_kv_type_layers.size() != cfg_.num_dsa_layers &&
        (int)opts.idx_kv_type_layers.size() != n_dsa_with_mtp) {
        err = "--kv-idx-layers expects " + std::to_string(cfg_.num_dsa_layers) +
              (n_dsa_with_mtp > cfg_.num_dsa_layers ? (" or " + std::to_string(n_dsa_with_mtp)) : "") +
              " entries (one per DSA layer, MTP last), got " + std::to_string(opts.idx_kv_type_layers.size());
        return false;
    }
    bool any_layer_kvarn = nc_kv_is_kvarn(opts.kv_type);
    bool any_layer_q8_q4 = (opts.kv_type == NcKvType::Q8_0 || opts.kv_type == NcKvType::Q4_0);
    bool any_layer_idx_q8 = (opts.idx_kv_type == NcIdxKvType::Q8);
    bool any_layer_idx_kvarn5 = (opts.idx_kv_type == NcIdxKvType::KVARN5);
    for (int di = 0; di < n_dsa_with_mtp; ++di) {
        const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(di, opts);
        if (nc_kv_is_kvarn(lkv)) any_layer_kvarn = true;
        if (lkv == NcKvType::Q8_0 || lkv == NcKvType::Q4_0) any_layer_q8_q4 = true;
        if (lidx == NcIdxKvType::Q8) any_layer_idx_q8 = true;
        if (lidx == NcIdxKvType::KVARN5) any_layer_idx_kvarn5 = true;
    }
    if (any_layer_kvarn) {
        if (cfg_.head_dim != 256 || cfg_.n_kv_heads != 1) {
            err = "KVarN KV cache (--kv kvarn5/kvarn65/kvarn56) requires head_dim == 256 and n_kv_heads == 1 (got head_dim " +
                  std::to_string(cfg_.head_dim) + ", n_kv_heads " + std::to_string(cfg_.n_kv_heads) + ")";
            return false;
        }
    }
    if (any_layer_q8_q4 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if ((any_layer_idx_q8 || any_layer_idx_kvarn5) && (cfg_.dsa_head_dim != 128 || cfg_.dsa_n_heads < 1 || cfg_.dsa_n_heads > 8)) {
        err = "Quantized indexer K cache (--kv-idx q8/kvarn5) requires dsa_head_dim == 128 and 1..8 indexer heads (got head_dim " +
              std::to_string(cfg_.dsa_head_dim) + ", heads " + std::to_string(cfg_.dsa_n_heads) + ")";
        return false;
    }
#if defined(STRATA_USE_HIP)
    if (any_layer_idx_kvarn5) {
        err = "KVarN-5 indexer K cache (--kv-idx kvarn5) is not supported on HIP builds";
        return false;
    }
#endif
    {
        const int min_kv_res = std::max(1, cfg_.dsa_topk);
        if (opts.kv_resident > 0 && opts.kv_resident < min_kv_res) {
            err = "--kv-resident " + std::to_string(opts.kv_resident) +
                  " is below the minimum " + std::to_string(min_kv_res) +
                  " (= dsa_topk): one sparse DSA attention step can attend to up to dsa_topk distinct KV rows simultaneously.";
            return false;
        }
        impl_->eff_kv_resident = (opts.kv_resident > 0 && opts.kv_resident < opts.max_ctx) ? opts.kv_resident : 0;
        if (opts.kv_resident > 0 && impl_->eff_kv_resident == 0 && !opts.quiet) {
            std::fprintf(stderr, "[nc] --kv-resident %d >= --ctx %d: context fits in VRAM, KV streaming disabled\n",
                         opts.kv_resident, opts.max_ctx);
        }
    }
    std::vector<int32_t> draft_vocab_ids;
    if (!std::isfinite(opts.mtp_draft_p_min) || opts.mtp_draft_p_min < 0.0f) {
        err = "--mtp-draft-p-min must be finite and >= 0";
        return false;
    }
    if (opts.mtp_draft_n_min < 0) {
        err = "--mtp-draft-n-min must be >= 0";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_temp) || opts.mtp_draft_temp < 0.0f) {
        err = "--mtp-draft-temp must be finite and >= 0";
        return false;
    }
    if (opts.mtp_draft_top_k < 0) {
        err = "--mtp-draft-top-k must be >= 0";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_top_p) || opts.mtp_draft_top_p <= 0.0f || opts.mtp_draft_top_p > 1.0f) {
        err = "--mtp-draft-top-p must be finite and in (0, 1]";
        return false;
    }
    if (!std::isfinite(opts.mtp_draft_min_p) || opts.mtp_draft_min_p < 0.0f || opts.mtp_draft_min_p >= 1.0f) {
        err = "--mtp-draft-min-p must be finite and in [0, 1)";
        return false;
    }
    if (!opts.mtp_draft_vocab_path.empty()) {
        if (!nc_load_draft_vocab_file(opts.mtp_draft_vocab_path, cfg_.vocab_size, draft_vocab_ids, err)) {
            return false;
        }
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            for (const auto& kv : impl_->mtp_gguf.meta()) {
                if (kv.first.rfind("prism.hadamard.", 0) == 0) {
                    err = "prism.hadamard metadata in external --mtp-gguf is not supported";
                    return false;
                }
            }
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    // A GGUF brings its own expert size with each layer; starting from the MXFP4 size would leave most of the staging unused.
    impl_->max_eb_total = impl_->is_gguf ? 0 : impl_->eb.total();
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->tq_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
#if !defined(STRATA_USE_HIP)
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.expert_stream, cudaStreamNonBlocking));
#endif
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        g.gpu_buckets.resize((size_t)cfg_.num_experts);
        g.peer_buckets.resize((size_t)cfg_.num_experts);
        g.cpu_buckets.resize((size_t)cfg_.num_experts);
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        if (impl_->gpus[(size_t)(i - 1)].dev_id == impl_->gpus[(size_t)i].dev_id) continue;
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    size_t draft_head_est_bytes = 0;
    if (opts.load_mtp && cfg_.has_mtp && !draft_vocab_ids.empty()) {
        NcQuantType est_qt = NcQuantType::BF16;
        if (impl_->is_gguf) {
            if (const GgufTensorInfo* oti = impl_->gguf.find("output.weight")) {
                est_qt = (oti->qtype == NcQuantType::MXFP4_BLK) ? NcQuantType::BF16 : oti->qtype;
            }
        } else if (const TensorLoc* oloc = impl_->st.find("output.weight")) {
            if (oloc->dtype == "F8_E4M3" || oloc->dtype == "U8") est_qt = NcQuantType::FP8_B32;
        }
        if (!nc_draft_vocab_qtype_supported(est_qt, cfg_.dim)) {
            err = std::string("unsupported output.weight quantization type for --mtp-draft-vocab: ") +
                  nc_qtype_name(est_qt);
            return false;
        }
        draft_head_est_bytes = nc_draft_vocab_head_bytes(est_qt, (int)draft_vocab_ids.size(), cfg_.dim);
    }

    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_min_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_max_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_per_layer.assign((size_t)cfg_.num_moe_layers, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        // Shift one extra block off GPU 1 when a large draft head (>= 512 MiB, e.g. 64K BF16) is added.
        if (draft_head_est_bytes >= (512ULL << 20) && auto_split < n_blocks - 1) auto_split += 1;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0) + (double)draft_head_est_bytes;
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    double auto_chunk_gbps = 0.0;  // host-to-card speed measured for the automatic chunk, 0 if it was not needed
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const int n_dsa_est_i  = cfg_.num_dsa_layers + ((opts.load_mtp && cfg_.has_mtp) ? 1 : 0);
        const int active_kv_res = impl_->eff_kv_resident;
        const size_t eff_ctx   = opts.elastic ? (size_t)std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens)) : (size_t)opts.max_ctx;
        const size_t kv_vram_rows = (active_kv_res > 0) ? (size_t)active_kv_res : eff_ctx;
        size_t per_slot_kv_est = 0;
        for (int di = 0; di < n_dsa_est_i; ++di) {
            const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
            const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(di, opts);
            const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, lkv);
            const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, lkv);
            size_t idx_b = nc_idx_kv_buffer_bytes((int)eff_ctx, cfg_.dsa_head_dim, lidx);
            if (lidx == NcIdxKvType::KVARN5) {
                idx_b += (size_t)NC_IDX_KVARN5_STAGE_GROUPS * (size_t)NC_IDX_KVARN5_GROUP * 128u * sizeof(uint16_t) +
                         (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
            }
            per_slot_kv_est += kv_vram_rows * (k_row_b + v_row_b) + idx_b;
            if (active_kv_res > 0) {
                per_slot_kv_est += nc_kv_stream_map_bytes(opts.max_ctx, active_kv_res);
            }
            if (nc_kv_is_kvarn(lkv)) {
                const size_t slices   = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
                const size_t tok_m_rows = (active_kv_res > 0) ? (size_t)active_kv_res : (size_t)opts.max_ctx;
                const size_t tok_m_b  = tok_m_rows * slices * 4u * sizeof(uint16_t);
                const size_t grp_m_b  = n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
                const size_t stage_b  = 2u * (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                        (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
                per_slot_kv_est += tok_m_b + grp_m_b + stage_b;
            }
        }
        size_t rot_b = 0;
        if (any_layer_kvarn) {
            // Reserve worst-case auto-chunk (4096) FP32 FWHT rotation scratch per GPU.
            rot_b = (size_t)n_gpus * 2u * 4096u * (size_t)cfg_.head_dim * sizeof(float);
        }
        const bool est_gdp_hist = (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0;
        const size_t gdp_layer_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                   (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        per_slot_kv_est += (size_t)cfg_.num_gdp_layers * gdp_layer_b * (est_gdp_hist ? 7u : 1u);
        size_t kv_est = per_slot_kv_est * (size_t)opts.max_slots + rot_b;
        const size_t need_b = model_bytes + kv_est + draft_head_est_bytes;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
#if !defined(STRATA_USE_HIP)
        // One card that cannot hold the model: a larger chunk lets many tokens share one upload of each missing expert.
        // RTX 4090 Laptop, 24 GB/s, 16k prompts: 360 to 498 tokens/s with 256 on the processor, 1887 to 2404 with 2048 and uploads.
        const char* cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        if (Tmax < 2048 && n_gpus == 1 && opts.peer_device < 0 && model_bytes > sum_free_b && sum_free_b >= (12ULL << 30) &&
            !(cold_env && std::atoi(cold_env) == 0)) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[0]));
            if (nc_tc_ok(nc_device_sm_version(opts.gpu_ids[0]))) {
                const double gbps = nc_probe_h2d_gbps(nullptr);
                if (gbps >= 20.0) { Tmax = 2048; auto_chunk_gbps = gbps; }
            }
        }
#endif
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    for (int b = 0; b < 2; ++b) {
        NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage[b], (size_t)Tmax * H * sizeof(uint16_t)));
    }
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        // Work space of the mixers and of the feed-forward part: one block runs one of them at a time on g.stream and nothing in here
        // outlives it, so the sets share the same memory.
        {
            size_t off = 0, need = 0, dsa_end = 0;
            uint8_t* base = nullptr;
            // Copy of the host K/V rows for prompt reading (--kv-resident): without it attention reads the rows over PCIe one by one, which
            // costs a third of the prompt speed. It gets the space the DSA mixer leaves free here, at least 32,768 rows.
            size_t kv_k_b = 0, kv_v_b = 0, kv_m_b = 0;
            int kv_rows = 0;
            if (impl_->eff_kv_resident > 0) {
                auto widen = [&](int d) {
                    const NcKvType lkv = Impl::resolve_layer_kv_type(d, opts);
                    kv_k_b = std::max(kv_k_b, nc_kv_k_row_bytes(cfg_.head_dim, lkv));
                    kv_v_b = std::max(kv_v_b, nc_kv_v_row_bytes(cfg_.head_dim, lkv));
                    if (nc_kv_is_kvarn(lkv))
                        kv_m_b = std::max(kv_m_b, (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) * 4u * sizeof(uint16_t));
                };
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b)
                    if (cfg_.blocks[(size_t)b].mixer == MixerKind::DSA_MQA) widen(cfg_.blocks[(size_t)b].dsa_idx);
                if (gi == n_gpus - 1 && opts.load_mtp && cfg_.has_mtp) widen(cfg_.num_dsa_layers);
            }
            auto add = [&](auto*& p, size_t count) {
                using E = std::remove_reference_t<decltype(*p)>;
                if (base != nullptr) p = reinterpret_cast<E*>(base + off);
                off += (count * sizeof(E) + 255u) & ~size_t(255);
            };
            auto lay_out = [&]() {
                off = 0;  // GDP mixer
                // The convolution outputs overlap the fused projection after its first row: with several tokens the fused rows are split
                // into q, k, v, ... before the convolution runs, with one token only the first row is read afterwards.
                add(g.d_gdp_fused, (size_t)Tmax * gdp_fused_dim);
                const size_t fused_end = off;
                off = ((size_t)gdp_fused_dim * sizeof(__nv_bfloat16) + 255u) & ~size_t(255);
                add(g.d_gdp_q_c, (size_t)Tmax * cfg_.gdp_q_dim());
                add(g.d_gdp_k_c, (size_t)Tmax * cfg_.gdp_k_dim());
                add(g.d_gdp_v_c, (size_t)Tmax * cfg_.gdp_v_dim());
                off = std::max(off, fused_end);
                add(g.d_gdp_q, (size_t)Tmax * cfg_.gdp_q_dim());
                add(g.d_gdp_k, (size_t)Tmax * cfg_.gdp_k_dim());
                add(g.d_gdp_v, (size_t)Tmax * cfg_.gdp_v_dim());
                add(g.d_gdp_gate, (size_t)Tmax * cfg_.gdp_o_dim());
                add(g.d_gdp_decay, (size_t)Tmax * cfg_.gdp_n_v_heads);
                add(g.d_gdp_beta, (size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder);
                add(g.d_gdp_o, (size_t)Tmax * cfg_.gdp_o_dim());
                add(g.d_gdp_onorm, (size_t)Tmax * cfg_.gdp_o_dim());
                need = std::max(need, off);
                off = 0;  // DSA mixer
                add(g.d_dsa_fused, (size_t)Tmax * dsa_fused_dim);
                add(g.d_dsa_q, (size_t)Tmax * cfg_.n_heads * cfg_.head_dim);
                add(g.d_dsa_k, (size_t)Tmax * cfg_.head_dim);
                add(g.d_dsa_v, (size_t)Tmax * cfg_.head_dim);
                add(g.d_dsa_o, (size_t)Tmax * cfg_.n_heads * cfg_.head_dim);
                add(g.d_idx_qin, (size_t)Tmax * H);
                add(g.d_idx_q, (size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim);
                add(g.d_idx_k, (size_t)Tmax * cfg_.dsa_head_dim);
                add(g.d_idx_kn, (size_t)Tmax * cfg_.dsa_head_dim);
                add(g.d_idx_w, (size_t)Tmax * cfg_.dsa_n_heads);
                add(g.d_idx_topk, (size_t)Tmax * cfg_.dsa_topk);
                add(g.d_idx_scores, (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx);
                add(g.d_idx_topk_scratch, nc_dsa_topk_scratch_u32(opts.max_ctx));
                if (kv_rows > 0) {
                    add(g.d_kv_scratch_k, (size_t)kv_rows * kv_k_b);
                    add(g.d_kv_scratch_v, (size_t)kv_rows * kv_v_b);
                    if (kv_m_b > 0) {
                        add(g.d_kv_scratch_tok_meta, (size_t)kv_rows * kv_m_b / sizeof(uint16_t));
                        add(g.d_kv_scratch_kvarn_desc, 1);
                    }
                }
                dsa_end = off;
                need = std::max(need, off);
                off = 0;  // dense feed-forward
                add(g.d_dense_inter, (size_t)Tmax * cfg_.hidden_dim);
                need = std::max(need, off);
                off = 0;  // expert feed-forward
                add(g.d_shared_inter, (size_t)Tmax * I);
                if (impl_->is_gguf || impl_->has_mtp_gguf) {
                    add(g.d_moe_glat_q8, (size_t)Tmax * K * nc_act_img_col_bytes(L));
                    add(g.d_moe_inter_q8, (size_t)Tmax * K * nc_act_img_col_bytes(I));
                }
                need = std::max(need, off);
            };
            lay_out();
            if (kv_k_b > 0 && kv_v_b > 0) {
                const size_t row_b = kv_k_b + kv_v_b + kv_m_b;
                const size_t spare_b = need - dsa_end;
                const size_t extra_b = sizeof(strata::kernels::KvarnAttnPool) + 4u * 256u;  // descriptor and rounding
                kv_rows = (int)std::min<size_t>((size_t)opts.max_ctx, std::max<size_t>(32768u, spare_b > extra_b ? (spare_b - extra_b) / row_b : 0u));
                lay_out();
                g.kv_scratch_max_rows       = kv_rows;
                g.kv_scratch_k_row_bytes    = kv_k_b;
                g.kv_scratch_v_row_bytes    = kv_v_b;
                g.kv_scratch_meta_row_bytes = kv_m_b;
            }
            if (!(base = g.dev_alloc<uint8_t>(need, err))) return false;
            lay_out();
        }
        const size_t max_split_slots = nc_mqa_min_split_slots(Tmax);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;
        if (any_layer_idx_kvarn5) {
            const size_t q_rot_el = (size_t)GpuCtx::IDX_TILE * (size_t)cfg_.dsa_n_heads * (size_t)cfg_.dsa_head_dim;
            if (!(g.d_idx_kvarn5_q_rot = g.dev_alloc<float>(q_rot_el, err))) return false;
        }
        if (any_layer_kvarn) {
            if (!(g.d_kvarn_k_rot = g.dev_alloc<float>((size_t)Tmax * cfg_.head_dim, err))) return false;
            if (!(g.d_kvarn_v_rot = g.dev_alloc<float>((size_t)Tmax * cfg_.head_dim, err))) return false;
        }

        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf || impl_->has_mtp_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            const int exp_t = std::min(Tmax, GpuCtx::GPU_ROUTE_MAX_T);
            if (exp_t > 0 && K > 0 && L > 0 && I > 0) {
                if (!(g.d_exp_glat_q8  = g.dev_alloc<uint8_t>((size_t)exp_t * (size_t)K * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_exp_inter_q8 = g.dev_alloc<uint8_t>((size_t)exp_t * (size_t)K * nc_act_img_col_bytes(I), err))) return false;
            }
            if (impl_->hadamard.active && impl_->hadamard.explicit_signs) {
                for (const auto& kv : impl_->hadamard.signs_by_width) {
                    float* dp = g.dev_alloc<float>(kv.second.size(), err);
                    if (!dp) return false;
                    NC_CUDA_CHECK(cudaMemcpy(dp, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice));
                    g.d_had_signs[kv.first] = dp;
                }
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_route_ids_ring,
                                     (size_t)GpuCtx::ROUTE_IDS_RING * (size_t)GpuCtx::ROUTE_IDS_MAX_ELEMS * sizeof(int32_t)));
        g.route_ids_cur = 0;
        g.pending_route_ids.clear();
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
#if !defined(STRATA_USE_HIP)
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_expert_ready, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_expert_done, cudaEventDisableTiming));
#endif
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_streams_in, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_emb_h2d[b], cudaEventDisableTiming));
        }
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

#if defined(STRATA_USE_HIP)
    impl_->gpu_route_on = false;
    for (auto& g : impl_->gpus) g.expert_stream_mode = 0;
#else
    {
        const char* v = std::getenv("STRATA_NC_GPU_ROUTE");
        impl_->gpu_route_on = !(v && v[0] == '0' && v[1] == '\0');
    }
    {
        const char* v = std::getenv("STRATA_NC_EXPERT_STREAM");
        int env_mode = -1;
        if (v && v[0] == '0' && v[1] == '\0') env_mode = 0;
        else if (v && v[0] == '1' && v[1] == '\0') env_mode = 1;
        else if (v && v[0] == '2' && v[1] == '\0') env_mode = 2;
        for (auto& g : impl_->gpus) {
            g.expert_stream_mode = (env_mode >= 0) ? env_mode
                                                   : ((g.sm_version >= 75 && g.sm_version <= 79) ? 1 : 0);
        }
    }
#endif
    impl_->blocks.resize((size_t)n_blocks);
    impl_->slots.resize((size_t)opts.max_slots);
    for (int s = 0; s < opts.max_slots; ++s) {
        auto& sl = impl_->slots[(size_t)s];
        sl.seg_graphs.resize((size_t)n_gpus);
        sl.seg_graph_bad.resize((size_t)n_gpus);
        sl.gdp_states.resize((size_t)cfg_.num_gdp_layers);
        sl.dsa_caches.resize((size_t)cfg_.num_dsa_layers);
        sl.d_rb_desc.assign((size_t)n_gpus, nullptr);
        sl.n_rb_desc.assign((size_t)n_gpus, 0);
        sl.rb_max_bytes.assign((size_t)n_gpus, 0);
        sl.elastic_dsas.resize((size_t)n_gpus);
        sl.kv_mapped_tokens.assign((size_t)n_gpus, 0);
    }
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true,
                                                     impl_->hadamard.has_w1(b), impl_->hadamard.has_w2(b),
                                                     &impl_->hadamard)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        const bool want_mtp_or_lookup = (opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0;
        const int logits_cap = (opts.max_slots == 1)
            ? 6
            : (want_mtp_or_lookup
                ? std::min(48, std::max(8, opts.max_slots * (std::min(opts.mtp_depth, 5) + 1)))
                : std::max(8, opts.max_slots));
        const int argmax_cap = (opts.max_slots == 1) ? 64 : (logits_cap + 48);
        gl.logits_cap = logits_cap;
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)logits_cap * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>((size_t)argmax_cap, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>((size_t)argmax_cap, err))) return false;
        if (!(gl.d_cand_max     = gl.dev_alloc<float>((size_t)logits_cap * 64u, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>((size_t)logits_cap, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>((size_t)logits_cap * 1024u, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>((size_t)logits_cap * (1024u + 64u), err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (impl_->has_mtp_gguf && (impl_->hadamard.mtp_has_w1() || impl_->hadamard.mtp_has_w2()) && !opts.quiet) {
                    std::fprintf(stderr, "[nc] Note: external --mtp-gguf overrides main GGUF embedded MTP prism.hadamard roles\n");
                }
                const bool mtp_had_w1 = (!impl_->has_mtp_gguf) && impl_->hadamard.mtp_has_w1();
                const bool mtp_had_w2 = (!impl_->has_mtp_gguf) && impl_->hadamard.mtp_has_w2();
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false,
                                                     mtp_had_w1, mtp_had_w2, &impl_->hadamard)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (opts.max_slots > 1) {
                if (!(gl.d_mtp_prev_h = gl.dev_alloc<__nv_bfloat16>((size_t)opts.max_slots * H, err))) return false;
            }
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
            if (!draft_vocab_ids.empty()) {
                auto alloc_fn = [&](size_t nb, std::string& aerr) -> uint8_t* {
                    return gl.dev_alloc<uint8_t>(nb, aerr);
                };
                if (!nc_gather_draft_head(gl.output_w, draft_vocab_ids, gl.draft_output_w, alloc_fn, gl.stream, err)) {
                    return false;
                }
                gl.h_draft_vocab = draft_vocab_ids;
                const double draft_mib = (double)nc_draft_vocab_head_bytes(gl.output_w.qtype, gl.draft_output_w.N, H) / (1024.0 * 1024.0);
                const double full_mib  = (double)nc_draft_vocab_head_bytes(gl.output_w.qtype, cfg_.vocab_size, H) / (1024.0 * 1024.0);
                if (!opts.quiet) {
                    std::fprintf(stderr, "[nc] MTP draft head: %d/%d tokens (%s, %.1f MiB vs %.1f MiB full)\n",
                                 gl.draft_output_w.N, cfg_.vocab_size, nc_qtype_name(gl.output_w.qtype), draft_mib, full_mib);
                }
            }
        } else if (!draft_vocab_ids.empty() && !opts.quiet) {
            std::fprintf(stderr, "[nc] Note: --mtp-draft-vocab has no effect because MTP is not loaded\n");
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // ---- Per-slot KV + indexer + GDP + MTP state budget check and allocation ----
    {
        const bool alloc_gdp_hist = impl_->is_gguf
            ? ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0)
            : (opts.load_mtp || opts.lookup_min_match > 0);
        const size_t gdp_base_b = ((size_t)cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3u * 2u +
                                  (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t gdp_layer_b = gdp_base_b * (alloc_gdp_hist ? 7u : 1u);

        const int active_kv_res = impl_->eff_kv_resident;
        const size_t idx_vram_ctx = opts.elastic
            ? (size_t)std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens))
            : (size_t)opts.max_ctx;
        const size_t kv_vram_rows = (active_kv_res > 0) ? (size_t)active_kv_res : idx_vram_ctx;

        auto calc_dsa_layer_bytes = [&](int dsa_layer_idx, size_t& out_idx_b) -> size_t {
            const NcKvType lkv = Impl::resolve_layer_kv_type(dsa_layer_idx, opts);
            const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(dsa_layer_idx, opts);
            const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, lkv);
            const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, lkv);
            out_idx_b = nc_idx_kv_buffer_bytes((int)idx_vram_ctx, cfg_.dsa_head_dim, lidx);
            if (lidx == NcIdxKvType::KVARN5) {
                out_idx_b += (size_t)NC_IDX_KVARN5_STAGE_GROUPS * (size_t)NC_IDX_KVARN5_GROUP * 128u * sizeof(uint16_t) +
                             (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
            }
            size_t b = kv_vram_rows * (k_row_b + v_row_b) + out_idx_b;
            if (active_kv_res > 0) {
                b += nc_kv_stream_map_bytes(opts.max_ctx, active_kv_res);
            }
            if (nc_kv_is_kvarn(lkv)) {
                const size_t slices   = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(opts.max_ctx);
                const size_t tok_m_rows = (active_kv_res > 0) ? (size_t)active_kv_res : (size_t)opts.max_ctx;
                const size_t tok_m_b  = tok_m_rows * slices * 4u * sizeof(uint16_t);
                const size_t grp_m_b  = n_groups * slices * 3u * (size_t)strata::kernels::KVARN_RECORD_DIM * sizeof(uint16_t);
                const size_t stage_b  = 2u * (size_t)strata::kernels::KVARN_STAGE_GROUPS *
                                        (size_t)strata::kernels::KVARN_GROUP * (size_t)cfg_.head_dim * sizeof(uint16_t);
                const size_t desc_cnt = (active_kv_res > 0) ? 2u : 1u;
                b += tok_m_b + grp_m_b + stage_b + 4u * sizeof(int32_t) +
                     desc_cnt * sizeof(strata::kernels::KvarnAttnPool);
            }
            return b;
        };

        std::vector<size_t> per_slot_gpu_b((size_t)n_gpus, 0);
        size_t per_slot_idx_b = 0;
        int total_dsa_layers_per_slot = 0;
        for (int b = 0; b < n_blocks; ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer == MixerKind::GDP) {
                per_slot_gpu_b[(size_t)bw.gpu_slot] += gdp_layer_b;
            } else {
                size_t lidx_b = 0;
                per_slot_gpu_b[(size_t)bw.gpu_slot] += calc_dsa_layer_bytes(bw.spec.dsa_idx, lidx_b);
                per_slot_idx_b += lidx_b;
                total_dsa_layers_per_slot++;
            }
        }
        per_slot_gpu_b[(size_t)(n_gpus - 1)] += (size_t)H * sizeof(__nv_bfloat16);
        if (impl_->mtp.loaded) {
            size_t mtp_idx_b = 0;
            per_slot_gpu_b[(size_t)(n_gpus - 1)] += calc_dsa_layer_bytes(cfg_.num_dsa_layers, mtp_idx_b);
            per_slot_idx_b += mtp_idx_b;
            total_dsa_layers_per_slot++;
        }

        impl_->eff_kv_resident_lazy = false;
        impl_->eff_kv_resident_chunk = 0;
        if (active_kv_res > 0 && opts.kv_resident_lazy) {
            std::string lazy_reason;
            if (nc_kv_lazy_supported(opts.gpu_ids.data(), n_gpus, lazy_reason)) {
                auto gcd_sz = [](size_t a, size_t b) {
                    while (b != 0) { size_t t = a % b; a = b; b = t; }
                    return a ? a : size_t(1);
                };
                size_t row_align = 1;
                for (int di = 0; di < total_dsa_layers_per_slot; ++di) {
                    const NcKvType lkv = Impl::resolve_layer_kv_type(di, opts);
                    const bool is_kvarn = nc_kv_is_kvarn(lkv);
                    const size_t slices = is_kvarn ? (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
                    const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
                    const size_t row_b[3] = { nc_kv_k_row_bytes(cfg_.head_dim, lkv),
                                              nc_kv_v_row_bytes(cfg_.head_dim, lkv),
                                              tok_meta_row_b };
                    const size_t la = nc_kv_lazy_row_align(row_b, is_kvarn ? 3 : 2);
                    row_align = (row_align / gcd_sz(row_align, la)) * la;
                }
                const size_t req_chunk = (size_t)std::max(1, opts.kv_resident_chunk);
                const size_t aligned_chunk = ((req_chunk + row_align - 1u) / row_align) * row_align;
                impl_->eff_kv_resident_lazy = true;
                impl_->eff_kv_resident_chunk = (int)aligned_chunk;
            } else if (!opts.quiet) {
                std::fprintf(stderr, "[nc] --kv-resident-lazy fallback to full host pinning: %s\n",
                             lazy_reason.c_str());
            }
        }

        size_t total_per_slot_b = 0;
        for (size_t b : per_slot_gpu_b) total_per_slot_b += b;
        placement_.max_slots = opts.max_slots;
        placement_.slot_kv_state_mib = (double)total_per_slot_b / (1024.0 * 1024.0);
        placement_.slot_idx_cache_mib = (double)per_slot_idx_b / (1024.0 * 1024.0);
        placement_.total_idx_cache_gib = (double)(per_slot_idx_b * (size_t)opts.max_slots) / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_resident_rows = active_kv_res;
        placement_.kv_resident_lazy = impl_->eff_kv_resident_lazy;
        placement_.kv_resident_chunk = impl_->eff_kv_resident_chunk;

        if (opts.max_slots > 1) {
            const size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            for (int gi = 0; gi < n_gpus; ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const size_t avail_b = (fb > reserve_b) ? (fb - reserve_b) : 0;
                const size_t need_b  = per_slot_gpu_b[(size_t)gi] * (size_t)opts.max_slots;
                if (need_b > avail_b) {
                    const double need_mib = (double)need_b / (1024.0 * 1024.0);
                    const double slot_mib = (double)per_slot_gpu_b[(size_t)gi] / (1024.0 * 1024.0);
                    const double avail_mib = (double)avail_b / (1024.0 * 1024.0);
                    const double res_mib = (double)reserve_b / (1024.0 * 1024.0);
                    const int max_fit = (per_slot_gpu_b[(size_t)gi] > 0)
                        ? (int)(avail_b / per_slot_gpu_b[(size_t)gi]) : opts.max_slots;
                    char msg[512];
                    std::snprintf(msg, sizeof(msg),
                        "Not enough VRAM on GPU %d for %d parallel slots at --ctx %d (--kv %s%s): "
                        "need %.1f MiB (%.1f MiB/slot on GPU %d, %.1f MiB/slot total), "
                        "available %.1f MiB (after %.1f MiB reserve); max fitting slots: %d",
                        g.dev_id, opts.max_slots, opts.max_ctx, nc_kv_type_name(opts.kv_type),
                        opts.elastic ? ", --elastic" : "",
                        need_mib, slot_mib, g.dev_id, placement_.slot_kv_state_mib,
                        avail_mib, res_mib, max_fit);
                    err = msg;
                    return false;
                }
            }
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);

            for (int s = 0; s < opts.max_slots; ++s) {
                auto& sl = impl_->slots[(size_t)s];
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                    const auto& spec = impl_->blocks[(size_t)b].spec;
                    if (spec.mixer == MixerKind::GDP) {
                        auto& gs = sl.gdp_states[(size_t)spec.gdp_idx];
                        if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                        if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                        if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                        if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                        if (alloc_gdp_hist) {
                            if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                            if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                            if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                            if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                        }
                    } else {
                        auto& dc = sl.dsa_caches[(size_t)spec.dsa_idx];
                        const NcKvType lkv = Impl::resolve_layer_kv_type(spec.dsa_idx, opts);
                        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(spec.dsa_idx, opts);
                        if (!impl_->alloc_dsa_cache(g, gi, sl, dc, cfg_, opts, active_kv_res, lkv, lidx, err)) return false;
                    }
                }
                if (gi == n_gpus - 1) {
                    if (!(sl.d_saved_last_h = g.dev_alloc<__nv_bfloat16>(H, err))) return false;
                    if (impl_->mtp.loaded) {
                        const NcKvType lkv = Impl::resolve_layer_kv_type(cfg_.num_dsa_layers, opts);
                        const NcIdxKvType lidx = Impl::resolve_layer_idx_kv_type(cfg_.num_dsa_layers, opts);
                        if (!impl_->alloc_dsa_cache(g, gi, sl, sl.mtp_cache, cfg_, opts, active_kv_res, lkv, lidx, err)) return false;
                    }
                }
            }

            size_t fb1 = 0;
            cudaMemGetInfo(&fb1, &tb);
            const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
            placement_.kv_state_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
        }

        uint64_t total_kv_reserved_b = 0;
        uint64_t total_kv_pinned_b = 0;
        for (const auto& sl : impl_->slots) {
            total_kv_reserved_b += impl_->slot_kv_reserved_bytes(sl);
            total_kv_pinned_b += impl_->slot_kv_pinned_bytes(sl);
        }
        placement_.kv_host_ram_gib = (double)total_kv_reserved_b / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_host_pinned_gib = (double)total_kv_pinned_b / (1024.0 * 1024.0 * 1024.0);
        if (active_kv_res > 0 && !opts.quiet) {
            if (impl_->eff_kv_resident_lazy) {
                std::fprintf(stderr, "[nc] --kv-resident %d: VRAM pool %d rows/layer (%.1f MiB/slot total VRAM state), "
                                     "reserving %.2f GiB host VA / pinning %.2f GiB at load (lazy chunk=%d rows, %d DSA layers x %d slots x %d ctx, --kv %s)\n",
                             active_kv_res, active_kv_res, placement_.slot_kv_state_mib,
                             placement_.kv_host_ram_gib, placement_.kv_host_pinned_gib, impl_->eff_kv_resident_chunk,
                             total_dsa_layers_per_slot, opts.max_slots, opts.max_ctx, nc_kv_type_name(opts.kv_type));
            } else {
                std::fprintf(stderr, "[nc] --kv-resident %d: VRAM pool %d rows/layer (%.1f MiB/slot total VRAM state), "
                                     "pinning %.2f GiB host RAM (%d DSA layers x %d slots x %d ctx, --kv %s)\n",
                             active_kv_res, active_kv_res, placement_.slot_kv_state_mib,
                             placement_.kv_host_pinned_gib, total_dsa_layers_per_slot, opts.max_slots,
                             opts.max_ctx, nc_kv_type_name(opts.kv_type));
            }
        }
    }

    // Expert work space in bf16: the trellis types use d_moe_inter_q8 instead.
    bool need_moe_inter = impl_->mtp.loaded && !impl_->mtp.moe.is_tq2_t;
    for (const auto& bw : impl_->blocks) need_moe_inter |= bw.spec.ffn == FfnKind::MOE && !bw.moe.is_tq2_t;

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (need_moe_inter && !(g.d_moe_inter = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, (size_t)2 * (size_t)Tmax * g.max_float_io);  // BF16 matrix products write straight to the output
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        const char* cold_dec_env = std::getenv("STRATA_NC_COLD_GPU");
        const int cold_dec_mode = cold_dec_env ? std::atoi(cold_dec_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        bool enable_cold_dec = false;
        int cold_min_t = 9;
        if (impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            const bool prefill_eligible = (Tmax >= 32 && nc_tc_ok(g.sm_version));
            if (prefill_eligible && pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 9;
            }
#if defined(STRATA_USE_HIP)
            const bool dec_auto_eligible = false;
#else
            const bool dec_auto_eligible = (g.sm_version >= 75);
#endif
            if (cold_dec_mode > 0) {
                enable_cold_dec = true;
            } else if (cold_dec_mode == 0) {
                enable_cold_dec = false;
            }
            const bool want_prefill_probe = (prefill_eligible && pcie_cold_mode < 0 && opts.peer_device < 0);
            const bool want_dec_probe = (cold_dec_mode < 0 && dec_auto_eligible);
            if (want_prefill_probe || want_dec_probe) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe:
                // - Prefill rule: >=36 GB/s or >=20 GB/s with Tmax>=1024 (min_t=9), or >=22 GB/s with Tmax>=512 and <=12 CPU threads (min_t=512).
                // - Decode rule (T<=8): >=10 GB/s on CUDA sm_75+ beats CPU miss latency (~0.11 ms copy+GPU vs ~0.71 ms CPU).
                // The speed that chose the chunk also decides here, so a link near the limit cannot give one without the other.
                const double gbps = (auto_chunk_gbps > 0.0) ? auto_chunk_gbps : nc_probe_h2d_gbps(g.copy_stream);
                if (gbps > 0.0) {
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (want_prefill_probe) {
                        if (gbps >= 36.0) {
                            enable_cold_stage = true;
                            cold_min_t = 9;
                        } else if (gbps >= 20.0 && Tmax >= 1024) {
                            enable_cold_stage = true;
                            cold_min_t = 9;
                        } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                            enable_cold_stage = true;
                            cold_min_t = 512;
                        }
                    }
                    if (want_dec_probe && gbps >= 10.0) {
                        enable_cold_dec = true;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s, decode(T<=8) %s\n",
                                 g.dev_id, gbps, eff_cpu_thr,
                                 enable_cold_stage ? "ON" : "OFF (CPU AVX2)",
                                 enable_cold_dec ? "ON" : "OFF (CPU)");
                }
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((14ULL << 20) / impl_->max_eb_total), 4, GpuCtx::COLD_ROUND_SLOTS_MAX);
            const size_t round_bytes = (size_t)cslots * impl_->max_eb_total;
            const int rbufs = std::clamp((int)(GpuCtx::COLD_RING_BYTES / std::max<size_t>(round_bytes, 1u)),
                                         GpuCtx::COLD_STAGE_BUFS, GpuCtx::COLD_RING_MAX_BUFS);
            const int hbufs = (rbufs >= 3)
                ? std::clamp((int)(GpuCtx::COLD_RING_BYTES / std::max<size_t>(round_bytes, 1u)),
                             3, GpuCtx::COLD_HOST_BUFS)
                : GpuCtx::COLD_STAGE_BUFS;
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int hi = 0; hi < hbufs && ok_cold; ++hi) {
                if (cudaMallocHost(&g.h_cold_ring[hi], round_bytes) != cudaSuccess) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_host_h2d[hi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_host_h2d[hi], g.copy_stream));
            }
            for (int ri = 0; ri < rbufs && ok_cold; ++ri) {
                if (!(g.d_cold_ring[ri] = g.dev_alloc<uint8_t>(round_bytes, err))) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_copy[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_compute[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_ring_compute[ri], g.stream));
            }
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_launch_h2d[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_launch_h2d[bi], g.stream));
            }
            if (!ok_cold) {
                err.clear();
                (void)cudaGetLastError();
                g.release_cold_stage();
            } else {
                for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS; ++bi) {
                    g.h_cold_stage[bi]    = g.h_cold_ring[bi];
                    g.d_cold_stage[bi]    = g.d_cold_ring[bi];
                    g.ev_cold_copy[bi]    = g.ev_cold_ring_copy[bi];
                    g.ev_cold_compute[bi] = g.ev_cold_ring_compute[bi];
                }
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
                g.cold_dec_on = enable_cold_dec;
                g.cold_ring_bufs = rbufs;
                g.cold_host_bufs = hbufs;
            }
        }
        if (enable_cold_dec && !g.cold_dec_on) {  // also when the larger prefill staging did not fit
            const int cslots = std::clamp(cfg_.num_experts_per_tok, 4, 16);
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_ring[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    !(g.d_cold_ring[bi] = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err))) {
                    ok_cold = false;
                    err.clear();
                    (void)cudaGetLastError();
                    g.release_cold_stage();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_host_h2d[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_host_h2d[bi], g.copy_stream));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_ring_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_ring_compute[bi], g.stream));
            }
            if (ok_cold) {
                for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS; ++bi) {
                    g.h_cold_stage[bi]    = g.h_cold_ring[bi];
                    g.d_cold_stage[bi]    = g.d_cold_ring[bi];
                    g.ev_cold_copy[bi]    = g.ev_cold_ring_copy[bi];
                    g.ev_cold_compute[bi] = g.ev_cold_ring_compute[bi];
                }
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = INT_MAX;
                g.cold_dec_on = true;
                g.cold_ring_bufs = GpuCtx::COLD_STAGE_BUFS;
                g.cold_host_bufs = GpuCtx::COLD_STAGE_BUFS;
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (need_moe_inter && !(p.d_moe_inter = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf || impl_->has_mtp_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
            if (impl_->hadamard.active && impl_->hadamard.explicit_signs) {
                for (const auto& kv : impl_->hadamard.signs_by_width) {
                    float* dp = p.dev_alloc<float>(kv.second.size(), err);
                    if (!dp) return false;
                    NC_CUDA_CHECK(cudaMemcpy(dp, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice));
                    p.d_had_signs[kv.first] = dp;
                }
                for (int b = 0; b < n_blocks; ++b) {
                    if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                        auto& mo = impl_->blocks[(size_t)b].moe;
                        if (mo.had_w1) mo.peer_had_w1_signs = p.had_signs_for(L);
                        if (mo.had_w2) mo.peer_had_w2_signs = p.had_signs_for(I);
                    }
                }
                if (impl_->mtp.loaded) {
                    auto& mo = impl_->mtp.moe;
                    if (mo.had_w1) mo.peer_had_w1_signs = p.had_signs_for(L);
                    if (mo.had_w2) mo.peer_had_w2_signs = p.had_signs_for(I);
                }
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    impl_->eprof_saved_at = std::chrono::steady_clock::now();
    impl_->eprof_saved_hits = 0;
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        std::vector<int> layer_slots(gpu_moes.size(), slots_per_layer);
        if (placement_.eprof_loaded && !opts.elastic && !impl_->peer.active() &&
            !gpu_moes.empty() && slots_per_layer > 0 && slots_per_layer < cfg_.num_experts) {
            std::vector<size_t> non_mtp_pos;
            std::vector<size_t> non_mtp_eb;
            std::vector<const uint64_t*> non_mtp_counts;
            size_t sum_eb_non_mtp = 0;
            for (size_t idx = 0; idx < gpu_moes.size(); ++idx) {
                const int mi = gpu_moes[idx].second;
                if (mi >= 0 && mi < cfg_.num_moe_layers) {
                    non_mtp_pos.push_back(idx);
                    const size_t eb = gpu_moes[idx].first->eb.total();
                    non_mtp_eb.push_back(eb);
                    sum_eb_non_mtp += eb;
                    non_mtp_counts.push_back(impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts);
                }
            }
            if (non_mtp_pos.size() >= 2) {
                const size_t budget_non_mtp = (size_t)slots_per_layer * sum_eb_non_mtp;
                const std::vector<int> planned = nc_plan_moe_layer_slots(
                    cfg_.num_experts, non_mtp_eb, non_mtp_counts, budget_non_mtp, 128);
                if (planned.size() == non_mtp_pos.size()) {
                    for (size_t k = 0; k < non_mtp_pos.size(); ++k) {
                        layer_slots[non_mtp_pos[k]] = planned[k];
                    }
                }
            }
        }
        int gpu_min_slots = INT_MAX, gpu_max_slots = 0, gpu_sum_slots = 0;
        for (size_t idx = 0; idx < gpu_moes.size(); ++idx) {
            MoeLayerWeights* mp = gpu_moes[idx].first;
            const int mi = gpu_moes[idx].second;
            const int lslots = layer_slots[idx];
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, lslots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, lslots, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            if (mi >= 0 && mi < cfg_.num_moe_layers) {
                placement_.vram_slots_per_layer[(size_t)mi] = mp->vram_slots;
            }
            gpu_min_slots = std::min(gpu_min_slots, mp->vram_slots);
            gpu_max_slots = std::max(gpu_max_slots, mp->vram_slots);
            gpu_sum_slots += mp->vram_slots;
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        if (!gpu_moes.empty()) {
            placement_.vram_slots_per_moe[(size_t)gi] = gpu_sum_slots / (int)gpu_moes.size();
            placement_.vram_slots_min_per_moe[(size_t)gi] = gpu_min_slots;
            placement_.vram_slots_max_per_moe[(size_t)gi] = gpu_max_slots;
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Reserve one shared prefill K/V scratch per GPU from VRAM left after mandatory buffers and MoE experts.
    // Scales down to fit available headroom (down to floor min(max_ctx, max(Tmax, dsa_topk))); falls back to host_direct above that.
    if (impl_->eff_kv_resident > 0) {
        const size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        const int min_rows = std::min(opts.max_ctx, std::max(Tmax, cfg_.dsa_topk));
        size_t total_prefill_scratch_b = 0;
        int min_alloc_rows = 0;
        bool saw_dsa_gpu = false;
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            size_t max_k_b = 0, max_v_b = 0, max_m_b = 0;
            auto note_dsa = [&](int dsa_layer_idx) {
                const NcKvType lkv = Impl::resolve_layer_kv_type(dsa_layer_idx, opts);
                max_k_b = std::max(max_k_b, nc_kv_k_row_bytes(cfg_.head_dim, lkv));
                max_v_b = std::max(max_v_b, nc_kv_v_row_bytes(cfg_.head_dim, lkv));
                if (nc_kv_is_kvarn(lkv)) {
                    const size_t slices = (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM);
                    max_m_b = std::max(max_m_b, slices * 4u * sizeof(uint16_t));
                }
            };
            for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                const auto& spec = impl_->blocks[(size_t)b].spec;
                if (spec.mixer == MixerKind::DSA_MQA) note_dsa(spec.dsa_idx);
            }
            if (gi == n_gpus - 1 && impl_->mtp.loaded) note_dsa(cfg_.num_dsa_layers);
            const size_t row_b = max_k_b + max_v_b + max_m_b;
            if (max_k_b == 0 || max_v_b == 0 || row_b == 0) continue;

            const size_t desc_bytes = (max_m_b > 0) ? sizeof(strata::kernels::KvarnAttnPool) : 0u;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);
            const size_t avail_b = (fb0 > reserve_b + desc_bytes) ? (fb0 - reserve_b - desc_bytes) : 0u;
            const int fit_rows = (int)std::min<size_t>((size_t)opts.max_ctx, avail_b / row_b);
            const int shared_rows = g.kv_scratch_max_rows;
            int alloc_rows = shared_rows;
            if (fit_rows >= min_rows && fit_rows > alloc_rows) {
                const size_t k_bytes = (size_t)fit_rows * max_k_b;
                const size_t v_bytes = (size_t)fit_rows * max_v_b;
                const size_t m_bytes = (size_t)fit_rows * max_m_b;
                const size_t scratch_b = k_bytes + v_bytes + m_bytes + desc_bytes;
                void *pk = nullptr, *pv = nullptr, *pm = nullptr, *pd = nullptr;
                if (cudaMalloc(&pk, k_bytes) == cudaSuccess &&
                    cudaMalloc(&pv, v_bytes) == cudaSuccess &&
                    (m_bytes == 0 || cudaMalloc(&pm, m_bytes) == cudaSuccess) &&
                    (desc_bytes == 0 || cudaMalloc(&pd, desc_bytes) == cudaSuccess)) {
                    g.allocs.push_back(pk);
                    g.allocs.push_back(pv);
                    if (pm) g.allocs.push_back(pm);
                    if (pd) g.allocs.push_back(pd);
                    g.d_kv_scratch_k            = static_cast<uint8_t*>(pk);
                    g.d_kv_scratch_v            = static_cast<uint8_t*>(pv);
                    g.d_kv_scratch_tok_meta     = static_cast<uint16_t*>(pm);
                    g.d_kv_scratch_kvarn_desc   = static_cast<strata::kernels::KvarnAttnPool*>(pd);
                    g.kv_scratch_max_rows       = fit_rows;
                    g.kv_scratch_k_row_bytes    = max_k_b;
                    g.kv_scratch_v_row_bytes    = max_v_b;
                    g.kv_scratch_meta_row_bytes = max_m_b;
                    size_t fb1 = 0;
                    cudaMemGetInfo(&fb1, &tb);
                    const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : scratch_b;
                    placement_.kv_state_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
                    total_prefill_scratch_b += scratch_b;
                    alloc_rows = fit_rows;
                } else {
                    if (pd) cudaFree(pd);
                    if (pm) cudaFree(pm);
                    if (pv) cudaFree(pv);
                    if (pk) cudaFree(pk);
                    (void)cudaGetLastError();
                }
            }
            if (alloc_rows == shared_rows && alloc_rows > 0) total_prefill_scratch_b += (size_t)alloc_rows * row_b + desc_bytes;  // in the mixers' work space
            min_alloc_rows = saw_dsa_gpu ? std::min(min_alloc_rows, alloc_rows) : alloc_rows;
            saw_dsa_gpu = true;
            if (!opts.quiet) {
                if (alloc_rows < opts.max_ctx) {
                    std::fprintf(stderr, "[nc] GPU %d: partial prefill K/V scratch %d/%d rows (%.1f MiB); chunks above %d rows fall back to host_direct\n",
                                 g.dev_id, alloc_rows, opts.max_ctx,
                                 (double)((size_t)alloc_rows * row_b + desc_bytes) / (1024.0 * 1024.0), alloc_rows);
                }
            }
        }
        placement_.kv_prefill_scratch_mib = (double)total_prefill_scratch_b / (1024.0 * 1024.0);
        placement_.kv_prefill_scratch_rows = min_alloc_rows;
    }

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    impl_->copy_crew = std::make_unique<NcCopyCrew>(std::min(4, impl_->cpu_pool->num_threads() - 1));
    for (auto& g : impl_->gpus) {
        if (g.cold_ring_bufs >= 3) g.start_cold_streamer(impl_->copy_crew.get(), &impl_->copy_crew_mu);
    }
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        for (int s = 0; s < opts.max_slots; ++s) {
            auto& sl = impl_->slots[(size_t)s];
            sl.suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
                min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
            sl.suffix_drafter->configure_from_env();
            sl.suffix_synced_len = 0;
        }
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
#if !defined(STRATA_USE_HIP)
    for (int gi = 0; gi < n_gpus; ++gi) {
        bool has_tq_moe = (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi && impl_->mtp.moe.is_tq2_t);
        if (!has_tq_moe) {
            for (const auto& bw : impl_->blocks) {
                if (bw.gpu_slot == gi && bw.spec.ffn == FfnKind::MOE && bw.moe.is_tq2_t) {
                    has_tq_moe = true;
                    break;
                }
            }
        }
        if (has_tq_moe) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
            nc_tq_warm_tex(impl_->gpus[(size_t)gi].stream);
        }
    }
#endif
    for (int s = 0; s < opts.max_slots; ++s) reset_slot(s);
    impl_->drafter_configured = impl_->mtp.loaded || (opts_.lookup_min_match > 0);

    if (opts_.pipeline) {
        const char* fb_reason = nullptr;
        if (n_gpus != 2) fb_reason = "requires 2 GPU stages";
        else if (opts_.elastic) fb_reason = "--elastic is on";
        else if (impl_->mtp.loaded) fb_reason = "MTP drafting is on";
        else if (opts_.lookup_min_match > 0) fb_reason = "n-gram lookup drafting is on";
        else if (impl_->peer.active()) fb_reason = "--peer-device is on";
        else if (placement_.total_vram_experts < placement_.total_moe_experts || placement_.total_peer_experts > 0)
            fb_reason = "not all MoE experts are in VRAM";
        else if (!opts_.dump_taps_dir.empty()) fb_reason = "--dump-taps is on";
        else if (impl_->seg_graphs_on) fb_reason = "--cuda-graph is on";

        if (fb_reason) {
            impl_->pipe.eligible = false;
            impl_->pipe.fallback_logged = true;
            if (!opts_.quiet) {
                std::fprintf(stderr, "[nc] --pipeline 1: falling back to sequential path (%s)\n", fb_reason);
                std::fflush(stderr);
            }
        } else {
            auto& g0 = impl_->gpus[0];
            auto& g1 = impl_->gpus[1];
            auto& ps = impl_->pipe;
            ps.max_rows = std::max(1, std::min(opts_.max_chunk, (opts_.max_slots + 1) / 2));
            const char* piece_env = std::getenv("STRATA_NC_PIPE_PIECE");
            const int piece_want = piece_env ? std::atoi(piece_env) : 0;
            ps.pf_piece_rows = std::max(1, std::min(piece_want > 0 ? piece_want : 2048, opts_.max_chunk));
            const int stream_rows = std::max(ps.max_rows, ps.pf_piece_rows);
            const size_t stream_elems = (size_t)stream_rows * (size_t)R * (size_t)H;
            const size_t logits_elems = (size_t)ps.max_rows * (size_t)cfg_.vocab_size;

            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            for (int b = 0; b < 2; ++b) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_s0_done[b], cudaEventDisableTiming));
            }
            NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s0_t0));
            NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s0_t1));

            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            size_t extra_stream_bytes = 0;
            // g1.d_streams is already [opts_.max_chunk * R * H] and unused while pipeline runs.
            ps.d_streams[0] = g1.d_streams;
            if (2 * stream_rows <= opts_.max_chunk) {
                ps.d_streams[1] = g1.d_streams + stream_elems;
            } else {
                if (!(ps.d_streams[1] = g1.dev_alloc<float>(stream_elems, err))) return false;
                extra_stream_bytes = stream_elems * sizeof(float);
            }
            const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
            for (int b = 0; b < 2; ++b) {
                if (!(ps.d_argmax_id[b]  = g1.dev_alloc<int32_t>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_argmax_val[b] = g1.dev_alloc<float>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_cand_max[b]   = g1.dev_alloc<float>((size_t)ps.max_rows * Impl::PipeState::kPipeArgmaxPad, err))) return false;
                if (!(ps.d_cand_cnt[b]   = g1.dev_alloc<int32_t>((size_t)ps.max_rows, err))) return false;
                if (!(ps.d_cand_val[b]   = g1.dev_alloc<float>((size_t)ps.max_rows * Impl::PipeState::kPipeMaxCand, err))) return false;
                if (!(ps.d_cand_id[b]    = g1.dev_alloc<int32_t>((size_t)ps.max_rows * cand_id_stride, err))) return false;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_s1_logits[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ps.ev_d2h_done[b], cudaEventDisableTiming));
            }
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&ps.fallback_copy_stream, cudaStreamNonBlocking));
            ps.d_logits[0] = g1.d_logits;
            if (!(ps.d_logits[1] = g1.dev_alloc<float>(logits_elems, err))) return false;
            NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s1_t0));
            NC_CUDA_CHECK(cudaEventCreate(&ps.ev_s1_t1));

            for (int b = 0; b < 2; ++b) {
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_logits[b], logits_elems * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_argmax_id[b], (size_t)ps.max_rows * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_cnt[b], (size_t)ps.max_rows * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_val[b], (size_t)ps.max_rows * Impl::PipeState::kPipeMaxCand * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&ps.h_cand_id[b], (size_t)ps.max_rows * cand_id_stride * sizeof(int32_t)));
            }
            if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
                ps.h_bridge[0] = impl_->h_streams_bridge;
                ps.h_bridge_owned[0] = false;
                if (2 * stream_rows <= opts_.max_chunk) {
                    ps.h_bridge[1] = impl_->h_streams_bridge + stream_elems;
                    ps.h_bridge_owned[1] = false;
                } else {
                    NC_CUDA_CHECK(cudaMallocHost(&ps.h_bridge[1], stream_elems * sizeof(float)));
                    ps.h_bridge_owned[1] = true;
                }
            }

            ps.extra_vram_g1_bytes =
                extra_stream_bytes +
                logits_elems * sizeof(float) +
                2u * (size_t)ps.max_rows * (sizeof(int32_t) + sizeof(float)) +
                2u * (size_t)ps.max_rows * (
                    (size_t)Impl::PipeState::kPipeArgmaxPad * sizeof(float) +
                    sizeof(int32_t) +
                    (size_t)Impl::PipeState::kPipeMaxCand * sizeof(float) +
                    cand_id_stride * sizeof(int32_t));
            ps.slot_half_stepped.assign((size_t)opts_.max_slots, 0);
            ps.w0.start();
            ps.w1.start();
            ps.eligible = true;

            if (!opts_.quiet) {
                std::fprintf(stderr,
                             "[nc] --pipeline 1: 2-stage pipeline enabled (stage0=GPU%d blocks %d..%d, stage1=GPU%d blocks %d..%d+head, max_group=%d, pf_piece=%d, extra_vram=0.00 MiB GPU0 / %.2f MiB GPU1)\n",
                             g0.dev_id, placement_.block_start[0], placement_.block_end[0] - 1,
                             g1.dev_id, placement_.block_start[1], placement_.block_end[1] - 1,
                             ps.max_rows, ps.pf_piece_rows, (double)ps.extra_vram_g1_bytes / (1024.0 * 1024.0));
                std::fflush(stderr);
            }
        }
    }

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        const char* kv_label = opts.kv_type_layers.empty() ? nc_kv_type_name(opts.kv_type) : "mixed";
        const char* idx_label = opts.idx_kv_type_layers.empty() ? nc_idx_kv_type_name(opts.idx_kv_type) : "mixed";
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d TQ_exp=%d SK=%d had=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | kv-idx=%s (%.1f MiB/slot, %.2f GiB) | chunk=%d | slots=%d (%.1f MiB/slot)\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->tq_expert_count, impl_->sk_expert_count,
                     (int)impl_->hadamard.active,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, kv_label, idx_label,
                     placement_.slot_idx_cache_mib, placement_.total_idx_cache_gib, opts_.max_chunk,
                     opts_.max_slots, placement_.slot_kv_state_mib);
        if (impl_->mtp.loaded) {
            const std::string vocab_lbl = impl_->gpus.back().h_draft_vocab.empty()
                ? "full"
                : std::to_string(impl_->gpus.back().h_draft_vocab.size());
            if (opts_.mtp_draft_sampling_enabled()) {
                const NcSamplingParams dsp = opts_.mtp_draft_sampling_params();
                std::fprintf(stderr, "[nc]   MTP draft: depth=%d adaptive=%d p_min=%.3f n_min=%d sample=on (temp=%.3f top_k=%d top_p=%.3f min_p=%.4f) vocab=%s\n",
                             opts_.mtp_depth, (int)opts_.mtp_adaptive, opts_.mtp_draft_p_min, opts_.mtp_draft_n_min,
                             dsp.temp, dsp.top_k, dsp.top_p, dsp.min_p, vocab_lbl.c_str());
            } else {
                std::fprintf(stderr, "[nc]   MTP draft: depth=%d adaptive=%d p_min=%.3f n_min=%d sample=off (argmax) vocab=%s\n",
                             opts_.mtp_depth, (int)opts_.mtp_adaptive, opts_.mtp_draft_p_min, opts_.mtp_draft_n_min,
                             vocab_lbl.c_str());
            }
        }
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            if (placement_.vram_slots_min_per_moe[(size_t)gi] != placement_.vram_slots_max_per_moe[(size_t)gi]) {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d..%d, avg %d/%d slots/MoE = %.1f%%)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_min_per_moe[(size_t)gi], placement_.vram_slots_max_per_moe[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
            } else {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
            }
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        const double exp_pct = (total_moe_exp > 0) ? (100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp) : 0.0;
        if (placement_.kv_resident_rows > 0) {
            if (placement_.kv_resident_lazy) {
                std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM: experts=%.2f GiB, kv-resident=%.2f GiB reserved / %.2f GiB pinned (%d rows/layer, lazy chunk=%d, prefill-scratch=%.1f MiB [%d/%d rows])\n",
                             total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                             total_peer_exp, placement_.expert_ram_gib, placement_.kv_host_ram_gib,
                             placement_.kv_host_pinned_gib, placement_.kv_resident_rows,
                             placement_.kv_resident_chunk, placement_.kv_prefill_scratch_mib,
                             placement_.kv_prefill_scratch_rows, opts.max_ctx);
            } else {
                std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM: experts=%.2f GiB, kv-resident=%.2f GiB pinned (%d rows/layer, prefill-scratch=%.1f MiB [%d/%d rows])\n",
                             total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                             total_peer_exp, placement_.expert_ram_gib, placement_.kv_host_pinned_gib,
                             placement_.kv_resident_rows, placement_.kv_prefill_scratch_mib,
                             placement_.kv_prefill_scratch_rows, opts.max_ctx);
            }
        } else {
            std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                         total_vram_exp + total_peer_exp, total_moe_exp, exp_pct,
                         total_peer_exp, placement_.expert_ram_gib);
        }
    }
    return true;
}

int NcEngine::slot_pos(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slots[(size_t)slot].cur_pos;
}

const std::vector<int>& NcEngine::slot_tokens(int slot) const {
    static const std::vector<int> kEmpty;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return kEmpty;
    return impl_->slots[(size_t)slot].active_tokens;
}

std::vector<std::vector<int>> NcEngine::slot_checkpoint_tokens(int slot) const {
    std::vector<std::vector<int>> out;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return out;
    const auto& sl = impl_->slots[(size_t)slot];
    out.reserve(sl.checkpoints.size());
    for (const auto& cp : sl.checkpoints) {
        if (sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) {
            out.push_back(cp.tokens);
        }
    }
    return out;
}

void NcEngine::reset_state() {
    reset_slot(0);
}

void NcEngine::reset_slot(int slot) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size()) {
        impl_->pipe.slot_half_stepped[(size_t)slot] = 0;
    }
    auto& sl = impl_->slots[(size_t)slot];
    sl.cur_pos = 0;
    sl.active_tokens.clear();
    if (slot == 0) {
        cur_pos_ = 0;
        active_tokens_.clear();
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (dc.streamed) {
                nc_kv_stream_reset(dc.stream_map, g.stream);
                dc.prefill_scratch_rows = 0;
                dc.prefill_scratch_calls = 0;
            }
            if (nc_kv_is_kvarn(dc.kv_type)) {
                nc_kvarn_rewind(dc.kvarn, 0, g.stream);
            }
            if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                nc_idx_kvarn5_rewind(dc.idx_kvarn5, 0, g.stream);
            }
        }
    }
    if (impl_->mtp.loaded) {
        sl.mtp_pos = 0;
        if (sl.mtp_cache.streamed || nc_kv_is_kvarn(sl.mtp_cache.kv_type) ||
            sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
            auto& gl = impl_->gpus.back();
            cudaSetDevice(gl.dev_id);
            if (sl.mtp_cache.streamed) {
                nc_kv_stream_reset(sl.mtp_cache.stream_map, gl.stream);
                sl.mtp_cache.prefill_scratch_rows = 0;
                sl.mtp_cache.prefill_scratch_calls = 0;
            }
            if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
                nc_kvarn_rewind(sl.mtp_cache.kvarn, 0, gl.stream);
            }
            if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, 0, gl.stream);
            }
        }
    }
    impl_->drop_unsealed_checkpoints(sl);
    impl_->shrink_kv_to_init_slot(sl, cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.expert_stream) {
            cudaStreamSynchronize(g.expert_stream);
            g.expert_stream_pending = false;
        }
    }
    impl_->shrink_kv_host_pinned_slot(sl, 0, /*force_exact=*/true);
}

NcKvResidentStats NcEngine::kv_resident_stats(int slot) const {
    NcKvResidentStats out{};
    out.slot = slot;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return out;
    out.resident_rows = impl_->eff_kv_resident;
    out.active = (impl_->eff_kv_resident > 0);
    if (!out.active) return out;
    out.lazy = impl_->eff_kv_resident_lazy;
    out.chunk_rows = impl_->eff_kv_resident_chunk;

    const auto& sl = impl_->slots[(size_t)slot];
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!dc.streamed) continue;
        const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        const NcKvStreamCounters c = nc_kv_stream_read_counters(dc.stream_map);
        NcKvResidentLayerStats ls{};
        ls.dsa_idx        = bw.spec.dsa_idx;
        ls.is_mtp         = false;
        ls.rows_selected  = c.rows_selected;
        ls.hits           = c.hits;
        ls.misses         = c.misses;
        ls.bytes_copied   = c.misses * dc.row_bytes_total;
        ls.calls                 = c.calls;
        ls.overflow_count        = c.overflow_count;
        ls.prefill_scratch_rows  = dc.prefill_scratch_rows;
        ls.prefill_scratch_bytes = dc.prefill_scratch_rows * dc.row_bytes_total;
        ls.prefill_scratch_calls = dc.prefill_scratch_calls;
        out.layers.push_back(ls);
        out.rows_selected         += ls.rows_selected;
        out.hits                  += ls.hits;
        out.misses                += ls.misses;
        out.bytes_copied          += ls.bytes_copied;
        out.calls                 += ls.calls;
        out.overflow_count        += ls.overflow_count;
        out.prefill_scratch_rows  += ls.prefill_scratch_rows;
        out.prefill_scratch_bytes += ls.prefill_scratch_bytes;
        out.prefill_scratch_calls += ls.prefill_scratch_calls;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.streamed) {
        const auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        cudaStreamSynchronize(gl.stream);
        const NcKvStreamCounters c = nc_kv_stream_read_counters(sl.mtp_cache.stream_map);
        NcKvResidentLayerStats ls{};
        ls.dsa_idx               = -1;
        ls.is_mtp                = true;
        ls.rows_selected         = c.rows_selected;
        ls.hits                  = c.hits;
        ls.misses                = c.misses;
        ls.bytes_copied          = c.misses * sl.mtp_cache.row_bytes_total;
        ls.calls                 = c.calls;
        ls.overflow_count        = c.overflow_count;
        ls.prefill_scratch_rows  = sl.mtp_cache.prefill_scratch_rows;
        ls.prefill_scratch_bytes = sl.mtp_cache.prefill_scratch_rows * sl.mtp_cache.row_bytes_total;
        ls.prefill_scratch_calls = sl.mtp_cache.prefill_scratch_calls;
        out.layers.push_back(ls);
        out.rows_selected         += ls.rows_selected;
        out.hits                  += ls.hits;
        out.misses                += ls.misses;
        out.bytes_copied          += ls.bytes_copied;
        out.calls                 += ls.calls;
        out.overflow_count        += ls.overflow_count;
        out.prefill_scratch_rows  += ls.prefill_scratch_rows;
        out.prefill_scratch_bytes += ls.prefill_scratch_bytes;
        out.prefill_scratch_calls += ls.prefill_scratch_calls;
    }
    out.pinned_bytes = impl_->slot_kv_pinned_bytes(sl);
    out.reserved_bytes = impl_->slot_kv_reserved_bytes(sl);
    for (const auto& s_other : impl_->slots) {
        out.total_pinned_bytes += impl_->slot_kv_pinned_bytes(s_other);
        out.total_reserved_bytes += impl_->slot_kv_reserved_bytes(s_other);
    }
    return out;
}

void NcEngine::reset_kv_resident_stats(int slot) {
    if (!impl_ || impl_->eff_kv_resident <= 0 || slot < 0 || slot >= (int)impl_->slots.size()) return;
    auto& sl = impl_->slots[(size_t)slot];
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!dc.streamed) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        nc_kv_stream_zero_counters(dc.stream_map, g.stream);
        dc.prefill_scratch_rows = 0;
        dc.prefill_scratch_calls = 0;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.streamed) {
        auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        nc_kv_stream_zero_counters(sl.mtp_cache.stream_map, gl.stream);
        sl.mtp_cache.prefill_scratch_rows = 0;
        sl.mtp_cache.prefill_scratch_calls = 0;
    }
}

bool NcEngine::debug_poison_kv_vram_pool(int slot, uint8_t byte_val, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "debug_poison_kv_vram_pool: invalid slot";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];

    auto poison_one = [&](GpuCtx& g, DsaCache& dc) -> bool {
        if (!dc.streamed) return true;
        const size_t k_row_b = nc_kv_k_row_bytes(cfg_.head_dim, dc.kv_type);
        const size_t v_row_b = nc_kv_v_row_bytes(cfg_.head_dim, dc.kv_type);
        const bool is_kvarn = nc_kv_is_kvarn(dc.kv_type);
        const size_t slices = is_kvarn ? (size_t)(cfg_.head_dim / strata::kernels::KVARN_RECORD_DIM) : 0u;
        const size_t tok_meta_row_b = is_kvarn ? (slices * 4u * sizeof(uint16_t)) : 0u;
        cudaSetDevice(g.dev_id);
        cudaError_t ce = cudaMemsetAsync(dc.k_cache, (int)byte_val, (size_t)dc.resident_rows * k_row_b, g.stream);
        if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        ce = cudaMemsetAsync(dc.v_cache, (int)byte_val, (size_t)dc.resident_rows * v_row_b, g.stream);
        if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        if (is_kvarn && dc.kvarn.tok_meta != nullptr) {
            ce = cudaMemsetAsync(dc.kvarn.tok_meta, (int)byte_val, (size_t)dc.resident_rows * tok_meta_row_b, g.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
        }
        nc_kv_stream_reset(dc.stream_map, g.stream);
        return true;
    };

    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
        if (!poison_one(impl_->gpus[(size_t)bw.gpu_slot], sl.dsa_caches[(size_t)bw.spec.dsa_idx])) return false;
    }
    if (impl_->mtp.loaded) {
        if (!poison_one(impl_->gpus.back(), sl.mtp_cache)) return false;
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
    return true;
}

bool NcEngine::debug_count_resident_rows(int slot, int pos_begin, int pos_end, int* out_count, std::string& err) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size() || !out_count) {
        err = "debug_count_resident_rows: invalid argument";
        return false;
    }
    const auto& sl = impl_->slots[(size_t)slot];
    const int lo = std::max(0, pos_begin);
    const int hi = std::min(opts_.max_ctx, pos_end);
    int total = 0;
    if (lo < hi) {
        std::vector<int32_t> pt((size_t)(hi - lo), -1);
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!dc.streamed || !dc.stream_map.page_table) continue;
            const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            cudaError_t ce = cudaStreamSynchronize(g.stream);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            ce = cudaMemcpy(pt.data(), dc.stream_map.page_table + lo,
                            (size_t)(hi - lo) * sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
            for (int32_t v : pt) {
                if (v >= 0) ++total;
            }
        }
    }
    *out_count = total;
    return true;
}

uint64_t NcEngine::debug_kv_pinned_bytes(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return 0;
    return impl_->slot_kv_pinned_bytes(impl_->slots[(size_t)slot]);
}

int NcEngine::debug_slot_mtp_pos(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return -1;
    return impl_->slots[(size_t)slot].mtp_pos;
}

void NcEngine::debug_set_expert_stream_delay_ms(int delay_ms) {
    if (!impl_) return;
    impl_->debug_expert_stream_delay_ms = delay_ms;
}

void NcEngine::debug_set_streams_in_delay_ms(int delay_ms) {
    if (impl_) impl_->debug_streams_in_delay_ms = delay_ms;
}

void NcEngine::debug_set_cold_stream_test_mode(int copy_delay_ms, int fault_mask) {
    if (!impl_) return;
    impl_->debug_cold_stream_delay_ms = std::max(0, copy_delay_ms);
    impl_->debug_cold_stream_fault_mask = fault_mask;
}

int NcEngine::debug_cold_ring_capacity_experts() const {
    if (!impl_ || impl_->gpus.empty()) return 0;
    const auto& g = impl_->gpus[0];
    return g.cold_ring_bufs * g.cold_stage_slots;
}

void NcEngine::debug_set_kv_register_fail_pos(int slot, int fail_pos, int fail_layer) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return;
    impl_->slots[(size_t)slot].kv_debug_fail_pos = fail_pos;
    impl_->slots[(size_t)slot].kv_debug_fail_layer = fail_layer;
}

// Test-only helper: quantizes BF16 output.weight to Q8_0 in place so synthetic mini-model tests
// exercise K-quant lm_head paths.
// Side effects:
//   1. Allocates and poisons (0x5A) g.d_act_q8 on all GPUs and sets impl_->is_gguf = true
//      (leaving cfg_.is_gguf unchanged). This also enables dec_q8 in forward_batch_impl for
//      T_total <= NC_KQUANT_GEMV_MAX_M, which writes layer normed activations into g.d_act_q8 and overwrites the
//      0x5A poison on small batches (matching real GGUF runs).
//   2. Rebuilds gl.draft_output_w via nc_gather_draft_head when gl.h_draft_vocab is non-empty.
//   3. Allocates the new Q8_0 head (and optional draft head) from gl.dev_alloc; the old BF16
//      output.weight buffer remains allocated in gl's pool until unload().
bool NcEngine::debug_quantize_output_head_q8_0(std::string& err) {
    if (!impl_ || impl_->gpus.empty()) {
        err = "debug_quantize_output_head_q8_0: engine not loaded";
        return false;
    }
    auto& gl = impl_->gpus.back();
    if (gl.output_w.qtype != NcQuantType::BF16 || gl.output_w.bf16 == nullptr || (gl.output_w.K % 32) != 0) {
        err = "debug_quantize_output_head_q8_0: requires BF16 output.weight with K % 32 == 0";
        return false;
    }
    const int max_act_k = std::max({2 * cfg_.dim, cfg_.hidden_dim, cfg_.expert_hidden_dim,
                                    cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
    const size_t act_bytes = (size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(max_act_k);
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (g.d_act_q8 == nullptr) {
            if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(act_bytes, err))) return false;
        }
        NC_CUDA_CHECK(cudaMemset(g.d_act_q8, 0x5A, act_bytes));
    }
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int N = gl.output_w.N;
    const int K = gl.output_w.K;
    std::vector<uint16_t> h_bf16((size_t)N * (size_t)K);
    NC_CUDA_CHECK(cudaMemcpy(h_bf16.data(), gl.output_w.bf16,
                             h_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    auto f32_to_f16_bits = [](float val) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &val, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000u;
            const int shift = 14 - exp;
            const uint32_t round_bit = 1u << (shift - 1);
            return (uint16_t)(sign | ((mant + round_bit) >> shift));
        }
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
    };
    const int nb = K / 32;
    std::vector<uint8_t> h_q8((size_t)N * (size_t)nb * 34u, 0);
    for (int r = 0; r < N; ++r) {
        const uint16_t* row = h_bf16.data() + (size_t)r * (size_t)K;
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const uint32_t u = (uint32_t)row[(size_t)b * 32u + (size_t)k] << 16;
                std::memcpy(&vals[k], &u, 4);
                amax = std::max(amax, std::fabs(vals[k]));
            }
            const float d = amax / 127.0f;
            const uint16_t d_f16 = f32_to_f16_bits(d);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* dst = h_q8.data() + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
            dst[0] = (uint8_t)(d_f16 & 0xFFu);
            dst[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
            for (int k = 0; k < 32; ++k) {
                int q = (int)std::lrintf(vals[k] * inv_d);
                q = std::clamp(q, -127, 127);
                dst[2 + k] = (uint8_t)(int8_t)q;
            }
        }
    }
    uint8_t* d_q8 = gl.dev_alloc<uint8_t>(h_q8.size(), err);
    if (!d_q8) return false;
    NC_CUDA_CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    gl.output_w.qtype = NcQuantType::Q8_0;
    gl.output_w.raw = d_q8;
    gl.output_w.bf16 = nullptr;
    if (!gl.h_draft_vocab.empty()) {
        gl.draft_output_w = NcLinearWeight{};
        auto alloc_fn = [&](size_t nb, std::string& aerr) -> uint8_t* {
            return gl.dev_alloc<uint8_t>(nb, aerr);
        };
        if (!nc_gather_draft_head(gl.output_w, gl.h_draft_vocab, gl.draft_output_w, alloc_fn, gl.stream, err)) {
            return false;
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    impl_->is_gguf = true;
    impl_->destroy_all_graphs();
    return true;
}

// Test-only helper: quantizes all BF16 block linear weights, MoE routed experts, and output.weight
// to Q8_0 in place so synthetic mini-model tests exercise every K-quant activation-image writer.
bool NcEngine::debug_quantize_all_q8_0(std::string& err) {
    if (!impl_ || impl_->gpus.empty()) {
        err = "debug_quantize_all_q8_0: engine not loaded";
        return false;
    }
    auto f32_to_f16_bits = [](float val) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &val, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000u;
            const int shift = 14 - exp;
            const uint32_t round_bit = 1u << (shift - 1);
            return (uint16_t)(sign | ((mant + round_bit) >> shift));
        }
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
    };
    auto quantize_linear = [&](GpuCtx& g, NcLinearWeight& w) -> bool {
        if (w.qtype != NcQuantType::BF16 || w.bf16 == nullptr) return true;
        if ((w.K % 32) != 0) {
            err = "debug_quantize_all_q8_0: weight K=" + std::to_string(w.K) + " not divisible by 32";
            return false;
        }
        std::vector<uint16_t> h_bf16((size_t)w.N * (size_t)w.K);
        NC_CUDA_CHECK(cudaMemcpy(h_bf16.data(), w.bf16,
                                 h_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const int nb = w.K / 32;
        std::vector<uint8_t> h_q8((size_t)w.N * (size_t)nb * 34u, 0);
        for (int r = 0; r < w.N; ++r) {
            const uint16_t* row = h_bf16.data() + (size_t)r * (size_t)w.K;
            for (int b = 0; b < nb; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const uint32_t u = (uint32_t)row[(size_t)b * 32u + (size_t)k] << 16;
                    std::memcpy(&vals[k], &u, 4);
                    amax = std::max(amax, std::fabs(vals[k]));
                }
                const float d = amax / 127.0f;
                const uint16_t d_f16 = f32_to_f16_bits(d);
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t* dst = h_q8.data() + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
                dst[0] = (uint8_t)(d_f16 & 0xFFu);
                dst[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
                for (int k = 0; k < 32; ++k) {
                    int q = (int)std::lrintf(vals[k] * inv_d);
                    q = std::clamp(q, -127, 127);
                    dst[2 + k] = (uint8_t)(int8_t)q;
                }
            }
        }
        uint8_t* d_q8 = g.dev_alloc<uint8_t>(h_q8.size(), err);
        if (!d_q8) return false;
        NC_CUDA_CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
        w.qtype = NcQuantType::Q8_0;
        w.raw = d_q8;
        w.bf16 = nullptr;
        return true;
    };

    const int Tmax = opts_.max_chunk;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;
    const int E = cfg_.num_experts;
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (cfg_.num_moe_layers > 0 && L > 0 && I > 0) {
            const size_t lat_b   = (size_t)Tmax * nc_act_img_col_bytes(L);
            const size_t glat_b  = (size_t)Tmax * (size_t)K * nc_act_img_col_bytes(L);
            const size_t inter_b = (size_t)Tmax * (size_t)K * nc_act_img_col_bytes(I);
            if (!g.d_moe_lat_q8   && !(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>(lat_b, err))) return false;
            if (!g.d_moe_glat_q8  && !(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>(glat_b, err))) return false;
            if (!g.d_moe_inter_q8 && !(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>(inter_b, err))) return false;
            NC_CUDA_CHECK(cudaMemset(g.d_moe_lat_q8, 0x5A, lat_b));
            NC_CUDA_CHECK(cudaMemset(g.d_moe_glat_q8, 0x5A, glat_b));
            NC_CUDA_CHECK(cudaMemset(g.d_moe_inter_q8, 0x5A, inter_b));
        }
    }

    uint64_t erng = 0xD1B54A32D192ED03ULL;
    auto fill_q8_mat = [&](uint8_t* dst, int rows, int cols) {
        const int nb = cols / 32;
        const uint16_t d_f16 = f32_to_f16_bits(0.002f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = dst + ((size_t)r * (size_t)nb + (size_t)b) * 34u;
                p[0] = (uint8_t)(d_f16 & 0xFFu);
                p[1] = (uint8_t)((d_f16 >> 8) & 0xFFu);
                for (int k = 0; k < 32; ++k) {
                    erng = erng * 6364136223846793005ULL + 1442695040888963407ULL;
                    int q = (int)((erng >> 56) % 127u) - 63;
                    p[2 + k] = (uint8_t)(int8_t)q;
                }
            }
        }
    };

    for (auto& bw : impl_->blocks) {
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            NcLinearWeight* ws[] = {&bw.gdp.w_fused_in, &bw.gdp.wq, &bw.gdp.wk, &bw.gdp.wv,
                                    &bw.gdp.wo_gate, &bw.gdp.w_decay, &bw.gdp.w_beta, &bw.gdp.wo};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
        } else {
            NcLinearWeight* ws[] = {&bw.dsa.w_fused_in, &bw.dsa.wq, &bw.dsa.wk, &bw.dsa.wv,
                                    &bw.dsa.wo, &bw.dsa.idx_wq_b, &bw.dsa.idx_wk, &bw.dsa.idx_w_proj};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
        }
        if (bw.spec.ffn == FfnKind::DENSE) {
            if (!quantize_linear(g, bw.dense.w1)) return false;
            if (!quantize_linear(g, bw.dense.w2)) return false;
        } else if (bw.spec.ffn == FfnKind::MOE) {
            auto& m = bw.moe;
            NcLinearWeight* ws[] = {&m.gate, &m.down_proj, &m.up_proj, &m.shared_w1, &m.shared_w2};
            for (NcLinearWeight* w : ws) {
                if (!quantize_linear(g, *w)) return false;
            }
            if ((L % 32) != 0 || (I % 32) != 0) {
                err = "debug_quantize_all_q8_0: MoE L/I must be divisible by 32";
                return false;
            }
            m.is_kquant = true;
            m.w1_qtype = NcQuantType::Q8_0;
            m.w2_qtype = NcQuantType::Q8_0;
            m.eb = ExpertBytes{};
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(NcQuantType::Q8_0, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(NcQuantType::Q8_0, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            const size_t pool_bytes = (size_t)E * m.eb.total();
            m.host_arena = std::make_unique<uint8_t[]>(pool_bytes);
            std::memset(m.host_arena.get(), 0, pool_bytes);
            m.host_arena_bytes = pool_bytes;
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                const size_t base = (size_t)e * m.eb.total();
                fill_q8_mat(m.host_arena.get() + base, I, L);
                fill_q8_mat(m.host_arena.get() + base + m.eb.w1_packed, L, I);
                m.slices[(size_t)e].fmt = ExpertFmt::KQUANT;
                m.slices[(size_t)e].w1_off = base;
                m.slices[(size_t)e].w2_off = base + m.eb.w1_packed;
                m.slices[(size_t)e].nbytes = m.eb.total();
            }
            m.d_expert_pool = g.dev_alloc<uint8_t>(pool_bytes, err);
            if (!m.d_expert_pool) return false;
            NC_CUDA_CHECK(cudaMemcpy(m.d_expert_pool, m.host_arena.get(), pool_bytes, cudaMemcpyHostToDevice));
            m.vram_slots = E;
            m.vram_resident_count = E;
            m.d_exp_w1_ptrs = nullptr;
            m.d_exp_w2_ptrs = nullptr;
            m.h_exp_w1_ptrs.clear();
            m.h_exp_w2_ptrs.clear();
            m.expert_to_slot.resize((size_t)E);
            m.slot_to_expert.resize((size_t)E);
            m.slot_last_use.assign((size_t)E, 1);
            for (int e = 0; e < E; ++e) {
                m.expert_to_slot[(size_t)e] = e;
                m.slot_to_expert[(size_t)e] = e;
            }
        }
    }
    return debug_quantize_output_head_q8_0(err);
}

bool NcEngine::debug_evict_moe_expert(int block_idx, int expert_id, std::string& err) {
    if (!impl_ || block_idx < 0 || block_idx >= (int)impl_->blocks.size()) {
        err = "debug_evict_moe_expert: invalid block_idx";
        return false;
    }
    auto& bw = impl_->blocks[(size_t)block_idx];
    if (bw.spec.ffn != FfnKind::MOE) {
        err = "debug_evict_moe_expert: block is not MoE";
        return false;
    }
    auto& m = bw.moe;
    const int E = (int)m.expert_to_slot.size();
    if (expert_id < 0 || expert_id >= E) {
        err = "debug_evict_moe_expert: invalid expert_id";
        return false;
    }
    auto& g = impl_->gpus[(size_t)bw.gpu_slot];
    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    if (g.expert_stream) {
        NC_CUDA_CHECK(cudaStreamSynchronize(g.expert_stream));
        g.expert_stream_pending = false;
    }
    Impl::drain_pending_route_ids(g, stats_);
    const int slot = m.expert_to_slot[(size_t)expert_id];
    if (slot < 0) return true;

    const size_t stride = (m.eb.total() + 63u) & ~size_t(63);
    auto& sl = m.slices[(size_t)expert_id];
    // No host copy of this layer was kept: the offsets of every slice are stale, not only this one's.
    if (!m.host_arena || m.pinned_mxfp4_no_host) for (auto& x : m.slices) x.nbytes = 0;
    if (sl.nbytes == 0) {
        const size_t old_bytes = m.host_arena ? m.host_arena_bytes : 0u;
        auto new_buf = std::make_unique<uint8_t[]>(old_bytes + stride);
        if (old_bytes > 0) std::memcpy(new_buf.get(), m.host_arena.get(), old_bytes);
        NC_CUDA_CHECK(cudaMemcpy(new_buf.get() + old_bytes, m.gpu_slot_base(slot, m.eb),
                                 m.eb.total(), cudaMemcpyDeviceToHost));
        sl.w1_off = old_bytes;
        sl.s1_off = old_bytes + m.eb.w1_packed;
        sl.w2_off = old_bytes + m.eb.w1_packed + m.eb.w1_scale;
        sl.s2_off = old_bytes + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
        sl.nbytes = m.eb.total();
        m.host_arena = std::move(new_buf);
        m.host_arena_bytes = old_bytes + stride;
        m.pinned_mxfp4_no_host = false;
    }
    m.set_expert_slot(expert_id, -1, g.stream);
    m.slot_to_expert[(size_t)slot] = -1;
    m.slot_last_use[(size_t)slot] = 0;
    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    return true;
}

bool NcEngine::debug_moe_layer_counters(int block_idx,
                                        std::vector<uint64_t>* profile_hits,
                                        std::vector<uint32_t>* expert_hits,
                                        std::vector<uint64_t>* slot_last_use) const {
    if (!impl_ || block_idx < 0 || block_idx >= (int)impl_->blocks.size()) return false;
    const auto& bw = impl_->blocks[(size_t)block_idx];
    if (bw.spec.ffn != FfnKind::MOE) return false;
    if (profile_hits)  *profile_hits  = bw.moe.profile_hits;
    if (expert_hits)   *expert_hits   = bw.moe.expert_hits;
    if (slot_last_use) *slot_last_use = bw.moe.slot_last_use;
    return true;
}

bool NcEngine::save_prefix_checkpoint() {
    return save_prefix_checkpoint_slot(0);
}

bool NcEngine::save_prefix_checkpoint_slot(int slot) {
    std::string err;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) return false;
    if (impl_->pipe.eligible && slot < (int)impl_->pipe.slot_half_stepped.size() &&
        impl_->pipe.slot_half_stepped[(size_t)slot]) {
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    if (sl.cur_pos <= 0 || (int)sl.active_tokens.size() != sl.cur_pos) return false;
    if ((int)sl.prefix_kv.kv_tokens.size() < sl.cur_pos) return false;
    for (int i = 0; i < sl.cur_pos; ++i) {
        int t = sl.active_tokens[(size_t)i];
        if (!nc_token_eq(t, sl.prefix_kv.kv_tokens[(size_t)i])) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (sl.mtp_pos < 0 || sl.mtp_pos > (int)sl.prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = sl.cur_pos;
    cp.mtp_pos = impl_->mtp.loaded ? sl.mtp_pos : 0;
    cp.tokens = sl.active_tokens;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(sl.prefix_kv.mtp_kv_tokens.begin(),
                             sl.prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), sl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : sl.checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (sl.checkpoints.size() >= Impl::kMaxCheckpoints) {
        sl.checkpoints.erase(sl.checkpoints.begin());
    }
    sl.checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    return reuse_prefix_slot(0, token_ids, prompt_len, err);
}

int NcEngine::reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "reuse_prefix_slot: invalid slot " + std::to_string(slot);
        return -1;
    }
    auto& sl = impl_->slots[(size_t)slot];
    if (!token_ids || prompt_len <= 1) {
        reset_slot(slot);
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (sl.cur_pos > 0 && sl.cur_pos <= max_match &&
        (int)sl.active_tokens.size() == sl.cur_pos &&
        (int)sl.prefix_kv.kv_tokens.size() >= sl.cur_pos &&
        (!impl_->mtp.loaded || (sl.mtp_pos >= 0 && sl.mtp_pos <= (int)sl.prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < sl.cur_pos; ++i) {
            if (!nc_token_eq(sl.active_tokens[(size_t)i], token_ids[i]) ||
                !nc_token_eq(sl.prefix_kv.kv_tokens[(size_t)i], token_ids[i])) {
                match = false;
                break;
            }
        }
        if (match) return sl.cur_pos;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = sl.prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, sl.checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &sl.checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_slot(slot);
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_slot(slot);
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
            if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
            if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5) {
                if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
                if (nc_kv_is_kvarn(dc.kv_type)) {
                    nc_kvarn_rewind(dc.kvarn, best->pos, g.stream);
                }
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                    nc_idx_kvarn5_rewind(dc.idx_kvarn5, best->pos, g.stream);
                }
                if (!cuda_chk(cudaGetLastError())) return -1;
            }
        }
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (impl_->mtp.loaded && nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
        nc_kvarn_rewind(sl.mtp_cache.kvarn, best->mtp_pos, gl.stream);
        if (!cuda_chk(cudaGetLastError())) return -1;
    }
    if (impl_->mtp.loaded && sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
        nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, best->mtp_pos, gl.stream);
        if (!cuda_chk(cudaGetLastError())) return -1;
    }
    if (!cuda_chk(cudaMemcpyAsync(sl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    sl.cur_pos = best->pos;
    if (impl_->mtp.loaded) sl.mtp_pos = best->mtp_pos;
    sl.active_tokens = best->tokens;
    if (slot == 0) {
        cur_pos_ = sl.cur_pos;
        active_tokens_ = sl.active_tokens;
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    const int keep_rows = impl_->mtp.loaded ? std::max(sl.cur_pos, sl.mtp_pos) : sl.cur_pos;
    impl_->shrink_kv_host_pinned_slot(sl, keep_rows, /*force_exact=*/false); // may move or drop checkpoints
    return sl.cur_pos;
}

bool NcEngine::rewind_slot(int slot, int target_pos, std::string& err) {
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "rewind_slot: invalid slot " + std::to_string(slot);
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    if (target_pos < 0 || target_pos > sl.cur_pos) {
        err = "rewind_slot: target_pos=" + std::to_string(target_pos) +
              " out of range [0, " + std::to_string(sl.cur_pos) + "]";
        return false;
    }
    if (target_pos == sl.cur_pos) return true;
    if (target_pos == 0) {
        reset_slot(slot);
        return true;
    }
    const Impl::PrefixCheckpoint* found = nullptr;
    for (const auto& cp : sl.checkpoints) {
        if (cp.pos == target_pos && sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) {
            found = &cp;
            break;
        }
    }
    if (!found) {
        err = "rewind_slot: no valid checkpoint saved at pos=" + std::to_string(target_pos) +
              " for slot " + std::to_string(slot);
        return false;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& snap = found->gdp[(size_t)bw.spec.gdp_idx];
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (nc_kv_is_kvarn(dc.kv_type) || dc.idx_kv_type == NcIdxKvType::KVARN5) {
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (nc_kv_is_kvarn(dc.kv_type)) {
                    nc_kvarn_rewind(dc.kvarn, found->pos, g.stream);
                }
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) {
                    nc_idx_kvarn5_rewind(dc.idx_kvarn5, found->pos, g.stream);
                }
                NC_CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    if (impl_->mtp.loaded && nc_kv_is_kvarn(sl.mtp_cache.kv_type)) {
        nc_kvarn_rewind(sl.mtp_cache.kvarn, found->mtp_pos, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    if (impl_->mtp.loaded && sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
        nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, found->mtp_pos, gl.stream);
        NC_CUDA_CHECK(cudaGetLastError());
    }
    NC_CUDA_CHECK(cudaMemcpyAsync(sl.d_saved_last_h, found->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    sl.cur_pos = found->pos;
    if (impl_->mtp.loaded) sl.mtp_pos = found->mtp_pos;
    sl.active_tokens = found->tokens;
    if (slot == 0) {
        cur_pos_ = sl.cur_pos;
        active_tokens_ = sl.active_tokens;
    }
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    const int keep_rows = impl_->mtp.loaded ? std::max(sl.cur_pos, sl.mtp_pos) : sl.cur_pos;
    impl_->shrink_kv_host_pinned_slot(sl, keep_rows, /*force_exact=*/false);
    return true;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(0, token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_tokens_scored(const int* token_ids, int T,
                                     int score_begin, int score_end,
                                     const std::function<bool(int pos, const float* logits, int vocab_size)>& cb,
                                     std::string& err) {
    return forward_input_impl(0, token_ids, nullptr, T, false, nullptr, nullptr, err, score_begin, score_end, cb);
}

bool NcEngine::forward_tokens_slot(int slot, const int* token_ids, int T,
                                   bool need_full_logits,
                                   std::vector<float>* out_last_logits,
                                   int* out_greedy_id,
                                   std::string& err) {
    return forward_input_impl(slot, token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    return forward_and_sample_slot(0, token_ids, T, temp, top_p, min_p, top_k, rng_seed, out_id, err);
}

bool NcEngine::forward_and_sample_slot(int slot, const int* token_ids, int T,
                                       float temp, float top_p, float min_p, int top_k,
                                       uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens_slot(slot, token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens_slot(slot, token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       const int* token_ids) {
    return forward_input_impl(0, token_ids, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                            bool need_full_logits,
                                            std::vector<float>* out_last_logits,
                                            int* out_greedy_id,
                                            std::string& err,
                                            const int* token_ids) {
    return forward_input_impl(slot, token_ids, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

namespace {
std::atomic<uint64_t> g_nonpipe_gpu_filter_hits{0};

bool nc_gpu_filter_enabled() noexcept {
    const char* v = std::getenv("STRATA_NC_GPU_FILTER");
    return !(v && v[0] == '0' && v[1] == '\0');
}

bool nc_wants_gpu_filter(bool need_full_logits,
                         const std::vector<std::pair<float, int>>* out_filtered_cands,
                         const int* out_greedy_id,
                         float sample_temp, float sample_min_p) noexcept {
    return nc_gpu_filter_enabled() && need_full_logits && out_filtered_cands != nullptr &&
           out_greedy_id == nullptr && sample_temp > 0.0f && sample_min_p > 0.0f && sample_min_p < 1.0f;
}

bool nc_item_wants_gpu_filter(const NcBatchItem& it) noexcept {
    return nc_wants_gpu_filter(it.need_full_logits, it.out_filtered_cands, it.out_greedy_id,
                               it.sample_temp, it.sample_min_p);
}

bool nc_readout_gpu_filter_1row(float* d_logits, float* d_cand_max, int32_t* d_cand_cnt,
                                float* d_cand_val, int32_t* d_cand_id, cudaStream_t stream,
                                int vocab_size, float sample_temp, float sample_min_p,
                                std::vector<float>* out_last_logits,
                                std::vector<std::pair<float, int>>* out_filtered_cands,
                                std::string& err) {
    constexpr int kMaxCand = 1024;
    nc_filter_logits_f32(d_logits, vocab_size, sample_temp, sample_min_p,
                         d_cand_max, d_cand_cnt, d_cand_val, d_cand_id, kMaxCand, stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cnt > 0 && cnt <= kMaxCand) {
        g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
        std::vector<float> h_val((size_t)cnt);
        std::vector<int32_t> h_id((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        out_filtered_cands->resize((size_t)cnt);
        for (int32_t k = 0; k < cnt; ++k) {
            (*out_filtered_cands)[(size_t)k] = {h_val[(size_t)k], (int)h_id[(size_t)k]};
        }
    } else {
        out_filtered_cands->clear();
        if (out_last_logits) {
            out_last_logits->resize((size_t)vocab_size);
            NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), d_logits,
                                          (size_t)vocab_size * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    return true;
}
}  // namespace

uint64_t nc_nonpipe_gpu_filter_hits() noexcept {
    return g_nonpipe_gpu_filter_hits.load(std::memory_order_relaxed);
}

bool NcEngine::forward_input_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  int score_begin,
                                  int score_end,
                                  const std::function<bool(int pos, const float* logits, int vocab_size)>& logits_cb,
                                  float sample_temp,
                                  float sample_min_p,
                                  std::vector<std::pair<float, int>>* out_filtered_cands) {
    if (out_filtered_cands) out_filtered_cands->clear();
    if (T <= 0) return true;
    if (!impl_ || slot < 0 || slot >= (int)impl_->slots.size()) {
        err = "forward_input_impl: invalid slot " + std::to_string(slot);
        return false;
    }
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    auto& sl = impl_->slots[(size_t)slot];
    if (sl.cur_pos + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const int need_host_rows = std::max(
        sl.cur_pos + T,
        (!emb_bf16 && token_ids && impl_->mtp.loaded) ? std::min(opts_.max_ctx, sl.mtp_pos + T) : 0);
    if (!impl_->ensure_kv_host_pinned_slot(slot, need_host_rows, err)) return false;

    if (impl_->pipe.eligible) {
        impl_->pipe.sync_pending_d2h(0);  // pipe.d_logits[0] aliases g1.d_logits
    }
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const bool want_score = (logits_cb && score_end > score_begin);
    if (impl_->pipe.eligible && !impl_->record_gdp_hist && !do_dump && !want_score &&
        T > std::max(8, impl_->pipe.pf_piece_rows)) {
        return forward_input_pipelined(slot, token_ids, emb_bf16, T,
                                       need_full_logits, out_last_logits, out_greedy_id, err,
                                       sample_temp, sample_min_p, out_filtered_cands);
    }
    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped_slot(sl, sl.cur_pos + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        sl.prefix_kv.on_trunk_write(sl.cur_pos, token_ids ? (token_ids + done) : nullptr,
                                    chunk, sl.checkpoints);

        impl_->sync_emb_stage();
        if (emb_bf16) {
            std::memcpy(impl_->h_emb_stage[0], emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage[0]);
        }
        auto& g0 = impl_->gpus[0];
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        const bool pb = cfg_.is_gguf;
        const bool dec_q8 = (chunk <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);
#if defined(STRATA_USE_HIP)
        const bool use_coalesced_graphs = false;
#else
        const bool use_coalesced_graphs = impl_->seg_graphs_on && chunk <= 6 && !do_dump;
#endif
        const bool want_gpu_filter = is_last_chunk && nc_wants_gpu_filter(need_full_logits, out_filtered_cands, out_greedy_id, sample_temp, sample_min_p);
        uint8_t* head_q8 = (chunk <= NC_KQUANT_GEMV_MAX_M && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        const bool fold_readout = use_coalesced_graphs && is_last_chunk && !want_score && !impl_->mtp.loaded;
        const uint32_t readout_tail_mode = !fold_readout ? 0u
            : (!need_full_logits && out_greedy_id != nullptr && !want_gpu_filter) ? 3u
            : (need_full_logits || out_greedy_id != nullptr) ? 2u : 1u;
        bool readout_done = false;
        bool argmax_done = false;

        if (!use_coalesced_graphs) {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[0],
                                          (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
            impl_->mark_emb_stage_in_flight(g0);
            {
                // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
                // here so the launch check below only sees this launch.
                const cudaError_t stale = cudaGetLastError();
                if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                    std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
            }
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
            {
                cudaError_t ke = cudaGetLastError();
                if (ke == cudaErrorNoKernelImageForDevice) {
                    err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                          ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                          std::to_string(g0.sm_version);
                    return false;
                } else if (ke != cudaSuccess) {
                    err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                    return false;
                }
            }

            if (do_dump && done == 0) {
                std::filesystem::create_directories(opts_.dump_taps_dir);
                impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
            }
        }

        const size_t max_slot_graphs = std::max<size_t>(256, impl_->blocks.size() * 12);
        auto make_seg_key = [&](uint32_t start_kind, int start_b, bool sparse_active, bool wo_q8_on,
                                uint32_t tail_mode, bool head_q8_on) -> uint64_t {
            return (uint64_t)(start_kind & 3u)
                 | ((uint64_t)(uint32_t)(start_b & 0xFFFu) << 2)
                 | ((uint64_t)(uint32_t)(chunk & 0xFu) << 14)
                 | ((uint64_t)(impl_->record_gdp_hist ? 1u : 0u) << 18)
                 | ((uint64_t)(dec_q8 ? 1u : 0u) << 19)
                 | ((uint64_t)(sparse_active ? 1u : 0u) << 20)
                 | ((uint64_t)(wo_q8_on ? 1u : 0u) << 21)
                 | ((uint64_t)(tail_mode & 7u) << 22)
                 | ((uint64_t)(head_q8_on ? 1u : 0u) << 25);
        };

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                if (!impl_->pass_streams_to_card(gi, (size_t)chunk * R * H * sizeof(float), err)) return false;
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];

            if (!use_coalesced_graphs) {
                for (int b = b0; b < b1; ++b) {
                    auto& bw = impl_->blocks[(size_t)b];
                    const auto& spec = bw.spec;
                    Impl::MoeDispatchPlan moe_plan;

                    const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, chunk, false);
                    // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                    auto pre_dispatch = [&]() {
                        if (spec.ffn == FfnKind::MOE) {
                            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                             ? g.d_act_q8 : nullptr;
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                            if (use_gpu_route) {
                                impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8, stats_, opts_.promote_thresh);
                            } else {
                                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                            }
                        }

                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                             bw.attn_norm, g.d_normed,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                        if (spec.mixer == MixerKind::GDP) {
                            impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)spec.gdp_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                        } else {
                            impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, sl.cur_pos, chunk, attn_q8);
                        }

                        if (spec.ffn == FfnKind::DENSE) {
                            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                       cfg_.wide_max_forget,
                                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                       chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                            uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                            nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        } else if (spec.ffn == FfnKind::MOE) {
                            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                            nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                                       cfg_.wide_max_forget,
                                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                                       chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                        } else {
                            nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        }
                    };
                    pre_dispatch();

                    if (spec.ffn == FfnKind::MOE) {
                        if (use_gpu_route) {
                            impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, chunk);
                        } else {
                            impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                         opts_.shortcut_overlap, opts_.promote_thresh,
                                                         stats_, moe_plan);
                            if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan, &err)) return false;
                        }
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }

                    if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                        char fn[256];
                        std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                        impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                    }
                }
                continue;
            }

            // Coalesced CUDA graph path (chunk <= 6): each graph joins the previous MoE tail (or embed H2D / DSA post),
            // any intervening Dense GDP blocks, and the next block up to its MoE router wait or DSA core.
            struct PendingWideWrite {
                const __nv_bfloat16* upd = nullptr;
                const __nv_bfloat16* extra = nullptr;
                const float* d_write_logit = nullptr;
                const float* d_ret_logit = nullptr;
            };
            PendingWideWrite pending_ww;
            auto emit_wide_read = [&](const float* d_read_logit, const __nv_bfloat16* norm_w,
                                      __nv_bfloat16* out, uint8_t* out_q8) {
                if (pending_ww.upd != nullptr) {
                    nc_wide_write_read_rmsnorm(g.d_streams, pending_ww.upd, pending_ww.extra,
                                               pending_ww.d_write_logit, pending_ww.d_ret_logit,
                                               cfg_.wide_max_forget,
                                               d_read_logit, norm_w, out,
                                               chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                    pending_ww.upd = nullptr;
                } else {
                    nc_wide_read_rmsnorm(g.d_streams, d_read_logit, norm_w, out,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, out_q8);
                }
            };
            auto flush_pending_ww = [&]() {
                if (pending_ww.upd != nullptr) {
                    nc_wide_write(g.d_streams, pending_ww.upd, pending_ww.extra,
                                  pending_ww.d_write_logit, pending_ww.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    pending_ww.upd = nullptr;
                }
            };
            auto emit_dense_ffn = [&](const BlockWeights& bw) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                pending_ww = {g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit};
            };
            auto emit_shared_ffn = [&](const BlockWeights& bw) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
            };
            auto emit_moe_router = [&](BlockWeights& bw) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                emit_wide_read(bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut, sc_q8);
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
            };
            auto emit_closing_readout = [&](uint32_t tmode) {
                if (tmode == 0u) return;
                emit_wide_read(g.d_readout_logit, g.d_final_norm_w, g.d_final_h, head_q8);
                const __nv_bfloat16* lh = g.d_final_h + (size_t)(chunk - 1) * H;
                cudaMemcpyAsync(sl.d_saved_last_h, lh, (size_t)H * 2, cudaMemcpyDeviceToDevice, g.stream);
                if (tmode >= 2u) {
                    nc_linear_f32(g.cublas, lh, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream,
                                  (chunk == 1) ? head_q8 : nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
                if (tmode == 3u) {
                    nc_argmax_f32(g.d_logits, cfg_.vocab_size, g.d_argmax_id, g.d_argmax_val, g.stream);
                }
            };

            // State machine across [b0, b1):
            //   start_kind 0: start of GPU (embed H2D on GPU 0), advance from cur_b = b0
            //   start_kind 1: pending MoE tail of cur_b - 1, then advance from cur_b
            //   start_kind 2: pending DSA post of cur_b (finishes cur_b, and if Dense advances from cur_b + 1)
            uint32_t start_kind = 0u;
            int cur_b = b0;
            bool cur_wo_q8 = false;
            bool first_seg_on_g0 = (gi == 0);
            while (cur_b < b1 || start_kind == 1u || (gi == n_gpus - 1 && fold_readout && !readout_done)) {
                const int start_b = (start_kind == 1u) ? (cur_b - 1) : cur_b;
                // Find the next stop boundary starting from scan_b.
                int stop_b = b1;
                bool stop_is_dsa_core = false;
                bool stop_is_moe_wait = false;
                if (start_kind == 2u && impl_->blocks[(size_t)cur_b].spec.ffn == FfnKind::MOE) {
                    stop_b = cur_b;
                    stop_is_moe_wait = true;
                } else {
                    int scan_b = (start_kind == 2u) ? (cur_b + 1) : cur_b;
                    for (int kb = scan_b; kb < b1; ++kb) {
                        const auto& ks = impl_->blocks[(size_t)kb].spec;
                        if (ks.mixer == MixerKind::DSA_MQA) {
                            stop_b = kb;
                            stop_is_dsa_core = true;
                            break;
                        }
                        if (ks.ffn == FfnKind::MOE) {
                            stop_b = kb;
                            stop_is_moe_wait = true;
                            break;
                        }
                    }
                }
                const bool reaches_gpu_end = (!stop_is_dsa_core && !stop_is_moe_wait);
                const uint32_t seg_tail_mode = (reaches_gpu_end && gi == n_gpus - 1) ? readout_tail_mode : 0u;
                const bool seg_sparse = stop_is_dsa_core && (sl.cur_pos + chunk > cfg_.dsa_topk);
                const bool seg_wo_q8 = (start_kind == 2u) ? cur_wo_q8 : false;

                // Commit pending LRU promotions before capturing/replaying any graph that calls queue_moe_router.
                if (stop_b < b1 && !(start_kind == 2u && stop_b == cur_b)) {
                    auto& sbw = impl_->blocks[(size_t)stop_b];
                    if (sbw.spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(sbw.moe, g.stream);
                }

                const uint64_t key = make_seg_key(start_kind, start_b, seg_sparse, seg_wo_q8,
                                                  seg_tail_mode, seg_tail_mode > 0u && head_q8 != nullptr);
                auto seg_body = [&]() {
                    if (first_seg_on_g0) {
                        cudaMemcpyAsync(g.d_emb_in, impl_->h_emb_stage[0],
                                        (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g.stream);
                        nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
                    }
                    pending_ww.upd = nullptr;
                    int kb = cur_b;
                    if (start_kind == 1u) {
                        auto& pbw = impl_->blocks[(size_t)(cur_b - 1)];
                        impl_->finish_moe_tail(g, pbw.moe, cfg_, g.d_routed_out, chunk);
                        pending_ww = {g.d_routed_out, g.d_shared_out,
                                      pbw.ffn_conn.d_write_logit, pbw.ffn_conn.d_ret_logit};
                    } else if (start_kind == 2u) {
                        auto& dbw = impl_->blocks[(size_t)cur_b];
                        impl_->run_dsa_mixer_post(g, dbw.dsa, g.d_mixer_out, chunk, seg_wo_q8);
                        pending_ww = {g.d_mixer_out, nullptr,
                                      dbw.attn_conn.d_write_logit, dbw.attn_conn.d_ret_logit};
                        if (dbw.spec.ffn == FfnKind::MOE) {
                            emit_shared_ffn(dbw);
                            flush_pending_ww();
                            return;
                        }
                        if (dbw.spec.ffn == FfnKind::DENSE) emit_dense_ffn(dbw);
                        kb = cur_b + 1;
                    }
                    for (; kb < stop_b; ++kb) {
                        auto& bw = impl_->blocks[(size_t)kb];
                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        emit_wide_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
                        impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)bw.spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                        pending_ww = {g.d_mixer_out, nullptr,
                                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
                        if (bw.spec.ffn == FfnKind::DENSE) emit_dense_ffn(bw);  // mixer-only blocks have no FFN
                    }
                    if (stop_b < b1) {
                        auto& bw = impl_->blocks[(size_t)stop_b];
                        if (bw.spec.ffn == FfnKind::MOE) emit_moe_router(bw);
                        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                        emit_wide_read(bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, attn_q8);
                        if (stop_is_dsa_core) {
                            impl_->run_dsa_mixer_pre(g, bw.dsa, cfg_, g.d_normed, chunk, seg_sparse, attn_q8);
                        } else {
                            impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)bw.spec.gdp_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                            pending_ww = {g.d_mixer_out, nullptr,
                                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit};
                            emit_shared_ffn(bw);
                        }
                    } else if (seg_tail_mode > 0u) {
                        emit_closing_readout(seg_tail_mode);
                    }
                    flush_pending_ww();
                };

                if (!impl_->run_graph_cached(g, sl.seg_graphs[(size_t)gi], sl.seg_graph_bad[(size_t)gi],
                                             max_slot_graphs, key, seg_body, stats_, err)) {
                    for (int gk = 0; gk <= gi; ++gk) {  // work of earlier segments still uses shared buffers
                        auto& gs = impl_->gpus[(size_t)gk];
                        if (gs.copy_stream) cudaStreamSynchronize(gs.copy_stream);
                        if (gs.stream) cudaStreamSynchronize(gs.stream);
                    }
                    return false;
                }
                if (first_seg_on_g0) {
                    impl_->mark_emb_stage_in_flight(g);
                    first_seg_on_g0 = false;
                }

                if (stop_is_dsa_core) {
                    auto& bw = impl_->blocks[(size_t)stop_b];
                    auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                    const bool wo_q8 = Impl::dsa_wo_q8_on(bw.dsa, dc, cfg_, sl.cur_pos, chunk, seg_sparse);
                    impl_->run_dsa_mixer_core(g, bw.dsa, dc, cfg_, sl.cur_pos, chunk, seg_sparse, wo_q8);
                    start_kind = 2u;
                    cur_b = stop_b;
                    cur_wo_q8 = wo_q8;
                } else if (stop_is_moe_wait) {
                    auto& bw = impl_->blocks[(size_t)stop_b];
                    Impl::MoeDispatchPlan moe_plan;
                    const bool use_exp_graph = (chunk == 1);
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan, use_exp_graph);
                    if (!impl_->finish_moe_experts(g, bw.moe, cfg_, chunk, stats_, moe_plan,
                                                   stop_b, use_exp_graph, &err)) {
                        return false;
                    }
                    start_kind = 1u;
                    cur_b = stop_b + 1;
                } else {
                    if (seg_tail_mode > 0u) {
                        readout_done = true;
                        argmax_done = (seg_tail_mode == 3u);
                    }
                    break;
                }
            }
        }

        const bool had_prev = (sl.cur_pos > 0);
        sl.cur_pos += chunk;
        if (slot == 0) cur_pos_ = sl.cur_pos;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        if (!readout_done) {
            nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                                 gl.d_final_norm_w, gl.d_final_h,
                                 chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

            // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
            // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
            if (!emb_bf16 && token_ids && impl_->mtp.loaded) {
                if ((done > 0 || had_prev) && sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, token_ids[done], sl.d_saved_last_h,
                                             nullptr, opts_.shortcut_overlap, 0, stats_);
                }
                if (chunk > 1) {
                    int mtp_batch = std::min(chunk - 1, opts_.max_ctx - sl.mtp_pos);
                    if (mtp_batch > 0) {
                        impl_->run_mtp_batch_slot(sl, gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                                  mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                    }
                }
            }

            // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
            cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }

        if (logits_cb && score_end > score_begin) {
            const int c_start = std::max(done, score_begin);
            const int c_end   = std::min(done + chunk, score_end);
            if (c_end > c_start) {
                const int cap = std::max(1, gl.logits_cap);
                std::vector<float> h_logits((size_t)cap * cfg_.vocab_size);
                for (int p = c_start; p < c_end; p += cap) {
                    const int b = std::min(cap, c_end - p);
                    const int local_off = p - done;
                    nc_linear_f32(gl.cublas,
                                  gl.d_final_h + (size_t)local_off * H,
                                  gl.output_w, gl.d_logits, b,
                                  gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                    NC_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), gl.d_logits,
                                                  (size_t)b * cfg_.vocab_size * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    for (int bi = 0; bi < b; ++bi) {
                        if (!logits_cb(p + bi, h_logits.data() + (size_t)bi * cfg_.vocab_size, cfg_.vocab_size)) {
                            err = "forward_tokens_scored: callback aborted";
                            return false;
                        }
                    }
                }
            }
        }

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            const int tk = token_ids ? token_ids[done - chunk + ci] : -1;
            sl.active_tokens.push_back(tk);
            if (slot == 0) active_tokens_.push_back(tk);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (!readout_done && (need_full_logits || out_greedy_id != nullptr)) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (want_gpu_filter) {
                if (!nc_readout_gpu_filter_1row(gl.d_logits, gl.d_cand_max, gl.d_cand_cnt,
                                                gl.d_cand_val, gl.d_cand_id, gl.stream,
                                                cfg_.vocab_size, sample_temp, sample_min_p,
                                                out_last_logits, out_filtered_cands, err)) {
                    return false;
                }
            } else if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                if (!argmax_done) {
                    nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            if (!impl_->defer_final_sync) {
                impl_->drain_all_pending_route_ids(stats_);
            }
        }
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::forward_batch(const std::vector<NcBatchItem>& items, std::string& err) {
    return forward_batch_impl(items, false, err);
}

bool NcEngine::forward_batch_impl(const std::vector<NcBatchItem>& items,
                                  bool suppress_mtp_catchup,
                                  std::string& err) {
    if (items.empty()) return true;
    for (const auto& it : items) {
        if (it.out_filtered_cands) it.out_filtered_cands->clear();
    }
    if (items.size() == 1 && !suppress_mtp_catchup) {
        const auto& it = items[0];
        return forward_input_impl(it.slot, it.token_ids, it.emb_bf16, it.count,
                                  it.need_full_logits, it.out_last_logits, it.out_greedy_id, err,
                                  0, 0, {}, it.sample_temp, it.sample_min_p, it.out_filtered_cands);
    }

    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();

    std::vector<int> slot_ids;
    std::vector<int> row_offs;
    std::vector<int> row_cnts;
    std::vector<bool> had_prev_vec;
    slot_ids.reserve(items.size());
    row_offs.reserve(items.size());
    row_cnts.reserve(items.size());
    had_prev_vec.reserve(items.size());

    int T_total = 0;
    for (const auto& it : items) {
        if (it.slot < 0 || it.slot >= (int)impl_->slots.size()) {
            err = "forward_batch: invalid slot " + std::to_string(it.slot);
            return false;
        }
        if (it.count <= 0) {
            err = "forward_batch: item count must be > 0";
            return false;
        }
        if (!it.token_ids && !it.emb_bf16) {
            err = "forward_batch: both token_ids and emb_bf16 are null";
            return false;
        }
        auto& sl = impl_->slots[(size_t)it.slot];
        if (sl.cur_pos + it.count > opts_.max_ctx) {
            err = "context overflow on slot " + std::to_string(it.slot) +
                  ": pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(it.count) +
                  " > max_ctx=" + std::to_string(opts_.max_ctx);
            return false;
        }
        slot_ids.push_back(it.slot);
        row_offs.push_back(T_total);
        row_cnts.push_back(it.count);
        had_prev_vec.push_back(sl.cur_pos > 0);
        T_total += it.count;
    }

    if (T_total > opts_.max_chunk) {
        err = "forward_batch: total tokens (" + std::to_string(T_total) +
              ") exceeds max_chunk (" + std::to_string(opts_.max_chunk) + ")";
        return false;
    }

    // Ensure per-slot lazy host KV chunks before mutating prefix KV trackers or queueing GPU work
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(items.size());
    }
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        const auto& sl = impl_->slots[(size_t)it.slot];
        const int need_host_rows = std::max(
            sl.cur_pos + it.count,
            (!suppress_mtp_catchup && !it.emb_bf16 && it.token_ids && impl_->mtp.loaded)
                ? std::min(opts_.max_ctx, sl.mtp_pos + it.count) : 0);
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(it.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(it.slot, need_host_rows, err)) {
            for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
                impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
            }
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
    }

    if (impl_->pipe.eligible) {
        impl_->pipe.sync_pending_d2h(0);  // pipe.d_logits[0] aliases g1.d_logits
    }
    // Ensure per-slot elastic VMM mappings, update prefix KV trackers, and stage embeddings
    impl_->sync_emb_stage();
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        auto& sl = impl_->slots[(size_t)it.slot];
        if (!impl_->ensure_kv_mapped_slot(sl, sl.cur_pos + it.count, cfg_, opts_, stats_, err)) return false;
        sl.prefix_kv.on_trunk_write(sl.cur_pos, it.token_ids, it.count, sl.checkpoints);
        uint16_t* dst = impl_->h_emb_stage[0] + (size_t)row_offs[i] * H;
        if (it.emb_bf16) {
            std::memcpy(dst, it.emb_bf16, (size_t)it.count * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(it.token_ids, it.count, H, cfg_.vocab_size, dst);
        }
    }

    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[0],
                                  (size_t)T_total * H * 2, cudaMemcpyHostToDevice, g0.stream));
    impl_->mark_emb_stage_in_flight(g0);
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, T_total, H, R, g0.stream);
    {
        cudaError_t ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            err = std::string("forward_batch CUDA launch error: ") + cudaGetErrorString(ke);
            return false;
        }
    }

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

        if (gi > 0) {
            if (!impl_->pass_streams_to_card(gi, (size_t)T_total * R * H * sizeof(float), err)) return false;
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        const bool pb = cfg_.is_gguf;
        const bool dec_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);

        for (int b = b0; b < b1; ++b) {
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, T_total, false);
            if (spec.ffn == FfnKind::MOE) {
                uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                 ? g.d_act_q8 : nullptr;
                nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                     bw.moe.shortcut_pre_norm, g.d_shortcut,
                                     T_total, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                if (use_gpu_route) {
                    impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8, stats_, opts_.promote_thresh);
                } else {
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8);
                }
            }

            uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                 bw.attn_norm, g.d_normed,
                                 T_total, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, slot_ids, row_offs, row_cnts,
                                           cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            } else {
                impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, false, slot_ids, row_offs, row_cnts,
                                           cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            }

            if (spec.ffn == FfnKind::DENSE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                           bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                           cfg_.wide_max_forget,
                                           bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                           T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_total, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_total * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_total, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            } else if (spec.ffn == FfnKind::MOE) {
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                nc_wide_write_read_rmsnorm(g.d_streams, g.d_mixer_out, nullptr,
                                           bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                           cfg_.wide_max_forget,
                                           bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                           T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, T_total, ffn_q8);
                if (use_gpu_route) {
                    impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, T_total);
                } else {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T_total,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T_total, stats_, moe_plan, &err)) return false;
                }
                nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            } else {
                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
            }
        }
    }

    auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                         gl.d_final_norm_w, gl.d_final_h,
                         T_total, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, nullptr);

    // Update per-slot positions, active tokens, optional MTP KV catchup, and saved_last_h
    std::vector<size_t> logit_items;
    logit_items.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        auto& sl = impl_->slots[(size_t)it.slot];
        sl.cur_pos += it.count;
        if (it.slot == 0) cur_pos_ = sl.cur_pos;

        if (!suppress_mtp_catchup && !it.emb_bf16 && it.token_ids && impl_->mtp.loaded) {
            if (had_prev_vec[i] && sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, it.token_ids[0], sl.d_saved_last_h,
                                         nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (it.count > 1) {
                int mtp_batch = std::min(it.count - 1, opts_.max_ctx - sl.mtp_pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, it.token_ids + 1,
                                              gl.d_final_h + (size_t)row_offs[i] * H,
                                              mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(row_offs[i] + it.count - 1) * H;
        cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        for (int ci = 0; ci < it.count; ++ci) {
            const int tk = it.token_ids ? it.token_ids[ci] : -1;
            sl.active_tokens.push_back(tk);
            if (it.slot == 0) active_tokens_.push_back(tk);
        }

        if (it.need_full_logits || it.out_greedy_id != nullptr) {
            logit_items.push_back(i);
        }
    }

    if (!logit_items.empty()) {
        const int n_req = (int)logit_items.size();
        const int cap = std::max(1, gl.logits_cap);
        for (int off = 0; off < n_req; off += cap) {
            const int batch_n = std::min(cap, n_req - off);
            // Pack last-token hidden states contiguously into gl.d_normed so lm_head reads output.weight ONCE
            for (int j = 0; j < batch_n; ++j) {
                const size_t idx = logit_items[(size_t)(off + j)];
                const __nv_bfloat16* src_h = gl.d_final_h + (size_t)(row_offs[idx] + row_cnts[idx] - 1) * H;
                cudaMemcpyAsync(gl.d_normed + (size_t)j * H, src_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
            }
            nc_linear_f32(gl.cublas, gl.d_normed, gl.output_w, gl.d_logits, batch_n,
                          gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

            constexpr int kMaxCand = 1024;
            constexpr size_t kCandIdStride = 1024u + 64u;
            bool any_gpu_argmax = false;
            bool any_gpu_filt = false;
            std::vector<uint8_t> use_filt((size_t)batch_n, 0);
            for (int j = 0; j < batch_n; ++j) {
                const auto& it = items[logit_items[(size_t)(off + j)]];
                if (nc_item_wants_gpu_filter(it)) {
                    use_filt[(size_t)j] = 1;
                    any_gpu_filt = true;
                    nc_filter_logits_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                         it.sample_temp, it.sample_min_p,
                                         gl.d_cand_max + (size_t)j * 64u,
                                         gl.d_cand_cnt + j,
                                         gl.d_cand_val + (size_t)j * kMaxCand,
                                         gl.d_cand_id + (size_t)j * kCandIdStride,
                                         kMaxCand, gl.stream);
                } else if (it.need_full_logits && it.out_last_logits) {
                    it.out_last_logits->resize((size_t)cfg_.vocab_size);
                    NC_CUDA_CHECK(cudaMemcpyAsync(it.out_last_logits->data(),
                                                  gl.d_logits + (size_t)j * cfg_.vocab_size,
                                                  (size_t)cfg_.vocab_size * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                } else if (it.out_greedy_id) {
                    nc_argmax_f32(gl.d_logits + (size_t)j * cfg_.vocab_size, cfg_.vocab_size,
                                  gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_gpu_argmax = true;
                }
            }
            std::vector<int32_t> h_argmax;
            if (any_gpu_argmax) {
                h_argmax.resize((size_t)batch_n);
                NC_CUDA_CHECK(cudaMemcpyAsync(h_argmax.data(), gl.d_argmax_id,
                                              (size_t)batch_n * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            std::vector<int32_t> h_cand_cnt;
            if (any_gpu_filt) {
                h_cand_cnt.resize((size_t)batch_n, 0);
                NC_CUDA_CHECK(cudaMemcpyAsync(h_cand_cnt.data(), gl.d_cand_cnt,
                                              (size_t)batch_n * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            for (int j = 0; j < batch_n; ++j) {
                const auto& it = items[logit_items[(size_t)(off + j)]];
                if (use_filt[(size_t)j]) {
                    const int32_t cnt = h_cand_cnt[(size_t)j];
                    if (cnt > 0 && cnt <= kMaxCand) {
                        g_nonpipe_gpu_filter_hits.fetch_add(1, std::memory_order_relaxed);
                        std::vector<float> h_val((size_t)cnt);
                        std::vector<int32_t> h_id((size_t)cnt);
                        NC_CUDA_CHECK(cudaMemcpyAsync(h_val.data(), gl.d_cand_val + (size_t)j * kMaxCand,
                                                      (size_t)cnt * sizeof(float),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaMemcpyAsync(h_id.data(), gl.d_cand_id + (size_t)j * kCandIdStride,
                                                      (size_t)cnt * sizeof(int32_t),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        it.out_filtered_cands->resize((size_t)cnt);
                        for (int32_t k = 0; k < cnt; ++k) {
                            (*it.out_filtered_cands)[(size_t)k] = {h_val[(size_t)k], (int)h_id[(size_t)k]};
                        }
                    } else {
                        it.out_filtered_cands->clear();
                        if (it.out_last_logits) {
                            it.out_last_logits->resize((size_t)cfg_.vocab_size);
                            NC_CUDA_CHECK(cudaMemcpyAsync(it.out_last_logits->data(),
                                                          gl.d_logits + (size_t)j * cfg_.vocab_size,
                                                          (size_t)cfg_.vocab_size * sizeof(float),
                                                          cudaMemcpyDeviceToHost, gl.stream));
                            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        }
                    }
                } else if (it.need_full_logits && it.out_last_logits && it.out_greedy_id) {
                    int best = 0;
                    float bv = (*it.out_last_logits)[0];
                    for (int v = 1; v < cfg_.vocab_size; ++v) {
                        if ((*it.out_last_logits)[(size_t)v] > bv) {
                            bv = (*it.out_last_logits)[(size_t)v];
                            best = v;
                        }
                    }
                    *it.out_greedy_id = best;
                } else if (!it.need_full_logits && it.out_greedy_id) {
                    *it.out_greedy_id = h_argmax[(size_t)j];
                }
            }
        }
    } else if (!impl_->defer_final_sync) {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    if (!impl_->defer_final_sync) {
        impl_->drain_all_pending_route_ids(stats_);
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::pipeline_active() const {
    return impl_ && impl_->pipe.eligible;
}

int NcEngine::pipeline_max_rows() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.max_rows : 0;
}

void NcEngine::set_prefill_yield(std::function<bool()> fn) {
    if (impl_) impl_->pipe.pf_yield = std::move(fn);
}

int NcEngine::pipeline_prefill_piece() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.pf_piece_rows : 0;
}

uint64_t NcEngine::pipeline_prefill_overlap_ticks() const {
    return (impl_ && impl_->pipe.eligible) ? impl_->pipe.pf_overlap_ticks : 0u;
}

void NcEngine::pipeline_inject_stage_error_once(int stage) {
    if (!impl_ || !impl_->pipe.eligible) return;
    impl_->pipe.inject_err_stage.store(stage, std::memory_order_release);
}

void NcEngine::pipeline_note_fallback_once(const char* reason) {
    if (!impl_ || !opts_.pipeline || impl_->pipe.fallback_logged) return;
    impl_->pipe.fallback_logged = true;
    if (!opts_.quiet) {
        std::fprintf(stderr, "[nc] --pipeline 1: falling back to sequential path (%s)\n",
                     reason ? reason : "ineligible");
        std::fflush(stderr);
    }
}

bool NcEngine::run_stage_blocks(int gi, float* d_streams_buf,
                                const std::vector<int>& slot_ids,
                                const std::vector<int>& row_offs,
                                const std::vector<int>& row_cnts,
                                int T_total, NcStats& stage_stats, std::string& err,
                                const std::vector<int>* pos_override) {
    auto& g = impl_->gpus[(size_t)gi];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int b0 = placement_.block_start[(size_t)gi];
    const int b1 = placement_.block_end[(size_t)gi];
    const bool pb = cfg_.is_gguf;
    const bool dec_q8 = (T_total <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf);

    for (int b = b0; b < b1; ++b) {
        auto& bw = impl_->blocks[(size_t)b];
        const auto& spec = bw.spec;
        Impl::MoeDispatchPlan moe_plan;

        const bool use_gpu_route = (spec.ffn == FfnKind::MOE) && impl_->can_gpu_route(bw.moe, cfg_, T_total, false);
        if (spec.ffn == FfnKind::MOE) {
            uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                             ? g.d_act_q8 : nullptr;
            nc_wide_read_rmsnorm(d_streams_buf, bw.moe.d_shortcut_read_logit,
                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                 T_total, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
            if (use_gpu_route) {
                impl_->queue_moe_gpu_route(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8, stage_stats, opts_.promote_thresh);
            } else {
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, T_total, sc_q8);
            }
        }

        uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(d_streams_buf, bw.attn_conn.d_read_logit,
                             bw.attn_norm, g.d_normed,
                             T_total, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
        if (pos_override && slot_ids.size() == 1) {
            auto& sl = impl_->slots[(size_t)slot_ids[0]];
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)spec.gdp_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
            } else {
                impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                     cfg_, g.d_normed, g.d_mixer_out, (*pos_override)[0], T_total, attn_q8);
            }
        } else if (spec.mixer == MixerKind::GDP) {
            impl_->run_gdp_mixer_batch(g, bw.gdp, spec.gdp_idx, slot_ids, row_offs, row_cnts,
                                       cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
        } else {
            impl_->run_dsa_mixer_batch(g, bw.dsa, spec.dsa_idx, false, slot_ids, row_offs, row_cnts,
                                       cfg_, g.d_normed, g.d_mixer_out, T_total, attn_q8);
        }

        if (spec.ffn == FfnKind::DENSE) {
            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
            nc_wide_write_read_rmsnorm(d_streams_buf, g.d_mixer_out, nullptr,
                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                       T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T_total, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
            uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T_total * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T_total, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_wide_write(d_streams_buf, g.d_ffn_out, nullptr,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
        } else if (spec.ffn == FfnKind::MOE) {
            uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
            nc_wide_write_read_rmsnorm(d_streams_buf, g.d_mixer_out, nullptr,
                                       bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                       cfg_.wide_max_forget,
                                       bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                       T_total, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, T_total, ffn_q8);
            if (use_gpu_route) {
                impl_->finish_moe_gpu_route(g, bw.moe, cfg_, g.d_routed_out, T_total);
            } else {
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, T_total,
                                             opts_.shortcut_overlap, opts_.promote_thresh,
                                             stage_stats, moe_plan);
                if (!impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, T_total, stage_stats, moe_plan, &err)) return false;
            }
            nc_wide_write(d_streams_buf, g.d_routed_out, g.d_shared_out,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
        } else {
            nc_wide_write(d_streams_buf, g.d_mixer_out, nullptr,
                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T_total, H, R, g.stream, pb);
        }
    }
    cudaError_t ke = cudaGetLastError();
    if (ke != cudaSuccess) {
        err = std::string("pipeline stage ") + std::to_string(gi) + " CUDA launch error: " + cudaGetErrorString(ke);
        return false;
    }
    int expected_inject = gi;
    if (impl_->pipe.inject_err_stage.compare_exchange_strong(expected_inject, -1, std::memory_order_acq_rel)) {
        err = "pipeline stage " + std::to_string(gi) + " injected test failure";
        return false;
    }
    return true;
}

bool NcEngine::forward_input_pipelined(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       float sample_temp,
                                       float sample_min_p,
                                       std::vector<std::pair<float, int>>* out_filtered_cands) {
    auto& sl = impl_->slots[(size_t)slot];
    auto& ps = impl_->pipe;
    const int base_pos = sl.cur_pos;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int P = ps.pf_piece_rows;

    if (!impl_->ensure_kv_mapped_slot(sl, base_pos + T, cfg_, opts_, stats_, err)) return false;
    impl_->sync_emb_stage(0);
    impl_->sync_emb_stage(1);
    impl_->sync_streams_bridge();

    std::vector<int> p_off;
    std::vector<int> p_len;
    p_off.reserve((size_t)((T + P - 1) / P));
    p_len.reserve((size_t)((T + P - 1) / P));
    for (int off = 0; off < T; off += P) {
        p_off.push_back(off);
        p_len.push_back(std::min(P, T - off));
    }
    int n_pieces = (int)p_off.size();   // shrinks when pf_yield ends the read early
    auto stage_piece = [&](int k) {
        const int buf = k & 1;
        const int off = p_off[(size_t)k];
        const int len = p_len[(size_t)k];
        if (emb_bf16) {
            std::memcpy(impl_->h_emb_stage[buf], emb_bf16 + (size_t)off * H, (size_t)len * H * sizeof(uint16_t));
        } else {
            impl_->stage_token_embeddings(token_ids + off, len, H, cfg_.vocab_size, impl_->h_emb_stage[buf]);
        }
    };
    if (n_pieces > 0) stage_piece(0);

    if (slot >= 0 && slot < (int)ps.slot_half_stepped.size()) {
        ps.slot_half_stepped[(size_t)slot] = 1;
    }

    auto merge_stats = [&](const NcStats& d) {
        stats_.total_expert_lookups += d.total_expert_lookups;
        stats_.vram_expert_hits     += d.vram_expert_hits;
        stats_.peer_expert_hits     += d.peer_expert_hits;
        stats_.cpu_expert_misses    += d.cpu_expert_misses;
        stats_.pcie_cold_experts    += d.pcie_cold_experts;
        stats_.lru_promotions       += d.lru_promotions;
        stats_.inline_promotions    += d.inline_promotions;
        stats_.gpu_route_layers     += d.gpu_route_layers;
        stats_.expert_stream_layers += d.expert_stream_layers;
    };
    auto fail_and_reset = [&]() {
        sl.prefix_kv.kv_tokens.clear();
        sl.prefix_kv.mtp_kv_tokens.clear();
        sl.checkpoints.clear();
        reset_slot(slot);
    };

    for (int tick = 0; tick <= n_pieces; ++tick) {
        if (tick > 0 && tick < n_pieces && ps.pf_yield && ps.pf_yield()) {
            n_pieces = tick;   // card 1 still finishes the piece card 0 has done
            T = p_off[(size_t)(tick - 1)] + p_len[(size_t)(tick - 1)];
        }
        const bool run_s0 = (tick < n_pieces);
        const bool run_s1 = (tick > 0);

        if (run_s0) {
            const int k0 = tick;
            const int b0 = k0 & 1;
            const int off0 = p_off[(size_t)k0];
            const int len0 = p_len[(size_t)k0];
            const int pos0 = base_pos + off0;
            sl.prefix_kv.on_trunk_write(pos0, token_ids ? token_ids + off0 : nullptr, len0, sl.checkpoints);

            ps.s0_ok = true;
            ps.s0_err.clear();
            ps.s0_stats.reset();
            ps.s0_last_ms = 0.0f;

            ps.w0.launch([this, slot, len0, pos0, b0, k0, H, R]() {
                auto& p = impl_->pipe;
                auto& g0 = impl_->gpus[0];
                auto& g1 = impl_->gpus[1];
                Impl::ScopedPendingRouteGuard route_guard(&g0);
                cudaError_t ce = cudaSetDevice(g0.dev_id);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return;
                }
                if (k0 == 0) {
                    const cudaError_t stale = cudaGetLastError();
                    if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                        std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
                }
                cudaEventRecord(p.ev_s0_t0, g0.stream);
                ce = cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[b0],
                                     (size_t)len0 * (size_t)H * 2u, cudaMemcpyHostToDevice, g0.stream);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 emb H2D failed: ") + cudaGetErrorString(ce);
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, len0, H, R, g0.stream);
                {
                    cudaError_t ke = cudaGetLastError();
                    if (ke == cudaErrorNoKernelImageForDevice) {
                        p.s0_ok = false;
                        p.s0_err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                                   ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                                   std::to_string(g0.sm_version);
                        cudaStreamSynchronize(g0.stream);
                        return;
                    } else if (ke != cudaSuccess) {
                        p.s0_ok = false;
                        p.s0_err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                        cudaStreamSynchronize(g0.stream);
                        return;
                    }
                }
                const std::vector<int> sids = {slot};
                const std::vector<int> roffs = {0};
                const std::vector<int> rcnts = {len0};
                const std::vector<int> spos = {pos0};
                if (!run_stage_blocks(0, g0.d_streams, sids, roffs, rcnts, len0, p.s0_stats, p.s0_err, &spos)) {
                    p.s0_ok = false;
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                const size_t sbytes = (size_t)len0 * (size_t)R * (size_t)H * sizeof(float);
                if (impl_->p2p_pair[1]) {
                    ce = cudaMemcpyPeerAsync(p.d_streams[b0], g1.dev_id, g0.d_streams, g0.dev_id, sbytes, g0.stream);
                } else if (g0.dev_id == g1.dev_id) {
                    ce = cudaMemcpyAsync(p.d_streams[b0], g0.d_streams, sbytes, cudaMemcpyDeviceToDevice, g0.stream);
                } else {
                    ce = cudaMemcpyAsync(p.h_bridge[b0], g0.d_streams, sbytes, cudaMemcpyDeviceToHost, g0.stream);
                }
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 handoff copy failed: ") + cudaGetErrorString(ce);
                    cudaStreamSynchronize(g0.stream);
                    return;
                }
                cudaEventRecord(p.ev_s0_t1, g0.stream);
                cudaEventRecord(p.ev_s0_done[b0], g0.stream);
                ce = cudaStreamSynchronize(g0.stream);
                if (ce != cudaSuccess) {
                    p.s0_ok = false;
                    p.s0_err = std::string("prefill stage0 sync failed: ") + cudaGetErrorString(ce);
                    return;
                }
                Impl::drain_pending_route_ids(g0, p.s0_stats);
                route_guard.dismiss();
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, p.ev_s0_t0, p.ev_s0_t1) == cudaSuccess) {
                    p.s0_last_ms = ms;
                }
            });
        }

        if (run_s1) {
            const int k1 = tick - 1;
            const int b1 = k1 & 1;
            const int off1 = p_off[(size_t)k1];
            const int len1 = p_len[(size_t)k1];
            const int pos1 = base_pos + off1;
            const bool is_last_piece = (k1 == n_pieces - 1);
            const bool want_logits = is_last_piece && (need_full_logits || out_greedy_id != nullptr);
            const bool want_argmax = is_last_piece && (out_greedy_id != nullptr) && !(need_full_logits && out_last_logits);

            ps.s1_ok = true;
            ps.s1_err.clear();
            ps.s1_stats.reset();
            ps.s1_last_ms = 0.0f;

            ps.w1.launch([this, slot, len1, pos1, b1, is_last_piece, want_logits, want_argmax, H, R]() {
                auto& p = impl_->pipe;
                auto& g0 = impl_->gpus[0];
                auto& g1 = impl_->gpus[1];
                Impl::ScopedPendingRouteGuard route_guard(&g1);
                cudaError_t ce = cudaSetDevice(g1.dev_id);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("prefill stage1 cudaSetDevice failed: ") + cudaGetErrorString(ce);
                    return;
                }
                const size_t sbytes = (size_t)len1 * (size_t)R * (size_t)H * sizeof(float);
                if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
                    ce = cudaMemcpyAsync(p.d_streams[b1], p.h_bridge[b1], sbytes, cudaMemcpyHostToDevice, g1.stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 bridge H2D failed: ") + cudaGetErrorString(ce);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                } else {
                    cudaStreamWaitEvent(g1.stream, p.ev_s0_done[b1], 0);
                }

                cudaEventRecord(p.ev_s1_t0, g1.stream);
                const std::vector<int> sids = {slot};
                const std::vector<int> roffs = {0};
                const std::vector<int> rcnts = {len1};
                const std::vector<int> spos = {pos1};
                if (!run_stage_blocks(1, p.d_streams[b1], sids, roffs, rcnts, len1, p.s1_stats, p.s1_err, &spos)) {
                    p.s1_ok = false;
                    cudaStreamSynchronize(g1.stream);
                    return;
                }

                if (is_last_piece) {
                    uint8_t* head_q8 = (len1 <= NC_KQUANT_GEMV_MAX_M && nc_qtype_is_kquant(g1.output_w.qtype)) ? g1.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(p.d_streams[b1], g1.d_readout_logit,
                                         g1.d_final_norm_w, g1.d_final_h,
                                         len1, H, R, cfg_.norm_eps, g1.stream, cfg_.is_gguf, head_q8);
                    const __nv_bfloat16* last_h = g1.d_final_h + (size_t)(len1 - 1) * H;
                    ce = cudaMemcpyAsync(impl_->slots[(size_t)slot].d_saved_last_h, last_h,
                                         (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 save_last_h failed: ") + cudaGetErrorString(ce);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                    if (want_logits) {
                        nc_linear_f32(g1.cublas, last_h, g1.output_w, g1.d_logits, 1,
                                      g1.d_fp8_deq, g1.stream, (len1 == 1) ? head_q8 : nullptr,
                                      g1.d_act_q8, g1.fp8_deq_elems);
                        if (want_argmax) {
                            nc_argmax_f32(g1.d_logits, cfg_.vocab_size, g1.d_argmax_id, g1.d_argmax_val, g1.stream);
                        }
                    }
                    cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("prefill stage1 readout launch error: ") + cudaGetErrorString(ke);
                        cudaStreamSynchronize(g1.stream);
                        return;
                    }
                }

                cudaEventRecord(p.ev_s1_t1, g1.stream);
                ce = cudaStreamSynchronize(g1.stream);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("prefill stage1 sync failed: ") + cudaGetErrorString(ce);
                    return;
                }
                Impl::drain_pending_route_ids(g1, p.s1_stats);
                route_guard.dismiss();
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, p.ev_s1_t0, p.ev_s1_t1) == cudaSuccess) {
                    p.s1_last_ms = ms;
                }
            });
        }

        // Stage piece tick+1 into the alternate pinned buffer while w0 and w1 execute piece tick.
        if (tick + 1 < n_pieces) {
            stage_piece(tick + 1);
        }

        if (run_s0) ps.w0.wait();
        if (run_s1) ps.w1.wait();

        if (run_s0) merge_stats(ps.s0_stats);
        if (run_s1) merge_stats(ps.s1_stats);
        if ((run_s0 && !ps.s0_ok) || (run_s1 && !ps.s1_ok)) {
            err = (run_s0 && !ps.s0_ok) ? ps.s0_err : ps.s1_err;
            fail_and_reset();
            return false;
        }
        if (run_s0) {
            ps.s0_ticks++;
            ps.s0_ms_sum += (double)ps.s0_last_ms;
        }
        if (run_s1) {
            ps.s1_ticks++;
            ps.s1_ms_sum += (double)ps.s1_last_ms;
        }
        if (run_s0 && run_s1) {
            ps.overlap_ticks++;
            ps.pf_overlap_ticks++;
        }
    }

    sl.cur_pos = base_pos + T;
    if (slot == 0) cur_pos_ = sl.cur_pos;
    for (int i = 0; i < T; ++i) {
        const int tk = token_ids ? token_ids[i] : -1;
        sl.active_tokens.push_back(tk);
        if (slot == 0) active_tokens_.push_back(tk);
    }
    if (slot >= 0 && slot < (int)ps.slot_half_stepped.size()) {
        ps.slot_half_stepped[(size_t)slot] = 0;
    }

    auto& g1 = impl_->gpus[1];
    if (nc_wants_gpu_filter(need_full_logits, out_filtered_cands, out_greedy_id, sample_temp, sample_min_p)) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        if (!nc_readout_gpu_filter_1row(g1.d_logits, g1.d_cand_max, g1.d_cand_cnt,
                                        g1.d_cand_val, g1.d_cand_id, g1.stream,
                                        cfg_.vocab_size, sample_temp, sample_min_p,
                                        out_last_logits, out_filtered_cands, err)) {
            return false;
        }
    } else if (need_full_logits && out_last_logits) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        out_last_logits->resize((size_t)cfg_.vocab_size);
        NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), g1.d_logits,
                                      (size_t)cfg_.vocab_size * sizeof(float),
                                      cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        if (out_greedy_id) {
            int best = 0;
            float bv = (*out_last_logits)[0];
            for (int i = 1; i < cfg_.vocab_size; ++i) {
                if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
            }
            *out_greedy_id = best;
        }
    } else if (out_greedy_id) {
        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, g1.d_argmax_id, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
    }
    return true;
}

bool NcEngine::pipeline_launch_stage0(const std::vector<NcBatchItem>& items, int buf, std::string& err) {
    if (!pipeline_active()) { err = "pipeline_launch_stage0: pipeline not active"; return false; }
    auto& ps = impl_->pipe;
    if (buf < 0 || buf > 1) { err = "pipeline_launch_stage0: invalid buf"; return false; }
    if (items.empty() || (int)items.size() > ps.max_rows) {
        err = "pipeline_launch_stage0: invalid item count " + std::to_string(items.size());
        return false;
    }

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int T_total = (int)items.size();
    std::vector<int> slot_ids;
    std::vector<int> row_offs;
    std::vector<int> row_cnts;
    slot_ids.reserve(items.size());
    row_offs.reserve(items.size());
    row_cnts.reserve(items.size());

    for (int i = 0; i < T_total; ++i) {
        const auto& it = items[(size_t)i];
        if (it.slot < 0 || it.slot >= (int)impl_->slots.size()) {
            err = "pipeline_launch_stage0: invalid slot " + std::to_string(it.slot);
            return false;
        }
        if (it.count != 1 || !it.token_ids) {
            err = "pipeline_launch_stage0: plain 1-token decode items required";
            return false;
        }
        const auto& sl = impl_->slots[(size_t)it.slot];
        if (sl.cur_pos + 1 > opts_.max_ctx) {
            err = "context overflow on slot " + std::to_string(it.slot) +
                  ": pos=" + std::to_string(sl.cur_pos) + " + T=1 > max_ctx=" + std::to_string(opts_.max_ctx);
            return false;
        }
        slot_ids.push_back(it.slot);
        row_offs.push_back(i);
        row_cnts.push_back(1);
    }

    // Ensure lazy host KV chunks for this group's slots (disjoint from any in-flight Stage 1 group)
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(items.size());
    }
    for (int i = 0; i < T_total; ++i) {
        const auto& it = items[(size_t)i];
        const auto& sl = impl_->slots[(size_t)it.slot];
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(it.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(it.slot, sl.cur_pos + 1, err)) {
            for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
                impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
            }
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
    }

    impl_->sync_emb_stage();
    impl_->sync_streams_bridge();
    for (int i = 0; i < T_total; ++i) {
        const auto& it = items[(size_t)i];
        auto& sl = impl_->slots[(size_t)it.slot];
        sl.prefix_kv.on_trunk_write(sl.cur_pos, it.token_ids, 1, sl.checkpoints);
        uint16_t* dst = impl_->h_emb_stage[0] + (size_t)i * H;
        impl_->stage_token_embeddings(it.token_ids, 1, H, cfg_.vocab_size, dst);
    }

    ps.s0_slot_ids = slot_ids;
    for (int s : slot_ids) {
        if (s >= 0 && s < (int)ps.slot_half_stepped.size()) ps.slot_half_stepped[(size_t)s] = 1;
    }
    ps.s0_ok = true;
    ps.s0_err.clear();
    ps.s0_stats.reset();
    ps.s0_last_ms = 0.0f;
    ps.s0_launched = true;

    ps.w0.launch([this, slot_ids = std::move(slot_ids), row_offs = std::move(row_offs),
                  row_cnts = std::move(row_cnts), T_total, buf, H, R]() {
        auto& p = impl_->pipe;
        auto& g0 = impl_->gpus[0];
        auto& g1 = impl_->gpus[1];
        Impl::ScopedPendingRouteGuard route_guard(&g0);
        cudaError_t ce = cudaSetDevice(g0.dev_id);
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return;
        }
        cudaEventRecord(p.ev_s0_t0, g0.stream);
        ce = cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage[0],
                             (size_t)T_total * (size_t)H * 2u, cudaMemcpyHostToDevice, g0.stream);
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 emb H2D failed: ") + cudaGetErrorString(ce);
            return;
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, T_total, H, R, g0.stream);
        if (!run_stage_blocks(0, g0.d_streams, slot_ids, row_offs, row_cnts, T_total, p.s0_stats, p.s0_err)) {
            p.s0_ok = false;
            cudaStreamSynchronize(g0.stream);  // ensure h_emb_stage H2D finishes before coordinator reuses it
            return;
        }
        const size_t sbytes = (size_t)T_total * (size_t)R * (size_t)H * sizeof(float);
        if (impl_->p2p_pair[1]) {
            ce = cudaMemcpyPeerAsync(p.d_streams[buf], g1.dev_id, g0.d_streams, g0.dev_id, sbytes, g0.stream);
        } else if (g0.dev_id == g1.dev_id) {
            ce = cudaMemcpyAsync(p.d_streams[buf], g0.d_streams, sbytes, cudaMemcpyDeviceToDevice, g0.stream);
        } else {
            ce = cudaMemcpyAsync(p.h_bridge[buf], g0.d_streams, sbytes, cudaMemcpyDeviceToHost, g0.stream);
        }
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 handoff copy failed: ") + cudaGetErrorString(ce);
            cudaStreamSynchronize(g0.stream);
            return;
        }
        cudaEventRecord(p.ev_s0_t1, g0.stream);
        cudaEventRecord(p.ev_s0_done[buf], g0.stream);
        ce = cudaStreamSynchronize(g0.stream);
        if (ce != cudaSuccess) {
            p.s0_ok = false;
            p.s0_err = std::string("stage0 sync failed: ") + cudaGetErrorString(ce);
            return;
        }
        Impl::drain_pending_route_ids(g0, p.s0_stats);
        route_guard.dismiss();
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, p.ev_s0_t0, p.ev_s0_t1) == cudaSuccess) {
            p.s0_last_ms = ms;
        }
    });
    return true;
}

bool NcEngine::pipeline_launch_stage1(const std::vector<NcBatchItem>& items, int buf, std::string& err) {
    if (!pipeline_active()) { err = "pipeline_launch_stage1: pipeline not active"; return false; }
    auto& ps = impl_->pipe;
    auto reset_half_stepped_items = [&]() {
        if (ps.s0_launched || ps.s1_launched) return;
        for (const auto& it : items) {
            if (it.slot >= 0 && it.slot < (int)ps.slot_half_stepped.size() && ps.slot_half_stepped[(size_t)it.slot]) {
                auto& sl = impl_->slots[(size_t)it.slot];
                sl.prefix_kv.kv_tokens.clear();
                sl.prefix_kv.mtp_kv_tokens.clear();
                sl.checkpoints.clear();
                reset_slot(it.slot);
            }
        }
    };
    if (buf < 0 || buf > 1) {
        reset_half_stepped_items();
        err = "pipeline_launch_stage1: invalid buf";
        return false;
    }
    if (items.empty() || (int)items.size() > ps.max_rows) {
        reset_half_stepped_items();
        err = "pipeline_launch_stage1: invalid item count " + std::to_string(items.size());
        return false;
    }
    ps.sync_pending_d2h(buf);  // ensure prior D2H from d_logits[buf]/h_logits[buf] finished before reuse

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int V = cfg_.vocab_size;
    const int T_total = (int)items.size();

    const bool gpu_filter_on = nc_gpu_filter_enabled();

    Impl::PipeGroupMeta meta;
    meta.buf = buf;
    meta.slot_ids.reserve(items.size());
    meta.tok_ids.reserve(items.size());
    meta.logit_row_of_item.assign(items.size(), -1);
    meta.argmax_row_of_item.assign(items.size(), -1);
    meta.filt_row_of_item.assign(items.size(), -1);
    meta.d_logit_row_of_item.assign(items.size(), -1);

    std::vector<int> row_offs(items.size());
    std::vector<int> row_cnts(items.size(), 1);
    std::vector<int> req_item_idx;
    std::vector<int> req_full_row;
    std::vector<int> req_am_row;
    std::vector<int> req_filt_row;
    std::vector<float> req_filt_temp;
    std::vector<float> req_filt_min_p;
    req_item_idx.reserve(items.size());
    req_full_row.reserve(items.size());
    req_am_row.reserve(items.size());
    req_filt_row.reserve(items.size());
    req_filt_temp.reserve(items.size());
    req_filt_min_p.reserve(items.size());

    for (int i = 0; i < T_total; ++i) {
        const auto& it = items[(size_t)i];
        meta.slot_ids.push_back(it.slot);
        meta.tok_ids.push_back(it.token_ids ? it.token_ids[0] : -1);
        row_offs[(size_t)i] = i;
        const bool use_filt = gpu_filter_on && it.need_full_logits && it.out_filtered_cands && !it.out_greedy_id &&
                              it.sample_temp > 0.0f && it.sample_min_p > 0.0f && it.sample_min_p < 1.0f;
        if (use_filt) {
            meta.d_logit_row_of_item[(size_t)i] = (int)req_item_idx.size();
            meta.filt_row_of_item[(size_t)i] = meta.n_filt;
            req_item_idx.push_back(i);
            req_full_row.push_back(-1);
            req_am_row.push_back(-1);
            req_filt_row.push_back(meta.n_filt);
            req_filt_temp.push_back(it.sample_temp);
            req_filt_min_p.push_back(it.sample_min_p);
            meta.n_filt++;
        } else if (it.need_full_logits && it.out_last_logits) {
            meta.d_logit_row_of_item[(size_t)i] = (int)req_item_idx.size();
            meta.logit_row_of_item[(size_t)i] = meta.n_full_logits;
            req_item_idx.push_back(i);
            req_full_row.push_back(meta.n_full_logits);
            req_am_row.push_back(-1);
            req_filt_row.push_back(-1);
            req_filt_temp.push_back(0.0f);
            req_filt_min_p.push_back(0.0f);
            meta.n_full_logits++;
        } else if (it.out_greedy_id) {
            meta.d_logit_row_of_item[(size_t)i] = (int)req_item_idx.size();
            meta.argmax_row_of_item[(size_t)i] = meta.n_argmax;
            req_item_idx.push_back(i);
            req_full_row.push_back(-1);
            req_am_row.push_back(meta.n_argmax);
            req_filt_row.push_back(-1);
            req_filt_temp.push_back(0.0f);
            req_filt_min_p.push_back(0.0f);
            meta.n_argmax++;
        }
    }

    ps.s1_meta = meta;
    ps.s1_ok = true;
    ps.s1_err.clear();
    ps.s1_stats.reset();
    ps.s1_last_ms = 0.0f;
    ps.s1_launched = true;

    const std::vector<int> slot_ids = meta.slot_ids;
    const int n_full = meta.n_full_logits;
    const int n_am = meta.n_argmax;
    const int n_filt = meta.n_filt;

    ps.w1.launch([this, slot_ids = std::move(slot_ids), row_offs = std::move(row_offs),
                  row_cnts = std::move(row_cnts), req_item_idx = std::move(req_item_idx),
                  req_full_row = std::move(req_full_row), req_am_row = std::move(req_am_row),
                  req_filt_row = std::move(req_filt_row), req_filt_temp = std::move(req_filt_temp),
                  req_filt_min_p = std::move(req_filt_min_p),
                  T_total, buf, H, R, V, n_full, n_am, n_filt]() {
        auto& p = impl_->pipe;
        auto& g0 = impl_->gpus[0];
        auto& g1 = impl_->gpus[1];
        Impl::ScopedPendingRouteGuard route_guard(&g1);
        cudaError_t ce = cudaSetDevice(g1.dev_id);
        if (ce != cudaSuccess) {
            p.s1_ok = false;
            p.s1_err = std::string("stage1 cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return;
        }
        const size_t sbytes = (size_t)T_total * (size_t)R * (size_t)H * sizeof(float);
        if (!impl_->p2p_pair[1] && g0.dev_id != g1.dev_id) {
            ce = cudaMemcpyAsync(p.d_streams[buf], p.h_bridge[buf], sbytes, cudaMemcpyHostToDevice, g1.stream);
            if (ce != cudaSuccess) {
                p.s1_ok = false;
                p.s1_err = std::string("stage1 bridge H2D failed: ") + cudaGetErrorString(ce);
                return;
            }
        } else {
            cudaStreamWaitEvent(g1.stream, p.ev_s0_done[buf], 0);
        }

        cudaEventRecord(p.ev_s1_t0, g1.stream);
        if (!run_stage_blocks(1, p.d_streams[buf], slot_ids, row_offs, row_cnts, T_total, p.s1_stats, p.s1_err)) {
            p.s1_ok = false;
            return;
        }

        nc_wide_read_rmsnorm(p.d_streams[buf], g1.d_readout_logit,
                             g1.d_final_norm_w, g1.d_final_h,
                             T_total, H, R, cfg_.norm_eps, g1.stream, cfg_.is_gguf, nullptr);

        if (impl_->drafter_configured) {
            for (int i = 0; i < T_total; ++i) {
                auto& sl = impl_->slots[(size_t)slot_ids[(size_t)i]];
                const __nv_bfloat16* last_h = g1.d_final_h + (size_t)i * H;
                cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
            }
        }

        const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
        const int n_req = (int)req_item_idx.size();
        if (n_req > 0) {
            for (int j = 0; j < n_req; ++j) {
                const int src_row = req_item_idx[(size_t)j];
                cudaMemcpyAsync(g1.d_normed + (size_t)j * H, g1.d_final_h + (size_t)src_row * H,
                                (size_t)H * 2u, cudaMemcpyDeviceToDevice, g1.stream);
            }
            nc_linear_f32(g1.cublas, g1.d_normed, g1.output_w, p.d_logits[buf], n_req,
                          g1.d_fp8_deq, g1.stream, nullptr, g1.d_act_q8, g1.fp8_deq_elems);

            for (int j = 0; j < n_req; ++j) {
                if (req_am_row[(size_t)j] >= 0) {
                    const int am = req_am_row[(size_t)j];
                    nc_argmax_f32(p.d_logits[buf] + (size_t)j * V, V,
                                  p.d_argmax_id[buf] + am, p.d_argmax_val[buf] + am, g1.stream);
                } else if (req_filt_row[(size_t)j] >= 0) {
                    const int fr = req_filt_row[(size_t)j];
                    nc_filter_logits_f32(p.d_logits[buf] + (size_t)j * V, V,
                                         req_filt_temp[(size_t)j], req_filt_min_p[(size_t)j],
                                         p.d_cand_max[buf] + (size_t)fr * Impl::PipeState::kPipeArgmaxPad,
                                         p.d_cand_cnt[buf] + fr,
                                         p.d_cand_val[buf] + (size_t)fr * Impl::PipeState::kPipeMaxCand,
                                         p.d_cand_id[buf] + (size_t)fr * cand_id_stride,
                                         Impl::PipeState::kPipeMaxCand, g1.stream);
                }
            }
        }
        cudaEventRecord(p.ev_s1_t1, g1.stream);

        if (n_full > 0 || n_am > 0 || n_filt > 0) {
            cudaEventRecord(p.ev_s1_logits[buf], g1.stream);
            cudaStreamWaitEvent(g1.copy_stream, p.ev_s1_logits[buf], 0);
            for (int j = 0; j < n_req; ++j) {
                if (req_full_row[(size_t)j] >= 0) {
                    const int fl = req_full_row[(size_t)j];
                    ce = cudaMemcpyAsync(p.h_logits[buf] + (size_t)fl * V,
                                         p.d_logits[buf] + (size_t)j * V,
                                         (size_t)V * sizeof(float),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                    if (ce != cudaSuccess) {
                        p.s1_ok = false;
                        p.s1_err = std::string("stage1 logits D2H failed: ") + cudaGetErrorString(ce);
                        return;
                    }
                }
            }
            if (n_am > 0) {
                ce = cudaMemcpyAsync(p.h_argmax_id[buf], p.d_argmax_id[buf],
                                     (size_t)n_am * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, g1.copy_stream);
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("stage1 argmax D2H failed: ") + cudaGetErrorString(ce);
                    return;
                }
            }
            if (n_filt > 0) {
                ce = cudaMemcpyAsync(p.h_cand_cnt[buf], p.d_cand_cnt[buf],
                                     (size_t)n_filt * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, g1.copy_stream);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(p.h_cand_val[buf], p.d_cand_val[buf],
                                         (size_t)n_filt * Impl::PipeState::kPipeMaxCand * sizeof(float),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                }
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(p.h_cand_id[buf], p.d_cand_id[buf],
                                         (size_t)n_filt * cand_id_stride * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, g1.copy_stream);
                }
                if (ce != cudaSuccess) {
                    p.s1_ok = false;
                    p.s1_err = std::string("stage1 cand D2H failed: ") + cudaGetErrorString(ce);
                    return;
                }
            }
            cudaEventRecord(p.ev_d2h_done[buf], g1.copy_stream);
        }

        ce = cudaStreamSynchronize(g1.stream);
        if (ce != cudaSuccess) {
            p.s1_ok = false;
            p.s1_err = std::string("stage1 sync failed: ") + cudaGetErrorString(ce);
            return;
        }
        Impl::drain_pending_route_ids(g1, p.s1_stats);
        route_guard.dismiss();
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, p.ev_s1_t0, p.ev_s1_t1) == cudaSuccess) {
            p.s1_last_ms = ms;
        }
    });
    return true;
}

void NcEngine::pipeline_wait_stages(bool& s0_ok, std::string& s0_err, bool& s1_ok, std::string& s1_err) {
    auto& ps = impl_->pipe;
    const bool had_s0 = ps.s0_launched;
    const bool had_s1 = ps.s1_launched;
    if (had_s0) ps.w0.wait();
    if (had_s1) ps.w1.wait();

    auto merge_stats = [&](const NcStats& d) {
        stats_.total_expert_lookups += d.total_expert_lookups;
        stats_.vram_expert_hits     += d.vram_expert_hits;
        stats_.peer_expert_hits     += d.peer_expert_hits;
        stats_.cpu_expert_misses    += d.cpu_expert_misses;
        stats_.pcie_cold_experts    += d.pcie_cold_experts;
        stats_.lru_promotions       += d.lru_promotions;
        stats_.inline_promotions    += d.inline_promotions;
        stats_.gpu_route_layers     += d.gpu_route_layers;
        stats_.expert_stream_layers += d.expert_stream_layers;
    };

    auto invalidate_and_reset_slot = [&](int s) {
        if (s < 0 || s >= (int)impl_->slots.size()) return;
        auto& sl = impl_->slots[(size_t)s];
        sl.prefix_kv.kv_tokens.clear();
        sl.prefix_kv.mtp_kv_tokens.clear();
        sl.checkpoints.clear();
        reset_slot(s);
    };

    s0_ok = true;
    s0_err.clear();
    if (had_s0) {
        s0_ok = ps.s0_ok;
        s0_err = ps.s0_err;
        merge_stats(ps.s0_stats);
        if (s0_ok) {
            ps.s0_ticks++;
            ps.s0_ms_sum += (double)ps.s0_last_ms;
        } else {
            for (int s : ps.s0_slot_ids) invalidate_and_reset_slot(s);
        }
    }

    s1_ok = true;
    s1_err.clear();
    if (had_s1) {
        s1_ok = ps.s1_ok;
        s1_err = ps.s1_err;
        merge_stats(ps.s1_stats);
        if (s1_ok) {
            ps.s1_ticks++;
            ps.s1_ms_sum += (double)ps.s1_last_ms;
            for (size_t i = 0; i < ps.s1_meta.slot_ids.size(); ++i) {
                const int s = ps.s1_meta.slot_ids[i];
                const int tk = ps.s1_meta.tok_ids[i];
                auto& sl = impl_->slots[(size_t)s];
                sl.cur_pos += 1;
                sl.active_tokens.push_back(tk);
                if (s >= 0 && s < (int)ps.slot_half_stepped.size()) {
                    ps.slot_half_stepped[(size_t)s] = 0;
                }
                if (s == 0) {
                    cur_pos_ = sl.cur_pos;
                    active_tokens_.push_back(tk);
                }
            }
            const int b = ps.s1_meta.buf;
            ps.d2h_meta[b] = ps.s1_meta;
            ps.d2h_meta[b].d2h_pending = (ps.s1_meta.n_full_logits > 0 || ps.s1_meta.n_argmax > 0 || ps.s1_meta.n_filt > 0);
        } else {
            auto& g1 = impl_->gpus[1];
            cudaSetDevice(g1.dev_id);
            cudaStreamSynchronize(g1.copy_stream);
            for (int s : ps.s1_meta.slot_ids) invalidate_and_reset_slot(s);
        }
    }
    if (had_s0 && had_s1 && s0_ok && s1_ok) {
        ps.overlap_ticks++;
    }
    ps.s0_slot_ids.clear();
    ps.s0_launched = false;
    ps.s1_launched = false;
}

bool NcEngine::pipeline_collect_logits(const std::vector<NcBatchItem>& items, int buf, std::string& err) {
    if (!pipeline_active() || buf < 0 || buf > 1) {
        err = "pipeline_collect_logits: invalid state";
        return false;
    }
    auto& ps = impl_->pipe;
    auto& dm = ps.d2h_meta[buf];
    if (dm.d2h_pending) {
        cudaError_t ce = cudaEventSynchronize(ps.ev_d2h_done[buf]);
        dm.d2h_pending = false;
        if (ce != cudaSuccess) {
            err = std::string("pipeline_collect_logits D2H sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const int V = cfg_.vocab_size;
    const size_t cand_id_stride = (size_t)(Impl::PipeState::kPipeMaxCand + Impl::PipeState::kPipeArgmaxPad);
    bool dev1_set = false;
    auto& g1 = impl_->gpus[1];
    for (size_t i = 0; i < items.size() && i < dm.logit_row_of_item.size(); ++i) {
        const auto& it = items[i];
        const int fl = dm.logit_row_of_item[i];
        const int am = dm.argmax_row_of_item[i];
        const int fr = (i < dm.filt_row_of_item.size()) ? dm.filt_row_of_item[i] : -1;
        if (fr >= 0 && it.out_filtered_cands) {
            const int32_t cnt = ps.h_cand_cnt[buf][fr];
            if (cnt > 0 && cnt <= Impl::PipeState::kPipeMaxCand) {
                const float* vals = ps.h_cand_val[buf] + (size_t)fr * Impl::PipeState::kPipeMaxCand;
                const int32_t* ids = ps.h_cand_id[buf] + (size_t)fr * cand_id_stride;
                it.out_filtered_cands->resize((size_t)cnt);
                for (int k = 0; k < cnt; ++k) {
                    (*it.out_filtered_cands)[(size_t)k] = {vals[k], (int)ids[k]};
                }
                if (it.out_last_logits) it.out_last_logits->clear();
            } else {
                // Overflow / NaN / +inf / empty fallback: copy full logits row via dedicated non-blocking stream into pinned h_logits.
                it.out_filtered_cands->clear();
                if (it.out_last_logits) {
                    const int d_row = dm.d_logit_row_of_item[i];
                    if (!dev1_set) {
                        NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
                        dev1_set = true;
                    }
                    float* h_dst = ps.h_logits[buf] + (size_t)(dm.n_full_logits + fr) * V;
                    cudaError_t ce = cudaMemcpyAsync(h_dst,
                                                     ps.d_logits[buf] + (size_t)d_row * V,
                                                     (size_t)V * sizeof(float),
                                                     cudaMemcpyDeviceToHost, ps.fallback_copy_stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(ps.fallback_copy_stream);
                    if (ce != cudaSuccess) {
                        err = std::string("pipeline_collect_logits overflow fallback D2H failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    it.out_last_logits->assign(h_dst, h_dst + V);
                }
            }
        } else if (fl >= 0 && it.need_full_logits && it.out_last_logits) {
            if (it.out_filtered_cands) it.out_filtered_cands->clear();
            const float* src = ps.h_logits[buf] + (size_t)fl * V;
            it.out_last_logits->assign(src, src + V);
            if (it.out_greedy_id) {
                int best = 0;
                float bv = src[0];
                for (int v = 1; v < V; ++v) {
                    if (src[v] > bv) { bv = src[v]; best = v; }
                }
                *it.out_greedy_id = best;
            }
        } else if (am >= 0 && !it.need_full_logits && it.out_greedy_id) {
            *it.out_greedy_id = ps.h_argmax_id[buf][am];
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               NcEmitFilter* filter) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, filter);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, filter);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter) {
    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    auto& sl = impl_->slots[0];
    out_tokens.clear();
    if (filter) filter->replaced = false;
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - sl.cur_pos - 1))); // history holds up to 1 + 5 = 6 positions
    const bool have_lookup = (sl.suffix_drafter && opts_.lookup_min_match > 0 &&
                              nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(sl.mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++sl.mtp_cooldown >= 16) {
                sl.mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(filter ? (*filter)(nxt) : nxt);
        route_guard.dismiss();
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = sl.cur_pos;
    const int saved_mtp_pos = sl.mtp_pos;

    std::vector<int> draft_ids;
    std::vector<NcSamplingDist> draft_dists;
    const bool use_draft_sample = (sp != nullptr && sp->temp > 0.0f && opts_.mtp_draft_sampling_enabled());
    const NcSamplingParams draft_sp = opts_.mtp_draft_sampling_params();
    int mtp_steps_run = 0;
    bool used_lookup = false;
    if (have_lookup) {
        Impl::sync_suffix_and_append(sl, sl.active_tokens, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        int32_t lbuf[5] = {};
        const int ln = sl.suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(filter ? (*filter)(nxt) : nxt);
            route_guard.dismiss();
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped_slot(sl, need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        if (!impl_->ensure_kv_host_pinned_slot(0, need_mtp_kv, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        if (use_draft_sample) draft_dists.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = sl.d_saved_last_h;
        const bool use_draft_head = !gl.h_draft_vocab.empty();
        const NcLinearWeight& draft_w = use_draft_head ? gl.draft_output_w : gl.output_w;
        const int draft_V = use_draft_head ? gl.draft_output_w.N : cfg_.vocab_size;

        for (int d = 0; d < req_depth; ++d) {
            if (sl.mtp_pos >= opts_.max_ctx) break;
            impl_->run_mtp_step_slot(sl, gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            ++mtp_steps_run;
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, draft_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            const bool check_p_min = (opts_.mtp_draft_p_min > 0.0f && d >= opts_.mtp_draft_n_min);
            if (use_draft_sample) {
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    float prob = 0.0f;
                    NC_CUDA_CHECK(cudaMemcpyAsync(&prob, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    if (prob < opts_.mtp_draft_p_min) break;
                }
                std::vector<float>& drow = impl_->h_spec_logits;
                drow.resize((size_t)draft_V);
                NC_CUDA_CHECK(cudaMemcpyAsync(drow.data(), gl.d_logits, (size_t)draft_V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                NcSamplingDist q;
                nc_sampling_dist(drow.data(), draft_V, draft_sp, q);
                int pred = nc_sample_dist(q, *rng);
                if (use_draft_head) {
                    if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                        err = "MTP draft head: sampled index " + std::to_string(pred) + " outside the " +
                              std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                        return false;
                    }
                    pred = gl.h_draft_vocab[(size_t)pred];
                    for (int& id : q.ids) id = gl.h_draft_vocab[(size_t)id];
                }
                draft_ids.push_back(pred);
                draft_dists.push_back(std::move(q));
                cur_tok = pred;
            } else {
                int pred = 0;
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    float prob = 0.0f;
                    NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(&prob, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    if (prob < opts_.mtp_draft_p_min) break;
                } else {
                    nc_argmax_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                    NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                }
                if (use_draft_head) {
                    if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                        err = "MTP draft head: argmax index " + std::to_string(pred) + " outside the " +
                              std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                        return false;
                    }
                    pred = gl.h_draft_vocab[(size_t)pred];
                }
                draft_ids.push_back(pred);
                cur_tok = pred;
            }
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, sl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();
    // Pin before switching the MTP head off below, so a failure here leaves m.loaded as it was.
    const int need_verify_host = std::min(opts_.max_ctx, std::max(saved_pos, saved_mtp_pos) + Vlen);
    if (!impl_->ensure_kv_host_pinned_slot(0, need_verify_host, err)) return false;
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen <= NC_KQUANT_GEMV_MAX_M (depth <= 5 => Vlen <= 6) verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= NC_KQUANT_GEMV_MAX_M && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int32_t> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        impl_->drain_all_pending_route_ids(stats_);

        accepted = nc_greedy_verify_drafts(draft_ids, target_ids.data(), out_tokens, filter);
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, use_draft_sample ? &draft_dists : nullptr, V, *sp, target_logits, *rng, out_tokens, filter);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
        impl_->drain_all_pending_route_ids(stats_);
    }

    if (used_lookup) {
        if (!(filter && filter->replaced)) sl.suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        // Tokens written by the filter say nothing about the drafter.
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty() && !(filter && filter->replaced)) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            sl.mtp_accept_ema = 0.80 * sl.mtp_accept_ema + 0.20 * step_acc;
            if (sl.mtp_accept_ema >= 0.65) {
                sl.mtp_eff_depth = depth;
            } else if (sl.mtp_accept_ema >= 0.45) {
                sl.mtp_eff_depth = std::min(depth, 2);
            } else if (sl.mtp_accept_ema >= 0.25) {
                sl.mtp_eff_depth = 1;
            } else {
                sl.mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (sl.d_rb_desc[(size_t)gi] == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                sl.d_rb_desc[(size_t)gi] = d_tmp;
                sl.n_rb_desc[(size_t)gi] = (int)descs.size();
                sl.rb_max_bytes[(size_t)gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(sl.d_rb_desc[(size_t)gi], sl.n_rb_desc[(size_t)gi], accepted, sl.rb_max_bytes[(size_t)gi], g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        sl.cur_pos = saved_pos + accepted + 1;
        sl.active_tokens.resize((size_t)sl.cur_pos);
        cur_pos_ = sl.cur_pos;
        active_tokens_.resize((size_t)cur_pos_);
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, sl.cur_pos, g.stream);
            if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, sl.cur_pos, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && sl.mtp_pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - sl.mtp_pos);
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                              opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos + accepted + 1;
                if (sl.mtp_pos < prev_mtp_pos) {
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }
        cudaMemcpyAsync(sl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && sl.mtp_pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - sl.mtp_pos);
                impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                          opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else if (accepted > 0) {
            const int prev_mtp_pos = sl.mtp_pos;
            sl.mtp_pos = saved_mtp_pos + accepted;
            if (sl.mtp_pos < prev_mtp_pos) {
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                    NC_CUDA_CHECK(cudaGetLastError());
                }
            }
            if (sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step_slot(sl, gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                         gl.d_mtp_x, false, 0, stats_);
            }
        } else if (mtp_steps_run > 0) {
            // Step 0 already wrote last_token into sl.mtp_cache at saved_mtp_pos; keep sl.mtp_pos = saved_mtp_pos + 1.
            const int prev_mtp_pos = sl.mtp_pos;
            sl.mtp_pos = saved_mtp_pos + 1;
            if (sl.mtp_pos < prev_mtp_pos) {
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                    NC_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }
    if (!gl.pending_route_ids.empty()) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        Impl::drain_pending_route_ids(gl, stats_);
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::step_mtp_batch(std::vector<NcMtpBatchSlot>& batch, std::string& err) {
    if (batch.empty()) return true;
    if (batch.size() == 1 && opts_.max_slots == 1 && batch[0].slot == 0) {
        const uint64_t prev_drafted = stats_.mtp_drafted + stats_.lookup_drafted;
        const uint64_t prev_accepted = stats_.mtp_accepted + stats_.lookup_accepted;
        batch[0].drafted = 0;
        batch[0].accepted = 0;
        if (!step_mtp_impl(batch[0].last_token, batch[0].depth, batch[0].sp, batch[0].rng, batch[0].out_tokens, err,
                           batch[0].filter)) {
            return false;
        }
        batch[0].drafted = (int)((stats_.mtp_drafted + stats_.lookup_drafted) - prev_drafted);
        batch[0].accepted = (int)((stats_.mtp_accepted + stats_.lookup_accepted) - prev_accepted);
        return true;
    }

    Impl::ScopedPendingRouteGuard route_guard(impl_.get());
    const size_t B = batch.size();
    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    std::vector<int> saved_pos(B, 0);
    std::vector<int> saved_mtp_pos(B, 0);
    std::vector<int> req_depth(B, 0);
    std::vector<int> eff_cap_depth(B, 0);
    std::vector<bool> used_lookup(B, false);
    std::vector<std::vector<int>> draft_ids(B);
    std::vector<std::vector<NcSamplingDist>> draft_dists(B);
    std::vector<bool> slot_stopped(B, false);
    std::vector<int> mtp_steps_run(B, 0);

    // Cap per-slot verify window so total tokens across all B slots fit in one forward pass (<= max_chunk)
    const int per_slot_chunk_cap = std::max(0, (opts_.max_chunk / std::max<int>(1, (int)B)) - 1);

    // Phase 1a: per-slot prompt-lookup drafting and adaptive depth computation
    int max_mtp_req = 0;
    std::vector<Impl::KvPinSnapshot> kv_pin_snaps;
    if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
        kv_pin_snaps.reserve(B);
    }
    auto rollback_kv_pins = [&]() {
        for (size_t j = kv_pin_snaps.size(); j > 0; --j) {
            impl_->restore_kv_host_pinned_slot(kv_pin_snaps[j - 1]);
        }
    };
    for (size_t i = 0; i < B; ++i) {
        auto& item = batch[i];
        item.out_tokens.clear();
        if (item.filter) item.filter->replaced = false;
        item.drafted = 0;
        item.accepted = 0;
        if (item.slot < 0 || item.slot >= (int)impl_->slots.size()) {
            rollback_kv_pins();
            err = "step_mtp_batch: invalid slot " + std::to_string(item.slot);
            return false;
        }
        auto& sl = impl_->slots[(size_t)item.slot];
        saved_pos[i] = sl.cur_pos;
        saved_mtp_pos[i] = sl.mtp_pos;

        int d = std::min(item.depth, std::min(5, std::max(0, opts_.max_ctx - sl.cur_pos - 1)));
        d = std::min(d, per_slot_chunk_cap);
        d = nc_max_verify_drafts(d, opts_.max_chunk);
        eff_cap_depth[i] = d;

        int rd = d;
        if (opts_.mtp_adaptive && impl_->mtp.loaded && d > 1) {
            rd = std::clamp(sl.mtp_eff_depth, 0, d);
            if (rd == 0) {
                if (++sl.mtp_cooldown >= 16) {
                    sl.mtp_cooldown = 0;
                    rd = 1;
                }
            }
        }
        req_depth[i] = rd;

        const bool have_lookup = (sl.suffix_drafter && opts_.lookup_min_match > 0 &&
                                  per_slot_chunk_cap >= 1 &&
                                  nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
        if (have_lookup) {
            Impl::sync_suffix_and_append(sl, sl.active_tokens, item.last_token);
            const int max_l = std::clamp(std::min(per_slot_chunk_cap,
                                                  nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk)), 1, 5);
            int32_t lbuf[5] = {};
            const int ln = sl.suffix_drafter->propose(max_l, lbuf);
            const int min_accept_len = (impl_->mtp.loaded && d >= 2) ? 2 : 1;
            if (ln >= min_accept_len && saved_pos[i] + 1 + ln < opts_.max_ctx) {
                draft_ids[i].reserve((size_t)ln);
                for (int k = 0; k < ln; ++k) draft_ids[i].push_back((int)lbuf[k]);
                used_lookup[i] = true;
            }
        }
        const int max_vlen = 1 + (used_lookup[i] ? (int)draft_ids[i].size() : req_depth[i]);
        const int need_host_rows = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + max_vlen);
        Impl::KvPinSnapshot snap;
        if (impl_->eff_kv_resident_lazy && impl_->eff_kv_resident > 0) {
            snap = impl_->snapshot_kv_host_pinned_slot(item.slot);
        }
        if (!impl_->ensure_kv_host_pinned_slot(item.slot, need_host_rows, err)) {
            rollback_kv_pins();
            return false;
        }
        if (snap.slot_idx >= 0) kv_pin_snaps.push_back(std::move(snap));
        if (!used_lookup[i] && impl_->mtp.loaded && req_depth[i] > 0) {
            const int need_mtp_kv = std::min(opts_.max_ctx, std::max(sl.cur_pos, sl.mtp_pos) + req_depth[i] + 1);
            if (!impl_->ensure_kv_mapped_slot(sl, need_mtp_kv, cfg_, opts_, stats_, err)) {
                rollback_kv_pins();
                return false;
            }
            max_mtp_req = std::max(max_mtp_req, req_depth[i]);
        }
    }

    // Phase 1b: Batched MTP drafting across all active slots that need MTP proposals
    if (impl_->mtp.loaded && max_mtp_req > 0) {
        std::vector<int> cur_tok(B);
        std::vector<const __nv_bfloat16*> cur_h(B, nullptr);
        const bool draft_sampling_cfg = opts_.mtp_draft_sampling_enabled();
        const NcSamplingParams draft_sp = opts_.mtp_draft_sampling_params();
        for (size_t i = 0; i < B; ++i) {
            cur_tok[i] = batch[i].last_token;
            cur_h[i] = impl_->slots[(size_t)batch[i].slot].d_saved_last_h;
        }
        for (int step = 0; step < max_mtp_req; ++step) {
            std::vector<size_t> active_idx;
            std::vector<int> d_slots;
            std::vector<int> d_toks;
            std::vector<const __nv_bfloat16*> d_hs;
            for (size_t i = 0; i < B; ++i) {
                auto& sl = impl_->slots[(size_t)batch[i].slot];
                if (!used_lookup[i] && !slot_stopped[i] && step < req_depth[i] && sl.mtp_pos < opts_.max_ctx) {
                    active_idx.push_back(i);
                    d_slots.push_back(batch[i].slot);
                    d_toks.push_back(cur_tok[i]);
                    d_hs.push_back(cur_h[i]);
                }
            }
            if (active_idx.empty()) break;
            const int M = (int)active_idx.size();
            impl_->run_mtp_draft_multi(gl, cfg_, d_slots, d_toks, d_hs, gl.d_final_h,
                                       opts_.shortcut_overlap, opts_.promote_thresh, stats_, step > 0);
            for (size_t i : active_idx) mtp_steps_run[i]++;
            const bool use_draft_head = !gl.h_draft_vocab.empty();
            const NcLinearWeight& draft_w = use_draft_head ? gl.draft_output_w : gl.output_w;
            const int draft_V = use_draft_head ? gl.draft_output_w.N : V;
            nc_linear_f32(gl.cublas, gl.d_final_h, draft_w, gl.d_logits, M,
                          gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            const bool check_p_min = (opts_.mtp_draft_p_min > 0.0f && step >= opts_.mtp_draft_n_min);
            bool any_argmax_id = false;
            for (int j = 0; j < M; ++j) {
                const size_t i = active_idx[(size_t)j];
                const bool slot_sample = draft_sampling_cfg && batch[i].sp != nullptr && batch[i].sp->temp > 0.0f;
                if (check_p_min) {
                    nc_argmax_prob_f32(gl.d_logits + (size_t)j * draft_V, draft_V,
                                       gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_argmax_id = true;
                } else if (!slot_sample) {
                    nc_argmax_f32(gl.d_logits + (size_t)j * draft_V, draft_V,
                                  gl.d_argmax_id + j, gl.d_argmax_val + j, gl.stream);
                    any_argmax_id = true;
                }
            }
            std::vector<int32_t> preds((size_t)M, 0);
            std::vector<float> probs((size_t)M, 1.0f);
            if (any_argmax_id) {
                NC_CUDA_CHECK(cudaMemcpyAsync(preds.data(), gl.d_argmax_id, (size_t)M * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            if (check_p_min) {
                NC_CUDA_CHECK(cudaMemcpyAsync(probs.data(), gl.d_argmax_val, (size_t)M * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
            }
            if (any_argmax_id || check_p_min) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            for (int j = 0; j < M; ++j) {
                const size_t i = active_idx[(size_t)j];
                if (check_p_min && probs[(size_t)j] < opts_.mtp_draft_p_min) {
                    slot_stopped[i] = true;
                    continue;
                }
                const bool slot_sample = draft_sampling_cfg && batch[i].sp != nullptr && batch[i].sp->temp > 0.0f;
                int32_t pred = 0;
                if (slot_sample) {
                    std::vector<float>& drow = impl_->h_spec_logits;
                    drow.resize((size_t)draft_V);
                    NC_CUDA_CHECK(cudaMemcpyAsync(drow.data(), gl.d_logits + (size_t)j * draft_V,
                                                  (size_t)draft_V * sizeof(float),
                                                  cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    NcSamplingDist q;
                    nc_sampling_dist(drow.data(), draft_V, draft_sp, q);
                    pred = nc_sample_dist(q, *batch[i].rng);
                    if (use_draft_head) {
                        if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                            err = "MTP draft head: sampled index " + std::to_string(pred) + " outside the " +
                                  std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                            return false;
                        }
                        pred = gl.h_draft_vocab[(size_t)pred];
                        for (int& id : q.ids) id = gl.h_draft_vocab[(size_t)id];
                    }
                    draft_dists[i].push_back(std::move(q));
                } else {
                    pred = preds[(size_t)j];
                    if (use_draft_head) {
                        if (pred < 0 || (size_t)pred >= gl.h_draft_vocab.size()) {
                            err = "MTP draft head: argmax index " + std::to_string(pred) + " outside the " +
                                  std::to_string(gl.h_draft_vocab.size()) + "-token draft vocabulary";
                            return false;
                        }
                        pred = gl.h_draft_vocab[(size_t)pred];
                    }
                }
                draft_ids[i].push_back(pred);
                cur_tok[i] = pred;
                cur_h[i] = gl.d_final_h + (size_t)j * H;
            }
        }
    }

    // Save pre-verify d_saved_last_h for any slot using lookup or plain 1-token decode with MTP loaded
    if (impl_->mtp.loaded && gl.d_mtp_prev_h != nullptr) {
        for (size_t i = 0; i < B; ++i) {
            if (used_lookup[i] || (draft_ids[i].empty() && mtp_steps_run[i] == 0 && saved_pos[i] > 0)) {
                auto& sl = impl_->slots[(size_t)batch[i].slot];
                cudaMemcpyAsync(gl.d_mtp_prev_h + (size_t)batch[i].slot * H,
                                sl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
            }
        }
    }

    // Phase 2: SINGLE batched trunk verify pass over all active slots' [last_token, drafts...]
    std::vector<std::vector<int>> verify_in(B);
    std::vector<NcBatchItem> verify_items(B);
    std::vector<int> row_offs(B, 0);
    int V_total = 0;
    for (size_t i = 0; i < B; ++i) {
        verify_in[i].reserve(1 + draft_ids[i].size());
        verify_in[i].push_back(batch[i].last_token);
        for (int d : draft_ids[i]) verify_in[i].push_back(d);
        row_offs[i] = V_total;
        V_total += (int)verify_in[i].size();

        verify_items[i].slot = batch[i].slot;
        verify_items[i].token_ids = verify_in[i].data();
        verify_items[i].count = (int)verify_in[i].size();
        verify_items[i].need_full_logits = false;
        verify_items[i].out_greedy_id = nullptr;
    }

    impl_->record_gdp_hist = true;
    impl_->defer_final_sync = true;
    bool ok = forward_batch_impl(verify_items, /*suppress_mtp_catchup=*/true, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    if (!ok) return false;

    // Phase 3: Batched lm_head + per-slot greedy or speculative-sampling verification
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    std::vector<int> accepted(B, 0);
    const int cap = std::max(1, gl.logits_cap);

    size_t si = 0;
    while (si < B) {
        // Pack as many consecutive slots' verify windows as fit in gl.logits_cap
        size_t sj = si;
        int slice_rows = 0;
        while (sj < B && slice_rows + (int)verify_in[sj].size() <= cap) {
            slice_rows += (int)verify_in[sj].size();
            ++sj;
        }
        const int slice_start_row = row_offs[si];
        // forward_batch_impl never populates gl.d_act_q8 for d_final_h, and earlier slices overwrite it
        // via the chunked GEMV fallback, so pass A_act_img = nullptr to quantize this slice cleanly.
        nc_linear_f32(gl.cublas, gl.d_final_h + (size_t)slice_start_row * H, gl.output_w,
                      gl.d_logits, slice_rows, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        // Queue GPU argmax for all greedy slots in [si, sj)
        bool any_greedy = false;
        for (size_t i = si; i < sj; ++i) {
            if (batch[i].sp == nullptr) {
                const int local_off = row_offs[i] - slice_start_row;
                const int vlen = (int)verify_in[i].size();
                for (int r = 0; r < vlen; ++r) {
                    nc_argmax_f32(gl.d_logits + (size_t)(local_off + r) * V, V,
                                  gl.d_argmax_id + (local_off + r), gl.d_argmax_val + (local_off + r), gl.stream);
                }
                any_greedy = true;
            }
        }
        std::vector<int32_t> slice_argmax;
        if (any_greedy) {
            slice_argmax.resize((size_t)slice_rows);
            NC_CUDA_CHECK(cudaMemcpyAsync(slice_argmax.data(), gl.d_argmax_id,
                                          (size_t)slice_rows * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }

        for (size_t i = si; i < sj; ++i) {
            const int local_off = row_offs[i] - slice_start_row;
            if (batch[i].sp == nullptr) {
                accepted[i] = nc_greedy_verify_drafts(draft_ids[i], slice_argmax.data() + local_off,
                                                      batch[i].out_tokens, batch[i].filter);
            } else {
                std::vector<float>& row = impl_->h_spec_logits;
                row.resize((size_t)V);
                std::string copy_err;
                auto target_logits = [&](int r) -> const float* {
                    cudaError_t ce = cudaMemcpyAsync(row.data(),
                                                     gl.d_logits + (size_t)(local_off + r) * V,
                                                     (size_t)V * sizeof(float),
                                                     cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
                    if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
                    return row.data();
                };
                int acc = nc_spec_verify_drafts(draft_ids[i], !draft_dists[i].empty() ? &draft_dists[i] : nullptr,
                                                V, *batch[i].sp, target_logits, *batch[i].rng, batch[i].out_tokens,
                                                batch[i].filter);
                if (acc < 0) {
                    err = "step_mtp_batch speculative sampling logits copy failed: " + copy_err;
                    return false;
                }
                accepted[i] = acc;
            }
        }
        impl_->drain_all_pending_route_ids(stats_);
        si = sj;
    }

    // Phase 4: Per-slot stats, adaptive depth, zero-replay GDP rollback, KVarN rewind, and MTP KV catchup
    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    for (size_t i = 0; i < B; ++i) {
        auto& sl = impl_->slots[(size_t)batch[i].slot];
        batch[i].drafted = (int)draft_ids[i].size();
        batch[i].accepted = accepted[i];
        if (!draft_ids[i].empty()) {
            if (used_lookup[i]) {
                if (!(batch[i].filter && batch[i].filter->replaced))
                    sl.suffix_drafter->observe((int)draft_ids[i].size(), accepted[i]);
                stats_.lookup_drafted += (uint64_t)draft_ids[i].size();
                stats_.lookup_accepted += (uint64_t)accepted[i];
                stats_.lookup_steps += 1;
            } else {
                stats_.mtp_drafted += (uint64_t)draft_ids[i].size();
                stats_.mtp_accepted += (uint64_t)accepted[i];
                stats_.mtp_steps += 1;
                if (opts_.mtp_adaptive && eff_cap_depth[i] > 1 && !(batch[i].filter && batch[i].filter->replaced)) {
                    const double step_acc = (double)accepted[i] / (double)draft_ids[i].size();
                    sl.mtp_accept_ema = 0.80 * sl.mtp_accept_ema + 0.20 * step_acc;
                    if (sl.mtp_accept_ema >= 0.65) {
                        sl.mtp_eff_depth = eff_cap_depth[i];
                    } else if (sl.mtp_accept_ema >= 0.45) {
                        sl.mtp_eff_depth = std::min(eff_cap_depth[i], 2);
                    } else if (sl.mtp_accept_ema >= 0.25) {
                        sl.mtp_eff_depth = 1;
                    } else {
                        sl.mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
                    }
                }
            }
        } else if (!used_lookup[i] && mtp_steps_run[i] > 0) {
            stats_.mtp_steps += 1;
        }

        if (accepted[i] < (int)draft_ids[i].size()) {
            for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (sl.d_rb_desc[(size_t)gi] == nullptr) {
                    std::vector<NcRollbackDesc> descs;
                    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                        const auto& bw = impl_->blocks[(size_t)b];
                        if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                        auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                        descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                        descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                        descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                        descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                    }
                    if (descs.empty()) continue;
                    NcRollbackDesc* d_tmp = nullptr;
                    cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                    if (de == cudaSuccess)
                        de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                    if (de != cudaSuccess) {
                        if (d_tmp) cudaFree(d_tmp);
                        err = std::string("step_mtp_batch rollback descriptors: ") + cudaGetErrorString(de);
                        return false;
                    }
                    sl.d_rb_desc[(size_t)gi] = d_tmp;
                    sl.n_rb_desc[(size_t)gi] = (int)descs.size();
                    sl.rb_max_bytes[(size_t)gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                }
                nc_rollback_copy(sl.d_rb_desc[(size_t)gi], sl.n_rb_desc[(size_t)gi],
                                 accepted[i], sl.rb_max_bytes[(size_t)gi], g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }

            sl.cur_pos = saved_pos[i] + accepted[i] + 1;
            sl.active_tokens.resize((size_t)sl.cur_pos);
            if (batch[i].slot == 0) {
                cur_pos_ = sl.cur_pos;
                active_tokens_ = sl.active_tokens;
            }
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
                auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                if (!nc_kv_is_kvarn(dc.kv_type) && dc.idx_kv_type != NcIdxKvType::KVARN5) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (nc_kv_is_kvarn(dc.kv_type)) nc_kvarn_rewind(dc.kvarn, sl.cur_pos, g.stream);
                if (dc.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(dc.idx_kvarn5, sl.cur_pos, g.stream);
                NC_CUDA_CHECK(cudaGetLastError());
            }
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            if (impl_->mtp.loaded) {
                if (used_lookup[i] && gl.d_mtp_prev_h != nullptr) {
                    const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                    if (sl.mtp_pos < opts_.max_ctx) {
                        impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                                 opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    }
                    if (accepted[i] > 0 && sl.mtp_pos < opts_.max_ctx) {
                        const int catchup = std::min(accepted[i], opts_.max_ctx - sl.mtp_pos);
                        impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids[i].data(),
                                                  gl.d_final_h + (size_t)row_offs[i] * H, catchup, nullptr,
                                                  opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                    }
                } else if (!used_lookup[i]) {
                    const int prev_mtp_pos = sl.mtp_pos;
                    sl.mtp_pos = saved_mtp_pos[i] + accepted[i] + 1;
                    if (sl.mtp_pos < prev_mtp_pos) {
                        if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                        if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                        if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                            NC_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
            cudaMemcpyAsync(sl.d_saved_last_h,
                            gl.d_final_h + (size_t)(row_offs[i] + accepted[i]) * H,
                            (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        } else if (impl_->mtp.loaded) {
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            if (used_lookup[i] && gl.d_mtp_prev_h != nullptr) {
                const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                if (sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted[i] > 0 && sl.mtp_pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted[i], opts_.max_ctx - sl.mtp_pos);
                    impl_->run_mtp_batch_slot(sl, gl, cfg_, draft_ids[i].data(),
                                              gl.d_final_h + (size_t)row_offs[i] * H, catchup, nullptr,
                                              opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else if (!draft_ids[i].empty()) {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos[i] + accepted[i];
                if (sl.mtp_pos < prev_mtp_pos) {
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
                if (sl.mtp_pos < opts_.max_ctx && accepted[i] > 0) {
                    impl_->run_mtp_step_slot(sl, gl, cfg_, draft_ids[i].back(),
                                             gl.d_final_h + (size_t)(row_offs[i] + accepted[i] - 1) * H,
                                             gl.d_mtp_x, false, 0, stats_);
                }
            } else if (mtp_steps_run[i] > 0) {
                const int prev_mtp_pos = sl.mtp_pos;
                sl.mtp_pos = saved_mtp_pos[i] + 1;
                if (sl.mtp_pos < prev_mtp_pos) {
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type)) nc_kvarn_rewind(sl.mtp_cache.kvarn, sl.mtp_pos, gl.stream);
                    if (sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) nc_idx_kvarn5_rewind(sl.mtp_cache.idx_kvarn5, sl.mtp_pos, gl.stream);
                    if (nc_kv_is_kvarn(sl.mtp_cache.kv_type) || sl.mtp_cache.idx_kv_type == NcIdxKvType::KVARN5) {
                        NC_CUDA_CHECK(cudaGetLastError());
                    }
                }
            } else if (saved_pos[i] > 0 && sl.mtp_pos < opts_.max_ctx && gl.d_mtp_prev_h != nullptr) {
                // Plain 1-token decode inside a mixed MTP batch: keep this slot's MTP cache aligned
                const __nv_bfloat16* prev_h = gl.d_mtp_prev_h + (size_t)batch[i].slot * H;
                impl_->run_mtp_step_slot(sl, gl, cfg_, batch[i].last_token, prev_h, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        }
    }
    if (!gl.pending_route_ids.empty()) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        Impl::drain_pending_route_ids(gl, stats_);
    }
    route_guard.dismiss();
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.probe_image_bytes(raw, raw_len, out_tokens, err);
}

bool NcEngine::encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                                  int& out_tokens, std::string& err, bool* out_bad_input) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_bytes(raw, raw_len, out_bf16, out_tokens, err, out_bad_input);
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
