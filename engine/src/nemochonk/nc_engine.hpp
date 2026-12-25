// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"
#include "nc_slot_router.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Multi-projection K-quant GEMV for T == 1 (passes small table by value; CUDA-graph safe, 0 extra VRAM).
bool nc_kquant_multi_t1_qtype_ok(NcQuantType qt) noexcept;
// Creates the codebook texture on the current device if this card uses it; must run outside CUDA graph capture.
void nc_tq_warm_tex(cudaStream_t stream) noexcept;
void nc_kquant_linear_multi_t1(int n_entries,
                               const NcQuantType* qtypes,
                               const uint8_t* const* ws,
                               __nv_bfloat16* const* cs,
                               const int* ns,
                               const uint8_t* act_img,
                               int K, cudaStream_t stream);

// Fused wide-stream write + next wide-stream read + RMSNorm (bit-identical to nc_wide_write + nc_wide_read_rmsnorm).
void nc_wide_write_read_rmsnorm(float* streams,
                                const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param,
                                const float* d_ret_param,
                                float max_forget,
                                const float* d_read_param,
                                const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int H, int R, float eps,
                                cudaStream_t stream, bool prebaked,
                                uint8_t* out_act_q8 = nullptr);

// Fused T == 1 MoE router top-k + device-side task table builder (bit-identical to nc_moe_router_topk + nc_moe_route_t1_tasks).
void nc_moe_router_topk_t1_tasks(const float* router_logits,
                                 const float* router_biases,
                                 int32_t* topk_ids,
                                 float* topk_weights,
                                 const uint8_t* const* d_exp_w1_ptrs,
                                 const uint8_t* const* d_exp_w2_ptrs,
                                 int E, int K, float routed_scale,
                                 bool bias_in_score_space,
                                 const uint8_t** out_w1_ptrs,
                                 const uint8_t** out_w2_ptrs,
                                 int32_t* out_tok_idx,
                                 float* out_weights,
                                 cudaStream_t stream);

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_slots = 1;                  // --parallel / --slots: parallel conversation slots (1..8, default 1)
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay coalesced decode / verify
                                        // segments (T <= 6) and T == 1 MoE expert launches as CUDA graphs
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    std::string mtp_draft_vocab_path;   // --mtp-draft-vocab FILE: optional int32 LE shortlist for MTP draft head
    float mtp_draft_p_min = 0.0f;       // --mtp-draft-p-min P: stop drafting when draft softmax prob < P (0 = off)
    int mtp_draft_n_min = 0;            // --mtp-draft-n-min N: minimum draft tokens kept before p-min cutoff applies
    float mtp_draft_temp = 0.0f;        // --mtp-draft-temp T: opt-in draft sampling temperature (0 = argmax drafts)
    int mtp_draft_top_k = 0;            // --mtp-draft-top-k K: opt-in draft sampling top-k (0 = off)
    float mtp_draft_top_p = 1.0f;       // --mtp-draft-top-p P: opt-in draft sampling top-p (1.0 = off)
    float mtp_draft_min_p = 0.0f;       // --mtp-draft-min-p P: opt-in draft sampling min-p (0 = off)

    bool mtp_draft_sampling_enabled() const {
        return mtp_draft_temp > 0.0f || mtp_draft_top_k > 0 ||
               (mtp_draft_top_p > 0.0f && mtp_draft_top_p < 1.0f) ||
               (mtp_draft_min_p > 0.0f && mtp_draft_min_p < 1.0f);
    }
    NcSamplingParams mtp_draft_sampling_params() const {
        NcSamplingParams dsp;
        dsp.temp = (mtp_draft_temp > 0.0f) ? mtp_draft_temp : 1.0f;
        dsp.top_p = mtp_draft_top_p;
        dsp.min_p = mtp_draft_min_p;
        dsp.top_k = mtp_draft_top_k;
        return dsp;
    }
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    bool pipeline = false;              // --pipeline 0|1: two-stage 2-GPU decode pipeline (default 0)
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    int kv_resident = 0;                // --kv-resident N: VRAM resident rows per DSA layer per slot (0 = off)
    bool kv_resident_lazy = true;       // --kv-resident-lazy 0|1: reserve VA at load, pin host chunks per slot on demand (Linux)
    int kv_resident_chunk = 4096;       // --kv-resident-chunk N: rows per lazily pinned host chunk (page-aligned)
    bool kv_resident_stats = false;     // --kv-resident-stats: print per-layer/slot resident KV stats to stderr
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0 | kvarn5 | kvarn65 | kvarn56)
    NcIdxKvType idx_kv_type = NcIdxKvType::BF16; // --kv-idx: DSA indexer K cache format (bf16 | q8 | kvarn5)
    std::vector<NcKvType> kv_type_layers;        // --kv-layers CSV: optional per-DSA-layer K/V override (MTP last)
    std::vector<NcIdxKvType> idx_kv_type_layers; // --kv-idx-layers CSV: optional per-DSA-layer indexer K override (MTP last)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t pcie_cold_experts = 0;  // part of the misses: experts uploaded from RAM and computed on the GPU
    uint64_t lru_promotions = 0;
    uint64_t inline_promotions = 0;  // part of both counters above: uploaded once, straight into its resident slot
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    uint64_t gpu_route_layers = 0;
    uint64_t expert_stream_layers = 0;
    uint64_t cuda_graph_captures = 0;
    uint64_t cuda_graph_replays = 0;
    uint64_t cuda_graph_failures = 0;  // segments that could not be captured and run without a graph

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = pcie_cold_experts = lru_promotions = inline_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        gpu_route_layers = 0;
        expert_stream_layers = 0;
        cuda_graph_captures = 0;
        cuda_graph_replays = 0;
        cuda_graph_failures = 0;
    }
};

struct NcKvResidentLayerStats {
    int dsa_idx = -1;       // 0..num_dsa_layers-1, or -1 for MTP DSA layer
    bool is_mtp = false;
    uint64_t rows_selected = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_copied = 0;
    uint64_t calls = 0;
    uint32_t overflow_count = 0;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_bytes = 0;
    uint64_t prefill_scratch_calls = 0;
};

struct NcKvResidentStats {
    int slot = 0;
    int resident_rows = 0;
    bool active = false;
    bool lazy = false;
    int chunk_rows = 0;
    uint64_t rows_selected = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes_copied = 0;
    uint64_t calls = 0;
    uint32_t overflow_count = 0;
    uint64_t prefill_scratch_rows = 0;
    uint64_t prefill_scratch_bytes = 0;
    uint64_t prefill_scratch_calls = 0;
    uint64_t pinned_bytes = 0;          // currently pinned host bytes for this slot (all DSA + MTP layers)
    uint64_t reserved_bytes = 0;        // reserved host bytes for this slot (all DSA + MTP layers)
    uint64_t total_pinned_bytes = 0;    // currently pinned host bytes across all slots
    uint64_t total_reserved_bytes = 0;  // reserved host bytes across all slots
    std::vector<NcKvResidentLayerStats> layers;
};

inline void nc_print_kv_resident_stats(const NcKvResidentStats& ks, const char* prefix = "[nc]") {
    if (!ks.active) return;
    const double hit_pct = ks.rows_selected > 0
        ? (100.0 * (double)ks.hits / (double)ks.rows_selected) : 0.0;
    const double mib = (double)ks.bytes_copied / (1024.0 * 1024.0);
    const double pin_mib = (double)ks.pinned_bytes / (1024.0 * 1024.0);
    const double res_mib = (double)ks.reserved_bytes / (1024.0 * 1024.0);
    const double tot_pin_mib = (double)ks.total_pinned_bytes / (1024.0 * 1024.0);
    const double tot_res_mib = (double)ks.total_reserved_bytes / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "%s kv-resident slot=%d pool=%d | total: selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B) calls=%llu | prefill-scratch: rows=%llu (%.2f MiB, calls=%llu) | host pinned=%.2f/%.2f MiB (all=%.2f/%.2f MiB)\n",
                 prefix, ks.slot, ks.resident_rows,
                 (unsigned long long)ks.rows_selected, (unsigned long long)ks.hits, hit_pct,
                 (unsigned long long)ks.misses, mib, (unsigned long long)ks.bytes_copied,
                 (unsigned long long)ks.calls,
                 (unsigned long long)ks.prefill_scratch_rows,
                 (double)ks.prefill_scratch_bytes / (1024.0 * 1024.0),
                 (unsigned long long)ks.prefill_scratch_calls,
                 pin_mib, res_mib, tot_pin_mib, tot_res_mib);
    for (const auto& l : ks.layers) {
        const double l_pct = l.rows_selected > 0
            ? (100.0 * (double)l.hits / (double)l.rows_selected) : 0.0;
        if (l.is_mtp) {
            std::fprintf(stderr,
                         "%s   slot=%d layer=mtp  : selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B)\n",
                         prefix, ks.slot,
                         (unsigned long long)l.rows_selected, (unsigned long long)l.hits, l_pct,
                         (unsigned long long)l.misses, (double)l.bytes_copied / (1024.0 * 1024.0),
                         (unsigned long long)l.bytes_copied);
        } else {
            std::fprintf(stderr,
                         "%s   slot=%d layer=dsa%02d: selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B)\n",
                         prefix, ks.slot, l.dsa_idx,
                         (unsigned long long)l.rows_selected, (unsigned long long)l.hits, l_pct,
                         (unsigned long long)l.misses, (double)l.bytes_copied / (1024.0 * 1024.0),
                         (unsigned long long)l.bytes_copied);
        }
    }
    std::fflush(stderr);
}

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    std::vector<int> vram_slots_min_per_moe;
    std::vector<int> vram_slots_max_per_moe;
    std::vector<int> vram_slots_per_layer;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
    int max_slots = 1;
    double slot_kv_state_mib = 0.0;     // per-slot KV + indexer + GDP + MTP state footprint
    double slot_idx_cache_mib = 0.0;    // per-slot indexer K cache VRAM footprint (all DSA + MTP layers)
    double total_idx_cache_gib = 0.0;   // total indexer K cache VRAM footprint across all slots (GiB)
    int kv_resident_rows = 0;           // active VRAM resident rows per DSA layer (0 = off / fits in N)
    bool kv_resident_lazy = false;      // true when lazy per-slot host pinning is active
    int kv_resident_chunk = 0;          // active lazy host chunk size in rows (0 when eager)
    double kv_host_ram_gib = 0.0;       // reserved (or eagerly pinned) host RAM GiB for --kv-resident (all slots)
    double kv_host_pinned_gib = 0.0;    // host RAM GiB pinned at load (0.0 when lazy, == kv_host_ram_gib when eager)
    double kv_prefill_scratch_mib = 0.0; // total per-GPU VRAM prefill KV scratch MiB (0 if off or skipped)
    int kv_prefill_scratch_rows = 0;     // min allocated prefill scratch rows across GPUs with DSA layers (0 if off/skipped)
};


// NcPrefixKvTracker is defined in nc_slot_router.hpp (CUDA-free header).

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

// One slot's contribution to a batched forward pass (decode token, MTP verify window, or interleaved prefill chunk).
struct NcBatchItem {
    int slot = 0;
    const int* token_ids = nullptr;       // [count] or nullptr when emb_bf16 is provided
    const uint16_t* emb_bf16 = nullptr;   // [count * config().dim] or nullptr when token_ids is provided
    int count = 0;                        // >= 1
    bool need_full_logits = false;        // if true, populate out_last_logits for the last token of this item
    std::vector<float>* out_last_logits = nullptr;
    int* out_greedy_id = nullptr;         // if non-null, GPU argmax token ID for the last token of this item
    float sample_temp = 0.0f;             // >0 with sample_min_p in (0,1) enables GPU candidate filter in pipeline
    float sample_min_p = 0.0f;
    std::vector<std::pair<float, int>>* out_filtered_cands = nullptr; // populated on GPU-filter hit; empty -> use out_last_logits
};

// One slot's inputs/outputs for a batched MTP / prompt-lookup speculative step.
struct NcMtpBatchSlot {
    int slot = 0;
    int last_token = 0;
    int depth = 3;
    const NcSamplingParams* sp = nullptr; // nullptr = exact greedy verification; non-null = speculative sampling
    std::mt19937_64* rng = nullptr;       // required when sp != nullptr
    std::vector<int> out_tokens;          // accepted draft tokens + bonus/corrected token
    int drafted = 0;                      // number of draft tokens kept for this slot in this step
    int accepted = 0;                     // number of draft tokens accepted for this slot in this step
    NcEmitFilter* filter = nullptr;       // optional: may replace each emitted token
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();
    // Writes the hot-expert profile (--expert-profile); min_gap_s > 0 skips the write when the last one is more recent.
    void save_expert_profile(double min_gap_s = 0.0);

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Teacher-forced prefill over token_ids[0..T-1] using the exact same chunking as forward_tokens,
    // computing FP32 logits for positions [score_begin, score_end) and calling cb(pos, logits, vocab_size).
    bool forward_tokens_scored(const int* token_ids, int T,
                               int score_begin, int score_end,
                               const std::function<bool(int pos, const float* logits, int vocab_size)>& cb,
                               std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    // Optional `token_ids` (length T, negative picture hash IDs <= -2) tags positions for KV prefix reuse.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err,
                                 const int* token_ids = nullptr);

    bool has_mmproj() const;
    bool probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens, std::string& err) const;
    bool encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                            int& out_tokens, std::string& err, bool* out_bad_input = nullptr) const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                         NcEmitFilter* filter = nullptr);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter = nullptr);

    // ---- Parallel batch-slot API (--parallel / --slots N) ----
    int num_slots() const { return opts_.max_slots; }
    int slot_pos(int slot) const;
    const std::vector<int>& slot_tokens(int slot) const;
    std::vector<std::vector<int>> slot_checkpoint_tokens(int slot) const;
    void reset_slot(int slot);
    bool save_prefix_checkpoint_slot(int slot);
    int reuse_prefix_slot(int slot, const int* token_ids, int prompt_len, std::string& err);
    bool rewind_slot(int slot, int target_pos, std::string& err);

    bool forward_tokens_slot(int slot, const int* token_ids, int T,
                             bool need_full_logits,
                             std::vector<float>* out_last_logits,
                             int* out_greedy_id,
                             std::string& err);

    bool forward_and_sample_slot(int slot, const int* token_ids, int T,
                                 float temp, float top_p, float min_p, int top_k,
                                 uint64_t rng_seed, int* out_id, std::string& err);

    bool forward_embeddings_bf16_slot(int slot, const uint16_t* emb_bf16, int T,
                                      bool need_full_logits,
                                      std::vector<float>* out_last_logits,
                                      int* out_greedy_id,
                                      std::string& err,
                                      const int* token_ids = nullptr);

    // Run ONE forward pass over all active slots in `items` (dense weights, LM head, and shared routed
    // experts are read once per step; DSA attention, indexer top-k, and GDP recurrence run per slot).
    bool forward_batch(const std::vector<NcBatchItem>& items, std::string& err);

    // Batched speculative decode (MTP and/or per-slot SuffixDrafter) across active slots in one verify pass.
    bool step_mtp_batch(std::vector<NcMtpBatchSlot>& batch, std::string& err);

    // ---- Two-stage 2-GPU decode pipeline (--pipeline 1) ----
    // Active only when --pipeline 1 is set and all static requirements hold (2 GPU stages, no --elastic,
    // no MTP/lookup drafting, no peer offload, all MoE experts in VRAM).
    bool pipeline_active() const;
    int pipeline_max_rows() const;
    int pipeline_prefill_piece() const;
    // Asked before each further piece of a pipelined prompt read. When it returns true the read ends early: the call
    // still succeeds, slot_pos() tells how many tokens were read, and logits or sampled ids of that call are void.
    // Empty = never.
    void set_prefill_yield(std::function<bool()> fn);
    uint64_t pipeline_prefill_overlap_ticks() const;
    void pipeline_note_fallback_once(const char* reason);
    void pipeline_inject_stage_error_once(int stage);  // test hook: fail stage 0 or 1 after running blocks

    // Stage 0 (GPU0, blocks 0..split-1 + handoff to GPU1) for 1-token plain decode items into handoff buffer `buf` (0 or 1).
    // Validates, pins lazy host KV, stages embeddings on the caller thread, then launches Stage 0 on stage0 worker.
    bool pipeline_launch_stage0(const std::vector<NcBatchItem>& items, int buf, std::string& err);

    // Stage 1 (GPU1, blocks split..N-1 + readout + lm_head + async D2H) for `items` previously run through Stage 0 into `buf`.
    // Launches Stage 1 on stage1 worker and returns immediately so caller can overlap CPU sampling of the prior group.
    bool pipeline_launch_stage1(const std::vector<NcBatchItem>& items, int buf, std::string& err);

    // Waits for any launched Stage 0 and/or Stage 1 workers, merges stats, and advances sl.cur_pos for a succeeded Stage 1.
    void pipeline_wait_stages(bool& s0_ok, std::string& s0_err, bool& s1_ok, std::string& s1_err);

    // Waits for the async D2H of Stage 1 buffer `buf` and populates `items` outputs (out_last_logits / out_greedy_id).
    bool pipeline_collect_logits(const std::vector<NcBatchItem>& items, int buf, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    NcKvResidentStats kv_resident_stats(int slot = 0) const;
    void reset_kv_resident_stats(int slot = 0);
    bool debug_poison_kv_vram_pool(int slot, uint8_t byte_val, std::string& err);
    bool debug_count_resident_rows(int slot, int pos_begin, int pos_end, int* out_count, std::string& err) const;
    uint64_t debug_kv_pinned_bytes(int slot) const;
    int debug_slot_mtp_pos(int slot) const;  // -1 for a bad slot
    void debug_set_kv_register_fail_pos(int slot, int fail_pos, int fail_layer = -1);
    void debug_set_expert_stream_delay_ms(int delay_ms);
    void debug_set_streams_in_delay_ms(int delay_ms);
    // Test-only cold-expert prefill streaming hook: fault_mask bits: 1=reuse buffer early,
    // 2=compute before copy done, 4=drop last round, 8=force legacy 2-buffer path.
    void debug_set_cold_stream_test_mode(int copy_delay_ms, int fault_mask);
    int  debug_cold_ring_capacity_experts() const;
    bool debug_quantize_output_head_q8_0(std::string& err);
    bool debug_quantize_all_q8_0(std::string& err);
    bool debug_evict_moe_expert(int block_idx, int expert_id, std::string& err);
    bool debug_moe_layer_counters(int block_idx,
                                  std::vector<uint64_t>* profile_hits,
                                  std::vector<uint32_t>* expert_hits,
                                  std::vector<uint64_t>* slot_last_use) const;
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }
    const NcEngineOpts& options() const { return opts_; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err, NcEmitFilter* filter);
    bool forward_input_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err,
                            int score_begin = 0,
                            int score_end = 0,
                            const std::function<bool(int pos, const float* logits, int vocab_size)>& logits_cb = {},
                            float sample_temp = 0.0f,
                            float sample_min_p = 0.0f,
                            std::vector<std::pair<float, int>>* out_filtered_cands = nullptr);
    bool forward_batch_impl(const std::vector<NcBatchItem>& items,
                            bool suppress_mtp_catchup,
                            std::string& err);
    bool forward_input_pipelined(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err,
                                 float sample_temp = 0.0f,
                                 float sample_min_p = 0.0f,
                                 std::vector<std::pair<float, int>>* out_filtered_cands = nullptr);
    bool run_stage_blocks(int gi, float* d_streams_buf,
                          const std::vector<int>& slot_ids,
                          const std::vector<int>& row_offs,
                          const std::vector<int>& row_cnts,
                          int T_total, NcStats& stage_stats, std::string& err,
                          const std::vector<int>* pos_override = nullptr);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end,
                               int id_tool_results_end = -1) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos || (id_tool_results_end >= 0 && tok == id_tool_results_end)) {
            return i + 1;
        }
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

// Divide VRAM expert places across MoE layers on one GPU by each layer's own share
// (count / max(1, layer_total)). Keeps every layer in [min(min_slots, num_experts), num_experts]
// whenever total_budget_bytes covers the floor, never exceeds total_budget_bytes, handles
// varying expert_bytes and layers with no counts, and gives equal places for equal counts.
inline std::vector<int> nc_plan_moe_layer_slots(
    int num_experts,
    const std::vector<size_t>& expert_bytes,
    const std::vector<const uint64_t*>& layer_counts,
    size_t total_budget_bytes,
    int min_slots = 128) {
    const int n_layers = (int)expert_bytes.size();
    if (n_layers <= 0) return {};
    if (num_experts <= 0) return std::vector<int>((size_t)n_layers, 0);

    uint64_t sum_eb = 0;
    for (size_t eb : expert_bytes) sum_eb += (uint64_t)eb;
    if (sum_eb == 0) return std::vector<int>((size_t)n_layers, num_experts);

    const int equal_slots = (int)std::min<uint64_t>((uint64_t)num_experts, (uint64_t)total_budget_bytes / sum_eb);
    const int floor_slots = std::clamp(min_slots, 0, num_experts);
    if (equal_slots >= num_experts) return std::vector<int>((size_t)n_layers, num_experts);
    if (floor_slots > equal_slots) return std::vector<int>((size_t)n_layers, equal_slots);

    std::vector<int> slots((size_t)n_layers, floor_slots);
    uint64_t used_bytes = (uint64_t)floor_slots * sum_eb;

    struct SlotCand {
        double share;
        int rank;
        int layer;
    };
    std::vector<SlotCand> cands;
    cands.reserve((size_t)n_layers * (size_t)(num_experts - floor_slots));
    std::vector<uint64_t> sorted_c((size_t)num_experts);

    for (int li = 0; li < n_layers; ++li) {
        const uint64_t* c = ((size_t)li < layer_counts.size()) ? layer_counts[(size_t)li] : nullptr;
        uint64_t layer_total = 0;
        if (c != nullptr) {
            for (int e = 0; e < num_experts; ++e) {
                sorted_c[(size_t)e] = c[e];
                layer_total += c[e];
            }
            std::sort(sorted_c.begin(), sorted_c.end(), std::greater<uint64_t>());
        } else {
            std::fill(sorted_c.begin(), sorted_c.end(), 0ULL);
        }
        // use per byte: a smaller expert with the same use is worth more
        const double inv_tot = (layer_total > 0 && expert_bytes[(size_t)li] > 0) ? (1.0 / ((double)layer_total * (double)expert_bytes[(size_t)li])) : 0.0;
        for (int r = floor_slots; r < num_experts; ++r) {
            cands.push_back({(double)sorted_c[(size_t)r] * inv_tot, r, li});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const SlotCand& a, const SlotCand& b) {
        if (a.share != b.share) return a.share > b.share;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.layer < b.layer;
    });

    for (const auto& cand : cands) {
        const size_t li = (size_t)cand.layer;
        const uint64_t eb = (uint64_t)expert_bytes[li];
        if (slots[li] < num_experts && used_bytes + eb <= (uint64_t)total_budget_bytes) {
            slots[li]++;
            used_bytes += eb;
        }
    }
    return slots;
}

}  // namespace strata::nemochonk
