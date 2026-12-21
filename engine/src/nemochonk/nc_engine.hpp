// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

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
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    std::string mtp_draft_vocab_path;   // --mtp-draft-vocab FILE: optional int32 LE shortlist for MTP draft head
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    int kv_resident = 0;                // --kv-resident N: VRAM resident rows per DSA layer per slot (0 = off)
    bool kv_resident_lazy = true;       // --kv-resident-lazy 0|1: reserve VA at load, pin host chunks per slot on demand (Linux)
    int kv_resident_chunk = 4096;       // --kv-resident-chunk N: rows per lazily pinned host chunk (page-aligned)
    bool kv_resident_stats = false;     // --kv-resident-stats: print per-layer/slot resident KV stats to stderr
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0 | kvarn5 | kvarn65 | kvarn56)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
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
                 "%s kv-resident slot=%d pool=%d | total: selected=%llu hits=%llu (%.1f%%) misses=%llu copied=%.2f MiB (%llu B) calls=%llu | host pinned=%.2f/%.2f MiB (all=%.2f/%.2f MiB)\n",
                 prefix, ks.slot, ks.resident_rows,
                 (unsigned long long)ks.rows_selected, (unsigned long long)ks.hits, hit_pct,
                 (unsigned long long)ks.misses, mib, (unsigned long long)ks.bytes_copied,
                 (unsigned long long)ks.calls, pin_mib, res_mib, tot_pin_mib, tot_res_mib);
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
    int kv_resident_rows = 0;           // active VRAM resident rows per DSA layer (0 = off / fits in N)
    bool kv_resident_lazy = false;      // true when lazy per-slot host pinning is active
    int kv_resident_chunk = 0;          // active lazy host chunk size in rows (0 when eager)
    double kv_host_ram_gib = 0.0;       // reserved (or eagerly pinned) host RAM GiB for --kv-resident (all slots)
    double kv_host_pinned_gib = 0.0;    // host RAM GiB pinned at load (0.0 when lazy, == kv_host_ram_gib when eager)
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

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
};

// One slot's inputs/outputs for a batched MTP / prompt-lookup speculative step.
struct NcMtpBatchSlot {
    int slot = 0;
    int last_token = 0;
    int depth = 3;
    const NcSamplingParams* sp = nullptr; // nullptr = exact greedy verification; non-null = speculative sampling
    std::mt19937_64* rng = nullptr;       // required when sp != nullptr
    std::vector<int> out_tokens;          // accepted draft tokens + bonus/corrected token
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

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

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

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
                                      std::string& err);

    // Run ONE forward pass over all active slots in `items` (dense weights, LM head, and shared routed
    // experts are read once per step; DSA attention, indexer top-k, and GDP recurrence run per slot).
    bool forward_batch(const std::vector<NcBatchItem>& items, std::string& err);

    // Batched speculative decode (MTP and/or per-slot SuffixDrafter) across active slots in one verify pass.
    bool step_mtp_batch(std::vector<NcMtpBatchSlot>& batch, std::string& err);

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
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(int slot, const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);
    bool forward_batch_impl(const std::vector<NcBatchItem>& items,
                            bool suppress_mtp_catchup,
                            std::string& err);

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
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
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

}  // namespace strata::nemochonk
