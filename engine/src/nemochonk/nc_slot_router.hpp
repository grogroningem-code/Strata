// engine/src/nemochonk/nc_slot_router.hpp - Prefix-aware, seat-holding slot router & KV prefix tracker
// for parallel NemoChonk chats (CUDA-free header).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace strata::nemochonk {

static constexpr int kNcMaxSlots = 8;
static constexpr int kNcLongChatMinTokens = 2048;
static constexpr int64_t kNcLongChatProtectMs = 10LL * 60LL * 1000LL;  // 10 minutes
static constexpr int64_t kNcSeatQuietMs       = 30LL * 1000LL;         // 30 s quiet before eviction
static constexpr int64_t kNcSeatMaxWaitMs     = 120LL * 1000LL;        // 120 s max wait
static constexpr int64_t kNcSeatPassGapMs     = 100LL;                 // 0.1 s min idle gap after max wait

// Tekken v15 turn-end control token IDs (matching TekkenTokenizer::ID_EOS / ID_INST_END / ID_TOOL_RESULTS_END).
static constexpr int kNcTokEos            = 2;
static constexpr int kNcTokInstEnd        = 4;
static constexpr int kNcTokToolResultsEnd = 8;

// Token ID comparison for prefix reuse:
//   -1      : unknown / opaque position, never equal to anything (even -1)
//   <= -2   : deterministic picture position hash ID, equal iff identical
//   >= 0    : vocabulary token ID, equal iff identical
inline bool nc_token_valid(int t) noexcept {
    return t != -1;
}

inline bool nc_token_eq(int a, int b) noexcept {
    return a != -1 && a == b;
}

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
            if (!nc_token_eq(kv_tokens[i], new_tok)) {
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
                    if (i >= c.tokens.size() || !nc_token_eq(c.tokens[i], new_tok)) return true;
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
            if (!nc_token_eq(cp.tokens[(size_t)i], kv_tokens[(size_t)i])) return false;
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
                if (!nc_token_eq(cp.tokens[(size_t)i], token_ids[i])) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

enum class NcRouteReason {
    PrefixMatch,
    EmptySlot,
    LruEvict,
    LongChatFallback,
};

inline const char* nc_route_reason_name(NcRouteReason r) {
    switch (r) {
        case NcRouteReason::PrefixMatch:      return "prefix_match";
        case NcRouteReason::EmptySlot:        return "empty_slot";
        case NcRouteReason::LruEvict:         return "lru_evict";
        case NcRouteReason::LongChatFallback: return "long_chat_fallback";
        default:                              return "unknown";
    }
}

struct NcSlotRecord {
    int slot_id = 0;
    bool busy = false;
    int pos = 0;
    std::vector<int> tokens;
    std::vector<std::vector<int>> checkpoint_tokens;
    int turn_end = 0;  // exclusive end of the slot's last user/tool prompt turn
    int64_t last_used_ms = 0;
    uint64_t lru_seq = 0;
    bool has_images = false;
};

struct NcRouteDecision {
    int slot_id = -1;
    int matched_prefix = 0;
    NcRouteReason reason = NcRouteReason::EmptySlot;
    bool evicted_long_chat = false;
};

inline int64_t nc_steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class NcSlotRouter {
public:
    explicit NcSlotRouter(int num_slots = 1) {
        reset(num_slots);
    }

    void reset(int num_slots) {
        const int n = std::clamp(num_slots, 1, kNcMaxSlots);
        slots_.clear();
        slots_.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            slots_[(size_t)i].slot_id = i;
        }
        seq_counter_ = 0;
        ++version_;
    }

    int num_slots() const { return (int)slots_.size(); }
    uint64_t version() const noexcept { return version_; }
    uint64_t debug_own_token_comparisons() const noexcept { return own_token_cmps_; }
    void reset_debug_own_token_comparisons() noexcept { own_token_cmps_ = 0; }

    int busy_count() const {
        int c = 0;
        for (const auto& s : slots_) {
            if (s.busy) ++c;
        }
        return c;
    }
    int idle_count() const { return num_slots() - busy_count(); }

    const NcSlotRecord& slot(int slot_id) const {
        return slots_.at((size_t)slot_id);
    }

    // Raw common prefix length between `cached` and `prompt[0..prompt_len)` using nc_token_eq.
    static int agreement(const std::vector<int>& cached, const int* prompt, int prompt_len) {
        if (!prompt || prompt_len <= 0 || cached.empty()) return 0;
        const int lim = std::min((int)cached.size(), prompt_len);
        int n = 0;
        while (n < lim && nc_token_eq(cached[(size_t)n], prompt[n])) {
            ++n;
        }
        return n;
    }

    // Longest common prefix length capped at prompt_len - 1 (always leaving >= 1 token for logits).
    static int longest_common_prefix(const std::vector<int>& cached, const int* prompt, int prompt_len) {
        if (!prompt || prompt_len <= 1 || cached.empty()) return 0;
        return std::min(agreement(cached, prompt, prompt_len), prompt_len - 1);
    }

    // Exclusive index right after the first [/INST], or 0 if none exists.
    static int first_inst_end(const int* toks, int len) {
        if (!toks || len <= 0) return 0;
        for (int i = 0; i < len; ++i) {
            if (toks[i] == kNcTokInstEnd) return i + 1;
        }
        return 0;
    }

    // Exclusive index right after the last [/INST] or [/TOOL_RESULTS], or `len` if neither exists.
    static int last_prompt_turn_end(const int* toks, int len) {
        if (!toks || len <= 0) return 0;
        for (int i = len - 1; i >= 0; --i) {
            if (toks[i] == kNcTokInstEnd || toks[i] == kNcTokToolResultsEnd) return i + 1;
        }
        return len;
    }

    // Exclusive index right after the 3rd non-system turn boundary ([/INST], [/TOOL_RESULTS], or </s>),
    // i.e., past the first user message, first reply, and second user/tool message. Returns 0 if fewer than 3.
    static int third_turn_end(const int* toks, int len) {
        if (!toks || len <= 0) return 0;
        int cnt = 0;
        for (int i = 0; i < len; ++i) {
            const int t = toks[i];
            if (t == kNcTokInstEnd || t == kNcTokToolResultsEnd || t == kNcTokEos) {
                if (++cnt == 3) return i + 1;
            }
        }
        return 0;
    }

    // Real reusable prefix length the recurrent GDP engine can actually restore for slot `s`:
    // only the slot's full live end (if <= prompt_len - 1) or a full saved checkpoint (if <= prompt_len - 1).
    static int best_slot_prefix(const NcSlotRecord& s, const int* prompt, int prompt_len) {
        if (!prompt || prompt_len <= 1) return 0;
        const int max_match = prompt_len - 1;
        int best = 0;
        const int live_len = (int)s.tokens.size();
        if (live_len > 0 && live_len <= max_match) {
            bool match = true;
            for (int i = 0; i < live_len; ++i) {
                if (!nc_token_eq(s.tokens[(size_t)i], prompt[i])) { match = false; break; }
            }
            if (match) best = live_len;
        }
        for (const auto& cp : s.checkpoint_tokens) {
            const int cp_len = (int)cp.size();
            if (cp_len <= best || cp_len > max_match) continue;
            bool match = true;
            for (int i = 0; i < cp_len; ++i) {
                if (!nc_token_eq(cp[(size_t)i], prompt[i])) { match = false; break; }
            }
            if (match) best = cp_len;
        }
        return best;
    }

    // True iff `prompt[0..prompt_len)` belongs to the same chat as slot `s`.
    // Follows reference/chat_seats.py adapted to Tekken v15:
    //  - For chat prompts (containing [/INST]): common prefix must reach past the first [/INST], AND either
    //    (a) it continues `s` through `s.turn_end`, or
    //    (b) for an edited/rewritten tail of a mature chat, it agrees past the first two exchanges (third_turn_end).
    //  - For non-chat raw token streams (no [/INST] in either): real reusable prefix > 0.
    static bool is_same_chat(const NcSlotRecord& s, const int* prompt, int prompt_len) {
        if (!prompt || prompt_len <= 0) return false;
        const int p_first = first_inst_end(prompt, prompt_len);
        const int s_first = first_inst_end(s.tokens.data(), (int)s.tokens.size());
        if (p_first > 0 || s_first > 0) {
            if (p_first <= 0 || s_first <= 0) return false;
            const int shared = agreement(s.tokens, prompt, prompt_len);
            if (shared < p_first) return false;
            if (s.turn_end > 0 && shared >= s.turn_end) return true;
            const int mature_floor = third_turn_end(prompt, prompt_len);
            if (mature_floor > 0 && shared >= mature_floor) return true;
            return false;
        }
        return best_slot_prefix(s, prompt, prompt_len) > 0;
    }

    static bool is_protected_long_chat(const NcSlotRecord& s, int64_t now_ms) {
        if (s.pos < kNcLongChatMinTokens) return false;
        if (s.last_used_ms <= 0) return false;
        const int64_t age_ms = now_ms - s.last_used_ms;
        return age_ms >= 0 && age_ms <= kNcLongChatProtectMs;
    }

    // Best idle slot belonging to the same chat (largest real reuse; tie-break: larger agreement, then newer).
    NcRouteDecision find_own_idle_slot(const int* prompt, int prompt_len) const {
        NcRouteDecision out;
        if (!prompt || prompt_len <= 0) return out;
        int best_slot = -1;
        int best_reuse = -1;
        int best_agree = -1;
        for (const auto& s : slots_) {
            if (s.busy) continue;
            if (s.pos == 0 && s.tokens.empty() && s.checkpoint_tokens.empty()) continue;
            const int agr = agreement(s.tokens, prompt, prompt_len);
            own_token_cmps_ += (uint64_t)agr + 1ULL;
            if (!is_same_chat(s, prompt, prompt_len)) continue;
            const int reuse = best_slot_prefix(s, prompt, prompt_len);
            if (best_slot < 0 ||
                reuse > best_reuse ||
                (reuse == best_reuse && agr > best_agree) ||
                (reuse == best_reuse && agr == best_agree && is_newer(s, slots_[(size_t)best_slot]))) {
                best_slot = s.slot_id;
                best_reuse = reuse;
                best_agree = agr;
            }
        }
        if (best_slot >= 0) {
            out.slot_id = best_slot;
            out.matched_prefix = best_reuse;
            out.reason = NcRouteReason::PrefixMatch;
        }
        return out;
    }

    // First empty idle slot, or -1 if none.
    int find_empty_idle_slot() const {
        for (const auto& s : slots_) {
            if (!s.busy && s.pos == 0 && s.tokens.empty()) {
                return s.slot_id;
            }
        }
        return -1;
    }

    // Idle slot that has been quiet longest (oldest last_used_ms; tie-break: lru_seq, slot_id), or -1 if all busy.
    int find_longest_quiet_idle_slot() const {
        int oldest = -1;
        for (const auto& s : slots_) {
            if (s.busy) continue;
            if (oldest < 0 || is_older(s, slots_[(size_t)oldest])) {
                oldest = s.slot_id;
            }
        }
        return oldest;
    }

    // Eviction choice for short prompts (< 2048 tokens): LRU unprotected idle slot first,
    // falling back to LRU protected long chat only when no other idle slot exists.
    NcRouteDecision select_short_evict_slot(int64_t now_ms) const {
        NcRouteDecision out;
        int lru_unprotected = -1;
        int lru_any = -1;
        for (const auto& s : slots_) {
            if (s.busy) continue;
            if (lru_any < 0 || is_older(s, slots_[(size_t)lru_any])) {
                lru_any = s.slot_id;
            }
            if (!is_protected_long_chat(s, now_ms)) {
                if (lru_unprotected < 0 || is_older(s, slots_[(size_t)lru_unprotected])) {
                    lru_unprotected = s.slot_id;
                }
            }
        }
        if (lru_any < 0) return out;
        if (lru_unprotected >= 0) {
            out.slot_id = lru_unprotected;
            out.matched_prefix = 0;
            out.reason = NcRouteReason::LruEvict;
            out.evicted_long_chat = false;
            return out;
        }
        const bool prot = is_protected_long_chat(slots_[(size_t)lru_any], now_ms);
        out.slot_id = lru_any;
        out.matched_prefix = 0;
        out.reason = prot ? NcRouteReason::LongChatFallback : NcRouteReason::LruEvict;
        out.evicted_long_chat = prot;
        return out;
    }

    // Select an idle slot for an incoming request of `prompt[0..prompt_len)` without waiting:
    //  1. Same-chat idle slot with largest real reusable prefix.
    //  2. First empty idle slot.
    //  3. LRU idle slot, protecting long chats (>= 2048 tokens, used within 10 min) from short requests.
    // Returns slot_id == -1 if all slots are busy.
    NcRouteDecision select_slot(const int* prompt, int prompt_len, int64_t now_ms,
                                bool /*request_has_images*/ = false) const {
        // 1. Same chat
        NcRouteDecision own = find_own_idle_slot(prompt, prompt_len);
        if (own.slot_id >= 0) return own;

        // 2. Empty idle slot
        const int empty_s = find_empty_idle_slot();
        if (empty_s >= 0) {
            NcRouteDecision out;
            out.slot_id = empty_s;
            out.matched_prefix = 0;
            out.reason = NcRouteReason::EmptySlot;
            return out;
        }

        // 3. LRU eviction among idle slots, respecting long-chat protection for short requests
        const bool is_short_req = (prompt_len < kNcLongChatMinTokens);
        if (is_short_req) {
            return select_short_evict_slot(now_ms);
        }
        const int lru_any = find_longest_quiet_idle_slot();
        if (lru_any < 0) return NcRouteDecision{};
        NcRouteDecision out;
        out.slot_id = lru_any;
        out.matched_prefix = 0;
        out.reason = NcRouteReason::LruEvict;
        out.evicted_long_chat = is_protected_long_chat(slots_[(size_t)lru_any], now_ms);
        return out;
    }

    void mark_busy(int slot_id, int64_t now_ms) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = true;
        s.last_used_ms = now_ms;
        s.lru_seq = ++seq_counter_;
        ++version_;
    }

    void mark_idle(int slot_id, int pos, const std::vector<int>& tokens, int64_t now_ms,
                   bool has_images = false, int turn_end_override = -1) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = false;
        s.pos = pos;
        s.tokens = tokens;
        s.turn_end = (turn_end_override >= 0)
            ? turn_end_override
            : last_prompt_turn_end(s.tokens.data(), (int)s.tokens.size());
        s.last_used_ms = now_ms;
        s.lru_seq = ++seq_counter_;
        s.has_images = has_images;
        ++version_;
    }

    void set_checkpoints(int slot_id, std::vector<std::vector<int>> cp_tokens) {
        auto& s = slots_.at((size_t)slot_id);
        s.checkpoint_tokens = std::move(cp_tokens);
        ++version_;
    }

    void clear_slot(int slot_id) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = false;
        s.pos = 0;
        s.tokens.clear();
        s.checkpoint_tokens.clear();
        s.turn_end = 0;
        s.last_used_ms = 0;
        s.lru_seq = 0;
        s.has_images = false;
        ++version_;
    }

private:
    static bool is_older(const NcSlotRecord& a, const NcSlotRecord& b) {
        if (a.last_used_ms != b.last_used_ms) return a.last_used_ms < b.last_used_ms;
        if (a.lru_seq != b.lru_seq) return a.lru_seq < b.lru_seq;
        return a.slot_id < b.slot_id;
    }

    static bool is_newer(const NcSlotRecord& a, const NcSlotRecord& b) {
        if (a.last_used_ms != b.last_used_ms) return a.last_used_ms > b.last_used_ms;
        if (a.lru_seq != b.lru_seq) return a.lru_seq > b.lru_seq;
        return a.slot_id < b.slot_id;
    }

    std::vector<NcSlotRecord> slots_;
    uint64_t seq_counter_ = 0;
    uint64_t version_ = 1;
    mutable uint64_t own_token_cmps_ = 0;
};

struct NcSeatAdmission {
    bool admitted = false;
    uint64_t req_id = 0;
    NcRouteDecision decision;
    int64_t waited_ms = 0;
    bool was_deferred = false;
};

// Seat-waiting queue for long chats (>= 2048 tokens) when all slots hold active chats.
// Clock (`now_ms`) is passed in by caller so logic is deterministic and testable without sleeping.
// Rules (matching reference/chat_seats.py):
//  1. A request with its own idle slot is admitted immediately, never blocked by waiters ahead of it.
//  2. An empty idle slot is given to the earliest queued request.
//  3. Short prompts (< 2048 tokens) never wait for seat quiet/wait timers; they use long-chat protection.
//  4. Long waiters without a slot go strictly FCFS: wait until the longest-quiet idle slot has been
//     quiet for 30 s, or after waiting 120 s take the longest-quiet idle slot idle for >= 0.1 s.
//  5. Cancelled waiters leave the queue immediately.
class NcSeatQueue {
public:
    void enqueue(uint64_t req_id, const int* prompt, int prompt_len, int64_t arrived_ms,
                 const std::atomic<bool>* cancelled = nullptr) {
        Entry e;
        e.req_id = req_id;
        e.prompt = prompt;
        e.prompt_len = prompt_len;
        e.arrived_ms = arrived_ms;
        e.cancelled = cancelled;
        queue_.push_back(e);
    }

    bool cancel(uint64_t req_id) {
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (it->req_id == req_id) {
                queue_.erase(it);
                return true;
            }
        }
        return false;
    }

    bool empty() const { return queue_.empty(); }
    size_t size() const { return queue_.size(); }
    void clear() { queue_.clear(); }

    // True iff `admit_next(router, now_ms)` will really admit a non-cancelled waiter right now.
    // Cheap and lock-free; returns false immediately when the queue is empty or no slot is idle.
    bool can_admit_now(const NcSlotRouter& router, int64_t now_ms) const {
        if (queue_.empty() || router.idle_count() <= 0) return false;
        size_t idx = 0;
        NcRouteDecision dec;
        return find_candidate(router, now_ms, idx, dec);
    }

    NcSeatAdmission admit_next(const NcSlotRouter& router, int64_t now_ms) {
        NcSeatAdmission none;
        if (queue_.empty()) return none;
        prune_cancelled();
        if (queue_.empty()) return none;
        if (router.idle_count() <= 0) {
            mark_all_deferred();
            return none;
        }

        size_t idx = 0;
        NcRouteDecision dec;
        if (!find_candidate(router, now_ms, idx, dec)) {
            mark_all_deferred();
            return none;
        }

        const Entry e = queue_[idx];
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(idx));
        NcSeatAdmission out;
        out.admitted = true;
        out.req_id = e.req_id;
        out.decision = dec;
        out.waited_ms = std::max<int64_t>(0, now_ms - e.arrived_ms);
        out.was_deferred = e.deferred;
        return out;
    }

    // Milliseconds until the earliest non-cancelled waiter can be admitted (0 = now, -1 = no timer needed).
    // Returns 0 iff `can_admit_now(router, now_ms)` is true.
    int64_t next_wakeup_ms(const NcSlotRouter& router, int64_t now_ms) const {
        if (queue_.empty() || router.idle_count() <= 0) return -1;
        if (can_admit_now(router, now_ms)) return 0;

        size_t head_idx = 0;
        if (!first_live_index(head_idx)) return -1;
        const int old_s = router.find_longest_quiet_idle_slot();
        if (old_s < 0) return -1;

        const auto& old_rec = router.slot(old_s);
        const Entry& head = queue_[head_idx];
        const int64_t t_quiet = old_rec.last_used_ms + kNcSeatQuietMs;
        const int64_t t_wait = std::max(head.arrived_ms + kNcSeatMaxWaitMs,
                                        old_rec.last_used_ms + kNcSeatPassGapMs);
        const int64_t t_wake = std::min(t_quiet, t_wait);
        return std::max<int64_t>(1, t_wake - now_ms);
    }

private:
    struct Entry {
        uint64_t req_id = 0;
        const int* prompt = nullptr;
        int prompt_len = 0;
        int64_t arrived_ms = 0;
        const std::atomic<bool>* cancelled = nullptr;
        bool deferred = false;
        mutable const NcSlotRouter* cached_router = nullptr;
        mutable uint64_t cached_router_ver = 0;
        mutable NcRouteDecision cached_own_dec{};
    };

    static bool is_cancelled(const Entry& e) noexcept {
        return e.cancelled != nullptr && e.cancelled->load(std::memory_order_acquire);
    }

    bool first_live_index(size_t& out_idx) const noexcept {
        for (size_t i = 0; i < queue_.size(); ++i) {
            if (!is_cancelled(queue_[i])) {
                out_idx = i;
                return true;
            }
        }
        return false;
    }

    void prune_cancelled() {
        for (auto it = queue_.begin(); it != queue_.end(); ) {
            if (is_cancelled(*it)) it = queue_.erase(it);
            else ++it;
        }
    }

    // Shared admission selector used by both `can_admit_now` and `admit_next` so they cannot disagree.
    // Pass 1 caches each waiter's own-slot lookup per router version so steady ticks compare only timers
    // between slot state changes, while immediately recomputing on any router or queue mutation.
    bool find_candidate(const NcSlotRouter& router, int64_t now_ms,
                        size_t& out_idx, NcRouteDecision& out_dec) const {
        if (queue_.empty() || router.idle_count() <= 0) return false;

        // Pass 1: any live queued request that has its own idle slot goes immediately.
        const uint64_t rver = router.version();
        for (size_t i = 0; i < queue_.size(); ++i) {
            const Entry& e = queue_[i];
            if (is_cancelled(e)) continue;
            if (e.cached_router != &router || e.cached_router_ver != rver) {
                e.cached_own_dec = router.find_own_idle_slot(e.prompt, e.prompt_len);
                e.cached_router = &router;
                e.cached_router_ver = rver;
            }
            if (e.cached_own_dec.slot_id >= 0) {
                out_idx = i;
                out_dec = e.cached_own_dec;
                return true;
            }
        }

        // Pass 2: if an empty idle slot exists, the earliest live queued request takes it.
        size_t head_idx = 0;
        if (!first_live_index(head_idx)) return false;
        const int empty_s = router.find_empty_idle_slot();
        if (empty_s >= 0) {
            out_idx = head_idx;
            out_dec = NcRouteDecision{};
            out_dec.slot_id = empty_s;
            out_dec.matched_prefix = 0;
            out_dec.reason = NcRouteReason::EmptySlot;
            return true;
        }

        // Pass 3: short prompts (< 2048 tokens) never wait for seat timers.
        for (size_t i = 0; i < queue_.size(); ++i) {
            if (is_cancelled(queue_[i])) continue;
            if (queue_[i].prompt_len < kNcLongChatMinTokens) {
                NcRouteDecision dec = router.select_short_evict_slot(now_ms);
                if (dec.slot_id >= 0) {
                    out_idx = i;
                    out_dec = dec;
                    return true;
                }
            }
        }

        // Pass 4: head-of-line (FCFS) live long waiter eviction once quiet/wait threshold is met.
        const int old_s = router.find_longest_quiet_idle_slot();
        if (old_s >= 0) {
            const Entry& head = queue_[head_idx];
            const auto& old_rec = router.slot(old_s);
            const int64_t waited_ms = std::max<int64_t>(0, now_ms - head.arrived_ms);
            const int64_t quiet_ms = now_ms - old_rec.last_used_ms;
            const int64_t need_quiet_ms = (router.num_slots() <= 1)
                ? 0LL
                : ((waited_ms < kNcSeatMaxWaitMs) ? kNcSeatQuietMs : kNcSeatPassGapMs);
            if (quiet_ms >= need_quiet_ms) {
                out_idx = head_idx;
                out_dec = NcRouteDecision{};
                out_dec.slot_id = old_s;
                out_dec.matched_prefix = 0;
                out_dec.reason = NcRouteReason::LruEvict;
                out_dec.evicted_long_chat = NcSlotRouter::is_protected_long_chat(old_rec, now_ms);
                return true;
            }
        }

        return false;
    }

    void mark_all_deferred() {
        for (auto& e : queue_) e.deferred = true;
    }

    std::deque<Entry> queue_;
};

}  // namespace strata::nemochonk
