// engine/src/nemochonk/nc_slot_router.hpp - Prefix-aware, long-chat-protecting slot router for parallel NemoChonk chats.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

static constexpr int kNcMaxSlots = 8;
static constexpr int kNcLongChatMinTokens = 2048;
static constexpr int64_t kNcLongChatProtectMs = 10LL * 60LL * 1000LL;  // 10 minutes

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
    }

    int num_slots() const { return (int)slots_.size(); }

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

    // Longest reusable prefix length in [0, max(0, prompt_len - 1)].
    // Always leaves at least 1 token to evaluate for logits.
    static int longest_common_prefix(const std::vector<int>& cached, const int* prompt, int prompt_len) {
        if (!prompt || prompt_len <= 1 || cached.empty()) return 0;
        const int lim = std::min((int)cached.size(), prompt_len - 1);
        int n = 0;
        while (n < lim && cached[(size_t)n] >= 0 && cached[(size_t)n] == prompt[n]) {
            ++n;
        }
        return n;
    }

    // Best reusable prefix length for a slot, checking both its live token history and saved checkpoints.
    static int best_slot_prefix(const NcSlotRecord& s, const int* prompt, int prompt_len) {
        if (s.has_images || !prompt || prompt_len <= 1) return 0;
        int best = longest_common_prefix(s.tokens, prompt, prompt_len);
        for (const auto& cp : s.checkpoint_tokens) {
            if ((int)cp.size() <= best || (int)cp.size() > prompt_len - 1) continue;
            bool match = true;
            for (size_t i = 0; i < cp.size(); ++i) {
                if (cp[i] < 0 || cp[i] != prompt[i]) { match = false; break; }
            }
            if (match) best = (int)cp.size();
        }
        return best;
    }

    static bool is_protected_long_chat(const NcSlotRecord& s, int64_t now_ms) {
        if (s.pos < kNcLongChatMinTokens) return false;
        if (s.last_used_ms <= 0) return false;
        const int64_t age_ms = now_ms - s.last_used_ms;
        return age_ms >= 0 && age_ms <= kNcLongChatProtectMs;
    }

    // Select an idle slot for an incoming request of `prompt[0..prompt_len)`:
    //  1. Longest cached prefix match among idle slots (tie-break: most recently used).
    //  2. Otherwise, first empty idle slot.
    //  3. Otherwise, LRU idle slot, protecting long chats (>= 2048 tokens, used within 10 min)
    //     from eviction by a short side request (< 2048 tokens) while another idle slot exists.
    // Returns slot_id == -1 if all slots are busy.
    NcRouteDecision select_slot(const int* prompt, int prompt_len, int64_t now_ms,
                                bool request_has_images = false) const {
        NcRouteDecision out;

        // 1. Longest prefix match (skipped if request carries images, which require fresh prefix)
        if (!request_has_images && prompt && prompt_len > 1) {
            int best_slot = -1;
            int best_pfx = 0;
            for (const auto& s : slots_) {
                if (s.busy) continue;
                const int pfx = best_slot_prefix(s, prompt, prompt_len);
                if (pfx <= 0) continue;
                if (best_slot < 0 || pfx > best_pfx ||
                    (pfx == best_pfx && is_newer(s, slots_[(size_t)best_slot]))) {
                    best_slot = s.slot_id;
                    best_pfx = pfx;
                }
            }
            if (best_slot >= 0) {
                out.slot_id = best_slot;
                out.matched_prefix = best_pfx;
                out.reason = NcRouteReason::PrefixMatch;
                return out;
            }
        }

        // 2. Empty idle slot
        for (const auto& s : slots_) {
            if (!s.busy && s.pos == 0 && s.tokens.empty()) {
                out.slot_id = s.slot_id;
                out.matched_prefix = 0;
                out.reason = NcRouteReason::EmptySlot;
                return out;
            }
        }

        // 3. LRU eviction among idle slots, respecting long-chat protection for short requests
        const bool is_short_req = (prompt_len < kNcLongChatMinTokens);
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
        if (lru_any < 0) return out;  // all busy

        if (is_short_req && lru_unprotected >= 0) {
            out.slot_id = lru_unprotected;
            out.matched_prefix = 0;
            out.reason = NcRouteReason::LruEvict;
            out.evicted_long_chat = false;
            return out;
        }

        const bool prot = is_protected_long_chat(slots_[(size_t)lru_any], now_ms);
        out.slot_id = lru_any;
        out.matched_prefix = 0;
        out.reason = (is_short_req && prot) ? NcRouteReason::LongChatFallback : NcRouteReason::LruEvict;
        out.evicted_long_chat = prot;
        return out;
    }

    void mark_busy(int slot_id, int64_t now_ms) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = true;
        s.last_used_ms = now_ms;
        s.lru_seq = ++seq_counter_;
    }

    void mark_idle(int slot_id, int pos, const std::vector<int>& tokens, int64_t now_ms,
                   bool has_images = false) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = false;
        s.pos = pos;
        s.tokens = tokens;
        s.last_used_ms = now_ms;
        s.lru_seq = ++seq_counter_;
        s.has_images = has_images;
    }

    void set_checkpoints(int slot_id, std::vector<std::vector<int>> cp_tokens) {
        auto& s = slots_.at((size_t)slot_id);
        s.checkpoint_tokens = std::move(cp_tokens);
    }

    void clear_slot(int slot_id) {
        auto& s = slots_.at((size_t)slot_id);
        s.busy = false;
        s.pos = 0;
        s.tokens.clear();
        s.checkpoint_tokens.clear();
        s.last_used_ms = 0;
        s.lru_seq = 0;
        s.has_images = false;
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
};

}  // namespace strata::nemochonk
