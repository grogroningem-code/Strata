// engine/src/nemochonk/nc_seats_test.cpp - Standalone CUDA-free C++20 unit tests for chat seat placement,
// waiting queue, picture placement/hashing/reuse, and single-flight LRU image cache.
// Builds with g++ or MSVC in C++20 using only -I engine/src/nemochonk (no CUDA, no model file).

#include "nc_http_json.hpp"
#include "nc_image_cache.hpp"
#include "nc_slot_router.hpp"
#include "nc_tekken.hpp"
#include "nc_think_limit.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace strata::nemochonk;

namespace {

// Minimal deterministic byte-level tokenizer (no tekken.json needed):
// maps each byte b in [0, 255] to vocab token ID (1000 + b).
TekkenTokenizer make_byte_tokenizer() {
    TekkenTokenizer tok;
    tok.vocab_size = 1256;
    tok.num_special_tokens = 1000;
    tok.id_to_bytes.assign((size_t)tok.vocab_size, "");
    tok.is_control.assign((size_t)tok.vocab_size, false);
    for (int i = 0; i < tok.num_special_tokens; ++i) {
        tok.is_control[(size_t)i] = true;
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, (char)b);
        tok.bytes_to_rank[s] = b;
        tok.id_to_bytes[(size_t)(tok.num_special_tokens + b)] = s;
    }
    return tok;
}

// Build a realistic Tekken v15 chat token vector:
//   <s> [SYSTEM_PROMPT] <sys_len tokens> [/SYSTEM_PROMPT]
//   followed by `turns` exchanges: [INST] <user_tokens> [/INST] (<reply_tokens> </s> for earlier turns).
std::vector<int> make_chat_prompt(int sys_len, int chat_id, int turns, int msg_len = 32,
                                  int first_msg_override = -1) {
    std::vector<int> p;
    p.reserve((size_t)sys_len + (size_t)turns * (size_t)(msg_len * 2 + 8) + 16);
    p.push_back(TekkenTokenizer::ID_BOS);
    p.push_back(TekkenTokenizer::ID_SYS);
    for (int i = 0; i < sys_len; ++i) p.push_back(2000 + (i % 97));
    p.push_back(TekkenTokenizer::ID_SYS_END);
    for (int t = 0; t < turns; ++t) {
        p.push_back(TekkenTokenizer::ID_INST);
        const int uid = (t == 0 && first_msg_override >= 0) ? first_msg_override : chat_id;
        for (int k = 0; k < msg_len; ++k) p.push_back(5000 + uid * 100 + t * 7 + (k % 5));
        p.push_back(TekkenTokenizer::ID_INST_END);
        if (t + 1 < turns) {
            for (int k = 0; k < msg_len; ++k) p.push_back(9000 + uid * 100 + t * 7 + (k % 5));
            p.push_back(TekkenTokenizer::ID_EOS);
        }
    }
    return p;
}

std::shared_ptr<const NcEncodedImage> make_fake_image(const std::string& bytes, int n_tokens, int dim = 16) {
    auto img = std::make_shared<NcEncodedImage>();
    img->hash = nc_sha256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    img->n_tokens = n_tokens;
    img->emb_bf16.assign((size_t)n_tokens * (size_t)dim, (uint16_t)0x3F80u);
    img->token_ids.resize((size_t)n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        img->token_ids[(size_t)i] = nc_image_token_id(img->hash, i);
    }
    return img;
}

// Test 1: New chat with the same 29,000-token start and 7 empty slots goes to an empty slot;
//         the old chat's next request finds its own slot with its full reuse.
bool test_1_new_chat_shared_29k_prefix_uses_empty_slot() {
    std::printf("[nc_seats_test] Test 1: 29k shared prefix with 7 empty slots...\n");
    NcSlotRouter router(8);
    int64_t t = 10000;

    auto c1_t1 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/1, 64);
    auto d1 = router.select_slot(c1_t1.data(), (int)c1_t1.size(), t);
    if (d1.slot_id != 0 || d1.reason != NcRouteReason::EmptySlot || d1.matched_prefix != 0) {
        std::fprintf(stderr, "FAIL T1: chat 1 turn 1 expected empty slot 0, got slot=%d reason=%s pfx=%d\n",
                     d1.slot_id, nc_route_reason_name(d1.reason), d1.matched_prefix);
        return false;
    }
    router.mark_busy(0, t);

    // Simulate chat 1 completing turn 1 (live end has prompt + reply, checkpoint saved at end of turn 1 prompt).
    std::vector<int> c1_live = c1_t1;
    for (int k = 0; k < 64; ++k) c1_live.push_back(9000 + 1 * 100 + 0 * 7 + (k % 5));
    c1_live.push_back(TekkenTokenizer::ID_EOS);
    t += 5000;
    router.mark_idle(0, (int)c1_live.size(), c1_live, t);
    router.set_checkpoints(0, {c1_t1, c1_live});

    // New chat 2 has the exact same 29,000-token system prompt, different first user message, 7 slots empty.
    auto c2_t1 = make_chat_prompt(29000, /*chat_id=*/2, /*turns=*/1, 64);
    t += 1000;
    auto d2 = router.select_slot(c2_t1.data(), (int)c2_t1.size(), t);
    if (d2.slot_id != 1 || d2.reason != NcRouteReason::EmptySlot || d2.matched_prefix != 0) {
        std::fprintf(stderr, "FAIL T1: chat 2 must take empty slot 1 (not overwrite slot 0), got slot=%d reason=%s pfx=%d\n",
                     d2.slot_id, nc_route_reason_name(d2.reason), d2.matched_prefix);
        return false;
    }
    router.mark_busy(1, t);
    t += 4000;
    router.mark_idle(1, (int)c2_t1.size(), c2_t1, t);
    router.set_checkpoints(1, {c2_t1});

    // Chat 1's next turn must find slot 0 with full live reuse.
    auto c1_t2 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/2, 64);
    t += 1000;
    auto d1_t2 = router.select_slot(c1_t2.data(), (int)c1_t2.size(), t);
    if (d1_t2.slot_id != 0 || d1_t2.reason != NcRouteReason::PrefixMatch ||
        d1_t2.matched_prefix != (int)c1_live.size()) {
        std::fprintf(stderr, "FAIL T1: chat 1 turn 2 expected slot 0 reuse=%zu, got slot=%d reason=%s pfx=%d\n",
                     c1_live.size(), d1_t2.slot_id, nc_route_reason_name(d1_t2.reason), d1_t2.matched_prefix);
        return false;
    }
    return true;
}

// Test 2: Two young chats with the same start and a different first user message do not share a slot
//         (and neither do two young chats sharing the first turn but differing in the second user message).
bool test_2_young_chats_do_not_share_slot() {
    std::printf("[nc_seats_test] Test 2: Young chats with equal beginnings do not share a slot...\n");
    NcSlotRouter router(4);
    int64_t t = 1000;

    // Case 2a: Same system prompt, different first user message (even if first few tokens of user msg match).
    auto y1 = make_chat_prompt(3000, 10, 1, 20);
    auto y2 = y1;
    // Diverge near the end of the first user message, right before [/INST].
    y2[y2.size() - 2] += 1;

    auto d1 = router.select_slot(y1.data(), (int)y1.size(), t);
    if (d1.slot_id != 0 || d1.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2a: y1 expected empty slot 0\n");
        return false;
    }
    router.mark_busy(0, t);
    router.mark_idle(0, (int)y1.size(), y1, t + 1000);
    router.set_checkpoints(0, {y1});

    auto d2 = router.select_slot(y2.data(), (int)y2.size(), t + 2000);
    if (d2.slot_id != 1 || d2.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2a: y2 must NOT share slot 0 (got slot=%d reason=%s)\n",
                     d2.slot_id, nc_route_reason_name(d2.reason));
        return false;
    }

    // Case 2b: Same system prompt AND identical first user/assistant turn, different second user message.
    NcSlotRouter r2(4);
    auto m1 = make_chat_prompt(3000, /*chat_id=*/21, /*turns=*/2, 20, /*first_msg_override=*/99);
    auto m2 = make_chat_prompt(3000, /*chat_id=*/22, /*turns=*/2, 20, /*first_msg_override=*/99);
    r2.mark_busy(0, t);
    r2.mark_idle(0, (int)m1.size(), m1, t + 1000);
    r2.set_checkpoints(0, {m1});
    if (NcSlotRouter::is_same_chat(r2.slot(0), m2.data(), (int)m2.size())) {
        std::fprintf(stderr, "FAIL T2b: two young chats differing in second message must not match\n");
        return false;
    }
    auto dm2 = r2.select_slot(m2.data(), (int)m2.size(), t + 2000);
    if (dm2.slot_id != 1 || dm2.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL T2b: m2 expected empty slot 1, got slot=%d reason=%s\n",
                     dm2.slot_id, nc_route_reason_name(dm2.reason));
        return false;
    }

    // Case 2c: Mature chat (6 turns) whose last 2 turns were edited still keeps its own slot.
    auto mature_old = make_chat_prompt(3000, 30, 6, 16);
    auto mature_edit = make_chat_prompt(3000, 30, 4, 16);
    mature_edit.push_back(77777);
    mature_edit.push_back(TekkenTokenizer::ID_EOS);
    mature_edit.push_back(TekkenTokenizer::ID_INST);
    mature_edit.push_back(88888);
    mature_edit.push_back(TekkenTokenizer::ID_INST_END);
    r2.mark_busy(2, t);
    r2.mark_idle(2, (int)mature_old.size(), mature_old, t + 1000);
    if (!NcSlotRouter::is_same_chat(r2.slot(2), mature_edit.data(), (int)mature_edit.size())) {
        std::fprintf(stderr, "FAIL T2c: mature chat with edited tail should still match its own slot\n");
        return false;
    }
    return true;
}

// Test 3: matched_prefix equals the real reuse if the common prefix ends between two checkpoints;
//         when two slots qualify, the one with larger real reuse wins.
bool test_3_matched_prefix_is_real_reuse_between_checkpoints() {
    std::printf("[nc_seats_test] Test 3: matched_prefix equals real reuse between checkpoints...\n");
    NcSlotRouter router(4);
    int64_t t = 5000;

    // Build a 6-turn chat so checkpoints sit at turn 2 and turn 4, live end at turn 6.
    auto t2 = make_chat_prompt(500, 40, 2, 20);
    auto t3 = make_chat_prompt(500, 40, 3, 20);
    auto t4 = make_chat_prompt(500, 40, 4, 20);
    auto t6 = make_chat_prompt(500, 40, 6, 20);

    router.mark_busy(0, t);
    router.mark_idle(0, (int)t6.size(), t6, t + 1000);
    router.set_checkpoints(0, {t2, t4});

    // Construct a continuation that agrees with t6 past t3 (strictly between checkpoint t2 and checkpoint t4),
    // then diverges before t4.
    std::vector<int> query = t3;
    query.push_back(65432);
    query.push_back(TekkenTokenizer::ID_EOS);
    query.push_back(TekkenTokenizer::ID_INST);
    query.push_back(65433);
    query.push_back(TekkenTokenizer::ID_INST_END);

    const int raw_agr = NcSlotRouter::agreement(router.slot(0).tokens, query.data(), (int)query.size());
    if (!(raw_agr > (int)t2.size() && raw_agr < (int)t4.size())) {
        std::fprintf(stderr, "FAIL T3: setup error raw_agr=%d not in (%zu, %zu)\n", raw_agr, t2.size(), t4.size());
        return false;
    }
    auto dec = router.select_slot(query.data(), (int)query.size(), t + 2000);
    if (dec.slot_id != 0 || dec.reason != NcRouteReason::PrefixMatch || dec.matched_prefix != (int)t2.size()) {
        std::fprintf(stderr, "FAIL T3: expected slot 0 with real reuse=%zu (not raw %d), got slot=%d pfx=%d\n",
                     t2.size(), raw_agr, dec.slot_id, dec.matched_prefix);
        return false;
    }

    // Two slots both qualify for the same chat: slot 0 has checkpoint at t2, slot 1 has checkpoint at t3.
    // Slot 1 is older, yet MUST win because its real reuse (t3.size()) is larger than slot 0's (t2.size()).
    router.mark_busy(1, t - 2000);
    router.mark_idle(1, (int)t6.size(), t6, t - 1000);
    router.set_checkpoints(1, {t2, t3});
    auto dec2 = router.select_slot(query.data(), (int)query.size(), t + 3000);
    if (dec2.slot_id != 1 || dec2.matched_prefix != (int)t3.size()) {
        std::fprintf(stderr, "FAIL T3: expected slot 1 with larger real reuse=%zu, got slot=%d pfx=%d\n",
                     t3.size(), dec2.slot_id, dec2.matched_prefix);
        return false;
    }
    return true;
}

// Test 4: Waiting rules with injected clock (no sleeps):
//   - quiet 29.9 s vs 30.0 s
//   - waiting 119.9 s vs 120.0 s (and 0.099 s vs 0.1 s pass gap)
//   - FCFS order among waiters
//   - own slot admitted while others wait (and empty slot)
//   - cancelled waiter lets next waiter go
//   - short prompt (< 2048) never waits and preserves long-chat protection
bool test_4_waiting_rules() {
    std::printf("[nc_seats_test] Test 4: Seat waiting (29.9s/30s, 119.9s/120s, FCFS, own slot, cancel, short)...\n");

    auto c1 = make_chat_prompt(3000, 1, 1, 32);
    auto c1_next = make_chat_prompt(3000, 1, 2, 32);
    auto c2 = make_chat_prompt(3000, 2, 1, 32);
    auto c3 = make_chat_prompt(3000, 3, 1, 32);
    auto c4 = make_chat_prompt(3000, 4, 1, 32);
    auto short_p = make_chat_prompt(64, 99, 1, 16);  // < 2048 tokens

    // 4a: Quiet 29.9 s (wait) vs 30.0 s (admit longest quiet).
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 5000);  // idle at 5.0 s
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 8000);  // idle at 8.0 s

        q.enqueue(10, c3.data(), (int)c3.size(), 10000);
        if (q.admit_next(r, 34900).admitted) {
            std::fprintf(stderr, "FAIL T4a: must NOT admit at 29.9 s quiet (t=34900)\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 34900) != 100) {
            std::fprintf(stderr, "FAIL T4a: expected next_wakeup_ms=100, got %lld\n",
                         (long long)q.next_wakeup_ms(r, 34900));
            return false;
        }
        auto a = q.admit_next(r, 35000);
        if (!a.admitted || a.req_id != 10 || a.decision.slot_id != 0 || !a.was_deferred || a.waited_ms != 25000) {
            std::fprintf(stderr, "FAIL T4a: must admit slot 0 at 30.0 s quiet (t=35000)\n");
            return false;
        }
    }

    // 4b: Waiting 119.9 s (wait) vs 120.0 s (admit after >= 0.1 s pass gap, never over running).
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 100000);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 100000);
        q.enqueue(20, c3.data(), (int)c3.size(), 0);

        if (q.admit_next(r, 119900).admitted) {
            std::fprintf(stderr, "FAIL T4b: must NOT admit at 119.9 s wait\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 119900) != 100) {
            std::fprintf(stderr, "FAIL T4b: expected next_wakeup_ms=100 at 119.9 s\n");
            return false;
        }
        auto a = q.admit_next(r, 120000);
        if (!a.admitted || a.req_id != 20 || a.waited_ms != 120000) {
            std::fprintf(stderr, "FAIL T4b: must admit at 120.0 s wait\n");
            return false;
        }
    }

    // 4c: After 120 s wait, never evicts a running slot, and waits 0.1 s pass gap after slot finishes.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        q.enqueue(21, c3.data(), (int)c3.size(), 1000);

        if (q.admit_next(r, 500000).admitted) {
            std::fprintf(stderr, "FAIL T4c: must not evict running slot\n");
            return false;
        }
        r.mark_idle(0, (int)c1.size(), c1, 500000);
        if (q.admit_next(r, 500099).admitted) {
            std::fprintf(stderr, "FAIL T4c: must wait 0.1 s pass gap (got admitted at 99 ms)\n");
            return false;
        }
        if (q.next_wakeup_ms(r, 500099) != 1) {
            std::fprintf(stderr, "FAIL T4c: expected next_wakeup_ms=1 at 99 ms gap\n");
            return false;
        }
        auto a = q.admit_next(r, 500100);
        if (!a.admitted || a.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T4c: must admit at 100 ms gap\n");
            return false;
        }
    }

    // 4d: FCFS order among waiters + own slot admitted while others wait.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 0);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 20000);

        q.enqueue(30, c3.data(), (int)c3.size(), 1000);
        q.enqueue(31, c4.data(), (int)c4.size(), 2000);
        // Chat 1 turn 2 arrives behind waiters 30 and 31 at t=10000 -> must get its own slot 0 immediately!
        q.enqueue(32, c1_next.data(), (int)c1_next.size(), 10000);

        auto a_own = q.admit_next(r, 10000);
        if (!a_own.admitted || a_own.req_id != 32 || a_own.decision.slot_id != 0 ||
            a_own.decision.reason != NcRouteReason::PrefixMatch) {
            std::fprintf(stderr, "FAIL T4d: own slot request must bypass waiters (got admitted=%d req=%llu slot=%d)\n",
                         (int)a_own.admitted, (unsigned long long)a_own.req_id, a_own.decision.slot_id);
            return false;
        }
        r.mark_busy(0, 10000);
        r.mark_idle(0, (int)c1_next.size(), c1_next, 15000);

        // At t=45000, slot 0 is quiet 30 s, slot 1 is quiet 25 s -> req 30 MUST go before req 31 (FCFS).
        auto a30 = q.admit_next(r, 45000);
        if (!a30.admitted || a30.req_id != 30 || a30.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T4d: FCFS violated, expected req 30 on slot 0\n");
            return false;
        }
        r.mark_busy(0, 45000);
        // Slot 1 is quiet only 25 s -> req 31 still waits.
        if (q.admit_next(r, 49900).admitted) {
            std::fprintf(stderr, "FAIL T4d: req 31 should still wait at 49.9 s\n");
            return false;
        }
        auto a31 = q.admit_next(r, 50000);
        if (!a31.admitted || a31.req_id != 31 || a31.decision.slot_id != 1) {
            std::fprintf(stderr, "FAIL T4d: req 31 should take slot 1 at 50.0 s\n");
            return false;
        }
    }

    // 4e: Cancelled waiter leaves queue and lets next waiter go.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 0);
        r.mark_busy(1, 0); r.mark_idle(1, (int)c2.size(), c2, 0);

        q.enqueue(40, c3.data(), (int)c3.size(), 1000);
        q.enqueue(41, c4.data(), (int)c4.size(), 2000);
        if (!q.cancel(40) || q.size() != 1) {
            std::fprintf(stderr, "FAIL T4e: cancel(40) failed\n");
            return false;
        }
        auto a41 = q.admit_next(r, 30000);
        if (!a41.admitted || a41.req_id != 41) {
            std::fprintf(stderr, "FAIL T4e: req 41 must go after req 40 cancelled\n");
            return false;
        }
    }

    // 4f: Short prompt (< 2048 tokens) never waits, and respects long-chat protection when another slot is unprotected.
    {
        NcSlotRouter r(2);
        NcSeatQueue q;
        // Slot 0: long chat (>= 2048 tokens), older timestamp (t=5000), protected (< 10 min).
        // Slot 1: short chat (< 2048 tokens), newer timestamp (t=8000), unprotected.
        auto small_chat = make_chat_prompt(100, 5, 1, 16);
        r.mark_busy(0, 0); r.mark_idle(0, (int)c1.size(), c1, 5000);
        r.mark_busy(1, 0); r.mark_idle(1, (int)small_chat.size(), small_chat, 8000);

        // Long waiter 50 waits (quiet < 30 s). Short prompt 51 arrives behind it -> immediately takes slot 1,
        // protecting long chat in slot 0!
        q.enqueue(50, c3.data(), (int)c3.size(), 10000);
        q.enqueue(51, short_p.data(), (int)short_p.size(), 10000);
        auto a_short = q.admit_next(r, 10000);
        if (!a_short.admitted || a_short.req_id != 51 || a_short.decision.slot_id != 1 ||
            a_short.decision.evicted_long_chat) {
            std::fprintf(stderr, "FAIL T4f: short prompt must not wait and must evict unprotected slot 1\n");
            return false;
        }
        // Long waiter 50 is still waiting in queue.
        if (q.size() != 1) {
            std::fprintf(stderr, "FAIL T4f: long waiter 50 should remain queued\n");
            return false;
        }
    }

    return true;
}

// Test 5: Three messages with pictures A, B, C parsed through the server's exact OpenAI JSON
//         message parser (http_detail::parse_openai_chat_messages): each sits in its own message
//         (user + tool + user). The next request with picture D keeps everything before D equal.
//         Also checks consecutive user merge (A [IMG] + B -> A[IMG]B) and text-only parity.
bool test_5_pictures_stay_in_own_messages() {
    std::printf("[nc_seats_test] Test 5: Pictures A, B, C stay in own messages (via server JSON parser)...\n");
    const TekkenTokenizer tok = make_byte_tokenizer();

    auto parse_and_expand = [&](const std::string& json_body,
                                const std::vector<std::shared_ptr<const NcEncodedImage>>& expected_imgs,
                                const std::vector<std::string>& expected_urls,
                                std::vector<int>& out_ids,
                                std::vector<NcImageSpan>& out_spans) -> bool {
        http_detail::JVal jreq;
        http_detail::JParser parser{json_body, 0};
        if (!parser.parse_value(jreq) || jreq.type != http_detail::JVal::Obj) {
            std::fprintf(stderr, "FAIL T5: failed to parse OpenAI JSON body\n");
            return false;
        }
        http_detail::JVal* jmsgs = jreq.get_mut("messages");
        if (!jmsgs || jmsgs->type != http_detail::JVal::Arr) {
            std::fprintf(stderr, "FAIL T5: missing messages array\n");
            return false;
        }
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> urls;
        http_detail::parse_openai_chat_messages(*jmsgs, msgs, urls);
        if (urls != expected_urls) {
            std::fprintf(stderr, "FAIL T5: extracted image URLs mismatch (got %zu vs %zu)\n",
                         urls.size(), expected_urls.size());
            return false;
        }
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        if (!nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                          expected_imgs, out_ids, out_spans, err)) {
            std::fprintf(stderr, "FAIL T5: expand images: %s\n", err.c_str());
            return false;
        }
        return true;
    };

    auto imgA = make_fake_image("PNG_IMAGE_A_BYTES_001", 4);
    auto imgB = make_fake_image("PNG_IMAGE_B_BYTES_002", 5);
    auto imgC = make_fake_image("PNG_IMAGE_C_BYTES_003", 3);
    auto imgD = make_fake_image("PNG_IMAGE_D_BYTES_004", 6);

    const std::string urlA = "data:image/png;base64,QUFB";
    const std::string urlB = "data:image/png;base64,QkJC";
    const std::string urlC = "data:image/png;base64,Q0ND";
    const std::string urlD = "data:image/png;base64,RERE";

    const std::string json3 =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"sys prompt\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u1-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlA + "\"}},"
            "{\"type\":\"text\",\"text\":\":u1-post\"}"
        "]},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"inspect\",\"arguments\":\"{\\\"id\\\": 1}\"}}]},"
        "{\"role\":\"tool\",\"content\":["
            "{\"type\":\"text\",\"text\":\"tool-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlB + "\"}},"
            "{\"type\":\"text\",\"text\":\":tool-post\"}"
        "]},"
        "{\"role\":\"assistant\",\"content\":\"seen B\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u2-pre:\"},"
            "{\"type\":\"input_image\",\"image_url\":\"" + urlC + "\"},"
            "{\"type\":\"text\",\"text\":\":u2-post\"}"
        "]}"
        "]}";

    std::vector<int> exp3;
    std::vector<NcImageSpan> spans3;
    if (!parse_and_expand(json3, {imgA, imgB, imgC}, {urlA, urlB, urlC}, exp3, spans3)) {
        return false;
    }
    if (spans3.size() != 3) {
        std::fprintf(stderr, "FAIL T5: expected 3 image spans, got %zu\n", spans3.size());
        return false;
    }

    // Verify each image sits INSIDE its own message's delimiters:
    //   msg 1 ([INST]..[/INST]) contains span 0 (A)
    //   tool  ([TOOL_RESULTS]..[/TOOL_RESULTS]) contains span 1 (B)
    //   msg 3 ([INST]..[/INST]) contains span 2 (C)
    std::vector<int> inst_open, inst_close, tr_open, tr_close;
    for (int i = 0; i < (int)exp3.size(); ++i) {
        if (exp3[(size_t)i] == TekkenTokenizer::ID_INST) inst_open.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_INST_END) inst_close.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_TOOL_RESULTS) tr_open.push_back(i);
        else if (exp3[(size_t)i] == TekkenTokenizer::ID_TOOL_RESULTS_END) tr_close.push_back(i);
    }
    if (inst_open.size() != 2 || inst_close.size() != 2 || tr_open.size() != 1 || tr_close.size() != 1) {
        std::fprintf(stderr, "FAIL T5: unexpected turn counts\n");
        return false;
    }
    const bool a_in_u1 = (spans3[0].start_pos > inst_open[0] && spans3[0].start_pos + spans3[0].len < inst_close[0]);
    const bool b_in_tr = (spans3[1].start_pos > tr_open[0]   && spans3[1].start_pos + spans3[1].len < tr_close[0]);
    const bool c_in_u2 = (spans3[2].start_pos > inst_open[1] && spans3[2].start_pos + spans3[2].len < inst_close[1]);
    if (!a_in_u1 || !b_in_tr || !c_in_u2) {
        std::fprintf(stderr, "FAIL T5: images did not stay in their own messages (a=%d b=%d c=%d)\n",
                     (int)a_in_u1, (int)b_in_tr, (int)c_in_u2);
        return false;
    }
    // Check [IMG_END] immediately follows each image span and every image token ID is <= -2.
    for (const auto& sp : spans3) {
        if (exp3[(size_t)(sp.start_pos + sp.len)] != TekkenTokenizer::ID_IMG_END) {
            std::fprintf(stderr, "FAIL T5: missing [IMG_END] after image span\n");
            return false;
        }
        for (int k = 0; k < sp.len; ++k) {
            if (exp3[(size_t)(sp.start_pos + k)] > -2) {
                std::fprintf(stderr, "FAIL T5: image token id must be <= -2\n");
                return false;
            }
        }
    }

    // Next request appends assistant reply + 4th message with picture D: everything before the new turn is bit-identical!
    const std::string json4 =
        json3.substr(0, json3.size() - 2) +
        ",{\"role\":\"assistant\",\"content\":\"seen C\"},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"u3-pre:\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlD + "\"}},"
            "{\"type\":\"text\",\"text\":\":u3-post\"}"
        "]}]}";

    std::vector<int> exp4;
    std::vector<NcImageSpan> spans4;
    if (!parse_and_expand(json4, {imgA, imgB, imgC, imgD}, {urlA, urlB, urlC, urlD}, exp4, spans4)) {
        return false;
    }
    if (exp4.size() <= exp3.size() || !std::equal(exp3.begin(), exp3.end(), exp4.begin())) {
        std::fprintf(stderr, "FAIL T5: prefix before picture D changed when D was added\n");
        return false;
    }

    // Verify consecutive user messages rule (reference/nemochonk_dialect.py _merge_users) via JSON parser:
    // msg1 = ("A", imgA), msg2 = ("B") -> A[IMG]B (no "\n\n" after picture).
    const std::string json_merge =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"A\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + urlA + "\"}}]},"
        "{\"role\":\"user\",\"content\":\"B\"}"
        "]}";
    {
        http_detail::JVal jm;
        http_detail::JParser p{json_merge, 0};
        if (!p.parse_value(jm)) { std::fprintf(stderr, "FAIL T5: merge json parse failed\n"); return false; }
        std::vector<TekkenTokenizer::ChatMessage> m_msgs;
        std::vector<std::string> m_urls;
        http_detail::parse_openai_chat_messages(*jm.get_mut("messages"), m_msgs, m_urls);
        auto m_ids = tok.encode_chat_v15_messages(m_msgs, "none");
        std::vector<int> expected_merge = {
            TekkenTokenizer::ID_BOS, TekkenTokenizer::ID_INST, 1000 + 'A',
            TekkenTokenizer::ID_IMG, 1000 + 'B', TekkenTokenizer::ID_INST_END,
            TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END
        };
        if (m_ids != expected_merge) {
            std::fprintf(stderr, "FAIL T5: consecutive user merge with image did not match A[IMG]B\n");
            return false;
        }
    }

    // Verify text-only chat gives exact same token IDs as baseline.
    const std::string json_txt =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"S\"},"
        "{\"role\":\"user\",\"content\":\"hello\"},"
        "{\"role\":\"user\",\"content\":\"world\"}"
        "]}";
    {
        http_detail::JVal jt;
        http_detail::JParser p{json_txt, 0};
        if (!p.parse_value(jt)) { std::fprintf(stderr, "FAIL T5: text json parse failed\n"); return false; }
        std::vector<TekkenTokenizer::ChatMessage> t_msgs;
        std::vector<std::string> t_urls;
        http_detail::parse_openai_chat_messages(*jt.get_mut("messages"), t_msgs, t_urls);
        auto txt_ids = tok.encode_chat_v15_messages(t_msgs, "none");
        std::vector<int> expected_txt = {
            TekkenTokenizer::ID_BOS, TekkenTokenizer::ID_SYS, 1000 + 'S', TekkenTokenizer::ID_SYS_END,
            TekkenTokenizer::ID_INST,
            1000 + 'h', 1000 + 'e', 1000 + 'l', 1000 + 'l', 1000 + 'o',
            1000 + '\n', 1000 + '\n',
            1000 + 'w', 1000 + 'o', 1000 + 'r', 1000 + 'l', 1000 + 'd',
            TekkenTokenizer::ID_INST_END, TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END
        };
        if (txt_ids != expected_txt || !t_urls.empty()) {
            std::fprintf(stderr, "FAIL T5: text-only chat token IDs changed\n");
            return false;
        }
    }
    return true;
}

// Test 6: Same picture count with one picture swapped, or two pictures in the other order:
//         reuse stops at the first difference (checked in both NcSlotRouter and NcPrefixKvTracker).
bool test_6_swapped_or_reordered_picture_stops_reuse() {
    std::printf("[nc_seats_test] Test 6: Swapped or reordered picture stops reuse at first difference...\n");
    const TekkenTokenizer tok = make_byte_tokenizer();

    auto imgA  = make_fake_image("IMG_ALPHA_BYTES", 4);
    auto imgB  = make_fake_image("IMG_BETA_BYTES",  4);  // same token count as A!
    auto imgB2 = make_fake_image("IMG_BETA_BYTES!", 4);  // 1-byte difference, same token count!
    auto imgC  = make_fake_image("IMG_GAMMA_BYTES", 4);

    auto build_prompt = [&](std::shared_ptr<const NcEncodedImage> p1,
                            std::shared_ptr<const NcEncodedImage> p2,
                            std::shared_ptr<const NcEncodedImage> p3,
                            std::vector<int>& out_ids,
                            std::vector<NcImageSpan>& out_spans) -> bool {
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.push_back({"system", "sys", "", {}, {}});
        TekkenTokenizer::ChatMessage u1; u1.role = "user"; u1.parts = {{false, "m1", -1}, {true, "", 0}};
        msgs.push_back(u1);
        msgs.push_back({"assistant", "r1", "", {}, {}});
        TekkenTokenizer::ChatMessage u2; u2.role = "user"; u2.parts = {{false, "m2", -1}, {true, "", 1}};
        msgs.push_back(u2);
        msgs.push_back({"assistant", "r2", "", {}, {}});
        TekkenTokenizer::ChatMessage u3; u3.role = "user"; u3.parts = {{false, "m3", -1}, {true, "", 2}};
        msgs.push_back(u3);
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        return nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                            {p1, p2, p3}, out_ids, out_spans, err);
    };

    std::vector<int> base_ids, swap_b_ids, reorder_ab_ids;
    std::vector<NcImageSpan> base_spans, swap_b_spans, reorder_ab_spans;
    if (!build_prompt(imgA, imgB,  imgC, base_ids,       base_spans) ||
        !build_prompt(imgA, imgB2, imgC, swap_b_ids,     swap_b_spans) ||
        !build_prompt(imgB, imgA,  imgC, reorder_ab_ids, reorder_ab_spans)) {
        std::fprintf(stderr, "FAIL T6: failed to build test prompts\n");
        return false;
    }

    // Checkpoints after turn 1 (after A), after turn 2 (after B), and live end after turn 3 (after C).
    std::vector<int> cp_after_a(base_ids.begin(), base_ids.begin() + base_spans[0].start_pos + base_spans[0].len + 2);
    std::vector<int> cp_after_b(base_ids.begin(), base_ids.begin() + base_spans[1].start_pos + base_spans[1].len + 2);

    NcSlotRouter router(2);
    router.mark_busy(0, 1000);
    router.mark_idle(0, (int)base_ids.size(), base_ids, 2000);
    router.set_checkpoints(0, {cp_after_a, cp_after_b});

    // 6a: Swapped B -> B2: raw agreement must stop at the exact first token of B!
    const int agr_swap = NcSlotRouter::agreement(router.slot(0).tokens, swap_b_ids.data(), (int)swap_b_ids.size());
    if (agr_swap != base_spans[1].start_pos) {
        std::fprintf(stderr, "FAIL T6a: expected agreement to stop at B start=%d, got %d\n",
                     base_spans[1].start_pos, agr_swap);
        return false;
    }
    // Real reuse stops at cp_after_a (cannot reuse cp_after_b!).
    const int reuse_swap = NcSlotRouter::best_slot_prefix(router.slot(0), swap_b_ids.data(), (int)swap_b_ids.size());
    if (reuse_swap != (int)cp_after_a.size()) {
        std::fprintf(stderr, "FAIL T6a: expected real reuse=%zu (checkpoint before B), got %d\n",
                     cp_after_a.size(), reuse_swap);
        return false;
    }

    // 6b: Reordered (A, B, C) -> (B, A, C): raw agreement must stop at the exact first token of A!
    const int agr_reord = NcSlotRouter::agreement(router.slot(0).tokens, reorder_ab_ids.data(), (int)reorder_ab_ids.size());
    if (agr_reord != base_spans[0].start_pos) {
        std::fprintf(stderr, "FAIL T6b: expected agreement to stop at A start=%d, got %d\n",
                     base_spans[0].start_pos, agr_reord);
        return false;
    }
    const int reuse_reord = NcSlotRouter::best_slot_prefix(router.slot(0), reorder_ab_ids.data(), (int)reorder_ab_ids.size());
    if (reuse_reord != 0) {
        std::fprintf(stderr, "FAIL T6b: expected real reuse=0 when first picture reordered, got %d\n", reuse_reord);
        return false;
    }

    // 6c: NcPrefixKvTracker verifies negative IDs <= -2 match when equal, invalidate on swap, and -1 never matches.
    struct MockCp { int pos = 0; int mtp_pos = 0; std::vector<int> tokens; std::vector<int> mtp_tokens; };
    NcPrefixKvTracker kv;
    std::vector<MockCp> cps;
    kv.on_trunk_write(0, base_ids.data(), (int)base_ids.size(), cps);
    cps.push_back({(int)cp_after_a.size(), 0, cp_after_a, {}});
    cps.push_back({(int)cp_after_b.size(), 0, cp_after_b, {}});

    // Same prompt matches cp_after_b (index 1).
    if (kv.find_best_checkpoint_idx(base_ids.data(), (int)base_ids.size() - 1, false, cps) != 1) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker failed to match checkpoint with negative image IDs\n");
        return false;
    }
    // Swapped B matches only cp_after_a (index 0).
    if (kv.find_best_checkpoint_idx(swap_b_ids.data(), (int)swap_b_ids.size() - 1, false, cps) != 0) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker must stop at cp_after_a when B swapped\n");
        return false;
    }
    // Reordered A/B matches nothing (-1).
    if (kv.find_best_checkpoint_idx(reorder_ab_ids.data(), (int)reorder_ab_ids.size() - 1, false, cps) != -1) {
        std::fprintf(stderr, "FAIL T6c: NcPrefixKvTracker must return -1 when A/B reordered\n");
        return false;
    }
    // Writing nullptr (-1 unknown) over pos 0 invalidates all checkpoints.
    kv.on_trunk_write(0, nullptr, 1, cps);
    if (!cps.empty()) {
        std::fprintf(stderr, "FAIL T6c: -1 unknown write must invalidate checkpoints\n");
        return false;
    }
    return true;
}

// Test 8: Two threads ask for the same picture at the same moment -> encoded once.
//         LRU byte limit strictly respected.
bool test_8_image_cache_single_flight_and_lru_limit() {
    std::printf("[nc_seats_test] Test 8: Single-flight concurrent encode & LRU byte limit...\n");

    // 8a: Single-flight deduplication across two concurrent threads.
    {
        NcImageCache cache(1024 * 1024);
        const std::string payload = "CONCURRENT_IMAGE_BYTES";
        const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());

        std::atomic<int> encode_calls{0};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_encoder = false;
        bool allow_finish = false;

        auto encode_fn = [&](std::vector<uint16_t>& bf16, int& ntok, std::string&) -> bool {
            encode_calls.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                in_encoder = true;
            }
            gate_cv.notify_all();
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return allow_finish; });
            }
            ntok = 8;
            bf16.assign(8 * 16, (uint16_t)0x3F80u);
            return true;
        };

        std::shared_ptr<const NcEncodedImage> r1, r2;
        std::string e1, e2;

        std::thread t1([&]() { r1 = cache.get_or_encode(h, encode_fn, e1); });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_encoder; });
        }

        std::atomic<bool> t2_entered{false};
        std::thread t2([&]() {
            t2_entered.store(true, std::memory_order_release);
            r2 = cache.get_or_encode(h, encode_fn, e2);
        });
        while (!t2_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Wait until t2 is provably joined to t1's in-flight entry (with a generous safety ceiling).
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (cache.inflight_waiters() < 1 && std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }
        const size_t joined_waiters = cache.inflight_waiters();
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            allow_finish = true;
        }
        gate_cv.notify_all();

        t1.join();
        t2.join();

        if (joined_waiters != 1 || encode_calls.load() != 1 || !r1 || !r2 ||
            r1.get() != r2.get() || r1->n_tokens != 8) {
            std::fprintf(stderr, "FAIL T8a: expected 1 joined waiter and 1 encode call, got waiters=%zu calls=%d\n",
                         joined_waiters, encode_calls.load());
            return false;
        }
    }

    // 8b: Byte limit strictly respected, least-recently-used evicted first.
    {
        // Each fake image: 10 tokens * 32 bf16 (640 B) + 10 ints (40 B) = 680 bytes.
        const size_t one_img_bytes = 10u * 32u * sizeof(uint16_t) + 10u * sizeof(int);
        const size_t max_bytes = 2u * one_img_bytes;  // holds at most 2 images
        NcImageCache cache(max_bytes);
        int encode_calls = 0;

        auto fetch = [&](const std::string& name, int n_tok = 10) -> std::shared_ptr<const NcEncodedImage> {
            const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(name.data()), name.size());
            std::string err;
            return cache.get_or_encode(
                h,
                [&](std::vector<uint16_t>& bf16, int& ntok, std::string&) {
                    ++encode_calls;
                    ntok = n_tok;
                    bf16.assign((size_t)n_tok * 32u, (uint16_t)0x3F80u);
                    return true;
                },
                err);
        };

        auto a = fetch("img_A");
        auto b = fetch("img_B");
        if (encode_calls != 2 || cache.entry_count() != 2 || cache.bytes_used() != max_bytes) {
            std::fprintf(stderr, "FAIL T8b: expected 2 entries using %zu B, got %zu entries %zu B\n",
                         max_bytes, cache.entry_count(), cache.bytes_used());
            return false;
        }

        // Touch A -> A becomes MRU, B becomes LRU.
        auto a_hit = fetch("img_A");
        if (encode_calls != 2 || a_hit.get() != a.get()) {
            std::fprintf(stderr, "FAIL T8b: expected cache hit on img_A\n");
            return false;
        }

        // Insert C -> must evict B (LRU) and keep A and C.
        auto c = fetch("img_C");
        if (encode_calls != 3 || cache.entry_count() != 2 || cache.bytes_used() > max_bytes || !c) {
            std::fprintf(stderr, "FAIL T8b: byte limit violated after inserting C (bytes=%zu max=%zu)\n",
                         cache.bytes_used(), max_bytes);
            return false;
        }
        // A must still be a cache hit.
        auto a_still = fetch("img_A");
        if (encode_calls != 3 || a_still.get() != a.get()) {
            std::fprintf(stderr, "FAIL T8b: MRU img_A should not have been evicted\n");
            return false;
        }
        // B must have been evicted (miss -> encode_calls becomes 4).
        auto b_miss = fetch("img_B");
        if (encode_calls != 4 || !b_miss || cache.bytes_used() > max_bytes) {
            std::fprintf(stderr, "FAIL T8b: LRU img_B should have been evicted\n");
            return false;
        }
        // Oversized image (> max_bytes) succeeds without exceeding cache byte limit.
        auto huge = fetch("img_HUGE", 50);
        if (!huge || huge->n_tokens != 50 || cache.bytes_used() > max_bytes) {
            std::fprintf(stderr, "FAIL T8b: oversized image exceeded byte limit (%zu > %zu)\n",
                         cache.bytes_used(), max_bytes);
            return false;
        }
    }
    return true;
}

// Test 9 (F1): Picture store smaller than a chat's pictures.
//   - Store holds 2 pictures; chat has 5 pictures; second request adding a 6th picture encodes EXACTLY 1.
//   - If the engine reuses less than the router said, missing pictures are still encoded.
//   - Shared nc_vision_grid_for_size matches Pixtral rounding (1024x1024 -> 1405 tokens).
//   - nc_decode_base64 stops at '=' padding (N1).
bool test_9_lazy_encode_small_cache_5_plus_1() {
    std::printf("[nc_seats_test] Test 9 (F1): 2-picture store, 5-picture chat, +6th encodes exactly 1...\n");

    // 9a: Verify shared vision grid sizing matches Pixtral formula (1024x1024 -> 1036x1036 -> 37x37+36 = 1405).
    const NcVisionGridSpec g1024 = nc_vision_grid_for_size(1024, 1024, 1540, 14, 2, true);
    if (g1024.dst_w != 1036 || g1024.dst_h != 1036 || g1024.mw != 37 || g1024.mh != 37 || g1024.n_tokens != 1405) {
        std::fprintf(stderr, "FAIL T9a: expected 1024x1024 -> 1405 tokens, got %d (dst=%dx%d)\n",
                     g1024.n_tokens, g1024.dst_w, g1024.dst_h);
        return false;
    }

    // 9b: Verify nc_decode_base64 stops at '=' padding (N1).
    {
        const std::string padded = "QQ==AAAA";
        const auto dec = nc_decode_base64(padded.data(), padded.size());
        if (dec.size() != 1 || dec[0] != (uint8_t)'A') {
            std::fprintf(stderr, "FAIL T9b: nc_decode_base64 did not stop at '=' padding (got %zu bytes)\n", dec.size());
            return false;
        }
    }

    // 9c: Store holds 2 pictures, chat has 5 pictures, second request adds 6th -> encodes EXACTLY 1!
    const TekkenTokenizer tok = make_byte_tokenizer();
    const int kToksPerImg = 8;
    const int kDim = 16;
    const size_t one_img_bytes = (size_t)kToksPerImg * (size_t)kDim * sizeof(uint16_t) + (size_t)kToksPerImg * sizeof(int);
    NcImageCache cache(2u * one_img_bytes);  // holds at most 2 pictures

    auto make_meta = [&](const std::string& tag) -> NcImageMeta {
        NcImageMeta m;
        m.raw_bytes.assign(tag.begin(), tag.end());
        m.hash = nc_sha256(m.raw_bytes.data(), m.raw_bytes.size());
        m.n_tokens = kToksPerImg;
        return m;
    };

    auto build_n_pic_chat = [&](int n_pics, std::vector<int>& out_ids, std::vector<NcImageSpan>& out_spans) -> bool {
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.push_back({"system", "shared sys", "", {}, {}});
        std::vector<NcImageMeta> metas;
        for (int i = 0; i < n_pics; ++i) {
            TekkenTokenizer::ChatMessage u;
            u.role = "user";
            u.parts = {{false, "turn-" + std::to_string(i), -1}, {true, "", i}};
            msgs.push_back(std::move(u));
            metas.push_back(make_meta("PICTURE_PAYLOAD_" + std::to_string(i)));
            if (i + 1 < n_pics) {
                msgs.push_back({"assistant", "reply-" + std::to_string(i), "", {}, {}});
            }
        }
        auto raw = tok.encode_chat_v15_messages(msgs, "low");
        std::string err;
        return nc_expand_image_placeholders(raw, TekkenTokenizer::ID_IMG, TekkenTokenizer::ID_IMG_END,
                                            metas, out_ids, out_spans, err);
    };

    int encode_calls = 0;
    auto encode_raw = [&](const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& bf16,
                          int& ntok, std::string& eerr, bool& bad_in) -> bool {
        bad_in = false;
        if (!raw || raw_len == 0) { bad_in = true; eerr = "empty"; return false; }
        ++encode_calls;
        ntok = kToksPerImg;
        bf16.assign((size_t)kToksPerImg * (size_t)kDim, (uint16_t)0x3F80u);
        return true;
    };

    // Request 1: 5 pictures on empty slot -> cache_n = 0 -> encodes 5 (cache retains only the last 2: pic 3 and pic 4).
    std::vector<int> ids5;
    std::vector<NcImageSpan> spans5;
    if (!build_n_pic_chat(5, ids5, spans5)) {
        std::fprintf(stderr, "FAIL T9c: build 5-pic chat failed\n");
        return false;
    }
    std::string err;
    bool cancelled = false, bad_in = false;
    if (!nc_encode_needed_image_spans(spans5, /*cache_n=*/0, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9c: request 1 encode failed: %s\n", err.c_str());
        return false;
    }
    if (encode_calls != 5 || cache.entry_count() != 2) {
        std::fprintf(stderr, "FAIL T9c: expected 5 encodes and 2 cached entries, got calls=%d entries=%zu\n",
                     encode_calls, cache.entry_count());
        return false;
    }

    // Record slot 0 as holding the 5-picture chat + its reply.
    NcSlotRouter router(2);
    router.mark_busy(0, 1000);
    router.mark_idle(0, (int)ids5.size(), ids5, 2000);
    router.set_checkpoints(0, {ids5});

    // Request 2: same 5 pictures + 6th picture!
    // Without lazy encoding, pics 0..4 would thrash the 2-pic LRU and cause 6 encodes.
    // With F1, router matches slot 0 (reusing all of ids5), and nc_encode_needed_image_spans encodes EXACTLY 1!
    std::vector<int> ids6;
    std::vector<NcImageSpan> spans6;
    if (!build_n_pic_chat(6, ids6, spans6)) {
        std::fprintf(stderr, "FAIL T9c: build 6-pic chat failed\n");
        return false;
    }
    const auto dec = router.select_slot(ids6.data(), (int)ids6.size(), 3000);
    if (dec.slot_id != 0 || dec.matched_prefix != (int)ids5.size()) {
        std::fprintf(stderr, "FAIL T9c: expected slot 0 reuse=%zu, got slot=%d pfx=%d\n",
                     ids5.size(), dec.slot_id, dec.matched_prefix);
        return false;
    }

    encode_calls = 0;
    if (!nc_encode_needed_image_spans(spans6, /*cache_n=*/dec.matched_prefix, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9c: request 2 encode failed: %s\n", err.c_str());
        return false;
    }
    if (encode_calls != 1) {
        std::fprintf(stderr, "FAIL T9c: expected EXACTLY 1 encode for 6th picture, got %d\n", encode_calls);
        return false;
    }
    // Verify earlier spans stayed unencoded (not fetched) with raw_bytes released, and span 5 is encoded.
    for (int i = 0; i < 5; ++i) {
        if (spans6[(size_t)i].img != nullptr || !spans6[(size_t)i].raw_bytes.empty()) {
            std::fprintf(stderr, "FAIL T9c: reused span %d should not be fetched or retain raw_bytes\n", i);
            return false;
        }
    }
    if (!spans6[5].img || !spans6[5].raw_bytes.empty()) {
        std::fprintf(stderr, "FAIL T9c: new span 5 must be encoded and release raw_bytes\n");
        return false;
    }

    // 9d: Engine reuses LESS than router said (e.g. cache_n only covers pics 0..2):
    //     missing tail pics 3, 4, 5 must all be populated (cache hits for 4 & 5, 1 encode for evicted pic 3).
    std::vector<int> ids6b;
    std::vector<NcImageSpan> spans6b;
    if (!build_n_pic_chat(6, ids6b, spans6b)) return false;
    const int partial_cache_n = spans6b[2].start_pos + spans6b[2].len + 1;
    encode_calls = 0;
    if (!nc_encode_needed_image_spans(spans6b, partial_cache_n, cache, encode_raw,
                                      []() { return false; }, err, cancelled, bad_in)) {
        std::fprintf(stderr, "FAIL T9d: partial reuse encode failed: %s\n", err.c_str());
        return false;
    }
    // Cache held pics 4 and 5 after step 9c; pic 3 was evicted so pic 3 encodes (evicting 4), then pic 4 encodes,
    // pic 5 hits -> all three spans 3, 4, 5 MUST have valid `img` pointers!
    if (!spans6b[3].img || !spans6b[4].img || !spans6b[5].img || encode_calls < 1) {
        std::fprintf(stderr, "FAIL T9d: missing tail pictures were not encoded on shorter engine reuse\n");
        return false;
    }
    return true;
}

// Test 10 (F2): --pipeline 1 steady-loop drain counter using NcSeatQueue::can_admit_now.
//   - Waiter not due causes 0 drains over many ticks.
//   - Waiter that becomes due causes exactly 1 drain and is admitted.
//   - Cancelled waiter causes at most 1 drain (both atomic-cancel before due = 0, and due-then-cancelled = 1).
//   - Own slot becoming idle causes exactly 1 drain.
bool test_10_pipeline_steady_loop_drain_counts() {
    std::printf("[nc_seats_test] Test 10 (F2): --pipeline 1 steady-loop drain counts...\n");

    auto c1 = make_chat_prompt(3000, 1, 1, 32);
    auto c2 = make_chat_prompt(3000, 2, 1, 32);
    auto c3 = make_chat_prompt(3000, 3, 1, 32);
    auto c4 = make_chat_prompt(3000, 4, 1, 32);
    auto c1_next = make_chat_prompt(3000, 1, 2, 32);

    // Helper simulating one steady-state pipeline tick + admission pass on drain.
    auto run_tick = [&](NcSlotRouter& r, NcSeatQueue& q, int64_t t, int& drains,
                        NcSeatAdmission& last_adm, const std::function<void()>& on_drain_prune = nullptr) {
        last_adm = NcSeatAdmission{};
        if (r.idle_count() > 0 && q.can_admit_now(r, t)) {
            ++drains;
            if (on_drain_prune) on_drain_prune();
            last_adm = q.admit_next(r, t);
            if (last_adm.admitted) {
                r.mark_busy(last_adm.decision.slot_id, t);
            }
        }
    };

    // 10a: Waiter not due causes 0 drains over 500 ticks; becomes due at 30.0 s -> exactly 1 drain.
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        // Slots 0 & 1 are busy (decoding in --pipeline 1); slot 2 is idle holding c1 since t=10000.
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c1.size(), c1, 10000);

        std::atomic<bool> cancel3{false};
        q.enqueue(100, c3.data(), (int)c3.size(), 12000, &cancel3);

        int drains = 0;
        NcSeatAdmission adm;
        // 500 ticks from t=12000 to t=39944 (slot 2 quiet < 30 s, wait < 120 s): MUST cause 0 drains!
        for (int k = 0; k < 500; ++k) {
            const int64_t t = 12000 + (int64_t)k * 55;
            run_tick(r, q, t, drains, adm);
        }
        if (drains != 0 || q.size() != 1) {
            std::fprintf(stderr, "FAIL T10a: non-due waiter caused %d drains (expected 0)\n", drains);
            return false;
        }
        // At t=40000 (slot 2 quiet == 30.0 s): MUST cause exactly 1 drain and admit req 100 on slot 2!
        run_tick(r, q, 40000, drains, adm);
        if (drains != 1 || !adm.admitted || adm.req_id != 100 || adm.decision.slot_id != 2) {
            std::fprintf(stderr, "FAIL T10a: due waiter expected 1 drain + admit on slot 2, got drains=%d adm=%d\n",
                         drains, (int)adm.admitted);
            return false;
        }
        // Subsequent ticks with empty queue cause 0 more drains.
        for (int k = 0; k < 100; ++k) {
            run_tick(r, q, 40050 + k * 50, drains, adm);
        }
        if (drains != 1) {
            std::fprintf(stderr, "FAIL T10a: empty queue caused extra drains (%d)\n", drains);
            return false;
        }
    }

    // 10b: Cancelled waiter causes at most 1 drain (subcase 1: atomic cancel before due -> 0 drains;
    //      subcase 2: cancelled right after becoming due before step 2 -> 1 drain, dropped, 0 further drains).
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c1.size(), c1, 10000);

        std::atomic<bool> cancel_early{false};
        q.enqueue(200, c3.data(), (int)c3.size(), 12000, &cancel_early);
        cancel_early.store(true, std::memory_order_release);

        int drains = 0;
        NcSeatAdmission adm;
        for (int k = 0; k < 200; ++k) {
            run_tick(r, q, 40000 + k * 500, drains, adm);
        }
        if (drains > 1) {
            std::fprintf(stderr, "FAIL T10b1: early-cancelled waiter caused %d drains (must be <= 1)\n", drains);
            return false;
        }

        // Subcase 2: waiter without atomic pointer cancelled in the drain pass -> exactly 1 drain, never repeats.
        q.clear();
        q.enqueue(201, c4.data(), (int)c4.size(), 12000, nullptr);
        drains = 0;
        bool client_gone = true;
        for (int k = 0; k < 200; ++k) {
            run_tick(r, q, 40000 + k * 500, drains, adm, [&]() {
                if (client_gone) q.cancel(201);
            });
        }
        if (drains != 1 || !q.empty()) {
            std::fprintf(stderr, "FAIL T10b2: cancelled waiter expected 1 drain and drop, got drains=%d rem=%zu\n",
                         drains, q.size());
            return false;
        }
    }

    // 10c: Live waiter behind a cancelled head is admitted on exactly 1 drain, and own-slot becoming idle
    //      admits on exactly 1 drain.
    {
        NcSlotRouter r(3);
        NcSeatQueue q;
        r.mark_busy(0, 0);
        r.mark_busy(1, 0);
        r.mark_busy(2, 0); r.mark_idle(2, (int)c2.size(), c2, 10000);

        std::atomic<bool> cancel_head{true};
        std::atomic<bool> cancel_live{false};
        q.enqueue(300, c3.data(), (int)c3.size(), 11000, &cancel_head);
        q.enqueue(301, c4.data(), (int)c4.size(), 12000, &cancel_live);

        int drains = 0;
        NcSeatAdmission adm;
        run_tick(r, q, 40000, drains, adm);
        if (drains != 1 || !adm.admitted || adm.req_id != 301 || adm.decision.slot_id != 2) {
            std::fprintf(stderr, "FAIL T10c: live waiter behind cancelled head expected 1 drain + admit 301\n");
            return false;
        }

        // Own slot (slot 0) finishes -> c1_next waiting behind gets admitted on 1 drain even at quiet=0.
        std::atomic<bool> cancel_own{false};
        q.enqueue(302, c1_next.data(), (int)c1_next.size(), 41000, &cancel_own);
        // All slots busy -> 0 drains.
        run_tick(r, q, 42000, drains, adm);
        if (drains != 1) {
            std::fprintf(stderr, "FAIL T10c: must not drain while all slots busy\n");
            return false;
        }
        // Slot 0 finishes with c1 -> now idle -> own slot admits immediately on 1 drain!
        r.mark_idle(0, (int)c1.size(), c1, 42000);
        run_tick(r, q, 42000, drains, adm);
        if (drains != 2 || !adm.admitted || adm.req_id != 302 || adm.decision.slot_id != 0) {
            std::fprintf(stderr, "FAIL T10c: own slot finishing must admit req 302 on 1 drain\n");
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 11 (S1): Probed image size normalization matches stbi_load_from_memory.
// ---------------------------------------------------------------------------
bool test_11_probed_image_size_normalization() {
    const uint8_t bmp_hdr[2] = {'B', 'M'};
    const uint8_t png_hdr[4] = {0x89u, 'P', 'N', 'G'};
    std::string err;

    // Top-down Windows BMP reports negative height from stbi_info_from_memory -> normalized to +height.
    {
        int w = 1024, h = -1024;
        if (!nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: top-down BMP rejected: %s\n", err.c_str());
            return false;
        }
        if (w != 1024 || h != 1024) {
            std::fprintf(stderr, "FAIL T11: top-down BMP normalized to %dx%d, expected 1024x1024\n", w, h);
            return false;
        }
        const auto g_td = nc_vision_grid_for_size(w, h, 1540, 14, 2, true);
        const auto g_bu = nc_vision_grid_for_size(1024, 1024, 1540, 14, 2, true);
        if (g_td.n_tokens <= 0 || g_td.n_tokens != g_bu.n_tokens) {
            std::fprintf(stderr, "FAIL T11: top-down BMP grid token mismatch (%d vs %d)\n",
                         g_td.n_tokens, g_bu.n_tokens);
            return false;
        }
    }

    // Non-BMP negative height must be rejected.
    {
        int w = 1024, h = -1024;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: non-BMP negative height was not rejected\n");
            return false;
        }
    }

    // Top-down BMP with INT32_MIN height must be rejected without UB.
    {
        int w = 64, h = (-2147483647 - 1);
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: BMP INT32_MIN height was not rejected\n");
            return false;
        }
    }

    // Zero or negative width must be rejected.
    {
        int w = 0, h = 64;
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: zero width was not rejected\n");
            return false;
        }
        w = -16; h = 64;
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: negative width was not rejected\n");
            return false;
        }
    }

    // Dimensions exceeding STBI_MAX_DIMENSIONS (kNcStbiMaxDim = 1 << 24) must be rejected; boundary passes.
    {
        int w = kNcStbiMaxDim + 1, h = 64;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized width > kNcStbiMaxDim was not rejected\n");
            return false;
        }
        w = 64; h = kNcStbiMaxDim + 1;
        if (nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized height > kNcStbiMaxDim was not rejected\n");
            return false;
        }
        w = 64; h = -(kNcStbiMaxDim + 1);
        if (nc_normalize_probed_image_size(bmp_hdr, sizeof(bmp_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: oversized negative BMP height was not rejected\n");
            return false;
        }
        w = kNcStbiMaxDim; h = 64;
        if (!nc_normalize_probed_image_size(png_hdr, sizeof(png_hdr), w, h, err)) {
            std::fprintf(stderr, "FAIL T11: exact kNcStbiMaxDim boundary rejected: %s\n", err.c_str());
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 12 (S2): Single-flight concurrent followers receive leader's bad_input classification.
// ---------------------------------------------------------------------------
bool test_12_single_flight_follower_bad_input() {
    auto run_case = [](bool leader_sets_bad_input, const char* label) -> bool {
        NcImageCache cache(4 * 1024 * 1024);
        const std::string raw = std::string("corrupt-payload-") + label;
        const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());

        std::atomic<int> encode_calls{0};
        std::atomic<bool> leader_entered{false};

        std::shared_ptr<const NcEncodedImage> r1, r2;
        std::string err1, err2;
        bool bad1 = !leader_sets_bad_input;
        bool bad2 = !leader_sets_bad_input;

        auto make_fn = [&](bool& bad_out) {
            return [&](std::vector<uint16_t>&, int&, std::string& e) -> bool {
                encode_calls.fetch_add(1, std::memory_order_relaxed);
                leader_entered.store(true, std::memory_order_release);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (cache.inflight_waiters() < 1 &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::yield();
                }
                bad_out = leader_sets_bad_input;
                e = leader_sets_bad_input ? "stbi_load_from_memory failed" : "vision CUDA error";
                return false;
            };
        };

        std::thread t1([&]() {
            r1 = cache.get_or_encode(h, make_fn(bad1), err1, &bad1);
        });
        while (!leader_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t2([&]() {
            r2 = cache.get_or_encode(h, make_fn(bad2), err2, &bad2);
        });
        t1.join();
        t2.join();

        if (encode_calls.load() != 1) {
            std::fprintf(stderr, "FAIL T12 (%s): expected 1 encode call, got %d\n",
                         label, encode_calls.load());
            return false;
        }
        if (r1 != nullptr || r2 != nullptr) {
            std::fprintf(stderr, "FAIL T12 (%s): expected nullptr results on failure\n", label);
            return false;
        }
        if (bad1 != leader_sets_bad_input || bad2 != leader_sets_bad_input) {
            std::fprintf(stderr, "FAIL T12 (%s): bad_input mismatch leader=%d follower=%d expected=%d\n",
                         label, (int)bad1, (int)bad2, (int)leader_sets_bad_input);
            return false;
        }
        if (err1.empty() || err2 != err1) {
            std::fprintf(stderr, "FAIL T12 (%s): error propagation mismatch ('%s' vs '%s')\n",
                         label, err1.c_str(), err2.c_str());
            return false;
        }
        return true;
    };

    if (!run_case(true, "bad_input_400")) return false;
    if (!run_case(false, "encoder_err_500")) return false;

    // Also verify end-to-end through nc_encode_needed_image_spans with two concurrent requests.
    {
        NcImageCache cache(4 * 1024 * 1024);
        const std::vector<uint8_t> raw = {'B', 'A', 'D', 'I', 'M', 'G'};
        const NcImageHash h = nc_sha256(raw.data(), raw.size());

        std::vector<NcImageSpan> spans1(1), spans2(1);
        spans1[0].start_pos = 10; spans1[0].len = 16; spans1[0].hash = h; spans1[0].raw_bytes = raw;
        spans2[0].start_pos = 10; spans2[0].len = 16; spans2[0].hash = h; spans2[0].raw_bytes = raw;

        std::atomic<int> encode_calls{0};
        std::atomic<bool> leader_entered{false};
        bool ok1 = true, ok2 = true;
        bool canc1 = false, canc2 = false;
        bool bad1 = false, bad2 = false;
        std::string err1, err2;

        auto encode_raw = [&](const uint8_t*, size_t, std::vector<uint16_t>&, int&,
                              std::string& e, bool& out_bad) -> bool {
            encode_calls.fetch_add(1, std::memory_order_relaxed);
            leader_entered.store(true, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (cache.inflight_waiters() < 1 &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            out_bad = true;
            e = "corrupt image bytes";
            return false;
        };

        std::thread t1([&]() {
            ok1 = nc_encode_needed_image_spans(spans1, 0, cache, encode_raw,
                                               []() { return false; }, err1, canc1, bad1);
        });
        while (!leader_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t2([&]() {
            ok2 = nc_encode_needed_image_spans(spans2, 0, cache, encode_raw,
                                               []() { return false; }, err2, canc2, bad2);
        });
        t1.join();
        t2.join();

        if (encode_calls.load() != 1 || ok1 || ok2 || canc1 || canc2 || !bad1 || !bad2) {
            std::fprintf(stderr,
                         "FAIL T12 (spans): calls=%d ok=(%d,%d) canc=(%d,%d) bad=(%d,%d)\n",
                         encode_calls.load(), (int)ok1, (int)ok2, (int)canc1, (int)canc2,
                         (int)bad1, (int)bad2);
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Test 13 (S3): NcSeatQueue caches own-slot token checks per router version and
//               re-checks immediately on router/queue change.
// ---------------------------------------------------------------------------
bool test_13_seat_queue_version_cached_own_slot() {
    auto chatA  = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/1, 100);
    auto chatA2 = make_chat_prompt(29000, /*chat_id=*/1, /*turns=*/2, 100);
    auto chatC  = make_chat_prompt(29000, /*chat_id=*/3, /*turns=*/1, 100);
    auto wait1  = make_chat_prompt(29000, /*chat_id=*/4, /*turns=*/1, 100);
    auto wait2  = make_chat_prompt(29000, /*chat_id=*/5, /*turns=*/1, 100);
    auto wait4  = make_chat_prompt(29000, /*chat_id=*/6, /*turns=*/1, 100);

    NcSlotRouter r(3);
    r.mark_busy(0, 0);  // chatA currently running on slot 0
    r.mark_busy(1, 0);  // another chat currently running on slot 1
    r.mark_busy(2, 0);
    r.mark_idle(2, (int)chatC.size(), chatC, 10000);

    NcSeatQueue q;
    q.enqueue(1, wait1.data(),  (int)wait1.size(),  10100);
    q.enqueue(2, chatA2.data(), (int)chatA2.size(), 10200);  // own slot is busy on slot 0
    q.enqueue(3, wait2.data(),  (int)wait2.size(),  10300);

    r.reset_debug_own_token_comparisons();

    // First tick populates per-entry own-slot cache for current router version.
    if (q.can_admit_now(r, 10500)) {
        std::fprintf(stderr, "FAIL T13: unexpected admission on initial protected tick\n");
        return false;
    }
    const uint64_t cmps0 = r.debug_own_token_comparisons();
    if (cmps0 == 0) {
        std::fprintf(stderr, "FAIL T13: expected >0 token comparisons on first scan\n");
        return false;
    }

    // 500 steady ticks with no router/queue change must do ZERO token comparisons.
    for (int k = 1; k <= 500; ++k) {
        if (q.can_admit_now(r, 10500 + k * 15)) {
            std::fprintf(stderr, "FAIL T13: unexpected admission on steady tick %d\n", k);
            return false;
        }
    }
    if (r.debug_own_token_comparisons() != cmps0) {
        std::fprintf(stderr, "FAIL T13: steady ticks repeated token comparisons (%llu -> %llu)\n",
                     (unsigned long long)cmps0,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    // Enqueueing a 4th waiter scans only the new entry, then subsequent steady ticks do 0 comparisons.
    q.enqueue(4, wait4.data(), (int)wait4.size(), 18100);
    if (q.can_admit_now(r, 18200)) {
        std::fprintf(stderr, "FAIL T13: unexpected admission after enqueueing 4th waiter\n");
        return false;
    }
    const uint64_t cmps1 = r.debug_own_token_comparisons();
    if (cmps1 <= cmps0) {
        std::fprintf(stderr, "FAIL T13: newly enqueued waiter was not scanned\n");
        return false;
    }
    for (int k = 1; k <= 200; ++k) {
        if (q.can_admit_now(r, 18200 + k * 5)) {
            std::fprintf(stderr, "FAIL T13: unexpected admission on post-enqueue steady tick %d\n", k);
            return false;
        }
    }
    if (r.debug_own_token_comparisons() != cmps1) {
        std::fprintf(stderr, "FAIL T13: post-enqueue steady ticks repeated comparisons (%llu -> %llu)\n",
                     (unsigned long long)cmps1,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    // Slot 0 finishes chatA -> router version bumps -> VERY NEXT tick finds chatA2's own slot!
    r.mark_idle(0, (int)chatA.size(), chatA, 19500);
    if (!q.can_admit_now(r, 19500)) {
        std::fprintf(stderr, "FAIL T13: can_admit_now missed own slot becoming idle on next tick\n");
        return false;
    }
    const uint64_t cmps2 = r.debug_own_token_comparisons();
    if (cmps2 <= cmps1) {
        std::fprintf(stderr, "FAIL T13: router state change did not trigger own-slot re-check\n");
        return false;
    }

    const NcSeatAdmission adm = q.admit_next(r, 19500);
    if (!adm.admitted || adm.req_id != 2 || adm.decision.slot_id != 0) {
        std::fprintf(stderr, "FAIL T13: admit_next disagreed with can_admit_now (admitted=%d req=%llu slot=%d)\n",
                     (int)adm.admitted, (unsigned long long)adm.req_id, adm.decision.slot_id);
        return false;
    }
    // admit_next on the same router version reuses the cached Pass 1 result without re-scanning.
    if (r.debug_own_token_comparisons() != cmps2) {
        std::fprintf(stderr, "FAIL T13: admit_next unnecessarily re-scanned after can_admit_now (%llu -> %llu)\n",
                     (unsigned long long)cmps2,
                     (unsigned long long)r.debug_own_token_comparisons());
        return false;
    }

    return true;
}

int btok(unsigned char b) { return 1000 + (int)b; }

bool test_26_think_limit_off() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(0, 5, &tok, &n_ids, &e_ids);
    std::vector<int> seq = {TekkenTokenizer::ID_THINK};
    for (int i = 0; i < 20; ++i) seq.push_back(btok(i % 2 ? '\n' : 'a'));
    seq.push_back(TekkenTokenizer::ID_THINK_END);
    seq.push_back(btok('Z'));
    for (int id : seq) {
        if (lim.next(id) != id) {
            std::fprintf(stderr, "FAIL T26: budget=0 modified token %d\n", id);
            return false;
        }
    }
    if (lim.triggered()) {
        std::fprintf(stderr, "FAIL T26: budget=0 should not trigger\n");
        return false;
    }
    return true;
}

int add_piece_tok(TekkenTokenizer& tok, const std::string& piece) {
    const int id = tok.vocab_size++;
    tok.id_to_bytes.push_back(piece);
    tok.is_control.push_back(false);
    return id;
}

bool feed_bytes(NcThinkLimit& lim, const std::string& s) {
    for (unsigned char c : s) {
        if (lim.next(btok(c)) != btok(c)) return false;
    }
    return true;
}

bool expect_seq(NcThinkLimit& lim, const std::vector<int>& seq, int dummy_in) {
    for (int exp : seq) {
        if (lim.next(dummy_in) != exp) return false;
    }
    return true;
}

bool test_27_think_limit_self_stop_before_and_after_nudge() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUD");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");

    {
        NcThinkLimit lim(20, 5, &tok, &n_ids, &e_ids);
        std::vector<int> in = {TekkenTokenizer::ID_THINK, btok('a'), btok('\n'), TekkenTokenizer::ID_THINK_END};
        for (int i = 0; i < 20; ++i) in.push_back(btok('\n'));
        in.push_back(btok('A'));
        for (int id : in) {
            if (lim.next(id) != id) {
                std::fprintf(stderr, "FAIL T27a: self-stop before nudge altered token\n");
                return false;
            }
        }
        if (lim.triggered()) {
            std::fprintf(stderr, "FAIL T27a: should not trigger\n");
            return false;
        }
    }

    {
        NcThinkLimit lim(20, 5, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        for (int i = 0; i < 14; ++i) {
            if (lim.next(btok('a')) != btok('a')) return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T27b: nudge after_nl mismatch\n");
            return false;
        }
        if (lim.next(btok('k')) != btok('k')) {
            std::fprintf(stderr, "FAIL T27b: expected free token after nudge\n");
            return false;
        }
        if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) {
            std::fprintf(stderr, "FAIL T27b: self [/THINK] after nudge should win\n");
            return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (lim.next(btok('Z')) != btok('Z')) return false;
        if (lim.nudge_at != 15 || lim.closed_at != 0 || lim.last_thinking_tokens() != 16) {
            std::fprintf(stderr, "FAIL T27b: expected nudge=15 closed=0 thinking=16, got %d %d %d\n",
                         lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
            return false;
        }
    }

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (lim.next(btok('a')) != btok('a')) return false;
        if (lim.next(btok('\n')) != btok('\n')) return false;
        if (lim.next(TekkenTokenizer::ID_EOS) != TekkenTokenizer::ID_EOS) {
            std::fprintf(stderr, "FAIL T27c: EOS should win when nothing is being forced\n");
            return false;
        }
        if (lim.closed_at != 0) {
            std::fprintf(stderr, "FAIL T27c: closed_at should be 0 on EOS\n");
            return false;
        }
    }
    return true;
}

bool test_28_think_limit_end_forced() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUDGE");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");
    NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    for (int i = 0; i < 5; ++i) {
        if (lim.next(btok('a')) != btok('a')) return false;
    }
    if (lim.next(btok('\n')) != btok('\n')) return false;
    if (!expect_seq(lim, n_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T28: nudge mismatch\n");
        return false;
    }
    if (!feed_bytes(lim, "b\nb\n")) {
        std::fprintf(stderr, "FAIL T28: expected 4 free tokens (including safe point) after nudge before budget 10\n");
        return false;
    }
    if (!expect_seq(lim, e_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T28: end mismatch\n");
        return false;
    }
    if (lim.next(btok('A')) != btok('A')) {
        std::fprintf(stderr, "FAIL T28: answer token altered\n");
        return false;
    }
    if (lim.nudge_at != 6 || lim.closed_at != 10 || lim.last_thinking_tokens() != 10) {
        std::fprintf(stderr, "FAIL T28: expected nudge=6 closed=10 thinking=10, got %d %d %d\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
        return false;
    }
    return true;
}

bool test_29_think_limit_second_block_fresh_count() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "R"}});
    NcThinkLimit lim(12, 2, &tok, &n_ids, &e_ids, &stages, 1);

    auto run_block = [&]() -> bool {
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, stages[0].text.after_nl, btok('q'))) return false;
        if (!feed_bytes(lim, "aaaa\n")) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('q'))) return false;
        if (!feed_bytes(lim, "b\n")) return false;
        if (!expect_seq(lim, e_ids.after_nl, btok('q'))) return false;
        return true;
    };

    if (!run_block()) {
        std::fprintf(stderr, "FAIL T29: first block failed\n");
        return false;
    }
    if (lim.next(btok('X')) != btok('X') || lim.next(btok('Y')) != btok('Y')) {
        std::fprintf(stderr, "FAIL T29: tokens between blocks altered\n");
        return false;
    }
    if (!run_block()) {
        std::fprintf(stderr, "FAIL T29: second block did not start fresh\n");
        return false;
    }
    if (lim.revisit_at.size() != 2 || lim.revisit_at[0] != 5 || lim.revisit_at[1] != 5) {
        std::fprintf(stderr, "FAIL T29: expected revisit_at={5,5}, got size=%zu\n", lim.revisit_at.size());
        return false;
    }
    return true;
}

bool test_30_think_limit_wait_safe_and_cap_200() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        NcThinkLimit lim(3, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaa")) return false;
        if (lim.next(btok('b')) != btok('b')) {
            std::fprintf(stderr, "FAIL T30a: cut into line before newline\n");
            return false;
        }
        if (lim.next(btok('\n')) != btok('\n')) {
            std::fprintf(stderr, "FAIL T30a: newline token itself should pass\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('c'))) {
            std::fprintf(stderr, "FAIL T30a: should force after_nl after newline\n");
            return false;
        }
        if (lim.closed_at != 5) {
            std::fprintf(stderr, "FAIL T30a: expected closed_at=5, got %d\n", lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(3, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaa")) return false;
        for (int i = 0; i < 200; ++i) {
            if (lim.next(btok('x')) != btok('x')) {
                std::fprintf(stderr, "FAIL T30b: forced too early at wait %d\n", i);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_inline, btok('x'))) {
            std::fprintf(stderr, "FAIL T30b: did not force after_inline after 200 wait tokens\n");
            return false;
        }
        if (lim.closed_at != 203) {
            std::fprintf(stderr, "FAIL T30b: expected closed_at=203, got %d\n", lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_31_think_limit_wait_utf8_after_200() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "ab")) return false;
        for (int i = 0; i < 199; ++i) {
            if (lim.next(btok('x')) != btok('x')) return false;
        }
        if (lim.next(btok(0xF0)) != btok(0xF0)) return false;
        if (lim.next(btok(0x9F)) != btok(0x9F)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 2\n");
            return false;
        }
        if (lim.next(btok(0x98)) != btok(0x98)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 3\n");
            return false;
        }
        if (lim.next(btok(0x80)) != btok(0x80)) {
            std::fprintf(stderr, "FAIL T31a: cut mid-UTF8 byte 4\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_inline, btok('z'))) {
            std::fprintf(stderr, "FAIL T31a: should force after_inline once UTF-8 completes\n");
            return false;
        }
        if (lim.closed_at != 205) {
            std::fprintf(stderr, "FAIL T31a: expected closed_at=205, got %d\n", lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(2, 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "ab")) return false;
        for (int i = 0; i < 199; ++i) {
            if (lim.next(btok('x')) != btok('x')) return false;
        }
        if (lim.next(btok(0xF0)) != btok(0xF0)) return false;
        for (int i = 0; i < 4; ++i) {
            if (lim.next(btok(0xF0)) != btok(0xF0)) {
                std::fprintf(stderr, "FAIL T31b: forced before 4 UTF-8 wait tokens (%d)\n", i);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_inline, btok(0x80))) {
            std::fprintf(stderr, "FAIL T31b: did not force after 4 UTF-8 wait tokens\n");
            return false;
        }
        if (lim.closed_at != 206) {
            std::fprintf(stderr, "FAIL T31b: expected closed_at=206, got %d\n", lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_32_think_limit_think_end_during_forced_nudge() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUD");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "aaaaa\n")) return false;
    if (lim.next(btok('x')) != n_ids.after_nl[0]) return false;
    if (lim.next(TekkenTokenizer::ID_THINK_END) != n_ids.after_nl[1]) {
        std::fprintf(stderr, "FAIL T32: [/THINK] should be dropped while nudge is forced\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_EOS) != n_ids.after_nl[2]) {
        std::fprintf(stderr, "FAIL T32: EOS should be dropped while nudge is forced\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T32: [/THINK] after nudge finished should win\n");
        return false;
    }
    return true;
}

bool test_33_think_limit_budget_1() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    NcThinkLimit lim(1, 400, &tok, &n_ids, &e_ids);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (lim.next(btok('\n')) != btok('\n')) {
        std::fprintf(stderr, "FAIL T33: first token should pass with budget=1\n");
        return false;
    }
    if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T33: expected forced end after_nl\n");
        return false;
    }
    if (lim.nudge_at != 0 || lim.closed_at != 1) {
        std::fprintf(stderr, "FAIL T33: expected nudge=0 closed=1, got %d %d\n", lim.nudge_at, lim.closed_at);
        return false;
    }
    return true;
}

bool test_34_think_limit_nudge_ge_budget() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    for (int nudge_val : {5, 400}) {
        NcThinkLimit lim(5, nudge_val, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        for (int i = 0; i < 5; ++i) {
            if (lim.next(btok('\n')) != btok('\n')) {
                std::fprintf(stderr, "FAIL T34: unexpected force before budget (nudge=%d)\n", nudge_val);
                return false;
            }
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T34: expected end (not nudge) when nudge=%d >= budget=5\n", nudge_val);
            return false;
        }
        if (lim.nudge_at != 0 || lim.closed_at != 5) {
            std::fprintf(stderr, "FAIL T34: expected nudge=0 closed=5, got %d %d\n", lim.nudge_at, lim.closed_at);
            return false;
        }
    }
    return true;
}

bool test_35_think_limit_formatting_and_variants() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "Wrap up.   \t \n\n");
    if (tok.decode(n_ids.after_nl, false) != "Wrap up." ||
        tok.decode(n_ids.after_inline, false) != "\n\nWrap up.") {
        std::fprintf(stderr, "FAIL T35: nudge variants wrong: '%s' / '%s'\n",
                     tok.decode(n_ids.after_nl, false).c_str(),
                     tok.decode(n_ids.after_inline, false).c_str());
        return false;
    }
    auto e_ids = NcThinkLimit::encode_end(tok, "Done now.   \n");
    if (e_ids.after_nl.empty() || e_ids.after_nl.back() != TekkenTokenizer::ID_THINK_END ||
        e_ids.after_inline.empty() || e_ids.after_inline.back() != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T35: end must finish with [/THINK]\n");
        return false;
    }
    std::vector<int> e_nl_txt(e_ids.after_nl.begin(), e_ids.after_nl.end() - 1);
    std::vector<int> e_in_txt(e_ids.after_inline.begin(), e_ids.after_inline.end() - 1);
    if (tok.decode(e_nl_txt, false) != "Done now." ||
        tok.decode(e_in_txt, false) != "\n\nDone now.") {
        std::fprintf(stderr, "FAIL T35: end variants wrong: '%s' / '%s'\n",
                     tok.decode(e_nl_txt, false).c_str(),
                     tok.decode(e_in_txt, false).c_str());
        return false;
    }
    if (!NcThinkLimit::encode_nudge(tok, "   \n").empty()) {
        std::fprintf(stderr, "FAIL T35: whitespace-only nudge should be empty\n");
        return false;
    }
    auto e_blank = NcThinkLimit::encode_end(tok, "   \n");
    if (e_blank.after_nl.size() != 1 || e_blank.after_nl[0] != TekkenTokenizer::ID_THINK_END ||
        e_blank.after_inline.size() != 1 || e_blank.after_inline[0] != TekkenTokenizer::ID_THINK_END) {
        std::fprintf(stderr, "FAIL T35: whitespace-only end should be just [/THINK]\n");
        return false;
    }
    return true;
}

bool test_36_think_limit_safe_points() {
    TekkenTokenizer tok = make_byte_tokenizer();
    const int t_space_Next = add_piece_tok(tok, " Next");
    const int t_nl_Next = add_piece_tok(tok, "\nNext");
    const int t_ws_nl = add_piece_tok(tok, "  \n ");
    const int t_space_this = add_piece_tok(tok, " this");
    const int t_py = add_piece_tok(tok, "py");
    const int t_space_next = add_piece_tok(tok, " next");
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");

    auto check_trigger = [&](const std::string& prefix, int next_tok, bool expect_fire, bool expect_nl_variant, const char* label) -> bool {
        NcThinkLimit lim((int)prefix.size(), 0, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, prefix)) {
            std::fprintf(stderr, "FAIL T36 (%s): unexpected fire during prefix\n", label);
            return false;
        }
        const int got = lim.next(next_tok);
        if (!expect_fire) {
            if (got != next_tok) {
                std::fprintf(stderr, "FAIL T36 (%s): should NOT count as safe point\n", label);
                return false;
            }
            return true;
        }
        const auto& exp_seq = expect_nl_variant ? e_ids.after_nl : e_ids.after_inline;
        if (got != exp_seq[0]) {
            std::fprintf(stderr, "FAIL T36 (%s): expected safe point fire (first tok %d, got %d)\n", label, exp_seq[0], got);
            return false;
        }
        for (size_t i = 1; i < exp_seq.size(); ++i) {
            if (lim.next(btok('q')) != exp_seq[i]) {
                std::fprintf(stderr, "FAIL T36 (%s): variant mismatch at %zu\n", label, i);
                return false;
            }
        }
        return true;
    };

    if (!check_trigger("abc\n", btok('x'), true, true, "line end")) return false;
    if (!check_trigger("abc\n   \t", btok('x'), true, true, "line end with trailing spaces")) return false;
    if (!check_trigger("Done.", t_space_Next, true, false, "period + space Upper")) return false;
    if (!check_trigger("Done!", t_nl_Next, true, false, "bang + nl Upper")) return false;
    if (!check_trigger("Done?", t_ws_nl, true, false, "question + ws-with-nl")) return false;
    if (!check_trigger("He said \"Done.\"", t_space_Next, true, false, "period + closing quote")) return false;
    if (!check_trigger("(Done!)", t_space_Next, true, false, "bang + closing paren")) return false;
    if (!check_trigger("[Done?]", t_space_Next, true, false, "question + closing bracket")) return false;

    if (!check_trigger("version 1.", t_space_Next, false, false, "version 1. + space Upper")) return false;
    if (!check_trigger("version 1.", t_ws_nl, false, false, "version 1. + ws-with-nl")) return false;
    if (!check_trigger("e.g.", t_space_this, false, false, "e.g. this")) return false;
    if (!check_trigger("e.g.", t_space_Next, false, false, "e.g. Next")) return false;
    if (!check_trigger("Wait..", t_space_Next, false, false, "two periods + space Upper")) return false;
    if (!check_trigger("Done. ", btok('N'), true, false, "space as its own token + Upper")) return false;
    if (!check_trigger("x.", t_py, false, false, "x.py")) return false;
    if (!check_trigger("Done.", t_space_next, false, false, "period + lowercase")) return false;
    return true;
}

bool test_37_think_limit_reminder_not_counted() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "This is a twenty-byte reminder");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "Long take-back reminder text!!"}});
    NcThinkLimit lim(12, 4, &tok, &n_ids, &e_ids, &stages, 1);

    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "wait\n")) return false;
    if (!expect_seq(lim, stages[0].text.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: stage did not fire\n");
        return false;
    }
    if (!feed_bytes(lim, "aa\n")) return false;
    if (!expect_seq(lim, n_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: budget reminder did not fire at 8\n");
        return false;
    }
    if (!feed_bytes(lim, "bbb\n")) return false;
    if (!expect_seq(lim, e_ids.after_nl, btok('q'))) {
        std::fprintf(stderr, "FAIL T37: end did not fire at 12\n");
        return false;
    }
    if (lim.revisit_at.size() != 1 || lim.revisit_at[0] != 5 ||
        lim.nudge_at != 8 || lim.closed_at != 12 || lim.last_thinking_tokens() != 12) {
        std::fprintf(stderr, "FAIL T37: wrong counts (nudge=%d closed=%d thinking=%d)\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens());
        return false;
    }
    return true;
}

bool test_38_think_limit_end_wins_over_reminders() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "NUDGE");
    auto e_ids = NcThinkLimit::encode_end(tok, "END");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{2, "REV"}});

    {
        NcThinkLimit lim(10, 4, &tok, &n_ids, &e_ids);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaaaaaaaa\n")) {
            std::fprintf(stderr, "FAIL T38a: nudge should not force without safe point\n");
            return false;
        }
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38a: end should win at budget 10\n");
            return false;
        }
        if (lim.nudge_at != 0 || lim.closed_at != 10) {
            std::fprintf(stderr, "FAIL T38a: expected nudge=0 closed=10, got %d %d\n", lim.nudge_at, lim.closed_at);
            return false;
        }
    }

    {
        NcThinkLimit lim(10, 5, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, n_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38b: budget reminder should win over take-back reminder\n");
            return false;
        }
        if (lim.nudge_at != 5 || !lim.revisit_at.empty()) {
            std::fprintf(stderr, "FAIL T38b: expected nudge=5 and no revisit yet\n");
            return false;
        }
    }

    {
        NcThinkLimit lim(5, 0, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, e_ids.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T38c: end should win over take-back reminder\n");
            return false;
        }
        if (lim.closed_at != 5 || !lim.revisit_at.empty()) {
            std::fprintf(stderr, "FAIL T38c: expected closed=5 and no revisit\n");
            return false;
        }
    }
    return true;
}

bool test_39_think_limit_revisit_stages() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");

    {
        auto stages = NcThinkLimit::encode_revisit_stages(tok, {{15, "wait! Stop now"}, {35, "Final check"}});
        NcThinkLimit lim(200, 0, &tok, &n_ids, &e_ids, &stages, 2);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;

        if (!feed_bytes(lim, "wait. wait. \n")) {
            std::fprintf(stderr, "FAIL T39a: fired before N=15\n");
            return false;
        }
        if (!lim.revisit_at.empty()) return false;

        if (!feed_bytes(lim, "aa.\nwait\n")) {
            std::fprintf(stderr, "FAIL T39a: fired after only 1 hit (K=2)\n");
            return false;
        }
        if (!feed_bytes(lim, "actually\n")) {
            std::fprintf(stderr, "FAIL T39a: altered token before safe point\n");
            return false;
        }
        if (!expect_seq(lim, stages[0].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39a: stage 0 did not fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nperhaps\n")) {
            std::fprintf(stderr, "FAIL T39a: stage 1 fired after 1 hit (count not restarted or forced text scanned)\n");
            return false;
        }
        if (!feed_bytes(lim, "maybe\n")) {
            std::fprintf(stderr, "FAIL T39a: altered token before stage 1 safe point\n");
            return false;
        }
        if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39a: stage 1 did not fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nwait.\nactually.\nhmm.\n")) {
            std::fprintf(stderr, "FAIL T39a: fired after all stages exhausted\n");
            return false;
        }
        if (lim.revisit_at.size() != 2 || lim.revisit_at[0] != 31 || lim.revisit_at[1] != 46) {
            std::fprintf(stderr, "FAIL T39a: expected revisit_at={31,46}, got size=%zu\n", lim.revisit_at.size());
            return false;
        }
    }

    {
        auto stages = NcThinkLimit::encode_revisit_stages(tok, {{5, "S1"}, {10, "S2"}});
        NcThinkLimit lim(100, 0, &tok, &n_ids, &e_ids, &stages, 1);
        if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
        if (!feed_bytes(lim, "aaaaaaaaaa\n")) return false;
        if (!feed_bytes(lim, "wait\n")) return false;
        if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
            std::fprintf(stderr, "FAIL T39b: expected latest due stage S2 to fire\n");
            return false;
        }
        if (!feed_bytes(lim, "\nwait\nactually\n")) {
            std::fprintf(stderr, "FAIL T39b: should not fire again after latest stage\n");
            return false;
        }
        if (lim.revisit_at.size() != 1 || lim.revisit_at[0] != 16) {
            std::fprintf(stderr, "FAIL T39b: expected revisit_at={16}\n");
            return false;
        }
    }
    return true;
}

bool test_40_think_limit_revisit_sentence_start_and_split() {
    TekkenTokenizer tok = make_byte_tokenizer();
    const int t_bu = add_piece_tok(tok, "bu");
    const int t_t_wait_nl = add_piece_tok(tok, "t wait\n");
    const int t_ill_recall = add_piece_tok(tok, "I\xE2\x80\x99ll recall\n");
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{1, "S1"}, {2, "S2"}});

    NcThinkLimit lim(200, 0, &tok, &n_ids, &e_ids, &stages, 1);
    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;

    if (!feed_bytes(lim, "I will wait and actually check.\n")) {
        std::fprintf(stderr, "FAIL T40: mid-sentence phrases should not count\n");
        return false;
    }
    if (!lim.revisit_at.empty()) return false;

    if (lim.next(t_bu) != t_bu || lim.next(t_t_wait_nl) != t_t_wait_nl) {
        std::fprintf(stderr, "FAIL T40: split phrase tokens altered\n");
        return false;
    }
    if (!expect_seq(lim, stages[1].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: split phrase did not trigger stage\n");
        return false;
    }

    NcThinkLimit lim2(200, 0, &tok, &n_ids, &e_ids, &stages, 1);
    if (lim2.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (lim2.next(t_ill_recall) != t_ill_recall) return false;
    if (!expect_seq(lim2, stages[0].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: U+2019 \"i'll recall\" did not trigger\n");
        return false;
    }

    auto custom = NcThinkLimit::parse_revisit_phrases("Pivot Now|Change Track");
    NcThinkLimit lim3(200, 0, &tok, &n_ids, &e_ids, &stages, 1, &custom);
    if (lim3.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim3, "wait.\nactually.\n")) {
        std::fprintf(stderr, "FAIL T40: built-in phrase triggered when custom phrases set\n");
        return false;
    }
    if (!feed_bytes(lim3, "pivot now\n")) return false;
    if (!expect_seq(lim3, stages[1].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T40: custom phrase did not trigger\n");
        return false;
    }
    return true;
}

bool test_41_think_limit_revisit_without_budget() {
    TekkenTokenizer tok = make_byte_tokenizer();
    auto n_ids = NcThinkLimit::encode_nudge(tok, "N");
    auto e_ids = NcThinkLimit::encode_end(tok, "E");
    auto stages = NcThinkLimit::encode_revisit_stages(tok, {{5, "Stay focused"}});

    NcThinkLimit lim(0, 400, &tok, &n_ids, &e_ids, &stages, 1);
    if (!lim.enabled()) {
        std::fprintf(stderr, "FAIL T41: stages without budget must enable limiter\n");
        return false;
    }
    if (lim.next(TekkenTokenizer::ID_THINK) != TekkenTokenizer::ID_THINK) return false;
    if (!feed_bytes(lim, "aaaa\n")) return false;
    if (!feed_bytes(lim, "if so\n")) return false;
    if (!expect_seq(lim, stages[0].text.after_nl, btok('x'))) {
        std::fprintf(stderr, "FAIL T41: stage did not fire without budget\n");
        return false;
    }
    for (int i = 0; i < 300; ++i) {
        const int t = btok(i % 10 == 9 ? '\n' : 'z');
        if (lim.next(t) != t) {
            std::fprintf(stderr, "FAIL T41: unexpected force at %d without budget\n", i);
            return false;
        }
    }
    if (lim.next(TekkenTokenizer::ID_THINK_END) != TekkenTokenizer::ID_THINK_END) return false;
    if (!lim.triggered() || lim.nudge_at != 0 || lim.closed_at != 0 ||
        lim.revisit_at.size() != 1 || lim.revisit_at[0] != 11 ||
        lim.last_thinking_tokens() != 311 || lim.format_revisit_at() != "11") {
        std::fprintf(stderr, "FAIL T41: unexpected stats (nudge=%d closed=%d thinking=%d rev=%s)\n",
                     lim.nudge_at, lim.closed_at, lim.last_thinking_tokens(), lim.format_revisit_at().c_str());
        return false;
    }
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_1_new_chat_shared_29k_prefix_uses_empty_slot() && ok;
    ok = test_2_young_chats_do_not_share_slot() && ok;
    ok = test_3_matched_prefix_is_real_reuse_between_checkpoints() && ok;
    ok = test_4_waiting_rules() && ok;
    ok = test_5_pictures_stay_in_own_messages() && ok;
    ok = test_6_swapped_or_reordered_picture_stops_reuse() && ok;
    ok = test_8_image_cache_single_flight_and_lru_limit() && ok;
    ok = test_9_lazy_encode_small_cache_5_plus_1() && ok;
    ok = test_10_pipeline_steady_loop_drain_counts() && ok;
    ok = test_11_probed_image_size_normalization() && ok;
    ok = test_12_single_flight_follower_bad_input() && ok;
    ok = test_13_seat_queue_version_cached_own_slot() && ok;
    ok = test_26_think_limit_off() && ok;
    ok = test_27_think_limit_self_stop_before_and_after_nudge() && ok;
    ok = test_28_think_limit_end_forced() && ok;
    ok = test_29_think_limit_second_block_fresh_count() && ok;
    ok = test_30_think_limit_wait_safe_and_cap_200() && ok;
    ok = test_31_think_limit_wait_utf8_after_200() && ok;
    ok = test_32_think_limit_think_end_during_forced_nudge() && ok;
    ok = test_33_think_limit_budget_1() && ok;
    ok = test_34_think_limit_nudge_ge_budget() && ok;
    ok = test_35_think_limit_formatting_and_variants() && ok;
    ok = test_36_think_limit_safe_points() && ok;
    ok = test_37_think_limit_reminder_not_counted() && ok;
    ok = test_38_think_limit_end_wins_over_reminders() && ok;
    ok = test_39_think_limit_revisit_stages() && ok;
    ok = test_40_think_limit_revisit_sentence_start_and_split() && ok;
    ok = test_41_think_limit_revisit_without_budget() && ok;
    if (!ok) {
        std::fprintf(stderr, "[nc_seats_test] FAILED\n");
        return 1;
    }
    std::printf("[nc_seats_test] ALL SEATS TESTS PASSED\n");
    return 0;
}
