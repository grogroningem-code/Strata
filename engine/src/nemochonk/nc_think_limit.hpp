// engine/src/nemochonk/nc_think_limit.hpp - CUDA-free per-request thinking token budget limiter.
#pragma once

#include "nc_tekken.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcThinkRevisitTracker {
    std::vector<std::string> retract_phrases;
    std::string buf;
    size_t scanned = 0;

    static const std::vector<std::string>& default_retracts() {
        static const std::vector<std::string> v = {
            "actually", "but actually", "wait", "but wait", "no wait", "no,", "hmm", "hmmm", "hm,",
            "hold on", "but hold on", "oh", "on second thought", "on reflection", "scratch that",
            "let me reconsider", "let me rethink", "let me re-think", "let me re-read", "let me reread",
            "let me re-check", "let me recheck", "let me re-examine", "let me double-check",
            "let me double check", "let me verify", "let me look again", "let me step back",
            "or maybe", "or should i", "alternatively", "one more thing", "one concern",
            "but what if", "what if", "however",
            "perhaps", "maybe", "could be", "could it be", "it could be", "might be", "it might be",
            "could there be", "i'll recall", "if so",
        };
        return v;
    }

    static std::vector<std::string> lower_all(std::vector<std::string> v) {
        for (auto& s : v) {
            for (auto& c : s) {
                c = (char)std::tolower((unsigned char)c);
            }
        }
        return v;
    }

    NcThinkRevisitTracker() = default;
    explicit NcThinkRevisitTracker(std::vector<std::string> retract)
        : retract_phrases(lower_all(std::move(retract))) {}

    void reset() {
        buf.clear();
        scanned = 0;
    }

    static bool is_word(char c) {
        return std::isalnum((unsigned char)c) || c == '_' || (unsigned char)c >= 0x80;
    }

    // phrase at pos, on word boundaries; -1 = not decidable yet (text too short)
    static int match_at(const std::string& b, size_t pos, const std::string& ph) {
        if (pos + ph.size() >= b.size()) {
            return b.compare(pos, std::string::npos, ph, 0, b.size() - pos) == 0 ? -1 : 0;
        }
        if (b.compare(pos, ph.size(), ph) != 0) {
            return 0;
        }
        if (pos > 0 && is_word(ph.front()) && is_word(b[pos - 1])) {
            return 0;
        }
        if (is_word(ph.back()) && is_word(b[pos + ph.size()])) {
            return 0;
        }
        return 1;
    }

    // a sentence starts at pos: only spaces / markdown markers back to a
    // sentence end, a newline or the start of the text
    static bool sentence_start(const std::string& b, size_t pos) {
        while (pos > 0) {
            const char c = b[pos - 1];
            if (c == ' ' || c == '\t' || c == '*' || c == '-' || c == '#' || c == '>' || c == '"' || c == '(') {
                --pos;
                continue;
            }
            return c == '.' || c == '!' || c == '?' || c == ':' || c == '\n' || c == ')';
        }
        return true;
    }

    void append_normalized(const std::string& piece) {
        for (size_t i = 0; i < piece.size(); ++i) {
            const unsigned char c = (unsigned char)piece[i];
            // right single quote U+2019 -> ASCII apostrophe
            if (c == 0xE2 && i + 2 < piece.size() &&
                (unsigned char)piece[i + 1] == 0x80 &&
                (unsigned char)piece[i + 2] == 0x99) {
                buf.push_back('\'');
                i += 2;
                continue;
            }
            buf.push_back((char)std::tolower(c));
        }
    }

    void bound_buffer() {
        if (scanned > 1024) {
            const size_t cut = scanned - 256;
            buf.erase(0, cut);
            scanned -= cut;
        }
    }

    void skip(const std::string& piece) {
        append_normalized(piece);
        scanned = buf.size();
        bound_buffer();
    }

    int feed(const std::string& piece) {
        append_normalized(piece);
        int found = 0;
        while (scanned < buf.size()) {
            bool pending = false;
            size_t hit = 0;
            for (const auto& ph : retract_phrases) {
                const int m = match_at(buf, scanned, ph);
                if (m < 0) {
                    pending = true;
                } else if (m > 0 && sentence_start(buf, scanned)) {
                    hit = std::max(hit, ph.size());
                }
            }
            if (pending) {
                break;  // a longer phrase may still complete here ("but" -> "but wait"): wait for more text
            }
            if (hit > 0) {
                ++found;
                scanned += hit;
            } else {
                ++scanned;
            }
        }
        bound_buffer();
        return found;
    }
};

struct NcThinkForcedText {
    std::vector<int> after_nl;      // text so far ends with newline (spaces ignored)
    std::vector<int> after_inline;  // sentence end or 200-token fallback ("\n\n" prefix)

    bool empty() const { return after_nl.empty() && after_inline.empty(); }
    const std::vector<int>& pick(bool line_end) const { return line_end ? after_nl : after_inline; }
};

struct NcThinkRevisitStage {
    int after = 0;
    NcThinkForcedText text;
};

struct NcThinkLimit {
    static constexpr int MAX_WAIT_SAFE = 200;
    static constexpr int MAX_WAIT_UTF8 = 4;

    int budget = 0;
    int nudge_rem = 0;
    const TekkenTokenizer* tok = nullptr;
    const NcThinkForcedText* nudge_ids = nullptr;
    const NcThinkForcedText* end_ids = nullptr;
    const std::vector<NcThinkRevisitStage>* revisit_stages = nullptr;
    int revisit_need = 5;

    bool in_think = false;
    int think_tokens = 0;
    int last_think_tokens = 0;
    bool nudge_done = false;
    int wait_safe = 0;
    int wait_utf8 = 0;
    int utf8_need = 0;
    std::string raw_tail;

    NcThinkRevisitTracker revisit_tracker;
    size_t revisit_next = 0;
    int revisit_count = 0;

    enum class ForceKind { None, Nudge, Revisit, End };
    ForceKind forcing = ForceKind::None;
    const std::vector<int>* force_seq = nullptr;
    size_t force_pos = 0;

    int nudge_at = 0;
    int closed_at = 0;
    std::vector<int> revisit_at;

    NcThinkLimit() = default;
    NcThinkLimit(int budget_tokens, int nudge_remaining, const TekkenTokenizer* tokenizer,
                 const NcThinkForcedText* nudge_toks, const NcThinkForcedText* end_toks,
                 const std::vector<NcThinkRevisitStage>* stages = nullptr,
                 int revisit_count_need = 5,
                 const std::vector<std::string>* revisit_phrases = nullptr)
        : budget(budget_tokens > 0 ? budget_tokens : 0),
          nudge_rem(nudge_remaining > 0 ? nudge_remaining : 0),
          tok(tokenizer),
          nudge_ids(nudge_toks),
          end_ids(end_toks),
          revisit_stages(stages && !stages->empty() ? stages : nullptr),
          revisit_need(revisit_count_need > 0 ? revisit_count_need : 0) {
        if (revisit_stages != nullptr) {
            revisit_tracker = NcThinkRevisitTracker(
                revisit_phrases ? *revisit_phrases : NcThinkRevisitTracker::default_retracts());
        }
    }

    bool enabled() const { return budget > 0 || revisit_stages != nullptr; }
    bool triggered() const { return !revisit_at.empty() || nudge_at > 0 || closed_at > 0; }
    int last_thinking_tokens() const { return in_think ? think_tokens : last_think_tokens; }

    std::string format_revisit_at() const {
        if (revisit_at.empty()) return "0";
        std::string out;
        for (size_t i = 0; i < revisit_at.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += std::to_string(revisit_at[i]);
        }
        return out;
    }

    static std::string trim_trailing_spaces(std::string s) {
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
            s.pop_back();
        }
        return s;
    }

    static NcThinkForcedText encode_nudge(const TekkenTokenizer& tokenizer, const std::string& msg) {
        std::string trimmed = trim_trailing_spaces(msg);
        if (trimmed.empty()) return {};
        return {tokenizer.encode_plain(trimmed), tokenizer.encode_plain("\n\n" + trimmed)};
    }

    static NcThinkForcedText encode_end(const TekkenTokenizer& tokenizer, const std::string& msg) {
        std::string trimmed = trim_trailing_spaces(msg);
        NcThinkForcedText out;
        if (!trimmed.empty()) {
            out.after_nl = tokenizer.encode_plain(trimmed);
            out.after_inline = tokenizer.encode_plain("\n\n" + trimmed);
        }
        out.after_nl.push_back(TekkenTokenizer::ID_THINK_END);
        out.after_inline.push_back(TekkenTokenizer::ID_THINK_END);
        return out;
    }

    static std::vector<std::string> parse_revisit_phrases(const std::string& spec) {
        std::vector<std::string> out;
        size_t pos = 0;
        while (pos <= spec.size()) {
            size_t bar = spec.find('|', pos);
            std::string item = (bar == std::string::npos) ? spec.substr(pos) : spec.substr(pos, bar - pos);
            if (!item.empty()) {
                for (char& c : item) c = (char)std::tolower((unsigned char)c);
                out.push_back(std::move(item));
            }
            if (bar == std::string::npos) break;
            pos = bar + 1;
        }
        return out;
    }

    static std::vector<NcThinkRevisitStage> encode_revisit_stages(
        const TekkenTokenizer& tokenizer,
        std::vector<std::pair<int, std::string>> raw_stages) {
        std::stable_sort(raw_stages.begin(), raw_stages.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<NcThinkRevisitStage> out;
        out.reserve(raw_stages.size());
        for (const auto& [after, msg] : raw_stages) {
            NcThinkForcedText ft = encode_nudge(tokenizer, msg);
            if (after > 0 && !ft.empty()) {
                out.push_back({after, std::move(ft)});
            }
        }
        return out;
    }

    void reset_block() {
        think_tokens = 0;
        nudge_done = false;
        wait_safe = 0;
        wait_utf8 = 0;
        utf8_need = 0;
        raw_tail.clear();
        revisit_tracker.reset();
        revisit_next = 0;
        revisit_count = 0;
        forcing = ForceKind::None;
        force_seq = nullptr;
        force_pos = 0;
    }

    bool at_line_end() const {
        if (!tok) return true;
        size_t n = raw_tail.size();
        while (n > 0 && (raw_tail[n - 1] == ' ' || raw_tail[n - 1] == '\t' || raw_tail[n - 1] == '\r')) {
            --n;
        }
        return n > 0 && raw_tail[n - 1] == '\n';
    }

    bool at_sentence_end(const std::string& next_piece) const {
        if (!tok || next_piece.empty()) return false;

        const bool tail_has_space = !raw_tail.empty() && raw_tail.back() == ' ';
        const bool space_or_nl_upper =
            (next_piece.size() >= 2 &&
             (next_piece[0] == ' ' || next_piece[0] == '\n') &&
             next_piece[1] >= 'A' && next_piece[1] <= 'Z') ||
            (tail_has_space && next_piece[0] >= 'A' && next_piece[0] <= 'Z');

        bool only_ws_with_nl = false;
        if (!space_or_nl_upper) {
            bool has_nl = false;
            bool all_ws = true;
            for (char c : next_piece) {
                if (c == '\n') {
                    has_nl = true;
                } else if (c != ' ' && c != '\t' && c != '\r') {
                    all_ws = false;
                    break;
                }
            }
            only_ws_with_nl = all_ws && has_nl;
        }
        if (!space_or_nl_upper && !only_ws_with_nl) return false;

        size_t n = raw_tail.size();
        while (n > 0 && raw_tail[n - 1] == ' ') {
            --n;
        }
        if (n >= 3 &&
            (unsigned char)raw_tail[n - 3] == 0xE2 &&
            (unsigned char)raw_tail[n - 2] == 0x80 &&
            ((unsigned char)raw_tail[n - 1] == 0x99 || (unsigned char)raw_tail[n - 1] == 0x9D)) {
            n -= 3;
        } else if (n > 0) {
            const char last = raw_tail[n - 1];
            if (last == '"' || last == '\'' || last == ')' || last == ']' || last == '}') {
                --n;
            }
        }
        if (n == 0) return false;

        const size_t p = n - 1;
        const char end_ch = raw_tail[p];
        if (end_ch != '.' && end_ch != '!' && end_ch != '?') return false;

        if (end_ch == '.') {
            if (p > 0 && std::isdigit((unsigned char)raw_tail[p - 1])) return false;  // "version 1."
            if (p > 0 && raw_tail[p - 1] == '.') return false;                        // ".." / "..."
            if (p >= 2 && raw_tail[p - 2] == '.') return false;                       // "e.g." / "i.e."
        }
        return true;
    }

    void observe_token_text(int tid, bool scan_revisit) {
        if (!tok) {
            utf8_need = 0;
            return;
        }
        const std::string s = tok->decode_token(tid, false);
        raw_tail += s;
        if (raw_tail.size() > 128) {
            raw_tail.erase(0, raw_tail.size() - 64);
        }
        for (unsigned char b : s) {
            if (utf8_need > 0) {
                if ((b & 0xC0u) == 0x80u) {
                    --utf8_need;
                    continue;
                }
                utf8_need = 0;
            }
            if (b < 0x80u) {
                utf8_need = 0;
            } else if ((b & 0xE0u) == 0xC0u) {
                utf8_need = 1;
            } else if ((b & 0xF0u) == 0xE0u) {
                utf8_need = 2;
            } else if ((b & 0xF8u) == 0xF0u) {
                utf8_need = 3;
            } else {
                utf8_need = 0;
            }
        }
        if (revisit_stages != nullptr && revisit_next < revisit_stages->size()) {
            if (scan_revisit) {
                const int found = revisit_tracker.feed(s);
                if (think_tokens >= (*revisit_stages)[revisit_next].after) {
                    revisit_count += found;
                }
            } else {
                revisit_tracker.skip(s);
            }
        }
    }

    int emit_forced() {
        const int tid = (*force_seq)[force_pos++];
        if (forcing == ForceKind::End) {
            if (tid == TekkenTokenizer::ID_THINK_END || force_pos >= force_seq->size()) {
                last_think_tokens = think_tokens;
                in_think = false;
                reset_block();
            } else {
                observe_token_text(tid, false);
            }
        } else {
            observe_token_text(tid, false);
            if (force_pos >= force_seq->size()) {
                forcing = ForceKind::None;
                force_seq = nullptr;
                force_pos = 0;
            }
        }
        return tid;
    }

    int next(int sampled) {
        if (!enabled()) return sampled;

        if (!in_think) {
            if (sampled == TekkenTokenizer::ID_THINK) {
                in_think = true;
                reset_block();
            }
            return sampled;
        }

        if (forcing != ForceKind::None) {
            return emit_forced();
        }

        if (sampled == TekkenTokenizer::ID_THINK_END || sampled == TekkenTokenizer::ID_EOS) {
            last_think_tokens = think_tokens;
            in_think = false;
            reset_block();
            return sampled;
        }

        const bool has_budget = (budget > 0);
        const bool need_end = has_budget && (think_tokens >= budget);
        const bool can_nudge = has_budget && !nudge_done && nudge_rem > 0 && nudge_rem < budget &&
                               nudge_ids != nullptr && !nudge_ids->empty();
        const bool need_nudge = !need_end && can_nudge && (think_tokens >= budget - nudge_rem);
        const bool can_revisit = revisit_stages != nullptr &&
                                 revisit_next < revisit_stages->size() &&
                                 revisit_need > 0;
        const bool need_revisit = !need_end && !need_nudge && can_revisit && (revisit_count >= revisit_need);

        if (need_end || need_nudge || need_revisit) {
            const bool line_end = at_line_end();
            const bool safe = line_end || (tok != nullptr && at_sentence_end(tok->decode_token(sampled, false)));

            if (need_end) {
                const bool ready_safe = safe || (wait_safe >= MAX_WAIT_SAFE);
                const bool ready_utf8 = (utf8_need == 0) || (wait_utf8 >= MAX_WAIT_UTF8);
                if (ready_safe && ready_utf8) {
                    wait_safe = 0;
                    wait_utf8 = 0;
                    closed_at = think_tokens;
                    if (end_ids && !end_ids->empty()) {
                        forcing = ForceKind::End;
                        force_seq = &end_ids->pick(line_end);
                        force_pos = 0;
                        return emit_forced();
                    }
                    last_think_tokens = think_tokens;
                    in_think = false;
                    reset_block();
                    return TekkenTokenizer::ID_THINK_END;
                }
                if (!safe && wait_safe < MAX_WAIT_SAFE) {
                    ++wait_safe;
                } else if (utf8_need > 0 && wait_utf8 < MAX_WAIT_UTF8) {
                    ++wait_utf8;
                }
            } else if (safe && utf8_need == 0) {
                if (need_nudge) {
                    nudge_done = true;
                    nudge_at = think_tokens;
                    forcing = ForceKind::Nudge;
                    force_seq = &nudge_ids->pick(line_end);
                    force_pos = 0;
                    return emit_forced();
                } else {
                    while (revisit_next + 1 < revisit_stages->size() &&
                           think_tokens >= (*revisit_stages)[revisit_next + 1].after) {
                        ++revisit_next;
                    }
                    const size_t active = revisit_next++;
                    revisit_count = 0;
                    const auto& seq = (*revisit_stages)[active].text.pick(line_end);
                    if (!seq.empty()) {
                        revisit_at.push_back(think_tokens);
                        forcing = ForceKind::Revisit;
                        force_seq = &seq;
                        force_pos = 0;
                        return emit_forced();
                    }
                }
            }
        }

        ++think_tokens;
        observe_token_text(sampled, true);
        return sampled;
    }
};

}  // namespace strata::nemochonk
