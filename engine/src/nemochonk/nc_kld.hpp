// engine/src/nemochonk/nc_kld.hpp - Teacher-forced KLD reference save & compare tool for strata-nemochonk.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::nemochonk {

static constexpr int NC_KLD_TOP_K = 64;
static constexpr uint32_t NC_KLD_FORMAT_VERSION = 1;
static constexpr char NC_KLD_MAGIC[8] = {'N', 'C', 'K', 'L', 'D', '0', '0', '1'};

struct NcKldHeader {
    char magic[8] = {};
    uint32_t version = NC_KLD_FORMAT_VERSION;
    uint32_t vocab_size = 0;
    uint32_t kld_ctx = 0;
    uint32_t kld_score = 0;
    uint32_t chunk_size = 0;
    uint32_t top_k = NC_KLD_TOP_K;
    uint32_t num_windows = 0;
    uint32_t total_positions = 0;
    uint32_t reserved = 0;
    char model_name[128] = {};
    char kv_type[32] = {};
    char idx_kv_type[32] = {};
};

struct NcKldWindowMeta {
    uint32_t window_len = 0;
    uint32_t scored_positions = 0;
    uint64_t tokens_hash = 0;
};

struct NcKldPosRecord {
    int32_t target_tok = 0;
    float target_logp = 0.0f;
    float lse = 0.0f;
    int32_t top_ids[NC_KLD_TOP_K];
    float top_logp[NC_KLD_TOP_K];
};

static_assert(sizeof(NcKldHeader) == 236, "NcKldHeader binary layout mismatch");
static_assert(sizeof(NcKldWindowMeta) == 16, "NcKldWindowMeta binary layout mismatch");
static_assert(sizeof(NcKldPosRecord) == 524, "NcKldPosRecord binary layout mismatch");
static_assert(std::is_trivially_copyable<NcKldHeader>::value, "NcKldHeader must be trivially copyable");
static_assert(std::is_trivially_copyable<NcKldWindowMeta>::value, "NcKldWindowMeta must be trivially copyable");
static_assert(std::is_trivially_copyable<NcKldPosRecord>::value, "NcKldPosRecord must be trivially copyable");

struct NcKldFileData {
    NcKldHeader header;
    std::vector<NcKldWindowMeta> windows;
    std::vector<NcKldPosRecord> records;
};

struct NcKldWindowStats {
    int window_idx = 0;
    int window_len = 0;
    int positions = 0;
    double mean_kld = 0.0;
    double median_kld = 0.0;
    double p99_kld = 0.0;
    double max_kld = 0.0;
    int top1_matches = 0;
    double top1_agreement = 0.0;
    double ppl_ref = 0.0;
    double ppl_cmp = 0.0;
    double ppl_ratio = 0.0;
};

struct NcKldSummary {
    NcKldWindowStats overall;
    std::vector<NcKldWindowStats> per_window;
    std::string ref_model;
    std::string ref_kv;
    std::string ref_idx_kv;
    std::string cmp_kv;
    std::string cmp_idx_kv;
    int kld_ctx = 0;
    int kld_score = 0;
    int chunk_size = 0;
};

inline uint64_t nc_kld_hash_tokens(const int* toks, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; ++i) {
        uint32_t v = (uint32_t)toks[i];
        h ^= (uint64_t)(v & 0xFFu);         h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 8) & 0xFFu);  h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 16) & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 24) & 0xFFu); h *= 1099511628211ULL;
    }
    return h;
}

inline void nc_kld_copy_cstr(char* dst, size_t dst_sz, const std::string& s) {
    if (dst_sz == 0) return;
    std::memset(dst, 0, dst_sz);
    const size_t n = std::min(s.size(), dst_sz - 1);
    if (n > 0) std::memcpy(dst, s.data(), n);
}

inline bool nc_kld_read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open text file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    if (out.empty()) {
        err = "Text file is empty: " + path;
        return false;
    }
    return true;
}

inline bool nc_kld_read_ids_file(const std::string& path, std::vector<int>& out_ids, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open ids file: " + path;
        return false;
    }
    out_ids.clear();
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t i = 0;
    const size_t n = content.size();
    while (i < n) {
        while (i < n && (std::isspace((unsigned char)content[i]) || content[i] == ',')) ++i;
        if (i >= n) break;
        size_t j = i;
        if (content[j] == '-' || content[j] == '+') ++j;
        if (j >= n || !std::isdigit((unsigned char)content[j])) {
            err = "Invalid token ID in ids file near byte " + std::to_string(i);
            return false;
        }
        while (j < n && std::isdigit((unsigned char)content[j])) ++j;
        try {
            long long v = std::stoll(content.substr(i, j - i));
            if (v < 0 || v > std::numeric_limits<int>::max()) {
                err = "Out-of-range token ID in ids file: " + content.substr(i, j - i);
                return false;
            }
            out_ids.push_back((int)v);
        } catch (...) {
            err = "Failed to parse token ID in ids file: " + content.substr(i, j - i);
            return false;
        }
        i = j;
    }
    if (out_ids.size() < 2) {
        err = "ids file must contain at least 2 token IDs: " + path;
        return false;
    }
    return true;
}

// Cut plain tokenized text into windows of `kld_ctx` tokens, prepending BOS once per window.
// Full windows have `kld_ctx` tokens (BOS + kld_ctx - 1 text tokens). If total text tokens are fewer
// than `kld_ctx - 1` (at least 1 token), emits a single window of `1 + plain_tokens.size()` tokens.
inline std::vector<std::vector<int>> nc_kld_build_windows_from_text_tokens(
    const std::vector<int>& plain_tokens, int bos_id, int kld_ctx) {
    std::vector<std::vector<int>> windows;
    if (kld_ctx < 2 || plain_tokens.empty()) return windows;
    const size_t payload = (size_t)(kld_ctx - 1);
    const size_t full = plain_tokens.size() / payload;
    if (full > 0) {
        windows.reserve(full);
        for (size_t w = 0; w < full; ++w) {
            std::vector<int> win;
            win.reserve((size_t)kld_ctx);
            win.push_back(bos_id);
            win.insert(win.end(),
                       plain_tokens.begin() + (ptrdiff_t)(w * payload),
                       plain_tokens.begin() + (ptrdiff_t)((w + 1) * payload));
            windows.push_back(std::move(win));
        }
    } else {
        std::vector<int> win;
        win.reserve(plain_tokens.size() + 1);
        win.push_back(bos_id);
        win.insert(win.end(), plain_tokens.begin(), plain_tokens.end());
        windows.push_back(std::move(win));
    }
    return windows;
}

// Cut pre-tokenized IDs into windows of `kld_ctx` tokens. If total IDs < kld_ctx (and >= 2), emits one window.
inline std::vector<std::vector<int>> nc_kld_build_windows_from_ids(
    const std::vector<int>& ids, int kld_ctx) {
    std::vector<std::vector<int>> windows;
    if (kld_ctx < 2 || ids.size() < 2) return windows;
    const size_t wlen = (size_t)kld_ctx;
    const size_t full = ids.size() / wlen;
    if (full > 0) {
        windows.reserve(full);
        for (size_t w = 0; w < full; ++w) {
            windows.emplace_back(ids.begin() + (ptrdiff_t)(w * wlen),
                                 ids.begin() + (ptrdiff_t)((w + 1) * wlen));
        }
    } else {
        windows.push_back(ids);
    }
    return windows;
}

inline bool nc_kld_log_sum_exp(const float* logits, int vocab_size, double& out_lse, int& out_argmax) {
    if (!logits || vocab_size <= 0) return false;
    double max_v = -std::numeric_limits<double>::infinity();
    int best_id = 0;
    for (int i = 0; i < vocab_size; ++i) {
        const double v = (double)logits[i];
        if (!std::isfinite(v)) return false;
        if (v > max_v) {
            max_v = v;
            best_id = i;
        }
    }
    out_argmax = best_id;
    double sum = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        sum += std::exp((double)logits[i] - max_v);
    }
    const double lse = max_v + std::log(sum);
    if (!std::isfinite(lse)) return false;
    out_lse = lse;
    return true;
}

inline bool nc_kld_extract_record(const float* logits, int vocab_size, int target_tok, NcKldPosRecord& rec) {
    rec = NcKldPosRecord{};
    rec.target_tok = target_tok;
    for (int k = 0; k < NC_KLD_TOP_K; ++k) {
        rec.top_ids[k] = -1;
        rec.top_logp[k] = -1e30f;
    }

    int argmax = 0;
    double lse_d = 0.0;
    if (!nc_kld_log_sum_exp(logits, vocab_size, lse_d, argmax)) return false;
    rec.lse = (float)lse_d;
    if (target_tok >= 0 && target_tok < vocab_size) {
        rec.target_logp = (float)((double)logits[target_tok] - lse_d);
    }

    const int K = std::min(NC_KLD_TOP_K, vocab_size);
    std::vector<int> idx((size_t)vocab_size);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    };
    if (K < vocab_size) {
        std::nth_element(idx.begin(), idx.begin() + K, idx.end(), cmp);
    }
    std::sort(idx.begin(), idx.begin() + K, cmp);
    for (int k = 0; k < K; ++k) {
        const int id = idx[(size_t)k];
        rec.top_ids[k] = id;
        rec.top_logp[k] = (float)((double)logits[id] - lse_d);
    }
    return true;
}

// Compute KLD(P || Q) over the reference top-64 tokens plus one tail bucket for remaining probability
// mass on both sides. Identical logits yield exact 0.0 KLD and top1_match = true.
inline bool nc_kld_compare_position(const NcKldPosRecord& ref,
                                    const float* logits_q,
                                    int vocab_size,
                                    double& out_kld,
                                    bool& out_top1_match,
                                    double& out_nll_ref,
                                    double& out_nll_cmp) {
    int argmax_q = 0;
    double lse_q = 0.0;
    if (!nc_kld_log_sum_exp(logits_q, vocab_size, lse_q, argmax_q)) return false;
    out_top1_match = (argmax_q == ref.top_ids[0]);
    out_nll_ref = -(double)ref.target_logp;
    if (ref.target_tok >= 0 && ref.target_tok < vocab_size) {
        const float q_tgt_logp = (float)((double)logits_q[ref.target_tok] - lse_q);
        out_nll_cmp = -(double)q_tgt_logp;
    } else {
        out_nll_cmp = 0.0;
    }

    const int K = std::min(NC_KLD_TOP_K, vocab_size);
    double p_top = 0.0;
    double q_top = 0.0;
    double kld = 0.0;
    bool all_exact = ((float)lse_q == ref.lse);

    for (int k = 0; k < K; ++k) {
        const int id = ref.top_ids[k];
        if (id < 0 || id >= vocab_size) break;
        const float log_pk_f = ref.top_logp[k];
        const float log_qk_f = (float)((double)logits_q[id] - lse_q);
        if (log_pk_f != log_qk_f) all_exact = false;
        const double log_pk = (double)log_pk_f;
        const double log_qk = (double)log_qk_f;
        const double pk = std::exp(log_pk);
        const double qk = std::exp(log_qk);
        p_top += pk;
        q_top += qk;
        kld += pk * (log_pk - log_qk);
    }

    if (all_exact) {
        out_kld = 0.0;
        return true;
    }

    const double p_tail = std::max(0.0, 1.0 - p_top);
    const double q_tail = std::max(0.0, 1.0 - q_top);
    if (p_tail > 1e-12) {
        const double q_tail_safe = std::max(q_tail, 1e-30);
        kld += p_tail * (std::log(p_tail) - std::log(q_tail_safe));
    }
    if (kld < 0.0) kld = 0.0;
    out_kld = kld;
    return true;
}

inline double nc_kld_percentile(std::vector<double> vals, double pct) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = (pct / 100.0) * (double)(vals.size() - 1);
    const size_t lo = (size_t)std::floor(idx);
    const size_t hi = (size_t)std::ceil(idx);
    if (lo == hi) return vals[lo];
    const double frac = idx - (double)lo;
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

inline NcKldWindowStats nc_kld_summarize_window(int window_idx, int window_len,
                                                const std::vector<double>& klds,
                                                int top1_matches,
                                                double sum_nll_ref,
                                                double sum_nll_cmp) {
    NcKldWindowStats st;
    st.window_idx = window_idx;
    st.window_len = window_len;
    st.positions = (int)klds.size();
    st.top1_matches = top1_matches;
    if (klds.empty()) return st;

    double sum = 0.0;
    double mx = 0.0;
    for (double v : klds) {
        sum += v;
        if (v > mx) mx = v;
    }
    st.mean_kld = sum / (double)klds.size();
    st.median_kld = nc_kld_percentile(klds, 50.0);
    st.p99_kld = nc_kld_percentile(klds, 99.0);
    st.max_kld = mx;
    st.top1_agreement = 100.0 * (double)top1_matches / (double)klds.size();
    const double mean_nll_ref = sum_nll_ref / (double)klds.size();
    const double mean_nll_cmp = sum_nll_cmp / (double)klds.size();
    st.ppl_ref = std::exp(mean_nll_ref);
    st.ppl_cmp = std::exp(mean_nll_cmp);
    st.ppl_ratio = std::exp(mean_nll_cmp - mean_nll_ref);
    return st;
}

inline bool nc_kld_write_file(const std::string& path, const NcKldFileData& data, std::string& err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "Failed to open KLD output file for writing: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(&data.header), sizeof(NcKldHeader));
    if (!data.windows.empty()) {
        f.write(reinterpret_cast<const char*>(data.windows.data()),
                (std::streamsize)(data.windows.size() * sizeof(NcKldWindowMeta)));
    }
    if (!data.records.empty()) {
        f.write(reinterpret_cast<const char*>(data.records.data()),
                (std::streamsize)(data.records.size() * sizeof(NcKldPosRecord)));
    }
    if (!f.good()) {
        err = "Failed while writing KLD file: " + path;
        return false;
    }
    return true;
}

inline bool nc_kld_validate_header(NcKldHeader& hdr, const std::string& path, std::string& err) {
    hdr.model_name[sizeof(hdr.model_name) - 1] = '\0';
    hdr.kv_type[sizeof(hdr.kv_type) - 1] = '\0';
    hdr.idx_kv_type[sizeof(hdr.idx_kv_type) - 1] = '\0';
    if (std::memcmp(hdr.magic, NC_KLD_MAGIC, 8) != 0) {
        err = "Invalid KLD file magic (expected NCKLD001): " + path;
        return false;
    }
    if (hdr.version != NC_KLD_FORMAT_VERSION) {
        err = "Unsupported KLD file version " + std::to_string(hdr.version) + " in: " + path;
        return false;
    }
    if (hdr.top_k != (uint32_t)NC_KLD_TOP_K) {
        err = "Unsupported KLD top_k " + std::to_string(hdr.top_k) + " (expected 64) in: " + path;
        return false;
    }
    if (hdr.vocab_size == 0) {
        err = "Invalid KLD header (vocab_size == 0) in: " + path;
        return false;
    }
    if (hdr.num_windows == 0 || hdr.total_positions == 0) {
        err = "Invalid KLD header (empty windows/positions) in: " + path;
        return false;
    }
    if (hdr.kld_ctx < 2 || hdr.kld_score == 0 || hdr.kld_score >= hdr.kld_ctx || hdr.chunk_size == 0 || hdr.reserved != 0) {
        err = "Invalid KLD header (bad kld_ctx/kld_score/chunk_size/reserved) in: " + path;
        return false;
    }
    return true;
}

inline bool nc_kld_read_header(const std::string& path, NcKldHeader& out_hdr, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open KLD reference file: " + path;
        return false;
    }
    f.read(reinterpret_cast<char*>(&out_hdr), sizeof(NcKldHeader));
    if (!f.good()) {
        err = "Failed to read KLD header from: " + path;
        return false;
    }
    return nc_kld_validate_header(out_hdr, path, err);
}

inline bool nc_kld_read_file(const std::string& path, NcKldFileData& out_data, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "Failed to open KLD reference file: " + path;
        return false;
    }
    const std::streamoff file_sz_off = f.tellg();
    if (file_sz_off < (std::streamoff)sizeof(NcKldHeader)) {
        err = "Truncated KLD file (smaller than header): " + path;
        return false;
    }
    const uint64_t file_sz = (uint64_t)file_sz_off;
    f.seekg(0, std::ios::beg);

    f.read(reinterpret_cast<char*>(&out_data.header), sizeof(NcKldHeader));
    if (!f.good()) {
        err = "Failed to read KLD header from: " + path;
        return false;
    }
    if (!nc_kld_validate_header(out_data.header, path, err)) return false;

    const uint64_t n_win = (uint64_t)out_data.header.num_windows;
    const uint64_t n_rec = (uint64_t)out_data.header.total_positions;
    const uint64_t win_bytes = n_win * (uint64_t)sizeof(NcKldWindowMeta);
    const uint64_t rec_bytes = n_rec * (uint64_t)sizeof(NcKldPosRecord);
    if (win_bytes / (uint64_t)sizeof(NcKldWindowMeta) != n_win ||
        rec_bytes / (uint64_t)sizeof(NcKldPosRecord) != n_rec) {
        err = "Corrupt KLD header (byte size overflow): " + path;
        return false;
    }
    const uint64_t hdr_bytes = (uint64_t)sizeof(NcKldHeader);
    if (win_bytes > std::numeric_limits<uint64_t>::max() - hdr_bytes ||
        rec_bytes > std::numeric_limits<uint64_t>::max() - (hdr_bytes + win_bytes)) {
        err = "Corrupt KLD header (total size overflow): " + path;
        return false;
    }
    const uint64_t expected_sz = hdr_bytes + win_bytes + rec_bytes;
    if (file_sz != expected_sz) {
        err = "Corrupt KLD file size (expected " + std::to_string(expected_sz) +
              " B, got " + std::to_string(file_sz) + " B): " + path;
        return false;
    }

    out_data.windows.resize((size_t)n_win);
    f.read(reinterpret_cast<char*>(out_data.windows.data()), (std::streamsize)win_bytes);
    out_data.records.resize((size_t)n_rec);
    f.read(reinterpret_cast<char*>(out_data.records.data()), (std::streamsize)rec_bytes);
    if (!f.good()) {
        err = "Truncated KLD file: " + path;
        return false;
    }

    uint64_t sum_scored = 0;
    for (size_t wi = 0; wi < out_data.windows.size(); ++wi) {
        const auto& wm = out_data.windows[wi];
        if (wm.window_len < 2 || wm.scored_positions == 0 || wm.scored_positions >= wm.window_len) {
            err = "Corrupt KLD window metadata at window " + std::to_string(wi) +
                  " (window_len=" + std::to_string(wm.window_len) +
                  ", scored_positions=" + std::to_string(wm.scored_positions) + "): " + path;
            return false;
        }
        sum_scored += (uint64_t)wm.scored_positions;
    }
    if (sum_scored != n_rec) {
        err = "Corrupt KLD file: sum(scored_positions)=" + std::to_string(sum_scored) +
              " != total_positions=" + std::to_string(n_rec) + " in: " + path;
        return false;
    }
    return true;
}

template <typename EngineT>
inline bool nc_kld_run_save(EngineT& eng,
                            const std::vector<std::vector<int>>& windows,
                            int kld_ctx,
                            int kld_score,
                            const std::string& model_name,
                            const std::string& kv_label,
                            const std::string& idx_kv_label,
                            const std::string& out_path,
                            std::string& err) {
    if (windows.empty()) {
        err = "KLD save: no input windows";
        return false;
    }
    NcKldFileData data;
    data.header = NcKldHeader{};
    std::memcpy(data.header.magic, NC_KLD_MAGIC, 8);
    data.header.version = NC_KLD_FORMAT_VERSION;
    data.header.vocab_size = (uint32_t)eng.config().vocab_size;
    data.header.kld_ctx = (uint32_t)kld_ctx;
    data.header.kld_score = (uint32_t)kld_score;
    data.header.chunk_size = (uint32_t)eng.max_chunk();
    data.header.top_k = (uint32_t)NC_KLD_TOP_K;
    data.header.num_windows = (uint32_t)windows.size();
    nc_kld_copy_cstr(data.header.model_name, sizeof(data.header.model_name), model_name);
    nc_kld_copy_cstr(data.header.kv_type, sizeof(data.header.kv_type), kv_label);
    nc_kld_copy_cstr(data.header.idx_kv_type, sizeof(data.header.idx_kv_type), idx_kv_label);

    data.windows.reserve(windows.size());
    for (size_t wi = 0; wi < windows.size(); ++wi) {
        const auto& win = windows[wi];
        const int W = (int)win.size();
        if (W < 2) {
            err = "KLD save: window " + std::to_string(wi) + " has fewer than 2 tokens";
            return false;
        }
        if (W > eng.max_ctx()) {
            err = "KLD save: window length " + std::to_string(W) +
                  " exceeds --ctx " + std::to_string(eng.max_ctx());
            return false;
        }
        const int S = std::min(std::max(1, kld_score), W - 1);
        const int score_begin = (W - 1) - S;
        const int score_end   = W - 1;  // exclusive: predicts win[pos + 1] for pos in [score_begin, W - 2]

        NcKldWindowMeta wm;
        wm.window_len = (uint32_t)W;
        wm.scored_positions = (uint32_t)S;
        wm.tokens_hash = nc_kld_hash_tokens(win.data(), W);
        data.windows.push_back(wm);

        eng.reset_state();
        int got = 0;
        std::string cb_err;
        auto cb = [&](int pos, const float* logits, int vocab_size) -> bool {
            const int target_tok = win[(size_t)(pos + 1)];
            NcKldPosRecord rec;
            if (!nc_kld_extract_record(logits, vocab_size, target_tok, rec)) {
                cb_err = "KLD save: non-finite logit at window " + std::to_string(wi) +
                         " pos " + std::to_string(pos);
                return false;
            }
            data.records.push_back(rec);
            got++;
            return true;
        };
        if (!eng.forward_tokens_scored(win.data(), W - 1, score_begin, score_end, cb, err)) {
            if (!cb_err.empty()) err = cb_err;
            return false;
        }
        if (got != S) {
            err = "KLD save: expected " + std::to_string(S) + " scored positions, got " + std::to_string(got);
            return false;
        }
    }
    data.header.total_positions = (uint32_t)data.records.size();
    return nc_kld_write_file(out_path, data, err);
}

template <typename EngineT>
inline bool nc_kld_run_compare(EngineT& eng,
                               const std::vector<std::vector<int>>& windows,
                               const std::string& ref_path,
                               const std::string& cmp_kv_label,
                               const std::string& cmp_idx_kv_label,
                               NcKldSummary& out_summary,
                               std::string& err) {
    NcKldFileData ref;
    if (!nc_kld_read_file(ref_path, ref, err)) return false;

    if ((int)ref.header.vocab_size != eng.config().vocab_size) {
        err = "KLD compare: vocab_size mismatch (ref=" + std::to_string(ref.header.vocab_size) +
              ", engine=" + std::to_string(eng.config().vocab_size) + ")";
        return false;
    }
    if (windows.size() != ref.windows.size()) {
        err = "KLD compare: window count mismatch (ref=" + std::to_string(ref.windows.size()) +
              ", input=" + std::to_string(windows.size()) +
              "; check --text-file/--ids-file and --kld-ctx)";
        return false;
    }
    if ((int)ref.header.chunk_size != eng.max_chunk()) {
        err = "KLD compare: prefill --chunk mismatch (ref=" + std::to_string(ref.header.chunk_size) +
              ", current=" + std::to_string(eng.max_chunk()) +
              "; pass --chunk " + std::to_string(ref.header.chunk_size) + " to match chunk borders)";
        return false;
    }

    out_summary = NcKldSummary{};
    out_summary.ref_model = std::string(ref.header.model_name);
    out_summary.ref_kv = std::string(ref.header.kv_type);
    out_summary.ref_idx_kv = std::string(ref.header.idx_kv_type);
    out_summary.cmp_kv = cmp_kv_label;
    out_summary.cmp_idx_kv = cmp_idx_kv_label;
    out_summary.kld_ctx = (int)ref.header.kld_ctx;
    out_summary.kld_score = (int)ref.header.kld_score;
    out_summary.chunk_size = (int)ref.header.chunk_size;

    std::vector<double> all_klds;
    all_klds.reserve(ref.records.size());
    int all_top1 = 0;
    double all_nll_ref = 0.0;
    double all_nll_cmp = 0.0;

    size_t rec_offset = 0;
    for (size_t wi = 0; wi < windows.size(); ++wi) {
        const auto& win = windows[wi];
        const auto& wm = ref.windows[wi];
        const int W = (int)win.size();
        if ((uint32_t)W != wm.window_len || nc_kld_hash_tokens(win.data(), W) != wm.tokens_hash) {
            err = "KLD compare: token sequence mismatch in window " + std::to_string(wi) +
                  " (reference and compare must use identical input and window cuts)";
            return false;
        }
        if (W > eng.max_ctx()) {
            err = "KLD compare: window length " + std::to_string(W) +
                  " exceeds --ctx " + std::to_string(eng.max_ctx());
            return false;
        }
        const int S = (int)wm.scored_positions;
        const int score_begin = (W - 1) - S;
        const int score_end   = W - 1;

        std::vector<double> w_klds;
        w_klds.reserve((size_t)S);
        int w_top1 = 0;
        double w_nll_ref = 0.0;
        double w_nll_cmp = 0.0;

        eng.reset_state();
        size_t local_idx = 0;
        std::string cb_err;
        auto cb = [&](int pos, const float* logits, int vocab_size) -> bool {
            const size_t ri = rec_offset + local_idx;
            if (ri >= ref.records.size()) {
                cb_err = "KLD compare: record index out of range at window " + std::to_string(wi) +
                         " pos " + std::to_string(pos);
                return false;
            }
            const auto& r = ref.records[ri];
            if (r.target_tok != win[(size_t)(pos + 1)]) {
                cb_err = "KLD compare: target token mismatch at window " + std::to_string(wi) +
                         " pos " + std::to_string(pos);
                return false;
            }
            double kld = 0.0, nr = 0.0, nc = 0.0;
            bool t1 = false;
            if (!nc_kld_compare_position(r, logits, vocab_size, kld, t1, nr, nc)) {
                cb_err = "KLD compare: non-finite logit at window " + std::to_string(wi) +
                         " pos " + std::to_string(pos);
                return false;
            }
            w_klds.push_back(kld);
            all_klds.push_back(kld);
            if (t1) { w_top1++; all_top1++; }
            w_nll_ref += nr;
            w_nll_cmp += nc;
            all_nll_ref += nr;
            all_nll_cmp += nc;
            local_idx++;
            return true;
        };
        if (!eng.forward_tokens_scored(win.data(), W - 1, score_begin, score_end, cb, err)) {
            if (!cb_err.empty()) err = cb_err;
            return false;
        }
        if ((int)local_idx != S) {
            err = "KLD compare: expected " + std::to_string(S) + " scored positions in window " +
                  std::to_string(wi) + ", got " + std::to_string(local_idx);
            return false;
        }
        rec_offset += (size_t)S;
        out_summary.per_window.push_back(
            nc_kld_summarize_window((int)wi, W, w_klds, w_top1, w_nll_ref, w_nll_cmp));
    }

    int total_len = 0;
    for (const auto& w : ref.windows) total_len += (int)w.window_len;
    out_summary.overall = nc_kld_summarize_window(-1, total_len, all_klds, all_top1, all_nll_ref, all_nll_cmp);
    return true;
}

inline void nc_kld_print_summary(const NcKldSummary& s, FILE* out = stdout) {
    std::fprintf(out,
        "\n[kld] ref=%s (kv=%s, kv-idx=%s) vs cmp (kv=%s, kv-idx=%s) | ctx=%d score=%d chunk=%d | windows=%zu positions=%d\n",
        s.ref_model.c_str(), s.ref_kv.c_str(), s.ref_idx_kv.c_str(),
        s.cmp_kv.c_str(), s.cmp_idx_kv.c_str(),
        s.kld_ctx, s.kld_score, s.chunk_size, s.per_window.size(), s.overall.positions);
    std::fprintf(out,
        "[kld] Approx: KL(P||Q) over reference top-%d tokens + 1 tail bucket for remaining mass.\n",
        NC_KLD_TOP_K);
    std::fprintf(out,
        "| Window | Pos | Mean KLD | Median KLD | p99 KLD | Max KLD | Top-1 Agree | PPL Ref | PPL Cmp | PPL Ratio |\n");
    std::fprintf(out,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const auto& w : s.per_window) {
        std::fprintf(out,
            "| %d | %d | %.6g | %.6g | %.6g | %.6g | %.2f%% (%d/%d) | %.4f | %.4f | %.6f |\n",
            w.window_idx, w.positions,
            w.mean_kld, w.median_kld, w.p99_kld, w.max_kld,
            w.top1_agreement, w.top1_matches, w.positions,
            w.ppl_ref, w.ppl_cmp, w.ppl_ratio);
    }
    const auto& o = s.overall;
    std::fprintf(out,
        "| ALL | %d | %.6g | %.6g | %.6g | %.6g | %.2f%% (%d/%d) | %.4f | %.4f | %.6f |\n",
        o.positions,
        o.mean_kld, o.median_kld, o.p99_kld, o.max_kld,
        o.top1_agreement, o.top1_matches, o.positions,
        o.ppl_ref, o.ppl_cmp, o.ppl_ratio);
    std::fflush(out);
}

}  // namespace strata::nemochonk
