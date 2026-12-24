// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): accepts draft d ~ q with probability min(1, p(d) / q(d)), and on
// rejection samples from normalize(max(0, p - q)). When the MTP head drafts deterministically (argmax), q is one-hot
// at d, which simplifies to accepting with p(d) and resampling from p with d removed. In both cases every emitted
// token is distributed exactly as plain sampling from p, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    // 4-way unrolled max scan for SIMD auto-vectorization over 262k logits.
    // Preserves exact scalar NaN semantics: if logits[0] is NaN, max_l stays NaN; otherwise NaN entries are ignored.
    float max_l = logits[0];
    if (!std::isnan(max_l)) {
        int i = 0;
        if (V >= 4) {
            float m0 = max_l, m1 = max_l, m2 = max_l, m3 = max_l;
            const int v4 = V & ~3;
            for (; i < v4; i += 4) {
                if (logits[i + 0] > m0) m0 = logits[i + 0];
                if (logits[i + 1] > m1) m1 = logits[i + 1];
                if (logits[i + 2] > m2) m2 = logits[i + 2];
                if (logits[i + 3] > m3) m3 = logits[i + 3];
            }
            max_l = m0;
            if (m1 > max_l) max_l = m1;
            if (m2 > max_l) max_l = m2;
            if (m3 > max_l) max_l = m3;
        } else {
            i = 1;
        }
        for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
    }
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space; 16-wide block-max skips cold blocks branchlessly.
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    thread_local std::vector<std::pair<float, int>> cands;
    cands.clear();
    if (cands.capacity() < 4096) cands.reserve(4096);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    int j = 0;
    const int v16 = V & ~15;
    for (; j < v16; j += 16) {
        const float* p = logits + j;
        float b0 = neg_inf, b1 = neg_inf, b2 = neg_inf, b3 = neg_inf;
        for (int k = 0; k < 16; k += 4) {
            if (p[k + 0] > b0) b0 = p[k + 0];
            if (p[k + 1] > b1) b1 = p[k + 1];
            if (p[k + 2] > b2) b2 = p[k + 2];
            if (p[k + 3] > b3) b3 = p[k + 3];
        }
        float bmax = b0;
        if (b1 > bmax) bmax = b1;
        if (b2 > bmax) bmax = b2;
        if (b3 > bmax) bmax = b3;
        if (bmax >= min_logit_cut) {
            for (int k = 0; k < 16; ++k) {
                if (p[k] >= min_logit_cut) cands.push_back({p[k], j + k});
            }
        }
    }
    for (; j < V; ++j) {
        if (logits[j] >= min_logit_cut) cands.push_back({logits[j], j});
    }
    if (cands.empty()) { set_greedy(); return; }

    const size_t raw_nc = cands.size();  // before top_k: keeps the buffer when min_p is off
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    const size_t nc = cands.size();
    double sum = 0.0;
    d.w.resize(nc);
    for (size_t idx = 0; idx < nc; ++idx) {
        const double p = std::exp((double)((cands[idx].first - max_l) * inv_t));
        d.w[idx] = p;
        sum += p;
    }
    const double inv_sum = 1.0 / sum;
    for (size_t idx = 0; idx < nc; ++idx) d.w[idx] *= inv_sum;

    size_t keep = nc;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t idx = 0; idx < nc; ++idx) {
            cum += d.w[idx];
            if (cum >= (double)sp.top_p) { keep = idx + 1; break; }
        }
    }
    d.w.resize(keep);
    d.ids.resize(keep);
    for (size_t idx = 0; idx < keep; ++idx) {
        d.ids[idx] = cands[idx].second;
        d.total += d.w[idx];
    }
    if (cands.capacity() > 16384 && raw_nc <= 4096) {
        std::vector<std::pair<float, int>>().swap(cands);
        cands.reserve(4096);
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// Build exact same NcSamplingDist as nc_sampling_dist from GPU-filtered (logit, id) candidates.
// GPU uses a slightly lower cutoff and forces fallback on any NaN/+inf, so cands_in contains the
// exact host max and a superset of all min_p survivors; we apply the exact host cutoff here and
// restore full-vocab scan order (id ascending) before std::sort descending.
inline void nc_sampling_dist_from_cands(const std::pair<float, int>* cands_in, size_t n_cands,
                                        const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    if (!cands_in || n_cands == 0) {
        d.greedy = true;
        d.ids.push_back(0);
        d.w.push_back(1.0);
        d.total = 1.0;
        return;
    }
    float max_l = cands_in[0].first;
    int max_id = cands_in[0].second;
    for (size_t i = 1; i < n_cands; ++i) {
        if (cands_in[i].first > max_l ||
            (cands_in[i].first == max_l && cands_in[i].second < max_id)) {
            max_l = cands_in[i].first;
            max_id = cands_in[i].second;
        }
    }
    if (sp.temp <= 0.0f) {
        d.greedy = true;
        d.ids.push_back(max_id);
        d.w.push_back(1.0);
        d.total = 1.0;
        return;
    }

    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);

    thread_local std::vector<std::pair<float, int>> cands;
    cands.clear();
    for (size_t i = 0; i < n_cands; ++i) {
        if (cands_in[i].first >= min_logit_cut) cands.push_back(cands_in[i]);
    }
    if (cands.empty()) {
        d.greedy = true;
        d.ids.push_back(max_id);
        d.w.push_back(1.0);
        d.total = 1.0;
        return;
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const float inv_t = 1.0f / sp.temp;
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    const size_t nc = cands.size();
    double sum = 0.0;
    d.w.resize(nc);
    for (size_t idx = 0; idx < nc; ++idx) {
        const double p = std::exp((double)((cands[idx].first - max_l) * inv_t));
        d.w[idx] = p;
        sum += p;
    }
    const double inv_sum = 1.0 / sum;
    for (size_t idx = 0; idx < nc; ++idx) d.w[idx] *= inv_sum;

    size_t keep = nc;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t idx = 0; idx < nc; ++idx) {
            cum += d.w[idx];
            if (cum >= (double)sp.top_p) { keep = idx + 1; break; }
        }
    }
    d.w.resize(keep);
    d.ids.resize(keep);
    for (size_t idx = 0; idx < keep; ++idx) {
        d.ids[idx] = cands[idx].second;
        d.total += d.w[idx];
    }
}

inline int nc_sample_filtered_cands(const std::vector<std::pair<float, int>>& cands_in,
                                    const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist_from_cands(cands_in.data(), cands_in.size(), sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// One speculative-sampling decision for a general draft distribution q: accepts `draft` with probability
// min(1, p(draft) / q(draft)), or on rejection samples from normalize(max(0, p - q)).
inline int nc_spec_accept_or_resample_q(const NcSamplingDist& p, const NcSamplingDist& q, int draft,
                                        std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (p.greedy) {
        accepted = (draft == p.ids[0]);
        return p.ids[0];
    }
    if (q.greedy) {
        return nc_spec_accept_or_resample(p, draft, rng, accepted);
    }
    const double inv_p = (p.total > 0.0) ? (1.0 / p.total) : 0.0;
    const double inv_q = (q.total > 0.0) ? (1.0 / q.total) : 0.0;
    double p_d = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        if (p.ids[i] == draft) { p_d = p.w[i] * inv_p; break; }
    }
    double q_d = 0.0;
    for (size_t i = 0; i < q.ids.size(); ++i) {
        if (q.ids[i] == draft) { q_d = q.w[i] * inv_q; break; }
    }
    if (p_d > 0.0 && q_d > 0.0) {
        if (p_d >= q_d) { accepted = true; return draft; }
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(rng) < p_d / q_d) { accepted = true; return draft; }
    }
    // Rejection: sample from normalize(max(0, p - q)). Support is a subset of p.ids.
    std::vector<std::pair<int, double>> q_sorted;
    const bool use_bsearch = q.ids.size() > 32;
    if (use_bsearch) {
        q_sorted.resize(q.ids.size());
        for (size_t j = 0; j < q.ids.size(); ++j) {
            q_sorted[j] = {q.ids[j], q.w[j] * inv_q};
        }
        std::sort(q_sorted.begin(), q_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    auto q_prob = [&](int id) -> double {
        if (use_bsearch) {
            auto it = std::lower_bound(q_sorted.begin(), q_sorted.end(), id,
                                       [](const auto& a, int key) { return a.first < key; });
            return (it != q_sorted.end() && it->first == id) ? it->second : 0.0;
        }
        for (size_t j = 0; j < q.ids.size(); ++j) {
            if (q.ids[j] == id) return q.w[j] * inv_q;
        }
        return 0.0;
    };
    std::vector<double> res(p.ids.size(), 0.0);
    double sum_r = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double diff = p.w[i] * inv_p - q_prob(p.ids[i]);
        if (diff > 0.0) {
            res[i] = diff;
            sum_r += diff;
        }
    }
    if (!(sum_r > 0.0)) { accepted = true; return draft; }   // p == q up to rounding
    std::uniform_real_distribution<double> dist(0.0, sum_r);
    const double r = dist(rng);
    double acc = 0.0;
    int last = p.ids[0];
    for (size_t i = 0; i < p.ids.size(); ++i) {
        if (res[i] <= 0.0) continue;
        acc += res[i];
        last = p.ids[i];
        if (r <= acc) return p.ids[i];
    }
    return last;
}

// Sees every token a drafting step emits, in order and exactly once, and may replace it (the server's thinking
// limiter writes its reminders this way). A replaced token ends the chain unless it equals the draft at that position,
// so the model state never holds a token the caller did not emit.
struct NcEmitFilter {
    std::function<int(int)> fn;
    int stop_id = -1;        // end-of-text token: the caller drops what follows it in the same step
    int left = std::numeric_limits<int>::max();  // tokens the caller still takes; fn doesn't see the ones after them
    bool replaced = false;   // set when fn changed a token; the drafting step resets it

    int operator()(int tid) {
        if (!fn || left <= 0) return tid;
        const int out = fn(tid);
        left = (out == stop_id) ? 0 : left - 1;
        if (out != tid) replaced = true;
        return out;
    }
};

// Greedy counterpart of nc_spec_verify_drafts: targets[i] is the model's best token after drafts[0..i).
inline int nc_greedy_verify_drafts(const std::vector<int>& drafts, const int32_t* targets,
                                   std::vector<int>& out_tokens, NcEmitFilter* filter = nullptr) {
    for (size_t i = 0; i <= drafts.size(); ++i) {
        const int tid = filter ? (*filter)((int)targets[i]) : (int)targets[i];
        out_tokens.push_back(tid);
        if (i == drafts.size() || tid != drafts[i]) return (int)i;
    }
    return (int)drafts.size();
}

// Verifies a chain of drafts by speculative sampling. When draft_dists is non-null and has an entry for position i,
// verifies against that draft distribution q; otherwise treats drafts[i] as a deterministic (one-hot) draft.
// target_logits(i) returns the target model's logits (V floats) for the position that follows drafts[0..i), for
// i = 0..drafts.size(), or nullptr on failure. Appends accepted drafts plus the replacement or bonus token to
// out_tokens. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, const std::vector<NcSamplingDist>* draft_dists,
                                 int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens,
                                 NcEmitFilter* filter = nullptr) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* lg = target_logits((int)i);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        if (draft_dists && i < draft_dists->size()) {
            out_tokens.push_back(nc_spec_accept_or_resample_q(d, (*draft_dists)[i], drafts[i], rng, ok));
        } else {
            out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        }
        if (filter) {
            out_tokens.back() = (*filter)(out_tokens.back());
            ok = (out_tokens.back() == drafts[i]);
        }
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits((int)drafts.size());
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    if (filter) out_tokens.back() = (*filter)(out_tokens.back());
    return accepted;
}

template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    return nc_spec_verify_drafts(drafts, nullptr, V, sp, std::forward<TargetLogitsFn>(target_logits), rng, out_tokens);
}


// Lightweight persistent worker pool for parallel CPU sampling across concurrent chats.
// Every worker passes a per-call barrier before run() clears fn and returns, and exceptions are
// captured and rethrown after the barrier so caller stack captures remain valid.
struct BatchSamplePool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t)> fn;
    std::atomic<size_t> next_idx{0};
    size_t total_jobs = 0;
    size_t workers_done = 0;
    uint64_t gen = 0;
    bool stop = false;
    std::exception_ptr first_exc = nullptr;

    explicit BatchSamplePool(int max_slots) {
        const unsigned hc = std::thread::hardware_concurrency();
        const int hw_extra = (hc > 1u) ? (int)(hc - 1u) : 0;
        const int nw = (std::min)(7, (std::min)((std::max)(0, max_slots - 1), hw_extra));
        workers.reserve((size_t)nw);
        for (int w = 0; w < nw; ++w) {
            workers.emplace_back([this]() {
                uint64_t seen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || gen != seen; });
                    if (stop) return;
                    seen = gen;
                    const size_t n = total_jobs;
                    lk.unlock();

                    std::exception_ptr local_exc;
                    try {
                        while (true) {
                            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n) break;
                            fn(idx);
                        }
                    } catch (...) {
                        local_exc = std::current_exception();
                    }

                    std::lock_guard<std::mutex> dlk(mu);
                    if (local_exc && !first_exc) first_exc = local_exc;
                    ++workers_done;
                    if (workers_done == workers.size()) cv_done.notify_one();
                }
            });
        }
    }

    BatchSamplePool(const BatchSamplePool&) = delete;
    BatchSamplePool& operator=(const BatchSamplePool&) = delete;

    ~BatchSamplePool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run(size_t n, std::function<void(size_t)> task) {
        if (n <= 1 || workers.empty()) {
            for (size_t i = 0; i < n; ++i) task(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(task);
            total_jobs = n;
            workers_done = 0;
            first_exc = nullptr;
            next_idx.store(0, std::memory_order_relaxed);
            ++gen;
        }
        cv_work.notify_all();

        struct BarrierGuard {
            BatchSamplePool& pool;
            bool waited = false;
            std::exception_ptr worker_exc;
            void wait() {
                if (waited) return;
                std::unique_lock<std::mutex> lk(pool.mu);
                pool.cv_done.wait(lk, [&]() { return pool.workers_done == pool.workers.size(); });
                worker_exc = pool.first_exc;
                pool.first_exc = nullptr;
                pool.fn = nullptr;
                waited = true;
            }
            ~BarrierGuard() { wait(); }
        } guard{*this};

        std::exception_ptr caller_exc;
        try {
            while (true) {
                const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                fn(idx);
            }
        } catch (...) {
            caller_exc = std::current_exception();
        }

        guard.wait();
        if (caller_exc) std::rethrow_exception(caller_exc);
        if (guard.worker_exc) std::rethrow_exception(guard.worker_exc);
    }
};

}  // namespace strata::nemochonk
