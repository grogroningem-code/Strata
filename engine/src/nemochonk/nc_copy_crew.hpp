#pragma once
// Copies a few experts from pageable memory into a page-locked buffer with some helper threads.
// The caller copies too and waits only for the pieces, never for a helper that is late or asleep.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace strata::nemochonk {

class NcCopyCrew {
public:
    static constexpr int    MAX_BLOCKS = 32;
    static constexpr size_t PIECE = 64u << 10;

    explicit NcCopyCrew(int helpers) {
        for (int i = 0; i < helpers; ++i) threads_.emplace_back([this] { loop(); });
    }
    ~NcCopyCrew() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    NcCopyCrew(const NcCopyCrew&) = delete;
    NcCopyCrew& operator=(const NcCopyCrew&) = delete;

    int helpers() const { return (int)threads_.size(); }

    // n blocks (at most MAX_BLOCKS) of `bytes` each. One caller at a time.
    void copy(uint8_t* const* dst, const uint8_t* const* src, int n, size_t bytes) {
        if (n <= 0 || bytes == 0) return;
        const uint64_t per = ((uint64_t)bytes + PIECE - 1) / PIECE;
        const uint64_t total = per * (uint64_t)n;
        if (threads_.empty() || n > MAX_BLOCKS || total > 0xFFFFu) {
            for (int i = 0; i < n; ++i) std::memcpy(dst[i], src[i], bytes);
            return;
        }
        // No piece of the previous job is unfinished here, so nobody reads these fields.
        for (int i = 0; i < n; ++i) { dst_[i] = dst[i]; src_[i] = src[i]; }
        per_ = (uint32_t)per;
        bytes_ = bytes;
        done_.store(0, std::memory_order_relaxed);
        ++gen_;
        // job number | number of pieces | next piece
        job_.store(((uint64_t)gen_ << 32) | (total << 16), std::memory_order_seq_cst);
        if (asleep_.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }
        while (one_piece()) {}
        while (done_.load(std::memory_order_acquire) < total) relax();
    }

private:
    static void relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    static bool open(uint64_t j) { return (uint32_t)(j & 0xFFFFu) < (uint32_t)((j >> 16) & 0xFFFFu); }

    static void copy_piece(uint8_t* d, const uint8_t* s, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
        // The card reads the buffer next, not the processor: write past the caches.
        if (((uintptr_t)d & 15u) == 0) {
            size_t i = 0;
            for (; i + 64 <= n; i += 64) {
                const __m128i a = _mm_loadu_si128((const __m128i*)(s + i));
                const __m128i b = _mm_loadu_si128((const __m128i*)(s + i + 16));
                const __m128i c = _mm_loadu_si128((const __m128i*)(s + i + 32));
                const __m128i e = _mm_loadu_si128((const __m128i*)(s + i + 48));
                _mm_stream_si128((__m128i*)(d + i), a);
                _mm_stream_si128((__m128i*)(d + i + 16), b);
                _mm_stream_si128((__m128i*)(d + i + 32), c);
                _mm_stream_si128((__m128i*)(d + i + 48), e);
            }
            _mm_sfence();
            if (i < n) std::memcpy(d + i, s + i, n - i);
            return;
        }
#endif
        std::memcpy(d, s, n);
    }

    bool one_piece() {
        uint64_t j = job_.load(std::memory_order_acquire);
        do {
            if (!open(j)) return false;
        } while (!job_.compare_exchange_weak(j, j + 1, std::memory_order_acq_rel, std::memory_order_acquire));
        // This piece keeps the job alive until done_ is raised, so its fields cannot change now.
        const uint32_t p = (uint32_t)(j & 0xFFFFu);
        const uint32_t b = p / per_;
        const size_t off = (size_t)(p % per_) * PIECE;
        copy_piece(dst_[b] + off, src_[b] + off, std::min(PIECE, bytes_ - off));
        done_.fetch_add(1, std::memory_order_release);
        return true;
    }

    void loop() {
        using clk = std::chrono::steady_clock;
        auto idle_since = clk::now();
        for (uint32_t k = 1;; ++k) {
            if (stop_.load(std::memory_order_acquire)) return;
            if (one_piece()) {
                while (one_piece()) {}
                idle_since = clk::now();
                k = 0;
                continue;
            }
            if (k < 2000) { relax(); continue; }
            std::this_thread::yield();
            if ((k & 63u) != 0 || clk::now() - idle_since < std::chrono::milliseconds(5)) continue;
            std::unique_lock<std::mutex> lk(mu_);
            asleep_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [this] { return stop_.load(std::memory_order_seq_cst) || open(job_.load(std::memory_order_seq_cst)); });
            asleep_.fetch_sub(1, std::memory_order_seq_cst);
            idle_since = clk::now();
            k = 0;
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<int> asleep_{0};
    std::atomic<uint64_t> job_{0};
    std::atomic<uint32_t> done_{0};
    uint32_t gen_ = 0;
    uint32_t per_ = 1;
    size_t bytes_ = 0;
    uint8_t* dst_[MAX_BLOCKS] = {};
    const uint8_t* src_[MAX_BLOCKS] = {};
};

}  // namespace strata::nemochonk
