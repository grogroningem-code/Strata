// engine/src/nemochonk/nc_image_cache.hpp - CUDA-free SHA-256 picture hashing, negative token IDs,
// shared vision grid sizing, thread-safe single-flight LRU cache for encoded vision embeddings,
// and lazy prompt placeholder expansion.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

using NcImageHash = std::array<uint8_t, 32>;

struct NcImageHashHasher {
    size_t operator()(const NcImageHash& h) const noexcept {
        size_t v = 0;
        std::memcpy(&v, h.data(), sizeof(size_t));
        return v;
    }
};

static constexpr int kNcStbiMaxDim = 1 << 24;  // matches STBI_MAX_DIMENSIONS in stb_image.h

// Normalize and validate dimensions returned by stbi_info_from_memory:
// stbi__bmp_info reports signed negative height for top-down Windows BMPs while stbi__bmp_load takes abs(),
// and stbi__bmp_info does not check STBI_MAX_DIMENSIONS.
inline bool nc_normalize_probed_image_size(const uint8_t* raw, size_t raw_len,
                                           int& w, int& h, std::string& err) {
    if (h < 0 && raw && raw_len >= 2 && raw[0] == 'B' && raw[1] == 'M') {
        if (h == (-2147483647 - 1)) {
            err = "invalid BMP image height";
            return false;
        }
        h = -h;
    }
    if (w <= 0 || h <= 0) {
        err = "invalid image dimensions";
        return false;
    }
    if (w > kNcStbiMaxDim || h > kNcStbiMaxDim) {
        err = "image dimensions exceed decoder limit";
        return false;
    }
    return true;
}

// Shared Pixtral vision grid & token-count calculation (used by both header-only probing
// and NcMmprojEncoder::encode_rgb so their rounding and token counts can never diverge).
struct NcVisionGridSpec {
    int dst_w = 0;
    int dst_h = 0;
    int nw = 0;
    int nh = 0;
    int mw = 0;
    int mh = 0;
    int n_tokens = 0;
};

inline NcVisionGridSpec nc_vision_grid_for_size(int src_w, int src_h,
                                                int image_size, int patch_size,
                                                int spatial_merge_size,
                                                bool has_img_break) noexcept {
    NcVisionGridSpec g;
    if (src_w <= 0 || src_h <= 0 || image_size <= 0 || patch_size <= 0 || spatial_merge_size <= 0) {
        return g;
    }
    const int unit = patch_size * spatial_merge_size;
    const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)image_size);
    auto align_up = [&](int n) -> int {
        const int v = std::max(1, (int)std::nearbyint((double)n / ratio));
        return ((v + unit - 1) / unit) * unit;
    };
    g.dst_w = align_up(src_w);
    g.dst_h = align_up(src_h);
    g.nw = g.dst_w / patch_size;
    g.nh = g.dst_h / patch_size;
    g.mw = g.nw / spatial_merge_size;
    g.mh = g.nh / spatial_merge_size;
    const int merged = g.mw * g.mh;
    g.n_tokens = has_img_break ? (merged + std::max(0, g.mh - 1)) : merged;
    return g;
}

namespace sha256_detail {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) noexcept {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8)  & 0xFFu);
    p[3] = (uint8_t)( v        & 0xFFu);
}

inline void compress_block(uint32_t state[8], const uint8_t block[64]) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = load_be32(block + i * 4);
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

}  // namespace sha256_detail

inline NcImageHash nc_sha256(const uint8_t* data, size_t len) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t off = 0;
    while (len - off >= 64) {
        sha256_detail::compress_block(state, data + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem > 0 && data != nullptr) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem < 56) ? 1u : 2u;
    const uint64_t bit_len = (uint64_t)len * 8ULL;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + (size_t)i] = (uint8_t)((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    sha256_detail::compress_block(state, tail);
    if (pad_blocks == 2u) {
        sha256_detail::compress_block(state, tail + 64);
    }
    NcImageHash out{};
    for (int i = 0; i < 8; ++i) {
        sha256_detail::store_be32(out.data() + (size_t)i * 4, state[i]);
    }
    return out;
}

// Deterministic negative token ID in [-2147483647, -2] from SHA-256(image_bytes) and position inside the image.
// Never returns -1 ("unknown, never equal"), never returns >= 0 (vocab token), never returns INT32_MIN.
inline int nc_image_token_id(const NcImageHash& hash, int pos_in_image) noexcept {
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    std::memcpy(&h0, hash.data() + 0,  8);
    std::memcpy(&h1, hash.data() + 8,  8);
    std::memcpy(&h2, hash.data() + 16, 8);
    std::memcpy(&h3, hash.data() + 24, 8);
    const uint64_t p = (uint64_t)(uint32_t)pos_in_image;
    uint64_t x = h0 ^ (p * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= h1 + (p << 32) + 0x517CC1B727220A95ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= h2 ^ ((h3 >> 17) | (h3 << 47));
    x ^= x >> 31;
    const uint32_t u = (uint32_t)(x ^ (x >> 32));
    const uint32_t r = u % 0x7FFFFFFEu;  // [0, 2147483645]
    return -2 - (int)r;                  // [-2147483647, -2]
}

inline std::vector<uint8_t> nc_decode_base64(const char* s, size_t len) {
    static const std::array<int8_t, 256> kTab = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
        return t;
    }();
    std::vector<uint8_t> out;
    out.reserve((len * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '=') break;
        const int8_t d = kTab[(uint8_t)s[i]];
        if (d == -1) continue;
        val = (val << 6) + (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

inline bool nc_decode_data_image_url(const std::string& url, std::vector<uint8_t>& out_raw, std::string& err) {
    if (url.rfind("data:image/", 0) != 0) {
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }
    const size_t comma = url.find(',');
    if (comma == std::string::npos || comma + 1 >= url.size()) {
        err = "invalid data URI image";
        return false;
    }
    out_raw = nc_decode_base64(url.data() + comma + 1, url.size() - comma - 1);
    if (out_raw.empty()) {
        err = "empty base64 image payload";
        return false;
    }
    return true;
}

struct NcEncodedImage {
    NcImageHash hash{};
    std::vector<uint16_t> emb_bf16;
    std::vector<int> token_ids;
    int n_tokens = 0;

    size_t byte_size() const noexcept {
        return emb_bf16.size() * sizeof(uint16_t) + token_ids.size() * sizeof(int);
    }
};

// Thread-safe LRU cache of encoded vision embeddings keyed by SHA-256(image_bytes),
// bounded by total RAM bytes, with single-flight deduplication across concurrent requests.
class NcImageCache {
public:
    static constexpr size_t kDefaultMaxBytes = 1024ULL * 1024ULL * 1024ULL;  // 1 GiB

    explicit NcImageCache(size_t max_bytes = kDefaultMaxBytes) : max_bytes_(max_bytes) {}

    NcImageCache(const NcImageCache&) = delete;
    NcImageCache& operator=(const NcImageCache&) = delete;

    size_t max_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return max_bytes_;
    }

    size_t bytes_used() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    size_t inflight_waiters() const {
        std::lock_guard<std::mutex> lk(mu_);
        return inflight_waiters_;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        lru_.clear();
        cur_bytes_ = 0;
    }

    // EncodeFn signature: bool(std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err)
    // If `out_bad_input` is provided, the leader's encode_fn may set `*out_bad_input = true` on invalid
    // image bytes and concurrent followers on the same failed flight receive that same classification.
    template <typename EncodeFn>
    std::shared_ptr<const NcEncodedImage> get_or_encode(const NcImageHash& hash,
                                                        EncodeFn&& encode_fn,
                                                        std::string& err,
                                                        bool* out_bad_input = nullptr) {
        if (out_bad_input) *out_bad_input = false;
        std::shared_ptr<InFlight> flight;
        bool is_leader = false;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto mit = map_.find(hash);
            if (mit != map_.end()) {
                lru_.splice(lru_.begin(), lru_, mit->second);
                return mit->second->img;
            }
            auto fit = inflight_.find(hash);
            if (fit != inflight_.end()) {
                flight = fit->second;
                ++inflight_waiters_;
            } else {
                flight = std::make_shared<InFlight>();
                inflight_.emplace(hash, flight);
                is_leader = true;
            }
        }

        if (!is_leader) {
            std::unique_lock<std::mutex> flk(flight->mu);
            flight->cv.wait(flk, [&]() { return flight->done; });
            flk.unlock();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (inflight_waiters_ > 0) --inflight_waiters_;
            }
            if (!flight->ok) {
                err = flight->err;
                if (out_bad_input) *out_bad_input = flight->bad_input;
                return nullptr;
            }
            return flight->result;
        }

        std::vector<uint16_t> bf16;
        int n_tokens = 0;
        std::string local_err;
        bool ok = false;
        bool local_bad_input = false;
        std::shared_ptr<NcEncodedImage> img;

        try {
            ok = encode_fn(bf16, n_tokens, local_err);
            local_bad_input = (!ok && out_bad_input && *out_bad_input);
            if (ok) {
                if (n_tokens < 0) {
                    ok = false;
                    local_err = "image encoder returned negative token count";
                } else {
                    img = std::make_shared<NcEncodedImage>();
                    img->hash = hash;
                    img->emb_bf16 = std::move(bf16);
                    img->n_tokens = n_tokens;
                    img->token_ids.resize((size_t)n_tokens);
                    for (int i = 0; i < n_tokens; ++i) {
                        img->token_ids[(size_t)i] = nc_image_token_id(hash, i);
                    }
                }
            }
        } catch (const std::exception& ex) {
            ok = false;
            local_err = ex.what();
        } catch (...) {
            ok = false;
            local_err = "unknown exception during image encode";
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            inflight_.erase(hash);
            if (ok && img) {
                const size_t nb = img->byte_size();
                if (nb <= max_bytes_) {
                    auto mit = map_.find(hash);
                    if (mit != map_.end()) {
                        cur_bytes_ -= mit->second->bytes;
                        mit->second->img = img;
                        mit->second->bytes = nb;
                        cur_bytes_ += nb;
                        lru_.splice(lru_.begin(), lru_, mit->second);
                    } else {
                        lru_.push_front(CacheEntry{hash, img, nb});
                        map_.emplace(hash, lru_.begin());
                        cur_bytes_ += nb;
                    }
                    while (cur_bytes_ > max_bytes_ && !lru_.empty()) {
                        const auto& back = lru_.back();
                        cur_bytes_ -= back.bytes;
                        map_.erase(back.hash);
                        lru_.pop_back();
                    }
                }
            }
        }

        {
            std::lock_guard<std::mutex> flk(flight->mu);
            flight->ok = ok;
            flight->bad_input = local_bad_input;
            flight->result = img;
            flight->err = local_err;
            flight->done = true;
        }
        flight->cv.notify_all();

        if (!ok) {
            err = local_err;
            if (out_bad_input) *out_bad_input = local_bad_input;
            return nullptr;
        }
        return img;
    }

private:
    struct CacheEntry {
        NcImageHash hash{};
        std::shared_ptr<const NcEncodedImage> img;
        size_t bytes = 0;
    };

    struct InFlight {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool ok = false;
        bool bad_input = false;
        std::shared_ptr<const NcEncodedImage> result;
        std::string err;
    };

    mutable std::mutex mu_;
    size_t max_bytes_ = kDefaultMaxBytes;
    size_t cur_bytes_ = 0;
    size_t inflight_waiters_ = 0;
    std::list<CacheEntry> lru_;
    std::unordered_map<NcImageHash, std::list<CacheEntry>::iterator, NcImageHashHasher> map_;
    std::unordered_map<NcImageHash, std::shared_ptr<InFlight>, NcImageHashHasher> inflight_;
};

// Lightweight pre-placement picture descriptor: SHA-256 hash, header-probed token count,
// and decoded binary bytes (released immediately if covered by prefix reuse or after encode).
struct NcImageMeta {
    NcImageHash hash{};
    int n_tokens = 0;
    std::vector<uint8_t> raw_bytes;
};

struct NcImageSpan {
    int start_pos = 0;
    int len = 0;
    NcImageHash hash{};
    std::vector<uint8_t> raw_bytes;
    std::shared_ptr<const NcEncodedImage> img;
};

// Replace each `id_img` placeholder in `raw_ids` with deterministic negative hash IDs
// from pre-placement metadata (hash + header-probed n_tokens) followed by `id_img_end`,
// moving `raw_bytes` into each recorded `NcImageSpan` without encoding any image yet.
inline bool nc_expand_image_placeholders(
    const std::vector<int>& raw_ids,
    int id_img,
    int id_img_end,
    std::vector<NcImageMeta>& metas,
    std::vector<int>& out_ids,
    std::vector<NcImageSpan>& out_spans,
    std::string& err) {
    out_ids.clear();
    out_spans.clear();
    size_t extra = 0;
    for (const auto& m : metas) {
        if (m.n_tokens < 0) {
            err = "negative probed image token count";
            return false;
        }
        extra += (size_t)m.n_tokens;
    }
    out_ids.reserve(raw_ids.size() + extra);
    out_spans.reserve(metas.size());

    size_t img_idx = 0;
    for (int tid : raw_ids) {
        if (tid == id_img) {
            if (img_idx >= metas.size()) {
                err = "more [IMG] placeholders than images";
                return false;
            }
            auto& m = metas[img_idx++];
            const int start = (int)out_ids.size();
            if (m.n_tokens > 0) {
                for (int i = 0; i < m.n_tokens; ++i) {
                    out_ids.push_back(nc_image_token_id(m.hash, i));
                }
                NcImageSpan sp;
                sp.start_pos = start;
                sp.len = m.n_tokens;
                sp.hash = m.hash;
                sp.raw_bytes = std::move(m.raw_bytes);
                out_spans.push_back(std::move(sp));
            } else {
                std::vector<uint8_t>().swap(m.raw_bytes);
            }
            out_ids.push_back(id_img_end);
        } else {
            out_ids.push_back(tid);
        }
    }
    if (img_idx != metas.size()) {
        err = "fewer [IMG] placeholders than images";
        return false;
    }
    return true;
}

// Overload for already-encoded images (used by unit tests and eager callers).
inline bool nc_expand_image_placeholders(
    const std::vector<int>& raw_ids,
    int id_img,
    int id_img_end,
    const std::vector<std::shared_ptr<const NcEncodedImage>>& images,
    std::vector<int>& out_ids,
    std::vector<NcImageSpan>& out_spans,
    std::string& err) {
    out_ids.clear();
    out_spans.clear();
    size_t extra = 0;
    for (const auto& img : images) {
        if (!img) {
            err = "null encoded image in placeholder expansion";
            return false;
        }
        extra += (size_t)img->n_tokens;
    }
    out_ids.reserve(raw_ids.size() + extra);
    out_spans.reserve(images.size());

    size_t img_idx = 0;
    for (int tid : raw_ids) {
        if (tid == id_img) {
            if (img_idx >= images.size()) {
                err = "more [IMG] placeholders than encoded images";
                return false;
            }
            const auto& img = images[img_idx++];
            const int start = (int)out_ids.size();
            if (img->n_tokens > 0) {
                out_ids.insert(out_ids.end(), img->token_ids.begin(), img->token_ids.end());
                NcImageSpan sp;
                sp.start_pos = start;
                sp.len = img->n_tokens;
                sp.hash = img->hash;
                sp.img = img;
                out_spans.push_back(std::move(sp));
            }
            out_ids.push_back(id_img_end);
        } else {
            out_ids.push_back(tid);
        }
    }
    if (img_idx != images.size()) {
        err = "fewer [IMG] placeholders than encoded images";
        return false;
    }
    return true;
}

inline bool nc_has_unencoded_image_spans(const std::vector<NcImageSpan>& spans, int cache_n) noexcept {
    for (const auto& sp : spans) {
        if (sp.start_pos + sp.len > cache_n && !sp.img) return true;
    }
    return false;
}

inline void nc_release_span_raw_bytes(std::vector<NcImageSpan>& spans) noexcept {
    for (auto& sp : spans) {
        std::vector<uint8_t>().swap(sp.raw_bytes);
    }
}

// Fetch or encode ONLY image spans that overlap [cache_n, ...).
// Spans strictly before `cache_n` never touch `cache` or `encode_fn` and immediately free their raw bytes.
// EncodeRawFn signature: bool(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
//                             int& out_tokens, std::string& err, bool& out_bad_input)
template <typename EncodeRawFn, typename CancelFn>
inline bool nc_encode_needed_image_spans(std::vector<NcImageSpan>& spans,
                                         int cache_n,
                                         NcImageCache& cache,
                                         EncodeRawFn&& encode_raw_fn,
                                         CancelFn&& is_cancelled,
                                         std::string& err,
                                         bool& out_cancelled,
                                         bool& out_bad_input) {
    out_cancelled = false;
    out_bad_input = false;
    for (auto& sp : spans) {
        if (sp.start_pos + sp.len <= cache_n) {
            std::vector<uint8_t>().swap(sp.raw_bytes);
            continue;
        }
        if (sp.img) {
            std::vector<uint8_t>().swap(sp.raw_bytes);
            continue;
        }
        if (is_cancelled()) {
            out_cancelled = true;
            err = "client disconnected";
            nc_release_span_raw_bytes(spans);
            return false;
        }
        bool bad_input = false;
        auto enc = cache.get_or_encode(
            sp.hash,
            [&](std::vector<uint16_t>& bf16, int& ntok, std::string& eerr) {
                return encode_raw_fn(sp.raw_bytes.data(), sp.raw_bytes.size(),
                                     bf16, ntok, eerr, bad_input);
            },
            err,
            &bad_input);
        std::vector<uint8_t>().swap(sp.raw_bytes);
        if (!enc) {
            out_bad_input = bad_input;
            nc_release_span_raw_bytes(spans);
            return false;
        }
        if (enc->n_tokens != sp.len) {
            err = "encoded image token count (" + std::to_string(enc->n_tokens) +
                  ") mismatched probed header count (" + std::to_string(sp.len) + ")";
            nc_release_span_raw_bytes(spans);
            return false;
        }
        sp.img = std::move(enc);
    }
    return true;
}

struct NcPrefillSlice {
    bool is_image = false;
    int start_pos = 0;
    int len = 0;
    std::shared_ptr<const NcEncodedImage> img;
    int img_off = 0;
    bool checkpoint_after = false;
};

// Build ordered text and image prefill slices covering [cache_n, prompt_len),
// splitting at `split_pos` (when cache_n < split_pos < prompt_len) with checkpoint_after=true.
inline std::vector<NcPrefillSlice> nc_build_prefill_slices(
    int prompt_len,
    const std::vector<NcImageSpan>& spans,
    int cache_n,
    int split_pos) {
    std::vector<NcPrefillSlice> out;
    if (cache_n < 0) cache_n = 0;
    if (cache_n >= prompt_len) return out;

    auto emit_range = [&](int r_begin, int r_end, bool ckpt_end) {
        int cur = r_begin;
        for (const auto& sp : spans) {
            const int sp_end = sp.start_pos + sp.len;
            if (sp_end <= cur) continue;
            if (sp.start_pos >= r_end) break;
            if (sp.start_pos > cur) {
                NcPrefillSlice t;
                t.is_image = false;
                t.start_pos = cur;
                t.len = sp.start_pos - cur;
                out.push_back(std::move(t));
                cur = sp.start_pos;
            }
            const int seg_end = std::min(sp_end, r_end);
            NcPrefillSlice im;
            im.is_image = true;
            im.start_pos = cur;
            im.len = seg_end - cur;
            im.img = sp.img;
            im.img_off = cur - sp.start_pos;
            out.push_back(std::move(im));
            cur = seg_end;
        }
        if (cur < r_end) {
            NcPrefillSlice t;
            t.is_image = false;
            t.start_pos = cur;
            t.len = r_end - cur;
            out.push_back(std::move(t));
        }
        if (ckpt_end && !out.empty()) {
            out.back().checkpoint_after = true;
        }
    };

    if (split_pos > cache_n && split_pos < prompt_len) {
        emit_range(cache_n, split_pos, true);
        emit_range(split_pos, prompt_len, false);
    } else {
        emit_range(cache_n, prompt_len, false);
    }
    return out;
}

}  // namespace strata::nemochonk
