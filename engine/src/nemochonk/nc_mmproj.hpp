// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"
#include "nc_image_cache.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    NcMmprojEncoder() = default;
    ~NcMmprojEncoder();

    NcMmprojEncoder(const NcMmprojEncoder&) = delete;
    NcMmprojEncoder& operator=(const NcMmprojEncoder&) = delete;

    bool is_loaded() const { return loaded_.load(std::memory_order_acquire); }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err);
    void unload();

    // Header-only image probe: parses dimensions via stbi_info_from_memory and computes the exact
    // vision token count using the shared nc_vision_grid_for_size() formula (zero pixel decode, zero GPU).
    bool probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens, std::string& err) const;

    bool encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                            int& out_tokens, std::string& err, bool* out_bad_input = nullptr) const;

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const;

private:
    struct RawWeight {
        NcQuantType qtype = NcQuantType::UNKNOWN;
        size_t offset = 0;
        size_t nbytes = 0;
        int out_d = 0;
        int in_d = 0;
        int64_t row_k = 0;
    };

    struct BlockWeights {
        RawWeight wq, wk, wv, wo, w_gate, w_up, w_down;
        size_t ln1_off = 0;
        size_t ln2_off = 0;
    };

    void unload_locked();

    mutable std::mutex gpu_mu_;
    std::atomic<bool> loaded_{false};
    bool has_img_break_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;

    uint8_t* host_weights_ = nullptr;
    size_t host_weights_bytes_ = 0;
    bool host_weights_pinned_ = false;
    size_t max_w_elems_ = 0;
    size_t max_quant_raw_bytes_ = 0;

    RawWeight w_patch_embd_, w_patch_merger_, w_mm1_, w_mm2_;
    std::vector<BlockWeights> blocks_;

    std::vector<float> norms_buf_;
    size_t pre_ln_off_ = 0;
    size_t mm_in_norm_off_ = 0;
    size_t rope_fr_off_ = 0;
    std::vector<float> img_break_;
};

}  // namespace strata::nemochonk
