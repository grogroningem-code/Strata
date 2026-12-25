// engine/src/nemochonk/nc_batch_test.hpp - Unit tests for parallel batch slots (--parallel / --slots) and NcSlotRouter.
// Header-only so it can be invoked from nc_unit_test.cpp as well as standalone nc_batch_test.cpp.
#pragma once

#include "nc_engine.hpp"
#include "nc_image_cache.hpp"
#include "nc_kld.hpp"
#include "nc_kvarn.cuh"
#include "nc_kv_stream.cuh"
#include "nc_sampling.hpp"
#include "nc_slot_router.hpp"
#include "nc_tq_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::nemochonk {
namespace batch_test_detail {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_f16_bits(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        return static_cast<uint16_t>(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
}

inline float det_weight(uint64_t& rng, float scale) {
    // xorshift64*
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    uint64_t v = rng * 2685821657736338717ULL;
    double u = (double)(v >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

inline uint8_t det_u8(uint64_t& rng) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    uint64_t v = rng * 2685821657736338717ULL;
    return static_cast<uint8_t>((v >> 56) & 0xFFu);
}

inline const char* kv_type_label(NcKvType t) {
    switch (t) {
        case NcKvType::BF16:    return "bf16";
        case NcKvType::Q8_0:    return "q8_0";
        case NcKvType::Q4_0:    return "q4_0";
        case NcKvType::KVARN5:  return "kvarn5";
        case NcKvType::KVARN65: return "kvarn65";
        case NcKvType::KVARN56: return "kvarn56";
    }
    return "unknown";
}

struct MiniStWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t offset = 0;
        size_t nbytes = 0;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> data;

    void add_bf16(const std::string& name, std::vector<int64_t> shape, uint64_t& rng, float scale, float bias = 0.0f) {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t)d;
        size_t off = data.size();
        size_t nb = n * 2;
        data.resize(off + nb);
        uint16_t* dst = reinterpret_cast<uint16_t*>(data.data() + off);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = f32_to_bf16(bias + det_weight(rng, scale));
        }
        entries.push_back({name, "BF16", std::move(shape), off, nb});
    }

    void add_bf16_vals(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        size_t off = data.size();
        size_t nb = vals.size() * 2;
        data.resize(off + nb);
        uint16_t* dst = reinterpret_cast<uint16_t*>(data.data() + off);
        for (size_t i = 0; i < vals.size(); ++i) {
            dst[i] = f32_to_bf16(vals[i]);
        }
        entries.push_back({name, "BF16", std::move(shape), off, nb});
    }

    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        size_t off = data.size();
        size_t nb = vals.size() * 4;
        data.resize(off + nb);
        std::memcpy(data.data() + off, vals.data(), nb);
        entries.push_back({name, "F32", std::move(shape), off, nb});
    }

    void add_u8(const std::string& name, std::vector<int64_t> shape, const std::vector<uint8_t>& vals) {
        size_t off = data.size();
        size_t nb = vals.size();
        data.resize(off + nb);
        std::memcpy(data.data() + off, vals.data(), nb);
        entries.push_back({name, "U8", std::move(shape), off, nb});
    }

    bool write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << "{";
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) hdr << ",";
            const auto& e = entries[i];
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j > 0) hdr << ",";
                hdr << e.shape[j];
            }
            hdr << "],\"data_offsets\":[" << e.offset << "," << (e.offset + e.nbytes) << "]}";
        }
        hdr << "}";
        std::string hstr = hdr.str();
        while ((hstr.size() % 8) != 0) hstr.push_back(' ');
        uint64_t hlen = (uint64_t)hstr.size();

        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hstr.data(), (std::streamsize)hstr.size());
        ofs.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
        return ofs.good();
    }
};

// Build a tiny deterministic NemoChonk safetensors directory:
//   hybrid_layer_pattern = "M-*-" (Block 0: GDP + DENSE, Block 1: DSA_MQA + DENSE)
//   head_dim = 256, n_kv_heads = 1 (required by KVarN), dsa.topk = 8.
inline bool create_mini_model(const std::string& dir, bool with_mtp = false, bool structured_mtp = false) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;

    const int H = 256;
    const int head_dim = 256;
    const int n_heads = 2;
    const int n_kv_heads = 1;
    const int hidden_dim = 512;
    const int vocab = 128;
    const int dsa_topk = 8;
    const int dsa_n_heads = 2;
    const int dsa_head_dim = 128;  // the indexer kernels assume 128 (k_dsa_indexer_scores_vec)
    const int gdp_n_qk = 2;
    const int gdp_n_v = 2;
    const int gdp_qk_d = 128;  // the GDP recurrence kernels assume a 128-wide key head
    const int gdp_v_d = 64;
    const int gdp_hh = 3;      // Householder-3, as in the real model

    {
        std::ofstream pf(dir + "/params.json");
        if (!pf) return false;
        pf << "{\n"
           << "  \"dim\": " << H << ",\n"
           << "  \"n_layers\": 4,\n"
           << "  \"head_dim\": " << head_dim << ",\n"
           << "  \"hidden_dim\": " << hidden_dim << ",\n"
           << "  \"n_heads\": " << n_heads << ",\n"
           << "  \"n_kv_heads\": " << n_kv_heads << ",\n"
           << "  \"norm_eps\": 1e-5,\n"
           << "  \"vocab_size\": " << vocab << ",\n"
           << "  \"tied_embeddings\": false,\n"
           << "  \"max_position_embeddings\": 512,\n"
           << "  \"hybrid_layer_pattern\": \"M-*-\",\n"
           << "  \"squared_relu_tanh_clamp_scale\": 8.0,\n"
           << "  \"unemb_logits_in_fp32\": true,\n"
           << "  \"dsa\": {\"topk\": " << dsa_topk << ", \"n_heads\": " << dsa_n_heads
           << ", \"head_dim\": " << dsa_head_dim << ", \"norm_eps\": 1e-5, \"sharing\": \"mqa\"},\n"
           << "  \"gdp\": {\"n_qk_heads\": " << gdp_n_qk << ", \"n_v_heads\": " << gdp_n_v
           << ", \"qk_head_dim\": " << gdp_qk_d << ", \"v_head_dim\": " << gdp_v_d
           << ", \"conv_kernel_size\": 4, \"num_householder\": " << gdp_hh << "},\n"
           << "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.5}}}";
        if (with_mtp) {
            pf << ",\n"
               << "  \"moe\": {\"num_experts\": 4, \"num_experts_per_tok\": 2, \"expert_latent_dim\": 64, "
               << "\"expert_hidden_dim\": 128, \"routed_scale\": 1.0, \"use_load_balancing_bias\": true},\n"
               << "  \"mtp\": {\"depth\": 3, \"n_layers\": 1, \"is_moe\": true, \"shortcut_moe\": false}\n";
        } else {
            pf << "\n";
        }
        pf << "}\n";
    }

    MiniStWriter w;
    uint64_t rng = 0x123456789ABCDEF1ULL;
    auto add_wide = [&](const std::string& pref) {
        w.add_f32(pref + ".reader.read_logit", {3}, {0.5f, -0.2f, 0.1f});
        w.add_f32(pref + ".writer.write_logit", {3}, {0.4f, 0.1f, -0.3f});
        w.add_f32(pref + ".writer.discount.retention_logit", {3}, {1.0f, 0.5f, 0.2f});
    };

    // When structured_mtp=true, keep trunk/MTP layer perturbations small and wire disjoint 8-coord
    // blocks in tok_embeddings, output.weight, and mtp_linear so:
    //   Trunk verifier:   4 -> 6, 6 -> 8, 8 -> 4, other -> 4
    //   MTP full-head:    4 -> 6 (ACCEPT), 6 -> 5 (odd distractor, REJECT), 8 -> 10 (REJECT)
    //   MTP draft-vocab:  4 -> 6 (ACCEPT), 6 -> 8 (5 excluded from even shortlist, ACCEPT), 8 -> 10 (REJECT)
    // This guarantees partial acceptance + partial rollback in both modes and ensures draft-vocab
    // fails loudly if step_mtp_batch drafts with the full head.
    const float ls = structured_mtp ? 0.25f : 1.0f;
    if (structured_mtp) {
        std::vector<float> emb((size_t)vocab * H);
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = det_weight(rng, 0.05f);
        for (int tok = 0; tok < vocab; ++tok) {
            const int blk = (tok == 4) ? 0 : (tok == 6) ? 8 : (tok == 8) ? 16 : 24;
            for (int k = 0; k < 8; ++k) emb[(size_t)tok * H + blk + k] += 2.0f;
        }
        w.add_bf16_vals("tok_embeddings.weight", {vocab, H}, emb);
    } else {
        w.add_bf16("tok_embeddings.weight", {vocab, H}, rng, 0.25f);
    }

    // Sublayer 0: GDP mixer
    {
        const std::string p = "layers.0";
        const std::string ap = p + ".attention";
        const int q_dim = gdp_n_qk * gdp_qk_d;
        // Same shapes as NcConfig::gdp_k_dim/gdp_v_dim/gdp_o_dim: K and V carry one row block per Householder step.
        const int k_dim = gdp_n_qk * gdp_hh * gdp_qk_d;
        const int v_dim = gdp_n_v * gdp_hh * gdp_v_d;
        const int o_dim = gdp_n_v * gdp_v_d;
        w.add_bf16(p + ".attention_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".attention_connection");
        w.add_bf16(ap + ".wq.weight", {q_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".wk.weight", {k_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".wv.weight", {v_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".wo_gate.weight", {o_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".w_decay.weight", {gdp_n_v, H}, rng, 0.05f * ls);
        w.add_bf16(ap + ".w_beta.weight", {gdp_n_v * gdp_hh, H}, rng, 0.05f * ls);
        w.add_bf16(ap + ".q_conv1d.weight", {q_dim, 1, 4}, rng, 0.10f * ls);
        w.add_bf16(ap + ".k_conv1d.weight", {k_dim, 1, 4}, rng, 0.10f * ls);
        w.add_bf16(ap + ".v_conv1d.weight", {v_dim, 1, 4}, rng, 0.10f * ls);
        w.add_f32(ap + ".decay.A_log", {gdp_n_v}, {-0.5f, -0.3f});
        w.add_f32(ap + ".decay.dt_bias", {gdp_n_v}, {0.1f, 0.2f});
        w.add_bf16(ap + ".o_norm.weight", {o_dim}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".wo.weight", {H, o_dim}, rng, 0.08f * ls);
    }

    // Sublayer 1: Dense FFN
    {
        const std::string p = "layers.1";
        w.add_bf16(p + ".ffn_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".ffn_connection");
        w.add_bf16(p + ".ffn.ffn.w1.weight", {hidden_dim, H}, rng, 0.06f * ls);
        w.add_bf16(p + ".ffn.ffn.w2.weight", {H, hidden_dim}, rng, 0.06f * ls);
    }

    // Sublayer 2: DSA MQA mixer
    {
        const std::string p = "layers.2";
        const std::string ap = p + ".attention";
        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;
        const int idx_q_dim = dsa_n_heads * dsa_head_dim;
        const int idx_k_dim = dsa_head_dim;
        w.add_bf16(p + ".attention_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".attention_connection");
        w.add_bf16(ap + ".wq.weight", {q_dim, H}, rng, 0.07f * ls);
        w.add_bf16(ap + ".wk.weight", {kv_dim, H}, rng, 0.07f * ls);
        w.add_bf16(ap + ".wv.weight", {kv_dim, H}, rng, 0.07f * ls);
        w.add_bf16(ap + ".wo.weight", {H, q_dim}, rng, 0.07f * ls);
        w.add_bf16(ap + ".indexer.q_input_norm.weight", {H}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".indexer.q_input_norm.bias", {H}, rng, 0.02f);
        w.add_bf16(ap + ".indexer.wq_b.weight", {idx_q_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".indexer.wk.weight", {idx_k_dim, H}, rng, 0.08f * ls);
        w.add_bf16(ap + ".indexer.k_norm.weight", {idx_k_dim}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".indexer.k_norm.bias", {idx_k_dim}, rng, 0.02f);
        w.add_bf16(ap + ".indexer.weights_proj.weight", {dsa_n_heads, H}, rng, 0.08f * ls);
    }

    // Sublayer 3: Dense FFN
    {
        const std::string p = "layers.3";
        w.add_bf16(p + ".ffn_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".ffn_connection");
        w.add_bf16(p + ".ffn.ffn.w1.weight", {hidden_dim, H}, rng, 0.06f * ls);
        w.add_bf16(p + ".ffn.ffn.w2.weight", {H, hidden_dim}, rng, 0.06f * ls);
    }

    w.add_f32("wide_residual_readout.read_logit", {3}, {0.3f, -0.1f, 0.2f});
    w.add_bf16("norm.weight", {H}, rng, 0.05f, 1.0f);
    if (structured_mtp) {
        std::vector<float> out_w((size_t)vocab * H);
        for (size_t i = 0; i < out_w.size(); ++i) out_w[i] = det_weight(rng, 0.05f);
        for (int k = 0; k < 8; ++k) {
            out_w[(size_t)6  * H + 0  + k] += 0.45f; // Block 0 -> token 6
            out_w[(size_t)8  * H + 8  + k] += 0.45f; // Block 1 -> token 8 (trunk)
            out_w[(size_t)4  * H + 16 + k] += 0.45f; // Block 2 -> token 4 (trunk)
            out_w[(size_t)4  * H + 24 + k] += 0.45f; // Block 3 -> token 4 (default)
            out_w[(size_t)5  * H + 32 + k] += 0.60f; // Block 4 -> token 5 (odd, wins full head)
            out_w[(size_t)8  * H + 32 + k] += 0.35f; // Block 4 -> token 8 (even, wins draft vocab)
            out_w[(size_t)10 * H + 40 + k] += 0.45f; // Block 5 -> token 10 (always rejected)
            out_w[(size_t)12 * H + 40 + k] += 0.42f; // Block 5 -> token 12 (even runner-up, lowers top-1 prob to ~0.80)
        }
        w.add_bf16_vals("output.weight", {vocab, H}, out_w);
    } else {
        w.add_bf16("output.weight", {vocab, H}, rng, 0.08f);
    }

    if (with_mtp) {
        NcConfig parsed_cfg;
        std::string cfg_err;
        if (!parse_nc_config(dir + "/params.json", parsed_cfg, cfg_err)) {
            std::fprintf(stderr, "FAIL: parse_nc_config on mini MTP model: %s\n", cfg_err.c_str());
            return false;
        }
        if (!parsed_cfg.has_mtp) {
            std::fprintf(stderr, "FAIL: parsed mini MTP params.json has has_mtp=false\n");
            return false;
        }
        const int E = parsed_cfg.num_experts;
        const int L = parsed_cfg.expert_latent_dim;
        const int I = parsed_cfg.expert_hidden_dim;
        if (E <= 0 || L <= 0 || I <= 0 || (L % 32) != 0 || (I % 32) != 0) {
            std::fprintf(stderr, "FAIL: invalid MoE dims in mini MTP config (E=%d L=%d I=%d)\n", E, L, I);
            return false;
        }

        // MTP projection + norms (nc_engine.cu Safetensors loader)
        w.add_bf16("mtp_norm_e.weight", {H}, rng, 0.05f, 1.0f);
        w.add_bf16("mtp_norm_h.weight", {H}, rng, 0.05f, 1.0f);
        if (structured_mtp) {
            std::vector<float> ml((size_t)H * (size_t)(2 * H));
            for (size_t i = 0; i < ml.size(); ++i) ml[i] = det_weight(rng, 0.01f);
            // nc_concat_bf16 places e_norm in columns [0, H) and h_norm in [H, 2*H)
            for (int k = 0; k < 8; ++k) {
                ml[(size_t)(0  + k) * (2 * H) + (0  + k)] += 1.0f; // 4 -> Block 0 (6)
                ml[(size_t)(32 + k) * (2 * H) + (8  + k)] += 1.0f; // 6 -> Block 4 (5 full / 8 draft-vocab)
                ml[(size_t)(40 + k) * (2 * H) + (16 + k)] += 1.0f; // 8 -> Block 5 (10, rejected)
                ml[(size_t)(24 + k) * (2 * H) + (24 + k)] += 1.0f; // other -> Block 3 (4)
            }
            w.add_bf16_vals("mtp_linear.weight", {H, 2 * H}, ml);
        } else {
            w.add_bf16("mtp_linear.weight", {H, 2 * H}, rng, 0.06f);
        }
        w.add_bf16("mtp_norm.weight", {H}, rng, 0.05f, 1.0f);

        // MTP DSA attention layer (mtp_layers.0.attention.*)
        {
            const std::string ap = "mtp_layers.0.attention";
            const int q_dim = n_heads * head_dim;
            const int kv_dim = n_kv_heads * head_dim;
            const int idx_q_dim = dsa_n_heads * dsa_head_dim;
            const int idx_k_dim = dsa_head_dim;
            w.add_bf16("mtp_layers.0.attention_norm.weight", {H}, rng, 0.05f, 1.0f);
            w.add_bf16(ap + ".wq.weight", {q_dim, H}, rng, 0.07f * ls);
            w.add_bf16(ap + ".wk.weight", {kv_dim, H}, rng, 0.07f * ls);
            w.add_bf16(ap + ".wv.weight", {kv_dim, H}, rng, 0.07f * ls);
            w.add_bf16(ap + ".wo.weight", {H, q_dim}, rng, 0.07f * ls);
            w.add_bf16(ap + ".indexer.q_input_norm.weight", {H}, rng, 0.05f, 1.0f);
            w.add_bf16(ap + ".indexer.q_input_norm.bias", {H}, rng, 0.02f);
            w.add_bf16(ap + ".indexer.wq_b.weight", {idx_q_dim, H}, rng, 0.08f * ls);
            w.add_bf16(ap + ".indexer.wk.weight", {idx_k_dim, H}, rng, 0.08f * ls);
            w.add_bf16(ap + ".indexer.k_norm.weight", {idx_k_dim}, rng, 0.05f, 1.0f);
            w.add_bf16(ap + ".indexer.k_norm.bias", {idx_k_dim}, rng, 0.02f);
            w.add_bf16(ap + ".indexer.weights_proj.weight", {dsa_n_heads, H}, rng, 0.08f * ls);
        }

        // MTP MoE FFN layer (mtp_layers.0.*)
        {
            const std::string mp = "mtp_layers.0";
            w.add_bf16(mp + ".ffn_norm.weight", {H}, rng, 0.05f, 1.0f);
            if (parsed_cfg.mtp_shortcut_moe) {
                w.add_bf16(mp + ".shortcut_moe_pre_norm.weight", {H}, rng, 0.05f, 1.0f);
            }
            w.add_bf16(mp + ".gate.weight", {E, H}, rng, 0.08f * ls);
            if (parsed_cfg.use_load_balancing_bias) {
                w.add_f32(mp + ".router_biases", {E}, std::vector<float>((size_t)E, 0.0f));
            }
            w.add_bf16(mp + ".routed_expert_down_proj.weight", {L, H}, rng, 0.08f * ls);
            w.add_bf16(mp + ".routed_expert_norm.weight", {L}, rng, 0.05f, 1.0f);
            w.add_bf16(mp + ".routed_expert_up_proj.weight", {H, L}, rng, 0.08f * ls);
            w.add_bf16(mp + ".shared_experts.w1.weight", {I, H}, rng, 0.06f * ls);
            w.add_bf16(mp + ".shared_experts.w2.weight", {H, I}, rng, 0.06f * ls);

            const size_t w1_p_nb = (size_t)I * (size_t)(L / 2);
            const size_t w1_s_nb = (size_t)I * (size_t)(L / 32);
            const size_t w2_p_nb = (size_t)L * (size_t)(I / 2);
            const size_t w2_s_nb = (size_t)L * (size_t)(I / 32);
            const uint8_t exp_scale = structured_mtp ? 120u : 123u;
            for (int e = 0; e < E; ++e) {
                const std::string ep = mp + ".experts." + std::to_string(e);
                std::vector<uint8_t> w1p(w1_p_nb), w1s(w1_s_nb, exp_scale);
                std::vector<uint8_t> w2p(w2_p_nb), w2s(w2_s_nb, exp_scale);
                for (size_t k = 0; k < w1_p_nb; ++k) w1p[k] = det_u8(rng);
                for (size_t k = 0; k < w2_p_nb; ++k) w2p[k] = det_u8(rng);
                w.add_u8(ep + ".w1.weight", {I, L / 2}, w1p);
                w.add_u8(ep + ".w1.weight_scale", {I, L / 32}, w1s);
                w.add_u8(ep + ".w2.weight", {L, I / 2}, w2p);
                w.add_u8(ep + ".w2.weight_scale", {L, I / 32}, w2s);
            }
        }
    }

    return w.write(dir + "/consolidated.safetensors");
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!(d <= mx)) mx = d;  // NaN in either input propagates and fails the check
    }
    return mx;
}

inline bool test_slot_router() {
    std::printf("[nc_batch_test] 1. NcSlotRouter routing & long-chat protection...\n");
    NcSlotRouter r(4);
    int64_t t = 1000;

    // Empty slots assigned 0, 1, 2, 3
    std::vector<int> p0(2500, 7);
    std::vector<int> p1(500, 11);
    std::vector<int> p2(300, 13);
    std::vector<int> p3(400, 17);

    auto d0 = r.select_slot(p0.data(), (int)p0.size(), t);
    if (d0.slot_id != 0 || d0.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL: expected empty slot 0\n"); return false;
    }
    r.mark_busy(0, t);
    r.mark_idle(0, (int)p0.size(), p0, t);  // long chat (>= 2048), oldest timestamp

    t += 1000;
    auto d1 = r.select_slot(p1.data(), (int)p1.size(), t);
    if (d1.slot_id != 1 || d1.reason != NcRouteReason::EmptySlot) {
        std::fprintf(stderr, "FAIL: expected empty slot 1\n"); return false;
    }
    r.mark_busy(1, t);
    r.mark_idle(1, (int)p1.size(), p1, t);

    t += 1000;
    auto d2 = r.select_slot(p2.data(), (int)p2.size(), t);
    r.mark_busy(2, t);
    r.mark_idle(2, (int)p2.size(), p2, t);

    t += 1000;
    auto d3 = r.select_slot(p3.data(), (int)p3.size(), t);
    r.mark_busy(3, t);
    r.mark_idle(3, (int)p3.size(), p3, t);
    if (d2.slot_id != 2 || d3.slot_id != 3) {
        std::fprintf(stderr, "FAIL: expected empty slots 2 and 3\n"); return false;
    }

    // Prefix match picks slot 2 even though slot 0 is older
    t += 1000;
    std::vector<int> p2_follow = p2;
    p2_follow.push_back(99);
    auto dp = r.select_slot(p2_follow.data(), (int)p2_follow.size(), t);
    if (dp.slot_id != 2 || dp.reason != NcRouteReason::PrefixMatch || dp.matched_prefix != 300) {
        std::fprintf(stderr, "FAIL: expected prefix match on slot 2 (got slot=%d matched=%d)\n",
                     dp.slot_id, dp.matched_prefix);
        return false;
    }

    // Checkpoint prefix match
    r.set_checkpoints(3, {std::vector<int>(200, 42)});
    std::vector<int> p_cp(205, 42);
    auto dcp = r.select_slot(p_cp.data(), (int)p_cp.size(), t);
    if (dcp.slot_id != 3 || dcp.reason != NcRouteReason::PrefixMatch || dcp.matched_prefix != 200) {
        std::fprintf(stderr, "FAIL: expected checkpoint prefix match on slot 3\n"); return false;
    }

    // Long-chat protection: slot 0 is LRU (t=1000) with 2500 tokens (within 10 min),
    // slot 1 is next oldest (t=2000) with 500 tokens. Short side request must evict slot 1, NOT slot 0!
    std::vector<int> short_req(64, 123);
    auto dshort = r.select_slot(short_req.data(), (int)short_req.size(), t);
    if (dshort.slot_id != 1 || dshort.reason != NcRouteReason::LruEvict || dshort.evicted_long_chat) {
        std::fprintf(stderr, "FAIL: long-chat protection violated (got slot=%d reason=%s)\n",
                     dshort.slot_id, nc_route_reason_name(dshort.reason));
        return false;
    }

    // After > 10 minutes (600,000 ms), slot 0 is no longer protected and LRU evicts slot 0
    auto dold = r.select_slot(short_req.data(), (int)short_req.size(), t + 610000);
    if (dold.slot_id != 0 || dold.evicted_long_chat) {
        std::fprintf(stderr, "FAIL: expired long chat should be evictable by LRU (got slot=%d)\n", dold.slot_id);
        return false;
    }

    // All busy -> returns -1
    for (int s = 0; s < 4; ++s) r.mark_busy(s, t);
    auto dbusy = r.select_slot(short_req.data(), (int)short_req.size(), t);
    if (dbusy.slot_id != -1) {
        std::fprintf(stderr, "FAIL: expected NoSlotAvailable when all slots busy\n"); return false;
    }

    std::printf("[nc_batch_test]   PASS: NcSlotRouter\n");
    return true;
}

inline bool test_batched_decode_parity(const std::string& model_dir, NcKvType kv_type, int n_slots,
                                       NcIdxKvType idx_type = NcIdxKvType::BF16) {
    const std::string label = std::string(kv_type_label(kv_type)) + (idx_type == NcIdxKvType::KVARN5 ? " idx=kvarn5" : "");
    const char* kv_name = label.c_str();
    std::printf("[nc_batch_test] 2. Batched decode parity (%d slots, kv=%s)...\n", n_slots, kv_name);

    // Prompts of different lengths (spanning both < dsa_topk=8 and > dsa_topk=8)
    const std::vector<std::vector<int>> all_prompts = {
        {1, 5, 9, 13, 17},
        {1, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29},
        {1, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52},
        {1, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94},
    };
    // KVarN5 index: 100 fixed tokens, different per slot, so that keys written to the wrong slot change what is selected.
    const bool fixed_tokens = idx_type == NcIdxKvType::KVARN5;
    const int steps = fixed_tokens ? 100 : 6;
    auto fixed_tok = [](int s, int k) { return 1 + ((k * 7 + s * 31) % 120); };

    // Step 1: Solo N=1 reference runs
    std::vector<std::vector<int>> ref_tokens((size_t)n_slots);
    std::vector<std::vector<std::vector<float>>> ref_logits((size_t)n_slots);
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.kv_type = kv_type;
        opts.idx_kv_type = idx_type;
        opts.max_slots = 1;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: solo load(%s): %s\n", kv_name, err.c_str());
            return false;
        }
        for (int s = 0; s < n_slots; ++s) {
            eng.reset_state();
            int next_id = 0;
            std::vector<float> lg;
            if (!eng.forward_tokens(all_prompts[(size_t)s].data(), (int)all_prompts[(size_t)s].size(),
                                    true, &lg, &next_id, err)) {
                std::fprintf(stderr, "FAIL: solo prefill slot %d: %s\n", s, err.c_str());
                return false;
            }
            ref_tokens[(size_t)s].push_back(next_id);
            ref_logits[(size_t)s].push_back(lg);
            for (int k = 0; k < steps; ++k) {
                int tid = fixed_tokens ? fixed_tok(s, k) : next_id;
                if (!eng.forward_tokens(&tid, 1, true, &lg, &next_id, err)) {
                    std::fprintf(stderr, "FAIL: solo decode slot %d step %d: %s\n", s, k, err.c_str());
                    return false;
                }
                ref_tokens[(size_t)s].push_back(next_id);
                ref_logits[(size_t)s].push_back(lg);
            }
        }
    }

    // Step 2: Batched N-slot run
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.kv_type = kv_type;
        opts.idx_kv_type = idx_type;
        opts.max_slots = n_slots;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: batched load(%d, %s): %s\n", n_slots, kv_name, err.c_str());
            return false;
        }

        std::vector<int> cur_tok((size_t)n_slots, 0);
        for (int s = 0; s < n_slots; ++s) {
            std::vector<float> lg;
            if (!eng.forward_tokens_slot(s, all_prompts[(size_t)s].data(), (int)all_prompts[(size_t)s].size(),
                                         true, &lg, &cur_tok[(size_t)s], err)) {
                std::fprintf(stderr, "FAIL: batched prefill slot %d: %s\n", s, err.c_str());
                return false;
            }
            const float diff = max_abs_diff(lg, ref_logits[(size_t)s][0]);
            if (cur_tok[(size_t)s] != ref_tokens[(size_t)s][0] || diff > 1e-2f) {
                std::fprintf(stderr, "FAIL: prefill mismatch slot %d: tok %d vs %d, max_diff=%.5f\n",
                             s, cur_tok[(size_t)s], ref_tokens[(size_t)s][0], diff);
                return false;
            }
        }

        for (int k = 0; k < steps; ++k) {
            std::vector<int> in_tok = cur_tok;
            if (fixed_tokens) for (int s = 0; s < n_slots; ++s) in_tok[(size_t)s] = fixed_tok(s, k);
            std::vector<std::vector<float>> out_lg((size_t)n_slots);
            std::vector<NcBatchItem> items((size_t)n_slots);
            for (int s = 0; s < n_slots; ++s) {
                items[(size_t)s].slot = s;
                items[(size_t)s].token_ids = &in_tok[(size_t)s];
                items[(size_t)s].count = 1;
                items[(size_t)s].need_full_logits = true;
                items[(size_t)s].out_last_logits = &out_lg[(size_t)s];
                items[(size_t)s].out_greedy_id = &cur_tok[(size_t)s];
            }
            if (!eng.forward_batch(items, err)) {
                std::fprintf(stderr, "FAIL: forward_batch step %d: %s\n", k, err.c_str());
                return false;
            }
            for (int s = 0; s < n_slots; ++s) {
                const float diff = max_abs_diff(out_lg[(size_t)s], ref_logits[(size_t)s][(size_t)(k + 1)]);
                if (cur_tok[(size_t)s] != ref_tokens[(size_t)s][(size_t)(k + 1)] || diff > 1e-2f) {
                    std::fprintf(stderr, "FAIL: decode mismatch slot %d step %d: tok %d vs %d, max_diff=%.5f\n",
                                 s, k, cur_tok[(size_t)s], ref_tokens[(size_t)s][(size_t)(k + 1)], diff);
                    return false;
                }
            }
        }
    }

    std::printf("[nc_batch_test]   PASS: %d slots kv=%s\n", n_slots, kv_name);
    return true;
}

inline bool test_interleaved_prefill_and_rewind(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 3. Interleaved prefill + per-slot rewind (kv=%s)...\n", kv_name);

    const std::vector<int> p0 = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21};
    const std::vector<int> p1 = {1, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52};
    const std::vector<int> p2 = {1, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84};
    const std::vector<int> p0_branch = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 99, 100};

    // Solo baselines for p0_branch, p1 (6 decode steps), and p2 (3 decode steps)
    std::vector<int> ref_p0b, ref_p1, ref_p2;
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: solo baseline load: %s\n", err.c_str());
            return false;
        }
        auto run_solo = [&](const std::vector<int>& pr, int n_dec, std::vector<int>& out) -> bool {
            eng.reset_state();
            int tid = 0;
            if (!eng.forward_tokens(pr.data(), (int)pr.size(), false, nullptr, &tid, err)) return false;
            out.push_back(tid);
            for (int k = 0; k < n_dec; ++k) {
                int in = tid;
                if (!eng.forward_tokens(&in, 1, false, nullptr, &tid, err)) return false;
                out.push_back(tid);
            }
            return true;
        };
        if (!run_solo(p0_branch, 3, ref_p0b) || !run_solo(p1, 6, ref_p1) || !run_solo(p2, 3, ref_p2)) {
            std::fprintf(stderr, "FAIL: solo baseline run: %s\n", err.c_str());
            return false;
        }
    }

    // Multi-slot interleaved prefill + per-slot rewind
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.kv_type = kv_type;
        opts.max_slots = 3;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: 3-slot load: %s\n", err.c_str());
            return false;
        }

        int t0 = 0, t1 = 0, t2 = 0;
        if (!eng.forward_tokens_slot(0, p0.data(), (int)p0.size(), false, nullptr, &t0, err)) return false;
        if (!eng.save_prefix_checkpoint_slot(0)) {
            std::fprintf(stderr, "FAIL: save_prefix_checkpoint_slot(0)\n");
            return false;
        }
        if (!eng.forward_tokens_slot(1, p1.data(), (int)p1.size(), false, nullptr, &t1, err)) return false;

        std::vector<int> got_p1 = {t1};

        // Interleave slot 2 prefill (chunk 1 of 2) while slots 0 and 1 decode
        if (!eng.forward_tokens_slot(2, p2.data(), 8, false, nullptr, nullptr, err)) return false;
        for (int step = 0; step < 2; ++step) {
            int in0 = t0, in1 = t1;
            std::vector<NcBatchItem> items(2);
            items[0] = {0, &in0, nullptr, 1, false, nullptr, &t0};
            items[1] = {1, &in1, nullptr, 1, false, nullptr, &t1};
            if (!eng.forward_batch(items, err)) return false;
            got_p1.push_back(t1);
        }

        // Finish slot 2 prefill (chunk 2 of 2)
        if (!eng.forward_tokens_slot(2, p2.data() + 8, (int)p2.size() - 8, false, nullptr, &t2, err)) return false;
        std::vector<int> got_p2 = {t2};

        // Rewind slot 0 back to its checkpoint via reuse_prefix_slot and prefill branch tail [99, 100],
        // verifying slot 1 and slot 2 are completely untouched!
        const int reused0 = eng.reuse_prefix_slot(0, p0_branch.data(), (int)p0_branch.size(), err);
        if (reused0 != (int)p0.size()) {
            std::fprintf(stderr, "FAIL: expected slot 0 to reuse %zu tokens via checkpoint, got %d\n",
                         p0.size(), reused0);
            return false;
        }
        if (!eng.forward_tokens_slot(0, p0_branch.data() + reused0, (int)p0_branch.size() - reused0,
                                     false, nullptr, &t0, err)) return false;
        std::vector<int> got_p0b = {t0};

        // Decode all 3 slots together for 3 more steps
        for (int step = 0; step < 3; ++step) {
            int in0 = t0, in1 = t1, in2 = t2;
            std::vector<NcBatchItem> items(3);
            items[0] = {0, &in0, nullptr, 1, false, nullptr, &t0};
            items[1] = {1, &in1, nullptr, 1, false, nullptr, &t1};
            items[2] = {2, &in2, nullptr, 1, false, nullptr, &t2};
            if (!eng.forward_batch(items, err)) return false;
            got_p0b.push_back(t0);
            got_p1.push_back(t1);
            got_p2.push_back(t2);
        }

        // One more step for slot 1 to match ref_p1 length
        {
            int in1 = t1;
            std::vector<NcBatchItem> items(1);
            items[0] = {1, &in1, nullptr, 1, false, nullptr, &t1};
            if (!eng.forward_batch(items, err)) return false;
            got_p1.push_back(t1);
        }

        if (got_p0b != ref_p0b) {
            std::fprintf(stderr, "FAIL: slot 0 post-rewind tokens differ from solo baseline\n");
            return false;
        }
        if (got_p1 != ref_p1) {
            std::fprintf(stderr, "FAIL: slot 1 tokens leaked/differed after slot 0 rewind + slot 2 prefill\n");
            return false;
        }
        if (got_p2 != ref_p2) {
            std::fprintf(stderr, "FAIL: slot 2 interleaved-prefill tokens differ from solo baseline\n");
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: interleaved prefill & per-slot rewind kv=%s\n", kv_name);
    return true;
}

inline bool write_draft_vocab_file(const std::string& path, const std::vector<int32_t>& ids) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    return ofs.good();
}

inline bool test_mtp_batch_2slot(const std::string& model_dir, const std::string& draft_vocab_path) {
    const char* mode = draft_vocab_path.empty() ? "full-head" : "draft-vocab";
    std::printf("[nc_batch_test] 4. 2-slot MTP batch greedy + rollback (%s)...\n", mode);

    const std::vector<int> p0 = {1, 5, 12, 23, 7, 19, 31, 4, 8, 15};
    const std::vector<int> p1 = {2, 9, 14, 6, 27, 3, 18, 22, 11, 25, 30, 4};
    const int mtp_depth = 3;
    const int steps = 6;

    // Step 1: Solo N=1 reference runs for each prompt
    std::vector<int> ref_0, ref_1;
    uint64_t solo_drafted = 0, solo_accepted = 0;
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = NcKvType::BF16;
        opts.max_slots = 1;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.mtp_draft_vocab_path = draft_vocab_path;
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: solo MTP load(%s): %s\n", mode, err.c_str());
            return false;
        }
        if (!eng.placement().mtp_loaded) {
            std::fprintf(stderr, "FAIL: solo MTP load(%s) did not load MTP head\n", mode);
            return false;
        }

        auto run_solo = [&](const std::vector<int>& prompt, std::vector<int>& out) -> bool {
            eng.reset_state();
            int tok = 0;
            if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL: solo MTP prefill(%s): %s\n", mode, err.c_str());
                return false;
            }
            out.clear();
            out.push_back(tok);
            for (int k = 0; k < steps; ++k) {
                std::vector<int> step_toks;
                if (!eng.step_mtp_greedy(tok, mtp_depth, step_toks, err)) {
                    std::fprintf(stderr, "FAIL: solo step_mtp_greedy(%s) step %d: %s\n", mode, k, err.c_str());
                    return false;
                }
                if (step_toks.empty()) {
                    std::fprintf(stderr, "FAIL: solo step_mtp_greedy(%s) returned 0 tokens\n", mode);
                    return false;
                }
                for (int t : step_toks) out.push_back(t);
                tok = step_toks.back();
            }
            return true;
        };

        if (!run_solo(p0, ref_0) || !run_solo(p1, ref_1)) return false;
        solo_drafted = eng.stats().mtp_drafted;
        solo_accepted = eng.stats().mtp_accepted;
    }

    // Step 2: Batched 2-slot step_mtp_batch run
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = NcKvType::BF16;
        opts.max_slots = 2;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.mtp_draft_vocab_path = draft_vocab_path;
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: 2-slot MTP load(%s): %s\n", mode, err.c_str());
            return false;
        }
        if (!eng.placement().mtp_loaded) {
            std::fprintf(stderr, "FAIL: 2-slot MTP load(%s) did not load MTP head\n", mode);
            return false;
        }

        int t0 = 0, t1 = 0;
        if (!eng.forward_tokens_slot(0, p0.data(), (int)p0.size(), false, nullptr, &t0, err)) {
            std::fprintf(stderr, "FAIL: 2-slot MTP prefill slot 0(%s): %s\n", mode, err.c_str());
            return false;
        }
        if (!eng.forward_tokens_slot(1, p1.data(), (int)p1.size(), false, nullptr, &t1, err)) {
            std::fprintf(stderr, "FAIL: 2-slot MTP prefill slot 1(%s): %s\n", mode, err.c_str());
            return false;
        }
        std::vector<int> got_0 = {t0};
        std::vector<int> got_1 = {t1};
        bool saw_partial_accept = false;

        for (int k = 0; k < steps; ++k) {
            std::vector<NcMtpBatchSlot> batch(2);
            batch[0].slot = 0;
            batch[0].last_token = t0;
            batch[0].depth = mtp_depth;
            batch[1].slot = 1;
            batch[1].last_token = t1;
            batch[1].depth = mtp_depth;

            if (!eng.step_mtp_batch(batch, err)) {
                std::fprintf(stderr, "FAIL: step_mtp_batch(%s) step %d: %s\n", mode, k, err.c_str());
                return false;
            }
            if (batch[0].out_tokens.empty() || batch[1].out_tokens.empty()) {
                std::fprintf(stderr, "FAIL: step_mtp_batch(%s) step %d returned empty out_tokens\n", mode, k);
                return false;
            }
            for (int s = 0; s < 2; ++s) {
                const size_t n_out = batch[(size_t)s].out_tokens.size();
                if (n_out >= 2 && n_out <= (size_t)mtp_depth) saw_partial_accept = true;
            }
            for (int t : batch[0].out_tokens) got_0.push_back(t);
            for (int t : batch[1].out_tokens) got_1.push_back(t);
            t0 = batch[0].out_tokens.back();
            t1 = batch[1].out_tokens.back();
        }

        if (got_0 != ref_0) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(%s) slot 0 tokens (%zu) differ from solo baseline (%zu)\n",
                         mode, got_0.size(), ref_0.size());
            return false;
        }
        if (got_1 != ref_1) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(%s) slot 1 tokens (%zu) differ from solo baseline (%zu)\n",
                         mode, got_1.size(), ref_1.size());
            return false;
        }

        const auto& st = eng.stats();
        if (st.mtp_drafted != solo_drafted || st.mtp_accepted != solo_accepted) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(%s) draft/accept counts differ from solo (drafted %llu vs %llu, accepted %llu vs %llu)\n",
                         mode, (unsigned long long)st.mtp_drafted, (unsigned long long)solo_drafted,
                         (unsigned long long)st.mtp_accepted, (unsigned long long)solo_accepted);
            return false;
        }
        if (st.mtp_drafted == 0 || st.mtp_accepted == 0 || st.mtp_accepted >= st.mtp_drafted || !saw_partial_accept) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(%s) did not exercise partial acceptance + rollback (drafted=%llu accepted=%llu partial=%d)\n",
                         mode, (unsigned long long)st.mtp_drafted, (unsigned long long)st.mtp_accepted, (int)saw_partial_accept);
            return false;
        }
        const int exp_pos0 = (int)p0.size() + (int)got_0.size() - 1;
        const int exp_pos1 = (int)p1.size() + (int)got_1.size() - 1;
        if (eng.slot_pos(0) != exp_pos0 || eng.slot_pos(1) != exp_pos1) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(%s) post-rollback slot_pos mismatch (slot0 %d vs %d, slot1 %d vs %d)\n",
                         mode, eng.slot_pos(0), exp_pos0, eng.slot_pos(1), exp_pos1);
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: 2-slot MTP batch greedy + rollback (%s, drafted=%llu accepted=%llu)\n",
                mode, (unsigned long long)solo_drafted, (unsigned long long)solo_accepted);
    return true;
}

// A filter that replaces tokens (the thinking limiter) must give the same greedy text with and without drafting, see
// each emitted token once, and leave a state that matches the emitted text, for 1 and 2 slots, greedy and sampled.
inline bool test_mtp_emit_filter(const std::string& model_dir, NcKvType kv_type) {
    const char* kv = nc_kv_type_name(kv_type);
    std::printf("[nc_batch_test] MTP with a token-replacing filter kv=%s...\n", kv);
    const std::vector<std::vector<int>> prompts = {{1, 5, 12, 23, 7, 19, 31, 4, 8, 15},
                                                   {2, 9, 14, 6, 27, 3, 18, 22, 11, 25, 30, 4}};
    constexpr int kTokens = 120;

    // Replaces emitted tokens 3..6 (a reminder written over several steps) and every 9th one later.
    struct Script {
        int seen = 0;
        std::vector<int> emitted;
        int next(int tid) {
            const int i = seen++;
            if (i >= 3 && i <= 6) tid = 40 + i;
            else if (i > 9 && i % 9 == 0) tid = 60 + i % 50;
            emitted.push_back(tid);
            return tid;
        }
    };

    auto load = [&](NcEngine& eng, bool mtp, int slots, int lookup = 0) -> bool {
        NcEngineOpts o;
        o.model_dir = model_dir;
        o.max_ctx = 256;
        o.max_chunk = 64;
        o.kv_type = kv_type;
        o.max_slots = slots;
        o.gpu_ids = {0};
        o.load_mtp = mtp;
        o.lookup_min_match = lookup;
        o.mtp_depth = 3;
        o.mtp_adaptive = false;
        o.quiet = true;
        std::string err;
        if (!eng.load(o, err)) { std::fprintf(stderr, "FAIL (emit filter): load: %s\n", err.c_str()); return false; }
        return true;
    };

    NcEngine plain;
    if (!load(plain, false, 1)) return false;
    std::string err;
    std::vector<int> ref[2];
    for (int p = 0; p < 2; ++p) {
        plain.reset_state();
        Script sc;
        int tok = 0;
        if (!plain.forward_tokens(prompts[(size_t)p].data(), (int)prompts[(size_t)p].size(), false, nullptr, &tok, err)) return false;
        tok = sc.next(tok);
        while ((int)sc.emitted.size() < kTokens) {
            int nxt = 0;
            if (!plain.forward_tokens(&tok, 1, false, nullptr, &nxt, err)) return false;
            tok = sc.next(nxt);
        }
        ref[p] = sc.emitted;
    }

    NcEngine fresh;
    if (!load(fresh, true, 1)) return false;

    // Reads prompt + emitted text from scratch and compares the next token with the one the drafting engine gives,
    // then drafts on from there on both: a damaged drafter cache changes how many drafts are accepted.
    auto state_ok = [&](NcEngine& eng, int slot, const std::vector<int>& prompt, const std::vector<int>& emitted) -> bool {
        std::vector<int> all = prompt;
        all.insert(all.end(), emitted.begin(), emitted.end());
        if (eng.slot_pos(slot) != (int)all.size() - 1) {
            std::fprintf(stderr, "FAIL (emit filter kv=%s): slot %d pos %d != %d\n", kv, slot, eng.slot_pos(slot), (int)all.size() - 1);
            return false;
        }
        plain.reset_state();
        std::vector<float> want, got;
        int w = 0, g = 0, last = all.back();
        for (size_t off = 0; off < all.size(); off += 64) {
            const int n = (int)std::min<size_t>(64, all.size() - off);
            if (!plain.forward_tokens(all.data() + off, n, true, &want, &w, err)) return false;
        }
        if (!eng.forward_tokens_slot(slot, &last, 1, true, &got, &g, err)) return false;
        float worst = 0.0f;
        for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(want[i] - got[i]));
        if (w != g || !(worst < 0.25f)) {
            std::fprintf(stderr, "FAIL (emit filter kv=%s): slot %d state differs from the emitted text (next %d vs %d, logit gap %.4f)\n",
                         kv, slot, g, w, worst);
            return false;
        }
        if (eng.slot_tokens(slot) != all) {
            std::fprintf(stderr, "FAIL (emit filter kv=%s): slot %d token list differs from the emitted text\n", kv, slot);
            return false;
        }
        if (!eng.placement().mtp_loaded) return true;
        fresh.reset_state();
        int f = 0, taken = 0;
        for (size_t off = 0; off < all.size(); off += 64) {
            if (!fresh.forward_tokens(all.data() + off, (int)std::min<size_t>(64, all.size() - off), false, nullptr, &f, err)) return false;
        }
        for (int k = 0; k < 12; ++k) {
            std::vector<int> want_toks;
            std::vector<NcMtpBatchSlot> b(1);
            b[0].slot = slot;
            b[0].last_token = g;
            b[0].depth = 3;
            if (!fresh.step_mtp_greedy(f, 3, want_toks, err) || !eng.step_mtp_batch(b, err)) return false;
            if (b[0].out_tokens != want_toks) {
                std::fprintf(stderr, "FAIL (emit filter kv=%s): slot %d drafts differ from a fresh engine at step %d (%zu vs %zu tokens)\n",
                             kv, slot, k, b[0].out_tokens.size(), want_toks.size());
                return false;
            }
            taken += (int)want_toks.size() - 1;
            f = g = want_toks.back();
        }
        if (taken == 0) { std::fprintf(stderr, "FAIL (emit filter): no draft accepted after the check\n"); return false; }
        return true;
    };

    // Seen with the MTP model: all drafts accepted / a token replaced after an accepted draft; [greedy, sampled].
    bool saw_full[2] = {}, saw_draft_replaced[2] = {};
    for (int mode = 0; mode < 4; ++mode) {
        const int slots = 1 + (mode & 1);
        const bool lookup = mode >= 2;  // n-gram drafts instead of the MTP model
        NcEngine eng;
        if (!load(eng, !lookup, slots, lookup ? 3 : 0)) return false;
        for (int sampled = 0; sampled < 2; ++sampled) {
            Script sc[2];
            NcEmitFilter filt[2];
            std::vector<int> out[2];
            std::mt19937_64 rng[2] = {std::mt19937_64(11), std::mt19937_64(22)};
            const NcSamplingParams sp{0.1f, 1.0f, 0.0f, 0};  // cold: most drafts are accepted
            bool saw_partial = false, saw_replaced = false;
            int step = 0;
            for (int s = 0; s < slots; ++s) {
                eng.reset_slot(s);
                filt[s].fn = [&sc, s](int t) { return sc[s].next(t); };
                int tok = 0;
                if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(), false, nullptr, &tok, err)) return false;
                out[s].push_back(sc[s].next(tok));
            }
            while ((int)out[0].size() < kTokens || (slots == 2 && (int)out[1].size() < kTokens)) {
                const int depth = 1 + step++ % 3;
                std::vector<NcMtpBatchSlot> batch((size_t)slots);
                for (int s = 0; s < slots; ++s) {
                    auto& b = batch[(size_t)s];
                    b.slot = s;
                    b.last_token = out[s].back();
                    b.depth = depth;
                    b.filter = &filt[s];
                    if (sampled) { b.sp = &sp; b.rng = &rng[s]; }
                }
                if (!eng.step_mtp_batch(batch, err)) {
                    std::fprintf(stderr, "FAIL (emit filter kv=%s): step: %s\n", kv, err.c_str());
                    return false;
                }
                for (int s = 0; s < slots; ++s) {
                    const auto& t = batch[(size_t)s].out_tokens;
                    out[s].insert(out[s].end(), t.begin(), t.end());
                    if (t.size() > 1) saw_partial = true;
                    if (filt[s].replaced) saw_replaced = true;
                    if (!lookup && (int)t.size() == depth + 1) saw_full[sampled] = true;
                    if (!lookup && filt[s].replaced && t.size() > 1) saw_draft_replaced[sampled] = true;
                }
            }
            if (!saw_partial || !saw_replaced) {
                std::fprintf(stderr, "FAIL (emit filter kv=%s): no accepted draft (%d) or no replaced token (%d)\n", kv, saw_partial, saw_replaced);
                return false;
            }
            for (int s = 0; s < slots; ++s) {
                if (out[s] != sc[s].emitted) {
                    std::fprintf(stderr, "FAIL (emit filter kv=%s slots=%d sampled=%d): slot %d emitted tokens differ from what the filter returned\n", kv, slots, sampled, s);
                    return false;
                }
                if (!sampled && !std::equal(ref[s].begin(), ref[s].end(), out[s].begin())) {
                    std::fprintf(stderr, "FAIL (emit filter kv=%s slots=%d): slot %d greedy text differs from the run without drafting\n", kv, slots, s);
                    return false;
                }
                if (!state_ok(eng, s, prompts[(size_t)s], out[s])) return false;
            }
        }
    }
    if (!saw_full[0] || !saw_full[1] || !saw_draft_replaced[0] || !saw_draft_replaced[1]) {
        std::fprintf(stderr, "FAIL (emit filter kv=%s): full acceptance %d %d, replaced after an accepted draft %d %d\n",
                     kv, saw_full[0], saw_full[1], saw_draft_replaced[0], saw_draft_replaced[1]);
        return false;
    }
    // Tokens after the end-of-text token or the caller's limit don't reach the filter.
    {
        int calls = 0;
        std::vector<int> toks;
        NcEmitFilter f{[&](int t) { ++calls; return t; }, 7};
        const int32_t best[4] = {5, 7, 9, 11};
        nc_greedy_verify_drafts({5, 7, 9}, best, toks, &f);
        const int after_stop = calls;
        calls = 0;
        toks.clear();
        f.left = 1;
        nc_greedy_verify_drafts({5, 7, 9}, best, toks, &f);
        if (after_stop != 2 || calls != 1) {
            std::fprintf(stderr, "FAIL (emit filter): %d calls up to end of text, %d with one token left\n", after_stop, calls);
            return false;
        }
    }
    std::printf("[nc_batch_test]   PASS: MTP with a token-replacing filter kv=%s\n", kv);
    return true;
}

inline bool test_mtp_batch_2slot_sample(const std::string& model_dir) {
    std::printf("[nc_batch_test] 5. 2-slot MTP batch speculative sampling (temp=0.8, fixed seeds)...\n");

    const std::vector<int> p0 = {1, 5, 12, 23, 7, 19, 31, 4, 8, 15};
    const std::vector<int> p1 = {2, 9, 14, 6, 27, 3, 18, 22, 11, 25, 30, 13};
    const int mtp_depth = 3;
    const int steps = 6;
    const NcSamplingParams sp{0.8f, 1.0f, 0.0f, 0};
    const uint64_t seed0 = 12345ULL;
    const uint64_t seed1 = 67890ULL;

    std::vector<int> ref_0, ref_1;
    uint64_t solo_drafted = 0, solo_accepted = 0;
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = NcKvType::BF16;
        opts.max_slots = 1;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: solo MTP sample load: %s\n", err.c_str());
            return false;
        }

        auto run_solo = [&](const std::vector<int>& prompt, uint64_t seed, std::vector<int>& out) -> bool {
            eng.reset_state();
            std::mt19937_64 rng(seed);
            int tok = 0;
            if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL: solo MTP sample prefill: %s\n", err.c_str());
                return false;
            }
            out.clear();
            out.push_back(tok);
            for (int k = 0; k < steps; ++k) {
                std::vector<int> step_toks;
                if (!eng.step_mtp_sample(tok, mtp_depth, sp, rng, step_toks, err)) {
                    std::fprintf(stderr, "FAIL: solo step_mtp_sample step %d: %s\n", k, err.c_str());
                    return false;
                }
                if (step_toks.empty()) {
                    std::fprintf(stderr, "FAIL: solo step_mtp_sample returned 0 tokens\n");
                    return false;
                }
                for (int t : step_toks) out.push_back(t);
                tok = step_toks.back();
            }
            return true;
        };

        if (!run_solo(p0, seed0, ref_0) || !run_solo(p1, seed1, ref_1)) return false;
        solo_drafted = eng.stats().mtp_drafted;
        solo_accepted = eng.stats().mtp_accepted;
    }

    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = NcKvType::BF16;
        opts.max_slots = 2;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: 2-slot MTP sample load: %s\n", err.c_str());
            return false;
        }

        int t0 = 0, t1 = 0;
        if (!eng.forward_tokens_slot(0, p0.data(), (int)p0.size(), false, nullptr, &t0, err)) return false;
        if (!eng.forward_tokens_slot(1, p1.data(), (int)p1.size(), false, nullptr, &t1, err)) return false;
        std::vector<int> got_0 = {t0};
        std::vector<int> got_1 = {t1};
        std::mt19937_64 rng0(seed0);
        std::mt19937_64 rng1(seed1);

        for (int k = 0; k < steps; ++k) {
            std::vector<NcMtpBatchSlot> batch(2);
            batch[0].slot = 0;
            batch[0].last_token = t0;
            batch[0].depth = mtp_depth;
            batch[0].sp = &sp;
            batch[0].rng = &rng0;
            batch[1].slot = 1;
            batch[1].last_token = t1;
            batch[1].depth = mtp_depth;
            batch[1].sp = &sp;
            batch[1].rng = &rng1;

            if (!eng.step_mtp_batch(batch, err)) {
                std::fprintf(stderr, "FAIL: step_mtp_batch(sample) step %d: %s\n", k, err.c_str());
                return false;
            }
            if (batch[0].out_tokens.empty() || batch[1].out_tokens.empty()) {
                std::fprintf(stderr, "FAIL: step_mtp_batch(sample) step %d returned empty out_tokens\n", k);
                return false;
            }
            for (int t : batch[0].out_tokens) got_0.push_back(t);
            for (int t : batch[1].out_tokens) got_1.push_back(t);
            t0 = batch[0].out_tokens.back();
            t1 = batch[1].out_tokens.back();
        }

        if (got_0 != ref_0 || got_1 != ref_1) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(sample) tokens differ from solo step_mtp_sample\n");
            return false;
        }
        const auto& st = eng.stats();
        if (st.mtp_drafted != solo_drafted || st.mtp_accepted != solo_accepted) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(sample) draft/accept counts differ from solo (drafted %llu vs %llu, accepted %llu vs %llu)\n",
                         (unsigned long long)st.mtp_drafted, (unsigned long long)solo_drafted,
                         (unsigned long long)st.mtp_accepted, (unsigned long long)solo_accepted);
            return false;
        }
        if (st.mtp_drafted == 0 || st.mtp_accepted == 0 || st.mtp_accepted >= st.mtp_drafted) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(sample) did not exercise accepted + rejected drafts (drafted=%llu accepted=%llu)\n",
                         (unsigned long long)st.mtp_drafted, (unsigned long long)st.mtp_accepted);
            return false;
        }
        const int exp_pos0 = (int)p0.size() + (int)got_0.size() - 1;
        const int exp_pos1 = (int)p1.size() + (int)got_1.size() - 1;
        if (eng.slot_pos(0) != exp_pos0 || eng.slot_pos(1) != exp_pos1) {
            std::fprintf(stderr, "FAIL: 2-slot MTP(sample) slot_pos mismatch (slot0 %d vs %d, slot1 %d vs %d)\n",
                         eng.slot_pos(0), exp_pos0, eng.slot_pos(1), exp_pos1);
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: 2-slot MTP batch speculative sampling (drafted=%llu accepted=%llu)\n",
                (unsigned long long)solo_drafted, (unsigned long long)solo_accepted);
    return true;
}


inline bool logits_bit_identical(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && !a.empty() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

inline bool check_kv_resident_counters(const NcKvResidentStats& ks, const char* tag,
                                       bool require_hits, bool require_mtp_layer = false) {
    if (!ks.active) {
        std::fprintf(stderr, "FAIL (%s): kv_resident_stats not active for slot %d\n", tag, ks.slot);
        return false;
    }
    if (ks.hits + ks.misses != ks.rows_selected) {
        std::fprintf(stderr, "FAIL (%s): hits(%llu) + misses(%llu) != rows_selected(%llu)\n",
                     tag, (unsigned long long)ks.hits, (unsigned long long)ks.misses,
                     (unsigned long long)ks.rows_selected);
        return false;
    }
    if (ks.misses == 0 || ks.bytes_copied == 0) {
        std::fprintf(stderr, "FAIL (%s): expected misses > 0 and bytes_copied > 0 (got misses=%llu, bytes=%llu)\n",
                     tag, (unsigned long long)ks.misses, (unsigned long long)ks.bytes_copied);
        return false;
    }
    if (require_hits && ks.hits == 0) {
        std::fprintf(stderr, "FAIL (%s): expected hits > 0 (got 0, misses=%llu, selected=%llu)\n",
                     tag, (unsigned long long)ks.misses, (unsigned long long)ks.rows_selected);
        return false;
    }
    if (ks.overflow_count != 0) {
        std::fprintf(stderr, "FAIL (%s): unexpected overflow_count=%u\n", tag, ks.overflow_count);
        return false;
    }
    uint64_t sum_sel = 0, sum_hits = 0, sum_miss = 0, sum_bytes = 0;
    bool saw_mtp = false;
    for (const auto& l : ks.layers) {
        if (l.hits + l.misses != l.rows_selected) {
            std::fprintf(stderr, "FAIL (%s): layer %d hits+misses != rows_selected\n", tag, l.dsa_idx);
            return false;
        }
        if (l.is_mtp) saw_mtp = true;
        sum_sel   += l.rows_selected;
        sum_hits  += l.hits;
        sum_miss  += l.misses;
        sum_bytes += l.bytes_copied;
    }
    if (sum_sel != ks.rows_selected || sum_hits != ks.hits || sum_miss != ks.misses || sum_bytes != ks.bytes_copied) {
        std::fprintf(stderr, "FAIL (%s): per-layer counter sums do not match totals\n", tag);
        return false;
    }
    if (require_mtp_layer && !saw_mtp) {
        std::fprintf(stderr, "FAIL (%s): expected MTP DSA layer in kv_resident_stats\n", tag);
        return false;
    }
    return true;
}

// Verify --kv-resident validation: reject N < dsa_topk, reject --elastic + --kv-resident,
// and disable streaming when max_ctx <= N.
inline bool test_kv_resident_validation(const std::string& model_dir) {
    std::printf("[nc_batch_test] 6. --kv-resident validation & no-stream when ctx <= N...\n");
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.kv_resident = 4;  // below mini-model dsa_topk=8
        opts.gpu_ids = {0};
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: --kv-resident 4 (< dsa_topk=8) should have been rejected\n");
            return false;
        }
    }
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 32;
        opts.elastic = true;
        opts.kv_resident = 16;
        opts.gpu_ids = {0};
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: --elastic + --kv-resident should have been rejected\n");
            return false;
        }
    }
    {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 64;
        opts.max_chunk = 32;
        opts.kv_resident = 64;  // fits in N: must not stream
        opts.gpu_ids = {0};
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: --kv-resident == max_ctx load failed: %s\n", err.c_str());
            return false;
        }
        if (eng.placement().kv_resident_rows != 0 || eng.kv_resident_stats(0).active) {
            std::fprintf(stderr, "FAIL: expected streaming disabled when max_ctx <= kv_resident\n");
            return false;
        }
    }
    std::printf("[nc_batch_test]   PASS: --kv-resident validation\n");
    return true;
}

// Bit-identical logits with and without --kv-resident across all 6 --kv types,
// for 1 slot and 2 slots, with prefill longer than pool (> 128 so KVarN seals groups) then decode.
inline bool test_kv_resident_bit_exact(const std::string& model_dir, NcKvType kv_type, int n_slots) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 7. --kv-resident bit-exact parity (%d slot%s, kv=%s)...\n",
                n_slots, n_slots > 1 ? "s" : "", kv_name);

    const int max_ctx = 192;
    const int kv_res  = 12;   // far smaller than prefill (144) and max_ctx (192), >= dsa_topk (8)
    const int decode_steps = 12;

    std::vector<std::vector<int>> prompts((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        const int plen = 140 + s * 7;  // > 128 (seals KVarN group 0) and >> kv_res (12)
        prompts[(size_t)s].resize((size_t)plen);
        for (int i = 0; i < plen; ++i) {
            prompts[(size_t)s][(size_t)i] = 1 + ((i * 13 + s * 29 + 5) % 120);
        }
    }

    auto run_once = [&](int kv_resident_val,
                        std::vector<std::vector<std::vector<float>>>& out_logits,
                        std::vector<NcKvResidentStats>& out_stats) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = max_ctx;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = n_slots;
        opts.kv_resident = kv_resident_val;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: load (kv_resident=%d, kv=%s): %s\n", kv_resident_val, kv_name, err.c_str());
            return false;
        }
        if (kv_resident_val > 0 && eng.placement().kv_resident_rows != kv_resident_val) {
            std::fprintf(stderr, "FAIL: expected kv_resident_rows=%d, got %d\n",
                         kv_resident_val, eng.placement().kv_resident_rows);
            return false;
        }

        out_logits.assign((size_t)n_slots, {});
        std::vector<int> cur_tok((size_t)n_slots, 0);
        for (int s = 0; s < n_slots; ++s) {
            std::vector<float> lg;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         true, &lg, &cur_tok[(size_t)s], err)) {
                std::fprintf(stderr, "FAIL: prefill slot %d (kv_resident=%d): %s\n", s, kv_resident_val, err.c_str());
                return false;
            }
            out_logits[(size_t)s].push_back(std::move(lg));
        }

        for (int step = 0; step < decode_steps; ++step) {
            if (n_slots == 1) {
                std::vector<float> lg;
                if (!eng.forward_tokens_slot(0, &cur_tok[0], 1, true, &lg, &cur_tok[0], err)) {
                    std::fprintf(stderr, "FAIL: decode step %d (kv_resident=%d): %s\n", step, kv_resident_val, err.c_str());
                    return false;
                }
                out_logits[0].push_back(std::move(lg));
            } else {
                std::vector<NcBatchItem> items((size_t)n_slots);
                std::vector<std::vector<float>> step_lg((size_t)n_slots);
                for (int s = 0; s < n_slots; ++s) {
                    items[(size_t)s].slot = s;
                    items[(size_t)s].token_ids = &cur_tok[(size_t)s];
                    items[(size_t)s].count = 1;
                    items[(size_t)s].need_full_logits = true;
                    items[(size_t)s].out_last_logits = &step_lg[(size_t)s];
                    items[(size_t)s].out_greedy_id = &cur_tok[(size_t)s];
                }
                if (!eng.forward_batch(items, err)) {
                    std::fprintf(stderr, "FAIL: forward_batch step %d (kv_resident=%d): %s\n", step, kv_resident_val, err.c_str());
                    return false;
                }
                for (int s = 0; s < n_slots; ++s) {
                    out_logits[(size_t)s].push_back(std::move(step_lg[(size_t)s]));
                }
            }
        }

        out_stats.clear();
        for (int s = 0; s < n_slots; ++s) {
            out_stats.push_back(eng.kv_resident_stats(s));
        }
        return true;
    };

    std::vector<std::vector<std::vector<float>>> ref_lg, res_lg;
    std::vector<NcKvResidentStats> ref_st, res_st;
    if (!run_once(0, ref_lg, ref_st)) return false;
    if (!run_once(kv_res, res_lg, res_st)) return false;

    for (int s = 0; s < n_slots; ++s) {
        if (ref_lg[(size_t)s].size() != res_lg[(size_t)s].size()) return false;
        for (size_t k = 0; k < ref_lg[(size_t)s].size(); ++k) {
            if (!logits_bit_identical(ref_lg[(size_t)s][k], res_lg[(size_t)s][k])) {
                std::fprintf(stderr, "FAIL: kv=%s slots=%d slot=%d step=%zu logits not bit-identical (max_diff=%.6g)\n",
                             kv_name, n_slots, s, k, max_abs_diff(ref_lg[(size_t)s][k], res_lg[(size_t)s][k]));
                return false;
            }
        }
        if (!check_kv_resident_counters(res_st[(size_t)s], kv_name, /*require_hits=*/true)) {
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: --kv-resident bit-exact (%d slot%s, kv=%s, slot0 hits=%llu/%llu misses=%llu)\n",
                n_slots, n_slots > 1 ? "s" : "", kv_name,
                (unsigned long long)res_st[0].hits, (unsigned long long)res_st[0].rows_selected,
                (unsigned long long)res_st[0].misses);
    return true;
}

// MTP greedy with rejected draft and rollback under --kv-resident, identical to without.
inline bool test_kv_resident_mtp_rollback(const std::string& mtp_model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 8. --kv-resident MTP greedy rollback parity (kv=%s)...\n", kv_name);

    std::vector<int> prompt(140);
    for (int i = 0; i < 140; ++i) prompt[(size_t)i] = 1 + ((i * 7 + 3) % 120);

    auto run_mtp = [&](int kv_res_val, std::vector<int>& gen, int& final_pos,
                       uint64_t& drafted, uint64_t& accepted, NcKvResidentStats& out_ks) -> bool {
        NcEngineOpts opts;
        opts.model_dir = mtp_model_dir;
        opts.max_ctx = 224;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.load_mtp = true;
        opts.mtp_depth = 3;
        opts.mtp_adaptive = false;
        opts.kv_resident = kv_res_val;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: MTP load (kv_resident=%d): %s\n", kv_res_val, err.c_str());
            return false;
        }
        int next_tok = 0;
        if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &next_tok, err)) {
            std::fprintf(stderr, "FAIL: MTP prefill (kv_resident=%d): %s\n", kv_res_val, err.c_str());
            return false;
        }
        gen.clear();
        gen.push_back(next_tok);
        for (int step = 0; step < 8; ++step) {
            std::vector<int> emitted;
            if (!eng.step_mtp_greedy(next_tok, 3, emitted, err)) {
                std::fprintf(stderr, "FAIL: step_mtp_greedy step %d (kv_resident=%d): %s\n", step, kv_res_val, err.c_str());
                return false;
            }
            for (int t : emitted) gen.push_back(t);
            next_tok = emitted.back();
        }
        final_pos = eng.cur_pos();
        drafted   = eng.stats().mtp_drafted;
        accepted  = eng.stats().mtp_accepted;
        out_ks    = eng.kv_resident_stats(0);
        return true;
    };

    std::vector<int> gen_ref, gen_res;
    int pos_ref = 0, pos_res = 0;
    uint64_t dr_ref = 0, ac_ref = 0, dr_res = 0, ac_res = 0;
    NcKvResidentStats ks_ref, ks_res;
    if (!run_mtp(0, gen_ref, pos_ref, dr_ref, ac_ref, ks_ref)) return false;
    if (!run_mtp(12, gen_res, pos_res, dr_res, ac_res, ks_res)) return false;

    if (gen_ref != gen_res || pos_ref != pos_res || dr_ref != dr_res || ac_ref != ac_res) {
        std::fprintf(stderr, "FAIL: MTP --kv-resident mismatch (pos %d vs %d, drafted %llu vs %llu, accepted %llu vs %llu)\n",
                     pos_ref, pos_res, (unsigned long long)dr_ref, (unsigned long long)dr_res,
                     (unsigned long long)ac_ref, (unsigned long long)ac_res);
        return false;
    }
    if (dr_res <= ac_res) {
        std::fprintf(stderr, "FAIL: MTP test did not exercise draft rejection/rollback (drafted=%llu, accepted=%llu)\n",
                     (unsigned long long)dr_res, (unsigned long long)ac_res);
        return false;
    }
    if (!check_kv_resident_counters(ks_res, "mtp_rollback", /*require_hits=*/true, /*require_mtp_layer=*/true)) {
        return false;
    }
    std::printf("[nc_batch_test]   PASS: --kv-resident MTP rollback (kv=%s, drafted=%llu accepted=%llu, hits=%llu/%llu)\n",
                kv_name, (unsigned long long)dr_res, (unsigned long long)ac_res,
                (unsigned long long)ks_res.hits, (unsigned long long)ks_res.rows_selected);
    return true;
}

// Rewind and continue under --kv-resident, bit-identical to without.
inline bool test_kv_resident_rewind_continue(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 9. --kv-resident rewind & continue parity (kv=%s)...\n", kv_name);

    std::vector<int> prefix(40), branch_a(104), branch_b(104);
    for (int i = 0; i < 40; ++i)  prefix[(size_t)i]   = 1 + ((i * 5 + 2) % 120);
    for (int i = 0; i < 104; ++i) branch_a[(size_t)i] = 1 + ((i * 11 + 7) % 120);
    for (int i = 0; i < 104; ++i) branch_b[(size_t)i] = 1 + ((i * 17 + 19) % 120);

    auto run_rw = [&](int kv_res_val, std::vector<std::vector<float>>& out_lg, NcKvResidentStats& out_ks) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 192;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.kv_resident = kv_res_val;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) return false;

        int tok = 0;
        if (!eng.forward_tokens(prefix.data(), (int)prefix.size(), false, nullptr, &tok, err)) return false;
        if (!eng.save_prefix_checkpoint()) return false;

        if (!eng.forward_tokens(branch_a.data(), (int)branch_a.size(), false, nullptr, &tok, err)) return false;
        for (int k = 0; k < 4; ++k) {
            if (!eng.forward_tokens(&tok, 1, false, nullptr, &tok, err)) return false;
        }

        if (!eng.rewind_slot(0, (int)prefix.size(), err)) {
            std::fprintf(stderr, "FAIL: rewind_slot (kv_resident=%d): %s\n", kv_res_val, err.c_str());
            return false;
        }

        out_lg.clear();
        std::vector<float> lg;
        if (!eng.forward_tokens(branch_b.data(), (int)branch_b.size(), true, &lg, &tok, err)) return false;
        out_lg.push_back(std::move(lg));
        for (int k = 0; k < 6; ++k) {
            if (!eng.forward_tokens(&tok, 1, true, &lg, &tok, err)) return false;
            out_lg.push_back(std::move(lg));
        }
        out_ks = eng.kv_resident_stats(0);
        return true;
    };

    std::vector<std::vector<float>> lg_ref, lg_res;
    NcKvResidentStats ks_ref, ks_res;
    if (!run_rw(0, lg_ref, ks_ref)) return false;
    if (!run_rw(12, lg_res, ks_res)) return false;

    if (lg_ref.size() != lg_res.size()) return false;
    for (size_t k = 0; k < lg_ref.size(); ++k) {
        if (!logits_bit_identical(lg_ref[k], lg_res[k])) {
            std::fprintf(stderr, "FAIL: rewind kv=%s step=%zu logits not bit-identical (max_diff=%.6g)\n",
                         kv_name, k, max_abs_diff(lg_ref[k], lg_res[k]));
            return false;
        }
    }
    if (!check_kv_resident_counters(ks_res, "rewind_continue", /*require_hits=*/true)) return false;
    std::printf("[nc_batch_test]   PASS: --kv-resident rewind & continue (kv=%s, hits=%llu/%llu)\n",
                kv_name, (unsigned long long)ks_res.hits, (unsigned long long)ks_res.rows_selected);
    return true;
}

// Poison VRAM resident pool with 0x7F after prefill and before decode:
// if resolve or host->VRAM copy is a no-op, decode reads poisoned VRAM and fails immediately.
inline bool test_kv_resident_poison_vram(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 10. --kv-resident VRAM poison test (kv=%s)...\n", kv_name);

    std::vector<int> prompt(144);
    for (int i = 0; i < 144; ++i) prompt[(size_t)i] = 1 + ((i * 19 + 11) % 120);

    auto run_case = [&](int kv_res_val, bool poison, std::vector<std::vector<float>>& out_lg,
                        NcKvResidentStats& out_ks) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 192;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.kv_resident = kv_res_val;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) return false;

        int tok = 0;
        if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) return false;
        if (poison) {
            if (!eng.debug_poison_kv_vram_pool(0, 0x7Fu, err)) {
                std::fprintf(stderr, "FAIL: debug_poison_kv_vram_pool: %s\n", err.c_str());
                return false;
            }
        }
        out_lg.clear();
        for (int k = 0; k < 6; ++k) {
            std::vector<float> lg;
            if (!eng.forward_tokens(&tok, 1, true, &lg, &tok, err)) return false;
            out_lg.push_back(std::move(lg));
        }
        out_ks = eng.kv_resident_stats(0);
        return true;
    };

    std::vector<std::vector<float>> lg_ref, lg_poison;
    NcKvResidentStats ks_ref, ks_poison;
    if (!run_case(0, false, lg_ref, ks_ref)) return false;
    if (!run_case(12, true, lg_poison, ks_poison)) return false;

    for (size_t k = 0; k < lg_ref.size(); ++k) {
        if (!logits_bit_identical(lg_ref[k], lg_poison[k])) {
            std::fprintf(stderr, "FAIL: poison test kv=%s step=%zu logits diverged (max_diff=%.6g)\n",
                         kv_name, k, max_abs_diff(lg_ref[k], lg_poison[k]));
            return false;
        }
    }
    if (!check_kv_resident_counters(ks_poison, "poison_vram", /*require_hits=*/true)) return false;
    std::printf("[nc_batch_test]   PASS: --kv-resident VRAM poison test (kv=%s, misses=%llu copied=%llu B)\n",
                kv_name, (unsigned long long)ks_poison.misses, (unsigned long long)ks_poison.bytes_copied);
    return true;
}

// Rewind and overwrite already-resident rows with a near-full pool (max_ctx=512, kv_resident=504):
// populates page_table via T<=8 steps so rows in [128, 256) (KVarN sealed group 1) are resident,
// rewinds to 128, overwrites [128, 400) with different tokens (re-sealing group 1 and pushing it
// out of KVarN's exact FP16 tail ring), then decodes and verifies bit-identical logits vs --kv-resident 0.
// Fails if append/seal does not write through to resident VRAM slots (codes + tok_meta).
inline bool test_kv_resident_overwrite_resident(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 11. --kv-resident overwrite-resident parity (kv=%s)...\n", kv_name);

    const int max_ctx = 512;
    const int kv_res  = 504;   // near-full pool (< max_ctx so streaming is active, zero evictions)
    const int rewind_pos = 128;
    const int branch_len = 272; // 128..399 -> seals group 1 [128,256) and pushes it out of KVarN tail ring
    const int decode_steps = 16;

    std::vector<int> prefix((size_t)rewind_pos);
    std::vector<int> branch_a((size_t)branch_len);
    std::vector<int> branch_b((size_t)branch_len);
    for (int i = 0; i < rewind_pos; ++i) prefix[(size_t)i]   = 1 + ((i * 5 + 2) % 120);
    for (int i = 0; i < branch_len; ++i) branch_a[(size_t)i] = 1 + ((i * 11 + 7) % 120);
    for (int i = 0; i < branch_len; ++i) branch_b[(size_t)i] = 1 + ((i * 23 + 53) % 120);

    auto run_case = [&](int kv_res_val,
                        std::vector<std::vector<float>>& out_lg,
                        int& out_res_grp1,
                        uint64_t& out_post_hits,
                        NcKvResidentStats& out_ks) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = max_ctx;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.kv_resident = kv_res_val;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: overwrite_resident load (kv_resident=%d, kv=%s): %s\n",
                         kv_res_val, kv_name, err.c_str());
            return false;
        }

        int tok = 0;
        if (!eng.forward_tokens(prefix.data(), (int)prefix.size(), false, nullptr, &tok, err)) return false;
        if (!eng.save_prefix_checkpoint()) return false;

        // Feed branch_a in T=8 chunks + decode steps so nc_kv_stream_resolve makes rows in [128, 416) resident.
        for (int off = 0; off < branch_len; off += 8) {
            const int cnt = std::min(8, branch_len - off);
            if (!eng.forward_tokens(branch_a.data() + off, cnt, false, nullptr, &tok, err)) return false;
        }
        for (int k = 0; k < decode_steps; ++k) {
            if (!eng.forward_tokens(&tok, 1, false, nullptr, &tok, err)) return false;
        }

        if (!eng.rewind_slot(0, rewind_pos, err)) {
            std::fprintf(stderr, "FAIL: overwrite_resident rewind_slot (kv_resident=%d): %s\n",
                         kv_res_val, err.c_str());
            return false;
        }

        out_res_grp1 = 0;
        if (kv_res_val > 0) {
            if (!eng.debug_count_resident_rows(0, 128, 256, &out_res_grp1, err)) {
                std::fprintf(stderr, "FAIL: debug_count_resident_rows: %s\n", err.c_str());
                return false;
            }
        }

        // Overwrite [128, 400) via prefill (T>8 host-direct, no resolve) so only append/seal updates VRAM slots.
        out_lg.clear();
        std::vector<float> lg;
        if (!eng.forward_tokens(branch_b.data(), (int)branch_b.size(), true, &lg, &tok, err)) return false;
        out_lg.push_back(std::move(lg));

        const uint64_t hits_before = eng.kv_resident_stats(0).hits;
        for (int k = 0; k < decode_steps; ++k) {
            if (!eng.forward_tokens(&tok, 1, true, &lg, &tok, err)) return false;
            out_lg.push_back(std::move(lg));
        }
        out_ks = eng.kv_resident_stats(0);
        out_post_hits = (out_ks.hits >= hits_before) ? (out_ks.hits - hits_before) : 0ull;
        return true;
    };

    std::vector<std::vector<float>> lg_ref, lg_res;
    int res_grp1_ref = 0, res_grp1_res = 0;
    uint64_t post_hits_ref = 0, post_hits_res = 0;
    NcKvResidentStats ks_ref, ks_res;
    if (!run_case(0, lg_ref, res_grp1_ref, post_hits_ref, ks_ref)) return false;
    if (!run_case(kv_res, lg_res, res_grp1_res, post_hits_res, ks_res)) return false;

    if (res_grp1_res <= 0) {
        std::fprintf(stderr, "FAIL: overwrite_resident kv=%s had 0 resident rows in [128,256) before rewrite\n",
                     kv_name);
        return false;
    }
    if (post_hits_res == 0) {
        std::fprintf(stderr, "FAIL: overwrite_resident kv=%s had 0 post-rewind decode hits\n", kv_name);
        return false;
    }
    if (lg_ref.size() != lg_res.size()) return false;
    for (size_t k = 0; k < lg_ref.size(); ++k) {
        if (!logits_bit_identical(lg_ref[k], lg_res[k])) {
            std::fprintf(stderr, "FAIL: overwrite_resident kv=%s step=%zu logits diverged (max_diff=%.6g)\n",
                         kv_name, k, max_abs_diff(lg_ref[k], lg_res[k]));
            return false;
        }
    }
    if (!check_kv_resident_counters(ks_res, "overwrite_resident", /*require_hits=*/true)) return false;
    std::printf("[nc_batch_test]   PASS: --kv-resident overwrite-resident (kv=%s, grp1_resident=%d/128, post_hits=%llu)\n",
                kv_name, res_grp1_res, (unsigned long long)post_hits_res);
    return true;
}

// Independent platform/GPU check for whether lazy host pinning MUST be active on `gpu_ids`.
// Returns true on Linux when every test GPU reports cudaDevAttrCanUseHostPointerForRegisteredMem == 1;
// returns false and explains why on Windows or when any GPU lacks the attribute.
inline bool expect_kv_lazy_active(const std::vector<int>& gpu_ids, std::string& why) {
#ifdef _WIN32
    (void)gpu_ids;
    why = "Windows WDDM (no host-pointer aliasing for registered memory)";
    return false;
#else
    if (gpu_ids.empty()) {
        why = "no test GPUs";
        return false;
    }
    for (int dev : gpu_ids) {
        int val = 0;
        cudaError_t ce = cudaDeviceGetAttribute(&val, cudaDevAttrCanUseHostPointerForRegisteredMem, dev);
        if (ce != cudaSuccess) {
            why = "GPU " + std::to_string(dev) + " cudaDeviceGetAttribute failed: " + cudaGetErrorString(ce);
            return false;
        }
        if (val == 0) {
            why = "GPU " + std::to_string(dev) + " has cudaDevAttrCanUseHostPointerForRegisteredMem=0";
            return false;
        }
    }
    return true;
#endif
}

// Lazy host pinning bit-exact parity: lazy on vs lazy off across all 6 --kv types, 1 and 2 slots,
// with prefill crossing multiple chunk borders and decode steps crossing a chunk border.
inline bool test_kv_resident_lazy_bit_exact(const std::string& model_dir, NcKvType kv_type, int n_slots) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 12. --kv-resident-lazy bit-exact parity (%d slot%s, kv=%s)...\n",
                n_slots, n_slots > 1 ? "s" : "", kv_name);

    const int max_ctx    = 1024;
    const int kv_res     = 16;
    const int chunk_rows = 256;
    const int decode_steps = 12;

    std::vector<std::vector<int>> prompts((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        // Slot 0: 764 tokens (crosses 256 & 512 in prefill, crosses 768 during decode)
        // Slot 1: 508 tokens (crosses 256 in prefill, crosses 512 during batched decode)
        const int plen = (s == 0) ? 764 : 508;
        prompts[(size_t)s].resize((size_t)plen);
        for (int i = 0; i < plen; ++i) {
            prompts[(size_t)s][(size_t)i] = 1 + ((i * 19 + s * 37 + 5) % 120);
        }
    }

    std::string skip_why;
    const bool must_be_lazy = expect_kv_lazy_active({0}, skip_why);

    auto run_once = [&](bool lazy_on,
                        std::vector<std::vector<std::vector<float>>>& out_logits,
                        std::vector<NcKvResidentStats>& out_stats) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = max_ctx;
        opts.max_chunk = 128;
        opts.kv_type = kv_type;
        opts.max_slots = n_slots;
        opts.kv_resident = kv_res;
        opts.kv_resident_lazy = lazy_on;
        opts.kv_resident_chunk = chunk_rows;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: lazy_bit_exact load (lazy=%d, kv=%s): %s\n",
                         (int)lazy_on, kv_name, err.c_str());
            return false;
        }
        const bool lazy_active = eng.placement().kv_resident_lazy;
        if (!lazy_on) {
            if (lazy_active) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact expected lazy=false when --kv-resident-lazy 0\n");
                return false;
            }
            if (eng.debug_kv_pinned_bytes(0) == 0) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact expected non-zero pinned bytes at load when lazy=0\n");
                return false;
            }
        } else {
            if (must_be_lazy && !lazy_active) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact expected lazy=true on Linux GPU with CanUseHostPointerForRegisteredMem=1 (kv=%s)\n",
                             kv_name);
                return false;
            }
            if (!must_be_lazy && lazy_active) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact expected eager fallback (%s)\n", skip_why.c_str());
                return false;
            }
            if (must_be_lazy) {
                for (int s = 0; s < n_slots; ++s) {
                    if (eng.debug_kv_pinned_bytes(s) != 0) {
                        std::fprintf(stderr, "FAIL: lazy_bit_exact expected 0 pinned bytes at load for slot %d, got %llu\n",
                                     s, (unsigned long long)eng.debug_kv_pinned_bytes(s));
                        return false;
                    }
                }
            }
        }

        out_logits.assign((size_t)n_slots, {});
        std::vector<int> next_tok((size_t)n_slots, 0);
        for (int s = 0; s < n_slots; ++s) {
            std::vector<float> lg;
            int gid = 0;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         true, &lg, &gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact prefill slot %d (lazy=%d): %s\n",
                             s, (int)lazy_on, err.c_str());
                return false;
            }
            out_logits[(size_t)s].push_back(std::move(lg));
            next_tok[(size_t)s] = gid;
        }

        for (int step = 0; step < decode_steps; ++step) {
            if (n_slots == 1) {
                std::vector<float> lg;
                int gid = 0;
                if (!eng.forward_tokens_slot(0, &next_tok[0], 1, true, &lg, &gid, err)) {
                    std::fprintf(stderr, "FAIL: lazy_bit_exact decode step %d (lazy=%d): %s\n",
                                 step, (int)lazy_on, err.c_str());
                    return false;
                }
                out_logits[0].push_back(std::move(lg));
                next_tok[0] = gid;
            } else {
                std::vector<std::vector<float>> step_lg((size_t)n_slots);
                std::vector<int> step_gid((size_t)n_slots, 0);
                std::vector<NcBatchItem> items((size_t)n_slots);
                for (int s = 0; s < n_slots; ++s) {
                    items[(size_t)s].slot = s;
                    items[(size_t)s].token_ids = &next_tok[(size_t)s];
                    items[(size_t)s].count = 1;
                    items[(size_t)s].need_full_logits = true;
                    items[(size_t)s].out_last_logits = &step_lg[(size_t)s];
                    items[(size_t)s].out_greedy_id = &step_gid[(size_t)s];
                }
                if (!eng.forward_batch(items, err)) {
                    std::fprintf(stderr, "FAIL: lazy_bit_exact forward_batch step %d (lazy=%d): %s\n",
                                 step, (int)lazy_on, err.c_str());
                    return false;
                }
                for (int s = 0; s < n_slots; ++s) {
                    out_logits[(size_t)s].push_back(std::move(step_lg[(size_t)s]));
                    next_tok[(size_t)s] = step_gid[(size_t)s];
                }
            }
        }

        out_stats.clear();
        for (int s = 0; s < n_slots; ++s) {
            out_stats.push_back(eng.kv_resident_stats(s));
        }
        return true;
    };

    std::vector<std::vector<std::vector<float>>> eager_lg, lazy_lg;
    std::vector<NcKvResidentStats> eager_st, lazy_st;
    if (!run_once(false, eager_lg, eager_st)) return false;
    if (!run_once(true,  lazy_lg,  lazy_st))  return false;

    for (int s = 0; s < n_slots; ++s) {
        for (size_t step = 0; step < eager_lg[(size_t)s].size(); ++step) {
            if (!logits_bit_identical(eager_lg[(size_t)s][step], lazy_lg[(size_t)s][step])) {
                std::fprintf(stderr, "FAIL: lazy_bit_exact (%d slots, kv=%s) slot=%d step=%zu diverged (max_diff=%.6g)\n",
                             n_slots, kv_name, s, step,
                             max_abs_diff(eager_lg[(size_t)s][step], lazy_lg[(size_t)s][step]));
                return false;
            }
        }
        if (!check_kv_resident_counters(lazy_st[(size_t)s], kv_name, /*require_hits=*/true)) {
            return false;
        }
        if (lazy_st[(size_t)s].pinned_bytes == 0) {
            std::fprintf(stderr, "FAIL: lazy_bit_exact slot=%d reported 0 pinned_bytes after decode\n", s);
            return false;
        }
        if (must_be_lazy && !lazy_st[(size_t)s].lazy) {
            std::fprintf(stderr, "FAIL: lazy_bit_exact slot=%d stats reported lazy=false\n", s);
            return false;
        }
    }
    if (must_be_lazy) {
        std::printf("[nc_batch_test]   PASS: --kv-resident-lazy bit-exact (%d slot%s, kv=%s, lazy=1)\n",
                    n_slots, n_slots > 1 ? "s" : "", kv_name);
    } else {
        std::printf("[nc_batch_test]   PASS: --kv-resident-lazy bit-exact (%d slot%s, kv=%s, lazy=0 fallback: %s)\n",
                    n_slots, n_slots > 1 ? "s" : "", kv_name, skip_why.c_str());
    }
    return true;
}

// Verify pinned bytes grow per slot with position and stay at zero for an unused slot.
inline bool test_kv_resident_lazy_growth_per_slot(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 13. --kv-resident-lazy per-slot growth (kv=%s)...\n", kv_name);

    NcEngineOpts opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 1024;
    opts.max_chunk = 128;
    opts.kv_type = kv_type;
    opts.max_slots = 2;
    opts.kv_resident = 16;
    opts.kv_resident_lazy = true;
    opts.kv_resident_chunk = 256;
    opts.gpu_ids = {0};
    opts.quiet = true;

    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL: lazy_growth load (kv=%s): %s\n", kv_name, err.c_str());
        return false;
    }
    std::string skip_why;
    const bool must_be_lazy = expect_kv_lazy_active(opts.gpu_ids, skip_why);
    if (!must_be_lazy) {
        if (eng.placement().kv_resident_lazy) {
            std::fprintf(stderr, "FAIL: lazy_growth expected eager fallback (%s)\n", skip_why.c_str());
            return false;
        }
        std::printf("[nc_batch_test]   SKIP: %s (kv=%s)\n", skip_why.c_str(), kv_name);
        return true;
    }
    if (!eng.placement().kv_resident_lazy) {
        std::fprintf(stderr, "FAIL: lazy_growth expected lazy=true on Linux GPU with CanUseHostPointerForRegisteredMem=1 (kv=%s)\n",
                     kv_name);
        return false;
    }

    const uint64_t p0_init = eng.debug_kv_pinned_bytes(0);
    const uint64_t p1_init = eng.debug_kv_pinned_bytes(1);
    const NcKvResidentStats st_init = eng.kv_resident_stats(0);
    if (p0_init != 0 || p1_init != 0 || st_init.total_pinned_bytes != 0 || st_init.reserved_bytes == 0) {
        std::fprintf(stderr, "FAIL: lazy_growth expected 0 pinned bytes at load (got s0=%llu s1=%llu total=%llu res=%llu)\n",
                     (unsigned long long)p0_init, (unsigned long long)p1_init,
                     (unsigned long long)st_init.total_pinned_bytes, (unsigned long long)st_init.reserved_bytes);
        return false;
    }

    auto make_toks = [](int n, int seed) {
        std::vector<int> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = 1 + ((i * 11 + seed) % 120);
        return v;
    };

    int gid = 0;
    auto t1 = make_toks(100, 3);
    if (!eng.forward_tokens_slot(0, t1.data(), (int)t1.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_growth slot0 step1: %s\n", err.c_str());
        return false;
    }
    const uint64_t p0_1 = eng.debug_kv_pinned_bytes(0);
    if (p0_1 == 0 || eng.debug_kv_pinned_bytes(1) != 0) {
        std::fprintf(stderr, "FAIL: lazy_growth step1 (s0=%llu, s1=%llu)\n",
                     (unsigned long long)p0_1, (unsigned long long)eng.debug_kv_pinned_bytes(1));
        return false;
    }

    auto t2 = make_toks(200, 17);  // pos 100 -> 300 (crosses 256 -> 2 chunks)
    if (!eng.forward_tokens_slot(0, t2.data(), (int)t2.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_growth slot0 step2: %s\n", err.c_str());
        return false;
    }
    const uint64_t p0_2 = eng.debug_kv_pinned_bytes(0);
    if (p0_2 <= p0_1 || eng.debug_kv_pinned_bytes(1) != 0) {
        std::fprintf(stderr, "FAIL: lazy_growth step2 expected s0(%llu) > %llu and s1(%llu) == 0\n",
                     (unsigned long long)p0_2, (unsigned long long)p0_1,
                     (unsigned long long)eng.debug_kv_pinned_bytes(1));
        return false;
    }

    auto t3 = make_toks(300, 29);  // pos 300 -> 600 (crosses 512 -> 3 chunks)
    if (!eng.forward_tokens_slot(0, t3.data(), (int)t3.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_growth slot0 step3: %s\n", err.c_str());
        return false;
    }
    const uint64_t p0_3 = eng.debug_kv_pinned_bytes(0);
    const NcKvResidentStats st_mid = eng.kv_resident_stats(0);
    if (p0_3 <= p0_2 || eng.debug_kv_pinned_bytes(1) != 0 || st_mid.total_pinned_bytes != p0_3) {
        std::fprintf(stderr, "FAIL: lazy_growth step3 (s0=%llu > %llu, s1=%llu, total=%llu)\n",
                     (unsigned long long)p0_3, (unsigned long long)p0_2,
                     (unsigned long long)eng.debug_kv_pinned_bytes(1),
                     (unsigned long long)st_mid.total_pinned_bytes);
        return false;
    }

    // Slot 1 runs a short prompt (100 tokens): must pin only 1 chunk (== p0_1), not slot 0's 3 chunks.
    auto s1_t = make_toks(100, 41);
    if (!eng.forward_tokens_slot(1, s1_t.data(), (int)s1_t.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_growth slot1: %s\n", err.c_str());
        return false;
    }
    const uint64_t p1_1 = eng.debug_kv_pinned_bytes(1);
    const NcKvResidentStats st_end = eng.kv_resident_stats(1);
    if (p1_1 != p0_1 || st_end.total_pinned_bytes != p0_3 + p1_1) {
        std::fprintf(stderr, "FAIL: lazy_growth slot1 expected p1=%llu == p0_1=%llu, total=%llu\n",
                     (unsigned long long)p1_1, (unsigned long long)p0_1,
                     (unsigned long long)st_end.total_pinned_bytes);
        return false;
    }

    std::printf("[nc_batch_test]   PASS: --kv-resident-lazy per-slot growth (kv=%s, s0=%llu B, s1=%llu B)\n",
                kv_name, (unsigned long long)p0_3, (unsigned long long)p1_1);
    return true;
}

// Verify rewind hysteresis, far-rewind reclamation, reset reclamation to 0, and bit-exact
// generation after both rewind and reset.
inline bool test_kv_resident_lazy_rewind_reset(const std::string& model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 14. --kv-resident-lazy rewind & reset reclamation (kv=%s)...\n", kv_name);

    const int max_ctx    = 1024;
    const int kv_res     = 16;
    const int chunk_rows = 256;

    auto make_toks = [](int n, int seed) {
        std::vector<int> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = 1 + ((i * 13 + seed) % 120);
        return v;
    };

    const auto p_64   = make_toks(64, 1);
    const auto p_mid  = make_toks(436, 7);   // 64 -> 500
    const auto p_tip  = make_toks(20, 19);   // 500 -> 520 (3 chunks)
    const auto p_far  = make_toks(300, 31);  // 500 -> 800 (4 chunks)
    const auto p_cont = make_toks(260, 53);  // after rewind to 64 -> 324 (re-crosses 256)
    const auto p_new  = make_toks(300, 71);  // after reset -> 300 (crosses 256)

    NcEngineOpts opts;
    opts.model_dir = model_dir;
    opts.max_ctx = max_ctx;
    opts.max_chunk = 128;
    opts.kv_type = kv_type;
    opts.max_slots = 1;
    opts.kv_resident = kv_res;
    opts.kv_resident_lazy = true;
    opts.kv_resident_chunk = chunk_rows;
    opts.gpu_ids = {0};
    opts.quiet = true;

    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset load (kv=%s): %s\n", kv_name, err.c_str());
        return false;
    }
    std::string skip_why;
    const bool must_be_lazy = expect_kv_lazy_active(opts.gpu_ids, skip_why);
    if (!must_be_lazy) {
        if (eng.placement().kv_resident_lazy) {
            std::fprintf(stderr, "FAIL: lazy_rewind_reset expected eager fallback (%s)\n", skip_why.c_str());
            return false;
        }
        std::printf("[nc_batch_test]   SKIP: %s (kv=%s)\n", skip_why.c_str(), kv_name);
        return true;
    }
    if (!eng.placement().kv_resident_lazy) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset expected lazy=true on Linux GPU with CanUseHostPointerForRegisteredMem=1 (kv=%s)\n",
                     kv_name);
        return false;
    }

    int gid = 0;
    if (!eng.forward_tokens_slot(0, p_64.data(), (int)p_64.size(), false, nullptr, &gid, err) ||
        !eng.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset cp@64: %s\n", err.c_str());
        return false;
    }
    if (!eng.forward_tokens_slot(0, p_mid.data(), (int)p_mid.size(), false, nullptr, &gid, err) ||
        !eng.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset cp@500: %s\n", err.c_str());
        return false;
    }
    if (!eng.forward_tokens_slot(0, p_tip.data(), (int)p_tip.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset tip@520: %s\n", err.c_str());
        return false;
    }
    const uint64_t p_at_520 = eng.debug_kv_pinned_bytes(0);

    // Small rewind across 1 chunk boundary (520 -> 500): hysteresis keeps 2+1=3 chunks (no thrash).
    if (!eng.rewind_slot(0, 500, err)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset small rewind@500: %s\n", err.c_str());
        return false;
    }
    if (eng.debug_kv_pinned_bytes(0) != p_at_520) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset hysteresis failed (expected %llu, got %llu)\n",
                     (unsigned long long)p_at_520, (unsigned long long)eng.debug_kv_pinned_bytes(0));
        return false;
    }

    // Grow to 800 (4 chunks), then rewind far back to 64 (reclaims chunks 2 & 3).
    if (!eng.forward_tokens_slot(0, p_far.data(), (int)p_far.size(), false, nullptr, &gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset grow@800: %s\n", err.c_str());
        return false;
    }
    const uint64_t p_at_800 = eng.debug_kv_pinned_bytes(0);
    if (p_at_800 <= p_at_520) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset expected p_800(%llu) > p_520(%llu)\n",
                     (unsigned long long)p_at_800, (unsigned long long)p_at_520);
        return false;
    }
    if (!eng.rewind_slot(0, 64, err)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset far rewind@64: %s\n", err.c_str());
        return false;
    }
    const uint64_t p_after_rew = eng.debug_kv_pinned_bytes(0);
    if (p_after_rew >= p_at_520) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset far rewind did not reclaim chunks (after=%llu, at_520=%llu, at_800=%llu)\n",
                     (unsigned long long)p_after_rew, (unsigned long long)p_at_520, (unsigned long long)p_at_800);
        return false;
    }

    // Continue from 64 and decode 6 steps, then compare against a fresh eager run.
    std::vector<std::vector<float>> lg_rew;
    {
        std::vector<float> lg;
        if (!eng.forward_tokens_slot(0, p_cont.data(), (int)p_cont.size(), true, &lg, &gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_rewind_reset post-rewind prefill: %s\n", err.c_str());
            return false;
        }
        lg_rew.push_back(std::move(lg));
        for (int step = 0; step < 6; ++step) {
            std::vector<float> dlg;
            if (!eng.forward_tokens_slot(0, &gid, 1, true, &dlg, &gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_rewind_reset post-rewind decode: %s\n", err.c_str());
                return false;
            }
            lg_rew.push_back(std::move(dlg));
        }
    }

    // Reset slot and verify pinned bytes drop to 0, then run a fresh prompt + 6 decode steps.
    eng.reset_slot(0);
    if (eng.debug_kv_pinned_bytes(0) != 0) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset expected 0 pinned bytes after reset_slot, got %llu\n",
                     (unsigned long long)eng.debug_kv_pinned_bytes(0));
        return false;
    }
    std::vector<std::vector<float>> lg_rst;
    {
        std::vector<float> lg;
        if (!eng.forward_tokens_slot(0, p_new.data(), (int)p_new.size(), true, &lg, &gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_rewind_reset post-reset prefill: %s\n", err.c_str());
            return false;
        }
        lg_rst.push_back(std::move(lg));
        for (int step = 0; step < 6; ++step) {
            std::vector<float> dlg;
            if (!eng.forward_tokens_slot(0, &gid, 1, true, &dlg, &gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_rewind_reset post-reset decode: %s\n", err.c_str());
                return false;
            }
            lg_rst.push_back(std::move(dlg));
        }
    }

    // Fresh eager reference runs for both post-rewind and post-reset sequences. The reference feeds the
    // prompt in the same pieces as the lazy run (p_64, then p_cont), so prefill chunk borders match.
    auto run_ref = [&](const std::vector<std::vector<int>>& pieces, std::vector<std::vector<float>>& out_lg) -> bool {
        NcEngineOpts ropts = opts;
        ropts.kv_resident_lazy = false;
        NcEngine ref;
        if (!ref.load(ropts, err)) return false;
        int rgid = 0;
        std::vector<float> lg;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const bool last = (i + 1 == pieces.size());
            if (!ref.forward_tokens_slot(0, pieces[i].data(), (int)pieces[i].size(), last, last ? &lg : nullptr, &rgid, err))
                return false;
        }
        out_lg.push_back(std::move(lg));
        for (int step = 0; step < 6; ++step) {
            std::vector<float> dlg;
            if (!ref.forward_tokens_slot(0, &rgid, 1, true, &dlg, &rgid, err)) return false;
            out_lg.push_back(std::move(dlg));
        }
        return true;
    };

    std::vector<std::vector<float>> ref_rew, ref_rst;
    if (!run_ref({p_64, p_cont}, ref_rew) || !run_ref({p_new}, ref_rst)) {
        std::fprintf(stderr, "FAIL: lazy_rewind_reset reference run: %s\n", err.c_str());
        return false;
    }
    for (size_t k = 0; k < ref_rew.size(); ++k) {
        if (!logits_bit_identical(ref_rew[k], lg_rew[k])) {
            std::fprintf(stderr, "FAIL: lazy_rewind_reset post-rewind step %zu diverged (max_diff=%.6g)\n",
                         k, max_abs_diff(ref_rew[k], lg_rew[k]));
            return false;
        }
    }
    for (size_t k = 0; k < ref_rst.size(); ++k) {
        if (!logits_bit_identical(ref_rst[k], lg_rst[k])) {
            std::fprintf(stderr, "FAIL: lazy_rewind_reset post-reset step %zu diverged (max_diff=%.6g)\n",
                         k, max_abs_diff(ref_rst[k], lg_rst[k]));
            return false;
        }
    }
    std::printf("[nc_batch_test]   PASS: --kv-resident-lazy rewind & reset (kv=%s, 800=%llu -> rew=%llu -> rst=0 B)\n",
                kv_name, (unsigned long long)p_at_800, (unsigned long long)p_after_rew);
    return true;
}

// Verify a simulated registration failure at layer 1 (> 0, exercising cross-layer rollback)
// fails only that request with a clear error, rolls back earlier items in batched calls
// (forward_batch and step_mtp_batch), leaves the slot usable for shorter prompts, and leaves
// the other slot untouched.
inline bool test_kv_resident_lazy_oom_recovery(const std::string& mtp_model_dir, NcKvType kv_type) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 15. --kv-resident-lazy OOM failure & recovery (kv=%s)...\n", kv_name);

    const int max_ctx    = 1024;
    const int kv_res     = 16;
    const int chunk_rows = 256;

    auto make_toks = [](int n, int seed) {
        std::vector<int> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = 1 + ((i * 17 + seed) % 120);
        return v;
    };

    // Lengths chosen so after initial prefill+decode both slots sit at pos=510 (2 chunks <= 512):
    // - s1: 508 + 2 = 510; s0: 504 + 6 = 510
    // - 10-token overflow pushes either slot to 520 (> 512, chunk 2) while keeping batch T_total=20 <= max_chunk
    // - step_mtp_batch (depth=3) pushes either slot to 510 + 4 = 514 (> 512, chunk 2)
    // - 2 post-OOM decode steps reach 512 (still within 2 chunks, hook still armed at 512).
    const auto s1_prompt = make_toks(508, 5);
    const auto s0_long   = make_toks(600, 11);
    const auto s0_short  = make_toks(504, 23);
    const auto s0_over   = make_toks(10, 37);
    const auto s1_over   = make_toks(10, 43);

    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = max_ctx;
    opts.max_chunk = 128;
    opts.kv_type = kv_type;
    opts.max_slots = 2;
    opts.load_mtp = true;
    opts.mtp_depth = 3;
    opts.mtp_adaptive = false;
    opts.kv_resident = kv_res;
    opts.kv_resident_lazy = true;
    opts.kv_resident_chunk = chunk_rows;
    opts.gpu_ids = {0};
    opts.quiet = true;

    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL: lazy_oom load (kv=%s): %s\n", kv_name, err.c_str());
        return false;
    }
    if (!eng.placement().mtp_loaded) {
        std::fprintf(stderr, "FAIL: lazy_oom expected MTP layer loaded for cross-layer rollback test\n");
        return false;
    }
    std::string skip_why;
    const bool must_be_lazy = expect_kv_lazy_active(opts.gpu_ids, skip_why);
    if (!must_be_lazy) {
        if (eng.placement().kv_resident_lazy) {
            std::fprintf(stderr, "FAIL: lazy_oom expected eager fallback (%s)\n", skip_why.c_str());
            return false;
        }
        std::printf("[nc_batch_test]   SKIP: %s (kv=%s)\n", skip_why.c_str(), kv_name);
        return true;
    }
    if (!eng.placement().kv_resident_lazy) {
        std::fprintf(stderr, "FAIL: lazy_oom expected lazy=true on Linux GPU with CanUseHostPointerForRegisteredMem=1 (kv=%s)\n",
                     kv_name);
        return false;
    }

    // Populate slot 1 first (508 + 2 = 510, 2 chunks) and record its state.
    int s1_gid = 0;
    std::vector<std::vector<float>> s1_lg;
    {
        std::vector<float> lg;
        if (!eng.forward_tokens_slot(1, s1_prompt.data(), (int)s1_prompt.size(), true, &lg, &s1_gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom slot1 prefill: %s\n", err.c_str());
            return false;
        }
        s1_lg.push_back(std::move(lg));
        for (int step = 0; step < 2; ++step) {
            std::vector<float> dlg;
            if (!eng.forward_tokens_slot(1, &s1_gid, 1, true, &dlg, &s1_gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_oom slot1 decode: %s\n", err.c_str());
                return false;
            }
            s1_lg.push_back(std::move(dlg));
        }
    }
    const uint64_t p1_before = eng.debug_kv_pinned_bytes(1);
    const int pos1_before = eng.slot_pos(1);

    // Arm simulated failure on slot 0 above row 512 (2 chunks) at layer 1 (MTP layer),
    // so layer 0 (trunk DSA) pins first and cross-layer rollback runs on failure.
    eng.debug_set_kv_register_fail_pos(0, 512, /*fail_layer=*/1);

    int s0_gid = 0;
    err.clear();
    if (eng.forward_tokens_slot(0, s0_long.data(), (int)s0_long.size(), false, nullptr, &s0_gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_oom expected 600-token prefill on slot 0 to fail\n");
        return false;
    }
    if (err.find("no pinned RAM left for slot 0") == std::string::npos) {
        std::fprintf(stderr, "FAIL: lazy_oom unexpected error message: %s\n", err.c_str());
        return false;
    }
    if (eng.slot_pos(0) != 0 || eng.debug_kv_pinned_bytes(0) != 0) {
        std::fprintf(stderr, "FAIL: lazy_oom slot 0 cross-layer rollback failed (pos=%d, pinned=%llu)\n",
                     eng.slot_pos(0), (unsigned long long)eng.debug_kv_pinned_bytes(0));
        return false;
    }
    if (eng.slot_pos(1) != pos1_before || eng.debug_kv_pinned_bytes(1) != p1_before) {
        std::fprintf(stderr, "FAIL: lazy_oom slot 1 modified by slot 0 failure\n");
        return false;
    }

    // With hook still armed at (512, layer=1), a 504-token prompt + 6 decode steps (pos=510) on slot 0 must succeed.
    std::vector<std::vector<float>> s0_lg;
    {
        std::vector<float> lg;
        if (!eng.forward_tokens_slot(0, s0_short.data(), (int)s0_short.size(), true, &lg, &s0_gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom shorter prompt on slot 0 failed: %s\n", err.c_str());
            return false;
        }
        s0_lg.push_back(std::move(lg));
        for (int step = 0; step < 6; ++step) {
            std::vector<float> dlg;
            if (!eng.forward_tokens_slot(0, &s0_gid, 1, true, &dlg, &s0_gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_oom slot 0 decode failed: %s\n", err.c_str());
                return false;
            }
            s0_lg.push_back(std::move(dlg));
        }
    }

    // Attempt a mid-conversation single-slot append that crosses 512 (510 + 10 = 520): must fail & keep pos 510.
    const int pos0_mid = eng.slot_pos(0);
    const uint64_t p0_mid = eng.debug_kv_pinned_bytes(0);
    err.clear();
    if (eng.forward_tokens_slot(0, s0_over.data(), (int)s0_over.size(), false, nullptr, &s0_gid, err)) {
        std::fprintf(stderr, "FAIL: lazy_oom expected mid-conversation overflow on slot 0 to fail\n");
        return false;
    }
    if (err.find("no pinned RAM left for slot 0") == std::string::npos ||
        eng.slot_pos(0) != pos0_mid || eng.debug_kv_pinned_bytes(0) != p0_mid) {
        std::fprintf(stderr, "FAIL: lazy_oom mid-conversation rollback failed (pos=%d vs %d, pinned=%llu vs %llu, err=%s)\n",
                     eng.slot_pos(0), pos0_mid, (unsigned long long)eng.debug_kv_pinned_bytes(0),
                     (unsigned long long)p0_mid, err.c_str());
        return false;
    }

    // Batched forward_batch where item 0 (slot 1) pins chunk 2 and item 1 (slot 0) fails at layer 1:
    // slot 1's newly pinned chunk must be given back.
    {
        int tmp_gid0 = 0, tmp_gid1 = 0;
        std::vector<NcBatchItem> items(2);
        items[0].slot = 1;
        items[0].token_ids = s1_over.data();
        items[0].count = (int)s1_over.size();
        items[0].out_greedy_id = &tmp_gid1;
        items[1].slot = 0;
        items[1].token_ids = s0_over.data();
        items[1].count = (int)s0_over.size();
        items[1].out_greedy_id = &tmp_gid0;
        err.clear();
        if (eng.forward_batch(items, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom expected forward_batch to fail on item 1 (slot 0)\n");
            return false;
        }
        if (err.find("no pinned RAM left for slot 0") == std::string::npos ||
            eng.slot_pos(1) != pos1_before || eng.debug_kv_pinned_bytes(1) != p1_before ||
            eng.slot_pos(0) != pos0_mid || eng.debug_kv_pinned_bytes(0) != p0_mid) {
            std::fprintf(stderr, "FAIL: lazy_oom forward_batch rollback failed (s1 pinned=%llu vs %llu, s0 pinned=%llu vs %llu)\n",
                         (unsigned long long)eng.debug_kv_pinned_bytes(1), (unsigned long long)p1_before,
                         (unsigned long long)eng.debug_kv_pinned_bytes(0), (unsigned long long)p0_mid);
            return false;
        }
    }

    // Batched step_mtp_batch where item 0 (slot 1, 510+4=514) pins chunk 2 and item 1 (slot 0) fails at layer 1:
    // slot 1's newly pinned chunk must be given back.
    {
        std::vector<NcMtpBatchSlot> mb(2);
        mb[0].slot = 1;
        mb[0].last_token = s1_gid;
        mb[0].depth = 3;
        mb[1].slot = 0;
        mb[1].last_token = s0_gid;
        mb[1].depth = 3;
        err.clear();
        if (eng.step_mtp_batch(mb, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom expected step_mtp_batch to fail on item 1 (slot 0)\n");
            return false;
        }
        if (err.find("no pinned RAM left for slot 0") == std::string::npos ||
            eng.slot_pos(1) != pos1_before || eng.debug_kv_pinned_bytes(1) != p1_before ||
            eng.slot_pos(0) != pos0_mid || eng.debug_kv_pinned_bytes(0) != p0_mid) {
            std::fprintf(stderr, "FAIL: lazy_oom step_mtp_batch rollback failed (s1 pinned=%llu vs %llu, s0 pinned=%llu vs %llu)\n",
                         (unsigned long long)eng.debug_kv_pinned_bytes(1), (unsigned long long)p1_before,
                         (unsigned long long)eng.debug_kv_pinned_bytes(0), (unsigned long long)p0_mid);
            return false;
        }
    }

    // Continue decoding on both slot 0 (2 more steps -> 512) and slot 1 (2 more steps -> 512).
    for (int step = 0; step < 2; ++step) {
        std::vector<float> dlg;
        if (!eng.forward_tokens_slot(0, &s0_gid, 1, true, &dlg, &s0_gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom slot 0 post-oom decode failed: %s\n", err.c_str());
            return false;
        }
        s0_lg.push_back(std::move(dlg));
    }
    for (int step = 0; step < 2; ++step) {
        std::vector<float> dlg;
        if (!eng.forward_tokens_slot(1, &s1_gid, 1, true, &dlg, &s1_gid, err)) {
            std::fprintf(stderr, "FAIL: lazy_oom slot 1 post-oom decode failed: %s\n", err.c_str());
            return false;
        }
        s1_lg.push_back(std::move(dlg));
    }

    // Compare both slots against fresh eager reference runs.
    auto run_ref = [&](const std::vector<int>& prompt, int dec_steps,
                       std::vector<std::vector<float>>& out_lg) -> bool {
        NcEngineOpts ropts = opts;
        ropts.max_slots = 1;
        ropts.kv_resident_lazy = false;
        NcEngine ref;
        if (!ref.load(ropts, err)) return false;
        int rgid = 0;
        std::vector<float> lg;
        if (!ref.forward_tokens_slot(0, prompt.data(), (int)prompt.size(), true, &lg, &rgid, err)) return false;
        out_lg.push_back(std::move(lg));
        for (int step = 0; step < dec_steps; ++step) {
            std::vector<float> dlg;
            if (!ref.forward_tokens_slot(0, &rgid, 1, true, &dlg, &rgid, err)) return false;
            out_lg.push_back(std::move(dlg));
        }
        return true;
    };

    std::vector<std::vector<float>> ref_s0, ref_s1;
    if (!run_ref(s0_short, 8, ref_s0) || !run_ref(s1_prompt, 4, ref_s1)) {
        std::fprintf(stderr, "FAIL: lazy_oom reference run: %s\n", err.c_str());
        return false;
    }
    for (size_t k = 0; k < ref_s0.size(); ++k) {
        if (!logits_bit_identical(ref_s0[k], s0_lg[k])) {
            std::fprintf(stderr, "FAIL: lazy_oom slot 0 step %zu diverged (max_diff=%.6g)\n",
                         k, max_abs_diff(ref_s0[k], s0_lg[k]));
            return false;
        }
    }
    for (size_t k = 0; k < ref_s1.size(); ++k) {
        if (!logits_bit_identical(ref_s1[k], s1_lg[k])) {
            std::fprintf(stderr, "FAIL: lazy_oom slot 1 step %zu diverged (max_diff=%.6g)\n",
                         k, max_abs_diff(ref_s1[k], s1_lg[k]));
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: --kv-resident-lazy OOM failure & recovery (kv=%s)\n", kv_name);
    return true;
}

// Verify lazy host pinning with MTP head loaded across chunk borders during drafting and verify,
// for both 1 slot (step_mtp_greedy) and 2 slots (step_mtp_batch), bit-identical to lazy=0.
inline bool test_kv_resident_lazy_mtp(const std::string& mtp_model_dir, NcKvType kv_type, int n_slots) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 16. --kv-resident-lazy MTP border crossing (%d slot%s, kv=%s)...\n",
                n_slots, n_slots > 1 ? "s" : "", kv_name);

    const int max_ctx    = 1024;
    const int kv_res     = 16;
    const int chunk_rows = 256;
    const int mtp_depth  = 3;
    const int mtp_steps  = 8;

    std::string skip_why;
    const bool must_be_lazy = expect_kv_lazy_active({0}, skip_why);

    // Slot 0: 255 tokens (cur_pos=255, mtp_pos=254 -> 1 chunk); MTP draft (depth=3) writes rows 254..256,
    // crossing chunk border 256 during drafting on step 0 (before verify).
    // Slot 1: 511 tokens (cur_pos=511, mtp_pos=510 -> 2 chunks); MTP draft writes rows 510..512,
    // crossing chunk border 512 during drafting on step 0 in step_mtp_batch.
    std::vector<std::vector<int>> prompts((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        const int plen = (s == 0) ? 255 : 511;
        prompts[(size_t)s].resize((size_t)plen);
        for (int i = 0; i < plen; ++i) {
            prompts[(size_t)s][(size_t)i] = 1 + ((i * 7 + s * 29 + 3) % 120);
        }
    }

    auto run_once = [&](bool lazy_on,
                        std::vector<std::vector<int>>& out_gen,
                        std::vector<int>& out_pos,
                        std::vector<std::vector<float>>& out_final_lg,
                        uint64_t& out_drafted,
                        uint64_t& out_accepted,
                        std::vector<NcKvResidentStats>& out_stats) -> bool {
        NcEngineOpts opts;
        opts.model_dir = mtp_model_dir;
        opts.max_ctx = max_ctx;
        opts.max_chunk = 128;
        opts.kv_type = kv_type;
        opts.max_slots = n_slots;
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.kv_resident = kv_res;
        opts.kv_resident_lazy = lazy_on;
        opts.kv_resident_chunk = chunk_rows;
        opts.gpu_ids = {0};
        opts.quiet = true;

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) {
            std::fprintf(stderr, "FAIL: lazy_mtp load (lazy=%d, kv=%s): %s\n",
                         (int)lazy_on, kv_name, err.c_str());
            return false;
        }
        if (!eng.placement().mtp_loaded) {
            std::fprintf(stderr, "FAIL: lazy_mtp did not load MTP head\n");
            return false;
        }
        const bool lazy_active = eng.placement().kv_resident_lazy;
        if (!lazy_on) {
            if (lazy_active || eng.debug_kv_pinned_bytes(0) == 0) {
                std::fprintf(stderr, "FAIL: lazy_mtp expected eager pinning when lazy=0\n");
                return false;
            }
        } else {
            if (must_be_lazy && !lazy_active) {
                std::fprintf(stderr, "FAIL: lazy_mtp expected lazy=true on Linux GPU with CanUseHostPointerForRegisteredMem=1 (kv=%s)\n",
                             kv_name);
                return false;
            }
            if (!must_be_lazy && lazy_active) {
                std::fprintf(stderr, "FAIL: lazy_mtp expected eager fallback (%s)\n", skip_why.c_str());
                return false;
            }
            if (must_be_lazy) {
                for (int s = 0; s < n_slots; ++s) {
                    if (eng.debug_kv_pinned_bytes(s) != 0) {
                        std::fprintf(stderr, "FAIL: lazy_mtp expected 0 pinned bytes at load for slot %d, got %llu\n",
                                     s, (unsigned long long)eng.debug_kv_pinned_bytes(s));
                        return false;
                    }
                }
            }
        }

        out_gen.assign((size_t)n_slots, {});
        std::vector<int> next_tok((size_t)n_slots, 0);
        std::vector<uint64_t> pinned_after_prefill((size_t)n_slots, 0);
        for (int s = 0; s < n_slots; ++s) {
            int gid = 0;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         false, nullptr, &gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_mtp prefill slot %d (lazy=%d): %s\n",
                             s, (int)lazy_on, err.c_str());
                return false;
            }
            out_gen[(size_t)s].push_back(gid);
            next_tok[(size_t)s] = gid;
            pinned_after_prefill[(size_t)s] = eng.debug_kv_pinned_bytes(s);
        }

        // Forced pin failure at each slot's chunk border (256, 512): the MTP step must fail before drafting,
        // so no slot's position, MTP position or pinned bytes may change. The normal steps below then run
        // on the same slots and must still match the eager run.
        if (lazy_on && must_be_lazy) {
            std::vector<int> pos_before((size_t)n_slots), mtp_before((size_t)n_slots);
            for (int s = 0; s < n_slots; ++s) {
                pos_before[(size_t)s] = eng.slot_pos(s);
                mtp_before[(size_t)s] = eng.debug_slot_mtp_pos(s);
                eng.debug_set_kv_register_fail_pos(s, s == 0 ? 256 : 512);
            }
            bool step_ok = false;
            err.clear();
            if (n_slots == 1) {
                std::vector<int> emitted;
                step_ok = eng.step_mtp_greedy(next_tok[0], mtp_depth, emitted, err);
            } else {
                std::vector<NcMtpBatchSlot> batch((size_t)n_slots);
                for (int s = 0; s < n_slots; ++s) {
                    batch[(size_t)s].slot = s;
                    batch[(size_t)s].last_token = next_tok[(size_t)s];
                    batch[(size_t)s].depth = mtp_depth;
                }
                step_ok = eng.step_mtp_batch(batch, err);
            }
            if (step_ok || err.find("no pinned RAM left for slot") == std::string::npos) {
                std::fprintf(stderr, "FAIL: lazy_mtp forced pin failure did not fail the MTP step (kv=%s, err=%s)\n",
                             kv_name, err.c_str());
                return false;
            }
            for (int s = 0; s < n_slots; ++s) {
                if (eng.slot_pos(s) != pos_before[(size_t)s] || eng.debug_slot_mtp_pos(s) != mtp_before[(size_t)s] ||
                    eng.debug_kv_pinned_bytes(s) != pinned_after_prefill[(size_t)s]) {
                    std::fprintf(stderr, "FAIL: lazy_mtp forced pin failure changed slot %d (pos %d->%d, mtp_pos %d->%d, pinned %llu->%llu): "
                                 "MTP drafted before pinning\n",
                                 s, pos_before[(size_t)s], eng.slot_pos(s), mtp_before[(size_t)s], eng.debug_slot_mtp_pos(s),
                                 (unsigned long long)pinned_after_prefill[(size_t)s],
                                 (unsigned long long)eng.debug_kv_pinned_bytes(s));
                    return false;
                }
                eng.debug_set_kv_register_fail_pos(s, -1);
            }
        }

        for (int step = 0; step < mtp_steps; ++step) {
            if (n_slots == 1) {
                std::vector<int> emitted;
                if (!eng.step_mtp_greedy(next_tok[0], mtp_depth, emitted, err)) {
                    std::fprintf(stderr, "FAIL: lazy_mtp step_mtp_greedy step %d (lazy=%d): %s\n",
                                 step, (int)lazy_on, err.c_str());
                    return false;
                }
                if (emitted.empty()) {
                    std::fprintf(stderr, "FAIL: lazy_mtp step_mtp_greedy step %d returned 0 tokens\n", step);
                    return false;
                }
                for (int t : emitted) out_gen[0].push_back(t);
                next_tok[0] = emitted.back();
            } else {
                std::vector<NcMtpBatchSlot> batch((size_t)n_slots);
                for (int s = 0; s < n_slots; ++s) {
                    batch[(size_t)s].slot = s;
                    batch[(size_t)s].last_token = next_tok[(size_t)s];
                    batch[(size_t)s].depth = mtp_depth;
                }
                if (!eng.step_mtp_batch(batch, err)) {
                    std::fprintf(stderr, "FAIL: lazy_mtp step_mtp_batch step %d (lazy=%d): %s\n",
                                 step, (int)lazy_on, err.c_str());
                    return false;
                }
                for (int s = 0; s < n_slots; ++s) {
                    if (batch[(size_t)s].out_tokens.empty()) {
                        std::fprintf(stderr, "FAIL: lazy_mtp step_mtp_batch step %d slot %d returned 0 tokens\n", step, s);
                        return false;
                    }
                    for (int t : batch[(size_t)s].out_tokens) out_gen[(size_t)s].push_back(t);
                    next_tok[(size_t)s] = batch[(size_t)s].out_tokens.back();
                }
            }
        }

        if (lazy_on && must_be_lazy) {
            for (int s = 0; s < n_slots; ++s) {
                const uint64_t p_after_mtp = eng.debug_kv_pinned_bytes(s);
                if (p_after_mtp <= pinned_after_prefill[(size_t)s]) {
                    std::fprintf(stderr, "FAIL: lazy_mtp slot %d pinned bytes did not grow across MTP chunk border (%llu -> %llu)\n",
                                 s, (unsigned long long)pinned_after_prefill[(size_t)s],
                                 (unsigned long long)p_after_mtp);
                    return false;
                }
            }
        }

        out_final_lg.assign((size_t)n_slots, {});
        out_pos.assign((size_t)n_slots, 0);
        out_stats.clear();
        for (int s = 0; s < n_slots; ++s) {
            int gid = 0;
            if (!eng.forward_tokens_slot(s, &next_tok[(size_t)s], 1, true, &out_final_lg[(size_t)s], &gid, err)) {
                std::fprintf(stderr, "FAIL: lazy_mtp final logits slot %d (lazy=%d): %s\n",
                             s, (int)lazy_on, err.c_str());
                return false;
            }
            out_pos[(size_t)s] = eng.slot_pos(s);
            out_stats.push_back(eng.kv_resident_stats(s));
        }
        out_drafted  = eng.stats().mtp_drafted;
        out_accepted = eng.stats().mtp_accepted;
        return true;
    };

    std::vector<std::vector<int>> eager_gen, lazy_gen;
    std::vector<int> eager_pos, lazy_pos;
    std::vector<std::vector<float>> eager_lg, lazy_lg;
    uint64_t eager_dr = 0, eager_ac = 0, lazy_dr = 0, lazy_ac = 0;
    std::vector<NcKvResidentStats> eager_st, lazy_st;
    if (!run_once(false, eager_gen, eager_pos, eager_lg, eager_dr, eager_ac, eager_st)) return false;
    if (!run_once(true,  lazy_gen,  lazy_pos,  lazy_lg,  lazy_dr,  lazy_ac,  lazy_st))  return false;

    if (eager_gen != lazy_gen || eager_pos != lazy_pos || eager_dr != lazy_dr || eager_ac != lazy_ac) {
        std::fprintf(stderr, "FAIL: lazy_mtp (%d slots, kv=%s) mismatch (drafted %llu vs %llu, accepted %llu vs %llu)\n",
                     n_slots, kv_name, (unsigned long long)eager_dr, (unsigned long long)lazy_dr,
                     (unsigned long long)eager_ac, (unsigned long long)lazy_ac);
        return false;
    }
    if (lazy_dr <= lazy_ac) {
        std::fprintf(stderr, "FAIL: lazy_mtp did not exercise draft rejection/rollback (drafted=%llu, accepted=%llu)\n",
                     (unsigned long long)lazy_dr, (unsigned long long)lazy_ac);
        return false;
    }
    for (int s = 0; s < n_slots; ++s) {
        if (!logits_bit_identical(eager_lg[(size_t)s], lazy_lg[(size_t)s])) {
            std::fprintf(stderr, "FAIL: lazy_mtp (%d slots, kv=%s) slot=%d final logits diverged (max_diff=%.6g)\n",
                         n_slots, kv_name, s, max_abs_diff(eager_lg[(size_t)s], lazy_lg[(size_t)s]));
            return false;
        }
        if (!check_kv_resident_counters(lazy_st[(size_t)s], kv_name, /*require_hits=*/true, /*require_mtp_layer=*/true)) {
            return false;
        }
        if (must_be_lazy && !lazy_st[(size_t)s].lazy) {
            std::fprintf(stderr, "FAIL: lazy_mtp slot=%d stats reported lazy=false\n", s);
            return false;
        }
    }
    if (must_be_lazy) {
        std::printf("[nc_batch_test]   PASS: --kv-resident-lazy MTP (%d slot%s, kv=%s, lazy=1, drafted=%llu accepted=%llu)\n",
                    n_slots, n_slots > 1 ? "s" : "", kv_name,
                    (unsigned long long)lazy_dr, (unsigned long long)lazy_ac);
    } else {
        std::printf("[nc_batch_test]   PASS: --kv-resident-lazy MTP (%d slot%s, kv=%s, lazy=0 fallback: %s)\n",
                    n_slots, n_slots > 1 ? "s" : "", kv_name, skip_why.c_str());
    }
    return true;
}

inline int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

struct TempDirGuard {
    std::string path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

// Unit test for deterministic multi-block DSA top-k (the > 8192 path).
static inline uint32_t cpu_float_to_ordered_u32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact reference for k_dsa_radix_topk:
//   Pass 1: all j with ord(j) > thresh in strictly ascending j order.
//   Pass 2: smallest (topk - C_gt) indices with ord(j) == thresh in ascending j order.
static inline std::vector<int32_t> cpu_dsa_topk_ref(const std::vector<float>& scores, int topk) {
    const int kv_len = static_cast<int>(scores.size());
    std::vector<int32_t> out;
    out.reserve(topk);
    if (kv_len <= topk) {
        for (int i = 0; i < topk; ++i) out.push_back(i < kv_len ? i : -1);
        return out;
    }
    std::vector<uint32_t> keys(kv_len);
    for (int i = 0; i < kv_len; ++i) keys[i] = cpu_float_to_ordered_u32(scores[i]);
    std::vector<uint32_t> sorted_keys = keys;
    std::nth_element(sorted_keys.begin(), sorted_keys.begin() + (kv_len - topk), sorted_keys.end());
    const uint32_t thresh = sorted_keys[kv_len - topk];
    for (int j = 0; j < kv_len; ++j) {
        if (keys[j] > thresh) out.push_back(j);
    }
    for (int j = 0; j < kv_len && static_cast<int>(out.size()) < topk; ++j) {
        if (keys[j] == thresh) out.push_back(j);
    }
    return out;
}

static inline bool test_dsa_topk_multiblock() {
    constexpr int kTopk = 2048;
    const int kv_lens[2] = {10000, 335873};
    const int max_kv = 335873;
    cudaSetDevice(0);
    float* d_scores = nullptr;
    int32_t* d_out_mb = nullptr;
    int32_t* d_out_radix = nullptr;
    uint32_t* d_scratch = nullptr;
    if (cudaMalloc(&d_scores, static_cast<size_t>(max_kv) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out_mb, static_cast<size_t>(kTopk) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_out_radix, static_cast<size_t>(kTopk) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_scratch, static_cast<size_t>(2052 + max_kv) * sizeof(uint32_t)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: test_dsa_topk_multiblock cudaMalloc\n");
        cudaFree(d_scores); cudaFree(d_out_mb); cudaFree(d_out_radix); cudaFree(d_scratch);
        return false;
    }
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    bool ok = true;
    for (int kv_len : kv_lens) {
        for (int mode = 0; mode < 3 && ok; ++mode) {
            std::vector<float> h_scores(kv_len);
            if (mode == 0) {
                for (int i = 0; i < kv_len; ++i) h_scores[i] = dist(rng);
            } else if (mode == 1) {
                // Heavy-tie variant: ~50% of scores are exactly 5.0f
                for (int i = 0; i < kv_len; ++i) {
                    h_scores[i] = (prob(rng) < 0.5f) ? 5.0f : dist(rng);
                }
            } else {
                // All-equal scores
                std::fill(h_scores.begin(), h_scores.end(), 1.25f);
            }
            const std::vector<int32_t> ref = cpu_dsa_topk_ref(h_scores, kTopk);
            cudaMemcpy(d_scores, h_scores.data(), static_cast<size_t>(kv_len) * sizeof(float),
                       cudaMemcpyHostToDevice);
            // GPU radix oracle (single-block reference) must match the CPU reference.
            nc_dsa_topk_radix_from_scores(d_scores, kv_len, kTopk, d_out_radix, 0);
            std::vector<int32_t> h_radix(kTopk);
            cudaMemcpy(h_radix.data(), d_out_radix, static_cast<size_t>(kTopk) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost);
            cudaStreamSynchronize(0);
            if (h_radix != ref) {
                std::fprintf(stderr, "FAIL: dsa_topk_multiblock radix(kv_len=%d mode=%d) != CPU reference\n", kv_len, mode);
                ok = false;
                break;
            }
            // Multi-block path: run 3 times, bit-exact equality to ref and across runs.
            std::vector<int32_t> h_first(kTopk), h_cur(kTopk);
            for (int run = 0; run < 3; ++run) {
                nc_dsa_topk_from_scores(d_scores, kv_len, kTopk, d_out_mb, d_scratch, 0);
                cudaMemcpy(h_cur.data(), d_out_mb, static_cast<size_t>(kTopk) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost);
                cudaStreamSynchronize(0);
                if (h_cur != ref) {
                    std::fprintf(stderr, "FAIL: dsa_topk_multiblock multiblock(kv_len=%d mode=%d run=%d) != CPU reference\n", kv_len, mode, run);
                    ok = false;
                    break;
                }
                if (run == 0) h_first = h_cur;
                else if (h_cur != h_first) {
                    std::fprintf(stderr, "FAIL: dsa_topk_multiblock run %d differs from run 0 (kv_len=%d mode=%d)\n", run, kv_len, mode);
                    ok = false;
                    break;
                }
            }
        }
    }
    cudaFree(d_scratch); cudaFree(d_out_radix); cudaFree(d_out_mb); cudaFree(d_scores);
    if (ok) std::printf("[nc_batch_test]   PASS: dsa_topk_multiblock\n");
    return ok;
}

static inline bool dsa_verify_topk_batch_exact(const std::vector<int32_t>& got,
                                               const std::vector<int32_t>& ref,
                                               int T, int topk,
                                               const char* tag, bool quiet = false) {
    const size_t expected = static_cast<size_t>(T) * static_cast<size_t>(topk);
    if (got.size() != expected || ref.size() != expected) {
        if (!quiet) std::fprintf(stderr, "FAIL: %s size mismatch\n", tag);
        return false;
    }
    if (std::memcmp(got.data(), ref.data(), expected * sizeof(int32_t)) != 0) {
        if (!quiet) {
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < topk; ++i) {
                    const size_t idx = static_cast<size_t>(t) * topk + i;
                    if (got[idx] != ref[idx]) {
                        std::fprintf(stderr, "FAIL: %s mismatch at t=%d pos=%d got=%d ref=%d\n",
                                     tag, t, i, got[idx], ref[idx]);
                        return false;
                    }
                }
            }
        }
        return false;
    }
    return true;
}

static inline bool test_dsa_indexer_scores_q8_tc() {
    constexpr int kDim = 128;
    const size_t row_bytes = nc_idx_kv_row_bytes(kDim, NcIdxKvType::Q8);
    cudaSetDevice(0);

    // Derived tolerance: int8 K and power-of-two scaled BF16 Q are exact in FP16, so only FP32
    // summation order over 128 dims differs (worst-case gamma_128 = 128 * 2^-24 = 7.63e-6 per dot;
    // with ReLU cancellation + up to 8 heads, allow 1e-4 relative + 1e-5 * row_max_abs floor).
    constexpr float kRelTol = 1e-4f;
    constexpr float kAbsScale = 1e-5f;
    constexpr float kSentinel = -123456.25f;

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> wdist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> kdist(-128, 127);
    std::uniform_real_distribution<float> sdist(0.01f, 0.25f);

    const int head_cases[3] = {1, 3, 8};
    const int t_cases[3] = {16, 32, 33};
    const int pos_start = 101;  // kv_len = 102..134 (not a multiple of 32)
    bool ok = true;
    bool tc_ran_any = false;

    for (int idx_heads : head_cases) {
        for (int T : t_cases) {
            if (!ok) break;
            const int max_kv = pos_start + T;
            std::vector<uint16_t> h_q(static_cast<size_t>(T) * idx_heads * kDim);
            std::vector<uint16_t> h_w(static_cast<size_t>(T) * idx_heads);
            std::vector<uint8_t>  h_k(static_cast<size_t>(max_kv) * row_bytes, 0u);

            for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = f32_to_bf16(qdist(rng));
            for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_bf16(wdist(rng));
            for (int j = 0; j < max_kv; ++j) {
                uint8_t* row = h_k.data() + static_cast<size_t>(j) * row_bytes;
                for (int d = 0; d < kDim; ++d) row[d] = static_cast<uint8_t>(static_cast<int8_t>(kdist(rng)));
                float sc = sdist(rng);
                // Single rows with scale == 0 (first, middle, last)
                if (j == 0 || j == 37 || j == max_kv - 1) sc = 0.0f;
                std::memcpy(row + kDim, &sc, sizeof(float));
            }
            // Exercise BF16 subnormal (0x0001 = 2^-133) and large exponent on token 1, head 0
            if (T >= 2) {
                for (int d = 0; d < kDim; ++d) h_q[static_cast<size_t>(idx_heads) * kDim + d] = 0x0001u;
            }
            // Exercise NaN and +Inf in q and k_scale on last two tokens (when T >= 16)
            if (idx_heads == 8 && T == 16) {
                h_q[static_cast<size_t>(14) * idx_heads * kDim + 3] = 0x7FC0u;  // qNaN in q
                h_q[static_cast<size_t>(15) * idx_heads * kDim + 5] = 0x7F80u;  // +Inf in q
                float nan_sc = std::numeric_limits<float>::quiet_NaN();
                float inf_sc = std::numeric_limits<float>::infinity();
                std::memcpy(h_k.data() + static_cast<size_t>(11) * row_bytes + kDim, &nan_sc, sizeof(float));
                std::memcpy(h_k.data() + static_cast<size_t>(13) * row_bytes + kDim, &inf_sc, sizeof(float));
            }

            __nv_bfloat16* d_q = nullptr;
            __nv_bfloat16* d_w = nullptr;
            uint8_t* d_k = nullptr;
            float* d_ref = nullptr;
            float* d_tc = nullptr;
            const size_t sc_elems = static_cast<size_t>(T) * max_kv;
            if (cudaMalloc(&d_q, h_q.size() * sizeof(uint16_t)) != cudaSuccess ||
                cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)) != cudaSuccess ||
                cudaMalloc(&d_k, h_k.size()) != cudaSuccess ||
                cudaMalloc(&d_ref, sc_elems * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_tc, sc_elems * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: test_dsa_indexer_scores_q8_tc cudaMalloc\n");
                cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ref); cudaFree(d_tc);
                return false;
            }
            std::vector<float> h_init(sc_elems, kSentinel);
            cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ref, h_init.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tc,  h_init.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice);

            nc_dsa_indexer_scores_q8_ref(d_q, d_w, d_k, d_ref, pos_start, T, idx_heads, kDim, 0);
            const bool used_tc = nc_dsa_indexer_scores_q8_tc(d_q, d_w, d_k, d_tc, pos_start, T, idx_heads, kDim, 0);
            tc_ran_any = tc_ran_any || used_tc;

            std::vector<float> h_ref(sc_elems), h_tc(sc_elems);
            cudaMemcpy(h_ref.data(), d_ref, sc_elems * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_tc.data(),  d_tc,  sc_elems * sizeof(float), cudaMemcpyDeviceToHost);
            cudaStreamSynchronize(0);

            for (int t = 0; t < T && ok; ++t) {
                const int q_pos = pos_start + t;
                float row_max = 0.0f;
                for (int j = 0; j <= q_pos; ++j) {
                    const float r = h_ref[static_cast<size_t>(t) * max_kv + j];
                    if (std::isfinite(r)) row_max = std::max(row_max, std::fabs(r));
                }
                for (int j = 0; j < max_kv; ++j) {
                    const float r = h_ref[static_cast<size_t>(t) * max_kv + j];
                    const float g = h_tc[static_cast<size_t>(t) * max_kv + j];
                    if (j > q_pos) {
                        if (g != kSentinel) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc wrote past q_pos (H=%d T=%d t=%d j=%d q_pos=%d)\n",
                                         idx_heads, T, t, j, q_pos);
                            ok = false; break;
                        }
                        continue;
                    }
                    if (std::isnan(r)) {
                        if (!std::isnan(g)) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc expected NaN (H=%d T=%d t=%d j=%d got=%g)\n",
                                         idx_heads, T, t, j, g);
                            ok = false; break;
                        }
                    } else if (std::isinf(r)) {
                        if (!std::isinf(g) || std::signbit(r) != std::signbit(g)) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc expected Inf class (H=%d T=%d t=%d j=%d ref=%g got=%g)\n",
                                         idx_heads, T, t, j, r, g);
                            ok = false; break;
                        }
                    } else {
                        if (!std::isfinite(g)) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc non-finite got=%g for finite ref=%g (H=%d T=%d t=%d j=%d)\n",
                                         g, r, idx_heads, T, t, j);
                            ok = false; break;
                        }
                        if ((j == 0 || j == 37 || j == max_kv - 1) && g != 0.0f) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc scale==0 row not zero (got=%g)\n", g);
                            ok = false; break;
                        }
                        const float tol = kRelTol * std::fabs(r) + kAbsScale * row_max + 1e-30f;
                        if (std::fabs(g - r) > tol) {
                            std::fprintf(stderr, "FAIL: dsa_scores_q8_tc H=%d T=%d t=%d j=%d ref=%g got=%g diff=%g tol=%g\n",
                                         idx_heads, T, t, j, r, g, std::fabs(g - r), tol);
                            ok = false; break;
                        }
                    }
                }
            }
            cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_ref); cudaFree(d_tc);
        }
    }

    // Timing line: old vs new at T = 32, 100,000 rows, 8 heads.
    if (ok) {
        constexpr int kT = 32;
        constexpr int kRows = 100000;
        constexpr int kH = 8;
        const int ps = kRows - kT;
        __nv_bfloat16* d_q = nullptr;
        __nv_bfloat16* d_w = nullptr;
        uint8_t* d_k = nullptr;
        float* d_sc = nullptr;
        if (cudaMalloc(&d_q, static_cast<size_t>(kT) * kH * kDim * sizeof(uint16_t)) == cudaSuccess &&
            cudaMalloc(&d_w, static_cast<size_t>(kT) * kH * sizeof(uint16_t)) == cudaSuccess &&
            cudaMalloc(&d_k, static_cast<size_t>(kRows) * row_bytes) == cudaSuccess &&
            cudaMalloc(&d_sc, static_cast<size_t>(kT) * kRows * sizeof(float)) == cudaSuccess) {
            cudaMemset(d_q, 0x3C, static_cast<size_t>(kT) * kH * kDim * sizeof(uint16_t));
            cudaMemset(d_w, 0x3C, static_cast<size_t>(kT) * kH * sizeof(uint16_t));
            cudaMemset(d_k, 0x11, static_cast<size_t>(kRows) * row_bytes);

            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            constexpr int kIters = 5;
            nc_dsa_indexer_scores_q8_ref(d_q, d_w, d_k, d_sc, ps, kT, kH, kDim, 0);
            cudaDeviceSynchronize();
            cudaEventRecord(e0, 0);
            for (int it = 0; it < kIters; ++it) {
                nc_dsa_indexer_scores_q8_ref(d_q, d_w, d_k, d_sc, ps, kT, kH, kDim, 0);
            }
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms_old = 0.0f;
            cudaEventElapsedTime(&ms_old, e0, e1);
            ms_old /= kIters;

            nc_dsa_indexer_scores_q8_tc(d_q, d_w, d_k, d_sc, ps, kT, kH, kDim, 0);
            cudaDeviceSynchronize();
            cudaEventRecord(e0, 0);
            for (int it = 0; it < kIters; ++it) {
                nc_dsa_indexer_scores_q8_tc(d_q, d_w, d_k, d_sc, ps, kT, kH, kDim, 0);
            }
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms_new = 0.0f;
            cudaEventElapsedTime(&ms_new, e0, e1);
            ms_new /= kIters;

            std::printf("[nc_batch_test]   TIMING dsa_scores_q8 (T=%d, rows=%d, tc=%d): old=%.3f ms  new=%.3f ms  speedup=%.2fx\n",
                        kT, kRows, tc_ran_any ? 1 : 0, ms_old, ms_new, (ms_new > 0.0f) ? (ms_old / ms_new) : 0.0f);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_sc);
    }

    if (ok) std::printf("[nc_batch_test]   PASS: dsa_indexer_scores_q8_tc\n");
    return ok;
}

static inline bool test_dsa_topk_batch() {
    constexpr int kTopk = 2048;
    constexpr int kMaxT = 33;
    constexpr int kMaxRows = 150000;
    cudaSetDevice(0);

    float* d_scores = nullptr;
    int32_t* d_out_ref = nullptr;
    int32_t* d_out_new = nullptr;
    uint32_t* d_scratch = nullptr;
    const size_t scratch_u32 = nc_dsa_topk_scratch_u32(kMaxRows);
    if (cudaMalloc(&d_scores, static_cast<size_t>(kMaxT) * kMaxRows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out_ref, static_cast<size_t>(kMaxT) * kTopk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_out_new, static_cast<size_t>(kMaxT) * kTopk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_scratch, scratch_u32 * sizeof(uint32_t)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: test_dsa_topk_batch cudaMalloc\n");
        cudaFree(d_scores); cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_scratch);
        return false;
    }

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    bool ok = true;

    auto run_case = [&](const char* tag, int pos_start, int T, const std::vector<float>& h_scores) -> bool {
        const int stride = pos_start + T;
        const size_t sc_cnt = static_cast<size_t>(T) * stride;
        const size_t out_cnt = static_cast<size_t>(T) * kTopk;
        cudaMemcpy(d_scores, h_scores.data(), sc_cnt * sizeof(float), cudaMemcpyHostToDevice);
        nc_dsa_topk_radix_batch_from_scores(d_scores, stride, pos_start, T, kTopk, d_out_ref, 0);
        nc_dsa_topk_batch_from_scores(d_scores, stride, pos_start, T, kTopk, d_out_new, d_scratch, 0);
        std::vector<int32_t> h_ref(out_cnt), h_new(out_cnt);
        cudaMemcpy(h_ref.data(), d_out_ref, out_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_new.data(), d_out_new, out_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaStreamSynchronize(0);
        return dsa_verify_topk_batch_exact(h_new, h_ref, T, kTopk, tag);
    };

    // 1. Random scores (T = 32 at 10k and 150k, plus T = 33 crossing 32-token tile boundary)
    for (int rows : {10000, 150000}) {
        if (!ok) break;
        const int T = (rows == 150000) ? 16 : 33;
        const int ps = rows - T;
        std::vector<float> s(static_cast<size_t>(T) * rows);
        for (float& v : s) v = dist(rng);
        ok = ok && run_case(rows == 150000 ? "rand_150k" : "rand_10k_T33", ps, T, s);
    }
    // 2. Many ties: all zero at 150k (mode == 1 heavy-tie fallback)
    if (ok) {
        const int T = 8, rows = 150000, ps = rows - T;
        std::vector<float> s(static_cast<size_t>(T) * rows, 0.0f);
        ok = ok && run_case("all_zero_150k", ps, T, s);
    }
    // 3. Few distinct values (4 values) + moderate ties (3500 ties at threshold hitting mode == 0 j-radix)
    if (ok) {
        const int T = 16, rows = 10000, ps = rows - T;
        const float vals[4] = {-2.0f, 0.0f, 1.5f, 3.0f};
        std::vector<float> s(static_cast<size_t>(T) * rows);
        for (size_t i = 0; i < s.size(); ++i) s[i] = vals[i & 3u];
        ok = ok && run_case("few_distinct_4vals", ps, T, s);

        for (int t = 0; t < T; ++t) {
            float* row = s.data() + static_cast<size_t>(t) * rows;
            for (int j = 0; j < rows; ++j) {
                row[j] = (j < 400) ? 50.0f : ((j < 3900) ? 5.0f : -5.0f);
            }
        }
        ok = ok && run_case("ties_3500_jradix", ps, T, s);
    }
    // 3b. One batch that mixes few ties, 1000 ties at the threshold, heavy ties and +-0 / +-Inf / NaN rows (all modes side by side)
    if (ok) {
        const int T = 32, rows = 40000, ps = rows - T;
        std::vector<float> s(static_cast<size_t>(T) * rows);
        for (int t = 0; t < T; ++t) {
            float* row = s.data() + static_cast<size_t>(t) * rows;
            for (int j = 0; j < rows; ++j) {
                switch (t & 3) {
                    case 0: row[j] = dist(rng); break;
                    case 1: row[j] = (j % 26 == 3) ? 10.0f : ((j % 40 == 1) ? 5.0f : -1.0f - (float)(j & 7)); break;
                    case 2: row[j] = (j % 50 == 7) ? 1.0f + dist(rng) * 0.01f : 0.0f; break;
                    default: row[j] = (j % 9 == 0) ? 0.0f : -0.0f; break;
                }
            }
            if ((t & 3) == 3) { row[11] = INFINITY; row[500] = -INFINITY; row[39000] = NAN; row[7] = -NAN; }
        }
        ok = ok && run_case("mixed_modes", ps, T, s);
    }
    // 4. Sorted ascending, sorted descending, negative values
    if (ok) {
        const int T = 16, rows = 10000, ps = rows - T;
        std::vector<float> s(static_cast<size_t>(T) * rows);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < rows; ++j) s[static_cast<size_t>(t) * rows + j] = static_cast<float>(j) * 0.01f;
        }
        ok = ok && run_case("sorted_asc", ps, T, s);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < rows; ++j) s[static_cast<size_t>(t) * rows + j] = static_cast<float>(rows - j) * 0.01f;
        }
        ok = ok && run_case("sorted_desc", ps, T, s);
        for (float& v : s) v = -100.0f + dist(rng);
        ok = ok && run_case("negative", ps, T, s);
    }
    // 5. kv_len below, at, straddling, and just above topk
    if (ok) {
        const int ps_list[3] = {2000, 2040, 2048};  // below (2001..2016), straddling (2041..2056), just above (2049..2064)
        for (int ps : ps_list) {
            const int T = 16, stride = ps + T;
            std::vector<float> s(static_cast<size_t>(T) * stride);
            for (float& v : s) v = dist(rng);
            ok = ok && run_case("boundary_topk", ps, T, s);
        }
    }
    // 6. Mutation / negative checks: off-by-one at last row, wrong tie order, lost candidate MUST fail verifier.
    if (ok) {
        const int T = 4, ps = 4096, stride = ps + T;
        std::vector<float> s(static_cast<size_t>(T) * stride, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int kv_len = ps + t + 1;
            float* row = s.data() + static_cast<size_t>(t) * stride;
            for (int j = 0; j < kv_len; ++j) row[j] = (j < 3000) ? 1.0f : 0.0f;
            row[kv_len - 1] = 100.0f;  // last row is strictly highest
        }
        cudaMemcpy(d_scores, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice);
        nc_dsa_topk_radix_batch_from_scores(d_scores, stride, ps, T, kTopk, d_out_ref, 0);
        nc_dsa_topk_batch_from_scores(d_scores, stride, ps, T, kTopk, d_out_new, d_scratch, 0);
        std::vector<int32_t> h_ref(static_cast<size_t>(T) * kTopk);
        std::vector<int32_t> h_new(static_cast<size_t>(T) * kTopk);
        cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_new.data(), d_out_new, h_new.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaStreamSynchronize(0);
        ok = ok && dsa_verify_topk_batch_exact(h_new, h_ref, T, kTopk, "mutation_baseline");

        // 6a. Off-by-one at last row: drop the unique max at kv_len - 1
        std::vector<int32_t> mut_last = h_new;
        mut_last[0] = 2999;
        if (dsa_verify_topk_batch_exact(mut_last, h_ref, T, kTopk, "mut_last", /*quiet=*/true)) {
            std::fprintf(stderr, "FAIL: dsa_topk_batch verifier missed off-by-one at last row\n");
            ok = false;
        }
        // 6b. Wrong tie order: swap two tied indices
        std::vector<int32_t> mut_tie = h_new;
        std::swap(mut_tie[1], mut_tie[2]);
        if (dsa_verify_topk_batch_exact(mut_tie, h_ref, T, kTopk, "mut_tie", /*quiet=*/true)) {
            std::fprintf(stderr, "FAIL: dsa_topk_batch verifier missed wrong tie order\n");
            ok = false;
        }
        // 6c. Lost candidate: overwrite a valid candidate with a duplicate
        std::vector<int32_t> mut_lost = h_new;
        mut_lost[kTopk - 1] = mut_lost[kTopk - 2];
        if (dsa_verify_topk_batch_exact(mut_lost, h_ref, T, kTopk, "mut_lost", /*quiet=*/true)) {
            std::fprintf(stderr, "FAIL: dsa_topk_batch verifier missed lost candidate\n");
            ok = false;
        }
    }

    // 7. Timing line: old vs new at T = 32, 100,000 rows.
    if (ok) {
        constexpr int kT = 32;
        constexpr int kRows = 100000;
        const int ps = kRows - kT;
        std::vector<float> s(static_cast<size_t>(kT) * kRows);
        for (float& v : s) v = dist(rng);
        cudaMemcpy(d_scores, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        constexpr int kIters = 5;

        nc_dsa_topk_radix_batch_from_scores(d_scores, kRows, ps, kT, kTopk, d_out_ref, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int it = 0; it < kIters; ++it) {
            nc_dsa_topk_radix_batch_from_scores(d_scores, kRows, ps, kT, kTopk, d_out_ref, 0);
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms_old = 0.0f;
        cudaEventElapsedTime(&ms_old, e0, e1);
        ms_old /= kIters;

        nc_dsa_topk_batch_from_scores(d_scores, kRows, ps, kT, kTopk, d_out_new, d_scratch, 0);
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int it = 0; it < kIters; ++it) {
            nc_dsa_topk_batch_from_scores(d_scores, kRows, ps, kT, kTopk, d_out_new, d_scratch, 0);
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms_new = 0.0f;
        cudaEventElapsedTime(&ms_new, e0, e1);
        ms_new /= kIters;

        std::printf("[nc_batch_test]   TIMING dsa_topk_batch (T=%d, rows=%d): old=%.3f ms  new=%.3f ms  speedup=%.2fx\n",
                    kT, kRows, ms_old, ms_new, (ms_new > 0.0f) ? (ms_old / ms_new) : 0.0f);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    cudaFree(d_scratch); cudaFree(d_out_new); cudaFree(d_out_ref); cudaFree(d_scores);
    if (ok) std::printf("[nc_batch_test]   PASS: dsa_topk_batch\n");
    return ok;
}

}  // namespace batch_test_detail


inline bool test_kv_idx_q8_resident_lazy_mtp(const std::string& mtp_model_dir, NcKvType kv_type, int n_slots) {
    const char* kv_name = nc_kv_type_name(kv_type);
    const int max_ctx = 64;
    const int kv_res = 16;
    const int chunk = 16;  // 20+16 or 36-token prefill crosses chunk borders
    const double exp_bf16_idx_mib =
        (double)(2u * (size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::BF16)) / (1024.0 * 1024.0);
    const double exp_q8_idx_mib =
        (double)(2u * (size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::Q8)) / (1024.0 * 1024.0);

    std::vector<std::vector<int>> prompts((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        prompts[(size_t)s].resize(36);
        for (int i = 0; i < 36; ++i) prompts[(size_t)s][(size_t)i] = 1 + ((i * 7 + s * 19) % 120);
    }

    // Run bf16 indexer baseline on the same prompts to verify q8 sizing and logit proximity.
    double bf16_idx_mib = 0.0;
    std::vector<std::vector<float>> bf16_logits((size_t)n_slots);
    {
        NcEngine eng_bf16;
        NcEngineOpts opts;
        opts.model_dir = mtp_model_dir;
        opts.max_ctx = max_ctx;
        opts.max_slots = n_slots;
        opts.max_chunk = chunk;
        opts.kv_type = kv_type;
        opts.idx_kv_type = NcIdxKvType::BF16;
        opts.kv_resident = kv_res;
        opts.kv_resident_lazy = true;
        opts.kv_resident_chunk = 8;
        opts.load_mtp = true;
        opts.promote_thresh = 0;
        opts.quiet = true;
        std::string err;
        if (!eng_bf16.load(opts, err)) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): bf16 load: %s\n", kv_name, n_slots, err.c_str());
            return false;
        }
        bf16_idx_mib = eng_bf16.placement().slot_idx_cache_mib;
        if (std::fabs(bf16_idx_mib - exp_bf16_idx_mib) > 1e-9) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): bf16 idx_cache_mib=%.6f expected %.6f\n",
                         kv_name, n_slots, bf16_idx_mib, exp_bf16_idx_mib);
            return false;
        }
        for (int s = 0; s < n_slots; ++s) {
            if (n_slots == 1) {
                if (!eng_bf16.forward_tokens_slot(s, prompts[0].data(), 20, false, nullptr, nullptr, err) ||
                    !eng_bf16.forward_tokens_slot(s, prompts[0].data() + 20, 16, true, &bf16_logits[0], nullptr, err)) {
                    std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): bf16 prefill: %s\n", kv_name, err.c_str());
                    return false;
                }
            } else {
                if (!eng_bf16.forward_tokens_slot(s, prompts[(size_t)s].data(), 36, true, &bf16_logits[(size_t)s], nullptr, err)) {
                    std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): bf16 prefill slot %d: %s\n", kv_name, n_slots, s, err.c_str());
                    return false;
                }
            }
        }
    }

    NcEngine eng;
    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = max_ctx;
    opts.max_slots = n_slots;
    opts.max_chunk = chunk;
    opts.kv_type = kv_type;
    opts.idx_kv_type = NcIdxKvType::Q8;
    opts.kv_resident = kv_res;
    opts.kv_resident_lazy = true;
    opts.kv_resident_chunk = 8;
    opts.load_mtp = true;
    opts.promote_thresh = 0;
    opts.quiet = true;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): q8 load: %s\n", kv_name, n_slots, err.c_str());
        return false;
    }
    if (std::fabs(eng.placement().slot_idx_cache_mib - exp_q8_idx_mib) > 1e-9 ||
        !(eng.placement().slot_idx_cache_mib < bf16_idx_mib)) {
        std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): q8 idx_cache_mib=%.6f expected %.6f (< bf16 %.6f)\n",
                     kv_name, n_slots, eng.placement().slot_idx_cache_mib, exp_q8_idx_mib, bf16_idx_mib);
        return false;
    }
    std::string lazy_why;
    const bool must_be_lazy = batch_test_detail::expect_kv_lazy_active(opts.gpu_ids, lazy_why);
    if (eng.placement().kv_resident_lazy != must_be_lazy) {
        std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): kv_resident_lazy=%d expected %d (%s)\n",
                     kv_name, n_slots, (int)eng.placement().kv_resident_lazy, (int)must_be_lazy, lazy_why.c_str());
        return false;
    }

    std::vector<int> last_tok((size_t)n_slots, 1);
    for (int s = 0; s < n_slots; ++s) {
        std::vector<float> lg;
        int gid = -1;
        if (n_slots == 1) {
            if (!eng.forward_tokens_slot(0, prompts[0].data(), 20, false, nullptr, nullptr, err)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): prefill part 1: %s\n", kv_name, err.c_str());
                return false;
            }
            if (!eng.save_prefix_checkpoint_slot(0)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): save_prefix_checkpoint_slot(0) at pos 20\n", kv_name);
                return false;
            }
            if (!eng.forward_tokens_slot(0, prompts[0].data() + 20, 16, true, &lg, &gid, err)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): prefill part 2: %s\n", kv_name, err.c_str());
                return false;
            }
        } else {
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), 36, true, &lg, &gid, err)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): prefill slot %d: %s\n", kv_name, n_slots, s, err.c_str());
                return false;
            }
        }
        if (lg.size() != bf16_logits[(size_t)s].size()) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): logit size mismatch on slot %d\n", kv_name, n_slots, s);
            return false;
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_diff = 0.0f;
        for (size_t i = 0; i < lg.size(); ++i) {
            const float a = lg[i];
            const float b = bf16_logits[(size_t)s][i];
            if (!std::isfinite(a)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): non-finite prefill logit on slot %d\n", kv_name, n_slots, s);
                return false;
            }
            dot += (double)a * (double)b;
            na += (double)a * (double)a;
            nb += (double)b * (double)b;
            max_diff = std::max(max_diff, std::fabs(a - b));
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        if (cos_sim < 0.99 || max_diff > 2.0f) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): slot %d q8 vs bf16 logit drift (cos=%.6f, max_diff=%.4f)\n",
                         kv_name, n_slots, s, cos_sim, max_diff);
            return false;
        }
        last_tok[(size_t)s] = gid;
    }

    if (n_slots == 1) {
        for (int step = 0; step < 3; ++step) {
            std::vector<int> out_toks;
            if (!eng.step_mtp_greedy(last_tok[0], 2, out_toks, err) || out_toks.empty()) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): step_mtp_greedy %d: %s\n", kv_name, step, err.c_str());
                return false;
            }
            last_tok[0] = out_toks.back();
        }
        // Rewind to the saved checkpoint at pos 20 and continue to verify q8 indexer cache rewind/overwrite.
        if (!eng.rewind_slot(0, 20, err)) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): rewind_slot: %s\n", kv_name, err.c_str());
            return false;
        }
        std::vector<int> cont(20);
        for (int i = 0; i < 20; ++i) cont[(size_t)i] = 1 + ((i * 11 + 5) % 120);
        std::vector<float> lg;
        if (!eng.forward_tokens_slot(0, cont.data(), 20, true, &lg, nullptr, err)) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): post-rewind prefill: %s\n", kv_name, err.c_str());
            return false;
        }
        // Reference: a fresh q8 engine fed the same first 20 tokens and the same continuation,
        // with the same chunk borders. The rewound engine must match it exactly.
        NcEngine eng_ref;
        if (!eng_ref.load(opts, err)) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): reference load: %s\n", kv_name, err.c_str());
            return false;
        }
        std::vector<float> lg_ref;
        if (!eng_ref.forward_tokens_slot(0, prompts[0].data(), 20, false, nullptr, nullptr, err) ||
            !eng_ref.forward_tokens_slot(0, cont.data(), 20, true, &lg_ref, nullptr, err)) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): reference prefill: %s\n", kv_name, err.c_str());
            return false;
        }
        if (lg.size() != lg_ref.size() || lg.empty()) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): post-rewind logits size %zu vs reference %zu\n",
                         kv_name, lg.size(), lg_ref.size());
            return false;
        }
        float rw_diff = 0.0f;
        for (size_t i = 0; i < lg.size(); ++i) {
            if (!std::isfinite(lg[i]) || !std::isfinite(lg_ref[i])) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): non-finite post-rewind or reference logit\n", kv_name);
                return false;
            }
            rw_diff = std::max(rw_diff, std::fabs(lg[i] - lg_ref[i]));
        }
        if (rw_diff != 0.0f) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s 1s): post-rewind logits differ from a fresh run (max_diff %.6g)\n",
                         kv_name, rw_diff);
            return false;
        }
    } else {
        for (int step = 0; step < 2; ++step) {
            std::vector<NcMtpBatchSlot> batch((size_t)n_slots);
            for (int s = 0; s < n_slots; ++s) {
                batch[(size_t)s].slot = s;
                batch[(size_t)s].last_token = last_tok[(size_t)s];
                batch[(size_t)s].depth = 2;
            }
            if (!eng.step_mtp_batch(batch, err)) {
                std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): step_mtp_batch %d: %s\n", kv_name, n_slots, step, err.c_str());
                return false;
            }
            for (int s = 0; s < n_slots; ++s) {
                if (batch[(size_t)s].out_tokens.empty()) {
                    std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): empty mtp batch output slot %d\n", kv_name, n_slots, s);
                    return false;
                }
                last_tok[(size_t)s] = batch[(size_t)s].out_tokens.back();
            }
        }
    }

    for (int s = 0; s < n_slots; ++s) {
        const auto ks = eng.kv_resident_stats(s);
        if (must_be_lazy && !ks.lazy) {
            std::fprintf(stderr, "FAIL (q8_idx_lazy_mtp %s %ds): slot %d expected kv_resident_stats.lazy=true\n", kv_name, n_slots, s);
            return false;
        }
        if (!batch_test_detail::check_kv_resident_counters(ks, "q8_idx_lazy_mtp",
                                        /*require_hits=*/true, /*require_mtp_layer=*/true)) {
            return false;
        }
    }

    std::printf("[nc_batch_test] PASS: kv-idx=q8 + --kv-resident lazy + MTP + chunk border (kv=%s, slots=%d, idx=%.4f MiB vs %.4f MiB bf16)\n",
                kv_name, n_slots, eng.placement().slot_idx_cache_mib, bf16_idx_mib);
    return true;
}


inline bool test_kv_idx_kvarn5_resident_lazy_mtp(const std::string& mtp_model_dir, NcKvType kv_type, int n_slots, int max_ctx) {
    const char* kv_name = nc_kv_type_name(kv_type);
    const int kv_res = 16;
    const int chunk = 16;
    const size_t stage_meta_b = (size_t)NC_IDX_KVARN5_STAGE_GROUPS * 128u * 128u * sizeof(uint16_t) +
                                (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
    const double exp_kvarn5_idx_mib =
        (double)(2u * (nc_idx_kv_buffer_bytes(max_ctx, 128, NcIdxKvType::KVARN5) + stage_meta_b)) / (1024.0 * 1024.0);

    std::vector<std::vector<int>> prompts((size_t)n_slots);
    for (int s = 0; s < n_slots; ++s) {
        prompts[(size_t)s].resize(140); // crosses 128-token KVarN-5 group border
        for (int i = 0; i < 140; ++i) prompts[(size_t)s][(size_t)i] = 1 + ((i * 7 + s * 19) % 120);
    }

    NcEngine eng;
    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = max_ctx;
    opts.max_slots = n_slots;
    opts.max_chunk = chunk;
    opts.kv_type = kv_type;
    opts.idx_kv_type = NcIdxKvType::KVARN5;
    opts.kv_resident = kv_res;
    opts.kv_resident_lazy = true;
    opts.kv_resident_chunk = 8;
    opts.load_mtp = true;
    opts.promote_thresh = 0;
    opts.quiet = true;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s %ds ctx=%d): load: %s\n", kv_name, n_slots, max_ctx, err.c_str());
        return false;
    }
    if (std::fabs(eng.placement().slot_idx_cache_mib - exp_kvarn5_idx_mib) > 1e-9) {
        std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s %ds ctx=%d): idx_cache_mib=%.6f expected %.6f\n",
                     kv_name, n_slots, max_ctx, eng.placement().slot_idx_cache_mib, exp_kvarn5_idx_mib);
        return false;
    }

    std::vector<int> last_tok((size_t)n_slots, 1);
    for (int s = 0; s < n_slots; ++s) {
        std::vector<float> lg;
        int gid = -1;
        if (n_slots == 1) {
            if (!eng.forward_tokens_slot(0, prompts[0].data(), 100, false, nullptr, nullptr, err) ||
                !eng.save_prefix_checkpoint_slot(0) ||
                !eng.forward_tokens_slot(0, prompts[0].data() + 100, 40, true, &lg, &gid, err)) {
                std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): prefill: %s\n", kv_name, max_ctx, err.c_str());
                return false;
            }
        } else {
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), 140, true, &lg, &gid, err)) {
                std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s %ds ctx=%d): prefill slot %d: %s\n", kv_name, n_slots, max_ctx, s, err.c_str());
                return false;
            }
        }
        for (float v : lg) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s %ds ctx=%d): non-finite logit slot %d\n", kv_name, n_slots, max_ctx, s);
                return false;
            }
        }
        last_tok[(size_t)s] = gid;
    }

    if (n_slots == 1) {
        for (int step = 0; step < 3; ++step) {
            std::vector<int> out_toks;
            if (!eng.step_mtp_greedy(last_tok[0], 2, out_toks, err) || out_toks.empty()) {
                std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): step_mtp_greedy %d: %s\n", kv_name, max_ctx, step, err.c_str());
                return false;
            }
            last_tok[0] = out_toks.back();
        }
        // Rewind from >128 across the group border back to pos 100 and compare with a fresh engine.
        if (!eng.rewind_slot(0, 100, err)) {
            std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): rewind_slot: %s\n", kv_name, max_ctx, err.c_str());
            return false;
        }
        std::vector<int> cont(36);
        for (int i = 0; i < 36; ++i) cont[(size_t)i] = 1 + ((i * 11 + 5) % 120);
        std::vector<float> lg, lg_ref;
        if (!eng.forward_tokens_slot(0, cont.data(), 36, true, &lg, nullptr, err)) {
            std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): post-rewind prefill: %s\n", kv_name, max_ctx, err.c_str());
            return false;
        }
        NcEngine eng_ref;
        if (!eng_ref.load(opts, err) ||
            !eng_ref.forward_tokens_slot(0, prompts[0].data(), 100, false, nullptr, nullptr, err) ||
            !eng_ref.forward_tokens_slot(0, cont.data(), 36, true, &lg_ref, nullptr, err)) {
            std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): ref run: %s\n", kv_name, max_ctx, err.c_str());
            return false;
        }
        float rw_diff = 0.0f;
        for (size_t i = 0; i < lg.size(); ++i) rw_diff = std::max(rw_diff, std::fabs(lg[i] - lg_ref[i]));
        if (rw_diff != 0.0f) {
            std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s 1s ctx=%d): post-rewind diff=%.6g\n", kv_name, max_ctx, rw_diff);
            return false;
        }
    } else {
        for (int step = 0; step < 2; ++step) {
            std::vector<NcMtpBatchSlot> batch((size_t)n_slots);
            for (int s = 0; s < n_slots; ++s) {
                batch[(size_t)s].slot = s;
                batch[(size_t)s].last_token = last_tok[(size_t)s];
                batch[(size_t)s].depth = 2;
            }
            if (!eng.step_mtp_batch(batch, err)) {
                std::fprintf(stderr, "FAIL (kvarn5_idx_lazy_mtp %s %ds ctx=%d): step_mtp_batch %d: %s\n", kv_name, n_slots, max_ctx, step, err.c_str());
                return false;
            }
            for (int s = 0; s < n_slots; ++s) {
                if (batch[(size_t)s].out_tokens.empty()) return false;
                last_tok[(size_t)s] = batch[(size_t)s].out_tokens.back();
            }
        }
    }

    std::printf("[nc_batch_test] PASS: kv-idx=kvarn5 + lazy + MTP + rewind (kv=%s, slots=%d, max_ctx=%d, idx=%.4f MiB)\n",
                kv_name, n_slots, max_ctx, eng.placement().slot_idx_cache_mib);
    return true;
}

// A checkpoint inside a 128-token group that is not full yet lives only in the uncompressed stage rows. A reset gives
// those rows up, so the checkpoint must not be offered again; the one in a full group before it still must.
// after_other_text: another text filled and compressed the same group first, so its old codes are still there.
inline bool test_checkpoint_in_unsealed_group(const std::string& mtp_model_dir, NcKvType kv_type, NcIdxKvType idx_type,
                                              bool after_other_text) {
    const std::string name = std::string(nc_kv_type_name(kv_type)) + (idx_type == NcIdxKvType::KVARN5 ? " idx=kvarn5" : " idx=bf16") +
                             (after_other_text ? ", after another text" : "");
    std::vector<int> prompt(250);
    for (int i = 0; i < 250; ++i) prompt[(size_t)i] = 1 + ((i * 7 + 3) % 120);
    std::vector<int> other(160);
    for (int i = 0; i < 160; ++i) other[(size_t)i] = 1 + ((i * 11 + 5) % 120);
    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = 300;
    opts.max_slots = 1;
    opts.max_chunk = 32;
    opts.kv_type = kv_type;
    opts.idx_kv_type = idx_type;
    opts.load_mtp = true;
    opts.promote_thresh = 0;
    opts.quiet = true;
    std::string err;
    NcEngine eng, eng_ref;
    std::vector<float> lg, lg_ref;
    if (!eng.load(opts, err) ||
        !eng.forward_tokens_slot(0, prompt.data(), 100, false, nullptr, nullptr, err) ||
        !eng.save_prefix_checkpoint_slot(0) ||
        (after_other_text && (!eng.forward_tokens_slot(0, other.data(), 160, false, nullptr, nullptr, err) ||
                              eng.reuse_prefix_slot(0, prompt.data(), 250, err) != 100)) ||
        !eng.forward_tokens_slot(0, prompt.data() + 100, 140, false, nullptr, nullptr, err) ||
        !eng.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL (unsealed_checkpoint %s): setup: %s\n", name.c_str(), err.c_str());
        return false;
    }
    eng.reset_slot(0);
    const int reused = eng.reuse_prefix_slot(0, prompt.data(), 250, err);
    if (reused < 0 || !eng.forward_tokens_slot(0, prompt.data() + reused, 250 - reused, true, &lg, nullptr, err) ||
        !eng_ref.load(opts, err) ||
        !eng_ref.forward_tokens_slot(0, prompt.data(), reused, false, nullptr, nullptr, err) ||
        !eng_ref.forward_tokens_slot(0, prompt.data() + reused, 250 - reused, true, &lg_ref, nullptr, err)) {
        std::fprintf(stderr, "FAIL (unsealed_checkpoint %s): continue from %d: %s\n", name.c_str(), reused, err.c_str());
        return false;
    }
    const float diff = batch_test_detail::max_abs_diff(lg, lg_ref);
    if (reused != 100 || diff != 0.0f) {
        std::fprintf(stderr, "FAIL (unsealed_checkpoint %s): reused=%d (expected 100), diff=%.6g\n", name.c_str(), reused, diff);
        return false;
    }
    std::printf("[nc_batch_test] PASS: checkpoint in an unsealed group is dropped (%s)\n", name.c_str());
    return true;
}

inline bool test_kv_idx_kvarn5_per_layer_and_elastic(const std::string& mtp_model_dir) {
    const int max_ctx = 197; // non-multiple of 128
    const size_t stage_meta_b = (size_t)NC_IDX_KVARN5_STAGE_GROUPS * 128u * 128u * sizeof(uint16_t) +
                                (size_t)NC_IDX_KVARN5_META_INTS * sizeof(int32_t);
    const double exp_mix_mib =
        (double)(nc_idx_kv_buffer_bytes(max_ctx, 128, NcIdxKvType::KVARN5) + stage_meta_b +
                 nc_idx_kv_buffer_bytes(max_ctx, 128, NcIdxKvType::BF16)) / (1024.0 * 1024.0);
    std::vector<int> prompt(140);
    for (int i = 0; i < 140; ++i) prompt[(size_t)i] = 1 + ((i * 5 + 3) % 120);

    NcEngine eng;
    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = max_ctx;
    opts.max_slots = 1;
    opts.max_chunk = 32;
    opts.kv_type = NcKvType::BF16;
    opts.idx_kv_type = NcIdxKvType::BF16;
    opts.idx_kv_type_layers = {NcIdxKvType::KVARN5, NcIdxKvType::BF16};
    opts.load_mtp = true;
    opts.promote_thresh = 0;
    opts.quiet = true;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_per_layer): load: %s\n", err.c_str());
        return false;
    }
    if (std::fabs(eng.placement().slot_idx_cache_mib - exp_mix_mib) > 1e-9) {
        std::fprintf(stderr, "FAIL (kvarn5_per_layer): idx_mib=%.6f expected %.6f\n",
                     eng.placement().slot_idx_cache_mib, exp_mix_mib);
        return false;
    }
    std::vector<float> lg;
    if (!eng.forward_tokens(prompt.data(), 140, true, &lg, nullptr, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_per_layer): prefill: %s\n", err.c_str());
        return false;
    }
    for (float v : lg) if (!std::isfinite(v)) return false;

    // Elastic VMM test with max_ctx not a multiple of 128.
    NcEngine eng_el;
    NcEngineOpts opts_el = opts;
    opts_el.max_ctx = 300;
    opts_el.idx_kv_type = NcIdxKvType::KVARN5;
    opts_el.idx_kv_type_layers.clear();
    opts_el.elastic = true;
    opts_el.kv_init_tokens = 128;
    if (!eng_el.load(opts_el, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_elastic): load: %s\n", err.c_str());
        return false;
    }
    // More than the 256 tokens mapped at the start, so the index buffer grows here and shrinks in reset_slot.
    std::vector<int> prompt_el(280);
    for (int i = 0; i < 280; ++i) prompt_el[(size_t)i] = 1 + ((i * 5 + 3) % 120);
    if (!eng_el.forward_tokens(prompt_el.data(), 280, true, &lg, nullptr, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_elastic): prefill: %s\n", err.c_str());
        return false;
    }
    for (float v : lg) if (!std::isfinite(v)) return false;
    eng_el.reset_slot(0);
    if (!eng_el.forward_tokens(prompt_el.data(), 20, true, &lg, nullptr, err)) {
        std::fprintf(stderr, "FAIL (kvarn5_elastic): prefill after reset: %s\n", err.c_str());
        return false;
    }
    for (float v : lg) if (!std::isfinite(v)) return false;
    std::printf("[nc_batch_test] PASS: kv-idx=kvarn5 per-layer override (max_ctx=%d) + elastic (max_ctx=300)\n", max_ctx);
    return true;
}

inline bool test_kv_idx_per_layer_override(const std::string& mtp_model_dir) {
    const int max_ctx = 64;
    const double exp_q8_idx_mib =
        (double)(2u * (size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::Q8)) / (1024.0 * 1024.0);
    const double exp_bf16_idx_mib =
        (double)(2u * (size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::BF16)) / (1024.0 * 1024.0);
    const double exp_mix_idx_mib =
        (double)((size_t)max_ctx * (nc_idx_kv_row_bytes(128, NcIdxKvType::Q8) +
                                    nc_idx_kv_row_bytes(128, NcIdxKvType::BF16))) / (1024.0 * 1024.0);

    std::vector<int> prompt(32);
    for (int i = 0; i < 32; ++i) prompt[(size_t)i] = 1 + ((i * 5 + 3) % 120);

    // Baseline all-BF16 run to verify per-layer overrides actually take effect on sizing and logits.
    double bf16_kv_mib = 0.0;
    std::vector<float> bf16_lg;
    std::string err;
    {
        NcEngine eng_bf16;
        NcEngineOpts opts;
        opts.model_dir = mtp_model_dir;
        opts.max_ctx = max_ctx;
        opts.max_slots = 1;
        opts.max_chunk = 16;
        opts.kv_type = NcKvType::BF16;
        opts.idx_kv_type = NcIdxKvType::BF16;
        opts.load_mtp = true;
        opts.promote_thresh = 0;
        opts.quiet = true;
        if (!eng_bf16.load(opts, err)) {
            std::fprintf(stderr, "FAIL (per_layer_override): bf16 load: %s\n", err.c_str());
            return false;
        }
        bf16_kv_mib = eng_bf16.placement().slot_kv_state_mib;
        if (std::fabs(eng_bf16.placement().slot_idx_cache_mib - exp_bf16_idx_mib) > 1e-9) {
            std::fprintf(stderr, "FAIL (per_layer_override): bf16 idx_mib=%.6f expected %.6f\n",
                         eng_bf16.placement().slot_idx_cache_mib, exp_bf16_idx_mib);
            return false;
        }
        if (!eng_bf16.forward_tokens(prompt.data(), 32, true, &bf16_lg, nullptr, err)) {
            std::fprintf(stderr, "FAIL (per_layer_override): bf16 prefill: %s\n", err.c_str());
            return false;
        }
    }

    NcEngine eng;
    NcEngineOpts opts;
    opts.model_dir = mtp_model_dir;
    opts.max_ctx = max_ctx;
    opts.max_slots = 1;
    opts.max_chunk = 16;
    opts.kv_type = NcKvType::BF16;
    opts.idx_kv_type = NcIdxKvType::BF16;
    opts.kv_type_layers = {NcKvType::Q8_0, NcKvType::Q4_0};
    opts.idx_kv_type_layers = {NcIdxKvType::Q8, NcIdxKvType::BF16};
    opts.load_mtp = true;
    opts.promote_thresh = 0;
    opts.quiet = true;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (per_layer_override): load: %s\n", err.c_str());
        return false;
    }
    const double mix_idx_mib = eng.placement().slot_idx_cache_mib;
    const double mix_kv_mib  = eng.placement().slot_kv_state_mib;
    if (std::fabs(mix_idx_mib - exp_mix_idx_mib) > 1e-9 ||
        !(exp_q8_idx_mib < mix_idx_mib && mix_idx_mib < exp_bf16_idx_mib)) {
        std::fprintf(stderr, "FAIL (per_layer_override): mix idx_mib=%.6f expected %.6f (between %.6f and %.6f)\n",
                     mix_idx_mib, exp_mix_idx_mib, exp_q8_idx_mib, exp_bf16_idx_mib);
        return false;
    }
    // Verify K/V cache bytes also dropped by the exact per-layer delta (bf16 -> q8_0 + q4_0 plus idx delta).
    const size_t bf16_kv_b = 2u * (size_t)max_ctx * (nc_kv_k_row_bytes(256, NcKvType::BF16) + nc_kv_v_row_bytes(256, NcKvType::BF16));
    const size_t mix_kv_b  = (size_t)max_ctx * (nc_kv_k_row_bytes(256, NcKvType::Q8_0) + nc_kv_v_row_bytes(256, NcKvType::Q8_0) +
                                                nc_kv_k_row_bytes(256, NcKvType::Q4_0) + nc_kv_v_row_bytes(256, NcKvType::Q4_0));
    const double exp_delta_mib = (double)(bf16_kv_b - mix_kv_b) / (1024.0 * 1024.0) + (exp_bf16_idx_mib - exp_mix_idx_mib);
    const double got_delta_mib = bf16_kv_mib - mix_kv_mib;
    if (std::fabs(got_delta_mib - exp_delta_mib) > 1e-6) {
        std::fprintf(stderr, "FAIL (per_layer_override): kv state delta=%.6f MiB expected %.6f MiB\n",
                     got_delta_mib, exp_delta_mib);
        return false;
    }

    std::vector<float> lg;
    int gid = -1;
    if (!eng.forward_tokens(prompt.data(), 32, true, &lg, &gid, err)) {
        std::fprintf(stderr, "FAIL (per_layer_override): prefill: %s\n", err.c_str());
        return false;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < lg.size(); ++i) {
        if (!std::isfinite(lg[i])) {
            std::fprintf(stderr, "FAIL (per_layer_override): non-finite logit\n");
            return false;
        }
        dot += (double)lg[i] * (double)bf16_lg[i];
        na += (double)lg[i] * (double)lg[i];
        nb += (double)bf16_lg[i] * (double)bf16_lg[i];
        max_diff = std::max(max_diff, std::fabs(lg[i] - bf16_lg[i]));
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    if (!(max_diff > 0.0f) || cos_sim < 0.95) {
        std::fprintf(stderr, "FAIL (per_layer_override): expected quantized diff vs bf16 (max_diff=%.6f, cos=%.6f)\n",
                     max_diff, cos_sim);
        return false;
    }
    std::vector<int> out_toks;
    if (!eng.step_mtp_greedy(gid, 2, out_toks, err) || out_toks.empty()) {
        std::fprintf(stderr, "FAIL (per_layer_override): step_mtp_greedy: %s\n", err.c_str());
        return false;
    }
    std::printf("[nc_batch_test] PASS: --kv-layers / --kv-idx-layers per-layer override (idx=%.4f MiB, kv_delta=%.4f MiB, max_diff=%.4f, cos=%.5f)\n",
                mix_idx_mib, got_delta_mib, max_diff, cos_sim);
    return true;
}

inline bool test_kld_tool_synthetic(const std::string& model_dir, const std::string& kld_tmp_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(kld_tmp_dir, ec);
    const std::string ref_path = (fs::path(kld_tmp_dir) / "ref_bf16.kld").string();

    // Two windows of 128 tokens, scoring the last 64 positions (pos 63..126, 64..127 keys competing
    // for dsa_topk=8 across chunk=32 borders), so q8 indexer quantization alters top-k selection.
    const int max_ctx = 256;
    const int kld_ctx = 128;
    const int kld_score = 64;
    const int chunk = 32;
    const double exp_bf16_idx_mib =
        (double)((size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::BF16)) / (1024.0 * 1024.0);
    const double exp_q8_idx_mib =
        (double)((size_t)max_ctx * nc_idx_kv_row_bytes(128, NcIdxKvType::Q8)) / (1024.0 * 1024.0);

    std::vector<int> ids((size_t)(kld_ctx * 2));
    for (int i = 0; i < kld_ctx * 2; ++i) ids[(size_t)i] = 1 + ((i * 13 + 7) % 120);
    auto windows = nc_kld_build_windows_from_ids(ids, kld_ctx);
    if (windows.size() != 2) {
        std::fprintf(stderr, "FAIL (kld_tool): expected 2 windows, got %zu\n", windows.size());
        return false;
    }

    auto make_opts = [&](NcKvType kv_t, NcIdxKvType idx_t) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = max_ctx;
        opts.max_slots = 1;
        opts.max_chunk = chunk;
        opts.kv_type = kv_t;
        opts.idx_kv_type = idx_t;
        opts.promote_thresh = 0;
        opts.shortcut_overlap = false;
        opts.quiet = true;
        return opts;
    };

    std::string err;
    {
        NcEngine eng_ref;
        if (!eng_ref.load(make_opts(NcKvType::BF16, NcIdxKvType::BF16), err)) {
            std::fprintf(stderr, "FAIL (kld_tool): load ref: %s\n", err.c_str());
            return false;
        }
        if (std::fabs(eng_ref.placement().slot_idx_cache_mib - exp_bf16_idx_mib) > 1e-9) {
            std::fprintf(stderr, "FAIL (kld_tool): ref idx_mib=%.6f expected %.6f\n",
                         eng_ref.placement().slot_idx_cache_mib, exp_bf16_idx_mib);
            return false;
        }
        if (!nc_kld_run_save(eng_ref, windows, kld_ctx, kld_score, "mini", "bf16", "bf16", ref_path, err)) {
            std::fprintf(stderr, "FAIL (kld_tool): save: %s\n", err.c_str());
            return false;
        }
        // Self-check: comparing same options against saved reference must give KLD == 0 and 100% top-1.
        NcKldSummary same;
        if (!nc_kld_run_compare(eng_ref, windows, ref_path, "bf16", "bf16", same, err)) {
            std::fprintf(stderr, "FAIL (kld_tool): compare same: %s\n", err.c_str());
            return false;
        }
        if (same.overall.positions != kld_score * 2 || same.overall.mean_kld != 0.0 ||
            same.overall.max_kld != 0.0 || same.overall.top1_agreement != 100.0 ||
            std::fabs(same.overall.ppl_ratio - 1.0) > 1e-9) {
            std::fprintf(stderr, "FAIL (kld_tool): same-options self-check expected KLD=0 top1=100%%, got mean=%.6g max=%.6g top1=%.2f%% ppl_ratio=%.6f\n",
                         same.overall.mean_kld, same.overall.max_kld, same.overall.top1_agreement, same.overall.ppl_ratio);
            return false;
        }
    }

    // Compare bf16 reference against bf16 KV + q8 indexer: must shrink idx cache and produce KLD > 0.
    NcKldSummary diff_idx_q8;
    {
        NcEngine eng_idx_q8;
        if (!eng_idx_q8.load(make_opts(NcKvType::BF16, NcIdxKvType::Q8), err)) {
            std::fprintf(stderr, "FAIL (kld_tool): load idx_q8: %s\n", err.c_str());
            return false;
        }
        if (std::fabs(eng_idx_q8.placement().slot_idx_cache_mib - exp_q8_idx_mib) > 1e-9 ||
            !(eng_idx_q8.placement().slot_idx_cache_mib < exp_bf16_idx_mib)) {
            std::fprintf(stderr, "FAIL (kld_tool): q8 idx_mib=%.6f expected %.6f (< %.6f)\n",
                         eng_idx_q8.placement().slot_idx_cache_mib, exp_q8_idx_mib, exp_bf16_idx_mib);
            return false;
        }
        if (!nc_kld_run_compare(eng_idx_q8, windows, ref_path, "bf16", "q8", diff_idx_q8, err)) {
            std::fprintf(stderr, "FAIL (kld_tool): compare idx_q8: %s\n", err.c_str());
            return false;
        }
        if (!std::isfinite(diff_idx_q8.overall.mean_kld) || !(diff_idx_q8.overall.mean_kld > 0.0)) {
            std::fprintf(stderr, "FAIL (kld_tool): expected bf16 vs q8-indexer KLD > 0, got %.6g\n",
                         diff_idx_q8.overall.mean_kld);
            return false;
        }
    }

    // Also compare bf16 reference against q8_0 KV + q8 indexer.
    NcKldSummary diff_q8;
    {
        NcEngine eng_q8;
        if (!eng_q8.load(make_opts(NcKvType::Q8_0, NcIdxKvType::Q8), err)) {
            std::fprintf(stderr, "FAIL (kld_tool): load q8: %s\n", err.c_str());
            return false;
        }
        if (!nc_kld_run_compare(eng_q8, windows, ref_path, "q8_0", "q8", diff_q8, err)) {
            std::fprintf(stderr, "FAIL (kld_tool): compare q8: %s\n", err.c_str());
            return false;
        }
        if (!std::isfinite(diff_q8.overall.mean_kld) || !(diff_q8.overall.mean_kld > 0.0)) {
            std::fprintf(stderr, "FAIL (kld_tool): expected bf16 vs q8_0+q8 KLD > 0, got %.6g\n", diff_q8.overall.mean_kld);
            return false;
        }
    }
    std::printf("[nc_batch_test] PASS: KLD tool synthetic (same KLD=0, top1=100%%; bf16+q8-idx mean_kld=%.6g; q8_0+q8 mean_kld=%.6g)\n",
                diff_idx_q8.overall.mean_kld, diff_q8.overall.mean_kld);
    return true;
}

inline bool test_mtp_draft_cutoff(const std::string& model_dir, NcKvType kv_type = NcKvType::BF16) {
    std::printf("[nc_batch_test] MTP draft p-min / n-min cutoff (1-slot, kv=%s)...\n", batch_test_detail::kv_type_label(kv_type));
    const std::vector<int> prompt = {1, 5, 12, 23, 7, 19, 31, 4, 8, 15};
    const int mtp_depth = 3;
    const int steps = 8;

    auto run_plain = [&](int n_gen, std::vector<int>& out) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.gpu_ids = {0};
        opts.load_mtp = false;
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) { std::fprintf(stderr, "FAIL: plain load: %s\n", err.c_str()); return false; }
        int tok = 0;
        if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) {
            std::fprintf(stderr, "FAIL: plain prefill: %s\n", err.c_str()); return false;
        }
        out = {tok};
        for (int k = 0; k < n_gen; ++k) {
            if (!eng.forward_tokens(&tok, 1, false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL: plain decode: %s\n", err.c_str()); return false;
            }
            out.push_back(tok);
        }
        return true;
    };

    auto run_mtp = [&](float p_min, int n_min, std::vector<int>& out, uint64_t& drafted, uint64_t& accepted) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.mtp_draft_p_min = p_min;
        opts.mtp_draft_n_min = n_min;
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) { std::fprintf(stderr, "FAIL: mtp cutoff load: %s\n", err.c_str()); return false; }
        int tok = 0;
        if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) {
            std::fprintf(stderr, "FAIL: mtp cutoff prefill: %s\n", err.c_str()); return false;
        }
        out = {tok};
        for (int k = 0; k < steps; ++k) {
            std::vector<int> st;
            if (!eng.step_mtp_greedy(tok, mtp_depth, st, err) || st.empty()) {
                std::fprintf(stderr, "FAIL: mtp cutoff step %d: %s\n", k, err.c_str()); return false;
            }
            for (int t : st) out.push_back(t);
            tok = st.back();
        }
        drafted = eng.stats().mtp_drafted;
        accepted = eng.stats().mtp_accepted;
        return true;
    };

    std::vector<int> plain_ref;
    if (!run_plain(steps * (mtp_depth + 1) + 4, plain_ref)) return false;
    auto matches_plain = [&](const std::vector<int>& out, const char* label) -> bool {
        if (out.size() > plain_ref.size()) {
            std::fprintf(stderr, "FAIL: %s produced more tokens than plain_ref\n", label);
            return false;
        }
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] != plain_ref[i]) {
                std::fprintf(stderr, "FAIL: %s token[%zu] = %d != plain %d\n", label, i, out[i], plain_ref[i]);
                return false;
            }
        }
        return true;
    };

    // 1) p-min 0: full drafting
    std::vector<int> out0;
    uint64_t d0 = 0, a0 = 0;
    if (!run_mtp(0.0f, 0, out0, d0, a0)) return false;
    if (!matches_plain(out0, "p_min=0") || d0 != (uint64_t)(steps * mtp_depth) || a0 == 0) {
        std::fprintf(stderr, "FAIL: p_min=0 expected drafted=%d accepted>0, got drafted=%llu accepted=%llu\n",
                     steps * mtp_depth, (unsigned long long)d0, (unsigned long long)a0);
        return false;
    }

    // 2) p-min 1.01, n-min 0: zero drafts, greedy identical to MTP off
    std::vector<int> out_hi;
    uint64_t d_hi = 0, a_hi = 0;
    if (!run_mtp(1.01f, 0, out_hi, d_hi, a_hi)) return false;
    if (!matches_plain(out_hi, "p_min=1.01") || d_hi != 0 || a_hi != 0 || (int)out_hi.size() != steps + 1) {
        std::fprintf(stderr, "FAIL: p_min=1.01 expected drafted=0 accepted=0 len=%d, got drafted=%llu accepted=%llu len=%zu\n",
                     steps + 1, (unsigned long long)d_hi, (unsigned long long)a_hi, out_hi.size());
        return false;
    }

    // 3) p-min 1.01, n-min 1: exactly 1 draft per round and at least 1 accepted (catches MTP KV-cache corruption)
    std::vector<int> out_n1;
    uint64_t d_n1 = 0, a_n1 = 0;
    if (!run_mtp(1.01f, 1, out_n1, d_n1, a_n1)) return false;
    if (!matches_plain(out_n1, "p_min=1.01,n_min=1") || d_n1 != (uint64_t)steps || a_n1 < 2) {
        std::fprintf(stderr, "FAIL: p_min=1.01 n_min=1 expected drafted=%d accepted>=2, got drafted=%llu accepted=%llu\n",
                     steps, (unsigned long long)d_n1, (unsigned long long)a_n1);
        return false;
    }

    // 4) Intermediate p-min: drafted count strictly between 0 and d0, greedy identical to MTP off
    const float grid[] = {0.9f, 0.5f};
    bool found_mid = false;
    float chosen_p = 0.0f;
    uint64_t d_mid = 0, a_mid = 0;
    for (float p : grid) {
        std::vector<int> out_m;
        uint64_t dm = 0, am = 0;
        if (!run_mtp(p, 0, out_m, dm, am)) return false;
        if (!matches_plain(out_m, "p_min=mid")) return false;
        if (dm > 0 && dm < d0) {
            found_mid = true;
            chosen_p = p;
            d_mid = dm;
            a_mid = am;
            break;
        }
    }
    if (!found_mid) {
        std::fprintf(stderr, "FAIL: no intermediate p_min in grid produced 0 < drafted < %llu\n",
                     (unsigned long long)d0);
        return false;
    }
    std::printf("  PASS: p_min=0 drafted=%llu, p_min=1.01 drafted=%llu, n_min=1 drafted=%llu (accepted=%llu), "
                "p_min=%.6g drafted=%llu (accepted=%llu)\n",
                (unsigned long long)d0, (unsigned long long)d_hi, (unsigned long long)d_n1,
                (unsigned long long)a_n1, chosen_p, (unsigned long long)d_mid, (unsigned long long)a_mid);
    return true;
}

inline bool test_mtp_batch_2slot_pmin(const std::string& model_dir, NcKvType kv_type = NcKvType::BF16) {
    std::printf("[nc_batch_test] 2-slot step_mtp_batch with p-min cutoff (kv=%s)...\n", batch_test_detail::kv_type_label(kv_type));
    const std::vector<int> p0 = {1, 5, 12, 23, 7, 19, 31, 4};
    const std::vector<int> p1 = {2, 9, 14, 6, 27, 3, 18, 22, 6};
    const int mtp_depth = 3;
    const int steps = 6;

    auto run_solo = [&](const std::vector<int>& prompt, float p_min,
                        std::vector<int>& out, uint64_t& drafted, uint64_t& accepted) -> bool {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = 1;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.mtp_draft_p_min = p_min;
        opts.quiet = true;
        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err)) return false;
        int tok = 0;
        if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) return false;
        out = {tok};
        for (int k = 0; k < steps; ++k) {
            std::vector<int> st;
            if (!eng.step_mtp_greedy(tok, mtp_depth, st, err) || st.empty()) return false;
            for (int t : st) out.push_back(t);
            tok = st.back();
        }
        drafted = eng.stats().mtp_drafted;
        accepted = eng.stats().mtp_accepted;
        return true;
    };

    const float grid[] = {0.9f, 0.5f};
    float chosen_p = -1.0f;
    std::vector<int> ref_0, ref_1;
    uint64_t solo_d0 = 0, solo_a0 = 0, solo_d1 = 0, solo_a1 = 0;
    for (float p : grid) {
        std::vector<int> r0, r1;
        uint64_t d0 = 0, a0 = 0, d1 = 0, a1 = 0;
        if (!run_solo(p0, p, r0, d0, a0) || !run_solo(p1, p, r1, d1, a1)) return false;
        if ((d0 > 0 && d0 < (uint64_t)(steps * mtp_depth)) ||
            (d1 > 0 && d1 < (uint64_t)(steps * mtp_depth)) ||
            d0 != d1) {
            chosen_p = p;
            ref_0 = std::move(r0); ref_1 = std::move(r1);
            solo_d0 = d0; solo_a0 = a0; solo_d1 = d1; solo_a1 = a1;
            if (d0 != d1) break;
        }
    }
    if (chosen_p < 0.0f) {
        std::fprintf(stderr, "FAIL: could not find intermediate p_min for 2-slot batch test\n");
        return false;
    }

    NcEngineOpts opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 128;
    opts.max_chunk = 64;
    opts.kv_type = kv_type;
    opts.max_slots = 2;
    opts.gpu_ids = {0};
    opts.load_mtp = true;
    opts.mtp_depth = mtp_depth;
    opts.mtp_adaptive = false;
    opts.mtp_draft_p_min = chosen_p;
    opts.quiet = true;
    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) { std::fprintf(stderr, "FAIL: 2-slot p_min load: %s\n", err.c_str()); return false; }
    int t0 = 0, t1 = 0;
    if (!eng.forward_tokens_slot(0, p0.data(), (int)p0.size(), false, nullptr, &t0, err) ||
        !eng.forward_tokens_slot(1, p1.data(), (int)p1.size(), false, nullptr, &t1, err)) {
        std::fprintf(stderr, "FAIL: 2-slot p_min prefill: %s\n", err.c_str()); return false;
    }
    std::vector<int> got_0 = {t0}, got_1 = {t1};
    uint64_t batch_d0 = 0, batch_a0 = 0, batch_d1 = 0, batch_a1 = 0;
    for (int k = 0; k < steps; ++k) {
        std::vector<NcMtpBatchSlot> batch(2);
        batch[0].slot = 0; batch[0].last_token = t0; batch[0].depth = mtp_depth;
        batch[1].slot = 1; batch[1].last_token = t1; batch[1].depth = mtp_depth;
        if (!eng.step_mtp_batch(batch, err)) {
            std::fprintf(stderr, "FAIL: 2-slot p_min step %d: %s\n", k, err.c_str()); return false;
        }
        batch_d0 += (uint64_t)batch[0].drafted;
        batch_a0 += (uint64_t)batch[0].accepted;
        batch_d1 += (uint64_t)batch[1].drafted;
        batch_a1 += (uint64_t)batch[1].accepted;
        for (int t : batch[0].out_tokens) got_0.push_back(t);
        for (int t : batch[1].out_tokens) got_1.push_back(t);
        t0 = batch[0].out_tokens.back();
        t1 = batch[1].out_tokens.back();
    }
    if (got_0 != ref_0 || got_1 != ref_1) {
        std::fprintf(stderr, "FAIL: 2-slot p_min outputs differ from 1-slot runs\n");
        return false;
    }
    if (batch_d0 != solo_d0 || batch_a0 != solo_a0 || batch_d1 != solo_d1 || batch_a1 != solo_a1) {
        std::fprintf(stderr, "FAIL: 2-slot p_min per-slot drafted/accepted differ from solo "
                     "(slot0 %llu/%llu vs %llu/%llu, slot1 %llu/%llu vs %llu/%llu)\n",
                     (unsigned long long)batch_d0, (unsigned long long)batch_a0,
                     (unsigned long long)solo_d0, (unsigned long long)solo_a0,
                     (unsigned long long)batch_d1, (unsigned long long)batch_a1,
                     (unsigned long long)solo_d1, (unsigned long long)solo_a1);
        return false;
    }
    std::printf("  PASS: p_min=%.6g slot0 drafted=%llu/%llu slot1 drafted=%llu/%llu (matches 1-slot)\n",
                chosen_p, (unsigned long long)batch_d0, (unsigned long long)batch_a0,
                (unsigned long long)batch_d1, (unsigned long long)batch_a1);
    return true;
}

inline bool test_mtp_draft_sampling_shortlist(const std::string& model_dir, const std::string& draft_vocab_path) {
    std::printf("[nc_batch_test] MTP draft sampling + shortlist + p-min (1-slot vs 2-slot)...\n");
    const std::vector<int> p0 = {1, 5, 12, 23, 7, 19, 31, 4, 8, 15};
    // p1 ends on token 6 -> trunk predicts 8 -> Block 5 (top-1 prob ~0.80 < 0.90), so p_min drops drafts.
    const std::vector<int> p1 = {2, 9, 14, 6, 27, 3, 18, 22, 11, 25, 30, 6};
    const int mtp_depth = 3;
    const int steps = 16;
    // High temp + sparse top-k=4 gives moderate p_d and q_d:
    // - unmapped q.ids (m3) has q(full_id)=0 for mapped even ids -> acceptance collapses (~0-7%).
    // - ignored draft_dists / one-hot verify (m4) lowers acceptance (~15-25%) vs general-q (~40-75%).
    const NcSamplingParams sp{18.0f, 1.0f, 0.0f, 4};
    const uint64_t seed0 = 12345ULL;
    const uint64_t seed1 = 67890ULL;

    auto make_opts = [&](int max_slots) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = NcKvType::BF16;
        opts.max_slots = max_slots;
        opts.gpu_ids = {0};
        opts.load_mtp = true;
        opts.mtp_depth = mtp_depth;
        opts.mtp_adaptive = false;
        opts.mtp_draft_vocab_path = draft_vocab_path;
        opts.mtp_draft_temp = 18.0f;
        opts.mtp_draft_top_k = 4;
        opts.mtp_draft_p_min = 0.90f;
        opts.quiet = true;
        return opts;
    };

    std::vector<int> ref_0, ref_1;
    uint64_t solo_d0 = 0, solo_a0 = 0, solo_d1 = 0, solo_a1 = 0;
    int vocab_size = 0;
    {
        NcEngine eng;
        std::string err;
        if (!eng.load(make_opts(1), err)) {
            std::fprintf(stderr, "FAIL: solo draft-sample load: %s\n", err.c_str());
            return false;
        }
        vocab_size = eng.config().vocab_size;
        auto run_solo = [&](const std::vector<int>& prompt, uint64_t seed,
                            std::vector<int>& out, uint64_t& d_out, uint64_t& a_out) -> bool {
            eng.reset_state();
            eng.reset_stats();
            std::mt19937_64 rng(seed);
            int tok = 0;
            if (!eng.forward_tokens(prompt.data(), (int)prompt.size(), false, nullptr, &tok, err)) return false;
            out = {tok};
            for (int k = 0; k < steps; ++k) {
                std::vector<int> st;
                if (!eng.step_mtp_sample(tok, mtp_depth, sp, rng, st, err) || st.empty()) {
                    std::fprintf(stderr, "FAIL: solo draft-sample step %d: %s\n", k, err.c_str());
                    return false;
                }
                for (int t : st) {
                    if (t < 0 || t >= vocab_size) {
                        std::fprintf(stderr, "FAIL: solo draft-sample emitted invalid token %d\n", t);
                        return false;
                    }
                    out.push_back(t);
                }
                tok = st.back();
            }
            d_out = eng.stats().mtp_drafted;
            a_out = eng.stats().mtp_accepted;
            return true;
        };
        if (!run_solo(p0, seed0, ref_0, solo_d0, solo_a0) ||
            !run_solo(p1, seed1, ref_1, solo_d1, solo_a1)) return false;
    }

    {
        NcEngine eng;
        std::string err;
        if (!eng.load(make_opts(2), err)) {
            std::fprintf(stderr, "FAIL: 2-slot draft-sample load: %s\n", err.c_str());
            return false;
        }
        int t0 = 0, t1 = 0;
        if (!eng.forward_tokens_slot(0, p0.data(), (int)p0.size(), false, nullptr, &t0, err) ||
            !eng.forward_tokens_slot(1, p1.data(), (int)p1.size(), false, nullptr, &t1, err)) return false;
        std::vector<int> got_0 = {t0}, got_1 = {t1};
        std::mt19937_64 rng0(seed0), rng1(seed1);
        uint64_t batch_d0 = 0, batch_a0 = 0, batch_d1 = 0, batch_a1 = 0;
        for (int k = 0; k < steps; ++k) {
            std::vector<NcMtpBatchSlot> batch(2);
            batch[0].slot = 0; batch[0].last_token = t0; batch[0].depth = mtp_depth; batch[0].sp = &sp; batch[0].rng = &rng0;
            batch[1].slot = 1; batch[1].last_token = t1; batch[1].depth = mtp_depth; batch[1].sp = &sp; batch[1].rng = &rng1;
            if (!eng.step_mtp_batch(batch, err)) {
                std::fprintf(stderr, "FAIL: 2-slot draft-sample step %d: %s\n", k, err.c_str());
                return false;
            }
            batch_d0 += (uint64_t)batch[0].drafted; batch_a0 += (uint64_t)batch[0].accepted;
            batch_d1 += (uint64_t)batch[1].drafted; batch_a1 += (uint64_t)batch[1].accepted;
            for (int t : batch[0].out_tokens) {
                if (t < 0 || t >= vocab_size) { std::fprintf(stderr, "FAIL: slot0 invalid token %d\n", t); return false; }
                got_0.push_back(t);
            }
            for (int t : batch[1].out_tokens) {
                if (t < 0 || t >= vocab_size) { std::fprintf(stderr, "FAIL: slot1 invalid token %d\n", t); return false; }
                got_1.push_back(t);
            }
            t0 = batch[0].out_tokens.back();
            t1 = batch[1].out_tokens.back();
        }
        if (got_0 != ref_0 || got_1 != ref_1) {
            std::fprintf(stderr, "FAIL: 2-slot draft-sample tokens differ from 1-slot runs\n");
            return false;
        }
        if (batch_d0 != solo_d0 || batch_a0 != solo_a0 || batch_d1 != solo_d1 || batch_a1 != solo_a1) {
            std::fprintf(stderr, "FAIL: 2-slot draft-sample drafted/accepted differ from solo\n");
            return false;
        }
        // Verify p_min actually dropped some drafts and acceptance sits in [30%, 90%]:
        // unmapped q.ids (m3) collapses acceptance (<10%) and ignored draft_dists (m4) drops it (<25%).
        const uint64_t max_drafts = (uint64_t)(2 * steps * mtp_depth);
        const uint64_t tot_d = batch_d0 + batch_d1;
        const uint64_t tot_a = batch_a0 + batch_a1;
        if (tot_d == 0 || tot_d >= max_drafts) {
            std::fprintf(stderr, "FAIL: draft-sample shortlist expected 0 < drafted < %llu, got %llu\n",
                         (unsigned long long)max_drafts, (unsigned long long)tot_d);
            return false;
        }
        if (tot_a * 10 < tot_d * 3 || tot_a * 10 > tot_d * 9) {
            std::fprintf(stderr, "FAIL: draft-sample shortlist acceptance outside [30%%, 90%%] (accepted=%llu / drafted=%llu)\n",
                         (unsigned long long)tot_a, (unsigned long long)tot_d);
            return false;
        }
        std::printf("  PASS: draft-sample shortlist slot0=%llu/%llu slot1=%llu/%llu (matches 1-slot)\n",
                    (unsigned long long)batch_a0, (unsigned long long)batch_d0,
                    (unsigned long long)batch_a1, (unsigned long long)batch_d1);
    }
    return true;
}

inline bool test_kquant_linear_f32_many_row() {
    std::printf("[nc_batch_test] nc_kquant_linear_f32 many-row parity (Q8_0, M=1..48)...\n");
    constexpr int kMaxM = 48;
    constexpr int kN = 128;
    constexpr int kK = 256;
    constexpr int kNb = kK / 32;

    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_linear_f32): cudaSetDevice(0) failed\n");
        return false;
    }

    uint64_t rng = 0x51A7A88001ULL;
    std::vector<uint16_t> h_A((size_t)kMaxM * (size_t)kK);
    for (size_t i = 0; i < h_A.size(); ++i) {
        h_A[i] = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.5f));
    }

    std::vector<uint8_t> h_W((size_t)kN * (size_t)kNb * 34u, 0);
    for (int r = 0; r < kN; ++r) {
        for (int b = 0; b < kNb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = batch_test_detail::det_weight(rng, 0.5f);
                amax = std::max(amax, std::fabs(vals[k]));
            }
            const float d = amax / 127.0f;
            const uint16_t d_f16 = batch_test_detail::f32_to_f16_bits(d);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* dst = h_W.data() + ((size_t)r * (size_t)kNb + (size_t)b) * 34u;
            dst[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
            dst[1] = static_cast<uint8_t>((d_f16 >> 8) & 0xFFu);
            for (int k = 0; k < 32; ++k) {
                int q = (int)std::lrintf(vals[k] * inv_d);
                q = std::clamp(q, -127, 127);
                dst[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }

    cublasHandle_t cublas = nullptr;
    __nv_bfloat16* d_A = nullptr;
    uint8_t* d_W = nullptr;
    uint8_t* d_act = nullptr;
    __nv_bfloat16* d_deq = nullptr;
    float* d_C = nullptr;
    const size_t act_bytes = (size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(kK);
    const size_t deq_elems = (size_t)2 * ((size_t)kN * (size_t)kK + (size_t)kMaxM * (size_t)kK);

    auto cleanup = [&]() {
        if (d_C) cudaFree(d_C);
        if (d_deq) cudaFree(d_deq);
        if (d_act) cudaFree(d_act);
        if (d_W) cudaFree(d_W);
        if (d_A) cudaFree(d_A);
        if (cublas) cublasDestroy(cublas);
    };

    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
        cudaMalloc(&d_A, h_A.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_W, h_W.size()) != cudaSuccess ||
        cudaMalloc(&d_act, act_bytes) != cudaSuccess ||
        cudaMalloc(&d_deq, deq_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_C, (size_t)kMaxM * (size_t)kN * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_linear_f32): CUDA setup failed\n");
        cleanup();
        return false;
    }

    NcLinearWeight W;
    W.qtype = NcQuantType::Q8_0;
    W.raw = d_W;
    W.N = kN;
    W.K = kK;

    // Row-by-row M=1 reference
    std::vector<float> ref((size_t)kMaxM * (size_t)kN, 0.0f);
    for (int m = 0; m < kMaxM; ++m) {
        nc_kquant_linear_f32(cublas, d_A + (size_t)m * (size_t)kK, nullptr, W,
                             d_C + (size_t)m * (size_t)kN, 1, nullptr, d_act, 0, 0);
    }
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(ref.data(), d_C, ref.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_linear_f32): M=1 reference failed\n");
        cleanup();
        return false;
    }

    const int test_ms[] = {2, 4, 6, 7, 8, 12, 16, 32, 48};
    std::vector<float> got((size_t)kMaxM * (size_t)kN, 0.0f);
    for (int M : test_ms) {
        // Chunked GEMV fallback (deq_scratch == nullptr)
        if (cudaMemset(d_act, 0x5A, act_bytes) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (kquant_linear_f32): cudaMemset M=%d failed\n", M);
            cleanup();
            return false;
        }
        nc_kquant_linear_f32(cublas, d_A, nullptr, W, d_C, M, nullptr, d_act, 0, 0);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(got.data(), d_C, (size_t)M * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (kquant_linear_f32): chunked M=%d failed\n", M);
            cleanup();
            return false;
        }
        float max_diff = 0.0f;
        for (int i = 0; i < M * kN; ++i) {
            max_diff = std::max(max_diff, std::fabs(got[(size_t)i] - ref[(size_t)i]));
        }
        if (!(max_diff <= 1e-4f)) {
            std::fprintf(stderr, "FAIL (kquant_linear_f32): chunked M=%d max_diff=%.6g > 1e-4\n", M, max_diff);
            cleanup();
            return false;
        }

        // Full dequant + cuBLAS path (M > NC_KQUANT_GEMV_MAX_M)
        if (M > NC_KQUANT_GEMV_MAX_M) {
            nc_kquant_linear_f32(cublas, d_A, nullptr, W, d_C, M, d_deq, d_act, 0, deq_elems);
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaMemcpy(got.data(), d_C, (size_t)M * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL (kquant_linear_f32): dequant+cuBLAS M=%d failed\n", M);
                cleanup();
                return false;
            }
            float deq_diff = 0.0f;
            for (int i = 0; i < M * kN; ++i) {
                deq_diff = std::max(deq_diff, std::fabs(got[(size_t)i] - ref[(size_t)i]));
            }
            if (!(deq_diff <= 0.15f)) {
                std::fprintf(stderr, "FAIL (kquant_linear_f32): dequant+cuBLAS M=%d max_diff=%.6g > 0.15\n", M, deq_diff);
                cleanup();
                return false;
            }
        }
    }

    // Two-slice pattern matching step_mtp_batch phase 3: slice 1 (M=8) writes d_act, slice 2 (M=4) follows
    nc_kquant_linear_f32(cublas, d_A, nullptr, W, d_C, 8, nullptr, d_act, 0, 0);
    nc_kquant_linear_f32(cublas, d_A + (size_t)8 * (size_t)kK, nullptr, W, d_C + (size_t)8 * (size_t)kN,
                         4, nullptr, d_act, 0, 0);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(got.data(), d_C, (size_t)12 * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_linear_f32): two-slice call failed\n");
        cleanup();
        return false;
    }
    float slice_diff = 0.0f;
    for (int i = 0; i < 12 * kN; ++i) {
        slice_diff = std::max(slice_diff, std::fabs(got[(size_t)i] - ref[(size_t)i]));
    }
    cleanup();
    if (!(slice_diff <= 1e-4f)) {
        std::fprintf(stderr, "FAIL (kquant_linear_f32): two-slice max_diff=%.6g > 1e-4\n", slice_diff);
        return false;
    }
    std::printf("  PASS: nc_kquant_linear_f32 matches M=1 across M=2..48 and two-slice reuse\n");
    return true;
}
inline bool test_kquant_linear_all_types_m1_16() {
    std::printf("[nc_batch_test] nc_kquant_linear / _f32 all K-quant + F16/F32 parity (M=1..9,12,16, pre-q8, N=1027)...\n");
    constexpr int kMaxM = 16;
    constexpr int kK = 256;

    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_all_types): cudaSetDevice(0) failed\n");
        return false;
    }

    struct TypeSpec {
        NcQuantType qt;
        const char* name;
        size_t blk_bytes;
        int blk_elems;
        int d_off;     // FP16 scale offset inside block (-1 if raw float/half)
        int dmin_off;  // second FP16 scale/min offset (-1 if none)
        bool has_deq;  // supported by launch_dequant_t / cuBLAS path
        bool is_kq;    // uses Q8_1 A_act_img path
        bool run_big_n;
    };
    const TypeSpec specs[] = {
        {NcQuantType::Q4_K, "Q4_K", 144, 256,   0,   2, true,  true,  true},
        {NcQuantType::Q6_K, "Q6_K", 210, 256, 208,  -1, true,  true,  true},
        {NcQuantType::Q5_K, "Q5_K", 176, 256,   0,   2, true,  true,  false},
        {NcQuantType::Q3_K, "Q3_K", 110, 256, 108,  -1, true,  true,  false},
        {NcQuantType::Q8_0, "Q8_0",  34,  32,   0,  -1, true,  true,  true},
        {NcQuantType::Q2_K, "Q2_K",  84, 256,  80,  82, false, true,  false},
        {NcQuantType::Q4_0, "Q4_0",  18,  32,   0,  -1, false, true,  false},
        {NcQuantType::Q4_1, "Q4_1",  20,  32,   0,   2, false, true,  false},
        {NcQuantType::Q5_0, "Q5_0",  22,  32,   0,  -1, false, true,  false},
        {NcQuantType::Q5_1, "Q5_1",  24,  32,   0,   2, false, true,  false},
        {NcQuantType::F16,  "F16",    2,   1,  -1,  -1, true,  false, true},
        {NcQuantType::F32,  "F32",    4,   1,  -1,  -1, true,  false, true},
    };

    uint64_t rng = 0xA7C0DE8801ULL;
    std::vector<uint16_t> h_A((size_t)kMaxM * (size_t)kK);
    for (size_t i = 0; i < h_A.size(); ++i) {
        h_A[i] = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.25f));
    }

    constexpr int kMaxN = 1027;  // >= 1024 (exercises M=1 R=2/WPB=4) and % 4 != 0
    cublasHandle_t cublas = nullptr;
    __nv_bfloat16* d_A = nullptr;
    uint8_t* d_act = nullptr;
    uint8_t* d_act_pre = nullptr;
    __nv_bfloat16* d_deq = nullptr;
    __nv_bfloat16* d_C_bf16 = nullptr;
    float* d_C_f32 = nullptr;
    const size_t act_bytes = (size_t)NC_KQUANT_GEMV_MAX_M * nc_act_img_col_bytes(kK);
    const size_t deq_elems = (size_t)2 * ((size_t)kMaxN * (size_t)kK + (size_t)kMaxM * ((size_t)kK + (size_t)kMaxN));

    auto cleanup = [&]() {
        if (d_C_f32) cudaFree(d_C_f32);
        if (d_C_bf16) cudaFree(d_C_bf16);
        if (d_deq) cudaFree(d_deq);
        if (d_act_pre) cudaFree(d_act_pre);
        if (d_act) cudaFree(d_act);
        if (d_A) cudaFree(d_A);
        if (cublas) cublasDestroy(cublas);
    };

    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
        cudaMalloc(&d_A, h_A.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_act, act_bytes) != cudaSuccess ||
        cudaMalloc(&d_act_pre, act_bytes) != cudaSuccess ||
        cudaMalloc(&d_deq, deq_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_C_bf16, (size_t)kMaxM * (size_t)kMaxN * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_C_f32, (size_t)kMaxM * (size_t)kMaxN * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kquant_all_types): CUDA setup failed\n");
        cleanup();
        return false;
    }

    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = ((uint32_t)h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    std::vector<uint16_t> ref_bf16((size_t)kMaxM * (size_t)kMaxN);
    std::vector<uint16_t> got_bf16((size_t)kMaxM * (size_t)kMaxN);
    std::vector<float> ref_f32((size_t)kMaxM * (size_t)kMaxN);
    std::vector<float> got_f32((size_t)kMaxM * (size_t)kMaxN);

    auto run_case = [&](const TypeSpec& sp, int kN, const int* ms, int n_ms) -> bool {
        const size_t nblks = ((size_t)kN * (size_t)kK) / (size_t)sp.blk_elems;
        std::vector<uint8_t> h_W(nblks * sp.blk_bytes);
        if (sp.qt == NcQuantType::F16) {
            uint16_t* p = reinterpret_cast<uint16_t*>(h_W.data());
            for (size_t i = 0; i < (size_t)kN * (size_t)kK; ++i) {
                p[i] = batch_test_detail::f32_to_f16_bits(batch_test_detail::det_weight(rng, 0.25f));
            }
        } else if (sp.qt == NcQuantType::F32) {
            float* p = reinterpret_cast<float*>(h_W.data());
            for (size_t i = 0; i < (size_t)kN * (size_t)kK; ++i) {
                p[i] = batch_test_detail::det_weight(rng, 0.25f);
            }
        } else {
            for (size_t b = 0; b < nblks; ++b) {
                uint8_t* blk = h_W.data() + b * sp.blk_bytes;
                for (size_t i = 0; i < sp.blk_bytes; ++i) blk[i] = batch_test_detail::det_u8(rng);
                const uint16_t d_bits = batch_test_detail::f32_to_f16_bits(0.01f + std::fabs(batch_test_detail::det_weight(rng, 0.04f)));
                blk[sp.d_off]     = (uint8_t)(d_bits & 0xFFu);
                blk[sp.d_off + 1] = (uint8_t)((d_bits >> 8) & 0xFFu);
                if (sp.dmin_off >= 0) {
                    const uint16_t m_bits = batch_test_detail::f32_to_f16_bits(0.005f + std::fabs(batch_test_detail::det_weight(rng, 0.03f)));
                    blk[sp.dmin_off]     = (uint8_t)(m_bits & 0xFFu);
                    blk[sp.dmin_off + 1] = (uint8_t)((m_bits >> 8) & 0xFFu);
                }
            }
        }

        uint8_t* d_W = nullptr;
        if (cudaMalloc(&d_W, h_W.size()) != cudaSuccess ||
            cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_W) cudaFree(d_W);
            std::fprintf(stderr, "FAIL (kquant_all_types): weight upload failed for %s N=%d\n", sp.name, kN);
            return false;
        }

        NcLinearWeight W;
        W.qtype = sp.qt;
        W.raw = d_W;
        W.N = kN;
        W.K = kK;

        // Row-by-row M=1 references (both BF16 and F32 outputs)
        for (int m = 0; m < kMaxM; ++m) {
            nc_kquant_linear(cublas, d_A + (size_t)m * (size_t)kK, nullptr, W,
                             d_C_bf16 + (size_t)m * (size_t)kN, 1, nullptr, d_act, 0, 0);
            nc_kquant_linear_f32(cublas, d_A + (size_t)m * (size_t)kK, nullptr, W,
                                 d_C_f32 + (size_t)m * (size_t)kN, 1, nullptr, d_act, 0, 0);
        }
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(ref_bf16.data(), d_C_bf16, (size_t)kMaxM * (size_t)kN * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(ref_f32.data(), d_C_f32, (size_t)kMaxM * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaFree(d_W);
            std::fprintf(stderr, "FAIL (kquant_all_types): M=1 reference failed for %s N=%d\n", sp.name, kN);
            return false;
        }

        for (int mi = 0; mi < n_ms; ++mi) {
            const int M = ms[mi];
            // 1. Direct GEMV (M <= NC_KQUANT_GEMV_MAX_M) or chunked GEMV fallback (deq_scratch = nullptr)
            if (cudaMemset(d_act, 0x5A, act_bytes) != cudaSuccess ||
                cudaMemset(d_C_bf16, 0xA5, (size_t)M * (size_t)kN * sizeof(uint16_t)) != cudaSuccess ||
                cudaMemset(d_C_f32, 0xA5, (size_t)M * (size_t)kN * sizeof(float)) != cudaSuccess) {
                cudaFree(d_W);
                return false;
            }
            nc_kquant_linear(cublas, d_A, nullptr, W, d_C_bf16, M, nullptr, d_act, 0, 0);
            nc_kquant_linear_f32(cublas, d_A, nullptr, W, d_C_f32, M, nullptr, d_act, 0, 0);
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaMemcpy(got_bf16.data(), d_C_bf16, (size_t)M * (size_t)kN * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(got_f32.data(), d_C_f32, (size_t)M * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaFree(d_W);
                std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d gemv failed\n", sp.name, kN, M);
                return false;
            }
            for (int i = 0; i < M * kN; ++i) {
                if (got_bf16[(size_t)i] != ref_bf16[(size_t)i] ||
                    std::memcmp(&got_f32[(size_t)i], &ref_f32[(size_t)i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d idx=%d diverged from M=1\n", sp.name, kN, M, i);
                    cudaFree(d_W);
                    return false;
                }
            }

            // 2. Non-null pre-quantized A_act_img path for M <= NC_KQUANT_GEMV_MAX_M (poison d_act so it cannot be used)
            if (sp.is_kq && M <= NC_KQUANT_GEMV_MAX_M) {
                nc_quant_bf16_to_act_img(d_A, d_act_pre, M, kK, 0);
                if (cudaMemset(d_act, 0x5A, act_bytes) != cudaSuccess ||
                    cudaMemset(d_C_bf16, 0xA5, (size_t)M * (size_t)kN * sizeof(uint16_t)) != cudaSuccess ||
                    cudaMemset(d_C_f32, 0xA5, (size_t)M * (size_t)kN * sizeof(float)) != cudaSuccess) {
                    cudaFree(d_W);
                    return false;
                }
                nc_kquant_linear(cublas, d_A, d_act_pre, W, d_C_bf16, M, d_deq, d_act, 0, deq_elems);
                nc_kquant_linear_f32(cublas, d_A, d_act_pre, W, d_C_f32, M, d_deq, d_act, 0, deq_elems);
                if (cudaDeviceSynchronize() != cudaSuccess ||
                    cudaMemcpy(got_bf16.data(), d_C_bf16, (size_t)M * (size_t)kN * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(got_f32.data(), d_C_f32, (size_t)M * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaFree(d_W);
                    std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d pre-q8 failed\n", sp.name, kN, M);
                    return false;
                }
                for (int i = 0; i < M * kN; ++i) {
                    if (got_bf16[(size_t)i] != ref_bf16[(size_t)i] ||
                        std::memcmp(&got_f32[(size_t)i], &ref_f32[(size_t)i], sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d pre-q8 diverged at idx=%d\n", sp.name, kN, M, i);
                        cudaFree(d_W);
                        return false;
                    }
                }
            }

            // 3. With deq_scratch supplied (A_act_img = nullptr): M <= NC_KQUANT_GEMV_MAX_M stays bit-exact;
            //    M > NC_KQUANT_GEMV_MAX_M exercises dequant + cuBLAS on supported types.
            if (sp.has_deq) {
                if (cudaMemset(d_act, 0x5A, act_bytes) != cudaSuccess) {
                    cudaFree(d_W);
                    return false;
                }
                nc_kquant_linear(cublas, d_A, nullptr, W, d_C_bf16, M, d_deq, d_act, 0, deq_elems);
                nc_kquant_linear_f32(cublas, d_A, nullptr, W, d_C_f32, M, d_deq, d_act, 0, deq_elems);
                if (cudaDeviceSynchronize() != cudaSuccess ||
                    cudaMemcpy(got_bf16.data(), d_C_bf16, (size_t)M * (size_t)kN * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(got_f32.data(), d_C_f32, (size_t)M * (size_t)kN * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaFree(d_W);
                    std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d deq path failed\n", sp.name, kN, M);
                    return false;
                }
                if (M <= NC_KQUANT_GEMV_MAX_M) {
                    for (int i = 0; i < M * kN; ++i) {
                        if (got_bf16[(size_t)i] != ref_bf16[(size_t)i] ||
                            std::memcmp(&got_f32[(size_t)i], &ref_f32[(size_t)i], sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d M=%d deq_scratch diverged at idx=%d\n",
                                         sp.name, kN, M, i);
                            cudaFree(d_W);
                            return false;
                        }
                    }
                } else {
                    float max_f32 = 0.0f, max_bf16 = 0.0f;
                    for (int i = 0; i < M * kN; ++i) {
                        max_f32  = std::max(max_f32,  std::fabs(got_f32[(size_t)i] - ref_f32[(size_t)i]));
                        max_bf16 = std::max(max_bf16, std::fabs(bf16_to_f32(got_bf16[(size_t)i]) - bf16_to_f32(ref_bf16[(size_t)i])));
                    }
                    const float ref_max = *std::max_element(ref_f32.begin(), ref_f32.begin() + (size_t)M * (size_t)kN,
                                                            [](float a, float b) { return std::fabs(a) < std::fabs(b); });
                    const float tol = std::max(0.25f, 0.05f * std::fabs(ref_max));
                    if (!(max_f32 <= tol) || !(max_bf16 <= tol * 1.5f)) {
                        std::fprintf(stderr, "FAIL (kquant_all_types): %s N=%d cuBLAS M=%d max_f32=%.6g max_bf16=%.6g tol=%.6g\n",
                                     sp.name, kN, M, max_f32, max_bf16, tol);
                        cudaFree(d_W);
                        return false;
                    }
                }
            }
        }
        cudaFree(d_W);
        return true;
    };

    const int small_ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16};
    const int big_ms[]   = {1, 6, 7, 8, 9};
    for (const auto& sp : specs) {
        if (!run_case(sp, 128, small_ms, (int)(sizeof(small_ms) / sizeof(small_ms[0])))) {
            cleanup();
            return false;
        }
        if (sp.run_big_n && !run_case(sp, kMaxN, big_ms, (int)(sizeof(big_ms) / sizeof(big_ms[0])))) {
            cleanup();
            return false;
        }
    }

    cleanup();
    std::printf("  PASS: all 10 K-quant + F16/F32 types match M=1 (N=128 & N=%d, pre-q8, bit-exact for M<=%d)\n",
                kMaxN, NC_KQUANT_GEMV_MAX_M);
    return true;
}

inline bool test_tq2_t_experts_parity() {
    std::printf("[nc_batch_test] TQ2_T expert kernels old-vs-new parity (rem=0..3, multi-tile w2, direct_gather=0/1, exact w2)...\n");
    const int grp_sizes[] = {1, 2, 3, 8, 9, 16};
    constexpr int kNumGroups = 6;
    int total_tasks = 0;
    for (int sz : grp_sizes) total_tasks += sz;

    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (tq2_t_parity): cudaSetDevice(0) failed\n");
        return false;
    }

    struct TqGeom {
        int L, I;
        bool had_w1, had_w2, use_signs, pre_quant, unique_tok;
    };
    const TqGeom geoms[] = {
        { 768,  256, true,  true,  false, false, false}, // rem=2 packed tail, multi-task atomicAdd
        { 512, 1280, false, false, false, false, true }, // rem=0, multi-tile w2 (I>1024), had=false, exact w2 memcmp
        { 640,  384, true,  true,  true,  false, true }, // rem=1, explicit signs, exact w2 memcmp
        { 896,  256, true,  true,  false, true,  true }, // rem=3, latent_in==nullptr pre-quantized, exact w2 memcmp
        {1024, 1536, true,  true,  false, false, false}, // L>896 (direct_gather=false, use_smem=false), multi-tile w2
    };

    auto check_inter_close = [](const uint8_t* ref, const uint8_t* got,
                                int n_tasks, int K, size_t cs, size_t dsz,
                                int& max_q_diff, double& mean_q_diff, float& max_d_rel) -> bool {
        max_q_diff = 0;
        max_d_rel = 0.0f;
        long long n_d = 0, n_d_off = 0;
        int64_t sum_q_diff = 0;
        const int n_qblk = K >> 5;
        for (int t = 0; t < n_tasks; ++t) {
            const uint8_t* r = ref + (size_t)t * cs;
            const uint8_t* g = got + (size_t)t * cs;
            const int8_t* rq = reinterpret_cast<const int8_t*>(r);
            const int8_t* gq = reinterpret_cast<const int8_t*>(g);
            for (int k = 0; k < K; ++k) {
                const int d = std::abs((int)gq[k] - (int)rq[k]);
                if (d > max_q_diff) max_q_diff = d;
                sum_q_diff += d;
            }
            const float* rd = reinterpret_cast<const float*>(r + K);
            const float* gd = reinterpret_cast<const float*>(g + K);
            const float* gs = reinterpret_cast<const float*>(g + K + dsz);
            for (int b = 0; b < n_qblk; ++b) {
                if (!std::isfinite(gd[b]) || !std::isfinite(gs[b])) return false;
                const float dr = std::fabs(gd[b] - rd[b]) / (1e-4f + std::fabs(rd[b]));
                if (dr > max_d_rel) max_d_rel = dr;
                ++n_d;
                if (dr > 1e-5f) ++n_d_off;
            }
        }
        mean_q_diff = (double)sum_q_diff / (double)((size_t)n_tasks * (size_t)K);
        // clamped-ReLU2 rounds to BF16 before and after squaring: one flipped rounding moves a scale by up to 1/48 and shifts q by up to 3.
        // Such flips are rare (0.14% of the blocks measured); a real error shifts most blocks.
        return (max_q_diff <= 3) && (mean_q_diff <= 0.001) && (max_d_rel <= 2.1e-2f) && (n_d_off * 200 <= n_d);
    };

    auto check_acc_close = [](const float* ref, const float* got, size_t n,
                              float& max_abs, double& rel_rms) -> bool {
        max_abs = 0.0f;
        double num = 0.0, den = 0.0;
        float max_ref = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i])) return false;
            const float diff = std::fabs(got[i] - ref[i]);
            if (diff > max_abs) max_abs = diff;
            if (std::fabs(ref[i]) > max_ref) max_ref = std::fabs(ref[i]);
            num += (double)diff * (double)diff;
            den += (double)ref[i] * (double)ref[i];
        }
        rel_rms = std::sqrt(num / std::max(den, 1e-12));
        return (max_abs <= 1e-2f + 2e-3f * max_ref) && (rel_rms <= 2e-3);
    };

    uint64_t rng = 0x70277027A11ULL;
    for (const auto& gm : geoms) {
        const int kL = gm.L;
        const int kI = gm.I;
        const int kTokens = gm.unique_tok ? total_tasks : 16;

        std::vector<uint16_t> h_lat((size_t)kTokens * (size_t)kL);
        for (auto& v : h_lat) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.5f));

        const size_t w1_bytes = (size_t)kI * (size_t)(kL >> 7) * 34u;
        const size_t w2_bytes = (size_t)kL * (size_t)(kI >> 7) * 34u;
        std::vector<uint8_t> h_w1((size_t)kNumGroups * w1_bytes), h_w2((size_t)kNumGroups * w2_bytes);
        auto fill_tq = [&](std::vector<uint8_t>& buf) {
            for (size_t b = 0; b < buf.size() / 34u; ++b) {
                uint8_t* p = buf.data() + b * 34u;
                const uint16_t dh = batch_test_detail::f32_to_f16_bits(0.02f + std::fabs(batch_test_detail::det_weight(rng, 0.08f)));
                p[0] = (uint8_t)(dh & 0xFFu);
                p[1] = (uint8_t)((dh >> 8) & 0xFFu);
                for (int k = 2; k < 34; ++k) p[k] = batch_test_detail::det_u8(rng);
            }
        };
        fill_tq(h_w1);
        fill_tq(h_w2);

        std::vector<float> h_s1((size_t)kL, 1.0f), h_s2((size_t)kI, 1.0f);
        for (int i = 0; i < kL; ++i) h_s1[(size_t)i] = (batch_test_detail::det_u8(rng) & 1u) ? 1.0f : -1.0f;
        for (int i = 0; i < kI; ++i) h_s2[(size_t)i] = (batch_test_detail::det_u8(rng) & 1u) ? 1.0f : -1.0f;

        std::vector<int32_t> h_tok_ids((size_t)total_tasks);
        std::vector<float> h_weights((size_t)total_tasks);
        int off = 0;
        for (int g = 0; g < kNumGroups; ++g) {
            for (int j = 0; j < grp_sizes[g]; ++j) {
                h_tok_ids[(size_t)(off + j)] = gm.unique_tok ? (off + j) : ((j + g * 3) % kTokens);
                h_weights[(size_t)(off + j)] = 0.05f + 0.03f * (float)((g + j) % 7);
            }
            off += grp_sizes[g];
        }

        const size_t l_cs = nc_act_img_col_bytes(kL), i_cs = nc_act_img_col_bytes(kI);
        __nv_bfloat16* d_lat = nullptr;
        uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr;
        uint8_t *d_inter_ref = nullptr, *d_inter_bat = nullptr, *d_inter_grp = nullptr;
        float *d_acc_ref = nullptr, *d_acc_bat = nullptr, *d_acc_grp = nullptr, *d_wts = nullptr;
        float *d_s1 = nullptr, *d_s2 = nullptr;
        const uint8_t **d_w1_ptrs = nullptr, **d_w2_ptrs = nullptr;
        int32_t* d_tok_ids = nullptr;
        GpuExpertGroup* d_groups = nullptr;

        auto cleanup = [&]() {
            cudaFree(d_groups); cudaFree(d_wts); cudaFree(d_tok_ids);
            cudaFree(d_s2); cudaFree(d_s1);
            cudaFree(d_w2_ptrs); cudaFree(d_w1_ptrs);
            cudaFree(d_acc_grp); cudaFree(d_acc_bat); cudaFree(d_acc_ref);
            cudaFree(d_inter_grp); cudaFree(d_inter_bat); cudaFree(d_inter_ref);
            cudaFree(d_glat_q8); cudaFree(d_lat_q8); cudaFree(d_w2); cudaFree(d_w1); cudaFree(d_lat);
        };

        if (cudaMalloc(&d_lat, h_lat.size() * 2) != cudaSuccess ||
            cudaMalloc(&d_w1, h_w1.size()) != cudaSuccess || cudaMalloc(&d_w2, h_w2.size()) != cudaSuccess ||
            cudaMalloc(&d_lat_q8, (size_t)kTokens * l_cs) != cudaSuccess ||
            cudaMalloc(&d_glat_q8, (size_t)total_tasks * l_cs) != cudaSuccess ||
            cudaMalloc(&d_inter_ref, (size_t)total_tasks * i_cs) != cudaSuccess ||
            cudaMalloc(&d_inter_bat, (size_t)total_tasks * i_cs) != cudaSuccess ||
            cudaMalloc(&d_inter_grp, (size_t)total_tasks * i_cs) != cudaSuccess ||
            cudaMalloc(&d_acc_ref, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMalloc(&d_acc_bat, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMalloc(&d_acc_grp, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMalloc(&d_w1_ptrs, (size_t)total_tasks * sizeof(void*)) != cudaSuccess ||
            cudaMalloc(&d_w2_ptrs, (size_t)total_tasks * sizeof(void*)) != cudaSuccess ||
            cudaMalloc(&d_tok_ids, (size_t)total_tasks * 4) != cudaSuccess ||
            cudaMalloc(&d_wts, (size_t)total_tasks * 4) != cudaSuccess ||
            cudaMalloc(&d_groups, (size_t)kNumGroups * sizeof(GpuExpertGroup)) != cudaSuccess ||
            (gm.use_signs && (cudaMalloc(&d_s1, (size_t)kL * 4) != cudaSuccess ||
                              cudaMalloc(&d_s2, (size_t)kI * 4) != cudaSuccess))) {
            std::fprintf(stderr, "FAIL (tq2_t_parity): CUDA alloc failed for (%d,%d)\n", kL, kI);
            cleanup();
            return false;
        }

        std::vector<const uint8_t*> h_w1_ptrs((size_t)total_tasks), h_w2_ptrs((size_t)total_tasks);
        std::vector<GpuExpertGroup> h_groups((size_t)kNumGroups);
        off = 0;
        for (int g = 0; g < kNumGroups; ++g) {
            const uint8_t* pw1 = d_w1 + (size_t)g * w1_bytes;
            const uint8_t* pw2 = d_w2 + (size_t)g * w2_bytes;
            h_groups[(size_t)g] = GpuExpertGroup{};
            h_groups[(size_t)g].w1_packed = pw1;
            h_groups[(size_t)g].w2_packed = pw2;
            h_groups[(size_t)g].tok_offset = off;
            h_groups[(size_t)g].count = grp_sizes[g];
            for (int j = 0; j < grp_sizes[g]; ++j) {
                h_w1_ptrs[(size_t)(off + j)] = pw1;
                h_w2_ptrs[(size_t)(off + j)] = pw2;
            }
            off += grp_sizes[g];
        }

        if (cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), h_w1_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w2_ptrs, h_w2_ptrs.data(), h_w2_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_tok_ids, h_tok_ids.data(), h_tok_ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_wts, h_weights.data(), h_weights.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_groups, h_groups.data(), h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice) != cudaSuccess ||
            (gm.use_signs && (cudaMemcpy(d_s1, h_s1.data(), (size_t)kL * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                              cudaMemcpy(d_s2, h_s2.data(), (size_t)kI * 4, cudaMemcpyHostToDevice) != cudaSuccess)) ||
            cudaMemset(d_acc_ref, 0, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMemset(d_acc_bat, 0, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMemset(d_acc_grp, 0, (size_t)kTokens * kL * 4) != cudaSuccess ||
            cudaMemset(d_inter_ref, 0x5A, (size_t)total_tasks * i_cs) != cudaSuccess ||
            cudaMemset(d_inter_bat, 0x5A, (size_t)total_tasks * i_cs) != cudaSuccess ||
            cudaMemset(d_inter_grp, 0x5A, (size_t)total_tasks * i_cs) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (tq2_t_parity): H2D setup failed for (%d,%d)\n", kL, kI);
            cleanup();
            return false;
        }

        const float clamp_scale = 8.0f;
        const __nv_bfloat16* lat_arg = d_lat;
        if (gm.pre_quant) {
            nc_tq_quant_bf16_to_act_img(d_lat, d_lat_q8, kTokens, kL, gm.had_w1, d_s1, 0);
            lat_arg = nullptr;
        }
        nc_tq_experts_gpu_batched_ref(lat_arg, kTokens, d_w1_ptrs, d_w2_ptrs, d_tok_ids, d_wts,
                                      d_lat_q8, d_inter_ref, d_acc_ref,
                                      total_tasks, kL, kI, clamp_scale, gm.had_w1, d_s1, gm.had_w2, d_s2, 0);
        nc_tq_experts_gpu_batched(lat_arg, kTokens, d_w1_ptrs, d_w2_ptrs, d_tok_ids, d_wts,
                                  d_lat_q8, d_inter_bat, d_acc_bat,
                                  total_tasks, kL, kI, clamp_scale, gm.had_w1, d_s1, gm.had_w2, d_s2, 0);
        nc_tq_experts_gpu_grouped(lat_arg, kTokens, d_groups, kNumGroups, total_tasks, d_tok_ids, d_wts,
                                  d_lat_q8, d_glat_q8, d_inter_grp, d_acc_grp,
                                  kL, kI, clamp_scale, gm.had_w1, d_s1, gm.had_w2, d_s2, 0);

        std::vector<uint8_t> h_inter_ref((size_t)total_tasks * i_cs), h_inter_bat((size_t)total_tasks * i_cs), h_inter_grp((size_t)total_tasks * i_cs);
        std::vector<float> h_acc_ref((size_t)kTokens * kL), h_acc_bat((size_t)kTokens * kL), h_acc_grp((size_t)kTokens * kL);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_inter_ref.data(), d_inter_ref, h_inter_ref.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_inter_bat.data(), d_inter_bat, h_inter_bat.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_inter_grp.data(), d_inter_grp, h_inter_grp.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_acc_ref.data(), d_acc_ref, h_acc_ref.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_acc_bat.data(), d_acc_bat, h_acc_bat.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_acc_grp.data(), d_acc_grp, h_acc_grp.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (tq2_t_parity): sync/D2H failed for (%d,%d)\n", kL, kI);
            cleanup();
            return false;
        }

        if (std::memcmp(h_inter_ref.data(), h_inter_bat.data(), h_inter_ref.size()) != 0) {
            std::fprintf(stderr, "FAIL (tq2_t_parity): batched w1 inter_act_img differs from ref for (%d,%d)\n", kL, kI);
            cleanup();
            return false;
        }
        {
            int mq = 0; double meanq = 0.0; float mdr = 0.0f;
            if (!check_inter_close(h_inter_ref.data(), h_inter_grp.data(), total_tasks, kI, i_cs, nc_act_img_dsz(kI), mq, meanq, mdr)) {
                std::fprintf(stderr, "FAIL (tq2_t_parity): grouped w1 inter_act_img mismatch for (%d,%d) max_q=%d mean_q=%.4f max_d_rel=%.4g\n",
                             kL, kI, mq, meanq, mdr);
                cleanup();
                return false;
            }
        }

        if (gm.unique_tok) {
            if (std::memcmp(h_acc_ref.data(), h_acc_bat.data(), h_acc_ref.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL (tq2_t_parity): exact 1-task-per-token batched w2 differs for (%d,%d)\n", kL, kI);
                cleanup();
                return false;
            }
        } else {
            float max_bat_diff = 0.0f;
            for (size_t i = 0; i < h_acc_ref.size(); ++i) {
                if (!std::isfinite(h_acc_bat[i])) {
                    std::fprintf(stderr, "FAIL (tq2_t_parity): non-finite batched w2 at (%d,%d) idx=%zu\n", kL, kI, i);
                    cleanup();
                    return false;
                }
                max_bat_diff = std::max(max_bat_diff, std::fabs(h_acc_bat[i] - h_acc_ref[i]));
            }
            if (!(max_bat_diff <= 1e-4f)) {
                std::fprintf(stderr, "FAIL (tq2_t_parity): (%d,%d) batched w2 max_diff=%.6g > 1e-4\n", kL, kI, max_bat_diff);
                cleanup();
                return false;
            }
        }
        {
            float max_grp_abs = 0.0f; double grp_rel_rms = 0.0;
            if (!check_acc_close(h_acc_ref.data(), h_acc_grp.data(), h_acc_ref.size(), max_grp_abs, grp_rel_rms)) {
                std::fprintf(stderr, "FAIL (tq2_t_parity): (%d,%d) grouped w2 mismatch max_abs=%.6g rel_rms=%.6g\n",
                             kL, kI, max_grp_abs, grp_rel_rms);
                cleanup();
                return false;
            }
        }
        cleanup();
    }

    // ---- Mixed group-size grouped-prefill parity & negative checks ----
    {
        const int mix_sizes[] = {1, 2, 7, 0, 8, 9, 15, 16, 17, 20, 31, 32, 33, 64, 150};
        constexpr int kMixGroups = (int)(sizeof(mix_sizes) / sizeof(mix_sizes[0]));
        int mix_tasks = 0;
        for (int sz : mix_sizes) mix_tasks += sz;

        struct MixCase { int L, I; bool use_signs, had; };
        const MixCase cases[] = {
            {768, 4096, false, true},
            {768, 4096, true,  true},
            {640,  384, false, true},
            {256,  512, false, true},
            {256,  512, true,  true},
            {256,  512, false, false},
        };

        for (const auto& mc : cases) {
            const int kL = mc.L, kI = mc.I;
            const int kTokens = 160;
            std::vector<uint16_t> h_lat((size_t)kTokens * (size_t)kL);
            for (auto& v : h_lat) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.5f));

            const size_t w1_bytes = (size_t)kI * (size_t)(kL >> 7) * 34u;
            const size_t w2_bytes = (size_t)kL * (size_t)(kI >> 7) * 34u;
            std::vector<uint8_t> h_w1((size_t)kMixGroups * w1_bytes), h_w2((size_t)kMixGroups * w2_bytes);
            auto fill_tq_mix = [&](std::vector<uint8_t>& buf) {
                for (size_t b = 0; b < buf.size() / 34u; ++b) {
                    uint8_t* p = buf.data() + b * 34u;
                    const uint16_t dh = batch_test_detail::f32_to_f16_bits(0.02f + std::fabs(batch_test_detail::det_weight(rng, 0.08f)));
                    p[0] = (uint8_t)(dh & 0xFFu);
                    p[1] = (uint8_t)((dh >> 8) & 0xFFu);
                    for (int k = 2; k < 34; ++k) p[k] = batch_test_detail::det_u8(rng);
                }
            };
            fill_tq_mix(h_w1);
            fill_tq_mix(h_w2);

            std::vector<float> h_s1((size_t)kL, 1.0f), h_s2((size_t)kI, 1.0f);
            for (int i = 0; i < kL; ++i) h_s1[(size_t)i] = (batch_test_detail::det_u8(rng) & 1u) ? 1.0f : -1.0f;
            for (int i = 0; i < kI; ++i) h_s2[(size_t)i] = (batch_test_detail::det_u8(rng) & 1u) ? 1.0f : -1.0f;

            std::vector<int32_t> h_tok_ids((size_t)mix_tasks);
            std::vector<float> h_wts((size_t)mix_tasks);
            int off = 0;
            for (int g = 0; g < kMixGroups; ++g) {
                for (int j = 0; j < mix_sizes[g]; ++j) {
                    h_tok_ids[(size_t)(off + j)] = (j + g * 11) % kTokens;
                    h_wts[(size_t)(off + j)] = 0.05f + 0.017f * (float)((off + j) % 19);
                }
                off += mix_sizes[g];
            }

            const size_t l_cs = nc_act_img_col_bytes(kL), i_cs = nc_act_img_col_bytes(kI);
            __nv_bfloat16* d_lat = nullptr;
            uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr;
            uint8_t *d_inter_ref = nullptr, *d_inter_new = nullptr;
            float *d_acc_ref = nullptr, *d_acc_new = nullptr, *d_wts = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
            int32_t* d_tok_ids = nullptr;
            GpuExpertGroup* d_groups = nullptr;

            auto cleanup_mix = [&]() {
                cudaFree(d_groups); cudaFree(d_wts); cudaFree(d_tok_ids);
                cudaFree(d_s2); cudaFree(d_s1);
                cudaFree(d_acc_new); cudaFree(d_acc_ref);
                cudaFree(d_inter_new); cudaFree(d_inter_ref);
                cudaFree(d_glat_q8); cudaFree(d_lat_q8); cudaFree(d_w2); cudaFree(d_w1); cudaFree(d_lat);
            };

            if (cudaMalloc(&d_lat, h_lat.size() * 2) != cudaSuccess ||
                cudaMalloc(&d_w1, h_w1.size()) != cudaSuccess || cudaMalloc(&d_w2, h_w2.size()) != cudaSuccess ||
                cudaMalloc(&d_lat_q8, (size_t)kTokens * l_cs) != cudaSuccess ||
                cudaMalloc(&d_glat_q8, (size_t)mix_tasks * l_cs) != cudaSuccess ||
                cudaMalloc(&d_inter_ref, (size_t)mix_tasks * i_cs) != cudaSuccess ||
                cudaMalloc(&d_inter_new, (size_t)mix_tasks * i_cs) != cudaSuccess ||
                cudaMalloc(&d_acc_ref, (size_t)kTokens * kL * 4) != cudaSuccess ||
                cudaMalloc(&d_acc_new, (size_t)kTokens * kL * 4) != cudaSuccess ||
                cudaMalloc(&d_tok_ids, (size_t)mix_tasks * 4) != cudaSuccess ||
                cudaMalloc(&d_wts, (size_t)mix_tasks * 4) != cudaSuccess ||
                cudaMalloc(&d_groups, (size_t)kMixGroups * sizeof(GpuExpertGroup)) != cudaSuccess ||
                (mc.use_signs && (cudaMalloc(&d_s1, (size_t)kL * 4) != cudaSuccess ||
                                  cudaMalloc(&d_s2, (size_t)kI * 4) != cudaSuccess))) {
                std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): CUDA alloc failed for (%d,%d)\n", kL, kI);
                cleanup_mix();
                return false;
            }

            std::vector<GpuExpertGroup> h_groups((size_t)kMixGroups);
            off = 0;
            for (int g = 0; g < kMixGroups; ++g) {
                h_groups[(size_t)g] = GpuExpertGroup{};
                h_groups[(size_t)g].w1_packed  = d_w1 + (size_t)g * w1_bytes;
                h_groups[(size_t)g].w2_packed  = d_w2 + (size_t)g * w2_bytes;
                h_groups[(size_t)g].tok_offset = off;
                h_groups[(size_t)g].count      = mix_sizes[g];
                off += mix_sizes[g];
            }
            // Sort by group size descending (matches nc_engine.cu), leaving tok_offset out of order.
            std::sort(h_groups.begin(), h_groups.end(),
                      [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });

            if (cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_tok_ids, h_tok_ids.data(), h_tok_ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_groups, h_groups.data(), h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice) != cudaSuccess ||
                (mc.use_signs && (cudaMemcpy(d_s1, h_s1.data(), (size_t)kL * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                                  cudaMemcpy(d_s2, h_s2.data(), (size_t)kI * 4, cudaMemcpyHostToDevice) != cudaSuccess)) ||
                cudaMemset(d_lat_q8, 0xA5, (size_t)kTokens * l_cs) != cudaSuccess ||
                cudaMemset(d_glat_q8, 0xA5, (size_t)mix_tasks * l_cs) != cudaSuccess ||
                cudaMemset(d_inter_ref, 0x5A, (size_t)mix_tasks * i_cs) != cudaSuccess ||
                cudaMemset(d_inter_new, 0x5A, (size_t)mix_tasks * i_cs) != cudaSuccess ||
                cudaMemset(d_acc_ref, 0, (size_t)kTokens * kL * 4) != cudaSuccess ||
                cudaMemset(d_acc_new, 0, (size_t)kTokens * kL * 4) != cudaSuccess) {
                std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): H2D/poison failed for (%d,%d)\n", kL, kI);
                cleanup_mix();
                return false;
            }

            const float clamp_scale = 8.0f;
            nc_tq_experts_gpu_grouped_ref(d_lat, kTokens, d_groups, kMixGroups, mix_tasks, d_tok_ids, d_wts,
                                          d_lat_q8, d_glat_q8, d_inter_ref, d_acc_ref,
                                          kL, kI, clamp_scale, mc.had, d_s1, mc.had, d_s2, 0);
            cudaMemset(d_lat_q8, 0xA5, (size_t)kTokens * l_cs);
            cudaMemset(d_glat_q8, 0xA5, (size_t)mix_tasks * l_cs);
            nc_tq_experts_gpu_grouped(d_lat, kTokens, d_groups, kMixGroups, mix_tasks, d_tok_ids, d_wts,
                                      d_lat_q8, d_glat_q8, d_inter_new, d_acc_new,
                                      kL, kI, clamp_scale, mc.had, d_s1, mc.had, d_s2, 0);

            std::vector<uint8_t> h_inter_ref((size_t)mix_tasks * i_cs), h_inter_new((size_t)mix_tasks * i_cs);
            std::vector<float> h_acc_ref((size_t)kTokens * kL), h_acc_new((size_t)kTokens * kL);
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaMemcpy(h_inter_ref.data(), d_inter_ref, h_inter_ref.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_inter_new.data(), d_inter_new, h_inter_new.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_acc_ref.data(), d_acc_ref, h_acc_ref.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_acc_new.data(), d_acc_new, h_acc_new.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): D2H failed for (%d,%d)\n", kL, kI);
                cleanup_mix();
                return false;
            }

            int mq = 0; double meanq = 0.0; float mdr = 0.0f;
            if (!check_inter_close(h_inter_ref.data(), h_inter_new.data(), mix_tasks, kI, i_cs, nc_act_img_dsz(kI), mq, meanq, mdr)) {
                std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): w1 mismatch (%d,%d,signs=%d,had=%d) max_q=%d mean_q=%.4f max_d_rel=%.4g\n",
                             kL, kI, (int)mc.use_signs, (int)mc.had, mq, meanq, mdr);
                cleanup_mix();
                return false;
            }
            float mabs = 0.0f; double rrms = 0.0;
            if (!check_acc_close(h_acc_ref.data(), h_acc_new.data(), h_acc_ref.size(), mabs, rrms)) {
                std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): w2 mismatch (%d,%d,signs=%d,had=%d) max_abs=%.6g rel_rms=%.6g\n",
                             kL, kI, (int)mc.use_signs, (int)mc.had, mabs, rrms);
                cleanup_mix();
                return false;
            }

            // Negative sensitivity checks on small shape: wrong token, weight, scale, or group border must fail.
            if (kL == 256 && kI == 512 && !mc.use_signs && mc.had) {
                auto expect_fail = [&](const char* what) -> bool {
                    cudaMemset(d_inter_new, 0x5A, (size_t)mix_tasks * i_cs);
                    cudaMemset(d_acc_new, 0, (size_t)kTokens * kL * 4);
                    nc_tq_experts_gpu_grouped(d_lat, kTokens, d_groups, kMixGroups, mix_tasks, d_tok_ids, d_wts,
                                              d_lat_q8, d_glat_q8, d_inter_new, d_acc_new,
                                              kL, kI, clamp_scale, mc.had, d_s1, mc.had, d_s2, 0);
                    cudaDeviceSynchronize();
                    cudaMemcpy(h_acc_new.data(), d_acc_new, h_acc_new.size() * 4, cudaMemcpyDeviceToHost);
                    float fa = 0.0f; double fr = 0.0;
                    if (check_acc_close(h_acc_ref.data(), h_acc_new.data(), h_acc_ref.size(), fa, fr)) {
                        std::fprintf(stderr, "FAIL (tq2_t_grouped_mix): %s mutation was NOT detected!\n", what);
                        return false;
                    }
                    return true;
                };
                // 1) wrong token (inside a group of >= 25 tokens so the 4-block IMMA path is exercised)
                std::vector<int32_t> bad_tok = h_tok_ids;
                const int big_idx = h_groups[0].tok_offset + 25;
                bad_tok[(size_t)big_idx] = (bad_tok[(size_t)big_idx] + 1) % kTokens;
                cudaMemcpy(d_tok_ids, bad_tok.data(), bad_tok.size() * 4, cudaMemcpyHostToDevice);
                if (!expect_fail("wrong-token")) { cleanup_mix(); return false; }
                cudaMemcpy(d_tok_ids, h_tok_ids.data(), h_tok_ids.size() * 4, cudaMemcpyHostToDevice);
                // 2) wrong routing weight
                std::vector<float> bad_wt = h_wts;
                bad_wt[10] *= 2.0f;
                cudaMemcpy(d_wts, bad_wt.data(), bad_wt.size() * 4, cudaMemcpyHostToDevice);
                if (!expect_fail("wrong-weight")) { cleanup_mix(); return false; }
                cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);
                // 3) wrong TQ2_T block scale
                std::vector<uint8_t> bad_w2 = h_w2;
                const uint16_t big_dh = batch_test_detail::f32_to_f16_bits(2.0f);
                bad_w2[0] = (uint8_t)(big_dh & 0xFFu);
                bad_w2[1] = (uint8_t)((big_dh >> 8) & 0xFFu);
                cudaMemcpy(d_w2, bad_w2.data(), bad_w2.size(), cudaMemcpyHostToDevice);
                if (!expect_fail("wrong-scale")) { cleanup_mix(); return false; }
                cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice);
                // 4) wrong group border (shift boundary between two adjacent-offset sorted groups)
                std::vector<GpuExpertGroup> bad_grp = h_groups;
                bad_grp[4].tok_offset += 1;
                bad_grp[4].count -= 1;
                bad_grp[5].count += 1;
                cudaMemcpy(d_groups, bad_grp.data(), bad_grp.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
                if (!expect_fail("wrong-group-border")) { cleanup_mix(); return false; }
                cudaMemcpy(d_groups, h_groups.data(), h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
            }
            cleanup_mix();
        }
    }

    // ---- T = 8 grouped DP4A fallback check: must stay byte-identical to reference ----
    {
        constexpr int kT = 8, kL = 256, kI = 512, kG = 3, kTasks = 8;
        const int sz[kG] = {3, 3, 2};
        const size_t w1_bytes = (size_t)kI * (size_t)(kL >> 7) * 34u;
        const size_t w2_bytes = (size_t)kL * (size_t)(kI >> 7) * 34u;
        const size_t l_cs = nc_act_img_col_bytes(kL), i_cs = nc_act_img_col_bytes(kI);

        std::vector<uint16_t> h_lat((size_t)kT * kL);
        for (auto& v : h_lat) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.5f));
        std::vector<uint8_t> h_w1((size_t)kG * w1_bytes), h_w2((size_t)kG * w2_bytes);
        auto fill_tq8 = [&](std::vector<uint8_t>& buf) {
            for (size_t b = 0; b < buf.size() / 34u; ++b) {
                uint8_t* p = buf.data() + b * 34u;
                const uint16_t dh = batch_test_detail::f32_to_f16_bits(0.02f + std::fabs(batch_test_detail::det_weight(rng, 0.08f)));
                p[0] = (uint8_t)(dh & 0xFFu);
                p[1] = (uint8_t)((dh >> 8) & 0xFFu);
                for (int k = 2; k < 34; ++k) p[k] = batch_test_detail::det_u8(rng);
            }
        };
        fill_tq8(h_w1);
        fill_tq8(h_w2);

        std::vector<int32_t> h_tok_ids(kTasks);
        std::vector<float> h_wts(kTasks);
        for (int i = 0; i < kTasks; ++i) {
            h_tok_ids[(size_t)i] = i;
            h_wts[(size_t)i] = 0.05f + 0.03f * (float)i;
        }

        __nv_bfloat16* d_lat = nullptr;
        uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr;
        uint8_t *d_inter_ref = nullptr, *d_inter_new = nullptr;
        float *d_acc_ref = nullptr, *d_acc_new = nullptr, *d_wts = nullptr;
        int32_t* d_tok_ids = nullptr;
        GpuExpertGroup* d_groups = nullptr;

        auto cleanup8 = [&]() {
            cudaFree(d_groups); cudaFree(d_wts); cudaFree(d_tok_ids);
            cudaFree(d_acc_new); cudaFree(d_acc_ref);
            cudaFree(d_inter_new); cudaFree(d_inter_ref);
            cudaFree(d_glat_q8); cudaFree(d_lat_q8); cudaFree(d_w2); cudaFree(d_w1); cudaFree(d_lat);
        };

        if (cudaMalloc(&d_lat, h_lat.size() * 2) != cudaSuccess ||
            cudaMalloc(&d_w1, h_w1.size()) != cudaSuccess || cudaMalloc(&d_w2, h_w2.size()) != cudaSuccess ||
            cudaMalloc(&d_lat_q8, (size_t)kT * l_cs) != cudaSuccess ||
            cudaMalloc(&d_glat_q8, (size_t)kTasks * l_cs) != cudaSuccess ||
            cudaMalloc(&d_inter_ref, (size_t)kTasks * i_cs) != cudaSuccess ||
            cudaMalloc(&d_inter_new, (size_t)kTasks * i_cs) != cudaSuccess ||
            cudaMalloc(&d_acc_ref, (size_t)kT * kL * 4) != cudaSuccess ||
            cudaMalloc(&d_acc_new, (size_t)kT * kL * 4) != cudaSuccess ||
            cudaMalloc(&d_tok_ids, (size_t)kTasks * 4) != cudaSuccess ||
            cudaMalloc(&d_wts, (size_t)kTasks * 4) != cudaSuccess ||
            cudaMalloc(&d_groups, (size_t)kG * sizeof(GpuExpertGroup)) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (tq2_t_t8): CUDA alloc failed\n");
            cleanup8();
            return false;
        }

        std::vector<GpuExpertGroup> h_groups(kG);
        int off = 0;
        for (int g = 0; g < kG; ++g) {
            h_groups[(size_t)g] = GpuExpertGroup{};
            h_groups[(size_t)g].w1_packed  = d_w1 + (size_t)g * w1_bytes;
            h_groups[(size_t)g].w2_packed  = d_w2 + (size_t)g * w2_bytes;
            h_groups[(size_t)g].tok_offset = off;
            h_groups[(size_t)g].count      = sz[g];
            off += sz[g];
        }

        if (cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_tok_ids, h_tok_ids.data(), h_tok_ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_groups, h_groups.data(), h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(d_inter_ref, 0x5A, (size_t)kTasks * i_cs) != cudaSuccess ||
            cudaMemset(d_inter_new, 0x5A, (size_t)kTasks * i_cs) != cudaSuccess ||
            cudaMemset(d_acc_ref, 0, (size_t)kT * kL * 4) != cudaSuccess ||
            cudaMemset(d_acc_new, 0, (size_t)kT * kL * 4) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (tq2_t_t8): H2D/memset failed\n");
            cleanup8();
            return false;
        }

        nc_tq_experts_gpu_grouped_ref(d_lat, kT, d_groups, kG, kTasks, d_tok_ids, d_wts,
                                      d_lat_q8, d_glat_q8, d_inter_ref, d_acc_ref,
                                      kL, kI, 8.0f, true, nullptr, true, nullptr, 0);
        nc_tq_experts_gpu_grouped(d_lat, kT, d_groups, kG, kTasks, d_tok_ids, d_wts,
                                  d_lat_q8, d_glat_q8, d_inter_new, d_acc_new,
                                  kL, kI, 8.0f, true, nullptr, true, nullptr, 0);

        std::vector<uint8_t> h_inter_ref((size_t)kTasks * i_cs), h_inter_new((size_t)kTasks * i_cs);
        std::vector<float> h_acc_ref((size_t)kT * kL), h_acc_new((size_t)kT * kL);
        if (cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_inter_ref.data(), d_inter_ref, h_inter_ref.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_inter_new.data(), d_inter_new, h_inter_new.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_acc_ref.data(), d_acc_ref, h_acc_ref.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_acc_new.data(), d_acc_new, h_acc_new.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (tq2_t_t8): D2H failed\n");
            cleanup8();
            return false;
        }
        if (std::memcmp(h_inter_ref.data(), h_inter_new.data(), h_inter_ref.size()) != 0 ||
            std::memcmp(h_acc_ref.data(), h_acc_new.data(), h_acc_ref.size() * 4) != 0) {
            std::fprintf(stderr, "FAIL (tq2_t_t8): T=8 grouped call is not byte-identical to reference\n");
            cleanup8();
            return false;
        }
        cleanup8();
    }

    // ---- Timing line (printed only, no pass/fail): 1024 tokens, 512 experts, uneven groups ----
    {
        constexpr int kT = 1024, kE = 512, kTopK = 10, kL = 768, kI = 4096;
        constexpr int kTasks = kT * kTopK;
        const size_t w1_bytes = (size_t)kI * (size_t)(kL >> 7) * 34u;
        const size_t w2_bytes = (size_t)kL * (size_t)(kI >> 7) * 34u;
        const size_t l_cs = nc_act_img_col_bytes(kL), i_cs = nc_act_img_col_bytes(kI);

        // Generate skewed uneven expert assignments (many < 8, some > 100)
        std::vector<std::vector<std::pair<int32_t, float>>> buckets((size_t)kE);
        for (int t = 0; t < kT; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                const uint32_t r = (uint32_t)batch_test_detail::det_u8(rng) | ((uint32_t)batch_test_detail::det_u8(rng) << 8);
                int e = (r < 22000u) ? (int)(r % 48u) : (int)(48u + (r % (uint32_t)(kE - 48)));
                buckets[(size_t)e].push_back({t, 0.1f});
            }
        }

        uint8_t *d_w1 = nullptr, *d_w2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter = nullptr;
        __nv_bfloat16* d_lat = nullptr;
        float *d_acc = nullptr, *d_wts_old = nullptr, *d_wts_new = nullptr;
        int32_t *d_tok_old = nullptr, *d_tok_new = nullptr;
        GpuExpertGroup *d_grp_old = nullptr, *d_grp_new = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;

        auto cleanup_t = [&]() {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            cudaFree(d_grp_new); cudaFree(d_grp_old);
            cudaFree(d_wts_new); cudaFree(d_wts_old);
            cudaFree(d_tok_new); cudaFree(d_tok_old);
            cudaFree(d_acc); cudaFree(d_inter); cudaFree(d_glat_q8); cudaFree(d_lat_q8);
            cudaFree(d_lat); cudaFree(d_w2); cudaFree(d_w1);
        };

        const bool alloc_ok =
            cudaMalloc(&d_w1, (size_t)kE * w1_bytes) == cudaSuccess &&
            cudaMalloc(&d_w2, (size_t)kE * w2_bytes) == cudaSuccess &&
            cudaMalloc(&d_lat, (size_t)kT * kL * 2) == cudaSuccess &&
            cudaMalloc(&d_lat_q8, (size_t)kT * l_cs) == cudaSuccess &&
            cudaMalloc(&d_glat_q8, (size_t)kTasks * l_cs) == cudaSuccess &&
            cudaMalloc(&d_inter, (size_t)kTasks * i_cs) == cudaSuccess &&
            cudaMalloc(&d_acc, (size_t)kT * kL * 4) == cudaSuccess &&
            cudaMalloc(&d_tok_old, (size_t)kTasks * 4) == cudaSuccess &&
            cudaMalloc(&d_tok_new, (size_t)kTasks * 4) == cudaSuccess &&
            cudaMalloc(&d_wts_old, (size_t)kTasks * 4) == cudaSuccess &&
            cudaMalloc(&d_wts_new, (size_t)kTasks * 4) == cudaSuccess &&
            cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess;

        if (alloc_ok) {
            cudaMemset(d_w1, 0x3C, (size_t)kE * w1_bytes);
            cudaMemset(d_w2, 0x3C, (size_t)kE * w2_bytes);
            cudaMemset(d_lat, 0x3F, (size_t)kT * kL * 2);

            std::vector<GpuExpertGroup> h_grp_old, h_grp_new;
            std::vector<int32_t> h_tok_old, h_tok_new;
            std::vector<float> h_wts_old, h_wts_new;
            h_tok_old.reserve(kTasks); h_wts_old.reserve(kTasks);
            h_tok_new.reserve(kTasks); h_wts_new.reserve(kTasks);

            for (int e = 0; e < kE; ++e) {
                const auto& b = buckets[(size_t)e];
                if (b.empty()) continue;
                const uint8_t* pw1 = d_w1 + (size_t)e * w1_bytes;
                const uint8_t* pw2 = d_w2 + (size_t)e * w2_bytes;
                for (size_t i = 0; i < b.size(); i += 8) {
                    const int c = (int)std::min<size_t>(8, b.size() - i);
                    GpuExpertGroup g{};
                    g.w1_packed = pw1; g.w2_packed = pw2;
                    g.tok_offset = (int)h_tok_old.size(); g.count = c;
                    h_grp_old.push_back(g);
                    for (int j = 0; j < c; ++j) { h_tok_old.push_back(b[i + j].first); h_wts_old.push_back(b[i + j].second); }
                }
                for (size_t i = 0; i < b.size(); i += 32) {
                    const int c = (int)std::min<size_t>(32, b.size() - i);
                    GpuExpertGroup g{};
                    g.w1_packed = pw1; g.w2_packed = pw2;
                    g.tok_offset = (int)h_tok_new.size(); g.count = c;
                    h_grp_new.push_back(g);
                    for (int j = 0; j < c; ++j) { h_tok_new.push_back(b[i + j].first); h_wts_new.push_back(b[i + j].second); }
                }
            }
            std::sort(h_grp_new.begin(), h_grp_new.end(),
                      [](const GpuExpertGroup& a, const GpuExpertGroup& b) { return a.count > b.count; });

            if (cudaMalloc(&d_grp_old, h_grp_old.size() * sizeof(GpuExpertGroup)) == cudaSuccess &&
                cudaMalloc(&d_grp_new, h_grp_new.size() * sizeof(GpuExpertGroup)) == cudaSuccess) {
                cudaMemcpy(d_grp_old, h_grp_old.data(), h_grp_old.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
                cudaMemcpy(d_grp_new, h_grp_new.data(), h_grp_new.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tok_old, h_tok_old.data(), h_tok_old.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_tok_new, h_tok_new.data(), h_tok_new.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_wts_old, h_wts_old.data(), h_wts_old.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_wts_new, h_wts_new.data(), h_wts_new.size() * 4, cudaMemcpyHostToDevice);

                constexpr int kIters = 5;
                // Warmup
                nc_tq_experts_gpu_grouped_ref(d_lat, kT, d_grp_old, (int)h_grp_old.size(), kTasks, d_tok_old, d_wts_old,
                                              d_lat_q8, d_glat_q8, d_inter, d_acc, kL, kI, 8.0f, true, nullptr, true, nullptr, 0);
                nc_tq_experts_gpu_grouped(d_lat, kT, d_grp_new, (int)h_grp_new.size(), kTasks, d_tok_new, d_wts_new,
                                          d_lat_q8, d_glat_q8, d_inter, d_acc, kL, kI, 8.0f, true, nullptr, true, nullptr, 0);
                cudaDeviceSynchronize();

                float old_ms = 0.0f, new_ms = 0.0f;
                cudaEventRecord(ev0, 0);
                for (int it = 0; it < kIters; ++it) {
                    nc_tq_experts_gpu_grouped_ref(d_lat, kT, d_grp_old, (int)h_grp_old.size(), kTasks, d_tok_old, d_wts_old,
                                                  d_lat_q8, d_glat_q8, d_inter, d_acc, kL, kI, 8.0f, true, nullptr, true, nullptr, 0);
                }
                cudaEventRecord(ev1, 0);
                cudaEventSynchronize(ev1);
                cudaEventElapsedTime(&old_ms, ev0, ev1);
                old_ms /= (float)kIters;

                cudaEventRecord(ev0, 0);
                for (int it = 0; it < kIters; ++it) {
                    nc_tq_experts_gpu_grouped(d_lat, kT, d_grp_new, (int)h_grp_new.size(), kTasks, d_tok_new, d_wts_new,
                                              d_lat_q8, d_glat_q8, d_inter, d_acc, kL, kI, 8.0f, true, nullptr, true, nullptr, 0);
                }
                cudaEventRecord(ev1, 0);
                cudaEventSynchronize(ev1);
                cudaEventElapsedTime(&new_ms, ev0, ev1);
                new_ms /= (float)kIters;

                std::printf("  TIMING (1024 tok, 512 exp, L=768, I=4096): old=%.2f ms/layer  new=%.2f ms/layer  speedup=%.2fx\n",
                            old_ms, new_ms, old_ms / std::max(new_ms, 1e-6f));
            }
        }
        cleanup_t();
    }

    std::printf("  PASS: TQ2_T batched & grouped parity + mixed-size IMMA & mutation checks\n");
    return true;
}

inline bool test_sampling_and_pool_parity() {
    std::printf("[nc_batch_test] nc_sampling_dist (NaN/edge/262k) & BatchSamplePool stress/exception parity...\n");

    // Pre-optimization scalar reference kept strictly inside this test.
    auto ref_sampling_dist = [](const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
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
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        const float inv_t = 1.0f / sp.temp;
        float min_logit_cut = -1e30f;
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
        std::vector<std::pair<float, int>> cands;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
        }
        if (cands.empty()) { set_greedy(); return; }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);
        double sum = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
            sum += probs[i];
        }
        const double inv_sum = 1.0 / sum;
        for (auto& p : probs) p *= inv_sum;
        size_t keep = probs.size();
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) { keep = i + 1; break; }
            }
        }
        d.ids.resize(keep);
        d.w.resize(keep);
        for (size_t i = 0; i < keep; ++i) {
            d.ids[i] = cands[i].second;
            d.w[i] = probs[i];
            d.total += probs[i];
        }
    };

    auto check_dist_equal = [&](const char* label, const std::vector<float>& lg, const NcSamplingParams& sp, uint64_t seed) -> bool {
        NcSamplingDist d_ref, d_new;
        ref_sampling_dist(lg.data(), (int)lg.size(), sp, d_ref);
        nc_sampling_dist(lg.data(), (int)lg.size(), sp, d_new);
        auto dbl_eq = [](double a, double b) {
            return (std::isnan(a) && std::isnan(b)) || (std::memcmp(&a, &b, sizeof(double)) == 0);
        };
        if (d_ref.greedy != d_new.greedy || d_ref.ids != d_new.ids || d_ref.w.size() != d_new.w.size() ||
            !dbl_eq(d_ref.total, d_new.total)) {
            std::fprintf(stderr, "FAIL (sampling_parity): %s dist metadata mismatch (ref n=%zu greedy=%d vs new n=%zu greedy=%d)\n",
                         label, d_ref.ids.size(), (int)d_ref.greedy, d_new.ids.size(), (int)d_new.greedy);
            return false;
        }
        for (size_t i = 0; i < d_ref.w.size(); ++i) {
            if (!dbl_eq(d_ref.w[i], d_new.w[i])) {
                std::fprintf(stderr, "FAIL (sampling_parity): %s weight mismatch at %zu\n", label, i);
                return false;
            }
        }
        std::mt19937_64 r_ref(seed), r_new(seed);
        const int t_ref = nc_sample_dist(d_ref, r_ref);
        const int t_new = nc_sample_dist(d_new, r_new);
        if (t_ref != t_new || r_ref != r_new) {
            std::fprintf(stderr, "FAIL (sampling_parity): %s token/RNG mismatch (%d vs %d)\n", label, t_ref, t_new);
            return false;
        }
        return true;
    };

    const NcSamplingParams cfgs[] = {
        {0.0f, 1.0f, 0.05f, 0},   // greedy
        {0.8f, 0.9f, 0.05f, 40},  // typical
        {1.0f, 1.0f, 0.0f,  0},   // min_p off (exercises cands growth + shrink)
        {0.7f, 0.95f, 0.01f, 0},  // min_p + top_p
    };

    // 1. 262k vocab + ties + -inf
    uint64_t rng = 0x5A119E001ULL;
    std::vector<float> big(262144);
    for (size_t i = 0; i < big.size(); ++i) big[i] = batch_test_detail::det_weight(rng, 4.0f) - 6.0f;
    big[123] = 9.5f; big[456] = 9.5f; big[789] = 9.5f;  // exact ties
    big[1000] = -std::numeric_limits<float>::infinity();
    for (int ci = 0; ci < 4; ++ci) {
        if (!check_dist_equal("V=262144", big, cfgs[ci], 100u + (uint64_t)ci)) return false;
    }

    // 2. Tail sizes V = 1, 3, 15, 17, 33
    const int tail_vs[] = {1, 3, 15, 17, 33};
    for (int v : tail_vs) {
        std::vector<float> lg((size_t)v);
        for (int i = 0; i < v; ++i) lg[(size_t)i] = batch_test_detail::det_weight(rng, 3.0f);
        for (int ci = 0; ci < 4; ++ci) {
            if (!check_dist_equal("tail_V", lg, cfgs[ci], 200u + (uint64_t)v * 10u + (uint64_t)ci)) return false;
        }
    }

    // 3. Explicit NaN and -inf edge cases (BLOCKER 2 regression checks)
    const float nanf = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const NcSamplingParams sp_nan{1.0f, 1.0f, 0.05f, 0};
    const NcSamplingParams sp_nan0{1.0f, 1.0f, 0.0f, 0};
    {
        std::vector<float> c1 = {1.0f, nanf, 1.0f, 1.0f, 1.0f, 99.0f, 1.0f, 1.0f};
        if (!check_dist_equal("NaN@1_peak@5", c1, sp_nan, 301)) return false;

        std::vector<float> c2(16, 0.0f);
        c2[0] = 1.0f; c2[1] = 2.0f; c2[2] = 3.0f; c2[3] = nanf;
        if (!check_dist_equal("NaN@3", c2, sp_nan, 302)) return false;

        std::vector<float> c3(16, 0.0f);
        c3[0] = nanf; c3[1] = 2.0f; c3[2] = 3.0f;
        if (!check_dist_equal("NaN@0_minp", c3, sp_nan, 303)) return false;
        if (!check_dist_equal("NaN@0_nominp", c3, sp_nan0, 304)) return false;

        std::vector<float> c4(32, 1.0f);
        c4[16] = 5.0f; c4[17] = nanf; c4[18] = 0.0f; c4[19] = nanf;
        if (!check_dist_equal("NaN@17_19_block", c4, sp_nan, 305)) return false;

        std::vector<float> c5(32, ninf);
        if (!check_dist_equal("all_ninf", c5, sp_nan, 306)) return false;
    }

    // 4. BatchSamplePool stress test (alternating sizes + exception barrier + clean shutdown)
    {
        BatchSamplePool idle_pool(8);  // tests shutdown without ever calling run()
    }
    {
        BatchSamplePool pool(8);
        const size_t pattern[] = {8, 1, 2, 8, 3, 7, 1, 4, 2, 8};
        for (int round = 0; round < 200; ++round) {
            const size_t n = pattern[(size_t)round % (sizeof(pattern) / sizeof(pattern[0]))];
            std::vector<std::atomic<int>> hits(n);
            std::vector<uint64_t> out(n, 0);
            for (size_t i = 0; i < n; ++i) hits[i].store(0, std::memory_order_relaxed);
            pool.run(n, [&](size_t idx) {
                if (idx >= n) throw std::runtime_error("OOB idx in BatchSamplePool");
                hits[idx].fetch_add(1, std::memory_order_relaxed);
                if ((idx + (size_t)round) % 3u == 0u) std::this_thread::yield();
                out[idx] = (uint64_t)round * 100u + (uint64_t)idx;
            });
            for (size_t i = 0; i < n; ++i) {
                if (hits[i].load(std::memory_order_relaxed) != 1 || out[i] != (uint64_t)round * 100u + (uint64_t)i) {
                    std::fprintf(stderr, "FAIL (sampling_parity): BatchSamplePool round=%d n=%zu idx=%zu\n", round, n, i);
                    return false;
                }
            }
        }

        // Worker exception test: ensure run() rethrows and waits for all workers before unwinding stack locals
        bool caught = false;
        std::atomic<int> in_flight{0};
        try {
            std::vector<int> local_buf(8, 0);
            pool.run(8, [&](size_t idx) {
                in_flight.fetch_add(1, std::memory_order_relaxed);
                local_buf[idx] = (int)idx + 1;
                if (idx == 5) {
                    in_flight.fetch_sub(1, std::memory_order_relaxed);
                    throw std::runtime_error("intentional_worker_exc");
                }
                std::this_thread::yield();
                in_flight.fetch_sub(1, std::memory_order_relaxed);
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "intentional_worker_exc");
        }
        if (!caught || in_flight.load(std::memory_order_relaxed) != 0) {
            std::fprintf(stderr, "FAIL (sampling_parity): BatchSamplePool exception barrier failed (caught=%d in_flight=%d)\n",
                         (int)caught, in_flight.load(std::memory_order_relaxed));
            return false;
        }

        // Pool must remain healthy after an exception
        std::atomic<int> post_sum{0};
        pool.run(8, [&](size_t idx) { post_sum.fetch_add((int)idx + 1, std::memory_order_relaxed); });
        if (post_sum.load(std::memory_order_relaxed) != 36) {
            std::fprintf(stderr, "FAIL (sampling_parity): BatchSamplePool unhealthy after exception\n");
            return false;
        }
    }

    std::printf("  PASS: nc_sampling_dist (262k, tails, NaN, -inf) & BatchSamplePool (200 rounds + exception barrier)\n");
    return true;
}

inline bool test_mtp_batch_8slot_parity(const std::string& model_dir,
                                        NcKvType kv_type = NcKvType::KVARN65,
                                        bool quantize_head_q8 = false) {
    std::printf("[nc_batch_test] 8-slot step_mtp_batch greedy parity (kv=%s, head=%s)...\n",
                batch_test_detail::kv_type_label(kv_type), quantize_head_q8 ? "q8_0" : "bf16");

    constexpr int kSlots = 8;
    // 8 distinct lengths (5..12): slots 0..3 repeat {4, 6, 8} so 3-gram lookup proposes 2 drafts (3 verify rows);
    // slots 4..7 have no 3-gram repeat and use MTP (slots 4..5 end in 4 -> prefill 6 -> target 8;
    // slots 6..7 end in 6 -> prefill 8 -> target 4), so mtp1_lookup_split (logits_cap=16, V_total=20)
    // splits into slice 0 (16 rows, slots 0..5) + slice 1 (4 <= 6 pure-MTP rows, slots 6..7).
    const std::vector<std::vector<int>> prompts = {
        {4, 6, 8, 4, 6},
        {3, 4, 6, 8, 4, 6},
        {9, 15, 4, 6, 8, 4, 6},
        {2, 11, 20, 4, 6, 8, 4, 6},
        {7, 13, 19, 25, 30, 35, 40, 44, 4},
        {5, 14, 21, 28, 33, 38, 42, 46, 50, 4},
        {1, 10, 17, 24, 31, 37, 43, 48, 52, 55, 6},
        {12, 18, 22, 29, 34, 41, 45, 49, 53, 57, 60, 6},
    };
    // Staggered decode lengths so active slots drain from 8 down to 1 (slot 7 leads slot 6 by 6 tokens).
    const int target_gen[kSlots] = {6, 8, 10, 12, 14, 16, 18, 24};

    struct ModeCfg {
        const char* name;
        bool load_mtp;
        int mtp_depth;
        bool mtp_adaptive;
        float mtp_draft_p_min;
        int lookup_min_match;
        int lookup_max_t;
    };
    const ModeCfg modes[] = {
        {"mtp1",              true,  1, false, 0.0f, 0, 0},
        {"mtp3_pmin08_adapt", true,  3, true,  0.8f, 0, 0},
        {"lookup3_maxt2",     false, 0, false, 0.0f, 3, 2},
        {"mtp1_lookup_split", true,  1, false, 0.0f, 3, 2},
        {"lookup3_mtp3",      true,  3, true,  0.0f, 3, 2},
    };

    auto make_opts = [&](int max_slots, const ModeCfg* mc) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = max_slots;
        opts.gpu_ids = {0};
        opts.quiet = true;
        if (mc != nullptr) {
            opts.load_mtp = mc->load_mtp;
            opts.mtp_depth = mc->mtp_depth;
            opts.mtp_adaptive = mc->mtp_adaptive;
            opts.mtp_draft_p_min = mc->mtp_draft_p_min;
            opts.lookup_min_match = mc->lookup_min_match;
            opts.lookup_max_t = mc->lookup_max_t;
        }
        return opts;
    };

    // 1. Plain greedy 1-slot reference (single engine reused across all 8 prompts via reset_state)
    std::vector<std::vector<int>> plain_ref(kSlots);
    {
        NcEngine eng;
        std::string err;
        if (!eng.load(make_opts(1, nullptr), err)) {
            std::fprintf(stderr, "FAIL (8slot plain load): %s\n", err.c_str());
            return false;
        }
        if (quantize_head_q8 && !eng.debug_quantize_output_head_q8_0(err)) {
            std::fprintf(stderr, "FAIL (8slot plain q8 head): %s\n", err.c_str());
            return false;
        }
        for (int s = 0; s < kSlots; ++s) {
            eng.reset_state();
            int tok = 0;
            if (!eng.forward_tokens(prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                    false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL (8slot plain prefill s=%d): %s\n", s, err.c_str());
                return false;
            }
            plain_ref[(size_t)s].push_back(tok);
            for (int g = 0; g < target_gen[s]; ++g) {
                if (!eng.forward_tokens(&tok, 1, false, nullptr, &tok, err)) {
                    std::fprintf(stderr, "FAIL (8slot plain decode s=%d step=%d): %s\n", s, g, err.c_str());
                    return false;
                }
                plain_ref[(size_t)s].push_back(tok);
            }
        }
    }

    // 2. For each drafting mode, compare 8-slot step_mtp_batch against 1-slot step_mtp_greedy and plain greedy
    for (const ModeCfg& mode : modes) {
        std::vector<std::vector<int>> solo_ref(kSlots);
        {
            NcEngine eng;
            std::string err;
            if (!eng.load(make_opts(1, &mode), err)) {
                std::fprintf(stderr, "FAIL (8slot %s solo load): %s\n", mode.name, err.c_str());
                return false;
            }
            if (quantize_head_q8 && !eng.debug_quantize_output_head_q8_0(err)) {
                std::fprintf(stderr, "FAIL (8slot %s solo q8 head): %s\n", mode.name, err.c_str());
                return false;
            }
            for (int s = 0; s < kSlots; ++s) {
                eng.reset_state();
                int tok = 0;
                if (!eng.forward_tokens(prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                        false, nullptr, &tok, err)) {
                    std::fprintf(stderr, "FAIL (8slot %s solo prefill s=%d): %s\n", mode.name, s, err.c_str());
                    return false;
                }
                solo_ref[(size_t)s].push_back(tok);
                const size_t want_len = (size_t)target_gen[s] + 1u;
                while (solo_ref[(size_t)s].size() < want_len) {
                    std::vector<int> st;
                    if (!eng.step_mtp_greedy(tok, mode.mtp_depth, st, err) || st.empty()) {
                        std::fprintf(stderr, "FAIL (8slot %s solo step s=%d): %s\n", mode.name, s, err.c_str());
                        return false;
                    }
                    for (int t : st) {
                        if (solo_ref[(size_t)s].size() < want_len) solo_ref[(size_t)s].push_back(t);
                    }
                    tok = st.back();
                }
                if (solo_ref[(size_t)s] != plain_ref[(size_t)s]) {
                    std::fprintf(stderr, "FAIL (8slot %s): 1-slot drafting differs from plain greedy on slot %d\n",
                                 mode.name, s);
                    return false;
                }
            }
        }

        NcEngine eng;
        std::string err;
        if (!eng.load(make_opts(kSlots, &mode), err)) {
            std::fprintf(stderr, "FAIL (8slot %s batch load): %s\n", mode.name, err.c_str());
            return false;
        }
        if (quantize_head_q8 && !eng.debug_quantize_output_head_q8_0(err)) {
            std::fprintf(stderr, "FAIL (8slot %s batch q8 head): %s\n", mode.name, err.c_str());
            return false;
        }

        std::vector<std::vector<int>> batch_out(kSlots);
        std::vector<int> last_tok(kSlots, 0);
        for (int s = 0; s < kSlots; ++s) {
            int tok = 0;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL (8slot %s batch prefill s=%d): %s\n", mode.name, s, err.c_str());
                return false;
            }
            batch_out[(size_t)s].push_back(tok);
            last_tok[(size_t)s] = tok;
        }

        for (;;) {
            std::vector<NcMtpBatchSlot> mb;
            for (int s = 0; s < kSlots; ++s) {
                if (batch_out[(size_t)s].size() < (size_t)target_gen[s] + 1u) {
                    NcMtpBatchSlot item;
                    item.slot = s;
                    item.last_token = last_tok[(size_t)s];
                    item.depth = mode.mtp_depth;
                    mb.push_back(item);
                }
            }
            if (mb.empty()) break;
            if (!eng.step_mtp_batch(mb, err)) {
                std::fprintf(stderr, "FAIL (8slot %s step_mtp_batch): %s\n", mode.name, err.c_str());
                return false;
            }
            for (const auto& item : mb) {
                if (item.out_tokens.empty()) {
                    std::fprintf(stderr, "FAIL (8slot %s): empty out_tokens on slot %d\n", mode.name, item.slot);
                    return false;
                }
                const size_t want_len = (size_t)target_gen[item.slot] + 1u;
                for (int t : item.out_tokens) {
                    if (batch_out[(size_t)item.slot].size() < want_len) {
                        batch_out[(size_t)item.slot].push_back(t);
                    }
                }
                last_tok[(size_t)item.slot] = item.out_tokens.back();
            }
        }

        if (mode.lookup_min_match > 0 && eng.stats().lookup_drafted == 0) {
            std::fprintf(stderr, "FAIL (8slot %s): expected lookup_drafted > 0\n", mode.name);
            return false;
        }
        if (mode.load_mtp && eng.stats().mtp_drafted == 0) {
            std::fprintf(stderr, "FAIL (8slot %s): expected mtp_drafted > 0\n", mode.name);
            return false;
        }

        for (int s = 0; s < kSlots; ++s) {
            if (batch_out[(size_t)s] != solo_ref[(size_t)s] || batch_out[(size_t)s] != plain_ref[(size_t)s]) {
                std::fprintf(stderr, "FAIL (8slot %s, kv=%s, head=%s): slot %d token mismatch\n",
                             mode.name, batch_test_detail::kv_type_label(kv_type),
                             quantize_head_q8 ? "q8_0" : "bf16", s);
                for (size_t k = 0; k < batch_out[(size_t)s].size(); ++k) {
                    if (batch_out[(size_t)s][k] != plain_ref[(size_t)s][k]) {
                        std::fprintf(stderr, "  first diff at idx %zu: batch=%d solo=%d plain=%d\n",
                                     k, batch_out[(size_t)s][k], solo_ref[(size_t)s][k], plain_ref[(size_t)s][k]);
                        break;
                    }
                }
                return false;
            }
        }
        std::printf("  PASS: 8-slot %s (mtp_drafted=%llu lookup_drafted=%llu)\n",
                    mode.name,
                    (unsigned long long)eng.stats().mtp_drafted,
                    (unsigned long long)eng.stats().lookup_drafted);
    }
    return true;
}

inline bool test_mtp_batch_8slot_sample_parity(const std::string& model_dir,
                                               NcKvType kv_type = NcKvType::KVARN65,
                                               bool quantize_head_q8 = true) {
    std::printf("[nc_batch_test] 8-slot step_mtp_batch sampled parity (kv=%s, head=%s)...\n",
                batch_test_detail::kv_type_label(kv_type), quantize_head_q8 ? "q8_0" : "bf16");

    constexpr int kSlots = 8;
    const std::vector<std::vector<int>> prompts = {
        {4, 6, 8, 4, 6},
        {3, 4, 6, 8, 4, 6},
        {9, 15, 4, 6, 8, 4, 6},
        {2, 11, 20, 4, 6, 8, 4, 6},
        {7, 13, 19, 25, 30, 35, 40, 44, 4},
        {5, 14, 21, 28, 33, 38, 42, 46, 50, 4},
        {1, 10, 17, 24, 31, 37, 43, 48, 52, 55, 6},
        {12, 18, 22, 29, 34, 41, 45, 49, 53, 57, 60, 6},
    };
    const int target_gen[kSlots] = {6, 8, 10, 12, 14, 16, 18, 24};
    const NcSamplingParams sp{0.8f, 1.0f, 0.0f, 0};

    struct ModeCfg {
        const char* name;
        bool load_mtp;
        int mtp_depth;
        bool mtp_adaptive;
        float mtp_draft_p_min;
        int lookup_min_match;
        int lookup_max_t;
    };
    const ModeCfg modes[] = {
        {"mtp3_pmin08_adapt_sample", true,  3, true,  0.8f, 0, 0},
        {"lookup3_maxt2_sample",     false, 0, false, 0.0f, 3, 2},
        {"mtp1_lookup_split_sample", true,  1, false, 0.0f, 3, 2},
    };

    auto make_opts = [&](int max_slots, const ModeCfg& mc) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.max_ctx = 128;
        opts.max_chunk = 64;
        opts.kv_type = kv_type;
        opts.max_slots = max_slots;
        opts.gpu_ids = {0};
        opts.quiet = true;
        opts.load_mtp = mc.load_mtp;
        opts.mtp_depth = mc.mtp_depth;
        opts.mtp_adaptive = mc.mtp_adaptive;
        opts.mtp_draft_p_min = mc.mtp_draft_p_min;
        opts.lookup_min_match = mc.lookup_min_match;
        opts.lookup_max_t = mc.lookup_max_t;
        return opts;
    };

    for (const ModeCfg& mode : modes) {
        std::vector<std::vector<int>> solo_ref(kSlots);
        uint64_t solo_mtp_drafted = 0, solo_mtp_accepted = 0;
        uint64_t solo_lookup_drafted = 0, solo_lookup_accepted = 0;
        {
            NcEngine eng;
            std::string err;
            if (!eng.load(make_opts(1, mode), err)) {
                std::fprintf(stderr, "FAIL (8slot %s solo load): %s\n", mode.name, err.c_str());
                return false;
            }
            if (quantize_head_q8 && !eng.debug_quantize_output_head_q8_0(err)) {
                std::fprintf(stderr, "FAIL (8slot %s solo q8 head): %s\n", mode.name, err.c_str());
                return false;
            }
            for (int s = 0; s < kSlots; ++s) {
                eng.reset_state();
                std::mt19937_64 rng(0x51A7A8001ULL + (uint64_t)s * 997ULL);
                int tok = 0;
                if (!eng.forward_tokens(prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                        false, nullptr, &tok, err)) {
                    std::fprintf(stderr, "FAIL (8slot %s solo prefill s=%d): %s\n", mode.name, s, err.c_str());
                    return false;
                }
                solo_ref[(size_t)s].push_back(tok);
                const size_t want_len = (size_t)target_gen[s] + 1u;
                while (solo_ref[(size_t)s].size() < want_len) {
                    std::vector<int> st;
                    if (!eng.step_mtp_sample(tok, mode.mtp_depth, sp, rng, st, err) || st.empty()) {
                        std::fprintf(stderr, "FAIL (8slot %s solo step s=%d): %s\n", mode.name, s, err.c_str());
                        return false;
                    }
                    for (int t : st) {
                        if (solo_ref[(size_t)s].size() < want_len) solo_ref[(size_t)s].push_back(t);
                    }
                    tok = st.back();
                }
            }
            solo_mtp_drafted = eng.stats().mtp_drafted;
            solo_mtp_accepted = eng.stats().mtp_accepted;
            solo_lookup_drafted = eng.stats().lookup_drafted;
            solo_lookup_accepted = eng.stats().lookup_accepted;
        }

        NcEngine eng;
        std::string err;
        if (!eng.load(make_opts(kSlots, mode), err)) {
            std::fprintf(stderr, "FAIL (8slot %s batch load): %s\n", mode.name, err.c_str());
            return false;
        }
        if (quantize_head_q8 && !eng.debug_quantize_output_head_q8_0(err)) {
            std::fprintf(stderr, "FAIL (8slot %s batch q8 head): %s\n", mode.name, err.c_str());
            return false;
        }

        std::vector<std::vector<int>> batch_out(kSlots);
        std::vector<int> last_tok(kSlots, 0);
        std::vector<std::mt19937_64> rngs;
        rngs.reserve(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            rngs.emplace_back(0x51A7A8001ULL + (uint64_t)s * 997ULL);
            int tok = 0;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         false, nullptr, &tok, err)) {
                std::fprintf(stderr, "FAIL (8slot %s batch prefill s=%d): %s\n", mode.name, s, err.c_str());
                return false;
            }
            batch_out[(size_t)s].push_back(tok);
            last_tok[(size_t)s] = tok;
        }

        for (;;) {
            std::vector<NcMtpBatchSlot> mb;
            for (int s = 0; s < kSlots; ++s) {
                if (batch_out[(size_t)s].size() < (size_t)target_gen[s] + 1u) {
                    NcMtpBatchSlot item;
                    item.slot = s;
                    item.last_token = last_tok[(size_t)s];
                    item.depth = mode.mtp_depth;
                    item.sp = &sp;
                    item.rng = &rngs[(size_t)s];
                    mb.push_back(item);
                }
            }
            if (mb.empty()) break;
            if (!eng.step_mtp_batch(mb, err)) {
                std::fprintf(stderr, "FAIL (8slot %s step_mtp_batch): %s\n", mode.name, err.c_str());
                return false;
            }
            for (const auto& item : mb) {
                if (item.out_tokens.empty()) {
                    std::fprintf(stderr, "FAIL (8slot %s): empty out_tokens on slot %d\n", mode.name, item.slot);
                    return false;
                }
                const size_t want_len = (size_t)target_gen[item.slot] + 1u;
                for (int t : item.out_tokens) {
                    if (batch_out[(size_t)item.slot].size() < want_len) {
                        batch_out[(size_t)item.slot].push_back(t);
                    }
                }
                last_tok[(size_t)item.slot] = item.out_tokens.back();
            }
        }

        if (mode.lookup_min_match > 0 && eng.stats().lookup_drafted == 0) {
            std::fprintf(stderr, "FAIL (8slot %s): expected lookup_drafted > 0\n", mode.name);
            return false;
        }
        if (mode.load_mtp && eng.stats().mtp_drafted == 0) {
            std::fprintf(stderr, "FAIL (8slot %s): expected mtp_drafted > 0\n", mode.name);
            return false;
        }

        for (int s = 0; s < kSlots; ++s) {
            if (batch_out[(size_t)s] != solo_ref[(size_t)s]) {
                std::fprintf(stderr, "FAIL (8slot %s, kv=%s, head=%s): slot %d token mismatch\n",
                             mode.name, batch_test_detail::kv_type_label(kv_type),
                             quantize_head_q8 ? "q8_0" : "bf16", s);
                for (size_t k = 0; k < batch_out[(size_t)s].size(); ++k) {
                    if (batch_out[(size_t)s][k] != solo_ref[(size_t)s][k]) {
                        std::fprintf(stderr, "  first diff at idx %zu: batch=%d solo=%d\n",
                                     k, batch_out[(size_t)s][k], solo_ref[(size_t)s][k]);
                        break;
                    }
                }
                return false;
            }
        }
        const auto& st = eng.stats();
        if (st.mtp_drafted != solo_mtp_drafted || st.mtp_accepted != solo_mtp_accepted ||
            st.lookup_drafted != solo_lookup_drafted || st.lookup_accepted != solo_lookup_accepted) {
            std::fprintf(stderr,
                         "FAIL (8slot %s): draft/accept stats mismatch "
                         "(mtp %llu/%llu vs %llu/%llu, lookup %llu/%llu vs %llu/%llu)\n",
                         mode.name,
                         (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                         (unsigned long long)solo_mtp_accepted, (unsigned long long)solo_mtp_drafted,
                         (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                         (unsigned long long)solo_lookup_accepted, (unsigned long long)solo_lookup_drafted);
            return false;
        }
        std::printf("  PASS: 8-slot %s (mtp=%llu/%llu lookup=%llu/%llu)\n",
                    mode.name,
                    (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                    (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted);
    }
    return true;
}


// ---- Two-stage 2-GPU decode pipeline (--pipeline 1) tests ----
namespace pipe_test_detail {

// 4-block synthetic NemoChonk model ("ME*-ME*-") with one GDP+MoE block and one DSA+Dense block in each stage
// when split_block = 2 (Stage 0: blocks 0..1, Stage 1: blocks 2..3), exercising MoE router sync + gpu_buckets +
// DSA KV caches on both stage worker threads simultaneously.
inline bool create_mini_pipeline_moe_model(const std::string& dir) {
    using namespace batch_test_detail;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;

    const int H = 256;
    const int head_dim = 256;
    const int n_heads = 2;
    const int n_kv_heads = 1;
    const int hidden_dim = 512;
    const int vocab = 128;
    const int dsa_topk = 8;
    const int dsa_n_heads = 2;
    const int dsa_head_dim = 128;
    const int gdp_n_qk = 2;
    const int gdp_n_v = 2;
    const int gdp_qk_d = 128;
    const int gdp_v_d = 64;
    const int gdp_hh = 3;
    const int E = 4;
    const int L = 64;
    const int I = 128;

    {
        std::ofstream pf(dir + "/params.json");
        if (!pf) return false;
        pf << "{\n"
           << "  \"dim\": " << H << ",\n"
           << "  \"n_layers\": 8,\n"
           << "  \"head_dim\": " << head_dim << ",\n"
           << "  \"hidden_dim\": " << hidden_dim << ",\n"
           << "  \"n_heads\": " << n_heads << ",\n"
           << "  \"n_kv_heads\": " << n_kv_heads << ",\n"
           << "  \"norm_eps\": 1e-5,\n"
           << "  \"vocab_size\": " << vocab << ",\n"
           << "  \"tied_embeddings\": false,\n"
           << "  \"max_position_embeddings\": 1024,\n"
           << "  \"hybrid_layer_pattern\": \"ME*-ME*-\",\n"
           << "  \"squared_relu_tanh_clamp_scale\": 8.0,\n"
           << "  \"unemb_logits_in_fp32\": true,\n"
           << "  \"dsa\": {\"topk\": " << dsa_topk << ", \"n_heads\": " << dsa_n_heads
           << ", \"head_dim\": " << dsa_head_dim << ", \"norm_eps\": 1e-5, \"sharing\": \"mqa\"},\n"
           << "  \"gdp\": {\"n_qk_heads\": " << gdp_n_qk << ", \"n_v_heads\": " << gdp_n_v
           << ", \"qk_head_dim\": " << gdp_qk_d << ", \"v_head_dim\": " << gdp_v_d
           << ", \"conv_kernel_size\": 4, \"num_householder\": " << gdp_hh << "},\n"
           << "  \"residual\": {\"wide_residual\": {\"num_residuals\": 3, \"retention\": {\"max_forget\": 0.5}}},\n"
           << "  \"moe\": {\"num_experts\": " << E << ", \"num_experts_per_tok\": 2, \"expert_latent_dim\": " << L
           << ", \"expert_hidden_dim\": " << I << ", \"routed_scale\": 1.0, \"use_load_balancing_bias\": true}\n"
           << "}\n";
    }

    NcConfig parsed_cfg;
    std::string cfg_err;
    if (!parse_nc_config(dir + "/params.json", parsed_cfg, cfg_err) ||
        parsed_cfg.blocks.size() != 4 || parsed_cfg.num_moe_layers != 2 || parsed_cfg.num_dsa_layers != 2) {
        std::fprintf(stderr, "FAIL: mini pipeline MoE config invalid: %s (blocks=%zu moe=%d dsa=%d)\n",
                     cfg_err.c_str(), parsed_cfg.blocks.size(), parsed_cfg.num_moe_layers, parsed_cfg.num_dsa_layers);
        return false;
    }

    MiniStWriter w;
    uint64_t rng = 0x51A7E2468ACE1357ULL;
    auto add_wide = [&](const std::string& pref) {
        w.add_f32(pref + ".reader.read_logit", {3}, {0.5f, -0.2f, 0.1f});
        w.add_f32(pref + ".writer.write_logit", {3}, {0.4f, 0.1f, -0.3f});
        w.add_f32(pref + ".writer.discount.retention_logit", {3}, {1.0f, 0.5f, 0.2f});
    };
    auto add_gdp = [&](int sublayer) {
        const std::string p = "layers." + std::to_string(sublayer);
        const std::string ap = p + ".attention";
        const int q_dim = gdp_n_qk * gdp_qk_d;
        const int k_dim = gdp_n_qk * gdp_hh * gdp_qk_d;
        const int v_dim = gdp_n_v * gdp_hh * gdp_v_d;
        const int o_dim = gdp_n_v * gdp_v_d;
        w.add_bf16(p + ".attention_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".attention_connection");
        w.add_bf16(ap + ".wq.weight", {q_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".wk.weight", {k_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".wv.weight", {v_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".wo_gate.weight", {o_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".w_decay.weight", {gdp_n_v, H}, rng, 0.05f);
        w.add_bf16(ap + ".w_beta.weight", {gdp_n_v * gdp_hh, H}, rng, 0.05f);
        w.add_bf16(ap + ".q_conv1d.weight", {q_dim, 1, 4}, rng, 0.10f);
        w.add_bf16(ap + ".k_conv1d.weight", {k_dim, 1, 4}, rng, 0.10f);
        w.add_bf16(ap + ".v_conv1d.weight", {v_dim, 1, 4}, rng, 0.10f);
        w.add_f32(ap + ".decay.A_log", {gdp_n_v}, {-0.5f, -0.3f});
        w.add_f32(ap + ".decay.dt_bias", {gdp_n_v}, {0.1f, 0.2f});
        w.add_bf16(ap + ".o_norm.weight", {o_dim}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".wo.weight", {H, o_dim}, rng, 0.08f);
    };
    auto add_moe = [&](int sublayer) {
        const std::string p = "layers." + std::to_string(sublayer);
        w.add_bf16(p + ".ffn_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".ffn_connection");
        w.add_f32(p + ".shortcut_moe_reader.read_logit", {3}, {0.3f, 0.2f, -0.1f});
        w.add_bf16(p + ".shortcut_moe_pre_norm.weight", {H}, rng, 0.05f, 1.0f);
        w.add_bf16(p + ".gate.weight", {E, H}, rng, 0.08f);
        w.add_f32(p + ".router_biases", {E}, std::vector<float>((size_t)E, 0.0f));
        w.add_bf16(p + ".routed_expert_down_proj.weight", {L, H}, rng, 0.08f);
        w.add_bf16(p + ".routed_expert_norm.weight", {L}, rng, 0.05f, 1.0f);
        w.add_bf16(p + ".routed_expert_up_proj.weight", {H, L}, rng, 0.08f);
        w.add_bf16(p + ".shared_experts.w1.weight", {I, H}, rng, 0.06f);
        w.add_bf16(p + ".shared_experts.w2.weight", {H, I}, rng, 0.06f);
        const size_t w1_p_nb = (size_t)I * (size_t)(L / 2);
        const size_t w1_s_nb = (size_t)I * (size_t)(L / 32);
        const size_t w2_p_nb = (size_t)L * (size_t)(I / 2);
        const size_t w2_s_nb = (size_t)L * (size_t)(I / 32);
        for (int e = 0; e < E; ++e) {
            const std::string ep = p + ".experts." + std::to_string(e);
            std::vector<uint8_t> w1p(w1_p_nb), w1s(w1_s_nb, 123u);
            std::vector<uint8_t> w2p(w2_p_nb), w2s(w2_s_nb, 123u);
            for (size_t k = 0; k < w1_p_nb; ++k) w1p[k] = det_u8(rng);
            for (size_t k = 0; k < w2_p_nb; ++k) w2p[k] = det_u8(rng);
            w.add_u8(ep + ".w1.weight", {I, L / 2}, w1p);
            w.add_u8(ep + ".w1.weight_scale", {I, L / 32}, w1s);
            w.add_u8(ep + ".w2.weight", {L, I / 2}, w2p);
            w.add_u8(ep + ".w2.weight_scale", {L, I / 32}, w2s);
        }
    };
    auto add_dsa = [&](int sublayer) {
        const std::string p = "layers." + std::to_string(sublayer);
        const std::string ap = p + ".attention";
        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;
        const int idx_q_dim = dsa_n_heads * dsa_head_dim;
        const int idx_k_dim = dsa_head_dim;
        w.add_bf16(p + ".attention_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".attention_connection");
        w.add_bf16(ap + ".wq.weight", {q_dim, H}, rng, 0.07f);
        w.add_bf16(ap + ".wk.weight", {kv_dim, H}, rng, 0.07f);
        w.add_bf16(ap + ".wv.weight", {kv_dim, H}, rng, 0.07f);
        w.add_bf16(ap + ".wo.weight", {H, q_dim}, rng, 0.07f);
        w.add_bf16(ap + ".indexer.q_input_norm.weight", {H}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".indexer.q_input_norm.bias", {H}, rng, 0.02f);
        w.add_bf16(ap + ".indexer.wq_b.weight", {idx_q_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".indexer.wk.weight", {idx_k_dim, H}, rng, 0.08f);
        w.add_bf16(ap + ".indexer.k_norm.weight", {idx_k_dim}, rng, 0.05f, 1.0f);
        w.add_bf16(ap + ".indexer.k_norm.bias", {idx_k_dim}, rng, 0.02f);
        w.add_bf16(ap + ".indexer.weights_proj.weight", {dsa_n_heads, H}, rng, 0.08f);
    };
    auto add_dense = [&](int sublayer) {
        const std::string p = "layers." + std::to_string(sublayer);
        w.add_bf16(p + ".ffn_norm.weight", {H}, rng, 0.05f, 1.0f);
        add_wide(p + ".ffn_connection");
        w.add_bf16(p + ".ffn.ffn.w1.weight", {hidden_dim, H}, rng, 0.06f);
        w.add_bf16(p + ".ffn.ffn.w2.weight", {H, hidden_dim}, rng, 0.06f);
    };

    w.add_bf16("tok_embeddings.weight", {vocab, H}, rng, 0.25f);
    add_gdp(0);   add_moe(0);  // the loader reads an E block from its mixer's layer number
    add_dsa(2);   add_dense(3);
    add_gdp(4);   add_moe(4);
    add_dsa(6);   add_dense(7);
    w.add_f32("wide_residual_readout.read_logit", {3}, {0.3f, -0.1f, 0.2f});
    w.add_bf16("norm.weight", {H}, rng, 0.05f, 1.0f);
    w.add_bf16("output.weight", {vocab, H}, rng, 0.08f);
    return w.write(dir + "/consolidated.safetensors");
}

inline std::vector<int> pick_pipeline_gpu_ids(bool& is_two_physical) {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt < 1) {
        is_two_physical = false;
        return {};
    }
    if (dev_cnt >= 2) {
        is_two_physical = true;
        return {0, 1};
    }
    is_two_physical = false;
    return {0, 0};  // 2 stages on 1 GPU so tests run on 1-GPU Windows PCs too
}

struct ChatState {
    int slot = 0;
    std::vector<int> prompt;
    int max_tokens = 12;
    int cancel_after = -1;  // if >=0, drop this chat after generating this many tokens
    bool sampled = false;
    float min_p = 0.05f;
    std::mt19937_64 rng;
    int last_token = 0;
    std::vector<int> gen;
    bool active = false;
    bool done = false;
};

inline bool sample_group_tokens(const std::vector<int>& slots_vec,
                                const std::vector<int>& greedy_out,
                                const std::vector<std::vector<float>>& logits_out,
                                const std::vector<std::vector<std::pair<float, int>>>& cands_out,
                                std::vector<ChatState>& chats,
                                BatchSamplePool& pool,
                                int* filt_hits = nullptr,
                                int* fb_hits = nullptr) {
    std::vector<size_t> sidx;
    std::vector<int> tids(slots_vec.size(), 0);
    for (size_t i = 0; i < slots_vec.size(); ++i) {
        auto& c = chats[(size_t)slots_vec[i]];
        if (c.sampled) sidx.push_back(i);
        else tids[i] = greedy_out[i];
    }
    if (!sidx.empty()) {
        pool.run(sidx.size(), [&](size_t k) {
            const size_t i = sidx[k];
            auto& c = chats[(size_t)slots_vec[i]];
            const NcSamplingParams sp{0.85f, 0.95f, c.min_p, 0};
            if (i < cands_out.size() && !cands_out[i].empty()) {
                tids[i] = nc_sample_filtered_cands(cands_out[i], sp, c.rng);
            } else {
                tids[i] = nc_sample_logits(logits_out[i].data(), (int)logits_out[i].size(), sp, c.rng);
            }
        });
    }
    for (size_t i = 0; i < slots_vec.size(); ++i) {
        auto& c_cnt = chats[(size_t)slots_vec[i]];
        if (c_cnt.sampled) {
            if (i < cands_out.size() && !cands_out[i].empty()) {
                if (filt_hits) (*filt_hits)++;
            } else {
                if (fb_hits) (*fb_hits)++;
            }
        }
        auto& c = chats[(size_t)slots_vec[i]];
        c.last_token = tids[i];
        c.gen.push_back(tids[i]);
        if ((int)c.gen.size() >= c.max_tokens ||
            (c.cancel_after >= 0 && (int)c.gen.size() >= c.cancel_after)) {
            c.active = false;
            c.done = true;
        }
    }
    return true;
}

inline bool prefill_chat(NcEngine& eng, ChatState& c, std::string& err) {
    const NcSamplingParams sp{0.85f, 0.95f, c.min_p, 0};
    int next_id = 0;
    std::vector<float> logits;
    if (!eng.forward_tokens_slot(c.slot, c.prompt.data(), (int)c.prompt.size(),
                                 c.sampled, c.sampled ? &logits : nullptr,
                                 c.sampled ? nullptr : &next_id, err)) {
        return false;
    }
    if (c.sampled) {
        next_id = nc_sample_logits(logits.data(), (int)logits.size(), sp, c.rng);
    }
    c.last_token = next_id;
    c.gen.push_back(next_id);
    c.active = ((int)c.gen.size() < c.max_tokens);
    c.done = !c.active;
    return true;
}

// Runs a full pipelined schedule on `eng_pipe` AND records the exact sequence of groups executed
// so `eng_ref` (--pipeline 0) executes the exact same groups (matching row counts -> bit-identical tokens).
inline bool run_paired_schedule(NcEngine& eng_pipe, NcEngine& eng_ref,
                                std::vector<ChatState>& chats_p, std::vector<ChatState>& chats_r,
                                int late_join_slot, int late_join_after_ticks,
                                std::string& err,
                                int* pipe_filt_hits = nullptr,
                                int* pipe_fb_hits = nullptr) {
    BatchSamplePool pool(8);
    struct PGrp {
        int buf = 0;
        std::vector<int> slots;
        std::vector<int> tok_in;
        std::vector<int> greedy_out;
        std::vector<std::vector<float>> logits_out;
        std::vector<std::vector<std::pair<float, int>>> cands_out;
        std::vector<NcBatchItem> items;
        bool active() const { return !slots.empty(); }
        void clear() { slots.clear(); tok_in.clear(); greedy_out.clear(); logits_out.clear(); cands_out.clear(); items.clear(); }
    };
    auto build_grp = [](const std::vector<int>& sv, int buf, std::vector<ChatState>& chats, PGrp& out) {
        out.clear();
        out.buf = buf;
        out.slots = sv;
        const size_t B = sv.size();
        out.tok_in.resize(B);
        out.greedy_out.assign(B, 0);
        out.logits_out.resize(B);
        out.cands_out.resize(B);
        out.items.resize(B);
        for (size_t i = 0; i < B; ++i) {
            auto& c = chats[(size_t)sv[i]];
            out.tok_in[i] = c.last_token;
            out.items[i].slot = sv[i];
            out.items[i].token_ids = &out.tok_in[i];
            out.items[i].count = 1;
            out.items[i].need_full_logits = c.sampled;
            out.items[i].out_last_logits = c.sampled ? &out.logits_out[i] : nullptr;
            out.items[i].out_greedy_id = c.sampled ? nullptr : &out.greedy_out[i];
            out.items[i].sample_temp = c.sampled ? 0.85f : 0.0f;
            out.items[i].sample_min_p = c.sampled ? c.min_p : 0.0f;
            out.items[i].out_filtered_cands = c.sampled ? &out.cands_out[i] : nullptr;
        }
    };

    for (size_t i = 0; i < chats_p.size(); ++i) {
        if ((int)i == late_join_slot) continue;
        if (!prefill_chat(eng_pipe, chats_p[i], err)) return false;
        if (!prefill_chat(eng_ref, chats_r[i], err)) return false;
    }

    std::vector<std::vector<int>> recorded_groups;
    auto run_ref_groups = [&]() -> bool {
        for (const auto& gslots : recorded_groups) {
            PGrp rg;
            build_grp(gslots, 0, chats_r, rg);
            if (!eng_ref.forward_batch(rg.items, err)) return false;
            sample_group_tokens(rg.slots, rg.greedy_out, rg.logits_out, rg.cands_out, chats_r, pool);
        }
        recorded_groups.clear();
        return true;
    };

    PGrp inflight, prev;
    int next_buf = 0;
    int ticks = 0;
    bool late_joined = (late_join_slot < 0);
    const int max_rows = std::max(1, eng_pipe.pipeline_max_rows());

    auto drain_both = [&]() -> bool {
        while (inflight.active() || prev.active()) {
            bool s1_started = false;
            if (inflight.active()) {
                if (!eng_pipe.pipeline_launch_stage1(inflight.items, inflight.buf, err)) return false;
                s1_started = true;
            }
            if (prev.active()) {
                if (!eng_pipe.pipeline_collect_logits(prev.items, prev.buf, err)) return false;
                sample_group_tokens(prev.slots, prev.greedy_out, prev.logits_out, prev.cands_out, chats_p, pool, pipe_filt_hits, pipe_fb_hits);
                prev.clear();
            }
            if (s1_started) {
                bool s0_ok = true, s1_ok = true;
                std::string s0_err, s1_err;
                eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
                if (!s1_ok) { err = s1_err; return false; }
                recorded_groups.push_back(inflight.slots);
                prev = std::move(inflight);
                inflight.clear();
            }
        }
        next_buf = 0;
        return run_ref_groups();
    };

    while (true) {
        if (!late_joined && ticks >= late_join_after_ticks) {
            if (!drain_both()) return false;
            if (!prefill_chat(eng_pipe, chats_p[(size_t)late_join_slot], err)) return false;
            if (!prefill_chat(eng_ref, chats_r[(size_t)late_join_slot], err)) return false;
            late_joined = true;
        }

        if (inflight.active() || prev.active()) {
            bool s1_started = false;
            if (inflight.active()) {
                if (!eng_pipe.pipeline_launch_stage1(inflight.items, inflight.buf, err)) return false;
                s1_started = true;
            }
            if (prev.active()) {
                if (!eng_pipe.pipeline_collect_logits(prev.items, prev.buf, err)) return false;
                sample_group_tokens(prev.slots, prev.greedy_out, prev.logits_out, prev.cands_out, chats_p, pool, pipe_filt_hits, pipe_fb_hits);
                prev.clear();
            }
            auto in_inf = [&](int s) {
                return std::find(inflight.slots.begin(), inflight.slots.end(), s) != inflight.slots.end();
            };
            std::vector<int> ready;
            for (const auto& c : chats_p) {
                if (c.active && !in_inf(c.slot)) ready.push_back(c.slot);
            }
            if (s1_started && (int)ready.size() >= (int)inflight.slots.size() + 2) {
                const int move_n = ((int)ready.size() - (int)inflight.slots.size()) / 2;
                ready.resize(ready.size() - (size_t)move_n);
            }
            if ((int)ready.size() > max_rows) ready.resize((size_t)max_rows);

            PGrp next_pg;
            bool s0_started = false;
            if (s1_started && !ready.empty()) {
                build_grp(ready, next_buf, chats_p, next_pg);
                if (!eng_pipe.pipeline_launch_stage0(next_pg.items, next_buf, err)) return false;
                s0_started = true;
            }
            bool s0_ok = true, s1_ok = true;
            std::string s0_err, s1_err;
            if (s0_started || s1_started) {
                eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
                if (s0_started && !s0_ok) { err = s0_err; return false; }
                if (s1_started && !s1_ok) { err = s1_err; return false; }
            }
            if (s1_started) {
                recorded_groups.push_back(inflight.slots);
                prev = std::move(inflight);
                inflight.clear();
            }
            if (s0_started) {
                inflight = std::move(next_pg);
                next_buf = 1 - next_buf;
            }
            ticks++;
            continue;
        }

        if (!run_ref_groups()) return false;

        std::vector<int> active_slots;
        for (const auto& c : chats_p) {
            if (c.active) active_slots.push_back(c.slot);
        }
        if (active_slots.empty()) break;

        if (active_slots.size() >= 2) {
            const size_t nA = std::min((active_slots.size() + 1) / 2, (size_t)max_rows);
            std::vector<int> grpA(active_slots.begin(), active_slots.begin() + static_cast<std::ptrdiff_t>(nA));
            PGrp pg;
            build_grp(grpA, 0, chats_p, pg);
            if (!eng_pipe.pipeline_launch_stage0(pg.items, 0, err)) return false;
            bool s0_ok = true, s1_ok = true;
            std::string s0_err, s1_err;
            eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
            if (!s0_ok) { err = s0_err; return false; }
            inflight = std::move(pg);
            next_buf = 1;
            ticks++;
        } else {
            eng_pipe.pipeline_note_fallback_once("<2 active chats");
            PGrp pg, rg;
            build_grp(active_slots, 0, chats_p, pg);
            build_grp(active_slots, 0, chats_r, rg);
            if (!eng_pipe.forward_batch(pg.items, err)) return false;
            if (!eng_ref.forward_batch(rg.items, err)) return false;
            sample_group_tokens(pg.slots, pg.greedy_out, pg.logits_out, pg.cands_out, chats_p, pool);
            sample_group_tokens(rg.slots, rg.greedy_out, rg.logits_out, rg.cands_out, chats_r, pool);
            ticks++;
        }
    }
    return drain_both();
}

}  // namespace pipe_test_detail

inline bool test_pipeline_parity_counts(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_parity_counts: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline parity (2,3,5,8 chats, greedy & sampled, %s)...\n",
                two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");

    const int counts[4] = {2, 3, 5, 8};
    for (int n_chats : counts) {
        for (int smode = 0; smode < 2; ++smode) {
            const bool sampled = (smode == 1);
            NcEngineOpts o_ref, o_pipe;
            o_ref.model_dir = model_dir;
            o_ref.gpu_ids = gids;
            o_ref.split_block = 2;
            o_ref.max_ctx = 128;
            o_ref.max_slots = n_chats;
            o_ref.max_chunk = 64;
            o_ref.quiet = true;
            o_ref.pipeline = false;

            o_pipe = o_ref;
            o_pipe.pipeline = true;

            NcEngine eng_ref, eng_pipe;
            std::string err;
            if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
                std::fprintf(stderr, "FAIL (pipeline_parity N=%d sampled=%d): load: %s\n",
                             n_chats, (int)sampled, err.c_str());
                return false;
            }
            if (!eng_pipe.pipeline_active()) {
                std::fprintf(stderr, "FAIL (pipeline_parity N=%d): pipeline_active() is false\n", n_chats);
                return false;
            }

            std::vector<pipe_test_detail::ChatState> cp((size_t)n_chats), cr((size_t)n_chats);
            for (int c = 0; c < n_chats; ++c) {
                cp[(size_t)c].slot = c;
                cp[(size_t)c].max_tokens = 12;
                cp[(size_t)c].sampled = sampled;
                // Mix min_p=0.05 (GPU filter) and min_p=0 (full-copy fallback) for N=2 sampled.
                cp[(size_t)c].min_p = (sampled && n_chats == 2 && c == 1) ? 0.0f : 0.05f;
                cp[(size_t)c].rng.seed(1000ULL + (uint64_t)c * 7919ULL + (uint64_t)smode * 31ULL);
                const int plen = 4 + (c % 5);
                for (int j = 0; j < plen; ++j) {
                    cp[(size_t)c].prompt.push_back(1 + ((c * 17 + j * 7) % 120));
                }
                cr[(size_t)c] = cp[(size_t)c];
            }

            int pipe_filt_hits = 0, pipe_fb_hits = 0;
            if (!pipe_test_detail::run_paired_schedule(eng_pipe, eng_ref, cp, cr, -1, 0, err,
                                                       &pipe_filt_hits, &pipe_fb_hits)) {
                std::fprintf(stderr, "FAIL (pipeline_parity N=%d sampled=%d): %s\n",
                             n_chats, (int)sampled, err.c_str());
                return false;
            }
            if (sampled) {
                const char* ev = std::getenv("STRATA_NC_GPU_FILTER");
                const bool filt_on = !(ev && ev[0] == '0' && ev[1] == '\0');
                if (filt_on && pipe_filt_hits <= 0) {
                    std::fprintf(stderr, "FAIL (pipeline_parity N=%d sampled=1): GPU filter path never ran (filt_hits=%d)\n",
                                 n_chats, pipe_filt_hits);
                    return false;
                }
                if (n_chats == 2 && pipe_fb_hits <= 0) {
                    std::fprintf(stderr, "FAIL (pipeline_parity N=2 sampled=1): full-logits fallback never ran (fb_hits=%d)\n",
                                 pipe_fb_hits);
                    return false;
                }
            }

            bool any_distinct = false;
            for (int c = 0; c < n_chats; ++c) {
                if (cp[(size_t)c].gen != cr[(size_t)c].gen || (int)cp[(size_t)c].gen.size() != 12) {
                    std::fprintf(stderr, "FAIL (pipeline_parity N=%d sampled=%d): chat %d mismatch\n",
                                 n_chats, (int)sampled, c);
                    return false;
                }
                if (c > 0 && cp[(size_t)c].gen != cp[0].gen) any_distinct = true;
            }
            if (!any_distinct) {
                std::fprintf(stderr, "FAIL (pipeline_parity N=%d sampled=%d): all chats identical (state/buffer mixup?)\n",
                             n_chats, (int)sampled);
                return false;
            }
        }
    }
    std::printf("  PASS: pipeline parity for 2, 3, 5, 8 chats (greedy & sampled)\n");
    return true;
}

inline bool test_pipeline_lifecycle(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_lifecycle: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline lifecycle (staggered finish, late joiner, mid-run cancel)...\n");

    NcEngineOpts o_ref, o_pipe;
    o_ref.model_dir = model_dir;
    o_ref.gpu_ids = gids;
    o_ref.split_block = 2;
    o_ref.max_ctx = 128;
    o_ref.max_slots = 7;
    o_ref.max_chunk = 64;
    o_ref.quiet = true;
    o_ref.pipeline = false;
    o_pipe = o_ref;
    o_pipe.pipeline = true;

    NcEngine eng_ref, eng_pipe;
    std::string err;
    if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
        std::fprintf(stderr, "FAIL (pipeline_lifecycle): load: %s\n", err.c_str());
        return false;
    }

    const int max_toks[7] = {4, 7, 10, 5, 9, 12, 6};
    std::vector<pipe_test_detail::ChatState> cp(7), cr(7);
    for (int c = 0; c < 7; ++c) {
        cp[(size_t)c].slot = c;
        cp[(size_t)c].max_tokens = max_toks[c];
        cp[(size_t)c].cancel_after = (c == 2) ? 3 : -1;
        cp[(size_t)c].sampled = (c % 2 == 1);
        cp[(size_t)c].rng.seed(4242ULL + (uint64_t)c * 997ULL);
        for (int j = 0; j < 5 + (c % 4); ++j) {
            cp[(size_t)c].prompt.push_back(2 + ((c * 23 + j * 11) % 118));
        }
        cr[(size_t)c] = cp[(size_t)c];
    }

    if (!pipe_test_detail::run_paired_schedule(eng_pipe, eng_ref, cp, cr, /*late_join_slot=*/6, /*after_ticks=*/4, err)) {
        std::fprintf(stderr, "FAIL (pipeline_lifecycle): %s\n", err.c_str());
        return false;
    }

    bool any_distinct = false;
    for (int c = 0; c < 7; ++c) {
        const int expect_n = (c == 2) ? 3 : max_toks[c];
        if (cp[(size_t)c].gen != cr[(size_t)c].gen || (int)cp[(size_t)c].gen.size() != expect_n) {
            std::fprintf(stderr, "FAIL (pipeline_lifecycle): chat %d mismatch (got %zu, expect %d)\n",
                         c, cp[(size_t)c].gen.size(), expect_n);
            return false;
        }
        if (c > 0 && cp[(size_t)c].gen != cp[0].gen) any_distinct = true;
    }
    if (!any_distinct) {
        std::fprintf(stderr, "FAIL (pipeline_lifecycle): all chats identical\n");
        return false;
    }
    std::printf("  PASS: pipeline lifecycle (staggered finishes + late joiner + mid-run cancel)\n");
    return true;
}

inline bool test_pipeline_kv_features_and_error(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_kv_features_and_error: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline + --kv-resident lazy + kvarn65 + --kv-idx q8 + error isolation...\n");

    NcEngineOpts o_ref, o_pipe;
    o_ref.model_dir = model_dir;
    o_ref.gpu_ids = gids;
    o_ref.split_block = 2;
    o_ref.max_ctx = 64;
    o_ref.max_slots = 4;
    o_ref.max_chunk = 32;
    o_ref.kv_resident = 16;
    o_ref.kv_resident_lazy = true;
    o_ref.kv_resident_chunk = 16;
    o_ref.kv_type = NcKvType::KVARN65;
    o_ref.idx_kv_type = NcIdxKvType::Q8;
    o_ref.quiet = true;
    o_ref.pipeline = false;
    o_pipe = o_ref;
    o_pipe.pipeline = true;

    NcEngine eng_ref, eng_pipe;
    std::string err;
    if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error): load: %s\n", err.c_str());
        return false;
    }

    std::vector<pipe_test_detail::ChatState> cp(4), cr(4);
    for (int c = 0; c < 4; ++c) {
        cp[(size_t)c].slot = c;
        cp[(size_t)c].max_tokens = 8;
        cp[(size_t)c].sampled = (c >= 2);
        cp[(size_t)c].rng.seed(7777ULL + (uint64_t)c * 131ULL);
        for (int j = 0; j < 12 + c; ++j) {
            cp[(size_t)c].prompt.push_back(3 + ((c * 29 + j * 5) % 115));
        }
        cr[(size_t)c] = cp[(size_t)c];
    }
    if (!pipe_test_detail::run_paired_schedule(eng_pipe, eng_ref, cp, cr, -1, 0, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error part A): %s\n", err.c_str());
        return false;
    }
    for (int c = 0; c < 4; ++c) {
        if (cp[(size_t)c].gen != cr[(size_t)c].gen) {
            std::fprintf(stderr, "FAIL (pipeline_kv_error part A): chat %d mismatch\n", c);
            return false;
        }
    }

    // Part B: Runtime stage failures (Stage 1 and Stage 0) + half-stepped checkpoint guard + prefix reuse after failure.
    for (int s = 0; s < 4; ++s) {
        eng_pipe.reset_slot(s);
        eng_ref.reset_slot(s);
    }
    std::vector<std::vector<int>> prompts(4);
    int last_tok[4] = {};
    for (int s = 0; s < 4; ++s) {
        prompts[(size_t)s].resize(20);
        for (int j = 0; j < 20; ++j) prompts[(size_t)s][(size_t)j] = 4 + ((s * 31 + j * 7) % 112);
        int g_p = 0, g_r = 0;
        if (!eng_pipe.forward_tokens_slot(s, prompts[(size_t)s].data(), 20, false, nullptr, &g_p, err) ||
            !eng_ref.forward_tokens_slot(s, prompts[(size_t)s].data(), 20, false, nullptr, &g_r, err) ||
            g_p != g_r) {
            std::fprintf(stderr, "FAIL (pipeline_kv_error part B): prefill slot %d failed/mismatch: %s\n", s, err.c_str());
            return false;
        }
        last_tok[s] = g_p;
    }
    if (!eng_pipe.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error part B): expected checkpoint save on clean slot 0\n");
        return false;
    }

    auto make_2row = [](int s0, int s1, int* toks, int* gout) {
        std::vector<NcBatchItem> v(2);
        v[0].slot = s0; v[0].token_ids = &toks[0]; v[0].count = 1; v[0].out_greedy_id = &gout[0];
        v[1].slot = s1; v[1].token_ids = &toks[1]; v[1].count = 1; v[1].out_greedy_id = &gout[1];
        return v;
    };
    auto run_fresh_prefix_seq = [&](NcEngine& eng, int slot, const std::vector<int>& pr, std::vector<int>& out) -> bool {
        out.clear();
        int tok = 0;
        if (!eng.forward_tokens_slot(slot, pr.data(), (int)pr.size(), false, nullptr, &tok, err)) return false;
        out.push_back(tok);
        for (int step = 0; step < 4; ++step) {
            int nxt = 0;
            if (!eng.forward_tokens_slot(slot, &tok, 1, false, nullptr, &nxt, err)) return false;
            out.push_back(nxt);
            tok = nxt;
        }
        return true;
    };

    // B1: Runtime failure in Stage 1 for Group A ({0,1}) while Group B ({2,3}) succeeds in Stage 0.
    int tokA[2] = {last_tok[0], last_tok[1]};
    int tokB[2] = {last_tok[2], last_tok[3]};
    int gA[2] = {0, 0}, gB[2] = {0, 0};
    auto itemsA = make_2row(0, 1, tokA, gA);
    auto itemsB = make_2row(2, 3, tokB, gB);
    if (!eng_pipe.pipeline_launch_stage0(itemsA, 0, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): prime A failed: %s\n", err.c_str());
        return false;
    }
    bool s0_ok = true, s1_ok = true;
    std::string s0_err, s1_err;
    eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
    if (!s0_ok) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): prime A s0_ok=false: %s\n", s0_err.c_str());
        return false;
    }
    if (eng_pipe.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): half-stepped slot 0 must not save checkpoint\n");
        return false;
    }

    eng_pipe.pipeline_inject_stage_error_once(1);
    if (!eng_pipe.pipeline_launch_stage1(itemsA, 0, err) ||
        !eng_pipe.pipeline_launch_stage0(itemsB, 1, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): launch failed: %s\n", err.c_str());
        return false;
    }
    eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
    if (s1_ok || !s0_ok) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): expected s1_ok=false & s0_ok=true (got %d, %d)\n",
                     (int)s1_ok, (int)s0_ok);
        return false;
    }
    if (eng_pipe.slot_pos(0) != 0 || eng_pipe.slot_pos(1) != 0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): failed Stage 1 slots were not reset (pos=%d,%d)\n",
                     eng_pipe.slot_pos(0), eng_pipe.slot_pos(1));
        return false;
    }
    if (eng_pipe.save_prefix_checkpoint_slot(2)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): half-stepped slot 2 must not save checkpoint\n");
        return false;
    }
    // Surviving Group B completes Stage 1 and matches 2-row reference bit-for-bit.
    if (!eng_pipe.pipeline_launch_stage1(itemsB, 1, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): finish B s1 launch failed: %s\n", err.c_str());
        return false;
    }
    eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
    if (!s1_ok || !eng_pipe.pipeline_collect_logits(itemsB, 1, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): surviving B failed: %s %s\n", s1_err.c_str(), err.c_str());
        return false;
    }
    int ref_gB[2] = {0, 0};
    auto refB = make_2row(2, 3, tokB, ref_gB);
    if (!eng_ref.forward_batch(refB, err) || gB[0] != ref_gB[0] || gB[1] != ref_gB[1]) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): surviving Group B tokens differ from reference\n");
        return false;
    }
    last_tok[2] = gB[0];
    last_tok[3] = gB[1];

    // Re-send exact same prefix to failed slot 0 via reuse_prefix_slot: must equal a fresh run bit-for-bit.
    const int reused_b1 = eng_pipe.reuse_prefix_slot(0, prompts[0].data(), (int)prompts[0].size(), err);
    if (reused_b1 != 0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): expected reuse_prefix_slot=0 after Stage 1 failure, got %d\n", reused_b1);
        return false;
    }
    std::vector<int> pipe_fresh0, ref_fresh0;
    eng_ref.reset_slot(0);
    if (!run_fresh_prefix_seq(eng_pipe, 0, prompts[0], pipe_fresh0) ||
        !run_fresh_prefix_seq(eng_ref, 0, prompts[0], ref_fresh0) ||
        pipe_fresh0 != ref_fresh0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B1): post-Stage-1-failure prefix reuse differs from fresh run\n");
        return false;
    }

    // B2: Runtime failure in Stage 0 for Group B ({0,1}) while Group A ({2,3}) succeeds in Stage 1.
    tokB[0] = last_tok[2]; tokB[1] = last_tok[3];
    gB[0] = gB[1] = 0;
    itemsB = make_2row(2, 3, tokB, gB);
    if (!eng_pipe.pipeline_launch_stage0(itemsB, 0, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): prime {2,3} failed: %s\n", err.c_str());
        return false;
    }
    eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
    if (!s0_ok) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): prime {2,3} s0_ok=false: %s\n", s0_err.c_str());
        return false;
    }
    tokA[0] = pipe_fresh0.back(); tokA[1] = last_tok[1];
    gA[0] = gA[1] = 0;
    itemsA = make_2row(0, 1, tokA, gA);
    eng_pipe.pipeline_inject_stage_error_once(0);
    if (!eng_pipe.pipeline_launch_stage1(itemsB, 0, err) ||
        !eng_pipe.pipeline_launch_stage0(itemsA, 1, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): launch failed: %s\n", err.c_str());
        return false;
    }
    eng_pipe.pipeline_wait_stages(s0_ok, s0_err, s1_ok, s1_err);
    if (s0_ok || !s1_ok || !eng_pipe.pipeline_collect_logits(itemsB, 0, err)) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): expected s0_ok=false & s1_ok=true (got %d, %d)\n",
                     (int)s0_ok, (int)s1_ok);
        return false;
    }
    ref_gB[0] = ref_gB[1] = 0;
    refB = make_2row(2, 3, tokB, ref_gB);
    if (!eng_ref.forward_batch(refB, err) || gB[0] != ref_gB[0] || gB[1] != ref_gB[1]) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): surviving {2,3} tokens differ from reference\n");
        return false;
    }
    if (eng_pipe.slot_pos(0) != 0 || eng_pipe.slot_pos(1) != 0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): failed Stage 0 slots were not reset (pos=%d,%d)\n",
                     eng_pipe.slot_pos(0), eng_pipe.slot_pos(1));
        return false;
    }
    const int reused_b2 = eng_pipe.reuse_prefix_slot(0, prompts[0].data(), (int)prompts[0].size(), err);
    if (reused_b2 != 0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): expected reuse_prefix_slot=0 after Stage 0 failure, got %d\n", reused_b2);
        return false;
    }
    std::vector<int> pipe_fresh0_b2;
    if (!run_fresh_prefix_seq(eng_pipe, 0, prompts[0], pipe_fresh0_b2) || pipe_fresh0_b2 != ref_fresh0) {
        std::fprintf(stderr, "FAIL (pipeline_kv_error B2): post-Stage-0-failure prefix reuse differs from fresh run\n");
        return false;
    }

    std::printf("  PASS: pipeline + MoE/DSA + kv-resident lazy + kvarn65 + kv-idx q8 + runtime failure recovery\n");
    return true;
}

// A prompt in several pieces on two cards, card 1 late: piece k + 1 must not overwrite piece k before card 1 has it.
inline bool test_prompt_pieces_late_card1(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP prompt_pieces_late_card1: no CUDA GPU available\n");
        return true;
    }
    NcEngineOpts opts;
    opts.model_dir = model_dir;
    opts.gpu_ids = gids;
    opts.split_block = 1;
    opts.max_ctx = 512;
    opts.max_slots = 2;
    opts.max_chunk = 64;
    opts.quiet = true;
    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (prompt_pieces_late_card1): load: %s\n", err.c_str());
        return false;
    }
    const int V = eng.config().vocab_size;
    std::vector<int> toks(64 * 6);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = 1 + (int)((i * 13 + 5) % (size_t)(V - 2));
    std::vector<float> want, got;
    for (int late = 0; late < 2; ++late) {
        eng.debug_set_streams_in_delay_ms(late ? 8 : 0);
        eng.reset_slot(0);
        if (!eng.forward_tokens(toks.data(), (int)toks.size(), true, late ? &got : &want, nullptr, err)) {
            std::fprintf(stderr, "FAIL (prompt_pieces_late_card1): forward: %s\n", err.c_str());
            return false;
        }
    }
    if (want != got) {
        std::fprintf(stderr, "FAIL (prompt_pieces_late_card1): a late card 1 changed the result\n");
        return false;
    }
    std::printf("[nc_batch_test] PASS prompt_pieces_late_card1 (%s)\n", two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");
    return true;
}

inline bool test_pipeline_fallbacks(const std::string& model_dir, const std::string& mtp_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_fallbacks: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline fallback gating (1 GPU, lookup, MTP)...\n");

    auto check_inactive = [&](NcEngineOpts o, const char* label) -> bool {
        o.pipeline = true;
        o.quiet = true;
        o.max_ctx = 64;
        o.max_slots = 2;
        o.max_chunk = 32;
        NcEngine eng;
        std::string err;
        if (!eng.load(o, err)) {
            std::fprintf(stderr, "FAIL (pipeline_fallbacks %s): load: %s\n", label, err.c_str());
            return false;
        }
        if (eng.pipeline_active()) {
            std::fprintf(stderr, "FAIL (pipeline_fallbacks %s): expected pipeline_active() == false\n", label);
            return false;
        }
        return true;
    };

    {
        NcEngineOpts o;
        o.model_dir = model_dir;
        o.gpu_ids = {0};
        if (!check_inactive(o, "1-gpu")) return false;
    }
    {
        NcEngineOpts o;
        o.model_dir = model_dir;
        o.gpu_ids = gids;
        o.split_block = 1;
        o.lookup_min_match = 3;
        if (!check_inactive(o, "lookup")) return false;
    }
    {
        NcEngineOpts o;
        o.model_dir = mtp_dir;
        o.gpu_ids = gids;
        o.split_block = 1;
        o.load_mtp = true;
        if (!check_inactive(o, "mtp")) return false;
    }
    std::printf("  PASS: pipeline fallback gating\n");
    return true;
}


// ---- Prefill KV scratch staging tests (--kv-resident T > 8) ----

inline bool test_pipeline_prefill_piece_counts_and_kv(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_piece_counts_and_kv: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill parity (1,2,3,5+tail pieces; bf16/q8_0/kvarn65; kv-resident on/off; %s)...\n",
                two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");

    constexpr int kPiece = 128;
    constexpr int kMaxCtx = 768;
    auto make_prompt = [](int n, int seed) {
        std::vector<int> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = 1 + ((seed + i * 11 + (i / 17) * 5) % 120);
        return v;
    };

    auto run_case = [&](NcKvType kv_type, int kv_res, const std::vector<int>& lengths) -> bool {
        const char* kv_name = nc_kv_type_name(kv_type);
        NcEngineOpts o_ref;
        o_ref.model_dir = model_dir;
        o_ref.gpu_ids = gids;
        o_ref.split_block = 2;
        o_ref.max_ctx = kMaxCtx;
        o_ref.max_slots = 2;
        o_ref.max_chunk = kPiece;
        o_ref.kv_type = kv_type;
        o_ref.kv_resident = kv_res;
        o_ref.kv_resident_lazy = (kv_res > 0);
        o_ref.kv_resident_chunk = 128;
        o_ref.quiet = true;
        o_ref.pipeline = false;

        NcEngineOpts o_pipe = o_ref;
        o_pipe.pipeline = true;

        NcEngine eng_ref, eng_pipe;
        std::string err;
        if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d): load: %s\n", kv_name, kv_res, err.c_str());
            return false;
        }
        if (!eng_pipe.pipeline_active() || eng_pipe.pipeline_prefill_piece() != kPiece) {
            std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d): pipeline not active or piece=%d != %d\n",
                         kv_name, kv_res, eng_pipe.pipeline_prefill_piece(), kPiece);
            return false;
        }

        std::vector<float> prev_lg;
        for (size_t li = 0; li < lengths.size(); ++li) {
            const int len = lengths[li];
            const std::vector<int> prompt = make_prompt(len, 17 + (int)li * 31);
            eng_ref.reset_slot(0);
            eng_pipe.reset_slot(0);

            const uint64_t ticks_before = eng_pipe.pipeline_prefill_overlap_ticks();
            std::vector<float> lg_ref, lg_pipe;
            int g_ref = -1, g_pipe = -1;
            if (!eng_ref.forward_tokens_slot(0, prompt.data(), len, true, &lg_ref, &g_ref, err) ||
                !eng_pipe.forward_tokens_slot(0, prompt.data(), len, true, &lg_pipe, &g_pipe, err)) {
                std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d): prefill: %s\n",
                             kv_name, kv_res, len, err.c_str());
                return false;
            }
            const uint64_t ticks_delta = eng_pipe.pipeline_prefill_overlap_ticks() - ticks_before;
            const int n_pieces = (len + kPiece - 1) / kPiece;
            const uint64_t want_ticks = (n_pieces >= 2) ? (uint64_t)(n_pieces - 1) : 0u;
            if (ticks_delta != want_ticks) {
                std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d): overlap ticks=%llu != %llu\n",
                             kv_name, kv_res, len,
                             (unsigned long long)ticks_delta, (unsigned long long)want_ticks);
                return false;
            }
            if (lg_ref.size() != lg_pipe.size() ||
                std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 ||
                g_ref != g_pipe) {
                std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d): prefill logits mismatch (greedy %d vs %d)\n",
                             kv_name, kv_res, len, g_pipe, g_ref);
                return false;
            }
            if (!prev_lg.empty() &&
                std::memcmp(prev_lg.data(), lg_pipe.data(), lg_pipe.size() * sizeof(float)) == 0) {
                std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d): logits identical to prior length\n",
                             kv_name, kv_res, len);
                return false;
            }
            prev_lg = lg_pipe;

            // Follow with 4 greedy decode steps to verify KV cache and GDP state parity.
            int tok = g_pipe;
            for (int step = 0; step < 4; ++step) {
                std::vector<float> dr, dp;
                int nr = -1, np = -1;
                if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
                    !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
                    std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d step=%d): decode: %s\n",
                                 kv_name, kv_res, len, step, err.c_str());
                    return false;
                }
                if (dr.size() != dp.size() ||
                    std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 ||
                    nr != np) {
                    std::fprintf(stderr, "FAIL (pf_parity kv=%s res=%d len=%d step=%d): decode mismatch (%d vs %d)\n",
                                 kv_name, kv_res, len, step, np, nr);
                    return false;
                }
                tok = np;
            }
        }
        return true;
    };

    // 1, 1+1tail, 2, 3, and 5 pieces + odd tail (659 > 512) on BF16 VRAM.
    if (!run_case(NcKvType::BF16, 0, {128, 129, 256, 384, 659})) return false;
    // 5 pieces + odd tail (> 512 so KVarN65 reads sealed groups) across BF16/Q8_0/KVARN65 and kv-resident on/off.
    if (!run_case(NcKvType::BF16,    32, {659})) return false;
    if (!run_case(NcKvType::Q8_0,     0, {659})) return false;
    if (!run_case(NcKvType::Q8_0,    32, {659})) return false;
    if (!run_case(NcKvType::KVARN65,  0, {659})) return false;
    if (!run_case(NcKvType::KVARN65, 32, {659})) return false;

    std::printf("  PASS: pipeline prefill parity (1/2/3/5+tail pieces; bf16/q8_0/kvarn65; kv-resident on/off)\n");
    return true;
}

// A pipelined read that set_prefill_yield ends early must leave the slot as if only the read pieces had been sent.
inline bool test_pipeline_prefill_yield(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_yield: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill ended early...\n");
    constexpr int kPiece = 128, kLen = 659;
    NcEngineOpts o;
    o.model_dir = model_dir;
    o.gpu_ids = gids;
    o.split_block = 2;
    o.max_ctx = 768;
    o.max_slots = 2;
    o.max_chunk = kPiece;
    o.kv_type = NcKvType::KVARN65;
    o.quiet = true;
    NcEngineOpts op = o;
    op.pipeline = true;
    NcEngine ref, eng;
    std::string err;
    if (!ref.load(o, err) || !eng.load(op, err)) { std::fprintf(stderr, "FAIL (pf_yield): load: %s\n", err.c_str()); return false; }
    std::vector<int> prompt((size_t)kLen);
    for (int i = 0; i < kLen; ++i) prompt[(size_t)i] = 1 + ((29 + i * 11 + (i / 17) * 5) % 120);
    std::vector<float> want;
    int gw = -1;
    if (!ref.forward_tokens_slot(0, prompt.data(), kLen, true, &want, &gw, err)) return false;
    for (int stop_after = 1; stop_after <= 5; ++stop_after) {
        eng.reset_slot(0);
        int calls = 0;
        eng.set_prefill_yield([&]() { return ++calls == stop_after; });
        std::vector<float> got;
        int gg = -1;
        if (!eng.forward_tokens_slot(0, prompt.data(), kLen, true, &got, &gg, err)) { std::fprintf(stderr, "FAIL (pf_yield): %s\n", err.c_str()); return false; }
        eng.set_prefill_yield({});
        int pos = eng.slot_pos(0);
        if (pos != stop_after * kPiece) {
            std::fprintf(stderr, "FAIL (pf_yield): read %d tokens, want %d\n", pos, stop_after * kPiece);
            return false;
        }
        if (eng.slot_tokens(0) != std::vector<int>(prompt.begin(), prompt.begin() + pos)) {
            std::fprintf(stderr, "FAIL (pf_yield): token list doesn't match the %d tokens read\n", pos);
            return false;
        }
        if (stop_after == 2) {  // the cache must not claim tokens that were never read
            const int kept = eng.reuse_prefix_slot(0, prompt.data(), kLen, err);
            if (kept < 0 || kept > pos || eng.slot_pos(0) != kept) {
                std::fprintf(stderr, "FAIL (pf_yield): reuse kept %d of %d read tokens (pos %d)\n", kept, pos, eng.slot_pos(0));
                return false;
            }
            pos = kept;
        }
        const std::vector<int> other = {3, 4, 5};
        if (!eng.forward_tokens_slot(1, other.data(), 3, false, nullptr, nullptr, err)) return false;
        if (!eng.forward_tokens_slot(0, prompt.data() + pos, kLen - pos, true, &got, &gg, err)) { std::fprintf(stderr, "FAIL (pf_yield): rest: %s\n", err.c_str()); return false; }
        if (eng.slot_pos(0) != kLen || gg != gw || got.size() != want.size() ||
            std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL (pf_yield): logits differ after ending at %d (greedy %d vs %d)\n", pos, gg, gw);
            return false;
        }
        eng.reset_slot(1);
    }
    std::printf("  PASS: pipeline prefill ended early\n");
    return true;
}

inline bool test_pipeline_prefill_multiturn_and_image(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_multiturn_and_image: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill multi-turn prefix reuse + image embeddings (%s)...\n",
                two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");

    constexpr int kPiece = 128;
    NcEngineOpts o_ref;
    o_ref.model_dir = model_dir;
    o_ref.gpu_ids = gids;
    o_ref.split_block = 2;
    o_ref.max_ctx = 768;
    o_ref.max_slots = 2;
    o_ref.max_chunk = kPiece;
    o_ref.quiet = true;
    o_ref.pipeline = false;

    NcEngineOpts o_pipe = o_ref;
    o_pipe.pipeline = true;

    NcEngine eng_ref, eng_pipe;
    std::string err;
    if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_multiturn_img): load: %s\n", err.c_str());
        return false;
    }

    // Part A: Turn 1 overlapped prefill (275 = 2*128 + 19), 4 decode steps, then Turn 2 overlapped prefill (269 = 2*128 + 13) + 4 decode steps.
    std::vector<int> turn1(275), turn2(269);
    for (int i = 0; i < (int)turn1.size(); ++i) turn1[(size_t)i] = 1 + ((i * 13 + 7) % 120);
    for (int i = 0; i < (int)turn2.size(); ++i) turn2[(size_t)i] = 1 + ((i * 19 + 3) % 120);

    std::vector<float> lg_ref, lg_pipe;
    int g_ref = -1, g_pipe = -1;
    uint64_t t0 = eng_pipe.pipeline_prefill_overlap_ticks();
    if (!eng_ref.forward_tokens_slot(0, turn1.data(), (int)turn1.size(), true, &lg_ref, &g_ref, err) ||
        !eng_pipe.forward_tokens_slot(0, turn1.data(), (int)turn1.size(), true, &lg_pipe, &g_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_multiturn): turn1: %s\n", err.c_str());
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
        std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
        std::fprintf(stderr, "FAIL (pf_multiturn): turn1 mismatch\n");
        return false;
    }
    int tok = g_pipe;
    for (int step = 0; step < 4; ++step) {
        std::vector<float> dr, dp;
        int nr = -1, np = -1;
        if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
            !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
            std::fprintf(stderr, "FAIL (pf_multiturn): turn1 decode %d: %s\n", step, err.c_str());
            return false;
        }
        if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
            std::fprintf(stderr, "FAIL (pf_multiturn): turn1 decode %d mismatch\n", step);
            return false;
        }
        tok = np;
    }

    // Second prompt step starting from non-zero cur_pos (279).
    t0 = eng_pipe.pipeline_prefill_overlap_ticks();
    if (!eng_ref.forward_tokens_slot(0, turn2.data(), (int)turn2.size(), true, &lg_ref, &g_ref, err) ||
        !eng_pipe.forward_tokens_slot(0, turn2.data(), (int)turn2.size(), true, &lg_pipe, &g_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_multiturn): turn2: %s\n", err.c_str());
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
        eng_pipe.slot_pos(0) != (int)turn1.size() + 4 + (int)turn2.size() ||
        std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
        std::fprintf(stderr, "FAIL (pf_multiturn): turn2 mismatch (pos=%d)\n", eng_pipe.slot_pos(0));
        return false;
    }
    tok = g_pipe;
    for (int step = 0; step < 4; ++step) {
        std::vector<float> dr, dp;
        int nr = -1, np = -1;
        if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
            !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
            std::fprintf(stderr, "FAIL (pf_multiturn): turn2 decode %d: %s\n", step, err.c_str());
            return false;
        }
        if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
            std::fprintf(stderr, "FAIL (pf_multiturn): turn2 decode %d mismatch\n", step);
            return false;
        }
        tok = np;
    }

    // Part B: Picture-style BF16 embedding prompt on slot 1 (300 = 2*128 + 44, 3 pieces -> 2 overlap ticks).
    const int H = eng_pipe.config().dim;
    const int n_img = 300;
    std::vector<uint16_t> emb((size_t)n_img * (size_t)H);
    for (int t = 0; t < n_img; ++t) {
        for (int j = 0; j < H; ++j) {
            const float val = 0.05f * (float)(((t * 31 + j * 17) % 23) - 11);
            emb[(size_t)t * (size_t)H + (size_t)j] = batch_test_detail::f32_to_bf16(val);
        }
    }
    t0 = eng_pipe.pipeline_prefill_overlap_ticks();
    if (!eng_ref.forward_embeddings_bf16_slot(1, emb.data(), n_img, true, &lg_ref, &g_ref, err) ||
        !eng_pipe.forward_embeddings_bf16_slot(1, emb.data(), n_img, true, &lg_pipe, &g_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_image): emb prefill: %s\n", err.c_str());
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
        std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
        std::fprintf(stderr, "FAIL (pf_image): emb prefill mismatch\n");
        return false;
    }
    tok = g_pipe;
    for (int step = 0; step < 4; ++step) {
        std::vector<float> dr, dp;
        int nr = -1, np = -1;
        if (!eng_ref.forward_tokens_slot(1, &tok, 1, true, &dr, &nr, err) ||
            !eng_pipe.forward_tokens_slot(1, &tok, 1, true, &dp, &np, err)) {
            std::fprintf(stderr, "FAIL (pf_image): decode %d: %s\n", step, err.c_str());
            return false;
        }
        if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
            std::fprintf(stderr, "FAIL (pf_image): decode %d mismatch\n", step);
            return false;
        }
        tok = np;
    }

    std::printf("  PASS: pipeline prefill multi-turn prefix reuse + image embeddings\n");
    return true;
}

inline bool test_pipeline_prefill_error_recovery(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_error_recovery: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill injected error recovery (stage 0 & stage 1, %s)...\n",
                two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");

    constexpr int kPiece = 128;
    NcEngineOpts o_ref;
    o_ref.model_dir = model_dir;
    o_ref.gpu_ids = gids;
    o_ref.split_block = 2;
    o_ref.max_ctx = 512;
    o_ref.max_slots = 2;
    o_ref.max_chunk = kPiece;
    o_ref.quiet = true;
    o_ref.pipeline = false;

    NcEngineOpts o_pipe = o_ref;
    o_pipe.pipeline = true;

    NcEngine eng_ref, eng_pipe;
    std::string err;
    if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_err): load: %s\n", err.c_str());
        return false;
    }

    std::vector<int> seed_p(64), fail_p(260), fresh_p(300), s1_p(150);
    for (int i = 0; i < (int)seed_p.size(); ++i)  seed_p[(size_t)i]  = 1 + ((i * 17 + 5) % 120);
    for (int i = 0; i < (int)fail_p.size(); ++i)  fail_p[(size_t)i]  = 1 + ((i * 23 + 9) % 120);
    for (int i = 0; i < (int)fresh_p.size(); ++i) fresh_p[(size_t)i] = 1 + ((i * 29 + 11) % 120);
    for (int i = 0; i < (int)s1_p.size(); ++i)    s1_p[(size_t)i]    = 1 + ((i * 31 + 3) % 120);

    // Keep a second chat alive in slot 1 across both injected failures on slot 0.
    std::vector<float> s1_lg_ref, s1_lg_pipe;
    int s1_tok_ref = -1, s1_tok_pipe = -1;
    if (!eng_ref.forward_tokens_slot(1, s1_p.data(), (int)s1_p.size(), true, &s1_lg_ref, &s1_tok_ref, err) ||
        !eng_pipe.forward_tokens_slot(1, s1_p.data(), (int)s1_p.size(), true, &s1_lg_pipe, &s1_tok_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_err): slot 1 init prefill failed: %s\n", err.c_str());
        return false;
    }
    if (std::memcmp(s1_lg_ref.data(), s1_lg_pipe.data(), s1_lg_ref.size() * sizeof(float)) != 0 ||
        s1_tok_ref != s1_tok_pipe) {
        std::fprintf(stderr, "FAIL (pf_err): slot 1 init mismatch\n");
        return false;
    }
    int s1_tok = s1_tok_pipe;

    for (int fail_stage = 0; fail_stage < 2; ++fail_stage) {
        // Advance slot 0 past position 0 (prompt + 3 decode steps) before injecting the error.
        int seed_tok = -1;
        if (!eng_pipe.forward_tokens_slot(0, seed_p.data(), (int)seed_p.size(), false, nullptr, &seed_tok, err)) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): seed prefill failed: %s\n", fail_stage, err.c_str());
            return false;
        }
        for (int step = 0; step < 3; ++step) {
            int next_tok = -1;
            if (!eng_pipe.forward_tokens_slot(0, &seed_tok, 1, false, nullptr, &next_tok, err)) {
                std::fprintf(stderr, "FAIL (pf_err stage=%d): seed decode %d failed: %s\n", fail_stage, step, err.c_str());
                return false;
            }
            seed_tok = next_tok;
        }
        if (eng_pipe.slot_pos(0) != (int)seed_p.size() + 3) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): unexpected seed pos %d\n", fail_stage, eng_pipe.slot_pos(0));
            return false;
        }

        eng_pipe.pipeline_inject_stage_error_once(fail_stage);
        std::vector<float> lg_bad;
        int g_bad = -1;
        err.clear();
        const bool ok_bad = eng_pipe.forward_tokens_slot(0, fail_p.data(), (int)fail_p.size(), true, &lg_bad, &g_bad, err);
        if (ok_bad || err.empty()) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): expected failure, got ok=%d err='%s'\n",
                         fail_stage, (int)ok_bad, err.c_str());
            return false;
        }
        if (eng_pipe.slot_pos(0) != 0) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): slot_pos=%d != 0 after error\n",
                         fail_stage, eng_pipe.slot_pos(0));
            return false;
        }

        // Do NOT call eng_pipe.reset_slot(0); fail_and_reset() must leave slot 0 clean for immediate reuse.
        eng_ref.reset_slot(0);
        const uint64_t t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        std::vector<float> lg_ref, lg_pipe;
        int g_ref = -1, g_pipe = -1;
        if (!eng_ref.forward_tokens_slot(0, fresh_p.data(), (int)fresh_p.size(), true, &lg_ref, &g_ref, err) ||
            !eng_pipe.forward_tokens_slot(0, fresh_p.data(), (int)fresh_p.size(), true, &lg_pipe, &g_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): recovery prefill failed: %s\n", fail_stage, err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
            std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
            std::fprintf(stderr, "FAIL (pf_err stage=%d): recovery logits mismatch\n", fail_stage);
            return false;
        }
        int tok = g_pipe;
        for (int step = 0; step < 4; ++step) {
            std::vector<float> dr, dp;
            int nr = -1, np = -1;
            if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
                !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
                std::fprintf(stderr, "FAIL (pf_err stage=%d): recovery decode %d failed: %s\n",
                             fail_stage, step, err.c_str());
                return false;
            }
            if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
                std::fprintf(stderr, "FAIL (pf_err stage=%d): recovery decode %d mismatch\n", fail_stage, step);
                return false;
            }
            tok = np;
        }

        // Verify live chat in slot 1 is completely untouched by slot 0's error and automatic reset.
        for (int step = 0; step < 2; ++step) {
            std::vector<float> dr, dp;
            int nr = -1, np = -1;
            if (!eng_ref.forward_tokens_slot(1, &s1_tok, 1, true, &dr, &nr, err) ||
                !eng_pipe.forward_tokens_slot(1, &s1_tok, 1, true, &dp, &np, err)) {
                std::fprintf(stderr, "FAIL (pf_err stage=%d): slot 1 decode %d failed: %s\n",
                             fail_stage, step, err.c_str());
                return false;
            }
            if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
                std::fprintf(stderr, "FAIL (pf_err stage=%d): slot 1 decode %d mismatch\n", fail_stage, step);
                return false;
            }
            s1_tok = np;
        }
        eng_pipe.reset_slot(0);
    }

    std::printf("  PASS: pipeline prefill injected error recovery (stage 0 & stage 1)\n");
    return true;
}


inline bool test_pipeline_prefill_alias_and_call_modes(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_alias_and_call_modes: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill aliased 4096-chunk buffers + call modes (%s)...\n",
                two_phys ? "2 physical GPUs" : "2 stages on 1 GPU");

    // Part A: max_chunk = 4096 so 2 * stream_rows (2 * 2048) <= max_chunk aliases both halves of g1.d_streams / h_streams_bridge.
    {
        NcEngineOpts o_ref;
        o_ref.model_dir = model_dir;
        o_ref.gpu_ids = gids;
        o_ref.split_block = 2;
        o_ref.max_ctx = 5200;
        o_ref.max_slots = 1;
        o_ref.max_chunk = 2048;
        o_ref.quiet = true;
        o_ref.pipeline = false;

        NcEngineOpts o_pipe = o_ref;
        o_pipe.max_chunk = 4096;
        o_pipe.pipeline = true;

        NcEngine eng_ref, eng_pipe;
        std::string err;
        if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_alias_4096): load: %s\n", err.c_str());
            return false;
        }
        if (!eng_pipe.pipeline_active() || eng_pipe.pipeline_prefill_piece() != 2048) {
            std::fprintf(stderr, "FAIL (pf_alias_4096): piece=%d != 2048\n", eng_pipe.pipeline_prefill_piece());
            return false;
        }

        const int n_tok = 5000;  // 2048 + 2048 + 904 = 3 pieces -> 2 overlap ticks (exercises both aliased halves)
        std::vector<int> prompt((size_t)n_tok);
        for (int i = 0; i < n_tok; ++i) prompt[(size_t)i] = 1 + ((i * 37 + (i / 29) * 13) % 120);

        const uint64_t t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        std::vector<float> lg_ref, lg_pipe;
        int g_ref = -1, g_pipe = -1;
        if (!eng_ref.forward_tokens_slot(0, prompt.data(), n_tok, true, &lg_ref, &g_ref, err) ||
            !eng_pipe.forward_tokens_slot(0, prompt.data(), n_tok, true, &lg_pipe, &g_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_alias_4096): prefill: %s\n", err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
            std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
            std::fprintf(stderr, "FAIL (pf_alias_4096): prefill logits mismatch\n");
            return false;
        }
        int tok = g_pipe;
        for (int step = 0; step < 4; ++step) {
            std::vector<float> dr, dp;
            int nr = -1, np = -1;
            if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
                !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
                std::fprintf(stderr, "FAIL (pf_alias_4096): decode %d: %s\n", step, err.c_str());
                return false;
            }
            if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
                std::fprintf(stderr, "FAIL (pf_alias_4096): decode %d mismatch\n", step);
                return false;
            }
            tok = np;
        }
    }

    // Part B: greedy-only, middle-step (no logits/id) + normal step, and forward_and_sample_slot (temp > 0, fixed seed).
    {
        constexpr int kPiece = 128;
        NcEngineOpts o_ref;
        o_ref.model_dir = model_dir;
        o_ref.gpu_ids = gids;
        o_ref.split_block = 2;
        o_ref.max_ctx = 512;
        o_ref.max_slots = 1;
        o_ref.max_chunk = kPiece;
        o_ref.quiet = true;
        o_ref.pipeline = false;

        NcEngineOpts o_pipe = o_ref;
        o_pipe.pipeline = true;

        NcEngine eng_ref, eng_pipe;
        std::string err;
        if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_call_modes): load: %s\n", err.c_str());
            return false;
        }

        std::vector<int> p1(260), p2(140);
        for (int i = 0; i < (int)p1.size(); ++i) p1[(size_t)i] = 1 + ((i * 19 + 7) % 120);
        for (int i = 0; i < (int)p2.size(); ++i) p2[(size_t)i] = 1 + ((i * 23 + 11) % 120);

        // 1) need_full_logits = false with only greedy id.
        uint64_t t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        int g_ref = -1, g_pipe = -1;
        if (!eng_ref.forward_tokens_slot(0, p1.data(), (int)p1.size(), false, nullptr, &g_ref, err) ||
            !eng_pipe.forward_tokens_slot(0, p1.data(), (int)p1.size(), false, nullptr, &g_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_call_modes greedy_only): %s\n", err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u || g_ref != g_pipe) {
            std::fprintf(stderr, "FAIL (pf_call_modes greedy_only): mismatch (%d vs %d)\n", g_pipe, g_ref);
            return false;
        }
        int tok = g_pipe;
        for (int step = 0; step < 2; ++step) {
            std::vector<float> dr, dp;
            int nr = -1, np = -1;
            if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
                !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
                std::fprintf(stderr, "FAIL (pf_call_modes greedy_only decode %d): %s\n", step, err.c_str());
                return false;
            }
            if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
                std::fprintf(stderr, "FAIL (pf_call_modes greedy_only decode %d): mismatch\n", step);
                return false;
            }
            tok = np;
        }

        // 2) Middle server step (neither logits nor greedy id) followed by a normal step.
        eng_ref.reset_slot(0);
        eng_pipe.reset_slot(0);
        t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        if (!eng_ref.forward_tokens_slot(0, p1.data(), (int)p1.size(), false, nullptr, nullptr, err) ||
            !eng_pipe.forward_tokens_slot(0, p1.data(), (int)p1.size(), false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "FAIL (pf_call_modes middle_step): %s\n", err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u || eng_pipe.slot_pos(0) != (int)p1.size()) {
            std::fprintf(stderr, "FAIL (pf_call_modes middle_step): ticks or pos mismatch\n");
            return false;
        }
        std::vector<float> lg_ref, lg_pipe;
        g_ref = -1; g_pipe = -1;
        t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        if (!eng_ref.forward_tokens_slot(0, p2.data(), (int)p2.size(), true, &lg_ref, &g_ref, err) ||
            !eng_pipe.forward_tokens_slot(0, p2.data(), (int)p2.size(), true, &lg_pipe, &g_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_call_modes after_middle): %s\n", err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 1u ||
            std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
            std::fprintf(stderr, "FAIL (pf_call_modes after_middle): mismatch\n");
            return false;
        }

        // 3) forward_and_sample_slot with temperature > 0 and fixed seed.
        eng_ref.reset_slot(0);
        eng_pipe.reset_slot(0);
        t0 = eng_pipe.pipeline_prefill_overlap_ticks();
        int s_ref = -1, s_pipe = -1;
        constexpr uint64_t kSeed = 123456789ULL;
        if (!eng_ref.forward_and_sample_slot(0, p1.data(), (int)p1.size(), 0.8f, 0.9f, 0.05f, 40, kSeed, &s_ref, err) ||
            !eng_pipe.forward_and_sample_slot(0, p1.data(), (int)p1.size(), 0.8f, 0.9f, 0.05f, 40, kSeed, &s_pipe, err)) {
            std::fprintf(stderr, "FAIL (pf_call_modes sample): %s\n", err.c_str());
            return false;
        }
        if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u || s_ref != s_pipe) {
            std::fprintf(stderr, "FAIL (pf_call_modes sample): mismatch (%d vs %d)\n", s_pipe, s_ref);
            return false;
        }
        tok = s_pipe;
        for (int step = 0; step < 2; ++step) {
            std::vector<float> dr, dp;
            int nr = -1, np = -1;
            if (!eng_ref.forward_tokens_slot(0, &tok, 1, true, &dr, &nr, err) ||
                !eng_pipe.forward_tokens_slot(0, &tok, 1, true, &dp, &np, err)) {
                std::fprintf(stderr, "FAIL (pf_call_modes sample decode %d): %s\n", step, err.c_str());
                return false;
            }
            if (std::memcmp(dr.data(), dp.data(), dr.size() * sizeof(float)) != 0 || nr != np) {
                std::fprintf(stderr, "FAIL (pf_call_modes sample decode %d): mismatch\n", step);
                return false;
            }
            tok = np;
        }
    }

    std::printf("  PASS: pipeline prefill aliased 2048-chunk buffers + call modes\n");
    return true;
}

inline bool test_pipeline_prefill_double_buf_and_short_tail(const std::string& model_dir) {
    bool two_phys = false;
    const auto gids = pipe_test_detail::pick_pipeline_gpu_ids(two_phys);
    if (gids.empty()) {
        std::printf("[nc_batch_test] SKIP pipeline_prefill_double_buf_and_short_tail: no CUDA GPU available\n");
        return true;
    }
    std::printf("[nc_batch_test] pipeline prefill double-buffered staging (multi-piece + short tail + 1-piece + swap negative)...\n");

    constexpr int kPiece = 128;
    NcEngineOpts o_ref;
    o_ref.model_dir = model_dir;
    o_ref.gpu_ids = gids;
    o_ref.split_block = 2;
    o_ref.max_ctx = 512;
    o_ref.max_slots = 1;
    o_ref.max_chunk = kPiece;
    o_ref.quiet = true;
    o_ref.pipeline = false;

    NcEngineOpts o_pipe = o_ref;
    o_pipe.pipeline = true;

    NcEngine eng_ref, eng_pipe;
    std::string err;
    if (!eng_ref.load(o_ref, err) || !eng_pipe.load(o_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_dblbuf): load: %s\n", err.c_str());
        return false;
    }

    // 1. Multi-piece prompt with short last piece (300 = 128 + 128 + 44)
    std::vector<int> p_multi(300);
    for (int i = 0; i < (int)p_multi.size(); ++i) p_multi[(size_t)i] = 1 + ((i * 19 + 7) % 120);
    std::vector<float> lg_ref, lg_pipe;
    int g_ref = -1, g_pipe = -1;
    const uint64_t t0 = eng_pipe.pipeline_prefill_overlap_ticks();
    if (!eng_ref.forward_tokens_slot(0, p_multi.data(), (int)p_multi.size(), true, &lg_ref, &g_ref, err) ||
        !eng_pipe.forward_tokens_slot(0, p_multi.data(), (int)p_multi.size(), true, &lg_pipe, &g_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_dblbuf multi): %s\n", err.c_str());
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() - t0 != 2u ||
        std::memcmp(lg_ref.data(), lg_pipe.data(), lg_ref.size() * sizeof(float)) != 0 || g_ref != g_pipe) {
        std::fprintf(stderr, "FAIL (pf_dblbuf multi): logits mismatch vs direct path\n");
        return false;
    }

    // 2. Negative check: swapping piece 0 and piece 1 buffers must produce different logits
    std::vector<int> p_swapped = p_multi;
    for (int i = 0; i < kPiece; ++i) std::swap(p_swapped[(size_t)i], p_swapped[(size_t)(kPiece + i)]);
    eng_pipe.reset_slot(0);
    std::vector<float> lg_swap;
    int g_swap = -1;
    if (!eng_pipe.forward_tokens_slot(0, p_swapped.data(), (int)p_swapped.size(), true, &lg_swap, &g_swap, err)) {
        std::fprintf(stderr, "FAIL (pf_dblbuf swap): %s\n", err.c_str());
        return false;
    }
    if (std::memcmp(lg_ref.data(), lg_swap.data(), lg_ref.size() * sizeof(float)) == 0) {
        std::fprintf(stderr, "FAIL (pf_dblbuf swap): swapped piece buffers did not change logits\n");
        return false;
    }

    // 3. Prompt of one piece after a piped one: takes the direct path, which uses buffer 0 again
    const uint64_t t_single = eng_pipe.pipeline_prefill_overlap_ticks();
    std::vector<int> p_single(64);
    for (int i = 0; i < (int)p_single.size(); ++i) p_single[(size_t)i] = 1 + ((i * 13 + 3) % 120);
    eng_ref.reset_slot(0);
    eng_pipe.reset_slot(0);
    std::vector<float> lg_sref, lg_spipe;
    int gs_ref = -1, gs_pipe = -1;
    if (!eng_ref.forward_tokens_slot(0, p_single.data(), (int)p_single.size(), true, &lg_sref, &gs_ref, err) ||
        !eng_pipe.forward_tokens_slot(0, p_single.data(), (int)p_single.size(), true, &lg_spipe, &gs_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_dblbuf single): %s\n", err.c_str());
        return false;
    }
    if (std::memcmp(lg_sref.data(), lg_spipe.data(), lg_sref.size() * sizeof(float)) != 0 || gs_ref != gs_pipe) {
        std::fprintf(stderr, "FAIL (pf_dblbuf single): single-piece logits mismatch\n");
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() != t_single) {
        std::fprintf(stderr, "FAIL (pf_dblbuf single): a prompt of one piece must take the direct path\n");
        return false;
    }

    // 4. Image rows (ready-made word vectors), 300 rows, different in every row
    const int H = eng_ref.config().dim;
    std::vector<uint16_t> img((size_t)300 * H);
    for (size_t i = 0; i < img.size(); ++i) {
        const float v = (float)((i * 2654435761u >> 7) % 2001) / 1000.0f - 1.0f;
        img[i] = nc_dq::f32_to_bf16_rn(v);
    }
    eng_ref.reset_slot(0);
    eng_pipe.reset_slot(0);
    std::vector<float> lg_iref, lg_ipipe;
    int gi_ref = -1, gi_pipe = -1;
    const uint64_t t_img = eng_pipe.pipeline_prefill_overlap_ticks();
    if (!eng_ref.forward_embeddings_bf16_slot(0, img.data(), 300, true, &lg_iref, &gi_ref, err) ||
        !eng_pipe.forward_embeddings_bf16_slot(0, img.data(), 300, true, &lg_ipipe, &gi_pipe, err)) {
        std::fprintf(stderr, "FAIL (pf_dblbuf image): %s\n", err.c_str());
        return false;
    }
    if (eng_pipe.pipeline_prefill_overlap_ticks() - t_img != 2u ||
        std::memcmp(lg_iref.data(), lg_ipipe.data(), lg_iref.size() * sizeof(float)) != 0 || gi_ref != gi_pipe) {
        std::fprintf(stderr, "FAIL (pf_dblbuf image): logits mismatch against the direct path\n");
        return false;
    }

    std::printf("  PASS: pipeline prefill double-buffered staging (multi-piece + short tail + 1-piece + swap negative + image rows)\n");
    return true;
}

inline bool test_kv_resident_prefill_scratch(const std::string& model_dir, NcKvType kv_type) {
    using namespace batch_test_detail;
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] Prefill KV scratch parity (kv=%s)...\n", kv_name);

    // Pure cost-rule unit checks (including partial-scratch fallback above scratch_max_rows)
    if (nc_kv_should_stage_prefill(0, 8, 8, 832) ||
        !nc_kv_should_stage_prefill(0, 16, 8, 832) ||
        nc_kv_should_stage_prefill(544, 16, 8, 832) ||
        !nc_kv_should_stage_prefill(560, 200, 8, 832) ||
        nc_kv_should_stage_prefill(560, 200, 8, 512) ||
        nc_kv_should_stage_prefill(0, 16, 8, 0)) {
        std::fprintf(stderr, "FAIL: nc_kv_should_stage_prefill cost rule check failed\n");
        return false;
    }

    constexpr int kMaxCtx    = 832;
    constexpr int kMaxChunk  = 256;
    constexpr int kDsaLayers = 2;  // create_mini_pipeline_moe_model ("ME*-ME*-")

    auto make_seq = [](int n, int seed) {
        std::vector<int> v((size_t)n);
        for (int i = 0; i < n; ++i) v[(size_t)i] = 1 + ((seed + i * 7) % 60);
        return v;
    };

    // Move both slots past 544 tokens (> 512 = KVARN_STAGE_GROUPS * KVARN_GROUP) before the staged
    // checks so KVarN sealed codes are genuinely evicted from the VRAM FP16 stage and read from scratch.
    const std::vector<int> s0_c0 = make_seq(16,  3);   // pos 0   -> 16   (kvarn skips: <= 512)
    const std::vector<int> s0_c1 = make_seq(32,  11);  // pos 16  -> 48   (kvarn skips: <= 512)
    const std::vector<int> s0_c2 = make_seq(248, 19);  // pos 48  -> 296  (kvarn skips: <= 512)
    const std::vector<int> s0_c3 = make_seq(248, 29);  // pos 296 -> 544  (all types stage: 544 > 512)
    const std::vector<int> s1_c0 = make_seq(16,  5);
    const std::vector<int> s1_c1 = make_seq(32,  13);
    const std::vector<int> s1_c2 = make_seq(248, 23);
    const std::vector<int> s1_c3 = make_seq(248, 31);

    const std::vector<int> s0_small = make_seq(16,  37); // pos 544 -> 560 (560*2 >= 16*8 -> host_direct)
    const std::vector<int> s0_big   = make_seq(200, 41); // pos 560 -> 760 (760*2 < 200*8 -> scratch, sealed KVarN groups)
    const std::vector<int> s1_big   = make_seq(200, 47); // pos 545 -> 745 (745*2 < 200*8 -> overwrites slot 0 scratch)

    struct RunOut {
        std::vector<float> s0_c3_lg, s1_c3_lg;
        std::vector<float> s0_small_lg, s0_big_lg, s1_dec_lg, s1_big_lg, s0_dec_lg;
        NcKvResidentStats ks0_after_c2{}, ks0_after_c3{};
        NcKvResidentStats ks0_small{}, ks0_big{}, ks1_dec{}, ks1_big{};
        double scratch_mib = 0.0;
        int scratch_rows = 0;
    };

    auto run_mode = [&](int kv_res, RunOut& out) -> bool {
        NcEngine eng;
        NcEngineOpts o;
        o.model_dir = model_dir;
        o.max_ctx = kMaxCtx;
        o.max_chunk = kMaxChunk;
        o.max_slots = 2;
        o.kv_type = kv_type;
        o.kv_resident = kv_res;
        o.kv_resident_lazy = true;
        o.kv_resident_chunk = (kv_res > 0) ? 128 : 0;  // lazy chunk-split H2D copies
        o.gpu_ids = {0};
        o.quiet = true;
        std::string err;
        if (!eng.load(o, err)) {
            std::fprintf(stderr, "FAIL: kv=%s kv_res=%d load: %s\n", kv_name, kv_res, err.c_str());
            return false;
        }
        out.scratch_mib  = eng.placement().kv_prefill_scratch_mib;
        out.scratch_rows = eng.placement().kv_prefill_scratch_rows;

        auto push = [&](int slot, const std::vector<int>& toks, std::vector<float>* lg_out) -> bool {
            int next_tok = -1;
            if (!eng.forward_tokens_slot(slot, toks.data(), (int)toks.size(), lg_out != nullptr, lg_out, &next_tok, err)) {
                std::fprintf(stderr, "FAIL: kv=%s kv_res=%d slot=%d forward: %s\n", kv_name, kv_res, slot, err.c_str());
                return false;
            }
            return true;
        };

        if (!push(0, s0_c0, nullptr) || !push(0, s0_c1, nullptr) || !push(0, s0_c2, nullptr)) return false;
        if (kv_res > 0) out.ks0_after_c2 = eng.kv_resident_stats(0);
        if (!push(0, s0_c3, &out.s0_c3_lg)) return false;
        if (kv_res > 0) out.ks0_after_c3 = eng.kv_resident_stats(0);

        if (!push(1, s1_c0, nullptr) || !push(1, s1_c1, nullptr) ||
            !push(1, s1_c2, nullptr) || !push(1, s1_c3, &out.s1_c3_lg)) return false;

        if (kv_res > 0) {
            eng.reset_kv_resident_stats(0);
            eng.reset_kv_resident_stats(1);
        }

        // Small chunk at deep pos: must stay on host_direct (cost rule rejects staging)
        if (!push(0, s0_small, &out.s0_small_lg)) return false;
        if (kv_res > 0) {
            out.ks0_small = eng.kv_resident_stats(0);
            eng.reset_kv_resident_stats(0);
        }

        // Mixed batch: slot 0 staged prefill (T=200 -> pos 760) + slot 1 decode (T=1 -> pos 545)
        int dec_tok_s1 = 9;
        int g0 = -1, g1 = -1;
        std::vector<NcBatchItem> items(2);
        items[0].slot = 0;
        items[0].token_ids = s0_big.data();
        items[0].count = (int)s0_big.size();
        items[0].need_full_logits = true;
        items[0].out_last_logits = &out.s0_big_lg;
        items[0].out_greedy_id = &g0;
        items[1].slot = 1;
        items[1].token_ids = &dec_tok_s1;
        items[1].count = 1;
        items[1].need_full_logits = true;
        items[1].out_last_logits = &out.s1_dec_lg;
        items[1].out_greedy_id = &g1;
        if (!eng.forward_batch(items, err)) {
            std::fprintf(stderr, "FAIL: kv=%s kv_res=%d forward_batch: %s\n", kv_name, kv_res, err.c_str());
            return false;
        }
        if (kv_res > 0) {
            out.ks0_big = eng.kv_resident_stats(0);
            out.ks1_dec = eng.kv_resident_stats(1);
            eng.reset_kv_resident_stats(1);
        }

        // Slot 1 staged prefill overwrites slot 0's data in the shared per-GPU scratch
        if (!push(1, s1_big, &out.s1_big_lg)) return false;
        if (kv_res > 0) out.ks1_big = eng.kv_resident_stats(1);

        // Slot 0 decode after slot 1 overwrote scratch must remain bit-identical
        const std::vector<int> dec_tok_s0 = {17};
        if (!push(0, dec_tok_s0, &out.s0_dec_lg)) return false;
        return true;
    };

    RunOut ref_out, res_out;
    if (!run_mode(0, ref_out) || !run_mode(16, res_out)) return false;

    if (ref_out.scratch_mib != 0.0 || ref_out.scratch_rows != 0) {
        std::fprintf(stderr, "FAIL: kv=%s non-resident allocated prefill scratch (%.2f MiB, %d rows)\n",
                     kv_name, ref_out.scratch_mib, ref_out.scratch_rows);
        return false;
    }
    if (res_out.scratch_mib <= 0.0 || res_out.scratch_rows != kMaxCtx) {
        std::fprintf(stderr, "FAIL: kv=%s expected full prefill scratch (%d rows), got %.2f MiB (%d rows)\n",
                     kv_name, kMaxCtx, res_out.scratch_mib, res_out.scratch_rows);
        return false;
    }

    const bool is_kvarn = (kv_type == NcKvType::KVARN5 ||
                           kv_type == NcKvType::KVARN65 ||
                           kv_type == NcKvType::KVARN56);
    const uint64_t exp_c2_rows  = is_kvarn ? 0u : (uint64_t)(kDsaLayers * (16 + 48 + 296));
    const uint64_t exp_c2_calls = is_kvarn ? 0u : (uint64_t)(kDsaLayers * 3);
    const uint64_t exp_c3_rows  = exp_c2_rows + (uint64_t)(kDsaLayers * 544);
    const uint64_t exp_c3_calls = exp_c2_calls + (uint64_t)kDsaLayers;

    if (res_out.ks0_after_c2.prefill_scratch_rows != exp_c2_rows ||
        res_out.ks0_after_c2.prefill_scratch_calls != exp_c2_calls) {
        std::fprintf(stderr, "FAIL: kv=%s after c2 expected rows=%llu calls=%llu, got rows=%llu calls=%llu\n",
                     kv_name, (unsigned long long)exp_c2_rows, (unsigned long long)exp_c2_calls,
                     (unsigned long long)res_out.ks0_after_c2.prefill_scratch_rows,
                     (unsigned long long)res_out.ks0_after_c2.prefill_scratch_calls);
        return false;
    }
    if (res_out.ks0_after_c3.prefill_scratch_rows != exp_c3_rows ||
        res_out.ks0_after_c3.prefill_scratch_calls != exp_c3_calls) {
        std::fprintf(stderr, "FAIL: kv=%s after c3 (>512) expected rows=%llu calls=%llu, got rows=%llu calls=%llu\n",
                     kv_name, (unsigned long long)exp_c3_rows, (unsigned long long)exp_c3_calls,
                     (unsigned long long)res_out.ks0_after_c3.prefill_scratch_rows,
                     (unsigned long long)res_out.ks0_after_c3.prefill_scratch_calls);
        return false;
    }
    if (res_out.ks0_small.prefill_scratch_rows != 0 || res_out.ks0_small.prefill_scratch_calls != 0) {
        std::fprintf(stderr, "FAIL: kv=%s small deep chunk should use host_direct, got rows=%llu calls=%llu\n",
                     kv_name, (unsigned long long)res_out.ks0_small.prefill_scratch_rows,
                     (unsigned long long)res_out.ks0_small.prefill_scratch_calls);
        return false;
    }
    if (res_out.ks0_big.prefill_scratch_rows != (uint64_t)(kDsaLayers * 760) ||
        res_out.ks0_big.prefill_scratch_calls != (uint64_t)kDsaLayers ||
        res_out.ks0_big.prefill_scratch_bytes == 0) {
        std::fprintf(stderr, "FAIL: kv=%s slot 0 big chunk scratch counters mismatch: rows=%llu calls=%llu bytes=%llu\n",
                     kv_name, (unsigned long long)res_out.ks0_big.prefill_scratch_rows,
                     (unsigned long long)res_out.ks0_big.prefill_scratch_calls,
                     (unsigned long long)res_out.ks0_big.prefill_scratch_bytes);
        return false;
    }
    if (res_out.ks1_dec.calls == 0 || res_out.ks1_dec.prefill_scratch_rows != 0) {
        std::fprintf(stderr, "FAIL: kv=%s slot 1 decode counters mismatch: calls=%llu scratch_rows=%llu\n",
                     kv_name, (unsigned long long)res_out.ks1_dec.calls,
                     (unsigned long long)res_out.ks1_dec.prefill_scratch_rows);
        return false;
    }
    if (res_out.ks1_big.prefill_scratch_rows != (uint64_t)(kDsaLayers * 745) ||
        res_out.ks1_big.prefill_scratch_calls != (uint64_t)kDsaLayers) {
        std::fprintf(stderr, "FAIL: kv=%s slot 1 big chunk scratch counters mismatch: rows=%llu calls=%llu\n",
                     kv_name, (unsigned long long)res_out.ks1_big.prefill_scratch_rows,
                     (unsigned long long)res_out.ks1_big.prefill_scratch_calls);
        return false;
    }

    auto check_eq = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b) -> bool {
        if (!logits_bit_identical(a, b)) {
            std::fprintf(stderr, "FAIL: kv=%s %s logits not bit-identical (max_diff=%.6g)\n",
                         kv_name, label, max_abs_diff(a, b));
            return false;
        }
        return true;
    };
    if (!check_eq("s0_c3",    ref_out.s0_c3_lg,    res_out.s0_c3_lg)    ||
        !check_eq("s1_c3",    ref_out.s1_c3_lg,    res_out.s1_c3_lg)    ||
        !check_eq("s0_small", ref_out.s0_small_lg, res_out.s0_small_lg) ||
        !check_eq("s0_big",   ref_out.s0_big_lg,   res_out.s0_big_lg)   ||
        !check_eq("s1_dec",   ref_out.s1_dec_lg,   res_out.s1_dec_lg)   ||
        !check_eq("s1_big",   ref_out.s1_big_lg,   res_out.s1_big_lg)   ||
        !check_eq("s0_dec",   ref_out.s0_dec_lg,   res_out.s0_dec_lg)) {
        return false;
    }

    std::printf("[nc_batch_test]   PASS: Prefill KV scratch parity (kv=%s, scratch=%.2f MiB [%d rows])\n",
                kv_name, res_out.scratch_mib, res_out.scratch_rows);
    return true;
}

// Kernel-level regression test: every Q8_1 activation-image writer populates bytes identical to
// nc_quant_bf16_to_act_img(output) for T = 1..NC_KQUANT_GEMV_MAX_M and leaves poisoned memory
// untouched when called with out_act_q8 = nullptr at T = NC_KQUANT_GEMV_MAX_M + 1.
inline bool test_act_q8_writers_m1_9() {
    std::printf("[nc_batch_test] K-quant act-img writers (T=1..%d)...\n", NC_KQUANT_GEMV_MAX_M + 1);
    constexpr int kMaxT = NC_KQUANT_GEMV_MAX_M + 1;
    constexpr int kH = 256;
    constexpr int kGdpHeads = 2;
    constexpr int kGdpHeadV = 64;
    constexpr int kGdpK = kGdpHeads * kGdpHeadV;
    constexpr float kEps = 1e-5f;
    constexpr float kClamp = 8.0f;

    uint64_t rng = 0x5A17C0DE8801ULL;
    std::vector<float> h_streams((size_t)kMaxT * 3u * kH);
    std::vector<float> h_f32_in((size_t)kMaxT * kH);
    std::vector<uint16_t> h_bf16_in((size_t)kMaxT * kH);
    std::vector<uint16_t> h_bf16_z((size_t)kMaxT * kGdpK);
    std::vector<uint16_t> h_w(kH);
    std::vector<uint16_t> h_b(kH);
    for (float& v : h_streams) v = batch_test_detail::det_weight(rng, 1.5f);
    for (float& v : h_f32_in) v = batch_test_detail::det_weight(rng, 1.5f);
    for (uint16_t& v : h_bf16_in) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.5f));
    for (uint16_t& v : h_bf16_z) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 1.2f));
    for (uint16_t& v : h_w) v = batch_test_detail::f32_to_bf16(1.0f + batch_test_detail::det_weight(rng, 0.25f));
    for (uint16_t& v : h_b) v = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 0.1f));
    const float h_read_param[3] = {0.5f, -0.2f, 0.1f};

    float* d_streams = nullptr;
    float* d_read_param = nullptr;
    float* d_f32_in = nullptr;
    float* d_f32_out = nullptr;
    __nv_bfloat16* d_bf16_in = nullptr;
    __nv_bfloat16* d_bf16_z = nullptr;
    __nv_bfloat16* d_bf16_out = nullptr;
    __nv_bfloat16* d_w = nullptr;
    __nv_bfloat16* d_b = nullptr;
    uint8_t* d_act_fused = nullptr;
    uint8_t* d_act_ref = nullptr;
    const size_t max_act_bytes = (size_t)kMaxT * nc_act_img_col_bytes(kH);

    auto cleanup = [&]() {
        if (d_act_ref) cudaFree(d_act_ref);
        if (d_act_fused) cudaFree(d_act_fused);
        if (d_b) cudaFree(d_b);
        if (d_w) cudaFree(d_w);
        if (d_bf16_out) cudaFree(d_bf16_out);
        if (d_bf16_z) cudaFree(d_bf16_z);
        if (d_bf16_in) cudaFree(d_bf16_in);
        if (d_f32_out) cudaFree(d_f32_out);
        if (d_f32_in) cudaFree(d_f32_in);
        if (d_read_param) cudaFree(d_read_param);
        if (d_streams) cudaFree(d_streams);
    };

    if (cudaMalloc(&d_streams, h_streams.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_read_param, sizeof(h_read_param)) != cudaSuccess ||
        cudaMalloc(&d_f32_in, h_f32_in.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_f32_out, h_f32_in.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_bf16_in, h_bf16_in.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_bf16_z, h_bf16_z.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_bf16_out, h_bf16_in.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_w, h_w.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_b, h_b.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_act_fused, max_act_bytes) != cudaSuccess ||
        cudaMalloc(&d_act_ref, max_act_bytes) != cudaSuccess ||
        cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_read_param, h_read_param, sizeof(h_read_param), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_f32_in, h_f32_in.data(), h_f32_in.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_bf16_in, h_bf16_in.data(), h_bf16_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_bf16_z, h_bf16_z.data(), h_bf16_z.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (act_q8_writers): CUDA setup failed\n");
        cleanup();
        return false;
    }

    std::vector<uint8_t> h_fused(max_act_bytes);
    std::vector<uint8_t> h_ref(max_act_bytes);
    auto verify_case = [&](const char* name, int K, auto&& launch_fn) -> bool {
        for (int T = 1; T <= kMaxT; ++T) {
            const size_t img_bytes = (size_t)T * nc_act_img_col_bytes(K);
            // Same fill value on both sides: widths that are not a multiple of 128 have padding bytes nobody writes.
            if (cudaMemset(d_act_fused, 0x5A, img_bytes) != cudaSuccess ||
                cudaMemset(d_act_ref, 0x5A, img_bytes) != cudaSuccess) {
                std::fprintf(stderr, "FAIL (act_q8_writers %s T=%d): memset failed\n", name, T);
                return false;
            }
            uint8_t* q8_dst = (T <= NC_KQUANT_GEMV_MAX_M) ? d_act_fused : nullptr;
            const __nv_bfloat16* ref_src = launch_fn(T, q8_dst);
            if (T <= NC_KQUANT_GEMV_MAX_M) {
                nc_quant_bf16_to_act_img(ref_src, d_act_ref, T, K, 0);
            }
            if (cudaDeviceSynchronize() != cudaSuccess ||
                cudaMemcpy(h_fused.data(), d_act_fused, img_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_ref.data(), d_act_ref, img_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL (act_q8_writers %s T=%d): sync/copy failed\n", name, T);
                return false;
            }
            if (T <= NC_KQUANT_GEMV_MAX_M) {
                if (std::memcmp(h_fused.data(), h_ref.data(), img_bytes) != 0) {
                    size_t first_bad = 0;
                    while (first_bad < img_bytes && h_fused[first_bad] == h_ref[first_bad]) ++first_bad;
                    std::fprintf(stderr, "FAIL (act_q8_writers %s T=%d): byte mismatch at offset %zu (got=0x%02x ref=0x%02x)\n",
                                 name, T, first_bad, (unsigned)h_fused[first_bad], (unsigned)h_ref[first_bad]);
                    return false;
                }
            } else {
                for (size_t i = 0; i < img_bytes; ++i) {
                    if (h_fused[i] != 0x5Au) {
                        std::fprintf(stderr, "FAIL (act_q8_writers %s T=%d): nullptr out_act_q8 modified byte %zu\n",
                                     name, T, i);
                        return false;
                    }
                }
            }
        }
        return true;
    };

    bool ok = true;
    ok = ok && verify_case("nc_wide_read_rmsnorm_v4", kH, [&](int T, uint8_t* q8) {
        nc_wide_read_rmsnorm(d_streams, d_read_param, d_w, d_bf16_out, T, kH, 3, kEps, 0, false, q8);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_wide_read_rmsnorm_v4 H=192", 192, [&](int T, uint8_t* q8) {  // multiple of 32, not of 128
        nc_wide_read_rmsnorm(d_streams, d_read_param, d_w, d_bf16_out, T, 192, 3, kEps, 0, false, q8);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_wide_read_rmsnorm_fallback", kH, [&](int T, uint8_t* q8) {
        nc_wide_read_rmsnorm(d_streams, d_read_param, d_w, d_bf16_out, T, kH, 2, kEps, 0, false, q8);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_rmsnorm_f32_to_bf16", kH, [&](int T, uint8_t* q8) {
        nc_rmsnorm_f32_to_bf16(d_f32_in, d_w, d_bf16_out, T, kH, kEps, 0, q8);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_layernorm_bf16", kH, [&](int T, uint8_t* q8) {
        nc_layernorm_bf16(d_bf16_in, d_w, d_b, d_bf16_out, T, kH, kEps, 0, q8);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_clamped_relu2_inplace", kH, [&](int T, uint8_t* q8) {
        cudaMemcpy(d_bf16_out, h_bf16_in.data(), (size_t)T * kH * sizeof(uint16_t), cudaMemcpyHostToDevice);
        nc_clamped_relu2_inplace(d_bf16_out, (int64_t)T * kH, kClamp, 0, q8, kH);
        return d_bf16_out;
    });
    ok = ok && verify_case("nc_bf16_to_f32", kH, [&](int T, uint8_t* q8) {
        nc_bf16_to_f32(d_bf16_in, d_f32_out, (int64_t)T * kH, 0, q8, kH);
        return d_bf16_in;
    });
    ok = ok && verify_case("nc_gdp_o_norm_gated", kGdpK, [&](int T, uint8_t* q8) {
        nc_gdp_o_norm_gated(d_bf16_in, d_bf16_z, d_w, d_bf16_out, T, kGdpHeads, kGdpHeadV, kEps, 0, q8);
        return d_bf16_out;
    });

    cleanup();
    if (ok) std::printf("[nc_batch_test] PASS: K-quant act-img writers (T=1..%d)\n", kMaxT);
    return ok;
}

// Engine-level regression test: quantizes all dense projections, MoE experts, and output head
// of the 4-block GDP+MoE / DSA+Dense mini-model to Q8_0, prefills past dsa_topk so sparse DSA
// indexing runs, and checks forward_batch for 1..NC_KQUANT_GEMV_MAX_M slots against solo runs.
inline bool test_kquant_batch_8slot_parity(const std::string& model_dir) {
    std::printf("[nc_batch_test] K-quant all-blocks batch parity (1..%d slots)...\n", NC_KQUANT_GEMV_MAX_M);
    constexpr int kMaxSlots = NC_KQUANT_GEMV_MAX_M;
    constexpr int kSteps = 3;
    const std::vector<std::vector<int>> prompts = {
        {1,  5, 11, 23, 37, 41, 53, 67, 71, 83},
        {2,  7, 13, 29, 31, 43, 59, 61, 73, 89},
        {3,  9, 17, 25, 39, 47, 55, 63, 79, 97},
        {4, 12, 19, 27, 33, 49, 57, 65, 81, 101},
        {6, 14, 21, 28, 35, 51, 58, 69, 85, 103},
        {8, 16, 22, 30, 38, 52, 60, 72, 87, 107},
        {10, 18, 24, 32, 40, 54, 62, 74, 91, 109},
        {15, 20, 26, 34, 42, 56, 64, 76, 93, 113},
    };

    std::vector<std::vector<std::vector<float>>> ref_logits((size_t)kMaxSlots, std::vector<std::vector<float>>((size_t)(kSteps + 1)));
    std::vector<std::vector<int>> ref_tokens((size_t)kMaxSlots, std::vector<int>((size_t)(kSteps + 1), -1));

    for (int s = 0; s < kMaxSlots; ++s) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.kv_type = NcKvType::BF16;
        opts.max_ctx = 64;
        opts.max_chunk = 32;
        opts.max_slots = 1;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err) || !eng.debug_quantize_all_q8_0(err)) {
            std::fprintf(stderr, "FAIL (kquant_8slot): solo load/quant slot %d: %s\n", s, err.c_str());
            return false;
        }
        int tok = 0;
        if (!eng.forward_tokens_slot(0, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                     true, &ref_logits[(size_t)s][0], &tok, err)) {
            std::fprintf(stderr, "FAIL (kquant_8slot): solo prefill slot %d: %s\n", s, err.c_str());
            return false;
        }
        ref_tokens[(size_t)s][0] = tok;
        for (int k = 0; k < kSteps; ++k) {
            int next_tok = 0;
            if (!eng.forward_tokens_slot(0, &tok, 1, true, &ref_logits[(size_t)s][(size_t)(k + 1)], &next_tok, err)) {
                std::fprintf(stderr, "FAIL (kquant_8slot): solo decode slot %d step %d: %s\n", s, k, err.c_str());
                return false;
            }
            ref_tokens[(size_t)s][(size_t)(k + 1)] = next_tok;
            tok = next_tok;
        }
    }

    for (int n_slots = 1; n_slots <= kMaxSlots; ++n_slots) {
        NcEngineOpts opts;
        opts.model_dir = model_dir;
        opts.kv_type = NcKvType::BF16;
        opts.max_ctx = 64;
        opts.max_chunk = 32;
        opts.max_slots = n_slots;
        opts.gpu_ids = {0};

        NcEngine eng;
        std::string err;
        if (!eng.load(opts, err) || !eng.debug_quantize_all_q8_0(err)) {
            std::fprintf(stderr, "FAIL (kquant_8slot): batched load/quant (%d slots): %s\n", n_slots, err.c_str());
            return false;
        }
        std::vector<int> cur_tok((size_t)n_slots, 0);
        for (int s = 0; s < n_slots; ++s) {
            std::vector<float> lg;
            if (!eng.forward_tokens_slot(s, prompts[(size_t)s].data(), (int)prompts[(size_t)s].size(),
                                         true, &lg, &cur_tok[(size_t)s], err)) {
                std::fprintf(stderr, "FAIL (kquant_8slot): prefill n_slots=%d slot=%d: %s\n", n_slots, s, err.c_str());
                return false;
            }
            const float diff = batch_test_detail::max_abs_diff(lg, ref_logits[(size_t)s][0]);
            if (cur_tok[(size_t)s] != ref_tokens[(size_t)s][0] || diff > 1e-2f) {
                std::fprintf(stderr, "FAIL (kquant_8slot): prefill mismatch n_slots=%d slot=%d: tok %d vs %d max_diff=%.5f\n",
                             n_slots, s, cur_tok[(size_t)s], ref_tokens[(size_t)s][0], diff);
                return false;
            }
        }
        for (int k = 0; k < kSteps; ++k) {
            std::vector<int> in_tok = cur_tok;
            std::vector<std::vector<float>> out_lg((size_t)n_slots);
            std::vector<NcBatchItem> items((size_t)n_slots);
            for (int s = 0; s < n_slots; ++s) {
                items[(size_t)s].slot = s;
                items[(size_t)s].token_ids = &in_tok[(size_t)s];
                items[(size_t)s].count = 1;
                items[(size_t)s].need_full_logits = true;
                items[(size_t)s].out_last_logits = &out_lg[(size_t)s];
                items[(size_t)s].out_greedy_id = &cur_tok[(size_t)s];
            }
            if (!eng.forward_batch(items, err)) {
                std::fprintf(stderr, "FAIL (kquant_8slot): forward_batch n_slots=%d step=%d: %s\n", n_slots, k, err.c_str());
                return false;
            }
            for (int s = 0; s < n_slots; ++s) {
                const float diff = batch_test_detail::max_abs_diff(out_lg[(size_t)s], ref_logits[(size_t)s][(size_t)(k + 1)]);
                if (cur_tok[(size_t)s] != ref_tokens[(size_t)s][(size_t)(k + 1)] || diff > 1e-2f) {
                    std::fprintf(stderr, "FAIL (kquant_8slot): decode mismatch n_slots=%d slot=%d step=%d: tok %d vs %d max_diff=%.5f\n",
                                 n_slots, s, k, cur_tok[(size_t)s], ref_tokens[(size_t)s][(size_t)(k + 1)], diff);
                    return false;
                }
            }
        }
    }

    std::printf("[nc_batch_test] PASS: K-quant all-blocks batch parity (1..%d slots)\n", kMaxSlots);
    return true;
}

// KVarN prefill FP16 tensor-core MQA attention parity, edge-case, mutation, and timing tests.
inline bool test_kvarn_mqa_prefill_tc() {
    std::printf("[nc_batch_test] KVarN prefill TC attention parity, edge cases, mutations, and timing...\n");
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL (kvarn_tc): cudaSetDevice(0) failed\n");
        return false;
    }

    auto check_f32_parity = [](const float* ref, const float* got, size_t n,
                               double tol_rms, double& out_rms, float& out_max_abs) -> bool {
        double num = 0.0, den = 0.0;
        out_max_abs = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
            const double d = (double)got[i] - (double)ref[i];
            const float ad = std::fabs(got[i] - ref[i]);
            if (ad > out_max_abs) out_max_abs = ad;
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
        }
        out_rms = (den > 1e-12) ? std::sqrt(num / den) : std::sqrt(num);
        return out_rms < tol_rms;
    };

    struct KvarnTestPool {
        NcKvarnState st{};
        int32_t* d_pt = nullptr;
        uint8_t* h_k_pin = nullptr;
        uint8_t* h_v_pin = nullptr;
        uint16_t* h_tm_pin = nullptr;
        uint8_t* d_scr_k = nullptr;
        uint8_t* d_scr_v = nullptr;
        uint16_t* d_scr_tm = nullptr;
        strata::kernels::KvarnAttnPool* d_scr_desc = nullptr;
        float* d_k_rot = nullptr;
        float* d_v_rot = nullptr;

        void free_all() {
            if (st.k_codes)   cudaFree(st.k_codes);
            if (st.v_codes)   cudaFree(st.v_codes);
            if (st.tok_meta)  cudaFree(st.tok_meta);
            if (st.grp_meta)  cudaFree(st.grp_meta);
            if (st.k_stage)   cudaFree(st.k_stage);
            if (st.v_stage)   cudaFree(st.v_stage);
            if (st.meta)      cudaFree(st.meta);
            if (st.desc)      cudaFree(st.desc);
            if (st.host_desc) cudaFree(st.host_desc);
            if (d_pt)         cudaFree(d_pt);
            if (h_k_pin)      cudaFreeHost(h_k_pin);
            if (h_v_pin)      cudaFreeHost(h_v_pin);
            if (h_tm_pin)     cudaFreeHost(h_tm_pin);
            if (d_scr_k)      cudaFree(d_scr_k);
            if (d_scr_v)      cudaFree(d_scr_v);
            if (d_scr_tm)     cudaFree(d_scr_tm);
            if (d_scr_desc)   cudaFree(d_scr_desc);
            if (d_k_rot)      cudaFree(d_k_rot);
            if (d_v_rot)      cudaFree(d_v_rot);
            st = NcKvarnState{};
            d_pt = nullptr; h_k_pin = nullptr; h_v_pin = nullptr; h_tm_pin = nullptr;
            d_scr_k = nullptr; d_scr_v = nullptr; d_scr_tm = nullptr; d_scr_desc = nullptr;
            d_k_rot = nullptr; d_v_rot = nullptr;
        }
        ~KvarnTestPool() { free_all(); }

        bool init(int max_ctx, int k_bits, int v_bits, bool with_pt, bool with_host_and_scratch) {
            free_all();
            st.k_bits = k_bits;
            st.v_bits = v_bits;
            st.head_dim = 256;
            st.max_ctx = max_ctx;

            const size_t k_row_b  = 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(k_bits);
            const size_t v_row_b  = 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(v_bits);
            const size_t tm_row_b = 2u * 4u * sizeof(uint16_t);
            const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(max_ctx);
            const size_t gm_bytes = n_groups * 2u * 384u * sizeof(uint16_t);
            const size_t stg_bytes = 4u * 128u * 256u * sizeof(uint16_t);

            if (cudaMalloc(&st.k_codes,  (size_t)max_ctx * k_row_b)  != cudaSuccess ||
                cudaMalloc(&st.v_codes,  (size_t)max_ctx * v_row_b)  != cudaSuccess ||
                cudaMalloc(&st.tok_meta, (size_t)max_ctx * tm_row_b) != cudaSuccess ||
                cudaMalloc(&st.grp_meta, gm_bytes)  != cudaSuccess ||
                cudaMalloc(&st.k_stage,  stg_bytes) != cudaSuccess ||
                cudaMalloc(&st.v_stage,  stg_bytes) != cudaSuccess ||
                cudaMalloc(&st.meta,     4u * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&st.desc,     sizeof(strata::kernels::KvarnAttnPool)) != cudaSuccess ||
                cudaMalloc(&d_k_rot,     (size_t)max_ctx * 256u * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_v_rot,     (size_t)max_ctx * 256u * sizeof(float)) != cudaSuccess) {
                return false;
            }
            if (with_pt) {
                std::vector<int32_t> h_pt((size_t)max_ctx);
                for (int i = 0; i < max_ctx; ++i) h_pt[(size_t)i] = (i * 7 + 13) % max_ctx;
                if (cudaMalloc(&d_pt, (size_t)max_ctx * sizeof(int32_t)) != cudaSuccess ||
                    cudaMemcpy(d_pt, h_pt.data(), (size_t)max_ctx * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    return false;
                }
                st.page_table = d_pt;
            }
            if (with_host_and_scratch) {
                if (cudaHostAlloc(&h_k_pin,  (size_t)max_ctx * k_row_b,  cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostAlloc(&h_v_pin,  (size_t)max_ctx * v_row_b,  cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostAlloc(&h_tm_pin, (size_t)max_ctx * tm_row_b, cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(&st.host_k_codes,  h_k_pin,  0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&st.host_v_codes,  h_v_pin,  0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&st.host_tok_meta, h_tm_pin, 0) != cudaSuccess ||
                    cudaMalloc(&st.host_desc, sizeof(strata::kernels::KvarnAttnPool)) != cudaSuccess ||
                    cudaMalloc(&d_scr_k,  (size_t)max_ctx * k_row_b)  != cudaSuccess ||
                    cudaMalloc(&d_scr_v,  (size_t)max_ctx * v_row_b)  != cudaSuccess ||
                    cudaMalloc(&d_scr_tm, (size_t)max_ctx * tm_row_b) != cudaSuccess ||
                    cudaMalloc(&d_scr_desc, sizeof(strata::kernels::KvarnAttnPool)) != cudaSuccess) {
                    return false;
                }
            }
            nc_kvarn_init_state(st, nullptr);
            return cudaStreamSynchronize(nullptr) == cudaSuccess;
        }

        bool append_kv(const std::vector<uint16_t>& h_k, const std::vector<uint16_t>& h_v, int n_rows) {
            __nv_bfloat16 *d_k = nullptr, *d_v = nullptr;
            const size_t nb = (size_t)n_rows * 256u * sizeof(uint16_t);
            if (cudaMalloc(&d_k, nb) != cudaSuccess || cudaMalloc(&d_v, nb) != cudaSuccess) {
                if (d_k) cudaFree(d_k);
                if (d_v) cudaFree(d_v);
                return false;
            }
            bool ok = (cudaMemcpy(d_k, h_k.data(), nb, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_v, h_v.data(), nb, cudaMemcpyHostToDevice) == cudaSuccess);
            if (ok) {
                nc_kvarn_append(d_k, d_v, st, d_k_rot, d_v_rot, 0, n_rows, nullptr);
                if (d_scr_desc != nullptr && h_k_pin != nullptr) {
                    const size_t k_row_b  = 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(st.k_bits);
                    const size_t v_row_b  = 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(st.v_bits);
                    const size_t tm_row_b = 2u * 4u * sizeof(uint16_t);
                    ok = (cudaStreamSynchronize(nullptr) == cudaSuccess &&
                          cudaMemcpy(d_scr_k,  h_k_pin,  (size_t)n_rows * k_row_b,  cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_scr_v,  h_v_pin,  (size_t)n_rows * v_row_b,  cudaMemcpyHostToDevice) == cudaSuccess &&
                          cudaMemcpy(d_scr_tm, h_tm_pin, (size_t)n_rows * tm_row_b, cudaMemcpyHostToDevice) == cudaSuccess);
                    if (ok) {
                        nc_kvarn_write_scratch_desc(st, d_scr_desc, d_scr_k, d_scr_v, d_scr_tm, nullptr);
                    }
                }
                ok = ok && (cudaStreamSynchronize(nullptr) == cudaSuccess);
            }
            cudaFree(d_k);
            cudaFree(d_v);
            return ok;
        }
    };

    uint64_t rng = 0x4B5641524E5443ULL;
    auto make_bf16_vec = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, scale));
        }
        return v;
    };

    auto run_pair = [&](const char* label, const KvarnTestPool& pool,
                        const std::vector<uint16_t>& h_q,
                        const std::vector<int32_t>* h_sp, int topk,
                        int pos_start, int T, int n_heads,
                        bool use_host_direct,
                        const strata::kernels::KvarnAttnPool* desc_override,
                        bool require_byte_exact,
                        std::vector<float>* out_ref_f32 = nullptr,
                        std::vector<float>* out_new_f32 = nullptr) -> bool {
        const size_t out_elems = (size_t)T * (size_t)n_heads * 256u;
        __nv_bfloat16 *d_q = nullptr, *d_out_ref = nullptr, *d_out_new = nullptr;
        float *d_f32_ref = nullptr, *d_f32_new = nullptr;
        float *d_sp_o = nullptr, *d_sp_ml = nullptr;
        int32_t* d_sp = nullptr;

        auto cleanup = [&]() {
            if (d_q) cudaFree(d_q);
            if (d_out_ref) cudaFree(d_out_ref);
            if (d_out_new) cudaFree(d_out_new);
            if (d_f32_ref) cudaFree(d_f32_ref);
            if (d_f32_new) cudaFree(d_f32_new);
            if (d_sp_o) cudaFree(d_sp_o);
            if (d_sp_ml) cudaFree(d_sp_ml);
            if (d_sp) cudaFree(d_sp);
        };

        const int max_splits = 32;
        if (cudaMalloc(&d_q, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_out_ref, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_out_new, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_f32_ref, out_elems * 4u) != cudaSuccess ||
            cudaMalloc(&d_f32_new, out_elems * 4u) != cudaSuccess ||
            cudaMalloc(&d_sp_o,  (size_t)std::min(T, 16) * (size_t)n_heads * (size_t)max_splits * 256u * 4u) != cudaSuccess ||
            cudaMalloc(&d_sp_ml, (size_t)std::min(T, 16) * (size_t)n_heads * (size_t)max_splits * 2u * 4u) != cudaSuccess) {
            cleanup();
            std::fprintf(stderr, "FAIL (kvarn_tc %s): cudaMalloc failed\n", label);
            return false;
        }
        if (cudaMemcpy(d_q, h_q.data(), out_elems * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return false;
        }
        if (h_sp != nullptr) {
            if (cudaMalloc(&d_sp, h_sp->size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(d_sp, h_sp->data(), h_sp->size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return false;
            }
        }

        float* const f32_ref_arg = require_byte_exact ? nullptr : d_f32_ref;
        float* const f32_new_arg = require_byte_exact ? nullptr : d_f32_new;
        nc_mqa_attention_kvarn_ref(d_q, pool.st, d_sp, topk, d_out_ref, d_sp_o, d_sp_ml,
                                   pos_start, T, n_heads, nullptr, nullptr, use_host_direct, desc_override, f32_ref_arg);
        nc_mqa_attention_kvarn(d_q, pool.st, d_sp, topk, d_out_new, d_sp_o, d_sp_ml,
                               pos_start, T, n_heads, nullptr, nullptr, use_host_direct, desc_override, f32_new_arg);
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            cleanup();
            std::fprintf(stderr, "FAIL (kvarn_tc %s): kernel sync failed\n", label);
            return false;
        }

        std::vector<uint16_t> h_bf_ref(out_elems), h_bf_new(out_elems);
        std::vector<float> h_f32_ref(require_byte_exact ? 0u : out_elems);
        std::vector<float> h_f32_new(require_byte_exact ? 0u : out_elems);
        bool cpy_ok =
            cudaMemcpy(h_bf_ref.data(), d_out_ref, out_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(h_bf_new.data(), d_out_new, out_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!require_byte_exact) {
            cpy_ok = cpy_ok &&
                cudaMemcpy(h_f32_ref.data(), d_f32_ref, out_elems * 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(h_f32_new.data(), d_f32_new, out_elems * 4u, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        cleanup();
        if (!cpy_ok) return false;

        if (require_byte_exact) {
            if (std::memcmp(h_bf_ref.data(), h_bf_new.data(), out_elems * 2u) != 0) {
                std::fprintf(stderr, "FAIL (kvarn_tc %s): T<=16 output is not byte-identical\n", label);
                return false;
            }
            return true;
        }

        double rms = 0.0;
        float max_abs = 0.0f;
        if (!check_f32_parity(h_f32_ref.data(), h_f32_new.data(), out_elems, 1e-3, rms, max_abs)) {
            std::fprintf(stderr, "FAIL (kvarn_tc %s): FP32 rel_rms=%.4e (max_abs=%.4e) exceeds 1e-3\n",
                         label, rms, max_abs);
            return false;
        }
        if (out_ref_f32) *out_ref_f32 = std::move(h_f32_ref);
        if (out_new_f32) *out_new_f32 = std::move(h_f32_new);
        return true;
    };

    // --- Pool A: N_ctx = 640 (group 0 exact sink, groups 1..2 sealed, groups 3..4 exact tail -> mixed), kvarn65, host+scratch ---
    const int kCtxA = 640;
    KvarnTestPool pool_a;
    if (!pool_a.init(kCtxA, 6, 5, /*with_pt=*/false, /*with_host_and_scratch=*/true)) {
        std::fprintf(stderr, "FAIL (kvarn_tc): pool_a init failed\n");
        return false;
    }
    auto h_ka = make_bf16_vec((size_t)kCtxA * 256u, 1.0f);
    auto h_va = make_bf16_vec((size_t)kCtxA * 256u, 1.0f);
    if (!pool_a.append_kv(h_ka, h_va, kCtxA)) {
        std::fprintf(stderr, "FAIL (kvarn_tc): pool_a append failed\n");
        return false;
    }

    // 1. T <= 16 byte-identical check (T = 1, 8, 16)
    for (int t_small : {1, 8, 16}) {
        const int topk_s = 64;
        auto h_q = make_bf16_vec((size_t)t_small * 16u * 256u, 1.0f);
        std::vector<int32_t> h_sp((size_t)t_small * (size_t)topk_s);
        for (int t = 0; t < t_small; ++t) {
            for (int j = 0; j < topk_s; ++j) h_sp[(size_t)t * (size_t)topk_s + (size_t)j] = (t * 29 + j * 9) % kCtxA;
        }
        if (!run_pair("T<=16_exact", pool_a, h_q, &h_sp, topk_s, 0, t_small, 16, false, nullptr, true)) return false;
    }

    // 2. T = 17, 16 heads, kvarn65, sparse with -1 anywhere (start, mid, tile boundary, full -1 tile, tail) + all-(-1) token
    const int kT17 = 17, kTopk17 = 100;
    auto h_q17 = make_bf16_vec((size_t)kT17 * 16u * 256u, 1.0f);
    std::vector<int32_t> h_sp17((size_t)kT17 * (size_t)kTopk17);
    for (int t = 0; t < kT17; ++t) {
        for (int j = 0; j < kTopk17; ++j) {
            h_sp17[(size_t)t * (size_t)kTopk17 + (size_t)j] = (t * 37 + j * 6) % kCtxA;  // mixes sink, sealed, tail
        }
        // Scatter -1 at start, mid-tile, boundary 31/32, and tail
        h_sp17[(size_t)t * (size_t)kTopk17 + 0]  = -1;
        h_sp17[(size_t)t * (size_t)kTopk17 + 13] = -1;
        h_sp17[(size_t)t * (size_t)kTopk17 + 31] = -1;
        h_sp17[(size_t)t * (size_t)kTopk17 + 99] = -1;
        // Full -1 tile [32..63] on even tokens
        if ((t & 1) == 0) {
            for (int j = 32; j < 64; ++j) h_sp17[(size_t)t * (size_t)kTopk17 + (size_t)j] = -1;
        }
    }
    // Token 5 is entirely -1 -> must output exact 0.0f
    for (int j = 0; j < kTopk17; ++j) h_sp17[5u * (size_t)kTopk17 + (size_t)j] = -1;

    std::vector<float> ref17_f32, new17_f32;
    if (!run_pair("T17_h16_kvarn65_sparse", pool_a, h_q17, &h_sp17, kTopk17, 0, kT17, 16,
                  false, nullptr, false, &ref17_f32, &new17_f32)) return false;
    for (size_t i = 5u * 16u * 256u; i < 6u * 16u * 256u; ++i) {
        if (new17_f32[i] != 0.0f) {
            std::fprintf(stderr, "FAIL (kvarn_tc T17 all-(-1)): expected exact 0.0f, got %g\n", new17_f32[i]);
            return false;
        }
    }

    // 3. T = 17, desc_override (VRAM scratch) and use_host_direct = true
    // Poison default VRAM codes while these two run so ignoring the override/host descriptor fails.
    {
        const size_t k_bytes = (size_t)kCtxA * 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(pool_a.st.k_bits);
        const size_t v_bytes = (size_t)kCtxA * 2u * (size_t)strata::kernels::kv_kvarn_slice_bytes(pool_a.st.v_bits);
        std::vector<uint8_t> saved_k(k_bytes), saved_v(v_bytes);
        if (cudaMemcpy(saved_k.data(), pool_a.st.k_codes, k_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(saved_v.data(), pool_a.st.v_codes, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemset(pool_a.st.k_codes, 0xA5, k_bytes) != cudaSuccess ||
            cudaMemset(pool_a.st.v_codes, 0xA5, v_bytes) != cudaSuccess) {
            std::fprintf(stderr, "FAIL (kvarn_tc): failed to poison default VRAM codes\n");
            return false;
        }
        auto restore_vram = [&]() {
            cudaMemcpy(pool_a.st.k_codes, saved_k.data(), k_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(pool_a.st.v_codes, saved_v.data(), v_bytes, cudaMemcpyHostToDevice);
        };
        std::vector<float> got_desc_f32, got_host_f32;
        bool ok_ov = run_pair("T17_desc_override", pool_a, h_q17, &h_sp17, kTopk17, 0, kT17, 16,
                              false, pool_a.d_scr_desc, false, nullptr, &got_desc_f32);
        if (ok_ov) {
            ok_ov = run_pair("T17_host_direct", pool_a, h_q17, &h_sp17, kTopk17, 0, kT17, 16,
                             true, nullptr, false, nullptr, &got_host_f32);
        }
        restore_vram();
        if (!ok_ov) return false;
        double ov_rms = 0.0;
        float ov_max = 0.0f;
        if (!check_f32_parity(ref17_f32.data(), got_desc_f32.data(), ref17_f32.size(), 1e-3, ov_rms, ov_max) ||
            !check_f32_parity(ref17_f32.data(), got_host_f32.data(), ref17_f32.size(), 1e-3, ov_rms, ov_max)) {
            std::fprintf(stderr, "FAIL (kvarn_tc): desc_override/host_direct diverged from unpoisoned ref (rms=%.4e)\n", ov_rms);
            return false;
        }
    }

    // 4. Negative / mutation checks: wrong row, skipped tile, swapped heads, and -1 row getting weight MUST fail
    {
        double mut_rms = 0.0;
        float mut_max = 0.0f;
        // (a) Wrong row
        auto sp_wrong = h_sp17;
        sp_wrong[1] = (sp_wrong[1] + 53) % kCtxA;
        std::vector<float> got_wrong;
        if (!run_pair("mut_setup_wrong", pool_a, h_q17, &sp_wrong, kTopk17, 0, kT17, 16, false, nullptr, false, nullptr, &got_wrong)) return false;
        if (check_f32_parity(ref17_f32.data(), got_wrong.data(), ref17_f32.size(), 1e-3, mut_rms, mut_max)) {
            std::fprintf(stderr, "FAIL (kvarn_tc mutation): wrong row was not caught (rms=%.4e)\n", mut_rms);
            return false;
        }
        // (b) Skipped tile (zero out tile 0..31 on token 1)
        auto sp_skip = h_sp17;
        for (int j = 0; j < 32; ++j) sp_skip[1u * (size_t)kTopk17 + (size_t)j] = -1;
        std::vector<float> got_skip;
        if (!run_pair("mut_setup_skip", pool_a, h_q17, &sp_skip, kTopk17, 0, kT17, 16, false, nullptr, false, nullptr, &got_skip)) return false;
        if (check_f32_parity(ref17_f32.data(), got_skip.data(), ref17_f32.size(), 1e-3, mut_rms, mut_max)) {
            std::fprintf(stderr, "FAIL (kvarn_tc mutation): skipped tile was not caught (rms=%.4e)\n", mut_rms);
            return false;
        }
        // (c) Swapped heads (head 0 <-> head 1 on token 0)
        auto got_swap = new17_f32;
        for (int d = 0; d < 256; ++d) std::swap(got_swap[(size_t)d], got_swap[256u + (size_t)d]);
        if (check_f32_parity(ref17_f32.data(), got_swap.data(), ref17_f32.size(), 1e-3, mut_rms, mut_max)) {
            std::fprintf(stderr, "FAIL (kvarn_tc mutation): swapped heads were not caught (rms=%.4e)\n", mut_rms);
            return false;
        }
        // (d) -1 row gets weight (unmask a -1 slot on token 0)
        auto sp_neg = h_sp17;
        sp_neg[0] = 200;
        std::vector<float> got_neg;
        if (!run_pair("mut_setup_neg1", pool_a, h_q17, &sp_neg, kTopk17, 0, kT17, 16, false, nullptr, false, nullptr, &got_neg)) return false;
        if (check_f32_parity(ref17_f32.data(), got_neg.data(), ref17_f32.size(), 1e-3, mut_rms, mut_max)) {
            std::fprintf(stderr, "FAIL (kvarn_tc mutation): unmasked -1 row was not caught (rms=%.4e)\n", mut_rms);
            return false;
        }
    }

    // 5. T = 64, 32 heads (two groups of 16), kvarn5, dense (sparse_idx == nullptr, pos_start = 500)
    {
        KvarnTestPool pool_k5;
        if (!pool_k5.init(kCtxA, 5, 5, false, false) || !pool_k5.append_kv(h_ka, h_va, kCtxA)) {
            std::fprintf(stderr, "FAIL (kvarn_tc): pool_k5 setup failed\n");
            return false;
        }
        auto h_q64_32 = make_bf16_vec(64u * 32u * 256u, 1.0f);
        if (!run_pair("T64_h32_kvarn5_dense", pool_k5, h_q64_32, nullptr, 0, 500, 64, 32, false, nullptr, false)) return false;
    }

    // 6. T = 64, 16 heads, kvarn56, sparse with permuted page_table
    {
        KvarnTestPool pool_k56;
        if (!pool_k56.init(kCtxA, 5, 6, /*with_pt=*/true, false) || !pool_k56.append_kv(h_ka, h_va, kCtxA)) {
            std::fprintf(stderr, "FAIL (kvarn_tc): pool_k56 setup failed\n");
            return false;
        }
        auto h_q64_16 = make_bf16_vec(64u * 16u * 256u, 1.0f);
        const int topk64 = 128;
        std::vector<int32_t> h_sp64(64u * (size_t)topk64);
        for (int t = 0; t < 64; ++t) {
            for (int j = 0; j < topk64; ++j) h_sp64[(size_t)t * (size_t)topk64 + (size_t)j] = (t * 19 + j * 5) % kCtxA;
            if ((t % 7) == 0) h_sp64[(size_t)t * (size_t)topk64 + 63] = -1;
        }
        if (!run_pair("T64_h16_kvarn56_pt", pool_k56, h_q64_16, &h_sp64, topk64, 0, 64, 16, false, nullptr, false)) return false;
    }

    // 7. Extreme scores: (a) one row dominates by >= 80 (sealed & unsealed), (b) all rows equal
    {
        // (a) Dominant row: set K[150] (sealed) and K[17] (unsealed) to +8.0 across all dims, Q to +1.0 -> dot/16 = +128 vs ~0
        auto h_k_dom = h_ka;
        const uint16_t k_big = batch_test_detail::f32_to_bf16(8.0f);
        for (int d = 0; d < 256; ++d) {
            h_k_dom[150u * 256u + (size_t)d] = k_big;
            h_k_dom[17u  * 256u + (size_t)d] = k_big;
        }
        KvarnTestPool pool_dom;
        if (!pool_dom.init(kCtxA, 6, 5, false, false) || !pool_dom.append_kv(h_k_dom, h_va, kCtxA)) return false;
        std::vector<uint16_t> h_q_dom((size_t)kT17 * 16u * 256u, batch_test_detail::f32_to_bf16(1.0f));
        std::vector<int32_t> h_sp_dom((size_t)kT17 * 96u);
        for (int t = 0; t < kT17; ++t) {
            for (int j = 0; j < 96; ++j) h_sp_dom[(size_t)t * 96u + (size_t)j] = (j * 5 + 20) % kCtxA;
            // Ensure only one dominant row per token (sealed row 150 on even tokens, unsealed row 17 on odd)
            for (int j = 0; j < 96; ++j) {
                int& idx = h_sp_dom[(size_t)t * 96u + (size_t)j];
                if (idx == 150 || idx == 17) idx = 200;
            }
            h_sp_dom[(size_t)t * 96u + ((t * 7) % 96)] = ((t & 1) == 0) ? 150 : 17;
        }
        if (!run_pair("T17_extreme_dom80", pool_dom, h_q_dom, &h_sp_dom, 96, 0, kT17, 16, false, nullptr, false)) return false;

        // Sealed group 1: scale 2048, zero point 40000, column factor 0.5. Code 31 decodes to 51744, but 31 * 2048 + 40000 = 103488
        // is above the FP16 limit, so a decode in FP16 has to notice it.
        KvarnTestPool pool_big_v;
        if (!pool_big_v.init(kCtxA, 6, 5, false, false) || !pool_big_v.append_kv(h_ka, h_va, kCtxA)) return false;
        std::vector<uint32_t> h_tm(128u * 2u * 2u);
        const std::vector<uint16_t> h_half(128u, (uint16_t)0x3800u);
        if (cudaMemcpy(h_tm.data(), pool_big_v.st.tok_meta + 128u * 8u, h_tm.size() * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (size_t r = 1; r < h_tm.size(); r += 2) h_tm[r] = 0x6800u | (0x78E2u << 16);
        if (cudaMemcpy(pool_big_v.st.tok_meta + 128u * 8u, h_tm.data(), h_tm.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(pool_big_v.st.grp_meta + 2u * 384u + 256u, h_half.data(), 256u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(pool_big_v.st.grp_meta + 3u * 384u + 256u, h_half.data(), 256u, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        std::vector<int32_t> h_sp_big((size_t)kT17 * 96u);
        for (int t = 0; t < kT17; ++t) {
            for (int j = 0; j < 96; ++j) h_sp_big[(size_t)t * 96u + (size_t)j] = 128 + j + t;
        }
        if (!run_pair("T17_v_fp16_overflow", pool_big_v, h_q_dom, &h_sp_big, 96, 0, kT17, 16, false, nullptr, false)) return false;

        // (b) All rows equal K, distinct V
        std::vector<uint16_t> h_k_eq((size_t)kCtxA * 256u);
        for (int r = 0; r < kCtxA; ++r) {
            std::memcpy(h_k_eq.data() + (size_t)r * 256u, h_ka.data(), 256u * sizeof(uint16_t));
        }
        KvarnTestPool pool_eq;
        if (!pool_eq.init(kCtxA, 6, 5, false, false) || !pool_eq.append_kv(h_k_eq, h_va, kCtxA)) return false;
        if (!run_pair("T17_all_equal", pool_eq, h_q17, &h_sp17, kTopk17, 0, kT17, 16, false, nullptr, false)) return false;
    }

    // 7b. NaN query (exact head/token NaN, all others finite & within limit) and tiny query (2^-125)
    {
        // (a) Single NaN in q at token t=3, head h=5
        constexpr int kNanT = 3, kNanH = 5;
        auto h_q_nan = h_q17;
        h_q_nan[((size_t)kNanT * 16u + (size_t)kNanH) * 256u + 17u] = 0x7FC0u;  // BF16 quiet NaN
        const size_t out_elems = (size_t)kT17 * 16u * 256u;
        __nv_bfloat16 *d_q = nullptr, *d_out_ref = nullptr, *d_out_new = nullptr;
        float *d_f32_ref = nullptr, *d_f32_new = nullptr;
        int32_t* d_sp = nullptr;
        auto cleanup_nan = [&]() {
            if (d_q) cudaFree(d_q);
            if (d_out_ref) cudaFree(d_out_ref);
            if (d_out_new) cudaFree(d_out_new);
            if (d_f32_ref) cudaFree(d_f32_ref);
            if (d_f32_new) cudaFree(d_f32_new);
            if (d_sp) cudaFree(d_sp);
        };
        if (cudaMalloc(&d_q, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_out_ref, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_out_new, out_elems * 2u) != cudaSuccess ||
            cudaMalloc(&d_f32_ref, out_elems * 4u) != cudaSuccess ||
            cudaMalloc(&d_f32_new, out_elems * 4u) != cudaSuccess ||
            cudaMalloc(&d_sp, h_sp17.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_q, h_q_nan.data(), out_elems * 2u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_sp, h_sp17.data(), h_sp17.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup_nan();
            std::fprintf(stderr, "FAIL (kvarn_tc T17_nan_q): alloc/copy failed\n");
            return false;
        }
        nc_mqa_attention_kvarn_ref(d_q, pool_a.st, d_sp, kTopk17, d_out_ref, nullptr, nullptr,
                                   0, kT17, 16, nullptr, nullptr, false, nullptr, d_f32_ref);
        nc_mqa_attention_kvarn(d_q, pool_a.st, d_sp, kTopk17, d_out_new, nullptr, nullptr,
                               0, kT17, 16, nullptr, nullptr, false, nullptr, d_f32_new);
        std::vector<uint16_t> h_bf_new(out_elems);
        std::vector<float> h_f32_ref(out_elems), h_f32_new(out_elems);
        const bool ok_nan_cpy =
            cudaStreamSynchronize(nullptr) == cudaSuccess &&
            cudaMemcpy(h_bf_new.data(),  d_out_new, out_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(h_f32_ref.data(), d_f32_ref, out_elems * 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(h_f32_new.data(), d_f32_new, out_elems * 4u, cudaMemcpyDeviceToHost) == cudaSuccess;
        cleanup_nan();
        if (!ok_nan_cpy) {
            std::fprintf(stderr, "FAIL (kvarn_tc T17_nan_q): sync/copy failed\n");
            return false;
        }
        for (int t = 0; t < kT17; ++t) {
            for (int h = 0; h < 16; ++h) {
                const size_t base = ((size_t)t * 16u + (size_t)h) * 256u;
                if (t == kNanT && h == kNanH) {
                    for (size_t d = 0; d < 256u; ++d) {
                        const bool f32_is_nan = std::isnan(h_f32_new[base + d]);
                        const bool bf16_is_nan = ((h_bf_new[base + d] & 0x7FFFu) > 0x7F80u);
                        if (!f32_is_nan || !bf16_is_nan) {
                            std::fprintf(stderr, "FAIL (kvarn_tc T17_nan_q): expected NaN at (t=%d,h=%d,d=%zu), got f32=%g bf16=0x%04x\n",
                                         t, h, d, h_f32_new[base + d], (unsigned)h_bf_new[base + d]);
                            return false;
                        }
                    }
                } else {
                    double h_rms = 0.0;
                    float h_max = 0.0f;
                    if (!check_f32_parity(h_f32_ref.data() + base, h_f32_new.data() + base, 256u, 1e-3, h_rms, h_max)) {
                        std::fprintf(stderr, "FAIL (kvarn_tc T17_nan_q): non-NaN head (t=%d,h=%d) mismatch (rms=%.4e)\n",
                                     t, h, h_rms);
                        return false;
                    }
                }
            }
        }

        // (b) Tiny query head of 2^-125 (BF16 0x0100) on q[0..15] and 0 on q[16..255]:
        // post-(1/16) FWHT amax = 2^-129 < 2^-126, so 1/amax overflows to +Inf without the tiny-amax guard.
        constexpr int kTinyT = 4, kTinyH = 7;
        auto h_q_tiny = h_q17;
        const size_t tiny_base = ((size_t)kTinyT * 16u + (size_t)kTinyH) * 256u;
        for (size_t d = 0; d < 256u; ++d) {
            h_q_tiny[tiny_base + d] = (d < 16u) ? 0x0100u : 0x0000u;
        }
        std::vector<float> tiny_new_f32;
        if (!run_pair("T17_tiny_q_2m125", pool_a, h_q_tiny, &h_sp17, kTopk17, 0, kT17, 16,
                      false, nullptr, false, nullptr, &tiny_new_f32)) return false;
        for (size_t d = 0; d < 256u; ++d) {
            if (!std::isfinite(tiny_new_f32[tiny_base + d])) {
                std::fprintf(stderr, "FAIL (kvarn_tc T17_tiny_q_2m125): non-finite output at d=%zu\n", d);
                return false;
            }
        }
    }

    // 8. T = 1024, topk = 2048, 16 heads, kvarn65: parity + timing (old vs new)
    {
        const int kT = 1024, kTopk = 2048, kCtx = 2304, kH = 16;
        KvarnTestPool pool_big;
        if (!pool_big.init(kCtx, 6, 5, false, false)) {
            std::fprintf(stderr, "FAIL (kvarn_tc): pool_big init failed\n");
            return false;
        }
        auto h_kb = make_bf16_vec((size_t)kCtx * 256u, 1.0f);
        auto h_vb = make_bf16_vec((size_t)kCtx * 256u, 1.0f);
        if (!pool_big.append_kv(h_kb, h_vb, kCtx)) {
            std::fprintf(stderr, "FAIL (kvarn_tc): pool_big append failed\n");
            return false;
        }
        auto h_qb = make_bf16_vec((size_t)kT * (size_t)kH * 256u, 1.0f);
        std::vector<int32_t> h_spb((size_t)kT * (size_t)kTopk);
        for (int t = 0; t < kT; ++t) {
            const int base_r = (t * 2) % (kCtx - kTopk);
            for (int j = 0; j < kTopk; ++j) h_spb[(size_t)t * (size_t)kTopk + (size_t)j] = base_r + j;
            if ((t % 64) == 0) h_spb[(size_t)t * (size_t)kTopk + 33] = -1;
        }
        // One all-(-1) token in T = 1024
        for (int j = 0; j < kTopk; ++j) h_spb[511u * (size_t)kTopk + (size_t)j] = -1;

        if (!run_pair("T1024_topk2048_h16", pool_big, h_qb, &h_spb, kTopk, 0, kT, kH, false, nullptr, false)) return false;

        // Timing: 1 warmup + 3 timed iterations each
        const size_t out_elems = (size_t)kT * (size_t)kH * 256u;
        __nv_bfloat16 *d_q = nullptr, *d_out = nullptr;
        int32_t* d_sp = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        bool ok_t = (cudaMalloc(&d_q, out_elems * 2u) == cudaSuccess &&
                     cudaMalloc(&d_out, out_elems * 2u) == cudaSuccess &&
                     cudaMalloc(&d_sp, h_spb.size() * sizeof(int32_t)) == cudaSuccess &&
                     cudaMemcpy(d_q, h_qb.data(), out_elems * 2u, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaMemcpy(d_sp, h_spb.data(), h_spb.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaEventCreate(&ev0) == cudaSuccess &&
                     cudaEventCreate(&ev1) == cudaSuccess);
        if (ok_t) {
            constexpr int kIters = 3;
            nc_mqa_attention_kvarn_ref(d_q, pool_big.st, d_sp, kTopk, d_out, nullptr, nullptr, 0, kT, kH, nullptr);
            cudaEventRecord(ev0, nullptr);
            for (int it = 0; it < kIters; ++it) {
                nc_mqa_attention_kvarn_ref(d_q, pool_big.st, d_sp, kTopk, d_out, nullptr, nullptr, 0, kT, kH, nullptr);
            }
            cudaEventRecord(ev1, nullptr);
            cudaEventSynchronize(ev1);
            float ms_old = 0.0f;
            cudaEventElapsedTime(&ms_old, ev0, ev1);
            ms_old /= (float)kIters;

            nc_mqa_attention_kvarn(d_q, pool_big.st, d_sp, kTopk, d_out, nullptr, nullptr, 0, kT, kH, nullptr);
            cudaEventRecord(ev0, nullptr);
            for (int it = 0; it < kIters; ++it) {
                nc_mqa_attention_kvarn(d_q, pool_big.st, d_sp, kTopk, d_out, nullptr, nullptr, 0, kT, kH, nullptr);
            }
            cudaEventRecord(ev1, nullptr);
            cudaEventSynchronize(ev1);
            float ms_new = 0.0f;
            cudaEventElapsedTime(&ms_new, ev0, ev1);
            ms_new /= (float)kIters;

            std::printf("[nc_batch_test]   kvarn_mqa_tc timing (T=1024, topk=2048, h=16, kvarn65): old=%.2f ms, new=%.2f ms (%.2fx)\n",
                        ms_old, ms_new, (ms_new > 0.0f) ? (ms_old / ms_new) : 0.0f);
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (d_q) cudaFree(d_q);
        if (d_out) cudaFree(d_out);
        if (d_sp) cudaFree(d_sp);
        if (!ok_t) {
            std::fprintf(stderr, "FAIL (kvarn_tc): timing allocation failed\n");
            return false;
        }
    }

    std::printf("[nc_batch_test]   PASS: KVarN prefill TC attention parity, edge cases, and mutation checks\n");
    return true;
}

// Test 7 (W4): Picture embeddings in the middle of a prompt, a checkpoint after them,
// then continue with reuse -> logits must be bit-identical to one full read from scratch.
inline bool test_picture_mid_prompt_checkpoint_reuse(const std::string& model_dir, bool with_mtp) {
    std::printf("[nc_batch_test] Picture mid-prompt checkpoint + reuse parity (mtp=%d)...\n", (int)with_mtp);

    NcEngineOpts opts;
    opts.model_dir = model_dir;
    opts.max_ctx = 128;
    opts.max_chunk = 32;
    opts.kv_type = NcKvType::BF16;
    opts.max_slots = 1;
    opts.load_mtp = with_mtp;
    opts.gpu_ids = {0};

    NcEngine eng;
    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "FAIL (pic_reuse): load(mtp=%d): %s\n", (int)with_mtp, err.c_str());
        return false;
    }

    const int H = eng.config().dim;
    auto make_emb = [&](uint64_t seed, int n_tok) {
        uint64_t rng = seed;
        std::vector<uint16_t> e((size_t)n_tok * (size_t)H);
        for (size_t i = 0; i < e.size(); ++i) {
            e[i] = batch_test_detail::f32_to_bf16(batch_test_detail::det_weight(rng, 0.25f));
        }
        return e;
    };
    auto make_img_ids = [&](const char* tag, int n_tok) {
        const NcImageHash h = nc_sha256(reinterpret_cast<const uint8_t*>(tag), std::strlen(tag));
        std::vector<int> ids((size_t)n_tok);
        for (int i = 0; i < n_tok; ++i) ids[(size_t)i] = nc_image_token_id(h, i);
        return ids;
    };

    const std::vector<int> text_a = {1, 3, 10, 11, 12, 14};
    const int n_img_a = 4;
    const auto emb_a = make_emb(0xA11CE001ULL, n_img_a);
    const auto ids_a = make_img_ids("mini_model_picture_A", n_img_a);

    const std::vector<int> text_b = {13, 20, 21, 22, 4, 2};
    const int n_img_b = 3;
    const auto emb_b = make_emb(0xB0B00002ULL, n_img_b);
    const auto ids_b = make_img_ids("mini_model_picture_B", n_img_b);

    const std::vector<int> text_c = {13, 30, 31, 32, 4};

    std::vector<int> pfx_ids;
    pfx_ids.insert(pfx_ids.end(), text_a.begin(), text_a.end());
    pfx_ids.insert(pfx_ids.end(), ids_a.begin(), ids_a.end());
    pfx_ids.insert(pfx_ids.end(), text_b.begin(), text_b.end());

    std::vector<int> full_ids = pfx_ids;
    full_ids.insert(full_ids.end(), ids_b.begin(), ids_b.end());
    full_ids.insert(full_ids.end(), text_c.begin(), text_c.end());

    // 1. Reference full read from scratch (no reuse).
    std::vector<float> ref_logits;
    int ref_greedy = -1;
    std::vector<int> ref_mtp_tokens;
    int ref_mtp_pos = -1;
    eng.reset_slot(0);
    if (!eng.forward_tokens_slot(0, text_a.data(), (int)text_a.size(), false, nullptr, nullptr, err) ||
        !eng.forward_embeddings_bf16_slot(0, emb_a.data(), n_img_a, false, nullptr, nullptr, err, ids_a.data()) ||
        !eng.forward_tokens_slot(0, text_b.data(), (int)text_b.size(), false, nullptr, nullptr, err) ||
        !eng.forward_embeddings_bf16_slot(0, emb_b.data(), n_img_b, false, nullptr, nullptr, err, ids_b.data()) ||
        !eng.forward_tokens_slot(0, text_c.data(), (int)text_c.size(), true, &ref_logits, &ref_greedy, err)) {
        std::fprintf(stderr, "FAIL (pic_reuse): reference full read failed: %s\n", err.c_str());
        return false;
    }
    if (with_mtp) {
        int cur_tok = ref_greedy;
        for (int step = 0; step < 2; ++step) {
            std::vector<int> step_out;
            if (!eng.step_mtp_greedy(cur_tok, 2, step_out, err) || step_out.empty()) {
                std::fprintf(stderr, "FAIL (pic_reuse): reference step_mtp_greedy failed: %s\n", err.c_str());
                return false;
            }
            ref_mtp_tokens.insert(ref_mtp_tokens.end(), step_out.begin(), step_out.end());
            cur_tok = step_out.back();
        }
        ref_mtp_pos = eng.debug_slot_mtp_pos(0);
    }

    // 2. Prefill prefix (including mid-prompt picture A), save checkpoint after it, diverge with extra
    //    reply tokens so live end cannot match, then restore via reuse_prefix_slot and continue with B + text_c.
    eng.reset_slot(0);
    if (!eng.forward_tokens_slot(0, text_a.data(), (int)text_a.size(), false, nullptr, nullptr, err) ||
        !eng.forward_embeddings_bf16_slot(0, emb_a.data(), n_img_a, false, nullptr, nullptr, err, ids_a.data()) ||
        !eng.forward_tokens_slot(0, text_b.data(), (int)text_b.size(), false, nullptr, nullptr, err)) {
        std::fprintf(stderr, "FAIL (pic_reuse): prefix prefill failed: %s\n", err.c_str());
        return false;
    }
    if (!eng.save_prefix_checkpoint_slot(0)) {
        std::fprintf(stderr, "FAIL (pic_reuse): save_prefix_checkpoint_slot failed after picture embeddings\n");
        return false;
    }
    const std::vector<int> diverge = {50, 51, 52};
    if (!eng.forward_tokens_slot(0, diverge.data(), (int)diverge.size(), false, nullptr, nullptr, err)) {
        std::fprintf(stderr, "FAIL (pic_reuse): diverge tokens failed: %s\n", err.c_str());
        return false;
    }

    const int reused = eng.reuse_prefix_slot(0, full_ids.data(), (int)full_ids.size(), err);
    if (reused != (int)pfx_ids.size()) {
        std::fprintf(stderr, "FAIL (pic_reuse): expected reuse=%zu via checkpoint after picture A, got %d\n",
                     pfx_ids.size(), reused);
        return false;
    }
    std::vector<float> got_logits;
    int got_greedy = -1;
    if (!eng.forward_embeddings_bf16_slot(0, emb_b.data(), n_img_b, false, nullptr, nullptr, err, ids_b.data()) ||
        !eng.forward_tokens_slot(0, text_c.data(), (int)text_c.size(), true, &got_logits, &got_greedy, err)) {
        std::fprintf(stderr, "FAIL (pic_reuse): continued prefill after reuse failed: %s\n", err.c_str());
        return false;
    }
    if (got_logits.size() != ref_logits.size() || got_greedy != ref_greedy ||
        std::memcmp(got_logits.data(), ref_logits.data(), ref_logits.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL (pic_reuse): logits not bit-identical (max_abs=%.6e greedy=%d vs %d)\n",
                     batch_test_detail::max_abs_diff(got_logits, ref_logits), got_greedy, ref_greedy);
        return false;
    }
    if (with_mtp) {
        std::vector<int> got_mtp_tokens;
        int cur_tok = got_greedy;
        for (int step = 0; step < 2; ++step) {
            std::vector<int> step_out;
            if (!eng.step_mtp_greedy(cur_tok, 2, step_out, err) || step_out.empty()) {
                std::fprintf(stderr, "FAIL (pic_reuse): reused step_mtp_greedy failed: %s\n", err.c_str());
                return false;
            }
            got_mtp_tokens.insert(got_mtp_tokens.end(), step_out.begin(), step_out.end());
            cur_tok = step_out.back();
        }
        const int got_mtp_pos = eng.debug_slot_mtp_pos(0);
        if (got_mtp_tokens != ref_mtp_tokens || got_mtp_pos != ref_mtp_pos) {
            std::fprintf(stderr, "FAIL (pic_reuse): MTP decode mismatch after checkpoint reuse (mtp_pos=%d vs %d, len=%zu vs %zu)\n",
                         got_mtp_pos, ref_mtp_pos, got_mtp_tokens.size(), ref_mtp_tokens.size());
            return false;
        }
    }

    // 3. Negative mutation check: swapping picture A (different negative IDs) must NOT reuse checkpoint after A.
    const auto ids_a_mut = make_img_ids("mini_model_picture_A_changed", n_img_a);
    std::vector<int> mut_ids = full_ids;
    for (int i = 0; i < n_img_a; ++i) mut_ids[text_a.size() + (size_t)i] = ids_a_mut[(size_t)i];
    const int reused_mut = eng.reuse_prefix_slot(0, mut_ids.data(), (int)mut_ids.size(), err);
    if (reused_mut != 0) {
        std::fprintf(stderr, "FAIL (pic_reuse): mutated picture A must give reuse=0, got %d\n", reused_mut);
        return false;
    }

    std::printf("[nc_batch_test]   PASS: Picture mid-prompt checkpoint + reuse bit-identical (mtp=%d)\n",
                (int)with_mtp);
    return true;
}

inline int run_nc_batch_tests() {
    using namespace batch_test_detail;

    if (!test_slot_router()) return 1;

    namespace fs = std::filesystem;
    const std::string pid_suf = "_" + std::to_string(current_pid());
    TempDirGuard tmp_dir_guard{(fs::temp_directory_path() / ("nc_batch_mini_model" + pid_suf)).string()};
    TempDirGuard tmp_mtp_guard{(fs::temp_directory_path() / ("nc_batch_mini_mtp_model" + pid_suf)).string()};
    TempDirGuard tmp_kld_guard{(fs::temp_directory_path() / ("nc_batch_kld_tmp" + pid_suf)).string()};
    const std::string& tmp_dir = tmp_dir_guard.path;
    const std::string& tmp_mtp_dir = tmp_mtp_guard.path;
    const std::string& tmp_kld_dir = tmp_kld_guard.path;

    if (!create_mini_model(tmp_dir, false)) {
        std::fprintf(stderr, "FAIL: could not create synthetic mini-model in %s\n", tmp_dir.c_str());
        return 1;
    }

    bool ok = true;
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::BF16, 2);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::Q8_0, 2);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::Q8_0, 4);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::Q4_0, 2);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::KVARN5, 2);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::KVARN5, 4);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::KVARN65, 2);
    ok = ok && test_batched_decode_parity(tmp_dir, NcKvType::KVARN56, 2);
    ok = ok && test_interleaved_prefill_and_rewind(tmp_dir, NcKvType::Q8_0);
    ok = ok && test_interleaved_prefill_and_rewind(tmp_dir, NcKvType::KVARN5);
    ok = ok && test_dsa_topk_multiblock();
    ok = ok && test_dsa_indexer_scores_q8_tc();
    ok = ok && test_dsa_topk_batch();
    ok = ok && test_picture_mid_prompt_checkpoint_reuse(tmp_dir, false);

    if (ok) {
        if (!create_mini_model(tmp_mtp_dir, true, true)) {
            std::fprintf(stderr, "FAIL: could not create synthetic structured MTP mini-model in %s\n", tmp_mtp_dir.c_str());
            ok = false;
        }
    }
    if (ok) {
        ok = ok && test_picture_mid_prompt_checkpoint_reuse(tmp_mtp_dir, true);
        ok = ok && test_mtp_batch_2slot(tmp_mtp_dir, "");
        const std::string draft_vocab_path = tmp_mtp_dir + "/draft_vocab.bin";
        std::vector<int32_t> shortlist;
        shortlist.reserve(64);
        for (int32_t id = 0; id < 128; id += 2) shortlist.push_back(id);
        if (!write_draft_vocab_file(draft_vocab_path, shortlist)) {
            std::fprintf(stderr, "FAIL: could not write synthetic draft vocab %s\n", draft_vocab_path.c_str());
            ok = false;
        } else {
            ok = ok && test_mtp_batch_2slot(tmp_mtp_dir, draft_vocab_path);
        }
    }
    if (ok) {
        const std::string draft_vocab_path = tmp_mtp_dir + "/draft_vocab.bin";
        ok = ok && test_mtp_batch_2slot_sample(tmp_mtp_dir);
        ok = ok && test_mtp_emit_filter(tmp_mtp_dir, NcKvType::BF16);
        ok = ok && test_mtp_emit_filter(tmp_mtp_dir, NcKvType::KVARN65);
        ok = ok && test_mtp_draft_sampling_shortlist(tmp_mtp_dir, draft_vocab_path);
        ok = ok && test_mtp_draft_cutoff(tmp_mtp_dir, NcKvType::BF16);
        ok = ok && test_mtp_draft_cutoff(tmp_mtp_dir, NcKvType::KVARN5);
        ok = ok && test_mtp_batch_2slot_pmin(tmp_mtp_dir, NcKvType::BF16);
        ok = ok && test_mtp_batch_2slot_pmin(tmp_mtp_dir, NcKvType::KVARN5);
        ok = ok && test_kquant_linear_f32_many_row();
        ok = ok && test_kquant_linear_all_types_m1_16();
        ok = ok && test_act_q8_writers_m1_9();
        ok = ok && test_tq2_t_experts_parity();
        ok = ok && test_kvarn_mqa_prefill_tc();
        ok = ok && test_sampling_and_pool_parity();
        ok = ok && test_mtp_batch_8slot_parity(tmp_mtp_dir, NcKvType::BF16, false);
        ok = ok && test_mtp_batch_8slot_parity(tmp_mtp_dir, NcKvType::KVARN5, false);
        ok = ok && test_mtp_batch_8slot_parity(tmp_mtp_dir, NcKvType::BF16, true);
        ok = ok && test_mtp_batch_8slot_parity(tmp_mtp_dir, NcKvType::KVARN65, true);
        ok = ok && test_mtp_batch_8slot_sample_parity(tmp_mtp_dir, NcKvType::BF16, true);
        ok = ok && test_mtp_batch_8slot_sample_parity(tmp_mtp_dir, NcKvType::KVARN65, true);
    }

    // ---- Relevance-based KV resident cache (--kv-resident N) tests ----
    if (ok) {
        ok = ok && test_kv_resident_validation(tmp_dir);
        const NcKvType all_kv_types[6] = {
            NcKvType::BF16, NcKvType::Q8_0, NcKvType::Q4_0,
            NcKvType::KVARN5, NcKvType::KVARN65, NcKvType::KVARN56,
        };
        for (NcKvType kt : all_kv_types) {
            ok = ok && test_kv_resident_bit_exact(tmp_dir, kt, 1);
            ok = ok && test_kv_resident_bit_exact(tmp_dir, kt, 2);
        }
        ok = ok && test_kv_resident_mtp_rollback(tmp_mtp_dir, NcKvType::BF16);
        ok = ok && test_kv_resident_mtp_rollback(tmp_mtp_dir, NcKvType::KVARN65);
        ok = ok && test_kv_resident_rewind_continue(tmp_dir, NcKvType::Q8_0);
        ok = ok && test_kv_resident_rewind_continue(tmp_dir, NcKvType::KVARN65);
        ok = ok && test_kv_resident_poison_vram(tmp_dir, NcKvType::BF16);
        ok = ok && test_kv_resident_poison_vram(tmp_dir, NcKvType::KVARN65);
        for (NcKvType kt : all_kv_types) {
            ok = ok && test_kv_resident_overwrite_resident(tmp_dir, kt);
        }
        for (NcKvType kt : all_kv_types) {
            ok = ok && test_kv_resident_lazy_bit_exact(tmp_dir, kt, 1);
            ok = ok && test_kv_resident_lazy_bit_exact(tmp_dir, kt, 2);
        }
        ok = ok && test_kv_resident_lazy_growth_per_slot(tmp_dir, NcKvType::BF16);
        ok = ok && test_kv_resident_lazy_growth_per_slot(tmp_dir, NcKvType::KVARN65);
        ok = ok && test_kv_resident_lazy_rewind_reset(tmp_dir, NcKvType::Q8_0);
        ok = ok && test_kv_resident_lazy_rewind_reset(tmp_dir, NcKvType::KVARN65);
        ok = ok && test_kv_resident_lazy_oom_recovery(tmp_mtp_dir, NcKvType::BF16);
        ok = ok && test_kv_resident_lazy_oom_recovery(tmp_mtp_dir, NcKvType::KVARN65);
        ok = ok && test_kv_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 1);
        ok = ok && test_kv_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 2);
        ok = ok && test_kv_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 1);
        ok = ok && test_kv_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 2);

        // ---- 8-bit DSA indexer K cache (--kv-idx q8), per-layer overrides, and KLD tool tests ----
        ok = ok && test_kv_idx_q8_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 1);
        ok = ok && test_kv_idx_q8_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 2);
        ok = ok && test_kv_idx_q8_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 1);
        ok = ok && test_kv_idx_q8_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 2);
        ok = ok && test_kv_idx_per_layer_override(tmp_mtp_dir);
        for (bool after_other_text : {false, true}) {
            ok = test_checkpoint_in_unsealed_group(tmp_mtp_dir, NcKvType::KVARN65, NcIdxKvType::BF16, after_other_text) && ok;
#if !defined(STRATA_USE_HIP)
            ok = test_checkpoint_in_unsealed_group(tmp_mtp_dir, NcKvType::BF16, NcIdxKvType::KVARN5, after_other_text) && ok;
#endif
        }
#if !defined(STRATA_USE_HIP)
        ok = ok && test_batched_decode_parity(tmp_mtp_dir, NcKvType::BF16, 4, NcIdxKvType::KVARN5);
        ok = ok && test_kv_idx_kvarn5_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 1, 197);
        ok = ok && test_kv_idx_kvarn5_resident_lazy_mtp(tmp_mtp_dir, NcKvType::BF16, 2, 197);
        ok = ok && test_kv_idx_kvarn5_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 1, 197);
        ok = ok && test_kv_idx_kvarn5_resident_lazy_mtp(tmp_mtp_dir, NcKvType::KVARN65, 2, 197);
        ok = ok && test_kv_idx_kvarn5_per_layer_and_elastic(tmp_mtp_dir);
#endif
        ok = ok && test_kld_tool_synthetic(tmp_dir, tmp_kld_dir);

        // ---- Two-stage 2-GPU decode pipeline (--pipeline 1) tests ----
        TempDirGuard tmp_pipe_moe_guard{(fs::temp_directory_path() / ("nc_batch_pipe_moe_model" + pid_suf)).string()};
        const std::string& tmp_pipe_moe_dir = tmp_pipe_moe_guard.path;
        if (!pipe_test_detail::create_mini_pipeline_moe_model(tmp_pipe_moe_dir)) {
            std::fprintf(stderr, "FAIL: could not create 4-block MoE+DSA mini-model in %s\n", tmp_pipe_moe_dir.c_str());
            ok = false;
        } else {
            ok = ok && test_kquant_batch_8slot_parity(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_parity_counts(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_lifecycle(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_kv_features_and_error(tmp_pipe_moe_dir);
            ok = ok && test_prompt_pieces_late_card1(tmp_dir);  // no experts on card 1: nothing else waits for it
            ok = ok && test_pipeline_fallbacks(tmp_dir, tmp_mtp_dir);
            ok = ok && test_pipeline_prefill_piece_counts_and_kv(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_prefill_yield(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_prefill_multiturn_and_image(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_prefill_error_recovery(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_prefill_alias_and_call_modes(tmp_pipe_moe_dir);
            ok = ok && test_pipeline_prefill_double_buf_and_short_tail(tmp_pipe_moe_dir);
            ok = ok && test_kv_resident_prefill_scratch(tmp_pipe_moe_dir, NcKvType::BF16);
            ok = ok && test_kv_resident_prefill_scratch(tmp_pipe_moe_dir, NcKvType::Q8_0);
            ok = ok && test_kv_resident_prefill_scratch(tmp_pipe_moe_dir, NcKvType::KVARN65);
        }
    }

    if (ok) {
        std::printf("[nc_batch_test] ALL BATCH TESTS PASSED\n");
        return 0;
    }
    return 1;
}

}  // namespace strata::nemochonk
