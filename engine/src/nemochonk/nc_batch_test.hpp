// engine/src/nemochonk/nc_batch_test.hpp - Unit tests for parallel batch slots (--parallel / --slots) and NcSlotRouter.
// Header-only so it can be invoked from nc_unit_test.cpp as well as standalone nc_batch_test.cpp.
#pragma once

#include "nc_engine.hpp"
#include "nc_slot_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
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

inline bool test_batched_decode_parity(const std::string& model_dir, NcKvType kv_type, int n_slots) {
    const char* kv_name = kv_type_label(kv_type);
    std::printf("[nc_batch_test] 2. Batched decode parity (%d slots, kv=%s)...\n", n_slots, kv_name);

    // Prompts of different lengths (spanning both < dsa_topk=8 and > dsa_topk=8)
    const std::vector<std::vector<int>> all_prompts = {
        {1, 5, 9, 13, 17},
        {1, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29},
        {1, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52},
        {1, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94},
    };
    const int steps = 6;

    // Step 1: Solo N=1 reference runs
    std::vector<std::vector<int>> ref_tokens((size_t)n_slots);
    std::vector<std::vector<std::vector<float>>> ref_logits((size_t)n_slots);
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
                int tid = next_id;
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

}  // namespace batch_test_detail

inline int run_nc_batch_tests() {
    using namespace batch_test_detail;

    if (!test_slot_router()) return 1;

    namespace fs = std::filesystem;
    const std::string pid_suf = "_" + std::to_string(current_pid());
    TempDirGuard tmp_dir_guard{(fs::temp_directory_path() / ("nc_batch_mini_model" + pid_suf)).string()};
    TempDirGuard tmp_mtp_guard{(fs::temp_directory_path() / ("nc_batch_mini_mtp_model" + pid_suf)).string()};
    const std::string& tmp_dir = tmp_dir_guard.path;
    const std::string& tmp_mtp_dir = tmp_mtp_guard.path;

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

    if (ok) {
        if (!create_mini_model(tmp_mtp_dir, true, true)) {
            std::fprintf(stderr, "FAIL: could not create synthetic structured MTP mini-model in %s\n", tmp_mtp_dir.c_str());
            ok = false;
        }
    }
    if (ok) {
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
        ok = ok && test_mtp_batch_2slot_sample(tmp_mtp_dir);
    }

    if (ok) {
        std::printf("[nc_batch_test] ALL BATCH TESTS PASSED\n");
        return 0;
    }
    return 1;
}

}  // namespace strata::nemochonk
