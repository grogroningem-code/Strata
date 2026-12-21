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
    ok = ok && test_dsa_topk_multiblock();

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
    }

    if (ok) {
        std::printf("[nc_batch_test] ALL BATCH TESTS PASSED\n");
        return 0;
    }
    return 1;
}

}  // namespace strata::nemochonk
