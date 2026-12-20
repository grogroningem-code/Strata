// engine/src/nemochonk/nc_kvarn_test.hpp - Unit & parity tests for NemoChonk KVarN KV cache.
//
// Call `strata::nemochonk::run_nc_kvarn_unit_tests()` from `nc_unit_test.cpp` (returns 0 on pass, non-zero on failure).
// Tests:
//   1. Append + sparse/full MQA attention parity for kvarn5, kvarn65, kvarn56 vs BeeLlama CPU reference
//      (both T=1 split-K merge path and T=20 single-pass n_splits==1 path, unsorted sparse_idx with -1 sentinels).
//   2. Sink (group 0, tokens 0..127) and active tail rows bit-identical FP16 in stage buffer + exact attention.
//   3. Rewind: (a) mid-group rollback across 128-token boundary within tail ring (bit-identical to direct append),
//      (b) deep rollback into an evicted group (unseal from sealed codes + re-append), (c) full reset to 0.
//   4. Multi-group T > 1 prefill appends straddling 128-token boundaries match single-shot and T=1 appends.
#pragma once

#include "nc_kvarn.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::nemochonk {
namespace kvarn_test_detail {

constexpr int kG  = strata::kernels::KVARN_GROUP;       // 128
constexpr int kD  = strata::kernels::KVARN_RECORD_DIM;  // 128
constexpr int kHD = 256;

inline uint16_t f32_to_bf16_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 64u);
    return (uint16_t)((u + ((u >> 16) & 1u) + 0x7FFFu) >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

inline __nv_bfloat16 f32_to_bf16_host(float x) {
    uint16_t bits = f32_to_bf16_bits(x);
    __nv_bfloat16 out;
    std::memcpy(&out, &bits, 2);
    return out;
}

inline float bf16_host_to_f32(__nv_bfloat16 b) {
    uint16_t bits;
    std::memcpy(&bits, &b, 2);
    return bf16_bits_to_f32(bits);
}

inline uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

inline float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// CPU reference: orthonormal 256-point Walsh-Hadamard transform (H_256 / 16).
inline void cpu_fwht_256(float* x) {
    for (int len = 1; len < kHD; len <<= 1) {
        for (int i = 0; i < kHD; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < kHD; ++i) x[i] *= 0.0625f;
}

inline float cpu_sample_std(const float* data, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double)data[i];
    const double mean = sum / (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double)data[i] - mean;
        var += d * d;
    }
    return (float)std::sqrt(var / (double)(n - 1));
}

inline float cpu_imbalance(const float* tile_rc, const float* s_col, const float* s_row) {
    float col_min = 1e30f, col_max = 0.0f;
    float row_min = 1e30f, row_max = 0.0f;
    float buf[kG];
    for (int c = 0; c < kG; ++c) {
        for (int r = 0; r < kD; ++r) buf[r] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
        const float sd = cpu_sample_std(buf, kD);
        col_min = std::min(col_min, sd);
        col_max = std::max(col_max, sd);
    }
    for (int r = 0; r < kD; ++r) {
        for (int c = 0; c < kG; ++c) buf[c] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
        const float sd = cpu_sample_std(buf, kG);
        row_min = std::min(row_min, sd);
        row_max = std::max(row_max, sd);
    }
    return col_max / std::max(col_min, 1e-8f) + row_max / std::max(row_min, 1e-8f);
}

// Faithful BeeLlama CPU reference: 128x128 Sinkhorn + per-row asymmetric affine quantize + dequantize.
inline void cpu_kvarn_quant_dequant_tile(const float* tile_rc, float* out_rc, int bits) {
    float s_row[kD], s_col[kG], best_row[kD], best_col[kG];
    for (int i = 0; i < kD; ++i) { s_row[i] = 1.0f; best_row[i] = 1.0f; }
    for (int i = 0; i < kG; ++i) { s_col[i] = 1.0f; best_col[i] = 1.0f; }
    float best_imb = cpu_imbalance(tile_rc, s_col, s_row);
    float buf[kG];

    for (int it = 0; it < strata::kernels::KVARN_SINKHORN_ITERS; ++it) {
        for (int c = 0; c < kG; ++c) {
            for (int r = 0; r < kD; ++r) buf[r] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
            const float sd = std::clamp(cpu_sample_std(buf, kD), 1e-3f, 1e3f);
            s_col[c] = std::exp(std::clamp(std::log(s_col[c]) + std::log(sd), -0.3f, 10.0f));
        }
        for (int r = 0; r < kD; ++r) {
            for (int c = 0; c < kG; ++c) buf[c] = tile_rc[r * kG + c] / (s_row[r] * s_col[c]);
            const float sd = std::clamp(cpu_sample_std(buf, kG), 1e-3f, 1e3f);
            s_row[r] = std::exp(std::clamp(std::log(s_row[r]) + std::log(sd), -0.3f, 10.0f));
        }
        const float imb = cpu_imbalance(tile_rc, s_col, s_row);
        if (imb <= best_imb) {
            best_imb = imb;
            std::memcpy(best_row, s_row, sizeof(s_row));
            std::memcpy(best_col, s_col, sizeof(s_col));
        }
    }

    const int qmax = (1 << bits) - 1;
    float col_f16[kG];
    for (int c = 0; c < kG; ++c) col_f16[c] = f16_bits_to_f32(f32_to_f16_bits(best_col[c]));

    for (int r = 0; r < kD; ++r) {
        const float sr = best_row[r];
        float bal[kG];
        float lo = 1e30f, hi = -1e30f;
        for (int c = 0; c < kG; ++c) {
            bal[c] = tile_rc[r * kG + c] / (sr * best_col[c]);
            lo = std::min(lo, bal[c]);
            hi = std::max(hi, bal[c]);
        }
        const float qscale = std::max((hi - lo) / (float)qmax, 1e-10f);
        const float sc_f16 = f16_bits_to_f32(f32_to_f16_bits(sr * qscale));
        const float zp_f16 = f16_bits_to_f32(f32_to_f16_bits(sr * lo));
        for (int c = 0; c < kG; ++c) {
            int q = (int)std::round((bal[c] - lo) / qscale);
            q = std::max(0, std::min(qmax, q));
            out_rc[r * kG + c] = ((float)q * sc_f16 + zp_f16) * col_f16[c];
        }
    }
}

// Build CPU reference KVarN-reconstructed K and V (in original unrotated space) for [0, seq_len).
// Groups 0 (sink), sg, and sg-1 (if >= 1) use exact FP16 rotated stage; sealed groups use KVarN quant/dequant.
inline void cpu_kvarn_reconstruct_kv(const std::vector<__nv_bfloat16>& k_bf16,
                                     const std::vector<__nv_bfloat16>& v_bf16,
                                     int seq_len, int k_bits, int v_bits,
                                     std::vector<float>& k_rec_out,
                                     std::vector<float>& v_rec_out) {
    k_rec_out.assign((size_t)seq_len * kHD, 0.0f);
    v_rec_out.assign((size_t)seq_len * kHD, 0.0f);

    // Step 1: Rotate every token via FWHT-256 and round to FP16 (matches stage storage).
    std::vector<float> k_rot((size_t)seq_len * kHD);
    std::vector<float> v_rot((size_t)seq_len * kHD);
    for (int t = 0; t < seq_len; ++t) {
        float rk[kHD], rv[kHD];
        for (int d = 0; d < kHD; ++d) {
            rk[d] = bf16_host_to_f32(k_bf16[(size_t)t * kHD + d]);
            rv[d] = bf16_host_to_f32(v_bf16[(size_t)t * kHD + d]);
        }
        cpu_fwht_256(rk);
        cpu_fwht_256(rv);
        for (int d = 0; d < kHD; ++d) {
            k_rot[(size_t)t * kHD + d] = f16_bits_to_f32(f32_to_f16_bits(rk[d]));
            v_rot[(size_t)t * kHD + d] = f16_bits_to_f32(f32_to_f16_bits(rv[d]));
        }
    }

    const int sg = (seq_len > 0) ? ((seq_len - 1) >> 7) : 0;
    const int n_groups = (seq_len + kG - 1) / kG;
    std::vector<float> tile(kD * kG), deq(kD * kG);

    for (int g = 0; g < n_groups; ++g) {
        const int t0 = g * kG;
        const int t1 = std::min(t0 + kG, seq_len);
        const bool is_exact = (g == 0) || (g == sg) || (g == sg - 1 && g >= 1);
        if (is_exact || (t1 - t0) < kG) {
            for (int t = t0; t < t1; ++t) {
                std::memcpy(&k_rec_out[(size_t)t * kHD], &k_rot[(size_t)t * kHD], kHD * sizeof(float));
                std::memcpy(&v_rec_out[(size_t)t * kHD], &v_rot[(size_t)t * kHD], kHD * sizeof(float));
            }
        } else {
            for (int sl = 0; sl < 2; ++sl) {
                // K: rows = dim_in_slice [0..127], cols = tok [0..127]
                for (int r = 0; r < kD; ++r) {
                    for (int c = 0; c < kG; ++c) {
                        tile[r * kG + c] = k_rot[(size_t)(t0 + c) * kHD + sl * kD + r];
                    }
                }
                cpu_kvarn_quant_dequant_tile(tile.data(), deq.data(), k_bits);
                for (int r = 0; r < kD; ++r) {
                    for (int c = 0; c < kG; ++c) {
                        k_rec_out[(size_t)(t0 + c) * kHD + sl * kD + r] = deq[r * kG + c];
                    }
                }
                // V: rows = tok [0..127], cols = dim_in_slice [0..127]
                for (int r = 0; r < kG; ++r) {
                    for (int c = 0; c < kD; ++c) {
                        tile[r * kD + c] = v_rot[(size_t)(t0 + r) * kHD + sl * kD + c];
                    }
                }
                cpu_kvarn_quant_dequant_tile(tile.data(), deq.data(), v_bits);
                for (int r = 0; r < kG; ++r) {
                    for (int c = 0; c < kD; ++c) {
                        v_rec_out[(size_t)(t0 + r) * kHD + sl * kD + c] = deq[r * kD + c];
                    }
                }
            }
        }
    }

    // Inverse FWHT-256 back to original space for CPU attention reference.
    for (int t = 0; t < seq_len; ++t) {
        cpu_fwht_256(&k_rec_out[(size_t)t * kHD]);
        cpu_fwht_256(&v_rec_out[(size_t)t * kHD]);
    }
}

inline void cpu_mqa_attention_ref(const std::vector<__nv_bfloat16>& q_bf16,
                                  const std::vector<float>& k_f32,
                                  const std::vector<float>& v_f32,
                                  const int32_t* sparse_idx, int topk,
                                  int pos_start, int T, int n_heads,
                                  std::vector<float>& out_f32) {
    out_f32.assign((size_t)T * n_heads * kHD, 0.0f);
    const float scale = 1.0f / 16.0f;
    for (int t = 0; t < T; ++t) {
        const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
        const int32_t* sp_row = sparse_idx ? (sparse_idx + (size_t)t * topk) : nullptr;
        for (int h = 0; h < n_heads; ++h) {
            const int th = t * n_heads + h;
            float qv[kHD];
            for (int d = 0; d < kHD; ++d) qv[d] = bf16_host_to_f32(q_bf16[(size_t)th * kHD + d]) * scale;

            std::vector<double> scores((size_t)kv_len, -1e300);
            double mmax = -1e300;
            for (int i = 0; i < kv_len; ++i) {
                const int pos = sp_row ? sp_row[i] : i;
                if (pos < 0) continue;
                double dot = 0.0;
                const float* kp = &k_f32[(size_t)pos * kHD];
                for (int d = 0; d < kHD; ++d) dot += (double)qv[d] * (double)kp[d];
                scores[(size_t)i] = dot;
                if (dot > mmax) mmax = dot;
            }
            double lsum = 0.0;
            double acc[kHD] = {};
            for (int i = 0; i < kv_len; ++i) {
                const int pos = sp_row ? sp_row[i] : i;
                if (pos < 0) continue;
                const double w = std::exp(scores[(size_t)i] - mmax);
                lsum += w;
                const float* vp = &v_f32[(size_t)pos * kHD];
                for (int d = 0; d < kHD; ++d) acc[d] += w * (double)vp[d];
            }
            float* op = &out_f32[(size_t)th * kHD];
            const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
            for (int d = 0; d < kHD; ++d) op[d] = (float)(acc[d] * inv_l);
        }
    }
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 1.0;
    double max_abs = 0.0;
};

inline Metrics compute_metrics(const std::vector<__nv_bfloat16>& gpu_bf16,
                               const std::vector<float>& ref_f32) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, mabs = 0.0;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        const double a = (double)bf16_host_to_f32(gpu_bf16[i]);
        const double b = (double)ref_f32[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double d = a - b;
        diff2 += d * d;
        mabs = std::max(mabs, std::abs(d));
    }
    Metrics m{};
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    m.rel_l2  = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    m.max_abs = mabs;
    return m;
}

// RAII GPU fixture for a single KVarN DSA layer.
struct KvarnGpuFixture {
    NcKvarnState st{};
    float* d_k_rot = nullptr;
    float* d_v_rot = nullptr;
    float* d_split_o = nullptr;
    float* d_split_ml = nullptr;
    int max_ctx = 0;
    int max_t = 0;
    int n_heads = 16;

    bool init(NcKvType kv_type, int ctx, int tmax, int nh) {
        max_ctx = ctx;
        max_t   = tmax;
        n_heads = nh;
        st.k_bits   = nc_kv_kvarn_k_bits(kv_type);
        st.v_bits   = nc_kv_kvarn_v_bits(kv_type);
        st.head_dim = kHD;
        st.max_ctx  = ctx;
        const size_t slices   = 2;
        const size_t n_groups = (size_t)strata::kernels::kv_kvarn_num_groups(ctx);
        const size_t stage_el = (size_t)strata::kernels::KVARN_STAGE_GROUPS * kG * kHD;
        const size_t split_slots = (size_t)std::max(tmax, 256);

        auto ok = [](cudaError_t e) { return e == cudaSuccess; };
        if (!ok(cudaMalloc(&st.k_codes,  (size_t)ctx * nc_kv_k_row_bytes(kHD, kv_type)))) return false;
        if (!ok(cudaMalloc(&st.v_codes,  (size_t)ctx * nc_kv_v_row_bytes(kHD, kv_type)))) return false;
        if (!ok(cudaMalloc(&st.tok_meta, (size_t)ctx * slices * 4u * sizeof(uint16_t)))) return false;
        if (!ok(cudaMalloc(&st.grp_meta, n_groups * slices * 3u * kD * sizeof(uint16_t)))) return false;
        if (!ok(cudaMalloc(&st.k_stage,  stage_el * sizeof(uint16_t)))) return false;
        if (!ok(cudaMalloc(&st.v_stage,  stage_el * sizeof(uint16_t)))) return false;
        if (!ok(cudaMalloc(&st.meta,     strata::kernels::KVARN_META_INTS * sizeof(int32_t)))) return false;
        if (!ok(cudaMalloc(&st.desc,     sizeof(strata::kernels::KvarnAttnPool)))) return false;
        if (!ok(cudaMalloc(&d_k_rot,     (size_t)tmax * kHD * sizeof(float)))) return false;
        if (!ok(cudaMalloc(&d_v_rot,     (size_t)tmax * kHD * sizeof(float)))) return false;
        if (!ok(cudaMalloc(&d_split_o,   split_slots * (size_t)nh * kHD * sizeof(float)))) return false;
        if (!ok(cudaMalloc(&d_split_ml,  split_slots * (size_t)nh * 2u * sizeof(float)))) return false;

        nc_kvarn_init_state(st, nullptr);
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    ~KvarnGpuFixture() {
        cudaFree(st.k_codes);
        cudaFree(st.v_codes);
        cudaFree(st.tok_meta);
        cudaFree(st.grp_meta);
        cudaFree(st.k_stage);
        cudaFree(st.v_stage);
        cudaFree(st.meta);
        cudaFree(st.desc);
        cudaFree(d_k_rot);
        cudaFree(d_v_rot);
        cudaFree(d_split_o);
        cudaFree(d_split_ml);
    }
};

// Generate realistic anisotropic K/V vectors (varying channel & token scales, stressing Sinkhorn balancing).
inline void gen_anisotropic_kv(std::mt19937& rng, int n_tok,
                               std::vector<__nv_bfloat16>& k_out,
                               std::vector<__nv_bfloat16>& v_out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> ch_scale_k(kHD), ch_scale_v(kHD);
    for (int d = 0; d < kHD; ++d) {
        ch_scale_k[d] = (d % 19 == 0) ? 4.5f : ((d % 7 == 0) ? 0.35f : 1.0f);
        ch_scale_v[d] = (d % 23 == 0) ? 3.5f : ((d % 11 == 0) ? 0.40f : 1.0f);
    }
    k_out.resize((size_t)n_tok * kHD);
    v_out.resize((size_t)n_tok * kHD);
    for (int t = 0; t < n_tok; ++t) {
        const float tok_s = 0.5f + 1.5f * (float)(t % 5) / 4.0f;
        for (int d = 0; d < kHD; ++d) {
            k_out[(size_t)t * kHD + d] = f32_to_bf16_host(nd(rng) * ch_scale_k[d] * tok_s);
            v_out[(size_t)t * kHD + d] = f32_to_bf16_host(nd(rng) * ch_scale_v[d] * tok_s);
        }
    }
}

}  // namespace kvarn_test_detail

inline int run_nc_kvarn_unit_tests() {
    using namespace kvarn_test_detail;
    int fails = 0;
    auto check = [&](bool cond, const char* name, const char* detail = "") {
        std::printf("[%s] %s%s%s\n", cond ? "PASS" : "CHECK", name, (detail && detail[0]) ? " — " : "", detail ? detail : "");
        if (!cond) ++fails;
    };

    const int n_heads = 16;
    const NcKvType modes[3] = { NcKvType::KVARN5, NcKvType::KVARN65, NcKvType::KVARN56 };

    // -------------------------------------------------------------------------
    // Test 1: Append + unsorted sparse read parity for kvarn5, kvarn65, kvarn56
    //         vs both CPU KVarN reference and unquantized FP32 attention.
    // -------------------------------------------------------------------------
    for (NcKvType mode : modes) {
        const int seq_len = 540;  // g0=sink, g1..g2=sealed, g3..g4=tail
        const int topk    = 192;
        std::mt19937 rng(1000u + (unsigned)mode);
        std::vector<__nv_bfloat16> h_k, h_v;
        gen_anisotropic_kv(rng, seq_len, h_k, h_v);

        std::vector<float> k_fp32((size_t)seq_len * kHD), v_fp32((size_t)seq_len * kHD);
        for (size_t i = 0; i < h_k.size(); ++i) {
            k_fp32[i] = bf16_host_to_f32(h_k[i]);
            v_fp32[i] = bf16_host_to_f32(h_v[i]);
        }

        std::vector<float> k_ref_kv, v_ref_kv;
        cpu_kvarn_reconstruct_kv(h_k, h_v, seq_len, nc_kv_kvarn_k_bits(mode), nc_kv_kvarn_v_bits(mode),
                                 k_ref_kv, v_ref_kv);

        KvarnGpuFixture fx;
        if (!fx.init(mode, 1024, 600, n_heads)) {
            check(false, "kvarn_fixture_init", nc_kv_type_name(mode));
            return 1;
        }

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o = nullptr;
        int32_t* d_sp = nullptr;
        cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16));
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        nc_kvarn_append(d_k, d_v, fx.st, fx.d_k_rot, fx.d_v_rot, 0, seq_len, nullptr);

        // Test T=1 (n_splits=32), T=4 (MTP verify, n_splits=32), T=12 (n_splits=4, max_kv>=512), T=20 (n_splits=1).
        for (int T : {1, 4, 12, 20}) {
            const int cur_topk = (T == 12) ? 512 : topk;
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<__nv_bfloat16> h_q((size_t)T * n_heads * kHD);
            for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

            // Unsorted sparse indices mixing sink (0..127), sealed (128..383), tail (384..539), and scattered -1 sentinels.
            std::vector<int32_t> h_sp((size_t)T * cur_topk, -1);
            std::vector<int32_t> pool(seq_len);
            for (int i = 0; i < seq_len; ++i) pool[i] = i;
            for (int t = 0; t < T; ++t) {
                std::shuffle(pool.begin(), pool.end(), rng);
                const int valid = cur_topk - 16;
                for (int i = 0; i < valid; ++i) h_sp[(size_t)t * cur_topk + i] = pool[i];
                // Scatter -1 sentinels inside 8-token tiles (slots 0, 3, 7, 9, 14, 15, ...) as well as trailing.
                std::shuffle(h_sp.begin() + (ptrdiff_t)t * cur_topk,
                             h_sp.begin() + (ptrdiff_t)(t + 1) * cur_topk, rng);
            }

            cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
            cudaMalloc(&d_o, h_q.size() * sizeof(__nv_bfloat16));
            cudaMalloc(&d_sp, h_sp.size() * sizeof(int32_t));
            cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            cudaMemcpy(d_sp, h_sp.data(), h_sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

            nc_mqa_attention_kvarn(d_q, fx.st, d_sp, cur_topk, d_o, fx.d_split_o, fx.d_split_ml,
                                   seq_len - T, T, n_heads, nullptr, nullptr);
            cudaDeviceSynchronize();

            std::vector<__nv_bfloat16> h_o(h_q.size());
            cudaMemcpy(h_o.data(), d_o, h_o.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

            std::vector<float> ref_kvarn, ref_fp32;
            cpu_mqa_attention_ref(h_q, k_ref_kv, v_ref_kv, h_sp.data(), cur_topk, seq_len - T, T, n_heads, ref_kvarn);
            cpu_mqa_attention_ref(h_q, k_fp32,   v_fp32,   h_sp.data(), cur_topk, seq_len - T, T, n_heads, ref_fp32);

            const Metrics mk = compute_metrics(h_o, ref_kvarn);
            const Metrics mf = compute_metrics(h_o, ref_fp32);

            // Justified thresholds:
            // - vs CPU KVarN reference: only BF16 output rounding (~0.004) + FP32 softmax/FWHT ordering -> cos >= 0.9999, rel_l2 <= 0.015.
            // - vs unquantized FP32: 5/6-bit KVarN quantization noise on sealed groups -> cos >= 0.995, rel_l2 <= 0.10.
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s T=%d vs_cpu_kvarn(cos=%.6f rel=%.5f) vs_fp32(cos=%.5f rel=%.4f)",
                          nc_kv_type_name(mode), T, mk.cos_sim, mk.rel_l2, mf.cos_sim, mf.rel_l2);
            check(mk.cos_sim >= 0.9999 && mk.rel_l2 <= 0.015 && mf.cos_sim >= 0.995 && mf.rel_l2 <= 0.10,
                  "kvarn_sparse_attn_parity", buf);

            cudaFree(d_q); cudaFree(d_o); cudaFree(d_sp);
        }

        // ---------------------------------------------------------------------
        // Test 2 (run once on kvarn5): Sink (group 0) & active tail (g3, g4)
        //         bit-identical FP16 in stage buffer + exact attention.
        // ---------------------------------------------------------------------
        if (mode == NcKvType::KVARN5) {
            int32_t h_meta[4] = {};
            cudaMemcpy(h_meta, fx.st.meta, sizeof(h_meta), cudaMemcpyDeviceToHost);
            const size_t stage_el = (size_t)strata::kernels::KVARN_STAGE_GROUPS * kG * kHD;
            std::vector<uint16_t> h_ks(stage_el), h_vs(stage_el);
            cudaMemcpy(h_ks.data(), fx.st.k_stage, stage_el * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vs.data(), fx.st.v_stage, stage_el * sizeof(uint16_t), cudaMemcpyDeviceToHost);

            // For seq_len = 540: sg = 4. Slot 0 = g0 (0..127), slot 3 = g3 (384..511), slot 1 = g4 (512..539).
            bool meta_ok = (h_meta[0] == 4 && h_meta[3] == 3 && h_meta[1] == 4);
            int bit_mismatches = 0;
            auto verify_span = [&](int slot, int t_begin, int t_end) {
                for (int t = t_begin; t < t_end; ++t) {
                    float rk[kHD], rv[kHD];
                    for (int d = 0; d < kHD; ++d) {
                        rk[d] = bf16_host_to_f32(h_k[(size_t)t * kHD + d]);
                        rv[d] = bf16_host_to_f32(h_v[(size_t)t * kHD + d]);
                    }
                    cpu_fwht_256(rk);
                    cpu_fwht_256(rv);
                    const int tok = t & (kG - 1);
                    const size_t base = ((size_t)slot * kG + (size_t)tok) * kHD;
                    for (int d = 0; d < kHD; ++d) {
                        if (h_ks[base + d] != f32_to_f16_bits(rk[d])) ++bit_mismatches;
                        if (h_vs[base + d] != f32_to_f16_bits(rv[d])) ++bit_mismatches;
                    }
                }
            };
            verify_span(0, 0, 128);
            verify_span(3, 384, 512);
            verify_span(1, 512, 540);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "meta={%d,%d,%d,%d} fp16_bit_mismatches=%d",
                          h_meta[0], h_meta[1], h_meta[2], h_meta[3], bit_mismatches);
            check(meta_ok && bit_mismatches == 0, "kvarn_sink_and_tail_bit_identical_fp16", buf);
        }

        cudaFree(d_k); cudaFree(d_v);
    }

    // -------------------------------------------------------------------------
    // Test 3: Rewind (mid-group across 128-token boundary + evicted group + reset 0)
    // -------------------------------------------------------------------------
    {
        std::mt19937 rng(4242u);
        std::vector<__nv_bfloat16> h_k1, h_v1, h_k2, h_v2;
        gen_anisotropic_kv(rng, 650, h_k1, h_v1);
        gen_anisotropic_kv(rng, 200, h_k2, h_v2);

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_q((size_t)n_heads * kHD);
        for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

        __nv_bfloat16 *d_k1 = nullptr, *d_v1 = nullptr, *d_k2 = nullptr, *d_v2 = nullptr;
        __nv_bfloat16 *d_q = nullptr, *d_oa = nullptr, *d_ob = nullptr;
        cudaMalloc(&d_k1, h_k1.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v1, h_v1.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_k2, h_k2.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v2, h_v2.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q,  h_q.size()  * sizeof(__nv_bfloat16));
        cudaMalloc(&d_oa, h_q.size()  * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ob, h_q.size()  * sizeof(__nv_bfloat16));
        cudaMemcpy(d_k1, h_k1.data(), h_k1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v1, h_v1.data(), h_v1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k2, h_k2.data(), h_k2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v2, h_v2.data(), h_v2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q,  h_q.data(),  h_q.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        // 3a: Append 262 (crosses 256), rewind 8 to 254 (inside g1, still in tail ring), append 12 new -> total 266.
        // Compare against direct append of 254 + 12 new.
        KvarnGpuFixture fx_rw, fx_dir;
        fx_rw.init(NcKvType::KVARN5, 1024, 700, n_heads);
        fx_dir.init(NcKvType::KVARN5, 1024, 700, n_heads);

        nc_kvarn_append(d_k1, d_v1, fx_rw.st, fx_rw.d_k_rot, fx_rw.d_v_rot, 0, 262, nullptr);
        nc_kvarn_rewind(fx_rw.st, 254, nullptr);
        nc_kvarn_append(d_k2, d_v2, fx_rw.st, fx_rw.d_k_rot, fx_rw.d_v_rot, 254, 12, nullptr);

        nc_kvarn_append(d_k1, d_v1, fx_dir.st, fx_dir.d_k_rot, fx_dir.d_v_rot, 0, 254, nullptr);
        nc_kvarn_append(d_k2, d_v2, fx_dir.st, fx_dir.d_k_rot, fx_dir.d_v_rot, 254, 12, nullptr);

        nc_mqa_attention_kvarn(d_q, fx_rw.st,  nullptr, 0, d_oa, fx_rw.d_split_o,  fx_rw.d_split_ml,  265, 1, n_heads, nullptr);
        nc_mqa_attention_kvarn(d_q, fx_dir.st, nullptr, 0, d_ob, fx_dir.d_split_o, fx_dir.d_split_ml, 265, 1, n_heads, nullptr);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> oa(h_q.size()), ob(h_q.size());
        cudaMemcpy(oa.data(), d_oa, oa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(ob.data(), d_ob, ob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        const bool exact_3a = (std::memcmp(oa.data(), ob.data(), oa.size() * sizeof(__nv_bfloat16)) == 0);
        check(exact_3a, "kvarn_rewind_across_128_boundary_tail_ring", "bit-identical to direct append");

        // 3b: Append 650 (evicts group 1 from 3-slot tail ring), rewind to 180 (mid-group 1, forces unseal),
        //     append 100 new tokens (180..279), compare vs direct append of 180 + 100 new.
        nc_kvarn_rewind(fx_rw.st, 0, nullptr);
        nc_kvarn_rewind(fx_dir.st, 0, nullptr);
        nc_kvarn_append(d_k1, d_v1, fx_rw.st, fx_rw.d_k_rot, fx_rw.d_v_rot, 0, 650, nullptr);
        nc_kvarn_rewind(fx_rw.st, 180, nullptr);
        nc_kvarn_append(d_k2, d_v2, fx_rw.st, fx_rw.d_k_rot, fx_rw.d_v_rot, 180, 100, nullptr);

        nc_kvarn_append(d_k1, d_v1, fx_dir.st, fx_dir.d_k_rot, fx_dir.d_v_rot, 0, 180, nullptr);
        nc_kvarn_append(d_k2, d_v2, fx_dir.st, fx_dir.d_k_rot, fx_dir.d_v_rot, 180, 100, nullptr);

        nc_mqa_attention_kvarn(d_q, fx_rw.st,  nullptr, 0, d_oa, fx_rw.d_split_o,  fx_rw.d_split_ml,  279, 1, n_heads, nullptr);
        nc_mqa_attention_kvarn(d_q, fx_dir.st, nullptr, 0, d_ob, fx_dir.d_split_o, fx_dir.d_split_ml, 279, 1, n_heads, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(oa.data(), d_oa, oa.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(ob.data(), d_ob, ob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        std::vector<float> ob_f32(ob.size());
        for (size_t i = 0; i < ob.size(); ++i) ob_f32[i] = bf16_host_to_f32(ob[i]);
        const Metrics m3b = compute_metrics(oa, ob_f32);
        char buf3b[128];
        std::snprintf(buf3b, sizeof(buf3b), "evicted_unseal cos=%.6f rel_l2=%.5f", m3b.cos_sim, m3b.rel_l2);
        check(m3b.cos_sim >= 0.998 && m3b.rel_l2 <= 0.05, "kvarn_rewind_evicted_group_unseal", buf3b);

        cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_k2); cudaFree(d_v2);
        cudaFree(d_q); cudaFree(d_oa); cudaFree(d_ob);
    }

    // -------------------------------------------------------------------------
    // Test 4: Multi-group T > 1 prefill straddling 128-token group boundaries
    //         matches single-shot T=420 and token-by-token T=1 bit-identically.
    // -------------------------------------------------------------------------
    {
        const int seq_len = 420;
        std::mt19937 rng(9001u);
        std::vector<__nv_bfloat16> h_k, h_v;
        gen_anisotropic_kv(rng, seq_len, h_k, h_v);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_q((size_t)n_heads * kHD);
        for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        __nv_bfloat16 *d_o1 = nullptr, *d_o2 = nullptr, *d_o3 = nullptr;
        cudaMalloc(&d_k,  h_k.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v,  h_v.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q,  h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o1, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o2, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o3, h_q.size() * sizeof(__nv_bfloat16));
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        KvarnGpuFixture fx_chunks, fx_shot, fx_tok;
        fx_chunks.init(NcKvType::KVARN65, 512, 512, n_heads);
        fx_shot.init(NcKvType::KVARN65,   512, 512, n_heads);
        fx_tok.init(NcKvType::KVARN65,    512, 512, n_heads);

        // Uneven straddling chunks: 70 + 110 + 150 + 90 = 420
        const int chunks[4] = { 70, 110, 150, 90 };
        int pos = 0;
        for (int c : chunks) {
            nc_kvarn_append(d_k + (size_t)pos * kHD, d_v + (size_t)pos * kHD,
                            fx_chunks.st, fx_chunks.d_k_rot, fx_chunks.d_v_rot, pos, c, nullptr);
            pos += c;
        }
        // Single-shot T = 420
        nc_kvarn_append(d_k, d_v, fx_shot.st, fx_shot.d_k_rot, fx_shot.d_v_rot, 0, seq_len, nullptr);
        // Token-by-token T = 1
        for (int t = 0; t < seq_len; ++t) {
            nc_kvarn_append(d_k + (size_t)t * kHD, d_v + (size_t)t * kHD,
                            fx_tok.st, fx_tok.d_k_rot, fx_tok.d_v_rot, t, 1, nullptr);
        }

        nc_mqa_attention_kvarn(d_q, fx_chunks.st, nullptr, 0, d_o1, fx_chunks.d_split_o, fx_chunks.d_split_ml, seq_len - 1, 1, n_heads, nullptr);
        nc_mqa_attention_kvarn(d_q, fx_shot.st,   nullptr, 0, d_o2, fx_shot.d_split_o,   fx_shot.d_split_ml,   seq_len - 1, 1, n_heads, nullptr);
        nc_mqa_attention_kvarn(d_q, fx_tok.st,    nullptr, 0, d_o3, fx_tok.d_split_o,    fx_tok.d_split_ml,    seq_len - 1, 1, n_heads, nullptr);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> o1(h_q.size()), o2(h_q.size()), o3(h_q.size());
        cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), d_o2, o2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(o3.data(), d_o3, o3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        const bool match_shot = (std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(__nv_bfloat16)) == 0);
        const bool match_tok  = (std::memcmp(o1.data(), o3.data(), o1.size() * sizeof(__nv_bfloat16)) == 0);
        check(match_shot && match_tok, "kvarn_multigroup_straddling_prefill_parity",
              "straddling chunks == single-shot == T=1 bit-identically");

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q);
        cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o3);
    }

    // -------------------------------------------------------------------------
    // Test 5: Fused Q8_1 epilogue (out_act_q8 != nullptr, T == 1) byte-exactness
    //         vs nc_quant_bf16_to_act_img for both short (< 512) and long (>= 512) contexts.
    // -------------------------------------------------------------------------
    {
        const int K_tot = n_heads * kHD;
        const size_t act_bytes = nc_act_img_col_bytes(K_tot);
        std::mt19937 rng(5555u);
        std::vector<__nv_bfloat16> h_k, h_v;
        gen_anisotropic_kv(rng, 600, h_k, h_v);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_q((size_t)K_tot);
        for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o = nullptr;
        uint8_t *d_act_fused = nullptr, *d_act_ref = nullptr;
        cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_act_fused, act_bytes);
        cudaMalloc(&d_act_ref,   act_bytes);
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        for (int seq_len : {100, 600}) {
            KvarnGpuFixture fx;
            fx.init(NcKvType::KVARN5, 1024, 600, n_heads);
            nc_kvarn_append(d_k, d_v, fx.st, fx.d_k_rot, fx.d_v_rot, 0, seq_len, nullptr);

            cudaMemset(d_act_fused, 0, act_bytes);
            cudaMemset(d_act_ref,   0, act_bytes);
            nc_mqa_attention_kvarn(d_q, fx.st, nullptr, 0, d_o, fx.d_split_o, fx.d_split_ml,
                                   seq_len - 1, 1, n_heads, nullptr, d_act_fused);
            nc_quant_bf16_to_act_img(d_o, d_act_ref, 1, K_tot, nullptr);
            cudaDeviceSynchronize();

            std::vector<uint8_t> hf(act_bytes), hr(act_bytes);
            cudaMemcpy(hf.data(), d_act_fused, act_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(hr.data(), d_act_ref,   act_bytes, cudaMemcpyDeviceToHost);
            char buf[96];
            std::snprintf(buf, sizeof(buf), "seq_len=%d byte-exact vs nc_quant_bf16_to_act_img", seq_len);
            check(std::memcmp(hf.data(), hr.data(), act_bytes) == 0, "kvarn_fused_q8_1_epilogue", buf);
        }

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o);
        cudaFree(d_act_fused); cudaFree(d_act_ref);
    }

    // -------------------------------------------------------------------------
    // Test 6: Multi-token dense causal attention (sparse_idx == nullptr, T = 20, pos_start > 0).
    // -------------------------------------------------------------------------
    {
        const int pos_start = 300;
        const int T         = 20;
        const int seq_len   = pos_start + T;
        std::mt19937 rng(6666u);
        std::vector<__nv_bfloat16> h_k, h_v;
        gen_anisotropic_kv(rng, seq_len, h_k, h_v);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_q((size_t)T * n_heads * kHD);
        for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

        std::vector<float> k_ref_kv, v_ref_kv;
        cpu_kvarn_reconstruct_kv(h_k, h_v, seq_len, 5, 5, k_ref_kv, v_ref_kv);
        std::vector<float> ref_kvarn;
        cpu_mqa_attention_ref(h_q, k_ref_kv, v_ref_kv, nullptr, 0, pos_start, T, n_heads, ref_kvarn);

        KvarnGpuFixture fx;
        fx.init(NcKvType::KVARN5, 512, 512, n_heads);
        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o = nullptr;
        cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o, h_q.size() * sizeof(__nv_bfloat16));
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        nc_kvarn_append(d_k, d_v, fx.st, fx.d_k_rot, fx.d_v_rot, 0, seq_len, nullptr);
        nc_mqa_attention_kvarn(d_q, fx.st, nullptr, 0, d_o, fx.d_split_o, fx.d_split_ml,
                               pos_start, T, n_heads, nullptr, nullptr);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> h_o(h_q.size());
        cudaMemcpy(h_o.data(), d_o, h_o.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        const Metrics m = compute_metrics(h_o, ref_kvarn);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "pos_start=%d T=%d vs_cpu_kvarn(cos=%.6f rel=%.5f)",
                      pos_start, T, m.cos_sim, m.rel_l2);
        check(m.cos_sim >= 0.9999 && m.rel_l2 <= 0.015, "kvarn_dense_causal_multi_token", buf);

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o);
    }

    // -------------------------------------------------------------------------
    // Test 7: Small --chunk split-K scratch bounds regression test (SHOULD-FIX 1).
    //         Verifies nc_mqa_min_split_slots(Tmax) prevents OOB writes into
    //         d_attn_split_o / d_attn_split_ml for both nc_mqa_attention (BF16)
    //         and nc_mqa_attention_kvarn (KVARN5) when Tmax < 256 and T <= 8.
    // -------------------------------------------------------------------------
    {
        const int Tmax = 6;
        const int T    = 6;
        const int seq_len = 64;
        const size_t slots = nc_mqa_min_split_slots(Tmax);
        const size_t guard = 32;
        const size_t o_elems  = slots * (size_t)n_heads * kHD;
        const size_t ml_elems = slots * (size_t)n_heads * 2u;
        const size_t o_guard  = guard * (size_t)n_heads * kHD;
        const size_t ml_guard = guard * (size_t)n_heads * 2u;
        const float kCanary   = -123456.25f;

        std::mt19937 rng(7777u);
        std::vector<__nv_bfloat16> h_k, h_v;
        gen_anisotropic_kv(rng, seq_len, h_k, h_v);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> h_q((size_t)T * n_heads * kHD);
        for (auto& x : h_q) x = f32_to_bf16_host(nd(rng));

        __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o = nullptr;
        float *d_so = nullptr, *d_sml = nullptr;
        cudaMalloc(&d_k,   h_k.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_v,   h_v.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_q,   h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o,   h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_so,  (o_elems + o_guard) * sizeof(float));
        cudaMalloc(&d_sml, (ml_elems + ml_guard) * sizeof(float));
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        auto check_canary = [&](const char* label) {
            std::vector<float> ho(o_guard), hml(ml_guard);
            cudaMemcpy(ho.data(),  d_so  + o_elems,  o_guard  * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hml.data(), d_sml + ml_elems, ml_guard * sizeof(float), cudaMemcpyDeviceToHost);
            int clobbered = 0;
            for (float v : ho)  if (v != kCanary) ++clobbered;
            for (float v : hml) if (v != kCanary) ++clobbered;
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%s Tmax=%d T=%d slots=%zu guard_clobbered=%d",
                          label, Tmax, T, slots, clobbered);
            check(slots >= (size_t)T * 32u && clobbered == 0, "mqa_small_chunk_split_bounds", buf);
        };

        std::vector<float> init_o(o_elems + o_guard, kCanary);
        std::vector<float> init_ml(ml_elems + ml_guard, kCanary);

        // 7a: Existing nc_mqa_attention (BF16)
        cudaMemcpy(d_so,  init_o.data(),  init_o.size()  * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sml, init_ml.data(), init_ml.size() * sizeof(float), cudaMemcpyHostToDevice);
        nc_mqa_attention(d_q, d_k, d_v, nullptr, 0, d_o, d_so, d_sml,
                         seq_len - T, T, n_heads, kHD, nullptr, nullptr, NcKvType::BF16, false);
        cudaDeviceSynchronize();
        check_canary("bf16");

        // 7b: KVarN nc_mqa_attention_kvarn (KVARN5)
        KvarnGpuFixture fx;
        fx.init(NcKvType::KVARN5, 256, 64, n_heads);
        nc_kvarn_append(d_k, d_v, fx.st, fx.d_k_rot, fx.d_v_rot, 0, seq_len, nullptr);
        cudaMemcpy(d_so,  init_o.data(),  init_o.size()  * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sml, init_ml.data(), init_ml.size() * sizeof(float), cudaMemcpyHostToDevice);
        nc_mqa_attention_kvarn(d_q, fx.st, nullptr, 0, d_o, d_so, d_sml,
                               seq_len - T, T, n_heads, nullptr, nullptr);
        cudaDeviceSynchronize();
        check_canary("kvarn5");

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o);
        cudaFree(d_so); cudaFree(d_sml);
    }

    return fails;
}

}  // namespace strata::nemochonk
