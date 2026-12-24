// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_copy_crew.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_tq_kernels.cuh"
#include "nc_kvarn_test.hpp"
#include "nc_draft_vocab_test.hpp"
#include "nc_batch_test.hpp"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <thread>
#include <numeric>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_tq(uint8_t* dst, NcQuantType qt, int rows, int K, std::mt19937& rng);

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_kquant_gemv4_bitexact_and_bench() {
    bool ok = true;
    auto chk = [&](cudaError_t ce, const char* what) -> bool {
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] kquant_gemv4 CUDA error at %s: %s\n", what, cudaGetErrorString(ce));
            ok = false;
            return false;
        }
        return true;
    };

    std::mt19937 rng(0x4B513436u);
    auto fill_q4k_q6k = [&](NcQuantType qt, int N, int K, std::vector<uint8_t>& buf) {
        const size_t sb_bytes = (qt == NcQuantType::Q4_K) ? 144u : 210u;
        const size_t nsb = (size_t)N * (size_t)(K / 256);
        buf.resize(nsb * sb_bytes);
        for (size_t b = 0; b < nsb; ++b) {
            uint8_t* p = buf.data() + b * sb_bytes;
            for (size_t i = 0; i < sb_bytes; ++i) p[i] = (uint8_t)(rng() & 0xFFu);
            auto mk_f16 = [&]() -> uint16_t {
                uint16_t sign = (uint16_t)((rng() & 1u) << 15);
                uint16_t exp  = (uint16_t)((10u + (rng() % 6u)) << 10);
                uint16_t mant = (uint16_t)(rng() & 0x3FFu);
                return (uint16_t)(sign | exp | mant);
            };
            if (qt == NcQuantType::Q4_K) {
                uint16_t d = mk_f16(), dmin = mk_f16();
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dmin, 2);
            } else {
                uint16_t d = mk_f16();
                std::memcpy(p + 208, &d, 2);
            }
        }
    };

    struct Shape { NcQuantType qt; int N; int K; const char* name; };
    const Shape shapes[] = {
        {NcQuantType::Q4_K, 131,   768,  "Q4_K_N131_K768"},
        {NcQuantType::Q4_K, 1029,  3072, "Q4_K_N1029_K3072"},
        {NcQuantType::Q4_K, 12288, 3072, "Q4_K_N12288_K3072"},
        {NcQuantType::Q4_K, 3072, 12288, "Q4_K_N3072_K12288"},
        {NcQuantType::Q6_K, 131,   768,  "Q6_K_N131_K768"},
        {NcQuantType::Q6_K, 3072,  3072, "Q6_K_N3072_K3072"},
        {NcQuantType::Q6_K, 16389, 3072, "Q6_K_N16389_K3072"},
        {NcQuantType::Q6_K, 49152, 3072, "Q6_K_N49152_K3072"},
    };
    std::uniform_real_distribution<float> adist(-1.5f, 1.5f);

    for (const auto& s : shapes) {
        std::vector<uint8_t> h_w;
        fill_q4k_q6k(s.qt, s.N, s.K, h_w);
        uint8_t* d_w = nullptr;
        uint8_t* d_act = nullptr;
        __nv_bfloat16* d_A = nullptr;
        float* d_c_f32_old = nullptr;
        float* d_c_f32_new = nullptr;
        __nv_bfloat16* d_c_bf16_old = nullptr;
        __nv_bfloat16* d_c_bf16_new = nullptr;

        const size_t act_bytes = 4u * nc_act_img_col_bytes(s.K);
        const size_t a_bytes = (size_t)4 * (size_t)s.K * sizeof(__nv_bfloat16);
        const size_t c_f32_bytes = (size_t)4 * (size_t)s.N * sizeof(float);
        const size_t c_bf16_bytes = (size_t)4 * (size_t)s.N * sizeof(__nv_bfloat16);

        bool alloc_ok =
            chk(cudaMalloc(&d_w, h_w.size()), "malloc d_w") &&
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "memcpy d_w") &&
            chk(cudaMalloc(&d_act, act_bytes), "malloc d_act") &&
            chk(cudaMalloc(&d_A, a_bytes), "malloc d_A") &&
            chk(cudaMalloc(&d_c_f32_old, c_f32_bytes), "malloc d_c_f32_old") &&
            chk(cudaMalloc(&d_c_f32_new, c_f32_bytes), "malloc d_c_f32_new") &&
            chk(cudaMalloc(&d_c_bf16_old, c_bf16_bytes), "malloc d_c_bf16_old") &&
            chk(cudaMalloc(&d_c_bf16_new, c_bf16_bytes), "malloc d_c_bf16_new");

        if (alloc_ok) {
            NcLinearWeight lw;
            lw.qtype = s.qt;
            lw.raw = d_w;
            lw.N = s.N;
            lw.K = s.K;

            std::vector<uint16_t> h_A((size_t)4 * (size_t)s.K);
            for (auto& v : h_A) v = f32_to_bf16(adist(rng));
            chk(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "memcpy d_A");

            for (int M = 2; M <= 4 && ok; ++M) {
                const size_t out_n = (size_t)M * (size_t)s.N;
                nc_quant_bf16_to_act_img(d_A, d_act, M, s.K, nullptr);
                chk(cudaGetLastError(), "quant_act");

                nc_kquant_set_gemv4_override(0);
                nc_kquant_linear_f32(nullptr, d_A, d_act, lw, d_c_f32_old, M, nullptr, d_act, nullptr, 0);
                chk(cudaGetLastError(), "old_f32");
                nc_kquant_linear(nullptr, d_A, d_act, lw, d_c_bf16_old, M, nullptr, d_act, nullptr, 0);
                chk(cudaGetLastError(), "old_bf16");
                chk(cudaDeviceSynchronize(), "sync_old");

                std::vector<uint32_t> f_old(out_n), f_new(out_n);
                std::vector<uint16_t> b_old(out_n), b_new(out_n);
                chk(cudaMemcpy(f_old.data(), d_c_f32_old, out_n * 4, cudaMemcpyDeviceToHost), "d2h f_old");
                chk(cudaMemcpy(b_old.data(), d_c_bf16_old, out_n * 2, cudaMemcpyDeviceToHost), "d2h b_old");

                bool f_nz = false, b_nz = false;
                for (uint32_t v : f_old) if ((v & 0x7FFFFFFFu) != 0u) { f_nz = true; break; }
                for (uint16_t v : b_old) if ((v & 0x7FFFu) != 0u) { b_nz = true; break; }
                if (!f_nz || !b_nz) {
                    std::fprintf(stderr, "[FAIL] kquant_gemv4 old output all zero %s M=%d\n", s.name, M);
                    ok = false;
                    break;
                }

                for (int mode : {1, 2, 3}) {
                    chk(cudaMemset(d_c_f32_new, 0xCD, out_n * 4), "memset f_new");
                    chk(cudaMemset(d_c_bf16_new, 0xCD, out_n * 2), "memset b_new");

                    nc_kquant_set_gemv4_override(mode);
                    nc_kquant_linear_f32(nullptr, d_A, d_act, lw, d_c_f32_new, M, nullptr, d_act, nullptr, 0);
                    chk(cudaGetLastError(), "new_f32");
                    nc_kquant_linear(nullptr, d_A, d_act, lw, d_c_bf16_new, M, nullptr, d_act, nullptr, 0);
                    chk(cudaGetLastError(), "new_bf16");
                    chk(cudaDeviceSynchronize(), "sync_new");

                    chk(cudaMemcpy(f_new.data(), d_c_f32_new, out_n * 4, cudaMemcpyDeviceToHost), "d2h f_new");
                    chk(cudaMemcpy(b_new.data(), d_c_bf16_new, out_n * 2, cudaMemcpyDeviceToHost), "d2h b_new");

                    if (f_old != f_new) {
                        std::fprintf(stderr, "[FAIL] kquant_gemv4 bit-exact f32 mismatch %s M=%d mode=%d\n", s.name, M, mode);
                        ok = false;
                    }
                    if (b_old != b_new) {
                        std::fprintf(stderr, "[FAIL] kquant_gemv4 bit-exact bf16 mismatch %s M=%d mode=%d\n", s.name, M, mode);
                        ok = false;
                    }
                }
            }
        }

        if (d_w)          chk(cudaFree(d_w), "free d_w");
        if (d_act)        chk(cudaFree(d_act), "free d_act");
        if (d_A)          chk(cudaFree(d_A), "free d_A");
        if (d_c_f32_old)  chk(cudaFree(d_c_f32_old), "free d_c_f32_old");
        if (d_c_f32_new)  chk(cudaFree(d_c_f32_new), "free d_c_f32_new");
        if (d_c_bf16_old) chk(cudaFree(d_c_bf16_old), "free d_c_bf16_old");
        if (d_c_bf16_new) chk(cudaFree(d_c_bf16_new), "free d_c_bf16_new");
    }

    auto bench_shape = [&](NcQuantType qt, int N, int K, bool f32_out, int iters, const char* label) {
        const size_t sb_bytes = (qt == NcQuantType::Q4_K) ? 144u : 210u;
        const size_t w_bytes = (size_t)N * (size_t)(K / 256) * sb_bytes;
        uint8_t* d_w = nullptr;
        uint8_t* d_act = nullptr;
        __nv_bfloat16* d_A = nullptr;
        void* d_C = nullptr;
        if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) {
            std::printf("[INFO] kquant_gemv4 bench %s skipped (OOM %.1f MB)\n", label, (double)w_bytes / 1e6);
            return;
        }
        bool b_ok =
            chk(cudaMemset(d_w, 0x3C, w_bytes), "bench memset d_w") &&
            chk(cudaMalloc(&d_act, 4u * nc_act_img_col_bytes(K)), "bench malloc d_act") &&
            chk(cudaMalloc(&d_A, (size_t)4 * (size_t)K * sizeof(__nv_bfloat16)), "bench malloc d_A") &&
            chk(cudaMemset(d_A, 0x3F, (size_t)4 * (size_t)K * sizeof(__nv_bfloat16)), "bench memset d_A") &&
            chk(cudaMalloc(&d_C, (size_t)4 * (size_t)N * (f32_out ? 4u : 2u)), "bench malloc d_C");
        if (b_ok) {
            nc_quant_bf16_to_act_img(d_A, d_act, 4, K, nullptr);
            chk(cudaGetLastError(), "bench quant_act");

            NcLinearWeight lw;
            lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

            auto run_ms = [&](int mode) -> float {
                nc_kquant_set_gemv4_override(mode);
                for (int w = 0; w < 5; ++w) {
                    if (f32_out) nc_kquant_linear_f32(nullptr, d_A, d_act, lw, (float*)d_C, 4, nullptr, d_act, nullptr, 0);
                    else         nc_kquant_linear(nullptr, d_A, d_act, lw, (__nv_bfloat16*)d_C, 4, nullptr, d_act, nullptr, 0);
                }
                cudaEvent_t t0 = nullptr, t1 = nullptr;
                chk(cudaEventCreate(&t0), "bench eventCreate t0");
                chk(cudaEventCreate(&t1), "bench eventCreate t1");
                chk(cudaEventRecord(t0), "bench eventRecord t0");
                for (int it = 0; it < iters; ++it) {
                    if (f32_out) nc_kquant_linear_f32(nullptr, d_A, d_act, lw, (float*)d_C, 4, nullptr, d_act, nullptr, 0);
                    else         nc_kquant_linear(nullptr, d_A, d_act, lw, (__nv_bfloat16*)d_C, 4, nullptr, d_act, nullptr, 0);
                }
                chk(cudaGetLastError(), "bench kernel");
                chk(cudaEventRecord(t1), "bench eventRecord t1");
                chk(cudaEventSynchronize(t1), "bench eventSync t1");
                float ms = 0.0f;
                chk(cudaEventElapsedTime(&ms, t0, t1), "bench elapsed");
                chk(cudaEventDestroy(t0), "bench eventDestroy t0");
                chk(cudaEventDestroy(t1), "bench eventDestroy t1");
                return ms / (float)iters;
            };

            const float old_ms = run_ms(0);
            const float new_ms = run_ms(1);
            const double gbs_old = (double)w_bytes / (old_ms * 1e6);
            const double gbs_new = (double)w_bytes / (new_ms * 1e6);
            const float denom = (new_ms > 1e-6f) ? new_ms : 1e-6f;
            std::printf("[BENCH] kquant_gemv4 %s (M=4): old=%.3f ms (%.0f GB/s)  new=%.3f ms (%.0f GB/s)  speedup=%.2fx\n",
                        label, old_ms, gbs_old, new_ms, gbs_new, old_ms / denom);
        }

        if (d_w)   chk(cudaFree(d_w), "bench free d_w");
        if (d_act) chk(cudaFree(d_act), "bench free d_act");
        if (d_A)   chk(cudaFree(d_A), "bench free d_A");
        if (d_C)   chk(cudaFree(d_C), "bench free d_C");
    };

    bench_shape(NcQuantType::Q6_K, 262144, 3072, true,  20, "N=262144 K=3072 Q6_K f32");
    bench_shape(NcQuantType::Q4_K, 9216,   3072, false, 50, "N=9216 K=3072 Q4_K bf16");
    nc_kquant_set_gemv4_override(-1);

    std::printf("[%s] kquant_gemv4 bit-exact parity (M=2..4, Q4_K/Q6_K, f32/bf16, non-div N)\n",
                ok ? "PASS/CHECK" : "FAIL");
    return ok;
}

static bool test_kquant_undersized_scratch_fallback() {
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[2] = {NcQuantType::Q4_K, NcQuantType::Q6_K};
    const int M = 9, N = 64, K = 512;
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        std::vector<uint16_t> h_a((size_t)M * K);
        for (int i = 0; i < M * K; ++i) h_a[(size_t)i] = f32_to_bf16(dist(rng));

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_deq_tiny = nullptr;
        __nv_bfloat16 *d_bf16_ref = nullptr, *d_bf16_got = nullptr;
        float *d_f32_ref = nullptr, *d_f32_got = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, (size_t)M * K * 2);
        cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_deq_tiny, 16);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));
        cudaMalloc(&d_bf16_ref, (size_t)M * N * 2);
        cudaMalloc(&d_bf16_got, (size_t)M * N * 2);
        cudaMalloc(&d_f32_ref, (size_t)M * N * 4);
        cudaMalloc(&d_f32_got, (size_t)M * N * 4);

        NcLinearWeight lw{};
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        for (int m = 0; m < M; ++m) {
            nc_linear_f32(cublas, d_a + (size_t)m * K, lw, d_f32_ref + (size_t)m * N, 1,
                          nullptr, nullptr, nullptr, d_act, 0);
            nc_linear(cublas, d_a + (size_t)m * K, lw, d_bf16_ref + (size_t)m * N, 1,
                      nullptr, nullptr, nullptr, d_act, 0);
        }
        cudaDeviceSynchronize();

        std::vector<float> ref_f32((size_t)M * N);
        std::vector<uint16_t> ref_bf16((size_t)M * N);
        cudaMemcpy(ref_f32.data(), d_f32_ref, (size_t)M * N * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref_bf16.data(), d_bf16_ref, (size_t)M * N * 2, cudaMemcpyDeviceToHost);

        double max_f32 = 0.0, max_bf16 = 0.0;
        int bf16_bit_diff = 0;
        bool finite_ok = true;
        for (int mode = 0; mode < 2; ++mode) {
            __nv_bfloat16* scr = (mode == 0) ? d_deq_tiny : nullptr;
            const size_t scr_elems = (mode == 0) ? 1u : 0u;
            cudaMemset(d_f32_got, 0x5A, (size_t)M * N * 4);
            cudaMemset(d_bf16_got, 0x5A, (size_t)M * N * 2);

            nc_linear_f32(cublas, d_a, lw, d_f32_got, M, scr, nullptr, nullptr, d_act, scr_elems);
            nc_linear(cublas, d_a, lw, d_bf16_got, M, scr, nullptr, nullptr, d_act, scr_elems);
            cudaDeviceSynchronize();

            std::vector<float> got_f32((size_t)M * N);
            std::vector<uint16_t> got_bf16((size_t)M * N);
            cudaMemcpy(got_f32.data(), d_f32_got, (size_t)M * N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_bf16.data(), d_bf16_got, (size_t)M * N * 2, cudaMemcpyDeviceToHost);

            for (size_t i = 0; i < (size_t)M * N; ++i) {
                if (!std::isfinite(got_f32[i]) || !std::isfinite(ref_f32[i])) finite_ok = false;
                max_f32 = std::max(max_f32, (double)std::fabs(got_f32[i] - ref_f32[i]));
                max_bf16 = std::max(max_bf16, (double)std::fabs(bf16_to_f32(got_bf16[i]) - bf16_to_f32(ref_bf16[i])));
                if (got_bf16[i] != ref_bf16[i]) bf16_bit_diff++;
            }
        }

        const bool pass = finite_ok && max_f32 == 0.0 && max_bf16 == 0.0 && bf16_bit_diff == 0;
        std::printf("[%s] K-Quant %-4s undersized/null scratch fallback (M=%d): max_f32=%.1e max_bf16=%.1e bit_diff=%d\n",
                    pass ? "PASS/CHECK" : "FAIL", nc_qtype_name(qt), M, max_f32, max_bf16, bf16_bit_diff);
        if (!pass) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_deq_tiny); cudaFree(d_act);
        cudaFree(d_bf16_ref); cudaFree(d_bf16_got); cudaFree(d_f32_ref); cudaFree(d_f32_got);
    }

    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_copy_crew() {
    bool ok = true;
    const size_t cap = 1376256;
    std::vector<uint8_t> src(6 * cap + 7), dst(3 * (cap + 64) + 64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)((i * 2654435761u) >> 13);
    uint8_t* const d0 = (uint8_t*)(((uintptr_t)dst.data() + 63) & ~(uintptr_t)63);
    for (int helpers : {0, 1, 4}) {
        NcCopyCrew crew(helpers);
        for (int it = 0; it < 400; ++it) {
            const int n = 1 + it % 3;
            const size_t bytes = it % 5 == 0 ? cap : (it % 5 == 1 ? 1 : (size_t)(it * 7919) % cap + 1);
            const size_t skew = it % 7 == 3 ? 5 : 0;  // unaligned target
            std::memset(dst.data(), 0xEE, dst.size());
            uint8_t* d[3];
            const uint8_t* s[3];
            for (int i = 0; i < n; ++i) {
                d[i] = d0 + (size_t)i * (cap + 64) + skew;
                s[i] = src.data() + (size_t)((it + i * 2) % 5) * cap + (size_t)(it % 7);
            }
            crew.copy(d, s, n, bytes);
            for (int i = 0; i < n; ++i) ok &= std::memcmp(d[i], s[i], bytes) == 0 && d[i][bytes] == 0xEE;
            if (it % 100 == 99) std::this_thread::sleep_for(std::chrono::milliseconds(12));  // helpers fall asleep
        }
    }
    std::printf("[%s] copy crew\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

namespace strata::nemochonk {
uint64_t nc_tq_fast_launches() noexcept;
uint64_t nc_tq_tex_launches() noexcept;
uint64_t nc_tq_batched_t1_launches() noexcept;
void nc_tq_experts_gpu_batched_ref_qt(
    NcQuantType qt, const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    uint8_t* latent_act_scratch, uint8_t* inter_act_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs, cudaStream_t stream);
void nc_tq_set_tex_override(int mode) noexcept;
bool nc_tq_tex_cache_ready(int dev) noexcept;
}

static bool test_tq_fast_decode_bitexact_and_bench() {
    bool ok = true;
    struct TexOvGuard {
        TexOvGuard() { strata::nemochonk::nc_tq_set_tex_override(0); }
        ~TexOvGuard() { strata::nemochonk::nc_tq_set_tex_override(-1); }
    } tex_ov_guard;
    auto chk = [&](cudaError_t ce, const char* what) -> bool {
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] tq_fast CUDA error at %s: %s\n", what, cudaGetErrorString(ce));
            ok = false;
            return false;
        }
        return true;
    };

    const char* env_fast = std::getenv("STRATA_NC_TQ_FAST");
    const bool expect_fast = !(env_fast && env_fast[0] == '0' && env_fast[1] == '\0');

    const int L = 768;
    const int I = 4096;
    const size_t l_cs = nc_act_img_col_bytes(L);
    const size_t i_cs = nc_act_img_col_bytes(I);
    constexpr int MAX_TOK = 9;
    constexpr int MAX_GRPS = 40;
    constexpr int MAX_TASKS = 40;

    const NcQuantType qtypes[] = { NcQuantType::TQK6, NcQuantType::TQK7, NcQuantType::TQ2_T };
    const std::pair<int, int> pairs[] = { {0, 0}, {1, 1}, {2, 2}, {0, 2} };
    const int rows_list[] = {1, 2, 3, 4, 8};

    std::mt19937 rng(0xC0DE7021u);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.3f);

    __nv_bfloat16* d_lat = nullptr;
    uint8_t* d_lat_q8 = nullptr;
    uint8_t* d_glat_q8 = nullptr;
    uint8_t* d_inter_q8 = nullptr;
    float* d_acc_ref = nullptr;
    float* d_acc_new = nullptr;
    GpuExpertGroup* d_grps = nullptr;
    int32_t* d_tok = nullptr;
    float* d_wt = nullptr;
    uint8_t* d_exps = nullptr;
    float* d_had_w1 = nullptr;
    float* d_had_w2 = nullptr;

    const size_t max_blk = 2u + 4u * 8u;
    const size_t max_w1b = (size_t)I * (size_t)(L >> 7) * max_blk;
    const size_t max_w2b = (size_t)L * (size_t)(I >> 7) * max_blk;
    const size_t max_exp_b = max_w1b + max_w2b;

    bool alloc_ok =
        chk(cudaMalloc(&d_lat, (size_t)MAX_TOK * L * sizeof(__nv_bfloat16)), "malloc d_lat") &&
        chk(cudaMalloc(&d_lat_q8, (size_t)MAX_TOK * l_cs), "malloc d_lat_q8") &&
        chk(cudaMalloc(&d_glat_q8, (size_t)MAX_TASKS * l_cs), "malloc d_glat_q8") &&
        chk(cudaMalloc(&d_inter_q8, (size_t)MAX_TASKS * i_cs), "malloc d_inter_q8") &&
        chk(cudaMalloc(&d_acc_ref, (size_t)MAX_TOK * L * sizeof(float)), "malloc d_acc_ref") &&
        chk(cudaMalloc(&d_acc_new, (size_t)MAX_TOK * L * sizeof(float)), "malloc d_acc_new") &&
        chk(cudaMalloc(&d_grps, (size_t)MAX_GRPS * sizeof(GpuExpertGroup)), "malloc d_grps") &&
        chk(cudaMalloc(&d_tok, (size_t)MAX_TASKS * sizeof(int32_t)), "malloc d_tok") &&
        chk(cudaMalloc(&d_wt, (size_t)MAX_TASKS * sizeof(float)), "malloc d_wt") &&
        chk(cudaMalloc(&d_exps, (size_t)MAX_GRPS * max_exp_b), "malloc d_exps") &&
        chk(cudaMalloc(&d_had_w1, (size_t)L * sizeof(float)), "malloc d_had_w1") &&
        chk(cudaMalloc(&d_had_w2, (size_t)I * sizeof(float)), "malloc d_had_w2");

    int checks = 0;
    uint64_t fast_hits = 0;

    if (alloc_ok) {
        std::vector<__nv_bfloat16> h_lat((size_t)MAX_TOK * L);
        for (auto& v : h_lat) v = __float2bfloat16(ndist(rng));
        chk(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d lat");

        std::vector<float> h_had_w1((size_t)L), h_had_w2((size_t)I);
        for (auto& s : h_had_w1) s = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& s : h_had_w2) s = (rng() & 1u) ? 1.0f : -1.0f;
        chk(cudaMemcpy(d_had_w1, h_had_w1.data(), h_had_w1.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d had_w1");
        chk(cudaMemcpy(d_had_w2, h_had_w2.data(), h_had_w2.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d had_w2");

        auto run_and_compare = [&](NcQuantType q1, NcQuantType q2, int rows,
                                   const std::vector<GpuExpertGroup>& hgrps,
                                   const std::vector<int32_t>& htok,
                                   const std::vector<float>& hwt,
                                   int had_cfg, const char* tag) {
            const int n_grps = (int)hgrps.size();
            const int tot = (int)htok.size();
            const bool had_w1 = (had_cfg != 0);
            const bool had_w2 = (had_cfg != 0);
            const float* s1 = (had_cfg == 2) ? d_had_w1 : nullptr;
            const float* s2 = (had_cfg == 2) ? d_had_w2 : nullptr;
            if (!chk(cudaMemcpy(d_grps, hgrps.data(), (size_t)n_grps * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "h2d grps")) return;
            if (!chk(cudaMemcpy(d_tok, htok.data(), (size_t)tot * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok")) return;
            if (!chk(cudaMemcpy(d_wt, hwt.data(), (size_t)tot * sizeof(float), cudaMemcpyHostToDevice), "h2d wt")) return;
            if (!chk(cudaMemset(d_acc_ref, 0, (size_t)rows * L * sizeof(float)), "zero ref")) return;
            if (!chk(cudaMemset(d_acc_new, 0, (size_t)rows * L * sizeof(float)), "zero new")) return;

            nc_tq_experts_gpu_grouped_ref(d_lat, rows, d_grps, n_grps, tot, d_tok, d_wt,
                                          d_lat_q8, d_glat_q8, d_inter_q8, d_acc_ref,
                                          L, I, 16.0f, had_w1, s1, had_w2, s2, nullptr, q1, q2);
            if (!chk(cudaGetLastError(), "grouped_ref launch")) return;

            const uint64_t f0 = strata::nemochonk::nc_tq_fast_launches();
            nc_tq_experts_gpu_grouped(d_lat, rows, d_grps, n_grps, tot, d_tok, d_wt,
                                      d_lat_q8, d_glat_q8, d_inter_q8, d_acc_new,
                                      L, I, 16.0f, had_w1, s1, had_w2, s2, nullptr, q1, q2);
            if (!chk(cudaGetLastError(), "grouped_fast launch")) return;
            const uint64_t hit = strata::nemochonk::nc_tq_fast_launches() - f0;
            fast_hits += hit;
            if (hit != (expect_fast ? 1u : 0u)) {
                std::fprintf(stderr, "[FAIL] tq_fast launches=%llu expected=%d rows=%d %s\n",
                             (unsigned long long)hit, expect_fast ? 1 : 0, rows, tag);
                ok = false;
            }

            if (!chk(cudaDeviceSynchronize(), "sync")) return;
            std::vector<float> href((size_t)rows * L), hnew((size_t)rows * L);
            if (!chk(cudaMemcpy(href.data(), d_acc_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref")) return;
            if (!chk(cudaMemcpy(hnew.data(), d_acc_new, hnew.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h new")) return;

            if (std::memcmp(href.data(), hnew.data(), href.size() * sizeof(float)) != 0) {
                size_t bad = 0;
                float max_d = 0.0f;
                for (size_t i = 0; i < href.size(); ++i) {
                    const uint32_t a = *reinterpret_cast<const uint32_t*>(&href[i]);
                    const uint32_t b = *reinterpret_cast<const uint32_t*>(&hnew[i]);
                    if (a != b) {
                        bad++;
                        max_d = std::max(max_d, std::fabs(href[i] - hnew[i]));
                    }
                }
                std::fprintf(stderr, "[FAIL] tq_fast bit-exact (%s,%s) rows=%d %s had=%d bad=%zu max_diff=%.6g\n",
                             nc_qtype_name(q1), nc_qtype_name(q2), rows, tag, had_cfg, bad, max_d);
                ok = false;
            }
            checks++;
        };

        for (const auto& pr : pairs) {
            const NcQuantType q1 = qtypes[pr.first];
            const NcQuantType q2 = qtypes[pr.second];
            const int kb1 = nc_qtype_tq_kbits(q1);
            const int kb2 = nc_qtype_tq_kbits(q2);
            const size_t w1b = (size_t)I * (size_t)(L >> 7) * (2u + 4u * (size_t)kb1);
            const size_t w2b = (size_t)L * (size_t)(I >> 7) * (2u + 4u * (size_t)kb2);
            const size_t exp_b = w1b + w2b;
            const int n_exp = 6;

            std::vector<uint8_t> h_exps((size_t)n_exp * exp_b);
            for (int e = 0; e < n_exp; ++e) {
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b,       q1, I, L, rng);
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b + w1b, q2, L, I, rng);
            }
            if (!chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d exps")) break;

            for (int rows : rows_list) {
                for (int mode = 0; mode < 2 && ok; ++mode) {
                    std::vector<GpuExpertGroup> hgrps;
                    std::vector<int32_t> htok;
                    std::vector<float> hwt;
                    int tot = 0;
                    if (mode == 0) {
                        for (int r = 0; r < rows; ++r) {
                            const int e = r % n_exp;
                            const uint8_t* base = d_exps + (size_t)e * exp_b;
                            hgrps.push_back(GpuExpertGroup{base, nullptr, base + w1b, nullptr, tot, 1});
                            htok.push_back(r);
                            hwt.push_back(wdist(rng));
                            tot += 1;
                        }
                    } else {
                        int r = 0;
                        int g = 0;
                        while (r < rows || g < 2) {
                            const int cnt = (g == 0) ? 1 : std::max(1, std::min(rows, (g == 1) ? rows : 3));
                            const int e = g % n_exp;
                            const uint8_t* base = d_exps + (size_t)e * exp_b;
                            hgrps.push_back(GpuExpertGroup{base, nullptr, base + w1b, nullptr, tot, cnt});
                            for (int j = 0; j < cnt; ++j) {
                                htok.push_back((r + j) % rows);
                                hwt.push_back(wdist(rng));
                            }
                            tot += cnt;
                            r += cnt;
                            g++;
                            if (g >= 4) break;
                        }
                    }
                    // had_cfg: 0 = off, 1 = had_w1/had_w2 true with nullptr signs, 2 = true with sign vectors
                    for (int had_cfg = 0; had_cfg < 3 && ok; ++had_cfg) {
                        run_and_compare(q1, q2, rows, hgrps, htok, hwt, had_cfg, mode == 0 ? "1tok" : "multi");
                    }
                }
            }

            // Group of 9 entries (8 + 1 chunk split in k_tq_moe_w1_grouped_fast); 8 rows, because more than 8 rows take the imma kernels
            if (ok) {
                std::vector<GpuExpertGroup> hgrps = { GpuExpertGroup{d_exps, nullptr, d_exps + w1b, nullptr, 0, 9} };
                std::vector<int32_t> htok(9);
                std::vector<float> hwt(9);
                for (int j = 0; j < 9; ++j) {
                    htok[(size_t)j] = j % 8;
                    hwt[(size_t)j] = wdist(rng);
                }
                for (int had_cfg = 0; had_cfg < 3 && ok; ++had_cfg) {
                    run_and_compare(q1, q2, 8, hgrps, htok, hwt, had_cfg, "grp9(8+1)");
                }
            }
        }

        // Benchmark: 10 groups x 1 token and 40 groups x 1 token at L=768, I=4096, KB=8
        if (ok) {
            const NcQuantType q8 = NcQuantType::TQ2_T;
            const size_t w1b = (size_t)I * (size_t)(L >> 7) * 34u;
            const size_t w2b = (size_t)L * (size_t)(I >> 7) * 34u;
            const size_t exp_b = w1b + w2b;
            std::vector<uint8_t> h_exps((size_t)MAX_GRPS * exp_b);
            for (int e = 0; e < MAX_GRPS; ++e) {
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b,       q8, I, L, rng);
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b + w1b, q8, L, I, rng);
            }
            chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d bench exps");
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            chk(cudaEventCreate(&ev0), "eventCreate ev0");
            chk(cudaEventCreate(&ev1), "eventCreate ev1");

            for (int ng : {10, 40}) {
                const int rows = ng / 10;
                std::vector<GpuExpertGroup> hgrps((size_t)ng);
                std::vector<int32_t> htok((size_t)ng);
                std::vector<float> hwt((size_t)ng, 0.1f);
                for (int g = 0; g < ng; ++g) {
                    const uint8_t* base = d_exps + (size_t)g * exp_b;
                    hgrps[(size_t)g] = GpuExpertGroup{base, nullptr, base + w1b, nullptr, g, 1};
                    htok[(size_t)g] = g % rows;
                }
                chk(cudaMemcpy(d_grps, hgrps.data(), (size_t)ng * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "h2d bench grps");
                chk(cudaMemcpy(d_tok, htok.data(), (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d bench tok");
                chk(cudaMemcpy(d_wt, hwt.data(), (size_t)ng * sizeof(float), cudaMemcpyHostToDevice), "h2d bench wt");

                const int iters = 30;
                float ms_ref = 0.0f, ms_new = 0.0f;
                nc_tq_experts_gpu_grouped_ref(d_lat, rows, d_grps, ng, ng, d_tok, d_wt,
                                              d_lat_q8, d_glat_q8, d_inter_q8, d_acc_ref,
                                              L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q8, q8);
                chk(cudaEventRecord(ev0), "rec ref0");
                for (int it = 0; it < iters; ++it) {
                    nc_tq_experts_gpu_grouped_ref(d_lat, rows, d_grps, ng, ng, d_tok, d_wt,
                                                  d_lat_q8, d_glat_q8, d_inter_q8, d_acc_ref,
                                                  L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q8, q8);
                }
                chk(cudaEventRecord(ev1), "rec ref1");
                chk(cudaEventSynchronize(ev1), "sync ref1");
                chk(cudaEventElapsedTime(&ms_ref, ev0, ev1), "elapsed ref");
                ms_ref /= (float)iters;

                nc_tq_experts_gpu_grouped(d_lat, rows, d_grps, ng, ng, d_tok, d_wt,
                                          d_lat_q8, d_glat_q8, d_inter_q8, d_acc_new,
                                          L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q8, q8);
                chk(cudaEventRecord(ev0), "rec new0");
                for (int it = 0; it < iters; ++it) {
                    nc_tq_experts_gpu_grouped(d_lat, rows, d_grps, ng, ng, d_tok, d_wt,
                                              d_lat_q8, d_glat_q8, d_inter_q8, d_acc_new,
                                              L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q8, q8);
                }
                chk(cudaEventRecord(ev1), "rec new1");
                chk(cudaEventSynchronize(ev1), "sync new1");
                chk(cudaEventElapsedTime(&ms_new, ev0, ev1), "elapsed new");
                ms_new /= (float)iters;

                const double gb = (double)(ng * exp_b) / 1e9;
                std::printf("[BENCH] TQ2_T %d groups x 1 tok (L=%d I=%d): ref=%.3f ms (%.1f GB/s) -> fast=%.3f ms (%.1f GB/s)\n",
                            ng, L, I, ms_ref, gb / (ms_ref * 1e-3), ms_new, gb / (ms_new * 1e-3));
            }
            if (ev0) chk(cudaEventDestroy(ev0), "destroy ev0");
            if (ev1) chk(cudaEventDestroy(ev1), "destroy ev1");
        }
    }

    if (expect_fast && fast_hits == 0) {
        std::fprintf(stderr, "[FAIL] tq_fast kernel never ran (fast_hits=0)\n");
        ok = false;
    }
    if (!expect_fast && fast_hits != 0) {
        std::fprintf(stderr, "[FAIL] STRATA_NC_TQ_FAST=0 still ran fast kernel (fast_hits=%llu)\n",
                     (unsigned long long)fast_hits);
        ok = false;
    }

    if (d_lat) chk(cudaFree(d_lat), "free d_lat");
    if (d_lat_q8) chk(cudaFree(d_lat_q8), "free d_lat_q8");
    if (d_glat_q8) chk(cudaFree(d_glat_q8), "free d_glat_q8");
    if (d_inter_q8) chk(cudaFree(d_inter_q8), "free d_inter_q8");
    if (d_acc_ref) chk(cudaFree(d_acc_ref), "free d_acc_ref");
    if (d_acc_new) chk(cudaFree(d_acc_new), "free d_acc_new");
    if (d_grps) chk(cudaFree(d_grps), "free d_grps");
    if (d_tok) chk(cudaFree(d_tok), "free d_tok");
    if (d_wt) chk(cudaFree(d_wt), "free d_wt");
    if (d_exps) chk(cudaFree(d_exps), "free d_exps");
    if (d_had_w1) chk(cudaFree(d_had_w1), "free d_had_w1");
    if (d_had_w2) chk(cudaFree(d_had_w2), "free d_had_w2");

    std::printf("[%s] TQ fast decode bit-exact parity (%d checks, fast_hits=%llu)\n",
                ok ? "PASS" : "FAIL", checks, (unsigned long long)fast_hits);
    return ok;
}

static bool test_tq_tex_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[SKIP] test_tq_tex_grouped_parity (HIP build)\n");
    return true;
#else
    bool ok = true;
    auto chk = [&](cudaError_t ce, const char* what) -> bool {
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] tq_tex CUDA error at %s: %s\n", what, cudaGetErrorString(ce));
            ok = false;
            return false;
        }
        return true;
    };

    const char* env_fast = std::getenv("STRATA_NC_TQ_FAST");
    const bool fast_enabled = !(env_fast && env_fast[0] == '0' && env_fast[1] == '\0');

    struct TexOverrideReset {
        ~TexOverrideReset() { strata::nemochonk::nc_tq_set_tex_override(-1); }
    } reset_guard;

    // Tolerance floor for multi-group W2 atomicAdd re-association when multiple reference runs
    // happen to schedule identically (measured jitter == 0): 16 * FLT_EPSILON * max(1, max|ref|)
    // (~1.9e-6 * scale), covering up to ~12 summed float32 expert contributions while staying
    // ~1000x below any wrong-LUT, wrong-token, or omitted-token error.
    auto w2_tol_from_jitter = [](float max_ref_jitter, float max_abs_val) -> float {
        const float floor_tol = 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, max_abs_val);
        return std::max(floor_tol, 4.0f * max_ref_jitter);
    };

    int checks = 0;
    uint64_t tex_hits = 0;
    float worst_w2_diff = 0.0f;

    // 1. Run two-thread first-setup race test FIRST (before any other test initializes device 0).
    //    Assert cache is not yet set up on device 0, then race two threads into first setup on dev 0.
    //    If 2+ devices exist, also run a second pass concurrently across devices {0, 1}.
    if (strata::nemochonk::nc_tq_tex_cache_ready(0)) {
        std::fprintf(stderr, "[FAIL] tq_tex cache on device 0 was already initialized before first-setup race test\n");
        ok = false;
    }

    auto run_two_thread_race = [&](int dev0, int dev1, const char* label) {
        strata::nemochonk::nc_tq_set_tex_override(1);
        const int devs[2] = {dev0, dev1};
        constexpr int REPS = 4;
        constexpr int REF_RUNS = 4;
        std::atomic<int> ready{0};
        std::atomic<bool> thr_ok{true};
        const uint64_t t0 = strata::nemochonk::nc_tq_tex_launches();

        auto worker = [&](int tid) {
            struct ReadyGuard {
                std::atomic<int>& r;
                bool signaled = false;
                void signal() { if (!signaled) { signaled = true; r.fetch_add(1, std::memory_order_acq_rel); } }
                ~ReadyGuard() { signal(); }
            } rguard{ready};
            const int dev = devs[tid];
            if (cudaSetDevice(dev) != cudaSuccess) { thr_ok.store(false); return; }
            cudaStream_t st = nullptr;
            if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) { thr_ok.store(false); return; }
            const int L = 256, I = 256, rows = 4;
            const size_t l_cs = nc_act_img_col_bytes(L), i_cs = nc_act_img_col_bytes(I);
            const size_t w1b = (size_t)I * (size_t)(L >> 7) * 34u;
            const size_t w2b = (size_t)L * (size_t)(I >> 7) * 34u;
            const size_t exp_b = w1b + w2b;
            const int sizes[4] = {1, 2, 3, 4};
            const int tot = 10;

            std::mt19937 trng(0x51A7A000u + (uint32_t)(tid * 17 + dev));
            std::vector<uint8_t> hexp((size_t)4 * exp_b);
            for (int e = 0; e < 4; ++e) {
                fill_valid_tq(hexp.data() + (size_t)e * exp_b,       NcQuantType::TQ2_T, I, L, trng);
                fill_valid_tq(hexp.data() + (size_t)e * exp_b + w1b, NcQuantType::TQ2_T, L, I, trng);
            }
            std::vector<__nv_bfloat16> hlat((size_t)rows * L);
            std::normal_distribution<float> dnd(0.0f, 0.5f);
            for (auto& v : hlat) v = __float2bfloat16(dnd(trng));

            uint8_t *t_exp = nullptr, *t_lq8 = nullptr, *t_glq8 = nullptr, *t_iref = nullptr, *t_inew = nullptr;
            __nv_bfloat16* t_lat = nullptr;
            float *t_aref = nullptr, *t_anew = nullptr, *t_wt = nullptr;
            GpuExpertGroup* t_grps = nullptr;
            int32_t* t_tok = nullptr;
            bool aok =
                cudaMalloc(&t_exp, hexp.size()) == cudaSuccess &&
                cudaMalloc(&t_lat, hlat.size() * sizeof(__nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&t_lq8, (size_t)rows * l_cs) == cudaSuccess &&
                cudaMalloc(&t_glq8, (size_t)tot * l_cs) == cudaSuccess &&
                cudaMalloc(&t_iref, (size_t)tot * i_cs) == cudaSuccess &&
                cudaMalloc(&t_inew, (size_t)tot * i_cs) == cudaSuccess &&
                cudaMalloc(&t_aref, (size_t)rows * L * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&t_anew, (size_t)rows * L * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&t_grps, 4u * sizeof(GpuExpertGroup)) == cudaSuccess &&
                cudaMalloc(&t_tok, (size_t)tot * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&t_wt, (size_t)tot * sizeof(float)) == cudaSuccess;

            if (aok) {
                std::vector<GpuExpertGroup> hg(4);
                std::vector<int32_t> ht;
                std::vector<float> hw;
                int off = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint8_t* b = t_exp + (size_t)g * exp_b;
                    hg[(size_t)g] = GpuExpertGroup{b, nullptr, b + w1b, nullptr, off, sizes[g]};
                    for (int j = 0; j < sizes[g]; ++j) {
                        ht.push_back((g + j) % rows);
                        hw.push_back(0.15f + 0.03f * (float)g);
                    }
                    off += sizes[g];
                }
                aok &= cudaMemcpyAsync(t_exp, hexp.data(), hexp.size(), cudaMemcpyHostToDevice, st) == cudaSuccess;
                aok &= cudaMemcpyAsync(t_lat, hlat.data(), hlat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st) == cudaSuccess;
                aok &= cudaMemcpyAsync(t_grps, hg.data(), hg.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, st) == cudaSuccess;
                aok &= cudaMemcpyAsync(t_tok, ht.data(), ht.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st) == cudaSuccess;
                aok &= cudaMemcpyAsync(t_wt, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess;

                // Measure reference output and atomicAdd jitter over REF_RUNS runs before racing.
                std::vector<uint8_t> hir((size_t)tot * i_cs), hin((size_t)tot * i_cs);
                std::vector<float> har_min((size_t)rows * L,  std::numeric_limits<float>::infinity());
                std::vector<float> har_max((size_t)rows * L, -std::numeric_limits<float>::infinity());
                std::vector<float> har0((size_t)rows * L), hart((size_t)rows * L), han((size_t)rows * L);
                for (int r = 0; r < REF_RUNS && aok; ++r) {
                    aok &= cudaMemsetAsync(t_aref, 0, (size_t)rows * L * sizeof(float), st) == cudaSuccess;
                    nc_tq_experts_gpu_grouped_ref(t_lat, rows, t_grps, 4, tot, t_tok, t_wt,
                                                  t_lq8, t_glq8, t_iref, t_aref, L, I, 16.0f,
                                                  false, nullptr, false, nullptr, st,
                                                  NcQuantType::TQ2_T, NcQuantType::TQ2_T);
                    aok &= cudaGetLastError() == cudaSuccess;
                    aok &= cudaStreamSynchronize(st) == cudaSuccess;
                    aok &= cudaMemcpy(hart.data(), t_aref, hart.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
                    if (r == 0) {
                        har0 = hart;
                        aok &= cudaMemcpy(hir.data(), t_iref, hir.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
                    }
                    for (size_t i = 0; i < hart.size(); ++i) {
                        if (!std::isfinite(hart[i])) aok = false;
                        har_min[i] = std::min(har_min[i], hart[i]);
                        har_max[i] = std::max(har_max[i], hart[i]);
                    }
                }
                float ref_jitter = 0.0f;
                float max_abs = 0.0f;
                for (size_t i = 0; i < har0.size(); ++i) {
                    ref_jitter = std::max(ref_jitter, har_max[i] - har_min[i]);
                    max_abs = std::max(max_abs, std::fabs(har0[i]));
                }
                const float tol = w2_tol_from_jitter(ref_jitter, max_abs);

                // Synchronize both threads so they race into TqLutTexCache::get on first setup.
                rguard.signal();
                while (ready.load(std::memory_order_acquire) < 2) {
                    std::this_thread::yield();
                }

                for (int rep = 0; rep < REPS && aok; ++rep) {
                    aok &= cudaMemsetAsync(t_inew, 0x5A, (size_t)tot * i_cs, st) == cudaSuccess;
                    aok &= cudaMemsetAsync(t_anew, 0, (size_t)rows * L * sizeof(float), st) == cudaSuccess;
                    nc_tq_experts_gpu_grouped(t_lat, rows, t_grps, 4, tot, t_tok, t_wt,
                                              t_lq8, t_glq8, t_inew, t_anew, L, I, 16.0f,
                                              false, nullptr, false, nullptr, st,
                                              NcQuantType::TQ2_T, NcQuantType::TQ2_T);
                    aok &= cudaGetLastError() == cudaSuccess;
                    aok &= cudaStreamSynchronize(st) == cudaSuccess;
                    aok &= cudaMemcpy(hin.data(), t_inew, hin.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
                    aok &= cudaMemcpy(han.data(), t_anew, han.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
                    if (std::memcmp(hir.data(), hin.data(), hir.size()) != 0) aok = false;
                    for (size_t i = 0; i < har0.size(); ++i) {
                        if (!std::isfinite(han[i]) || std::fabs(har0[i] - han[i]) > tol) aok = false;
                    }
                }
            }
            if (t_exp) (void)cudaFree(t_exp);
            if (t_lat) (void)cudaFree(t_lat);
            if (t_lq8) (void)cudaFree(t_lq8);
            if (t_glq8) (void)cudaFree(t_glq8);
            if (t_iref) (void)cudaFree(t_iref);
            if (t_inew) (void)cudaFree(t_inew);
            if (t_aref) (void)cudaFree(t_aref);
            if (t_anew) (void)cudaFree(t_anew);
            if (t_grps) (void)cudaFree(t_grps);
            if (t_tok) (void)cudaFree(t_tok);
            if (t_wt) (void)cudaFree(t_wt);
            (void)cudaStreamDestroy(st);
            if (!aok) thr_ok.store(false);
        };

        std::thread th0(worker, 0), th1(worker, 1);
        th0.join();
        th1.join();
        (void)cudaSetDevice(0);
        const uint64_t dt = strata::nemochonk::nc_tq_tex_launches() - t0;
        tex_hits += dt;
        if (!thr_ok.load()) {
            std::fprintf(stderr, "[FAIL] tq_tex two-thread race test failed (%s, devs=%d,%d)\n", label, dev0, dev1);
            ok = false;
        }
        if (fast_enabled && dt < (uint64_t)(2 * REPS)) {
            std::fprintf(stderr, "[FAIL] tq_tex two-thread race test (%s) expected >=%d TEX launches, got %llu\n",
                         label, 2 * REPS, (unsigned long long)dt);
            ok = false;
        }
        checks++;
    };

    {
        int ndev = 1;
        (void)cudaGetDeviceCount(&ndev);
        run_two_thread_race(0, 0, "same_dev_first_setup");
        if (fast_enabled && !strata::nemochonk::nc_tq_tex_cache_ready(0)) {
            std::fprintf(stderr, "[FAIL] tq_tex cache on device 0 not ready after first-setup race test\n");
            ok = false;
        }
        if (ndev >= 2) {
            run_two_thread_race(0, 1, "two_dev_concurrent");
        }
    }

    const int dims[][2] = {
        {768, 768},    // nblk=6 (rem=2 on both L and I)
        {640, 640},    // nblk=5 (rem=1 on both L and I)
        {384, 384},    // nblk=3 (rem=3 on both L and I)
        {256, 256},    // nblk=2 (rem=2 only, nblk_full=0)
        {1024, 640},   // L=1024 forces gathered latents (group_tok_ids==nullptr), I=640 has rem=1
    };
    const std::pair<NcQuantType, NcQuantType> qpairs[] = {
        {NcQuantType::TQ2_T, NcQuantType::TQ2_T},
        {NcQuantType::TQK6,  NcQuantType::TQK6},
        {NcQuantType::TQK7,  NcQuantType::TQK7},
        {NcQuantType::TQK6,  NcQuantType::TQ2_T},
    };

    constexpr int MAX_L = 1024;
    constexpr int MAX_I = 768;
    constexpr int MAX_TOK = 8;
    constexpr int MAX_GRPS = 12;
    constexpr int MAX_TASKS = 32;
    const size_t max_l_cs = nc_act_img_col_bytes(MAX_L);
    const size_t max_i_cs = nc_act_img_col_bytes(MAX_I);
    const size_t max_blk  = 2u + 4u * 8u;
    const size_t max_w1b  = (size_t)MAX_I * (size_t)(MAX_L >> 7) * max_blk;
    const size_t max_w2b  = (size_t)MAX_L * (size_t)(MAX_I >> 7) * max_blk;
    const size_t max_exp_b = max_w1b + max_w2b;

    __nv_bfloat16* d_lat = nullptr;
    uint8_t* d_lat_q8 = nullptr;
    uint8_t* d_glat_q8 = nullptr;
    uint8_t* d_inter_ref = nullptr;
    uint8_t* d_inter_new = nullptr;
    float* d_acc_ref = nullptr;
    float* d_acc_new = nullptr;
    GpuExpertGroup* d_grps = nullptr;
    int32_t* d_tok = nullptr;
    float* d_wt = nullptr;
    uint8_t* d_exps = nullptr;
    float* d_had_w1 = nullptr;
    float* d_had_w2 = nullptr;

    bool alloc_ok =
        chk(cudaMalloc(&d_lat, (size_t)MAX_TOK * MAX_L * sizeof(__nv_bfloat16)), "malloc d_lat") &&
        chk(cudaMalloc(&d_lat_q8, (size_t)MAX_TOK * max_l_cs), "malloc d_lat_q8") &&
        chk(cudaMalloc(&d_glat_q8, (size_t)MAX_TASKS * max_l_cs), "malloc d_glat_q8") &&
        chk(cudaMalloc(&d_inter_ref, (size_t)MAX_TASKS * max_i_cs), "malloc d_inter_ref") &&
        chk(cudaMalloc(&d_inter_new, (size_t)MAX_TASKS * max_i_cs), "malloc d_inter_new") &&
        chk(cudaMalloc(&d_acc_ref, (size_t)MAX_TOK * MAX_L * sizeof(float)), "malloc d_acc_ref") &&
        chk(cudaMalloc(&d_acc_new, (size_t)MAX_TOK * MAX_L * sizeof(float)), "malloc d_acc_new") &&
        chk(cudaMalloc(&d_grps, (size_t)MAX_GRPS * sizeof(GpuExpertGroup)), "malloc d_grps") &&
        chk(cudaMalloc(&d_tok, (size_t)MAX_TASKS * sizeof(int32_t)), "malloc d_tok") &&
        chk(cudaMalloc(&d_wt, (size_t)MAX_TASKS * sizeof(float)), "malloc d_wt") &&
        chk(cudaMalloc(&d_exps, (size_t)MAX_GRPS * max_exp_b), "malloc d_exps") &&
        chk(cudaMalloc(&d_had_w1, (size_t)MAX_L * sizeof(float)), "malloc d_had_w1") &&
        chk(cudaMalloc(&d_had_w2, (size_t)MAX_I * sizeof(float)), "malloc d_had_w2");

    std::mt19937 rng(0x7E57C0DEu);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);

    if (alloc_ok) {
        std::vector<__nv_bfloat16> h_lat((size_t)MAX_TOK * MAX_L);
        for (auto& v : h_lat) v = __float2bfloat16(ndist(rng));
        chk(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d lat");

        std::vector<float> h_s1(MAX_L), h_s2(MAX_I);
        for (auto& s : h_s1) s = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& s : h_s2) s = (rng() & 1u) ? 1.0f : -1.0f;
        chk(cudaMemcpy(d_had_w1, h_s1.data(), h_s1.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d had_w1");
        chk(cudaMemcpy(d_had_w2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d had_w2");

        auto upload_experts = [&](int L, int I, NcQuantType q1, NcQuantType q2, int n_exp,
                                  size_t& out_w1b, size_t& out_exp_b) -> bool {
            const int kb1 = nc_qtype_tq_kbits(q1), kb2 = nc_qtype_tq_kbits(q2);
            out_w1b = (size_t)I * (size_t)(L >> 7) * (2u + 4u * (size_t)kb1);
            const size_t w2b = (size_t)L * (size_t)(I >> 7) * (2u + 4u * (size_t)kb2);
            out_exp_b = out_w1b + w2b;
            std::vector<uint8_t> h_exps((size_t)n_exp * out_exp_b);
            for (int e = 0; e < n_exp; ++e) {
                fill_valid_tq(h_exps.data() + (size_t)e * out_exp_b,           q1, I, L, rng);
                fill_valid_tq(h_exps.data() + (size_t)e * out_exp_b + out_w1b, q2, L, I, rng);
            }
            return chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d exps");
        };

        auto run_case = [&](int L, int I, NcQuantType q1, NcQuantType q2, int rows,
                            const std::vector<GpuExpertGroup>& hgrps,
                            const std::vector<int32_t>& htok,
                            const std::vector<float>& hwt,
                            int had_cfg, bool expect_tex_hit, bool require_exact_w2,
                            const char* tag) {
            const int n_grps = (int)hgrps.size();
            const int tot    = (int)htok.size();
            const size_t i_cs = nc_act_img_col_bytes(I);
            const bool had_w1 = (had_cfg != 0);
            const bool had_w2 = (had_cfg != 0);
            const float* s1 = (had_cfg == 2) ? d_had_w1 : nullptr;
            const float* s2 = (had_cfg == 2) ? d_had_w2 : nullptr;
            const int ref_runs = require_exact_w2 ? 1 : 4;

            if (!chk(cudaMemcpy(d_grps, hgrps.data(), (size_t)n_grps * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "h2d grps")) return;
            if (!chk(cudaMemcpy(d_tok, htok.data(), (size_t)tot * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok")) return;
            if (!chk(cudaMemcpy(d_wt, hwt.data(), (size_t)tot * sizeof(float), cudaMemcpyHostToDevice), "h2d wt")) return;

            std::vector<uint8_t> hi_ref((size_t)tot * i_cs), hi_new((size_t)tot * i_cs);
            std::vector<float> ha_ref0((size_t)rows * L), ha_reft((size_t)rows * L), ha_new((size_t)rows * L);
            std::vector<float> ha_min((size_t)rows * L,  std::numeric_limits<float>::infinity());
            std::vector<float> ha_max((size_t)rows * L, -std::numeric_limits<float>::infinity());
            size_t ref_nonfinite = 0;

            for (int r = 0; r < ref_runs; ++r) {
                if (!chk(cudaMemset(d_inter_ref, 0xA5, (size_t)tot * i_cs), "poison inter_ref")) return;
                if (!chk(cudaMemset(d_acc_ref, 0, (size_t)rows * L * sizeof(float)), "zero ref")) return;
                nc_tq_experts_gpu_grouped_ref(d_lat, rows, d_grps, n_grps, tot, d_tok, d_wt,
                                              d_lat_q8, d_glat_q8, d_inter_ref, d_acc_ref,
                                              L, I, 16.0f, had_w1, s1, had_w2, s2, nullptr, q1, q2);
                if (!chk(cudaGetLastError(), "ref launch")) return;
                if (!chk(cudaDeviceSynchronize(), "ref sync")) return;
                if (!chk(cudaMemcpy(ha_reft.data(), d_acc_ref, ha_reft.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref")) return;
                if (r == 0) {
                    ha_ref0 = ha_reft;
                    if (!chk(cudaMemcpy(hi_ref.data(), d_inter_ref, hi_ref.size(), cudaMemcpyDeviceToHost), "d2h inter_ref")) return;
                }
                for (size_t i = 0; i < ha_reft.size(); ++i) {
                    if (!std::isfinite(ha_reft[i])) {
                        ref_nonfinite++;
                    } else {
                        ha_min[i] = std::min(ha_min[i], ha_reft[i]);
                        ha_max[i] = std::max(ha_max[i], ha_reft[i]);
                    }
                }
            }

            if (!chk(cudaMemset(d_inter_new, 0x5A, (size_t)tot * i_cs), "poison inter_new")) return;
            if (!chk(cudaMemset(d_acc_new, 0, (size_t)rows * L * sizeof(float)), "zero new")) return;
            const uint64_t t0 = strata::nemochonk::nc_tq_tex_launches();
            nc_tq_experts_gpu_grouped(d_lat, rows, d_grps, n_grps, tot, d_tok, d_wt,
                                      d_lat_q8, d_glat_q8, d_inter_new, d_acc_new,
                                      L, I, 16.0f, had_w1, s1, had_w2, s2, nullptr, q1, q2);
            if (!chk(cudaGetLastError(), "tex launch")) return;
            const uint64_t dt = strata::nemochonk::nc_tq_tex_launches() - t0;
            tex_hits += dt;

            if (fast_enabled && expect_tex_hit && dt == 0) {
                std::fprintf(stderr, "[FAIL] tq_tex expected TEX kernel launch on %s (L=%d I=%d)\n", tag, L, I);
                ok = false;
            }
            if ((!fast_enabled || !expect_tex_hit) && dt != 0) {
                std::fprintf(stderr, "[FAIL] tq_tex unexpected TEX kernel launch on %s (L=%d I=%d)\n", tag, L, I);
                ok = false;
            }

            if (!chk(cudaDeviceSynchronize(), "new sync")) return;
            if (!chk(cudaMemcpy(hi_new.data(), d_inter_new, hi_new.size(), cudaMemcpyDeviceToHost), "d2h inter_new")) return;
            if (!chk(cudaMemcpy(ha_new.data(), d_acc_new, ha_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h new")) return;

            if (std::memcmp(hi_ref.data(), hi_new.data(), hi_ref.size()) != 0) {
                std::fprintf(stderr, "[FAIL] tq_tex W1 not bit-exact (%s,%s) L=%d I=%d %s had=%d\n",
                             nc_qtype_name(q1), nc_qtype_name(q2), L, I, tag, had_cfg);
                ok = false;
            }

            size_t new_nonfinite = 0;
            float max_ref_jitter = 0.0f;
            float max_abs_val = 0.0f;
            float max_diff = 0.0f;
            for (size_t i = 0; i < ha_ref0.size(); ++i) {
                if (!std::isfinite(ha_new[i])) {
                    new_nonfinite++;
                    continue;
                }
                if (std::isfinite(ha_ref0[i])) {
                    max_abs_val = std::max(max_abs_val, std::fabs(ha_ref0[i]));
                    if (ref_runs > 1) {
                        max_ref_jitter = std::max(max_ref_jitter, ha_max[i] - ha_min[i]);
                    }
                    max_diff = std::max(max_diff, std::fabs(ha_ref0[i] - ha_new[i]));
                }
            }
            if (ref_nonfinite > 0 || new_nonfinite > 0) {
                std::fprintf(stderr, "[FAIL] tq_tex non-finite W2 values (%s,%s) L=%d I=%d %s had=%d ref_bad=%zu new_bad=%zu\n",
                             nc_qtype_name(q1), nc_qtype_name(q2), L, I, tag, had_cfg, ref_nonfinite, new_nonfinite);
                ok = false;
                checks++;
                return;
            }
            worst_w2_diff = std::max(worst_w2_diff, max_diff);
            const float tol = w2_tol_from_jitter(max_ref_jitter, max_abs_val);
            if (require_exact_w2 ? (std::memcmp(ha_ref0.data(), ha_new.data(), ha_ref0.size() * sizeof(float)) != 0)
                                 : (max_diff > tol)) {
                std::fprintf(stderr, "[FAIL] tq_tex W2 mismatch (%s,%s) L=%d I=%d %s had=%d diff=%.6g jitter=%.6g tol=%.6g exact=%d\n",
                             nc_qtype_name(q1), nc_qtype_name(q2), L, I, tag, had_cfg, max_diff, max_ref_jitter, tol, (int)require_exact_w2);
                ok = false;
            }
            checks++;
        };

        // 2. Verify default switch position (override=-1): ON for sm_75..sm_79, OFF elsewhere
        //    (respecting STRATA_NC_TQ_TEX if explicitly set in the environment).
        if (ok) {
            size_t w1b = 0, exp_b = 0;
            if (upload_experts(256, 256, NcQuantType::TQ2_T, NcQuantType::TQ2_T, 1, w1b, exp_b)) {
                int maj = 0, min = 0;
                (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
                (void)cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0);
                const int sm = maj * 10 + min;
                const char* env_tex = std::getenv("STRATA_NC_TQ_TEX");
                bool expect_default_on = (sm >= 75 && sm <= 79);
                if (env_tex && env_tex[0] == '0' && env_tex[1] == '\0') expect_default_on = false;
                if (env_tex && env_tex[0] == '1' && env_tex[1] == '\0') expect_default_on = true;

                strata::nemochonk::nc_tq_set_tex_override(-1);
                std::vector<GpuExpertGroup> hg = { GpuExpertGroup{d_exps, nullptr, d_exps + w1b, nullptr, 0, 1} };
                std::vector<int32_t> ht = {1};
                std::vector<float> hw = {0.2f};
                run_case(256, 256, NcQuantType::TQ2_T, NcQuantType::TQ2_T, 2, hg, ht, hw, 0,
                         expect_default_on, true, "default_arch_switch");
            }
        }

        // 3. Force TEX path on even on sm_89+ GPUs (still bypassed if STRATA_NC_TQ_FAST=0).
        strata::nemochonk::nc_tq_set_tex_override(1);

        for (const auto& dm : dims) {
            const int L = dm[0], I = dm[1];
            for (const auto& qp : qpairs) {
                if (!ok) break;
                const NcQuantType q1 = qp.first, q2 = qp.second;
                const int n_exp = 6;
                size_t w1b = 0, exp_b = 0;
                if (!upload_experts(L, I, q1, q2, n_exp, w1b, exp_b)) break;

                // Group sizes 1, 2, 3, 4 individually (single group -> bit-exact W1 and W2).
                // had_cfg=0 hits FastCommon=true (when L<=768); had_cfg=1,2 hit FastCommon=false.
                // Use non-identity token IDs (gs=1 uses tok=1 of 2 rows; gs=2..4 reversed) to catch wrong-token bugs.
                for (int gs = 1; gs <= 4 && ok; ++gs) {
                    const int rows = (gs == 1) ? 2 : gs;
                    std::vector<GpuExpertGroup> hg = { GpuExpertGroup{d_exps, nullptr, d_exps + w1b, nullptr, 0, gs} };
                    std::vector<int32_t> ht(gs);
                    std::vector<float> hw(gs);
                    for (int t = 0; t < gs; ++t) {
                        ht[(size_t)t] = (gs == 1) ? 1 : (gs - 1 - t);
                        hw[(size_t)t] = wdist(rng);
                    }
                    char tag[24];
                    std::snprintf(tag, sizeof(tag), "grp_%d", gs);
                    for (int had_cfg = 0; had_cfg < 3 && ok; ++had_cfg) {
                        run_case(L, I, q1, q2, rows, hg, ht, hw, had_cfg, true, true, tag);
                    }
                }

                // Mixed group sizes 1, 2, 3, 4 in one call (rows=4 -> TEX mt path; at L=1024 also tests group_tok_ids==nullptr).
                if (ok) {
                    const int sizes[] = {1, 2, 3, 4, 1, 2};
                    std::vector<GpuExpertGroup> hg;
                    std::vector<int32_t> ht;
                    std::vector<float> hw;
                    int off = 0;
                    for (int g = 0; g < 6; ++g) {
                        const uint8_t* b = d_exps + (size_t)(g % n_exp) * exp_b;
                        hg.push_back(GpuExpertGroup{b, nullptr, b + w1b, nullptr, off, sizes[g]});
                        for (int j = 0; j < sizes[g]; ++j) {
                            ht.push_back((g + j) % 4);
                            hw.push_back(wdist(rng));
                        }
                        off += sizes[g];
                    }
                    run_case(L, I, q1, q2, 4, hg, ht, hw, 0, true, false, "mixed_1234_fast");
                    run_case(L, I, q1, q2, 4, hg, ht, hw, 2, true, false, "mixed_1234_had");
                }

                // 1-tok groups with deranged token IDs (ht[g] != g for all g; 1 group per token -> bit-exact W1 and W2).
                // At L<=768 exercises direct gather with permuted group_tok_ids; at L=1024 exercises group_tok_ids==nullptr.
                if (ok) {
                    const int perm6[6] = {4, 3, 5, 0, 2, 1};
                    std::vector<GpuExpertGroup> hg;
                    std::vector<int32_t> ht(6);
                    std::vector<float> hw(6);
                    for (int g = 0; g < 6; ++g) {
                        const uint8_t* b = d_exps + (size_t)(g % n_exp) * exp_b;
                        hg.push_back(GpuExpertGroup{b, nullptr, b + w1b, nullptr, g, 1});
                        ht[(size_t)g] = perm6[g];
                        hw[(size_t)g] = wdist(rng);
                    }
                    run_case(L, I, q1, q2, 6, hg, ht, hw, 0, true, true, "1tok_perm_6_fast");
                    run_case(L, I, q1, q2, 6, hg, ht, hw, 2, true, true, "1tok_perm_6_had");
                }

                // Mixed small + large groups (5+ tokens, rows=6 -> stays on present kernels, no TEX launch).
                // Multiple groups add into each token via atomicAdd, so W2 uses jitter-derived tolerance.
                if (ok) {
                    const int sizes[] = {1, 3, 5, 6};
                    std::vector<GpuExpertGroup> hg;
                    std::vector<int32_t> ht;
                    std::vector<float> hw;
                    int off = 0;
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t* b = d_exps + (size_t)(g % n_exp) * exp_b;
                        hg.push_back(GpuExpertGroup{b, nullptr, b + w1b, nullptr, off, sizes[g]});
                        for (int j = 0; j < sizes[g]; ++j) {
                            ht.push_back(j % 6);
                            hw.push_back(wdist(rng));
                        }
                        off += sizes[g];
                    }
                    run_case(L, I, q1, q2, 6, hg, ht, hw, 1, false, false, "mixed_5plus");
                }
            }
        }

        // 4. Verify override=0 disables TEX launches cleanly (upload fresh TQ2_T/TQ2_T experts of size 256x256).
        if (ok) {
            size_t w1b = 0, exp_b = 0;
            if (upload_experts(256, 256, NcQuantType::TQ2_T, NcQuantType::TQ2_T, 1, w1b, exp_b)) {
                strata::nemochonk::nc_tq_set_tex_override(0);
                std::vector<GpuExpertGroup> hg = { GpuExpertGroup{d_exps, nullptr, d_exps + w1b, nullptr, 0, 1} };
                std::vector<int32_t> ht = {1};
                std::vector<float> hw = {0.2f};
                run_case(256, 256, NcQuantType::TQ2_T, NcQuantType::TQ2_T, 2, hg, ht, hw, 0, false, true, "tex_off");
                strata::nemochonk::nc_tq_set_tex_override(1);
            }
        }
    }

    if (fast_enabled && tex_hits == 0) {
        std::fprintf(stderr, "[FAIL] tq_tex kernel never ran (tex_hits=0)\n");
        ok = false;
    }

    if (d_lat) chk(cudaFree(d_lat), "free d_lat");
    if (d_lat_q8) chk(cudaFree(d_lat_q8), "free d_lat_q8");
    if (d_glat_q8) chk(cudaFree(d_glat_q8), "free d_glat_q8");
    if (d_inter_ref) chk(cudaFree(d_inter_ref), "free d_inter_ref");
    if (d_inter_new) chk(cudaFree(d_inter_new), "free d_inter_new");
    if (d_acc_ref) chk(cudaFree(d_acc_ref), "free d_acc_ref");
    if (d_acc_new) chk(cudaFree(d_acc_new), "free d_acc_new");
    if (d_grps) chk(cudaFree(d_grps), "free d_grps");
    if (d_tok) chk(cudaFree(d_tok), "free d_tok");
    if (d_wt) chk(cudaFree(d_wt), "free d_wt");
    if (d_exps) chk(cudaFree(d_exps), "free d_exps");
    if (d_had_w1) chk(cudaFree(d_had_w1), "free d_had_w1");
    if (d_had_w2) chk(cudaFree(d_had_w2), "free d_had_w2");

    std::printf("[%s] test_tq_tex_grouped_parity (checks=%d, tex_hits=%llu, max_w2_diff=%.2e)\n",
                ok ? "PASS" : "FAIL", checks, (unsigned long long)tex_hits, worst_w2_diff);
    return ok;
#endif
}

static bool test_gpu_filter_cpu_sample_parity() {
    bool ok = true;
    auto chk = [&](cudaError_t ce, const char* what) -> bool {
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] gpu_filter parity CUDA error at %s: %s\n", what, cudaGetErrorString(ce));
            ok = false;
            return false;
        }
        return true;
    };

    const int V = 16384;
    constexpr int MAX_CAND = 1024;
    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    bool alloc_ok =
        chk(cudaMalloc(&d_logits, (size_t)V * sizeof(float)), "malloc d_logits") &&
        chk(cudaMalloc(&d_max_val, 64 * sizeof(float)), "malloc d_max_val") &&
        chk(cudaMalloc(&d_cand_cnt, sizeof(int32_t)), "malloc d_cand_cnt") &&
        chk(cudaMalloc(&d_cand_val, MAX_CAND * sizeof(float)), "malloc d_cand_val") &&
        chk(cudaMalloc(&d_cand_id, (MAX_CAND + 64) * sizeof(int32_t)), "malloc d_cand_id");

    const NcSamplingParams param_sets[] = {
        {1.0f,  0.95f, 0.05f, 0},
        {0.85f, 0.90f, 0.02f, 40},
        {1.30f, 1.00f, 0.01f, 0},
        {0.60f, 0.80f, 0.10f, 16},
        {1.0f,  0.95f, 0.0f,  50},   // min_p == 0 -> full fallback
    };

    std::mt19937 gen(0xF117E201u);
    std::normal_distribution<float> ndist(0.0f, 2.5f);
    std::vector<float> h_logits((size_t)V);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    int overflow_hits = 0;
    int filter_hits = 0;
    int special_fb_hits = 0;

    for (int row = 0; row < 25 && alloc_ok && ok; ++row) {
        if (row == 18) {
            // Force overflow: > MAX_CAND logits near max
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = (v < 1500) ? 5.0f : -10.0f;
        } else if (row == 19) {
            // Exact logit ties to verify deterministic tie-break ordering
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = -12.0f;
            for (int k = 0; k < 12; ++k) h_logits[(size_t)(100 + k * 73)] = 6.0f;
            for (int k = 0; k < 20; ++k) h_logits[(size_t)(50 + k * 91)] = 5.2f;
        } else if (row == 20) {
            // NaN at index 0 -> CPU returns token 0 greedily without RNG draw; GPU must force fallback
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ndist(gen);
            h_logits[0] = qnan;
        } else if (row == 21) {
            // NaN elsewhere -> GPU must force fallback
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ndist(gen);
            h_logits[5123] = qnan;
        } else if (row == 22) {
            // +inf max -> GPU must force fallback
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ndist(gen);
            h_logits[1234] = pinf;
        } else if (row == 23) {
            // All -inf -> cnt == 0 -> GPU forces fallback
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ninf;
        } else if (row == 24) {
            // Mostly -inf with finite logits right on/around the min_p cutoff boundary
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ninf;
            h_logits[77] = 4.0f;
            const float c_ref = 4.0f + 1.0f * std::log(0.05f);
            for (int k = -4; k <= 4; ++k) h_logits[(size_t)(200 + (k + 4) * 17)] = c_ref + (float)k * 1e-6f;
        } else {
            for (int v = 0; v < V; ++v) h_logits[(size_t)v] = ndist(gen);
            for (int k = 0; k < 8; ++k) h_logits[(size_t)(gen() % (unsigned)V)] += 8.0f;
        }
        if (!chk(cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice), "h2d logits")) break;

        for (const auto& sp : param_sets) {
            int tok_new = -1;
            const uint64_t seed = 0xCAFEBABE0000ULL + (uint64_t)row * 131ULL + (uint64_t)(sp.temp * 100.0f);
            std::mt19937_64 rng_old(seed), rng_new(seed);
            const int tok_old = nc_sample_logits(h_logits.data(), V, sp, rng_old);

            if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
                nc_filter_logits_f32(d_logits, V, sp.temp, sp.min_p, d_max_val,
                                     d_cand_cnt, d_cand_val, d_cand_id, MAX_CAND, nullptr);
                if (!chk(cudaGetLastError(), "nc_filter_logits_f32")) break;
                int32_t cnt = 0;
                if (!chk(cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h cnt")) break;
                const bool is_special_fb = (row >= 20 && row <= 23);
                if (is_special_fb && cnt > 0 && cnt <= MAX_CAND) {
                    std::fprintf(stderr, "[FAIL] gpu_filter did not force fallback on special row=%d (cnt=%d)\n", row, cnt);
                    ok = false;
                }
                if (cnt > 0 && cnt <= MAX_CAND) {
                    filter_hits++;
                    std::vector<float> vals((size_t)cnt);
                    std::vector<int32_t> ids((size_t)cnt);
                    if (!chk(cudaMemcpy(vals.data(), d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost), "d2h val")) break;
                    if (!chk(cudaMemcpy(ids.data(), d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h id")) break;
                    std::vector<std::pair<float, int>> cands((size_t)cnt);
                    for (int k = 0; k < cnt; ++k) cands[(size_t)k] = {vals[(size_t)k], (int)ids[(size_t)k]};
                    tok_new = nc_sample_filtered_cands(cands, sp, rng_new);
                } else {
                    if (is_special_fb) special_fb_hits++;
                    else overflow_hits++;
                    tok_new = nc_sample_logits(h_logits.data(), V, sp, rng_new);
                }
            } else {
                tok_new = nc_sample_logits(h_logits.data(), V, sp, rng_new);
            }

            if (tok_old != tok_new || rng_old() != rng_new()) {
                std::fprintf(stderr, "[FAIL] gpu_filter parity row=%d temp=%.2f min_p=%.2f top_p=%.2f top_k=%d: old=%d new=%d\n",
                             row, sp.temp, sp.min_p, sp.top_p, sp.top_k, tok_old, tok_new);
                ok = false;
            }
        }
    }

    if (d_logits)   chk(cudaFree(d_logits), "free d_logits");
    if (d_max_val)  chk(cudaFree(d_max_val), "free d_max_val");
    if (d_cand_cnt) chk(cudaFree(d_cand_cnt), "free d_cand_cnt");
    if (d_cand_val) chk(cudaFree(d_cand_val), "free d_cand_val");
    if (d_cand_id)  chk(cudaFree(d_cand_id), "free d_cand_id");
    if (filter_hits == 0 || overflow_hits == 0 || special_fb_hits == 0) {
        std::fprintf(stderr, "[FAIL] gpu_filter parity missing coverage (filter=%d overflow=%d special_fb=%d)\n",
                     filter_hits, overflow_hits, special_fb_hits);
        ok = false;
    }
    std::printf("[%s] GPU-filter + CPU-draw exact seed parity (filter_hits=%d overflow=%d special_fb=%d)\n",
                ok ? "PASS/CHECK" : "FAIL", filter_hits, overflow_hits, special_fb_hits);
    return ok;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    const int dim = enc.config().projection_dim;
    std::vector<uint8_t> rgb(56 * 56 * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)((i * 37u + 13u) & 255u);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    if (toks != 5 || (int)out.size() != toks * dim) {
        std::printf("[FAIL] mmproj 56x56 shape mismatch: toks=%d, elems=%zu, dim=%d\n",
                    toks, out.size(), dim);
        return false;
    }

    // Second encode of the exact same picture must produce identical bytes.
    std::vector<uint16_t> out2;
    int toks2 = 0;
    if (!enc.encode_rgb(rgb.data(), 56, 56, out2, toks2, err)) {
        std::printf("[FAIL] mmproj second encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    if (toks2 != toks || out2 != out) {
        std::printf("[FAIL] mmproj second encode_rgb(56x56) differed from first\n");
        return false;
    }

    // Non-square picture (56x84 -> 4x6 patches -> 2x3 merged + 2 img_break = 8 rows).
    std::vector<uint8_t> rgb_ns(56 * 84 * 3);
    for (size_t i = 0; i < rgb_ns.size(); ++i) rgb_ns[i] = (uint8_t)((i * 53u + 7u) & 255u);
    std::vector<uint16_t> out_ns;
    int toks_ns = 0;
    if (!enc.encode_rgb(rgb_ns.data(), 56, 84, out_ns, toks_ns, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x84) failed: %s\n", err.c_str());
        return false;
    }
    const NcVisionGridSpec g_ns = nc_vision_grid_for_size(
        56, 84, enc.config().image_size, enc.config().patch_size, enc.config().spatial_merge_size, true);
    const bool pass = (toks_ns == g_ns.n_tokens && (int)out_ns.size() == toks_ns * dim);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d tokens repeatable; 56x84 -> %d/%d tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, toks_ns, g_ns.n_tokens, dim);
    return pass;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

// Independent double-precision CPU helpers for KVarN-5 indexer unit tests.
static double idx_kvarn5_f16_bits_to_f64(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t frac = (uint32_t)h & 0x3FFu;
    double val = 0.0;
    if (exp == 0u) {
        val = std::ldexp((double)frac, -24);
    } else if (exp == 31u) {
        val = (frac == 0u) ? INFINITY : NAN;
    } else {
        val = std::ldexp(1.0 + (double)frac / 1024.0, (int)exp - 15);
    }
    return sign ? -val : val;
}

static void idx_kvarn5_cpu_fwht128_f64(double x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

static void idx_kvarn5_cpu_ref_scores(const uint16_t* q_bf16, const uint16_t* w_bf16,
                                      const uint8_t* h_groups, const uint16_t* h_stage,
                                      const int32_t h_meta[4],
                                      int pos_start, int T, int H,
                                      std::vector<double>& out_scores) {
    const int max_kv = pos_start + T;
    const int num_sealed = h_meta[0];
    const double w_scale = 1.0 / std::sqrt((double)(128 * H));
    out_scores.assign((size_t)T * (size_t)max_kv, 0.0);

    for (int t = 0; t < T; ++t) {
        const int q_pos = pos_start + t;
        double q_rot[8][128];
        double w_val[8];
        for (int h = 0; h < H; ++h) {
            w_val[h] = (double)bf16_to_f32(w_bf16[(size_t)t * H + h]) * w_scale;
            for (int d = 0; d < 128; ++d) {
                q_rot[h][d] = (double)bf16_to_f32(q_bf16[((size_t)t * H + h) * 128 + d]);
            }
            idx_kvarn5_cpu_fwht128_f64(q_rot[h]);
        }

        for (int j = 0; j <= q_pos; ++j) {
            const int g = j >> 7;
            const int c = j & 127;
            double k_dec[128];
            if (g < num_sealed) {
                const uint8_t* gp = h_groups + (size_t)g * NC_IDX_KVARN5_GROUP_BYTES;
                const uint4* lo4 = reinterpret_cast<const uint4*>(gp);
                const uint4* hi1 = reinterpret_cast<const uint4*>(gp + 8192);
                const uint16_t* col = reinterpret_cast<const uint16_t*>(gp + 10240);
                const uint16_t* sc  = reinterpret_cast<const uint16_t*>(gp + 10496);
                const uint16_t* zp  = reinterpret_cast<const uint16_t*>(gp + 10752);
                const double col_c = idx_kvarn5_f16_bits_to_f64(col[c]);
                const uint32_t* hi_p = reinterpret_cast<const uint32_t*>(&hi1[c]);
                for (int b = 0; b < 4; ++b) {
                    const uint32_t* lo_p = reinterpret_cast<const uint32_t*>(&lo4[b * 128 + c]);
                    for (int i = 0; i < 32; ++i) {
                        const int d = b * 32 + i;
                        const uint32_t lo_nib = (lo_p[i >> 3] >> ((i & 7) * 4)) & 0xFu;
                        const uint32_t hi_bit = (hi_p[b] >> i) & 1u;
                        const double q = (double)(lo_nib | (hi_bit << 4));
                        k_dec[d] = col_c * (idx_kvarn5_f16_bits_to_f64(sc[d]) * q + idx_kvarn5_f16_bits_to_f64(zp[d]));
                    }
                }
            } else {
                const int slot = g % NC_IDX_KVARN5_STAGE_GROUPS;
                const uint16_t* row = h_stage + ((size_t)slot * 128u + (size_t)c) * 128u;
                for (int d = 0; d < 128; ++d) k_dec[d] = idx_kvarn5_f16_bits_to_f64(row[d]);
            }

            double tot = 0.0;
            for (int h = 0; h < H; ++h) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += q_rot[h][d] * k_dec[d];
                if (dot > 0.0) tot += w_val[h] * dot;
            }
            out_scores[(size_t)t * max_kv + j] = tot;
        }
    }
}

static bool test_dsa_idx_kvarn5() {
    const int D = 128;
    const size_t stage_el = (size_t)NC_IDX_KVARN5_STAGE_GROUPS * 128u * 128u;
    const size_t stage_b = stage_el * sizeof(uint16_t);
    auto alloc_state = [&](int max_ctx, NcIdxKvarn5State& st) {
        st.max_ctx = max_ctx;
        const size_t grp_b = nc_idx_kv_buffer_bytes(max_ctx, D, NcIdxKvType::KVARN5);
        cudaMalloc(&st.groups, grp_b);
        cudaMalloc(&st.stage, stage_b);
        cudaMalloc(&st.meta, NC_IDX_KVARN5_META_INTS * sizeof(int32_t));
        cudaMemset(st.groups, 0, grp_b);
        cudaMemset(st.stage, 0, stage_b);
        nc_idx_kvarn5_init_state(st, nullptr);
    };
    auto free_state = [&](NcIdxKvarn5State& st) {
        if (st.groups) cudaFree(st.groups);
        if (st.stage)  cudaFree(st.stage);
        if (st.meta)   cudaFree(st.meta);
        st = {};
    };

    bool ok = true;
    const int N_ALL = 1400;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_k((size_t)N_ALL * D);
    for (int j = 0; j < N_ALL; ++j) {
        if (j == 0 || j == 128 || j == 300) {
            for (int d = 0; d < D; ++d) h_k[(size_t)j * D + d] = 0u; // zero rows
        } else {
            float norm2 = 0.0f;
            float tmp[128];
            for (int d = 0; d < D; ++d) { tmp[d] = nd(rng); norm2 += tmp[d] * tmp[d]; }
            const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
            for (int d = 0; d < D; ++d) h_k[(size_t)j * D + d] = f32_to_bf16(tmp[d] * inv);
        }
    }
    __nv_bfloat16* d_k = nullptr;
    cudaMalloc(&d_k, h_k.size() * sizeof(uint16_t));
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    // 1. Append chunking invariance: one shot vs pieces of {1, 7, 127, 128, 129, 1000}.
    NcIdxKvarn5State st_one, st_pie;
    alloc_state(N_ALL, st_one);
    alloc_state(N_ALL, st_pie);
    nc_idx_kvarn5_append(d_k, st_one, 0, N_ALL, nullptr);
    const int pieces[] = {1, 7, 127, 128, 129, 1000};
    int pos = 0;
    for (int sz : pieces) {
        if (pos >= N_ALL) break;
        const int cnt = std::min(sz, N_ALL - pos);
        nc_idx_kvarn5_append(d_k + (size_t)pos * D, st_pie, pos, cnt, nullptr);
        pos += cnt;
    }
    if (pos < N_ALL) nc_idx_kvarn5_append(d_k + (size_t)pos * D, st_pie, pos, N_ALL - pos, nullptr);
    cudaDeviceSynchronize();

    const size_t sealed_b = (size_t)(N_ALL >> 7) * NC_IDX_KVARN5_GROUP_BYTES;
    std::vector<uint8_t> g1(sealed_b), g2(sealed_b);
    std::vector<uint16_t> s1(stage_el), s2(stage_el);
    int32_t m1[4] = {}, m2[4] = {};
    cudaMemcpy(g1.data(), st_one.groups, sealed_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(g2.data(), st_pie.groups, sealed_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(s1.data(), st_one.stage, stage_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(s2.data(), st_pie.stage, stage_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(m1, st_one.meta, sizeof(m1), cudaMemcpyDeviceToHost);
    cudaMemcpy(m2, st_pie.meta, sizeof(m2), cudaMemcpyDeviceToHost);

    bool chunk_ok = (std::memcmp(g1.data(), g2.data(), sealed_b) == 0) &&
                    (std::memcmp(m1, m2, sizeof(m1)) == 0);
    // Compare live stage rows for each tagged group in the ring.
    if (chunk_ok) {
        for (int sl = 0; sl < NC_IDX_KVARN5_STAGE_GROUPS; ++sl) {
            const int g = m1[1 + sl];
            if (g < 0) continue;
            const int valid_rows = std::min(128, N_ALL - g * 128);
            const size_t off = (size_t)sl * 128u * 128u;
            const size_t cmp_b = (size_t)valid_rows * 128u * sizeof(uint16_t);
            if (std::memcmp(s1.data() + off, s2.data() + off, cmp_b) != 0) {
                chunk_ok = false;
                break;
            }
        }
    }
    if (!chunk_ok) ok = false;
    std::printf("[%s] DSA Indexer KVarN5 chunking invariance (1,7,127,128,129,1000 vs single)\n",
                chunk_ok ? "PASS" : "FAIL");
    free_state(st_one);
    free_state(st_pie);

    // 2. Rewind by 1, 5 (over the group border at 1024), 130 (to a border), 131 (all inside the stage ring) and 700 (beyond the ring,
    // restored from 5-bit codes). The rows appended after it finish and seal the rewound group again. Only the
    // restored group may differ: its scales are computed anew from restored rows.
    const int rew_deltas[] = {1, 5, 130, 131, 700};
    const int total_rw = 1026;
    const int add_after = 130;
    std::vector<uint16_t> h_q1((size_t)1 * 4 * D), h_w1((size_t)1 * 4);
    for (auto& v : h_q1) v = f32_to_bf16(nd(rng));
    for (auto& v : h_w1) v = f32_to_bf16(0.5f + 0.3f * nd(rng));
    __nv_bfloat16 *d_q1 = nullptr, *d_w1 = nullptr;
    float *d_sc_rw = nullptr, *d_sc_rf = nullptr;
    cudaMalloc(&d_q1, h_q1.size() * 2);
    cudaMalloc(&d_w1, h_w1.size() * 2);
    cudaMalloc(&d_sc_rw, (size_t)(total_rw + add_after) * sizeof(float));
    cudaMalloc(&d_sc_rf, (size_t)(total_rw + add_after) * sizeof(float));
    cudaMemcpy(d_q1, h_q1.data(), h_q1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * 2, cudaMemcpyHostToDevice);

    std::vector<uint16_t> h_k_new((size_t)add_after * D);
    for (auto& v : h_k_new) v = f32_to_bf16(nd(rng) * (1.0f / std::sqrt((float)D)));
    __nv_bfloat16* d_k_new = nullptr;
    cudaMalloc(&d_k_new, h_k_new.size() * 2);
    cudaMemcpy(d_k_new, h_k_new.data(), h_k_new.size() * 2, cudaMemcpyHostToDevice);

    bool rewind_ok = true;
    for (int delta : rew_deltas) {
        const int upto = total_rw - delta;
        const int end_p = upto + add_after;
        NcIdxKvarn5State st_rw, st_rf;
        alloc_state(total_rw + add_after, st_rw);
        alloc_state(total_rw + add_after, st_rf);
        nc_idx_kvarn5_append(d_k, st_rw, 0, total_rw, nullptr);
        nc_idx_kvarn5_rewind(st_rw, upto, nullptr);
        nc_idx_kvarn5_append(d_k_new, st_rw, upto, add_after, nullptr);
        nc_idx_kvarn5_append(d_k, st_rf, 0, upto, nullptr);
        nc_idx_kvarn5_append(d_k_new, st_rf, upto, add_after, nullptr);

        nc_dsa_indexer_scores_kvarn5_ref(d_q1, d_w1, st_rw, d_sc_rw, end_p - 1, 1, 4, D, nullptr);
        nc_dsa_indexer_scores_kvarn5_ref(d_q1, d_w1, st_rf, d_sc_rf, end_p - 1, 1, 4, D, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> a(end_p), b(end_p);
        cudaMemcpy(a.data(), d_sc_rw, (size_t)end_p * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_sc_rf, (size_t)end_p * sizeof(float), cudaMemcpyDeviceToHost);
        float max_d = 0.0f, max_grp = 0.0f; // outside / inside the group that holds upto
        for (int j = 0; j < end_p; ++j) {
            float& m = ((j >> 7) == (upto >> 7)) ? max_grp : max_d;
            m = std::max(m, std::fabs(a[j] - b[j]));
        }
        const bool in_ring = (delta <= 131);
        const bool pass = (max_d == 0.0f) && (in_ring ? (max_grp == 0.0f) : (max_grp > 0.0f && max_grp < 0.05f));
        if (!pass) rewind_ok = false;
        std::printf("[%s] DSA Indexer KVarN5 rewind delta=%d (upto=%d, in_ring=%d): max_diff=%.6g, in its group %.6g\n",
                    pass ? "PASS" : "FAIL", delta, upto, (int)in_ring, max_d, max_grp);
        free_state(st_rw);
        free_state(st_rf);
    }
    if (!rewind_ok) ok = false;
    cudaFree(d_q1); cudaFree(d_w1); cudaFree(d_sc_rw); cudaFree(d_sc_rf); cudaFree(d_k_new);

    // 3. Independent double-precision CPU reference for both vec and tc scorers.
    struct RefCase { const char* name; int n_kv; int pos_start; int T; };
    const RefCase cases[] = {
        {"lt128",    73,  10, 24},
        {"border",  256, 112, 32},
        {"sealed",  300,  50, 24},
        {"stage",   300, 276, 24},
    };
    bool ref_ok = true;
    float* d_q_rot = nullptr;
    cudaMalloc(&d_q_rot, (size_t)32 * 8 * D * sizeof(float));
    for (const auto& cs : cases) {
        NcIdxKvarn5State st;
        alloc_state(cs.n_kv, st);
        nc_idx_kvarn5_append(d_k, st, 0, cs.n_kv, nullptr);
        cudaDeviceSynchronize();
        const size_t grp_b = nc_idx_kv_buffer_bytes(cs.n_kv, D, NcIdxKvType::KVARN5);
        std::vector<uint8_t> h_grp(grp_b);
        std::vector<uint16_t> h_stg(stage_el);
        int32_t h_meta[4] = {};
        cudaMemcpy(h_grp.data(), st.groups, grp_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_stg.data(), st.stage, stage_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_meta, st.meta, sizeof(h_meta), cudaMemcpyDeviceToHost);

        for (int H = 1; H <= 8; ++H) {
            std::vector<uint16_t> hq((size_t)cs.T * H * D), hw((size_t)cs.T * H);
            for (auto& v : hq) v = f32_to_bf16(nd(rng));
            for (int i = 0; i < cs.T * H; ++i) {
                hw[i] = f32_to_bf16((i % 3 == 0) ? -std::fabs(nd(rng)) : std::fabs(nd(rng))); // negative w
            }
            const int max_kv = cs.pos_start + cs.T;
            __nv_bfloat16 *dq = nullptr, *dw = nullptr;
            float* dsc = nullptr;
            cudaMalloc(&dq, hq.size() * 2);
            cudaMalloc(&dw, hw.size() * 2);
            cudaMalloc(&dsc, (size_t)cs.T * max_kv * sizeof(float));
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);

            std::vector<double> ref;
            idx_kvarn5_cpu_ref_scores(hq.data(), hw.data(), h_grp.data(), h_stg.data(), h_meta,
                                      cs.pos_start, cs.T, H, ref);

            // Sentinel fill to verify rows after q_pos are never written.
            const float sentinel = -123456.0f;
            std::vector<float> init_sc((size_t)cs.T * max_kv, sentinel);

            auto check_one = [&](bool use_tc) {
                cudaMemcpy(dsc, init_sc.data(), init_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
                bool ran_tc = false;
                if (use_tc) {
                    ran_tc = nc_dsa_indexer_scores_kvarn5_tc(dq, dw, st, d_q_rot, dsc, cs.pos_start, cs.T, H, D, nullptr);
                } else {
                    nc_dsa_indexer_scores_kvarn5_ref(dq, dw, st, dsc, cs.pos_start, cs.T, H, D, nullptr);
                }
                cudaDeviceSynchronize();
                std::vector<float> got(init_sc.size());
                cudaMemcpy(got.data(), dsc, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
                double max_err = 0.0;
                bool causal_ok = true;
                for (int t = 0; t < cs.T; ++t) {
                    const int qp = cs.pos_start + t;
                    for (int j = 0; j < max_kv; ++j) {
                        const float gval = got[(size_t)t * max_kv + j];
                        if (j > qp) {
                            if (gval != sentinel) causal_ok = false;
                        } else {
                            if (!std::isfinite(gval)) causal_ok = false;
                            max_err = std::max(max_err, std::fabs((double)gval - ref[(size_t)t * max_kv + j]));
                        }
                    }
                }
                const double tol = ran_tc ? 5e-3 : 5e-4;
                if (!causal_ok || max_err > tol) {
                    std::printf("[FAIL] KVarN5 %s %s H=%d: max_err=%.6g causal_ok=%d\n",
                                cs.name, ran_tc ? "tc" : "vec", H, max_err, (int)causal_ok);
                    ref_ok = false;
                }
            };
            check_one(false);
            check_one(true);
            cudaFree(dq); cudaFree(dw); cudaFree(dsc);
        }
        free_state(st);
    }
    cudaFree(d_q_rot);
    if (!ref_ok) ok = false;
    std::printf("[%s] DSA Indexer KVarN5 vec/tc vs independent double CPU reference (H=1..8)\n",
                ref_ok ? "PASS" : "FAIL");

    // 4. Top-2048 overlap with BF16 and planted near-match recall.
    const int KV = 4096, KTOP = 2048, H = 4;
    std::vector<uint16_t> h_kp((size_t)KV * D), h_qp((size_t)H * D), h_wp((size_t)H);
    for (int j = 0; j < KV; ++j) {
        float norm2 = 0.0f, tmp[128];
        for (int d = 0; d < D; ++d) { tmp[d] = nd(rng); norm2 += tmp[d] * tmp[d]; }
        const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
        for (int d = 0; d < D; ++d) h_kp[(size_t)j * D + d] = f32_to_bf16(tmp[d] * inv);
    }
    for (int h = 0; h < H; ++h) {
        float norm2 = 0.0f, tmp[128];
        for (int d = 0; d < D; ++d) { tmp[d] = nd(rng); norm2 += tmp[d] * tmp[d]; }
        const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
        for (int d = 0; d < D; ++d) h_qp[(size_t)h * D + d] = f32_to_bf16(tmp[d] * inv);
        h_wp[h] = f32_to_bf16(1.0f);
    }
    std::vector<int> planted = {3, 127, 128, 255, 512, 1023, 1024, 1500, 2047, 2500, 3000, 3333, 3583, 3840, 4000, 4090};
    for (int idx : planted) {
        for (int d = 0; d < D; ++d) {
            const float v = bf16_to_f32(h_qp[d]) + 0.02f * nd(rng);
            h_kp[(size_t)idx * D + d] = f32_to_bf16(v);
        }
    }
    __nv_bfloat16 *d_kp = nullptr, *d_qp = nullptr, *d_wp = nullptr, *d_bf16 = nullptr;
    float *d_sb = nullptr, *d_sk = nullptr;
    int32_t *d_tb = nullptr, *d_tk = nullptr;
    uint32_t* d_tscr = nullptr;
    const size_t tscr_u32 = nc_dsa_topk_scratch_u32(KV);
    cudaMalloc(&d_kp, h_kp.size() * 2);
    cudaMalloc(&d_qp, h_qp.size() * 2);
    cudaMalloc(&d_wp, h_wp.size() * 2);
    cudaMalloc(&d_bf16, h_kp.size() * 2);
    cudaMalloc(&d_sb, (size_t)KV * sizeof(float));
    cudaMalloc(&d_sk, (size_t)KV * sizeof(float));
    cudaMalloc(&d_tb, (size_t)KTOP * sizeof(int32_t));
    cudaMalloc(&d_tk, (size_t)KTOP * sizeof(int32_t));
    cudaMalloc(&d_tscr, tscr_u32 * sizeof(uint32_t));
    cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 2, cudaMemcpyHostToDevice);

    NcIdxKvarn5State st_ov;
    alloc_state(KV, st_ov);
    nc_idx_k_cache_append(d_kp, d_bf16, 0, KV, D, nullptr, NcIdxKvType::BF16);
    nc_idx_kvarn5_append(d_kp, st_ov, 0, KV, nullptr);
    nc_dsa_indexer_topk(d_qp, d_wp, d_bf16, d_sb, d_tb, KV - 1, 1, H, D, KTOP, nullptr, d_tscr, false, false, NcIdxKvType::BF16);
    nc_dsa_indexer_topk(d_qp, d_wp, st_ov.groups, d_sk, d_tk, KV - 1, 1, H, D, KTOP, nullptr, d_tscr, false, false, NcIdxKvType::KVARN5, &st_ov, nullptr);
    cudaDeviceSynchronize();

    std::vector<int32_t> h_tb(KTOP), h_tk(KTOP);
    cudaMemcpy(h_tb.data(), d_tb, (size_t)KTOP * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tk.data(), d_tk, (size_t)KTOP * sizeof(int32_t), cudaMemcpyDeviceToHost);
    std::vector<char> in_b(KV, 0), in_k(KV, 0);
    for (int id : h_tb) if (id >= 0 && id < KV) in_b[id] = 1;
    for (int id : h_tk) if (id >= 0 && id < KV) in_k[id] = 1;
    int overlap = 0;
    for (int j = 0; j < KV; ++j) if (in_b[j] && in_k[j]) ++overlap;
    int found_planted = 0;
    for (int id : planted) if (in_k[id]) ++found_planted;
    const double ov_frac = (double)overlap / (double)KTOP;
    const bool ov_ok = (found_planted == (int)planted.size()) && (ov_frac >= 0.90);
    if (!ov_ok) ok = false;
    std::printf("[%s] DSA Indexer KVarN5 top-2048 overlap=%.4f planted=%d/%zu\n",
                ov_ok ? "PASS" : "FAIL", ov_frac, found_planted, planted.size());

    free_state(st_ov);
    cudaFree(d_k); cudaFree(d_kp); cudaFree(d_qp); cudaFree(d_wp); cudaFree(d_bf16);
    cudaFree(d_sb); cudaFree(d_sk); cudaFree(d_tb); cudaFree(d_tk); cudaFree(d_tscr);
    return ok;
}

static bool test_dsa_idx_k_q8_quant_and_topk() {
    const int T = 16, kv_len = 512, H = 4, D = 128, K = 32;
    const int pos_start = kv_len - T;
    const size_t bf16_row_b = nc_idx_kv_row_bytes(D, NcIdxKvType::BF16);
    const size_t q8_row_b   = nc_idx_kv_row_bytes(D, NcIdxKvType::Q8);
    if (bf16_row_b != (size_t)D * 2u || q8_row_b != 136u || q8_row_b >= bf16_row_b) {
        std::printf("[FAIL] DSA Indexer Q8 row bytes: bf16=%zu q8=%zu\n", bf16_row_b, q8_row_b);
        return false;
    }

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (int j = 0; j < kv_len; ++j) {
        const float row_gain = (j == 0) ? 0.0f : (0.25f + 0.01f * (float)(j % 37));
        for (int d = 0; d < D; ++d) {
            hk[(size_t)j * D + d] = f32_to_bf16(dist(rng) * row_gain);
        }
    }

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk_in = nullptr, *dk_bf16 = nullptr;
    uint8_t* dk_q8 = nullptr;
    float *d_sc_bf16 = nullptr, *d_sc_q8 = nullptr;
    int32_t *d_top_bf16 = nullptr, *d_top_q8 = nullptr;
    cudaMalloc(&dq, hq.size() * 2);
    cudaMalloc(&dw, hw.size() * 2);
    cudaMalloc(&dk_in, hk.size() * 2);
    cudaMalloc(&dk_bf16, (size_t)kv_len * bf16_row_b);
    cudaMalloc(&dk_q8, (size_t)kv_len * q8_row_b);
    cudaMalloc(&d_sc_bf16, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_sc_q8, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_bf16, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_q8, (size_t)T * K * sizeof(int32_t));

    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_in, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    // Append in two chunks to verify non-zero pos_start stride in both bf16 and q8.
    const int split = kv_len / 2;
    nc_idx_k_cache_append(dk_in, dk_bf16, 0, split, D, nullptr, NcIdxKvType::BF16);
    nc_idx_k_cache_append(dk_in + (size_t)split * D, dk_bf16, split, kv_len - split, D, nullptr, NcIdxKvType::BF16);
    nc_idx_k_cache_append(dk_in, dk_q8, 0, split, D, nullptr, NcIdxKvType::Q8);
    nc_idx_k_cache_append(dk_in + (size_t)split * D, dk_q8, split, kv_len - split, D, nullptr, NcIdxKvType::Q8);

    // 1. Round-trip quantization error bound & anti-cheat check on raw Q8 buffer.
    std::vector<uint8_t> h_q8((size_t)kv_len * q8_row_b);
    cudaMemcpy(h_q8.data(), dk_q8, h_q8.size(), cudaMemcpyDeviceToHost);

    bool quant_ok = true;
    float max_rt_err = 0.0f;
    float max_rel_step = 0.0f;
    for (int j = 0; j < kv_len; ++j) {
        const uint8_t* row = h_q8.data() + (size_t)j * q8_row_b;
        const int8_t* q_vals = reinterpret_cast<const int8_t*>(row);
        float scale = 0.0f;
        std::memcpy(&scale, row + D, sizeof(float));
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            amax = std::max(amax, std::fabs(bf16_to_f32(hk[(size_t)j * D + d])));
        }
        const float exp_scale = amax / 127.0f;
        if (!std::isfinite(scale) || std::fabs(scale - exp_scale) > 1e-5f + 1e-5f * exp_scale) {
            quant_ok = false;
            break;
        }
        for (int d = 0; d < D; ++d) {
            if (q_vals[d] < -127 || q_vals[d] > 127) { quant_ok = false; break; }
            const float orig = bf16_to_f32(hk[(size_t)j * D + d]);
            const float rec  = (float)q_vals[d] * scale;
            const float err  = std::fabs(orig - rec);
            if (err > max_rt_err) max_rt_err = err;
            if (scale > 0.0f) {
                const float step_ratio = err / scale;
                if (step_ratio > max_rel_step) max_rel_step = step_ratio;
                if (err > 0.5f * scale + 2e-4f) { quant_ok = false; break; }
            } else if (err > 0.0f) {
                quant_ok = false;
                break;
            }
        }
        if (!quant_ok) break;
    }

    // 2. Indexer score + top-k overlap against bf16.
    nc_dsa_indexer_topk(dq, dw, dk_bf16, d_sc_bf16, d_top_bf16, pos_start, T, H, D, K, nullptr, nullptr, false, false, NcIdxKvType::BF16);
    nc_dsa_indexer_topk(dq, dw, dk_q8,   d_sc_q8,   d_top_q8,   pos_start, T, H, D, K, nullptr, nullptr, false, false, NcIdxKvType::Q8);
    cudaDeviceSynchronize();

    std::vector<float> h_sc_bf16((size_t)T * kv_len), h_sc_q8((size_t)T * kv_len);
    std::vector<int32_t> h_top_bf16((size_t)T * K), h_top_q8((size_t)T * K);
    cudaMemcpy(h_sc_bf16.data(), d_sc_bf16, h_sc_bf16.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sc_q8.data(),   d_sc_q8,   h_sc_q8.size() * sizeof(float),   cudaMemcpyDeviceToHost);
    cudaMemcpy(h_top_bf16.data(), d_top_bf16, h_top_bf16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_top_q8.data(),   d_top_q8,   h_top_q8.size() * sizeof(int32_t),   cudaMemcpyDeviceToHost);

    float max_score_diff = 0.0f;
    bool scores_finite = true;
    for (int t = 0; t < T; ++t) {
        const int q_pos = pos_start + t;
        for (int j = 0; j <= q_pos; ++j) {
            const float a = h_sc_bf16[(size_t)t * kv_len + j];
            const float b = h_sc_q8[(size_t)t * kv_len + j];
            if (!std::isfinite(a) || !std::isfinite(b)) scores_finite = false;
            max_score_diff = std::max(max_score_diff, std::fabs(a - b));
        }
    }

    int overlap = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(h_top_bf16.begin() + (size_t)t * K, h_top_bf16.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (sref.count(h_top_q8[(size_t)t * K + i])) overlap++;
        }
    }
    const double overlap_ratio = (double)overlap / (double)(T * K);

    cudaFree(dq); cudaFree(dw); cudaFree(dk_in); cudaFree(dk_bf16); cudaFree(dk_q8);
    cudaFree(d_sc_bf16); cudaFree(d_sc_q8); cudaFree(d_top_bf16); cudaFree(d_top_q8);

    // Anti-cheat: max_rt_err > 1e-5 and max_score_diff > 0 guarantee quantization actually ran.
    const bool pass = quant_ok && scores_finite && (max_rt_err > 1e-5f) &&
                      (max_score_diff > 0.0f) && (overlap_ratio >= 0.90);
    std::printf("[%s] DSA Indexer Q8 quant & top-k (kv=%d, K=%d): overlap=%.2f%% max_rt_err=%.5f max_step=%.3f max_score_diff=%.5f\n",
                pass ? "PASS/CHECK" : "FAIL", kv_len, K, overlap_ratio * 100.0, max_rt_err, max_rel_step, max_score_diff);
    return pass;
}


static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

// Speculative sampling with general draft distribution q != p (including shortlist-mapped q where q=0 outside
// the shortlist): empirical first-token distribution over 200k trials must match target p, and acceptance rate
// must match sum_x min(p(x), q(x)) (catching both broken residual resampling and ignored-q one-hot fallback).
static bool test_mtp_spec_sampling_general_q() {
    const int V = 8;
    const long N = 200000;
    struct Case {
        const char* name;
        float target_lg[8];
        NcSamplingParams target_sp;
        std::vector<float> draft_lg;
        std::vector<int> shortlist; // empty = full vocab
        NcSamplingParams draft_sp;
    };
    const std::vector<Case> cases = {
        {"full-vocab q!=p",
         {2.2f, 1.5f, 1.1f, 0.4f, -0.2f, -0.8f, -1.5f, -3.0f},
         NcSamplingParams{1.0f, 1.0f, 0.005f, 0},
         {0.6f, 2.3f, 0.2f, 1.6f, 0.9f, -0.5f, -1.0f, -2.5f},
         {},
         NcSamplingParams{1.1f, 0.95f, 0.0f, 6}},
        {"shortlist q!=p (q=0 outside shortlist)",
         {1.8f, 1.6f, 1.2f, 0.9f, 0.5f, -0.1f, -0.9f, -2.0f},
         NcSamplingParams{0.9f, 0.95f, 0.01f, 0},
         {2.4f, 0.7f, 1.5f, 0.1f, -0.4f},
         {0, 2, 4, 5, 7},
         NcSamplingParams{1.0f, 1.0f, 0.0f, 0}},
    };
    bool ok = true;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        NcSamplingDist p, q;
        nc_sampling_dist(c.target_lg, V, c.target_sp, p);
        nc_sampling_dist(c.draft_lg.data(), (int)c.draft_lg.size(), c.draft_sp, q);
        if (!c.shortlist.empty()) {
            for (int& id : q.ids) id = c.shortlist[(size_t)id];
        }
        std::vector<double> p_vec((size_t)V, 0.0), q_vec((size_t)V, 0.0);
        for (size_t i = 0; i < p.ids.size(); ++i) p_vec[(size_t)p.ids[i]] = p.w[i] / p.total;
        for (size_t i = 0; i < q.ids.size(); ++i) q_vec[(size_t)q.ids[i]] = q.w[i] / q.total;
        double expected_acc = 0.0, onehot_acc = 0.0;
        for (int t = 0; t < V; ++t) {
            expected_acc += std::min(p_vec[(size_t)t], q_vec[(size_t)t]);
            onehot_acc += p_vec[(size_t)t] * q_vec[(size_t)t];
        }

        std::mt19937_64 rng(20260419ULL + ci * 997ULL);
        std::vector<long> cnt((size_t)V, 0);
        long accepted_tot = 0;
        const std::vector<NcSamplingDist> q_list = {q};
        auto target_fn = [&](int /*pos*/) -> const float* { return c.target_lg; };
        std::vector<int> out;
        for (long n = 0; n < N; ++n) {
            const int draft = nc_sample_dist(q, rng);
            out.clear();
            const int acc = nc_spec_verify_drafts({draft}, &q_list, V, c.target_sp, target_fn, rng, out);
            if (acc < 0 || out.empty()) { ok = false; break; }
            cnt[(size_t)out[0]]++;
            accepted_tot += acc;
        }
        long leaked = 0;
        double max_err = 0.0, chi2 = 0.0;
        for (int t = 0; t < V; ++t) {
            const double emp = (double)cnt[(size_t)t] / (double)N;
            max_err = std::max(max_err, std::fabs(emp - p_vec[(size_t)t]));
            if (p_vec[(size_t)t] == 0.0) {
                leaked += cnt[(size_t)t];
            } else {
                const double exp_c = p_vec[(size_t)t] * (double)N;
                const double diff = (double)cnt[(size_t)t] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
        }
        const double emp_acc = (double)accepted_tot / (double)N;
        const double acc_err = std::fabs(emp_acc - expected_acc);
        const bool case_ok = (leaked == 0 && max_err < 0.005 && chi2 < 35.0 &&
                              acc_err < 0.005 && (expected_acc - onehot_acc) > 0.15);
        ok &= case_ok;
        std::printf("[PASS/CHECK] MTP spec sampling general q [%s] (%ld trials): max_err=%.5f chi2=%.2f "
                    "acc=%.4f (exp=%.4f, onehot=%.4f): %s\n",
                    c.name, N, max_err, chi2, emp_acc, expected_acc, onehot_acc, case_ok ? "OK" : "FAIL");
    }

    // Case 3: V = 64 with |q| = 48 > 32 so nc_spec_accept_or_resample_q exercises the use_bsearch path.
    {
        const int V64 = 64;
        std::vector<float> p_lg((size_t)V64), q_lg((size_t)V64);
        std::mt19937_64 init_rng(20260420ULL);
        std::normal_distribution<float> nd(0.0f, 1.4f);
        for (int i = 0; i < V64; ++i) { p_lg[(size_t)i] = nd(init_rng); q_lg[(size_t)i] = nd(init_rng); }
        const NcSamplingParams p_sp{1.0f, 1.0f, 0.0f, 48};
        const NcSamplingParams q_sp{1.1f, 1.0f, 0.0f, 48};
        NcSamplingDist p, q;
        nc_sampling_dist(p_lg.data(), V64, p_sp, p);
        nc_sampling_dist(q_lg.data(), V64, q_sp, q);
        std::vector<double> p_vec((size_t)V64, 0.0), q_vec((size_t)V64, 0.0);
        for (size_t i = 0; i < p.ids.size(); ++i) p_vec[(size_t)p.ids[i]] = p.w[i] / p.total;
        for (size_t i = 0; i < q.ids.size(); ++i) q_vec[(size_t)q.ids[i]] = q.w[i] / q.total;
        double expected_acc = 0.0, onehot_acc = 0.0;
        for (int t = 0; t < V64; ++t) {
            expected_acc += std::min(p_vec[(size_t)t], q_vec[(size_t)t]);
            onehot_acc += p_vec[(size_t)t] * q_vec[(size_t)t];
        }
        std::mt19937_64 rng(20260421ULL);
        std::vector<long> cnt((size_t)V64, 0);
        long accepted_tot = 0;
        const std::vector<NcSamplingDist> q_list = {q};
        auto target_fn = [&](int /*pos*/) -> const float* { return p_lg.data(); };
        std::vector<int> out;
        for (long n = 0; n < N; ++n) {
            const int draft = nc_sample_dist(q, rng);
            out.clear();
            const int acc = nc_spec_verify_drafts({draft}, &q_list, V64, p_sp, target_fn, rng, out);
            if (acc < 0 || out.empty()) { ok = false; break; }
            cnt[(size_t)out[0]]++;
            accepted_tot += acc;
        }
        long leaked = 0;
        double max_err = 0.0, chi2 = 0.0;
        for (int t = 0; t < V64; ++t) {
            const double emp = (double)cnt[(size_t)t] / (double)N;
            max_err = std::max(max_err, std::fabs(emp - p_vec[(size_t)t]));
            if (p_vec[(size_t)t] == 0.0) {
                leaked += cnt[(size_t)t];
            } else {
                const double exp_c = p_vec[(size_t)t] * (double)N;
                const double diff = (double)cnt[(size_t)t] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
        }
        const double emp_acc = (double)accepted_tot / (double)N;
        const double acc_err = std::fabs(emp_acc - expected_acc);
        const bool case_ok = (q.ids.size() > 32 && leaked == 0 && max_err < 0.005 && chi2 < 110.0 &&
                              acc_err < 0.005 && (expected_acc - onehot_acc) > 0.15);
        ok &= case_ok;
        std::printf("[PASS/CHECK] MTP spec sampling general q [V=64 bsearch |q|=%zu] (%ld trials): "
                    "max_err=%.5f chi2=%.2f acc=%.4f (exp=%.4f, onehot=%.4f): %s\n",
                    q.ids.size(), N, max_err, chi2, emp_acc, expected_acc, onehot_acc, case_ok ? "OK" : "FAIL");
    }

    // Case 4: 2-draft chain with draft_dists (checks joint 2-token distribution and multi-position acceptance).
    {
        const int Vc = 6;
        const NcSamplingParams p_sp{0.9f, 0.95f, 0.01f, 0};
        const NcSamplingParams q_sp{1.1f, 1.0f, 0.0f, 0};
        const float p0_lg[6] = {1.9f, 1.3f, 0.8f, 0.2f, -0.4f, -1.2f};
        const float q0_lg[6] = {0.7f, 2.0f, 0.4f, 1.1f, -0.2f, -0.9f};
        auto fill_step1 = [&](int prev, float* p_out, float* q_out) {
            for (int t = 0; t < Vc; ++t) {
                p_out[t] = 1.6f - 0.55f * (float)((t + prev * 2) % Vc);
                q_out[t] = 1.4f - 0.45f * (float)((t + prev * 3 + 1) % Vc);
            }
        };
        NcSamplingDist p0, q0;
        nc_sampling_dist(p0_lg, Vc, p_sp, p0);
        nc_sampling_dist(q0_lg, Vc, q_sp, q0);
        std::vector<NcSamplingDist> p1((size_t)Vc), q1((size_t)Vc);
        std::vector<std::vector<float>> p1_lg((size_t)Vc, std::vector<float>((size_t)Vc));
        std::vector<std::vector<float>> q1_lg((size_t)Vc, std::vector<float>((size_t)Vc));
        for (int a = 0; a < Vc; ++a) {
            fill_step1(a, p1_lg[(size_t)a].data(), q1_lg[(size_t)a].data());
            nc_sampling_dist(p1_lg[(size_t)a].data(), Vc, p_sp, p1[(size_t)a]);
            nc_sampling_dist(q1_lg[(size_t)a].data(), Vc, q_sp, q1[(size_t)a]);
        }
        std::vector<double> p_joint((size_t)(Vc * Vc), 0.0);
        for (size_t i = 0; i < p0.ids.size(); ++i) {
            const int a = p0.ids[i];
            const double pa = p0.w[i] / p0.total;
            for (size_t j = 0; j < p1[(size_t)a].ids.size(); ++j) {
                const int b = p1[(size_t)a].ids[j];
                p_joint[(size_t)(a * Vc + b)] = pa * (p1[(size_t)a].w[j] / p1[(size_t)a].total);
            }
        }
        std::mt19937_64 rng(20260422ULL);
        std::vector<long> cnt((size_t)(Vc * Vc), 0);
        long acc2_cnt = 0;
        std::vector<int> out;
        for (long n = 0; n < N; ++n) {
            const int d0 = nc_sample_dist(q0, rng);
            const int d1 = nc_sample_dist(q1[(size_t)d0], rng);
            const std::vector<int> drafts = {d0, d1};
            const std::vector<NcSamplingDist> q_chain = {q0, q1[(size_t)d0]};
            const float p2_dummy[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            auto target_fn = [&](int pos) -> const float* {
                if (pos == 0) return p0_lg;
                if (pos == 1) return p1_lg[(size_t)d0].data();
                return p2_dummy;
            };
            out.clear();
            const int acc = nc_spec_verify_drafts(drafts, &q_chain, Vc, p_sp, target_fn, rng, out);
            if (acc < 0 || (int)out.size() != acc + 1) { ok = false; break; }
            if (acc == 2) ++acc2_cnt;
            int t0 = out[0];
            int t1 = (out.size() >= 2) ? out[1] : nc_sample_dist(p1[(size_t)t0], rng);
            cnt[(size_t)(t0 * Vc + t1)]++;
        }
        long leaked = 0;
        double max_err = 0.0, chi2 = 0.0;
        for (size_t k = 0; k < p_joint.size(); ++k) {
            const double emp = (double)cnt[k] / (double)N;
            max_err = std::max(max_err, std::fabs(emp - p_joint[k]));
            if (p_joint[k] == 0.0) {
                leaked += cnt[k];
            } else {
                const double exp_c = p_joint[k] * (double)N;
                const double diff = (double)cnt[k] - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
        }
        const bool case_ok = (leaked == 0 && max_err < 0.005 && chi2 < 85.0 && acc2_cnt > N / 5);
        ok &= case_ok;
        std::printf("[PASS/CHECK] MTP spec sampling general q [2-draft chain] (%ld trials): "
                    "max_err=%.5f chi2=%.2f both_acc=%.4f: %s\n",
                    N, max_err, chi2, (double)acc2_cnt / (double)N, case_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static void gdp_ref_fp64_heads(
    const std::vector<uint16_t>& hq, const std::vector<uint16_t>& hk, const std::vector<uint16_t>& hv,
    const std::vector<uint16_t>& hdec, const std::vector<uint16_t>& hbet,
    const std::vector<float>& hA, const std::vector<float>& hdt,
    std::vector<double>& S64, std::vector<double>& out64,
    int T, int H, float decay_lb, bool neg_exp_a_prebaked, bool hh_outer,
    const std::vector<int>& check_heads) {
    const int dk = 128, dv = 64, hh = 3;
    const double qscale = 1.0 / std::sqrt(128.0);
    out64.assign((size_t)T * check_heads.size() * dv, 0.0);
    for (size_t hi = 0; hi < check_heads.size(); ++hi) {
        const int h = check_heads[hi];
        const double neg_exp_a = neg_exp_a_prebaked ? (double)hA[h] : -std::exp((double)hA[h]);
        const double dt_b = (double)hdt[h];
        double* sh = S64.data() + hi * dv * dk;
        for (int t = 0; t < T; ++t) {
            const double d_in = (double)bf16_to_f32(hdec[(size_t)t * H + h]) + dt_b;
            const double sp = (d_in <= 20.0) ? std::log1p(std::exp(d_in)) : d_in;
            const double g = std::exp(std::max(neg_exp_a * sp, (double)decay_lb));
            for (int i = 0; i < dv * dk; ++i) sh[i] *= g;
            for (int u = 0; u < hh; ++u) {
                const size_t kh_idx = hh_outer ? (((size_t)t * hh + u) * H + h)
                                               : ((((size_t)t * H + h) * hh) + u);
                double ku[dk], sq = 0.0;
                for (int d = 0; d < dk; ++d) {
                    ku[d] = (double)bf16_to_f32(hk[kh_idx * dk + d]);
                    sq += ku[d] * ku[d];
                }
                const double inv = 1.0 / std::sqrt(sq + 1e-6);
                for (int d = 0; d < dk; ++d) ku[d] *= inv;
                const double bu = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh_idx])));
                for (int j = 0; j < dv; ++j) {
                    double pred = 0.0;
                    const double* row = sh + j * dk;
                    for (int d = 0; d < dk; ++d) pred += row[d] * ku[d];
                    const double delta = bu * ((double)bf16_to_f32(hv[kh_idx * dv + j]) - pred);
                    double* wrow = sh + j * dk;
                    for (int d = 0; d < dk; ++d) wrow[d] += delta * ku[d];
                }
            }
            double qt[dk], sq = 0.0;
            const size_t qoff = ((size_t)t * H + h) * dk;
            for (int d = 0; d < dk; ++d) {
                qt[d] = (double)bf16_to_f32(hq[qoff + d]);
                sq += qt[d] * qt[d];
            }
            const double qinv = qscale / std::sqrt(sq + 1e-6);
            for (int d = 0; d < dk; ++d) qt[d] *= qinv;
            double* od = out64.data() + ((size_t)t * check_heads.size() + hi) * dv;
            for (int j = 0; j < dv; ++j) {
                double acc = 0.0;
                const double* row = sh + j * dk;
                for (int d = 0; d < dk; ++d) acc += row[d] * qt[d];
                od[j] = acc;
            }
        }
    }
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = 73u * 1024u * 1024u;
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    auto run_case = [&](int T, bool neg_exp_a_prebaked, bool hh_outer, size_t use_ws_bytes,
                        bool check_vs_legacy, const char* tag) -> bool {
        std::mt19937 rng(77700u + (unsigned)T * 17u + (neg_exp_a_prebaked ? 3u : 0u) + (hh_outer ? 7u : 0u));
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = neg_exp_a_prebaked ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy, *do_leg = nullptr;
        float *dA, *ddt, *ds_ref, *ds_wy, *ds_leg = nullptr;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);
        if (check_vs_legacy) {
            cudaMalloc(&do_leg, (size_t)T * H * dv * 2);
            cudaMalloc(&ds_leg, hssm0.size() * 4);
        }

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        if (check_vs_legacy) cudaMemcpy(ds_leg, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, neg_exp_a_prebaked, hh_outer);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, use_ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, neg_exp_a_prebaked, hh_outer);
        bool ran_leg = true;
        if (check_vs_legacy) {
            ran_leg = nc_gdp_wy_prefill_legacy(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                               dA, ddt, ds_leg, do_leg, T, H, decay_lb, nullptr,
                                               neg_exp_a_prebaked, hh_outer);
        }
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv), ho_leg;
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size()), hs_leg;
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);
        if (check_vs_legacy) {
            ho_leg.resize(ho_ref.size());
            hs_leg.resize(hssm0.size());
            cudaMemcpy(ho_leg.data(), do_leg, ho_leg.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hs_leg.data(), ds_leg, hs_leg.size() * 4, cudaMemcpyDeviceToHost);
        }

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);

        // FP64 reference check on sampled heads (all heads for small T, 4 heads for large T)
        std::vector<int> chk_h;
        if (T <= 257) {
            for (int h = 0; h < H; ++h) chk_h.push_back(h);
        } else {
            chk_h = {0, 7, 15, 23};
        }
        std::vector<double> S64(chk_h.size() * dv * dk), out64;
        for (size_t hi = 0; hi < chk_h.size(); ++hi) {
            const int h = chk_h[hi];
            for (int i = 0; i < dv * dk; ++i) S64[hi * dv * dk + i] = (double)hssm0[(size_t)h * dv * dk + i];
        }
        gdp_ref_fp64_heads(hq, hk, hv, hdec, hbet, hA, hdt, S64, out64,
                           T, H, decay_lb, neg_exp_a_prebaked, hh_outer, chk_h);
        double f64_s_max = 0, f64_o_max = 0, leg_s_max = 0, leg_o_max = 0;
        for (size_t hi = 0; hi < chk_h.size(); ++hi) {
            const int h = chk_h[hi];
            for (int i = 0; i < dv * dk; ++i) {
                const double ref_v = S64[hi * dv * dk + i];
                f64_s_max = std::max(f64_s_max, std::abs((double)hs_wy[(size_t)h * dv * dk + i] - ref_v));
                if (check_vs_legacy) {
                    leg_s_max = std::max(leg_s_max, std::abs((double)hs_leg[(size_t)h * dv * dk + i] - ref_v));
                }
            }
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < dv; ++j) {
                    const double o_r = out64[((size_t)t * chk_h.size() + hi) * dv + j];
                    const double o_w = (double)bf16_to_f32(ho_wy[((size_t)t * H + h) * dv + j]);
                    f64_o_max = std::max(f64_o_max, std::abs(o_w - o_r));
                    if (check_vs_legacy) {
                        const double o_l = (double)bf16_to_f32(ho_leg[((size_t)t * H + h) * dv + j]);
                        leg_o_max = std::max(leg_o_max, std::abs(o_l - o_r));
                    }
                }
            }
        }

        bool pass = ran && ran_leg && o_cos > 0.99999 && s_cos > 0.99999 &&
                    o_max < 2e-2 && s_max < 2e-3 && f64_s_max < 2e-3 && f64_o_max < 2e-2;
        if (check_vs_legacy) {
            pass &= (f64_s_max <= leg_s_max * 1.25 + 1e-6);
            pass &= (f64_o_max <= leg_o_max * 1.25 + 1e-4);
        }
        std::printf("[%s] GDP WY Prefill (%s, T=%d, pre=%d, hho=%d): tok_o_cos=%.7f s_max=%.2e | fp64_s=%.2e%s\n",
                    pass ? "PASS/CHECK" : "FAIL", tag, T, (int)neg_exp_a_prebaked, (int)hh_outer,
                    o_cos, s_max, f64_s_max,
                    check_vs_legacy ? " (vs legacy)" : "");
        if (check_vs_legacy) {
            std::printf("      FP64 maxerr: state new=%.3e legacy=%.3e | out new=%.3e legacy=%.3e\n",
                        f64_s_max, leg_s_max, f64_o_max, leg_o_max);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
        if (do_leg) cudaFree(do_leg);
        if (ds_leg) cudaFree(ds_leg);
        return pass;
    };

    // 1. Lengths T = 1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2048, 4096 (with both settings of flags)
    const int lengths[] = {1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2048, 4096};
    for (int li = 0; li < (int)(sizeof(lengths) / sizeof(lengths[0])); ++li) {
        const int T = lengths[li];
        const bool pre = (li & 1) != 0;
        const bool hho = (li & 2) != 0;
        ok &= run_case(T, pre, hho, ws_bytes, T == 4096, "len");
    }

    // 2. All 4 combinations of neg_exp_a_prebaked x hh_outer
    for (int pre = 0; pre < 2; ++pre) {
        for (int hho = 0; hho < 2; ++hho) {
            ok &= run_case(77, pre != 0, hho != 0, ws_bytes, false, "flags");
        }
    }

    // 3. Small workspace: 1-chunk (single-stream) and 2-chunk (ping-pong), plus rejection checks
    ok &= run_case(97, false, false, nc_gdp_wy_workspace_bytes(16, H), false, "ws1");
    ok &= run_case(97, true,  true,  nc_gdp_wy_workspace_bytes(32, H), false, "ws2");
    {
        float* aligned_st = static_cast<float*>(d_ws);
        __nv_bfloat16* aligned_out = static_cast<__nv_bfloat16*>(d_ws);
        uint8_t* raw_ws = static_cast<uint8_t*>(d_ws);
        bool tiny_rej = !nc_gdp_wy_prefill(cublas, d_ws, nc_gdp_wy_workspace_bytes(16, H) - 1,
                                           nullptr, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, aligned_st, aligned_out, 32, H, decay_lb, nullptr);
        bool align_ws_rej = !nc_gdp_wy_prefill(cublas, raw_ws + 4, ws_bytes - 4,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, aligned_st, aligned_out, 32, H, decay_lb, nullptr);
        bool align_st_rej = !nc_gdp_wy_prefill(cublas, d_ws, ws_bytes,
                                               nullptr, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, reinterpret_cast<float*>(raw_ws + 4),
                                               aligned_out, 32, H, decay_lb, nullptr);
        bool align_out_rej = !nc_gdp_wy_prefill(cublas, d_ws, ws_bytes,
                                                nullptr, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, nullptr, aligned_st,
                                                reinterpret_cast<__nv_bfloat16*>(raw_ws + 2), 32, H, decay_lb, nullptr);
        bool rej_ok = tiny_rej && align_ws_rej && align_st_rej && align_out_rej;
        std::printf("[%s] GDP WY Prefill rejection checks (tiny=%d align_ws=%d align_st=%d align_out=%d)\n",
                    rej_ok ? "PASS/CHECK" : "FAIL", (int)tiny_rej, (int)align_ws_rej,
                    (int)align_st_rej, (int)align_out_rej);
        ok &= rej_ok;
    }

    // 3b. Async non-blocking stream overlap hazard check (2-chunk workspace, T=160, back-to-back calls)
    {
        const int Ta = 160;
        const size_t ws2_bytes = nc_gdp_wy_workspace_bytes(32, H);
        const size_t nq = (size_t)Ta * H * dk;
        const size_t nk = (size_t)Ta * H * hh * dk;
        const size_t nv = (size_t)Ta * H * hh * dv;
        const size_t ndec = (size_t)Ta * H;
        const size_t nbet = (size_t)Ta * H * hh;
        const size_t nout = (size_t)Ta * H * dv;
        const size_t nst = (size_t)H * dv * dk;

        std::mt19937 rng(88421u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        uint16_t *pq[2] = {}, *pk[2] = {}, *pv[2] = {}, *pdec[2] = {}, *pbet[2] = {};
        for (int c = 0; c < 2; ++c) {
            cudaMallocHost(&pq[c], nq * 2);
            cudaMallocHost(&pk[c], nk * 2);
            cudaMallocHost(&pv[c], nv * 2);
            cudaMallocHost(&pdec[c], ndec * 2);
            cudaMallocHost(&pbet[c], nbet * 2);
            for (size_t i = 0; i < nq; ++i)   pq[c][i]   = f32_to_bf16(nd(rng));
            for (size_t i = 0; i < nk; ++i)   pk[c][i]   = f32_to_bf16(nd(rng));
            for (size_t i = 0; i < nv; ++i)   pv[c][i]   = f32_to_bf16(nd(rng));
            for (size_t i = 0; i < ndec; ++i) pdec[c][i] = f32_to_bf16(nd(rng));
            for (size_t i = 0; i < nbet; ++i) pbet[c][i] = f32_to_bf16(nd(rng));
        }
        std::vector<float> hA(H), hdt(H), hssm0(nst);
        for (int h = 0; h < H; ++h) { hA[h] = -0.6f + 0.08f * h; hdt[h] = -0.8f + 0.04f * h; }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref[2], *do_wy[2];
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, nq * 2); cudaMalloc(&dkp, nk * 2); cudaMalloc(&dvp, nv * 2);
        cudaMalloc(&ddec, ndec * 2); cudaMalloc(&dbet, nbet * 2);
        cudaMalloc(&do_ref[0], nout * 2); cudaMalloc(&do_ref[1], nout * 2);
        cudaMalloc(&do_wy[0],  nout * 2); cudaMalloc(&do_wy[1],  nout * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, nst * 4); cudaMalloc(&ds_wy, nst * 4);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), nst * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), nst * 4, cudaMemcpyHostToDevice);

        for (int c = 0; c < 2; ++c) {
            cudaMemcpy(dq, pq[c], nq * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dkp, pk[c], nk * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvp, pv[c], nv * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddec, pdec[c], ndec * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dbet, pbet[c], nbet * 2, cudaMemcpyHostToDevice);
            nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref[c],
                              Ta, H, dk, dv, hh, decay_lb, nullptr, nullptr, false, false);
        }
        cudaDeviceSynchronize();

        cudaStream_t nb_stream = nullptr;
        cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking);
        bool ran_async = true;
        for (int c = 0; c < 2; ++c) {
            cudaMemsetAsync(dq,   0x7F, nq * 2,   nb_stream);
            cudaMemsetAsync(dkp,  0x7F, nk * 2,   nb_stream);
            cudaMemsetAsync(dvp,  0x7F, nv * 2,   nb_stream);
            cudaMemsetAsync(ddec, 0x7F, ndec * 2, nb_stream);
            cudaMemsetAsync(dbet, 0x7F, nbet * 2, nb_stream);
            cudaMemcpyAsync(dq,   pq[c],   nq * 2,   cudaMemcpyHostToDevice, nb_stream);
            cudaMemcpyAsync(dkp,  pk[c],   nk * 2,   cudaMemcpyHostToDevice, nb_stream);
            cudaMemcpyAsync(dvp,  pv[c],   nv * 2,   cudaMemcpyHostToDevice, nb_stream);
            cudaMemcpyAsync(ddec, pdec[c], ndec * 2, cudaMemcpyHostToDevice, nb_stream);
            cudaMemcpyAsync(dbet, pbet[c], nbet * 2, cudaMemcpyHostToDevice, nb_stream);
            ran_async &= nc_gdp_wy_prefill(cublas, d_ws, ws2_bytes, dq, dkp, dvp, ddec, dbet,
                                           dA, ddt, ds_wy, do_wy[c], Ta, H, decay_lb, nb_stream, false, false);
            cudaMemsetAsync(d_ws, 0xFF, ws2_bytes, nb_stream);
        }
        cudaStreamSynchronize(nb_stream);
        cudaStreamDestroy(nb_stream);

        std::vector<uint16_t> ho_r(nout), ho_w(nout);
        double max_o = 0.0, max_s = 0.0;
        bool finite_ok = true;
        for (int c = 0; c < 2; ++c) {
            cudaMemcpy(ho_r.data(), do_ref[c], nout * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ho_w.data(), do_wy[c],  nout * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < nout; ++i) {
                float a = bf16_to_f32(ho_r[i]), b = bf16_to_f32(ho_w[i]);
                if (!std::isfinite(b)) finite_ok = false;
                max_o = std::max(max_o, (double)std::abs(a - b));
            }
        }
        std::vector<float> hs_r(nst), hs_w(nst);
        cudaMemcpy(hs_r.data(), ds_ref, nst * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_w.data(), ds_wy,  nst * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < nst; ++i) {
            if (!std::isfinite(hs_w[i])) finite_ok = false;
            max_s = std::max(max_s, (double)std::abs(hs_r[i] - hs_w[i]));
        }
        bool pass = ran_async && finite_ok && max_o < 2e-2 && max_s < 2e-3;
        std::printf("[%s] GDP WY Async NonBlocking Overlap (2x T=%d, ws2): out_max=%.5f s_max=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", Ta, max_o, max_s);
        ok &= pass;

        for (int c = 0; c < 2; ++c) {
            cudaFreeHost(pq[c]); cudaFreeHost(pk[c]); cudaFreeHost(pv[c]);
            cudaFreeHost(pdec[c]); cudaFreeHost(pbet[c]);
            cudaFree(do_ref[c]); cudaFree(do_wy[c]);
        }
        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    // 4. State carried over several consecutive calls vs token-by-token and FP64
    {
        const int segs[] = {17, 33, 257, 65};
        std::mt19937 rng(99123u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -0.6f + 0.08f * h; hdt[h] = -0.8f + 0.04f * h; }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        std::vector<int> chk_h = {0, 11, 23};
        std::vector<double> S64(chk_h.size() * dv * dk), out64;
        for (size_t hi = 0; hi < chk_h.size(); ++hi)
            for (int i = 0; i < dv * dk; ++i) S64[hi * dv * dk + i] = (double)hssm0[(size_t)chk_h[hi] * dv * dk + i];

        double max_o = 0.0, max_s_tok = 0.0, max_s_f64 = 0.0;
        bool seg_ok = true;
        for (int si = 0; si < 4; ++si) {
            const int Ts = segs[si];
            auto rand_bf16 = [&](size_t n) {
                std::vector<uint16_t> v(n);
                for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
                return v;
            };
            auto hq = rand_bf16((size_t)Ts * H * dk);
            auto hk = rand_bf16((size_t)Ts * H * hh * dk);
            auto hv = rand_bf16((size_t)Ts * H * hh * dv);
            auto hdec = rand_bf16((size_t)Ts * H);
            auto hbet = rand_bf16((size_t)Ts * H * hh);
            __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
            cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
            cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
            cudaMalloc(&do_ref, (size_t)Ts * H * dv * 2); cudaMalloc(&do_wy, (size_t)Ts * H * dv * 2);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);

            nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                              Ts, H, dk, dv, hh, decay_lb, nullptr, nullptr, false, false);
            seg_ok &= nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                        dA, ddt, ds_wy, do_wy, Ts, H, decay_lb, nullptr, false, false);
            cudaDeviceSynchronize();
            gdp_ref_fp64_heads(hq, hk, hv, hdec, hbet, hA, hdt, S64, out64,
                               Ts, H, decay_lb, false, false, chk_h);
            std::vector<uint16_t> ho_r((size_t)Ts * H * dv), ho_w((size_t)Ts * H * dv);
            cudaMemcpy(ho_r.data(), do_ref, ho_r.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ho_w.data(), do_wy,  ho_w.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < ho_r.size(); ++i)
                max_o = std::max(max_o, (double)std::abs(bf16_to_f32(ho_r[i]) - bf16_to_f32(ho_w[i])));
            cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
            cudaFree(do_ref); cudaFree(do_wy);
        }
        std::vector<float> hs_r(hssm0.size()), hs_w(hssm0.size());
        cudaMemcpy(hs_r.data(), ds_ref, hs_r.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_w.data(), ds_wy,  hs_w.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < hs_r.size(); ++i) max_s_tok = std::max(max_s_tok, (double)std::abs(hs_r[i] - hs_w[i]));
        for (size_t hi = 0; hi < chk_h.size(); ++hi)
            for (int i = 0; i < dv * dk; ++i)
                max_s_f64 = std::max(max_s_f64, std::abs((double)hs_w[(size_t)chk_h[hi] * dv * dk + i] - S64[hi * dv * dk + i]));
        bool pass = seg_ok && max_o < 2e-2 && max_s_tok < 2e-3 && max_s_f64 < 2e-3;
        std::printf("[%s] GDP WY Multi-call state carry (17+33+257+65): out_max=%.5f s_tok=%.2e s_fp64=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s_tok, max_s_f64);
        ok &= pass;
        cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    // 5. Timing sweep at T = 256, 512, 1024, 2048, 4096: nc_gdp_recurrence vs legacy vs new
    {
        const int max_Tb = 4096;
        const size_t st_bytes = (size_t)H * dv * dk * 4;
        std::mt19937 rng(77700u + (unsigned)max_Tb * 17u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)max_Tb * H * dk);
        auto hk   = rand_bf16((size_t)max_Tb * H * hh * dk);
        auto hv   = rand_bf16((size_t)max_Tb * H * hh * dv);
        auto hdec = rand_bf16((size_t)max_Tb * H);
        auto hbet = rand_bf16((size_t)max_Tb * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            hA[h]  = -0.6f + 0.08f * h;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
        float *dA, *ddt, *ds0, *ds;
        cudaMalloc(&bq, hq.size() * 2);
        cudaMalloc(&bk, hk.size() * 2);
        cudaMalloc(&bv, hv.size() * 2);
        cudaMalloc(&bdec, hdec.size() * 2);
        cudaMalloc(&bbet, hbet.size() * 2);
        cudaMalloc(&bo, (size_t)max_Tb * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds0, st_bytes); cudaMalloc(&ds, st_bytes);
        cudaMemcpy(bq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bdec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(bbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds0, hssm0.data(), st_bytes, cudaMemcpyHostToDevice);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int bench_Ts[] = {256, 512, 1024, 2048, 4096};
        for (int Tb : bench_Ts) {
            const int iters = (Tb <= 512) ? 20 : ((Tb <= 1024) ? 10 : 5);
            auto time_loop = [&](auto&& fn) -> float {
                cudaMemcpy(ds, ds0, st_bytes, cudaMemcpyDeviceToDevice);
                fn();
                cudaMemcpy(ds, ds0, st_bytes, cudaMemcpyDeviceToDevice);
                cudaDeviceSynchronize();
                cudaEventRecord(e0);
                for (int it = 0; it < iters; ++it) fn();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                return ms / (float)iters;
            };
            const float ms_rec = time_loop([&]() {
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds, bo,
                                  Tb, H, dk, dv, hh, decay_lb, nullptr, nullptr, false, false);
            });
            const float ms_leg = time_loop([&]() {
                nc_gdp_wy_prefill_legacy(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet,
                                         dA, ddt, ds, bo, Tb, H, decay_lb, nullptr, false, false);
            });
            const float ms_new = time_loop([&]() {
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet,
                                  dA, ddt, ds, bo, Tb, H, decay_lb, nullptr, false, false);
            });
            std::printf("[BENCH] GDP Prefill (T=%4d, H=%d): rec=%.3fms legacy=%.3fms new=%.3fms (vs_rec=%.2fx vs_leg=%.2fx)\n",
                        Tb, H, ms_rec, ms_leg, ms_new, ms_rec / (ms_new + 1e-6f), ms_leg / (ms_new + 1e-6f));
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        cudaFree(dA); cudaFree(ddt); cudaFree(ds0); cudaFree(ds);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

// ============================================================================
// TQ2_T (GGUF type 144) + Prism Hadamard-128 Unit Tests (Synthetic & Real Gyro)
// ============================================================================
static void dense_hadamard_128_ref(const float* in, float* out, int n, const float* signs) {
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int base = 0; base < n; base += 128) {
        double tmp[128];
        for (int c = 0; c < 128; ++c) {
            tmp[c] = (double)in[base + c] * (signs ? (double)signs[base + c] : 1.0);
        }
        for (int r = 0; r < 128; ++r) {
            double acc = 0.0;
            for (int c = 0; c < 128; ++c) {
                uint32_t p = (uint32_t)(r & c);
                p ^= p >> 4;
                p ^= p >> 2;
                p ^= p >> 1;
                acc += (p & 1u) ? -tmp[c] : tmp[c];
            }
            out[base + r] = (float)(acc * inv_sqrt128);
        }
    }
}

static float clamped_relu2_ref(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_to_f32(f32_to_bf16(c));
    return (c > 0.0f) ? bf16_to_f32(f32_to_bf16(c * c)) : 0.0f;
}

static void tq2_t_expert_scalar_ref(const uint8_t* w1_raw, const uint8_t* w2_raw,
                                    const float* x_all, const float* weights,
                                    int T, int L, int I, float clamp_scale,
                                    bool had_w1, const float* s1,
                                    bool had_w2, const float* s2,
                                    std::vector<float>& out_ref) {
    const size_t rb1 = nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
    const size_t rb2 = nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
    std::vector<float> w1_f32((size_t)I * L);
    std::vector<float> w2_f32((size_t)L * I);
    for (int r = 0; r < I; ++r) {
        nc_dq::dequant_row_f32(NcQuantType::TQ2_T, w1_raw + (size_t)r * rb1, w1_f32.data() + (size_t)r * L, L);
    }
    for (int r = 0; r < L; ++r) {
        nc_dq::dequant_row_f32(NcQuantType::TQ2_T, w2_raw + (size_t)r * rb2, w2_f32.data() + (size_t)r * I, I);
    }

    out_ref.assign((size_t)T * L, 0.0f);
    std::vector<float> x_rot(L), h(I), h_rot(I);
    for (int t = 0; t < T; ++t) {
        const float* xt = x_all + (size_t)t * L;
        if (had_w1) dense_hadamard_128_ref(xt, x_rot.data(), L, s1);
        else std::memcpy(x_rot.data(), xt, (size_t)L * sizeof(float));

        for (int r = 0; r < I; ++r) {
            const float* wr = w1_f32.data() + (size_t)r * L;
            double acc = 0.0;
            for (int c = 0; c < L; ++c) acc += (double)wr[c] * (double)x_rot[c];
            h[r] = clamped_relu2_ref((float)acc, clamp_scale);
        }

        if (had_w2) dense_hadamard_128_ref(h.data(), h_rot.data(), I, s2);
        else std::memcpy(h_rot.data(), h.data(), (size_t)I * sizeof(float));

        for (int r = 0; r < L; ++r) {
            const float* wr = w2_f32.data() + (size_t)r * I;
            double acc = 0.0;
            for (int c = 0; c < I; ++c) acc += (double)wr[c] * (double)h_rot[c];
            out_ref[(size_t)t * L + r] = (float)(acc * (double)weights[t]);
        }
    }
}

struct ParityStats {
    double cos_sim      = 0.0;
    double rel_l2       = 0.0;
    double max_rel_peak = 0.0; // max_i |got_i - ref_i| / (max_j |ref_j| + 1e-12)
};

static ParityStats compute_parity_stats(const float* got, const float* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
        const double d = std::abs(g - r);
        diff2 += d * d;
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::abs(r));
    }
    ParityStats ps;
    ps.cos_sim      = dot / (std::sqrt(ng * nr) + 1e-12);
    ps.rel_l2       = std::sqrt(diff2) / (std::sqrt(nr) + 1e-12);
    ps.max_rel_peak = max_abs / (max_ref + 1e-12);
    return ps;
}

static uint16_t f32_to_fp16_simple(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | man);
}

static void fill_valid_tq2_t(uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const int nblk = K / 128;
    std::uniform_real_distribution<float> sd(0.015f, 0.045f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblk; ++b) {
            uint8_t* blk = dst + ((size_t)r * nblk + b) * 34u;
            uint16_t dh = f32_to_fp16_simple(sd(rng));
            std::memcpy(blk, &dh, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t)(rng() & 0xFFu);
        }
    }
}

static bool write_mini_gguf_file(const std::string& path, uint32_t up_gt, uint32_t dn_gt,
                                 int had_mode /*0=none, 1=explicit, 2=identity*/, bool as_mtp_only,
                                 int L_m = 256, int I_m = 256, int E_m = 2, int E_used = 1,
                                 uint32_t weight_seed = 0,
                                 std::vector<uint8_t>* out_dn_bytes = nullptr,
                                 const std::vector<uint8_t>* override_dn_bytes = nullptr) {
    const int H = 128, V = 32, R_m = 3;
    const int HD = 256;  // the attention kernels are written for 256-wide heads; a smaller one reads unset memory
    const int HDI = 128; // the indexer kernels assume 128
    struct TSpec { std::string name; std::vector<uint64_t> dims; uint32_t gt; size_t nbytes; };
    std::vector<TSpec> ts;
    auto add_t = [&](const std::string& n, std::vector<uint64_t> d, uint32_t gt) {
        NcQuantType qt = NcQuantType::UNKNOWN;
        nc_qtype_from_gguf(gt, qt);
        uint64_t rows = 1;
        for (size_t k = 1; k < d.size(); ++k) rows *= d[k];
        size_t nb = (size_t)rows * nc_qtype_row_bytes(qt, (int64_t)d[0]);
        ts.push_back({n, std::move(d), gt, nb});
    };
    if (as_mtp_only) {
        add_t("mtp_layers.0.nextn.eh_proj.weight", {2 * (uint64_t)H, (uint64_t)H}, 0);
    } else {
        add_t("token_embd.weight", {(uint64_t)H, (uint64_t)V}, 0);
        add_t("hc_head_read.weight", {(uint64_t)R_m}, 0);
        add_t("output_norm.weight", {(uint64_t)H}, 0);
        add_t("output.weight", {(uint64_t)H, (uint64_t)V}, 0);
        add_t("blk.0.attn_norm.weight", {(uint64_t)H}, 0);
        add_t("blk.0.hc_attn_read.weight", {(uint64_t)R_m}, 0);
        add_t("blk.0.hc_attn_write.weight", {(uint64_t)R_m}, 0);
        add_t("blk.0.hc_attn_mix.weight", {(uint64_t)R_m, (uint64_t)R_m}, 0);
        add_t("blk.0.attn_q.weight", {(uint64_t)H, (uint64_t)HD}, 0);
        add_t("blk.0.attn_k.weight", {(uint64_t)H, (uint64_t)HD}, 0);
        add_t("blk.0.attn_v.weight", {(uint64_t)H, (uint64_t)HD}, 0);
        add_t("blk.0.attn_output.weight", {(uint64_t)HD, (uint64_t)H}, 0);
        add_t("blk.0.indexer.q_norm.weight", {(uint64_t)H}, 0);
        add_t("blk.0.indexer.q_norm.bias", {(uint64_t)H}, 0);
        add_t("blk.0.indexer.attn_q_b.weight", {(uint64_t)H, (uint64_t)HDI}, 0);
        add_t("blk.0.indexer.attn_k.weight", {(uint64_t)H, (uint64_t)HDI}, 0);
        add_t("blk.0.indexer.proj.weight", {(uint64_t)H, 1}, 0);
        add_t("blk.0.indexer.k_norm.weight", {(uint64_t)HDI}, 0);
        add_t("blk.0.indexer.k_norm.bias", {(uint64_t)HDI}, 0);
        add_t("blk.0.ffn_norm.weight", {(uint64_t)H}, 0);
        add_t("blk.0.hc_ffn_read.weight", {(uint64_t)R_m}, 0);
        add_t("blk.0.hc_ffn_write.weight", {(uint64_t)R_m}, 0);
        add_t("blk.0.hc_ffn_mix.weight", {(uint64_t)R_m, (uint64_t)R_m}, 0);
        add_t("blk.0.hc_moe_read.weight", {(uint64_t)R_m}, 0);
        add_t("blk.0.ffn_pre_exp_norm.weight", {(uint64_t)H}, 0);
        add_t("blk.0.ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E_m}, 0);
        add_t("blk.0.exp_probs_b.bias", {(uint64_t)E_m}, 0);
        add_t("blk.0.ffn_latent_down.weight", {(uint64_t)H, (uint64_t)L_m}, 0);
        add_t("blk.0.ffn_routed_norm.weight", {(uint64_t)L_m}, 0);
        add_t("blk.0.ffn_latent_up.weight", {(uint64_t)L_m, (uint64_t)H}, 0);
        add_t("blk.0.ffn_up_shexp.weight", {(uint64_t)H, (uint64_t)I_m}, 0);
        add_t("blk.0.ffn_down_shexp.weight", {(uint64_t)I_m, (uint64_t)H}, 0);
        add_t("blk.0.ffn_up_exps.weight", {(uint64_t)L_m, (uint64_t)I_m, (uint64_t)E_m}, up_gt);
        add_t("blk.0.ffn_down_exps.weight", {(uint64_t)I_m, (uint64_t)L_m, (uint64_t)E_m}, dn_gt);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto wr_i32 = [&](int32_t v)  { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_str = [&](const std::string& s) { wr_u64(s.size()); ofs.write(s.data(), (std::streamsize)s.size()); };
    const uint64_t had_kvs = (had_mode == 1) ? 8ULL : ((had_mode == 2) ? 6ULL : 0ULL);
    const uint64_t n_kv = as_mtp_only ? (had_mode != 0 ? 2ULL : 1ULL) : (17ULL + had_kvs);
    ofs.write("GGUF", 4);
    wr_u32(3);
    wr_u64(ts.size());
    wr_u64(n_kv);

    std::mt19937 rng(weight_seed != 0 ? weight_seed : 1u);
    if (as_mtp_only) {
        wr_str("general.architecture"); wr_u32(8); wr_str("nemochonk");
        if (had_mode != 0) { wr_str("prism.hadamard.version"); wr_u32(4); wr_u32(1); }
    } else {
        wr_str("general.architecture"); wr_u32(8); wr_str("nemochonk");
        wr_str("nemochonk.block_count"); wr_u32(4); wr_u32(1);
        wr_str("nemochonk.embedding_length"); wr_u32(4); wr_u32(H);
        wr_str("nemochonk.vocab_size"); wr_u32(4); wr_u32(V);
        wr_str("nemochonk.feed_forward_length"); wr_u32(9); wr_u32(5); wr_u64(1); wr_i32(0);
        wr_str("nemochonk.attention.head_count"); wr_u32(4); wr_u32(1);
        wr_str("nemochonk.attention.head_count_kv"); wr_u32(9); wr_u32(5); wr_u64(1); wr_i32(1);
        wr_str("nemochonk.attention.key_length"); wr_u32(4); wr_u32(HD);
        wr_str("nemochonk.attention.value_length"); wr_u32(4); wr_u32(HD);
        wr_str("nemochonk.attention.indexer.head_count"); wr_u32(4); wr_u32(1);
        wr_str("nemochonk.attention.indexer.key_length"); wr_u32(4); wr_u32(HDI);
        wr_str("nemochonk.attention.indexer.top_k"); wr_u32(4); wr_u32(16);
        wr_str("nemochonk.hyper_connection.count"); wr_u32(4); wr_u32(R_m);
        wr_str("nemochonk.expert_count"); wr_u32(4); wr_u32(E_m);
        wr_str("nemochonk.expert_used_count"); wr_u32(4); wr_u32(E_used);
        wr_str("nemochonk.expert_feed_forward_length"); wr_u32(9); wr_u32(5); wr_u64(1); wr_i32(I_m);
        wr_str("nemochonk.moe_latent_size"); wr_u32(4); wr_u32(L_m);
        if (had_mode != 0) {
            wr_str("prism.hadamard.version"); wr_u32(4); wr_u32(1);
            wr_str("prism.hadamard.block_size"); wr_u32(4); wr_u32(128);
            wr_str("prism.hadamard.transform"); wr_u32(8); wr_str("normalized-sylvester-walsh-hadamard");
            wr_str("prism.hadamard.axis"); wr_u32(8); wr_str("input-last-dimension");
            wr_str("prism.hadamard.sign_mode"); wr_u32(8); wr_str(had_mode == 1 ? "explicit" : "identity");
            if (had_mode == 1) {
                wr_str("prism.hadamard.sign_widths"); wr_u32(9); wr_u32(5); wr_u64(1); wr_i32(L_m);
                std::vector<int8_t> sv_l((size_t)L_m, 1);
                if (weight_seed != 0) {
                    for (auto& s : sv_l) s = (rng() & 1u) ? (int8_t)1 : (int8_t)-1;
                }
                wr_str("prism.hadamard.sign_values"); wr_u32(9); wr_u32(1); wr_u64(sv_l.size());
                ofs.write(reinterpret_cast<const char*>(sv_l.data()), (std::streamsize)sv_l.size());
            }
            wr_str("prism.hadamard.weight_names"); wr_u32(9); wr_u32(8); wr_u64(2);
            wr_str("blk.0.ffn_up_exps.weight");
            wr_str("blk.0.ffn_down_exps.weight");
        }
    }

    uint64_t rel = 0;
    for (const auto& t : ts) {
        wr_str(t.name);
        wr_u32((uint32_t)t.dims.size());
        for (uint64_t d : t.dims) wr_u64(d);
        wr_u32(t.gt);
        wr_u64(rel);
        rel = (rel + t.nbytes + 31u) & ~uint64_t(31);
    }
    const size_t pos = (size_t)ofs.tellp();
    const size_t pad = (32u - (pos & 31u)) & 31u;
    for (size_t i = 0; i < pad; ++i) ofs.put('\0');

    std::vector<uint8_t> data((size_t)rel, 0);
    if (weight_seed != 0) {
        uint64_t off = 0;
        for (const auto& t : ts) {
            uint8_t* dst = data.data() + off;
            if (t.gt == 0) {
                const size_t n = t.nbytes / sizeof(float);
                float* fdst = reinterpret_cast<float*>(dst);
                if (t.name.find("norm.weight") != std::string::npos) {
                    std::fill(fdst, fdst + n, 1.0f);
                } else if (t.name.find("norm.bias") != std::string::npos) {
                    std::fill(fdst, fdst + n, 0.0f);
                } else if (t.name.find("hc_") != std::string::npos && t.name.find("_mix.weight") != std::string::npos) {
                    std::uniform_real_distribution<float> ud(-0.05f, 0.05f);
                    for (int r = 0; r < R_m; ++r) {
                        for (int c = 0; c < R_m; ++c) {
                            fdst[(size_t)r * (size_t)R_m + (size_t)c] = (r == c ? 1.0f : 0.0f) + ud(rng);
                        }
                    }
                } else if (t.name == "blk.0.hc_ffn_write.weight") {
                    std::fill(fdst, fdst + n, 1.0f);
                } else if (t.name.find("hc_") != std::string::npos) {
                    std::fill(fdst, fdst + n, 0.5f);
                } else {
                    float lim = 0.04f;
                    if (t.name == "token_embd.weight" || t.name == "output.weight") lim = 0.25f;
                    else if (t.name == "blk.0.ffn_gate_inp.weight" || t.name == "blk.0.ffn_latent_up.weight") lim = 0.35f;
                    else if (t.name == "blk.0.ffn_latent_down.weight") lim = 0.15f;
                    else if (t.name == "blk.0.exp_probs_b.bias") lim = 0.05f;
                    std::uniform_real_distribution<float> ud(-lim, lim);
                    for (size_t i = 0; i < n; ++i) fdst[i] = ud(rng);
                }
            } else {
                NcQuantType qt = NcQuantType::UNKNOWN;
                if (nc_qtype_from_gguf(t.gt, qt) && nc_qtype_is_tq(qt)) {
                    uint64_t rows = 1;
                    for (size_t k = 1; k < t.dims.size(); ++k) rows *= t.dims[k];
                    if ((t.dims[0] % 128u) == 0u) {
                        fill_valid_tq(dst, qt, (int)rows, (int)t.dims[0], rng);
                    }
                }
            }
            if (t.name == "blk.0.ffn_down_exps.weight") {
                if (override_dn_bytes != nullptr) {
                    std::memset(dst, 0, t.nbytes);
                    const size_t ncpy = std::min(t.nbytes, override_dn_bytes->size());
                    if (ncpy > 0) std::memcpy(dst, override_dn_bytes->data(), ncpy);
                }
                if (out_dn_bytes != nullptr) {
                    out_dn_bytes->assign(dst, dst + t.nbytes);
                }
            }
            off = (off + t.nbytes + 31u) & ~uint64_t(31);
        }
    }
    if (!data.empty()) ofs.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    return (bool)ofs;
}

static bool test_tq2_t_gguf_and_hadamard_meta() {
    bool ok = true;
    NcQuantType qt = NcQuantType::UNKNOWN;
    ok &= nc_qtype_from_gguf(144, qt) && qt == NcQuantType::TQ2_T;
    ok &= (std::strcmp(nc_qtype_name(NcQuantType::TQ2_T), "TQ2_T") == 0);
    ok &= (nc_qtype_block_elems(NcQuantType::TQ2_T) == 128);
    ok &= (nc_qtype_block_bytes(NcQuantType::TQ2_T) == 34);
    ok &= (nc_qtype_row_bytes(NcQuantType::TQ2_T, 768) == 204);
    ok &= (nc_qtype_row_bytes(NcQuantType::TQ2_T, 4096) == 1088);
    ok &= !nc_qtype_is_kquant(NcQuantType::TQ2_T);
    ok &= nc_qtype_is_tq(NcQuantType::TQ2_T);
    // dequant_row_f32 must reject non-multiple-of-128 widths for TQ2_T
    {
        uint8_t dummy[34] = {};
        float dout[128] = {};
        ok &= !nc_dq::dequant_row_f32(NcQuantType::TQ2_T, dummy, dout, 100);
        ok &= !nc_dq::dequant_row_f32(NcQuantType::TQ2_T, dummy, dout, -128);
    }

    // Build a minimal valid NcConfig with MoE blocks 3, 4, 5 (and dense block 0)
    NcConfig cfg;
    cfg.expert_latent_dim = 768;
    cfg.expert_hidden_dim = 4096;
    cfg.gguf_mtp_block = -1;
    cfg.blocks.resize(6);
    for (int b = 0; b < 6; ++b) {
        cfg.blocks[(size_t)b].block_idx = b;
        cfg.blocks[(size_t)b].ffn = (b >= 3) ? FfnKind::MOE : FfnKind::DENSE;
    }

    // Write a minimal GGUF v3 file with 4864-element prism.hadamard.sign_values (> 4096!) and verify NcGgufDir retains it
    const auto nonce = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmp_path = (std::filesystem::temp_directory_path() /
                           ("nc_test_tq2t_hadamard_" + std::to_string(nonce) + ".gguf")).string();
    std::mt19937 rng(4242);
    std::vector<int8_t> signs_all(768 + 4096);
    for (auto& s : signs_all) s = (rng() & 1u) ? (int8_t)1 : (int8_t)-1;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto wr_str = [&](const std::string& s) { wr_u64(s.size()); ofs.write(s.data(), (std::streamsize)s.size()); };
        ofs.write("GGUF", 4);
        wr_u32(3); // version 3
        wr_u64(0); // 0 tensors
        wr_u64(8); // 8 kv entries
        // 1. version = 1 (u32)
        wr_str("prism.hadamard.version"); wr_u32(4); wr_u32(1);
        // 2. block_size = 128 (u32)
        wr_str("prism.hadamard.block_size"); wr_u32(4); wr_u32(128);
        // 3. transform
        wr_str("prism.hadamard.transform"); wr_u32(8); wr_str("normalized-sylvester-walsh-hadamard");
        // 4. axis
        wr_str("prism.hadamard.axis"); wr_u32(8); wr_str("input-last-dimension");
        // 5. sign_mode
        wr_str("prism.hadamard.sign_mode"); wr_u32(8); wr_str("explicit");
        // 6. sign_widths = [768, 4096] (array of i32)
        wr_str("prism.hadamard.sign_widths"); wr_u32(9); wr_u32(5); wr_u64(2);
        int32_t sw[2] = {768, 4096};
        ofs.write(reinterpret_cast<const char*>(sw), sizeof(sw));
        // 7. sign_values = 4864 x int8
        wr_str("prism.hadamard.sign_values"); wr_u32(9); wr_u32(1); wr_u64(signs_all.size());
        ofs.write(reinterpret_cast<const char*>(signs_all.data()), (std::streamsize)signs_all.size());
        // 8. weight_names: blk.3 up+down, blk.4 down only (blk.5 unlisted -> unrotated!)
        const std::vector<std::string> wn = {
            "blk.3.ffn_up_exps.weight",
            "blk.3.ffn_down_exps.weight",
            "blk.4.ffn_down_exps.weight"
        };
        wr_str("prism.hadamard.weight_names"); wr_u32(9); wr_u32(8); wr_u64(wn.size());
        for (const auto& s : wn) wr_str(s);
        // Pad to GGUF default 32-byte data alignment
        const size_t pos = (size_t)ofs.tellp();
        const size_t pad = (32u - (pos & 31u)) & 31u;
        for (size_t i = 0; i < pad; ++i) ofs.put('\0');
    }

    NcGgufDir dir;
    std::string err;
    ok &= dir.open(tmp_path, err);
    if (ok) {
        const auto* sv = dir.get_meta("prism.hadamard.sign_values");
        ok &= (sv != nullptr && sv->arr_i64.size() == 4864);
        NcHadamardSpec hs;
        ok &= parse_nc_hadamard_from_gguf(dir, cfg, hs, err);
        ok &= hs.active && hs.block_size == 128 && hs.explicit_signs;
        ok &= hs.has_w1(3) && hs.has_w2(3);
        ok &= !hs.has_w1(4) && hs.has_w2(4);
        ok &= !hs.has_w1(5) && !hs.has_w2(5);
        const float* s768 = hs.signs_for(768);
        const float* s4096 = hs.signs_for(4096);
        ok &= (s768 != nullptr && s4096 != nullptr);
        if (s768 && s4096) {
            for (int i = 0; i < 768; ++i) ok &= (s768[i] == (float)signs_all[(size_t)i]);
            for (int i = 0; i < 4096; ++i) ok &= (s4096[i] == (float)signs_all[(size_t)(768 + i)]);
        }

        // Negative validation tests: every malformed/unknown value must fail with a clear error message
        auto expect_fail = [&](std::unordered_map<std::string, GgufMetaVal> m) -> bool {
            NcHadamardSpec bad_hs;
            std::string berr;
            bool r = parse_nc_hadamard_from_meta(m, cfg, bad_hs, berr);
            return !r && !berr.empty();
        };
        const auto base_meta = dir.meta();
        { auto m = base_meta; m["prism.hadamard.version"].u64 = 2; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.block_size"].u64 = 64; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.transform"].str = "walsh-unknown"; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.axis"].str = "output-dimension"; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.sign_mode"].str = "random"; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.weight_names"].arr_str.push_back("blk.0.ffn_up.weight"); ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.weight_names"].arr_str.push_back("blk.3.ffn_gate_exps.weight"); ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.weight_names"].arr_str.push_back("blk.3.ffn_up_exps.weight"); ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.sign_values"].arr_i64[10] = 0; ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.sign_values"].arr_i64.pop_back(); ok &= expect_fail(m); }
        { auto m = base_meta; m["prism.hadamard.sign_widths"].arr_i64 = {768}; m["prism.hadamard.sign_values"].arr_i64.resize(768); ok &= expect_fail(m); }
        {
            auto m = base_meta;
            GgufMetaVal inv; inv.type = 9; inv.elem_type = 8; inv.arr_str = {"token_embd.weight"};
            m["prism.hadamard.inverse_weight_names"] = inv;
            ok &= expect_fail(m);
        }
        // Unknown extra prism.hadamard.* key must fail loudly
        {
            auto m = base_meta;
            GgufMetaVal extra; extra.type = 8; extra.str = "perm";
            m["prism.hadamard.permutation"] = extra;
            ok &= expect_fail(m);
        }
        // uint64 (elem_type=10) sign_values wrapping UINT64_MAX -> -1 must fail
        {
            auto m = base_meta;
            m["prism.hadamard.sign_values"].elem_type = 10;
            ok &= expect_fail(m);
        }
        // identity mode with wrong-typed / non-empty sign_widths or sign_values must fail
        {
            auto m = base_meta;
            m["prism.hadamard.sign_mode"].str = "identity";
            m.erase("prism.hadamard.sign_values");
            GgufMetaVal bad_sw; bad_sw.type = 8; bad_sw.str = "768";
            m["prism.hadamard.sign_widths"] = bad_sw;
            ok &= expect_fail(m);
        }
        {
            auto m = base_meta;
            m["prism.hadamard.sign_mode"].str = "identity";
            m.erase("prism.hadamard.sign_widths");
            GgufMetaVal bad_sv; bad_sv.type = 9; bad_sv.elem_type = 8; bad_sv.arr_str = {"bad"};
            m["prism.hadamard.sign_values"] = bad_sv;
            ok &= expect_fail(m);
        }
        // Valid identity mode
        {
            auto m = base_meta;
            m["prism.hadamard.sign_mode"].str = "identity";
            m.erase("prism.hadamard.sign_widths");
            m.erase("prism.hadamard.sign_values");
            NcHadamardSpec id_hs;
            std::string ierr;
            ok &= parse_nc_hadamard_from_meta(m, cfg, id_hs, ierr);
            ok &= id_hs.active && !id_hs.explicit_signs && id_hs.signs_for(768) == nullptr;
        }
    }
    dir.close();
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    std::printf("[%s] TQ2_T GGUF type 144 + prism.hadamard.* (4864 signs + 16 negative checks): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : err.c_str());
    return ok;
}

static bool run_tq2_t_expert_parity_case(const char* label,
                                         const uint8_t* w1_raw, const uint8_t* w2_raw,
                                         int L, int I, int T,
                                         bool had_w1, const float* h_s1,
                                         bool had_w2, const float* h_s2,
                                         uint32_t seed,
                                         bool check_unrot_divergence) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (int i = 0; i < T * L; ++i) {
        h_lat_bf16[i] = f32_to_bf16(nd(rng));
        h_lat_f32[i]  = bf16_to_f32(h_lat_bf16[i]);
    }
    std::vector<int32_t> tok_ids(T);
    std::vector<float> weights(T);
    for (int t = 0; t < T; ++t) {
        tok_ids[t] = t;
        weights[t] = 0.65f + 0.12f * t;
    }

    // 1. Scalar FP32 reference (dequantize type 144, exact dense Hadamard, ClampedReLU2(16))
    std::vector<float> ref_out;
    tq2_t_expert_scalar_ref(w1_raw, w2_raw, h_lat_f32.data(), weights.data(),
                            T, L, I, 16.0f, had_w1, h_s1, had_w2, h_s2, ref_out);

    // 2. CPU AVX2 cold-expert path (CpuMxfp4Pool::run_groups; chunk into <= 8 tokens per CpuExpertGroup)
    std::vector<CpuExpertGroup> cpu_grps;
    for (int off = 0; off < T; off += 8) {
        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::TQ2_T;
        cg.w1_qtype = NcQuantType::TQ2_T;
        cg.w2_qtype = NcQuantType::TQ2_T;
        cg.w1_packed = w1_raw;
        cg.w2_packed = w2_raw;
        cg.count = std::min(8, T - off);
        cg.had_w1 = had_w1;
        cg.had_w2 = had_w2;
        cg.had_w1_signs = h_s1;
        cg.had_w2_signs = h_s2;
        for (int j = 0; j < cg.count; ++j) {
            cg.token_idx[j] = tok_ids[off + j];
            cg.weight[j]    = weights[off + j];
        }
        cpu_grps.push_back(cg);
    }
    std::vector<float> cpu_out((size_t)T * L, 0.0f);
    CpuMxfp4Pool pool(4);
    pool.run_groups(cpu_grps.data(), (int)cpu_grps.size(), h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    // 3. CUDA GPU paths: Batched (T=1 decode and T tasks) + Grouped (T tokens)
    const size_t w1b = (size_t)I * nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
    const size_t w2b = (size_t)L * nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
    uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
    __nv_bfloat16* d_lat = nullptr;
    float *d_acc = nullptr, *d_wt = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
    int32_t* d_tok = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;

    cudaError_t ce = cudaSuccess;
    auto ck = [&](cudaError_t e) -> bool { if (e != cudaSuccess) { ce = e; return false; } return true; };
    bool gpu_ok = true;
    gpu_ok = gpu_ok && ck(cudaMalloc(&dw1, w1b)) && ck(cudaMalloc(&dw2, w2b));
    gpu_ok = gpu_ok && ck(cudaMemcpy(dw1, w1_raw, w1b, cudaMemcpyHostToDevice))
                    && ck(cudaMemcpy(dw2, w2_raw, w2b, cudaMemcpyHostToDevice));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_lat, (size_t)T * L * 2))
                    && ck(cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_acc, (size_t)T * L * 4));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L)));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L)));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I)));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_tok, (size_t)T * 4)) && ck(cudaMalloc(&d_wt, (size_t)T * 4));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_grp, sizeof(GpuExpertGroup)));
    gpu_ok = gpu_ok && ck(cudaMalloc(&d_p1, (size_t)T * sizeof(void*))) && ck(cudaMalloc(&d_p2, (size_t)T * sizeof(void*)));
    if (gpu_ok && h_s1) gpu_ok = ck(cudaMalloc(&d_s1, (size_t)L * 4)) && ck(cudaMemcpy(d_s1, h_s1, (size_t)L * 4, cudaMemcpyHostToDevice));
    if (gpu_ok && h_s2) gpu_ok = ck(cudaMalloc(&d_s2, (size_t)I * 4)) && ck(cudaMemcpy(d_s2, h_s2, (size_t)I * 4, cudaMemcpyHostToDevice));
    gpu_ok = gpu_ok && ck(cudaMemcpy(d_tok, tok_ids.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                    && ck(cudaMemcpy(d_wt, weights.data(), (size_t)T * 4, cudaMemcpyHostToDevice));

    std::vector<float> gpu_grp((size_t)T * L, 0.0f);
    std::vector<float> gpu_bat((size_t)T * L, 0.0f);
    std::vector<float> gpu_bat1((size_t)L, 0.0f);
    bool rot_check_ok = true;

    if (gpu_ok) {
        // 3a. CUDA Grouped (T tokens)
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        gpu_ok = ck(cudaMemset(d_acc, 0, (size_t)T * L * 4))
              && ck(cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice));
        if (gpu_ok) {
            nc_tq_experts_gpu_grouped(d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                      L, I, 16.0f, had_w1, d_s1, had_w2, d_s2, nullptr);
            gpu_ok = ck(cudaDeviceSynchronize())
                  && ck(cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost));
        }

        // 3b. CUDA Batched (T tasks)
        std::vector<const uint8_t*> p1v(T, dw1), p2v(T, dw2);
        gpu_ok = gpu_ok && ck(cudaMemset(d_acc, 0, (size_t)T * L * 4))
                        && ck(cudaMemcpy(d_p1, p1v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice))
                        && ck(cudaMemcpy(d_p2, p2v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice));
        if (gpu_ok) {
            nc_tq_experts_gpu_batched(d_lat, T, d_p1, d_p2, d_tok, d_wt,
                                      d_lat_q8, d_inter_q8, d_acc,
                                      T, L, I, 16.0f, had_w1, d_s1, had_w2, d_s2, nullptr);
            gpu_ok = ck(cudaDeviceSynchronize())
                  && ck(cudaMemcpy(gpu_bat.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost));
        }

        // 3c. Explicit single-token decode batched launch (n_tasks = 1, tok 0)
        gpu_ok = gpu_ok && ck(cudaMemset(d_acc, 0, (size_t)L * 4));
        if (gpu_ok) {
            nc_tq_experts_gpu_batched(d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_lat_q8, d_inter_q8, d_acc,
                                      1, L, I, 16.0f, had_w1, d_s1, had_w2, d_s2, nullptr);
            gpu_ok = ck(cudaDeviceSynchronize())
                  && ck(cudaMemcpy(gpu_bat1.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost));
        }

        // Optional rotation sensitivity check: running without rotation on rotated weights must diverge sharply
        if (gpu_ok && check_unrot_divergence && (had_w1 || had_w2)) {
            gpu_ok = ck(cudaMemset(d_acc, 0, (size_t)T * L * 4));
            if (gpu_ok) {
                nc_tq_experts_gpu_batched(d_lat, T, d_p1, d_p2, d_tok, d_wt,
                                          d_lat_q8, d_inter_q8, d_acc,
                                          T, L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
                std::vector<float> gpu_unrot((size_t)T * L);
                gpu_ok = ck(cudaDeviceSynchronize())
                      && ck(cudaMemcpy(gpu_unrot.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost));
                if (gpu_ok) {
                    ParityStats unrot_ps = compute_parity_stats(gpu_unrot.data(), ref_out.data(), ref_out.size());
                    rot_check_ok = (unrot_ps.cos_sim < 0.5);
                }
            }
        }
    }

    if (gpu_ok) ck(cudaGetLastError());
    if (dw1) cudaFree(dw1); if (dw2) cudaFree(dw2); if (d_lat) cudaFree(d_lat); if (d_acc) cudaFree(d_acc);
    if (d_lat_q8) cudaFree(d_lat_q8); if (d_glat_q8) cudaFree(d_glat_q8); if (d_inter_q8) cudaFree(d_inter_q8);
    if (d_tok) cudaFree(d_tok); if (d_wt) cudaFree(d_wt); if (d_grp) cudaFree(d_grp);
    if (d_p1) cudaFree(d_p1); if (d_p2) cudaFree(d_p2);
    if (d_s1) cudaFree(d_s1);
    if (d_s2) cudaFree(d_s2);

    ParityStats ps_cpu  = compute_parity_stats(cpu_out.data(), ref_out.data(), ref_out.size());
    ParityStats ps_bat  = compute_parity_stats(gpu_bat.data(), ref_out.data(), ref_out.size());
    ParityStats ps_grp  = compute_parity_stats(gpu_grp.data(), ref_out.data(), ref_out.size());
    ParityStats ps_bg   = compute_parity_stats(gpu_bat.data(), gpu_grp.data(), ref_out.size());
    ParityStats ps_b1   = compute_parity_stats(gpu_bat1.data(), gpu_bat.data(), (size_t)L);

    // Thresholds aligned with existing quant suites (test_kquant_cuda_and_cpu_parity: cos > 0.999;
    // GPU uses tq_lut_i8 0.85% RMS int8 codebook rounding, CPU uses exact 2^13 int16 state table).
    // Batched vs grouped: the grouped tensor-core kernel sums in another order, so single BF16 roundings may flip.
    const bool pass = gpu_ok && (ce == cudaSuccess) && rot_check_ok &&
                      (ps_cpu.cos_sim > 0.9995 && ps_cpu.rel_l2 < 0.03 && ps_cpu.max_rel_peak < 0.05) &&
                      (ps_bat.cos_sim > 0.999  && ps_bat.rel_l2 < 0.05 && ps_bat.max_rel_peak < 0.08) &&
                      (ps_grp.cos_sim > 0.999  && ps_grp.rel_l2 < 0.05 && ps_grp.max_rel_peak < 0.08) &&
                      (ps_bg.cos_sim  > 0.999999 && ps_bg.max_rel_peak < 3e-3) &&
                      (ps_b1.cos_sim  > 0.999999 && ps_b1.max_rel_peak < 1e-5);
    std::printf("[%s] %s | CPU(AVX2) cos=%.7f rel_l2=%.5f max_rel_peak=%.5f | CUDA_bat cos=%.7f rel_l2=%.5f max_rel_peak=%.5f | CUDA_grp cos=%.7f rel_l2=%.5f max_rel_peak=%.5f | bat_vs_grp=%.7f peak=%.2g t1=%.7f\n",
                pass ? "PASS/CHECK" : "FAIL", label,
                ps_cpu.cos_sim, ps_cpu.rel_l2, ps_cpu.max_rel_peak,
                ps_bat.cos_sim, ps_bat.rel_l2, ps_bat.max_rel_peak,
                ps_grp.cos_sim, ps_grp.rel_l2, ps_grp.max_rel_peak,
                ps_bg.cos_sim, ps_bg.max_rel_peak, ps_b1.cos_sim);
    return pass;
}

static bool test_tq2_t_synthetic_parity() {
    bool ok = true;
    // 1. CPU AVX2 vs CPU scalar row-dot bit-exactness (K=768 and K=4096, cnt=5)
    {
        std::mt19937 rng(9911);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        double max_diff = 0.0;
        for (int K : {768, 4096}) {
            const int cnt = 5;
            std::vector<uint8_t> row(nc_qtype_row_bytes(NcQuantType::TQ2_T, K));
            fill_valid_tq2_t(row.data(), 1, K, rng);
            std::vector<NcCpuActQ8_1> acts((size_t)cnt * (K / 32));
            const NcCpuActQ8_1* ptrs[5];
            std::vector<float> xf(K);
            for (int m = 0; m < cnt; ++m) {
                for (int i = 0; i < K; ++i) xf[i] = nd(rng);
                nc_quant_f32_to_q8_1_cpu(xf.data(), acts.data() + (size_t)m * (K / 32), K);
                ptrs[m] = acts.data() + (size_t)m * (K / 32);
            }
            float out_sc[5] = {}, out_avx[5] = {};
            nc_tq2_t_row_multi_tok_scalar(row.data(), ptrs, cnt, K, out_sc);
            nc_tq2_t_row_multi_tok_cpu(row.data(), ptrs, cnt, K, out_avx);
            for (int m = 0; m < cnt; ++m) max_diff = std::max(max_diff, (double)std::abs(out_sc[m] - out_avx[m]));
        }
        bool pass = (max_diff < 1e-5);
        std::printf("[%s] TQ2_T CPU %s vs scalar row-dot (K=768/4096, cnt=5): max_abs=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), max_diff);
        ok &= pass;
    }

    // 2. Full Nano-shape (L=768, I=4096, T=5) synthetic expert parity: rotated, unrotated, partial/identity
    const int L = 768, I = 4096, T = 5;
    std::mt19937 rng(20261220);
    std::vector<uint8_t> w1((size_t)I * nc_qtype_row_bytes(NcQuantType::TQ2_T, L));
    std::vector<uint8_t> w2((size_t)L * nc_qtype_row_bytes(NcQuantType::TQ2_T, I));
    fill_valid_tq2_t(w1.data(), I, L, rng);
    fill_valid_tq2_t(w2.data(), L, I, rng);
    std::vector<float> s1(L), s2(I);
    for (auto& v : s1) v = (rng() & 1u) ? 1.0f : -1.0f;
    for (auto& v : s2) v = (rng() & 1u) ? 1.0f : -1.0f;

    ok &= run_tq2_t_expert_parity_case("TQ2_T Synth (768->4096->768, had w1+w2 explicit)",
                                       w1.data(), w2.data(), L, I, T, true, s1.data(), true, s2.data(), 1001, true);
    ok &= run_tq2_t_expert_parity_case("TQ2_T Synth (768->4096->768, unrotated)",
                                       w1.data(), w2.data(), L, I, T, false, nullptr, false, nullptr, 1002, false);
    ok &= run_tq2_t_expert_parity_case("TQ2_T Synth (768->4096->768, had w2 identity)",
                                       w1.data(), w2.data(), L, I, T, false, nullptr, true, nullptr, 1003, true);
    ok &= run_tq2_t_expert_parity_case("TQ2_T Synth (768->4096->768, had w1 identity)",
                                       w1.data(), w2.data(), L, I, T, true, nullptr, false, nullptr, 1004, true);

    // 3. Non-direct-gather (L=1280 > 1024), partial k_tile (I=1152 % 1024 != 0), multi-iter grouped (T=10 > 8)
    {
        const int L2 = 1280, I2 = 1152, T2 = 10;
        std::vector<uint8_t> w1b((size_t)I2 * nc_qtype_row_bytes(NcQuantType::TQ2_T, L2));
        std::vector<uint8_t> w2b((size_t)L2 * nc_qtype_row_bytes(NcQuantType::TQ2_T, I2));
        fill_valid_tq2_t(w1b.data(), I2, L2, rng);
        fill_valid_tq2_t(w2b.data(), L2, I2, rng);
        std::vector<float> s1b(L2), s2b(I2);
        for (auto& v : s1b) v = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& v : s2b) v = (rng() & 1u) ? 1.0f : -1.0f;
        ok &= run_tq2_t_expert_parity_case("TQ2_T Synth (1280->1152->1280, T=10 gather+partial_ktile)",
                                           w1b.data(), w2b.data(), L2, I2, T2, true, s1b.data(), true, s2b.data(), 1005, true);
    }

    // 4. Heterogeneous CpuMxfp4Pool::run_groups (distinct had_w1_signs -> !tq_had_w1_uniform_, identity w1, unrotated TQ2_T, + Q4_K)
    {
        const int Lm = 768, Im = 1024, Tm = 4;
        std::vector<uint8_t> tw1((size_t)Im * nc_qtype_row_bytes(NcQuantType::TQ2_T, Lm));
        std::vector<uint8_t> tw2((size_t)Lm * nc_qtype_row_bytes(NcQuantType::TQ2_T, Im));
        std::vector<uint8_t> qw1((size_t)Im * nc_qtype_row_bytes(NcQuantType::Q4_K, Lm));
        std::vector<uint8_t> qw2((size_t)Lm * nc_qtype_row_bytes(NcQuantType::Q4_K, Im));
        fill_valid_tq2_t(tw1.data(), Im, Lm, rng);
        fill_valid_tq2_t(tw2.data(), Lm, Im, rng);
        fill_valid_kquant(NcQuantType::Q4_K, qw1.data(), Im, Lm, rng);
        fill_valid_kquant(NcQuantType::Q4_K, qw2.data(), Lm, Im, rng);
        std::vector<float> s1a(Lm), s1b(Lm), s2a(Im);
        for (auto& v : s1a) v = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& v : s1b) v = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& v : s2a) v = (rng() & 1u) ? 1.0f : -1.0f;

        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> x_all((size_t)Tm * Lm);
        for (auto& v : x_all) v = bf16_to_f32(f32_to_bf16(nd(rng)));

        CpuExpertGroup grps[5];
        auto init_tq = [&](CpuExpertGroup& g, int tok, float wt, bool hw1, const float* p1, bool hw2, const float* p2) {
            g.fmt = ExpertFmt::TQ2_T; g.w1_qtype = NcQuantType::TQ2_T; g.w2_qtype = NcQuantType::TQ2_T;
            g.w1_packed = tw1.data(); g.w2_packed = tw2.data();
            g.count = 1; g.token_idx[0] = tok; g.weight[0] = wt;
            g.had_w1 = hw1; g.had_w1_signs = p1; g.had_w2 = hw2; g.had_w2_signs = p2;
        };
        init_tq(grps[0], 0, 0.7f, true,  s1a.data(), true,  s2a.data());
        init_tq(grps[1], 1, 0.8f, true,  s1b.data(), false, nullptr);     // different sign ptr -> !tq_had_w1_uniform_
        grps[1].count = 2; grps[1].token_idx[1] = 2; grps[1].weight[1] = 0.45f; // multi-token cached_tq_grp across row tiles
        init_tq(grps[2], 2, 0.9f, true,  nullptr,    true,  nullptr);     // identity w1 + identity w2
        init_tq(grps[3], 3, 0.6f, false, nullptr,    false, nullptr);     // unrotated TQ2_T
        grps[4].fmt = ExpertFmt::KQUANT; grps[4].w1_qtype = NcQuantType::Q4_K; grps[4].w2_qtype = NcQuantType::Q4_K;
        grps[4].w1_packed = qw1.data(); grps[4].w2_packed = qw2.data();
        grps[4].count = 1; grps[4].token_idx[0] = 0; grps[4].weight[0] = 0.5f;

        std::vector<float> mix_out((size_t)Tm * Lm, 0.0f);
        std::vector<float> sep_out((size_t)Tm * Lm, 0.0f);
        CpuMxfp4Pool pool(4);
        pool.run_groups(grps, 5, x_all.data(), mix_out.data(), Tm, Lm, Im, 16.0f);
        for (int gi = 0; gi < 5; ++gi) {
            pool.run_groups(&grps[gi], 1, x_all.data(), sep_out.data(), Tm, Lm, Im, 16.0f);
        }
        ParityStats ps = compute_parity_stats(mix_out.data(), sep_out.data(), mix_out.size());
        bool pass = (ps.cos_sim > 0.999999 && ps.max_rel_peak < 1e-5);
        std::printf("[%s] TQ2_T CPU heterogeneous run_groups (distinct signs + identity + unrot + Q4_K): cos=%.7f max_rel_peak=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", ps.cos_sim, ps.max_rel_peak);
        ok &= pass;
    }

    // 5. Subnormal (1e-38f) and non-finite (NaN / +Inf / -Inf) guard in nc_tq_quant_bf16_to_act_img
    {
        const int K = 128;
        const size_t cb = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        // Row 0: subnormal 1e-38f; Row 1: single NaN at lane 7; Row 2: single +Inf at lane 3; Row 3: single -Inf at lane 19
        const int M = 4;
        std::vector<uint16_t> hx((size_t)M * K, f32_to_bf16(0.5f));
        for (int i = 0; i < K; ++i) hx[i] = f32_to_bf16(1e-38f);
        hx[1 * K + 7]  = 0x7FC0u; // quiet NaN
        hx[2 * K + 3]  = 0x7F80u; // +Inf
        hx[3 * K + 19] = 0xFF80u; // -Inf

        __nv_bfloat16* d_x = nullptr;
        uint8_t* d_img = nullptr;
        bool q_ok = (cudaMalloc(&d_x, hx.size() * 2) == cudaSuccess)
                 && (cudaMalloc(&d_img, (size_t)M * cb) == cudaSuccess)
                 && (cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        int bad = 0;
        for (int rot = 0; q_ok && rot < 2; ++rot) {
            nc_tq_quant_bf16_to_act_img(d_x, d_img, M, K, rot != 0, nullptr, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { q_ok = false; break; }
            std::vector<uint8_t> h_img((size_t)M * cb);
            if (cudaMemcpy(h_img.data(), d_img, h_img.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { q_ok = false; break; }
            // Check every block that saw subnormal or non-finite values flushed cleanly to q=0, d=0, s=0
            for (int r = 0; r < M; ++r) {
                const uint8_t* row = h_img.data() + (size_t)r * cb;
                const int8_t* q = reinterpret_cast<const int8_t*>(row);
                const float* d  = reinterpret_cast<const float*>(row + K);
                const float* s  = reinterpret_cast<const float*>(row + K + dsz);
                // When rot==1, FWHT mixes all 128 lanes so all 4 blocks must be zero; when rot==0, row 0 has all 4 blocks zero and rows 1..3 have block 0 zero
                const int n_chk_blks = (rot == 1 || r == 0) ? 4 : 1;
                for (int b = 0; b < n_chk_blks; ++b) {
                    if (d[b] != 0.0f || s[b] != 0.0f) bad++;
                    for (int l = 0; l < 32; ++l) if (q[b * 32 + l] != 0) bad++;
                }
                // Verify neighboring finite blocks remain finite and non-zero when rot==0 on rows 1..3
                if (rot == 0 && r >= 1) {
                    for (int b = 1; b < 4; ++b) {
                        if (!std::isfinite(d[b]) || !(d[b] > 0.0f) || !std::isfinite(s[b])) bad++;
                        bool any_nz = false;
                        for (int l = 0; l < 32; ++l) if (q[b * 32 + l] != 0) any_nz = true;
                        if (!any_nz) bad++;
                    }
                }
            }
        }
        if (d_x) cudaFree(d_x);
        if (d_img) cudaFree(d_img);
        const bool pass = q_ok && (bad == 0);
        std::printf("[%s] TQ2_T ActImg subnormal/NaN/Inf flush (unrot + had128): bad=%d\n",
                    pass ? "PASS/CHECK" : "FAIL", bad);
        ok &= pass;
    }

    // 6. End-to-end NcEngine::load validation on tiny synthetic 1-block GGUFs:
    //    (a) unrotated TQ2_T loads OK, (b) rotated explicit TQ2_T loads OK, (c) rotated identity TQ2_T loads OK,
    //    (d) non-128 TQ2_T dim rejected, (e) mixed (TQ2_T, Q4_K) rejected, (f) rotated Q4_K rejected, (g) external --mtp-gguf with prism.hadamard rejected
    {
        const auto nonce = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string p_unrot = (tmp_dir / ("nc_mini_tq_unrot_" + std::to_string(nonce) + ".gguf")).string();
        const std::string p_rot   = (tmp_dir / ("nc_mini_tq_rot_"   + std::to_string(nonce) + ".gguf")).string();
        const std::string p_id    = (tmp_dir / ("nc_mini_tq_id_"    + std::to_string(nonce) + ".gguf")).string();
        const std::string p_badl  = (tmp_dir / ("nc_mini_tq_badl_"  + std::to_string(nonce) + ".gguf")).string();
        const std::string p_mix   = (tmp_dir / ("nc_mini_tq_mix_"   + std::to_string(nonce) + ".gguf")).string();
        const std::string p_kqhad = (tmp_dir / ("nc_mini_kq_had_"   + std::to_string(nonce) + ".gguf")).string();
        const std::string p_mtp   = (tmp_dir / ("nc_mini_mtp_had_"  + std::to_string(nonce) + ".gguf")).string();

        bool ld_ok = write_mini_gguf_file(p_unrot, 144, 144, 0, false)
                  && write_mini_gguf_file(p_rot,   144, 144, 1, false)
                  && write_mini_gguf_file(p_id,    144, 144, 2, false)
                  && write_mini_gguf_file(p_badl,  144, 144, 0, false, 64, 256)
                  && write_mini_gguf_file(p_mix,   144, 12,  0, false)
                  && write_mini_gguf_file(p_kqhad, 12,  12,  1, false)
                  && write_mini_gguf_file(p_mtp,   144, 144, 1, true);

        auto try_load = [&](const std::string& mp, const std::string& mtp_p, std::string& lerr) -> bool {
            NcEngine eng;
            NcEngineOpts opts;
            opts.model_dir = mp;
            opts.mtp_dir = mtp_p;
            opts.load_mtp = !mtp_p.empty();
            opts.max_ctx = 64;
            opts.max_chunk = 8;
            opts.quiet = true;
            opts.expert_profile = "off";
            opts.cpu_threads = 2;
            const bool r = eng.load(opts, lerr);
            eng.unload();
            return r;
        };

        std::string e1, e2, e3, e4, e5, e6, e7;
        auto chk_case = [&](const char* lbl, bool cond, const std::string& ce) {
            if (!cond) {
                std::fprintf(stderr, "  [NcEngine::load FAIL] %s: %s\n", lbl, ce.c_str());
                ld_ok = false;
            }
        };
        if (ld_ok) {
            chk_case("unrot",   try_load(p_unrot, "", e1), e1);
            chk_case("rot",     try_load(p_rot,   "", e2), e2);
            chk_case("id",      try_load(p_id,    "", e3), e3);
            chk_case("badl",    !try_load(p_badl,  "", e4) && !e4.empty(), e4);
            chk_case("mix",     !try_load(p_mix,   "", e5) && !e5.empty(), e5);
            chk_case("kqhad",   !try_load(p_kqhad, "", e6) && !e6.empty(), e6);
            chk_case("mtp_had", !try_load(p_unrot, p_mtp, e7) && !e7.empty(), e7);
        }
        std::error_code ec;
        std::filesystem::remove(p_unrot, ec);
        std::filesystem::remove(p_rot,   ec);
        std::filesystem::remove(p_id,    ec);
        std::filesystem::remove(p_badl,  ec);
        std::filesystem::remove(p_mix,   ec);
        std::filesystem::remove(p_kqhad, ec);
        std::filesystem::remove(p_mtp,   ec);
        std::printf("[%s] TQ2_T NcEngine::load end-to-end (unrot + explicit + identity + 4 rejections): %s\n",
                    ld_ok ? "PASS/CHECK" : "FAIL", ld_ok ? "OK" : "FAIL");
        ok &= ld_ok;
    }
    return ok;
}

static bool test_gyro_s_engine_paths() {
    bool ok = true;
    const auto nonce = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const int L_m = 256, I_m = 256, E_m = 8, E_used = 2;
    const int T_prompt = 40, N_steps = 6;
    const uint64_t expected_prompt_lookups = (uint64_t)T_prompt * (uint64_t)E_used;
    const uint64_t expected_total_lookups  = (uint64_t)(T_prompt + N_steps) * (uint64_t)E_used;

    struct ScopedEnvVar {
        std::string key;
        bool had_old = false;
        std::string old_val;
        ScopedEnvVar(const char* k, const char* v) : key(k) {
            const char* cur = std::getenv(k);
            if (cur != nullptr) { had_old = true; old_val = cur; }
            set_raw(v);
        }
        ~ScopedEnvVar() {
            if (had_old) set_raw(old_val.c_str());
            else unset_raw();
        }
        void set_raw(const char* v) {
#if defined(_WIN32)
            _putenv_s(key.c_str(), v ? v : "");
#else
            setenv(key.c_str(), v ? v : "", 1);
#endif
        }
        void unset_raw() {
#if defined(_WIN32)
            _putenv_s(key.c_str(), "");
#else
            unsetenv(key.c_str());
#endif
        }
    };

    // 1. Load must reject TQK6 (145) with a 128-indivisible width (L_m = 64).
    {
        const std::string p_bad = (tmp_dir / ("nc_gyro_s_badw_" + std::to_string(nonce) + ".gguf")).string();
        bool w_ok = write_mini_gguf_file(p_bad, 145, 146, 0, false, 64, 256, E_m, E_used, 0x145001u);
        NcEngine eng;
        NcEngineOpts opts;
        opts.model_dir = p_bad;
        opts.max_ctx = 64;
        opts.max_chunk = 64;
        opts.quiet = true;
        opts.expert_profile = "off";
        opts.cpu_threads = 2;
        opts.elastic = false;
        opts.cuda_graph = false;
        std::string lerr;
        const bool loaded = w_ok && eng.load(opts, lerr);
        eng.unload();
        std::error_code ec;
        std::filesystem::remove(p_bad, ec);
        const bool pass = w_ok && !loaded && !lerr.empty();
        std::printf("[%s] Gyro-S NcEngine::load rejects 145 with 128-indivisible width (L=64): %s\n",
                    pass ? "PASS/CHECK" : "FAIL", pass ? "OK" : lerr.c_str());
        ok &= pass;
    }

#if defined(STRATA_USE_HIP)
    {
        const std::string p_hip = (tmp_dir / ("nc_gyro_s_hip_" + std::to_string(nonce) + ".gguf")).string();
        bool w_ok = write_mini_gguf_file(p_hip, 145, 146, 1, false, L_m, I_m, E_m, E_used, 0x145146u);
        NcEngine eng;
        NcEngineOpts opts;
        opts.model_dir = p_hip;
        opts.max_ctx = 64;
        opts.max_chunk = 64;
        opts.quiet = true;
        opts.expert_profile = "off";
        opts.cpu_threads = 2;
        opts.elastic = false;
        opts.cuda_graph = false;
        std::string lerr;
        const bool loaded = w_ok && eng.load(opts, lerr);
        eng.unload();
        std::error_code ec;
        std::filesystem::remove(p_hip, ec);
        const bool pass = w_ok && !loaded && !lerr.empty();
        std::printf("[%s] Gyro-S NcEngine::load HIP rejection (145/146): %s\n",
                    pass ? "PASS/CHECK" : "FAIL", pass ? "OK" : lerr.c_str());
        ok &= pass;
        return ok;
    }
#endif

    struct RunResult {
        bool ok = false;
        int vram_slots = -1;
        NcStats st_prompt;
        NcStats st_final;
        std::vector<std::vector<float>> logits; // [0]=prompt, [1..N_steps]=single-token steps
        std::vector<int> tops;
        std::string err;
    };

    std::vector<int> prompt_toks(T_prompt);
    for (int i = 0; i < T_prompt; ++i) prompt_toks[(size_t)i] = (i * 7 + 1) % 32;

    // Top tokens must match unless the reference scores of the two are a near-tie. The limit is the noise that the
    // cosine limit 0.9995 already allows: relative error sqrt(2 * (1 - 0.9995)) = 0.0316 of the RMS score, for two scores.
    auto same_top = [](const RunResult& ref, const RunResult& got, size_t k) -> bool {
        const int a = ref.tops[k], b = got.tops[k];
        if (a == b) return true;
        const auto& lr = ref.logits[k];
        if (a < 0 || b < 0 || a >= (int)lr.size() || b >= (int)lr.size()) return false;
        double sq = 0.0;
        for (float v : lr) sq += (double)v * v;
        return lr[(size_t)a] - lr[(size_t)b] <= 2.0 * 0.0316 * std::sqrt(sq / (double)lr.size());
    };

    auto run_engine = [&](const std::string& mp, double vram_cap_gib, const char* pcie_cold_env) -> RunResult {
        RunResult res;
        ScopedEnvVar env_guard("STRATA_PCIE_COLD_PREFILL", pcie_cold_env);
        ScopedEnvVar env_dec("STRATA_NC_COLD_GPU", "0");  // decode staging has its own test
        NcEngine eng;
        NcEngineOpts opts;
        opts.model_dir = mp;
        opts.max_ctx = 64;
        opts.max_chunk = 64;
        opts.quiet = true;
        opts.expert_profile = "off";
        opts.cpu_threads = 2;
        opts.vram_experts_cap_gib = vram_cap_gib;
        opts.promote_thresh = 1 << 30;  // never reached; 0 would also switch the upload route off
        opts.cuda_graph = false;
        opts.elastic = false;
        if (!eng.load(opts, res.err)) return res;
        const auto pl = eng.placement();
        res.vram_slots = pl.vram_slots_per_moe.empty() ? -1 : pl.vram_slots_per_moe[0];

        std::vector<float> lg;
        int top = -1;
        if (!eng.forward_tokens(prompt_toks.data(), T_prompt, true, &lg, &top, res.err)) {
            eng.unload();
            return res;
        }
        res.st_prompt = eng.stats();
        res.logits.push_back(lg);
        res.tops.push_back(top);

        for (int s = 0; s < N_steps; ++s) {
            const int tok = (s * 5 + 3) % 32;  // same input for every run, so each step compares like with like
            lg.clear();
            top = -1;
            if (!eng.forward_tokens(&tok, 1, true, &lg, &top, res.err)) {
                eng.unload();
                return res;
            }
            res.logits.push_back(lg);
            res.tops.push_back(top);
        }
        res.st_final = eng.stats();
        eng.unload();
        res.ok = true;
        return res;
    };

    struct PairCase { uint32_t up_gt; uint32_t dn_gt; uint32_t seed; const char* tag; };
    const PairCase cases[3] = {
        {145, 146, 0x6A09E667u, "145/146"},
        {144, 144, 0xBB67AE85u, "144/144"},
        {146, 145, 0x3C6EF372u, "146/145"},
    };

    std::vector<uint8_t> dn_bytes_146;
    RunResult ref_145_146;

    for (const auto& c : cases) {
        const std::string mp = (tmp_dir / ("nc_gyro_s_eng_" + std::to_string(c.up_gt) + "_" +
                                           std::to_string(c.dn_gt) + "_" + std::to_string(nonce) + ".gguf")).string();
        std::vector<uint8_t>* save_dn = (c.up_gt == 145 && c.dn_gt == 146) ? &dn_bytes_146 : nullptr;
        const bool w_ok = write_mini_gguf_file(mp, c.up_gt, c.dn_gt, 1, false, L_m, I_m, E_m, E_used, c.seed, save_dn);

        NcQuantType q1 = NcQuantType::UNKNOWN, q2 = NcQuantType::UNKNOWN;
        nc_qtype_from_gguf(c.up_gt, q1);
        nc_qtype_from_gguf(c.dn_gt, q2);
        const size_t w1_b = ((size_t)I_m * nc_qtype_row_bytes(q1, L_m) + 15u) & ~size_t(15);
        const size_t w2_b = ((size_t)L_m * nc_qtype_row_bytes(q2, I_m) + 15u) & ~size_t(15);
        const size_t exp_b = w1_b + w2_b;
        const double cap_2_slots_gib = (2.5 * (double)exp_b) / (1024.0 * 1024.0 * 1024.0);

        RunResult r_vram, r_pcie, r_cpu;
        if (w_ok) {
            r_vram = run_engine(mp, -1.0, "0");
            r_pcie = run_engine(mp, cap_2_slots_gib, "1");
            r_cpu  = run_engine(mp, 0.0, "0");
        }
        std::error_code ec;
        std::filesystem::remove(mp, ec);

        if (c.up_gt == 145 && c.dn_gt == 146) ref_145_146 = r_vram;

        // The engine uploads cold experts from RAM only on sm_80+ (nc_engine.cu, nc_tc_ok); older cards compute them on the CPU.
        int dev_id = 0;
        cudaDeviceProp dev_prop{};
        const bool pcie_route_exists = cudaGetDevice(&dev_id) == cudaSuccess && cudaGetDeviceProperties(&dev_prop, dev_id) == cudaSuccess
                                       && dev_prop.major >= 8;

        const bool cnt_vram = r_vram.ok
            && r_vram.vram_slots == E_m
            && r_vram.st_prompt.total_expert_lookups == expected_prompt_lookups
            && r_vram.st_prompt.vram_expert_hits == expected_prompt_lookups
            && r_vram.st_prompt.cpu_expert_misses == 0
            && r_vram.st_final.pcie_cold_experts == 0
            && r_vram.st_final.total_expert_lookups == expected_total_lookups
            && r_vram.st_final.vram_expert_hits == expected_total_lookups
            && r_vram.st_final.cpu_expert_misses == 0;

        const bool cnt_pcie = r_pcie.ok
            && r_pcie.vram_slots > 0 && r_pcie.vram_slots < E_m
            && r_pcie.st_prompt.total_expert_lookups == expected_prompt_lookups
            && r_pcie.st_prompt.vram_expert_hits > 0
            && r_pcie.st_prompt.cpu_expert_misses > 0
            && (r_pcie.st_prompt.pcie_cold_experts > 0) == pcie_route_exists
            && (r_pcie.st_prompt.vram_expert_hits + r_pcie.st_prompt.cpu_expert_misses) == expected_prompt_lookups
            && r_pcie.st_final.total_expert_lookups == expected_total_lookups
            && (r_pcie.st_final.vram_expert_hits + r_pcie.st_final.cpu_expert_misses) == expected_total_lookups;

        const bool cnt_cpu = r_cpu.ok
            && r_cpu.vram_slots == 0
            && r_cpu.st_final.pcie_cold_experts == 0
            && r_cpu.st_prompt.total_expert_lookups == expected_prompt_lookups
            && r_cpu.st_prompt.vram_expert_hits == 0
            && r_cpu.st_prompt.cpu_expert_misses == expected_prompt_lookups
            && r_cpu.st_final.total_expert_lookups == expected_total_lookups
            && r_cpu.st_final.vram_expert_hits == 0
            && r_cpu.st_final.cpu_expert_misses == expected_total_lookups;

        double min_cos_pcie = 1.0, min_cos_cpu = 1.0;
        bool pcie_match = cnt_vram && cnt_pcie && r_pcie.logits.size() == r_vram.logits.size();
        bool cpu_match  = cnt_vram && cnt_cpu  && r_cpu.logits.size()  == r_vram.logits.size();
        if (pcie_match) {
            for (size_t k = 0; k < r_vram.logits.size(); ++k) {
                const ParityStats ps = compute_parity_stats(r_pcie.logits[k].data(), r_vram.logits[k].data(), r_vram.logits[k].size());
                if (!std::isfinite(ps.cos_sim) || ps.cos_sim <= 0.9995 || !same_top(r_vram, r_pcie, k)) {
                    pcie_match = false;
                }
                if (std::isfinite(ps.cos_sim)) min_cos_pcie = std::min(min_cos_pcie, ps.cos_sim);
                else min_cos_pcie = ps.cos_sim;
            }
        }
        if (cpu_match) {
            for (size_t k = 0; k < r_vram.logits.size(); ++k) {
                const ParityStats ps = compute_parity_stats(r_cpu.logits[k].data(), r_vram.logits[k].data(), r_vram.logits[k].size());
                if (!std::isfinite(ps.cos_sim) || ps.cos_sim <= 0.9995 || !same_top(r_vram, r_cpu, k)) {
                    cpu_match = false;
                }
                if (std::isfinite(ps.cos_sim)) min_cos_cpu = std::min(min_cos_cpu, ps.cos_sim);
                else min_cos_cpu = ps.cos_sim;
            }
        }

        const bool pass = w_ok && cnt_vram && cnt_pcie && cnt_cpu && pcie_match && cpu_match;
        std::printf("[%s] Gyro-S engine paths %s (slots=%d/%d/%d hits=%llu/%llu/%llu miss=%llu/%llu/%llu uploaded=%llu%s): "
                    "pcie_cos=%.6f cpu_cos=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", c.tag,
                    r_vram.vram_slots, r_pcie.vram_slots, r_cpu.vram_slots,
                    (unsigned long long)r_vram.st_final.vram_expert_hits,
                    (unsigned long long)r_pcie.st_final.vram_expert_hits,
                    (unsigned long long)r_cpu.st_final.vram_expert_hits,
                    (unsigned long long)r_vram.st_final.cpu_expert_misses,
                    (unsigned long long)r_pcie.st_final.cpu_expert_misses,
                    (unsigned long long)r_cpu.st_final.cpu_expert_misses,
                    (unsigned long long)r_pcie.st_final.pcie_cold_experts, pcie_route_exists ? "" : ", upload route needs sm_80+: not tested",
                    min_cos_pcie, min_cos_cpu);
        if (!pass) {
            if (!r_vram.err.empty()) std::fprintf(stderr, "  vram err: %s\n", r_vram.err.c_str());
            if (!r_pcie.err.empty()) std::fprintf(stderr, "  pcie err: %s\n", r_pcie.err.c_str());
            if (!r_cpu.err.empty())  std::fprintf(stderr, "  cpu  err: %s\n", r_cpu.err.c_str());
        }
        ok &= pass;
    }

    // 2. Negative check: same weights and raw 146 down-tensor bytes, but tagged as 145 (wrong format) must not match.
    {
        const std::string mp_bad_dn = (tmp_dir / ("nc_gyro_s_bad_dn_" + std::to_string(nonce) + ".gguf")).string();
        const bool w_ok = !dn_bytes_146.empty() && ref_145_146.ok
            && write_mini_gguf_file(mp_bad_dn, 145, 145, 1, false, L_m, I_m, E_m, E_used,
                                    cases[0].seed, nullptr, &dn_bytes_146);
        RunResult r_wrong;
        if (w_ok) r_wrong = run_engine(mp_bad_dn, -1.0, "0");
        std::error_code ec;
        std::filesystem::remove(mp_bad_dn, ec);

        double mis_cos = 1.0;
        bool mismatch = false;
        if (w_ok && r_wrong.ok && !r_wrong.logits.empty() && !ref_145_146.logits.empty()) {
            const ParityStats ps = compute_parity_stats(
                r_wrong.logits[0].data(), ref_145_146.logits[0].data(), ref_145_146.logits[0].size());
            mis_cos = ps.cos_sim;
            mismatch = !std::isfinite(ps.cos_sim) || ps.cos_sim < 0.99;
        }
        const bool pass = w_ok && r_wrong.ok && mismatch;
        std::printf("[%s] Gyro-S engine negative check (146 down bytes decoded as 145): cos=%.6f (expect mismatch/NaN)\n",
                    pass ? "PASS/CHECK" : "FAIL", mis_cos);
        ok &= pass;
    }

    return ok;
}

static bool parse_json_int_array(const std::string& json, const char* key, std::vector<int>& out) {
    out.clear();
    const std::string pat = std::string("\"") + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size() || json[pos] != ':') return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size() || json[pos] != '[') return false;
    ++pos;
    while (pos < json.size()) {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == ',')) ++pos;
        if (pos >= json.size()) return false;
        if (json[pos] == ']') return true;
        errno = 0;
        char* endp = nullptr;
        long val = std::strtol(json.c_str() + pos, &endp, 10);
        if (endp == json.c_str() + pos || errno == ERANGE || val < (long)INT_MIN || val > (long)INT_MAX) return false;
        out.push_back((int)val);
        pos = (size_t)(endp - json.c_str());
    }
    return false;
}

static bool test_tq2_t_real_gyro_expert(const std::string& bin_path, const std::string& meta_path_in) {
    if (bin_path.empty()) {
        std::printf("[SKIP] TQ2_T real Gyro expert parity (pass --gyro-expert <gyro-expert-b3-e0.bin> [--gyro-meta <gyro-hadamard-meta.json>])\n");
        return true;
    }
    const int L = 768, I = 4096, T = 5;
    const size_t w1b = (size_t)I * nc_qtype_row_bytes(NcQuantType::TQ2_T, L); // 835,584 B
    const size_t w2b = (size_t)L * nc_qtype_row_bytes(NcQuantType::TQ2_T, I); // 835,584 B
    const size_t expect_bytes = w1b + w2b;

    std::ifstream bfs(bin_path, std::ios::binary | std::ios::ate);
    if (!bfs) {
        std::printf("[FAIL] TQ2_T real Gyro expert: cannot open %s\n", bin_path.c_str());
        return false;
    }
    const std::streamoff fsz = bfs.tellg();
    if (fsz != (std::streamoff)expect_bytes) {
        std::printf("[FAIL] TQ2_T real Gyro expert: expected %zu bytes in %s, got %lld\n",
                    expect_bytes, bin_path.c_str(), (long long)fsz);
        return false;
    }
    std::vector<uint8_t> raw(expect_bytes);
    bfs.seekg(0);
    bfs.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)expect_bytes);
    if (!bfs) {
        std::printf("[FAIL] TQ2_T real Gyro expert: short read on %s\n", bin_path.c_str());
        return false;
    }

    std::string meta_path = meta_path_in;
    if (meta_path.empty()) {
        std::filesystem::path p(bin_path);
        meta_path = (p.parent_path() / "gyro-hadamard-meta.json").string();
    }
    std::ifstream mfs(meta_path);
    if (!mfs) {
        std::printf("[FAIL] TQ2_T real Gyro expert: cannot open Hadamard metadata %s\n", meta_path.c_str());
        return false;
    }
    std::string json((std::istreambuf_iterator<char>(mfs)), std::istreambuf_iterator<char>());
    std::vector<int> sw, sv;
    if (!parse_json_int_array(json, "prism.hadamard.sign_widths", sw) ||
        !parse_json_int_array(json, "prism.hadamard.sign_values", sv)) {
        std::printf("[FAIL] TQ2_T real Gyro expert: failed parsing sign_widths/sign_values from %s\n", meta_path.c_str());
        return false;
    }
    std::vector<float> s768, s4096;
    std::set<int> seen_w;
    size_t off = 0;
    for (int w : sw) {
        if (w <= 0 || !seen_w.insert(w).second || off + (size_t)w > sv.size()) {
            std::printf("[FAIL] TQ2_T real Gyro expert: invalid/duplicate sign_widths or length mismatch in %s\n", meta_path.c_str());
            return false;
        }
        for (int i = 0; i < w; ++i) {
            if (sv[off + (size_t)i] != 1 && sv[off + (size_t)i] != -1) {
                std::printf("[FAIL] TQ2_T real Gyro expert: non-+-1 sign value in %s\n", meta_path.c_str());
                return false;
            }
        }
        if (w == L) {
            s768.resize((size_t)L);
            for (int i = 0; i < L; ++i) s768[(size_t)i] = (float)sv[off + (size_t)i];
        } else if (w == I) {
            s4096.resize((size_t)I);
            for (int i = 0; i < I; ++i) s4096[(size_t)i] = (float)sv[off + (size_t)i];
        }
        off += (size_t)w;
    }
    if (off != sv.size() || s768.size() != (size_t)L || s4096.size() != (size_t)I) {
        std::printf("[FAIL] TQ2_T real Gyro expert: sign_widths sum mismatch or missing 768/4096 signs in %s\n", meta_path.c_str());
        return false;
    }

    return run_tq2_t_expert_parity_case("TQ2_T Real Gyro b3-e0 (768->4096->768, real signs)",
                                        raw.data(), raw.data() + w1b, L, I, T,
                                        true, s768.data(), true, s4096.data(), 20260300, true);
}


// ============================================================================
// Gyro-S (GGUF types 145=TQK6, 146=TQK7) + Mixed Trellis Unit Tests & Timing
// ============================================================================
static uint32_t bit_by_bit_tq_state_ref(const uint8_t* qs, int kb, int t) {
    if (kb == 8) {
        return (((uint32_t)qs[(t + 31) & 31] << 8) | (uint32_t)qs[t]) & 0x7FFFu;
    }
    const int nb_bits = 32 * kb;
    const int off = (31 - t) * kb;
    uint32_t s = 0u;
    for (int bit = 0; bit < 15; ++bit) {
        const int pos = (off + bit) % nb_bits;
        const uint32_t b = (uint32_t)((qs[pos >> 3] >> (pos & 7)) & 1u);
        s |= (b << bit);
    }
    return s;
}

static void fill_valid_tq(uint8_t* dst, NcQuantType qt, int rows, int K, std::mt19937& rng) {
    const int kb = nc_qtype_tq_kbits(qt);
    const size_t blk_b = nc_qtype_block_bytes(qt);
    const int nblk = K / 128;
    std::uniform_real_distribution<float> sd(0.015f, 0.045f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblk; ++b) {
            uint8_t* blk = dst + ((size_t)r * (size_t)nblk + (size_t)b) * blk_b;
            uint16_t dh = f32_to_fp16_simple(sd(rng));
            std::memcpy(blk, &dh, 2);
            for (int i = 0; i < 4 * kb; ++i) blk[2 + i] = (uint8_t)(rng() & 0xFFu);
        }
    }
}

static void tq_expert_scalar_ref_qtype(NcQuantType w1_qt, NcQuantType w2_qt,
                                       const uint8_t* w1_raw, const uint8_t* w2_raw,
                                       const float* x_all, const float* weights,
                                       int T, int L, int I, float clamp_scale,
                                       bool had_w1, const float* s1,
                                       bool had_w2, const float* s2,
                                       std::vector<float>& out_ref) {
    const size_t rb1 = nc_qtype_row_bytes(w1_qt, L);
    const size_t rb2 = nc_qtype_row_bytes(w2_qt, I);
    std::vector<float> w1_f32((size_t)I * (size_t)L);
    std::vector<float> w2_f32((size_t)L * (size_t)I);
    for (int r = 0; r < I; ++r) {
        nc_dq::dequant_row_f32(w1_qt, w1_raw + (size_t)r * rb1, w1_f32.data() + (size_t)r * (size_t)L, L);
    }
    for (int r = 0; r < L; ++r) {
        nc_dq::dequant_row_f32(w2_qt, w2_raw + (size_t)r * rb2, w2_f32.data() + (size_t)r * (size_t)I, I);
    }

    out_ref.assign((size_t)T * (size_t)L, 0.0f);
    std::vector<float> x_rot((size_t)L), h((size_t)I), h_rot((size_t)I);
    for (int t = 0; t < T; ++t) {
        const float* xt = x_all + (size_t)t * (size_t)L;
        if (had_w1) dense_hadamard_128_ref(xt, x_rot.data(), L, s1);
        else std::memcpy(x_rot.data(), xt, (size_t)L * sizeof(float));

        for (int r = 0; r < I; ++r) {
            const float* wr = w1_f32.data() + (size_t)r * (size_t)L;
            double acc = 0.0;
            for (int c = 0; c < L; ++c) acc += (double)wr[c] * (double)x_rot[c];
            h[(size_t)r] = clamped_relu2_ref((float)acc, clamp_scale);
        }

        if (had_w2) dense_hadamard_128_ref(h.data(), h_rot.data(), I, s2);
        else std::memcpy(h_rot.data(), h.data(), (size_t)I * sizeof(float));

        for (int r = 0; r < L; ++r) {
            const float* wr = w2_f32.data() + (size_t)r * (size_t)I;
            double acc = 0.0;
            for (int c = 0; c < I; ++c) acc += (double)wr[c] * (double)h_rot[c];
            out_ref[(size_t)t * (size_t)L + (size_t)r] = (float)(acc * (double)weights[t]);
        }
    }
}

static bool test_gyro_s_trellis_formats() {
    bool ok = true;

    // 1. GGUF type table, block/row bytes, and load-time dispatch resolution
    {
        NcQuantType qt = NcQuantType::UNKNOWN;
        ok &= nc_qtype_from_gguf(145, qt) && qt == NcQuantType::TQK6;
        ok &= nc_qtype_from_gguf(146, qt) && qt == NcQuantType::TQK7;
        ok &= (std::strcmp(nc_qtype_name(NcQuantType::TQK6), "TQK6") == 0);
        ok &= (std::strcmp(nc_qtype_name(NcQuantType::TQK7), "TQK7") == 0);
        ok &= (nc_qtype_block_elems(NcQuantType::TQK6) == 128 && nc_qtype_block_elems(NcQuantType::TQK7) == 128);
        ok &= (nc_qtype_block_bytes(NcQuantType::TQK6) == 26  && nc_qtype_block_bytes(NcQuantType::TQK7) == 30);
        ok &= (nc_qtype_row_bytes(NcQuantType::TQK6, 768) == 156 && nc_qtype_row_bytes(NcQuantType::TQK6, 4096) == 832);
        ok &= (nc_qtype_row_bytes(NcQuantType::TQK7, 768) == 180 && nc_qtype_row_bytes(NcQuantType::TQK7, 4096) == 960);
        ok &= (nc_qtype_tq_kbits(NcQuantType::TQ2_T) == 8 && nc_qtype_tq_kbits(NcQuantType::TQK6) == 6 &&
               nc_qtype_tq_kbits(NcQuantType::TQK7) == 7 && nc_qtype_tq_kbits(NcQuantType::Q4_K) == 0);
        ok &= nc_qtype_is_tq(NcQuantType::TQK6) && nc_qtype_is_tq(NcQuantType::TQK7);
        ok &= !nc_qtype_is_kquant(NcQuantType::TQK6) && !nc_qtype_is_kquant(NcQuantType::TQK7);

        // Non-multiple-of-128 widths must be rejected
        uint8_t dummy[30] = {};
        float dout[128] = {};
        ok &= !nc_dq::dequant_row_f32(NcQuantType::TQK6, dummy, dout, 100);
        ok &= !nc_dq::dequant_row_f32(NcQuantType::TQK7, dummy, dout, 100);

        // Invalid pairs must produce invalid dispatch
        ok &= !nc_tq_resolve_dispatch(NcQuantType::TQK6, NcQuantType::Q4_K).valid();
        ok &= !nc_tq_resolve_dispatch(NcQuantType::UNKNOWN, NcQuantType::TQK7).valid();
#if defined(STRATA_USE_HIP)
        ok &= nc_tq_resolve_dispatch(NcQuantType::TQ2_T, NcQuantType::TQ2_T).valid();
        ok &= !nc_tq_resolve_dispatch(NcQuantType::TQK6, NcQuantType::TQK7).valid();
        std::printf("[%s] Gyro-S type table + HIP rejection of TQK6/TQK7\n", ok ? "PASS/CHECK" : "FAIL");
#else
        const NcQuantType all_tq[3] = {NcQuantType::TQ2_T, NcQuantType::TQK6, NcQuantType::TQK7};
        for (NcQuantType a : all_tq) {
            for (NcQuantType b : all_tq) {
                ok &= nc_tq_resolve_dispatch(a, b).valid();
            }
        }
#endif
    }

    // 2. Scalar decode of 145 (TQK6) and 146 (TQK7) against independent bit-by-bit decoder
    //    Includes odd row indices (26 and 30 bytes are 2-byte aligned, not 4-byte aligned).
    {
        std::mt19937 rng(2026145);
        const int rows = 7, K = 768;
        bool dec_ok = true;
        for (NcQuantType qt : {NcQuantType::TQK6, NcQuantType::TQK7}) {
            const int kb = nc_qtype_tq_kbits(qt);
            const size_t blk_b = nc_qtype_block_bytes(qt);
            const size_t rb = nc_qtype_row_bytes(qt, K);
            std::vector<uint8_t> buf((size_t)rows * rb);
            fill_valid_tq(buf.data(), qt, rows, K, rng);
            const int16_t* tab = nc_tq_state_table();
            std::vector<float> got((size_t)K);
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = buf.data() + (size_t)r * rb;
                dec_ok &= nc_dq::dequant_row_f32(qt, row, got.data(), K);
                for (int b = 0; b < K / 128; ++b) {
                    const uint8_t* blk = row + (size_t)b * blk_b;
                    const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(blk));
                    for (int t = 0; t < 32; ++t) {
                        const uint32_t s = bit_by_bit_tq_state_ref(blk + 2, kb, t);
                        for (int j = 0; j < 4; ++j) {
                            const float expected = d * ((float)tab[4u * s + (uint32_t)j] * (1.0f / 8192.0f));
                            const float diff = std::abs(got[(size_t)b * 128 + (size_t)t * 4 + (size_t)j] - expected);
                            if (diff > d * (1.0f / 4096.0f) + 1e-6f) dec_ok = false;
                        }
                    }
                }
            }
            // Also verify CPU AVX2 vs scalar row-dot bit-closeness on both K=768 and K=4096
            for (int Kc : {768, 4096}) {
                std::vector<uint8_t> wrow(nc_qtype_row_bytes(qt, Kc));
                fill_valid_tq(wrow.data(), qt, 1, Kc, rng);
                const int cnt = 5;
                std::vector<NcCpuActQ8_1> acts((size_t)cnt * (size_t)(Kc / 32));
                const NcCpuActQ8_1* ptrs[8] = {};
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> xv((size_t)Kc);
                for (int m = 0; m < cnt; ++m) {
                    for (int i = 0; i < Kc; ++i) xv[(size_t)i] = nd(rng);
                    nc_quant_f32_to_q8_1_cpu(xv.data(), acts.data() + (size_t)m * (size_t)(Kc / 32), Kc);
                    ptrs[m] = acts.data() + (size_t)m * (size_t)(Kc / 32);
                }
                float out_s[8] = {}, out_a[8] = {};
                nc_tq_row_multi_tok_scalar(kb, wrow.data(), ptrs, cnt, Kc, out_s);
                nc_tq_row_multi_tok_cpu(kb, wrow.data(), ptrs, cnt, Kc, out_a);
                for (int m = 0; m < cnt; ++m) {
                    if (std::abs(out_s[m] - out_a[m]) > 1e-4f) dec_ok = false;
                }
            }
        }
        std::printf("[%s] Gyro-S bit-by-bit decode + CPU AVX2 vs scalar (TQK6/TQK7, odd rows)\n",
                    dec_ok ? "PASS/CHECK" : "FAIL");
        ok &= dec_ok;
    }

#if defined(STRATA_USE_HIP)
    return ok;
#else
    int dev_id_imma = 0;
    cudaDeviceProp dev_prop_imma{};
    const bool dev_sm75_ok = (cudaGetDevice(&dev_id_imma) == cudaSuccess &&
                              cudaGetDeviceProperties(&dev_prop_imma, dev_id_imma) == cudaSuccess &&
                              (dev_prop_imma.major * 10 + dev_prop_imma.minor) >= 75);

    // 3. Parity matrix: (w1, w2) in {(145,146), (144,144), (146,145)} x T in {1, 8, 9, 32, 33}
    //    Checks CPU AVX2, GPU batched, GPU grouped DP4A, and GPU grouped IMMA (T > 8) vs scalar ref.
    {
        const int L = 768, I = 512; // L=768 hits rem==2 (nblk=6) packed tail; I=512 keeps matrix fast
        const std::pair<NcQuantType, NcQuantType> pairs[3] = {
            {NcQuantType::TQK6,  NcQuantType::TQK7},
            {NcQuantType::TQ2_T, NcQuantType::TQ2_T},
            {NcQuantType::TQK7,  NcQuantType::TQK6},
        };
        const int tok_counts[5] = {1, 8, 9, 32, 33};
        std::mt19937 rng(2026146);
        std::vector<float> s1((size_t)L), s2((size_t)I);
        for (int i = 0; i < L; ++i) s1[(size_t)i] = (rng() & 1u) ? 1.0f : -1.0f;
        for (int i = 0; i < I; ++i) s2[(size_t)i] = (rng() & 1u) ? 1.0f : -1.0f;

        float *d_s1 = nullptr, *d_s2 = nullptr;
        cudaError_t ce = cudaSuccess;
        auto ck = [&](cudaError_t e) -> bool { if (e != cudaSuccess) { ce = e; return false; } return true; };
        bool mat_ok = ck(cudaMalloc(&d_s1, (size_t)L * 4)) && ck(cudaMemcpy(d_s1, s1.data(), (size_t)L * 4, cudaMemcpyHostToDevice))
                   && ck(cudaMalloc(&d_s2, (size_t)I * 4)) && ck(cudaMemcpy(d_s2, s2.data(), (size_t)I * 4, cudaMemcpyHostToDevice));

        CpuMxfp4Pool pool(4);
        for (const auto& pr : pairs) {
            const NcQuantType q1 = pr.first, q2 = pr.second;
            const NcTqDispatch disp = nc_tq_resolve_dispatch(q1, q2);
            const size_t w1b = (size_t)I * nc_qtype_row_bytes(q1, L);
            const size_t w2b = (size_t)L * nc_qtype_row_bytes(q2, I);
            std::vector<uint8_t> w1(w1b), w2(w2b);
            fill_valid_tq(w1.data(), q1, I, L, rng);
            fill_valid_tq(w2.data(), q2, L, I, rng);

            uint8_t *dw1 = nullptr, *dw2 = nullptr;
            mat_ok = mat_ok && ck(cudaMalloc(&dw1, w1b)) && ck(cudaMemcpy(dw1, w1.data(), w1b, cudaMemcpyHostToDevice))
                            && ck(cudaMalloc(&dw2, w2b)) && ck(cudaMemcpy(dw2, w2.data(), w2b, cudaMemcpyHostToDevice));

            for (int T : tok_counts) {
                std::normal_distribution<float> nd(0.0f, 0.8f);
                std::vector<uint16_t> h_lat_bf16((size_t)T * (size_t)L);
                std::vector<float> h_lat_f32((size_t)T * (size_t)L);
                for (int i = 0; i < T * L; ++i) {
                    h_lat_bf16[(size_t)i] = f32_to_bf16(nd(rng));
                    h_lat_f32[(size_t)i]  = bf16_to_f32(h_lat_bf16[(size_t)i]);
                }
                std::vector<int32_t> tok_ids((size_t)T);
                std::vector<float> weights((size_t)T);
                for (int t = 0; t < T; ++t) { tok_ids[(size_t)t] = t; weights[(size_t)t] = 0.55f + 0.03f * (float)t; }

                std::vector<float> ref_out;
                tq_expert_scalar_ref_qtype(q1, q2, w1.data(), w2.data(), h_lat_f32.data(), weights.data(),
                                           T, L, I, 16.0f, true, s1.data(), true, s2.data(), ref_out);

                // CPU AVX2 (chunked <= 8 tokens per CpuExpertGroup)
                std::vector<CpuExpertGroup> cgrps;
                for (int off = 0; off < T; off += 8) {
                    CpuExpertGroup cg;
                    cg.fmt = ExpertFmt::TQ2_T;
                    cg.w1_qtype = q1; cg.w2_qtype = q2;
                    cg.w1_tq_fn = nc_tq_resolve_cpu_row_fn(q1);
                    cg.w2_tq_fn = nc_tq_resolve_cpu_row_fn(q2);
                    cg.w1_packed = w1.data(); cg.w2_packed = w2.data();
                    cg.count = std::min(8, T - off);
                    cg.had_w1 = true; cg.had_w2 = true;
                    cg.had_w1_signs = s1.data(); cg.had_w2_signs = s2.data();
                    for (int j = 0; j < cg.count; ++j) {
                        cg.token_idx[j] = tok_ids[(size_t)(off + j)];
                        cg.weight[j]    = weights[(size_t)(off + j)];
                    }
                    cgrps.push_back(cg);
                }
                std::vector<float> cpu_out((size_t)T * (size_t)L, 0.0f);
                pool.run_groups(cgrps.data(), (int)cgrps.size(), h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

                // GPU batched, grouped DP4A, grouped IMMA/auto
                __nv_bfloat16* d_lat = nullptr;
                uint8_t *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
                float *d_acc = nullptr, *d_wt = nullptr;
                int32_t* d_tok = nullptr;
                GpuExpertGroup* d_grp = nullptr;
                const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
                bool step_ok = mat_ok;
                step_ok = step_ok && ck(cudaMalloc(&d_lat, (size_t)T * (size_t)L * 2))
                                  && ck(cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * (size_t)L * 2, cudaMemcpyHostToDevice))
                                  && ck(cudaMalloc(&d_acc, (size_t)T * (size_t)L * 4))
                                  && ck(cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                                  && ck(cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                                  && ck(cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I)))
                                  && ck(cudaMalloc(&d_tok, (size_t)T * 4)) && ck(cudaMemcpy(d_tok, tok_ids.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                                  && ck(cudaMalloc(&d_wt, (size_t)T * 4))  && ck(cudaMemcpy(d_wt, weights.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                                  && ck(cudaMalloc(&d_grp, sizeof(GpuExpertGroup)))
                                  && ck(cudaMalloc(&d_p1, (size_t)T * sizeof(void*))) && ck(cudaMalloc(&d_p2, (size_t)T * sizeof(void*)));

                std::vector<float> gpu_bat((size_t)T * (size_t)L, 0.0f);
                std::vector<float> gpu_dp4a((size_t)T * (size_t)L, 0.0f);
                std::vector<float> gpu_imma((size_t)T * (size_t)L, 0.0f);

                if (step_ok) {
                    std::vector<const uint8_t*> p1v((size_t)T, dw1), p2v((size_t)T, dw2);
                    GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
                    step_ok = ck(cudaMemcpy(d_p1, p1v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice))
                           && ck(cudaMemcpy(d_p2, p2v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice))
                           && ck(cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice));
                    if (step_ok) {
                        step_ok = ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                        disp.batched(d_lat, T, d_p1, d_p2, d_tok, d_wt, d_lat_q8, d_inter_q8, d_acc,
                                     T, L, I, 16.0f, true, d_s1, true, d_s2, nullptr);
                        step_ok = step_ok && ck(cudaDeviceSynchronize())
                                          && ck(cudaMemcpy(gpu_bat.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));

                        step_ok = step_ok && ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                        nc_tq_experts_gpu_grouped_ref(d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                                      d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                                      L, I, 16.0f, true, d_s1, true, d_s2, nullptr, q1, q2);
                        step_ok = step_ok && ck(cudaDeviceSynchronize())
                                          && ck(cudaMemcpy(gpu_dp4a.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));

                        step_ok = step_ok && ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                        const uint64_t tc0 = nc_tq_imma_launches();
                        disp.grouped(d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                     d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                     L, I, 16.0f, true, d_s1, true, d_s2, nullptr);
                        const uint64_t tc_want = (dev_sm75_ok && T > 8) ? 1 : 0;
                        if (nc_tq_imma_launches() - tc0 != tc_want) {
                            std::printf("[FAIL] Gyro-S parity (%s,%s) T=%d: tensor-core kernel launches %llu, expected %llu\n",
                                        nc_qtype_name(q1), nc_qtype_name(q2), T,
                                        (unsigned long long)(nc_tq_imma_launches() - tc0), (unsigned long long)tc_want);
                            step_ok = false;
                        }
                        step_ok = step_ok && ck(cudaDeviceSynchronize())
                                          && ck(cudaMemcpy(gpu_imma.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));
                    }
                }
                if (d_lat) cudaFree(d_lat); if (d_acc) cudaFree(d_acc);
                if (d_lat_q8) cudaFree(d_lat_q8); if (d_glat_q8) cudaFree(d_glat_q8); if (d_inter_q8) cudaFree(d_inter_q8);
                if (d_tok) cudaFree(d_tok); if (d_wt) cudaFree(d_wt); if (d_grp) cudaFree(d_grp);
                if (d_p1) cudaFree(d_p1); if (d_p2) cudaFree(d_p2);

                ParityStats ps_cpu  = compute_parity_stats(cpu_out.data(),  ref_out.data(), ref_out.size());
                ParityStats ps_bat  = compute_parity_stats(gpu_bat.data(),  ref_out.data(), ref_out.size());
                ParityStats ps_dp4a = compute_parity_stats(gpu_dp4a.data(), ref_out.data(), ref_out.size());
                ParityStats ps_imma = compute_parity_stats(gpu_imma.data(), ref_out.data(), ref_out.size());
                const bool case_ok = step_ok && (ce == cudaSuccess) &&
                                     (ps_cpu.cos_sim  > 0.9995 && ps_cpu.rel_l2  < 0.03) &&
                                     (ps_bat.cos_sim  > 0.999  && ps_bat.rel_l2  < 0.05) &&
                                     (ps_dp4a.cos_sim > 0.999  && ps_dp4a.rel_l2 < 0.05) &&
                                     (ps_imma.cos_sim > 0.999  && ps_imma.rel_l2 < 0.05);
                if (!case_ok) {
                    std::printf("[FAIL] Gyro-S parity (%s,%s) T=%d | cpu=%.6f bat=%.6f dp4a=%.6f imma=%.6f\n",
                                nc_qtype_name(q1), nc_qtype_name(q2), T,
                                ps_cpu.cos_sim, ps_bat.cos_sim, ps_dp4a.cos_sim, ps_imma.cos_sim);
                }
                mat_ok &= case_ok;
            }
            if (dw1) cudaFree(dw1);
            if (dw2) cudaFree(dw2);
        }
        if (d_s1) cudaFree(d_s1);
        if (d_s2) cudaFree(d_s2);
        std::printf("[%s] Gyro-S parity matrix ((145,146),(144,144),(146,145) x T={1,8,9,32,33}; CPU+bat+dp4a+imma)\n",
                    mat_ok ? "PASS/CHECK" : "FAIL");
        ok &= mat_ok;
    }

    // 4. Last expert of a buffer that ends EXACTLY before a no-access guard page (host) / end of allocation (device)
    {
        struct GuardedEndBuffer {
            uint8_t* base = nullptr;
            uint8_t* ptr  = nullptr;
            size_t alloc_bytes = 0;
            bool ok = false;
            explicit GuardedEndBuffer(size_t size) {
                size_t page_sz = 4096u;
#if defined(_WIN32)
                SYSTEM_INFO si{};
                GetSystemInfo(&si);
                if (si.dwPageSize > 0) page_sz = (size_t)si.dwPageSize;
                const size_t data_bytes = ((size + page_sz - 1u) / page_sz) * page_sz;
                alloc_bytes = data_bytes + page_sz;
                base = static_cast<uint8_t*>(VirtualAlloc(nullptr, alloc_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
                if (base != nullptr) {
                    DWORD old_prot = 0;
                    if (VirtualProtect(base + data_bytes, page_sz, PAGE_NOACCESS, &old_prot) != 0) {
                        ptr = base + data_bytes - size;
                        ok = true;
                    }
                }
#else
                const long ps = sysconf(_SC_PAGESIZE);
                if (ps > 0) page_sz = (size_t)ps;
                const size_t data_bytes = ((size + page_sz - 1u) / page_sz) * page_sz;
                alloc_bytes = data_bytes + page_sz;
                void* p = mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    base = static_cast<uint8_t*>(p);
                    if (mprotect(base + data_bytes, page_sz, PROT_NONE) == 0) {
                        ptr = base + data_bytes - size;
                        ok = true;
                    }
                }
#endif
            }
            ~GuardedEndBuffer() {
                if (base != nullptr) {
#if defined(_WIN32)
                    VirtualFree(base, 0, MEM_RELEASE);
#else
                    munmap(base, alloc_bytes);
#endif
                }
            }
        };

        const int L = 768, I = 512, T = 9, N_EXPS = 3;
        std::mt19937 rng(2026147);
        bool bnd_ok = true;
        CpuMxfp4Pool pool(4);
        for (const auto& pr : std::vector<std::pair<NcQuantType, NcQuantType>>{
                 {NcQuantType::TQK6, NcQuantType::TQK7},
                 {NcQuantType::TQK7, NcQuantType::TQK6}}) {
            const NcQuantType q1 = pr.first, q2 = pr.second;
            const size_t rb1 = nc_qtype_row_bytes(q1, L);
            const size_t rb2 = nc_qtype_row_bytes(q2, I);
            const size_t w1b = (size_t)I * rb1;
            const size_t w2b = (size_t)L * rb2;
            const size_t exp_b = w1b + w2b;
            const size_t tot_b = (size_t)N_EXPS * exp_b; // exact, ends at guard page boundary
            GuardedEndBuffer host_pool(tot_b);
            if (!host_pool.ok) { bnd_ok = false; break; }
            for (int e = 0; e < N_EXPS; ++e) {
                fill_valid_tq(host_pool.ptr + (size_t)e * exp_b,       q1, I, L, rng);
                fill_valid_tq(host_pool.ptr + (size_t)e * exp_b + w1b, q2, L, I, rng);
            }
            const uint8_t* h_last_w1 = host_pool.ptr + (size_t)(N_EXPS - 1) * exp_b;
            const uint8_t* h_last_w2 = h_last_w1 + w1b;

            std::normal_distribution<float> nd(0.0f, 0.8f);
            std::vector<uint16_t> h_lat_bf16((size_t)T * (size_t)L);
            std::vector<float> h_lat_f32((size_t)T * (size_t)L);
            for (int i = 0; i < T * L; ++i) {
                h_lat_bf16[(size_t)i] = f32_to_bf16(nd(rng));
                h_lat_f32[(size_t)i]  = bf16_to_f32(h_lat_bf16[(size_t)i]);
            }
            std::vector<int32_t> tok_ids((size_t)T);
            std::vector<float> weights((size_t)T, 1.0f);
            for (int t = 0; t < T; ++t) tok_ids[(size_t)t] = t;

            // Explicit guard-page checks on the very last row (ends 1 byte before PAGE_NOACCESS / PROT_NONE)
            const uint8_t* h_very_last_row = h_last_w2 + (size_t)(L - 1) * rb2;
            std::vector<float> dq_last((size_t)I, 0.0f);
            bool host_edge_ok = nc_dq::dequant_row_f32(q2, h_very_last_row, dq_last.data(), I);
            for (float v : dq_last) { if (!std::isfinite(v)) host_edge_ok = false; }
            std::vector<NcCpuActQ8_1> q8_act((size_t)(I / 32));
            nc_quant_f32_to_q8_1_cpu(h_lat_f32.data(), q8_act.data(), I);
            const NcCpuActQ8_1* act_ptr = q8_act.data();
            float out_edge_s = 0.0f, out_edge_a = 0.0f;
            nc_tq_row_multi_tok_scalar(nc_qtype_tq_kbits(q2), h_very_last_row, &act_ptr, 1, I, &out_edge_s);
            nc_tq_row_multi_tok_cpu(nc_qtype_tq_kbits(q2), h_very_last_row, &act_ptr, 1, I, &out_edge_a);
            host_edge_ok &= std::isfinite(out_edge_s) && (std::abs(out_edge_s - out_edge_a) <= 1e-4f);

            std::vector<float> ref_out;
            tq_expert_scalar_ref_qtype(q1, q2, h_last_w1, h_last_w2, h_lat_f32.data(), weights.data(),
                                       T, L, I, 16.0f, false, nullptr, false, nullptr, ref_out);

            // CPU AVX2 pool on guard-page-terminated host allocation
            std::vector<CpuExpertGroup> cgrps;
            for (int off = 0; off < T; off += 8) {
                CpuExpertGroup cg;
                cg.fmt = ExpertFmt::TQ2_T; cg.w1_qtype = q1; cg.w2_qtype = q2;
                cg.w1_packed = h_last_w1; cg.w2_packed = h_last_w2;
                cg.count = std::min(8, T - off);
                for (int j = 0; j < cg.count; ++j) { cg.token_idx[j] = off + j; cg.weight[j] = 1.0f; }
                cgrps.push_back(cg);
            }
            std::vector<float> cpu_out((size_t)T * (size_t)L, 0.0f);
            pool.run_groups(cgrps.data(), (int)cgrps.size(), h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

            // GPU on exact-end device allocation (batched + grouped IMMA + grouped DP4A ref)
            uint8_t *d_pool = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
            __nv_bfloat16* d_lat = nullptr;
            float *d_acc = nullptr, *d_wt = nullptr;
            int32_t* d_tok = nullptr;
            GpuExpertGroup* d_grp = nullptr;
            const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
            cudaError_t ce = cudaSuccess;
            auto ck = [&](cudaError_t e) -> bool { if (e != cudaSuccess) { ce = e; return false; } return true; };
            bool g_ok = ck(cudaMalloc(&d_pool, tot_b)) && ck(cudaMemcpy(d_pool, host_pool.ptr, tot_b, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_lat, (size_t)T * (size_t)L * 2)) && ck(cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * (size_t)L * 2, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_acc, (size_t)T * (size_t)L * 4))
                     && ck(cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                     && ck(cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                     && ck(cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I)))
                     && ck(cudaMalloc(&d_tok, (size_t)T * 4)) && ck(cudaMemcpy(d_tok, tok_ids.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_wt, (size_t)T * 4))  && ck(cudaMemcpy(d_wt, weights.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_grp, sizeof(GpuExpertGroup)))
                     && ck(cudaMalloc(&d_p1, (size_t)T * sizeof(void*))) && ck(cudaMalloc(&d_p2, (size_t)T * sizeof(void*)));
            std::vector<float> gpu_bat((size_t)T * (size_t)L, 0.0f);
            std::vector<float> gpu_grp((size_t)T * (size_t)L, 0.0f);
            std::vector<float> gpu_ref((size_t)T * (size_t)L, 0.0f);
            if (g_ok) {
                const uint8_t* d_last_w1 = d_pool + (size_t)(N_EXPS - 1) * exp_b;
                const uint8_t* d_last_w2 = d_last_w1 + w1b;
                std::vector<const uint8_t*> p1v((size_t)T, d_last_w1), p2v((size_t)T, d_last_w2);
                GpuExpertGroup hgrp{d_last_w1, nullptr, d_last_w2, nullptr, 0, T};
                g_ok = ck(cudaMemcpy(d_p1, p1v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice))
                    && ck(cudaMemcpy(d_p2, p2v.data(), (size_t)T * sizeof(void*), cudaMemcpyHostToDevice))
                    && ck(cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice));
                const NcTqDispatch disp = nc_tq_resolve_dispatch(q1, q2);
                if (g_ok) {
                    g_ok = ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                    disp.batched(d_lat, T, d_p1, d_p2, d_tok, d_wt, d_lat_q8, d_inter_q8, d_acc,
                                 T, L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
                    g_ok = g_ok && ck(cudaDeviceSynchronize()) && ck(cudaGetLastError())
                                && ck(cudaMemcpy(gpu_bat.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));

                    g_ok = g_ok && ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                    disp.grouped(d_lat, T, d_grp, 1, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                 L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
                    g_ok = g_ok && ck(cudaDeviceSynchronize()) && ck(cudaGetLastError())
                                && ck(cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));

                    g_ok = g_ok && ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4));
                    nc_tq_experts_gpu_grouped_ref(d_lat, T, d_grp, 1, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                                  L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q1, q2);
                    g_ok = g_ok && ck(cudaDeviceSynchronize()) && ck(cudaGetLastError())
                                && ck(cudaMemcpy(gpu_ref.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));
                }
            }
            if (d_pool) cudaFree(d_pool); if (d_lat) cudaFree(d_lat); if (d_acc) cudaFree(d_acc);
            if (d_lat_q8) cudaFree(d_lat_q8); if (d_glat_q8) cudaFree(d_glat_q8); if (d_inter_q8) cudaFree(d_inter_q8);
            if (d_tok) cudaFree(d_tok); if (d_wt) cudaFree(d_wt); if (d_grp) cudaFree(d_grp);
            if (d_p1) cudaFree(d_p1); if (d_p2) cudaFree(d_p2);

            bnd_ok &= host_edge_ok && g_ok && (ce == cudaSuccess)
                   && (compute_parity_stats(cpu_out.data(), ref_out.data(), ref_out.size()).cos_sim > 0.9995)
                   && (compute_parity_stats(gpu_bat.data(), ref_out.data(), ref_out.size()).cos_sim > 0.999)
                   && (compute_parity_stats(gpu_grp.data(), ref_out.data(), ref_out.size()).cos_sim > 0.999)
                   && (compute_parity_stats(gpu_ref.data(), ref_out.data(), ref_out.size()).cos_sim > 0.999);
        }
        std::printf("[%s] Gyro-S exact end-of-allocation boundary (host guard page + device end)\n",
                    bnd_ok ? "PASS/CHECK" : "FAIL");
        ok &= bnd_ok;
    }

    // 5. Negative tests: wrong bit width, swapped w1/w2 format, and shifted first state MUST fail parity
    {
        const int L = 256, I = 256, T = 9;
        std::mt19937 rng(2026148);
        const size_t w1b_6 = (size_t)I * nc_qtype_row_bytes(NcQuantType::TQK6, L);
        const size_t w2b_7 = (size_t)L * nc_qtype_row_bytes(NcQuantType::TQK7, I);
        // Allocate enough bytes so intentionally-wrong bit-width dispatch never triggers an illegal read
        const size_t pad_w1 = (size_t)I * nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
        const size_t pad_w2 = (size_t)L * nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
        std::vector<uint8_t> w1(pad_w1, 0), w2(pad_w2, 0);
        fill_valid_tq(w1.data(), NcQuantType::TQK6, I, L, rng);
        fill_valid_tq(w2.data(), NcQuantType::TQK7, L, I, rng);

        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<uint16_t> h_lat_bf16((size_t)T * (size_t)L);
        std::vector<float> h_lat_f32((size_t)T * (size_t)L);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[(size_t)i] = f32_to_bf16(nd(rng));
            h_lat_f32[(size_t)i]  = bf16_to_f32(h_lat_bf16[(size_t)i]);
        }
        std::vector<int32_t> tok_ids((size_t)T);
        std::vector<float> weights((size_t)T, 1.0f);
        for (int t = 0; t < T; ++t) tok_ids[(size_t)t] = t;

        std::vector<float> ref_out;
        tq_expert_scalar_ref_qtype(NcQuantType::TQK6, NcQuantType::TQK7, w1.data(), w2.data(),
                                   h_lat_f32.data(), weights.data(),
                                   T, L, I, 16.0f, false, nullptr, false, nullptr, ref_out);

        auto run_gpu_pair = [&](NcQuantType q1, NcQuantType q2, const uint8_t* pw1, const uint8_t* pw2,
                                std::vector<float>& out) -> bool {
            uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
            __nv_bfloat16* d_lat = nullptr;
            float *d_acc = nullptr, *d_wt = nullptr;
            int32_t* d_tok = nullptr;
            GpuExpertGroup* d_grp = nullptr;
            auto ck = [](cudaError_t e) { return e == cudaSuccess; };
            bool g_ok = ck(cudaMalloc(&dw1, pad_w1)) && ck(cudaMemcpy(dw1, pw1, pad_w1, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&dw2, pad_w2)) && ck(cudaMemcpy(dw2, pw2, pad_w2, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_lat, (size_t)T * (size_t)L * 2)) && ck(cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * (size_t)L * 2, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_acc, (size_t)T * (size_t)L * 4)) && ck(cudaMemset(d_acc, 0, (size_t)T * (size_t)L * 4))
                     && ck(cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                     && ck(cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                     && ck(cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I)))
                     && ck(cudaMalloc(&d_tok, (size_t)T * 4)) && ck(cudaMemcpy(d_tok, tok_ids.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_wt, (size_t)T * 4))  && ck(cudaMemcpy(d_wt, weights.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                     && ck(cudaMalloc(&d_grp, sizeof(GpuExpertGroup)));
            out.assign((size_t)T * (size_t)L, 0.0f);
            if (g_ok) {
                GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
                g_ok = ck(cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice));
                nc_tq_experts_gpu_grouped(d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                          d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                          L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q1, q2);
                g_ok = g_ok && ck(cudaDeviceSynchronize())
                            && ck(cudaMemcpy(out.data(), d_acc, (size_t)T * (size_t)L * 4, cudaMemcpyDeviceToHost));
            }
            if (dw1) cudaFree(dw1); if (dw2) cudaFree(dw2); if (d_lat) cudaFree(d_lat); if (d_acc) cudaFree(d_acc);
            if (d_lat_q8) cudaFree(d_lat_q8); if (d_glat_q8) cudaFree(d_glat_q8); if (d_inter_q8) cudaFree(d_inter_q8);
            if (d_tok) cudaFree(d_tok); if (d_wt) cudaFree(d_wt); if (d_grp) cudaFree(d_grp);
            return g_ok;
        };

        std::vector<float> out_right, out_wrong_bw, out_swapped, out_shifted;
        // Control: the right formats must match, so the checks below cannot pass for another reason
        bool neg_ok = run_gpu_pair(NcQuantType::TQK6, NcQuantType::TQK7, w1.data(), w2.data(), out_right);
        const double cos_right = compute_parity_stats(out_right.data(), ref_out.data(), ref_out.size()).cos_sim;
        neg_ok &= (cos_right > 0.999);

        // (a) Wrong bit width: TQK6/TQK7 data run as TQ2_T/TQ2_T
        neg_ok &= run_gpu_pair(NcQuantType::TQ2_T, NcQuantType::TQ2_T, w1.data(), w2.data(), out_wrong_bw);
        const double cos_wrong_bw = compute_parity_stats(out_wrong_bw.data(), ref_out.data(), ref_out.size()).cos_sim;
        neg_ok &= !(cos_wrong_bw >= 0.5);   // wrong scales may give NaN

        // (b) Swapped w1/w2 format: (145, 146) data run as (146, 145)
        neg_ok &= run_gpu_pair(NcQuantType::TQK7, NcQuantType::TQK6, w1.data(), w2.data(), out_swapped);
        const double cos_swapped = compute_parity_stats(out_swapped.data(), ref_out.data(), ref_out.size()).cos_sim;
        neg_ok &= !(cos_swapped >= 0.5);

        // (c) Shifted first state: circularly shift every block's trellis stream by +1 bit
        std::vector<uint8_t> w1_shift = w1;
        const size_t rb1_6 = nc_qtype_row_bytes(NcQuantType::TQK6, L);
        for (int r = 0; r < I; ++r) {
            for (int b = 0; b < L / 128; ++b) {
                uint8_t* qs = w1_shift.data() + (size_t)r * rb1_6 + (size_t)b * 26u + 2u;
                uint8_t carry = (uint8_t)(qs[23] >> 7);
                for (int i = 0; i < 24; ++i) {
                    uint8_t next_c = (uint8_t)(qs[i] >> 7);
                    qs[i] = (uint8_t)((qs[i] << 1) | carry);
                    carry = next_c;
                }
            }
        }
        neg_ok &= run_gpu_pair(NcQuantType::TQK6, NcQuantType::TQK7, w1_shift.data(), w2.data(), out_shifted);
        const double cos_shifted = compute_parity_stats(out_shifted.data(), ref_out.data(), ref_out.size()).cos_sim;
        neg_ok &= !(cos_shifted >= 0.5);
        (void)w1b_6; (void)w2b_7;

        std::printf("[%s] Gyro-S negative checks (right cos=%.4f, wrong_bw cos=%.4f, swapped cos=%.4f, shifted_st0 cos=%.4f)\n",
                    neg_ok ? "PASS/CHECK" : "FAIL", cos_right, cos_wrong_bw, cos_swapped, cos_shifted);
        ok &= neg_ok;
    }

    // 6. Grouped kernel timing at 1024 tokens (L=768, I=4096, 32 groups x 32 tokens = 1024 tasks)
    //    One printed timing line per format: (144,144), (145,146), (146,145).
    {
        const int L = 768, I = 4096, T = 1024, N_GRPS = 32, TOK_PER_GRP = 32;
        const std::pair<NcQuantType, NcQuantType> fmts[3] = {
            {NcQuantType::TQ2_T, NcQuantType::TQ2_T},
            {NcQuantType::TQK6,  NcQuantType::TQK7},
            {NcQuantType::TQK7,  NcQuantType::TQK6},
        };
        std::mt19937 rng(2026149);
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<uint16_t> h_lat_bf16((size_t)T * (size_t)L);
        for (size_t i = 0; i < h_lat_bf16.size(); ++i) h_lat_bf16[i] = f32_to_bf16(nd(rng));
        std::vector<int32_t> h_tok((size_t)T);
        std::vector<float> h_wt((size_t)T, 1.0f);
        for (int t = 0; t < T; ++t) h_tok[(size_t)t] = t;

        __nv_bfloat16* d_lat = nullptr;
        uint8_t *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t* d_tok = nullptr;
        GpuExpertGroup* d_grps = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        auto ck = [](cudaError_t e) { return e == cudaSuccess; };
        bool t_ok = ck(cudaMalloc(&d_lat, (size_t)T * (size_t)L * 2))
                 && ck(cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * (size_t)L * 2, cudaMemcpyHostToDevice))
                 && ck(cudaMalloc(&d_acc, (size_t)T * (size_t)L * 4))
                 && ck(cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                 && ck(cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L)))
                 && ck(cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I)))
                 && ck(cudaMalloc(&d_tok, (size_t)T * 4)) && ck(cudaMemcpy(d_tok, h_tok.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                 && ck(cudaMalloc(&d_wt, (size_t)T * 4))  && ck(cudaMemcpy(d_wt, h_wt.data(), (size_t)T * 4, cudaMemcpyHostToDevice))
                 && ck(cudaMalloc(&d_grps, (size_t)N_GRPS * sizeof(GpuExpertGroup)))
                 && ck(cudaEventCreate(&ev0)) && ck(cudaEventCreate(&ev1));

        for (const auto& pr : fmts) {
            const NcQuantType q1 = pr.first, q2 = pr.second;
            const size_t w1b = (size_t)I * nc_qtype_row_bytes(q1, L);
            const size_t w2b = (size_t)L * nc_qtype_row_bytes(q2, I);
            const size_t exp_b = w1b + w2b;
            std::vector<uint8_t> h_exps((size_t)N_GRPS * exp_b);
            for (int g = 0; g < N_GRPS; ++g) {
                fill_valid_tq(h_exps.data() + (size_t)g * exp_b,       q1, I, L, rng);
                fill_valid_tq(h_exps.data() + (size_t)g * exp_b + w1b, q2, L, I, rng);
            }
            uint8_t* d_exps = nullptr;
            bool f_ok = t_ok && ck(cudaMalloc(&d_exps, h_exps.size()))
                             && ck(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice));
            if (f_ok) {
                std::vector<GpuExpertGroup> hgrps((size_t)N_GRPS);
                for (int g = 0; g < N_GRPS; ++g) {
                    const uint8_t* base = d_exps + (size_t)g * exp_b;
                    hgrps[(size_t)g] = GpuExpertGroup{base, nullptr, base + w1b, nullptr, g * TOK_PER_GRP, TOK_PER_GRP};
                }
                f_ok = ck(cudaMemcpy(d_grps, hgrps.data(), (size_t)N_GRPS * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice));
                const NcTqDispatch disp = nc_tq_resolve_dispatch(q1, q2);
                const int iters = 10;
                float ms_imma = 0.0f, ms_dp4a = 0.0f;
                if (f_ok) {
                    // Warmup + time grouped (IMMA on sm_75+)
                    const uint64_t tc0 = nc_tq_imma_launches();
                    disp.grouped(d_lat, T, d_grps, N_GRPS, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                 L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
                    if (dev_sm75_ok && nc_tq_imma_launches() == tc0) {
                        std::printf("[FAIL] Gyro-S timing (%s,%s): tensor-core kernel did not run\n", nc_qtype_name(q1), nc_qtype_name(q2));
                        f_ok = false;
                    }
                    cudaEventRecord(ev0);
                    for (int it = 0; it < iters; ++it) {
                        disp.grouped(d_lat, T, d_grps, N_GRPS, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                     L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
                    }
                    cudaEventRecord(ev1);
                    cudaEventSynchronize(ev1);
                    cudaEventElapsedTime(&ms_imma, ev0, ev1);
                    ms_imma /= (float)iters;

                    // Warmup + time grouped DP4A reference
                    nc_tq_experts_gpu_grouped_ref(d_lat, T, d_grps, N_GRPS, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                                  L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q1, q2);
                    cudaEventRecord(ev0);
                    for (int it = 0; it < iters; ++it) {
                        nc_tq_experts_gpu_grouped_ref(d_lat, T, d_grps, N_GRPS, T, d_tok, d_wt, d_lat_q8, d_glat_q8, d_inter_q8, d_acc,
                                                      L, I, 16.0f, false, nullptr, false, nullptr, nullptr, q1, q2);
                    }
                    cudaEventRecord(ev1);
                    cudaEventSynchronize(ev1);
                    cudaEventElapsedTime(&ms_dp4a, ev0, ev1);
                    ms_dp4a /= (float)iters;
                }
                const double gb = (double)(N_GRPS * exp_b) / 1e9;
                std::printf("[TIMING] Grouped T=%d (%s,%s) weights=%.2f MB | IMMA=%.3f ms (%.1f GB/s) | DP4A=%.3f ms (%.1f GB/s)\n",
                            T, nc_qtype_name(q1), nc_qtype_name(q2), gb * 1e3,
                            ms_imma, (ms_imma > 0.0f) ? (gb / (ms_imma * 1e-3)) : 0.0,
                            ms_dp4a, (ms_dp4a > 0.0f) ? (gb / (ms_dp4a * 1e-3)) : 0.0);
            }
            if (d_exps) cudaFree(d_exps);
            ok &= f_ok;
        }
        if (ev0) cudaEventDestroy(ev0); if (ev1) cudaEventDestroy(ev1);
        if (d_lat) cudaFree(d_lat); if (d_acc) cudaFree(d_acc);
        if (d_lat_q8) cudaFree(d_lat_q8); if (d_glat_q8) cudaFree(d_glat_q8); if (d_inter_q8) cudaFree(d_inter_q8);
        if (d_tok) cudaFree(d_tok); if (d_wt) cudaFree(d_wt); if (d_grps) cudaFree(d_grps);
    }

    return ok;
#endif
}

namespace strata::nemochonk {
uint64_t nc_nonpipe_gpu_filter_hits() noexcept;
}

static bool test_forward_batch_gpu_filter_parity() {
    bool ok = true;
    struct ScopedFilterEnv {
        std::string key;
        bool had_old = false;
        std::string old_val;
        ScopedFilterEnv(const char* k, const char* v) : key(k) {
            const char* cur = std::getenv(k);
            if (cur != nullptr) { had_old = true; old_val = cur; }
            set_raw(v);
        }
        ~ScopedFilterEnv() {
            if (had_old) set_raw(old_val.c_str());
            else unset_raw();
        }
        void set_raw(const char* v) {
#if defined(_WIN32)
            _putenv_s(key.c_str(), v ? v : "");
#else
            setenv(key.c_str(), v ? v : "", 1);
#endif
        }
        void unset_raw() {
#if defined(_WIN32)
            _putenv_s(key.c_str(), "");
#else
            unsetenv(key.c_str());
#endif
        }
    };

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const uint64_t nonce = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string mp = (tmp_dir / ("nc_fb_gpu_filt_" + std::to_string(nonce) + ".gguf")).string();
    if (!write_mini_gguf_file(mp, 144, 144, 0, false)) {
        std::fprintf(stderr, "[FAIL] forward_batch gpu_filter: write_mini_gguf_file failed\n");
        return false;
    }

    NcEngine eng;
    NcEngineOpts opts;
    opts.model_dir = mp;
    opts.max_ctx = 64;
    opts.max_chunk = 8;
    opts.max_slots = 8;
    opts.quiet = true;
    opts.expert_profile = "off";
    opts.cpu_threads = 2;
    opts.elastic = false;
    opts.cuda_graph = false;

    std::string err;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "[FAIL] forward_batch gpu_filter: NcEngine::load failed: %s\n", err.c_str());
        std::error_code ec;
        std::filesystem::remove(mp, ec);
        return false;
    }

    const int V = eng.config().vocab_size;
    auto reset_all = [&]() {
        for (int s = 0; s < 8; ++s) eng.reset_slot(s);
    };
    auto check_sample_parity = [&](const std::vector<std::pair<float, int>>& cands,
                                   const std::vector<float>& logits,
                                   const NcSamplingParams& sp,
                                   const char* tag) {
        for (uint64_t seed = 101; seed <= 108; ++seed) {
            std::mt19937_64 r_filt(seed), r_full(seed);
            const int t_filt = nc_sample_filtered_cands(cands, sp, r_filt);
            const int t_full = nc_sample_logits(logits.data(), (int)logits.size(), sp, r_full);
            if (t_filt != t_full || r_filt != r_full) {
                std::fprintf(stderr, "[FAIL] forward_batch gpu_filter %s seed=%llu: tok %d vs %d rng_eq=%d\n",
                             tag, (unsigned long long)seed, t_filt, t_full, (int)(r_filt == r_full));
                ok = false;
                return;
            }
        }
    };

    const NcSamplingParams sp{0.85f, 0.90f, 0.05f, 0};

    // 1) B = 1 decode: filter ON vs OFF + stale out_filtered_cands clear when filter not used
    {
        const int tok = 3;
        std::vector<float> logits_on, logits_off;
        std::vector<std::pair<float, int>> cands_on, cands_off;
        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "1");
            reset_all();
            NcBatchItem it;
            it.slot = 0;
            it.token_ids = &tok;
            it.count = 1;
            it.need_full_logits = true;
            it.out_last_logits = &logits_on;
            it.sample_temp = sp.temp;
            it.sample_min_p = sp.min_p;
            it.out_filtered_cands = &cands_on;
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it}, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 ON failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 + 1 || cands_on.empty()) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 ON did not hit filter (h=%llu->%llu cands=%zu)\n",
                             (unsigned long long)h0, (unsigned long long)h1, cands_on.size());
                ok = false;
            }

            // Single item NOT using filter (greedy): must clear stale out_filtered_cands
            std::vector<std::pair<float, int>> stale = cands_on;
            int greedy_id = -1;
            NcBatchItem it_g;
            it_g.slot = 0;
            it_g.token_ids = &tok;
            it_g.count = 1;
            it_g.need_full_logits = false;
            it_g.out_greedy_id = &greedy_id;
            it_g.out_filtered_cands = &stale;
            const uint64_t hg0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it_g}, err) || !stale.empty() ||
                strata::nemochonk::nc_nonpipe_gpu_filter_hits() != hg0) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 greedy did not clear stale cands (size=%zu)\n",
                             stale.size());
                ok = false;
            }

            // Single item NOT using filter (min_p == 0): must clear stale out_filtered_cands
            stale = cands_on;
            std::vector<float> logits_mp0;
            NcBatchItem it_mp0;
            it_mp0.slot = 0;
            it_mp0.token_ids = &tok;
            it_mp0.count = 1;
            it_mp0.need_full_logits = true;
            it_mp0.out_last_logits = &logits_mp0;
            it_mp0.sample_temp = sp.temp;
            it_mp0.sample_min_p = 0.0f;
            it_mp0.out_filtered_cands = &stale;
            const uint64_t hm0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it_mp0}, err) || !stale.empty() || (int)logits_mp0.size() != V ||
                strata::nemochonk::nc_nonpipe_gpu_filter_hits() != hm0) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 min_p=0 did not clear stale cands (size=%zu)\n",
                             stale.size());
                ok = false;
            }
        }
        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "0");
            reset_all();
            cands_off = cands_on; // pre-seed to verify clear when env=0
            NcBatchItem it;
            it.slot = 0;
            it.token_ids = &tok;
            it.count = 1;
            it.need_full_logits = true;
            it.out_last_logits = &logits_off;
            it.sample_temp = sp.temp;
            it.sample_min_p = sp.min_p;
            it.out_filtered_cands = &cands_off;
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it}, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 OFF failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 || !cands_off.empty() || (int)logits_off.size() != V) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 OFF unexpected state (h=%llu->%llu cands=%zu logits=%zu)\n",
                             (unsigned long long)h0, (unsigned long long)h1, cands_off.size(), logits_off.size());
                ok = false;
            }
        }
        if (ok) check_sample_parity(cands_on, logits_off, sp, "B=1");
    }

    // 2) B = 1 with count > max_chunk (13 > 8) and filter wanted
    {
        std::vector<int> long_toks(13);
        for (int i = 0; i < 13; ++i) long_toks[(size_t)i] = (i * 5 + 2) % V;
        std::vector<float> logits_on, logits_off;
        std::vector<std::pair<float, int>> cands_on, cands_off;
        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "1");
            reset_all();
            NcBatchItem it;
            it.slot = 0;
            it.token_ids = long_toks.data();
            it.count = (int)long_toks.size();
            it.need_full_logits = true;
            it.out_last_logits = &logits_on;
            it.sample_temp = sp.temp;
            it.sample_min_p = sp.min_p;
            it.out_filtered_cands = &cands_on;
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it}, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 count>max_chunk ON failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 + 1 || cands_on.empty()) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 count>max_chunk ON did not hit filter (h=%llu->%llu cands=%zu)\n",
                             (unsigned long long)h0, (unsigned long long)h1, cands_on.size());
                ok = false;
            }
        }
        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "0");
            reset_all();
            NcBatchItem it;
            it.slot = 0;
            it.token_ids = long_toks.data();
            it.count = (int)long_toks.size();
            it.need_full_logits = true;
            it.out_last_logits = &logits_off;
            it.sample_temp = sp.temp;
            it.sample_min_p = sp.min_p;
            it.out_filtered_cands = &cands_off;
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch({it}, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 count>max_chunk OFF failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 || !cands_off.empty() || (int)logits_off.size() != V) {
                std::fprintf(stderr, "[FAIL] forward_batch B=1 count>max_chunk OFF unexpected state\n");
                ok = false;
            }
        }
        if (ok) check_sample_parity(cands_on, logits_off, sp, "B=1_long");
    }

    // 3) B = 8 mixed batch: slot 0 greedy, slot 1 min_p==0, slots 2..7 filtered
    {
        constexpr int B = 8;
        int toks[B];
        for (int i = 0; i < B; ++i) toks[i] = (i * 3 + 1) % V;

        int greedy_on = -1, greedy_off = -1;
        std::vector<std::vector<float>> logits_on(B), logits_off(B);
        std::vector<std::vector<std::pair<float, int>>> cands_on(B), cands_off(B);

        auto build_items = [&](int& g_out,
                               std::vector<std::vector<float>>& l_out,
                               std::vector<std::vector<std::pair<float, int>>>& c_out) {
            std::vector<NcBatchItem> items(B);
            for (int i = 0; i < B; ++i) {
                c_out[(size_t)i] = {{1.0f, 0}}; // pre-seed stale entry to verify clear
                items[(size_t)i].slot = i;
                items[(size_t)i].token_ids = &toks[i];
                items[(size_t)i].count = 1;
                items[(size_t)i].out_filtered_cands = &c_out[(size_t)i];
                if (i == 0) {
                    items[(size_t)i].need_full_logits = false;
                    items[(size_t)i].out_greedy_id = &g_out;
                } else if (i == 1) {
                    items[(size_t)i].need_full_logits = true;
                    items[(size_t)i].out_last_logits = &l_out[(size_t)i];
                    items[(size_t)i].sample_temp = sp.temp;
                    items[(size_t)i].sample_min_p = 0.0f;
                } else {
                    items[(size_t)i].need_full_logits = true;
                    items[(size_t)i].out_last_logits = &l_out[(size_t)i];
                    items[(size_t)i].sample_temp = sp.temp;
                    items[(size_t)i].sample_min_p = sp.min_p;
                }
            }
            return items;
        };

        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "1");
            reset_all();
            auto items = build_items(greedy_on, logits_on, cands_on);
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch(items, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=8 ON failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 + 6) {
                std::fprintf(stderr, "[FAIL] forward_batch B=8 ON hit count expected +6, got %llu->%llu\n",
                             (unsigned long long)h0, (unsigned long long)h1);
                ok = false;
            }
            if (!cands_on[0].empty() || !cands_on[1].empty() || (int)logits_on[1].size() != V) {
                std::fprintf(stderr, "[FAIL] forward_batch B=8 ON non-filtered items not cleared\n");
                ok = false;
            }
            for (int i = 2; i < B; ++i) {
                if (cands_on[(size_t)i].empty()) {
                    std::fprintf(stderr, "[FAIL] forward_batch B=8 ON slot %d cands empty\n", i);
                    ok = false;
                }
            }
        }
        {
            ScopedFilterEnv guard("STRATA_NC_GPU_FILTER", "0");
            reset_all();
            auto items = build_items(greedy_off, logits_off, cands_off);
            const uint64_t h0 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (!eng.forward_batch(items, err)) {
                std::fprintf(stderr, "[FAIL] forward_batch B=8 OFF failed: %s\n", err.c_str());
                ok = false;
            }
            const uint64_t h1 = strata::nemochonk::nc_nonpipe_gpu_filter_hits();
            if (h1 != h0 || greedy_off != greedy_on) {
                std::fprintf(stderr, "[FAIL] forward_batch B=8 OFF mismatch (h=%llu->%llu greedy=%d vs %d)\n",
                             (unsigned long long)h0, (unsigned long long)h1, greedy_off, greedy_on);
                ok = false;
            }
            for (int i = 0; i < B; ++i) {
                if (!cands_off[(size_t)i].empty()) {
                    std::fprintf(stderr, "[FAIL] forward_batch B=8 OFF slot %d cands not empty\n", i);
                    ok = false;
                }
            }
        }
        if (ok) {
            for (int i = 2; i < B; ++i) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "B=8_slot%d", i);
                check_sample_parity(cands_on[(size_t)i], logits_off[(size_t)i], sp, tag);
            }
        }
    }

    eng.unload();
    std::error_code ec;
    std::filesystem::remove(mp, ec);
    std::printf("[%s] forward_batch GPU filter parity (B=1, B=1 long, B=8 mixed, hits=%llu)\n",
                ok ? "PASS" : "FAIL", (unsigned long long)strata::nemochonk::nc_nonpipe_gpu_filter_hits());
    return ok;
}

// ============================================================================
// Task K: GPU-side MoE routing (nc_moe_route_t1_tasks / nc_moe_route_group +
// NcEngine end-to-end parity, counters, and VRAM-eviction fallback).
// ============================================================================
struct ScopedEnvVar {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnvVar(const char* k, const char* v) : key(k) {
        const char* cur = std::getenv(k);
        if (cur != nullptr) { had_old = true; old_val = cur; }
        set_raw(v);
    }
    ~ScopedEnvVar() {
        if (had_old) set_raw(old_val.c_str());
        else unset_raw();
    }
    void set_raw(const char* v) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), v ? v : "");
#else
        setenv(key.c_str(), v ? v : "", 1);
#endif
    }
    void unset_raw() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

static bool test_moe_gpu_route() {
    bool ok = true;

    // ------------------------------------------------------------------------
    // Part 1: Grouping kernel (nc_moe_route_group) and T=1 task kernel
    // (nc_moe_route_t1_tasks) against exact host reference.
    // ------------------------------------------------------------------------
    {
        bool k_ok = true;
        auto chk = [&](cudaError_t ce, const char* what) -> bool {
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route CUDA error at %s: %s\n", what, cudaGetErrorString(ce));
                k_ok = false;
                return false;
            }
            return true;
        };

        const int E = 512;
        const int K = 10;
        const int MAX_N = 8 * K; // 80 <= 128

        std::vector<const uint8_t*> h_w1_tbl((size_t)E);
        std::vector<const uint8_t*> h_w2_tbl((size_t)E);
        for (int e = 0; e < E; ++e) {
            h_w1_tbl[(size_t)e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x100000u + (uintptr_t)e * 0x100u));
            h_w2_tbl[(size_t)e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x200000u + (uintptr_t)e * 0x100u));
        }

        const uint8_t** d_w1_tbl = nullptr;
        const uint8_t** d_w2_tbl = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        const uint8_t** d_t1_w1 = nullptr;
        const uint8_t** d_t1_w2 = nullptr;
        int32_t* d_t1_tok = nullptr;
        float* d_t1_wt = nullptr;
        GpuExpertGroup* d_groups = nullptr;
        int32_t* d_tok_ids = nullptr;
        float* d_grp_wts = nullptr;
        int32_t* d_n_groups = nullptr;

        bool alloc_ok =
            chk(cudaMalloc(&d_w1_tbl, (size_t)E * sizeof(const uint8_t*)), "malloc d_w1_tbl") &&
            chk(cudaMalloc(&d_w2_tbl, (size_t)E * sizeof(const uint8_t*)), "malloc d_w2_tbl") &&
            chk(cudaMalloc(&d_ids, (size_t)MAX_N * sizeof(int32_t)), "malloc d_ids") &&
            chk(cudaMalloc(&d_wts, (size_t)MAX_N * sizeof(float)), "malloc d_wts") &&
            chk(cudaMalloc(&d_t1_w1, (size_t)K * sizeof(const uint8_t*)), "malloc d_t1_w1") &&
            chk(cudaMalloc(&d_t1_w2, (size_t)K * sizeof(const uint8_t*)), "malloc d_t1_w2") &&
            chk(cudaMalloc(&d_t1_tok, (size_t)K * sizeof(int32_t)), "malloc d_t1_tok") &&
            chk(cudaMalloc(&d_t1_wt, (size_t)K * sizeof(float)), "malloc d_t1_wt") &&
            chk(cudaMalloc(&d_groups, (size_t)MAX_N * sizeof(GpuExpertGroup)), "malloc d_groups") &&
            chk(cudaMalloc(&d_tok_ids, (size_t)MAX_N * sizeof(int32_t)), "malloc d_tok_ids") &&
            chk(cudaMalloc(&d_grp_wts, (size_t)MAX_N * sizeof(float)), "malloc d_grp_wts") &&
            chk(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc d_n_groups") &&
            chk(cudaMemcpy(d_w1_tbl, h_w1_tbl.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice), "h2d w1_tbl") &&
            chk(cudaMemcpy(d_w2_tbl, h_w2_tbl.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice), "h2d w2_tbl");

        if (alloc_ok) {
            // 1a. T == 1 task kernel (valid + out-of-range IDs)
            {
                std::vector<int32_t> ids = { 511, 0, 42, -1, 512, 17, 300, 99, 7, 255 };
                std::vector<float> wts = { 0.11f, 0.12f, 0.09f, 0.08f, 0.07f, 0.15f, 0.10f, 0.06f, 0.13f, 0.09f };
                chk(cudaMemcpy(d_ids, ids.data(), (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice), "t1 h2d ids");
                chk(cudaMemcpy(d_wts, wts.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d wts");
                nc_moe_route_t1_tasks(d_ids, d_wts, d_w1_tbl, d_w2_tbl, E, K,
                                      d_t1_w1, d_t1_w2, d_t1_tok, d_t1_wt, nullptr);
                chk(cudaDeviceSynchronize(), "t1 sync");

                std::vector<const uint8_t*> out_w1((size_t)K), out_w2((size_t)K);
                std::vector<int32_t> out_tok((size_t)K);
                std::vector<float> out_wt((size_t)K);
                chk(cudaMemcpy(out_w1.data(), d_t1_w1, (size_t)K * sizeof(const uint8_t*), cudaMemcpyDeviceToHost), "t1 d2h w1");
                chk(cudaMemcpy(out_w2.data(), d_t1_w2, (size_t)K * sizeof(const uint8_t*), cudaMemcpyDeviceToHost), "t1 d2h w2");
                chk(cudaMemcpy(out_tok.data(), d_t1_tok, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost), "t1 d2h tok");
                chk(cudaMemcpy(out_wt.data(), d_t1_wt, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost), "t1 d2h wt");

                for (int k = 0; k < K; ++k) {
                    const bool valid = (ids[(size_t)k] >= 0 && ids[(size_t)k] < E);
                    const int ee = valid ? ids[(size_t)k] : 0;
                    const float ew = valid ? wts[(size_t)k] : 0.0f;
                    if (out_w1[(size_t)k] != h_w1_tbl[(size_t)ee] ||
                        out_w2[(size_t)k] != h_w2_tbl[(size_t)ee] ||
                        out_tok[(size_t)k] != 0 ||
                        std::memcmp(&out_wt[(size_t)k], &ew, sizeof(float)) != 0) {
                        std::fprintf(stderr, "[FAIL] nc_moe_route_t1_tasks mismatch at k=%d\n", k);
                        k_ok = false;
                        break;
                    }
                }
            }

            // 1b. Grouping kernel for T = 1..8, max_group_size in {4, 8}, many shared / no shared / invalid IDs
            std::mt19937 rng(0x5A17C0DEu);
            for (int T = 1; T <= 8 && k_ok; ++T) {
                const int N = T * K;
                for (int max_g : {4, 8}) {
                    for (int pat = 0; pat < 3 && k_ok; ++pat) {
                        std::vector<int32_t> h_ids((size_t)N);
                        std::vector<float> h_wts((size_t)N);
                        for (int i = 0; i < N; ++i) {
                            h_wts[(size_t)i] = 0.05f + 0.01f * (float)((i * 7 + pat * 3 + T) % 19);
                        }
                        if (pat == 0) {
                            // Many shared experts (hot pool of 4 experts)
                            const int hot[4] = { 5, 128, 301, 510 };
                            for (int i = 0; i < N; ++i) h_ids[(size_t)i] = hot[rng() % 4];
                        } else if (pat == 1) {
                            // No shared experts (all N distinct, shuffled)
                            std::vector<int32_t> perm((size_t)E);
                            for (int e = 0; e < E; ++e) perm[(size_t)e] = e;
                            std::shuffle(perm.begin(), perm.end(), rng);
                            for (int i = 0; i < N; ++i) h_ids[(size_t)i] = perm[(size_t)i];
                        } else {
                            // Mixed shared + out-of-range IDs
                            for (int i = 0; i < N; ++i) {
                                int r = (int)(rng() % 12);
                                if (r == 0) h_ids[(size_t)i] = -1;
                                else if (r == 1) h_ids[(size_t)i] = E;
                                else h_ids[(size_t)i] = (int)(rng() % 8) * 13;
                            }
                        }

                        // Host reference (exact nc_engine.cu order: ascending e, ascending (t, k), split by max_g)
                        std::vector<std::vector<std::pair<int32_t, float>>> buckets((size_t)E);
                        for (int t = 0; t < T; ++t) {
                            for (int k = 0; k < K; ++k) {
                                const int32_t e = h_ids[(size_t)(t * K + k)];
                                if (e < 0 || e >= E) continue;
                                buckets[(size_t)e].push_back({t, h_wts[(size_t)(t * K + k)]});
                            }
                        }
                        std::vector<GpuExpertGroup> ref_groups;
                        std::vector<int32_t> ref_tok_ids;
                        std::vector<float> ref_wts;
                        for (int e = 0; e < E; ++e) {
                            const auto& b = buckets[(size_t)e];
                            if (b.empty()) continue;
                            for (size_t off = 0; off < b.size(); off += (size_t)max_g) {
                                const size_t cnt = std::min((size_t)max_g, b.size() - off);
                                GpuExpertGroup grp;
                                grp.w1_packed  = h_w1_tbl[(size_t)e];
                                grp.w1_scale   = nullptr;
                                grp.w2_packed  = h_w2_tbl[(size_t)e];
                                grp.w2_scale   = nullptr;
                                grp.tok_offset = (int32_t)ref_tok_ids.size();
                                grp.count      = (int32_t)cnt;
                                ref_groups.push_back(grp);
                                for (size_t j = 0; j < cnt; ++j) {
                                    ref_tok_ids.push_back(b[off + j].first);
                                    ref_wts.push_back(b[off + j].second);
                                }
                            }
                        }
                        while ((int)ref_tok_ids.size() < N) {
                            ref_tok_ids.push_back(0);
                            ref_wts.push_back(0.0f);
                        }

                        // Pre-poison device outputs to verify trailing empty groups are zeroed
                        std::vector<GpuExpertGroup> poison((size_t)N);
                        for (int i = 0; i < N; ++i) {
                            poison[(size_t)i].w1_packed = h_w1_tbl[0];
                            poison[(size_t)i].w2_packed = h_w2_tbl[0];
                            poison[(size_t)i].tok_offset = 777;
                            poison[(size_t)i].count = 99;
                        }
                        chk(cudaMemcpy(d_groups, poison.data(), (size_t)N * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "poison groups");
                        chk(cudaMemcpy(d_ids, h_ids.data(), (size_t)N * sizeof(int32_t), cudaMemcpyHostToDevice), "grp h2d ids");
                        chk(cudaMemcpy(d_wts, h_wts.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice), "grp h2d wts");

                        nc_moe_route_group(d_ids, d_wts, d_w1_tbl, d_w2_tbl, T, E, K, max_g,
                                           d_groups, d_tok_ids, d_grp_wts, d_n_groups, nullptr);
                        chk(cudaDeviceSynchronize(), "grp sync");

                        int32_t got_ng = -1;
                        std::vector<GpuExpertGroup> got_groups((size_t)N);
                        std::vector<int32_t> got_tok_ids((size_t)N);
                        std::vector<float> got_wts((size_t)N);
                        chk(cudaMemcpy(&got_ng, d_n_groups, sizeof(int32_t), cudaMemcpyDeviceToHost), "grp d2h ng");
                        chk(cudaMemcpy(got_groups.data(), d_groups, (size_t)N * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost), "grp d2h groups");
                        chk(cudaMemcpy(got_tok_ids.data(), d_tok_ids, (size_t)N * sizeof(int32_t), cudaMemcpyDeviceToHost), "grp d2h tok_ids");
                        chk(cudaMemcpy(got_wts.data(), d_grp_wts, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost), "grp d2h wts");

                        if (got_ng != (int32_t)ref_groups.size()) {
                            std::fprintf(stderr, "[FAIL] nc_moe_route_group n_groups mismatch T=%d max_g=%d pat=%d: got=%d ref=%zu\n",
                                         T, max_g, pat, got_ng, ref_groups.size());
                            k_ok = false;
                            break;
                        }
                        for (int g = 0; g < got_ng; ++g) {
                            const auto& a = got_groups[(size_t)g];
                            const auto& b = ref_groups[(size_t)g];
                            if (a.w1_packed != b.w1_packed || a.w2_packed != b.w2_packed ||
                                a.w1_scale != nullptr || a.w2_scale != nullptr ||
                                a.tok_offset != b.tok_offset || a.count != b.count) {
                                std::fprintf(stderr, "[FAIL] nc_moe_route_group group[%d] mismatch T=%d max_g=%d pat=%d\n",
                                             g, T, max_g, pat);
                                k_ok = false;
                                break;
                            }
                        }
                        for (int g = got_ng; g < N && k_ok; ++g) {
                            if (got_groups[(size_t)g].count != 0) {
                                std::fprintf(stderr, "[FAIL] nc_moe_route_group pad group[%d].count=%d (want 0) T=%d max_g=%d pat=%d\n",
                                             g, got_groups[(size_t)g].count, T, max_g, pat);
                                k_ok = false;
                                break;
                            }
                        }
                        for (int i = 0; i < N && k_ok; ++i) {
                            if (got_tok_ids[(size_t)i] != ref_tok_ids[(size_t)i] ||
                                std::memcmp(&got_wts[(size_t)i], &ref_wts[(size_t)i], sizeof(float)) != 0) {
                                std::fprintf(stderr, "[FAIL] nc_moe_route_group tok/wt mismatch at i=%d T=%d max_g=%d pat=%d\n",
                                             i, T, max_g, pat);
                                k_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (d_w1_tbl)   cudaFree(d_w1_tbl);
        if (d_w2_tbl)   cudaFree(d_w2_tbl);
        if (d_ids)      cudaFree(d_ids);
        if (d_wts)      cudaFree(d_wts);
        if (d_t1_w1)    cudaFree(d_t1_w1);
        if (d_t1_w2)    cudaFree(d_t1_w2);
        if (d_t1_tok)   cudaFree(d_t1_tok);
        if (d_t1_wt)    cudaFree(d_t1_wt);
        if (d_groups)   cudaFree(d_groups);
        if (d_tok_ids)  cudaFree(d_tok_ids);
        if (d_grp_wts)  cudaFree(d_grp_wts);
        if (d_n_groups) cudaFree(d_n_groups);

        std::printf("[%s] GPU MoE route kernels (T=1 tasks + T=1..8 grouping vs host)\n", k_ok ? "PASS" : "FAIL");
        ok &= k_ok;
    }

    // ------------------------------------------------------------------------
    // Part 2 & 3: Complete engine steps (T=1, T=2..8, forward_batch) comparing
    // old vs new path on synthetic TQ2_T model + VRAM-eviction fallback.
    // ------------------------------------------------------------------------
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const uint64_t nonce = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string mp = (tmp_dir / ("nc_gpu_route_" + std::to_string(nonce) + ".gguf")).string();
    const int L_m = 256, I_m = 256, E_m = 8, E_used = 2;
    const bool w_ok = write_mini_gguf_file(mp, 144, 144, 1, false, L_m, I_m, E_m, E_used, 0x900D5EEDu);
    if (!w_ok) {
        std::fprintf(stderr, "[FAIL] test_moe_gpu_route: write_mini_gguf_file failed\n");
        return false;
    }

    struct StepSnap {
        std::vector<float> logits;
        NcStats stats;
        std::vector<uint64_t> prof_hits;
        std::vector<uint32_t> exp_hits;
        std::vector<uint64_t> slot_use;
    };
    struct EngineRun {
        bool ok = false;
        std::string err;
        StepSnap t1;
        StepSnap t2;
        StepSnap t3;
        StepSnap t4;
        StepSnap t8;
        StepSnap batch4;
        std::vector<std::vector<float>> batch4_logits;
    };

    auto make_opts = [&]() {
        NcEngineOpts opts;
        opts.model_dir = mp;
        opts.max_ctx = 64;
        opts.max_chunk = 64;
        opts.max_slots = 4;
        opts.quiet = true;
        opts.expert_profile = "off";
        opts.cpu_threads = 2;
        opts.promote_thresh = 1 << 30;
        opts.cuda_graph = false;
        opts.elastic = false;
        return opts;
    };

    auto capture_snap = [](const NcEngine& eng, const std::vector<float>& lg, StepSnap& out) -> bool {
        out.logits = lg;
        out.stats = eng.stats();
        return eng.debug_moe_layer_counters(0, &out.prof_hits, &out.exp_hits, &out.slot_use);
    };

    auto run_seq = [&](const char* gpu_route_env, const char* expert_stream_env = nullptr, int delay_ms = 0) -> EngineRun {
        EngineRun res;
        ScopedEnvVar guard("STRATA_NC_GPU_ROUTE", gpu_route_env);
        std::unique_ptr<ScopedEnvVar> es_guard;
        if (expert_stream_env) es_guard = std::make_unique<ScopedEnvVar>("STRATA_NC_EXPERT_STREAM", expert_stream_env);
        NcEngine eng;
        NcEngineOpts opts = make_opts();
        if (!eng.load(opts, res.err)) return res;
        if (delay_ms != 0) eng.debug_set_expert_stream_delay_ms(delay_ms);

        std::vector<float> lg;
        int top = -1;

        // T = 1
        const int tok1[1] = { 5 };
        if (!eng.forward_tokens(tok1, 1, true, &lg, &top, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, lg, res.t1)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        // T = 2
        const int tok2[2] = { 7, 13 };
        lg.clear(); top = -1;
        if (!eng.forward_tokens(tok2, 2, true, &lg, &top, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, lg, res.t2)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        // T = 3
        const int tok3[3] = { 6, 15, 22 };
        lg.clear(); top = -1;
        if (!eng.forward_tokens(tok3, 3, true, &lg, &top, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, lg, res.t3)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        // T = 4
        const int tok4[4] = { 3, 11, 19, 27 };
        lg.clear(); top = -1;
        if (!eng.forward_tokens(tok4, 4, true, &lg, &top, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, lg, res.t4)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        // T = 8
        const int tok8[8] = { 1, 2, 4, 8, 16, 21, 25, 30 };
        lg.clear(); top = -1;
        if (!eng.forward_tokens(tok8, 8, true, &lg, &top, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, lg, res.t8)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        // forward_batch across 4 slots (T = 4)
        for (int s = 0; s < 4; ++s) eng.reset_slot(s);
        const int btoks[4] = { 2, 9, 14, 23 };
        res.batch4_logits.assign(4, {});
        std::vector<NcBatchItem> items(4);
        for (int s = 0; s < 4; ++s) {
            items[(size_t)s].slot = s;
            items[(size_t)s].token_ids = &btoks[s];
            items[(size_t)s].count = 1;
            items[(size_t)s].need_full_logits = true;
            items[(size_t)s].out_last_logits = &res.batch4_logits[(size_t)s];
        }
        if (!eng.forward_batch(items, res.err)) { eng.unload(); return res; }
        if (!capture_snap(eng, res.batch4_logits[0], res.batch4)) { res.err = "debug_moe_layer_counters(0) failed"; eng.unload(); return res; }

        eng.unload();
        res.ok = true;
        return res;
    };

    const EngineRun old_a = run_seq("0");
    const EngineRun old_b = run_seq("0");
    const EngineRun new_r = run_seq("1");

    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs_ref) -> float {
        max_abs_ref = 0.0f;
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
            max_abs_ref = std::max(max_abs_ref, std::fabs(b[i]));
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };

    auto check_counters = [&](const StepSnap& a, const StepSnap& b, const char* tag) -> bool {
        const bool match =
            a.stats.total_expert_lookups == b.stats.total_expert_lookups &&
            a.stats.vram_expert_hits     == b.stats.vram_expert_hits &&
            a.stats.cpu_expert_misses    == b.stats.cpu_expert_misses &&
            a.prof_hits == b.prof_hits &&
            a.exp_hits  == b.exp_hits &&
            a.slot_use  == b.slot_use;
        if (!match) {
            std::fprintf(stderr,
                         "[FAIL] moe_gpu_route %s counters mismatch: lookups=%llu/%llu hits=%llu/%llu misses=%llu/%llu\n",
                         tag,
                         (unsigned long long)a.stats.total_expert_lookups, (unsigned long long)b.stats.total_expert_lookups,
                         (unsigned long long)a.stats.vram_expert_hits,     (unsigned long long)b.stats.vram_expert_hits,
                         (unsigned long long)a.stats.cpu_expert_misses,    (unsigned long long)b.stats.cpu_expert_misses);
        }
        return match;
    };

    bool seq_ok = old_a.ok && old_b.ok && new_r.ok;
    if (!seq_ok) {
        std::fprintf(stderr, "[FAIL] moe_gpu_route engine run failed: old_a='%s' old_b='%s' new='%s'\n",
                     old_a.err.c_str(), old_b.err.c_str(), new_r.err.c_str());
    } else {
        // Check gpu_route_layers counter (must fire on CUDA, stay 0 on STRATA_NC_GPU_ROUTE=0 and HIP)
#if defined(STRATA_USE_HIP)
        const uint64_t exp_t1 = 0, exp_t2 = 0, exp_t3 = 0, exp_t4 = 0, exp_t8 = 0, exp_b4 = 0;
#else
        const uint64_t exp_t1 = 1, exp_t2 = 2, exp_t3 = 3, exp_t4 = 4, exp_t8 = 5, exp_b4 = 6;
#endif
        if (old_a.batch4.stats.gpu_route_layers != 0 ||
            new_r.t1.stats.gpu_route_layers != exp_t1 ||
            new_r.t2.stats.gpu_route_layers != exp_t2 ||
            new_r.t3.stats.gpu_route_layers != exp_t3 ||
            new_r.t4.stats.gpu_route_layers != exp_t4 ||
            new_r.t8.stats.gpu_route_layers != exp_t8 ||
            new_r.batch4.stats.gpu_route_layers != exp_b4) {
            std::fprintf(stderr,
                         "[FAIL] moe_gpu_route gpu_route_layers unexpected: old=%llu new=[%llu,%llu,%llu,%llu,%llu]\n",
                         (unsigned long long)old_a.batch4.stats.gpu_route_layers,
                         (unsigned long long)new_r.t1.stats.gpu_route_layers,
                         (unsigned long long)new_r.t2.stats.gpu_route_layers,
                         (unsigned long long)new_r.t4.stats.gpu_route_layers,
                         (unsigned long long)new_r.t8.stats.gpu_route_layers,
                         (unsigned long long)new_r.batch4.stats.gpu_route_layers);
            seq_ok = false;
        }

        // T == 1 must be bit-identical
        if (new_r.t1.logits.size() != old_a.t1.logits.size() ||
            std::memcmp(new_r.t1.logits.data(), old_a.t1.logits.data(), new_r.t1.logits.size() * sizeof(float)) != 0) {
            float ref_abs = 0.0f;
            const float md = max_abs_diff(new_r.t1.logits, old_a.t1.logits, ref_abs);
            std::fprintf(stderr, "[FAIL] moe_gpu_route T=1 not bit-identical (max_diff=%g)\n", md);
            seq_ok = false;
        }
        seq_ok &= check_counters(new_r.t1, old_a.t1, "T=1");

        // T = 2, 4, 8 within old-path self-run jitter (or tight atomicAdd floor)
        auto check_t_gt1 = [&](const StepSnap& nw, const StepSnap& oa, const StepSnap& ob, const char* tag) {
            float ref_abs = 0.0f, jitter_abs = 0.0f;
            const float jitter = max_abs_diff(oa.logits, ob.logits, jitter_abs);
            const float diff   = max_abs_diff(nw.logits, oa.logits, ref_abs);
            const float tol    = std::max(jitter * 2.0f, 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, ref_abs));
            if (!(diff <= tol)) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route %s logits diff=%g > tol=%g (old_self_jitter=%g)\n",
                             tag, diff, tol, jitter);
                seq_ok = false;
            }
            seq_ok &= check_counters(nw, oa, tag);
        };
        check_t_gt1(new_r.t2, old_a.t2, old_b.t2, "T=2");
        check_t_gt1(new_r.t3, old_a.t3, old_b.t3, "T=3");
        check_t_gt1(new_r.t4, old_a.t4, old_b.t4, "T=4");
        check_t_gt1(new_r.t8, old_a.t8, old_b.t8, "T=8");

        // forward_batch B=4 logits + counters
        for (int s = 0; s < 4; ++s) {
            float ref_abs = 0.0f, jitter_abs = 0.0f;
            const float jitter = max_abs_diff(old_a.batch4_logits[(size_t)s], old_b.batch4_logits[(size_t)s], jitter_abs);
            const float diff   = max_abs_diff(new_r.batch4_logits[(size_t)s], old_a.batch4_logits[(size_t)s], ref_abs);
            const float tol    = std::max(jitter * 2.0f, 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, ref_abs));
            if (!(diff <= tol)) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route batch4 slot=%d diff=%g > tol=%g\n", s, diff, tol);
                seq_ok = false;
            }
        }
        seq_ok &= check_counters(new_r.batch4, old_a.batch4, "batch4");
    }
    std::printf("[%s] GPU MoE route synthetic model parity (T=1 bit-exact, T=2..8 + batch4 + counters)\n",
                seq_ok ? "PASS" : "FAIL");
    ok &= seq_ok;

    // ------------------------------------------------------------------------
    // Part 3: Evict one expert from VRAM -> old path runs again, results match.
    // ------------------------------------------------------------------------
    bool evict_ok = true;
    {
        // Each load measures the PCIe speed; near the 10 GB/s limit the two engines could run the evicted expert on
        // different devices, so the choice is fixed here.
        ScopedEnvVar cold_dec("STRATA_NC_COLD_GPU", "0");
        NcEngine eng_old, eng_new;
        std::string e_old, e_new;
        {
            ScopedEnvVar g0("STRATA_NC_GPU_ROUTE", "0");
            evict_ok &= eng_old.load(make_opts(), e_old);
        }
        {
            ScopedEnvVar g1("STRATA_NC_GPU_ROUTE", "1");
            evict_ok &= eng_new.load(make_opts(), e_new);
        }
        if (!evict_ok) {
            std::fprintf(stderr, "[FAIL] moe_gpu_route eviction load failed: old='%s' new='%s'\n",
                         e_old.c_str(), e_new.c_str());
        } else {
            // Confirm GPU route runs before eviction (on CUDA) and find an expert that was actually picked
            const int probe_tok[1] = { 5 };
            std::vector<float> lg_probe;
            int top_probe = -1;
            evict_ok &= eng_new.forward_tokens(probe_tok, 1, true, &lg_probe, &top_probe, e_new);
#if !defined(STRATA_USE_HIP)
            if (eng_new.stats().gpu_route_layers != 1) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route pre-evict gpu_route_layers=%llu (want 1)\n",
                             (unsigned long long)eng_new.stats().gpu_route_layers);
                evict_ok = false;
            }
#endif
            std::vector<uint64_t> ph, su;
            std::vector<uint32_t> eh;
            int evict_e = 0;
            if (eng_new.debug_moe_layer_counters(0, &ph, &eh, &su)) {
                for (int e = 0; e < (int)ph.size(); ++e) {
                    if (ph[(size_t)e] > 0) { evict_e = e; break; }
                }
            }

            // Evict the same expert from both engines and reset state/stats
            evict_ok &= eng_old.debug_evict_moe_expert(0, evict_e, e_old);
            evict_ok &= eng_new.debug_evict_moe_expert(0, evict_e, e_new);
            eng_old.reset_state(); eng_old.reset_stats();
            eng_new.reset_state(); eng_new.reset_stats();

            // Step T = 1 after eviction: must take old path (gpu_route_layers == 0), bit-identical logits
            std::vector<float> lg_o1, lg_n1;
            int top_o1 = -1, top_n1 = -1;
            evict_ok &= eng_old.forward_tokens(probe_tok, 1, true, &lg_o1, &top_o1, e_old);
            evict_ok &= eng_new.forward_tokens(probe_tok, 1, true, &lg_n1, &top_n1, e_new);

            if (eng_new.stats().gpu_route_layers != 0) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route post-evict T=1 still took GPU route (%llu)\n",
                             (unsigned long long)eng_new.stats().gpu_route_layers);
                evict_ok = false;
            }
            if (lg_o1.size() != lg_n1.size() ||
                std::memcmp(lg_o1.data(), lg_n1.data(), lg_o1.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route post-evict T=1 logits differ\n");
                evict_ok = false;
            }

            // Step T = 4 after eviction: must stay on old path and match
            const int tok4[4] = { 3, 11, 19, 27 };
            std::vector<float> lg_o4, lg_n4;
            int top_o4 = -1, top_n4 = -1;
            evict_ok &= eng_old.forward_tokens(tok4, 4, true, &lg_o4, &top_o4, e_old);
            evict_ok &= eng_new.forward_tokens(tok4, 4, true, &lg_n4, &top_n4, e_new);

            if (eng_new.stats().gpu_route_layers != 0) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route post-evict T=4 still took GPU route (%llu)\n",
                             (unsigned long long)eng_new.stats().gpu_route_layers);
                evict_ok = false;
            }
            float ref_abs = 0.0f;
            const float diff4 = max_abs_diff(lg_n4, lg_o4, ref_abs);
            const float tol4  = 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, ref_abs);
            if (!(diff4 <= tol4)) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route post-evict T=4 logits diff=%g > tol=%g\n", diff4, tol4);
                evict_ok = false;
            }
            if (eng_new.stats().total_expert_lookups != eng_old.stats().total_expert_lookups ||
                eng_new.stats().vram_expert_hits     != eng_old.stats().vram_expert_hits ||
                eng_new.stats().cpu_expert_misses    != eng_old.stats().cpu_expert_misses) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route post-evict stats mismatch\n");
                evict_ok = false;
            }
        }
        eng_old.unload();
        eng_new.unload();
    }
    std::printf("[%s] GPU MoE route VRAM eviction fallback (gpu_route_layers==0, parity preserved)\n",
                evict_ok ? "PASS" : "FAIL");
    ok &= evict_ok;

    // ------------------------------------------------------------------------
    // Part 4: Early-abort / error path clears pending_route_ids so the next
    // step does not count lookups or hits from the aborted step.
    // ------------------------------------------------------------------------
    bool abort_ok = true;
    {
        ScopedEnvVar g1("STRATA_NC_GPU_ROUTE", "1");
        NcEngine eng_abort, eng_fresh;
        std::string e_ab, e_fr;
        abort_ok &= eng_abort.load(make_opts(), e_ab);
        abort_ok &= eng_fresh.load(make_opts(), e_fr);
        if (!abort_ok) {
            std::fprintf(stderr, "[FAIL] moe_gpu_route abort-cleanup load failed: ab='%s' fr='%s'\n",
                         e_ab.c_str(), e_fr.c_str());
        } else {
            const int abort_toks[4] = { 3, 11, 19, 27 };
            const bool scored_ret = eng_abort.forward_tokens_scored(
                abort_toks, 4, 0, 4,
                [](int, const float*, int) -> bool { return false; },
                e_ab);
            if (scored_ret) {
                std::fprintf(stderr, "[FAIL] moe_gpu_route expected forward_tokens_scored to abort\n");
                abort_ok = false;
            }
            eng_abort.reset_state();
            eng_abort.reset_stats();

            const int norm_tok[1] = { 5 };
            std::vector<float> lg_ab, lg_fr;
            int top_ab = -1, top_fr = -1;
            abort_ok &= eng_abort.forward_tokens(norm_tok, 1, true, &lg_ab, &top_ab, e_ab);
            abort_ok &= eng_fresh.forward_tokens(norm_tok, 1, true, &lg_fr, &top_fr, e_fr);

            const NcStats st_ab = eng_abort.stats();
            const NcStats st_fr = eng_fresh.stats();
            if (st_ab.total_expert_lookups != st_fr.total_expert_lookups ||
                st_ab.vram_expert_hits     != st_fr.vram_expert_hits ||
                st_ab.cpu_expert_misses    != st_fr.cpu_expert_misses ||
                st_ab.gpu_route_layers     != st_fr.gpu_route_layers) {
                std::fprintf(stderr,
                             "[FAIL] moe_gpu_route post-abort stats mismatch: lookups=%llu/%llu hits=%llu/%llu misses=%llu/%llu gpu_route=%llu/%llu\n",
                             (unsigned long long)st_ab.total_expert_lookups, (unsigned long long)st_fr.total_expert_lookups,
                             (unsigned long long)st_ab.vram_expert_hits,     (unsigned long long)st_fr.vram_expert_hits,
                             (unsigned long long)st_ab.cpu_expert_misses,    (unsigned long long)st_fr.cpu_expert_misses,
                             (unsigned long long)st_ab.gpu_route_layers,     (unsigned long long)st_fr.gpu_route_layers);
                abort_ok = false;
            }
        }
        eng_abort.unload();
        eng_fresh.unload();
    }
    std::printf("[%s] GPU MoE route error-path pending_route_ids cleanup\n",
                abort_ok ? "PASS" : "FAIL");
    ok &= abort_ok;

    // ------------------------------------------------------------------------
    // Part 5: STRATA_NC_EXPERT_STREAM 0 vs 1 and 2. A 20 ms delay before the experts makes a missing
    // wait in finish_moe_gpu_route fail; 20 ms before the router makes a missing wait of the experts fail.
    // ------------------------------------------------------------------------
    bool es_ok = true;
    {
        const EngineRun es0_a = run_seq("1", "0", 0);
        const EngineRun es0_b = run_seq("1", "0", 0);
        const EngineRun es1   = run_seq("1", "1", 20);
        const EngineRun es2   = run_seq("1", "2", 20);
        const EngineRun es1r  = run_seq("1", "1", -20);
        es_ok = es0_a.ok && es0_b.ok && es1.ok && es2.ok && es1r.ok;
        if (!es_ok) {
            std::fprintf(stderr, "[FAIL] moe_expert_stream run failed: es0_a='%s' es0_b='%s' es1='%s' es2='%s' es1r='%s'\n",
                         es0_a.err.c_str(), es0_b.err.c_str(), es1.err.c_str(), es2.err.c_str(), es1r.err.c_str());
        } else {
#if defined(STRATA_USE_HIP)
            const uint64_t m1_t1 = 0, m1_t2 = 0, m1_t3 = 0, m1_t4 = 0, m1_t8 = 0, m1_b4 = 0;
            const uint64_t m2_all = 0;
#else
            const uint64_t m1_t1 = 1, m1_t2 = 2, m1_t3 = 3, m1_t4 = 4, m1_t8 = 5, m1_b4 = 6;
            const uint64_t m2_all = 1;
#endif
            if (es0_a.batch4.stats.expert_stream_layers != 0 ||
                es1.t1.stats.expert_stream_layers != m1_t1 ||
                es1.t2.stats.expert_stream_layers != m1_t2 ||
                es1.t3.stats.expert_stream_layers != m1_t3 ||
                es1.t4.stats.expert_stream_layers != m1_t4 ||
                es1.t8.stats.expert_stream_layers != m1_t8 ||
                es1.batch4.stats.expert_stream_layers != m1_b4 ||
                es2.t1.stats.expert_stream_layers != m2_all ||
                es2.t2.stats.expert_stream_layers != m2_all ||
                es2.t3.stats.expert_stream_layers != m2_all ||
                es2.t4.stats.expert_stream_layers != m2_all ||
                es2.t8.stats.expert_stream_layers != m2_all ||
                es2.batch4.stats.expert_stream_layers != m2_all) {
                std::fprintf(stderr,
                             "[FAIL] moe_expert_stream counters unexpected: es0=%llu es1=[%llu,%llu,%llu,%llu,%llu,%llu] es2=[%llu,%llu,%llu]\n",
                             (unsigned long long)es0_a.batch4.stats.expert_stream_layers,
                             (unsigned long long)es1.t1.stats.expert_stream_layers,
                             (unsigned long long)es1.t2.stats.expert_stream_layers,
                             (unsigned long long)es1.t3.stats.expert_stream_layers,
                             (unsigned long long)es1.t4.stats.expert_stream_layers,
                             (unsigned long long)es1.t8.stats.expert_stream_layers,
                             (unsigned long long)es1.batch4.stats.expert_stream_layers,
                             (unsigned long long)es2.t1.stats.expert_stream_layers,
                             (unsigned long long)es2.t2.stats.expert_stream_layers,
                             (unsigned long long)es2.batch4.stats.expert_stream_layers);
                es_ok = false;
            }

            auto check_es_run = [&](const EngineRun& er, const char* mode_tag) {
                if (er.t1.logits.size() != es0_a.t1.logits.size() ||
                    std::memcmp(er.t1.logits.data(), es0_a.t1.logits.data(), er.t1.logits.size() * sizeof(float)) != 0) {
                    float ref_abs = 0.0f;
                    const float md = max_abs_diff(er.t1.logits, es0_a.t1.logits, ref_abs);
                    std::fprintf(stderr, "[FAIL] moe_expert_stream %s T=1 not bit-identical (max_diff=%g)\n", mode_tag, md);
                    es_ok = false;
                }
                es_ok &= check_counters(er.t1, es0_a.t1, mode_tag);
                auto check_es_multi = [&](const StepSnap& nw, const StepSnap& oa, const StepSnap& ob, const char* tag) {
                    float ref_abs = 0.0f, jitter_abs = 0.0f;
                    const float jitter = max_abs_diff(oa.logits, ob.logits, jitter_abs);
                    const float diff   = max_abs_diff(nw.logits, oa.logits, ref_abs);
                    const float tol    = std::max(jitter * 2.0f, 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, ref_abs));
                    if (!(diff <= tol)) {
                        std::fprintf(stderr, "[FAIL] moe_expert_stream %s %s diff=%g > tol=%g (jitter=%g)\n",
                                     mode_tag, tag, diff, tol, jitter);
                        es_ok = false;
                    }
                    es_ok &= check_counters(nw, oa, tag);
                };
                check_es_multi(er.t2, es0_a.t2, es0_b.t2, "T=2");
                check_es_multi(er.t3, es0_a.t3, es0_b.t3, "T=3");
                check_es_multi(er.t4, es0_a.t4, es0_b.t4, "T=4");
                check_es_multi(er.t8, es0_a.t8, es0_b.t8, "T=8");
                for (int s = 0; s < 4; ++s) {
                    float ref_abs = 0.0f, jitter_abs = 0.0f;
                    const float jitter = max_abs_diff(es0_a.batch4_logits[(size_t)s], es0_b.batch4_logits[(size_t)s], jitter_abs);
                    const float diff   = max_abs_diff(er.batch4_logits[(size_t)s], es0_a.batch4_logits[(size_t)s], ref_abs);
                    const float tol    = std::max(jitter * 2.0f, 16.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, ref_abs));
                    if (!(diff <= tol)) {
                        std::fprintf(stderr, "[FAIL] moe_expert_stream %s batch4 slot=%d diff=%g > tol=%g\n",
                                     mode_tag, s, diff, tol);
                        es_ok = false;
                    }
                }
                es_ok &= check_counters(er.batch4, es0_a.batch4, "batch4");
            };
            check_es_run(es1, "mode=1");
            check_es_run(es2, "mode=2");
            check_es_run(es1r, "mode=1 router delayed");
        }
    }
    std::printf("[%s] GPU MoE expert stream overlap (mode 0 vs 1/2, T=1..4 + batch4 + delay check)\n",
                es_ok ? "PASS" : "FAIL");
    ok &= es_ok;

    std::error_code ec;
    std::filesystem::remove(mp, ec);
    return ok;
}

// 5-block mixed mini GGUF (GDP+Dense, GDP+MoE, GDP+Dense, DSA+MoE, GDP+MoE) for CUDA graph & cold-expert tests.
static bool write_mini_mixed_gguf_file(const std::string& path, uint32_t exp_gt = 144,
                                       int L_m = 256, int I_m = 256, int E_m = 4, int E_used = 2,
                                       uint32_t weight_seed = 0xC0DA1234u, bool dense_q8 = false) {
    const int H = 128, V = 32, R_m = 3, D_ff = 256;
    const int HD = 256;
    const int HDI = 128;
    // Block layout: 0=GDP+Dense, 1=GDP+MoE, 2=GDP+Dense, 3=DSA+MoE, 4=GDP+MoE.
    // With dense_q8 also the mixer-only blocks real models have: 5=GDP, 6=DSA, 7=GDP, then 8=GDP+MoE.
    const int N_BLK = dense_q8 ? 9 : 5;
    const int kv_heads[9] = { 0, 0, 0, 1, 0, 0, 1, 0, 0 };
    const int ff_len[9]   = { D_ff, 0, D_ff, 0, 0, 0, 0, 0, 0 };
    const int exp_ff[9]   = { 0, I_m, 0, I_m, I_m, 0, 0, 0, I_m };

    const NcConfig def{};
    const int dq = def.gdp_q_dim();
    const int dk = def.gdp_k_dim();
    const int dv = def.gdp_v_dim();
    const int dg = def.gdp_o_dim();
    const int dd = def.gdp_n_v_heads;
    const int db = def.gdp_n_v_heads * def.gdp_num_householder;

    struct TSpec { std::string name; std::vector<uint64_t> dims; uint32_t gt; size_t nbytes; };
    std::vector<TSpec> ts;
    auto add_t = [&](const std::string& n, std::vector<uint64_t> d, uint32_t gt) {
        if (dense_q8 && gt == 0 && d.size() == 2 && d[0] >= 128 && n != "token_embd.weight" &&
            n.find("ffn_gate_inp") == std::string::npos && n.find("indexer.proj") == std::string::npos) gt = 8;  // Q8_0
        NcQuantType qt = NcQuantType::UNKNOWN;
        nc_qtype_from_gguf(gt, qt);
        uint64_t rows = 1;
        for (size_t k = 1; k < d.size(); ++k) rows *= d[k];
        size_t nb = (size_t)rows * nc_qtype_row_bytes(qt, (int64_t)d[0]);
        ts.push_back({n, std::move(d), gt, nb});
    };

    add_t("token_embd.weight", {(uint64_t)H, (uint64_t)V}, 0);
    add_t("hc_head_read.weight", {(uint64_t)R_m}, 0);
    add_t("output_norm.weight", {(uint64_t)H}, 0);
    add_t("output.weight", {(uint64_t)H, (uint64_t)V}, 0);

    for (int b = 0; b < N_BLK; ++b) {
        const std::string bp = "blk." + std::to_string(b);
        add_t(bp + ".attn_norm.weight", {(uint64_t)H}, 0);
        add_t(bp + ".hc_attn_read.weight", {(uint64_t)R_m}, 0);
        add_t(bp + ".hc_attn_write.weight", {(uint64_t)R_m}, 0);
        add_t(bp + ".hc_attn_mix.weight", {(uint64_t)R_m, (uint64_t)R_m}, 0);
        if (kv_heads[b] == 0) {
            add_t(bp + ".attn_q.weight", {(uint64_t)H, (uint64_t)dq}, 0);
            add_t(bp + ".attn_k.weight", {(uint64_t)H, (uint64_t)dk}, 0);
            add_t(bp + ".attn_v.weight", {(uint64_t)H, (uint64_t)dv}, 0);
            add_t(bp + ".attn_gate.weight", {(uint64_t)H, (uint64_t)dg}, 0);
            add_t(bp + ".ssm_alpha.weight", {(uint64_t)H, (uint64_t)dd}, 0);
            add_t(bp + ".ssm_beta.weight", {(uint64_t)H, (uint64_t)db}, 0);
            add_t(bp + ".ssm_conv1d.weight", {4ULL, (uint64_t)(dq + dk + dv)}, 0);
            add_t(bp + ".ssm_a.weight", {(uint64_t)dd}, 0);
            add_t(bp + ".ssm_dt.bias", {(uint64_t)dd}, 0);
            add_t(bp + ".ssm_norm.weight", {(uint64_t)dg}, 0);
            add_t(bp + ".attn_output.weight", {(uint64_t)dg, (uint64_t)H}, 0);
        } else {
            add_t(bp + ".attn_q.weight", {(uint64_t)H, (uint64_t)HD}, 0);
            add_t(bp + ".attn_k.weight", {(uint64_t)H, (uint64_t)HD}, 0);
            add_t(bp + ".attn_v.weight", {(uint64_t)H, (uint64_t)HD}, 0);
            add_t(bp + ".attn_output.weight", {(uint64_t)HD, (uint64_t)H}, 0);
            add_t(bp + ".indexer.q_norm.weight", {(uint64_t)H}, 0);
            add_t(bp + ".indexer.q_norm.bias", {(uint64_t)H}, 0);
            add_t(bp + ".indexer.attn_q_b.weight", {(uint64_t)H, (uint64_t)HDI}, 0);
            add_t(bp + ".indexer.attn_k.weight", {(uint64_t)H, (uint64_t)HDI}, 0);
            add_t(bp + ".indexer.proj.weight", {(uint64_t)H, 1}, 0);
            add_t(bp + ".indexer.k_norm.weight", {(uint64_t)HDI}, 0);
            add_t(bp + ".indexer.k_norm.bias", {(uint64_t)HDI}, 0);
        }
        if (ff_len[b] == 0 && exp_ff[b] == 0) continue;  // mixer-only block
        add_t(bp + ".ffn_norm.weight", {(uint64_t)H}, 0);
        add_t(bp + ".hc_ffn_read.weight", {(uint64_t)R_m}, 0);
        add_t(bp + ".hc_ffn_write.weight", {(uint64_t)R_m}, 0);
        add_t(bp + ".hc_ffn_mix.weight", {(uint64_t)R_m, (uint64_t)R_m}, 0);
        if (ff_len[b] > 0) {
            add_t(bp + ".ffn_up.weight", {(uint64_t)H, (uint64_t)D_ff}, 0);
            add_t(bp + ".ffn_down.weight", {(uint64_t)D_ff, (uint64_t)H}, 0);
        } else {
            add_t(bp + ".hc_moe_read.weight", {(uint64_t)R_m}, 0);
            add_t(bp + ".ffn_pre_exp_norm.weight", {(uint64_t)H}, 0);
            add_t(bp + ".ffn_gate_inp.weight", {(uint64_t)H, (uint64_t)E_m}, 0);
            add_t(bp + ".exp_probs_b.bias", {(uint64_t)E_m}, 0);
            add_t(bp + ".ffn_latent_down.weight", {(uint64_t)H, (uint64_t)L_m}, 0);
            add_t(bp + ".ffn_routed_norm.weight", {(uint64_t)L_m}, 0);
            add_t(bp + ".ffn_latent_up.weight", {(uint64_t)L_m, (uint64_t)H}, 0);
            add_t(bp + ".ffn_up_shexp.weight", {(uint64_t)H, (uint64_t)I_m}, 0);
            add_t(bp + ".ffn_down_shexp.weight", {(uint64_t)I_m, (uint64_t)H}, 0);
            add_t(bp + ".ffn_up_exps.weight", {(uint64_t)L_m, (uint64_t)I_m, (uint64_t)E_m}, exp_gt);
            add_t(bp + ".ffn_down_exps.weight", {(uint64_t)I_m, (uint64_t)L_m, (uint64_t)E_m}, exp_gt);
        }
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    auto wr_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
    auto wr_i32 = [&](int32_t v)  { ofs.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_str = [&](const std::string& str) { wr_u64(str.size()); ofs.write(str.data(), (std::streamsize)str.size()); };
    ofs.write("GGUF", 4);
    wr_u32(3);
    wr_u64(ts.size());
    wr_u64(17ULL);

    wr_str("general.architecture"); wr_u32(8); wr_str("nemochonk");
    wr_str("nemochonk.block_count"); wr_u32(4); wr_u32(N_BLK);
    wr_str("nemochonk.embedding_length"); wr_u32(4); wr_u32(H);
    wr_str("nemochonk.vocab_size"); wr_u32(4); wr_u32(V);
    wr_str("nemochonk.feed_forward_length"); wr_u32(9); wr_u32(5); wr_u64(N_BLK);
    for (int b = 0; b < N_BLK; ++b) wr_i32(ff_len[b]);
    wr_str("nemochonk.attention.head_count"); wr_u32(4); wr_u32(1);
    wr_str("nemochonk.attention.head_count_kv"); wr_u32(9); wr_u32(5); wr_u64(N_BLK);
    for (int b = 0; b < N_BLK; ++b) wr_i32(kv_heads[b]);
    wr_str("nemochonk.attention.key_length"); wr_u32(4); wr_u32(HD);
    wr_str("nemochonk.attention.value_length"); wr_u32(4); wr_u32(HD);
    wr_str("nemochonk.attention.indexer.head_count"); wr_u32(4); wr_u32(1);
    wr_str("nemochonk.attention.indexer.key_length"); wr_u32(4); wr_u32(HDI);
    wr_str("nemochonk.attention.indexer.top_k"); wr_u32(4); wr_u32(16);
    wr_str("nemochonk.hyper_connection.count"); wr_u32(4); wr_u32(R_m);
    wr_str("nemochonk.expert_count"); wr_u32(4); wr_u32(E_m);
    wr_str("nemochonk.expert_used_count"); wr_u32(4); wr_u32(E_used);
    wr_str("nemochonk.expert_feed_forward_length"); wr_u32(9); wr_u32(5); wr_u64(N_BLK);
    for (int b = 0; b < N_BLK; ++b) wr_i32(exp_ff[b]);
    wr_str("nemochonk.moe_latent_size"); wr_u32(4); wr_u32(L_m);

    uint64_t rel = 0;
    for (const auto& t : ts) {
        wr_str(t.name);
        wr_u32((uint32_t)t.dims.size());
        for (uint64_t d : t.dims) wr_u64(d);
        wr_u32(t.gt);
        wr_u64(rel);
        rel = (rel + t.nbytes + 31u) & ~uint64_t(31);
    }
    const size_t pos = (size_t)ofs.tellp();
    const size_t pad = (32u - (pos & 31u)) & 31u;
    for (size_t i = 0; i < pad; ++i) ofs.put('\0');

    std::mt19937 rng(weight_seed);
    std::vector<uint8_t> data((size_t)rel, 0);
    uint64_t off = 0;
    for (const auto& t : ts) {
        uint8_t* dst = data.data() + off;
        if (t.gt == 0) {
            const size_t n = t.nbytes / sizeof(float);
            float* fdst = reinterpret_cast<float*>(dst);
            if (t.name.find("norm.weight") != std::string::npos) {
                std::fill(fdst, fdst + n, 1.0f);
            } else if (t.name.find("norm.bias") != std::string::npos || t.name.find("ssm_dt.bias") != std::string::npos) {
                std::fill(fdst, fdst + n, 0.0f);
            } else if (t.name.find("ssm_a.weight") != std::string::npos) {
                std::fill(fdst, fdst + n, -1.0f);
            } else if (t.name.find("hc_") != std::string::npos && t.name.find("_mix.weight") != std::string::npos) {
                std::uniform_real_distribution<float> ud(-0.05f, 0.05f);
                for (int r = 0; r < R_m; ++r)
                    for (int c = 0; c < R_m; ++c)
                        fdst[(size_t)r * (size_t)R_m + (size_t)c] = (r == c ? 1.0f : 0.0f) + ud(rng);
            } else if (t.name.find("hc_") != std::string::npos) {
                std::fill(fdst, fdst + n, 0.5f);
            } else {
                float lim = 0.04f;
                if (t.name == "token_embd.weight" || t.name == "output.weight") lim = 0.25f;
                else if (t.name.find("ffn_gate_inp.weight") != std::string::npos ||
                         t.name.find("ffn_latent_up.weight") != std::string::npos) lim = 0.35f;
                else if (t.name.find("ffn_latent_down.weight") != std::string::npos) lim = 0.15f;
                std::uniform_real_distribution<float> ud(-lim, lim);
                for (size_t i = 0; i < n; ++i) fdst[i] = ud(rng);
            }
        } else {
            if (t.gt == 8) {
                for (size_t b = 0; b + 34 <= t.nbytes; b += 34) {
                    const uint16_t d_f16 = 0x1000u;  // 2^-11
                    std::memcpy(dst + b, &d_f16, 2);
                    for (int q = 0; q < 32; ++q) dst[b + 2 + q] = (uint8_t)(int8_t)((int)(rng() % 255u) - 127);
                }
            }
            NcQuantType qt = NcQuantType::UNKNOWN;
            if (nc_qtype_from_gguf(t.gt, qt) && nc_qtype_is_tq(qt)) {
                uint64_t rows = 1;
                for (size_t k = 1; k < t.dims.size(); ++k) rows *= t.dims[k];
                if ((t.dims[0] % 128u) == 0u) fill_valid_tq(dst, qt, (int)rows, (int)t.dims[0], rng);
            }
        }
        off = (off + t.nbytes + 31u) & ~uint64_t(31);
    }
    if (!data.empty()) ofs.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    return (bool)ofs;
}

static bool test_cuda_graph_parity_and_lifecycle() {
    bool ok = true;
    const auto td = std::filesystem::temp_directory_path();
    const std::string mp = (td / "nc_test_cuda_graph_mixed.gguf").string();
    if (!write_mini_mixed_gguf_file(mp)) {
        std::fprintf(stderr, "[FAIL] cuda_graph_parity: failed to write mixed mini GGUF\n");
        return false;
    }

    auto make_opts = [&](int cg, int slots, int promo) {
        NcEngineOpts o;
        o.model_dir = mp;
        o.gpu_ids = { 0 };
        o.max_ctx = 128;
        o.max_chunk = 8;
        o.max_slots = slots;
        o.cuda_graph = cg;
        o.promote_thresh = promo;
        o.expert_profile = "off";
        o.quiet = true;
        return o;
    };

    auto logits_bit_eq = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && !a.empty() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };

    // Part 1: 42 consecutive T==1 tokens across GDP/DSA/Dense/MoE crossing dsa_topk=16,
    // with eviction + promotion in between, plus reset, rewind, and T=1->3->1 transitions.
    bool p1_ok = true;
    {
        NcEngine ref, cg;
        std::string er, ec;
        // Missing experts on the CPU, so the number of GPU tasks per layer changes from step to step.
        ScopedEnvVar e_cold("STRATA_NC_COLD_GPU", "0");
        p1_ok &= ref.load(make_opts(0, 1, 1), er);
        p1_ok &= cg.load(make_opts(1, 1, 1), ec);
        if (!p1_ok) {
            std::fprintf(stderr, "[FAIL] cuda_graph_parity load failed: ref='%s' cg='%s'\n", er.c_str(), ec.c_str());
        } else {
            for (int step = 0; step < 42 && p1_ok; ++step) {
                if (step == 10 || step == 24) {
                    const int ev_blk = (step == 10) ? 1 : 3;
                    const int ev_exp = (step == 10) ? 0 : 1;
                    p1_ok &= ref.debug_evict_moe_expert(ev_blk, ev_exp, er);
                    p1_ok &= cg.debug_evict_moe_expert(ev_blk, ev_exp, ec);
                }
                const int tok = (step * 7 + 3) % 32;
                std::vector<float> lr, lc;
                int gr = -1, gc = -1;
                p1_ok &= ref.forward_tokens(&tok, 1, true, &lr, &gr, er);
                p1_ok &= cg.forward_tokens(&tok, 1, true, &lc, &gc, ec);
                if (!p1_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                    std::fprintf(stderr, "[FAIL] cuda_graph_parity T=1 step %d mismatch (gr=%d gc=%d)\n", step, gr, gc);
                    p1_ok = false;
                }
                if (p1_ok && step == 7) {
                    p1_ok &= ref.save_prefix_checkpoint_slot(0);
                    p1_ok &= cg.save_prefix_checkpoint_slot(0);
                }
            }
#if !defined(STRATA_USE_HIP)
            if (cg.stats().cuda_graph_captures == 0 || cg.stats().cuda_graph_replays == 0 || cg.stats().cuda_graph_failures != 0) {
                std::fprintf(stderr, "[FAIL] cuda_graph_parity expected graph capture & replay (cap=%llu rep=%llu)\n",
                             (unsigned long long)cg.stats().cuda_graph_captures,
                             (unsigned long long)cg.stats().cuda_graph_replays);
                p1_ok = false;
            }
#endif
            // Rewind to pos 8 and step across dsa_topk again.
            if (p1_ok) {
                p1_ok &= ref.rewind_slot(0, 8, er);
                p1_ok &= cg.rewind_slot(0, 8, ec);
                for (int s = 0; s < 12 && p1_ok; ++s) {
                    const int tok = (s * 5 + 1) % 32;
                    std::vector<float> lr, lc;
                    int gr = -1, gc = -1;
                    p1_ok &= ref.forward_tokens(&tok, 1, true, &lr, &gr, er);
                    p1_ok &= cg.forward_tokens(&tok, 1, true, &lc, &gc, ec);
                    if (!p1_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                        std::fprintf(stderr, "[FAIL] cuda_graph_parity post-rewind step %d mismatch\n", s);
                        p1_ok = false;
                    }
                }
            }
            // Reset slot and exercise T = 1 -> 3 -> 1.
            if (p1_ok) {
                ref.reset_slot(0);
                cg.reset_slot(0);
                const int seq1[1] = { 4 };
                const int seq3[3] = { 9, 15, 22 };
                const int seq2[1] = { 17 };
                const int* seqs[3] = { seq1, seq3, seq2 };
                const int lens[3]  = { 1, 3, 1 };
                for (int k = 0; k < 3 && p1_ok; ++k) {
                    std::vector<float> lr, lc;
                    int gr = -1, gc = -1;
                    p1_ok &= ref.forward_tokens(seqs[k], lens[k], true, &lr, &gr, er);
                    p1_ok &= cg.forward_tokens(seqs[k], lens[k], true, &lc, &gc, ec);
                    if (!p1_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                        std::fprintf(stderr, "[FAIL] cuda_graph_parity T=1->3->1 phase %d mismatch\n", k);
                        p1_ok = false;
                    }
                }
            }
        }
        ref.unload();
        cg.unload();
    }
    std::printf("[%s] CUDA graph parity (42 tokens, DSA topk, evict/promote, rewind, reset, T=1->3->1)\n",
                p1_ok ? "PASS" : "FAIL");
    ok &= p1_ok;

    // Part 1b: quantized dense weights (Q8 activation paths inside the captured segments), every chunk size from 1 to 6,
    // and the compressed K/V formats of a normal run.
    struct KvCase { const char* tag; NcKvType kv; NcIdxKvType idx; int resident; };
    const KvCase kv_cases[] = { { "bf16", NcKvType::BF16, NcIdxKvType::BF16, 0 },
                                { "kvarn65 + kv-idx q8", NcKvType::KVARN65, NcIdxKvType::Q8, 0 },
                                { "kvarn65 + kv-idx q8 + kv-resident", NcKvType::KVARN65, NcIdxKvType::Q8, 32 } };
    if (!write_mini_mixed_gguf_file(mp, 144, 256, 256, 4, 2, 0xC0DA1235u, true)) return false;
    for (const KvCase& kc : kv_cases) {
        bool q_ok = true;
        NcEngine ref, cg;
        std::string er, ec;
        auto o0 = make_opts(0, 1, 0), o1 = make_opts(1, 1, 0);
        o0.max_ctx = o1.max_ctx = 256;
        o0.kv_type = o1.kv_type = kc.kv;
        o0.idx_kv_type = o1.idx_kv_type = kc.idx;
        o0.kv_resident = o1.kv_resident = kc.resident;
        q_ok &= ref.load(o0, er) && cg.load(o1, ec);
        if (!q_ok) std::fprintf(stderr, "[FAIL] cuda_graph_parity Q8 load: %s %s\n", er.c_str(), ec.c_str());
        for (int step = 0; step < 72 && q_ok; ++step) {  // four rounds of T = 1..6
            const int toks[6] = { (step * 7 + 3) % 32, (step * 5 + 1) % 32, (step * 3 + 2) % 32, step % 32, 5, (step + 9) % 32 };
            const int n = (step % 3 == 0) ? 1 + (step / 3) % 6 : 1;
            std::vector<float> lr, lc;
            int gr = -1, gc = -1;
            q_ok &= ref.forward_tokens(toks, n, true, &lr, &gr, er);
            const uint64_t replays0 = cg.stats().cuda_graph_replays;
            q_ok &= cg.forward_tokens(toks, n, true, &lc, &gc, ec);
#if !defined(STRATA_USE_HIP)
            if (step >= 54 && cg.stats().cuda_graph_replays == replays0) {
                std::fprintf(stderr, "[FAIL] cuda_graph_parity Q8 step %d (T=%d): nothing replayed\n", step, n);
                q_ok = false;
            }
#endif
            if (!q_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                std::fprintf(stderr, "[FAIL] cuda_graph_parity Q8 step %d (T=%d) mismatch: %s %s\n", step, n, er.c_str(), ec.c_str());
                q_ok = false;
            }
        }
#if !defined(STRATA_USE_HIP)
        q_ok &= cg.stats().cuda_graph_failures == 0;
#endif
        ref.unload();
        cg.unload();
        std::printf("[%s] CUDA graph parity, Q8 dense weights, T = 1..6, K/V %s\n", q_ok ? "PASS" : "FAIL", kc.tag);
        ok &= q_ok;
    }

    // Part 2: Multi-slot (--parallel 2) single-slot calls with graphs on.
    bool p2_ok = true;
    {
        NcEngine ref, cg;
        std::string er, ec;
        p2_ok &= ref.load(make_opts(0, 2, 0), er);
        p2_ok &= cg.load(make_opts(1, 2, 0), ec);
        if (!p2_ok) {
            std::fprintf(stderr, "[FAIL] cuda_graph_parity multi-slot load failed: ref='%s' cg='%s'\n", er.c_str(), ec.c_str());
        } else {
            for (int step = 0; step < 20 && p2_ok; ++step) {
                const int slot = step & 1;
                const int tok = (step * 3 + slot * 11 + 1) % 32;
                std::vector<float> lr, lc;
                int gr = -1, gc = -1;
                p2_ok &= ref.forward_tokens_slot(slot, &tok, 1, true, &lr, &gr, er);
                const uint64_t replays0 = cg.stats().cuda_graph_replays;
                p2_ok &= cg.forward_tokens_slot(slot, &tok, 1, true, &lc, &gc, ec);
#if !defined(STRATA_USE_HIP)
                if (step >= 18 && cg.stats().cuda_graph_replays == replays0) {
                    std::fprintf(stderr, "[FAIL] cuda_graph_parity slot=%d: nothing replayed\n", slot);
                    p2_ok = false;
                }
#endif
                if (!p2_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                    std::fprintf(stderr, "[FAIL] cuda_graph_parity slot=%d step=%d mismatch\n", slot, step);
                    p2_ok = false;
                }
            }
#if !defined(STRATA_USE_HIP)
            if (cg.stats().cuda_graph_captures == 0 || cg.stats().cuda_graph_replays == 0 || cg.stats().cuda_graph_failures != 0) {
                std::fprintf(stderr, "[FAIL] cuda_graph_parity multi-slot expected graph replay (cap=%llu rep=%llu)\n",
                             (unsigned long long)cg.stats().cuda_graph_captures,
                             (unsigned long long)cg.stats().cuda_graph_replays);
                p2_ok = false;
            }
#endif
        }
        ref.unload();
        cg.unload();
    }
    std::printf("[%s] CUDA graph multi-slot (--parallel 2) parity and replay counter\n",
                p2_ok ? "PASS" : "FAIL");
    ok &= p2_ok;

    std::error_code ec;
    std::filesystem::remove(mp, ec);
    return ok;
}


static bool test_uneven_moe_slot_plan() {
    bool ok = true;

    // 1. Skewed usage across 6 layers, equal expert sizes: total bytes <= budget, limits [128, 512] kept,
    // broad early layers get more places than concentrated late layers.
    {
        const int E = 512;
        const size_t eb = 1442840u;
        const std::vector<size_t> ebs(6, eb);
        std::vector<std::vector<uint64_t>> cnts(6, std::vector<uint64_t>((size_t)E, 0));
        for (int e = 0; e < E; ++e) {
            cnts[0][(size_t)e] = 100u;                                    // flat: all 512 experts active
            cnts[1][(size_t)e] = (e < 450) ? 100u : 10u;                  // broad
            cnts[2][(size_t)e] = (e < 350) ? 100u : 1u;                   // medium
            cnts[3][(size_t)e] = (e < 250) ? 100u : 1u;                   // narrower
            cnts[4][(size_t)e] = (e < 160) ? 1000u : 1u;                  // concentrated
            cnts[5][(size_t)e] = (e < 128) ? 1000u : 0u;                  // strictly top-128
        }
        std::vector<const uint64_t*> ptrs;
        for (const auto& v : cnts) ptrs.push_back(v.data());
        const size_t budget = (size_t)296 * 6u * eb;
        const auto slots = nc_plan_moe_layer_slots(E, ebs, ptrs, budget, 128);
        size_t used = 0;
        bool c1 = (slots.size() == 6);
        for (size_t i = 0; i < slots.size(); ++i) {
            c1 &= (slots[i] >= 128 && slots[i] <= E);
            used += (size_t)slots[i] * ebs[i];
        }
        c1 &= (used <= budget);
        c1 &= (slots[0] > slots[4] && slots[0] > slots[5] && slots[5] == 128);
        if (!c1) std::fprintf(stderr, "[FAIL] uneven_slot_plan case 1 (skewed)\n");
        ok &= c1;
    }

    // 2. Equal counts across layers give equal places (both uniform and identical skewed distributions).
    {
        const int E = 256;
        const size_t eb = 1024u;
        const std::vector<size_t> ebs(4, eb);
        std::vector<uint64_t> unif((size_t)E, 5u);
        std::vector<uint64_t> skew((size_t)E, 1u);
        for (int e = 0; e < E; ++e) skew[(size_t)e] = (uint64_t)(E - e) * (uint64_t)(E - e);
        const size_t budget = (size_t)180 * 4u * eb;
        const auto su = nc_plan_moe_layer_slots(E, ebs, {unif.data(), unif.data(), unif.data(), unif.data()}, budget, 128);
        const auto ss = nc_plan_moe_layer_slots(E, ebs, {skew.data(), skew.data(), skew.data(), skew.data()}, budget, 128);
        bool c2 = (su.size() == 4 && ss.size() == 4);
        for (int i = 0; i < 4; ++i) c2 &= (su[(size_t)i] == 180 && ss[(size_t)i] == 180);
        if (!c2) std::fprintf(stderr, "[FAIL] uneven_slot_plan case 2 (equal counts)\n");
        ok &= c2;
    }

    // 3. Different expert sizes (eb.total()): total bytes never exceeded, limits kept.
    {
        const int E = 256;
        const std::vector<size_t> ebs = {1000u, 1750u, 2300u, 1200u};
        std::vector<std::vector<uint64_t>> cnts(4, std::vector<uint64_t>((size_t)E, 1u));
        for (int e = 0; e < E; ++e) {
            cnts[0][(size_t)e] = 50u;
            cnts[1][(size_t)e] = (e < 200) ? 50u : 1u;
            cnts[2][(size_t)e] = (e < 140) ? 500u : 1u;
            cnts[3][(size_t)e] = (e < 220) ? 50u : 1u;
        }
        size_t sum_eb = 0;
        for (size_t x : ebs) sum_eb += x;
        const size_t budget = (size_t)170 * sum_eb;
        const auto slots = nc_plan_moe_layer_slots(E, ebs, {cnts[0].data(), cnts[1].data(), cnts[2].data(), cnts[3].data()}, budget, 128);
        size_t used = 0;
        bool c3 = (slots.size() == 4);
        for (size_t i = 0; i < 4; ++i) {
            c3 &= (slots[i] >= 128 && slots[i] <= E);
            used += (size_t)slots[i] * ebs[i];
        }
        c3 &= (used <= budget);
        c3 &= (slots[0] > slots[2] && slots[3] > slots[2]);
        if (!c3) std::fprintf(stderr, "[FAIL] uneven_slot_plan case 3 (different expert sizes)\n");
        ok &= c3;
    }

    // 4. Layers without counts (all-zero and nullptr) keep floor_slots and do not starve counted layers.
    {
        const int E = 256;
        const size_t eb = 1024u;
        const std::vector<size_t> ebs(4, eb);
        std::vector<uint64_t> active((size_t)E, 10u);
        std::vector<uint64_t> zeros((size_t)E, 0u);
        const size_t budget = (size_t)190 * 4u * eb;
        const auto slots = nc_plan_moe_layer_slots(E, ebs, {active.data(), active.data(), zeros.data(), nullptr}, budget, 128);
        size_t used = 0;
        bool c4 = (slots.size() == 4);
        for (size_t i = 0; i < 4; ++i) {
            c4 &= (slots[i] >= 128 && slots[i] <= E);
            used += (size_t)slots[i] * eb;
        }
        c4 &= (used <= budget && slots[0] > 190 && slots[1] > 190 && slots[2] == 128 && slots[3] == 128);
        if (!c4) std::fprintf(stderr, "[FAIL] uneven_slot_plan case 4 (layer without counts)\n");
        ok &= c4;
    }

    // 5. Boundary limits: budget below min_slots floor, budget above max, and E < min_slots.
    {
        const std::vector<size_t> ebs(3, 1000u);
        std::vector<uint64_t> c256(256, 1u);
        const auto tight = nc_plan_moe_layer_slots(256, ebs, {c256.data(), c256.data(), c256.data()}, 60u * 3000u, 128);
        const auto full  = nc_plan_moe_layer_slots(256, ebs, {c256.data(), c256.data(), c256.data()}, 300u * 3000u, 128);
        std::vector<uint64_t> c64(64, 1u);
        const auto small = nc_plan_moe_layer_slots(64, ebs, {c64.data(), c64.data(), c64.data()}, 64u * 3000u, 128);
        bool c5 = (tight == std::vector<int>({60, 60, 60})) &&
                  (full  == std::vector<int>({256, 256, 256})) &&
                  (small == std::vector<int>({64, 64, 64}));
        if (!c5) std::fprintf(stderr, "[FAIL] uneven_slot_plan case 5 (limits)\n");
        ok &= c5;
    }

    std::printf("[%s] Uneven MoE slot plan pure function (5 cases)\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_cold_prefill_streaming_parity_and_faults() {
    bool ok = true;
    int dev_id = 0;
    cudaDeviceProp prop{};
    const bool pcie_route_exists = (cudaGetDevice(&dev_id) == cudaSuccess &&
                                    cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess &&
                                    prop.major >= 8);
#if defined(STRATA_USE_HIP)
    const bool streaming_supported = false;
#else
    const bool streaming_supported = pcie_route_exists;
#endif
    if (!streaming_supported) {
        std::printf("[PASS] Cold prefill streaming parity & fault tests (skipped: requires NVIDIA sm_80+)\n");
        return true;
    }

    const auto td = std::filesystem::temp_directory_path();
    const std::string mp = (td / "nc_test_cold_prefill_stream.gguf").string();
    const int E_m = 80;
    const int K_m = 8;
    if (!write_mini_mixed_gguf_file(mp, 144, 256, 256, E_m, K_m, 0xC01D9E51u)) {
        std::fprintf(stderr, "[FAIL] cold_prefill_stream: failed to write mini GGUF\n");
        return false;
    }

    const int moe_blks[3] = {1, 3, 4};
    std::vector<int> prompt(192);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (int)((i * 7u + 3u) % 32u);

    auto run_case = [&](int evict_cnt, const char* pcie_env, int delay_ms, int fault_mask,
                        int n_tokens, std::vector<float>& out_logits, int& out_greedy,
                        int* out_ring_cap, std::string& err) -> bool {
        ScopedEnvVar e_pf("STRATA_PCIE_COLD_PREFILL", pcie_env);
        ScopedEnvVar e_dec("STRATA_NC_COLD_GPU", "0");
        NcEngine eng;
        NcEngineOpts o;
        o.model_dir = mp;
        o.gpu_ids = {0};
        o.max_ctx = 256;
        o.max_chunk = 96;
        o.max_slots = 1;
        o.cuda_graph = 0;
        o.promote_thresh = 1 << 30;
        o.expert_profile = "off";
        o.cpu_threads = 2;
        o.quiet = true;
        if (!eng.load(o, err)) return false;
        if (out_ring_cap) *out_ring_cap = eng.debug_cold_ring_capacity_experts();
        for (int b : moe_blks) {
            for (int e = 0; e < evict_cnt; ++e) {
                if (!eng.debug_evict_moe_expert(b, e, err)) { eng.unload(); return false; }
            }
        }
        eng.debug_set_cold_stream_test_mode(delay_ms, fault_mask);
        bool rok = eng.forward_tokens(prompt.data(), n_tokens, true, &out_logits, &out_greedy, err);
        eng.unload();
        return rok;
    };

    auto logits_match = [](const std::vector<float>& a, const std::vector<float>& b) -> bool {
        if (a.size() != b.size() || a.empty()) return false;
        const ParityStats ps = compute_parity_stats(a.data(), b.data(), a.size());
        return std::isfinite(ps.cos_sim) && ps.cos_sim > 0.9999 && ps.max_rel_peak < 1e-2;
    };

    // Part A: Multi-piece prompt (2 pieces of 96 tokens) parity: new streaming path vs old 2-buffer path
    // for > ring capacity, == ring capacity, 1 missing expert, and 0 missing experts.
    int ring_cap = 0;
    std::vector<float> ref_full_logits;
    int ref_full_greedy = -1;
    std::string err;
    bool a_ok = run_case(E_m, "1", 0, 8, (int)prompt.size(), ref_full_logits, ref_full_greedy, &ring_cap, err);
    if (!a_ok || ring_cap <= 0 || ring_cap >= E_m) {
        std::fprintf(stderr, "[FAIL] cold_prefill_stream probe failed (ok=%d ring_cap=%d E=%d err='%s')\n",
                     (int)a_ok, ring_cap, E_m, err.c_str());
        std::error_code ec;
        std::filesystem::remove(mp, ec);
        return false;
    }

    const int evict_cases[4] = {E_m, ring_cap, 1, 0};
    const char* case_names[4] = {">ring", "==ring", "one", "none"};
    for (int ci = 0; ci < 4; ++ci) {
        std::vector<float> lg_old, lg_new;
        int g_old = -1, g_new = -1;
        bool cok = true;
        if (ci == 0) {
            lg_old = ref_full_logits;
            g_old = ref_full_greedy;
        } else {
            cok &= run_case(evict_cases[ci], "1", 0, 8, (int)prompt.size(), lg_old, g_old, nullptr, err);
        }
        cok &= run_case(evict_cases[ci], "1", 0, 0, (int)prompt.size(), lg_new, g_new, nullptr, err);
        if (!cok || g_old != g_new || !logits_match(lg_old, lg_new)) {
            std::fprintf(stderr, "[FAIL] cold_prefill_stream parity mismatch on case '%s' (evict=%d)\n",
                         case_names[ci], evict_cases[ci]);
            a_ok = false;
        }
    }
    // Also verify CPU-experts fallback (STRATA_PCIE_COLD_PREFILL=0) gives the same answer.
    std::vector<float> ref_1p;
    int g_ref_1p = -1;
    const bool ref_1p_ok = run_case(E_m, "1", 0, 8, 96, ref_1p, g_ref_1p, nullptr, err);
    a_ok &= ref_1p_ok;
    {
        std::vector<float> lg_cpu;
        int g_cpu = -1;
        const bool ran = run_case(E_m, "0", 0, 0, 96, lg_cpu, g_cpu, nullptr, err);
        const bool same_size = ran && lg_cpu.size() == ref_1p.size() && !lg_cpu.empty();
        const ParityStats ps = same_size ? compute_parity_stats(ref_1p.data(), lg_cpu.data(), ref_1p.size()) : ParityStats{};
        // The CPU kernels round differently, so the limit is the one of the CPU/GPU expert kernel test.
        if (!same_size || g_cpu != g_ref_1p || !(ps.cos_sim > 0.999)) {
            std::fprintf(stderr, "[FAIL] cold_prefill_stream CPU fallback: greedy %d / %d, cos %.6f %s\n",
                         g_ref_1p, g_cpu, ps.cos_sim, err.c_str());
            a_ok = false;
        }
    }
    std::printf("[%s] Cold prefill streaming multi-piece parity (>ring, ==ring, 1, 0, CPU fallback)\n",
                a_ok ? "PASS" : "FAIL");
    ok &= a_ok;

    // Part B: Fault sensitivity: clean run with 5ms copy delay passes, while each of the 3 faults
    // (buffer reused too early, round computed before copy done, lost last round) MUST fail parity.
    bool b_ok = ref_1p_ok;
    {
        std::vector<float> lg_delay;
        int g_delay = -1;
        const bool ok_d = run_case(E_m, "1", 5, 0, 96, lg_delay, g_delay, nullptr, err) &&
                          logits_match(ref_1p, lg_delay);
        if (!ok_d) {
            std::fprintf(stderr, "[FAIL] cold_prefill_stream clean run with 5ms delay failed parity\n");
            b_ok = false;
        }
    }
    const int fault_bits[3] = {1, 2, 4};
    const char* fault_names[3] = {"early-reuse", "compute-before-copy", "lost-last-round"};
    for (int fi = 0; fi < 3; ++fi) {
        std::vector<float> lg_bad;
        int g_bad = -1;
        const bool ran = run_case(E_m, "1", 5, fault_bits[fi], 96, lg_bad, g_bad, nullptr, err);
        if (!ran || logits_match(ref_1p, lg_bad)) {
            std::fprintf(stderr, "[FAIL] cold_prefill_stream fault '%s' was NOT caught by parity check\n",
                         fault_names[fi]);
            b_ok = false;
        }
    }
    std::printf("[%s] Cold prefill streaming fault detection (early-reuse, compute-before-copy, lost-last-round)\n",
                b_ok ? "PASS" : "FAIL");
    ok &= b_ok;

    // Part C: pieces of 512 tokens (word vectors prepared by several threads) with promotions, which wait for the next
    // layer, give the answer of pieces of 96 tokens without promotions; the promotions do happen.
    // Missing experts are copied to the card in both runs, as in normal use, so all of them run in the same kernels.
    bool c_ok = true;
    {
        ScopedEnvVar e_pf("STRATA_PCIE_COLD_PREFILL", "1");
        ScopedEnvVar e_dec("STRATA_NC_COLD_GPU", "1");
        std::vector<int> longp(1100);
        int on_card = 0;
        for (size_t i = 0; i < longp.size(); ++i) longp[i] = (int)((i * i * 5u + i * 11u + 3u) % 251u);
        auto run_long = [&](int chunk, int promote, std::vector<float>& all, std::vector<float>& lg, int& greedy, uint64_t& promos) -> bool {
            NcEngine eng;
            NcEngineOpts o;
            o.model_dir = mp;
            o.gpu_ids = {0};
            o.max_ctx = 1200;
            o.max_chunk = chunk;
            o.max_slots = 1;
            o.cuda_graph = 0;
            o.promote_thresh = promote;
            o.expert_profile = "off";
            o.cpu_threads = 4;
            o.quiet = true;
            o.vram_experts_cap_gib = 0.002;  // about half of the experts
            if (!eng.load(o, err)) return false;
            on_card = eng.placement().total_vram_experts;
            // Every position is compared: the last one alone hardly depends on the words far before it.
            bool rok = eng.forward_tokens_scored(longp.data(), (int)longp.size(), 0, (int)longp.size(),
                                                 [&](int, const float* l, int V) { all.insert(all.end(), l, l + V); return true; }, err);
            promos = eng.stats().lru_promotions;
            // A few single tokens after the prompt: the promotions of its last layer are still open.
            for (int i = 0; rok && i < 4; ++i) { const int t = 7 + i; rok = eng.forward_tokens(&t, 1, true, &lg, &greedy, err); }
            eng.unload();
            return rok;
        };
        std::vector<float> lg_a, lg_b, all_a, all_b;
        int g_a = -1, g_b = -1;
        uint64_t p_a = 0, p_b = 0;
        const bool ran = run_long(96, 1 << 30, all_a, lg_a, g_a, p_a) && run_long(512, 1, all_b, lg_b, g_b, p_b);
        const ParityStats ps = (ran && lg_a.size() == lg_b.size()) ? compute_parity_stats(lg_a.data(), lg_b.data(), lg_a.size()) : ParityStats{};
        double worst = 1.0;
        const size_t V = longp.empty() ? 0 : all_a.size() / longp.size();
        for (size_t i = 0; ran && V > 0 && all_a.size() == all_b.size() && i < longp.size(); ++i)
            worst = std::min(worst, (double)compute_parity_stats(all_a.data() + i * V, all_b.data() + i * V, V).cos_sim);
        c_ok = ran && V > 0 && all_a.size() == all_b.size() && worst > 0.999 && on_card > 0 && on_card < 3 * E_m && p_b >= 6 && g_a == g_b && ps.cos_sim > 0.999;
        std::printf("[%s] Prompt pieces of 512 with promotions (lowest cos of %zu positions %.6f, after 4 words %.6f, greedy %d / %d, on card %d of %d, promotions %llu / %llu) %s\n",
                    c_ok ? "PASS" : "FAIL", longp.size(), worst, ps.cos_sim, g_a, g_b, on_card, 3 * E_m, (unsigned long long)p_a, (unsigned long long)p_b, err.c_str());
    }
    ok &= c_ok;

    std::error_code ec;
    std::filesystem::remove(mp, ec);
    return ok;
}

static bool test_cold_gpu_decode_staging() {
    bool ok = true;
    const auto td = std::filesystem::temp_directory_path();
    const std::string mp = (td / "nc_test_cold_gpu_decode.gguf").string();
    if (!write_mini_mixed_gguf_file(mp, 144, 256, 256, 4, 2, 0xC01D57A6u)) {
        std::fprintf(stderr, "[FAIL] cold_gpu_decode: failed to write mixed mini GGUF\n");
        return false;
    }

    auto make_opts = [&](int cg, int promo) {
        NcEngineOpts o;
        o.model_dir = mp;
        o.gpu_ids = { 0 };
        o.max_ctx = 64;
        o.max_chunk = 8;
        o.max_slots = 1;
        o.cuda_graph = cg;
        o.promote_thresh = promo;
        o.expert_profile = "off";
        o.quiet = true;
        return o;
    };

    auto logits_bit_eq = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && !a.empty() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };

    // Part A: Missing experts staged on GPU (STRATA_NC_COLD_GPU=1) with graphs on vs all-resident reference
    // across both T == 1 and T == 3 (2 <= T <= 8).
    bool a_ok = true;
    {
        NcEngine res, cold_g;
        std::string er, ec;
        {
            ScopedEnvVar e0("STRATA_NC_COLD_GPU", "0");
            a_ok &= res.load(make_opts(0, 0), er);
        }
        {
            ScopedEnvVar e1("STRATA_NC_COLD_GPU", "1");
            a_ok &= cold_g.load(make_opts(1, 0), ec);
        }
        if (!a_ok) {
            std::fprintf(stderr, "[FAIL] cold_gpu_decode load failed: res='%s' cold='%s'\n", er.c_str(), ec.c_str());
        } else {
            const int moe_blks[3] = { 1, 3, 4 };
            for (int b : moe_blks) {
                a_ok &= cold_g.debug_evict_moe_expert(b, 0, ec);
                a_ok &= cold_g.debug_evict_moe_expert(b, 1, ec);
            }
            for (int step = 0; step < 8 && a_ok; ++step) {
                const int tok = (step * 5 + 2) % 32;
                std::vector<float> lr, lc;
                int gr = -1, gc = -1;
                a_ok &= res.forward_tokens(&tok, 1, true, &lr, &gr, er);
                a_ok &= cold_g.forward_tokens(&tok, 1, true, &lc, &gc, ec);
                if (!a_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                    std::fprintf(stderr, "[FAIL] cold_gpu_decode T=1 step %d mismatch vs resident\n", step);
                    a_ok = false;
                }
            }
            const uint64_t pcie_t1 = cold_g.stats().pcie_cold_experts;
            if (pcie_t1 == 0 || pcie_t1 != cold_g.stats().cpu_expert_misses) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode T=1: %llu misses, %llu staged\n",
                             (unsigned long long)cold_g.stats().cpu_expert_misses, (unsigned long long)pcie_t1);
                a_ok = false;
            }
            const int blk3a[3] = { 3, 11, 19 };
            const int blk3b[3] = { 7, 14, 25 };
            const int* seqs[2] = { blk3a, blk3b };
            for (int k = 0; k < 2 && a_ok; ++k) {
                std::vector<float> lr, lc;
                int gr = -1, gc = -1;
                a_ok &= res.forward_tokens(seqs[k], 3, true, &lr, &gr, er);
                a_ok &= cold_g.forward_tokens(seqs[k], 3, true, &lc, &gc, ec);
                if (!a_ok || gr != gc || !logits_bit_eq(lr, lc)) {
                    std::fprintf(stderr, "[FAIL] cold_gpu_decode T=3 chunk %d mismatch vs resident\n", k);
                    a_ok = false;
                }
            }
            if (cold_g.stats().pcie_cold_experts == pcie_t1) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode T=3 staged nothing\n");
                a_ok = false;
            }
#if !defined(STRATA_USE_HIP)
            if (cold_g.stats().cuda_graph_replays == 0 || cold_g.stats().cuda_graph_failures != 0) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode: no graph replays or a failed capture\n");
                a_ok = false;
            }
#endif
        }
        res.unload();
        cold_g.unload();
    }
    std::printf("[%s] Cold GPU decode staging (T=1 & T=3 bit-identical vs resident, pcie_cold_experts>0)\n",
                a_ok ? "PASS" : "FAIL");
    ok &= a_ok;

    // Part B: STRATA_NC_COLD_GPU=0 keeps missing experts on CPU (pcie_cold_experts == 0).
    bool b_ok = true;
    {
        ScopedEnvVar e0("STRATA_NC_COLD_GPU", "0");
        NcEngine cpu_e;
        std::string err;
        b_ok &= cpu_e.load(make_opts(0, 0), err);
        if (b_ok) {
            b_ok &= cpu_e.debug_evict_moe_expert(1, 0, err);
            b_ok &= cpu_e.debug_evict_moe_expert(1, 1, err);
            b_ok &= cpu_e.debug_evict_moe_expert(1, 2, err);
            b_ok &= cpu_e.debug_evict_moe_expert(1, 3, err);
            const int tok = 5;
            std::vector<float> lg;
            int g = -1;
            b_ok &= cpu_e.forward_tokens(&tok, 1, true, &lg, &g, err);
            if (cpu_e.stats().cpu_expert_misses == 0 || cpu_e.stats().pcie_cold_experts != 0) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode=0 expected CPU misses (misses=%llu pcie=%llu)\n",
                             (unsigned long long)cpu_e.stats().cpu_expert_misses,
                             (unsigned long long)cpu_e.stats().pcie_cold_experts);
                b_ok = false;
            }
        }
        cpu_e.unload();
    }
    std::printf("[%s] STRATA_NC_COLD_GPU=0 forces CPU path (pcie_cold_experts==0)\n", b_ok ? "PASS" : "FAIL");
    ok &= b_ok;

    // Part C: a missing expert that is hot enough is uploaded once, into the slot of a resident expert that was not used
    // for a while, and computed from there in the same step. Output must equal the all-resident engine.
    bool c_ok = true;
    {
        const std::string mp8 = (td / "nc_test_cold_gpu_promo.gguf").string();
        c_ok &= write_mini_mixed_gguf_file(mp8, 144, 256, 256, 8, 2, 0xC01D57A7u);
        NcEngine res, promo;
        std::string er, ep;
        auto o_res = make_opts(0, 0), o_promo = make_opts(1, 1);
        o_res.model_dir = o_promo.model_dir = mp8;
        {
            ScopedEnvVar e0("STRATA_NC_COLD_GPU", "0");
            c_ok = c_ok && res.load(o_res, er);
        }
        int slots = 0;
        {
            ScopedEnvVar e1("STRATA_NC_COLD_GPU", "1");
            for (int kib = 64; kib <= 4096 && c_ok && (slots < 4 || slots > 6); kib += 64) {
                promo.unload();
                o_promo.vram_experts_cap_gib = kib / (1024.0 * 1024.0);
                c_ok = c_ok && promo.load(o_promo, ep);
                const auto pl = promo.placement();
                slots = pl.vram_slots_per_moe.empty() ? 0 : pl.vram_slots_per_moe[0];
            }
        }
        c_ok &= slots >= 4 && slots <= 6;
        for (int step = 0; step < 60 && c_ok; ++step) {
            const int tok = ((step / 25) * 13 + step % 2) % 32;  // few experts for 25 steps, so the others age
            std::vector<float> lr, lp;
            int gr = -1, gp = -1;
            c_ok &= res.forward_tokens(&tok, 1, true, &lr, &gr, er);
            c_ok &= promo.forward_tokens(&tok, 1, true, &lp, &gp, ep);
            if (!c_ok || gr != gp || !logits_bit_eq(lr, lp)) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode inline promo step %d mismatch\n", step);
                c_ok = false;
            }
        }
        std::printf("  inline promotion: %d of 8 slots, %llu misses, %llu staged, %llu promoted, %llu inline\n", slots,
                    (unsigned long long)promo.stats().cpu_expert_misses, (unsigned long long)promo.stats().pcie_cold_experts,
                    (unsigned long long)promo.stats().lru_promotions, (unsigned long long)promo.stats().inline_promotions);
        c_ok &= promo.stats().inline_promotions > 0 && promo.stats().cuda_graph_failures == 0;
        const uint64_t inline_t1 = promo.stats().inline_promotions;
        res.reset_slot(0);
        promo.reset_slot(0);
        for (int step = 0; step < 20 && c_ok; ++step) {  // the same with three tokens per step
            const int base = (step / 7) * 11 + 5;
            const int toks[3] = { base % 32, (base + 1) % 32, (base + step % 2) % 32 };
            std::vector<float> lr, lp;
            int gr = -1, gp = -1;
            c_ok &= res.forward_tokens(toks, 3, true, &lr, &gr, er);
            c_ok &= promo.forward_tokens(toks, 3, true, &lp, &gp, ep);
            if (!c_ok || gr != gp || !logits_bit_eq(lr, lp)) {
                std::fprintf(stderr, "[FAIL] cold_gpu_decode inline promo T=3 step %d mismatch\n", step);
                c_ok = false;
            }
        }
        std::printf("  inline promotion, T=3: %llu more inline\n", (unsigned long long)(promo.stats().inline_promotions - inline_t1));
        c_ok &= promo.stats().inline_promotions > inline_t1;
        res.unload();
        promo.unload();

        // The usage profile a running engine saves decides which experts the next start puts on the card.
        const std::string prof = mp8 + ".eprof";
        std::error_code ecp;
        std::filesystem::remove(prof, ecp);
        o_promo.expert_profile = "auto";
        o_promo.promote_thresh = 0;
        NcEngine first, second;
        c_ok = c_ok && first.load(o_promo, ep);
        std::vector<int> toks(24);
        for (int i = 0; i < 24; ++i) toks[(size_t)i] = i % 2;
        int g8 = -1;
        for (int i = 0; i < 24 && c_ok; ++i) c_ok &= first.forward_tokens(&toks[(size_t)i], 1, false, nullptr, &g8, ep);
        first.save_expert_profile();
        c_ok = c_ok && second.load(o_promo, ep);  // while the first still runs, as after a killed process
        for (int i = 0; i < 24 && c_ok; ++i) c_ok &= second.forward_tokens(&toks[(size_t)i], 1, false, nullptr, &g8, ep);
        std::printf("  expert profile: %llu misses before, %llu after\n",
                    (unsigned long long)first.stats().cpu_expert_misses, (unsigned long long)second.stats().cpu_expert_misses);
        c_ok &= second.placement().eprof_loaded && second.stats().cpu_expert_misses < first.stats().cpu_expert_misses;
        first.unload();
        second.unload();
        std::filesystem::remove(prof, ecp);
        std::error_code ec8;
        std::filesystem::remove(mp8, ec8);
    }
    std::printf("[%s] Cold GPU single-copy inline promotion parity & counters\n", c_ok ? "PASS" : "FAIL");
    ok &= c_ok;

    std::error_code ec;
    std::filesystem::remove(mp, ec);
    return ok;
}

static bool test_tq_batched_t1_parity_and_bench() {
    using namespace strata::nemochonk;
    const int L = 768;
    const int I = 4096;
    const int MAX_TASKS = 17;
    const size_t w1b = (size_t)I * (size_t)(L >> 7) * 34u;
    const size_t w2b = (size_t)L * (size_t)(I >> 7) * 34u;
    const size_t exp_b = w1b + w2b;
    const size_t l_cs = nc_act_img_col_bytes(L);
    const size_t i_cs = nc_act_img_col_bytes(I);

    bool ok = true;
    auto chk = [&](cudaError_t e, const char* msg) -> bool {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] test_tq_batched_t1 %s: %s\n", msg, cudaGetErrorString(e));
            ok = false;
            return false;
        }
        return true;
    };

    std::mt19937 rng(0x51A7A101u);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.95f);

    NcQuantType qt = NcQuantType::TQ2_T;
    size_t w1u = w1b;  // bytes of W1 for the type under test
    std::vector<uint8_t> h_exps((size_t)MAX_TASKS * exp_b);
    for (int e = 0; e < MAX_TASKS; ++e) {
        fill_valid_tq(h_exps.data() + (size_t)e * exp_b,       NcQuantType::TQ2_T, I, L, rng);
        fill_valid_tq(h_exps.data() + (size_t)e * exp_b + w1b, NcQuantType::TQ2_T, L, I, rng);
    }
    std::vector<uint16_t> h_lat((size_t)L);
    for (int i = 0; i < L; ++i) h_lat[(size_t)i] = nc_dq::f32_to_bf16_rn(xdist(rng));
    std::vector<float> h_s1((size_t)L), h_s2((size_t)I);
    for (auto& v : h_s1) v = (rng() & 1u) ? 1.0f : -1.0f;
    for (auto& v : h_s2) v = (rng() & 1u) ? 1.0f : -1.0f;

    uint8_t *d_exps = nullptr, *d_lat_q8 = nullptr, *d_inter_ref = nullptr, *d_inter_new = nullptr;
    __nv_bfloat16* d_lat = nullptr;
    const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
    int32_t* d_tok = nullptr;
    float *d_wt = nullptr, *d_acc_ref = nullptr, *d_acc_new = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;

    chk(cudaMalloc(&d_exps, h_exps.size()), "malloc exps");
    chk(cudaMalloc(&d_lat, (size_t)L * sizeof(uint16_t)), "malloc lat");
    chk(cudaMalloc(&d_lat_q8, l_cs), "malloc lat_q8");
    chk(cudaMalloc(&d_inter_ref, (size_t)MAX_TASKS * i_cs), "malloc inter_ref");
    chk(cudaMalloc(&d_inter_new, (size_t)MAX_TASKS * i_cs), "malloc inter_new");
    chk(cudaMalloc(&d_p1, (size_t)MAX_TASKS * sizeof(void*)), "malloc p1");
    chk(cudaMalloc(&d_p2, (size_t)MAX_TASKS * sizeof(void*)), "malloc p2");
    chk(cudaMalloc(&d_tok, (size_t)MAX_TASKS * sizeof(int32_t)), "malloc tok");
    chk(cudaMalloc(&d_wt, (size_t)MAX_TASKS * sizeof(float)), "malloc wt");
    chk(cudaMalloc(&d_acc_ref, (size_t)L * sizeof(float)), "malloc acc_ref");
    chk(cudaMalloc(&d_acc_new, (size_t)L * sizeof(float)), "malloc acc_new");
    chk(cudaMalloc(&d_s1, (size_t)L * sizeof(float)), "malloc s1");
    chk(cudaMalloc(&d_s2, (size_t)I * sizeof(float)), "malloc s2");

    if (ok) {
        chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d exps");
        chk(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d lat");
        chk(cudaMemcpy(d_s1, h_s1.data(), h_s1.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d s1");
        chk(cudaMemcpy(d_s2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d s2");
    }

    auto run_case = [&](int n_tasks, const std::vector<int>& exp_ids, const std::vector<float>& wts,
                        bool had_w1, bool had_w2, const char* tag, int null_task = -1, int expect_tex = -1) {
        if (!ok) return;
        std::vector<const uint8_t*> p1((size_t)n_tasks), p2((size_t)n_tasks);
        std::vector<int32_t> tok((size_t)n_tasks, 0);
        for (int t = 0; t < n_tasks; ++t) {
            const uint8_t* base = d_exps + (size_t)exp_ids[(size_t)t] * exp_b;
            p1[(size_t)t] = base;
            p2[(size_t)t] = base + w1u;
        }
        chk(cudaMemcpy(d_p1, p1.data(), (size_t)n_tasks * sizeof(void*), cudaMemcpyHostToDevice), "h2d p1");
        chk(cudaMemcpy(d_p2, p2.data(), (size_t)n_tasks * sizeof(void*), cudaMemcpyHostToDevice), "h2d p2");
        chk(cudaMemcpy(d_tok, tok.data(), (size_t)n_tasks * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok");
        chk(cudaMemcpy(d_wt, wts.data(), (size_t)n_tasks * sizeof(float), cudaMemcpyHostToDevice), "h2d wt");
        if (null_task >= 0) chk(cudaMemset(d_wt + null_task, 0, sizeof(float)), "zero wt");
        chk(cudaMemset(d_inter_ref, 0xA5, (size_t)n_tasks * i_cs), "memset inter_ref");
        chk(cudaMemset(d_inter_new, 0x5A, (size_t)n_tasks * i_cs), "memset inter_new");
        chk(cudaMemset(d_acc_ref, 0, (size_t)L * sizeof(float)), "zero acc_ref");
        chk(cudaMemset(d_acc_new, 0, (size_t)L * sizeof(float)), "zero acc_new");
        if (!ok) return;

        nc_tq_experts_gpu_batched_ref_qt(qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_lat_q8, d_inter_ref, d_acc_ref,
                                      n_tasks, L, I, 16.0f, had_w1, had_w1 ? d_s1 : nullptr,
                                      had_w2, had_w2 ? d_s2 : nullptr, nullptr);
        chk(cudaGetLastError(), "ref launch");
        if (null_task >= 0) {  // the reference has no check for a missing expert: it ran with weight 0 instead
            const uint8_t* none = nullptr;
            const float w = wts[(size_t)null_task];
            chk(cudaMemcpy(d_p1 + null_task, &none, sizeof(none), cudaMemcpyHostToDevice), "h2d null p1");
            chk(cudaMemcpy(d_p2 + null_task, &none, sizeof(none), cudaMemcpyHostToDevice), "h2d null p2");
            chk(cudaMemcpy(d_wt + null_task, &w, sizeof(w), cudaMemcpyHostToDevice), "h2d null wt");
        }
        const uint64_t launches0 = nc_tq_batched_t1_launches();
        const uint64_t tex0 = nc_tq_tex_launches();

        nc_tq_experts_gpu_batched(d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                  d_lat_q8, d_inter_new, d_acc_new,
                                  n_tasks, L, I, 16.0f, had_w1, had_w1 ? d_s1 : nullptr,
                                  had_w2, had_w2 ? d_s2 : nullptr, nullptr,
                                  qt, qt);
        chk(cudaGetLastError(), "new launch");
#if !defined(STRATA_USE_HIP)
        if (nc_tq_batched_t1_launches() != launches0 + 1) {
            std::fprintf(stderr, "[FAIL] test_tq_batched_t1: the single-token kernels did not run (%s)\n", tag);
            ok = false;
        }
        if (expect_tex >= 0) {
            const uint64_t dtex = nc_tq_tex_launches() - tex0;
            if ((expect_tex == 0 && dtex != 0) || (expect_tex == 1 && dtex != 1)) {
                std::fprintf(stderr, "[FAIL] test_tq_batched_t1: unexpected tex launch delta=%llu want=%d (%s)\n",
                             (unsigned long long)dtex, expect_tex, tag);
                ok = false;
            }
        }
#else
        (void)tex0;
        (void)expect_tex;
#endif
        chk(cudaDeviceSynchronize(), "sync");
        if (!ok) return;

        // W1 output (inter_act_scratch) has no atomicAdd and must be 100% bit-identical for all task counts.
        std::vector<uint8_t> h_iref((size_t)n_tasks * i_cs), h_inew((size_t)n_tasks * i_cs);
        chk(cudaMemcpy(h_iref.data(), d_inter_ref, h_iref.size(), cudaMemcpyDeviceToHost), "d2h inter_ref");
        chk(cudaMemcpy(h_inew.data(), d_inter_new, h_inew.size(), cudaMemcpyDeviceToHost), "d2h inter_new");
        if (null_task >= 0) {  // a missing expert leaves its slot untouched
            std::memset(h_iref.data() + (size_t)null_task * i_cs, 0, i_cs);
            std::memset(h_inew.data() + (size_t)null_task * i_cs, 0, i_cs);
        }
        if (ok && std::memcmp(h_iref.data(), h_inew.data(), h_iref.size()) != 0) {
            std::fprintf(stderr, "[FAIL] test_tq_batched_t1 W1 bit mismatch (%s, n_tasks=%d)\n", tag, n_tasks);
            ok = false;
        }

        std::vector<float> h_aref((size_t)L), h_anew((size_t)L);
        chk(cudaMemcpy(h_aref.data(), d_acc_ref, (size_t)L * sizeof(float), cudaMemcpyDeviceToHost), "d2h acc_ref");
        chk(cudaMemcpy(h_anew.data(), d_acc_new, (size_t)L * sizeof(float), cudaMemcpyDeviceToHost), "d2h acc_new");
        int nz_wt = 0;
        for (float w : wts) if (w != 0.0f) nz_wt++;
        if (ok && nz_wt <= 1) {
            // Single non-zero task or all weight-0: no atomicAdd ordering ambiguity -> strict bit equality.
            if (std::memcmp(h_aref.data(), h_anew.data(), (size_t)L * sizeof(float)) != 0) {
                std::fprintf(stderr, "[FAIL] test_tq_batched_t1 W2 bit mismatch (%s, n_tasks=%d)\n", tag, n_tasks);
                ok = false;
            }
        } else if (ok) {
            // Multi-task atomicAdd into tok 0: the order of the additions varies; each expert is checked bit for bit on its own below.
            float max_d = 0.0f;
            float max_abs = 0.0f;
            for (int i = 0; i < L; ++i) {
                max_d = std::max(max_d, std::fabs(h_aref[(size_t)i] - h_anew[(size_t)i]));
                max_abs = std::max(max_abs, std::fabs(h_aref[(size_t)i]));
            }
            if (!(max_d <= 1e-4f * std::max(1.0f, max_abs))) {
                std::fprintf(stderr, "[FAIL] test_tq_batched_t1 W2 diff too large (%s, n_tasks=%d, max_d=%.6g)\n", tag, n_tasks, max_d);
                ok = false;
            }
        }
    };

    // 1, 3, 10, 17 distinct experts; duplicate experts; weight 0; Hadamard off & on
    for (int nt : {1, 3, 10, 17}) {
        std::vector<int> eids((size_t)nt);
        std::vector<float> wts((size_t)nt);
        for (int t = 0; t < nt; ++t) { eids[(size_t)t] = t; wts[(size_t)t] = wdist(rng); }
        run_case(nt, eids, wts, false, false, "distinct_nohad");
        if (nt == 1 || nt == 10) run_case(nt, eids, wts, true, true, "distinct_had");
    }
    // Duplicate experts (all 10 tasks use expert 0)
    run_case(10, std::vector<int>(10, 0), std::vector<float>(10, 0.25f), false, false, "dup_expert");
    // Weight 0 (all zero, and mixed zero + single non-zero)
    run_case(10, {0,1,2,3,4,5,6,7,8,9}, std::vector<float>(10, 0.0f), false, false, "all_wt0");
    run_case(10, {0,1,2,3,4,5,6,7,8,9}, {0.0f,0.0f,0.0f,0.75f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, false, false, "one_nz_wt0");

#if !defined(STRATA_USE_HIP)
    // Every expert alone (bit-exact W2), a missing expert, the texture path, and the 6- and 7-bit types.
    auto all_alone = [&](const char* tag) {
        for (int e = 0; e < MAX_TASKS; ++e) run_case(1, {e}, {0.7f}, false, false, tag);
    };
    all_alone("alone");
    run_case(3, {0, 1, 2}, {0.3f, 0.4f, 0.5f}, false, false, "missing_expert", 1);
    {
        struct TexReset { ~TexReset() { nc_tq_set_tex_override(-1); } } tex_reset;
        const char* tex_env = std::getenv("STRATA_NC_TQ_TEX");
        const bool env_forces_tex = (tex_env && tex_env[0] == '1' && tex_env[1] == '\0');
        nc_tq_set_tex_override(-1);
        run_case(10, {0,1,2,3,4,5,6,7,8,9}, std::vector<float>(10, 0.3f), true, true, "default_t1", -1, env_forces_tex ? 1 : 0);
        nc_tq_set_tex_override(1);
        all_alone("tex_alone");
        run_case(10, {0,1,2,3,4,5,6,7,8,9}, std::vector<float>(10, 0.3f), true, true, "tex_had", -1, 1);
        nc_tq_set_tex_override(0);
        run_case(10, {0,1,2,3,4,5,6,7,8,9}, std::vector<float>(10, 0.3f), true, true, "tex_off", -1, 0);
        for (NcQuantType q : {NcQuantType::TQK6, NcQuantType::TQK7}) {
            qt = q;
            w1u = (size_t)I * nc_qtype_row_bytes(q, L);
            for (int e = 0; e < MAX_TASKS; ++e) {
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b,       q, I, L, rng);
                fill_valid_tq(h_exps.data() + (size_t)e * exp_b + w1u, q, L, I, rng);
            }
            chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d exps");
            all_alone(q == NcQuantType::TQK6 ? "TQK6" : "TQK7");
        }
        qt = NcQuantType::TQ2_T;
        w1u = w1b;
        for (int e = 0; e < MAX_TASKS; ++e) {
            fill_valid_tq(h_exps.data() + (size_t)e * exp_b,       qt, I, L, rng);
            fill_valid_tq(h_exps.data() + (size_t)e * exp_b + w1b, qt, L, I, rng);
        }
        chk(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "h2d exps");
    }
#endif

    // Median-of-200 timing line (10 different experts, L=768, I=4096) -- informational only
    if (ok) {
        std::vector<const uint8_t*> p1(10), p2(10);
        std::vector<int32_t> tok(10, 0);
        std::vector<float> wts(10, 0.3f);
        for (int t = 0; t < 10; ++t) {
            p1[(size_t)t] = d_exps + (size_t)t * exp_b;
            p2[(size_t)t] = d_exps + (size_t)t * exp_b + w1b;
        }
        cudaMemcpy(d_p1, p1.data(), 10 * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, p2.data(), 10 * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, tok.data(), 10 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, wts.data(), 10 * sizeof(float), cudaMemcpyHostToDevice);

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        constexpr int N_IT = 200;
        std::vector<float> t_old(N_IT), t_new(N_IT);

        for (int i = 0; i < 10; ++i) {
            nc_tq_experts_gpu_batched_ref(nullptr, 1, d_p1, d_p2, d_tok, d_wt,
                                          d_lat_q8, d_inter_ref, d_acc_ref,
                                          10, L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
        }
        for (int i = 0; i < N_IT; ++i) {
            cudaEventRecord(ev0);
            nc_tq_experts_gpu_batched_ref(nullptr, 1, d_p1, d_p2, d_tok, d_wt,
                                          d_lat_q8, d_inter_ref, d_acc_ref,
                                          10, L, I, 16.0f, false, nullptr, false, nullptr, nullptr);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            t_old[(size_t)i] = ms * 1000.0f;
        }
        for (int i = 0; i < 10; ++i) {
            nc_tq_experts_gpu_batched(nullptr, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_lat_q8, d_inter_new, d_acc_new,
                                      10, L, I, 16.0f, false, nullptr, false, nullptr, nullptr,
                                      NcQuantType::TQ2_T, NcQuantType::TQ2_T);
        }
        for (int i = 0; i < N_IT; ++i) {
            cudaEventRecord(ev0);
            nc_tq_experts_gpu_batched(nullptr, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_lat_q8, d_inter_new, d_acc_new,
                                      10, L, I, 16.0f, false, nullptr, false, nullptr, nullptr,
                                      NcQuantType::TQ2_T, NcQuantType::TQ2_T);
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            t_new[(size_t)i] = ms * 1000.0f;
        }
        std::sort(t_old.begin(), t_old.end());
        std::sort(t_new.begin(), t_new.end());
        std::printf("[BENCH] tq_batched_t1 (10x 768x4096 TQ2_T, median of 200): old=%.1f us  new=%.1f us\n",
                    t_old[N_IT / 2], t_new[N_IT / 2]);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    cudaFree(d_exps); cudaFree(d_lat); cudaFree(d_lat_q8);
    cudaFree(d_inter_ref); cudaFree(d_inter_new);
    cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_tok); cudaFree(d_wt);
    cudaFree(d_acc_ref); cudaFree(d_acc_new); cudaFree(d_s1); cudaFree(d_s2);
    std::printf("[%s] test_tq_batched_t1_parity_and_bench\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gdp_multi_gemv_t1_parity_and_bench() {
    using namespace strata::nemochonk;
    const int K = 3072;
    const int ns_all[3][6] = {{3072, 9216, 4608, 1536, 24, 72}, {3072, 9216, 4608, 1536, 24, 72}, {3071, 9213, 7, 1533, 1, 71}};  // last: partly filled blocks
    const NcQuantType mixes[3][6] = {
        {NcQuantType::Q4_K, NcQuantType::Q4_K, NcQuantType::Q4_K, NcQuantType::Q4_K, NcQuantType::Q8_0, NcQuantType::Q8_0},
        {NcQuantType::Q4_K, NcQuantType::Q4_K, NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q8_0, NcQuantType::Q8_0},
        {NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q4_K, NcQuantType::Q8_0, NcQuantType::Q4_K, NcQuantType::Q6_K},
    };
    const char* mix_names[3] = {"qkv+gate=Q4_K,ab=Q8_0", "qkv=Q4_K,gate=Q6_K,ab=Q8_0", "odd sizes"};

    bool ok = true;
    auto chk = [&](cudaError_t e, const char* msg) -> bool {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] test_gdp_multi_gemv_t1 %s: %s\n", msg, cudaGetErrorString(e));
            ok = false;
            return false;
        }
        return true;
    };

    std::mt19937 rng(0x51A7A202u);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    std::vector<uint16_t> h_x((size_t)K);
    for (int i = 0; i < K; ++i) h_x[(size_t)i] = nc_dq::f32_to_bf16_rn(xdist(rng));

    __nv_bfloat16* d_x = nullptr;
    uint8_t* d_x_q8 = nullptr;
    chk(cudaMalloc(&d_x, (size_t)K * sizeof(uint16_t)), "malloc x");
    chk(cudaMalloc(&d_x_q8, nc_act_img_col_bytes(K)), "malloc x_q8");
    if (ok) {
        chk(cudaMemcpy(d_x, h_x.data(), (size_t)K * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d x");
        nc_quant_bf16_to_act_img(d_x, d_x_q8, 1, K, nullptr);
        chk(cudaDeviceSynchronize(), "quant x");
    }

    auto lin1 = [&](NcQuantType qt, const uint8_t* w, __nv_bfloat16* out, int n) {
        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = const_cast<uint8_t*>(w); lw.N = n; lw.K = K;
        nc_kquant_linear(nullptr, d_x, d_x_q8, lw, out, 1, nullptr, nullptr, nullptr, 0);
    };

    for (int m = 0; m < 3 && ok; ++m) {
        const int* ns = ns_all[m];
        uint8_t* d_w[6] = {};
        __nv_bfloat16* d_ref[6] = {};
        __nv_bfloat16* d_new[6] = {};
        const uint8_t* ws_p[6] = {};
        for (int i = 0; i < 6 && ok; ++i) {
            const size_t wb = (size_t)ns[i] * nc_qtype_row_bytes(mixes[m][i], K);
            std::vector<uint8_t> hw(wb);
            fill_valid_kquant(mixes[m][i], hw.data(), ns[i], K, rng);
            chk(cudaMalloc(&d_w[i], wb), "malloc w");
            chk(cudaMalloc(&d_ref[i], (size_t)ns[i] * sizeof(uint16_t)), "malloc ref");
            chk(cudaMalloc(&d_new[i], (size_t)ns[i] * sizeof(uint16_t)), "malloc new");
            if (ok) {
                chk(cudaMemcpy(d_w[i], hw.data(), wb, cudaMemcpyHostToDevice), "h2d w");
                chk(cudaMemset(d_ref[i], 0xA5, (size_t)ns[i] * sizeof(uint16_t)), "memset ref");
                chk(cudaMemset(d_new[i], 0x5A, (size_t)ns[i] * sizeof(uint16_t)), "memset new");
                ws_p[i] = d_w[i];
            }
        }

        if (ok) {
            for (int i = 0; i < 6; ++i) {
                lin1(mixes[m][i], d_w[i], d_ref[i], ns[i]);
            }
            chk(cudaGetLastError(), "old 6 launches");

            if (nc_kquant_multi_t1_qtype_ok(mixes[m][0])) {
                nc_kquant_linear_multi_t1(6, mixes[m], ws_p, d_new, ns, d_x_q8, K, nullptr);
            } else {
#if !defined(STRATA_USE_HIP)
                std::fprintf(stderr, "[FAIL] test_gdp_multi_gemv_t1: the merged kernel refuses Q4_K\n");
                ok = false;
#endif
                for (int i = 0; i < 6; ++i) {
                    lin1(mixes[m][i], d_w[i], d_new[i], ns[i]);
                }
            }
            chk(cudaGetLastError(), "new multi launch");
            chk(cudaDeviceSynchronize(), "sync");

            for (int i = 0; i < 6 && ok; ++i) {
                std::vector<uint16_t> href((size_t)ns[i]), hnew((size_t)ns[i]);
                chk(cudaMemcpy(href.data(), d_ref[i], (size_t)ns[i] * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h ref");
                chk(cudaMemcpy(hnew.data(), d_new[i], (size_t)ns[i] * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h new");
                if (ok && std::memcmp(href.data(), hnew.data(), (size_t)ns[i] * sizeof(uint16_t)) != 0) {
                    std::fprintf(stderr, "[FAIL] test_gdp_multi_gemv_t1 bit mismatch (%s, proj=%d N=%d)\n",
                                 mix_names[m], i, ns[i]);
                    ok = false;
                }
            }

            // Median-of-200 timing line (old 6 launches vs new 1 launch) -- informational only
            if (ok && m < 2 && nc_kquant_multi_t1_qtype_ok(mixes[m][0])) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                constexpr int N_IT = 200;
                std::vector<float> t_old(N_IT), t_new(N_IT);
                for (int it = 0; it < 10; ++it) {
                    for (int i = 0; i < 6; ++i)
                        lin1(mixes[m][i], d_w[i], d_ref[i], ns[i]);
                }
                for (int it = 0; it < N_IT; ++it) {
                    cudaEventRecord(ev0);
                    for (int i = 0; i < 6; ++i)
                        lin1(mixes[m][i], d_w[i], d_ref[i], ns[i]);
                    cudaEventRecord(ev1);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    t_old[(size_t)it] = ms * 1000.0f;
                }
                for (int it = 0; it < 10; ++it) {
                    nc_kquant_linear_multi_t1(6, mixes[m], ws_p, d_new, ns, d_x_q8, K, nullptr);
                }
                for (int it = 0; it < N_IT; ++it) {
                    cudaEventRecord(ev0);
                    nc_kquant_linear_multi_t1(6, mixes[m], ws_p, d_new, ns, d_x_q8, K, nullptr);
                    cudaEventRecord(ev1);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    t_new[(size_t)it] = ms * 1000.0f;
                }
                std::sort(t_old.begin(), t_old.end());
                std::sort(t_new.begin(), t_new.end());
                std::printf("[BENCH] gdp_multi_t1 (%s, median of 200): old=%.1f us  new=%.1f us\n",
                            mix_names[m], t_old[N_IT / 2], t_new[N_IT / 2]);
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
        }

        for (int i = 0; i < 6; ++i) {
            cudaFree(d_w[i]);
            cudaFree(d_ref[i]);
            cudaFree(d_new[i]);
        }
    }

    cudaFree(d_x);
    cudaFree(d_x_q8);
    std::printf("[%s] test_gdp_multi_gemv_t1_parity_and_bench\n", ok ? "PASS" : "FAIL");
    return ok;
}


static bool test_one_block_kernels_part3_parity_and_bench() {
    auto run_median_us = [](auto&& fn) -> double {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        for (int i = 0; i < 10; ++i) fn();
        cudaDeviceSynchronize();
        std::vector<float> times(200);
        for (int i = 0; i < 200; ++i) {
            cudaEventRecord(ev0, nullptr);
            fn();
            cudaEventRecord(ev1, nullptr);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            times[(size_t)i] = ms * 1000.0f;
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        std::sort(times.begin(), times.end());
        return (double)times[100];
    };

    std::mt19937 rng(30303);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. nc_wide_write_read_rmsnorm vs nc_wide_write + nc_wide_read_rmsnorm (bit-identical)
    const int wide_Hs[2] = {3072, 5632};
    for (int hi = 0; hi < 2; ++hi) {
        const int H = wide_Hs[hi];
        const int R = 3;
        const size_t q8_col = nc_act_img_col_bytes(H);
        for (int T : {1, 3}) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool use_extra = (mode == 1);
                const bool prebaked = (mode == 1);
                const float eps = 1e-6f;
                const float max_forget = 0.25f;

                std::vector<float> h_st((size_t)T * R * H);
                for (float& v : h_st) v = nd(rng);
                std::vector<uint16_t> h_upd((size_t)T * H), h_ext((size_t)T * H), h_nw((size_t)H);
                for (auto& v : h_upd) v = f32_to_bf16(nd(rng));
                for (auto& v : h_ext) v = f32_to_bf16(nd(rng));
                for (auto& v : h_nw)  v = f32_to_bf16(1.0f + 0.1f * nd(rng));
                float h_wp[3] = {0.3f, -0.2f, 0.5f};
                float h_rp[3] = {0.9f, 0.85f, 0.95f};
                float h_rd[3] = {0.4f, 0.6f, 0.2f};

                float *d_st_ref = nullptr, *d_st_new = nullptr, *d_wp = nullptr, *d_rp = nullptr, *d_rd = nullptr;
                __nv_bfloat16 *d_upd = nullptr, *d_ext = nullptr, *d_nw = nullptr, *d_out_ref = nullptr, *d_out_new = nullptr;
                uint8_t *d_q8_ref = nullptr, *d_q8_new = nullptr;
                cudaMalloc(&d_st_ref, h_st.size() * 4);
                cudaMalloc(&d_st_new, h_st.size() * 4);
                cudaMalloc(&d_wp, 12); cudaMalloc(&d_rp, 12); cudaMalloc(&d_rd, 12);
                cudaMalloc(&d_upd, h_upd.size() * 2);
                cudaMalloc(&d_ext, h_ext.size() * 2);
                cudaMalloc(&d_nw, h_nw.size() * 2);
                cudaMalloc(&d_out_ref, (size_t)T * H * 2);
                cudaMalloc(&d_out_new, (size_t)T * H * 2);
                cudaMalloc(&d_q8_ref, (size_t)T * q8_col);
                cudaMalloc(&d_q8_new, (size_t)T * q8_col);

                cudaMemcpy(d_st_ref, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_st_new, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_wp, h_wp, 12, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rp, h_rp, 12, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rd, h_rd, 12, cudaMemcpyHostToDevice);
                cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice);
                cudaMemset(d_q8_ref, 0xA5, (size_t)T * q8_col);
                cudaMemset(d_q8_new, 0x5A, (size_t)T * q8_col);

                const __nv_bfloat16* ext_ptr = use_extra ? d_ext : nullptr;
                nc_wide_write(d_st_ref, d_upd, ext_ptr, d_wp, d_rp, max_forget, T, H, R, nullptr, prebaked);
                nc_wide_read_rmsnorm(d_st_ref, d_rd, d_nw, d_out_ref, T, H, R, eps, nullptr, prebaked, d_q8_ref);

                nc_wide_write_read_rmsnorm(d_st_new, d_upd, ext_ptr, d_wp, d_rp, max_forget,
                                           d_rd, d_nw, d_out_new, T, H, R, eps, nullptr, prebaked, d_q8_new);
                cudaDeviceSynchronize();

                std::vector<float> st_ref(h_st.size()), st_new(h_st.size());
                std::vector<uint16_t> out_ref((size_t)T * H), out_new((size_t)T * H);
                std::vector<uint8_t> q8_ref((size_t)T * q8_col), q8_new((size_t)T * q8_col);
                cudaMemcpy(st_ref.data(), d_st_ref, h_st.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(st_new.data(), d_st_new, h_st.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(out_new.data(), d_out_new, out_new.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(q8_ref.data(), d_q8_ref, q8_ref.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(q8_new.data(), d_q8_new, q8_new.size(), cudaMemcpyDeviceToHost);

                const bool ok_st  = (std::memcmp(st_ref.data(), st_new.data(), h_st.size() * 4) == 0);
                const bool ok_out = (std::memcmp(out_ref.data(), out_new.data(), out_ref.size() * 2) == 0);
                const bool ok_q8  = (std::memcmp(q8_ref.data(), q8_new.data(), q8_ref.size()) == 0);

                if (H == 3072 && T == 1 && mode == 0) {
                    const double us_sep = run_median_us([&]() {
                        nc_wide_write(d_st_ref, d_upd, nullptr, d_wp, d_rp, max_forget, 1, H, R, nullptr, true);
                        nc_wide_read_rmsnorm(d_st_ref, d_rd, d_nw, d_out_ref, 1, H, R, eps, nullptr, true, d_q8_ref);
                    });
                    const double us_fused = run_median_us([&]() {
                        nc_wide_write_read_rmsnorm(d_st_new, d_upd, nullptr, d_wp, d_rp, max_forget,
                                                   d_rd, d_nw, d_out_new, 1, H, R, eps, nullptr, true, d_q8_new);
                    });
                    std::printf("[BENCH] wide_write+read_rmsnorm T=1 H=3072: sep=%.2f us  fused=%.2f us  speedup=%.2fx\n",
                                us_sep, us_fused, us_sep / std::max(us_fused, 1e-6));
                }

                cudaFree(d_st_ref); cudaFree(d_st_new); cudaFree(d_wp); cudaFree(d_rp); cudaFree(d_rd);
                cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_nw); cudaFree(d_out_ref); cudaFree(d_out_new);
                cudaFree(d_q8_ref); cudaFree(d_q8_new);

                if (!ok_st || !ok_out || !ok_q8) {
                    std::printf("[TEST] part3 wide_write_read_rmsnorm H=%d T=%d mode=%d: FAIL (st=%d out=%d q8=%d)\n",
                                H, T, mode, (int)ok_st, (int)ok_out, (int)ok_q8);
                    return false;
                }
            }
        }
    }

    // 2. nc_rmsnorm_f32_to_bf16 register-cached path (H = 768 and H = 3072) + fused Q8_1 parity & timing
    for (int H : {768, 3072}) {
        const float eps = 1e-6f;
        const size_t q8_col = nc_act_img_col_bytes(H);
        std::vector<float> h_in((size_t)H);
        std::vector<uint16_t> h_w((size_t)H);
        for (float& v : h_in) v = nd(rng);
        for (uint16_t& v : h_w) v = f32_to_bf16(1.0f + 0.1f * nd(rng));

        float* d_in = nullptr;
        __nv_bfloat16 *d_w = nullptr, *d_out = nullptr;
        uint8_t *d_q8_fused = nullptr, *d_q8_sep = nullptr;
        cudaMalloc(&d_in, (size_t)H * 4);
        cudaMalloc(&d_w, (size_t)H * 2);
        cudaMalloc(&d_out, (size_t)H * 2);
        cudaMalloc(&d_q8_fused, q8_col);
        cudaMalloc(&d_q8_sep, q8_col);
        cudaMemcpy(d_in, h_in.data(), (size_t)H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), (size_t)H * 2, cudaMemcpyHostToDevice);

        nc_rmsnorm_f32_to_bf16(d_in, d_w, d_out, 1, H, eps, nullptr, d_q8_fused);
        nc_quant_bf16_to_act_img(d_out, d_q8_sep, 1, H, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> g_out((size_t)H);
        std::vector<uint8_t> q8_f(q8_col), q8_s(q8_col);
        cudaMemcpy(g_out.data(), d_out, (size_t)H * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q8_f.data(), d_q8_fused, q8_col, cudaMemcpyDeviceToHost);
        cudaMemcpy(q8_s.data(), d_q8_sep, q8_col, cudaMemcpyDeviceToHost);

        double sumsq = 0.0;
        for (int i = 0; i < H; ++i) sumsq += (double)h_in[(size_t)i] * (double)h_in[(size_t)i];
        const float inv = 1.0f / std::sqrt((float)(sumsq / (double)H) + eps);
        double max_err = 0.0;
        for (int i = 0; i < H; ++i) {
            const float ref = bf16_to_f32(f32_to_bf16(h_in[(size_t)i] * inv * bf16_to_f32(h_w[(size_t)i])));
            const float got = bf16_to_f32(g_out[(size_t)i]);
            max_err = std::max(max_err, (double)std::fabs(ref - got));
        }
        const bool ok_q8 = (std::memcmp(q8_f.data(), q8_s.data(), q8_col) == 0);

        if (H == 768) {
            const double us_norm = run_median_us([&]() {
                nc_rmsnorm_f32_to_bf16(d_in, d_w, d_out, 1, H, eps, nullptr, d_q8_fused);
            });
            std::printf("[BENCH] rmsnorm_f32_to_bf16+q8 T=1 H=768: %.2f us\n", us_norm);
        }

        cudaFree(d_in); cudaFree(d_w); cudaFree(d_out); cudaFree(d_q8_fused); cudaFree(d_q8_sep);
        if (max_err > 1e-2 || !ok_q8) {
            std::printf("[TEST] part3 rmsnorm_f32_to_bf16 H=%d: FAIL (max_err=%.6g q8=%d)\n", H, max_err, (int)ok_q8);
            return false;
        }
    }

    // 2b. Both input types, 1 and 3 tokens, widths that do not fill the last round: at most one bf16 step from the CPU.
    for (int H : {768, 1000, 3072}) for (int T : {1, 3}) for (int bf : {0, 1}) {
        std::vector<float> h_in((size_t)T * H);
        std::vector<uint16_t> h_in16(h_in.size()), h_w((size_t)H), g_out(h_in.size());
        for (size_t i = 0; i < h_in.size(); ++i) {
            h_in[i] = nd(rng) * (float)(1 + i / (size_t)H);
            h_in16[i] = f32_to_bf16(h_in[i]);
            if (bf) h_in[i] = bf16_to_f32(h_in16[i]);
        }
        for (uint16_t& v : h_w) v = f32_to_bf16(1.0f + 0.1f * nd(rng));
        void* d_in = nullptr;
        __nv_bfloat16 *d_w = nullptr, *d_out = nullptr;
        cudaMalloc(&d_in, h_in.size() * 4); cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_out, g_out.size() * 2);
        cudaMemcpy(d_in, bf ? (const void*)h_in16.data() : (const void*)h_in.data(), h_in.size() * (bf ? 2 : 4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        if (bf) nc_rmsnorm_bf16((const __nv_bfloat16*)d_in, d_w, d_out, T, H, 1e-6f, nullptr);
        else    nc_rmsnorm_f32_to_bf16((const float*)d_in, d_w, d_out, T, H, 1e-6f, nullptr, nullptr);
        cudaMemcpy(g_out.data(), d_out, g_out.size() * 2, cudaMemcpyDeviceToHost);
        cudaFree(d_in); cudaFree(d_w); cudaFree(d_out);
        int off = 0, wide = 0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)h_in[(size_t)t * H + i] * h_in[(size_t)t * H + i];
            const float inv = 1.0f / std::sqrt((float)(ss / (double)H) + 1e-6f);
            for (int i = 0; i < H; ++i) {
                const int d = std::abs((int)f32_to_bf16(h_in[(size_t)t * H + i] * inv * bf16_to_f32(h_w[(size_t)i])) - (int)g_out[(size_t)t * H + i]);
                off += d != 0;
                wide += d > 1;
            }
        }
        if (wide != 0 || off * 100 > T * H) {
            std::printf("[TEST] part3 rmsnorm H=%d T=%d bf16=%d: FAIL (%d of %d differ, %d by more than one step)\n", H, T, bf, off, T * H, wide);
            return false;
        }
    }

    // 3. nc_moe_router_topk (1-barrier 2-phase) + nc_moe_router_topk_t1_tasks bit-exact parity & timing
    {
        const int E = 512, K = 10;
        const float routed_scale = 2.5f;
        std::vector<float> h_logits((size_t)E), h_biases((size_t)E);
        for (int e = 0; e < E; ++e) {
            h_logits[(size_t)e] = nd(rng) * 2.0f;
            h_biases[(size_t)e] = nd(rng) * 0.1f;
        }
        // Inject tie and NaN bias to exercise sanitization and tie-break order.
        h_logits[17] = h_logits[273];
        h_biases[17] = h_biases[273];
        h_biases[99] = std::numeric_limits<float>::quiet_NaN();

        std::vector<const uint8_t*> h_exp_w1((size_t)E), h_exp_w2((size_t)E);
        for (int e = 0; e < E; ++e) {
            h_exp_w1[(size_t)e] = reinterpret_cast<const uint8_t*>((uintptr_t)(0x100000u + (uintptr_t)e * 64u));
            h_exp_w2[(size_t)e] = reinterpret_cast<const uint8_t*>((uintptr_t)(0x200000u + (uintptr_t)e * 64u));
        }

        float *d_lg = nullptr, *d_bi = nullptr, *d_wts_ref = nullptr, *d_wts_new = nullptr, *d_tw_ref = nullptr, *d_tw_new = nullptr;
        int32_t *d_ids_ref = nullptr, *d_ids_new = nullptr, *d_tok_ref = nullptr, *d_tok_new = nullptr;
        const uint8_t **d_ew1 = nullptr, **d_ew2 = nullptr, **d_ow1_ref = nullptr, **d_ow2_ref = nullptr, **d_ow1_new = nullptr, **d_ow2_new = nullptr;
        cudaMalloc(&d_lg, (size_t)E * 4); cudaMalloc(&d_bi, (size_t)E * 4);
        cudaMalloc(&d_ids_ref, (size_t)K * 4); cudaMalloc(&d_ids_new, (size_t)K * 4);
        cudaMalloc(&d_wts_ref, (size_t)K * 4); cudaMalloc(&d_wts_new, (size_t)K * 4);
        cudaMalloc(&d_tok_ref, (size_t)K * 4); cudaMalloc(&d_tok_new, (size_t)K * 4);
        cudaMalloc(&d_tw_ref, (size_t)K * 4);  cudaMalloc(&d_tw_new, (size_t)K * 4);
        cudaMalloc(&d_ew1, (size_t)E * sizeof(void*)); cudaMalloc(&d_ew2, (size_t)E * sizeof(void*));
        cudaMalloc(&d_ow1_ref, (size_t)K * sizeof(void*)); cudaMalloc(&d_ow2_ref, (size_t)K * sizeof(void*));
        cudaMalloc(&d_ow1_new, (size_t)K * sizeof(void*)); cudaMalloc(&d_ow2_new, (size_t)K * sizeof(void*));

        cudaMemcpy(d_lg, h_logits.data(), (size_t)E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bi, h_biases.data(), (size_t)E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ew1, h_exp_w1.data(), (size_t)E * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ew2, h_exp_w2.data(), (size_t)E * sizeof(void*), cudaMemcpyHostToDevice);

        for (bool bias_in_score : {true, false}) {
            nc_moe_router_topk(d_lg, d_bi, d_ids_ref, d_wts_ref, 1, E, K, routed_scale, bias_in_score, nullptr);
            nc_moe_route_t1_tasks(d_ids_ref, d_wts_ref, d_ew1, d_ew2, E, K, d_ow1_ref, d_ow2_ref, d_tok_ref, d_tw_ref, nullptr);

            nc_moe_router_topk_t1_tasks(d_lg, d_bi, d_ids_new, d_wts_new, d_ew1, d_ew2, E, K, routed_scale, bias_in_score,
                                        d_ow1_new, d_ow2_new, d_tok_new, d_tw_new, nullptr);
            cudaDeviceSynchronize();

            std::vector<int32_t> id_r(K), id_n(K), tk_r(K), tk_n(K);
            std::vector<float> wt_r(K), wt_n(K), tw_r(K), tw_n(K);
            std::vector<const uint8_t*> p1_r(K), p1_n(K), p2_r(K), p2_n(K);
            cudaMemcpy(id_r.data(), d_ids_ref, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(id_n.data(), d_ids_new, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wt_r.data(), d_wts_ref, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wt_n.data(), d_wts_new, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tk_r.data(), d_tok_ref, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tk_n.data(), d_tok_new, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tw_r.data(), d_tw_ref, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tw_n.data(), d_tw_new, (size_t)K * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(p1_r.data(), d_ow1_ref, (size_t)K * sizeof(void*), cudaMemcpyDeviceToHost);
            cudaMemcpy(p1_n.data(), d_ow1_new, (size_t)K * sizeof(void*), cudaMemcpyDeviceToHost);
            cudaMemcpy(p2_r.data(), d_ow2_ref, (size_t)K * sizeof(void*), cudaMemcpyDeviceToHost);
            cudaMemcpy(p2_n.data(), d_ow2_new, (size_t)K * sizeof(void*), cudaMemcpyDeviceToHost);

            // Also cross-check ids against CPU reference sort (strict total order).
            std::vector<int> order((size_t)E);
            std::vector<float> keys((size_t)E), scores((size_t)E);
            for (int e = 0; e < E; ++e) {
                order[(size_t)e] = e;
                float lg = h_logits[(size_t)e];
                float sc = (lg <= -88.0f) ? 0.0f : (lg >= 88.0f ? 1.0f : 1.0f / (1.0f + std::exp(-lg)));
                float bi = std::isnan(h_biases[(size_t)e]) ? 0.0f : h_biases[(size_t)e];
                float ky = bias_in_score ? (sc + bi) : (lg + bi);
                scores[(size_t)e] = sc;
                keys[(size_t)e] = std::isfinite(ky) ? ky : -std::numeric_limits<float>::max();
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                if (keys[(size_t)a] != keys[(size_t)b]) return keys[(size_t)a] > keys[(size_t)b];
                return a < b;
            });
            bool cpu_ids_ok = true;
            float cpu_sum = 0.0f;
            for (int k = 0; k < K; ++k) cpu_sum += scores[(size_t)order[(size_t)k]];
            for (int k = 0; k < K; ++k) {
                if (id_n[(size_t)k] != order[(size_t)k]) cpu_ids_ok = false;
                const float want = scores[(size_t)order[(size_t)k]] * (routed_scale / cpu_sum);
                if (!(std::fabs(wt_n[(size_t)k] - want) <= 1e-5f * want) || tw_n[(size_t)k] != wt_n[(size_t)k]) cpu_ids_ok = false;
            }
            // Three tokens at once must give the same answer for each row as one token alone.
            {
                std::vector<float> lg3;
                for (int s : {0, 100, 0}) for (int e = 0; e < E; ++e) lg3.push_back(h_logits[(size_t)((e + s) % E)]);
                float *d_lg3 = nullptr, *d_wt3 = nullptr, *d_wt1 = nullptr;
                int32_t *d_id3 = nullptr, *d_id1 = nullptr;
                cudaMalloc(&d_lg3, lg3.size() * 4); cudaMalloc(&d_wt3, (size_t)3 * K * 4); cudaMalloc(&d_wt1, (size_t)K * 4);
                cudaMalloc(&d_id3, (size_t)3 * K * 4); cudaMalloc(&d_id1, (size_t)K * 4);
                cudaMemcpy(d_lg3, lg3.data(), lg3.size() * 4, cudaMemcpyHostToDevice);
                nc_moe_router_topk(d_lg3, d_bi, d_id3, d_wt3, 3, E, K, routed_scale, bias_in_score, nullptr);
                std::vector<int32_t> i3((size_t)3 * K), i1((size_t)K);
                std::vector<float> w3((size_t)3 * K), w1((size_t)K);
                cudaMemcpy(i3.data(), d_id3, i3.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w3.data(), d_wt3, w3.size() * 4, cudaMemcpyDeviceToHost);
                for (int r = 0; r < 3; ++r) {
                    nc_moe_router_topk(d_lg3 + (size_t)r * E, d_bi, d_id1, d_wt1, 1, E, K, routed_scale, bias_in_score, nullptr);
                    cudaMemcpy(i1.data(), d_id1, i1.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(w1.data(), d_wt1, w1.size() * 4, cudaMemcpyDeviceToHost);
                    if (std::memcmp(i1.data(), i3.data() + (size_t)r * K, (size_t)K * 4) != 0 ||
                        std::memcmp(w1.data(), w3.data() + (size_t)r * K, (size_t)K * 4) != 0) cpu_ids_ok = false;
                }
                cudaFree(d_lg3); cudaFree(d_wt3); cudaFree(d_wt1); cudaFree(d_id3); cudaFree(d_id1);
            }

            const bool eq = cpu_ids_ok
                && std::memcmp(id_r.data(), id_n.data(), (size_t)K * 4) == 0
                && std::memcmp(wt_r.data(), wt_n.data(), (size_t)K * 4) == 0
                && std::memcmp(tk_r.data(), tk_n.data(), (size_t)K * 4) == 0
                && std::memcmp(tw_r.data(), tw_n.data(), (size_t)K * 4) == 0
                && std::memcmp(p1_r.data(), p1_n.data(), (size_t)K * sizeof(void*)) == 0
                && std::memcmp(p2_r.data(), p2_n.data(), (size_t)K * sizeof(void*)) == 0;
            if (!eq) {
                std::printf("[TEST] part3 router_topk_t1_tasks bias_in_score=%d: FAIL\n", (int)bias_in_score);
                cudaFree(d_lg); cudaFree(d_bi); cudaFree(d_ids_ref); cudaFree(d_ids_new);
                cudaFree(d_wts_ref); cudaFree(d_wts_new); cudaFree(d_tok_ref); cudaFree(d_tok_new);
                cudaFree(d_tw_ref); cudaFree(d_tw_new); cudaFree(d_ew1); cudaFree(d_ew2);
                cudaFree(d_ow1_ref); cudaFree(d_ow2_ref); cudaFree(d_ow1_new); cudaFree(d_ow2_new);
                return false;
            }
        }

        const double us_sep = run_median_us([&]() {
            nc_moe_router_topk(d_lg, d_bi, d_ids_ref, d_wts_ref, 1, E, K, routed_scale, true, nullptr);
            nc_moe_route_t1_tasks(d_ids_ref, d_wts_ref, d_ew1, d_ew2, E, K, d_ow1_ref, d_ow2_ref, d_tok_ref, d_tw_ref, nullptr);
        });
        const double us_fused = run_median_us([&]() {
            nc_moe_router_topk_t1_tasks(d_lg, d_bi, d_ids_new, d_wts_new, d_ew1, d_ew2, E, K, routed_scale, true,
                                        d_ow1_new, d_ow2_new, d_tok_new, d_tw_new, nullptr);
        });
        std::printf("[BENCH] router_topk+t1_tasks T=1 E=512 K=10: sep=%.2f us  fused=%.2f us  speedup=%.2fx\n",
                    us_sep, us_fused, us_sep / std::max(us_fused, 1e-6));

        cudaFree(d_lg); cudaFree(d_bi); cudaFree(d_ids_ref); cudaFree(d_ids_new);
        cudaFree(d_wts_ref); cudaFree(d_wts_new); cudaFree(d_tok_ref); cudaFree(d_tok_new);
        cudaFree(d_tw_ref); cudaFree(d_tw_new); cudaFree(d_ew1); cudaFree(d_ew2);
        cudaFree(d_ow1_ref); cudaFree(d_ow2_ref); cudaFree(d_ow1_new); cudaFree(d_ow2_new);
    }

    std::printf("[TEST] part3 one-block kernels parity: PASS\n");
    return true;
}


static bool test_kq_bf16_f16_cast_bitexact() {
    bool ok = true;
    auto ck = [&](cudaError_t e, const char* msg) -> bool {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] test_kq_bf16_f16_cast %s: %s\n", msg, cudaGetErrorString(e));
            ok = false;
            return false;
        }
        return true;
    };

    // 1. Exhaustive 65,536-value bit-identity check (both directions)
    constexpr int N_ALL = 65536;
    std::vector<uint16_t> h_in(N_ALL), h_got(N_ALL), h_ref(N_ALL);
    for (int i = 0; i < N_ALL; ++i) h_in[(size_t)i] = (uint16_t)i;

    uint16_t *d_in = nullptr, *d_got = nullptr, *d_ref = nullptr;
    constexpr int PAD = 16;
    const size_t buf_bytes = (size_t)(N_ALL + 2 * PAD) * sizeof(uint16_t);
    if (!ck(cudaMalloc(&d_in, buf_bytes), "malloc d_in") ||
        !ck(cudaMalloc(&d_got, buf_bytes), "malloc d_got") ||
        !ck(cudaMalloc(&d_ref, buf_bytes), "malloc d_ref")) {
        if (d_in) cudaFree(d_in); if (d_got) cudaFree(d_got); if (d_ref) cudaFree(d_ref);
        return false;
    }

    auto check_pair = [&](int in_off, int out_off, int len, const char* tag) {
        const uint16_t kCanary = 0xA55Au;
        std::vector<uint16_t> pad_in((size_t)(len + in_off + PAD), 0u);
        for (int i = 0; i < len; ++i) pad_in[(size_t)(in_off + i)] = h_in[(size_t)(i & 0xFFFF)];
        std::vector<uint16_t> pad_init((size_t)(len + out_off + PAD), kCanary);
        std::vector<uint16_t> got_buf((size_t)(len + out_off + PAD)), ref_buf((size_t)(len + out_off + PAD));

        if (!ck(cudaMemcpy(d_in, pad_in.data(), pad_in.size() * 2, cudaMemcpyHostToDevice), "H2D in")) return;

        // BF16 -> F16
        if (!ck(cudaMemcpy(d_got, pad_init.data(), pad_init.size() * 2, cudaMemcpyHostToDevice), "H2D got")) return;
        if (!ck(cudaMemcpy(d_ref, pad_init.data(), pad_init.size() * 2, cudaMemcpyHostToDevice), "H2D ref")) return;
        nc_kq_bf16_to_f16(reinterpret_cast<const __nv_bfloat16*>(d_in + in_off),
                          reinterpret_cast<__half*>(d_got + out_off), len, nullptr);
        nc_kq_bf16_to_f16_ref(reinterpret_cast<const __nv_bfloat16*>(d_in + in_off),
                              reinterpret_cast<__half*>(d_ref + out_off), len, nullptr);
        if (!ck(cudaDeviceSynchronize(), "sync b2h") ||
            !ck(cudaMemcpy(got_buf.data(), d_got, got_buf.size() * 2, cudaMemcpyDeviceToHost), "D2H got b2h") ||
            !ck(cudaMemcpy(ref_buf.data(), d_ref, ref_buf.size() * 2, cudaMemcpyDeviceToHost), "D2H ref b2h")) return;
        if (std::memcmp(got_buf.data(), ref_buf.data(), got_buf.size() * 2) != 0) {
            for (size_t i = 0; i < got_buf.size(); ++i) {
                if (got_buf[i] != ref_buf[i]) {
                    std::fprintf(stderr, "[FAIL] bf16->f16 mismatch (%s in_off=%d out_off=%d len=%d) at idx=%zu: got=0x%04x ref=0x%04x\n",
                                 tag, in_off, out_off, len, i, got_buf[i], ref_buf[i]);
                    break;
                }
            }
            ok = false;
            return;
        }

        // F16 -> BF16
        if (!ck(cudaMemcpy(d_got, pad_init.data(), pad_init.size() * 2, cudaMemcpyHostToDevice), "H2D got h2b")) return;
        if (!ck(cudaMemcpy(d_ref, pad_init.data(), pad_init.size() * 2, cudaMemcpyHostToDevice), "H2D ref h2b")) return;
        nc_kq_f16_to_bf16(reinterpret_cast<const __half*>(d_in + in_off),
                          reinterpret_cast<__nv_bfloat16*>(d_got + out_off), len, nullptr);
        nc_kq_f16_to_bf16_ref(reinterpret_cast<const __half*>(d_in + in_off),
                              reinterpret_cast<__nv_bfloat16*>(d_ref + out_off), len, nullptr);
        if (!ck(cudaDeviceSynchronize(), "sync h2b") ||
            !ck(cudaMemcpy(got_buf.data(), d_got, got_buf.size() * 2, cudaMemcpyDeviceToHost), "D2H got h2b") ||
            !ck(cudaMemcpy(ref_buf.data(), d_ref, ref_buf.size() * 2, cudaMemcpyDeviceToHost), "D2H ref h2b")) return;
        if (std::memcmp(got_buf.data(), ref_buf.data(), got_buf.size() * 2) != 0) {
            for (size_t i = 0; i < got_buf.size(); ++i) {
                if (got_buf[i] != ref_buf[i]) {
                    std::fprintf(stderr, "[FAIL] f16->bf16 mismatch (%s in_off=%d out_off=%d len=%d) at idx=%zu: got=0x%04x ref=0x%04x\n",
                                 tag, in_off, out_off, len, i, got_buf[i], ref_buf[i]);
                    break;
                }
            }
            ok = false;
        }
    };

    check_pair(0, 0, N_ALL, "all65536");
    // Unaligned pointers (both matching and mismatched mod-16 alignment) and odd lengths
    const int offs[] = {0, 1, 2, 3, 5, 7};
    const int lens[] = {1, 3, 7, 9, 15, 17, 31, 33, 127, 1023, 65535};
    for (int len : lens) {
        check_pair(0, 0, len, "aligned_odd");
        check_pair(1, 1, len, "same_off1");
        check_pair(3, 3, len, "same_off3");
        check_pair(1, 2, len, "mismatch_1_2");
        check_pair(0, 3, len, "mismatch_0_3");
    }
    for (int io : offs) {
        for (int oo : offs) {
            check_pair(io, oo, 521, "offset_grid");
        }
    }

    cudaFree(d_in);
    cudaFree(d_got);
    cudaFree(d_ref);
    std::printf("[%s] test_kq_bf16_f16_cast_bitexact (all 65536 values, unaligned ptrs, odd lengths)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// Groups of up to 128 tokens (one weight decoding) against the same tokens in groups of at most 32: the
// intermediate images and the sums must be bit-identical. All group sizes run in one launch. 33, 65 and 97 end
// with 31 + 2 so that no single token is left in only one of the two splits: single tokens use warp_dot_tq, which adds in another order.
static bool test_tq_grouped_wide_bitexact() {
#if defined(STRATA_USE_HIP)
    std::printf("[SKIP] test_tq_grouped_wide_bitexact (HIP uses the DP4A kernels)\n");
    return true;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || nc_device_sm_version(dev) < 75) {
        std::printf("[SKIP] test_tq_grouped_wide_bitexact (needs sm_75)\n");
        return true;
    }
    const std::vector<int> counts = {1, 2, 7, 8, 9, 31, 32, 33, 34, 47, 48, 49, 63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 160, 162, 300};
    int T = 0;
    for (int c : counts) T += c;
    const std::pair<NcQuantType, NcQuantType> pairs[] = {
        {NcQuantType::TQK6, NcQuantType::TQK7}, {NcQuantType::TQK7, NcQuantType::TQK6}, {NcQuantType::TQ2_T, NcQuantType::TQ2_T}};
    const std::pair<int, int> dims[] = {{384, 640}, {768, 4096}};
    std::mt19937 rng(1224);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    bool ok = true;
    for (const auto& [L, I] : dims) {
        for (const auto& [q1, q2] : pairs) {
            const NcTqDispatch disp = nc_tq_resolve_dispatch(q1, q2);
            const size_t rb1 = nc_qtype_row_bytes(q1, L), rb2 = nc_qtype_row_bytes(q2, I);
            const size_t w1b = (size_t)I * rb1, eb = w1b + (size_t)L * rb2;
            const int G = (int)counts.size();
            std::vector<uint8_t> hw(eb * (size_t)G);
            for (auto& x : hw) x = (uint8_t)rng();
            auto scales = [&](uint8_t* w, int rows, size_t rb, int cols) {  // finite, different in each row and block
                for (int r = 0; r < rows; ++r)
                    for (int k = 0; k < cols / 128; ++k) {
                        const uint16_t h = (uint16_t)(0x2C00u + ((unsigned)(r * 37 + k * 11) & 0x7FFu));
                        std::memcpy(w + (size_t)r * rb + (size_t)k * (rb / (size_t)(cols / 128)), &h, 2);
                    }
            };
            for (int g = 0; g < G; ++g) {
                scales(hw.data() + eb * (size_t)g, I, rb1, L);
                scales(hw.data() + eb * (size_t)g + w1b, L, rb2, I);
            }
            std::vector<uint16_t> hl((size_t)T * (size_t)L);
            for (auto& x : hl) x = f32_to_bf16(nd(rng));
            hl[(size_t)(T - 150) * (size_t)L + 5] = 0x7FC0;  // one NaN inside the group of 300
            std::vector<int32_t> tok((size_t)T);
            std::iota(tok.begin(), tok.end(), 0);
            std::shuffle(tok.begin(), tok.end(), rng);
            std::vector<float> wt((size_t)T), s1((size_t)L), s2((size_t)I);
            for (auto& x : wt) x = 0.5f + nd(rng) * 0.1f;
            for (auto& x : s1) x = (rng() & 1u) ? 1.0f : -1.0f;
            for (auto& x : s2) x = (rng() & 1u) ? 1.0f : -1.0f;
            const size_t ics = nc_act_img_col_bytes(I), lcs = nc_act_img_col_bytes(L);
            std::vector<void*> mem;
            auto dev_buf = [&](size_t bytes, const void* src) -> void* {
                void* d = nullptr;
                if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
                mem.push_back(d);
                if (src) cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice);
                return d;
            };
            uint8_t* dw = (uint8_t*)dev_buf(hw.size(), hw.data());
            auto* dl = (__nv_bfloat16*)dev_buf(hl.size() * 2, hl.data());
            auto* dt = (int32_t*)dev_buf(tok.size() * 4, tok.data());
            auto* dwt = (float*)dev_buf(wt.size() * 4, wt.data());
            auto* d1 = (float*)dev_buf(s1.size() * 4, s1.data());
            auto* d2 = (float*)dev_buf(s2.size() * 4, s2.data());
            uint8_t* lq = (uint8_t*)dev_buf((size_t)T * lcs, nullptr);
            uint8_t* gq = (uint8_t*)dev_buf((size_t)T * lcs, nullptr);
            uint8_t* iq = (uint8_t*)dev_buf((size_t)T * ics, nullptr);
            float* acc = (float*)dev_buf((size_t)T * (size_t)L * 4, nullptr);
            auto* dg = (GpuExpertGroup*)dev_buf((size_t)T * sizeof(GpuExpertGroup), nullptr);
            if (mem.size() != 11u) { ok = false; std::printf("[FAIL] wide groups: no card memory\n"); }
            for (int rot = 0; rot < 2 && mem.size() == 11u; ++rot) {
                std::vector<uint8_t> img[2];
                std::vector<float> sum[2];
                for (int pass = 0; pass < 2; ++pass) {
                    const int lim = pass ? 32 : 300;
                    std::vector<GpuExpertGroup> hg;
                    int off = 0;
                    for (int g = 0; g < G; ++g) {
                        const uint8_t* w = dw + eb * (size_t)g;
                        for (int c = 0, n = 0; c < counts[(size_t)g]; c += n) {
                            const int rem = counts[(size_t)g] - c;
                            n = (pass && rem == 33 && counts[(size_t)g] < 128) ? 31 : std::min(lim, rem);
                            hg.push_back({w, nullptr, w + w1b, nullptr, off + c, n});
                        }
                        off += counts[(size_t)g];
                    }
                    cudaMemcpy(dg, hg.data(), hg.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
                    cudaMemset(iq, 0x5A, (size_t)T * ics);
                    cudaMemset(acc, 0, (size_t)T * (size_t)L * 4);
                    const uint64_t n0 = nc_tq_imma_launches();
                    disp.grouped(dl, T, dg, (int)hg.size(), T, dt, dwt, lq, gq, iq, acc, L, I, 16.0f,
                                 rot != 0, d1, rot != 0, d2, nullptr);
                    img[pass].resize((size_t)T * ics);
                    sum[pass].resize((size_t)T * (size_t)L);
                    ok &= (cudaMemcpy(img[pass].data(), iq, img[pass].size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                    ok &= (cudaMemcpy(sum[pass].data(), acc, sum[pass].size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                    ok &= (nc_tq_imma_launches() == n0 + 1);
                }
                size_t zero_rows = 0;
                for (int r = 0; r < T; ++r) {
                    const float* x = sum[0].data() + (size_t)r * (size_t)L;
                    zero_rows += std::all_of(x, x + L, [](float v) { return v == 0.0f; }) ? 1 : 0;
                }
                const bool same = img[0] == img[1] && std::memcmp(sum[0].data(), sum[1].data(), sum[0].size() * 4) == 0;
                if (!same || zero_rows != 0) {
                    ok = false;
                    std::printf("[FAIL] wide groups L=%d I=%d %d/%d rot=%d: images %s, sums %s, zero rows %zu\n", L, I,
                                (int)q1, (int)q2, rot, img[0] == img[1] ? "same" : "differ",
                                std::memcmp(sum[0].data(), sum[1].data(), sum[0].size() * 4) == 0 ? "same" : "differ", zero_rows);
                }
            }
            for (void* m : mem) cudaFree(m);
        }
    }
    std::printf("[%s] groups of up to 128 tokens bit-identical to groups of 32 (26 sizes, 3 formats, with and without rotation, one NaN input)\n",
                ok ? "PASS" : "FAIL");
    return ok;
#endif
}

static bool test_tq_scale128_invariant_and_imma() {
    bool ok = true;
    struct TexReset { ~TexReset() { nc_tq_set_tex_override(-1); } } tex_reset;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    auto quant32_cpu = [](const float* x, uint8_t* dst, int K, size_t dsz) {
        int8_t* q = reinterpret_cast<int8_t*>(dst);
        float* d  = reinterpret_cast<float*>(dst + K);
        float* s  = reinterpret_cast<float*>(dst + K + dsz);
        for (int b = 0; b < K / 32; ++b) {
            bool any_bad = false;
            float amax = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float v = x[b * 32 + l];
                if (!std::isfinite(v)) any_bad = true;
                else amax = std::fmax(amax, std::fabs(v));
            }
            const bool live = !any_bad && amax >= 1e-30f;
            const float id = live ? (127.0f / amax) : 0.0f;
            int sq = 0;
            for (int l = 0; l < 32; ++l) {
                const float r = live ? std::fmin(127.0f, std::fmax(-127.0f, x[b * 32 + l] * id)) : 0.0f;
                const int qi = live ? (int)std::nearbyintf(r) : 0;
                q[b * 32 + l] = (int8_t)qi;
                sq += qi;
            }
            const float dv = live ? (amax / 127.0f) : 0.0f;
            d[b] = dv;
            s[b] = dv * (float)sq;
        }
    };

    auto check_rot_invariant = [&](const std::vector<uint8_t>& img, int M, int K, const char* tag, bool need_nz) -> bool {
        const size_t cb = nc_act_img_col_bytes(K), dsz = nc_act_img_dsz(K);
        int bad = 0;
        bool any_nz = false;
        for (int r = 0; r < M; ++r) {
            const uint8_t* row = img.data() + (size_t)r * cb;
            const int8_t* q = reinterpret_cast<const int8_t*>(row);
            const float* d  = reinterpret_cast<const float*>(row + K);
            const float* s  = reinterpret_cast<const float*>(row + K + dsz);
            for (int b128 = 0; b128 < K / 128; ++b128) {
                const int b0 = b128 * 4;
                if (!std::isfinite(d[b0])) bad++;
                if (d[b0] > 0.0f) any_nz = true;
                for (int k = 1; k < 4; ++k) {
                    if (std::memcmp(&d[b0 + k], &d[b0], 4) != 0) bad++;
                }
                for (int k = 0; k < 4; ++k) {
                    int sq = 0;
                    for (int l = 0; l < 32; ++l) sq += (int)q[(b0 + k) * 32 + l];
                    const float want_s = d[b0 + k] * (float)sq;
                    if (std::memcmp(&s[b0 + k], &want_s, 4) != 0) bad++;
                }
            }
        }
        if (bad != 0 || (need_nz && !any_nz)) {
            std::printf("[FAIL] scale128 invariant (%s): bad=%d any_nz=%d\n", tag, bad, (int)any_nz);
            return false;
        }
        return true;
    };

    // (a.1) k_tq_quant_bf16_to_act_img: rotated invariant + FP64 half-step, unrotated per-32 rule, NaN/Inf/zero/subnormal
    {
        const int M = 8, K = 256;
        const size_t cb = nc_act_img_col_bytes(K), dsz = nc_act_img_dsz(K);
        std::vector<uint16_t> hx((size_t)M * K, 0);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < K; ++c) {
                const float scale = (float)(1 + ((c >> 5) & 3) * 2);
                hx[(size_t)r * K + c] = f32_to_bf16(nd(rng) * scale);
            }
        }
        for (int c = 0; c < K; ++c) hx[5 * K + c] = f32_to_bf16(1e-38f);   // row 5: subnormal
        for (int c = 0; c < K; ++c) hx[6 * K + c] = f32_to_bf16(0.5f);
        hx[6 * K + 7] = 0x7FC0u;                                           // row 6: NaN in blk 0, finite blk 1
        for (int c = 0; c < K; ++c) hx[7 * K + c] = f32_to_bf16(0.5f);
        hx[7 * K + 3] = 0x7F80u;                                           // row 7: +Inf in blk 0
        hx[7 * K + 128 + 19] = 0xFF80u;                                    // row 7: -Inf in blk 1
        std::vector<float> hs(K);
        for (auto& v : hs) v = (rng() & 1u) ? 1.0f : -1.0f;

        __nv_bfloat16* dx = nullptr;
        uint8_t* dimg = nullptr;
        float* ds = nullptr;
        bool mem_ok = (cudaMalloc(&dx, hx.size() * 2) == cudaSuccess)
                   && (cudaMalloc(&dimg, (size_t)M * cb) == cudaSuccess)
                   && (cudaMalloc(&ds, hs.size() * 4) == cudaSuccess)
                   && (cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess)
                   && (cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        ok &= mem_ok;
        if (mem_ok) {
            // Unrotated: matches the CPU per-32 reference, and scales differ across 32-blocks on row 0
            nc_tq_quant_bf16_to_act_img(dx, dimg, M, K, false, nullptr, nullptr);
            std::vector<uint8_t> h_unrot((size_t)M * cb), h_ref((size_t)M * cb, 0);
            ok &= (cudaDeviceSynchronize() == cudaSuccess)
               && (cudaMemcpy(h_unrot.data(), dimg, h_unrot.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (int r = 0; r < M; ++r) {
                std::vector<float> xf(K);
                for (int c = 0; c < K; ++c) xf[c] = bf16_to_f32(hx[(size_t)r * K + c]);
                quant32_cpu(xf.data(), h_ref.data() + (size_t)r * cb, K, dsz);
            }
            // the GPU division may differ from the CPU one in the last bit, which can move a value on a .5 boundary by one step
            int bad_unrot = 0;
            for (int r = 0; r < M; ++r) {
                const uint8_t* a = h_unrot.data() + (size_t)r * cb;
                const uint8_t* b = h_ref.data() + (size_t)r * cb;
                const float* da = reinterpret_cast<const float*>(a + K);
                const float* db = reinterpret_cast<const float*>(b + K);
                const float* sa = reinterpret_cast<const float*>(a + K + dsz);
                for (int c = 0; c < K; ++c) bad_unrot += std::abs((int)(int8_t)a[c] - (int)(int8_t)b[c]) > 1;
                for (int k = 0; k < K / 32; ++k) {
                    int sq = 0;
                    for (int l = 0; l < 32; ++l) sq += (int)(int8_t)a[k * 32 + l];
                    bad_unrot += !(std::fabs(da[k] - db[k]) <= 2e-7f * db[k]);
                    bad_unrot += sa[k] != da[k] * (float)sq;
                }
            }
            if (bad_unrot != 0) {
                ok = false;
                std::printf("[FAIL] scale128 unrotated quant_bf16_to_act_img differs from per-32 reference\n");
            }
            const float* d0 = reinterpret_cast<const float*>(h_unrot.data() + K);
            bool any_diff_scale = false;
            for (int k = 1; k < 4; ++k) if (d0[k] != d0[0]) any_diff_scale = true;
            if (!any_diff_scale) {
                ok = false;
                std::printf("[FAIL] scale128 unrotated row 0 unexpectedly had identical scales\n");
            }

            // Rotated (both with and without signs): 4 bit-equal scales, half-step vs FP64, NaN/Inf/zero/subnormal
            for (int use_s = 0; use_s < 2; ++use_s) {
                nc_tq_quant_bf16_to_act_img(dx, dimg, M, K, true, use_s ? ds : nullptr, nullptr);
                std::vector<uint8_t> h_rot((size_t)M * cb);
                ok &= (cudaDeviceSynchronize() == cudaSuccess)
                   && (cudaMemcpy(h_rot.data(), dimg, h_rot.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                ok &= check_rot_invariant(h_rot, M, K, use_s ? "quant_bf16_signs" : "quant_bf16_nosigns", true);
                int bad_val = 0;
                for (int r = 0; r < 4; ++r) {
                    std::vector<float> xf(K), rf(K);
                    for (int c = 0; c < K; ++c) xf[c] = bf16_to_f32(hx[(size_t)r * K + c]);
                    dense_hadamard_128_ref(xf.data(), rf.data(), K, use_s ? hs.data() : nullptr);
                    const uint8_t* row = h_rot.data() + (size_t)r * cb;
                    const int8_t* q = reinterpret_cast<const int8_t*>(row);
                    const float* d  = reinterpret_cast<const float*>(row + K);
                    for (int c = 0; c < K; ++c) {
                        const double dv = (double)d[c / 32];
                        const double deq = (double)q[c] * dv;
                        const double tol = 0.5 * dv + 1e-4 * (dv * 127.0) + 1e-6;
                        if (std::fabs(deq - (double)rf[c]) > tol) bad_val++;
                    }
                }
                auto chk_zero_blk = [&](int r, int b128) {
                    const uint8_t* row = h_rot.data() + (size_t)r * cb;
                    const int8_t* q = reinterpret_cast<const int8_t*>(row);
                    const float* d  = reinterpret_cast<const float*>(row + K);
                    const float* s  = reinterpret_cast<const float*>(row + K + dsz);
                    for (int k = 0; k < 4; ++k) {
                        if (d[b128 * 4 + k] != 0.0f || s[b128 * 4 + k] != 0.0f) bad_val++;
                        for (int l = 0; l < 32; ++l) if (q[(b128 * 4 + k) * 32 + l] != 0) bad_val++;
                    }
                };
                chk_zero_blk(4, 0); chk_zero_blk(4, 1);  // all-zero
                chk_zero_blk(5, 0); chk_zero_blk(5, 1);  // subnormal
                chk_zero_blk(6, 0);                      // NaN in blk 0
                const float* d6 = reinterpret_cast<const float*>(h_rot.data() + 6 * cb + K);
                if (!(d6[4] > 0.0f)) bad_val++;          // finite blk 1 stays live
                chk_zero_blk(7, 0); chk_zero_blk(7, 1);  // +Inf / -Inf
                if (bad_val != 0) {
                    ok = false;
                    std::printf("[FAIL] scale128 quant_bf16 rotated values/specials (signs=%d): bad=%d\n", use_s, bad_val);
                }
            }
        }
        if (dx) cudaFree(dx);
        if (dimg) cudaFree(dimg);
        if (ds) cudaFree(ds);
    }

    // (a.2) Every W1 epilogue writer satisfies the rotated invariant
    {
        const int L = 256, I = 256, Tmax = 42;
        const size_t rb1 = nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
        const size_t rb2 = nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
        const size_t w1b = (size_t)I * rb1, w2b = (size_t)L * rb2;
        const size_t lcs = nc_act_img_col_bytes(L), ics = nc_act_img_col_bytes(I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        for (auto& b : hw1) b = (uint8_t)rng();
        for (auto& b : hw2) b = (uint8_t)rng();
        auto set_scales = [](uint8_t* w, int rows, size_t rb, int cols) {
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < cols / 128; ++k) {
                    const uint16_t h = (uint16_t)(0x3000u + ((unsigned)(r * 29 + k * 7) & 0x3FFu));
                    std::memcpy(w + (size_t)r * rb + (size_t)k * (rb / (size_t)(cols / 128)), &h, 2);
                }
        };
        set_scales(hw1.data(), I, rb1, L);
        set_scales(hw2.data(), L, rb2, I);
        std::vector<uint16_t> hl((size_t)Tmax * L);
        for (auto& v : hl) v = f32_to_bf16(nd(rng));
        std::vector<int32_t> htok(Tmax);
        std::iota(htok.begin(), htok.end(), 0);
        std::vector<float> hwt(Tmax, 0.5f), hs1(L), hs2(I);
        for (auto& v : hs1) v = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& v : hs2) v = (rng() & 1u) ? 1.0f : -1.0f;

        std::vector<void*> mem;
        auto alloc = [&](size_t bytes, const void* src) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            mem.push_back(p);
            if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
            return p;
        };
        auto* dw1  = (uint8_t*)alloc(w1b, hw1.data());
        auto* dw2  = (uint8_t*)alloc(w2b, hw2.data());
        auto* dlat = (__nv_bfloat16*)alloc(hl.size() * 2, hl.data());
        auto* dtok = (int32_t*)alloc(htok.size() * 4, htok.data());
        auto* dwt  = (float*)alloc(hwt.size() * 4, hwt.data());
        auto* ds1  = (float*)alloc(hs1.size() * 4, hs1.data());
        auto* ds2  = (float*)alloc(hs2.size() * 4, hs2.data());
        auto* dlq  = (uint8_t*)alloc((size_t)Tmax * lcs, nullptr);
        auto* dgq  = (uint8_t*)alloc((size_t)Tmax * lcs, nullptr);
        auto* diq  = (uint8_t*)alloc((size_t)Tmax * ics, nullptr);
        auto* dacc = (float*)alloc((size_t)Tmax * L * 4, nullptr);
        std::vector<const uint8_t*> hp1(Tmax, dw1), hp2(Tmax, dw2);
        auto* dp1  = (const uint8_t**)alloc(hp1.size() * sizeof(void*), hp1.data());
        auto* dp2  = (const uint8_t**)alloc(hp2.size() * sizeof(void*), hp2.data());
        auto* dgrp = (GpuExpertGroup*)alloc(4 * sizeof(GpuExpertGroup), nullptr);

        if (mem.size() == 14u) {
            auto verify_inter = [&](int n_rows, const char* tag) {
                std::vector<uint8_t> hi((size_t)n_rows * ics);
                ok &= (cudaDeviceSynchronize() == cudaSuccess)
                   && (cudaMemcpy(hi.data(), diq, hi.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                ok &= check_rot_invariant(hi, n_rows, I, tag, true);
            };
            // 1. batched_t1 (tex off & on)
            for (int tex = 0; tex < 2; ++tex) {
                nc_tq_set_tex_override(tex);
                cudaMemset(diq, 0x5A, ics); cudaMemset(dacc, 0, (size_t)L * 4);
                nc_tq_experts_gpu_batched(dlat, 1, dp1, dp2, dtok, dwt, dlq, diq, dacc, 1, L, I, 16.0f, true, ds1, true, ds2, nullptr);
                verify_inter(1, tex ? "w1_batched_t1_tex" : "w1_batched_t1");
            }
            // 2. batched (general + ref)
            nc_tq_set_tex_override(0);
            cudaMemset(diq, 0x5A, 4 * ics); cudaMemset(dacc, 0, (size_t)4 * L * 4);
            nc_tq_experts_gpu_batched(dlat, 4, dp1, dp2, dtok, dwt, dlq, diq, dacc, 4, L, I, 16.0f, true, ds1, true, ds2, nullptr);
            verify_inter(4, "w1_batched");
            cudaMemset(diq, 0x5A, 4 * ics); cudaMemset(dacc, 0, (size_t)4 * L * 4);
            nc_tq_experts_gpu_batched_ref(dlat, 4, dp1, dp2, dtok, dwt, dlq, diq, dacc, 4, L, I, 16.0f, true, ds1, true, ds2, nullptr);
            verify_inter(4, "w1_batched_ref");
            // 3. grouped_ref (k_tq_moe_w1_grouped)
            GpuExpertGroup g4{dw1, nullptr, dw2, nullptr, 0, 4};
            cudaMemcpy(dgrp, &g4, sizeof(g4), cudaMemcpyHostToDevice);
            cudaMemset(diq, 0x5A, 4 * ics); cudaMemset(dacc, 0, (size_t)4 * L * 4);
            nc_tq_experts_gpu_grouped_ref(dlat, 4, dgrp, 1, 4, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f, true, ds1, true, ds2, nullptr);
            verify_inter(4, "w1_grouped");
            // 4. grouped_1tok / grouped_fast / grouped_tex (SingleTok & multi-tok)
            GpuExpertGroup g11[2] = {{dw1, nullptr, dw2, nullptr, 0, 1}, {dw1, nullptr, dw2, nullptr, 1, 1}};
            for (int tex = 0; tex < 2; ++tex) {
                nc_tq_set_tex_override(tex);
                cudaMemcpy(dgrp, g11, sizeof(g11), cudaMemcpyHostToDevice);
                cudaMemset(diq, 0x5A, 2 * ics); cudaMemset(dacc, 0, (size_t)2 * L * 4);
                nc_tq_experts_gpu_grouped(dlat, 2, dgrp, 2, 2, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f, true, ds1, true, ds2, nullptr);
                verify_inter(2, tex ? "w1_grouped_tex_1tok" : "w1_grouped_1tok");
                cudaMemcpy(dgrp, &g4, sizeof(g4), cudaMemcpyHostToDevice);
                cudaMemset(diq, 0x5A, 4 * ics); cudaMemset(dacc, 0, (size_t)4 * L * 4);
                nc_tq_experts_gpu_grouped(dlat, 4, dgrp, 1, 4, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f, true, ds1, true, ds2, nullptr);
                verify_inter(4, tex ? "w1_grouped_tex_mt" : "w1_grouped_fast");
            }
            // 5. grouped_imma (narrow + wide)
            nc_tq_set_tex_override(-1);
            GpuExpertGroup gimma[3] = {
                {dw1, nullptr, dw2, nullptr, 0, 1},
                {dw1, nullptr, dw2, nullptr, 1, 8},
                {dw1, nullptr, dw2, nullptr, 9, 33}
            };
            cudaMemcpy(dgrp, gimma, sizeof(gimma), cudaMemcpyHostToDevice);
            cudaMemset(diq, 0x5A, (size_t)Tmax * ics); cudaMemset(dacc, 0, (size_t)Tmax * L * 4);
            nc_tq_experts_gpu_grouped(dlat, Tmax, dgrp, 3, Tmax, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f, true, ds1, true, ds2, nullptr);
            verify_inter(Tmax, "w1_grouped_imma");
        } else {
            ok = false;
        }
        for (void* p : mem) cudaFree(p);
    }

#if !defined(STRATA_USE_HIP)
    int dev = 0;
    const bool has_sm75 = (cudaGetDevice(&dev) == cudaSuccess && nc_device_sm_version(dev) >= 75);
    if (has_sm75) {
        // (b) Grouped IMMA vs DP4A on the same images: all 3 formats, rotated & unrotated, 10 group sizes + empty group
        const std::vector<int> counts = {1, 8, 9, 31, 33, 80, 127, 128, 129, 200, 0};
        int T = 0;
        for (int c : counts) T += c;
        const int L = 384, I = 640;
        const std::pair<NcQuantType, NcQuantType> pairs[] = {
            {NcQuantType::TQ2_T, NcQuantType::TQ2_T},
            {NcQuantType::TQK6,  NcQuantType::TQK7},
            {NcQuantType::TQK7,  NcQuantType::TQK6}
        };
        const size_t lcs = nc_act_img_col_bytes(L), ics = nc_act_img_col_bytes(I);
        for (const auto& [q1, q2] : pairs) {
            const NcTqDispatch disp = nc_tq_resolve_dispatch(q1, q2);
            const size_t rb1 = nc_qtype_row_bytes(q1, L), rb2 = nc_qtype_row_bytes(q2, I);
            const size_t w1b = (size_t)I * rb1, eb = w1b + (size_t)L * rb2;
            const int G = (int)counts.size();
            std::vector<uint8_t> hw(eb * (size_t)G);
            for (auto& b : hw) b = (uint8_t)rng();
            auto set_sc = [](uint8_t* w, int rows, size_t rb, int cols) {
                for (int r = 0; r < rows; ++r)
                    for (int k = 0; k < cols / 128; ++k) {
                        const uint16_t h = (uint16_t)(0x2E00u + ((unsigned)(r * 31 + k * 13) & 0x7FFu));
                        std::memcpy(w + (size_t)r * rb + (size_t)k * (rb / (size_t)(cols / 128)), &h, 2);
                    }
            };
            for (int g = 0; g < G; ++g) {
                set_sc(hw.data() + eb * (size_t)g, I, rb1, L);
                set_sc(hw.data() + eb * (size_t)g + w1b, L, rb2, I);
            }
            std::vector<uint16_t> hl((size_t)T * L);
            for (auto& v : hl) v = f32_to_bf16(nd(rng));
            std::vector<int32_t> htok(T);
            std::iota(htok.begin(), htok.end(), 0);
            std::vector<float> hwt(T), hs1(L), hs2(I);
            for (auto& v : hwt) v = 0.5f + nd(rng) * 0.1f;
            for (auto& v : hs1) v = (rng() & 1u) ? 1.0f : -1.0f;
            for (auto& v : hs2) v = (rng() & 1u) ? 1.0f : -1.0f;

            std::vector<void*> mem;
            auto alloc = [&](size_t bytes, const void* src) -> void* {
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
                mem.push_back(p);
                if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
                return p;
            };
            auto* dw   = (uint8_t*)alloc(hw.size(), hw.data());
            auto* dlat = (__nv_bfloat16*)alloc(hl.size() * 2, hl.data());
            auto* dtok = (int32_t*)alloc(htok.size() * 4, htok.data());
            auto* dwt  = (float*)alloc(hwt.size() * 4, hwt.data());
            auto* ds1  = (float*)alloc(hs1.size() * 4, hs1.data());
            auto* ds2  = (float*)alloc(hs2.size() * 4, hs2.data());
            auto* dlq  = (uint8_t*)alloc((size_t)T * lcs, nullptr);
            auto* dgq  = (uint8_t*)alloc((size_t)T * lcs, nullptr);
            auto* diq  = (uint8_t*)alloc((size_t)T * ics, nullptr);
            auto* dacc = (float*)alloc((size_t)T * L * 4, nullptr);
            std::vector<GpuExpertGroup> hg(G);
            std::vector<int> row_grp_cnt(T, 0);
            int off = 0;
            for (int g = 0; g < G; ++g) {
                hg[g] = {dw + eb * (size_t)g, nullptr, dw + eb * (size_t)g + w1b, nullptr, off, counts[g]};
                for (int j = 0; j < counts[g]; ++j) row_grp_cnt[off + j] = counts[g];
                off += counts[g];
            }
            auto* dgrp = (GpuExpertGroup*)alloc(hg.size() * sizeof(GpuExpertGroup), hg.data());
            if (mem.size() != 11u) {
                ok = false;
            } else {
                for (int rot = 0; rot < 4; ++rot) {
                    const bool hw1 = (rot & 1) != 0, hw2 = (rot & 2) != 0;
                    nc_tq_quant_bf16_to_act_img(dlat, dlq, T, L, hw1, hw1 ? ds1 : nullptr, nullptr);
                    std::vector<float> out_dp4a((size_t)T * L), out_imma((size_t)T * L);
                    cudaMemset(dacc, 0, (size_t)T * L * 4);
                    nc_tq_experts_gpu_grouped_ref(nullptr, T, dgrp, G, T, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f,
                                                  hw1, hw1 ? ds1 : nullptr, hw2, hw2 ? ds2 : nullptr, nullptr, q1, q2);
                    ok &= (cudaDeviceSynchronize() == cudaSuccess)
                       && (cudaMemcpy(out_dp4a.data(), dacc, out_dp4a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);

                    cudaMemset(dacc, 0, (size_t)T * L * 4);
                    const uint64_t tc0 = nc_tq_imma_launches();
                    disp.grouped(nullptr, T, dgrp, G, T, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f,
                                 hw1, hw1 ? ds1 : nullptr, hw2, hw2 ? ds2 : nullptr, nullptr);
                    ok &= (nc_tq_imma_launches() == tc0 + 1)
                       && (cudaDeviceSynchronize() == cudaSuccess)
                       && (cudaMemcpy(out_imma.data(), dacc, out_imma.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);

                    double max_rel = 0.0, max_rel_1 = 0.0;
                    int zero_rows = 0;
                    for (int r = 0; r < T; ++r) {
                        const float* a = out_imma.data() + (size_t)r * L;
                        const float* b = out_dp4a.data() + (size_t)r * L;
                        double d2 = 0.0, n2 = 0.0;
                        bool all_z = true;
                        for (int c = 0; c < L; ++c) {
                            if (a[c] != 0.0f) all_z = false;
                            const double df = (double)a[c] - (double)b[c];
                            d2 += df * df;
                            n2 += (double)b[c] * (double)b[c];
                        }
                        if (all_z) zero_rows++;
                        const double rel = std::sqrt(d2) / (std::sqrt(n2) + 1e-12);
                        if (row_grp_cnt[r] == 1) max_rel_1 = std::max(max_rel_1, rel);
                        else                     max_rel   = std::max(max_rel, rel);
                    }
                    // the two kernels add in a different order, so W1 values on a .5 boundary may land one int8 step apart
                    if (zero_rows != 0 || max_rel > 5e-3 || max_rel_1 > 5e-3) {
                        ok = false;
                        std::printf("[FAIL] scale128 IMMA vs DP4A %d/%d rot=%d: max_rel=%.3e max_rel_1tok=%.3e zero=%d\n",
                                    (int)q1, (int)q2, rot, max_rel, max_rel_1, zero_rows);
                    }
                }
            }
            for (void* p : mem) cudaFree(p);
        }

        // Negative reader test: distinct scales {1, 4, 0.25, 2} in each 128-block must be honored when had_w1=false
        // and ignored (only scale 0 = 1.0 used) when had_w1=true, on both narrow (8) and wide (40) groups.
        {
            const int L = 256, I = 256, T = 48;
            const size_t rb1 = nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
            const size_t rb2 = nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
            const size_t lcs = nc_act_img_col_bytes(L), dsz = nc_act_img_dsz(L), ics = nc_act_img_col_bytes(I);
            std::vector<uint8_t> hw1((size_t)I * rb1), hw2((size_t)L * rb2);
            for (auto& b : hw1) b = (uint8_t)rng();
            for (auto& b : hw2) b = (uint8_t)rng();
            for (int r = 0; r < I; ++r)
                for (int k = 0; k < L / 128; ++k) {
                    uint16_t h = 0x3400u;
                    std::memcpy(hw1.data() + (size_t)r * rb1 + (size_t)k * (rb1 / (size_t)(L / 128)), &h, 2);
                }
            for (int r = 0; r < L; ++r)
                for (int k = 0; k < I / 128; ++k) {
                    uint16_t h = 0x3400u;
                    std::memcpy(hw2.data() + (size_t)r * rb2 + (size_t)k * (rb2 / (size_t)(I / 128)), &h, 2);
                }
            std::vector<uint8_t> img_mix((size_t)T * lcs, 0), img_s0((size_t)T * lcs, 0);
            const float sc4[4] = {1.0f, 4.0f, 0.25f, 2.0f};
            for (int t = 0; t < T; ++t) {
                int8_t* qm = reinterpret_cast<int8_t*>(img_mix.data() + (size_t)t * lcs);
                float*  dm = reinterpret_cast<float*>(img_mix.data() + (size_t)t * lcs + L);
                float*  sm = reinterpret_cast<float*>(img_mix.data() + (size_t)t * lcs + L + dsz);
                int8_t* q0 = reinterpret_cast<int8_t*>(img_s0.data() + (size_t)t * lcs);
                float*  d0 = reinterpret_cast<float*>(img_s0.data() + (size_t)t * lcs + L);
                float*  s0 = reinterpret_cast<float*>(img_s0.data() + (size_t)t * lcs + L + dsz);
                for (int b = 0; b < L / 32; ++b) {
                    int sq = 0;
                    for (int l = 0; l < 32; ++l) {
                        int8_t v = (int8_t)(((int)(rng() % 121u)) - 60);
                        qm[b * 32 + l] = v; q0[b * 32 + l] = v; sq += v;
                    }
                    dm[b] = sc4[b & 3]; sm[b] = dm[b] * (float)sq;
                    d0[b] = sc4[0];     s0[b] = d0[b] * (float)sq;
                }
            }
            std::vector<int32_t> htok(T); std::iota(htok.begin(), htok.end(), 0);
            std::vector<float> hwt(T, 0.5f);
            std::vector<void*> mem;
            auto alloc = [&](size_t bytes, const void* src) -> void* {
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
                mem.push_back(p);
                if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
                return p;
            };
            auto* dw1   = (uint8_t*)alloc(hw1.size(), hw1.data());
            auto* dw2   = (uint8_t*)alloc(hw2.size(), hw2.data());
            auto* dmix  = (uint8_t*)alloc(img_mix.size(), img_mix.data());
            auto* ds0   = (uint8_t*)alloc(img_s0.size(), img_s0.data());
            auto* dgq   = (uint8_t*)alloc((size_t)T * lcs, nullptr);
            auto* diq   = (uint8_t*)alloc((size_t)T * ics, nullptr);
            auto* dacc  = (float*)alloc((size_t)T * L * 4, nullptr);
            auto* dtok  = (int32_t*)alloc(htok.size() * 4, htok.data());
            auto* dwt   = (float*)alloc(hwt.size() * 4, hwt.data());
            GpuExpertGroup hg[2] = {{dw1, nullptr, dw2, nullptr, 0, 8}, {dw1, nullptr, dw2, nullptr, 8, 40}};
            auto* dgrp  = (GpuExpertGroup*)alloc(sizeof(hg), hg);
            if (mem.size() == 10u) {
                const NcTqDispatch disp = nc_tq_resolve_dispatch(NcQuantType::TQ2_T, NcQuantType::TQ2_T);
                auto run_dp4a = [&](uint8_t* dlq, std::vector<float>& out) {
                    out.resize((size_t)T * L);
                    cudaMemset(dacc, 0, out.size() * 4);
                    nc_tq_experts_gpu_grouped_ref(nullptr, T, dgrp, 2, T, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f,
                                                  false, nullptr, false, nullptr, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(out.data(), dacc, out.size() * 4, cudaMemcpyDeviceToHost);
                };
                auto run_imma = [&](uint8_t* dlq, bool had_w1, std::vector<float>& out) {
                    out.resize((size_t)T * L);
                    cudaMemset(dacc, 0, out.size() * 4);
                    disp.grouped(nullptr, T, dgrp, 2, T, dtok, dwt, dlq, dgq, diq, dacc, L, I, 16.0f,
                                 had_w1, nullptr, false, nullptr, nullptr);
                    cudaDeviceSynchronize();
                    cudaMemcpy(out.data(), dacc, out.size() * 4, cudaMemcpyDeviceToHost);
                };
                std::vector<float> dp4a_mix, dp4a_s0, imma_unrot, imma_rot;
                run_dp4a(dmix, dp4a_mix);
                run_dp4a(ds0,  dp4a_s0);
                run_imma(dmix, false, imma_unrot);
                run_imma(dmix, true,  imma_rot);
                const double e_unrot_mix = compute_parity_stats(imma_unrot.data(), dp4a_mix.data(), dp4a_mix.size()).rel_l2;
                const double e_unrot_s0  = compute_parity_stats(imma_unrot.data(), dp4a_s0.data(),  dp4a_s0.size()).rel_l2;
                const double e_rot_mix   = compute_parity_stats(imma_rot.data(),   dp4a_mix.data(), dp4a_mix.size()).rel_l2;
                const double e_rot_s0    = compute_parity_stats(imma_rot.data(),   dp4a_s0.data(),  dp4a_s0.size()).rel_l2;
                if (!(e_unrot_mix <= 1e-5 && e_unrot_s0 > 0.1 && e_rot_mix > 0.1 && e_rot_s0 <= 1e-5)) {
                    ok = false;
                    std::printf("[FAIL] scale128 reader-scale check: unrot(mix=%.3e, s0=%.3e) rot(mix=%.3e, s0=%.3e)\n",
                                e_unrot_mix, e_unrot_s0, e_rot_mix, e_rot_s0);
                }
            } else {
                ok = false;
            }
            for (void* p : mem) cudaFree(p);
        }
    }
#endif

    // (c) Against FP64 unquantized reference: the kernels with one scale per 32 values measured 0.0153 here, with one per 128 0.0163
    {
        const int L = 256, I = 512, T = 16;
        const size_t rb1 = nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
        const size_t rb2 = nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
        const size_t lcs = nc_act_img_col_bytes(L), ics = nc_act_img_col_bytes(I);
        std::vector<uint8_t> hw1((size_t)I * rb1), hw2((size_t)L * rb2);
        for (auto& b : hw1) b = (uint8_t)rng();
        for (auto& b : hw2) b = (uint8_t)rng();
        for (int r = 0; r < I; ++r)
            for (int k = 0; k < L / 128; ++k) {
                uint16_t h = (uint16_t)(0x2E00u + ((unsigned)(r * 17 + k * 5) & 0x3FFu));
                std::memcpy(hw1.data() + (size_t)r * rb1 + (size_t)k * (rb1 / (size_t)(L / 128)), &h, 2);
            }
        for (int r = 0; r < L; ++r)
            for (int k = 0; k < I / 128; ++k) {
                uint16_t h = (uint16_t)(0x2E00u + ((unsigned)(r * 23 + k * 9) & 0x3FFu));
                std::memcpy(hw2.data() + (size_t)r * rb2 + (size_t)k * (rb2 / (size_t)(I / 128)), &h, 2);
            }
        std::vector<uint16_t> hbf16((size_t)T * L);
        std::vector<float> hf32((size_t)T * L), hwt(T), hs1(L), hs2(I);
        for (size_t i = 0; i < hf32.size(); ++i) {
            hbf16[i] = f32_to_bf16(nd(rng));
            hf32[i]  = bf16_to_f32(hbf16[i]);
        }
        for (auto& v : hwt) v = 0.5f + nd(rng) * 0.1f;
        for (auto& v : hs1) v = (rng() & 1u) ? 1.0f : -1.0f;
        for (auto& v : hs2) v = (rng() & 1u) ? 1.0f : -1.0f;

        std::vector<float> ref_f64;
        tq_expert_scalar_ref_qtype(NcQuantType::TQ2_T, NcQuantType::TQ2_T, hw1.data(), hw2.data(),
                                   hf32.data(), hwt.data(), T, L, I, 16.0f, true, hs1.data(), true, hs2.data(), ref_f64);

        // Old per-32 scale rule reference on CPU
        std::vector<float> w1_f32((size_t)I * L), w2_f32((size_t)L * I);
        for (int r = 0; r < I; ++r) nc_dq::dequant_row_f32(NcQuantType::TQ2_T, hw1.data() + (size_t)r * rb1, w1_f32.data() + (size_t)r * L, L);
        for (int r = 0; r < L; ++r) nc_dq::dequant_row_f32(NcQuantType::TQ2_T, hw2.data() + (size_t)r * rb2, w2_f32.data() + (size_t)r * I, I);
        auto deq32 = [&](const std::vector<float>& in, std::vector<float>& out, int K) {
            out.resize(K);
            for (int b = 0; b < K / 32; ++b) {
                float amax = 0.0f;
                for (int l = 0; l < 32; ++l) amax = std::fmax(amax, std::fabs(in[b * 32 + l]));
                const float id = (amax >= 1e-30f) ? (127.0f / amax) : 0.0f;
                const float d  = (amax >= 1e-30f) ? (amax / 127.0f) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const float r = std::fmin(127.0f, std::fmax(-127.0f, in[b * 32 + l] * id));
                    out[b * 32 + l] = (float)(int)std::nearbyintf(r) * d;
                }
            }
        };
        std::vector<float> old_out((size_t)T * L, 0.0f);
        std::vector<float> xr(L), xq(L), h(I), hr(I), hq(I);
        for (int t = 0; t < T; ++t) {
            dense_hadamard_128_ref(hf32.data() + (size_t)t * L, xr.data(), L, hs1.data());
            deq32(xr, xq, L);
            for (int r = 0; r < I; ++r) {
                double a = 0.0;
                const float* wr = w1_f32.data() + (size_t)r * L;
                for (int c = 0; c < L; ++c) a += (double)wr[c] * (double)xq[c];
                h[r] = clamped_relu2_ref((float)a, 16.0f);
            }
            dense_hadamard_128_ref(h.data(), hr.data(), I, hs2.data());
            deq32(hr, hq, I);
            for (int r = 0; r < L; ++r) {
                double a = 0.0;
                const float* wr = w2_f32.data() + (size_t)r * I;
                for (int c = 0; c < I; ++c) a += (double)wr[c] * (double)hq[c];
                old_out[(size_t)t * L + r] = (float)(a * (double)hwt[t]);
            }
        }

        std::vector<int32_t> htok(T); std::iota(htok.begin(), htok.end(), 0);
        std::vector<void*> mem;
        auto alloc = [&](size_t bytes, const void* src) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            mem.push_back(p);
            if (src) cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
            return p;
        };
        auto* dw1  = (uint8_t*)alloc(hw1.size(), hw1.data());
        auto* dw2  = (uint8_t*)alloc(hw2.size(), hw2.data());
        auto* dlat = (__nv_bfloat16*)alloc(hbf16.size() * 2, hbf16.data());
        auto* dtok = (int32_t*)alloc(htok.size() * 4, htok.data());
        auto* dwt  = (float*)alloc(hwt.size() * 4, hwt.data());
        auto* ds1  = (float*)alloc(hs1.size() * 4, hs1.data());
        auto* ds2  = (float*)alloc(hs2.size() * 4, hs2.data());
        auto* dlq  = (uint8_t*)alloc((size_t)T * lcs, nullptr);
        auto* dgq  = (uint8_t*)alloc((size_t)T * lcs, nullptr);
        auto* diq  = (uint8_t*)alloc((size_t)T * ics, nullptr);
        auto* dacc = (float*)alloc((size_t)T * L * 4, nullptr);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        auto* dgrp = (GpuExpertGroup*)alloc(sizeof(hgrp), &hgrp);
        if (mem.size() == 12u) {
            cudaMemset(dacc, 0, (size_t)T * L * 4);
            nc_tq_experts_gpu_grouped(dlat, T, dgrp, 1, T, dtok, dwt, dlq, dgq, diq, dacc,
                                      L, I, 16.0f, true, ds1, true, ds2, nullptr);
            std::vector<float> new_out((size_t)T * L);
            ok &= (cudaDeviceSynchronize() == cudaSuccess)
               && (cudaMemcpy(new_out.data(), dacc, new_out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            const double err_old = compute_parity_stats(old_out.data(), ref_f64.data(), ref_f64.size()).rel_l2;
            const double err_new = compute_parity_stats(new_out.data(), ref_f64.data(), ref_f64.size()).rel_l2;
            if (!(err_old > 0.0 && err_new < 0.02)) {
                ok = false;
                std::printf("[FAIL] scale128 vs FP64: err_old=%.6f err_new=%.6f ratio=%.3f\n",
                            err_old, err_new, (err_old > 0.0) ? (err_new / err_old) : 999.0);
            } else {
                std::printf("[INFO] scale128 vs FP64: err_old=%.6f err_new=%.6f ratio=%.3fx\n",
                            err_old, err_new, err_new / err_old);
            }
        } else {
            ok = false;
        }
        for (void* p : mem) cudaFree(p);
    }

    // (d) Timing at 80 tokens per group (256 groups, L=768, I=4096, W1+W2)
#if !defined(STRATA_USE_HIP)
    if (has_sm75) {
        const int G = 256, C = 80, T_tok = 4096, total_tasks = G * C, L = 768, I = 4096;
        const size_t rb1 = nc_qtype_row_bytes(NcQuantType::TQ2_T, L);
        const size_t rb2 = nc_qtype_row_bytes(NcQuantType::TQ2_T, I);
        const size_t w1b = (size_t)I * rb1, eb = w1b + (size_t)L * rb2;
        const size_t lcs = nc_act_img_col_bytes(L), ics = nc_act_img_col_bytes(I);
        std::vector<void*> mem;
        auto alloc_z = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            mem.push_back(p);
            cudaMemset(p, 0, bytes);
            return p;
        };
        auto* dw   = (uint8_t*)alloc_z(eb * (size_t)G);
        auto* dlq  = (uint8_t*)alloc_z((size_t)T_tok * lcs);
        if (dw) cudaMemset(dw, 0x3C, eb * (size_t)G);
        if (dlq) cudaMemset(dlq, 0x3C, (size_t)T_tok * lcs);
        auto* dgq  = (uint8_t*)alloc_z(lcs);
        auto* diq  = (uint8_t*)alloc_z((size_t)total_tasks * ics);
        auto* dacc = (float*)alloc_z((size_t)T_tok * L * 4);
        auto* dtok = (int32_t*)alloc_z((size_t)total_tasks * 4);
        auto* dwt  = (float*)alloc_z((size_t)total_tasks * 4);
        auto* dgrp = (GpuExpertGroup*)alloc_z((size_t)G * sizeof(GpuExpertGroup));
        if (mem.size() == 8u) {
            std::vector<int32_t> htok((size_t)total_tasks);
            std::vector<float> hwt((size_t)total_tasks, 0.1f);
            for (int i = 0; i < total_tasks; ++i) htok[i] = (i * 17) % T_tok;
            std::vector<GpuExpertGroup> hg(G);
            for (int g = 0; g < G; ++g) hg[g] = {dw + eb * (size_t)g, nullptr, dw + eb * (size_t)g + w1b, nullptr, g * C, C};
            cudaMemcpy(dtok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dwt,  hwt.data(),  hwt.size() * 4,  cudaMemcpyHostToDevice);
            cudaMemcpy(dgrp, hg.data(),   hg.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

            const NcTqDispatch disp = nc_tq_resolve_dispatch(NcQuantType::TQ2_T, NcQuantType::TQ2_T);
            cudaEvent_t ev0{}, ev1{};
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float ms_rot[2] = {0.0f, 0.0f};
            for (int rot = 0; rot < 2; ++rot) {
                disp.grouped(nullptr, T_tok, dgrp, G, total_tasks, dtok, dwt, dlq, dgq, diq, dacc,
                             L, I, 16.0f, rot != 0, nullptr, rot != 0, nullptr, nullptr);
                cudaDeviceSynchronize();
                float best_ms = 1e9f;
                for (int rep = 0; rep < 3; ++rep) {
                    cudaEventRecord(ev0, nullptr);
                    disp.grouped(nullptr, T_tok, dgrp, G, total_tasks, dtok, dwt, dlq, dgq, diq, dacc,
                                 L, I, 16.0f, rot != 0, nullptr, rot != 0, nullptr, nullptr);
                    cudaEventRecord(ev1, nullptr);
                    cudaEventSynchronize(ev1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    best_ms = std::min(best_ms, ms);
                }
                ms_rot[rot] = best_ms;
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            const float gain_pct = (ms_rot[0] > 0.0f) ? (100.0f * (ms_rot[0] - ms_rot[1]) / ms_rot[0]) : 0.0f;
            std::printf("[BENCH] scale128 256x80 L=%d I=%d W1+W2: unrot=%.2f ms, rot=%.2f ms (%.1f%% faster)\n",
                        L, I, ms_rot[0], ms_rot[1], gain_pct);
        }
        for (void* p : mem) cudaFree(p);
    }
#endif

    std::printf("[%s] test_tq_scale128_invariant_and_imma\n", ok ? "PASS" : "FAIL");
    return ok;
}


int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string gyro_expert_path;
    std::string gyro_meta_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gyro-expert") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --gyro-expert requires a path argument\n");
                return 1;
            }
            gyro_expert_path = argv[++i];
        } else if (std::strcmp(argv[i], "--gyro-meta") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --gyro-meta requires a path argument\n");
                return 1;
            }
            gyro_meta_path = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--gyro-expert <gyro-expert-b3-e0.bin>] [--gyro-meta <gyro-hadamard-meta.json>]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (!gyro_meta_path.empty() && gyro_expert_path.empty()) {
        std::fprintf(stderr, "Error: --gyro-meta requires --gyro-expert\n");
        return 1;
    }
    bool ok = true;
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_kquant_gemv4_bitexact_and_bench();
    ok &= test_kquant_undersized_scratch_fallback();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_copy_crew();
    ok &= test_gpu_sampling();
    ok &= test_gpu_filter_cpu_sample_parity();
    ok &= test_tq_tex_grouped_parity();
    ok &= test_forward_batch_gpu_filter_parity();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dsa_idx_k_q8_quant_and_topk();
#if !defined(STRATA_USE_HIP)
    ok &= test_dsa_idx_kvarn5();
#endif
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_mtp_spec_sampling_general_q();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_decode_serve_path();
    ok &= test_tq2_t_gguf_and_hadamard_meta();
    ok &= test_gyro_s_engine_paths();
    ok &= test_tq2_t_synthetic_parity();
    ok &= test_gyro_s_trellis_formats();
    ok &= test_tq2_t_real_gyro_expert(gyro_expert_path, gyro_meta_path);
    ok &= test_tq_fast_decode_bitexact_and_bench();
    ok &= test_tq_batched_t1_parity_and_bench();
    ok &= test_tq_grouped_wide_bitexact();
    ok &= test_tq_scale128_invariant_and_imma();
    ok &= test_kq_bf16_f16_cast_bitexact();
    ok &= test_gdp_multi_gemv_t1_parity_and_bench();
    ok &= test_one_block_kernels_part3_parity_and_bench();
    ok &= test_moe_gpu_route();
    ok &= test_cuda_graph_parity_and_lifecycle();
    ok &= test_uneven_moe_slot_plan();
    ok &= test_cold_prefill_streaming_parity_and_faults();
    ok &= test_cold_gpu_decode_staging();
    ok &= strata::nemochonk::run_nc_kvarn_unit_tests() == 0;
    ok &= run_nc_draft_vocab_tests() == 0;
    ok &= strata::nemochonk::run_nc_batch_tests() == 0;
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
