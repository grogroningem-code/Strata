// engine/src/nemochonk/nc_draft_vocab_test.hpp - Unit tests for reduced-vocabulary MTP draft head.
#pragma once

#include "nc_draft_vocab.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk::draft_vocab_test {

inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return (uint16_t)(u >> 16);
}

inline void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

inline void write_i32_le(std::ofstream& out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint8_t b[4] = {
        (uint8_t)(u & 0xFFu),
        (uint8_t)((u >> 8) & 0xFFu),
        (uint8_t)((u >> 16) & 0xFFu),
        (uint8_t)((u >> 24) & 0xFFu),
    };
    out.write(reinterpret_cast<const char*>(b), 4);
}

// Fill host buffer with valid finite quantized blocks for the requested type.
inline void fill_valid_quant_matrix(NcQuantType qt, int N, int K, std::mt19937& rng,
                                    std::vector<uint8_t>& out_w, std::vector<uint8_t>& out_e8m0) {
    out_w.clear();
    out_e8m0.clear();
    // Valid small positive IEEE-754 FP16 scales in roughly [0.0078, 0.25] (no NaN/Inf/subnormal).
    std::uniform_int_distribution<int> fp16_d(0x2000, 0x3400);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> i8_d(-127, 127);

    if (qt == NcQuantType::BF16) {
        std::uniform_real_distribution<float> f_d(-0.5f, 0.5f);
        out_w.resize((size_t)N * (size_t)K * 2u);
        for (size_t i = 0; i < (size_t)N * (size_t)K; ++i) {
            write_u16_le(out_w.data() + 2 * i, f32_to_bf16_bits(f_d(rng)));
        }
        return;
    }

    if (qt == NcQuantType::FP8_B32) {
        // Finite E4M3 codes: magnitude in 0x00..0x76 (avoids 0x7F NaN) + random sign bit.
        std::uniform_int_distribution<int> fp8_mag(0x00, 0x76);
        std::uniform_int_distribution<int> sign_d(0, 1);
        std::uniform_int_distribution<int> exp_d(120, 128);
        out_w.resize((size_t)N * (size_t)K);
        out_e8m0.resize((size_t)N * (size_t)(K / 32));
        for (size_t i = 0; i < out_w.size(); ++i) {
            out_w[i] = (uint8_t)(fp8_mag(rng) | (sign_d(rng) << 7));
        }
        for (size_t i = 0; i < out_e8m0.size(); ++i) {
            out_e8m0[i] = (uint8_t)exp_d(rng);
        }
        return;
    }

    const size_t row_b = nc_qtype_row_bytes(qt, K);
    out_w.resize((size_t)N * row_b, 0);

    if (qt == NcQuantType::Q8_0) {
        // Block of 32: [uint16_t d (fp16), int8_t qs[32]] = 34 bytes
        const int nb = K / 32;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = out_w.data() + (size_t)r * row_b;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t)b * 34u;
                write_u16_le(blk, (uint16_t)fp16_d(rng));
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)i8_d(rng);
            }
        }
    } else if (qt == NcQuantType::Q4_K) {
        // Block of 256: [uint16_t d, uint16_t dmin, uint8_t scales[12], uint8_t qs[128]] = 144 bytes
        const int nb = K / 256;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = out_w.data() + (size_t)r * row_b;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t)b * 144u;
                write_u16_le(blk + 0, (uint16_t)fp16_d(rng));
                write_u16_le(blk + 2, (uint16_t)fp16_d(rng));
                for (int j = 4; j < 144; ++j) blk[j] = (uint8_t)byte_d(rng);
            }
        }
    } else if (qt == NcQuantType::Q6_K) {
        // Block of 256: [uint8_t ql[128], uint8_t qh[64], int8_t scales[16], uint16_t d] = 210 bytes
        const int nb = K / 256;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = out_w.data() + (size_t)r * row_b;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t)b * 210u;
                for (int j = 0; j < 192; ++j) blk[j] = (uint8_t)byte_d(rng);
                for (int j = 0; j < 16; ++j) blk[192 + j] = (uint8_t)(int8_t)i8_d(rng);
                write_u16_le(blk + 208, (uint16_t)fp16_d(rng));
            }
        }
    }
}

inline bool test_validation() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "nc_draft_vocab_unit_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    auto cleanup = [&]() { fs::remove_all(tmp_dir, ec); };
    std::vector<int32_t> ids;
    std::string err;

    // 1. Missing file
    if (nc_load_draft_vocab_file((tmp_dir / "does_not_exist.bin").string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: missing file was not rejected\n");
        cleanup();
        return false;
    }

    // 2. Empty file
    const fs::path p_empty = tmp_dir / "empty.bin";
    { std::ofstream f(p_empty, std::ios::binary); }
    if (nc_load_draft_vocab_file(p_empty.string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: empty file was not rejected\n");
        cleanup();
        return false;
    }

    // 3. Size not a multiple of 4
    const fs::path p_odd = tmp_dir / "odd.bin";
    {
        std::ofstream f(p_odd, std::ios::binary);
        const uint8_t bytes[6] = {1, 0, 0, 0, 2, 0};
        f.write(reinterpret_cast<const char*>(bytes), 6);
    }
    if (nc_load_draft_vocab_file(p_odd.string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: non-multiple-of-4 file was not rejected\n");
        cleanup();
        return false;
    }

    // 4. Negative token id
    const fs::path p_neg = tmp_dir / "neg.bin";
    {
        std::ofstream f(p_neg, std::ios::binary);
        write_i32_le(f, 0);
        write_i32_le(f, -1);
    }
    if (nc_load_draft_vocab_file(p_neg.string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: negative id was not rejected\n");
        cleanup();
        return false;
    }

    // 5. Out-of-range token id (== vocab_size)
    const fs::path p_oor = tmp_dir / "oor.bin";
    {
        std::ofstream f(p_oor, std::ios::binary);
        write_i32_le(f, 5);
        write_i32_le(f, 1024);
    }
    if (nc_load_draft_vocab_file(p_oor.string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: out-of-range id was not rejected\n");
        cleanup();
        return false;
    }

    // 6. Duplicate token id
    const fs::path p_dup = tmp_dir / "dup.bin";
    {
        std::ofstream f(p_dup, std::ios::binary);
        write_i32_le(f, 10);
        write_i32_le(f, 42);
        write_i32_le(f, 10);
    }
    if (nc_load_draft_vocab_file(p_dup.string(), 1024, ids, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: duplicate id was not rejected\n");
        cleanup();
        return false;
    }

    // 7. Valid file
    const fs::path p_ok = tmp_dir / "ok.bin";
    const std::vector<int32_t> expected = {0, 7, 128, 1023};
    {
        std::ofstream f(p_ok, std::ios::binary);
        for (int32_t v : expected) write_i32_le(f, v);
    }
    if (!nc_load_draft_vocab_file(p_ok.string(), 1024, ids, err) || ids != expected) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: valid file failed (%s)\n", err.c_str());
        cleanup();
        return false;
    }

    // 8. Unsupported quant type rejection
    NcLinearWeight bad_w{};
    bad_w.qtype = NcQuantType::UNKNOWN;
    bad_w.N = 1024;
    bad_w.K = 256;
    NcLinearWeight out_w{};
    auto dummy_alloc = [](size_t, std::string&) -> uint8_t* { return nullptr; };
    if (nc_gather_draft_head(bad_w, expected, out_w, dummy_alloc, nullptr, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: UNKNOWN quant type was not rejected\n");
        cleanup();
        return false;
    }

    // 9. Direct nc_gather_draft_head out-of-range row index checks (negative and == N)
    NcLinearWeight small_w{};
    small_w.qtype = NcQuantType::BF16;
    small_w.N = 16;
    small_w.K = 256;
    if (nc_gather_draft_head(small_w, std::vector<int32_t>{-1}, out_w, dummy_alloc, nullptr, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: direct gather did not reject negative id\n");
        cleanup();
        return false;
    }
    if (nc_gather_draft_head(small_w, std::vector<int32_t>{16}, out_w, dummy_alloc, nullptr, err) || err.empty()) {
        std::fprintf(stderr, "[FAIL] draft_vocab validation: direct gather did not reject id == N\n");
        cleanup();
        return false;
    }

    cleanup();
    std::printf("[PASS] draft_vocab file, qtype & bounds validation\n");
    return true;
}

inline bool test_gather_odd_row_bytes(cudaStream_t stream) {
    // Exercises the 1-byte fallback branch of k_gather_rows (row_bytes not divisible by 4 or 16).
    constexpr int N_SRC = 64;
    constexpr int N_DST = 19;
    constexpr size_t ROW_B = 19;

    std::mt19937 rng(0xBADC0DEu);
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<uint8_t> h_src((size_t)N_SRC * ROW_B);
    for (auto& b : h_src) b = (uint8_t)bd(rng);

    std::vector<int32_t> h_ids(N_DST);
    for (int i = 0; i < N_DST; ++i) h_ids[i] = (i * 7 + 3) % N_SRC;

    uint8_t* d_src = nullptr;
    uint8_t* d_dst = nullptr;
    int32_t* d_ids = nullptr;
    cudaMalloc(&d_src, h_src.size());
    cudaMalloc(&d_dst, (size_t)N_DST * ROW_B);
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMemcpyAsync(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    nc_gather_rows(d_src, d_dst, d_ids, N_DST, ROW_B, stream);

    std::vector<uint8_t> h_dst((size_t)N_DST * ROW_B, 0);
    cudaMemcpyAsync(h_dst.data(), d_dst, h_dst.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    cudaFree(d_ids);
    cudaFree(d_dst);
    cudaFree(d_src);

    for (int r = 0; r < N_DST; ++r) {
        if (std::memcmp(h_src.data() + (size_t)h_ids[r] * ROW_B, h_dst.data() + (size_t)r * ROW_B, ROW_B) != 0) {
            std::fprintf(stderr, "[FAIL] draft_vocab odd row_bytes=%zu gather mismatch at row %d\n", ROW_B, r);
            return false;
        }
    }
    std::printf("[PASS] draft_vocab odd row_bytes=%zu byte-fallback gather\n", ROW_B);
    return true;
}

inline bool test_argmax_tie_break(cudaStream_t stream) {
    // Verify lowest-index tie-breaking in nc_argmax_f32 (matches nc_kernels.cu).
    constexpr int S = 97;
    std::vector<float> h_logits(S, -1.0f);
    h_logits[11] = 3.25f;
    h_logits[42] = 3.25f;
    h_logits[96] = 3.25f;

    float* d_logits = nullptr;
    int32_t* d_id = nullptr;
    float* d_val = nullptr;
    cudaMalloc(&d_logits, (size_t)S * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMemcpyAsync(d_logits, h_logits.data(), (size_t)S * sizeof(float), cudaMemcpyHostToDevice, stream);
    nc_argmax_f32(d_logits, S, d_id, d_val, stream);

    int32_t got = -1;
    cudaMemcpyAsync(&got, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_val);
    cudaFree(d_id);
    cudaFree(d_logits);

    if (got != 11) {
        std::fprintf(stderr, "[FAIL] draft_vocab argmax tie-break: expected lowest index 11, got %d\n", got);
        return false;
    }
    std::printf("[PASS] draft_vocab argmax lowest-index tie-break\n");
    return true;
}

inline bool test_qtype_gather_and_argmax(NcQuantType qt, int K, cublasHandle_t cublas, cudaStream_t stream) {
    constexpr int V = 512;
    constexpr int S = 97;    // non-power-of-two shortlist size
    constexpr int N_TRIALS = 16;

    std::mt19937 rng(0x5EED1234u + (uint32_t)qt * 997u + (uint32_t)K * 13u);

    // Build deterministic unique subset of S token IDs in [0, V)
    std::vector<int32_t> perm(V);
    for (int i = 0; i < V; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> subset(perm.begin(), perm.begin() + S);

    std::vector<uint8_t> h_w, h_e8m0;
    fill_valid_quant_matrix(qt, V, K, rng, h_w, h_e8m0);

    std::vector<void*> dev_ptrs;
    auto alloc_dev = [&](size_t nb, std::string& aerr) -> uint8_t* {
        void* p = nullptr;
        cudaError_t ce = cudaMalloc(&p, nb);
        if (ce != cudaSuccess) {
            aerr = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce);
            return nullptr;
        }
        dev_ptrs.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    auto free_all = [&]() {
        for (void* p : dev_ptrs) cudaFree(p);
        dev_ptrs.clear();
    };

    std::string err;
    NcLinearWeight full_w{};
    full_w.qtype = qt;
    full_w.N = V;
    full_w.K = K;
    full_w.is_fp8 = (qt == NcQuantType::FP8_B32);

    uint8_t* d_full_w = alloc_dev(h_w.size(), err);
    if (!d_full_w) {
        std::fprintf(stderr, "[FAIL] %s(K=%d): %s\n", nc_qtype_name(qt), K, err.c_str());
        free_all();
        return false;
    }
    cudaMemcpy(d_full_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    if (qt == NcQuantType::BF16) {
        full_w.bf16 = reinterpret_cast<__nv_bfloat16*>(d_full_w);
    } else if (qt == NcQuantType::FP8_B32) {
        full_w.fp8 = d_full_w;
        uint8_t* d_full_s = alloc_dev(h_e8m0.size(), err);
        if (!d_full_s) {
            std::fprintf(stderr, "[FAIL] %s(K=%d): %s\n", nc_qtype_name(qt), K, err.c_str());
            free_all();
            return false;
        }
        cudaMemcpy(d_full_s, h_e8m0.data(), h_e8m0.size(), cudaMemcpyHostToDevice);
        full_w.e8m0 = d_full_s;
    } else {
        full_w.raw = d_full_w;
    }

    NcLinearWeight draft_w{};
    if (!nc_gather_draft_head(full_w, subset, draft_w, alloc_dev, stream, err)) {
        std::fprintf(stderr, "[FAIL] %s(K=%d) gather: %s\n", nc_qtype_name(qt), K, err.c_str());
        free_all();
        return false;
    }

    // 1. Byte-identity check on every gathered row
    const size_t w_row_b = (qt == NcQuantType::BF16)    ? ((size_t)K * 2u)
                         : (qt == NcQuantType::FP8_B32) ? (size_t)K
                                                        : nc_qtype_row_bytes(qt, K);
    std::vector<uint8_t> h_draft_w((size_t)S * w_row_b);
    const void* d_draft_w_ptr = (qt == NcQuantType::BF16) ? static_cast<const void*>(draft_w.bf16)
                                                          : static_cast<const void*>(draft_w.raw);
    cudaMemcpy(h_draft_w.data(), d_draft_w_ptr, h_draft_w.size(), cudaMemcpyDeviceToHost);
    for (int r = 0; r < S; ++r) {
        const uint8_t* src_row = h_w.data() + (size_t)subset[r] * w_row_b;
        const uint8_t* dst_row = h_draft_w.data() + (size_t)r * w_row_b;
        if (std::memcmp(src_row, dst_row, w_row_b) != 0) {
            std::fprintf(stderr, "[FAIL] %s(K=%d) gather: row %d (tok %d) bytes differ from source\n",
                         nc_qtype_name(qt), K, r, subset[r]);
            free_all();
            return false;
        }
    }
    if (qt == NcQuantType::FP8_B32) {
        const size_t s_row_b = (size_t)(K / 32);
        std::vector<uint8_t> h_draft_s((size_t)S * s_row_b);
        cudaMemcpy(h_draft_s.data(), draft_w.e8m0, h_draft_s.size(), cudaMemcpyDeviceToHost);
        for (int r = 0; r < S; ++r) {
            const uint8_t* src_row = h_e8m0.data() + (size_t)subset[r] * s_row_b;
            const uint8_t* dst_row = h_draft_s.data() + (size_t)r * s_row_b;
            if (std::memcmp(src_row, dst_row, s_row_b) != 0) {
                std::fprintf(stderr, "[FAIL] FP8_B32(K=%d) gather: scale row %d (tok %d) bytes differ\n", K, r, subset[r]);
                free_all();
                return false;
            }
        }
    }

    // 2. Random hidden states: subset argmax mapped back == full-head argmax restricted to subset
    const size_t deq_elems = (size_t)V * (size_t)K + (size_t)K;
    __nv_bfloat16* d_h = reinterpret_cast<__nv_bfloat16*>(alloc_dev((size_t)K * sizeof(__nv_bfloat16), err));
    __nv_bfloat16* d_deq_scratch = reinterpret_cast<__nv_bfloat16*>(alloc_dev(deq_elems * sizeof(__nv_bfloat16), err));
    float* d_full_logits = reinterpret_cast<float*>(alloc_dev((size_t)V * sizeof(float), err));
    float* d_draft_logits = reinterpret_cast<float*>(alloc_dev((size_t)S * sizeof(float), err));
    int32_t* d_argmax_id = reinterpret_cast<int32_t*>(alloc_dev(64 * sizeof(int32_t), err));
    float* d_argmax_val = reinterpret_cast<float*>(alloc_dev(64 * sizeof(float), err));
    uint8_t* d_act_q8 = alloc_dev(nc_act_img_col_bytes(K), err);
    if (!d_h || !d_deq_scratch || !d_full_logits || !d_draft_logits || !d_argmax_id || !d_argmax_val || !d_act_q8) {
        std::fprintf(stderr, "[FAIL] %s(K=%d) scratch alloc: %s\n", nc_qtype_name(qt), K, err.c_str());
        free_all();
        return false;
    }

    std::uniform_real_distribution<float> h_dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_in(K);
    std::vector<float> h_full_logits(V);
    std::vector<float> h_draft_logits(S);
    float max_logit_diff = 0.0f;

    for (int t = 0; t < N_TRIALS; ++t) {
        for (int j = 0; j < K; ++j) h_in[j] = f32_to_bf16_bits(h_dist(rng));
        cudaMemcpyAsync(d_h, h_in.data(), (size_t)K * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);

        nc_linear_f32(cublas, d_h, full_w, d_full_logits, 1, d_deq_scratch, stream, nullptr, d_act_q8, deq_elems);
        nc_linear_f32(cublas, d_h, draft_w, d_draft_logits, 1, d_deq_scratch, stream, nullptr, d_act_q8, deq_elems);
        nc_argmax_f32(d_draft_logits, S, d_argmax_id, d_argmax_val, stream);

        int32_t got_idx = -1;
        cudaMemcpyAsync(&got_idx, d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_full_logits.data(), d_full_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_draft_logits.data(), d_draft_logits, (size_t)S * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        if (got_idx < 0 || got_idx >= S) {
            std::fprintf(stderr, "[FAIL] %s(K=%d) trial %d: argmax index %d out of range [0, %d)\n",
                         nc_qtype_name(qt), K, t, got_idx, S);
            free_all();
            return false;
        }
        int32_t best_subset_tok = subset[0];
        float best_val = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < S; ++r) {
            const float fv = h_full_logits[(size_t)subset[r]];
            const float dv = h_draft_logits[(size_t)r];
            if (!std::isfinite(fv) || !std::isfinite(dv)) {
                std::fprintf(stderr, "[FAIL] %s(K=%d) trial %d: non-finite logit at row %d\n",
                             nc_qtype_name(qt), K, t, r);
                free_all();
                return false;
            }
            max_logit_diff = std::max(max_logit_diff, std::fabs(fv - dv));
            if (fv > best_val) {
                best_val = fv;
                best_subset_tok = subset[r];
            }
        }
        const int32_t got_tok = subset[(size_t)got_idx];
        if (got_tok != best_subset_tok) {
            std::fprintf(stderr, "[FAIL] %s(K=%d) trial %d: mapped argmax tok %d != restricted full-head argmax tok %d\n",
                         nc_qtype_name(qt), K, t, got_tok, best_subset_tok);
            free_all();
            return false;
        }
    }

    free_all();
    std::printf("[PASS] draft_vocab %s(K=%d) gather byte-identity + %d-trial argmax equivalence (max_diff=%.2e)\n",
                nc_qtype_name(qt), K, N_TRIALS, max_logit_diff);
    return true;
}

}  // namespace strata::nemochonk::draft_vocab_test

inline int run_nc_draft_vocab_tests() {
    using namespace strata::nemochonk;
    using namespace strata::nemochonk::draft_vocab_test;

    if (!test_validation()) return 1;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS || cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] draft_vocab: failed to create cuBLAS handle / CUDA stream\n");
        if (stream) cudaStreamDestroy(stream);
        if (cublas) cublasDestroy(cublas);
        return 1;
    }
    cublasSetStream(cublas, stream);

    int fails = 0;
    if (!test_gather_odd_row_bytes(stream)) ++fails;
    if (!test_argmax_tie_break(stream)) ++fails;

    // Covers uint4 (16B), uint32_t (4B: Q6_K K=512 -> 420B), and uint8_t (1-byte fallback: Q6_K K=256 -> 210B, only 2-byte aligned) gather paths.
    struct Case { NcQuantType qt; int K; };
    const Case cases[] = {
        {NcQuantType::Q6_K,    256},
        {NcQuantType::Q6_K,    512},
        {NcQuantType::Q4_K,    512},
        {NcQuantType::Q8_0,    512},
        {NcQuantType::FP8_B32, 512},
        {NcQuantType::BF16,    512},
    };
    for (const auto& c : cases) {
        if (!test_qtype_gather_and_argmax(c.qt, c.K, cublas, stream)) ++fails;
    }

    cudaStreamDestroy(stream);
    cublasDestroy(cublas);
    return fails;
}
