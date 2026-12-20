// engine/src/nemochonk/nc_draft_vocab.hpp - Reduced-vocabulary MTP draft head loader & row gather.
#pragma once

#include "nc_kernels.cuh"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Returns true if `qt` is one of the NcLinearWeight types handled by `nc_linear_f32`
// (see nc_kernels.cuh: BF16, FP8_B32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K)
// and can be row-gathered into a reduced-vocabulary draft head keeping its native type.
inline bool nc_draft_vocab_qtype_supported(NcQuantType qt, int K) noexcept {
    if (K <= 0) return false;
    switch (qt) {
        case NcQuantType::BF16:
            return true;
        case NcQuantType::FP8_B32:
            return (K % 32) == 0;
        case NcQuantType::F16:
        case NcQuantType::F32:
        case NcQuantType::Q8_0:
        case NcQuantType::Q3_K:
        case NcQuantType::Q4_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q6_K:
            return nc_qtype_row_bytes(qt, K) > 0;
        default:
            return false;
    }
}

// Total device bytes required for `n_rows` rows of width `K` in quantization type `qt`.
inline size_t nc_draft_vocab_head_bytes(NcQuantType qt, int n_rows, int K) noexcept {
    if (n_rows <= 0 || K <= 0 || !nc_draft_vocab_qtype_supported(qt, K)) return 0;
    if (qt == NcQuantType::BF16) return (size_t)n_rows * (size_t)K * sizeof(uint16_t);
    if (qt == NcQuantType::FP8_B32) {
        return (size_t)n_rows * (size_t)K + (size_t)n_rows * (size_t)(K / 32);
    }
    return (size_t)n_rows * nc_qtype_row_bytes(qt, K);
}

// Load and strictly validate a flat little-endian int32 token ID file (same format as rt/draft_vocab.bin).
// Rejects missing/unreadable files, empty files, non-multiple-of-4 byte sizes, out-of-range IDs, and duplicates.
inline bool nc_load_draft_vocab_file(const std::string& path, int vocab_size,
                                     std::vector<int32_t>& out_ids, std::string& err) {
    out_ids.clear();
    if (vocab_size <= 0) {
        err = "invalid vocab_size (" + std::to_string(vocab_size) + ") while loading --mtp-draft-vocab";
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "failed to open --mtp-draft-vocab file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "failed to stat --mtp-draft-vocab file: " + path;
        return false;
    }
    if (sz == 0) {
        err = "--mtp-draft-vocab file is empty: " + path;
        return false;
    }
    if ((sz % 4) != 0) {
        err = "--mtp-draft-vocab file size (" + std::to_string((long long)sz) +
              " bytes) is not a multiple of 4: " + path;
        return false;
    }
    const size_t n = (size_t)(sz / 4);
    if (n > (size_t)vocab_size) {
        err = "--mtp-draft-vocab file has " + std::to_string(n) +
              " entries, exceeding vocab_size " + std::to_string(vocab_size) + ": " + path;
        return false;
    }
    std::vector<uint8_t> raw((size_t)sz);
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = "failed to read --mtp-draft-vocab file: " + path;
        return false;
    }

    std::vector<int32_t> ids(n);
    std::vector<uint8_t> seen((size_t)vocab_size, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t)raw[4 * i + 0]
                         | ((uint32_t)raw[4 * i + 1] << 8)
                         | ((uint32_t)raw[4 * i + 2] << 16)
                         | ((uint32_t)raw[4 * i + 3] << 24);
        int32_t id = 0;
        std::memcpy(&id, &u, sizeof(id));
        if (id < 0 || id >= vocab_size) {
            err = "--mtp-draft-vocab entry " + std::to_string(i) + " has out-of-range token id " +
                  std::to_string(id) + " (expected 0.." + std::to_string(vocab_size - 1) + "): " + path;
            return false;
        }
        if (seen[(size_t)id]) {
            err = "--mtp-draft-vocab has duplicate token id " + std::to_string(id) +
                  " at entry " + std::to_string(i) + ": " + path;
            return false;
        }
        seen[(size_t)id] = 1;
        ids[i] = id;
    }

    out_ids = std::move(ids);
    return true;
}

// Gather `ids` rows from `full_head` into `out_draft` on the current CUDA device, keeping `full_head.qtype`.
// `dev_alloc_bytes(size_t nbytes, std::string& err) -> uint8_t*` allocates persistent device memory owned by the caller.
template <typename AllocBytesFn>
inline bool nc_gather_draft_head(const NcLinearWeight& full_head, const std::vector<int32_t>& ids,
                                 NcLinearWeight& out_draft, AllocBytesFn&& dev_alloc_bytes,
                                 cudaStream_t stream, std::string& err) {
    out_draft = NcLinearWeight{};
    if (ids.empty()) {
        err = "draft vocab id list is empty";
        return false;
    }
    if (full_head.N <= 0 || full_head.K <= 0) {
        err = "invalid full output head dimensions (" + std::to_string(full_head.N) + "x" +
              std::to_string(full_head.K) + ")";
        return false;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= full_head.N) {
            err = "draft vocab entry " + std::to_string(i) + " has out-of-range row index " +
                  std::to_string(ids[i]) + " (expected 0.." + std::to_string(full_head.N - 1) + ")";
            return false;
        }
    }
    const NcQuantType qt = full_head.qtype;
    const int K = full_head.K;
    const int n_rows = (int)ids.size();
    if (!nc_draft_vocab_qtype_supported(qt, K)) {
        err = std::string("unsupported output.weight quantization type for --mtp-draft-vocab: ") +
              nc_qtype_name(qt);
        return false;
    }

    int32_t* d_ids = nullptr;
    cudaError_t ce = cudaMalloc(&d_ids, ids.size() * sizeof(int32_t));
    if (ce != cudaSuccess) {
        err = std::string("cudaMalloc(draft_vocab_ids) failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemcpyAsync(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
        cudaFree(d_ids);
        err = std::string("cudaMemcpyAsync(draft_vocab_ids) failed: ") + cudaGetErrorString(ce);
        return false;
    }

    out_draft.qtype = qt;
    out_draft.N = n_rows;
    out_draft.K = K;
    out_draft.is_fp8 = (qt == NcQuantType::FP8_B32);

    bool ok = true;
    if (qt == NcQuantType::BF16) {
        if (!full_head.bf16) {
            err = "full output head BF16 pointer is null";
            ok = false;
        } else {
            const size_t row_b = (size_t)K * sizeof(__nv_bfloat16);
            uint8_t* dst = dev_alloc_bytes((size_t)n_rows * row_b, err);
            if (!dst) {
                ok = false;
            } else {
                out_draft.bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
                nc_gather_rows(reinterpret_cast<const uint8_t*>(full_head.bf16), dst,
                               d_ids, n_rows, row_b, stream);
            }
        }
    } else if (qt == NcQuantType::FP8_B32) {
        if (!full_head.fp8 || !full_head.e8m0) {
            err = "full output head FP8_B32 pointers are null";
            ok = false;
        } else {
            const size_t w_row_b = (size_t)K;
            const size_t s_row_b = (size_t)(K / 32);
            uint8_t* dst_w = dev_alloc_bytes((size_t)n_rows * w_row_b, err);
            uint8_t* dst_s = dst_w ? dev_alloc_bytes((size_t)n_rows * s_row_b, err) : nullptr;
            if (!dst_w || !dst_s) {
                ok = false;
            } else {
                out_draft.fp8  = dst_w;
                out_draft.e8m0 = dst_s;
                nc_gather_rows(full_head.fp8,  dst_w, d_ids, n_rows, w_row_b, stream);
                nc_gather_rows(full_head.e8m0, dst_s, d_ids, n_rows, s_row_b, stream);
            }
        }
    } else {
        if (!full_head.raw) {
            err = std::string("full output head ") + nc_qtype_name(qt) + " pointer is null";
            ok = false;
        } else {
            const size_t row_b = nc_qtype_row_bytes(qt, K);
            uint8_t* dst = dev_alloc_bytes((size_t)n_rows * row_b, err);
            if (!dst) {
                ok = false;
            } else {
                out_draft.raw = dst;
                nc_gather_rows(full_head.raw, dst, d_ids, n_rows, row_b, stream);
            }
        }
    }

    if (ok) {
        ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("nc_gather_rows launch failed: ") + cudaGetErrorString(ce);
            ok = false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(stream);
    cudaFree(d_ids);
    if (ok && se != cudaSuccess) {
        err = std::string("cudaStreamSynchronize after nc_gather_rows failed: ") + cudaGetErrorString(se);
        ok = false;
    }
    if (!ok) out_draft = NcLinearWeight{};
    return ok;
}

}  // namespace strata::nemochonk
