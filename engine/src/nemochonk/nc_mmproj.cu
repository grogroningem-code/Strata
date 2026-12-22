// engine/src/nemochonk/nc_mmproj.cu - GPU Pixtral vision encoder (mmproj GGUF) for NemoChonk.
#include "nc_mmproj.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

namespace {

inline unsigned grid_for(size_t cnt) {
    return (unsigned)std::min<size_t>((cnt + 255u) / 256u, 65535u * 4u);
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : -3.402823466e+38f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// Q8_0 GGUF block: 34 bytes per 32 values (2-byte FP16 scale, then 32 int8 values).
__global__ void k_dequant_q8_0_f32(const uint8_t* __restrict__ src, float* __restrict__ dst, size_t n_elems) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_elems;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint8_t* blk = src + (i >> 5) * 34u;
        const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        dst[i] = (float)(int8_t)blk[2u + (i & 31u)] * d;
    }
}

__global__ void k_dequant_f16_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n_elems) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_elems;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __half2float(__ushort_as_half(src[i]));
    }
}

// Patches [N, 3*ps*ps]: element c*ps*ps + ky*ps + kx of patch (py, px).
__global__ void k_im2col_f32(const float* __restrict__ img, int h, int w, int nw, int ps,
                             float* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / nw;
    const int px = p % nw;
    const int ps2 = ps * ps;
    const int patch_elems = 3 * ps2;
    for (int e = threadIdx.x; e < patch_elems; e += blockDim.x) {
        const int c = e / ps2;
        const int r = e % ps2;
        const int ky = r / ps;
        const int kx = r % ps;
        out[(size_t)p * patch_elems + e] =
            img[((size_t)c * h + (size_t)(py * ps + ky)) * w + (px * ps + kx)];
    }
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block (256) per row.
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, int D, float eps,
                              float* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* xr = x + r * (size_t)D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    float* yr = y + r * (size_t)D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Pixtral 2D RoPE in place on [N, n_heads * hd]:
// first half [0, hd/2): pos_h (py), inv_freq_even = fr[2*i] = base^(-4*i / hd)
// second half [hd/2, hd): pos_w (px), inv_freq_odd = fr[2*(i-qtr)+1] = base^(-(4*(i-qtr)+2) / hd)
__global__ void k_rope_2d_f32(float* __restrict__ t, int N, int nw, int n_heads, int hd,
                              const float* __restrict__ fr) {
    const int half = hd >> 1;
    const int qtr = half >> 1;
    const size_t total = (size_t)N * (size_t)n_heads * (size_t)half;
    for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int i = (int)(idx % (size_t)half);
        const size_t rem = idx / (size_t)half;
        const int hh = (int)(rem % (size_t)n_heads);
        const int p = (int)(rem / (size_t)n_heads);
        const float pos = (i < qtr) ? (float)(p / nw) : (float)(p % nw);
        const float freq = (i < qtr) ? fr[2 * i] : fr[2 * (i - qtr) + 1];
        float s, c;
        sincosf(pos * freq, &s, &c);
        float* e = t + ((size_t)p * (size_t)n_heads + (size_t)hh) * (size_t)hd + (size_t)(2 * i);
        const float a = e[0];
        const float b = e[1];
        e[0] = a * c - b * s;
        e[1] = a * s + b * c;
    }
}

// In-place row softmax: scores[row] = softmax(scale * scores[row]), one block (256) per row.
__global__ void k_softmax_rows_f32(float* __restrict__ scores, int N, float scale) {
    __shared__ float red[32];
    const size_t row = blockIdx.x;
    float* r = scores + row * (size_t)N;
    float mx = -3.402823466e+38f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        mx = fmaxf(mx, r[j] * scale);
    }
    mx = block_max(mx, red);
    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float e = expf(r[j] * scale - mx);
        r[j] = e;
        sum_e += e;
    }
    sum_e = block_sum(sum_e, red);
    const float inv_sum = 1.0f / fmaxf(sum_e, 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        r[j] *= inv_sum;
    }
}

__global__ void k_add_inplace_f32(float* __restrict__ h, const float* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        h[i] += y[i];
    }
}

__global__ void k_swiglu_inplace_f32(float* __restrict__ a, const float* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float g = a[i];
        a[i] = (g / (1.0f + expf(-g))) * b[i];
    }
}

// Spatial unfold [nh, nw, H] -> [mh*mw, sm*sm*H], column c*sm*sm + dy*sm + dx.
__global__ void k_unfold_f32(const float* __restrict__ x, int nw, int mw, int sm, int H,
                             float* __restrict__ out) {
    const int l = blockIdx.x;
    const int my = l / mw;
    const int mx = l % mw;
    const int sm2 = sm * sm;
    const int merge_in_dim = sm2 * H;
    for (int e = threadIdx.x; e < merge_in_dim; e += blockDim.x) {
        const int c = e / sm2;
        const int rem = e % sm2;
        const int dy = rem / sm;
        const int dx = rem % sm;
        out[(size_t)l * (size_t)merge_in_dim + (size_t)e] =
            x[((size_t)(my * sm + dy) * (size_t)nw + (size_t)(mx * sm + dx)) * (size_t)H + (size_t)c];
    }
}

// Exact GELU using erff (matches nc_mmproj.hpp float reference).
__global__ void k_gelu_erf_inplace_f32(float* __restrict__ a, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = a[i];
        a[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

struct GpuWorkspace {
    cudaStream_t mm_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t ev_copy_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_dequant_done[2] = {nullptr, nullptr};

    float* d_w = nullptr;
    uint8_t* d_raw[2] = {nullptr, nullptr};
    float* d_norms = nullptr;
    float* d_x = nullptr;
    float* d_xn = nullptr;
    float* d_buf1 = nullptr;
    float* d_buf2 = nullptr;
    float* d_scores = nullptr;

    ~GpuWorkspace() {
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        if (mm_stream) (void)cudaStreamSynchronize(mm_stream);
        if (d_scores) cudaFree(d_scores);
        if (d_buf2) cudaFree(d_buf2);
        if (d_buf1) cudaFree(d_buf1);
        if (d_xn) cudaFree(d_xn);
        if (d_x) cudaFree(d_x);
        if (d_norms) cudaFree(d_norms);
        if (d_raw[1]) cudaFree(d_raw[1]);
        if (d_raw[0]) cudaFree(d_raw[0]);
        if (d_w) cudaFree(d_w);
        for (int i = 0; i < 2; ++i) {
            if (ev_dequant_done[i]) cudaEventDestroy(ev_dequant_done[i]);
            if (ev_copy_done[i]) cudaEventDestroy(ev_copy_done[i]);
        }
        if (cublas) cublasDestroy(cublas);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (mm_stream) cudaStreamDestroy(mm_stream);
        (void)cudaGetLastError();
    }
};

}  // namespace

NcMmprojEncoder::~NcMmprojEncoder() {
    unload();
}

void NcMmprojEncoder::unload() {
    std::lock_guard<std::mutex> lk(gpu_mu_);
    unload_locked();
}

void NcMmprojEncoder::unload_locked() {
    loaded_.store(false, std::memory_order_release);
    has_img_break_ = false;
    if (host_weights_) {
        if (host_weights_pinned_) {
            int prev_dev = -1;
            const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            (void)cudaSetDevice(cuda_dev_);
            (void)cudaFreeHost(host_weights_);
            if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
            (void)cudaGetLastError();
        } else {
            std::free(host_weights_);
        }
        host_weights_ = nullptr;
    }
    host_weights_bytes_ = 0;
    host_weights_pinned_ = false;
    max_w_elems_ = 0;
    max_quant_raw_bytes_ = 0;
    w_patch_embd_ = RawWeight{};
    w_patch_merger_ = RawWeight{};
    w_mm1_ = RawWeight{};
    w_mm2_ = RawWeight{};
    blocks_.clear();
    norms_buf_.clear();
    pre_ln_off_ = 0;
    mm_in_norm_off_ = 0;
    rope_fr_off_ = 0;
    img_break_.clear();
}

bool NcMmprojEncoder::load(const std::string& path, int cuda_dev, std::string& err) {
    std::lock_guard<std::mutex> lk(gpu_mu_);
    unload_locked();
    cuda_dev_ = cuda_dev;

    NcGgufDir gguf;
    if (!gguf.open(path, err)) return false;
    if (!parse_mmproj_config(gguf, cfg_, err)) return false;

    const int H = cfg_.hidden_size;
    const int F = cfg_.ffn_size;
    const int P = cfg_.projection_dim;
    const int ps = cfg_.patch_size;
    const int sm = cfg_.spatial_merge_size;
    const int hd = H / cfg_.head_count;
    if (ps <= 0 || sm <= 0 || F <= 0 || P <= 0 || cfg_.block_count <= 0 || hd <= 0 || (hd % 4) != 0) {
        err = "invalid mmproj config dimensions";
        return false;
    }

    // Load small 1D F32 norms into a single contiguous host buffer.
    auto append_norm = [&](const std::string& name, int expected_len, size_t& out_off) -> bool {
        std::vector<float> tmp;
        if (!gguf.read_tensor_f32(name, tmp, err)) return false;
        if ((int)tmp.size() != expected_len) {
            err = "mmproj norm dim mismatch for " + name;
            return false;
        }
        out_off = norms_buf_.size();
        norms_buf_.insert(norms_buf_.end(), tmp.begin(), tmp.end());
        return true;
    };

    if (!append_norm("v.pre_ln.weight", H, pre_ln_off_)) { unload_locked(); return false; }
    if (!append_norm("mm.input_norm.weight", H, mm_in_norm_off_)) { unload_locked(); return false; }

    blocks_.resize((size_t)cfg_.block_count);
    for (int i = 0; i < cfg_.block_count; ++i) {
        const std::string p = "v.blk." + std::to_string(i);
        if (!append_norm(p + ".ln1.weight", H, blocks_[(size_t)i].ln1_off) ||
            !append_norm(p + ".ln2.weight", H, blocks_[(size_t)i].ln2_off)) {
            unload_locked();
            return false;
        }
    }

    // Precompute RoPE base frequencies [hd / 2] into norms_buf_.
    const int half = hd / 2;
    rope_fr_off_ = norms_buf_.size();
    norms_buf_.resize(rope_fr_off_ + (size_t)half);
    for (int j = 0; j < half; ++j) {
        norms_buf_[rope_fr_off_ + (size_t)j] =
            1.0f / std::pow(cfg_.rope_freq_base, (float)(2 * j) / (float)hd);
    }

    if (gguf.has("v.token_embd.img_break")) {
        if (!gguf.read_tensor_f32("v.token_embd.img_break", img_break_, err)) {
            unload_locked();
            return false;
        }
    }
    has_img_break_ = (!img_break_.empty() && (int)img_break_.size() == P);

    // Plan contiguous raw host buffer for all matrix weights (no float/bf16 copy in RAM).
    struct PendingWeight {
        std::string name;
        RawWeight* dst = nullptr;
    };
    std::vector<PendingWeight> pending;
    pending.reserve((size_t)cfg_.block_count * 7u + 4u);
    size_t total_raw = 0;

    auto plan_weight = [&](const std::string& name, int out_d, int in_d, RawWeight& w) -> bool {
        const GgufTensorInfo* ti = gguf.find(name);
        if (!ti) {
            err = "missing GGUF tensor: " + name;
            return false;
        }
        int64_t total = 1;
        for (int64_t d : ti->dims) {
            if (d <= 0 || total > INT64_MAX / d) {
                err = "mmproj weight dims overflow for " + name;
                return false;
            }
            total *= d;
        }
        const int64_t expected = (int64_t)out_d * (int64_t)in_d;
        if (total != expected || ti->nbytes == 0) {
            err = "mmproj linear dim mismatch for " + name;
            return false;
        }
        if (ti->qtype == NcQuantType::Q8_0) {
            if ((total % 32) != 0 || ti->nbytes != (uint64_t)(total / 32) * 34ULL) {
                err = "mmproj invalid Q8_0 byte size for " + name;
                return false;
            }
        } else if (ti->qtype == NcQuantType::F16) {
            if (ti->nbytes != (uint64_t)total * 2ULL) {
                err = "mmproj invalid F16 byte size for " + name;
                return false;
            }
        } else if (ti->qtype == NcQuantType::F32) {
            if (ti->nbytes != (uint64_t)total * 4ULL) {
                err = "mmproj invalid F32 byte size for " + name;
                return false;
            }
        } else {
            const int64_t rk = ti->dims.empty() ? total : ti->dims[0];
            if (nc_qtype_row_bytes(ti->qtype, rk) == 0) {
                err = "unsupported GGUF weight type for " + name;
                return false;
            }
        }
        w.qtype = ti->qtype;
        w.offset = total_raw;
        w.nbytes = (size_t)ti->nbytes;
        w.out_d = out_d;
        w.in_d = in_d;
        w.row_k = ti->dims.empty() ? total : ti->dims[0];
        total_raw = align_up_256(total_raw + w.nbytes);
        max_w_elems_ = std::max(max_w_elems_, (size_t)expected);
        if (w.qtype == NcQuantType::Q8_0 || w.qtype == NcQuantType::F16) {
            max_quant_raw_bytes_ = std::max(max_quant_raw_bytes_, w.nbytes);
        }
        pending.push_back({name, &w});
        return true;
    };

    if (!plan_weight("v.patch_embd.weight", H, 3 * ps * ps, w_patch_embd_)) { unload_locked(); return false; }
    for (int i = 0; i < cfg_.block_count; ++i) {
        const std::string p = "v.blk." + std::to_string(i);
        BlockWeights& bw = blocks_[(size_t)i];
        if (!plan_weight(p + ".attn_q.weight", H, H, bw.wq) ||
            !plan_weight(p + ".attn_k.weight", H, H, bw.wk) ||
            !plan_weight(p + ".attn_v.weight", H, H, bw.wv) ||
            !plan_weight(p + ".attn_out.weight", H, H, bw.wo) ||
            !plan_weight(p + ".ffn_gate.weight", F, H, bw.w_gate) ||
            !plan_weight(p + ".ffn_up.weight", F, H, bw.w_up) ||
            !plan_weight(p + ".ffn_down.weight", H, F, bw.w_down)) {
            unload_locked();
            return false;
        }
    }
    if (!plan_weight("mm.patch_merger.weight", H, sm * sm * H, w_patch_merger_) ||
        !plan_weight("mm.1.weight", P, H, w_mm1_) ||
        !plan_weight("mm.2.weight", P, P, w_mm2_)) {
        unload_locked();
        return false;
    }

    // Allocate pinned host RAM if possible, otherwise fall back to normal host RAM.
    host_weights_bytes_ = total_raw;
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    void* pinned = nullptr;
    if (cudaSetDevice(cuda_dev_) == cudaSuccess &&
        cudaHostAlloc(&pinned, host_weights_bytes_, cudaHostAllocDefault) == cudaSuccess &&
        pinned != nullptr) {
        host_weights_ = static_cast<uint8_t*>(pinned);
        host_weights_pinned_ = true;
    } else {
        (void)cudaGetLastError();
        host_weights_ = static_cast<uint8_t*>(std::malloc(host_weights_bytes_));
        host_weights_pinned_ = false;
        if (!host_weights_) {
            if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
            (void)cudaGetLastError();
            err = "mmproj host weight allocation failed (" + std::to_string(host_weights_bytes_) + " bytes)";
            unload_locked();
            return false;
        }
    }
    if (have_prev && prev_dev != cuda_dev_) (void)cudaSetDevice(prev_dev);
    (void)cudaGetLastError();

    for (const auto& pw : pending) {
        if (!gguf.read_tensor(pw.name, host_weights_ + pw.dst->offset, pw.dst->nbytes, err)) {
            unload_locked();
            return false;
        }
    }

    loaded_.store(true, std::memory_order_release);
    return true;
}

bool NcMmprojEncoder::probe_image_bytes(const uint8_t* raw, size_t raw_len, int& out_tokens,
                                        std::string& err) const {
    out_tokens = 0;
    if (!loaded_.load(std::memory_order_acquire)) { err = "mmproj encoder not loaded"; return false; }
    if (!raw || raw_len == 0) { err = "empty image bytes"; return false; }
    if (raw_len > (size_t)INT_MAX) { err = "image payload too large"; return false; }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(raw, (int)raw_len, &w, &h, &comp)) {
        err = "failed to decode image header";
        return false;
    }
    if (!nc_normalize_probed_image_size(raw, raw_len, w, h, err)) {
        return false;
    }
    const NcVisionGridSpec grid = nc_vision_grid_for_size(
        w, h, cfg_.image_size, cfg_.patch_size, cfg_.spatial_merge_size, has_img_break_);
    if (grid.n_tokens <= 0) {
        err = "invalid image dimensions";
        return false;
    }
    out_tokens = grid.n_tokens;
    return true;
}

bool NcMmprojEncoder::encode_image_bytes(const uint8_t* raw, size_t raw_len, std::vector<uint16_t>& out_bf16,
                                         int& out_tokens, std::string& err, bool* out_bad_input) const {
    if (out_bad_input) *out_bad_input = false;
    if (!raw || raw_len == 0) {
        if (out_bad_input) *out_bad_input = true;
        err = "empty image bytes";
        return false;
    }
    if (raw_len > (size_t)INT_MAX) {
        if (out_bad_input) *out_bad_input = true;
        err = "image payload too large";
        return false;
    }
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load_from_memory(raw, (int)raw_len, &w, &h, &ch, 3);
    if (!rgb) {
        if (out_bad_input) *out_bad_input = true;
        err = "failed to decode image bytes";
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
    stbi_image_free(rgb);
    return ok;
}

bool NcMmprojEncoder::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                        int& out_tokens, std::string& err) const {
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!rgb) {
        err = "failed to decode image file: " + path;
        return false;
    }
    bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
    stbi_image_free(rgb);
    return ok;
}

bool NcMmprojEncoder::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                       int& out_tokens, std::string& err) const {
    if (url.rfind("data:image/", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
        std::vector<uint8_t> raw = nc_decode_base64(url.data() + comma + 1, url.size() - comma - 1);
        return encode_image_bytes(raw.data(), raw.size(), out_bf16, out_tokens, err);
    }
    err = "image_url over HTTP must use a data:image/...;base64,... URI";
    return false;
}

bool NcMmprojEncoder::encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                                 std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
    std::lock_guard<std::mutex> gpu_lk(gpu_mu_);
    if (!loaded_.load(std::memory_order_acquire)) { err = "mmproj encoder not loaded"; return false; }
    if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

    const auto t_start = std::chrono::steady_clock::now();

    // Pixtral bicubic image preparation (a = -0.75, half-pixel centers, clamp edge rule, no clipping),
    // computed as a separable two-pass float filter.
    const NcVisionGridSpec grid = nc_vision_grid_for_size(
        src_w, src_h, cfg_.image_size, cfg_.patch_size, cfg_.spatial_merge_size, has_img_break_);
    if (grid.dst_w <= 0 || grid.dst_h <= 0 || grid.n_tokens <= 0) {
        err = "invalid vision grid dimensions";
        return false;
    }
    const int dst_w = grid.dst_w;
    const int dst_h = grid.dst_h;
    struct Tap { int p[4]; float w[4]; };
    auto taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0);
            const float y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
            w[2] = ((A + 2.0f) * y - (A + 3.0f)) * y * y + 1.0f;
            w[3] = 1.0f - w[0] - w[1] - w[2];
        }
        return t;
    };
    const auto TX = taps(src_w, dst_w);
    const auto TY = taps(src_h, dst_h);

    // Pass 1: horizontal resample [src_h, src_w, 3] -> [src_h, dst_w, 3].
    std::vector<float> tmp_h((size_t)src_h * (size_t)dst_w * 3u);
    for (int sy = 0; sy < src_h; ++sy) {
        const uint8_t* srow = rgb + (size_t)sy * (size_t)src_w * 3u;
        float* drow = tmp_h.data() + (size_t)sy * (size_t)dst_w * 3u;
        for (int x = 0; x < dst_w; ++x) {
            const Tap& tx = TX[(size_t)x];
            const uint8_t* p0 = srow + (size_t)tx.p[0] * 3u;
            const uint8_t* p1 = srow + (size_t)tx.p[1] * 3u;
            const uint8_t* p2 = srow + (size_t)tx.p[2] * 3u;
            const uint8_t* p3 = srow + (size_t)tx.p[3] * 3u;
            const float w0 = tx.w[0], w1 = tx.w[1], w2 = tx.w[2], w3 = tx.w[3];
            float* out_px = drow + (size_t)x * 3u;
            out_px[0] = (float)p0[0] * w0 + (float)p1[0] * w1 + (float)p2[0] * w2 + (float)p3[0] * w3;
            out_px[1] = (float)p0[1] * w0 + (float)p1[1] * w1 + (float)p2[1] * w2 + (float)p3[1] * w3;
            out_px[2] = (float)p0[2] * w0 + (float)p1[2] * w1 + (float)p2[2] * w2 + (float)p3[2] * w3;
        }
    }

    // Pass 2: vertical resample + normalize + CHW transpose [3, dst_h, dst_w].
    std::vector<float> img((size_t)3u * (size_t)dst_h * (size_t)dst_w);
    const size_t plane = (size_t)dst_h * (size_t)dst_w;
    const float m0 = cfg_.image_mean[0], m1 = cfg_.image_mean[1], m2 = cfg_.image_mean[2];
    const float s0 = cfg_.image_std[0],  s1 = cfg_.image_std[1],  s2 = cfg_.image_std[2];
    for (int y = 0; y < dst_h; ++y) {
        const Tap& ty = TY[(size_t)y];
        const float* r0 = tmp_h.data() + (size_t)ty.p[0] * (size_t)dst_w * 3u;
        const float* r1 = tmp_h.data() + (size_t)ty.p[1] * (size_t)dst_w * 3u;
        const float* r2 = tmp_h.data() + (size_t)ty.p[2] * (size_t)dst_w * 3u;
        const float* r3 = tmp_h.data() + (size_t)ty.p[3] * (size_t)dst_w * 3u;
        const float w0 = ty.w[0], w1 = ty.w[1], w2 = ty.w[2], w3 = ty.w[3];
        float* o0 = img.data() + (size_t)y * (size_t)dst_w;
        float* o1 = o0 + plane;
        float* o2 = o1 + plane;
        for (int x = 0; x < dst_w; ++x) {
            const size_t x3 = (size_t)x * 3u;
            const float v0 = r0[x3 + 0] * w0 + r1[x3 + 0] * w1 + r2[x3 + 0] * w2 + r3[x3 + 0] * w3;
            const float v1 = r0[x3 + 1] * w0 + r1[x3 + 1] * w1 + r2[x3 + 1] * w2 + r3[x3 + 1] * w3;
            const float v2 = r0[x3 + 2] * w0 + r1[x3 + 2] * w1 + r2[x3 + 2] * w2 + r3[x3 + 2] * w3;
            o0[x] = (v0 / 255.0f - m0) / s0;
            o1[x] = (v1 / 255.0f - m1) / s1;
            o2[x] = (v2 / 255.0f - m2) / s2;
        }
    }
    tmp_h.clear();
    tmp_h.shrink_to_fit();

    const int ps = cfg_.patch_size;
    const int nh = grid.nh;
    const int nw = grid.nw;
    const int N = nh * nw;
    const int H = cfg_.hidden_size;
    const int F = cfg_.ffn_size;
    const int P = cfg_.projection_dim;
    const int n_heads = cfg_.head_count;
    const int hd = H / n_heads;
    const int sm = cfg_.spatial_merge_size;
    const int mh = grid.mh;
    const int mw = grid.mw;
    const int M = mh * mw;
    const int patch_elems = 3 * ps * ps;
    const int merge_in_dim = sm * sm * H;

    auto chk_cuda = [&](cudaError_t ce, const char* what) -> bool {
        if (ce == cudaSuccess) return true;
        (void)cudaGetLastError();
        err = std::string("mmproj ") + what + ": " + cudaGetErrorString(ce);
        return false;
    };
    auto chk_cublas = [&](cublasStatus_t st, const char* what) -> bool {
        if (st == CUBLAS_STATUS_SUCCESS) return true;
        err = std::string("mmproj ") + what + " failed (status=" + std::to_string((int)st) + ")";
        return false;
    };

    if (!chk_cuda(cudaSetDevice(cuda_dev_), "cudaSetDevice")) return false;

    std::vector<float> p2;
    GpuWorkspace ws;
    if (!chk_cuda(cudaStreamCreateWithFlags(&ws.mm_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(mm)") ||
        !chk_cuda(cudaStreamCreateWithFlags(&ws.copy_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(copy)") ||
        !chk_cublas(cublasCreate(&ws.cublas), "cublasCreate") ||
        !chk_cublas(cublasSetStream(ws.cublas, ws.mm_stream), "cublasSetStream")) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!chk_cuda(cudaEventCreateWithFlags(&ws.ev_copy_done[i], cudaEventDisableTiming), "cudaEventCreate(copy)") ||
            !chk_cuda(cudaEventCreateWithFlags(&ws.ev_dequant_done[i], cudaEventDisableTiming), "cudaEventCreate(dq)")) {
            return false;
        }
    }

    const size_t buf1_elems = std::max<size_t>({
        (size_t)N * (size_t)F,
        (size_t)3u * (size_t)N * (size_t)H,
        (size_t)N * (size_t)patch_elems,
        (size_t)M * (size_t)merge_in_dim,
        (size_t)M * (size_t)P
    });
    const size_t buf2_elems = std::max<size_t>({
        (size_t)N * (size_t)F,
        (size_t)N * (size_t)patch_elems,
        (size_t)M * (size_t)H,
        (size_t)M * (size_t)P
    });
    // Cap score scratch at 16M floats (64 MB) and at most 4 heads * N * N floats so peak VRAM stays
    // below the old N*N + 151 MB weight layout at both small and large resolutions.
    const size_t scores_cap_elems = std::max<size_t>(
        (size_t)N,
        std::min<size_t>((size_t)N * (size_t)N * (size_t)std::min(n_heads, 4), (size_t)16u * 1024u * 1024u));

    bool alloc_ok =
        cudaMalloc(&ws.d_w, max_w_elems_ * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_norms, norms_buf_.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_x, (size_t)N * (size_t)H * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_xn, (size_t)N * (size_t)H * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_buf1, buf1_elems * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_buf2, buf2_elems * sizeof(float)) == cudaSuccess &&
        cudaMalloc(&ws.d_scores, scores_cap_elems * sizeof(float)) == cudaSuccess;
    if (alloc_ok && max_quant_raw_bytes_ > 0) {
        alloc_ok = cudaMalloc(&ws.d_raw[0], max_quant_raw_bytes_) == cudaSuccess &&
                   cudaMalloc(&ws.d_raw[1], max_quant_raw_bytes_) == cudaSuccess;
    }
    if (!alloc_ok) {
        (void)cudaGetLastError();
        err = "mmproj temporary CUDA alloc failed";
        return false;
    }

    auto is_gpu_dequant = [](NcQuantType qt) -> bool {
        return qt == NcQuantType::Q8_0 || qt == NcQuantType::F16;
    };

    const RawWeight* prefetched_w = nullptr;
    int prefetched_slot = 0;
    int next_slot = 0;

    auto prefetch_weight = [&](const RawWeight& w) -> bool {
        if (!is_gpu_dequant(w.qtype)) return true;
        const int slot = next_slot;
        next_slot ^= 1;
        if (!chk_cuda(cudaStreamWaitEvent(ws.copy_stream, ws.ev_dequant_done[slot], 0), "copy wait dequant") ||
            !chk_cuda(cudaMemcpyAsync(ws.d_raw[slot], host_weights_ + w.offset, w.nbytes,
                                      cudaMemcpyHostToDevice, ws.copy_stream), "H2D raw weight") ||
            !chk_cuda(cudaEventRecord(ws.ev_copy_done[slot], ws.copy_stream), "record copy_done")) {
            return false;
        }
        prefetched_w = &w;
        prefetched_slot = slot;
        return true;
    };

    auto gpu_linear = [&](const RawWeight& w, const float* d_in, int rows, int in_d, int out_d,
                          float* d_out, const RawWeight* next_w) -> bool {
        if (w.out_d != out_d || w.in_d != in_d) {
            err = "mmproj linear dim mismatch";
            return false;
        }
        const size_t n_elems = (size_t)out_d * (size_t)in_d;
        if (is_gpu_dequant(w.qtype)) {
            if (prefetched_w != &w) {
                if (!prefetch_weight(w)) return false;
            }
            const int slot = prefetched_slot;
            prefetched_w = nullptr;
            if (!chk_cuda(cudaStreamWaitEvent(ws.mm_stream, ws.ev_copy_done[slot], 0), "mm wait copy_done")) {
                return false;
            }
            if (w.qtype == NcQuantType::Q8_0) {
                k_dequant_q8_0_f32<<<grid_for(n_elems), 256, 0, ws.mm_stream>>>(ws.d_raw[slot], ws.d_w, n_elems);
            } else {
                k_dequant_f16_f32<<<grid_for(n_elems), 256, 0, ws.mm_stream>>>(
                    reinterpret_cast<const uint16_t*>(ws.d_raw[slot]), ws.d_w, n_elems);
            }
            if (!chk_cuda(cudaGetLastError(), "dequant kernel launch") ||
                !chk_cuda(cudaEventRecord(ws.ev_dequant_done[slot], ws.mm_stream), "record dequant_done")) {
                return false;
            }
        } else if (w.qtype == NcQuantType::F32) {
            if (!chk_cuda(cudaMemcpyAsync(ws.d_w, host_weights_ + w.offset, w.nbytes,
                                          cudaMemcpyHostToDevice, ws.mm_stream), "H2D F32 weight")) {
                return false;
            }
        } else {
            // Fallback CPU dequantization for uncommon quant types.
            std::vector<float> tmp_w(n_elems);
            const int64_t K = w.row_k;
            const int64_t n_rows = (K > 0) ? ((int64_t)n_elems / K) : 1;
            const size_t rb = nc_qtype_row_bytes(w.qtype, K);
            if (rb == 0) {
                err = "unsupported GGUF weight type in encode";
                return false;
            }
            const uint8_t* src = host_weights_ + w.offset;
            for (int64_t r = 0; r < n_rows; ++r) {
                if (!nc_dq::dequant_row_f32(w.qtype, src + (size_t)r * rb, tmp_w.data() + (size_t)r * (size_t)K, K)) {
                    err = "failed CPU fallback dequant_row_f32";
                    return false;
                }
            }
            if (!chk_cuda(cudaMemcpyAsync(ws.d_w, tmp_w.data(), n_elems * sizeof(float),
                                          cudaMemcpyHostToDevice, ws.mm_stream), "H2D fallback weight") ||
                !chk_cuda(cudaStreamSynchronize(ws.mm_stream), "sync fallback weight")) {
                return false;
            }
        }

        // Start uploading next weight on copy_stream while GEMM executes on mm_stream.
        if (next_w && !prefetch_weight(*next_w)) return false;

        // Split large GEMMs along rows to keep each kernel launch under ~12 ms on sm_75.
        const double flops_per_row = 2.0 * (double)out_d * (double)in_d;
        const int max_rows = std::max(1, (int)std::min((double)rows, 128.0e9 / std::max(1.0, flops_per_row)));
        const float one = 1.0f, zero = 0.0f;
        for (int r0 = 0; r0 < rows; r0 += max_rows) {
            const int cur_rows = std::min(max_rows, rows - r0);
            if (!chk_cublas(cublasGemmEx(ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                         out_d, cur_rows, in_d, &one,
                                         ws.d_w, CUDA_R_32F, in_d,
                                         d_in + (size_t)r0 * (size_t)in_d, CUDA_R_32F, in_d, &zero,
                                         d_out + (size_t)r0 * (size_t)out_d, CUDA_R_32F, out_d,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                            "cublasGemmEx(F32)")) {
                return false;
            }
        }
        return true;
    };

    // Upload all norms + RoPE frequencies and preprocessed image; prefetch patch embedding weights.
    if (!chk_cuda(cudaMemcpyAsync(ws.d_norms, norms_buf_.data(), norms_buf_.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ws.mm_stream), "H2D norms") ||
        !chk_cuda(cudaMemcpyAsync(ws.d_buf1, img.data(), img.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ws.mm_stream), "H2D image")) {
        return false;
    }
    if (!prefetch_weight(w_patch_embd_)) return false;

    // Patch embedding + pre-norm on GPU.
    k_im2col_f32<<<(unsigned)N, 128, 0, ws.mm_stream>>>(ws.d_buf1, dst_h, dst_w, nw, ps, ws.d_buf2);
    if (!chk_cuda(cudaGetLastError(), "k_im2col_f32 launch")) return false;
    if (!gpu_linear(w_patch_embd_, ws.d_buf2, N, patch_elems, H, ws.d_xn, &blocks_[0].wq)) return false;
    k_rmsnorm_f32<<<(unsigned)N, 256, 0, ws.mm_stream>>>(
        ws.d_xn, ws.d_norms + pre_ln_off_, H, cfg_.norm_eps, ws.d_x);
    if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(pre_ln) launch")) return false;

    // Attention tiling geometry for d_scores.
    int attn_hc = 1;
    int attn_q_chunk = N;
    if ((size_t)N * (size_t)N <= scores_cap_elems) {
        attn_q_chunk = N;
        attn_hc = (int)std::min<size_t>((size_t)n_heads, scores_cap_elems / ((size_t)N * (size_t)N));
        if (attn_hc < 1) attn_hc = 1;
    } else {
        attn_hc = 1;
        attn_q_chunk = (int)std::max<size_t>(1u, scores_cap_elems / (size_t)N);
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
    const float one = 1.0f, zero = 0.0f;
    const float* d_fr = ws.d_norms + rope_fr_off_;
    const unsigned g_nh = grid_for((size_t)N * (size_t)H);
    const unsigned g_nf = grid_for((size_t)N * (size_t)F);
    const unsigned g_rope = grid_for((size_t)N * (size_t)n_heads * (size_t)(hd / 2));

    float* d_q = ws.d_buf1;
    float* d_k = ws.d_buf1 + (size_t)N * (size_t)H;
    float* d_v = ws.d_buf1 + (size_t)2u * (size_t)N * (size_t)H;

    for (int bi = 0; bi < cfg_.block_count; ++bi) {
        const BlockWeights& bw = blocks_[(size_t)bi];

        k_rmsnorm_f32<<<(unsigned)N, 256, 0, ws.mm_stream>>>(
            ws.d_x, ws.d_norms + bw.ln1_off, H, cfg_.norm_eps, ws.d_xn);
        if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(ln1) launch")) return false;

        if (!gpu_linear(bw.wq, ws.d_xn, N, H, H, d_q, &bw.wk) ||
            !gpu_linear(bw.wk, ws.d_xn, N, H, H, d_k, &bw.wv) ||
            !gpu_linear(bw.wv, ws.d_xn, N, H, H, d_v, &bw.wo)) {
            return false;
        }

        k_rope_2d_f32<<<g_rope, 256, 0, ws.mm_stream>>>(d_q, N, nw, n_heads, hd, d_fr);
        k_rope_2d_f32<<<g_rope, 256, 0, ws.mm_stream>>>(d_k, N, nw, n_heads, hd, d_fr);
        if (!chk_cuda(cudaGetLastError(), "k_rope_2d_f32 launch")) return false;

        // Reuse d_xn as attention output buffer d_ao [N, H].
        float* d_ao = ws.d_xn;
        for (int h0 = 0; h0 < n_heads; h0 += attn_hc) {
            const int h_cur = std::min(attn_hc, n_heads - h0);
            for (int r0 = 0; r0 < N; r0 += attn_q_chunk) {
                const int nr = std::min(attn_q_chunk, N - r0);
                const long long s_stride = (long long)((size_t)nr * (size_t)N);
                if (!chk_cublas(cublasGemmStridedBatchedEx(
                                    ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    N, nr, hd, &one,
                                    d_k + (size_t)h0 * (size_t)hd, CUDA_R_32F, H, (long long)hd,
                                    d_q + (size_t)r0 * (size_t)H + (size_t)h0 * (size_t)hd, CUDA_R_32F, H, (long long)hd,
                                    &zero,
                                    ws.d_scores, CUDA_R_32F, N, s_stride,
                                    h_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                "attention QK cublasGemmStridedBatchedEx")) {
                    return false;
                }
                k_softmax_rows_f32<<<(unsigned)(h_cur * nr), 256, 0, ws.mm_stream>>>(ws.d_scores, N, inv_sqrt_d);
                if (!chk_cuda(cudaGetLastError(), "k_softmax_rows_f32 launch")) return false;
                if (!chk_cublas(cublasGemmStridedBatchedEx(
                                    ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    hd, nr, N, &one,
                                    d_v + (size_t)h0 * (size_t)hd, CUDA_R_32F, H, (long long)hd,
                                    ws.d_scores, CUDA_R_32F, N, s_stride,
                                    &zero,
                                    d_ao + (size_t)r0 * (size_t)H + (size_t)h0 * (size_t)hd, CUDA_R_32F, H, (long long)hd,
                                    h_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                "attention PV cublasGemmStridedBatchedEx")) {
                    return false;
                }
            }
        }

        // Output projection into d_q (dead after attention) + residual add.
        if (!gpu_linear(bw.wo, d_ao, N, H, H, d_q, &bw.w_gate)) return false;
        k_add_inplace_f32<<<g_nh, 256, 0, ws.mm_stream>>>(ws.d_x, d_q, (size_t)N * (size_t)H);
        if (!chk_cuda(cudaGetLastError(), "k_add_inplace_f32(attn) launch")) return false;

        // FFN block: ln2 -> gate & up -> SwiGLU -> down -> residual add.
        k_rmsnorm_f32<<<(unsigned)N, 256, 0, ws.mm_stream>>>(
            ws.d_x, ws.d_norms + bw.ln2_off, H, cfg_.norm_eps, ws.d_xn);
        if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(ln2) launch")) return false;

        if (!gpu_linear(bw.w_gate, ws.d_xn, N, H, F, ws.d_buf1, &bw.w_up) ||
            !gpu_linear(bw.w_up, ws.d_xn, N, H, F, ws.d_buf2, &bw.w_down)) {
            return false;
        }
        k_swiglu_inplace_f32<<<g_nf, 256, 0, ws.mm_stream>>>(ws.d_buf1, ws.d_buf2, (size_t)N * (size_t)F);
        if (!chk_cuda(cudaGetLastError(), "k_swiglu_inplace_f32 launch")) return false;

        const RawWeight* next_w = (bi + 1 < cfg_.block_count) ? &blocks_[(size_t)(bi + 1)].wq : &w_patch_merger_;
        if (!gpu_linear(bw.w_down, ws.d_buf1, N, F, H, ws.d_xn, next_w)) return false;
        k_add_inplace_f32<<<g_nh, 256, 0, ws.mm_stream>>>(ws.d_x, ws.d_xn, (size_t)N * (size_t)H);
        if (!chk_cuda(cudaGetLastError(), "k_add_inplace_f32(ffn) launch")) return false;
    }

    // Projector: mm.input_norm -> spatial unfold -> patch_merger -> mm.1 -> GELU(erf) -> mm.2.
    k_rmsnorm_f32<<<(unsigned)N, 256, 0, ws.mm_stream>>>(
        ws.d_x, ws.d_norms + mm_in_norm_off_, H, cfg_.norm_eps, ws.d_xn);
    if (!chk_cuda(cudaGetLastError(), "k_rmsnorm_f32(mm_in) launch")) return false;

    k_unfold_f32<<<(unsigned)M, 256, 0, ws.mm_stream>>>(ws.d_xn, nw, mw, sm, H, ws.d_buf1);
    if (!chk_cuda(cudaGetLastError(), "k_unfold_f32 launch")) return false;

    if (!gpu_linear(w_patch_merger_, ws.d_buf1, M, merge_in_dim, H, ws.d_buf2, &w_mm1_) ||
        !gpu_linear(w_mm1_, ws.d_buf2, M, H, P, ws.d_buf1, &w_mm2_)) {
        return false;
    }

    k_gelu_erf_inplace_f32<<<grid_for((size_t)M * (size_t)P), 256, 0, ws.mm_stream>>>(
        ws.d_buf1, (size_t)M * (size_t)P);
    if (!chk_cuda(cudaGetLastError(), "k_gelu_erf_inplace_f32 launch")) return false;

    if (!gpu_linear(w_mm2_, ws.d_buf1, M, P, P, ws.d_buf2, nullptr)) return false;

    p2.resize((size_t)M * (size_t)P);
    if (!chk_cuda(cudaMemcpyAsync(p2.data(), ws.d_buf2, p2.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ws.mm_stream), "D2H p2") ||
        !chk_cuda(cudaStreamSynchronize(ws.mm_stream), "final cudaStreamSynchronize(mm)") ||
        !chk_cuda(cudaStreamSynchronize(ws.copy_stream), "final cudaStreamSynchronize(copy)")) {
        out_bf16.clear();
        out_tokens = 0;
        return false;
    }

    auto is_finite_f32 = [](float v) -> bool {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return (u & 0x7F800000u) != 0x7F800000u;
    };
    double sum2 = 0.0;
    int nonfinite = 0;
    for (float v_i : p2) {
        if (!is_finite_f32(v_i)) nonfinite++;
        else sum2 += (double)v_i * v_i;
    }
    if (has_img_break_) {
        for (float v_i : img_break_) {
            if (!is_finite_f32(v_i)) nonfinite++;
        }
    }
    if (nonfinite > 0) {
        out_bf16.clear();
        out_tokens = 0;
        err = "mmproj encode produced non-finite values (" + std::to_string(nonfinite) + ")";
        return false;
    }

    out_tokens = grid.n_tokens;
    out_bf16.resize((size_t)out_tokens * (size_t)P);
    size_t wpos = 0;
    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const float* src = p2.data() + (size_t)(my * mw + mx) * (size_t)P;
            for (int d = 0; d < P; ++d) {
                out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
            }
        }
        if (has_img_break_ && my + 1 < mh) {
            for (int d = 0; d < P; ++d) {
                out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
            }
        }
    }

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=0) in %.2fs\n",
                 dst_w, dst_h, nw, nh, out_tokens,
                 std::sqrt(sum2 / std::max<size_t>(1u, p2.size())), elapsed_s);
    return true;
}

}  // namespace strata::nemochonk
