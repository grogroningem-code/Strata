// engine/src/nemochonk/nc_tq_kernels.cu - CUDA DP4A TQ2_T (GGUF type 144) + Prism Hadamard-128
// batched (decode) and grouped (prefill) MoE expert kernels for Mistral 5 NemoChonk (sm_75+).
#include "nc_tq_kernels.cuh"
#include "nc_tq_device.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::nemochonk {

namespace {

// ============================================================================
// 4. Grouped (Prefill / Multi-token) TQ2_T MoE Kernels
//    Decodes each TQ2_T weight block once across up to 8 tokens per expert group.
// ============================================================================
template <int KB>
__global__ void __launch_bounds__(256, 3)
k_tq_moe_w1_grouped(const uint8_t* __restrict__ latent_img,
                    const GpuExpertGroup* __restrict__ groups,
                    const int32_t* __restrict__ group_tok_ids,
                    int n_groups,
                    uint8_t* __restrict__ inter_act_img,
                    int L, int I,
                    size_t l_cs,
                    size_t i_cs, size_t i_dsz,
                    float clamp_scale,
                    bool had_w2,
                    const float* __restrict__ had_w2_signs) {
    const int row_base = blockIdx.x * 128;
    if (row_base >= I) return;
    if (gridDim.y == (unsigned)n_groups && groups[blockIdx.y].count <= 0) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ uint4 s_xb_u4[512];   // 8 KiB activation cache (8 * 960 B for Nano L=768)
    __shared__ float s_rel[8][128];  // 4 KiB intermediate tile

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb = (size_t)(L >> 7) * BLK_BYTES;
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if (grp.count <= 0) continue;

        for (int off = 0; off < grp.count; off += 8) {
            const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
            if (nc == 1) {
                // Fast 1-token path: skip s_xb_u4 staging + barrier, run R=2 (enables L=768 packed tail).
                const int tok = (group_tok_ids != nullptr)
                    ? __ldg(group_tok_ids + grp.tok_offset + off)
                    : (grp.tok_offset + off);
                const uint8_t* xc = latent_img + (size_t)tok * l_cs;
                #pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int local_r0 = ri * 16 + warp_id * 2;
                    const int r0 = row_base + local_r0;
                    const int r1 = r0 + 1;
                    const uint8_t* wr[2] = {
                        grp.w1_packed + (size_t)((r0 < I) ? r0 : (I - 1)) * rb,
                        grp.w1_packed + (size_t)((r1 < I) ? r1 : (I - 1)) * rb
                    };
                    float acc[2][1] = {{0.0f}, {0.0f}};
                    warp_dot_tq<KB, 1, 2, false>(wr, L, s_lut, xc, l_cs, 1, lane, acc);
                    const float s0 = tq_warp_sum(acc[0][0]);
                    const float s1 = tq_warp_sum(acc[1][0]);
                    if (lane == 0) {
                        s_rel[0][local_r0 + 0] = (r0 < I) ? tq_clamped_relu2(s0, clamp_scale) : 0.0f;
                        s_rel[0][local_r0 + 1] = (r1 < I) ? tq_clamped_relu2(s1, clamp_scale) : 0.0f;
                    }
                }
            } else {
                const size_t tot_bytes = (size_t)nc * l_cs;
                const bool use_smem = (tot_bytes <= 8192u) && ((l_cs & 15u) == 0u);
                const uint8_t* xb_g = nullptr;
                if (use_smem) {
                    if (group_tok_ids != nullptr) {
                        const int row_u4 = (int)(l_cs >> 4);
                        const int n_u4 = nc * row_u4;
                        for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                            const int j = idx / row_u4;
                            const int u = idx - j * row_u4;
                            const int tok = __ldg(group_tok_ids + grp.tok_offset + off + j);
                            const uint4* src_u4 = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * l_cs);
                            s_xb_u4[idx] = __ldg(src_u4 + u);
                        }
                    } else {
                        xb_g = latent_img + (size_t)(grp.tok_offset + off) * l_cs;
                        const int n_u4 = (int)(tot_bytes >> 4);
                        const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
                        for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                            s_xb_u4[idx] = __ldg(src_u4 + idx);
                        }
                    }
                    __syncthreads();
                } else {
                    xb_g = latent_img + (size_t)(grp.tok_offset + off) * l_cs;
                }

                #pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    const int local_r = ri * 8 + warp_id;
                    const int row = row_base + local_r;
                    if (row < I) {
                        const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                        if (use_smem) warp_dot_tq<KB, 8, 1, true>(wr, L, s_lut, s_xb, l_cs, nc, lane, acc);
                        else          warp_dot_tq<KB, 8, 1, false>(wr, L, s_lut, xb_g, l_cs, nc, lane, acc);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < nc) {
                                const float s = tq_warp_sum(acc[0][j]);
                                if (lane == 0) s_rel[j][local_r] = tq_clamped_relu2(s, clamp_scale);
                            }
                        }
                    } else if (lane == 0) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < nc) s_rel[j][local_r] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            if (warp_id < nc) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = s_rel[warp_id][(k << 5) + lane];
                if (had_w2) {
                    if (had_w2_signs != nullptr) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
                        }
                    }
                    tq_fwht128_warp(v, lane);
                }
                const int task = grp.tok_offset + off + warp_id;
                uint8_t* dst = inter_act_img + (size_t)task * i_cs;
                const int qblk0 = row_base >> 5;
                if (had_w2) {
                    tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int KB, int NC>
__device__ __forceinline__ void tq_w2_tiled_chunk(const uint8_t* xb_g, const uint8_t* row_base_ptr,
                                                  uint8_t* s_tile, const uint16_t* __restrict__ s_lut,
                                                  const int32_t* __restrict__ group_tok_ids,
                                                  const float* __restrict__ group_weights,
                                                  float* __restrict__ latent_accum,
                                                  int tok_base, int nc, int row, int L, int I,
                                                  size_t i_cs, int lane) {
    float acc[1][NC];
    #pragma unroll
    for (int j = 0; j < NC; ++j) acc[0][j] = 0.0f;

    for (int k0 = 0; k0 < I; k0 += 1024) {
        const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
        const int q_u4 = k_tile >> 4;
        const int d_f  = k_tile >> 5;
        constexpr size_t tile_cs = 1152u;

        const int tot_q_u4 = nc * q_u4;
        for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
            const int j = idx / q_u4;
            const int u = idx - j * q_u4;
            const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * i_cs + k0);
            reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
        }
        const int tot_df = nc * d_f;
        for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
            const int j = idx / d_f;
            const int f = idx - j * d_f;
            const uint8_t* xc = xb_g + (size_t)j * i_cs;
            const int blk_off = (k0 >> 5) + f;
            reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
        }
        __syncthreads();

        if (row < L) {
            constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
            const uint8_t* wr[1] = { row_base_ptr + (size_t)(k0 >> 7) * BLK_BYTES };
            warp_dot_tq<KB, NC, 1, true>(wr, k_tile, s_lut, s_tile, tile_cs, nc, lane, acc);
        }
        __syncthreads();
    }

    if (row < L) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const float s = tq_warp_sum(acc[0][j]);
                if (lane == 0) {
                    const int idx = tok_base + j;
                    atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                }
            }
        }
    }
}

template <int KB>
__global__ void __launch_bounds__(256, 3)
k_tq_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                    const GpuExpertGroup* __restrict__ groups,
                    int n_groups,
                    const int32_t* __restrict__ group_tok_ids,
                    const float* __restrict__ group_weights,
                    float* __restrict__ latent_accum,
                    int L, int I,
                    size_t i_cs) {
    const int block_row0 = blockIdx.x * 8;
    if (block_row0 >= L) return;
    if (gridDim.y == (unsigned)n_groups && groups[blockIdx.y].count <= 0) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    // 9 KiB tiled smem: 8 tokens x (1024 B int8 q + 128 B float d) = 8 * 1152 B = 9216 B = 576 uint4
    __shared__ uint4 s_tile_u4[576];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int row     = block_row0 + warp_id;
    const size_t rb = (size_t)(I >> 7) * BLK_BYTES;
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if (grp.count <= 0) continue;
        const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

        for (int off = 0; off < grp.count; off += 8) {
            const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
            const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * i_cs;
            if (nc == 1) {
                // Fast 1-token path: skip 1024-elem smem tiling and all per-tile __syncthreads().
                if (row < L) {
                    const uint8_t* wr[1] = { row_base_ptr };
                    float acc1[1][1] = {{0.0f}};
                    warp_dot_tq<KB, 1, 1, false>(wr, I, s_lut, xb_g, i_cs, 1, lane, acc1);
                    const float s = tq_warp_sum(acc1[0][0]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            } else if (nc <= 4) {
                tq_w2_tiled_chunk<KB, 4>(xb_g, row_base_ptr, s_tile, s_lut, group_tok_ids, group_weights,
                                         latent_accum, grp.tok_offset + off, nc, row, L, I, i_cs, lane);
            } else {
                tq_w2_tiled_chunk<KB, 8>(xb_g, row_base_ptr, s_tile, s_lut, group_tok_ids, group_weights,
                                         latent_accum, grp.tok_offset + off, nc, row, L, I, i_cs, lane);
            }
        }
    }
}


// ============================================================================
// 4a. Fast bit-exact decode TQ2_T / TQK6 / TQK7 kernels (STRATA_NC_TQ_FAST!=0)
//     1-token fast kernels drop unused multi-token SMEM buffers to hit 100%
//     occupancy (32 warps/SM on sm_75), cut W2 LUT-load CTAs in half via R=2,
//     and use warp_dot_tq_r2_fast (shared qa/da + overlapped 2-row loads).
// ============================================================================
template <int KB>
__global__ void __launch_bounds__(128, 8)
k_tq_moe_w1_grouped_1tok(const uint8_t* __restrict__ latent_img,
                         const GpuExpertGroup* __restrict__ groups,
                         const int32_t* __restrict__ group_tok_ids,
                         int n_groups,
                         uint8_t* __restrict__ inter_act_img,
                         int L, int I,
                         size_t l_cs,
                         size_t i_cs, size_t i_dsz,
                         float clamp_scale,
                         bool had_w2,
                         const float* __restrict__ had_w2_signs) {
    const int row_base = blockIdx.x * 128;
    if (row_base >= I) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ float s_rel[128];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane    = threadIdx.x & 31;
    const size_t rb   = (size_t)(L >> 7) * BLK_BYTES;

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        for (int off = 0; off < grp.count; ++off) {
            const int tok = (group_tok_ids != nullptr)
                ? __ldg(group_tok_ids + grp.tok_offset + off)
                : (grp.tok_offset + off);
            const uint8_t* xc = latent_img + (size_t)tok * l_cs;

            #pragma unroll 1
            for (int ri = 0; ri < 16; ++ri) {
                const int local_r0 = ri * 8 + warp_id * 2;
                const int r0 = row_base + local_r0;
                const int r1 = r0 + 1;
                const uint8_t* w0 = grp.w1_packed + (size_t)((r0 < I) ? r0 : (I - 1)) * rb;
                const uint8_t* w1 = grp.w1_packed + (size_t)((r1 < I) ? r1 : (I - 1)) * rb;
                float acc[2] = {0.0f, 0.0f};
                warp_dot_tq_r2_fast<KB>(w0, w1, L, s_lut, xc, lane, acc);
                const float s0 = tq_warp_sum(acc[0]);
                const float s1 = tq_warp_sum(acc[1]);
                if (lane == 0) {
                    s_rel[local_r0 + 0] = (r0 < I) ? tq_clamped_relu2(s0, clamp_scale) : 0.0f;
                    s_rel[local_r0 + 1] = (r1 < I) ? tq_clamped_relu2(s1, clamp_scale) : 0.0f;
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = s_rel[(k << 5) + lane];
                if (had_w2) {
                    if (had_w2_signs != nullptr) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
                        }
                    }
                    tq_fwht128_warp(v, lane);
                }
                const int task = grp.tok_offset + off;
                uint8_t* dst = inter_act_img + (size_t)task * i_cs;
                const int qblk0 = row_base >> 5;
                if (had_w2) {
                    tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int KB>
__global__ void __launch_bounds__(256, 4)
k_tq_moe_w2_grouped_1tok(const uint8_t* __restrict__ inter_act_img,
                         const GpuExpertGroup* __restrict__ groups,
                         int n_groups,
                         const int32_t* __restrict__ group_tok_ids,
                         const float* __restrict__ group_weights,
                         float* __restrict__ latent_accum,
                         int L, int I,
                         size_t i_cs) {
    const int block_row0 = blockIdx.x * 16;
    if (block_row0 >= L) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const int row0    = block_row0 + warp_id * 2;
    if (row0 >= L) return;

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const size_t rb = (size_t)(I >> 7) * BLK_BYTES;
    const int r1 = (row0 + 1 < L) ? (row0 + 1) : (L - 1);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        const uint8_t* w0 = grp.w2_packed + (size_t)row0 * rb;
        const uint8_t* w1 = grp.w2_packed + (size_t)r1 * rb;
        for (int off = 0; off < grp.count; ++off) {
            const int idx = grp.tok_offset + off;
            const int tok = __ldg(group_tok_ids + idx);
            const float wt = __ldg(group_weights + idx);
            const uint8_t* xb_g = inter_act_img + (size_t)idx * i_cs;
            float acc[2] = {0.0f, 0.0f};
            warp_dot_tq_r2_fast<KB>(w0, w1, I, s_lut, xb_g, lane, acc);
            const float s0 = tq_warp_sum(acc[0]);
            const float s1 = tq_warp_sum(acc[1]);
            if (lane == 0) {
                atomicAdd(&latent_accum[(int64_t)tok * L + row0], wt * s0);
                if (row0 + 1 < L) {
                    atomicAdd(&latent_accum[(int64_t)tok * L + row0 + 1], wt * s1);
                }
            }
        }
    }
}

template <int KB>
__global__ void __launch_bounds__(256, 3)
k_tq_moe_w1_grouped_fast(const uint8_t* __restrict__ latent_img,
                         const GpuExpertGroup* __restrict__ groups,
                         const int32_t* __restrict__ group_tok_ids,
                         int n_groups,
                         uint8_t* __restrict__ inter_act_img,
                         int L, int I,
                         size_t l_cs,
                         size_t i_cs, size_t i_dsz,
                         float clamp_scale,
                         bool had_w2,
                         const float* __restrict__ had_w2_signs) {
    const int row_base = blockIdx.x * 128;
    if (row_base >= I) return;
    if (gridDim.y == (unsigned)n_groups && groups[blockIdx.y].count <= 0) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ uint4 s_xb_u4[512];
    __shared__ float s_rel[8][128];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const size_t rb = (size_t)(L >> 7) * BLK_BYTES;
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if (grp.count <= 0) continue;

        for (int off = 0; off < grp.count; off += 8) {
            const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
            if (nc == 1) {
                const int tok = (group_tok_ids != nullptr)
                    ? __ldg(group_tok_ids + grp.tok_offset + off)
                    : (grp.tok_offset + off);
                const uint8_t* xc = latent_img + (size_t)tok * l_cs;
                #pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int local_r0 = ri * 16 + warp_id * 2;
                    const int r0 = row_base + local_r0;
                    const int r1 = r0 + 1;
                    const uint8_t* w0 = grp.w1_packed + (size_t)((r0 < I) ? r0 : (I - 1)) * rb;
                    const uint8_t* w1 = grp.w1_packed + (size_t)((r1 < I) ? r1 : (I - 1)) * rb;
                    float acc[2] = {0.0f, 0.0f};
                    warp_dot_tq_r2_fast<KB>(w0, w1, L, s_lut, xc, lane, acc);
                    const float s0 = tq_warp_sum(acc[0]);
                    const float s1 = tq_warp_sum(acc[1]);
                    if (lane == 0) {
                        s_rel[0][local_r0 + 0] = (r0 < I) ? tq_clamped_relu2(s0, clamp_scale) : 0.0f;
                        s_rel[0][local_r0 + 1] = (r1 < I) ? tq_clamped_relu2(s1, clamp_scale) : 0.0f;
                    }
                }
            } else {
                const size_t tot_bytes = (size_t)nc * l_cs;
                const bool use_smem = (tot_bytes <= 8192u) && ((l_cs & 15u) == 0u);
                const uint8_t* xb_g = nullptr;
                if (use_smem) {
                    if (group_tok_ids != nullptr) {
                        const int row_u4 = (int)(l_cs >> 4);
                        const int n_u4 = nc * row_u4;
                        for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                            const int j = idx / row_u4;
                            const int u = idx - j * row_u4;
                            const int tok = __ldg(group_tok_ids + grp.tok_offset + off + j);
                            const uint4* src_u4 = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * l_cs);
                            s_xb_u4[idx] = __ldg(src_u4 + u);
                        }
                    } else {
                        xb_g = latent_img + (size_t)(grp.tok_offset + off) * l_cs;
                        const int n_u4 = (int)(tot_bytes >> 4);
                        const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
                        for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                            s_xb_u4[idx] = __ldg(src_u4 + idx);
                        }
                    }
                    __syncthreads();
                } else {
                    xb_g = latent_img + (size_t)(grp.tok_offset + off) * l_cs;
                }

                #pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    const int local_r = ri * 8 + warp_id;
                    const int row = row_base + local_r;
                    if (row < I) {
                        const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                        if (use_smem) warp_dot_tq<KB, 8, 1, true>(wr, L, s_lut, s_xb, l_cs, nc, lane, acc);
                        else          warp_dot_tq<KB, 8, 1, false>(wr, L, s_lut, xb_g, l_cs, nc, lane, acc);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < nc) {
                                const float s = tq_warp_sum(acc[0][j]);
                                if (lane == 0) s_rel[j][local_r] = tq_clamped_relu2(s, clamp_scale);
                            }
                        }
                    } else if (lane == 0) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < nc) s_rel[j][local_r] = 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            if (warp_id < nc) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = s_rel[warp_id][(k << 5) + lane];
                if (had_w2) {
                    if (had_w2_signs != nullptr) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
                        }
                    }
                    tq_fwht128_warp(v, lane);
                }
                const int task = grp.tok_offset + off + warp_id;
                uint8_t* dst = inter_act_img + (size_t)task * i_cs;
                const int qblk0 = row_base >> 5;
                if (had_w2) {
                    tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                    }
                }
            }
            __syncthreads();
        }
    }
}

#if !defined(STRATA_USE_HIP)
// ============================================================================
// 4b. Grouped Prefill INT8 Tensor Core (sm_75+ IMMA m8n8k16) TQ2_T MoE Kernels
//     Decodes 16 rows x 128 weights on the fly into m8n8k16 A registers and
//     reuses them across all tokens of a chunk, because decoding costs as much
//     as the products of about 45 tokens. Chunks of up to 32 tokens use K_TILE=256,
//     chunks of 33 to 128 tokens K_TILE=128 (8 or 16 KiB of activations), with
//     XOR-swizzled uint4 loads for conflict-free LDS.32 reads; no extra VRAM.
// ============================================================================
__device__ __forceinline__ void tq_mma_m8n8k16_s8(int (&d)[2], int a, int b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a), "r"(b));
#else
    (void)d; (void)a; (void)b;
    __trap();
#endif
}

__device__ __forceinline__ void tq_mma_m8n8k16_s8_zero(int (&d)[2], int a, int b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a), "r"(b), "r"(0));
#else
    (void)d; (void)a; (void)b;
    __trap();
#endif
}

// One m16n8k32 product; a0/a2 = rows 0-7 (k 0-15, 16-31), a1/a3 = rows 8-15. Four m8n8k16 products below sm_80.
__device__ __forceinline__ void tq_mma_m16n8k32_s8(int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    int u[2] = {d[0], d[1]}, v[2] = {d[2], d[3]};
    tq_mma_m8n8k16_s8(u, a0, b0);
    tq_mma_m8n8k16_s8(u, a2, b1);
    tq_mma_m8n8k16_s8(v, a1, b0);
    tq_mma_m8n8k16_s8(v, a3, b1);
    d[0] = u[0]; d[1] = u[1]; d[2] = v[0]; d[3] = v[1];
#endif
}

__device__ __forceinline__ void tq_mma_m16n8k32_s8_zero(int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    int u[2], v[2];
    tq_mma_m8n8k16_s8_zero(u, a0, b0);
    tq_mma_m8n8k16_s8(u, a2, b1);
    tq_mma_m8n8k16_s8_zero(v, a1, b0);
    tq_mma_m8n8k16_s8(v, a3, b1);
    d[0] = u[0]; d[1] = u[1]; d[2] = v[0]; d[3] = v[1];
#endif
}

template <int NH>
__device__ __forceinline__ uint64_t tq_imma_fetch_h(uint32_t p01, uint32_t p23, int lbase, int h_raw) {
    const int h = (h_raw < NH) ? h_raw : (h_raw - NH);
    const uint32_t pv = __shfl_sync(0xFFFFFFFFu, (h < 8) ? p01 : p23, lbase + (h & 3));
    return (uint64_t)(((h & 4) == 0) ? (pv & 0xFFFFu) : (pv >> 16));
}

template <int KB>
__device__ __forceinline__ void tq_imma_decode_q(const uint16_t* const (&qs16)[2],
                                                 uint32_t (&prev_q)[2],
                                                 const uint32_t (&p01)[2],
                                                 const uint32_t (&p23)[2],
                                                 int q, int t, int lbase, uint32_t sh,
                                                 const uint16_t* __restrict__ s_lut,
                                                 int (&a_lo)[2], int (&a_hi)[2]) {
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        uint32_t st0, st1;
        if constexpr (KB == 8) {
            const uint32_t uq = (uint32_t)__ldg(qs16[m] + (q << 2) + t);
            const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, uq, lbase + 0);
            const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, uq, lbase + 1);
            const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, uq, lbase + 2);
            const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, uq, lbase + 3);
            const uint32_t w_lo = p0 | (p1 << 16);
            const uint32_t w_hi = p2 | (p3 << 16);

            const uint32_t w_lo_prev = (w_lo << 8) | prev_q[m];
            const uint32_t w_hi_prev = (w_hi << 8) | (w_lo >> 24);
            prev_q[m] = w_hi >> 24;

            st0 = ((((w_lo_prev >> sh) & 0xFFu) << 8) | ((w_lo >> sh) & 0xFFu)) & 0x7FFFu;
            st1 = ((((w_hi_prev >> sh) & 0xFFu) << 8) | ((w_hi >> sh) & 0xFFu)) & 0x7FFFu;
        } else {
            constexpr int NH = 2 * KB;
            const int off_lo_q = (24 - 8 * q) * KB;
            const int h_base = off_lo_q >> 4;
            const int bit0   = off_lo_q & 15;
            const uint64_t w0 = tq_imma_fetch_h<NH>(p01[m], p23[m], lbase, h_base + 0);
            const uint64_t w1 = tq_imma_fetch_h<NH>(p01[m], p23[m], lbase, h_base + 1);
            const uint64_t w2 = tq_imma_fetch_h<NH>(p01[m], p23[m], lbase, h_base + 2);
            const uint64_t w3 = tq_imma_fetch_h<NH>(p01[m], p23[m], lbase, h_base + 3);
            if constexpr (KB == 6) {
                const uint64_t w64 = w0 | (w1 << 16) | (w2 << 32) | (w3 << 48);
                st0 = (uint32_t)(w64 >> ((7 - t) * 6)) & 0x7FFFu;
                st1 = (uint32_t)(w64 >> ((3 - t) * 6)) & 0x7FFFu;
            } else {
                const uint64_t w4 = tq_imma_fetch_h<NH>(p01[m], p23[m], lbase, h_base + 4);
                const uint64_t w_lo64 = w0 | (w1 << 16) | (w2 << 32) | (w3 << 48);
                const uint64_t w_hi64 = w1 | (w2 << 16) | (w3 << 32) | (w4 << 48);
                st0 = (uint32_t)(w_hi64 >> (bit0 + (7 - t) * 7 - 16)) & 0x7FFFu;
                st1 = (uint32_t)(w_lo64 >> (bit0 + (3 - t) * 7)) & 0x7FFFu;
            }
        }

        const uint32_t x0 = st0 * 0x9e3779b1u;
        a_lo[m] = (int)((uint32_t)s_lut[x0 >> 21] | ((uint32_t)s_lut[(x0 >> 10) & 2047u] << 16));
        const uint32_t x1 = st1 * 0x9e3779b1u;
        a_hi[m] = (int)((uint32_t)s_lut[x1 >> 21] | ((uint32_t)s_lut[(x1 >> 10) & 2047u] << 16));
    }
}

template <int KB, int N_BLK, bool SCALE128, int NT, int NU, int ND>
__device__ __forceinline__ void tq_imma_tile_16xN(const uint8_t* const (&w_row)[2],
                                                  int blk0,
                                                  int nblk_tile,
                                                  const uint16_t* __restrict__ s_lut,
                                                  const uint4 (&s_act_q)[NT][NU],
                                                  const float (&s_act_d)[ND][NT],
                                                  int lane,
                                                  float (&acc)[2][N_BLK][2]) {
    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int lbase = lane & ~3;
    const uint32_t sh = (uint32_t)(t << 3);

    #pragma unroll 1
    for (int kb = 0; kb < nblk_tile; ++kb) {
        const size_t blk_off = (size_t)(blk0 + kb) * BLK_BYTES;
        const uint8_t* blk0_p = w_row[0] + blk_off;
        const uint8_t* blk1_p = w_row[1] + blk_off;

        float dw[2];
        dw[0] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk0_p)))) * TQ_LUT_I8_SCALE;
        dw[1] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk1_p)))) * TQ_LUT_I8_SCALE;

        const uint16_t* qs16[2] = {
            reinterpret_cast<const uint16_t*>(blk0_p + 2),
            reinterpret_cast<const uint16_t*>(blk1_p + 2)
        };

        uint32_t prev_q[2] = {0u, 0u};
        uint32_t p01[2] = {0u, 0u}, p23[2] = {0u, 0u};
        if constexpr (KB == 8) {
            prev_q[0] = (uint32_t)__ldg(blk0_p + 33);
            prev_q[1] = (uint32_t)__ldg(blk1_p + 33);
        } else {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t u0 = (uint32_t)__ldg(qs16[m] + 0 + t);
                const uint32_t u1 = (uint32_t)__ldg(qs16[m] + 4 + t);
                const uint32_t u2 = (uint32_t)__ldg(qs16[m] + 8 + t);
                uint32_t u3 = 0u;
                if constexpr (KB == 7) {
                    if (t < 2) u3 = (uint32_t)__ldg(qs16[m] + 12 + t);
                }
                p01[m] = u0 | (u1 << 16);
                p23[m] = u2 | (u3 << 16);
            }
        }

        if constexpr (SCALE128) {
            int A_lo[4][2], A_hi[4][2];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                tq_imma_decode_q<KB>(qs16, prev_q, p01, p23, q, t, lbase, sh, s_lut, A_lo[q], A_hi[q]);
            }
            #pragma unroll
            for (int nb = 0; nb < N_BLK; ++nb) {
                const int n = (nb << 3) + g;
                int c[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int u0 = (kb << 3) + (q << 1);
                    const int u1 = u0 + 1;
                    const int swz0 = (u0 & ~7) | ((u0 ^ n) & 7);
                    const int swz1 = (u1 & ~7) | ((u1 ^ n) & 7);
                    const int b_lo = static_cast<int>(reinterpret_cast<const uint32_t*>(&s_act_q[n][swz0])[t]);
                    const int b_hi = static_cast<int>(reinterpret_cast<const uint32_t*>(&s_act_q[n][swz1])[t]);
                    if (q == 0) tq_mma_m16n8k32_s8_zero(c, A_lo[q][0], A_lo[q][1], A_hi[q][0], A_hi[q][1], b_lo, b_hi);
                    else        tq_mma_m16n8k32_s8(c, A_lo[q][0], A_lo[q][1], A_hi[q][0], A_hi[q][1], b_lo, b_hi);
                }
                const float2 da2 = *reinterpret_cast<const float2*>(&s_act_d[kb][(nb << 3) + (t << 1)]);
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    acc[m][nb][0] = fmaf(dw[m] * da2.x, (float)c[2 * m], acc[m][nb][0]);
                    acc[m][nb][1] = fmaf(dw[m] * da2.y, (float)c[2 * m + 1], acc[m][nb][1]);
                }
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int a_lo[2], a_hi[2];
                tq_imma_decode_q<KB>(qs16, prev_q, p01, p23, q, t, lbase, sh, s_lut, a_lo, a_hi);

                const int u0 = (kb << 3) + (q << 1);
                const int u1 = u0 + 1;
                const int d_row = (kb << 2) + q;
                #pragma unroll
                for (int nb = 0; nb < N_BLK; ++nb) {
                    const int n = (nb << 3) + g;
                    const int swz0 = (u0 & ~7) | ((u0 ^ n) & 7);
                    const int swz1 = (u1 & ~7) | ((u1 ^ n) & 7);
                    const int b_lo = static_cast<int>(reinterpret_cast<const uint32_t*>(&s_act_q[n][swz0])[t]);
                    const int b_hi = static_cast<int>(reinterpret_cast<const uint32_t*>(&s_act_q[n][swz1])[t]);
                    const float2 da2 = *reinterpret_cast<const float2*>(&s_act_d[d_row][(nb << 3) + (t << 1)]);
                    int c[4];
                    tq_mma_m16n8k32_s8_zero(c, a_lo[0], a_lo[1], a_hi[0], a_hi[1], b_lo, b_hi);
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        acc[m][nb][0] = fmaf(dw[m] * da2.x, (float)c[2 * m], acc[m][nb][0]);
                        acc[m][nb][1] = fmaf(dw[m] * da2.y, (float)c[2 * m + 1], acc[m][nb][1]);
                    }
                }
            }
        }
    }
}

// Rows of 128 intermediate values per token: optional rotation, then the Q8_1 image.
__device__ __forceinline__ void tq_w1_imma_epilogue(const float (&s_rel)[32][132], int nc, int row_base, int task0,
                                                    uint8_t* __restrict__ inter_act_img, int I, size_t i_cs, size_t i_dsz,
                                                    bool had_w2, const float* __restrict__ had_w2_signs,
                                                    int warp_id, int lane) {
    const int qblk0 = row_base >> 5;
    for (int j = warp_id; j < nc; j += 8) {
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_rel[j][(k << 5) + lane];
        if (had_w2) {
            if (had_w2_signs != nullptr) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
            }
            tq_fwht128_warp(v, lane);
        }
        uint8_t* dst = inter_act_img + (size_t)(task0 + j) * i_cs;
        if (had_w2) {
            tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
        }
    }
}

template <int KB, int N_BLK, bool SCALE128, int NT, int NU, int ND>
__device__ __forceinline__ void tq_w1_imma_chunk(const uint8_t* __restrict__ latent_img,
                                                 const uint8_t* __restrict__ w1_packed,
                                                 const int32_t* __restrict__ s_tok_id,
                                                 const uint16_t* __restrict__ s_lut,
                                                 uint4 (&s_act_q)[NT][NU],
                                                 float (&s_act_d)[ND][NT],
                                                 float (&s_rel)[32][132],
                                                 int row_base, int nc, int L, int I,
                                                 size_t l_cs, size_t rb,
                                                 float clamp_scale,
                                                 int task0, uint8_t* __restrict__ inter_act_img,
                                                 size_t i_cs, size_t i_dsz,
                                                 bool had_w2, const float* __restrict__ had_w2_signs,
                                                 int warp_id, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = row_base + warp_id * 16 + g;
    const int r1 = r0 + 8;
    const uint8_t* w_row[2] = {
        w1_packed + (size_t)((r0 < I) ? r0 : (I - 1)) * rb,
        w1_packed + (size_t)((r1 < I) ? r1 : (I - 1)) * rb
    };

    float acc[2][N_BLK][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int nb = 0; nb < N_BLK; ++nb) {
            acc[m][nb][0] = 0.0f;
            acc[m][nb][1] = 0.0f;
        }

    for (int k0 = 0; k0 < L; k0 += NU * 16) {
        const int k_tile    = (L - k0 < NU * 16) ? (L - k0) : NU * 16;
        const int nblk_tile = k_tile >> 7;
        const int q_u4      = k_tile >> 4;
        const int q_shift   = (k_tile == 256) ? 4 : 3;

        const int tot_q = nc * q_u4;
        for (int idx = threadIdx.x; idx < tot_q; idx += 256) {
            const int j   = idx >> q_shift;
            const int u   = idx & (q_u4 - 1);
            const int tok = s_tok_id[j];
            const uint4* src = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * l_cs + k0);
            const int swz_u  = (u & ~7) | ((u ^ j) & 7);
            s_act_q[j][swz_u] = __ldg(src + u);
        }
        if constexpr (SCALE128) {
            const int d_shift = (k_tile == 256) ? 1 : 0;
            const int tot_d   = nc << d_shift;
            for (int idx = threadIdx.x; idx < tot_d; idx += 256) {
                const int j   = idx >> d_shift;
                const int b   = idx & (nblk_tile - 1);
                const int tok = s_tok_id[j];
                const float* src_d = reinterpret_cast<const float*>(latent_img + (size_t)tok * l_cs + L);
                s_act_d[b][j] = __ldg(src_d + (k0 >> 5) + (b << 2));
            }
        } else {
            const int d_f     = k_tile >> 5;
            const int d_shift = (k_tile == 256) ? 3 : 2;
            const int tot_d   = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_d; idx += 256) {
                const int j   = idx >> d_shift;
                const int f   = idx & (d_f - 1);
                const int tok = s_tok_id[j];
                const float* src_d = reinterpret_cast<const float*>(latent_img + (size_t)tok * l_cs + L);
                s_act_d[f][j] = __ldg(src_d + (k0 >> 5) + f);
            }
        }
        __syncthreads();

        tq_imma_tile_16xN<KB, N_BLK, SCALE128>(w_row, k0 >> 7, nblk_tile, s_lut, s_act_q, s_act_d, lane, acc);
        __syncthreads();
    }

    for (int jb = 0; jb < nc; jb += 32) {
        const int jn = (nc - jb < 32) ? (nc - jb) : 32;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int local_r = warp_id * 16 + m * 8 + g;
            const int row     = row_base + local_r;
            #pragma unroll
            for (int nb = 0; nb < N_BLK; ++nb) {
                const int j0 = (nb << 3) + (t << 1) - jb;
                if (j0 >= 0 && j0 < jn) {
                    s_rel[j0][local_r] = (row < I) ? tq_clamped_relu2(acc[m][nb][0], clamp_scale) : 0.0f;
                    if (j0 + 1 < jn) {
                        s_rel[j0 + 1][local_r] = (row < I) ? tq_clamped_relu2(acc[m][nb][1], clamp_scale) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        tq_w1_imma_epilogue(s_rel, jn, row_base, task0 + jb, inter_act_img, I, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
        __syncthreads();
    }
}

// WIDE = false runs the groups of up to 32 tokens, WIDE = true the larger ones. Two kernels, because the wide one
// needs more registers and shared memory, and fewer blocks per SM would slow the small groups down.
template <int KB, bool WIDE, bool SCALE128>
__global__ void __launch_bounds__(256, 2)
k_tq_moe_w1_grouped_imma(const uint8_t* __restrict__ latent_img,
                         const GpuExpertGroup* __restrict__ groups,
                         const int32_t* __restrict__ group_tok_ids,
                         int n_groups,
                         uint8_t* __restrict__ inter_act_img,
                         int L, int I,
                         size_t l_cs,
                         size_t i_cs, size_t i_dsz,
                         float clamp_scale,
                         bool had_w2,
                         const float* __restrict__ had_w2_signs) {
    constexpr int NT = WIDE ? 128 : 32, NU = WIDE ? 8 : 16;  // tokens per chunk, 16-value units per tile
    constexpr int ND = SCALE128 ? (NU / 8) : (NU / 2);       // scales per tile (1 per 128 or 1 per 32)
    const int row_base = blockIdx.x * 128;
    if (row_base >= I) return;
    if (gridDim.y == (unsigned)n_groups) {
        const int c = groups[blockIdx.y].count;
        if (c <= 0 || (c > 32) != WIDE) return;
    }

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ int32_t s_tok_id[NT];
    union W1ImmaSmem {
        struct {
            uint4 q[NT][NU];   // int8 activations of one tile, 8 or 16 KiB
            float d[ND][NT];   // their Q8_1 scales, 0.25-2 KiB
        } act;
        float rel[32][132];    // conflict-free epilogue buffer (16.5 KiB)
    };
    __shared__ alignas(16) W1ImmaSmem smem;

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb   = (size_t)(L >> 7) * BLK_BYTES;

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if (grp.count <= 0 || (grp.count > 32) != WIDE) continue;

        for (int off = 0, nc = 0; off < grp.count; off += nc) {
            nc = (grp.count - off < NT) ? (grp.count - off) : NT;
            if (nc == 1) {
                const int tok = (group_tok_ids != nullptr)
                    ? __ldg(group_tok_ids + grp.tok_offset + off)
                    : (grp.tok_offset + off);
                const uint8_t* xc = latent_img + (size_t)tok * l_cs;
                #pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int local_r0 = ri * 16 + warp_id * 2;
                    const int r0 = row_base + local_r0;
                    const int r1 = r0 + 1;
                    const uint8_t* wr[2] = {
                        grp.w1_packed + (size_t)((r0 < I) ? r0 : (I - 1)) * rb,
                        grp.w1_packed + (size_t)((r1 < I) ? r1 : (I - 1)) * rb
                    };
                    float acc[2][1] = {{0.0f}, {0.0f}};
                    warp_dot_tq<KB, 1, 2, false>(wr, L, s_lut, xc, l_cs, 1, lane, acc);
                    const float s0 = tq_warp_sum(acc[0][0]);
                    const float s1 = tq_warp_sum(acc[1][0]);
                    if (lane == 0) {
                        smem.rel[0][local_r0 + 0] = (r0 < I) ? tq_clamped_relu2(s0, clamp_scale) : 0.0f;
                        smem.rel[0][local_r0 + 1] = (r1 < I) ? tq_clamped_relu2(s1, clamp_scale) : 0.0f;
                    }
                }
                __syncthreads();
                tq_w1_imma_epilogue(smem.rel, 1, row_base, grp.tok_offset + off, inter_act_img, I, i_cs, i_dsz,
                                    had_w2, had_w2_signs, warp_id, lane);
                __syncthreads();
            } else {
                if (threadIdx.x < nc) {
                    s_tok_id[threadIdx.x] = (group_tok_ids != nullptr)
                        ? __ldg(group_tok_ids + grp.tok_offset + off + threadIdx.x)
                        : (grp.tok_offset + off + threadIdx.x);
                }
                __syncthreads();

                if constexpr (WIDE) {
                    if (nc <= 48) {
                        tq_w1_imma_chunk<KB, 6, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else if (nc <= 64) {
                        tq_w1_imma_chunk<KB, 8, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else if (nc <= 96) {
                        tq_w1_imma_chunk<KB, 12, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else {
                        tq_w1_imma_chunk<KB, 16, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    }
                } else {
                    if (nc <= 8) {
                        tq_w1_imma_chunk<KB, 1, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else if (nc <= 16) {
                        tq_w1_imma_chunk<KB, 2, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else if (nc <= 24) {
                        tq_w1_imma_chunk<KB, 3, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    } else {
                        tq_w1_imma_chunk<KB, 4, SCALE128>(latent_img, grp.w1_packed, s_tok_id, s_lut, smem.act.q, smem.act.d, smem.rel,
                                                row_base, nc, L, I, l_cs, rb, clamp_scale, grp.tok_offset + off,
                                                inter_act_img, i_cs, i_dsz, had_w2, had_w2_signs, warp_id, lane);
                    }
                }
            }
        }
    }
}

template <int KB, int N_BLK, bool SCALE128, int NT, int NU, int ND>
__device__ __forceinline__ void tq_w2_imma_chunk(const uint8_t* __restrict__ xb_g,
                                                 const uint8_t* __restrict__ w2_packed,
                                                 const int32_t* __restrict__ s_tok_id,
                                                 const float* __restrict__ s_tok_wt,
                                                 const uint16_t* __restrict__ s_lut,
                                                 uint4 (&s_act_q)[NT][NU],
                                                 float (&s_act_d)[ND][NT],
                                                 float* __restrict__ latent_accum,
                                                 int block_row0, int nc, int L, int I,
                                                 size_t i_cs, size_t rb,
                                                 int warp_id, int lane) {
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const int r0 = block_row0 + warp_id * 16 + g;
    const int r1 = r0 + 8;
    const uint8_t* w_row[2] = {
        w2_packed + (size_t)((r0 < L) ? r0 : (L - 1)) * rb,
        w2_packed + (size_t)((r1 < L) ? r1 : (L - 1)) * rb
    };

    float acc[2][N_BLK][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int nb = 0; nb < N_BLK; ++nb) {
            acc[m][nb][0] = 0.0f;
            acc[m][nb][1] = 0.0f;
        }

    constexpr int THREADS = (NT > 32) ? 256 : 128;
    for (int k0 = 0; k0 < I; k0 += NU * 16) {
        const int k_tile    = (I - k0 < NU * 16) ? (I - k0) : NU * 16;
        const int nblk_tile = k_tile >> 7;
        const int q_u4      = k_tile >> 4;
        const int q_shift   = (k_tile == 256) ? 4 : 3;

        const int tot_q = nc * q_u4;
        for (int idx = threadIdx.x; idx < tot_q; idx += THREADS) {
            const int j = idx >> q_shift;
            const int u = idx & (q_u4 - 1);
            const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * i_cs + k0);
            const int swz_u  = (u & ~7) | ((u ^ j) & 7);
            s_act_q[j][swz_u] = __ldg(src + u);
        }
        if constexpr (SCALE128) {
            const int d_shift = (k_tile == 256) ? 1 : 0;
            const int tot_d   = nc << d_shift;
            for (int idx = threadIdx.x; idx < tot_d; idx += THREADS) {
                const int j = idx >> d_shift;
                const int b = idx & (nblk_tile - 1);
                const float* src_d = reinterpret_cast<const float*>(xb_g + (size_t)j * i_cs + I);
                s_act_d[b][j] = __ldg(src_d + (k0 >> 5) + (b << 2));
            }
        } else {
            const int d_f     = k_tile >> 5;
            const int d_shift = (k_tile == 256) ? 3 : 2;
            const int tot_d   = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_d; idx += THREADS) {
                const int j = idx >> d_shift;
                const int f = idx & (d_f - 1);
                const float* src_d = reinterpret_cast<const float*>(xb_g + (size_t)j * i_cs + I);
                s_act_d[f][j] = __ldg(src_d + (k0 >> 5) + f);
            }
        }
        __syncthreads();

        tq_imma_tile_16xN<KB, N_BLK, SCALE128>(w_row, k0 >> 7, nblk_tile, s_lut, s_act_q, s_act_d, lane, acc);
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = block_row0 + warp_id * 16 + m * 8 + g;
        if (row < L) {
            #pragma unroll
            for (int nb = 0; nb < N_BLK; ++nb) {
                const int j0 = (nb << 3) + (t << 1);
                if (j0 < nc) {
                    atomicAdd(&latent_accum[(int64_t)s_tok_id[j0] * L + row], s_tok_wt[j0] * acc[m][nb][0]);
                }
                if (j0 + 1 < nc) {
                    atomicAdd(&latent_accum[(int64_t)s_tok_id[j0 + 1] * L + row], s_tok_wt[j0 + 1] * acc[m][nb][1]);
                }
            }
        }
    }
    __syncthreads();
}

template <int KB, bool WIDE, bool SCALE128>
__global__ void __launch_bounds__(WIDE ? 256 : 128, WIDE ? 2 : 4)
k_tq_moe_w2_grouped_imma(const uint8_t* __restrict__ inter_act_img,
                         const GpuExpertGroup* __restrict__ groups,
                         int n_groups,
                         const int32_t* __restrict__ group_tok_ids,
                         const float* __restrict__ group_weights,
                         float* __restrict__ latent_accum,
                         int L, int I,
                         size_t i_cs) {
    constexpr int NT = WIDE ? 128 : 32, NU = WIDE ? 8 : 16;
    constexpr int ND = SCALE128 ? (NU / 8) : (NU / 2);
    constexpr int THREADS = WIDE ? 256 : 128;
    const int block_row0 = blockIdx.x * (THREADS / 2);
    if (block_row0 >= L) return;
    if (gridDim.y == (unsigned)n_groups) {
        const int c = groups[blockIdx.y].count;
        if (c <= 0 || (c > 32) != WIDE) return;
    }

    __shared__ alignas(16) uint16_t s_lut[2048];
    struct W2ImmaSmem { uint4 q[NT][NU]; float d[ND][NT]; };  // 8.25-18 KiB
    __shared__ alignas(16) W2ImmaSmem smem;
    __shared__ int32_t s_tok_id[NT];
    __shared__ float   s_tok_wt[NT];

    for (int i = threadIdx.x; i < 256; i += THREADS) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + i);
    }
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = threadIdx.x >> 5;  // 0..3, wide 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb   = (size_t)(I >> 7) * BLK_BYTES;

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if (grp.count <= 0 || (grp.count > 32) != WIDE) continue;

        for (int off = 0, nc = 0; off < grp.count; off += nc) {
            nc = (grp.count - off < NT) ? (grp.count - off) : NT;
            const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * i_cs;
            if (nc == 1) {
                const int idx = grp.tok_offset + off;
                const int tok = __ldg(group_tok_ids + idx);
                const float wt = __ldg(group_weights + idx);
                #pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int r0 = block_row0 + warp_id * 16 + ri * 2;
                    if (r0 >= L) break;
                    const int r1 = (r0 + 1 < L) ? (r0 + 1) : (L - 1);
                    const uint8_t* wr[2] = {
                        grp.w2_packed + (size_t)r0 * rb,
                        grp.w2_packed + (size_t)r1 * rb
                    };
                    float acc1[2][1] = {{0.0f}, {0.0f}};
                    warp_dot_tq<KB, 1, 2, false>(wr, I, s_lut, xb_g, i_cs, 1, lane, acc1);
                    const float s0 = tq_warp_sum(acc1[0][0]);
                    const float s1 = tq_warp_sum(acc1[1][0]);
                    if (lane == 0) {
                        atomicAdd(&latent_accum[(int64_t)tok * L + r0], wt * s0);
                        if (r0 + 1 < L) {
                            atomicAdd(&latent_accum[(int64_t)tok * L + r0 + 1], wt * s1);
                        }
                    }
                }
            } else {
                if (threadIdx.x < nc) {
                    const int idx = grp.tok_offset + off + threadIdx.x;
                    s_tok_id[threadIdx.x] = __ldg(group_tok_ids + idx);
                    s_tok_wt[threadIdx.x] = __ldg(group_weights + idx);
                }
                __syncthreads();

                if constexpr (WIDE) {
                    if (nc <= 48) {
                        tq_w2_imma_chunk<KB, 6, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else if (nc <= 64) {
                        tq_w2_imma_chunk<KB, 8, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else if (nc <= 96) {
                        tq_w2_imma_chunk<KB, 12, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else {
                        tq_w2_imma_chunk<KB, 16, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    }
                } else {
                    if (nc <= 8) {
                        tq_w2_imma_chunk<KB, 1, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else if (nc <= 16) {
                        tq_w2_imma_chunk<KB, 2, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else if (nc <= 24) {
                        tq_w2_imma_chunk<KB, 3, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    } else {
                        tq_w2_imma_chunk<KB, 4, SCALE128>(xb_g, grp.w2_packed, s_tok_id, s_tok_wt, s_lut, smem.q, smem.d,
                                                latent_accum, block_row0, nc, L, I, i_cs, rb, warp_id, lane);
                    }
                }
            }
        }
    }
}
#endif

}  // namespace

// ============================================================================
// Public Host Dispatch API
// ============================================================================

void nc_tq_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                                 int M, int K, bool had_rotate, const float* d_signs,
                                 cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K & 127) != 0) return;
    const int nblk128 = K >> 7;
    const int total_blks = M * nblk128;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_tq_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz, had_rotate, d_signs);
}

namespace {

std::atomic<uint64_t> s_tq_batched_t1_launches{0};
std::atomic<uint64_t> s_tq_tex_launches{0};
#if !defined(STRATA_USE_HIP)
bool nc_tq_tex_enabled(int dev) noexcept;
bool nc_tq_tex_forced(int dev) noexcept;
cudaTextureObject_t nc_tq_get_lut_tex(int dev, cudaStream_t stream) noexcept;

// Single-token decode batched W1. Block shapes measured on an RTX 4090 Laptop (sm_89, 10 uncached experts):
// 8 warps x 4 rows x 1 round 28 us, x 4 rounds 31 us, 4 warps x 2 rows x 16 rounds 40 us, plain read of the weights 18 us.
// ROUNDS = 1: 32 rows per block = one Q8_1 block. ROUNDS = 4: 128 rows, needed for the Hadamard transform (had_w2).
template <int KB, int ROUNDS>
__global__ void __launch_bounds__(256)
k_tq_moe_w1_batched_t1(const uint8_t* __restrict__ latent_img,
                       const uint8_t* const* __restrict__ d_w1_ptrs,
                       const int32_t* __restrict__ d_tok_idx,
                       uint8_t* __restrict__ inter_act_img,
                       int L, int I,
                       size_t l_cs, size_t i_cs, size_t i_dsz,
                       float clamp_scale,
                       const float* __restrict__ had_w2_signs) {
    constexpr int ROWS = 32 * ROUNDS;
    const int row_base = (int)blockIdx.x * ROWS;
    const int task     = (int)blockIdx.y;
    const uint8_t* w1_base = d_w1_ptrs[task];
    if (w1_base == nullptr) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ float s_rel[ROWS];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = (int)threadIdx.x >> 5;  // 0..7
    const int lane    = (int)threadIdx.x & 31;
    const size_t rb   = (size_t)(L >> 7) * BLK_BYTES;
    const int tok     = (d_tok_idx != nullptr) ? __ldg(d_tok_idx + task) : 0;
    const uint8_t* xc = latent_img + (size_t)tok * l_cs;

    #pragma unroll 1
    for (int ri = 0; ri < ROUNDS; ++ri) {
        const int local_r0 = ri * 32 + warp_id * 4;
        #pragma unroll
        for (int rr = 0; rr < 4; rr += 2) {
            const uint8_t* w0 = w1_base + (size_t)(row_base + local_r0 + rr) * rb;
            float acc[2] = {0.0f, 0.0f};
            warp_dot_tq_r2_fast<KB>(w0, w0 + rb, L, s_lut, xc, lane, acc);
            const float s0 = tq_warp_sum(acc[0]);
            const float s1 = tq_warp_sum(acc[1]);
            if (lane == 0) {
                s_rel[local_r0 + rr + 0] = tq_clamped_relu2(s0, clamp_scale);
                s_rel[local_r0 + rr + 1] = tq_clamped_relu2(s1, clamp_scale);
            }
        }
    }
    __syncthreads();

    uint8_t* dst = inter_act_img + (size_t)task * i_cs;
    const int qblk0 = row_base >> 5;
    if (warp_id != 0) return;
    if constexpr (ROUNDS == 1) {
        tq_store_q8_block_32(s_rel[lane], qblk0, lane, dst, I, i_dsz);
    } else {
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_rel[(k << 5) + lane];
        if (had_w2_signs != nullptr) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
            }
        }
        tq_fwht128_warp(v, lane);
        tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
    }
}

// Single-token decode batched W2: 4 warps x 2 rows = 8 rows per block (22 us for 10 experts on the same card; 4 rows per
// warp 26 us). A task with weight 0 is skipped, so a NaN in its output does not reach the sum (the general kernel adds 0 * NaN).
template <int KB>
__global__ void __launch_bounds__(128)
k_tq_moe_w2_batched_t1(const uint8_t* __restrict__ inter_act_img,
                       const uint8_t* const* __restrict__ d_w2_ptrs,
                       const int32_t* __restrict__ d_tok_idx,
                       const float* __restrict__ d_weights,
                       float* __restrict__ latent_accum,
                       int L, int I,
                       size_t i_cs) {
    const int block_row0 = (int)blockIdx.x * 8;
    const int task       = (int)blockIdx.y;
    const float wt       = __ldg(d_weights + task);
    const uint8_t* w2_base = d_w2_ptrs[task];
    if (wt == 0.0f || w2_base == nullptr) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = (int)threadIdx.x >> 5;  // 0..3
    const int lane    = (int)threadIdx.x & 31;
    const int row0    = block_row0 + warp_id * 2;
    const size_t rb   = (size_t)(I >> 7) * BLK_BYTES;
    const int tok     = (d_tok_idx != nullptr) ? __ldg(d_tok_idx + task) : 0;
    const uint8_t* xb = inter_act_img + (size_t)task * i_cs;

    const uint8_t* w0 = w2_base + (size_t)row0 * rb;
    float acc[2] = {0.0f, 0.0f};
    warp_dot_tq_r2_fast<KB>(w0, w0 + rb, I, s_lut, xb, lane, acc);
    const float s0 = tq_warp_sum(acc[0]);
    const float s1 = tq_warp_sum(acc[1]);
    if (lane == 0) {
        atomicAdd(&latent_accum[(int64_t)tok * L + row0 + 0], wt * s0);
        atomicAdd(&latent_accum[(int64_t)tok * L + row0 + 1], wt * s1);
    }
}

template <int KB, int R, int TexN>
__global__ void __launch_bounds__(128, 4)
k_tq_moe_w1_batched_t1_tex(const uint8_t* __restrict__ latent_img,
                           const uint8_t* const* __restrict__ d_w1_ptrs,
                           const int32_t* __restrict__ d_tok_idx,
                           uint8_t* __restrict__ inter_act_img,
                           int L, int I,
                           size_t l_cs, size_t i_cs, size_t i_dsz,
                           float clamp_scale,
                           bool had_w2,
                           const float* __restrict__ had_w2_signs,
                           cudaTextureObject_t tex16) {
    constexpr int WPB = 4;
    constexpr int n_ri = 128 / (WPB * R);
    const int row_base = (int)blockIdx.x * 128;
    const int task     = (int)blockIdx.y;
    const uint8_t* w1_base = d_w1_ptrs[task];
    if (w1_base == nullptr) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ float s_rel[128];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane    = (int)threadIdx.x & 31;
    const size_t rb   = (size_t)(L >> 7) * BLK_BYTES;
    const int tok     = (d_tok_idx != nullptr) ? __ldg(d_tok_idx + task) : 0;
    const uint8_t* xc = latent_img + (size_t)tok * l_cs;

    #pragma unroll 1
    for (int ri = 0; ri < n_ri; ++ri) {
        const int lr0 = ri * (WPB * R) + warp_id * R;
        const uint8_t* wr[R];
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wr[r] = w1_base + (size_t)(row_base + lr0 + r) * rb;
            acc[r] = 0.0f;
        }
        warp_dot_tq_tex<KB, R, TexN>(wr, L, s_lut, tex16, xc, lane, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float s = tq_warp_sum(acc[r]);
            if (lane == 0) s_rel[lr0 + r] = tq_clamped_relu2(s, clamp_scale);
        }
    }
    __syncthreads();

    uint8_t* dst = inter_act_img + (size_t)task * i_cs;
    const int qblk0 = row_base >> 5;
    if (!had_w2) {
        tq_store_q8_block_32(s_rel[(warp_id << 5) + lane], qblk0 + warp_id, lane, dst, I, i_dsz);
    } else if (warp_id == 0) {
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_rel[(k << 5) + lane];
        if (had_w2_signs != nullptr) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
        }
        tq_fwht128_warp(v, lane);
        tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
    }
}

template <int KB, int R, int TexN>
__global__ void __launch_bounds__(128, 4)
k_tq_moe_w2_batched_t1_tex(const uint8_t* __restrict__ inter_act_img,
                           const uint8_t* const* __restrict__ d_w2_ptrs,
                           const int32_t* __restrict__ d_tok_idx,
                           const float* __restrict__ d_weights,
                           float* __restrict__ latent_accum,
                           int L, int I,
                           size_t i_cs,
                           cudaTextureObject_t tex16) {
    const int block_row0 = (int)blockIdx.x * 16;
    const int task       = (int)blockIdx.y;
    const float wt       = __ldg(d_weights + task);
    const uint8_t* w2_base = d_w2_ptrs[task];
    if (wt == 0.0f || w2_base == nullptr) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane    = (int)threadIdx.x & 31;
    const int row0    = block_row0 + warp_id * R;
    const size_t rb   = (size_t)(I >> 7) * BLK_BYTES;
    const int tok     = (d_tok_idx != nullptr) ? __ldg(d_tok_idx + task) : 0;
    const uint8_t* xb = inter_act_img + (size_t)task * i_cs;

    const uint8_t* wr[R];
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = w2_base + (size_t)(row0 + r) * rb;
        acc[r] = 0.0f;
    }
    warp_dot_tq_tex<KB, R, TexN>(wr, I, s_lut, tex16, xb, lane, acc);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = tq_warp_sum(acc[r]);
        if (lane == 0) atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
    }
}
#endif  // !defined(STRATA_USE_HIP)

template <int KB1, int KB2>
void nc_tq_experts_gpu_batched_impl(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    if (latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 127) != 0) {
        std::fprintf(stderr, "[nc] ERROR: nc_tq_experts_gpu_batched requires positive latent_dim (%d) and inter_dim (%d) %% 128 == 0\n",
                     latent_dim, inter_dim);
        return;
    }

    if (latent_in != nullptr) {
        nc_tq_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim,
                                    had_w1, d_had_w1_signs, stream);
    }
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    const unsigned gy  = (unsigned)((n_tasks > 65535) ? 65535 : n_tasks);

#if !defined(STRATA_USE_HIP)
    if (n_tokens == 1 && n_tasks <= 65535) {
        s_tq_batched_t1_launches.fetch_add(1, std::memory_order_relaxed);
        // No shared-memory preference: on an RTX 4090 Laptop the driver's default, 50, 75 and 100 % all give 51 to 55 us per layer.
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
            if (nc_tq_tex_forced(dev)) {
                const cudaTextureObject_t tex16 = nc_tq_get_lut_tex(dev, stream);
                if (tex16 != 0) {
                    s_tq_tex_launches.fetch_add(1, std::memory_order_relaxed);
                    dim3 g1((unsigned)(inter_dim >> 7), gy);
                    k_tq_moe_w1_batched_t1_tex<KB1, 4, 3><<<g1, 128, 0, stream>>>(
                        latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
                        latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs, tex16);

                    dim3 g2((unsigned)((latent_dim + 15) / 16), gy);
                    k_tq_moe_w2_batched_t1_tex<KB2, 4, 3><<<g2, 128, 0, stream>>>(
                        inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum,
                        latent_dim, inter_dim, i_cs, tex16);
                    return;
                }
            }
        }
        if (had_w2) {
            k_tq_moe_w1_batched_t1<KB1, 4><<<dim3((unsigned)(inter_dim >> 7), gy), 256, 0, stream>>>(
                latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
                latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, d_had_w2_signs);
        } else {
            k_tq_moe_w1_batched_t1<KB1, 1><<<dim3((unsigned)(inter_dim >> 5), gy), 256, 0, stream>>>(
                latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
                latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, nullptr);
        }

        dim3 g2((unsigned)(latent_dim >> 3), gy);
        k_tq_moe_w2_batched_t1<KB2><<<g2, 128, 0, stream>>>(
            inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum,
            latent_dim, inter_dim, i_cs);
        return;
    }
#endif

    dim3 g1((unsigned)(inter_dim >> 7), gy);
    k_tq_moe_w1_batched<KB1, false><<<g1, 256, 0, stream>>>(
        latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
        n_tasks, latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

    dim3 g2((unsigned)((latent_dim + 7) / 8), gy);
    k_tq_moe_w2_batched<KB2, false><<<g2, 128, 0, stream>>>(
        inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum,
        n_tasks, latent_dim, inter_dim, i_cs);
}

std::atomic<uint64_t> s_tq_fast_launches{0};
std::atomic<int>      s_tq_tex_override{-1};  // -1: env/arch default, 0: off, 1: forced on

#if !defined(STRATA_USE_HIP)
// ============================================================================
// 4b. TEX/SMEM split grouped kernels for sm_75..sm_79 (1..4 tokens/group).
//     Issues TexN/8 LUT fetches via texture unit ahead of SMEM loads so TEX
//     and LSU overlap; decodes weights once per 1..4-token group.
// ============================================================================
struct TqLutTexCache {
    static constexpr int MAX_DEV = 32;
    static constexpr int MAX_OOM_RETRIES = 8;
    static constexpr uint32_t OOM_RETRY_STRIDE = 64u;
    std::atomic<int> state[MAX_DEV];        // 0 = uninit, 1 = ready, -1 = permanently failed
    std::atomic<uint32_t> oom_calls[MAX_DEV];
    std::atomic<int> oom_retries[MAX_DEV];
    std::mutex mu[MAX_DEV];
    uint16_t* d_lut[MAX_DEV]{};
    cudaTextureObject_t tex[MAX_DEV]{};
    std::atomic<bool> warned{false};

    TqLutTexCache() {
        for (int i = 0; i < MAX_DEV; ++i) {
            state[i].store(0, std::memory_order_relaxed);
            oom_calls[i].store(0u, std::memory_order_relaxed);
            oom_retries[i].store(0, std::memory_order_relaxed);
        }
    }

    bool is_ready(int dev) const noexcept {
        return (dev >= 0 && dev < MAX_DEV) && (state[dev].load(std::memory_order_acquire) == 1);
    }

    // Preconditions:
    //  1) The caller's current CUDA device (dev) must be the device that owns stream.
    //  2) The first call per device must happen outside CUDA stream/graph capture
    //     (the engine does not capture the expert dispatch today); calls during
    //     capture before initialization return 0 and fall back to the SMEM kernels.
    cudaTextureObject_t get(int dev, cudaStream_t stream) noexcept {
        if (dev < 0 || dev >= MAX_DEV) return 0;
        const int st = state[dev].load(std::memory_order_acquire);
        if (st == 1) return tex[dev];
        if (st < 0) return 0;

        // Throttle retries after a prior OOM so full VRAM does not retry on every layer.
        const uint32_t prev_oom = oom_calls[dev].load(std::memory_order_relaxed);
        if (prev_oom != 0u) {
            const uint32_t n = oom_calls[dev].fetch_add(1u, std::memory_order_relaxed);
            if ((n % OOM_RETRY_STRIDE) != 0u) return 0;
        }

        const bool had_pending_err = (cudaPeekAtLastError() != cudaSuccess);
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
            if (!had_pending_err) {
                (void)cudaGetLastError();
            }
            return 0;
        }
        if (cap != cudaStreamCaptureStatusNone) {
            return 0;
        }

        const int retries_before = oom_retries[dev].load(std::memory_order_acquire);
        std::lock_guard<std::mutex> lk(mu[dev]);
        const int st2 = state[dev].load(std::memory_order_acquire);
        if (st2 == 1) return tex[dev];
        if (st2 < 0) return 0;
        if (oom_retries[dev].load(std::memory_order_acquire) != retries_before) return 0;

        uint16_t* lut = nullptr;
        cudaStream_t init_s = nullptr;
        cudaTextureObject_t to = 0;
        cudaError_t err = cudaMalloc(&lut, 2048u * sizeof(uint16_t));
        if (err == cudaSuccess) {
            err = cudaStreamCreateWithFlags(&init_s, cudaStreamNonBlocking);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyFromSymbolAsync(
                lut, tq_lut_i8, 2048u * sizeof(uint16_t), 0, cudaMemcpyDeviceToDevice, init_s);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(init_s);
        }
        if (init_s != nullptr) {
            (void)cudaStreamDestroy(init_s);
            init_s = nullptr;
        }
        if (err == cudaSuccess) {
            cudaResourceDesc rd{};
            rd.resType = cudaResourceTypeLinear;
            rd.res.linear.devPtr = lut;
            rd.res.linear.desc = cudaCreateChannelDesc<uint16_t>();
            rd.res.linear.sizeInBytes = 2048u * sizeof(uint16_t);
            cudaTextureDesc td{};
            td.readMode = cudaReadModeElementType;
            err = cudaCreateTextureObject(&to, &rd, &td, nullptr);
        }
        if (err != cudaSuccess) {
            if (to != 0) (void)cudaDestroyTextureObject(to);
            if (lut != nullptr) (void)cudaFree(lut);
            // Clear our own setup error so fallback SMEM kernels see a clean state,
            // but never swallow an older error that was already pending before setup.
            if (!had_pending_err) {
                (void)cudaGetLastError();
            }
            // Only cudaErrorMemoryAllocation is treated as temporary (bounded to MAX_OOM_RETRIES
            // spaced by OOM_RETRY_STRIDE calls); any other error disables TEX for good.
            if (err == cudaErrorMemoryAllocation) {
                const int retries = oom_retries[dev].load(std::memory_order_relaxed) + 1;
                oom_retries[dev].store(retries, std::memory_order_release);
                if (retries >= MAX_OOM_RETRIES) {
                    state[dev].store(-1, std::memory_order_release);
                } else {
                    oom_calls[dev].store(1u, std::memory_order_relaxed);
                }
            } else {
                state[dev].store(-1, std::memory_order_release);
            }
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                    "[nc] WARNING: TQ LUT texture creation failed on device %d (%s); falling back to SMEM kernels\n",
                    dev, cudaGetErrorString(err));
            }
            return 0;
        }
        d_lut[dev] = lut;
        tex[dev] = to;
        oom_calls[dev].store(0u, std::memory_order_relaxed);
        state[dev].store(1, std::memory_order_release);
        return to;
    }
};

TqLutTexCache& tq_lut_tex_cache() {
    // Intentional never-destroyed singleton: avoids calling CUDA in a static destructor
    // during process teardown; the driver reclaims the 4 KiB LUT and texture per device.
    static TqLutTexCache* const cache = new TqLutTexCache();
    return *cache;
}

cudaTextureObject_t nc_tq_get_lut_tex(int dev, cudaStream_t stream) noexcept {
    return tq_lut_tex_cache().get(dev, stream);
}

int nc_tq_tex_env_mode() noexcept {
    static const int env_mode = []() {
        const char* v = std::getenv("STRATA_NC_TQ_TEX");
        if (v && v[0] == '0' && v[1] == '\0') return 0;
        if (v && v[0] == '1' && v[1] == '\0') return 1;
        return -1;
    }();
    return env_mode;
}

bool nc_tq_tex_forced(int dev) noexcept {
    if (dev < 0 || dev >= 32) return false;
    const int ov = s_tq_tex_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov == 1) return true;
    return nc_tq_tex_env_mode() == 1;
}

bool nc_tq_tex_enabled(int dev) noexcept {
    if (dev < 0 || dev >= 32) return false;
    const int ov = s_tq_tex_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const int env_mode = nc_tq_tex_env_mode();
    if (env_mode == 0) return false;
    if (env_mode == 1) return true;
    const int sm = nc_device_sm_version(dev);
    return (sm >= 75 && sm <= 79);
}

// FastCommon=true specializes the hot inference path (gridDim.y == n_groups, 1..4 tokens/group,
// non-null group_tok_ids, had_w2 == false, L/I % 128 == 0): removes outer g/off loops, trailing
// __syncthreads(), Hadamard epilogue, nullptr check, and row clamps to minimize live registers.
template <int KB, int R, int TexN, bool SingleTok = false, bool FastCommon = false>
__global__ void __launch_bounds__(128, 4)
k_tq_moe_w1_grouped_tex(const uint8_t* __restrict__ latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        const int32_t* __restrict__ group_tok_ids,
                        int n_groups,
                        uint8_t* __restrict__ inter_act_img,
                        int L, int I,
                        size_t l_cs,
                        size_t i_cs, size_t i_dsz,
                        float clamp_scale,
                        bool had_w2,
                        const float* __restrict__ had_w2_signs,
                        cudaTextureObject_t tex16) {
    constexpr int WPB = 4;
    static_assert(R > 0 && (R % 2) == 0 && (128 % (WPB * R)) == 0,
                  "k_tq_moe_w1_grouped_tex requires positive even R dividing 32");
    const int row_base = blockIdx.x * 128;
    if (row_base >= I) return;
    if (groups[blockIdx.y].count <= 0) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ float s_rel[SingleTok ? 1 : 4][128];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x]       = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    reinterpret_cast<uint4*>(s_lut)[threadIdx.x + 128] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x + 128);
    __syncthreads();

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    constexpr int n_ri = 128 / (WPB * R);
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane    = threadIdx.x & 31;
    const size_t rb   = (size_t)(L >> 7) * BLK_BYTES;

    if constexpr (FastCommon) {
        const GpuExpertGroup grp = groups[blockIdx.y];
        if constexpr (SingleTok) {
            const int tok = __ldg(group_tok_ids + grp.tok_offset);
            const uint8_t* xc = latent_img + (size_t)tok * l_cs;

            #pragma unroll 1
            for (int ri = 0; ri < n_ri; ++ri) {
                const int lr0 = ri * (WPB * R) + warp_id * R;
                const uint8_t* wr[R];
                float acc[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    wr[r] = grp.w1_packed + (size_t)(row_base + lr0 + r) * rb;
                    acc[r] = 0.0f;
                }
                warp_dot_tq_tex<KB, R, TexN>(wr, L, s_lut, tex16, xc, lane, acc);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = tq_warp_sum(acc[r]);
                    if (lane == 0) {
                        s_rel[0][lr0 + r] = tq_clamped_relu2(s, clamp_scale);
                    }
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                uint8_t* dst = inter_act_img + (size_t)grp.tok_offset * i_cs;
                const int qblk0 = row_base >> 5;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    tq_store_q8_block_32(s_rel[0][(k << 5) + lane], qblk0 + k, lane, dst, I, i_dsz);
                }
            }
        } else {
            const int cnt = grp.count;
            int ids[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < cnt) ids[t] = __ldg(group_tok_ids + grp.tok_offset + t);
            }

            #pragma unroll 1
            for (int ri = 0; ri < n_ri; ++ri) {
                const int lr0 = ri * (WPB * R) + warp_id * R;
                const uint8_t* wr[R];
                float acc[R][4];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    wr[r] = grp.w1_packed + (size_t)(row_base + lr0 + r) * rb;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
                }
                warp_dot_tq_mt_tex<KB, R, TexN>(wr, L, s_lut, tex16, latent_img, l_cs, ids, cnt, lane, acc);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float s = tq_warp_sum(acc[r][t]);
                            if (lane == 0) {
                                s_rel[t][lr0 + r] = tq_clamped_relu2(s, clamp_scale);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (warp_id < cnt) {
                uint8_t* dst = inter_act_img + (size_t)(grp.tok_offset + warp_id) * i_cs;
                const int qblk0 = row_base >> 5;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    tq_store_q8_block_32(s_rel[warp_id][(k << 5) + lane], qblk0 + k, lane, dst, I, i_dsz);
                }
            }
        }
        return;
    }

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        if constexpr (SingleTok) {
            for (int off = 0; off < grp.count; ++off) {
                const int tok = (group_tok_ids != nullptr)
                    ? __ldg(group_tok_ids + grp.tok_offset + off)
                    : (grp.tok_offset + off);
                const uint8_t* xc = latent_img + (size_t)tok * l_cs;

                #pragma unroll 1
                for (int ri = 0; ri < n_ri; ++ri) {
                    const int lr0 = ri * (WPB * R) + warp_id * R;
                    const uint8_t* wr[R];
                    float acc[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int rr = row_base + lr0 + r;
                        wr[r] = grp.w1_packed + (size_t)((rr < I) ? rr : (I - 1)) * rb;
                        acc[r] = 0.0f;
                    }
                    warp_dot_tq_tex<KB, R, TexN>(wr, L, s_lut, tex16, xc, lane, acc);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float s = tq_warp_sum(acc[r]);
                        if (lane == 0) {
                            const int rr = row_base + lr0 + r;
                            s_rel[0][lr0 + r] = (rr < I) ? tq_clamped_relu2(s, clamp_scale) : 0.0f;
                        }
                    }
                }
                __syncthreads();

                if (warp_id == 0) {
                    float v[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = s_rel[0][(k << 5) + lane];
                    if (had_w2) {
                        if (had_w2_signs != nullptr) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
                            }
                        }
                        tq_fwht128_warp(v, lane);
                    }
                    const int task = grp.tok_offset + off;
                    uint8_t* dst = inter_act_img + (size_t)task * i_cs;
                    const int qblk0 = row_base >> 5;
                    if (had_w2) {
                        tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                        }
                    }
                }
                if (off + 1 < grp.count || g + (int)gridDim.y < n_groups) {
                    __syncthreads();
                }
            }
        } else {
            for (int off = 0; off < grp.count; off += 4) {
                const int cnt = (grp.count - off < 4) ? (grp.count - off) : 4;
                int ids[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        ids[t] = (group_tok_ids != nullptr)
                            ? __ldg(group_tok_ids + grp.tok_offset + off + t)
                            : (grp.tok_offset + off + t);
                    }
                }

                #pragma unroll 1
                for (int ri = 0; ri < n_ri; ++ri) {
                    const int lr0 = ri * (WPB * R) + warp_id * R;
                    const uint8_t* wr[R];
                    float acc[R][4];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int rr = row_base + lr0 + r;
                        wr[r] = grp.w1_packed + (size_t)((rr < I) ? rr : (I - 1)) * rb;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
                    }
                    warp_dot_tq_mt_tex<KB, R, TexN>(wr, L, s_lut, tex16, latent_img, l_cs, ids, cnt, lane, acc);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < cnt) {
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const float s = tq_warp_sum(acc[r][t]);
                                if (lane == 0) {
                                    const int rr = row_base + lr0 + r;
                                    s_rel[t][lr0 + r] = (rr < I) ? tq_clamped_relu2(s, clamp_scale) : 0.0f;
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                if (warp_id < cnt) {
                    float v[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = s_rel[warp_id][(k << 5) + lane];
                    if (had_w2) {
                        if (had_w2_signs != nullptr) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                v[k] *= __ldg(had_w2_signs + row_base + (k << 5) + lane);
                            }
                        }
                        tq_fwht128_warp(v, lane);
                    }
                    const int task = grp.tok_offset + off + warp_id;
                    uint8_t* dst = inter_act_img + (size_t)task * i_cs;
                    const int qblk0 = row_base >> 5;
                    if (had_w2) {
                        tq_store_q8_block_128(v, qblk0, lane, dst, I, i_dsz);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                        }
                    }
                }
                if (off + 4 < grp.count || g + (int)gridDim.y < n_groups) {
                    __syncthreads();
                }
            }
        }
    }
}

template <int KB, int R, int TexN, bool SingleTok = false>
__global__ void __launch_bounds__((R == 4) ? 128 : 256, (R == 4) ? 4 : 2)
k_tq_moe_w2_grouped_tex(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I,
                        size_t i_cs,
                        cudaTextureObject_t tex16) {
    constexpr int NT  = (R == 4) ? 128 : 256;
    constexpr int WPB = NT >> 5;
    static_assert(R > 0 && (R % 2) == 0, "k_tq_moe_w2_grouped_tex requires positive even R");
    static_assert(NT == 128 || NT == 256, "k_tq_moe_w2_grouped_tex assumes 128 or 256 threads per block");
    static_assert((256 % NT) == 0 && WPB * R == 16,
                  "k_tq_moe_w2_grouped_tex assumes NT divides 256 and 16 output rows per block");
    const int block_row0 = blockIdx.x * (WPB * R);
    if (block_row0 >= L) return;
    if (groups[blockIdx.y].count <= 0) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    for (int i = threadIdx.x; i < 256; i += NT) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + i);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = block_row0 + warp_id * R;
    if (row0 >= L) return;

    constexpr size_t BLK_BYTES = 2u + 4u * (size_t)KB;
    const size_t rb = (size_t)(I >> 7) * BLK_BYTES;

    const GpuExpertGroup grp = groups[blockIdx.y];
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = grp.w2_packed + (size_t)(row0 + r) * rb;
    }
    if constexpr (SingleTok) {
        const int idx = grp.tok_offset;
        const int tok = __ldg(group_tok_ids + idx);
        const float wt = __ldg(group_weights + idx);
        const uint8_t* xb = inter_act_img + (size_t)idx * i_cs;
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        warp_dot_tq_tex<KB, R, TexN>(wr, I, s_lut, tex16, xb, lane, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float s = tq_warp_sum(acc[r]);
            if (lane == 0) {
                atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
            }
        }
    } else {
        const int cnt = grp.count;
        int ids[4] = {0, 0, 0, 0};
        int toks[4] = {0, 0, 0, 0};
        float wts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                ids[t]  = grp.tok_offset + t;
                toks[t] = __ldg(group_tok_ids + ids[t]);
                wts[t]  = __ldg(group_weights + ids[t]);
            }
        }
        float acc[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
        }
        warp_dot_tq_mt_tex<KB, R, TexN>(wr, I, s_lut, tex16, inter_act_img, i_cs, ids, cnt, lane, acc);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = tq_warp_sum(acc[r][t]);
                    if (lane == 0) {
                        atomicAdd(&latent_accum[(int64_t)toks[t] * L + row0 + r], wts[t] * s);
                    }
                }
            }
        }
    }
}
#endif  // !defined(STRATA_USE_HIP)

template <int KB1, int KB2>
void nc_tq_experts_gpu_grouped_dp4a_impl(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    bool force_ref = false,
    int cur_dev = -1,
    bool dynamic_groups = false) {
    if (latent_in != nullptr) {
        nc_tq_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim,
                                    had_w1, d_had_w1_signs, stream);
    }
    const size_t l_cs = nc_act_img_col_bytes(latent_dim);
    const bool direct_gather = ((size_t)8 * l_cs <= 8192u) && ((l_cs & 15u) == 0u);
    const uint8_t* w1_lat_img = direct_gather ? latent_act_scratch : grouped_latent_scratch;
    const int32_t* w1_tok_ids = direct_gather ? d_group_tok_ids : nullptr;
    if (!direct_gather) {
        const unsigned gy_gather = (unsigned)((total_tasks > 65535) ? 65535 : total_tasks);
        dim3 gg((unsigned)((l_cs / 16 + 127) / 128), gy_gather);
        k_tq_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);
    }

    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    const unsigned gy_grp = (unsigned)((n_groups > 65535) ? 65535 : n_groups);

    static const bool tq_fast_on = []() {
        const char* v = std::getenv("STRATA_NC_TQ_FAST");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (tq_fast_on && !force_ref) {
        s_tq_fast_launches.fetch_add(1, std::memory_order_relaxed);
        const bool all_single = !dynamic_groups && (total_tasks == n_groups);
#if !defined(STRATA_USE_HIP)
        if (n_groups <= 65535 && (all_single || (n_tokens > 0 && n_tokens <= 4))) {
            // Precondition: the current CUDA device must be the device that owns stream.
            int dev_id = cur_dev;
            if (dev_id >= 0 || cudaGetDevice(&dev_id) == cudaSuccess) {
                if (nc_tq_tex_enabled(dev_id)) {
                    const cudaTextureObject_t tex16 = tq_lut_tex_cache().get(dev_id, stream);
                    if (tex16 != 0) {
                        s_tq_tex_launches.fetch_add(1, std::memory_order_relaxed);
                        dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
                        dim3 g2((unsigned)((latent_dim + 15) / 16), gy_grp);
                        const bool fast_w1 = (w1_tok_ids != nullptr) && !had_w2;
                        if (all_single) {
                            if (fast_w1) {
                                k_tq_moe_w1_grouped_tex<KB1, 4, 3, true, true><<<g1, 128, 0, stream>>>(
                                    w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
                                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs, tex16);
                            } else {
                                k_tq_moe_w1_grouped_tex<KB1, 4, 3, true, false><<<g1, 128, 0, stream>>>(
                                    w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
                                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs, tex16);
                            }
                            k_tq_moe_w2_grouped_tex<KB2, 4, 3, true><<<g2, 128, 0, stream>>>(
                                inter_act_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                                latent_dim, inter_dim, i_cs, tex16);
                        } else {
                            if (fast_w1) {
                                k_tq_moe_w1_grouped_tex<KB1, 4, 2, false, true><<<g1, 128, 0, stream>>>(
                                    w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
                                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs, tex16);
                            } else {
                                k_tq_moe_w1_grouped_tex<KB1, 4, 2, false, false><<<g1, 128, 0, stream>>>(
                                    w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
                                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs, tex16);
                            }
                            k_tq_moe_w2_grouped_tex<KB2, 4, 2, false><<<g2, 128, 0, stream>>>(
                                inter_act_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                                latent_dim, inter_dim, i_cs, tex16);
                        }
                        return;
                    }
                }
            }
        }
#endif
        if (all_single) {
            dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
            k_tq_moe_w1_grouped_1tok<KB1><<<g1, 128, 0, stream>>>(
                w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
                latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

            dim3 g2((unsigned)((latent_dim + 15) / 16), gy_grp);
            k_tq_moe_w2_grouped_1tok<KB2><<<g2, 256, 0, stream>>>(
                inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, i_cs);
            return;
        }
        dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
        k_tq_moe_w1_grouped_fast<KB1><<<g1, 256, 0, stream>>>(
            w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
            latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

        dim3 g2((unsigned)((latent_dim + 7) / 8), gy_grp);
        k_tq_moe_w2_grouped<KB2><<<g2, 256, 0, stream>>>(
            inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim, i_cs);
        return;
    }

    dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
    k_tq_moe_w1_grouped<KB1><<<g1, 256, 0, stream>>>(
        w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
        latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

    dim3 g2((unsigned)((latent_dim + 7) / 8), gy_grp);
    k_tq_moe_w2_grouped<KB2><<<g2, 256, 0, stream>>>(
        inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim, i_cs);
}

std::atomic<uint64_t> s_tq_imma_launches{0};

#if !defined(STRATA_USE_HIP)
template <int KB1, int KB2>
bool nc_tq_imma_bin_ok_impl(int dev) noexcept {
    static std::atomic<int8_t> s_imma_bin_ok[32];
    if (dev < 0 || dev >= 32 || nc_device_sm_version(dev) < 75) return false;
    int8_t bin_ok = s_imma_bin_ok[dev].load(std::memory_order_relaxed);
    if (bin_ok == 0) {
        cudaFuncAttributes a1{}, a2{};
        const cudaError_t q1 = cudaFuncGetAttributes(&a1, k_tq_moe_w1_grouped_imma<KB1, false, false>);
        const cudaError_t q2 = cudaFuncGetAttributes(&a2, k_tq_moe_w2_grouped_imma<KB2, false, false>);
        if (q1 == cudaSuccess && q2 == cudaSuccess &&
            a1.binaryVersion >= 75 && a2.binaryVersion >= 75 &&
            a1.ptxVersion >= 75 && a2.ptxVersion >= 75) {
            bin_ok = 1;
        } else {
            if (q1 != cudaSuccess || q2 != cudaSuccess) (void)cudaGetLastError();
            bin_ok = -1;
        }
        s_imma_bin_ok[dev].store(bin_ok, std::memory_order_relaxed);
    }
    return bin_ok > 0;
}
#endif

template <int KB1, int KB2, bool DynamicGroups = false>
void nc_tq_experts_gpu_grouped_impl(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    if (latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 127) != 0) {
        std::fprintf(stderr, "[nc] ERROR: nc_tq_experts_gpu_grouped requires positive latent_dim (%d) and inter_dim (%d) %% 128 == 0\n",
                     latent_dim, inter_dim);
        return;
    }

#if !defined(STRATA_USE_HIP)
    // Prefer 64 KiB shared memory carveout on sm_75+ for both DP4A and IMMA grouped kernels.
    static std::atomic<uint32_t> s_carveout_done{0u};
    int dev = -1;
    bool use_imma = false;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
        const uint32_t bit = 1u << (unsigned)dev;
        if ((s_carveout_done.load(std::memory_order_relaxed) & bit) == 0u) {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
                                    cap_status != cudaStreamCaptureStatusNone);
            if (!capturing) {
                const cudaError_t errs[] = {
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped<KB1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped<KB2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_imma<KB1, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_imma<KB1, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_imma<KB1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_imma<KB1, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_imma<KB2, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_imma<KB2, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_imma<KB2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_imma<KB2, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_1tok<KB1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_1tok<KB2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_fast<KB1>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_tex<KB1, 4, 3, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_tex<KB1, 4, 3, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_tex<KB2, 4, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_tex<KB1, 4, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                    cudaFuncSetAttribute(k_tq_moe_w1_grouped_tex<KB1, 4, 2, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                    cudaFuncSetAttribute(k_tq_moe_w2_grouped_tex<KB2, 4, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1),
                };
                // Mark attempted even if any attribute call failed so unsupported devices
                // do not repeat failing cudaFuncSetAttribute calls on every dispatch.
                s_carveout_done.fetch_or(bit, std::memory_order_relaxed);
                for (cudaError_t e : errs) {
                    if (e != cudaSuccess) {
                        (void)cudaGetLastError();
                        break;
                    }
                }
            }
        }
        if (!DynamicGroups && n_tokens > 8) {
            use_imma = nc_tq_imma_bin_ok_impl<KB1, KB2>(dev);
        }
    }

    if (use_imma) {
        if (latent_in != nullptr) {
            nc_tq_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim,
                                        had_w1, d_had_w1_signs, stream);
        }
        const size_t l_cs   = nc_act_img_col_bytes(latent_dim);
        const size_t i_dsz  = nc_act_img_dsz(inter_dim);
        const size_t i_cs   = nc_act_img_col_bytes(inter_dim);
        const unsigned gy_grp = (unsigned)((n_groups > 65535) ? 65535 : n_groups);

        const dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
        const dim3 g2((unsigned)((latent_dim + 63) / 64), gy_grp), g2w((unsigned)(latent_dim >> 7), gy_grp);
        const bool wide = n_tokens > 32;  // a group cannot hold more tokens than the piece
        if (had_w1) {
            k_tq_moe_w1_grouped_imma<KB1, false, true><<<g1, 256, 0, stream>>>(
                latent_act_scratch, d_groups, d_group_tok_ids, n_groups, inter_act_scratch,
                latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);
            if (wide) {
                k_tq_moe_w1_grouped_imma<KB1, true, true><<<g1, 256, 0, stream>>>(
                    latent_act_scratch, d_groups, d_group_tok_ids, n_groups, inter_act_scratch,
                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);
            }
        } else {
            k_tq_moe_w1_grouped_imma<KB1, false, false><<<g1, 256, 0, stream>>>(
                latent_act_scratch, d_groups, d_group_tok_ids, n_groups, inter_act_scratch,
                latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);
            if (wide) {
                k_tq_moe_w1_grouped_imma<KB1, true, false><<<g1, 256, 0, stream>>>(
                    latent_act_scratch, d_groups, d_group_tok_ids, n_groups, inter_act_scratch,
                    latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);
            }
        }
        if (had_w2) {
            k_tq_moe_w2_grouped_imma<KB2, false, true><<<g2, 128, 0, stream>>>(
                inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, i_cs);
            if (wide) {
                k_tq_moe_w2_grouped_imma<KB2, true, true><<<g2w, 256, 0, stream>>>(
                    inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
                    latent_dim, inter_dim, i_cs);
            }
        } else {
            k_tq_moe_w2_grouped_imma<KB2, false, false><<<g2, 128, 0, stream>>>(
                inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim, i_cs);
            if (wide) {
                k_tq_moe_w2_grouped_imma<KB2, true, false><<<g2w, 256, 0, stream>>>(
                    inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
                    latent_dim, inter_dim, i_cs);
            }
        }
        s_tq_imma_launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif

#if !defined(STRATA_USE_HIP)
    const int dp4a_dev = dev;
#else
    const int dp4a_dev = -1;
#endif
    nc_tq_experts_gpu_grouped_dp4a_impl<KB1, KB2>(
        latent_in, n_tokens, d_groups, n_groups, total_tasks,
        d_group_tok_ids, d_group_weights,
        latent_act_scratch, grouped_latent_scratch, inter_act_scratch, latent_accum,
        latent_dim, inter_dim, clamp_scale,
        had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream, false, dp4a_dev, DynamicGroups);
}

template <int KB1, int KB2>
constexpr NcTqDispatch make_tq_dispatch() noexcept {
    return NcTqDispatch{
        &nc_tq_experts_gpu_batched_impl<KB1, KB2>,
        &nc_tq_experts_gpu_grouped_impl<KB1, KB2, false>,
        &nc_tq_experts_gpu_grouped_impl<KB1, KB2, true>
    };
}

}  // namespace

NcTqDispatch nc_tq_resolve_dispatch(NcQuantType w1_qtype, NcQuantType w2_qtype) noexcept {
    const int k1 = nc_qtype_tq_kbits(w1_qtype);
    const int k2 = nc_qtype_tq_kbits(w2_qtype);
#if defined(STRATA_USE_HIP)
    if (k1 == 8 && k2 == 8) return make_tq_dispatch<8, 8>();
    return NcTqDispatch{};
#else
    switch ((k1 << 4) | k2) {
        case (6 << 4) | 6: return make_tq_dispatch<6, 6>();
        case (6 << 4) | 7: return make_tq_dispatch<6, 7>();
        case (6 << 4) | 8: return make_tq_dispatch<6, 8>();
        case (7 << 4) | 6: return make_tq_dispatch<7, 6>();
        case (7 << 4) | 7: return make_tq_dispatch<7, 7>();
        case (7 << 4) | 8: return make_tq_dispatch<7, 8>();
        case (8 << 4) | 6: return make_tq_dispatch<8, 6>();
        case (8 << 4) | 7: return make_tq_dispatch<8, 7>();
        case (8 << 4) | 8: return make_tq_dispatch<8, 8>();
        default:           return NcTqDispatch{};
    }
#endif
}

uint64_t nc_tq_imma_launches() noexcept { return s_tq_imma_launches.load(std::memory_order_relaxed); }
uint64_t nc_tq_fast_launches() noexcept { return s_tq_fast_launches.load(std::memory_order_relaxed); }
uint64_t nc_tq_batched_t1_launches() noexcept { return s_tq_batched_t1_launches.load(std::memory_order_relaxed); }
void nc_tq_warm_tex(cudaStream_t stream) noexcept {
#if !defined(STRATA_USE_HIP)
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess && nc_tq_tex_enabled(dev)) (void)nc_tq_get_lut_tex(dev, stream);
#else
    (void)stream;
#endif
}
uint64_t nc_tq_tex_launches() noexcept { return s_tq_tex_launches.load(std::memory_order_relaxed); }
void nc_tq_set_tex_override(int mode) noexcept { s_tq_tex_override.store(mode, std::memory_order_relaxed); }
bool nc_tq_tex_cache_ready(int dev) noexcept {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    return tq_lut_tex_cache().is_ready(dev);
#endif
}

void nc_tq_experts_gpu_batched(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype,
    NcQuantType w2_qtype) {
    const NcTqDispatch disp = nc_tq_resolve_dispatch(w1_qtype, w2_qtype);
    if (!disp.valid()) {
        std::fprintf(stderr, "[nc] ERROR: unsupported GPU trellis pair (%s, %s)\n",
                     nc_qtype_name(w1_qtype), nc_qtype_name(w2_qtype));
        return;
    }
    disp.batched(latent_in, n_tokens, d_w1_ptrs, d_w2_ptrs, d_tok_idx, d_weights,
                 latent_act_scratch, inter_act_scratch, latent_accum,
                 n_tasks, latent_dim, inter_dim, clamp_scale,
                 had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream);
}

void nc_tq_experts_gpu_grouped(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype,
    NcQuantType w2_qtype,
    bool dynamic_groups) {
    const NcTqDispatch disp = nc_tq_resolve_dispatch(w1_qtype, w2_qtype);
    if (!disp.valid()) {
        std::fprintf(stderr, "[nc] ERROR: unsupported GPU trellis pair (%s, %s)\n",
                     nc_qtype_name(w1_qtype), nc_qtype_name(w2_qtype));
        return;
    }
    NcTqGroupedFn fn = dynamic_groups ? disp.grouped_dyn : disp.grouped;
    fn(latent_in, n_tokens, d_groups, n_groups, total_tasks,
       d_group_tok_ids, d_group_weights,
       latent_act_scratch, grouped_latent_scratch, inter_act_scratch, latent_accum,
       latent_dim, inter_dim, clamp_scale,
       had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream);
}

void nc_tq_experts_gpu_grouped_ref(
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs,
    cudaStream_t stream,
    NcQuantType w1_qtype,
    NcQuantType w2_qtype) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    if (latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 127) != 0) return;
    const int k1 = nc_qtype_tq_kbits(w1_qtype);
    const int k2 = nc_qtype_tq_kbits(w2_qtype);
#if defined(STRATA_USE_HIP)
    if (k1 == 8 && k2 == 8) {
        nc_tq_experts_gpu_grouped_dp4a_impl<8, 8>(
            latent_in, n_tokens, d_groups, n_groups, total_tasks,
            d_group_tok_ids, d_group_weights,
            latent_act_scratch, grouped_latent_scratch, inter_act_scratch, latent_accum,
            latent_dim, inter_dim, clamp_scale,
            had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream, true, -1);
    }
    return;
#else
    auto call = [&](auto fn) {
        fn(latent_in, n_tokens, d_groups, n_groups, total_tasks,
           d_group_tok_ids, d_group_weights,
           latent_act_scratch, grouped_latent_scratch, inter_act_scratch, latent_accum,
           latent_dim, inter_dim, clamp_scale,
           had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream, true, -1, false);
    };
    switch ((k1 << 4) | k2) {
        case (6 << 4) | 6: call(&nc_tq_experts_gpu_grouped_dp4a_impl<6, 6>); return;
        case (6 << 4) | 7: call(&nc_tq_experts_gpu_grouped_dp4a_impl<6, 7>); return;
        case (6 << 4) | 8: call(&nc_tq_experts_gpu_grouped_dp4a_impl<6, 8>); return;
        case (7 << 4) | 6: call(&nc_tq_experts_gpu_grouped_dp4a_impl<7, 6>); return;
        case (7 << 4) | 7: call(&nc_tq_experts_gpu_grouped_dp4a_impl<7, 7>); return;
        case (7 << 4) | 8: call(&nc_tq_experts_gpu_grouped_dp4a_impl<7, 8>); return;
        case (8 << 4) | 6: call(&nc_tq_experts_gpu_grouped_dp4a_impl<8, 6>); return;
        case (8 << 4) | 7: call(&nc_tq_experts_gpu_grouped_dp4a_impl<8, 7>); return;
        case (8 << 4) | 8: call(&nc_tq_experts_gpu_grouped_dp4a_impl<8, 8>); return;
        default:
            std::fprintf(stderr, "[nc] ERROR: unsupported GPU trellis pair (%s, %s)\n",
                         nc_qtype_name(w1_qtype), nc_qtype_name(w2_qtype));
            return;
    }
#endif
}

template <int KB>
static void tq_batched_ref_kb(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    uint8_t* latent_act_scratch, uint8_t* inter_act_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs, cudaStream_t stream) {
    if (n_tasks <= 0 || latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 127) != 0) return;
    if (latent_in != nullptr) {
        nc_tq_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim,
                                    had_w1, d_had_w1_signs, stream);
    }
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    const unsigned gy  = (unsigned)((n_tasks > 65535) ? 65535 : n_tasks);
    dim3 g1((unsigned)(inter_dim >> 7), gy);
    k_tq_moe_w1_batched<KB, true><<<g1, 256, 0, stream>>>(
        latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
        n_tasks, latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);
    dim3 g2((unsigned)((latent_dim + 7) / 8), gy);
    k_tq_moe_w2_batched<KB, true><<<g2, 128, 0, stream>>>(
        inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum,
        n_tasks, latent_dim, inter_dim, i_cs);
}

void nc_tq_experts_gpu_batched_ref(
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    uint8_t* latent_act_scratch, uint8_t* inter_act_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs, cudaStream_t stream) {
    tq_batched_ref_kb<8>(latent_in, n_tokens, d_w1_ptrs, d_w2_ptrs, d_tok_idx, d_weights, latent_act_scratch, inter_act_scratch, latent_accum,
                         n_tasks, latent_dim, inter_dim, clamp_scale, had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream);
}

// The same for the 6-, 7- and 8-bit types (tests).
void nc_tq_experts_gpu_batched_ref_qt(
    NcQuantType qt, const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    uint8_t* latent_act_scratch, uint8_t* inter_act_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    bool had_w1, const float* d_had_w1_signs,
    bool had_w2, const float* d_had_w2_signs, cudaStream_t stream) {
    const auto fn = qt == NcQuantType::TQK6 ? tq_batched_ref_kb<6> : qt == NcQuantType::TQK7 ? tq_batched_ref_kb<7> : tq_batched_ref_kb<8>;
    fn(latent_in, n_tokens, d_w1_ptrs, d_w2_ptrs, d_tok_idx, d_weights, latent_act_scratch, inter_act_scratch, latent_accum,
       n_tasks, latent_dim, inter_dim, clamp_scale, had_w1, d_had_w1_signs, had_w2, d_had_w2_signs, stream);
}

}  // namespace strata::nemochonk
