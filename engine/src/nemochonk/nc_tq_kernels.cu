// engine/src/nemochonk/nc_tq_kernels.cu - CUDA DP4A TQ2_T (GGUF type 144) + Prism Hadamard-128
// batched (decode) and grouped (prefill) MoE expert kernels for Mistral 5 NemoChonk (sm_75+).
#include "nc_tq_kernels.cuh"
#include "nc_tq_device.cuh"

#include <cstdio>
#include <cstring>

namespace strata::nemochonk {

namespace {

// ============================================================================
// 4. Grouped (Prefill / Multi-token) TQ2_T MoE Kernels
//    Decodes each TQ2_T weight block once across up to 8 tokens per expert group.
// ============================================================================
__global__ void __launch_bounds__(256, 2)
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

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ uint4 s_xb_u4[512];   // 8 KiB activation cache (8 * 960 B for Nano L=768)
    __shared__ float s_rel[8][128];  // 4 KiB intermediate tile

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const size_t rb = (size_t)(L >> 7) * 34u;
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];

        for (int off = 0; off < grp.count; off += 8) {
            const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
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
                    if (use_smem) {
                        warp_dot_tq2_t<8, 1, true>(wr, L, s_lut, s_xb, l_cs, nc, lane, acc);
                    } else {
                        warp_dot_tq2_t<8, 1, false>(wr, L, s_lut, xb_g, l_cs, nc, lane, acc);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < nc) {
                            const float s = tq_warp_sum(acc[0][j]);
                            if (lane == 0) {
                                s_rel[j][local_r] = tq_clamped_relu2(s, clamp_scale);
                            }
                        }
                    }
                } else if (lane == 0) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < nc) s_rel[j][local_r] = 0.0f;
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
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    tq_store_q8_block_32(v[k], qblk0 + k, lane, dst, I, i_dsz);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 2)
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

    __shared__ alignas(16) uint16_t s_lut[2048];
    // 9 KiB tiled smem: 8 tokens x (1024 B int8 q + 128 B float d) = 8 * 1152 B = 9216 B = 576 uint4
    __shared__ uint4 s_tile_u4[576];

    reinterpret_cast<uint4*>(s_lut)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(tq_lut_i8) + threadIdx.x);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const int row     = block_row0 + warp_id;
    const size_t rb = (size_t)(I >> 7) * 34u;
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const GpuExpertGroup grp = groups[g];
        const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

        for (int off = 0; off < grp.count; off += 8) {
            const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
            const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * i_cs;
            float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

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
                    const uint8_t* wr[1] = { row_base_ptr + (size_t)(k0 >> 7) * 34u };
                    warp_dot_tq2_t<8, 1, true>(wr, k_tile, s_lut, s_tile, tile_cs, nc, lane, acc);
                }
                __syncthreads();
            }

            if (row < L) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        const float s = tq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            const int idx = grp.tok_offset + off + j;
                            atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                        }
                    }
                }
            }
        }
    }
}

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

    dim3 g1((unsigned)(inter_dim >> 7), gy);
    k_tq_moe_w1_batched<<<g1, 256, 0, stream>>>(
        latent_act_scratch, d_w1_ptrs, d_tok_idx, inter_act_scratch,
        n_tasks, latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

    dim3 g2((unsigned)((latent_dim + 7) / 8), gy);
    k_tq_moe_w2_batched<<<g2, 128, 0, stream>>>(
        inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum,
        n_tasks, latent_dim, inter_dim, i_cs);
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
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    if (latent_dim <= 0 || inter_dim <= 0 || (latent_dim & 127) != 0 || (inter_dim & 127) != 0) {
        std::fprintf(stderr, "[nc] ERROR: nc_tq_experts_gpu_grouped requires positive latent_dim (%d) and inter_dim (%d) %% 128 == 0\n",
                     latent_dim, inter_dim);
        return;
    }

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

    dim3 g1((unsigned)(inter_dim >> 7), gy_grp);
    k_tq_moe_w1_grouped<<<g1, 256, 0, stream>>>(
        w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_act_scratch,
        latent_dim, inter_dim, l_cs, i_cs, i_dsz, clamp_scale, had_w2, d_had_w2_signs);

    dim3 g2((unsigned)((latent_dim + 7) / 8), gy_grp);
    k_tq_moe_w2_grouped<<<g2, 256, 0, stream>>>(
        inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim, i_cs);
}

}  // namespace strata::nemochonk
