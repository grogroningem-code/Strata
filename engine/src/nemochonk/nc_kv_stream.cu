// engine/src/nemochonk/nc_kv_stream.cu - Relevance-based resident K/V cache streaming for NemoChonk.
//
// Targets sm_75 (RTX 2080 Ti), sm_89+, and STRATA_USE_HIP.
#include "nc_kv_stream.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {
namespace {

constexpr int RT = 256;  // 8 warps: lightweight on sm_75/sm_89, works cleanly with small pools via step = min(n, RT)

inline size_t align_up16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

inline size_t align_up_pow2(size_t n, size_t a) noexcept {
    return (a > 0) ? ((n + a - 1u) & ~(a - 1u)) : n;
}

inline size_t gcd_size(size_t a, size_t b) noexcept {
    while (b != 0) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1u;
}

inline size_t host_page_size() noexcept {
#ifndef _WIN32
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps > 0 && (ps & (ps - 1)) == 0) return static_cast<size_t>(ps);
#endif
    return 4096u;
}

// Block-wide exclusive prefix sum of one int per thread (RT = 256 threads = 8 warps).
__device__ __forceinline__ int nc_block_scan_256(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;  // 0..7
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = (lane < 8) ? warp_sums[lane] : 0;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, t, o);
            if (lane >= o) t += y;
        }
        if (lane < 8) warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[7];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__global__ void __launch_bounds__(RT) k_nc_kv_resolve(NcKvStreamMap m,
                                                      const int32_t* __restrict__ sparse_idx,
                                                      int pos_start, int n_q, int topk) {
    __shared__ int s_nmiss;
    __shared__ int s_hits;
    __shared__ int s_lookups;
    __shared__ int s_cut;
    __shared__ int warp_sums[8];

    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) {
        s_nmiss   = 0;
        s_hits    = 0;
        s_lookups = 0;
    }
    __syncthreads();

    // 1. Mark resident hits with current epoch + ref bit; claim each missing logical row once (-1 -> -2).
    int lookups = 0;
    int hits = 0;
    if (sparse_idx != nullptr) {
        const int total_entries = n_q * topk;
        for (int idx = threadIdx.x; idx < total_entries; idx += RT) {
            const int r = __ldg(sparse_idx + idx);
            if (r < 0 || r >= m.n_rows) continue;
            ++lookups;
            const int sl = m.page_table[r];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl]   = 1;
                ++hits;
            } else if (sl == -1 && atomicCAS(&m.page_table[r], -1, -2) == -1) {
                const int mi = atomicAdd(&s_nmiss, 1);
                if (mi < m.n_slots) {
                    m.miss_block[mi] = r;
                }
            } else {
                ++hits;  // coalesced hit on a row already claimed in this resolve call
            }
        }
    } else {
        for (int q = 0; q < n_q; ++q) {
            const int kv_len = pos_start + q + 1;
            for (int r = threadIdx.x; r < kv_len; r += RT) {
                if (r >= m.n_rows) continue;
                ++lookups;
                const int sl = m.page_table[r];
                if (sl >= 0) {
                    m.slot_stamp[sl] = epoch;
                    m.slot_ref[sl]   = 1;
                    ++hits;
                } else if (sl == -1 && atomicCAS(&m.page_table[r], -1, -2) == -1) {
                    const int mi = atomicAdd(&s_nmiss, 1);
                    if (mi < m.n_slots) {
                        m.miss_block[mi] = r;
                    }
                } else {
                    ++hits;
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    if (hits > 0)    atomicAdd(&s_hits, hits);
    __syncthreads();

    // 2. CLOCK sweep: pick one victim VRAM slot per miss.
    //    `step = min(n, RT)` ensures every active thread inspects a distinct slot even when n < RT.
    const int raw_need = s_nmiss;
    const int n        = m.n_slots;
    const int need     = (raw_need < n) ? raw_need : n;
    const int step     = (n < RT) ? n : RT;
    int hand = m.ctl[1];
    int got  = 0;

    for (int scanned = 0; got < need && scanned < 3 * n; scanned += step) {
        const bool active = (threadIdx.x < step);
        const int  j      = active ? (int)(((long long)hand + threadIdx.x) % n) : 0;
        const bool mine   = active && (m.slot_stamp[j] == epoch);
        const bool cand   = active && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);

        int total = 0;
        const int rank = nc_block_scan_256(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;

        if (threadIdx.x == 0) s_cut = step;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();

        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;  // prevent re-selection on wrap-around
        } else if (active && threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += (total < want) ? total : want;
        hand = (int)(((long long)hand + cut) % n);
        __syncthreads();
    }

    // 3. Re-point page_table and slot metadata; copy kernel fills the slots.
    const int placed = (got < need) ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int r = m.miss_block[k];
        if (k >= placed) {
            m.page_table[r] = -1;
            continue;
        }
        const int sl  = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = r;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl]   = 1;
        m.page_table[r]  = sl;
    }

    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long)placed;     // misses
        c[1] += (unsigned long long)s_lookups;  // rows_selected
        c[2] += 1ull;                           // resolve calls
        c[3] += (unsigned long long)s_hits;     // hits (counted directly on device)
    }
}

// Grid-stride 16-byte vectorized copy of missed rows from pinned host RAM to VRAM resident pool.
__global__ void k_nc_kv_copy(NcKvStreamMap m, NcKvCopyRuns r) {
    const int need = m.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long row = m.miss_block[k];
        const long long sl  = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const int n_u4 = r.len[a] >> 4;
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + row * (long long)r.len[a]);
            uint4*       dst = reinterpret_cast<uint4*>(r.dst[a] + sl * (long long)r.len[a]);
            for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

__global__ void k_nc_kv_reset(NcKvStreamMap m) {
    const long long i0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long st = (long long)gridDim.x * blockDim.x;
    for (long long i = i0; i < (long long)m.n_rows; i += st) {
        m.page_table[i] = -1;
    }
    for (long long i = i0; i < (long long)m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i]   = 0;
    }
    if (i0 < kNcKvCtlInts) {
        m.ctl[i0] = 0;
    }
}

__global__ void k_nc_kv_zero_counters(int32_t* ctl) {
    if (threadIdx.x == 0) {
        ctl[3] = 0;
        for (int i = 4; i < kNcKvCtlInts; ++i) {
            ctl[i] = 0;
        }
    }
}

}  // namespace

bool nc_kv_pinned_alloc(size_t bytes, NcPinnedHostBuf& out, std::string& err) {
    out = NcPinnedHostBuf{};
    if (bytes == 0) return true;

    auto try_host_alloc = [&](size_t n, cudaError_t& last_err) -> bool {
        void* p = nullptr;
        last_err = cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable);
        if (last_err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        void* dp = nullptr;
        last_err = cudaHostGetDevicePointer(&dp, p, 0);
        if (last_err != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFreeHost(p);
            return false;
        }
        out.ptr          = static_cast<uint8_t*>(p);
        out.dev_ptr      = static_cast<uint8_t*>(dp);
        out.bytes        = n;
        out.pinned_bytes = n;
        out.via_register = false;
        return true;
    };

#ifndef _WIN32
    auto try_mmap_register = [&](size_t n, cudaError_t& last_err) -> bool {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
            last_err = cudaErrorMemoryAllocation;
            return false;
        }
        last_err = cudaHostRegister(m, n, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (last_err != cudaSuccess) {
            (void)cudaGetLastError();
            munmap(m, n);
            return false;
        }
        void* dp = nullptr;
        last_err = cudaHostGetDevicePointer(&dp, m, 0);
        if (last_err != cudaSuccess) {
            (void)cudaGetLastError();
            cudaHostUnregister(m);
            munmap(m, n);
            return false;
        }
        out.ptr          = static_cast<uint8_t*>(m);
        out.dev_ptr      = static_cast<uint8_t*>(dp);
        out.bytes        = n;
        out.pinned_bytes = n;
        out.via_register = true;
        return true;
    };

    static const bool register_first = [] {
        const char* e = std::getenv("STRATA_KV_HOST_REGISTER");
        if (e != nullptr && (e[0] == '0' || e[0] == '1')) return e[0] == '1';
        return access("/dev/dxg", F_OK) == 0;  // WSL2: cudaHostAllocMapped is capped around ~1 GiB
    }();

    cudaError_t e1 = cudaSuccess, e2 = cudaSuccess;
    if (register_first) {
        if (try_mmap_register(bytes, e1)) return true;
        if (try_host_alloc(bytes, e2)) return true;
    } else {
        if (try_host_alloc(bytes, e1)) return true;
        if (try_mmap_register(bytes, e2)) return true;
    }
    char msg[512];
    std::snprintf(msg, sizeof(msg),
                  "Failed to pin %.2f MiB of host RAM for --kv-resident KV cache (%s; fallback: %s). "
                  "Check available host RAM, memlock ulimit (ulimit -l), or reduce --ctx / --parallel.",
                  static_cast<double>(bytes) / (1024.0 * 1024.0),
                  cudaGetErrorString(e1), cudaGetErrorString(e2));
    err = msg;
    return false;
#else
    cudaError_t e1 = cudaSuccess;
    if (try_host_alloc(bytes, e1)) return true;
    char msg[512];
    std::snprintf(msg, sizeof(msg),
                  "Failed to pin %.2f MiB of host RAM for --kv-resident KV cache (%s). "
                  "Check available host RAM or reduce --ctx / --parallel.",
                  static_cast<double>(bytes) / (1024.0 * 1024.0),
                  cudaGetErrorString(e1));
    err = msg;
    return false;
#endif
}

bool nc_kv_lazy_supported(const int* gpu_ids, int n_gpus, std::string& reason) {
    reason.clear();
#ifdef _WIN32
    (void)gpu_ids;
    (void)n_gpus;
    reason = "Windows/WDDM does not preserve host virtual addresses across chunked cudaHostRegister calls";
    return false;
#else
    if (!gpu_ids || n_gpus <= 0) {
        reason = "no CUDA devices specified";
        return false;
    }
    for (int i = 0; i < n_gpus; ++i) {
        int attr = 0;
        const cudaError_t ce = cudaDeviceGetAttribute(&attr, cudaDevAttrCanUseHostPointerForRegisteredMem, gpu_ids[i]);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            reason = "GPU " + std::to_string(gpu_ids[i]) + " cudaDeviceGetAttribute failed (" +
                     cudaGetErrorString(ce) + ")";
            return false;
        }
        if (attr == 0) {
            reason = "GPU " + std::to_string(gpu_ids[i]) + " reports cudaDevAttrCanUseHostPointerForRegisteredMem=0";
            return false;
        }
    }
    return true;
#endif
}

size_t nc_kv_lazy_row_align(const size_t* row_bytes, int n_regions) {
    const size_t ps = host_page_size();
    size_t align = 1u;
    if (!row_bytes || n_regions <= 0) return align;
    for (int r = 0; r < n_regions; ++r) {
        if (row_bytes[r] == 0) continue;
        const size_t step = ps / gcd_size(ps, row_bytes[r]);
        align = (align / gcd_size(align, step)) * step;
    }
    return align;
}

bool nc_kv_pinned_reserve_lazy(int max_rows, int chunk_rows, const size_t* row_bytes, int n_regions,
                               NcPinnedHostBuf& out, std::string& err) {
    out = NcPinnedHostBuf{};
#ifdef _WIN32
    (void)max_rows; (void)chunk_rows; (void)row_bytes; (void)n_regions;
    err = "lazy host KV reservation is only supported on Linux";
    return false;
#else
    if (max_rows <= 0 || !row_bytes || n_regions < 1 || n_regions > 3) {
        err = "nc_kv_pinned_reserve_lazy: invalid arguments";
        return false;
    }
    const size_t ps = host_page_size();
    const size_t row_align = nc_kv_lazy_row_align(row_bytes, n_regions);
    const size_t req_chunk = (chunk_rows > 0) ? static_cast<size_t>(chunk_rows) : row_align;
    const size_t aligned_chunk = ((req_chunk + row_align - 1u) / row_align) * row_align;

    size_t total = 0;
    for (int r = 0; r < n_regions; ++r) {
        out.reg_off[r] = total;
        out.reg_row_bytes[r] = row_bytes[r];
        out.reg_reserved[r] = align_up_pow2(static_cast<size_t>(max_rows) * row_bytes[r], ps);
        total += out.reg_reserved[r];
    }
    if (total == 0) return true;

    void* m = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Failed to reserve %.2f MiB of virtual address space for lazy --kv-resident cache",
                      static_cast<double>(total) / (1024.0 * 1024.0));
        err = msg;
        out = NcPinnedHostBuf{};
        return false;
    }
    out.ptr           = static_cast<uint8_t*>(m);
    out.dev_ptr       = static_cast<uint8_t*>(m);
    out.bytes         = total;
    out.pinned_bytes  = 0;
    out.via_register  = true;
    out.lazy          = true;
    out.max_rows      = max_rows;
    out.chunk_rows    = static_cast<int>(aligned_chunk);
    out.pinned_chunks = 0;
    out.total_chunks  = (max_rows + out.chunk_rows - 1) / out.chunk_rows;
    out.n_regions     = n_regions;
    out.page_size     = ps;
    return true;
#endif
}

bool nc_kv_pinned_ensure_rows(NcPinnedHostBuf& buf, int need_rows, int debug_fail_pos, std::string& err) {
    if (!buf.lazy || need_rows <= 0) return true;
#ifdef _WIN32
    (void)debug_fail_pos; (void)err;
    return true;
#else
    const int clamped = std::min(need_rows, buf.max_rows);
    const int need_chunks = (clamped + buf.chunk_rows - 1) / buf.chunk_rows;
    if (need_chunks <= buf.pinned_chunks) return true;

    const int old_chunks = buf.pinned_chunks;
    for (int c = old_chunks; c < need_chunks; ++c) {
        const int row_start = c * buf.chunk_rows;
        const int rows_in_chunk = std::min(buf.chunk_rows, buf.max_rows - row_start);
        const int row_end = row_start + rows_in_chunk;

        if (debug_fail_pos >= 0 && row_end > debug_fail_pos) {
            nc_kv_pinned_shrink_chunks(buf, old_chunks);
            err = "simulated cudaHostRegister failure";
            return false;
        }

        size_t chunk_pinned = 0;
        for (int r = 0; r < buf.n_regions; ++r) {
            const size_t off = static_cast<size_t>(row_start) * buf.reg_row_bytes[r];
            const size_t len = align_up_pow2(static_cast<size_t>(rows_in_chunk) * buf.reg_row_bytes[r], buf.page_size);
            if (len == 0) continue;
            uint8_t* p = buf.ptr + buf.reg_off[r] + off;

            cudaError_t ce = cudaHostRegister(p, len, cudaHostRegisterPortable | cudaHostRegisterMapped);
            void* dp = nullptr;
            if (ce == cudaSuccess) {
                ce = cudaHostGetDevicePointer(&dp, p, 0);
                if (ce == cudaSuccess && dp != p) {
                    (void)cudaHostUnregister(p);
                    ce = cudaErrorNotSupported;
                } else if (ce != cudaSuccess) {
                    (void)cudaHostUnregister(p);
                }
            }
            if (ce != cudaSuccess) {
                (void)cudaGetLastError();
                for (int prev = r - 1; prev >= 0; --prev) {
                    const size_t poff = static_cast<size_t>(row_start) * buf.reg_row_bytes[prev];
                    const size_t plen = align_up_pow2(static_cast<size_t>(rows_in_chunk) * buf.reg_row_bytes[prev], buf.page_size);
                    if (plen == 0) continue;
                    uint8_t* pp = buf.ptr + buf.reg_off[prev] + poff;
                    (void)cudaHostUnregister(pp);
                    (void)madvise(pp, plen, MADV_DONTNEED);
                }
                nc_kv_pinned_shrink_chunks(buf, old_chunks);
                err = cudaGetErrorString(ce);
                return false;
            }
            chunk_pinned += len;
        }
        buf.pinned_chunks = c + 1;
        buf.pinned_bytes += chunk_pinned;
    }
    return true;
#endif
}

void nc_kv_pinned_shrink_chunks(NcPinnedHostBuf& buf, int target_chunks) {
    if (!buf.lazy || buf.ptr == nullptr) return;
#ifndef _WIN32
    const int tgt = std::max(0, std::min(target_chunks, buf.total_chunks));
    if (tgt >= buf.pinned_chunks) return;
    for (int c = buf.pinned_chunks - 1; c >= tgt; --c) {
        const int row_start = c * buf.chunk_rows;
        const int rows_in_chunk = std::min(buf.chunk_rows, buf.max_rows - row_start);
        for (int r = buf.n_regions - 1; r >= 0; --r) {
            const size_t off = static_cast<size_t>(row_start) * buf.reg_row_bytes[r];
            const size_t len = align_up_pow2(static_cast<size_t>(rows_in_chunk) * buf.reg_row_bytes[r], buf.page_size);
            if (len == 0) continue;
            uint8_t* p = buf.ptr + buf.reg_off[r] + off;
            (void)cudaHostUnregister(p);
            (void)madvise(p, len, MADV_DONTNEED);
            buf.pinned_bytes = (buf.pinned_bytes >= len) ? (buf.pinned_bytes - len) : 0;
        }
    }
    buf.pinned_chunks = tgt;
    (void)cudaGetLastError();
#else
    (void)target_chunks;
#endif
}

void nc_kv_pinned_free(NcPinnedHostBuf& buf) {
    if (buf.ptr == nullptr) return;
#ifndef _WIN32
    if (buf.lazy) {
        nc_kv_pinned_shrink_chunks(buf, 0);
        munmap(buf.ptr, buf.bytes);
    } else if (buf.via_register) {
        (void)cudaHostUnregister(buf.ptr);
        munmap(buf.ptr, buf.bytes);
    } else {
        (void)cudaFreeHost(buf.ptr);
    }
#else
    (void)cudaFreeHost(buf.ptr);
#endif
    buf = NcPinnedHostBuf{};
}

size_t nc_kv_stream_map_bytes(int max_ctx, int n_slots) {
    size_t used = 0;
    used = align_up16(used + (size_t)max_ctx * sizeof(int32_t));   // page_table
    used = align_up16(used + (size_t)n_slots * sizeof(int32_t));   // slot_block
    used = align_up16(used + (size_t)n_slots * sizeof(int32_t));   // slot_stamp
    used = align_up16(used + (size_t)n_slots * sizeof(uint8_t));   // slot_ref
    used = align_up16(used + (size_t)n_slots * sizeof(int32_t));   // miss_block
    used = align_up16(used + (size_t)n_slots * sizeof(int32_t));   // miss_slot
    used = align_up16(used + (size_t)kNcKvCtlInts * sizeof(int32_t));  // ctl
    return used;
}

NcKvStreamMap nc_kv_stream_bind_map(uint8_t* arena, int max_ctx, int n_slots) {
    NcKvStreamMap m{};
    m.n_rows  = max_ctx;
    m.n_slots = n_slots;
    size_t used = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = arena + used;
        used = align_up16(used + bytes);
        return p;
    };
    m.page_table = reinterpret_cast<int32_t*>(take((size_t)max_ctx * sizeof(int32_t)));
    m.slot_block = reinterpret_cast<int32_t*>(take((size_t)n_slots * sizeof(int32_t)));
    m.slot_stamp = reinterpret_cast<int32_t*>(take((size_t)n_slots * sizeof(int32_t)));
    m.slot_ref   = take((size_t)n_slots * sizeof(uint8_t));
    m.miss_block = reinterpret_cast<int32_t*>(take((size_t)n_slots * sizeof(int32_t)));
    m.miss_slot  = reinterpret_cast<int32_t*>(take((size_t)n_slots * sizeof(int32_t)));
    m.ctl        = reinterpret_cast<int32_t*>(take((size_t)kNcKvCtlInts * sizeof(int32_t)));
    return m;
}

void nc_kv_stream_reset(const NcKvStreamMap& m, cudaStream_t stream) {
    if (!m.active()) return;
    k_nc_kv_reset<<<64, 256, 0, stream>>>(m);
}

void nc_kv_stream_zero_counters(const NcKvStreamMap& m, cudaStream_t stream) {
    if (!m.active()) return;
    k_nc_kv_zero_counters<<<1, 1, 0, stream>>>(m.ctl);
}

void nc_kv_stream_resolve(const NcKvStreamMap& m,
                          const NcKvCopyRuns& runs,
                          const int32_t* sparse_idx,
                          int pos_start, int n_q, int topk,
                          cudaStream_t stream) {
    if (!m.active() || n_q <= 0) return;
    k_nc_kv_resolve<<<1, RT, 0, stream>>>(m, sparse_idx, pos_start, n_q, topk);
    k_nc_kv_copy<<<64, 128, 0, stream>>>(m, runs);
}

NcKvStreamCounters nc_kv_stream_read_counters(const NcKvStreamMap& m) {
    NcKvStreamCounters out{};
    if (!m.active() || m.ctl == nullptr) return out;
    int32_t c[kNcKvCtlInts] = {};
    if (cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return out;
    }
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    out.misses         = static_cast<uint64_t>(u[0]);
    out.rows_selected  = static_cast<uint64_t>(u[1]);
    out.calls          = static_cast<uint64_t>(u[2]);
    out.hits           = static_cast<uint64_t>(u[3]);
    out.overflow_count = static_cast<uint32_t>(c[3]);
    return out;
}

bool nc_kv_stage_host_to_scratch(const NcPinnedHostBuf& buf,
                                 const NcKvCopyRuns& runs,
                                 uint8_t* const dst[3],
                                 int n_rows,
                                 cudaStream_t stream) {
    if (n_rows <= 0 || buf.ptr == nullptr || buf.dev_ptr == nullptr || runs.n <= 0 || runs.n > 3) {
        return false;
    }
    if (buf.lazy) {
        if (buf.chunk_rows <= 0) return false;
        const int64_t pinned_rows = std::min<int64_t>(
            static_cast<int64_t>(buf.max_rows),
            static_cast<int64_t>(buf.pinned_chunks) * static_cast<int64_t>(buf.chunk_rows));
        if (static_cast<int64_t>(n_rows) > pinned_rows) return false;
    }
    for (int a = 0; a < runs.n; ++a) {
        if (runs.src[a] == nullptr || dst[a] == nullptr || runs.len[a] <= 0) return false;
        if (runs.src[a] < buf.dev_ptr) return false;
        const int64_t row_b = static_cast<int64_t>(runs.len[a]);
        const size_t base_off = static_cast<size_t>(runs.src[a] - buf.dev_ptr);
        const size_t total_bytes = static_cast<size_t>(static_cast<int64_t>(n_rows) * row_b);
        if (base_off > buf.bytes || total_bytes > buf.bytes - base_off) return false;
        const uint8_t* host_base = buf.ptr + base_off;
        if (buf.lazy) {
            for (int r0 = 0; r0 < n_rows; r0 += buf.chunk_rows) {
                const int rc = std::min(buf.chunk_rows, n_rows - r0);
                const size_t off = static_cast<size_t>(static_cast<int64_t>(r0) * row_b);
                const size_t nbytes = static_cast<size_t>(static_cast<int64_t>(rc) * row_b);
                if (cudaMemcpyAsync(dst[a] + off, host_base + off, nbytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
            }
        } else {
            if (cudaMemcpyAsync(dst[a], host_base, total_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}

}  // namespace strata::nemochonk
