// engine/src/nemochonk/nc_kv_stream.cuh - Relevance-based resident K/V cache streaming for NemoChonk.
//
// Keeps `n_slots` rows per DSA layer per slot in VRAM and the full [0, max_ctx) K/V cache in
// pinned, device-mapped host RAM (page size = 1 row). On each decode / MTP-verify step,
// `nc_kv_stream_resolve` maps selected logical rows into VRAM slots via a CLOCK replacement
// policy and copies only misses over PCIe, recording exact per-layer, per-slot counters.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

// Control block layout (int32_t[kNcKvCtlInts], 16-byte aligned):
//   [0]      epoch (monotonic resolve counter)
//   [1]      CLOCK sweep hand
//   [2]      misses placed by the most recent resolve
//   [3]      overflow count (always 0 under legal n_slots >= topk)
//   [4..5]   uint64_t total misses (distinct rows copied from host)
//   [6..7]   uint64_t total rows selected (valid lookups across queries)
//   [8..9]   uint64_t total resolve calls
//   [10..11] uint64_t total hits (counted directly on device)
constexpr int kNcKvCtlInts = 12;

// Pinned, device-mapped host buffer for one DSA layer's authoritative K/V (+ KVarN tok_meta).
struct NcPinnedHostBuf {
    uint8_t* ptr          = nullptr;  // host-side pointer
    uint8_t* dev_ptr      = nullptr;  // device-accessible pointer (cudaHostGetDevicePointer)
    size_t   bytes        = 0;        // total reserved (or eagerly pinned) bytes
    size_t   pinned_bytes = 0;        // currently pinned bytes (== bytes when eager)
    bool     via_register = false;    // true: mmap + cudaHostRegister; false: cudaHostAlloc
    bool     lazy         = false;    // true: mmap(MAP_NORESERVE) + per-chunk cudaHostRegister
    // Lazy chunked registration layout (populated only when lazy == true)
    int      max_rows      = 0;
    int      chunk_rows    = 0;       // page-aligned rows per registered chunk
    int      pinned_chunks = 0;       // registered chunk count in [0 .. total_chunks]
    int      total_chunks  = 0;
    int      n_regions     = 0;       // 2 (K, V) or 3 (K, V, tok_meta)
    size_t   page_size     = 4096;
    size_t   reg_off[3]       = { 0, 0, 0 };  // page-aligned byte offset of each region in ptr
    size_t   reg_reserved[3]  = { 0, 0, 0 };  // page-aligned reserved bytes for each region
    size_t   reg_row_bytes[3] = { 0, 0, 0 };  // bytes per row for each region
};

// Allocate `bytes` of pinned, device-mapped host memory.
// Uses cudaHostAlloc(Mapped|Portable) by default, or mmap + cudaHostRegister under WSL2 (/dev/dxg)
// or STRATA_KV_HOST_REGISTER=1, falling back to the other method if the first is refused.
// Returns false with a descriptive message in `err` if pinning fails.
bool nc_kv_pinned_alloc(size_t bytes, NcPinnedHostBuf& out, std::string& err);

// Check whether lazy chunked host pinning is supported across all `gpu_ids[0..n_gpus)`
// (Linux only, and cudaDevAttrCanUseHostPointerForRegisteredMem == 1 on every GPU).
bool nc_kv_lazy_supported(const int* gpu_ids, int n_gpus, std::string& reason);

// Minimum row-count alignment so every region's chunk size is an exact OS page multiple.
size_t nc_kv_lazy_row_align(const size_t* row_bytes, int n_regions);

// Reserve virtual address space for `n_regions` (2 or 3) regions of `max_rows` rows without
// pinning any pages. `chunk_rows` is aligned up to `nc_kv_lazy_row_align`. Linux only.
bool nc_kv_pinned_reserve_lazy(int max_rows, int chunk_rows, const size_t* row_bytes, int n_regions,
                               NcPinnedHostBuf& out, std::string& err);

// Ensure rows `[0, need_rows)` are registered (pinned + device-mapped) for a lazy buffer.
// No-op when `!buf.lazy` or already covered. If `debug_fail_pos >= 0`, any new chunk whose
// end row exceeds `debug_fail_pos` simulates a registration failure and rolls back this call.
bool nc_kv_pinned_ensure_rows(NcPinnedHostBuf& buf, int need_rows, int debug_fail_pos, std::string& err);

// Unregister chunks `[target_chunks, buf.pinned_chunks)` and release their physical pages via
// madvise(MADV_DONTNEED). Caller must synchronize all GPU streams accessing `buf` first.
void nc_kv_pinned_shrink_chunks(NcPinnedHostBuf& buf, int target_chunks);

// Free a buffer allocated by nc_kv_pinned_alloc or nc_kv_pinned_reserve_lazy. Safe on empty buffers.
void nc_kv_pinned_free(NcPinnedHostBuf& buf);

// Device-resident mapping tables for one (slot, DSA layer) stream pool.
// All pointers are carved from a single 16-byte-aligned device arena via nc_kv_stream_bind_map.
struct NcKvStreamMap {
    int32_t* page_table = nullptr;  // [n_rows]  logical row -> VRAM slot [0..n_slots-1], or -1
    int32_t* slot_block = nullptr;  // [n_slots] VRAM slot -> logical row, or -1
    int32_t* slot_stamp = nullptr;  // [n_slots] last-used epoch
    uint8_t* slot_ref   = nullptr;  // [n_slots] CLOCK reference bit
    int32_t* miss_block = nullptr;  // [n_slots] missed logical rows in current resolve
    int32_t* miss_slot  = nullptr;  // [n_slots] target VRAM slots in current resolve
    int32_t* ctl        = nullptr;  // [kNcKvCtlInts]
    int32_t  n_rows     = 0;
    int32_t  n_slots    = 0;

    bool active() const noexcept { return page_table != nullptr && n_slots > 0; }
};

// Up to 3 byte-runs per row copied on a miss (each `len[i]` must be a multiple of 16 bytes):
//   bf16 / q8_0 / q4_0 : n=2 (K row, V row)
//   kvarn5/65/56       : n=3 (K codes, V codes, tok_meta)
struct NcKvCopyRuns {
    const uint8_t* src[3] = { nullptr, nullptr, nullptr };  // device-accessible pinned host
    uint8_t*       dst[3] = { nullptr, nullptr, nullptr };  // VRAM resident pool
    int            len[3] = { 0, 0, 0 };                    // bytes per row (multiple of 16)
    int            n      = 0;
};

struct NcKvStreamCounters {
    uint64_t rows_selected  = 0;
    uint64_t hits           = 0;
    uint64_t misses         = 0;
    uint64_t calls          = 0;
    uint32_t overflow_count = 0;
};

// Total device bytes needed for NcKvStreamMap's arena.
size_t nc_kv_stream_map_bytes(int max_ctx, int n_slots);

// Partition a device arena of size >= nc_kv_stream_map_bytes(max_ctx, n_slots) into NcKvStreamMap.
NcKvStreamMap nc_kv_stream_bind_map(uint8_t* arena, int max_ctx, int n_slots);

// Reset all page_table / slot metadata to empty (-1) and zero control/stat counters (stream-ordered).
void nc_kv_stream_reset(const NcKvStreamMap& m, cudaStream_t stream);

// Zero only the stat counters (rows_selected, misses, calls, overflow) without evicting VRAM slots.
void nc_kv_stream_zero_counters(const NcKvStreamMap& m, cudaStream_t stream);

// Resolve selected logical rows into resident VRAM slots and copy misses from pinned host RAM.
// - If `sparse_idx != nullptr`: scans `n_q` rows of `topk` indices (`sparse_idx[q * topk + i]`, skipping < 0).
// - If `sparse_idx == nullptr`: dense causal rows `0 .. pos_start + q` for each `q in [0, n_q)`.
// Precondition: total distinct selected rows <= m.n_slots.
void nc_kv_stream_resolve(const NcKvStreamMap& m,
                          const NcKvCopyRuns& runs,
                          const int32_t* sparse_idx,
                          int pos_start, int n_q, int topk,
                          cudaStream_t stream);

// Read accumulated counters from device memory (synchronizes device copy on current device).
NcKvStreamCounters nc_kv_stream_read_counters(const NcKvStreamMap& m);

// Cost rule for staging streamed K/V rows [0, pos + T) into per-GPU VRAM scratch during prefill (T > 8).
// Copies when sequential H2D bytes are less than half the raw host_direct read bytes (c = 0.5).
inline bool nc_kv_should_stage_prefill(int pos, int T, int topk, int scratch_max_rows) noexcept {
    if (T <= 8 || scratch_max_rows <= 0) return false;
    const int n_rows = pos + T;
    if (n_rows <= 0 || n_rows > scratch_max_rows) return false;
    const int k_eff = (topk > 0 && topk < n_rows) ? topk : n_rows;
    return static_cast<int64_t>(n_rows) * 2 < static_cast<int64_t>(T) * static_cast<int64_t>(k_eff);
}

// Copy rows `[0, n_rows)` of a streamed layer's host K/V (+ optional KVarN tok_meta) into per-GPU
// VRAM scratch on `stream`. When `buf.lazy` is true, splits copies at `buf.chunk_rows` boundaries
// so no single cudaMemcpyAsync crosses a cudaHostRegister registration boundary.
bool nc_kv_stage_host_to_scratch(const NcPinnedHostBuf& buf,
                                 const NcKvCopyRuns& runs,
                                 uint8_t* const dst[3],
                                 int n_rows,
                                 cudaStream_t stream);

}  // namespace strata::nemochonk
