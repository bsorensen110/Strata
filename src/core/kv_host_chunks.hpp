#pragma once
// src/core/kv_host_chunks.hpp - the elastic host K/V copy of a streamed (mode-1) QSA layer, --kv-host-grow.
//
// A streamed layer keeps the authoritative K/V of every cell in a pinned, device-mapped host copy sized by
// --max-context, and production pins 36 of them at boot (9.28 GiB, docs/kv-host-elastic-design.md). This module
// keeps the SAME virtual span - so every `st.host.*` base and every Cursor offset in layer.cpp stays as it is -
// but commits and pins it in ~16 MiB chunks instead of all at once.
//
// Two things the driver has to allow, and neither is documented for ROCm, so kv_host_uva_probe() checks both
// before a single byte goes through this path: a device-mapped host allocation whose device pointer IS the host
// pointer (UVA identity - the arrays are carved from one base and the kernels index them directly), and several
// disjoint registrations inside one anonymous mapping (what committing a span chunk by chunk means).

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace strata::core {

/// The commit unit. Chunks are page-aligned offsets from the span base; the last chunk of a span is partial.
constexpr uint64_t kKvHostChunkBytes = uint64_t(16) * 1024 * 1024;

/// The process-global switch (--kv-host-grow). Off, none of this runs and the host copy is today's kv_host_alloc.
bool kv_host_grow_enabled();
void kv_host_grow_set(bool on);

/// The two driver checks above, run once and cached. False: every host copy goes through kv_host_alloc, as today.
bool kv_host_uva_probe();

/// Reserves `total` bytes of untouched address space (MAP_NORESERVE) and registers the span. Null on failure.
void* kv_host_span_create(uint64_t total);
/// Faults and pins chunks forward until the committed prefix covers `bytes` (capped at the span, rounded up to a
/// chunk). False at the first chunk the driver refuses; everything already committed stays committed and pinned.
bool kv_host_span_commit(void* base, uint64_t bytes);

uint64_t kv_host_span_committed(void* base);
uint64_t kv_host_span_total(void* base);
/// What the spans hold pinned in all, for the totals telemetry.
uint64_t kv_host_spans_committed_bytes();

/// One host span. `committed` is a high-water mark: a session reset rewinds nothing, so RAM stays pinned.
struct kv_host_span {
    void* base;
    uint64_t total;
    std::atomic<uint64_t> committed;
};

/// The live spans, keyed by base. qsa_state_init builds them on the main thread during init and no span is ever
/// removed, so the mutex only keeps a reader (the telemetry) off a vector that is being appended to; the per-span
/// atomic is enough for readers of a span the caller already holds the base of.
class kv_host_span_registry {
public:
    static kv_host_span_registry& instance();

    kv_host_span* add(void* base, uint64_t total);
    kv_host_span* find(void* base);
    uint64_t committed_bytes();

private:
    std::mutex m_mutex;
    std::vector<std::unique_ptr<kv_host_span>> m_spans;
};

}  // namespace strata::core
