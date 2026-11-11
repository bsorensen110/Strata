// src/core/kv_host_chunks.cpp - one host span, committed and pinned forward in 16 MiB chunks. See the header.
#include "kv_host_chunks.hpp"

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace strata::core {
namespace {

// The switch. Written once by the option stage of generate.cpp before any state is built, read by every
// qsa_state_init after it, so a plain bool is enough (same shape as g_kv_elastic in layer.cpp).
bool g_kv_host_grow = false;

// MAP_NORESERVE asks the kernel not to promise swap for pages we may never touch; where the macro is missing
// the reservation is simply committed to, which is what today's kv_host_alloc does anyway.
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

uint64_t round_up_chunk(uint64_t n) {
    return (n + kKvHostChunkBytes - 1) / kKvHostChunkBytes * kKvHostChunkBytes;
}

}  // namespace

bool kv_host_grow_enabled() { return g_kv_host_grow; }
void kv_host_grow_set(bool on) { g_kv_host_grow = on; }

kv_host_span_registry& kv_host_span_registry::instance() {
    // never destroyed: a span's pages stay pinned until the process exits, as today's kv_host_alloc ones do
    static kv_host_span_registry& self = *new kv_host_span_registry;
    return self;
}

kv_host_span* kv_host_span_registry::add(void* base, uint64_t total) {
    std::lock_guard<std::mutex> g(m_mutex);
    m_spans.emplace_back(new kv_host_span{base, total, {}});
    kv_host_span* sp = m_spans.back().get();
    sp->committed.store(0);
    return sp;
}

kv_host_span* kv_host_span_registry::find(void* base) {
    std::lock_guard<std::mutex> g(m_mutex);
    for (const auto& sp : m_spans)
        if (sp->base == base) return sp.get();
    return nullptr;
}

uint64_t kv_host_span_registry::committed_bytes() {
    std::lock_guard<std::mutex> g(m_mutex);
    uint64_t n = 0;
    for (const auto& sp : m_spans) n += sp->committed.load();
    return n;
}

bool kv_host_uva_probe() {
    // ONE-SHOT: the function-local static is initialised once, so the 36 states of a production boot pay the
    // two driver round trips at the first of them and nothing after it.
    static const bool ok = [] {
#ifdef _WIN32
        // the span is anonymous mmap memory; on Windows the host copy stays cudaHostAlloc's (kv_host_alloc)
        std::fprintf(stderr, "strata: host KV elastic off: the chunked host span is POSIX-only\n");
        return false;
#else
        // (a) UVA identity. Every array of the host copy is carved from ONE base and the kernels index it
        // directly, so a mapped host allocation whose device pointer differs from its host pointer ends the
        // whole design - no per-chunk pointer table exists yet (that is where phase B goes).
        const uint64_t page_span = uint64_t(2) * 1024 * 1024;
        void* m = mmap(nullptr, (size_t) page_span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
            std::fprintf(stderr, "strata: host KV elastic off: the 2 MiB UVA probe mapping failed (errno %d)\n", errno);
            return false;
        }
        if (cudaHostRegister(m, (size_t) page_span, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: host KV elastic off: cudaHostRegister refused the 2 MiB UVA probe\n");
            munmap(m, (size_t) page_span);
            return false;
        }
        void* d = nullptr;
        const cudaError_t ge = cudaHostGetDevicePointer(&d, m, 0);
        (void) cudaHostUnregister(m);
        if (ge != cudaSuccess || d != m) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: host KV elastic off: the device pointer %p of a mapped host range is not "
                                 "its host pointer %p (no UVA identity)\n", d, m);
            munmap(m, (size_t) page_span);
            return false;
        }
        munmap(m, (size_t) page_span);
        // (b) several registrations inside one mapping. ROCm documents neither case, so both are tested here
        // rather than assumed: a chunked span is one anonymous mapping registered range by range, and a driver
        // that wants the whole mapping registered at once would refuse the SECOND range.
        const uint64_t half = uint64_t(2) * 1024 * 1024;
        uint8_t* two = (uint8_t*) mmap(nullptr, (size_t) (2 * half), PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (two == MAP_FAILED) {
            std::fprintf(stderr, "strata: host KV elastic off: the 4 MiB split mapping failed (errno %d)\n", errno);
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaHostRegister(two + (uint64_t) i * half, (size_t) half,
                                 cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata: host KV elastic off: cudaHostRegister refused the %s half of one "
                                     "mapping, so a span cannot be pinned chunk by chunk\n", i == 0 ? "first" : "second");
                munmap(two, (size_t) (2 * half));
                return false;
            }
        }
        std::memset(two, 0, (size_t) (2 * half));   // the driver accepted both ranges written into
        for (int i = 0; i < 2; ++i) (void) cudaHostUnregister(two + (uint64_t) i * half);
        munmap(two, (size_t) (2 * half));
        return true;
#endif
    }();
    return ok;
}

void* kv_host_span_create(uint64_t total) {
#ifdef _WIN32
    (void) total;   // kv_host_uva_probe() is already false there, so nothing asks for a span
    return nullptr;
#else
    if (total == 0) return nullptr;
    // NORESERVE: the span is --max-context wide and, once phase B owns the seams, mostly untouched. Nothing is
    // read or written before kv_host_span_commit() has faulted and pinned it, chunk by chunk.
    void* m = mmap(nullptr, (size_t) total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "strata: host KV elastic off: the %.2f MiB host span could not be reserved (errno %d)\n",
                     (double) total / 1048576.0, errno);
        return nullptr;
    }
    kv_host_span_registry::instance().add(m, total);
    return m;
#endif
}

bool kv_host_span_commit(void* base, uint64_t bytes) {
    kv_host_span* sp = kv_host_span_registry::instance().find(base);
    if (sp == nullptr) return false;
    // The prefix moves forward only, and a chunk is pinned once: `committed` is a HIGH-WATER mark. A session
    // reset rewinds nothing and nothing is ever unregistered, so the RAM a span has pinned stays pinned for the
    // life of the process - the same promise today's kv_host_alloc makes, chunk by chunk.
    // Round up to a chunk, then cap at the span: a KV copy is `pages * block bytes + 4 * 256`, so the last chunk
    // of it is partial (production's is 264 MiB + 1 KiB) and a rounded target would fault past the mapping.
    uint64_t target = round_up_chunk(bytes < sp->total ? bytes : sp->total);
    if (target > sp->total) target = sp->total;
    uint8_t* p = (uint8_t*) base;
    for (uint64_t off = sp->committed.load(); off < target; off += kKvHostChunkBytes) {
        // the last chunk of a span is partial, and a failed commit leaves the prefix at the last chunk that worked
        const uint64_t n = kKvHostChunkBytes < target - off ? kKvHostChunkBytes : target - off;
        std::memset(p + off, 0, (size_t) n);   // fault the pages: cudaHostRegister pins what is resident
        if (cudaHostRegister(p + off, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: host KV chunk commit refused at %llu MiB of span %p (errno %d)\n",
                         (unsigned long long) (off / 1048576), base, errno);
            return false;
        }
        sp->committed.store(off + n);
    }
    return true;
}

uint64_t kv_host_span_committed(void* base) {
    kv_host_span* sp = kv_host_span_registry::instance().find(base);
    return sp != nullptr ? sp->committed.load() : 0;
}

uint64_t kv_host_span_total(void* base) {
    kv_host_span* sp = kv_host_span_registry::instance().find(base);
    return sp != nullptr ? sp->total : 0;
}

uint64_t kv_host_spans_committed_bytes() { return kv_host_span_registry::instance().committed_bytes(); }

}  // namespace strata::core
