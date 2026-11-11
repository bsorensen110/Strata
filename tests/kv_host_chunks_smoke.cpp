// Standalone host-side smoke for the --kv-host-grow chunk manager (phase A gate).
// Exercises the REAL kv_host_uva_probe() and span commit API on this box's ROCm driver.
#include "kv_host_chunks.hpp"
#include <cuda_runtime.h>
#include <cstdio>

using namespace strata::core;

int fail = 0;
static void chk(bool cond, const char* what) {
    std::printf("%s  %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) fail = 1;
}

int main() {
    cudaFree(0);  // bring up the runtime/device

    // 1) the real probe (UVA identity + two disjoint registrations in one mapping)
    chk(kv_host_uva_probe(), "kv_host_uva_probe on the real driver");

    // 2) span create + rounded prefix commit + partial-tail cap (production's shape: 264 MiB + 1 KiB)
    const uint64_t span_bytes = 264ull * 1024 * 1024 + 1024;
    void* sp = kv_host_span_create(span_bytes);
    chk(sp != nullptr, "kv_host_span_create 264 MiB + 1 KiB");
    if (!sp) return 1;
    chk(kv_host_span_commit(sp, 4ull * 1024 * 1024), "commit 4 MiB (rounds to one 16 MiB chunk)");
    chk(kv_host_span_committed(sp) == 16ull * 1024 * 1024, "committed prefix == 16 MiB");
    chk(kv_host_span_commit(sp, 48ull * 1024 * 1024 + 1), "commit to 48 MiB + 1 (rounds up)");
    chk(kv_host_span_committed(sp) == 64ull * 1024 * 1024, "committed prefix == 64 MiB");
    chk(kv_host_span_commit(sp, 64ull * 1024 * 1024), "re-commit already-committed target is a no-op true");
    chk(kv_host_span_commit(sp, span_bytes), "commit FULL span (partial last chunk registers)");
    chk(kv_host_span_committed(sp) == span_bytes, "committed == total (capped, never past the mapping)");
    chk(kv_host_span_commit(sp, span_bytes + 100ull * 1024 * 1024), "target past total caps, does not fault");
    chk(kv_host_spans_committed_bytes() == span_bytes, "registry totals");

    // 3) an async DMA out of committed chunks, exactly what the kv_stream.cu builders do (host base + offset)
    void* dev = nullptr;
    chk(cudaMalloc(&dev, 8ull * 1024 * 1024) == cudaSuccess, "cudaMalloc 8 MiB device dst");
    cudaError_t e = cudaMemcpy(dev, (char*) sp + 32ull * 1024 * 1024, 8ull * 1024 * 1024, cudaMemcpyHostToDevice);
    chk(e == cudaSuccess, "H2D copy from the middle of the committed prefix");
    e = cudaDeviceSynchronize();
    chk(e == cudaSuccess, "sync after the copy");
    cudaFree(dev);

    // 4) a second span: registry lookup isolation
    void* sp2 = kv_host_span_create(40ull * 1024 * 1024);
    chk(sp2 && kv_host_span_committed(sp2) == 0, "second span starts at zero committed");
    chk(kv_host_span_commit(sp2, 40ull * 1024 * 1024), "second span commits (chunk-by-chunk register, 16+16+8)");
    chk(kv_host_spans_committed_bytes() == span_bytes + 40ull * 1024 * 1024, "registry totals span both");

    std::printf(fail ? "PROBE_TEST=FAIL\n" : "PROBE_TEST=PASS\n");
    return fail;
}
