// tests/core/fill_bytes_test.cpp - the per-slot fill clamp (ExpertCache::fill_bytes_for).
//
// Host-only, no GPU toolchain:
//   g++ -std=c++17 -Wall -Wextra -O1 -Iinclude tests/core/fill_bytes_test.cpp -o /tmp/fill_bytes_test
//
// Why this exists.  Every fill path used to size its copy as
//     n = (bytes > 0 && bytes <= blob_) ? bytes : blob_
// where `blob_` is the cache's LARGEST slot, not the slot being written.  With `open_sized` - which is the
// native path, and what the seabraid helper runs - each slot is sized to the blob of the layer that claimed
// it, and layers differ (1510400 / 1305600 / 1177600 bytes in the current pack, because the gate/up quant
// type differs per layer).  So a request bigger than THIS slot was accepted and `cudaMemcpyAsync` overran
// into the next slot's weights: not a crash, silent corruption of another expert, surfacing much later as
// nondeterministic quality loss.  Worse, `bytes` defaults to 0, and the old expression then copied `blob_` -
// the maximum - so the default argument alone overran every slot smaller than the largest.
//
// The numbers below are the real pack's layer blob sizes, so a regression reproduces the real overrun.

#include "strata/core/expert_cache.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, what)                                                                  \
    do {                                                                                   \
        if (!(cond)) { std::printf("FAIL: %s (%s:%d)\n", (what), __FILE__, __LINE__); ++g_fail; } \
    } while (0)

using strata::core::fill_bytes_for;

int main() {
    // Real per-layer blob sizes from the pack's native_experts.txt.
    constexpr int64_t kBig = 1510400;    // IQ2_S layers
    constexpr int64_t kMid = 1305600;    // IQ2_XXS layers
    constexpr int64_t kSmall = 1177600;  // the smallest
    constexpr int64_t kMax = kBig;       // open_sized sets blob_ = max(slot sizes)

    // ---- the overrun that motivated this: a big layer's blob into a small layer's slot.
    CHECK(fill_bytes_for(kSmall, kMax, kBig) == -1, "a big blob into a small slot is REFUSED");
    CHECK(fill_bytes_for(kSmall, kMax, kMid) == -1, "a mid blob into a small slot is REFUSED");
    CHECK(fill_bytes_for(kMid, kMax, kBig) == -1, "a big blob into a mid slot is REFUSED");

    // ---- the default argument, which used to copy the MAXIMUM into whatever slot it was given.
    CHECK(fill_bytes_for(kSmall, kMax, 0) == kSmall, "bytes=0 fills THIS slot, not the largest");
    CHECK(fill_bytes_for(kMid, kMax, 0) == kMid, "bytes=0 on a mid slot fills the mid slot");
    CHECK(fill_bytes_for(kSmall, kMax, -1) == kSmall, "a negative request is treated as 'whole slot' too");

    // ---- what must still work: same-layer and downhill fills.
    CHECK(fill_bytes_for(kBig, kMax, kBig) == kBig, "exact fit is allowed");
    CHECK(fill_bytes_for(kSmall, kMax, kSmall) == kSmall, "same-layer fit is allowed");
    CHECK(fill_bytes_for(kBig, kMax, kSmall) == kSmall, "a small blob into a big slot copies only the blob");
    CHECK(fill_bytes_for(kBig, kMax, 1) == 1, "a one-byte request is honoured exactly");

    // ---- the uniform cache must be BIT-IDENTICAL to the old behaviour: there room == blob_max, so
    // bytes<=0 gives blob_max exactly as before, and any bytes <= blob_max is honoured exactly as before.
    {
        constexpr int64_t kUniform = 2048;
        CHECK(fill_bytes_for(kUniform, kUniform, 0) == kUniform, "uniform: bytes=0 still fills the stride");
        CHECK(fill_bytes_for(kUniform, kUniform, 1024) == 1024, "uniform: a partial fill is unchanged");
        CHECK(fill_bytes_for(kUniform, kUniform, kUniform) == kUniform, "uniform: a full fill is unchanged");
        // The one case that differs is the one that was already a bug: the old code clamped an oversized
        // request down to the stride and copied anyway; it is now refused.
        CHECK(fill_bytes_for(kUniform, kUniform, kUniform + 1) == -1, "uniform: oversized is now REFUSED");
    }

    // ---- degenerate inputs fail closed rather than returning something copyable.
    CHECK(fill_bytes_for(0, kMax, 0) == -1, "a zero-room slot is refused");
    CHECK(fill_bytes_for(-1, kMax, 16) == -1, "a negative-room slot is refused");

    if (g_fail == 0) std::printf("fill_bytes_test: all checks passed\n");
    else std::printf("fill_bytes_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
