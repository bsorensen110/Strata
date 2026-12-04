#include "strata/core/batch_concurrent_read.hpp"

#include <cstdio>

int main() {
    using strata::core::batch_concurrent_read::tick_at_batch_boundary;
    int ticks = 0;
    int waits = 0;
    const auto tick = [&](bool reading, bool reader_active, bool otherwise_quiet = true, bool wait_ok = true) {
        return tick_at_batch_boundary(reading, reader_active, otherwise_quiet,
            [&] { ++waits; return wait_ok; },
            [&] { if (waits != ticks + 1) return false; ++ticks; return true; });
    };
    if (!tick(true, true) || !tick(false, true) || !tick(true, false) || !tick(false, false, false) ||
        ticks != 0 || waits != 0) {
        std::fprintf(stderr, "placement tick ran during a concurrent prompt read\n");
        return 1;
    }
    if (!tick(false, false) || ticks != 1 || waits != 1) {
        std::fprintf(stderr, "placement tick did not resume at the quiet boundary\n");
        return 1;
    }
    if (tick(false, false, true, false) || ticks != 1 || waits != 2) {
        std::fprintf(stderr, "placement tick ran after a failed commit wait\n");
        return 1;
    }
    return 0;
}
