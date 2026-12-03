#include "strata/core/batch_concurrent_read.hpp"

#include <cstdio>

int main() {
    int ticks = 0;
    const auto tick = [&](bool reading, bool reader_active) {
        if (strata::core::batch_concurrent_read::quiet_boundary(true, reading, reader_active, true)) ++ticks;
    };
    tick(true, true);
    tick(false, true);
    if (ticks != 0) {
        std::fprintf(stderr, "placement tick ran during a concurrent prompt read\n");
        return 1;
    }
    tick(false, false);
    if (ticks != 1) {
        std::fprintf(stderr, "placement tick did not resume at the quiet boundary\n");
        return 1;
    }
    return 0;
}
