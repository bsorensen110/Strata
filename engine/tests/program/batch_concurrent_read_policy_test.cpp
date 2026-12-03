#include "strata/core/batch_concurrent_read.hpp"

#include <cstdio>
#include <string>

int main() {
    using strata::core::batch_concurrent_read::Startup;
    Startup s{true, true, true, true, true, true, true, true, true, true, true};
    std::string err;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "valid Path 2 admission failed: %s\n", err.c_str());
        return 1;
    }
    bool Startup::*requirements[] = {&Startup::single_stage_lead, &Startup::no_peer,
                                     &Startup::exactly_one_named_helper, &Startup::no_private_helper,
                                     &Startup::expert_source, &Startup::concurrent_read_enabled,
                                     &Startup::no_prefill_borrow, &Startup::elastic_kv_off,
                                     &Startup::plain_batch};
    for (bool Startup::*requirement : requirements) {
        const bool previous = s.*requirement;
        s.*requirement = false;
        if (strata::core::batch_concurrent_read::startup_allowed(s, err) || err.empty()) {
            std::fprintf(stderr, "invalid Path 2 admission was accepted\n");
            return 1;
        }
        s.*requirement = previous;
    }
    s.batch = false;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err)) return 1;
    s.batch = true;
    s.remote_compute = false;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err)) return 1;

    using strata::core::batch_concurrent_read::quiet_boundary;
    if (!quiet_boundary(true, false, false, true) ||
        quiet_boundary(true, true, false, true) ||
        quiet_boundary(true, false, true, true) ||
        quiet_boundary(false, true, true, false)) {
        std::fprintf(stderr, "quiet-boundary policy mismatch\n");
        return 1;
    }
    return 0;
}
