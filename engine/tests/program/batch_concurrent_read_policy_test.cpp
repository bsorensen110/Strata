#include "strata/core/batch_concurrent_read.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>

int main() {
    using strata::core::batch_concurrent_read::Startup;
    Startup s;
    s.batch = true;
    s.remote_compute = true;
    s.single_stage_lead = true;
    s.no_peer = true;
    s.exactly_one_named_helper = true;
    s.no_private_helper = true;
    s.expert_source = true;
    s.concurrent_read_enabled = true;
    s.no_prefill_borrow = true;
    s.elastic_kv_off = true;
    std::string err;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "valid Path 2 admission failed: %s\n", err.c_str());
        return 1;
    }
    s.batch_df2 = true;
    s.prompt_df2_ready = true;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "valid Path 2 + batch_df2 admission failed: %s\n", err.c_str());
        return 1;
    }
    s.remote_compute = false;
    s.loop_batch = true;
    for (int mode : {1, 2, 3}) {
        s.d4_mode = mode;
        s.loop_contexts_ready = false;
        if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
            err.find("eager, isolated loop-adapter contexts") == std::string::npos) {
            std::fprintf(stderr, "D4 mode %d admitted loop-batch Path 2 without eager contexts: %s\n", mode, err.c_str());
            return 1;
        }
        s.loop_contexts_ready = true;
        if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
            std::fprintf(stderr, "D4 mode %d rejected loop-batch Path 2 with eager contexts: %s\n", mode, err.c_str());
            return 1;
        }
        s.concurrent_read_enabled = false;
        if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
            err.find("STRATA_BATCH_CONCURRENT_READ=1") == std::string::npos) {
            std::fprintf(stderr, "D4 mode %d admitted loop-batch without Path 2: %s\n", mode, err.c_str());
            return 1;
        }
        s.concurrent_read_enabled = true;
    }
    s.d4_mode = 0;
    s.remote_compute = true;
    s.loop_batch = false;
    s.loop_contexts_ready = false;
    bool Startup::*requirements[] = {&Startup::single_stage_lead, &Startup::no_peer,
                                     &Startup::exactly_one_named_helper, &Startup::no_private_helper,
                                     &Startup::expert_source, &Startup::concurrent_read_enabled,
                                     &Startup::no_prefill_borrow};
    for (bool Startup::*requirement : requirements) {
        const bool previous = s.*requirement;
        s.*requirement = false;
        if (strata::core::batch_concurrent_read::startup_allowed(s, err) || err.empty()) {
            std::fprintf(stderr, "invalid Path 2 admission was accepted\n");
            return 1;
        }
        s.*requirement = previous;
    }
    s.prompt_df2_ready = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("prepared prompt DFlash2 clone") == std::string::npos) {
        std::fprintf(stderr, "missing prompt_df2 was not refused clearly: %s\n", err.c_str());
        return 1;
    }
    s.prompt_df2_ready = true;
    s.batch_mtp = true;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("batch MTP") == std::string::npos) {
        std::fprintf(stderr, "real batch_mtp was not refused clearly: %s\n", err.c_str());
        return 1;
    }
    s.batch_mtp = false;
    s.mtp_selected = true;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("MTP drafter") == std::string::npos) {
        std::fprintf(stderr, "selected MTP was not refused clearly: %s\n", err.c_str());
        return 1;
    }
    s.mtp_selected = false;
    s.elastic_kv_off = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("elastic KV") == std::string::npos) {
        std::fprintf(stderr, "elastic KV was not refused clearly: %s\n", err.c_str());
        return 1;
    }
    s.elastic_kv_off = true;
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

    // Sub-mode startup matrix (STRATA_BATCH_CONCURRENT_BORROW=1):
    // 1. borrow-on x sub-mode off -> must still refuse with "pass --no-prefill-borrow"
    s.batch = true;
    s.remote_compute = true;
    s.concurrent_read_enabled = true;
    s.no_prefill_borrow = false;
    s.concurrent_borrow = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("pass --no-prefill-borrow") == std::string::npos) {
        std::fprintf(stderr, "borrow-on x sub-mode off was not refused with pass --no-prefill-borrow: %s\n",
                     err.c_str());
        return 1;
    }
    // 2. borrow-on x sub-mode on x concurrent-read on -> must allow
    s.concurrent_borrow = true;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "borrow-on x sub-mode on x concurrent-read on failed: %s\n", err.c_str());
        return 1;
    }
    // 3. borrow-on x sub-mode on x read disabled -> must refuse
    s.concurrent_read_enabled = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("STRATA_BATCH_CONCURRENT_READ=1") == std::string::npos) {
        std::fprintf(stderr, "borrow-on x sub-mode on x read-off was not refused: %s\n", err.c_str());
        return 1;
    }
    s.concurrent_read_enabled = true;
    // 4. borrow-off (--no-prefill-borrow) unchanged under sub-mode off or on
    s.no_prefill_borrow = true;
    s.concurrent_borrow = false;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "borrow-off x sub-mode off failed: %s\n", err.c_str());
        return 1;
    }
    s.concurrent_borrow = true;
    if (!strata::core::batch_concurrent_read::startup_allowed(s, err) || !err.empty()) {
        std::fprintf(stderr, "borrow-off x sub-mode on failed: %s\n", err.c_str());
        return 1;
    }
    // 5. Non-negotiable rejections still refuse under sub-mode on + borrow-on
    s.no_prefill_borrow = false;
    s.mtp_selected = true;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("MTP drafter") == std::string::npos) {
        std::fprintf(stderr, "mtp_selected under sub-mode was not refused: %s\n", err.c_str());
        return 1;
    }
    s.mtp_selected = false;
    s.no_peer = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("no peer") == std::string::npos) {
        std::fprintf(stderr, "no_peer under sub-mode was not refused: %s\n", err.c_str());
        return 1;
    }
    s.no_peer = true;
    s.elastic_kv_off = false;
    if (strata::core::batch_concurrent_read::startup_allowed(s, err) ||
        err.find("elastic KV") == std::string::npos) {
        std::fprintf(stderr, "elastic_kv_off under sub-mode was not refused: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
