#pragma once

#include <string>

namespace strata::core::batch_concurrent_read {

struct Startup {
    bool batch = false;
    bool remote_compute = false;
    int d4_mode = 0;
    bool loop_batch = false;
    bool loop_contexts_ready = false;
    bool single_stage_lead = false;
    bool no_peer = false;
    bool exactly_one_named_helper = false;
    bool no_private_helper = false;
    bool expert_source = false;
    bool concurrent_read_enabled = false;
    bool concurrent_borrow = false;
    bool no_prefill_borrow = false;
    bool elastic_kv_off = false;
    bool batch_df2 = false;
    bool batch_mtp = false;
    bool mtp_selected = false;
    bool prompt_df2_ready = false;
};

inline bool startup_allowed(const Startup& s, std::string& err) {
    err.clear();
    if (!s.batch || (!s.remote_compute && s.d4_mode == 0)) return true;
    if (s.mtp_selected) err = "does not support a selected MTP drafter";
    else if (s.batch_mtp) err = "does not support batch MTP proposals";
    else if (!s.elastic_kv_off) err = "disable elastic KV (--vram-elastic)";
    else if (!s.single_stage_lead) err = "requires a single-stage lead (no multi-GPU or peer)";
    else if (!s.no_peer) err = "requires no peer expert tier";
    else if (!s.exactly_one_named_helper) err = "requires exactly one named Seabraid helper";
    else if (!s.no_private_helper) err = "does not support a private helper";
    else if (!s.expert_source) err = "requires an expert source";
    else if (!s.concurrent_read_enabled) err = "set STRATA_BATCH_CONCURRENT_READ=1";
    else if (!s.no_prefill_borrow && !s.concurrent_borrow) err = "pass --no-prefill-borrow";
    else if (s.batch_df2 && !s.prompt_df2_ready) err = "requires a prepared prompt DFlash2 clone";
    else if (s.loop_batch && !s.loop_contexts_ready) err = "requires eager, isolated loop-adapter contexts";
    else return true;
    err = "batch with STRATA_PREFILL_REMOTE_COMPUTE requires Path 2: " + err;
    return false;
}

inline bool quiet_boundary(bool batch, bool in_prompt_read, bool reader_active, bool otherwise_quiet) {
    return otherwise_quiet && (!batch || (!in_prompt_read && !reader_active));
}

template <typename Wait, typename Tick>
bool tick_at_batch_boundary(bool in_prompt_read, bool reader_active, bool otherwise_quiet, Wait wait, Tick tick) {
    if (!quiet_boundary(true, in_prompt_read, reader_active, otherwise_quiet)) return true;
    return wait() && tick();
}

}  // namespace strata::core::batch_concurrent_read
