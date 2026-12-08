#include "strata/core/decode_shared_helper.hpp"

#include <cassert>
#include <cstdio>
#include <cstdint>

namespace {

// Simulates the per-layer begin/collect sequence including early-return ordering
// (`!layers_present_[layer]` and `original_row_.empty()` before setting `req_flags`).
struct SimStepResult {
    bool submitted = false;
    uint32_t req_flags = 0;
    bool primary_runs_shared = true;
    int64_t routed_rows = 0;
    int64_t shared_rows = 0;
    int64_t routed_offset_rows = 0;
    int64_t shared_offset_rows = 0;
};

SimStepResult sim_layer_step(bool knob_on, uint32_t version, uint32_t shared_cap, uint64_t mask, int64_t layer,
                             bool layer_present, int64_t helper_picks, bool per_token_mode, uint32_t helper_resp_flags,
                             int32_t helper_out_rows, bool rows_lost, int64_t n_tok) {
    SimStepResult r{};
    const auto caps = strata::core::negotiate_shared_helper(knob_on, version, shared_cap, mask);

    // Zero-pick early returns MUST precede any req_flags write or submit.
    if (!layer_present) {
        r.submitted = false;
        r.req_flags = 0;
        r.primary_runs_shared = true;
        return r;
    }
    if (helper_picks <= 0) {
        r.submitted = false;
        r.req_flags = 0;
        r.primary_runs_shared = true;
        return r;
    }

    r.submitted = true;
    const bool req_shared = strata::core::should_request_shared_expert(
        knob_on, caps.active, caps.mask, layer, per_token_mode, /*will_submit=*/true);
    r.req_flags = req_shared ? seabraid::kReqSharedExpert : 0u;

    const auto col = strata::core::collect_shared_expert_rows(
        req_shared, helper_resp_flags, rows_lost, n_tok, seabraid::kOutPerToken, helper_out_rows, per_token_mode);

    if (col.ok && col.helper_computed_shared) {
        r.primary_runs_shared = false;
        r.routed_rows = col.routed_rows;
        r.shared_rows = col.shared_rows;
        r.routed_offset_rows = 0;
        r.shared_offset_rows = n_tok;
    } else {
        r.primary_runs_shared = true;
        r.routed_rows = col.ok ? col.routed_rows : 0;
        r.shared_rows = 0;
    }
    return r;
}

}  // namespace

int main() {
    using namespace strata::core;

    constexpr uint64_t kMaskAll48 = (1ULL << 48) - 1;
    constexpr uint64_t kMaskLayer5 = (1ULL << 5);

    // 1. Knob OFF => never negotiates, never requests, primary always runs shared.
    {
        const auto caps = negotiate_shared_helper(false, 12, seabraid::kSharedCapDecode, kMaskAll48);
        assert(!caps.active && caps.mask == 0 && !caps.v11_downgrade_note);

        for (int64_t n_tok : {1, 16}) {
            const auto r = sim_layer_step(false, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 3, true,
                                          seabraid::kRespSharedExpert, (int32_t) n_tok, false, n_tok);
            assert(r.submitted);
            assert(r.req_flags == 0);
            assert(r.primary_runs_shared);
            assert(r.routed_rows == n_tok && r.shared_rows == 0);
        }
    }

    // 2. v11 helper => inert with startup note, never requests.
    {
        const auto caps = negotiate_shared_helper(true, 11, seabraid::kSharedCapDecode, kMaskAll48);
        assert(!caps.active && caps.mask == 0 && caps.v11_downgrade_note);

        const auto r = sim_layer_step(true, 11, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 2, true, 0, 1, false, 1);
        assert(r.submitted);
        assert(r.req_flags == 0);
        assert(r.primary_runs_shared);
    }

    // 3. v12 helper with shared_cap == kSharedCapOff => inert with note, never requests.
    {
        const auto caps = negotiate_shared_helper(true, 12, seabraid::kSharedCapOff, kMaskAll48);
        assert(!caps.active && caps.mask == 0 && caps.v11_downgrade_note);

        const auto r = sim_layer_step(true, 12, seabraid::kSharedCapOff, kMaskAll48, 5, true, 2, true, 0, 1, false, 1);
        assert(r.req_flags == 0);
        assert(r.primary_runs_shared);
    }

    // 4. Layer not in mask => no request, primary computes shared.
    {
        const auto r = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskLayer5, 6, true, 4, true, 0, 16, false, 16);
        assert(r.submitted);
        assert(r.req_flags == 0);
        assert(r.primary_runs_shared);
        assert(r.routed_rows == 16 && r.shared_rows == 0);
    }

    // 5. Zero-pick layer (static !layers_present_ or dynamic original_row_.empty()) => no submit and no request.
    {
        const auto r_absent = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, false, 3, true, 0, 0, false, 1);
        assert(!r_absent.submitted && r_absent.req_flags == 0 && r_absent.primary_runs_shared);

        const auto r_zero_t1 = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 0, true, 0, 0, false, 1);
        assert(!r_zero_t1.submitted && r_zero_t1.req_flags == 0 && r_zero_t1.primary_runs_shared);

        const auto r_zero_t16 = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 0, true, 0, 0, false, 16);
        assert(!r_zero_t16.submitted && r_zero_t16.req_flags == 0 && r_zero_t16.primary_runs_shared);
    }

    // 6. resp_flags missing kRespSharedExpert => primary addend still produced (no drop).
    {
        for (int64_t n_tok : {1, 16}) {
            const auto r = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 2, true,
                                          /*helper_resp_flags=*/0u, (int32_t) n_tok, false, n_tok);
            assert(r.submitted);
            assert(r.req_flags == seabraid::kReqSharedExpert);
            assert(r.primary_runs_shared);
            assert(r.routed_rows == n_tok && r.shared_rows == 0);
        }
    }

    // 7. rows_lost => primary addend still produced.
    {
        const auto r = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 2, true,
                                      seabraid::kRespSharedExpert, 2, /*rows_lost=*/true, 1);
        assert(r.submitted);
        assert(r.req_flags == seabraid::kReqSharedExpert);
        assert(r.primary_runs_shared);
    }

    // 8. T=1 single-step decode and T=16 batched verify window row accounting when helper echoes kRespSharedExpert.
    {
        const auto r1 = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 1, true,
                                       seabraid::kRespSharedExpert, 2, false, 1);
        assert(r1.submitted && r1.req_flags == seabraid::kReqSharedExpert);
        assert(!r1.primary_runs_shared);
        assert(r1.routed_rows == 1 && r1.shared_rows == 1);
        assert(r1.routed_offset_rows == 0 && r1.shared_offset_rows == 1);

        const auto r16 = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 5, true,
                                        seabraid::kRespSharedExpert, 32, false, 16);
        assert(r16.submitted && r16.req_flags == seabraid::kReqSharedExpert);
        assert(!r16.primary_runs_shared);
        assert(r16.routed_rows == 16 && r16.shared_rows == 16);
        assert(r16.routed_offset_rows == 0 && r16.shared_offset_rows == 16);
    }

    // 9. Batch-2 per-slot row accounting (e.g. T=2..16 split across 2 slots, n_tok=8 per group or n_tok=10).
    {
        const auto r_b2 = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 47, true, 4, true,
                                         seabraid::kRespSharedExpert, 20, false, 10);
        assert(r_b2.submitted && r_b2.req_flags == seabraid::kReqSharedExpert);
        assert(!r_b2.primary_runs_shared);
        assert(r_b2.routed_rows == 10 && r_b2.shared_rows == 10);
        assert(r_b2.routed_offset_rows == 0 && r_b2.shared_offset_rows == 10);
    }

    // 10. Echoed kRespSharedExpert with wrong out_rows fails validation (falls back to primary).
    {
        const auto col = collect_shared_expert_rows(true, seabraid::kRespSharedExpert, false, 16,
                                                    seabraid::kOutPerToken, /*out_rows=*/16, true);
        assert(!col.ok && !col.helper_computed_shared && col.expected_rows == 32);
    }

    // 11. Non-per-token mode (kOutPerPick) never requests shared expert.
    {
        const auto r = sim_layer_step(true, 12, seabraid::kSharedCapDecode, kMaskAll48, 5, true, 2, /*per_token_mode=*/false,
                                      0, 0, false, 1);
        assert(r.submitted && r.req_flags == 0 && r.primary_runs_shared);
    }

    std::printf("decode_shared_helper_test: ALL 11 CASES PASSED\n");
    return 0;
}
