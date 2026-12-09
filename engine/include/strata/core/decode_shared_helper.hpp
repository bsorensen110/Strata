#pragma once

#include <cstdint>
#include <cstdlib>

#include "strata/seabraid/channel_layout.hpp"

namespace strata::core {

/// Default-off env knob gating v12 decode shared-expert offload on the engine side.
inline bool decode_shared_helper_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DECODE_SHARED_HELPER");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

struct SharedHelperCaps {
    bool active = false;
    uint64_t mask = 0;
    bool v11_downgrade_note = false;
};

/// Negotiate v12 shared-expert offload capability at helper attach/load.
/// Only meaningful at kVersion >= 12 with shared_cap == kSharedCapDecode; a v11
/// (or shared_cap == 0) helper yields inert behaviour and requests a one-line
/// startup note when the engine knob is enabled.
inline constexpr SharedHelperCaps negotiate_shared_helper(bool knob_on, uint32_t version, uint32_t shared_cap,
                                                          uint64_t shared_layers_mask) noexcept {
    if (!knob_on) return {};
    if (version < 12 || shared_cap != seabraid::kSharedCapDecode) {
        return {false, 0ULL, true};
    }
    return {true, shared_layers_mask, false};
}

/// Per-layer mask membership (covers layers 0..63; inert when caps are inactive).
inline constexpr bool shared_layer_in_mask(bool caps_active, uint64_t mask, int64_t layer) noexcept {
    return caps_active && layer >= 0 && layer < 64 && ((mask & (1ULL << layer)) != 0);
}

/// Decide whether to set kReqSharedExpert on a helper request.
/// Must be called ONLY along the submit path after zero-pick early returns
/// (`!layers_present_[layer]` and `original_row_.empty()`), so `will_submit`
/// is true iff the layer is actually submitting a request to the helper.
inline constexpr bool should_request_shared_expert(bool knob_on, bool caps_active, uint64_t mask, int64_t layer,
                                                   bool per_token_mode, bool will_submit,
                                                   bool already_computed = false,
                                                   bool graph_offload = true) noexcept {
    return knob_on && per_token_mode && will_submit && !already_computed && graph_offload &&
           shared_layer_in_mask(caps_active, mask, layer);
}

struct SharedCollectDecision {
    bool ok = false;
    bool helper_computed_shared = false;
    int64_t expected_rows = 0;
    int64_t routed_rows = 0;
    int64_t shared_rows = 0;
};

/// Validate helper response echo and decide whether helper shared rows replace
/// the primary's computed shared addend (or fall back to primary).
inline constexpr SharedCollectDecision collect_shared_expert_rows(bool requested, uint32_t resp_flags, bool rows_lost,
                                                                  int64_t n_tok, int32_t out_mode, int32_t out_rows,
                                                                  bool per_token_mode) noexcept {
    if (!per_token_mode || rows_lost || n_tok <= 0) {
        return {false, false, 0, 0, 0};
    }
    const bool echoed = requested && ((resp_flags & seabraid::kRespSharedExpert) != 0);
    const int64_t expected = echoed ? (2 * n_tok) : n_tok;
    if (out_mode != seabraid::kOutPerToken || out_rows != expected) {
        return {false, false, expected, 0, 0};
    }
    if (echoed) {
        return {true, true, expected, n_tok, n_tok};
    }
    return {true, false, expected, n_tok, 0};
}

}  // namespace strata::core
