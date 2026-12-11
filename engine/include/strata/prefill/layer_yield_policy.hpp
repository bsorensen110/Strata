#pragma once

namespace strata::prefill {

constexpr bool layer_yield_due(int layer, int layer_begin, int layer_end, int every) noexcept {
    return every > 0 && layer >= layer_begin && layer + 1 < layer_end &&
           (layer - layer_begin + 1) % every == 0;
}

}  // namespace strata::prefill
