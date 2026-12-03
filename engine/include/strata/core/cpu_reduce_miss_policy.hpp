#pragma once

namespace strata::core {

constexpr bool cpu_reduce_miss_allowed(bool otherwise_eligible, bool has_remote_experts) noexcept {
    return otherwise_eligible && !has_remote_experts;
}

}  // namespace strata::core
