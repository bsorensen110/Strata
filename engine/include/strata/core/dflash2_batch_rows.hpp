#pragma once

namespace strata::core {

struct Dflash2BatchRowPlan {
    int context_rows = 0;
    int batch_rows = 0;
};

constexpr bool plan_dflash2_batch_rows(int n_new, int batch_capacity, Dflash2BatchRowPlan& plan) noexcept {
    if (n_new < 1 || batch_capacity < 1) return false;
    plan.batch_rows = n_new < batch_capacity ? n_new : batch_capacity;
    plan.context_rows = n_new - plan.batch_rows;
    return true;
}

}  // namespace strata::core
