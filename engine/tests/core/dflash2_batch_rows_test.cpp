#include "strata/core/dflash2_batch_rows.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* expression, int line) {
    if (ok) return;
    std::fprintf(stderr, "FAIL dflash2_batch_rows_test:%d: %s\n", line, expression);
    ++failures;
}

#define CHECK(expression) check((expression), #expression, __LINE__)

strata::core::Dflash2BatchRowPlan check_plan(int n_new, int batch_capacity) {
    strata::core::Dflash2BatchRowPlan plan;
    CHECK(strata::core::plan_dflash2_batch_rows(n_new, batch_capacity, plan));
    CHECK(plan.context_rows >= 0);
    CHECK(plan.batch_rows >= 1);
    CHECK(plan.batch_rows <= batch_capacity);
    CHECK(plan.context_rows + plan.batch_rows == n_new);

    int next_pos = 0;
    for (int row = 0; row < plan.context_rows; ++row) CHECK(row == next_pos++);
    for (int row = 0; row < plan.batch_rows; ++row) CHECK(plan.context_rows + row == next_pos++);
    CHECK(next_pos == n_new);
    return plan;
}

}  // namespace

int main() {
    strata::core::Dflash2BatchRowPlan invalid;
    CHECK(!strata::core::plan_dflash2_batch_rows(-1, 8, invalid));
    CHECK(!strata::core::plan_dflash2_batch_rows(0, 8, invalid));
    CHECK(!strata::core::plan_dflash2_batch_rows(1, 0, invalid));

    for (int kp = 1; kp <= 16; ++kp) {
        check_plan(kp, 8);
    }
    for (int kp0 = 1; kp0 <= 16; ++kp0) {
        for (int kp1 = 1; kp1 <= 16; ++kp1) {
            const auto slot0 = check_plan(kp0, 8);
            const auto slot1 = check_plan(kp1, 8);
            CHECK(slot0.context_rows + slot0.batch_rows + slot1.context_rows + slot1.batch_rows == kp0 + kp1);
        }
    }
    CHECK(strata::core::plan_dflash2_batch_rows(1, 8, invalid) && invalid.context_rows == 0 && invalid.batch_rows == 1);
    CHECK(strata::core::plan_dflash2_batch_rows(8, 8, invalid) && invalid.context_rows == 0 && invalid.batch_rows == 8);
    CHECK(strata::core::plan_dflash2_batch_rows(9, 8, invalid) && invalid.context_rows == 1 && invalid.batch_rows == 8);
    CHECK(strata::core::plan_dflash2_batch_rows(16, 8, invalid) && invalid.context_rows == 8 && invalid.batch_rows == 8);

    if (failures != 0) return 1;
    std::puts("dflash2_batch_rows_test: ok");
    return 0;
}
