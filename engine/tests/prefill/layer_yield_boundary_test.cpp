#include "strata/prefill/layer_yield_policy.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* expression, int line) {
    if (ok) return;
    std::fprintf(stderr, "FAIL layer_yield_boundary_test:%d: %s\n", line, expression);
    ++failures;
}

#define CHECK(expression) check((expression), #expression, __LINE__)

}  // namespace

int main() {
    constexpr int core_begin = 16;
    constexpr int core_end = 32;
    CHECK(!strata::prefill::layer_yield_due(15, core_begin, core_end, 1));
    CHECK(strata::prefill::layer_yield_due(16, core_begin, core_end, 1));
    CHECK(strata::prefill::layer_yield_due(30, core_begin, core_end, 1));
    CHECK(!strata::prefill::layer_yield_due(31, core_begin, core_end, 1));
    CHECK(!strata::prefill::layer_yield_due(32, core_begin, core_end, 1));
    CHECK(strata::prefill::layer_yield_due(19, core_begin, core_end, 4));
    CHECK(strata::prefill::layer_yield_due(23, core_begin, core_end, 4));
    CHECK(!strata::prefill::layer_yield_due(20, core_begin, core_end, 4));
    CHECK(!strata::prefill::layer_yield_due(16, core_begin, core_end, 0));

    if (failures != 0) return 1;
    std::puts("layer_yield_boundary_test: ok");
    return 0;
}
