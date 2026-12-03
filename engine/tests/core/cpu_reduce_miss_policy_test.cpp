#include <cstdio>

#include "strata/core/cpu_reduce_miss_policy.hpp"

int main() {
    int failed = 0;
    const auto check = [&](bool condition, const char* name) {
        if (!condition) {
            std::fprintf(stderr, "FAIL: %s\n", name);
            ++failed;
        }
    };
    check(strata::core::cpu_reduce_miss_allowed(true, false),
          "the existing reduced-miss path remains eligible without remote experts");
    check(!strata::core::cpu_reduce_miss_allowed(true, true),
          "per-pick remote rows must not use the weighted per-token verifier layout");
    check(!strata::core::cpu_reduce_miss_allowed(false, false),
          "other ineligible paths remain disabled");
    if (failed == 0) std::puts("cpu_reduce_miss_policy_test OK");
    return failed == 0 ? 0 : 1;
}
