#include "strata/kernels/loop_adaptive_depth.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

void test_depth_controller() {
    using namespace strata::kernels;
    int calls = 0;
    AdaptiveLoopDepthConfig config;
    CHECK(select_adaptive_loop_depth(config, 4, [&](int) { ++calls; return true; }) == 4);
    CHECK(calls == 0);

    config.enabled = true;
    config.min_depth = 2;
    CHECK(select_adaptive_loop_depth(config, 4, [&](int depth) { return depth == 3; }) == 3);
    CHECK(select_adaptive_loop_depth(config, 4, [](int) { return false; }) == 4);
    config.min_depth = 0;
    CHECK(select_adaptive_loop_depth(config, 2, [](int depth) { return depth == 1; }) == 1);
}

void test_exact_greedy_verify_bookkeeping() {
    using namespace strata::kernels;
    const std::vector<int32_t> prefix = {10, 11};
    const std::vector<int32_t> drafts = {12, 13, 14};
    auto score = [](const std::vector<int32_t>& context) {
        if (context.size() == 2) return int32_t{12};
        if (context.size() == 3) return int32_t{13};
        return int32_t{99};
    };

    const ExactGreedyVerifyResult result = verify_greedy_drafts(prefix, drafts, score);
    CHECK(result.accepted_drafts == 2);
    CHECK(result.rejected);
    CHECK((result.committed_tokens == std::vector<int32_t>{12, 13, 99}));

    const ExactGreedyVerifyResult accepted =
        verify_greedy_drafts(prefix, std::vector<int32_t>{12, 13}, score);
    CHECK(accepted.accepted_drafts == 2);
    CHECK(!accepted.rejected);
    CHECK((accepted.committed_tokens == std::vector<int32_t>{12, 13}));
}

}  // namespace

int main() {
    test_depth_controller();
    test_exact_greedy_verify_bookkeeping();
    std::printf("loop_adaptive_depth_host_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
