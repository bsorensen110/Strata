#include "strata/kernels/loop_traversal.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace strata::kernels;
    std::vector<LoopStep> plan;
    for (int64_t l = 16; l < 32; ++l) {
        LoopStep step;
        step.layer = l;
        step.pass = (l == 16) ? 1 : 1;
        plan.push_back(step);
    }
    LoopRangeContext ctx;
    ctx.lo = 16;
    ctx.hi = 32;
    ctx.tokens = 16;
    std::string error;
    if (!loop_range_traverse_mock(LoopRangeMode::CaptureSim, ctx, plan, 1, error)) {
        std::fprintf(stderr, "capture mock failed: %s\n", error.c_str());
        return 1;
    }
    const auto capture = loop_launch_records();
    loop_launch_mock(false);
    if (!loop_range_traverse_mock(LoopRangeMode::EagerSim, ctx, plan, 1, error)) {
        std::fprintf(stderr, "eager mock failed: %s\n", error.c_str());
        return 1;
    }
    const auto eager = loop_launch_records();
    if (capture != eager) {
        std::fprintf(stderr, "capture/eager ordered launch logs differ\n");
        return 1;
    }
    if (capture.size() != plan.size() * 2) {
        std::fprintf(stderr, "unexpected mock launch count\n");
        return 1;
    }
    std::printf("LOOP_TRAVERSAL_MOCK_OK launches=%zu\n", capture.size());
    return 0;
}
