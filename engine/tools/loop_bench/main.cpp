#include "fixture.hpp"
#include "strata/kernels/loop_traversal.hpp"

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <string>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace strata::loop_bench;
    if (argc < 3) {
        std::fprintf(stderr, "usage: loop_bench --make-fixture DIR --model GGUF --pack DIR --adapter FILE [--t N]\n"
                             "       loop_bench --dry-run DIR\n");
        return 2;
    }
    const std::string mode = argv[1];
    const std::filesystem::path dir = argv[2];
    std::string error;
    if (mode == "--dry-run" && argc == 3) {
        if (!validate_fixture(dir, error)) {
            std::fprintf(stderr, "LOOP_BENCH_FORMAT: %s\n", error.c_str());
            return 1;
        }
        std::printf("LOOP_BENCH_DRY_RUN_OK\n");
        return 0;
    }
    if (mode == "--bench") {
        const char* window = std::getenv("STRATA_LOOP_BENCH_WINDOW");
        if (window == nullptr || window[0] != '1') {
            std::fprintf(stderr, "LOOP_BENCH_WINDOW_REFUSED: set STRATA_LOOP_BENCH_WINDOW=1 only in the authorized GPU window\n");
            return 1;
        }
        if (!run_bench(dir, error)) {
            std::fprintf(stderr, "LOOP_BENCH_RUNTIME: %s\n", error.c_str());
            return 1;
        }
        std::printf("LOOP_BENCH_OK\n");
        return 0;
    }
    if (mode == "--selfcheck-log") {
        std::string error;
        std::vector<strata::kernels::LoopStep> plan;
        for (int64_t l = 16; l < 32; ++l) {
            strata::kernels::LoopStep step;
            step.layer = l;
            step.pass = 1;
            plan.push_back(step);
        }
        strata::kernels::LoopRangeContext ctx;
        ctx.lo = 16;
        ctx.hi = 32;
        ctx.tokens = 16;
        strata::kernels::loop_range_traverse_mock(strata::kernels::LoopRangeMode::CaptureSim,
                                                   ctx, plan, 1, error);
        const auto capture = strata::kernels::loop_launch_records();
        strata::kernels::loop_launch_mock(false);
        strata::kernels::loop_range_traverse_mock(strata::kernels::LoopRangeMode::EagerSim,
                                                   ctx, plan, 1, error);
        const auto eager = strata::kernels::loop_launch_records();
        if (capture != eager) {
            std::fprintf(stderr, "LOOP_BENCH_SELFCHECK_FAILED: capture/eager launch logs differ\n");
            return 1;
        }
        std::printf("LOOP_BENCH_SELFCHECK_OK\n");
        return 0;
    }
    if (mode != "--make-fixture") {
        std::fprintf(stderr, "LOOP_BENCH_ARGUMENT: unknown mode or arguments\n");
        return 2;
    }
    std::filesystem::path model, pack, adapter;
    int tokens = 16;
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "LOOP_BENCH_ARGUMENT: option requires a value\n");
            return 2;
        }
        const std::string opt = argv[i], value = argv[i + 1];
        if (opt == "--model" && model.empty()) model = value;
        else if (opt == "--pack" && pack.empty()) pack = value;
        else if (opt == "--adapter" && adapter.empty()) adapter = value;
        else if (opt == "--t") {
            const auto r = std::from_chars(value.data(), value.data() + value.size(), tokens);
            if (r.ec != std::errc{} || r.ptr != value.data() + value.size()) {
                std::fprintf(stderr, "LOOP_BENCH_ARGUMENT: invalid token count\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "LOOP_BENCH_ARGUMENT: unknown or duplicate option %s\n", opt.c_str());
            return 2;
        }
    }
    if (!make_fixture(dir, model, pack, adapter, tokens, error)) {
        std::fprintf(stderr, "LOOP_BENCH_FIXTURE: %s\n", error.c_str());
        return 1;
    }
    std::printf("LOOP_BENCH_FIXTURE_OK\n");
    return 0;
}
