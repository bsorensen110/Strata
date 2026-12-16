#pragma once

#include "strata/kernels/loop_adapter.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels {

enum class LoopRangeMode : uint8_t { CaptureSim = 0, EagerSim = 1 };

struct LoopRangeContext {
    void* stream = nullptr;
    void* state = nullptr;
    const float* act_current = nullptr;
    const float* act_previous = nullptr;
    const int32_t* pos_logical = nullptr;
    const int32_t* pos_rope = nullptr;
    int pass = 0;
    int64_t lo = 0;
    int64_t hi = 0;
    int tokens = 0;
};

struct LoopLaunchRecord {
    std::string name;
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t grid_z = 0;
    bool operator==(const LoopLaunchRecord& other) const {
        return name == other.name && grid_x == other.grid_x &&
               grid_y == other.grid_y && grid_z == other.grid_z;
    }
};

inline std::mutex& loop_launch_log_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline std::vector<LoopLaunchRecord>& loop_launch_log() {
    static std::vector<LoopLaunchRecord> log;
    return log;
}

inline bool& loop_launch_mock_mode() {
    static bool mock = false;
    return mock;
}

inline void loop_launch_mock(bool enabled) {
    std::lock_guard<std::mutex> lock(loop_launch_log_mutex());
    loop_launch_mock_mode() = enabled;
    if (enabled) loop_launch_log().clear();
}

inline std::vector<LoopLaunchRecord> loop_launch_records() {
    std::lock_guard<std::mutex> lock(loop_launch_log_mutex());
    return loop_launch_log();
}

inline void loop_launch_record(const char* name, uint32_t grid_x, uint32_t grid_y = 1, uint32_t grid_z = 1) {
    std::lock_guard<std::mutex> lock(loop_launch_log_mutex());
    if (loop_launch_mock_mode()) loop_launch_log().push_back({name, grid_x, grid_y, grid_z});
}

using LoopRangePre = std::function<bool(size_t step, int group)>;
using LoopRangePost = std::function<bool(size_t step, int group)>;

inline bool loop_range_traverse(const LoopRangeContext& ctx,
                                const std::vector<LoopStep>& plan,
                                int groups,
                                LoopRangePre pre,
                                LoopRangePost post,
                                std::string& error) {
    if (ctx.lo > ctx.hi) {
        error = "loop range: lo exceeds hi";
        return false;
    }
    if (groups < 1 || ctx.tokens < 1) {
        error = "loop range: invalid group or token count";
        return false;
    }
    if (!pre || !post) {
        error = "loop range: missing pre/post schedule";
        return false;
    }
    for (int group = 0; group < groups; ++group)
        if (!pre(0, group)) return false;
    for (size_t step = 0; step < plan.size(); ++step) {
        for (int group = 0; group < groups; ++group) {
            if (!post(step, group)) return false;
            if (step + 1 < plan.size() && !pre(step + 1, group)) return false;
        }
    }
    return true;
}

inline bool loop_range_traverse_mock(LoopRangeMode mode,
                                     const LoopRangeContext& ctx,
                                     const std::vector<LoopStep>& plan,
                                     int groups,
                                     std::string& error) {
    (void) mode;
    loop_launch_mock(true);
    auto pre = [&](size_t step, int group) {
        const LoopStep& s = plan[step];
        loop_launch_record("loop.pre", uint32_t(group + 1), uint32_t(s.pass + 1), uint32_t(ctx.tokens));
        return true;
    };
    auto post = [&](size_t step, int group) {
        const LoopStep& s = plan[step];
        loop_launch_record("loop.post", uint32_t(s.layer - ctx.lo + 1), uint32_t(group + 1), uint32_t(ctx.tokens));
        return true;
    };
    return loop_range_traverse(ctx, plan, groups, pre, post, error);
}

}  // namespace strata::kernels
