#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::kernels {

struct AdaptiveLoopDepthConfig {
    bool enabled = false;
    int min_depth = 1;
};

template <typename ShouldStop>
inline int select_adaptive_loop_depth(const AdaptiveLoopDepthConfig& config, int full_depth,
                                      ShouldStop&& should_stop) {
    if (full_depth <= 0) return 0;
    if (!config.enabled) return full_depth;

    const int first_depth = std::max(1, std::min(config.min_depth, full_depth));
    for (int depth = first_depth; depth < full_depth; ++depth) {
        if (should_stop(depth)) return depth;
    }
    return full_depth;
}

struct ExactGreedyVerifyResult {
    std::vector<int32_t> committed_tokens;
    int accepted_drafts = 0;
    bool rejected = false;
};

// The callback must score the next token from the authoritative full-depth prefix.
template <typename AuthoritativeNext>
inline ExactGreedyVerifyResult verify_greedy_drafts(const std::vector<int32_t>& prefix,
                                                    const std::vector<int32_t>& drafts,
                                                    AuthoritativeNext&& authoritative_next) {
    ExactGreedyVerifyResult result;
    result.committed_tokens.reserve(drafts.size());
    std::vector<int32_t> verified_prefix = prefix;
    verified_prefix.reserve(prefix.size() + drafts.size());

    for (const int32_t draft : drafts) {
        const int32_t authoritative = authoritative_next(verified_prefix);
        if (draft != authoritative) {
            result.committed_tokens.push_back(authoritative);
            result.rejected = true;
            break;
        }
        result.committed_tokens.push_back(draft);
        verified_prefix.push_back(draft);
        ++result.accepted_drafts;
    }
    return result;
}

}  // namespace strata::kernels
