// include/strata/prefill/loop_exit.hpp - host-side policy for a future looped-prefill midpoint exit.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace strata::prefill {

using LoopExitScoreFn = float (*)(const float* previous, const float* current, std::size_t count, void* context);

struct LoopExitScorer {
    LoopExitScoreFn score = nullptr;
    void* context = nullptr;
};

struct LoopExitOptions {
    bool enabled = false;
    float threshold = 0.01f;
};

enum class LoopExitResult {
    Disabled,
    NotMidpoint,
    Continue,
    Exit,
    InvalidInput,
};

constexpr int loop_exit_midpoint_index(int total_passes) noexcept {
    return total_passes >= 2 ? (total_passes - 1) / 2 : -1;
}

inline float loop_exit_hidden_delta_rms(const float* previous, const float* current, std::size_t count, void*) noexcept {
    if (previous == nullptr || current == nullptr || count == 0) return std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double delta = static_cast<double>(current[i]) - static_cast<double>(previous[i]);
        sum += delta * delta;
    }
    return static_cast<float>(std::sqrt(sum / static_cast<double>(count)));
}

inline LoopExitScorer loop_exit_heuristic_scorer() noexcept {
    return {&loop_exit_hidden_delta_rms, nullptr};
}

inline LoopExitResult loop_exit_decide(const LoopExitOptions& options, const LoopExitScorer& scorer, int pass_index,
                                       int total_passes, const float* previous, const float* current, std::size_t count,
                                       float* score_out = nullptr) {
    if (!options.enabled) return LoopExitResult::Disabled;
    if (total_passes < 2 || pass_index < 0 || pass_index >= total_passes || !std::isfinite(options.threshold) ||
        options.threshold < 0.0f)
        return LoopExitResult::InvalidInput;
    if (pass_index != loop_exit_midpoint_index(total_passes)) return LoopExitResult::NotMidpoint;
    if (scorer.score == nullptr || previous == nullptr || current == nullptr || count == 0)
        return LoopExitResult::InvalidInput;

    const float score = scorer.score(previous, current, count, scorer.context);
    if (!std::isfinite(score) || score < 0.0f) return LoopExitResult::InvalidInput;
    if (score_out != nullptr) *score_out = score;
    return score <= options.threshold ? LoopExitResult::Exit : LoopExitResult::Continue;
}

}  // namespace strata::prefill
