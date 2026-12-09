#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline int64_t remote_min_picks() noexcept {
    static const int64_t minimum = [] {
        const char* value = std::getenv("STRATA_REMOTE_MIN_PICKS");
        if (value == nullptr || value[0] == '\0') return int64_t{0};
        const int previous_errno = errno;
        errno = 0;
        char* end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        const bool valid = end != value && *end == '\0' && errno != ERANGE && parsed >= 0;
        errno = previous_errno;
        if (!valid) return int64_t{0};
        return static_cast<int64_t>(parsed);
    }();
    return minimum;
}

inline bool remote_helper_selection_bypassed(int64_t helper_count, int64_t minimum) noexcept {
    return minimum > 1 && helper_count > 0 && helper_count < minimum;
}

}  // namespace strata::core
