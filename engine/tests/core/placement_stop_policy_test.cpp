#include "strata/core/placement_stop_policy.hpp"

#include <cstdio>

int main() {
    using State = seabraid::strata_adapter::PlacementDriver::State;
    using strata::core::placement_driver_should_stop;
    if (placement_driver_should_stop(true, State::kLive) ||
        placement_driver_should_stop(true, State::kDegraded) ||
        !placement_driver_should_stop(false, State::kLive) ||
        !placement_driver_should_stop(true, State::kDead)) {
        std::fprintf(stderr, "placement stop policy failed\n");
        return 1;
    }
    return 0;
}
