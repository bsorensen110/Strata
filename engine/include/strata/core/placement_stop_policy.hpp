#pragma once

#include "placement_driver.hpp"

namespace strata::core {

inline bool placement_driver_should_stop(bool tick_ok, seabraid::strata_adapter::PlacementDriver::State state) noexcept {
    return !tick_ok || state == seabraid::strata_adapter::PlacementDriver::State::kDead;
}

}
