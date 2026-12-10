#pragma once

#include <cstdint>

namespace strata::program {

inline bool loop_batch_layout_fits(uint64_t available, uint64_t reserve, uint64_t slot_bytes, uint64_t slots) {
    return reserve <= available && (slots == 0 || slot_bytes <= (available - reserve) / slots);
}

}  // namespace strata::program
