#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::loop_bench {

inline bool encode_stg1(uint64_t generation, uint16_t pass, uint16_t stage_count,
                        const uint8_t* records, size_t record_bytes,
                        std::vector<uint8_t>& output, std::string& error) {
    constexpr size_t kHeaderBytes = 32;
    if (generation == 0 || pass == 0 || records == nullptr ||
        record_bytes != size_t(stage_count) * 16u) {
        error = "STG1 requires a generation, extra pass and exact 16-byte stage records";
        return false;
    }
    std::vector<uint8_t> image(kHeaderBytes + record_bytes);
    auto write_le = [&](size_t offset, uint64_t value, size_t width) {
        for (size_t i = 0; i < width; ++i)
            image[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    };
    std::memcpy(image.data(), "STG1", 4);
    write_le(4, 1, 2);
    write_le(6, kHeaderBytes, 2);
    write_le(8, generation, 8);
    write_le(16, pass, 2);
    write_le(18, stage_count, 2);
    write_le(20, record_bytes, 8);
    std::memcpy(image.data() + kHeaderBytes, records, record_bytes);
    output.swap(image);
    return true;
}

}  // namespace strata::loop_bench
