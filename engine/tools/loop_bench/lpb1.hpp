#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::loop_bench {

inline constexpr size_t kLpbHeaderBytes = 32;
inline constexpr size_t kLpbBytesPerToken = 4u * 2560u * sizeof(float);

// Payload is already encoded as little-endian FP32 [tokens,4,2560].
inline bool encode_lpb1(uint64_t generation, uint16_t pass, uint16_t tokens,
                        const uint8_t* payload, size_t payload_bytes,
                        std::vector<uint8_t>& output, std::string& error) {
    if (generation == 0 || pass == 0 || tokens == 0 || tokens > 16 || payload == nullptr ||
        payload_bytes != size_t(tokens) * kLpbBytesPerToken) {
        error = "LPB1 requires a generation, extra pass and exact [1..16,4,2560] FP32 payload";
        return false;
    }

    std::vector<uint8_t> image(kLpbHeaderBytes + payload_bytes);
    auto write_le = [&](size_t offset, uint64_t value, size_t width) {
        for (size_t i = 0; i < width; ++i)
            image[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    };
    std::memcpy(image.data(), "LPB1", 4);
    write_le(4, 1, 2);
    write_le(6, kLpbHeaderBytes, 2);
    write_le(8, generation, 8);
    write_le(16, pass, 2);
    write_le(18, tokens, 2);
    write_le(20, 2560, 4);
    write_le(24, payload_bytes, 8);
    std::memcpy(image.data() + kLpbHeaderBytes, payload, payload_bytes);
    output.swap(image);
    return true;
}

}  // namespace strata::loop_bench
