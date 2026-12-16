#include "../../tools/loop_bench/lpb1.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace strata::loop_bench;
    std::vector<uint8_t> payload(kLpbBytesPerToken, 0);
    payload[0] = 0x11;
    payload.back() = 0xee;
    const std::array<uint8_t, 32> expected = {
        'L', 'P', 'B', '1', 1, 0, 32, 0,
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        2, 0, 1, 0, 0x00, 0x0a, 0, 0,
        0x00, 0xa0, 0, 0, 0, 0, 0, 0,
    };
    std::vector<uint8_t> image;
    std::string error;
    if (!encode_lpb1(0x0102030405060708ull, 2, 1, payload.data(), payload.size(), image, error) ||
        image.size() != expected.size() + payload.size() ||
        !std::equal(expected.begin(), expected.end(), image.begin()) ||
        !std::equal(payload.begin(), payload.end(), image.begin() + expected.size())) {
        std::fprintf(stderr, "LPB1 output does not match the shared byte contract: %s\n", error.c_str());
        return 1;
    }
    const auto original = image;
    auto rejected = [&](uint64_t generation, uint16_t pass, uint16_t tokens, const uint8_t* data, size_t size) {
        error.clear();
        return !encode_lpb1(generation, pass, tokens, data, size, image, error) &&
               !error.empty() && image == original;
    };
    if (!rejected(0, 1, 1, payload.data(), payload.size()) ||
        !rejected(1, 0, 1, payload.data(), payload.size()) ||
        !rejected(1, 1, 0, payload.data(), payload.size()) ||
        !rejected(1, 1, 17, payload.data(), payload.size()) ||
        !rejected(1, 1, 1, nullptr, payload.size()) ||
        !rejected(1, 1, 1, payload.data(), payload.size() - 1)) {
        std::fprintf(stderr, "LPB1 did not refuse invalid output geometry\n");
        return 1;
    }
    payload.resize(16 * kLpbBytesPerToken, 0);
    error.clear();
    if (!encode_lpb1(1, 1, 16, payload.data(), payload.size(), image, error) ||
        image.size() != kLpbHeaderBytes + payload.size() || image[18] != 16 ||
        image[24] != 0 || image[25] != 0 || image[26] != 10) {
        std::fprintf(stderr, "LPB1 maximum-window geometry failed: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
