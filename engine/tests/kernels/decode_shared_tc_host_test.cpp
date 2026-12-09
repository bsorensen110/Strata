#include "../../src/kernels/cuda/decode_shared_options.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int blocks = 2560 / 32, rows = 640, tokens = 16;
struct Block {
    float scale;
    std::array<int, 32> q;
};

int dot(const Block& w, const Block& x, int lo, int hi) {
    int sum = 0;
    for (int j = lo; j < hi; ++j) sum += w.q[j] * x.q[j];
    return sum;
}

float simt(const Block* w, const Block* x) {
    std::array<float, 32> lane{};
    for (int l = 0; l < 32; ++l) {
        for (int warp = 0; warp < 4; ++warp) {
            float sum = 0;
            for (int b = warp * 8 + l / 4; b < blocks; b += 32) {
                const int lo = (l % 4) * 8;
                sum = std::fma(w[b].scale * x[b].scale, float(dot(w[b], x[b], lo, lo + 8)), sum);
            }
            lane[l] += sum;
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        const auto prev = lane;
        for (int l = 0; l < 32; ++l) lane[l] = prev[l] + prev[l ^ offset];
    }
    return lane[0];
}

float tc(const Block* w, const Block* x) {
    std::array<float, 4> warp{};
    for (int b = 0; b < blocks; ++b)
        warp[b % 4] = std::fma(w[b].scale * x[b].scale, float(dot(w[b], x[b], 0, 32)), warp[b % 4]);
    float sum = 0;
    for (float v : warp) sum += v;
    return sum;
}

uint32_t ulps(float a, float b) {
    auto ordered = [](float x) {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        return u & 0x80000000u ? 0x80000000u - (u & 0x7fffffffu) : 0x80000000u + u;
    };
    const uint32_t x = ordered(a), y = ordered(b);
    return x > y ? x - y : y - x;
}
}  // namespace

int main() {
    using strata::kernels::decode_shared::enabled;
    if (!enabled("1") || enabled(nullptr) || enabled("") || enabled("0") || enabled("10") || enabled("true"))
        return 1;

    // Host models of the two reduction orders. Use FP16-representable scales and a fixture
    // without near-zero cancellation; a global ULP bound is not implied.
    std::mt19937 rng(21473);
    auto fill = [&](Block& b) {
        b.scale = float(513 + rng() % 512) / 65536;
        for (int& q : b.q) q = int(rng() % 120) - 20;
    };
    std::vector<Block> x(tokens * blocks);
    for (auto& b : x) fill(b);
    uint32_t max_ulp = 0;
    for (int row = 0; row < rows; ++row) {
        std::array<Block, blocks> gate, up;
        for (auto& b : gate) fill(b);
        for (auto& b : up) fill(b);
        for (int t = 0; t < tokens; ++t) {
            for (const auto* w : {gate.data(), up.data()}) {
                const float a = simt(w, x.data() + t * blocks);
                const float b = tc(w, x.data() + t * blocks);
                if (!std::isfinite(a) || !std::isfinite(b)) return 2;
                const uint32_t error = ulps(a, b);
                if (error > max_ulp) max_ulp = error;
            }
        }
    }
    std::printf("host gate/up projection models: max ULP = %u\n", max_ulp);
    return max_ulp <= 4 ? 0 : 3;
}
