#include "../../src/kernels/cuda/decode_shared_options.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {
constexpr int width = 2560, threads = 256, max_tokens = 16;
using Input = std::array<std::array<float, width>, max_tokens>;
using Weight = std::array<uint16_t, width>;

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float reduce_reference(std::array<float, 32> lanes) {
    for (int stride = 16; stride; stride /= 2)
        for (int lane = 0; lane < stride; ++lane)
            lanes[lane] += lanes[lane + stride];
    return lanes[0];
}

float separate_gate(const Weight& w, const std::array<float, width>& x) {
    std::array<float, 32> warps{};
    for (int warp = 0; warp < 8; ++warp) {
        std::array<float, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane)
            for (int pair = warp * 32 + lane; pair < width / 2; pair += threads) {
                const int i = 2 * pair;
                lanes[lane] = std::fma(from_bits(uint32_t(w[i]) << 16), x[i], lanes[lane]);
                lanes[lane] = std::fma(from_bits(uint32_t(w[i + 1]) << 16), x[i + 1], lanes[lane]);
            }
        warps[warp] = reduce_reference(lanes);
    }
    return reduce_reference(warps);
}

void xor_reduce(float* v) {
    for (int stride = 16; stride; stride /= 2)
        for (int l = 0; l < 32; ++l)
            if (!(l & stride)) {
                const float a = v[l], b = v[l ^ stride];
                v[l] = a + b;
                v[l ^ stride] = b + a;
            }
}

std::array<float, max_tokens> auxiliary_gate(const Weight& w, const Input& x, int nt) {
    std::array<std::array<float, threads>, max_tokens> accum{};
    for (int tid = 0; tid < threads; ++tid)
        for (int pass = 0; pass < 5; ++pass) {
            const int i = (tid + pass * threads) * 2;
            const uint32_t packed = uint32_t(w[i]) | (uint32_t(w[i + 1]) << 16);
            for (int t = 0; t < nt; ++t) {
                float& acc = accum[t][tid];
                acc = std::fma(from_bits(packed << 16), x[t][i], acc);
                acc = std::fma(from_bits(packed & 0xffff0000u), x[t][i + 1], acc);
            }
        }
    std::array<float, max_tokens> g{};
    for (int t = 0; t < nt; ++t) {
        std::array<float, 32> partial{};
        for (int warp = 0; warp < 8; ++warp) {
            auto* lanes = accum[t].data() + warp * 32;
            xor_reduce(lanes);
            partial[warp] = lanes[0];
        }
        xor_reduce(partial.data());
        g[t] = partial[0];
    }
    return g;
}

bool test_scale(float g) {
    const float sigmoid = 1.0f / (1.0f + std::exp(-g));
    const float denom = float(1.0 + double(std::exp(-g)));
    const float epilogue_sigmoid = 1.0f / denom;
    for (float v : {0.0f, -0.0f, 1.0f, -3.25f, 19.9375f, std::numeric_limits<float>::min(),
                    -std::numeric_limits<float>::denorm_min()}) {
        const float separate = v * sigmoid;
        const float epilogue = float(double(v) * epilogue_sigmoid);
        if (bits(separate) != bits(epilogue)) return false;
    }
    return true;
}
}  // namespace

int main() {
    using namespace strata::kernels::decode_shared;
    Input x;
    Weight w;
    std::mt19937 rng(63607);
    auto next = [&] { return float(int(rng() % 2047) - 1023) / 4096; };
    for (auto& q : w) q = uint16_t(bits(next()) >> 16);
    for (auto& row : x) for (float& v : row) v = next();
    for (int nt = 1; nt <= max_tokens; ++nt) {
        if (down_path(enabled(nullptr), true, true, nt) != DownPath::baseline ||
            down_path(enabled("01"), false, true, nt) != DownPath::baseline ||
            down_path(enabled("1"), true, true, nt) != DownPath::tc ||
            down_path(enabled("1"), false, true, nt) != (nt <= 8 ? DownPath::simt : DownPath::baseline))
            return 1;
        const auto g = auxiliary_gate(w, x, nt);
        for (int t = 0; t < nt; ++t) {
            if (bits(g[t]) != bits(separate_gate(w, x[t])) || !test_scale(g[t])) {
                std::fprintf(stderr, "host gate/scale bit mismatch at T=%d, token=%d\n", nt, t);
                return 2;
            }
        }
    }
    return 0;
}
