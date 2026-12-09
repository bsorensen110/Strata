#include "strata/core/expert_source.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

class ColdSource final : public strata::core::ExpertSource {
public:
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    bool warms() const override { return true; }
    void warm(int64_t layer, const int64_t*, int64_t) override {
        if (layer == 2) warmed_layer_2.store(true, std::memory_order_relaxed);
        if (layer == 3) warmed_layer_3.store(true, std::memory_order_relaxed);
    }

    std::atomic<bool> warmed_layer_2{false};
    std::atomic<bool> warmed_layer_3{false};
};

}  // namespace

int main() {
    constexpr int64_t n_embd = 8;
    constexpr int64_t n_expert = 4;
    std::vector<std::vector<uint16_t>> routers(4, std::vector<uint16_t>(n_embd * n_expert, 0));
    for (auto& router : routers) router[n_embd] = 0x3f80;  // expert 1 wins for an all-ones activation

    ColdSource source;
    strata::core::RouterLookahead lookahead;
    std::string error;
    if (!lookahead.start(std::move(routers), n_embd, n_expert, 1, &source, error)) {
        std::fprintf(stderr, "RouterLookahead start failed: %s\n", error.c_str());
        return 1;
    }
    lookahead.set_depth(2);

    std::vector<float> activation(n_embd, 1.0f);
    std::vector<int32_t> residency(4 * n_expert, -1);
    lookahead.submit(1, activation.data(), 1, residency.data());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!source.warmed_layer_2.load(std::memory_order_relaxed) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    while (!source.warmed_layer_3.load(std::memory_order_relaxed) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (!source.warmed_layer_2.load(std::memory_order_relaxed) ||
        !source.warmed_layer_3.load(std::memory_order_relaxed)) {
        std::fprintf(stderr, "depth-2 lookahead did not warm both layer 2 and layer 3\n");
        return 1;
    }
    return 0;
}
