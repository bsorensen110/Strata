#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

using HotSeedPair = std::pair<int32_t, int32_t>;

inline bool hot_seed_parse(const char* value, int& k, std::string& why) {
    k = 0;
    if (value == nullptr || *value == '\0') return true;
    const char* end = value + std::strlen(value);
    int parsed = 0;
    const auto result = std::from_chars(value, end, parsed);
    if (*value >= '0' && *value <= '9' && result.ec == std::errc{} && result.ptr == end) {
        k = parsed;
        return true;
    }
    why = "SEABRAID_STRATA_HOT_SEED: expected 0 or a positive integer";
    return false;
}

class HotSeedRanks {
public:
    HotSeedRanks(size_t layers, int k) : next_(layers, 0), k_(k) {}

    bool seeded(int32_t layer) { return next_[(size_t) layer]++ < (size_t) k_; }

private:
    std::vector<size_t> next_;
    int k_;
};

// The profile reader has already validated the layer and expert indices.
inline const std::vector<HotSeedPair>& hot_seed_primary_order(const std::vector<HotSeedPair>& ranked,
                                                              size_t layers, int k,
                                                              std::vector<HotSeedPair>& remaining) {
    if (k == 0) return ranked;
    HotSeedRanks ranks(layers, k);
    remaining.clear();
    remaining.reserve(ranked.size());
    for (const auto& pair : ranked)
        if (!ranks.seeded(pair.first)) remaining.push_back(pair);
    return remaining;
}

struct HotSeedPlan {
    int64_t count = 0;
    int64_t seeded = 0;
    uint64_t bytes = 0;
};

template <class PrimaryHolds, class SlotBytes, class Write>
HotSeedPlan hot_seed_helper_plan(const std::vector<HotSeedPair>& ranked, int64_t layers, int64_t experts,
                                const std::vector<uint8_t>& claimed, int slots, bool auto_size, uint64_t free_bytes,
                                int k, size_t profiled, PrimaryHolds primary_holds, SlotBytes slot_bytes, Write write) {
    HotSeedPlan plan;
    std::vector<uint8_t> picked(claimed.size(), 0);
    auto valid = [&](const HotSeedPair& pair) {
        return pair.first >= 0 && pair.first < layers && pair.second >= 0 && pair.second < experts;
    };
    auto take = [&](const HotSeedPair& pair) {
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary_holds(pair) || claimed[index] || picked[index]) return true;
        const uint64_t bytes = slot_bytes(pair.first);
        if (auto_size && plan.bytes + bytes + (512ull << 20) > free_bytes) return false;
        write(plan.count, pair);
        ++plan.count;
        plan.bytes += bytes;
        picked[index] = 1;
        return plan.count < slots;
    };
    if (k > 0) {
        HotSeedRanks ranks((size_t) layers, k);
        // Auto sizing appends unranked pairs; those belong only to the remainder pass.
        for (size_t i = 0, end = std::min(profiled, ranked.size()); i < end; ++i) {
            const auto& pair = ranked[i];
            if (valid(pair) && ranks.seeded(pair.first) && !take(pair)) break;
        }
        plan.seeded = plan.count;
    }
    if (plan.count < slots) {
        for (const auto& pair : ranked) {
            if (!valid(pair)) continue;
            if (!take(pair)) break;
        }
    }
    return plan;
}

}  // namespace strata::program
