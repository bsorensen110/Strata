#include "strata/program/seabraid_hot_seed.hpp"

#include <array>
#include <cstdio>
#include <set>

using namespace strata::program;

namespace {

using Ranking = std::vector<HotSeedPair>;
using Assignment = std::pair<int, HotSeedPair>;
constexpr int layers = 2;
constexpr int experts = 5;
constexpr uint64_t reserve = 512ull << 20;
constexpr std::array<uint64_t, layers> cost{256, 512};
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

// Model the primary's contiguous quota ranges; a skipped pair never gets here.
std::vector<Assignment> primary_fill(const Ranking& ranked, std::array<int, layers> quota) {
    std::vector<Assignment> assigned;
    std::array<int, layers> used{};
    for (const auto& pair : ranked) {
        const auto layer = (size_t) pair.first;
        if (used[layer] == quota[layer]) continue;
        const int base = layer == 0 ? 0 : quota[0];
        assigned.emplace_back(base + used[layer]++, pair);
    }
    return assigned;
}

std::set<HotSeedPair> resident(const std::vector<Assignment>& assigned) {
    std::set<HotSeedPair> held;
    for (const auto& entry : assigned) held.insert(entry.second);
    return held;
}

size_t at(const HotSeedPair& pair) { return (size_t) (pair.first * experts + pair.second); }

Ranking legacy_plan(const Ranking& ranked, const std::set<HotSeedPair>& held, const std::vector<uint8_t>& claimed,
                    int slots, uint64_t cap) {
    Ranking result;
    std::set<HotSeedPair> picked;
    uint64_t used = 0;
    for (const auto& pair : ranked) {
        if (held.count(pair) || claimed[at(pair)] || picked.count(pair)) continue;
        if (used + cost[(size_t) pair.first] > cap) break;
        result.push_back(pair);
        picked.insert(pair);
        used += cost[(size_t) pair.first];
        if (result.size() == (size_t) slots) break;
    }
    return result;
}

HotSeedPlan plan(const Ranking& ranked, const std::set<HotSeedPair>& held, const std::vector<uint8_t>& claimed,
                 int slots, uint64_t cap, int k, size_t profiled, Ranking& out) {
    return hot_seed_helper_plan(ranked, layers, experts, claimed, slots, true, reserve + cap, k, profiled,
                                [&](const auto& pair) { return held.count(pair) != 0; },
                                [](int32_t layer) { return cost[(size_t) layer]; },
                                [&](int64_t i, const auto& pair) {
                                    check(i == (int64_t) out.size(), "plan row index is contiguous");
                                    out.push_back(pair);
                                });
}

void check_order(const Ranking& ranked, const Ranking& seeds, const Ranking& expected_helper) {
    std::vector<uint8_t> claimed(layers * experts, 0);
    Ranking remaining;
    const auto legacy = primary_fill(ranked, {1, 2});
    for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
        int k = -1;
        std::string why;
        check(hot_seed_parse(value, k, why) && k == 0, "unset, empty and zero disable hot-seed");
        const auto off = primary_fill(hot_seed_primary_order(ranked, layers, k, remaining), {1, 2});
        check(off == legacy, "off preserves exact ordered (slot, pair) assignments");
        Ranking actual;
        plan(ranked, resident(off), claimed, 4, 1536, k, ranked.size(), actual);
        check(actual == legacy_plan(ranked, resident(legacy), claimed, 4, 1536), "off preserves the legacy plan rows");
    }

    const auto& eligible = hot_seed_primary_order(ranked, layers, 2, remaining);
    const auto primary = primary_fill(eligible, {1, 2});
    const auto held = resident(primary);
    check(held == std::set<HotSeedPair>{{0, 2}, {1, 2}, {1, 3}} && primary.size() == legacy.size(),
          "each layer backfills the skipped ranks without consuming quota");
    const auto tail = primary_fill(eligible, {4, 1});
    check(tail.size() == 4 && std::none_of(tail.begin(), tail.end(), [](const auto& a) { return a.first == 3; }) &&
              resident(tail) == std::set<HotSeedPair>{{0, 2}, {0, 3}, {0, 4}, {1, 2}},
          "a layer with too few eligible experts leaves its quota tail empty");

    Ranking actual;
    const auto result = plan(ranked, held, claimed, 10, 4096, 2, ranked.size(), actual);
    check(result.seeded == (int64_t) seeds.size() && actual.size() >= seeds.size() &&
              std::equal(seeds.begin(), seeds.end(), actual.begin()),
          "helper plan starts with all seeds in file order");
    check(actual == expected_helper && result.count + (int64_t) primary.size() == (int64_t) ranked.size(),
          "helper follows the seeds with the remaining unheld ranks without losing experts");
}

void check_caps_and_claims() {
    const Ranking ranked{{0, 1}, {0, 0}, {1, 1}, {0, 2}, {1, 0}, {0, 3}};
    std::vector<uint8_t> claimed(layers * experts, 0);
    Ranking actual;
    auto result = plan(ranked, {}, claimed, 10, 512, 1000, ranked.size(), actual);
    check(actual == Ranking{{0, 1}, {0, 0}} && result.bytes == 512 && result.seeded == result.count,
          "pass A reaches the shared byte cap; pass B adds nothing");
    actual.clear();
    result = plan(ranked, {}, claimed, 10, 768, 1000, ranked.size(), actual);
    check(actual == Ranking{{0, 1}, {0, 0}} && result.bytes == 512,
          "both passes stop at the first expert that would exceed the cap, not a cheaper later expert");
    actual.clear();
    result = plan(ranked, {}, claimed, 1, 4096, 1000, ranked.size(), actual);
    check(actual == Ranking{{0, 1}} && result.seeded == result.count, "pass A can exhaust the slot cap");
    actual.clear();
    claimed[at({1, 1})] = 1;
    result = plan(ranked, {{0, 1}}, claimed, 10, 4096, 2, 3, actual);
    check(result.seeded == 1 && actual == Ranking{{0, 0}, {0, 2}, {1, 0}, {0, 3}},
          "held and claimed seeds are excluded; the unranked auto-size tail is not seeded");
}

void check_parse() {
    int k = 0;
    std::string why;
    check(hot_seed_parse("10", k, why) && k == 10, "positive integer parses");
    for (const char* bad : {"-1", "-0", "+1", " 1", "1 ", "1.5", "1x", "auto", "9999999999999999999999"}) {
        check(!hot_seed_parse(bad, k, why) && why.find("SEABRAID_STRATA_HOT_SEED") != std::string::npos,
              "invalid hot-seed setting is refused with a diagnostic");
    }
}

}  // namespace

int main() {
    check_parse();
    check_order({{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}},
                {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 3}, {0, 4}, {1, 4}});
    check_order({{1, 0}, {0, 0}, {0, 1}, {1, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {0, 4}, {1, 4}},
                {{1, 0}, {0, 0}, {0, 1}, {1, 1}}, {{1, 0}, {0, 0}, {0, 1}, {1, 1}, {0, 3}, {0, 4}, {1, 4}});
    check_caps_and_claims();
    if (failures == 0) std::printf("seabraid_hot_seed_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
