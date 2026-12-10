#include "strata/core/seabraid_hot_mirror.hpp"
#include "strata/program/seabraid_hot_share.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>

namespace {
using namespace strata::core::seabraid_hot_mirror;

constexpr Owner P = Owner::Primary;
constexpr Owner H = Owner::Helper;
constexpr Owner U = Owner::Uncovered;
constexpr Owner S = Owner::Skipped;
constexpr Window kWindow{4, true, HelperState::Ready};  // token count, supported host path, helper state

// Picks are in token-major order and carry the legacy owner; residency is for this layer and active helper.
const std::vector<Pick> kPicks = {
    {4, P}, {1, P},
    {4, P}, {1, P},
    {3, P}, {0, H},
    {3, P}, {2, P},
};
const std::vector<Residency> kResidency = {
    // Primary, helper-exclusive, helper-mirror.
    {false, true,  false},
    {true,  false, true},
    {true,  false, false},
    {true,  false, false},
    {true,  false, true},
    {false, false, true},
};
const std::vector<Owner> kLegacy = {P, P, P, P, P, H, P, P};
const std::vector<Owner> kMoveOne = {P, H, P, H, P, H, P, P};

Budget fixture_budget() {
    Budget budget{};
    budget.primary_pick_us = 10;
    budget.helper_pick_us = 7;
    budget.local_us = 0;
    budget.handoff_us = 3;
    budget.margin_us = 2;
    budget.max_groups = 2;
    return budget;
}

int failures = 0;

void expect_owners(const char* test, const std::vector<Owner>& actual, const std::vector<Owner>& expected) {
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "FAIL: %s: %zu owners, expected %zu\n", test, actual.size(), expected.size());
        ++failures;
        return;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] == expected[i]) continue;
        std::fprintf(stderr, "FAIL: %s: pick %zu: owner %d, expected %d\n",
                     test, i, static_cast<int>(actual[i]), static_cast<int>(expected[i]));
        ++failures;
    }
}

void test_whole_groups_and_cap() {
    auto budget = fixture_budget();
    expect_owners("both cards, both repeated mirror groups", select(kWindow, kPicks, kResidency, budget),
                  {H, H, H, H, P, H, P, P});

    budget.max_groups = 1;
    // The two groups save equally. Expert 1 wins the ID tie even though 4 is routed first.
    expect_owners("one group, not one pick", select(kWindow, kPicks, kResidency, budget), kMoveOne);
    budget.max_groups = 0;
    expect_owners("zero group cap", select(kWindow, kPicks, kResidency, budget), kLegacy);
}

void test_finish_time() {
    auto budget = fixture_budget();
    // Max finish time goes 70 -> 50 -> 38 us; the second move must use the updated loads.
    budget.margin_us = 20;
    expect_owners("equal to margin is not enough", select(kWindow, kPicks, kResidency, budget), kLegacy);
    budget.margin_us = 19;
    expect_owners("only the first move clears the margin", select(kWindow, kPicks, kResidency, budget), kMoveOne);

    budget = fixture_budget();
    budget.handoff_us = 50;
    expect_owners("handoff makes the helper finish later", select(kWindow, kPicks, kResidency, budget), kLegacy);
    budget.local_us = 20;
    expect_owners("local work tips the critical path back to primary", select(kWindow, kPicks, kResidency, budget),
                  kMoveOne);

    auto picks = kPicks;
    picks.back().expert = 1;
    budget = fixture_budget();
    budget.helper_pick_us = 18;
    // The three-pick group would finish at 75 us on the helper, past the 70 us baseline.
    expect_owners("calibrated service favors the smaller group", select(kWindow, picks, kResidency, budget),
                  {H, P, H, P, P, H, P, P});
}

void test_protected_picks() {
    const std::vector<Pick> picks = {
        {4, P}, {1, P}, {0, H}, {-1, U},
        {4, P}, {1, S}, {3, P}, { 6, U},
        {4, P}, {3, P}, {5, U}, { 2, P},
    };
    auto budget = fixture_budget();
    budget.local_us = 40;
    // A partial skip vetoes expert 1 as a group. Expert 5 has only a helper mirror, not a primary copy.
    expect_owners("only the covered, unskipped mirror group moves",
                  select({3, true, HelperState::Ready}, picks, kResidency, budget),
                  {H, P, H, U, H, S, P, U, H, P, U, P});
}

void test_keep_primary_work() {
    const std::vector<Pick> picks = {
        {4, P}, {0, H},
        {4, P}, {1, P},
        {1, P}, {5, U},
    };
    auto budget = fixture_budget();
    budget.local_us = 40;  // Moving the last primary group would still save time in this model.
    expect_owners("local work does not substitute for a primary group",
                  select({3, true, HelperState::Ready}, picks, kResidency, budget),
                  {P, H, P, H, H, U});
}

void test_existing_helper_round_trip() {
    const auto budget = fixture_budget();
    auto picks = kPicks;
    picks[5] = {5, U};
    expect_owners("resident exclusive expert not routed", select(kWindow, picks, kResidency, budget),
                  {P, P, P, P, P, U, P, P});
    picks[5] = {0, S};
    expect_owners("routed exclusive expert skipped", select(kWindow, picks, kResidency, budget),
                  {P, P, P, P, P, S, P, P});

    auto residency = kResidency;
    residency[0] = {false, false, true};
    expect_owners("legacy helper pick without active exclusive residency",
                  select(kWindow, kPicks, residency, budget), kLegacy);
}

void test_window_and_helper_gates() {
    const auto budget = fixture_budget();
    expect_owners("single-token window", select({1, true, HelperState::Ready},
                  {{4, P}, {1, P}, {0, H}, {3, P}}, kResidency, budget), {P, P, H, P});
    expect_owners("unsupported window", select({4, false, HelperState::Ready}, kPicks, kResidency, budget), kLegacy);
    expect_owners("inactive helper", select({4, true, HelperState::Inactive}, kPicks, kResidency, budget), kLegacy);
    expect_owners("busy helper", select({4, true, HelperState::Busy}, kPicks, kResidency, budget), kLegacy);
    expect_owners("fenced helper", select({4, true, HelperState::Fenced}, kPicks, kResidency, budget), kLegacy);
}

void test_unpriced_and_invalid() {
    auto budget = fixture_budget();
    budget.primary_pick_us = 0;
    expect_owners("unpriced primary", select(kWindow, kPicks, kResidency, budget), kLegacy);
    budget = fixture_budget();
    budget.helper_group_us = std::numeric_limits<double>::quiet_NaN();
    expect_owners("nonfinite group price", select(kWindow, kPicks, kResidency, budget), kLegacy);

    auto picks = kPicks;
    picks.back().expert = -1;
    expect_owners("invalid primary pick", select(kWindow, picks, kResidency, fixture_budget()), kLegacy);
}

void check(bool ok, const char* test) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", test);
    ++failures;
}

void test_host_handoff() {
    using std::ranges::equal;
    constexpr Window window{2, true, HelperState::Ready};
    const Residency residency[12] = {
        {false, true, false}, {true, false, true}, {true, false, false},
    };
    // Two top-10 routes in token-major order, with the legacy owner of every pick.
    const std::vector<Pick> picks = {
        {1, P}, {2, P}, {0, H}, {4, U}, {5, U}, {6, U}, {7, U}, {8, U}, {9, U}, {3, S},
        {2, P}, {4, U}, {1, P}, {5, U}, {6, U}, {0, H}, {7, U}, {8, U}, {9, U}, {10, U},
    };
    const int32_t legacy_primary[] = {0, 1, 10, 12};
    const int32_t remaining_primary[] = {1, 10};
    const int32_t mirror[] = {0, 12};
    const int32_t exclusive[] = {2, 15};
    const std::vector<uint8_t> exact = {
        1, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 1, 0, 0, 0, 0,
    };

    const auto offer = prepare_handoff(window, picks, residency, fixture_budget());
    check(equal(offer.primary_rows, legacy_primary) && equal(offer.helper_mask, exact),
          "proposing both mirror picks leaves the host primary plan intact");

    const auto accepted = offer.confirm_submission(true, exact);
    check(equal(accepted.primary_rows, remaining_primary),
          "exact claim omits both mirror picks and no other primary picks");
    const auto success = accepted.resolve_reply(true);
    check(success.use_weighted_reply && success.native_replay_rows.empty() &&
          success.legacy_fallback_rows.empty(), "complete reply is the only result for the claimed picks");
    const auto loss = accepted.resolve_reply(false);
    check(!loss.use_weighted_reply && equal(loss.native_replay_rows, mirror) &&
          equal(loss.legacy_fallback_rows, exclusive),
          "invalid or lost reply discards the whole sum and splits mirror replay from exclusive fallback");

    const auto expect_rejected = [&](bool submitted, std::span<const uint8_t> claimed, const char* label) {
        const auto rejected = offer.confirm_submission(submitted, claimed);
        const auto reply = rejected.resolve_reply(true);
        check(equal(rejected.primary_rows, legacy_primary) && !reply.use_weighted_reply &&
              reply.native_replay_rows.empty() && equal(reply.legacy_fallback_rows, exclusive), label);
    };
    expect_rejected(false, exact, "decline preserves legacy ownership even with stale claim bits");
    auto partial = exact;
    partial[12] = 0;
    expect_rejected(true, partial, "claim missing one mirror pick preserves legacy ownership");
    auto wrong = partial;
    wrong[9] = 1;
    expect_rejected(true, wrong, "same-size claim substituting a skipped pick preserves legacy ownership");
    auto oversized = exact;
    oversized.push_back(0);
    expect_rejected(true, oversized, "an extra zero bit is still a different claim");

    auto next_picks = picks;
    next_picks[1] = next_picks[10] = {11, U};
    auto exclusive_only = exact;
    exclusive_only[0] = exclusive_only[12] = 0;
    const auto next = prepare_handoff(window, next_picks, residency, fixture_budget());
    const auto next_run = next.confirm_submission(true, exclusive_only);
    const auto next_reply = next_run.resolve_reply(true);
    check(equal(next.helper_mask, exclusive_only) && equal(next_run.primary_rows, mirror) &&
          next_reply.use_weighted_reply && next_reply.native_replay_rows.empty() &&
          next_reply.legacy_fallback_rows.empty(), "next window keeps its sole primary group and uses only exclusive helper work");
}

void test_handoff_prices_primary_chunks() {
    auto budget = fixture_budget();
    budget.max_groups = 1;
    budget.primary_group_us = 3;
    auto residency = kResidency;
    residency[4].primary_chunks = 2;
    const auto offer = prepare_handoff(kWindow, kPicks, residency, budget);
    const int32_t moved[] = {0, 2};
    check(std::ranges::equal(offer.mirror_rows, moved) && offer.predicted_gain_us == 26,
          "a split primary expert costs two chunks but moves as one helper group");
    residency[4].primary_chunks = 0;
    const auto invalid = prepare_handoff(kWindow, kPicks, residency, budget);
    check(invalid.mirror_rows.empty(), "a primary owner with no emitted chunks cannot be priced");
}

void test_replacement_caps() {
    const std::vector<ExpertId> profile = {{1, 0}, {0, 4}, {0, 4}, {0, 1}, {2, 0}};
    const std::vector<ExpertId> legacy = {{0, 7}, {1, 5}, {0, 9}, {1, 8}, {0, 10}, {2, 8}};
    const auto primary = [](ExpertId id) { return id.second < 5; };
    const auto bytes = [](int32_t layer) { return layer == 0 ? 256u : 512u; };
    const auto slot_limited = place(profile, legacy, 3, {2, 1024}, primary, bytes);
    check(slot_limited.bytes == 768 && slot_limited.replacements.size() == 2 &&
          slot_limited.replacements[0].slot == 3 && slot_limited.replacements[0].mirror == ExpertId{1, 0} &&
          slot_limited.replacements[1].slot == 4 && slot_limited.replacements[1].mirror == ExpertId{0, 4},
          "hottest profile picks replace the coldest same-layer slots without expanding the tier");
    const auto byte_limited = place(profile, legacy, 3, {4, 512}, primary, bytes);
    check(byte_limited.bytes == 512 && byte_limited.replacements.size() == 1,
          "aligned bytes independently cap replacements");
    const auto limited_layer = place(profile, legacy, 3, {4, 1024}, primary, bytes);
    check(limited_layer.replacements.size() == 3 && limited_layer.replacements[2].slot == 2 &&
          limited_layer.replacements[2].mirror == ExpertId{0, 1},
          "duplicates spend no budget and a layer never loses its last exclusive slot");
}

void test_loaded_plan() {
    const uint8_t plan[] = {1, 0, 1, 0};
    const uint8_t dropped_mirror[] = {0, 0, 1, 0};
    const uint8_t wrong_expert[] = {0, 1, 1, 0};
    const uint8_t extra_expert[] = {1, 0, 1, 1};
    check(loaded_as_planned(plan, plan), "exact physical read-back");
    check(!loaded_as_planned(plan, dropped_mirror), "partial load");
    check(!loaded_as_planned(plan, wrong_expert), "same count with a mismatched ID");
    check(!loaded_as_planned(plan, extra_expert), "unrequested physical residency");
}

void test_share_then_static_mirrors() {
    const std::vector<ExpertId> profile = {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}};
    const auto cost = [](int32_t) -> uint64_t { return 256; };
    const auto split = strata::program::hot_share_split(profile, 1, 6, 0.5, cost, 3 * 256, 3,
                                                        cost, 3 * 256, 3);
    const std::vector<ExpertId> primary(split.order.begin(), split.order.begin() + split.n_primary);
    std::vector<ExpertId> legacy;
    for (const auto& id : profile)
        if (std::find(primary.begin(), primary.end(), id) == primary.end()) legacy.push_back(id);
    const auto placement = place(profile, legacy, 1, {1, 256},
        [&](ExpertId id) { return std::find(primary.begin(), primary.end(), id) != primary.end(); }, cost);
    check(split.n_primary == 3 && split.n_helper == 3 && legacy.size() == 3, "share fills both budgets");
    check(placement.replacements.size() == 1 && placement.replacements[0].slot == 2 &&
          placement.replacements[0].mirror == ExpertId{0, 0} && placement.bytes == 256,
          "static mirror replaces the coldest same-layer helper pick within the caps");
    if (!placement.replacements.empty()) {
        legacy[placement.replacements[0].slot] = placement.replacements[0].mirror;
        check(legacy[0] == ExpertId{0, 1} && legacy[1] == ExpertId{0, 3} &&
              legacy[2] == ExpertId{0, 0}, "two exclusive picks remain alongside one physical mirror");
    }
}

void test_independent_slot_handoffs() {
    auto budget = fixture_budget();
    budget.max_groups = 1;
    const auto first = prepare_handoff(kWindow, kPicks, kResidency, budget);
    const auto second = prepare_handoff(kWindow, kPicks, kResidency, budget);
    const auto a = first.confirm_submission(true, first.helper_mask);
    const auto b = second.confirm_submission(true, second.helper_mask);
    const auto lost = a.resolve_reply(false);
    const auto success = b.resolve_reply(true);
    check(!lost.use_weighted_reply && !lost.native_replay_rows.empty() && !lost.legacy_fallback_rows.empty(),
          "one slot loss replays its mirror and exclusive picks");
    check(success.use_weighted_reply && success.native_replay_rows.empty() && success.legacy_fallback_rows.empty(),
          "another slot's accepted reply remains independent");
    auto partial = second.helper_mask;
    partial[0] = !partial[0];
    const auto declined = second.confirm_submission(true, partial);
    check(!declined.exact && declined.primary_rows.size() == second.primary_rows.size(),
          "a partial claim retains all original primary rows");
}

void test_loop_dispatch_gate() {
    check(batch_dispatch_allowed(true, false), "eligible stock or T=1 batch can use dispatch");
    check(!batch_dispatch_allowed(true, true), "repeated loop passes cannot reuse layer-indexed replay payloads");
    check(!batch_dispatch_allowed(false, false) && !batch_dispatch_allowed(false, true),
          "ineligible windows never dispatch, regardless of pass mode");
}

void test_static_residency_across_passes() {
    auto budget = fixture_budget();
    budget.max_groups = 1;
    const auto pass1 = prepare_handoff(kWindow, kPicks, kResidency, budget);
    const auto failed = pass1.confirm_submission(true, pass1.helper_mask).resolve_reply(false);
    const auto pass2 = prepare_handoff(kWindow, kPicks, kResidency, budget);
    const auto accepted = pass2.confirm_submission(true, pass2.helper_mask).resolve_reply(true);
    check(!failed.native_replay_rows.empty() && !failed.legacy_fallback_rows.empty(),
          "first pass loss retains both fallback sets");
    check(std::ranges::equal(pass1.helper_mask, pass2.helper_mask) && accepted.use_weighted_reply,
          "a new pass can independently use the unchanged static residency");
}
}  // namespace

int main() {
    test_whole_groups_and_cap();
    test_finish_time();
    test_protected_picks();
    test_keep_primary_work();
    test_existing_helper_round_trip();
    test_window_and_helper_gates();
    test_unpriced_and_invalid();
    test_host_handoff();
    test_handoff_prices_primary_chunks();
    test_replacement_caps();
    test_loaded_plan();
    test_share_then_static_mirrors();
    test_independent_slot_handoffs();
    test_loop_dispatch_gate();
    test_static_residency_across_passes();
    return failures == 0 ? 0 : 1;
}
