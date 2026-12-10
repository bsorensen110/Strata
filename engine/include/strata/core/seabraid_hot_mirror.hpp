#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::seabraid_hot_mirror {

enum class Owner { Primary, Helper, Uncovered, Skipped };
enum class HelperState { Ready, Inactive, Busy, Fenced };

inline bool batch_dispatch_allowed(bool eligible, bool loop_active) noexcept {
    return eligible && !loop_active;
}

struct Window {
    int64_t tokens;
    bool host_planned;
    HelperState helper;
};
struct Pick {
    int32_t expert;
    Owner owner;
};
struct Residency {
    bool primary;
    bool exclusive;
    bool mirror;
    int primary_chunks = 1;
};
struct Budget {
    double primary_pick_us = 0, helper_pick_us = 0;
    double local_us = 0, handoff_us = 0, margin_us = 0;
    size_t max_groups = 0;
    double primary_group_us = 0, helper_group_us = 0;
};

// Pure policy, not a runtime assignment. All prices are supplied by the caller; local_us prices
// work that stays on the primary side and handoff_us includes the already-required helper trip.
inline std::vector<Owner> select(Window window, const std::vector<Pick>& picks,
                                 std::span<const Residency> residency, Budget budget, double* gain_us = nullptr) {
    if (gain_us) *gain_us = 0;
    std::vector<Owner> owners;
    owners.reserve(picks.size());
    for (const auto& pick : picks) owners.push_back(pick.owner);
    if (window.tokens <= 1 || !window.host_planned || window.helper != HelperState::Ready || budget.max_groups == 0 ||
        picks.empty() || picks.size() % (size_t) window.tokens != 0 ||
        !(budget.primary_pick_us > 0 && budget.helper_pick_us > 0))
        return owners;
    for (const double cost : {budget.primary_pick_us, budget.helper_pick_us, budget.local_us, budget.handoff_us,
                              budget.margin_us, budget.primary_group_us, budget.helper_group_us})
        if (!std::isfinite(cost) || cost < 0) return owners;

    struct Group {
        size_t primary = 0, helper = 0;
        bool other = false, moved = false;
    };
    std::vector<Group> groups(residency.size());
    for (const auto& pick : picks) {
        const size_t id = (size_t) pick.expert;
        if (id >= residency.size()) {
            if (pick.owner == Owner::Primary || pick.owner == Owner::Helper) return owners;
            continue;
        }
        auto& group = groups[id];
        const auto& res = residency[id];
        if (pick.owner == Owner::Primary) {
            if (!res.primary || res.exclusive || res.primary_chunks <= 0) return owners;
            ++group.primary;
        } else if (pick.owner == Owner::Helper) {
            if (!res.exclusive || res.primary || res.mirror) return owners;
            ++group.helper;
        } else {
            group.other = true;  // a partial skip/uncovered pick vetoes the entire expert
        }
    }

    size_t primary_groups = 0;
    double primary = budget.local_us, helper = budget.handoff_us;
    bool exclusive = false;
    for (size_t e = 0; e < groups.size(); ++e) {
        const auto& group = groups[e];
        if (group.primary) {
            ++primary_groups;
            primary += residency[e].primary_chunks * budget.primary_group_us + group.primary * budget.primary_pick_us;
        }
        if (group.helper) {
            exclusive = true;
            helper += budget.helper_group_us + group.helper * budget.helper_pick_us;
        }
    }
    if (!exclusive || !std::isfinite(primary) || !std::isfinite(helper)) return owners;
    const double baseline = std::max(primary, helper);

    for (size_t moved = 0; moved < budget.max_groups && primary_groups > 1; ++moved, --primary_groups) {
        const double finish = std::max(primary, helper);
        double best_gain = budget.margin_us, best_primary = primary, best_helper = helper;
        size_t best = groups.size();
        for (size_t e = 0; e < groups.size(); ++e) {
            const auto& g = groups[e];
            if (!g.primary || g.other || g.moved || !residency[e].mirror) continue;
            const double p = primary - (residency[e].primary_chunks * budget.primary_group_us + g.primary * budget.primary_pick_us);
            const double h = helper + budget.helper_group_us + g.primary * budget.helper_pick_us;
            const double gain = finish - std::max(p, h);
            if (gain > best_gain) {  // increasing expert IDs break ties
                best_gain = gain;
                best = e;
                best_primary = p;
                best_helper = h;
            }
        }
        if (best == groups.size()) break;
        groups[best].moved = true;
        primary = best_primary;
        helper = best_helper;
    }
    for (size_t i = 0; i < picks.size(); ++i)
        if (owners[i] == Owner::Primary && groups[(size_t) picks[i].expert].moved) owners[i] = Owner::Helper;
    if (gain_us) *gain_us = baseline - std::max(primary, helper);
    return owners;
}

struct Reply {
    bool use_weighted_reply;
    std::span<const int32_t> native_replay_rows, legacy_fallback_rows;
};

struct Submission {
    std::span<const int32_t> primary_rows, mirror_rows, exclusive_rows;
    bool exact = false;

    Reply resolve_reply(bool valid) const {
        if (exact && valid) return {true, {}, {}};
        return {false, exact ? mirror_rows : std::span<const int32_t>{}, exclusive_rows};
    }
};

struct Handoff {
    std::vector<int32_t> primary_rows, remaining_primary_rows, mirror_rows, exclusive_rows;
    std::vector<uint8_t> helper_mask;
    double predicted_gain_us = 0;

    // A submission borrows this offer for the duration of the layer.
    Submission confirm_submission(bool submitted, std::span<const uint8_t> claimed) const & {
        const bool exact = submitted && !exclusive_rows.empty() &&
                           std::ranges::equal(helper_mask, claimed);
        return {exact ? remaining_primary_rows : primary_rows, mirror_rows, exclusive_rows, exact};
    }
    Submission confirm_submission(bool, std::span<const uint8_t>) const && = delete;
};

inline Handoff prepare_handoff(Window window, const std::vector<Pick>& picks,
                               std::span<const Residency> residency, Budget budget) {
    Handoff offer;
    const auto owners = select(window, picks, residency, budget, &offer.predicted_gain_us);
    offer.helper_mask.resize(picks.size());
    for (size_t i = 0; i < picks.size(); ++i) {
        if (picks[i].owner == Owner::Primary) {
            offer.primary_rows.push_back((int32_t) i);
            if (owners[i] == Owner::Helper) offer.mirror_rows.push_back((int32_t) i);
            else offer.remaining_primary_rows.push_back((int32_t) i);
        } else if (picks[i].owner == Owner::Helper) {
            offer.exclusive_rows.push_back((int32_t) i);
        }
        offer.helper_mask[i] = owners[i] == Owner::Helper;
    }
    return offer;
}

struct Request {
    const Handoff& offer;
    Submission submission{};
    bool reject_reply = false;
};

enum class Mode { Dispatch, Dry, Reject, Reference };
struct Dispatch {
    Budget budget;
    Mode mode = Mode::Dispatch;
    int fault_layer = -1;
    uint64_t fault_ordinal = 1;
    std::string output;
    bool ready = false;
    bool fault_output_written = false;

    uint64_t windows = 0, skip_window = 0, skip_helper = 0, skip_exclusive = 0, skip_primary = 0;
    uint64_t skip_mirror = 0, skip_price = 0, skip_bounds = 0, declined = 0, candidates = 0;
    uint64_t submitted = 0, accepted = 0, lost = 0, replayed = 0, replayed_picks = 0, replay_sites = 0;
    uint64_t primary_groups = 0, primary_chunks = 0, exclusive_picks = 0, exclusive_groups = 0;
    uint64_t mirror_picks = 0, mirror_groups = 0, mirror_chunks = 0, fault_seen = 0, fault_exercised = 0;
    uint64_t submitted_primary_groups = 0, submitted_exclusive_groups = 0, submitted_exclusive_picks = 0, submitted_mirror_picks = 0;
    double predicted_gain_us = 0;

    const char* mode_name() const {
        switch (mode) {
            case Mode::Dispatch: return "dispatch";
            case Mode::Dry: return "dry";
            case Mode::Reject: return "reject";
            case Mode::Reference: return "reference";
        }
        return "invalid";
    }
    bool fault_mode() const { return mode == Mode::Reject || mode == Mode::Reference; }
    ~Dispatch() {
        if (!ready) return;
        const auto u = [](uint64_t v) { return (unsigned long long) v; };
        std::fprintf(stderr,
            "seabraid hot mirror proof: mode=%s windows=%llu replay_sites=%llu candidates=%llu "
            "mixed_submitted=%llu mixed_accepted=%llu mixed_lost=%llu replayed=%llu replayed_picks=%llu fault_exercised=%llu "
            "candidate_primary_groups=%llu candidate_primary_chunks=%llu candidate_exclusive_picks=%llu "
            "candidate_exclusive_groups=%llu candidate_mirror_picks=%llu candidate_mirror_groups=%llu candidate_mirror_chunks=%llu "
            "submitted_primary_groups=%llu submitted_exclusive_groups=%llu submitted_exclusive_picks=%llu submitted_mirror_picks=%llu "
            "predicted_gain_us=%.3f skip_window=%llu skip_helper=%llu skip_exclusive=%llu skip_primary=%llu "
            "skip_mirror=%llu skip_price=%llu skip_bounds=%llu declined=%llu\n",
            mode_name(), u(windows), u(replay_sites), u(candidates), u(submitted), u(accepted), u(lost), u(replayed),
            u(replayed_picks), u(fault_exercised), u(primary_groups), u(primary_chunks), u(exclusive_picks),
            u(exclusive_groups), u(mirror_picks), u(mirror_groups), u(mirror_chunks), u(submitted_primary_groups),
            u(submitted_exclusive_groups), u(submitted_exclusive_picks), u(submitted_mirror_picks), predicted_gain_us,
            u(skip_window), u(skip_helper), u(skip_exclusive), u(skip_primary), u(skip_mirror), u(skip_price), u(skip_bounds), u(declined));
    }
};

using ExpertId = std::pair<int32_t, int32_t>;
inline constexpr uint64_t kMiB = 1ull << 20;
inline constexpr size_t kMaxSlots = 64;
inline constexpr uint64_t kMaxMiB = 128;

struct PlacementCaps {
    size_t slots = 0;
    uint64_t bytes = 0;

    bool valid() const { return slots > 0 && slots <= kMaxSlots && bytes > 0 && bytes <= kMaxMiB * kMiB; }
};
struct Replacement {
    size_t slot;  // index in the unmodified helper plan
    ExpertId mirror;
};
struct Placement {
    std::vector<Replacement> replacements;
    uint64_t bytes = 0;
};

// The profile's saved rank is frozen (including its tie order), and the helper plan is the
// legacy fill in that order. Take the coldest eligible slot of the same layer; leave at least
// one exclusive entry in that layer, or there cannot be an existing helper trip to share.
template<class IsPrimary, class SlotBytes>
Placement place(std::span<const ExpertId> profile, std::span<const ExpertId> legacy, size_t layers,
                PlacementCaps caps, IsPrimary is_primary, SlotBytes slot_bytes) {
    Placement placement;
    if (!caps.valid()) return placement;
    std::vector<std::vector<size_t>> slots(layers);
    for (size_t i = 0; i < legacy.size(); ++i)
        if ((size_t) legacy[i].first < layers) slots[(size_t) legacy[i].first].push_back(i);
    for (const auto& id : profile) {
        if ((size_t) id.first >= layers || id.second < 0) continue;
        auto& layer_slots = slots[(size_t) id.first];
        if (layer_slots.size() <= 1 || !is_primary(id)) continue;
        const uint64_t bytes = slot_bytes(id.first);
        if (!bytes || bytes > caps.bytes - placement.bytes) continue;
        if (std::any_of(placement.replacements.begin(), placement.replacements.end(),
                        [&](const Replacement& r) { return r.mirror == id; })) continue;
        placement.replacements.push_back({layer_slots.back(), id});
        placement.bytes += bytes;
        layer_slots.pop_back();
        if (placement.replacements.size() == caps.slots) break;
    }
    return placement;
}

inline bool loaded_as_planned(std::span<const uint8_t> expected, std::span<const uint8_t> physical) {
    return std::equal(expected.begin(), expected.end(), physical.begin(), physical.end());
}

}  // namespace strata::core::seabraid_hot_mirror
