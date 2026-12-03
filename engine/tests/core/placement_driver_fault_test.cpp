#include "strata/core/placement_stop_policy.hpp"
#include "strata/core/ownership_map.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (false)

using seabraid::strata_adapter::ExecutorView;
using seabraid::strata_adapter::PlacementDriver;
using seabraid::strata_adapter::PlacementDriverConfig;
using seabraid::strata_adapter::PlacementHost;
using strata::core::IoStatus;
using State = PlacementDriver::State;

static bool fail_apply = false, fail_snapshot_after_write = false, fail_quarantine = false;
static int writes = 0;

extern "C" int32_t seabraid_placement_apply(seabraid_placement* p, uint64_t ticket,
        const seabraid_placement_provider_v1* provider, seabraid_placement_outcome_v1* outcomes,
        size_t capacity, seabraid_placement_applied_v1* out) {
    using Fn = decltype(&seabraid_placement_apply);
    static const auto real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "seabraid_placement_apply"));
    CHECK(real);
    return fail_apply ? SEABRAID_INTERNAL : real(p, ticket, provider, outcomes, capacity, out);
}

extern "C" int32_t seabraid_placement_snapshot(seabraid_placement* p, uint8_t* cells, size_t count,
        seabraid_placement_snapshot_v1* out) {
    using Fn = decltype(&seabraid_placement_snapshot);
    static const auto real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "seabraid_placement_snapshot"));
    CHECK(real);
    return fail_snapshot_after_write && writes > 0 ? SEABRAID_INTERNAL : real(p, cells, count, out);
}

extern "C" int32_t seabraid_placement_quarantine(seabraid_placement* p, uint64_t epoch, uint8_t rung) {
    using Fn = decltype(&seabraid_placement_quarantine);
    static const auto real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "seabraid_placement_quarantine"));
    CHECK(real);
    return fail_quarantine ? SEABRAID_INTERNAL : real(p, epoch, rung);
}

namespace {
class Card : public strata::core::RungIO {
public:
    explicit Card(int expert) { held[expert] = 1; }
    IoStatus stage(int32_t, int32_t expert, std::vector<uint8_t>& out, std::string&) override {
        CHECK(held[expert]);
        out.assign(4, static_cast<uint8_t>(expert));
        return IoStatus::kOk;
    }
    IoStatus replace(int32_t, int32_t old_e, int32_t new_e, const std::vector<uint8_t>&,
                     std::string&) override {
        ++writes;
        if (timeout) return IoStatus::kTimeout;
        if (fail) return IoStatus::kFailed;
        CHECK(held[old_e]);
        held[old_e] = 0;
        held[new_e] = 1;
        return IoStatus::kOk;
    }
    std::array<uint8_t, 3> held{};
    bool fail = false, timeout = false;
};

struct Host : PlacementHost {
    Host(Card& a, Card& b, ExecutorView& v) : lead(a), helper(b), view(v) {}
    bool drain(std::string&) noexcept override { return true; }
    void lead_cells(std::vector<uint8_t>& out) noexcept override { out.assign(lead.held.begin(), lead.held.end()); }
    bool helper_cells(uint8_t, std::vector<uint8_t>& out) noexcept override {
        out.assign(helper.held.begin(), helper.held.end());
        if (lie) out[0] = 0;
        if (poison_view) {
            const uint8_t table[]{0, 1, 2};
            seabraid_placement_snapshot_v1 snapshot{};
            snapshot.abi_version = SEABRAID_ABI_VERSION;
            snapshot.struct_size = sizeof snapshot;
            snapshot.epoch = 100;
            snapshot.layers = 1; snapshot.experts = 3; snapshot.fallback_rung = 2;
            CHECK(view.publish(table, 3, snapshot));
        }
        return true;
    }
    bool helper_alive(uint8_t) noexcept override { return alive; }
    void after_commit(const seabraid_placement_outcome_v1&) noexcept override {}
    Card& lead;
    Card& helper;
    ExecutorView& view;
    bool alive = true, poison_view = false, lie = false;
};

struct Rig {
    Rig() {
        writes = 0;
        PlacementDriverConfig config;
        config.every_windows = 1;
        config.policy.abi_version = SEABRAID_PLACEMENT_POLICY_V2_VERSION;
        config.policy.struct_size = sizeof config.policy;
        config.policy.max_moves_per_round = 4;
        config.policy.ladder_boundaries = 1;
        config.policy.max_hops_per_round = 1;
        config.policy.promote_margin = 1.0;
        config.policy.max_helper_layer_share = 1.0;
        std::string err;
        driver = PlacementDriver::open(1, 3, {0, 1, 2}, {&lead, &helper}, nullptr, {4}, config, view, err);
        CHECK(driver);
    }
    bool stop() {
        const float heat[]{1, 100, 10};
        const bool ok = driver->tick(heat, 3, true, host);
        return strata::core::placement_driver_should_stop(ok, driver->state());
    }
    ExecutorView view;
    Card lead{0}, helper{1};
    Host host{lead, helper, view};
    std::unique_ptr<PlacementDriver> driver;
};
}

int main() {
    {
        Rig r;
        r.host.alive = false;
        CHECK(!r.stop() && r.driver->state() == State::kDegraded);
        CHECK(!r.view.rung_open(1) && r.view.routes_to(0, 1, 2));
    }
    {
        Rig r;
        r.host.lie = true;
        CHECK(!r.stop() && r.driver->state() == State::kDegraded);
        CHECK(!r.view.rung_open(1) && r.view.routes_to(0, 0, 2));
    }
    {
        Rig r;
        r.helper.timeout = true;
        CHECK(!r.stop() && r.driver->state() == State::kDegraded);
        CHECK(!r.view.rung_open(1) && r.view.routes_to(0, 1, 2));
        CHECK(r.lead.held[0] && !r.lead.held[1]);
    }
    {
        Rig r;
        r.host.alive = false;
        fail_quarantine = true;
        CHECK(r.stop() && r.driver->state() == State::kDead);
        fail_quarantine = false;
    }
    {
        Rig r;
        fail_apply = true;
        CHECK(r.stop() && r.driver->state() == State::kDead);
        fail_apply = false;
    }
    {
        Rig r;
        fail_snapshot_after_write = true;
        CHECK(r.stop() && r.driver->state() == State::kDead && writes > 0);
        fail_snapshot_after_write = false;
    }
    {
        Rig r;
        r.host.poison_view = true;
        CHECK(r.stop() && r.driver->state() == State::kDead && writes > 0);
    }
    {
        Rig r;
        r.lead.fail = true;
        CHECK(r.stop() && writes >= 2);
    }
    return 0;
}
