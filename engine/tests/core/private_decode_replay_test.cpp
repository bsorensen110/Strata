#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "private_qwen_script.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::ExpertDispatch;
using strata::core::RemoteExpertOpt;
using strata::core::RemoteExperts;
using namespace strata::kernels::cpu;

namespace {
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

struct Source : strata::core::ExpertSource {
    std::vector<uint8_t> data = std::vector<uint8_t>(BLOB, 0);
    int lost_reads = 0;
    bool fail_lost = false;
    const uint8_t* blob(int64_t, int64_t expert) override {
        if (expert == kExpert) ++lost_reads;
        if (expert == kExpert && fail_lost) return nullptr;
        return data.data();
    }
};

void dispatch(bool multi, bool fail_replay = false) {
    constexpr int tokens = 2;
    const int count = (multi ? tokens : 1) * kGeometry.n_expert_used;
    std::vector<float> x((multi ? tokens : 1) * kGeometry.n_embd, 0.25f);
    std::vector<int32_t> ids(count);
    for (int i = 0; i < count; ++i)
        ids[i] = i % kGeometry.n_expert_used == 0 ? kExpert : 10 + i % kGeometry.n_expert_used;
    std::vector<float> weights(count, 0.1f);
    std::vector<float> baseline(size_t(count) * kGeometry.n_embd, -7.0f);
    std::vector<float> actual = baseline;
    std::vector<float> next = baseline;
    Source source;
    ExpertPool pool(1, false);
    ExpertDispatch d;
    d.pool = &pool;
    d.src = &source;
    d.layers = kLayer;
    d.n_expert = kGeometry.n_expert;
    auto run = [&](std::vector<float>& out) {
        d.layers = kLayer;
        if (multi) strata::core::expert_pool_dispatch_multi(d, x.data(), ids.data(), tokens, kGeometry.n_expert_used, out.data());
        else strata::core::expert_pool_dispatch(&d, x.data(), ids.data(), weights.data(), kGeometry.n_embd, kGeometry.n_expert_used, out.data());
    };
    run(baseline);
    CHECK(!d.failed);
    CHECK(std::none_of(baseline.begin(), baseline.end(), [](float v) { return v == -7.0f; }));
    source.lost_reads = 0;

    RemoteExperts remote;
    RemoteExpertOpt opt;
    std::vector<float> sum(size_t(kWindow) * (kGeometry.n_embd + kGeometry.n_expert_used), 0.0f);
    opt.attach(remote);
    opt.init_host_only(sum.data());
    strata::core::ExpertCache primary;
    std::vector<uint8_t> claimed(size_t(kGeometry.n_layers) * kGeometry.n_expert, 0);
    std::string err;
    const std::vector<std::pair<int32_t, int32_t>> ranked{{kLayer, kExpert}};
    if (!remote.open_seabraid("/proc/self/exe", "die-on-request", "fixture", 1,
                              kGeometry.n_layers, kGeometry.n_expert, ranked, primary, claimed, err)) {
        std::fprintf(stderr, "private fixture open: %s\n", err.c_str());
        ++failures;
        return;
    }
    CHECK(claimed[size_t(kLayer) * kGeometry.n_expert + kExpert] == 1);
    if (multi && !fail_replay) {
        opt.begin(weights.data(), 0, 1);
        const bool accepted = remote.begin(kLayer, x.data(), ids.data(), tokens, kGeometry.n_expert_used,
                                           nullptr, nullptr, err);
        CHECK(!accepted);
        if (accepted) {
            remote.close();
            opt.end();
            return;
        }
    }
    d.remote[0] = &remote;
    d.remote_count = 1;
    source.fail_lost = fail_replay;
    opt.begin(weights.data(), 0, multi ? tokens : 1);
    run(actual);
    if (fail_replay) {
        CHECK(d.failed && d.fail_expert == kExpert && d.missing == 1);
        CHECK(remote.rows_lost() && remote.seabraid_closed() != 0);
        opt.end();
        return;
    }
    CHECK(!d.failed);
    CHECK(remote.rows_lost());
    CHECK(remote.seabraid_closed() != 0 && !remote.holds(kLayer, kExpert));
    for (int i = 0; i < count; ++i) CHECK(remote.owns(i) == (ids[i] == kExpert));
    CHECK(actual == baseline);
    CHECK(source.lost_reads == (multi ? 1 : 2));
    CHECK(std::all_of(sum.begin(), sum.end(), [](float v) { return v == 0.0f; }));

    source.lost_reads = 0;
    opt.begin(weights.data(), 0, multi ? tokens : 1);
    run(next);
    CHECK(!d.failed && !remote.rows_lost());
    CHECK(next == baseline && source.lost_reads == 1);
    opt.end();
}

void weighted_reply() {
    RemoteExperts remote;
    RemoteExpertOpt opt;
    std::vector<float> sum(size_t(kWindow) * (kGeometry.n_embd + kGeometry.n_expert_used), 0.0f);
    opt.attach(remote);
    opt.init_host_only(sum.data());
    strata::core::ExpertCache primary;
    std::vector<uint8_t> claimed(size_t(kGeometry.n_layers) * kGeometry.n_expert, 0);
    const std::vector<std::pair<int32_t, int32_t>> ranked{{kLayer, kExpert}};
    std::string err;
    if (!remote.open_seabraid("/proc/self/exe", "serve", "fixture", 1,
                              kGeometry.n_layers, kGeometry.n_expert, ranked, primary, claimed, err)) {
        std::fprintf(stderr, "private fixture open: %s\n", err.c_str());
        ++failures;
        return;
    }
    std::vector<float> x(kGeometry.n_embd, 4.0f), weights(kGeometry.n_expert_used, 0.25f);
    std::vector<int32_t> ids(kGeometry.n_expert_used);
    for (int i = 0; i < kGeometry.n_expert_used; ++i) ids[i] = i == 0 ? kExpert : 10 + i;
    opt.begin(weights.data(), 0, 1);
    CHECK(remote.begin(kLayer, x.data(), ids.data(), 1, kGeometry.n_expert_used, nullptr, nullptr, err));
    CHECK(remote.owns(0) && !remote.owns(1));
    CHECK(remote.finish(nullptr, err) && !remote.rows_lost());
    CHECK(std::all_of(opt.sum_rows(), opt.sum_rows() + kGeometry.n_embd, [](float v) { return v == 5.0f; }));
    const int32_t* mask = reinterpret_cast<const int32_t*>(sum.data() + size_t(kWindow) * kGeometry.n_embd);
    CHECK(mask[0] == 1 && std::all_of(mask + 1, mask + kGeometry.n_expert_used, [](int32_t v) { return v == 0; }));
    opt.end();
    CHECK(remote.begin(kLayer, x.data(), ids.data(), 1, kGeometry.n_expert_used, nullptr, nullptr, err));
    CHECK(!remote.owns(0));
    CHECK(remote.finish(nullptr, err));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        seabraid::QwenHelperOptions args;
        std::string error;
        if (!args.parse(argc, argv, error) || !args.watch_controller(error)) return 1;
        return script(args);
    }
    setenv("LC_NUMERIC", "C", 1);
    weighted_reply();
    dispatch(false);
    dispatch(true);
    dispatch(true, true);
    if (failures != 0) return 1;
    std::puts("private_decode_replay_test OK");
    return 0;
}
