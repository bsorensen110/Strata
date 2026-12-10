#include "strata/core/remote_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_expert_plan.hpp"
#include "strata/seabraid/prefill_wire.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/window_limits.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata::core {

class RemoteExpertsConcurrencyTestAccess {
public:
    static bool attach(RemoteExperts& re, const std::string& suffix, std::string& err, int experts = 2) {
        auto ch = std::make_unique<seabraid::Channel>();
        const std::string name = "/strata-m4-concurrency-" + std::to_string((long long) getpid()) + suffix;
        if (!ch->create(name, strata::kernels::cpu::H, 128, 1, experts, strata::kernels::kWindowMaxT, 64, err, 1, 1))
            return false;
        re.bl_ = std::move(ch);
        re.n_expert_ = experts;
        {
            std::unique_lock<std::shared_mutex> lock(re.bl_state_mu_);
            re.bl_held_.assign((size_t) experts, 1);
            re.layers_present_.assign(1, 1);
        }
        re.owned_.resize(128);
        re.original_row_.reserve(128);
        re.pf_open_ = true;
        re.pf_k_ = 1;
        re.pf_mode_ = 2;
        re.pf_lend_Bps_ = kD4LendBps;
        re.pf_wire_Bps_ = kD4WireBps;
        re.pf_rate_ = kD4PickRate;
        re.pf_layer_s_ = kD4LayerS;
        return true;
    }

    static void close(RemoteExperts& re) { re.seabraid_close(1, "injected test close"); }

    static void prepare_reply(RemoteExperts& re, bool ok, int32_t picks) {
        auto* h = re.bl_->header();
        h->pf_ok = ok ? 1 : 0;
        h->pf_picks = picks;
        std::snprintf(h->pf_err, sizeof(h->pf_err), "injected prefill fault");
        re.pf_pending_ = true;
        re.pf_layer_ = 0;
        re.pf_seq_ = 1;
        re.pf_asked_ = 1;
        re.pf_ntok_ = re.pf_tn_ = 1;
        re.pf_t0_ = 0;
        re.pf_k_ = 1;
    }

    static void answer(RemoteExperts& re) { re.bl_->pf_answer(1); }
    static void abandon_layer(RemoteExperts& re) { re.bl_pending_ = false; }
    static uint64_t request_seq(const RemoteExperts& re) {
        return re.bl_->header()->req_seq.load(std::memory_order_acquire);
    }
    static bool prompt_dead(const RemoteExperts& re) { return re.pf_dead_.load(std::memory_order_acquire); }
    static bool graph_retier_survival() {
        RemoteExperts re;
        const auto snap0 = re.current_decode_graph_snapshot();
        const std::vector<uint64_t> k_keep{1u, 16u, 10u};
        const std::vector<uint64_t> k_stale{2u, 16u, 10u};
        auto stale_snap = snap0;
        stale_snap.cache_bytes += 4096;
        re.decode_graph_lru_.push_front(k_keep);
        re.decode_graphs_.emplace(k_keep, RemoteExperts::DecodeGraphEntry{nullptr, re.decode_graph_lru_.begin(), snap0});
        re.seen_counts_.emplace(k_keep, RemoteExperts::SeenGraphEntry{2, snap0});
        re.decode_graph_lru_.push_front(k_stale);
        re.decode_graphs_.emplace(k_stale, RemoteExperts::DecodeGraphEntry{nullptr, re.decode_graph_lru_.begin(), stale_snap});
        re.seen_counts_.emplace(k_stale, RemoteExperts::SeenGraphEntry{2, stale_snap});
        if (re.invalidate_stale_decode_graphs(re.current_decode_graph_snapshot()) != 1) return false;
        if (re.decode_graphs_.count(k_keep) != 1 || re.decode_graphs_.count(k_stale) != 0) return false;
        if (re.invalidate_stale_decode_graphs(re.current_decode_graph_snapshot()) != 0) return false;
        if (re.decode_graphs_.count(k_keep) != 1 || re.seen_counts_.count(k_keep) != 1) return false;
        re.clear_decode_graphs();
        return re.decode_graphs_.empty() && re.decode_graph_lru_.empty() && re.seen_counts_.empty();
    }
};

}  // namespace strata::core

namespace {

bool failure_case(bool timeout, bool good_echo) {
    strata::core::RemoteExperts re;
    std::string err;
    if (!strata::core::RemoteExpertsConcurrencyTestAccess::attach(
            re, timeout ? "-timeout" : good_echo ? "-echo" : "-error", err)) {
        std::fprintf(stderr, "channel setup failed: %s\n", err.c_str());
        return false;
    }
    strata::core::RemoteExpertsConcurrencyTestAccess::prepare_reply(re, good_echo, good_echo ? 0 : 1);
    re.set_prefill_deadline_for_test(0.02);
    std::thread helper;
    if (!timeout) {
        helper = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            strata::core::RemoteExpertsConcurrencyTestAccess::answer(re);
        });
    }
    const bool ok = re.prefill_end(nullptr, err);
    if (helper.joinable()) helper.join();
    const bool closed = re.seabraid_closed() != 0;
    const bool dead = strata::core::RemoteExpertsConcurrencyTestAccess::prompt_dead(re);
    re.close();
    return !ok && !err.empty() && closed && dead;
}

bool returned_bytes_case(bool per_token) {
    using namespace strata::core;
    constexpr int64_t k = 10;
    RemoteExperts re;
    std::string err;
    if (!RemoteExpertsConcurrencyTestAccess::attach(re, per_token ? "-bytes-token" : "-bytes-pick", err)) {
        std::fprintf(stderr, "channel setup failed: %s\n", err.c_str());
        return false;
    }
    std::vector<float> x((size_t) strata::kernels::cpu::H, 0.0f);
    int32_t ids[k];
    for (int32_t& id : ids) id = -1;
    ids[0] = 0;
    ids[1] = 1;
    bool ok = false;
    {
        RemoteExpertOpt opt;
        std::vector<float> opt_memory((size_t) strata::kernels::kWindowMaxT *
                                      (size_t) (strata::kernels::cpu::H + k), 0.0f);
        float weights[k]{};
        if (per_token) {
            opt.init_host_only(opt_memory.data());
            opt.attach(re);
            opt.begin(weights, 0, 1);
        }
        ok = re.begin(0, x.data(), ids, 1, k, nullptr, nullptr, err);
        const uint64_t expected = (uint64_t) (per_token ? 1 : 2) *
                                  (uint64_t) strata::kernels::cpu::H * sizeof(float);
        ok = ok && re.returned_bytes() == expected &&
             re.full_row_bytes() == (uint64_t) k * (uint64_t) strata::kernels::cpu::H * sizeof(float);
        RemoteExpertsConcurrencyTestAccess::abandon_layer(re);
    }
    re.close();
    return ok;
}

bool prefill_service_counter_case() {
    seabraid::Header h{};
    seabraid::pf_service_record(&h, 123);
    if (seabraid::pf_service_ns_load(&h) != 123 || seabraid::pf_service_n_load(&h) != 1) return false;
    seabraid::pf_service_record(&h, 456);
    return seabraid::pf_service_ns_load(&h) == 579 && seabraid::pf_service_n_load(&h) == 2;
}

bool helper_bypass_case() {
    using namespace strata::core;
    if (remote_helper_selection_bypassed(1, 0) || remote_helper_selection_bypassed(1, 1) ||
        remote_helper_selection_bypassed(2, 1) || remote_helper_selection_bypassed(0, 3)) return false;
    if (setenv("STRATA_REMOTE_MIN_PICKS", "3", 1) != 0 || remote_min_picks() != 3) return false;
    RemoteExperts re;
    std::string err;
    if (!RemoteExpertsConcurrencyTestAccess::attach(re, "-bypass", err, 4)) {
        std::fprintf(stderr, "channel setup failed: %s\n", err.c_str());
        return false;
    }
    std::vector<float> x((size_t) strata::kernels::cpu::H, 0.0f);
    int32_t ids[10];
    int32_t kind[10];
    uint8_t helper_skip[10];
    std::fill(std::begin(kind), std::end(kind), -1);
    auto verify_bypass = [&](int distinct) {
        std::fill(std::begin(ids), std::end(ids), -1);
        std::fill(std::begin(helper_skip), std::end(helper_skip), 0);
        if (distinct == 1) {
            ids[0] = ids[1] = ids[2] = 0;
        } else {
            ids[0] = ids[2] = 0;
            ids[1] = ids[3] = 1;
        }
        for (size_t i = 0; i < std::size(ids); ++i)
            if (ids[i] >= 0) helper_skip[i] = 1;
        if (!remote_helper_selection_bypassed(distinct, remote_min_picks())) return false;
        const uint64_t before = RemoteExpertsConcurrencyTestAccess::request_seq(re);
        if (!re.begin(0, x.data(), ids, 1, 10, kind, nullptr, err, nullptr, helper_skip)) return false;
        if (RemoteExpertsConcurrencyTestAccess::request_seq(re) != before || re.computed() != 0)
            return false;
        for (size_t i = 0; i < std::size(ids); ++i)
            if (ids[i] >= 0 && re.owns(i)) return false;
        return true;
    };
    if (!verify_bypass(1) || !verify_bypass(2)) {
        RemoteExpertsConcurrencyTestAccess::abandon_layer(re);
        re.close();
        return false;
    }
    std::fill(std::begin(ids), std::end(ids), -1);
    std::fill(std::begin(helper_skip), std::end(helper_skip), 0);
    ids[0] = 0; ids[1] = 1; ids[2] = 2;
    const uint64_t before = RemoteExpertsConcurrencyTestAccess::request_seq(re);
    const bool routed = !remote_helper_selection_bypassed(3, remote_min_picks()) &&
                        re.begin(0, x.data(), ids, 1, 10, kind, nullptr, err, nullptr, helper_skip) &&
                        RemoteExpertsConcurrencyTestAccess::request_seq(re) == before + 1 &&
                        re.computed() == 3 && re.owns(0) && re.owns(1) && re.owns(2);
    RemoteExpertsConcurrencyTestAccess::abandon_layer(re);
    re.close();
    return routed;
}

}  // namespace

int main() {
    if (!prefill_service_counter_case()) {
        std::fprintf(stderr, "D4 service counters did not use consistent relaxed atomic access\n");
        return 1;
    }
    if (!helper_bypass_case()) {
        std::fprintf(stderr, "helper min-picks bypass did not preserve request ownership\n");
        return 1;
    }
    if (!returned_bytes_case(false) || !returned_bytes_case(true)) {
        std::fprintf(stderr, "remote helper wire-byte accounting did not match the returned rows\n");
        return 1;
    }
    strata::core::RemoteExperts re;
    std::string err;
    if (!strata::core::RemoteExpertsConcurrencyTestAccess::attach(re, "-state", err)) {
        std::fprintf(stderr, "channel setup failed: %s\n", err.c_str());
        return 1;
    }
    std::atomic<bool> start{false};
    std::atomic<int> failures{0};
    std::thread readers[4];
    for (auto& reader : readers) {
        reader = std::thread([&] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int i = 0; i < 10000; ++i) (void) re.holds(0, i & 1);
        });
    }
    std::thread prompt([&] {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        (void) re.prefill_choose(1, true, 1, strata::kernels::cpu::H, 1);
    });
    std::thread tier([&] {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        strata::core::RemoteExpertsConcurrencyTestAccess::close(re);
    });
    start.store(true, std::memory_order_release);
    for (auto& reader : readers) reader.join();
    prompt.join();
    tier.join();
    if (re.holds(0, 0) || failures.load() != 0) {
        std::fprintf(stderr, "closed helper still reported residency\n");
        return 1;
    }
    re.close();

    if (!failure_case(false, false) || !failure_case(false, true) || !failure_case(true, false)) {
        std::fprintf(stderr, "D4 failures did not propagate to decode state\n");
        return 1;
    }
    if (!strata::core::RemoteExpertsConcurrencyTestAccess::graph_retier_survival()) {
        std::fprintf(stderr, "decode CUDA graph survive/wipe predicate failed\n");
        return 1;
    }
    return 0;
}
