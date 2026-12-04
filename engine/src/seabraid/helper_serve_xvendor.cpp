// The xvendor helper reuses the established plan, tier, blob and decode implementation while
// holding the channel in its loading state until D4 buffers are ready.
#include "helper_session.hpp"

#define serve_plans serve_plans_serial_unused
#define kLoaded kPlanReady
#include "helper_serve.cpp"
#undef kLoaded
#undef serve_plans

#include "strata/seabraid/pf_service.hpp"

#include <atomic>
#include <thread>

namespace seabraid::helper {
namespace {

struct DeviceScope {
    int previous = -1;
    cudaError_t status = cudaSuccess;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status == cudaSuccess && previous != device) status = cudaSetDevice(device);
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    bool ok() const { return status == cudaSuccess; }
    std::string error(int device) const {
        return "CUDA" + std::to_string(device) + " prefill worker: " + cudaGetErrorString(status);
    }
};

void serve_prefill_worker(Session& s, std::atomic<bool>& stop) {
    uint64_t served = 0;
    while (!stop.load(std::memory_order_acquire) || s.ch.pf_pending() != 0) {
        const uint64_t seq = s.ch.pf_pending();
        if (seq == 0 || seq == served) {
            Channel::wait([&] {
                return stop.load(std::memory_order_acquire) ||
                       (s.ch.pf_pending() != 0 && s.ch.pf_pending() != served);
            }, 0);
            continue;
        }
        served = seq;
        DeviceScope device(s.args.device);
        seabraid::service_prefill(s.ch, seq, [&](std::string& err) {
            if (!device.ok()) {
                err = device.error(s.args.device);
                return false;
            }
            return s.re.prefill_serve(s.ch, err);
        });
    }
}

void serve_requests_concurrent(Session& s) {
    std::atomic<bool> stop_prefill{false};
    std::thread prefill_worker;
    if (s.ch.limits().pf_tokens > 0) {
        prefill_worker = std::thread([&] { serve_prefill_worker(s, stop_prefill); });
    }
    while (!g_stop) {
        Pending p;
        Channel::wait([&] {
            p.seq = s.h->req_seq.load(std::memory_order_acquire);
            p.bseq = s.h->blob_req_seq.load(std::memory_order_acquire);
            p.st = s.h->state.load(std::memory_order_relaxed);
            p.tseq = s.ch.tier_pending();
            return p.seq != s.seen || p.bseq != s.blob_seen || p.tseq != 0 ||
                   p.st != kLoaded || g_stop;
        }, 0);
        if (p.bseq != s.blob_seen) serve_blobs(s, p.bseq);
        if (p.tseq != 0) {
            serve_tier_round(s, p.tseq);
            continue;
        }
        if (plan_over(s, p.st)) break;
        if (p.seq == s.seen) continue;
        s.seen = p.seq;
        serve_layer(s, p.seq);
    }
    stop_prefill.store(true, std::memory_order_release);
    if (prefill_worker.joinable()) prefill_worker.join();
}

}  // namespace

void serve_plans(Session& s) {
    while (!g_stop) {
        if (!Channel::wait([&] { return g_stop || s.h->state.load(std::memory_order_acquire) == kPlanReady; }, 0) || g_stop)
            break;
        if (!load_plan(s)) continue;
        if (s.ch.limits().pf_tokens > 0 &&
            !s.re.warm_prefill(s.ch.limits().pf_tokens, s.ch.limits().pf_k, s.err)) {
            fail_plan(s, s.err);
            continue;
        }
        s.h->state.store(seabraid::kLoaded, std::memory_order_release);
        serve_requests_concurrent(s);
    }
}

}  // namespace seabraid::helper
