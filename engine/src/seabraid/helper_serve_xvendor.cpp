// The xvendor helper reuses the established plan, tier, blob and decode implementation while
// holding the channel in its loading state until D4 buffers are ready.
#include "helper_session.hpp"

#define serve_plans serve_plans_serial_unused
#define kLoaded kPlanReady
#include "helper_serve.cpp"
#undef kLoaded
#undef serve_plans

#include "strata/core/nv_defaults.hpp"
#include "strata/seabraid/pf_service.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace seabraid::helper {
namespace {

bool remote_profile_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_REMOTE_PROFILE");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool decode_shared_reg_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_DECODE_SHARED_REG");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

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

void serve_prefill_worker(Session& s, std::atomic<bool>& stop, std::atomic<bool>& active,
                          std::atomic<uint64_t>& starts) {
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
        active.store(true, std::memory_order_release);
        starts.fetch_add(1, std::memory_order_relaxed);
        seabraid::service_prefill(s.ch, seq, [&](std::string& err) {
            if (!device.ok()) {
                err = device.error(s.args.device);
                return false;
            }
            return s.re.prefill_serve(s.ch, err);
        });
        active.store(false, std::memory_order_release);
    }
}

void serve_requests_concurrent(Session& s) {
    std::atomic<bool> stop_prefill{false};
    std::atomic<bool> prefill_active{false};
    std::atomic<uint64_t> prefill_starts{0};
    std::thread prefill_worker;
    if (s.ch.limits().pf_tokens > 0) {
        prefill_worker = std::thread([&] { serve_prefill_worker(s, stop_prefill, prefill_active, prefill_starts); });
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
        const bool profile = remote_profile_enabled();
        const uint64_t prefill_starts_before = profile ? prefill_starts.load(std::memory_order_acquire) : 0;
        const bool prefill_active_before = profile && prefill_active.load(std::memory_order_acquire);
        const auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        serve_layer(s, p.seq);
        if (profile) {
            const double total_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            const bool prefill_active_during = prefill_active_before || prefill_active.load(std::memory_order_acquire) ||
                                               prefill_starts.load(std::memory_order_acquire) != prefill_starts_before;
            s.re.remote_profile_helper_request(total_us, prefill_active_during);
        }
    }
    stop_prefill.store(true, std::memory_order_release);
    if (prefill_worker.joinable()) prefill_worker.join();
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
void apply_ada_defaults(int device) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (major == 8 && minor == 9) {
        uint64_t vram_bytes = 0;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
            vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        else
            (void) cudaGetLastError();
        (void) strata::core::apply_nv_defaults(major, minor, vram_bytes);
    }
}
#endif

// Pin the seabraid shm channel once at helper startup when STRATA_DECODE_SHARED_REG=1 so
// DecodeSharedTier H2D/D2H transfers DMA directly instead of bouncing through a pageable copy.
// Fail-open on any CUDA error; unregister best-effort on clean teardown before Channel::unmap().
class ChannelHostRegGuard {
public:
    ChannelHostRegGuard(int device, void* region, size_t bytes) noexcept {
        if (!decode_shared_reg_enabled()) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
        if (region == nullptr || bytes == 0) {
            std::fprintf(stderr,
                         "seabraid-helper: WARNING decode-shared channel cudaHostRegister(%zu bytes) skipped (null/empty region); continuing on pageable path\n",
                         bytes);
            return;
        }
        DeviceScope scope(device);
        if (!scope.ok()) {
            (void) cudaGetLastError();
            std::fprintf(stderr,
                         "seabraid-helper: WARNING decode-shared channel cudaHostRegister(%zu bytes) failed (%s); continuing on pageable path\n",
                         bytes, cudaGetErrorString(scope.status));
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t st = cudaHostRegister(region, bytes, cudaHostRegisterDefault);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (st == cudaSuccess) {
            device_ = device;
            region_ = region;
            registered_ = true;
            std::fprintf(stderr, "seabraid-helper: decode-shared channel pinned (%zu bytes in %.2f ms)\n",
                         bytes, ms);
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr,
                         "seabraid-helper: WARNING decode-shared channel cudaHostRegister(%zu bytes) failed (%s); continuing on pageable path\n",
                         bytes, cudaGetErrorString(st));
        }
#else
        (void) device;
        (void) region;
        (void) bytes;
#endif
    }

    ~ChannelHostRegGuard() noexcept {
        if (!registered_) return;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
        DeviceScope scope(device_);
        (void) cudaHostUnregister(region_);
        (void) cudaGetLastError();
#endif
    }

    ChannelHostRegGuard(const ChannelHostRegGuard&) = delete;
    ChannelHostRegGuard& operator=(const ChannelHostRegGuard&) = delete;

private:
    int device_ = -1;
    void* region_ = nullptr;
    bool registered_ = false;
};

}  // namespace

void serve_plans(Session& s) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    apply_ada_defaults(s.args.device);
#endif
    ChannelHostRegGuard channel_reg(s.args.device, s.ch.region(), s.ch.bytes());
    DecodeSharedStatsScope shared_stats_scope(s.shared_stats, stderr);
    while (!g_stop) {
        if (!Channel::wait([&] { return g_stop || s.h->state.load(std::memory_order_acquire) == kPlanReady; }, 0) || g_stop)
            break;
        if (!load_plan(s)) continue;
        if (should_eager_warm_prefill(s.ch.limits().pf_tokens, decode_shared_enabled()) &&
            !s.re.warm_prefill(s.ch.limits().pf_tokens, s.ch.limits().pf_k, s.err)) {
            fail_plan(s, s.err);
            continue;
        }
        s.h->state.store(seabraid::kLoaded, std::memory_order_release);
        serve_requests_concurrent(s);
    }
}

}  // namespace seabraid::helper
