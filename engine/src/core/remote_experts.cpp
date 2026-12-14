#include "strata/core/remote_experts.hpp"
#include "strata/core/decode_shared_helper.hpp"
#include "strata/seabraid/channel_names.hpp"
#include "strata/seabraid/file_ref.hpp"
#include "strata/seabraid/peer_watch.hpp"
#include "strata/seabraid/finite_rows.hpp"
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/route_hist.hpp"
#include "strata/core/seabraid_hot_mirror.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace seabraid {
bool channel_name(int card, std::string& name, std::string& err) {
    const char* env = std::getenv("SEABRAID_STRATA_SHM");
    if (env == nullptr) {   // the one-helper default
        if (card != 0) { err = "seabraid: helper " + std::to_string(card) + " needs SEABRAID_STRATA_SHM to list its channel; it is unset"; return false; }
        name = "/seabraid0";
        return true;
    }
    std::vector<std::string> list;
    if (!parse_channel_list(env, list, err)) return false;
    if (card < 0 || (size_t) card >= list.size()) {
        err = "seabraid: helper " + std::to_string(card) + " has no channel; SEABRAID_STRATA_SHM lists " + std::to_string(list.size());
        return false;
    }
    name = list[(size_t) card];
    return true;
}
}  // namespace seabraid

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10
constexpr size_t kDecodeGraphCacheMax = 2048;

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return std::string("CUDA") + std::to_string(device) + " experts: " +
               (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = "CUDA" + std::to_string(device) + " experts: " + what + ": " + cudaGetErrorString(result);
    return false;
}

void quantize_q8_0_scaled_host(const float* x, int64_t n, uint8_t* blocks, float* scales) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const float* xb = x + b * 32;
        uint8_t* out = blocks + b * 34;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        const uint16_t half = strata::kernels::f16_from_f32(scale);
        scales[b] = scale;
        out[0] = (uint8_t) (half & 0xFF);
        out[1] = (uint8_t) (half >> 8);
        for (int i = 0; i < 32; ++i) {
            const float t = xb[i] * inv;
            const int rounded = (int) (t + (t >= 0.0f ? 0.5f : -0.5f));
            const int q = std::max(-127, std::min(127, rounded));
            out[2 + i] = (uint8_t) (int8_t) q;
        }
    }
}
} // namespace

RemoteExperts::RemoteExperts() {
    const char* profile = std::getenv("STRATA_REMOTE_PROFILE");
    remote_profile_ = profile != nullptr && std::strcmp(profile, "1") == 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const char* graph = std::getenv("STRATA_REMOTE_CUDA_GRAPH");
    remote_cuda_graph_ = graph != nullptr && std::strcmp(graph, "1") == 0;
    const char* fused = std::getenv("STRATA_REMOTE_FUSED");
    remote_fused_ = fused != nullptr && std::strcmp(fused, "1") == 0;
    const char* persist = std::getenv("STRATA_REMOTE_L2_PERSIST");
    remote_l2_persist_ = persist != nullptr && std::strcmp(persist, "1") == 0;
#endif
    if (remote_profile_) {
        const char* every = std::getenv("STRATA_REMOTE_PROFILE_EVERY");
        if (every != nullptr && every[0] != '\0') {
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(every, &end, 10);
            if (end != every && *end == '\0' && parsed > 0)
                remote_profile_every_ = (uint64_t) parsed;
        }
    }
}
RemoteExperts::~RemoteExperts() { close(); }

void RemoteExperts::enable_l2_persistence() noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (!remote_l2_persist_ || stream_ == nullptr || d_q8_ == nullptr) return;
    int max_l2 = 0, max_window = 0;
    if (cudaDeviceGetAttribute(&max_l2, cudaDevAttrMaxPersistingL2CacheSize, device_) != cudaSuccess ||
        max_l2 <= 0 ||
        cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, device_) != cudaSuccess ||
        max_window <= 0) return;

    size_t previous = 0;
    if (cudaDeviceGetLimit(&previous, cudaLimitPersistingL2CacheSize) != cudaSuccess) return;
    const size_t reserve = std::min<size_t>((size_t) max_l2, 32u << 20);
    if (previous < reserve) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, reserve) != cudaSuccess) return;
        l2_previous_limit_ = previous;
        l2_limit_changed_ = true;
    }

    const size_t q8_bytes = (size_t) CAP * (size_t) (H / 32) * 36;
    const size_t window_bytes = std::min({q8_bytes, (size_t) max_window, (size_t) (32u << 20)});
    cudaStreamAttrValue value{};
    value.accessPolicyWindow.base_ptr = d_q8_;
    value.accessPolicyWindow.num_bytes = window_bytes;
    value.accessPolicyWindow.hitRatio = 1.0f;
    value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    value.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &value) == cudaSuccess) {
        l2_window_set_ = true;
    } else if (l2_limit_changed_) {
        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_previous_limit_);
        l2_limit_changed_ = false;
    }
#endif
}

void RemoteExperts::restore_l2_persistence() noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (l2_window_set_ && stream_ != nullptr) {
        cudaStreamAttrValue value{};
        value.accessPolicyWindow.base_ptr = nullptr;
        value.accessPolicyWindow.num_bytes = 0;
        value.accessPolicyWindow.hitRatio = 0.0f;
        value.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        value.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        (void) cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &value);
        l2_window_set_ = false;
    }
    if (l2_limit_changed_) {
        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_previous_limit_);
        l2_limit_changed_ = false;
        l2_previous_limit_ = 0;
    }
#endif
}

size_t RemoteExperts::DecodeGraphKeyHash::operator()(const std::vector<uint64_t>& key) const noexcept {
    size_t hash = 0xcbf29ce484222325ULL;
    for (uint64_t value : key) {
        hash ^= (size_t) value;
        hash *= (size_t) 0x100000001b3ULL;
    }
    return hash;
}

RemoteExperts::DecodeGraphSnapshot RemoteExperts::current_decode_graph_snapshot() const noexcept {
    DecodeGraphSnapshot snap;
    snap.stream = reinterpret_cast<const void*>(stream_);
    snap.cache_base = (cache_.valid() && cache_.slots() > 0) ? cache_.device_slot(0) : nullptr;
    snap.cache_bytes = cache_.valid() ? cache_.bytes() : 0;
    snap.h_x = h_x_;
    snap.h_q8 = h_q8_;
    snap.h_scales = h_scales_;
    snap.h_meta = h_meta_;
    snap.h_out = h_out_;
    snap.d_x = d_x_;
    snap.z_x = z_x_;
    snap.z_out = z_out_;
    snap.d_out = d_out_;
    snap.d_meta = d_meta_;
    snap.d_ptr = d_ptr_;
    snap.d_start = d_start_;
    snap.d_count = d_count_;
    snap.d_dst = d_dst_;
    snap.d_tok = d_tok_;
    snap.d_q8 = d_q8_;
    snap.d_scales = d_scales_;
    snap.d_xr = d_xr_;
    snap.d_scratch = d_scratch_;
    snap.d_sx = d_sx_;
    snap.d_sh = d_sh_;
    snap.remote_opt = remote_opt_;
    if (remote_opt_ != nullptr) {
        const auto peer = std::find_if(remote_opt_->peers_.begin(), remote_opt_->peers_.end(),
                                       [&](const RemoteExpertOpt::Peer& p) { return p.remote == this; });
        if (peer != remote_opt_->peers_.end()) snap.opt_peer_sum = peer->sum;
    }
    snap.meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    snap.zero_copy = zero_copy_;
    snap.remote_fused = remote_fused_;
    return snap;
}

std::vector<uint64_t> RemoteExperts::build_decode_graph_key(
    int64_t n_tok, int64_t k, int32_t groups, size_t dst_count, uint64_t compact_bytes,
    bool reduce, bool native, int opt_tokens, bool fused_quant, bool fused_native_candidate,
    bool fused_native_reduce, const DecodeGraphSnapshot& snap,
    const strata::kernels::NativeExpertLayout* native_layout) const {
    std::vector<uint64_t> key{
        (uint64_t) n_tok, (uint64_t) k, (uint64_t) groups,
        (uint64_t) dst_count, (uint64_t) compact_bytes, (uint64_t) (reduce ? 1 : 0),
        (uint64_t) (snap.zero_copy ? 1 : 0), (uint64_t) (native ? 1 : 0),
        (uint64_t) (reduce ? opt_tokens : 0),
        (uint64_t) (snap.remote_fused ? 1 : 0),
        (uint64_t) (fused_quant ? 1 : 0),
        (uint64_t) (fused_native_candidate ? 1 : 0),
        (uint64_t) (fused_native_reduce ? 1 : 0)};
    auto append_ptr = [&](const void* ptr) { key.push_back((uint64_t) (uintptr_t) ptr); };
    append_ptr(snap.stream);
    append_ptr(snap.h_x);
    if (snap.remote_fused) { append_ptr(snap.h_q8); append_ptr(snap.h_scales); }
    append_ptr(snap.h_meta); append_ptr(snap.h_out);
    append_ptr(snap.d_x); append_ptr(snap.z_x); append_ptr(snap.z_out); append_ptr(snap.d_out);
    append_ptr(snap.d_meta); append_ptr(snap.d_ptr); append_ptr(snap.d_start); append_ptr(snap.d_count);
    append_ptr(snap.d_dst); append_ptr(snap.d_tok); append_ptr(snap.d_q8); append_ptr(snap.d_scales);
    append_ptr(snap.d_xr); append_ptr(snap.d_scratch); append_ptr(snap.d_sx); append_ptr(snap.d_sh);
    append_ptr(snap.remote_opt);
    if (reduce) append_ptr(snap.zero_copy ? snap.z_out : snap.opt_peer_sum);
    if (native && native_layout != nullptr) {
        // native_expert_grouped receives only this layout; every field is keyed here, with d_signs
        // represented by d_sh_ above, so the source layer itself is not part of graph identity.
        key.push_back((uint64_t) native_layout->gu_type);
        key.push_back((uint64_t) native_layout->d_type);
        key.push_back((uint64_t) native_layout->n_embd);
        key.push_back((uint64_t) native_layout->n_ff);
        key.push_back((uint64_t) native_layout->gu_row);
        key.push_back((uint64_t) native_layout->d_row);
        key.push_back((uint64_t) native_layout->up_off);
        key.push_back((uint64_t) native_layout->down_off);
        key.push_back((uint64_t) native_layout->bytes);
        key.push_back((uint64_t) native_layout->tail_off);
        key.push_back((uint64_t) native_layout->had_block);
        key.push_back((uint64_t) (native_layout->gu_nib ? 1 : 0));
    }
    return key;
}

size_t RemoteExperts::invalidate_stale_decode_graphs(const DecodeGraphSnapshot& current) noexcept {
    size_t invalidated = 0;
    for (auto it = decode_graphs_.begin(); it != decode_graphs_.end(); ) {
        if (it->second.snapshot != current) {
            if (it->second.exec != nullptr) (void) cudaGraphExecDestroy(it->second.exec);
            decode_graph_lru_.erase(it->second.lru);
            it = decode_graphs_.erase(it);
            ++invalidated;
        } else {
            ++it;
        }
    }
    for (auto it = seen_counts_.begin(); it != seen_counts_.end(); ) {
        if (it->second.snapshot != current) it = seen_counts_.erase(it);
        else ++it;
    }
    return invalidated;
}

void RemoteExperts::clear_decode_graphs() noexcept {
    for (auto& entry : decode_graphs_)
        if (entry.second.exec != nullptr) (void) cudaGraphExecDestroy(entry.second.exec);
    decode_graphs_.clear();
    decode_graph_lru_.clear();
    seen_counts_.clear();
}

void RemoteExperts::profile_record_layer(bool client, int64_t picks, int64_t tokens) {
    if (!remote_profile_) return;
    const size_t p = picks <= 0 ? 0 : picks == 1 ? 1 : picks == 2 ? 2 : picks == 3 ? 3 :
                     picks == 4 ? 4 : picks <= 8 ? 5 : 6;
    const size_t t = tokens <= 1 ? 0 : tokens <= 4 ? 1 : tokens <= 8 ? 2 : 3;
    std::lock_guard<std::mutex> lock(remote_profile_mu_);
    profile_seen_ = true;
    profile_teardown_reported_ = false;
    if (client) ++profile_requests_;
    ++profile_pick_hist_[p];
    ++profile_token_hist_[t];
}

void RemoteExperts::profile_add_host(double RemoteExperts::*field, double us) {
    if (!remote_profile_) return;
    std::lock_guard<std::mutex> lock(remote_profile_mu_);
    this->*field += us;
}

bool RemoteExperts::profile_event_record(ProfileGpuStage stage, bool end, cudaStream_t stream, std::string& err) {
    if (!remote_profile_) return true;
    const size_t i = (size_t) stage;
    if (profile_gpu_start_[i] == nullptr || profile_gpu_end_[i] == nullptr) {
        err = "CUDA" + std::to_string(device_) + " experts: profiling event was not initialized";
        return false;
    }
    if (!end) profile_gpu_recorded_[i] = false;
    const cudaError_t status = cudaEventRecord(end ? profile_gpu_end_[i] : profile_gpu_start_[i], stream);
    if (status != cudaSuccess) {
        err = "CUDA" + std::to_string(device_) + " experts: profiling event record: " + cudaGetErrorString(status);
        return false;
    }
    if (end) profile_gpu_recorded_[i] = true;
    return true;
}

bool RemoteExperts::profile_collect_gpu(std::string& err) {
    if (!remote_profile_) return true;
    const char* names[profile_gpu_stages] = {"H2D", "quant", "grouped", "reduce", "D2H"};
    double elapsed[profile_gpu_stages]{};
    for (size_t i = 0; i < (size_t) profile_gpu_stages; ++i) {
        if (!profile_gpu_recorded_[i]) continue;
        float ms = 0;
        const cudaError_t status = cudaEventElapsedTime(&ms, profile_gpu_start_[i], profile_gpu_end_[i]);
        if (status != cudaSuccess) {
            err = "CUDA" + std::to_string(device_) + " experts: profiling " + names[i] + " elapsed time: " + cudaGetErrorString(status);
            return false;
        }
        elapsed[i] = (double) ms * 1000.0;
        profile_gpu_recorded_[i] = false;
    }
    std::lock_guard<std::mutex> lock(remote_profile_mu_);
    for (size_t i = 0; i < (size_t) profile_gpu_stages; ++i) profile_gpu_us_[i] += elapsed[i];
    return true;
}

void RemoteExperts::profile_report(bool client, bool teardown) {
    if (!remote_profile_) return;
    std::lock_guard<std::mutex> lock(remote_profile_mu_);
    if ((!profile_seen_ || profile_teardown_reported_) && teardown) return;
    if (!teardown && (profile_requests_ == 0 || profile_requests_ < remote_profile_every_)) return;
    const char* label = client ? "client" : "helper";
    std::fprintf(stderr,
                 "[remote-profile-%s] requests=%llu helper_total_us=%.1f lock_us=%.1f staging_us=%.1f "
                 "submit_us=%.1f wait_us=%.1f accum_us=%.1f client_begin_us=%.1f "
                 "gpu_h2d_us=%.1f gpu_quant_us=%.1f gpu_grouped_us=%.1f gpu_reduce_us=%.1f gpu_d2h_us=%.1f "
                 "cuda_graph_hits=%llu cuda_graph_misses=%llu cuda_graph_fallbacks=%llu "
                 "picks=0:%llu,1:%llu,2:%llu,3:%llu,4:%llu,5-8:%llu,9+:%llu "
                 "tokens=1:%llu,2-4:%llu,5-8:%llu,9+:%llu prefill_active=%llu%s\n",
                 label, (unsigned long long) profile_requests_, profile_helper_total_us_, profile_lock_us_,
                 profile_staging_us_, profile_submit_us_, profile_wait_us_, profile_accum_us_, profile_client_begin_us_,
                 profile_gpu_us_[profile_h2d], profile_gpu_us_[profile_quant], profile_gpu_us_[profile_grouped],
                 profile_gpu_us_[profile_reduce], profile_gpu_us_[profile_d2h],
                 (unsigned long long) decode_graph_hits_, (unsigned long long) decode_graph_misses_,
                 (unsigned long long) decode_graph_fallbacks_,
                 (unsigned long long) profile_pick_hist_[0], (unsigned long long) profile_pick_hist_[1],
                 (unsigned long long) profile_pick_hist_[2], (unsigned long long) profile_pick_hist_[3],
                 (unsigned long long) profile_pick_hist_[4], (unsigned long long) profile_pick_hist_[5],
                 (unsigned long long) profile_pick_hist_[6], (unsigned long long) profile_token_hist_[0],
                 (unsigned long long) profile_token_hist_[1], (unsigned long long) profile_token_hist_[2],
                 (unsigned long long) profile_token_hist_[3], (unsigned long long) profile_prefill_active_,
                 teardown ? " teardown=1" : "");
    profile_requests_ = 0;
    std::fill(std::begin(profile_pick_hist_), std::end(profile_pick_hist_), 0);
    std::fill(std::begin(profile_token_hist_), std::end(profile_token_hist_), 0);
    profile_prefill_active_ = 0;
    profile_helper_total_us_ = profile_lock_us_ = profile_staging_us_ = profile_submit_us_ = 0;
    profile_wait_us_ = profile_accum_us_ = profile_client_begin_us_ = 0;
    std::fill(std::begin(profile_gpu_us_), std::end(profile_gpu_us_), 0.0);
    if (teardown) profile_teardown_reported_ = true;
}

void RemoteExperts::remote_profile_helper_request(double helper_total_us, bool prefill_active) {
    if (!remote_profile_) return;
    bool report = false;
    {
        std::lock_guard<std::mutex> lock(remote_profile_mu_);
        profile_seen_ = true;
        profile_teardown_reported_ = false;
        ++profile_requests_;
        profile_helper_total_us_ += helper_total_us;
        if (prefill_active) ++profile_prefill_active_;
        report = profile_requests_ >= remote_profile_every_;
    }
    if (report) profile_report(false, false);
}

#if defined(STRATA_HYBRID)
bool RemoteExperts::claims(int64_t layer, int32_t expert) const {
    if (holds(layer, expert)) return true;
    if (process_tier() || pinned_src_ == nullptr) return false;
    const int hip = strata_hybrid_hip_index(device_);
    return hip >= 0 && pinned_src_->apu_blob(hip, layer, expert) != nullptr;
}
#endif

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    if (device >= seabraid::kDeviceBase) {   // seabraid: a helper process of another GPU vendor; ask it, touch no GPU here
        std::string name;
        if (!seabraid::channel_name(device - seabraid::kDeviceBase, name, err)) return false;
        seabraid::Channel ch;
        bool ok = false;
        for (int tries = 0; tries < 600 && !ok; ++tries) {   // up to ~60 s for the helper to come up
            ok = ch.connect(name, H, CAP, 0, 0, (uint32_t) strata::kernels::kWindowMaxT, err);
            if (!ok) { if (err.find("geometry") != std::string::npos || err.find("magic") != std::string::npos) return false;
                       usleep(100000); continue; }
            ok = seabraid::Channel::wait([&] { return ch.header()->state.load(std::memory_order_acquire) >= seabraid::kHelperUp; }, 60);
            if (!ok) { err = "seabraid helper did not publish readiness within 60 s"; return false; }
        }
        if (!ok) { if (err.empty()) err = "seabraid helper did not come up"; return false; }
        free_gib = ch.header()->free_gib;
        std::fprintf(stderr, "seabraid: helper %s on channel %s, %.2f GiB free\n", seabraid::bounded_text(ch.header()->helper_name, sizeof ch.header()->helper_name).c_str(),
                     name.c_str(), free_gib);
        return true;
    }
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) {
        err = "CUDA" + std::to_string(device) + " experts: CUDA device is not visible";
        return false;
    }
    if (device == primary_device()) {   // the primary may be any visible ordinal; the helper cannot be it
        err = "CUDA" + std::to_string(device) + " experts: the helper cannot be the primary device "
                                                 "(STRATA_PRIMARY_DEVICE)";
        return false;
    }
    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up
    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible
    // before the device's context exists, so first thing; STRATA_REMOTE_SPIN=0 keeps the driver's default.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const char* spin = std::getenv("STRATA_REMOTE_SPIN");
    if (!(spin && spin[0] == '0')) cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
#endif
    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (seabraid_) {
        profile_report(true, true);
        disable_seabraid();
        seabraid_.reset();
        private_rows_lost_ = false;
        private_pending_ = false;
        private_tokens_ = private_k_ = 0;
        private_lost_.clear();
        bl_resident_ = 0;
        device_ = -1;
        return;
    }
#if defined(STRATA_HYBRID)
    pinned_src_ = nullptr;
    pinned_rows_ = 0;
#endif
    if (bl_) {   // seabraid: tell the helper this engine is done with it
        if (bl_pending_) { std::string ignored; seabraid_helper_finish(nullptr, ignored); }
        profile_report(true, true);
        bl_->header()->state.store(seabraid::kShutdown, std::memory_order_release);
        bl_.reset();
        watch_.reset();   // joins its thread; a reopened channel gets a fresh watch and a fresh closed state
        bl_closed_ = 0; bl_off_ = 0; bl_rows_lost_ = false;
        {
            std::unique_lock<std::shared_mutex> state_lock(bl_state_mu_);
            bl_held_.clear();
            bl_mirror_.clear();
            layers_present_.clear();
        }
        bl_resident_ = 0; bl_gib_ = 0; bl_pending_ = false;
    bl_version_ = 0; bl_shared_cap_ = 0; bl_shared_layers_mask_ = 0;
    bl_req_shared_ = false; bl_resp_shared_ = false;
        pf_open_ = pf_pending_ = false;   // D4: a reopened channel is checked again by prefill_open
        pf_dead_.store(false, std::memory_order_release);
        device_ = -1;
        original_row_.clear();
        return;
    }
    if (device_ < 0) {
        profile_report(false, true);
        return;
    }
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        if (pf_stream_) cudaStreamSynchronize(pf_stream_);
        if (read_stream_) cudaStreamSynchronize(read_stream_);
        restore_l2_persistence();
        clear_decode_graphs();
        profile_report(false, true);
        pf_gpu_.reset();   // D4 serving buffers (this device's), before the cache they point into
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scales_) cudaFree(d_scales_);
        if (d_xr_) cudaFree(d_xr_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (d_meta_) cudaFree(d_meta_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_q8_) cudaFreeHost(h_q8_);
        if (h_scales_) cudaFreeHost(h_scales_);
        if (h_meta_) cudaFreeHost(h_meta_);
        for (size_t i = 0; i < (size_t) profile_gpu_stages; ++i) {
            if (profile_gpu_start_[i]) cudaEventDestroy(profile_gpu_start_[i]);
            if (profile_gpu_end_[i]) cudaEventDestroy(profile_gpu_end_[i]);
        }
        if (stream_) cudaStreamDestroy(stream_);
        if (pf_stream_) cudaStreamDestroy(pf_stream_);
        if (read_stream_) cudaStreamDestroy(read_stream_);
    }
    device_ = -1;
    stream_ = nullptr;
    pf_stream_ = nullptr;
    read_stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    h_q8_ = nullptr;
    h_scales_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_xr_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    profile_gpu_start_.fill(nullptr);
    profile_gpu_end_.fill(nullptr);
    profile_gpu_recorded_.fill(false);
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {
    close();
    if (device >= seabraid::kDeviceBase) {
        device_ = device;
        n_expert_ = experts;
        return seabraid_open(slots, layers, experts, ranked, primary, source, claimed, err, auto_size);
    }
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts ||
        device == primary_device()) {   // the helper cannot be the primary device (any visible ordinal)
        err = "CUDA" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
#if defined(STRATA_HAVE_Q4S)
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first, pair.second) + 255) / 256 * 256 : lay.max_blob;
#else
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
#endif
            if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
            selected.push_back(pair);
            needed += bytes;
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) {
        err = "CUDA" + std::to_string(device) + (auto_size ? " experts: no unclaimed expert fits with 512 MiB free"
                                                          : " experts: no unclaimed experts remain");
        close(); return false;
    }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
#if defined(STRATA_HAVE_Q4S)
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first, pair.second));
#else
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
#endif
    }
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if (needed + (512ull << 20) > free_bytes) {
        err = "CUDA" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce --expert-cache-device" + std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = "CUDA" + std::to_string(device) + " experts: " + err; close(); return false; }
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
#if defined(STRATA_HAVE_Q4S)
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first, pair.second))) {
#else
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first))) {
#endif
            err = "CUDA" + std::to_string(device) + " experts: " +
                  (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    if (!cache_.verify_slot(cache_.slot_of(first.first, first.second), source.blob(first.first, first.second),
#if defined(STRATA_HAVE_Q4S)
                            err, (int64_t) lay.blob_bytes(first.first, first.second))) {
#else
                            err, (int64_t) lay.blob_bytes(first.first))) {
#endif
        err = "CUDA" + std::to_string(device) + " experts: " + err;
        close(); return false;
    }

    const size_t scratch = std::max<size_t>(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        strata::kernels::native_expert_scratch_bytes(CAP, FF));
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const size_t q8_bytes = (size_t) CAP * (size_t) (H / 32) * 34;
    const size_t scales_bytes = (size_t) CAP * (size_t) (H / 32) * sizeof(float);
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaStreamCreateWithFlags(&pf_stream_, cudaStreamNonBlocking), "prefill stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        (!remote_fused_ ||
         (check(cudaHostAlloc((void**) &h_q8_, q8_bytes, cudaHostAllocPortable), "quantized input staging", err, device) &&
          check(cudaHostAlloc((void**) &h_scales_, scales_bytes, cudaHostAllocPortable), "quantized scale staging", err, device))) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, (size_t) CAP * H * sizeof(float)), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    enable_l2_persistence();
    if (remote_profile_) {
        for (size_t i = 0; i < (size_t) profile_gpu_stages; ++i) {
            if (!check(cudaEventCreate(&profile_gpu_start_[i]), "profiling event", err, device) ||
                !check(cudaEventCreate(&profile_gpu_end_[i]), "profiling event", err, device)) {
                close();
                return false;
            }
        }
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
    }
    // Zero-copy: the helper reads its input from, and writes its compact rows into, the pinned host buffers
    // directly - two copies fewer per layer, each of which is a PCIe round trip.  STRATA_REMOTE_ZEROCOPY=0 copies.
    const char* zc = std::getenv("STRATA_REMOTE_ZEROCOPY");
    zero_copy_ = !(zc && zc[0] == '0') &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err, const float* router_weights, const uint8_t* helper_skip,
                          seabraid_hot_mirror::Request* mirror) {
    if (mirror && !bl_) { err = "hot mirror: request requires the named helper"; return false; }
    const bool client = bl_ != nullptr || seabraid_ != nullptr;
    std::chrono::steady_clock::time_point profile_begin;
    if (remote_profile_ && client) profile_begin = std::chrono::steady_clock::now();
    bool ok = false;
    if (!bl_ && !seabraid_) {
        if (decode_cache_lock_.owns_lock()) {
            err = "expert decode: previous cache read was not finished";
            return false;
        }
        std::chrono::steady_clock::time_point lock_start;
        if (remote_profile_) lock_start = std::chrono::steady_clock::now();
        decode_cache_lock_ = std::shared_lock<std::shared_mutex>(cache_mu_);
        if (remote_profile_)
            profile_add_host(&RemoteExperts::profile_lock_us_,
                             std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - lock_start).count());
        if (!begin_impl(layer, x, ids, n_tok, k, kind, primary_res, err, router_weights, helper_skip, mirror)) {
            decode_cache_lock_.unlock();
            return false;
        }
        ok = true;
    } else {
        ok = begin_impl(layer, x, ids, n_tok, k, kind, primary_res, err, router_weights, helper_skip, mirror);
    }
    if (remote_profile_ && client) {
        profile_add_host(&RemoteExperts::profile_client_begin_us_,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - profile_begin).count());
    }
    return ok;
}

bool RemoteExperts::begin_impl(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                               int64_t k, const int32_t* kind, const int32_t* primary_res,
                               std::string& err, const float* router_weights, const uint8_t* helper_skip,
                               seabraid_hot_mirror::Request* mirror) {
    // cumulative host time in here (staging and launches), reported per request by the driver
    struct Timer { double& acc; std::chrono::steady_clock::time_point& end; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { end = std::chrono::steady_clock::now(); acc += std::chrono::duration<double, std::milli>(end - t0).count(); } } timer{ms_begin_, begin_end_};
    if (bl_) return seabraid_helper_begin(layer, x, ids, n_tok, k, kind, primary_res, helper_skip, err, mirror);
    if (seabraid_) return seabraid_begin(layer, x, ids, n_tok, k, router_weights, kind, primary_res, helper_skip, err);
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used || layer < 0 ||
        (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::chrono::steady_clock::time_point staging_start;
    if (remote_profile_) staging_start = std::chrono::steady_clock::now();
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
#if defined(STRATA_HYBRID)
    // A layer this cache missed can still hold pinned experts. The dispatch marks
    // a claimed row kind 2 so the next helper does not take it.
    if (!layers_present_[(size_t) layer] && pinned_src_ == nullptr) {
        if (remote_profile_) profile_record_layer(false, 0, n_tok);
        return true;
    }
#else
    if (!layers_present_[(size_t) layer]) {
        if (remote_profile_) profile_record_layer(false, 0, n_tok);
        return true;
    }
#endif
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || (helper_skip && helper_skip[i]) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        const int32_t slot = tier_suspect_locked(layer, e) ? -1 : cache_.slot_of(layer, e);
#if defined(STRATA_HYBRID)
        const uint8_t* weight = slot >= 0 ? cache_.device_slot(slot) : nullptr;
        bool from_pin = false;
        if (weight == nullptr && pinned_src_ != nullptr) {
            const int hip = strata_hybrid_hip_index(device_);
            if (hip >= 0) weight = pinned_src_->apu_blob(hip, layer, e);
            from_pin = weight != nullptr;
        }
        if (weight == nullptr) continue;
#else
        if (slot < 0) continue;
#endif
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
#if defined(STRATA_HYBRID)
            ptr_.push_back((unsigned long long) weight);
#else
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
#endif
        }
        group_of_[(size_t) i] = group;
#if defined(STRATA_HYBRID)
        if (from_pin) ++pinned_rows_;
#endif
        ++computed_;
    }
    if (group_id_.empty()) {
        if (remote_profile_) profile_record_layer(false, 0, n_tok);
        return true;
    }
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // The grouped kernels read the activation from `tok`, so their
            // output row can instead be packed densely for the USB4 return.
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    // Private pinned buffers survive until this GPU has consumed them. The CPU
    // pool can write other output rows without a cross-device race.
    std::memcpy(h_x_, x, (size_t) n_tok * H * sizeof(float));
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    const bool fused_quant = remote_fused_ && reduce && !lay.native && n_tok <= 12 && group_id_.size() <= 16;
    if (fused_quant) {
        quantize_q8_0_scaled_host(h_x_, n_tok * H, h_q8_, h_scales_);
        profile_gpu_recorded_[profile_quant] = false;
    }
    if (reduce) remote_opt_->prepare(*this, meta + 1);
    if (remote_profile_) profile_record_layer(false, (int64_t) original_row_.size(), n_tok);
    if (remote_profile_)
        profile_add_host(&RemoteExperts::profile_staging_us_,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - staging_start).count());
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    groups_ = (int32_t) group_id_.size();
    const cudaStream_t s = stream_;
    std::chrono::steady_clock::time_point submit_start;
    if (remote_profile_) submit_start = std::chrono::steady_clock::now();
    const auto& fmt = lay.fmt[(size_t) layer];
    float* fused_sum = nullptr;
    const FusedNativeReduceSpec fused_spec{
        remote_fused_,
        reduce,
        lay.native,
        zero_copy_,
        n_tok,
        group_id_.size(),
        fmt.d_type,
#if defined(STRATA_USE_HIP)
        true,
#else
        false,
#endif
#if defined(STRATA_GPU_METAL)
        true,
#else
        false,
#endif
    };
    const bool fused_native_candidate = fused_native_reduce_eligible(fused_spec);
    if (fused_native_candidate) {
        const auto peer = std::find_if(remote_opt_->peers_.begin(), remote_opt_->peers_.end(),
                                       [&](const RemoteExpertOpt::Peer& p) { return p.remote == this; });
        if (peer != remote_opt_->peers_.end()) fused_sum = peer->sum;
    }
    const bool fused_native_reduce = fused_native_candidate && fused_sum != nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const float* fused_entry_weights =
        fused_native_reduce ? remote_opt_->entry_weights((RemoteMeta*) d_meta_ + 1) : nullptr;
#endif
    strata::kernels::NativeExpertLayout native_layout;
    if (remote_cuda_graph_ && lay.native) {
        native_layout = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { native_layout.had_block = fmt.had_block; native_layout.d_signs = d_sh_; }
    }
    const uint64_t compact_bytes = (uint64_t) (reduce ? n_tok : dst_.size()) * H * sizeof(float);
    bool fused_reduce_used = false;
    auto submit_pipeline = [&]() {
        fused_reduce_used = false;
        if (remote_profile_ && !profile_event_record(profile_h2d, false, s, err)) return false;
        const bool staged =
            (fused_quant
                 ? check(cudaMemcpyAsync(d_q8_, h_q8_, (size_t) n_tok * (H / 32) * 34,
                                         cudaMemcpyHostToDevice, s), "copy quantized input", err, device_) &&
                   check(cudaMemcpyAsync(d_scales_, h_scales_, (size_t) n_tok * (H / 32) * sizeof(float),
                                         cudaMemcpyHostToDevice, s), "copy quantized scales", err, device_)
                 : (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float),
                                                       cudaMemcpyHostToDevice, s), "copy input", err, device_))) &&
            check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                                  cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
        if (!staged) return false;
        if (remote_profile_ && !profile_event_record(profile_h2d, true, s, err)) return false;
        if (lay.native) {
            const float* xe = zero_copy_ ? z_x_ : d_x_;
            if (fmt.had_gu) {   // APR: Hadamard-folded gate/up take H (s * x)
                strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
                xe = d_xr_;
            }
            if (remote_profile_ && !profile_event_record(profile_quant, false, s, err)) return false;
            strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
            if (remote_profile_ &&
                (!profile_event_record(profile_quant, true, s, err) ||
                 !profile_event_record(profile_grouped, false, s, err))) return false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
            if (fused_native_reduce &&
                !check(cudaMemsetAsync(fused_sum, 0, (size_t) n_tok * H * sizeof(float), s),
                       "zero fused expert sum", err, device_)) return false;
#endif
            auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
            if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
            if (fused_native_reduce) {
                strata::kernels::native_expert_grouped_fused_reduce(
                    L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_, groups_, (int64_t) dst_.size(), d_q8_,
                    d_scratch_, d_out_, s, 0, fused_entry_weights, fused_sum, &fused_reduce_used);
            } else {
#endif
                strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                                       groups_, (int64_t) dst_.size(), d_q8_, d_scratch_,
                                                       zero_copy_ && !reduce ? z_out_ : d_out_, s);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
            }
#endif
            if (remote_profile_ && !profile_event_record(profile_grouped, true, s, err)) return false;
        } else {
            if (remote_profile_ && !fused_quant && !profile_event_record(profile_quant, false, s, err)) return false;
            if (!fused_quant)
                strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
            if (remote_profile_ &&
                ((!fused_quant && !profile_event_record(profile_quant, true, s, err)) ||
                 !profile_event_record(profile_grouped, false, s, err))) return false;
            strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                                   groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_,
                                                   zero_copy_ && !reduce ? z_out_ : d_out_, s, (int) n_tok);
            if (remote_profile_ && !profile_event_record(profile_grouped, true, s, err)) return false;
        }
        if (reduce) {
            if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, fused_reduce_used, err)) return false;
        } else if (!zero_copy_) {
            if ((remote_profile_ && !profile_event_record(profile_d2h, false, s, err)) ||
                !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
                       "copy results", err, device_) ||
                (remote_profile_ && !profile_event_record(profile_d2h, true, s, err))) return false;
        }
        return true;
    };
    bool submitted = false;
    if (remote_cuda_graph_) {
        if (remote_profile_) {
            ++decode_graph_fallbacks_;
        } else {
            const DecodeGraphSnapshot current_snap = current_decode_graph_snapshot();
            std::vector<uint64_t> key = build_decode_graph_key(
                n_tok, k, groups_, dst_.size(), compact_bytes, reduce, lay.native,
                reduce && remote_opt_ ? remote_opt_->tokens_ : 0,
                fused_quant, fused_native_candidate, fused_native_reduce, current_snap,
                lay.native ? &native_layout : nullptr);
            auto found = decode_graphs_.find(key);
            if (found != decode_graphs_.end() && found->second.snapshot != current_snap) {
                if (found->second.exec != nullptr) (void) cudaGraphExecDestroy(found->second.exec);
                decode_graph_lru_.erase(found->second.lru);
                decode_graphs_.erase(found);
                found = decode_graphs_.end();
            }
            if (found != decode_graphs_.end()) {
                const cudaError_t launch = cudaGraphLaunch(found->second.exec, s);
                if (launch == cudaSuccess) {
                    ++decode_graph_hits_;
                    decode_graph_lru_.splice(decode_graph_lru_.begin(), decode_graph_lru_, found->second.lru);
                    submitted = true;
                } else {
                    (void) cudaGraphExecDestroy(found->second.exec);
                    decode_graph_lru_.erase(found->second.lru);
                    decode_graphs_.erase(found);
                    ++decode_graph_fallbacks_;
                    (void) cudaGetLastError();
                }
            } else {
                ++decode_graph_misses_;
                auto seen = seen_counts_.find(key);
                bool should_capture = false;
                if (seen == seen_counts_.end()) {
                    if (seen_counts_.size() == kDecodeGraphCacheMax) seen_counts_.erase(seen_counts_.begin());
                    seen_counts_.emplace(key, SeenGraphEntry{1, current_snap});
                } else if (seen->second.snapshot != current_snap) {
                    seen->second = SeenGraphEntry{1, current_snap};
                } else {
                    if (seen->second.count < 2) ++seen->second.count;
                    should_capture = seen->second.count >= 2;
                }
                if (should_capture) {
                    cudaGraph_t graph = nullptr;
                    const cudaError_t capture_begin = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                    if (capture_begin == cudaSuccess) {
                        const bool captured = submit_pipeline();
                        const cudaError_t capture_end = cudaStreamEndCapture(s, &graph);
                        if (captured && capture_end == cudaSuccess && graph != nullptr) {
                            cudaGraphExec_t exec = nullptr;
                            const cudaError_t instantiate = cudaGraphInstantiate(&exec, graph, 0);
                            (void) cudaGraphDestroy(graph);
                            graph = nullptr;
                            if (instantiate == cudaSuccess && exec != nullptr) {
                                const cudaError_t launch = cudaGraphLaunch(exec, s);
                                if (launch == cudaSuccess) {
                                    if (decode_graphs_.size() == kDecodeGraphCacheMax) {
                                        auto victim = std::prev(decode_graph_lru_.end());
                                        auto victim_entry = decode_graphs_.find(*victim);
                                        if (victim_entry != decode_graphs_.end()) {
                                            (void) cudaGraphExecDestroy(victim_entry->second.exec);
                                            decode_graphs_.erase(victim_entry);
                                        }
                                        decode_graph_lru_.erase(victim);
                                    }
                                    decode_graph_lru_.push_front(key);
                                    decode_graphs_.emplace(std::move(key),
                                                           DecodeGraphEntry{exec, decode_graph_lru_.begin(), current_snap});
                                    submitted = true;
                                } else {
                                    (void) cudaGraphExecDestroy(exec);
                                    ++decode_graph_fallbacks_;
                                    (void) cudaGetLastError();
                                    err.clear();
                                }
                            } else {
                                if (exec != nullptr) (void) cudaGraphExecDestroy(exec);
                                ++decode_graph_fallbacks_;
                                (void) cudaGetLastError();
                                err.clear();
                            }
                        } else {
                            if (graph != nullptr) (void) cudaGraphDestroy(graph);
                            ++decode_graph_fallbacks_;
                            (void) cudaGetLastError();
                            err.clear();
                        }
                    } else {
                        ++decode_graph_fallbacks_;
                        (void) cudaGetLastError();
                        err.clear();
                    }
                }
            }
        }
    }
    if (!submitted && !submit_pipeline()) return false;
    if (remote_profile_)
        profile_add_host(&RemoteExperts::profile_submit_us_,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - submit_start).count());
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    struct ReleaseReadLock {
        std::shared_lock<std::shared_mutex>& lock;
        ~ReleaseReadLock() { if (lock.owns_lock()) lock.unlock(); }
    } release{decode_cache_lock_};
    const bool client = bl_ != nullptr || seabraid_ != nullptr;
    const bool ok = finish_impl(out, err);
    if (client && remote_profile_) profile_report(true, false);
    return ok;
}

bool RemoteExperts::finish_impl(float* out, std::string& err) {
    if (bl_) return seabraid_helper_finish(out, err);
    if (seabraid_) return seabraid_finish(err);
    if (group_id_.empty()) return true;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
    if (RouteHist::get().on()) ms_own_ += std::chrono::duration<double, std::milli>(w0 - begin_end_).count();
    // Spin on the stream like PeerExperts::finish instead of the blocking sync: the layer waits for this helper
    // on the CPU pool's critical path, and a blocking sync's wake-up costs more than the helper's small batch
    // takes - on HIP especially, where the CUDA branch's cudaInitDevice(ScheduleSpin) does not exist and the
    // device keeps its default policy.  STRATA_REMOTE_SPIN=0 keeps the blocking sync (the same switch the CUDA
    // branch reads).
#if defined(STRATA_USE_HIP)   // HIP only: the CUDA branch's cudaInitDevice(ScheduleSpin) already makes the sync spin
    static const bool spin = [] {
        const char* v = std::getenv("STRATA_REMOTE_SPIN");
        return !(v != nullptr && v[0] == '0');
    }();
    if (spin) {
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!check(e, "finish", err, device_)) return false;
    } else if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) {
        return false;
    }
#else
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
#endif
    const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    ms_wait_ += wait_ms;
    if (remote_profile_) profile_add_host(&RemoteExperts::profile_wait_us_, wait_ms * 1000.0);
    if (remote_profile_ && !profile_collect_gpu(err)) return false;
    std::chrono::steady_clock::time_point accum_start;
    if (remote_profile_) accum_start = std::chrono::steady_clock::now();
    if (remote_opt_ && remote_opt_->active()) {
        remote_opt_->accumulate(*this);
        if (remote_profile_)
            profile_add_host(&RemoteExperts::profile_accum_us_,
                             std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - accum_start).count());
        return true;
    }
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, h_out_ + i * H, (size_t) H * sizeof(float));
    if (remote_profile_)
        profile_add_host(&RemoteExperts::profile_accum_us_,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - accum_start).count());
    return true;
}


// ---- v4 live re-tiering (D7): the helper applies the main engine's LOAD / SWAP ops to its own cache --------
bool RemoteExperts::tier_apply(const seabraid::TierWireOp& op, ExpertSource& source, std::string& err) {
    if (bl_ != nullptr) {
        err = "tier_apply is the HELPER side: the main engine drives re-tiering over the channel, not here";
        return false;
    }
    if (!tier_cache_lock_.owns_lock()) tier_cache_lock_ = std::unique_lock<std::shared_mutex>(cache_mu_);
    // A sealed cache refuses admits silently and ABORTS on a fill (sealed_write is [[noreturn]]), so it is
    // checked here rather than discovered by taking the helper process down.  Nothing seals the helper's
    // cache today -- the seal() calls are the main engine's -- and this keeps it that way loudly.
    if (cache_.sealed()) {
        err = "tier_apply: this cache is sealed; nothing can be admitted or filled after the startup fill";
        return false;
    }
    // Free capacity is reported to the policy as ONE number.  Per-layer admission would make it per layer,
    // and a single count would silently mis-plan, so refuse rather than plan against a fiction.
    if (cache_.per_layer_admission()) {
        err = "tier_apply: per-layer admission is on, so free capacity is per layer and a single free-slot "
              "count cannot describe it";
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    // Tier ops only change slot contents and host residency; preserve graphs whose baked buffers/sizes match.
    (void) invalidate_stale_decode_graphs(current_decode_graph_snapshot());

    int32_t slot = kNotResident;
    if (op.kind == seabraid::kTierLoad) {
        slot = cache_.admit(op.layer_new, op.expert_new);
        if (slot < 0) {
            err = "tier_apply: LOAD but the cache is full; ExpertCache never evicts, so there is no slot to take";
            return false;
        }
    } else if (op.kind == seabraid::kTierSwap) {
        // Cross-layer is representable on the wire and refused here: replace() moves a residency entry
        // WITHIN one layer, and a cross-layer move needs a relocate() the cache does not have.
        if (op.layer_old != op.layer_new) {
            err = "tier_apply: cross-layer SWAP is not implemented (ExpertCache::replace is same-layer)";
            return false;
        }
        slot = cache_.slot_of(op.layer_old, op.expert_old);
        if (slot < 0) { err = "tier_apply: SWAP but the displaced expert is not resident here"; return false; }
        if (tier_suspect_locked(op.layer_old, op.expert_old)) { err = "tier_apply: SWAP into a quarantined slot (an earlier copy into it failed)"; return false; }
    } else {
        err = "tier_apply: unknown op kind " + std::to_string((int) op.kind);
        return false;
    }

    // Size the copy against THIS SLOT.  With open_sized each slot is the blob size of the layer that claimed
    // it, so a bigger layer's expert would overrun into the next slot's weights -- silent corruption rather
    // than a fault.  Checked here independently of whatever the fill path does with its own clamp.
    const int64_t need = (int64_t) lay.blob_bytes(op.layer_new);
    const int64_t room = (int64_t) cache_.slot_room(slot);
    if (need > room) {
        err = "tier_apply: layer " + std::to_string(op.layer_new) + " needs " + std::to_string(need) +
              " bytes but slot " + std::to_string(slot) + " has room for " + std::to_string(room);
        return false;
    }
    const uint8_t* blob = source.blob(op.layer_new, op.expert_new);
    if (blob == nullptr) {
        err = "tier_apply: the source has no blob for layer " + std::to_string(op.layer_new) + " expert " +
              std::to_string(op.expert_new);
        return false;
    }
    // The cell whose slot this op writes: a SWAP writes the displaced expert's slot, a LOAD the one admit() just mapped.
    const int32_t wl = op.kind == seabraid::kTierSwap ? op.layer_old : op.layer_new;
    const int32_t we = op.kind == seabraid::kTierSwap ? op.expert_old : op.expert_new;
    if (!cache_.fill_slot(slot, blob, stream_, err, need)) {
        // The copy may have started: from here the slot is torn until proven otherwise (N-card ladder, fail closed).
        tier_quarantine(wl, we);
        return false;
    }
    tier_written_.emplace_back(wl, we);
    source.note_async_read(blob, stream_);   // #1237: the source must not free the host buffer mid-DMA
    // A LOAD's residency is already published by admit().  A SWAP's is not, and must not be until the bytes
    // have landed: a lookup in between would find the slot still holding the displaced expert's data.
    if (op.kind == seabraid::kTierSwap) tier_queued_.push_back(op);
    return true;
}

void RemoteExperts::tier_quarantine(int64_t layer, int64_t expert) {
    if (layer < 0 || expert < 0 || expert >= n_expert_ || cache_.slot_of(layer, expert) < 0) return;
    const size_t cells = layers_present_.size() * (size_t) n_expert_;
    if (tier_suspect_.size() != cells) tier_suspect_.assign(cells, 0);
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (i < tier_suspect_.size()) tier_suspect_[i] = 1;
}

bool RemoteExperts::tier_suspect_locked(int64_t layer, int64_t expert) const {
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return layer >= 0 && expert >= 0 && expert < n_expert_ && i < tier_suspect_.size() && tier_suspect_[i] != 0;
}

bool RemoteExperts::tier_sync(std::string& err) {
    std::unique_lock<std::shared_mutex> local_lock;
    if (!tier_cache_lock_.owns_lock()) local_lock = std::unique_lock<std::shared_mutex>(cache_mu_);
    struct UnlockTier {
        std::unique_lock<std::shared_mutex>& held;
        std::unique_lock<std::shared_mutex>& local;
        ~UnlockTier() {
            if (held.owns_lock()) held.unlock();
            if (local.owns_lock()) local.unlock();
        }
    } unlock{tier_cache_lock_, local_lock};
    DeviceScope scope(device_);
    // The copies did not complete (or could not be waited for), so every slot this round wrote may hold neither expert
    // whole.  The old code left the displaced experts published as resident on the ground that their data was still
    // there -- but a SWAP's fill writes into THAT slot (tier_apply), so after a failed copy it was not.  Quarantine each
    // written slot instead: published as holding nothing, never written again (N-card ladder, fail closed).
    auto fail = [&] {
        for (const auto& c : tier_written_) tier_quarantine(c.first, c.second);
        tier_written_.clear();
        tier_queued_.clear();
        return false;
    };
    if (!scope.ok) { err = scope.error(device_); return fail(); }
    // Preserve decode graphs across content-only tier rounds; wipe only entries whose baked buffers changed.
    (void) invalidate_stale_decode_graphs(current_decode_graph_snapshot());
    // Always drain, even with nothing queued: a LOAD leaves a fill in flight with no deferred replace, and
    // acking before it lands lets the main engine route to an expert whose bytes have not arrived.
    if (!check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize", err, device_)) return fail();
    for (const auto& op : tier_queued_) cache_.replace(op.layer_old, op.expert_old, op.expert_new);
    tier_queued_.clear();
    tier_written_.clear();
    return true;
}

bool RemoteExperts::tier_verify(int layer, int expert, const uint8_t* blob, std::string& err) {
    if (bl_ != nullptr || blob == nullptr) { err = "tier_verify: the HELPER side reads its own slot, with the bytes to compare"; return false; }
    std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const int32_t slot = cache_.slot_of(layer, expert);
    if (slot < 0) { err = "tier_verify: layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " is not resident"; return false; }
    const int64_t need = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer);
    if (cache_.verify_slot(slot, blob, err, need)) return true;
    tier_quarantine(layer, expert);   // the slot is torn: published as holding nothing, never written again (fail closed)
    return false;
}

// ---- seabraid: the tier lives in a helper process (another GPU vendor), reached over shared memory -------------
bool RemoteExperts::open_seabraid_mirrors(int slots, int64_t layers, int64_t experts,
                                         const std::vector<std::pair<int32_t, int32_t>>& ranked, size_t profile_entries,
                                         const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed,
                                         std::string& err, bool auto_size, const seabraid_hot_mirror::PlacementCaps& caps) {
    close();
    device_ = seabraid::kDeviceBase;
    n_expert_ = experts;
    return seabraid_open(slots, layers, experts, ranked, primary, source, claimed, err, auto_size, &caps, profile_entries);
}

bool RemoteExperts::seabraid_open(int slots, int64_t layers, int64_t experts,
                                 const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                                 ExpertSource& source, std::vector<uint8_t>& claimed, std::string& err, bool auto_size,
                                 const seabraid_hot_mirror::PlacementCaps* caps, size_t profile_entries) {
    if (slots <= 0 || ranked.empty() || layers <= 0 || experts <= 0 ||
        claimed.size() != (size_t) layers * (size_t) experts) {
        err = "seabraid: need ranked experts and a positive slot count"; device_ = -1; return false;
    }
    std::string name;
    if (!seabraid::channel_name(device_ - seabraid::kDeviceBase, name, err)) { device_ = -1; return false; }
    auto ch = std::make_unique<seabraid::Channel>();
    if (!ch->connect(name, H, CAP, layers, experts, (uint32_t) strata::kernels::kWindowMaxT, err)) {
        device_ = -1; return false;
    }
    seabraid::Header* hd = ch->header();
    bl_name_ = name;
    // D9a (identity race): Channel::create publishes the magic BEFORE the helper writes its identity and kHelperUp, so an
    // engine that attaches in between sees kNone.  That is "not ready yet", not a fault: wait for it, bounded.  120 s: the
    // helper's own start-up (model open, card benchmark) is what this covers; preflight() has already waited up to 60 s.
    if (!bl_wait([&] { return hd->state.load(std::memory_order_acquire) != seabraid::kNone; }, 120)) {
        err = "seabraid: the helper on " + name + " is not ready (state 0 after 120 s); restart seabraid-helper";
        device_ = -1; return false;
    }
    // D7 + D9b (liveness BEFORE state): the identity is bound to a process before the state word is read, because a helper that
    // is dead at start is the same fact as one lost a second after start whatever state its last engine left (kShutdown after a
    // graceful stop, kLoaded or kFailed after a SIGKILL), and refusing on the state first turned that fact into a dead engine (live run S9a).
    auto fail = [&](const std::string& msg) { err = msg; device_ = -1; watch_.reset(); return false; };
    auto absent = [&](const std::string& why) {
        if (caps) return fail("seabraid hot mirror: helper unavailable: " + why);
        watch_.reset();
        return seabraid_open_closed(std::move(ch), layers, experts, why);
    };
    {
        auto w = std::make_unique<seabraid::PeerWatch>();
        std::string why;
        if (!w->start(hd->helper_pid, hd->helper_start, why)) return absent(why);
        watch_ = std::move(w);
    }
    uint32_t st = hd->state.load(std::memory_order_acquire);   // the acquire: helper_pid/helper_start above are complete after it (D9)
    if (st == seabraid::kShutdown) {
        // A LIVE helper reads kShutdown for as long as its plan_over() takes to put kHelperUp back (helper_serve.cpp), so it is
        // waited for, bounded; a helper that dies meanwhile ends the wait through bl_wait and opens closed like any dead one.
        bl_wait([&] { return hd->state.load(std::memory_order_acquire) != seabraid::kShutdown; }, 30);
        if (bl_loss_code() != 0) return absent("it exited while the last engine's session was ending");
        st = hd->state.load(std::memory_order_acquire);
    }
    // kHelperUp: fresh.  kLoaded / kFailed: an earlier engine died without kShutdown; the helper reloads on a new plan.
    if (st != seabraid::kHelperUp && st != seabraid::kLoaded && st != seabraid::kFailed)
        return fail("seabraid: the helper is not ready for a plan (state " + std::to_string(st) + "); restart seabraid-helper");
    if (st != seabraid::kHelperUp) std::fprintf(stderr, "seabraid: the helper still held an earlier engine's plan; replacing it\n");
    // The same selection as the in-process tier: ranked order, nothing the primary or another tier holds.
    const auto& lay = strata::kernels::cpu::expert_layout();
    auto slot_bytes = [&](int32_t layer) -> uint64_t {
        return lay.native ? (lay.blob_bytes(layer) + 255) / 256 * 256 : lay.max_blob;
    };
    if (caps) {
        if (!caps->valid() || profile_entries == 0 || profile_entries > ranked.size() ||
            !lay.native || lay.n_layers != layers || lay.n_expert != experts || !remote_opt_ ||
            (hd->version != 11 && hd->version != seabraid::kVersion) || hd->engine != seabraid::kEngineQwen ||
            hd->spec_layers != 0 || hd->spec_files != 0)
            return fail("seabraid hot mirror: requires a frozen native profile and the named v11/v12 weighted helper");
        if (ch->limits().blob_max != (int64_t) lay.max_blob)
            return fail("seabraid hot mirror: helper and primary native blob sizes differ");
    }
    const uint64_t free_bytes = (uint64_t) (hd->free_gib * 1073741824.0);
    uint64_t needed = 0;
    std::vector<uint8_t> picked(claimed.size(), 0);
    int32_t* plan = ch->plan();
    int64_t count = 0;
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) >= 0 || claimed[index] || picked[index]) continue;
        const uint64_t bytes = slot_bytes(pair.first);
        if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
        plan[2 * count] = pair.first;
        plan[2 * count + 1] = pair.second;
        ++count;
        needed += bytes;
        picked[index] = 1;
        if (count >= slots) break;
    }
    if (count == 0) return fail("seabraid: no unclaimed expert fits the helper");
    namespace mirror = seabraid_hot_mirror;
    mirror::Placement placement;
    std::vector<uint8_t> requested_mirrors;
    const auto cell = [&](const mirror::ExpertId& id) { return (size_t) id.first * (size_t) experts + (size_t) id.second; };
    if (caps) {
        std::vector<mirror::ExpertId> legacy;
        legacy.reserve((size_t) count);
        for (int64_t i = 0; i < count; ++i) legacy.emplace_back(plan[2 * i], plan[2 * i + 1]);
        placement = mirror::place(std::span(ranked).first(profile_entries), legacy, (size_t) layers, *caps,
                                  [&](const mirror::ExpertId& id) {
                                      return id.second < experts && !claimed[cell(id)] && primary.slot_of(id.first, id.second) >= 0;
                                  }, slot_bytes);
        if (placement.replacements.empty())
            return fail("seabraid hot mirror: no same-layer replacement fits the caps while retaining an exclusive slot");
        requested_mirrors.assign(claimed.size(), 0);
        for (const auto& r : placement.replacements) {
            picked[cell(legacy[r.slot])] = 0;
            requested_mirrors[cell(r.mirror)] = picked[cell(r.mirror)] = 1;
            plan[2 * r.slot + 1] = r.mirror.second;  // same layer, so the legacy slot and aligned byte totals stand
        }
    }
    hd->plan_count = count;
    hd->plan_slots = count;
    hd->plan_auto = auto_size ? 1 : 0;
    hd->state.store(seabraid::kPlanReady, std::memory_order_release);
    std::fprintf(stderr, "seabraid: sent a plan of %lld experts (%.2f GiB) to %s; waiting for it to load\n",
                 (long long) count, (double) needed / 1073741824.0, seabraid::bounded_text(hd->helper_name, sizeof hd->helper_name).c_str());
    if (!bl_wait([&] { const uint32_t s2 = hd->state.load(std::memory_order_acquire);
                       return s2 == seabraid::kLoaded || s2 == seabraid::kFailed; }, 1800)) {
        // The helper died while it loaded (the watch fired) or never finished: a dead helper is a closed card (D7); only
        // the 30-minute timeout with a live helper is a refusal, because the card may still be loading.
        if (bl_loss_code() != 0) return absent("it exited while loading its plan");
        return fail("seabraid: the helper did not finish loading in 30 minutes");
    }
    if (hd->state.load() == seabraid::kFailed) return fail("seabraid helper: " + seabraid::bounded_text(hd->msg, sizeof hd->msg));
    std::vector<uint8_t> physical;
    if (caps) {
        auto reject_plan = [&](const std::string& why) {
            hd->state.store(seabraid::kShutdown, std::memory_order_release);
            return fail("seabraid hot mirror: " + why);
        };
        physical.assign(ch->held(), ch->held() + picked.size());
        if (hd->resident != count || !mirror::loaded_as_planned(picked, physical))
            return reject_plan("helper did not load the exact replacement plan");
        uint64_t seq = hd->blob_req_seq.load(std::memory_order_acquire);
        for (size_t at = 0; at < placement.replacements.size();) {
            const int n = (int) std::min<size_t>(seabraid::kBlobBatch, placement.replacements.size() - at);
            for (int i = 0; i < n; ++i) {
                const auto& id = placement.replacements[at + i].mirror;
                hd->blob_layer[i] = id.first;
                hd->blob_expert[i] = id.second;
            }
            const bool answered = seabraid_request_blobs(*ch, n, seq);
            if (bl_loss_code() != 0) return reject_plan("helper lost during native blob read-back");
            if (!answered) return reject_plan("native blob read-back timed out");
            if (!hd->blob_ok) return reject_plan("helper rejected native blob read-back");
            for (int i = 0; i < n; ++i) {
                const auto& [l, e] = placement.replacements[at + i].mirror;
                const uint8_t* native = source.blob_stable(l, e);
                if (!hd->blob_hit[i] || !native || std::memcmp(native, ch->blob(i), (size_t) lay.blob_bytes(l)) != 0)
                    return reject_plan("native blob read-back mismatch at layer " + std::to_string(l) +
                                       ", expert " + std::to_string(e));
            }
            at += (size_t) n;
        }
        if (bl_loss_code() != 0 || hd->state.load(std::memory_order_acquire) != seabraid::kLoaded)
            return reject_plan("helper lost its loaded plan before placement publication");
    }
    {
        std::unique_lock<std::shared_mutex> state_lock(bl_state_mu_);
        if (caps) {
            bl_held_ = std::move(physical);
            bl_mirror_ = std::move(requested_mirrors);
        } else {
            bl_held_.assign(ch->held(), ch->held() + (size_t) layers * (size_t) experts);
        }
        layers_present_.assign((size_t) layers, 0);
        for (int64_t l = 0; l < layers; ++l)
            for (int64_t e = 0; e < experts; ++e) {
                const size_t i = (size_t) l * (size_t) experts + (size_t) e;
                if (bl_held_[i] && (!caps || !bl_mirror_[i])) {
                    layers_present_[(size_t) l] = 1;
                    claimed[i] = 1;
                }
            }
    }
    bl_resident_ = hd->resident;
    bl_gib_ = hd->gib;
    owned_.resize(CAP);
    original_row_.reserve(CAP);
    computed_ = 0; launched_layers_ = 0; returned_bytes_ = full_row_bytes_ = 0;
    bl_seq_ = hd->req_seq.load(std::memory_order_acquire);
    bl_blob_seq_ = hd->blob_req_seq.load(std::memory_order_acquire);
    bl_pending_ = false;
    bl_version_ = hd->version;
    bl_req_shared_ = false;
    bl_resp_shared_ = false;
    {
        const auto sh_caps = strata::core::negotiate_shared_helper(
            strata::core::decode_shared_helper_enabled(), hd->version, hd->shared_cap, hd->shared_layers_mask);
        if (sh_caps.active) {
            bl_shared_cap_ = hd->shared_cap;
            bl_shared_layers_mask_ = sh_caps.mask;
            std::fprintf(stderr, "seabraid: decode shared-expert offload enabled on %s (v%u, shared_layers_mask=0x%llx)\n",
                         name.c_str(), hd->version, (unsigned long long) bl_shared_layers_mask_);
        } else {
            bl_shared_cap_ = 0;
            bl_shared_layers_mask_ = 0;
            if (sh_caps.v11_downgrade_note) {
                std::fprintf(stderr,
                             "seabraid: decode shared-expert offload requested, but helper on %s is v%u (shared_cap=%u); using primary shared path\n",
                             name.c_str(), hd->version, hd->shared_cap);
            }
        }
    }
    if (!caps) {   // the static path already checked the exact blob size before sending its plan
        int64_t need = 0;
        for (int64_t l = 0; l < layers; ++l) need = std::max<int64_t>(need, (int64_t) lay.blob_bytes(l));
        if (ch->limits().blob_max < need) return fail("seabraid: the helper's blob slots are smaller than this model's blobs");
    }
    bl_thread_ = std::this_thread::get_id();   // the fence asserts against this
    bl_ = std::move(ch);
    if (caps)
        std::fprintf(stderr, "seabraid hot mirror: static placement; physical=%lld exclusive=%lld verified_mirrors=%zu mirror_bytes=%llu\n",
                     (long long) count, (long long) (count - (int64_t) placement.replacements.size()),
                     placement.replacements.size(), (unsigned long long) placement.bytes);
    return true;
}

bool RemoteExperts::seabraid_open_closed(std::unique_ptr<seabraid::Channel> ch, int64_t layers, int64_t experts, const std::string& why) {
    // The channel stays mapped (close() writes kShutdown to it as to any other) but nothing is published to it: no plan, no
    // request.  The card holds nothing, so begin() owns nothing and every expert comes from RAM / the drive.
    std::fprintf(stderr, "seabraid: WARN: the helper on %s is gone (%s); this card starts closed and its experts come from RAM / the drive\n",
                 bl_name_.c_str(), why.c_str());
    {
        std::unique_lock<std::shared_mutex> state_lock(bl_state_mu_);
        bl_held_.assign((size_t) layers * (size_t) experts, 0);
        layers_present_.assign((size_t) layers, 0);
    }
    owned_.resize(CAP);
    original_row_.reserve(CAP);
    bl_resident_ = 0; bl_gib_ = 0; bl_pending_ = false;
    bl_version_ = 0; bl_shared_cap_ = 0; bl_shared_layers_mask_ = 0;
    bl_req_shared_ = false; bl_resp_shared_ = false;
    computed_ = 0; launched_layers_ = 0; returned_bytes_ = full_row_bytes_ = 0;
    bl_seq_ = ch->header()->req_seq.load(std::memory_order_acquire);
    bl_blob_seq_ = ch->header()->blob_req_seq.load(std::memory_order_acquire);
    bl_closed_ = 6;
    bl_thread_ = std::this_thread::get_id();
    bl_ = std::move(ch);
    return true;
}

seabraid_hot_mirror::HelperState RemoteExperts::hot_mirror_residency(int64_t layer, int64_t n_tok, int64_t k,
    const int32_t* ids, const int32_t* primary_res, seabraid_hot_mirror::Residency* residency) const {
    using seabraid_hot_mirror::HelperState;
    if (!bl_ || placement_view_ || !remote_opt_ || !remote_opt_->active() || remote_opt_->tokens_ != n_tok ||
        primary_res == nullptr || k != 10 || n_tok <= 1 || n_tok > strata::kernels::kWindowMaxT ||
        layer < 0 || (size_t) layer >= layers_present_.size()) return HelperState::Inactive;
    if (bl_pending_) return HelperState::Busy;
    if (bl_fenced_ || seabraid_closed() != 0) return HelperState::Fenced;
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    if (bl_mirror_.empty()) return HelperState::Inactive;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        residency[e] = {primary_res[base + e] >= 0, holds_locked(layer, e),
                        bl_mirror_[base + e] && physically_holds_locked(layer, e), 0};
    }
    return HelperState::Ready;
}

bool RemoteExperts::seabraid_helper_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                                  const int32_t* kind, const int32_t* primary_res, const uint8_t* helper_skip,
                                  std::string& err, seabraid_hot_mirror::Request* mirror) {
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != 10 || layer < 0 ||
        (size_t) layer >= layers_present_.size()) {
        err = "seabraid experts: invalid layer, routing width or window size";
        return false;
    }
    if (bl_fenced_) {   // a tier round is moving experts between slots; see seabraid_retier
        err = "seabraid experts: a layer request was published during a tier round";
        return false;
    }
    if (bl_pending_) {   // never overwrite a request in flight
        if (!seabraid_helper_finish(nullptr, err)) return false;
        // A request nobody collected was lost with its helper: its rows have no caller to compute them, so this is the old failure.
        if (bl_rows_lost_) { err = "seabraid experts: the request still in flight was lost with its helper"; return false; }
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    original_row_.clear();
    bl_rows_lost_ = false;
    bl_req_shared_ = false;
    bl_resp_shared_ = false;
    bl_mirror_reject_reply_ = bl_mirror_fault_exercised_ = false;
    // An idle death (or a loss the stager saw) is found here, at the engine thread's next request: close now, so layers_present_
    // is zero and this request owns nothing (D3: only this thread rewrites the held bitmaps).
    if (const int closed = seabraid_closed(); closed != 0 && bl_closed_.load(std::memory_order_relaxed) == 0)
        seabraid_lose(closed, closed == 3 ? "the helper on " + bl_name_ + " exited (found at the next layer request)"
                                         : "lost on the prompt path (logged there)");
    int32_t* sid = bl_->ids();
    if (mirror) mirror->submission = mirror->offer.confirm_submission(false, {});
    {
        std::shared_lock<std::shared_mutex> state_lock(bl_state_mu_);
        if (!layers_present_[(size_t) layer]) return true;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            sid[i] = -1;
            if ((kind && kind[i] != -1) || (helper_skip && helper_skip[i]) || e < 0 || e >= n_expert_ ||
                (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
            if (!holds_locked(layer, e)) continue;
            owned_[(size_t) i] = 1;
            sid[i] = e;
            original_row_.push_back((int32_t) i);
        }
        if (mirror && !original_row_.empty() && !bl_mirror_.empty() && !placement_view_ &&
            kind && primary_res && remote_opt_ && remote_opt_->active() && remote_opt_->tokens_ == n_tok) {
            std::array<uint8_t, CAP> staged;
            std::copy_n(owned_.data(), n, staged.data());
            const size_t base = (size_t) layer * (size_t) n_expert_;
            for (const int32_t i : mirror->offer.mirror_rows) {
                if (i < 0 || i >= n || kind[i] != 0 || (helper_skip && helper_skip[i])) continue;
                const int32_t e = ids[i];
                if (e >= 0 && e < n_expert_ && primary_res[base + e] >= 0 && bl_mirror_[base + e] &&
                    physically_holds_locked(layer, e)) staged[i] = 1;
            }
            const auto verified = mirror->offer.confirm_submission(true, {staged.data(), (size_t) n});
            if (verified.exact) {
                // The exact staged mask is the source of the wire IDs, weights and owns(). On a mismatch
                // nothing mixed is posted: retain the untouched legacy-exclusive claim in this same begin.
                std::copy_n(staged.data(), n, owned_.data());
                original_row_.clear();
                for (int32_t i = 0; i < n; ++i) {
                    sid[i] = staged[i] ? ids[i] : -1;
                    if (staged[i]) original_row_.push_back(i);
                }
                mirror->submission = verified;
                bl_mirror_reject_reply_ = mirror->reject_reply;
            }
        }
    }
    if (original_row_.empty()) {
        if (remote_profile_) profile_record_layer(true, 0, n_tok);
        return true;
    }
    std::memcpy(bl_->x(), x, (size_t) n_tok * H * sizeof(float));
    seabraid::Header* hd = bl_->header();
    // --remote-expert-opt: ask the helper for ONE weighted row per token instead of one row per pick.  WHY here: the
    // reducer of record stays RemoteExpertOpt (accumulate/combine), exactly as for an in-process helper GPU; only where the
    // weighted sum is computed moves, to the helper's card, so the PCIe return and the shm copies shrink by ~k/owned-per-token.
    // The weights are the router's own (verify.cpp publishes h_w_ = the w_ that moe_combine applies to the primary's rows),
    // so helper-side sum(w * row) is the sum the primary would have formed.  Inactive (prefill, no begin()): per-pick, as before.
    bl_per_token_ = remote_opt_ != nullptr && remote_opt_->active();
    if (bl_per_token_) {
        if (remote_opt_->tokens_ != n_tok) {   // accumulate() sums remote_opt_->tokens_ rows; a different n_tok would mis-add
            err = "seabraid experts: --remote-expert-opt window of " + std::to_string(remote_opt_->tokens_) +
                  " tokens but a request for " + std::to_string(n_tok);
            bl_per_token_ = false;
            return false;
        }
        float* wt = bl_->weights();
        for (int64_t i = 0; i < n; ++i) wt[i] = sid[i] >= 0 ? remote_opt_->weights_[i] : 0.0f;   // (0 for the picks that are not the helper's)
        bl_ntok_ = n_tok;
    }
    hd->out_mode = bl_per_token_ ? seabraid::kOutPerToken : seabraid::kOutPerPick;
    hd->out_rows = -1;   // a stale count from the previous request must never pass the check in seabraid_helper_finish()
    const bool already_sh = remote_opt_ != nullptr && remote_opt_->shared_computed();
    const bool graph_allows_sh = remote_opt_ == nullptr || remote_opt_->shared_allowed();
    const bool req_shared = strata::core::should_request_shared_expert(
        strata::core::decode_shared_helper_enabled(),
        bl_version_ >= 12 && bl_shared_cap_ == seabraid::kSharedCapDecode,
        bl_shared_layers_mask_, layer, bl_per_token_, /*will_submit=*/true, already_sh, graph_allows_sh) &&
        (2 * n_tok <= CAP);
    bl_req_shared_ = req_shared;
    hd->req_flags = req_shared ? seabraid::kReqSharedExpert : 0u;
    hd->resp_flags = 0u;
    bl_npick_ = n;
    hd->layer = layer; hd->n_tok = n_tok; hd->k = k;
    hd->req_seq.store(++bl_seq_, std::memory_order_release);
    bl_pending_ = true;
    computed_ += (int64_t) original_row_.size();
    ++launched_layers_;
    if (remote_profile_) profile_record_layer(true, (int64_t) original_row_.size(), n_tok);
    returned_bytes_ += (uint64_t) (bl_per_token_ ? bl_ntok_ : (int64_t) original_row_.size()) * H * sizeof(float);
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::seabraid_helper_finish(float* out, std::string& err) {
    if (!bl_pending_) { bl_resp_shared_ = false; return true; }
    const auto w0 = std::chrono::steady_clock::now();
    if (RouteHist::get().on()) ms_own_ += std::chrono::duration<double, std::milli>(w0 - begin_end_).count();
    seabraid::Header* hd = bl_->header();
    // FAIL OPEN FOR THE ENGINE, CLOSED FOR THE CARD (D6): every unusable answer - the helper exited, missed the deadline,
    // reported an error or echoed the wrong shape - closes the card and returns true with rows_lost() set, so the caller
    // computes the rows itself.  Before, each of these returned false, and the serve loop ended the engine (exit code 1).
    if (!bl_wait([&] { return hd->resp_seq.load(std::memory_order_acquire) == bl_seq_; }, bl_deadline_s_)) {
        const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        ms_wait_ += wait_ms;
        if (remote_profile_) profile_add_host(&RemoteExperts::profile_wait_us_, wait_ms * 1000.0);
        if (const int lost = bl_loss_code(); lost != 0)
            seabraid_lose(lost, "the helper on " + bl_name_ + " exited with layer " + std::to_string(hd->layer) + " in flight");
        else
            seabraid_lose(4, "the helper on " + bl_name_ + " did not answer layer " + std::to_string(hd->layer) + " within " +
                            std::to_string((long long) bl_deadline_s_) + " s");
        return true;
    }
    bl_pending_ = false;
    const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    ms_wait_ += wait_ms;
    if (remote_profile_) profile_add_host(&RemoteExperts::profile_wait_us_, wait_ms * 1000.0);
    if (!hd->ok) { seabraid_lose(5, "seabraid helper: " + seabraid::bounded_text(hd->err, sizeof hd->err)); return true; }
    if (out != nullptr) seabraid_accept_rows(out);
    return true;
}

void RemoteExperts::seabraid_copy_reply() {
    // Copy only rows the protocol defines. A helper leaves unowned per-pick rows untouched.
    const size_t count = bl_per_token_ ? (size_t) (bl_resp_shared_ ? 2 * bl_ntok_ : bl_ntok_) : original_row_.size();
    bl_reply_.resize(count * H);
    if (bl_per_token_) {
        std::memcpy(bl_reply_.data(), bl_->out(), bl_reply_.size() * sizeof(float));
    } else {
        for (size_t i = 0; i < count; ++i)
            std::memcpy(bl_reply_.data() + i * H, bl_->out() + (size_t) original_row_[i] * H, H * sizeof(float));
    }
}

void RemoteExperts::seabraid_accept_rows(float* out) {
    const auto* hd = bl_->header();
    const int32_t mode = bl_per_token_ ? seabraid::kOutPerToken : seabraid::kOutPerPick;
    if (bl_per_token_) {
        const auto col = strata::core::collect_shared_expert_rows(
            bl_req_shared_, hd->resp_flags, /*rows_lost=*/false, bl_ntok_, hd->out_mode, hd->out_rows, true);
        if (!col.ok) {
            bl_resp_shared_ = false;
            seabraid_lose(5, "seabraid helper: answered mode " + std::to_string(hd->out_mode) + " with " + std::to_string(hd->out_rows) +
                            " rows; expected mode " + std::to_string(mode) + " with " + std::to_string(col.expected_rows) + " rows");
            return;
        }
        bl_resp_shared_ = col.helper_computed_shared;
    } else {
        bl_resp_shared_ = false;
        if (hd->out_mode != mode || hd->out_rows != bl_npick_) {
            seabraid_lose(5, "seabraid helper: answered mode " + std::to_string(hd->out_mode) + " with " + std::to_string(hd->out_rows) +
                            " rows; expected mode " + std::to_string(mode) + " with " + std::to_string(bl_npick_) + " rows");
            return;
        }
    }
    seabraid_copy_reply();
    // Validate the same snapshot we publish: a late bad row must leave sums, masks and per-pick outputs untouched for CPU replay.
    if (!seabraid::all_finite(bl_reply_.data(), bl_reply_.size())) {
        bl_resp_shared_ = false;
        seabraid_lose(5, "seabraid helper: non-finite decode result");
        return;
    }
    if (bl_mirror_reject_reply_) {
        bl_resp_shared_ = false;
        bl_mirror_fault_exercised_ = bl_rows_lost_ = true;
        return;
    }
    std::chrono::steady_clock::time_point accum_start;
    if (remote_profile_) accum_start = std::chrono::steady_clock::now();
    if (bl_per_token_) {
        remote_opt_->accumulate(bl_reply_.data(), *this);
    } else {
        for (size_t i = 0; i < original_row_.size(); ++i)
            std::memcpy(out + (size_t) original_row_[i] * H, bl_reply_.data() + i * H, H * sizeof(float));
    }
    if (remote_profile_)
        profile_add_host(&RemoteExperts::profile_accum_us_,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - accum_start).count());
}


bool RemoteExperts::seabraid_retier(const seabraid::TierWireOp* ops, int32_t n, uint8_t* res,
                                   std::vector<uint8_t>* claimed, std::string& err) {
    return seabraid_round(ops, ops, n, res, claimed, err);
}

bool RemoteExperts::seabraid_retier_blob(const seabraid::TierWireOp& op, const uint8_t* bytes, size_t n, uint8_t& res, std::string& err) {
    if (!bl_) { err = "seabraid retier: no helper channel is open"; return false; }
    if (!bl_mirror_.empty()) { err = "seabraid retier: static hot mirror session"; return false; }
    if (op.kind != seabraid::kTierSwap && op.kind != seabraid::kTierSwapBlob) { err = "seabraid retier: a blob round carries one swap"; return false; }
    if (op.layer_old != op.layer_new || op.layer_new < 0 || (size_t) op.layer_new >= layers_present_.size()) {
        err = "seabraid retier: a blob swap is same-layer and inside the model"; return false;
    }
    const size_t need = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(op.layer_new);
    if (bytes == nullptr || n != need || (int64_t) need > bl_->limits().blob_max) {
        err = "seabraid retier: the blob is " + std::to_string((unsigned long long) n) + " bytes; layer " + std::to_string(op.layer_new) +
              " needs " + std::to_string((unsigned long long) need) + " and a channel slot holds " + std::to_string((long long) bl_->limits().blob_max);
        return false;
    }
    // Slot 0 is also the prompt path's (copy_cached_blobs): read_mu_ keeps a stager from overwriting it until the round is acked.
    std::lock_guard<std::mutex> lock(read_mu_);
    seabraid::TierWireOp wire = op, plain = op;
    wire.kind = seabraid::kTierSwapBlob; wire.blob_slot = 0; wire.helper = 0;
    plain.kind = seabraid::kTierSwap; plain.blob_slot = 0;
    uint8_t r = seabraid::kTierPending;
    // A closed card is refused before the slot is written (seabraid_round refuses it too, after the write, so this one saves the copy).
    if (seabraid_closed() != 0) { err = "seabraid retier: this card is CLOSED (an earlier round timed out, tore a slot, or its helper is gone)"; return false; }
    std::memcpy(bl_->blob(0), bytes, need);
    const bool ok = seabraid_round(&wire, &plain, 1, &r, nullptr, err);
    res = r;
    return ok;
}

bool RemoteExperts::seabraid_retier_file(const seabraid::TierWireOp& op, const seabraid::FileRef& ref, const uint64_t* file_size,
                                        int32_t file_count, uint8_t& res, std::string& err) {
    if (!bl_) { err = "seabraid retier: no helper channel is open"; return false; }
    if (!bl_mirror_.empty()) { err = "seabraid retier: static hot mirror session"; return false; }
    if (op.kind != seabraid::kTierSwap && op.kind != seabraid::kTierSwapFile) { err = "seabraid retier: a file round carries one swap"; return false; }
    if (op.layer_old != op.layer_new || op.layer_new < 0 || (size_t) op.layer_new >= layers_present_.size()) {
        err = "seabraid retier: a file swap is same-layer and inside the model"; return false;
    }
    if (bl_->header()->file_io == seabraid::kFileIoOff) { err = "seabraid retier: this helper serves no file moves (file_io 0)"; return false; }
    // The same validation the helper runs, before anything is written: a ref the helper would refuse never reaches the channel.
    std::string why;
    const int64_t need = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(op.layer_new);
    if (!seabraid::file_ref_valid(ref, file_size, file_count, need, bl_->limits().blob_max, why)) { err = "seabraid retier: " + why; return false; }
    std::lock_guard<std::mutex> lock(read_mu_);   // slot 0 is also the prompt path's, as for a blob swap
    seabraid::TierWireOp wire = op, plain = op;
    wire.kind = seabraid::kTierSwapFile; wire.blob_slot = 0; wire.helper = 0;
    plain.kind = seabraid::kTierSwap; plain.blob_slot = 0;
    uint8_t r = seabraid::kTierPending;
    if (seabraid_closed() != 0) { err = "seabraid retier: this card is CLOSED (an earlier round timed out, tore a slot, or its helper is gone)"; return false; }
    if (!seabraid::file_ref_to(bl_->blob(0), bl_->limits().blob_max, ref)) { err = "seabraid retier: a channel blob slot cannot hold a FileRef"; return false; }
    const bool ok = seabraid_round(&wire, &plain, 1, &r, nullptr, err);
    res = r;
    return ok;
}

bool RemoteExperts::seabraid_round(const seabraid::TierWireOp* ops, const seabraid::TierWireOp* plain, int32_t n, uint8_t* res,
                                  std::vector<uint8_t>* claimed, std::string& err) {
    if (!bl_) { err = "seabraid retier: no helper channel is open"; return false; }
    if (!bl_mirror_.empty()) { err = "seabraid retier: static hot mirror session"; return false; }
    if (ops == nullptr || n <= 0 || n > seabraid::kTierMaxOps) {
        err = "seabraid retier: " + std::to_string((long long) n) + " ops, but a round carries 1.." +
              std::to_string((long long) seabraid::kTierMaxOps);
        return false;
    }
    // ENGINE THREAD ONLY.  This reads and clears bl_pending_, which is a plain bool with no synchronisation,
    // and it is CHECKED rather than commented because a comment has no way to fail.
    if (std::this_thread::get_id() != bl_thread_) {
        err = "seabraid retier: called off the engine thread, whose request state it modifies unsynchronised";
        return false;
    }
    if (bl_fenced_) { err = "seabraid retier: re-entered while a tier round was already open"; return false; }
    if (seabraid_closed() != 0) { err = "seabraid retier: this card is CLOSED (an earlier round timed out, tore a slot, or its helper is gone)"; return false; }

    // (1) Drain.  A request still in flight would be answered out of a slot that is about to move, and that
    // reply is well-formed and numerically wrong -- nothing in the protocol can detect it.
    if (bl_pending_ && !seabraid_helper_finish(nullptr, err)) return false;
    if (seabraid_closed() != 0) { err = "seabraid retier: the drained request closed this card"; return false; }

    // (2) Close admission for the duration, on every exit path including the error ones.
    bl_fenced_ = true;
    struct Reopen { bool* flag; ~Reopen() { *flag = false; } } reopen{&bl_fenced_};

    const uint64_t seq = bl_->tier_submit(ops, n);
    bl_tier_seq_ = seq;
    if (!bl_wait([&] { return bl_->tier_done(seq); }, 60)) {
        const int lost = bl_loss_code();   // 3: the helper exited during the round; 1: it is alive and did not answer
        err = lost != 0 ? "seabraid retier: the helper exited during tier round " + std::to_string((unsigned long long) seq)
                        : "seabraid retier: the helper did not finish tier round " +
                          std::to_string((unsigned long long) seq) + " within 60 s";
        // FAIL CLOSED.  The Reopen above reopens admission on this return, and before this line it did so with
        // bl_held_ unchanged while the helper might still be applying the round: the next request routed from a
        // stale view and a well-formed wrong row was the result (N-card ladder review).  Now the card routes nothing.
        seabraid_close(lost != 0 ? lost : 1, err);
        return false;
    }

    // (3) Per-op results first, before anything is believed about residency.
    seabraid::Header* hd = bl_->header();
    if (hd->tier_n != n) {
        if (res != nullptr) std::fill_n(res, n, (uint8_t) seabraid::kTierPending);
        err = "seabraid retier: helper echoed a different operation count";
        seabraid_close(1, err);
        return false;
    }
    if (res != nullptr) std::copy_n(hd->tier_res, n, res);
    const bool ok = hd->tier_ok != 0;
    const std::string why = ok ? std::string() : seabraid::bounded_text(hd->tier_err, sizeof hd->tier_err);

    // (4) Refresh the local view from the helper's, WHATEVER the outcome: a partly applied round still moved
    // experts, so bailing out early would leave this engine routing to slots that no longer hold them.
    bool stale = false;
    std::string stale_why;
    {
        std::unique_lock<std::shared_mutex> state_lock(bl_state_mu_);
        const size_t cells = layers_present_.size() * (size_t) n_expert_;
        if (cells > 0 && bl_held_.size() == cells) {
            const std::vector<uint8_t> prev = bl_held_;
            std::memcpy(bl_held_.data(), bl_->held(), cells);
            const bool publish = claimed != nullptr && claimed->size() == cells;
            for (size_t l = 0; l < layers_present_.size(); ++l) {
                uint8_t any = 0;
                for (size_t e = 0; e < (size_t) n_expert_; ++e) {
                    const size_t i = l * (size_t) n_expert_ + e;
                    any |= bl_held_[i];
                    if (publish && prev[i] != bl_held_[i]) (*claimed)[i] = bl_held_[i];
                }
                layers_present_[l] = any;
            }
        }
        // The adopted bitmap must match the helper's reported round before it can guide another request.
        if (cells > 0 && bl_held_.size() == cells) {
            uint8_t rr[seabraid::kTierMaxOps];
            for (int32_t i = 0; i < n; ++i) rr[i] = hd->tier_res[i];
            stale = !seabraid::tier_residency_consistent(bl_held_.data(), (int64_t) layers_present_.size(),
                                                         n_expert_, plain, rr, n, stale_why);
        }
    }
    if (stale) {
        err = "seabraid retier: helper residency is STALE after an applied round (" + stale_why + ")";
        seabraid_close(2, err);
        return false;
    }
    // A FAILED op started a copy into a slot that did not complete, so the card closes.
    for (int32_t i = 0; i < n; ++i)
        if (hd->tier_res[i] == (uint8_t) seabraid::kTierFailed) {
            err = "seabraid retier: op " + std::to_string(i) + " FAILED after its copy started" + (why.empty() ? std::string() : ": " + why);
            seabraid_close(2, err);
            return false;
        }

    // (5) Only now move the epoch.  It advertises a placement this engine has already adopted, so a request
    // published after it cannot be describing the old one.
    bl_->bump_epoch();

    if (!ok) {
        err = "seabraid retier: the helper refused at least one op" +
              (why.empty() ? std::string() : ": " + why);
        return false;
    }
    return true;
}

void RemoteExperts::seabraid_close(int why, const std::string& msg) {
    if (bl_closed_.exchange(why) != 0) return;
    // Nothing is routed to this card from here on: holds() says no, no layer is present, the prompt path lends
    // nothing, seabraid_retier refuses.  Its experts are served from RAM / the drive -- slower, never wrong.
    pf_dead_.store(true, std::memory_order_release);
    bl_shared_cap_ = 0;
    bl_shared_layers_mask_ = 0;
    bl_req_shared_ = false;
    bl_resp_shared_ = false;
    {
        std::unique_lock<std::shared_mutex> state_lock(bl_state_mu_);
        std::fill(bl_held_.begin(), bl_held_.end(), 0);
        std::fill(bl_mirror_.begin(), bl_mirror_.end(), 0);
        std::fill(layers_present_.begin(), layers_present_.end(), 0);
    }
    if (bl_) bl_->bump_epoch();
    static const char* const kWhy[] = {"open", "tier round timed out", "torn slot or stale residency", "helper exited",
                                       "layer deadline missed", "helper error or bad echo", "helper gone at start"};
    std::fprintf(stderr, "seabraid: card CLOSED (%s): %s; its experts now come from RAM / the drive for the rest of this session\n",
                 why >= 1 && why <= 6 ? kWhy[why] : "unknown", msg.c_str());
}

void RemoteExperts::seabraid_lose(int why, const std::string& msg) {
    seabraid_close(why, msg);
    bl_pending_ = false;                          // the request is over: nothing will answer it
    bl_resp_shared_ = false;
    bl_rows_lost_ = !original_row_.empty();       // and its rows were never delivered: the caller computes them (owns(i) still names them)
}

uint64_t RemoteExperts::shared_layers_mask() const noexcept {
    if (!bl_ || seabraid_closed() != 0 || bl_version_ < 12 || bl_shared_cap_ != seabraid::kSharedCapDecode) return 0ULL;
    return bl_shared_layers_mask_;
}

bool RemoteExperts::shared_layer_offloadable(int64_t layer) const noexcept {
    if (!strata::core::decode_shared_helper_enabled()) return false;
    const uint64_t mask = shared_layers_mask();
    if (!strata::core::shared_layer_in_mask(mask != 0, mask, layer)) return false;
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    return (size_t) layer < layers_present_.size() && layers_present_[(size_t) layer] != 0;
}

int RemoteExperts::bl_loss_code() const {
    const int off = bl_off_.load(std::memory_order_acquire);
    return off != 0 ? off : (watch_ && watch_->lost() ? 3 : 0);
}

void RemoteExperts::bl_note_loss(int why, const std::string& msg) {
    int none = 0;
    if (bl_off_.compare_exchange_strong(none, why, std::memory_order_acq_rel))   // first loss only: one log line
        std::fprintf(stderr, "seabraid: %s; the engine thread closes the card at its next layer request\n", msg.c_str());
}

int64_t RemoteExperts::seabraid_free_slots() const {
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    int64_t held = 0;
    for (const uint8_t v : bl_held_) held += v != 0;
    return bl_resident_ > held ? bl_resident_ - held : 0;
}

int64_t RemoteExperts::resident_without_mirrors() const {
    std::shared_lock<std::shared_mutex> lock(bl_state_mu_);
    if (bl_mirror_.empty()) return resident();
    if (seabraid_closed() != 0) return 0;
    return bl_resident_ - std::count(bl_mirror_.begin(), bl_mirror_.end(), uint8_t{1});
}

bool RemoteExperts::seabraid_request_blobs(seabraid::Channel& ch, int count, uint64_t& seq) {
    auto* hd = ch.header();
    hd->blob_n = count;
    const uint64_t want = ++seq;
    hd->blob_req_seq.store(want, std::memory_order_release);
    return bl_wait([&] { return hd->blob_resp_seq.load(std::memory_order_acquire) == want; }, bl_deadline_s_);
}

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (bl_) {   // seabraid: ask the helper process to copy them from its VRAM into the channel, 16 at a time
        if (seabraid_closed() != 0) return true;   // a closed card lends nothing: all misses
        std::lock_guard<std::mutex> lock(read_mu_);
        seabraid::Header* hd = bl_->header();
        const auto& lay = strata::kernels::cpu::expert_layout();
        size_t at = 0;
        while (at < n) {
            int nb = 0;
            size_t idx[seabraid::kBlobBatch];
            for (; at < n && nb < seabraid::kBlobBatch; ++at) {
                if (dst[at] == nullptr || !holds(layers[at], experts[at])) continue;
                hd->blob_layer[nb] = layers[at]; hd->blob_expert[nb] = experts[at]; idx[nb] = at; ++nb;
            }
            if (nb == 0) break;
            if (!seabraid_request_blobs(*bl_, nb, bl_blob_seq_)) {
                // A lost helper or a missed deadline is a closed card and all misses, not an error: the prompt falls back to
                // the file source for these blobs (it used to fail the prompt and, through it, the engine).
                const int lost = bl_loss_code();
                const std::string msg = lost != 0 ? "the helper on " + bl_name_ + " exited during a cache read"
                                                  : "the helper on " + bl_name_ + " did not answer a cache read within " +
                                                    std::to_string((long long) bl_deadline_s_) + " s";
                // This runs on the prompt path's stager threads as well as the engine thread, and only the engine thread may
                // rewrite the held bitmaps (D3): the engine thread closes here, any other thread records the loss for it.
                if (std::this_thread::get_id() == bl_thread_) seabraid_close(lost != 0 ? lost : 4, msg);
                else bl_note_loss(lost != 0 ? lost : 4, msg);
                std::fill(hit, hit + n, 0);
                return true;
            }
            for (int i = 0; i < nb; ++i)
                if (hd->blob_hit[i]) {
                    std::memcpy(dst[idx[i]], bl_->blob(i), (size_t) lay.blob_bytes(layers[idx[i]]));
                    hit[idx[i]] = 1;
                }
            if (!hd->blob_ok) { err = "seabraid: the helper's cache read failed"; return false; }
        }
        return true;
    }
    if (device_ < 0 || read_stream_ == nullptr || n == 0) return true;
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    std::lock_guard<std::mutex> lock(read_mu_);
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0 || tier_suspect_locked(layers[i], experts[i])) continue;   // a quarantined slot is never lent
#if defined(STRATA_HAVE_Q4S)
        const size_t bytes = (size_t) lay.blob_bytes(layers[i], experts[i]);
#else
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
#endif
        if (!check(cudaMemcpyAsync(dst[i], cache_.device_slot(slot), bytes, cudaMemcpyDeviceToHost, read_stream_),
                   "cache read", err, device_)) {
            // Nothing may still be writing a caller's buffer when this returns.  If the drain succeeds, the
            // hits queued before the failure are complete and the caller may keep them; if it does not,
            // forget every hit and let the caller refill all of them from its fallback.
            if (cudaStreamSynchronize(read_stream_) != cudaSuccess) std::fill(hit, hit + n, 0);
            return false;
        }
        hit[i] = 1;
        queued = true;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        std::fill(hit, hit + n, 0);   // a failed wait means no copied buffer may be trusted
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
#if defined(STRATA_HAVE_Q4S)
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert),
#else
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer),
#endif
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

bool RemotePrefillSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (helpers_.empty() || n == 0) return fallback_.copy_blobs(layers, experts, dst, n);
    thread_local std::vector<int32_t> hl, he;
    thread_local std::vector<uint8_t*> hd;
    thread_local std::vector<size_t> idx;
    thread_local std::vector<uint8_t> got;
    thread_local std::vector<uint8_t> served;
    thread_local std::vector<int32_t> ml, me;
    thread_local std::vector<uint8_t*> md;
    thread_local std::vector<int> which;
    which.assign(n, -1);
    served.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        for (size_t k = 0; k < helpers_.size(); ++k)
            if (helpers_[k]->holds(layers[i], experts[i])) { which[i] = (int) k; break; }
    }
    // One stream batch per helper, so several hits pay one wait; the misses go to the file source in one
    // call, which keeps its own batched-read merging for them.
    uint64_t blobs = 0, bytes = 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t k = 0; k < helpers_.size(); ++k) {
        hl.clear(); he.clear(); hd.clear(); idx.clear();
        for (size_t i = 0; i < n; ++i)
            if (which[i] == (int) k) {
                hl.push_back(layers[i]); he.push_back(experts[i]); hd.push_back(dst[i]); idx.push_back(i);
            }
        if (hl.empty()) continue;
        got.assign(hl.size(), 0);
        std::string err;
        if (!helpers_[k]->copy_cached_blobs(hl.data(), he.data(), hd.data(), hl.size(), got.data(), err)) warn(err);
        for (size_t j = 0; j < got.size(); ++j)
            if (got[j]) {
                served[idx[j]] = 1;
                ++blobs;
#if defined(STRATA_HAVE_Q4S)
                bytes += lay.blob_bytes(hl[j], he[j]);
#else
                bytes += lay.blob_bytes(hl[j]);
#endif
            }
    }
    if (blobs != 0) {
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    ml.clear(); me.clear(); md.clear();
    for (size_t i = 0; i < n; ++i)
        if (!served[i]) { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
    if (ml.empty()) return true;
    return fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}
} // namespace strata::core
