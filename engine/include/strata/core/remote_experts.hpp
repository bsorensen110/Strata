#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/private_decode_policy.hpp"
#include "strata/seabraid/channel.hpp"
#include "strata/core/remote_prefill.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <memory>

#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seabraid { class PeerWatch; }
namespace seabraid::strata_adapter { class ExecutorView; class QwenDecodeTier; }

#if defined(STRATA_HYBRID)
extern "C" int strata_hybrid_is_hip_device(int ordinal);
extern "C" int strata_hybrid_hip_index(int ordinal);
#endif

namespace strata::core {
class RemoteExpertOpt;

/// D4 (STRATA_PREFILL_REMOTE_COMPUTE) prompt-read modes:
///   Off (0):       D4 prompt path off entirely.
///   Model (1):     per-chunk byte/time model decides compute vs lend.
///   Always (2):    compute every eligible chunk (arms).
///   NoCompute (3): prompt compute on the expert card is OFF; every prompt chunk reads locally and lends.
///                  Keeps the helper's DECODE tier and batch/concurrent-read admission intact.  The helper's
///                  --prefill-tokens host RAM is then unused (reclaiming it means restarting the helper with 0).
enum class D4PfMode : int { Off = 0, Model = 1, Always = 2, NoCompute = 3 };

inline constexpr bool d4_path2_admission_required(D4PfMode mode) noexcept {
    return mode != D4PfMode::Off;
}

inline constexpr bool d4_prompt_compute_enabled(D4PfMode mode) noexcept {
    return mode == D4PfMode::Model || mode == D4PfMode::Always;
}

inline constexpr D4PfMode d4_pf_mode_from_env(int raw) noexcept {
    switch (raw) {
        case 0: return D4PfMode::Off;
        case 1: return D4PfMode::Model;
        case 2: return D4PfMode::Always;
        case 3: return D4PfMode::NoCompute;
        default: return D4PfMode::Model;
    }
}

struct SeabraidFileFacts {
    int32_t io = 0, count = 0;
    uint64_t table_id = 0, direct_bytes = 0, buffered_bytes = 0, reads = 0;
};

struct FusedNativeReduceSpec {
    bool remote_fused = false;
    bool reduce = false;
    bool native = false;
    bool zero_copy = false;
    int64_t n_tok = 0;
    size_t groups = 0;
    int d_type = -1;
    bool is_hip = false;
    bool is_metal = false;
};

inline constexpr bool fused_native_reduce_type_ok(int d_type) noexcept {
    return d_type == 7 || d_type == 8;
}

inline constexpr bool fused_native_reduce_eligible(const FusedNativeReduceSpec& s) noexcept {
    return !s.is_hip && !s.is_metal &&
           s.remote_fused && s.reduce && s.native && !s.zero_copy &&
           s.n_tok > 0 && s.n_tok <= strata::kernels::kWindowMaxT &&
           s.groups > 0 && s.groups <= 16 &&
           fused_native_reduce_type_ok(s.d_type);
}

namespace seabraid_hot_mirror {
enum class HelperState;
struct PlacementCaps;
struct Request;
struct Residency;
}

/// A static, profile-filled expert tier on another CUDA device. CUDA0 keeps all
/// dense weights and state; results return through the existing pinned CPU rows.
class RemoteExperts {
public:
    RemoteExperts();   // out of line: watch_ holds a PeerWatch, complete only in remote_experts.cpp
    ~RemoteExperts();
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    /// Initialise the device before the host expert arena registers
    /// tens of GiB of portable mapped memory with CUDA.
    static bool preflight(int device, double& free_gib, std::string& err);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err, bool auto_size = false);
    bool open_seabraid(const char* helper, const std::string& pack, const std::string& native,
                       int slots, int64_t layers, int64_t experts,
                       const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       std::vector<uint8_t>& claimed, std::string& err);
    bool open_seabraid_mirrors(int slots, int64_t layers, int64_t experts,
                              const std::vector<std::pair<int32_t, int32_t>>& ranked, size_t profile_entries,
                              const ExpertCache& primary, ExpertSource& source, std::vector<uint8_t>& claimed,
                              std::string& err, bool auto_size, const seabraid_hot_mirror::PlacementCaps& caps);
    void close();
    void disable_seabraid() noexcept;

    /// `kind` is the primary verifier's classification (-1 = CPU candidate),
    /// or null on the one-token path. Entries already served on CUDA0 are excluded.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err, const float* router_weights = nullptr, const uint8_t* helper_skip = nullptr,
               seabraid_hot_mirror::Request* mirror = nullptr);
    seabraid_hot_mirror::HelperState hot_mirror_residency(int64_t layer, int64_t n_tok, int64_t k,
        const int32_t* ids, const int32_t* primary_res, seabraid_hot_mirror::Residency* residency) const;
    bool hot_mirror_fault_exercised() const { return bl_mirror_fault_exercised_; }
    bool owns(int64_t index) const {
        if (private_rows_lost_) return private_lost_.owns((size_t) index);
        if (seabraid_) return seabraid_owns((size_t) index);
        return owned_[(size_t) index] != 0;
    }
    /// This helper's cache holds (layer, expert): begin() will take its rows unless the plan gave them away.
    bool holds(int64_t layer, int32_t expert) const;
    /// Physical residency, including mirrors and without the placement publisher's executor filter.
    bool physically_holds(int64_t layer, int32_t expert) const;
    /// Bind this process tier to its fixed rung in the placement publisher.
    void attach_view(const seabraid::strata_adapter::ExecutorView* view, uint8_t rung) {
        placement_view_ = view;
        placement_rung_ = rung;
    }
    /// A failed tier copy leaves the slot quarantined until the session ends.
    bool tier_suspect(int64_t layer, int64_t expert) const {
        std::shared_lock<std::shared_mutex> lock(cache_mu_);
        return tier_suspect_locked(layer, expert);
    }
    /// Closed for the session: 1 timeout, 2 torn/stale residency, 3 exited, 4 deadline,
    /// 5 invalid answer, 6 absent at startup. Also detects an idle helper's exit.
    int seabraid_closed() const;
    bool rows_lost() const { return bl_rows_lost_ || private_rows_lost_; }
    void set_seabraid_deadline_for_test(double seconds) { bl_deadline_s_ = seconds; }
    void set_prefill_deadline_for_test(double seconds) { pf_deadline_s_ = seconds; }
    /// seabraid: this tier is served by a helper process of another GPU vendor over shared memory.
    bool seabraid() const { return bl_ != nullptr; }
    bool seabraid_tier() const { return seabraid_ != nullptr; }
    seabraid::strata_adapter::QwenDecodeTier* seabraid_ptr() const noexcept { return seabraid_.get(); }
    bool process_tier() const { return seabraid() || seabraid_tier(); }
    bool can_claim_decode(int64_t layer, int32_t expert) const;
#if defined(STRATA_HYBRID)
    /// Cache membership, or a pinned row this HIP device can read. Decode uses this
    /// so the CPU and PCIe path leave the row. holds() stays the cache.
    bool claims(int64_t layer, int32_t expert) const;
#endif
    bool optimized_decode() const { return remote_opt_ != nullptr; }
    bool finish(float* out, std::string& err);
    int64_t resident() const { return bl_ || seabraid_ ? bl_resident_ : cache_.resident(); }
    int64_t resident_without_mirrors() const;
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return bl_ ? bl_gib_ : (seabraid_ ? 0.0 : cache_.gib()); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    /// Record the xvendor helper's full serve_layer time and report at the configured interval.
    void remote_profile_helper_request(double helper_total_us, bool prefill_active);
    /// host time spent in begin() (staging + launches) and in finish() (waiting for this GPU), cumulative
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }
    double ms_own() const { return ms_own_; }
#if defined(STRATA_HYBRID)
    /// After the RAM pin exists: rows this helper's cache does not hold are read from that pin.
    void use_pinned(const FileExpertSource* src) { pinned_src_ = src; }
    int64_t pinned_rows() const { return pinned_rows_; }
#endif
    /// seabraid only: the helper's own cumulative service (requests, ms total, ms in its begin()); zeros otherwise
    void helper_service(uint64_t& n, double& ms, double& ms_begin) const {
        n = 0; ms = ms_begin = 0;
        if (!bl_) return;
        const auto* h = bl_->header();
        n = h->svc_n.load(std::memory_order_relaxed);
        ms = (double) h->svc_ns.load(std::memory_order_relaxed) / 1e6;
        ms_begin = (double) h->svc_begin_ns.load(std::memory_order_relaxed) / 1e6;
    }
    /// STRATA_PREFILL_HELPER_SOURCE (opt-in): copy up to `n` cached blobs into the host buffers `dst[i]`
    /// on this helper's own stream and wait.  `hit[i]` is set where this helper held (layer, expert); the
    /// bytes are the ones open() filled from the same source, so the prompt path gets identical bytes.
    /// Misses are left to the caller.  False with `err` on a CUDA failure; the hits copied so far are
    /// complete (the stream is drained), so the caller falls back for the rest.  Safe from several threads
    /// (one stream, one lock): the prompt path's stager is threaded.
    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err);

    // ---- v4 live re-tiering (D7).  HELPER SIDE ONLY: this is the process that OWNS the cache, not the main
    // engine, which drives these over the channel.
    //
    // Queue one op.  This does NOT publish the residency change and does NOT synchronise.  The caller applies
    // a batch, calls `tier_sync()` ONCE, and only then acks the channel round.  That ordering is the point:
    // the ack is a CPU release-store and says nothing about an outstanding device copy, so a main engine that
    // saw the ack early could route to an expert whose bytes are still in flight.  The sequence mirrors the
    // one already proven in remote_expert_opt.cu on this same tier type -- queue the fills, tell the source
    // each blob is in async use (#1237, or it may free the host buffer mid-DMA), one stream sync for the
    // batch, then publish.
    //
    //   kTierLoad - admit (layer_new, expert_new) into UNCLAIMED capacity and queue its blob.  Fails when the
    //               cache is full: ExpertCache never evicts, so there is no slot to take.
    //   kTierSwap - queue expert_new's blob into the slot held by (layer_old, expert_old).
    //
    // Swaps are size-checked against the DESTINATION SLOT, never the cache's largest.  With `open_sized`
    // each slot is the blob size of the layer that claimed it, so a bigger layer's expert written into a
    // smaller layer's slot overruns the next slot's weights -- silent corruption, not a fault.  That is also
    // why replace() is same-layer, and why cross-layer is refused here.
    bool tier_apply(const seabraid::TierWireOp& op, ExpertSource& source, std::string& err);
    /// Drain the queued fills, then publish the residency changes.  Once per round, before the ack.
    bool tier_sync(std::string& err);
    /// HELPER SIDE: read the slot of (layer, expert) back and compare it with `blob` (blob_bytes(layer) bytes), byte for byte.
    /// Call after tier_sync.  A mismatch quarantines the cell (holds() says no, no op may write it) and returns false.
    bool tier_verify(int layer, int expert, const uint8_t* blob, std::string& err);

    // ---- v4 live re-tiering (D7).  MAIN SIDE: the engine drives a batch of tier ops at the helper and does
    // not let a layer request cross them.
    //
    // The fence is the whole feature.  A layer request names an expert by (layer, expert) and the helper
    // answers from whatever its slot holds NOW, so a request that overlaps a swap can be answered out of a
    // slot that is between two experts.  Nothing in the wire protocol detects that: the reply is well-formed
    // and numerically wrong.  So the ops are applied with NO request outstanding and none admitted until the
    // helper has acked, the local residency view has been refreshed, and the epoch has moved.
    //
    // ENGINE THREAD ONLY.  `bl_pending_` is a plain bool with no synchronisation, and this reads and clears
    // it; the assert is there because a comment saying so has no way to fail.
    //
    // `claimed` is the same array that was handed to `seabraid_open`.  It is updated in place, because the
    // adaptive layer decides what the PRIMARY may hold from it and was written when the helper plan was
    // static -- leaving it stale would let both cards claim the same expert after the first swap.  Passing
    // the caller's own array keeps one owner for that state instead of caching a second copy here.
    bool seabraid_retier(const seabraid::TierWireOp* ops, int32_t n, uint8_t* res,
                        std::vector<uint8_t>* claimed, std::string& err);
    /// seabraid_retier for ONE same-layer swap whose new bytes the CALLER holds (wire v8 kTierSwapBlob): `bytes` (`n` =
    /// blob_bytes(layer_new)) go through channel blob slot 0 and the helper writes them into the displaced expert's slot and
    /// reads them back before it acks, so "from RAM / the pack to a card" is literally true.  `op` is a kTierSwap (or
    /// kTierSwapBlob) shape; same fence, same residency adoption, same fail-closed rules as seabraid_retier.  ENGINE THREAD ONLY.
    bool seabraid_retier_blob(const seabraid::TierWireOp& op, const uint8_t* bytes, size_t n, uint8_t& res, std::string& err);
    /// seabraid_retier_blob for a swap whose new bytes the HELPER reads itself from the model file (wire v9 kTierSwapFile): the
    /// FileRef (up to 3 extents + the manifest's XXH3-64 of the blob) goes through channel blob slot 0 and nothing else crosses.
    /// `file_size[0..file_count)` are the sizes of the files MAIN believes the helper opened (the manifest's), so main refuses a
    /// ref the helper would refuse (file_ref_valid, the one shared validation) before it submits.  A refused ref, or a helper
    /// that announced file_io == 0, returns false with `res` untouched and nothing sent.  Otherwise `res` is the helper's result:
    /// kTierApplied, kTierRejected (bytes are the way), kTierBadSum (the helper read other bytes than the manifest: stop using
    /// file moves for it) or kTierFailed (closes the card, as for seabraid_retier_blob).  ENGINE THREAD ONLY.
    bool seabraid_retier_file(const seabraid::TierWireOp& op, const seabraid::FileRef& ref, const uint64_t* file_size,
                             int32_t file_count, uint8_t& res, std::string& err);
    SeabraidFileFacts seabraid_file_facts() const noexcept;
    bool drain_for_placement(std::string& err);

    // ---- D4 (STRATA_PREFILL_REMOTE_COMPUTE): while a prompt is read, the expert process computes the experts it holds
    // (remote_prefill.cpp).  CARD 1 SIDE (a seabraid tier):
    /// Checks the expert process offers a prefill region this engine can use (fp16 rows, `k` picks per token) and sets the
    /// cost model's rates.  False with an error naming both sides' values; the caller then reads prompts as before.
    bool prefill_open(int64_t k, std::string& err);
    bool prefill_usable() const { return bl_ != nullptr && pf_open_ && !pf_dead_.load(std::memory_order_acquire) && seabraid_closed() == 0; }
    /// The per-chunk choice (byte/time model, remote_prefill.hpp), logged once per prompt.  Never compute when unusable.
    /// `row_bytes`: the row element size the chunk's layers will send (4 on a fused-path engine, else 2).
    PrefillChoice prefill_choose(int64_t tokens, bool stream_all, int64_t layers, int64_t hidden, int64_t k, int row_bytes = 2);
    /// Publishes this layer's request (its first token range).  `x16` T x H fp16, `w`/`ids` T x k, `remote_e[e]` the
    /// experts handed over (the mask the caller's grouping used).  Host buffers must stay untouched until prefill_end.
    bool prefill_begin(int64_t layer, const void* rows, int32_t row_bytes, const float* w, const int32_t* ids, int64_t n_tok,
                       int64_t k, const uint8_t* remote_e, std::string& err);
    /// Waits for the answer(s): T x H fp16 sums into `sums16` (a longer chunk is sent range by range).  False on a
    /// timeout, a dead process, an error reply, a wrong echo or a non-finite sum - and the tier is then marked dead for
    /// prompt reading (prefill_usable() false) so later chunks lend; the caller computes this layer's picks itself.
    bool prefill_end(uint16_t* sums16, std::string& err);
    // EXPERT PROCESS SIDE (a local cache): serve the request in `ch`'s prefill region on this card.
    bool prefill_serve(const seabraid::Channel& ch, std::string& err);
    /// Allocate the D4 serving buffers before publishing kLoaded.
    bool warm_prefill(int64_t pf_tokens, int64_t pf_k, std::string& err);
    /// Opaque: the serving buffers, defined in remote_prefill.cpp with their deleter (so ~RemoteExperts needs neither).
    struct PrefillGpu;
    struct PrefillGpuDel { void operator()(PrefillGpu* p) const; };

    /// D7 call site (seabraid/retier_loop.hpp) reads these at a window boundary to snapshot the helper's residency for
    /// the planner.  ENGINE THREAD ONLY: seabraid_retier rewrites bl_held_ on that thread, unsynchronised.
    /// Physical residency, not ownership: n_layers * n_expert, layer-major. Static mirror sessions prohibit D7.
    const std::vector<uint8_t>& seabraid_held() const { return bl_held_; }
    /// Helper slots a kTierLoad can still take: the slots the plan filled (the cache never grows past them) minus what
    /// is held now, never negative.  Every SWAP keeps the count, so on a full helper this is 0 for good.
    int64_t seabraid_free_slots() const;
    /// v12 decode shared-expert offload: mask of layers 0..63 where helper holds shared-expert weights (0 when off/v11).
    uint64_t shared_layers_mask() const noexcept;
    bool shared_layer_offloadable(int64_t layer) const noexcept;
    bool last_shared_computed() const noexcept { return bl_resp_shared_; }

private:
    friend class RemoteExpertOpt;
    friend class RemoteExpertsConcurrencyTestAccess;
    friend class RemotePrefillTestAccess;
    enum ProfileGpuStage : size_t { profile_h2d, profile_quant, profile_grouped, profile_reduce, profile_d2h, profile_gpu_stages };
    bool profile_event_record(ProfileGpuStage stage, bool end, cudaStream_t stream, std::string& err);
    bool profile_collect_gpu(std::string& err);
    void profile_record_layer(bool client, int64_t picks, int64_t tokens);
    void profile_add_host(double RemoteExperts::*field, double us);
    void profile_report(bool client, bool teardown);
    struct SeabraidDelete { void operator()(seabraid::strata_adapter::QwenDecodeTier* ptr) const noexcept; };
    std::unique_ptr<seabraid::strata_adapter::QwenDecodeTier, SeabraidDelete> seabraid_;
    const seabraid::strata_adapter::ExecutorView* placement_view_ = nullptr;
    uint8_t placement_rung_ = 0;
    bool seabraid_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                        const float* router_weights, const int32_t* kind, const int32_t* primary_res,
                        const uint8_t* helper_skip, std::string& err);
    bool seabraid_finish(std::string& err);
    bool seabraid_owns(size_t index) const;
    bool private_rows_lost_ = false;
    bool private_pending_ = false;
    int64_t private_tokens_ = 0;
    int64_t private_k_ = 0;
    private_decode::LostMask private_lost_;
    // seabraid (device >= seabraid::kDeviceBase): the helper process's channel, what it holds, and a pending request
    bool seabraid_open(int slots, int64_t layers, int64_t experts,
                      const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                      ExpertSource& source, std::vector<uint8_t>& claimed, std::string& err, bool auto_size,
                      const seabraid_hot_mirror::PlacementCaps* caps = nullptr, size_t profile_entries = 0);
    bool seabraid_request_blobs(seabraid::Channel& ch, int count, uint64_t& seq);
    /// D7: open() for a channel whose helper is already gone: a closed card (code 6) with the channel mapped, nothing published.
    bool seabraid_open_closed(std::unique_ptr<seabraid::Channel> ch, int64_t layers, int64_t experts, const std::string& why);
    bool seabraid_helper_begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                       const int32_t* kind, const int32_t* primary_res, const uint8_t* helper_skip, std::string& err,
                       seabraid_hot_mirror::Request* mirror);
    bool begin_impl(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                    int64_t k, const int32_t* kind, const int32_t* primary_res,
                    std::string& err, const float* router_weights, const uint8_t* helper_skip,
                    seabraid_hot_mirror::Request* mirror);
    bool finish_impl(float* out, std::string& err);
    struct DecodeGraphSnapshot {
        const void* stream = nullptr;
        const void* cache_base = nullptr;
        int64_t cache_bytes = 0;
        const void* h_x = nullptr;
        const void* h_q8 = nullptr;
        const void* h_scales = nullptr;
        const void* h_meta = nullptr;
        const void* h_out = nullptr;
        const void* d_x = nullptr;
        const void* z_x = nullptr;
        const void* z_out = nullptr;
        const void* d_out = nullptr;
        const void* d_meta = nullptr;
        const void* d_ptr = nullptr;
        const void* d_start = nullptr;
        const void* d_count = nullptr;
        const void* d_dst = nullptr;
        const void* d_tok = nullptr;
        const void* d_q8 = nullptr;
        const void* d_scales = nullptr;
        const void* d_xr = nullptr;
        const void* d_scratch = nullptr;
        const void* d_sx = nullptr;
        const void* d_sh = nullptr;
        const void* remote_opt = nullptr;
        const void* opt_peer_sum = nullptr;
        size_t meta_bytes = 0;
        bool zero_copy = false;
        bool remote_fused = false;

        bool operator==(const DecodeGraphSnapshot& o) const noexcept {
            return stream == o.stream && cache_base == o.cache_base && cache_bytes == o.cache_bytes &&
                   h_x == o.h_x && h_q8 == o.h_q8 && h_scales == o.h_scales && h_meta == o.h_meta &&
                   h_out == o.h_out && d_x == o.d_x && z_x == o.z_x && z_out == o.z_out && d_out == o.d_out &&
                   d_meta == o.d_meta && d_ptr == o.d_ptr && d_start == o.d_start && d_count == o.d_count &&
                   d_dst == o.d_dst && d_tok == o.d_tok && d_q8 == o.d_q8 && d_scales == o.d_scales &&
                   d_xr == o.d_xr && d_scratch == o.d_scratch && d_sx == o.d_sx && d_sh == o.d_sh &&
                   remote_opt == o.remote_opt && opt_peer_sum == o.opt_peer_sum &&
                   meta_bytes == o.meta_bytes && zero_copy == o.zero_copy && remote_fused == o.remote_fused;
        }
        bool operator!=(const DecodeGraphSnapshot& o) const noexcept { return !(*this == o); }
    };
    DecodeGraphSnapshot current_decode_graph_snapshot() const noexcept;
    std::vector<uint64_t> build_decode_graph_key(
        int64_t n_tok, int64_t k, int32_t groups, size_t dst_count, uint64_t compact_bytes,
        bool reduce, bool native, int opt_tokens, bool fused_quant, bool fused_native_candidate,
        bool fused_native_reduce, const DecodeGraphSnapshot& snap,
        const strata::kernels::NativeExpertLayout* native_layout) const;
    size_t invalidate_stale_decode_graphs(const DecodeGraphSnapshot& current) noexcept;
    void clear_decode_graphs() noexcept;
    bool seabraid_helper_finish(float* out, std::string& err);
    void seabraid_copy_reply();
    void seabraid_accept_rows(float* out);
    void seabraid_close(int why, const std::string& msg);
    bool holds_locked(int64_t layer, int32_t expert) const;
    bool physically_holds_locked(int64_t layer, int32_t expert) const;
    bool tier_suspect_locked(int64_t layer, int64_t expert) const;
    /// A request's helper is gone, late or wrong: close the card and give the request's rows back to the caller (rows_lost()).
    /// WHY a function of its own: close alone leaves bl_pending_ set and says nothing about the rows; every loss site needs
    /// both, and one function is how they stay the same (D6: every unusable answer is treated one way).
    void seabraid_lose(int why, const std::string& msg);
    /// The one wait every seabraid wait goes through: returns pred() once pred() holds OR the helper is lost.  WHY here and not
    /// at each call site: a wait that forgets the loss test is the 30 s hang of the L1 run (checker: check_pid_probes).
    template <class P> bool bl_wait(P pred, double timeout_s) {
        seabraid::Channel::wait([&] { return pred() || bl_loss_code() != 0; }, timeout_s);
        return pred();
    }
    /// 0 = no loss seen; else the close code: a loss recorded off the engine thread (bl_off_), else 3 when the exit watch fired.
    /// Defined in remote_experts.cpp, where PeerWatch is complete.
    int bl_loss_code() const;
    /// A loss met by the prompt path's threaded stager.  WHY it only records: seabraid_close rewrites bl_held_ and
    /// layers_present_, which the engine thread reads without locks (D3), so only the engine thread runs it; the next
    /// begin() sees this code in seabraid_closed() and does.
    void bl_note_loss(int why, const std::string& msg);
    /// The round both seabraid_retier entry points run.  `wire` goes to the helper; `plain` is the same ops as plain swaps/loads, which is
    /// what the residency checks (tier_residency_consistent) judge.
    bool seabraid_round(const seabraid::TierWireOp* wire, const seabraid::TierWireOp* plain, int32_t n, uint8_t* res,
                       std::vector<uint8_t>* claimed, std::string& err);
    void tier_quarantine(int64_t layer, int64_t expert);
    std::unique_ptr<seabraid::Channel> bl_;
    /// Watches the helper's pid + start time (pidfd + /proc stat, no signal ever sent): sets one atomic when it exits (D1/D2).
    std::unique_ptr<seabraid::PeerWatch> watch_;
    std::string bl_name_;                  ///< the channel's name, for the log lines that name the helper
    std::vector<uint8_t> bl_held_;          ///< physical read-back; only non-mirrors are exclusive claims
    std::vector<uint8_t> bl_mirror_;        ///< verified startup copies; only an explicit, exact mixed claim may use them
    mutable std::shared_mutex bl_state_mu_;
    std::atomic<int> bl_closed_{0};        ///< see seabraid_closed(); atomic: the prompt path's stager reads holds() off-thread
    std::atomic<int> bl_off_{0};           ///< a loss code recorded off the engine thread, see bl_note_loss()
    bool bl_rows_lost_ = false;            ///< see rows_lost()
    double bl_deadline_s_ = 30;            ///< how long one layer request may take before the helper counts as lost
    std::vector<uint8_t> tier_suspect_;    ///< HELPER SIDE: quarantined cells, see tier_suspect()
    std::vector<std::pair<int32_t, int32_t>> tier_written_;   ///< HELPER SIDE: cells this round's fills wrote
    /// Swaps whose replace() is waiting on tier_sync().  Residency must not move until the copy
    /// lands, or a lookup in between reads the slot while it still holds the old expert's bytes.
    std::vector<seabraid::TierWireOp> tier_queued_;
    uint64_t bl_tier_seq_ = 0;             ///< the tier round this engine last published
    bool bl_fenced_ = false;               ///< inside seabraid_retier: no layer request may be published
    std::thread::id bl_thread_{};          ///< the engine thread, captured when the channel opened
    int64_t bl_resident_ = 0;
    double bl_gib_ = 0;
    bool bl_pending_ = false;
    bool bl_mirror_reject_reply_ = false, bl_mirror_fault_exercised_ = false;
    bool bl_per_token_ = false;            ///< the request in flight asked for kOutPerToken (--remote-expert-opt): finish() checks the echo
    uint32_t bl_version_ = 0;              ///< v12+: helper channel protocol version observed at attach
    uint32_t bl_shared_cap_ = 0;           ///< v12+: helper shared_cap (kSharedCapOff / kSharedCapDecode)
    uint64_t bl_shared_layers_mask_ = 0;   ///< v12+: helper resident shared-expert layers (0..63)
    bool bl_req_shared_ = false;           ///< v12+: current in-flight request set kReqSharedExpert
    bool bl_resp_shared_ = false;          ///< v12+: last finished request echoed kRespSharedExpert
    int64_t bl_ntok_ = 0;                  ///< its n_tok: the rows the helper must report
    int64_t bl_npick_ = 0;                 ///< n_tok * k: the rows a per-pick answer must report
    std::vector<float> bl_reply_;           ///< Engine-owned scratch; reused across layers, packed by original_row_ in per-pick mode.
    uint64_t bl_seq_ = 0;
    uint64_t bl_blob_seq_ = 0;
    RemoteExpertOpt* remote_opt_ = nullptr;
    // D4 card 1 side: the request in flight (ranges of at most pf_tokens tokens) and the model's measured inputs
    bool pf_open_ = false, pf_pending_ = false;
    std::atomic<bool> pf_dead_{false};
    const void* pf_rows_ = nullptr;
    int32_t pf_row_bytes_ = 2;
    const float* pf_w_ = nullptr;
    const int32_t* pf_ids_ = nullptr;
    const uint8_t* pf_mask_ = nullptr;
    int64_t pf_layer_ = 0, pf_ntok_ = 0, pf_k_ = 0, pf_t0_ = 0, pf_tn_ = 0, pf_asked_ = 0;
    uint64_t pf_seq_ = 0;
    double pf_share_ = -1, pf_rate_ = 0, pf_lend_Bps_ = 0, pf_wire_Bps_ = 0, pf_layer_s_ = 0;
    double pf_deadline_s_ = 60.0;
    int pf_mode_ = 0;                           ///< D4PfMode: 1 model, 2 always, 3 no-compute (0 off)
    int64_t pf_picks_ = 0, pf_slots_ = 0;       ///< measured share: picks asked / pick slots offered, all requests
    bool pf_range(std::string& err);            ///< pack + publish the range starting at pf_t0_
    // D4 expert process side: device buffers for serving (remote_prefill.cpp), made on the first request
    std::unique_ptr<PrefillGpu, PrefillGpuDel> pf_gpu_;
    int device_ = -1;
    int64_t n_expert_ = 0;
    int32_t groups_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0, ms_own_ = 0;
    std::chrono::steady_clock::time_point begin_end_{};   // when the last begin() returned (STRATA_ROUTE_HIST)
    bool remote_profile_ = false;
    bool remote_cuda_graph_ = false;
    bool remote_fused_ = false;
    bool remote_l2_persist_ = false;
    bool l2_limit_changed_ = false;
    bool l2_window_set_ = false;
    size_t l2_previous_limit_ = 0;
    void enable_l2_persistence() noexcept;
    void restore_l2_persistence() noexcept;
    struct DecodeGraphKeyHash {
        size_t operator()(const std::vector<uint64_t>& key) const noexcept;
    };
    struct DecodeGraphEntry {
        cudaGraphExec_t exec = nullptr;
        std::list<std::vector<uint64_t>>::iterator lru;
        DecodeGraphSnapshot snapshot;
    };
    struct SeenGraphEntry {
        uint32_t count = 0;
        DecodeGraphSnapshot snapshot;
    };
    std::unordered_map<std::vector<uint64_t>, DecodeGraphEntry, DecodeGraphKeyHash> decode_graphs_;
    std::list<std::vector<uint64_t>> decode_graph_lru_;
    std::unordered_map<std::vector<uint64_t>, SeenGraphEntry, DecodeGraphKeyHash> seen_counts_;
    uint64_t decode_graph_hits_ = 0, decode_graph_misses_ = 0, decode_graph_fallbacks_ = 0;
    uint64_t remote_profile_every_ = 2000;
    mutable std::mutex remote_profile_mu_;
    uint64_t profile_requests_ = 0;
    bool profile_seen_ = false, profile_teardown_reported_ = false;
    uint64_t profile_pick_hist_[7]{};
    uint64_t profile_token_hist_[4]{};
    uint64_t profile_prefill_active_ = 0;
    double profile_helper_total_us_ = 0;
    double profile_lock_us_ = 0, profile_staging_us_ = 0, profile_submit_us_ = 0;
    double profile_wait_us_ = 0, profile_accum_us_ = 0, profile_client_begin_us_ = 0;
    double profile_gpu_us_[profile_gpu_stages]{};
    std::array<cudaEvent_t, profile_gpu_stages> profile_gpu_start_{};
    std::array<cudaEvent_t, profile_gpu_stages> profile_gpu_end_{};
    std::array<bool, profile_gpu_stages> profile_gpu_recorded_{};
    ExpertCache cache_;
    mutable std::shared_mutex cache_mu_;
    std::shared_lock<std::shared_mutex> decode_cache_lock_;
    std::unique_lock<std::shared_mutex> tier_cache_lock_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t pf_stream_ = nullptr;
    cudaStream_t read_stream_ = nullptr;   ///< STRATA_PREFILL_HELPER_SOURCE: cache -> host copies
    std::mutex read_mu_;                   ///< one cache reader at a time (the stager is threaded)
    float* h_x_ = nullptr;
    float* h_out_ = nullptr;
    uint8_t* h_q8_ = nullptr;
    float* h_scales_ = nullptr;
    void* h_meta_ = nullptr;
    float* d_x_ = nullptr;
    float* z_x_ = nullptr;     ///< h_x_ as the helper GPU sees it (zero-copy: no input copy per layer)
    float* z_out_ = nullptr;   ///< h_out_ as the helper GPU sees it (zero-copy: no result copy)
    bool zero_copy_ = false;
    float* d_out_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_xr_ = nullptr;                 // APR: the Hadamard-rotated expert input (CAP x H)
    const float* d_sx_ = nullptr;           // APR: device sign vectors (x: H, h: FF); nullptr = identity
    const float* d_sh_ = nullptr;
    void* d_scratch_ = nullptr;
    void* d_meta_ = nullptr;  ///< one contiguous upload of grouped indices, instead of five small copies
    int32_t* d_start_ = nullptr;
    int32_t* d_dst_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_count_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    std::vector<uint8_t> owned_;
#if defined(STRATA_HYBRID)
    const FileExpertSource* pinned_src_ = nullptr;
    int64_t pinned_rows_ = 0;
#endif
    std::vector<uint8_t> layers_present_;
    std::vector<int32_t> group_of_, group_id_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    std::vector<unsigned long long> ptr_;
};

/// STRATA_PREFILL_HELPER_SOURCE (opt-in): the prompt path's view of the expert tiers, where a blob a helper
/// GPU already holds in its VRAM cache is copied from that cache instead of being read from the files again.
/// Everything else is forwarded to `fallback` unchanged, so its batched unbuffered reads, its pinned RAM copy
/// and the prompt path's own decisions keep their meaning.  Nothing is cached here: every call asks the
/// helpers, so an entry an adaptive tier moves between requests is a miss (a file read), never a wrong blob.
///
/// The serve loop builds this only for a serial request path (no batch slots, no layer split), while the
/// helpers are idle: during a prompt read the helper GPUs compute nothing, so their caches can be read
/// without ordering the copies against their kernel streams.
class RemotePrefillSource final : public ExpertSource {
public:
    RemotePrefillSource(ExpertSource& fallback, const std::vector<RemoteExperts*>& helpers)
        : fallback_(fallback), helpers_(helpers) {}

    /// Whether any helper's VRAM cache holds (layer, expert) right now.
    bool from_helper(int64_t layer, int64_t expert) const {
        for (const RemoteExperts* h : helpers_)
            if (!h->seabraid_tier() && h->holds(layer, (int32_t) expert)) return true;
        return false;
    }
    /// Blobs / bytes this source has taken from the helpers so far (the per-request evidence line).
    uint64_t helper_blobs() const { return helper_blobs_.load(std::memory_order_relaxed); }
    uint64_t helper_bytes() const { return helper_bytes_.load(std::memory_order_relaxed); }

    const uint8_t* blob(int64_t layer, int64_t expert) override { return fallback_.blob(layer, expert); }
    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        return fallback_.blob_stable(layer, expert);
    }
    int blob_parts(int64_t layer, int64_t expert, BlobPart* out) override {
        return from_helper(layer, expert) ? 0 : fallback_.blob_parts(layer, expert, out);
    }
    int64_t reads() const override { return fallback_.reads(); }
    bool pinned(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? false : fallback_.pinned(layer, expert);
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        fallback_.begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? nullptr : fallback_.device_alias(layer, expert);
    }
    void prefetch(int64_t layer, int64_t expert) override { fallback_.prefetch(layer, expert); }
    uint64_t release(int64_t layer, int64_t expert) override {
        return from_helper(layer, expert) ? 0 : fallback_.release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override { return fallback_.pcie_layer(layer); }
    /// True where a helper holds the blob: the prompt path's stager must then take the copy_blob(s) route,
    /// which is where the cache-to-host copy happens.  Everywhere else the fallback answers as it always did.
    bool transient(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? true : fallback_.transient(layer, expert);
    }
    double cached_share(int64_t samples) const override { return fallback_.cached_share(samples); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.prefetch(layer, experts, n);
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.warm(layer, experts, n);
    }
    bool warms() const override { return fallback_.warms(); }
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        return fallback_.advise_pairs(pairs, n);
    }

private:
    void warn(const std::string& err);
    ExpertSource& fallback_;
    std::vector<RemoteExperts*> helpers_;
    std::atomic<uint64_t> helper_blobs_{0}, helper_bytes_{0};
    std::atomic<bool> warned_{false};
};
} // namespace strata::core

namespace seabraid {
/// The channel of helper `card` (0-based: remote_dev - kDeviceBase).  SEABRAID_STRATA_SHM is a comma-separated list, one channel per
/// helper process, and the position IS the card (fixed for the session; the installer writes the list and the units together).
/// Unset: card 0 is "/seabraid0" (the one-helper default).  False with `err` naming the entry or the missing position.
bool channel_name(int card, std::string& name, std::string& err);
}  // namespace seabraid
