// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; setup's configs use `auto`.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// How many bytes a fill may write into a slot with `room` bytes, given a request of `bytes` and a cache whose
/// LARGEST slot is `blob_max`.  Returns -1 when the request does not fit.
///
/// Free and dependency-free so the arithmetic can be tested without a GPU toolchain, because the arithmetic is
/// what was wrong: every fill used to clamp to `blob_max`, which with `open_sized` is the biggest slot and not
/// this one, so a caller could write a large layer's blob into a small layer's slot and overrun into the next
/// slot's weights.  Silent corruption, surfacing much later as nondeterministic quality loss.
///
/// `bytes <= 0` means "a whole slot".  That used to be `blob_max`, so the DEFAULT ARGUMENT alone could overrun
/// a smaller slot; `min(blob_max, room)` keeps the uniform case bit-identical (there `room == blob_max`) and
/// makes the sized case this slot's own size.
inline int64_t fill_bytes_for(int64_t room, int64_t blob_max, int64_t bytes) {
    if (room <= 0) return -1;
    if (bytes > room) return -1;
    return bytes > 0 ? bytes : (blob_max < room ? blob_max : room);
}

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);
bool read_expert_profile_heat(const std::string& path, int64_t n_layers, int64_t n_expert,
                              std::vector<double>& heat, std::string& err);
bool write_expert_profile_heat(const std::string& path, int64_t n_layers, int64_t n_expert,
                               const std::vector<double>& heat, std::string& err);

enum class ExpertHeatProvenance {
    None,
    Runtime,
    LegacyUnmarked,
    ProfileRankPrior,
    Malformed,
};

const char* expert_heat_provenance_name(ExpertHeatProvenance p);

struct ExpertHeatResolution {
    bool found = false;
    bool valid = false;
    std::string path;
    ExpertHeatProvenance provenance = ExpertHeatProvenance::None;
    std::string source_profile;
    std::string detail;
    std::vector<double> heat;
};

struct ExpertHeatBootstrapResult {
    enum class Action {
        RetainedValid,
        DerivedPrior,
        SkippedNoProfile,
        MalformedLeftUntouched,
        Failed,
    };
    Action action = Action::SkippedNoProfile;
    std::string heat_path;
    ExpertHeatProvenance provenance = ExpertHeatProvenance::None;
    std::string source_profile;
    std::string source_kind;
    size_t ranked_pairs = 0;
    std::string detail;
};

/// Convert ranked `(layer, expert)` pairs to deterministic, finite, nonnegative per-layer/per-expert weights
/// consumable by `learned_expert_cache_quotas`. Ranked entries get strictly decreasing weight
/// `ranked.size() - rank` on first occurrence; unranked entries get `0.0`. Rejects invalid dimensions, empty
/// rankings, or out-of-range pairs.
bool profile_rank_prior_heat(int64_t n_layers, int64_t n_expert,
                             const std::vector<std::pair<int32_t, int32_t>>& ranked,
                             std::vector<double>& heat, std::string& err);

/// Return the `.heat.meta` provenance sidecar path paired with `heat_path`.
std::string expert_profile_heat_meta_path(const std::string& heat_path);

/// Read and validate `<heat_path>` together with `<heat_path>.meta` when present.
/// Without `.meta`, a valid STRH v1 file has `LegacyUnmarked` provenance for compatibility with prior builds.
bool read_expert_profile_heat_with_provenance(const std::string& heat_path, int64_t n_layers, int64_t n_expert,
                                              std::vector<double>& heat, ExpertHeatProvenance& provenance,
                                              std::string& source_profile, std::string& err);

/// Atomically write `<heat_path>` (STRH v1) and `<heat_path>.meta` provenance metadata.
/// Only `Runtime` and `ProfileRankPrior` provenance are accepted. Prior writes `.meta` first; runtime stages
/// both `.tmp` files first, then renames `.heat` before `.meta` so failures cannot silently upgrade provenance.
bool write_expert_profile_heat_with_provenance(const std::string& heat_path, int64_t n_layers, int64_t n_expert,
                                               const std::vector<double>& heat, ExpertHeatProvenance provenance,
                                               const std::string& source_profile, const std::string& source_kind,
                                               int64_t ranked_pairs, std::string& err);

/// Read-only resolution of the sidecar expected by `--expert-cache-quota auto`.
/// Precedence when distinct paths exist:
/// 1. `<save_profile_path>.heat` if valid `Runtime` or `LegacyUnmarked` (or fail closed if malformed).
/// 2. `<input_profile_path>.heat` if valid `Runtime` or `LegacyUnmarked`.
/// 3. `<save_profile_path>.heat` if valid `ProfileRankPrior`.
/// 4. `<input_profile_path>.heat` if malformed (fail closed) or valid `ProfileRankPrior`.
ExpertHeatResolution resolve_expert_profile_heat(const std::string& save_profile_path,
                                                 const std::string& input_profile_path,
                                                 int64_t n_layers, int64_t n_expert);

/// Startup bootstrap for `--expert-profile-save`: ensures a valid heat sidecar is available when saving is enabled.
/// Retains existing valid runtime/legacy/prior heat and leaves malformed/incompatible sidecars untouched.
ExpertHeatBootstrapResult bootstrap_expert_profile_heat(
    const std::string& save_profile_path, const std::string& input_profile_path,
    const std::vector<std::pair<int32_t, int32_t>>& loaded_input_profile,
    int64_t n_layers, int64_t n_expert);

/// Save measured runtime routing heat atomically with `Runtime` provenance, skipping the overwrite when
/// no positive routing counts were observed (`heat` all <= 0.0) so existing heat or priors are preserved.
bool save_runtime_expert_profile_heat(const std::string& save_profile_path, int64_t n_layers, int64_t n_expert,
                                      const std::vector<double>& heat, int64_t ranked_pairs,
                                      bool& skipped_zero_heat, std::string& err);

std::vector<int64_t> uniform_expert_cache_quotas(const std::vector<int64_t>& slot_bytes, int64_t n_expert,
                                                uint64_t byte_budget);
std::vector<int64_t> learned_expert_cache_quotas(const std::vector<double>& heat,
                                                 const std::vector<int64_t>& slot_bytes, int64_t n_expert,
                                                 uint64_t byte_budget);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page cache - which, with the experts read from the GGUF in place, is mostly those
/// files' clean pages and gives way to a device allocation.  There the figure is MemAvailable less 6 GiB for the OS
/// and the engine's host side (STRATA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.  On Windows with an NVIDIA
/// card STRATA_VRAM_FREE=device (opt-in) takes the smaller of that and NVML's figure for the whole card: under WDDM
/// cudaMemGetInfo does not count what other processes hold.  It can only make the figure smaller.
size_t device_free_bytes();

/// One piece of an expert blob that lives contiguously in a source's own memory: `n` bytes at `p`, to land `at` bytes into the blob.
struct BlobPart { const uint8_t* p; uint64_t n; uint64_t at; };

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// True only for a slot wholly inside the currently mapped prefix.
    static constexpr bool is_live_slot(int64_t slot, int64_t live_slots) { return slot >= 0 && slot < live_slots; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report
    /// follow this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (CUDA virtual memory
    /// management) instead of one cudaMalloc, so `shrink` can give the tail's VRAM back to the driver - for another
    /// program - and `grow` can take it again, while every slot keeps its address (the captured graphs, the verify
    /// plan's pointers and the prompt path's loan all hold addresses into it).  0 (the default): one cudaMalloc, as
    /// always.  CUDA and VMM-capable HIP only: other builds refuse it at open.  The slots past `slots()` after a shrink
    /// must hold no resident expert and no loan: the CALLER evicts them first (they become CPU misses).
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    /// STRATA_MMQ_DIRECT: `open_sized` leaves at least `g` bytes of room after each slot's blob (the prompt MMQ
    /// reads a little past a down matrix when it reads an expert in its slot).  Set before opening, like
    /// `set_segment_bytes`; `close` keeps it.  0 (the default): no guard.  The uniform `open` ignores it, and so does
    /// the SYCL engine's open_sized (its slots then have no guard, and `slot_tail` finds no room).
    void set_slot_guard(int64_t g) { guard_req_ = g > 0 ? g : 0; }
    /// The guard the open slots were laid out with: what `open_sized` applied (0 for uniform slots, when closed, and
    /// on SYCL, whose open_sized applies none).
    int64_t slot_guard() const { return guard_; }
    /// A sized slot's arena bytes: the blob plus the guard, 256-byte aligned.
    static int64_t slot_stride(int64_t blob, int64_t guard = 0) { return (blob + guard + 255) / 256 * 256; }
    bool segmented() const { return segmented_vmm_ != nullptr; }
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented or a driver
    /// call failed.
    bool shrink(int64_t keep_bytes, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena; the last, shorter
    /// segment only when `want_bytes` covers the arena).  Stops at the first segment the driver cannot back (false,
    /// `err`: what was mapped by then stays).  The new slots are empty until the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    int32_t admit(int64_t layer, int64_t expert);

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        auto& old = residency_[(size_t) layer * n_expert_ + old_expert];
        residency_[(size_t) layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }
#if defined(STRATA_HAVE_Q4S)
    /// Publish a cross-layer replacement after its slot copy has completed (used when Q4S variable-size victims
    /// must be chosen from another layer whose slot capacity >= candidate blob bytes).
    void replace_any(int64_t old_layer, int32_t old_expert, int64_t new_layer, int32_t new_expert) {
        auto& old = residency_[(size_t) old_layer * n_expert_ + old_expert];
        residency_[(size_t) new_layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }
#endif

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// Install startup-only contiguous layer ranges whose slot counts sum to the opened cache.
    bool set_layer_quotas(const std::vector<int64_t>& quotas, std::string& err);
    /// Interleaves per-layer slots rank-major (`slot = rank * n_layers + layer`) so prefill tail loans (`[slots() - need, slots())`)
    /// borrow the coldest ranks evenly across all layers rather than wiping out the highest-numbered layers.
    void set_per_layer_rank_major(bool on) { per_layer_rank_major_ = on; }
    bool per_layer_rank_major() const { return per_layer_rank_major_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    /// The device address of one slot, and its byte capacity inside the arena.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;
    size_t slot_capacity(int32_t slot) const;

    /// Zeros up to 512 boundary bytes at the start of `first_lent_slot` after a prefill loan ends, so vectorized
    /// row-padded quantized kernels reading the tail of `first_lent_slot - 1` never overread leftover NaN scratch.
    bool scrub_loan_boundary(int32_t first_lent_slot, std::string& err, void* stream = nullptr);

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);
#if defined(STRATA_HAVE_Q4S)
    /// Asynchronous multi-part copy on `stream` (mirrors `fill_slot_queued_parts`): each `parts[i].n` bytes at
    /// `parts[i].p` land at byte `parts[i].at` of `slot`. Checks `slot_capacity(slot) >= max_end`.
    bool fill_slot_parts(int32_t slot, const BlobPart* parts, int n, void* stream, std::string& err);
#endif

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// `fill_slot_queued` for a blob that is not in one piece: each `parts[i].n` bytes at `parts[i].p` go to byte `parts[i].at`
    /// of the slot (the pieces tile the blob).  Same queue, same `sync_queued`.
    bool fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err);
    bool sync_queued(std::string& err);
    /// Orders GPU `stream` after all queued async fills on the dedicated fill stream (non-blocking on host).
    bool wait_queued_on(void* stream, std::string& err);
    bool async_staging_active() const { return async_stage_on_ && fill_stream_ != nullptr && stage_ring_count_ >= 2; }
    void* fill_stream() const { return fill_stream_; }

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): called once the startup fill has written every slot
    /// (some of them as 4-bit codes, not GGUF blocks) and checked them.  From then on no slot may be written through
    /// this class: the fill_slot calls stop the engine (they would write GGUF bytes, possibly into a 4-bit slot, and a
    /// wrong expert gives a plausible token, never an error), and `admit` claims nothing.  Never called with the switch
    /// off: an unsealed cache is the one above.
    void seal() { sealed_ = true; }
    bool sealed() const { return sealed_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// The arena bytes of slot `s` (its blob, any slack and the guard).
    uint64_t slot_room(int32_t s) const { return slot_offset(s + 1) - slot_offset(s); }
    /// STRATA_MMQ_DIRECT: the address `blob` bytes into slot `s` when the slot has room for `need` more bytes there
    /// (null otherwise, or for a bad slot).  Uniform slots too: their stride is the largest blob.
    uint8_t* slot_tail(int32_t s, uint64_t blob, uint64_t need) const {
        if (!is_live_slot(s, live_slots_) || base_ == nullptr) return nullptr;
        return slot_room(s) >= blob + need ? base_ + slot_offset(s) + blob : nullptr;
    }

private:
    static constexpr int kAsyncStageMax = 8;
    bool ensure_staging(std::size_t bytes, std::string& err);
    void release_staging();
    bool stage_copy_async(uint8_t* dst, const uint8_t* host_blob, std::size_t n, std::size_t cap,
                          const BlobPart* parts, int n_parts, std::string& err, int* out_ring_idx = nullptr);
    int device_ = -1;
    bool async_stage_on_ = false;
    bool fill_pending_ = false;
    void* fill_stream_ = nullptr;
    void* fill_sync_ev_ = nullptr;
    void* caller_ev_ = nullptr;
    int stage_ring_count_ = 0;
    int stage_ring_next_ = 0;
    std::size_t stage_ring_bytes_ = 0;
    uint8_t* stage_ring_buf_[kAsyncStageMax] = {};
    void* stage_ring_ev_[kAsyncStageMax] = {};
    bool stage_ring_pending_[kAsyncStageMax] = {};
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    /// How many bytes a fill may write into `slot`.  Thin wrapper over `fill_bytes_for` so the error string
    /// can name the slot; the arithmetic lives in the free function so it is testable without a GPU toolchain.
    /// **The clamp must be per slot, not `blob_`.** With
    /// `open_sized`, `blob_` is the LARGEST slot (`blob_ = mx`), not this one, so clamping a copy to it lets a
    /// caller write a big layer's blob into a small layer's slot and overrun into the next slot's weights -
    /// silent corruption, surfacing much later as nondeterministic quality loss rather than as a failure.
    /// `slot_room(s)` is the per-slot truth and is correct for the uniform case too (`slot_offset` falls back
    /// to `s * blob_`), so uniform callers are bit-identical.  Call only after the slot index is known good.
    /// Returns 0 with `err` set when the request does not fit; 0 is never a legal fill size.
    size_t fill_bytes(int32_t slot, int64_t bytes, const char* who, std::string& err) const;
    bool open_segmented(uint64_t want, std::string& err);
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;            ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;               ///< #533: the segment size asked for (0: one cudaMalloc)
    int64_t guard_req_ = 0;             ///< STRATA_MMQ_DIRECT: bytes kept after each sized slot's blob (set_slot_guard)
    int64_t guard_ = 0;                 ///< ...the guard open_sized applied to the open slots (0: none)
    int64_t seg_ = 0;                   ///< #533: the segment size used (a multiple of the driver's granularity)
    uint64_t reserved_ = 0;             ///< #533: the reserved address range's size
    std::unique_ptr<VmmRange> segmented_vmm_;   ///< #533: segmented cache range, eager-mapped on open
    std::vector<VmmChunk> unmapped_vmm_chunks_;  ///< Unmapped handles kept when a release is refused.
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (set_vmm)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    bool per_layer_rank_major_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    std::vector<int32_t> layer_count_;  ///< [n_layers] -> count admitted in that layer (rank-major mode)
    std::vector<int64_t> layer_quotas_; ///< optional non-uniform, layer-major startup ranges
    std::vector<int64_t> layer_begin_;  ///< exclusive prefix of layer_quotas_
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
    bool sealed_ = false;               ///< STRATA_EXPERT_NIBBLE: `seal` was called (no slot is written after it)
};

}  // namespace strata::core
