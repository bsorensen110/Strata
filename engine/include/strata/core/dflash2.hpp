// DFlash2 parallel block-diffusion drafter (CUDA / HIP).
//
// The pack defines the hidden width, target tap layers, attention heads and grouped convolution.
// The block holds the anchor and seven masks. The rank-256 selector walks the head's top 16
// candidates at each position, producing seven draft tokens from one forward pass.
//
//   context    concatenate the target taps -> fc -> hidden_norm -> per-layer K (norm + rope) and V -> ring
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
#pragma once
#include <cstdlib>

#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include "strata/spec/ubtree.hpp"

#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kBatchMaxSlots = 8;
    static constexpr int kBatchMaxRows = kBatchMaxSlots * kDrafts;
    static constexpr int kRing2048 = 2048;    ///< positions the deferred-rows buffer holds
    static constexpr int kMaxWindow = 8192;
    static constexpr int kRing = kMaxWindow + 16;  ///< maximum K/V slots per layer, including rows written ahead of a rejection

    struct BatchSlotItem {
        Dflash2Drafter* slot = nullptr; ///< cloned slot drafter (must share this parent's device and head)
        const float* taps = nullptr;    ///< device pointer to this slot's committed tap rows [n_new][n_taps * N]
        int n_new = 0;                  ///< committed tap rows (1 or more; wide items flush a prefix before the batch body)
        int64_t pos0 = 0;               ///< position of the first committed row
        int32_t anchor = 0;             ///< last committed token (the block's row 0 token)
        int k_want = kDrafts;           ///< proposals to produce for this slot (1 .. kDrafts)
        int32_t* drafts = nullptr;      ///< host output [kDrafts]
        float* probs = nullptr;         ///< optional host output [kDrafts]
    };

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers.
    /// `max_batch_slots` <= 1 sizes row buffers for solo use (8 rows, 7 logit rows); > 1 keeps the 64-row multi-slot batch buffers.
    bool load(const std::string& pack_path, int device, std::string& err, int max_batch_slots = 1);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    /// `head_device` >= 0 and not this card's: the head sits on another card (a layer split's last stage); the draft vocabulary's rows are gathered there and
    /// copied over once, so the drafter can sit on the first stage's card.
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device = -1);
    /// STRATA_DF2_HEAD=native (default; opt-out with pruned/0/off): bind() ignores the vocabulary file and runs the draft head on the target's whole head (no pruned copy).
    static bool head_native() {
        const char* e = std::getenv("STRATA_DF2_HEAD");
        if (e == nullptr || e[0] == '\0') return true;
        return e[0] != '0' && e[0] != 'p' && e[0] != 'P' && e[0] != 'o' && e[0] != 'O' && e[0] != 'f' && e[0] != 'F';
    }
    /// DF-05: before bind, the MTP drafter's gathered draft-head rows and vocabulary (device pointers it keeps owning) when they are the same bytes this
    /// drafter would gather; bind then uses them instead of a second copy (about 213 MiB on Flash-Next) and checks the vocabulary against the file.
    struct SharedHead { const uint8_t* rows = nullptr; const int32_t* vocab_dev = nullptr; const std::vector<int32_t>* vocab_host = nullptr; int64_t n = 0; int type = -1; };
    void share_head(const SharedHead& s) { shared_ = s; }
    bool head_shared() const { return dhead_shared_; }
    /// Tests: an embedding callback and a head given as raw rows of `head_type` (a native_mmvq type).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);

    /// Batch slots and layer splits.  A slot's drafter shares this one's immutable pack, embedding callback and draft head (same card) and owns only
    /// its ring, buffers, streams and graphs (about 100 MiB): `clone_alloc` after the parent's `load`, `clone_bind` after its `bind`, then `set_max_drafts` and `prepare` as for the parent.
    bool clone_alloc(const Dflash2Drafter& parent, std::string& err);   ///< after the parent's load: streams and buffers (before the expert cache is sized)
    bool clone_bind(const Dflash2Drafter& parent, std::string& err);    ///< after the parent's bind: the shared head, embedding and the draft logits
    /// Copy another drafter's context (ring, tags, token history, epoch) exactly: a request that moves between the solo session and a batch slot.  Same card.
    bool copy_state_from(Dflash2Drafter& src, std::string& err, bool already_synced = false, bool sync_after = true);
    /// A fixed device buffer [kRows][taps][n_embd] on this drafter's card: where a layer split's stages land their taps (Verifier::gather_taps) and the
    /// graphs are captured on it.  Allocated at load.
    float* landing() const { return landing_; }
    int device() const { return device_; }
    int n_taps() const { return (int) taps_.size(); }
    int64_t ring_hi() const { return ring_hi_; }
    int window() const noexcept { return window_; }
    int ring_slots() const noexcept { return ring_; }
    bool configure_window(int pack_window);

    /// DEFERRED CONTEXT (batch slots): a round with no spare window rows needs no draft, so a slot's drafter skips its forward work for that round.  The committed
    /// rows' taps wait in a pinned host buffer instead (last 2048 positions of one contiguous run, allocated at the first deferral); catch_up replays
    /// them through context() (the same kernels, in order, so the ring ends up as if every row had been taken at once) when spare rows return.
    /// defer_rows returns where to write `n` rows of taps for positions pos0 ... (a position that does not follow the held run starts a new one); the caller
    /// fills them (and waits for the copy) before the next catch_up.
    float* defer_rows(int64_t pos0, int n, std::string& err);
    bool has_deferred() const { return dpend_hi_ > dpend_lo_; }
    int64_t deferred_count() const { return dpend_hi_ - dpend_lo_; }
    int64_t deferred_hi() const { return dpend_hi_; }
    const float* deferred_row(int64_t pos) const { return dpend_ + (size_t) (pos % kRing2048) * (size_t) (taps_.size() * (size_t) N_); }
    /// Replays the held rows below `upto` (at most the last window_ - 1 of them) into the ring and drops them from the run (rows from `upto` on stay held).
    bool catch_up(int64_t upto, std::string& err);
    void clear_deferred() { dpend_lo_ = dpend_hi_ = 0; }
    int64_t n_catchups = 0, n_catchup_rows = 0, n_deferred_rows = 0;
    double ms_catchup = 0;

    /// A new request: the ring is empty again.
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  The drafter keeps the token history of the rows its ring
    /// was filled for, and (RING LOG, below) the activation rows those K/V rows were made from.  The window the first draft will read is the last `window_`
    /// positions; the part of it below `resume` is not read again by the prompt, so it must already be in the ring:
    ///   - the live lineage's history agrees with ids[0, resume) (a conversation going on, a repeated or rewound prefix): the ring slots a later, longer turn
    ///     overwrote (the ring wraps at `ring_` slots) are rebuilt from the log;
    ///   - a parked lineage (kept in the stash when another conversation took over) agrees: it is swapped in and the window rebuilt from its log;
    ///   - neither: the ring starts over and `*cold` is set (the drafts are poor for the first rounds, never wrong: the verify decides).
    /// `*cold` is also set when some of the window's rows could not be rebuilt (never logged).
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    /// RING LOG (STRATA_DF2_RING_LOG=0 turns it off, which restores the pre-log behaviour for A/Bs).  Every context update copies the activation rows the K/V of all
    /// layers are computed from (the int8 codes and block scales after hidden_norm)
    /// into a host log of the lineage; a rebuild runs the layers' K/V projections, norms, rope and ring writes over the logged rows, with the same kernels, so the
    /// rebuilt K/V bytes are those of the original update.  A lineage replaced by another is moved (not copied) into a stash of STRATA_DF2_LOG_MIB (default 256) MiB.
    struct RingStats {
        int64_t requests = 0, rebuilds = 0, rows_rebuilt = 0, rows_missing = 0, stash_hits = 0, stash_stores = 0, stash_evictions = 0, cold_starts = 0;
        double ms_rebuild = 0, ms_swap = 0;
    };
    RingStats ring_stats;
    int64_t last_rebuilt = 0, last_missing = 0;   ///< the last begin_request: ring rows rebuilt, rows that could not be
    double last_ms = 0;
    bool last_swapped = false;                    ///< ... and whether a parked lineage was brought back

    // ---- the drafter's ring-log lineage: save at park, restore at restore, harvest from batch slots ----
    static constexpr uint32_t kLineageMagic = 0x4c324644;   // "DF2L"
    static constexpr uint32_t kLineageVersion = 1;
    /// Exact byte size `save_lineage` produces for `cur_` up to `upto` tokens (-1 = cur_.hist.size()).
    /// Returns 0 when `!log_on_` or `cur_.hist` has no tokens / no logged rows below `upto`.
    size_t lineage_bytes(int64_t upto = -1) const;
    /// Serializes `cur_` (tokens and logged rows below `upto`, or all of `cur_.hist` when `upto < 0`) into `out`.
    /// If `lineage_bytes(upto) == 0`, clears `out` and returns true.
    bool save_lineage(std::vector<uint8_t>& out, std::string& err, int64_t upto = -1) const;
    /// Deserializes a lineage blob written by `save_lineage` and places it at the back of `stash_` (first stashing
    /// any non-empty `cur_` and calling `invalidate_ring()` so the upcoming `begin_request` swaps the restored
    /// lineage in from `stash_` and rebuilds the window).
    bool restore_lineage(const std::vector<uint8_t>& in, std::string& err);
    /// Harvests a batch slot drafter's `cur_` lineage into this drafter's `stash_` so decoded slot tokens survive
    /// slot overwrite/park. Accepts any non-empty lineage with at least one logged row (even if `< 128` tokens).
    void harvest_slot(const Dflash2Drafter& slot);
    bool ring_log_on() const { return log_on_; }
    /// Allocates the log's pinned staging and turns the log on (STRATA_DF2_RING_LOG=0 keeps it off). alloc() calls it; a clone that skips alloc() calls it after its
    /// own allocation, on its device. Without it the log stays off and begin_request uses the pre-log rule.
    void init_ring_log();
    /// A request moves between two drafters whose rings were copied on the device (solo <-> a --parallel slot): the host side goes with it. The lineage's log is
    /// shared copy-on-write, the tag shadow and the epoch are copied (the caller copies kring_/vring_/tag_ on the device).
    void copy_log_state_from(const Dflash2Drafter& src);
    uint64_t ring_log_bytes() const;     ///< host bytes of the live lineage's log
    uint64_t ring_stash_bytes() const;   ///< host bytes of the parked lineages
    uint64_t ring_scratch_bytes() const { return rb_bytes_; }   ///< VRAM of the rebuild scratch (0 until the first rebuild)
    /// Serve: rows [pos0, pos0 + n) were committed with these tokens (a prompt chunk, a prompt window, a decode window's accepted rows).
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    /// Context rows without a draft: `n` rows of taps (device, [n][n_taps * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// The same without the wait: the rows are queued on the drafter's stream (n <= kRows) and a later context_wait() (or the next draft / context call, which
    /// waits first) finds them done.  The taps must stay as they are until then.  --draft auto keeps the idle drafter current this way, overlapped with the other's draft.
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);
    bool prepare_context(std::string& err);
    bool drain_all(std::string& err);
    void set_capture_blocked(bool blocked) noexcept { capture_blocked_ = blocked; }
    bool capture_blocked() const noexcept { return capture_blocked_; }
    /// One round: the new context rows (n_new >= 1: the committed window rows, taps device [n_new][n_taps * n_embd], positions pos0 ...; > kRows flushes context() then runs block-only exec_[0]),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries (the
    /// selector's pick and its probability).  The opt-in sample walk copies the captured selector table after completion,
    /// draws each row on the host, and optionally writes candidate ids/probabilities as [kDrafts][16].  The taps pointer
    /// must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err,
               bool sample_walk = false, uint64_t sample_seed = 0, uint64_t sample_position = 0,
               int32_t* q_tokens = nullptr, float* q_probs = nullptr);

    /// draft() in two halves: draft_launch queues the round's graph and returns, draft_finish waits and reads the picks.  Several drafters (batch slots, each on its
    /// own stream) can launch first and finish after, so their graphs run at the same time.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    bool draft_finish(int32_t* drafts, float* probs, std::string& err, bool sample_walk = false,
                      uint64_t sample_seed = 0, uint64_t sample_position = 0,
                      int32_t* q_tokens = nullptr, float* q_probs = nullptr);
    bool candidate_dump_enabled() const { return h_candidate_tok_ != nullptr; }
    const int32_t* candidate_tokens() const { return h_candidate_tok_; }
    const float* candidate_scores() const { return h_candidate_score_; }

    /// Co-drafts `n_items` active slot drafters (1 .. kBatchMaxSlots) in two halves (launch + finish): each slot's
    /// context update and 5-layer transformer body run on its own captured body graph (`body_exec_[n_new]`) on its
    /// own stream, pack `k_want` rows into the parent drafter's `fn_batch_` / `hsel_batch_`, and join onto the
    /// parent stream where the draft head GEMM, top-16 reduction, and multi-slot selector walk run once across all
    /// slots.  Bitwise equal to calling draft() on each slot for `k_want` rows.
    bool draft_batch_slots_launch(const BatchSlotItem* items, int n_items, std::string& err);
    bool draft_batch_slots_finish(const BatchSlotItem* items, int n_items, std::string& err);

    /// Precomputes the context projections (rope table, tap quantize, fc.weight, hidden_norm, and all layers' K/V
    /// projections) on cs_pre_ for `n_rows` verify rows while the target model finishes layers 44..47.
    void precompute_batch_context(const float* taps_dev, int n_rows, const int64_t* pos) noexcept;
    bool has_precomputed_context(const float* taps, int n_rows, int64_t pos0, int* out_off = nullptr) const noexcept;
    void clear_precomputed_context() noexcept { precomp_taps_ = nullptr; precomp_rows_ = 0; }

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);
    /// Pre-captures the 1-slot (`batch_full_1_exec_`) precomputed batch graphs on the parent drafter
    /// for `slots[0..n_slots-1]` so the first BGEN admission does not stall in `capture_batch_full`.
    bool prewarm_batch_slots(Dflash2Drafter* const* slots, int n_slots, std::string& err);
    /// Pre-captures `precomp_exec_[1..min(max_rows, kPrecompGraphMax)]` at startup so runtime
    /// `taps_ready_cb_` precompute never triggers lazy graph capture during timed bursts.
    void prewarm_precompute(const float* taps, int max_rows);

    /// The most drafts a window will use (the engine's widest window - 1, 1..kDrafts; default kDrafts).  The head, the top-k and the selector's walk run for that
    /// many rows only: the first `n` drafts and probabilities are bitwise the ones a full block makes (every row is its own column, the walk goes left to right);
    /// draft() returns token 0 with probability 0 for the rest.  Before prepare() / the first draft(); a later change drops the captured graphs.
    void set_max_drafts(int n);
    int max_drafts() const { return ndraft_; }

    /// The drafter's context K/V ring is fp16 (2 bytes per element) by default; off with set_fp16_ring(false) / STRATA_DF2_FP16_RING=0.
    /// Set before alloc(); the slot drafters refuse a state copy whose ring dtype differs.
    void set_fp16_ring(bool on) { fp16_ring_ = on; }
    std::size_t ring_elem_bytes() const { return (fp16_ring_ || ring_bf16_) ? 2 : 4; }

    /// Spec S2 (STRATA_UBTREE): enable zero-retrain compact T<=8 UBTree selection inside the draft graph.
    void set_tree_mode(bool on, bool tail_sink = true);
    bool tree_mode() const { return tree_mode_; }
    /// Populate `plan` from the most recent draft() / draft_finish() when tree_mode() is enabled.
    void last_tree(strata::spec::TreePlan& plan) const;

    uint64_t vram_bytes() const { return vram_; }
    std::size_t alloc_slots() const noexcept { return alloc_slots_; }
    std::size_t alloc_rows() const noexcept { return alloc_rows_; }
    std::size_t logits_rows() const noexcept { return logits_row_count((int) alloc_slots_, blob_shared_); }
    bool is_multi_batch() const noexcept { return !blob_shared_ && alloc_slots_ > 1; }

    struct BufferShape {
        int N = 2560;
        int L = 5;
        int NH = 32;
        int NKV = 8;
        int HD = 128;
        int I = 7680;
        int rank = 256;
        int n_taps = 5;
        int window = 2048;
        int batch_slots = 1;    ///< <= 1: solo/clones (kRows = 8, kDrafts = 7); > 1: multi-slot batch (64 rows, 16 logit rows)
        bool blob_shared = false;
    };
    struct VramBreakdown {
        uint64_t row_buffers = 0;   ///< activations, RoPE, quant/head buffers sized by B / HMax (excludes batch_only)
        uint64_t batch_only = 0;    ///< rt_bctx_, fn_batch_, hsel_batch_ (0 when batch_slots <= 1 or blob_shared)
        uint64_t ring_buffers = 0;  ///< kring_, vring_, tag_, landing_
        uint64_t total_alloc = 0;   ///< exact bytes allocated in Dflash2Drafter::alloc()
    };
    static std::size_t effective_batch_slots(int requested_batch_slots, bool blob_shared) noexcept;
    static std::size_t row_count(int requested_batch_slots, bool blob_shared) noexcept;
    static std::size_t logits_row_count(int requested_batch_slots, bool blob_shared) noexcept;
    static VramBreakdown alloc_breakdown(const BufferShape& shape, std::size_t ring_elem_size = 4);
    static int64_t resolve_dvocab(int64_t n_vocab, const std::string& vocab_file, bool same_head_device = true);
    static uint64_t logits_bytes(int requested_batch_slots, bool blob_shared, int64_t n_dvocab);
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab, const std::string& vocab_file,
                        bool head_shared, bool same_head_device = true) const;
    uint64_t clone_bind_bytes(int64_t n_vocab, const std::string& vocab_file, bool same_head_device = true) const;
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    int n_layers() const { return L_; }
    int n_kv_heads() const { return NKV_; }
    int mask_token() const { return mask_token_; }   ///< the token whose embedding fills the block's 7 mask rows (the split engine stages the block's embeddings itself)
    const std::vector<int>& tap_layers() const { return taps_; }
    cudaStream_t stream() const { return cs_; }
    int64_t have_ctx() const noexcept { return have_ctx_; }
    /// Diagnostics (STRATA_DF2_DUMP): the final normalized block rows of the last draft(), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);
    /// Tests: the whole ring as it is now (layer-major: per layer K then V, each [KV heads][ring_ slots][128]) and its slot tags (epoch << 32 | position, -1 none).
    bool debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err);

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const void* q8(const std::string& name) const { return blob_ + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// planar Q8 matrices (1..3 of them, same input width) times the planar activations in xqp_ / xdp_ (ncols columns)
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc = false);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope = true, int log_off = 0);
    bool record_block_body(cudaStream_t cs, std::string& err, bool rope = true);
    bool record_block(cudaStream_t cs, std::string& err, bool rope = true);
    bool record_batch_body(const BatchSlotItem* items, int n_items, cudaStream_t cs, std::string& err);
    bool record_batch_body_precomp(const BatchSlotItem* items, int n_items, cudaStream_t cs, std::string& err, int total_rows = 0);
    bool record_batch_head(int n_items, int total_rows, cudaStream_t cs, std::string& err, bool q81_prepacked = false);
    bool capture(int n, const float* taps, std::string& err);
    bool capture_body(int n, const float* taps, std::string& err);
    bool capture_batch_body(const BatchSlotItem* items, int n_items, cudaGraphExec_t& exec_out, std::string& err);
    bool capture_batch_full(const BatchSlotItem* items, int n_items, int total_rows, cudaGraphExec_t& exec_out, std::string& err);
    bool alloc(std::string& err);
    struct Prof;
    Prof* prof_ = nullptr;
    void stamp(const char* name);
    void prof_collect();
    void prof_report() const;
    void prof_free();

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    bool blob_shared_ = false;      ///< blob_ (and the bound head) belong to the parent drafter (clone_for_slot)
    std::size_t alloc_slots_ = 1;   ///< effective batch slots sized in alloc() (1 solo/clones, kBatchMaxSlots multi-slot batch)
    std::size_t alloc_rows_ = kRows; ///< row capacity in alloc() (alloc_slots_ * kRows: 8 solo/clones, 64 batch)
    float* landing_ = nullptr;
    float* dpend_ = nullptr;        ///< pinned host: deferred taps, row = position % kRing2048
    int64_t dpend_lo_ = 0, dpend_hi_ = 0;
    bool make_streams(std::string& err);
    void destroy_streams();
    bool wait_precomp_on_cs(cudaStream_t cs);
    void reset_precomp_graph(int n_rows, cudaStream_t cs, bool mark_failed) noexcept;
    void record_precompute_batch_context(const float* taps, int n_rows, bool want_log, cudaStream_t cs);
    bool capture_precompute_batch_context(const float* taps, int n_rows, bool want_log, cudaStream_t cs);
    uint64_t vram_ = 0;
    bool q4_ = false;   // the pack's matrices are Q4_0 (tools/dflash2_pack.py --q4_0)
    static constexpr int kMaxLayers = 8;
    int conv_stride() const { return 4 * (N_ / group_); }  // two convolutions of two taps each
    // DF2P v1 Flash-Next defaults; cfg records override these before allocation.
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    int ring_ = 2064;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    SharedHead shared_;             ///< offered by the MTP drafter (DF-05)
    bool dhead_shared_ = false;     ///< dhead_ / dvocab_ are the MTP drafter's, not freed here
    bool bound_ = false;

    // device buffers
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;      ///< pinned: 7 draft tokens then 7 probabilities
    int32_t* h_candidate_tok_ = nullptr;  ///< optional pinned [7][16] selector candidates for acceptance telemetry
    float* h_candidate_score_ = nullptr; ///< optional pinned [7][16] candidate head scores
    float* hp_out_ = nullptr;
    void *kring_[kMaxLayers] = {}, *vring_[kMaxLayers] = {};
    bool ring_bf16_ = false;        ///< CUDA sm_80+ BF16 KV ring (halves KV ring VRAM & bandwidth, bit-exact with TC attention)
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;   ///< rope tables of the context rows and of the block rows: one allocation, rt_blk_ = rt_ctx_ + 8 * 128
    float *rt_bctx_ = nullptr, *rt_bblk_ = nullptr; ///< multi-slot batch rope tables: rt_bblk_ = rt_bctx_ + (kBatchMaxSlots * kRows) * 128
    double* rope_inv_ = nullptr;   ///< theta^(-2 i / 128), once
    cudaEvent_t ev_hs_[2] = {};     ///< the selector's projection runs beside the head
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xil_ = nullptr;        ///< their interleaved copy (the head's native_mmvq_il kernel, CUDA)
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update, which runs beside the block
    float* xdc_ = nullptr;
    cudaStream_t cs2_ = nullptr;    ///< the context update's branch of the round graph
    cudaStream_t cs_pre_ = nullptr; ///< low-priority non-blocking stream for overlap during verifier layers 44..47
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_pre_ = nullptr, ev_ctx_[kMaxLayers] = {};
    bool fork_ = false;             ///< recording the forked graph: layer l's attention waits for ev_ctx_[l]
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *fn_batch_ = nullptr, *hsel_batch_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    int32_t *h_bmeta_ = nullptr, *m_bmeta_ = nullptr;
    int32_t *h_bout_ = nullptr, *out_btok_ = nullptr;
    float *out_bprob_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    float* seltab_ = nullptr;   // the selector's step scores, [kRows][16][16] (df2_select's table)
    cudaGraphExec_t exec_[kRows + 1] = {};
    cudaGraphExec_t body_exec_[kRows + 1] = {};
    struct BatchBodyGraphKey {
        int n_items = 0;
        std::array<Dflash2Drafter*, kBatchMaxSlots> slots = {};
        std::array<const float*, kBatchMaxSlots> taps = {};
        std::array<int, kBatchMaxSlots> n_new = {};
        bool operator==(const BatchBodyGraphKey& o) const {
            return n_items == o.n_items && slots == o.slots && taps == o.taps && n_new == o.n_new;
        }
    };
    struct BatchFullGraphKey {
        int n_items = 0;
        int total_rows = 0;
        std::array<Dflash2Drafter*, kBatchMaxSlots> slots = {};
        bool operator==(const BatchFullGraphKey& o) const {
            return n_items == o.n_items && total_rows == o.total_rows && slots == o.slots;
        }
    };
    struct BatchBodyGraphEntry { BatchBodyGraphKey key; cudaGraphExec_t exec = nullptr; uint64_t last_use = 0; };
    struct BatchFullGraphEntry { BatchFullGraphKey key; cudaGraphExec_t exec = nullptr; uint64_t last_use = 0; };
    static constexpr size_t kBatchGraphCacheMax = 64;
    std::vector<BatchBodyGraphEntry> batch_body_graphs_;
    std::vector<BatchFullGraphEntry> batch_full_graphs_;
    uint64_t batch_graph_tick_ = 0;
    static constexpr int kPrecompGraphMax = 16;
    cudaGraphExec_t precomp_exec_[kPrecompGraphMax + 1] = {};
    const float* precomp_exec_taps_[kPrecompGraphMax + 1] = {};
    bool precomp_exec_log_[kPrecompGraphMax + 1] = {};
    bool precomp_graph_failed_[kPrecompGraphMax + 1] = {};
    bool precomp_pending_ = false;
    bool capture_blocked_ = false;
    const float* precomp_taps_ = nullptr;
    int precomp_rows_ = 0;
    int32_t precomp_pos_[kBatchMaxSlots * kRows] = {};
    struct PendingPrecompLog { Dflash2Drafter* slot = nullptr; int64_t pos0 = 0; int n = 0; int off = 0; };
    std::vector<PendingPrecompLog> pend_precomp_logs_;
    cudaGraphExec_t exec_tree_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;
    bool tree_mode_ = false;
    bool tree_sink_ = true;          ///< drafts a window can use (set_max_drafts)
    int64_t have_ctx_ = 0;
    // ---- ring log (see begin_request)
    static constexpr int kLogChunk = 256;   ///< positions per log chunk (allocated on first use: a window logged near the end of a long prompt costs 8 chunks)
    struct LogChunk { std::vector<int8_t> q; std::vector<float> d; std::vector<uint8_t> ok; };   ///< codes [kLogChunk][N_], scales [kLogChunk][N_ / 32], row logged
    struct Lineage {
        std::vector<int32_t> hist;                        ///< the token of every position the ring was filled for (serve)
        std::vector<std::shared_ptr<LogChunk>> chunks;    ///< the activation rows by position / 256 (copy on write: a stashed copy shares them)
        bool logged(int64_t pos) const;
        uint64_t bytes() const;
        void truncate(int64_t keep, int width);           ///< forget the rows of positions >= keep
        LogChunk& writable(size_t chunk, int width);      ///< the chunk, allocated or un-shared first
    };
    Lineage cur_;                                         ///< the lineage the ring belongs to
    std::deque<Lineage> stash_;                           ///< parked lineages, newest last
    bool log_on_ = false;           ///< set by init_ring_log() once the pinned staging exists
    uint64_t stash_budget_ = 256ull << 20;
    int8_t* h_logq_ = nullptr;      ///< pinned: the last update's codes [kRows][N_] ...
    float* h_logd_ = nullptr;       ///< ... and scales [kRows][N_ / 32], filled by the update's graph
    int64_t pend_pos0_ = -1;        ///< positions the update in flight will leave in h_log*
    int pend_n_ = 0;
    std::vector<int64_t> slot_pos_;  ///< host shadow of the device ring tags: (epoch << 32 | position) of the row each slot holds, -1 none
    uint8_t* rb_q_ = nullptr;       ///< rebuild scratch (device): the window's codes, scales and positions
    float* rb_d_ = nullptr;
    int32_t* rb_pos_ = nullptr;
    uint64_t rb_bytes_ = 0;
    void log_stage(int64_t pos0, int n);       ///< an update of rows [pos0, pos0 + n) is queued: remember where its h_log* rows go, mark the slots
    void log_flush(int row_off = 0, const int8_t* q_src = nullptr, const float* d_src = nullptr);   ///< after the stream sync: move the staged rows into the lineage's log
    bool log_row(int64_t pos, const int8_t** q, const float** d) const;
    void log_rows(int64_t pos0, int n, const int8_t* q, const float* d);
    bool rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err);
    void stash_push(Lineage&& l);
    void invalidate_ring();                    ///< a new epoch: every slot is stale, the shadow forgets them
    bool record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                   const float* rt_override = nullptr, const int32_t* epoch_override = nullptr);
    int64_t ring_hi_ = 0;           ///< one past the highest position written in this epoch
    bool ctx_pending_ = false;      ///< context_async() queued rows nobody has waited for yet
    int32_t epoch_ = 0;             ///< stamped into the ring tags: a new epoch makes every older slot invalid
    int64_t* tag_ = nullptr;        ///< per ring slot: (epoch << 32 | position) of the row it holds, -1 none
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
    bool timing_ = false;
    bool launched_ = false;         ///< draft_launch ran, draft_finish has not
    int launch_n_ = 0;
    int64_t launch_pos0_ = 0;
    std::chrono::steady_clock::time_point launch_t0_{};
    bool fp16_ring_ = true;
    // Lazy batched context scratch (kCtxBatch = 64 rows, ~2.2 MiB) for fast zero-sync prompt context updates
    struct CtxBatch;
    CtxBatch* ctx_batch_ = nullptr;
    bool ensure_ctx_batch(std::string& err);
    void free_ctx_batch();
};

}  // namespace strata::core
