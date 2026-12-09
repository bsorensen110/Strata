#pragma once
// D4 (STRATA_PREFILL_REMOTE_COMPUTE): while a prompt is read, the experts the other card holds are computed ON that card
// (its expert process, over the seabraid channel's prefill region) instead of card 1 copying their weights across PCIe.
// This header holds the two pieces both sides and the tests share:
//   * the per-chunk byte/time model that chooses compute vs lend (pure: unit-tested without a GPU)
//   * NativePicks: "compute these (token, expert) picks' rows on this device" - the native grouped expert kernels the
//     decode path already runs on both cards, used by the expert process to serve a request AND by card 1 to compute a
//     failed request's experts itself (one definition of that call sequence, two callers).
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// ---- the cost model ----------------------------------------------------------------------------------------------------
/// What one prompt chunk would cost each way.  Rates are bytes or picks per second.
struct PrefillCostIn {
    int64_t tokens = 0, layers = 0, k = 0, n_expert = 0, hidden = 0;
    double remote_bytes = 0;   ///< blob bytes of every expert the other card holds (all layers)
    double pick_share = 0;     ///< share of (token, k) picks routed to those experts (measured, seeded by their count share)
    bool stream_all = false;   ///< the chunk streams every non-resident expert whatever its routing (T >= stream_all_min)
    double lend_Bps = 0;       ///< lending: other card VRAM -> host -> card 1, end to end
    double wire_Bps = 0;       ///< compute: the prefill region's rows and sums through host memory and the other card's link
    double pick_rate = 0;      ///< compute: picks per second the other card's expert kernels sustain
    double layer_s = 0;        ///< compute: fixed cost per layer request (publish, wake, launch, answer)
    int row_bytes = 2;         ///< compute: bytes per row element on the wire (2 fp16, 4 f32)
};
struct PrefillChoice {
    bool compute = false;
    double t_lend = 0, t_compute = 0, lend_bytes = 0, wire_bytes = 0, picks = 0;
};

/// Defaults, each a measurement or a stated estimate (STRATA_D4_* environment variables override them):
///   lend 1.8 GB/s   MEASURED 2026-11-09: 13 GiB lent for a 3.5k prompt in the 75-85% of its 9.7 s spent in `wait copy`
///   pick 2.0e5/s    MEASURED (D8 SEABRAID_STRATA_CARD_BENCH, 16 rows/expert): 24 GB NVIDIA GPU 226k, 32 GB AMD GPU 270k, 12 GB NVIDIA GPU 167k rows/s; the 24 GB NVIDIA GPU's, rounded down
///   wire 3.0 GB/s   ESTIMATE: half of PCIe 3.0 x8 (the 24 GB NVIDIA GPU's link), pageable copies both ways; not measured yet
///   layer 100 us    MEASURED: a decode layer request's round trip is 65-78 us (helper zero-copy off, 2026-11-06)
inline constexpr double kD4LendBps = 1.8e9, kD4PickRate = 2.0e5, kD4WireBps = 3.0e9, kD4LayerS = 1.0e-4;

/// The model.  WHY THESE TERMS: they are the costs that DIFFER between the two modes; card 1's attention, router and own
/// experts are the same work either way.  Lending moves every held blob a chunk touches over the other card's link once per
/// chunk (all of them when the chunk streams, else the share a uniform routing of T tokens touches); computing moves a
/// fixed 4H + 8K bytes per token per layer (PrefillRegion::token_bytes) and runs the picks there.  Lending saturates
/// with T, computing grows with T, so computing wins below a crossover and the model picks per chunk.
inline PrefillChoice prefill_cost(const PrefillCostIn& c) {
    PrefillChoice r;
    const double T = (double) c.tokens, L = (double) c.layers, K = (double) c.k;
    const double touched = c.stream_all ? 1.0 : 1.0 - std::pow(1.0 - K / (double) c.n_expert, T);
    r.lend_bytes = c.remote_bytes * touched;
    r.t_lend = c.lend_Bps > 0 ? r.lend_bytes / c.lend_Bps : 1e30;
    r.picks = T * K * L * c.pick_share;
    r.wire_bytes = T * L * ((double) (c.row_bytes + 2) * (double) c.hidden + 8.0 * K);
    r.t_compute = (c.pick_rate > 0 ? r.picks / c.pick_rate : 1e30) + (c.wire_Bps > 0 ? r.wire_bytes / c.wire_Bps : 1e30) +
                  L * c.layer_s;
    r.compute = r.t_compute < r.t_lend;
    return r;
}

/// The chunk size where the two are equal in the streamed (saturated) regime: below it computing wins.  A function of the
/// model's inputs only (the report line and the tests read it); +inf when computing always wins, 0 when it never does.
inline double prefill_crossover_tokens(const PrefillCostIn& c) {
    const double L = (double) c.layers, K = (double) c.k;
    const double per_tok = K * L * c.pick_share / c.pick_rate + L * ((double) (c.row_bytes + 2) * (double) c.hidden + 8.0 * K) / c.wire_Bps;
    const double fixed = c.remote_bytes / c.lend_Bps - L * c.layer_s;
    if (fixed <= 0) return 0;
    return per_tok > 0 ? fixed / per_tok : INFINITY;
}

// ---- NativePicks: the expert process's (and card 1's fallback's) device runner ----------------------------------------
/// Device buffers and the call sequence for "rows of these picks on this device": optional Hadamard rotation (APR), q8_1
/// activations, the native grouped expert kernels.  Capacities grow on first use (cudaMalloc on the CURRENT device) and are
/// kept; nothing here is allocated by a process that never reads a prompt this way.  Not thread-safe; one stream.
class NativePicks {
public:
    NativePicks() = default;
    ~NativePicks();
    NativePicks(const NativePicks&) = delete;
    NativePicks& operator=(const NativePicks&) = delete;
    /// The activations of `n_tok` tokens (f32, device, n_tok x H) for `layer`: rotated if its gate/up is Hadamard-folded,
    /// then q8_1.  Valid for run() until the next call.
    bool input(int64_t layer, const float* x_dev, int64_t n_tok, void* stream, std::string& err);
    /// Rows of `ng` groups (blob `ptr[g]` on this device, entries [start[g], start[g+1])) into `out_dev` (row ent_row[e]
    /// gets token ent_tok[e]'s product, H floats).  Host tables, uploaded here.
    bool run(int64_t layer, const unsigned long long* ptr, const int32_t* start, int32_t ng, const int32_t* ent_row,
             const int32_t* ent_tok, int32_t ne, float* out_dev, void* stream, std::string& err);
    bool reserve(int64_t layer, int64_t tokens, int32_t max_groups, int32_t max_entries, std::string& err);
    void release();

private:
    bool grow(void** p, size_t& cap, size_t want, std::string& err);
    void *q8_ = nullptr, *xr_ = nullptr, *scratch_ = nullptr, *meta_ = nullptr;
    size_t q8_cap_ = 0, xr_cap_ = 0, scratch_cap_ = 0, meta_cap_ = 0;
    const float *sx_ = nullptr, *sh_ = nullptr;   // APR sign vectors on this device (hadamard_device_signs: process-wide)
    int64_t n_tok_ = 0;
    std::vector<uint8_t> host_;                   // run()'s tables before their one upload
};

class ExpertSource;

/// D4's failure path on CARD 1: when the expert process could not answer a layer, card 1 computes that layer's handed-over
/// picks itself - each expert's blob read from `files`, copied to this device and run through NativePicks into the
/// prompt path's own rows (row r of `Dm` gets token row_tok[r]'s product), after which the plain combine sums every row.
/// Slow (one expert at a time, synchronous) and only ever run after a loud failure; correctness, not speed, is its job.
/// It reads the FILES, never the expert card: the card that just failed is the last place to ask for bytes.
class Card1Rows {
public:
    Card1Rows() = default;
    ~Card1Rows();
    Card1Rows(const Card1Rows&) = delete;
    Card1Rows& operator=(const Card1Rows&) = delete;
    /// `experts` (n of them) of `layer`: rows [off[e], off[e] + cnt[e]) of Dm.  `x_dev`: the layer's f32 input, T x H.
    bool run(int64_t layer, const float* x_dev, int64_t T, const int32_t* experts, int n, const int32_t* off,
             const int32_t* cnt, const int32_t* row_tok, float* Dm, ExpertSource& files, void* stream, std::string& err);
    bool reserve(int64_t tokens, std::string& err);

private:
    NativePicks np_;
    uint8_t* host_ = nullptr;   // pinned staging for one blob
    void* blob_ = nullptr;      // the blob on this device
    size_t cap_ = 0;
};

} // namespace strata::core
