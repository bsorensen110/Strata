#pragma once
// D4 (STRATA_PREFILL_REMOTE_COMPUTE): the host-side plan of one MoE layer of a prompt chunk - which picks go to the expert
// process, what card 1 keeps, and where the expert card's picks land if card 1 has to compute them itself.  Host only (no GPU
// runtime, no engine state), so prefill.cpp and tests/prefill/d4_plan_test.cpp run ONE definition of it.
//
// WHY THIS EXISTS (the D4 precision root cause).  D4 first took the host-grouped MMQ expert path on every layer it touched,
// because that path has the host's routing in hand.  On an engine whose default prompt path is the fused int8 kernels
// (HIP gfx12) that silently changed card 1's OWN experts from the fused to the MMQ kernels for the whole chunk - a
// kernel change worth KL ~0.03 against the fused path (the engine's own gfx12 MMQ note), unrelated to the experts D4 moved.
// The plan below needs only the routed ids, so the fused path can serve a D4 layer too: remote picks are masked out of the
// ids the fused grouping sees (`ids_local`), and card 1's failure path knows their rows (`off`/`cnt`/`row_tok`/`remote_slot`).
#include <cstdint>
#include <vector>

namespace strata::prefill {

/// The path card 1's own experts take for a layer.  D4 must never change it (one rule, one place; d4_plan_test pins it).
enum class ExpertPath { kMmq, kFused };

/// `fused_ok`: the layer would take the fused kernels without D4.  `d4`: this layer hands experts to the expert process.
/// The answer does not depend on `d4` - that independence is the point: D4 moves picks, it does not change how the
/// picks card 1 keeps are computed.
inline ExpertPath expert_path(bool fused_ok, bool d4) {
    (void) d4;
    return fused_ok ? ExpertPath::kFused : ExpertPath::kMmq;
}

template <class Holds>
inline std::vector<uint8_t> d4_snapshot(int64_t layers, int32_t experts, Holds holds) {
    std::vector<uint8_t> snapshot((size_t) layers * (size_t) experts);
    for (int64_t l = 0; l < layers; ++l)
        for (int32_t e = 0; e < experts; ++e)
            snapshot[(size_t) l * (size_t) experts + (size_t) e] = holds(l, e);
    return snapshot;
}

struct D4Split {
    std::vector<uint8_t> mask;          ///< per expert: handed to the expert process this layer (routed, held there, not on card 1)
    int64_t rows_rem = 0;               ///< picks handed over
    int64_t local_rows = 0;             ///< picks card 1 keeps (rows [0, local_rows) of Dm); ids outside [0, n_expert) are in neither
    std::vector<int32_t> ids_local;     ///< T*K: the router's ids with every handed-over pick replaced by -1 (what the grouping sees)
    std::vector<int32_t> remote_slot;   ///< T*K: the Dm row of a handed-over pick if card 1 computes it, else -1
    std::vector<int32_t> off, cnt;      ///< per expert (n_expert + 1 offsets): rows [off[e], off[e] + cnt[e]) of Dm hold expert e's picks
    std::vector<int32_t> row_tok;       ///< per Dm row (absolute index, as Card1Rows reads it): the token of a handed-over row
};

/// `holds(e)`: the expert process holds expert e of this layer.  `on_card1(e)`: card 1 has it resident (it keeps those: no copy
/// needed).  Rows of handed-over experts go after card 1's own, expert id ascending, picks in (token, k) order inside one.
template <class Holds, class OnCard1>
inline void d4_split(const int32_t* ids, int64_t T, int64_t K, int32_t n_expert, Holds holds, OnCard1 on_card1, D4Split& s) {
    const int64_t n = T * K;
    s.mask.assign((size_t) n_expert, 0);
    s.cnt.assign((size_t) n_expert + 1, 0);
    s.off.assign((size_t) n_expert + 1, 0);
    s.ids_local.assign((size_t) n, -1);
    s.remote_slot.assign((size_t) n, -1);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < n_expert) ++s.cnt[(size_t) ids[i]];
    int64_t rem = 0, valid = 0;
    for (int32_t e = 0; e < n_expert; ++e) {
        valid += s.cnt[(size_t) e];
        s.mask[(size_t) e] = s.cnt[(size_t) e] > 0 && holds(e) && !on_card1(e) ? 1 : 0;
        if (s.mask[(size_t) e]) rem += s.cnt[(size_t) e];
    }
    s.rows_rem = rem;
    s.local_rows = valid - rem;
    int32_t r = (int32_t) s.local_rows;
    for (int32_t e = 0; e < n_expert; ++e)
        if (s.mask[(size_t) e]) { s.off[(size_t) e] = r; r += s.cnt[(size_t) e]; }
    s.row_tok.assign((size_t) valid, 0);
    std::vector<int32_t> next(s.off.begin(), s.off.begin() + n_expert);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        const bool mine = e >= 0 && e < n_expert && s.mask[(size_t) e];
        s.ids_local[(size_t) i] = mine ? -1 : e;
        if (!mine) continue;
        const int32_t row = next[(size_t) e]++;
        s.remote_slot[(size_t) i] = row;
        s.row_tok[(size_t) row] = (int32_t) (i / K);
    }
}

} // namespace strata::prefill
