// d4_plan_test: D4's host-side layer plan (include/strata/prefill/d4_plan.hpp), CPU only.
//
//   1 path   : handing experts to the expert process must not change the path card 1's own experts take (fused int8 kernels or
//              MMQ).  This is the D4 precision root cause: the first D4 forced MMQ on every layer it touched, which on a HIP
//              gfx12 engine (fused by default) changed card 1's own experts, KL ~0.03 against the fused path.
//   2 split  : every routed pick is exactly one of card 1's or the expert process's; the masked ids keep card 1's picks and
//              nothing else; the rows of the handed-over picks are distinct, inside [local_rows, valid), one contiguous block per
//              expert in (token, k) order, and row_tok names the pick's token (the failure path computes them from these).
//   3 limits : nothing handed over (a plan equal to the unmasked routing); everything handed over; ids out of range ignored.
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include "strata/prefill/d4_plan.hpp"

using strata::prefill::D4Split;
using strata::prefill::ExpertPath;
using strata::prefill::d4_split;
using strata::prefill::d4_snapshot;
using strata::prefill::expert_path;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static void check_path() {
    for (const bool fused_ok : {false, true})
        CHECK(expert_path(fused_ok, true) == expert_path(fused_ok, false));   // D4 never changes card 1's own path
    CHECK(expert_path(true, true) == ExpertPath::kFused);                      // a fused-capable layer stays fused under D4
    CHECK(expert_path(false, true) == ExpertPath::kMmq);
}

static void check_split(int64_t T, int64_t K, int32_t E, uint32_t seed, int holds_mode) {
    std::mt19937 rng(seed);
    std::vector<int32_t> ids((size_t) (T * K));
    for (auto& v : ids) v = (int32_t) (rng() % (uint32_t) (E + 2)) - 1 + ((rng() % 50 == 0) ? E : 0);   // includes -1 and E.. (out of range)
    std::vector<uint8_t> hold((size_t) E), res((size_t) E);
    for (int32_t e = 0; e < E; ++e) {
        hold[(size_t) e] = holds_mode == 0 ? 0 : holds_mode == 2 ? 1 : (rng() % 3 == 0);
        res[(size_t) e] = holds_mode == 2 ? 0 : (rng() % 4 == 0);
    }
    D4Split s;
    d4_split(ids.data(), T, K, E, [&](int32_t e) { return hold[(size_t) e] != 0; }, [&](int32_t e) { return res[(size_t) e] != 0; }, s);

    int64_t valid = 0, rem = 0;
    std::set<int32_t> rows;
    std::vector<int32_t> seen_rows_of((size_t) E, 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids[(size_t) i];
        const bool in_range = e >= 0 && e < E;
        valid += in_range;
        const bool remote = in_range && hold[(size_t) e] && !res[(size_t) e];
        rem += remote;
        CHECK((s.ids_local[(size_t) i] == -1) == (remote || e == -1));                 // masked iff handed over (or already -1)
        if (!remote) CHECK(s.ids_local[(size_t) i] == e && s.remote_slot[(size_t) i] == -1);
        if (remote) {
            const int32_t row = s.remote_slot[(size_t) i];
            CHECK(row >= s.local_rows && row < s.local_rows + s.rows_rem);
            CHECK(rows.insert(row).second);                                             // distinct rows
            CHECK(row >= s.off[(size_t) e] && row < s.off[(size_t) e] + s.cnt[(size_t) e]);
            CHECK(s.row_tok[(size_t) row] == (int32_t) (i / K));                        // the row's token
            CHECK(row == s.off[(size_t) e] + seen_rows_of[(size_t) e]++);               // (token, k) order inside the expert
        }
    }
    CHECK(s.rows_rem == rem);
    CHECK(s.local_rows == valid - rem);
    CHECK((int64_t) rows.size() == rem);
    if (rem > 0) CHECK(*rows.begin() == s.local_rows && *rows.rbegin() == valid - 1);   // one dense block after card 1's rows
    for (int32_t e = 0; e < E; ++e) CHECK((s.mask[(size_t) e] != 0) == (s.cnt[(size_t) e] > 0 && hold[(size_t) e] && !res[(size_t) e]));
    if (holds_mode == 0) CHECK(rem == 0 && s.local_rows == valid);
}

int main() {
    check_path();
    {
        std::vector<uint8_t> live{0, 1, 0, 1};
        const auto snapshot = d4_snapshot(2, 2, [&](int64_t l, int32_t e) { return live[(size_t) l * 2 + e] != 0; });
        std::fill(live.begin(), live.end(), 0);   // helper closes after the streamed plan was built
        const int32_t ids[] = {0, 1};
        D4Split split;
        d4_split(ids, 1, 2, 2, [&](int32_t e) { return snapshot[2 + (size_t) e] != 0; },
                 [](int32_t) { return false; }, split);
        CHECK(snapshot[3] && split.rows_rem == 1 && split.ids_local[1] == -1 && split.remote_slot[1] >= 0);
    }
    for (uint32_t seed = 1; seed <= 40; ++seed) check_split(37, 10, 64, seed, (int) (seed % 3));
    check_split(1, 10, 512, 7, 1);
    check_split(4188, 10, 512, 9, 1);
    if (g_fail) { std::printf("d4_plan_test: %d FAILED\n", g_fail); return 1; }
    std::printf("d4_plan_test: ok\n");
    return 0;
}
