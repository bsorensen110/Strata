// lost_rows_test (L10): the pure plan for the rows a lost expert helper owed (include/strata/core/lost_rows.hpp).  No pool, no
// source, no GPU: which expert runs over which token rows, the MAXT split, and which tokens then need an activation.
#include <cstdio>
#include <vector>

#include "strata/core/lost_rows.hpp"

using strata::core::LostRowsPlan;
using strata::core::plan_lost_rows;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    constexpr int K = 4, NE = 16;
    LostRowsPlan p;
    // ---- grouping: 3 tokens, the helper owned experts 5 and 9; first-seen order, ascending entries, one job per expert
    {
        const int32_t ids[3 * K] = {1, 5, 2, 9,    5, 3, 9, 4,    6, 7, 8, 5};
        std::vector<uint8_t> lost(3 * K, 0);
        for (int i = 0; i < 3 * K; ++i) lost[(size_t) i] = ids[i] == 5 || ids[i] == 9;
        plan_lost_rows(ids, lost.data(), 3, K, NE, 16, p);
        CHECK(p.jobs.size() == 2);
        CHECK(p.jobs[0].expert == 5 && p.jobs[0].entries == (std::vector<int32_t>{1, 4, 11}));
        CHECK(p.jobs[1].expert == 9 && p.jobs[1].entries == (std::vector<int32_t>{3, 6}));
        // ---- the token set: every token here has a lost pick
        CHECK(p.need_act == (std::vector<uint8_t>{1, 1, 1}));
    }
    // ---- the token set is only the tokens with a lost pick
    {
        const int32_t ids[3 * K] = {1, 2, 3, 4,    5, 6, 7, 8,    9, 10, 11, 12};
        std::vector<uint8_t> lost(3 * K, 0);
        lost[(size_t) (1 * K + 2)] = 1;   // token 1, slot 2 (expert 7)
        plan_lost_rows(ids, lost.data(), 3, K, NE, 16, p);
        CHECK(p.jobs.size() == 1 && p.jobs[0].expert == 7 && p.jobs[0].entries == (std::vector<int32_t>{6}));
        CHECK(p.need_act == (std::vector<uint8_t>{0, 1, 0}));
    }
    // ---- the MAXT split: 17 tokens all routing expert 3 in slot 0 -> a job of 16 and a job of 1 over the same expert
    {
        constexpr int T = 17;
        std::vector<int32_t> ids((size_t) T * K);
        std::vector<uint8_t> lost((size_t) T * K, 0);
        for (int t = 0; t < T; ++t) { for (int j = 0; j < K; ++j) ids[(size_t) (t * K + j)] = 10 + j; ids[(size_t) (t * K)] = 3; lost[(size_t) (t * K)] = 1; }
        plan_lost_rows(ids.data(), lost.data(), T, K, NE, 16, p);
        CHECK(p.jobs.size() == 2);
        CHECK(p.jobs[0].expert == 3 && p.jobs[0].entries.size() == 16 && p.jobs[1].expert == 3 && p.jobs[1].entries.size() == 1);
        CHECK(p.jobs[1].entries[0] == 16 * K);
        // and a smaller max_t splits at that width
        plan_lost_rows(ids.data(), lost.data(), T, K, NE, 8, p);
        CHECK(p.jobs.size() == 3 && p.jobs[0].entries.size() == 8 && p.jobs[1].entries.size() == 8 && p.jobs[2].entries.size() == 1);
    }
    // ---- nothing lost -> nothing planned; an out-of-range id is skipped, not indexed
    {
        const int32_t ids[K] = {1, 2, 99, -1};
        std::vector<uint8_t> none(K, 0), all(K, 1);
        plan_lost_rows(ids, none.data(), 1, K, NE, 16, p);
        CHECK(p.jobs.empty() && p.need_act == (std::vector<uint8_t>{0}));
        plan_lost_rows(ids, all.data(), 1, K, NE, 16, p);
        CHECK(p.jobs.size() == 2 && p.jobs[0].expert == 1 && p.jobs[1].expert == 2);
    }
    if (g_fail == 0) { std::printf("ALL OK\n"); return 0; }
    std::printf("FAILED: %d\n", g_fail);
    return 1;
}
