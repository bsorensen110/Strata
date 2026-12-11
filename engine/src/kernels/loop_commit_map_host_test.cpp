// src/kernels/loop_commit_map_host_test.cpp - Host unit test for LoopCommitMap (L1 batched commit slot mapping).
#include "strata/kernels/loop_adapter.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

void test_t2_full_model_mapping() {
    using namespace strata::kernels;
    // Qwen3.8-Flash-Next T=2 schedule: 48 layers, qsa_interval=4, core=[16,32).
    //   pass 0 [0,32):  GDN 0..23, QSA 0..7
    //   pass 1 [16,32): GDN 36..47, QSA 12..15
    //   pass 0 [32,48): GDN 24..35, QSA 8..11
    std::vector<LoopStep> plan;
    int64_t g = 0, q = 0;
    for (int64_t l = 0; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }
    int64_t eg = 36, eq = 12;
    for (int64_t l = 16; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 1;
        if ((l % 4) == 3) s.qsa_slot = eq++;
        else s.gdn_slot = eg++;
        plan.push_back(s);
    }
    for (int64_t l = 32; l < 48; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }

    const LoopCommitMap cmap = build_loop_commit_map(plan, 4, 0, 0);
    CHECK(cmap.gdn_contiguous);
    CHECK(cmap.qsa_contiguous);
    CHECK(cmap.gdn_layers.size() == 48);
    CHECK(cmap.qsa_layers.size() == 16);

    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < 48; ++l) {
        if ((l % 4) == 3) CHECK(cmap.qsa_layers[(size_t) qi++] == l);
        else CHECK(cmap.gdn_layers[(size_t) gi++] == l);
    }
    int64_t xgi = 36, xqi = 12;
    for (int64_t l = 16; l < 32; ++l) {
        if ((l % 4) == 3) CHECK(cmap.qsa_layers[(size_t) xqi++] == l);
        else CHECK(cmap.gdn_layers[(size_t) xgi++] == l);
    }
}

void test_split_stage_and_non_contiguous_fallback() {
    using namespace strata::kernels;
    // Split stage [16, 48): base GDN 12..35, base QSA 4..11, extra GDN 36..47, extra QSA 12..15.
    std::vector<LoopStep> plan;
    int64_t g = 12, q = 4;
    for (int64_t l = 16; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }
    int64_t eg = 36, eq = 12;
    for (int64_t l = 16; l < 32; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 1;
        if ((l % 4) == 3) s.qsa_slot = eq++;
        else s.gdn_slot = eg++;
        plan.push_back(s);
    }
    for (int64_t l = 32; l < 48; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if ((l % 4) == 3) s.qsa_slot = q++;
        else s.gdn_slot = g++;
        plan.push_back(s);
    }

    const LoopCommitMap split = build_loop_commit_map(plan, 4, 12, 4);
    CHECK(split.gdn_contiguous);
    CHECK(split.qsa_contiguous);
    CHECK(split.gdn_layers.size() == 36);
    CHECK(split.qsa_layers.size() == 12);
    CHECK(split.gdn_layers[0] == 16);
    CHECK(split.gdn_layers[24] == 16);  // ordinal 36 - 12 = 24 -> pass-1 layer 16
    CHECK(split.qsa_layers[0] == 19);
    CHECK(split.qsa_layers[8] == 19);   // ordinal 12 - 4 = 8 -> pass-1 layer 19

    // Gap in slot ordinals must mark contiguous=false so caller falls back safely.
    std::vector<LoopStep> gap = plan;
    gap[0].gdn_slot = 99;
    const LoopCommitMap gmap = build_loop_commit_map(gap, 4, 12, 4);
    CHECK(!gmap.gdn_contiguous);
    CHECK(gmap.qsa_contiguous);
}

}  // namespace

int main() {
    test_t2_full_model_mapping();
    test_split_stage_and_non_contiguous_fallback();
    std::printf("loop_commit_map_host_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
