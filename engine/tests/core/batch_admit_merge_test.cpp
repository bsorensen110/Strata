#include "strata/core/batch_admit_merge.hpp"
#include "strata/core/dflash2.hpp"

#include <cmath>
#include <cstdio>

using namespace strata::core;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

int main() {
    // 1. All-resident zero-doorbell path merges up to mt tokens from the tail.
    check(admit_merge_from(0, 47, 48, 16, true, false, 16) == 32, "all_ar merges last 16 tokens");
    check(admit_merge_from(40, 47, 48, 16, true, false, 16) == 40, "all_ar clamps at a0");

    // 2. Single-stage hybrid MoE merges the partial read_windows remainder + final token when rem + 1 <= mt.
    check(admit_merge_from(4703, 4711, 4712, 16, false, true, 16) == 4703,
          "4712-token chat prompt tail [4703, 4711) merges 8+1=9 rows into BGEN admission window");
    check(admit_merge_from(0, 47, 48, 16, false, true, 16) == 32,
          "48-token prompt [0, 47) leaves 2x16 to read_windows and merges 15+1=16 into BGEN admission");
    check(admit_merge_from(0, 61, 62, 16, false, true, 16) == 48,
          "62-token prompt [0, 61) leaves 3x16 to read_windows and merges 13+1=14 into BGEN admission");
    check(admit_merge_from(0, 32, 33, 16, false, true, 16) == -1,
          "exact multiple of win_w (rem == 0) does not split a full read_windows batch");
    check(admit_merge_from(0, 15, 16, 8, false, true, 16) == -1,
          "rem + 1 > mt does not merge");
    check(admit_merge_from(0, 47, 48, 16, false, false, 16) == -1,
          "multi-stage non-all_ar does not merge");
    check(admit_merge_from(0, 47, 48, 1, true, true, 16) == -1,
          "mt < 2 never merges");

    // 3. Inter-chunk decode budget subtracts mid-chunk layer-yield decode time when net_share is enabled.
    const double b_net = inter_chunk_decode_budget_ms(0.5, 1238.0, 88.0, true);
    check(std::fabs(b_net - 487.0) < 1e-6,
          "net inter-chunk decode budget subtracts mid-chunk decode from both chunk wall time and target budget");
    check(inter_chunk_decode_budget_ms(0.5, 300.0, 220.0, true) == 0.0,
          "net inter-chunk decode budget clamps to 0 when mid-chunk yields already satisfied decode_share");
    const double b_legacy = inter_chunk_decode_budget_ms(0.5, 1238.0, 88.0, false);
    check(std::fabs(b_legacy - 619.0) < 1e-6,
          "legacy inter-chunk decode budget preserves wall_ms * eff_share when net_share is off");

    // 4. single_stage_hybrid_admit_merge stays active on single-stage live verifier regardless of pcie_frac.
    check(single_stage_hybrid_admit_merge(true, 1, true),
          "single-stage live verifier enables hybrid admit merge even after pcie_auto_step raises pcie_frac");
    check(!single_stage_hybrid_admit_merge(false, 1, true),
          "merge_rem_on=false disables hybrid admit merge");
    check(!single_stage_hybrid_admit_merge(true, 2, true),
          "multi-stage pipeline disables hybrid admit merge");
    check(!single_stage_hybrid_admit_merge(true, 1, false),
          "inactive verifier disables hybrid admit merge");

    // 5. prompt_last_turn_boundary locates the prompt's turn checkpoint even when resume > turn_at (from_live BGEN).
    const int32_t chat_ids[62] = {
        1, 2, 100, 3, 4, 5, 100, 300, 6, 7, 100, 200
    };
    // Turn tokens at indices 2 (user), 6 (tail_role_token=300 at index 7), 10 (assistant=200 at index 11).
    check(prompt_last_turn_boundary(chat_ids, 62, 100, -1, true, -1) == 10,
          "finds last turn token at index 10 even when resume is 61");
    check(prompt_last_turn_boundary(chat_ids, 62, 100, 300, true, -1) == 6,
          "steps back across trailing tail_role_token turn to index 6");
    check(prompt_last_turn_boundary(chat_ids, 62, 100, -1, true, 10) == -1,
          "excludes root_at so shared system-prompt root checkpoint is not moved");
    check(prompt_last_turn_boundary(chat_ids, 62, 100, -1, false, -1) == -1,
          "req_ckpt=false returns -1");

    // 6. should_move_slot_checkpoints_to_solo moves checkpoints on both same-slot BGEN and full solo GEN handoff.
    check(should_move_slot_checkpoints_to_solo(true, true, 0, 0, false),
          "same-slot BGEN continuation moves checkpoints");
    check(should_move_slot_checkpoints_to_solo(true, true, -1, 0, false),
          "full slot->solo GEN handoff (admit_slot=-1, slot_ck=nullptr) moves checkpoints in O(1)");
    check(!should_move_slot_checkpoints_to_solo(true, true, -1, 0, true),
          "partial turn-checkpoint restore (has_slot_ck=true) preserves slot checkpoint copy");
    check(!should_move_slot_checkpoints_to_solo(true, true, 1, 0, false),
          "cross-slot BGEN (admit_slot=1 != slot_source=0) preserves slot checkpoint copy");
    check(!should_move_slot_checkpoints_to_solo(false, true, -1, 0, false),
          "slot_ckpt_move=false disables checkpoint move");

    // 7. dflash2_ring_copy_slots clamps copy width to [0, k_ring].
    constexpr int ring_slots = Dflash2Drafter::kRing;
    check(dflash2_ring_copy_slots(0, ring_slots) == 0, "empty ring copies 0 slots");
    check(dflash2_ring_copy_slots(62, ring_slots) == 62, "62-token conversation copies only its written slots");
    check(dflash2_ring_copy_slots(274, ring_slots) == 274, "274-token solo handoff copies only its written slots");
    check(dflash2_ring_copy_slots(ring_slots + 4712, ring_slots) == ring_slots, "wrapped ring copies full capacity");

    // 8. should_evict_batch_graph_for_vram prevents ROCm <512 MiB GTT paging (#2065).
    const size_t mib = 1024ULL * 1024ULL;
    check(should_evict_batch_graph_for_vram(510 * mib, 544 * mib, 16),
          "evicts LRU batch graph when free VRAM is below 544 MiB floor");
    check(!should_evict_batch_graph_for_vram(560 * mib, 544 * mib, 16),
          "keeps batch graph when free VRAM is above 544 MiB floor");
    check(!should_evict_batch_graph_for_vram(544 * mib, 544 * mib, 16),
          "keeps batch graph when free VRAM equals 544 MiB floor");
    check(!should_evict_batch_graph_for_vram(500 * mib, 0, 16),
          "disabled when floor is 0");
    check(!should_evict_batch_graph_for_vram(500 * mib, 544 * mib, 0),
          "does not evict when no batch graphs are cached");

    // 9. dflash2_begin_request_covered and dflash2_rewind_ring_hi prevent ring_hi_ from staying stuck
    //    at a prior long prompt's 4712-token high-water mark when a new request starts at resume == 0.
    check(dflash2_begin_request_covered(0, 0, 0),
          "cold start on an already-empty drafter is covered without invalidation");
    check(!dflash2_begin_request_covered(0, 0, 4712),
          "cold start (resume == 0) on a 4712-token drafter is NOT covered and must stash + invalidate_ring");
    check(!dflash2_begin_request_covered(0, 0, 52),
          "cold start (resume == 0) on a 52-token drafter is NOT covered and must stash + invalidate_ring");
    check(dflash2_begin_request_covered(64, 64, 64),
          "exact continuation at resume == 64 is covered");
    check(dflash2_begin_request_covered(100, 64, 120),
          "rewind within same conversation (lcp 100 >= resume 64) is covered");
    check(!dflash2_begin_request_covered(32, 64, 120),
          "diverged prefix (lcp 32 < resume 64) is not covered");
    check(dflash2_rewind_ring_hi(120, 64) == 64,
          "rewind from 120 to 64 clamps ring_hi_ to 64");
    check(dflash2_rewind_ring_hi(40, 64) == 40,
          "ring_hi_ below resume is unchanged");
    check(dflash2_rewind_ring_hi(4712, 0) == 0,
          "rewind to 0 resets ring_hi_ to 0");

    // 10. dflash2_tail_shift_overlaps detects overlapping [head_n, head_n + tail_m) -> [0, tail_m) D2D copies.
    check(!dflash2_tail_shift_overlaps(0, 8), "head_n == 0 has no shift");
    check(dflash2_tail_shift_overlaps(1, 8), "adm_rows == 9 (head_n=1, tail_m=8) overlaps [1,9) with [0,8)");
    check(dflash2_tail_shift_overlaps(7, 8), "adm_rows == 15 (head_n=7, tail_m=8) overlaps [7,15) with [0,8)");
    check(!dflash2_tail_shift_overlaps(8, 8), "adm_rows == 16 (head_n=8, tail_m=8) is disjoint [8,16) -> [0,8)");
    check(!dflash2_tail_shift_overlaps(9, 8), "head_n > tail_m is disjoint");

    // 10b. dflash2_plan_tap_rows chunks 9..16 committed rows (lookup-max-t 16 / deferred df2) into head context + tail draft.
    for (int n = 1; n <= 8; ++n) {
        const auto p = dflash2_plan_tap_rows(n, 8);
        check(p.head_n == 0 && p.tail_m == n && !p.overlap_shift, "n <= 8 needs no prefix context or shift");
    }
    for (int n = 9; n <= 15; ++n) {
        const auto p = dflash2_plan_tap_rows(n, 8);
        check(p.head_n == n - 8 && p.tail_m == 8 && p.overlap_shift, "n in 9..15 requires overlap-safe shift");
    }
    {
        const auto p16 = dflash2_plan_tap_rows(16, 8);
        check(p16.head_n == 8 && p16.tail_m == 8 && !p16.overlap_shift, "n == 16 shifts disjoint [8,16) -> [0,8)");
        const auto p0 = dflash2_plan_tap_rows(0, 8);
        check(p0.head_n == 0 && p0.tail_m == 0 && !p0.overlap_shift, "n <= 0 yields empty plan");
    }

    // 11. dflash2_clone_eager_single_graphs skips 16 per-slot single-slot graph captures when batch_body_on is true.
    check(dflash2_clone_eager_single_graphs(false, true),
          "main drafter (!blob_shared) always captures single-slot graphs");
    check(dflash2_clone_eager_single_graphs(true, false),
          "slot clone captures single-slot graphs when batch_body_on is disabled");
    check(!dflash2_clone_eager_single_graphs(true, true),
          "slot clone skips eager single-slot graph capture when batch_body_on is enabled");

    if (g_fail == 0) std::printf("batch_admit_merge_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
