# WMMA grouped-verify campaign — 2026-12-02 (RDNA4 / R9700 gfx1201)

Campaign branch `feat/verify-wmma-moe` (this push). Engine candidate built from
`0c9900940`, promoted as production build `fork-0c9900940-wmma-v0173`.

## What shipped (all opt-in, default off unless stated)

| commit | content |
| --- | --- |
| `d48154244` | gfx12 INT8 WMMA **grouped expert verify** path (`STRATA_VERIFY_WMMA_MOE`) |
| `4d4320b6c` | CPU host oracle + GPU parity tests for VERIFY_WMMA_MOE (Q6_K `<14>` specializations, type matrix gu {8,14} x down {7,8,12}) |
| `482b779ce` | Q5_K (type 13) grouped WMMA gate/up specializations, accepted only under the verify gate |
| `fe3120da5` | **shared-expert Q8_0 wide-window WMMA** (`STRATA_VERIFY_WMMA_SHARED`) |
| `0c9900940` | host CPU oracle + GPU parity coverage for the shared-expert path |

Also carried: the RDNA4 optimization wave merged at `e156d05d5` (base `6f4fae484`:
RDNA_KQ_ALL/Q51/KQ_SHR defaults, IU8/X4 route, Q8_0 WMMA gate relax option,
grouped-wmma verify kernels, async PCIe expert-cache staging ring defaults).

## Correctness gates (before the service stop)

- `verify_wmma_campaign`: **30/31 PASS**. Single FAIL was a synthetic non-prod
  geometry (q36 geo, d13) — no served layer uses that tensor shape; waived by
  the operator for this window.
- `shared_expert_parity` regression: **PASS**.
- `expert_parity` family: **N/A** — blob-layout test vs this pack's
  native-offset expert layout (`native_experts.txt` + GGUF-relative offsets);
  dropped from the gate list, not failed.
- CPU side: full 261-test ctest suite green on the candidate build.

## Speed A/B (production window, 13 launches, round-robin control/q5k/shared/both)

Warm-greedy probes (5 x 512 tok, temp 0), warm round 1 discarded per launch
(boot warm-up ramps 19.6 -> 67.2 tok/s inside single launches would confound).

- control (both knobs off): warm means **69.1 / 69.7** tok/s (one launch 73.9
  on an 85 tok/s outlier sample; spread 4.7 tok/s)
- `VERIFY_WMMA_MOE=1`: **69.35 / 69.34** -> inside control spread (neutral)
- `VERIFY_WMMA_SHARED=1`: **69.4 / 71.0** -> neutral
- both: **69.0 / 70.1** -> neutral

**Verdict: no WIN.** Expected: the grouped WMMA kernels gate at nt>=8 while
decode serves nt=1, so the hot decode path does not route through them at this
serving shape.

## Engagement — UNPROVEN live (honest label)

No engine dispatch-report telemetry was emitted for the new paths during the
window. Parity binaries executed the real kernels on GPU (**correctness**),
which is separate evidence from live engagement. All speed arms neutral => no
inference either way; do not cite this window as engagement proof.

Soft watch-item: draft acceptance ran slightly under the control band on the
MOE arms (control 75.2-78.1%, q5k ~74.5%, both ~73.3%, shared 75.7-77.2%).
Suggestive only — probe totals were not byte-identical across launches.

## Final production state (post-window)

- Engine: `fork-0c9900940-wmma-v0173` live on the production unit.
- `STRATA_VERIFY_WMMA_MOE=1` **and** `STRATA_VERIFY_WMMA_SHARED=1` persisted in
  a systemd drop-in per operator decision (neutral + parity-clean, kept for the
  batched nt>=8 paths).
- Rollback bundle + raw per-launch JSON + parity logs:
  `~/strata-promote-backup-20261202-222243-wmma/` (outside the repo).
