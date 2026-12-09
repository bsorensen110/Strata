# Cross-vendor port: Seabraid hardware-agnostic tier onto fork-main

Branch `feature/xvendor-seabraid`, milestone M2 (build-complete), 2026-12-03.
Upstream base of the ported series: Seabraid `origin/main@8eac5e4dd` (Strata v0.2.15).
Every commit is `xvendor`-prefixed, one cluster per commit or family; full audit trail in the
branch's `.xvendor/ledger.log` (untracked working notes: briefs, per-cluster reports, parked-hunk evidence).

## What is in (with Seabraid integration flags ON at runtime where applicable)

- Shared-memory channel + vendor-neutral device API (`device_cuda.hpp` / `device_hip.hpp`): the entire hardware-agnostic tier (59 patches).
- Expert-residency engine APIs: file-extent reads (`extents=2` wire), blob retier (`--retier-promote seabraid|seabraid-swap`, engine `seabraid_retier`), D4 MMQ *staged-fused* prompt tier (partial), prefill remote-expert integration (partial: 11 of 17 hunks; the 6 MMQ-path hunks are parked).
- Out-of-process helper tier: `seabraid-helper`, `seabraid-sums`, retier call site — built by default now; any GPU vendor's card can serve `remote_experts=2` over shared memory.
- Adapter libraries (`seabraid_strata_*`) build inside the Strata tree via `STRATA_SEABRAID_SOURCE_DIR`.
- Restored llama.cpp MMQ prompt kernels behind default-OFF option `STRATA_RESTORE_MMQ` (HIP path verified for gfx1201): restores the fork-native MMQ prompt mode removed upstream in November; default builds still enforce the stub-only invariant via the fork's negative-symbol tests.

## What is deliberately out

- v7 adapter mailbox (private decode tier, expert pyramid ladder, file-moves placement): engine-path design work against the fork's evolved routing/hybrid architecture, not patchable; evidence in `.xvendor/C7-parked-mailbox.txt`.
- D4-on-MMQ product walk (6 hunks): needs a selection-contract design; evidence in `.xvendor/C8b-repark-notes.txt`.
- nvfp4 vendor path (unneeded for this target), CUDA helper *execution* (needs the NVIDIA driver phase on the 4060 Ti).

## Invariants

- With Seabraid integration flags off, no engine behavior changes; the 12-row window (`STRATA_WINDOW_MAX_T=12`) and all fork features are intact.
- `STRATA_RESTORE_MMQ=OFF` (default): build tree bit-identical selection to pre-port; negative-symbol tests still run.
- No legacy layout paths (`^src/`, `^tests/`) are ever committed; legacy leftovers archived outside the repo.

## Reproduction

- Configure: `.xvendor/configure.sh` (window 12; helper/sums default ON; `SEABRAID_STRATA_SOURCE_DIR` set).
- MMQ-on variant: same configure plus `-DSTRATA_RESTORE_MMQ=ON` (see `.xvendor/configure-mmqon.sh` pattern in `.xvendor/C7-report.md`).
- Build dirs of record: `build-hip-xvendor` (default), `build-hip-mmqon` (MMQ-on).

## Acceptance ladder (runtime, not yet run)

1. Flags-off bit-parity vs deployed engine. 2. R9700 D4 streamed-fused smoke. 3. Helper loopback smoke (helper on the same or second card). 4. MMQ-mode prefill check with option ON. 5. NVIDIA leg after the driver decision: helper on the 4060 Ti serving the R9700 engine (capacity, not speed).

## Next design milestones

- M3: v7 parity (private tier + pyramid) — needs a spec on fork-side rung ownership before coding.
- C8c: D4-on-MMQ selection-contract design.
- Upstream conversation: this branch is the candidate vehicle for issue #420.
