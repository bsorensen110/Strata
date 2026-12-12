# P1 — DF2 multi-block cross-depth verification

## Gate 1: current-path inventory

- **Draft entry and verification:** `engine/src/program/generate.cpp:1750-1816` gathers committed verifier tap rows, then calls `Dflash2Drafter::draft()`. The serial decode path calls this at `generate.cpp:27601` and passes candidate tokens into the next window; `Verifier::run()` executes that window at `generate.cpp:28132`. The batch path launches a DF2 draft from the slot's committed rows at `generate.cpp:21169-21180` and completes it at `generate.cpp:21320`.
- **Pass-0 / loop taps:** `engine/include/strata/kernels/loop_adapter.hpp:283-308` defines loop ordering and `loop_tap_pass()`: a core tap is eligible only on the last recurrent pass. The verifier applies this filter at `engine/src/core/verify.cpp:2671-2677` (block-input taps) and `4828-4836` (output taps). The current captured tap buffer is indexed by token row and requested tap layer, not by recurrence depth.
- **Pass-0 KV reuse boundary:** `engine/src/core/dflash2.cpp:966-1040` records context K/V in the DF2 ring; `2130-2349` updates context rows. `engine/include/strata/core/dflash2.hpp:1-9, 108-145` documents that the ring contains committed context rows and the draft block's keys are kept outside it. Thus rejected draft rows do not need rollback from this ring.
- **Layer-split tap gathers and waits:** `engine/src/core/verify.cpp:1096-1132` copies each stage's tap rows to the drafter's landing buffer, records a per-stage event, and makes the drafter stream wait on it. The expert/MoE path's host publication waits are in `verify.cpp:4619-4639` (GPU plan), `4657-4670` (PCIe share), and `4706-4723` (GPU/CPU result rows), before the grouped expert work consumes those buffers.
- **Existing DF2 proposal shape:** `engine/include/strata/core/dflash2.hpp:1-9, 173-191` describes one 8-row block producing at most seven sequential drafts from one draft forward pass. `draft()`/`draft_finish()` expose one token/probability per draft row; optional selector candidate tables are diagnostics or sampled-walk inputs, not recurrence-depth candidates.
- **Serial and batch parity surface:** the serial helper is shared by the one-shot and serving paths (`generate.cpp:27601`, `30508`); batch slot drafting is a separate launch/finish route (`generate.cpp:20894-21010`, `21169-21320`). Any runtime implementation must cover both or explicitly refuse batch mode.

## Evidence-based feasibility decision

The current ring and capture layout cannot represent a candidate's recurrence depth: verifier taps are stored by row and model layer, and looped-core taps are filtered to the final pass. Adding depth candidates would require retaining/indexing additional per-pass tap sets and defining how one DF2 context ring consumes them; neither exists in the code above. The supplied literature and supporting notes could not be read in this non-interactive run (both file-view and read-only shell access were denied), so their proposal details and approximate anchors remain unverified. No engine implementation or invented bookkeeping is landed on this evidence.

Ledger: **partial-2** — current-path inventory and design note landed; feature implementation and tests are not landed. No C++ files changed, so no `g++ -fsyntax-only` checks were applicable or run.

## Required implementation and validation still outstanding

- Add per-depth tap/candidate indexing and a shared-ring execution path only after the intended LoopMax scoring, depth-to-KV mapping, and acceptance semantics are verified against the supplied spec.
- Add an explicit opt-in gate (default off) and a context-length cap chosen from measurements; do not enable extra verification rows based on an unmeasured threshold.
- Add host-only candidate-ring/depth-index tests, then run `g++ -fsyntax-only` on every changed host-compilable C++ source/header.
- Later merged-tree validation should run the documented full check (`python tools/check`). No focused candidate-depth test target exists yet; add and run a CPU-only host test when the bookkeeping is implemented. GPU/HIP validation is intentionally not run here per task constraints.
