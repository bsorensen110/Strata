# P3 implementation report

## Verdict

**Partial-N: safe scoring and decision plumbing landed; runtime midpoint exit did not.** No prefill or decode execution path changed, so the existing default full-depth path remains untouched. Wiring an exit now would leave pass-indexed session state incomplete for the next decode.

## Workspace gate

| Check | Result |
| --- | --- |
| `pwd -P` | `/home/soren/scratch/wt-p3-loopexit` |
| `git rev-parse --show-toplevel` | `/home/soren/scratch/wt-p3-loopexit` |
| `git rev-parse --abbrev-ref HEAD` | `feat/p3-prefill-exit` |
| `git rev-parse HEAD` at entry | `f665281cdf30374e64c4219b7074f4c5bd1f031b` |
| `git status --short --branch` at entry | `## feat/p3-prefill-exit` (clean) |

## Commits and files

- Base/L4 prerequisite: `f665281cdf30374e64c4219b7074f4c5bd1f031b` — `feat(loop): enable loop-aware prefill KV prefetch across passes`.
- P3 implementation: `00d876b0b` — `[Engine] add loop-exit score policy and state safety design`.
- This report is committed separately after the implementation commit; its object ID is included in the final handoff.

Files in the implementation commit:

- `engine/include/strata/prefill/loop_exit.hpp`: disabled-by-default decision policy and score strategy interface.
- `engine/tests/prefill/loop_exit_test.cpp`: CPU-only test source for midpoint indexing, threshold behavior, disabled-gate behavior, and a fake scorer.
- `engine/CMakeLists.txt`: registers the host test.
- `docs/loop-opt/P3_DESIGN.md`: verified execution path, state boundary analysis, tradeoffs, and why the hook is parked.

This report: `docs/loop-opt/P3_REPORT.md`.

## API sketch

`LoopExitScorer` holds a function pointer with the signature `float(previous_hidden, current_hidden, element_count, context)`. A trained LoopExit scorer can be supplied through that strategy without changing the decision policy. `loop_exit_heuristic_scorer()` supplies an RMS hidden-state delta score without training. `LoopExitOptions` defaults to `enabled = false`; when enabled, `threshold` is the explicit score knob, and a midpoint score at or below it requests exit. Pass indexes are zero-based, matching `LoopStep::pass`.

The interface consumes host-side hidden vectors and is not connected to the GPU prefill path. No data transfer or synchronization was added.

## Anchor corrections and state evidence

The path anchors were rechecked against this checkout; the `engine/` prefix is part of each repository-relative path:

- Loop plan construction: `engine/src/prefill/prefill.cpp:5090`; execution iterates the complete plan at `:5588`.
- L4 loop-aware KV prefetch planning: `engine/src/prefill/prefill.cpp:5098-5127`; the loop-aware successor calls are at `:6153` and `:6399`.
- Per-step pass-specific GDN and QSA slots: `engine/src/prefill/prefill.cpp:5935` and `:6011`.
- The full schedule is `[0, core_end)` on pass 0, repeated core passes, then the coda: `engine/include/strata/kernels/loop_adapter.hpp:283-284`.
- Extra pass state allocation: `engine/src/core/session.cpp:58-59` and `:112-129`.
- Decode rebuilds and consumes the complete pass schedule: `engine/src/core/verify.cpp:2431`, GDN at `:2805`, QSA at `:3212`.
- Per-pass residual capture and last-pass LoopCD path: `engine/src/prefill/prefill.cpp:9092-9107`.

At a completed pass boundary, residual rows and the state slots visited so far are valid. Pass-0 GDN and QSA state therefore represent the prompt after pass 0. A midpoint return nevertheless leaves later pass-specific GDN states and QSA KV/indexer state unwritten or stale, skips the coda, and omits final-pass processing. Decode later reads those per-pass slots. L4 prefetch's drain can quiesce queued DMA but cannot supply omitted recurrent or attention history. Copying pass-0 state into other slots would invent an unvalidated state approximation. These are static code findings; no runtime reproduction was attempted.

`REPORT3.md` is not present in the repository root, and the supplied literature sweep outside this worktree could not be read in this non-interactive environment. The feature scope used here is the P3 scope correction in the task prompt; no claim or measurement is attributed to the inaccessible material.

## Partial-N ledger

| Item | Status |
| --- | --- |
| Pluggable score interface | Landed |
| Default-off gate and score-threshold decision helper | Landed |
| Zero-training hidden-delta RMS scorer | Landed; not calibrated |
| CPU unit-test source and CMake registration | Landed; executable not run |
| Runtime midpoint hook in looped prefill | **Not landed**: incomplete per-pass GDN/QSA state and omitted coda make the current midpoint return unsafe |
| Trained scorer / training retrofit | **Out of scope** for this run |
| TTFT and quality measurements | **Not run**: no engine, GPU, or service execution permitted |

## Validation and gates

- `g++ -std=c++17 -Iengine/include -fsyntax-only engine/tests/prefill/loop_exit_test.cpp` — passed.
- `git diff --check` / staged `git diff --cached --check` — passed.
- Scoped secret-pattern scan of changed files — no matches.
- CPU test execution, CMake, build tools, engine execution, GPU execution, and production service contact — not run, per task restrictions.
- The runtime default path has no code edits; bit parity is preserved by not wiring the policy into prefill.
