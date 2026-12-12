# P3: looped-prefill midpoint exit

## Status

The score and decision interface is implemented, but no runtime exit is enabled. A midpoint return from the current prefill schedule would leave sequence state incomplete for the next decode step. The full-depth path is unchanged.

## Verified execution path

- `engine/src/prefill/prefill.cpp:5089-5093` builds a loop plan for each chunk. `engine/include/strata/kernels/loop_adapter.hpp:283-284` documents its order: the complete core on pass 0, every extra core pass, then the coda.
- `engine/src/prefill/prefill.cpp:5588-5589` walks every scheduled `LoopStep`. `engine/src/prefill/prefill.cpp:5929-5938` selects a distinct `gdn_slot` for each step; `engine/src/prefill/prefill.cpp:6011-6015` selects the corresponding `qsa_slot`.
- `engine/src/core/session.cpp:110-142` reserves additional GDN and QSA state slots for the loop passes. Each executed GDN step mutates its own recurrent state; each QSA step appends its own KV and indexer state.
- `engine/src/prefill/prefill.cpp:9092-9107` captures each pass's core output as `R_mprev`; LoopCD and its final residual handling occur at the last configured pass.
- `engine/src/core/verify.cpp:2431` builds the same full loop schedule for decode, and the GDN/QSA consumers at `verify.cpp:2805` and `verify.cpp:3212` use the pass-specific state slots.
- The L4 KV-prefetch change is in `engine/src/prefill/prefill.cpp:5098-5127` (loop-aware target selection) and its call sites at `prefill.cpp:6153` and `prefill.cpp:6399`. It stages prefixes for upcoming QSA steps in that full schedule.

## Midpoint state and why the hook is parked

At a completed core-pass boundary, `R` and `R_mprev` contain that pass's residual rows, and every GDN/QSA state slot visited so far contains state for the chunk's prompt positions. In particular, pass-0 GDN recurrence state and QSA KV/indexer state are complete after pass 0. These are valid partial results, not a complete looped prefill result.

Returning at the midpoint would skip later pass-specific GDN and QSA writes. Those allocated state slots would remain zero, stale, or incomplete even though the next decode builds the full pass schedule and reads them. It would also skip remaining core passes, the coda, and final-pass-only LoopCD processing. KV prefetch may have work queued for a later step; the existing drain prevents an in-flight copy from outliving the call but cannot create the skipped sequence state. Copying pass-0 state into later slots is not a valid repair: it would synthesize different recurrent and attention history, and no existing code establishes such an approximation as safe.

Therefore the runtime exit hook is deliberately not called from `Prefill::run_impl` or decode. An inference-only midpoint exit needs an explicit state-commit policy for every omitted GDN/QSA slot, coda output, and in-flight KV staging operation before it can safely return. Until then, wiring a positive threshold into the loop would expose malformed session state.

## Score and policy interface

`engine/include/strata/prefill/loop_exit.hpp` provides:

- `LoopExitScorer`, a function-pointer strategy taking the previous and current host hidden-state vectors plus an opaque context. A trained scorer can replace this function without changing a future call site.
- `loop_exit_heuristic_scorer()`, the zero-training RMS norm of the per-element hidden-state delta.
- `LoopExitOptions`, whose `enabled` member defaults to `false` and whose `threshold` is an explicit knob. At the midpoint, scores less than or equal to the threshold request exit; higher scores continue. Invalid inputs return `InvalidInput`.
- `loop_exit_midpoint_index()`, which uses the zero-based pass numbering of `LoopStep::pass` and chooses the first pass boundary after at least half the total passes have run.

No environment variable, CLI option, device synchronization, or hidden-state copy is introduced. Enabling this policy in a live prefill requires implementing and validating the missing state-commit protocol first.

## Tradeoff and risks

An eventual opt-in threshold trades prefill latency / TTFT against generation quality and prompt-state fidelity. A higher threshold is more likely to exit early and can cause larger quality regressions; a lower threshold exits less often. Neither the threshold nor the heuristic has been calibrated against model quality or latency in this change. The helper is not evidence that early exit is safe.
