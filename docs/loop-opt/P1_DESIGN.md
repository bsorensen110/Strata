# P1 design — DF2 multi-block cross-depth verification

## Goal

Explore scoring proposals from more than one recurrence block in a single full-depth verification pass, using DF2 and target KV only where their ownership and position mapping are proven. The default path must remain byte-identical to the current single-depth path.

## Required data model

Candidate identity must include at least `(depth, position, candidate-id)`; a token alone cannot identify which recurrent block produced it. The draft selector's existing seven sequential outputs and optional top-16 table do not encode recurrence depth. Before implementation, define a host-testable mapping from each eligible loop step to a stable depth ordinal and then to the exact tap/KV rows for that depth. Validate that mapping against `build_loop_schedule()` and the actual verifier capture sites.

The current DF2 ring holds committed context K/V projected by the DF2 pack, while its proposal block's own keys are temporary. It is not the target's pass-0 KV. Keep that invariant: generate and score candidates using scratch outputs, and do not write tentative candidate K/V into the persistent ring. Reuse target KV only when the mapping proves that the stored rows are the correct causal prefix for every candidate depth; otherwise a separate depth-indexed state or a serial fallback is required. Do not overload the current position tags with depth. Target GDN recurrent state also needs a defined mapping.

## Acceptance and rollback

Preserve the existing verifier as the authority: candidates enter the ordinary verify window; only its accepted prefix is committed to model state. After that commit, append the accepted prefix's verifier taps to DF2 context in position order. Drop all candidate/depth scratch for the rejected suffix. This avoids persistent-ring rollback and prevents a candidate from one depth from being mistaken for another depth's committed state.

The extension must not change token ordering, probability arithmetic, or the default one-depth selector. If multi-depth scoring changes which candidates are proposed or their scores, all such behavior stays behind the opt-in gate.

## Opt-in and context policy

Default off. Require both an explicit runtime opt-in (proposed `STRATA_DF2_LOOPMAX=1`) and a strict context ceiling, checked before allocating or launching extra verification rows. The ceiling must be established by merged-tree measurements on the target hardware; the supplied sweep warns that extra verification rows can increase PCIe/miss-path work. Until those measurements exist, the feature must remain disabled and no numeric ceiling is justified.

The path must retain ordinary single-depth behavior when disabled, when the context exceeds the measured ceiling, or when the layout cannot prove pass-0 KV compatibility. An unsupported shape must fall back or report a clear error; it must not partially score candidates or silently reinterpret ring rows.

## Implementation gates

1. Reconcile the sweep's final-loop-prefix KV description with its pass-0 KV priority note. Obtain the full method and define candidate dependencies, score, recurrence-depth indexing, target KV and GDN state ownership, acceptance, and hardware/context conditions.
2. Add depth-aware host bookkeeping and focused CPU-only tests before changing device capture or ring layout.
3. Implement serial and batch-slot paths consistently; preserve default-off parity.
4. Run host syntax checks on changed C++ files. GPU/HIP testing is a separate merged-tree gate.

This checkout's output taps select the final core pass. Block-input taps instead overwrite a row-and-layer slot across passes; only their bridge is final-pass filtered. Neither retains a depth dimension, and the DF2 ring has no depth dimension. The implementation is intentionally not specified beyond these proposed invariants until the full method and exact state mapping are available; see `P1_REPORT.md` for the code evidence.
