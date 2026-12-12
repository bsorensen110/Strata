# P4: per-token adaptive loop depth

## Status

This change adds an inert, default-off depth controller and host-side greedy
verification bookkeeping. It does not change `Verifier`, the decode schedule,
or KV/state handling. The adaptive loop is parked until the verifier has an
authoritative cross-pass state against which shallow drafts can be checked.

The local literature sweep and `REPORT3.md` named in the task were not
accessible from this worktree, so this design uses only evidence in the
checked-out source.

## Current decode and the state hole

`build_loop_schedule` in `engine/src/kernels/cuda/loop_adapter.cu` emits pass 0
through `core_end`, then each extra pass over `[core_start, core_end)`, then
the coda. Every extra GDN and QSA visit is assigned a new state slot
(`next_extra_gdn` / `next_extra_qsa`); these are not aliases of pass 0.
`engine/src/core/verify.cpp` selects those slots for GDN and QSA execution
(`stp.gdn_slot` around line 2809 and `stp.qsa_slot` around line 3212), and
executes every entry of `loop_plan` for every row (around line 4913).
`capture_commit` likewise iterates the complete commit plan (around line
5553). A row that exits after a shallow pass therefore has no computed state
for later pass slots. The current commit and attention paths cannot treat
those absent values as valid pass-0 KV.

The materialized `R_m0_` and `R_mprev_` checkpoints are loop residuals, not a
shared KV cache. The existing prefetch is also not cross-pass state sharing:
`STRATA_L2_PF` optionally prefetches next-layer dense weights into L2 while
the verify graph waits for CPU experts (`verify.cpp` around lines 2284-2337
and 4597/4699). It does not copy, alias, or validate GDN/QSA state.

The cited approximate anchors correct to:

| Supplied anchor | Current source context |
| --- | --- |
| `verify.cpp:2805` | `engine/src/core/verify.cpp:2809` selects the GDN state by `stp.gdn_slot`; it is not itself a cross-pass sharing site. |
| `verify.cpp:3196` | This is in the nearby GDN output path; `engine/src/core/verify.cpp:3212-3216` selects the QSA slot and reads its `QsaState`. |
| `verify.cpp:7317` | This is in batched QSA/commit setup, not a cross-pass KV-sharing implementation. |

## Controller and gated flow

`AdaptiveLoopDepthConfig::enabled` defaults to false. With the gate off,
`select_adaptive_loop_depth` returns the provided full depth without calling
the stop predicate. With it on, the controller checks each eligible depth
from `min_depth` up to (but not including) the full depth; a caller-supplied
predicate may stop recurrence for that token. This is only policy scaffolding:
there is no production caller, runtime setting, draft-score threshold, or
changed decode path in this patch.

Once state is shared safely, the intended flow is:

1. Draft a token at a selected shallow depth, without publishing its
   pass-specific state as committed state.
2. Score each proposal against the authoritative full-depth continuation for
   the same accepted prefix.
3. Keep only the verified prefix; on the first mismatch, commit the
   verifier's token and stop using the remaining drafts.
4. Advance persistent GDN/QSA state only from the accepted authoritative
   path, then let later drafts observe that state.

The implementation must supply the authoritative scorer and state ownership
before enabling the controller in `verify.cpp`; this patch's callback helper
is test bookkeeping, not an engine verifier.

## Exactness contract and candidates for closing the hole

In this tree, the documented verify-window contract is greedy: each row's
argmax is bit-for-bit the result of plain greedy decode, a draft is accepted
only when it matches that result, and `commit(n_keep)` replays the accepted
rows into persistent state (`engine/include/strata/core/verify.hpp:1-14,321`).
Here, "exact" means preserving those token decisions and committing only the
verified prefix; it does not mean that logits from two different depths are
numerically equal. The host helper models only this greedy comparison. It
does not claim stochastic distributional exactness or perform KV operations.

Two designs could provide a sound reference:

- **Separate full-depth reference:** retain the current full-depth path as the
  authoritative scorer/state and run shallow passes only to propose tokens.
  Verify proposals with the existing greedy semantics before accepting them.
  This is simplest to reason about but may duplicate compute.
- **Last-loop-read/shared state:** define pass-aware KV/state ownership so a
  shared entry is read by all required loop visits before a commit can replace
  or advance it. The verifier must prove which pass is the final reader for
  every token and restore/commit only the verified prefix. No such sharing or
  last-reader bookkeeping exists in this tree.

Do not treat a missing later-pass slot as a cache hit, or weaken the existing
verifier to accommodate it.

## DF2 ring interaction

The DFlash2 ring holds committed rows only
(`engine/include/strata/core/dflash2.hpp:13`). `loop_tap_pass` selects pass 0 outside the loop core and the
last pass inside it (`engine/include/strata/kernels/loop_adapter.hpp:308-311`).
Adaptive depth must preserve that authoritative tap provenance: speculative
shallow taps cannot enter the ring; only taps from verified, committed
authoritative rows may be recorded. Ring tagging/rollback must remain aligned
with the same accepted prefix as KV/state commit.

## Host scaffolding

`loop_adaptive_depth_host_test` covers gate-off behavior, early-stop and
full-depth decisions, and greedy acceptance/rejection bookkeeping with a
stubbed authoritative scorer. These tests do not establish that the current
engine has shared KV or a working shallow-depth verify path.
