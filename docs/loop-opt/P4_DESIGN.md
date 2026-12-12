# P4: per-token adaptive loop depth

## Status

This change adds an inert, default-off depth controller and host-side greedy
verification bookkeeping. It does not change `Verifier`, the decode schedule,
or KV/state handling. The adaptive loop is parked: existing pass-0 KV is not
a shared cross-pass verification view, and the full-depth reference also
requires valid loop-specific GDN and QSA indexer state.

The literature sweep is now available as `docs/loop-opt/SPEC.md`. `REPORT3.md`
was not available for this audit.

## Current decode and the state hole

`build_loop_schedule` in `engine/src/kernels/cuda/loop_adapter.cu` emits pass 0
through `core_end`, then each extra pass over `[core_start, core_end)`, then
the coda. Every extra GDN and QSA visit is assigned a new state slot
(`next_extra_gdn` / `next_extra_qsa`); these are not aliases of pass 0.
`engine/src/core/verify.cpp` selects those slots for GDN and QSA execution
(`stp.gdn_slot` around line 2809 and `stp.qsa_slot` around line 3212), and
executes every entry of `loop_plan` for every row (around line 4913).
`capture_commit` likewise iterates the complete commit plan (around line
5553). A row that exits after a shallow pass therefore has no computed GDN,
QSA indexer, or KV updates for later pass slots. These are distinct issues:
GDN recurrent state is not KV, and QSA state contains both KV and indexer
state. The missing later-pass updates cannot be inferred merely from the
existence of pass-0 KV rows.

## KV rows versus state and L4

The paper table in `SPEC.md` distinguishes approximate cross-loop KV reuse
for drafting from exact loop-specific verification (LoopCache); its WFD
entry describes cross-recurrence KV sharing. Mapping item 1 refers to
pass-0 activations / final-loop prefix KV, while item 5 and P2 discuss
keeping pass 0 separate from shared later-pass reads. P4 is explicitly
conditional on solving the state hole by cross-pass sharing. These are
proposals, not evidence that the checked-out engine has such a shared view
or that pass-0 KV reproduces full-depth attention.

Pass-0 QSA KV does exist. `QsaState` contains K/V pool pointers, a page table
and, in streamed mode, an authoritative host copy
(`engine/include/strata/core/layer.hpp:210-245`). The pass-0 schedule uses
base QSA ordinals and later visits use extra ordinals
(`engine/src/kernels/cuda/loop_adapter.cu:1996-2046`).
`session_init` carves separate QSA allocations and shares their RoPE table,
not their KV (`engine/src/core/session.cpp:131-151`).
`qsa_attn_pools` exposes the selected state's pools
(`engine/src/core/layer.cpp:1404-1417`), so pass-0 data can be addressed as
pass-0 data; streamed pages must first be resolved. This does not make that
data authoritative for a later pass of the existing full-depth model.

L4 is `STRATA_KV_PREFETCH`, not `STRATA_L2_PF`. In
`engine/src/prefill/prefill.cpp:4705-4724,5090-5127`, its optional prefill
path finds the next loop step's QSA ordinal and stages *that ordinal's*
immutable host prefix `[0,p0)` into a single reusable staging pool, with
events to protect its lifetime. At `:6011-6031,6048-6066,6096-6110`, the
same step selects its own `QsaState`, computes pass-dependent K/V, consumes
that staged prefix and appends the new rows. Later staging can overwrite
the pool. L4 is not a persistent read-only pass-0 view for decode verification.
Separately, `STRATA_L2_PF` prefetches dense weights in the verifier
(`engine/src/core/verify.cpp:2284-2289`).

In the verifier, `:3212-3216` selects the current step's QSA state;
`:3688-3703` applies pass-specific K/V LoRA; `:3843-3879` appends to that
state's pools; and `:4063-4077` resolves and reads that same state for
attention. Batched append and attention also select each session's current
`qi` (`:3817-3839,3909-3925`). The QSA indexer snapshot and append likewise
use `qi` (`:3312-3322,3358-3364`); batched commit builds the full replay
and uses its step ordinals (`:7277-7282,7410-7412,7476-7485`).
There is no use of a pass-0 pool as the authoritative later-pass view in
these paths. Aliasing one into the other can change inputs to attention
and does not by itself repair GDN or indexer history.

The materialized `R_m0_` and `R_mprev_` checkpoints are loop residuals, not
a shared KV cache.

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

Once a safe state/verification design is implemented, the intended flow is:

1. Draft a token at a selected shallow depth, without publishing its
   pass-specific state as committed state.
2. Score each proposal against the authoritative full-depth continuation for
   the same accepted prefix, with that reference's required per-pass state.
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
- **Last-loop-read/shared KV:** define pass-aware ownership for shared KV
  rows and prove when each reader is done before replacing them. Separately
  maintain or reconstruct all GDN and QSA indexer state needed by the
  full-depth reference. Prove that the reference remains the original
  deep-decode reference; using pass-0 rows in place of later-pass rows can
  change model results. L4's staging lifetime is not this protocol.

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
