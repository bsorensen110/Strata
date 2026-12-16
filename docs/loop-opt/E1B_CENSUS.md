# E1b engine consumer census

Status: partial implementation. The LST1 pass-state serializer/restore bridge
is implemented and host-tested. No remote consumer, off-state identity proof,
or tiered recovery path is implemented.

## Existing loop path

- `engine/src/core/verify.cpp:2384-2392` selects `loop_on` from the loaded
  adapter and per-request bypass. This controls the existing side-mixer
  selection and is the only safe place to add a default-inert remote eligibility
  branch without changing the existing local condition.
- `verify.cpp:2610-2612` builds `loop_plan`; `pre` at `2627-2648` captures the
  anchor and performs workspace entry/cross-pass mixing. The layer schedule
  then runs through `pre`/`post` at `5137-5149`.
- Each scheduled core layer runs the existing GDN, QSA, attention, and MoE
  kernel path (`verify.cpp:2993-4308`); `post` has a shared residual/coda
  continuation. `verify.cpp:5070-5085` materializes the anchor and m_prev
  boundaries, and `5154-5160` hands off the residual/m_prev for split visits.
- `engine/src/kernels/cuda/loop_adapter.cu:1990-2074` defines the ordered
  schedule: pass 0, repeated core passes, then coda. The remote replacement
  must cover the whole `[16,32)` range for an extra pass; the client API does
  not support per-layer dispatch. Pass 0 and coda remain local. The remote
  result must rejoin before the same residual write/coda/head and state-commit
  path; there must not be a second commit implementation.
- Verifier state commit is captured separately (`verify.cpp:5693-5702` and
  `capture_commit`); it commits recurrent state after the window. Any remote
  state/checkpoint handling must preserve this ordering.

## Candidate seam and bytes

The only viable candidate is a branch at the loop-plan traversal for a complete
extra core pass, after the pass-0 anchor and local state are materialized and
before the core's local layer kernels execute. It would send the per-pass
`R_anchor` and `R_mprev` activations, receive the entire core's
`[T,4,2560]` FP32 `Rt`, validate it, and feed the same downstream residual
write and commit path as local execution. Geometry, split/batch/tree/capture
eligibility must be checked before the branch; any mismatch stays local.

The E1a2 API is `adapters/strata/wire/strata/seabraid/loop_client.hpp`:
`loop_probe`, `loop_begin`, `loop_carry`, `loop_commit`, and `loop_abort`.
`loop_carry` requires exactly layers `[16,32)` and two `[T,4,2560]` FP32
inputs. `loop_begin` requires a serialized `LST1` image containing all 16
GDN/QSA state records. `engine/include/strata/core/loop_state_bridge.hpp` now
maps the engine's native recurrent state into the helper's exact GDN/QSA raw
spans and restores validated images. The helper's bank is about 181 MB
(`kLoopStateBankBytes` in `adapters/strata/wire/strata/seabraid/channel_layout.hpp`),
not 1.45 GB. The bridge refuses non-FP16, streamed, rotated, elastic, deferred,
wrong-context, or partial-layer state rather than treating those layouts as
interchangeable.

## Gate and off-state

The gate contract is `STRATA_LOOP_REMOTE=1`, a successful per-attach probe,
and exact supported geometry. Otherwise execution must remain on the existing
`loop_on`/`loop_plan` path. The candidate must be a single branch around the
remote transaction, not a rewrite of the local layer loop. No engine source
was changed, so the existing local launch path remains untouched; the required
same-function launch-order/output identity test was not implemented or run.
This is not a completed R1 proof.

## R12 recovery boundary

The committed prefix is an engine-owned `committed_prefix` advanced only from
validated `kLoopCommit(n_keep)` echoes. Local replay consults this ledger and
must skip local commits for tokens at or below that prefix; there is one commit
counter and no second commit path. Checkpoints remain every 32 accepted tokens
plus sequence end.

- T1, a typed per-pass error while the helper/channel remains alive: send
  `kLoopCancel`. The helper performs its authoritative checkpoint/suffix
  replay and the engine continues on the remote session. The engine does not
  locally replay.
- T2, helper loss or mailbox stall: mark this generation local-loop-only until
  its end; do not hand off again mid-generation. Restore the engine-owned copy
  of the bootstrap image sent at `kLoopStateBootstrap`, then replay tokens
  since handoff through the existing local loop traversal using the saved
  per-token `R_anchor`/`R_mprev` ring. Capacity is 4096 tokens; overflow must
  refuse handoff at begin-time, never interrupt a window.

The E1a2 client docs (`docs/loop-opt/E1A2_CLIENT.md`) state that timeout,
malformed response, echo drift, or failed output/checkpoint validation can
poison the client. The bridge restores an LST1 image but has not been connected
to the verifier's bootstrap state, anchor ring, committed-prefix ledger, or
local traversal. Thus neither R12 tier nor the T2 bit-exact replay invariant
is implemented. A generic replay from a guessed checkpoint is not a valid
substitute.

## Blockers

1. The helper now returns a populated `Rt` response, but production inference
   remains unvalidated: its QSA CUDA path lacks documented RoPE staging and
   application (`compat/strata/strata-ext/src/loop_qsa_cuda.cu:215-256`).
   E0cap forbids enabling inference based only on probe success.
2. The engine bridge has not been wired to bootstrap state, checkpoint
   restore, or token-local replay. The exact-once prefix ledger and
   4096-token anchor ring from R12 are not implemented; helper-parser
   cross-fixtures are also absent.
3. The verifier has no shared, serialized `LoopClient` lifecycle or exclusive
   mailbox fence. Opening an independent mapping to the channel would not
   establish ownership, and remote-to-local recovery could not safely claim
   generation state.

Until these primitives are implemented and the production executor is
validated, entering the remote branch would violate R2 and could corrupt
recurrent state. No runtime gate or channel client was added.

## R12 recovery tiers

- T1: typed error with a live helper requires `kLoopCancel`; helper-side
  checkpoint/suffix replay is authoritative and the engine may continue remote.
- T2: helper loss switches this generation permanently to local-only, restores
  the engine-owned bootstrap image, and locally replays the suffix from saved
  anchor/m_prev rows. The committed prefix advances only on a validated commit
  echo, and local commit skips tokens already in that prefix.
- The bridge now supports the state-image operation needed by both tiers, but
  neither tier is wired into loop-plan traversal yet. The required per-token
  ring, exact-once ledger, and mid-window restart through the existing local
  schedule remain unimplemented and unproven.
