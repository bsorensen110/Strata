# P2: pass-state slot packing review

## Verdict

No slot packing or cross-pass KV sharing is landed. The pass-1 slots hold
sequence state, not reusable step scratch. Every decode token revisits that
state, so a last-read analysis of one token's execution schedule does not make
the state dead. Reusing pass-0 or another pass's slot would change model
semantics and output bits.

The smallest safe fallback is the existing allocation: give each loop pass
its own GDN recurrence/conv state and QSA KV/indexer state. No new switch or
allocation path is introduced. If a later implementation proves a narrower
sharing invariant, it must be explicitly opt-in (default off) and retain this
separate-slot path as its fallback.

## Inventory

The base geometry is 48 layers, QSA every fourth layer, hence 36 GDN and 12 QSA
layers (`engine/include/strata/core/geometry.hpp:23-38,65-67`). For a T=2
loop over core `[16,32)`, pass 0 uses base state and pass 1 occupies GDN slots
36..47 and QSA slots 12..15. The existing host test records the exact mapping
(`engine/src/kernels/loop_commit_map_host_test.cpp:18-69`).

The schedule allocates extra pass slots immediately after each stage's base
range (`engine/src/kernels/cuda/loop_adapter.cu:1968-1986,2021-2051`).
`session_bytes` includes those extra rows and `session_init` carves them into
the GDN and QSA state arenas (`engine/src/core/session.cpp:55-90,107-152`).
Pass-specific `LoopStep` entries carry their slot ordinals
(`engine/include/strata/kernels/loop_adapter.hpp:41-60`); the verifier indexes
the GDN state by that ordinal and reads the matching QSA state
(`engine/src/core/verify.cpp:2804-2810,3210-3217`).

The actual lifetimes rule out ordinary last-use packing:

- GDN recurrence and convolution history are sequence state. The geometry
  helper sizes each layer's state as
  `state_size * v_heads * state_size + conv_channels * (d_conv - 1)` floats,
  and documents that layers cannot share it
  (`engine/src/core/session.cpp:39-45`). `session_zero` clears all owned
  rows at sequence start, not after a pass
  (`engine/src/core/session.cpp:276-284`). The verifier commits recurrent
  results back into the state row selected by the pass's slot ordinal
  (`engine/src/core/verify.cpp:5564-5582`).
- QSA state includes each layer's KV pool, page table, indexer tail/dead/pooled
  rows and position state (`engine/src/core/layer.cpp:1112-1128`). Each pass
  writes its own key/value and indexer history; merging it with pass 0 would
  make subsequent reads see a mixed history.
- The pass-0 state is not a disposable temporary: it remains the history used
  by pass 0 on subsequent tokens. Likewise, pass-1 state remains live for its
  next-token pass. The schedule's `materialize_after` / `pending_before` flags
  describe hidden-workspace boundaries, not the lifetime of those state
  histories (`engine/include/strata/kernels/loop_adapter.hpp:41-60`).

## Candidate memory arithmetic

For the compiled Qwen3.8 geometry, one GDN state row is
`(128 * 48 * 128 + 10,240 * (4 - 1)) * 4 = 3,268,608` bytes, or
`3.1171875 MiB`. The 12 T=2 pass-1 rows therefore account for
`39,223,296` bytes (`37.40625 MiB`).

QSA state size depends on context, KV encoding, and streaming. The source
formula is `qsa_state_bytes` (`engine/src/core/layer.cpp:1112-1128`). As one
explicit example, with 262,144 cells, fully resident fp16 KV and a borrowed
RoPE table (`with_rope=false`), the 4 pass-1 states are about 2,177 MiB
combined: 512 MiB of KV plus about 32 MiB of pooled indexer rows per state,
plus page-table and small metadata terms. This is a hypothetical upper bound
for removing all four allocations, not an achievable or safe saving proven by
this review. Streaming, quantized KV, and elastic KV change the amount.

Current safe saving is zero slots / zero MiB. These state rows are distinct
across passes because their contents persist and are consumed on later tokens.
Reducing memory would require a model-level semantic change (for example,
explicitly copying/reinitializing state with proven equivalent reads), not
relabeling slot indexes.

## Fallback and opt-in

No P2 gate was added. Existing loop behavior remains unchanged; the loop
adapter itself remains an explicit feature selection. A future packing
experiment would need its own default-off switch (for example,
`STRATA_LOOP_SLOT_PACK=1`) and must select the existing distinct-slot
allocation when unset or when any proof/eligibility check fails. That name is
only a proposal, not an implemented setting.

The separate `#879` RAM-backup logic is outside this change and remains
untouched. Its checked source arms are
`engine/src/program/generate.cpp:15245-15283` and
`engine/src/program/generate.cpp:25291-25333`; both retain
`STRATA_LEND_RAM_BACKUP` with default-on behavior and the host backup-copy
path. No arena rewrite or backup removal is bundled here.

## Evidence limits

The cited literature sweep and helper-note files were not readable in this
execution environment. The slot anchors above were re-verified against this
checkout. The user-provided 36..47 / 12..15 anchors match
`loop_commit_map_host_test.cpp:18-69`; the implementation points are
`loop_adapter.cu:2021-2051` and `session.cpp:111-152`. No external anchor
correction could be checked without the unavailable source files.
