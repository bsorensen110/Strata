# P2: live-slot packing and conservative KV sharing

## Per-arm verdict

Neither arm is landed. This is not a blanket claim that slot packing or
cross-pass sharing is inherently unsafe: the two ideas were checked
independently against the current T=2 Strata schedule.

### Arm A: Huginn live-slot packing — parked

SPEC.md section 2 describes Huginn's live-slot packing to avoid "dead depth
layers." Its GDN 36..47 / QSA 12..15 example is a Huginn model's ordinal
mapping, not proof those ordinals are dead in Strata. The same numbers happen
to match Strata's T=2 pass-1 schedule, but here each ordinal maps to one
recurrent layer's persistent state.

For the full core `[16,32)`, `engine/src/kernels/cuda/loop_adapter.cu:2037-2051`
creates one step for every GDN/QSA layer on each extra pass. The allocator
counts those exact layers (`loop_adapter.cu:1968-1986`) and reserves/initializes
one GDN row or QSA state per ordinal (`engine/src/core/session.cpp:39-45,
111-152`). The verifier selects those states by ordinal
(`engine/src/core/verify.cpp:2804-2810,3210-3217`). GDN rows are recurrent and
conv state retained across tokens; QSA state owns KV and indexer history.
There is no unused live-slot interval in this schedule, and ordinal reuse
would alias persistent histories. "Last loop read" within one token does not
retire state needed by the next token.

Huginn-style packing could apply if a Strata schedule had depth slots unused
for their entire state lifetime. This T=2 schedule has none among pass-1's
12 GDN and 4 QSA rows. Within-pass slot compaction therefore has no safe
target and saves no memory.

### Arm B: conservative cross-pass KV sharing — parked

SPEC.md section 5 and the P2 priority note propose keeping pass 0 separate and
sharing reads across pass 1+; the "Closing the Loop" and ELR rows describe
the motivating model-side techniques. This is distinct from merging pass 0
and pass 1, which remains rejected.

The specified Strata configuration is T=2. It has only one pass after pass 0,
so there is no pair of pass-1+ iterations to share while keeping pass 0
separate. Sharing pass 1 with pass 0 violates the proposal's explicit
pass-0-separate condition. For T>2, the current tree has no shared-prefix /
last-read view: every extra pass has independent QSA pools and indexer state
(`engine/src/core/session.cpp:131-152`); decode appends K/V and indexer state
to the selected state (`engine/src/core/layer.cpp:1655-1667`), and attention
reads that state's indexer and KV (`layer.cpp:1684-1698`). Reusing a state
would make writes from one pass visible as historical reads in another.
Implementing the paper idea needs an explicit shared-read/private-write
scheme and tests for the changed numerics. The current allocator and kernels
do not express such a read window, and there is no code-proven safe window or
memory saving to gate.

No P2 gate or allocation rewrite was added. Existing distinct state is the
fallback for both arms. Any later variant that differs in bits must be
explicitly opt-in (default off) and retain that fallback.

## Inventory and state-size ledger

The compiled geometry is 48 layers, QSA every fourth layer, hence 36 GDN and
12 QSA layers (`engine/include/strata/core/geometry.hpp:23-38,65-67`). The
pass-1 slot mapping is covered by
`engine/src/kernels/loop_commit_map_host_test.cpp:18-69`. The schedule's
extra slots follow the stage's base range
(`engine/src/kernels/cuda/loop_adapter.cu:2021-2051`), and
`engine/src/core/session.cpp:55-90,107-152` sizes and carves the state arenas.
`session_zero` clears owned state at sequence start, not between passes
(`session.cpp:276-284`); verifier updates the pass-indexed GDN state
(`engine/src/core/verify.cpp:5564-5582`).

For the compiled Qwen3.8 geometry, one GDN state row is
`(128 * 48 * 128 + 10,240 * (4 - 1)) * 4 = 3,268,608` bytes, or
`3.1171875 MiB`. The 12 T=2 pass-1 rows contain
`39,223,296` bytes (`37.40625 MiB`), all persistent; safe Arm A savings are
zero slots.

QSA bytes depend on context and KV encoding. The source formula is
`qsa_state_bytes` (`engine/src/core/layer.cpp:1112-1128`). At 262,144 cells,
fully resident fp16 KV and borrowed RoPE (`with_rope=false`), four pass-1
states are about 2,177 MiB combined (512 MiB KV plus about 32 MiB pooled
indexer rows per state and small metadata). This is allocated memory, not
recoverable savings. Streaming, quantized KV, and elastic KV change the
amount. Safe Arm B savings in T=2 are zero slots: pass 0 cannot be shared and
only one pass remains.

**Ledger:** safely reclaimable slots = 0 GDN + 0 QSA; safely reclaimable
memory = 0 MiB for either arm. The row-size calculations above describe
current allocations only.

## Fallback interlock

The separate `#879` RAM-backup logic is untouched. Its source arms are
`engine/src/program/generate.cpp:15245-15283` and
`engine/src/program/generate.cpp:25291-25333`; both retain
`STRATA_LEND_RAM_BACKUP` with default-on behavior and host backup copies. No
arena rewrite or backup removal is bundled here.

SPEC.md section 2 and section 5 are now available in-tree. Huginn's ordinal
example is not evidence that Strata's equally numbered pass-1 state is dead:
in this code those ordinals are persistent per-layer histories. The relevant
Strata path:line evidence for both arms is recorded above.
