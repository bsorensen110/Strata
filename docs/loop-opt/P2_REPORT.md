# P2 live-slot packing / conservative KV sharing report

## Verdict

**Partial-N: neither arm landed; no production code changed.** The in-tree
`SPEC.md` distinguishes Huginn live-slot packing (section 2) from conservative
pass-0-separate KV sharing (section 5 and the P2 priority note). Each was
re-evaluated independently:

- **Arm A, live-slot packing: parked.** Strata's pass-1 GDN/QSA ordinal ranges
  have no dead rows: each is a persistent recurrent/KV state used on every
  token. Within-pass compaction would alias state, not reclaim dead scratch.
- **Arm B, cross-pass sharing: parked.** With the specified T=2 schedule,
  pass 0 separate leaves only one later pass, so no pass-1+ pair can share.
  Sharing pass 1 with pass 0 violates the requirement. Extending to T>2 would
  require a shared-read/private-write design not represented by these state
  objects or kernels.

These are scope-specific findings, not a blanket claim that the paper ideas
cannot be implemented in a different schedule or with new read/write
machinery.

## Commits

- Base: `f665281cdf30374e64c4219b7074f4c5bd1f031b`.
- `037ed320bb34afedf2da26f6cbf4c1a92a31fc27` — initial P2 zero-land design
  and evidence.
- `8af3a7a986471efcee1608be15dc3ff0293e7d59` — recorded initial report commit.
- `4b3cc701a` — corrected per-arm verdicts, citations, and savings ledger.
- This report's commit-id synchronization is the following doc-only commit
  in repository history.

## Per-arm evidence

SPEC.md section 2 identifies Huginn's GDN 36..47 / QSA 12..15 as its own
ordinal example for eliminating dead depth slots. Strata's T=2 mapping happens
to use the same ordinal values, as confirmed by
`engine/src/kernels/loop_commit_map_host_test.cpp:18-69`. But
`engine/src/kernels/cuda/loop_adapter.cu:1968-1986,2037-2051` allocates and
emits a pass-1 step for every core GDN/QSA layer, while
`engine/src/core/session.cpp:39-45,111-152` allocates independent persistent
GDN/QSA state per slot. The verifier selects and updates pass-specific state
at `engine/src/core/verify.cpp:2804-2810,3210-3217,5564-5582`, and sequence
reset clears it at `session.cpp:276-284`. No within-pass dead interval was
found; all 12 GDN and 4 QSA extra rows remain live into later tokens. Arm A
therefore has zero safe slots to pack.

SPEC.md section 5 plus the P2 priority note asks for pass-0-separate sharing
of pass-1+ reads. Under T=2, only pass 1 follows pass 0, so such sharing has
no peer pass; pass 1 cannot share pass 0 without breaking the requirement.
For broader pass counts, QSA state currently owns each pass's KV/indexer
buffers (`engine/src/core/session.cpp:131-152`). QSA writes append into the
selected state's K/V and indexer buffers
(`engine/src/core/layer.cpp:1655-1667`) and attention reads that state
(`layer.cpp:1684-1698`). No shared prefix/last-read view exists. A future
T>2 implementation would need distinct shared-read and private-write
semantics; that is not a slot-index-only change.

## Source-derived memory ledger

The compiled geometry and state formulas are
`engine/include/strata/core/geometry.hpp:23-38` and
`engine/src/core/session.cpp:39-45`. One GDN row is
`(128 * 48 * 128 + 10,240 * (4 - 1)) * 4 = 3,268,608` bytes
(`3.1171875 MiB`). Twelve pass-1 rows contain 39,223,296 bytes
(`37.40625 MiB`), but none are safely reclaimable under Arm A.

At 262,144 cells, fully resident fp16 KV and borrowed RoPE, the formula at
`engine/src/core/layer.cpp:1112-1128` gives about 2,177 MiB across four
pass-1 QSA states (512 MiB of KV plus roughly 32 MiB pooled indexer rows per
state and small metadata). Actual size varies with KV encoding, streaming,
elastic allocation, and context. This is allocated memory, not a safe Arm B
saving.

**Ledger line:** Arm A safe saving = 0 GDN + 0 QSA slots / 0 MiB; Arm B safe
saving = 0 QSA slots / 0 MiB for T=2. The state-size figures above are not
reclaimable savings.

## Fallback, tests, and gates

The `#879` RAM-backup arms in
`engine/src/program/generate.cpp:15245-15283,25291-25333` remain unchanged;
they retain `STRATA_LEND_RAM_BACKUP`, its default-on condition, and backup
copies. No allocator, kernel, or fallback code changed.

The existing host test
`engine/src/kernels/loop_commit_map_host_test.cpp:18-99` already validates
the pass-slot mapping and non-contiguous fallback. No new behavior was
implemented, so it was not run and no new test was added. `g++ -fsyntax-only`
was not applicable because no C++ source changed. `git diff --check` passed
for the committed documentation. Builds, GPU tests, service contact, runtime
measurements, and pushes were not performed.

Workspace at start of correction: `/home/soren/scratch/wt-p2-slotpack`,
branch `feat/p2-slot-pack`, HEAD `8af3a7a986471efcee1608be15dc3ff0293e7d59`;
the only pre-existing worktree item was the user-provided untracked
`docs/loop-opt/SPEC.md`. The initial state was otherwise clean. The final
correction commit keeps SPEC.md untracked and changes only the P2 design and
report documents.
