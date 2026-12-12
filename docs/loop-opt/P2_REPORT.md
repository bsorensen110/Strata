# P2 pass-state slot packing report

## Verdict

**Partial-N: zero code landed.** The pass-1 GDN/QSA state cannot be safely
packed into another pass's state based on current lifetime evidence. Keeping
the existing separate slot allocation preserves the current arithmetic and
default bits.

## Commits

- Base inspected: `f665281cdf30374e64c4219b7074f4c5bd1f031b`.
- P2 documentation commit: `037ed320b` (`[Engine] document P2
  slot-packing zero-land review`).
- This report records the documentation commit above; its own synchronization
  commit is the subsequent doc-only commit in repository history.

## Files

- `docs/loop-opt/P2_DESIGN.md` — inventory, lifetime finding, rejected design,
  example slot math and fallback requirements.
- `docs/loop-opt/P2_REPORT.md` — this evidence and gate record.

No production allocator, schedule, verifier, or RAM-backup code changed.

## Measured source-derived math

No runtime measurement was made. For the compiled geometry in
`engine/include/strata/core/geometry.hpp:23-38` and the formula in
`engine/src/core/session.cpp:39-45`, one GDN state is 817,152 floats =
3,268,608 bytes = 3.1171875 MiB. The T=2 pass-1 range of 12 rows is
39,223,296 bytes = 37.40625 MiB.

At 262,144 cells, fully resident fp16 KV and without a duplicate RoPE table,
the source formula in `engine/src/core/layer.cpp:1112-1128` yields about
544.25 MiB per QSA state (512 MiB KV and about 32 MiB indexer rows, with small
metadata); four pass-1 states are about 2,177 MiB. This is illustrative and
varies with KV type, context, streaming, and elastic allocation. These are
theoretical bytes held by the distinct rows, not savings safely available to
slot packing. Actual P2 savings are zero.

## Inventory, lifetime, and tests

The mapping anchors in the requested brief are confirmed:
`engine/src/kernels/loop_commit_map_host_test.cpp:18-69` has pass-1 GDN
36..47 and QSA 12..15, while
`engine/src/kernels/cuda/loop_adapter.cu:2021-2051` assigns extra slots after
the base range. `engine/src/core/session.cpp:55-90,107-152` sizes and carves
them; `engine/src/core/session.cpp:276-284` resets all owned state at sequence
start; `engine/src/core/verify.cpp:2804-2810,3210-3217,5564-5582` reads and
commits the pass-indexed histories. The relevant host test already checks the
slot mapping and rejects a non-contiguous slot plan
(`engine/src/kernels/loop_commit_map_host_test.cpp:18-99`). No new behavior
was added, so no additional test was introduced or run.

The #879 backup/fallback arms were inspected and remain byte-for-byte
untouched: `engine/src/program/generate.cpp:15245-15283` and
`engine/src/program/generate.cpp:25291-25333`. Their default-on
`STRATA_LEND_RAM_BACKUP` condition, RAM loan-slot reservation, device-to-host
copy, and activation logic remain present. This is static source validation
only; no live service or runtime validation was performed.

The two external references named in the request could not be accessed, so
their original anchor claims and exact path:line corrections could not be
compared. Repository anchors were re-verified above. The provided
GDN/QSA-extra-slot values match this tree.

## Gate results

- Workspace gate: matched exactly. Physical path was
  `/home/soren/scratch/wt-p2-slotpack`; repository root was the same;
  branch `feat/p2-slot-pack`; base commit
  `f665281cdf30374e64c4219b7074f4c5bd1f031b`; tree clean.
- Default-bit parity: preserved by making no code changes. No feature gate or
  altered numerical path landed.
- RAM-backup interlock: retained; no edits to the `#879` paths.
- `g++ -fsyntax-only`: not run; there are no changed host-compilable source
  files.
- Builds, GPU tests, service contact, runtime measurements: not run, as
  required.

## Not landed

- Pass-1 GDN slot reuse: rejected because the recurrence and convolution rows
  persist across tokens and are independently indexed and committed.
- Pass-1 QSA/KV sharing: rejected because each pass's KV/indexer history
  persists across tokens; shared writes would mix histories used by later
  attention.
- New opt-in switch: not added because there is no safe variant to gate.
- Cross-pass KV sharing with pass 0 separate: not landed for the same
  persistent-history reason.

No implementation partial-N exists beyond the documentation/evidence record.
