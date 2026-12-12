# P4 implementation report

## Verdict

**Partial-N: controller and bookkeeping scaffolding only; adaptive decode is
parked.** Pass-0 KV rows exist and can be addressed via their QSA state, but
the verifier does not expose them as a shared authoritative later-pass KV
view. Later passes use their own KV, indexer and GDN state. No production
loop was changed and no successful verify path is claimed.

| Ledger item | Status |
| --- | --- |
| Default-off per-token depth policy | Implemented as an unused host helper |
| Greedy draft/authoritative-token bookkeeping | Implemented and covered by host test source |
| Pass-0 KV rows | Present in pass-0 QSA pools; not a shared authoritative later-pass verification view |
| L4 loop-aware prefill KV prefetch | Present; stages each next QSA slot's own host prefix, not cross-pass KV sharing |
| Exact verification against a full-depth reference | Not implemented; safe KV sharing and reference state after shallow drafts are unresolved |
| Serial and batched decode integration | Not implemented; deliberately parked |
| DF2 ring updates for variable-depth output | Not implemented; must follow verified committed taps |

## Workspace gate

At start, all required values matched:

```text
pwd -P: /home/soren/scratch/wt-p4-adaptive
git rev-parse --show-toplevel: /home/soren/scratch/wt-p4-adaptive
git rev-parse --abbrev-ref HEAD: feat/p4-adaptive-depth
git rev-parse HEAD: f665281cdf30374e64c4219b7074f4c5bd1f031b
git status --short --branch: ## feat/p4-adaptive-depth
```

## Evidence and exactness

- `engine/src/kernels/cuda/loop_adapter.cu:2022-2048` assigns extra GDN/QSA
  slots independently for each pass.
- `engine/src/core/verify.cpp:2809` and `:3212-3216` use those per-step slots.
- A QSA state holds separate token K/V pools, page table, streamed host copy
  and indexer fields (`engine/include/strata/core/layer.hpp:210-258`);
  GDN recurrent state is a separate allocation
  (`engine/src/core/session.cpp:127-151`). Separate per-pass state alone
  does **not** prove pass-0 KV rows are absent.
- Pass-0 KV is addressable via the base QSA slot and
  `engine/src/core/layer.cpp:1404-1417`, subject to streaming resolution.
  `engine/src/core/verify.cpp:3688-3703,3843-3879,4063-4077` computes,
  appends and reads the current pass's K/V. Batched paths use each session's
  same pass ordinal (`:3817-3839,3909-3925`).
- L4 `STRATA_KV_PREFETCH` is the actual loop-aware prefill KV prefetch:
  `engine/src/prefill/prefill.cpp:4705-4724,5090-5127` stages the next
  step's own QSA slot's host prefix into one reusable staging pool;
  `:6011-6031,6048-6066,6096-6110` consumes it and appends that step's
  pass-specific K/V. It does not expose a durable shared pass-0 view to
  the decode verifier.
- `docs/loop-opt/SPEC.md`, paper table and mapping items 1, 4 and 5,
  proposes cross-loop KV reuse for drafting and exact loop-specific
  verification, while P4 explicitly depends on resolving the state hole.
  It does not establish that pass-0 KV equals the later-pass full-depth KV.
- `engine/src/core/verify.cpp:4913-4922` executes the full loop plan;
  `:5553-5615` constructs and consumes the full commit plan.
- `engine/include/strata/core/verify.hpp:1-14,321` documents the current
  greedy exactness contract: row argmaxes equal plain greedy decode, drafts
  are accepted only on a match, and accepted rows are replayed into state by
  `commit(n_keep)`. Exactness here is decision equivalence, not logit
  equality.
- `STRATA_L2_PF` in `engine/src/core/verify.cpp:2284-2337,4597,4699` is a
  separate next-layer dense-weight prefetch. The earlier report's focus on
  it did not audit L4 and was insufficient evidence about KV sharing.
- `engine/include/strata/core/dflash2.hpp:13` keeps only committed rows in
  the DF2 ring; `loop_tap_pass` at
  `engine/include/strata/kernels/loop_adapter.hpp:308-311` chooses the final
  loop pass's taps for core layers.

The task-supplied line anchors were approximate: 2805 is near GDN slot/state
selection (actual evidence at 2809); 3196 is in the nearby GDN output path
(actual QSA slot/state selection at 3212-3216); 7317 is batched QSA/commit
setup, not cross-pass sharing. The literature sweep is now available in
`docs/loop-opt/SPEC.md`; `REPORT3.md` was not present in the worktree.

## Changes

- `engine/include/strata/kernels/loop_adaptive_depth.hpp`: default-off
  per-token depth policy helper and greedy verify bookkeeping helper.
- `engine/src/kernels/loop_adaptive_depth_host_test.cpp`: depth decisions and
  stub-scorer verify/commit bookkeeping tests.
- `engine/CMakeLists.txt`: registers the CPU-only host test with the existing
  loop tests.
- `docs/loop-opt/P4_DESIGN.md`: records the state hole, exactness contract,
  controller flow, and DF2 ring constraints.

The controller is not called by `Verifier`; there is no runtime environment
gate or change to serial/batched execution. The default engine path therefore
remains unchanged.

## Validation and blockers

- Workspace gate: **passed**.
- `g++ -std=c++17 -Iengine/include -fsyntax-only
  engine/src/kernels/loop_adaptive_depth_host_test.cpp`: **passed**.
- `git diff --check`: **passed**.
- Prohibited-secret-pattern scan of changed files: **no matches**.
- Host test execution: **not run**; builds and executables are prohibited for
  this task.
- GPU, service, and integration verification: **not run** by instruction.
- Local literature sweep / `REPORT3.md`: **not read** (the specified external
  path was inaccessible and no `REPORT3.md` was found in the worktree) on
  the original run. The later correction audit read the in-tree `SPEC.md`.
- Correction audit: the same single-file `g++ -fsyntax-only` command and
  `git diff --check` passed; the changed documentation's secret-pattern
  scan found no matches. No test binaries or GPU operations were run.
- `docs/loop-opt/SPEC.md` was supplied untracked and was left untouched.

## Commit

Implementation commit: `eff72b14a` (`[Engine] scaffold adaptive loop depth verification`).
