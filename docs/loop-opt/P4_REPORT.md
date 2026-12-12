# P4 implementation report

## Verdict

**Partial-N: controller and bookkeeping scaffolding only; adaptive decode is
parked.** The current verifier has separate GDN/QSA state slots for extra
passes and no authoritative shared pass-0 KV path for shallow-draft
verification. No production loop was changed and no successful verify path
is claimed.

| Ledger item | Status |
| --- | --- |
| Default-off per-token depth policy | Implemented as an unused host helper |
| Greedy draft/authoritative-token bookkeeping | Implemented and covered by host test source |
| Exact verification against the engine's shared/pass-0 KV | Not implemented; required state is unavailable |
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
- `engine/src/core/verify.cpp:4913-4922` executes the full loop plan;
  `:5553-5615` constructs and consumes the full commit plan.
- `engine/include/strata/core/verify.hpp:1-14,321` documents the current
  greedy exactness contract: row argmaxes equal plain greedy decode, drafts
  are accepted only on a match, and accepted rows are replayed into state by
  `commit(n_keep)`. Exactness here is decision equivalence, not logit
  equality.
- `STRATA_L2_PF` in `engine/src/core/verify.cpp:2284-2337,4597,4699` is a
  next-layer dense-weight L2 prefetch, not shared recurrent/KV state.
- `engine/include/strata/core/dflash2.hpp:13` keeps only committed rows in
  the DF2 ring; `loop_tap_pass` at
  `engine/include/strata/kernels/loop_adapter.hpp:308-311` chooses the final
  loop pass's taps for core layers.

The task-supplied line anchors were approximate: 2805 is near GDN slot/state
selection (actual evidence at 2809); 3196 is in the nearby GDN output path
(actual QSA slot/state selection at 3212-3216); 7317 is batched QSA/commit
setup, not cross-pass sharing. The specified literature sweep was denied
outside the accessible worktree, and `REPORT3.md` was not present in the
worktree, so neither was used as evidence.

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
  path was inaccessible and no `REPORT3.md` was found in the worktree).

## Commit

Implementation commit: `eff72b14a` (`[Engine] scaffold adaptive loop depth verification`).
