# DFlash bridge report

## Workspace gate

- Physical path and repository root: `/home/soren/scratch/wt-loop-bridges`.
- Branch: `feat/dflash-bridges-20261210`.
- Starting HEAD: `178629489d42d44a603e8e5ca4e0afa7637104d4`.
- Starting status: `## feat/dflash-bridges-20261210` (clean).

## Research and corrections

- **UNVERIFIED ordering and epsilon:** the local inventory gives tensor names,
  shapes and F32 dtype, not their operations
  (`/home/soren/scratch/looped-next-plan/p0-tensor-inventory.md:988-1002`).
  No training bridge implementation was found in the supplied training
  directory. The referenced converter is
  `engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py`, not
  `third_party/...`; it does not define the bridge. Public training source
  could not be retrieved here. The implemented assumption is
  `h + B(A(RMSNorm(h) * weight))`, epsilon `1e-6`, no extra scale. Neither
  the order, epsilon, scaling, training objective, nor intended tap style is
  established by the checkpoint names. Confirm them against training source.
- **Pass convention, static reading:** the schedule repeats `[16,32)` on
  extra passes (`engine/src/kernels/cuda/loop_adapter.cu:1354-1383`).
  `engine/include/strata/kernels/loop_adapter.hpp:259-264` selects the last
  core pass and pass zero outside it; output verification and prefill use it
  (`engine/src/core/verify.cpp:4790-4791`,
  `engine/src/prefill/prefill.cpp:9053-9054`). Thus output tap 25 is from
  the final core pass and 35/45 are from the coda. Block-input taps name the
  next layer (`engine/include/strata/core/tap_plan.hpp:37-38`); verification
  overwrites their slot on successive visits (`engine/src/core/verify.cpp:2661-2669`).
- The brief's verification path is `engine/src/core/verify.cpp`, not
  `engine/src/program/verify.cpp`. The drafter parser reads the pack's hidden
  and taps fields (`engine/src/core/dflash2.cpp:333-351`). The asserted live
  pack contents were not independently inspected.
- Three bridges have 330,240 parameters each, 990,720 total, and occupy
  3,962,880 bytes (3.78 MiB) in F32, not approximately 65.5k parameters or
  1.96 MB total (`/home/soren/scratch/looped-next-plan/p0-tensor-inventory.md:988-1002`).
  Their two matrix-vector products have 327,680 multiply-adds, conventionally
  about 0.655 MFLOPs per layer-token, before norm and residual work; the
  brief's 0.33 MFLOPs counts a multiply-add as one operation. Performance
  impact is unknown.
- The old unread test used `.norm`, not the checkpoint's `.norm.weight`
  (starting commit `engine/src/kernels/loop_adapter_test.cpp:469-493`; the
  inventory above has the actual keys).

## Decisions and limits

- `engine/src/kernels/cuda/loop_adapter.cu:1070-1105` requires all nine
  correctly shaped tensors before uploading the group in F32. Missing or
  mismatched tensors warn and disable it; unknown unread tensors still warn.
- The fused kernel (`engine/src/kernels/cuda/loop_adapter.cu:242-269`) writes
  only its copied tap buffer. Prompt and verify apply it to the copied output
  or block-input tap, not the main residual
  (`engine/src/prefill/prefill.cpp:5870-5882,9053-9065`;
  `engine/src/core/verify.cpp:2661-2669,4790-4834`).
- The adapter loader warm-loads the kernel outside capture on each replicated
  device (`engine/src/kernels/cuda/loop_adapter.cu:743-760`;
  `engine/src/program/generate.cpp:7762-7766`). Runtime warm-up failures
  fail loading rather than being ignored.
- The bypass graph bank and request selection are at
  `engine/src/core/verify.cpp:2074-2127`; both tap paths gate on `loop_on`
  (`engine/src/core/verify.cpp:2197`;
  `engine/src/prefill/prefill.cpp:4827`). This is static evidence of T=1
  neutrality, not proof of byte-identical output. Research tap dumps are
  excluded by `tap_drafter_` (`engine/include/strata/core/verify.hpp:499-501`).
- `STRATA_DFLASH_BRIDGES=0` disables application; the value is cached and
  requires a process restart (`engine/src/kernels/cuda/loop_adapter.cu:235-238,1116-1122`).
  Weights still load; the kernel and its warm-up are skipped. The switch does
  not change a running graph bank.
- User-supplied acceptance is 81.3% for unbridged T=2 and 83.0% for T=1;
  neither value was independently measured here. Any acceptance benefit,
  throughput change, or fidelity to training is **unknown until A/B**.
  The simple fused GEMV's performance and multi-device behavior are unmeasured.

## Tests and verification

`engine/src/kernels/loop_adapter_test.cpp:469-542` adds inventory, missing-key
warning text, switch and CPU reference cases, including zero input and a
rank-64 sparse case that distinguishes normalization order. The existing
`loop_adapter_test` CTest registration is at `engine/CMakeLists.txt:270-275`.
The inventory test exercises host inventory logic, not an actual GPU upload;
the CPU reference does not execute or compare against the GPU kernel.

`git diff --check 178629489d42d44a603e8e5ca4e0afa7637104d4..HEAD` produced no
whitespace errors before this report. **Compile-unverified; tests-unrun;
acceptance-unmeasured.** No build, test binary, GPU probe, or service
interaction was performed.

## Commits

- `e042e0f1e` feat(loop): document DFlash bridge design
- `6c2bb4f43` feat(loop): load complete DFlash bridge tensor group
- `472666a83` feat(loop): adapt copied DFlash output taps
- `b1dc63480` feat(loop): add DFlash bridge kill switch
- `e4308c552` feat(loop): leave research tap dumps unchanged
- `4bc9cb08b` test(loop): cover bridge inventory and reference math
- `1a629a9a9` feat(loop): adapt block-input DFlash taps
- `47fe7850b` feat(loop): skip bridge warm-up when disabled
- `80d5266b6` docs(loop): report DFlash bridge implementation
- The final report update is HEAD; its ID is available from `git log`.

## Diff statistics

`git diff --stat 178629489d42d44a603e8e5ca4e0afa7637104d4..HEAD`:

```text
 REPORT.md                                          | 129 +++++++++++++++++++++
 docs/DFLASH_BRIDGES.md                             |  58 ++++++++++
 engine/include/strata/core/verify.hpp              |   5 +-
 engine/include/strata/kernels/loop_adapter.hpp     |   3 +
 .../include/strata/kernels/loop_adapter_detail.hpp |  28 ++++-
 engine/src/core/verify.cpp                         |  10 ++
 engine/src/kernels/cuda/loop_adapter.cu            |  95 +++++++++++++++
 engine/src/kernels/loop_adapter_stub.cpp           |   4 +
 engine/src/kernels/loop_adapter_test.cpp           |  74 +++++++++---
 engine/src/prefill/prefill.cpp                     |  14 +++
 10 files changed, 401 insertions(+), 19 deletions(-)
```

## Open decisions

1. Obtain the original bridge implementation and confirm math, epsilon,
   scaling and tap style before deciding whether to rely on these weights.
2. In an approved maintenance window, build the affected backends and run
   the written tests, GPU-vs-reference checks, graph warm-up and T=1 exactness
   checks, then a controlled acceptance and throughput A/B, including splits.
3. Decide whether this experimental bridge should be enabled in production
   after those results; no live deployment was made.
