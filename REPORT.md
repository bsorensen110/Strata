# Seabraid hot dispatch and loop report

## Workspace gate

| Check | Value before source reads |
| --- | --- |
| `pwd -P` | `/home/soren/scratch/wt-loop-hotdispatch` |
| `git rev-parse --show-toplevel` | `/home/soren/scratch/wt-loop-hotdispatch` |
| `git branch --show-current` | `feat/loop-hotdispatch-20261210` |
| `git rev-parse HEAD` | `d17604e6d2418bdb0d6b2f69cc4bb5bf56b26fb7` |
| `git status --short --branch` | `## feat/loop-hotdispatch-20261210` (clean) |

## Commits

- `a50bd509e` docs(seabraid): record hot dispatch loop boundaries
- `2265c814b` feat(seabraid): opt in to static mirrors with hot share
- `205ce42a2` feat(seabraid): make loop batch dispatch gate explicit
- `8e4d8df10` test(seabraid): cover static split and dispatch gates
- `90031b62e` test(seabraid): cover repeated static handoffs

The report-only commit cannot list its own hash.

`git diff --stat d17604e6d..HEAD` including this report:

```text
 REPORT.md                                          | 157 +++++++++------------
 docs/SEABRAID_HOTDISPATCH_LOOP.md                  | 154 ++++++++++++++++++++
 .../include/strata/core/private_decode_policy.hpp  |   2 +-
 engine/include/strata/core/seabraid_hot_mirror.hpp |   4 +
 .../include/strata/program/seabraid_hot_share.hpp  |   8 ++
 engine/src/core/verify.cpp                         |   8 +-
 engine/src/program/generate.cpp                    |  40 ++++--
 engine/tests/core/private_decode_policy_test.cpp   |  10 ++
 engine/tests/program/seabraid_hot_mirror_test.cpp  |  67 +++++++++
 engine/tests/program/seabraid_hot_share_test.cpp   |  11 ++
 10 files changed, 358 insertions(+), 103 deletions(-)
```

## Corrected brief claims and decisions

- The named SHM helper is not the private Qwen helper:
  `engine/src/program/generate.cpp:5771`, `:11966`. The private path requires
  explicit helper slots and explicit `--batch 0` (`:6186`, `:6191`) and skips
  named-helper preflight (`:6468`); hot share remains refused
  (`engine/include/strata/core/private_decode_policy.hpp:42`).
- The target argv and actual profile contents were not read or re-verified.
  Existing static-mirror guards additionally require a frozen profile,
  disabled adaptation and no prefill borrowing (`engine/src/program/generate.cpp:6127`).
  With no borrowing, `--prefill auto` is cleared (`:5802`). The profile
  argument does not prove `--retier-promote seabraid` is active.
- Share plus static mirrors is experimental and opt-in with
  `SEABRAID_STRATA_HOT_SHARE_MIRROR=1`; share plus dispatch remains refused
  (`engine/include/strata/program/seabraid_hot_share.hpp:39`). The load log
  separates helper physical, exclusive and mirror counts from the pre-mirror
  plan (`engine/src/program/generate.cpp:11987`).
- Replay payloads are per layer/group, not per slot: one group can contain
  rows from multiple slots (`engine/src/core/verify.cpp:4700`, `:8231`).
  Repeated loop visits would reuse the same index. Looped-batch mirror
  dispatch remains disabled and now emits a startup warning
  (`engine/src/core/verify.cpp:7956`, `engine/src/program/generate.cpp:6175`).
  The change does not implement dispatch during looped batches.
- `select_loop_bypass` and numeric kernels were not changed
  (`engine/src/core/verify.cpp:2074`). The baseline code hashes in the brief
  are user-supplied values, not measurements from this task.

## Tests and risk

Extended already-registered host tests in
`engine/tests/core/private_decode_policy_test.cpp`,
`engine/tests/program/seabraid_hot_share_test.cpp`, and
`engine/tests/program/seabraid_hot_mirror_test.cpp`. They cover policy,
sequential claim tables, capped static placement following a split, separate
handoffs and loss, the loop dispatch gate, and simulated repeated handoffs.
They do not execute a graph or validate live GPU claim/release lifetimes.

**Compile-unverified / tests-unrun / no-GPU-verified.** No build, test binary,
GPU probe, device context or service interaction was performed. Actual profile
contents, live configuration, helper capacity agreement, numerical parity,
loop dispatch, and capture safety are **UNVERIFIED**. See
`docs/SEABRAID_HOTDISPATCH_LOOP.md` for design choices and evidence.

## Open decisions

- Whether to implement private-helper capacity negotiation and auto slots.
- Whether to implement and validate per-visit mirror dispatch and warm-load
  its kernels, including loss and multi-slot tests.
- Whether to deploy static share plus mirrors after isolated validation.
