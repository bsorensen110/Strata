# Looped batch implementation report

## Workspace gate

| Check | Value before source reads |
| --- | --- |
| `pwd -P` | `/home/soren/scratch/wt-loop-batch` |
| `git rev-parse --show-toplevel` | `/home/soren/scratch/wt-loop-batch` |
| `git branch --show-current` | `feat/loop-batch-20261210` |
| `git rev-parse HEAD` | `178629489d42d44a603e8e5ca4e0afa7637104d4` |
| `git status --short --branch` | `## feat/loop-batch-20261210` (clean) |

## Commits

| Commit | Subject |
| --- | --- |
| `2cebf57e6` | `docs(loop): describe loop-aware batch execution and caching` |
| `e42d34783` | `feat(loop): replay accepted batch rows into pass-owned state` |
| `9efb09aa4` | `feat(loop): isolate parked batch state by loop and slot` |
| `c2f7fc287` | `feat(loop): audit batch state and reserve before sizing the cache` |
| `8900f3f5d` | `test(loop): cover slot-scoped cache state and batch layout limits` |
| `b6948c4c2` | `feat(loop): keep stock capture hook-free and report late slot allocation errors` |
| `72aa91dc3` | `docs(loop): record batch layout, cache limits, and static evidence` |

`git diff --stat 178629489..HEAD` as of `72aa91dc3`, before this report-only
commit:

```text
 docs/LOOPED_BATCH.md                               | 104 +++++++++
 engine/include/strata/core/session.hpp             |   4 +
 engine/include/strata/core/verify.hpp              |  14 +-
 engine/include/strata/kernels/loop_adapter.hpp     |  17 ++
 .../include/strata/kernels/native_qsa_indexer.hpp  |   6 +
 engine/include/strata/kernels/verify_kernels.hpp   |   6 +
 .../include/strata/program/loop_batch_budget.hpp   |  11 +
 engine/src/core/session.cpp                        |  10 +
 engine/src/core/verify.cpp                         | 119 ++++++++---
 engine/src/kernels/cuda/loop_adapter.cu            |  41 +++-
 engine/src/kernels/cuda/native_qsa_indexer.cu      |  18 ++
 engine/src/kernels/cuda/verify_kernels.cu          |  23 ++
 engine/src/kernels/loop_adapter_stub.cpp           |   2 +
 engine/src/kernels/loop_adapter_test.cpp           |  69 +++++-
 engine/src/program/generate.cpp                    | 234 ++++++++++++++++++++-
 15 files changed, 631 insertions(+), 47 deletions(-)
```

## Brief corrections and decisions

| Brief anchor | Static evidence |
| --- | --- |
| `engine/src/program/verify.cpp` | CUDA/HIP verification is in `engine/src/core/verify.cpp`. The grouped or multi-row K/V appends are at `:3781–3852`. |
| CUDA/HIP cache force-off | At the base revision, `engine/src/program/generate.cpp:6270` is the **Metal** force-off. `:16002` is ordinary automatic-cache policy. No CUDA/HIP loop-specific cache force-off existed. The CUDA/HIP batch refusal at base `:6808` is removed; Metal remains unchanged at current `:6273–6276`. |
| Fixed `kVerifyMaxT=16` and split GDN | `engine/include/strata/kernels/verify_kernels.hpp:28` aliases the build width, which can be 8, 12, 16, 32, or 64 (`window_limits.hpp:27`). `engine/src/kernels/cuda/verify_kernels.cu:2063–2077` shows that stock `STRATA_GDN_SPLIT=1` can use the all-layer commit. The loop path skips the stock layer table; lookup remains clamped (`generate.cpp:5914–5919`). |
| T=1 startup | Loader rejects startup values below 2 (`engine/src/kernels/cuda/loop_adapter.cu:1093`). Gate b uses the request-level bypass of a loaded adapter (`generate.cpp:22949–22968`). |

- **Replay:** Reuse existing row/slot kernels rather than a new state layout
  per speculative row. `engine/src/core/verify.cpp:2352`, `:7304`, and
  `:8174` tie forward, replay and doorbells to the same loop schedule.
  T=1 selects base ordinals and the stock bank (`verify.cpp:2206`, `:7221`,
  `engine/include/strata/core/verify.hpp:605–611`).
- **Cache:** Full GDN and extra QSA pools are carried by existing images
  (`engine/src/core/conversation_state.cpp:159–176`). The physical-slot tag
  scopes live, RAM and SSD matching; a different slot, solo namespace or
  pass mode misses (`engine/src/program/generate.cpp:23192`, `:23387`,
  `:23442`, `:23704`). The disk reader checks the payload's tag before
  restore (`:23627`); disk identity also fingerprints the adapter and its
  resolved geometry. Re-prefill is the fallback on a miss, not the normal
  restore path.
- **Fit and capture:** Startup compares all effective slot sessions against
  the existing free-memory budget and checks late commitments before cache
  sizing (`generate.cpp:9325`, `:10463–10476`). It reports total extra
  pass-state bytes and surfaces a `std::runtime_error` subtype on an
  impossible layout. See [the design](docs/LOOPED_BATCH.md) for resident K/V,
  expert-cache segmentation and DFlash2 reserve interactions. Adapter and
  replay symbols resolve before capture (`generate.cpp:9015`), preserving the
  existing DFlash2 warm-up and throw changes from `178629489`, `e52947e95`,
  and `5c936e1e1` (`engine/src/core/dflash2.cpp:770–777`,
  `engine/src/kernels/cuda/iq_kernels.cu:58`).

## Tests and remaining risk

Extended the host `loop_adapter_test` already registered at
`engine/CMakeLists.txt:275`. Cases cover T=1 mode selection, per-slot LoopCD
weights and rejected think-marker rollback, same-slot hits and mode/slot
misses in RAM and reopened SSD, serialization of extra GDN and QSA payloads,
and layout-fit boundaries and overflow (`engine/src/kernels/loop_adapter_test.cpp:151–291`).

**Compile-unverified / tests-unrun.** Static inspection and `git diff --check`
only. No build, test binary, device probe, GPU context, or service interaction
was performed. The gate b `D2_code` (`ae888f6fa1573b07`) and `D1_code`
(`78deb5203bf51920`) hashes are the user's baseline, not new measurements.
Byte parity, multi-row runtime replay and capture safety, cache behavior at
262K, and R9700 headroom all remain **UNVERIFIED**.

The supported path is single-device CUDA/HIP serving. Metal, layer-split
batching and concurrent/coalesced prompt reads are out of scope. With a
conversation cache enabled, DFlash2 slot drafting needs `--draft-fallback
none`, or MTP slot drafting needs `--batch-mtp`; a slot with no MTP K/V
cannot produce the main drafter's snapshot (`generate.cpp:9678–9683`,
`:20168–20172`). Slot identity may trade cache hits for isolation when the
serve scheduler assigns a returning client to another slot.

## Open decisions

- Choose slot count, `--kv-resident`, and graph reserve after an isolated
  CUDA/HIP run; do not change the live deployment from this report alone.
- Decide whether to support DFlash2 with resident MTP fallback,
  concurrent/coalesced prefill, split windows, or Metal.
- Decide whether to widen lookup or implement a dedicated all-layer loop
  commit after hardware checks reproduce gate b and multi-row replay.
