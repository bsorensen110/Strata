# Seabraid hot dispatch and the layer loop

This is a static design review, not a hardware result. The production command,
its environment, its profile contents and its running binary were not read.
**UNVERIFIED** means the claim needs a separate build or runtime check.

## 1. Hot share and helper choice

The named SHM helper and `SEABRAID_QWEN_HELPER` are different paths, not names
for one path: `engine/src/program/generate.cpp:5771` and `:11966`, and
`engine/src/core/remote_seabraid.cpp:30`. The private path requires explicit
slots and `--batch 0`; it skips the named helper preflight
(`engine/src/program/generate.cpp:6190` and `:6468`).
Keep its hot-share refusal (`engine/include/strata/core/private_decode_policy.hpp:42`).
Removing only that refusal would not make it work: the hot-share planner
requires the preflight free figure (`engine/src/program/generate.cpp:10918`).
The rejected alternative is to guess private helper capacity or launch it
twice. Neither proves a coherent fill plan.

The named helper already supports hot share. This change permits combining it
with **static** mirrors only with `SEABRAID_STRATA_HOT_SHARE_MIRROR=1`.
Unset or `0` keeps the old refusal. Dispatch plus hot share remains refused
even with the switch (`engine/include/strata/program/seabraid_hot_share.hpp:39`).
The existing mirror, hot-share and startup guards all still apply. In
particular, static mirrors require a named helper, a frozen profile, disabled
adaptation, no borrowed slots and no retiering
(`engine/src/program/generate.cpp:6127`). The target argv supplied in the
brief does not by itself establish these extra settings. With
`--no-prefill-borrow`, `--prefill auto` is cleared and the own-buffer chunk
is normally set to 2048 (`engine/src/program/generate.cpp:5802`); this is not
the same prefill policy as an auto-borrowing run.

## 2. Split and placement

`--expert-cache-device1 auto` is represented by a count ceiling and a separate
auto flag (`engine/src/program/generate.cpp:4529`). The primary sizes its own
slots with its actual stride and free-space cap; the hot-share planner uses
the helper preflight figure less 512 MiB and its aligned per-layer blob sizes
(`engine/src/program/generate.cpp:10937` and `:11112`). The reordered primary
fill contains primary picks first; the helper still walks the original
ranking, skipping resident primary pairs (`engine/src/program/generate.cpp:11487`
and `engine/src/core/remote_experts.cpp:1368`).

This is not a guarantee of identical planned and held counts: helper free
memory can differ at load, the first non-fitting variable-sized blob stops a
fill, and auto helper fill can append unprofiled pairs
(`engine/src/core/remote_experts.cpp:1374`,
`engine/src/program/generate.cpp:11906`). The log reports both, not a claim
that they match. **UNVERIFIED:** the live profile ranking, actual costs and
actual free-space agreement.

Mirror placement uses only the profile prefix, even when the helper ranking
has an appended tail. It replaces a cold exclusive entry with a primary entry
from the same layer, keeps one exclusive entry in that layer, and checks both
the count and byte caps (`engine/include/strata/core/seabraid_hot_mirror.hpp:229`,
`engine/src/core/remote_experts.cpp:1391`). A same-layer replacement preserves
the helper's allocated byte total. The helper must report the exact requested
physical bitmap and the mirror blobs must read back equal before publication
(`engine/src/core/remote_experts.cpp:1425`). The startup log now distinguishes
planned pre-mirror helper picks, physical helper entries, exclusive entries
and primary/helper overlaps (`engine/src/program/generate.cpp:11987`).
It refuses inconsistent physical/exclusive/overlap counts.

The named path's `holds()` excludes mirrors, while `physically_holds()` includes
them (`engine/src/core/remote_seabraid.cpp:102`); this is why a mirror overlap
is valid but an exclusive overlap is not. `hot_mirror_residency()` is for
multi-token dispatch and requires the named, active weighted helper
(`engine/src/core/remote_experts.cpp:1536`). It is not the placement algorithm.
The profile named in the brief was not opened: it is an expert ranking, not
proof that the separate `--retier-promote seabraid` placement mode is enabled.

## 3. Dispatch and batch sites

Dispatch already requires a two-slot DFlash2 setup and a host-planned native
path (`engine/src/program/generate.cpp:6164` and `:11866`). Its replay storage
is per **layer and group**, not per token or necessarily per slot: one group
can contain rows from both slots (`engine/src/core/verify.cpp:2026`, `:8110`,
`:8229`). Each group carries all its token-major picks. A mixed submission is
accepted only if the entire claimed mask matches; a lost reply splits native
mirror replay from exclusive CPU fallback
(`engine/include/strata/core/seabraid_hot_mirror.hpp:125`,
`engine/src/core/remote_experts.cpp:1586`,
`engine/src/core/expert_source.cpp:6794`).

The mapped payload is published before the final flag, then snapped into a
single device buffer on the ordered stream (`engine/src/core/verify.cpp:4699`,
`:8250`; `engine/src/core/remote_expert_opt.cu:16`). Watchdog release sets
the abort flag (`engine/src/core/verify.cpp:772`). A group may contain multiple
rows and the helper mask is per pick, but the exact interleaving and drain
behavior on hardware remain **UNVERIFIED**. `can_claim` and `select_claims`
apply to the private path's resident experts, not to independent batch-slot
ownership (`engine/src/core/remote_seabraid.cpp:62`, `:237`).

## 4. Loop and bypass

The batch graph key includes the loop mode (`engine/include/strata/core/verify.hpp:607`).
The host follows the repeated schedule (`engine/src/core/verify.cpp:8116`),
but the mirror payload index uses layer and group, not schedule visit. Reuse
across passes needs a lifetime proof and per-visit initialization; merely
removing the gate could reuse stale replay data. The existing looped-batch
dispatch bypass is retained and now reported at startup
(`engine/src/core/verify.cpp:7956`, `engine/src/program/generate.cpp:6175`).
Static residency and ordinary helper routing remain available, subject to all
their guards. The rejected alternative is to enable replay against unproven
cross-pass payload lifetimes.

`select_loop_bypass` and numeric kernels were not changed
(`engine/src/core/verify.cpp:2074`). The extracted dispatch predicate preserves
the old `!batch_loop_` condition; it does not turn a loop window into a stock
window. T=1 bypass byte equality, including the brief's baseline hashes, is
**UNVERIFIED** here; no byte comparison was run.

No new GPU kernel or newly reachable loop-dispatch kernel is introduced.
Before enabling one, warm-load it outside capture and check every error.
Commits `e52947e95` and `178629489` are the DFlash warm-load precedents.
Existing non-loop mirror dispatch capture safety is also **UNVERIFIED** here.

## 5. Policy and startup

| Combination | Decision |
| --- | --- |
| Named helper, share only | Existing policy and capacity checks |
| Named helper, static mirror only | Existing static-mirror guards |
| Named helper, share + static mirror | Opt in with `SEABRAID_STRATA_HOT_SHARE_MIRROR=1`, plus both sets of guards |
| Named helper, share + mirror dispatch | Refused |
| Private Qwen helper + share or static mirror | Refused; no private capacity preflight / named mirror protocol |
| Mirror dispatch + loop batch | Loop windows bypass dispatch; startup says so |

Other refusals remain unchanged, including private auto slots, nonzero batch,
extra helpers, retiering without placement, named helper conflicts and file
moves (`engine/include/strata/core/private_decode_policy.hpp:30`).
No default changes. The new switch is both opt-in and kill switch.

## 6. Tests and limits

Existing registered host tests were extended for policy rows, sequential
private claim tables, share followed by same-layer capped replacement, two
independent handoffs, lost replies and the loop dispatch gate
(`engine/tests/program/seabraid_hot_share_test.cpp:84`,
`engine/tests/core/private_decode_policy_test.cpp:92`,
`engine/tests/program/seabraid_hot_mirror_test.cpp:284`,
`engine/CMakeLists.txt:338`, `:589`, `:597`). These are host-policy tests,
including a simulated repeated handoff against unchanged residency, not actual
GPU graph or per-pass execution tests. **UNVERIFIED:** compile,
tests, actual scheduling, kernel warm-loading and cross-vendor behavior.

## Open decisions

- Whether to implement and validate private-helper capacity negotiation and
  auto slots, instead of keeping the private hot-share refusal.
- Whether to fund per-visit replay buffers, warm-loading, and fault-injection
  testing before enabling dispatch for looped batches or with hot share.
- Whether the live configuration should opt into static share plus mirrors
  after an isolated validation on the target hardware.
