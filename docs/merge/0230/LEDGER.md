# v0.2.30 upstream catch-up ledger

## Resolution record

The live merge produced exactly the nine paths in the dry-run census. All were resolved; there are no `partial-N` parks. Twenty-four conflict regions were resolved.

| File | Region | Resolution and reason |
|---|---:|---|
| `engine/CMakeLists.txt` | 1/2 | Took upstream project version `0.1.79`; retained the fork's Seabraid wire include/path logic and its loop-build, geometry, helper, and engine options. |
| `engine/CMakeLists.txt` | 2/2 | Unioned fork concurrency/placement tests with upstream `prefill_yield_test`; both sets represent distinct behavior. |
| `engine/src/core/expert_source.cpp` | 1/2 | Kept upstream Q4S multipart filling under `STRATA_HAVE_Q4S`; kept the fork's async-ring fill path for other packs. |
| `engine/src/core/expert_source.cpp` | 2/2 | Retained the fork's queued-read admission tracking and safe source-buffer lifetime handling for non-Q4S async fills. |
| `engine/src/core/remote_experts.cpp` | 1/1 | Kept fork suspect-tier quarantine before lending slots; used upstream per-expert blob sizing for Q4S and existing layer sizing otherwise. |
| `engine/src/core/verify.cpp` | 1/2 | Kept upstream exact-count arena carving and Q4S initialization; preserved loop buffers and added the fork HIP projection/IU8 and shared-input allocations to the carve. Kept the HIP-aware `carve_arena` sizing helper consistent, including Q4S scratch. |
| `engine/src/core/verify.cpp` | 2/2 | Kept upstream shared-weight validation and Q4S q8-dedup exclusion; retained fork QFUSE/QDEDUP ordering and wide IL quantization readiness. |
| `engine/src/kernels/cpu/pool.cpp` | 1/1 | Unioned the fork token-bound check and gate/up dispatch with upstream Q4S row kernels; retained `in_gu` dispatch semantics. |
| `engine/src/kernels/cuda/qsa_select.cu` | 1/2 | Kept upstream CUDA architecture/cache behavior and the fork's HIP-disabled sampling branch. |
| `engine/src/kernels/cuda/qsa_select.cu` | 2/2 | Kept upstream LSA sampling alongside the existing counted top-k path, with the HIP-specific sampling branch preserved. |
| `engine/src/prefill/prefill.cpp` | 1/2 | Combined upstream Q4S eligibility with the fork CPU token cap for host expert sharing. |
| `engine/src/prefill/prefill.cpp` | 2/2 | Retained the fork HIP IU8 exclusion within the upstream Q4S/non-Q4S condition split. |
| `engine/src/program/generate.cpp` | 1/8 | Preserved Seabraid hot-share planning; used upstream Q4S-aware automatic per-layer eligibility. |
| `engine/src/program/generate.cpp` | 2/8 | Kept fork hot-order slot planning and upstream variable-sized Q4S slot accounting. |
| `engine/src/program/generate.cpp` | 3/8 | Used the fork's `fill_order` for read-ahead hints in both Q4S and non-Q4S builds. |
| `engine/src/program/generate.cpp` | 4/8 | Admitted the fork's hot-order pair in both builds and used the selected source's upstream Q4S-aware hints. |
| `engine/src/program/generate.cpp` | 5/8 | Kept fork nibble and hot-order fill semantics; retained upstream Q4S multipart/queued fill and size accounting. |
| `engine/src/program/generate.cpp` | 6/8 | Verified the first admitted hot-order slot, using upstream per-expert Q4S byte sizing. |
| `engine/src/program/generate.cpp` | 7/8 | Kept tap diagnostics and upstream DFlash2 context API plus split tap forwarding. |
| `engine/src/program/generate.cpp` | 8/8 | Preserved the fork adaptive-copy wait condition and correctly closed the upstream Q4S DMA-mode conditional. |
| `engine/sycl/src/core/expert_cache.cpp` | 1/4 | Retained fork sized-slot `fill_bytes`; added upstream Q4S slot-capacity and loan-boundary scrub helpers. |
| `engine/sycl/src/core/expert_cache.cpp` | 2/4 | Used the shared sized-slot byte validator for normal fills, avoiding duplicate Q4S byte calculations. |
| `engine/sycl/src/core/expert_cache.cpp` | 3/4 | Applied the same validator to blocking fills. |
| `engine/sycl/src/core/expert_cache.cpp` | 4/4 | Applied the same validator to queued fills; retained Q4S slot capacity/scrub behavior. |

## Decisions and gates

1. Merged the pinned `v0.2.30` tag with the exact requested merge message.
2. Created only rollback branch `fork-main-pre-upstream-0230-20261214` at `665e71089975d1b510d5d9cb07fc3df9344c36c8`.
3. Set `engine/CMakeLists.txt` to upstream version `0.1.79`.
4. Preferred upstream integration/refactors and tests, while retaining the fork's distinct loop, Seabraid, retier, adapt, geometry, conversation-cache, and HIP behavior where applicable.
5. No push, remote write, service action, GPU/device test, or promotion was performed.
6. Orphan `v0.1.x` tags were ignored.
7. Built HIP targets and host targets; ran Python compilation and test enumeration only. `ctest -N` listed 574 cases; no cases were run because this build directory is device-shared.
8. No file was parked; all nine conflicts were faithfully resolved.

## Census and integration follow-ups

- Conflict census delta: none; all nine expected paths conflicted.
- Initial configure exposed that `STRATA_SEABRAID_SOURCE_DIR` was not mapped to the adapter's `compat/strata` path before the wire-header check. The root-to-adapter mapping was added in the build-repair commit `3cfb1efa3`; the requested CMake flags then configured successfully.
- Initial compile checks found a missing HIP function close in the QSA sampling merge, an unterminated Q4S conditional in prefill, and upstream prefill-yield references that needed the fork's concurrent-read flag and error-parameter API. These were corrected in `3cfb1efa3`; the full Ninja build then passed.
- Release notes list opt-in Qwen4-35B-A3B v3 tiers and the new `STRATA_QWEN4_ON_MAIN` switch, plus fixes #8834, #8819, and #8350. No release-note default-policy flip affecting the fork's live pins was identified in this static merge review.
- The initial configure attempt failed before the Seabraid path mapping repair; the final configuration succeeded. No remote write was attempted.
