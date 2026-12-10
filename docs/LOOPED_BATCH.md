# Looped batch windows (CUDA/HIP)

1. **Run rows against the session that owns them.** `engine/src/core/session.cpp:102`
   already carves extra GDN and QSA state into each session. `engine/src/core/verify.cpp:2342`
   selects a session by row, then uses the pass ordinal from `build_loop_schedule`
   (`engine/src/kernels/cuda/loop_adapter.cu:1227`). The forward path already runs
   GDN grouped or over each slot's contiguous row run (`verify.cpp:3053`) and
   appends multi-row K/V with `kv_append_q8_steps` / `kv_append_q4_steps`
   (`verify.cpp:3777`). Replay committed prefixes into those same states, with
   saved projections indexed by pass ordinal and row and QSA tail snapshots
   indexed by slot and pass ordinal. Reuse the state-only replay convention from
   `verify.cpp:5481`. Do not allocate persistent state per proposed row: a
   slot's tokens share a recurrence. Do not extend the stock all-layer commit:
   that fast path assumes contiguous base-layer ordinals (`verify.cpp:7183`).
2. **Carry state instead of re-reading the prompt.** The CUDA/HIP snapshot
   already sizes full carved state (`engine/src/core/conversation_state.cpp:160`)
   and the slot copy already visits every allocated QSA pool
   (`engine/src/program/generate.cpp:19985`). Scope cache matching to loop mode
   and batch slot, including RAM and SSD entries; a mismatch is a miss. Reuse
   the existing file tag (`engine/src/core/conversation_file.cpp:745`) rather
   than add a second format. Re-prefill is the fallback on a miss, not the
   normal resume path. Fits and latency at 262K are **UNVERIFIED**.
3. **Audit before carving slots.** Price the full slot session and identify its
   extra pass bytes, using the existing layout arithmetic
   (`engine/src/core/session.cpp:54`) and card budget at slot allocation
   (`engine/src/program/generate.cpp:9283`). Keep the verifier/DFlash2 reserve
   out of the slot budget (`engine/include/strata/program/stage_reserve.hpp:24`).
   `--kv-resident` changes the resident K/V portion; `--vram-segment-mib`
   changes expert cache segment granularity, not the size of a state carve
   (`generate.cpp:11150`). Reject an impossible carve rather than silently
   lower the VRAM slot count. Actual headroom on the R9700 is **UNVERIFIED**.
4. **Separate captures by execution mode and row layout.** The stock key is a
   function of the row-to-slot mapping (`engine/include/strata/core/verify.hpp:601`).
   Group only like execution modes into a window; stage LoopCD weights per row,
   not in the graph key. `BeginCapture` + lazy fatbin load produced a masked
   `HSA_STATUS_ERROR_OUT_OF_RESOURCES` -> `hipErrorInvalidDeviceFunction` ->
   SIGSEGV class bug. Resolve the loop kernels before capture, following the
   DFlash2 early warm-load precedent (`engine/src/core/dflash2.cpp:770`).
   No new GDN or QSA device kernels are needed. Runtime capture safety is
   **UNVERIFIED**.
5. **Keep the clamp.** `engine/src/program/generate.cpp:5908` limits the window
   to `kVerifyMaxT`. The wider stock fast path depends on the batched GDN commit
   and its split-kernel eligibility (`engine/src/core/verify.cpp:5499` and
   `engine/src/kernels/cuda/verify_kernels.cu`, `gdn_commit_layers`). Keep that
   limit for pass replay instead of inferring wider support from K/V appends.
6. **Leave Metal out.** `engine/src/program/generate.cpp:6266` refuses loop
   batch and disables its conversation cache; Metal window-owned state is not
   covered by the CUDA/HIP state carve. Cyclic splits and deferred batch commits
   also have separate state/dispatch paths (`engine/src/core/verify.cpp:7027`,
   `:7362`); this change targets the single-device serial batch scheduler.
7. **Keep the T=1 bypass.** The bypass schedule has only base ordinals and no
   loop hooks (`engine/src/kernels/cuda/loop_adapter.cu:1243`). The stock batch
   commit and forward math stay selected for this graph bank. Statically,
   this means no loop bridge, coda, recurrence, or extra QSA state is used for
   the window. Byte parity against gate b is **UNVERIFIED** in this checkout.

## Open decisions

- Choose the production slot count, `--kv-resident`, and reserve after an
  isolated hardware validation.
- Decide whether measurements justify a loop-aware all-layer commit or support
  for split/deferred scheduling.
- Re-run gate b on CUDA and HIP, including a mixed-mode workload, before using
  this configuration on the live service.
