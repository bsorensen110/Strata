# Looped batch windows (CUDA/HIP)

1. **Run each row against its slot's pass state.** Each session already
   carves the extra GDN and QSA ordinals (`engine/src/core/session.cpp:117`).
   The verifier selects a session by row and uses the existing loop schedule
   for both forward and host expert dispatch (`engine/src/core/verify.cpp:2352`,
   `:2431`, `:8174`). Contiguous rows of one slot share one recurrence and
   use the stock grouped or multi-row kernels, including Q8/Q4 K/V appends
   (`verify.cpp:3114`, `:3801`). Commit uses the accepted prefix for each
   slot and pass, with projections indexed by pass ordinal and row and QSA
   tails indexed by slot and pass ordinal (`verify.cpp:7304`, `:7336`,
   `:7372`). We did not allocate persistent state per proposed row or extend
   the stock all-layer commit: its tables assume contiguous base-layer state
   (`verify.cpp:7221`, `:7242`). That fast path remains available at T=1.
2. **Carry state instead of reading the prompt again.** Checkpoint sizes and
   slot transfers already cover the full GDN carve and all QSA pools
   (`engine/src/core/conversation_state.cpp:159`,
   `engine/src/program/generate.cpp:19972`, `:20093`). Use this payload in RAM
   and SSD instead of retaining only base state or always recomputing.
   Match both the request's loop key and the physical slot (the solo session
   has its own namespace; `engine/include/strata/kernels/loop_adapter.hpp:234`,
   `generate.cpp:23192`, `:23387`, `:23442`, `:23704`). A slot, pass-mode, or
   payload tag mismatch is a miss. SSD reuses the `LOOPKEY1` footer and checks
   it against the cache index (`engine/src/core/conversation_file.cpp:745`,
   `generate.cpp:23627`); file identity includes adapter/sidecar, loaded
   geometry and coda (`generate.cpp:16198`, `:16256`). Re-prefill is the
   fallback on a miss, an invalid image, or a failed slot copy. Parking
   requires a slot's draft K/V when the MTP layer is loaded. For DFlash2 slot
   drafting, use `--draft-fallback none`; for MTP, use `--batch-mtp`
   (`generate.cpp:9678`, `:20170`). Long-context fit and restore latency are
   **UNVERIFIED**.
3. **Price the carve before allocation and check the late reserve.** Multiply
   the whole `session_bytes` carve by the requested slot count after existing
   width and host-RAM policies; report the extra GDN/QSA bytes separately.
   Use division to check the product against layout room without overflow
   (`engine/src/core/session.cpp:56`,
   `engine/include/strata/program/loop_batch_budget.hpp:7`,
   `engine/src/program/generate.cpp:9237`, `:9325`). After allocating
   sessions, drafters and the head, check room again for late buffers: the
   batch commit arena, DFlash2 binds/taps/verifier arena, and the
   `--vram-reserve-mib` allowance used for graph and scratch headroom
   (`generate.cpp:1037`, `:9728`, `:10463`, `:10602`). The startup error
   derives from `std::runtime_error`; an impossible VRAM carve does not
   silently reduce the slot count. `--kv-resident` trims device K/V but
   keeps backing copies in host RAM (`engine/src/core/layer.cpp:1076`,
   `generate.cpp:9251`). `--vram-segment-mib` changes expert-cache segment
   granularity, not the session carve (`generate.cpp:11229`). The audit does
   not predict allocator fragmentation, graph-bank growth, or a working
   expert-cache size. Actual R9700 headroom is **UNVERIFIED**.
4. **Separate captures by mode and row layout.** The batch key includes
   row-to-slot mapping and a loop-mode bit. LoopCD coefficients are staged
   per row, not baked into that key (`engine/include/strata/core/verify.hpp:605`,
   `engine/src/program/generate.cpp:20382`, `:20664`). Do not capture one
   mixed-mode graph: the loop step sequence and state ordinals differ.
   Lazy T=1 bypass graph bank + T>=2 window captures must warm-load every
   kernel **outside** stream capture: `BeginCapture` + lazy fatbin load
   produced a masked `HSA_STATUS_ERROR_OUT_OF_RESOURCES` ->
   `hipErrorInvalidDeviceFunction` -> SIGSEGV class bug. Resolve the adapter
   kernels and the reused GDN/QSA replay variants at startup before filling
   the expert cache (`generate.cpp:9015`,
   `engine/src/kernels/cuda/loop_adapter.cu:1057`,
   `engine/src/kernels/cuda/verify_kernels.cu:2038`,
   `engine/src/kernels/cuda/native_qsa_indexer.cu:304`), following the
   DFlash2 prepare precedent (`engine/src/core/dflash2.cpp:777`). GDN
   preloads both replay-width specializations; QSA step count is dynamic.
   No new device kernel or capture-time BLAS dispatch is needed for the
   adapter batch path. Runtime capture safety, including all legacy
   backend-specific fast paths, is **UNVERIFIED**.
5. **Keep the lookup clamp.** `engine/src/program/generate.cpp:5914` limits
   lookup to `kVerifyMaxT`, a build-dependent width
   (`engine/include/strata/kernels/verify_kernels.hpp:28`,
   `engine/include/strata/kernels/window_limits.hpp:27`). Stock split GDN
   can use the all-layer commit; it isn't disabled simply by
   `STRATA_GDN_SPLIT=1` (`engine/src/kernels/cuda/verify_kernels.cu:2063`).
   Multi-row K/V append alone is not proof that pass replay can use wider
   lookup windows.
6. **Leave Metal and split scheduling out.** The Metal refusal and its
   cache force-off are unchanged (`engine/src/program/generate.cpp:6273`).
   CUDA/HIP loop batch uses one verifier device; layer-split scheduling is
   refused. Concurrent prompt reads and coalesced BCO follower reads are
   not used in loop batch: the former shares adapter scratch, the latter
   has no follower loop-mode field (`generate.cpp:9012`, `:9023`, `:22394`).
   Serial layer-yield synchronizes the prompt stream before decode enters
   (`engine/src/prefill/prefill.cpp:9055`).
7. **Keep T=1 on the stock path.** A loaded adapter takes `loop_passes=1`
   as a request override, not as its startup geometry
   (`engine/src/kernels/cuda/loop_adapter.cu:1093`,
   `engine/src/program/generate.cpp:22958`). The scheduler marks T=1 as
   non-loop, and the recorder and commit use only the base ordinals, no
   adapter hooks, and the stock bank (`generate.cpp:28817`,
   `engine/src/core/verify.cpp:2206`, `:7155`, `:7221`,
   `engine/src/kernels/cuda/loop_adapter.cu:1274`). Extra state is allocated
   for each slot's possible looped requests but is not used to compute T=1
   windows. Byte parity against gate b is **UNVERIFIED** in this checkout.

## Open decisions

- Choose the production slot count, `--kv-resident`, and graph reserve
  after an isolated hardware check; no new production default is proposed.
- Decide whether to extend support to DFlash2 with resident MTP fallback,
  concurrent/coalesced prefill, split windows, or Metal.
- Decide whether profiling warrants a wider lookup window or a dedicated
  all-layer loop commit after T=1 parity and accepted-prefix replay are
  validated on CUDA and HIP.
