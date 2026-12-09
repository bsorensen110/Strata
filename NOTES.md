# Decode-Shared Helper CUDA Graph Replay (`STRATA_DECODE_SHARED_GRAPH=1`) & Overlap Audit

## 1. Scope & Verified Ground Truth

- **Env gate**: `STRATA_DECODE_SHARED_GRAPH=1` (strict `"1"` only; default OFF; gate-off execution path byte-identical, zero new state read when OFF, `engine/` tree untouched).
- **Wire worktree (`wt-seabraid-dec`)**: branch `feat/decode-offload-20261208`, base `0e2cb7d`, commit `74f107ce829bf1de6bd6f0c167531cd83ea656f6`.
- **Fork worktree (`wt-dec-offload-helper`)**: branch `feat/dec-offload-helper-20261208`, base `7713c7513` (`git diff 7713c7513..HEAD -- engine/` is empty).
- **Frozen wire v12 contract (re-verified from `adapters/strata/wire/strata/seabraid/channel_layout.hpp` & `build-dec-shared-sm120`)**:
  - `kVersion = 12` (`channel_layout.hpp:63`)
  - `sizeof(Header) == 2752` (`channel_layout.hpp:266`)
  - `kMagic = 0x31445242414553ull` (`"SEABRD1"`, `channel_layout.hpp:62`)
  - `STRATA_GEOMETRY = flash_next` (`n_embd = 2560`, `n_layers = 48`, `n_expert = 512`, `n_expert_used = 10`, `n_ff = 640`, `n_ff_shexp = 640`, `engine/include/strata/core/geometry.hpp:23-68`)
  - `STRATA_VERIFY_MAX_T = 16` (`kWindowMaxT = 16`, `engine/include/strata/kernels/window_limits.hpp:23`)
- **Built helper binary (`build-dec-shared-sm120/seabraid-helper-xvendor`)**:
  - `CMAKE_CUDA_ARCHITECTURES = 120` (`/opt/cuda/bin/nvcc`, CUDA 13.5.37, Release)
  - `sm_120` cubin count (`cuobjdump --list-elf`): **17** (unchanged vs previous candidate)
  - SHA-256: `4389c5728dbc8014d6fedc86887f75ec9bbfa1c702281220d7319d1541c05752`
  - Verification ceiling: compile + link + host unit tests ONLY (no GPU binary executed, no speed claims made).

---

## 2. Graph Architecture Choice: 768-Key `(layer, T)` Kernel-Only MVP

### 2.1 Why Key = `(layer, n_tok)` (`max = 768`, no eviction, warn once) Over 16 Per-`T` Graphs + `cudaGraphExecKernelNodeSetParams`
1. **`n_tok` (`T`) MUST be in the key**: `shared_expert_multi` (`7713c7513:engine/src/kernels/cuda/shared_expert.cu:219-323`) bakes `n_tok` into template instantiations (`q8_0_pair_swiglu_launch<T>`, `bf16_f32_mmvf_multi_kernel<256, NT>`, `native_small_mmvq` vs `native_mmvq_multi` vs `dense_i8_tc_decode_ksplit_kernel<8, 1|2>`), launch grids (`10*T`, `ceil(640*T/256)`, `(5, T)`), and scalar arguments.
2. **Why `cudaGraphExecKernelNodeSetParams` over 16 per-`T` graphs was declined in favor of 768-key `(layer, T)`**:
   - **No safe parameter-count metadata without touching `engine/`**: All 6 launched kernels (`native_quantize_q8_1_kernel` [4 args], `native_mmvq_multi_kernel` [8 args], `native_small_mmvq_kernel` [5 args], `dense_i8_tc_decode_ksplit_kernel` [6 args], `bf16_f32_mmvf_kernel` [6 args] / `bf16_f32_mmvf_multi_kernel` [11 args], `sigmoid_scale_rows_vec4_kernel` [3 args]) are TU-internal templates inside `engine/src/kernels/cuda/{native_mmvq,dense_i8_tc,native_bf16,shared_expert}.cu`, and `engine/` is frozen. `cudaGraphKernelNodeGetParams` returns an unterminated `void** kernelParams` array without an argument count (`cuda_runtime_api.h:9788-9813`), so blind pointer scanning risks out-of-bounds host reads on 3- and 4-parameter nodes, and non-`Q8_0` checkpoints change topology from 6 to 7 kernel nodes.
   - **Per-hop host API overhead**: Decode traverses layers `0..47` sequentially, changing `layer` on **100% of hops**. Updating 3 weight-bearing nodes (`gate+up`, `down`, `gate_inp`) per hop would execute `3 x cudaGraphExecKernelNodeSetParams + 1 x cudaGraphLaunch = 4` CUDA Graph API calls per hop, eroding the 6-launch `9.19 us` host-API budget, whereas per-`(layer, T)` graphs execute **1 `cudaGraphLaunch` (`0` `SetParams` calls)** per hop.
   - **Lazy instantiation & fail-open**: Only observed `(layer, T)` pairs are captured (`48` tiny 6-node graphs for `T=1`; max `48 * 16 = 768` across all `T=1..16`, fitting cleanly in the `~266 MiB` free VRAM left after `239.30 MiB` shared weights load out of `505.69 MiB` free VRAM). Any `cudaGraphInstantiate` failure (`cudaErrorMemoryAllocation`, etc.) fails open permanently for that key with one warning and serves the hop eagerly.

### 2.2 Why Kernel-Only MVP Over Whole-Hop (`H2D + kernels + D2H`) Capture
1. **Addendum Item 7 boundary**: Capturing `H2D + kernels + D2H` in one graph requires moving D2H `cudaMemcpyAsync` out of `DecodeSharedTier::finish()` (`0e2cb7d:compat/strata/strata-ext/src/decode_shared_tier.hpp:322-328`) into `begin()` before `s.re.finish()` (`helper_serve.cpp:236`) — which is **Audit Lever #1**, explicitly excluded from this graph-only change (`decgraph-ADDENDUM.md` Item 7). Keeping stream capture open across `s.re.finish()` (`cudaStreamSynchronize(s.re.stream_)`) or deferring graph launch until `finish()` would serialize shared GPU compute behind `s.re.finish()`.
2. **`STRATA_DECODE_SHARED_REG` orthogonality & `engine/` freeze**: `s.ch.x()` and `s.ch.out()` reside in `mmap(MAP_SHARED)` POSIX shm (`0e2cb7d:adapters/strata/wire/strata/seabraid/channel.hpp:335`), which is pageable unless `STRATA_DECODE_SHARED_REG=1` is set AND `ChannelHostRegGuard::registered_` (`7713c7513:engine/src/seabraid/helper_serve_xvendor.cpp:166-203`) succeeded. `registered_` is private inside `engine/src/seabraid/helper_serve_xvendor.cpp` (`engine/` untouched per Brief Req 6) and absent in serial `helper_serve.cpp:289`.
3. **Failure-echo isolation**: `helper_serve.cpp:239` computes `shared_dst = ok ? (s.ch.out() + nt * H) : nullptr` *after* `s.re.finish()`, suppressing writes to `s.ch.out()[nt*H..2*nt*H)` if `s.re.finish()` failed.

---

## 3. Pointer-Stability & Frozen-Knob Proof

Verified against `0e2cb7d` (wire) and `7713c7513` (fork):

1. **Single-allocation device buffers & stream per plan**:
   - `load_plan()` (`0e2cb7d:compat/strata/strata-ext/src/helper_serve.cpp:80,104`) calls `s.shared.close()` then `s.shared.open(...)` before publishing `kLoaded` (`:118`; `7713c7513:engine/src/seabraid/helper_serve_xvendor.cpp:222`).
   - `DecodeSharedTier::open()` (`0e2cb7d:compat/strata/strata-ext/src/decode_shared_tier.hpp:174-261`) creates `stream_` once (`:174`), allocates `d_x_`, `d_out_`, `d_gate_buf_`, `d_up_buf_`, `d_g_buf_`, and `d_q8_1_` once for `max_t = kWindowMaxT = 16` (`:178-184`), and allocates/uploads per-layer `layers_[l].{d_gate, d_up, d_down, d_gate_inp}` once (`:204-258`).
   - Between hops, none of `serve_layer()` (`:213-255`), `serve_blobs()` (`:142-154`), `serve_tier_round()` (`:187-193`, mutating only `RemoteExperts s.re`), or `serve_prefill_worker()` (`helper_serve_xvendor.cpp:54-79`) reallocates or frees any `DecodeSharedTier` buffer. `shared_expert_multi` performs zero internal allocations (`7713c7513:engine/include/strata/kernels/shared_expert.hpp:46-50`).
   - On plan reload or teardown, `DecodeSharedTier::close()` synchronizes `stream_`, calls `graph_cache_->clear()` (`cudaGraphExecDestroy` on all cached graphs), and resets `graph_cache_` before destroying `stream_` and freeing device buffers.
2. **`d_out_` 16-byte (`float4`) alignment invariant**:
   - `launch_sigmoid_scale_rows` (`7713c7513:engine/src/kernels/cuda/shared_expert.cu:200`) evaluates `((uintptr_t) out & 15u) == 0` on the host at capture time. `d_out_` is allocated via `cudaMalloc` (256-byte aligned), never sub-sliced (`decode_shared_tier.hpp:312,320`), and verified once at `open()` via `decode_shared_out_vec4_aligned(d_out_)` (failing open with one warning if ever unaligned).
3. **Static & global kernel knobs frozen before first capture**:
   - `shared_expert_set_native_bf16(true)` is set once in `open()` (`decode_shared_tier.hpp:172`).
   - `apply_ada_defaults()` runs once at `serve_plans()` entry (`helper_serve_xvendor.cpp:209`).
   - `g_multi_exact` (`true`, `7713c7513:engine/src/kernels/cuda/native_mmvq.cu:1257`), `b6_rows_mode()` (`:1262`), `s26_tsum_on()` (`:1270`), `q8_packed_registry()` (`:3186`, empty in helper — setters in `native_dense.cpp:753` and `q36_engine.cu:1447` are never called by helper), `STRATA_MMVQ_PAIR_SWIGLU` (`:4180`), `dense_i8_tc_min_t()` (`:4290`), `dense_i8_tc_decode_enabled()` (`dense_i8_tc.cu:1712`), `mmvf_fast()` (`native_bf16.cu:523`), `default_pair` (`shared_expert.cu:224`), `fused_swiglu_q81_enabled()` (`:211`), and `batch` (`:301`) have zero runtime mutators during helper serving.
   - Note on `T >= 9`: `dense_i8_tc.cu::current_cc()` (`dense_i8_tc.cu:1683-1696`) calls `cudaGetDevice` + `cudaDeviceGetAttribute` during the first-occurrence capture of `T >= 9` keys (legal under `cudaStreamCaptureModeThreadLocal`); subsequent graph replays bypass those 6 host queries automatically.
   - Bit-parity: Graph replay launches the identical kernels with identical grid/block/arguments as eager execution (bit-identical output to gate-off).

---

## 4. Hop-Level Overlap Analysis Verdict (Code Evidence)

### 4.1 Cross-Hop Pipelining (`hop[N]` -> `hop[N+1]`): PROVEN DATA- AND PROTOCOL-BLOCKED

1. **Layer `l -> l + 1` true residual data dependency (`7713c7513:engine/src/core/verify.cpp`)**:
   - In `Verifier::record_window`, layer `l`'s `post(l, grp)` combines primary VRAM hits, CPU miss rows, and helper outputs (`remote_opt_->combine(bo_ + tb * N, ..., cs)` at `verify.cpp:3757`, reading mapped `m_sum_` populated by `RemoteExperts::seabraid_helper_finish` -> `seabraid_accept_rows` -> `remote_opt_->accumulate` at `remote_experts.cpp:1491-1550`; in wire v12 `wt-dec-offload-engine`, shared rows `ch.out()[nt*H..2*nt*H)` also merge into layer `l`'s MoE output `bo_`).
   - Immediately next in stream order (`verify.cpp:3791-3792`: `post(l, grp); if (l + 1 < le_) pre(l + 1, grp);`), layer `l + 1`'s `pre(l + 1, grp)` invokes `gr_read_group(0, pending=true, inj2_, inj_, ...)` (`verify.cpp:2152-2185`), setting `a.apply = true` and `a.bo_prev = bo_ + t * N` (`:2159-2160`) to fold layer `l`'s `bo_` into the hyper-connection residual state `Rt(t)` and compute `xm = mixed_ + tb * N` (`:2195`) for layer `l + 1`'s attention/GDN mixer.
   - Layer `l + 1`'s attention/GDN block writes its output into `bo_ + tb * N` (`verify.cpp:3312` for QSA; GDN out-projection for GDN), after which `gr_read_group(1, true, inj_, inj2_, ...)` (`verify.cpp:3334`) folds that `bo_` into `Rt(t)` to produce layer `l + 1`'s FFN input `xm = mixed_ + tb * N`, which the router (`verify.cpp:3361-3383`) consumes to produce `ids_` / `w_` before `doorbell_publish` (`verify.cpp:3424-3439`) writes `m_x_`, `m_ids_`, `m_w_` (`h_x_`, `h_ids_`, `h_w_`).
   - **Proof**: Neither `x[l + 1]` (`xm`) nor `ids[l + 1]` / `weights[l + 1]` exists mathematically or in memory until `out[l]` has been returned by the helper, combined into `bo_[l]`, and transformed by layer `l + 1`'s attention/GDN sublayer and router.
2. **Sub-window group (`G == 2`) & wire v12 single-mailbox serialization**:
   - Even if a window is split into `G == 2` token groups within one layer, the host doorbell loop (`verify.cpp:4852-4985`) services `k = 0..steps-1` synchronously (`pool(...)` completes `begin` + `finish` before raising `*flag = want`), `RemoteExperts::seabraid_helper_begin` fences in-flight requests (`if (bl_pending_) seabraid_helper_finish(...)`, `remote_experts.cpp:1426-1427`), and frozen wire v12 has a single request/response mailbox (`Header::req_seq` / `resp_seq`, single `Layout::x`, `Layout::ids`, `Layout::weights`, `Layout::out`, `channel_layout.hpp:186-188, 335-340`).

### 4.2 Intra-Hop Overlap: Active Concurrency vs. Remaining Blockers

1. **Already active intra-hop concurrency (preserved and tightened by `STRATA_DECODE_SHARED_GRAPH=1`)**:
   - **Helper dual-stream routed || shared compute (`0e2cb7d:compat/strata/strata-ext/src/helper_serve.cpp:227-236`)**: `s.re.begin()` submits routed H2D + grouped MoE + reduce + routed D2H onto non-blocking `RemoteExperts::stream_` (`7713c7513:engine/src/core/remote_experts.cpp:652`) and returns immediately; `s.shared.begin()` then submits shared H2D + `shared_expert_multi` (or single `cudaGraphLaunch`) onto a separate non-blocking `DecodeSharedTier::stream_` (`decode_shared_tier.hpp:174`) *before* `s.re.finish()` synchronizes `s.re.stream_`. Shrinking shared kernel submission from 6 launches to 1 `cudaGraphLaunch` hands control to `s.re.finish()` earlier while both streams execute concurrently on the GPU.
   - **Cross-device primary GPU + CPU miss pool || helper hop (`7713c7513:engine/src/core/verify.cpp:3650-3709, 4943-4949`)**: While the helper executes `serve_layer`, the primary GPU concurrently executes its resident VRAM hit experts on `cs_` and CPU pool workers compute miss experts before joining at `wait_flag_ge(m_flag_, ring, cs)`.
2. **Remaining intra-hop overlap candidates & code-backed blockers**:
   - **Candidate A — Enqueue shared D2H `cudaMemcpyAsync` in `begin()` before `s.re.finish()`**:
     - *Blocker 1 (Scope fence)*: Explicitly classified as **Audit Lever #1** (`kernel-audit-report.md` §3.1) and forbidden in this graph-only change by `decgraph-ADDENDUM.md` Item 7 (*"Do NOT implement audit levers (#1-#6) in this job — graphs only. Exception allowed: none"*); bundling it behind `STRATA_DECODE_SHARED_GRAPH=1` would also confound the graph-replay A/B measurement.
     - *Blocker 2 (Pageable `mmap` & failure contract)*: Under `STRATA_DECODE_SHARED_REG=0` (required orthogonal by Brief Req 6), `s.ch.out()` is pageable `mmap` memory (`channel.hpp:335`), where `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, stream_)` synchronizes `stream_` on the host thread (inflating `Header::svc_begin_ns` at `helper_serve.cpp:235,250`); and `helper_serve.cpp:239` gates `shared_dst = ok ? (s.ch.out() + nt * H) : nullptr` on `s.re.finish()` succeeding first.
   - **Candidate B — Side-stream fork/join of scalar gate (`bf16_f32_mmvf`, Launch #5) parallel to `gate+up -> quant -> down` (Launches #1–#4) inside `shared_expert_multi`**:
     - *Blocker*: `shared_expert_multi` resides in `7713c7513:engine/src/kernels/cuda/shared_expert.cu:219-323` (`libstrata_kernels.a`), which is off-limits (`do not touch engine/ tree`; `sm_120` cubin count fixed at 17), and Launch #5 is a 1-CTA `[1, 2560]` dot product (`~1.1-1.5 us` GPU time) where `cudaEventRecord` + `cudaStreamWaitEvent` nodes cost roughly as much as the kernel itself (superseded by Audit Lever #3 grid-merge in a separate kernel job).
   - **Candidate C — Sub-window token-slice pipelining (`H2D -> compute -> D2H` chunked across `n_tok`)**:
     - *Blocker*: At `T = 1`, `native_quantize_q8_1` (`shared_expert.cu:253`) consumes the entire `2560`-float row immediately and `sigmoid_scale_rows` (`:308`) scales the entire output row last. At `T = 2..16`, splitting `n_tok` across sub-streams breaks single-pass multi-column weight reuse (`7713c7513:engine/include/strata/kernels/shared_expert.hpp:75-76`), multiplying `5.23 MiB` GDDR7 weight reads by the chunk count and strictly increasing GPU time.
