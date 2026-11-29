# Architectural Boundary Note: Serve-Side `n_cmpl` vs. Engine-Native Multi-Candidate Sampling

## Why Engine C++ Changes Were Deferred (`engine/` Untouched)

In Strata's `fork/fork-main` architecture (`terminal/serve/` + `engine/`):

1. **No multi-candidate wire command or shared read-only prefix fork across active slots:**
   - The native engines (`engine/src/program/generate.cpp`, `engine/src/inkling2/ink_serve.h`, `engine/src/split/tools/sfnx.cpp`, Hy4) execute one sequence per `GEN` / `BGEN <slot>` command (`1` prompt -> `1` token stream -> `1` `DONE` / `BDONE`).
   - There is no `n=` / `BFORK` wire primitive that prefills one prompt into read-only shared KV pages and forks `N` concurrent active decode slots with independent `SamplerParams` / RNG states directly inside a single batched decode step.

2. **Why concurrent `BGEN` dispatch from the serve layer is unsound without engine changes:**
   - In `StrataEngine.generate_batched` (`terminal/serve/server.py:2141-2639`), prompt admissions serialize on `self.ctl` (`_take_control`).
   - Launching `N` child `generate_batched` threads concurrently causes:
     - **Mid-prefill preemption (`stop_when=others`)**: if child 0 starts on the solo `GEN` path (`alone=True`), child 1 arriving in `_take_control` sets `self.waiting > 0`, immediately sending `STOP` to child 0 and forcing a slot handoff/re-admission.
     - **Cache misses across slots in Inkling (`ink_serve.h`)**: without `shared_prefix=1` (e.g., `inkling_mock_engine.py --cache-model` or `--no-ckpt`), `prompt_ckpt_prefix` (`ids[:-1]`) is stored per-slot (`reqs[s]`). If slot 0 is still busy decoding child 0 when child 1 enters `BGEN`, `pick_slot` assigns child 1 to slot 1, whose `prompt_ckpt_prefix` is empty, causing a cold prefill (`reused=0`).
     - **Slot contention / parking churn in `generate.cpp`**: `pin=N` pins one shared prefix checkpoint on the main session; `STRATA_SLOT_CKPT_MOVE` / `slot_read=1` cannot read from an actively decoding slot when `req_pin > 0` or without `batch_mtp`.

## What the Sound Serve-Side Implementation Does

The serve layer (`terminal/serve/server.py` + `terminal/serve/server_parts/openai_api.py`) implements **serialized multi-candidate fan-out** over `/v1/chat/completions`:

1. **Single render/prepare pass**: Messages, tools, thinking kwargs, structured output format, and vision embeddings are rendered and tokenized **once** (`Service.prepare`).
2. **Prefix pinning / reuse**: When `n_cmpl > 1` and `strata_prefix` was not explicitly supplied by the client, the fan-out pins `strata_prefix = {"tokens": len(ids) - 2}` (when eligible: text prompt `len(ids) >= 3`, non-Hy4, non-split, and on Inkling only when `shared_prefix=1` is advertised; Inkling without `shared_prefix=1` uses its automatic `prompt_ckpt_prefix` at `len(ids) - 1`).
3. **Serialized admission (`0, 1, ..., N-1`)**:
   - Candidate `0` executes first to completion, prefilling the shared prompt **once** and leaving the checkpoint / slot cache populated.
   - When `batch == 0`, the fan-out holds `svc.fifo` across all `N` candidates so no unrelated request can evict the single session between candidate `0` and candidates `1..N-1`.
   - Candidates `1..N-1` execute sequentially after candidate `0`, hitting the engine's prefix/turn/slot cache (`RESUME` / `reused > 0`) and sampling with distinct per-candidate `seed` values.
4. **OpenAI response assembly**:
   - Emits `choices[0..N-1]` with per-choice `index`, `message`/`delta`, `finish_reason`, and `logprobs`.
   - Reports `usage.prompt_tokens` **once** (candidate 0's shared prefill), `prompt_tokens_details.cached_tokens` from candidate 0 (external pre-existing cache reuse, never inflated across internal children), and sums `completion_tokens` and `completion_tokens_details.reasoning_tokens` across all `N` candidates.

## What an Engine-Native Version Would Change

An engine-native implementation in `engine/` would eliminate the `N`-pass decode serialization latency while keeping identical HTTP semantics:
1. **Protocol**: Add `n=<N>` and `seeds=<s0>,<s1>,...` (or `BFORK <base_slot> <dst_slot> seed=<seed>`) to `GEN` / `BGEN`.
2. **KV / Recurrent State Sharing**: Prefill `[0..n-1]` once on the admission session, retain the shared prompt KV pages as read-only (`refcount = N`) across `N` batch slots (and snapshot GDN/SSM/PLE recurrent tail state once per child slot), so all `N` candidates enter the same batch decode loop simultaneously without copying `N` full prompt KV tables or decoding one candidate at a time.
3. **Per-Slot Sampling**: Instantiate `N` independent `SamplerParams` / RNG states (`seed_0 .. seed_{N-1}`) for the `N` decoding slots in `forward_batch` / `sample_logits` (and verify/MTP buffers per slot).
4. **Telemetry / Stream Framing**: Tag output lines with choice index (`BT <slot> <choice_idx> <tok>` or `T <choice_idx> <tok>`) so `terminal/serve/` can interleave SSE deltas for `choices[0..N-1]` concurrently in real time.
