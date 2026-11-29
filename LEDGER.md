# Change Ledger (`feature/ncmpl-multi-candidate` vs. `fork/fork-main` @ `c0d54e3aa`)

Architectural boundary note: [NOTE.md](NOTE.md). Pre-edit pipeline & thinking-param census: [CENSUS.md](CENSUS.md).

---

## 1. Per-Hunk Change Log

### Hunk A — `terminal/serve/frontend.py:796-798` (`openai_to_messages`)
- **What:** Reads `top_et = req.get("enable_thinking")`. When `top_et is not None and not top_et and "enable_thinking" not in ctk`, sets `kwargs["enable_thinking"] = False` before iterating `chat_template_kwargs` (`ctk`).
- **Why:** Census showed `/v1/chat/completions` has no key-stripping sanitizer, yet `openai_to_messages` previously only inspected `chat_template_kwargs.enable_thinking`, silently dropping top-level `enable_thinking: false`. Because all downstream template renderers (`ChatTemplate`, `hy4_dialect.template_kwargs`, `inkling_dialect.template_kwargs`) and thinking guards (`Service.prepare`, `force` token opening) already consume `kwargs["enable_thinking"]`, setting it here makes top-level `enable_thinking: false` behave identically to nested `chat_template_kwargs: {"enable_thinking": false}`.
- **Existing behavior preserved:**
  - Explicit `chat_template_kwargs.enable_thinking` retains precedence (`"enable_thinking" not in ctk` guard).
  - Top-level `enable_thinking: true` leaves `kwargs["enable_thinking"]` unset just like `chat_template_kwargs: {"enable_thinking": true}` (so any explicit `reasoning_effort` or `ctk.reasoning_effort` still governs level, while defaults remain thinking-on).
  - `/v1/messages`, `/v1/responses`, and all other `effort_kwargs` mappings are untouched.
- **Default-off proof:** When top-level `enable_thinking` is absent or `None`, `top_et is not None` is `False`; the loop produces the exact same `(messages, tools, kwargs)` tuple as `fork/fork-main`.

### Hunk B — `terminal/serve/server.py:5404-5409` (`Service.with_shared`)
- **What:** Added `req.get("enable_thinking") is None and \` to the guard deciding whether to inject shared/config default `reasoning_effort` into `req["reasoning_effort"]` for `api == "openai"`.
- **Why:** Previously `Service.with_shared` only checked `"enable_thinking" not in ctk`, so whenever `config_effort` or `shared["reasoning_effort"]` was set, a request carrying top-level `enable_thinking: false` (without `reasoning_effort` or nested `ctk`) had `"reasoning_effort": <default>` injected onto `req`. Adding `req.get("enable_thinking") is None` mirrors the existing `"enable_thinking" not in ctk` semantics for both `false` and `true`.
- **Existing behavior preserved:** Anthropic (`api != "openai"`), `max_tokens`, and `preserve_*` merging are untouched.
- **Default-off proof:** When `"enable_thinking"` is absent or `None` on `req`, `req.get("enable_thinking") is None` evaluates `True` — identical boolean condition to `fork/fork-main`.

### Hunk C — `terminal/serve/server_parts/openai_api.py:6-27, 170-246` (Validation & Per-Candidate Seed Derivation)
- **What:** Added `DEFAULT_MAX_N_CMPL = 4`, `_splitmix64`, `_to_pos_seed`, `parse_n_cmpl(req, max_n_cmpl=DEFAULT_MAX_N_CMPL)`, `parse_candidate_seeds(req, count)`, and `derive_candidate_seeds(count, *, seeds=None, base_seed=None)`.
- **Why:**
  - Enforces OpenAI `n` / `n_cmpl` validation (`int >= 1`, not `bool`, matching when both supplied, capped at configured `max_n_cmpl`), rejecting malformed inputs with 400 (`ValueError`).
  - Validates optional `seeds[]` (`list` of positive ints `< 2^64` matching `count`).
  - Derives distinct positive integer seeds in `[1, 2^63 - 1]` using SplitMix64 (`_splitmix64`) keyed from `base_seed` (with candidate `0` retaining `base_seed`) or 8 bytes of OS entropy (`os.urandom(8)`) when `base_seed` is unset/non-positive, avoiding the engine clone behavior (`ink_serve.h` maps `seed=0` to fixed seed `20261121ULL`).
- **Existing behavior preserved:** Pure additive helpers; no existing function signatures altered.
- **Default-off proof:** `parse_n_cmpl` returns `1` when neither `n_cmpl` nor `n` is provided; `parse_candidate_seeds` returns `None` when `seeds` is absent/null. None of `_splitmix64` / `derive_candidate_seeds` executes unless `n_cmpl > 1`.

### Hunk D — `terminal/serve/server_parts/openai_api.py:248-305` (`_build_collected_choice`, `openai_collect`)
- **What:** Factored per-choice accumulation into `by_choice[idx]` + `_build_collected_choice(idx, acc, mcp)` inside `openai_collect(chunks)`. Handled empty `"choices": []` frames (e.g., usage-only final frames). Emits `strata_mcp` only on choice `0`.
- **Why:** Existing `openai_collect` hardcoded `c["choices"][0]` and always returned a single-element `choices` array. Collecting by `ch.get("index", 0)` reconstructs `choices[0..N-1]` in index order for non-streaming responses and client collection helpers, with independent `content`, `reasoning_content`, `tool_calls`, `finish_reason`, and `logprobs` per candidate.
- **Existing behavior preserved:** Single-candidate streams (`idx == 0`) construct the exact same `id`, `object`, `created`, `model`, `choices[0]`, `usage`, and optional metadata keys (`timings`, `strata_rejected_tool_calls`, `strata_unread_tool_markup`). Note that when `n_cmpl > 1`, `openai_collect` collects chunks emitted sequentially by `openai_ncmpl_chunks` with each chunk already carrying `"index": idx`.
- **Default-off proof:** For single-choice streams (the only streams produced when `n_cmpl == 1`/omitted), `by_choice` has sole key `0` and `_build_collected_choice(0, by_choice[0], mcp)` produces the exact same dictionary structure and key order as `fork/fork-main`.

### Hunk E — `terminal/serve/server.py:313-325, 4498-4499, 10170-10173` (`Service` Attributes & `_main` Config Cap)
- **What:** Imported the new helpers from `serve.server_parts.openai_api`; initialized `self.max_n_cmpl = DEFAULT_MAX_N_CMPL` (`4`) and `self._fanout_tl = threading.local()` on `Service.__init__`; validated `cfg.get("max_n_cmpl", DEFAULT_MAX_N_CMPL)` as an integer `>= 1` (not `bool`) in `_main`, exiting with `SystemExit` on invalid config and applying `svc.max_n_cmpl = mnc`.
- **Why:** Makes `max_n_cmpl` configurable via server run config while defaulting safely to `4`, and initializes thread-local coordination state for serialized fan-out without affecting unrelated threads.
- **Existing behavior preserved:** `_main` without `max_n_cmpl` in config keeps `svc.max_n_cmpl = 4`; invalid config values fail fast before binding HTTP, matching sibling config checks (`repeat_stop_tokens`, `env_to_user`).
- **Default-off proof:** `self.max_n_cmpl` is read only by `parse_n_cmpl` on `/v1/chat/completions`, and `self._fanout_tl` has no `fifo_held`/`keep_emb` attributes set outside `openai_ncmpl_chunks`.

### Hunk F — `terminal/serve/server.py:5301-5311, 6284-6295, 6344, 6871` (`_fanout_tl` FIFO & Vision Embeddings Guards)
- **What:**
  - In `Service.end_engine_if_unchanged` (`5301-5311`): checks `fanout_held = bool(getattr(getattr(self, "_fanout_tl", None), "fifo_held", False))`; when `True`, does not attempt non-blocking `self.fifo.acquire` or `self.fifo.release()` because the current thread already holds `self.fifo` for the enclosing `n_cmpl` fan-out.
  - In `Service._run` (`6284-6295, 6344, 6871`): checks `hold_fifo = bool(getattr(fanout_tl, "fifo_held", False))` and `keep_emb = bool(getattr(fanout_tl, "keep_emb", False))`. When `hold_fifo` is `True`, inner `self.fifo` acquisition around the single-request turn is skipped (outer `openai_ncmpl_chunks` holds `self.fifo`). When `keep_emb` is `True`, `self.embeddings.path` and `self.embeddings.keys` are preserved across candidates `0..N-1` and `Path(emb).unlink` is deferred to the outer `openai_ncmpl_chunks` `finally` block (`svc.drop_embeddings()`).
- **Why:**
  - On non-batched engines (`batch == 0`), releasing `svc.fifo` between candidate `0` and candidate `1` would allow an intervening request to overwrite the live session/prefix cache between candidates (AND `end_engine_if_unchanged` would deadlock/fail trying to acquire a lock already held on the same thread).
  - For multimodal prompts, candidate `0`'s `Service._run` would unlink `.sve` before candidate `1` executes unless `keep_emb` is set.
- **Existing behavior preserved:** Waiters outside `openai_ncmpl_chunks`, all Anthropic/Responses requests, all `/v1/chat/completions` requests with `n_cmpl == 1`/omitted, and `--batch > 0` runs never set `fifo_held`/`keep_emb`.
- **Default-off proof:** `getattr(fanout_tl, "fifo_held", False)` and `getattr(fanout_tl, "keep_emb", False)` are always `False` except inside the `try/finally` dynamic extent of `openai_ncmpl_chunks`.

### Hunk G — `terminal/serve/server.py:7259-7388` (`_ChildCancel`, `_ncmpl_base_sampling`, `openai_ncmpl_chunks`)
- **What:**
  - `_ChildCancel(threading.Event)`: per-candidate `Event` delegating `is_set()` to the parent request's `cancel` Event and copying `_strata_key` if present, avoiding shared mutation across children while ensuring client disconnects propagate immediately.
  - `_ncmpl_base_sampling(svc, req, ids)`: strips `n_cmpl`, `n`, `seeds`, and auto-populates `strata_prefix = {"tokens": ...}` when absent and safe: `len(ids) >= 3`, no image embeddings, not `split_engine`, not `hy4`, and on `inkling` only if `engine.info.get("shared_prefix") == "1"` (chunk-aligned via `engine.info.get("chunk")`).
  - `openai_ncmpl_chunks`: executes candidates `0..N-1` sequentially under one shared `cid`/`created`, acquiring `svc.fifo` once when `not batch`, retaining `keep_emb` across children, passing `seed=cand_seed` and optional structured `validator` per child, rewriting each chunk's `choices[*]["index"] = idx`, counting `usage.prompt_tokens` and `prompt_tokens_details.cached_tokens` once from candidate `0`, summing `completion_tokens` and `completion_tokens_details.reasoning_tokens`, emitting `usage` only on the last emitted candidate (`idx == last_idx` or cancel), and releasing `fifo` + dropping embeddings in `finally`.
- **Why:** Implements serve-side multi-candidate fan-out cleanly within the HTTP/serve boundary without C++ engine edits, guarantees candidate `0` prefills first and candidates `1..N-1` hit the engine cache (`RESUME`/`reused`), and enforces OpenAI multi-choice response & usage accounting rules.
- **Existing behavior preserved:** `openai_chunks`, `structured_chunks`, `Service.prepare`, `Service.run`, `StrataEngine.generate`, `StrataEngine.generate_batched` remain untouched.
- **Default-off proof:** `openai_ncmpl_chunks` is only invoked from `Handler._openai` inside `else:` of `if n_cmpl == 1:`.

### Hunk H — `terminal/serve/server.py:8624, 8702-8725` (`Handler._captured`, `Handler._openai`)
- **What:**
  - `Handler._captured` (`8624`): changed `item["choices"][0]["delta"]` to `(item.get("choices") or [{}])[0].get("delta") or {}` so API monitor capture does not raise `IndexError` on empty-choices usage frames (`stream_options: {"include_usage": true}`).
  - `Handler._openai` (`8702-8725`): validates `n_cmpl` / `n` (`parse_n_cmpl`), validates `seeds` (`parse_candidate_seeds`), rejects `use_mcp and n_cmpl > 1` with 400 (`ValueError`), branches `if n_cmpl == 1:` on the unchanged existing pipeline (applying `explicit_seeds[0]` only if `seeds` was explicitly supplied and `req.get("seed")` is `None`), else computes `cand_seeds` via `derive_candidate_seeds` and delegates to `openai_ncmpl_chunks`.
- **Existing behavior preserved:** All existing `/v1/chat/completions` features (`logprobs`, `logit_bias`, `response_format`, `tool_choice`, `strata_mcp`, `stream_options.include_usage`, timeouts, monitor capture, error handling) stay identical for `n_cmpl == 1`/omitted.
- **Default-off proof:** When `n_cmpl`, `n`, and `seeds` are absent (or `n_cmpl == 1` / `n == 1` without `seeds`), `parse_n_cmpl` returns `1`, `explicit_seeds` is `None`, the `if n_cmpl == 1:` branch executes the exact original lines (`run_with_mcp` -> `openai_chunks` -> `structured_chunks`) with an unmodified `req`.

### Hunk I — Tests (`terminal/serve/test_ncmpl.py`, `terminal/serve/test_effort_paths.py`)
- **What:** Added host-only unit/integration/E2E tests in `terminal/serve/test_ncmpl.py` and extended `terminal/serve/test_effort_paths.py` (`+2` assertions covering top-level `enable_thinking: False`).

---

## 2. Consumption-Site Trace (Default-Off Verification)

Every newly added field, helper, and state flag was traced across `terminal/serve/`:

1. **`req["n_cmpl"]` and OpenAI alias `req["n"]`**
   - `parse_n_cmpl` (`openai_api.py:182-195`) — returns `1` unless present and non-null.
   - `Handler._openai` (`server.py:8702`) — routes `n_cmpl == 1` to existing single-choice path; only `n_cmpl > 1` calls `openai_ncmpl_chunks`.
   - `_ncmpl_base_sampling` (`server.py:7274`) — explicitly strips `"n_cmpl"`, `"n"`, `"seeds"` before forwarding `cand_req` to `openai_chunks`.
   - No other production consumers exist.

2. **`req["seeds"]`**
   - `parse_candidate_seeds` (`openai_api.py:198-212`) — returns `None` unless present and non-null.
   - `Handler._openai` (`server.py:8703, 8711-8712, 8722`):
     - When `n_cmpl == 1` and `seeds` is omitted (`explicit_seeds is None`), `req` is untouched.
     - When `n_cmpl > 1`, `explicit_seeds` (or `derive_candidate_seeds(...)`) supplies per-candidate `"seed"` on each `cand_req` inside `openai_ncmpl_chunks`.
   - `_ncmpl_base_sampling` (`server.py:7274`) — strips `"seeds"`.
   - No other production consumers exist.

3. **`svc.max_n_cmpl` / config `max_n_cmpl` / `DEFAULT_MAX_N_CMPL`**
   - Initialized on `Service.__init__` (`server.py:4498`) to `4`, updated in `_main` (`server.py:10170-10173`).
   - Consumed solely by `Handler._openai` -> `parse_n_cmpl` (`server.py:8702`).
   - No other production consumers exist.

4. **`svc._fanout_tl` (`fifo_held`, `keep_emb`)**
   - Initialized on `Service.__init__` (`server.py:4499`).
   - Mutated solely inside `openai_ncmpl_chunks`'s `try/finally` (`server.py:7335, 7337, 7383-7384`), which only runs when `n_cmpl > 1`.
   - Read solely in `Service.end_engine_if_unchanged` (`server.py:5301`) and `Service._run` (`server.py:6284-6286`) under `getattr(..., False)`. Outside `openai_ncmpl_chunks`, both flags are always `False`.

5. **Top-level `req["enable_thinking"]`**
   - Read in `Service.with_shared` (`server.py:5407`) inside `req.get("enable_thinking") is None` (`api == "openai"`).
   - Read in `openai_to_messages` (`frontend.py:796-798`) inside `if top_et is not None and not top_et and "enable_thinking" not in ctk:`.
   - When absent or `None`, both consumers evaluate identically to `fork/fork-main`.

---

## 3. Conservative Decisions Made (With Reasons)

1. **Serialized serve-side admission for `n_cmpl > 1` (instead of concurrent `BGEN` threads or engine C++ edits):**
   - *Reason:* Constraints prohibit modifying `engine/`, and concurrent serve-side `BGEN` calls without engine changes suffer solo preemption (`stop_when=others`), Inkling per-slot `prompt_ckpt_prefix` misses across slots, and slot contention (detailed in [NOTE.md](NOTE.md)). Serialized `0 -> 1 -> ... -> N-1` ordering guarantees candidate `0` prefills once while candidates `1..N-1` reuse the cache.
2. **Reject `n_cmpl > 1` combined with `strata_mcp: true` (HTTP 400):**
   - *Reason:* MCP runs multi-round server-side tool execution against a single branching `messages` list per request and emits top-level `strata_mcp` web-app progress events; fanning out stateful multi-round tool execution per candidate is out of scope and non-standard. Rejecting at request validation preserves safety.
3. **Never combine `ckpt=0` with `pin=` inside `openai_ncmpl_chunks`:**
   - *Reason:* Reading `engine/src/program/generate.cpp:21190, 23318` showed `generate.cpp` ignores `pin=` whenever `ckpt=0` (`!req_ckpt`). Keeping default checkpointing allows candidate `0` to populate both `pin_at` and `turn_at` so candidates `1..N-1` reuse reliably.
4. **Do not emit `pin=` on `inkling` engines unless `engine.info["shared_prefix"] == "1"`:**
   - *Reason:* `terminal/tools/inkling_mock_engine.py:220` rejects `pin=` with `ERR unsupported key pin` when `shared_prefix` is not advertised; Inkling engines without `shared_prefix=1` still reuse via per-slot `prompt_ckpt_prefix`.
5. **Compute `usage.prompt_tokens_details.cached_tokens` from candidate `0` only:**
   - *Reason:* Candidate `0` reflects true pre-existing external prefix reuse from prior requests; summing internal cache hits across candidates `1..N-1` would exceed `usage.prompt_tokens`.

---

## 4. Validation Summary & Verbatim Evidence Paths

1. `evidence/pytest_ncmpl_and_effort.log` (`test_ncmpl.py`, `test_effort_paths.py`, `test_admit_order.py`, `test_abort_sync.py`, `test_first_chunk.py`, `test_inkling_reasoning_fields.py`, `test_frontend.py`):
   - Command:
     ```sh
     TMPHOME=$(mktemp -d) && env -u STRATA_API_KEY HOME="$TMPHOME" XDG_CONFIG_HOME="$TMPHOME/.config" PYTHONPATH=/home/soren/scratch/wt-ncmpl/terminal /home/soren/Strata/.venv/bin/python3 -m pytest terminal/serve/test_ncmpl.py terminal/serve/test_effort_paths.py terminal/serve/test_admit_order.py terminal/serve/test_abort_sync.py terminal/serve/test_first_chunk.py terminal/serve/test_inkling_reasoning_fields.py terminal/serve/test_frontend.py -v
     ```
   - Result: `84 passed, 128 subtests passed in 18.49s` (exit code `0`; zero skips, zero failures).
2. `evidence/pytest_openai_suite.log` (`test_structured.py`, `test_logprobs.py`, `test_inkling_serve_e2e.py`, `test_inkling_config_effort.py`, `test_inkling_prefix_chain.py`, `test_track5a_serve_fixes.py`, `test_server.py`):
   - Command:
     ```sh
     TMPHOME=$(mktemp -d) && env -u STRATA_API_KEY HOME="$TMPHOME" XDG_CONFIG_HOME="$TMPHOME/.config" PYTHONPATH=/home/soren/scratch/wt-ncmpl/terminal /home/soren/Strata/.venv/bin/python3 -m pytest terminal/serve/test_structured.py terminal/serve/test_logprobs.py terminal/serve/test_inkling_serve_e2e.py terminal/serve/test_inkling_config_effort.py terminal/serve/test_inkling_prefix_chain.py terminal/serve/test_track5a_serve_fixes.py terminal/serve/test_server.py -v
     ```
   - Result: `583 passed, 3 skipped, 753 subtests passed in 160.00s (0:02:40)` (exit code `0`; the 3 pre-existing skips in `test_structured.py` require optional `jsonschema` not installed in the host venv).
3. Untouched `engine/` check: `git diff --name-only fork/fork-main -- engine/` is empty.
4. Real GPU inference: not run (prohibited by task rules; host/mock engines only).
