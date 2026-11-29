# Request Pipeline & Thinking-Param Census (`fork/fork-main` @ `c0d54e3aa`)

This census documents the `/v1/chat/completions` request pipeline in the `terminal/serve/` layer (and its boundary with `engine/`), verified directly against the source at `fork/fork-main` (`c0d54e3aa`).

---

## 1. Request Pipeline: Route -> Sanitize -> Render -> Admit -> Engine IPC -> Response Assembly

### 1.1 HTTP Route Dispatch
- `terminal/serve/server.py:8049-8183` (`Handler.do_POST`):
  - `8050`: API key auth (`self._authorized()`).
  - `8052-8053`: Strips query string and trailing `/`; normalizes `/v1/v1/*` via `V1_V1_ALIASES`.
  - `8095-8110`: Inference admission reservation via `svc.reserve_inference()` (503 if draining, 429 if `admission_limit` reached).
  - `8111-8113`: Parses JSON request body into `req` (`dict`).
  - `8160-8169`: Validates model (`svc.check_model(req)`) and creates monitor record (`svc.begin_request(path, req)`).
  - `8181-8182`: Routes `/v1/chat/completions` to `Handler._openai(req)`.

### 1.2 Shared Defaults, Sanitization, and Validation
- `terminal/serve/server.py:8503-8555` (`Handler._openai`):
  - `8504`: `req = svc.with_shared(req, "openai")` (`server.py:5375-5406`):
    - `5383-5384`: Applies shared `max_tokens` when both `max_tokens` and `max_completion_tokens` are absent/falsy.
    - `5385-5394`: Merges shared `preserve_reasoning` / `preserve_thinking` / `clear_thinking` into `req["chat_template_kwargs"]` when absent from `req` and `req["chat_template_kwargs"]`.
    - `5395-5400`: Applies `effort = self.effort_default()` (`shared.get("reasoning_effort") or self.config_effort`) into `req["reasoning_effort"]` **only** if `req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and "enable_thinking" not in ctk and "reasoning_effort" not in ctk`.
  - `8505`: `bias_api.normalize(req.get("logit_bias"), ...)`
  - `8506`: `messages, tools, kw = openai_to_messages(req)` (`terminal/serve/frontend.py:754-801`).
  - `8507-8553`: Validates `messages` (`require_messages`), local images (`_no_local_images`), `tool_choice` (`tool_choice_of`, `svc.force_text`), `response_format` (`prepare_format`), `svc.load()`, token limits (`token_limit`), split/batch-slot restrictions (`refuse_for_split`, `top_logprobs`, `allowed_ids`), `bias_api.validate_request`, MCP opt-in (`strata_mcp`), `svc.reasoning_budget(req)`, `stop_strings(req)`, and sampling types (`check_request_sampling(req)` in `server_parts/http_api.py:594-627`).
- **Note on "sanitization"**: Neither `Handler._openai` nor `openai_to_messages` runs a strip-unknown-keys pass that deletes arbitrary fields from `req`. Instead, `req` itself is passed downstream as the `sampling` dict (`Service.run` -> `StrataEngine.sampling_keys`), while `openai_to_messages(req)` **extracts only named keys** into `(messages, tools, kw)` for template rendering and thinking-mode detection (`kw`). Any field not read by `openai_to_messages` never enters `kw` and therefore never reaches `ChatTemplate.render` or `thinking` computation.

### 1.3 Prompt Rendering & Prefix Reuse Resolution
- `terminal/serve/server.py:8556`: `ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)`
- `terminal/serve/server.py:5776-6003` (`Service.prepare` -> `_prepare_inner`):
  - `5815`: `ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)` (`5688-5702`), which calls `self.render_prompt(marked, marked_tools, kwargs)` (`5656-5686`) -> `self.template.render(...)` (`frontend.py:71-93`).
  - `5816-5817`: Appends `force` token ids when `force and (kwargs.get("enable_thinking", True) is False or self.inkling)`.
  - `5820-5969`: Handles multimodal image validation/encoding, context-room checks (`room = ctx - CTX_SLACK - len(ids)`), and writes combined vision embeddings file (`self.embeddings.path`, `self.embeddings.keys`).
  - `5970-5997`: Prefix reuse setup:
    - `5972-5982`: Opt-in Inkling auto-prefix (`STRATA_INKLING_SHARED_PREFIX=1` and `engine.info["shared_prefix"] == "1"`).
    - `5983-5997`: Calls `self.resolve_prefix(...)` (`6007-6080`) on `req["strata_prefix"]`, converting `{"messages": K}` / `{"message": I, "chars": N}` (using `PREFIX_END = "\u0001strata-prefix-end\u0001"` at `6005` and LCP against `ids`) / `{"tokens": N}` into `{"tokens": N}` (or `{}` when unusable: `n < 1 or n >= len(ids) - 1`).
  - `5998-6003`: Computes boolean `thinking`:
    - Inkling (`5998-6002`): `level > 0.0 and not force` from `inkling_dialect.effort_of(kwargs)`.
    - Other families (`6003`): `kwargs.get("enable_thinking", True) is not False`.

### 1.4 Queueing, Slot Admission, and Engine IPC
- `terminal/serve/server.py:6143-6942` (`Service.run` -> `Service._run`):
  - `6152-6160`: Per-key concurrency gating (`self.key_limits`).
  - `6176-6188`: Resolves sampling defaults precedence: `model_card_sampling` < `self.sampling_defaults` < `self.shared` < non-None `sampling` (request fields).
  - `6192-6213`: Resolves `reasoning_budget` and `answer_room` thinking reserve.
  - `6275-6284, 6855-6856`: Consumes `self.embeddings.path` (`Path(emb).unlink` in `finally`).
  - `6327-6350`: Concurrency serialization:
    - Non-batched (`not par`, `batch == 0`): acquires `self.fifo` (yielding `"ping"` keep-alives every `QUEUE_BEAT_S`).
    - Batched (`par`, `batch > 0`): skips `self.fifo` and delegates concurrency/admission to `StrataEngine.generate_batched`.
  - `6419-6420`: Invokes `self.engine.generate(prompt, max_new - n, pass_sampling, cancel, ...)`.
- `terminal/serve/server.py:1423-1525` (`StrataEngine.sampling_keys`):
  - Serializes `temperature=`, `top_p=`, `top_k=`, `min_p=`, `penalty_*=`, `seed=` (only when `isinstance(seed, int) and seed > 0`), `pin=` (from `sampling["strata_prefix"]["tokens"]`), `ckpt=0` (when `strata_checkpoint is False` or `KEEP_CKPT_KEY`), `hold=`, `logprobs=`, `allowed=`, `cvec=`, `logit_bias=`.
- `terminal/serve/server.py:2776-2943` (`StrataEngine.generate` solo path):
  - `2784-2786`: Delegates to `generate_batched` when `batch > 0`.
  - `2798-2807`: Writes `GEN <max_new> <keys> <ids>` (or `GENI ...`).
  - `2833-2905`: Reads `PP`, `RESUME`, `T` (+ `LP`), `DONE`, `ERR` lines from `self.lines`.
- `terminal/serve/server.py:2141-2639` (`StrataEngine.generate_batched` batch path):
  - `1900-1971` (`_take_control`) & `2028-2038` (`_admit_next`): Serializes prompt reads/admissions on `self.ctl`, optionally ordering new requests short-first (`ADMIT_SHORT_FIRST`).
  - `2212-2219`: Uses solo `GEN` if `alone` (no slots busy, `waiting == 0`, `_preparing == 0`); if another waiter arrives during solo `GEN`, `stop_when=others` (`2246-2248`) stops solo `GEN` and promotes it into a batch slot.
  - `2712-2759` (`pick_slot`): Picks the free slot whose `self.slot_held[b]` / `self.slot_prompt[b]` shares the longest prefix with `prompt` (`_slot_prefix` at `2662-2702`), else an empty/LRU slot.
  - `2373-2385`: Sends `BGEN <slot> <max_new> <leg_keys> <ids>`, waits for `DONE` + `BADM <slot> <cont>`, releases `self.ctl`, and reads `BT <slot> <tok>` / `BDONE <slot> ...` from `self.slot_q[slot]`.
- **Where prefix reuse decides prefill vs reuse in engine C++ (read-only verification)**:
  - `engine/src/program/generate.cpp:20687-20783, 21185-21215, 23271-23328`: Checks live session, `checks` (including `turn_at` at last `turn_token` and pinned `pin_at` from `pin=N`), idle `bs[b]` slots, and parked conversations. Note: `generate.cpp:23318` ignores `pin=N` if `ckpt=0` (`!req_ckpt`) and `23321` requires `1 <= req_pin < len(ids) - 1`. `pin_sibling` (`21189`) avoids parking sibling branches when resuming at a pinned prefix.
  - `engine/src/inkling2/ink_serve.h:735-795, 1349-1362`: Matches per-slot `cached_prefix`, per-slot `prompt_ckpt_prefix` (saved at `prompt_len - 1`), and `shared_prefix` (only when `shared_prefix=1` and `pin=N`). Without `shared_prefix=1`, `prompt_ckpt_prefix` is slot-local (`reqs[s]`).

### 1.5 Response Assembly
- `terminal/serve/server.py:7085-7193` (`openai_chunks`):
  - Converts `svc.run` events into OpenAI SSE chunk dicts with `"choices": [{"index": 0, "delta": ..., "finish_reason": ...}]`.
  - Attaches `"usage"` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`) on the final chunk (`7167-7174`).
- `terminal/serve/server.py:7195-7240` (`structured_chunks`):
  - Buffers chunks when a JSON `validator` is active, calls `openai_collect(buffered)` (`7219`), validates JSON, realigns logprobs (`_structured_logprobs`), and yields role + validated content + closing chunk.
- `terminal/serve/server_parts/openai_api.py:163-210` (`openai_collect`):
  - Collects stream chunks into a single `chat.completion` object with `choices` and `usage`.
- `terminal/serve/server.py:8563-8587` (`Handler._openai`):
  - Wraps stream in `self._capture(chunks, "openai")` (`8464-8501`).
  - Non-stream (`8564-8565`): `return self._json(200, openai_collect(chunks))`.
  - Stream (`8566-8587`): writes SSE `data:` frames (splitting `usage` into a final `choices: []` chunk when `stream_options.include_usage` is true) and terminates with `data: [DONE]`.

---

## 2. Thinking-Param Census (Before Changes)

| Route | Parameter / Spelling | Where Read | Where Dropped / Overwritten (Before Fix) | Effective Result |
| --- | --- | --- | --- | --- |
| `/v1/chat/completions` | `chat_template_kwargs: {"enable_thinking": false}` | `server.py:5397-5399` (`with_shared`), `frontend.py:793-798` (`openai_to_messages`) | Not dropped | Sets `kwargs["enable_thinking"] = False`; `with_shared` skips injecting default `reasoning_effort` |
| `/v1/chat/completions` | `enable_thinking: false` (top-level) | **Nowhere** | Ignored by `with_shared` (`server.py:5398-5399` only checked `"enable_thinking" not in ctk`); never extracted in `openai_to_messages` (`frontend.py:784-801`) | Thinking stays **ON** (default `xhigh`/card or `config_effort`), consuming `max_tokens` in `reasoning_tokens` |
| `/v1/chat/completions` | `reasoning_effort`: `"none"`, `"off"`, `"minimal"`, `"disabled"`, `"false"`, `False` | `server.py:5398`, `frontend.py:787-789`, `effort_kwargs` (`261-278`) | Not dropped (`hy4_dialect` clamps `"minimal"` -> `"high"` per `hy4_dialect.py:165`) | Sets `enable_thinking=False` (or `reasoning_effort="none"` on Inkling) |
| `/v1/chat/completions` | `reasoning: {"effort": ...}` | `server.py:5398`, `frontend.py:786-789` | Not dropped | Same as `reasoning_effort` when `reasoning_effort` is absent/empty |
| `/v1/chat/completions` | `chat_template_kwargs: {"reasoning_effort": ..., "thinking_mode": ...}` | `server.py:5399` (`reasoning_effort` only), `frontend.py:799-800` | Ignored if `"enable_thinking"` already in `kwargs` | Calls `effort_kwargs(v)` |
| `/v1/chat/completions` | `preserve_thinking`, `preserve_reasoning`, `clear_thinking` (top-level or `chat_template_kwargs`) | `server.py:5385-5394`, `frontend.py:197-218` | Not dropped | Controls assistant turn `<think>` history preservation |
| `/v1/messages` | `thinking: {"type": "disabled"}`, `output_config: {"effort": ...}` | `server.py:5401-5405`, `frontend.py:991-1013` | N/A (Anthropic schema) | Disables thinking / maps effort |
| `/v1/responses` | `reasoning: {"effort": ...}` | `responses.py:692-702` | N/A (Responses schema) | Maps effort via `effort_kwargs` |

### Intentional-Routing Check for Top-Level `enable_thinking`
A repository-wide search across `terminal/serve/` and `docs/` confirmed that top-level `enable_thinking` is **not** intentionally routed to any alternate handler, warning, or feature:
- All production code consumers (`server.py:5676, 5816, 6003, 6041`, `hy4_dialect.py:191`, `inkling_dialect.py:442`) read `kwargs.get("enable_thinking")` produced by `openai_to_messages` / `anthropic_to_messages` / `responses.template_kwargs`.
- `test_inkling_reasoning_fields.py:90` carried only a descriptive parenthetical comment noting the omission (`# a top-level enable_thinking is not read, as for every family: chat_template_kwargs is the place`) without testing or requiring rejection.
- By contrast, `preserve_reasoning_kwargs` (`frontend.py:197-218`) already accepts both top-level and `chat_template_kwargs` forms.

Therefore, aliasing top-level `enable_thinking` in `Service.with_shared(..., "openai")` and `openai_to_messages` to match `chat_template_kwargs.enable_thinking` is safe, preserves all existing behavior when absent, and fixes the live probe failure where top-level `enable_thinking: false` left thinking enabled.
