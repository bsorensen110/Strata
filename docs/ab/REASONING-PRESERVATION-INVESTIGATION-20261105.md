# Multi-turn reasoning preservation investigation

## Summary

Scratch implementation on branch `fix/preserve-reasoning` in `/home/soren/.hermes/cache/scratch/strata-preserve-reasoning`. Production remains untouched and active. PR #5218's detector was not used.

## Findings

- `preserve_reasoning` had no actual request plumbing through the serve frontend. OpenAI and Anthropic request converters did not pass this option consistently; `/v1/responses` had a distinct kwargs path; shared chat defaults also had no preservation handling.
- The Qwen3.8-Flash-Next pack template preserves prior assistant reasoning by default when `reasoning_content` is non-empty. `ChatTemplate._detect_caps()` previously inferred support from only one default render, and serve API converters dropped/directly overwrote aliases inconsistently. The scratch implementation now probes explicit on/off behavior and normalizes `preserve_reasoning`, `preserve_thinking`, and inverse `clear_thinking`.
- Confirmed with a tight failing test against the served IQ3_S tokenizer template: an empty historical reasoning value renders `assistant\n<think>\n\n</think>\n\nfirst answer`. This produces an empty reasoning block in history. A truthy `reasoning_content` guard was applied to both the scratch serve fallback and a fixture copy of the served IQ3_S template. The fixture copy hash after fix is `997bc806bfb52e6ecbfde9bd52d38291f0713493e94828125914d57c41520f9b`; installed template remains unchanged at `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`.
- Active loader selects the configured tokenizer directory's `chat_template.jinja` when present. The focused regression test uses the scratch fixture copied byte-for-byte from the installed IQ3_S template before applying the guard; this exercises the exact deployed template shape.
- Earlier user-specified `live_agentic_ab.py` trial is not a valid quality A/B: it was a synthetic two-turn/no-real-tools run and produced incomplete outputs. A new 12-request, 3-fixture controlled quality study was attempted with identical user prompts, fixed transcript/tool results, temperature 0, reasoning enabled, two matched pairs per fixture, and captured (not executed) tool calls. The first 8 requests returned coherent, rubric-relevant answers, but later requests stalled during a production server/GPU outage; two requests appended duplicate/empty rows during an accidental retry, leaving the raw JSONL invalid for totals. Do not score that run as a completed A/B; production readiness needs to be recovered and the run should be repeated from a clean output file, with a response deadline and append validation.
- Current captured Codex Responses conversion preserves prior reasoning items when text or Strata's own encoded content is available. Some upstream clients' opaque encrypted reasoning remains unavailable by design.
- Context7 confirms Transformers serving expects prior assistant `reasoning_content` on future turns and llama.cpp's preserve option is a template-level preservation setting. This is distinct from `enable_thinking` (whether to generate reasoning now).

## Scratch changes & committed fixes

- `serve/frontend.py`: normalize preservation aliases; support `clear_thinking`; probe capability explicitly on/off; default preservation to true only for templates that prove support; preserve request flags for OpenAI and Anthropic converters.
- `serve/responses.py`: forward shared and request-level preservation settings to the template, with request settings dominant.
- `serve/server.py`: validate/propagate shared preservation defaults, respecting request overrides; merge `svc.shared` in `_responses_prepare`.
- `serve/chat_template.jinja`:
  1. Guard historical `<think>` emission on truthy `reasoning_content` (`if reasoning_content and (...)`) so prior assistant turns without reasoning never emit empty `<think>\n\n</think>\n\n` blocks.
  2. Drop the custom `"Reasoning effort is set to xhigh. Please think carefully..."` system prompt injection so default/`high`/`xhigh` match `llama.cpp`, `vLLM`, `SGLang`, and official Qwen3.5 templates while retaining `enable_thinking=true` by default and keeping the opt-in `low` effort brevity hint.
- `serve/chat_golden.json`, `serve/test_effort_paths.py`, `serve/test_server.py`, `serve/test_preserve_reasoning.py`: updated golden prompt vectors and unit tests for both fixes.

## Verification

- Focused + server + tokenizer tests:
  - `serve.test_preserve_reasoning`, `serve.test_effort_paths`, `serve.test_server.EffortAtTheEnd`, `serve.test_server.ConfigReasoningEffort`, `serve.test_server.LiteralThinkTags`, `serve.test_frontend`, `serve.test_responses`, `serve.test_reasoning_loop_recovery`: 132 tests ran, 0 failures (1 skipped).
  - `tools.test_strata_tokenizer`: 18/18 passed (including `Prompts.test_chat_golden` and `Prompts.test_conversations` against `ggml-vocab-qwen35.gguf`).
  - Full `serve.test_server`: 360/360 passed (`OK`, 104.8s).
- Pushed commits to `fork` (`https://github.com/bsorensen110/Strata.git`):
  - `fix/preserve-reasoning`: `deee4ffd7` (`serve: preserve multi-turn reasoning by default and skip empty historical think blocks`) and `af91fa415` (`serve: drop custom xhigh system prompt injection from Qwen chat template`).
  - `perf/dflash2-on-main`: cherry-picked as `a44dd27fa` and `370cdfdbd`.
- Production `strata.service` remains stopped (`inactive`) as requested.

## Remaining gates

1. Quality improvement remains unproven. Create a repeated fixed-fixture agentic study with rubric-scored carryover, action choice, and hallucination criteria; keep tool responses deterministic and never execute generated tool calls. Match cache state and prompts, measure same-arm variability, and separate quality from latency/cache reuse.
2. Do not install this scratch change yet. Production uses the packaged Python runtime plus the tokenizer-pack Jinja. A safe rollout needs a complete tested package/template overlay, verified backup/rollback, and user-authorized production window.
3. Re-run the full suite after any package-template or code integration change and report the existing keepawake baseline failure separately.
