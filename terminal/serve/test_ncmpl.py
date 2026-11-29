"""serve/test_ncmpl.py - host-only tests for n_cmpl multi-candidate sampling & top-level enable_thinking.

Run from the repo root (or with PYTHONPATH=<repo>/terminal):
    python3 -m pytest terminal/serve/test_ncmpl.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import (  # noqa: E402
    IM_END,
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    _main,
    openai_collect,
    openai_ncmpl_chunks,
    serve,
)
from serve.server_parts.openai_api import (  # noqa: E402
    DEFAULT_MAX_N_CMPL,
    derive_candidate_seeds,
    parse_candidate_seeds,
    parse_n_cmpl,
)


class ScriptedEngine:
    """In-memory engine stub returning pre-configured scripts, tracking prompts/samplings/order."""

    def __init__(self, tokenizer, scripts: list[dict], *, max_context: int = 8192, reused_seq: list[int] | None = None,
                 batch: int = 0):
        self.tok = tokenizer
        self.scripts = list(scripts)
        self.max_context = max_context
        self.reused_seq = list(reused_seq) if reused_seq is not None else [0] * len(scripts)
        self.batch = batch
        self.info: dict = {}
        self.calls: list[dict] = []
        self.turns = 0
        self.last: dict | None = None
        self.last_prompt: list[int] = []
        self.reused = 0
        self.lock = threading.Lock()
        self.ended = False

    def ping(self) -> bool:
        return not self.ended

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self.lock:
            idx = min(self.turns, len(self.scripts) - 1)
            spec = self.scripts[idx]
            reused = self.reused_seq[min(self.turns, len(self.reused_seq) - 1)]
            call_num = self.turns
            self.turns += 1
            self.last_prompt = list(ids)
            self.reused = reused
            self.calls.append({
                "call_num": call_num,
                "ids": list(ids),
                "max_new": max_new,
                "sampling": dict(sampling or {}),
                "reused": reused,
                "embeddings": embeddings,
                "emb_path": getattr(self, "_active_emb_path", None),
            })
        text = spec["text"]
        end_toks = [] if spec.get("omit_im_end") else self.tok.encode(IM_END, parse_special=True)
        out_ids = self.tok.encode(text, parse_special=True) + end_toks
        delay = float(spec.get("delay_s") or 0.0)
        emitted = 0
        try:
            for tok in out_ids[:max_new]:
                if cancel.is_set():
                    break
                if delay:
                    time.sleep(delay)
                emitted += 1
                yield tok
        finally:
            finish = "cancel" if cancel.is_set() else ("length" if emitted < len(out_ids) or spec.get("omit_im_end") else "stop")
            self.last = {
                "finish": finish,
                "reused": reused,
                "prompt_tokens": len(ids),
                "generated": emitted,
                "prompt_ms": 1.0,
                "decode_ms": 1.0,
                "prompt_read": max(0, len(ids) - reused),
            }


FAKE_PREFIX_ENGINE = r'''#!/usr/bin/env python3
import json
import os
import random
import sys

END_ID = int(os.environ.get("FAKE_IM_END", "256"))
INFO_STR = os.environ.get("FAKE_INFO", "")
BATCH = int(os.environ.get("FAKE_BATCH", "0"))
LOG_PATH = os.environ["FAKE_LOG"]
SEED_ZERO_CLONES = os.environ.get("FAKE_SEED_ZERO_CLONES", "1") == "1"

cache_ids = []
pin_ids = []

def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

def log_event(obj):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")

def sample_tokens(ids, n_max, kvs):
    temp = float(kvs.get("temperature", "0") or 0)
    seed_raw = int(kvs["seed"]) if "seed" in kvs else 0
    if SEED_ZERO_CLONES and seed_raw == 0:
        seed_raw = 20261121
    if temp <= 0.0:
        words = f"greedy[{len(ids)}]"
    else:
        rng = random.Random((seed_raw << 16) ^ int(temp * 1000))
        vocab = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
        picks = [rng.choice(vocab) for _ in range(4)]
        words = f"s{seed_raw}-" + "-".join(picks)
    toks = list(words.encode("utf-8"))[:max(1, n_max - 1)]
    return toks + ([END_ID] if len(toks) < n_max else [])

def compute_reuse(ids, kvs, mode):
    global cache_ids, pin_ids
    r_main = lcp(cache_ids, ids)
    r_pin = lcp(pin_ids, ids)
    reused = max(r_main, r_pin)
    if reused >= len(ids) and len(ids) > 1:
        reused = len(ids) - 1
    log_event({"mode": mode, "len_ids": len(ids), "reused": reused,
               "prompt_read": len(ids) - reused, "kvs": dict(kvs)})
    if "pin" in kvs and int(kvs["pin"]) > 0 and kvs.get("ckpt") != "0":
        pn = min(len(ids), int(kvs["pin"]))
        pin_ids = list(ids[:pn])
    cache_ids = list(ids)
    return reused

caps = ["READY", "8192", "stop", "resume"]
if BATCH > 0:
    caps.append(f"batch={BATCH}")
print(" ".join(caps), flush=True)
if INFO_STR:
    print(INFO_STR, flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "PING":
        print("PONG", flush=True)
    elif cmd == "QUIT":
        break
    elif cmd == "STOP":
        pass
    elif cmd == "GEN":
        n_max = int(parts[1])
        kvs = dict(p.split("=", 1) for p in parts[2:-1] if "=" in p)
        ids = [int(x) for x in parts[-1].split(",") if x]
        reused = compute_reuse(ids, kvs, "GEN")
        prompt_read = max(0, len(ids) - reused)
        print(f"RESUME {reused}", flush=True)
        print(f"PP {prompt_read} {len(ids)} 1.0", flush=True)
        print(f"PP {len(ids)} {len(ids)} 1.0", flush=True)
        toks = sample_tokens(ids, n_max, kvs)
        for t in toks:
            print(f"T {t}", flush=True)
        finish = "stop" if toks and toks[-1] == END_ID else "length"
        print(f"DONE {len(toks)} {len(ids)} 1.0 1.0 {finish} 0 0 {reused} 0 0 0 0 0.0 {prompt_read}", flush=True)
    elif cmd == "BGEN":
        slot = int(parts[1])
        n_max = int(parts[2])
        kvs = dict(p.split("=", 1) for p in parts[3:-1] if "=" in p)
        ids = [int(x) for x in parts[-1].split(",") if x]
        reused = compute_reuse(ids, kvs, f"BGEN:{slot}")
        prompt_read = max(0, len(ids) - reused)
        print(f"RESUME {reused}", flush=True)
        print(f"PP {prompt_read} {len(ids)} 1.0", flush=True)
        print(f"PP {len(ids)} {len(ids)} 1.0", flush=True)
        toks = sample_tokens(ids, n_max, kvs)
        print(f"T {toks[0]}", flush=True)
        print(f"DONE 1 {len(ids)} 1.0 1.0 stop 0 0 {reused} 0 0 0 0 0.0 {prompt_read}", flush=True)
        print(f"BADM {slot} 1", flush=True)
        for t in toks[1:]:
            print(f"BT {slot} {t}", flush=True)
        finish = "stop" if toks and toks[-1] == END_ID else "length"
        print(f"BDONE {slot} {len(toks)} {finish} 1.0", flush=True)
'''


def _post_json(base: str, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read().decode())


def _post_sse(base: str, path: str, body: dict) -> tuple[int, list]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    events: list = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode().rstrip("\r\n")
            if not line or line.startswith(":"):
                continue
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    events.append("[DONE]")
                else:
                    events.append(json.loads(payload))
    return status, events


def _make_fake_subprocess_service(tmp: Path, *, batch: int = 0, info: str = "") -> tuple[Service, StrataEngine, Path]:
    script_path = tmp / "fake_prefix_engine.py"
    wrapper_path = tmp / "fake_prefix_engine.sh"
    log_path = tmp / "engine_events.jsonl"
    script_path.write_text(FAKE_PREFIX_ENGINE, encoding="utf-8")
    wrapper_path.write_text(f"#!/bin/sh\nexec {sys.executable!r} -u {str(script_path)!r} \"$@\"\n", encoding="utf-8")
    os.chmod(wrapper_path, 0o755)
    tok = ByteTokenizer()
    im_end = tok.encode(IM_END, parse_special=True)[0]
    env = {
        **os.environ,
        "FAKE_LOG": str(log_path),
        "FAKE_IM_END": str(im_end),
        "FAKE_BATCH": str(batch),
        "FAKE_INFO": info,
    }
    eng = StrataEngine(
        str(wrapper_path),
        ["--max-context", "8192"],
        cwd=str(tmp),
        env=env,
    )
    svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
    return svc, eng, log_path


class TestValidationAndConfig(unittest.TestCase):
    def test_parse_n_cmpl_rules(self):
        self.assertEqual(parse_n_cmpl({}), 1)
        self.assertEqual(parse_n_cmpl({"n_cmpl": None, "n": None}), 1)
        self.assertEqual(parse_n_cmpl({"n_cmpl": 3}), 3)
        self.assertEqual(parse_n_cmpl({"n": 2}), 2)
        self.assertEqual(parse_n_cmpl({"n_cmpl": 2, "n": 2}), 2)
        self.assertEqual(parse_n_cmpl({"n_cmpl": 4}, DEFAULT_MAX_N_CMPL), 4)
        for bad in (
            {"n_cmpl": 0},
            {"n_cmpl": -1},
            {"n_cmpl": True},
            {"n_cmpl": False},
            {"n_cmpl": "2"},
            {"n_cmpl": 1.5},
            {"n": 0},
            {"n": True},
            {"n_cmpl": 2, "n": 3},
            {"n_cmpl": 5},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_n_cmpl(bad, DEFAULT_MAX_N_CMPL)
        with self.assertRaises(ValueError):
            parse_n_cmpl({"n_cmpl": 3}, max_n_cmpl=2)

    def test_parse_and_derive_seeds(self):
        self.assertIsNone(parse_candidate_seeds({}, 3))
        self.assertIsNone(parse_candidate_seeds({"seeds": None}, 3))
        self.assertEqual(parse_candidate_seeds({"seeds": [10, 20, 30]}, 3), [10, 20, 30])
        for bad in (
            {"seeds": "10,20"},
            {"seeds": [10]},
            {"seeds": [0, 1]},
            {"seeds": [-1, 2]},
            {"seeds": [True, 2]},
            {"seeds": [1 << 64, 2]},
            {"seeds": ["1", "2"]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_candidate_seeds(bad, 2)

        d1 = derive_candidate_seeds(4, base_seed=42)
        d2 = derive_candidate_seeds(4, base_seed=42)
        self.assertEqual(d1, d2)
        self.assertEqual(d1[0], 42)
        self.assertEqual(len(set(d1)), 4)
        self.assertTrue(all(isinstance(s, int) and s > 0 for s in d1))

        d_rand = derive_candidate_seeds(4, base_seed=None)
        self.assertEqual(len(d_rand), 4)
        self.assertEqual(len(set(d_rand)), 4)
        self.assertTrue(all(isinstance(s, int) and s > 0 for s in d_rand))

    def test_http_validation_400_and_custom_cap(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "<think>\n\n</think>\n\nok", max_context=8192)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        svc.max_n_cmpl = 2
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for bad in (
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 0},
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": True},
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 2, "n": 3},
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 3},
                {"messages": [{"role": "user", "content": "hi"}], "n": 3},
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 2, "seeds": [1]},
                {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 2, "seeds": [0, 2]},
            ):
                code, err = _post_json(base, "/v1/chat/completions", bad)
                self.assertEqual(code, 400, (bad, err))
                self.assertEqual(err["error"]["type"], "invalid_request_error")
            code, ok = _post_json(base, "/v1/chat/completions",
                                  {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 2})
            self.assertEqual(code, 200, ok)
            self.assertEqual(len(ok["choices"]), 2)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_mcp_rejected_for_ncmpl_gt_1(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "<think>\n\n</think>\n\nok", max_context=8192)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)

        class _FakeMcp:
            def wait(self, timeout):
                pass

            def template_tools(self, exclude=()):
                return [{"name": "t1", "description": "d", "parameters": {"type": "object"}}]

        svc.mcp = _FakeMcp()
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "strata_mcp": True,
                    "n_cmpl": 2,
                }).encode(),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{httpd.server_address[1]}"},
            )
            try:
                urllib.request.urlopen(req, timeout=10)
                self.fail("expected 400")
            except urllib.error.HTTPError as e:
                with e:
                    self.assertEqual(e.code, 400)
                    err = json.loads(e.read().decode())
                    self.assertIn("n_cmpl > 1 with MCP", err["error"]["message"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_main_max_n_cmpl_config_validation_and_application(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for bad_val in (0, -2, True, "3"):
                cfg_path = td_path / f"bad_{type(bad_val).__name__}.json"
                cfg_path.write_text(json.dumps({"max_n_cmpl": bad_val}), encoding="utf-8")
                with self.subTest(bad_val=bad_val):
                    with mock.patch.object(sys, "argv", ["server.py", "--engine", "mock", "--config", str(cfg_path)]), \
                            self.assertRaises(SystemExit) as cm:
                        _main()
                    self.assertIn("max_n_cmpl", str(cm.exception))

            cfg_ok = td_path / "good.json"
            cfg_ok.write_text(json.dumps({"max_n_cmpl": 2}), encoding="utf-8")
            captured_svc = []

            class _StopLoop(BaseException):
                pass

            class _FakeHTTPD:
                server_address = ("127.0.0.1", 0)

                def shutdown(self):
                    pass

            def fake_serve(svc, host=None, port=None):
                captured_svc.append(svc)
                return _FakeHTTPD()

            with mock.patch.object(sys, "argv", ["server.py", "--engine", "mock", "--port", "0", "--config", str(cfg_ok)]), \
                    mock.patch("serve.server.serve", side_effect=fake_serve), \
                    mock.patch("serve.server.time.sleep", side_effect=_StopLoop()):
                try:
                    _main()
                except _StopLoop:
                    pass
            self.assertEqual(len(captured_svc), 1)
            self.assertEqual(captured_svc[0].max_n_cmpl, 2)


class TestBitIdenticalSingleCandidate(unittest.TestCase):
    def _post_raw(self, base: str, body: dict) -> bytes:
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()

    def test_ncmpl_omitted_vs_1_vs_n1_bit_identical(self):
        tok = ByteTokenizer()
        for stream in (False, True):
            eng = ScriptedEngine(tok, [{"text": "<think>\nplan\n</think>\n\nanswer"}], reused_seq=[12])
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                fixed_uuid = type("_U", (), {"hex": "abcdef0123456789abcdef0123456789"})()
                raws = []
                for extra in ({}, {"n_cmpl": 1}, {"n": 1}):
                    body = {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": stream,
                        **({"stream_options": {"include_usage": True}} if stream else {}),
                        **extra,
                    }
                    with mock.patch("serve.server.uuid.uuid4", return_value=fixed_uuid), \
                            mock.patch("serve.server.time.time", return_value=1700000000.0):
                        raws.append(self._post_raw(base, body))
                self.assertEqual(raws[0], raws[1], f"stream={stream}: omitted != n_cmpl=1")
                self.assertEqual(raws[0], raws[2], f"stream={stream}: omitted != n=1")
            finally:
                httpd.shutdown()
                httpd.server_close()

        eng = ScriptedEngine(tok, [{"text": "<think>\n\n</think>\n\nok"}])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with mock.patch("serve.server.openai_ncmpl_chunks", side_effect=AssertionError("must not run for n_cmpl=1")):
                code, res = _post_json(base, "/v1/chat/completions",
                                       {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 1})
            self.assertEqual(code, 200)
            self.assertEqual(len(res["choices"]), 1)
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestSamplingIndependenceAndPrefixReuse(unittest.TestCase):
    def test_seeds_and_temperature_distinct_outputs_and_reused_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            svc, eng, log_path = _make_fake_subprocess_service(Path(td), batch=0)
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                long_user = "Shared system context for multi-candidate sampling " * 6
                code, res = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": long_user}],
                    "enable_thinking": False,
                    "temperature": 0.8,
                    "n_cmpl": 3,
                    "seeds": [101, 202, 303],
                    "max_tokens": 32,
                })
                self.assertEqual(code, 200, res)
                self.assertEqual(len(res["choices"]), 3)
                contents = [c["message"]["content"] for c in res["choices"]]
                self.assertEqual([c["index"] for c in res["choices"]], [0, 1, 2])
                self.assertEqual(len(set(contents)), 3, f"expected 3 distinct candidates, got {contents}")
                self.assertIn("s101-", contents[0])
                self.assertIn("s202-", contents[1])
                self.assertIn("s303-", contents[2])

                events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
                self.assertEqual(len(events), 3)
                # Candidate 0 enters first, cold prefill with pin=len(ids)-2; candidates 1..2 hit cache
                self.assertEqual(events[0]["reused"], 0)
                self.assertEqual(int(events[0]["kvs"]["seed"]), 101)
                expected_pin = events[0]["len_ids"] - 2
                self.assertEqual(int(events[0]["kvs"]["pin"]), expected_pin)
                self.assertNotIn("ckpt", events[0]["kvs"])
                for idx in (1, 2):
                    self.assertGreaterEqual(events[idx]["reused"], expected_pin)
                    self.assertLessEqual(events[idx]["prompt_read"], 2)
                    self.assertEqual(int(events[idx]["kvs"]["seed"]), [101, 202, 303][idx])
                    self.assertNotIn("ckpt", events[idx]["kvs"])

                # Same fixed seeds again produce identical per-index candidates
                code2, res2 = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": long_user}],
                    "enable_thinking": False,
                    "temperature": 0.8,
                    "n_cmpl": 3,
                    "seeds": [101, 202, 303],
                    "max_tokens": 32,
                })
                self.assertEqual(code2, 200)
                self.assertEqual([c["message"]["content"] for c in res2["choices"]], contents)
            finally:
                eng.close()
                httpd.shutdown()
                httpd.server_close()

    def test_single_base_seed_and_omitted_seed_avoid_clones(self):
        with tempfile.TemporaryDirectory() as td:
            svc, eng, log_path = _make_fake_subprocess_service(Path(td), batch=0)
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                code, res_seeded = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "pick distinct options " * 5}],
                    "enable_thinking": False,
                    "temperature": 0.8,
                    "n": 3,
                    "seed": 42,
                    "max_tokens": 32,
                })
                self.assertEqual(code, 200, res_seeded)
                contents1 = [c["message"]["content"] for c in res_seeded["choices"]]
                self.assertEqual(len(set(contents1)), 3, contents1)
                self.assertIn("s42-", contents1[0])

                log_path.write_text("", encoding="utf-8")
                code2, res_unseeded = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "pick distinct options without seed " * 5}],
                    "enable_thinking": False,
                    "temperature": 0.8,
                    "n_cmpl": 3,
                    "max_tokens": 32,
                })
                self.assertEqual(code2, 200, res_unseeded)
                contents2 = [c["message"]["content"] for c in res_unseeded["choices"]]
                self.assertEqual(len(set(contents2)), 3, contents2)
                events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
                seeds_sent = [int(ev["kvs"].get("seed", 0)) for ev in events]
                self.assertTrue(all(s > 0 for s in seeds_sent), seeds_sent)
                self.assertEqual(len(set(seeds_sent)), 3, seeds_sent)
            finally:
                eng.close()
                httpd.shutdown()
                httpd.server_close()

    def test_batched_mode_serializes_candidates_with_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            svc, eng, log_path = _make_fake_subprocess_service(Path(td), batch=4)
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                code, res = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "batched prompt cache reuse " * 6}],
                    "enable_thinking": False,
                    "temperature": 0.7,
                    "n_cmpl": 3,
                    "seeds": [11, 22, 33],
                    "max_tokens": 32,
                })
                self.assertEqual(code, 200, res)
                self.assertEqual(len(res["choices"]), 3)
                contents = [c["message"]["content"] for c in res["choices"]]
                self.assertEqual(len(set(contents)), 3, contents)
                events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
                self.assertEqual(len(events), 3)
                self.assertEqual([int(e["kvs"]["seed"]) for e in events], [11, 22, 33])
                self.assertEqual(events[0]["reused"], 0)
                expected_pin = events[0]["len_ids"] - 2
                self.assertEqual(int(events[0]["kvs"]["pin"]), expected_pin)
                self.assertGreaterEqual(events[1]["reused"], expected_pin)
                self.assertLessEqual(events[1]["prompt_read"], 2)
                self.assertGreaterEqual(events[2]["reused"], expected_pin)
                self.assertLessEqual(events[2]["prompt_read"], 2)
            finally:
                eng.close()
                httpd.shutdown()
                httpd.server_close()

    def test_inkling_mock_engine_e2e_no_pin_rejection_and_reuse(self):
        from serve.test_inkling_serve_e2e import _write_test_tokenizer

        mock_script = ROOT / "tools" / "inkling_mock_engine.py"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tok_dir = td_path / "tok"
            tok = _write_test_tokenizer(tok_dir)
            scripts_path = td_path / "scripts.json"
            record_path = td_path / "record.log"
            encoded = [
                tok.encode(f"<|content_text|>cand-{i}<|end_message|><|content_model_end_sampling|>", parse_special=True)
                for i in range(3)
            ]
            scripts_path.write_text(json.dumps(encoded), encoding="utf-8")
            wrapper = td_path / "strata-inkling"
            wrapper.write_text(f"#!/bin/sh\nexec {sys.executable!r} -u {str(mock_script)!r} \"$@\"\n",
                               encoding="utf-8")
            os.chmod(wrapper, 0o755)
            eng = StrataEngine(
                str(wrapper),
                ["--cache-model", "--max-context", "8192", "--script", str(scripts_path),
                 "--record", str(record_path)],
                cwd=td,
            )
            svc = Service(eng, tok, ChatTemplate(tok_dir / "chat_template.jinja"), fit_max_tokens=False)
            reused_seen = []
            orig_gen = eng.generate

            def tracking_gen(*args, **kwargs):
                try:
                    yield from orig_gen(*args, **kwargs)
                finally:
                    reused_seen.append(int((eng.last or {}).get("reused", 0)))

            eng.generate = tracking_gen
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                code, res = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hello inkling cache " * 10}],
                    "enable_thinking": False,
                    "n_cmpl": 3,
                    "seeds": [7, 8, 9],
                    "max_tokens": 32,
                })
                self.assertEqual(code, 200, res)
                self.assertEqual([c["message"]["content"] for c in res["choices"]], ["cand-0", "cand-1", "cand-2"])
                self.assertEqual(len(reused_seen), 3)
                self.assertEqual(reused_seen[0], 0)
                self.assertGreater(reused_seen[1], 0)
                self.assertGreater(reused_seen[2], 0)
                self.assertEqual(res["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
                rec_lines = record_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(rec_lines), 3)
                for line, want_seed in zip(rec_lines, (7, 8, 9)):
                    self.assertNotIn("pin=", line)
                    self.assertIn(f"seed={want_seed}", line)
            finally:
                eng.close()
                httpd.shutdown()
                httpd.server_close()

    def test_fifo_prevents_interleaving_between_candidates_solo(self):
        tok = ByteTokenizer()
        scripts = [
            {"text": "<think>\n\n</think>\n\ncand0", "delay_s": 0.015},
            {"text": "<think>\n\n</think>\n\ncand1", "delay_s": 0.005},
            {"text": "<think>\n\n</think>\n\ninterleaver", "delay_s": 0.0},
        ]
        eng = ScriptedEngine(tok, scripts, reused_seq=[0, 15, 0], batch=0)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        results = {}
        try:
            def run_multi():
                results["multi"] = _post_json(base, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "fanout prompt"}],
                    "n_cmpl": 2,
                    "seeds": [1, 2],
                })

            t = threading.Thread(target=run_multi)
            t.start()
            time.sleep(0.03)
            results["single"] = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "other prompt"}],
            })
            t.join(timeout=10)
            self.assertEqual(results["multi"][0], 200)
            self.assertEqual(results["single"][0], 200)
            self.assertEqual([c["sampling"].get("seed") for c in eng.calls[:2]], [1, 2])
            self.assertEqual(
                [c["message"]["content"] for c in results["multi"][1]["choices"]],
                ["cand0", "cand1"],
            )
            self.assertEqual(results["single"][1]["choices"][0]["message"]["content"], "interleaver")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_inkling_shared_prefix_chunk_alignment(self):
        from serve.server import _ncmpl_base_sampling

        tok = ByteTokenizer()
        eng = MockEngine(tok, "<think>\n\n</think>\n\nok", max_context=8192)
        eng.inkling_engine = True
        eng.info = {"shared_prefix": "1", "chunk": "4"}
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        ids = list(range(19))
        base = _ncmpl_base_sampling(svc, {"messages": [], "n_cmpl": 2, "n": 2, "seeds": [1, 2]}, ids)
        self.assertNotIn("n_cmpl", base)
        self.assertNotIn("n", base)
        self.assertNotIn("seeds", base)
        self.assertEqual(base["strata_prefix"], {"tokens": 16})

    def test_api_monitor_with_ncmpl_and_include_usage(self):
        tok = ByteTokenizer()
        eng = ScriptedEngine(
            tok,
            [{"text": "<think>\n\n</think>\n\naa"}, {"text": "<think>\n\n</think>\n\nbb"}],
            reused_seq=[0, 12],
        )
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        svc.api_monitor = True
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            code, res = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "n_cmpl": 2,
                "seeds": [1, 2],
            })
            self.assertEqual(code, 200, res)
            code2, events = _post_sse(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "n_cmpl": 2,
                "seeds": [1, 2],
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            self.assertEqual(code2, 200)
            self.assertEqual(events[-1], "[DONE]")
            reqs = svc.request_records()
            self.assertEqual(len(reqs), 2)
            self.assertEqual(reqs[0]["usage"]["completion_tokens"], res["usage"]["completion_tokens"])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestUsageFinishStreamingCancelAndStructured(unittest.TestCase):
    def test_usage_counts_prompt_once_and_sums_completion_and_reasoning(self):
        tok = ByteTokenizer()
        long_text = "<think>\nbbbb\n</think>\n\n" + ("x" * 120)
        scripts = [
            {"text": "<think>\naa\n</think>\n\none"},
            {"text": long_text, "omit_im_end": True},
            {"text": '<think>\n\n</think>\n\n<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</tool_call>'},
        ]
        eng = ScriptedEngine(tok, scripts, reused_seq=[5, 40, 40])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            code, res = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "compute something long enough to pin cleanly"}],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}],
                "n_cmpl": 3,
                "seeds": [10, 20, 30],
                "max_tokens": 110,
            })
            self.assertEqual(code, 200, res)
            choices = res["choices"]
            self.assertEqual([c["index"] for c in choices], [0, 1, 2])
            self.assertEqual(choices[0]["finish_reason"], "stop")
            self.assertEqual(choices[1]["finish_reason"], "length")
            self.assertEqual(choices[2]["finish_reason"], "tool_calls")
            self.assertEqual(choices[2]["message"]["tool_calls"][0]["function"]["name"], "lookup")

            expected_prompt = len(eng.calls[0]["ids"])
            expected_comp = (
                len(tok.encode(scripts[0]["text"], parse_special=True)) + 1
                + 110
                + len(tok.encode(scripts[2]["text"], parse_special=True)) + 1
            )
            self.assertEqual(res["usage"]["prompt_tokens"], expected_prompt)
            self.assertEqual(res["usage"]["prompt_tokens_details"]["cached_tokens"], 5)
            self.assertEqual(res["usage"]["completion_tokens"], expected_comp)
            self.assertEqual(res["usage"]["total_tokens"], expected_prompt + expected_comp)
            self.assertGreater(res["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_streaming_and_include_usage_and_structured_response_format(self):
        tok = ByteTokenizer()
        scripts = [
            {"text": '<think>\n\n</think>\n\n{"ok": 1}'},
            {"text": '<think>\n\n</think>\n\n{"ok": 2}'},
        ]
        eng = ScriptedEngine(tok, scripts, reused_seq=[0, 20])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            code, events = _post_sse(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "emit json"}],
                "n_cmpl": 2,
                "seeds": [5, 6],
                "stream": True,
                "stream_options": {"include_usage": True},
                "response_format": {"type": "json_object"},
            })
            self.assertEqual(code, 200)
            self.assertEqual(events[-1], "[DONE]")
            chunk_objs = [e for e in events[:-1] if isinstance(e, dict)]
            ids = {c["id"] for c in chunk_objs}
            self.assertEqual(len(ids), 1)
            usage_chunks = [c for c in chunk_objs if c.get("usage") is not None]
            self.assertEqual(len(usage_chunks), 1)
            self.assertEqual(usage_chunks[0]["choices"], [])
            self.assertEqual(usage_chunks[0]["usage"]["prompt_tokens"], len(eng.calls[0]["ids"]))

            collected = openai_collect(iter(chunk_objs))
            self.assertEqual([c["index"] for c in collected["choices"]], [0, 1])
            self.assertEqual(json.loads(collected["choices"][0]["message"]["content"]), {"ok": 1})
            self.assertEqual(json.loads(collected["choices"][1]["message"]["content"]), {"ok": 2})

            eng2 = ScriptedEngine(tok, scripts, reused_seq=[0, 20])
            svc.engine = eng2
            code2, res2 = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "emit json"}],
                "n_cmpl": 2,
                "seeds": [5, 6],
                "response_format": {"type": "json_object"},
            })
            self.assertEqual(code2, 200, res2)
            self.assertEqual(json.loads(res2["choices"][0]["message"]["content"]), {"ok": 1})
            self.assertEqual(json.loads(res2["choices"][1]["message"]["content"]), {"ok": 2})
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_keep_emb_preserves_vision_embeddings_across_candidates(self):
        tok = ByteTokenizer()
        eng = ScriptedEngine(tok, [{"text": "<think>\n\n</think>\n\na"}, {"text": "<think>\n\n</think>\n\nb"}])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        with tempfile.NamedTemporaryFile(suffix=".sve", delete=False) as tf:
            emb_file = Path(tf.name)
            tf.write(b"emb")
        try:
            observed_exists = []
            orig_gen = eng.generate

            def checking_gen(*args, **kwargs):
                observed_exists.append(emb_file.exists())
                yield from orig_gen(*args, **kwargs)

            eng.generate = checking_gen
            ids_list, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 32)
            svc.embeddings.path = str(emb_file)
            chunks = list(openai_ncmpl_chunks(
                svc, {"messages": [{"role": "user", "content": "hi"}], "n_cmpl": 2},
                ids_list, thinking, None, max_new, threading.Event(), [1, 2],
            ))
            res = openai_collect(iter(chunks))
            self.assertEqual(len(res["choices"]), 2)
            self.assertEqual(observed_exists, [True, True])
            self.assertFalse(emb_file.exists())
        finally:
            emb_file.unlink(missing_ok=True)

    def test_cancel_stops_fanout_early_and_releases_fifo(self):
        tok = ByteTokenizer()
        scripts = [
            {"text": "<think>\n\n</think>\n\nfirst", "delay_s": 0.005},
            {"text": "<think>\n\n</think>\n\nsecond-long-output", "delay_s": 0.02},
            {"text": "<think>\n\n</think>\n\nthird-should-not-run"},
        ]
        eng = ScriptedEngine(tok, scripts, reused_seq=[0, 10, 10])
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        cancel = threading.Event()
        ids_list, thinking, max_new = svc.prepare([{"role": "user", "content": "cancel me mid-run"}], None, {}, 64)
        gen = openai_ncmpl_chunks(
            svc, {"messages": [{"role": "user", "content": "x"}], "n_cmpl": 3},
            ids_list, thinking, None, max_new, cancel, [1, 2, 3],
        )
        seen_indices = set()
        for chunk in gen:
            if chunk is None:
                continue
            for ch in chunk.get("choices") or ():
                seen_indices.add(ch["index"])
            if 1 in seen_indices:
                cancel.set()
        self.assertNotIn(2, seen_indices)
        self.assertEqual(len(eng.calls), 2)
        acquired = svc.fifo.acquire(blocking=False)
        self.assertTrue(acquired)
        svc.fifo.release()


class TestTopLevelEnableThinking(unittest.TestCase):
    def test_top_level_enable_thinking_false_matches_nested_across_templates(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        msgs = [{"role": "user", "content": "What is 2+2?"}]

        svc = Service(MockEngine(tok, "<think>\n\n</think>\n\n4"), tok, tpl, fit_max_tokens=False)
        for cfg_effort in (None, "high", "low"):
            for shared in ({}, {"reasoning_effort": "high"}):
                svc.config_effort = cfg_effort
                svc.shared = dict(shared)
                r_top = svc.with_shared({"messages": msgs, "enable_thinking": False}, "openai")
                r_nested = svc.with_shared({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, "openai")
                m1, t1, kw1 = openai_to_messages(r_top)
                m2, t2, kw2 = openai_to_messages(r_nested)
                p_top, th_top, _ = svc.prepare(m1, t1, kw1, 64, req=r_top)
                p_nes, th_nes, _ = svc.prepare(m2, t2, kw2, 64, req=r_nested)
                self.assertEqual(p_top, p_nes, (cfg_effort, shared))
                self.assertEqual(th_top, th_nes)
                self.assertFalse(th_top)
                self.assertTrue(tok.decode(p_top).rstrip().endswith("</think>"))

        eng_hy4 = MockEngine(tok, "4")
        eng_hy4.hy4_engine = True
        svc_hy4 = Service(eng_hy4, tok, tpl, fit_max_tokens=False)
        svc_hy4.config_effort = "high"
        r_top = svc_hy4.with_shared({"messages": msgs, "enable_thinking": False}, "openai")
        r_nested = svc_hy4.with_shared({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, "openai")
        m1, t1, kw1 = openai_to_messages(r_top)
        m2, t2, kw2 = openai_to_messages(r_nested)
        p1, _, _ = svc_hy4.prepare(m1, t1, kw1, 64, req=r_top)
        p2, _, _ = svc_hy4.prepare(m2, t2, kw2, 64, req=r_nested)
        self.assertEqual(p1, p2)

        eng_ink = MockEngine(tok, "4")
        eng_ink.inkling_engine = True
        svc_ink = Service(eng_ink, tok, tpl, fit_max_tokens=False)
        svc_ink.config_effort = "high"
        r_top_i = svc_ink.with_shared({"messages": msgs, "enable_thinking": False}, "openai")
        r_nes_i = svc_ink.with_shared({"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}, "openai")
        mi1, ti1, kwi1 = openai_to_messages(r_top_i)
        mi2, ti2, kwi2 = openai_to_messages(r_nes_i)
        pi1, thi1, _ = svc_ink.prepare(mi1, ti1, kwi1, 64, req=r_top_i)
        pi2, thi2, _ = svc_ink.prepare(mi2, ti2, kwi2, 64, req=r_nes_i)
        self.assertEqual(pi1, pi2)
        self.assertFalse(thi1)

    def test_top_level_enable_thinking_http_live_zero_reasoning_tokens_and_default_off(self):
        tok = ByteTokenizer()

        class _PromptAwareEngine:
            max_context = 8192
            batch = 0
            info = {}

            def __init__(self):
                self.last = None

            def ping(self):
                return True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                prompt = tok.decode(ids)
                if prompt.rstrip().endswith("</think>"):
                    text = "4"
                else:
                    text = "<think>\nthinking hard\n</think>\n\n4"
                out = tok.encode(text, parse_special=True) + tok.encode(IM_END, parse_special=True)
                for t in out[:max_new]:
                    yield t
                self.last = {"finish": "stop", "cache_n": 0, "prompt_tokens": len(ids), "generated_tokens": len(out)}

        svc = Service(_PromptAwareEngine(), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                      fit_max_tokens=False)
        svc.config_effort = "high"
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            code_off, res_off = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "2+2?"}],
                "enable_thinking": False,
                "max_tokens": 64,
            })
            self.assertEqual(code_off, 200)
            self.assertEqual(res_off["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
            self.assertNotIn("reasoning_content", res_off["choices"][0]["message"])
            self.assertEqual(res_off["choices"][0]["message"]["content"], "4")

            code_def, res_def = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "2+2?"}],
                "max_tokens": 64,
            })
            self.assertEqual(code_def, 200)
            self.assertGreater(res_def["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
            self.assertIn("thinking hard", res_def["choices"][0]["message"]["reasoning_content"])

            svc.config_effort = "none"
            code_on, res_on = _post_json(base, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "2+2?"}],
                "enable_thinking": True,
                "max_tokens": 64,
            })
            self.assertEqual(code_on, 200)
            self.assertGreater(res_on["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
