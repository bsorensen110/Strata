"""Regression tests for preserving assistant reasoning across multi-turn history."""
import tempfile
import unittest
from pathlib import Path

from serve import frontend
from serve.frontend import (ChatTemplate, _normalize_preserve_reasoning, openai_to_messages,
                             anthropic_to_messages, use_family)
from serve.responses import input_messages, template_kwargs
from serve.server import ByteTokenizer, MockEngine, Service, serve


ROOT = Path(__file__).resolve().parents[1]


class PreserveReasoning(unittest.TestCase):
    def setUp(self):
        self.template = ChatTemplate(ROOT / "serve/chat_template.jinja")

    def test_empty_reasoning_is_not_serialized_as_an_empty_thinking_turn(self):
        prompt = self.render(self.empty_history())
        self.assertNotIn("<think>\n\n</think>", prompt)
        self.assertIn("<|im_start|>assistant\nfirst answer", prompt)

    def empty_history(self):
        return [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "first answer", "reasoning_content": ""},
            {"role": "user", "content": "second"},
        ]

    def render(self, history):
        return self.template.render(history, preserve_thinking=True, preserve_reasoning=True)

    def test_xhigh_and_default_effort_do_not_inject_extra_system_prompt(self):
        repo_tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        messages = [{"role": "user", "content": "Hello"}]
        for kw in ({}, {"reasoning_effort": "xhigh"}, {"reasoning_effort": "high"}, {"reasoning_effort": "medium"}):
            with self.subTest(kw=kw):
                rendered = repo_tpl.render(messages, **kw)
                self.assertEqual(rendered, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n")
                self.assertNotIn("Reasoning effort is set to", rendered)
        low_rendered = repo_tpl.render(messages, reasoning_effort="low")
        self.assertIn("Reasoning effort is set to low.", low_rendered)

    def test_no_think_keeps_requested_reasoning_history(self):
        self.addCleanup(use_family, frontend._FAMILY)
        use_family(None)
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer", "reasoning_content": "prior thought"},
            {"role": "user", "content": "second"},
        ]
        for preserve in (False, True):
            for nested in (False, True):
                with self.subTest(preserve=preserve, nested=nested):
                    req = {"messages": history, "preserve_reasoning": preserve}
                    req.update({"chat_template_kwargs": {"enable_thinking": False}} if nested
                               else {"enable_thinking": False})
                    messages, tools, kwargs = openai_to_messages(req)
                    prompt = self.template.render(messages, tools=tools, **kwargs)
                    self.assertEqual("prior thought" in prompt, preserve)


if __name__ == "__main__":
    unittest.main()
