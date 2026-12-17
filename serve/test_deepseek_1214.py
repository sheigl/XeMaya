# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeepSeek-V4.1-Flash-1214 serve format: effort levels, mid-conversation system turns, DSML capabilities, the
official golden prompts and the 1214 template fallback (no model or GPU)."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import dsml
from serve.frontend import (ChatTemplate, anthropic_to_messages, budget_effort, deepseek_effort_kwargs,
                            images_of, openai_to_messages)
from serve.responses import ResponsesError, input_messages, template_kwargs
from serve.server import is_deepseek41, is_deepseek_1214

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "serve" / "fixtures" / "deepseek41"
TEMPLATE_1214 = FIX / "chat_template_1214.jinja"
TEMPLATE_1017 = FIX / "chat_template.jinja"
USER = {"role": "user", "content": "hi"}


def call_ids(messages):
    return [c.get("id") for m in messages for c in m.get("tool_calls") or []]


class DeepseekEffort(unittest.TestCase):
    def test_integer_efforts_1_to_100(self):
        for n in (1, 42, 100):
            with self.subTest(n=n):
                self.assertEqual(deepseek_effort_kwargs(n), {"reasoning_effort": n})

    def test_named_efforts_map_to_deepseek_names(self):
        for given, level in (("low", "low"), ("medium", "high"), ("high", "high"),
                             ("xhigh", "max"), ("max", "max"), ("maximum", "max"), (" MAX ", "max")):
            with self.subTest(given=given):
                self.assertEqual(deepseek_effort_kwargs(given), {"reasoning_effort": level})

    def test_thinking_off(self):
        for given in ("none", "off", "minimal", "disabled", "false", "NONE", False):
            with self.subTest(given=given):
                self.assertEqual(deepseek_effort_kwargs(given), {"enable_thinking": False})

    def test_empty_effort_is_no_setting(self):
        self.assertEqual(deepseek_effort_kwargs(None), {})
        self.assertEqual(deepseek_effort_kwargs(""), {})

    def test_invalid_efforts_are_refused(self):
        for given in (0, -1, 101, 4096, True, 1.5, 42.0, "unknown", "42", [], {}):
            with self.subTest(given=given):
                with self.assertRaises(ValueError):
                    deepseek_effort_kwargs(given)
        for given in (101, 4096):
            with self.assertRaises(ValueError) as cm:
                deepseek_effort_kwargs(given)
            self.assertIn("not a token budget", str(cm.exception))

    def test_budget_tokens_map_through_deepseek_levels(self):
        self.assertEqual(budget_effort(1024, deepseek=True), {"reasoning_effort": "low"})
        self.assertEqual(budget_effort(4096, deepseek=True), {"reasoning_effort": "high"})
        self.assertEqual(budget_effort(8192, deepseek=True), {"reasoning_effort": "max"})
        self.assertEqual(budget_effort(100000, deepseek=True), {"reasoning_effort": "max"})
        # the generic mapping is unchanged
        self.assertEqual(budget_effort(8192), {"reasoning_effort": "xhigh"})

    def test_the_1214_template_renders_the_mapped_values(self):
        tpl = ChatTemplate(TEMPLATE_1214)
        for given, budget in (("low", "50"), ("medium", "75"), ("high", "75"), ("max", "100"),
                              ("xhigh", "100"), (42, "42"), (1, "1"), (100, "100")):
            with self.subTest(given=given):
                text = tpl.render([USER], **deepseek_effort_kwargs(given))
                self.assertIn(f"Reasoning Effort: {budget} (range 1-100", text)
        off = tpl.render([USER], **deepseek_effort_kwargs("none"))
        self.assertNotIn("Reasoning Effort:", off)
        self.assertTrue(off.endswith("<｜Assistant｜></think>"))


class OpenAiEffortFields(unittest.TestCase):
    def test_reasoning_and_chat_template_kwargs(self):
        req = {"messages": [USER], "reasoning_effort": "max"}
        self.assertEqual(openai_to_messages(req, deepseek=True)[2], {"reasoning_effort": "max"})
        req = {"messages": [USER], "reasoning": {"effort": "xhigh"}}
        self.assertEqual(openai_to_messages(req, deepseek=True)[2], {"reasoning_effort": "max"})
        req = {"messages": [USER], "reasoning_effort": 42}
        self.assertEqual(openai_to_messages(req, deepseek=True)[2], {"reasoning_effort": 42})
        req = {"messages": [USER], "chat_template_kwargs": {"reasoning_effort": "max"}}
        self.assertEqual(openai_to_messages(req, deepseek=True)[2], {"reasoning_effort": "max"})
        req = {"messages": [USER], "reasoning_effort": 101}
        with self.assertRaises(ValueError):
            openai_to_messages(req, deepseek=True)
        # the generic mapping is unchanged
        self.assertEqual(openai_to_messages({"messages": [USER], "reasoning_effort": "max"})[2],
                         {"reasoning_effort": "xhigh"})


class AnthropicEffortFields(unittest.TestCase):
    def test_output_config_and_budget(self):
        req = {"messages": [USER], "output_config": {"effort": "max"}}
        self.assertEqual(anthropic_to_messages(req, deepseek=True)[2], {"reasoning_effort": "max"})
        req = {"messages": [USER], "output_config": {"effort": "medium"}}
        self.assertEqual(anthropic_to_messages(req, deepseek=True)[2], {"reasoning_effort": "high"})
        for tokens, level in ((1024, "low"), (4096, "high"), (8192, "max"), (100000, "max")):
            with self.subTest(tokens=tokens):
                req = {"messages": [USER], "thinking": {"type": "enabled", "budget_tokens": tokens}}
                self.assertEqual(anthropic_to_messages(req, deepseek=True)[2], {"reasoning_effort": level})
        req = {"messages": [USER], "output_config": {"effort": 101}}
        with self.assertRaises(ValueError):
            anthropic_to_messages(req, deepseek=True)
        # the generic mapping is unchanged
        self.assertEqual(anthropic_to_messages({"messages": [USER], "output_config": {"effort": "max"}})[2],
                         {"reasoning_effort": "xhigh"})
        self.assertEqual(anthropic_to_messages(
            {"messages": [USER], "thinking": {"type": "enabled", "budget_tokens": 8192}})[2],
            {"reasoning_effort": "xhigh"})


class ResponsesEffortFields(unittest.TestCase):
    def test_template_kwargs(self):
        self.assertEqual(template_kwargs({"reasoning": {"effort": "max"}}, {}, deepseek=True),
                         {"reasoning_effort": "max"})
        self.assertEqual(template_kwargs({"reasoning": {"effort": 42}}, {}, deepseek=True),
                         {"reasoning_effort": 42})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "none"}}, {}, deepseek=True),
                         {"enable_thinking": False})
        self.assertEqual(template_kwargs({}, {"reasoning_effort": "xhigh"}, deepseek=True),
                         {"reasoning_effort": "max"})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "max"}}, {}), {"reasoning_effort": "xhigh"})
        with self.assertRaises(ResponsesError) as cm:
            template_kwargs({"reasoning": {"effort": 101}}, {}, deepseek=True)
        self.assertEqual(cm.exception.param, "reasoning.effort")
        self.assertIn("not a token budget", str(cm.exception))


class Golden1214(unittest.TestCase):
    """The official deepseek-ai/DeepSeek-V4.1-Flash-1214 encoding tests, through the server's request conversion."""

    @classmethod
    def setUpClass(cls):
        cls.tpl = ChatTemplate(TEMPLATE_1214)

    def render(self, case):
        messages, tools, kwargs = openai_to_messages(case, deepseek=True)
        if case.get("thinking_mode") is not None:
            kwargs["thinking_mode"] = case["thinking_mode"]
        return messages, self.tpl.render(messages, tools=tools, **kwargs)

    def test_case_1_tools_and_default_high(self):
        case = json.loads((FIX / "test_input_1.json").read_text(encoding="utf-8"))
        messages, text = self.render(case)
        self.assertEqual(text, (FIX / "test_output_1.txt").read_text(encoding="utf-8"))
        self.assertIn("Reasoning Effort: 75 (range 1-100", text)
        self.assertIn('<｜DSML｜ invoke name="get_weather">', text)
        self.assertIn("<tool_result>", text)
        self.assertEqual(images_of(messages), [])

    def test_case_5_max_effort_and_images(self):
        case = json.loads((FIX / "test_input_5.json").read_text(encoding="utf-8"))
        messages, text = self.render(case)
        self.assertEqual(text, (FIX / "test_output_5.txt").read_text(encoding="utf-8"))
        self.assertIn("Reasoning Effort: 100 (range 1-100", text)
        self.assertEqual(text.count("<｜deepseek_image｜>"), 2)
        self.assertEqual(images_of(messages), ["examples/images/carrots.jpeg", "examples/images/corn.jpeg"])


class MidSystem(unittest.TestCase):
    def test_openai_keeps_mid_system_and_developer_only_for_deepseek(self):
        req = {"messages": [
            {"role": "system", "content": "sys"}, {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"}, {"role": "developer", "content": "dev mid"},
            {"role": "system", "content": "sys mid"}, {"role": "user", "content": "q2"}]}
        messages, _, _ = openai_to_messages(req, deepseek=True)
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user", "assistant", "system", "system", "user"])
        self.assertEqual([m["content"] for m in messages if m["role"] == "system"],
                         ["sys", "dev mid", "sys mid"])
        self.assertEqual([m["role"] for m in openai_to_messages(req)[0]],
                         ["system", "user", "assistant", "user", "user", "user"])

    def test_anthropic_keeps_mid_system_only_for_deepseek(self):
        req = {"system": "sys", "messages": [
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "system", "content": [{"type": "text", "text": "mid sys"}]}]}
        messages, _, _ = anthropic_to_messages(req, deepseek=True)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "system"])
        self.assertEqual(messages[-1]["content"], "mid sys")
        self.assertEqual([m["role"] for m in anthropic_to_messages(req)[0]],
                         ["system", "user", "assistant", "user"])

    def test_responses_keeps_mid_system_and_merges_leading_system(self):
        req = {"instructions": "sys", "input": [
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"type": "message", "role": "system", "content": "mid sys"}]}
        messages = input_messages(req, deepseek=True)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "system"])
        self.assertEqual(messages[-1]["content"], "mid sys")
        self.assertEqual([m["role"] for m in input_messages(req)],
                         ["system", "user", "assistant", "user"])
        merged = input_messages({"instructions": "sys", "input": [
            {"role": "developer", "content": "dev"}, {"role": "user", "content": "q"}]}, deepseek=True)
        self.assertEqual(merged[0], {"role": "system", "content": "sys\n\ndev"})
        self.assertEqual([m["role"] for m in merged], ["system", "user"])

    def test_mid_system_renders_the_system_token_and_assistant_header(self):
        tpl = ChatTemplate(TEMPLATE_1214)
        messages, _, kwargs = openai_to_messages({"messages": [
            {"role": "system", "content": "sys"}, {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "system", "content": "mid sys"}]}, deepseek=True)
        text = tpl.render(messages, **kwargs)
        self.assertIn("<｜System｜>mid sys<｜Assistant｜><think>", text)
        self.assertEqual(text.count("<｜System｜>"), 2)
        messages, _, kwargs = anthropic_to_messages({"system": "sys", "messages": [
            {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
            {"role": "system", "content": "mid sys"}]}, deepseek=True)
        text = tpl.render(messages, **kwargs)
        self.assertIn("<｜System｜>mid sys<｜Assistant｜><think>", text)
        self.assertNotIn("<｜User｜>mid sys", text)


class ToolIds(unittest.TestCase):
    """The 1214 template orders parallel tool results by the call id; DeepSeek conversions keep those ids."""

    def test_openai_keeps_call_and_result_ids_for_deepseek(self):
        req = {"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}},
                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": '{"x": 2}'}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "R2"},
            {"role": "tool", "tool_call_id": "c1", "content": "R1"}]}
        messages, _, _ = openai_to_messages(req, deepseek=True)
        self.assertEqual(call_ids(messages), ["c1", "c2"])
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m.get("tool_call_id") for m in tools], ["c1", "c2"])
        self.assertEqual([m["content"] for m in tools], ["R1", "R2"])
        default = openai_to_messages(req)[0]
        self.assertEqual(call_ids(default), [None, None])
        self.assertTrue(all("tool_call_id" not in m for m in default if m["role"] == "tool"))

    def test_anthropic_keeps_call_and_result_ids_for_deepseek(self):
        req = {"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_a", "name": "f", "input": {"x": 1}},
                {"type": "tool_use", "id": "toolu_b", "name": "f", "input": {"x": 2}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_b", "content": "RB"},
                {"type": "tool_result", "tool_use_id": "toolu_a", "content": "RA"}]}]}
        messages, _, _ = anthropic_to_messages(req, deepseek=True)
        self.assertEqual(call_ids(messages), ["toolu_a", "toolu_b"])
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m.get("tool_call_id") for m in tools], ["toolu_a", "toolu_b"])
        self.assertEqual([m["content"] for m in tools], ["RA", "RB"])
        default = anthropic_to_messages(req)[0]
        self.assertEqual(call_ids(default), [None, None])
        self.assertTrue(all("tool_call_id" not in m for m in default if m["role"] == "tool"))

    def test_responses_keeps_call_and_result_ids_for_deepseek(self):
        req = {"input": [
            {"role": "user", "content": "go"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": "R2"},
            {"type": "function_call_output", "call_id": "c1", "output": "R1"}]}
        messages = input_messages(req, deepseek=True)
        self.assertEqual(call_ids(messages), ["c1", "c2"])
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m.get("tool_call_id") for m in tools], ["c1", "c2"])
        self.assertEqual([m["content"] for m in tools], ["R1", "R2"])
        default = input_messages(req)
        self.assertEqual(call_ids(default), [None, None])
        self.assertTrue(all("tool_call_id" not in m for m in default if m["role"] == "tool"))

    def test_the_1214_template_orders_reversed_parallel_results_by_id(self):
        tpl = ChatTemplate(TEMPLATE_1214)
        messages = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "function": {"name": "f", "arguments": {}}},
                {"id": "c2", "function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "SECOND"},
            {"role": "tool", "tool_call_id": "c1", "content": "FIRST"}]
        text = tpl.render(messages, enable_thinking=False)
        self.assertLess(text.index("FIRST"), text.index("SECOND"))


class Caps(unittest.TestCase):
    def test_dsml_templates_report_tools_calls_and_parallel_calls(self):
        for path in (TEMPLATE_1017, TEMPLATE_1214):
            with self.subTest(path=path.name):
                tpl = ChatTemplate(path)
                self.assertTrue(tpl.deepseek)
                self.assertEqual(tpl.call_form, "dsml")
                for key in ("supports_tools", "supports_tool_calls", "supports_parallel_tool_calls"):
                    self.assertIs(tpl.caps[key], True, key)
                self.assertEqual(tpl.thinking, {"levels": ["none", "low", "medium", "high", "max"],
                                                "default": "high"})

    def test_non_dsml_template_levels_and_attribute_are_unchanged(self):
        tpl = ChatTemplate(ROOT / "serve" / "test_chat_template.jinja")
        self.assertFalse(tpl.deepseek)
        self.assertEqual(tpl.thinking, {"levels": ["none", "low", "medium", "high"], "default": "high"})


class PickTemplate1214(unittest.TestCase):
    def test_both_fixtures_pass_v41_template_ok(self):
        for path in (dsml.FIXTURE_TEMPLATE, dsml.FIXTURE_1214_TEMPLATE):
            self.assertTrue(path.is_file(), path)
            self.assertTrue(dsml.v41_template_ok(path.read_text(encoding="utf-8")), path)

    def test_invalid_or_missing_pack_template_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "old.jinja"
            old.write_text("{%- set dsml_token = '｜DSML｜' -%}{{ '<' + dsml_token + 'tool_calls>' }}",
                           encoding="utf-8")
            self.assertEqual(dsml.pick_template(old), (dsml.FIXTURE_TEMPLATE, True))
            self.assertEqual(dsml.pick_template(old, model_1214=True), (dsml.FIXTURE_1214_TEMPLATE, True))
            missing = Path(d) / "none.jinja"
            self.assertEqual(dsml.pick_template(missing), (dsml.FIXTURE_TEMPLATE, False))
            self.assertEqual(dsml.pick_template(missing, model_1214=True), (dsml.FIXTURE_1214_TEMPLATE, False))
            good = Path(d) / "good.jinja"
            good.write_text(TEMPLATE_1214.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(dsml.pick_template(good), (good, False))
            self.assertEqual(dsml.pick_template(good, model_1214=True), (good, False))
            bad = Path(d) / "bad.jinja"
            bad.write_bytes(b"\xff\xfe")
            self.assertEqual(dsml.pick_template(bad), (dsml.FIXTURE_TEMPLATE, True))
            self.assertEqual(dsml.pick_template(bad, model_1214=True), (dsml.FIXTURE_1214_TEMPLATE, True))
            unreadable = Path(d) / "unreadable.jinja"
            unreadable.write_text("x", encoding="utf-8")
            with mock.patch.object(Path, "read_text", side_effect=OSError("unreadable")):
                self.assertEqual(dsml.pick_template(unreadable), (unreadable, False))
                self.assertEqual(dsml.pick_template(unreadable, model_1214=True),
                                 (dsml.FIXTURE_1214_TEMPLATE, True))


class ConfigDetection(unittest.TestCase):
    def test_is_deepseek41(self):
        for cfg in ({"arch": "deepseek41"},
                    {"model_name": "deepseek-v4.1-flash-1017"},
                    {"model_name": "xemaya-deepseek-v4.1-flash-1214-ud-iq3-s"},
                    {"model_version": "1214"},
                    {"args": ["--native", "/models/DeepSeek-V4.1-Flash-1214-UD-IQ3_S-00001-of-00008.gguf"]},
                    {"args": ["--native", "/models/DeepSeek41-UD-Q8_0.gguf"]},
                    {"tokenizer": "/configs/xemaya-deepseek-v4.1-flash-1214-ud-iq3-s/tokenizer"}):
            with self.subTest(cfg=cfg):
                self.assertTrue(is_deepseek41(cfg))
        for cfg in ({}, {"arch": "qwen4exp"}, {"model_name": "qwen3.8-flash-next"},
                    {"args": ["--native", "/models/Qwen3.8-UD-Q8_0.gguf"]}):
            with self.subTest(cfg=cfg):
                self.assertFalse(is_deepseek41(cfg))

    def test_is_deepseek_1214(self):
        for cfg in ({"model_version": "1214"},
                    {"model_name": "xemaya-deepseek-v4.1-flash-1214-ud-iq3-s"},
                    {"args": ["--native", "/models/DeepSeek-V4.1-Flash-1214-UD-IQ3_S-00001-of-00008.gguf"]}):
            with self.subTest(cfg=cfg):
                self.assertTrue(is_deepseek_1214(cfg))
        for cfg in ({}, {"model_name": "deepseek-v4.1-flash-1017"},
                    {"args": ["--native", "/models/DeepSeek-V4.1-Flash-1017-UD-Q8_0.gguf"]}):
            with self.subTest(cfg=cfg):
                self.assertFalse(is_deepseek_1214(cfg))


class ServerRoutes(unittest.TestCase):
    """The server passes the DSML/DeepSeek behavior on the OpenAI, Anthropic and Responses routes."""

    @classmethod
    def setUpClass(cls):
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE_1214))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def test_openai_effort_max_and_mid_system(self):
        status, body = self.post("/v1/chat/completions", {
            "model": "m", "max_tokens": 200, "reasoning_effort": "max",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "q1"},
                         {"role": "assistant", "content": "a1"}, {"role": "system", "content": "mid sys"},
                         {"role": "user", "content": "q2"}]})
        self.assertEqual(status, 200, body)
        text = self.prompt()
        self.assertIn("Reasoning Effort: 100 (range 1-100", text)
        self.assertEqual(text.count("<｜System｜>"), 2)
        self.assertIn("<｜System｜>mid sys", text)
        self.assertNotIn("<｜User｜>mid sys", text)

    def test_anthropic_effort_budget_and_mid_system(self):
        status, body = self.post("/v1/messages", {
            "model": "m", "max_tokens": 200, "system": "sys",
            "thinking": {"type": "enabled", "budget_tokens": 8192},
            "messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                         {"role": "system", "content": "mid sys"}]})
        self.assertEqual(status, 200, body)
        text = self.prompt()
        self.assertIn("Reasoning Effort: 100 (range 1-100", text)
        self.assertEqual(text.count("<｜System｜>"), 2)
        self.assertIn("<｜System｜>mid sys<｜Assistant｜><think>", text)
        status, body = self.post("/v1/messages", {
            "model": "m", "max_tokens": 200, "system": "sys", "output_config": {"effort": "max"},
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, body)
        self.assertIn("Reasoning Effort: 100 (range 1-100", self.prompt())

    def test_responses_effort_max_and_mid_system(self):
        status, body = self.post("/v1/responses", {
            "model": "m", "max_output_tokens": 200, "instructions": "sys",
            "reasoning": {"effort": "max"},
            "input": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                      {"type": "message", "role": "system", "content": "mid sys"},
                      {"role": "user", "content": "q2"}]})
        self.assertEqual(status, 200, body)
        text = self.prompt()
        self.assertIn("Reasoning Effort: 100 (range 1-100", text)
        self.assertEqual(text.count("<｜System｜>"), 2)
        self.assertIn("<｜System｜>mid sys", text)
        self.assertNotIn("<｜User｜>mid sys", text)

    def test_out_of_range_effort_is_a_400_on_every_route(self):
        cases = (
            ("/v1/chat/completions", {"model": "m", "max_tokens": 16, "reasoning_effort": 101,
                                      "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/messages", {"model": "m", "max_tokens": 16, "output_config": {"effort": 101},
                              "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/messages/count_tokens", {"model": "m", "output_config": {"effort": 101},
                                           "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/responses", {"model": "m", "max_output_tokens": 16, "reasoning": {"effort": 101},
                               "input": "hi"}),
        )
        for path, body in cases:
            with self.subTest(path=path):
                status, answer = self.post(path, body)
                self.assertEqual(status, 400, answer)
                self.assertIn("not a token budget", answer["error"]["message"])


if __name__ == "__main__":
    unittest.main()
