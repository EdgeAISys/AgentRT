"""Offline tests for the published-baseline implementations.

Runs without a GPU or a model server: the evaluator's API call is replaced by
a scripted fake, the Python tool executes locally, and every baseline path
(confidence gate, Self-Debugging, PruneTIR, ToolRL format, SMARTAgent loop,
Chain-of-Table typed planning, builder variants) is exercised end to end.

    .venv/bin/python -m unittest tests.test_baselines -v
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("PYTHON_SERVICE_URL", "local-subprocess")
os.environ.setdefault("AGENTRT_ROUTER_TIMEOUT_S", "0.5")
os.environ.setdefault("AGENTRT_ROUTER_BASE_URL", "http://127.0.0.1:9/v1")

from edgepte.baselines import confidence_gate as cg  # noqa: E402
from edgepte.baselines import formats  # noqa: E402
from edgepte.baselines import prunetir as pt  # noqa: E402
from edgepte.baselines import self_debug as sd  # noqa: E402
from edgepte.runtime.table_adapter import execute_table_query  # noqa: E402


def _obs(stdout: str, stderr: str = "") -> str:
    return f"stdout:\n{stdout}\nstderr:\n{stderr}"


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class FormatsTest(unittest.TestCase):
    def test_toolrl_parse_single_and_multiple_calls(self):
        text = (
            "<think> need code </think>\n<tool_call>\n"
            '{"name": "python_tool", "parameters": {"code": "print(6*7)"}}\n'
            '{"name": "python_tool", "parameters": {"code": "print(1)"}}\n'
            "</tool_call>"
        )
        calls = formats.parse_toolrl_tool_calls(text)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "python_tool")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["code"], "print(6*7)")
        self.assertTrue(calls[0]["id"].startswith("call_"))

    def test_toolrl_parse_none_and_arguments_key(self):
        self.assertEqual(formats.parse_toolrl_tool_calls('<tool_call>\n{"name": "None", "parameters": {}}\n</tool_call>'), [])
        calls = formats.parse_toolrl_tool_calls('<tool_call>{"name": "python_tool", "arguments": "{\\"code\\": \\"print(2)\\"}"}</tool_call>')
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"code": "print(2)"})
        self.assertEqual(formats.parse_toolrl_tool_calls("<think>x</think><response>hi</response>"), [])

    def test_toolrl_strip_and_render(self):
        self.assertEqual(formats.strip_toolrl_tags("<think>a</think>\n<response>\\boxed{42}</response>"), "\\boxed{42}")
        self.assertEqual(formats.strip_toolrl_tags("<think>a</think> plain"), "plain")
        schema = {"type": "function", "function": {"name": "python_tool", "description": "d", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}
        prompt = formats.render_toolrl_system_prompt([schema], task_hint="hint")
        self.assertIn("1. Name: python_tool", prompt)
        self.assertIn('{"name": "Tool name"', prompt)
        self.assertTrue(prompt.rstrip().endswith("hint"))
        obs = formats.toolrl_observation_message(
            [{"function": {"name": "python_tool"}}], [{"content": _obs("42")}]
        )
        self.assertEqual(obs["role"], "user")
        self.assertIn("<obs> You have made the tool call python_tool", obs["content"])

    def test_smart_round_trip(self):
        text = "- Step 1: Compute (tool: Code)\n```python\nprint(6*7)\n```\n- Step 2: Think (general reasoning)\nok"
        steps = formats.parse_smart_steps(text)
        self.assertEqual([s["type"] for s in steps], ["tool", "normal"])
        self.assertEqual(steps[0]["tool_name"], "Code")
        self.assertEqual(formats.extract_smart_code(steps[0]["reasoning"]), "print(6*7)\n")
        steps[0]["output"] = "42"
        rendered = formats.format_smart_steps(steps)
        self.assertIn("- Step 1: Compute (tool: Code)", rendered)
        self.assertIn("- Output: 42", rendered)
        self.assertIn("- Step 2: Think (general reasoning)", rendered)
        before, final = formats.split_smart_final("- Step 1: x (general reasoning)\ny\n### Final Response\n\\boxed{8}")
        self.assertEqual(final, "\\boxed{8}")
        self.assertEqual(formats.split_smart_final("no final")[1], None)
        self.assertEqual(len(formats.truncate_smart_output("x" * 1000)), 256 + 3)
        self.assertEqual(formats.smart_observation_from_python(_obs("42")), "42")
        self.assertTrue(formats.smart_observation_from_python(_obs("", "Traceback boom")).startswith("Error:"))
        msg = formats.render_smart_user_message("2+2?")
        self.assertTrue(msg.startswith(formats.SMART_INSTRUCTION[:40]))
        self.assertTrue(msg.endswith("### Reasoning Steps\n"))


class ObservationEnvelopeTest(unittest.TestCase):
    """Regression: tools/python_tool.py strips the envelope, so an empty stderr
    leaves a bare trailing "stderr:"; the parser must still split it."""

    def test_real_envelope_shapes(self):
        from edgepte.baselines.observation import _split_streams, is_empty_observation, retry_hint_for, RETRY_HINT

        real_empty = "stdout:\n\nstderr:"          # what the tool returns for code without print()
        real_ok = "stdout:\n42\n\nstderr:"
        self.assertEqual(_split_streams(real_empty), ("", ""))
        self.assertEqual(_split_streams(real_ok)[0].strip(), "42")
        self.assertTrue(is_empty_observation(real_empty))
        self.assertFalse(is_empty_observation(real_ok))
        self.assertEqual(retry_hint_for(real_empty), RETRY_HINT)
        self.assertEqual(retry_hint_for(real_ok), real_ok)
        self.assertEqual(sd.classify_observation(real_empty), "empty")
        self.assertEqual(sd.classify_observation(real_ok), "ok")
        self.assertEqual(sd.classify_observation("stdout:\n\nstderr:\nTraceback (most recent call last):\nZeroDivisionError: division by zero"), "error")


class SelfDebugTest(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(sd.classify_observation(_obs("42")), "ok")
        self.assertEqual(sd.classify_observation(_obs("")), "empty")
        self.assertEqual(sd.classify_observation(_obs("", "Traceback (most recent call last)\nZeroDivisionError: x")), "error")
        self.assertEqual(sd.classify_observation("Error calling python_tool: boom"), "error")

    def test_feedback_rounds(self):
        cfg = sd.SelfDebugConfig(enabled=True, mode="explain", max_rounds=1)
        state = sd.SelfDebugState()
        call = {"function": {"arguments": json.dumps({"code": "x = 1"})}}
        turn = sd.apply_self_debug(cfg, state, [{"content": _obs(""), "tool_call_id": "c1"}], [call])
        self.assertIsNotNone(turn)
        self.assertEqual(turn["role"], "user")
        self.assertIn("printed nothing", turn["content"])
        self.assertIn("line by line", turn["content"])
        self.assertEqual(state.rounds_used, 1)
        # Round budget exhausted -> no further feedback.
        self.assertIsNone(sd.apply_self_debug(cfg, state, [{"content": _obs(""), "tool_call_id": "c2"}], [call]))
        # Successful observation -> no feedback even with budget.
        self.assertIsNone(sd.apply_self_debug(cfg, sd.SelfDebugState(), [{"content": _obs("42")}], [call]))
        simple = sd.feedback_message(_obs("", "NameError: y"), "print(y)", mode="simple")
        self.assertIn("Is the code above correct?", simple["content"])


class ConfidenceGateTest(unittest.TestCase):
    def test_statistics(self):
        lps = [math.log(0.9), math.log(0.5), math.log(0.8)]
        self.assertAlmostEqual(cg.confidence_from_logprobs(lps, "min"), 0.5)
        self.assertAlmostEqual(cg.confidence_from_logprobs(lps, "mean"), (0.9 + 0.5 + 0.8) / 3)
        self.assertTrue(0 < cg.confidence_from_logprobs(lps, "entropy") <= 1)
        self.assertEqual(cg.confidence_from_logprobs([], "min"), 0.0)

    def test_decide(self):
        cfg = cg.ConfidenceGateConfig(enabled=True, tau=0.6, stat="min")
        choice = {"logprobs": {"content": [{"logprob": math.log(0.95)}, {"logprob": math.log(0.7)}]}}
        self.assertTrue(cg.decide(cfg, choice).accept_direct)
        choice["logprobs"]["content"].append({"logprob": math.log(0.2)})
        d = cg.decide(cfg, choice)
        self.assertFalse(d.accept_direct)
        self.assertEqual(d.n_tokens, 3)
        self.assertFalse(cg.decide(cfg, {"logprobs": None}).accept_direct)


class PruneTIRTest(unittest.TestCase):
    def _msgs(self):
        return [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]

    def test_prune_after_success(self):
        ctl = pt.PruneTIRController(pt.PruneTIRConfig(enabled=True, stuck_after=5))
        msgs = self._msgs()
        msgs += [{"role": "assistant", "content": "a1"}, {"role": "tool", "content": _obs("", "Traceback boom")}]
        self.assertEqual(ctl.observe(msgs, 2, [msgs[3]]).kind, "none")
        msgs += [{"role": "assistant", "content": "a2"}, {"role": "tool", "content": _obs("42")}]
        action = ctl.observe(msgs, 4, [msgs[5]])
        self.assertEqual(action.kind, "prune")
        self.assertEqual(action.pruned_segments, 1)
        self.assertEqual([m["content"] for m in msgs], ["s", "q", "a2", _obs("42")])
        self.assertEqual(ctl.segments[0].start, 2)

    def test_resample_then_suspend(self):
        ctl = pt.PruneTIRController(pt.PruneTIRConfig(enabled=True, stuck_after=2, resample_max=1, resample_temperature=0.9))
        msgs = self._msgs()
        err = _obs("", "ValueError: bad")
        msgs += [{"role": "assistant", "content": "a1"}, {"role": "tool", "content": err}]
        self.assertEqual(ctl.observe(msgs, 2, [msgs[3]]).kind, "none")
        msgs += [{"role": "assistant", "content": "a2"}, {"role": "tool", "content": err}]
        action = ctl.observe(msgs, 4, [msgs[5]])
        self.assertEqual(action.kind, "resample")
        self.assertEqual(len(msgs), 4)  # stuck turn discarded
        msgs += [{"role": "assistant", "content": "a3"}, {"role": "tool", "content": err}]
        action = ctl.observe(msgs, 4, [msgs[5]])
        self.assertEqual(action.kind, "suspend")
        self.assertTrue(ctl.suspended)
        self.assertEqual(ctl.suspension_message()["role"], "user")

    def test_disabled_is_noop(self):
        ctl = pt.PruneTIRController(pt.PruneTIRConfig(enabled=False))
        msgs = self._msgs() + [{"role": "assistant", "content": "a"}, {"role": "tool", "content": _obs("", "Error: x")}]
        self.assertEqual(ctl.observe(msgs, 2, [msgs[3]]).kind, "none")
        self.assertEqual(len(msgs), 4)


# ---------------------------------------------------------------------------
# Builder variants
# ---------------------------------------------------------------------------

MATH_ITEM = {
    "data_source": "math500",
    "messages": [{"role": "user", "content": "What is 6 times 7?"}],
    "reward_model": {"ground_truth": "42"},
    "extra_info": {},
}

TABLE_ROWS = [
    {"region": "east", "units": "10", "unit_price": "5", "discount_pct": "0"},
    {"region": "west", "units": "4", "unit_price": "5", "discount_pct": "0"},
]
TABLE_ITEM = {
    "data_source": "tableqa",
    "messages": [{"role": "user", "content": "How many units were sold in region east?"}],
    "reward_model": {"ground_truth": "10"},
    "extra_info": {
        "table_adapter": {
            "identity": {"rows": TABLE_ROWS},
            "query": {"operation": "sum", "metric": "units", "filters": [{"field": "region", "op": "==", "value": "east"}]},
        }
    },
}


class BuilderVariantsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_policy_variants as bpv  # noqa: WPS433

        cls.bpv = bpv

    def test_aliases_and_prompts(self):
        for name in ["react", "self-debug", "prunetir", "confidence-gate", "strict-json-guided", "self-route", "chain-of-table", "toolrl", "smart"]:
            self.assertIn(name, self.bpv.PROMPTS)
        item = self.bpv.build_item(MATH_ITEM, "react")
        self.assertEqual(item["messages"][0]["content"], self.bpv.PROMPTS["tool-optional"])
        self.assertTrue(item["extra_info"]["need_tools_kwargs"])

    def test_confidence_gate_item(self):
        item = self.bpv.build_item(MATH_ITEM, "confidence-gate")
        self.assertEqual(item["baseline_direct_system_prompt"], self.bpv.PROMPTS["no-tool"])
        self.assertEqual(item["messages"][0]["content"], self.bpv.PROMPTS["tool-optional"])

    def test_toolrl_and_smart_items(self):
        item = self.bpv.build_item(MATH_ITEM, "toolrl")
        self.assertEqual(item["baseline_output_format"], "toolrl")
        self.assertIn("1. Name: python_tool", item["messages"][0]["content"])
        self.assertIn("<user> What is 6 times 7?", item["messages"][1]["content"])
        item = self.bpv.build_item(MATH_ITEM, "smart")
        self.assertEqual(item["baseline_output_format"], "smart")
        self.assertEqual(item["messages"][0]["role"], "user")
        self.assertIn("### Task\nWhat is 6 times 7?", item["messages"][0]["content"])
        self.assertEqual(item["baseline_smart_task"], "What is 6 times 7?")

    def test_chain_of_table_item(self):
        item = self.bpv.build_item(TABLE_ITEM, "chain-of-table")
        kwargs = item["extra_info"]["tools_kwargs"]["table_plan"]["create_kwargs"]
        self.assertEqual(kwargs["identity"]["rows"], TABLE_ROWS)
        self.assertEqual(item["agentrt_route_tier"], "model_planned_typed")
        self.assertIn("table_plan", item["messages"][0]["content"])

    def test_self_route_falls_back_when_router_unreachable(self):
        item = self.bpv.build_item(MATH_ITEM, "self-route")
        self.assertIn("router_decision", item)
        self.assertIn(item["router_decision"]["route"], {"tool-optional", "no-tool"})


# ---------------------------------------------------------------------------
# Evaluator loop with a scripted API
# ---------------------------------------------------------------------------


class StubReward:
    def verify_score(self, model_output, identity, **kwargs):
        gt = str(identity)
        return 1.0 if f"\\boxed{{{gt}}}" in model_output or model_output.strip().splitlines()[-1].strip() == gt else 0.0

    def extract_output(self, text):
        return text


def _assistant(content, tool_calls=None, logprobs=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    choice = {"message": msg}
    if logprobs is not None:
        choice["logprobs"] = {"content": [{"logprob": lp} for lp in logprobs]}
    return {"choices": [choice]}


def _call(name, args, cid="call_1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _make_evaluator(env, responses, tool_yaml="configs/python_tool_config.yaml"):
    with mock.patch.dict(os.environ, env, clear=False):
        from evaluator.base_evaluator import BaseEvaluator

        ev = BaseEvaluator(api_key="x", reward_calculator=StubReward(), api_url="http://127.0.0.1:9/v1", api_model="fake", max_assistant_turns=6, max_user_turns=40)
    ev.payloads = []
    script = list(responses)

    async def fake_call(payload):
        ev.payloads.append(payload)
        if not script:
            raise AssertionError("scripted responses exhausted")
        return script.pop(0), {"start_time": "", "end_time": "", "latency_seconds": 0.01}

    ev._call_api = fake_call
    schemas, instances = ev._load_tools_from_yaml(str(ROOT / tool_yaml))
    ev.tool_schemas, ev.tool_instances, ev.interaction = schemas, instances, None
    return ev


def _run(ev, item):
    return asyncio.get_event_loop().run_until_complete(ev._evaluate_one(item))


def _math_input(system_prompt="Solve. Put the answer in \\boxed{}.", **extra):
    item = json.loads(json.dumps(MATH_ITEM))
    item["messages"].insert(0, {"role": "system", "content": system_prompt})
    item["extra_info"] = {"tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}}, "need_tools_kwargs": True}
    item.update(extra)
    return item


class EvaluatorBaselineTest(unittest.TestCase):
    def test_confidence_gate_accepts_direct_answer(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_CONFIDENCE_GATE": "1", "AGENTRT_BASELINE_CONFIDENCE_TAU": "0.5"},
            [_assistant("\\boxed{42}", logprobs=[math.log(0.9), math.log(0.8)])],
        )
        result = _run(ev, _math_input(baseline_direct_system_prompt="No tools."))
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(len(ev.payloads), 1)
        self.assertTrue(ev.payloads[0].get("logprobs"))
        self.assertNotIn("tools", ev.payloads[0])
        self.assertEqual(ev.payloads[0]["messages"][0]["content"], "No tools.")
        self.assertEqual(result["time_stats"]["timeline"][0]["type"], "baseline_confidence_gate")
        self.assertTrue(result["time_stats"]["timeline"][0]["detail"]["accept_direct"])

    def test_confidence_gate_falls_back_to_tools(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_CONFIDENCE_GATE": "1", "AGENTRT_BASELINE_CONFIDENCE_TAU": "0.9"},
            [
                _assistant("\\boxed{41}", logprobs=[math.log(0.3)]),
                _assistant("", [_call("python_tool", {"code": "print(6*7)"})]),
                _assistant("\\boxed{42}"),
            ],
        )
        result = _run(ev, _math_input())
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(len(ev.payloads), 3)
        self.assertIn("tools", ev.payloads[1])
        roles = [m["role"] for m in result["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
        self.assertFalse(result["time_stats"]["timeline"][0]["detail"]["accept_direct"])

    def test_self_debug_feedback_turn(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_SELF_DEBUG": "1", "AGENTRT_BASELINE_SELF_DEBUG_ROUNDS": "1"},
            [
                _assistant("", [_call("python_tool", {"code": "x = 6*7"})]),
                _assistant("", [_call("python_tool", {"code": "print(6*7)"}, "call_2")]),
                _assistant("\\boxed{42}"),
            ],
        )
        result = _run(ev, _math_input())
        self.assertEqual(result["score"], 1.0)
        roles = [m["role"] for m in result["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "user", "assistant", "tool", "assistant"])
        self.assertIn("printed nothing", result["messages"][4]["content"])
        self.assertEqual(len(result["baseline_records"]["self_debug"]), 1)
        self.assertEqual(sum(1 for e in result["time_stats"]["timeline"] if e["type"] == "baseline_self_debug"), 1)

    def test_toolrl_format(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_OUTPUT_FORMAT": "toolrl"},
            [
                _assistant('<think> compute </think>\n<tool_call>\n{"name": "python_tool", "parameters": {"code": "print(6*7)"}}\n</tool_call>'),
                _assistant("<think> done </think>\n<response> The answer is \\boxed{42} </response>"),
            ],
        )
        result = _run(ev, _math_input())
        self.assertEqual(result["score"], 1.0)
        self.assertNotIn("tools", ev.payloads[0])
        roles = [m["role"] for m in result["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant"])
        self.assertIn("<obs> You have made the tool call python_tool. Execution returns: stdout:\n42", result["messages"][3]["content"])
        shadow = result["baseline_shadow_messages"]
        self.assertEqual([m["role"] for m in shadow], ["assistant", "tool"])
        self.assertEqual(result["response_context"].strip(), "The answer is \\boxed{42}")

    def test_prunetir_resample_and_suspend(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_PRUNETIR": "1", "AGENTRT_BASELINE_PRUNETIR_STUCK_AFTER": "2", "AGENTRT_BASELINE_PRUNETIR_RESAMPLE_MAX": "1", "AGENTRT_BASELINE_PRUNETIR_RESAMPLE_TEMPERATURE": "0.9"},
            [
                _assistant("", [_call("python_tool", {"code": "1/0"})]),
                _assistant("", [_call("python_tool", {"code": "1/0"}, "call_2")]),
                _assistant("", [_call("python_tool", {"code": "1/0"}, "call_3")]),
                _assistant("\\boxed{42}"),
            ],
        )
        result = _run(ev, _math_input())
        self.assertEqual(result["score"], 1.0)
        kinds = [r["kind"] for r in result["baseline_records"]["prunetir"]]
        self.assertEqual(kinds, ["resample", "suspend"])
        # The turn after the resample decision was sampled with the configured temperature.
        self.assertEqual(ev.payloads[2].get("temperature"), 0.9)
        # After suspension tools are withdrawn and the model is asked to finish.
        self.assertNotIn("tools", ev.payloads[3])
        self.assertIn("suspended", result["messages"][-2]["content"])

    def test_smart_loop(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_OUTPUT_FORMAT": "smart"},
            [
                _assistant("- Step 1: Compute (tool: Code)\n```python\nprint(6*7)\n```"),
                _assistant("- Step 2: Conclude (general reasoning)\nThe product is 42.\n### Final Response\n\\boxed{42}"),
            ],
        )
        item = {
            "data_source": "math500",
            "messages": [{"role": "user", "content": formats.render_smart_user_message("What is 6 times 7?")}],
            "reward_model": {"ground_truth": "42"},
            "extra_info": {"tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}}, "need_tools_kwargs": True},
            "baseline_smart_task": "What is 6 times 7?",
        }
        result = _run(ev, item)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(len(ev.payloads), 2)
        self.assertNotIn("tools", ev.payloads[0])
        user_turns = [m for m in ev.payloads[1]["messages"] if m["role"] == "user"]
        self.assertIn("- Output: 42", user_turns[-1]["content"])
        self.assertEqual(result["turn_record"]["interaction_turn_0"]["tool_calls"], 1)
        self.assertEqual([m["role"] for m in result["baseline_shadow_messages"]], ["assistant", "tool"])
        self.assertEqual(result["messages"][-1]["content"], "\\boxed{42}")

    def test_chain_of_table_typed_plan(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_TOOL_CHOICE": "function:table_plan"},
            [
                _assistant("", [_call("table_plan", {"operation": "sum", "metric": "units", "filters": [{"field": "region", "op": "==", "value": "east"}]})]),
                _assistant("\\boxed{10}"),
            ],
            tool_yaml="configs/table_plan_tool_config.yaml",
        )
        item = json.loads(json.dumps(TABLE_ITEM))
        item["messages"].insert(0, {"role": "system", "content": "plan"})
        item["extra_info"]["tools_kwargs"] = {"table_plan": {"create_kwargs": {"identity": {"rows": TABLE_ROWS}}}}
        item["extra_info"]["need_tools_kwargs"] = True
        result = _run(ev, item)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(ev.payloads[0]["tool_choice"], {"type": "function", "function": {"name": "table_plan"}})
        self.assertEqual(ev.payloads[1]["tool_choice"], "auto")
        self.assertIn("stdout:\n10", result["messages"][3]["content"])
        # The same executor answers the runtime-owned query directly.
        self.assertEqual(execute_table_query({"rows": TABLE_ROWS}, TABLE_ITEM["extra_info"]["table_adapter"]["query"]).answer, "10")

    def test_required_tool_choice_first_turn_only(self):
        ev = _make_evaluator(
            {"AGENTRT_BASELINE_TOOL_CHOICE": "required"},
            [_assistant("", [_call("python_tool", {"code": "print(6*7)"})]), _assistant("\\boxed{42}")],
        )
        result = _run(ev, _math_input())
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(ev.payloads[0]["tool_choice"], "required")
        self.assertEqual(ev.payloads[1]["tool_choice"], "auto")


if __name__ == "__main__":
    unittest.main()
