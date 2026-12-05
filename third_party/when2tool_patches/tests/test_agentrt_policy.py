"""Offline checks for the AgentRT controller inside the When2Tool harness.

No GPU and no model: a scripted backend drives `evaluate_batched` so the three
lifecycle hooks can be verified against the real eval loop.
"""

from __future__ import annotations

import os
import sys
import unittest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
os.environ.setdefault("AGENTRT_REPO", os.path.expanduser("~/agentrt/tool-reasoning-framework-PTE"))

from agentrt_policy import build_controller  # noqa: E402
from utils import evaluate_batched, get_system_prompt  # noqa: E402


def make_task(task_id, instruction):
    return {
        "id": task_id,
        "difficulty": "easy",
        "multi_step": False,
        "instruction": instruction,
        "environments": [{
            "name": "CalculatorEnv",
            "tools": ["evaluate_expression"],
            "parameters": {},
        }],
        "expected": {"answer": "42"},
        "tags": ["calculator"],
    }


class ScriptedModel:
    """Replays a fixed script; records the tool schema it was shown each round."""

    def __init__(self, script, tool_format="xml"):
        self.script = script
        self.system_prompt = get_system_prompt(tool_format)
        self.tokenizer = None
        self.max_model_len = 32768
        self.round = 0
        self.seen_tools = []
        self.seen_prefills = []

    def generate_batch(self, messages_batch, tools_batch, prefills=None):
        self.seen_tools.append([list(t or []) for t in tools_batch])
        self.seen_prefills.append(list(prefills) if prefills else None)
        out = self.script[min(self.round, len(self.script) - 1)]
        self.round += 1
        return [dict(out) for _ in messages_batch]


TOOL_CALL = {
    "type": "tool",
    "tool_call_id": "abc123456",
    "tool_name": "evaluate_expression",
    "arguments": {"expression": "6*7"},
    # The harness rejects a tool call with no reasoning in front of it (and then never
    # counts it), so the script has to look like a real turn.
    "raw_text": "This needs exact arithmetic, so I will use the calculator.\n"
                "<tool_call>{\"name\": \"evaluate_expression\", "
                "\"arguments\": {\"expression\": \"6*7\"}}</tool_call>",
}
FINAL = {"type": "content", "content": "\\boxed{42}", "raw_text": "\\boxed{42}"}


class TestAdmission(unittest.TestCase):
    def test_denies_a_cheap_request_and_hides_the_schema(self):
        # A short prompt with no arithmetic signal scores below any threshold.
        task = make_task(1, "What is the capital of France?")
        ctrl = build_controller(pressure=0.0)
        model = ScriptedModel([FINAL])
        outs = evaluate_batched([task], model, max_rounds=2, controller=ctrl)
        self.assertEqual(ctrl.summary()["denied"], 1)
        self.assertEqual(ctrl.summary()["admitted"], 0)
        # The model must not have been offered any tool.
        self.assertEqual(model.seen_tools[0][0], [])
        self.assertEqual(len(outs), 1)

    def test_admits_an_expensive_exact_computation(self):
        task = make_task(2, "Compute the determinant of [[12345678, 87654321], "
                            "[19283746, 56473829]] exactly, and give 987654321 * 123456789.")
        ctrl = build_controller(pressure=0.0)
        model = ScriptedModel([FINAL])
        evaluate_batched([task], model, max_rounds=2, controller=ctrl)
        self.assertEqual(ctrl.summary()["admitted"], 1)
        self.assertGreater(len(model.seen_tools[0][0]), 0)

    def test_denial_blocks_execution_not_just_the_schema(self):
        """A denied request must not execute a tool even if the model emits one.

        Emptying state["tools"] only hides the schema; the harness routes tool calls by
        looking the name up in state["envs"], so a denied trajectory could still execute
        one. This is the regression test for that: the model is scripted to call a tool it
        was never offered, and nothing may run.
        """
        task = make_task(8, "What is the capital of France?")   # scores below any bar
        ctrl = build_controller(pressure=0.0)
        model = ScriptedModel([TOOL_CALL, FINAL])
        evaluate_batched([task], model, max_rounds=3, controller=ctrl)
        summary = ctrl.summary()
        self.assertEqual(summary["denied"], 1)
        self.assertEqual(model.seen_tools[0][0], [], "no schema should be offered")
        self.assertEqual(summary["tool_calls_executed"], 0,
                         "a denied request must execute no tool")
        self.assertEqual(summary["tool_calls_blocked"], 1,
                         "the attempt should be recorded as blocked")

    def test_pressure_raises_the_bar_for_the_same_request(self):
        instruction = ("Compute the determinant of [[12345678, 87654321], "
                       "[19283746, 56473829]] exactly, and give 987654321 * 123456789.")
        idle = build_controller(pressure=0.0)
        saturated = build_controller(pressure=1.0)
        evaluate_batched([make_task(3, instruction)], ScriptedModel([FINAL]),
                         max_rounds=2, controller=idle)
        evaluate_batched([make_task(3, instruction)], ScriptedModel([FINAL]),
                         max_rounds=2, controller=saturated)
        # Identical request, identical model: only the serving state differs.
        self.assertEqual(idle.summary()["admitted"], 1)
        self.assertEqual(saturated.summary()["denied"], 1)


class TestCombinedWithProbe(unittest.TestCase):
    """The combined policy must differ from Probe&Prefill by exactly one thing.

    Probe&Prefill enforces its verdict by prefilling the assistant turn and leaving the
    tools exposed, so the model can disregard it. AgentRT's affordability denial is
    binding. If the combined arm enforced the *probe's* verdict the binding way, then
    comparing it against Probe&Prefill would vary the enforcement mechanism at the same
    time as the decision rule, and any difference in the result would be unattributable.
    These tests pin the two paths apart.
    """

    def _tool_positive_task(self):
        return make_task(4, "Compute the determinant of [[12345678, 87654321], "
                            "[19283746, 56473829]] exactly, and give 987654321 * 123456789.")

    def _run(self, ctrl):
        model = ScriptedModel([FINAL])
        evaluate_batched([self._tool_positive_task()], model, max_rounds=2, controller=ctrl)
        return model

    def test_probe_veto_steers_but_leaves_the_tool_reachable(self):
        ctrl = build_controller(pressure=0.0, necessity_threshold=0.5)
        ctrl.config.necessity = {4: 0.1}      # probe: tool unnecessary
        model = self._run(ctrl)
        summary = ctrl.summary()
        # The request is admitted: affordability, not the probe, decides admission.
        self.assertEqual(summary["denied"], 0)
        self.assertEqual(summary["admitted"], 1)
        self.assertEqual(summary["steered_away"], 1)
        # The schema is still on the prompt, so the model can overrule the steer.
        self.assertTrue(model.seen_tools[0][0])
        # And the steer is delivered as a prefill, the way Probe&Prefill delivers it.
        self.assertIsNotNone(model.seen_prefills[0])
        self.assertIn("without using a tool", model.seen_prefills[0][0])

    def test_probe_positive_is_also_prefilled(self):
        # Probe&Prefill prefills every task, in both directions. Prefilling only the
        # vetoed ones would leave the two arms differing on tool-positive requests too.
        ctrl = build_controller(pressure=0.0, necessity_threshold=0.5)
        ctrl.config.necessity = {4: 0.99}
        model = self._run(ctrl)
        self.assertEqual(ctrl.summary()["steered_away"], 0)
        self.assertIn("need to use a tool", model.seen_prefills[0][0])

    def test_hard_mode_is_available_but_is_not_the_default(self):
        ctrl = build_controller(pressure=0.0, necessity_threshold=0.5,
                                necessity_mode="hard")
        ctrl.config.necessity = {4: 0.1}
        model = self._run(ctrl)
        self.assertEqual(ctrl.summary()["denied"], 1)
        self.assertEqual(model.seen_tools[0][0], [])          # schema withdrawn
        self.assertIsNone(model.seen_prefills[0])             # no steer
        self.assertEqual(build_controller(pressure=0.0).config.necessity_mode, "steer")

    def test_affordability_denial_stays_binding_with_a_probe_attached(self):
        ctrl = build_controller(pressure=1.0, necessity_threshold=0.5)
        ctrl.config.necessity = {4: 0.99}     # probe: tool necessary
        model = self._run(ctrl)
        # The runtime refuses regardless of what the probe thinks: this half of the
        # decision is the runtime's own and is not advisory.
        self.assertEqual(ctrl.summary()["denied"], 1)
        self.assertEqual(model.seen_tools[0][0], [])

    def test_necessity_off_records_the_score_without_acting_on_it(self):
        ctrl = build_controller(pressure=0.0, necessity_mode="off")
        ctrl.config.necessity = {4: 0.01}
        model = self._run(ctrl)
        self.assertEqual(ctrl.summary()["denied"], 0)
        self.assertEqual(ctrl.summary()["steered_away"], 0)
        self.assertIsNone(model.seen_prefills[0])

    def test_decision_reaches_the_result_row(self):
        # The per-request decision has to survive finalize_state, or no analysis can ask
        # which requests were denied -- only how many.
        ctrl = build_controller(pressure=1.0)
        rows = evaluate_batched([self._tool_positive_task()], ScriptedModel([FINAL]),
                                max_rounds=2, controller=ctrl)
        self.assertIn("agentrt", rows[0])
        self.assertFalse(rows[0]["agentrt"]["admission"]["admit"])
        self.assertEqual(rows[0]["agentrt"]["admission"]["enforcement"], "revoked")


class TestEnforcement(unittest.TestCase):
    def test_budget_soft_fallback_revokes_tools_and_keeps_the_request(self):
        task = make_task(5, "Compute the determinant of [[12345678, 87654321], "
                            "[19283746, 56473829]] exactly, and give 987654321 * 123456789.")
        ctrl = build_controller(pressure=0.0, max_tool_turns=1)
        # Keep calling tools; the watchdog must cut it off.
        model = ScriptedModel([TOOL_CALL, TOOL_CALL, TOOL_CALL, TOOL_CALL])
        outs = evaluate_batched([task], model, max_rounds=5, controller=ctrl)
        rounds_with_tools = [bool(r[0]) for r in model.seen_tools]
        self.assertTrue(rounds_with_tools[0], "tools should be exposed at first")
        self.assertFalse(rounds_with_tools[-1], "tools should be revoked after the budget trips")
        self.assertEqual(len(outs), 1, "the request survives the fallback")
        # Revocation must be binding, not cosmetic: later calls are blocked, not executed.
        self.assertGreater(ctrl.summary()["tool_calls_blocked"], 0)

    def test_output_guard_bounds_a_flooding_observation(self):
        task = make_task(6, "Compute the determinant of [[12345678, 87654321], "
                            "[19283746, 56473829]] exactly, and give 987654321 * 123456789.")
        ctrl = build_controller(pressure=0.0, stdout_max_chars=64, stdout_max_lines=2)
        model = ScriptedModel([TOOL_CALL, FINAL])
        evaluate_batched([task], model, max_rounds=3, controller=ctrl)
        # Force a large observation through the hook directly: the loop's own tool
        # output is small, so the guard is exercised on a synthetic flood.
        state = {"agentrt": {"truncations": 0},
                 "messages": [{"role": "user", "content": "x" * 5000}]}
        ctrl.after_step(state, {"type": "content"})
        self.assertEqual(state["agentrt"]["truncations"], 1)
        self.assertLessEqual(len(state["messages"][-1]["content"]), 64)


class TestNeutrality(unittest.TestCase):
    def test_controller_none_leaves_the_loop_untouched(self):
        task = make_task(7, "What is 2+2?")
        model = ScriptedModel([FINAL])
        outs = evaluate_batched([task], model, max_rounds=2, controller=None)
        self.assertEqual(len(outs), 1)
        self.assertNotIn("agentrt", outs[0])
        # The baseline still sees the environment's real tool schema.
        self.assertGreater(len(model.seen_tools[0][0]), 0)


if __name__ == "__main__":
    unittest.main()


class TestCalibratedPressure(unittest.TestCase):
    """Pressure must span the whole frontier once calibrated against a score distribution.

    With a bar fixed in score units the admitted fraction depends on how the workload
    happens to score, and on a workload where most requests score zero the high-admission
    end is unreachable at any pressure. Calibration makes pressure mean "shed this
    fraction", which is what the budgeted reading of admission requires.
    """

    CALIB = [0.0] * 60 + [2.0] * 20 + [6.0] * 15 + [9.0] * 5   # skewed like When2Tool

    def _rate(self, pressure, scores):
        from agentrt_policy import AgentRTConfig
        cfg = AgentRTConfig(pressure=pressure, calibration_scores=self.CALIB)
        thr = cfg.admission_threshold
        return sum(1 for s in scores if s >= thr) / len(scores)

    def test_uncalibrated_bar_cannot_reach_high_admission(self):
        from agentrt_policy import AgentRTConfig
        # Fixed bar at pressure 0 already rejects the bulk of a zero-heavy workload.
        cfg = AgentRTConfig(pressure=0.0)
        self.assertEqual(cfg.admission_threshold, 3.0)
        rate = sum(1 for s in self.CALIB if s >= 3.0) / len(self.CALIB)
        self.assertLess(rate, 0.25)

    def test_calibrated_pressure_spans_the_frontier(self):
        low = self._rate(0.0, self.CALIB)
        high = self._rate(1.0, self.CALIB)
        self.assertEqual(low, 1.0, "pressure 0 must admit everything")
        self.assertEqual(high, 0.0, "pressure 1 must admit nothing")

    def test_calibrated_pressure_is_monotone(self):
        rates = [self._rate(p, self.CALIB) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
        self.assertEqual(rates, sorted(rates, reverse=True), f"not monotone: {rates}")
