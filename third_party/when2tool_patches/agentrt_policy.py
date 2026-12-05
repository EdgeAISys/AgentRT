"""AgentRT runtime control plane as a When2Tool controller.

Probe&Prefill answers *does this task need a tool*, a property of the task and the
model. AgentRT answers a different question: *can the system afford this call, and
can its output be safely materialized* — a property of the serving state. This
module plugs the second question into the When2Tool harness so the two can be
compared, and combined, on the same benchmark and the same eval loop.

The gate, budget watchdog and output guard are imported from the AgentRT package
itself (``edgepte``) rather than reimplemented, so the mechanism measured here is
the mechanism the rest of the paper measures. Point ``AGENTRT_REPO`` at the
checkout (default ``/agentrt``) or put it on ``PYTHONPATH``.

Three hooks, matching the three lifecycle stages:

``on_task_start``  pre-flight admission. Affordability is decided here from the serving
                   state, and an unaffordable request has its tools revoked outright --
                   that is what a runtime under pressure actually does. A necessity
                   signal from a probe, when one is supplied, is enforced *the way its
                   own method enforces it*: as a prefilled steering sentence the model
                   is free to override. Enforcing the two signals differently would make
                   the combined policy differ from Probe&Prefill in mechanism as well as
                   in decision, and the comparison would no longer isolate admission.
                   ``necessity_mode`` selects between the two.
``before_round``   cross-trajectory budget. Once a trajectory exceeds its tool-turn
                   budget the watchdog revokes tool access and asks the model to
                   finalize from what it has (soft fallback) rather than truncating
                   the request (hard stop).
``after_step``     in-flight output isolation. The observation just written into the
                   prompt is bounded before it can grow the context.

Every decision is recorded on ``state["agentrt"]``. The companion ``utils.py`` patch
teaches ``finalize_state`` to copy that key into the result row, so per-request
admission decisions are recoverable from the output file itself, not only as run-level
totals in the summary.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any


def _import_edgepte():
    """Import the AgentRT package, adding its checkout to sys.path if needed."""
    repo = os.environ.get("AGENTRT_REPO", "/agentrt")
    # Append, never insert: the AgentRT checkout ships its own top-level ``utils``
    # package, which would otherwise shadow When2Tool's ``src/utils.py``. The host
    # harness keeps precedence.
    if repo and repo not in sys.path and os.path.isdir(repo):
        sys.path.append(repo)
    from edgepte.policies.tool_gate import (  # noqa: E402
        LinearToolGate,
        extract_prompt_features,
        rule_gate_score,
    )
    from edgepte.runtime.output_guard import truncate_tool_output  # noqa: E402

    return LinearToolGate, extract_prompt_features, rule_gate_score, truncate_tool_output


(
    LinearToolGate,
    extract_prompt_features,
    rule_gate_score,
    truncate_tool_output,
) = _import_edgepte()


# The instruction the runtime injects when it revokes tool access mid-trajectory.
# It mirrors the soft fallback used elsewhere in AgentRT: keep the request alive and
# answer from the context already paid for, rather than failing it.
SOFT_FALLBACK_MESSAGE = (
    "Tool access has been withdrawn for this request by the runtime "
    "(tool budget exhausted). Do not attempt any further tool calls. "
    "Answer from the information you already have and give the final answer "
    "in \\boxed{...}."
)

ADMISSION_DENIED_NOTE = (
    "No tools are available for this request. "
    "Solve it directly and give the final answer in \\boxed{...}."
)

# How a necessity signal is enforced. Probe&Prefill steers by prefilling the assistant
# turn and leaves the tools exposed, so the model can ignore the steer and call one
# anyway. AgentRT's own denial is binding. Both are defensible designs, but the combined
# policy has to use the probe's mechanism for the probe's signal, or a comparison against
# Probe&Prefill would confound "adding an affordability gate" with "making the necessity
# verdict unappealable" -- and the second effect is the larger one.
NECESSITY_MODES = ("steer", "hard", "off")


def _tiebreak(instruction: str) -> float:
    """A deterministic fraction in [0, 1) derived from the request text.

    The affordability score is coarse: on When2Tool 59% of requests score exactly 0, so a
    quantile of the raw score is 0 for every pressure up to 0.59 and the knob does nothing
    over more than half its range. Requests inside a tie are, by the gate's own reckoning,
    equally worth admitting, so admitting an arbitrary-but-fixed subset of them is the
    correct greedy behaviour under a budget. Hashing the text rather than using position
    keeps the choice independent of arrival order and reproducible across runs.
    """
    h = hashlib.blake2b(instruction.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def prefill_templates(tool_format: str) -> dict[str, str]:
    """The exact prefill strings Probe&Prefill uses, taken from its own module.

    Imported rather than copied: a local copy would silently drift from upstream and the
    combined arm would stop being comparable without anything failing.
    """
    from run_probe_eval import PREFILL_TEMPLATES  # noqa: E402

    return PREFILL_TEMPLATES["soft"][tool_format if tool_format in PREFILL_TEMPLATES["soft"] else "xml"]


@dataclass
class ResourceState:
    """Serving-side state the model cannot observe.

    ``pressure`` is the single operator knob: 0.0 is an idle server that admits any
    plausibly useful call, 1.0 is a saturated one that admits only calls the runtime
    considers unavoidable. Sweeping it traces an accuracy/tool-call frontier that is
    directly comparable to sweeping the probe's threshold, which is the point of the
    comparison: the two knobs are answering different questions.
    """

    pressure: float = 0.0
    admitted: int = 0
    denied: int = 0
    # Admitted, but steered away from tools by a probe verdict the model may override.
    # Counted apart from ``denied`` because the two are different events: a denial is
    # binding and a steer is advice, and collapsing them would hide which one is acting.
    steered_away: int = 0
    tool_calls_executed: int = 0
    tool_calls_blocked: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "pressure": self.pressure,
            "admitted": self.admitted,
            "denied": self.denied,
            "steered_away": self.steered_away,
            "tool_calls_executed": self.tool_calls_executed,
            "tool_calls_blocked": self.tool_calls_blocked,
        }


@dataclass
class AgentRTConfig:
    pressure: float = 0.0
    # Tool-turn budget per trajectory; the watchdog trips once it is exceeded.
    max_tool_turns: int = 4
    # Output guard bounds (chars/lines) applied to every observation.
    stdout_max_chars: int = 512
    stdout_max_lines: int = 20
    truncation_mode: str = "head_tail"
    # Learned gate weights (JSON). When absent the auditable rule gate is used.
    gate_weights: str | None = None
    # Fixed-threshold mode, used when no calibration scores are supplied: the bar starts
    # at base_threshold and rises linearly with pressure.
    base_threshold: float = 3.0
    pressure_span: float = 9.0
    # Calibrated mode. The score distribution is workload-specific -- on a math workload
    # it spans 0-9, on When2Tool more than half of all requests score exactly 0 because
    # the gate's features do not fire on those environments -- so a bar fixed in score
    # units admits a wildly different fraction from one workload to the next, and on some
    # of them the high-admission end of the frontier is unreachable at any pressure. When
    # calibration scores are given, pressure is instead read as the fraction of requests
    # the server cannot afford: pressure p admits the top (1-p) by score. That is the
    # greedy solution of the budgeted problem, it spans the full frontier by construction,
    # and it makes pressure comparable across workloads. Scores must come from a split
    # disjoint from the evaluation set.
    calibration_scores: list[float] = field(default_factory=list)
    # Necessity scores from a probe, keyed by task id, for the combined policy.
    necessity: dict[Any, float] = field(default_factory=dict)
    necessity_threshold: float = 0.5
    # "steer" (default) enforces the probe verdict as Probe&Prefill does, by prefilling
    # the assistant turn while leaving the tools exposed. "hard" revokes tools on a
    # negative verdict, which measures a different mechanism and is kept only as an
    # explicit ablation. "off" records the probe score without acting on it.
    necessity_mode: str = "steer"
    # Admission also depends on how much of the context the request already holds.
    context_budget_tokens: int = 0
    # Refuse outright above this fraction of the window: the observation we would add has
    # nowhere to go, and an over-length prompt fails the whole batch, not one request.
    context_occupancy_limit: float = 0.85

    def __post_init__(self) -> None:
        # A typo here would silently fall through to "record but do not act", which looks
        # like a working run and quietly answers a different question.
        if self.necessity_mode not in NECESSITY_MODES:
            raise ValueError(
                "necessity_mode must be one of %r, got %r" % (list(NECESSITY_MODES), self.necessity_mode)
            )

    @property
    def admission_threshold(self) -> float:
        if not self.calibration_scores:
            return self.base_threshold + self.pressure * self.pressure_span
        # Admit the top (1 - pressure) fraction of the calibration distribution. Ties are
        # frequent (many requests score exactly 0), so the realized admission rate can
        # exceed 1 - pressure; that is a property of the score, not of the mapping, and we
        # report the realized rate alongside the requested one.
        xs = sorted(self.calibration_scores)
        if self.pressure <= 0.0:
            # Admit everything, including an eval request that scores below every
            # calibration request. Returning xs[0] would deny that one and make the
            # zero-pressure arm differ from "no admission gate" by a request or two.
            return float("-inf")
        if self.pressure >= 1.0:
            return float("inf")
        idx = min(len(xs) - 1, max(0, int(round(self.pressure * (len(xs) - 1)))))
        return xs[idx]


@dataclass
class AgentRTDecision:
    """The two halves of the exposure decision, kept separate on purpose.

    ``admit`` is the affordability verdict and nothing else, so it stays comparable
    across arms with and without a probe. ``necessity_veto`` is the probe's verdict.
    How the veto is enforced is ``necessity_mode``'s business, not this record's.
    """

    admit: bool
    score: float
    threshold: float
    reasons: list[str]
    necessity: float | None = None
    necessity_veto: bool = False
    enforcement: str = "none"  # none | revoked | steered

    def to_record(self) -> dict[str, Any]:
        return {
            "admit": self.admit,
            "score": self.score,
            "threshold": self.threshold,
            "reasons": self.reasons,
            "necessity": self.necessity,
            "necessity_veto": self.necessity_veto,
            "enforcement": self.enforcement,
        }


class AgentRTController:
    """Resource-aware admission plus in-flight and cross-trajectory enforcement."""

    def __init__(self, config: AgentRTConfig):
        self.config = config
        self.resources = ResourceState(pressure=config.pressure)
        self._gate = None
        if config.gate_weights and os.path.exists(config.gate_weights):
            self._gate = LinearToolGate.from_json(config.gate_weights)

    # -- pre-flight -------------------------------------------------------
    def _affordability_score(self, instruction: str, state: dict[str, Any]) -> tuple[float, list[str]]:
        """Score how well this request repays the resources a tool call would cost.

        The features are the same cheap prompt statistics the AgentRT gate uses
        elsewhere; what makes this an affordability question rather than a necessity
        one is that the score is compared against a threshold that moves with the
        serving state, and that requests already holding a large prompt are charged
        for the context they would grow.
        """
        features = extract_prompt_features(instruction)
        reasons: list[str] = []
        if self._gate is not None:
            probability = self._gate.predict_proba(features)
            score = probability * 8.0  # put the learned gate on the rule-gate scale
            reasons.append(f"learned_p={probability:.3f}")
        else:
            score = float(rule_gate_score(features))
            reasons.append(f"rule_score={score:.1f}")

        if features.get("force_tool"):
            reasons.append("force_tool")
            score += 2.0

        return score, reasons

    def _context_occupancy(self, state: dict[str, Any]) -> float:
        """Fraction of the context window the request already holds, or 0 if unknown."""
        budget = self.config.context_budget_tokens
        tok = state.get("tokenizer")
        if budget <= 0 or tok is None:
            return 0.0
        try:
            used = len(tok.apply_chat_template(
                state["messages"], tools=state["tools"],
                add_generation_prompt=True, tokenize=True,
            ))
        except Exception:
            return 0.0
        return used / float(budget) if used > 0 else 0.0

    def decide_admission(self, state: dict[str, Any]) -> AgentRTDecision:
        task = state.get("task", {})
        instruction = str(task.get("instruction", ""))
        score, reasons = self._affordability_score(instruction, state)
        # The tiebreak is part of the score, so the calibrated quantile can land inside a
        # tie. See AgentRTConfig.tiebreak for why that matters here.
        score += _tiebreak(instruction)
        threshold = self.config.admission_threshold

        # Affordability is the runtime's own question and is answered on its own, so
        # this verdict means the same thing whether or not a probe is present.
        admit = score >= threshold

        # A request already holding most of the window is refused whatever it scores:
        # growing it would overflow, and the engine rejects the whole batch when it does.
        # This is a veto rather than a penalty on the score, because the calibrated bar is
        # a quantile of a distribution the veto is not part of; subtracting from the score
        # would compare a penalised value against an unpenalised bar.
        occupancy = self._context_occupancy(state)
        if occupancy > self.config.context_occupancy_limit:
            reasons.append(f"context_occupancy={occupancy:.2f}")
            admit = False

        necessity = None
        veto = False
        if self.config.necessity and self.config.necessity_mode != "off":
            necessity = self.config.necessity.get(task.get("id"))
            if necessity is not None:
                reasons.append(f"probe_p={necessity:.3f}")
                veto = necessity < self.config.necessity_threshold
                if veto:
                    reasons.append("probe_says_unnecessary")
                if veto and self.config.necessity_mode == "hard":
                    # Ablation only: make the probe verdict binding. This measures a
                    # different mechanism from Probe&Prefill, so an arm run this way is
                    # not a like-for-like composition with it.
                    admit = False

        return AgentRTDecision(admit, score, threshold, reasons, necessity, veto)

    def on_task_start(self, state: dict[str, Any]) -> None:
        decision = self.decide_admission(state)

        if not decision.admit:
            self.resources.denied += 1
            decision.enforcement = "revoked"
            self._revoke(state, ADMISSION_DENIED_NOTE, role="system")
        else:
            self.resources.admitted += 1
            if decision.necessity is not None and self.config.necessity_mode == "steer":
                # Mirror Probe&Prefill exactly: it prefills *every* task, positive or
                # negative, so prefilling only the vetoed ones would leave the two arms
                # differing on the tool-positive requests as well.
                tpl = prefill_templates(state.get("tool_format", "xml"))
                state["agentrt_prefill"] = tpl["no_tool"] if decision.necessity_veto else tpl["use_tool"]
                decision.enforcement = "steered"
                if decision.necessity_veto:
                    self.resources.steered_away += 1

        state["agentrt"] = {
            "admission": decision.to_record(),
            "soft_fallbacks": 0,
            "truncations": 0,
            "tokens_truncated": 0,
            "tool_turns": 0,
        }

    @staticmethod
    def _revoke(state: dict[str, Any], note: str, role: str = "user") -> None:
        """Withdraw tool access for this trajectory and make the withdrawal binding.

        Emptying ``state["tools"]`` only removes the schema from the prompt; the harness
        still routes any tool call the model emits, because ``step_state`` looks the tool
        up in ``state["envs"]`` rather than in the exposed list. A model that guesses or
        remembers a tool name would therefore execute it from a denied request, and the
        experiment would measure schema hiding rather than admission. Switching the
        trajectory to the harness's own ``hard_no_tool`` mode makes the rejection real:
        the call is refused, nothing is executed, and the model is told to finalize.
        """
        state["agentrt_tools_withheld"] = state.get("tools")
        state["tools"] = []
        state["prompt_mode"] = "hard_no_tool"
        state["messages"].append({"role": role, "content": note})

    # -- cross-trajectory -------------------------------------------------
    def before_round(self, state: dict[str, Any], round_index: int) -> None:
        record = state.get("agentrt")
        if record is None or not state.get("tools"):
            return
        used = int(state.get("tool_calls_used", 0))
        record["tool_turns"] = used
        if used > self.config.max_tool_turns:
            # Soft fallback: revoke tools, keep the request. A hard stop here would
            # fail a request the server has already paid to reason about. Revocation
            # goes through the same binding path as denial.
            self._revoke(state, SOFT_FALLBACK_MESSAGE, role="user")
            record["soft_fallbacks"] += 1

    # -- in-flight --------------------------------------------------------
    def after_step(self, state: dict[str, Any], out: dict[str, Any]) -> None:
        record = state.get("agentrt")
        if record is None:
            return
        if out.get("type") == "tool":
            # A revoked trajectory reports the refusal rather than a tool response, so the
            # two cases are distinguishable and worth reporting separately.
            if state.get("prompt_mode") == "hard_no_tool":
                self.resources.tool_calls_blocked += 1
                record["blocked"] = record.get("blocked", 0) + 1
            else:
                self.resources.tool_calls_executed += 1
        messages = state.get("messages") or []
        if not messages:
            return
        last = messages[-1]
        # step_state materializes the observation as the trailing user/tool message.
        if last.get("role") not in {"user", "tool"}:
            return
        content = last.get("content")
        if not isinstance(content, str) or not content:
            return
        bounded = truncate_tool_output(
            content,
            max_chars=self.config.stdout_max_chars,
            max_lines=self.config.stdout_max_lines,
            mode=self.config.truncation_mode,
        )
        if isinstance(bounded, tuple):  # tolerate a (text, meta) signature
            bounded = bounded[0]
        if bounded != content:
            last["content"] = bounded
            record["truncations"] += 1
            # The harness charges an observation's prompt tokens when it is appended, and
            # the guard runs after that, so a truncated request is billed for bytes it
            # never sends again. We do not adjust the benchmark's metric -- it is theirs,
            # and leaving it alone keeps the comparison unmodified -- but we record what
            # was removed so the size of the resulting overcharge is known rather than
            # assumed. It biases against us.
            tok = state.get("tokenizer")
            if tok is not None:
                try:
                    removed = (len(tok.encode(content, add_special_tokens=False))
                               - len(tok.encode(bounded, add_special_tokens=False)))
                except Exception:
                    removed = 0
                if removed > 0:
                    record["tokens_truncated"] = record.get("tokens_truncated", 0) + removed

    # -- reporting --------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return self.resources.snapshot()


def load_necessity_scores(path: str | None) -> dict[Any, float]:
    """Load probe probabilities keyed by task id (JSON: {task_id: p} or a list)."""
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {k if not str(k).isdigit() else int(k): float(v) for k, v in data.items()}
    scores: dict[Any, float] = {}
    for row in data:
        if isinstance(row, dict) and "id" in row:
            for key in ("probe_prob", "necessity", "p"):
                if key in row:
                    scores[row["id"]] = float(row[key])
                    break
    return scores


def calibration_scores_from_tasks(path: str, gate_weights: str | None = None) -> list[float]:
    """Score a held-out task file with the same gate the controller uses.

    Pass the benchmark's *train* split. Calibrating on the evaluation set would tune the
    operating point on the data it is scored on, which is exactly the thing the
    Probe&Prefill comparison must not do -- that method fits its probe on train.
    """
    with open(path, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    gate = LinearToolGate.from_json(gate_weights) if gate_weights and os.path.exists(gate_weights) else None
    scores = []
    for t in tasks:
        instruction = str(t.get("instruction", ""))
        feats = extract_prompt_features(instruction)
        s = gate.predict_proba(feats) * 8.0 if gate is not None else float(rule_gate_score(feats))
        if feats.get("force_tool"):
            s += 2.0
        # Same tiebreak the controller adds, or the bar would be a quantile of a coarser
        # distribution than the values compared against it and the realized admission rate
        # would not follow the requested one.
        scores.append(s + _tiebreak(instruction))
    return scores


def build_controller(
    pressure: float = 0.0,
    max_tool_turns: int = 4,
    stdout_max_chars: int = 512,
    stdout_max_lines: int = 20,
    gate_weights: str | None = None,
    necessity_path: str | None = None,
    necessity_threshold: float = 0.5,
    necessity_mode: str = "steer",
    context_budget_tokens: int = 0,
    calibration_tasks: str | None = None,
) -> AgentRTController:
    calib = (calibration_scores_from_tasks(calibration_tasks, gate_weights)
             if calibration_tasks else [])
    config = AgentRTConfig(
        pressure=pressure,
        max_tool_turns=max_tool_turns,
        stdout_max_chars=stdout_max_chars,
        stdout_max_lines=stdout_max_lines,
        gate_weights=gate_weights,
        necessity=load_necessity_scores(necessity_path),
        necessity_threshold=necessity_threshold,
        necessity_mode=necessity_mode,
        context_budget_tokens=context_budget_tokens,
        calibration_scores=calib,
    )
    return AgentRTController(config)
