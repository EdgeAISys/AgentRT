"""Self-Debugging baseline (Chen, Lin, Schärli, Zhou. "Teaching Large Language
Models to Self-Debug", ICLR 2024).

The model is shown the execution result of the code it just wrote and asked to
judge whether the code is correct and, if not, to fix it. This is the published
generalisation of the retry-with-hint baseline in ``observation.py``: instead of
a fixed hint on an empty observation, the *actual* execution feedback (stdout,
stderr, exit condition) is surfaced in a separate feedback turn, and the model
may also be asked to explain its code line by line before fixing it (the
"explanation" feedback mode of the paper). No unit tests are available in our
workloads, so the "unit test" mode is not implemented.

Feedback is only issued when execution gave no usable evidence (empty stdout)
or failed (traceback / non-zero exit), for at most ``max_rounds`` rounds per
trajectory. That matches how the paper is applied in practice: a bounded
number of debugging turns after an observed failure.

Enabled per run through the environment:

    AGENTRT_BASELINE_SELF_DEBUG=1
    AGENTRT_BASELINE_SELF_DEBUG_MODE=simple|explain   (default: explain)
    AGENTRT_BASELINE_SELF_DEBUG_ROUNDS=2
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from edgepte.baselines.observation import _split_streams, is_empty_observation

# Case-sensitive on purpose: the observation envelope itself contains
# "stderr:", which must not read as an error marker.
_ERROR_RE = re.compile(
    r"Traceback \(most recent call last\)|\b[A-Za-z]*(?:Error|Exception)\b|\[Timeout\]|exit code|non-zero"
)


@dataclass
class SelfDebugConfig:
    enabled: bool = False
    mode: str = "explain"
    max_rounds: int = 2

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "SelfDebugConfig":
        enabled = env.get("AGENTRT_BASELINE_SELF_DEBUG", "0").lower() in {"1", "true", "yes", "on"}
        mode = env.get("AGENTRT_BASELINE_SELF_DEBUG_MODE", "explain").lower().strip()
        if mode not in {"simple", "explain"}:
            mode = "explain"
        return cls(
            enabled=enabled,
            mode=mode,
            max_rounds=int(env.get("AGENTRT_BASELINE_SELF_DEBUG_ROUNDS", "2") or 0),
        )


@dataclass
class SelfDebugState:
    rounds_used: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)


def classify_observation(observation: str) -> str:
    """Return ``ok``, ``empty`` or ``error`` for a tool observation string."""
    text = observation or ""
    if text.startswith("Error"):
        return "error"
    streams = _split_streams(text)
    if streams is None:
        if _ERROR_RE.search(text):
            return "error"
        return "empty" if is_empty_observation(text) else "ok"
    stdout, stderr = streams
    # A non-empty stderr with nothing on stdout is a failed run; stderr with
    # an explicit exception marker is a failure even if something printed.
    if stderr.strip() and (not stdout.strip() or _ERROR_RE.search(stderr)):
        return "error"
    if not stdout.strip():
        return "empty"
    return "ok"


def _execution_summary(observation: str) -> str:
    streams = _split_streams(observation or "")
    if streams is None:
        return (observation or "").strip() or "(no output)"
    stdout, stderr = streams
    parts = []
    parts.append("stdout:\n" + (stdout.strip() or "(empty)"))
    parts.append("stderr:\n" + (stderr.strip() or "(empty)"))
    return "\n".join(parts)


def feedback_message(observation: str, code: str | None, mode: str = "explain") -> dict[str, str]:
    """Build the Self-Debugging feedback turn for a failed or empty execution.

    ``simple`` reproduces the paper's simple feedback: show the execution
    result and ask whether the code is correct. ``explain`` adds the
    explanation step: explain the code line by line, then fix it.
    """
    summary = _execution_summary(observation)
    kind = classify_observation(observation)
    if kind == "empty":
        outcome = "The code ran without error but printed nothing, so no result was observed."
    elif kind == "error":
        outcome = "The code failed to run correctly."
    else:
        outcome = "The code ran."
    lines = [
        f"Execution feedback: {outcome}",
        summary,
    ]
    if mode == "explain":
        lines.append(
            "Explain the code you wrote line by line, identify what is wrong or "
            "missing (for example a missing print of the value you need), then "
            "write a corrected program and call the tool again."
        )
    else:
        lines.append(
            "Is the code above correct? If not, fix it and call the tool again."
        )
    return {"role": "user", "content": "\n\n".join(lines)}


def should_debug(config: SelfDebugConfig, state: SelfDebugState, observation: str) -> bool:
    if not config.enabled or state.rounds_used >= config.max_rounds:
        return False
    return classify_observation(observation) in {"empty", "error"}


def apply_self_debug(
    config: SelfDebugConfig,
    state: SelfDebugState,
    tool_messages: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
) -> dict[str, str] | None:
    """Return a feedback turn if the last tool batch warrants one, else None."""
    if not config.enabled or not tool_messages:
        return None
    # Debug the last failed observation of the batch.
    for msg, call in zip(reversed(tool_messages), reversed(tool_calls)):
        obs = str(msg.get("content") or "")
        if should_debug(config, state, obs):
            code = None
            try:
                import json

                args = json.loads(call["function"]["arguments"])
                code = args.get("code") if isinstance(args, dict) else None
            except Exception:
                code = None
            state.rounds_used += 1
            record = {
                "round": state.rounds_used,
                "kind": classify_observation(obs),
                "mode": config.mode,
                "tool_call_id": msg.get("tool_call_id"),
            }
            state.records.append(record)
            return feedback_message(obs, code, config.mode)
    return None
