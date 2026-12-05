"""PruneTIR-style inference-time tool-call control (Zhang et al., "PruneTIR:
Inference-Time Tool Call Pruning for Effective yet Efficient Tool-Integrated
Reasoning", arXiv 2605.09931, May 2026).

The paper's three components, reproduced from its description (no code was
released):

* Success-triggered pruning: once a later tool call succeeds, earlier
  erroneous tool calls and their feedback are removed from the working
  context, so the model stops re-reading failed attempts.
* Stuck-triggered resampling: when the model keeps producing erroneous calls
  for ``stuck_after`` consecutive tool turns, the last erroneous turn is
  discarded and regenerated with sampling (temperature > 0) up to
  ``resample_max`` times.
* Retry-triggered tool suspension: if resampling does not produce a
  successful call, tools are suspended for the rest of the trajectory and the
  model is asked to finish from context.

This is the closest published inference-time competitor to AgentRT's budget
watchdog, but it reasons about *error outcomes* of calls the model already
made, not about admission or resource state. Enabled through the environment:

    AGENTRT_BASELINE_PRUNETIR=1
    AGENTRT_BASELINE_PRUNETIR_STUCK_AFTER=2
    AGENTRT_BASELINE_PRUNETIR_RESAMPLE_MAX=2
    AGENTRT_BASELINE_PRUNETIR_RESAMPLE_TEMPERATURE=0.7
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from edgepte.baselines.self_debug import classify_observation


@dataclass
class PruneTIRConfig:
    enabled: bool = False
    stuck_after: int = 2
    resample_max: int = 2
    resample_temperature: float = 0.7

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "PruneTIRConfig":
        enabled = env.get("AGENTRT_BASELINE_PRUNETIR", "0").lower() in {"1", "true", "yes", "on"}
        return cls(
            enabled=enabled,
            stuck_after=int(env.get("AGENTRT_BASELINE_PRUNETIR_STUCK_AFTER", "2")),
            resample_max=int(env.get("AGENTRT_BASELINE_PRUNETIR_RESAMPLE_MAX", "2")),
            resample_temperature=float(env.get("AGENTRT_BASELINE_PRUNETIR_RESAMPLE_TEMPERATURE", "0.7")),
        )


@dataclass
class PruneTIRAction:
    kind: str  # none | prune | resample | suspend
    pruned_segments: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {"kind": self.kind, "pruned_segments": self.pruned_segments, **self.detail}


@dataclass
class _Segment:
    """One assistant tool-call turn plus its tool observations."""

    start: int  # index of the assistant message in ``messages``
    end: int    # index one past the last tool message
    outcome: str  # ok | error | empty


class PruneTIRController:
    def __init__(self, config: PruneTIRConfig):
        self.config = config
        self.segments: list[_Segment] = []
        self.consecutive_errors = 0
        self.resamples_used = 0
        self.suspended = False
        self.records: list[dict[str, Any]] = []

    @staticmethod
    def batch_outcome(tool_messages: list[dict[str, Any]]) -> str:
        kinds = [classify_observation(str(m.get("content") or "")) for m in tool_messages]
        if not kinds:
            return "ok"
        if all(k == "ok" for k in kinds):
            return "ok"
        if any(k == "error" for k in kinds):
            return "error"
        return "empty"

    def observe(
        self,
        messages: list[dict[str, Any]],
        assistant_index: int,
        tool_messages: list[dict[str, Any]],
        segment_end: int | None = None,
    ) -> PruneTIRAction:
        """Register the latest tool turn and decide what to do with the context.

        ``messages`` is mutated in place when pruning or resampling.
        ``segment_end`` is the index one past the last observation message
        (defaults to one tool message per call; ToolRL folds a batch into a
        single ``<obs>`` turn, so the evaluator passes ``len(messages)``).
        """
        if not self.config.enabled:
            return PruneTIRAction("none")

        outcome = self.batch_outcome(tool_messages)
        end = segment_end if segment_end is not None else assistant_index + 1 + len(tool_messages)
        seg = _Segment(start=assistant_index, end=end, outcome=outcome)
        self.segments.append(seg)

        if outcome == "ok":
            self.consecutive_errors = 0
            pruned = self._prune_failed_before(messages, seg)
            action = PruneTIRAction("prune" if pruned else "none", pruned_segments=pruned)
            if pruned:
                self.records.append(action.to_record())
            return action

        self.consecutive_errors += 1
        if self.consecutive_errors >= self.config.stuck_after:
            if self.resamples_used < self.config.resample_max:
                self.resamples_used += 1
                # Discard the stuck turn so the model regenerates it.
                del messages[seg.start:seg.end]
                self.segments.pop()
                self.consecutive_errors -= 1
                action = PruneTIRAction(
                    "resample",
                    detail={"resample_index": self.resamples_used, "temperature": self.config.resample_temperature},
                )
                self.records.append(action.to_record())
                return action
            self.suspended = True
            action = PruneTIRAction("suspend", detail={"after_resamples": self.resamples_used})
            self.records.append(action.to_record())
            return action
        return PruneTIRAction("none")

    def _prune_failed_before(self, messages: list[dict[str, Any]], success: _Segment) -> int:
        """Remove every failed segment that precedes ``success``; return count."""
        failed = [s for s in self.segments if s is not success and s.outcome != "ok" and s.end <= success.start]
        if not failed:
            return 0
        removed = 0
        # Delete from the back so earlier indices stay valid.
        for s in sorted(failed, key=lambda x: x.start, reverse=True):
            del messages[s.start:s.end]
            width = s.end - s.start
            for other in self.segments:
                if other.start > s.start:
                    other.start -= width
                    other.end -= width
            self.segments.remove(s)
            removed += 1
        return removed

    def suspension_message(self) -> dict[str, str]:
        return {
            "role": "user",
            "content": (
                "Tool access has been suspended after repeated failed tool calls. "
                "Do not call tools again. Reason from the information already in "
                "context and give the final answer in \\boxed{}."
            ),
        }
