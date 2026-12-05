"""Budget-aware circuit breaker for tool-integrated reasoning trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class BudgetConfig:
    enabled: bool = False
    fallback_policy: str = "soft_fallback"
    max_tool_turns: int | None = None
    max_tool_calls: int | None = None
    max_llm_latency_s: float | None = None
    max_tool_latency_s: float | None = None
    max_assistant_turns: int | None = None

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "BudgetConfig":
        def int_or_none(name: str) -> int | None:
            value = env.get(name)
            return int(value) if value not in {None, ""} else None

        def float_or_none(name: str) -> float | None:
            value = env.get(name)
            return float(value) if value not in {None, ""} else None

        enabled = env.get("EDGEPTE_BUDGET_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
        fallback_policy = env.get("EDGEPTE_BUDGET_POLICY", "soft_fallback").lower().strip()
        if fallback_policy not in {"soft_fallback", "hard_stop"}:
            fallback_policy = "soft_fallback"
        return cls(
            enabled=enabled,
            fallback_policy=fallback_policy,
            max_tool_turns=int_or_none("EDGEPTE_MAX_TOOL_TURNS"),
            max_tool_calls=int_or_none("EDGEPTE_MAX_TOOL_CALLS"),
            max_llm_latency_s=float_or_none("EDGEPTE_MAX_LLM_LATENCY_S"),
            max_tool_latency_s=float_or_none("EDGEPTE_MAX_TOOL_LATENCY_S"),
            max_assistant_turns=int_or_none("EDGEPTE_MAX_ASSISTANT_TURNS_RUNTIME"),
        )


@dataclass
class BudgetDecision:
    stop_tools: bool
    reasons: list[str]
    policy: str = "soft_fallback"
    soft_fallback: bool = False
    hard_stop: bool = False

    def to_record(self) -> dict[str, Any]:
        return {
            "stop_tools": self.stop_tools,
            "reasons": self.reasons,
            "policy": self.policy,
            "soft_fallback": self.soft_fallback,
            "hard_stop": self.hard_stop,
        }


class BudgetWatchdog:
    """Simple trajectory budget guard.

    This module intentionally uses metrics already available inside the
    evaluator loop, making it cheap enough to run online.
    """

    def __init__(self, config: BudgetConfig):
        self.config = config
        self.tool_turns = 0
        self.tool_calls = 0
        self.llm_latency_s = 0.0
        self.tool_latency_s = 0.0
        self.assistant_turns = 0
        self.tripped = False
        self.reasons: list[str] = []

    def observe_llm(self, latency_s: float, assistant_turns: int) -> BudgetDecision:
        self.llm_latency_s += latency_s
        self.assistant_turns = assistant_turns
        return self._check()

    def observe_tools(self, tool_turns: int, tool_calls: int, latency_s: float) -> BudgetDecision:
        self.tool_turns += tool_turns
        self.tool_calls += tool_calls
        self.tool_latency_s += latency_s
        return self._check()

    def _check(self) -> BudgetDecision:
        if not self.config.enabled:
            return BudgetDecision(False, [], policy=self.config.fallback_policy)

        if self.tripped:
            return BudgetDecision(False, self.reasons, policy=self.config.fallback_policy)

        reasons = []
        if self.config.max_tool_turns is not None and self.tool_turns >= self.config.max_tool_turns:
            reasons.append(f"tool_turns>={self.config.max_tool_turns}")
        if self.config.max_tool_calls is not None and self.tool_calls >= self.config.max_tool_calls:
            reasons.append(f"tool_calls>={self.config.max_tool_calls}")
        if self.config.max_llm_latency_s is not None and self.llm_latency_s >= self.config.max_llm_latency_s:
            reasons.append(f"llm_latency_s>={self.config.max_llm_latency_s}")
        if self.config.max_tool_latency_s is not None and self.tool_latency_s >= self.config.max_tool_latency_s:
            reasons.append(f"tool_latency_s>={self.config.max_tool_latency_s}")
        if self.config.max_assistant_turns is not None and self.assistant_turns >= self.config.max_assistant_turns:
            reasons.append(f"assistant_turns>={self.config.max_assistant_turns}")

        if reasons:
            self.tripped = True
            self.reasons = reasons
            return BudgetDecision(
                True,
                reasons,
                policy=self.config.fallback_policy,
                soft_fallback=self.config.fallback_policy == "soft_fallback",
                hard_stop=self.config.fallback_policy == "hard_stop",
            )
        return BudgetDecision(False, [], policy=self.config.fallback_policy)

    def intervention_message(self) -> dict[str, str]:
        reason_text = ", ".join(self.reasons) if self.reasons else "runtime budget exhausted"
        return {
            "role": "user",
            "content": (
                "EdgePTE runtime budget guard: compute budget is exhausted "
                f"({reason_text}). Do not call external tools again. Use the "
                "current context, finish immediately, and put the final answer "
                "in \\boxed{}."
            ),
        }
