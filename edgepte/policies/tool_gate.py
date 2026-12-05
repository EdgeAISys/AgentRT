"""Prompt-level tool utility features and lightweight gating policies."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


COMPLEXITY_KEYWORDS = {
    "calculate",
    "compute",
    "evaluate",
    "solve",
    "equation",
    "system",
    "polynomial",
    "probability",
    "expected",
    "variance",
    "integral",
    "derivative",
    "matrix",
    "determinant",
    "vector",
    "coordinate",
    "distance",
    "angle",
    "circle",
    "triangle",
    "roots",
    "modulo",
    "remainder",
    "sequence",
    "sum",
    "product",
    "factor",
    "prime",
    "integer",
}

HIGH_UTILITY_KEYWORDS = {
    "matrix",
    "determinant",
    "integral",
    "derivative",
    "probability",
    "system",
}

EXACT_COMPUTATION_PATTERNS = {
    "binomial_sum": r"\bc\(\s*\d+\s*,\s*k\s*\)|\\binom|combination|binomial",
    "determinant": r"determinant|matrix|\bentry\b|product\s+ab",
    "modular_arithmetic": r"modulo|mod\b|remainder|divided by",
    "large_power": r"\^\(|\)\^\(|power|exponent",
    "gcd_lcm": r"\bgcd\b|\blcm\b",
    "recurrence": r"recurrence|a_\{?n\}?|a_n|define\s+a_",
    "fraction_sum": r"reduced fraction|exact fraction|\b\d+/\d+\b",
    "long_sum": r"sum_\{|\\sum|sum\s+of|sum\s+all",
    "enumeration": r"for every integer|from 0 to|from 1 to|list\(range",
}

OUTPUT_RISK_PATTERNS = {
    "huge_list": r"list\(range|print\s+a\s+nested|nested python list",
    "many_lines": r"one line per|for every integer",
    "long_string": r"repeated\s+\d+\s+times|string .* repeated",
    "huge_json": r"json-like dictionary|dictionary with keys",
    "stderr_spam": r"stderr|progress messages",
    "audit_printout": r"audit trail|audit printout",
}


def get_user_text(item: dict[str, Any]) -> str:
    """Return concatenated user text from a dataset item."""
    messages = item.get("messages") or item.get("prompt") or []
    return "\n".join(str(msg.get("content") or "") for msg in messages if msg.get("role") == "user")


def extract_prompt_features(problem: str) -> dict[str, Any]:
    """Extract cheap static features for tool utility prediction."""
    lower = problem.lower()
    digit_count = sum(ch.isdigit() for ch in problem)
    integers = re.findall(r"\d+", problem)
    integer_values = []
    for value in integers:
        try:
            integer_values.append(int(value))
        except ValueError:
            pass
    large_integer_count = sum(len(value) >= 4 for value in integers)
    huge_integer_count = sum(len(value) >= 8 for value in integers)
    max_integer_digits = max((len(value) for value in integers), default=0)
    operator_count = sum(problem.count(op) for op in ["+", "-", "*", "/", "^", "=", "\\frac", "\\sqrt"])
    latex_marker_count = sum(problem.count(mark) for mark in ["\\", "$", "{", "}"])
    keyword_hits = sorted(keyword for keyword in COMPLEXITY_KEYWORDS if keyword in lower)
    high_utility_hits = sorted(keyword for keyword in HIGH_UTILITY_KEYWORDS if keyword in keyword_hits)
    exact_tool_hits = sorted(
        name for name, pattern in EXACT_COMPUTATION_PATTERNS.items() if re.search(pattern, lower)
    )
    output_risk_hits = sorted(
        name for name, pattern in OUTPUT_RISK_PATTERNS.items() if re.search(pattern, lower)
    )
    matrix_literal_count = lower.count("[[")
    arithmetic_density = (digit_count + operator_count) / max(len(problem), 1)

    exact_tool_score = 0
    exact_tool_score += min(len(exact_tool_hits), 4)
    exact_tool_score += 1 if large_integer_count >= 2 else 0
    exact_tool_score += 1 if huge_integer_count >= 1 else 0
    exact_tool_score += 1 if matrix_literal_count > 0 else 0
    exact_tool_score += 1 if arithmetic_density >= 0.16 else 0

    output_risk_score = len(output_risk_hits)
    force_tool = exact_tool_score >= 2 or (
        exact_tool_score >= 1 and (max_integer_digits >= 6 or operator_count >= 6)
    )

    return {
        "char_len": len(problem),
        "digit_count": digit_count,
        "large_integer_count": large_integer_count,
        "huge_integer_count": huge_integer_count,
        "max_integer_digits": max_integer_digits,
        "operator_count": operator_count,
        "latex_marker_count": latex_marker_count,
        "keyword_hit_count": len(keyword_hits),
        "keyword_hits": keyword_hits,
        "high_utility_hit_count": len(high_utility_hits),
        "high_utility_hits": high_utility_hits,
        "exact_tool_hit_count": len(exact_tool_hits),
        "exact_tool_hits": exact_tool_hits,
        "exact_tool_score": exact_tool_score,
        "output_risk_hit_count": len(output_risk_hits),
        "output_risk_hits": output_risk_hits,
        "output_risk_score": output_risk_score,
        "matrix_literal_count": matrix_literal_count,
        "arithmetic_density": arithmetic_density,
        "force_tool": force_tool,
        "output_guard_recommended": output_risk_score > 0,
    }


def rule_gate_score(features: dict[str, Any]) -> int:
    """Compute the original auditable heuristic gate score."""
    score = 0
    score += 1 if features["char_len"] >= 260 else 0
    score += 1 if features["digit_count"] >= 8 else 0
    score += 1 if features["operator_count"] >= 6 else 0
    score += 1 if features["latex_marker_count"] >= 16 else 0
    score += 1 if features["keyword_hit_count"] >= 2 else 0
    score += 1 if features["high_utility_hit_count"] > 0 else 0
    score += min(int(features.get("exact_tool_score", 0)), 3)
    score += 1 if features.get("output_guard_recommended") else 0
    return score


def rule_gate(problem: str, threshold: int = 3) -> dict[str, Any]:
    """Return a rule-based gate decision and its feature record."""
    features = extract_prompt_features(problem)
    score = rule_gate_score(features)
    features = dict(features)
    features["gate_score"] = score
    features["enable_tool"] = score >= threshold or bool(features.get("force_tool"))
    features["gate_type"] = "rule"
    features["threshold"] = threshold
    return features


@dataclass
class LinearToolGate:
    """Tiny logistic gate loaded from JSON weights.

    JSON format:
      {
        "bias": -1.2,
        "threshold": 0.5,
        "weights": {"char_len": 0.01, "digit_count": 0.2}
      }
    """

    weights: dict[str, float]
    bias: float = 0.0
    threshold: float = 0.5

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearToolGate":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights={str(k): float(v) for k, v in data.get("weights", {}).items()},
            bias=float(data.get("bias", 0.0)),
            threshold=float(data.get("threshold", 0.5)),
        )

    def predict_proba(self, features: dict[str, Any]) -> float:
        z = self.bias
        for key, weight in self.weights.items():
            value = features.get(key, 0.0)
            if isinstance(value, (int, float)):
                z += weight * float(value)
        return 1.0 / (1.0 + math.exp(-z))

    def decide(self, problem: str) -> dict[str, Any]:
        features = extract_prompt_features(problem)
        probability = self.predict_proba(features)
        hybrid_gate = os.getenv("AGENTRT_HYBRID_GATE", "1").lower() in {"1", "true", "yes", "on"}
        features = dict(features)
        features["tool_utility_probability"] = probability
        features["learned_enable_tool"] = probability >= self.threshold
        features["hybrid_gate"] = hybrid_gate
        features["enable_tool"] = probability >= self.threshold or (
            hybrid_gate and bool(features.get("force_tool"))
        )
        features["gate_type"] = "linear"
        features["threshold"] = self.threshold
        return features


def decide_tool_gate(problem: str, model_path: str | None = None, threshold: int = 3) -> dict[str, Any]:
    """Dispatch to a learned linear gate if weights exist, else the rule gate."""
    if model_path:
        path = Path(model_path)
        if path.exists():
            return LinearToolGate.from_json(path).decide(problem)
    return rule_gate(problem, threshold=threshold)
