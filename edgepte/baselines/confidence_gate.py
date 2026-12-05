"""Confidence-triggered tool gating (FLARE: Jiang et al., EMNLP 2023; DRAGIN:
Su et al., ACL 2024).

Both retrieval papers let the model first generate a tentative answer and
consult the external source only when the model's own token-level confidence
in that answer is low. Applied to tool use this is the strongest training-free
"let the model decide" baseline that does *not* need hidden states (contrast
Probe&Prefill): the gate is the probability mass the model assigns to its own
direct answer.

Protocol, per request:
  1. Direct pass: call the model with tools disabled and ``logprobs`` on.
  2. Compute a confidence statistic over the generated tokens
     (FLARE uses the minimum token probability; DRAGIN uses an entropy-based
     signal, so ``min``, ``mean`` and ``entropy`` are all offered).
  3. If confidence >= tau, accept the direct answer. Otherwise discard it and
     run the ordinary tool-enabled trajectory. The direct pass is always
     charged to the request (latency and tokens) because that is the cost the
     method really pays.

Environment:

    AGENTRT_BASELINE_CONFIDENCE_GATE=1
    AGENTRT_BASELINE_CONFIDENCE_TAU=0.6        # threshold on the statistic
    AGENTRT_BASELINE_CONFIDENCE_STAT=min       # min | mean | entropy
    AGENTRT_BASELINE_CONFIDENCE_MAX_TOKENS=512 # direct-pass generation budget
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class ConfidenceGateConfig:
    enabled: bool = False
    tau: float = 0.6
    stat: str = "min"
    max_tokens: int = 512

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "ConfidenceGateConfig":
        enabled = env.get("AGENTRT_BASELINE_CONFIDENCE_GATE", "0").lower() in {"1", "true", "yes", "on"}
        stat = env.get("AGENTRT_BASELINE_CONFIDENCE_STAT", "min").lower().strip()
        if stat not in {"min", "mean", "entropy"}:
            stat = "min"
        return cls(
            enabled=enabled,
            tau=float(env.get("AGENTRT_BASELINE_CONFIDENCE_TAU", "0.6")),
            stat=stat,
            max_tokens=int(env.get("AGENTRT_BASELINE_CONFIDENCE_MAX_TOKENS", "512")),
        )


def token_logprobs_from_choice(choice: dict[str, Any]) -> list[float]:
    """Extract per-token logprobs from an OpenAI-style choice dict."""
    logprobs = choice.get("logprobs") or {}
    content = logprobs.get("content") or []
    out: list[float] = []
    for entry in content:
        value = entry.get("logprob") if isinstance(entry, dict) else None
        if value is None:
            continue
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            continue
    return out


def confidence_from_logprobs(logprobs: list[float], stat: str = "min") -> float:
    """Map token logprobs to a confidence in [0, 1]; higher is more confident."""
    if not logprobs:
        return 0.0
    probs = [math.exp(min(lp, 0.0)) for lp in logprobs]
    if stat == "mean":
        return sum(probs) / len(probs)
    if stat == "entropy":
        # Mean binary-ish entropy of the chosen token; mapped so that 1 means
        # fully confident. Without top-k alternatives only the chosen token's
        # probability is available, so use its self-information.
        ent = -sum(math.log(max(p, 1e-12)) for p in probs) / len(probs)
        return 1.0 / (1.0 + ent)
    return min(probs)


@dataclass
class ConfidenceDecision:
    accept_direct: bool
    confidence: float
    stat: str
    tau: float
    n_tokens: int

    def to_record(self) -> dict[str, Any]:
        return {
            "accept_direct": self.accept_direct,
            "confidence": round(self.confidence, 6),
            "stat": self.stat,
            "tau": self.tau,
            "n_tokens": self.n_tokens,
        }


def decide(config: ConfidenceGateConfig, choice: dict[str, Any]) -> ConfidenceDecision:
    lps = token_logprobs_from_choice(choice)
    conf = confidence_from_logprobs(lps, config.stat)
    return ConfidenceDecision(
        accept_direct=bool(lps) and conf >= config.tau,
        confidence=conf,
        stat=config.stat,
        tau=config.tau,
        n_tokens=len(lps),
    )
