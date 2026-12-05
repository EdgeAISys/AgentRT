"""Small-model tool router baseline (A5).

The paper argues that model self-routing cannot observe resource state and
costs an extra synchronous generation. That argument needs a measured
opponent rather than an assertion, so this baseline routes each request with a
cheap auxiliary model (for example Qwen2.5-0.5B) before the main model runs,
exactly as a cost-aware application layer would.

The decision is materialised ahead of evaluation, matching how AgentRT's own
pre-flight route is materialised, so that the two are compared on equal footing
and the router's own decision is recorded on the request as ``router_decision``.

Note that recording is all it is: the decode the router spends is written into that field
and no analysis script reads it back, so the routing baselines are not charged for it in
any reported figure. That undercharges them relative to our own pre-flight admission, which
costs no forward pass at all, so the comparison is conservative in their favour.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

ROUTER_SYSTEM_PROMPT = (
    "You are a tool-routing classifier for a math and data-analysis agent. "
    "Decide whether solving the user's request reliably requires running Python "
    "code, or whether the main model should answer directly. Consider that a "
    "tool call costs extra latency and context. Answer with exactly one word: "
    "TOOL or NOTOOL."
)

_TOOL_RE = re.compile(r"\bTOOL\b", re.IGNORECASE)
_NOTOOL_RE = re.compile(r"\bNO[\s_-]?TOOL\b", re.IGNORECASE)


@dataclass
class RouterConfig:
    """Endpoint and decode settings for the auxiliary router model."""

    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_tokens: int = 4
    temperature: float = 0.0
    timeout_s: float = 30.0
    # Route chosen when the router errors or returns something unparseable.
    # Defaults to exposing the tool so the baseline is not silently weakened.
    default_route: str = "tool-optional"

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "RouterConfig":
        defaults = cls()
        return cls(
            base_url=env.get("AGENTRT_ROUTER_BASE_URL", defaults.base_url),
            model=env.get("AGENTRT_ROUTER_MODEL", defaults.model),
            max_tokens=int(env.get("AGENTRT_ROUTER_MAX_TOKENS", defaults.max_tokens)),
            temperature=float(env.get("AGENTRT_ROUTER_TEMPERATURE", defaults.temperature)),
            timeout_s=float(env.get("AGENTRT_ROUTER_TIMEOUT_S", defaults.timeout_s)),
            default_route=env.get("AGENTRT_ROUTER_DEFAULT_ROUTE", defaults.default_route),
        )


@dataclass
class RouterDecision:
    """One routing decision plus the cost the router itself incurred."""

    route: str
    raw_response: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
    features: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "raw_response": self.raw_response,
            "router_prompt_tokens": self.prompt_tokens,
            "router_completion_tokens": self.completion_tokens,
            "router_error": self.error,
        }


def parse_route(text: str, default_route: str) -> str:
    """Map a router completion onto a policy variant name.

    NOTOOL is checked first because "NO TOOL" also contains "TOOL".
    """
    if _NOTOOL_RE.search(text or ""):
        return "no-tool"
    if _TOOL_RE.search(text or ""):
        return "tool-optional"
    return default_route


def _post_chat_completion(config: RouterConfig, user_text: str) -> dict[str, Any]:
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
    }
    request = urllib.request.Request(
        f"{config.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def decide_route(
    user_text: str,
    config: RouterConfig,
    ask: Callable[[RouterConfig, str], dict[str, Any]] | None = None,
) -> RouterDecision:
    """Ask the auxiliary model which route this request should take.

    `ask` is injectable so the routing logic can be unit-tested and replayed
    offline without a live serving endpoint.
    """
    caller = ask or _post_chat_completion
    try:
        response = caller(config, user_text)
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as exc:
        return RouterDecision(
            route=config.default_route,
            error=f"{type(exc).__name__}: {exc}",
        )

    try:
        text = response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        return RouterDecision(
            route=config.default_route,
            error=f"malformed router response: {type(exc).__name__}: {exc}",
        )

    usage = response.get("usage") or {}
    return RouterDecision(
        route=parse_route(text, config.default_route),
        raw_response=text.strip(),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )
