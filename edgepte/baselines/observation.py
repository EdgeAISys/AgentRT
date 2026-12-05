"""Framework-level observation baselines (A2 retry-with-hint, A3 compaction).

Both act on the tool observation *after* execution and *before* it is appended
to the message list, which is the only interposition point a stock agent
framework such as LangChain or AutoGen actually exposes. Neither one parses the
payload, re-executes anything, or consults resource state, so they are strictly
weaker than AgentRT's in-flight stage while still being much stronger than
handing the model a bare empty observation.

Enabled per-run through the environment so a policy variant is a configuration,
not a code change:

    AGENTRT_BASELINE_RETRY_HINT=1        # A2
    AGENTRT_BASELINE_COMPACT_CHARS=512   # A3 (0 disables)
    AGENTRT_BASELINE_COMPACT_LINES=20    # A3 (0 disables)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Matches the observation shape emitted by tools/python_tool.py:
#   "stdout:\n<...>\nstderr:\n<...>"
# tools/python_tool.py builds the envelope as
#   f"stdout:\n{stdout}\nstderr:\n{stderr}".strip()
# so when stderr is empty the observation ends with a bare "stderr:" and the
# trailing newline is gone. The stderr group is therefore optional; without
# that, every empty-stderr observation failed to parse and the empty-stdout
# baselines never fired.
_STREAM_RE = re.compile(r"^stdout:\n(?P<stdout>.*?)\nstderr:(?:\n(?P<stderr>.*))?$", re.DOTALL)

RETRY_HINT = (
    "The tool call executed successfully but produced no output on stdout or "
    "stderr, so it returned no evidence. This usually means the code computed a "
    "value without calling print(). Rewrite the code so that every value you "
    "need to observe is passed to print(), then call the tool again."
)

_TRUNCATION_NOTE = "...[observation compacted by the agent framework]..."


def _split_streams(observation: str) -> tuple[str, str] | None:
    match = _STREAM_RE.match((observation or "").strip())
    if match is None:
        return None
    return match.group("stdout"), match.group("stderr") or ""


def is_empty_observation(observation: str) -> bool:
    """True when the tool succeeded but returned nothing usable.

    Falls back to a whole-string check for tools that do not use the
    stdout/stderr envelope (typed sidecars, table queries, and similar).
    """
    streams = _split_streams(observation)
    if streams is None:
        return not (observation or "").strip()
    stdout, stderr = streams
    return not stdout.strip() and not stderr.strip()


def retry_hint_for(observation: str) -> str:
    """Return the observation a retry-with-hint framework would surface."""
    return RETRY_HINT if is_empty_observation(observation) else observation


def compact_observation(
    observation: str, max_chars: int = 0, max_lines: int = 0
) -> tuple[str, dict[str, Any]]:
    """Unconditionally shorten a long observation, head-biased.

    Unlike AgentRT's output guard this is not driven by a budget and does not
    record a per-stream accounting; it is the blunt "just summarise the tool
    output before appending it" practice, applied to every call.
    """
    text = observation or ""
    original_chars = len(text)
    original_lines = len(text.splitlines())
    compacted = False

    if max_lines > 0:
        lines = text.splitlines()
        if len(lines) > max_lines:
            omitted = len(lines) - max_lines
            text = "\n".join(lines[:max_lines]) + f"\n{_TRUNCATION_NOTE} ({omitted} lines)"
            compacted = True

    if max_chars > 0 and len(text) > max_chars:
        # A budget too small to hold the note is spent on payload, not on the
        # note, so the result never exceeds max_chars.
        if max_chars <= len(_TRUNCATION_NOTE):
            text = text[:max_chars]
        else:
            text = text[: max_chars - len(_TRUNCATION_NOTE)] + _TRUNCATION_NOTE
        compacted = True

    return text, {
        "original_chars": original_chars,
        "returned_chars": len(text),
        "original_lines": original_lines,
        "returned_lines": len(text.splitlines()),
        "max_chars": max_chars,
        "max_lines": max_lines,
        "compacted": compacted,
    }


@dataclass
class ObservationBaselineConfig:
    """Which framework-level observation baselines are active for this run."""

    retry_hint: bool = False
    compact_max_chars: int = 0
    compact_max_lines: int = 0

    @property
    def enabled(self) -> bool:
        return self.retry_hint or self.compact_max_chars > 0 or self.compact_max_lines > 0

    @classmethod
    def from_env(cls, env: dict[str, str]) -> "ObservationBaselineConfig":
        def int_or_zero(name: str) -> int:
            value = env.get(name)
            try:
                return max(int(value), 0)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return 0

        truthy = {"1", "true", "yes", "on"}
        return cls(
            retry_hint=env.get("AGENTRT_BASELINE_RETRY_HINT", "0").lower() in truthy,
            compact_max_chars=int_or_zero("AGENTRT_BASELINE_COMPACT_CHARS"),
            compact_max_lines=int_or_zero("AGENTRT_BASELINE_COMPACT_LINES"),
        )


def apply_observation_baselines(
    observation: str, config: ObservationBaselineConfig
) -> tuple[str, dict[str, Any]]:
    """Apply the active baselines in the order a framework would.

    Retry-hint runs first: once an empty observation has been replaced by the
    hint there is nothing left to compact.
    """
    record: dict[str, Any] = {"retry_hint_applied": False, "compaction": None}
    text = observation or ""

    if config.retry_hint and is_empty_observation(text):
        record["retry_hint_applied"] = True
        return RETRY_HINT, record

    if config.compact_max_chars > 0 or config.compact_max_lines > 0:
        text, metrics = compact_observation(
            text, config.compact_max_chars, config.compact_max_lines
        )
        record["compaction"] = metrics

    return text, record
