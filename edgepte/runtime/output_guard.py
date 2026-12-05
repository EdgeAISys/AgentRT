"""Runtime output bounding for tool responses."""

from __future__ import annotations

from typing import Any


def _truncate_chars(text: str, max_chars: int, mode: str) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    marker = f"\n...[truncated {len(text) - max_chars} chars]...\n"
    if len(marker) >= max_chars:
        return text[:max_chars]

    if mode == "head":
        return text[: max_chars - len(marker)] + marker
    if mode == "tail":
        return marker + text[-(max_chars - len(marker)) :]

    head_budget = (max_chars - len(marker)) // 2
    tail_budget = max_chars - len(marker) - head_budget
    return text[:head_budget] + marker + text[-tail_budget:]


def truncate_tool_output(
    text: str,
    max_chars: int = 0,
    max_lines: int = 0,
    mode: str = "head_tail",
) -> tuple[str, dict[str, Any]]:
    """Return bounded tool output plus metrics for hardware/context accounting."""
    text = text or ""
    original_chars = len(text)
    original_lines = len(text.splitlines())
    truncated = False
    out = text

    if max_lines > 0:
        lines = out.splitlines(keepends=True)
        if len(lines) > max_lines:
            omitted = len(lines) - max_lines
            if mode == "tail":
                out = f"...[truncated {omitted} lines]...\n" + "".join(lines[-max_lines:])
            elif mode == "head":
                out = "".join(lines[:max_lines]) + f"\n...[truncated {omitted} lines]..."
            else:
                head_count = max_lines // 2
                tail_count = max_lines - head_count
                out = (
                    "".join(lines[:head_count])
                    + f"\n...[truncated {omitted} lines]...\n"
                    + "".join(lines[-tail_count:])
                )
            truncated = True

    if max_chars > 0 and len(out) > max_chars:
        out = _truncate_chars(out, max_chars, mode)
        truncated = True

    return out, {
        "original_chars": original_chars,
        "returned_chars": len(out),
        "original_lines": original_lines,
        "returned_lines": len(out.splitlines()),
        "max_chars": max_chars,
        "max_lines": max_lines,
        "mode": mode,
        "truncated": truncated,
    }
