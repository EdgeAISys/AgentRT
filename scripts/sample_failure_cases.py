#!/usr/bin/env python3
"""Sample representative failure cases from PTE JSONL traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from analyze_pte_posthoc import extract_stdout_stderr, latest_jsonl, parse_tool_arguments, row_pte


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def user_problem(row: dict[str, Any]) -> str:
    source = row.get("input", row)
    messages = source.get("messages") or source.get("prompt") or row.get("messages") or []
    for msg in messages:
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def short(text: Any, limit: int = 700) -> str:
    value = str(text or "").strip()
    value = value.replace("\r\n", "\n")
    return value if len(value) <= limit else value[:limit].rstrip() + "..."


def collect_tool_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    events = []
    tool_outputs_by_id = {
        msg.get("tool_call_id"): str(msg.get("content") or "")
        for msg in row.get("messages", [])
        if msg.get("role") == "tool"
    }
    for msg in row.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        for tool_call in msg.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            arguments = function.get("arguments")
            parsed = parse_tool_arguments(arguments)
            code = parsed.get("code") if isinstance(parsed, dict) else None
            output = tool_outputs_by_id.get(tool_call.get("id"), "")
            stdout, stderr = extract_stdout_stderr(output)
            truncation = {}
            for event in (row.get("time_stats") or {}).get("timeline", []):
                if event.get("type") != "tool_execution":
                    continue
                for detail in event.get("tools_detail") or []:
                    if detail.get("tool_call_id") == tool_call.get("id"):
                        truncation = (detail.get("metrics") or {}).get("edgepte_output_truncation") or {}
            events.append(
                {
                    "tool_name": function.get("name"),
                    "arguments": arguments,
                    "parsed_arguments_type": type(parsed).__name__,
                    "code": code,
                    "has_print": "print(" in str(code or ""),
                    "output": output,
                    "stdout": stdout,
                    "stderr": stderr,
                    "empty_stdout": stdout is not None and stdout.strip() == "",
                    "stdout_truncated": bool((truncation.get("stdout") or {}).get("truncated")),
                    "stderr_truncated": bool((truncation.get("stderr") or {}).get("truncated")),
                }
            )
    return events


def case_record(
    category: str,
    row_idx: int,
    row: dict[str, Any],
    pte: float,
    reason: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "row_idx": row_idx,
        "score": row.get("score"),
        "pte": pte,
        "reason": reason,
        "problem": user_problem(row),
        "ground_truth": row.get("ground_truth"),
        "extracted_output": row.get("extracted_output"),
        "tool_events": collect_tool_events(row),
        "response_excerpt": short(row.get("response_context") or row.get("extracted_output"), 1200),
    }


def sample_cases(jsonl_path: Path, tokenizer_path: str, gamma: float, per_category: int) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    rows = load_rows(jsonl_path)
    candidates: dict[str, list[dict[str, Any]]] = {
        "empty_stdout": [],
        "no_print": [],
        "repeated_tool_turns": [],
        "wrong_high_pte": [],
        "truncated_stdout": [],
        "budget_soft_fallback": [],
        "budget_hard_stop": [],
    }

    for row_idx, row in enumerate(rows, 1):
        pte = row_pte(row, tokenizer, gamma)["pte"]
        events = collect_tool_events(row)

        if any(event["empty_stdout"] for event in events):
            candidates["empty_stdout"].append(
                case_record("empty_stdout", row_idx, row, pte, "Tool returned empty stdout/stderr.")
            )
        if any(event["code"] and not event["has_print"] for event in events):
            candidates["no_print"].append(
                case_record("no_print", row_idx, row, pte, "Python code did not include print(...).")
            )
        tool_turns = sum(1 for msg in row.get("messages", []) if msg.get("role") == "tool")
        if tool_turns > 1:
            candidates["repeated_tool_turns"].append(
                case_record("repeated_tool_turns", row_idx, row, pte, f"Trace has {tool_turns} tool turns.")
            )
        if row.get("score") == 0 or row.get("score") == 0.0:
            candidates["wrong_high_pte"].append(
                case_record("wrong_high_pte", row_idx, row, pte, "Wrong trajectory ranked by PTE.")
            )
        if any(event["stdout_truncated"] or event["stderr_truncated"] for event in events):
            candidates["truncated_stdout"].append(
                case_record("truncated_stdout", row_idx, row, pte, "Runtime truncated tool output.")
            )
        for event in (row.get("time_stats") or {}).get("timeline", []):
            if event.get("type") != "edgepte_budget_intervention":
                continue
            detail = event.get("detail") or {}
            if detail.get("soft_fallback") or detail.get("policy") == "soft_fallback":
                candidates["budget_soft_fallback"].append(
                    case_record("budget_soft_fallback", row_idx, row, pte, "Budget guard used soft fallback.")
                )
            if detail.get("hard_stop") or detail.get("policy") == "hard_stop":
                candidates["budget_hard_stop"].append(
                    case_record("budget_hard_stop", row_idx, row, pte, "Budget guard used hard stop.")
                )

    for category in candidates:
        candidates[category].sort(key=lambda item: item["pte"], reverse=True)
        candidates[category] = candidates[category][:per_category]

    return {
        "jsonl": str(jsonl_path),
        "gamma": gamma,
        "tokenizer_path": tokenizer_path,
        "per_category": per_category,
        "cases": candidates,
    }


def to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Failure Case Samples",
        "",
        f"- JSONL: `{summary['jsonl']}`",
        f"- Gamma: `{summary['gamma']}`",
        "",
    ]
    for category, cases in summary["cases"].items():
        lines.append(f"## {category}")
        lines.append("")
        if not cases:
            lines.append("_No matching case found._")
            lines.append("")
            continue
        for case in cases:
            lines.append(
                f"### Row {case['row_idx']} | score={case['score']} | "
                f"PTE={case['pte']:.3f}"
            )
            lines.append("")
            lines.append(f"Reason: {case['reason']}")
            lines.append("")
            lines.append(f"Problem: {short(case['problem'], 500)}")
            lines.append("")
            lines.append(f"Ground truth: `{short(case['ground_truth'], 120)}`")
            lines.append("")
            lines.append(f"Extracted output: `{short(case['extracted_output'], 120)}`")
            lines.append("")
            for idx, event in enumerate(case["tool_events"], 1):
                lines.append(
                    f"- Tool {idx}: `{event['tool_name']}`, "
                    f"args_type=`{event['parsed_arguments_type']}`, "
                    f"has_print=`{event['has_print']}`, "
                    f"empty_stdout=`{event['empty_stdout']}`, "
                    f"stdout_truncated=`{event['stdout_truncated']}`"
                )
                if event["code"]:
                    lines.append("")
                    lines.append("```python")
                    lines.append(short(event["code"], 700))
                    lines.append("```")
                if event["output"]:
                    lines.append("")
                    lines.append("```text")
                    lines.append(short(event["output"], 700))
                    lines.append("```")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl-path", type=Path, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--gamma", type=float, default=0.00329)
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--print-markdown", action="store_true")
    args = parser.parse_args()

    if args.jsonl_path is None:
        if args.result_dir is None:
            parser.error("Provide --jsonl-path or --result-dir")
        args.jsonl_path = latest_jsonl(args.result_dir)

    summary = sample_cases(args.jsonl_path, args.tokenizer_path, args.gamma, args.per_category)
    markdown = to_markdown(summary)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")
    if args.print_markdown or not (args.output_json or args.output_md):
        print(markdown)


if __name__ == "__main__":
    main()
