#!/usr/bin/env python3
"""Post-hoc diagnostics for PTE JSONL evaluation traces."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


PATTERN_LABELS = {
    "format_collapse": "tool format collapse (arguments not JSON object)",
    "missing_code_args": "missing code in parsed arguments",
    "missing_code_errors": "runtime Missing parameter 'code'",
    "empty_stdout": "empty stdout after tool execution",
    "no_print_arg_calls": "valid python code without print()",
    "unknown_tool": "unknown/non-python tool name",
    "tool_stderr": "tool execution produced stderr",
    "registered_tool_error": "registered tool returned an error",
    "repeated_tool_turns": "rows with repeated tool turns",
    "edgepte_linter_repaired": "EdgePTE linter repaired a tool call",
    "edgepte_linter_rejected": "EdgePTE linter rejected a tool call",
    "edgepte_empty_stdout_repaired": "EdgePTE re-executed after empty stdout",
    "edgepte_budget_interventions": "EdgePTE budget watchdog intervened",
    "edgepte_budget_soft_fallbacks": "EdgePTE budget watchdog used soft fallback",
    "edgepte_budget_hard_stops": "EdgePTE budget watchdog used hard stop",
    "stdout_truncated": "EdgePTE truncated tool stdout",
    "stderr_truncated": "EdgePTE truncated tool stderr",
    "agentrt_table_adapter_calls": "AgentRT typed table adapter calls",
    "agentrt_table_adapter_malformed_query": "AgentRT typed table adapter malformed queries",
    "agentrt_table_adapter_ok": "AgentRT typed table adapter successful executions",
    "agentrt_filelog_adapter_calls": "AgentRT typed file/log adapter calls",
    "agentrt_filelog_adapter_ok": "AgentRT typed file/log adapter successful executions",
    "agentrt_api_adapter_calls": "AgentRT typed API adapter calls",
    "agentrt_api_adapter_ok": "AgentRT typed API adapter successful executions",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def latest_jsonl(result_dir: Path) -> Path:
    matches = sorted(result_dir.glob("*/eval_results_*.jsonl"))
    if not matches:
        raise FileNotFoundError(f"No eval_results_*.jsonl found under {result_dir}")
    return matches[-1]


def parse_tool_arguments(arguments: Any) -> Any:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    return arguments


def is_correct(score: Any) -> bool:
    return score == 1 or score == 1.0


def extract_stdout_stderr(content: str) -> tuple[str | None, str | None]:
    marker1 = "stdout:\n"
    marker2_options = ["\n\nstderr:", "\nstderr:"]
    marker2 = next((marker for marker in marker2_options if marker in content), None)
    if content.startswith(marker1) and marker2:
        stdout = content[len(marker1) : content.index(marker2)]
        stderr = content[content.index(marker2) + len(marker2) :]
        return stdout, stderr
    return None, None


def token_len(tokenizer: Any, text: Any) -> int:
    return len(tokenizer.encode(str(text or ""), add_special_tokens=False))


def row_pte(row: dict[str, Any], tokenizer: Any, gamma: float) -> dict[str, float]:
    history_tokens = 0
    prefill_tokens = 0.0
    weighted_decode_tokens = 0.0
    decode_tokens = 0.0
    assistant_steps = 0

    for msg in row.get("messages", []):
        role = msg.get("role")
        num_tokens = token_len(tokenizer, msg.get("content", "")) + token_len(
            tokenizer, msg.get("reasoning_content", "")
        )
        if role == "assistant":
            prefill_tokens += history_tokens
            weighted_decode_tokens += history_tokens * num_tokens
            decode_tokens += num_tokens
            assistant_steps += 1
            history_tokens += num_tokens
        elif role in {"system", "user", "tool"}:
            history_tokens += num_tokens

    return {
        "pte": prefill_tokens + gamma * weighted_decode_tokens,
        "prefill_tokens": prefill_tokens,
        "weighted_decode_tokens": weighted_decode_tokens,
        "decode_tokens": decode_tokens,
        "assistant_steps": float(assistant_steps),
    }


def group_stats(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if not n:
        return {
            "n": 0,
            "accuracy": 0.0,
            "avg_pte": 0.0,
            "avg_llm_latency_s": 0.0,
            "avg_tool_latency_s": 0.0,
            "avg_tool_turns": 0.0,
            "avg_tool_calls": 0.0,
            "avg_decode_tokens": 0.0,
            "avg_assistant_steps": 0.0,
        }

    return {
        "n": n,
        "accuracy": sum(1 for row in rows if is_correct(row["score"])) / n,
        "avg_pte": sum(row["pte"] for row in rows) / n,
        "avg_llm_latency_s": sum(row["llm_latency"] for row in rows) / n,
        "avg_tool_latency_s": sum(row["tool_latency"] for row in rows) / n,
        "avg_tool_turns": sum(row["tool_turns"] for row in rows) / n,
        "avg_tool_calls": sum(row["tool_calls"] for row in rows) / n,
        "avg_decode_tokens": sum(row["decode_tokens"] for row in rows) / n,
        "avg_assistant_steps": sum(row["assistant_steps"] for row in rows) / n,
    }


def read_official_pte(pte_tsv: Path | None) -> dict[str, Any]:
    if not pte_tsv or not pte_tsv.exists():
        return {}
    with pte_tsv.open(encoding="utf-8") as f:
        return next(csv.DictReader(f, delimiter="\t"), {})


def analyze(
    jsonl_path: Path,
    tokenizer_path: str,
    gamma: float,
    pte_tsv: Path | None = None,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    raw_rows = load_jsonl(jsonl_path)

    per_row = []
    pattern_counts: Counter[str] = Counter()
    pattern_rows: defaultdict[str, set[int]] = defaultdict(set)

    for idx, row in enumerate(raw_rows, 1):
        cost = row_pte(row, tokenizer, gamma)
        # Baselines with their own dialogue format (ToolRL <obs>, SMART step
        # rewriting) mirror their calls/observations into shadow messages so
        # the tool accounting below stays comparable.
        accounted_messages = list(row.get("messages", [])) + list(row.get("baseline_shadow_messages") or [])
        tool_messages = [msg for msg in accounted_messages if msg.get("role") == "tool"]
        tool_calls = []

        format_collapse = 0
        missing_code_args = 0
        unknown_tool = 0
        valid_python_calls = 0
        no_print_arg_calls = 0

        for msg in accounted_messages:
            if msg.get("role") != "assistant":
                continue
            for tool_call in msg.get("tool_calls") or []:
                tool_calls.append(tool_call)
                function = tool_call.get("function") or {}
                tool_name = function.get("name")
                if tool_name not in {"python_tool", "table_query_tool", "table_plan"}:
                    unknown_tool += 1

                parsed_args = parse_tool_arguments(function.get("arguments"))
                if not isinstance(parsed_args, dict):
                    format_collapse += 1
                    continue
                if tool_name in {"table_query_tool", "table_plan"}:
                    continue

                code = parsed_args.get("code")
                if not code:
                    missing_code_args += 1
                elif tool_name == "python_tool":
                    valid_python_calls += 1
                    if "print(" not in str(code):
                        no_print_arg_calls += 1

        missing_code_errors = 0
        empty_stdout = 0
        tool_stderr = 0
        registered_tool_error = 0
        for msg in tool_messages:
            content = str(msg.get("content") or "")
            if "Missing parameter 'code'" in content:
                missing_code_errors += 1
            if content.startswith("Error calling ") or content.startswith("Error: Tool "):
                registered_tool_error += 1

            stdout, stderr = extract_stdout_stderr(content)
            if stdout is not None and "Missing parameter 'code'" not in content:
                if stdout.strip() == "":
                    empty_stdout += 1
                if stderr and stderr.strip():
                    tool_stderr += 1

        edgepte_linter_repaired = 0
        edgepte_linter_rejected = 0
        edgepte_empty_stdout_repaired = 0
        edgepte_budget_interventions = 0
        edgepte_budget_soft_fallbacks = 0
        edgepte_budget_hard_stops = 0
        stdout_truncated = 0
        stderr_truncated = 0
        agentrt_table_adapter_calls = 0
        agentrt_table_adapter_malformed_query = 0
        agentrt_table_adapter_ok = 0
        agentrt_filelog_adapter_calls = 0
        agentrt_filelog_adapter_ok = 0
        agentrt_api_adapter_calls = 0
        agentrt_api_adapter_ok = 0
        for event in (row.get("time_stats") or {}).get("timeline", []):
            if event.get("type") == "tool_execution":
                for detail in event.get("tools_detail") or []:
                    metrics = detail.get("metrics") or {}
                    linter = metrics.get("edgepte_linter") or {}
                    if linter.get("repaired"):
                        edgepte_linter_repaired += 1
                    if linter.get("rejected"):
                        edgepte_linter_rejected += 1
                    empty_repair = metrics.get("edgepte_empty_stdout_repair") or {}
                    if empty_repair.get("reexecuted"):
                        edgepte_empty_stdout_repaired += 1
                    truncation = metrics.get("edgepte_output_truncation") or {}
                    if (truncation.get("stdout") or {}).get("truncated"):
                        stdout_truncated += 1
                    if (truncation.get("stderr") or {}).get("truncated"):
                        stderr_truncated += 1
                    table_adapter = metrics.get("agentrt_table_adapter") or {}
                    if table_adapter:
                        agentrt_table_adapter_calls += 1
                        if table_adapter.get("ok"):
                            agentrt_table_adapter_ok += 1
                        if table_adapter.get("malformed_query"):
                            agentrt_table_adapter_malformed_query += 1
            elif event.get("type") == "edgepte_budget_intervention":
                edgepte_budget_interventions += 1
                detail = event.get("detail") or {}
                if detail.get("soft_fallback") or detail.get("policy") == "soft_fallback":
                    edgepte_budget_soft_fallbacks += 1
                if detail.get("hard_stop") or detail.get("policy") == "hard_stop":
                    edgepte_budget_hard_stops += 1

        source = row.get("input") or {}
        if "agentrt_filelog_adapter_ok" in source:
            agentrt_filelog_adapter_calls += 1
            agentrt_filelog_adapter_ok += int(bool(source.get("agentrt_filelog_adapter_ok")))
        if "agentrt_api_adapter_ok" in source:
            agentrt_api_adapter_calls += 1
            agentrt_api_adapter_ok += int(bool(source.get("agentrt_api_adapter_ok")))

        time_summary = (row.get("time_stats") or {}).get("summary", {})
        record = {
            "idx": idx,
            "score": row.get("score"),
            "pte": cost["pte"],
            "prefill_tokens": cost["prefill_tokens"],
            "weighted_decode_tokens": cost["weighted_decode_tokens"],
            "decode_tokens": cost["decode_tokens"],
            "assistant_steps": cost["assistant_steps"],
            "tool_calls": len(tool_calls),
            "tool_turns": len(tool_messages),
            "has_tool": bool(tool_calls or tool_messages),
            "llm_latency": float(time_summary.get("total_llm_inference_seconds") or 0.0),
            "tool_latency": float(time_summary.get("total_tool_execution_seconds") or 0.0),
            "format_collapse": format_collapse,
            "missing_code_args": missing_code_args,
            "missing_code_errors": missing_code_errors,
            "empty_stdout": empty_stdout,
            "no_print_arg_calls": no_print_arg_calls,
            "unknown_tool": unknown_tool,
            "tool_stderr": tool_stderr,
            "registered_tool_error": registered_tool_error,
            "valid_python_calls": valid_python_calls,
            "edgepte_linter_repaired": edgepte_linter_repaired,
            "edgepte_linter_rejected": edgepte_linter_rejected,
            "edgepte_empty_stdout_repaired": edgepte_empty_stdout_repaired,
            "edgepte_budget_interventions": edgepte_budget_interventions,
            "edgepte_budget_soft_fallbacks": edgepte_budget_soft_fallbacks,
            "edgepte_budget_hard_stops": edgepte_budget_hard_stops,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "agentrt_table_adapter_calls": agentrt_table_adapter_calls,
            "agentrt_table_adapter_ok": agentrt_table_adapter_ok,
            "agentrt_table_adapter_malformed_query": agentrt_table_adapter_malformed_query,
            "agentrt_filelog_adapter_calls": agentrt_filelog_adapter_calls,
            "agentrt_filelog_adapter_ok": agentrt_filelog_adapter_ok,
            "agentrt_api_adapter_calls": agentrt_api_adapter_calls,
            "agentrt_api_adapter_ok": agentrt_api_adapter_ok,
        }
        per_row.append(record)

        for pattern in [
            "format_collapse",
            "missing_code_args",
            "missing_code_errors",
            "empty_stdout",
            "no_print_arg_calls",
            "unknown_tool",
            "tool_stderr",
            "registered_tool_error",
            "edgepte_linter_repaired",
            "edgepte_linter_rejected",
            "edgepte_empty_stdout_repaired",
            "edgepte_budget_interventions",
            "edgepte_budget_soft_fallbacks",
            "edgepte_budget_hard_stops",
            "stdout_truncated",
            "stderr_truncated",
            "agentrt_table_adapter_calls",
            "agentrt_table_adapter_ok",
            "agentrt_table_adapter_malformed_query",
            "agentrt_filelog_adapter_calls",
            "agentrt_filelog_adapter_ok",
            "agentrt_api_adapter_calls",
            "agentrt_api_adapter_ok",
        ]:
            if record[pattern]:
                pattern_counts[pattern] += record[pattern]
                pattern_rows[pattern].add(idx)
        if record["tool_turns"] > 1:
            pattern_counts["repeated_tool_turns"] += 1
            pattern_rows["repeated_tool_turns"].add(idx)

    groups = {
        "all": group_stats(per_row),
        "correct": group_stats([row for row in per_row if is_correct(row["score"])]),
        "wrong": group_stats([row for row in per_row if not is_correct(row["score"])]),
        "with_tool": group_stats([row for row in per_row if row["has_tool"]]),
        "without_tool": group_stats([row for row in per_row if not row["has_tool"]]),
    }

    return {
        "jsonl": str(jsonl_path),
        "pte_tsv": str(pte_tsv) if pte_tsv else None,
        "gamma": gamma,
        "tokenizer_path": tokenizer_path,
        "groups": groups,
        "patterns": {
            name: {
                "event_count": pattern_counts[name],
                "row_count": len(pattern_rows[name]),
                "rows": sorted(pattern_rows[name]),
            }
            for name in sorted(set(pattern_counts) | set(pattern_rows))
        },
        "official_pte_row": read_official_pte(pte_tsv),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def rows_preview(rows: list[int], limit: int) -> str:
    if not rows:
        return "-"
    shown = ", ".join(str(row) for row in rows[:limit])
    return shown + (" ..." if len(rows) > limit else "")


def to_markdown(summary: dict[str, Any], title: str, row_limit: int) -> str:
    lines = [
        f"# {title}",
        "",
        f"- JSONL: `{summary['jsonl']}`",
        f"- PTE TSV: `{summary['pte_tsv']}`",
        f"- Gamma: `{summary['gamma']}`",
        "",
        "| Slice | N | Acc | Avg PTE | LLM Latency / Sample (s) | Tool Latency / Sample (s) | Tool Turns / Sample | Tool Calls / Sample | Decode Tokens / Sample |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("all", "All"),
        ("correct", "Correct"),
        ("wrong", "Wrong"),
        ("with_tool", "With tool"),
        ("without_tool", "Without tool"),
    ]:
        group = summary["groups"][key]
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(group["n"]),
                    fmt(group["accuracy"]),
                    fmt(group["avg_pte"]),
                    fmt(group["avg_llm_latency_s"]),
                    fmt(group["avg_tool_latency_s"]),
                    fmt(group["avg_tool_turns"]),
                    fmt(group["avg_tool_calls"]),
                    fmt(group["avg_decode_tokens"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "| Failure Pattern | Event Count | Row Count | Rows |",
            "|---|---:|---:|---|",
        ]
    )
    for pattern, label in PATTERN_LABELS.items():
        item = summary["patterns"].get(pattern, {"event_count": 0, "row_count": 0, "rows": []})
        lines.append(
            f"| {label} | {item['event_count']} | {item['row_count']} | "
            f"{rows_preview(item['rows'], row_limit)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl-path", type=Path, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    parser.add_argument("--pte-tsv", type=Path, default=None)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--gamma", type=float, default=0.00329)
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--row-limit", type=int, default=30)
    parser.add_argument("--print-markdown", action="store_true")
    args = parser.parse_args()

    if args.jsonl_path is None:
        if args.result_dir is None:
            parser.error("Provide --jsonl-path or --result-dir")
        args.jsonl_path = latest_jsonl(args.result_dir)

    if args.pte_tsv is None and args.result_dir is not None:
        candidate = args.result_dir / "pte_latest.tsv"
        if candidate.exists():
            args.pte_tsv = candidate

    summary = analyze(args.jsonl_path, args.tokenizer_path, args.gamma, args.pte_tsv)
    title = args.title or f"Post-hoc PTE Diagnostics - {Path(args.jsonl_path).stem}"
    markdown = to_markdown(summary, title, args.row_limit)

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
