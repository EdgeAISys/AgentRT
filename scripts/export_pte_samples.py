#!/usr/bin/env python3
"""Export per-sample PTE, latency, gate, and failure signals to CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgepte.policies.tool_gate import extract_prompt_features, get_user_text
from analyze_pte_posthoc import extract_stdout_stderr, latest_jsonl, parse_tool_arguments, row_pte


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tool_failure_flags(row: dict[str, Any]) -> dict[str, int]:
    tool_outputs_by_id = {
        msg.get("tool_call_id"): str(msg.get("content") or "")
        for msg in row.get("messages", [])
        if msg.get("role") == "tool"
    }
    flags = {
        "tool_calls": 0,
        "tool_turns": sum(1 for msg in row.get("messages", []) if msg.get("role") == "tool"),
        "format_collapse": 0,
        "missing_code_args": 0,
        "missing_code_runtime": 0,
        "empty_stdout": 0,
        "no_print_code": 0,
        "tool_stderr": 0,
        "edgepte_linter_repaired": 0,
        "edgepte_empty_stdout_repaired": 0,
        "edgepte_budget_interventions": 0,
        "edgepte_budget_soft_fallbacks": 0,
        "edgepte_budget_hard_stops": 0,
        "stdout_truncated": 0,
        "stderr_truncated": 0,
        "agentrt_table_adapter_calls": 0,
        "agentrt_table_adapter_ok": 0,
        "agentrt_table_adapter_malformed_query": 0,
    }

    for msg in row.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        for tool_call in msg.get("tool_calls") or []:
            flags["tool_calls"] += 1
            function = tool_call.get("function") or {}
            parsed = parse_tool_arguments(function.get("arguments"))
            if not isinstance(parsed, dict):
                flags["format_collapse"] += 1
                continue
            if function.get("name") == "table_query_tool":
                continue
            code = parsed.get("code")
            if not code:
                flags["missing_code_args"] += 1
            elif "print(" not in str(code):
                flags["no_print_code"] += 1

            output = tool_outputs_by_id.get(tool_call.get("id"), "")
            if "Missing parameter 'code'" in output:
                flags["missing_code_runtime"] += 1
            stdout, stderr = extract_stdout_stderr(output)
            if stdout is not None and stdout.strip() == "" and "Missing parameter 'code'" not in output:
                flags["empty_stdout"] += 1
            if stderr and stderr.strip():
                flags["tool_stderr"] += 1

    for event in (row.get("time_stats") or {}).get("timeline", []):
        if event.get("type") == "tool_execution":
            for detail in event.get("tools_detail") or []:
                metrics = detail.get("metrics") or {}
                linter = metrics.get("edgepte_linter") or {}
                empty_repair = metrics.get("edgepte_empty_stdout_repair") or {}
                truncation = metrics.get("edgepte_output_truncation") or {}
                table_adapter = metrics.get("agentrt_table_adapter") or {}
                flags["edgepte_linter_repaired"] += int(bool(linter.get("repaired")))
                flags["edgepte_empty_stdout_repaired"] += int(bool(empty_repair.get("reexecuted")))
                flags["stdout_truncated"] += int(bool((truncation.get("stdout") or {}).get("truncated")))
                flags["stderr_truncated"] += int(bool((truncation.get("stderr") or {}).get("truncated")))
                if table_adapter:
                    flags["agentrt_table_adapter_calls"] += 1
                    flags["agentrt_table_adapter_ok"] += int(bool(table_adapter.get("ok")))
                    flags["agentrt_table_adapter_malformed_query"] += int(
                        bool(table_adapter.get("malformed_query"))
                    )
        elif event.get("type") == "edgepte_budget_intervention":
            flags["edgepte_budget_interventions"] += 1
            detail = event.get("detail") or {}
            flags["edgepte_budget_soft_fallbacks"] += int(
                bool(detail.get("soft_fallback") or detail.get("policy") == "soft_fallback")
            )
            flags["edgepte_budget_hard_stops"] += int(
                bool(detail.get("hard_stop") or detail.get("policy") == "hard_stop")
            )

    return flags


def export_samples(jsonl_path: Path, tokenizer_path: str, gamma: float, output_csv: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    rows = load_rows(jsonl_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "idx",
        "score",
        "pte",
        "prefill_tokens",
        "decode_tokens",
        "assistant_steps",
        "llm_latency_s",
        "tool_latency_s",
        "policy_variant",
        "data_source",
        "char_len",
        "digit_count",
        "large_integer_count",
        "huge_integer_count",
        "max_integer_digits",
        "operator_count",
        "latex_marker_count",
        "keyword_hit_count",
        "high_utility_hit_count",
        "exact_tool_score",
        "exact_tool_hits",
        "tool_utility_probability",
        "learned_enable_tool",
        "gate_decision",
        "agentrt_route_tier",
        "agentrt_synth_kind",
        "gate_score",
        "gate_enable_tool",
        "tool_calls",
        "tool_turns",
        "format_collapse",
        "missing_code_args",
        "missing_code_runtime",
        "empty_stdout",
        "no_print_code",
        "tool_stderr",
        "edgepte_linter_repaired",
        "edgepte_empty_stdout_repaired",
        "edgepte_budget_interventions",
        "edgepte_budget_soft_fallbacks",
        "edgepte_budget_hard_stops",
        "stdout_truncated",
        "stderr_truncated",
        "agentrt_table_adapter_calls",
        "agentrt_table_adapter_ok",
        "agentrt_table_adapter_malformed_query",
        "agentrt_table_adapter_latency_s",
        "agentrt_table_adapter_operation",
        "agentrt_table_adapter_rows_scanned",
        "agentrt_filelog_adapter_ok",
        "agentrt_filelog_adapter_latency_s",
        "agentrt_filelog_adapter_operation",
        "agentrt_filelog_adapter_rows_scanned",
        "agentrt_api_adapter_ok",
        "agentrt_api_adapter_latency_s",
        "agentrt_api_adapter_operation",
        "agentrt_api_adapter_rows_scanned",
    ]

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows, 1):
            cost = row_pte(row, tokenizer, gamma)
            flags = tool_failure_flags(row)
            time_summary = (row.get("time_stats") or {}).get("summary", {})
            source = row.get("input") or {}
            gate_features = source.get("gate_features") or {}
            prompt_features = extract_prompt_features(get_user_text(source))
            adapter_latency = source.get("agentrt_table_adapter_latency_s", "")
            if adapter_latency == "":
                for event in (row.get("time_stats") or {}).get("timeline", []):
                    if event.get("type") != "tool_execution":
                        continue
                    for detail in event.get("tools_detail") or []:
                        metrics = detail.get("metrics") or {}
                        table_adapter = metrics.get("agentrt_table_adapter") or {}
                        if table_adapter:
                            adapter_latency = table_adapter.get("latency_s", "")
                            break
                    if adapter_latency != "":
                        break
            source_adapter_ok = source.get("agentrt_table_adapter_ok", "")
            source_adapter_malformed = source.get("agentrt_table_adapter_malformed_query", "")
            writer.writerow(
                {
                    "idx": idx,
                    "score": row.get("score"),
                    "pte": f'{cost["pte"]:.3f}',
                    "prefill_tokens": f'{cost["prefill_tokens"]:.3f}',
                    "decode_tokens": f'{cost["decode_tokens"]:.3f}',
                    "assistant_steps": int(cost["assistant_steps"]),
                    "llm_latency_s": time_summary.get("total_llm_inference_seconds", 0),
                    "tool_latency_s": time_summary.get("total_tool_execution_seconds", 0),
                    "policy_variant": source.get("policy_variant", ""),
                    "data_source": source.get("data_source", ""),
                    "char_len": prompt_features.get("char_len", ""),
                    "digit_count": prompt_features.get("digit_count", ""),
                    "large_integer_count": prompt_features.get("large_integer_count", ""),
                    "huge_integer_count": prompt_features.get("huge_integer_count", ""),
                    "max_integer_digits": prompt_features.get("max_integer_digits", ""),
                    "operator_count": prompt_features.get("operator_count", ""),
                    "latex_marker_count": prompt_features.get("latex_marker_count", ""),
                    "keyword_hit_count": prompt_features.get("keyword_hit_count", ""),
                    "high_utility_hit_count": prompt_features.get("high_utility_hit_count", ""),
                    "exact_tool_score": prompt_features.get("exact_tool_score", ""),
                    "exact_tool_hits": ",".join(prompt_features.get("exact_tool_hits", [])),
                    "tool_utility_probability": gate_features.get("tool_utility_probability", ""),
                    "learned_enable_tool": gate_features.get("learned_enable_tool", ""),
                    "gate_decision": source.get("gate_decision", ""),
                    "agentrt_route_tier": source.get("agentrt_route_tier", ""),
                    "agentrt_synth_kind": source.get("agentrt_synth_kind", ""),
                    "gate_score": gate_features.get("gate_score", ""),
                    "gate_enable_tool": gate_features.get("enable_tool", ""),
                    **flags,
                    "agentrt_table_adapter_ok": (
                        source_adapter_ok if source_adapter_ok != "" else flags["agentrt_table_adapter_ok"]
                    ),
                    "agentrt_table_adapter_malformed_query": (
                        source_adapter_malformed
                        if source_adapter_malformed != ""
                        else flags["agentrt_table_adapter_malformed_query"]
                    ),
                    "agentrt_table_adapter_latency_s": adapter_latency,
                    "agentrt_table_adapter_operation": source.get("agentrt_table_adapter_operation", ""),
                    "agentrt_table_adapter_rows_scanned": source.get("agentrt_table_adapter_rows_scanned", ""),
                    "agentrt_filelog_adapter_ok": source.get("agentrt_filelog_adapter_ok", ""),
                    "agentrt_filelog_adapter_latency_s": source.get("agentrt_filelog_adapter_latency_s", ""),
                    "agentrt_filelog_adapter_operation": source.get("agentrt_filelog_adapter_operation", ""),
                    "agentrt_filelog_adapter_rows_scanned": source.get("agentrt_filelog_adapter_rows_scanned", ""),
                    "agentrt_api_adapter_ok": source.get("agentrt_api_adapter_ok", ""),
                    "agentrt_api_adapter_latency_s": source.get("agentrt_api_adapter_latency_s", ""),
                    "agentrt_api_adapter_operation": source.get("agentrt_api_adapter_operation", ""),
                    "agentrt_api_adapter_rows_scanned": source.get("agentrt_api_adapter_rows_scanned", ""),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl-path", type=Path, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--gamma", type=float, default=0.00329)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    if args.jsonl_path is None and args.result_dir is None:
        parser.error("Provide --jsonl-path or --result-dir")
    jsonl_path = args.jsonl_path or latest_jsonl(args.result_dir)
    export_samples(jsonl_path, args.tokenizer_path, args.gamma, args.output_csv)
    print(args.output_csv)


if __name__ == "__main__":
    main()
