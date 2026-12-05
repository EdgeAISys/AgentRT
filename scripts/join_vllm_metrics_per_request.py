#!/usr/bin/env python3
"""Join sampled vLLM serving telemetry onto AgentRT request traces.

vLLM exposes TTFT/TPOT/KV/scheduler state through Prometheus metrics. Those
metrics are sampled out-of-band, while AgentRT request JSONL files record the
wall-clock interval of each LLM/tool trajectory. This script joins the two by
request time window and emits a per-request table plus a compact summary.

The join is intentionally conservative: Prometheus samples are serving-state
observations over a request window, not exact per-request vLLM counters. The
output columns are therefore named ``sampled_*`` and should be interpreted as
runtime pressure observed while a request was in flight.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


def latest_jsonl(result_dir: Path) -> Path | None:
    if not result_dir.exists():
        return None
    candidates = sorted(result_dir.rglob("eval_results_*.jsonl"))
    if candidates:
        return candidates[-1]
    candidates = sorted(result_dir.rglob("*.jsonl"))
    return candidates[-1] if candidates else None


def parse_time(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        # AgentRT traces use "YYYY-mm-dd HH:MM:SS.ffffff" without a timezone.
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f").timestamp()
        except ValueError:
            return None


def read_table(path: Path, delimiter: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def read_metrics(path: Path) -> tuple[list[dict[str, float]], list[str]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for raw in reader:
            parsed: dict[str, float] = {}
            for key, value in raw.items():
                if value in (None, ""):
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    continue
            if "_timestamp" in parsed:
                rows.append(parsed)
    rows.sort(key=lambda r: r["_timestamp"])
    metric_cols = [c for c in fieldnames if c and not c.startswith("_")]
    return rows, metric_cols


def metric_class(name: str) -> str:
    lower = name.lower()
    if "first_token" in lower or "time_to_first" in lower or "ttft" in lower:
        return "ttft"
    if "per_output" in lower or "tpot" in lower:
        return "tpot"
    if "kv" in lower or "cache" in lower or "block" in lower:
        return "kv_cache"
    if "queue" in lower or "waiting" in lower or "running" in lower or "swapped" in lower:
        return "scheduler"
    if "latency" in lower or "request" in lower:
        return "request_latency"
    return "other"


def request_window(row: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    time_stats = row.get("time_stats") or {}
    starts: list[float] = []
    ends: list[float] = []
    llm_s = 0.0
    tool_s = 0.0
    for event in time_stats.get("timeline") or []:
        detail = event.get("detail") or {}
        start = parse_time(detail.get("start_time"))
        end = parse_time(detail.get("end_time"))
        latency = detail.get("latency_seconds")
        try:
            latency_s = float(latency)
        except (TypeError, ValueError):
            latency_s = None
        if start is not None:
            starts.append(start)
        if end is not None:
            ends.append(end)
        if latency_s is not None:
            event_type = str(event.get("type") or "").lower()
            if "llm" in event_type:
                llm_s += latency_s
            elif "tool" in event_type:
                tool_s += latency_s
    if not starts and not ends:
        return None, None, None, None
    start = min(starts) if starts else min(ends)
    end = max(ends) if ends else max(starts)
    if end < start:
        start, end = end, start
    return start, end, llm_s, tool_s


def safe_float(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    return v


def summarize_values(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return mean(values), max(values), values[-1] - values[0]


def class_stats(samples: list[dict[str, float]], metric_cols: list[str], cls: str) -> dict[str, float | None]:
    cols = [c for c in metric_cols if metric_class(c) == cls]
    values: list[float] = []
    for sample in samples:
        for col in cols:
            value = sample.get(col)
            if value is not None:
                values.append(value)
    avg, mx, delta = summarize_values(values)
    return {
        f"sampled_{cls}_metric_count": float(len(cols)),
        f"sampled_{cls}_value_count": float(len(values)),
        f"sampled_{cls}_mean": avg,
        f"sampled_{cls}_max": mx,
        f"sampled_{cls}_delta": delta,
    }


def first_metric(metric_cols: list[str], needle: str) -> str | None:
    for col in metric_cols:
        if needle in col:
            return col
    return None


def window_delta(samples: list[dict[str, float]], col: str | None) -> float | None:
    if not col or not samples:
        return None
    first = samples[0].get(col)
    last = samples[-1].get(col)
    if first is None or last is None:
        return None
    return last - first


def histogram_delta_avg(samples: list[dict[str, float]], metric_cols: list[str], base: str) -> float | None:
    sum_col = first_metric(metric_cols, f"{base}_sum")
    count_col = first_metric(metric_cols, f"{base}_count")
    sum_delta = window_delta(samples, sum_col)
    count_delta = window_delta(samples, count_col)
    if sum_delta is None or count_delta is None or count_delta <= 0:
        return None
    return sum_delta / count_delta


def gauge_mean_max(samples: list[dict[str, float]], metric_cols: list[str], needle: str) -> tuple[float | None, float | None]:
    col = first_metric(metric_cols, needle)
    if not col:
        return None, None
    values = [sample[col] for sample in samples if col in sample]
    if not values:
        return None, None
    return mean(values), max(values)


def derived_window_stats(samples: list[dict[str, float]], metric_cols: list[str]) -> dict[str, float | None]:
    kv_mean, kv_max = gauge_mean_max(samples, metric_cols, "vllm:kv_cache_usage_perc")
    running_mean, running_max = gauge_mean_max(samples, metric_cols, "vllm:num_requests_running{")
    waiting_mean, waiting_max = gauge_mean_max(samples, metric_cols, "vllm:num_requests_waiting{")
    return {
        "delta_avg_ttft_s": histogram_delta_avg(samples, metric_cols, "vllm:time_to_first_token_seconds"),
        "delta_avg_tpot_s": histogram_delta_avg(samples, metric_cols, "vllm:request_time_per_output_token_seconds"),
        "delta_avg_queue_s": histogram_delta_avg(samples, metric_cols, "vllm:request_queue_time_seconds"),
        "delta_avg_request_latency_s": histogram_delta_avg(samples, metric_cols, "vllm:request_inference_time_seconds")
        or histogram_delta_avg(samples, metric_cols, "http_request_duration_seconds"),
        "delta_avg_prefill_kv_tokens": histogram_delta_avg(samples, metric_cols, "vllm:request_prefill_kv_computed_tokens"),
        "sampled_kv_cache_usage_mean": kv_mean,
        "sampled_kv_cache_usage_max": kv_max,
        "sampled_running_requests_mean": running_mean,
        "sampled_running_requests_max": running_max,
        "sampled_waiting_requests_mean": waiting_mean,
        "sampled_waiting_requests_max": waiting_max,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--combined-tsv", type=Path, action="append", required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, default=None)
    parser.add_argument("--window-s", type=float, default=2.0)
    args = parser.parse_args()

    metric_rows, metric_cols = read_metrics(args.metrics_csv)
    joined: list[dict[str, Any]] = []
    variant_stats: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for combined in args.combined_tsv:
        for aggregate in read_table(combined, "\t"):
            result_dir = Path(aggregate.get("result_dir", ""))
            jsonl = latest_jsonl(result_dir)
            if not jsonl:
                joined.append(
                    {
                        "combined_tsv": str(combined),
                        "variant": aggregate.get("variant", ""),
                        "result_dir": str(result_dir),
                        "jsonl": "",
                        "request_index": "",
                        "join_status": "missing_jsonl",
                    }
                )
                continue
            for idx, line in enumerate(jsonl.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                trace = json.loads(line)
                start, end, llm_s, tool_s = request_window(trace)
                if start is None or end is None:
                    samples: list[dict[str, float]] = []
                    status = "missing_request_window"
                    duration_s = None
                else:
                    left = start - args.window_s
                    right = end + args.window_s
                    samples = [r for r in metric_rows if left <= r["_timestamp"] <= right]
                    status = "matched" if samples else "no_metric_sample"
                    duration_s = end - start
                out: dict[str, Any] = {
                    "combined_tsv": str(combined),
                    "variant": aggregate.get("variant", ""),
                    "result_dir": str(result_dir),
                    "jsonl": str(jsonl),
                    "request_index": idx,
                    "join_status": status,
                    "request_start_epoch": start,
                    "request_end_epoch": end,
                    "request_duration_s": duration_s,
                    "llm_latency_s": llm_s,
                    "tool_latency_s": tool_s,
                    "score": trace.get("score"),
                    "metrics_sample_count": len(samples),
                    "metrics_first_epoch": samples[0]["_timestamp"] if samples else None,
                    "metrics_last_epoch": samples[-1]["_timestamp"] if samples else None,
                    "aggregate_accuracy": aggregate.get("accuracy"),
                    "aggregate_avg_pte": aggregate.get("avg_pte"),
                    "aggregate_tool_calls_per_sample": aggregate.get("tool_calls_per_sample"),
                    "aggregate_empty_stdout": aggregate.get("empty_stdout"),
                    "aggregate_no_print_code": aggregate.get("no_print_code"),
                }
                out.update(derived_window_stats(samples, metric_cols))
                for cls in ["ttft", "tpot", "kv_cache", "scheduler", "request_latency"]:
                    out.update(class_stats(samples, metric_cols, cls))
                joined.append(out)
                variant_stats[(str(combined), str(aggregate.get("variant", "")))].append(out)

    fieldnames = [
        "combined_tsv",
        "variant",
        "result_dir",
        "jsonl",
        "request_index",
        "join_status",
        "request_start_epoch",
        "request_end_epoch",
        "request_duration_s",
        "llm_latency_s",
        "tool_latency_s",
        "score",
        "metrics_sample_count",
        "metrics_first_epoch",
        "metrics_last_epoch",
        "aggregate_accuracy",
        "aggregate_avg_pte",
        "aggregate_tool_calls_per_sample",
        "aggregate_empty_stdout",
        "aggregate_no_print_code",
        "delta_avg_ttft_s",
        "delta_avg_tpot_s",
        "delta_avg_queue_s",
        "delta_avg_request_latency_s",
        "delta_avg_prefill_kv_tokens",
        "sampled_kv_cache_usage_mean",
        "sampled_kv_cache_usage_max",
        "sampled_running_requests_mean",
        "sampled_running_requests_max",
        "sampled_waiting_requests_mean",
        "sampled_waiting_requests_max",
    ]
    for cls in ["ttft", "tpot", "kv_cache", "scheduler", "request_latency"]:
        fieldnames.extend(
            [
                f"sampled_{cls}_metric_count",
                f"sampled_{cls}_value_count",
                f"sampled_{cls}_mean",
                f"sampled_{cls}_max",
                f"sampled_{cls}_delta",
            ]
        )
    write_csv(args.output_csv, joined, fieldnames)

    summary_rows: list[dict[str, Any]] = []
    for (combined, variant), rows in sorted(variant_stats.items()):
        matched = [r for r in rows if r.get("join_status") == "matched"]
        def avg_col(name: str) -> float | None:
            vals = [safe_float(r.get(name)) for r in matched]
            vals2 = [v for v in vals if v is not None]
            return mean(vals2) if vals2 else None
        summary_rows.append(
            {
                "combined_tsv": combined,
                "variant": variant,
                "rows": len(rows),
                "matched_rows": len(matched),
                "matched_fraction": len(matched) / len(rows) if rows else 0.0,
                "mean_request_duration_s": avg_col("request_duration_s"),
                "mean_llm_latency_s": avg_col("llm_latency_s"),
                "mean_tool_latency_s": avg_col("tool_latency_s"),
                "mean_metrics_sample_count": avg_col("metrics_sample_count"),
                "mean_sampled_ttft": avg_col("sampled_ttft_mean"),
                "mean_sampled_tpot": avg_col("sampled_tpot_mean"),
                "mean_sampled_kv_cache": avg_col("sampled_kv_cache_mean"),
                "max_sampled_kv_cache": max(
                    [v for v in (safe_float(r.get("sampled_kv_cache_max")) for r in matched) if v is not None],
                    default=None,
                ),
                "mean_sampled_scheduler": avg_col("sampled_scheduler_mean"),
                "mean_sampled_request_latency": avg_col("sampled_request_latency_mean"),
                "delta_avg_ttft_s": avg_col("delta_avg_ttft_s"),
                "delta_avg_tpot_s": avg_col("delta_avg_tpot_s"),
                "delta_avg_queue_s": avg_col("delta_avg_queue_s"),
                "delta_avg_request_latency_s": avg_col("delta_avg_request_latency_s"),
                "delta_avg_prefill_kv_tokens": avg_col("delta_avg_prefill_kv_tokens"),
                "sampled_kv_cache_usage_mean": avg_col("sampled_kv_cache_usage_mean"),
                "sampled_kv_cache_usage_max": avg_col("sampled_kv_cache_usage_max"),
                "sampled_running_requests_mean": avg_col("sampled_running_requests_mean"),
                "sampled_running_requests_max": avg_col("sampled_running_requests_max"),
                "sampled_waiting_requests_mean": avg_col("sampled_waiting_requests_mean"),
                "sampled_waiting_requests_max": avg_col("sampled_waiting_requests_max"),
            }
        )
    summary_fields = [
        "combined_tsv",
        "variant",
        "rows",
        "matched_rows",
        "matched_fraction",
        "mean_request_duration_s",
        "mean_llm_latency_s",
        "mean_tool_latency_s",
        "mean_metrics_sample_count",
        "mean_sampled_ttft",
        "mean_sampled_tpot",
        "mean_sampled_kv_cache",
        "max_sampled_kv_cache",
        "mean_sampled_scheduler",
        "mean_sampled_request_latency",
        "delta_avg_ttft_s",
        "delta_avg_tpot_s",
        "delta_avg_queue_s",
        "delta_avg_request_latency_s",
        "delta_avg_prefill_kv_tokens",
        "sampled_kv_cache_usage_mean",
        "sampled_kv_cache_usage_max",
        "sampled_running_requests_mean",
        "sampled_running_requests_max",
        "sampled_waiting_requests_mean",
        "sampled_waiting_requests_max",
    ]
    write_csv(args.summary_csv, summary_rows, summary_fields)

    if args.summary_md:
        lines = [
            "# AgentRT Per-Request vLLM Telemetry Join",
            "",
            f"- Metrics CSV: `{args.metrics_csv}`",
            f"- Metric samples: {len(metric_rows)}",
            f"- Joined request rows: {len(joined)}",
            "",
            "The joined columns are sampled serving-state metrics over each request window, not exact per-request vLLM counters.",
            "",
            "| Combined TSV | Variant | Rows | Matched | Mean request s | Samples/request | TTFT delta avg s | TPOT delta avg s | KV usage mean | Running reqs mean |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary_rows:
            lines.append(
                f"| `{Path(str(row['combined_tsv'])).name}` | {row['variant']} | {row['rows']} | "
                f"{row['matched_rows']} ({float(row['matched_fraction']):.1%}) | "
                f"{float(row['mean_request_duration_s'] or 0):.3f} | "
                f"{float(row['mean_metrics_sample_count'] or 0):.2f} | "
                f"{float(row['delta_avg_ttft_s'] or 0):.6g} | "
                f"{float(row['delta_avg_tpot_s'] or 0):.6g} | "
                f"{float(row['sampled_kv_cache_usage_mean'] or 0):.6g} | "
                f"{float(row['sampled_running_requests_mean'] or 0):.6g} |"
            )
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(args.output_csv)
    print(args.summary_csv)
    if args.summary_md:
        print(args.summary_md)


if __name__ == "__main__":
    main()
