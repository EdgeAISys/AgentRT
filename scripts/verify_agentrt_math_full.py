#!/usr/bin/env python3
"""Run a full symbolic verifier pass over AgentRT result directories.

The verifier is intentionally conservative. It extracts the model's final
answer, compares it to ground truth with exact string/Fraction/SymPy checks, and
optionally uses math-verify when installed. It never changes experiment scores;
it reports agreement/disagreement so the paper can quantify scoring risk.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def latest_jsonl(result_dir: Path) -> Path:
    matches = sorted(result_dir.glob("*/eval_results_*.jsonl"))
    if not matches:
        direct = sorted(result_dir.glob("eval_results_*.jsonl"))
        matches.extend(direct)
    if not matches:
        raise FileNotFoundError(f"No eval_results_*.jsonl found under {result_dir}")
    return matches[-1]


def extract_boxed(text: str) -> str | None:
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    i = start + len(marker)
    depth = 1
    out: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return None


def looks_like_atomic_answer(text: str) -> bool:
    text = text.strip().strip("$")
    if not text or len(text) > 120:
        return False
    patterns = [
        r"[-+]?\d+(?:\.\d+)?",
        r"[-+]?\d+/\d+",
        r"\\frac\{[^{}]+\}\{[^{}]+\}",
        r"\[?\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+\s*\]?",
        r"[-+]?\d+\\frac\{[^{}]+\}\{[^{}]+\}",
    ]
    return any(re.fullmatch(pattern, text) for pattern in patterns)


def extract_final_answer(text: str) -> str:
    if not text:
        return ""
    answer_matches = re.findall(r"<ANSWER>\s*(.*?)\s*</ANSWER>", text, flags=re.DOTALL | re.IGNORECASE)
    if answer_matches:
        return answer_matches[-1].strip()
    boxed = extract_boxed(text)
    if boxed:
        return boxed.strip()
    label_patterns = [
        r"(?:final\s+answer|answer|final)\s*(?:is|:|=)\s*(.+)",
        r"(?:\u7b54\u6848|\u6700\u7ec8\u7b54\u6848|\u7ed3\u679c)\s*(?:\u662f|\u4e3a|:|\uff1a)?\s*(.+)",
    ]
    for pattern in label_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            candidate = matches[-1].strip()
            candidate = re.split(r"(?:\n|$)", candidate, maxsplit=1)[0].strip()
            candidate = candidate.strip("\u3002.;\uff1b")
            boxed_candidate = extract_boxed(candidate)
            return (boxed_candidate or candidate).strip()
    nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if nonempty_lines:
        last = nonempty_lines[-1].strip()
        last = re.sub(r"^(?:assistant|final|answer)\s*[:\uff1a]\s*", "", last, flags=re.I)
        last = last.strip("\u3002.;\uff1b")
        if looks_like_atomic_answer(last):
            return last
    return ""


def clean(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("$", "").strip()
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[len("\\boxed{") : -1]
    return text.strip()


def final_answer(row: dict[str, Any]) -> str:
    for msg in reversed(row.get("messages", [])):
        if msg.get("role") == "assistant":
            return extract_final_answer(str(msg.get("content") or ""))
    return ""


def ground_truth(row: dict[str, Any]) -> str:
    source = row.get("input") or {}
    reward = source.get("reward_model") or {}
    return str(row.get("ground_truth") or reward.get("ground_truth") or "")


def sympy_equivalent(pred: str, expected: str) -> tuple[bool, str]:
    pred_c = clean(pred)
    exp_c = clean(expected)
    if pred_c == exp_c:
        return True, "exact"
    if pred_c.lower() == exp_c.lower():
        return True, "casefold"
    try:
        if Fraction(pred_c) == Fraction(exp_c):
            return True, "fraction"
    except Exception:
        pass
    try:
        import sympy as sp  # type: ignore

        left = sp.sympify(pred_c)
        right = sp.sympify(exp_c)
        if bool(sp.simplify(left - right) == 0):
            return True, "sympy"
    except Exception:
        pass
    return False, "none"


def math_verify_equivalent(pred: str, expected: str) -> tuple[bool | None, str]:
    try:
        from math_verify import parse, verify  # type: ignore
    except Exception:
        return None, "unavailable"
    try:
        return bool(verify(parse(expected), parse(pred))), "math_verify"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def verify_result_dir(result_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jsonl = latest_jsonl(result_dir)
    rows = load_jsonl(jsonl)
    out_rows = []
    for idx, row in enumerate(rows, 1):
        pred = final_answer(row)
        expected = ground_truth(row)
        sym_ok, method = sympy_equivalent(pred, expected)
        mv_ok, mv_method = math_verify_equivalent(pred, expected)
        existing_score = row.get("score")
        if mv_ok is True:
            verifier_ok = True
            verifier_method = mv_method
        elif mv_ok is False:
            verifier_ok = sym_ok
            verifier_method = method if sym_ok else mv_method
        else:
            verifier_ok = sym_ok
            verifier_method = method
        out_rows.append(
            {
                "result_dir": str(result_dir),
                "idx": idx,
                "existing_score": existing_score,
                "verifier_ok": int(bool(verifier_ok)),
                "verifier_method": verifier_method,
                "math_verify_status": mv_method,
                "pred": pred,
                "expected": expected,
            }
        )
    summary = {
        "result_dir": str(result_dir),
        "jsonl": str(jsonl),
        "rows": len(out_rows),
        "existing_accuracy": sum(1 for row in rows if row.get("score") in {1, 1.0}) / len(rows)
        if rows
        else 0.0,
        "verifier_accuracy": sum(row["verifier_ok"] for row in out_rows) / len(out_rows)
        if out_rows
        else 0.0,
        "disagreements": sum(
            1
            for raw, ver in zip(rows, out_rows)
            if int(raw.get("score") in {1, 1.0}) != int(ver["verifier_ok"])
        ),
    }
    return out_rows, summary


def result_dirs_from_combined(combined_tsv: Path) -> list[Path]:
    with combined_tsv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [Path(row["result_dir"]) for row in rows if row.get("result_dir")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-tsv", type=Path, action="append", default=[])
    parser.add_argument("--result-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--summary-md", type=Path, required=True)
    args = parser.parse_args()

    result_dirs = list(args.result_dir)
    for combined in args.combined_tsv:
        result_dirs.extend(result_dirs_from_combined(combined))

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for result_dir in result_dirs:
        try:
            rows, summary = verify_result_dir(result_dir)
            all_rows.extend(rows)
            summaries.append(summary)
        except Exception as exc:
            summaries.append(
                {
                    "result_dir": str(result_dir),
                    "jsonl": "",
                    "rows": 0,
                    "existing_accuracy": 0.0,
                    "verifier_accuracy": 0.0,
                    "disagreements": "",
                    "error": str(exc),
                }
            )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "result_dir",
            "idx",
            "existing_score",
            "verifier_ok",
            "verifier_method",
            "math_verify_status",
            "pred",
            "expected",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    with args.summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "result_dir",
            "jsonl",
            "rows",
            "existing_accuracy",
            "verifier_accuracy",
            "disagreements",
            "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({field: summary.get(field, "") for field in fieldnames})

    lines = [
        "# AgentRT Full Math/Symbolic Verifier Pass",
        "",
        "| Result Dir | Rows | Existing Acc | Verifier Acc | Disagreements | Error |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| `{summary.get('result_dir', '')}` | {summary.get('rows', 0)} | "
            f"{float(summary.get('existing_accuracy') or 0):.3f} | "
            f"{float(summary.get('verifier_accuracy') or 0):.3f} | "
            f"{summary.get('disagreements', '')} | {summary.get('error', '')} |"
        )
    args.summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output_csv)
    print(args.summary_csv)
    print(args.summary_md)


if __name__ == "__main__":
    main()
