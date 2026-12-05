#!/usr/bin/env python3
"""Coverage census of the frozen runtime-owned parsers on external corpora.

For every request in every corpus this runs, unchanged, the two parsers that the paper's
runtime-owned routes are built on and the admission gate of the main configuration, and
records what each would have done:

  * exact-computation parser  edgepte/policies/tool_synthesizer.py  (fires -> kind; the
    synthesized program is executed in the same sandbox the runtime uses; a takeover is a
    parse that also executes to a non-empty stdout);
  * file/log parser           edgepte/runtime/file_log_adapter.py   (fires -> category;
    a takeover is an execution that reports ok);
  * the route the main configuration would take (runtime-owned / tool-forced /
    tool-optional / no-tool), reproduced from build_policy_variants.choose_route_policy
    with the learned gate, the parser override and the tiered route.

When a corpus carries ground truth, a takeover's answer is compared with the same exact
match the evaluator applies (reward.reward_calculator: boxed extraction, then exact match,
no LLM judge), so that a takeover
that answers wrongly is counted separately from one that answers correctly.

Inputs are JSON files of items in the messages/reward_model format the evaluator reads
(data/*.json); the last user message is the request. Per-item results go to
results/census/<corpus>.jsonl and a summary table to results/census/summary.{md,csv}.

Usage:
  python3 scripts/coverage_census.py --corpus math500=data/math500.json \
      --corpus dmmath=data/external/dmmath_census.json --group-by data_source
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from edgepte.policies.tool_gate import decide_tool_gate, get_user_text  # noqa: E402
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code  # noqa: E402
from edgepte.runtime.file_log_adapter import execute_file_log_query, infer_category  # noqa: E402
from reward.reward_calculator import GoogleandPythonRewardCalculator as RC  # noqa: E402
from build_policy_variants import _boxed_stdout, execute_synthesized_code  # noqa: E402

GATE_MODEL = "configs/edgepte_tool_gate_math500_n200.json"


def load_items(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items") or data.get("data") or list(data.values())
    return data


def problem_of(item: dict) -> str:
    if "messages" in item:
        return get_user_text(item)
    for k in ("problem", "question", "prompt", "text"):
        if k in item:
            return str(item[k])
    raise KeyError("no request text in item")


def ground_truth_of(item: dict) -> str | None:
    rm = item.get("reward_model") or {}
    if "ground_truth" in rm and rm["ground_truth"] not in (None, ""):
        return str(rm["ground_truth"])
    for k in ("answer", "ground_truth"):
        if k in item and item[k] not in (None, ""):
            return str(item[k])
    return None


def main_route(features: dict, synth) -> str:
    """The tier the main configuration takes, after choose_route_policy (tiered mode)."""
    enable = bool(features.get("enable_tool")) or synth is not None
    if not enable:
        return "no-tool"
    if synth is not None:
        return "runtime-owned"
    exact_score = int(features.get("exact_tool_score") or 0)
    exact_hits = set(features.get("exact_tool_hits") or [])
    if exact_score >= 3 or (exact_score >= 2 and "modular_arithmetic" in exact_hits):
        return "tool-forced"
    if bool(features.get("learned_enable_tool")):
        return "tool-optional"
    return "no-tool"


def census_item(problem: str, gt: str | None, exec_code: bool = False) -> dict:
    out: dict = {}
    # exact-computation parser
    synth = synthesize_python_tool_code(problem)
    out["exact_fires"] = synth is not None
    out["exact_kind"] = synth.kind if synth else None
    out["exact_takeover"] = False
    out["exact_correct"] = None
    if synth is not None:
        stdout, err = execute_synthesized_code(synth)
        out["exact_takeover"] = stdout is not None
        out["exact_stdout"] = stdout
        out["exact_error"] = err if stdout is None else None
        if stdout is not None and gt is not None:
            out["exact_correct"] = bool(RC._exact_match(RC._extract_final_answer(_boxed_stdout(stdout)), gt))
    # file/log parser
    cat = infer_category(problem)
    out["filelog_fires"] = cat is not None
    out["filelog_category"] = cat
    out["filelog_takeover"] = False
    out["filelog_correct"] = None
    out["filelog_code_skipped"] = False
    if cat == "code_output" and not exec_code:
        # The code_output route exec()s the fenced snippet in a reduced namespace. That is a
        # bounded sidecar on the generated file/log workload, not a sandbox for foreign
        # prompts, so on external corpora the census counts the fire and does not run it.
        out["filelog_code_skipped"] = True
    elif cat is not None:
        res = execute_file_log_query(cat, problem)
        out["filelog_takeover"] = bool(res.ok)
        out["filelog_stdout"] = res.stdout if res.ok else None
        out["filelog_error"] = res.error if not res.ok else None
        if res.ok and gt is not None:
            out["filelog_correct"] = bool(RC._exact_match(RC._extract_final_answer(res.stdout), gt))
    # admission gate and route of the main configuration
    feats = decide_tool_gate(problem, model_path=GATE_MODEL, threshold=3)
    out["gate_prob"] = round(float(feats.get("tool_utility_probability") or 0.0), 4)
    out["gate_learned_enable"] = bool(feats.get("learned_enable_tool"))
    out["gate_force_tool"] = bool(feats.get("force_tool"))
    out["gate_enable"] = bool(feats.get("enable_tool"))
    out["exact_tool_score"] = int(feats.get("exact_tool_score") or 0)
    out["route"] = main_route(feats, synth)
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    def cnt(k, v=True): return sum(1 for r in rows if r.get(k) is v)
    s = {
        "n": n,
        "exact_fires": cnt("exact_fires"),
        "exact_takeover": cnt("exact_takeover"),
        "exact_correct": cnt("exact_correct", True),
        "exact_wrong": cnt("exact_correct", False),
        "filelog_fires": cnt("filelog_fires"),
        "filelog_takeover": cnt("filelog_takeover"),
        "filelog_correct": cnt("filelog_correct", True),
        "filelog_wrong": cnt("filelog_correct", False),
        "filelog_code_skipped": cnt("filelog_code_skipped"),
        "gate_expose": sum(1 for r in rows if r.get("route") != "no-tool"),
        "route_runtime_owned": sum(1 for r in rows if r.get("route") == "runtime-owned"),
        "route_tool_forced": sum(1 for r in rows if r.get("route") == "tool-forced"),
        "route_tool_optional": sum(1 for r in rows if r.get("route") == "tool-optional"),
    }
    kinds = defaultdict(int)
    for r in rows:
        if r.get("exact_takeover"):
            kinds[r.get("exact_kind")] += 1
    s["exact_kinds"] = dict(sorted(kinds.items()))
    return s


def pct(a: int, n: int) -> str:
    return f"{100.0 * a / n:.1f}%" if n else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", required=True, help="name=path.json (repeatable)")
    ap.add_argument("--group-by", default=None, help="item field for a per-group breakdown (e.g. data_source)")
    ap.add_argument("--out-dir", default="results/census")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exec-code", action="store_true",
                    help="also execute the code_output category (only for our own generated workloads)")
    args = ap.parse_args()

    os.chdir(ROOT)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[tuple[str, dict]] = []
    for spec in args.corpus:
        name, path = spec.split("=", 1)
        items = load_items(Path(path))
        if args.limit:
            items = items[: args.limit]
        rows = []
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for i, item in enumerate(items):
                problem = problem_of(item)
                gt = ground_truth_of(item)
                rec = {"corpus": name, "idx": i, "group": item.get(args.group_by) if args.group_by else None,
                       "ground_truth": gt}
                rec.update(census_item(problem, gt, exec_code=args.exec_code))
                rows.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summaries.append((name, summarize(rows)))
        if args.group_by:
            groups = defaultdict(list)
            for r in rows:
                groups[r["group"]].append(r)
            for g, grs in sorted(groups.items(), key=lambda kv: str(kv[0])):
                summaries.append((f"{name}/{g}", summarize(grs)))

    # tables
    header = ["corpus", "n", "exact fires", "exact takeover", "takeover correct", "takeover wrong",
              "file/log fires", "file/log takeover", "file/log correct", "file/log wrong", "code fires (not run)",
              "gate expose", "runtime-owned", "tool-forced", "tool-optional", "kinds"]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    csv_rows = [header]
    for name, s in summaries:
        n = s["n"]
        vals = [name, n,
                f"{s['exact_fires']} ({pct(s['exact_fires'], n)})",
                f"{s['exact_takeover']} ({pct(s['exact_takeover'], n)})",
                s["exact_correct"], s["exact_wrong"],
                f"{s['filelog_fires']} ({pct(s['filelog_fires'], n)})",
                f"{s['filelog_takeover']} ({pct(s['filelog_takeover'], n)})",
                s["filelog_correct"], s["filelog_wrong"], s["filelog_code_skipped"],
                f"{s['gate_expose']} ({pct(s['gate_expose'], n)})",
                s["route_runtime_owned"], s["route_tool_forced"], s["route_tool_optional"],
                ";".join(f"{k}:{v}" for k, v in s["exact_kinds"].items())]
        md.append("| " + " | ".join(str(v) for v in vals) + " |")
        csv_rows.append(vals)
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(csv_rows)
    (out_dir / "summary.json").write_text(json.dumps(dict(summaries), indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
