#!/usr/bin/env python3
"""End-to-end results on the external workloads (Appendix: coverage on external workloads).

Reads the per-request records and the per-variant energy CSVs of the ext-* campaigns
(scripts/run_external_e2e_spark.sh, draws s1..s3) and writes analysis_output/tables_external.tex,
one block per workload with the arms never-expose, always-expose, unforced schema, AgentRT
and, where run, the file/log adapter. For each arm: accuracy, energy per solved task and
tool calls per request, as means over the available draws with the half-width of a
Student-t 95% interval when three draws exist; takeover counts are summed over draws.

Usage: python3 scripts/make_external_table.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

T95 = 4.303  # t_{.975, 2}
SEEDS = (1, 2, 3)

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from reward.reward_calculator import GoogleandPythonRewardCalculator as RC  # noqa: E402

WORKLOADS = [
    # (label, tag, stem, n, arms)
    ("DeepMind Mathematics, 300 questions per draw, 56 modules", "ext-dmmath-7b", "ext_dmmath_n300_r0p30", 300,
     [("Never expose", "", "no-tool"), ("Always expose", "", "tool-forced"),
      ("Unforced schema", "sjson-unforced-", "strict-json"),
      ("\\textsc{AgentRT}", "direct-", "edgepte-learned-runtime-soft-truncate")]),
    ("TabMWP, 300 questions per draw", "ext-tabmwp-7b", "ext_tabmwp_n300_r0p30", 300,
     [("Never expose", "", "no-tool"), ("Always expose", "", "tool-forced"),
      ("Unforced schema", "sjson-unforced-", "strict-json"),
      ("\\textsc{AgentRT}", "direct-", "edgepte-learned-runtime-soft-truncate"),
      ("\\quad with the file/log parser", "filelog-", "agentrt-filelog-adapter")]),
]


def records(tag, mid, stem, variant, n, seed):
    pat = f"results/smoke_{stem}_s{seed}_{variant}_n{n}_{tag}-{mid}s{seed}-{variant}-n{n}_n{n}/*/eval_results_*.jsonl"
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    rows = [json.loads(l) for l in open(fs[-1])]
    assert len(rows) == n, (fs[-1], len(rows))
    return rows


def energy(tag, mid, variant, n, seed):
    p = f"results/policy_variants/{tag}-{mid}s{seed}_hardware_energy_n{n}.csv"
    if not os.path.exists(p):
        return None
    for r in csv.DictReader(open(p)):
        if r["variant"] == variant:
            return float(r["energy_j"])
    return None


def key(r):
    return r["input"]["messages"][-1]["content"]


def is_takeover(r):
    tl = (r.get("time_stats") or {}).get("timeline") or []
    if any(e.get("type") == "agentrt_direct_final_answer" for e in tl):
        return True
    return str(r["input"].get("gate_decision", "")).endswith("-preexec")


def calls(r):
    tr = r.get("turn_record") or {}
    return sum(int(v.get("tool_calls", 0)) for v in tr.values() if isinstance(v, dict))


def mean_hw(xs):
    xs = [x for x in xs if x is not None and x == x]
    if not xs:
        return float("nan"), float("nan")
    if len(xs) < 3:
        return st.mean(xs), float("nan")
    return st.mean(xs), T95 * st.stdev(xs) / len(xs) ** 0.5


def fmt(m, h, d=3):
    if m != m:
        return "--"
    return f"${m:.{d}f}$" if h != h else f"${m:.{d}f}\\pm{h:.{d}f}$"


def main():
    out = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{End to end on two external workloads, three seeded draws of $300$ requests each, mean $\pm$ half-width of a Student-$t$ 95\% interval, under the settings of Table~\ref{tab:main}. Calls are model-issued tool calls per request. Each block ends with the takeover count of the frozen parsers over the three draws and how many of those takeovers the parser answered correctly.}",
           r"\label{tab:external}", r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{lrrr}", r"\toprule",
           r"Policy & Accuracy & J/solved & Calls/req \\"]
    summary = {}
    for label, tag, stem, n, arms in WORKLOADS:
        out.append(r"\midrule\multicolumn{4}{l}{\textit{" + label + r"}}\\")
        per_arm = {name: {"acc": [], "jps": [], "calls": []} for name, _, _ in arms}
        taken_total, parser_right, draws = 0, 0, 0
        for seed in SEEDS:
            arm_rows = {}
            for name, mid, variant in arms:
                rows = records(tag, mid, stem, variant, n, seed)
                if rows is None:
                    continue
                arm_rows[name] = (rows, energy(tag, mid, variant, n, seed))
            if not arm_rows:
                continue
            draws += 1
            taken = set()
            for name, (rows, _) in arm_rows.items():
                if name.startswith("\\textsc") or "parser" in name:
                    for r in rows:
                        if is_takeover(r) and key(r) not in taken:
                            taken.add(key(r))
                            stdout = r["input"].get("agentrt_filelog_adapter_stdout") or r["input"].get("agentrt_preexec_stdout")
                            if stdout is not None:
                                parser_right += bool(RC._exact_match(RC._extract_final_answer(str(stdout)), str(r["ground_truth"])))
                            else:
                                parser_right += float(r["score"]) >= 1
            taken_total += len(taken)
            for name, (rows, e) in arm_rows.items():
                solved = sum(float(r["score"]) >= 1 for r in rows)
                per_arm[name]["acc"].append(solved / n)
                per_arm[name]["jps"].append(e / solved if (e is not None and solved) else float("nan"))
                per_arm[name]["calls"].append(sum(calls(r) for r in rows) / n)
        summary[label] = {"draws": draws, "taken": taken_total, "parser_right": parser_right}
        for name, _, _ in arms:
            a = per_arm[name]
            if not a["acc"]:
                print(f"missing {tag} {name}", file=sys.stderr)
                continue
            am, ah = mean_hw(a["acc"]); jm, jh = mean_hw(a["jps"]); cm, ch = mean_hw(a["calls"])
            out.append(f"{name} & {fmt(am, ah)} & {fmt(jm, jh, 1)} & {fmt(cm, ch, 2)} \\\\")
            summary[label][name] = dict(acc=a["acc"], jps=a["jps"], calls=a["calls"])
        out.append(r"\multicolumn{4}{l}{\footnotesize taken over: " + f"{taken_total} of {n * draws}, parser right on {parser_right}" + r"}\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path("analysis_output/tables_external.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    Path("analysis_output/external_e2e_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
