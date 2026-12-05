#!/usr/bin/env python3
"""Accuracy and energy per solved task for a file/log campaign (one run per arm).

    python3 scripts/analyze_filelog_runs.py --prefix filelog-rerun-qwen25-7b   --stem agentrt_fileqa_n100_s20260519
    python3 scripts/analyze_filelog_runs.py --prefix filelog-para8k-qwen25-7b --stem agentrt_fileqa_n100_s20260519_paraphrased

Runs are addressed by prefix and stem and must resolve to exactly one result file per arm.
"""
from __future__ import annotations
import argparse, csv, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["no-tool", "tool-forced", "strict-json", "lint-repair-truncate", "budget-soft-fallback",
        "edgepte-learned-runtime-soft-truncate", "agentrt-filelog-adapter"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True); ap.add_argument("--stem", required=True); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    try:
        energy = {r["variant"]: float(r["energy_j"]) for r in csv.DictReader(open(os.path.join(ROOT, "results", "policy_variants", f"{a.prefix}_hardware_energy_n{a.n}.csv")))}
    except FileNotFoundError:
        energy = {}
    print(f"{'arm':40s} {'acc':>6s} {'J/solved':>9s} {'ok/n':>8s}")
    for v in ARMS:
        pat = os.path.join(ROOT, "results", f"smoke_{a.stem}_{v}_n{a.n}_{a.prefix}-{v}-n{a.n}_n{a.n}", "*", "eval_results_*.jsonl")
        hits = sorted(glob.glob(pat))
        if len(hits) != 1:
            print(f"{v:40s} {'?':>6s}   ({len(hits)} runs match {pat})"); continue
        rows = [json.loads(l) for l in open(hits[0])]
        ok = sum(float(r.get("score") or 0) >= 1.0 for r in rows); n = len(rows)
        e = energy.get(v)
        js = f"{e/ok:9.1f}" if (e and ok) else f"{'-':>9s}"
        print(f"{v:40s} {ok/n:6.3f} {js} {ok:4d}/{n}")

if __name__ == "__main__":
    main()
