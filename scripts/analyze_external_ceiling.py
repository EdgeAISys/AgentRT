#!/usr/bin/env python3
"""Exposure-only ceiling (Proposition 2) on the external workloads.

For each ext-* workload and draw, S0 = requests never-expose solves, R and K = requests an
exposed arm rescues and breaks relative to never-expose, ceiling = (S0+R)/n, headroom = K/n,
and AgentRT's rescued/broken counts against never-expose. Reads the same records as
scripts/make_external_table.py. Usage: python3 scripts/analyze_external_ceiling.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
N = 300
WL = [("DeepMind Mathematics", "ext-dmmath-7b", "ext_dmmath_n300_r0p30"),
      ("TabMWP", "ext-tabmwp-7b", "ext_tabmwp_n300_r0p30")]
ARMS = [("never", "no-tool", ""), ("always", "tool-forced", ""), ("unforced", "strict-json", "sjson-unforced-"),
        ("agentrt", "edgepte-learned-runtime-soft-truncate", "direct-")]


def load(tag, stem, seed, variant, mid):
    pat = f"results/smoke_{stem}_s{seed}_{variant}_n{N}_{tag}-{mid}s{seed}-{variant}-n{N}_n{N}/*/eval_results_*.jsonl"
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    rows = [json.loads(l) for l in open(fs[-1])]
    return {r["input"]["messages"][-1]["content"]: float(r["score"]) >= 1 for r in rows}


for label, tag, stem in WL:
    for seed in (1, 2, 3):
        arms = {}
        for name, variant, mid in ARMS:
            d = load(tag, stem, seed, variant, mid)
            if d is None:
                break
            arms[name] = d
        if len(arms) < 4:
            continue
        keys = list(arms["never"])
        nv = arms["never"]
        S0 = sum(nv[k] for k in keys)
        line = f"{label} draw {seed}: S0={S0} never={S0/N:.3f} agentrt={sum(arms['agentrt'].values())/N:.3f}"
        for ex in ("always", "unforced"):
            R = sum((not nv[k]) and arms[ex][k] for k in keys)
            K = sum(nv[k] and (not arms[ex][k]) for k in keys)
            line += f" | vs {ex}: acc={sum(arms[ex].values())/N:.3f} R={R} K={K} ceiling={(S0+R)/N:.3f} headroom={K/N:.3f}"
        ag = arms["agentrt"]
        line += f" | agentrt rescued={sum((not nv[k]) and ag[k] for k in keys)} broken={sum(nv[k] and (not ag[k]) for k in keys)}"
        print(line)
