#!/usr/bin/env python3
"""Admission headroom per served model (Appendix: other served models).

For each model and draw: the strongest exposing baseline by mean accuracy, the exposure-only
ceiling (S0+R)/n and headroom K/n of Proposition 2 against that baseline, AgentRT's
accuracy margin over it, and energy per request of never-expose, that baseline and AgentRT.
Writes analysis_output/tables_headroom.tex. Usage: python3 scripts/make_headroom_table.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
N = 200
# label, matrix prefix, unforced prefix, direct prefix
FAMS = [("Qwen2.5-7B", "e2-7b", "sjson-unforced", "e2-7b-direct"),
        ("Llama-3.1-8B", "llama31-8b", "llama31-8b-sjson-unforced", "llama31-8b-direct"),
        ("Qwen3-8B", "qwen3-8b", "qwen3-8b-sjson-unforced", "qwen3-8b-direct"),
        ("Mistral-7B-v0.3", "mistral-7b", "mistral-7b-sjson-unforced", "mistral-7b-direct"),
        ("Qwen2.5-32B", "qwen25-32b", "qwen25-32b-sjson-unforced", "qwen25-32b-direct"),
        ("Qwen3.8-27B", "qwen38-27b", "qwen38-27b-sjson-unforced", "qwen38-27b-direct")]
EXPOSED = [("always-expose", "tool-forced", None), ("ReAct", "react", None), ("Self-Debugging", "self-debug", None),
           ("forced schema", "strict-json-guided", None), ("unforced schema", "strict-json", "unforced")]


def load(seed, variant, prefix):
    fs = sorted(glob.glob(f"results/smoke_e2_mixed_n200_r0p30_s{seed}_{variant}_n{N}_{prefix}-s{seed}-{variant}-n{N}_n{N}/*/eval_results_*.jsonl"))
    if not fs:
        return None
    return {json.loads(l)["input"]["messages"][-1]["content"]: float(json.loads(l)["score"]) >= 1 for l in open(fs[-1])}


def energy(prefix, seed, variant):
    p = f"results/policy_variants/{prefix}-s{seed}_hardware_energy_n{N}.csv"
    if not os.path.exists(p):
        return None
    for r in csv.DictReader(open(p)):
        if r["variant"] == variant:
            return float(r["energy_j"])
    return None


rows = []
for label, mp, up, dp in FAMS:
    per = {}
    for seed in (1, 2, 3):
        nv = load(seed, "no-tool", mp)
        ag = load(seed, "edgepte-learned-runtime-soft-truncate", dp)
        arms = {}
        for name, var, kind in EXPOSED:
            d = load(seed, var, up if kind == "unforced" else mp)
            if d:
                arms[name] = (d, var, up if kind == "unforced" else mp)
        per[seed] = (nv, ag, arms)
    # strongest exposing baseline by mean accuracy over draws
    means = {name: st.mean(sum(per[s][2][name][0].values()) / N for s in per if name in per[s][2]) for name in per[1][2]}
    best = max(means, key=means.get)
    ceil, head, margin, e_nv, e_b, e_ag = [], [], [], [], [], []
    for seed, (nv, ag, arms) in per.items():
        b, var, pref = arms[best]
        keys = list(nv)
        S0 = sum(nv.values()); R = sum((not nv[k]) and b[k] for k in keys); K = sum(nv[k] and (not b[k]) for k in keys)
        ceil.append((S0 + R) / N); head.append(K / N)
        margin.append(sum(ag.values()) / N - sum(b.values()) / N)
        en = energy(mp, seed, "no-tool"); eb = energy(pref, seed, var); ea = energy(dp, seed, "edgepte-learned-runtime-soft-truncate")
        e_nv.append(en / N if en else float("nan")); e_b.append(eb / N if eb else float("nan")); e_ag.append(ea / N if ea else float("nan"))
    rows.append((label, best, means[best], min(head), max(head), st.mean(ceil), 100 * st.mean(margin), st.mean(e_nv), st.mean(e_b), st.mean(e_ag)))
    print(f"{label:16s} best={best:15s} acc={means[best]:.3f} headroom {min(head):.3f}-{max(head):.3f} ceiling {st.mean(ceil):.3f} margin {100*st.mean(margin):+.1f} J/req {st.mean(e_nv):.0f}/{st.mean(e_b):.0f}/{st.mean(e_ag):.0f}")

out = [r"\begin{table}[h]", r"\centering\small",
       r"\caption{What admission is worth on each served model, three draws. The strongest exposing baseline is chosen by mean accuracy. Headroom is $K/n$ of Proposition~\ref{prop:ceiling} against that baseline, the share of requests it breaks, given as the range over draws, and the ceiling is $(S_0+R)/n$. Margin is \textsc{AgentRT}'s accuracy minus the baseline's, in points. Energy is joules per request, draw means.}",
       r"\label{tab:headroom}", r"\setlength{\tabcolsep}{2.5pt}",
       r"\begin{tabular}{llrrrrrr}", r"\toprule",
       r"Model & Strongest exposing baseline & Headroom & Ceiling & Margin & \multicolumn{3}{c}{J/request} \\",
       r"\cmidrule(lr){6-8}", r" & & & & & never & baseline & \textsc{AgentRT} \\", r"\midrule"]
for label, best, bacc, h0, h1, c, m, en, eb, ea in rows:
    out.append(f"{label} & {best} ({bacc:.3f}) & ${h0:.2f}$ to ${h1:.2f}$ & ${c:.3f}$ & ${m:+.1f}$ & ${en:.0f}$ & ${eb:.0f}$ & ${ea:.0f}$ \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path("analysis_output/tables_headroom.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote analysis_output/tables_headroom.tex")
