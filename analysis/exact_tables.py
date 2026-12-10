#!/usr/bin/env python3
"""Print the rows of Supplementary Tables S11 (tab:exact) and S12 (tab:exact-models): solved
requests under the recorded score (S0) and under exact match alone (S1).

    python scripts/rescore_exact_match.py        # writes analysis_output/exact_match.json
    python analysis/exact_tables.py [--table exact|models|all]

S11: results/S0|S1/main/<wording>/rows/<arm>/solved (1,000 requests per wording) and the paired
     test of AgentRT against each row under S1 (results/S1/main/<wording>/tests/ours_minus_baseline/all
     or ours_minus_pf/all). Accuracies are solved / 1000. Rounded once, half up.
S12: results/S0|S1/families/<model>/rows (never, AgentRT, strongest exposing baseline under S0),
     results/S0|S1/late/M2/mistral-7b/december (the Self-Debugging baseline of Mistral-7B-v0.3) and
     results/S0|S1/late/M4/september (Qwen2.5-1.5B, draw 1).
"""
from __future__ import annotations

import argparse
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
OURS = "edgepte-learned-runtime-soft-truncate"

ARMS = ["never", "always", "react", "fewshot", "selfdebug", "confgate", "selfroute", "forced", "prunetir", "unforced", "ours", "noroute",
        "pf_never", "pf_unforced", "pf_react", "pf_selfdebug"]
NAME = {"never": "Never expose", "always": "Always expose", "react": "ReAct", "fewshot": "Few-shot prompting", "selfdebug": "Self-Debugging-style",
        "confgate": "Confidence gate", "selfroute": "Self-routing", "forced": "Forced schema-constrained call", "prunetir": "PruneTIR-style",
        "unforced": "Schema-constrained, unforced", "ours": r"\textsc{AgentRT}", "noroute": r"\quad without runtime-owned route",
        "pf_never": "Frozen parser, then never-expose", "pf_unforced": "Frozen parser, then unforced schema", "pf_react": "Frozen parser, then ReAct",
        "pf_selfdebug": "Frozen parser, then Self-Debugging"}
FAM = [("llama31-8b", "Llama-3.1-8B"), ("qwen3-8b", "Qwen3-8B"), ("mistral-7b", "Mistral-7B-v0.3"),
       ("qwen25-32b", "Qwen2.5-32B"), ("qwen38-27b", "Qwen3.8-27B")]
BNAME = {"always": "always-expose", "react": "ReAct", "selfdebug": "Self-Debugging", "forced": "forced schema", "unforced": "unforced schema",
         "self-debug": "Self-Debugging", "tool-forced": "always-expose", "strict-json-guided": "forced schema", "strict-json": "unforced schema",
         "tool-optional-fewshot": "few-shot prompting", "confidence-gate": "confidence gate", "self-route": "self-routing", "prunetir": "PruneTIR"}


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def dcell(x):
    d = hu(x["diff"], "0.1")
    d = ("+" + d) if float(d) > 0 else d.replace("-", "{-}")
    iv = f"[{hu(x['lo'], '0.1')},{hu(x['hi'], '0.1')}]".replace("-", "{-}")
    return f"${d}$ {{\\footnotesize ${iv}$}}"


def exact(J):
    R0, R1 = J["results"]["S0"], J["results"]["S1"]
    out = []
    for a in ARMS:
        cells = [NAME[a]]
        for w in ("held-out", "generator"):
            s0, s1 = R0["main"][w]["rows"][a]["solved"], R1["main"][w]["rows"][a]["solved"]
            n0, n1 = R0["main"][w]["rows"][a]["n"], R1["main"][w]["rows"][a]["n"]
            if a == "ours":
                lead = "--"
            else:
                t = R1["main"][w]["tests"]
                lead = dcell(t["ours_minus_baseline"]["all"].get(a) or t["ours_minus_pf"]["all"][a])
            cells += [f"${hu(s0 / n0, '0.001')}$", f"${hu(s1 / n1, '0.001')}$", lead]
        out.append(" & ".join(cells) + r" \\")
        if a == "noroute":
            out.append(r"\midrule")
    return out


def models(J):
    R0, R1 = J["results"]["S0"], J["results"]["S1"]
    out = []
    for mdl, label in FAM:
        f0, f1 = R0["families"][mdl]["rows"], R1["families"][mdl]["rows"]
        if mdl == "mistral-7b":     # the baseline row of Table S15 is the December Self-Debugging rerun
            b0, b1, bname = R0["late"]["M2"][mdl]["december"]["solved"], R1["late"]["M2"][mdl]["december"]["solved"], "Self-Debugging"
        else:
            base = R0["families"][mdl]["strongest_exposing"]
            b0, b1, bname = f0[base]["solved"], f1[base]["solved"], BNAME[base]
        out.append(f"{label} & ${f0['never']['solved']}$ & ${f1['never']['solved']}$ & {bname} & ${b0}$ & ${b1}$ & "
                   f"${f0['ours']['solved']}$ & ${f1['ours']['solved']}$ \\\\")
    m0, m1 = R0["late"]["M4"]["september"], R1["late"]["M4"]["september"]
    base = max((v for v in m0 if v not in ("no-tool", OURS)), key=lambda v: m0[v]["solved"])
    out.append(f"Qwen2.5-1.5B & ${m0['no-tool']['solved']}$ & ${m1['no-tool']['solved']}$ & {BNAME.get(base, base)} & "
               f"${m0[base]['solved']}$ & ${m1[base]['solved']}$ & ${m0[OURS]['solved']}$ & ${m1[OURS]['solved']}$ \\\\")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["exact", "models", "all"], default="all")
    a = ap.parse_args()
    J = json.load(open(os.path.join(OUT, "exact_match.json"), encoding="utf-8"))
    if a.table in ("exact", "all"):
        print("% Table S11 (tab:exact)")
        print("\n".join(exact(J)))
    if a.table in ("models", "all"):
        print("% Table S12 (tab:exact-models)")
        print("\n".join(models(J)))


if __name__ == "__main__":
    main()
