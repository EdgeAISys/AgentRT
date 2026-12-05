#!/usr/bin/env python3
"""Emit the results table for a paraphrased workload (or, for checking the plumbing, the
original one) from the committed result files, in the same shape as Table 1.

    python3 scripts/make_paraphrase_table.py --stem e2p_mixed --prefix e2p-7b \\
        --extra "\\quad without the runtime-owned route=edgepte-learned-runtime-soft-truncate@ablp-notmpl" \\
        --extra "Schema-constrained, unforced=strict-json@sjsonp-unforced"
    python3 scripts/make_paraphrase_table.py --stem e2_mixed --prefix e2-7b   # reproduces Table 1's rows

Rows are resolved through _run_paths (exactly one run per variant/draw or a hard error).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from _run_paths import eval_results  # noqa: E402

SEEDS = ["1", "2", "3"]
ORDER = [("no-tool", "Never expose"), ("tool-forced", "Always expose"),
         ("react", r"ReAct~\citep{yao2022react}"), ("tool-optional-fewshot", "Few-shot prompting"),
         ("self-debug", r"Self-Debugging-style~\citep{chen2024selfdebug}"),
         ("confidence-gate", r"Confidence gate~\citep{jiang2023flare}"), ("self-route", "Self-routing"),
         ("strict-json-guided", "Forced schema-constrained call"),
         ("prunetir", r"PruneTIR-style~\citep{zhang2026prunetir}")]
_T95 = {1: 12.706, 2: 4.303, 3: 3.182}


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def rows(seed, v, prefix, stem):
    p = eval_results(v, seed, prefix, optional=True, stem=stem)
    if not p:
        return None
    out = {}
    for l in open(p):
        r = json.loads(l)
        out[key(r.get("messages"))] = float(r.get("score") or 0) >= 1.0
    # A run that is still being written looks like a finished run with fewer rows, and
    # a table built from it is wrong without any error. Refuse partial files.
    if len(out) != 200:
        raise SystemExit(f"{p}: {len(out)} rows, expected 200 (run incomplete or duplicated keys)")
    return out


def energy(seed, prefix):
    try:
        return {r["variant"]: float(r["energy_j"]) for r in
                csv.DictReader(open(os.path.join(ROOT, "results", "policy_variants", f"{prefix}-s{seed}_hardware_energy_n200.csv")))}
    except FileNotFoundError:
        return {}


def ci(xs):
    if not xs: return (float("nan"), 0.0)
    if len(xs) < 2: return (xs[0], 0.0)
    return (st.mean(xs), _T95.get(len(xs) - 1, 1.96) * st.stdev(xs) / len(xs) ** 0.5)


def f(m, h, prec=3):
    return f"${m:.{prec}f}\\pm{h:.{prec}f}$" if h else f"${m:.{prec}f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="e2p_mixed")
    ap.add_argument("--prefix", default="e2p-7b")
    ap.add_argument("--ours-prefix", default=None, help="prefix of the AgentRT run (default: --prefix)")
    ap.add_argument("--extra", action="append", default=[], help='"Label=variant@prefix" rows appended after AgentRT')
    ap.add_argument("--label", default="tab:paraphrase")
    ap.add_argument("--caption", default="Held-out paraphrased workload, the three draws of Table~\\ref{tab:main} with the sixty synthetic requests per draw re-worded from the held-out template bank; Math500 half, parameters and answers unchanged.")
    ap.add_argument("--plain", action="store_true", help="print a plain-text table instead of LaTeX")
    args = ap.parse_args()
    src = {s: {key(i.get("messages")): i.get("data_source")
               for i in json.load(open(os.path.join(ROOT, "data", f"{args.stem}_n200_r0p30_s{s}.json")))} for s in SEEDS}
    plan = [(v, name, args.prefix) for v, name in ORDER]
    plan.append(("edgepte-learned-runtime-soft-truncate", r"\textsc{AgentRT}", args.ours_prefix or args.prefix))
    plan = [(v, name, pfx, args.stem) for v, name, pfx in plan]
    for e in args.extra:
        label, rest = e.split("=", 1)
        parts = rest.split("@")
        v, pfx = parts[0], parts[1]
        stem = parts[2] if len(parts) > 2 else args.stem
        plan.append((v, label, pfx, stem))
    srcs = {args.stem: src}
    lines = []
    for v, name, prefix, stem in plan:
        if stem not in srcs:
            srcs[stem] = {s: {key(i.get("messages")): i.get("data_source")
                              for i in json.load(open(os.path.join(ROOT, "data", f"{stem}_n200_r0p30_s{s}.json")))} for s in SEEDS}
        accs, js, mm, yy = [], [], [], []
        for s in SEEDS:
            r = rows(s, v, prefix, stem)
            if not r: continue
            a = sum(r.values()) / len(r); accs.append(a)
            e = energy(s, prefix).get(v)
            if e and a > 0: js.append(e / (a * len(r)))
            m = [ok for k, ok in r.items() if srcs[stem][s].get(k) == "math500"]
            y = [ok for k, ok in r.items() if srcs[stem][s].get(k) == "synthetic_python_heavy"]
            if m: mm.append(sum(m) / len(m))
            if y: yy.append(sum(y) / len(y))
        if not accs:
            print(f"% {name}: no runs found for {v}@{prefix} stem={args.stem}", file=sys.stderr); continue
        if args.plain:
            lines.append(f"{name:48s} n={len(accs)} acc={ci(accs)[0]:.3f}±{ci(accs)[1]:.3f} J={ci(js)[0]:.1f}±{ci(js)[1]:.1f} notool={ci(mm)[0]:.3f} tool={ci(yy)[0]:.3f}")
        else:
            lines.append(f"{name} & {f(*ci(accs))} & {f(*ci(js), 1)} & {f(*ci(mm))} & {f(*ci(yy))} \\\\")
    if args.plain:
        print("\n".join(lines)); return
    print("\\begin{table}[t]\n\\centering\\small\n\\caption{" + args.caption + "}\n\\label{" + args.label + "}\n"
          "\\setlength{\\tabcolsep}{3.6pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nPolicy & Accuracy & J/solved & No tool & Tool \\\\\n\\midrule")
    print("\n".join(lines))
    print("\\bottomrule\n\\end{tabular}\n\\end{table}")


if __name__ == "__main__":
    main()
