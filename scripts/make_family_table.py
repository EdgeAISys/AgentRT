#!/usr/bin/env python3
"""Second-model-family replication: one row block per served model.

For each family the script reads the same per-request result files the main table reads,
over the three original draws, and reports the quantities the C1 claim rests on:

  never-expose accuracy, overall and on the tool-negative (Math500) half
  always-expose accuracy, overall and on the tool-negative half
  exposure damage = never-expose minus always-expose on the tool-negative half
  strongest baseline (by mean accuracy) among the measured baselines, with J per solved task
  AgentRT accuracy, both halves, J per solved task
  AgentRT without the runtime-owned route

Families are given as  LABEL=PREFIX[:UNFORCED_PREFIX[:ABLATION_PREFIX]]  and default to the
paper's Qwen2.5-7B prefixes. Every result file must have 200 rows.

  python3 scripts/make_family_table.py \
      --family "Qwen2.5-7B=e2-7b:sjson-unforced:abl-notmpl" \
      --family "Llama-3.1-8B=llama31-8b:llama31-8b-sjson-unforced:llama31-8b-notmpl" \
      --family "Qwen3-8B=qwen3-8b:qwen3-8b-sjson-unforced:qwen3-8b-notmpl"
"""
import argparse
import csv
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results  # noqa: E402

SEEDS = ("1", "2", "3")
N = 200
T95 = 4.303
OURS = "edgepte-learned-runtime-soft-truncate"
BASELINES = ("tool-forced", "react", "self-debug", "strict-json-guided", "strict-json")
LABEL = {"tool-forced": "always-expose", "react": "ReAct", "self-debug": "Self-Debugging",
         "strict-json-guided": "forced schema", "strict-json": "unforced schema"}


def user_key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def halves(seed):
    wl = json.load(open(f"data/e2_mixed_n200_r0p30_s{seed}.json"))
    return {user_key(it.get("messages")): it.get("data_source") for it in wl}


def load(variant, seed, prefix):
    p = eval_results(variant, seed, prefix, optional=True)
    if not p:
        return None
    src = halves(seed)
    out = {"math500": [0, 0], "synthetic_python_heavy": [0, 0], "n": 0, "ok": 0}
    for line in open(p):
        r = json.loads(line)
        ok = float(r.get("score") or 0) >= 1.0
        s = src.get(user_key(r.get("messages")))
        if s in out:
            out[s][0] += ok
            out[s][1] += 1
        out["n"] += 1
        out["ok"] += ok
    if out["n"] != N:
        raise SystemExit(f"{p}: {out['n']} rows, expected {N}")
    return out


def energy(seed, prefix, variant):
    p = f"results/policy_variants/{prefix}-s{seed}_hardware_energy_n{N}.csv"
    if not os.path.exists(p):
        return None
    for r in csv.DictReader(open(p)):
        if r["variant"] == variant:
            return float(r["energy_j"])
    return None


def mean_hw(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    if len(xs) < 2:
        return xs[0], float("nan")
    return st.mean(xs), T95 * st.stdev(xs) / len(xs) ** 0.5


def fmt(m, h, d=3):
    if m != m:
        return "--"
    return f"${m:.{d}f}$" if h != h else f"${m:.{d}f}\\pm{h:.{d}f}$"


def family(label, prefix, unforced, ablation, extra=()):
    arms = {}
    for v in ("no-tool",) + BASELINES + (OURS,):
        pfx = unforced if v == "strict-json" else prefix
        per = []
        for s in SEEDS:
            d = load(v, s, pfx)
            if d is None:
                per = None
                break
            e = energy(s, pfx, v)
            per.append(dict(acc=d["ok"] / d["n"], neg=d["math500"][0] / d["math500"][1],
                            pos=d["synthetic_python_heavy"][0] / d["synthetic_python_heavy"][1],
                            jps=(e / d["ok"]) if (e is not None and d["ok"]) else None))
        if per:
            arms[v] = per
    abl = None
    if ablation and ablation != "none":
        per = []
        for s in SEEDS:
            d = load(OURS, s, ablation)
            if d is None:
                per = None
                break
            per.append(d["ok"] / d["n"])
        abl = per
    if "no-tool" not in arms or OURS not in arms:
        raise SystemExit(f"{label}: missing never-expose or AgentRT under prefix {prefix}")
    base_names = [v for v in BASELINES if v in arms]
    best = max(base_names, key=lambda v: st.mean(p["acc"] for p in arms[v]))
    row = dict(label=label, best=best)
    for v, k in (("no-tool", "never"), ("tool-forced", "always"), (best, "best"), (OURS, "ours")):
        if v not in arms:
            continue
        per = arms[v]
        for q in ("acc", "neg", "pos", "jps"):
            row[f"{k}_{q}"] = mean_hw([p[q] for p in per])
    if "tool-forced" in arms:
        row["damage"] = mean_hw([a["neg"] - b["neg"] for a, b in zip(arms["no-tool"], arms["tool-forced"])])
    row["abl_acc"] = mean_hw(abl) if abl else (float("nan"), float("nan"))
    # per-draw sign consistency of AgentRT against the strongest baseline
    row["wins_acc"] = sum(o["acc"] > b["acc"] for o, b in zip(arms[OURS], arms[best]))
    row["wins_j"] = sum((o["jps"] or 1e9) < (b["jps"] or 1e9) for o, b in zip(arms[OURS], arms[best]))
    row["per_draw"] = {v: [round(p["acc"], 3) for p in per] for v, per in arms.items()}
    row["extra"] = []
    for name, pfx in extra:
        per = []
        for s in SEEDS:
            d = load(OURS, s, pfx)
            if d is None:
                per = None
                break
            e = energy(s, pfx, OURS)
            per.append(dict(acc=d["ok"] / d["n"], neg=d["math500"][0] / d["math500"][1],
                            pos=d["synthetic_python_heavy"][0] / d["synthetic_python_heavy"][1],
                            jps=(e / d["ok"]) if (e is not None and d["ok"]) else None))
        if per:
            row["extra"].append((name, {q: mean_hw([p[q] for p in per]) for q in ("acc", "neg", "pos", "jps")},
                                 [round(p["acc"], 3) for p in per]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", action="append", default=[],
                    help="LABEL=PREFIX[:UNFORCED_PREFIX[:ABLATION_PREFIX]]")
    ap.add_argument("--latex", default=None, help="write the full LaTeX table (appendix) here")
    ap.add_argument("--latex-compact", default=None, help="write the compact main-text table here")
    ap.add_argument("--other-board", default="", help="comma-separated family labels whose direct rows were measured on the other unit")
    ap.add_argument("--ours-extra", action="append", default=[],
                    help="LABEL=PREFIX: another AgentRT configuration to report under the family whose "
                         "run prefix PREFIX starts with (e.g. 'runtime executes=llama31-8b-preexec')")
    a = ap.parse_args()
    fams = a.family or ["Qwen2.5-7B=e2-7b:sjson-unforced:abl-notmpl"]
    rows = []
    for spec in fams:
        label, rest = spec.split("=", 1)
        parts = rest.split(":")
        prefix = parts[0]
        unforced = parts[1] if len(parts) > 1 else f"{prefix}-sjson-unforced"
        ablation = parts[2] if len(parts) > 2 else f"{prefix}-notmpl"
        extra = []
        for spec2 in a.ours_extra:
            name, pfx = spec2.split("=", 1)
            if pfx.startswith(prefix + "-"):
                extra.append((name, pfx))
        rows.append(family(label, prefix, unforced, ablation, extra))

    for r in rows:
        print(f"\n== {r['label']}  (strongest measured baseline: {LABEL[r['best']]})")
        print(f"  never-expose   acc {fmt(*r['never_acc'])}  tool-neg {fmt(*r['never_neg'])}  tool-pos {fmt(*r['never_pos'])}  J/solved {fmt(*r['never_jps'], 1)}")
        if "always_acc" in r:
            print(f"  always-expose  acc {fmt(*r['always_acc'])}  tool-neg {fmt(*r['always_neg'])}  tool-pos {fmt(*r['always_pos'])}  J/solved {fmt(*r['always_jps'], 1)}")
            print(f"  exposure damage on the tool-negative half: {fmt(*r['damage'])}")
        print(f"  best baseline  acc {fmt(*r['best_acc'])}  tool-neg {fmt(*r['best_neg'])}  tool-pos {fmt(*r['best_pos'])}  J/solved {fmt(*r['best_jps'], 1)}")
        print(f"  AgentRT        acc {fmt(*r['ours_acc'])}  tool-neg {fmt(*r['ours_neg'])}  tool-pos {fmt(*r['ours_pos'])}  J/solved {fmt(*r['ours_jps'], 1)}")
        print(f"  AgentRT, no route: acc {fmt(*r['abl_acc'])}")
        print(f"  AgentRT ahead of the best baseline on {r['wins_acc']}/3 draws (accuracy), {r['wins_j']}/3 (energy)")
        for name, m, per in r["extra"]:
            print(f"  AgentRT, {name}: acc {fmt(*m['acc'])}  tool-neg {fmt(*m['neg'])}  tool-pos {fmt(*m['pos'])}  J/solved {fmt(*m['jps'], 1)}  per draw {per}")
        print("  per draw:", r["per_draw"])

    if a.latex:
        # One block per family. The AgentRT row is the runtime-answers configuration when an
        # --ours-extra labelled "direct" exists for the family; the two relay variants follow.
        lines = []
        for r in rows:
            ex = {name: (m, per) for name, m, per in r["extra"]}
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{r['label']}}}}} \\\\")
            lines.append(f"Never expose & {fmt(*r['never_acc'])} & {fmt(*r['never_jps'], 1)} & {fmt(*r['never_neg'])} & {fmt(*r['never_pos'])} \\\\")
            if "always_acc" in r:
                lines.append(f"Always expose & {fmt(*r['always_acc'])} & {fmt(*r['always_jps'], 1)} & {fmt(*r['always_neg'])} & {fmt(*r['always_pos'])} \\\\")
            lines.append(f"Strongest baseline ({LABEL[r['best']]}) & {fmt(*r['best_acc'])} & {fmt(*r['best_jps'], 1)} & {fmt(*r['best_neg'])} & {fmt(*r['best_pos'])} \\\\")
            if "direct" in ex:
                m = ex["direct"][0]
                lines.append(f"\\textsc{{AgentRT}} & {fmt(*m['acc'])} & {fmt(*m['jps'], 1)} & {fmt(*m['neg'])} & {fmt(*m['pos'])} \\\\")
                lines.append(f"\\quad model relays the payload & {fmt(*r['ours_acc'])} & {fmt(*r['ours_jps'], 1)} & {fmt(*r['ours_neg'])} & {fmt(*r['ours_pos'])} \\\\")
            else:
                lines.append(f"\\textsc{{AgentRT}} & {fmt(*r['ours_acc'])} & {fmt(*r['ours_jps'], 1)} & {fmt(*r['ours_neg'])} & {fmt(*r['ours_pos'])} \\\\")
            if "copy" in ex:
                m = ex["copy"][0]
                lines.append(f"\\quad model copies the result & {fmt(*m['acc'])} & {fmt(*m['jps'], 1)} & {fmt(*m['neg'])} & {fmt(*m['pos'])} \\\\")
            lines.append(f"\\quad without the runtime-owned route & {fmt(*r['abl_acc'])} & & & \\\\")
        head = r"""\begin{table}[h]
\centering\small
\caption{The exposure decision on six served models, three draws each, mean $\pm$
half-width of a Student-$t$ 95\% interval. \textsc{AgentRT} is the configuration of
Table~\ref{tab:main}, in which the runtime executes the exact-computation payload and answers.
The two indented rows instead relay that payload or its printed result through the model.
Qwen3.8-27B is served with a $2{,}048$-token generation cap and an $8{,}192$-token context,
since at the $768$-token cap of the other rows half of its answers are cut off.}
\label{tab:families}
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{lrrrr}
\toprule
Policy & Accuracy & J/solved & No tool & Tool \\
\midrule
"""
        tail = r"""\bottomrule
\end{tabular}
\end{table}
"""
        open(a.latex, "w").write(head + "\n".join(lines) + "\n" + tail)
        print("wrote", a.latex)
    if a.latex_compact:
        write_compact(rows, a.latex_compact, set(x.strip() for x in a.other_board.split(",") if x.strip()))


def write_compact(rows, path, other_board):
    """Main-text table: one row per family, means only (intervals live in the appendix table)."""
    def m(x): return x[0]
    lines = [r"""\begin{table}[t]
\centering\small
\caption{Six served models, draw means. Exposure cost is never-expose minus always-expose on
the tool-negative half, in points. $\dagger$Energy from a second GB10 unit.
$\ddagger$See Appendix~\ref{app:families}.}
\label{tab:families-main}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrr}
\toprule
Model & Exposure cost & Strongest baseline & \textsc{AgentRT} & No route \\
\midrule"""]
    for r in rows:
        ex = {name: (mm, per) for name, mm, per in r["extra"]}
        ours = ex["direct"][0] if "direct" in ex else {q: r[f"ours_{q}"] for q in ("acc", "jps")}
        # strongest arm including never-expose
        cands = [("never-expose", m(r["never_acc"]), m(r["never_jps"])), (LABEL[r["best"]], m(r["best_acc"]), m(r["best_jps"]))]
        bname, bacc, bj = max(cands, key=lambda t: t[1])
        dag = r"$^\dagger$" if r["label"] in other_board else ""
        lab = r["label"] + (r"$^\ddagger$" if r["label"].startswith("Qwen3.8") else "")
        lines.append(f"{lab} & ${100 * m(r['damage']):+.1f}$ & ${bacc:.3f}$ / ${bj:.0f}$\\,J ({bname}) & "
                     f"${m(ours['acc']):.3f}$ / ${m(ours['jps']):.0f}$\\,J{dag} & ${m(r['abl_acc']):.3f}$ \\\\")
    lines.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
