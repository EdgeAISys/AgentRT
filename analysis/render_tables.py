#!/usr/bin/env python3
"""Print the LaTeX rows of manuscript tables whose cells are assembled from the analysis JSON files.

The numbers are computed by the scripts below. This file only formats them, with the same
rounding (half up) and the same layout that the manuscript uses. It edits nothing.

    python scripts/make_r1_tables.py --wording held-out     # writes analysis_output/main_tables.json, rows_*_latex.txt
    python scripts/make_r1_text_numbers.py                  # writes analysis_output/text_numbers.json
    python scripts/make_r1_late_numbers.py                  # writes analysis_output/late_numbers.json
    python analysis/render_tables.py [--table quadrants|attribution|coverage|families7b|headroom|ablation|repeat|all]

Sources
  quadrants    (main Table 1)  text_numbers.json  held-out / quad_react / per_draw / <draw> / table
  attribution  (main Table 3)  text_numbers.json  <wording> / res / attribution
  coverage     (main Table 4)  text_numbers.json  coverage / 3   (exact-computation block, first three columns)
  families7b   (Table S15)     late_numbers.json  M5 / rows, T3 / rows, M2 / mistral-7b / december
  headroom     (main Table 6)  late_numbers.json  M5 / headroom, M2 / mistral-7b / headroom_recomputed
  ablation     (main Table 7)  late_numbers.json  T2 / <wording> / rows
  repeat       (Suppl. S7)     text_numbers.json  <wording> / res / repeat
"""
from __future__ import annotations

import argparse
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def pm(v, q="0.001"):
    return f"${hu(v[0], q)}\\pm{hu(v[1], q)}$"


def f1(x):
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s


def sgn(x):
    s = f1(x)
    return s if s.startswith("-") or s == "0.0" else "+" + s


# ------------------------------------------------------------------ Table 1
def quadrants():
    q = load("text_numbers.json")["held-out"]["quad_react"]["per_draw"]
    tot = {k: sum(q[s]["table"][k] for s in q) for k in q["1"]["table"]}
    out = [f"% draws {','.join(sorted(q))}, ReAct-style optional tool use vs never-expose, held-out wording"]
    for d, name in (("+1", "rescued"), ("+0", "unchanged"), ("-1", "broken")):
        sym = d if d != "+0" else "0"
        out.append(f"$\\Delta={sym}$ ({name}) & {tot[d + '|g>0']} & {tot[d + '|g<=0']} \\\\")
    return out


# ------------------------------------------------------------------ Table 3
def attribution():
    J = load("text_numbers.json")
    names = [("never", "Never expose"), ("pf_never", r"\quad + frozen parser"), ("noguards", r"\quad + admission gate"),
             ("ours", r"\quad + execution constraints (\textsc{AgentRT})")]

    def cell(a, row, sub):
        k, n = a["acc"][row][sub]
        s = f"${k / n:.3f}$"
        if row != "never":
            d = a["incr"][row][sub]
            s += rf" {{\footnotesize ${sgn(d['diff'])}$ $[{f1(d['lo'])},{f1(d['hi'])}]$}}"
        return s

    out = []
    for w, title in (("held-out", "Held-out wording"), ("generator", "Generator wording")):
        a = J[w]["res"]["attribution"]
        out.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{title}}}}}\\")
        for key, name in names:
            out.append(f"{name} & " + " & ".join(cell(a, key, s) for s in ("math500", "exact", "all")) + r" \\")
    return out


# ------------------------------------------------------------------ Table 4 (exact-computation block)
COV_CLASSES = [("modular_power", "Modular power"), ("binomial_prefix_sum", "Binomial prefix sum"), ("determinant", "Determinant"),
               ("matrix_product_entry", "Matrix product entry"), ("linear_recurrence", "Linear recurrence"),
               ("gcd", "Greatest common divisor"), ("fraction_sum", "Fraction sum"), ("modular_polynomial_sum", "Modular polynomial sum")]


def coverage():
    c = load("text_numbers.json")["coverage"]["3"]
    banks = ("generator", "dev", "heldout")
    out = ["% columns Generator, Development, Held-out (draws 1-3). The model-written column comes from",
           "% scripts/check_synth_paraphrase.py --bank llm; the file/log block from scripts/check_filelog_paraphrase.py --bank <bank>."]
    tot = {b: [0, 0] for b in banks}
    for key, name in COV_CLASSES:
        cells = []
        for b in banks:
            x = c[b][key]
            tot[b][0] += x["correct"]; tot[b][1] += x["n"]
            cells.append(f"{x['correct']}/{x['n']}")
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
    out.append(r"\quad exact computation, total & " + " & ".join(f"{tot[b][0]:,}/{tot[b][1]:,}".replace(",", "{,}") for b in banks) + r" \\")
    return out


# ------------------------------------------------------------------ Table S15 (Qwen2.5-7B block and the Mistral Self-Debugging row)
def cells(r):
    return " & ".join([pm(r["acc"]), pm(r["j_per_solved"], "0.1"), pm(r["neg"]), pm(r["pos"])])


def families7b():
    L = load("late_numbers.json")
    R5, T3 = L["M5"]["rows"], L["T3"]["rows"]
    out = [r"\multicolumn{5}{l}{\emph{Qwen2.5-7B}} \\",
           "Never expose & " + cells(R5["never"]) + r" \\",
           "Always expose & " + cells(R5["always"]) + r" \\",
           "Strongest baseline (unforced schema) & " + cells(R5["unforced"]) + r" \\",
           r"\textsc{AgentRT} & " + cells(R5["ours"]) + r" \\",
           r"\quad model relays payload & " + cells(T3["relay"]) + r" \\",
           r"\quad model copies result & " + cells(T3["preexec"]) + r" \\",
           r"\quad without runtime-owned route & " + cells(R5["noroute"]) + r" \\",
           "% Mistral-7B-v0.3, December rerun with the corrected few-shot example",
           "Strongest baseline (Self-Debugging) & " + cells(L["M2"]["mistral-7b"]["december"]) + r" \\"]
    return out


# ------------------------------------------------------------------ Table 6 (Qwen2.5-7B and Mistral rows)
def headroom_row(model, label, acc, h):
    k = [d["K"] / d["n"] for d in h["per_draw"]]
    jr = h["j_per_request"]
    sign = "+" if h["margin_points"] >= 0 else ""
    return (rf"{model} & {label} ({hu(acc, '0.001')}) & ${hu(min(k), '0.01')}$ to ${hu(max(k), '0.01')}$ & ${hu(h['ceiling_mean'], '0.001')}$ & "
            rf"${sign}{hu(h['margin_points'], '0.1')}$ & ${hu(jr['never'], '1')}$ & ${hu(jr['baseline'], '1')}$ & ${hu(jr['agentrt'], '1')}$ \\")


def headroom():
    L = load("late_numbers.json")
    M5, md = L["M5"], L["M2"]["mistral-7b"]
    return [headroom_row("Qwen2.5-7B", "unforced schema", M5["rows"]["unforced"]["acc"][0], M5["headroom"]),
            headroom_row("Mistral-7B-v0.3", "Self-Debugging", md["december"]["acc"][0], md["headroom_recomputed"]["row_with_strongest"])]


# ------------------------------------------------------------------ Table 7
def ablation():
    T2 = load("late_numbers.json")["T2"]
    arms = [("gate_only", "Admission + runtime route only"), ("runtime", r"\quad + trajectory budget and payload repair"),
            ("full", r"\quad + output isolation (full \textsc{AgentRT})")]
    out = []
    for w, title in (("held-out", "Held-out wording"), ("generator", "Generator wording")):
        out.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}}\\")
        for k, name in arms:
            r = T2[w]["rows"][k]
            out.append(f"{name} & {pm(r['acc'])} & {pm(r['calls_per_request'])} & ${r['empty_obs_total']}$ & "
                       f"${sum(r['edgepte_linter_repaired_per_draw'])}$ & ${sum(r['edgepte_budget_interventions_per_draw'])}$ \\\\")
    return out


# ------------------------------------------------------------------ Supplementary Table S7
def repeat():
    J = load("text_numbers.json")
    arms = [("never", "Never expose"), ("fewshot", "Few-shot prompting"), ("selfdebug", "Self-Debugging-style"),
            ("unforced", "Schema-constrained, unforced"), ("noroute", r"\textsc{AgentRT} without runtime-owned route"),
            ("ours", r"\textsc{AgentRT}")]
    out = []
    for w, title in (("held-out", "Held-out wording"), ("generator", "Generator wording")):
        R = J[w]["res"]["repeat"]
        out.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{title}}}}}\\")
        for k, name in arms:
            if k not in R:
                continue
            d = R[k]["draws"]
            a, b, f = (sum(x[key] for x in d) for key in ("primary_solved", "repeat_solved", "flips"))
            out.append(f"{name} & ${a}$ & ${b}$ & ${f}$ \\\\")
    return out


TABLES = {"quadrants": quadrants, "attribution": attribution, "coverage": coverage, "families7b": families7b,
          "headroom": headroom, "ablation": ablation, "repeat": repeat}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="all", choices=["all", *TABLES])
    a = ap.parse_args()
    for name in (TABLES if a.table == "all" else [a.table]):
        print(f"% ---- {name}")
        print("\n".join(TABLES[name]()))


if __name__ == "__main__":
    main()
