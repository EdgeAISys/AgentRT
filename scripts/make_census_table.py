#!/usr/bin/env python3
"""LaTeX tables for the coverage census (Appendix: coverage on external workloads).

Reads results/census/{own,external}/summary.json written by scripts/coverage_census.py and
writes two table environments:

  analysis_output/tables_census.tex         one row per corpus (tab:census)
  analysis_output/tables_census_dmmath.tex  DeepMind Mathematics per module (tab:census-dmmath)

Usage: python3 scripts/make_census_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = json.loads((ROOT / "results/census/own/summary.json").read_text())
EXT = json.loads((ROOT / "results/census/external/summary.json").read_text())

# (display name, key, source dict, note)
ROWS = [
    ("\\midrule\\multicolumn{7}{l}{\\textit{Workloads of this paper}}\\\\", None, None, None),
    ("Mixed workload, draw 1", "mixed_s1", OWN, None),
    ("Mixed workload, held-out wording", "mixed_heldout_s1", OWN, None),
    ("File/log workload", "fileqa", OWN, None),
    ("File/log workload, held-out wording", "fileqa_heldout", OWN, None),
    ("TableQA workload", "tableqa", OWN, None),
    ("API workload", "apiqa", OWN, None),
    ("\\midrule\\multicolumn{7}{l}{\\textit{External benchmarks}}\\\\", None, None, None),
    ("Math500", "math500", OWN, None),
    ("AIME 2024", "aime", OWN, None),
    ("DeepMind Mathematics, 56 modules", "dmmath", EXT, None),
    ("ToolQA, questions only", "toolqa_plain", EXT, None),
    ("ToolQA, with a table sample", "toolqa_artifact", EXT, None),
    ("TabMWP test", "tabmwp", EXT, None),
    ("WikiTableQuestions dev", "wtq", EXT, None),
    ("\\midrule\\multicolumn{7}{l}{\\textit{Instruction data and traffic proxies}}\\\\", None, None, None),
    ("WebInstruct", "webinstruct", OWN, None),
    ("SimpleQA", "simpleqa", OWN, None),
    ("ShareGPT, first user turns", "sharegpt", EXT, None),
    ("OASST1, root prompts", "oasst1", EXT, None),
]


def fmt_n(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def cell(k: int, n: int) -> str:
    return f"{k} ({100.0 * k / n:.1f}\\%)" if n else "-"


def cw(correct: int, wrong: int, has_gt: bool) -> str:
    if not has_gt:
        return "-"
    return f"{correct}/{wrong}"


def main() -> None:
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{Coverage census of the frozen parsers. For each corpus, how often the exact-computation parser and the file/log parser fire and take over a request (a takeover is a parse that executes), how many takeovers answer correctly and wrongly where ground truth exists, and how many requests the admission gate of the main configuration would expose. Every workload of this paper is listed for reference. Fires of the code-output category on foreign prompts were counted and not executed.}",
             r"\label{tab:census}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& & \multicolumn{2}{c}{Exact computation} & \multicolumn{2}{c}{File/log} & \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Corpus & $n$ & takeover & right/wrong & takeover & right/wrong & Gate exposes \\"]
    tot = {"n": 0, "et": 0, "ec": 0, "ew": 0, "ft": 0, "fc": 0, "fw": 0}
    for name, key, src, _ in ROWS:
        if key is None:
            lines.append(name)
            continue
        s = src[key]
        n = s["n"]
        has_gt = key not in {"sharegpt", "oasst1"}
        lines.append(
            f"{name} & {fmt_n(n)} & {cell(s['exact_takeover'], n)} & {cw(s['exact_correct'], s['exact_wrong'], has_gt)} & "
            f"{cell(s['filelog_takeover'], n)} & {cw(s['filelog_correct'], s['filelog_wrong'], has_gt)} & {cell(s['gate_expose'], n)} \\\\")
        if src is EXT or key in {"math500", "aime", "webinstruct", "simpleqa"}:
            for a, b in (("n", "n"), ("et", "exact_takeover"), ("ec", "exact_correct"), ("ew", "exact_wrong"),
                         ("ft", "filelog_takeover"), ("fc", "filelog_correct"), ("fw", "filelog_wrong")):
                tot[a] += s[b]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ROOT / "analysis_output/tables_census.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("external totals:", tot, "takeover rate", f"{100.0 * (tot['et'] + tot['ft']) / tot['n']:.2f}%")

    # DeepMind Mathematics per module, two column blocks
    mods = [(k.split("/", 1)[1], v) for k, v in EXT.items() if k.startswith("dmmath/")]
    mods.sort()
    half = (len(mods) + 1) // 2
    left, right = mods[:half], mods[half:]
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{DeepMind Mathematics, interpolate test split, $100$ questions sampled uniformly from each of the $56$ modules. Runtime-owned is the share the frozen exact-computation parser takes over (every takeover answered correctly), and exposed is the share the admission gate would expose a tool to, including the parser's override.}",
             r"\label{tab:census-dmmath}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrr@{\hspace{10pt}}lrr}", r"\toprule",
             r"Module & Runtime-owned & Exposed & Module & Runtime-owned & Exposed \\", r"\midrule"]
    for i in range(half):
        l = left[i]
        r = right[i] if i < len(right) else None
        def m(x):
            return x[0].replace("_", "\\_")
        row = f"{m(l)} & {l[1]['exact_takeover']} & {l[1]['gate_expose']}"
        row += f" & {m(r)} & {r[1]['exact_takeover']} & {r[1]['gate_expose']}" if r else " & & &"
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ROOT / "analysis_output/tables_census_dmmath.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    d = EXT["dmmath"]
    print("dmmath:", d["exact_takeover"], "of", d["n"], "gate", d["gate_expose"],
          "modules with takeover:", [k for k, v in mods if v["exact_takeover"]])


if __name__ == "__main__":
    main()
