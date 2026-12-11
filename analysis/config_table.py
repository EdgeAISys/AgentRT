#!/usr/bin/env python3
"""Print the rows of Supplementary Table S10 (tab:config) with the columns that can be read from the
logs filled in from the logs.

    python analysis/config_table.py

Read from the logs:
  Date       month of the power-profile time stamps recorded in the energy files
             (results/policy_variants/<prefix>-s<d>_hardware_energy_n<N>.csv, column profile_csv)
  Requests   number of matching result directories (one per draw) x rows per eval_results file
  Parser     "frozen" if every time stamp of the arm with a parser is after the parser freeze
             (commit 34a4ce2, 2026-09-11 19:36), "earlier" if every time stamp is before it;
             "none" and "off" are fixed by the design of the experiment
  cap        evaluation_config.api_extra_params.max_tokens of the result files
Taken from the experiment design, not from the logs: Reported in, Answer, and the context window
(the vLLM launch setting is not written into the result files).
Rows whose logs are not in results/ print "missing" in the affected column.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PV = os.path.join(RES, "policy_variants")
FREEZE = "20260911193600"
V = "edgepte-learned-runtime-soft-truncate"
C4 = r"$4{,}096$"
C4D = r"$4{,}096^{\dagger}$"
C8 = r"$8{,}192$"

# label, reported in, answer, context, energy-file regex (parser arm when parser is checked), result-dir regex (one policy, one dir per draw), parser
ROWS = [
    (r"\multicolumn{7}{l}{\emph{Qwen2.5-7B, mixed workload}}\\", ),
    ("Held-out wording", r"Table~\ref{M-tab:main}", "runtime", C4, r"^r1p-7b-direct-s\d", rf"_{V}_n200_r1p-7b-direct-s\d-", "check"),
    ("Generator wording", r"Table~\ref{M-tab:generator}", "runtime", C4, r"^r1-7b-direct-s\d", rf"_{V}_n200_r1-7b-direct-s\d-", "check"),
    ("Model-written wording", r"Figure~\ref{M-fig:analysis}", "runtime", C4, r"^r1l-7b-direct-s\d", rf"^smoke_e2l_mixed.*_{V}_n200_r1l-7b-direct-s\d-", "check"),
    ("Matched-instruction control", r"Section~\ref{M-sec:damage}", "--", C4, r"^r1-7b-s\d", r"_neutral-tool_n200_r1-7b-s\d-", "none"),
    ("Execution constraints, two wordings", r"Table~\ref{M-tab:ablation}", "runtime", C4, r"^r1p?-ablate-direct-s\d", r"_edgepte-learned-gate_n200_r1-ablate-direct-s\d-", "check"),
    (r"Row \emph{model relays payload}", r"Table~\ref{M-tab:families}", "model relays", C4, r"^r1-7b-relay-s\d", rf"_{V}_n200_r1-7b-relay-s\d-", "check"),
    (r"Row \emph{model copies result}", r"Table~\ref{M-tab:families}", "model copies", C4, r"^r1-7b-preexec-s\d", rf"_{V}_n200_r1-7b-preexec-s\d-", "check"),
    ("Sweep of the constraints", r"Section~\ref{sup:constraints}", "--", C4, r"^r1-notmpl-(tr|b)", rf"_{V}_n200_r1-notmpl-tr128-s\d-", "off"),
    ("Repeat runs, two wordings", r"Section~\ref{sup:repeat}", "runtime", C4, r"^r1p?rep-7b-direct-s\d", rf"_{V}_n200_r1rep-7b-direct-s\d-", "check"),
    ("Sweep of the generation cap", r"Section~\ref{sup:capsweep}", "runtime", C4, r"^r1-capsweep-direct-c\d+-s1", rf"_{V}_n200_r1-capsweep-direct-c768-s1-", "check", rf"_{V}_n200_r1-capsweep-direct-c\d+-s1-"),
    ("Load sweep", r"Section~\ref{sup:load}", "runtime", C4, r"^r1load-c\d+-direct", rf"_{V}_n200_r1load-c16-direct-s\d-", "check"),
    (r"Concurrency $1$, $4$, and $8$", r"Section~\ref{sup:load}", "model relays", C4D, r"^serving-gb10-7b-c\d", rf"_{V}_n60_serving-gb10-7b-c8-", "check"),
    ("Stacking of repair", r"Section~\ref{M-sec:ablation}", "runtime", C4, r"^r1-stack-direct-selfdebug-s\d", rf"_{V}_n200_r1-stack-direct-selfdebug-s\d-", "check"),
    ("Trained tool policies", r"Section~\ref{sup:trained}", "--", C4D, r"^trained-(toolrl|smart)-s1", r"_toolrl_n200_trained-toolrl-s\d-", "none"),
    (r"\midrule", ),
    (r"\multicolumn{7}{l}{\emph{Other served models, mixed workload with generator wording}}\\", ),
    ("Five models", r"Tables~\ref{M-tab:families}, \ref{M-tab:headroom}", "per row", C4, r"^(llama31-8b|qwen3-8b|mistral-7b|qwen25-32b|qwen38-27b)-direct-s\d",
     rf"_{V}_n200_llama31-8b-direct-s\d-", "check"),
    ("Self-Debugging on Mistral-7B-v0.3", r"Table~\ref{M-tab:families}", "--", C4, r"^r1-mistral-7b-s\d", r"_self-debug_n200_r1-mistral-7b-s\d-", "none"),
    ("Matched-instruction control on Llama-3.1-8B and Qwen3.8-27B", r"Section~\ref{M-sec:families}", "--", C4, r"^r1-(llama31-8b|qwen38-27b)-s\d",
     r"_neutral-tool_n200_r1-llama31-8b-s\d-", "none"),
    ("Qwen2.5-1.5B", r"Section~\ref{sup:small}", "model relays", C4, r"^gen-1p5b-s\d", rf"_{V}_n200_gen-1p5b-s\d-", "check"),
    ("Qwen2.5-1.5B, three baselines", r"Section~\ref{sup:small}", "--", C4, r"^r1-gen-1p5b-s\d", r"_self-debug_n200_r1-gen-1p5b-s\d-", "none"),
    (r"\midrule", ),
    (r"\multicolumn{7}{l}{\emph{Qwen2.5-7B, other workloads}}\\", ),
    ("DeepMind Mathematics and TabMWP", r"Table~\ref{M-tab:external}", "runtime", C4, r"^ext-(dmmath|tabmwp)-7b-direct-s\d", rf"^smoke_ext_dmmath_.*_{V}_n300_ext-dmmath-7b-direct-s\d-", "check"),
    ("TabMWP with file/log parser", r"Table~\ref{M-tab:external}", "model restates", C4, r"^ext-tabmwp-7b-filelog-s\d", r"_agentrt-filelog-adapter_n300_ext-tabmwp-7b-filelog-s\d-", "check"),
    ("DeepMind Mathematics, computation modules", r"Table~\ref{M-tab:external}", "runtime", C4, r"^r1x-dmmathc-7b-direct-s\d", rf"_{V}_n300_r1x-dmmathc-7b-direct-s\d-", "check"),
    ("File/log suite, held-out wording", r"Section~\ref{M-sec:c2}", "model restates", C8, r"^filelog-para8k", r"_paraphrased_agentrt-filelog-adapter_n100_filelog-para8k-qwen25-7b-", "check"),
    ("File/log suite, generator wording", r"Section~\ref{M-sec:c2}", "model restates", C8, r"^filelog-rerun", r"_agentrt-filelog-adapter_n100_filelog-rerun-qwen25-7b-", "check"),
    ("TableQA", r"Section~\ref{sup:tableqa}", "model restates", C4D, r"^c2-tableqa", r"_agentrt-table-adapter_n100_c2-tableqa-7b-", "none"),
    (r"\midrule", ),
    (r"\multicolumn{7}{l}{\emph{Qwen3-4B}}\\", ),
    ("When2Tool", r"Section~\ref{M-sec:when2tool}", "--", C8, None, None, "none"),   # handled in when2tool()
]


def stamps(rx):
    out = []
    for f in glob.glob(os.path.join(PV, "*_hardware_energy_n*.csv")):
        if re.search(rx, os.path.basename(f)):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                m = re.search(r"_(\d{8})_(\d{6})\.csv", r.get("profile_csv") or "")
                if m:
                    out.append(m.group(1) + m.group(2))
    return out


def runs(rx):
    dirs = sorted(d for d in os.listdir(RES) if d.startswith("smoke_") and re.search(rx, d))
    files = [f for d in dirs for f in glob.glob(os.path.join(RES, d, "*", "eval_results_*.jsonl"))]
    rows, caps = set(), set()
    for f in files:
        lines = [l for l in open(f, encoding="utf-8") if l.strip()]
        rows.add(len(lines))
        ec = json.loads(lines[0]).get("evaluation_config") or {}
        caps.add((ec.get("api_extra_params") or {}).get("max_tokens"))
    return len(files), rows, caps


def when2tool(label, rep, answer, ctx):
    """When2Tool writes no energy file and no evaluation_config. Requests = tasks in the per-task file of
    the AgentRT arm without denial; the date and the generation cap are not recorded in these files."""
    f = os.path.join(RES, "when2tool_e1_spark2", "agentrt_p0.0.json")
    req = f"$1\\times{len(json.load(open(f, encoding='utf-8')))}$" if os.path.exists(f) else "missing"
    return f"{label} & {rep} & not in logs & {req} & none & {answer} & {ctx} / not in logs \\\\"


def num(x):
    return f"{x:,}".replace(",", "{,}")


def main():
    for spec in ROWS:
        if len(spec) == 1:
            print(spec[0])
            continue
        label, rep, answer, ctx, erx, drx, parser = spec[:7]
        if label == "When2Tool":
            print(when2tool(label, rep, answer, ctx))
            continue
        st = stamps(erx) if erx else []
        months = sorted({s[:6] for s in st})
        date = {"202612": "Dec.", "202609": "Sept."}.get(months[0], months[0]) if len(months) == 1 else ("missing" if not months else "/".join(months))
        if parser == "check":
            parser = "missing" if not st else "frozen" if min(st) > FREEZE else "earlier" if max(st) < FREEZE else "mixed"
        nfiles, nrows, caps = runs(drx) if drx else (0, set(), set())
        if len(spec) > 7:                       # the cap sweep: one draw per cap, caps read from every cap level
            caps = runs(spec[7])[2]
        req = f"${nfiles}\\times{nrows.pop()}$" if nfiles and len(nrows) == 1 else "missing"
        caps = sorted(c for c in caps if c is not None)
        cap = "missing" if not caps else f"${num(caps[0])}$" if len(caps) == 1 else f"${num(caps[0])}$ to ${num(caps[-1])}$"
        print(f"{label} & {rep} & {date} & {req} & {parser} & {answer} & {ctx} / {cap} \\\\")


if __name__ == "__main__":
    main()
