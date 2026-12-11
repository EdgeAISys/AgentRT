#!/usr/bin/env python3
"""R1 main-table data for the Qwen2.5-7B mixed workload, from the December runs.

Selection rule (fixed 2026-12-03 14:05 in the analysis plan, before stages R and E1 finished;
this script never chooses a run by its outcome):
  draws 1-3  never-expose, unforced schema, AgentRT      stage A   r1-7b / r1-sjson-unforced / r1-7b-direct
             few-shot, self-debug                        stage B1  r1-7b
             always-expose, ReAct, confidence gate, self-routing, forced schema, PruneTIR
                                                         stage R   r1rep-7b
             AgentRT without the runtime-owned route     stage E3  r1-notmpl on generator wording (its default-
                                                         configuration run came first; R is the repeat),
                                                         stage R   r1prep-notmpl on held-out (see --noroute-s123)
             parser in front (4 arms)                    stage B3  r1-pf / r1-pf-sjson-unforced
             neutral prompt pair (generator only)        stage B2  r1-7b
  draws 4-5  stage E1, one run each, prefixes r1-7b, r1-sjson-unforced, r1-7b-direct, r1-notmpl,
             r1-pf, r1-pf-sjson-unforced; the neutral pair under r1-7b
  guard-less arm (attribution only)                      stage T   r1-ablate-direct / edgepte-learned-gate
  Held-out wording: the same with r1p- / r1prep-.
  Repeats: a configuration that ran twice in December is reported in the repeat-run section
  (A/B1 versus R; for the generator no-route arm, E3 r1-notmpl versus R r1rep-notmpl).

A run counts only if its directory resolves to exactly one eval_results jsonl (ambiguity is a
hard error), the jsonl has exactly n rows with n distinct requests equal to the workload file,
the model directory is Qwen2.5-7B-Instruct, and its energy CSV has exactly one row for the
variant. Anything else is listed as missing; no gap is filled from September.

    .venv312/bin/python scripts/make_r1_tables.py --wording generator   # LaTeX rows to stdout
    .venv312/bin/python scripts/make_r1_tables.py --wording held-out
    .venv312/bin/python scripts/make_r1_tables.py --september-check     # regression vs the first-version tables
    .venv312/bin/python scripts/make_r1_tables.py --figure-config PATH  # config for make_main_figures.py

Every invocation (except --september-check) computes both wordings and rewrites
analysis_output/main_tables.md, analysis_output/main_tables.json and
analysis_output/rows_<wording>_latex.txt. Nothing under results/ is written.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import glob
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_paired_requests as P  # noqa: E402
from _run_paths import eval_results  # noqa: E402

OURS = "edgepte-learned-runtime-soft-truncate"
MODEL_DIR = "Qwen2.5-7B-Instruct"
NOTES_DIR = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
OUT_DIR = NOTES_DIR
MD_PATH = os.path.join(NOTES_DIR, "main_tables.md")
# --september-check only: LaTeX source of the first manuscript version (not distributed)
SNAPSHOT = os.environ.get("AGENTRT_FIRST_VERSION_TEX", os.path.join(ROOT, "paper", "first_version_main.tex"))
WORDING_STEM = {"generator": "e2_mixed", "held-out": "e2p_mixed"}
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

# key, LaTeX label, variant
BASELINES = [
    ("never", "Never expose", "no-tool"),
    ("always", "Always expose", "tool-forced"),
    ("react", r"ReAct~\citep{yao2022react}", "react"),
    ("fewshot", "Few-shot prompting", "tool-optional-fewshot"),
    ("selfdebug", r"Self-Debugging-style~\citep{chen2024selfdebug}", "self-debug"),
    ("confgate", r"Confidence gate~\citep{jiang2023flare}", "confidence-gate"),
    ("selfroute", "Self-routing", "self-route"),
    ("forced", "Forced schema-constrained call", "strict-json-guided"),
    ("prunetir", r"PruneTIR-style~\citep{zhang2026prunetir}", "prunetir"),
    ("unforced", "Schema-constrained, unforced", "strict-json"),
]
BASE_KEYS = [b[0] for b in BASELINES]
EXPOSING = BASE_KEYS[1:]                      # every baseline except never-expose
PF = [("pf_never", "Frozen parser, then never-expose", "no-tool"),
      ("pf_unforced", "Frozen parser, then unforced schema", "strict-json"),
      ("pf_react", "Frozen parser, then ReAct", "react"),
      ("pf_selfdebug", "Frozen parser, then Self-Debugging", "self-debug")]
PF_KEYS = [p[0] for p in PF]
PLAIN = {"never": "never-expose", "always": "always-expose", "react": "ReAct", "fewshot": "few-shot",
         "selfdebug": "self-debug", "confgate": "confidence gate", "selfroute": "self-routing",
         "forced": "forced schema", "prunetir": "PruneTIR", "unforced": "unforced schema", "ours": "AgentRT",
         "noroute": "AgentRT without runtime-owned route", "noguards": "AgentRT without guards",
         "pf_never": "parser+never", "pf_unforced": "parser+unforced", "pf_react": "parser+ReAct",
         "pf_selfdebug": "parser+self-debug", "neutral_hidden": "neutral prompt, tool hidden",
         "neutral_visible": "neutral prompt, tool visible", "replay_never": "replay parser->never",
         "replay_unforced": "replay parser->unforced", "modelwritten": "AgentRT on model-written rewrites"}
ZH = {"never": "never-expose", "always": "always-expose", "react": "ReAct", "fewshot": "Few-shot",
      "selfdebug": "Self-debug", "confgate": "confidence gate", "selfroute": "self-routing",
      "forced": "forced schema", "prunetir": "PruneTIR", "unforced": "unforced schema", "ours": "AgentRT",
      "noroute": "AgentRT without runtime routing", "noguards": "AgentRT without execution guards",
      "pf_never": "parser+never", "pf_unforced": "parser+unforced", "pf_react": "parser+ReAct",
      "pf_selfdebug": "parser+self-debug", "neutral_hidden": "neutral prompt, tools hidden",
      "neutral_visible": "neutral prompt, tools shown"}


# --------------------------------------------------------------------------------------
# Run plans
# --------------------------------------------------------------------------------------
def december_plan(wording, noroute_s123="E3"):
    p = "r1" if wording == "generator" else "r1p"
    r = "r1rep" if wording == "generator" else "r1prep"
    D = ["1", "2", "3", "4", "5"]
    early, late = ["1", "2", "3"], ["4", "5"]

    def per(pre123, pre45):
        return {**{d: pre123 for d in early}, **{d: pre45 for d in late}}

    rows = collections.OrderedDict()
    for k, label, v in BASELINES:
        if k in ("never",):
            pre, rep = per(f"{p}-7b", f"{p}-7b"), {d: f"{r}-7b" for d in early}
        elif k in ("fewshot", "selfdebug"):
            pre, rep = per(f"{p}-7b", f"{p}-7b"), {d: f"{r}-7b" for d in early}
        elif k == "unforced":
            pre, rep = per(f"{p}-sjson-unforced", f"{p}-sjson-unforced"), {d: f"{r}-sjson-unforced" for d in early}
        else:
            pre, rep = per(f"{r}-7b", f"{p}-7b"), None
        rows[k] = dict(label=label, variant=v, prefix=pre, repeat=rep, draws=D)
    rows["ours"] = dict(label=r"\textsc{AgentRT}", variant=OURS, prefix=per(f"{p}-7b-direct", f"{p}-7b-direct"),
                        repeat={d: f"{r}-7b-direct" for d in early}, draws=D)
    if wording == "generator" and noroute_s123 == "E3":
        nr, nr_rep = per(f"{p}-notmpl", f"{p}-notmpl"), {d: f"{r}-notmpl" for d in early}
    else:
        nr = per(f"{r}-notmpl", f"{p}-notmpl")
        nr_rep = {d: f"{p}-notmpl" for d in early} if wording == "generator" else None
    rows["noroute"] = dict(label=r"\quad without runtime-owned route", variant=OURS, prefix=nr, repeat=nr_rep, draws=D)
    for k, label, v in PF:
        pre = f"{p}-pf-sjson-unforced" if k == "pf_unforced" else f"{p}-pf"
        rows[k] = dict(label=label, variant=v, prefix={d: pre for d in D}, repeat=None, draws=D)
    nd = D if wording == "generator" else late       # B2 ran on the generator wording only
    rows["neutral_hidden"] = dict(label="Neutral prompt, tool hidden", variant="neutral-no-tool",
                                  prefix={d: f"{p}-7b" for d in nd}, repeat=None, draws=nd)
    rows["neutral_visible"] = dict(label="Neutral prompt, tool visible", variant="neutral-tool",
                                   prefix={d: f"{p}-7b" for d in nd}, repeat=None, draws=nd)
    rows["noguards"] = dict(label=r"\quad without guards", variant="edgepte-learned-gate",
                            prefix={d: f"{p}-ablate-direct" for d in D}, repeat=None, draws=D)
    for v in rows.values():
        v.setdefault("stem", WORDING_STEM[wording])
    return rows


def september_plan(wording):
    g = wording == "generator"
    base, unf, ours, nr = (("e2-7b", "sjson-unforced", "e2-7b-direct", "abl-notmpl") if g
                           else ("e2p-7b", "sjsonp-unforced", "e2p-7b-direct", "ablp-notmpl"))
    D = ["1", "2", "3"]
    rows = collections.OrderedDict()
    for k, label, v in BASELINES:
        rows[k] = dict(label=label, variant=v, prefix={d: (unf if k == "unforced" else base) for d in D}, repeat=None, draws=D)
    rows["ours"] = dict(label=r"\textsc{AgentRT}", variant=OURS, prefix={d: ours for d in D}, repeat=None, draws=D)
    rows["noroute"] = dict(label=r"\quad without runtime-owned route", variant=OURS, prefix={d: nr for d in D}, repeat=None, draws=D)
    if not g:
        rows["modelwritten"] = dict(label=r"\quad on model-written rewrites", variant=OURS,
                                    prefix={d: "e2l-7b-direct" for d in D}, repeat=None, draws=D, stem="e2l_mixed")
    for v in rows.values():
        v.setdefault("stem", WORDING_STEM[wording])
    return rows


# --------------------------------------------------------------------------------------
# Loading with status
# --------------------------------------------------------------------------------------
_SRC = {}


def sources(stem, draw):
    ck = (stem, draw)
    if ck not in _SRC:
        items = json.load(open(os.path.join(ROOT, "data", f"{stem}_n200_r0p30_s{draw}.json")))
        _SRC[ck] = {P.key(i.get("messages")): i.get("data_source") for i in items}
        bad = set(_SRC[ck].values()) - {"math500", "synthetic_python_heavy"}
        if bad:
            raise SystemExit(f"{stem} draw {draw}: unexpected data_source {bad}")
    return _SRC[ck]


def energy_row(prefix, draw, variant, n=200):
    p = os.path.join(ROOT, "results", "policy_variants", f"{prefix}-s{draw}_hardware_energy_n{n}.csv")
    if not os.path.exists(p):
        return None
    rows = [r for r in csv.DictReader(open(p)) if r["variant"] == variant]
    if len(rows) > 1:
        raise SystemExit(f"DUPLICATE: {p} has {len(rows)} rows for variant {variant}")
    if not rows:
        return None
    r = rows[0]
    return {"energy_j": float(r["energy_j"]), "duration_s": float(r["duration_s"]),
            "avg_power_w": float(r["avg_power_w"]), "profile_csv": r.get("profile_csv")}


def manifest_status():
    """(prefix-with-draw, variant, draw) -> list of statuses from the December manifests."""
    out = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "policy_variants", "r1*manifest*.tsv"))):
        for r in csv.DictReader(open(p), delimiter="\t"):
            out[(r.get("prefix"), r.get("variant"), r.get("draw"))].append((r.get("status"), os.path.basename(p), r.get("stage")))
    return out


_MANIFEST = None


def run_status(variant, draw, prefix, stem, n=200, december=True):
    """Return (status, record dict or None). status: ok | absent | incomplete:<why> | no-energy.
    Ambiguous or duplicate run directories raise (through _run_paths) and stop the script."""
    global _MANIFEST
    path = eval_results(variant, draw, prefix, n=n, root=os.path.join(ROOT, "results"), optional=True, stem=stem)
    info = {"variant": variant, "draw": draw, "prefix": prefix, "stem": stem, "path": None}
    if december:
        if _MANIFEST is None:
            _MANIFEST = manifest_status()
        ms = _MANIFEST.get((f"{prefix}-s{draw}", variant, draw), [])
        info["manifest"] = [m[0] for m in ms]
        info["stage"] = sorted({m[2] for m in ms})
        if sum(1 for m in ms if m[0] == "ok") > 1:
            raise SystemExit(f"DUPLICATE: manifest lists {len(ms)} ok runs for {prefix}-s{draw} {variant}")
    if path is None:
        return "absent", info
    info["path"] = os.path.relpath(path, ROOT)
    if os.path.basename(os.path.dirname(path)) != MODEL_DIR:
        raise SystemExit(f"{path}: model directory is not {MODEL_DIR}")
    nlines = sum(1 for line in open(path) if line.strip())
    if nlines != n:
        return f"incomplete: {nlines}/{n} rows", info
    d = P.load(draw, variant, prefix, stem, n)
    src = sources(stem, draw)
    if set(d) != set(src):
        raise SystemExit(f"{path}: request set differs from data/{stem}_n200_r0p30_s{draw}.json")
    if any(d[k]["src"] != src[k] for k in d):
        raise SystemExit(f"{path}: data_source in log differs from workload file")
    e = energy_row(prefix, draw, variant, n)
    neg = [k for k in d if src[k] == "math500"]
    pos = [k for k in d if src[k] != "math500"]
    rec = dict(info, ok={k: d[k]["ok"] for k in d}, takeover={k: d[k]["takeover"] for k in d},
               order=list(d), solved=sum(d[k]["ok"] for k in d), n=len(d),
               neg_solved=sum(d[k]["ok"] for k in neg), neg_n=len(neg),
               pos_solved=sum(d[k]["ok"] for k in pos), pos_n=len(pos),
               tool_calls=sum(d[k]["tool_calls"] for k in d), energy=e)
    if e is None:
        return "no-energy", rec
    return "ok", rec


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def ci(xs):
    if not xs:
        return (float("nan"), 0.0)
    if len(xs) < 2:
        return (xs[0], 0.0)
    return (st.mean(xs), _T95[len(xs) - 1] * st.stdev(xs) / len(xs) ** 0.5)


def fmt(m, h, prec=3):
    return f"${m:.{prec}f}\\pm{h:.{prec}f}$" if h else f"${m:.{prec}f}$"


def summarise_row(per_draw, with_energy=True):
    """per_draw: list of run records (all status ok or no-energy). Returns the table cells and counts."""
    acc = [r["solved"] / r["n"] for r in per_draw]
    neg = [r["neg_solved"] / r["neg_n"] for r in per_draw]
    pos = [r["pos_solved"] / r["pos_n"] for r in per_draw]
    js = [r["energy"]["energy_j"] / r["solved"] for r in per_draw if r.get("energy") and r["solved"] > 0]
    out = {
        "draws": [r["draw"] for r in per_draw],
        "acc": ci(acc), "neg": ci(neg), "pos": ci(pos),
        "j_per_solved": ci(js) if (with_energy and len(js) == len(per_draw)) else None,
        "acc_per_draw": acc, "neg_per_draw": neg, "pos_per_draw": pos, "j_per_draw": js,
        "solved": sum(r["solved"] for r in per_draw), "n": sum(r["n"] for r in per_draw),
        "neg_solved": sum(r["neg_solved"] for r in per_draw), "neg_n": sum(r["neg_n"] for r in per_draw),
        "pos_solved": sum(r["pos_solved"] for r in per_draw), "pos_n": sum(r["pos_n"] for r in per_draw),
        "solved_per_draw": [r["solved"] for r in per_draw],
        "tool_calls_per_request_per_draw": [r["tool_calls"] / r["n"] for r in per_draw] if "tool_calls" in per_draw[0] else None,
        "runs": [{"draw": r["draw"], "prefix": r["prefix"], "path": r["path"], "stage": r.get("stage"),
                  **({k: r["energy"][k] for k in ("energy_j", "duration_s", "avg_power_w")} if r.get("energy") else {})}
                 for r in per_draw],
    }
    tc = out["tool_calls_per_request_per_draw"]
    out["tool_calls_per_request"] = st.mean(tc) if tc else None
    return out


def latex_cells(s):
    j = fmt(*s["j_per_solved"], 1) if s["j_per_solved"] else "---"
    return [fmt(*s["acc"]), j, fmt(*s["neg"]), fmt(*s["pos"])]


def paired_between(A_runs, B_runs, draws, subset, order="A"):
    """A minus B, pooled over draws; clusters = distinct requests."""
    pairs = []
    for d in draws:
        a, b = A_runs[d], B_runs[d]
        src = sources(a["stem"], d)
        ref = a if order == "A" else b
        for k in ref["order"]:
            if subset != "all" and P.subset_of(src[k]) != subset:
                continue
            pairs.append((k, a["ok"][k], b["ok"][k]))
    r = P.paired(pairs)
    r["draws"] = list(draws)
    return r


# --------------------------------------------------------------------------------------
# One wording
# --------------------------------------------------------------------------------------
def collect(plan, december=True):
    runs, status = {}, {}
    for k, row in plan.items():
        runs[k], status[k] = {}, {}
        for d in row["draws"]:
            stt, rec = run_status(row["variant"], d, row["prefix"][d], row["stem"], 200, december)
            status[k][d] = {"status": stt, "prefix": row["prefix"][d], "variant": row["variant"],
                            "path": rec.get("path"), "manifest": rec.get("manifest"), "stage": rec.get("stage")}
            if stt in ("ok", "no-energy"):
                runs[k][d] = rec
    return runs, status


def holm_family(results, keys):
    hp = P.holm([results[k]["p"] for k in keys])
    for k, h in zip(keys, hp):
        results[k]["holm_p"] = h


def analyse_december(wording, noroute_s123="E3"):
    plan = december_plan(wording, noroute_s123)
    runs, status = collect(plan)
    out = {"wording": wording, "stem": WORDING_STEM[wording], "plan": {k: {kk: vv for kk, vv in v.items()} for k, v in plan.items()},
           "status": status, "rows": {}, "complete": {}, "missing": []}
    for k, row in plan.items():
        have = [d for d in row["draws"] if status[k][d]["status"] == "ok"]
        out["complete"][k] = len(have) == len(row["draws"])
        for d in row["draws"]:
            if status[k][d]["status"] != "ok":
                out["missing"].append({"row": k, "draw": d, "prefix": row["prefix"][d], "variant": row["variant"],
                                       "status": status[k][d]["status"]})
        recs = [runs[k][d] for d in row["draws"] if d in runs[k]]
        if recs:
            out["rows"][k] = summarise_row(recs)

    def common(*keys):
        ds = None
        for k in keys:
            have = {d for d in runs[k] if status[k][d]["status"] in ("ok", "no-energy")}
            ds = have if ds is None else ds & have
        return sorted(ds or [])

    tests = {}
    # c1: AgentRT minus every baseline, all requests (Holm over the ten baselines), plus subsets
    fam = {}
    for sub in ("all", "math500", "exact"):
        fam[sub] = {}
        for b in BASE_KEYS + ["noroute"]:
            ds = common("ours", b)
            if ds:
                fam[sub][b] = paired_between(runs["ours"], runs[b], ds, sub, "A")
        holm_family(fam[sub], [b for b in BASE_KEYS if b in fam[sub]])
    tests["ours_minus_baseline"] = fam
    # c2: exposing policies minus never-expose on Math500 (Holm over the nine exposing baselines)
    pen = {}
    for b in EXPOSING + ["noroute", "ours"]:
        ds = common(b, "never")
        if ds:
            pen[b] = paired_between(runs[b], runs["never"], ds, "math500", "B")
    holm_family(pen, [b for b in EXPOSING if b in pen])
    tests["exposure_penalty_math500"] = pen
    # c3: AgentRT minus each parser-in-front arm, per subset (Holm over the four arms within a subset)
    pfm = {}
    for sub in ("all", "math500", "exact"):
        pfm[sub] = {}
        for b in PF_KEYS:
            ds = common("ours", b)
            if ds:
                pfm[sub][b] = paired_between(runs["ours"], runs[b], ds, sub, "A")
        holm_family(pfm[sub], list(pfm[sub]))
    tests["ours_minus_pf"] = pfm
    # c4: exposing parser-in-front arms minus parser+never on Math500 (Holm over three)
    pfp = {}
    for b in PF_KEYS[1:]:
        ds = common(b, "pf_never")
        if ds:
            pfp[b] = paired_between(runs[b], runs["pf_never"], ds, "math500", "B")
    holm_family(pfp, list(pfp))
    tests["pf_penalty_math500"] = pfp
    out["tests"] = tests

    # d: attribution chain never -> parser+never (measured) -> [guard-less] -> AgentRT
    chain = ["never", "pf_never"]
    gl_ok, gl_notes = False, []
    if runs["noguards"]:
        ds_g = common("never", "pf_never", "ours", "noguards")
        if ds_g:
            P.WORDINGS[wording]["ours"] = plan["ours"]["prefix"]["1"]
            P.WORDINGS[wording]["noguards"] = plan["noguards"]["prefix"]["1"]
            import analyze_attribution as A
            gl_ok, gl_notes = A.check_guardless(wording, ds_g)
    if gl_ok:
        chain.append("noguards")
    chain.append("ours")
    ds = common(*chain)
    att = {"chain": chain, "draws": ds, "guardless_clean": gl_ok, "guardless_notes": gl_notes,
           "acc": {}, "incr": {}, "total": {}}
    if ds:
        for k in chain:
            att["acc"][k] = {}
            for sub in ("math500", "exact", "all"):
                kk = [(d, q) for d in ds for q in runs[k][d]["order"]
                      if sub == "all" or P.subset_of(sources(WORDING_STEM[wording], d)[q]) == sub]
                att["acc"][k][sub] = [sum(runs[k][d]["ok"][q] for d, q in kk), len(kk)]
        for a0, a1 in zip(chain, chain[1:]):
            att["incr"][a1] = {sub: paired_between(runs[a1], runs[a0], ds, sub, "B") for sub in ("math500", "exact", "all")}
        att["total"] = {sub: paired_between(runs["ours"], runs["never"], ds, sub, "B") for sub in ("math500", "exact", "all")}
    out["attribution"] = att

    # e: repeat-run variation
    rep = {}
    for k, row in plan.items():
        if not row.get("repeat"):
            continue
        items = []
        for d, rp in row["repeat"].items():
            stt, rec = run_status(row["variant"], d, rp, row["stem"])
            prim = runs[k].get(d)
            item = {"draw": d, "primary_prefix": row["prefix"][d], "repeat_prefix": rp, "repeat_status": stt,
                    "primary_status": status[k][d]["status"]}
            if prim and stt in ("ok", "no-energy"):
                item.update(flips=sum(prim["ok"][q] != rec["ok"][q] for q in prim["ok"]),
                            primary_solved=prim["solved"], repeat_solved=rec["solved"],
                            neg_flips=sum(prim["ok"][q] != rec["ok"][q] for q in prim["ok"]
                                          if sources(row["stem"], d)[q] == "math500"))
            items.append(item)
        both = [i for i in items if "flips" in i]
        rep[k] = {"draws": items,
                  "mean_change_points": (100 * (st.mean(i["repeat_solved"] for i in both) - st.mean(i["primary_solved"] for i in both)) / 200
                                         if both else None),
                  "complete": len(both) == len(items)}
    out["repeat"] = rep

    # f: matched-instruction control
    nds = common("neutral_hidden", "neutral_visible")
    out["neutral"] = {"draws": nds, "visible_minus_hidden": {
        sub: paired_between(runs["neutral_visible"], runs["neutral_hidden"], nds, sub, "B") for sub in ("math500", "exact", "all")} if nds else {}}
    return out


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------
def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def peq(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def dstr(r):
    return f"{r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"


def latex_rows(res):
    plan = res["plan"]
    L = [f"% {res['wording']} wording ({res['stem']}), December runs; generated {dt.datetime.now():%Y-%m-%d %H:%M}",
         "% Policy & Accuracy & J/solved & No tool & Tool   (mean +- 95% t half-width over draws)"]

    def emit(k):
        if k not in res["rows"]:
            L.append(f"% MISSING ROW {k}: no complete run")
            return
        s = res["rows"][k]
        line = f"{plan[k]['label']} & " + " & ".join(latex_cells(s)) + " \\\\"
        note = f"  % draws {','.join(s['draws'])}; solved {s['solved']}/{s['n']}"
        if res["complete"][k]:
            L.append(line + note)
        else:
            L.append(f"% INCOMPLETE ({len(s['draws'])}/{len(plan[k]['draws'])} draws): " + line + note)
    for k in BASE_KEYS + ["ours", "noroute"]:
        emit(k)
    L.append("\\midrule  % measured parser-in-front rows (replace the replay rows)")
    for k in PF_KEYS:
        emit(k)
    L.append("% matched-instruction control")
    for k in ("neutral_hidden", "neutral_visible"):
        emit(k)
    t = res["tests"]
    L.append("% ---- paired: AgentRT minus X, all requests: diff [95% cluster-bootstrap CI] & wins/losses & Holm p")
    for b, r in t["ours_minus_baseline"]["all"].items():
        hp = r.get("holm_p")
        L.append(f"% {PLAIN[b]} & ${r['diff']:+.1f}$ & $[{r['lo']:+.1f}, {r['hi']:+.1f}]$ & {r['wins']}/{r['losses']} & "
                 f"${pstr(hp if hp is not None else r['p'])}$ \\\\" + ("" if hp is not None else "  (not in family; raw p)"))
    return "\n".join(L)


def md_test_table(title, d, holm_label="Holm p"):
    out = [f"| {title} | difference [95% CI] | net | wins/losses | p | {holm_label} | draw |", "|---|---|---|---|---|---|---|"]
    for k, r in d.items():
        hp = r.get("holm_p")
        out.append(f"| {ZH.get(k, k)} | {dstr(r)} | {r['num']:+d}/{r['n']} | {r['wins']}/{r['losses']} | {pstr(r['p'])} | "
                   f"{pstr(hp) if hp is not None else 'not in family'} | {','.join(r['draws'])} |")
    return out


def write_md(results, missing_all, noroute_s123):
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = [f"# R1 main table data (December rerun)", "", f"- Generated at: {now}. Every run of `scripts/make_r1_tables.py` rewrites this file; do not edit by hand.",
         "- Only December runs are read; where a run is missing it stays missing, and September numbers are not used to fill in.",
         f"- See the start of the script for the data selection rules. For the row without runtime routing, draws 1–3 are taken from "
         f"{'the R stage (r1rep-/r1prep-notmpl)' if noroute_s123 == 'R' else 'the E3 stage (r1-notmpl)'}.", "",
         "## Missing runs", ""]
    if missing_all:
        L += ["| wording | row | draw | prefix | variant | status |", "|---|---|---|---|---|---|"]
        for w, m in missing_all:
            L.append(f"| {w} | {ZH.get(m['row'], m['row'])} | {m['draw']} | `{m['prefix']}` | `{m['variant']}` | {m['status']} |")
    else:
        L.append("No missing runs.")
    L += ["", "Status notes: absent means the directory is not on this machine; incomplete means the jsonl has too few rows, usually because the run is still going or was not fully copied; no-energy means the per-request results are complete but the energy file has no row for it.", ""]
    for w, res in results.items():
        L += [f"## {w} wording (`{res['stem']}`)", "", "### Main table rows", "",
              "Mean ± 95% t-interval half-width, computed over draws, same method as in the first version. Solved counts are summed over draws.",
              "", "| row | complete | draw | accuracy | J/solved | Math500 | exact-computation | solved | Math500 solved | exact-computation solved | model tool calls per request |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in BASE_KEYS + ["ours", "noroute"] + PF_KEYS + ["neutral_hidden", "neutral_visible", "noguards"]:
            if k not in res["rows"]:
                L.append(f"| {ZH.get(k, k)} | missing | – | | | | | | | | |")
                continue
            s = res["rows"][k]
            c = [x.strip("$").replace("\\pm", " ± ") for x in latex_cells(s)]
            tc = s["tool_calls_per_request"]
            L.append(f"| {ZH.get(k, k)} | {'complete' if res['complete'][k] else 'incomplete'} | {','.join(s['draws'])} | {c[0]} | {c[1]} | {c[2]} | {c[3]} | "
                     f"{s['solved']}/{s['n']} | {s['neg_solved']}/{s['neg_n']} | {s['pos_solved']}/{s['pos_n']} | {tc:.3f} |")
        L += ["", "### Energy and duration per run", "", "| row | draw | prefix | solved | energy J | duration s | mean power W |", "|---|---|---|---|---|---|---|"]
        for k, s in res["rows"].items():
            for r, sv in zip(s["runs"], s["solved_per_draw"]):
                L.append(f"| {ZH.get(k, k)} | {r['draw']} | `{r['prefix']}` | {sv} | {r.get('energy_j', float('nan')):.0f} | "
                         f"{r.get('duration_s', float('nan')):.1f} | {r.get('avg_power_w', float('nan')):.1f} |")
        t = res["tests"]
        L += ["", "### Per-request paired tests", "",
              "The cluster bootstrap resamples distinct requests, 10000 times, seed 0; p is the exact McNemar test using only the first occurrence of each request. Units are points, computed from raw counts.", ""]
        L += md_test_table("AgentRT minus, all requests (Holm: 10 baselines)", t["ours_minus_baseline"]["all"]) + [""]
        L += md_test_table("AgentRT minus, Math500 (Holm: 10 baselines)", t["ours_minus_baseline"]["math500"]) + [""]
        L += md_test_table("AgentRT minus, exact-computation (Holm: 10 baselines)", t["ours_minus_baseline"]["exact"]) + [""]
        L += md_test_table("Minus never-expose, Math500 (Holm: 9 tool-exposing baselines)", t["exposure_penalty_math500"]) + [""]
        for sub, nm in (("all", "all requests"), ("math500", "Math500"), ("exact", "exact-computation")):
            L += md_test_table(f"AgentRT minus parser-first, {nm} (Holm: 4 parser-first arms)", t["ours_minus_pf"][sub]) + [""]
        L += md_test_table("Parser-first exposing arm minus parser+never, Math500 (Holm: 3)", t["pf_penalty_math500"]) + [""]
        a = res["attribution"]
        L += ["### Attribution: never → parser+never (measured) → AgentRT", ""]
        if not a["draws"]:
            L.append("Runs on the chain are incomplete; not computed.")
        else:
            L.append(f"draw {','.join(a['draws'])} pooled. Run without execution guards: "
                     + ("clean, included in the chain." if a["guardless_clean"] else "missing or not clean, not included in the chain."))
            for n_ in a["guardless_notes"]:
                L.append(f"- {n_}")
            L += ["", "| row | Math500 | exact-computation | all |", "|---|---|---|---|"]
            for i, k in enumerate(a["chain"]):
                cells = []
                for sub in ("math500", "exact", "all"):
                    kk, nn = a["acc"][k][sub]
                    cell = f"{100 * kk / nn:.2f}%, {kk}/{nn}"
                    if i:
                        r = a["incr"][k][sub]
                        cell += f"<br>{r['num']:+d} requests, {dstr(r)}, p{peq(r['p'])}"
                    cells.append(cell)
                L.append(f"| {ZH.get(k, k)} | " + " | ".join(cells) + " |")
            L.append("| total AgentRT minus never | " + " | ".join(
                f"{a['total'][s]['num']:+d} requests, {dstr(a['total'][s])}, p{peq(a['total'][s]['p'])}" for s in ("math500", "exact", "all")) + " |")
        L += ["", "### Difference between two runs of the same configuration", "", "Flips are the number of the 200 requests of the same draw whose outcome differs between the two runs. Mean change is the later run minus the earlier run, over draws where both are complete, in points.", "",
              "| row | draw | earlier run | later run | earlier solved | later solved | flips | of which Math500 |", "|---|---|---|---|---|---|---|---|"]
        for k, v in res["repeat"].items():
            for i in v["draws"]:
                if "flips" in i:
                    L.append(f"| {ZH.get(k, k)} | {i['draw']} | `{i['primary_prefix']}` | `{i['repeat_prefix']}` | {i['primary_solved']} | {i['repeat_solved']} | {i['flips']} | {i['neg_flips']} |")
                else:
                    L.append(f"| {ZH.get(k, k)} | {i['draw']} | `{i['primary_prefix']}` ({i['primary_status']}) | `{i['repeat_prefix']}` ({i['repeat_status']}) | | | missing | |")
            mc = v["mean_change_points"]
            L.append(f"| {ZH.get(k, k)} mean change | | | | | | {'%+.2f points' % mc if mc is not None else 'missing'} | |")
        n_ = res["neutral"]
        L += ["", "### Instruction-alignment control (neutral prompt, tools shown minus tools hidden)", ""]
        if not n_["draws"]:
            L.append("No draw has both arms complete. The held-out wording is run only in E1 (draws 4, 5).")
        else:
            L += [f"draw {','.join(n_['draws'])} pooled.", "", "| subset | difference [95% CI] | net | wins/losses | p |", "|---|---|---|---|---|"]
            for sub, nm in (("math500", "Math500"), ("exact", "exact-computation"), ("all", "all")):
                r = n_["visible_minus_hidden"][sub]
                L.append(f"| {nm} | {dstr(r)} | {r['num']:+d}/{r['n']} | {r['wins']}/{r['losses']} | {pstr(r['p'])} |")
        L.append("")
    L += ["## How to regenerate", "", "```", ".venv312/bin/python scripts/make_r1_tables.py --wording generator",
          ".venv312/bin/python scripts/make_r1_tables.py --wording held-out",
          ".venv312/bin/python scripts/make_r1_tables.py --september-check   # regression: reproduce the two tables of the first version with September prefixes", "```", ""]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o


# --------------------------------------------------------------------------------------
# September regression
# --------------------------------------------------------------------------------------
def submitted_cells(label):
    tex = open(SNAPSHOT, encoding="utf-8").read()
    i = tex.index("\\label{%s}" % label)
    body = tex[i:tex.index("\\end{tabular}", i)]
    cells = collections.OrderedDict()
    for line in body.splitlines():
        line = line.strip()
        if "&" not in line or line.startswith("Policy"):
            continue
        parts = [c.strip() for c in line.rstrip("\\").strip().rstrip("\\").split("&")]
        cells[parts[0]] = parts[1:]
    return cells


def september_check():
    total = bad = 0
    report = []
    for wording, label in (("generator", "tab:main"), ("held-out", "tab:paraphrase")):
        plan = september_plan(wording)
        runs, status = collect(plan, december=False)
        for k, v in status.items():
            for d, s in v.items():
                if s["status"] != "ok":
                    raise SystemExit(f"September {wording} {k} draw {d}: {s['status']}")
        mine = collections.OrderedDict()
        for k, row in plan.items():
            mine[row["label"]] = latex_cells(summarise_row([runs[k][d] for d in row["draws"]]))
        # replay rows: AgentRT's outcome where its parser answered, the fallback arm's otherwise
        for nm, fb in (("Frozen parser, then never-expose", "never"), ("Frozen parser, then unforced schema", "unforced")):
            recs = []
            for d in plan["ours"]["draws"]:
                o, b = runs["ours"][d], runs[fb][d]
                ok = {q: (o["ok"][q] if o["takeover"][q] else b["ok"][q]) for q in o["ok"]}
                src = sources(o["stem"], d)
                neg = [q for q in ok if src[q] == "math500"]
                pos = [q for q in ok if src[q] != "math500"]
                recs.append(dict(draw=d, prefix=None, path=None, solved=sum(ok.values()), n=len(ok),
                                 neg_solved=sum(ok[q] for q in neg), neg_n=len(neg),
                                 pos_solved=sum(ok[q] for q in pos), pos_n=len(pos), energy=None))
            c = latex_cells(summarise_row(recs, with_energy=False))
            mine[nm] = c
        sub = submitted_cells(label)
        report.append(f"== {label} ({wording}) ==")
        for name, cells in sub.items():
            got = mine.get(name)
            if got is None:
                report.append(f"  NO ROW GENERATED for {name!r}")
                bad += len(cells); total += len(cells)
                continue
            for col, (a, b) in enumerate(zip(cells, got)):
                total += 1
                if a.replace(" ", "") != b.replace(" ", ""):
                    bad += 1
                    report.append(f"  DIFF {name} col {col + 1}: submitted {a}  regenerated {b}")
        extra = [n for n in mine if n not in sub]
        if extra:
            report.append(f"  generated rows not in the submitted table: {extra}")
    report.append(f"cells compared {total}, reproduced {total - bad}, differ {bad}")
    txt = "\n".join(report)
    print(txt)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "regression_september.txt"), "w", encoding="utf-8") as f:
        f.write(f"generated {dt.datetime.now():%Y-%m-%d %H:%M:%S} from {os.path.relpath(SNAPSHOT, ROOT)}\n" + txt + "\n")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------
# Figure config for make_main_figures.py
# --------------------------------------------------------------------------------------
# Model-written rewrites (e2l_mixed), draws 1-3 only: baselines from stage E5 (r1l-7b, r1l-sjson-unforced),
# AgentRT from r1l-7b-direct. Not part of the main tables; used by figure 4(c) only.
E5_DRAWS = ["1", "2", "3"]
E5_PREFIX = {"never": "r1l-7b", "always": "r1l-7b", "react": "r1l-7b", "selfdebug": "r1l-7b",
             "unforced": "r1l-sjson-unforced", "ours": "r1l-7b-direct"}


def figure_inputs(noroute_s123="E3"):
    """Inputs of make_main_figures.py, from the same december_plan the tables use (never from results).
    Primary workload = held-out wording; the ceiling panel shows both wordings."""
    g, h = december_plan("generator", noroute_s123), december_plan("held-out", noroute_s123)
    names = {"never": "Never expose", "always": "Always expose", "react": "ReAct", "fewshot": "Few-shot",
             "selfdebug": "Self-Debugging", "confgate": "Confidence gate", "selfroute": "Self-routing",
             "forced": "Schema, forced", "prunetir": "PruneTIR", "unforced": "Schema, unforced",
             "ours": "AgentRT", "noroute": "no route",
             "pf_never": "Parser + never", "pf_unforced": "Parser + unforced",
             "pf_react": "Parser + ReAct", "pf_selfdebug": "Parser + Self-Debugging"}
    marks = {"never": "v", "always": "^", "ours": "*", "noroute": "X"}

    def vp(plan, k):
        return [plan[k]["variant"], plan[k]["prefix"]]

    def ceiling_group(label, plan):
        return {"label": label, "stem": plan["never"]["stem"], "seeds": plan["never"]["draws"],
                "never": vp(plan, "never"), "arms": [vp(plan, k) for k in EXPOSING],
                "ours": vp(plan, "ours"), "noroute": vp(plan, "noroute")}

    e5 = lambda k: {d: E5_PREFIX[k] for d in E5_DRAWS}  # noqa: E731
    variant = {k: v for k, _, v in BASELINES}

    def wording_group(plan):
        return {"stem": plan["ours"]["stem"], "draws": plan["ours"]["draws"], "ours": vp(plan, "ours"),
                "never": vp(plan, "never"), "exposing": {k: vp(plan, k) for k in EXPOSING}}

    return {
        "seeds": h["ours"]["draws"],
        "stem": h["ours"]["stem"],
        "policies": [[names[k], *vp(h, k), marks.get(k, "o"), "base"] for k in BASE_KEYS + ["ours", "noroute"]]
                    + [[names[k], *vp(h, k), "D", "pf"] for k in PF_KEYS],
        "exposure": {"never": vp(h, "never"), "exposed": vp(h, "react")},
        "ceiling_groups": [ceiling_group("Held-out wording", h), ceiling_group("Generator wording", g)],
        "ours": vp(h, "ours"),
        "wording": {
            "Generator\nwording": [g["ours"]["stem"], {"AgentRT": vp(g, "ours"), "base": vp(g, "unforced"),
                                                       "noroute": vp(g, "noroute")}, g["ours"]["draws"]],
            "Held-out\nparaphrases": [h["ours"]["stem"], {"AgentRT": vp(h, "ours"), "base": vp(h, "unforced"),
                                                          "noroute": vp(h, "noroute")}, h["ours"]["draws"]],
            "Model-written\nrewrites": ["e2l_mixed", {"AgentRT": [OURS, e5("ours")], "base": ["strict-json", e5("unforced")]},
                                        E5_DRAWS],
        },
        "wording_labels": {"base": "Schema, unforced"},
        # December fig_analysis (wording comparison, full width): AgentRT, never-expose and every exposing
        # baseline run on that wording. The figure plots unforced schema and any baseline whose mean
        # accuracy reaches it (the strongest baseline); the candidates here are fixed by the plans.
        "wording_arms": {
            "Generator\nwording": wording_group(g),
            "Held-out\nparaphrases": wording_group(h),
            "Model-written\nrewrites": {"stem": "e2l_mixed", "draws": E5_DRAWS, "ours": [OURS, e5("ours")],
                                        "never": [variant["never"], e5("never")],
                                        "exposing": {k: [variant[k], e5(k)] for k in EXPOSING if k in E5_PREFIX}},
        },
        # fig_capsweep (supplement): the generation-cap sweep, draw 1 of e2_mixed. It reads the rerun of
        # 2026-12-11 (all three policies in one batch, Self-Debugging with the corrected few-shot prompt;
        # scripts/chain_r1_capstack_spark1.sh). The September runs were maxtok-{cap}-qwen25-7b and maxtok-{cap}-direct.
        "cap_sweep": {"caps": [256, 512, 768], "baseline_prefix": "r1-capsweep-c{cap}-s1",
                      "baselines": ["no-tool", "self-debug"], "ours_prefix": "r1-capsweep-direct-c{cap}-s1", "ours": OURS,
                      "stem": "e2_mixed", "draw": "1"},
        "layout": "r1",
        "note": "December selection from make_r1_tables.december_plan (held-out wording primary). "
                "The generation-cap sweep has no December runs; make_main_figures.py keeps it from September.",
    }


def figure_config(path, noroute_s123="E3"):
    cfg = figure_inputs(noroute_s123)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wording", choices=["generator", "held-out", "both"], default="both")
    ap.add_argument("--september-check", action="store_true")
    ap.add_argument("--figure-config", metavar="PATH")
    ap.add_argument("--noroute-s123", choices=["R", "E3"], default="E3",
                    help="generator wording: which run supplies draws 1-3 of the no-route row "
                         "(rule: the earlier December run, which is stage E3; R is then the repeat)")
    a = ap.parse_args()
    if a.september_check:
        return september_check()
    results = {w: analyse_december(w, a.noroute_s123) for w in ("generator", "held-out")}
    missing = [(w, m) for w, r in results.items() for m in r["missing"]]
    os.makedirs(OUT_DIR, exist_ok=True)
    for w, r in results.items():
        with open(os.path.join(OUT_DIR, f"rows_{w}_latex.txt"), "w", encoding="utf-8") as f:
            f.write(latex_rows(r) + "\n")
    dump = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "noroute_s123": a.noroute_s123,
            "missing": [{"wording": w, **m} for w, m in missing], "results": results}
    with open(os.path.join(OUT_DIR, "main_tables.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(dump), f, indent=1, ensure_ascii=False)
    write_md(results, missing, a.noroute_s123)
    if a.figure_config:
        figure_config(a.figure_config, a.noroute_s123)
    for w in (["generator", "held-out"] if a.wording == "both" else [a.wording]):
        print(latex_rows(results[w]))
    print(f"% missing runs: {len(missing)} (see {os.path.relpath(MD_PATH, ROOT)})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
