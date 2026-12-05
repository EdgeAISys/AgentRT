#!/usr/bin/env python3
"""December five-draw values of the numbers the manuscript states in Problem Analysis,
Mixed-Workload Performance, the paraphrase part of Execution Ownership, and the headline
numbers of the abstract, introduction and conclusion (Qwen2.5-7B mixed workload).

Run selection is not redone here. Every run is taken from scripts/make_r1_tables.py
(december_plan, collect, analyse_december), which implements the selection rule
fixed in the analysis plan. The paired statistics are those of
analyze_paired_requests.py (cluster bootstrap by distinct request, 10,000 resamples, seed 0;
exact McNemar on the first occurrence; Holm within a family).

    .venv312/bin/python scripts/make_r1_text_numbers.py                    # both wordings, writes md + json
    .venv312/bin/python scripts/make_r1_text_numbers.py --september-check  # definitions vs the first-version text

Writes analysis_output/text_numbers.md and analysis_output/text_numbers.json.
Reads results/, data/ and the manuscript source (AGENTRT_MANUSCRIPT_TEX) only. Nothing else is written.
Missing runs leave their cells marked pending; rerun after the files arrive.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_r1_tables as M  # noqa: E402
import analyze_paired_requests as P  # noqa: E402
from _run_paths import eval_results  # noqa: E402

NOTES = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
MD_PATH = os.path.join(NOTES, "text_numbers.md")
JSON_PATH = os.path.join(NOTES, "text_numbers.json")
# LaTeX source of the manuscript; the claim check compares its sentences with the recomputed values
TEX = os.environ.get("AGENTRT_MANUSCRIPT_TEX", os.path.join(ROOT, "paper", "main.tex"))
CAP = 768                      # per-turn generation cap of the main runs (run_policy_variants_5090.sh)
T95 = M._T95
EXPOSING = M.EXPOSING          # nine baselines that show the tool
BASE_KEYS = M.BASE_KEYS        # ten baselines
PF_KEYS = M.PF_KEYS
NAMES = M.PLAIN


# --------------------------------------------------------------------------------------
# Access to runs (always through make_r1_tables' plan and status)
# --------------------------------------------------------------------------------------
class Wording:
    def __init__(self, wording, plan, runs, status, res=None):
        self.w, self.plan, self.runs, self.status, self.res = wording, plan, runs, status, res
        self.stem = M.WORDING_STEM[wording]
        self._raw = {}
        self._csv = {}

    def has(self, k, d):
        return k in self.plan and d in self.plan[k]["draws"] and d in self.runs.get(k, {})

    def ok_energy(self, k, d):
        return self.has(k, d) and self.status[k][d]["status"] == "ok"

    def draws(self, *keys):
        ds = None
        for k in keys:
            if k not in self.plan:
                return []
            have = {d for d in self.plan[k]["draws"] if self.has(k, d)}
            ds = have if ds is None else ds & have
        return sorted(ds or [])

    def planned(self, *keys):
        ds = None
        for k in keys:
            if k not in self.plan:
                return []
            have = set(self.plan[k]["draws"])
            ds = have if ds is None else ds & have
        return sorted(ds or [])

    def rec(self, k, d):
        """Full per-request records (analyze_paired_requests.load)."""
        row = self.plan[k]
        return P.load(d, row["variant"], row["prefix"][d], row["stem"], 200)

    def path(self, k, d):
        row = self.plan[k]
        return eval_results(row["variant"], d, row["prefix"][d], n=200, root=os.path.join(ROOT, "results"), stem=row["stem"])

    def raw(self, k, d):
        ck = (k, d)
        if ck not in self._raw:
            rows = [json.loads(l) for l in open(self.path(k, d)) if l.strip()]
            self._raw[ck] = {P.key(r.get("messages")): r for r in rows}
        return self._raw[ck]

    def samples(self, k, d):
        ck = (k, d)
        if ck not in self._csv:
            p = self.path(k, d)
            hits = glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), "samples_*.csv"))
            if len(hits) != 1:
                self._csv[ck] = None
            else:
                rows = list(csv.DictReader(open(hits[0])))
                js = [json.loads(l) for l in open(p) if l.strip()]
                if len(rows) != len(js):
                    raise SystemExit(f"{hits[0]}: row count differs from {p}")
                self._csv[ck] = {P.key(j.get("messages")): r for j, r in zip(js, rows)}
        return self._csv[ck]

    def src(self, d):
        return M.sources(self.stem, d)

    def energy(self, k, d):
        r = self.runs[k][d].get("energy")
        return r


def load_wording(wording, december=True):
    if december:
        plan = M.december_plan(wording)
        runs, status = M.collect(plan)
        res = M.analyse_december(wording)
    else:
        plan = M.september_plan(wording)
        runs, status = M.collect(plan, december=False)
        res = None
    return Wording(wording, plan, runs, status, res)


def tci(xs):
    """mean and 95% Student-t half-width over draws."""
    if not xs:
        return None
    if len(xs) == 1:
        return (xs[0], 0.0)
    return (st.mean(xs), T95[len(xs) - 1] * st.stdev(xs) / math.sqrt(len(xs)))


# --------------------------------------------------------------------------------------
# a. exposure quadrants (Delta x gamma) and the 2x2 outcome table
# --------------------------------------------------------------------------------------
def quadrants(W, exposed):
    ds = W.draws("never", exposed)
    out = {"exposed": exposed, "draws": ds, "per_draw": {}, "pooled": None}
    pool = collections.Counter()
    rescued_g = []
    for d in ds:
        n0, n1 = W.rec("never", d), W.rec(exposed, d)
        src = W.src(d)
        c = collections.Counter()
        for q in n0:
            sub = P.subset_of(src[q])
            dd = int(n1[q]["ok"]) - int(n0[q]["ok"])
            g = n1[q]["llm_s"] - n0[q]["llm_s"]
            gk = "g>0" if g > 0 else "g<=0"
            for s in (sub, "all"):
                c[(s, dd, gk)] += 1
                c[(s, "out", (bool(n0[q]["ok"]), bool(n1[q]["ok"])))] += 1
            c["partial_time"] += n0[q]["failed"] + n1[q]["failed"]
            if dd == 1:
                rescued_g.append(g)
        pool.update(c)
        tot = sum(c[("all", dv, gk)] for dv in (1, 0, -1) for gk in ("g>0", "g<=0"))
        out["per_draw"][d] = {
            "table": {f"{dv:+d}|{gk}": c[("all", dv, gk)] for dv in (1, 0, -1) for gk in ("g>0", "g<=0")},
            "cheaper": sum(c[("all", dv, "g<=0")] for dv in (1, 0, -1)), "n": tot,
            "rescued": c[("all", 1, "g>0")] + c[("all", 1, "g<=0")], "rescued_costlier": c[("all", 1, "g>0")],
            "partial_time_records": c["partial_time"]}
    if ds:
        out["pooled"] = {}
        for s in ("math500", "exact", "all"):
            out["pooled"][s] = {
                "table": {f"{dv:+d}|{gk}": pool[(s, dv, gk)] for dv in (1, 0, -1) for gk in ("g>0", "g<=0")},
                "outcomes": {"both_right": pool[(s, "out", (True, True))], "only_never": pool[(s, "out", (True, False))],
                             "only_exposed": pool[(s, "out", (False, True))], "both_wrong": pool[(s, "out", (False, False))]}}
        cheaper_resc = [g for g in rescued_g if g <= 0]
        out["rescued_total"] = len(rescued_g)
        out["rescued_cheaper"] = len(cheaper_resc)
        out["median_saving_all_rescued_s"] = -st.median(rescued_g) if rescued_g else None
        out["median_saving_cheaper_rescued_s"] = -st.median(cheaper_resc) if cheaper_resc else None
    return out


# --------------------------------------------------------------------------------------
# necessity versus benefit (Observation 1), exposure-only ceiling (Observation 2)
# --------------------------------------------------------------------------------------
def necessity(W, exposed="react"):
    out = {}
    for d in W.draws("never", exposed):
        n0, n1 = W.rec("never", d), W.rec(exposed, d)
        nec = [q for q in n0 if not n0[q]["ok"]]
        helps = [q for q in nec if n1[q]["ok"]]
        out[d] = {"necessary": len(nec), "rescued": len(helps), "ratio": len(helps) / len(nec) if nec else None}
    return out


def ceiling(W):
    out = {"per_draw": {}, "arms": [k for k in EXPOSING if k in W.plan]}
    for d in W.planned("never", "ours", *out["arms"]):
        if not all(W.has(k, d) for k in ["never", "ours"] + out["arms"]):
            out["per_draw"][d] = None
            continue
        n0 = W.rec("never", d)
        n = len(n0)
        s0 = sum(r["ok"] for r in n0.values())
        arms = {}
        for k in out["arms"]:
            e = W.rec(k, d)
            R = sum(1 for q in n0 if e[q]["ok"] and not n0[q]["ok"])
            K = sum(1 for q in n0 if n0[q]["ok"] and not e[q]["ok"])
            arms[k] = {"S0": s0, "R": R, "K": K, "acc_solved": sum(e[q]["ok"] for q in n0), "ceiling": (s0 + R) / n}
        best = max(arms, key=lambda k: arms[k]["ceiling"])
        ties = [k for k in arms if arms[k]["ceiling"] == arms[best]["ceiling"]]
        strongest = max(arms, key=lambda k: arms[k]["acc_solved"])
        ours = sum(r["ok"] for r in W.rec("ours", d).values())
        cmax = arms[best]["ceiling"] * n
        out["per_draw"][d] = {"n": n, "S0": s0, "arms": arms, "best_ceiling_arm": best, "best_ceiling_ties": ties,
                              "ceiling_max": arms[best]["ceiling"], "ours_solved": ours, "ours_pct": 100 * ours / cmax,
                              "strongest_exposing": strongest, "strongest_pct": 100 * arms[strongest]["acc_solved"] / cmax,
                              "strongest_ties": [k for k in arms if arms[k]["acc_solved"] == arms[strongest]["acc_solved"]]}
    return out


# --------------------------------------------------------------------------------------
# d. per-draw claims
# --------------------------------------------------------------------------------------
def jps(W, k, d):
    r = W.runs[k][d]
    e = r.get("energy")
    return e["energy_j"] / r["solved"] if e and r["solved"] else None


def per_draw(W, a="ours", against=None):
    against = against or BASE_KEYS
    out = {}
    for b in against:
        ds = W.draws(a, b)
        rows = []
        for d in ds:
            A, B = W.runs[a][d], W.runs[b][d]
            ja, jb = jps(W, a, d), jps(W, b, d)
            rows.append({"draw": d, "a_solved": A["solved"], "b_solved": B["solved"],
                         "a_j": ja, "b_j": jb, "acc_lead": A["solved"] > B["solved"], "acc_tie": A["solved"] == B["solved"],
                         "j_lead": (ja is not None and jb is not None and ja < jb)})
        da = [100 * (r["a_solved"] - r["b_solved"]) / 200 for r in rows]
        dj = [r["a_j"] - r["b_j"] for r in rows if r["a_j"] is not None and r["b_j"] is not None]
        acc_t, j_t = tci(da), (tci(dj) if len(dj) == len(rows) else None)
        out[b] = {"draws": ds, "rows": rows,
                  "acc_lead_all": bool(rows) and all(r["acc_lead"] for r in rows),
                  "j_lead_all": bool(rows) and all(r["j_lead"] for r in rows),
                  "acc_paired_t": acc_t, "acc_t_excludes0": bool(acc_t and abs(acc_t[0]) > acc_t[1]),
                  "j_paired_t": j_t, "j_t_excludes0": bool(j_t and abs(j_t[0]) > j_t[1])}
    return out


def routing(W):
    """Parser takeover and gate exposure of AgentRT per draw, and the same of each parser-in-front arm."""
    out = {}
    for d in W.draws("ours"):
        o, src = W.rec("ours", d), W.src(d)
        t = collections.Counter()
        for q, r in o.items():
            sub = P.subset_of(src[q])
            if r["takeover"]:
                t[("takeover", sub)] += 1
                t[("takeover_ok", sub)] += r["ok"]
            elif P.exposed(r):
                t[("exposed", sub)] += 1
            else:
                t[("withheld", sub)] += 1
        gcd = [q[:80] for q, r in o.items() if r["takeover"] and src[q] == "math500"]
        pf_same = {}
        for k in PF_KEYS:
            if W.has(k, d):
                p = W.rec(k, d)
                pf_same[k] = {"same_takeover_set": {q for q in p if p[q]["takeover"]} == {q for q in o if o[q]["takeover"]},
                              "takeover": sum(p[q]["takeover"] for q in p)}
        out[d] = {**{f"{a}_{s}": t[(a, s)] for a in ("takeover", "takeover_ok", "exposed", "withheld") for s in ("math500", "exact")},
                  "math500_takeover_requests": gcd, "pf": pf_same}
    return out


# --------------------------------------------------------------------------------------
# e. tokens, cap hits, power, PTE
# --------------------------------------------------------------------------------------
_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        import io as _io
        from contextlib import redirect_stderr
        with redirect_stderr(_io.StringIO()):
            from transformers import AutoTokenizer
            _TOK = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/Qwen2.5-7B-Instruct"))
    return _TOK


def decode_stats(W, k, d):
    """Same definition as scripts/analyze_decode_cost.py: tokens of every assistant message's
    content (Qwen2.5-7B tokenizer, no special tokens), summed per request; a request the runtime
    answered itself (timeline event agentrt_direct_final_answer) counts 0 tokens and no cap hit;
    a cap hit is any assistant turn with >= CAP-8 tokens."""
    tok = tokenizer()
    gens, hit = [], 0
    for r in W.raw(k, d).values():
        msgs = r.get("messages") or r.get("conversation") or []
        asst = [m for m in msgs if m.get("role") == "assistant"]
        tl = ((r.get("time_stats") or {}).get("timeline") or [])
        if any(e.get("type") == "agentrt_direct_final_answer" for e in tl if isinstance(e, dict)):
            asst = []
        lens = [len(tok.encode(str(m.get("content") or ""), add_special_tokens=False)) for m in asst]
        gens.append(sum(lens))
        if lens and max(lens) >= CAP - 8:
            hit += 1
    return {"mean_tokens": st.mean(gens), "cap_hits": hit, "n": len(gens), "cap_pct": 100 * hit / len(gens)}


def tokens(W, keys=("never", "selfdebug", "ours")):
    out = {}
    for k in keys:
        if k not in W.plan:
            continue
        per = {d: decode_stats(W, k, d) for d in W.draws(k)}
        out[k] = {"per_draw": per,
                  "mean_tokens": st.mean(v["mean_tokens"] for v in per.values()) if per else None,
                  "mean_cap_pct": st.mean(v["cap_pct"] for v in per.values()) if per else None,
                  "pooled_cap": [sum(v["cap_hits"] for v in per.values()), sum(v["n"] for v in per.values())]}
    return out


def pte(W, keys=("never", "selfdebug", "ours")):
    out = {}
    for k in keys:
        if k not in W.plan:
            continue
        per = {}
        for d in W.draws(k):
            s = W.samples(k, d)
            if s:
                per[d] = st.mean(float(r["pte"]) for r in s.values())
        out[k] = {"per_draw": per, "mean": st.mean(per.values()) if per else None}
    return out


def power(W, keys):
    vals = []
    for k in keys:
        for d in W.draws(k):
            e = W.energy(k, d)
            if e:
                vals.append((e["avg_power_w"], k, d))
    if not vals:
        return None
    by_draw = collections.defaultdict(list)
    by_pol = collections.defaultdict(list)
    for p, k, d in vals:
        by_draw[d].append(p)
        by_pol[k].append(p)
    lo, hi = min(vals), max(vals)
    pm = {k: st.mean(v) for k, v in by_pol.items()}
    return {"runs": len(vals), "min": lo, "max": hi,
            "per_draw": {d: (min(v), max(v), 100 * (max(v) - min(v)) / min(v)) for d, v in sorted(by_draw.items())},
            "policy_mean_min": min(pm.items(), key=lambda x: x[1]), "policy_mean_max": max(pm.items(), key=lambda x: x[1])}


def empty_stdout(W, keys=("always", "forced", "ours")):
    out = {}
    for k in keys:
        if k not in W.plan:
            continue
        per = {}
        for d in W.draws(k):
            s = W.samples(k, d)
            if s is None:
                continue
            o = W.rec(k, d)
            per[d] = {"empty_stdout": int(sum(float(r["empty_stdout"] or 0) for r in s.values())),
                      "no_print_code": int(sum(float(r["no_print_code"] or 0) for r in s.values())),
                      "empty_on_takeover": int(sum(float(s[q]["empty_stdout"] or 0) for q in s if o[q]["takeover"]))}
        out[k] = {"per_draw": per, "mean_empty_per_draw": st.mean(v["empty_stdout"] for v in per.values()) if per else None,
                  "total_empty": sum(v["empty_stdout"] for v in per.values())}
    return out


# --------------------------------------------------------------------------------------
# f. confidence gate
# --------------------------------------------------------------------------------------
def confidence_gate(W):
    out = {}
    for d in W.draws("confgate"):
        acc = ev = 0
        for r in W.raw("confgate", d).values():
            for e in (r.get("time_stats") or {}).get("timeline") or []:
                if isinstance(e, dict) and e.get("type") == "baseline_confidence_gate":
                    ev += 1
                    acc += bool((e.get("detail") or {}).get("accept_direct"))
        out[d] = {"accepted": acc, "gate_events": ev, "n": len(W.raw("confgate", d))}
    return out


# --------------------------------------------------------------------------------------
# c. matched-instruction control: behaviour of the visible arm on Math500
# --------------------------------------------------------------------------------------
_CODE_RE = re.compile(r'"code"\s*:\s*(.)', re.S)


def unparsed_cause(text):
    i = text.find("<tool_call>")
    block = text[i + len("<tool_call>"):]
    j = block.find("</tool_call>")
    block = (block[:j] if j >= 0 else block).strip()
    m = _CODE_RE.search(block)
    if not m:
        return "no_code_key"
    if m.group(1) == "'":
        return "single_quoted"
    if m.group(1) == '"':
        try:
            json.loads(block)
        except Exception:
            return "double_quoted_invalid_json"
        return "valid_json"
    return "other_code_value"


def classify(r):
    asst = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
    text = "\n".join(str(m.get("content") or "") for m in asst)
    if any(m.get("tool_calls") for m in asst):
        return "parsed_call", None
    if "<tool_call>" in text:
        return "unparsed_call", unparsed_cause(text)
    if "\\boxed" in text:
        return "no_call_boxed", None
    if "```" in text:
        return "no_call_code_block", None
    return "no_call_no_answer", None


def neutral_behaviour(W, draws=None):
    ds = draws or W.draws("neutral_visible", "neutral_hidden")
    cls = collections.Counter()
    vis_ok = collections.Counter()
    hid_ok = collections.Counter()
    causes = collections.Counter()
    cause_examples = collections.defaultdict(list)
    for d in ds:
        vr, vrec, hrec, src = W.raw("neutral_visible", d), W.rec("neutral_visible", d), W.rec("neutral_hidden", d), W.src(d)
        for q in vrec:
            if src[q] != "math500":
                continue
            c, cause = classify(vr[q])
            cls[c] += 1
            vis_ok[c] += vrec[q]["ok"]
            hid_ok[c] += hrec[q]["ok"]
            if cause:
                causes[cause] += 1
                if len(cause_examples[cause]) < 2:
                    cause_examples[cause].append(f"draw {d}: {q[:60]}")
    return {"draws": ds, "classes": dict(cls), "visible_right": dict(vis_ok), "hidden_right": dict(hid_ok),
            "unparsed_causes": dict(causes), "cause_examples": dict(cause_examples)}


# --------------------------------------------------------------------------------------
# h. energy per solved task
# --------------------------------------------------------------------------------------
def energy_table(W, keys):
    out = {}
    for k in keys:
        if k not in W.plan:
            continue
        per = {d: {"energy_j": W.energy(k, d)["energy_j"] if W.energy(k, d) else None, "solved": W.runs[k][d]["solved"],
                   "j_per_solved": jps(W, k, d)} for d in W.draws(k)}
        full = len(per) == len(W.plan[k]["draws"]) and all(v["energy_j"] is not None for v in per.values())
        tj = sum(v["energy_j"] for v in per.values() if v["energy_j"] is not None)
        ts = sum(v["solved"] for v in per.values() if v["energy_j"] is not None)
        js = [v["j_per_solved"] for v in per.values() if v["j_per_solved"] is not None]
        out[k] = {"per_draw": per, "complete": full, "total_j": tj, "total_solved": ts,
                  "pooled_j_per_solved": tj / ts if ts else None, "mean_j_per_solved": tci(js)}
    return out


def savings(E, a, b):
    if a not in E or b not in E or not E[a]["pooled_j_per_solved"] or not E[b]["pooled_j_per_solved"]:
        return None
    pa, pb = E[a]["pooled_j_per_solved"], E[b]["pooled_j_per_solved"]
    ma, mb = E[a]["mean_j_per_solved"][0], E[b]["mean_j_per_solved"][0]
    return {"pooled": 100 * (1 - pa / pb), "mean_of_draws": 100 * (1 - ma / mb), "a_pooled": pa, "b_pooled": pb,
            "a_mean": ma, "b_mean": mb, "complete": E[a]["complete"] and E[b]["complete"]}


# --------------------------------------------------------------------------------------
# k. parser coverage per class (method of scripts/check_synth_paraphrase.py)
# --------------------------------------------------------------------------------------
def coverage(draws=("1", "2", "3", "4", "5")):
    import io as _io
    from contextlib import redirect_stdout
    import check_synth_paraphrase as C
    import paraphrase_bank as bank
    from build_mixed_workload import render_generator
    res = {}
    for bname, templates in (("generator", None), ("dev", bank.DEV), ("heldout", bank.HELDOUT)):
        tally = collections.defaultdict(collections.Counter)
        with redirect_stdout(_io.StringIO()):
            for draw, sid, plan in C.plans_from_draws(draws):
                kind, ans = plan["kind"], plan["answer"]
                if templates is None:
                    renders = [render_generator(plan)]
                else:
                    if kind not in templates:
                        continue
                    renders = [bank.render(plan, templates, i) for i in range(len(templates[kind]))]
                for text in renders:
                    status, _ = C.evaluate(text, kind, ans)
                    tally[kind][status] += 1
                    tally[kind]["n"] += 1
                    tally[kind]["admitted"] += C.admitted(text)
                    tally[kind]["recognized_admitted"] += (status == "correct" and C.admitted(text))
        res[bname] = {k: dict(v) for k, v in tally.items()}
    return res


def workload_parser_hits(stem, draws):
    """Offline: on how many synthetic requests of each workload file does the frozen parser fire correctly?"""
    import io as _io
    from contextlib import redirect_stdout
    import check_synth_paraphrase as C
    from build_mixed_workload import synthetic_plan
    out = {}
    for d in draws:
        p = os.path.join(ROOT, "data", f"{stem}_n200_r0p30_s{d}.json")
        if not os.path.exists(p):
            continue
        c = collections.Counter()
        with redirect_stdout(_io.StringIO()):
            for it in json.load(open(p, encoding="utf-8")):
                text = P.user_full(it.get("messages"))
                if it.get("data_source") == "synthetic_python_heavy":
                    plan = synthetic_plan(int(it["synthetic_id"]))
                    s, _ = C.evaluate(text, plan["kind"], plan["answer"])
                    c["synthetic"] += 1
                    c["synthetic_" + s] += 1
                else:
                    from edgepte.policies.tool_synthesizer import synthesize_python_tool_code
                    c["math500_fires"] += synthesize_python_tool_code(text) is not None
        out[d] = dict(c)
    return out


# --------------------------------------------------------------------------------------
# agreement with ReAct (setup paragraph, outside the requested sections)
# --------------------------------------------------------------------------------------
def agreement(W, ref="react", keys=("prunetir", "confgate", "selfroute", "selfdebug")):
    out = {}
    for k in keys:
        ds = W.draws(ref, k)
        same = tot = 0
        for d in ds:
            a, b = W.rec(ref, d), W.rec(k, d)
            same += sum(a[q]["ok"] == b[q]["ok"] for q in a)
            tot += len(a)
        out[k] = {"draws": ds, "same": same, "n": tot, "pct": 100 * same / tot if tot else None}
    return out


# --------------------------------------------------------------------------------------
# the replay rows of the submitted tables (for comparison with the measured parser rows)
# --------------------------------------------------------------------------------------
def replay(W, fb):
    out = {}
    for d in W.draws("ours", fb):
        o, b = W.rec("ours", d), W.rec(fb, d)
        out[d] = sum((o[q]["ok"] if o[q]["takeover"] else b[q]["ok"]) for q in o)
    return out


def held_out_admission(W):
    """Synthetic requests the parser leaves to admission, and how many of them the gate exposes."""
    out = {}
    for d in W.draws("ours"):
        o, src = W.rec("ours", d), W.src(d)
        left = [q for q in o if src[q] != "math500" and not o[q]["takeover"]]
        out[d] = {"left": len(left), "exposed": sum(P.exposed(o[q]) for q in left),
                  "left_solved": sum(o[q]["ok"] for q in left)}
    return out


# --------------------------------------------------------------------------------------
# Everything for one wording
# --------------------------------------------------------------------------------------
ALL_ROWS = BASE_KEYS + ["ours", "noroute"] + PF_KEYS + ["neutral_hidden", "neutral_visible", "noguards"]


def compute_all(wording):
    W = load_wording(wording)
    res = W.res
    D = {"wording": wording, "W": W, "res": res}
    D["quad_react"] = quadrants(W, "react")
    D["quad_always"] = quadrants(W, "always")
    D["necessity"] = necessity(W)
    D["ceiling"] = ceiling(W)
    D["perdraw_ours"] = per_draw(W, "ours", BASE_KEYS + PF_KEYS)
    D["perdraw_noroute"] = per_draw(W, "noroute", BASE_KEYS)
    nr = {}
    for b in BASE_KEYS:
        ds = W.draws("noroute", b)
        if ds:
            nr[b] = M.paired_between(W.runs["noroute"], W.runs[b], ds, "all", "A")
    D["noroute_minus_baseline_boot"] = nr
    D["routing"] = routing(W)
    D["tokens"] = tokens(W)
    D["pte"] = pte(W)
    D["power_table"] = power(W, BASE_KEYS + ["ours", "noroute"])
    D["power_all"] = power(W, [k for k in ALL_ROWS if k in W.plan])
    D["empty"] = empty_stdout(W)
    D["confgate"] = confidence_gate(W)
    nds = W.draws("neutral_visible", "neutral_hidden")
    D["neutral_beh"] = neutral_behaviour(W, nds) if nds else None
    D["neutral_beh_123"] = neutral_behaviour(W, [d for d in nds if d in ("1", "2", "3")]) if set(("1", "2", "3")) <= set(nds) else None
    hn = W.draws("neutral_hidden", "never")
    D["hidden_minus_never"] = {s: M.paired_between(W.runs["neutral_hidden"], W.runs["never"], hn, s, "A") for s in ("math500", "exact", "all")} if hn else None
    D["energy"] = energy_table(W, [k for k in ALL_ROWS if k in W.plan])
    E = D["energy"]
    complete_base = [k for k in BASE_KEYS if W.draws(k)]
    pooled_acc = {k: res["rows"][k]["solved"] / res["rows"][k]["n"] for k in complete_base if k in res["rows"]}
    D["strongest_base"] = max(pooled_acc, key=pooled_acc.get) if pooled_acc else None
    D["savings"] = {b: savings(E, "ours", b) for b in BASE_KEYS + PF_KEYS + ["noroute"]}
    D["replay"] = {"never": replay(W, "never"), "unforced": replay(W, "unforced")}
    D["held_out_admission"] = held_out_admission(W)
    D["agreement"] = agreement(W)
    D["runs_ours"] = {d: W.runs["ours"][d]["solved"] for d in W.draws("ours")}
    D["runs_pfn"] = {d: W.runs["pf_never"][d]["solved"] for d in W.draws("pf_never")}
    return D


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------
def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def dci(r, prec=1):
    return f"{r['diff']:+.{prec}f} [{r['lo']:+.{prec}f}, {r['hi']:+.{prec}f}]"


def full(D, *keys):
    W = D["W"]
    return all(len(W.draws(k)) == len(W.plan[k]["draws"]) for k in keys if k in W.plan) and all(k in W.plan for k in keys)


def drawtag(D, *keys):
    W = D["W"]
    ds = W.draws(*keys)
    pl = W.planned(*keys)
    if not ds:
        return "no runs"
    return "draw " + ",".join(ds) + ("" if ds == pl else f" (planned {','.join(pl)}, missing {','.join(d for d in pl if d not in ds)})")


def row(D, k):
    return D["res"]["rows"].get(k)


def acc(D, k, what="acc"):
    r = row(D, k)
    if not r:
        return None
    s, n = {"acc": ("solved", "n"), "neg": ("neg_solved", "neg_n"), "pos": ("pos_solved", "pos_n")}[what]
    return r[s], r[n]


def accs(D, k, what="acc", prec=3):
    a = acc(D, k, what)
    return f"{a[0] / a[1]:.{prec}f}" if a else "pending"


def cnt(D, k, what="acc"):
    a = acc(D, k, what)
    return f"{a[0]}/{a[1]}" if a else "pending"


def jmean(D, k):
    r = row(D, k)
    return r["j_per_solved"][0] if r and r.get("j_per_solved") else None


def jstr(D, k):
    j = jmean(D, k)
    return f"{j:.1f}" if j is not None else "pending"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return out


def tex_lines():
    # The manuscript source is not distributed; without it the claim check is skipped.
    if not os.path.exists(TEX):
        return []
    return open(TEX, encoding="utf-8").read().splitlines()


def find_line(anchor, after=None):
    lines = tex_lines()
    start = 0
    if after:
        for i, l in enumerate(lines):
            if after in l:
                start = i
                break
    for i in range(start, len(lines)):
        if anchor in lines[i]:
            return i + 1
    return None


# --------------------------------------------------------------------------------------
# Claims, sentence by sentence
# --------------------------------------------------------------------------------------
def pen(D, k):
    return D["res"]["tests"]["exposure_penalty_math500"].get(k)


def om(D, k, sub="all"):
    return D["res"]["tests"]["ours_minus_baseline"][sub].get(k)


def opf(D, k, sub="all"):
    return D["res"]["tests"]["ours_minus_pf"][sub].get(k)


def xy(D, k):
    return f"{NAMES[k]} ({accs(D, k, 'neg')}, {accs(D, k, 'pos')})"


def ceil_list(D, field):
    return [(d, v[field]) for d, v in D["ceiling"]["per_draw"].items() if v]


def rng(xs, fmt="{:.0f}"):
    return (fmt + "–" + fmt).format(min(xs), max(xs)) if xs else "pending"


CLAIMS = []


def claim(sec, anchor, quote, sept, wording, keys, how, dec, counts, verdict, after=None):
    CLAIMS.append(dict(sec=sec, anchor=anchor, quote=quote, sept=sept, wording=wording, keys=keys, how=how,
                       dec=dec, counts=counts, verdict=verdict, after=after))


def evaluate_claims(G, H):
    out = []
    for c in CLAIMS:
        D = {"G": G, "H": H, "G+H": G, "—": G}.get(c["wording"], G)
        line = find_line(c["anchor"], c["after"])
        try:
            dec = c["dec"](G, H) if c["dec"] else "—"
        except Exception as e:  # noqa: BLE001
            dec = "pending (missing runs)"
        try:
            counts = c["counts"](G, H) if c["counts"] else ""
        except Exception as e:  # noqa: BLE001
            counts = ""
        try:
            tag, note = c["verdict"](G, H)
        except Exception as e:  # noqa: BLE001
            tag, note = "pending", f"{type(e).__name__}: {e}"
        pending = []
        for w, keys in c["keys"]:
            DD = G if w == "G" else H
            if keys and not full(DD, *keys):
                pending.append(("generator" if w == "G" else "held-out") + " " + ", ".join(
                    f"{NAMES.get(k, k)} {drawtag(DD, k)}" for k in keys if not full(DD, k)))
        if pending and tag not in ("cannot recompute", "not data-dependent"):
            note = ("missing: " + "; ".join(pending) + ". " + (" value from the existing draws: " + tag + ". " if tag != "pending" else "") + (note or "")).strip()
            tag = "pending"
        out.append(dict(line=line, sec=c["sec"], quote=c["quote"], sept=c["sept"], dec=dec, counts=counts,
                        wording={"G": "generator", "H": "held-out", "G+H": "both", "—": "—"}[c["wording"]],
                        how=c["how"], tag=tag, note=note))
    return out


def same(a, b):
    return ("consistent", "") if a == b else ("value changed", "")


def define_claims():
    CLAIMS.clear()
    # ---------------- Abstract ----------------
    claim("abstract", "improves overall accuracy by up to $28$", "improves overall accuracy by up to 28 percentage points", "28",
          "G", [("G", ["ours"] + BASE_KEYS)], "AgentRT minus each baseline (all requests, paired, raw counts), take the maximum",
          lambda G, H: f"{max(om(G, b)['diff'] for b in BASE_KEYS):.1f} (vs {NAMES[max(BASE_KEYS, key=lambda b: om(G, b)['diff'])]})",
          lambda G, H: f"{om(G, 'never')['num']:+d}/{om(G, 'never')['n']}",
          lambda G, H: same(f"{max(om(G, b)['diff'] for b in BASE_KEYS):.0f}", "28"))
    claim("abstract", "($11$ over the strongest baseline)", "(11 over the strongest baseline)", "11 (11.0, vs unforced schema)",
          "G", [("G", ["ours", "unforced"])], "AgentRT minus the most accurate baseline without a parser, paired",
          lambda G, H: f"{dci(om(G, G['strongest_base']))} (strongest baseline: {NAMES[G['strongest_base']]})",
          lambda G, H: f"{om(G, G['strongest_base'])['num']:+d}/{om(G, G['strongest_base'])['n']}, wins/losses {om(G, G['strongest_base'])['wins']}/{om(G, G['strongest_base'])['losses']}",
          lambda G, H: same(f"{om(G, G['strongest_base'])['diff']:.0f}", "11"))
    claim("abstract", "reduces GPU energy per solved task by up to $69\\%$", "reduces GPU energy per solved task by up to 69%",
          "69 (1−54.4/177.5, vs confidence gate)", "G", [("G", ["ours"] + BASE_KEYS)],
          "1 − AgentRT J/solved ÷ baseline J/solved, take the maximum; two methods: ratio of the per-draw J/solved means; ratio of total joules to total solved over the five draws",
          lambda G, H: (lambda b: f"ratio of means {G['savings'][b]['mean_of_draws']:.1f}%, pooled ratio {G['savings'][b]['pooled']:.1f}% (vs {NAMES[b]})")(
              max(BASE_KEYS, key=lambda b: G['savings'][b]['mean_of_draws'])),
          lambda G, H: (lambda b: f"AgentRT {G['savings'][b]['a_mean']:.1f} vs {G['savings'][b]['b_mean']:.1f} J/solved (mean)")(
              max(BASE_KEYS, key=lambda b: G['savings'][b]['mean_of_draws'])),
          lambda G, H: same(f"{max(G['savings'][b]['mean_of_draws'] for b in BASE_KEYS):.0f}", "69"))
    claim("abstract", "admission adds $3.8$ points on held-out phrasings", "admission adds 3.8 points on held-out phrasings",
          "3.8 (replay: AgentRT minus the 'parser+never' replay)", "H", [("H", ["ours", "pf_never"])],
          "December has a measured parser+never arm: AgentRT minus parser+never, all requests, paired",
          lambda G, H: f"{dci(opf(H, 'pf_never'))} (measured arm); replay basis {100 * (sum(H['runs_ours'][d] for d in H['replay']['never']) - sum(H['replay']['never'].values())) / (200 * len(H['replay']['never'])):+.1f} (draw {','.join(H['replay']['never'])})",
          lambda G, H: f"{opf(H, 'pf_never')['num']:+d}/{opf(H, 'pf_never')['n']}, wins/losses {opf(H, 'pf_never')['wins']}/{opf(H, 'pf_never')['losses']}, p={pstr(opf(H, 'pf_never')['p'])}",
          lambda G, H: ("value changed", "values differ after replacing the replay with the measured arm") if f"{opf(H, 'pf_never')['diff']:.1f}" != "3.8" else ("consistent", ""))
    claim("abstract", "preserves no-tool accuracy", "AgentRT preserves no-tool accuracy", "Math500 0.674 vs never 0.671",
          "G", [("G", ["ours", "never"])], "number solved by AgentRT and never-expose on the Math500 subset",
          lambda G, H: f"{accs(G, 'ours', 'neg')} vs {accs(G, 'never', 'neg')}; paired {dci(om(G, 'never', 'math500'))}",
          lambda G, H: f"{cnt(G, 'ours', 'neg')} vs {cnt(G, 'never', 'neg')}",
          lambda G, H: ("consistent", "still level") if abs(om(G, 'never', 'math500')['diff']) < 2 else ("value changed", ""))
    claim("abstract", "A replay shows that the accuracy gains on the primary workload derive from runtime-owned execution",
          "A replay shows that the accuracy gains on the primary workload derive from runtime-owned execution",
          "replay: parser+never 0.772 = AgentRT 0.772", "G", [("G", ["ours", "pf_never"])],
          "December uses the measured arm: AgentRT minus parser+never, all requests",
          lambda G, H: f"parser+never {accs(G, 'pf_never')}, AgentRT {accs(G, 'ours')}; AgentRT minus it {dci(opf(G, 'pf_never'))}",
          lambda G, H: f"{cnt(G, 'pf_never')} vs {cnt(G, 'ours')}; wins/losses {opf(G, 'pf_never')['wins']}/{opf(G, 'pf_never')['losses']}, p={pstr(opf(G, 'pf_never')['p'])}",
          lambda G, H: ("consistent", "conclusion unchanged; the evidence changes from replay to measured, so the manuscript text 'A replay shows' must be changed to measured") if opf(G, 'pf_never')['lo'] < 0 < opf(G, 'pf_never')['hi'] else ("does not hold", ""))
    claim("abstract", "keeps the lowest energy per solved task on all six models",
          "AgentRT keeps the lowest energy per solved task on all six models", "Qwen2.5-7B: 54.4 J, lowest among the ten baselines",
          "G", [("G", ["ours"] + BASE_KEYS + PF_KEYS)], "Qwen2.5-7B part: J/solved mean compared with every row (the other five models are out of scope here)",
          lambda G, H: "AgentRT " + jstr(G, 'ours') + "; rows lower than it: " + (", ".join(f"{NAMES[k]} {jstr(G, k)}" for k in BASE_KEYS + PF_KEYS + ['noroute'] if jmean(G, k) is not None and jmean(G, k) < jmean(G, 'ours')) or "none"),
          None,
          lambda G, H: ("consistent", "still lowest among the ten baselines") if all(jmean(G, k) > jmean(G, 'ours') for k in BASE_KEYS + PF_KEYS) else (
              "weakened", "still lowest among the ten baselines; lower arms among the parser-first ones: " + ", ".join(NAMES[k] for k in PF_KEYS if jmean(G, k) < jmean(G, 'ours'))))
    # ---------------- Introduction ----------------
    claim("introduction", "nearly every tool-exposing baseline we measure loses some accuracy on them",
          "nearly every tool-exposing baseline we measure loses some accuracy on them", "8 of 9 exposing baselines are negative on Math500 (self-routing 0)",
          "G", [("G", EXPOSING + ["never"])], "each tool-exposing baseline minus never-expose, Math500, paired",
          lambda G, H: f"{sum(pen(G, k)['diff'] < 0 for k in EXPOSING)}/9 negative; " + ", ".join(f"{NAMES[k]} {pen(G, k)['diff']:+.1f}" for k in EXPOSING),
          lambda G, H: ", ".join(f"{NAMES[k]} {pen(G, k)['num']:+d}" for k in EXPOSING),
          lambda G, H: ("consistent", "") if sum(pen(G, k)['diff'] < 0 for k in EXPOSING) >= 8 else ("weakened", ""))
    claim("introduction", "withholding tools causes exact-computation accuracy to drop near zero",
          "withholding tools causes exact-computation accuracy to drop near zero", "0.061",
          "G", [("G", ["never"])], "accuracy of never-expose on the exact-computation tasks",
          lambda G, H: accs(G, 'never', 'pos'), lambda G, H: cnt(G, 'never', 'pos'),
          lambda G, H: same(accs(G, 'never', 'pos'), "0.061"))
    claim("introduction", "exposing tools shortens serving time on most requests and on almost all rescued ones",
          "exposing tools shortens serving time on most requests and on almost all rescued ones",
          "cheaper on 68/66/52% of requests; 109 of 119 rescued requests cheaper", "G", [("G", ["react", "never"])],
          "ReAct vs never-expose, γ = difference in model decoding seconds, ≤0 counts as cheaper",
          lambda G, H: f"cheaper per draw {', '.join(f'{100 * v[chr(99) + 'heaper'] / v['n']:.1f}%' for v in G['quad_react']['per_draw'].values())}; rescued {G['quad_react']['rescued_total']} requests, {G['quad_react']['rescued_cheaper']} requests cheaper",
          lambda G, H: f"cheaper {sum(v['cheaper'] for v in G['quad_react']['per_draw'].values())}/{sum(v['n'] for v in G['quad_react']['per_draw'].values())}",
          lambda G, H: ("consistent", "direction unchanged") if all(v['cheaper'] > v['n'] / 2 for v in G['quad_react']['per_draw'].values()) else ("weakened", "some draw is below half"))
    claim("introduction", "ranging from $17\\%$ of requests down to $1\\%$ across six models",
          "admission headroom ... ranging from 17% of requests down to 1% across six models", "Qwen2.5-7B 0.07–0.10 (headroom table)",
          "G", [("G", ["never"] + EXPOSING)], "K/n of Qwen2.5-7B: range over draws of K/n for the strongest exposing baseline (by pooled accuracy over the five draws); the endpoints 17% and 1% come from other models",
          lambda G, H: (lambda b: f"{NAMES[b]}: {rng([v['arms'][b]['K'] / v['n'] for v in G['ceiling']['per_draw'].values() if v], '{:.3f}')}")(G['strongest_base']),
          lambda G, H: (lambda b: "K = " + ", ".join(str(v['arms'][b]['K']) for v in G['ceiling']['per_draw'].values() if v))(G['strongest_base']),
          lambda G, H: ("consistent", "still between 1% and 17%, endpoints unaffected") if all(0.01 <= v['arms'][G['strongest_base']]['K'] / v['n'] <= 0.17 for v in G['ceiling']['per_draw'].values() if v) else ("value changed", ""))
    claim("introduction", "outperforming ten baselines by up to $28$ percentage points", "outperforming ten baselines by up to 28 percentage points (11 points over the strongest baseline) with up to 69% lower GPU energy",
          "28 / 11 / 69%", "G", [("G", ["ours"] + BASE_KEYS)], "same three numbers as the abstract",
          lambda G, H: f"{max(om(G, b)['diff'] for b in BASE_KEYS):.1f} / {om(G, G['strongest_base'])['diff']:.1f} / {max(G['savings'][b]['mean_of_draws'] for b in BASE_KEYS):.1f}%",
          None, lambda G, H: ("value changed", "11 → " + f"{om(G, G['strongest_base'])['diff']:.0f}") if f"{om(G, G['strongest_base'])['diff']:.0f}" != "11" else ("consistent", ""))
    claim("introduction", "while admission adds $+3.8$ points under partial parser coverage", "replay experiments showing that primary mixed-workload accuracy gains originate from runtime-owned execution while admission adds +3.8 points under partial parser coverage",
          "+3.8 (held-out replay)", "H", [("H", ["ours", "pf_never"])], "same as the abstract: AgentRT minus the measured parser+never, held-out, all requests",
          lambda G, H: dci(opf(H, 'pf_never')), lambda G, H: f"{opf(H, 'pf_never')['num']:+d}/{opf(H, 'pf_never')['n']}",
          lambda G, H: ("value changed", "") if f"{opf(H, 'pf_never')['diff']:.1f}" != "3.8" else ("consistent", ""))
    # ---------------- Problem analysis ----------------
    after = "\\section{Problem Analysis}"
    claim("problem analysis", "Withholding tools achieves the highest accuracy on tool-negative problems ($0.671$)",
          "Withholding tools achieves the highest accuracy on tool-negative problems (0.671)", "0.671; highest (tied with self-routing)",
          "G", [("G", ["never"] + BASE_KEYS + ["ours", "noroute"])], "Math500 accuracy; compared with the other policies in Figure 1a",
          lambda G, H: f"{accs(G, 'never', 'neg')}; higher: " + (", ".join(f"{NAMES[k]} {accs(G, k, 'neg')}" for k in BASE_KEYS + ['ours', 'noroute'] if k != 'never' and acc(G, k, 'neg')[0] > acc(G, 'never', 'neg')[0]) or "none"),
          lambda G, H: cnt(G, 'never', 'neg') + "; " + ", ".join(f"{NAMES[k]} {cnt(G, k, 'neg')}" for k in ['selfroute', 'ours', 'noroute']),
          lambda G, H: ("weakened", "among the ten baselines self-routing has " + str(acc(G, 'selfroute', 'neg')[0] - acc(G, 'never', 'neg')[0]) + " more than never (within run-to-run variation), in September the two were tied; AgentRT without runtime routing is also higher (not a baseline)") if any(acc(G, k, 'neg')[0] > acc(G, 'never', 'neg')[0] for k in BASE_KEYS if k != 'never') else ("value changed", ""),
          after)
    claim("problem analysis", "but fails on exact computation ($0.061$)", "but fails on exact computation (0.061)", "0.061", "G", [("G", ["never"])],
          "never-expose accuracy on exact-computation tasks", lambda G, H: accs(G, 'never', 'pos'), lambda G, H: cnt(G, 'never', 'pos'),
          lambda G, H: same(accs(G, 'never', 'pos'), "0.061"), after)
    claim("problem analysis", "loses between $3$ and $18$ percentage points on tool-negative requests",
          "Every evaluated baseline that exposes a tool schema loses between 3 and 18 percentage points on tool-negative requests",
          "3.6–18.1 (excluding self-routing)", "G", [("G", EXPOSING + ["never"])], "exposing baselines (except self-routing) minus never-expose, Math500, paired, take the range",
          lambda G, H: rng([-pen(G, k)['diff'] for k in EXPOSING if k != 'selfroute'], "{:.1f}") + "; " + ", ".join(f"{NAMES[k]} {pen(G, k)['diff']:+.1f}" for k in EXPOSING if k != 'selfroute'),
          lambda G, H: ", ".join(f"{NAMES[k]} {pen(G, k)['num']:+d}/{pen(G, k)['n']}" for k in EXPOSING if k != 'selfroute'),
          lambda G, H: ("consistent", "") if all(pen(G, k)['diff'] < 0 for k in EXPOSING if k != 'selfroute') and f"{min(-pen(G, k)['diff'] for k in EXPOSING if k != 'selfroute'):.0f}" == "3" and f"{max(-pen(G, k)['diff'] for k in EXPOSING if k != 'selfroute'):.0f}" == "18" else
          (("value changed", "all still negative, range changed") if all(pen(G, k)['diff'] < 0 for k in EXPOSING if k != 'selfroute') else ("does not hold", "an exposing baseline is not negative")), after)
    claim("problem analysis", "self-routing avoids this degradation only by expending an extra generation step",
          "self-routing avoids this degradation", "self-routing minus never 0.0", "G", [("G", ["selfroute", "never"])],
          "self-routing minus never-expose, Math500", lambda G, H: dci(pen(G, 'selfroute')), lambda G, H: f"{pen(G, 'selfroute')['num']:+d}/{pen(G, 'selfroute')['n']}",
          lambda G, H: ("consistent", "") if pen(G, 'selfroute')['lo'] <= 0 <= pen(G, 'selfroute')['hi'] else ("value changed", ""), after)
    # matched-instruction control
    nh = lambda G, sub: G['res']['neutral']['visible_minus_hidden'][sub]  # noqa: E731
    claim("problem analysis", "On the $420$ tool-negative requests of three draws", "On the 420 tool-negative requests of three draws",
          "420 / three (December draws 1–3)", "G", [("G", ["neutral_hidden", "neutral_visible"])], "number of Math500 requests in the draws that both arms have",
          lambda G, H: f"{nh(G, 'math500')['n']} requests, {len(G['res']['neutral']['draws'])} draws", None,
          lambda G, H: ("value changed", "three → five draws"), after)
    claim("problem analysis", "solves $273$ with the schema hidden and $214$ with the schema visible", "Qwen2.5-7B solves 273 with the schema hidden and 214 with the schema visible",
          "273 / 214", "G", [("G", ["neutral_hidden", "neutral_visible"])], "number solved on Math500 by both arms, summed over the five draws",
          lambda G, H: f"{acc(G, 'neutral_hidden', 'neg')[0]} / {acc(G, 'neutral_visible', 'neg')[0]}", lambda G, H: f"{cnt(G, 'neutral_hidden', 'neg')} / {cnt(G, 'neutral_visible', 'neg')}",
          lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "The loss is $14.0$ points, with a $95\\%$ bootstrap interval", "The loss is 14.0 points, with a 95% bootstrap interval over requests of [8.4,19.6]",
          "14.0 [8.4, 19.6]", "G", [("G", ["neutral_hidden", "neutral_visible"])], "visible minus hidden, Math500, cluster bootstrap",
          lambda G, H: f"{-nh(G, 'math500')['diff']:.1f} [{-nh(G, 'math500')['hi']:.1f}, {-nh(G, 'math500')['lo']:.1f}]",
          lambda G, H: f"{nh(G, 'math500')['num']:+d}/{nh(G, 'math500')['n']}, wins/losses {nh(G, 'math500')['wins']}/{nh(G, 'math500')['losses']}, p={pstr(nh(G, 'math500')['p'])}",
          lambda G, H: ("value changed", "direction unchanged, interval excludes 0") if nh(G, 'math500')['hi'] < 0 else ("does not hold", ""), after)
    claim("problem analysis", "On the $180$ tool-positive requests the visible arm solves $72$ and the hidden arm $9$",
          "On the 180 tool-positive requests the visible arm solves 72 and the hidden arm 9", "180: 72 / 9", "G",
          [("G", ["neutral_hidden", "neutral_visible"])], "number solved on exact-computation tasks by both arms",
          lambda G, H: f"{acc(G, 'neutral_visible', 'pos')[1]}: {acc(G, 'neutral_visible', 'pos')[0]} / {acc(G, 'neutral_hidden', 'pos')[0]}", None,
          lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "solves $7$ fewer tool-negative requests than never-expose", "With the schema hidden it solves 7 fewer tool-negative requests than never-expose, and the interval of this difference includes zero",
          "7 requests, interval includes 0", "G", [("G", ["neutral_hidden", "never"])], "neutral prompt hidden arm minus never-expose, Math500, paired",
          lambda G, H: f"{-G['hidden_minus_never']['math500']['num']} requests, {dci(G['hidden_minus_never']['math500'])}",
          lambda G, H: f"{cnt(G, 'neutral_hidden', 'neg')} vs {cnt(G, 'never', 'neg')}; wins/losses {G['hidden_minus_never']['math500']['wins']}/{G['hidden_minus_never']['math500']['losses']}, p={pstr(G['hidden_minus_never']['math500']['p'])}",
          lambda G, H: ("value changed", "interval still includes 0") if G['hidden_minus_never']['math500']['lo'] <= 0 <= G['hidden_minus_never']['math500']['hi'] else ("does not hold", "interval excludes 0"), after)
    nb = lambda G: G['neutral_beh']  # noqa: E731
    claim("problem analysis", "issues a parsed tool call on $119$ tool-negative requests and answers without a call on $164$",
          "the model issues a parsed tool call on 119 tool-negative requests and answers without a call on 164. On these 283 requests the visible arm solves 212 and the hidden arm 210",
          "119 / 164; 212 vs 210 on 283 requests", "G", [("G", ["neutral_hidden", "neutral_visible"])], "visible arm Math500 classified by behavior (see section c); 'no call, answered' includes the 1 request whose text has a code block and also a boxed answer",
          lambda G, H: (lambda b: f"{b['classes']['parsed_call']} / {b['classes']['no_call_boxed']}; {b['classes']['parsed_call'] + b['classes']['no_call_boxed']} requests: {b['visible_right']['parsed_call'] + b['visible_right']['no_call_boxed']} vs {b['hidden_right']['parsed_call'] + b['hidden_right']['no_call_boxed']}")(nb(G)),
          None, lambda G, H: ("value changed", "both arms still close"), after)
    claim("problem analysis", "The loss comes from $77$ requests where the model writes a tool call", "The loss comes from 77 requests where the model writes a tool call that the serving engine cannot parse",
          "77", "G", [("G", ["neutral_visible"])], "visible arm Math500: wrote <tool_call> but no call was parsed",
          lambda G, H: str(nb(G)['classes']['unparsed_call']), None, lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "In $48$ of them the code is a single-quoted Python string", "In 48 of them the code is a single-quoted Python string inside the JSON arguments, and in 28 the code string holds unescaped characters",
          "48 / 28 (1 more request)", "G", [("G", ["neutral_visible"])], "the value of \"code\" in the first <tool_call> block starts with a single quote; or starts with a double quote but the whole block is not valid JSON",
          lambda G, H: f"{nb(G)['unparsed_causes'].get('single_quoted', 0)} / {nb(G)['unparsed_causes'].get('double_quoted_invalid_json', 0)} (others: " + ", ".join(f"{k} {v}" for k, v in nb(G)['unparsed_causes'].items() if k not in ('single_quoted', 'double_quoted_invalid_json')) + ")",
          None, lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "The visible arm solves $1$ of these $77$ requests and the hidden arm solves $60$", "The visible arm solves 1 of these 77 requests and the hidden arm solves 60",
          "1 / 60", "G", [("G", ["neutral_hidden", "neutral_visible"])], "number solved by both arms in this class",
          lambda G, H: f"{nb(G)['visible_right']['unparsed_call']} of {nb(G)['classes']['unparsed_call']} / {nb(G)['hidden_right']['unparsed_call']}", None,
          lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "The remaining $60$ requests end without a call or a final answer", "The remaining 60 requests end without a call or a final answer in the visible arm, and both arms solve almost none of them",
          "60; almost none solved", "G", [("G", ["neutral_hidden", "neutral_visible"])], "visible arm: no call, no boxed answer",
          lambda G, H: f"{nb(G)['classes']['no_call_no_answer']}; visible solves {nb(G)['visible_right']['no_call_no_answer']}, hidden solves {nb(G)['hidden_right']['no_call_no_answer']}",
          None, lambda G, H: ("value changed", "'almost none solved' still holds") if nb(G)['hidden_right']['no_call_no_answer'] <= 0.1 * nb(G)['classes']['no_call_no_answer'] else ("weakened", ""), after)
    # quadrants
    q = lambda G: G['quad_react']  # noqa: E731
    claim("problem analysis", "exposure reduces serving cost on $68\\%$, $66\\%$, and $52\\%$ of requests across three workload draws",
          "exposure reduces serving cost on 68%, 66%, and 52% of requests across three workload draws", "68 / 66 / 52% (3 draws)",
          "G", [("G", ["react", "never"])], "ReAct vs never-expose, fraction with γ≤0, per draw",
          lambda G, H: " / ".join(f"{100 * v['cheaper'] / v['n']:.1f}%" for v in q(G)['per_draw'].values()) + f" ({len(q(G)['per_draw'])} draws)",
          lambda G, H: " / ".join(f"{v['cheaper']}/{v['n']}" for v in q(G)['per_draw'].values()), lambda G, H: ("value changed", "each draw still above half"), after)
    claim("problem analysis", "$109$ of the $119$ rescued requests cost less under exposure", "Across all three draws, 109 of the 119 rescued requests cost less under exposure, saving a median of 36 s of decoding time",
          "109/119, median saving 36 s", "G", [("G", ["react", "never"])], "number of rescued (Δ=+1) requests with γ≤0; the median is the median of −γ over all rescued requests (September reproduces 36 s on this basis)",
          lambda G, H: f"{q(G)['rescued_cheaper']}/{q(G)['rescued_total']}, median saving {q(G)['median_saving_all_rescued_s']:.1f} s (cheaper ones only: {q(G)['median_saving_cheaper_rescued_s']:.1f} s)",
          None, lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "very few rescued requests cost more ($3/36$, $4/44$, and $3/39$)", "very few rescued requests cost more (3/36, 4/44, and 3/39)",
          "3/36, 4/44, 3/39", "G", [("G", ["react", "never"])], "number of rescued requests with γ>0, per draw",
          lambda G, H: ", ".join(f"{v['rescued_costlier']}/{v['rescued']}" for v in q(G)['per_draw'].values()), None, lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "$\\Delta=+1$ (rescued) & 3 & 33", "Table tab:quadrants, one draw (draw 1): rescued 3 | 33, unchanged 54 | 90, broken 8 | 12",
          "3|33, 54|90, 8|12 (draw 1)", "G", [("G", ["react", "never"])], "Δ×γ cross-table for draw 1 (pooled over five draws: see section a)",
          lambda G, H: (lambda t: f"{t['+1|g>0']}|{t['+1|g<=0']}, {t['+0|g>0']}|{t['+0|g<=0']}, {t['-1|g>0']}|{t['-1|g<=0']}")(q(G)['per_draw']['1']['table']),
          None, lambda G, H: ("value changed", ""), after)
    claim("problem analysis", "alone occupies the upper-right region", "fig:problem (a): AgentRT alone occupies the upper-right region",
          "AgentRT (0.674, 1.000)", "G", [("G", ["ours"] + BASE_KEYS + ["noroute"])], "Figure 1a shows the ten baselines, AgentRT, and AgentRT without runtime routing (make_main_figures config); look at the Math500 and exact-computation coordinates",
          lambda G, H: f"AgentRT ({accs(G, 'ours', 'neg')}, {accs(G, 'ours', 'pos')}); second highest on exact-computation {xy(G, max(BASE_KEYS + ['noroute'], key=lambda k: acc(G, k, 'pos')[0]))}; parser+never ({accs(G, 'pf_never', 'neg')}, {accs(G, 'pf_never', 'pos')}) if plotted",
          None, lambda G, H: ("consistent", "holds for the policies plotted; if parser+never were plotted it would land at the same position, slightly higher"), after)
    claim("problem analysis", "ranges from $0.371$ to $0.407$", "Pr[Δ>0 | ν=1] ranges from 0.371 to 0.407. Even an ideal necessity oracle thus exposes roughly 2.5× more requests",
          "0.371–0.407; about 2.5×", "G", [("G", ["react", "never"])], "ReAct vs never-expose (basis of analyze_necessity_precision.py): fraction of the requests never gets wrong that ReAct rescues, per draw",
          lambda G, H: rng([v['ratio'] for v in G['necessity'].values()], "{:.3f}") + f"; reciprocal {rng([1 / v['ratio'] for v in G['necessity'].values()], '{:.2f}')}×",
          lambda G, H: ", ".join(f"{v['rescued']}/{v['necessary']}" for v in G['necessity'].values()), lambda G, H: ("value changed", ""), after)
    # ---------------- Mixed-workload performance ----------------
    after = "\\label{sec:main}"
    claim("main results", "mean $\\pm$ $95\\%$ Student-$t$ half-width across three matched draws). Rightmost", "Table tab:main caption: across three matched draws",
          "three", "G", [("G", BASE_KEYS + ["ours", "noroute"])], "number of draws", lambda G, H: str(len(G['res']['rows']['ours']['draws'])), None,
          lambda G, H: ("value changed", "three → five; t quantile 4.30 → 2.78"), after)
    claim("main results", "Bottom rows replay the frozen parser ahead of existing policies using logged outcomes and are not served again, so they carry no energy",
          "Bottom rows replay ... are not served again, so they carry no energy", "replay, no energy", "G", [("G", PF_KEYS)], "in December all four parser-first arms were actually run and energy was measured",
          lambda G, H: "four arms measured: " + ", ".join(f"{NAMES[k]} {jstr(G, k)} J" for k in PF_KEYS), None,
          lambda G, H: ("does not hold", "the bottom rows are now measured and carry energy"), after)
    claim("main results", "Mean accuracy versus GPU energy per solved task across three matched draws", "fig:results caption: across three matched draws ... (confidence gate lies off-scale)",
          "three; confidence gate has the highest J/solved", "G", [("G", BASE_KEYS + ["ours"])], "number of draws; whether confidence gate has the highest J/solved",
          lambda G, H: f"{len(G['res']['rows']['ours']['draws'])} draws; highest J/solved: {NAMES[max(BASE_KEYS, key=lambda k: jmean(G, k))]} {max(jmean(G, k) for k in BASE_KEYS):.1f}",
          None, lambda G, H: ("value changed", "three → five") if max(BASE_KEYS, key=lambda k: jmean(G, k)) == 'confgate' else ("does not hold", "confidence gate is no longer highest"), after)
    claim("main results", "Never-expose ties for highest accuracy among baselines on tool-negative requests ($0.671$)", "Never-expose ties for highest accuracy among baselines on tool-negative requests (0.671)",
          "0.671, tied with self-routing for highest", "G", [("G", BASE_KEYS)], "Math500 accuracy of the ten baselines",
          lambda G, H: f"never {accs(G, 'never', 'neg')}; highest {NAMES[max(BASE_KEYS, key=lambda k: acc(G, k, 'neg')[0])]} {accs(G, max(BASE_KEYS, key=lambda k: acc(G, k, 'neg')[0]), 'neg')}",
          lambda G, H: ", ".join(f"{NAMES[k]} {cnt(G, k, 'neg')}" for k in ['never', 'selfroute']),
          lambda G, H: ("weakened", f"self-routing has {acc(G, 'selfroute', 'neg')[0] - acc(G, 'never', 'neg')[0]} more, no longer tied; the difference is within run-to-run variation") if acc(G, 'selfroute', 'neg')[0] > acc(G, 'never', 'neg')[0] else ("consistent", ""), after)
    claim("main results", "but scores worst overall ($0.488$)", "but scores worst overall (0.488)", "0.488, lowest", "G", [("G", BASE_KEYS)], "overall accuracy of the ten baselines",
          lambda G, H: f"{accs(G, 'never')}; lowest: {NAMES[min(BASE_KEYS, key=lambda k: acc(G, k)[0])]}", lambda G, H: cnt(G, 'never'),
          lambda G, H: ("value changed", "still lowest") if min(BASE_KEYS, key=lambda k: acc(G, k)[0]) == 'never' else ("does not hold", ""), after)
    claim("main results", "cannot be solved by text decoding ($0.061$)", "multi-digit exact arithmetic cannot be solved by text decoding (0.061)", "0.061", "G", [("G", ["never"])],
          "never-expose on exact-computation tasks", lambda G, H: accs(G, 'never', 'pos'), lambda G, H: cnt(G, 'never', 'pos'), lambda G, H: same(accs(G, 'never', 'pos'), "0.061"), after)
    claim("main results", "Always-expose raises tool-positive accuracy to $0.644$", "Always-expose raises tool-positive accuracy to 0.644 while degrading tool-negative accuracy by 18.1 points to 0.490",
          "0.644; −18.1 points; 0.490", "G", [("G", ["always", "never"])], "always-expose accuracy on exact-computation tasks and Math500; minus never is the paired difference",
          lambda G, H: f"{accs(G, 'always', 'pos')}; {dci(pen(G, 'always'))}; {accs(G, 'always', 'neg')}",
          lambda G, H: f"{cnt(G, 'always', 'pos')}; {pen(G, 'always')['num']:+d}/{pen(G, 'always')['n']}; {cnt(G, 'always', 'neg')}",
          lambda G, H: ("value changed", ""), after)
    claim("main results", "is the sole policy that preserves tool-negative accuracy", "AgentRT is the sole policy that preserves tool-negative accuracy (0.674 vs 0.671) while solving 100% of tool-positive requests",
          "0.674 vs 0.671; 100%; sole", "G", [("G", ["ours", "never"] + PF_KEYS)], "Math500 of AgentRT and never; exact-computation tasks; whether any other row also does it",
          lambda G, H: f"{accs(G, 'ours', 'neg')} vs {accs(G, 'never', 'neg')}; {accs(G, 'ours', 'pos')}; parser+never {accs(G, 'pf_never', 'neg')} / {accs(G, 'pf_never', 'pos')}",
          lambda G, H: f"{cnt(G, 'ours', 'neg')} vs {cnt(G, 'never', 'neg')}; {cnt(G, 'ours', 'pos')}; parser+never {cnt(G, 'pf_never', 'neg')} / {cnt(G, 'pf_never', 'pos')}",
          lambda G, H: ("does not hold", "'sole' does not hold: parser+never also preserves Math500 and gets 100% on exact-computation tasks") if acc(G, 'pf_never', 'neg')[0] >= acc(G, 'never', 'neg')[0] and acc(G, 'pf_never', 'pos')[0] == acc(G, 'pf_never', 'pos')[1] else ("value changed", ""), after)
    claim("main results", "achieves $0.772$ accuracy at $54.4$\\,J/solved", "AgentRT achieves 0.772 accuracy at 54.4 J/solved", "0.772 / 54.4", "G", [("G", ["ours"])],
          "AgentRT accuracy (pooled) and J/solved (mean over draws)", lambda G, H: f"{accs(G, 'ours')} / {jstr(G, 'ours')}", lambda G, H: cnt(G, 'ours'),
          lambda G, H: ("value changed", ""), after)
    claim("main results", "outperforming the strongest baseline (unforced schema, $0.662$ at $97.3$", "outperforming the strongest baseline (unforced schema, 0.662 at 97.3 J/solved) by 11.0 percentage points and 44% lower energy",
          "unforced; 0.662 / 97.3; +11.0; 44%", "G", [("G", ["ours"] + BASE_KEYS)], "strongest baseline = the baseline without a parser with the highest pooled accuracy over the five draws; difference is paired; energy saving = 1 − ratio, both methods",
          lambda G, H: (lambda b: f"{NAMES[b]}; {accs(G, b)} / {jstr(G, b)}; {dci(om(G, b))}; ratio of means {G['savings'][b]['mean_of_draws']:.1f}%, pooled ratio {G['savings'][b]['pooled']:.1f}%")(G['strongest_base']),
          lambda G, H: (lambda b: f"{cnt(G, b)}; {om(G, b)['num']:+d}/{om(G, b)['n']}")(G['strongest_base']),
          lambda G, H: ("value changed", "strongest baseline unchanged") if G['strongest_base'] == 'unforced' else ("value changed", "strongest baseline changed"), after)
    claim("main results", "and leading all ten baselines on both metrics in every draw", "leading all ten baselines on both metrics in every draw", "yes", "G", [("G", ["ours"] + BASE_KEYS)],
          "per draw, per baseline: AgentRT solves more and has lower J/solved",
          lambda G, H: "draw×baseline pairs with accuracy lead " + f"{sum(r['acc_lead'] for b in BASE_KEYS for r in G['perdraw_ours'][b]['rows'])}/{sum(len(G['perdraw_ours'][b]['rows']) for b in BASE_KEYS)}, energy lead {sum(r['j_lead'] for b in BASE_KEYS for r in G['perdraw_ours'][b]['rows'])}/{sum(len(G['perdraw_ours'][b]['rows']) for b in BASE_KEYS)}",
          None, lambda G, H: ("consistent", "") if all(G['perdraw_ours'][b]['acc_lead_all'] and G['perdraw_ours'][b]['j_lead_all'] for b in BASE_KEYS) else ("does not hold", "some draw is not ahead, see section d"), after)
    claim("main results", "paired $95\\%$ Student-$t$ intervals exclude zero against all ten baselines on accuracy and against nine of ten on J/solved",
          "paired 95% Student-t intervals exclude zero against all ten baselines on accuracy and against nine of ten on J/solved (except high-variance forced schema calls)",
          "accuracy 10/10, energy 9/10 (except forced)", "G", [("G", ["ours"] + BASE_KEYS)], "per-draw differences, t interval (degrees of freedom = number of draws − 1)",
          lambda G, H: f"accuracy {sum(G['perdraw_ours'][b]['acc_t_excludes0'] for b in BASE_KEYS)}/10, energy {sum(G['perdraw_ours'][b]['j_t_excludes0'] for b in BASE_KEYS)}/10; energy intervals that do not exclude 0: " + (", ".join(NAMES[b] for b in BASE_KEYS if not G['perdraw_ours'][b]['j_t_excludes0']) or "none"),
          None, lambda G, H: ("value changed", "December energy 10/10, no exception. Also: in September the exception under the same method is always-expose (variant tool-forced, see the September internal notes), "
                             "the manuscript wrote forced schema (strict-json-guided); this script also reproduces the always-expose exception on the September runs") if sum(G['perdraw_ours'][b]['acc_t_excludes0'] for b in BASE_KEYS) == 10 and all(G['perdraw_ours'][b]['j_t_excludes0'] for b in BASE_KEYS)
          else ("value changed", "counts or exceptions changed"), after)
    claim("main results", "Disabling the runtime-owned route drops accuracy to $0.622$", "Disabling the runtime-owned route drops accuracy to 0.622 (tool-negative 0.667, tool-positive 0.517), below Self-Debugging-style repair and below the unforced schema on average",
          "0.622 (0.667, 0.517); below self-debug and unforced", "G", [("G", ["noroute", "selfdebug", "unforced"])], "the row without runtime routing; pooled accuracy compared with the two rows",
          lambda G, H: f"{accs(G, 'noroute')} ({accs(G, 'noroute', 'neg')}, {accs(G, 'noroute', 'pos')}); self-debug {accs(G, 'selfdebug')}, unforced {accs(G, 'unforced')}",
          lambda G, H: f"{cnt(G, 'noroute')} ({cnt(G, 'noroute', 'neg')}, {cnt(G, 'noroute', 'pos')})",
          lambda G, H: ("value changed", "still below both") if acc(G, 'noroute')[0] < min(acc(G, 'selfdebug')[0], acc(G, 'unforced')[0]) else ("does not hold", ""), after)
    claim("main results", "Paired accuracy then remains significant only over never-expose and self-routing", "Paired accuracy then remains significant only over never-expose and self-routing, while the energy lead survives on every draw",
          "significant only over never and self-routing; energy lead on every draw", "G", [("G", ["noroute"] + BASE_KEYS)], "without runtime routing minus each baseline: t interval of per-draw differences; cluster bootstrap also given; energy compared per draw",
          lambda G, H: "t interval excludes 0 and positive: " + (", ".join(NAMES[b] for b in BASE_KEYS if G['perdraw_noroute'][b]['acc_t_excludes0'] and G['perdraw_noroute'][b]['acc_paired_t'][0] > 0) or "none")
          + "; bootstrap interval lower bound > 0: " + (", ".join(NAMES[b] for b in BASE_KEYS if G['noroute_minus_baseline_boot'][b]['lo'] > 0) or "none")
          + "; baselines with lower energy on every draw: " + f"{sum(G['perdraw_noroute'][b]['j_lead_all'] for b in BASE_KEYS)}/10"
          + "; vs unforced schema: " + ("lower on every draw" if G['perdraw_noroute']['unforced']['j_lead_all'] else "draw " + ",".join(r['draw'] for r in G['perdraw_noroute']['unforced']['rows'] if not r['j_lead']) + " not lower"),
          None,
          lambda G, H: ("consistent", "") if {b for b in BASE_KEYS if G['perdraw_noroute'][b]['acc_t_excludes0'] and G['perdraw_noroute'][b]['acc_paired_t'][0] > 0} == {'never', 'selfroute'} and all(G['perdraw_noroute'][b]['j_lead_all'] for b in BASE_KEYS)
          else ("does not hold", "the set with significant accuracy changed from 2 to 6 (see section d). For the energy half of the sentence: in September, under the same method, only 8 of the ten baselines were lower on every draw (few-shot and self-debug are exceptions), and vs unforced schema it was lower on every draw; for December see the left"), after)
    claim("main results", "the parser handles $61/200$ requests", "On each draw, the parser handles 61/200 requests (all 60 synthetic tasks plus 1 Math500 GCD problem)",
          "61 per draw (60 + 1)", "G", [("G", ["ours"])], "number of requests the AgentRT runtime answers directly (preexec_exact_compute)",
          lambda G, H: ", ".join(f"draw {d}: {v['takeover_exact'] + v['takeover_math500']} ({v['takeover_exact']} + {v['takeover_math500']})" for d, v in G['routing'].items()),
          None, lambda G, H: ("does not hold", "draws 4 and 5 have only 60 requests, no Math500 GCD problem") if any(v['takeover_math500'] == 0 for v in G['routing'].values()) else ("consistent", ""), after)
    claim("main results", "Routing the remaining $139$ requests to never-expose yields $0.772$ accuracy", "Routing the remaining 139 requests to never-expose yields 0.772 accuracy, matching full AgentRT (differing by +2, −2, and 0 solved requests across draws because the gate exposes only 3–6 of the 139 Math500 requests)",
          "0.772; +2, −2, 0; gate exposes 3–6 requests", "G", [("G", ["pf_never", "ours"])], "December uses the measured parser+never; difference = AgentRT minus it, per draw; gate exposures = number of Math500 requests in AgentRT where gate_decision is tool and not taken over",
          lambda G, H: f"measured {accs(G, 'pf_never')}, AgentRT {accs(G, 'ours')}; per draw " + ", ".join(f"{G['runs_ours'][d] - G['runs_pfn'][d]:+d}" for d in G['runs_ours'] if d in G['runs_pfn'])
          + "; gate exposures " + ", ".join(str(v['exposed_math500']) for v in G['routing'].values()) + "; replay basis " + ", ".join(f"{G['runs_ours'][d] - G['replay']['never'][d]:+d}" for d in G['replay']['never']),
          lambda G, H: f"{cnt(G, 'pf_never')} vs {cnt(G, 'ours')}; {dci(opf(G, 'pf_never'))}",
          lambda G, H: ("value changed", "still level; measured arm slightly higher") if opf(G, 'pf_never')['lo'] < 0 < opf(G, 'pf_never')['hi'] else ("does not hold", ""), after)
    claim("main results", "Routing remaining requests to unforced schema drops accuracy to $0.728$", "Routing remaining requests to unforced schema drops accuracy to 0.728 due to exposure loss on Math500 (0.612)",
          "0.728; Math500 0.612", "G", [("G", ["pf_unforced"])], "December uses the measured parser+unforced", lambda G, H: f"{accs(G, 'pf_unforced')}; Math500 {accs(G, 'pf_unforced', 'neg')}",
          lambda G, H: f"{cnt(G, 'pf_unforced')}; {cnt(G, 'pf_unforced', 'neg')}", lambda G, H: ("value changed", ""), after)
    claim("main results", "gating forced schema decoding yields the highest Observation", "Across all nine exposed baselines, gating forced schema decoding yields the highest ceiling (S0+R)/n on every draw",
          "forced, every draw", "G", [("G", ["never", "ours"] + EXPOSING)], "per draw, the maximum of (S0+R)/n over the nine exposing baselines",
          lambda G, H: ", ".join(f"draw {d}: {'/'.join(NAMES[k] for k in v['best_ceiling_ties'])} {v['ceiling_max']:.3f}" for d, v in G['ceiling']['per_draw'].items() if v),
          None, lambda G, H: ("does not hold", "not every draw is forced") if any(v['best_ceiling_ties'] != ['forced'] for v in G['ceiling']['per_draw'].values() if v) else ("consistent", ""), after)
    claim("main results", "reaches $98\\%$--$101\\%$ (mean $99\\%$) of this ceiling", "AgentRT reaches 98%–101% (mean 99%) of this ceiling, whereas the strongest baseline per draw reaches 83%–90% (mean 86%)",
          "98–101% (mean 99%); 83–90% (mean 86%)", "G", [("G", ["never", "ours"] + EXPOSING)], "per draw: AgentRT solved ÷ (S0+R)max; strongest exposing baseline (most solved per draw) ÷ the same ceiling",
          lambda G, H: f"{rng([x for _, x in ceil_list(G, 'ours_pct')], '{:.1f}')}% (mean {st.mean(x for _, x in ceil_list(G, 'ours_pct')):.1f}%); {rng([x for _, x in ceil_list(G, 'strongest_pct')], '{:.1f}')}% (mean {st.mean(x for _, x in ceil_list(G, 'strongest_pct')):.1f}%)",
          None, lambda G, H: ("value changed", ""), after)
    claim("main results", "surpasses $100\\%$ on draw~3", "AgentRT surpasses 100% on draw 3", "draw 3 (100.7%)", "G", [("G", ["never", "ours"] + EXPOSING)], "which draws exceed 100%",
          lambda G, H: ", ".join(f"draw {d}: {x:.1f}%" for d, x in ceil_list(G, 'ours_pct')),
          None, lambda G, H: ("does not hold", "the draws above 100% are draw " + ",".join(d for d, x in ceil_list(G, 'ours_pct') if x > 100) + ", draw 3 is " + f"{dict(ceil_list(G, 'ours_pct'))['3']:.1f}%") if dict(ceil_list(G, 'ours_pct'))['3'] <= 100 else ("consistent", ""), after)
    claim("main results", "Generation-cap sweep ($256$, $512$, $768$ tokens) on one draw", "fig:analysis (a, b): generation-cap sweep on one draw; (c) accuracy across three phrasings",
          "September sweep (maxtok-*) and model paraphrase (e2l)", "—", [], "the cap sweep and the model-paraphrase workload were not rerun in December",
          lambda G, H: "cannot recompute", None, lambda G, H: ("cannot recompute", "missing: the generation-cap 256/512 sweep runs; the held-out model-paraphrase (e2l_mixed) runs. The other two columns of panel (c) can use the December numbers"), after)
    claim("main results", "Mean GPU power varies narrowly across policies ($45.7$--$52.0$\\,W)", "Mean GPU power varies narrowly across policies (45.7–52.0 W)",
          "45.7–52.0 W", "G", [("G", BASE_KEYS + ["ours", "noroute"])], "mean power of each run (avg_power_w of the energy CSV), minimum and maximum over the rows and draws of the main table. The September 52.0 W comes from the template-routed AgentRT (e2-7b), which is not in the table",
          lambda G, H: f"main table, 12 rows: {G['power_table']['min'][0]:.1f}–{G['power_table']['max'][0]:.1f} W; including parser-first and neutral controls: {G['power_all']['min'][0]:.1f}–{G['power_all']['max'][0]:.1f} W",
          lambda G, H: f"{G['power_table']['runs']} runs; lowest {NAMES[G['power_table']['min'][1]]} draw {G['power_table']['min'][2]}, highest {NAMES[G['power_table']['max'][1]]} draw {G['power_table']['max'][2]}",
          lambda G, H: ("value changed", ""), after)
    claim("main results", "ranks never-expose roughly $3\\times$ cheaper than Self-Debugging", "The prefill-token-equivalent proxy ranks never-expose roughly 3× cheaper than Self-Debugging, whereas measured GPU energy inverts their order (131.8 vs 89.7 J/solved) across all generation caps",
          "about 3×; 131.8 vs 89.7", "G", [("G", ["never", "selfdebug"])], "PTE = mean per request of the pte column of the samples CSV, then averaged over draws; J/solved is the mean in the table. The other generation caps were not rerun in December",
          lambda G, H: f"{G['pte']['selfdebug']['mean'] / G['pte']['never']['mean']:.2f}× ({G['pte']['never']['mean']:.0f} vs {G['pte']['selfdebug']['mean']:.0f}); {jstr(G, 'never')} vs {jstr(G, 'selfdebug')}",
          None, lambda G, H: ("value changed", "direction unchanged at the 768 cap; 'across all generation caps' is supported only by the September sweep") if jmean(G, 'never') > jmean(G, 'selfdebug') else ("does not hold", ""), after)
    tk = lambda G, k: G['tokens'][k]  # noqa: E731
    claim("main results", "never-expose averages $534$ generated tokens per request", "never-expose averages 534 generated tokens per request and hits the 768-token cap on 32% of requests, versus 398 tokens (17.5% cap hits) for Self-Debugging and 327 tokens (13% cap hits) for AgentRT",
          "534 / 32%; 398 / 17.5%; 327 / 13%", "G", [("G", ["never", "selfdebug", "ours"])], "definition of analyze_decode_cost.py (see section e), computed per draw, then averaged",
          lambda G, H: "; ".join(f"{tk(G, k)['mean_tokens']:.0f} / {tk(G, k)['mean_cap_pct']:.1f}%" for k in ('never', 'selfdebug', 'ours')),
          lambda G, H: "; ".join(f"cap hits {tk(G, k)['pooled_cap'][0]}/{tk(G, k)['pooled_cap'][1]}" for k in ('never', 'selfdebug', 'ours')),
          lambda G, H: ("value changed", "ranking unchanged"), after)
    claim("main results", "makes the confidence gate the costliest policy ($177.5\\pm33.3$", "Performing tentative generation makes the confidence gate the costliest policy (177.5±33.3 J/solved)",
          "177.5±33.3, highest", "G", [("G", BASE_KEYS)], "J/solved mean ± t half-width",
          lambda G, H: f"{row(G, 'confgate')['j_per_solved'][0]:.1f}±{row(G, 'confgate')['j_per_solved'][1]:.1f}", None,
          lambda G, H: ("value changed", "still highest") if max(BASE_KEYS, key=lambda k: jmean(G, k)) == 'confgate' else ("does not hold", ""), after)
    claim("main results", "accepting $0/600$ direct answers", "never clears the default threshold, accepting 0/600 direct answers", "0/600", "G", [("G", ["confgate"])],
          "accept_direct of the baseline_confidence_gate events in the confidence-gate run timeline",
          lambda G, H: f"{sum(v['accepted'] for v in G['confgate'].values())}/{sum(v['n'] for v in G['confgate'].values())}",
          lambda G, H: f"events {sum(v['gate_events'] for v in G['confgate'].values())} in total", lambda G, H: ("value changed", "still 0") if sum(v['accepted'] for v in G['confgate'].values()) == 0 else ("does not hold", ""), after)
    claim("main results", "degrades accuracy from $0.578$ to $0.550$", "Lowering the threshold until direct answers are accepted degrades accuracy from 0.578 to 0.550",
          "0.578 → 0.550", "G", [("G", ["confgate"])], "0.578 is the accuracy of confidence gate in the table; 0.550 comes from the September threshold sweep, not rerun in December",
          lambda G, H: f"{accs(G, 'confgate')} → cannot recompute", lambda G, H: cnt(G, 'confgate'),
          lambda G, H: ("cannot recompute", "missing: confidence gate runs with a lowered threshold (not run in December); the 0.578 end will change"), after)
    claim("main results", "than never-expose ($0.488$ at $132$\\,J/solved)", "Both incur higher energy per solved task than never-expose (0.488 at 132 J/solved) and fall well below AgentRT (0.772 at 54 J/solved)",
          "0.488 / 132; 0.772 / 54", "G", [("G", ["never", "ours"])], "the never and AgentRT rows of the table; ToolRL and SMARTAgent are still single-draw September runs",
          lambda G, H: f"{accs(G, 'never')} / {jstr(G, 'never')}; {accs(G, 'ours')} / {jstr(G, 'ours')}", None,
          lambda G, H: ("value changed", "ToolRL 176 and SMARTAgent 264 J are still above never") if jmean(G, 'never') < 176 else ("does not hold", ""), after)
    # ---------------- Execution ownership / paraphrase ----------------
    after = "\\label{sec:c2}"
    claim("Rewrite", "Initial phrase-matching parsers achieved $100\\%$ on generator templates but $0/10$", "Initial phrase-matching parsers achieved 100% on generator templates but 0/10 on pre-registered paraphrases",
          "100%; 0/10", "—", [], "offline probe of the old parser, unrelated to the 7B runs", lambda G, H: "—", None, lambda G, H: ("not data-dependent", ""), after)
    cv = lambda: COVERAGE  # noqa: E731
    claim("Rewrite", "Both frozen parsers reach $100\\%$ on generator and development sets", "Both frozen parsers reach 100% on generator and development sets",
          "180/180; 1,332/1,332 (plans of 3 draws)", "G", [], "check_synth_paraphrase.py method with 300 exact-computation plans from five draws",
          lambda G, H: (lambda c: f"generator {sum(v.get('correct', 0) for v in c['generator'].values())}/{sum(v['n'] for v in c['generator'].values())}; development {sum(v.get('correct', 0) for v in c['dev'].values())}/{sum(v['n'] for v in c['dev'].values())}")(cv()['5']),
          None, lambda G, H: ("value changed", "still 100%, denominator changed"), after)
    claim("Rewrite", "exact-computation coverage is $69\\%$ ($762/1{,}104$", "On the held-out bank, exact-computation coverage is 69% (762/1,104 with zero wrong answers; admission or override admits 97.8% of recognized prompts)",
          "69% (762/1104, 0 wrong); 97.8%", "G", [], "same as above, held-out templates; 97.8% in September is the share of all held-out renderings that were admitted (by the gate or covered by the parser) (1080/1104)",
          lambda G, H: (lambda c: (lambda n, ok, wr, ad: f"{100 * ok / n:.1f}% ({ok}/{n}, wrong {wr}); admitted {100 * ad / n:.1f}% ({ad}/{n})")(
              sum(v['n'] for v in c['heldout'].values()), sum(v.get('correct', 0) for v in c['heldout'].values()),
              sum(v.get('wrong_kind', 0) + v.get('wrong_answer', 0) for v in c['heldout'].values()), sum(v['admitted'] for v in c['heldout'].values())))(cv()['5']),
          None, lambda G, H: ("value changed", ""), after)
    claim("Rewrite", "On them, exact-computation coverage reaches $90\\%$ ($486/540$", "On [model-written rewrites], exact-computation coverage reaches 90% (486/540, zero errors)",
          "486/540", "—", [], "data/llm_paraphrases_mixed.json has rewrites only for the 180 plans of draws 1–3",
          lambda G, H: "cannot recompute", None, lambda G, H: ("cannot recompute", "missing: model rewrites of the exact-computation plans of draws 4 and 5 (not generated in December)"), after)
    claim("Rewrite", "alters $0$ synthetic routes and $1$ Math500 GCD route per draw", "Replaying primary mixed-workload draws through the rebuilt parser alters 0 synthetic routes and 1 Math500 GCD route per draw",
          "1 GCD request per draw", "G", [("G", ["ours"])], "number of Math500 requests taken over by the parser in the AgentRT runs; number of offline parser triggers on the workload files",
          lambda G, H: "runs: " + ", ".join(f"draw {d}: {v['takeover_math500']}" for d, v in G['routing'].items()) + "; offline: " + ", ".join(f"draw {d}: {v['math500_fires']}" for d, v in WL_HITS['e2_mixed'].items()),
          None, lambda G, H: ("does not hold", "0 requests in draws 4 and 5 (the Math500 problems of these two draws are taken from problem 200 onward, and the GCD problems are not among them)") if any(v['takeover_math500'] == 0 for v in G['routing'].values()) else ("consistent", ""), after)
    claim("Rewrite", "Modular power & 24/24 & 192/192", "Table tab:coverage: generator / development / held-out columns per class", "3 draws (see table)", "G", [],
          "per-class counts for five draws are in section k; model-written column: cannot recompute", lambda G, H: "see section k", None, lambda G, H: ("value changed", "generator and development columns still all correct; held-out column: see section k"), after)
    claim("Rewrite", "the parser covers $39$--$42$ of $60$ synthetic requests per draw", "the parser covers 39–42 of 60 synthetic requests per draw (52–55 on model rewrites)",
          "39–42; 52–55", "H", [("H", ["ours"])], "number of exact-computation requests taken over in the held-out AgentRT runs; offline counts on the workload files are also given. Model rewrites: cannot recompute",
          lambda G, H: "runs: " + ", ".join(f"draw {d}: {v['takeover_exact']}" for d, v in H['routing'].items()) + "; offline: " + ", ".join(f"draw {d}: {v.get('synthetic_correct', 0)}" for d, v in WL_HITS['e2p_mixed'].items()),
          None, lambda G, H: ("value changed", "offline, all five draws are within 39–42") if all(39 <= v.get('synthetic_correct', 0) <= 42 for v in WL_HITS['e2p_mixed'].values()) else ("value changed", ""), after)
    claim("Rewrite", "achieves $0.713$ accuracy at $59.2$\\,J/solved", "AgentRT achieves 0.713 accuracy at 59.2 J/solved (0.760 at 51.9 J/solved on model rewrites)",
          "0.713 / 59.2; 0.760 / 51.9", "H", [("H", ["ours"])], "held-out AgentRT row; model rewrites: cannot recompute",
          lambda G, H: f"{accs(H, 'ours')} / {jstr(H, 'ours')}; model rewrites: cannot recompute", lambda G, H: cnt(H, 'ours'), lambda G, H: ("value changed", ""), after)
    claim("Rewrite", "leading all baselines on both axes in every draw (unforced schema", "leading all baselines on both axes in every draw (unforced schema: 0.638 at 97.1 J/solved)",
          "yes; unforced 0.638 / 97.1", "H", [("H", ["ours"] + BASE_KEYS)], "every draw, every baseline: more solved and lower J/solved",
          lambda G, H: f"accuracy lead {sum(r['acc_lead'] for b in BASE_KEYS for r in H['perdraw_ours'][b]['rows'])}/{sum(len(H['perdraw_ours'][b]['rows']) for b in BASE_KEYS)}, energy lead {sum(r['j_lead'] for b in BASE_KEYS for r in H['perdraw_ours'][b]['rows'])}/{sum(len(H['perdraw_ours'][b]['rows']) for b in BASE_KEYS)}; unforced {accs(H, 'unforced')} / {jstr(H, 'unforced')}",
          None, lambda G, H: ("consistent", "") if all(H['perdraw_ours'][b]['acc_lead_all'] and H['perdraw_ours'][b]['j_lead_all'] for b in BASE_KEYS if H['perdraw_ours'][b]['rows']) else ("does not hold", "some draw is not ahead"), after)
    claim("Rewrite", "Disabling the runtime-owned route drops accuracy to $0.587$", "Disabling the runtime-owned route drops accuracy to 0.587, so the route is still worth 12.6 points at about two-thirds coverage",
          "0.587; 12.6 points", "H", [("H", ["ours", "noroute"])], "held-out without-runtime-routing row; AgentRT minus it (paired)",
          lambda G, H: f"{accs(H, 'noroute')}; {dci(om(H, 'noroute'))}", lambda G, H: f"{cnt(H, 'noroute')}; {om(H, 'noroute')['num']:+d}/{om(H, 'noroute')['n']}",
          lambda G, H: ("value changed", ""), after)
    claim("Rewrite", "runtime-owned routes produce $0$ empty or malformed observations", "runtime-owned routes produce 0 empty or malformed observations across all configurations versus 47 (always-expose) and 239 (forced schema)",
          "0 vs 47 / 239", "G+H", [("G", ["always", "forced", "ours"]), ("H", ["always", "forced", "ours"])], "empty_stdout in the samples CSV, summed per draw and then averaged (the September 47 and 239 are generator-wording counts; the sentence is in the held-out part); for AgentRT only taken-over requests are counted",
          lambda G, H: f"generator {G['empty']['always']['mean_empty_per_draw']:.0f} / {G['empty']['forced']['mean_empty_per_draw']:.0f}, AgentRT taken-over requests {sum(v['empty_on_takeover'] for v in G['empty']['ours']['per_draw'].values())}; held-out {H['empty']['always']['mean_empty_per_draw']:.0f} / {H['empty']['forced']['mean_empty_per_draw']:.0f}, AgentRT taken-over requests {sum(v['empty_on_takeover'] for v in H['empty']['ours']['per_draw'].values())}",
          lambda G, H: f"total: generator {G['empty']['always']['total_empty']} / {G['empty']['forced']['total_empty']}; held-out {H['empty']['always']['total_empty']} / {H['empty']['forced']['total_empty']}",
          lambda G, H: ("value changed", ""), after)
    claim("Rewrite", "The parser leaves $18$--$21$ synthetic requests per draw to admission", "The parser leaves 18–21 synthetic requests per draw to admission, and the gate exposes 17–21 of the requests the parser leaves",
          "18–21; 17–21", "H", [("H", ["ours"])], "held-out AgentRT: number of exact-computation requests not taken over; in September the gate-exposure count was the number of requests with gate = tool among all non-taken-over requests (including Math500) (15+6, 16+3, 11+6)",
          lambda G, H: "left to admission " + ", ".join(str(v['left']) for v in H['held_out_admission'].values()) + "; gate exposure (all not taken over) " + ", ".join(str(H['routing'][d]['exposed_math500'] + H['routing'][d]['exposed_exact']) for d in H['routing'])
          + " (of which exact-computation " + ", ".join(str(v['exposed']) for v in H['held_out_admission'].values()) + ")",
          None, lambda G, H: ("value changed", ""), after)
    claim("Rewrite", "gains $3.8$ points on average over the parser-then-never-expose replay ($0.675$) and is ahead of it on every draw",
          "AgentRT gains 3.8 points on average over the parser-then-never-expose replay (0.675) and is ahead of it on every draw",
          "+3.8; 0.675; ahead on every draw", "H", [("H", ["ours", "pf_never"])], "December uses measured parser+never; AgentRT minus it (paired); per-draw comparison of solved counts",
          lambda G, H: f"{dci(opf(H, 'pf_never'))}; {accs(H, 'pf_never')}; per draw " + ", ".join(f"{H['runs_ours'][d] - H['runs_pfn'][d]:+d}" for d in H['runs_ours'] if d in H['runs_pfn']),
          lambda G, H: f"{cnt(H, 'pf_never')} vs {cnt(H, 'ours')}; wins/losses {opf(H, 'pf_never')['wins']}/{opf(H, 'pf_never')['losses']}, p={pstr(opf(H, 'pf_never')['p'])}",
          lambda G, H: ("value changed", "") if all(H['runs_ours'][d] > H['runs_pfn'][d] for d in H['runs_ours'] if d in H['runs_pfn']) else ("does not hold", "not ahead on every draw"), after)
    claim("Rewrite", "Parser-then-unforced-schema replay attains $0.712$", "Parser-then-unforced-schema replay attains 0.712, matching AgentRT (0.713) via higher tool-positive recall (0.911 vs 0.811) offset by lower tool-negative accuracy (0.626 vs 0.671)",
          "0.712 vs 0.713; 0.911 vs 0.811; 0.626 vs 0.671", "H", [("H", ["ours", "pf_unforced"])], "December uses measured parser+unforced",
          lambda G, H: f"{accs(H, 'pf_unforced')} vs {accs(H, 'ours')}; {accs(H, 'pf_unforced', 'pos')} vs {accs(H, 'ours', 'pos')}; {accs(H, 'pf_unforced', 'neg')} vs {accs(H, 'ours', 'neg')}",
          lambda G, H: f"AgentRT minus it {dci(opf(H, 'pf_unforced'))}, p={pstr(opf(H, 'pf_unforced')['p'])}",
          lambda G, H: ("value changed", "direction unchanged") if opf(H, 'pf_unforced')['lo'] < 0 < opf(H, 'pf_unforced')['hi'] and acc(H, 'pf_unforced', 'pos')[0] > acc(H, 'ours', 'pos')[0] and acc(H, 'pf_unforced', 'neg')[0] < acc(H, 'ours', 'neg')[0] else ("does not hold", ""), after)
    claim("Rewrite", "Measured on a second GB10 unit ($5\\%$--$9\\%$ lower GPU power", "tab:paraphrase caption: measured on a second GB10 unit (5%–9% lower GPU power)",
          "5–9%", "G+H", [("G", ["never"]), ("H", ["never"])], "in September this was the power ratio of the same configuration on two boards. In December no configuration was run on two boards; for reference, the power ratio of never-expose under both wordings is given here (the 60 exact-computation requests differ in wording between the two)",
          lambda G, H: "reference: " + ", ".join(f"draw {d}: {100 * (1 - H['W'].energy('never', d)['avg_power_w'] / G['W'].energy('never', d)['avg_power_w']):.1f}%" for d in H['W'].draws('never') if d in G['W'].draws('never')),
          None, lambda G, H: ("cannot recompute", "missing: runs of the same configuration on two boards"), after)
    claim("Rewrite", "\\label{tab:paraphrase}", "tab:paraphrase rows (all cells)", "see table", "H", [("H", BASE_KEYS + ["ours", "noroute"] + PF_KEYS)], "make_r1_tables.py --wording held-out",
          lambda G, H: "see make_r1_tables.py output", None, lambda G, H: ("value changed", "the 'on model-written rewrites' row: cannot recompute; the bottom two rows are now measured"))
    # ---------------- Conclusion ----------------
    after = "\\section{Conclusion}"
    claim("Conclusion", "costing $18.1$ percentage points on tool-negative reasoning requests", "costing 18.1 percentage points on tool-negative reasoning requests under Qwen2.5-7B",
          "18.1 (always-expose)", "G", [("G", ["always", "never"])], "always-expose minus never-expose, Math500, paired; the matched-instruction control is also given",
          lambda G, H: f"{-pen(G, 'always')['diff']:.1f}; matched-instruction control {-G['res']['neutral']['visible_minus_hidden']['math500']['diff']:.1f}", None, lambda G, H: ("value changed", ""), after)
    claim("Conclusion", "reaches $99\\%$ of the exposure-only ceiling at $44\\%$ lower GPU energy", "AgentRT reaches 99% of the exposure-only ceiling at 44% lower GPU energy per solved task than the strongest baseline",
          "99%; 44%", "G", [("G", ["never", "ours"] + BASE_KEYS)], "mean of the ceiling percentages; saving versus the strongest parser-free baseline (both algorithms)",
          lambda G, H: f"{st.mean(x for _, x in ceil_list(G, 'ours_pct')):.1f}%; ratio of means {G['savings'][G['strongest_base']]['mean_of_draws']:.1f}%, ratio of totals {G['savings'][G['strongest_base']]['pooled']:.1f}%",
          None, lambda G, H: ("value changed", ""), after)
    claim("Conclusion", "retains both leads on paraphrased prompts", "retains both leads on paraphrased prompts and 7B-class models", "on held-out, leads the strongest baseline in both accuracy and energy",
          "H", [("H", ["ours"] + BASE_KEYS)], "held-out: AgentRT minus the strongest parser-free baseline (paired); J/solved comparison",
          lambda G, H: f"vs {NAMES[H['strongest_base']]} {dci(om(H, H['strongest_base']))}; J {jstr(H, 'ours')} vs {jstr(H, H['strongest_base'])}", None,
          lambda G, H: ("consistent", "") if om(H, H['strongest_base'])['lo'] > 0 and jmean(H, 'ours') < jmean(H, H['strongest_base']) else ("does not hold", ""), after)
    claim("Conclusion", "Replay with the frozen parser ahead of never-expose matches", "Replay with the frozen parser ahead of never-expose matches AgentRT on the primary mixed workload",
          "replay 0.772 = 0.772", "G", [("G", ["ours", "pf_never"])], "measured parser+never vs AgentRT",
          lambda G, H: f"measured {accs(G, 'pf_never')} vs {accs(G, 'ours')}; {dci(opf(G, 'pf_never'))}", None,
          lambda G, H: ("consistent", "still tied, evidence is now measured") if opf(G, 'pf_never')['lo'] < 0 < opf(G, 'pf_never')['hi'] else ("does not hold", ""), after)
    # ---------------- outside the requested sections, same runs ----------------
    after = "\\paragraph{Baselines.}"
    claim("Appendix: experimental setup", "Unforced schema decoding outperforms its forced counterpart ($0.662$ vs.\\ $0.622$ with half as many tool calls)",
          "Unforced schema decoding outperforms its forced counterpart (0.662 vs 0.622 with half as many tool calls) and represents the strongest baseline",
          "0.662 vs 0.622; about half the calls", "G", [("G", ["unforced", "forced"])], "accuracy of the two rows; model tool calls per request",
          lambda G, H: f"{accs(G, 'unforced')} vs {accs(G, 'forced')}; calls {row(G, 'unforced')['tool_calls_per_request']:.2f} vs {row(G, 'forced')['tool_calls_per_request']:.2f}", None,
          lambda G, H: ("value changed", ""), after)
    claim("Appendix: experimental setup", "per-request agreement with ReAct reaches $92\\%$", "per-request agreement with ReAct reaches 92% for PruneTIR and for the confidence gate versus 83% for self-routing and 79% for Self-Debugging",
          "92 / 92 / 83 / 79%", "G", [("G", ["react", "prunetir", "confgate", "selfroute", "selfdebug"])], "share of requests with the same correct/incorrect outcome in the same draw, pooled over five draws",
          lambda G, H: " / ".join(f"{G['agreement'][k]['pct']:.1f}%" for k in ('prunetir', 'confgate', 'selfroute', 'selfdebug')), None, lambda G, H: ("value changed", ""), after)
    claim("Appendix: experimental setup", "on $3$ to $10$ of the $200$ requests of a draw for never-expose", "the outcome changes on 3 to 10 of the 200 requests of a draw for never-expose, on 12 to 25 for the unforced schema, and on 3 to 7 for AgentRT, and mean accuracy over three draws moves by at most 1.2 points",
          "3–10; 12–25; 3–7; ≤1.2 points (December vs September)", "G+H", [("G", ["never", "unforced", "ours"])], "December, same board run twice (see section j), range over both wordings combined",
          lambda G, H: "; ".join(f"{NAMES[k]} " + rng([i['flips'] for D_ in (G, H) for i in D_['res']['repeat'].get(k, {}).get('draws', []) if 'flips' in i]) for k in ('never', 'unforced', 'ours'))
          + "; largest mean change " + f"{max(abs(D_['res']['repeat'][k]['mean_change_points']) for D_ in (G, H) for k in D_['res']['repeat'] if D_['res']['repeat'][k]['mean_change_points'] is not None):.2f} points",
          None, lambda G, H: ("value changed", "the manuscript numbers are now a December vs September comparison; the comparison between the two December runs is in section j"), after)


COVERAGE = {}
WL_HITS = {}


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
WZ = {"generator": "generator wording (e2_mixed)", "held-out": "held-out wording (e2p_mixed)"}


def sec_status(G, H):
    L = ["## 0. Data status", ""]
    for D in (G, H):
        miss = D["res"]["missing"]
        L.append(f"- {WZ[D['wording']]}: planned runs missing in make_r1_tables.py: {len(miss)}. " + (
            "missing rows: " + "; ".join(f"{NAMES.get(r, r)} draw {','.join(sorted(d for rr, d in [(m['row'], m['draw']) for m in miss] if rr == r))} ({', '.join(sorted({m['prefix'] for m in miss if m['row'] == r}))})"
                                   for r in sorted({m['row'] for m in miss}, key=lambda x: ALL_ROWS.index(x) if x in ALL_ROWS else 99)) if miss else ""))
    L += ["- 'pending' means the required runs are not yet on this machine. Every incomplete cell states which draws were used. Once the data is complete, rerun this script.", ""]
    return L


def sec_quadrants(G, H):
    L = ["## a. Per-request quadrants of never-expose vs always-expose and ReAct", "",
         "Δ = exposure-arm correctness − never-expose correctness; γ = model inference seconds of the exposure arm − that of never-expose (per-request log time_stats.summary.total_llm_inference_seconds, "
         "partial_summary when there is no summary). The manuscript table tab:quadrants uses ReAct vs never-expose on draw 1; always-expose is given separately here as requested."
         "The September definition has been reproduced on the September runs (3|33, 54|90, 8|12; 68/66/52%; 3/36, 4/44, 3/39; 109/119, median 36 s).", ""]
    for D in (G, H):
        for ex in ("always", "react"):
            q = D[f"quad_{ex}"]
            L.append(f"### {WZ[D['wording']]}, {NAMES[ex]} vs never-expose, {drawtag(D, 'never', ex)}")
            L.append("")
            if not q["pooled"]:
                L += ["pending.", ""]
                continue
            rows = []
            for s, nm in (("math500", "Math500"), ("exact", "exact-computation"), ("all", "All")):
                o = q["pooled"][s]["outcomes"]
                rows.append([nm, o["both_right"], o["only_never"], o["only_exposed"], o["both_wrong"], sum(o.values())])
            L += md_table(["Subset", "Both correct", "Only never correct (Δ=−1)", f"Only {NAMES[ex]} correct (Δ=+1)", "Both wrong", "Requests"], rows) + [""]
            rows = []
            for dv, nm in ((1, "Δ=+1 (rescued)"), (0, "Δ=0"), (-1, "Δ=−1 (broken)")):
                r = [nm]
                for s in ("math500", "exact", "all"):
                    t = q["pooled"][s]["table"]
                    r += [t[f"{dv:+d}|g>0"], t[f"{dv:+d}|g<=0"]]
                rows.append(r)
            L += md_table(["Total over five draws", "Math500 γ>0", "Math500 γ≤0", "exact-computation γ>0", "exact-computation γ≤0", "All γ>0", "All γ≤0"], rows) + [""]
            rows = []
            for d, v in q["per_draw"].items():
                t = v["table"]
                rows.append([d, f"{t['+1|g>0']}|{t['+1|g<=0']}", f"{t['+0|g>0']}|{t['+0|g<=0']}", f"{t['-1|g>0']}|{t['-1|g<=0']}",
                             f"{v['cheaper']}/{v['n']} ({100 * v['cheaper'] / v['n']:.1f}%)", f"{v['rescued_costlier']}/{v['rescued']}", v["partial_time_records"]])
            L += md_table(["draw", "rescued γ>0|γ≤0", "unchanged", "broken", "requests with γ≤0", "costlier among rescued", "records timed with partial"], rows)
            L += ["", f"rescued in total {q['rescued_total']} requests, of which γ≤0 {q['rescued_cheaper']} requests; median −γ over all rescued requests {q['median_saving_all_rescued_s']:.1f} s, "
                  f"γ≤0 only: {q['median_saving_cheaper_rescued_s']:.1f} s.", ""]
    L += ["Ratio of Observation 1 (ReAct; share of never-wrong requests that were rescued):", ""]
    for D in (G, H):
        L.append(f"- {WZ[D['wording']]}: " + ("; ".join(f"draw {d} {v['rescued']}/{v['necessary']} = {v['ratio']:.3f}" for d, v in D["necessity"].items()) or "pending"))
    return L + [""]


def sec_ceiling(G, H):
    L = ["## b. Ceiling of exposure-only selection (Observation prop:ceiling)", "",
         "Definition follows manuscript lines 222–232: fix one exposure arm p1; S0 = number solved by never-expose, R = number of requests never gets wrong and this arm gets right, K = number of requests never gets right and this arm gets wrong, ceiling = (S0+R)/n; "
         "Section main takes the largest ceiling among the nine exposure baselines. AgentRT percentage = AgentRT solved count ÷ largest (S0+R) of that draw. The 'strongest baseline' follows analyze_admission_ceiling.py: "
         "the one of the nine exposure baselines of that draw with the most solved, divided by the same largest ceiling.", ""]
    for D in (G, H):
        c = D["ceiling"]
        L += [f"### {WZ[D['wording']]}", ""]
        hdr = ["Baseline"] + [f"draw {d} S0 / R / K / ceiling" for d in c["per_draw"]]
        rows = []
        for k in c["arms"]:
            r = [NAMES[k]]
            for d, v in c["per_draw"].items():
                r.append("pending" if not v else f"{v['arms'][k]['S0']} / {v['arms'][k]['R']} / {v['arms'][k]['K']} / {v['arms'][k]['ceiling']:.3f}")
            rows.append(r)
        L += md_table(hdr, rows) + [""]
        rows = []
        for d, v in c["per_draw"].items():
            if not v:
                rows.append([d, "pending", "", "", "", ""])
                continue
            rows.append([d, "/".join(NAMES[k] for k in v["best_ceiling_ties"]) + f" {v['ceiling_max']:.3f}", f"{v['ours_solved']}/{v['n']}",
                         f"{v['ours_pct']:.1f}%", "/".join(NAMES[k] for k in v["strongest_ties"]) + f" {v['arms'][v['strongest_exposing']]['acc_solved']}", f"{v['strongest_pct']:.1f}%"])
        L += md_table(["draw", "Baseline with largest ceiling", "AgentRT solved", "AgentRT / ceiling", "Strongest exposure baseline (solved)", "Strongest baseline / ceiling"], rows)
        ok = [v for v in c["per_draw"].values() if v]
        if ok:
            L += ["", f"AgentRT share of ceiling {min(v['ours_pct'] for v in ok):.1f}%–{max(v['ours_pct'] for v in ok):.1f}%, mean {st.mean(v['ours_pct'] for v in ok):.1f}%; "
                  f"strongest baseline {min(v['strongest_pct'] for v in ok):.1f}%–{max(v['strongest_pct'] for v in ok):.1f}%, mean {st.mean(v['strongest_pct'] for v in ok):.1f}%"
                  + ("" if len(ok) == len(c['per_draw']) else f" (only {len(ok)} draws)") + "."]
        L.append("")
    return L


def sec_neutral(G, H):
    L = ["## c. Instruction-matched control (neutral prompt, tools shown vs tools hidden)", ""]
    for D in (G, H):
        n_ = D["res"]["neutral"]
        L += [f"### {WZ[D['wording']]}, {drawtag(D, 'neutral_hidden', 'neutral_visible')}", ""]
        if not n_["draws"]:
            L += ["No draw has both arms complete.", ""]
            continue
        rows = []
        for k in ("neutral_hidden", "neutral_visible"):
            rows.append([NAMES[k], cnt(D, k, "neg"), cnt(D, k, "pos"), cnt(D, k)])
        L += md_table(["Arm", "Math500", "exact-computation", "All"], rows) + [""]
        rows = []
        for s, nm in (("math500", "Math500"), ("exact", "exact-computation"), ("all", "All")):
            r = n_["visible_minus_hidden"][s]
            rows.append([nm, dci(r), f"{r['num']:+d}/{r['n']}", f"{r['wins']}/{r['losses']}", pstr(r["p"]), r["unique"]])
        L += md_table(["Visible minus hidden", "difference [95% CI]", "net", "wins/losses (first occurrence)", "p", "distinct requests"], rows) + [""]
        if D["hidden_minus_never"]:
            r = D["hidden_minus_never"]["math500"]
            L += [f"Hidden arm minus never-expose, Math500: {dci(r)}, {r['num']:+d}/{r['n']}, wins/losses {r['wins']}/{r['losses']}, p={pstr(r['p'])} (draw {','.join(r['draws'])}).", ""]
        for nm, b in (("five draws" if len(n_["draws"]) == 5 else "all available draws", D["neutral_beh"]), ("draws 1–3 only (the manuscript numbers)", D["neutral_beh_123"])):
            if not b:
                continue
            L += [f"Behavior of the visible arm on Math500, {nm} (draw {','.join(b['draws'])}):", ""]
            rows = []
            for c, cn in (("parsed_call", "call issued, engine parsed it"), ("unparsed_call", "wrote <tool_call>, not parsed into a call by the engine"),
                          ("no_call_boxed", "no call, has a boxed answer"), ("no_call_code_block", "no call, no boxed answer, code block in the message text"),
                          ("no_call_no_answer", "no call and no boxed answer")):
                rows.append([cn, b["classes"].get(c, 0), b["visible_right"].get(c, 0), b["hidden_right"].get(c, 0)])
            rows.append(["Total", sum(b["classes"].values()), sum(b["visible_right"].values()), sum(b["hidden_right"].values())])
            L += md_table(["Class", "Requests", "Visible arm solved", "Hidden arm solved"], rows) + [""]
            cz = b["unparsed_causes"]
            L += [f"Not parsed as a call: {b['classes'].get('unparsed_call', 0)} requests, split by the first <tool_call> block: the `\"code\"` value is a single-quoted Python string in {cz.get('single_quoted', 0)} requests; "
                  f"double-quoted but the whole block is not valid JSON (unescaped newline or quote in the string) {cz.get('double_quoted_invalid_json', 0)} requests; others "
                  + (", ".join(f"{k} {v} requests ({'; '.join(b['cause_examples'].get(k, []))})" for k, v in cz.items() if k not in ('single_quoted', 'double_quoted_invalid_json')) or "0 requests") + ".", ""]
    L += ["Classification rules: any assistant message with tool_calls → parsed; otherwise message text contains `<tool_call>` → not parsed; otherwise message text contains `\\boxed` → has answer; otherwise contains ``` → code block; otherwise → no answer."
          "The only difference from the 19:52 entry of the main analysis (204 / 133 / 268 / 94 + 1) is that 1 request: the main analysis script checks ```python before \\boxed, and that request's message text contains both a python code block and a boxed answer, "
          "the main analysis counts it as 'code block', here it is counted as 'has boxed answer'. Both arms solved this request, so visible solved goes 186→187 and hidden solved 172→173; all other cells are identical.", ""]
    return L


def sec_perdraw(G, H):
    L = ["## d. Per-draw check", ""]
    for D in (G, H):
        L += [f"### {WZ[D['wording']]}", "", "AgentRT against each comparison, every draw: solved count (AgentRT/other) and J/solved (AgentRT/other). ✗ means AgentRT is not ahead on that draw.", ""]
        rows = []
        for b in BASE_KEYS + PF_KEYS:
            pdx = D["perdraw_ours"].get(b)
            if not pdx or not pdx["rows"]:
                rows.append([NAMES[b], "pending", "", "", ""])
                continue
            cells = []
            for r in pdx["rows"]:
                a = f"{r['a_solved']}/{r['b_solved']}" + ("" if r["acc_lead"] else "✗")
                j = (f"{r['a_j']:.1f}/{r['b_j']:.1f}" if r["a_j"] is not None and r["b_j"] is not None else "energy pending") + ("" if r["j_lead"] else "✗")
                cells.append(f"d{r['draw']} {a}; {j}")
            at, jt = pdx["acc_paired_t"], pdx["j_paired_t"]
            rows.append([NAMES[b], "<br>".join(cells), f"{at[0]:+.1f}±{at[1]:.1f}" + (" excludes 0" if pdx['acc_t_excludes0'] else " includes 0") if at else "",
                         f"{jt[0]:+.1f}±{jt[1]:.1f}" + (" excludes 0" if pdx['j_t_excludes0'] else " includes 0") if jt else "", ",".join(pdx["draws"])])
        L += md_table(["Comparison", "each draw", "accuracy difference (points) paired t", "J/solved difference paired t", "draw"], rows) + [""]
        L += ["The without runtime routing row minus each baseline (claim at manuscript line 401): ", ""]
        rows = []
        for b in BASE_KEYS:
            pdx = D["perdraw_noroute"].get(b)
            bt = D["noroute_minus_baseline_boot"].get(b)
            if not pdx or not pdx["rows"]:
                rows.append([NAMES[b], "pending", "", "", ""])
                continue
            at = pdx["acc_paired_t"]
            rows.append([NAMES[b], f"{at[0]:+.1f}±{at[1]:.1f}" + (" excludes 0" if pdx['acc_t_excludes0'] else " includes 0"),
                         f"{dci(bt)}, p={pstr(bt['p'])}" if bt else "", "lower on every draw" if pdx["j_lead_all"] else "not lower on some draws: " + ",".join(r["draw"] for r in pdx["rows"] if not r["j_lead"]),
                         ",".join(pdx["draws"])])
        L += md_table(["Baseline", "accuracy difference paired t (points)", "cluster bootstrap (points)", "J/solved", "draw"], rows) + [""]
        L += ["Runtime takeover and gate exposure, AgentRT runs, per draw: ", ""]
        rows = []
        for d, v in D["routing"].items():
            pf = "; ".join(f"{NAMES[k]} {x['takeover']}{'' if x['same_takeover_set'] else ' (different set)'}" for k, x in v["pf"].items())
            rows.append([d, v["takeover_exact"], v["takeover_math500"], f"{v['takeover_ok_exact'] + v['takeover_ok_math500']}/{v['takeover_exact'] + v['takeover_math500']}",
                         v["exposed_math500"], v["exposed_exact"], v["withheld_math500"], v["withheld_exact"], pf or "—"])
        L += md_table(["draw", "takeover: exact-computation", "takeover: Math500", "takeover solved", "gate exposed: Math500", "gate exposed: exact-computation", "not exposed: Math500", "not exposed: exact-computation", "takeover count of parser-first arms"], rows) + [""]
        mt = [(d, q) for d, v in D["routing"].items() for q in v["math500_takeover_requests"]]
        if mt:
            L += ["Math500 requests taken over: " + "; ".join(f"draw {d}: {q}" for d, q in mt), ""]
        ho = D["held_out_admission"]
        if any(v["left"] for v in ho.values()):
            L += ["Exact-computation requests left to admission: " + "; ".join(f"draw {d}: left {v['left']}, gate exposed {v['exposed']}, solved {v['left_solved']}" for d, v in ho.items()), ""]
        L += ["parser+never: measured solved count and replay (AgentRT where it takes over, the never-expose run elsewhere): "
              + "; ".join(f"draw {d}: AgentRT {D['runs_ours'][d]}, measured {D['runs_pfn'].get(d, 'pending')}, replay {D['replay']['never'].get(d, 'pending')}" for d in D["runs_ours"]), ""]
    return L


def sec_tokens(G, H):
    L = ["## e. Tokens, cap hits and power", "",
         "Definition follows `scripts/analyze_decode_cost.py` (the September 534/32%, 398/17.5%, 327/13% are the average of its three outputs on draws 1–3, reproduced): "
         "for each request, the content of all assistant messages is encoded with the Qwen2.5-7B tokenizer (no special tokens) and summed; requests answered directly by the runtime (timeline has agentrt_direct_final_answer) count as 0 tokens and are not counted as cap hits; "
         "cap hit = at least one turn with ≥ 760 tokens (768 − 8). For each draw the mean and the cap-hit share are computed, then averaged over draws. Arguments in the tool_calls field are not counted.", ""]
    for D in (G, H):
        L += [f"### {WZ[D['wording']]}", ""]
        rows = []
        for k, v in D["tokens"].items():
            per = "; ".join(f"d{d} {x['mean_tokens']:.0f}/{x['cap_hits']}" for d, x in v["per_draw"].items())
            rows.append([NAMES[k], f"{v['mean_tokens']:.1f}" if v["mean_tokens"] is not None else "pending",
                         f"{v['mean_cap_pct']:.1f}%" if v["mean_cap_pct"] is not None else "pending", f"{v['pooled_cap'][0]}/{v['pooled_cap'][1]}", per])
        L += md_table(["Policy", "mean generated tokens", "cap-hit share (average over draws)", "total cap hits", "per draw: mean/cap-hit requests"], rows) + [""]
        p = D["pte"]
        if p.get("never", {}).get("mean") and p.get("selfdebug", {}).get("mean"):
            L += [f"PTE (pte column of the samples CSV, per-request mean, then averaged over draws): never {p['never']['mean']:.1f}, self-debug {p['selfdebug']['mean']:.1f}, "
                  f"AgentRT {p['ours']['mean']:.1f}; self-debug / never = {p['selfdebug']['mean'] / p['never']['mean']:.2f}.", ""]
        for nm, pw in (("main table 12 rows (ten baselines, AgentRT, without runtime routing)", D["power_table"]), ("all December 7B runs of this wording (also including parser-first and the neutral control)", D["power_all"])):
            if not pw:
                continue
            L.append(f"- average power, {nm}: {pw['runs']} runs, {pw['min'][0]:.1f}–{pw['max'][0]:.1f} W (lowest {NAMES[pw['min'][1]]} draw {pw['min'][2]}, highest {NAMES[pw['max'][1]]} draw {pw['max'][2]}); "
                     "within each draw: " + "; ".join(f"d{d} {a:.1f}–{b:.1f} W (spread {c:.1f}%)" for d, (a, b, c) in pw["per_draw"].items())
                     + f"; average by policy: {NAMES[pw['policy_mean_min'][0]]} {pw['policy_mean_min'][1]:.1f} to {NAMES[pw['policy_mean_max'][0]]} {pw['policy_mean_max'][1]:.1f} W.")
        L.append("")
    L += ["The September 45.7–52.0 W comes from all variants in the e2-7b energy file at audit time; 52.0 W is the template-routing AgentRT that is not in the main table (e2-7b, draw 3); counting main-table rows only, September is 45.7–49.2 W.", ""]
    return L


def sec_conf(G, H):
    L = ["## f. Direct answers accepted by the confidence gate", "", "Count of `accept_direct` in the `baseline_confidence_gate` events in the confidence-gate run timelines.", ""]
    for D in (G, H):
        c = D["confgate"]
        L.append(f"- {WZ[D['wording']]}: " + ("; ".join(f"draw {d} {v['accepted']}/{v['n']} (events {v['gate_events']})" for d, v in c.items()) or "pending")
                 + (f"; total {sum(v['accepted'] for v in c.values())}/{sum(v['n'] for v in c.values())}" if c else ""))
    return L + ["", "Generator draw 5 has 1 request without this event (199/200).", ""] if any(v["gate_events"] != v["n"] for v in G["confgate"].values()) else L + [""]


def sec_paired(G, H):
    L = ["## g. Paired tests: AgentRT minus each row of the table", "",
         "From analyse_december in make_r1_tables.py (same function, same runs). Cluster bootstrap over distinct requests, 10000 resamples, seed 0; p is the exact McNemar test on the first-occurring pair of each distinct request; "
         "The Holm family is the ten baselines, corrected within each subset separately. The without runtime routing row and the four parser-first rows are not in the family; only the raw p is given.", ""]
    for D in (G, H):
        t = D["res"]["tests"]
        L += [f"### {WZ[D['wording']]}", ""]
        for sub, nm in (("all", "All requests"), ("math500", "Math500"), ("exact", "exact-computation")):
            rows = []
            for b in BASE_KEYS + ["noroute"]:
                r = t["ours_minus_baseline"][sub].get(b)
                if not r:
                    rows.append([NAMES[b], "pending", "", "", "", "", ""])
                    continue
                rows.append([NAMES[b], dci(r), f"{r['num']:+d}/{r['n']}", f"{r['wins']}/{r['losses']}", pstr(r["p"]),
                             pstr(r["holm_p"]) if r.get("holm_p") is not None else "not in family", ",".join(r["draws"])])
            for b in PF_KEYS:
                r = t["ours_minus_pf"][sub].get(b)
                if not r:
                    rows.append([NAMES[b], "pending", "", "", "", "", ""])
                    continue
                rows.append([NAMES[b], dci(r), f"{r['num']:+d}/{r['n']}", f"{r['wins']}/{r['losses']}", pstr(r["p"]), "not in family", ",".join(r["draws"])])
            L += [f"AgentRT minus, {nm}: ", ""] + md_table(["Comparison", "difference [95% CI]", "net", "wins/losses", "raw p", "Holm p (ten baselines)", "draw"], rows) + [""]
        rows = []
        for b, r in t["pf_penalty_math500"].items():
            rows.append([NAMES[b], dci(r), f"{r['num']:+d}/{r['n']}", f"{r['wins']}/{r['losses']}", pstr(r["p"]), pstr(r["holm_p"]), ",".join(r["draws"])])
        L += ["Parser-first exposure arms minus parser+never, Math500: ", ""] + md_table(["Arm", "difference [95% CI]", "net", "wins/losses", "raw p", "Holm p (within three arms)", "draw"], rows) + [""]
        rows = []
        for b, r in t["exposure_penalty_math500"].items():
            rows.append([NAMES[b], dci(r), f"{r['num']:+d}/{r['n']}", f"{r['wins']}/{r['losses']}", pstr(r["p"]),
                         pstr(r["holm_p"]) if r.get("holm_p") is not None else "not in family", ",".join(r["draws"])])
        L += ["Appendix: each row minus never-expose, Math500 (exposure cost; the Holm family is the nine exposure baselines): ", ""] + md_table(["Row", "difference [95% CI]", "net", "wins/losses", "raw p", "Holm p", "draw"], rows) + [""]
    return L


def sec_energy(G, H):
    L = ["## h. Energy per solved task", "",
         "Energy of each run comes from `results/policy_variants/<prefix>-s<draw>_hardware_energy_n200.csv`. 'mean' = average of the per-draw J/solved (the algorithm used in the manuscript table); ± is the t half-width; "
         "'total' = total joules over five draws ÷ total solved count.", ""]
    for D in (G, H):
        E = D["energy"]
        L += [f"### {WZ[D['wording']]}", ""]
        rows = []
        for k in ALL_ROWS:
            if k not in E:
                continue
            v = E[k]
            per = "; ".join(f"d{d} {x['j_per_solved']:.1f}" if x["j_per_solved"] is not None else f"d{d} pending" for d, x in v["per_draw"].items())
            m = v["mean_j_per_solved"]
            rows.append([NAMES[k], per or "pending", f"{m[0]:.1f}±{m[1]:.1f}" if m else "pending",
                         f"{v['pooled_j_per_solved']:.1f} ({v['total_j']:.0f} J / {v['total_solved']})" if v["pooled_j_per_solved"] else "pending",
                         "complete" if v["complete"] else "incomplete"])
        L += md_table(["Row", "J/solved per draw", "mean", "total", "five draws"], rows) + [""]
        rows = []
        sb = D["strongest_base"]
        for b in [sb] + PF_KEYS + [x for x in BASE_KEYS if x != sb]:
            s = D["savings"].get(b)
            if not s:
                rows.append([NAMES[b], "pending", "", ""])
                continue
            rows.append([NAMES[b] + (" (strongest parser-free baseline)" if b == sb else ""), f"{s['mean_of_draws']:.1f}% ({s['a_mean']:.1f} vs {s['b_mean']:.1f})",
                         f"{s['pooled']:.1f}% ({s['a_pooled']:.1f} vs {s['b_pooled']:.1f})", "complete" if s["complete"] else "incomplete"])
        L += ["AgentRT relative saving = 1 − AgentRT ÷ other: ", ""] + md_table(["Other", "By per-draw mean", "By total", "Data"], rows) + [""]
    return L


def sec_attr(G, H):
    L = ["## i. Attribution (layout of table A2, measured arms only)", "", "From attribution in make_r1_tables.py. The increment of each row is this row minus the previous row, paired per request, draws pooled.", ""]
    for D in (G, H):
        a = D["res"]["attribution"]
        L += [f"### {WZ[D['wording']]}", ""]
        if not a["draws"]:
            L += ["The runs on the chain are incomplete, pending.", ""]
            continue
        L.append(f"draw {','.join(a['draws'])} pooled.")
        rows = []
        chain = a["chain"]
        for i, k in enumerate(chain):
            cells = []
            for sub in ("math500", "exact", "all"):
                kk, nn = a["acc"][k][sub]
                c = f"{100 * kk / nn:.2f}%, {kk}/{nn}"
                if i:
                    r = a["incr"][k][sub]
                    c += f"<br>{r['num']:+d} requests, {dci(r)}, p={pstr(r['p'])}"
                cells.append(c)
            rows.append([{"never": "Never expose", "pf_never": "parser, then never-expose (measured)", "ours": "AgentRT"}.get(k, NAMES.get(k, k))] + cells)
            if k == "pf_never" and "noguards" not in chain:
                rows.append(["Add admission, without execution guards (r1-ablate-direct / edgepte-learned-gate)", "pending: phase T", "pending", "pending"])
        rows.append(["Total: AgentRT minus never-expose"] + [f"{a['total'][s]['num']:+d} requests, {dci(a['total'][s])}, p={pstr(a['total'][s]['p'])}" for s in ("math500", "exact", "all")])
        L += md_table(["Row", "Math500", "exact computation", "All"], rows) + [""]
        L.append("Note: when the row without execution guards is missing, the increment of the AgentRT row is AgentRT minus parser+never directly (admission and guards combined).")
        L.append("")
    return L


def sec_repeat(G, H):
    L = ["## j. Same configuration run twice on the same board (draws 1–3)", "", "From repeat in make_r1_tables.py. different = number of the 200 requests of the same draw whose correctness differs between the two runs.", ""]
    for D in (G, H):
        L += [f"### {WZ[D['wording']]}", ""]
        rows = []
        for k, v in D["res"]["repeat"].items():
            items = [i for i in v["draws"] if "flips" in i]
            per = "; ".join(f"d{i['draw']} {i['primary_solved']}→{i['repeat_solved']}, different {i['flips']} (Math500 {i['neg_flips']})" if "flips" in i
                           else f"d{i['draw']} missing ({i['primary_prefix']} {i['primary_status']}, {i['repeat_prefix']} {i['repeat_status']})" for i in v["draws"])
            if items:
                a, b = sum(i["primary_solved"] for i in items), sum(i["repeat_solved"] for i in items)
                rows.append([NAMES[k], f"{a}", f"{b}", f"{b - a:+d}", sum(i["flips"] for i in items), f"{len(items)}/{len(v['draws'])}", per,
                             f"`{v['draws'][0]['primary_prefix']}` / `{v['draws'][0]['repeat_prefix']}`"])
            else:
                rows.append([NAMES[k], "", "", "", "", f"0/{len(v['draws'])}", per, ""])
        L += md_table(["Configuration", "first run", "repeat", "net difference", "different requests", "draw complete", "per draw", "prefix"], rows) + [""]
    L += ["The comparison with the 19:52 entry of the experiment log is in the 'check' section at the end.", ""]
    return L


def sec_coverage():
    L = ["## k. Per-class parser coverage (tab:coverage)", "",
         "The September table was produced by `scripts/check_synth_paraphrase.py`: take the exact-computation plans of each draw of e2_mixed, render each under the generator wording, development templates and held-out templates, run the frozen parser and execute; a case counts as covered only if the answer is right. "
         "The same functions are used here, only with draws changed from 1–3 to 1–5. The draw 1–3 results are identical to the manuscript table cell by cell (762/1104 etc.) and serve as a regression check. The model-written column has rewrites only for draws 1–3 and cannot extend to five draws.", ""]
    names = [("modular_power", "Modular power"), ("binomial_prefix_sum", "Binomial prefix sum"), ("determinant", "Determinant"),
             ("matrix_product_entry", "Matrix product entry"), ("linear_recurrence", "Linear recurrence"), ("gcd", "Greatest common divisor"),
             ("fraction_sum", "Fraction sum"), ("modular_polynomial_sum", "Modular polynomial sum")]
    rows = []
    for k, nm in names:
        r = [nm]
        for b in ("generator", "dev", "heldout"):
            c3, c5 = COVERAGE["3"][b].get(k, {}), COVERAGE["5"][b].get(k, {})
            r.append(f"{c5.get('correct', 0)}/{c5.get('n', 0)} (3 draws: {c3.get('correct', 0)}/{c3.get('n', 0)})")
        rows.append(r)
    tot = ["exact computation, total"]
    for b in ("generator", "dev", "heldout"):
        f = lambda key, c: sum(v.get(key, 0) for v in COVERAGE[c][b].values())  # noqa: E731
        tot.append(f"{f('correct', '5')}/{f('n', '5')} ({f('correct', '3')}/{f('n', '3')}); wrong {f('wrong_kind', '5') + f('wrong_answer', '5')}; admitted {f('admitted', '5')}/{f('n', '5')}")
    rows.append(tot)
    L += md_table(["Class", "Generator (5 draws)", "Development", "Held-out"], rows) + [""]
    L += ["The file/log half is unrelated to the 7B mixed-workload runs and was not recomputed.", "",
          "Offline counts on the workload files (number of exact-computation requests of each draw that the frozen parser gets right; number of triggers on Math500): ", ""]
    for stem, nm in (("e2_mixed", "generator"), ("e2p_mixed", "held-out")):
        L.append(f"- {nm}: " + "; ".join(f"draw {d} exact-computation {v.get('synthetic_correct', 0)}/{v.get('synthetic', 0)}, Math500 triggers {v.get('math500_fires', 0)}" for d, v in WL_HITS[stem].items()))
    return L + [""]


def norm_label(lab):
    return re.sub(r"~\\citep\{[^}]*\}", "", lab).strip()


# Counts verified independently from the raw files (experiment log, 2026-12-03 19:52, generator wording)
LOG_1952 = {"never": (485, 467, 18), "always": (553, 360, 193), "react": (569, 409, 160), "fewshot": (640, 440, 200),
            "selfdebug": (644, 435, 209), "confgate": (582, 418, 164), "selfroute": (598, 469, 129), "forced": (615, 368, 247),
            "prunetir": (579, 419, 160), "unforced": (667, 439, 228), "ours": (767, 467, 300), "noroute": (626, 472, 154),
            "pf_never": (774, 474, 300), "pf_unforced": (736, 436, 300), "pf_react": (709, 409, 300), "pf_selfdebug": (746, 446, 300),
            "neutral_hidden": (468, 455, 13), "neutral_visible": (472, 352, 120)}
LOG_1952_REPEAT = {"never": (292, 295, 21), "fewshot": (381, 383, 40), "selfdebug": (384, 389, 53), "unforced": (404, 395, 51),
                   "ours": (461, 464, 13), "noroute": (377, 375, 22)}
LOG_1952_PAIRED = [("ours_minus_baseline", "all", "never", "+28.2 [+24.8, +31.7]"), ("ours_minus_baseline", "all", "unforced", "+10.0 [+6.7, +13.4]"),
                   ("ours_minus_baseline", "all", "selfdebug", "+12.3 [+8.9, +15.8]"), ("ours_minus_pf", "all", "pf_never", "-0.7 [-1.8, +0.4]"),
                   ("ours_minus_pf", "all", "pf_unforced", "+3.1 [+0.1, +6.2]"), ("ours_minus_pf", "all", "pf_react", "+5.8 [+2.9, +8.7]"),
                   ("ours_minus_pf", "all", "pf_selfdebug", "+2.1 [-0.7, +4.9]")]


def sec_check(G):
    L = ["## Check: against the 19:52 entry of the experiment log and against make_r1_tables.py", ""]
    bad = []
    for k, (a, n, p) in LOG_1952.items():
        r = G["res"]["rows"].get(k)
        got = (r["solved"], r["neg_solved"], r["pos_solved"]) if r else None
        if got != (a, n, p):
            bad.append(f"{NAMES[k]}: log {a}/{n}/{p}, here {got}")
    L.append(f"- Solved counts of the 18 rows (all/Math500/exact-computation): {len(LOG_1952) - len(bad)}/{len(LOG_1952)} same as the log. " + ("different: " + "; ".join(bad) if bad else ""))
    bad = []
    for k, (a, b, f) in LOG_1952_REPEAT.items():
        items = [i for i in G["res"]["repeat"].get(k, {}).get("draws", []) if "flips" in i]
        got = (sum(i["primary_solved"] for i in items), sum(i["repeat_solved"] for i in items), sum(i["flips"] for i in items))
        if got != (a, b, f):
            bad.append(f"{NAMES[k]}: log {a}/{b}/{f}, here {got}")
    L.append(f"- Repeat runs (first/repeat/different): {len(LOG_1952_REPEAT) - len(bad)}/{len(LOG_1952_REPEAT)} same as the log. " + ("different: " + "; ".join(bad) if bad else ""))
    bad = []
    for fam, sub, k, want in LOG_1952_PAIRED:
        r = G["res"]["tests"][fam][sub].get(k)
        got = dci(r).replace("-", "-") if r else None
        if got != want:
            bad.append(f"{NAMES[k]}: log {want}, here {got}")
    L.append(f"- Paired difference: {len(LOG_1952_PAIRED) - len(bad)}/{len(LOG_1952_PAIRED)} same as the log. " + ("different: " + "; ".join(bad) if bad else ""))
    nb = G.get("neutral_beh")
    if nb:
        L.append(f"- Behavior classes of the neutral control: here {nb['classes'].get('parsed_call')} / {nb['classes'].get('unparsed_call')} / {nb['classes'].get('no_call_boxed')} / "
                 f"{nb['classes'].get('no_call_no_answer')}, log 204 / 133 / 268 / 94 + 1 code-block request; see the end of section c for the reason for the difference.")
    L.append("- All main-table rows, paired tests, attribution and repeat runs are taken directly from analyse_december in make_r1_tables.py, so they cannot be inconsistent with its output; this script only computes the quantities it does not have.")
    return L + [""]


def sec_tables(G, H):
    L = ["## Table cells: main table and changed-wording table (September → December)", "", "December cells are identical to the output of make_r1_tables.py (same function). '—' marks replay rows of the September table that have no energy.", ""]
    sub = {"generator": "tab:main", "held-out": "tab:paraphrase"}
    for D in (G, H):
        try:
            sept = M.submitted_cells(sub[D["wording"]])
        except Exception:  # noqa: BLE001
            sept = {}
        cur = {}
        try:
            tex = open(TEX, encoding="utf-8").read()
            i = tex.index("\\label{%s}" % sub[D["wording"]])
            body = tex[i:tex.index("\\end{tabular}", i)]
            for line in body.splitlines():
                line = line.strip()
                if "&" in line and not line.startswith("Policy"):
                    parts = [c.strip() for c in line.rstrip("\\").strip().rstrip("\\").split("&")]
                    cur[parts[0]] = parts[1:]
        except (ValueError, OSError):
            pass
        L += [f"### {sub[D['wording']]}, {WZ[D['wording']]} (from line {find_line(chr(92) + 'label{' + sub[D['wording']] + '}')})", ""]
        rows = []
        label_map = {norm_label(D["W"].plan[k]["label"]): k for k in D["W"].plan}
        replay_map = {"Frozen parser, then never-expose": "pf_never", "Frozen parser, then unforced schema": "pf_unforced"}
        for lab, cells in cur.items():
            k = label_map.get(norm_label(lab)) or replay_map.get(lab)
            if k and k in D["res"]["rows"]:
                s = D["res"]["rows"][k]
                dec = [x.strip("$").replace("\\pm", "±") for x in M.latex_cells(s)]
                tag = "" if D["res"]["complete"].get(k) else f"incomplete (draw {','.join(s['draws'])})"
            else:
                dec, tag = ["cannot recompute"] * 4 if "model-written" in lab else ["pending"] * 4, ("no such run in December" if "model-written" in lab else "pending")
            rows.append([lab.replace("~\\citep{", " [").replace("}", "]").replace("\\textsc{AgentRT]", "AgentRT").replace("\\quad ", "  "),
                         " / ".join(c.strip("$").replace("\\pm", "±") for c in cells), " / ".join(dec), tag])
        for k in ("pf_react", "pf_selfdebug"):
            if k in D["res"]["rows"]:
                s = D["res"]["rows"][k]
                rows.append([D["W"].plan[k]["label"] + " (this row is not in the manuscript)", "—", " / ".join(x.strip("$").replace("\\pm", "±") for x in M.latex_cells(s)),
                             "" if D["res"]["complete"].get(k) else "incomplete"])
        L += md_table(["Row", "Manuscript (accuracy / J/solved / No tool / Tool)", "December, five draws", "Note"], rows) + [""]
    return L


def sec_claims(claims):
    L = ["## 1. Numbers per sentence", "",
         "The 'verdict' column: consistent = unchanged at the precision written in the manuscript; value changed = the number changed but the direction and comparison of the sentence are unchanged; weakened = the direction remains but the comparison is weaker; does not hold = the sentence is wrong according to the December data; "
         "pending = the required runs have not arrived; cannot recompute = there is no corresponding run in December; not data-dependent = unrelated to the 7B mixed-workload runs. Line numbers refer to the current main.tex.", ""]
    secs = []
    for c in claims:
        if c["sec"] not in secs:
            secs.append(c["sec"])
    n = 0
    for s in secs:
        L += [f"### {s}", ""]
        rows = []
        for c in claims:
            if c["sec"] != s:
                continue
            n += 1
            rows.append([n, c["line"] or "?", c["quote"].replace("|", "\\|"), c["sept"], c["dec"].replace("|", "\\|"), (c["counts"] or "").replace("|", "\\|"),
                         c["wording"], c["how"].replace("|", "\\|"), f"**{c['tag']}**" if c["tag"] in ("does not hold", "weakened", "direction changed") else c["tag"], (c["note"] or "").replace("|", "\\|")])
        L += md_table(["#", "Line", "Sentence", "Manuscript value", "December, five draws", "Raw counts", "Wording", "How computed", "Verdict", "Note"], rows) + [""]
    return L


def sec_contradict(claims):
    L = ["## 2. Claims overturned or weakened by the December data", ""]
    bad = [c for c in claims if c["tag"] in ("does not hold", "weakened", "direction changed")]
    if not bad:
        L.append("None.")
    for c in bad:
        L.append(f"- Line {c['line']} ({c['sec']}, {c['tag']}): '{c['quote']}'. Manuscript {c['sept']}; December {c['dec']}. {c['note']}")
    pend = [c for c in claims if c["tag"] == "pending"]
    if pend:
        L += ["", "Based on the draws available, the direction may change but the data is not yet complete (sentences marked 'pending' whose note mentions 'does not hold' or 'weakened'): ", ""]
        for c in pend:
            if "does not hold" in (c["note"] or "") or "weakened" in (c["note"] or ""):
                L.append(f"- Line {c['line']}: '{c['quote']}'. {c['note']}")
    return L + [""]


def jsonable(o):
    if isinstance(o, Wording):
        return None
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not isinstance(v, Wording)}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o


def write_outputs(G, H, claims):
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = ["# R1 manuscript numbers (December, five draws)", "",
         f"- Generated at: {now}. Generated by `scripts/make_r1_text_numbers.py`, rewritten on every run; do not edit by hand. The machine-readable version is `text_numbers.json`.",
         "- The data-selection rules are not redone here: all runs are obtained through `december_plan` / `collect` / `analyse_december` of `scripts/make_r1_tables.py`; see the top of that script for the rules.",
         "- Statistics: paired by user message text; cluster bootstrap over distinct requests, 10000 resamples, seed 0; exact McNemar on the first-occurring pair of each distinct request only; Holm correction only within the stated family; all differences computed from raw counts.",
         "- Only the December runs are read; where data is missing write 'pending', without filling in with September numbers. Manuscript values are taken from the manuscript source file pointed to by `AGENTRT_MANUSCRIPT_TEX`.",
         "- Regenerate: `.venv312/bin/python scripts/make_r1_text_numbers.py`; definition regression: `--september-check`.", ""]
    L += sec_status(G, H)
    L += sec_claims(claims)
    L += sec_contradict(claims)
    L += ["# Special numbers", ""]
    L += sec_quadrants(G, H) + sec_ceiling(G, H) + sec_neutral(G, H) + sec_perdraw(G, H) + sec_tokens(G, H) + sec_conf(G, H)
    L += sec_paired(G, H) + sec_energy(G, H) + sec_attr(G, H) + sec_repeat(G, H) + sec_coverage() + sec_tables(G, H) + sec_check(G)
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    dump = {"generated": now, "claims": claims, "coverage": COVERAGE, "workload_parser_hits": WL_HITS,
            "generator": {k: v for k, v in G.items() if k not in ("W",)}, "held-out": {k: v for k, v in H.items() if k not in ("W",)}}
    os.makedirs(os.path.dirname(JSON_PATH), exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(jsonable(dump), f, indent=1, ensure_ascii=False)


# --------------------------------------------------------------------------------------
# September check: the definitions reproduce the submitted numbers
# --------------------------------------------------------------------------------------
def september_check():
    W = load_wording("generator", december=False)
    out = []
    q = quadrants(W, "react")
    t1 = q["per_draw"]["1"]["table"]
    out.append(("tab:quadrants draw 1", "3|33 54|90 8|12", f"{t1['+1|g>0']}|{t1['+1|g<=0']} {t1['+0|g>0']}|{t1['+0|g<=0']} {t1['-1|g>0']}|{t1['-1|g<=0']}"))
    out.append(("cheaper share", "68/66/52", "/".join(f"{100 * v['cheaper'] / v['n']:.0f}" for v in q["per_draw"].values())))
    out.append(("rescued costlier", "3/36 4/44 3/39", " ".join(f"{v['rescued_costlier']}/{v['rescued']}" for v in q["per_draw"].values())))
    out.append(("rescued cheaper, median", "109/119, 36", f"{q['rescued_cheaper']}/{q['rescued_total']}, {q['median_saving_all_rescued_s']:.0f}"))
    nec = necessity(W)
    out.append(("Pr[benefit|need]", "0.371-0.407", f"{min(v['ratio'] for v in nec.values()):.3f}-{max(v['ratio'] for v in nec.values()):.3f}"))
    c = ceiling(W)
    op = [v["ours_pct"] for v in c["per_draw"].values()]
    sp = [v["strongest_pct"] for v in c["per_draw"].values()]
    out.append(("ceiling arm", "forced x3", " ".join(v["best_ceiling_arm"] for v in c["per_draw"].values())))
    out.append(("AgentRT % ceiling", "98-101 (99)", f"{min(op):.0f}-{max(op):.0f} ({st.mean(op):.0f})"))
    out.append(("strongest % ceiling", "83-90 (86)", f"{min(sp):.0f}-{max(sp):.0f} ({st.mean(sp):.0f})"))
    r = routing(W)
    out.append(("gate exposes Math500", "3-6", ",".join(str(v["exposed_math500"]) for v in r.values())))
    rp = replay(W, "never")
    out.append(("AgentRT - replay per draw", "+2,-2,0", ",".join(f"{W.runs['ours'][d]['solved'] - rp[d]:+d}" for d in rp)))
    tk = tokens(W)
    out.append(("tokens / cap", "534/32 398/17.5 327/13", " ".join(f"{tk[k]['mean_tokens']:.0f}/{tk[k]['mean_cap_pct']:.1f}" for k in ("never", "selfdebug", "ours"))))
    e = empty_stdout(W)
    out.append(("empty stdout per draw", "47 239", f"{e['always']['mean_empty_per_draw']:.0f} {e['forced']['mean_empty_per_draw']:.0f}"))
    p = pte(W)
    out.append(("PTE ratio self-debug/never", "~3", f"{p['selfdebug']['mean'] / p['never']['mean']:.2f}"))
    out.append(("confidence gate accepted", "0/600", f"{sum(v['accepted'] for v in confidence_gate(W).values())}/600"))
    ag = agreement(W)
    out.append(("agreement with ReAct", "92 92 83 79", " ".join(f"{ag[k]['pct']:.1f}" for k in ("prunetir", "confgate", "selfroute", "selfdebug"))))
    Hs = load_wording("held-out", december=False)
    ho = held_out_admission(Hs)
    rh = routing(Hs)
    out.append(("held-out left / gate exposes (all unparsed)", "18-21 / 17-21",
                ",".join(str(v["left"]) for v in ho.values()) + " / " + ",".join(str(v["exposed_math500"] + v["exposed_exact"]) for v in rh.values())))
    out.append(("held-out parser covers", "39-42", ",".join(str(v["takeover_exact"]) for v in rh.values())))
    cov = coverage(("1", "2", "3"))
    out.append(("coverage held-out total, admitted", "762/1104, 97.8%", f"{sum(v.get('correct', 0) for v in cov['heldout'].values())}/{sum(v['n'] for v in cov['heldout'].values())}, "
                f"{100 * sum(v['admitted'] for v in cov['heldout'].values()) / sum(v['n'] for v in cov['heldout'].values()):.1f}%"))
    for nm, a, b in out:
        print(f"{nm:45s} submitted {a:24s} recomputed {b}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--september-check", action="store_true")
    a = ap.parse_args()
    if a.september_check:
        return september_check()
    COVERAGE["3"] = coverage(("1", "2", "3"))
    COVERAGE["5"] = coverage(("1", "2", "3", "4", "5"))
    for stem in ("e2_mixed", "e2p_mixed"):
        WL_HITS[stem] = workload_parser_hits(stem, ["1", "2", "3", "4", "5"])
    G = compute_all("generator")
    H = compute_all("held-out")
    define_claims()
    claims = evaluate_claims(G, H) if os.path.exists(TEX) else []
    write_outputs(G, H, claims)
    tags = collections.Counter(c["tag"] for c in claims)
    print(f"wrote {os.path.relpath(MD_PATH, ROOT)} and {os.path.relpath(JSON_PATH, ROOT)}; claims {len(claims)}: "
          + ", ".join(f"{k} {v}" for k, v in tags.items()))
    print(f"missing runs: generator {len(G['res']['missing'])}, held-out {len(H['res']['missing'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
