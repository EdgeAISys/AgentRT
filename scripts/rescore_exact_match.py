#!/usr/bin/env python3
"""Offline re-scoring of every run the R1 manuscript uses, without the LLM judge.

The recorded `score` of a row (reward/reward_calculator.py, GoogleandPythonRewardCalculator)
is 1 when `_exact_match(_extract_final_answer(extracted_output), ground_truth)` holds and
otherwise whatever the served model answers when asked whether the prediction is
"semantically correct". This script re-scores each row three ways:

  S0  recorded score >= 1 (what the paper reports)
  S1  exact match only, with the project's own extraction and matching code
      (the ground truth goes through json.loads first, as verify_score does)
  S2  S1, and on Math500 rows also S1 OR SymPy equivalence
      (scripts/verify_agentrt_math_full.sympy_equivalent; Math-Verify is not installed in
      .venv312, so its LaTeX-aware verifier is not used; SymPy's sympify does not read LaTeX,
      so S2 adds only plain-text equivalences)

and re-runs the paper's own analyses under S1 and S2 by swapping the `ok` field that
analyze_paired_requests.load returns. Run selection, pairing, cluster bootstrap (10,000
resamples, seed 0), exact McNemar on first occurrence, Holm and the Student-t half-widths
are those of make_r1_tables.py, make_r1_text_numbers.py and make_r1_late_numbers.py
(imported, not copied). The judge is never called; nothing under results/ is written.

    .venv312/bin/python scripts/rescore_exact_match.py

Writes analysis_output/exact_match.json and analysis_output/exact_match.md.
"""
from __future__ import annotations

import collections
import datetime as dt
import glob
import hashlib
import io
import json
import os
import random
import re
import signal
import statistics as st
import sys
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["OPENAI_API_KEY"] = "EMPTY"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
with redirect_stdout(io.StringIO()):
    from reward.reward_calculator import GoogleandPythonRewardCalculator as RC  # noqa: E402
import analyze_paired_requests as P  # noqa: E402
import make_r1_tables as M  # noqa: E402
import make_r1_late_numbers as L  # noqa: E402
from _run_paths import eval_results  # noqa: E402
from verify_agentrt_math_full import sympy_equivalent  # noqa: E402

RES = os.path.join(ROOT, "results")
NOTES = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
JSON_PATH = os.path.join(NOTES, "exact_match.json")
MD_PATH = os.path.join(NOTES, "exact_match.md")
OURS = M.OURS
MODES = ["S0", "S1", "S2", "S3"]
tci = L.tci

try:
    import math_verify  # noqa: F401
    MATH_VERIFY = True
except Exception:
    MATH_VERIFY = False


# ======================================================================================
# Row scoring
# ======================================================================================
def expected_of(gt):
    """BaseRewardCalculator.verify_score: identity = json.loads(identity) when it parses; then str()."""
    ident = gt
    if not isinstance(ident, dict):
        try:
            ident = json.loads(ident)
        except Exception:
            pass
    return str(ident)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def sympy_ok(pred, exp):
    if not pred or len(pred) > 300 or len(exp) > 300:
        return False
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(3)
    try:
        return bool(sympy_equivalent(pred, exp)[0])
    except _Timeout:
        return False
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def is_external(src):
    return bool(src) and (src.startswith("dmmath") or src == "tabmwp")


_BOOL = {"true": True, "yes": True, "false": False, "no": False}
_SAFE = re.compile(r"[0-9A-Za-z+\-*/().\s]*")


def _latex_to_py(s):
    s = str(s).strip().replace("\\$", "").strip().strip("$").strip()
    m = re.fullmatch(r"\\boxed\{(.*)\}", s)
    if m:
        s = m.group(1)
    s = re.sub(r"\\(?:text|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    for a, b in (("\\left", ""), ("\\right", ""), ("\\cdot", "*"), ("\\times", "*"), ("\\,", ""), ("\\!", ""), ("\\ ", " ")):
        s = s.replace(a, b)
    for _ in range(10):
        s2 = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
        s2 = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s2)
        if s2 == s:
            break
        s = s2
    return s.replace("^", "**").replace("{", "(").replace("}", ")").strip().rstrip(".").strip()


def _literal(s):
    """Exact value of a plain numeric literal (integer, decimal, a/b, or a converted \\frac), else None."""
    s = s.replace(" ", "")
    m = re.fullmatch(r"(-?)\(\((-?\d+)\)/\((\d+)\)\)", s)
    if m:
        return Fraction(int(m.group(2)), int(m.group(3))) * (-1 if m.group(1) else 1)
    m = re.fullmatch(r"(-?)\((-?\d+(?:\.\d+)?)\)", s)
    if m:
        s = m.group(1) + m.group(2)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return Fraction(Decimal(s))
    if re.fullmatch(r"-?\d+/\d+", s) and not s.endswith("/0"):
        return Fraction(s)
    return None


_THOUS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def _equiv_scalar(p, g, external):
    a, b = _literal(p), _literal(g)
    if a is not None and b is not None:
        if a == b:
            return "notation"
        if abs(a - b) <= Fraction(1, 10 ** 9) * max(1, abs(b)):
            return "float_close"
        return None
    if not external or len(p) > 200 or len(g) > 200 or not _SAFE.fullmatch(p) or not _SAFE.fullmatch(g):
        return None
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(3)
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
        tr_ = standard_transformations + (implicit_multiplication_application,)
        loc = {c: sp.Symbol(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        loc["sqrt"] = sp.sqrt
        fix = lambda x: re.sub(r"(\d)\s*([A-Za-z(])", r"\1*\2", x)  # noqa: E731  (6992j is not a complex literal here)
        ea, eb = parse_expr(fix(p), local_dict=loc, transformations=tr_), parse_expr(fix(g), local_dict=loc, transformations=tr_)
        if sp.simplify(ea - eb) == 0:
            return "notation"
        if ea.is_number and eb.is_number and abs(float(ea) - float(eb)) <= 1e-9 * max(1.0, abs(float(eb))):
            return "float_close"
        return None
    except _Timeout:
        return None
    except Exception:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def equiv(pred, gt, external):
    """My strict-but-fair check (not the project's): 'notation' when the prediction has exactly the
    reference value in another notation, 'float_close' when a numeric literal is within a relative
    1e-9 of it, else None. On the mixed workload's exact-computation rows (external=False) only plain
    numeric literals count, so an unevaluated expression such as 2^{100} or a sum never passes.
    On DM Mathematics / TabMWP (external=True) it also reads Yes/No for True/False, thousands
    separators, base subscripts (22241_8), 'a and b' lists, a trailing unit after a number, and
    SymPy-equal expressions (5h + 5 for 5*h + 5)."""
    p, g = _latex_to_py(pred), str(gt).strip()
    if not p or not g:
        return None
    if external:
        pl = p.strip().strip(".").lower()
        if g.lower() in _BOOL:
            return "notation" if pl in _BOOL and _BOOL[pl] == _BOOL[g.lower()] else None
        p = re.sub(r"\s+and\s+", ", ", p)
        m = re.fullmatch(r"(-?)(?:0[box])?([0-9A-Za-z]+)_\(?\d+\)?", p.replace(" ", ""))
        if m:
            p = m.group(1) + m.group(2)
        p = re.sub(r"^(-?)0[box]", r"\1", p)
        m = re.fullmatch(r"\[\s*([^,\[\]]+?)\s*\]", p)
        if m:
            p = m.group(1)
        m = re.fullmatch(r"(-?[\d,]*\.?\d+)\s*[A-Za-z][A-Za-z/ .]*", p)
        if m and _literal(g.replace(",", "")) is not None:
            p = m.group(1)
        if p.strip().lower() == g.lower():
            return "notation"
    if _THOUS.fullmatch(g):
        g = g.replace(",", "")
    if _THOUS.fullmatch(p.replace(" ", "")):
        p = p.replace(",", "")
    if "," in g:
        gs, ps = [x.strip() for x in g.strip("[]()").split(",")], [x.strip() for x in p.strip("[]").split(",")]
        if len(gs) != len(ps):
            return None
        rs = [_equiv_scalar(x, y, external) for x, y in zip(ps, gs)]
        if any(r is None for r in rs):
            return None
        return "float_close" if "float_close" in rs else "notation"
    return _equiv_scalar(p, g, external)


def _m500_norm(s):
    s = str(s).strip().strip("$").strip()
    m = re.fullmatch(r"\\boxed\{(.*)\}", s)
    if m:
        s = m.group(1)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\\\\[\d+pt\]", r"\\\\", s)
    s = re.sub(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", r"\1\2/\3", s)          # numeric \frac{a}{b} -> a/b
    s = re.sub(r"_(\w)", r"_{\1}", s)
    for a in ("\\left", "\\right", "\\,", "\\!", "\\;", "\\ ", "\\$", "^\\circ", "^{\\circ}", "\\circ", "\\%", "%"):
        s = s.replace(a, "")
    s = re.sub(r"\^\{\\text\{(?:st|nd|rd|th)\}\}", "", s)
    s = re.sub(r"\\(?:text|mbox|mathrm)\{\s[^{}]*\}(?:\^\d)?\s*$", "", s)       # trailing unit: \text{ cents}
    m = re.fullmatch(r"\s*\\?(?:text|textbf|mathrm)?\{?\s*\(?([A-E])\)?\s*\}?\s*", s)
    if m:
        return m.group(1)
    s = re.sub(r"^\s*[a-z]\s*(?:=|\\in)\s*", "", s)
    s = re.sub(r"\s+", "", s)
    if _THOUS.fullmatch(s):
        s = s.replace(",", "")
    return s


def m500_equiv(pred, gt):
    """Notation-only equivalence on Math500 (my addition, not Math-Verify): \\dfrac/\\frac/\\frac34 forms,
    \\sqrt2, degree signs, percent signs, dollar signs, a trailing \\text{ unit}, (C)/\\text{(C)}, 'x =' or
    'x \\in' in front, thousands separators, matrix row spacing; then string equality, the project's
    _exact_match, or exact equality of two plain numeric literals. Decimals that approximate a fraction,
    reordered solution lists and anything needing algebra do not pass."""
    a, b = _m500_norm(pred), _m500_norm(gt)
    if not a or not b:
        return False
    if a == b:
        return True
    with redirect_stdout(io.StringIO()):
        if RC._exact_match(a, b):
            return True
    x, y = _literal(_latex_to_py(a)), _literal(_latex_to_py(b))
    return x is not None and y is not None and x == y


def s3_extra(src, pred, gt):
    if not pred:
        return False
    if src == "math500":
        return m500_equiv(pred, gt)
    if is_external(src):
        return equiv(pred, gt, True) in ("notation", "float_close")
    return equiv(pred, gt, False) == "notation"


_SC = {}
_SCL = {}
SANITY = collections.Counter()
SANITY_EX = []


def score_file(path):
    """key (P.key of the messages) -> dict(S0, S1, S2, S3, pred, gt, src, score). The list of all rows
    (also when P.key collides, as on TableQA) is in _SCL[path]."""
    path = os.path.abspath(path)
    if path in _SC:
        return _SC[path]
    out = {}
    lst = []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        k = P.key(r.get("messages"))
        src = (r.get("input") or {}).get("data_source")
        score = float(r.get("score") or 0)
        gt = r.get("ground_truth")
        exp = expected_of(gt)
        with redirect_stdout(io.StringIO()):
            pred = RC._extract_final_answer(str(r.get("extracted_output") or ""))
            s1 = bool(RC._exact_match(pred, exp))
        s0 = score >= 1.0
        s2 = s1 or (src == "math500" and sympy_ok(pred, exp))
        s3 = s2 or s3_extra(src, pred, gt)
        rec = {"S0": s0, "S1": s1, "S2": s2, "S3": s3, "pred": pred, "gt": str(gt), "src": src, "score": score,
               "ukey": P.user_full(r.get("messages"))}
        lst.append(rec)
        SANITY["rows"] += 1
        if s1 and not s0:
            SANITY["s1_true_score_below_1"] += 1
            if len(SANITY_EX) < 20:
                SANITY_EX.append({"path": os.path.relpath(path, ROOT), "pred": pred[:120], "gt": str(gt)[:120], "score": score})
        if 0 < score < 1:
            SANITY["score_strictly_between_0_and_1"] += 1
        if score > 1:
            SANITY["score_above_1"] += 1
        out[k] = rec
    _SC[path] = out
    _SCL[path] = lst
    return out


def rows_of(path):
    score_file(path)
    return _SCL[os.path.abspath(path)]


# ======================================================================================
# Swap `ok` inside analyze_paired_requests.load
# ======================================================================================
_ORIG_LOAD = P.load
MODE = ["S0"]
_MC = {}


def _load(seed, variant, prefix, stem, n=200, with_csv=False):
    base = _ORIG_LOAD(seed, variant, prefix, stem, n, with_csv)
    m = MODE[0]
    ck = (m, seed, variant, prefix, stem, n, with_csv)
    if ck in _MC:
        return _MC[ck]
    sc = score_file(P.run_path(variant, seed, prefix, stem, n))
    if set(sc) != set(base):
        raise SystemExit(f"rescore: key set differs for {prefix} {variant} {seed}")
    bad = sum(1 for k in base if base[k]["ok"] != sc[k]["S0"])
    if bad:
        raise SystemExit(f"rescore: S0 differs from analyze_paired_requests.load on {bad} rows ({prefix} {variant} {seed})")
    out = base if m == "S0" else {k: {**v, "ok": sc[k][m]} for k, v in base.items()}
    _MC[ck] = out
    return out


P.load = _load


def set_mode(m):
    MODE[0] = m
    L._RUNS.clear()
    del L.LOADED[:]


# ======================================================================================
# Arm registry: table -> arm -> [(draw, path)]
# ======================================================================================
REG = collections.OrderedDict()
NOT_COVERED = []


def reg(table, arm, entries):
    entries = [(d, os.path.abspath(p)) for d, p in entries if p]
    if entries:
        REG.setdefault(table, collections.OrderedDict())[arm] = entries


def ev(variant, d, prefix, stem="e2_mixed", n=200):
    return eval_results(variant, str(d), prefix, n=n, root=RES, stem=stem)


def arm_stats(entries, mode):
    per = []
    for d, p in entries:
        sc = rows_of(p)
        neg = [v for v in sc if v["src"] == "math500"]
        pos = [v for v in sc if v["src"] != "math500"]
        per.append({"draw": d, "n": len(sc), "solved": sum(v[mode] for v in sc),
                    "neg_n": len(neg), "neg_solved": sum(v[mode] for v in neg),
                    "pos_n": len(pos), "pos_solved": sum(v[mode] for v in pos)})
    out = {"draws": [x["draw"] for x in per], "solved": sum(x["solved"] for x in per), "n": sum(x["n"] for x in per),
           "solved_per_draw": [x["solved"] for x in per],
           "acc": tci([x["solved"] / x["n"] for x in per])}
    if all(x["neg_n"] for x in per):
        out["neg"] = tci([x["neg_solved"] / x["neg_n"] for x in per])
        out["neg_solved"], out["neg_n"] = sum(x["neg_solved"] for x in per), sum(x["neg_n"] for x in per)
    if all(x["pos_n"] for x in per):
        out["pos"] = tci([x["pos_solved"] / x["pos_n"] for x in per])
        out["pos_solved"], out["pos_n"] = sum(x["pos_solved"] for x in per), sum(x["pos_n"] for x in per)
    return out


def judge_counts(entries):
    c = collections.Counter()
    for d, p in entries:
        for v in rows_of(p):
            sub = "math500" if v["src"] == "math500" else "other"
            c[f"n_{sub}"] += 1
            c[f"s0_{sub}"] += v["S0"]
            if v["S0"] and not v["S1"]:
                c[f"judge_{sub}"] += 1
            if v["S2"] and not v["S1"]:
                c[f"s2_added_{sub}"] += 1
            if v["S2"] and not v["S0"]:
                c[f"s2_not_s0_{sub}"] += 1
            if v["S3"] and not v["S2"]:
                c[f"s3_added_{sub}"] += 1
            if v["S0"] and not v["S3"]:
                c[f"judge_not_s3_{sub}"] += 1
    return dict(c)


# ======================================================================================
# Sections
# ======================================================================================
def strongest(rows, keys):
    acc = {k: rows[k]["solved"] / rows[k]["n"] for k in keys if k in rows}
    best = max(acc, key=acc.get)
    return best, [k for k in acc if acc[k] == acc[best]]


def jsaving(ra, rb):
    """1 - J/solved(a)/J/solved(b): mean of per-draw J/solved, and pooled; from summarise_row."""
    def pooled(r):
        e = [x.get("energy_j") for x in r["runs"]]
        if any(v is None for v in e) or not r["solved"]:
            return None
        return sum(e) / r["solved"]
    pa, pb = pooled(ra), pooled(rb)
    ma = ra["j_per_solved"][0] if ra.get("j_per_solved") else None
    mb = rb["j_per_solved"][0] if rb.get("j_per_solved") else None
    return {"mean_of_draws": 100 * (1 - ma / mb) if ma and mb else None,
            "pooled": 100 * (1 - pa / pb) if pa and pb else None, "a_mean": ma, "b_mean": mb}


def sec_main():
    out = {}
    for w in ("generator", "held-out"):
        res = M.analyse_december(w)
        best, ties = strongest(res["rows"], M.BASE_KEYS)
        res["strongest_base"] = best
        res["strongest_ties"] = ties
        res["ours_minus_strongest"] = res["tests"]["ours_minus_baseline"]["all"].get(best)
        res["saving_vs_strongest"] = jsaving(res["rows"]["ours"], res["rows"][best])
        res["saving_vs_unforced"] = jsaving(res["rows"]["ours"], res["rows"]["unforced"])
        res.pop("plan", None)
        out[w] = res
    return out


def register_main(main):
    for w, res in main.items():
        for k, st_ in res["status"].items():
            ent = [(d, os.path.join(ROOT, v["path"])) for d, v in st_.items() if v["status"] in ("ok", "no-energy") and v["path"]]
            reg(f"main/{w}", k, ent)


FAM = L.FAM


def sec_families():
    out = {}
    for tag, label in FAM:
        runs = L.sept_family(tag)
        for k, pre in (("relay", tag), ("copy", f"{tag}-preexec"), ("noroute", f"{tag}-notmpl")):
            rr = []
            for d in ("1", "2", "3"):
                try:
                    rr.append(L.load_run(pre, OURS, d))
                except SystemExit as e:
                    if "ENERGY" in str(e):
                        rr.append(L.load_run(pre, OURS, d, energy_required=False))
                    else:
                        raise
            runs[k] = rr
        rows = {k: L.summary(v) for k, v in runs.items()}
        expo = [k for k, _, _ in L.SEPT_EXPOSING]
        means = {k: st.mean(r.solved / r.n for r in runs[k]) for k in expo}
        best = max(means, key=means.get)
        pr = {f"ours_minus_{k}": L.paired3(runs["ours"], runs[k]) for k in expo + ["never"]}
        out[tag] = {"label": label, "rows": rows, "exposing_means": means, "strongest_exposing": best,
                    "strongest_ties": [k for k in expo if means[k] == means[best]],
                    "margin_points": 100 * (st.mean(r.solved / r.n for r in runs["ours"]) - means[best]),
                    "margin_paired": L.paired3(runs["ours"], runs[best]),
                    "paired": pr,
                    "headroom": L.headroom_row(runs["never"], runs[best], runs["ours"]),
                    "headroom_vs_always": L.headroom_row(runs["never"], runs["always"], runs["ours"]),
                    "relay_copy": {"relay": L.paired3(runs["relay"], runs["ours"]), "copy": L.paired3(runs["copy"], runs["ours"])}}
        if MODE[0] == "S0":
            for k, v in runs.items():
                reg(f"families/{tag}", k, [(r.draw, os.path.join(ROOT, r.path)) for r in v])
    return out


EXT = {"dmmath": ("ext_dmmath", [("never", "ext-dmmath-7b", "no-tool"), ("always", "ext-dmmath-7b", "tool-forced"),
                                 ("unforced", "ext-dmmath-7b-sjson-unforced", "strict-json"),
                                 ("ours", "ext-dmmath-7b-direct", OURS)]),
       "tabmwp": ("ext_tabmwp", [("never", "ext-tabmwp-7b", "no-tool"), ("always", "ext-tabmwp-7b", "tool-forced"),
                                 ("unforced", "ext-tabmwp-7b-sjson-unforced", "strict-json"),
                                 ("ours", "ext-tabmwp-7b-direct", OURS),
                                 ("filelog", "ext-tabmwp-7b-filelog", "agentrt-filelog-adapter")])}


def sec_external():
    out = {}
    for b, (stem, arms) in EXT.items():
        runs = {k: [L.load_run(p, v, d, stem, 300) for d in ("1", "2", "3")] for k, p, v in arms}
        rows = {k: L.summary(v, split=False) for k, v in runs.items()}
        pr = {"always_minus_never": L.paired(runs["always"], runs["never"], ref="B"),
              "unforced_minus_never": L.paired(runs["unforced"], runs["never"], ref="B"),
              "ours_minus_never": L.paired(runs["ours"], runs["never"]),
              "ours_minus_always": L.paired(runs["ours"], runs["always"]),
              "ours_minus_unforced": L.paired(runs["ours"], runs["unforced"])}
        if "filelog" in runs:
            pr["filelog_minus_never"] = L.paired(runs["filelog"], runs["never"])
            pr["filelog_minus_ours"] = L.paired(runs["filelog"], runs["ours"])
        ceil = {}
        for k in ("always", "unforced"):
            per = [L.ceiling_vs(a, c) for a, c in zip(runs["never"], runs[k])]
            ceil[k] = {"per_draw": per, "headroom_mean_points": 100 * st.mean(p["headroom"] for p in per),
                       "ceiling_mean": st.mean(p["ceiling"] for p in per)}
        resc = brk = 0
        take = take_ok = 0
        for o, nv in zip(runs["ours"], runs["never"]):
            for q in o.order:
                if o.rec[q]["takeover"]:
                    take += 1
                    take_ok += o.rec[q]["ok"]
                elif P.exposed(o.rec[q]):
                    resc += o.rec[q]["ok"] and not nv.rec[q]["ok"]
                    brk += nv.rec[q]["ok"] and not o.rec[q]["ok"]
        fl = None
        if "filelog" in runs:
            fl = {"takeover": 0, "takeover_ok": 0}
            for r in runs["filelog"]:
                for q in r.order:
                    raw = r.raw[q]
                    # make_external_table.is_takeover, verbatim logic
                    tl = (raw.get("time_stats") or {}).get("timeline") or []
                    t = any(e.get("type") == "agentrt_direct_final_answer" for e in tl) or \
                        str((raw.get("input") or {}).get("gate_decision", "")).endswith("-preexec")
                    if t:
                        fl["takeover"] += 1
                        fl["takeover_ok"] += r.rec[q]["ok"]
        out[b] = {"rows": rows, "paired": pr, "ceiling": ceil,
                  "ours_exposed_rescued_vs_never": resc, "ours_exposed_broken_vs_never": brk,
                  "ours_takeover": take, "ours_takeover_ok": take_ok, "filelog_takeover": fl}
        if MODE[0] == "S0":
            for k, v in runs.items():
                reg(f"external/{b}", k, [(r.draw, os.path.join(ROOT, r.path)) for r in v])
    return out


# file/log and TableQA: single runs of 100 requests (see the configuration table of the supplement)
FILELOG = {
    "filelog/generator": ("smoke_agentrt_fileqa_n100_s20260519_{v}_n100_filelog-rerun-qwen25-7b-{v}-n100_n100",
                          ["no-tool", "tool-forced", "strict-json", "budget-soft-fallback", "lint-repair-truncate",
                           "edgepte-learned-runtime-soft-truncate", "agentrt-filelog-adapter"]),
    "filelog/held-out-8k": ("smoke_agentrt_fileqa_n100_s20260519_paraphrased_{v}_n100_filelog-para8k-qwen25-7b-{v}-n100_n100",
                            ["no-tool", "tool-forced", "strict-json", "budget-soft-fallback", "lint-repair-truncate",
                             "edgepte-learned-runtime-soft-truncate", "agentrt-filelog-adapter"]),
    "tableqa": ("smoke_agentrt_tableqa_n100_s20260519_{v}_n100_c2-tableqa-7b-{v}-n100_n100",
                ["no-tool", "tool-forced", "table-tool", "chain-of-table", "agentrt-table-adapter"]),
}


def single_path(pat):
    hits = sorted(glob.glob(os.path.join(RES, pat, "*", "eval_results_*.jsonl")))
    if len(hits) != 1:
        raise SystemExit(f"{pat}: {len(hits)} eval_results files")
    return hits[0]


def sec_filelog(mode):
    out = {}
    for tab, (pat, vs) in FILELOG.items():
        paths = {v: single_path(pat.format(v=v)) for v in vs}
        if mode == "S0":
            for v, p in paths.items():
                reg(tab, v, [("1", p)])
        accs = {v: sum(x[mode] for x in rows_of(p)) for v, p in paths.items()}
        pr = {}
        ref = "agentrt-filelog-adapter" if "agentrt-filelog-adapter" in paths else "agentrt-table-adapter"

        def keyed(p):   # full user text plus occurrence number (TableQA repeats the first 300 characters)
            seen, out_ = collections.Counter(), {}
            for x in rows_of(p):
                seen[x["ukey"]] += 1
                out_[(x["ukey"], seen[x["ukey"]])] = x
            return out_
        a = keyed(paths[ref])
        for v in vs:
            if v == ref:
                continue
            b = keyed(paths[v])
            if set(a) != set(b):
                continue
            pr[f"{ref}_minus_{v}"] = P.paired([(k, a[k][mode], b[k][mode]) for k in a])
        out[tab] = {"solved": accs, "n": {v: len(rows_of(p)) for v, p in paths.items()}, "paired": pr}
    return out


def sec_misc(mode):
    """Single-draw runs the text quotes: generation-cap sweep (draw 1) and the stacking-repair run."""
    out = {}
    items = {}
    for cap in (256, 512, 768):
        # the sweep's run tags carry no -s1 (make_main_figures.py builds them the same way)
        for v in ("no-tool", "self-debug"):
            items[f"maxtok/{cap}/{v}"] = single_path(f"smoke_e2_mixed_n200_r0p30_s1_{v}_n200_maxtok-{cap}-qwen25-7b-{v}-n200_n200")
        items[f"maxtok/{cap}/agentrt"] = single_path(f"smoke_e2_mixed_n200_r0p30_s1_{OURS}_n200_maxtok-{cap}-direct-{OURS}-n200_n200")
    items["stacking/compose-direct-selfdebug"] = ev(OURS, "1", "compose-direct-selfdebug")
    items["stacking/agentrt-e2-7b-direct"] = ev(OURS, "1", "e2-7b-direct")
    items["stacking/selfdebug-e2-7b"] = ev("self-debug", "1", "e2-7b")
    for k, p in items.items():
        sc = score_file(p)
        out[k] = {"solved": sum(v[mode] for v in sc.values()), "n": len(sc)}
        if mode == "S0":
            t, a = k.rsplit("/", 1)
            reg("misc/" + t, a, [("1", p)])
    return out


def register_late():
    for w, p in (("generator", "r1"), ("held-out", "r1p")):
        stem = M.WORDING_STEM[w]
        D = ["1", "2", "3", "4", "5"]
        reg(f"T2/{w}", "gate_only", [(d, ev("edgepte-learned-gate", d, f"{p}-ablate-direct", stem)) for d in D])
        reg(f"T2/{w}", "runtime", [(d, ev("edgepte-learned-runtime", d, f"{p}-ablate-direct", stem)) for d in D])
    D = ["1", "2", "3", "4", "5"]
    reg("T3", "relay", [(d, ev(OURS, d, "r1-7b-relay")) for d in D])
    reg("T3", "copy(preexec)", [(d, ev(OURS, d, "r1-7b-preexec")) for d in D])
    for k, p, v in L.T4_ARMS:
        reg("T4", k, [(d, ev(v, d, p, "e2l_mixed")) for d in ("1", "2", "3")])
    for k, p, v in L.E4_ARMS:
        reg("E4", k, [(d, ev(v, d, p, "ext_dmmathc", 300)) for d in ("1", "2", "3")])
    for tag, _ in (("llama31-8b", ""), ("qwen38-27b", "")):
        reg(f"M1/{tag}", "hidden", [(d, ev("neutral-no-tool", d, f"r1-{tag}")) for d in ("1", "2", "3")])
        reg(f"M1/{tag}", "visible", [(d, ev("neutral-tool", d, f"r1-{tag}")) for d in ("1", "2", "3")])
    for tag, _ in FAM:
        reg(f"M2/{tag}", "selfdebug_december", [(d, ev("self-debug", d, f"r1-{tag}")) for d in ("1", "2", "3")])
    sept_vars = ["no-tool", "tool-forced", "react", "tool-optional-fewshot", "self-debug", "confidence-gate", "self-route",
                 "strict-json-guided", "prunetir", OURS]
    for v in sept_vars:
        reg("M4/september-1p5b", v, [("1", ev(v, "1", "gen-1p5b"))])
    reg("M4/september-1p5b", "strict-json", [("1", ev("strict-json", "1", "gen-1p5b-unforced"))])
    for v in ("no-tool", "tool-optional-fewshot", "self-debug"):
        reg("M4/december-1p5b", v, [("1", ev(v, "1", "r1-gen-1p5b"))])
    for c in L.LOAD_C:
        for k, mid, v in L.LOAD_ARMS:
            reg(f"E2/c{c}", k, [("1", ev(v, "1", f"r1load-c{c}{mid}"))])


def sec_late():
    out = {}
    for name, fn in (("T2", L.T2_ablation), ("T3", L.T3_routes), ("T4", L.T4_modelwritten), ("E2", L.E2_load),
                     ("E4", L.E4_dmmath), ("M1", L.M1_neutral), ("M2", L.M2_selfdebug), ("M4", L.M4_small),
                     ("M5", L.M5_qwen7b)):
        try:
            out[name] = fn()
        except SystemExit as e:
            out[name] = {"error": str(e)}
    # keep only what this report needs (the full objects carry raw records)
    for k in ("T3",):
        if "relay_failures" in out[k]:
            out[k]["relay_failures"] = {kk: vv for kk, vv in out[k]["relay_failures"].items() if not isinstance(vv, list)}
    return out


def run_mode(mode):
    set_mode(mode)
    R = {"main": sec_main(), "late": sec_late(), "families": sec_families(), "external": sec_external(),
         "filelog_tableqa": sec_filelog(mode), "misc": sec_misc(mode)}
    return R


# ======================================================================================
# Judge-accepted answers: classification (non-Math500) and a Math500 sample
# ======================================================================================
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def _digits(s):
    s = str(s)
    for t in ("\\ldots", "\\dots", "\\cdots", "...", "…", "\\,", "\\!", "\\ ", "$"):
        s = s.replace(t, "")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    return re.sub(r"[\s,{}]", "", s)


def classify(pred, gt, src=None):
    p, g = _digits(pred), _digits(gt)
    if re.fullmatch(r"-?\d+", p or "x") and re.fullmatch(r"-?\d+", g or "x") and len(p) < len(g) and g.startswith(p):
        return "truncated_prefix"
    e = equiv(pred, gt, is_external(src))
    if e == "notation":
        return "notation_only"
    if e == "float_close":
        return "float_rounding"
    gt_numeric = bool(re.fullmatch(r"[\[\(]?\s*-?[\d.,/\s\-]+[\]\)]?", str(gt).strip()))
    if gt_numeric and _literal(_latex_to_py(pred)) is None and (
            re.search(r"\\[A-Za-z]+|[A-Za-z]|\^|_|!", pred) or re.search(r"\d\s*[+*/×]\s*\d", pred)):
        if not re.fullmatch(r"\\(?:d?frac)\{-?\d+\}\{\d+\}", pred.strip().strip("$")):
            return "unevaluated_expression"
    return "other"


def judge_rows(entries, subset):
    out = []
    for d, p in entries:
        for v in rows_of(p):
            if (v["src"] == "math500") != (subset == "math500"):
                continue
            if v["S0"] and not v["S1"]:
                out.append({"draw": d, "path": os.path.relpath(p, ROOT), "key": v["ukey"][:80], "pred": v["pred"], "gt": v["gt"],
                            "S2": v["S2"], "S3": v["S3"], "src": v["src"]})
    return out


def classify_all():
    res = collections.OrderedDict()
    seen = set()
    for t, arms in REG.items():
        for a, ent in arms.items():
            ent2 = [(d, p) for d, p in ent if p not in seen]
            seen |= {p for _, p in ent}
            rows = judge_rows(ent2, "other")
            if not rows:
                continue
            by = collections.defaultdict(list)
            for r in rows:
                by[classify(r["pred"], r["gt"], r["src"])].append(r)
            res[f"{t}/{a}"] = {c: {"count": len(v), "examples": [{"pred": x["pred"][:160], "gt": x["gt"][:160], "draw": x["draw"]}
                                                                for x in v[:3]]} for c, v in sorted(by.items())}
    return res


# Manual reading of the Math500 sample (key = sha1 of pred||gt, first 10 hex). Filled in after reading
# the sample this script prints; labels: eq (clearly equivalent), wrong (clearly wrong), unclear.
MANUAL = {
    "ba103860f0": "eq",
    "bc1c3178a1": "eq",
    "7f8c7ad36d": "wrong",
    "058a241ae4": "eq",
    "4df95b1399": "eq",
    "c5a1899546": "eq",
    "05c7db4b54": "eq",
    "2c13bc9d20": "eq",
    "0b5cac5e10": "eq",
    "b8c1fe990c": "eq",
    "9f53b5883a": "eq",
    "f2aa3c5ae9": "eq",
    "9bcf97ba70": "eq",
    "4a02017f00": "eq",
    "a3a4a3a27e": "eq",
    "716f8e4cea": "wrong",
    "1c9608063c": "unclear",
    "085a4ff8d7": "wrong",
    "49179d3f85": "wrong",
    "48b8f0b7fa": "eq",
    "88a19d8228": "eq",
    "ef47da0932": "wrong",
    "15dd08976a": "eq",
    "edf2a6c6fc": "eq",
    "03d64e8eb5": "eq",
    "7e50dd1e59": "unclear",
    "d3e9f765ad": "wrong",
    "6d127da1b1": "unclear",
    "280a3cc51d": "eq",
    "653167c69c": "eq",
    "5123a18550": "eq",
    "826064a728": "eq",
    "e29e8713bd": "eq",
    "62bd09953e": "eq",
    "415c38369e": "eq",
    "23e6c21890": "eq",
    "137b5bf3eb": "eq",
    "587fe2f82d": "eq",
    "08c6ddc4ca": "eq",
    "ba5d056197": "eq",
    "8a1ff50e2f": "eq",
    "6ac45c513f": "eq",
    "cce4aefbe1": "unclear",
    "a7fe250b8f": "eq",
    "cbcb08cb54": "wrong",
    "99b10b8534": "eq",
    "9866e9369d": "eq",
    "5f78beff7d": "eq",
    "161dca2d3b": "wrong",
    "5a06feb10e": "unclear",
    "99423affcd": "eq",
    "e690f23020": "wrong",
    "839ac3ed76": "eq",
    "5439d85c00": "eq",
    "0b76ba5987": "wrong",
    "46c3870269": "eq",
    "16ae8c259f": "eq",
    "796773410a": "eq",
    "18f31a67b3": "wrong",
    "cbb79587b6": "unclear",
}


def h(pred, gt):
    return hashlib.sha1((pred + "||" + gt).encode()).hexdigest()[:10]


def math500_sample(k=60):
    pools = collections.OrderedDict()
    seen = set()
    for t, arms in REG.items():
        for a, ent in arms.items():
            ent2 = [(d, p) for d, p in ent if p not in seen]
            seen |= {p for _, p in ent}
            rows = judge_rows(ent2, "math500")
            if rows:
                pools[f"{t}/{a}"] = rows
    rng = random.Random(0)
    for v in pools.values():
        rng.shuffle(v)
    picked, used = [], set()
    names = list(pools)
    rng.shuffle(names)
    idx = {n: 0 for n in names}
    while len(picked) < k and any(idx[n] < len(pools[n]) for n in names):
        for n in names:
            while idx[n] < len(pools[n]):
                r = pools[n][idx[n]]
                idx[n] += 1
                hh = h(r["pred"], r["gt"])
                if hh in used:
                    continue
                used.add(hh)
                picked.append({"arm": n, "draw": r["draw"], "pred": r["pred"], "gt": r["gt"], "S2": r["S2"], "hash": hh,
                               "manual": MANUAL.get(hh, "unlabelled")})
                break
            if len(picked) >= k:
                break
    total = sum(len(v) for v in pools.values())
    distinct = len({h(r["pred"], r["gt"]) for v in pools.values() for r in v})
    return {"pool_rows": total, "pool_distinct_pred_gt": distinct, "arms_with_judge_rows": len(pools), "sample": picked,
            "manual_counts": dict(collections.Counter(p["manual"] for p in picked))}


# ======================================================================================
# What changes between modes
# ======================================================================================
def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        if {"diff", "lo", "hi", "p"} <= set(a) and {"diff", "lo", "hi", "p"} <= set(b):
            out.append((path, a, b))
            return
        for k in a:
            if k in b:
                walk(a[k], b[k], path + [str(k)], out)


def sig(r):
    return r["lo"] > 0 or r["hi"] < 0


def changes(R0, R1):
    pairs = []
    walk(R0, R1, [], pairs)
    flagged = []
    for path, a, b in pairs:
        why = []
        sa = (a["diff"] > 0) - (a["diff"] < 0)
        sb = (b["diff"] > 0) - (b["diff"] < 0)
        if sa != sb:
            why.append("sign")
        if sig(a) != sig(b):
            why.append("interval excludes zero: %s -> %s" % (sig(a), sig(b)))
        if a.get("holm_p") is not None and b.get("holm_p") is not None and (a["holm_p"] < 0.05) != (b["holm_p"] < 0.05):
            why.append("Holm p<0.05: %s -> %s" % (a["holm_p"] < 0.05, b["holm_p"] < 0.05))
        elif a.get("holm_p") is None and (a["p"] < 0.05) != (b["p"] < 0.05):
            why.append("McNemar p<0.05: %s -> %s" % (a["p"] < 0.05, b["p"] < 0.05))
        if why:
            flagged.append({"path": "/".join(path), "why": why, "S0": dstr(a), "S1": dstr(b),
                            "S0_p": a.get("holm_p", a["p"]), "S1_p": b.get("holm_p", b["p"])})
    return {"contrasts_compared": len(pairs), "flagged": flagged}


# ======================================================================================
# Formatting
# ======================================================================================
def dstr(r):
    if r is None:
        return "–"
    return f"{r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ms(x, p=3):
    if not x:
        return "–"
    m, hw = x
    return f"{m:.{p}f}±{hw:.{p}f}" if hw else f"{m:.{p}f}"


def tr(r, holm=True):
    if r is None:
        return "–"
    hp = r.get("holm_p")
    s = f"{dstr(r)} ({r['num']:+d}/{r['n']}, {r['wins']}/{r['losses']}, p {pstr(r['p'])}"
    if holm and hp is not None:
        s += f", Holm {pstr(hp)}"
    return s + ")"


def main():
    t0 = dt.datetime.now()
    R = {}
    for m in MODES:
        R[m] = run_mode(m)
        if m == "S0":
            register_main(R[m]["main"])
            register_late()
            order = ["main/", "T2/", "T3", "T4", "E4", "M1/", "M2/", "M4/", "E2/", "families/", "external/", "filelog/", "tableqa", "misc/"]
            keys = sorted(REG, key=lambda t: next(i for i, o in enumerate(order) if t.startswith(o)))
            for t in keys:
                REG.move_to_end(t)
    # arm tables (a)
    arms = collections.OrderedDict()
    for t, d in REG.items():
        arms[t] = collections.OrderedDict()
        for a, ent in d.items():
            arms[t][a] = {"runs": [{"draw": dd, "path": os.path.relpath(p, ROOT)} for dd, p in ent],
                          **{m: arm_stats(ent, m) for m in MODES}, "judge": judge_counts(ent)}
    cls = classify_all()
    m5 = [(f"{t}/{a}", v["judge"].get("judge_math500", 0)) for t in ("main/generator", "main/held-out")
          for a, v in arms[t].items() if v["S0"]["n"] == 1000]
    vals = sorted(x for _, x in m5)
    syn = []
    for t, a, nm in (("main/held-out", "never", "held-out never-expose (r1p-7b / r1prep-7b no-tool)"), ("T3", "relay", "r1-7b-relay"),
                     ("main/held-out", "ours", "held-out AgentRT (r1p-7b-direct)"), ("main/generator", "unforced", "generator unforced (r1-sjson-unforced)")):
        v = arms[t][a]
        syn.append(f"{nm}: judge accepted {v['judge'].get('judge_other', 0)} / S0 solved {v['S0'].get('pos_solved')} / {v['S0'].get('pos_n')} exact-computation requests")
    leads = {"m500_arms": len(vals), "m500_min": vals[0], "m500_max": vals[-1], "m500_median": st.median(vals),
             "m500_below41": ", ".join(f"{n} {x}" for n, x in m5 if x < 41) or "none", "m500_per_arm": dict(m5),
             "synthetic": "; ".join(syn) + "."}
    samp = math500_sample()
    ch = {m: changes(R["S0"], R[m]) for m in ("S1", "S2", "S3")}
    # regression against the saved December outputs (S0 must reproduce them)
    regress = []
    try:
        saved = json.load(open(os.path.join(NOTES, "main_tables.json"), encoding="utf-8"))["results"]
        for w in ("generator", "held-out"):
            for k, row in saved[w]["rows"].items():
                mine = R["S0"]["main"][w]["rows"].get(k)
                if mine is None or mine["solved"] != row["solved"] or mine["n"] != row["n"]:
                    regress.append(f"{w} {k}: saved {row['solved']}/{row['n']} vs S0 {mine and mine['solved']}")
            for b, r in saved[w]["tests"]["ours_minus_baseline"]["all"].items():
                mr = R["S0"]["main"][w]["tests"]["ours_minus_baseline"]["all"][b]
                if abs(mr["diff"] - r["diff"]) > 1e-9 or abs(mr["lo"] - r["lo"]) > 1e-9 or abs(mr["hi"] - r["hi"]) > 1e-9:
                    regress.append(f"{w} ours-{b}: saved {dstr(r)} vs S0 {dstr(mr)}")
    except Exception as e:  # noqa: BLE001
        regress.append(f"could not compare with main_tables.json: {e}")
    try:
        late = json.load(open(os.path.join(NOTES, "late_numbers.json"), encoding="utf-8"))
        for sec, keyp in (("T3", ("paired", "relay_minus_direct", "all")), ("T3", ("paired", "preexec_minus_direct", "all")),
                          ("E4", ("paired", "ours_minus_unforced")), ("T4", ("ours_minus", "unforced", "all"))):
            a, b = late[sec], R["S0"]["late"][sec]
            for kk in keyp:
                a, b = a[kk], b[kk]
            if abs(a["diff"] - b["diff"]) > 1e-9 or abs(a["lo"] - b["lo"]) > 1e-9:
                regress.append(f"{sec} {'/'.join(keyp)}: saved {dstr(a)} vs S0 {dstr(b)}")
    except Exception as e:  # noqa: BLE001
        regress.append(f"could not compare with late_numbers.json: {e}")
    dump = {"generated": t0.isoformat(timespec="seconds"),
            "rules": {"S0": "recorded score >= 1", "S1": "RC._exact_match(RC._extract_final_answer(extracted_output), str(json.loads(ground_truth)))",
                      "S2": "S1; on Math500 rows S1 or verify_agentrt_math_full.sympy_equivalent (SymPy, no LaTeX parsing)",
                      "math_verify_installed": MATH_VERIFY},
            "sanity": {**dict(SANITY), "examples": SANITY_EX}, "regression_vs_saved_S0": regress,
            "not_covered": NOT_COVERED, "arms": arms, "results": R, "judge_classes_non_math500": cls,
            "math500_sample": samp, "changes": ch, "leads": leads}
    os.makedirs(os.path.dirname(JSON_PATH), exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(M.jsonable(dump), f, indent=1, ensure_ascii=False, default=str)
    write_md(dump)
    print(f"rows scored {SANITY['rows']}; S1 true with score<1: {SANITY['s1_true_score_below_1']}; "
          f"0<score<1: {SANITY['score_strictly_between_0_and_1']}; regression issues: {len(regress)}")
    print("wrote", os.path.relpath(JSON_PATH, ROOT))
    print("wrote", os.path.relpath(MD_PATH, ROOT))
    return 0


# ======================================================================================
# Markdown
# ======================================================================================
NOT_COVERED_TEXT = [
    "When2Tool (results/when2tool_e1_spark2, Qwen3-4B): the scoring path was not checked; not covered.",
    "ToolRL / SMART (trained-toolrl-s1, trained-smart-s1): there is no matching smoke_* directory under results/ on this machine; not covered.",
    "file/log held-out 4096-context group (filelog-para-qwen25-7b): the manuscript's 0.100 uses the 8k group; not covered.",
    "census (results/census): only counts parser takeovers and gate decisions, does not go through score, out of scope.",
    "API QA (smoke_agentrt_apiqa..., Qwen2.5-1.5B): no manuscript citation found; not covered.",
    "September tab:main / tab:paraphrase prefixes (e2-7b, e2p-7b, sjson-unforced, abl-notmpl, etc.): the revised main tables now use December runs, so only December is covered; "
    "September 7B appears only in the M5 headroom regression and in misc/stacking. The Qwen2.5-7B block of tab:families is covered by the December M5 runs (the September block was not recomputed separately).",
]

COLS = MODES


def hdr(first, extra=()):
    cs = [first, *extra, *COLS]
    return ["| " + " | ".join(cs) + " |", "|" + "---|" * len(cs)]


def write_md(D):
    R = D["results"]
    late = lambda m, *ks: _dig(R[m]["late"], ks)  # noqa: E731
    L_ = ["# Strict scoring (without the LLM judge)", "",
          f"- Generated: {D['generated']}. Produced by `scripts/rescore_exact_match.py`; rerunning overwrites it, do not edit by hand. Reads results/ only, no model calls, no network.",
          "- **S0** = recorded score >= 1 (the manuscript's current rule).",
          "- **S1** = only the project's own `_extract_final_answer` + `_exact_match` (the reference answer first goes through json.loads, same as verify_score), no judge.",
          "- **S2** = S1; on Math500 plus SymPy equivalence (`verify_agentrt_math_full.sympy_equivalent`)."
          f"Math-Verify is {'installed' if D['rules']['math_verify_installed'] else '**not installed**'} in .venv312, as requested it was not installed, "
          "so S2 cannot read LaTeX and only adds plain-text equivalence; in practice it adds only a handful of rows over S1.",
          "- **S3** (an additional rule, function `equiv`) = S2, plus two kinds of answers that are written differently but have exactly the same value: "
          "(1) on exact-computation requests such as the mixed workload, the prediction is a plain numeric literal (including \\dfrac{a}{b}) exactly equal to the reference; sums, a_{n}, 2^{k} and other unevaluated expressions and floating-point approximations do not count; "
          "(2) on the two external benchmarks (DM Mathematics, TabMWP): Yes/No vs True/False, thousands commas, base subscripts, `a and b` lists, units after numbers, "
          "expressions whose SymPy-simplified difference is 0 (`5h + 5` vs `5*h + 5`), and floating-point tails with relative error < 1e-9; "
          "(3) on Math500 only notation normalization (\\dfrac->\\frac, degree sign, %, $, trailing \\text{ unit}, (C) option letter, `x =` / `x \\in` prefix, "
          "thousands separator, \\sqrt2->\\sqrt{2}, numeric \\frac{a}{b}->a/b, subscript braces), counted only if the strings are equal after normalization; "
          "on the 60 hand-checked samples in section 7 it recovers about 3/4 of the 43 equivalent ones, and recovers none of the 11 wrong and 6 unclear ones."
          "Reason: the reference answers of these two external benchmarks look like `-8/488735`, `True`, `5*h + 5`, `1,522.81`, so S1 marks many correct answers wrong "
          "(`_normalize_list` also treats `1,522.81` as a two-element list), see section 6.",
          "- Statistics follow make_r1_tables / make_r1_late_numbers (their functions are imported directly, only the `ok` returned by `analyze_paired_requests.load` is replaced): "
          "within the same draw, pair by user message; cluster bootstrap over distinct requests, 10000 resamples, seed 0; exact McNemar on first occurrence, Holm; difference is in points, computed from raw counts; "
          "accuracy is the draw mean +/- 95% Student-t half-width. September families / external use load_run / summary / paired from make_r1_late_numbers.", ""]
    s = D["sanity"]
    L_ += ["## 1. Sanity checks", "",
           f"- Rows scanned (all covered run files, counted per file): {s.get('rows', 0)}.",
           f"- Rows where S1 is true but the recorded score < 1: **{s.get('s1_true_score_below_1', 0)}** (no exceptions).",
           f"- Rows with 0 < score < 1: **{s.get('score_strictly_between_0_and_1', 0)}**; score > 1: {s.get('score_above_1', 0)}.",
           "- The same check was also run on all 138,539 rows under results/smoke_* (a temporary script, not in this file), again 0 exceptions and 0 fractional scores.",
           "- S0 reproduces the saved December numbers (per-row solved counts in main_tables.json and the intervals of AgentRT minus the ten baselines; spot checks of T3/T4/E4 in late_numbers.json): "
           + ("**all consistent**." if not D["regression_vs_saved_S0"] else "discrepancies: " + "; ".join(D["regression_vs_saved_S0"])), ""]
    L_ += ["## 2. Coverage", "", "Covered tables (every arm is in section 4): " + ", ".join(f"`{t}`" for t in D["arms"]) + ".", "",
           "Mapping: `main/*` = the two December main tables (including the four parser-first arms, the two neutral prompt arms, and the without-execution-guards arm); `T2` component ablation; `T3` routing (relay / copy / direct); "
           "`T4` model-paraphrased wording; `E4` DM Mathematics computation module; `M1` neutral prompt comparison on other models; `M2` December-corrected Self-Debugging; `M4` Qwen2.5-1.5B; "
           "`E2` load sweep; `families/*` the five other models of tab:families and tab:headroom (September); `external/*` tab:external (September); "
           "`filelog/*` and `tableqa` are the single 100-request runs cited in §ablation/§c2; `misc/*` is the generation-limit sweep (draw 1) and the stacking-fix run.", "", "Not covered:"]
    L_ += [f"- {x}" for x in NOT_COVERED_TEXT] + [""]

    # ---- headline
    L_ += ["## 3. Headline of the two main tables (S0 vs S1)", "", "| wording | row | S0 accuracy | S1 accuracy | S0 solved | S1 solved | judge accepted Math500 / exact-computation |", "|---|---|---|---|---|---|---|"]
    for w in ("generator", "held-out"):
        for k in ("ours", "unforced", "never", "pf_never"):
            a = D["arms"][f"main/{w}"][k]
            L_.append(f"| {w} | {M.PLAIN[k]} | {ms(a['S0']['acc'])} | {ms(a['S1']['acc'])} | {a['S0']['solved']}/{a['S0']['n']} | {a['S1']['solved']} | "
                      f"{a['judge'].get('judge_math500', 0)} / {a['judge'].get('judge_other', 0)} |")
    L_ += ["", "| wording | AgentRT − unforced (all requests) | S0 | S1 | S2 |", "|---|---|---|---|---|"]
    for w in ("generator", "held-out"):
        L_.append(f"| {w} | | " + " | ".join(tr(R[m]["main"][w]["tests"]["ours_minus_baseline"]["all"]["unforced"]) for m in ("S0", "S1", "S2")) + " |")
    L_.append("")
    lv = D["leads"]
    L_ += ["### Check of the main analysis leads", "",
           f"- Math500 judge acceptances per arm, over 1,000 requests per arm (5 draws × 200): the main tables have {lv['m500_arms']} arms in total for both wordings, range {lv['m500_min']}–{lv['m500_max']}, median {lv['m500_median']}."
           f"Arms below 41: {lv['m500_below41']}. So 'each arm 41–49' does not hold: arms that expose tools and often write tool calls (always-expose, forced schema, neutral prompt tools shown) have only about 29–37.",
           f"- On exact-computation requests: {lv['synthetic']}", ""]

    # ---- arms
    L_ += ["## 4. Accuracy per arm (a)", "",
           "Accuracy, No tool (Math500) and Tool (exact-computation; all requests for external benchmarks) are draw mean ± 95% t half-width; solved is the total over draws."
           "judge = rows where S0 is true and S1 is false (Math500 / other); S3 recovered = rows where S3 is true and S2 is false (different notation, same value).", ""]
    for t, arms in D["arms"].items():
        L_ += [f"### {t}", "",
               "| arm | draw | " + " | ".join(f"{m} accuracy" for m in COLS) + " | S0 No tool | S1 No tool | S0 Tool | S1 Tool | "
               + " | ".join(f"{m} solved" for m in COLS) + " | judge Math500 | judge other | S3 recovered |",
               "|" + "---|" * (2 + len(COLS) + 4 + len(COLS) + 3)]
        for a, v in arms.items():
            j = v["judge"]
            L_.append(f"| {a} | {','.join(v['S0']['draws'])} | " + " | ".join(ms(v[m]['acc']) for m in COLS) + " | "
                      f"{ms(v['S0'].get('neg'))} | {ms(v['S1'].get('neg'))} | {ms(v['S0'].get('pos'))} | {ms(v['S1'].get('pos'))} | "
                      + " | ".join(f"{v[m]['solved']}/{v[m]['n']}" for m in COLS) + " | "
                      f"{j.get('judge_math500', 0)}/{j.get('n_math500', 0)} | {j.get('judge_other', 0)}/{j.get('n_other', 0)} | {j.get('s3_added_other', 0)} |")
        L_.append("")

    # ---- paired
    L_ += ["## 5. Paired differences stated in the manuscript (b)", "", "Format: difference [95% cluster bootstrap CI] (net/pairs, wins/losses, McNemar p, plus Holm p where applicable).", ""]
    for w in ("generator", "held-out"):
        mm = {m: R[m]["main"][w] for m in COLS}
        L_ += [f"### {w} wording: AgentRT minus the ten baselines (all requests, Holm over ten)", ""] + hdr("baseline")
        for b in M.BASE_KEYS:
            L_.append(f"| {M.PLAIN[b]} | " + " | ".join(tr(mm[m]['tests']['ours_minus_baseline']['all'].get(b)) for m in COLS) + " |")
        L_ += ["", "Strongest baseline (highest pooled solved rate among the ten): " + "; ".join(f"{m} {mm[m]['strongest_base']} (ties {mm[m]['strongest_ties']})" for m in COLS) + ".",
               "J/solved saving vs the strongest baseline (mean-of-draws / pooled): " + "; ".join(
                   f"{m} {fx(mm[m]['saving_vs_strongest']['mean_of_draws'])}% / {fx(mm[m]['saving_vs_strongest']['pooled'])}%" for m in COLS) + ".", ""]
        L_ += hdr("contrast")
        for sub in ("all", "math500", "exact"):
            L_.append(f"| AgentRT − parser+never [{sub}] (Holm over four parser arms) | " + " | ".join(tr(mm[m]['tests']['ours_minus_pf'][sub].get('pf_never')) for m in COLS) + " |")
        for b in ("pf_unforced", "pf_react", "pf_selfdebug"):
            L_.append(f"| AgentRT − {M.PLAIN[b]} [all] | " + " | ".join(tr(mm[m]['tests']['ours_minus_pf']['all'].get(b)) for m in COLS) + " |")
        L_.append(f"| attribution chain: {' → '.join(mm['S0']['attribution']['chain'])} (S1: {' → '.join(mm['S1']['attribution']['chain'])}) |" + " |" * len(COLS))
        for k in mm["S0"]["attribution"]["chain"][1:]:
            for sub in ("all", "math500", "exact"):
                L_.append(f"|   increment to {M.PLAIN.get(k, k)} [{sub}] | " + " | ".join(tr(mm[m]['attribution']['incr'].get(k, {}).get(sub), False) for m in COLS) + " |")
        for sub in ("all", "math500", "exact"):
            L_.append(f"|   total AgentRT − never [{sub}] | " + " | ".join(tr(mm[m]['attribution']['total'].get(sub), False) for m in COLS) + " |")
        if mm["S0"]["neutral"].get("draws"):
            for sub in ("math500", "exact", "all"):
                L_.append(f"| neutral prompt: tools shown − tools hidden [{sub}] (draw {','.join(mm['S0']['neutral']['draws'])}) | "
                          + " | ".join(tr(mm[m]['neutral']['visible_minus_hidden'][sub], False) for m in COLS) + " |")
        L_ += ["", "Exposure cost (tool-exposing baseline − never, Math500, Holm over nine):", ""] + hdr("baseline")
        for b in mm["S0"]["tests"]["exposure_penalty_math500"]:
            L_.append(f"| {M.PLAIN.get(b, b)} | " + " | ".join(tr(mm[m]['tests']['exposure_penalty_math500'].get(b)) for m in COLS) + " |")
        L_.append("")
    L_ += ["### T2 component ablation", ""] + hdr("contrast")
    for w in ("generator", "held-out"):
        for c in ("runtime_minus_gate_only", "full_minus_runtime", "full_minus_gate_only"):
            for sub in ("all", "exact"):
                L_.append(f"| {w} {c} [{sub}] | " + " | ".join(tr(late(m, 'T2', w, 'paired', c, sub), False) for m in COLS) + " |")
    L_ += ["", "### T3 routing (generator wording, 5 draws)", ""] + hdr("contrast")
    for c, nm in (("relay_minus_direct", "relay − direct"), ("preexec_minus_direct", "copy(preexec) − direct")):
        for sub in ("all", "exact", "math500"):
            L_.append(f"| {nm} [{sub}] | " + " | ".join(tr(late(m, 'T3', 'paired', c, sub), False) for m in COLS) + " |")
    L_ += ["", "| row | " + " | ".join(f"{m} accuracy" for m in COLS) + " | S0 Tool | S1 Tool | S0 solved | S1 solved |", "|" + "---|" * (1 + len(COLS) + 4)]
    for k in ("direct", "relay", "preexec"):
        a, b = late("S0", "T3", "rows", k), late("S1", "T3", "rows", k)
        L_.append(f"| {k} | " + " | ".join(ms(late(m, 'T3', 'rows', k, 'acc')) for m in COLS) + f" | {ms(a['pos'])} | {ms(b['pos'])} | {a['solved']} | {b['solved']} |")
    L_ += ["", "### T4 model-paraphrased wording (draws 1–3): AgentRT minus five baselines (all requests, Holm over five)", ""] + hdr("baseline")
    for b in ("never", "always", "react", "selfdebug", "unforced"):
        L_.append(f"| {b} | " + " | ".join(tr(late(m, 'T4', 'ours_minus', b, 'all')) for m in COLS) + " |")
    L_ += ["", "T4 strongest baseline: " + "; ".join(f"{m} {late(m, 'T4', 'strongest_baseline')} (ties {late(m, 'T4', 'strongest_ties')})" for m in COLS) + ".", ""]
    L_ += ["### E4 DM Mathematics computation module (ext_dmmathc, draws 1–3): seven paired contrasts", "",
           "Note that S1 is unusable on this benchmark (format issue, see section 6); use S0 vs S3.", ""] + hdr("contrast")
    for c in (late("S0", "E4", "paired") or {}):
        L_.append(f"| {c} | " + " | ".join(tr(late(m, 'E4', 'paired', c), False) for m in COLS) + " |")
    L_ += ["", "| row | " + " | ".join(f"{m} accuracy" for m in COLS) + " |", "|" + "---|" * (1 + len(COLS))]
    for k in (late("S0", "E4", "rows") or {}):
        L_.append(f"| {k} | " + " | ".join(ms(late(m, 'E4', 'rows', k, 'acc')) for m in COLS) + " |")
    L_ += ["", "### M1 neutral prompt comparison on other models: tools shown − tools hidden", ""] + hdr("model")
    for tag in ("llama31-8b", "qwen38-27b"):
        for sub in ("math500", "exact", "all"):
            L_.append(f"| {tag} [{sub}] | " + " | ".join(tr(late(m, 'M1', tag, 'visible_minus_hidden', sub), False) for m in COLS) + " |")
    L_ += ["", "### M2 December-corrected Self-Debugging vs the other September tool-exposing baselines", ""] + hdr("model")
    for tag, _ in FAM:
        L_.append(f"| {tag} | " + " | ".join(
            f"September strongest={late(m, 'M2', tag, 'strongest_september_exposing')}; December SD strongest={late(m, 'M2', tag, 'december_selfdebug_is_strongest')}" for m in COLS) + " |")
    L_ += ["", "### M5 Qwen2.5-7B (December generator wording, 5 draws) families / headroom rows", ""] + hdr("quantity")
    L_.append("| strongest tool-exposing baseline | " + " | ".join(str(late(m, "M5", "strongest_exposing")) for m in COLS) + " |")
    L_.append("| margin (AgentRT − strongest, points) | " + " | ".join(fx(late(m, "M5", "headroom", "margin_points")) for m in COLS) + " |")
    L_.append("| headroom K/n (range over draws, %) | " + " | ".join(
        f"{100 * late(m, 'M5', 'headroom', 'headroom_min'):.1f}–{100 * late(m, 'M5', 'headroom', 'headroom_max'):.1f}" for m in COLS) + " |")
    L_.append("| always − never, Math500 | " + " | ".join(tr(late(m, "M5", "always_minus_never_math500_paired"), False) for m in COLS) + " |")
    L_.append("")
    L_ += ["### tab:families / tab:headroom, five other models (September, draws 1–3)", "",
           "margin = AgentRT mean accuracy − strongest tool-exposing baseline mean accuracy (rule of make_family_table: highest mean among always / ReAct / Self-Debugging / forced / unforced); the pair is AgentRT − that strongest baseline (all requests); headroom = range over draws of K/n against the strongest baseline.", "",
           "| model | " + " | ".join(f"{m} strongest / margin / pair / headroom%" for m in COLS) + " |", "|" + "---|" * (1 + len(COLS))]
    for tag, lab in FAM:
        cells = []
        for m in COLS:
            f = R[m]["families"][tag]
            cells.append(f"{f['strongest_exposing']} / {f['margin_points']:+.1f} / {dstr(f['margin_paired']['all'])} / "
                         f"{100 * f['headroom']['headroom_min']:.1f}–{100 * f['headroom']['headroom_max']:.1f}")
        L_.append(f"| {lab} | " + " | ".join(cells) + " |")
    L_ += ["", "Pairs of relay (model forwards the script) and copy (model copies the result) against direct in families (all / exact-computation):", ""] + hdr("model / contrast")
    for tag, lab in FAM:
        for c in ("relay", "copy"):
            for sub in ("all", "exact"):
                L_.append(f"| {lab} {c} − direct [{sub}] | " + " | ".join(dstr(R[m]['families'][tag]['relay_copy'][c][sub]) for m in COLS) + " |")
    L_.append("")
    L_ += ["### tab:external (September, ext_dmmath / ext_tabmwp, draws 1–3)", "", "S1 is unusable on these two benchmarks (format issue, see section 6); use S0 vs S3.", ""] + hdr("benchmark / quantity")
    for b in EXT:
        ee = {m: R[m]["external"][b] for m in COLS}
        for k in ee["S0"]["rows"]:
            L_.append(f"| {b} {k} accuracy | " + " | ".join(ms(ee[m]['rows'][k]['acc']) for m in COLS) + " |")
        for c in ee["S0"]["paired"]:
            L_.append(f"| {b} {c} | " + " | ".join(tr(ee[m]['paired'][c], False) for m in COLS) + " |")
        for k in ("always", "unforced"):
            L_.append(f"| {b} headroom against {k} (points) / upper bound | " + " | ".join(
                f"{ee[m]['ceiling'][k]['headroom_mean_points']:.1f} / {ee[m]['ceiling'][k]['ceiling_mean']:.3f}" for m in COLS) + " |")
        L_.append(f"| {b} on AgentRT-exposed requests: rescued/broken (vs never; the manuscript's 43/37 are wins/losses over all requests, see ours_minus_never above) | "
                  + " | ".join(f"{ee[m]['ours_exposed_rescued_vs_never']}/{ee[m]['ours_exposed_broken_vs_never']}" for m in COLS) + " |")
        L_.append(f"| {b} AgentRT takeover / of which solved | " + " | ".join(f"{ee[m]['ours_takeover']}/{ee[m]['ours_takeover_ok']}" for m in COLS) + " |")
        if ee["S0"]["filelog_takeover"]:
            L_.append(f"| {b} file/log parser arm takeover / of which solved (make_external_table.is_takeover) | "
                      + " | ".join(f"{ee[m]['filelog_takeover']['takeover']}/{ee[m]['filelog_takeover']['takeover_ok']}" for m in COLS) + " |")
    L_ += ["", "### file/log and TableQA (single 100 requests)", "", "| group | arm | " + " | ".join(f"{m} solved" for m in COLS) + " |", "|" + "---|" * (2 + len(COLS))]
    for t in FILELOG:
        for v in FILELOG[t][1]:
            L_.append(f"| {t} | {v} | " + " | ".join(f"{R[m]['filelog_tableqa'][t]['solved'][v]}/{R[m]['filelog_tableqa'][t]['n'][v]}" for m in COLS) + " |")
    L_ += ["", "No judge acceptance on file/log and TableQA (S0 = S1).", "",
           "### Other single-draw runs (generation-limit sweep draw 1; stacking fix)", ""] + hdr("run")
    for k in R["S0"]["misc"]:
        L_.append(f"| {k} | " + " | ".join(f"{R[m]['misc'][k]['solved']}/{R[m]['misc'][k]['n']}" for m in COLS) + " |")
    L_.append("")

    # ---- classification
    L_ += ["## 6. Classification of judge-accepted answers on non-Math500 requests (c)", "",
           "Rules (in order): truncated_prefix = after removing whitespace, commas and ellipses the prediction is a plain number and a proper prefix of the reference's digit string; "
           "notation_only = the value or expression is exactly the same as the reference and only the notation differs (\\dfrac, thousands comma, Yes/True, base subscript, SymPy-equal polynomials, etc.; on exact-computation requests only plain numeric literals count), so the judge was right; "
           "float_rounding = the numeric literal differs from the reference by relative error < 1e-9 but is not exactly equal (e.g. 3919.9999999999995 vs 3920); "
           "unevaluated_expression = the reference is a number or list of numbers while the prediction contains a LaTeX command, letters, ^, _, ! or operators between digits (except plain \\frac{a}{b}); everything else is other."
           "When the same run file appears in several tables it is counted only under the arm where it first appears.", "",
           "| arm | truncated_prefix | notation_only | float_rounding | unevaluated_expression | other |", "|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for a, c in D["judge_classes_non_math500"].items():
        L_.append(f"| {a} | " + " | ".join(str(c.get(k, {}).get('count', 0)) for k in ("truncated_prefix", "notation_only", "float_rounding", "unevaluated_expression", "other")) + " |")
        for k, v in c.items():
            tot[k] += v["count"]
    L_ += ["| total | " + " | ".join(str(tot[k]) for k in ("truncated_prefix", "notation_only", "float_rounding", "unevaluated_expression", "other")) + " |", ""]
    for cl in ("truncated_prefix", "notation_only", "float_rounding", "unevaluated_expression", "other"):
        ex = [(a, e) for a, c in D["judge_classes_non_math500"].items() for e in c.get(cl, {}).get("examples", [])]
        L_ += [f"**{cl}** examples (first 3 per arm, the first 12 are listed here; all are in judge_classes_non_math500 in the JSON):", ""]
        for a, e in ex[:12]:
            if cl == "truncated_prefix":
                L_.append(f"- `{a}` d{e['draw']}: prediction has {len(_digits(e['pred']))} digits, reference has {len(_digits(e['gt']))} digits, the prediction is the first {len(_digits(e['pred']))} digits of the reference"
                          f" (`{short(e['pred'], 24)}`)")
            else:
                L_.append(f"- `{a}` d{e['draw']}: prediction `{short(e['pred'])}`; reference `{short(e['gt'])}`")
        L_.append("")

    # ---- Math500 sample
    S = D["math500_sample"]
    L_ += ["## 7. Sample of judge-accepted answers on Math500 (d)", "",
           f"Pool: {S['pool_rows']} rows ({S['pool_distinct_pred_gt']} distinct prediction/reference pairs) from {S['arms_with_judge_rows']} arms. "
           "Drawn round-robin over arms, shuffled within each arm with random.Random(0), each prediction/reference pair taken once, 60 in total. The last column is my judgment after reading each one: "
           "eq = clearly equivalent, wrong = clearly wrong, unclear = cannot tell (the judgments are in the script's MANUAL dict, keyed by the first 10 hex digits of the sha1 of prediction||reference).", "",
           f"**Manual judgment counts: {S['manual_counts']}**", "",
           "| # | arm | draw | prediction | reference | judgment |", "|---|---|---|---|---|---|"]
    for i, x in enumerate(S["sample"], 1):
        L_.append(f"| {i} | {x['arm']} | {x['draw']} | `{short(x['pred'], 90)}` | `{short(x['gt'], 60)}` | {x['manual']} |")
    L_.append("")

    # ---- changes
    L_ += ["## 8. Changed conclusions (e)", "", CONCLUSIONS, "",
           "### 8.1 Automatic comparison: S0 → S1, all paired differences whose direction, whether the interval contains 0, or significance (Holm where available, else McNemar) changed", "",
           f"Compared {D['changes']['S1']['contrasts_compared']} paired differences, changed: {len(D['changes']['S1']['flagged'])}"
           f" (S2: {len(D['changes']['S2']['flagged'])}; S3: {len(D['changes']['S3']['flagged'])})."
           "Most S1 changes on the external benchmarks (external/*, E4) are format artifacts; go by S3 in 8.2.", "",
           "| location | change | S0 | S1 | S0 p | S1 p |", "|---|---|---|---|---|---|"]
    for f in D["changes"]["S1"]["flagged"]:
        L_.append(f"| {f['path']} | {'; '.join(f['why'])} | {f['S0']} | {f['S1']} | {pstr(f['S0_p'])} | {pstr(f['S1_p'])} |")
    L_ += ["", "### 8.2 Changed from S0 → S3 (go by this for external benchmarks)", "", "| location | change | S0 | S3 | S0 p | S3 p |", "|---|---|---|---|---|---|"]
    for f in D["changes"]["S3"]["flagged"]:
        L_.append(f"| {f['path']} | {'; '.join(f['why'])} | {f['S0']} | {f['S1']} | {pstr(f['S0_p'])} | {pstr(f['S1_p'])} |")
    L_ += ["", "## How to regenerate", "", "```", ".venv312/bin/python scripts/rescore_exact_match.py", "```",
           "About 2–3 minutes; reads only results/ and data/, writes only this md and `exact_match.json`.", ""]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


def _dig(x, ks):
    for k in ks:
        if x is None or not isinstance(x, dict) or k not in x:
            return None
        x = x[k]
    return x


CONCLUSIONS = """Conservative judgment: only list conclusions that really changed under strict scoring and are not notation artifacts (S1 changed and S3 also changed, or the judge-accepted answer was confirmed wrong by hand). Numbers are in 8.1 / 8.2.

1. **The main-table headline is unchanged.** Under both wordings AgentRT is still above all ten baselines and the strongest baseline is still unforced; AgentRT − unforced generator +10.0 → +10.7, held-out +8.8 → +8.7, intervals exclude 0 in both; the J/solved saving, the attribution chain, and the direction and significance of AgentRT − parser+never are all unchanged. Absolute accuracy of the arms drops by about 4–6 points across the board (the judge adds credit to every arm on exact-computation requests and Math500), so **every sentence that states an absolute accuracy must name the scoring rule**, or switch to the strict-scoring numbers.
2. **T3 relay − direct goes from "no difference" to significantly worse**: S0 −0.5 [−1.6, +0.5] n.s. → S1 −3.7 [−5.3, −2.2], S3 −3.8, p<0.001; relay on the Tool subset 0.980 → 0.873. The reason is that all 32 judge acceptances of relay are truncated prefixes. The statement "relay and direct have the same accuracy" **can no longer be used**. copy − direct is unchanged (−2.9 → −2.8).
3. **E4 (DM Math hard problems) AgentRT − always** under S3 goes from +4.6 [+0.8, +8.4] to +3.2 [−0.7, +7.1], no longer significant; the direction is unchanged. The other six E4 contrasts keep direction and significance under S3 (the flips under S1 are notation artifacts).
4. **M2: the improvement of the December Mistral self-debug over September** is no longer significant (all: +4.2 → S1 +2.3 / S3 +2.5, interval touches 0; exact-computation subset +8.3 → 0). The September Mistral improvement mostly came from judge acceptances.
5. **M4 (Qwen2.5-1.5B)**: the judge at 1.5B accepts many clearly wrong answers (AgentRT 0.550 → 0.475, self-debug 0.410 → 0.315), and all December-vs-September differences shrink to 0. **Absolute accuracy** of small models must be re-reported under strict scoring.
6. **Marginal significance on the generator Math500 subset** swings with the rule: the unforced exposure penalty becomes significant under S1/S3 (Holm 0.064 → 0.031 / 0.049); AgentRT − selfdebug and AgentRT − fewshot lose Holm significance under S1 but keep it under S3 (a notation artifact). Under the held-out wording the exact-computation subset ours − pf_react becomes significant under both S1/S3 (−4.7, Holm 0.049). The T2 held-out runtime − gate_only McNemar p goes 0.031 → 0.064 under S1. These **should not be written up as robust conclusions**; if the manuscript cites them, add a note that they vary with the scoring rule.
7. **Five-model families**: direction and significance of the margins are unchanged under S3; Qwen3.8-27B goes from "behind forced −4.3, significant" under S1 to "+1.2, not significant", a notation artifact caused by the forced arm writing \\dfrac a lot, and it is still −3.7 [−6.5, −0.8] under S3. Qwen3-8B relay − direct goes from −2.2 to S1 −6.7 / S3 −3.2, so the cost of relay is larger than the manuscript says.
8. **S1 on the external benchmarks (tab:external) does not hold**: the notation of the reference answers (`True`, `-8/488735`, `1,522.81`) makes exact match misjudge many answers, so S3 is the reference. Under S3 the direction of the DM Math and TabMWP conclusions is unchanged (DM Math ours − unforced +5.1 → +6.7; always − never −17.2 → −16.7). DM Math "rescued 43, broken 37" is 48 / 39 under S3; the numbers must be updated or the scoring rule noted.
9. In the manuscript the generator file/log unforced = 0.280, which disagrees with 22/100 = 0.220 for strict-json and agrees with no-tool, probably a copied wrong column. This is unrelated to the scoring rule, but should be checked."""


def fx(x, p=1):
    return "–" if x is None else f"{x:.{p}f}"


def short(s, n=70):
    s = str(s).replace("|", "\\|").replace("\n", " ").replace("`", "'")
    return s if len(s) <= n else s[:n] + f"…(+{len(s) - n})"


if __name__ == "__main__":
    raise SystemExit(main())
