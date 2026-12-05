#!/usr/bin/env python3
"""Per-request paired comparisons on the existing logs (R1 plan item B5).

Production version of an earlier prototype script (not distributed). The same request is matched across
runs by its user-message text. The three draws overlap (420 Math500 slots are 320 distinct
problems), so the bootstrap resamples distinct requests (cluster bootstrap, 10,000
resamples, seed 0) and the exact McNemar test uses the first occurrence of each distinct
request. Differences are in points and are computed from raw counts.

Comparisons, each on both wordings:
  [P] every baseline minus never-expose on the Math500 requests (the exposure penalty),
      Holm correction across the baseline family of that wording;
  [Q] AgentRT minus each baseline, on all requests and per subset;
  [R] AgentRT minus the parser->never-expose replay (AgentRT's outcome where its runtime
      answered from the parser, the never-expose outcome otherwise), all and per subset.

    .venv312/bin/python scripts/analyze_paired_requests.py                 # plain text
    .venv312/bin/python scripts/analyze_paired_requests.py --json          # machine-readable
    .venv312/bin/python scripts/analyze_paired_requests.py --latex         # table rows
    .venv312/bin/python scripts/analyze_paired_requests.py --check-reference \
        PROTOTYPE_OUTPUT.txt                                              # regression check
    .venv312/bin/python scripts/analyze_paired_requests.py \
        --set generator.ours=r1-xyz --set generator.base=r1-abc          # re-point at other runs

This module also holds the loaders and the paired statistics that analyze_attribution.py,
analyze_gate_validation.py and analyze_route_costs.py import. It only reads results/ and data/.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import io
import json
import math
import os
import random
import re
import sys
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from _run_paths import eval_results  # noqa: E402

# --------------------------------------------------------------------------------------
# Which runs. Every analysis reads its prefixes from here; --set wording.role=prefix
# re-points one role (e.g. at an r1-* run) without editing the file.
# --------------------------------------------------------------------------------------
SEEDS = ["1", "2", "3"]
OURS = "edgepte-learned-runtime-soft-truncate"
WORDINGS = {
    "generator": {"stem": "e2_mixed", "n": 200,
                  "base": "e2-7b",              # all baselines incl. never/always-expose
                  "unforced": "sjson-unforced",  # variant strict-json
                  "ours": "e2-7b-direct",        # AgentRT, runtime answers parsed requests
                  "noroute": "abl-notmpl",       # AgentRT without the runtime-owned route
                  "noguards": "ablate-direct"},  # variant edgepte-learned-gate, see attribution
    "held-out": {"stem": "e2p_mixed", "n": 200,
                 "base": "e2p-7b",
                 "unforced": "sjsonp-unforced",
                 "ours": "e2p-7b-direct",
                 "noroute": "ablp-notmpl",
                 "noguards": None},
}
# External end-to-end workloads (300 requests per draw, three draws).
EXTERNAL = {
    "DeepMind Mathematics": {"stem": "ext_dmmath", "n": 300, "base": "ext-dmmath-7b",
                             "unforced": "ext-dmmath-7b-sjson-unforced", "ours": "ext-dmmath-7b-direct"},
    "TabMWP": {"stem": "ext_tabmwp", "n": 300, "base": "ext-tabmwp-7b",
               "unforced": "ext-tabmwp-7b-sjson-unforced", "ours": "ext-tabmwp-7b-direct"},
}
# arm name -> (variant, role in WORDINGS)
BASE = [("Always expose", "tool-forced"), ("ReAct", "react"), ("Few-shot", "tool-optional-fewshot"),
        ("Self-debug", "self-debug"), ("Confidence gate", "confidence-gate"), ("Self-route", "self-route"),
        ("Schema forced", "strict-json-guided"), ("PruneTIR", "prunetir")]
ARMS = {"never": ("no-tool", "base"), "unforced": ("strict-json", "unforced"),
        "ours": (OURS, "ours"), "noroute": (OURS, "noroute"), "noguards": ("edgepte-learned-gate", "noguards"),
        **{nm: (v, "base") for nm, v in BASE}}
LABEL = {"never": "Never expose", "unforced": "Schema, unforced", "ours": "AgentRT",
         "noroute": "AgentRT w/o runtime-owned route", "noguards": "AgentRT w/o guards",
         "replay": "Parser -> never-expose replay"}
SUBSETS = [("all", "All requests"), ("math500", "Math500 (tool-negative)"),
           ("exact", "Exact computation")]


def apply_overrides(sets):
    for s in sets or []:
        lhs, val = s.split("=", 1)
        w, role = lhs.split(".", 1)
        table = WORDINGS if w in WORDINGS else EXTERNAL
        if w not in table:
            raise SystemExit(f"--set: unknown wording {w!r}")
        table[w][role] = None if val.lower() in {"", "none"} else val


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def user_full(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def _times(r):
    ts = r.get("time_stats") or {}
    s = ts.get("summary")
    if s:
        return float(s.get("total_llm_inference_seconds") or 0), float(s.get("total_tool_execution_seconds") or 0), False
    p = ts.get("partial_summary") or {}
    return float(p.get("llm") or 0), float(p.get("tool") or 0), True


def run_path(variant, seed, prefix, stem, n=200):
    return eval_results(variant, seed, prefix, n=n, root=os.path.join(ROOT, "results"), stem=stem)


_CACHE = {}


def load(seed, variant, prefix, stem, n=200, with_csv=False):
    """key -> per-request record, in file order. Exactly n distinct requests or a hard error."""
    ck = (seed, variant, prefix, stem, n, with_csv)
    if ck in _CACHE:
        return _CACHE[ck]
    p = run_path(variant, seed, prefix, stem, n)
    rows = [json.loads(line) for line in open(p)]
    csv_rows = None
    if with_csv:
        hits = glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), "samples_*.csv"))
        if len(hits) != 1:
            raise SystemExit(f"{p}: expected one samples_*.csv next to it, found {len(hits)}")
        csv_rows = list(csv.DictReader(open(hits[0])))
        if len(csv_rows) != len(rows):
            raise SystemExit(f"{hits[0]}: {len(csv_rows)} rows vs {len(rows)} in {p}")
    out = {}
    for i, r in enumerate(rows):
        inp = r.get("input") or {}
        feats = inp.get("gate_features") or {}
        llm, tool, failed = _times(r)
        rec = {
            "ok": float(r.get("score") or 0) >= 1.0,
            "takeover": inp.get("agentrt_direct_final_answer_source") == "preexec_exact_compute",
            "gate": inp.get("gate_decision"), "tier": inp.get("agentrt_route_tier"),
            "src": inp.get("data_source"),
            "sys": (r.get("messages") or [{}])[0].get("content", "")[:60],
            "sys_full": (r.get("messages") or [{}])[0].get("content", "") if (r.get("messages") or [{}])[0].get("role") == "system" else "",
            "user": user_full(r.get("messages")),
            "force_tool": feats.get("force_tool"), "learned": feats.get("learned_enable_tool"),
            "prob": feats.get("tool_utility_probability"), "exact_score": feats.get("exact_tool_score"),
            "feats": feats,
            "llm_s": llm, "tool_s": tool, "failed": failed,
            "asst_turns": sum(int(t.get("assistant_turns") or 0) for t in (r.get("turn_record") or {}).values()),
            "tool_calls": sum(int(t.get("tool_calls") or 0) for t in (r.get("turn_record") or {}).values()),
        }
        if csv_rows is not None:
            c = csv_rows[i]
            if float(c.get("score") or 0) != float(r.get("score") or 0) or (c.get("data_source") != inp.get("data_source")):
                raise SystemExit(f"{p}: samples csv row {i + 1} does not match the jsonl row")
            rec["decode_tokens_logged"] = float(c.get("decode_tokens") or 0)
        out[key(r.get("messages"))] = rec
    if len(out) != n:
        raise SystemExit(f"{p}: {len(out)} distinct requests, expected {n}")
    _CACHE[ck] = out
    return out


def load_arm(wording, arm, seed, table=None, with_csv=False):
    cfg = (table or WORDINGS)[wording]
    variant, role = ARMS[arm]
    prefix = cfg.get(role)
    if prefix is None:
        return None
    return load(seed, variant, prefix, cfg["stem"], cfg["n"], with_csv)


def subset_of(src):
    return "math500" if src == "math500" else "exact"


def exposed(rec):
    """AgentRT showed the tool to the model (parser did not answer, gate_decision is a tool route)."""
    return (not rec["takeover"]) and (rec["gate"] or "").startswith("tool")


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def binom_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _choice_indices(rng, m, total):
    """The index sequence that ``total`` calls of rng.choice(seq) with len(seq)==m would draw.

    CPython's choice is seq[_randbelow(m)], and _randbelow draws k=m.bit_length() bits per
    try from one 32-bit Mersenne word (word >> (32-k)) and rejects values >= m. Drawing the
    words in bulk with getrandbits(32*N) gives the same words in the same order, so this is
    the reference implementation's resampling, only vectorised. --selftest checks it.
    """
    import numpy as np
    k = m.bit_length()
    got, chunks = 0, []
    while got < total:
        need = int((total - got) * (2 ** k) / m * 1.05) + 64
        words = np.frombuffer(rng.getrandbits(32 * need).to_bytes(4 * need, "little"), dtype="<u4")
        r = words >> np.uint32(32 - k)
        acc = r[r < m]
        if got + len(acc) > total:
            # Only the words that the scalar loop would have consumed may be used; the rest
            # of this chunk is discarded, and no later draw is made from this rng.
            acc = acc[:total - got]
        chunks.append(acc)
        got += len(acc)
    return np.concatenate(chunks).astype(np.int64)


def paired(pairs, B=10000, seed=0):
    """pairs: list of (cluster_key, a_ok, b_ok). Returns diff a-b in points, cluster-bootstrap
    95% interval, number of clusters, McNemar wins/losses on first occurrence and exact p."""
    import numpy as np
    by = collections.defaultdict(list)
    for k, a, b in pairs:
        by[k].append(int(a) - int(b))
    n = len(pairs)
    if n == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), unique=0, n=0,
                    wins=0, losses=0, p=1.0, num=0)
    num = sum(sum(v) for v in by.values())
    diff = 100 * num / n
    ks = list(by)
    S = np.array([sum(by[k]) for k in ks], dtype=np.int64)
    C = np.array([len(by[k]) for k in ks], dtype=np.int64)
    m = len(ks)
    idx = _choice_indices(random.Random(seed), m, B * m).reshape(B, m)
    boots = np.sort(100 * S[idx].sum(1) / C[idx].sum(1))
    lo, hi = float(boots[int(0.025 * B)]), float(boots[int(0.975 * B) - 1])
    first = {}
    for k, a, b in pairs:
        first.setdefault(k, (a, b))
    w = sum(1 for a, b in first.values() if a and not b)
    l_ = sum(1 for a, b in first.values() if b and not a)
    return dict(diff=diff, lo=lo, hi=hi, unique=m, n=n, wins=w, losses=l_,
                p=binom_two_sided(w, l_), num=num)


def paired_slow(pairs, B=10000, seed=0):
    """The reference implementation verbatim (for --selftest)."""
    by = collections.defaultdict(list)
    for k, a, b in pairs:
        by[k].append(int(a) - int(b))
    ks = list(by)
    rng = random.Random(seed)
    boots = []
    for _ in range(B):
        tot = cnt = 0
        for _ in ks:
            v = by[rng.choice(ks)]
            tot += sum(v)
            cnt += len(v)
        boots.append(100 * tot / cnt)
    boots.sort()
    return boots[int(0.025 * B)], boots[int(0.975 * B) - 1]


def holm(ps):
    """Holm step-down adjusted p-values, same order as input."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def fmt_res(name, r, width=34, holm_p=None):
    s = (f"{name:{width}s} diff={r['diff']:+6.1f} ({r['num']:+d}/{r['n']})  95%CI[{r['lo']:+6.1f},{r['hi']:+6.1f}]  "
         f"unique={r['unique']:3d}  wins={r['wins']:3d} losses={r['losses']:3d}  McNemar p={r['p']:.4f}")
    if holm_p is not None:
        s += f"  Holm p={holm_p:.4f}"
    return s


def latex_row(name, r, holm_p=None):
    p = r["p"] if holm_p is None else holm_p
    pt = "<0.001" if p < 0.001 else f"{p:.3f}"
    return f"{name} & ${r['diff']:+.1f}$ & $[{r['lo']:+.1f}, {r['hi']:+.1f}]$ & {r['wins']}/{r['losses']} & ${pt}$ \\\\"


# --------------------------------------------------------------------------------------
# Runs of one wording
# --------------------------------------------------------------------------------------
def load_wording(wording, arms, seeds=None, check_sets=True):
    seeds = seeds or SEEDS
    runs = {}
    for s in seeds:
        runs[s] = {}
        for a in arms:
            r = load_arm(wording, a, s)
            if r is not None:
                runs[s][a] = r
        if check_sets:
            ks = set(runs[s]["never"])
            for a, v in runs[s].items():
                if set(v) != ks:
                    raise SystemExit(f"{wording} draw {s}: request set of {a} differs from never-expose")
    return runs


def replay_ok(o, n, k):
    return o[k]["ok"] if o[k]["takeover"] else n[k]["ok"]


def keys_in(runs, s, subset, order_arm="never"):
    src = runs[s][order_arm]
    if subset == "all":
        return list(src)
    return [k for k in src if subset_of(runs[s]["never"][k]["src"]) == subset]


# --------------------------------------------------------------------------------------
# Main analyses
# --------------------------------------------------------------------------------------
def analyse(wordings, seeds):
    out = {}
    for wording in wordings:
        arms = ["never", "unforced", "ours", "noroute"] + [b[0] for b in BASE]
        runs = load_wording(wording, arms, seeds)
        res = {"penalty": [], "ours_minus": {}, "replay": {}}
        # [P] exposure penalty family
        fam = [b[0] for b in BASE] + ["unforced"]
        pen = []
        for nm in fam + ["noroute", "ours"]:
            pairs = [(k, runs[s][nm][k]["ok"], runs[s]["never"][k]["ok"])
                     for s in seeds for k in keys_in(runs, s, "math500")]
            pen.append((nm, paired(pairs)))
        hp = holm([r["p"] for nm, r in pen[:len(fam)]])
        for i, (nm, r) in enumerate(pen):
            r = dict(r)
            r["holm_p"] = hp[i] if i < len(fam) else None
            r["in_family"] = i < len(fam)
            res["penalty"].append((nm, r))
        # [Q] AgentRT minus each arm
        for nm in ["never", "unforced"] + [b[0] for b in BASE] + ["noroute"]:
            res["ours_minus"][nm] = {}
            for sub, _ in SUBSETS:
                pairs = [(k, runs[s]["ours"][k]["ok"], runs[s][nm][k]["ok"])
                         for s in seeds for k in keys_in(runs, s, sub, "ours")]
                res["ours_minus"][nm][sub] = paired(pairs)
        # [R] AgentRT minus parser->never replay
        for sub, _ in SUBSETS:
            pairs = [(k, runs[s]["ours"][k]["ok"], replay_ok(runs[s]["ours"], runs[s]["never"], k))
                     for s in seeds for k in keys_in(runs, s, sub, "ours")]
            res["replay"][sub] = paired(pairs)
        out[wording] = res
    return out


def print_text(out):
    for wording, res in out.items():
        cfg = WORDINGS[wording]
        print(f"\n================ {wording} wording ({cfg['stem']}), draws {','.join(SEEDS)} ================")
        print(f"runs: baselines {cfg['base']}, unforced schema {cfg['unforced']}, AgentRT {cfg['ours']}, "
              f"no-route {cfg['noroute']}")
        print("\n[P] Exposure penalty: baseline minus never-expose, Math500 requests (points). "
              "Holm over the 9 baselines of this wording.")
        for nm, r in res["penalty"]:
            label = LABEL.get(nm, nm) + ("" if r["in_family"] else "  (not in family)")
            print("  " + fmt_res(label, r, 44, r["holm_p"]))
        print("\n[Q] AgentRT minus each policy, per subset (points)")
        for nm, d in res["ours_minus"].items():
            for sub, sl in SUBSETS:
                print("  " + fmt_res(f"AgentRT - {LABEL.get(nm, nm)} [{sub}]", d[sub], 52))
        print("\n[R] AgentRT minus parser->never-expose replay (points)")
        for sub, sl in SUBSETS:
            print("  " + fmt_res(f"AgentRT - replay [{sub}]", res["replay"][sub], 52))


def print_latex(out):
    for wording, res in out.items():
        print(f"% ---- {wording}: exposure penalty on Math500 (diff, 95% CI, wins/losses, Holm p)")
        for nm, r in res["penalty"]:
            print(latex_row(LABEL.get(nm, nm), r, r["holm_p"] if r["in_family"] else None))
        print(f"% ---- {wording}: AgentRT minus X, all / Math500 / exact computation (diff, 95% CI, wins/losses, McNemar p)")
        for nm, d in res["ours_minus"].items():
            for sub, _ in SUBSETS:
                print(latex_row(f"{LABEL.get(nm, nm)} [{sub}]", d[sub]))
        for sub, _ in SUBSETS:
            print(latex_row(f"{LABEL['replay']} [{sub}]", res["replay"][sub]))


# --------------------------------------------------------------------------------------
# Regression: the reference script's output, number for number
# --------------------------------------------------------------------------------------
def _ref_line(name, res):
    d, lo, hi, nu, b, c, p = res["diff"], res["lo"], res["hi"], res["unique"], res["wins"], res["losses"], res["p"]
    return f"{name:28s} diff={d:+6.1f}  95%CI[{lo:+6.1f},{hi:+6.1f}]  unique={nu:3d}  wins={b:3d} losses={c:3d}  McNemar p={p:.4f}"


def reference_report():
    """Re-emits the prototype script's report with this module's loaders and statistics."""
    for wording in ["generator", "held-out"]:
        cfg = WORDINGS[wording]
        stem = cfg["stem"]
        runs = load_wording(wording, ["never", "unforced", "ours", "noroute"] + [b[0] for b in BASE], SEEDS)
        src = {s: {k: runs[s]["never"][k]["src"] for k in runs[s]["never"]} for s in SEEDS}
        neg = {s: [k for k in src[s] if src[s][k] == "math500"] for s in SEEDS}
        pos = {s: [k for k in src[s] if src[s][k] != "math500"] for s in SEEDS}
        print(f"\n================ {wording} wording ({stem}) ================")
        print(f"Math500 per draw: {[len(neg[s]) for s in SEEDS]}, unique across draws: {len(set().union(*[set(neg[s]) for s in SEEDS]))};"
              f" synthetic per draw: {[len(pos[s]) for s in SEEDS]}, unique: {len(set().union(*[set(pos[s]) for s in SEEDS]))}")
        print("\n[A] Math500 requests: policy minus never-expose, paired per request (points)")
        for nm in [b[0] for b in BASE] + ["unforced", "noroute", "ours"]:
            pairs = [(k, runs[s][nm][k]["ok"], runs[s]["never"][k]["ok"]) for s in SEEDS for k in neg[s]]
            print("  " + _ref_line(nm, paired(pairs)))
        print("\n[A2] All 200 requests: AgentRT minus X, paired per request (points)")
        for nm in ["never", "unforced", "noroute"]:
            pairs = [(k, runs[s]["ours"][k]["ok"], runs[s][nm][k]["ok"]) for s in SEEDS for k in runs[s]["ours"]]
            print("  " + _ref_line("AgentRT - " + nm, paired(pairs)))
        print("\n[B] AgentRT vs parser->never replay, by what AgentRT did with the request")
        tot = collections.Counter()
        allpairs, exp_pairs, wh_pairs = [], [], []
        for s in SEEDS:
            o, n = runs[s]["ours"], runs[s]["never"]
            cell = collections.defaultdict(lambda: [0, 0, 0, 0])
            for k in o:
                if o[k]["takeover"]:
                    grp = "parsed"
                elif (o[k]["gate"] or "").startswith("tool"):
                    grp = "exposed"
                else:
                    grp = "withheld"
                g = (grp, "math500" if src[s][k] == "math500" else "synthetic")
                cell[g][0] += 1; cell[g][1] += o[k]["ok"]; cell[g][2] += n[k]["ok"]; cell[g][3] += o[k]["ok"] != n[k]["ok"]
                allpairs.append((k, o[k]["ok"], replay_ok(o, n, k)))
                if grp == "exposed":
                    exp_pairs.append((k, o[k]["ok"], n[k]["ok"]))
                if grp == "withheld":
                    wh_pairs.append((k, o[k]["ok"], n[k]["ok"]))
            print(f"  draw {s}: " + "; ".join(f"{g[0]}/{g[1]} n={v[0]} ours={v[1]} never={v[2]} flips={v[3]}" for g, v in sorted(cell.items())))
            for g, v in cell.items():
                for i in range(4):
                    tot[(g, i)] += v[i]
        for g in sorted({g for g, _ in tot}):
            n_, a, b, f = (tot[(g, i)] for i in range(4))
            print(f"  TOTAL {g[0]:8s}/{g[1]:9s} n={n_:3d} ours_ok={a:3d} never_ok={b:3d} net={a-b:+d} ({100*(a-b)/600:+.2f} pts of 600) flips={f}")
        print("  " + _ref_line("AgentRT - replay (all)", paired(allpairs)))
        if exp_pairs:
            print("  " + _ref_line("exposed only: ours-never", paired(exp_pairs)))
        if wh_pairs:
            print("  " + _ref_line("withheld only: ours-never", paired(wh_pairs)))
        s = "1"; o, n = runs[s]["ours"], runs[s]["never"]
        same = sum(1 for k in o if not o[k]["takeover"] and not (o[k]["gate"] or "").startswith("tool") and o[k]["sys"] == n[k]["sys"])
        tot_w = sum(1 for k in o if not o[k]["takeover"] and not (o[k]["gate"] or "").startswith("tool"))
        print(f"  draw 1 withheld requests with the same system-prompt head as never-expose: {same}/{tot_w}")
    print("\n================ noise floor ================")
    for s in SEEDS:
        a = load(s, "no-tool", WORDINGS["generator"]["base"], WORDINGS["generator"]["stem"])
        b = load(s, "no-tool", WORDINGS["held-out"]["base"], WORDINGS["held-out"]["stem"])
        common = [k for k in a if k in b and a[k]["src"] == "math500"]
        fl = sum(1 for k in common if a[k]["ok"] != b[k]["ok"])
        print(f"  draw {s}: never-expose, Math500 requests common to both workloads: {len(common)}, differing outcomes: {fl}, acc {sum(a[k]['ok'] for k in common)/max(1,len(common)):.3f} vs {sum(b[k]['ok'] for k in common)/max(1,len(common)):.3f}")


def check_reference(path):
    buf = io.StringIO()
    with redirect_stdout(buf):
        reference_report()
    mine = buf.getvalue().strip("\n").splitlines()
    ref = open(path, encoding="utf-8").read().strip("\n").splitlines()
    bad = [(i + 1, a, b) for i, (a, b) in enumerate(zip(ref, mine)) if a.rstrip() != b.rstrip()]
    if len(mine) != len(ref):
        bad.append((0, f"{len(ref)} lines", f"{len(mine)} lines"))
    if bad:
        print(f"REGRESSION FAILED: {len(bad)} line(s) differ from {path}")
        for i, a, b in bad[:20]:
            print(f"  line {i}\n    ref : {a}\n    mine: {b}")
        return 1
    print(f"REGRESSION PASSED: {len(ref)} lines identical to {path}")
    return 0


def selftest():
    rng = random.Random(1)
    for m in (1, 3, 10, 52, 320, 500):
        pairs = [(i % m, rng.random() < 0.6, rng.random() < 0.5) for i in range(int(m * 1.3) + 1)]
        fast = paired(pairs, B=500)
        slow = paired_slow(pairs, B=500)
        assert (round(fast["lo"], 9), round(fast["hi"], 9)) == (round(slow[0], 9), round(slow[1], 9)), (m, fast, slow)
    assert [round(x, 6) for x in holm([0.01, 0.04, 0.03, 0.2])] == [0.04, 0.09, 0.09, 0.2]
    print("selftest passed: vectorised bootstrap equals the reference loop; Holm ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--wordings", default="generator,held-out")
    ap.add_argument("--seeds", default=",".join(SEEDS))
    ap.add_argument("--set", action="append", default=[], metavar="WORDING.ROLE=PREFIX",
                    help="re-point a run, e.g. generator.ours=r1-e2-direct (roles: base unforced ours noroute noguards)")
    ap.add_argument("--reference-format", action="store_true", help="print the prototype script's report")
    ap.add_argument("--check-reference", metavar="PATH", help="diff the reference report against PATH")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    apply_overrides(a.set)
    SEEDS[:] = a.seeds.split(",")
    if a.selftest:
        return selftest()
    if a.check_reference:
        return check_reference(a.check_reference)
    if a.reference_format:
        reference_report()
        return 0
    out = analyse(a.wordings.split(","), SEEDS)
    if a.json:
        print(json.dumps({w: {"penalty": [{"arm": nm, **r} for nm, r in res["penalty"]],
                              "ours_minus": res["ours_minus"], "replay": res["replay"],
                              "runs": WORDINGS[w]} for w, res in out.items()}, indent=1))
    elif a.latex:
        print_latex(out)
    else:
        print_text(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
