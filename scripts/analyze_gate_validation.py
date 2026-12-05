#!/usr/bin/env python3
"""What the admission gate actually did, and whether its learned part can discriminate (R1 B4).

(a) Decision breakdown of AgentRT per wording, draw and subset: parsed (runtime answered
    from the parser), exposed (tool shown, by route tier as logged), vetoed (the rule
    enabled the tool but the route tier withheld it), withheld (the gate never enabled it).
(b) Precision and recall of the exposure decision on the requests the parser did not take.
    benefit = solved under always-expose and not under never-expose; harm = the reverse.
    Also with the label "request belongs to the exact-computation subset". Pooled over the
    three draws as request instances. Mixed workloads on both wordings, and the external
    DeepMind Mathematics and TabMWP runs.
(c) The learned logistic gate: how it was fitted, in-sample AUROC of the shipped weights,
    repeated stratified 5-fold CV refitting the same model class in memory, maximum
    predicted probability on the fit set and on the evaluation requests, fit/evaluation
    overlap per draw, AUROC of the shipped weights on evaluation Math500 problems outside
    the fit set against the benefit label.

The frozen gate (edgepte/policies/tool_gate.py) and its weights
(configs/edgepte_tool_gate_math500_n200.json) are only read. Refits live in memory.

    .venv312/bin/python scripts/analyze_gate_validation.py
    .venv312/bin/python scripts/analyze_gate_validation.py --json
    .venv312/bin/python scripts/analyze_gate_validation.py --set generator.ours=r1-...  # re-point
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_paired_requests as P  # noqa: E402

sys.path.insert(0, P.ROOT)
from edgepte.policies.tool_gate import LinearToolGate, extract_prompt_features, get_user_text  # noqa: E402

GATE_JSON = os.path.join(P.ROOT, "configs", "edgepte_tool_gate_math500_n200.json")
LABELS_CSV = os.path.join(P.ROOT, "results", "policy_variants", "tool_utility_labels_math500_n200.csv")
MATH500 = os.path.join(P.ROOT, "data", "math500.json")
LABEL_SCRIPT = "scripts/build_tool_utility_labels.py"
TRAIN_SCRIPT = "scripts/train_tool_utility_predictor.py"
FEATURES = ["char_len", "digit_count", "operator_count", "latex_marker_count", "keyword_hit_count",
            "high_utility_hit_count"]
CV_FOLDS, CV_REPEATS = 5, 20


def norm(t):
    return re.sub(r"\s+", " ", str(t or "")).strip()


def eq1_force(rec):
    f = rec["feats"]
    e = int(f.get("exact_tool_score") or 0)
    return e >= 3 or (e >= 2 and "modular_arithmetic" in (f.get("exact_tool_hits") or []))


def category(rec):
    if rec["takeover"]:
        return "parsed"
    if (rec["gate"] or "").startswith("tool"):
        return "exposed"
    if (rec["tier"] or "disabled") != "disabled":
        return "vetoed"
    return "withheld"


def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    gt = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return gt / (len(pos) * len(neg))


# ------------------------------------------------------------------ (a) breakdown
def breakdown(wording, seeds):
    rows = []
    allrec = []
    for s in seeds:
        o = P.load_arm(wording, "ours", s)
        cell = collections.Counter()
        force = collections.Counter()
        for k, r in o.items():
            sub = P.subset_of(r["src"])
            c = (sub, category(r), r["tier"] if not r["takeover"] else re.sub(r":[^:]*$", "", r["tier"] or ""))
            cell[c] += 1
            force[c] += bool(r["force_tool"])
            allrec.append(r)
        for c in sorted(cell):
            rows.append({"draw": s, "subset": c[0], "category": c[1], "tier": c[2], "n": cell[c], "force_tool": force[c]})
    m500 = [r for r in allrec if r["src"] == "math500"]
    # Eq. (1) of the manuscript as printed: expose = learned(x) OR force(x), force(x) = e(x)>=3, or e(x)>=2 with a
    # modular-arithmetic match. Compare it with the logged decision on every request the parser did not take.
    eq1 = [(bool(r["learned"]) or eq1_force(r)) == ((r["gate"] or "").startswith("tool")) for r in allrec if not r["takeover"]]
    summary = {
        "eq1_matches_logged_exposure": f"{sum(eq1)}/{len(eq1)}",
        "vetoed_meeting_eq1_force": sum(1 for r in allrec if category(r) == "vetoed" and eq1_force(r)),
        "math500_requests": len(m500),
        "learned_enable_true": sum(bool(r["learned"]) for r in allrec),
        "learned_enable_true_math500": sum(bool(r["learned"]) for r in m500),
        "max_prob_math500": max((r["prob"] or 0) for r in m500),
        "max_prob_all": max((r["prob"] or 0) for r in allrec),
        "math500_by_category": dict(collections.Counter(
            f"{category(r)}, {'force_tool' if r['force_tool'] else 'no force_tool'}" for r in m500)),
    }
    return rows, summary


# ------------------------------------------------------------------ (b) precision / recall
def _pr(recs, label):
    E = [r for r in recs if r["exp"]]
    pos = [r for r in recs if r[label]]
    tp = sum(1 for r in E if r[label])
    return {"n": len(recs), "exposed": len(E), "positives": len(pos), "tp": tp,
            "precision": tp / len(E) if E else float("nan"),
            "recall": tp / len(pos) if pos else float("nan"),
            "base_rate": len(pos) / len(recs) if recs else float("nan")}


def precision_recall(name, cfg, seeds, compute_label):
    recs = []
    for s in seeds:
        o = P.load(s, P.OURS, cfg["ours"], cfg["stem"], cfg["n"])
        nv = P.load(s, "no-tool", cfg["base"], cfg["stem"], cfg["n"])
        al = P.load(s, "tool-forced", cfg["base"], cfg["stem"], cfg["n"])
        if not (set(o) == set(nv) == set(al)):
            raise SystemExit(f"{name} draw {s}: request sets differ")
        for k in o:
            if o[k]["takeover"]:
                continue
            recs.append({"exp": P.exposed(o[k]), "benefit": al[k]["ok"] and not nv[k]["ok"],
                         "harm": nv[k]["ok"] and not al[k]["ok"], "comp": compute_label(o[k]["src"]),
                         "src": o[k]["src"]})
    E = [r for r in recs if r["exp"]]
    out = {"benefit": _pr(recs, "benefit"),
           "harm_among_exposed": (sum(r["harm"] for r in E) / len(E)) if E else float("nan"),
           "harm_n": sum(r["harm"] for r in E),
           "harm_total": sum(r["harm"] for r in recs),
           "comp": _pr(recs, "comp") if any(r["comp"] is not None for r in recs) else None,
           "arms": {"never": f"{cfg['base']}/no-tool", "always": f"{cfg['base']}/tool-forced",
                    "AgentRT": f"{cfg['ours']}/{P.OURS}"}}
    if out["comp"] is not None and all(r["comp"] is None for r in recs):
        out["comp"] = None
    return out


# ------------------------------------------------------------------ (c) learned gate
def gd_fit(X, y, epochs=2500, lr=0.1, l2=1e-4):
    """scripts/train_tool_utility_predictor.py::train_with_gd, vectorised (same arithmetic)."""
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    mu = X.mean(0)
    sd = np.sqrt(((X - mu) ** 2).sum(0) / n)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    pr = min(max(y.sum() / n, 1e-4), 1 - 1e-4)
    w = np.zeros(d)
    b = math.log(pr / (1 - pr))
    for epoch in range(epochs):
        logit = np.clip(b + Z @ w, -40.0, 40.0)
        err = 1.0 / (1.0 + np.exp(-logit)) - y
        step = lr / math.sqrt(1 + epoch / 100)
        b -= step * err.sum() / n
        w -= step * ((err @ Z) / n + l2 * w)
    raw_w = w / sd
    raw_b = b - float((w * mu / sd).sum())
    return raw_w, raw_b


def predict(raw_w, raw_b, X):
    import numpy as np
    z = raw_b + np.asarray(X, float) @ np.asarray(raw_w, float)
    return 1.0 / (1.0 + np.exp(-z))


def stratified_folds(y, k, rng):
    pos = [i for i, v in enumerate(y) if v]
    neg = [i for i, v in enumerate(y) if not v]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fold = [0] * len(y)
    for j, i in enumerate(pos):
        fold[i] = j % k
    for j, i in enumerate(neg):
        fold[i] = j % k
    return fold


def learned_gate(seeds):
    import numpy as np
    cfg = json.load(open(GATE_JSON))
    gate = LinearToolGate.from_json(GATE_JSON)
    rows = list(csv.DictReader(open(LABELS_CSV)))
    X = [[float(r[f]) for f in FEATURES] for r in rows]
    y = [int(r["tool_utility_label"]) for r in rows]
    # label as implemented: utility = (tool_score - no_tool_score) - pte_penalty*max(dPTE,0) > threshold, defaults 0, 0
    lab_check = sum(int(float(r["tool_score"]) - float(r["no_tool_score"]) > 0) == int(r["tool_utility_label"]) for r in rows)
    util_eq_delta = sum(abs(float(r["utility_score"]) - float(r["delta_score"])) < 1e-9 for r in rows)
    cells = collections.Counter((int(float(r["no_tool_score"])), int(float(r["tool_score"]))) for r in rows)
    m500 = json.load(open(MATH500))
    fit_texts = {}
    feat_mismatch = 0
    for r in rows:
        i = int(r["idx"]) - 1
        t = get_user_text(m500[i])
        fit_texts[norm(t)] = i
        f = extract_prompt_features(t)
        feat_mismatch += any(float(r[c]) != float(f[c]) for c in FEATURES)
    p_fit = [gate.predict_proba(dict(zip(FEATURES, x))) for x in X]
    w_re, b_re = gd_fit(X, y)
    shipped_w = np.array([cfg["weights"][f] for f in FEATURES])
    refit_dev = float(max(np.max(np.abs(w_re - shipped_w)), abs(b_re - cfg["bias"])))
    # repeated stratified CV
    fold_auc, rep_auc = [], []
    for rep in range(CV_REPEATS):
        fold = stratified_folds(y, CV_FOLDS, random.Random(rep))
        oof = [0.0] * len(y)
        for f in range(CV_FOLDS):
            tr = [i for i in range(len(y)) if fold[i] != f]
            te = [i for i in range(len(y)) if fold[i] == f]
            w, b = gd_fit([X[i] for i in tr], [y[i] for i in tr])
            pt = predict(w, b, [X[i] for i in te])
            for i, p in zip(te, pt):
                oof[i] = float(p)
            fold_auc.append(auroc([oof[i] for i in te], [y[i] for i in te]))
        rep_auc.append(auroc(oof, y))

    def desc(v):
        return {"mean": st.mean(v), "sd": st.stdev(v), "min": min(v), "max": max(v), "k": len(v)}

    out = {"config": {k: cfg[k] for k in ("type", "threshold", "trainer", "training_rows", "positive_rows", "label_column")},
           "n": len(rows), "positives": sum(y), "label_cells_(no_tool,tool)": {f"{a},{b}": c for (a, b), c in sorted(cells.items())},
           "label_matches_tool_minus_notool_gt0": lab_check, "utility_equals_delta_score": util_eq_delta,
           "fit_rows_are_math500_first_200_feature_mismatches": feat_mismatch,
           "refit_full_max_abs_dev_from_shipped": refit_dev,
           "in_sample_auroc_shipped": auroc(p_fit, y),
           "max_prob_fit_set": max(p_fit), "fit_rows_ge_threshold": sum(p >= cfg["threshold"] for p in p_fit),
           "cv_fold_auroc": desc(fold_auc), "cv_repeat_pooled_oof_auroc": desc(rep_auc),
           "eval": {}}
    # evaluation requests
    for wording in P.WORDINGS:
        ev = {"overlap_per_draw": {}, "max_prob": {}, "prob_recompute_max_abs_dev": 0.0}
        inst = {"in": [], "out": []}
        seen = set()
        uniq = {"in": [], "out": []}
        probs = collections.defaultdict(list)
        for s in seeds:
            o = P.load_arm(wording, "ours", s)
            nv = P.load_arm(wording, "never", s)
            al = P.load(s, "tool-forced", P.WORDINGS[wording]["base"], P.WORDINGS[wording]["stem"])
            ov = 0
            for k, r in o.items():
                probs[P.subset_of(r["src"])].append(r["prob"])
                pr = gate.predict_proba(extract_prompt_features(r["user"]))
                ev["prob_recompute_max_abs_dev"] = max(ev["prob_recompute_max_abs_dev"], abs(pr - (r["prob"] or 0)))
                if r["src"] != "math500":
                    continue
                inside = norm(r["user"]) in fit_texts
                ov += inside
                ben = al[k]["ok"] and not nv[k]["ok"]
                part = "in" if inside else "out"
                inst[part].append((r["prob"], ben, r["exact_score"]))
                if k not in seen:
                    seen.add(k)
                    uniq[part].append((r["prob"], ben, r["exact_score"]))
            ev["overlap_per_draw"][s] = {"math500": sum(1 for r in o.values() if r["src"] == "math500"), "in_fit_set": ov}
        ev["overlap_unique"] = {"in_fit_set": len(uniq["in"]), "outside": len(uniq["out"])}
        ev["max_prob"] = {sub: max(v) for sub, v in probs.items()}
        for part in ("out", "in"):
            for lvl, data in (("instances", inst[part]), ("unique_first_occurrence", uniq[part])):
                ev[f"auroc_{part}_{lvl}"] = {
                    "n": len(data), "benefit": sum(b for _, b, _ in data),
                    "learned_prob": auroc([p for p, _, _ in data], [b for _, b, _ in data]),
                    "exact_tool_score": auroc([e for _, _, e in data], [b for _, b, _ in data])}
        out["eval"][wording] = ev
    for name, c in P.EXTERNAL.items():
        mx = 0.0
        eq1 = []
        cats = collections.Counter()
        for s in seeds:
            o = P.load(s, P.OURS, c["ours"], c["stem"], c["n"])
            mx = max(mx, max((r["prob"] or 0) for r in o.values()))
            eq1 += [(bool(r["learned"]) or eq1_force(r)) == ((r["gate"] or "").startswith("tool")) for r in o.values() if not r["takeover"]]
            cats.update(category(r) for r in o.values())
        out["eval"][name] = {"max_prob": {"all": mx}, "eq1_matches_logged_exposure": f"{sum(eq1)}/{len(eq1)}",
                             "categories": dict(cats)}
    return out


def dm_comp(src):
    m = re.match(r"dmmath:(\w+?)__", src or "")
    return bool(m and m.group(1) in {"arithmetic", "numbers"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--seeds", default=",".join(P.SEEDS))
    ap.add_argument("--set", action="append", default=[], metavar="WORDING.ROLE=PREFIX")
    a = ap.parse_args()
    P.apply_overrides(a.set)
    P.SEEDS[:] = a.seeds.split(",")
    seeds = P.SEEDS
    res = {"breakdown": {}, "pr": {}, "learned": None}
    for w in P.WORDINGS:
        res["breakdown"][w] = breakdown(w, seeds)
        res["pr"][w] = precision_recall(w, P.WORDINGS[w], seeds, lambda src: src != "math500")
    res["pr"]["DeepMind Mathematics"] = precision_recall("DeepMind Mathematics", P.EXTERNAL["DeepMind Mathematics"], seeds, dm_comp)
    res["pr"]["TabMWP"] = precision_recall("TabMWP", P.EXTERNAL["TabMWP"], seeds, lambda src: None)
    res["learned"] = learned_gate(seeds)
    if a.json:
        print(json.dumps(res, indent=1, default=str))
        return 0

    print("(a) AgentRT decision breakdown, per wording / draw / subset (tier as logged; parsed rows show the tier before ':kind')")
    for w, (rows, summ) in res["breakdown"].items():
        print(f"\n  {w} ({P.WORDINGS[w]['ours']}):")
        print(f"    {'draw':4s} {'subset':8s} {'category':9s} {'route tier':34s} {'n':>4s} {'force_tool':>10s}")
        for r in rows:
            print(f"    {r['draw']:4s} {r['subset']:8s} {r['category']:9s} {r['tier']:34s} {r['n']:4d} {r['force_tool']:10d}")
        print(f"    Math500 requests {summ['math500_requests']}; learned_enable_tool true on {summ['learned_enable_true_math500']} of them "
              f"({summ['learned_enable_true']} over all requests); max tool_utility_probability on Math500 {summ['max_prob_math500']:.3f}, "
              f"over all requests {summ['max_prob_all']:.3f}")
        print(f"    Math500 by category: {dict(sorted(summ['math500_by_category'].items()))}")
        print(f"    Eq. (1) as printed (learned OR e>=3 OR e>=2 with modular match) reproduces the logged exposure on "
              f"{summ['eq1_matches_logged_exposure']} requests the parser did not take; vetoed requests meeting that force(x): "
              f"{summ['vetoed_meeting_eq1_force']}")

    print("\n(b) Exposure decision vs per-request tool benefit, requests the parser did not take, instances pooled over draws")
    print("    benefit = always-expose solved and never-expose did not; harm = the reverse")
    print(f"    {'workload':22s} {'n':>4s} {'exposed':>7s} {'benefit':>7s} {'TP':>4s} {'P(ben|exp)':>10s} {'P(exp|ben)':>10s} "
          f"{'P(ben)':>7s} {'harm|exp':>9s} {'harm all':>8s}  | alt label  {'pos':>4s} {'TP':>4s} {'P(lab|exp)':>10s} {'P(exp|lab)':>10s}")
    for w, r in res["pr"].items():
        b = r["benefit"]
        c = r["comp"]
        alt = (f"{c['positives']:4d} {c['tp']:4d} {c['precision']:10.3f} {c['recall']:10.3f}" if c else "   n/a")
        print(f"    {w:22s} {b['n']:4d} {b['exposed']:7d} {b['positives']:7d} {b['tp']:4d} {b['precision']:10.3f} {b['recall']:10.3f} "
              f"{b['base_rate']:7.3f} {r['harm_among_exposed']:9.3f} {r['harm_total']:8d}  |            {alt}")
    for w, r in res["pr"].items():
        print(f"    arms {w}: " + ", ".join(f"{k}={v}" for k, v in r["arms"].items()))
    print("    alt label: mixed workloads = exact-computation subset; DeepMind Mathematics = arithmetic__* or numbers__* module (proxy); TabMWP = none")

    L = res["learned"]
    print("\n(c) Learned gate")
    print(f"    config {GATE_JSON.replace(P.ROOT + '/', '')}: {L['config']}")
    print(f"    labels {LABELS_CSV.replace(P.ROOT + '/', '')}: n={L['n']}, positives={L['positives']}, "
          f"(no_tool,tool) score cells {L['label_cells_(no_tool,tool)']}")
    print(f"    label = 1 iff tool_score - no_tool_score > 0 holds on {L['label_matches_tool_minus_notool_gt0']}/{L['n']} rows; "
          f"utility_score == delta_score (PTE penalty 0) on {L['utility_equals_delta_score']}/{L['n']} rows")
    print(f"    fit rows vs data/math500.json[0:200] by idx: feature mismatches {L['fit_rows_are_math500_first_200_feature_mismatches']}")
    print(f"    refit of {TRAIN_SCRIPT}::train_with_gd on all 200 rows: max |weight or bias - shipped| = {L['refit_full_max_abs_dev_from_shipped']:.2e}")
    print(f"    in-sample AUROC of shipped weights: {L['in_sample_auroc_shipped']:.3f}; max p on fit set {L['max_prob_fit_set']:.3f}; "
          f"fit rows with p >= threshold: {L['fit_rows_ge_threshold']}")
    for nm in ("cv_fold_auroc", "cv_repeat_pooled_oof_auroc"):
        d = L[nm]
        print(f"    {nm} ({CV_REPEATS}x stratified {CV_FOLDS}-fold): mean {d['mean']:.3f} sd {d['sd']:.3f} min {d['min']:.3f} max {d['max']:.3f} (k={d['k']})")
    for w, ev in L["eval"].items():
        if "overlap_per_draw" not in ev:
            print(f"    {w}: max p over AgentRT's logged requests {ev['max_prob']['all']:.3f}; decisions {ev['categories']}; "
                  f"Eq. (1) as printed reproduces the logged exposure on {ev['eq1_matches_logged_exposure']} unparsed requests")
            continue
        print(f"    {w}: overlap with fit set per draw {ev['overlap_per_draw']}; unique Math500 problems in/outside fit set "
              f"{ev['overlap_unique']['in_fit_set']}/{ev['overlap_unique']['outside']}")
        print(f"      max logged p: " + ", ".join(f"{k} {v:.3f}" for k, v in ev["max_prob"].items())
              + f"; |logged - recomputed p| max {ev['prob_recompute_max_abs_dev']:.1e}")
        for part in ("out", "in"):
            for lvl in ("instances", "unique_first_occurrence"):
                d = ev[f"auroc_{part}_{lvl}"]
                print(f"      AUROC vs benefit, Math500 {'outside' if part == 'out' else 'inside'} fit set, {lvl}: n={d['n']} benefit={d['benefit']} "
                      f"learned p {d['learned_prob']:.3f}; exact_tool_score (rule) {d['exact_tool_score']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
