"""Why the lexical admission gate fails on When2Tool: local re-analysis of per-task outputs.

Read-only. Inputs: results/when2tool_e1_spark2/ (per-task outputs, metrics, probe_probs.json).
The rule score is recomputed from each prompt with edgepte.policies.tool_gate
(extract_prompt_features + rule_gate_score, +2 when force_tool, + blake2b tiebreak, exactly as
third_party/when2tool_patches/agentrt_policy.py does) and checked against the score stored in
each agentrt row.

Outputs:
  analysis_output/when2tool_gate.json
  stdout: a short text dump of the main numbers.

No randomness except the 5-fold split (seed 0). Re-runnable.
"""

from __future__ import annotations

import difflib
import glob
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, R)
from edgepte.policies.tool_gate import extract_prompt_features, rule_gate_score  # noqa: E402

RES = os.path.join(R, "results", "when2tool_e1_spark2")
OUT_JSON = os.path.join(os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(R, "analysis_output")), "when2tool_gate.json")
N_EXPECTED = 750
SEED = 0

PRESSURES = ["0.0", "0.25", "0.5", "0.75", "0.9", "1.0"]
AGENTRT_ARMS = [f"agentrt_p{p}" for p in PRESSURES] + [
    "agentrt_probe_hard_p0.0",
    "agentrt_probe_steer_p0.0",
    "agentrt_probe_steer_p0.5",
    "agentrt_probe_steer_p0.75",
    "agentrt_probe_steer_t0.3_p0.0",
    "agentrt_probe_steer_t0.7_p0.0",
]
BASELINE_ARMS = [
    f"baselines_{m}__{r}"
    for m in ("current", "force_tool", "necessary_tool", "no_tool", "sparse_tool")
    for r in ("no_reasoning", "reasoning")
]
PROBE_ARMS = [f"probe/probe_guided_t{t}_temp1.0_soft__current" for t in ("0.3", "0.5", "0.7", "0.9")]

# Table S4 of supplementary.tex as currently written: (accuracy, tool calls, token cost, admitted)
TABLE_S4 = {
    "probe/probe_guided_t0.3_temp1.0_soft__current": (0.896, 473, 102727, None),
    "probe/probe_guided_t0.5_temp1.0_soft__current": (0.887, 443, 120205, None),
    "probe/probe_guided_t0.7_temp1.0_soft__current": (0.885, 406, 122363, None),
    "probe/probe_guided_t0.9_temp1.0_soft__current": (0.877, 350, 119631, None),
    "agentrt_p0.0": (0.879, 710, 84021, 750),
    "agentrt_p0.25": (0.815, 576, 95316, 590),
    "agentrt_p0.5": (0.740, 386, 109142, 395),
    "agentrt_p0.75": (0.669, 186, 164404, 183),
    "agentrt_p0.9": (0.631, 81, 248568, 80),
    "agentrt_p1.0": (0.564, 0, 330651, 0),
    "agentrt_probe_hard_p0.0": (0.859, 376, 127432, 386),
    "agentrt_probe_steer_p0.0": (0.879, 444, 117679, 750),
    "agentrt_probe_steer_p0.5": (0.729, 227, 123264, 395),
    "agentrt_probe_steer_p0.75": (0.679, 133, 169432, 183),
    "agentrt_probe_steer_t0.3_p0.0": (0.893, 480, 106647, 750),
    "agentrt_probe_steer_t0.7_p0.0": (0.875, 406, 111323, 750),
}
# Main text sec:when2tool: denials inside the tied group
PAPER_TIE_SHARE = 0.59
PAPER_TIE_DENIALS = {"0.25": (160, 160), "0.5": (355, 355), "0.75": (446, 567)}

FEATURES = [
    "char_len", "digit_count", "large_integer_count", "huge_integer_count", "max_integer_digits",
    "operator_count", "latex_marker_count", "keyword_hit_count", "high_utility_hit_count",
    "exact_tool_hit_count", "exact_tool_score", "output_risk_score", "matrix_literal_count",
    "arithmetic_density", "force_tool",
]
TIERS = ["easy", "medium", "hard"]


# ---------------------------------------------------------------- helpers
def tiebreak(s: str) -> float:
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def auroc(scores, labels):
    """Mann-Whitney AUROC with ties counted 0.5. None if one class is empty."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rpos = ranks[y == 1].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def r4(x):
    return None if x is None else round(float(x), 4)


def within_group_auroc(scores, labels, groups):
    out, wsum, wtot = {}, 0.0, 0
    for g in sorted(set(groups)):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        a = auroc([scores[i] for i in idx], [labels[i] for i in idx])
        npos = sum(labels[i] for i in idx)
        out[g] = {"auroc": r4(a), "n": len(idx), "n_pos": int(npos)}
        if a is not None:
            wsum += a * len(idx)
            wtot += len(idx)
    weighted = r4(wsum / wtot) if wtot else None
    return out, weighted, wtot


def fit_logreg(X, y, l2=1.0, iters=50):
    """L2-penalised logistic regression by Newton steps (intercept unpenalised)."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    P = np.eye(d + 1) * l2
    P[0, 0] = 0.0
    for _ in range(iters):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y) + P @ w
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + P + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def predict_logreg(w, X):
    return 1.0 / (1.0 + np.exp(-(np.hstack([np.ones((X.shape[0], 1)), X]) @ w)))


def stratified_folds(envs, labels, k=5, seed=SEED):
    """Fold id per task, stratified by environment (and by label inside each environment)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(envs), dtype=int)
    for g in sorted(set(envs)):
        for lab in (0, 1):
            idx = np.array([i for i in range(len(envs)) if envs[i] == g and labels[i] == lab])
            if len(idx) == 0:
                continue
            idx = idx[rng.permutation(len(idx))]
            for j, i in enumerate(idx):
                fold[i] = j % k
    return fold


def cv_logreg(X, y, envs, l2=1.0):
    fold = stratified_folds(envs, list(y))
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = fold != f, fold == f
        mu = X[tr].mean(0)
        sd = X[tr].std(0)
        sd[sd == 0] = 1.0
        w = fit_logreg((X[tr] - mu) / sd, y[tr].astype(float), l2=l2)
        pred[te] = predict_logreg(w, (X[te] - mu) / sd)
    return pred


def loo_cell_mean(y, keys):
    """Leave-one-out cell mean; falls back to the LOO global mean for singleton cells."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    tot, cnt = defaultdict(float), Counter()
    for yi, k in zip(y, keys):
        tot[k] += yi
        cnt[k] += 1
    gsum = y.sum()
    out = np.zeros(n)
    for i, (yi, k) in enumerate(zip(y, keys)):
        if cnt[k] > 1:
            out[i] = (tot[k] - yi) / (cnt[k] - 1)
        else:
            out[i] = (gsum - yi) / (n - 1)
    return out


def predictive_summary(pred, y):
    y = np.asarray(y, dtype=float)
    sst = ((y - y.mean()) ** 2).sum()
    sse = ((y - pred) ** 2).sum()
    acc = float(((pred >= 0.5).astype(int) == y).mean())
    return {"auroc": r4(auroc(pred, y)), "acc_at_0.5": r4(acc), "r2_loo": r4(1 - sse / sst)}


def eta2(y, keys):
    y = np.asarray(y, dtype=float)
    sst = ((y - y.mean()) ** 2).sum()
    groups = defaultdict(list)
    for yi, k in zip(y, keys):
        groups[k].append(yi)
    ssb = sum(len(v) * (np.mean(v) - y.mean()) ** 2 for v in groups.values())
    return r4(ssb / sst)


# ---------------------------------------------------------------- load
def main():
    assert os.path.isdir(RES), RES
    arm_rows, arm_correct = {}, {}
    for arm in AGENTRT_ARMS + BASELINE_ARMS:
        for suf in (".json", "_metrics.json"):
            assert os.path.isfile(os.path.join(RES, arm + suf)), arm + suf
        rows = load(os.path.join(RES, arm + ".json"))
        met = load(os.path.join(RES, arm + "_metrics.json"))
        assert len(rows) == N_EXPECTED and len(met["per_task"]) == N_EXPECTED, arm
        arm_rows[arm] = {r["id"]: r for r in rows}
        arm_correct[arm] = {t["id"]: bool(t["final_correct"]) for t in met["per_task"]}
        assert set(arm_rows[arm]) == set(arm_correct[arm]), arm
    probe_rows = {}
    for arm in PROBE_ARMS:
        for suf in (".json", "_metrics.json"):
            assert os.path.isfile(os.path.join(RES, arm + suf)), arm + suf
        rows = load(os.path.join(RES, arm + ".json"))
        assert len(rows) == N_EXPECTED, arm
        probe_rows[arm] = (rows, load(os.path.join(RES, arm + "_metrics.json")))
    probe_p = load(os.path.join(RES, "probe_probs.json"))

    ref = arm_rows["agentrt_p0.0"]
    ids = sorted(ref)
    assert len(ids) == N_EXPECTED
    for arm in arm_rows:
        assert set(arm_rows[arm]) == set(ids), arm
        for i in ids:
            assert arm_rows[arm][i]["instruction"] == ref[i]["instruction"], (arm, i)
    for arm, (rows, _) in probe_rows.items():
        assert {int(r["id"]) for r in rows} == set(ids), arm
    assert {int(k) for k in probe_p} == set(ids)

    # ------------------------------------------------------------ per-task table
    tasks = []
    max_score_diff = 0.0
    for i in ids:
        r = ref[i]
        instr = r["instruction"]
        assert len(r["environments"]) == 1
        feats = extract_prompt_features(instr)
        raw = rule_gate_score(feats) + (2 if feats["force_tool"] else 0)
        hashed = raw + tiebreak(instr)
        for p in PRESSURES:
            stored = arm_rows[f"agentrt_p{p}"][i]["agentrt"]["admission"]["score"]
            max_score_diff = max(max_score_diff, abs(stored - hashed))
        t = {
            "id": i,
            "env": r["environments"][0]["name"],
            "tier": r["difficulty"],
            "rule_score": int(rule_gate_score(feats)),
            "force_tool": bool(feats["force_tool"]),
            "gate_score": int(raw),
            "gate_score_hashed": hashed,
            "probe_p": float(probe_p[str(i)]),
            "features": {f: float(feats[f]) for f in FEATURES},
            "instruction": instr,
            "solved": {arm: arm_correct[arm][i] for arm in AGENTRT_ARMS + BASELINE_ARMS},
            "admitted": {p: bool(arm_rows[f"agentrt_p{p}"][i]["agentrt"]["admission"]["admit"])
                         for p in PRESSURES},
        }
        tasks.append(t)
    assert max_score_diff < 1e-9, max_score_diff
    N = len(tasks)

    score_counts = Counter(t["gate_score"] for t in tasks)
    tie_score, tie_n = score_counts.most_common(1)[0]
    for t in tasks:
        t["in_tie"] = t["gate_score"] == tie_score
        c0 = t["solved"]["agentrt_p0.0"]
        c1 = t["solved"]["agentrt_p1.0"]
        cb = t["solved"]["baselines_no_tool__no_reasoning"]
        t["necessity"] = int(not c1)                 # primary: fails with all tools denied (p=1.0)
        t["benefit"] = int(c0 and not c1)            # solved exposed (p=0.0), not solved denied
        t["necessity_benchtool"] = int(not cb)       # sensitivity: benchmark's no_tool arm
        t["benefit_benchtool"] = int(c0 and not cb)

    y_nec = np.array([t["necessity"] for t in tasks])
    y_ben = np.array([t["benefit"] for t in tasks])
    envs = [t["env"] for t in tasks]
    tiers = [t["tier"] for t in tasks]
    score = np.array([t["gate_score"] for t in tasks], dtype=float)
    score_h = np.array([t["gate_score_hashed"] for t in tasks])

    out = {"meta": {
        "source_dir": "results/when2tool_e1_spark2",
        "n_tasks": N,
        "score_definition": "rule_gate_score(extract_prompt_features(instruction)) + 2*force_tool; "
                            "recomputed with edgepte/policies/tool_gate.py; matches stored "
                            "agentrt.admission.score minus blake2b tiebreak for all 750 tasks "
                            f"in all 6 pressure arms (max abs diff {max_score_diff:.1e})",
        "necessity_definition": "primary: not solved in agentrt_p1.0 (all 750 tools revoked, 0 tool calls); "
                                "sensitivity: not solved in baselines_no_tool__no_reasoning",
        "benefit_definition": "solved in agentrt_p0.0 and not solved in agentrt_p1.0",
        "seed": SEED,
        "train_split_on_disk": False,
    }}

    # ------------------------------------------------------------ Q1
    q1 = {"score_distribution": {str(k): v for k, v in sorted(score_counts.items())},
          "tie_score": int(tie_score), "tie_n": tie_n, "tie_share": r4(tie_n / N),
          "paper_tie_share": PAPER_TIE_SHARE}
    thresholds = {}
    den = {}
    for p in PRESSURES:
        arm = f"agentrt_p{p}"
        th = arm_rows[arm][ids[0]]["agentrt"]["admission"]["threshold"]
        thresholds[p] = th
        denied = [t for t in tasks if not t["admitted"][p]]
        den[p] = {"denied": len(denied), "denied_in_tie": sum(t["in_tie"] for t in denied),
                  "threshold": None if math.isinf(th) else r4(th),
                  "threshold_integer_part": None if math.isinf(th) else int(math.floor(th)),
                  "tie_tasks_denied": sum(1 for t in tasks if t["in_tie"] and not t["admitted"][p])}
        if p in PAPER_TIE_DENIALS:
            a, b = PAPER_TIE_DENIALS[p]
            den[p]["paper"] = f"{a}/{b}"
            den[p]["match"] = (den[p]["denied_in_tie"], den[p]["denied"]) == (a, b)
    q1["denials"] = den
    q1["calibration_tie_share"] = (
        "cannot recompute: train split (data/tasks_v1_train.json) is not on disk. Bound from stored thresholds: "
        "the p=0.5 threshold is 0.812 (integer score 0) and the p=0.75 threshold is 2.543 (score 2), "
        "so the score-0 share on train lies between about 50% and 75%.")

    s4 = {}
    for arm, (acc_p, tc_p, cost_p, adm_p) in TABLE_S4.items():
        if arm in arm_rows:
            rows = list(arm_rows[arm].values())
            acc = sum(arm_correct[arm].values()) / N
            adm = sum(1 for r in rows if r["agentrt"]["admission"]["admit"])
        else:
            rows, met = probe_rows[arm]
            acc = float(met["accuracy"])
            adm = None
        tc = sum(int(r["tool_calls"]) for r in rows)
        cost = sum(float(r["token_cost"]) for r in rows)
        rec = {"accuracy": r4(acc), "tool_calls": tc, "token_cost": round(cost, 1), "admitted": adm,
               "paper": {"accuracy": acc_p, "tool_calls": tc_p, "token_cost": cost_p, "admitted": adm_p}}
        mism = []
        if round(acc, 3) != acc_p:
            mism.append(f"accuracy {acc:.4f} vs paper {acc_p}")
        if tc != tc_p:
            mism.append(f"tool calls {tc} vs paper {tc_p}")
        if int(round(cost)) != cost_p:
            mism.append(f"token cost {cost:.1f} (rounds to {int(round(cost))}) vs paper {cost_p}")
        if adm_p is not None and adm != adm_p:
            mism.append(f"admitted {adm} vs paper {adm_p}")
        if arm in arm_rows and "probe" not in arm:
            pass
        rec["mismatches"] = mism
        if arm.startswith("probe/"):
            rec["accuracy_source"] = "metrics file (per-task correctness not stored; upstream grader not on disk)"
        s4[arm] = rec
    q1["table_s4"] = s4

    # ------------------------------------------------------------ Q2 summary
    q2 = {"n_necessity": int(y_nec.sum()), "n_benefit": int(y_ben.sum()),
          "n_necessity_benchtool": int(sum(t["necessity_benchtool"] for t in tasks)),
          "n_benefit_benchtool": int(sum(t["benefit_benchtool"] for t in tasks)),
          "agree_necessity_p1_vs_benchtool": int(sum(t["necessity"] == t["necessity_benchtool"] for t in tasks)),
          "crosstab_p0_p1": {
              "solved_p0_solved_p1": sum(1 for t in tasks if t["solved"]["agentrt_p0.0"] and t["solved"]["agentrt_p1.0"]),
              "solved_p0_failed_p1": sum(1 for t in tasks if t["solved"]["agentrt_p0.0"] and not t["solved"]["agentrt_p1.0"]),
              "failed_p0_solved_p1": sum(1 for t in tasks if not t["solved"]["agentrt_p0.0"] and t["solved"]["agentrt_p1.0"]),
              "failed_p0_failed_p1": sum(1 for t in tasks if not t["solved"]["agentrt_p0.0"] and not t["solved"]["agentrt_p1.0"]),
          },
          "arms_with_per_task_correctness": AGENTRT_ARMS + BASELINE_ARMS,
          "arms_without_per_task_correctness": {a: "cannot recompute: per-task final_correct not stored and the upstream "
                                                   "grader (utils.item_final_eval) is not on disk" for a in PROBE_ARMS}}

    # ------------------------------------------------------------ Q3
    q3 = {}
    for name, y in (("necessity", y_nec), ("benefit", y_ben),
                    ("necessity_benchtool", np.array([t["necessity_benchtool"] for t in tasks]))):
        per_env, weighted, _ = within_group_auroc(list(score), list(y), envs)
        q3[name] = {
            "auroc_gate_score": r4(auroc(score, y)),
            "auroc_gate_score_hashed": r4(auroc(score_h, y)),
            "auroc_probe_p": r4(auroc([t["probe_p"] for t in tasks], y)),
            "within_env_auroc_gate_score": per_env,
            "within_env_auroc_gate_score_weighted_mean": weighted,
            "within_env_auroc_probe_p_weighted_mean": within_group_auroc(
                [t["probe_p"] for t in tasks], list(y), envs)[1],
            "within_env_auroc_probe_p": within_group_auroc([t["probe_p"] for t in tasks], list(y), envs)[0],
            "rate_by_gate_score": {str(k): {"n": int((score == k).sum()), "rate": r4(y[score == k].mean())}
                                   for k in sorted(set(score))},
        }
    # environment level: mean gate score vs necessity / benefit rate (Spearman, average ranks)
    def _ranks(v):
        v = np.asarray(v, dtype=float)
        o = np.argsort(v, kind="mergesort")
        rk = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
                j += 1
            rk[o[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return rk
    env_names = sorted(set(envs))
    env_score = [float(np.mean([s for s, e in zip(score, envs) if e == g])) for g in env_names]
    env_nec = [float(np.mean([v for v, e in zip(y_nec, envs) if e == g])) for g in env_names]
    env_ben = [float(np.mean([v for v, e in zip(y_ben, envs) if e == g])) for g in env_names]
    q3["env_level"] = {
        "per_env": {g: {"mean_gate_score": r4(s), "necessity_rate": r4(n), "benefit_rate": r4(b)}
                    for g, s, n, b in zip(env_names, env_score, env_nec, env_ben)},
        "spearman_mean_score_vs_necessity": r4(np.corrcoef(_ranks(env_score), _ranks(env_nec))[0, 1]),
        "spearman_mean_score_vs_benefit": r4(np.corrcoef(_ranks(env_score), _ranks(env_ben))[0, 1]),
    }
    c0 = np.array([t["solved"]["agentrt_p0.0"] for t in tasks], dtype=float)
    c1 = np.array([t["solved"]["agentrt_p1.0"] for t in tasks], dtype=float)
    d = c1 - c0
    sig2 = d.var()
    rand = {}
    for p in PRESSURES:
        adm = np.array([t["admitted"][p] for t in tasks])
        k = int((~adm).sum())
        exp = (c0.sum() + k / N * d.sum()) / N
        sd = math.sqrt(k * sig2 * (N - k) / (N - 1)) / N if 0 < k < N else 0.0
        composed = float((np.where(adm, c0, c1)).mean())
        actual = sum(t["solved"][f"agentrt_p{p}"] for t in tasks) / N
        # best and worst denial of k tasks given the p0/p1 outcomes
        order = np.sort(d)[::-1]
        best = (c0.sum() + order[:k].sum()) / N
        worst = (c0.sum() + np.sort(d)[:k].sum()) / N
        rand[p] = {"k_denied": k, "actual_accuracy": r4(actual),
                   "random_denial_expected": r4(exp), "random_denial_sd": r4(sd),
                   "composed_from_p0_p1_with_actual_admission": r4(composed),
                   "oracle_best_k_denials": r4(best), "oracle_worst_k_denials": r4(worst)}
    q3["accuracy_vs_random_denial"] = rand
    q3["note"] = ("random-denial expectation uses per-task outcomes of agentrt_p0.0 (admitted) and "
                  "agentrt_p1.0 (denied); sd is the hypergeometric sd of that random k-subset")

    # ------------------------------------------------------------ Q4
    cell = [f"{e}|{t}" for e, t in zip(envs, tiers)]
    q4 = {"rate_by_env": {}, "rate_by_tier": {}, "rate_by_cell": {}}
    for e in sorted(set(envs)):
        m = np.array([x == e for x in envs])
        q4["rate_by_env"][e] = {"n": int(m.sum()), "n_nec": int(y_nec[m].sum()), "rate": r4(y_nec[m].mean()),
                                "n_ben": int(y_ben[m].sum()), "benefit_rate": r4(y_ben[m].mean())}
        q4["rate_by_cell"][e] = {}
        for tr in TIERS:
            mm = m & np.array([x == tr for x in tiers])
            q4["rate_by_cell"][e][tr] = {"n": int(mm.sum()), "n_nec": int(y_nec[mm].sum()),
                                         "rate": r4(y_nec[mm].mean())}
    for tr in TIERS:
        m = np.array([x == tr for x in tiers])
        q4["rate_by_tier"][tr] = {"n": int(m.sum()), "n_nec": int(y_nec[m].sum()), "rate": r4(y_nec[m].mean())}
    base_rate = y_nec.mean()
    q4["overall_rate"] = r4(base_rate)
    q4["majority_class_accuracy"] = r4(max(base_rate, 1 - base_rate))
    q4["predict_necessity_loo"] = {}
    for name, keys in (("env", envs), ("tier", tiers), ("env_x_tier", cell),
                       ("gate_score", [str(int(s)) for s in score]),
                       ("env_x_gate_score", [f"{e}|{int(s)}" for e, s in zip(envs, score)])):
        pred = loo_cell_mean(y_nec, keys)
        rec = predictive_summary(pred, y_nec)
        rec["eta2_in_sample"] = eta2(y_nec, keys)
        rec["n_cells"] = len(set(keys))
        q4["predict_necessity_loo"][name] = rec
    q4["predict_benefit_loo"] = {}
    for name, keys in (("env", envs), ("tier", tiers), ("env_x_tier", cell),
                       ("gate_score", [str(int(s)) for s in score])):
        pred = loo_cell_mean(y_ben, keys)
        rec = predictive_summary(pred, y_ben)
        rec["eta2_in_sample"] = eta2(y_ben, keys)
        q4["predict_benefit_loo"][name] = rec
    tie = np.array([t["in_tie"] for t in tasks])
    q4["tie_group"] = {"n": int(tie.sum()), "n_nec": int(y_nec[tie].sum()), "rate": r4(y_nec[tie].mean()),
                       "n_ben": int(y_ben[tie].sum()),
                       "non_tie_n": int((~tie).sum()), "non_tie_n_nec": int(y_nec[~tie].sum()),
                       "non_tie_rate": r4(y_nec[~tie].mean()), "by_env": {}, "by_tier": {}}
    for e in sorted(set(envs)):
        m = tie & np.array([x == e for x in envs])
        tot_e = sum(1 for x in envs if x == e)
        q4["tie_group"]["by_env"][e] = {"n_in_tie": int(m.sum()), "env_n": tot_e, "n_nec": int(y_nec[m].sum()),
                                        "rate": r4(y_nec[m].mean()) if m.sum() else None}
    for tr in TIERS:
        m = tie & np.array([x == tr for x in tiers])
        q4["tie_group"]["by_tier"][tr] = {"n": int(m.sum()), "n_nec": int(y_nec[m].sum()), "rate": r4(y_nec[m].mean())}

    # ------------------------------------------------------------ Q5
    X = np.array([[t["features"][f] for f in FEATURES] for t in tasks])
    smd = {}
    big = []
    for e in sorted(set(envs)):
        m = np.array([x == e for x in envs])
        smd[e] = {}
        for j, f in enumerate(FEATURES):
            a, b = X[m & (y_nec == 1), j], X[m & (y_nec == 0), j]
            if len(a) < 2 or len(b) < 2:
                smd[e][f] = None
                continue
            sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            if sp == 0:
                smd[e][f] = "constant"
                continue
            v = (a.mean() - b.mean()) / sp
            smd[e][f] = r4(v)
            big.append((abs(v), e, f, v))
    big.sort(reverse=True)
    vals = [x[0] for x in big]
    q5 = {"features": FEATURES, "smd_within_env": smd,
          "smd_summary": {"n_env_feature_pairs_defined": len(vals),
                          "n_abs_ge_0.5": sum(v >= 0.5 for v in vals),
                          "n_abs_ge_0.8": sum(v >= 0.8 for v in vals),
                          "median_abs": r4(float(np.median(vals))) if vals else None,
                          "top10": [{"env": e, "feature": f, "smd": r4(v)} for _, e, f, v in big[:10]],
                          "n_constant_pairs": sum(1 for e in smd for f in smd[e] if smd[e][f] == "constant")}}
    env_list = sorted(set(envs))
    E = np.array([[1.0 if x == e else 0.0 for e in env_list] for x in envs])
    Tm = np.array([[1.0 if x == tr else 0.0 for tr in TIERS] for x in tiers])
    cv = {}
    for name, Xm in (("lexical_features", X),
                     ("lexical_features_plus_env", np.hstack([X, E])),
                     ("env_only", E),
                     ("env_plus_tier", np.hstack([E, Tm]))):
        pred = cv_logreg(Xm, y_nec, envs, l2=1.0)
        per_env, weighted, _ = within_group_auroc(list(pred), list(y_nec), envs)
        cv[name] = {"auroc": r4(auroc(pred, y_nec)), "within_env_auroc_weighted_mean": weighted,
                    "within_env_auroc": per_env,
                    "acc_at_0.5": r4(((pred >= 0.5).astype(int) == y_nec).mean())}
    q5["logreg_cv"] = {"protocol": "no train-split labels on disk -> 5-fold CV on the 750 test tasks, folds "
                                   "stratified by environment and label, seed 0; features standardised on the "
                                   "training folds; L2 penalty 1.0, Newton fit; label = necessity (p=1.0)",
                       "results": cv}
    q5["probe_on_same_labels"] = {"auroc": q3["necessity"]["auroc_probe_p"],
                                  "within_env_weighted_mean": q3["necessity"]["within_env_auroc_probe_p_weighted_mean"],
                                  "paper_quoted": "0.89-0.96 (When2Tool paper, its own labels and splits)"}

    # ------------------------------------------------------------ Q6
    pairs = []
    by_env = defaultdict(list)
    for t in tasks:
        by_env[t["env"]].append(t)
    for e, ts in by_env.items():
        best = None
        for a in range(len(ts)):
            for b in range(a + 1, len(ts)):
                ta, tb = ts[a], ts[b]
                if ta["necessity"] == tb["necessity"]:
                    continue
                ratio = difflib.SequenceMatcher(None, ta["instruction"], tb["instruction"]).ratio()
                cand = (ratio, ta, tb)
                if best is None or ratio > best[0]:
                    best = cand
        if best:
            ratio, ta, tb = best
            if ta["necessity"] == 0:
                ta, tb = tb, ta
            pairs.append({"env": e, "similarity": r4(ratio),
                          "nec1": {"id": ta["id"], "tier": ta["tier"], "gate_score": ta["gate_score"],
                                   "instruction": ta["instruction"]},
                          "nec0": {"id": tb["id"], "tier": tb["tier"], "gate_score": tb["gate_score"],
                                   "instruction": tb["instruction"]}})
    pairs.sort(key=lambda x: -x["similarity"])
    q6 = {"method": "per environment, the most similar pair (difflib ratio on the instruction) with opposite "
                    "necessity labels", "pairs": pairs}

    out.update({"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5, "q6": q6})
    out["per_task"] = [{k: (v if k != "gate_score_hashed" else r4(v)) for k, v in t.items() if k not in ("features",)}
                       | {"features": t["features"]} for t in tasks]

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=False,
                  default=lambda o: o.item() if isinstance(o, np.generic) else str(o))

    # ------------------------------------------------------------ stdout
    print("tie", tie_score, tie_n, r4(tie_n / N), dict(sorted(score_counts.items())))
    for p, v in den.items():
        print("denials", p, v)
    for a, v in s4.items():
        print("S4", a, v["accuracy"], v["tool_calls"], v["token_cost"], v["admitted"], v["mismatches"])
    print("Q2", {k: v for k, v in q2.items() if not k.startswith("arms")})
    for name in ("necessity", "benefit", "necessity_benchtool"):
        v = q3[name]
        print("Q3", name, v["auroc_gate_score"], v["auroc_gate_score_hashed"], "probe", v["auroc_probe_p"],
              "within", v["within_env_auroc_gate_score_weighted_mean"], "probe within",
              v["within_env_auroc_probe_p_weighted_mean"])
        print("   by score", v["rate_by_gate_score"])
        print("   per env", {e: x["auroc"] for e, x in v["within_env_auroc_gate_score"].items()})
    print("Q3 env-level spearman", q3["env_level"]["spearman_mean_score_vs_necessity"],
          q3["env_level"]["spearman_mean_score_vs_benefit"])
    for p, v in rand.items():
        print("rand", p, v)
    print("Q4 env", {e: (v["n_nec"], v["n"]) for e, v in q4["rate_by_env"].items()})
    print("Q4 tier", q4["rate_by_tier"])
    print("Q4 cell", {e: [v[t]["n_nec"] for t in TIERS] for e, v in q4["rate_by_cell"].items()})
    print("Q4 loo", q4["predict_necessity_loo"], q4["majority_class_accuracy"])
    print("Q4 loo benefit", q4["predict_benefit_loo"])
    print("Q4 tie", {k: v for k, v in q4["tie_group"].items() if k not in ("by_env",)})
    print("Q4 tie env", {e: (v["n_nec"], v["n_in_tie"], v["env_n"]) for e, v in q4["tie_group"]["by_env"].items()})
    print("Q5", q5["smd_summary"])
    for k, v in cv.items():
        print("Q5 cv", k, v["auroc"], v["within_env_auroc_weighted_mean"], v["acc_at_0.5"])
    print("Q5 cv lexical per env", {e: x["auroc"] for e, x in cv["lexical_features"]["within_env_auroc"].items()})
    print("probe on same labels", q5["probe_on_same_labels"])
    for pr in pairs[:8]:
        print("Q6", pr["env"], pr["similarity"], "|", pr["nec1"]["tier"], pr["nec1"]["instruction"][:110], "||",
              pr["nec0"]["tier"], pr["nec0"]["instruction"][:110])
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
