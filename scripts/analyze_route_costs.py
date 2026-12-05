#!/usr/bin/env python3
"""Per-route cost decomposition from the per-request logs (R1 plan item B6).

For AgentRT on both wordings, per route (runtime-answered / exposed / withheld) x subset:
n, accuracy, mean LLM-inference seconds, mean decode tokens, mean tool seconds per request.
The same columns by subset for never-expose and the unforced schema baseline. Pooled over
the three draws as request instances.

Decode tokens come from the run's samples_<variant>_n200.csv (scripts/export_pte_samples.py):
the tokenizer length of every assistant message's text content. Two consequences, both
reported rather than corrected: on runtime-answered requests the "assistant" message is the
runtime's own boxed answer, so the logged count is not model decoding (the model ran zero
turns there; the column "model decode" sets it to 0); and tool-call arguments are not
message content, so they are not counted on exposed requests.

Energy. Only whole-run energy is on disk (results/policy_variants/<prefix>-s<draw>_
hardware_energy_n200.csv, energy_j = avg power x duration). The per-route figures below are
an ESTIMATE: each run's energy_j is split over its requests in proportion to each request's
LLM-inference seconds. See the printed assumptions; they are not measurements.

    .venv312/bin/python scripts/analyze_route_costs.py
    .venv312/bin/python scripts/analyze_route_costs.py --json
    .venv312/bin/python scripts/analyze_route_costs.py --set generator.ours=r1-...   # re-point
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_paired_requests as P  # noqa: E402

ROUTES = ["runtime-answered", "exposed", "withheld"]
SUBS = ["math500", "exact"]


def route(rec):
    if rec["takeover"]:
        return "runtime-answered"
    return "exposed" if (rec["gate"] or "").startswith("tool") else "withheld"


def energy_row(prefix, seed, variant, n=200):
    p = os.path.join(P.ROOT, "results", "policy_variants", f"{prefix}-s{seed}_hardware_energy_n{n}.csv")
    if not os.path.exists(p):
        return None
    rows = [r for r in csv.DictReader(open(p)) if r["variant"] == variant]
    if len(rows) != 1:
        raise SystemExit(f"{p}: {len(rows)} rows for variant {variant}")
    r = rows[0]
    return {"energy_j": float(r["energy_j"]), "duration_s": float(r["duration_s"]), "avg_power_w": float(r["avg_power_w"])}


def collect(wording, arm, seeds):
    cfg = P.WORDINGS[wording]
    variant, role = P.ARMS[arm]
    prefix = cfg[role]
    recs, runs = [], []
    for s in seeds:
        d = P.load(s, variant, prefix, cfg["stem"], cfg["n"], with_csv=True)
        e = energy_row(prefix, s, variant, cfg["n"])
        tot_llm = sum(r["llm_s"] for r in d.values())
        solved = sum(r["ok"] for r in d.values())
        runs.append({"draw": s, "prefix": prefix, "variant": variant, "solved": solved, "sum_llm_s": tot_llm,
                     "sum_tool_s": sum(r["tool_s"] for r in d.values()),
                     "failed_rows": sum(r["failed"] for r in d.values()), **(e or {})})
        for r in d.values():
            est = (e["energy_j"] * r["llm_s"] / tot_llm) if (e and tot_llm > 0) else float("nan")
            model_dec = 0.0 if (r["takeover"] and r["asst_turns"] == 0) else r["decode_tokens_logged"]
            recs.append({**{k: r[k] for k in ("ok", "llm_s", "tool_s", "decode_tokens_logged", "takeover", "gate", "src")},
                         "route": route(r), "sub": P.subset_of(r["src"]), "model_decode": model_dec, "est_j": est,
                         "draw": s})
    return recs, runs


def summarise(recs):
    n = len(recs)
    if not n:
        return None
    m = lambda f: sum(r[f] for r in recs) / n  # noqa: E731
    return {"n": n, "acc": m("ok"), "llm_s": m("llm_s"), "decode_logged": m("decode_tokens_logged"),
            "decode_model": m("model_decode"), "tool_s": m("tool_s"), "est_j": m("est_j"),
            "est_j_total": sum(r["est_j"] for r in recs) / len({r["draw"] for r in recs})}


def table(recs, by_route):
    out = collections.OrderedDict()
    groups = [(rt, sb) for rt in ROUTES for sb in SUBS] if by_route else [(None, sb) for sb in SUBS]
    for rt, sb in groups + ([("all", "all")] if by_route else [(None, "all")]):
        sel = [r for r in recs if (rt in (None, "all") or r["route"] == rt) and (sb == "all" or r["sub"] == sb)]
        s = summarise(sel)
        if s:
            out[f"{rt or '-'}|{sb}"] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--wordings", default="generator,held-out")
    ap.add_argument("--seeds", default=",".join(P.SEEDS))
    ap.add_argument("--set", action="append", default=[], metavar="WORDING.ROLE=PREFIX")
    a = ap.parse_args()
    P.apply_overrides(a.set)
    P.SEEDS[:] = a.seeds.split(",")
    res = {}
    for w in a.wordings.split(","):
        res[w] = {}
        for arm, by_route in (("ours", True), ("never", False), ("unforced", False)):
            recs, runs = collect(w, arm, P.SEEDS)
            res[w][arm] = {"table": table(recs, by_route), "runs": runs,
                           "j_per_solved_mean_over_draws": st.mean(r["energy_j"] / r["solved"] for r in runs) if all("energy_j" in r for r in runs) else None}
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    for w, arms in res.items():
        print(f"\n================ {w} wording ({P.WORDINGS[w]['stem']}), draws {','.join(P.SEEDS)} pooled ================")
        for arm, d in arms.items():
            v, role = P.ARMS[arm]
            print(f"\n  {P.LABEL[arm]} ({P.WORDINGS[w][role]}/{v})")
            print(f"    {'route':17s} {'subset':8s} {'n':>4s} {'acc':>6s} {'LLM s':>7s} {'decode(logged)':>14s} {'decode(model)':>13s} "
                  f"{'tool s':>7s} {'EST J/req':>9s} {'EST J/run':>9s}")
            for k, s in d["table"].items():
                rt, sb = k.split("|")
                print(f"    {rt:17s} {sb:8s} {s['n']:4d} {s['acc']:6.3f} {s['llm_s']:7.2f} {s['decode_logged']:14.1f} {s['decode_model']:13.1f} "
                      f"{s['tool_s']:7.3f} {s['est_j']:9.1f} {s['est_j_total']:9.0f}")
            for r in d["runs"]:
                print(f"    run draw {r['draw']}: energy {r.get('energy_j', float('nan')):.0f} J over {r.get('duration_s', float('nan')):.1f} s "
                      f"({r.get('avg_power_w', float('nan')):.1f} W avg); sum of per-request LLM s {r['sum_llm_s']:.0f} "
                      f"(= {r['sum_llm_s'] / r['duration_s']:.1f} x wall time); solved {r['solved']}; rows without full time summary {r['failed_rows']}")
            if d["j_per_solved_mean_over_draws"] is not None:
                print(f"    J per solved task, mean over draws of energy_j / solved: {d['j_per_solved_mean_over_draws']:.1f}")
    print("""
  ESTIMATE, not a measurement. EST J/req = run energy_j x (request LLM-inference s / sum of LLM-inference s in
  that run); EST J/run = the route's share of one run's energy, averaged over draws. Assumptions and weaknesses:
  (1) all energy is attributed to LLM inference; idle/static board power during the run (also while only the
      runtime or the sandbox works) is spread over requests by their LLM seconds, so runtime-answered requests,
      which have 0 LLM seconds, get 0 J although the board drew power while they were handled;
  (2) requests were served 32 at a time; per-request LLM seconds are wall-clock latencies that include queueing
      and shared batches (their sum is many times the run's wall time), so a long request is not proportionally
      more energy: batched decoding costs less per request than its latency suggests;
  (3) prefill and decode are weighted equally per second; tool (sandbox, CPU) energy is not separated;
  (4) power is nvidia-smi power.draw sampled over the run (what the GPU reports, not the wall socket), one number per run.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
