#!/usr/bin/env python3
"""The frozen parser followed by an existing policy, composed from measured runs.

A reviewer asked what AgentRT adds beyond its parser: how does the same frozen parser fare
when the requests it does not take over go to plain no-tool generation, or to the strongest
tool baseline? No new run is needed to answer. For every request of a draw we already have
(a) whether AgentRT's parser took it over and what that takeover scored, and (b) what the
never-expose arm and the unforced schema arm scored on it. The composed arm takes (a) on a
takeover and (b) otherwise.

This is a replay, not a measurement: it assumes the fallback arm behaves on the remaining
requests as it did in its own run. Batched decoding is not bitwise deterministic, so that
holds up to the noise floor the paper reports. No energy is attached to a composed row.

    python3 scripts/analyze_parser_composition.py            # plain text, both wordings
    python3 scripts/analyze_parser_composition.py --latex    # the table rows
    python3 scripts/analyze_parser_composition.py --json     # for scripted checks
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from _run_paths import eval_results  # noqa: E402

SEEDS = ["1", "2", "3"]
OURS = "edgepte-learned-runtime-soft-truncate"
# wording -> (workload stem, baseline prefix, unforced-schema prefix, AgentRT prefix)
WORDINGS = {
    "generator": ("e2_mixed", "e2-7b", "sjson-unforced", "e2-7b-direct"),
    "held-out": ("e2p_mixed", "e2p-7b", "sjsonp-unforced", "e2p-7b-direct"),
}
_T95 = {1: 12.706, 2: 4.303, 3: 3.182}


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def load(seed, variant, prefix, stem):
    p = eval_results(variant, seed, prefix, stem=stem)
    out = {}
    for line in open(p):
        r = json.loads(line)
        inp = r.get("input") or {}
        out[key(r.get("messages"))] = {
            "ok": float(r.get("score") or 0) >= 1.0,
            "takeover": inp.get("agentrt_direct_final_answer_source") == "preexec_exact_compute",
            "gate": inp.get("gate_decision"),
            "calls": sum(int(t.get("tool_calls") or 0) for t in (r.get("turn_record") or {}).values()),
        }
    if len(out) != 200:
        raise SystemExit(f"{p}: {len(out)} rows, expected 200")
    return out


def ci(xs):
    return st.mean(xs), _T95[len(xs) - 1] * st.stdev(xs) / len(xs) ** 0.5


def fmt(xs, latex):
    m, h = ci(xs)
    if latex:
        return f"${m:.3f}\\pm{h:.3f}$" if h > 0 else f"${m:.3f}$"
    return f"{m:.3f}±{h:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--json", action="store_true", help="machine-readable rows and per-draw facts")
    args = ap.parse_args()
    dump = {}
    for wording, (stem, base_pfx, sj_pfx, ours_pfx) in WORDINGS.items():
        rows = collections.defaultdict(lambda: {"all": [], "neg": [], "pos": []})
        facts = []
        for s in SEEDS:
            src = {key(i.get("messages")): i.get("data_source")
                   for i in json.load(open(os.path.join(ROOT, "data", f"{stem}_n200_r0p30_s{s}.json")))}
            never = load(s, "no-tool", base_pfx, stem)
            unforced = load(s, "strict-json", sj_pfx, stem)
            ours = load(s, OURS, ours_pfx, stem)
            ks = list(ours)
            assert set(ks) == set(never) == set(unforced) == set(src), f"draw {s}: request sets differ"
            neg = [k for k in ks if src[k] == "math500"]
            pos = [k for k in ks if src[k] == "synthetic_python_heavy"]
            arms = {
                "Never expose": {k: never[k]["ok"] for k in ks},
                "Schema-constrained, unforced": {k: unforced[k]["ok"] for k in ks},
                "AgentRT": {k: ours[k]["ok"] for k in ks},
                "Parser, then never-expose": {k: ours[k]["ok"] if ours[k]["takeover"] else never[k]["ok"] for k in ks},
                "Parser, then unforced schema": {k: ours[k]["ok"] if ours[k]["takeover"] else unforced[k]["ok"] for k in ks},
            }
            for name, ok in arms.items():
                rows[name]["all"].append(sum(ok.values()) / len(ks))
                rows[name]["neg"].append(sum(ok[k] for k in neg) / len(neg))
                rows[name]["pos"].append(sum(ok[k] for k in pos) / len(pos))
            rest = [k for k in ks if not ours[k]["takeover"]]
            exposed = [k for k in rest if ours[k]["calls"] > 0 or (ours[k]["gate"] or "").startswith("tool")]
            facts.append({
                "draw": s,
                "takeover": sum(ours[k]["takeover"] for k in ks),
                "takeover_pos": sum(ours[k]["takeover"] for k in pos),
                "takeover_neg": sum(ours[k]["takeover"] for k in neg),
                "takeover_ok": sum(ours[k]["ok"] for k in ks if ours[k]["takeover"]),
                "rest": len(rest),
                "rest_pos": sum(1 for k in rest if src[k] != "math500"),
                "gate_exposed_rest": len(exposed),
                "gate": dict(collections.Counter(ours[k]["gate"] for k in rest)),
                "agentrt_minus_parser_never": sum(ours[k]["ok"] for k in rest) - sum(never[k]["ok"] for k in rest),
                "rest_differs": sum(1 for k in rest if ours[k]["ok"] != never[k]["ok"]),
            })
        dump[wording] = {"rows": {n: {h: {"mean": ci(v)[0], "half": ci(v)[1], "draws": v} for h, v in r.items()} for n, r in rows.items()},
                         "facts": facts}
        if args.json:
            continue
        print(f"=== {wording} wording ({stem}), three draws ===")
        for name, r in rows.items():
            if args.latex:
                print(f"{name} & {fmt(r['all'], True)} &  & {fmt(r['neg'], True)} & {fmt(r['pos'], True)} \\\\")
            else:
                print(f"{name:32s} acc={fmt(r['all'], False)}  no-tool={fmt(r['neg'], False)}  tool={fmt(r['pos'], False)}  per-draw={[round(x, 3) for x in r['all']]}")
        for f in facts:
            print("  ", f)
        print()
    if args.json:
        print(json.dumps(dump, indent=1))


if __name__ == "__main__":
    main()
