#!/usr/bin/env python3
"""Attribution of AgentRT's accuracy gain (R1 plan item A2).

Per wording, pooled over the three draws, columns Math500 / exact computation / all:

  never-expose
  -> parser, then never-expose (replay: AgentRT's outcome where its runtime answered from
     the parser, the never-expose outcome otherwise)
  -> AgentRT without guards (measured run, only where a run exists that differs from AgentRT
     in the guards alone; see GUARDLESS below)
  -> AgentRT (parser + admission + guards)

Each increment is the paired difference between consecutive rows, from raw counts, with the
cluster-bootstrap interval and exact McNemar p of analyze_paired_requests.py.

What "AgentRT without guards" is. scripts/run_policy_variants_5090.sh switches the runtime
guards by variant name: edgepte-learned-runtime* turns on the AST linter repair, the
empty-stdout repair and the soft-fallback tool budget; *truncate* adds stdout/stderr
truncation. edgepte-learned-gate gets none of them but goes through the same gate and route
code in build_policy_variants.py. Prefix ablate-direct ran edgepte-learned-gate with
AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 (scripts/chain_ablate_direct_spark2.sh),
the same route as AgentRT. The script checks this from the logs every time: identical
gate_decision and route tier on every request, the same takeover set, no budget-intervention
events, truncation limits 0 and empty-stdout repair disabled in the tool metrics. Only the
generator wording has such a run.

    .venv312/bin/python scripts/analyze_attribution.py            # plain text
    .venv312/bin/python scripts/analyze_attribution.py --latex    # table rows
    .venv312/bin/python scripts/analyze_attribution.py --json
    .venv312/bin/python scripts/analyze_attribution.py --set held-out.noguards=r1-...   # re-point
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_paired_requests as P  # noqa: E402

COLS = [("math500", "Math500"), ("exact", "Exact computation"), ("all", "All")]


def check_guardless(wording, seeds):
    """Return (ok, notes). ok only if the guard-less run differs from AgentRT in the guards alone."""
    cfg = P.WORDINGS[wording]
    if not cfg.get("noguards"):
        return False, ["no guard-less run configured for this wording"]
    notes, ok = [], True
    for s in seeds:
        o = P.load_arm(wording, "ours", s)
        g = P.load_arm(wording, "noguards", s)
        path = P.run_path("edgepte-learned-gate", s, cfg["noguards"], cfg["stem"], cfg["n"])
        if set(o) != set(g):
            return False, [f"draw {s}: request sets differ"]
        same_gate = sum(o[k]["gate"] == g[k]["gate"] and o[k]["tier"] == g[k]["tier"] for k in o)
        same_take = sum(o[k]["takeover"] == g[k]["takeover"] for k in o)
        same_sys = sum(o[k]["sys_full"] == g[k]["sys_full"] for k in o)
        budget = trunc = repair = calls = 0
        for line in open(path):
            r = json.loads(line)
            for e in (r.get("time_stats") or {}).get("timeline") or []:
                if e.get("type") == "edgepte_budget_intervention":
                    budget += 1
                for d in e.get("tools_detail") or []:
                    m = d.get("metrics") or {}
                    calls += 1
                    t = (m.get("edgepte_output_truncation") or {}).get("stdout") or {}
                    trunc += int(t.get("max_chars") or 0) > 0
                    repair += bool((m.get("edgepte_empty_stdout_repair") or {}).get("enabled"))
        notes.append(f"draw {s}: same gate decision and tier {same_gate}/{len(o)}, same takeover {same_take}/{len(o)}, "
                     f"same system prompt {same_sys}/{len(o)}; guard-less run: {calls} tool executions, "
                     f"{budget} budget interventions, {trunc} with truncation on, {repair} with empty-stdout repair on")
        ok &= same_gate == len(o) and same_take == len(o) and same_sys == len(o) and budget == 0 and trunc == 0 and repair == 0
    return ok, notes


def attribution(wording, seeds):
    arms = ["never", "ours"]
    runs = P.load_wording(wording, arms, seeds)
    ok_guard, gnotes = check_guardless(wording, seeds)
    rows = [("never", "Never expose"), ("replay", "+ parser (replay: parser, then never-expose)")]
    if ok_guard:
        rows.append(("noguards", "+ admission (AgentRT without guards, measured)"))
        rows.append(("ours", "+ guards = AgentRT"))
    else:
        rows.append(("ours", "+ admission and guards = AgentRT"))
    ok = {}
    for s in seeds:
        o, n = runs[s]["ours"], runs[s]["never"]
        g = P.load_arm(wording, "noguards", s) if ok_guard else None
        for k in o:
            ok[(s, k)] = {"never": n[k]["ok"], "ours": o[k]["ok"], "replay": P.replay_ok(o, n, k),
                          "sub": P.subset_of(n[k]["src"]), **({"noguards": g[k]["ok"]} if g else {})}
    table = {}
    for arm, _ in rows:
        table[arm] = {}
        for c, _ in COLS:
            sel = [v for (s, k), v in ok.items() if c == "all" or v["sub"] == c]
            table[arm][c] = (sum(v[arm] for v in sel), len(sel))
    incr = {}
    for (a0, _), (a1, _) in zip(rows, rows[1:]):
        incr[a1] = {}
        for c, _ in COLS:
            pairs = [(k, ok[(s, k)][a1], ok[(s, k)][a0]) for s in seeds for k in runs[s]["ours"]
                     if c == "all" or ok[(s, k)]["sub"] == c]
            incr[a1][c] = P.paired(pairs)
    total = {}
    for c, _ in COLS:
        pairs = [(k, ok[(s, k)]["ours"], ok[(s, k)]["never"]) for s in seeds for k in runs[s]["ours"]
                 if c == "all" or ok[(s, k)]["sub"] == c]
        total[c] = P.paired(pairs)
    return {"rows": rows, "acc": table, "incr": incr, "total": total, "guardless_ok": ok_guard,
            "guardless_notes": gnotes, "runs": dict(P.WORDINGS[wording])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--wordings", default="generator,held-out")
    ap.add_argument("--seeds", default=",".join(P.SEEDS))
    ap.add_argument("--set", action="append", default=[], metavar="WORDING.ROLE=PREFIX")
    a = ap.parse_args()
    P.apply_overrides(a.set)
    P.SEEDS[:] = a.seeds.split(",")
    res = {w: attribution(w, P.SEEDS) for w in a.wordings.split(",")}
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    for w, r in res.items():
        cfg = r["runs"]
        if a.latex:
            print(f"% ---- {w} wording: accuracy (%) pooled over draws {','.join(P.SEEDS)}; increment [95% CI], McNemar p")
            for arm, label in r["rows"]:
                cells = []
                for c, _ in COLS:
                    k_, n_ = r["acc"][arm][c]
                    cell = f"{100 * k_ / n_:.1f}"
                    if arm in r["incr"]:
                        d = r["incr"][arm][c]
                        pt = "<0.001" if d["p"] < 0.001 else f"={d['p']:.3f}"
                        cell += f" (${d['diff']:+.1f}$ $[{d['lo']:+.1f},{d['hi']:+.1f}]$, $p{pt}$)"
                    cells.append(cell)
                print(f"{label} & " + " & ".join(cells) + " \\\\")
            continue
        print(f"\n================ {w} wording ({cfg['stem']}), draws {','.join(P.SEEDS)} pooled ================")
        print(f"runs: never-expose {cfg['base']}/no-tool, AgentRT {cfg['ours']}, guard-less {cfg.get('noguards')}/edgepte-learned-gate")
        print("guard-less run check: " + ("PASSED, row included" if r["guardless_ok"] else "not clean or absent, row left out"))
        for note in r["guardless_notes"]:
            print("  " + note)
        print(f"\n{'row':52s} " + "  ".join(f"{cl:>20s}" for _, cl in COLS))
        for arm, label in r["rows"]:
            print(f"{label:52s} " + "  ".join(
                f"{100 * r['acc'][arm][c][0] / r['acc'][arm][c][1]:6.2f}% ({r['acc'][arm][c][0]:3d}/{r['acc'][arm][c][1]:3d})"
                for c, _ in COLS))
        print("\nincrements (row minus the row above; points from raw counts)")
        for arm, label in r["rows"][1:]:
            for c, cl in COLS:
                print("  " + P.fmt_res(f"{label[:40]} [{c}]", r["incr"][arm][c], 50))
        for c, cl in COLS:
            print("  " + P.fmt_res(f"TOTAL AgentRT - never [{c}]", r["total"][c], 50))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
