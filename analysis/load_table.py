#!/usr/bin/env python3
"""Print the rows of Supplementary Table S8 (tab:load) and the numbers of the paragraph after it
(the September sweep of 1, 4 and 8 concurrent requests).

    python analysis/load_table.py

Table S8: draw 1, generator wording, prefixes r1load-c{16,32,64,128} (never/always),
r1load-cC-sjson-unforced (unforced schema) and r1load-cC-direct (AgentRT). Solved, run length,
power, J/request, J/solved and mean serving time come from make_r1_late_numbers.E2_load().
"98% done" is computed here from time_stats.timeline of every request: the end of the last model
or tool step, measured from the first start in the run, at index int(0.98 * n) - 1 of the sorted
end times of the requests that have a timeline. Everything is rounded once, half up.

September sweep: results/policy_variants/serving-gb10-7b-c{1,4,8}_hardware_energy_n60.csv and the
eval_results of the same runs (60 requests each).
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_r1_late_numbers as L  # noqa: E402

NAMES = (("never", "Never expose"), ("always", "Always expose"), ("unforced", "Schema-constrained, unforced"), ("ours", r"\textsc{AgentRT}"))


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")


def done98(path):
    spans = []
    for line in open(os.path.join(ROOT, path), encoding="utf-8"):
        r = json.loads(line)
        st_, en = [], []
        for e in (r.get("time_stats") or {}).get("timeline") or []:
            d = e.get("detail") or {}
            if d.get("start_time"):
                st_.append(ts(d["start_time"])); en.append(ts(d["end_time"]))
            for t in e.get("tools_detail") or []:
                st_.append(ts(t["start_time"])); en.append(ts(t["end_time"]))
        if st_:
            spans.append((min(st_), max(en)))
    t0 = min(s for s, _ in spans)
    ends = sorted((e - t0).total_seconds() for _, e in spans)
    return ends[int(0.98 * len(ends)) - 1], len(ends)


def table():
    E2 = L.E2_load()
    out = []
    for c in (16, 32, 64, 128):
        for i, (k, name) in enumerate(NAMES):
            r = E2["per_c"][c][k]
            d98, _ = done98(L.load_run(r["prefix"], {"never": "no-tool", "always": "tool-forced", "unforced": "strict-json", "ours": L.OURS}[k], "1").path)
            out.append((f"${c}$" if i == 0 else "") + f" & {name} & ${r['solved']}$ & ${hu(r['duration_s'], '0.1')}$ & ${hu(r['avg_power_w'], '0.1')}$ & "
                       f"${hu(r['j_per_request'], '0.1')}$ & ${hu(r['j_per_solved'], '0.1')}$ & ${hu(r['serve_mean_s'], '0.1')}$ & ${hu(d98, '1')}$ \\\\")
        if c != 128:
            out.append(r"\midrule")
    return out


def september_sweep():
    V = "edgepte-learned-runtime-soft-truncate"
    power, dur, jps = [], {}, {}
    for c in (1, 4, 8):
        for r in csv.DictReader(open(os.path.join(ROOT, "results", "policy_variants", f"serving-gb10-7b-c{c}_hardware_energy_n60.csv"), encoding="utf-8")):
            power.append(float(r["energy_j"]) / float(r["duration_s"]))
            dur[c, r["variant"]] = float(r["duration_s"])
            g = glob.glob(os.path.join(ROOT, "results", f"smoke_agentrt_serving_mixed_n60_r0p30_s20260519_{r['variant']}_n60_serving-gb10-7b-c{c}-{r['variant']}-n60_n60",
                                       "*", "eval_results_*.jsonl"))
            if len(g) == 1:
                solved = sum(float(json.loads(l).get("score") or 0) >= 1 for l in open(g[0], encoding="utf-8") if l.strip())
                jps[c, r["variant"]] = float(r["energy_j"]) / solved
            else:
                jps[c, r["variant"]] = None
    lines = [f"% September sweep: mean GPU power (energy / duration) of the {len(power)} runs from {hu(min(power), '0.1')} to {hu(max(power), '0.1')} W",
             f"% run at concurrency 1 / run at concurrency 8 (AgentRT): {hu(dur[1, V] / dur[8, V], '0.1')}",
             "% always-expose shorter than never-expose at every level: " + str(all(dur[c, 'tool-forced'] < dur[c, 'no-tool'] for c in (1, 4, 8)))]
    lines.append("% J/solved at concurrency 8: " + ", ".join(
        f"{n} {hu(jps[8, v], '1') if jps[8, v] is not None else 'missing'}" for v, n in ((V, "AgentRT"), ("tool-forced", "always-expose"), ("no-tool", "never-expose"))))
    return lines


if __name__ == "__main__":
    print("\n".join(table() + september_sweep()))
