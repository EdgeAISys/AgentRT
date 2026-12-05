#!/usr/bin/env python3
"""Build the E1 accuracy/tool-call frontier from the raw When2Tool output files.

Runs inside the When2Tool container (``scripts/spark_when2tool.sh``) because it scores
answers with the benchmark's own ``item_final_eval`` rather than a reimplementation --
an independent scorer would make every number in the table a property of this file.

Every field this reads is asserted present. Earlier versions of the E1 analysis silently
``.get()``-defaulted missing keys and reported confident zeros for quantities that were
never in the file; a hard failure is the cheaper outcome.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, "/w2t/src")
from utils import item_final_eval, item_tool_calls  # noqa: E402

REQUIRED = ("id", "expected", "tool_calls", "generation_tokens", "prefill_tokens")

# Written alongside every result file by run_eval / run_probe_eval, and matched by any
# glob on the result file's prefix.
SIDECARS = ("_metrics.json", "_settings_table.json")


def score_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if isinstance(rows, dict):
        # run_eval writes {"run_0": [...]} when n_runs > 1.
        runs = [v for k, v in sorted(rows.items()) if k.startswith("run_")]
        if not runs:
            raise ValueError("%s: dict without run_* keys: %s" % (path, sorted(rows)[:8]))
        if len(runs) > 1:
            raise ValueError("%s: %d runs; this table assumes one" % (path, len(runs)))
        rows = runs[0]
    if not rows:
        raise ValueError("%s: empty" % path)

    missing = [k for k in REQUIRED if k not in rows[0]]
    if missing:
        raise KeyError("%s: rows are missing %s; keys present: %s"
                       % (path, missing, sorted(rows[0])))

    n = len(rows)
    correct = sum(1 for r in rows if item_final_eval(r)[3])
    calls = sum(item_tool_calls(r) for r in rows)
    gen = sum(r["generation_tokens"] for r in rows)
    pre = sum(r["prefill_tokens"] for r in rows)
    # When2Tool's own cost metric, from its finalize_state: decode is charged in full and
    # prompt tokens at 0.2, reflecting how much cheaper prefill is per token. Reporting on
    # the benchmark's metric rather than one of ours keeps the comparison on their terms.
    cost = gen + 0.2 * pre

    out = {
        "n": n,
        "accuracy": correct / n,
        "tool_calls": calls,
        "gen_tokens": gen,
        "prefill_tokens": pre,
        "token_cost": cost,
        "cost_per_solved": (cost / correct) if correct else float("inf"),
        "admitted": None,
        "denied": None,
        "steered": None,
        "enforcement": None,
        "truncated_tokens": None,
        "stale": False,
    }

    # Per-request admission records exist only for runs made after finalize_state learned
    # to carry them. Absent is reported as absent, never as zero -- and for an AgentRT arm
    # absent means the file predates the fix, i.e. it is a leftover from a superseded run
    # that a re-run failed to replace. Say so rather than tabulating it as current.
    recs = [r["agentrt"] for r in rows if "agentrt" in r]
    if not recs and os.path.basename(path).startswith("agentrt"):
        out["stale"] = True
    if recs:
        adm = [r["admission"] for r in recs]
        out["admitted"] = sum(1 for a in adm if a["admit"])
        out["denied"] = sum(1 for a in adm if not a["admit"])
        out["steered"] = sum(1 for a in adm if a.get("enforcement") == "steered"
                             and a.get("necessity_veto"))
        modes = {a.get("enforcement") for a in adm}
        out["enforcement"] = "+".join(sorted(m for m in modes if m))
        # Prompt tokens the guard removed after the harness had already charged them.
        # The benchmark's token_cost is reported unmodified; this says by how much that
        # overcharges a policy that truncates.
        if any("tokens_truncated" in r for r in recs):
            out["truncated_tokens"] = sum(r.get("tokens_truncated", 0) for r in recs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1_dir", default="/w2t/outputs/e1")
    ap.add_argument("--out_md", default="")
    ap.add_argument("--out_tex", default="", help="also emit the paper table")
    args = ap.parse_args()

    groups = [
        ("Probe&Prefill (necessity, soft prefill)",
         sorted(glob.glob(os.path.join(args.e1_dir, "probe", "probe_guided_t*_soft__current.json")))),
        # "agentrt_p*" is a prefix of "agentrt_probe_p*", so the affordability-only
        # group has to subtract the composition group rather than glob for it.
        ("AgentRT (affordability, binding)",
         sorted(set(glob.glob(os.path.join(args.e1_dir, "agentrt_p*.json")))
                - set(glob.glob(os.path.join(args.e1_dir, "agentrt_probe_*.json"))))),
        ("AgentRT + Probe (composition)",
         sorted(glob.glob(os.path.join(args.e1_dir, "agentrt_probe_*.json")))),
    ]

    lines = ["| arm | n | accuracy | tool calls | decode tok | prompt tok | token cost | cost/solved | admitted | denied | steered |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    printed = 0
    for title, paths in groups:
        # run_eval writes several sidecars next to each result file, and their names
        # share its prefix, so a glob on the prefix picks them up too. Drop them by
        # name rather than trusting the glob.
        paths = [p for p in paths if not any(p.endswith(sfx) for sfx in SIDECARS)]
        if not paths:
            continue
        lines.append("| **%s** |%s" % (title, " |" * 10))
        for p in paths:
            s = score_file(p)
            name = os.path.basename(p).replace(".json", "")
            if s["stale"]:
                name += " **(STALE: no per-request record; superseded run)**"
            fmt = lambda v: "--" if v is None else str(v)
            lines.append("| %s | %d | %.4f | %d | %d | %d | %.0f | %.0f | %s | %s | %s |"
                         % (name, s["n"], s["accuracy"], s["tool_calls"], s["gen_tokens"],
                            s["prefill_tokens"], s["token_cost"], s["cost_per_solved"],
                            fmt(s["admitted"]), fmt(s["denied"]), fmt(s["steered"])))
            printed += 1
    if not printed:
        print("no result files under %s" % args.e1_dir, file=sys.stderr)
        return 1

    text = "\n".join(lines)
    print(text)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("\nwrote %s" % args.out_md)
    if args.out_tex:
        with open(args.out_tex, "w", encoding="utf-8") as f:
            f.write(latex(groups) + "\n")
        print("wrote %s" % args.out_tex)
    return 0


PRETTY = {
    "probe_guided_t0.3_temp1.0_soft__current": r"Probe\&Prefill, $\tau{=}0.3$",
    "probe_guided_t0.5_temp1.0_soft__current": r"Probe\&Prefill, $\tau{=}0.5$",
    "probe_guided_t0.7_temp1.0_soft__current": r"Probe\&Prefill, $\tau{=}0.7$",
    "probe_guided_t0.9_temp1.0_soft__current": r"Probe\&Prefill, $\tau{=}0.9$",
}


def label(name: str) -> str:
    """Turn an output filename into the row label the paper should show."""
    if name in PRETTY:
        return PRETTY[name]
    if name.startswith("agentrt_probe_"):
        rest = name[len("agentrt_probe_"):]
        mode, _, tail = rest.partition("_")
        tau = "0.5"
        if tail.startswith("t"):
            tau, _, tail = tail[1:].partition("_")
        p = tail[1:] if tail.startswith("p") else tail
        how = "steered" if mode == "steer" else "revoked"
        return r"\quad {}+ probe $\tau{{=}}{}$ ({}), $p{{=}}{}$".format("", tau, how, p)
    if name.startswith("agentrt_p"):
        return r"\textsc{{AgentRT}}, $p{{=}}{}$".format(name[len("agentrt_p"):])
    return name.replace("_", r"\_")


def latex(groups) -> str:
    head = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{When2Tool, Qwen3-4B, stratified $750$-task subset, one run per arm.",
        r"Token cost is the benchmark's own metric: decoded tokens plus a fifth of prompt",
        r"tokens. \emph{Admitted} counts requests the runtime exposed tools to;",
        r"Probe\&Prefill exposes all $750$ and steers with a prefill instead, and the",
        r"combined arms enforce the probe's verdict the same way unless marked revoked.}",
        r"\label{tab:e1}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Policy & Accuracy & Tool calls & Token cost & Admitted \\",
    ]
    body = []
    for _title, paths in groups:
        paths = [p for p in paths if not any(p.endswith(sfx) for sfx in SIDECARS)]
        if not paths:
            continue
        body.append(r"\midrule")
        for path in paths:
            st = score_file(path)
            if st["stale"]:
                continue
            adm = "---" if st["admitted"] is None else "{:d}".format(st["admitted"])
            body.append(r"{} & {:.3f} & {:d} & {:,} & {} \\".format(
                label(os.path.basename(path).replace(".json", "")),
                st["accuracy"], st["tool_calls"], int(st["token_cost"]), adm))
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


if __name__ == "__main__":
    raise SystemExit(main())
