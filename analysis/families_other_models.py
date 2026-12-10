#!/usr/bin/env python3
"""Print the rows of the five other served models in Supplementary Table S15 (tab:families).

Every cell is computed here from the per-request result files and the energy files of the
September runs (draws 1 to 3), plus the December Self-Debugging rerun of Mistral-7B-v0.3.
Means and Student-t half-widths are computed at full precision and rounded once, half up.

    python analysis/families_other_models.py

Run prefixes per model TAG (one directory per draw under results/):
  Never expose                     TAG              no-tool
  Always expose                    TAG              tool-forced
  Strongest baseline               the exposing baseline with the highest mean accuracy among
                                   TAG tool-forced, react, self-debug, strict-json-guided and
                                   TAG-sjson-unforced strict-json; for Mistral-7B-v0.3 the
                                   December rerun r1-mistral-7b self-debug is a candidate too
  AgentRT                          TAG-direct       edgepte-learned-runtime-soft-truncate
  model relays payload             TAG              edgepte-learned-runtime-soft-truncate
  model copies result              TAG-preexec      edgepte-learned-runtime-soft-truncate
  without runtime-owned route      TAG-notmpl       edgepte-learned-runtime-soft-truncate
"""
from __future__ import annotations

import os
import statistics as st
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_r1_late_numbers as L  # noqa: E402

D = ("1", "2", "3")
NAMES = {"always": "always-expose", "react": "ReAct", "selfdebug": "Self-Debugging", "forced": "forced schema",
         "unforced": "unforced schema", "selfdebug_dec": "Self-Debugging"}


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def pm(v, q="0.001"):
    return f"${hu(v[0], q).replace('-', '{-}')}\\pm{hu(v[1], q)}$".replace("{,}", ",")


def thousands(s):
    """2298.1 -> 2{,}298.1, as the manuscript writes numbers of four or more digits."""
    whole, _, frac = s.partition(".")
    neg = whole.startswith("-")
    whole = whole.lstrip("-")
    groups = []
    while len(whole) > 3:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    groups.insert(0, whole)
    return ("-" if neg else "") + "{,}".join(groups) + ("." + frac if frac else "")


def pmj(v):
    return f"${thousands(hu(v[0], '0.1'))}\\pm{thousands(hu(v[1], '0.1'))}$"


def cells(s):
    return " & ".join([pm(s["acc"]), pmj(s["j_per_solved"]), pm(s["neg"]), pm(s["pos"])])


def main():
    out = []
    for tag, label in (("llama31-8b", "Llama-3.1-8B"), ("qwen3-8b", "Qwen3-8B"), ("mistral-7b", "Mistral-7B-v0.3"),
                       ("qwen25-32b", "Qwen2.5-32B"), ("qwen38-27b", "Qwen3.8-27B")):
        runs = {"never": [L.load_run(tag, "no-tool", d) for d in D], "ours": [L.load_run(f"{tag}-direct", L.OURS, d) for d in D]}
        cand = {}
        for k, variant, mid in L.SEPT_EXPOSING:
            if tag == "mistral-7b" and k == "selfdebug":
                # the manuscript reports the December rerun with the corrected few-shot example instead
                cand["selfdebug_dec"] = [L.load_run(f"r1-{tag}", "self-debug", d) for d in D]
                continue
            cand[k] = [L.load_run(f"{tag}{mid}", variant, d) for d in D]
        runs["always"] = cand["always"]
        means = {k: st.mean(r.solved / r.n for r in v) for k, v in cand.items()}
        best = max(means, key=means.get)
        rows = [("Never expose", runs["never"]), ("Always expose", runs["always"]),
                (f"Strongest baseline ({NAMES[best]})", cand[best]), (r"\textsc{AgentRT}", runs["ours"]),
                (r"\quad model relays payload", [L.load_run(tag, L.OURS, d) for d in D]),
                (r"\quad model copies result", [L.load_run(f"{tag}-preexec", L.OURS, d) for d in D]),
                (r"\quad without runtime-owned route", [L.load_run(f"{tag}-notmpl", L.OURS, d) for d in D])]
        out.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{label}}}}} \\")
        for name, rr in rows:
            out.append(f"{name} & {cells(L.summary(rr))} \\\\")
        out.append(f"% {label}: mean accuracy of the candidate baselines " + ", ".join(f"{NAMES[k]} {v:.4f}" for k, v in means.items()))
    print("\n".join(out))


if __name__ == "__main__":
    main()
