#!/usr/bin/env python3
"""Main-text figures, generated from the same result files the tables use.

    python3 scripts/make_main_figures.py [outdir]     # September inputs, default outdir analysis_output/figures_september
    .venv/bin/python scripts/make_main_figures.py --r1 [--only fig_problem,fig_results,fig_analysis,fig_capsweep] [outdir]
        December inputs straight from make_r1_tables.figure_inputs() (the tables' selection rule);
        default outdir analysis_output/figures. --config CFG.json reads the same inputs from a file
        written by make_r1_tables.py --figure-config. --partial draws what exists (scratch only).

  fig_problem.pdf   (a) accuracy on the two halves of the workload, every policy
                    (b) per-request exposure cost by outcome, three draws pooled
  fig_results.pdf   (a) accuracy against energy per solved task, with the ablation
                    (b) share of the exposure-only ceiling attained, per draw
  fig_analysis.pdf  (a)(b) token proxy and measured energy across generation caps
                    (c) accuracy under three wordings of the synthetic requests
                    --r1: (a) accuracy and (b) J per solved task under the three wordings for AgentRT,
                    never-expose, unforced schema and any baseline reaching it (mean, 95% t half-width)
  fig_capsweep.pdf  --r1 only (supplement): the cap sweep, former fig_analysis (a)(b); under --r1 the rerun of 2026-12-11

Visual system (after github.com/ChenLiu-1996/figures4papers): Times labels, top and right
spines removed, no grid, frameless legends, one restrained palette (AgentRT in blue, the
reference policies in neutral grey, outcome classes in the green/red family), and panel
captions "(a) ..." below each subplot, centred on its plot area.

Every run is resolved through _run_paths (exactly one run or a hard error) and every
per-request file must hold exactly N rows: a file synced while its run was still writing
looks complete and is not.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import random
import re
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from _run_paths import eval_results, OURS_PREFIX  # noqa: E402

SEEDS = ["1", "2", "3"]
STEM = "e2_mixed"   # workload of the policy panels, the exposure panel and (by default) the ceiling panel
OURS = "edgepte-learned-runtime-soft-truncate"
N = 200

# figures4papers palette: blue for the method of interest, neutrals for the reference
# policies, the green/red family for outcome classes.
BLUE, BLUE2 = "#0F4D92", "#3775BA"
GREEN, RED = "#8BCF8B", "#B64342"
N1, N2, N3, INK = "#CFCECE", "#767676", "#4D4D4D", "#272727"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5,
    "axes.titlesize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

POLICIES = [  # label, variant, prefix, marker
    ("Never expose", "no-tool", "e2-7b", "v"), ("Always expose", "tool-forced", "e2-7b", "^"),
    ("ReAct", "react", "e2-7b", "o"), ("Few-shot", "tool-optional-fewshot", "e2-7b", "o"),
    ("Self-Debugging", "self-debug", "e2-7b", "o"), ("Confidence gate", "confidence-gate", "e2-7b", "o"),
    ("Self-routing", "self-route", "e2-7b", "o"), ("Schema, forced", "strict-json-guided", "e2-7b", "o"),
    ("PruneTIR", "prunetir", "e2-7b", "o"), ("Schema, unforced", "strict-json", "sjson-unforced", "o"),
    ("AgentRT", OURS, OURS_PREFIX, "*"), ("no route", OURS, "abl-notmpl", "X"),
]
# Inputs of the exposure-cost panel, the ceiling panel and the wording panel. The defaults are
# the September runs the first-version figures were drawn from; --config replaces them (see
# scripts/make_r1_tables.py --figure-config). A prefix is a string or a {draw: prefix} dict.
EXPOSURE = {"never": ("no-tool", "e2-7b"), "exposed": ("react", "e2-7b")}
CEILING_NEVER = ("no-tool", "e2-7b")
CEILING_ARMS = [("react", "e2-7b"), ("tool-forced", "e2-7b"), ("tool-optional-fewshot", "e2-7b"),
                ("self-debug", "e2-7b"), ("strict-json-guided", "e2-7b"), ("prunetir", "e2-7b"),
                ("self-route", "e2-7b"), ("confidence-gate", "e2-7b"), ("strict-json", "sjson-unforced")]
OURS_RUN = (OURS, OURS_PREFIX)
WORDING = {"Generator\nwording": ("e2_mixed", {"AgentRT": (OURS, OURS_PREFIX), "base": ("strict-json", "sjson-unforced"), "noroute": (OURS, "abl-notmpl")}),
           "Held-out\nparaphrases": ("e2p_mixed", {"AgentRT": (OURS, "e2p-7b-direct"), "base": ("strict-json", "sjsonp-unforced"), "noroute": (OURS, "ablp-notmpl")}),
           "Model-written\nrewrites": ("e2l_mixed", {"AgentRT": (OURS, "e2l-7b-direct")})}
CEILING_GROUPS = None   # December: one group per wording, each with its own never/arms/ours/noroute
WORDING_LABELS = {}     # legend labels of the wording panel, overriding the September ones
WORDING_ARMS = None     # December fig_analysis: per wording, AgentRT, never-expose and the exposing baselines
# Generation-cap sweep (September, draw 1 of e2_mixed); the December config points at the rerun of 2026-12-11.
CAP_SWEEP = {"caps": [256, 512, 768], "baseline_prefix": "maxtok-{cap}-qwen25-7b", "baselines": ["no-tool", "self-debug"],
             "ours_prefix": "maxtok-{cap}-direct", "ours": OURS}
LAYOUT = "september"    # label placement; "r1" for the December data
PARTIAL = False   # --partial: draw what exists, skip what is missing; never for final figures
SKIPPED = []


def _pfx(prefix, seed):
    return prefix[seed] if isinstance(prefix, dict) else prefix


def have(variant, prefix, stem=None, seeds=None, need_energy=None):
    """True if every draw has a complete run (and, on the main workload, its energy row)."""
    stem = stem or STEM
    if need_energy is None:
        need_energy = stem == STEM
    for s in seeds or SEEDS:
        p = eval_results(variant, s, _pfx(prefix, s), stem=stem, optional=True)
        if p is None or sum(1 for _ in open(p)) != N:
            return False
        if need_energy:
            e = os.path.join(ROOT, "results", "policy_variants", f"{_pfx(prefix, s)}-s{s}_hardware_energy_n200.csv")
            if not os.path.exists(e) or variant not in {r["variant"] for r in csv.DictReader(open(e))}:
                return False
    return True


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def load(variant, seed, prefix, stem=None):
    """key -> (solved, llm seconds); refuses partial files."""
    stem = stem or STEM
    p = eval_results(variant, seed, _pfx(prefix, seed), stem=stem)
    out = {}
    for line in open(p):
        r = json.loads(line)
        s = (r.get("time_stats") or {}).get("summary") or {}
        out[key(r.get("messages"))] = (float(r.get("score") or 0) >= 1.0,
                                       float(s.get("total_llm_inference_seconds") or 0.0))
    if len(out) != N:
        raise SystemExit(f"{p}: {len(out)} rows, expected {N}")
    return out


def sources(seed, stem=None):
    stem = stem or STEM
    items = json.load(open(os.path.join(ROOT, "data", f"{stem}_n200_r0p30_s{seed}.json")))
    return {key(i.get("messages")): i.get("data_source") for i in items}


def energy(seed, prefix):
    p = os.path.join(ROOT, "results", "policy_variants", f"{_pfx(prefix, seed)}-s{seed}_hardware_energy_n200.csv")
    return {r["variant"]: float(r["energy_j"]) for r in csv.DictReader(open(p))}


def style(ax):
    """figures4papers axes: top and right spines off, no grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def captions(fig, axes, texts, pad_pt=2.5, fs=7.5):
    """Panel captions below each subplot, centred on its plot area, on one common baseline
    under the lowest tick label or axis label of the row. Call after tight_layout."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y = min(inv.transform((0, ax.get_tightbbox(r).y0))[1] for ax in axes) - pad_pt / 72.0 / fig.get_figheight()
    for ax, text in zip(axes, texts):
        pos = ax.get_position()
        xc = 0.5 * (pos.x0 + pos.x1)
        letter, rest = text.split(" ", 1)
        t1 = fig.text(0, y, letter + " ", ha="left", va="top", fontsize=fs, fontweight="bold", color=INK)
        t2 = fig.text(0, y, rest, ha="left", va="top", fontsize=fs, color=INK)
        w1 = t1.get_window_extent(r).width; w2 = t2.get_window_extent(r).width
        x0 = inv.transform((fig.transFigure.transform((xc, 0))[0] - 0.5 * (w1 + w2), 0))[0]
        t1.set_x(x0); t2.set_x(inv.transform((fig.transFigure.transform((x0, 0))[0] + w1, 0))[0])


def measure():
    rows = []
    for pol in POLICIES:
        label, variant, prefix, marker = pol[:4]
        group = pol[4] if len(pol) > 4 else "base"
        if PARTIAL and not have(variant, prefix):
            SKIPPED.append(f"policy {label} ({variant})")
            continue
        acc, neg, pos, js = [], [], [], []
        for s in SEEDS:
            d, src = load(variant, s, prefix), sources(s)
            a = sum(ok for ok, _ in d.values()) / N
            acc.append(a)
            neg.append(st.mean(ok for k, (ok, _) in d.items() if src[k] == "math500"))
            pos.append(st.mean(ok for k, (ok, _) in d.items() if src[k] == "synthetic_python_heavy"))
            js.append(energy(s, prefix)[variant] / (a * N))
        rows.append(dict(label=label, marker=marker, group=group, acc=st.mean(acc), neg=st.mean(neg),
                         pos=st.mean(pos), j=st.mean(js)))
    return rows


def exposure_groups():
    """per-request exposure cost (exposed minus withheld seconds) by what exposure did: +1 rescued, 0 unchanged, -1 broken"""
    groups = {1: [], 0: [], -1: []}
    for s in SEEDS:
        base, exp = load(EXPOSURE["never"][0], s, EXPOSURE["never"][1]), load(EXPOSURE["exposed"][0], s, EXPOSURE["exposed"][1])
        for k in base:
            groups[int(exp[k][0]) - int(base[k][0])].append(exp[k][1] - base[k][1])
    return groups


def scatter_policies(ax, rows, xk, yk, offsets):
    """offsets[label] = (dx, dy, ha) in points, or (dx, dy, ha, True) for a thin leader line."""
    for r in rows:
        ours = r["label"] in ("AgentRT", "no route")
        full = r["label"] == "AgentRT"
        pf = r.get("group") == "pf"
        if pf:  # measured parser-in-front arms: one marker, one legend entry
            ax.scatter(r[xk], r[yk], marker="D", zorder=3, s=13, facecolor=N1, edgecolor=N3, linewidths=0.7)
        else:
            ax.scatter(r[xk], r[yk], marker=r["marker"], zorder=3,
                       s=95 if full else (42 if ours else 20),
                       facecolor=BLUE2 if full else "white",
                       edgecolor=BLUE2 if ours else N2, linewidths=0.9)
        o = offsets[r["label"]]
        dx, dy, ha = o[:3]
        lead = len(o) > 3 and o[3]
        # r1 layout: a white box behind each label, so that the ablation arrow and the dotted
        # reference line pass behind a label; a leader line ends at the near edge of its label.
        r1 = LAYOUT == "r1"
        ap = dict(arrowstyle="-", lw=0.4, color=N2, shrinkA=0.5, shrinkB=3.0) if lead else None
        if lead and r1:
            ap["relpos"] = {"left": (0.0, 0.5), "right": (1.0, 0.5)}.get(ha, (0.5, 0.5))
        ax.annotate(r["label"], (r[xk], r[yk]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.9, ha=ha, va="center", zorder=4, color=INK if ours else N3,
                    fontweight="bold" if full else "normal",
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none") if r1 else None,
                    arrowprops=ap)


def check_overlaps(fig, ax, name):
    """List every pair of overlapping labels, and every label lying on a scatter marker, in one axes.
    Text boxes are shrunk by 0.4 pt so that labels that only touch are not reported."""
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    boxes = []
    for t in ax.texts:
        if not t.get_text().strip() or not t.get_visible():
            continue
        b = Text.get_window_extent(t, r)
        boxes.append((t.get_text().replace("\n", " "), (b.x0 + 0.4 * px, b.y0 + 0.4 * px, b.x1 - 0.4 * px, b.y1 - 0.4 * px)))
    marks = []
    for c in ax.collections:
        if not hasattr(c, "get_sizes"):
            continue  # error-bar line collections carry no markers
        offs = c.get_offsets()
        if len(offs) == 0 or c.get_alpha() not in (None, 1.0):
            continue  # skip the jittered per-request clouds and per-draw dots
        sizes = c.get_sizes()
        for i, (x, y) in enumerate(ax.transData.transform(offs)):
            rad = (sizes[i % len(sizes)] ** 0.5) / 2 * px if len(sizes) else 2 * px
            marks.append((x, y, rad))
    bad = []
    for i, (ta, a) in enumerate(boxes):
        for tb, b in boxes[i + 1:]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                bad.append(f"label/label: {ta!r} x {tb!r}")
        for x, y, rad in marks:
            cx, cy = min(max(x, a[0]), a[2]), min(max(y, a[1]), a[3])
            if (cx - x) ** 2 + (cy - y) ** 2 < (0.8 * rad) ** 2:
                bad.append(f"label/marker: {ta!r} on marker at ({x:.0f},{y:.0f})")
    print(f"overlap check {name}: " + ("clean" if not bad else f"{len(bad)} problem(s)\n  " + "\n  ".join(bad)))
    return bad


OFF_PROBLEM = {
    "september": {"Never expose": (-5, 0, "right"), "Always expose": (0, -8, "center"), "ReAct": (5, 1, "left"),
                  "Few-shot": (-5, 2, "right"), "Self-Debugging": (5, 3, "left"),
                  "Confidence gate": (-3, -7, "right"), "Self-routing": (5, -5, "left"),
                  "Schema, forced": (5, 3, "left"), "PruneTIR": (-5, 3, "right"),
                  "Schema, unforced": (5, 3, "left"), "AgentRT": (-7, 0, "right"), "no route": (6, 1, "left")},
    "r1": {"Never expose": (-5, 0, "right"), "Always expose": (0, -7, "center"), "ReAct": (-5, 3, "right"),
           "Few-shot": (-5, 2, "right"), "Self-Debugging": (5, -3, "left"),
           "Confidence gate": (5, -1.5, "left"), "Self-routing": (-5, 0, "right"),
           "Schema, forced": (5, 3, "left"), "PruneTIR": (-5, -5, "right"),
           "Schema, unforced": (5, 3, "left"), "AgentRT": (-7, 0, "right"), "no route": (6, 1, "left")},
}


def fig_problem(rows, path):
    rows = [r for r in rows if r.get("group", "base") != "pf"]   # panel (a) keeps the main-table policies
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.47), gridspec_kw=dict(width_ratios=[1.08, 1.0]))
    style(a)
    ne = next(r for r in rows if r["label"] == "Never expose")
    a.axvline(ne["neg"], color=N2, lw=0.6, ls=(0, (1, 2)), zorder=1)
    scatter_policies(a, rows, "neg", "pos", OFF_PROBLEM[LAYOUT])
    a.text(ne["neg"] - 0.004, 0.30 if LAYOUT == "september" else 0.205, "never-expose\naccuracy",
           fontsize=5.6, color=N2, ha="right", va="center")
    a.set_xlabel("Accuracy, requests that need no tool")
    a.set_ylabel("Accuracy,\nrequests that need one")
    a.set_xlim(0.44, 0.715); a.set_ylim(-0.04, 1.06)

    # (b) per-request exposure cost gamma, by what exposure did to the request
    style(b)
    if PARTIAL and not all(have(v, p) for v, p in EXPOSURE.values()):
        SKIPPED.append("fig_problem (b): exposure arms missing")
        b.text(0.5, 0.5, "PARTIAL: exposure arms missing", transform=b.transAxes, ha="center", va="center", color=RED)
        fig.tight_layout(pad=0.25, w_pad=1.2)
        fig.savefig(path); plt.close(fig); print("wrote", path, "(partial)")
        return {}
    groups = exposure_groups()
    rng = random.Random(7)
    names = {1: "Rescued", 0: "Unchanged", -1: "Broken"}
    tone = {1: GREEN, 0: N2, -1: RED}
    for y, d in zip((2, 1, 0), (1, 0, -1)):
        g = groups[d]
        b.scatter(g, [y + rng.uniform(-0.27, 0.27) for _ in g], s=3.2, color=tone[d], alpha=0.55,
                  linewidths=0, zorder=3)
        med = st.median(g)
        b.plot([med, med], [y - 0.36, y + 0.36], color=INK, lw=1.1, zorder=4)
        cheaper = sum(1 for v in g if v <= 0) / len(g)
        b.text(0.99, y + 0.33, f"n = {len(g)}, {cheaper:.0%} cheaper when exposed", transform=b.get_yaxis_transform(),
               fontsize=5.7, color=N3, ha="right", va="bottom",
               bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85), zorder=5)
    b.axvline(0, color=N3, lw=0.6, zorder=2)
    b.set_yticks([2, 1, 0]); b.set_yticklabels([names[1], names[0], names[-1]])
    b.set_ylim(-0.6, 2.75)
    lo, hi = min(min(g) for g in groups.values()), max(max(g) for g in groups.values())
    b.set_xlim(max(lo, -50) - 2, min(hi, 50) + 2)
    b.set_xlabel(r"Exposure cost $\gamma$ (s), exposed minus withheld")
    fig.tight_layout(pad=0.25, w_pad=1.2)
    captions(fig, (a, b), ["(a) Accuracy on the two halves of the workload", "(b) Exposure cost by what exposure did"])
    check_overlaps(fig, a, "fig_problem (a)")
    fig.savefig(path); plt.close(fig); print("wrote", path)
    out = {}
    for d, g in groups.items():
        out[d] = dict(n=len(g), median=st.median(g), costlier=sum(1 for v in g if v > 0))
    return out


def ceiling_groups():
    if CEILING_GROUPS is not None:
        return CEILING_GROUPS
    return [dict(label=None, stem=STEM, seeds=SEEDS, never=CEILING_NEVER, arms=CEILING_ARMS, ours=OURS_RUN, noroute=None)]


def ceiling_capture(group):
    """per draw: (draw, ceiling, strongest exposing baseline / ceiling, AgentRT / ceiling, no-route / ceiling or None)"""
    stem, seeds = group["stem"], group["seeds"]
    arms = list(map(tuple, group["arms"]))
    if PARTIAL:
        miss = [a for a in arms if not have(*a, stem=stem, seeds=seeds)]
        SKIPPED.extend(f"ceiling arm {v} on {stem} (ceiling understated)" for v, _ in miss)
        arms = [a for a in arms if a not in miss]
    out = []
    for s in seeds:
        base = load(group["never"][0], s, group["never"][1], stem)
        s0 = sum(ok for ok, _ in base.values())
        ceil, best = 0.0, 0.0
        for v, pfx in arms:
            e = load(v, s, pfx, stem)
            rescue = sum(1 for k in base if e[k][0] and not base[k][0])
            ceil = max(ceil, (s0 + rescue) / N)
            best = max(best, sum(ok for ok, _ in e.values()) / N)
        rt = sum(ok for ok, _ in load(group["ours"][0], s, group["ours"][1], stem).values()) / N
        nr = None
        if group.get("noroute"):
            nr = sum(ok for ok, _ in load(group["noroute"][0], s, group["noroute"][1], stem).values()) / N / ceil
        out.append((s, ceil, best / ceil, rt / ceil, nr))
    return out


OFF_RESULTS = {
    "september": {"Never expose": (-5, 0, "right"), "Always expose": (5, 0, "left"), "ReAct": (0, -7, "center"),
                  "Few-shot": (6, 6, "left"), "Self-Debugging": (-5, 3, "right"),
                  "Self-routing": (5, 1.5, "left"),
                  "Schema, forced": (5, 0, "left"), "PruneTIR": (-5, -5, "right"),
                  "Schema, unforced": (5, 3, "left"), "AgentRT": (7, 0, "left"), "no route": (-7, -3, "right")},
    "r1": {"Never expose": (-5, 0, "right"), "Always expose": (0, 7, "center"), "ReAct": (5, -8, "center"),
           "Few-shot": (16, 27, "left", True), "Self-Debugging": (-5, 3, "right"),
           "Self-routing": (6, 9, "left", True),
           "Schema, forced": (5, 0, "left"), "PruneTIR": (-6, -1, "right"),
           "Schema, unforced": (5, 4, "left"), "AgentRT": (0, 10.5, "center"), "no route": (-6, -5, "right"),
           "Parser + never": (6, -2, "left"), "Parser + unforced": (6, 2, "left"),
           "Parser + ReAct": (2, -8, "left"), "Parser + Self-Debugging": (14, 12, "left", True)},
}


def fig_results(rows, path):
    r1 = LAYOUT == "r1"
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.95 if r1 else 1.47),
                               gridspec_kw=dict(width_ratios=[1.2, 1.15] if r1 else [1.35, 1.0]))
    style(a)
    off = OFF_RESULTS[LAYOUT]
    # The confidence gate sits far to the right of every other policy. Plotting it to scale
    # squeezes the other eleven into a third of the axis, so it is drawn as a labelled
    # off-scale marker at its true accuracy and its energy is written out.
    XMAX = 140.0
    far = [r for r in rows if r["j"] > XMAX]
    if not PARTIAL:
        assert [r["label"] for r in far] == ["Confidence gate"], far
    a.set_xlim(45, XMAX)
    scatter_policies(a, [r for r in rows if r["j"] <= XMAX], "j", "acc", off)
    for r in far:
        a.annotate(f"{r['label']}, {r['j']:.1f} J", xy=(XMAX - 0.4, r["acc"]), xytext=(-11, 0),
                   textcoords="offset points", fontsize=5.9, color=N3, ha="right", va="center", zorder=4,
                   arrowprops=dict(arrowstyle="->", lw=0.7, color=N2, shrinkA=1, shrinkB=0))
    labels = {r["label"] for r in rows}
    if not PARTIAL or {"AgentRT", "no route"} <= labels:
        p, q = (next(r for r in rows if r["label"] == n) for n in ("AgentRT", "no route"))
        if r1:
            # bent below the parser-in-front cluster, which sits on the straight line
            a.annotate("", xy=(q["j"], q["acc"]), xytext=(p["j"], p["acc"]),
                       arrowprops=dict(arrowstyle="->", lw=0.8, color=BLUE2, shrinkA=6, shrinkB=4,
                                       connectionstyle="arc3,rad=0.3"), zorder=2)
            a.text(a.get_xlim()[0] + 1.5, q["acc"] + 0.012, "remove the\nruntime-owned\nexecution route",
                   fontsize=5.6, color=N3, ha="left", va="top")
        else:
            a.annotate("", xy=(q["j"], q["acc"]), xytext=(p["j"], p["acc"]),
                       arrowprops=dict(arrowstyle="->", lw=0.8, color=BLUE2, shrinkA=5, shrinkB=4), zorder=2)
            a.text((p["j"] + q["j"]) / 2 + 3, (p["acc"] + q["acc"]) / 2 + 0.012,
                   "remove the runtime-owned\nexecution route", fontsize=5.6, color=N3, ha="left", va="center")
    else:
        SKIPPED.append("fig_results (a): ablation arrow (no-route row missing)")
    if any(r.get("group") == "pf" for r in rows):
        a.scatter([], [], marker="D", s=13, facecolor=N1, edgecolor=N3, linewidths=0.7,
                  label="Frozen parser in front\nof a baseline (measured)")
        a.legend(loc="lower left", fontsize=5.9, handletextpad=0.3, borderaxespad=0.1)
    a.set_xlabel("Energy per solved task (J), lower is better"); a.set_ylabel("Accuracy")
    a.set_xlim(45, XMAX); a.set_ylim(0.46, 0.765 if r1 else 0.80)

    style(b)
    groups = ceiling_groups()
    caps = [(g, ceiling_capture(g)) for g in groups]
    if not r1:
        cap = caps[0][1]
        xs = range(len(cap))
        b.axhline(1.0, color=N3, lw=0.6, zorder=1)
        b.text(-0.45, 1.004, "ceiling of any admission-only policy", fontsize=5.6, color=N3, ha="left", va="bottom")
        for x, (s, ceil, base, ours, _) in zip(xs, cap):
            b.plot([x, x], [base, ours], color=N1, lw=2.2, zorder=2, solid_capstyle="round")
            b.scatter([x], [base], s=26, facecolor="white", edgecolor=N2, linewidths=0.9, zorder=3)
            b.scatter([x], [ours], s=30, color=BLUE2, zorder=3)
            b.text(x + 0.12, base, f"{base:.0%}", fontsize=5.9, color=N3, va="center")
            b.text(x + 0.12, ours, f"{ours:.0%}", fontsize=5.9, color=INK, va="center")
        b.scatter([], [], s=26, facecolor="white", edgecolor=N2, linewidths=0.9, label="Best baseline")
        b.scatter([], [], s=30, color=BLUE2, label="AgentRT")
        b.legend(loc="lower right", fontsize=6.0, handletextpad=0.3, borderaxespad=0.1)
        b.set_xticks(list(xs)); b.set_xticklabels([f"draw {s}\nceiling {c:.3f}" for s, c, _, _, _ in cap])
        b.set_xlim(-0.5, len(cap) - 0.35); b.set_ylim(0.78, 1.04)
        b.set_yticks([0.8, 0.9, 1.0]); b.set_yticklabels(["80%", "90%", "100%"])
    else:
        GAP = 1.0
        ticks, ticklabels, x0 = [], [], 0.0
        lows = []
        for gi, (g, cap) in enumerate(caps):
            xs = [x0 + i for i in range(len(cap))]
            for x, (s, ceil, base, ours, nr) in zip(xs, cap):
                b.plot([x, x], [min(base, nr), ours], color=N1, lw=1.6, zorder=2, solid_capstyle="round")
                b.scatter([x], [base], s=18, facecolor="white", edgecolor=N2, linewidths=0.8, zorder=3)
                b.scatter([x], [nr], s=22, marker="X", facecolor="white", edgecolor=BLUE2, linewidths=0.7, zorder=3)
                b.scatter([x], [ours], s=22, color=BLUE2, zorder=4)
                ticks.append(x); ticklabels.append(f"{s}\n{ceil:.3f}".replace("0.", "."))
                lows += [base, nr]
            b.text((xs[0] + xs[-1]) / 2, -0.20, g["label"], transform=b.get_xaxis_transform(),
                   ha="center", va="top", fontsize=6.4, color=INK)  # under the two-line tick labels
            if gi:
                b.axvline(x0 - (GAP + 1) / 2, color=N1, lw=0.5, ls=(0, (2, 2)), zorder=1)
            x0 = xs[-1] + 1 + GAP
        b.axhline(1.0, color=N3, lw=0.6, zorder=1)
        b.text(ticks[0] - 0.5, 1.006, "ceiling of any admission-only policy", fontsize=5.6, color=N3, ha="left", va="bottom")
        b.set_xticks(ticks); b.set_xticklabels(ticklabels, fontsize=5.8)
        b.text(ticks[0] - 0.75, -0.035, "draw\nceiling", transform=b.get_xaxis_transform(), ha="right", va="top",
               fontsize=5.8, color=N3, linespacing=1.2)
        b.set_xlim(ticks[0] - 0.6, ticks[-1] + 0.6)
        lo = min(lows)
        ylo = int(lo * 20 - 0.5) / 20.0          # next 5% step below the lowest point
        b.set_ylim(ylo, 1.075)
        yt = [t / 100 for t in range(int(round(ylo * 100)) + (10 - int(round(ylo * 100)) % 10) % 10, 101, 10)]
        b.set_yticks(yt); b.set_yticklabels([f"{t:.0%}" for t in yt])
        b.scatter([], [], s=22, color=BLUE2, label="AgentRT")
        b.scatter([], [], s=22, marker="X", facecolor="white", edgecolor=BLUE2, linewidths=0.7,
                  label="AgentRT, no route")
        b.scatter([], [], s=18, facecolor="white", edgecolor=N2, linewidths=0.8, label="Strongest baseline")
        b.legend(loc="lower center", fontsize=5.9, handletextpad=0.1, borderaxespad=0.2, columnspacing=1.0,
                 ncol=3, bbox_to_anchor=(0.5, 1.0))
        b.set_ylabel("Share of the ceiling")
    fig.tight_layout(pad=0.25, w_pad=1.2)
    captions(fig, (a, b), ["(a) Accuracy against energy per solved task", "(b) Share of the exposure-only ceiling attained"])
    check_overlaps(fig, a, "fig_results (a)")
    check_overlaps(fig, b, "fig_results (b)")
    fig.savefig(path); plt.close(fig); print("wrote", path)
    return caps


def cap_sweep():
    """(variant, cap) -> (prefill-token equivalent, J per solved task), plus the solved count under SWEEP_SOLVED."""
    out = {}
    for cap in CAP_SWEEP["caps"]:
        pfx = CAP_SWEEP["baseline_prefix"].format(cap=cap)
        tsv = glob.glob(os.path.join(ROOT, "results", "policy_variants", f"{pfx}_*_combined.tsv"))
        if len(tsv) != 1:
            raise SystemExit(f"cap {cap}: expected one combined.tsv, found {len(tsv)}")
        rows = {r["variant"]: r for r in csv.DictReader(open(tsv[0]), delimiter="\t")}
        en = {r["variant"]: float(r["energy_j"]) for r in csv.DictReader(open(
            os.path.join(ROOT, "results", "policy_variants", f"{pfx}_hardware_energy_n200.csv")))}
        for v in CAP_SWEEP["baselines"]:
            acc = float(rows[v]["accuracy"])
            out[(v, cap)] = (float(rows[v]["avg_pte"]), en[v] / (acc * N))
            SWEEP_SOLVED[(v, cap)] = (round(acc * N), en[v], os.path.basename(tsv[0]))
        # AgentRT's sweep point was re-run with the runtime answering directly.
        dpfx = CAP_SWEEP["ours_prefix"].format(cap=cap)
        tsv = glob.glob(os.path.join(ROOT, "results", "policy_variants", f"{dpfx}_*_combined.tsv"))
        if len(tsv) != 1:
            raise SystemExit(f"cap {cap}: expected one direct combined.tsv, found {len(tsv)}")
        ours = CAP_SWEEP["ours"]
        drow = {r["variant"]: r for r in csv.DictReader(open(tsv[0]), delimiter="\t")}[ours]
        den = {r["variant"]: float(r["energy_j"]) for r in csv.DictReader(open(
            os.path.join(ROOT, "results", "policy_variants", f"{dpfx}_hardware_energy_n200.csv")))}[ours]
        out[(ours, cap)] = (float(drow["avg_pte"]), den / (float(drow["accuracy"]) * N))
        SWEEP_SOLVED[(ours, cap)] = (round(float(drow["accuracy"]) * N), den, os.path.basename(tsv[0]))
    return out


SWEEP_SOLVED = {}


def _wording_entry(entry):
    stem, arms = entry[0], entry[1]
    draws = [str(d) for d in entry[2]] if len(entry) > 2 else SEEDS
    return stem, arms, draws


def wording():
    """accuracy per draw: wording -> arm -> [one value per draw of that wording]"""
    out = {}
    for name, entry in WORDING.items():
        stem, arms, draws = _wording_entry(entry)
        if PARTIAL:
            miss = [a for a, (v, pfx) in arms.items() if not have(v, pfx, stem, draws, need_energy=False)]
            SKIPPED.extend(f"wording panel: {name.split(chr(10))[0]} {a}" for a in miss)
            arms = {a: vp for a, vp in arms.items() if a not in miss}
            if not arms:
                continue
        out[name] = {a: [sum(ok for ok, _ in load(v, s, pfx, stem).values()) / N for s in draws]
                     for a, (v, pfx) in arms.items()}
    return out


def sweep_panels(a, b, sweep, xmax=1010):
    """Token proxy (a) and measured energy per solved task (b) across the generation caps."""
    series = [("no-tool", "Never expose", N3), ("self-debug", "Self-Debugging", RED), (OURS, "AgentRT", BLUE2)]
    # end-label offsets in data units: the proxy panel ends AgentRT and never-expose 40 units apart
    nudge = {("a", "Never expose"): 45.0, ("a", "AgentRT"): -45.0}
    for ax, idx, letter, ylab in ((a, 0, "a", "Prefill-token\nequivalent"),
                                  (b, 1, "b", "Energy per\nsolved task (J)")):
        style(ax)
        for v, name, col in series:
            ys = [sweep[(v, cap)][idx] for cap in (256, 512, 768)]
            ax.plot([256, 512, 768], ys, color=col, lw=1.3, marker="o", ms=3.6, mec="white", mew=0.7, zorder=3,
                    ls=(0, (3, 1.5)) if name == "Self-Debugging" else "-", label=name)
            # keep the end labels apart where two lines end close together
            ax.text(790, ys[-1] + nudge.get((letter, name), 0.0), name, fontsize=5.8, color=N3, va="center", ha="left")
        ax.set_xticks([256, 512, 768]); ax.set_xlim(225, xmax); ax.set_ylim(0, None)
        ax.set_xlabel("Generation cap (tokens)"); ax.set_ylabel(ylab)


def fig_capsweep(path):
    """Supplement: the former panels (a)(b) of figure 4, the cap sweep named by CAP_SWEEP."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.55))
    sweep = cap_sweep()
    sweep_panels(a, b, sweep, xmax=960)
    fig.tight_layout(pad=0.25, w_pad=1.5)
    captions(fig, (a, b), ["(a) Token-level cost proxy", "(b) Measured energy"])
    check_overlaps(fig, a, "fig_capsweep (a)")
    check_overlaps(fig, b, "fig_capsweep (b)")
    fig.savefig(path); plt.close(fig); print("wrote", path)
    return sweep


WORDING_LOOK = {  # arm key -> legend label, marker, edge, face
    "never": ("Never expose", "v", N2, "white"),
    "unforced": ("Schema, unforced", "o", N2, "white"),
    "always": ("Always expose", "^", N3, N1), "react": ("ReAct", "p", N3, N1),
    "fewshot": ("Few-shot", "h", N3, N1), "selfdebug": ("Self-Debugging", "s", N3, N1),
    "confgate": ("Confidence gate", "d", N3, N1), "selfroute": ("Self-routing", "P", N3, N1),
    "forced": ("Schema, forced", "D", N3, N1), "prunetir": ("PruneTIR", "<", N3, N1),
    "ours": ("AgentRT", "o", BLUE2, BLUE2),
}


def wording_r1():
    """wording -> {"draws", "arms": arm -> stats, "strongest": [baseline keys]} from the tables' run check.
    Plotted arms: never-expose, unforced schema, every exposing baseline whose total solved count over the
    wording's draws reaches unforced schema's (the strongest baseline), and AgentRT."""
    import make_r1_tables as T
    out = {}
    for name, g in WORDING_ARMS.items():
        draws = [str(d) for d in g["draws"]]
        runs = {"ours": g["ours"], "never": g["never"], **g["exposing"]}
        stats = {}
        for arm, (v, pfx) in runs.items():
            recs = []
            for s in draws:
                status, rec = T.run_status(v, s, _pfx(pfx, s), g["stem"])
                if status != "ok":
                    raise SystemExit(f"wording {name.split(chr(10))[0]} {arm} draw {s}: {status}")
                recs.append(rec)
            acc = [r["solved"] / r["n"] for r in recs]
            js = [r["energy"]["energy_j"] / r["solved"] for r in recs]
            stats[arm] = dict(variant=v, prefix={s: _pfx(pfx, s) for s in draws}, acc=T.ci(acc), j=T.ci(js),
                              solved=[r["solved"] for r in recs], energy_j=[r["energy"]["energy_j"] for r in recs])
        tot = {k: sum(stats[k]["solved"]) for k in g["exposing"]}
        top = max(tot.values())
        strongest = [k for k in g["exposing"] if tot[k] == top]
        show = ["never", "unforced"] + [k for k in g["exposing"] if k != "unforced" and tot[k] >= tot["unforced"]] + ["ours"]
        out[name] = dict(draws=draws, stem=g["stem"], arms={k: stats[k] for k in show}, strongest=strongest,
                         all_arms=stats)
    return out


def fig_wording(path):
    """December fig_analysis: accuracy (a) and energy per solved task (b) under the three wordings.
    Markers are means over draws, bars the 95% Student-t half-width over draws."""
    w = wording_r1()
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.85))
    STEP = 0.2
    for ax, idx in ((a, "acc"), (b, "j")):
        style(ax)
        for x, (name, g) in enumerate(w.items()):
            arms = list(g["arms"])
            for i, arm in enumerate(arms):
                xx = x + (i - (len(arms) - 1) / 2) * STEP
                label, mk, edge, face = WORDING_LOOK[arm]
                m, h = g["arms"][arm][idx]
                ax.errorbar([xx], [m], yerr=[h], fmt="none", ecolor=edge, elinewidth=0.8, capsize=1.6,
                            capthick=0.8, zorder=2)
                ax.scatter([xx], [m], marker=mk, s=40 if arm == "ours" else 22, facecolor=face, edgecolor=edge,
                           linewidths=0.9, zorder=3)
                if arm == "ours":
                    lab = f"{m:.3f}" if idx == "acc" else f"{m:.1f}"
                    ax.text(xx, m + h + (0.008 if idx == "acc" else 3.0), lab, fontsize=5.8, color=INK,
                            ha="center", va="bottom", zorder=4)
        ax.set_xticks(range(len(w)))
        ax.set_xticklabels([f"{name.split(chr(10))[0]}\n{len(g['draws'])} draws" for name, g in w.items()], fontsize=6.4)
        ax.set_xlim(-0.5, len(w) - 0.5)
        ax.set_xlabel("Wording of the synthetic requests")
    a.set_ylabel("Accuracy"); b.set_ylabel("Energy per solved task (J)")
    a.set_ylim(0.40, 0.87); a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    b.set_ylim(0, None)
    order = ["ours", "unforced", "never"] + [k for k in WORDING_LOOK if k not in ("ours", "unforced", "never")]
    shown = {arm for g in w.values() for arm in g["arms"]}
    handles = []
    for arm in order:
        if arm in shown:
            label, mk, edge, face = WORDING_LOOK[arm]
            handles.append(a.scatter([], [], marker=mk, s=40 if arm == "ours" else 22, facecolor=face, edgecolor=edge,
                                     linewidths=0.9, label=label))
    fig.tight_layout(pad=0.25, w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=6.2, handletextpad=0.2,
               columnspacing=1.4, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.0)
    captions(fig, (a, b), ["(a) Accuracy", "(b) Energy per solved task"])
    check_overlaps(fig, a, "fig_analysis (a)")
    check_overlaps(fig, b, "fig_analysis (b)")
    fig.savefig(path); plt.close(fig); print("wrote", path)
    return w


def fig_analysis(path):
    r1 = LAYOUT == "r1"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 1.28), gridspec_kw=dict(width_ratios=[1, 1, 1.38]))
    sweep = cap_sweep()
    sweep_panels(a, b, sweep)

    style(c)
    w = wording()
    look = {"AgentRT": dict(color=BLUE2, face=BLUE2, label="AgentRT", dx=-0.25),
            "base": dict(color=N2, face="white", label="Strongest baseline", dx=0.0),
            "noroute": dict(color=BLUE2, face="white", label="AgentRT, no route", dx=0.25)}
    for arm, lab in WORDING_LABELS.items():
        look[arm]["label"] = lab
    seen = set()
    for x, (name, arms) in enumerate(w.items()):
        for arm, vals in arms.items():
            L = look[arm]
            xx = x + (L["dx"] if len(arms) > 1 else 0.0)
            c.scatter([xx] * len(vals), vals, s=5, color=L["color"], alpha=0.45, linewidths=0, zorder=2)
            c.scatter([xx], [st.mean(vals)], s=30, facecolor=L["face"], edgecolor=L["color"], linewidths=1.0,
                      marker="o" if arm != "noroute" else "X", zorder=3,
                      label=L["label"] if arm not in seen else None)
            seen.add(arm)
            if arm == "AgentRT":  # label the series the panel is about; the axis carries the rest
                c.text(xx, max(vals) + 0.012, f"{st.mean(vals):.3f}", fontsize=5.6, color=INK, ha="center", va="bottom")
    if r1:   # the number of draws differs between wordings; say so on the axis
        ndraw = {name: len(next(iter(arms.values()))) for name, arms in w.items()}
        c.set_xticks(range(len(w)))
        c.set_xticklabels([f"{name.split(chr(10))[0]}\n{ndraw[name]} draws" for name in w], fontsize=6.4)
        top = max(max(v) for arms in w.values() for v in arms.values())
        low = min(min(v) for arms in w.values() for v in arms.values())
        # room under the lowest draw for the three-row legend
        c.set_ylim(min(0.47, int((low - 0.15) * 20) / 20.0), max(0.84, top + 0.05))
    else:
        c.set_xticks(range(len(w))); c.set_xticklabels([name.split("\n")[0] for name in w], fontsize=6.4)
        c.set_ylim(0.47, 0.84)
    c.set_xlabel("Wording of the synthetic requests")
    c.set_xlim(-0.55, len(w) - 0.45); c.set_ylabel("Accuracy")
    c.legend(loc="lower left", fontsize=5.6, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2, ncol=1)
    fig.tight_layout(pad=0.25, w_pad=0.9)
    captions(fig, (a, b, c), ["(a) Token-level cost proxy", "(b) Measured energy", "(c) Accuracy under three wordings"])
    check_overlaps(fig, c, "fig_analysis (c)")
    fig.savefig(path); plt.close(fig); print("wrote", path)
    return sweep, w


def apply_config(cfg):
    """Replace the September inputs with those of a config dict (make_r1_tables.figure_inputs())."""
    global SEEDS, STEM, POLICIES, EXPOSURE, CEILING_NEVER, CEILING_ARMS, OURS_RUN, WORDING, CEILING_GROUPS, WORDING_LABELS, LAYOUT
    global WORDING_ARMS, CAP_SWEEP
    SEEDS = [str(s) for s in cfg["seeds"]]
    STEM = cfg.get("stem", STEM)
    POLICIES = [tuple(p) for p in cfg["policies"]]
    EXPOSURE = {k: tuple(v) for k, v in cfg["exposure"].items()}
    OURS_RUN = tuple(cfg["ours"])
    if "ceiling_groups" in cfg:
        CEILING_GROUPS = [dict(g, seeds=[str(s) for s in g["seeds"]], never=tuple(g["never"]),
                               arms=[tuple(a) for a in g["arms"]], ours=tuple(g["ours"]),
                               noroute=tuple(g["noroute"]) if g.get("noroute") else None) for g in cfg["ceiling_groups"]]
    else:
        CEILING_NEVER = tuple(cfg["ceiling_never"])
        CEILING_ARMS = [tuple(a) for a in cfg["ceiling_arms"]]
    WORDING = {name: (entry[0], {a: tuple(vp) for a, vp in entry[1].items()}, *entry[2:]) for name, entry in cfg["wording"].items()}
    WORDING_LABELS = dict(cfg.get("wording_labels", {}))
    WORDING_ARMS = cfg.get("wording_arms")
    if "cap_sweep" in cfg:
        CAP_SWEEP = dict(cfg["cap_sweep"])
    LAYOUT = cfg.get("layout", "september")


def needed_runs(figs):
    """(panel, variant, draw, prefix, stem, needs energy) for every run the requested figures read."""
    out = []
    if {"fig_problem", "fig_results"} & figs:
        for p in POLICIES:
            out += [("policies", p[1], s, _pfx(p[2], s), STEM, True) for s in SEEDS]
    if "fig_problem" in figs:
        out += [("exposure", v, s, _pfx(pf, s), STEM, True) for v, pf in EXPOSURE.values() for s in SEEDS]
    if "fig_results" in figs:
        for g in ceiling_groups():
            arms = [g["never"], *g["arms"], g["ours"]] + ([g["noroute"]] if g.get("noroute") else [])
            out += [("ceiling", v, s, _pfx(pf, s), g["stem"], False) for v, pf in arms for s in g["seeds"]]
    if "fig_analysis" in figs and WORDING_ARMS is not None:
        for name, g in WORDING_ARMS.items():
            runs = [g["ours"], g["never"], *g["exposing"].values()]
            out += [("wording " + name.split("\n")[0], v, str(s), _pfx(pf, str(s)), g["stem"], True)
                    for v, pf in runs for s in g["draws"]]
    elif "fig_analysis" in figs:
        for name, entry in WORDING.items():
            stem, arms, draws = _wording_entry(entry)
            out += [("wording " + name.split("\n")[0], v, s, _pfx(pf, s), stem, False) for v, pf in arms.values() for s in draws]
    seen, uniq = set(), []
    for r in out:
        if r[1:] not in seen:
            seen.add(r[1:]); uniq.append(r)
    return uniq


def validate_r1(figs):
    """Every December input must pass the tables' own run check (one run directory, n rows, the workload's
    request set, Qwen2.5-7B, energy row where energy is plotted). Returns the list of failures."""
    import make_r1_tables as T
    bad = []
    for panel, v, s, pfx, stem, need_e in needed_runs(figs):
        status, _ = T.run_status(v, s, pfx, stem)
        if status == "ok" or (status == "no-energy" and not need_e):
            continue
        bad.append(f"{panel}: {pfx}-s{s} {v} on {stem}: {status}")
    return bad


if __name__ == "__main__":
    # python3 scripts/make_main_figures.py [outdir]                                   September inputs, as submitted
    # .venv/bin/python scripts/make_main_figures.py --r1 [--only F1,F2] [--partial] [outdir]
    #                                                                                 December inputs (make_r1_tables.figure_inputs)
    # python3 scripts/make_main_figures.py --config CFG.json [--only ...] [--partial] [outdir]
    #                                                                                 same, from a saved config
    args = sys.argv[1:]
    december = False
    if "--config" in args:
        i = args.index("--config")
        cfg = json.load(open(os.path.abspath(args[i + 1])))
        del args[i:i + 2]
        apply_config(cfg); december = True
    if "--r1" in args:
        args.remove("--r1")
        import make_r1_tables
        cfg = make_r1_tables.figure_inputs()
        apply_config(cfg); december = True
    default_out = os.path.join(ROOT, "analysis_output", "figures") if december else os.path.join(ROOT, "analysis_output", "figures_september")
    figs = {"fig_problem", "fig_results", "fig_analysis"} | ({"fig_capsweep"} if december else set())
    if "--only" in args:
        i = args.index("--only")
        figs = set(args[i + 1].split(","))
        del args[i:i + 2]
        if not figs <= {"fig_problem", "fig_results", "fig_analysis", "fig_capsweep"}:
            raise SystemExit(f"--only takes fig_problem,fig_results,fig_analysis,fig_capsweep; got {sorted(figs)}")
    if "--partial" in args:
        PARTIAL = True
        args.remove("--partial")
    out = os.path.abspath(args[0]) if args else default_out
    protected = os.path.join(ROOT, "paper", "figures")
    if os.path.commonpath([out, protected]) == protected:
        raise SystemExit(f"refusing to write into {protected}: the submitted figures are frozen")
    if PARTIAL and os.path.commonpath([out, os.path.join(ROOT, "analysis_output", "figures")]) == os.path.join(ROOT, "analysis_output", "figures"):
        raise SystemExit("--partial figures are a code-path check, not final figures; write them outside analysis_output/figures")
    os.chdir(ROOT)
    if december:
        bad = validate_r1(figs)
        if bad:
            print("inputs missing or failing the run check:\n  " + "\n  ".join(bad))
            if not PARTIAL:
                raise SystemExit("not drawing: run with --only for the figures whose inputs are complete, "
                                 "or --partial into a scratch directory")
    os.makedirs(out, exist_ok=True)
    if december:
        with open(os.path.join(out, "figure_inputs.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1, ensure_ascii=False)
    if {"fig_problem", "fig_results"} & figs:
        rows = measure()
        print("policies (accuracy, J/solved, tool-negative, tool-positive), mean over draws " + ",".join(SEEDS) + f" on {STEM}:")
        for r in rows:
            print(f"  {r['label']:<24} {r['acc']:.3f}  {r['j']:6.1f}  {r['neg']:.3f}  {r['pos']:.3f}")
    if "fig_problem" in figs:
        g = fig_problem(rows, os.path.join(out, "fig_problem.pdf"))
        names = {1: "rescued", 0: "unchanged", -1: "broken"}
        print("gamma by outcome (pooled):", {names[d]: dict(n=v["n"], costlier=v["costlier"], median_s=round(v["median"], 2))
                                             for d, v in g.items()})
    if "fig_results" in figs:
        caps = fig_results(rows, os.path.join(out, "fig_results.pdf"))
        for grp, cap in caps:
            print(f"ceiling capture{' (' + grp['label'] + ')' if grp.get('label') else ''}: (draw, ceiling, best baseline, AgentRT, no route)")
            for s, c, bb, o, nr in cap:
                print(f"  {s}  {c:.3f}  {bb:.1%}  {o:.1%}  " + (f"{nr:.1%}" if nr is not None else "-"))
            print(f"  AgentRT {min(x[3] for x in cap):.1%}-{max(x[3] for x in cap):.1%} (mean {st.mean(x[3] for x in cap):.1%}); "
                  f"best baseline {min(x[2] for x in cap):.1%}-{max(x[2] for x in cap):.1%} (mean {st.mean(x[2] for x in cap):.1%})"
                  + (f"; no route {min(x[4] for x in cap):.1%}-{max(x[4] for x in cap):.1%} (mean {st.mean(x[4] for x in cap):.1%})"
                     if cap[0][4] is not None else ""))
    if "fig_analysis" in figs and WORDING_ARMS is not None:
        # December: the wording comparison alone; the cap sweep moved to fig_capsweep (supplement)
        w = fig_wording(os.path.join(out, "fig_analysis.pdf"))
        print("wording comparison (mean +- 95% t half-width over draws; solved per draw; energy J per draw):")
        for name, g in w.items():
            print(f"  {name.replace(chr(10), ' ')} ({g['stem']}, draws {','.join(g['draws'])}); strongest exposing baseline: "
                  + ", ".join(g["strongest"]))
            for arm, r in g["all_arms"].items():
                mark = "*" if arm in g["arms"] else " "
                print(f"   {mark} {arm:<10} acc {r['acc'][0]:.3f}+-{r['acc'][1]:.3f}  J/solved {r['j'][0]:6.1f}+-{r['j'][1]:5.1f}"
                      f"  solved {r['solved']} (sum {sum(r['solved'])})  energy_j {[round(e, 1) for e in r['energy_j']]}")
        print("  (* = plotted)")
    elif "fig_analysis" in figs:
        sweep, w = fig_analysis(os.path.join(out, "fig_analysis.pdf"))
        print("wording means:", {k.replace("\n", " "): {a: (round(st.mean(v), 3), len(v)) for a, v in arms.items()} for k, arms in w.items()})
    if "fig_capsweep" in figs:
        sweep = fig_capsweep(os.path.join(out, "fig_capsweep.pdf"))
        print("cap sweep (draw 1, e2_mixed; prefill-token equivalent, J/solved, solved, energy J, source):")
        for (v, c), (pte, j) in sorted(sweep.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            n_ok, e, src = SWEEP_SOLVED[(v, c)]
            print(f"  {v:<40} cap {c}: {pte:8.1f}  {j:6.1f}  {n_ok:3d}  {e:8.1f}  {src}")
    if PARTIAL:
        print("PARTIAL run, left out:\n  " + "\n  ".join(SKIPPED or ["nothing"]))
