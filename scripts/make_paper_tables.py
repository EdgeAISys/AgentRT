"""Emit the three LaTeX tables of Section 2 and 4 from the committed result files.

Regenerating rather than transcribing keeps the paper and the measurements in sync; every
number in these tables traces to results/policy_variants/ and the per-request jsonl.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results, OURS_PREFIX  # noqa: E402
import csv, glob, json, re, statistics as st, sys

SEEDS = ["1", "2", "3"]
ORDER = [("no-tool", "Never expose", "---"),
         ("tool-forced", "Always expose", "---"),
         ("react", "ReAct", r"\citep{yao2022react}"),
         ("tool-optional-fewshot", "Few-shot prompting", "---"),
         ("self-debug", "Self-Debugging-style", r"\citep{chen2024selfdebug}"),
         ("confidence-gate", "Confidence gate", r"\citep{jiang2023flare}"),
         ("self-route", "Self-routing", "---"),
         ("strict-json-guided", "Forced schema-constrained call", "---"),
         ("prunetir", "PruneTIR-style", r"\citep{zhang2026prunetir}"),
         ("strict-json", "Schema-constrained, unforced", "---", "sjson-unforced"),
         ("edgepte-learned-runtime-soft-truncate", r"\textsc{AgentRT}", "ours", OURS_PREFIX),
         ("edgepte-learned-runtime-soft-truncate",
          r"\quad without the runtime-owned route", "ablation", "abl-notmpl")]

def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""

def rows(seed, v, prefix="e2-7b"):
    p = eval_results(v, seed, prefix, optional=True)
    if not p: return None
    out = {}
    for l in open(p):
        r = json.loads(l)
        s = (r.get("time_stats") or {}).get("summary") or {}
        out[key(r.get("messages"))] = (float(r.get("score") or 0) >= 1.0,
                                       float(s.get("total_llm_inference_seconds") or 0.0))
    return out

def energy(seed, prefix="e2-7b"):
    try:
        return {r["variant"]: float(r["energy_j"])
                for r in csv.DictReader(open(f"results/policy_variants/{prefix}-s{seed}_hardware_energy_n200.csv"))}
    except FileNotFoundError:
        return {}

def failures(seed, v, prefix="e2-7b"):
    f = glob.glob(f"results/policy_variants/{prefix}-s{seed}_*_combined.tsv")
    if not f: return {}
    for r in csv.DictReader(open(f[0]), delimiter="\t"):
        if r["variant"] == v: return r
    return {}

# Student-t two-sided 95% multipliers by degrees of freedom. With three draws the normal
# 1.96 understates the half-width by a factor of 2.2, which is the difference between
# intervals that look separated and intervals that overlap.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def ci(xs):
    """Mean and half-width of a 95% t interval. Three draws is not a normal sample."""
    if not xs: return (float("nan"), 0.0)
    if len(xs) < 2: return (xs[0], 0.0)
    t = _T95.get(len(xs) - 1, 1.96)
    return (st.mean(xs), t*st.stdev(xs)/len(xs)**0.5)

def f(m, h, prec=3):
    return f"${m:.{prec}f}\\pm{h:.{prec}f}$" if h else f"${m:.{prec}f}$"

src = {s: {key(i.get("messages")): i.get("data_source")
           for i in json.load(open(f"data/e2_mixed_n200_r0p30_s{s}.json"))} for s in SEEDS}

# ---------- Table 1: main results, accuracy split and cost in one table ----------
# Previously two tables. At nine pages the duplicated row labels and second caption cost
# more than they explain, so the columns are merged and the per-request failure counts move
# to the appendix.
print(r"""\begin{table}[t]
\centering\small
\caption{Mixed workload, Qwen2.5-7B on GB10, $N{=}200$ per draw, mean $\pm$ half-width of a
Student-$t$ 95\% interval over three matched draws. The last two columns split accuracy by
whether the request needs a tool.}
\label{tab:main}
\vspace{3pt}
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{lrrrr}
\toprule
Policy & Accuracy & J/solved & No tool & Tool \\
\midrule""")
for entry in ORDER:
    v, name, cite = entry[0], entry[1], entry[2]
    prefix = entry[3] if len(entry) > 3 else "e2-7b"
    accs, js, mm, yy = [], [], [], []
    for s in SEEDS:
        r = rows(s, v, prefix)
        if not r: continue
        a = sum(ok for ok, _ in r.values())/len(r); accs.append(a)
        e = energy(s, prefix).get(v)
        if e and a > 0: js.append(e/(a*len(r)))
        m = [ok for k, (ok, _) in r.items() if src[s].get(k) == "math500"]
        y = [ok for k, (ok, _) in r.items() if src[s].get(k) == "synthetic_python_heavy"]
        if m: mm.append(sum(m)/len(m))
        if y: yy.append(sum(y)/len(y))
    if not accs: continue
    # The citation rides with the policy name rather than in its own column: at the
    # paper's text width a separate Source column pushed the last column off the page.
    label = name if cite in ("---", "ours", "ablation") else f"{name}~{cite}"
    print(f"{label} & {f(*ci(accs))} & {f(*ci(js),1)} & {f(*ci(mm))} & {f(*ci(yy))} \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")

# ---------- Table 3: component ablation ----------
# One ladder, one gate, one workload: only which runtime components are switched on
# varies. The sidecar is present throughout; the row that removes it is in Table 1.
LADDER = [("edgepte-learned-gate", "ablate-direct", "Admission only"),
          ("edgepte-learned-runtime", "ablate-direct",
           r"\quad + trajectory budget and payload repair"),
          ("edgepte-learned-runtime-soft-truncate", OURS_PREFIX, r"\quad + output guard (full)")]
print(r"""
\begin{table}[t]
\centering\small
\caption{Component ablation on the mixed workload, three draws, same gate and route
throughout.}
\label{tab:ablation}
\begin{tabular}{lrrr}
\toprule
Configuration & Accuracy & Calls & Empty obs. \\
\midrule""")
for v, pfx, name in LADDER:
    accs, calls, empt = [], [], []
    for sd in SEEDS:
        r = rows(sd, v, pfx)
        if not r: continue
        accs.append(sum(ok for ok, _ in r.values())/len(r))
        fr = failures(sd, v, pfx)
        if fr.get("tool_calls_per_sample"): calls.append(float(fr["tool_calls_per_sample"]))
        if fr.get("empty_stdout") is not None: empt.append(float(fr["empty_stdout"]))
    if not accs: continue
    print(f"{name} & {f(*ci(accs))} & {f(*ci(calls))} & {st.mean(empt):.0f} \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")

# ---------- Table 4: quadrants ----------
# Tabulated on one draw, but the caption's generalizations are checked on all three: the
# share of requests that are cheaper with tools exposed is 67.5%, 65.5% and 52.0%, so
# "two thirds" was true of the tabulated draw and not of the third. What is stable is the
# share of *rescued* requests that cost more, which is what the argument needs.
base, exp = rows("1", "no-tool"), rows("1", "react")
ks = [k for k in base if k in exp]
q = {}
for k in ks:
    d = int(exp[k][0]) - int(base[k][0])
    g = exp[k][1] - base[k][1]
    q[(d, g > 0)] = q.get((d, g > 0), 0) + 1

cheaper, rescued_dearer, rescued = [], [], []
for seed in SEEDS:
    b, e = rows(seed, "no-tool"), rows(seed, "react")
    kk = [k for k in b if k in e]
    cheaper.append(sum(1 for k in kk if e[k][1] - b[k][1] <= 0) / len(kk))
    r = [k for k in kk if int(e[k][0]) - int(b[k][0]) > 0]
    rescued.append(len(r))
    rescued_dearer.append(sum(1 for k in r if e[k][1] - b[k][1] > 0))
frac = lambda xs: "$%s$ and $%s$" % ("$, $".join("%.0f\\%%" % (100*x) for x in xs[:-1]), "%.0f\\%%" % (100*xs[-1]))
_pairs = ["$%d$ of $%d$" % (a, b) for a, b in zip(rescued_dearer, rescued)]
dearer = ", ".join(_pairs[:-1]) + " and " + _pairs[-1]
print(r"""
\begin{table}[t]
\centering\small
\caption{Joint distribution of exposure gain $\Delta$ and exposure cost $\gamma$ over the
$200$ requests of one draw, with exposure instantiated as ReAct-style optional tool use.
Exposure makes a request cheaper more often than costlier, on """ + frac(cheaper) + r""" of
requests across the three draws, and among the requests exposure rescues almost none cost
more, at """ + dearer + r""". The requests that benefit are not the expensive ones, so
admission is not an allocation problem on this workload.}
\label{tab:quadrants}
\begin{tabular}{lrr}
\toprule
 & $\gamma>0$ (exposure costs more) & $\gamma\le 0$ (exposure costs less) \\
\midrule""")
for d, lab in [(1, r"$\Delta=+1$ (rescued)"), (0, r"$\Delta=0$ (no change)"), (-1, r"$\Delta=-1$ (broken)")]:
    print(f"{lab} & {q.get((d, True), 0)} & {q.get((d, False), 0)} \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")
