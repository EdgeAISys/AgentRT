"""T3: how much does a necessity-only admission policy leave on the table?

Theorem 1 says a policy that sees only whether a request needs a tool cannot ration
optimally inside the set of requests that would benefit; the loss is governed by how
much gain-per-unit-cost varies inside that set. This measures that dispersion directly,
so the size of the composition effect in E1 is predicted before E1 is run.

Arms, per request, matched on problem text:
  a=0  no-tool   the schema is never shown
  a=1  react     the schema is offered and the model decides   (this is *exposure*)
Gain   Delta = correct(react) - correct(no-tool)      in {-1, 0, +1}
Cost   gamma = llm_seconds(react) - llm_seconds(no-tool)
Necessity follows When2Tool's own definition: a request is tool-necessary iff the
no-tool arm fails it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results  # noqa: E402
import glob, json, re, sys
import statistics as st

SEED = sys.argv[1] if len(sys.argv) > 1 else "1"
EXPOSED = sys.argv[2] if len(sys.argv) > 2 else "react"

def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""

def load(variant):
    p = eval_results(variant, SEED)
    out = {}
    for line in open(p):
        r = json.loads(line)
        s = (r.get("time_stats") or {}).get("summary") or {}
        out[key(r.get("messages"))] = (
            float(r.get("score") or 0) >= 1.0,
            float(s.get("total_llm_inference_seconds") or 0.0),
        )
    return out

base, exp = load("no-tool"), load(EXPOSED)
src = {key(i.get("messages")): i.get("data_source")
       for i in json.load(open(f"data/e2_mixed_n200_r0p30_s{SEED}.json"))}
common = [k for k in base if k in exp]
print(f"seed {SEED} | exposed arm = {EXPOSED} | matched {len(common)}/200 requests\n")

rows = []
for k in common:
    ok0, c0 = base[k]; ok1, c1 = exp[k]
    rows.append({"d": int(ok1) - int(ok0), "g": c1 - c0,
                 "necessary": not ok0, "src": src.get(k)})

# --- quadrants: the classic knapsack assumes gamma > 0. Does the data agree? ---
print("Quadrant distribution (Delta = correctness change from exposure, gamma = time change from exposure)")
print(f"{'':22s} {'gamma>0 (more expensive)':>16s} {'gamma<=0 (cheaper)':>18s}")
for dv, name in [(1, "Delta=+1 (rescued)"), (0, "Delta= 0 (no difference)"), (-1, "Delta=-1 (broken)")]:
    a = sum(1 for r in rows if r["d"] == dv and r["g"] > 0)
    b = sum(1 for r in rows if r["d"] == dv and r["g"] <= 0)
    print(f"{name:22s} {a:16d} {b:18d}")

nec = [r for r in rows if r["necessary"]]
non = [r for r in rows if not r["necessary"]]
print(f"\nNecessity positives (no-tool wrong): {len(nec)}   negatives: {len(non)}")
print(f"  Positives rescued by exposure:  {sum(1 for r in nec if r['d']==1)}/{len(nec)}")
print(f"  Negatives broken by exposure:    {sum(1 for r in non if r['d']==-1)}/{len(non)}")

# --- dispersion of the cost inside the necessity-positive class ---
wins = [r for r in nec if r["d"] == 1]
if wins:
    gs = [r["g"] for r in wins]
    print(f"\nNecessity positives rescued: {len(wins)} requests, their exposure cost gamma (seconds):")
    print(f"  min {min(gs):+.2f}  p25 {sorted(gs)[len(gs)//4]:+.2f}  median {st.median(gs):+.2f} "
          f" p75 {sorted(gs)[3*len(gs)//4]:+.2f}  max {max(gs):+.2f}")
    pos = [g for g in gs if g > 0]
    print(f"  Of these, gamma>0: {len(pos)}/{len(gs)}"
          + (f"   spread (p75/p25) = {sorted(pos)[3*len(pos)//4]/max(sorted(pos)[len(pos)//4],1e-9):.2f}x" if len(pos) >= 4 else ""))

# --- the gap curve: optimal rationing vs necessity-only rationing ---
print("\nGain under budget q: optimal (sorted by Delta/gamma) vs necessity policy (indistinguishable within class, taken proportionally)")
print(f"{'q':>6s} {'optimal':>8s} {'necessity':>8s} {'gap':>8s}")
def rank_key(r):
    # dominant (helps and cheaper) first, then by gain per unit cost, then harmful last
    if r["d"] > 0 and r["g"] <= 0: return (0, r["g"])
    if r["d"] > 0:                 return (1, -r["d"]/r["g"])
    return (2, 0)
ranked = sorted(nec, key=rank_key)
total_gain = sum(r["d"] for r in nec if r["d"] > 0)
for q in (0.2, 0.4, 0.6, 0.8, 1.0):
    k = max(1, int(q*len(nec)))
    opt = sum(max(r["d"], 0) for r in ranked[:k])
    neces = q * total_gain            # cannot discriminate inside the class
    print(f"{q:6.1f} {opt:8.1f} {neces:8.1f} {opt-neces:8.1f}")
