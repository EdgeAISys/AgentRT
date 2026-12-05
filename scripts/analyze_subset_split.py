"""Split every E2 variant's accuracy into the Math500 half and the synthetic half.

An earlier draft's headline turned out to come entirely from the synthetic
exact-computation subset while the method was *worse* than no-tool on real Math500, so
any new headline has to survive the same subtraction. Rows are matched to the workload
by problem text: the eval jsonl is not stored in workload order, and only the system
prompt differs between variants, so the user turn is the stable key.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results  # noqa: E402
import glob, json, re, sys, statistics as st

SEED = sys.argv[1] if len(sys.argv) > 1 else "1"

def user_text(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""

wl = json.load(open(f"data/e2_mixed_n200_r0p30_s{SEED}.json"))
key2src = {user_text(it.get("messages")): it.get("data_source") for it in wl}
n_math = sum(1 for v in key2src.values() if v == "math500")
print(f"seed {SEED} | workload keys: {len(key2src)} unique ({n_math} math500, {len(key2src)-n_math} synthetic)\n")

VARIANTS = ["no-tool","tool-forced","react","tool-optional-fewshot","self-debug",
            "confidence-gate","self-route","strict-json-guided","prunetir",
            "edgepte-learned-runtime-soft-truncate"]
hdr = f"{'variant':38s} {'overall':>8s} {'math500':>16s} {'synthetic':>16s} {'unmatched':>10s}"
print(hdr); print("-"*len(hdr))
res = {}
for v in VARIANTS:
    p = eval_results(v, SEED, optional=True)
    if not p: continue
    acc = {"math500": [0,0], "synthetic_python_heavy": [0,0]}
    unmatched = 0
    for line in open(p):
        r = json.loads(line)
        src = key2src.get(user_text(r.get("messages")))
        if src is None:
            unmatched += 1; continue
        ok = float(r.get("score") or 0) >= 1.0
        acc[src][0] += ok; acc[src][1] += 1
    m, s = acc["math500"], acc["synthetic_python_heavy"]
    mo = m[0]/m[1] if m[1] else float("nan")
    so = s[0]/s[1] if s[1] else float("nan")
    ov = (m[0]+s[0])/max(m[1]+s[1],1)
    res[v] = (ov, mo, so)
    print(f"{v:38s} {ov:8.3f} {mo:8.3f} ({m[0]:3d}/{m[1]:3d}) {so:8.3f} ({s[0]:2d}/{s[1]:2d}) {unmatched:10d}")

print()
rt = res.get("edgepte-learned-runtime-soft-truncate")
if rt:
    for base in ["no-tool", "self-debug", "tool-optional-fewshot"]:
        b = res.get(base)
        if b:
            print(f"AgentRT - {base:22s}  math500 {rt[1]-b[1]:+.3f}   synthetic {rt[2]-b[2]:+.3f}")
