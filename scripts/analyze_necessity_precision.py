"""Is "does this request need a tool" the same question as "does exposing tools help"?

When2Tool defines a task as tool-necessary iff the no-tool arm fails it, and
Probe&Prefill predicts exactly that label. This measures how far that label is from the
quantity an admission policy actually needs, Delta(x) > 0, by scoring oracles that are
perfect at each.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results  # noqa: E402
import glob, json, re, sys

def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""

def load(seed, variant):
    p = eval_results(variant, seed, optional=True)
    if not p: return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        s = (r.get("time_stats") or {}).get("summary") or {}
        out[key(r.get("messages"))] = (float(r.get("score") or 0) >= 1.0,
                                       float(s.get("total_llm_inference_seconds") or 0.0))
    return out

for seed in ("1", "2", "3"):
    base, exp = load(seed, "no-tool"), load(seed, "react")
    agentrt = load(seed, "edgepte-learned-runtime-soft-truncate")
    if not base or not exp: continue
    ks = [k for k in base if k in exp]
    n = len(ks)
    solved_base = sum(base[k][0] for k in ks)

    necessary = [k for k in ks if not base[k][0]]          # no-tool fails  -> "tool necessary"
    helps     = [k for k in ks if exp[k][0] and not base[k][0]]   # exposure rescues
    hurts     = [k for k in ks if base[k][0] and not exp[k][0]]   # exposure breaks

    # Oracle A: perfect necessity. Expose exactly the requests no-tool would fail.
    oracle_nec = solved_base + len(helps)
    # Oracle B: perfect Delta. Expose only where exposure actually helps.
    oracle_delta = solved_base + len(helps)   # identical numerator...
    # ...but they differ in how many requests they expose, i.e. in precision:
    print(f"=== seed {seed} (n={n}) ===")
    print(f"  no-tool solves                      {solved_base}/{n} = {solved_base/n:.3f}")
    print(f"  tool-necessary (no-tool fails)      {len(necessary)}")
    print(f"  of those, exposure actually rescues {len(helps)}  -> P(helps | necessary) = {len(helps)/max(len(necessary),1):.3f}")
    print(f"  exposure breaks (was right, now wrong) {len(hurts)}")
    print(f"  react (expose everything)           {solved_base + len(helps) - len(hurts)}/{n} = {(solved_base+len(helps)-len(hurts))/n:.3f}")
    print(f"  perfect-necessity oracle            {oracle_nec}/{n} = {oracle_nec/n:.3f}   (exposes {len(necessary)} requests)")
    print(f"  perfect-Delta oracle                {oracle_delta}/{n} = {oracle_delta/n:.3f}   (exposes {len(helps)} requests)")
    print(f"    -> same accuracy, but the Delta oracle reaches it while exposing "
          f"{len(helps)}/{len(necessary)} = {len(helps)/max(len(necessary),1):.0%} as many requests")
    if agentrt:
        ka = [k for k in ks if k in agentrt]
        # sa is counted over ka but compared against oracle_nec, which is counted over n.
        # Equal today; a difference would make the comparison meaningless without failing.
        if len(ka) != n:
            raise SystemExit(f"seed {seed}: AgentRT covers {len(ka)}/{n} requests")
        sa = sum(agentrt[k][0] for k in ka)
        print(f"  AgentRT                             {sa}/{len(ka)} = {sa/max(len(ka),1):.3f}"
              f"   ({sa-oracle_nec:+d} vs the perfect-necessity oracle)")
    print()
