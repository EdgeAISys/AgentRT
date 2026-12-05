"""The exposure-only ceiling, computed against every exposed arm we ran.

Any policy that merely decides *whether* to show a tool schema is bounded by the oracle
that shows it exactly when it helps: acc <= (solved by no-tool + rescued by the exposed
arm)/n. That bound is a property of the pair (no-tool, exposed arm), so quoting a single
ceiling against a weak arm would overstate the case. Compute it for each arm, and take
the strongest as the honest bound on admission-only methods.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results, OURS_PREFIX  # noqa: E402
import glob, json, re

def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""

def load(seed, variant, prefix="e2-7b"):
    p = eval_results(variant, seed, prefix, optional=True)
    if not p: return None
    return {key(json.loads(l).get("messages")): float(json.loads(l).get("score") or 0) >= 1.0
            for l in open(p)}

# (variant, run prefix). The unforced schema call was run under its own prefix.
ARMS = [("react", "e2-7b"), ("tool-forced", "e2-7b"), ("tool-optional-fewshot", "e2-7b"),
        ("self-debug", "e2-7b"), ("strict-json-guided", "e2-7b"), ("prunetir", "e2-7b"),
        ("self-route", "e2-7b"), ("confidence-gate", "e2-7b"), ("strict-json", "sjson-unforced")]

for seed in ("1", "2", "3"):
    base = load(seed, "no-tool")
    rt = load(seed, "edgepte-learned-runtime-soft-truncate", OURS_PREFIX)
    if not base: continue
    ks = list(base)
    n = len(ks); s0 = sum(base[k] for k in ks)
    print(f"=== seed {seed}: no-tool {s0}/{n} = {s0/n:.3f} ===")
    print(f"{'exposed arm':24s} {'arm acc':>8s} {'rescues':>8s} {'breaks':>7s} {'ceiling':>9s}")
    best = 0.0; best_arm = 0.0; best_arm_name = ""
    for a, pre in ARMS:
        e = load(seed, a, pre)
        if not e: continue
        kk = [k for k in ks if k in e]
        # (s0 + rescue)/n mixes a full-set numerator with a subset term the moment an arm
        # is missing a request, and silently understates the ceiling. Every arm currently
        # covers all n, so require that rather than quietly averaging over different sets.
        if len(kk) != n:
            raise SystemExit(f"seed {seed} arm {a}: covers {len(kk)}/{n} requests; "
                             f"the ceiling is only defined on a common request set")
        rescue = sum(1 for k in kk if e[k] and not base[k])
        brk    = sum(1 for k in kk if base[k] and not e[k])
        arm    = sum(e[k] for k in kk)/len(kk)
        ceil   = (s0 + rescue)/n
        best   = max(best, ceil)
        if arm > best_arm: best_arm, best_arm_name = arm, a
        print(f"{a:24s} {arm:8.3f} {rescue:8d} {brk:7d} {ceil:9.3f}")
    if rt:
        kk = [k for k in ks if k in rt]
        if len(kk) != n:
            raise SystemExit(f"seed {seed}: AgentRT covers {len(kk)}/{n} requests")
        acc = sum(rt[k] for k in kk)/len(kk)
        print(f"{'':24s}")
        print(f"  strongest exposure-only ceiling : {best:.3f}")
        print(f"  best realizable baseline        : {best_arm:.3f}   ({best_arm/best:.1%} of ceiling, {best_arm_name})")
        print(f"  AgentRT                         : {acc:.3f}   ({acc-best:+.3f}, {acc/best:.1%} of ceiling)")
    print()
