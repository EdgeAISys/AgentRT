"""Resolve exactly one policy-variant run directory, and refuse to guess.

Every analysis script used to glob ``..._{variant}_n200_*`` and take ``[0]``. That was
unique right up until the max-token sweep and the 1.5B generality run wrote their own
directories under the same seed-1 prefix. Afterwards the same call returned a
256-token-cap run for one variant and a 1.5B run for another, the scripts kept working,
and the regenerated main table mixed two model sizes and three generation caps without
anything failing. A table that is wrong and a table that is right look identical.

So: the run is named, and anything other than exactly one match is a hard error. The
default tag reproduces the three-seed 7B matrix the paper's main results come from.
"""

from __future__ import annotations

import glob
import os
import sys

# The directory layout run_policy_variants writes:
#   results/smoke_<workload>_s<seed>_<variant>_n<N>_<run tag>_n<N>/<stamp>/eval_results_*.jsonl
# where <run tag> is PTE_RESULT_PREFIX with the variant and sample count appended.
MAIN_PREFIX = "e2-7b"
# AgentRT's main-table run. The baselines were measured under MAIN_PREFIX; AgentRT was
# re-measured on the same board with the runtime executing the exact-compute payload and
# answering directly (AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1), which is
# the route Section 3.2 describes. The earlier template-route run (the model relays the
# runtime's payload) is still under MAIN_PREFIX for comparison.
OURS_PREFIX = "e2-7b-direct"
OURS_VARIANT = "edgepte-learned-runtime-soft-truncate"


def run_tag(variant: str, seed: str, prefix: str = MAIN_PREFIX, n: int = 200) -> str:
    return f"{prefix}-s{seed}-{variant}-n{n}_n{n}"


MAIN_STEM = "e2_mixed"   # workload file stem: e2_mixed (measured), e2p_mixed (held-out paraphrases), e2l_mixed (model-written)


def eval_results(variant: str, seed: str, prefix: str = MAIN_PREFIX,
                 n: int = 200, root: str = "results", optional: bool = False,
                 stem: str = MAIN_STEM):
    """Path to the one ``eval_results_*.jsonl`` for this variant/seed/run.

    Raises rather than picking, because picking is what produced a published table with
    1.5B rows in it. ``optional`` returns None when the run is genuinely absent, but an
    ambiguous match is always fatal: absence is a fact, ambiguity is a coin flip.
    """
    tag = run_tag(variant, seed, prefix, n)
    pattern = os.path.join(
        root, f"smoke_{stem}_n{n}_r0p30_s{seed}_{variant}_n{n}_{tag}",
        "*", "eval_results_*.jsonl")
    hits = sorted(glob.glob(pattern))
    if not hits and optional:
        return None
    if len(hits) != 1:
        sibling = sorted(glob.glob(os.path.join(
            root, f"smoke_{stem}_n{n}_r0p30_s{seed}_{variant}_n{n}_*")))
        raise SystemExit(
            "%s seed %s: expected exactly 1 run for tag %r, found %d.\n"
            "  pattern: %s\n  runs present for this variant/seed:\n    %s"
            % (variant, seed, tag, len(hits), pattern,
               "\n    ".join(os.path.basename(s) for s in sibling) or "(none)"))
    return hits[0]


def _selftest(variants, seeds, prefix=MAIN_PREFIX):
    bad = 0
    for s in seeds:
        for v in variants:
            try:
                eval_results(v, s, prefix)
            except SystemExit as e:
                bad += 1
                print(str(e).splitlines()[0], file=sys.stderr)
    print("resolved %d/%d" % (len(variants) * len(seeds) - bad, len(variants) * len(seeds)))
    return 1 if bad else 0


if __name__ == "__main__":
    VARIANTS = ["no-tool", "tool-forced", "react", "tool-optional-fewshot", "self-debug",
                "confidence-gate", "self-route", "strict-json-guided", "prunetir",
                "edgepte-learned-runtime-soft-truncate"]
    raise SystemExit(_selftest(VARIANTS, ["1", "2", "3"]))
