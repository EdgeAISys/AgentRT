"""Why is Self-Debugging cheaper than never-expose? Count what each variant decodes.

Energy here is power x time and power is near-constant across variants, so the whole
J/solved difference is wall-clock, which is decode-bound. If never-expose really is
burning its full generation budget on problems it cannot solve, it should show both far
more generated tokens per sample and far more generations that stop at the cap.

Both the seed and the generation cap used to be module constants, and the run was picked
by a glob that matched the max-token sweep as well as the main run. The reported
"reaches the cap on 31.5% of requests" was then computed against a 768 threshold on a run
capped at 256, where it is structurally zero. Now the run is named and the cap is derived
from it, and both are printed.
"""
from __future__ import annotations

import json, os, re, statistics as st, sys
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import MAIN_PREFIX, OURS_PREFIX, eval_results  # noqa: E402

# The default in scripts/run_policy_variants_5090.sh; the max-token sweep overrides it
# per point and encodes the value in its run prefix.
DEFAULT_CAP = 768

SEED = sys.argv[1] if len(sys.argv) > 1 else "1"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else MAIN_PREFIX
MODEL = sys.argv[3] if len(sys.argv) > 3 else "Qwen2.5-7B-Instruct"


def cap_of(prefix: str) -> int:
    m = re.match(r"maxtok-(\d+)", prefix)
    return int(m.group(1)) if m else DEFAULT_CAP


CAP = cap_of(PREFIX)
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/" + MODEL))

print(f"run prefix {PREFIX!r}, seed {SEED}, generation cap {CAP}, tokenizer {MODEL}\n")
hdr = (f"{'variant':24s} {'n':>4s} {'gen_tok/sample':>15s} {'max_single_turn':>16s} "
       f"{'hit_cap':>8s} {'hit_cap%':>9s} {'asst_turns':>11s}")
print(hdr); print("-" * len(hdr))
for v in ["no-tool", "tool-forced", "react", "tool-optional-fewshot", "self-debug",
          "edgepte-learned-runtime-soft-truncate"]:
    pfx = OURS_PREFIX if (v == "edgepte-learned-runtime-soft-truncate" and PREFIX == MAIN_PREFIX) else PREFIX
    path = eval_results(v, SEED, pfx, optional=True)
    if not path:
        print(f"{v:24s}  (not run under this prefix)"); continue
    gens, turns, hit, biggest = [], [], 0, 0
    for line in open(path):
        r = json.loads(line)
        msgs = r.get("messages") or r.get("conversation") or []
        asst = [m for m in msgs if m.get("role") == "assistant"]
        # A request the runtime answered itself has no model turn: its final message was
        # written by the runtime, so it generated no tokens and cannot have hit the cap.
        tl = ((r.get("time_stats") or {}).get("timeline") or [])
        if any(e.get("type") == "agentrt_direct_final_answer" for e in tl if isinstance(e, dict)):
            asst = []
        lens = [len(tok.encode(str(m.get("content") or ""), add_special_tokens=False)) for m in asst]
        gens.append(sum(lens)); turns.append(len(asst))
        if lens:
            biggest = max(biggest, max(lens))
            # A turn within 8 tokens of the cap was almost certainly truncated by it.
            if max(lens) >= CAP - 8:
                hit += 1
    pct = 100.0 * hit / len(gens) if gens else float("nan")
    print(f"{v:24s} {len(gens):4d} {st.mean(gens):15.0f} {biggest:16d} "
          f"{hit:8d} {pct:8.1f}% {st.mean(turns):11.2f}")
