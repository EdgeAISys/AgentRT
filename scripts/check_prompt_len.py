"""Report whether a workload's prompts fit the served context window.

Exit codes are distinct on purpose. A run whose prompts overflow fails every request with
an HTTP 400 and produces a table of zeros that looks like a finding -- that is how the
API-registry experiment was recorded twice before anyone read the error field. But a
checker that cannot run must not be reported as a length problem either, so:

    0  prompts fit
    2  prompts are too long -- caller should abort
    3  the check could not run -- caller should warn and proceed

    python check_prompt_len.py <workload.json> [--reserve 768]
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload")
    ap.add_argument("--reserve", type=int, default=768,
                    help="tokens to leave for generation")
    ap.add_argument("--context", type=int,
                    default=int(os.environ.get("VLLM_MAX_MODEL_LEN", "4096")))
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER_PATH", ""))
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        with open(args.workload, encoding="utf-8") as f:
            wl = json.load(f)
        lens = [len(tok.apply_chat_template(i["messages"], tokenize=True)) for i in wl]
    except Exception as exc:  # noqa: BLE001 - any failure here means "cannot check"
        print(f"prompt-length check could not run: {type(exc).__name__}: {exc}")
        return 3

    lens.sort()
    room = args.context - args.reserve
    print(f"prompt tokens over {len(lens)} requests: max {lens[-1]} "
          f"p90 {lens[int(0.9 * (len(lens) - 1))]} median {lens[len(lens) // 2]} "
          f"| context {args.context}, room for prompt {room}")
    if lens[-1] > room:
        over = sum(1 for x in lens if x > room)
        print(f"  {over}/{len(lens)} requests do not fit")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
