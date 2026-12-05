#!/usr/bin/env python3
"""Did the per-request admission record reach the result rows, and does it agree with the
run-level summary?

`finalize_state` copies a fixed field list, so `state["agentrt"]` did not survive into the
output until it was patched to carry it. Every per-request E1 analysis is built on that
record, so it is worth checking on real output rather than assuming: absent, misaligned or
inconsistent records would all look like a clean run.

The load-bearing assertion is the last one. A denied request that still executed a tool
would mean admission is decorative, which is the failure this whole experiment turns on.

  bash scripts/spark_when2tool.sh python /agentrt/scripts/check_e1_records.py \
      /w2t/outputs/e1/agentrt_p0.25.json
"""

from __future__ import annotations

import collections
import json
import sys


def main(path: str) -> int:
    rows = json.load(open(path))
    n = len(rows)
    have = [r for r in rows if "agentrt" in r]
    print("rows %d | with agentrt record %d" % (n, len(have)))
    if len(have) != n:
        print("FAIL: %d rows carry no admission record" % (n - len(have)))
        return 1

    adm = [r["agentrt"]["admission"] for r in have]
    admitted = sum(1 for a in adm if a["admit"])
    print("admitted %d | denied %d" % (admitted, len(adm) - admitted))
    print("enforcement:", dict(collections.Counter(a["enforcement"] for a in adm)))
    print("record keys:", sorted(have[0]["agentrt"]))

    summary = (json.load(open(path.replace(".json", "_metrics.json"))).get("agentrt") or {})
    print("run-level summary:", {k: summary.get(k) for k in
          ("admitted", "denied", "steered_away", "tool_calls_executed", "tool_calls_blocked")})
    if summary.get("admitted") != admitted:
        print("FAIL: per-request admitted %d != summary %d" % (admitted, summary.get("admitted")))
        return 1

    bad = [r for r in have
           if not r["agentrt"]["admission"]["admit"] and int(r.get("tool_calls") or 0) > 0]
    print("denied requests that still executed a tool: %d" % len(bad))
    if bad:
        for r in bad[:3]:
            print("   id=%s tool_calls=%s" % (r.get("id"), r.get("tool_calls")))
        return 1

    removed = sum(r["agentrt"].get("tokens_truncated", 0) for r in have)
    charged = sum(int(r.get("prefill_tokens") or 0) for r in have)
    print("prompt tokens charged %d; of those %d were removed by the guard before being "
          "sent again (%.1f%%), so the benchmark's token cost overstates this policy"
          % (charged, removed, 100.0 * removed / charged if charged else 0.0))
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
