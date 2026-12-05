#!/usr/bin/env python3
"""Does the affordability gate discriminate on this workload, or is it denying at random?

Admission compares a score against a calibrated bar. The score is coarse -- on When2Tool a
large majority of requests get the identical gate score -- so a per-request tiebreak was
added to give the pressure knob resolution. Within a tie that tiebreak is a hash, which is
the right choice when the gate genuinely cannot separate requests, but it means a denial
inside the tie group carries no information.

This reports what fraction of denials fall inside the tie group, and how accuracy differs
between admitted and denied requests. If the gate discriminates, denied requests should be
ones exposure would not have helped.
"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, "/w2t/src")
from utils import item_final_eval  # noqa: E402


def main(path: str) -> int:
    rows = json.load(open(path))
    have = [r for r in rows if "agentrt" in r]
    if not have:
        print("no per-request records in %s" % path)
        return 1
    denied = [r for r in have if not r["agentrt"]["admission"]["admit"]]
    admitted = [r for r in have if r["agentrt"]["admission"]["admit"]]
    if not denied:
        print("%s: nothing denied" % os.path.basename(path))
        return 0

    # The tiebreak lives in [0,1), so the integer part of the score is the gate's own
    # verdict. A denial with integer part 0 is a denial the gate had no reason for.
    tie = [r for r in denied if int(r["agentrt"]["admission"]["score"]) == 0]
    acc = lambda rs: sum(1 for r in rs if item_final_eval(r)[3]) / len(rs) if rs else float("nan")
    print("%-24s denied %3d | of those %3d (%4.1f%%) scored 0, i.e. inside the tie group"
          % (os.path.basename(path).replace(".json", ""), len(denied), len(tie),
             100.0 * len(tie) / len(denied)))
    print("%-24s accuracy: admitted %.3f | denied %.3f | denied-in-tie %.3f"
          % ("", acc(admitted), acc(denied), acc(tie)))
    return 0


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
