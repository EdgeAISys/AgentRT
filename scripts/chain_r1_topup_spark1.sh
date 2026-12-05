#!/usr/bin/env bash
# R1 top-up stage T, Spark 1 (held-out wording e2p_mixed, draws 1-5): the two partial ablation
# rows under the direct-answer route, Qwen2.5-7B. Started by scripts/r1_wait_then_topup.sh after
# the main chain has ended; appends to the main chain's log and manifest.
#   a  r1p-ablate-direct-s{s}  edgepte-learned-gate     (admission + runtime route)
#   b  r1p-ablate-direct-s{s}  edgepte-learned-runtime  (+ budget, payload repair, no truncation)
#   c  r1l-7b-direct-s{1,2,3}  AgentRT, model-written e2l_mixed (December runs for the rewrites row)
# No September held-out run of these exists; on the Mac the takeover set of both builds equals
# that of the December AgentRT run r1p-7b-direct-s1 (scripts/check_r1_topup_builds.py).
# Halt: touch ~/agentrt/R1_STOP.
set -uo pipefail
R1_BOARD=1
source "$(dirname "$0")/r1_chain_lib.sh"
log "R1 top-up Spark 1 start (pid $$)"
preflight

DIRECT=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1)
wlp() { echo "data/e2p_mixed_n200_r0p30_s$1.json"; }

stage_begin T
for s in 1 2 3 4 5; do
  for v in edgepte-learned-gate edgepte-learned-runtime; do
    run_one T "$(wlp $s)" 200 "r1p-ablate-direct-s$s" "$v" qwen7b - -- "${DIRECT[@]}"
  done
done
wll() { echo "data/e2l_mixed_n200_r0p30_s$1.json"; }
for s in 1 2 3; do
  run_one T "$(wll $s)" 200 "r1l-7b-direct-s$s" edgepte-learned-runtime-soft-truncate qwen7b - -- "${DIRECT[@]}"
done
stage_end T

stop_vllm
log "R1_TOPUP_END"
