#!/usr/bin/env bash
# R1 top-up stage T, Spark 2 (generator wording e2_mixed, draws 1-5): the Qwen2.5-7B rows of the
# main tables that chain_r1_spark2.sh does not rerun. Started by scripts/r1_wait_then_topup.sh
# after the main chain has ended; appends to the main chain's log and manifest.
#   a  r1-ablate-direct-s{s}  edgepte-learned-gate     direct-answer env (admission + runtime route)
#   b  r1-ablate-direct-s{s}  edgepte-learned-runtime  direct-answer env (+ budget, payload repair)
#   d  r1-7b-preexec-s{s}     AgentRT, pre-executed, direct answer off (model copies the result)
#   c  r1-7b-relay-s{s}       AgentRT, template route (model relays the payload). HELD unless
#      ~/agentrt/R1_TOPUP_RELAY_OK exists when the chain reaches it: the current build of this
#      route differs from the September e2-7b-s1 records (parser revision of 09-11; it equals
#      e2-7b-v2-s1), see scripts/check_r1_topup_builds.py.
# Builds checked on the Mac: scripts/check_r1_topup_builds.py. Halt: touch ~/agentrt/R1_STOP.
set -uo pipefail
R1_BOARD=2
source "$(dirname "$0")/r1_chain_lib.sh"
log "R1 top-up Spark 2 start (pid $$)"
preflight

A=edgepte-learned-runtime-soft-truncate
DIRECT=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1)
PREEXEC=(AGENTRT_TEMPLATE_PREEXEC=1)
wl() { echo "data/e2_mixed_n200_r0p30_s$1.json"; }

stage_begin T
for s in 1 2 3 4 5; do
  for v in edgepte-learned-gate edgepte-learned-runtime; do
    run_one T "$(wl $s)" 200 "r1-ablate-direct-s$s" "$v" qwen7b - -- "${DIRECT[@]}"
  done
  run_one T "$(wl $s)" 200 "r1-7b-preexec-s$s" "$A" qwen7b - -- "${PREEXEC[@]}"
done
for s in 1 2 3 4 5; do
  if [[ -f ~/agentrt/R1_TOPUP_RELAY_OK ]]; then
    run_one T "$(wl $s)" 200 "r1-7b-relay-s$s" "$A" qwen7b -
  else
    log "R1_RUN_HELD r1-7b-relay-s$s $A (build differs from September e2-7b-s1; not approved)"
  fi
done
stage_end T

stop_vllm
log "R1_TOPUP_END"
