#!/usr/bin/env bash
# R1 rerun of the two minor September experiments (2026-12-11), one board, one batch:
#   A  generation-cap sweep, draw 1 of e2_mixed (generator wording), 200 requests, caps 256/512/768:
#        never-expose  no-tool                                r1-capsweep-c{cap}-s1
#        Self-Debugging self-debug (corrected few-shot prompt) r1-capsweep-c{cap}-s1
#        AgentRT        edgepte-learned-runtime-soft-truncate, direct answer   r1-capsweep-direct-c{cap}-s1
#      September: scripts/run_maxtok_sweep.sh (maxtok-{cap}-qwen25-7b) and
#                 scripts/run_maxtok_direct_spark2.sh (maxtok-{cap}-direct).
#   B  repair stacked on AgentRT (direct answer + Self-Debugging feedback, explain, 2 rounds), draw 1
#        r1-stack-direct-selfdebug-s1; September: scripts/run_compose_direct_spark2.sh
#      (compose-direct-selfdebug-s1). Its AgentRT reference is r1-capsweep-direct-c768-s1 (identical config).
# Serving profile qwen7b of r1_chain_lib.sh (util 0.35, 32 seqs, ctx 4096, hermes, c=32), as in September.
# Builds checked on the Mac: scripts/check_r1_capstack_builds.py.
# Launch:  nohup setsid bash scripts/chain_r1_capstack_spark1.sh > ~/agentrt/logs/r1_chain_capstack_spark1.log 2>&1 < /dev/null &
# Halt between runs: touch ~/agentrt/R1_STOP. Restart: rm it and launch again (complete runs are skipped).
# Manifest: results/policy_variants/r1_manifest_spark1-capstack.tsv. Last line: R1_CAPSTACK_END.
set -uo pipefail
R1_BOARD=1-capstack
source "$(dirname "$0")/r1_chain_lib.sh"
log "R1 capstack chain start (pid $$)"
preflight

A=edgepte-learned-runtime-soft-truncate
DIRECT=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1)
STACK=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1
       AGENTRT_BASELINE_SELF_DEBUG=1 AGENTRT_BASELINE_SELF_DEBUG_MODE=explain AGENTRT_BASELINE_SELF_DEBUG_ROUNDS=2)
WL=data/e2_mixed_n200_r0p30_s1.json
capenv() { echo "OPENAI_API_EXTRA_PARAMS={\"temperature\":0,\"max_tokens\":$1}"; }
SMOKE_LOG="logs/r1_smoke_checks_spark${R1_BOARD}.log"
SMOKE_FAIL=0
sc() {  # sc KIND CAP PREFIX:VARIANT
  if python3 scripts/r1_capstack_smoke_check.py "$1" "$2" "$WL" "$3" >> "$SMOKE_LOG" 2>&1; then
    log "smoke $1 cap $2 $3 OK: $(tail -1 "$SMOKE_LOG")"
  else
    SMOKE_FAIL=1; log "smoke $1 cap $2 $3 FAILED: $(tail -1 "$SMOKE_LOG")"
  fi
}

# ---------------------------------------------------------------- smoke (n=8, every configuration)
stage_begin SMOKE
for cap in 256 512 768; do
  run_one SMOKE "$WL" 8 "r1capsmoke-c$cap-s1" no-tool qwen7b - -- "$(capenv $cap)"
  run_one SMOKE "$WL" 8 "r1capsmoke-c$cap-s1" self-debug qwen7b - -- "$(capenv $cap)"
  run_one SMOKE "$WL" 8 "r1capsmoke-direct-c$cap-s1" "$A" qwen7b - -- "${DIRECT[@]}" "$(capenv $cap)"
done
run_one SMOKE "$WL" 8 r1capsmoke-stack-s1 "$A" qwen7b - -- "${STACK[@]}"
for cap in 256 512 768; do
  sc never "$cap" "r1capsmoke-c$cap-s1:no-tool"
  sc fewshot "$cap" "r1capsmoke-c$cap-s1:self-debug"
  smoke_check fewshot "$WL" "r1capsmoke-c$cap-s1:self-debug"   # the December standard, unchanged
  [[ -n "${R1_DISABLED[fewshot]:-}" ]] && SMOKE_FAIL=1
  sc direct "$cap" "r1capsmoke-direct-c$cap-s1:$A"
done
sc stack 768 "r1capsmoke-stack-s1:$A"
stage_end SMOKE
if [[ $SMOKE_FAIL -ne 0 ]]; then
  log "smoke failed: no full run started"
  stop_vllm
  log "R1_CAPSTACK_END smoke_failed"
  exit 1
fi

# ---------------------------------------------------------------- A: generation-cap sweep, one batch
stage_begin CAP
for cap in 256 512 768; do
  run_one CAP "$WL" 200 "r1-capsweep-c$cap-s1" no-tool qwen7b - -- "$(capenv $cap)"
  run_one CAP "$WL" 200 "r1-capsweep-c$cap-s1" self-debug qwen7b - -- "$(capenv $cap)"
  run_one CAP "$WL" 200 "r1-capsweep-direct-c$cap-s1" "$A" qwen7b - -- "${DIRECT[@]}" "$(capenv $cap)"
done
stage_end CAP

# ---------------------------------------------------------------- B: repair stacked on AgentRT
stage_begin STACK
run_one STACK "$WL" 200 r1-stack-direct-selfdebug-s1 "$A" qwen7b - -- "${STACK[@]}"
stage_end STACK

stop_vllm
log "R1_CAPSTACK_END"
