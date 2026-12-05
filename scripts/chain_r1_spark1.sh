#!/usr/bin/env bash
# R1 relay chain, Spark 1 (first GB10 board): held-out wording e2p_mixed, model-written e2l_mixed,
# the models whose matrices ran on this board, and the computation-heavy DeepMind workload.
# Launch (returns at once):  nohup setsid bash scripts/chain_r1_spark1.sh > ~/agentrt/logs/r1_chain_spark1.log 2>&1 < /dev/null &
# Halt between runs: touch ~/agentrt/R1_STOP. Restart: rm ~/agentrt/R1_STOP and launch again
# (complete runs are skipped). Manifest: results/policy_variants/r1_manifest_spark1.tsv
set -uo pipefail
R1_BOARD=1
source "$(dirname "$0")/r1_chain_lib.sh"
log "R1 chain Spark 1 start (pid $$)"
preflight

A=edgepte-learned-runtime-soft-truncate
DIRECT=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1)
UNF=(AGENTRT_BASELINE_TOOL_CHOICE=auto)
PF=(AGENTRT_PARSER_FRONT=1)
NOROUTE=(AGENTRT_TEMPLATE_SYNTH=0)
NINE="no-tool tool-forced react tool-optional-fewshot self-debug confidence-gate self-route strict-json-guided prunetir"
wlp() { echo "data/e2p_mixed_n200_r0p30_s$1.json"; }
wll() { echo "data/e2l_mixed_n200_r0p30_s$1.json"; }
wle() { echo "data/e2_mixed_n200_r0p30_s$1.json"; }
wlx() { echo "data/ext_dmmathc_n300_r0p30_s$1.json"; }
fs() { [[ $1 == tool-optional-fewshot || $1 == self-debug ]] && echo fewshot || echo -; }

# ---------------------------------------------------------------- smoke (n=8, held-out draw 1)
stage_begin SMOKE
S1=$(wlp 1)
for v in tool-optional-fewshot self-debug neutral-no-tool neutral-tool; do
  run_one SMOKE "$S1" 8 r1psmoke-s1 "$v" qwen7b -
done
run_one SMOKE "$S1" 8 r1psmoke-pf-s1 no-tool qwen7b - -- "${PF[@]}"
run_one SMOKE "$S1" 8 r1psmoke-pf-sjson-unforced-s1 strict-json qwen7b - -- "${PF[@]}" "${UNF[@]}"
smoke_check fewshot "$S1" r1psmoke-s1:tool-optional-fewshot r1psmoke-s1:self-debug
smoke_check pf      "$S1" r1psmoke-pf-s1:no-tool r1psmoke-pf-sjson-unforced-s1:strict-json
smoke_check neutral "$S1" r1psmoke-s1:neutral-no-tool r1psmoke-s1:neutral-tool
stage_end SMOKE

# ---------------------------------------------------------------- A: same-session anchors (e2p)
stage_begin A
for s in 1 2 3; do
  run_one A "$(wlp $s)" 200 "r1p-7b-s$s" no-tool qwen7b -
  run_one A "$(wlp $s)" 200 "r1p-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one A "$(wlp $s)" 200 "r1p-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
done
stage_end A

stage_begin B1
for s in 1 2 3; do
  for v in tool-optional-fewshot self-debug; do run_one B1 "$(wlp $s)" 200 "r1p-7b-s$s" "$v" qwen7b fewshot; done
done
stage_end B1

stage_begin B3
for s in 1 2 3; do
  for v in no-tool react self-debug; do run_one B3 "$(wlp $s)" 200 "r1p-pf-s$s" "$v" qwen7b pf -- "${PF[@]}"; done
  run_one B3 "$(wlp $s)" 200 "r1p-pf-sjson-unforced-s$s" strict-json qwen7b pf -- "${PF[@]}" "${UNF[@]}"
done
stage_end B3

# ---------------------------------------------------------------- E5: baselines on the model-written workload
stage_begin E5
for s in 1 2 3; do
  for v in no-tool tool-forced react self-debug; do run_one E5 "$(wll $s)" 200 "r1l-7b-s$s" "$v" qwen7b "$(fs $v)"; done
  run_one E5 "$(wll $s)" 200 "r1l-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
done
stage_end E5

# ---------------------------------------------------------------- E1: held-out wording of new draws s4, s5
stage_begin E1
for s in 4 5; do
  for v in $NINE; do run_one E1 "$(wlp $s)" 200 "r1p-7b-s$s" "$v" qwen7b "$(fs $v)"; done
  run_one E1 "$(wlp $s)" 200 "r1p-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one E1 "$(wlp $s)" 200 "r1p-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
  run_one E1 "$(wlp $s)" 200 "r1p-notmpl-s$s" "$A" qwen7b - -- "${NOROUTE[@]}"
  for v in no-tool react self-debug; do run_one E1 "$(wlp $s)" 200 "r1p-pf-s$s" "$v" qwen7b pf -- "${PF[@]}"; done
  run_one E1 "$(wlp $s)" 200 "r1p-pf-sjson-unforced-s$s" strict-json qwen7b pf -- "${PF[@]}" "${UNF[@]}"
  for v in neutral-no-tool neutral-tool; do run_one E1 "$(wlp $s)" 200 "r1p-7b-s$s" "$v" qwen7b neutral; done
done
stage_end E1

# ---------------------------------------------------------------- R: repeat-run noise on e2p s1-s3
stage_begin R
for s in 1 2 3; do
  for v in $NINE; do run_one R "$(wlp $s)" 200 "r1prep-7b-s$s" "$v" qwen7b "$(fs $v)"; done
  run_one R "$(wlp $s)" 200 "r1prep-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one R "$(wlp $s)" 200 "r1prep-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
  run_one R "$(wlp $s)" 200 "r1prep-notmpl-s$s" "$A" qwen7b - -- "${NOROUTE[@]}"
done
stage_end R

# ---------------------------------------------------------------- M: models whose matrices ran on this board (main wording e2)
stage_begin M
# Llama-3.1-8B: corrected self-debug, no-tool anchor, matched-instruction pair
run_one M "$(wle 1)" 200 r1-llama31-8b-s1 no-tool llama8b -
for s in 1 2 3; do run_one M "$(wle $s)" 200 "r1-llama31-8b-s$s" self-debug llama8b fewshot; done
for s in 1 2 3; do
  for v in neutral-no-tool neutral-tool; do run_one M "$(wle $s)" 200 "r1-llama31-8b-s$s" "$v" llama8b neutral; done
done
# Qwen2.5-32B
run_one M "$(wle 1)" 200 r1-qwen25-32b-s1 no-tool qwen32b -
for s in 1 2 3; do run_one M "$(wle $s)" 200 "r1-qwen25-32b-s$s" self-debug qwen32b fewshot; done
# Qwen3.8-27B draw 3 ran on this board (draws 1, 2 on Spark 2); cap 2048, context 8192
run_one M "$(wle 3)" 200 r1-qwen38-27b-s3 self-debug qwen38-27b fewshot
for v in neutral-no-tool neutral-tool; do run_one M "$(wle 3)" 200 r1-qwen38-27b-s3 "$v" qwen38-27b neutral; done
stage_end M

# ---------------------------------------------------------------- E4: computation-heavy DeepMind Mathematics (n=300)
stage_begin E4
for s in 1 2 3; do
  for v in no-tool tool-forced; do run_one E4 "$(wlx $s)" 300 "r1x-dmmathc-7b-s$s" "$v" qwen7b -; done
  run_one E4 "$(wlx $s)" 300 "r1x-dmmathc-7b-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one E4 "$(wlx $s)" 300 "r1x-dmmathc-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
  run_one E4 "$(wlx $s)" 300 "r1x-dmmathc-7b-pf-sjson-unforced-s$s" strict-json qwen7b pf -- "${PF[@]}" "${UNF[@]}"
done
stage_end E4

stop_vllm
log "R1_CHAIN_END"
