#!/usr/bin/env bash
# R1 relay chain, Spark 2 (second GB10 board, the main table's board): main wording e2_mixed.
# Launch (returns at once):  nohup setsid bash scripts/chain_r1_spark2.sh > ~/agentrt/logs/r1_chain_spark2.log 2>&1 < /dev/null &
# Halt between runs: touch ~/agentrt/R1_STOP. Restart: rm ~/agentrt/R1_STOP and launch again
# (complete runs are skipped). Manifest: results/policy_variants/r1_manifest_spark2.tsv
set -uo pipefail
R1_BOARD=2
source "$(dirname "$0")/r1_chain_lib.sh"
log "R1 chain Spark 2 start (pid $$)"
preflight

A=edgepte-learned-runtime-soft-truncate
DIRECT=(AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1)
UNF=(AGENTRT_BASELINE_TOOL_CHOICE=auto)
PF=(AGENTRT_PARSER_FRONT=1)
NOROUTE=(AGENTRT_TEMPLATE_SYNTH=0)
NINE="no-tool tool-forced react tool-optional-fewshot self-debug confidence-gate self-route strict-json-guided prunetir"
wl() { echo "data/e2_mixed_n200_r0p30_s$1.json"; }

# ---------------------------------------------------------------- smoke (n=8, draw 1)
stage_begin SMOKE
S1=$(wl 1)
for v in tool-optional-fewshot self-debug neutral-no-tool neutral-tool toolrl; do
  run_one SMOKE "$S1" 8 r1smoke-s1 "$v" qwen7b -
done
run_one SMOKE "$S1" 8 r1smoke-pf-s1 no-tool qwen7b - -- "${PF[@]}"
run_one SMOKE "$S1" 8 r1smoke-pf-sjson-unforced-s1 strict-json qwen7b - -- "${PF[@]}" "${UNF[@]}"
smoke_check fewshot "$S1" r1smoke-s1:tool-optional-fewshot r1smoke-s1:self-debug
smoke_check pf      "$S1" r1smoke-pf-s1:no-tool r1smoke-pf-sjson-unforced-s1:strict-json
smoke_check neutral "$S1" r1smoke-s1:neutral-no-tool r1smoke-s1:neutral-tool
smoke_check toolrl  "$S1" r1smoke-s1:toolrl
stage_end SMOKE

# ---------------------------------------------------------------- A: same-session anchors
stage_begin A
for s in 1 2 3; do
  run_one A "$(wl $s)" 200 "r1-7b-s$s" no-tool qwen7b -
  run_one A "$(wl $s)" 200 "r1-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one A "$(wl $s)" 200 "r1-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
done
stage_end A

# ---------------------------------------------------------------- B1: corrected few-shot
stage_begin B1
for s in 1 2 3; do
  for v in tool-optional-fewshot self-debug; do run_one B1 "$(wl $s)" 200 "r1-7b-s$s" "$v" qwen7b fewshot; done
done
stage_end B1

# ---------------------------------------------------------------- B3: parser in front of baselines
stage_begin B3
for s in 1 2 3; do
  for v in no-tool react self-debug; do run_one B3 "$(wl $s)" 200 "r1-pf-s$s" "$v" qwen7b pf -- "${PF[@]}"; done
  run_one B3 "$(wl $s)" 200 "r1-pf-sjson-unforced-s$s" strict-json qwen7b pf -- "${PF[@]}" "${UNF[@]}"
done
stage_end B3

# ---------------------------------------------------------------- B2: matched-instruction pair, ToolRL template
stage_begin B2
for s in 1 2 3; do
  for v in neutral-no-tool neutral-tool; do run_one B2 "$(wl $s)" 200 "r1-7b-s$s" "$v" qwen7b neutral; done
  run_one B2 "$(wl $s)" 200 "r1-7b-s$s" toolrl qwen7b toolrl
done
stage_end B2

# ---------------------------------------------------------------- E3: enforcement sweep, model writes the calls
stage_begin E3
for s in 1 2 3; do
  run_one E3 "$(wl $s)" 200 "r1-notmpl-s$s" "$A" qwen7b - -- "${NOROUTE[@]}"   # default: 512 chars / 20 lines, 1 turn / 1 call
  run_one E3 "$(wl $s)" 200 "r1-notmpl-tr128-s$s"  "$A" qwen7b - -- "${NOROUTE[@]}" EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS=128  EDGEPTE_TRUNCATE_STDOUT_MAX_LINES=5
  run_one E3 "$(wl $s)" 200 "r1-notmpl-tr2048-s$s" "$A" qwen7b - -- "${NOROUTE[@]}" EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS=2048 EDGEPTE_TRUNCATE_STDOUT_MAX_LINES=80
  run_one E3 "$(wl $s)" 200 "r1-notmpl-troff-s$s"  "$A" qwen7b - -- "${NOROUTE[@]}" EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS=0    EDGEPTE_TRUNCATE_STDOUT_MAX_LINES=0
  for b in 2 3 5; do
    run_one E3 "$(wl $s)" 200 "r1-notmpl-b$b-s$s" "$A" qwen7b - -- "${NOROUTE[@]}" EDGEPTE_MAX_TOOL_TURNS=$b EDGEPTE_MAX_TOOL_CALLS=$b
  done
done
stage_end E3

# ---------------------------------------------------------------- E1: new draws s4, s5 (Math500 index >= 200)
stage_begin E1
for s in 4 5; do
  for v in $NINE; do run_one E1 "$(wl $s)" 200 "r1-7b-s$s" "$v" qwen7b "$([[ $v == tool-optional-fewshot || $v == self-debug ]] && echo fewshot || echo -)"; done
  run_one E1 "$(wl $s)" 200 "r1-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one E1 "$(wl $s)" 200 "r1-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
  run_one E1 "$(wl $s)" 200 "r1-notmpl-s$s" "$A" qwen7b - -- "${NOROUTE[@]}"
  for v in no-tool react self-debug; do run_one E1 "$(wl $s)" 200 "r1-pf-s$s" "$v" qwen7b pf -- "${PF[@]}"; done
  run_one E1 "$(wl $s)" 200 "r1-pf-sjson-unforced-s$s" strict-json qwen7b pf -- "${PF[@]}" "${UNF[@]}"
  for v in neutral-no-tool neutral-tool; do run_one E1 "$(wl $s)" 200 "r1-7b-s$s" "$v" qwen7b neutral; done
done
stage_end E1

# ---------------------------------------------------------------- R: repeat-run noise on s1-s3
stage_begin R
for s in 1 2 3; do
  for v in $NINE; do run_one R "$(wl $s)" 200 "r1rep-7b-s$s" "$v" qwen7b "$([[ $v == tool-optional-fewshot || $v == self-debug ]] && echo fewshot || echo -)"; done
  run_one R "$(wl $s)" 200 "r1rep-sjson-unforced-s$s" strict-json qwen7b - -- "${UNF[@]}"
  run_one R "$(wl $s)" 200 "r1rep-7b-direct-s$s" "$A" qwen7b - -- "${DIRECT[@]}"
  run_one R "$(wl $s)" 200 "r1rep-notmpl-s$s" "$A" qwen7b - -- "${NOROUTE[@]}"
done
stage_end R

# ---------------------------------------------------------------- E2: load sweep (max-num-seqs 128 fixed for the whole sweep)
stage_begin E2
for c in 16 32 64 128; do
  run_one E2 "$(wl 1)" 200 "r1load-c$c-s1" no-tool     qwen7b-load - -- PTE_MAX_CONCURRENT=$c
  run_one E2 "$(wl 1)" 200 "r1load-c$c-s1" tool-forced qwen7b-load - -- PTE_MAX_CONCURRENT=$c
  run_one E2 "$(wl 1)" 200 "r1load-c$c-sjson-unforced-s1" strict-json qwen7b-load - -- PTE_MAX_CONCURRENT=$c "${UNF[@]}"
  run_one E2 "$(wl 1)" 200 "r1load-c$c-direct-s1" "$A" qwen7b-load - -- PTE_MAX_CONCURRENT=$c "${DIRECT[@]}"
  for p in "r1load-c$c-s1" "r1load-c$c-sjson-unforced-s1" "r1load-c$c-direct-s1"; do
    f="results/policy_variants/${p}_e2_mixed_n200_r0p30_s1_n200_combined.tsv"
    [[ -f "$f" ]] && python scripts/summarize_latency_cdf.py --combined-tsv "$f" \
      --output-csv "results/policy_variants/${p}_latency_n200.csv" --output-md "results/policy_variants/${p}_latency_n200.md" >/dev/null 2>&1
  done
done
stop_vllm; R1_SERVE=""   # standard config (max-num-seqs 32) is restored by the next serve
stage_end E2

# ---------------------------------------------------------------- M: other models that ran on this board
stage_begin M
# Qwen2.5-1.5B (one draw; its matrix had tool-optional-fewshot)
run_one M "$(wl 1)" 200 r1-gen-1p5b-s1 no-tool qwen15b -
for v in tool-optional-fewshot self-debug; do run_one M "$(wl 1)" 200 r1-gen-1p5b-s1 "$v" qwen15b fewshot; done
# Mistral-7B-v0.3, Qwen3-8B (family matrix: self-debug, no few-shot row)
for pair in mistral-7b:mistral7b qwen3-8b:qwen3-8b; do
  tag=${pair%%:*}; prof=${pair#*:}
  run_one M "$(wl 1)" 200 "r1-$tag-s1" no-tool "$prof" -
  for s in 1 2 3; do run_one M "$(wl $s)" 200 "r1-$tag-s$s" self-debug "$prof" fewshot; done
done
# Qwen3.8-27B, draws 1 and 2 ran on this board (draw 3 on Spark 1); cap 2048, context 8192
run_one M "$(wl 1)" 200 r1-qwen38-27b-s1 no-tool qwen38-27b -
for s in 1 2; do run_one M "$(wl $s)" 200 "r1-qwen38-27b-s$s" self-debug qwen38-27b fewshot; done
for s in 1 2; do
  for v in neutral-no-tool neutral-tool; do run_one M "$(wl $s)" 200 "r1-qwen38-27b-s$s" "$v" qwen38-27b neutral; done
done
stage_end M

stop_vllm
log "R1_CHAIN_END"
