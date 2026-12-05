#!/usr/bin/env bash
# Spark 2: Qwen3.8-27B draws 2 and 3 (draw 1 completed on 09-21 before a stale launcher
# replaced the vLLM container), same settings as chain_qwen38_27b_cap2048_spark2.sh, then
# the pre-executed variants on all three draws. Log: ~/agentrt/logs/fam_qwen38_27b_cap2048_s23.log
set -uo pipefail
log() { printf '[chain38c %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
source ~/agentrt/venv/bin/activate
cd ~/agentrt/tool-reasoning-framework-PTE
export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":2048}' PTE_API_TIMEOUT_S=3600
export VLLM_MAX_MODEL_LEN=8192
export FAMILY_TAG=qwen38-27b SPARK_MODEL=Qwen3.8-27B VLLM_GPU_MEMORY_UTILIZATION=0.75
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml"
export VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false} --limit-mm-per-prompt {"image":0,"video":0}'
log "cap 2048, context 8192, draw 2 here; draw 3 on Spark 1"
FAM_SEEDS="2" MODE=full bash scripts/run_family_replication_spark.sh
log "family matrix finished"
FAM_SEEDS="1 2" FAM_VLLM_RESTART=0 bash scripts/run_preexec_variants_spark.sh
log "CHAIN38C_END"
