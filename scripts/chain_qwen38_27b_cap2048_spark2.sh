#!/usr/bin/env bash
# Spark 2: Qwen3.8-27B family matrix with a 2048-token generation cap and an 8192-token
# context for every arm. At the 768-token cap of the other rows, 49% of its no-tool Math500
# answers are cut off mid-solution (structured, not looping), which would misstate its
# exposure cost. Log: ~/agentrt/logs/fam_qwen38_27b_cap2048.log
set -uo pipefail
log() { printf '[chain38b %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
source ~/agentrt/venv/bin/activate
cd ~/agentrt/tool-reasoning-framework-PTE
export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":2048}' PTE_API_TIMEOUT_S=3600
export VLLM_MAX_MODEL_LEN=8192
export FAMILY_TAG=qwen38-27b SPARK_MODEL=Qwen3.8-27B VLLM_GPU_MEMORY_UTILIZATION=0.75
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml"
export VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false} --limit-mm-per-prompt {"image":0,"video":0}'
log "cap 2048, context 8192"
MODE=auto bash scripts/run_family_replication_spark.sh
log "family matrix finished"
FAM_VLLM_RESTART=0 bash scripts/run_preexec_variants_spark.sh
log "CHAIN38B_END"
