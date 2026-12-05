#!/usr/bin/env bash
# Spark 1: fetch Qwen2.5-32B-Instruct, then the family matrix (smoke first) and the
# pre-executed AgentRT variants. Log: ~/agentrt/logs/fam_qwen25_32b.log
set -uo pipefail
log() { printf '[chain32 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
source ~/agentrt/venv/bin/activate
mkdir -p ~/agentrt/logs
if [ ! -f ~/models/Qwen2.5-32B-Instruct/config.json ] || [ "$(ls ~/models/Qwen2.5-32B-Instruct/*.safetensors 2>/dev/null | wc -l)" -lt 14 ]; then
  log "downloading Qwen2.5-32B-Instruct"
  HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 \
    hf download Qwen/Qwen2.5-32B-Instruct --local-dir ~/models/Qwen2.5-32B-Instruct > ~/agentrt/logs/dl_qwen25_32b.log 2>&1 \
    || { log "DL_FAIL"; exit 1; }
fi
log "weights present: $(ls ~/models/Qwen2.5-32B-Instruct/*.safetensors | wc -l) shards"
cd ~/agentrt/tool-reasoning-framework-PTE
export FAMILY_TAG=qwen25-32b SPARK_MODEL=Qwen2.5-32B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.80
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
MODE=auto bash scripts/run_family_replication_spark.sh
log "family matrix finished"
FAM_VLLM_RESTART=0 bash scripts/run_preexec_variants_spark.sh
log "CHAIN32_END"
