#!/usr/bin/env bash
# Spark 2: once the Qwen3-8B campaign has finished and the Mistral weights are complete,
# run the Mistral-7B-Instruct-v0.3 replication in MODE=auto (smoke, check, full).
log() { printf '[chain %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -q "FAM_DONE qwen3-8b" ~/agentrt/logs/fam_qwen3_full.log 2>/dev/null || ! pgrep -f "FAMILY_TAG=qwen3-8b|run_family_replication_spark.sh" >/dev/null; do sleep 30; done
log "qwen3 campaign finished (or its driver exited)"
until ! pgrep -f "hf download unsloth/mistral" >/dev/null; do sleep 30; done
if [ ! -f ~/models/Mistral-7B-Instruct-v0.3/config.json ] || ! ls ~/models/Mistral-7B-Instruct-v0.3/*.safetensors >/dev/null 2>&1; then
  log "CHAIN_FAIL mistral weights incomplete"; exit 1
fi
log "mistral weights present; starting the campaign"
cd ~/agentrt/tool-reasoning-framework-PTE
FAMILY_TAG=mistral-7b SPARK_MODEL=Mistral-7B-Instruct-v0.3 SPARK_PORT=8040 MODE=auto \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser mistral --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_mistral_parallel.jinja" \
  bash scripts/run_family_replication_spark.sh
log "CHAIN_END"
