#!/usr/bin/env bash
# Spark 1: after the Qwen2.5 pre-executed variants, fetch Qwen3-8B and run its pre-executed variants.
log() { printf '[chain3 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -q "CHAIN_PRE_END" ~/agentrt/logs/pre_chain_s1.log 2>/dev/null; do sleep 30; done
log "qwen2.5 pre-executed variants finished"
source ~/agentrt/venv/bin/activate
if [ ! -f ~/models/Qwen3-8B/config.json ]; then
  HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B > ~/agentrt/logs/dl_qwen3_s1.log 2>&1 || { log "CHAIN3_FAIL download"; exit 1; }
fi
log "qwen3 weights present"
cd ~/agentrt/tool-reasoning-framework-PTE
FAMILY_TAG=qwen3-8b SPARK_MODEL=Qwen3-8B FAM_VLLM_RESTART=1 \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" \
  VLLM_EXTRA_ARGS='--default-chat-template-kwargs {"enable_thinking":false}' \
  bash scripts/run_preexec_variants_spark.sh
log "CHAIN3_END"
