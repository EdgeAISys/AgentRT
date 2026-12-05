#!/usr/bin/env bash
# Spark 2: after the Qwen2.5 direct-route runs (chain5), the Mistral pre-executed variants.
log() { printf '[chain6 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -qE "CHAIN5_END|CHAIN5_FAIL" ~/agentrt/logs/chain5_s2.log 2>/dev/null; do sleep 30; done
log "qwen2.5 direct runs finished; starting mistral pre-executed variants"
cd ~/agentrt/tool-reasoning-framework-PTE
FAMILY_TAG=mistral-7b SPARK_MODEL=Mistral-7B-Instruct-v0.3 FAM_VLLM_RESTART=1 \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser mistral --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_mistral_parallel.jinja" \
  bash scripts/run_preexec_variants_spark.sh
log "CHAIN6_END"
