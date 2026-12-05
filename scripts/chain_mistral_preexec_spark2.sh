#!/usr/bin/env bash
# Spark 2: after the Mistral family campaign, run its pre-executed AgentRT variants (server still serving Mistral).
log() { printf '[chain4 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -qE "CHAIN_END|CHAIN_FAIL" ~/agentrt/logs/fam_mistral_chain.log 2>/dev/null; do sleep 30; done
log "mistral family campaign finished"
cd ~/agentrt/tool-reasoning-framework-PTE
FAMILY_TAG=mistral-7b SPARK_MODEL=Mistral-7B-Instruct-v0.3 FAM_VLLM_RESTART=0 \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser mistral --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_mistral_parallel.jinja" \
  bash scripts/run_preexec_variants_spark.sh
log "CHAIN4_END"
