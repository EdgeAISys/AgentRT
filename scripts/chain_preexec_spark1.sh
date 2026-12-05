#!/usr/bin/env bash
# Spark 1: Llama pre-executed variants (server already serving Llama), then Qwen2.5-7B ones.
cd ~/agentrt/tool-reasoning-framework-PTE
FAMILY_TAG=llama31-8b SPARK_MODEL=Llama-3.1-8B-Instruct FAM_VLLM_RESTART=0 \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser llama3_json --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_llama3.1_json.jinja" \
  bash scripts/run_preexec_variants_spark.sh
FAMILY_TAG=e2-7b SPARK_MODEL=Qwen2.5-7B-Instruct FAM_VLLM_RESTART=1 \
  VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" \
  bash scripts/run_preexec_variants_spark.sh
echo "CHAIN_PRE_END"
