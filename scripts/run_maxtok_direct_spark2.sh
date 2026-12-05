#!/usr/bin/env bash
# Spark 2: the generation-cap sweep point for AgentRT with the runtime executing and answering.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[maxtok-direct %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "MAXTOK_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
for cap in 256 512 768; do
  log "cap $cap"
  AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 \
  OPENAI_API_EXTRA_PARAMS="{\"temperature\":0,\"max_tokens\":${cap}}" \
  PTE_DATASET=data/e2_mixed_n200_r0p30_s1.json PTE_SAMPLE_N=200 PTE_RESULT_PREFIX="maxtok-${cap}-direct" \
  PTE_VARIANTS=edgepte-learned-runtime-soft-truncate EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED cap $cap"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_maxtok-${cap}-direct_*_n200_*.csv" \
    --output-csv "results/policy_variants/maxtok-${cap}-direct_hardware_energy_n200.csv" >/dev/null 2>&1
done
docker rm -f vllm-agentrt-8040 >/dev/null 2>&1
echo "MAXTOK_DIRECT_DONE"
