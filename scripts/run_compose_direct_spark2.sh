#!/usr/bin/env bash
# Spark 2: Self-Debugging-style repair stacked on AgentRT (runtime answers directly), draw 1.
set -uo pipefail
log() { printf '[compose-direct %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -qE "MAXTOK_DIRECT_DONE|MAXTOK_FAIL" ~/agentrt/logs/maxtok_direct_s2.log 2>/dev/null; do sleep 20; done
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "COMPOSE_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
log "AgentRT (direct) + Self-Debugging, draw 1"
AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 \
AGENTRT_BASELINE_SELF_DEBUG=1 AGENTRT_BASELINE_SELF_DEBUG_MODE=explain AGENTRT_BASELINE_SELF_DEBUG_ROUNDS=2 \
PTE_DATASET=data/e2_mixed_n200_r0p30_s1.json PTE_SAMPLE_N=200 PTE_RESULT_PREFIX=compose-direct-selfdebug-s1 \
PTE_VARIANTS="edgepte-learned-runtime-soft-truncate" EDGEPTE_PROFILE_PER_VARIANT=1 \
  bash scripts/run_policy_variants_5090.sh || log "FAILED"
python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_compose-direct-selfdebug-s1_*_n200_*.csv" \
  --output-csv "results/policy_variants/compose-direct-selfdebug-s1_hardware_energy_n200.csv" >/dev/null 2>&1
docker rm -f vllm-agentrt-8040 >/dev/null 2>&1
f=$(ls results/policy_variants/compose-direct-selfdebug-s1_*_combined.tsv 2>/dev/null | head -1)
[ -f "$f" ] && cut -f1,3,10 "$f"
echo "COMPOSE_DIRECT_DONE"
