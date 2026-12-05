#!/usr/bin/env bash
# Spark 2 (Table 1's board): after the Mistral chains, Qwen2.5-7B AgentRT with the runtime
# executing and answering, on the three original draws. Same board as every Table 1 row.
log() { printf '[chain5 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -qE "CHAIN4_END|CHAIN4_FAIL|PRE_FAIL" ~/agentrt/logs/pre_chain4_s2.log 2>/dev/null; do sleep 30; done
log "mistral chains finished"
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "CHAIN5_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
AGENTRT=edgepte-learned-runtime-soft-truncate
for s in 1 2 3; do
  p="e2-7b-direct-s${s}"
  log "$p"
  env AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 PTE_DATASET="data/e2_mixed_n200_r0p30_s${s}.json" PTE_SAMPLE_N=200 \
    PTE_RESULT_PREFIX="$p" PTE_VARIANTS="$AGENTRT" EDGEPTE_PROFILE_PER_VARIANT=1 bash scripts/run_policy_variants_5090.sh || log "FAILED $p"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_${p}_*_n200_*.csv" \
    --output-csv "results/policy_variants/${p}_hardware_energy_n200.csv" >/dev/null 2>&1
done
log "CHAIN5_END"
