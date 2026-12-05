#!/usr/bin/env bash
# Spark 2: after the Mistral pre-executed variants, the two partial ablation rows (admission
# only; + trajectory budget and AST repair) with the runtime executing and answering, Qwen2.5-7B.
log() { printf '[chain7 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
until grep -qE "CHAIN6_END|PRE_FAIL" ~/agentrt/logs/chain6_s2.log 2>/dev/null; do sleep 30; done
log "mistral pre-executed variants finished; ablation ladder under the direct route"
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "CHAIN7_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
for s in 1 2 3; do
  p="ablate-direct-s${s}"
  log "$p"
  env AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 PTE_DATASET="data/e2_mixed_n200_r0p30_s${s}.json" PTE_SAMPLE_N=200 \
    PTE_RESULT_PREFIX="$p" PTE_VARIANTS="edgepte-learned-gate edgepte-learned-runtime" EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED $p"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_${p}_*_n200_*.csv" \
    --output-csv "results/policy_variants/${p}_hardware_energy_n200.csv" >/dev/null 2>&1
done
log "CHAIN7_END"
