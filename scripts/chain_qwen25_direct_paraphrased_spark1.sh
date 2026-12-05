#!/usr/bin/env bash
# Spark 1: Qwen2.5-7B, AgentRT with the runtime executing and answering, on the held-out
# paraphrased draws (e2p) and the model-written draws (e2l). Same board as the e2p/e2l baselines.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[qd %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" VLLM_EXTRA_ARGS=""
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "QD_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
AGENTRT=edgepte-learned-runtime-soft-truncate
run_one() {
  local prefix="$1" wl="$2"; shift 2
  log "$prefix ($wl)"
  env "$@" PTE_DATASET="$wl" PTE_SAMPLE_N=200 PTE_RESULT_PREFIX="$prefix" PTE_VARIANTS="$AGENTRT" \
    EDGEPTE_PROFILE_PER_VARIANT=1 bash scripts/run_policy_variants_5090.sh || log "FAILED $prefix"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_${prefix}_*_n200_*.csv" \
    --output-csv "results/policy_variants/${prefix}_hardware_energy_n200.csv" >/dev/null 2>&1
}
for s in 1 2 3; do
  run_one "e2p-7b-direct-s${s}" "data/e2p_mixed_n200_r0p30_s${s}.json" AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1
done
for s in 1 2 3; do
  run_one "e2l-7b-direct-s${s}" "data/e2l_mixed_n200_r0p30_s${s}.json" AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1
done
echo "QD_DONE"
