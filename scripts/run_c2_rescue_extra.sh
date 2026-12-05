#!/usr/bin/env bash
# Chained after run_c2_rescue_spark.sh: the unforced schema-constrained call (the paper's
# strongest baseline, measured under its own prefix in the original matrix) on the
# held-out paraphrased draws, prefix sjsonp-unforced. Waits for the main driver to exit.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[c2x %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

while pgrep -f 'run_c2_rescue_spark.sh' >/dev/null 2>&1; do sleep 120; done
log "main driver finished; starting the unforced schema arm on the paraphrased draws"

export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "C2X_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

for s in 1 2 3; do
  log "sjsonp-unforced seed $s"
  env AGENTRT_BASELINE_TOOL_CHOICE=auto \
    PTE_DATASET="data/e2p_mixed_n200_r0p30_s${s}.json" PTE_SAMPLE_N=200 \
    PTE_RESULT_PREFIX="sjsonp-unforced-s${s}" PTE_VARIANTS="strict-json" \
    EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED sjsonp-unforced s$s"
  python scripts/summarize_hardware_profiles.py \
    --glob "logs/hardware_profile_sjsonp-unforced-s${s}_*_n200_*.csv" \
    --output-csv "results/policy_variants/sjsonp-unforced-s${s}_hardware_energy_n200.csv" >/dev/null 2>&1
done

docker rm -f "vllm-agentrt-${SPARK_PORT}" >/dev/null 2>&1
for s in 1 2 3; do
  f=$(ls results/policy_variants/sjsonp-unforced-s${s}_*_combined.tsv 2>/dev/null | head -1)
  [ -f "$f" ] && { printf 'sjsonp-unforced s%s  ' "$s"; cut -f1,3,10 "$f" | tail -n +2 | tr '\n' ' '; echo; }
done
log "C2X_DONE"
