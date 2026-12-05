#!/usr/bin/env bash
# Experiment 4: the generality claim, re-measured on the hardware the paper now reports.
#
# The 1.5B, constrained-context and second-GPU numbers currently cited all come from the
# rented 5090/3080Ti machines, while every headline figure has moved to the GB10. Energy
# and latency are not comparable across those platforms, so the generality section is
# quoting a different measurement regime than the rest of the paper. Re-run the full
# policy matrix on the small model here, on the same workload draw as the main table.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[gen1.5b %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

export SPARK_MODEL=Qwen2.5-1.5B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.15 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_MAX_MODEL_LEN=4096
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "GEN_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

WORKLOAD=data/e2_mixed_n200_r0p30_s1.json
set +e
python scripts/check_prompt_len.py "$WORKLOAD" --reserve 768 --context 4096
probe=$?
set -e
case "$probe" in
  2) log "GEN_FAIL prompts exceed the context window"; docker rm -f vllm-agentrt-8040 >/dev/null 2>&1; exit 1 ;;
  3) log "WARNING: could not verify prompt lengths; the per-request error count will show it" ;;
esac

log "1.5B, full policy matrix, same workload draw as the 7B main table"
PTE_DATASET="$WORKLOAD" PTE_SAMPLE_N=200 \
PTE_RESULT_PREFIX=gen-1p5b-s1 \
PTE_VARIANTS="no-tool tool-forced react tool-optional-fewshot self-debug confidence-gate self-route strict-json-guided prunetir edgepte-learned-runtime-soft-truncate" \
EDGEPTE_PROFILE_PER_VARIANT=1 \
  bash scripts/run_policy_variants_5090.sh

python scripts/summarize_hardware_profiles.py \
  --glob "logs/hardware_profile_gen-1p5b-s1_*_n200_*.csv" \
  --output-csv results/policy_variants/gen-1p5b-s1_hardware_energy_n200.csv >/dev/null 2>&1
docker rm -f vllm-agentrt-8040 >/dev/null 2>&1

f=$(ls results/policy_variants/gen-1p5b-s1_*_combined.tsv 2>/dev/null | head -1)
if [ -f "$f" ]; then
  log "result (compare with the 7B table: the AST repair should matter more here)"
  cut -f1-4,10,13,14,15 "$f" | column -t -s $'\t'
fi
log "GEN_DONE"
