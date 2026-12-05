#!/usr/bin/env bash
# Chained after run_c2_rescue_spark.sh and run_c2_rescue_extra.sh: the paraphrased
# file/log workload again, at the 8192-token context the original file/log measurement
# used (Spark 2, rerun_filelog.sh). The main driver ran this phase at 4096 and lost
# requests to context overflows, so those results (prefix filelog-para-qwen25-7b) are
# not comparable and are superseded by prefix filelog-para8k-qwen25-7b.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[c2y %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

while pgrep -f 'run_c2_rescue_spark.sh|run_c2_rescue_extra.sh' >/dev/null 2>&1; do sleep 120; done
log "earlier chains finished; starting file/log paraphrased at 8192 context"

export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_MAX_MODEL_LEN=8192
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "C2Y_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

WL=data/agentrt_fileqa_n100_s20260519_paraphrased.json
set +e
python scripts/check_prompt_len.py "$WL" --reserve 768 --context 8192
probe=$?
set -e
case "$probe" in
  2) log "C2Y_FAIL prompts exceed the context window"; docker rm -f "vllm-agentrt-${SPARK_PORT}" >/dev/null 2>&1; exit 1 ;;
  3) log "WARNING: could not verify prompt lengths; the per-request error count will show it" ;;
esac

env AGENTRT_FORCE_TOOL_ROUTE_MODE=standard AGENTRT_TEMPLATE_PREEXEC=0 AGENTRT_TEMPLATE_SYNTH=0 AGENTRT_ADAPTIVE_FORCE_TOOL=0 \
    EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS=2048 EDGEPTE_TRUNCATE_STDERR_MAX_CHARS=2048 \
    EDGEPTE_TRUNCATE_STDOUT_MAX_LINES=60 EDGEPTE_TRUNCATE_STDERR_MAX_LINES=60 \
    PTE_DATASET="$WL" PTE_SAMPLE_N=100 \
    PTE_RESULT_PREFIX=filelog-para8k-qwen25-7b PTE_MAX_ASSISTANT_TURNS=5 \
    PTE_VARIANTS="no-tool tool-forced strict-json lint-repair-truncate budget-soft-fallback edgepte-learned-runtime-soft-truncate agentrt-filelog-adapter" \
    EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_profiled_policy_variants_5090.sh || log "FAILED filelog-para8k"
python scripts/summarize_hardware_profiles.py \
  --glob "logs/hardware_profile_filelog-para8k-qwen25-7b_*_n100_*.csv" \
  --output-csv results/policy_variants/filelog-para8k-qwen25-7b_hardware_energy_n100.csv >/dev/null 2>&1

docker rm -f "vllm-agentrt-${SPARK_PORT}" >/dev/null 2>&1
f=$(ls results/policy_variants/filelog-para8k-qwen25-7b_*_combined.tsv 2>/dev/null | head -1)
[ -f "$f" ] && { echo "filelog-para8k"; cut -f1,3,10,25,26 "$f" | column -t -s $'\t'; }
log "C2Y_DONE"
