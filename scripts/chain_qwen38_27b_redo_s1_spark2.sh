#!/usr/bin/env bash
# Spark 2: re-run the two draw-1 arms of Qwen3.8-27B that a stale launcher's container swap
# (09-21 22:57) turned into empty records: the unforced schema call (52 of 200 requests got
# 404) and the no-route ablation (all 200). Same settings as chain_qwen38_27b_cap2048_spark2.sh.
set -uo pipefail
log() { printf '[redo38 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
source ~/agentrt/venv/bin/activate
cd ~/agentrt/tool-reasoning-framework-PTE
export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":2048}' PTE_API_TIMEOUT_S=3600
export VLLM_MAX_MODEL_LEN=8192
export FAMILY_TAG=qwen38-27b SPARK_MODEL=Qwen3.8-27B SPARK_PORT=8040 VLLM_GPU_MEMORY_UTILIZATION=0.75
export VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml"
export VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false} --limit-mm-per-prompt {"image":0,"video":0}'
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "REDO_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
curl -s -m 5 http://127.0.0.1:8040/v1/models | grep -q '"id":"Qwen3.8-27B"' || { echo "REDO_FAIL wrong model served"; exit 1; }
mkdir -p results/_qwen38_404_garbage
mv results/smoke_e2_mixed_n200_r0p30_s1_strict-json_n200_qwen38-27b-sjson-unforced-s1-* results/_qwen38_404_garbage/ 2>/dev/null
mv results/smoke_e2_mixed_n200_r0p30_s1_edgepte-learned-runtime-soft-truncate_n200_qwen38-27b-notmpl-s1-* results/_qwen38_404_garbage/ 2>/dev/null
mv results/policy_variants/qwen38-27b-sjson-unforced-s1_* results/policy_variants/qwen38-27b-notmpl-s1_* results/_qwen38_404_garbage/ 2>/dev/null
mv logs/hardware_profile_qwen38-27b-sjson-unforced-s1_* logs/hardware_profile_qwen38-27b-notmpl-s1_* results/_qwen38_404_garbage/ 2>/dev/null
run_one() {  # prefix variants extra_env...
  local prefix="$1" variants="$2"; shift 2
  log "$prefix: $variants"
  env "$@" PTE_DATASET=data/e2_mixed_n200_r0p30_s1.json PTE_SAMPLE_N=200 PTE_RESULT_PREFIX="$prefix" PTE_VARIANTS="$variants" \
    EDGEPTE_PROFILE_PER_VARIANT=1 bash scripts/run_policy_variants_5090.sh || log "FAILED $prefix"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_${prefix}_*_n200_*.csv" \
    --output-csv "results/policy_variants/${prefix}_hardware_energy_n200.csv" >/dev/null 2>&1
}
run_one qwen38-27b-sjson-unforced-s1 strict-json AGENTRT_BASELINE_TOOL_CHOICE=auto
run_one qwen38-27b-notmpl-s1 edgepte-learned-runtime-soft-truncate AGENTRT_TEMPLATE_SYNTH=0
for p in qwen38-27b-sjson-unforced-s1 qwen38-27b-notmpl-s1; do f=$(ls results/policy_variants/${p}_*_combined.tsv 2>/dev/null | head -1); [ -f "$f" ] && { printf '%s  ' "$p"; cut -f1,3,10 "$f" | tail -n +2 | tr '\n' ' '; echo; }; done
echo "REDO38_END"
