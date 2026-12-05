#!/usr/bin/env bash
# AgentRT with the exact-compute route executed by the runtime (pre-executed), on the three
# original draws, in two finalize modes:
#   TAG-preexec-s{s}   runtime executes the synthesized payload, the model copies the result
#   TAG-direct-s{s}    runtime executes and answers; the model is not consulted for that request
# Compare against TAG-s{s} (template route: the model relays the runtime's payload) and
# TAG-notmpl-s{s} (route disabled). Requires the same env as run_family_replication_spark.sh.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[pre %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
: "${FAMILY_TAG:?}"; : "${SPARK_MODEL:?}"; : "${VLLM_TOOL_ARGS:?}"
export SPARK_MODEL SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
source scripts/spark_env.sh
export VLLM_RESTART="${FAM_VLLM_RESTART:-1}"
bash scripts/start_vllm_spark.sh || { echo "PRE_FAIL vllm"; exit 1; }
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
for s in ${FAM_SEEDS:-1 2 3}; do
  wl="data/e2_mixed_n200_r0p30_s${s}.json"
  run_one "${FAMILY_TAG}-preexec-s${s}" "$wl" AGENTRT_TEMPLATE_PREEXEC=1
  run_one "${FAMILY_TAG}-direct-s${s}" "$wl" AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1
done
for s in ${FAM_SEEDS:-1 2 3}; do for p in "${FAMILY_TAG}-preexec-s${s}" "${FAMILY_TAG}-direct-s${s}"; do
  f=$(ls results/policy_variants/${p}_*_combined.tsv 2>/dev/null | head -1)
  [ -f "$f" ] && { printf '%s  ' "$p"; cut -f1,3,10 "$f" | tail -n +2 | tr '\n' ' '; echo; }
done; done
echo "PRE_DONE $FAMILY_TAG"
