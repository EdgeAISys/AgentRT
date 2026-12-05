#!/usr/bin/env bash
set -uo pipefail

# End-to-end pipeline check on a DGX Spark with a tiny model: start vLLM in its
# container, run N samples of three policy variants through the evaluator with
# the hardware sampler on, then remove the container. This validates the docker
# launcher, the hermes tool parser, the OpenAI client path, the tokenizer, the
# evaluator's concurrency, the nvidia-smi sampler, and the post-hoc tables. It is
# not an experiment; results land under results/ with the prefix below.
#
#   bash scripts/spark_smoke.sh                       # Qwen2.5-0.5B, 5 samples, port 8040
#   SPARK_MODEL=Qwen2.5-7B-Instruct SMOKE_N=10 VLLM_GPU_MEMORY_UTILIZATION=0.25 bash scripts/spark_smoke.sh

cd "$(dirname "$0")/.."

export SPARK_MODEL="${SPARK_MODEL:-Qwen2.5-0.5B-Instruct}"
export SPARK_PORT="${SPARK_PORT:-8040}"
# spark_env.sh keeps any value already exported, so the smoke defaults must be
# set before sourcing it (its own defaults are sized for the 7B runs).
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.05}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-8}"
export PTE_MAX_CONCURRENT="${PTE_MAX_CONCURRENT:-4}"
# shellcheck disable=SC1091
source scripts/spark_env.sh
export VLLM_RESTART=1

SMOKE_N="${SMOKE_N:-5}"
SMOKE_PREFIX="${SMOKE_PREFIX:-spark-smoke-$(echo "$SPARK_MODEL" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n' '-')}"
SMOKE_VARIANTS="${SMOKE_VARIANTS:-no-tool tool-forced edgepte-learned-runtime-soft-truncate}"

echo "[smoke] starting vLLM ($SPARK_MODEL on :$SPARK_PORT, util $VLLM_GPU_MEMORY_UTILIZATION)"
if ! bash scripts/start_vllm_spark.sh; then
  echo "[smoke] vLLM failed to start" >&2
  exit 1
fi

echo "[smoke] running $SMOKE_N samples x {$SMOKE_VARIANTS}"
PTE_SAMPLE_N="$SMOKE_N" \
PTE_RESULT_PREFIX="$SMOKE_PREFIX" \
PTE_VARIANTS="$SMOKE_VARIANTS" \
EDGEPTE_PROFILE_PER_VARIANT=1 \
  bash scripts/run_policy_variants_5090.sh
status=$?

echo "[smoke] removing container vllm-agentrt-${SPARK_PORT}"
docker rm -f "vllm-agentrt-${SPARK_PORT}" >/dev/null 2>&1 || true

combined="results/policy_variants/${SMOKE_PREFIX}_math500_n${SMOKE_N}_combined.tsv"
if [[ -f "$combined" ]]; then
  echo "[smoke] combined table:"
  cut -f1-4,10,13,14,29 "$combined" | column -t -s $'\t'
fi
echo "[smoke] exit $status"
exit "$status"
