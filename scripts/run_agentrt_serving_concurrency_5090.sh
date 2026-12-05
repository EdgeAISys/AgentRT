#!/usr/bin/env bash
set -euo pipefail

# Serving-level concurrency/tail-latency sweep. This intentionally reuses the
# policy-variant runner so all JSONL, sample CSV, PTE, and hardware accounting
# remain compatible with the rest of the AgentRT artifact.

cd "$(dirname "$0")/.."

venv_dir="${PTE_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

python_bin="${PYTHON_BIN:-python}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
  python_bin="python3"
fi

total_n="${AGENTRT_SERVING_TOTAL_N:-60}"
ratio="${AGENTRT_SERVING_SYNTHETIC_RATIO:-0.30}"
seed="${AGENTRT_SERVING_SEED:-20260519}"
ratio_tag="${ratio/./p}"
dataset="${AGENTRT_SERVING_DATASET:-data/agentrt_serving_mixed_n${total_n}_r${ratio_tag}_s${seed}.json}"

"$python_bin" scripts/build_mixed_workload.py \
  --math500 data/math500.json \
  --output "$dataset" \
  --total-n "$total_n" \
  --synthetic-ratio "$ratio" \
  --seed "$seed"

export OPENAI_MODEL="${OPENAI_MODEL:-/root/autodl-tmp/modelscope/Qwen/Qwen2.5-7B-Instruct}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$OPENAI_MODEL}"
export PTE_DATASET="$dataset"
export PTE_SAMPLE_N="$total_n"
export PTE_VARIANTS="${PTE_VARIANTS:-no-tool tool-forced edgepte-learned-runtime-soft-truncate}"
export PTE_MAX_ASSISTANT_TURNS="${PTE_MAX_ASSISTANT_TURNS:-5}"
export PYTHON_SERVICE_URL="${PYTHON_SERVICE_URL:-local-subprocess}"
export AGENTRT_FORCE_TOOL_ROUTE_MODE="${AGENTRT_FORCE_TOOL_ROUTE_MODE:-preexec}"
export AGENTRT_TEMPLATE_PREEXEC="${AGENTRT_TEMPLATE_PREEXEC:-1}"
export AGENTRT_TEMPLATE_SYNTH="${AGENTRT_TEMPLATE_SYNTH:-1}"
export AGENTRT_ADAPTIVE_FORCE_TOOL="${AGENTRT_ADAPTIVE_FORCE_TOOL:-1}"
export AGENTRT_HYBRID_GATE="${AGENTRT_HYBRID_GATE:-1}"

if [[ -z "${OPENAI_API_EXTRA_PARAMS+x}" ]]; then
  export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":512}'
fi

base_prefix="${PTE_RESULT_PREFIX:-agentrt-serving-qwen25-7b}"
concurrency_values="${AGENTRT_SERVING_CONCURRENCY:-1 4 8}"

for concurrency in $concurrency_values; do
  export PTE_MAX_CONCURRENT="$concurrency"
  export PTE_RESULT_PREFIX="${base_prefix}-c${concurrency}"
  echo "===== AgentRT serving concurrency c=${concurrency} ====="
  EDGEPTE_PROFILE_PER_VARIANT="${EDGEPTE_PROFILE_PER_VARIANT:-1}" \
    bash scripts/run_profiled_policy_variants_5090.sh

  "$python_bin" scripts/summarize_hardware_profiles.py \
    --glob "logs/hardware_profile_${PTE_RESULT_PREFIX}_*_n${PTE_SAMPLE_N}_*.csv" \
    --output-csv "results/policy_variants/${PTE_RESULT_PREFIX}_hardware_energy_n${PTE_SAMPLE_N}.csv"

  combined="results/policy_variants/${PTE_RESULT_PREFIX}_$(basename "$PTE_DATASET" .json)_n${PTE_SAMPLE_N}_combined.tsv"
  "$python_bin" scripts/summarize_latency_cdf.py \
    --combined-tsv "$combined" \
    --output-csv "results/policy_variants/${PTE_RESULT_PREFIX}_latency_n${PTE_SAMPLE_N}.csv" \
    --output-md "results/policy_variants/${PTE_RESULT_PREFIX}_latency_n${PTE_SAMPLE_N}.md"
done

echo "AgentRT serving concurrency sweep finished."
