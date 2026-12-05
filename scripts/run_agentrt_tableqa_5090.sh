#!/usr/bin/env bash
set -euo pipefail

# Run a naturalistic table-QA workload with deterministic fast-path disabled.
# This validates AgentRT's baseline defenses: admission, AST repair, output
# guarding, and soft fallback when the model itself must write Python payloads.

cd "$(dirname "$0")/.."

venv_dir="${PTE_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

python_bin="${PYTHON_BIN:-python}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
  python_bin="python3"
fi

total_n="${AGENTRT_TABLEQA_TOTAL_N:-100}"
seed="${AGENTRT_TABLEQA_SEED:-20260519}"
dataset="${AGENTRT_TABLEQA_DATASET:-data/agentrt_tableqa_n${total_n}_s${seed}.json}"

"$python_bin" scripts/build_agentrt_tableqa_workload.py \
  --output "$dataset" \
  --total-n "$total_n" \
  --seed "$seed"

export PTE_DATASET="$dataset"
export PTE_SAMPLE_N="${PTE_SAMPLE_N:-$total_n}"
export PTE_RESULT_PREFIX="${PTE_RESULT_PREFIX:-agentrt-tableqa-qwen25-7b}"
export PTE_VARIANTS="${PTE_VARIANTS:-no-tool tool-forced strict-json lint-repair lint-repair-truncate budget-soft-fallback edgepte-runtime-soft-truncate edgepte-learned-runtime-soft-truncate}"
export PTE_MAX_ASSISTANT_TURNS="${PTE_MAX_ASSISTANT_TURNS:-5}"
export PTE_MAX_CONCURRENT="${PTE_MAX_CONCURRENT:-1}"
export OPENAI_MODEL="${OPENAI_MODEL:-/root/autodl-tmp/modelscope/Qwen/Qwen2.5-7B-Instruct}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$OPENAI_MODEL}"
export PYTHON_SERVICE_URL="${PYTHON_SERVICE_URL:-local-subprocess}"

# Disable exact-compute fast-path and deterministic template prompting.
export AGENTRT_FORCE_TOOL_ROUTE_MODE="${AGENTRT_FORCE_TOOL_ROUTE_MODE:-standard}"
export AGENTRT_TEMPLATE_PREEXEC=0
export AGENTRT_TEMPLATE_SYNTH=0
export AGENTRT_ADAPTIVE_FORCE_TOOL=0

export EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS="${EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS:-2048}"
export EDGEPTE_TRUNCATE_STDERR_MAX_CHARS="${EDGEPTE_TRUNCATE_STDERR_MAX_CHARS:-2048}"
export EDGEPTE_TRUNCATE_STDOUT_MAX_LINES="${EDGEPTE_TRUNCATE_STDOUT_MAX_LINES:-60}"
export EDGEPTE_TRUNCATE_STDERR_MAX_LINES="${EDGEPTE_TRUNCATE_STDERR_MAX_LINES:-60}"

if [[ -z "${OPENAI_API_EXTRA_PARAMS+x}" ]]; then
  export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":768}'
fi

echo "AgentRT naturalistic TableQA:"
echo "  dataset: $PTE_DATASET"
echo "  n:       $PTE_SAMPLE_N"
echo "  prefix:  $PTE_RESULT_PREFIX"
echo "  variants:$PTE_VARIANTS"
echo "  fast-path disabled: AGENTRT_TEMPLATE_PREEXEC=$AGENTRT_TEMPLATE_PREEXEC AGENTRT_TEMPLATE_SYNTH=$AGENTRT_TEMPLATE_SYNTH"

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
