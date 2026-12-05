#!/usr/bin/env bash
set -euo pipefail

# Run prompt/tool-policy variants on the 5090 server and produce post-hoc tables.

cd "$(dirname "$0")/.."

venv_dir="${PTE_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
export OPENAI_MODEL="${OPENAI_MODEL:-/root/autodl-tmp/modelscope/Qwen/Qwen2.5-7B-Instruct}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$OPENAI_MODEL}"
export PYTHON_SERVICE_URL="${PYTHON_SERVICE_URL:-local-subprocess}"

PTE_DATASET="${PTE_DATASET:-data/math500.json}"
PTE_SAMPLE_N="${PTE_SAMPLE_N:-50}"
PTE_MAX_ASSISTANT_TURNS="${PTE_MAX_ASSISTANT_TURNS:-5}"
PTE_MAX_CONCURRENT="${PTE_MAX_CONCURRENT:-1}"
PTE_GAMMA="${PTE_GAMMA:-0.00329}"
PTE_VARIANTS="${PTE_VARIANTS:-tool-forced tool-optional no-tool strict-json edgepte-gate edgepte-gate-forced edgepte-gate-strict lint-repair lint-repair-truncate budget-stop budget-hard-stop budget-soft-fallback edgepte-runtime edgepte-runtime-soft edgepte-runtime-soft-truncate edgepte-learned-runtime edgepte-learned-runtime-soft edgepte-learned-runtime-soft-truncate}"
PTE_VARIANT_DIR="${PTE_VARIANT_DIR:-data/policy_variants}"
PTE_RESULT_PREFIX="${PTE_RESULT_PREFIX:-qwen25-7b-policy}"
PTE_DATASET_STEM="$(basename "$PTE_DATASET" .json)"
if [[ -z "${OPENAI_API_EXTRA_PARAMS+x}" ]]; then
  OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":768}'
fi

mkdir -p "$PTE_VARIANT_DIR" logs results/policy_variants

echo "Building policy variants:"
python scripts/build_policy_variants.py \
  --dataset "$PTE_DATASET" \
  --output-dir "$PTE_VARIANT_DIR" \
  --sample-n "$PTE_SAMPLE_N" \
  --variants $PTE_VARIANTS

combined_tsv="results/policy_variants/${PTE_RESULT_PREFIX}_${PTE_DATASET_STEM}_n${PTE_SAMPLE_N}_combined.tsv"
printf "variant\trows\taccuracy\tavg_pte\tcorrect_pte\twrong_pte\twith_tool_pte\twithout_tool_pte\ttool_turns_per_sample\ttool_calls_per_sample\tformat_collapse\tmissing_code_runtime\tempty_stdout\tno_print_code\tedgepte_linter_repaired\tedgepte_empty_stdout_repaired\tedgepte_budget_interventions\tedgepte_budget_soft_fallbacks\tedgepte_budget_hard_stops\tstdout_truncated\tstderr_truncated\tagentrt_table_adapter_calls\tagentrt_table_adapter_ok\tagentrt_table_adapter_malformed_query\tagentrt_filelog_adapter_calls\tagentrt_filelog_adapter_ok\tagentrt_api_adapter_calls\tagentrt_api_adapter_ok\tllm_latency_total_s\ttool_latency_total_s\tresult_dir\n" > "$combined_tsv"

for variant in $PTE_VARIANTS; do
  variant_dataset="$PTE_VARIANT_DIR/$(basename "$PTE_DATASET" .json)_${variant}_n${PTE_SAMPLE_N}.json"
  variant_safe="${variant//-/_}"
  model_name="${PTE_RESULT_PREFIX}-${variant}-n${PTE_SAMPLE_N}"

  tool_config="./configs/python_tool_config.yaml"
  if [[ "$variant" == "strict-json" || "$variant" == "edgepte-gate-strict" || "$variant" == "edgepte-learned-gate-strict" ]]; then
    tool_config="./configs/python_tool_strict_config.yaml"
  fi
  if [[ "$variant" == "table-tool" ]]; then
    tool_config="./configs/table_query_tool_config.yaml"
  fi
  if [[ "$variant" == "chain-of-table" ]]; then
    tool_config="./configs/table_plan_tool_config.yaml"
  fi
  if [[ "$variant" == "strict-json-guided" ]]; then
    tool_config="./configs/python_tool_strict_config.yaml"
  fi

  # Published baselines (edgepte/baselines/*): a variant name selects the
  # environment switch; explicit AGENTRT_BASELINE_* values still win.
  baseline_self_debug="${AGENTRT_BASELINE_SELF_DEBUG:-0}"
  baseline_confidence_gate="${AGENTRT_BASELINE_CONFIDENCE_GATE:-0}"
  baseline_prunetir="${AGENTRT_BASELINE_PRUNETIR:-0}"
  baseline_output_format="${AGENTRT_BASELINE_OUTPUT_FORMAT:-}"
  baseline_tool_choice="${AGENTRT_BASELINE_TOOL_CHOICE:-}"
  case "$variant" in
    self-debug)          baseline_self_debug=1 ;;
    confidence-gate)     baseline_confidence_gate=1 ;;
    prunetir)            baseline_prunetir=1 ;;
    toolrl)              baseline_output_format="toolrl" ;;
    smart)               baseline_output_format="smart" ;;
    strict-json-guided)  baseline_tool_choice="required" ;;
    chain-of-table)      baseline_tool_choice="function:table_plan" ;;
  esac
  if [[ "$variant" == "no-tool" || "$variant" == "neutral-no-tool" || "$variant" == "agentrt-table-adapter" || "$variant" == "agentrt-filelog-adapter" || "$variant" == "agentrt-api-adapter" ]]; then
    tool_config="none"
  fi

  linter_mode="${EDGEPTE_LINTER_MODE:-off}"
  empty_stdout_repair="${EDGEPTE_EMPTY_STDOUT_REPAIR:-0}"
  budget_enabled="${EDGEPTE_BUDGET_ENABLED:-0}"
  budget_policy="${EDGEPTE_BUDGET_POLICY:-soft_fallback}"
  runtime_max_tool_turns="${EDGEPTE_MAX_TOOL_TURNS:-1}"
  runtime_max_tool_calls="${EDGEPTE_MAX_TOOL_CALLS:-1}"
  stdout_max_chars="${EDGEPTE_STDOUT_MAX_CHARS:-0}"
  stderr_max_chars="${EDGEPTE_STDERR_MAX_CHARS:-0}"
  stdout_max_lines="${EDGEPTE_STDOUT_MAX_LINES:-0}"
  stderr_max_lines="${EDGEPTE_STDERR_MAX_LINES:-0}"
  truncation_mode="${EDGEPTE_TRUNCATION_MODE:-head_tail}"

  if [[ "$variant" == lint-repair* || "$variant" == edgepte-runtime* || "$variant" == edgepte-learned-runtime* ]]; then
    linter_mode="repair"
    empty_stdout_repair="1"
  fi
  if [[ "$variant" == "budget-stop" || "$variant" == "budget-hard-stop" ]]; then
    budget_enabled="1"
    budget_policy="hard_stop"
  fi
  if [[ "$variant" == "budget-soft-fallback" || "$variant" == edgepte-runtime* || "$variant" == edgepte-learned-runtime* ]]; then
    budget_enabled="1"
    budget_policy="soft_fallback"
  fi
  if [[ "$variant" == *truncate* ]]; then
    stdout_max_chars="${EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS:-512}"
    stderr_max_chars="${EDGEPTE_TRUNCATE_STDERR_MAX_CHARS:-1024}"
    stdout_max_lines="${EDGEPTE_TRUNCATE_STDOUT_MAX_LINES:-20}"
    stderr_max_lines="${EDGEPTE_TRUNCATE_STDERR_MAX_LINES:-40}"
  fi

  echo
  echo "===== Running variant: $variant ====="
  profiler_pid=""
  variant_profile_csv=""
  if [[ "${EDGEPTE_PROFILE_PER_VARIANT:-0}" == "1" ]]; then
    variant_profile_csv="logs/hardware_profile_${PTE_RESULT_PREFIX}_${variant}_n${PTE_SAMPLE_N}_$(date +%Y%m%d_%H%M%S).csv"
    echo "Starting per-variant hardware profiler: $variant_profile_csv"
    EDGEPTE_PROFILE_DURATION_S="" bash scripts/profile_hardware_5090.sh "$variant_profile_csv" &
    profiler_pid="$!"
  fi
  cleanup_variant_profiler() {
    if [[ -n "$profiler_pid" ]] && kill -0 "$profiler_pid" 2>/dev/null; then
      kill "$profiler_pid" 2>/dev/null || true
      wait "$profiler_pid" 2>/dev/null || true
    fi
    if [[ -n "$variant_profile_csv" ]]; then
      pkill -f "edgepte.profiler.hardware --output ${variant_profile_csv}" 2>/dev/null || true
    fi
  }
  set +e
  PTE_MODE="policy_${variant_safe}" \
  PTE_DATASET="$variant_dataset" \
  PTE_SAMPLE_N="$PTE_SAMPLE_N" \
  PTE_MODEL_NAME="$model_name" \
  PTE_MAX_ASSISTANT_TURNS="$PTE_MAX_ASSISTANT_TURNS" \
  PTE_MAX_CONCURRENT="$PTE_MAX_CONCURRENT" \
  PTE_TOOL_CONFIG="$tool_config" \
  EDGEPTE_LINTER_MODE="$linter_mode" \
  EDGEPTE_EMPTY_STDOUT_REPAIR="$empty_stdout_repair" \
  EDGEPTE_BUDGET_ENABLED="$budget_enabled" \
  EDGEPTE_BUDGET_POLICY="$budget_policy" \
  EDGEPTE_MAX_TOOL_TURNS="$runtime_max_tool_turns" \
  EDGEPTE_MAX_TOOL_CALLS="$runtime_max_tool_calls" \
  EDGEPTE_STDOUT_MAX_CHARS="$stdout_max_chars" \
  EDGEPTE_STDERR_MAX_CHARS="$stderr_max_chars" \
  EDGEPTE_STDOUT_MAX_LINES="$stdout_max_lines" \
  EDGEPTE_STDERR_MAX_LINES="$stderr_max_lines" \
  EDGEPTE_TRUNCATION_MODE="$truncation_mode" \
  AGENTRT_BASELINE_SELF_DEBUG="$baseline_self_debug" \
  AGENTRT_BASELINE_CONFIDENCE_GATE="$baseline_confidence_gate" \
  AGENTRT_BASELINE_PRUNETIR="$baseline_prunetir" \
  AGENTRT_BASELINE_OUTPUT_FORMAT="$baseline_output_format" \
  AGENTRT_BASELINE_TOOL_CHOICE="$baseline_tool_choice" \
  OPENAI_API_EXTRA_PARAMS="$OPENAI_API_EXTRA_PARAMS" \
  bash scripts/run_smoke_5090.sh
  run_status="$?"
  set -e
  cleanup_variant_profiler
  if [[ "$run_status" -ne 0 ]]; then
    exit "$run_status"
  fi

  result_dir="results/smoke_$(basename "$variant_dataset" .json)_${model_name//\//-}_n${PTE_SAMPLE_N}"
  summary_json="$result_dir/posthoc_${variant}_n${PTE_SAMPLE_N}.json"
  summary_md="$result_dir/atc_${variant}_n${PTE_SAMPLE_N}.md"
  python scripts/analyze_pte_posthoc.py \
    --result-dir "$result_dir" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --gamma "$PTE_GAMMA" \
    --output-json "$summary_json" \
    --output-md "$summary_md" \
    --title "ATC Policy Variant - ${variant} / Math500 N=${PTE_SAMPLE_N}"

  python scripts/export_pte_samples.py \
    --result-dir "$result_dir" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --gamma "$PTE_GAMMA" \
    --output-csv "$result_dir/samples_${variant}_n${PTE_SAMPLE_N}.csv"

  python - "$variant" "$summary_json" "$result_dir" "$combined_tsv" <<'PY'
import json
import sys

variant, summary_json, result_dir, combined_tsv = sys.argv[1:5]
summary = json.load(open(summary_json, encoding="utf-8"))
groups = summary["groups"]
patterns = summary["patterns"]
all_group = groups["all"]

def pat(name):
    return patterns.get(name, {}).get("event_count", 0)

row = [
    variant,
    all_group["n"],
    f'{all_group["accuracy"]:.3f}',
    f'{all_group["avg_pte"]:.3f}',
    f'{groups["correct"]["avg_pte"]:.3f}',
    f'{groups["wrong"]["avg_pte"]:.3f}',
    f'{groups["with_tool"]["avg_pte"]:.3f}',
    f'{groups["without_tool"]["avg_pte"]:.3f}',
    f'{all_group["avg_tool_turns"]:.3f}',
    f'{all_group["avg_tool_calls"]:.3f}',
    pat("format_collapse"),
    pat("missing_code_errors"),
    pat("empty_stdout"),
    pat("no_print_arg_calls"),
    pat("edgepte_linter_repaired"),
    pat("edgepte_empty_stdout_repaired"),
    pat("edgepte_budget_interventions"),
    pat("edgepte_budget_soft_fallbacks"),
    pat("edgepte_budget_hard_stops"),
    pat("stdout_truncated"),
    pat("stderr_truncated"),
    pat("agentrt_table_adapter_calls"),
    pat("agentrt_table_adapter_ok"),
    pat("agentrt_table_adapter_malformed_query"),
    pat("agentrt_filelog_adapter_calls"),
    pat("agentrt_filelog_adapter_ok"),
    pat("agentrt_api_adapter_calls"),
    pat("agentrt_api_adapter_ok"),
    f'{all_group["avg_llm_latency_s"] * all_group["n"]:.3f}',
    f'{all_group["avg_tool_latency_s"] * all_group["n"]:.3f}',
    result_dir,
]
with open(combined_tsv, "a", encoding="utf-8") as f:
    f.write("\t".join(map(str, row)) + "\n")
PY
done

combined_md="${combined_tsv%.tsv}.md"
python - "$combined_tsv" "$combined_md" <<'PY'
import csv
import sys

tsv, md = sys.argv[1:3]
rows = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
headers = [
    "variant",
    "rows",
    "accuracy",
    "avg_pte",
    "correct_pte",
    "wrong_pte",
    "with_tool_pte",
    "without_tool_pte",
    "tool_turns_per_sample",
    "format_collapse",
    "missing_code_runtime",
    "empty_stdout",
    "no_print_code",
    "edgepte_linter_repaired",
    "edgepte_empty_stdout_repaired",
    "edgepte_budget_interventions",
    "edgepte_budget_soft_fallbacks",
    "edgepte_budget_hard_stops",
    "stdout_truncated",
    "stderr_truncated",
    "agentrt_table_adapter_calls",
    "agentrt_table_adapter_ok",
    "agentrt_table_adapter_malformed_query",
    "agentrt_filelog_adapter_calls",
    "agentrt_filelog_adapter_ok",
    "agentrt_api_adapter_calls",
    "agentrt_api_adapter_ok",
]
lines = ["# ATC Policy Variant Comparison", "", "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
for row in rows:
    lines.append("| " + " | ".join(row[h] for h in headers) + " |")
open(md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(md)
PY

echo "Combined TSV: $combined_tsv"
echo "Combined MD:  $combined_md"
