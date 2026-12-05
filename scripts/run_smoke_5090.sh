#!/usr/bin/env bash
set -euo pipefail

# Run a small PTE evaluation on the 5090 server, then calculate PTE.
# Defaults target the local vLLM server started by scripts/start_vllm_5090.sh.
#
# Common examples:
#   PTE_MODE=forced_tool bash scripts/run_smoke_5090.sh
#   PTE_SAMPLE_N=10 bash scripts/run_smoke_5090.sh
#   PTE_SAMPLE_N=20 PTE_MAX_ASSISTANT_TURNS=5 bash scripts/run_smoke_5090.sh

cd "$(dirname "$0")/.."

venv_dir="${PTE_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
export OPENAI_MODEL="${OPENAI_MODEL:-/root/autodl-tmp/modelscope/Qwen/Qwen2.5-1.5B-Instruct}"
export PYTHON_SERVICE_URL="${PYTHON_SERVICE_URL:-local-subprocess}"

PTE_MODE="${PTE_MODE:-aime}"
PTE_DATASET="${PTE_DATASET:-data/aime24.json}"
PTE_SAMPLE_N="${PTE_SAMPLE_N:-1}"
PTE_MAX_CONCURRENT="${PTE_MAX_CONCURRENT:-1}"
PTE_MAX_ASSISTANT_TURNS="${PTE_MAX_ASSISTANT_TURNS:-3}"
PTE_MAX_USER_TURNS="${PTE_MAX_USER_TURNS:-99999}"
if [[ -z "${OPENAI_API_EXTRA_PARAMS+x}" ]]; then
  OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":256}'
fi
TOKENIZER_PATH="${TOKENIZER_PATH:-$OPENAI_MODEL}"
PTE_GAMMA="${PTE_GAMMA:-0.00329}"
PTE_MODEL_NAME="${PTE_MODEL_NAME:-qwen25-1p5b-smoke}"
PTE_TOOL_CONFIG="${PTE_TOOL_CONFIG:-./configs/python_tool_config.yaml}"

sample_dir="data/smoke"
mkdir -p "$sample_dir"

if [[ "$PTE_MODE" == "forced_tool" ]]; then
  sample_path="$sample_dir/forced_python_tool.json"
  output_dir="results/smoke_forced_tool_${PTE_MODEL_NAME}"
  python - <<'PY'
import json
from pathlib import Path

sample = [{
    "messages": [
        {
            "role": "system",
            "content": (
                "You are a tool-using evaluation agent. You MUST call the "
                "available python_tool exactly once before finalizing. Call "
                "python_tool with code that prints 40 + 2. After observing "
                "the tool result, reply exactly with <ANSWER>42</ANSWER>."
            ),
        },
        {
            "role": "user",
            "content": "Compute 40 + 2. Use python_tool before answering.",
        },
    ],
    "reward_model": {"ground_truth": 42},
    "extra_info": {
        "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
        "need_tools_kwargs": True,
    },
}]

path = Path("data/smoke/forced_python_tool.json")
path.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
print(path)
PY
else
  dataset_base="$(basename "$PTE_DATASET" .json)"
  sample_path="$sample_dir/${dataset_base}_first${PTE_SAMPLE_N}.json"
  model_safe="${PTE_MODEL_NAME//\//-}"
  output_dir="results/smoke_${dataset_base}_${model_safe}_n${PTE_SAMPLE_N}"
  python - "$PTE_DATASET" "$sample_path" "$PTE_SAMPLE_N" <<'PY'
import json
import sys
from pathlib import Path

src, dst, sample_n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src, "r", encoding="utf-8") as f:
    data = json.load(f)
Path(dst).write_text(
    json.dumps(data[:sample_n], ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"{dst} {min(sample_n, len(data))}")
PY
fi

mkdir -p "$output_dir"

echo "Dataset subset: $sample_path"
echo "Output dir:     $output_dir"
echo "Model:          $OPENAI_MODEL"
echo "API base URL:   $OPENAI_BASE_URL"
echo "Python tool:    $PYTHON_SERVICE_URL"
echo "Tool config:    $PTE_TOOL_CONFIG"
echo "Extra params:   $OPENAI_API_EXTRA_PARAMS"

tool_config_args=()
if [[ -n "$PTE_TOOL_CONFIG" && "$PTE_TOOL_CONFIG" != "none" ]]; then
  tool_config_args=(--tool-config "$PTE_TOOL_CONFIG")
fi

python -m utils.run_evaluation \
  --dataset-path "$sample_path" \
  --output-dir "$output_dir" \
  --api-key "$OPENAI_API_KEY" \
  --api-url "$OPENAI_BASE_URL" \
  --api-model "$OPENAI_MODEL" \
  --evaluator-class "evaluator.base_evaluator.BaseEvaluator" \
  --reward-calculator-class "reward.reward_calculator.GoogleandPythonRewardCalculator" \
  "${tool_config_args[@]}" \
  --max-user-turns "$PTE_MAX_USER_TURNS" \
  --max-assistant-turns "$PTE_MAX_ASSISTANT_TURNS" \
  --max-concurrent "$PTE_MAX_CONCURRENT" \
  --api-extra-params "$OPENAI_API_EXTRA_PARAMS" \
  --verbose

latest_jsonl="$(find "$output_dir" -name 'eval_results_*.jsonl' -print | sort | tail -1)"
if [[ -z "$latest_jsonl" ]]; then
  echo "No eval_results_*.jsonl found under $output_dir" >&2
  exit 1
fi

pte_output="$output_dir/pte_latest.tsv"
python result_analysis/calculate_pte.py \
  --jsonl-path "$latest_jsonl" \
  --tokenizer-path "$TOKENIZER_PATH" \
  --gamma "$PTE_GAMMA" \
  --model-name "$PTE_MODEL_NAME" \
  --output-csv "$pte_output"

echo "Latest JSONL: $latest_jsonl"
echo "PTE TSV:      $pte_output"

python - "$latest_jsonl" "$pte_output" <<'PY'
import csv
import json
import sys

jsonl_path, pte_path = sys.argv[1], sys.argv[2]
rows = []
with open(jsonl_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

total_tool_calls = 0
total_tool_turns = 0
total_tool_latency = 0.0
total_llm_latency = 0.0
scores = {}
for row in rows:
    scores[row.get("score")] = scores.get(row.get("score"), 0) + 1
    for turn in (row.get("turn_record") or {}).values():
        total_tool_calls += int(turn.get("tool_calls") or 0)
        total_tool_turns += int(turn.get("tool_turns") or turn.get("assistant_turns") or 0)
    summary = (row.get("time_stats") or {}).get("summary") or {}
    total_tool_latency += float(summary.get("total_tool_execution_seconds") or 0)
    total_llm_latency += float(summary.get("total_llm_inference_seconds") or 0)

print("Summary:")
print(f"  rows: {len(rows)}")
print(f"  scores: {scores}")
print(f"  tool_turns: {total_tool_turns}")
print(f"  tool_calls: {total_tool_calls}")
print(f"  llm_latency_seconds: {total_llm_latency:.4f}")
print(f"  tool_latency_seconds: {total_tool_latency:.4f}")

with open(pte_path, encoding="utf-8") as f:
    pte_rows = list(csv.DictReader(f, delimiter="\t"))
if pte_rows:
    row = pte_rows[0]
    print("PTE:")
    for key in [
        "average_score",
        "average_tool_turns",
        "average_decode_tokens",
        "average_prefill_tokens_kv",
        "average_inference_cost_pte",
        "line_count",
    ]:
        print(f"  {key}: {row.get(key)}")
PY
