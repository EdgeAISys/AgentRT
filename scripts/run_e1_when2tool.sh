#!/usr/bin/env bash
set -uo pipefail

# E1: AgentRT vs Probe&Prefill on When2Tool, and the two combined.
#
# When2Tool asks whether a task *needs* a tool; Probe&Prefill answers it from the
# model's hidden state. AgentRT answers a different question -- whether the server
# can *afford* the call and safely materialize its output -- so the result that
# matters is not which wins but whether the two compose. Every configuration runs
# through the same `evaluate_batched` loop (baselines pass controller=None), and
# every stage is pointed at the same task file, so differences are attributable to
# the policy rather than to the harness or to sampling.
#
# Stages:
#   0  build the stratified task subset shared by every stage
#   1  upstream prompt-mode baselines (Force/Default/Necessary/Sparse/NoTool)
#   2  hidden-state features + tool-necessity labels (needed by the probe)
#   3  train the linear probe
#   4  Probe&Prefill threshold sweep   (their method)
#   5  AgentRT pressure sweep          (ours)
#   6  AgentRT + Probe&Prefill         (composition; needs 3 and 5)
#
# Usage:
#   bash scripts/run_e1_when2tool.sh                     # all stages, 750-task subset
#   E1_MAX_SAMPLES=0 bash scripts/run_e1_when2tool.sh    # full 2250-task test split
#   E1_STAGES="5 6" bash scripts/run_e1_when2tool.sh     # only the AgentRT stages

cd "$(dirname "$0")/.."

E1_MODEL="${E1_MODEL:-Qwen3-4B-Instruct-2507}"
E1_MAX_SAMPLES="${E1_MAX_SAMPLES:-750}"
E1_STAGES="${E1_STAGES:-0 1 2 3 4 5 6}"
E1_PRESSURES="${E1_PRESSURES:-0.0 0.25 0.5 0.75 0.9 1.0}"
E1_THRESHOLDS="${E1_THRESHOLDS:-0.3 0.5 0.7 0.9}"
# Composition arms as mode:pressure. "steer" enforces the probe verdict the way
# Probe&Prefill does and is the arm the composition claim rests on; the single "hard"
# arm is the mechanism ablation, and exists to show how much of the combined arm's
# behaviour comes from making the probe unappealable rather than from the gate.
E1_COMBO_ARMS="${E1_COMBO_ARMS:-steer:0.0 steer:0.5 steer:0.75 hard:0.0}"
# Matched to the Probe&Prefill threshold the combination is compared against.
E1_NECESSITY_THRESHOLD="${E1_NECESSITY_THRESHOLD:-0.5}"
E1_MAX_MODEL_LEN="${E1_MAX_MODEL_LEN:-8192}"
E1_MAX_NEW_TOKENS="${E1_MAX_NEW_TOKENS:-1024}"
E1_OUT="${E1_OUT:-outputs/e1}"
W2T_DIR="${W2T_DIR:-$HOME/agentrt/when2tool}"

export W2T_GPU_MEM_UTIL="${W2T_GPU_MEM_UTIL:-0.35}"
export W2T_MAX_NUM_SEQS="${W2T_MAX_NUM_SEQS:-32}"

MODEL_PATH="/models/${E1_MODEL}"
PROBE_DIR="probe_data/${E1_MODEL}"

# Paths are container-relative (/w2t is the checkout; see scripts/spark_when2tool.sh).
if [[ "$E1_MAX_SAMPLES" == "0" ]]; then
  TEST_DATA="data/tasks_v1_test.json"
  TRAIN_DATA="data/tasks_v1_train.json"
else
  TEST_DATA="data/tasks_v1_test_${E1_MAX_SAMPLES}.json"
  TRAIN_DATA="data/tasks_v1_train.json"
fi

# The three upstream entry points take different flags, so they get different
# argument sets rather than one shared array.
EVAL_ARGS=(--model_path "$MODEL_PATH" --backend vllm --tensor_parallel_size 1
           --max_model_len "$E1_MAX_MODEL_LEN" --max_new_tokens "$E1_MAX_NEW_TOKENS"
           --n_runs 1 --enable_thinking false --data_path "$TEST_DATA")
PROBE_EVAL_ARGS=(--model_path "$MODEL_PATH" --tensor_parallel_size 1
                 --max_model_len "$E1_MAX_MODEL_LEN" --max_new_tokens "$E1_MAX_NEW_TOKENS"
                 --n_runs 1 --data_path "$TEST_DATA")

has_stage() { [[ " $E1_STAGES " == *" $1 "* ]]; }
w2t() { bash scripts/spark_when2tool.sh "$@"; }
log() { printf '\n[e1 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

mkdir -p "$W2T_DIR/$E1_OUT"

if has_stage 0 && [[ "$E1_MAX_SAMPLES" != "0" ]]; then
  log "stage 0: stratified ${E1_MAX_SAMPLES}-task subset shared by every stage"
  w2t python src/make_subset.py --input data/tasks_v1_test.json \
    --output "$TEST_DATA" --n "$E1_MAX_SAMPLES" --seed 0 || { echo "E1_FAIL stage=0"; exit 1; }
fi

if has_stage 1; then
  log "stage 1: upstream prompt-mode baselines"
  w2t python src/run_eval.py "${EVAL_ARGS[@]}" \
    --prompt_mode all --reasoning_mode all \
    --output_path "${E1_OUT}/baselines.json" || echo "E1_FAIL stage=1"
fi

if has_stage 2; then
  # Hidden states come from a transformers forward pass, not vLLM, so this is the
  # slow stage. It runs once per model and is reused by stages 3, 4 and 6.
  log "stage 2: hidden-state features and tool-necessity labels"
  w2t python src/extract_features.py --model_path "$MODEL_PATH" \
    --data_path "$TRAIN_DATA" --data_path_test "$TEST_DATA" \
    --output_dir "$PROBE_DIR" --tensor_parallel_size 1 \
    --max_model_len "$E1_MAX_MODEL_LEN" || echo "E1_FAIL stage=2"
fi

if has_stage 3; then
  log "stage 3: train the linear probe"
  w2t python src/train_probe.py --data_dir "$PROBE_DIR" \
    --mode no_reasoning --output_dir "$PROBE_DIR" || echo "E1_FAIL stage=3"
fi

if has_stage 4; then
  log "stage 4: Probe&Prefill threshold sweep"
  for t in $E1_THRESHOLDS; do
    w2t python src/run_probe_eval.py "${PROBE_EVAL_ARGS[@]}" \
      --probe_dir "$PROBE_DIR" --threshold "$t" \
      --output_dir "${E1_OUT}/probe" || echo "E1_FAIL stage=4 t=$t"
  done
fi

if has_stage 5; then
  log "stage 5: AgentRT pressure sweep (resource-aware admission + enforcement)"
  for p in $E1_PRESSURES; do
    w2t python src/run_eval.py "${EVAL_ARGS[@]}" \
      --prompt_mode current --reasoning_mode no_reasoning \
      --agentrt --agentrt_pressure "$p" \
      --agentrt_calibration "$TRAIN_DATA" \
      --agentrt_context_budget "$E1_MAX_MODEL_LEN" \
      --output_path "${E1_OUT}/agentrt_p${p}.json" || echo "E1_FAIL stage=5 p=$p"
  done
fi

if has_stage 6; then
  # Composition: does an affordability gate add anything on top of a necessity probe?
  #
  # The arm has to differ from Probe&Prefill in exactly one respect, the added gate.
  # Probe&Prefill enforces its verdict by prefilling the assistant turn and leaving the
  # tool schema exposed, so the model may disregard it; AgentRT's own denial is binding.
  # Enforcing the *probe's* verdict the binding way would vary the mechanism as well as
  # the decision, and the difference would be unattributable -- that is what the first
  # version of this stage did. `--agentrt_necessity_mode steer` makes the probe half use
  # the probe's own mechanism; `hard` is kept as an explicit mechanism ablation.
  #
  # Pressures: 59% of this workload scores exactly 0 on the affordability gate. Before
  # admission gained a per-request tiebreak, the p-quantile of that distribution was 0 for
  # every p <= 0.59 and the knob did nothing over more than half its range -- p=0.0, 0.25
  # and 0.5 were one policy run three times (0.881/0.877/0.880, sd 0.002, which is the
  # harness's run-to-run noise floor). With the tiebreak the realized admission rate now
  # tracks the requested one: 100 / 79 / 53 / 24 / 11 / 0 percent at the grid below.
  log "stage 6: AgentRT + Probe&Prefill (composition)"
  necessity="${E1_OUT}/probe_probs.json"
  if [[ ! -f "$W2T_DIR/$necessity" ]]; then
    # Turn the trained probe into {task_id: P(tool_necessary)} so AgentRT can use the
    # probe's answer as the necessity half of the combined decision.
    w2t python src/export_probe_probs.py --probe_dir "$PROBE_DIR" \
      --output "$necessity" || { echo "E1_FAIL stage=6 probs"; exit 1; }
  fi
  for arm in $E1_COMBO_ARMS; do
    mode="${arm%%:*}"; p="${arm##*:}"
    log "stage 6 arm: necessity_mode=$mode pressure=$p"
    w2t python src/run_eval.py "${EVAL_ARGS[@]}" \
      --prompt_mode current --reasoning_mode no_reasoning \
      --agentrt --agentrt_pressure "$p" \
      --agentrt_calibration "$TRAIN_DATA" \
      --agentrt_context_budget "$E1_MAX_MODEL_LEN" \
      --agentrt_necessity "$necessity" \
      --agentrt_necessity_threshold "$E1_NECESSITY_THRESHOLD" \
      --agentrt_necessity_mode "$mode" \
      --output_path "${E1_OUT}/agentrt_probe_${mode}_p${p}.json" \
      || echo "E1_FAIL stage=6 mode=$mode p=$p"
  done
fi

log "E1_DONE"
