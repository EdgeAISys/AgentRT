#!/usr/bin/env bash
set -euo pipefail

# Run a When2Tool command inside the agentrt/when2tool container on a DGX Spark.
# The image is nvcr.io/nvidia/vllm:26.08-py3 plus datasets/scikit-learn/matplotlib
# (built from ~/agentrt/docker/Dockerfile.when2tool). Host paths are mounted so
# outputs land in ~/agentrt/when2tool/outputs and models come from ~/models.
#
# Usage:
#   bash scripts/spark_when2tool.sh python src/run_eval.py \
#       --model_path /models/Qwen3-4B-Instruct-2507 --tensor_parallel_size 1 \
#       --max_model_len 8192 --max_samples 20 --n_runs 1 --output_path outputs/smoke.json
#
# Environment:
#   W2T_DIR=$HOME/agentrt/when2tool     repo checkout (patched src/model.py reads W2T_* vars)
#   W2T_IMAGE=agentrt/when2tool:latest
#   W2T_GPU_MEM_UTIL=0.25               fraction of the unified pool vLLM may reserve
#   W2T_MAX_NUM_SEQS=32
#   W2T_NAME=w2t-$$                     container name (removed on exit)
#   W2T_DETACH=0                        1 = run detached (docker run -d) and print the name

W2T_DIR="${W2T_DIR:-$HOME/agentrt/when2tool}"
W2T_IMAGE="${W2T_IMAGE:-agentrt/when2tool:latest}"
W2T_GPU_MEM_UTIL="${W2T_GPU_MEM_UTIL:-0.25}"
W2T_MAX_NUM_SEQS="${W2T_MAX_NUM_SEQS:-32}"
W2T_NAME="${W2T_NAME:-w2t-$$}"
W2T_DETACH="${W2T_DETACH:-0}"
MODELS_DIR="${VLLM_MODELS_DIR:-$HOME/models}"

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <command inside container>" >&2
  exit 1
fi

run_flags=(--rm)
if [[ "$W2T_DETACH" == "1" ]]; then
  run_flags=(-d)
fi

docker run "${run_flags[@]}" --name "$W2T_NAME" \
  --gpus all --network host --ipc host --shm-size 16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HUB_OFFLINE=1 \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}" \
  -e W2T_GPU_MEM_UTIL="$W2T_GPU_MEM_UTIL" \
  -e W2T_MAX_NUM_SEQS="$W2T_MAX_NUM_SEQS" \
  -e PYTHONUNBUFFERED=1 \
  -e AGENTRT_REPO=/agentrt \
  -v "$MODELS_DIR:/models:ro" \
  -v "${W2T_DATA_DIR:-$HOME/agentrt/data}:/data:ro" \
  -v "${AGENTRT_REPO_DIR:-$HOME/agentrt/tool-reasoning-framework-PTE}:/agentrt:ro" \
  -v "$W2T_DIR:/w2t" \
  -v "${VLLM_CACHE_DIR:-$HOME/agentrt/cache/vllm}:/root/.cache/vllm" \
  -w /w2t \
  "$W2T_IMAGE" "$@"
