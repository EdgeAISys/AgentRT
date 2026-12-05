#!/usr/bin/env bash
# Source this on a DGX Spark before any run_*.sh script:
#   source scripts/spark_env.sh            # Qwen2.5-7B on port 8040
#   SPARK_MODEL=Qwen3-4B-Instruct-2507 SPARK_PORT=8041 source scripts/spark_env.sh
#
# It rebinds the 5090-era defaults (autodl paths, host venv, c=1) to the Spark
# layout: models under ~/models, vLLM in a docker container, evaluator in
# ~/agentrt/venv, and concurrency high enough to saturate GB10's
# bandwidth-bound decode (c=1 on Spark is ~6x slower than the 5090 runs).

SPARK_MODEL="${SPARK_MODEL:-Qwen2.5-7B-Instruct}"
SPARK_PORT="${SPARK_PORT:-8040}"
SPARK_MODELS_DIR="${SPARK_MODELS_DIR:-$HOME/models}"

# Launcher used by the run_*.sh scripts.
export VLLM_START_SCRIPT="scripts/start_vllm_spark.sh"
export VLLM_MODEL="$SPARK_MODEL"
export VLLM_MODELS_DIR="$SPARK_MODELS_DIR"
export VLLM_SERVED_NAME="$SPARK_MODEL"
export VLLM_PORT="$SPARK_PORT"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.25}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-32}"
export VLLM_SERVING_PROFILE="${VLLM_SERVING_PROFILE:-optimized}"

# Evaluator side (host venv, talks to the container over localhost).
export PTE_VENV_DIR="${PTE_VENV_DIR:-$HOME/agentrt/venv}"
export VLLM_VENV_DIR="/nonexistent"          # start_vllm_5090.sh must not activate anything here
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_BASE_URL="http://127.0.0.1:${SPARK_PORT}/v1"
export OPENAI_MODEL="$SPARK_MODEL"
export TOKENIZER_PATH="$SPARK_MODELS_DIR/$SPARK_MODEL"
export PYTHON_SERVICE_URL="${PYTHON_SERVICE_URL:-local-subprocess}"
export PTE_MAX_CONCURRENT="${PTE_MAX_CONCURRENT:-32}"

# Offline-only network on the Sparks: only hf-mirror is reachable.
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "spark_env: model=$SPARK_MODEL port=$SPARK_PORT tokenizer=$TOKENIZER_PATH concurrency=$PTE_MAX_CONCURRENT"
