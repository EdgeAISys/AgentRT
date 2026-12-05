#!/usr/bin/env bash
set -euo pipefail

# Start an OpenAI-compatible vLLM server on a DGX Spark (GB10, unified memory)
# inside NVIDIA's vLLM container. Mirrors the env-var interface of
# scripts/start_vllm_5090.sh so that run_*.sh scripts work unchanged; point them
# at this launcher with VLLM_START_SCRIPT=scripts/start_vllm_spark.sh.
#
# Differences from the 5090 launcher:
#   - vLLM runs in nvcr.io/nvidia/vllm:<tag>, not in a host venv (the host has no
#     CUDA torch / vLLM for aarch64 + sm_121).
#   - VLLM_MODEL is a directory name under $VLLM_MODELS_DIR on the host, which the
#     container sees as /models/<name>. The server is exposed under
#     --served-model-name $VLLM_SERVED_NAME, so set OPENAI_MODEL to that name and
#     TOKENIZER_PATH to the host directory (see scripts/spark_env.sh).
#   - No attention backend is forced; vLLM picks the Blackwell default.
#   - GPU memory utilization is a fraction of the ~120 GB unified pool. 0.25
#     (~30 GB) fits a 7B bf16 model with a 4096 context at 32 concurrent
#     sequences and coexists with other containers on the same Spark.
#   - The PID file stores the container name; VLLM_RESTART=1 removes it.
#
# Environment variables:
#   VLLM_MODEL=Qwen2.5-7B-Instruct
#   VLLM_MODELS_DIR=$HOME/models
#   VLLM_SERVED_NAME=$VLLM_MODEL
#   VLLM_HOST=0.0.0.0
#   VLLM_PORT=8040
#   VLLM_MAX_MODEL_LEN=4096
#   VLLM_GPU_MEMORY_UTILIZATION=0.25
#   VLLM_MAX_NUM_SEQS=32
#   VLLM_SERVING_PROFILE=optimized|degraded   (default: optimized)
#   VLLM_IMAGE=nvcr.io/nvidia/vllm:26.08-py3
#   VLLM_CONTAINER=vllm-agentrt-$VLLM_PORT
#   VLLM_RESTART=1
#   VLLM_TOOL_ARGS='--enable-auto-tool-choice --tool-call-parser hermes'
#   VLLM_EXTRA_ARGS=''
#   VLLM_READY_TIMEOUT_S=900

cd "$(dirname "$0")/.."

VLLM_MODEL="${VLLM_MODEL:-Qwen2.5-7B-Instruct}"
VLLM_MODELS_DIR="${VLLM_MODELS_DIR:-$HOME/models}"
VLLM_SERVED_NAME="${VLLM_SERVED_NAME:-$(basename "$VLLM_MODEL")}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8040}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.25}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-32}"
VLLM_SERVING_PROFILE="${VLLM_SERVING_PROFILE:-optimized}"
VLLM_IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.08-py3}"
VLLM_CONTAINER="${VLLM_CONTAINER:-vllm-agentrt-${VLLM_PORT}}"
VLLM_RESTART="${VLLM_RESTART:-0}"
VLLM_TOOL_ARGS="${VLLM_TOOL_ARGS:---enable-auto-tool-choice --tool-call-parser hermes}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_READY_TIMEOUT_S="${VLLM_READY_TIMEOUT_S:-900}"
VLLM_LOG_DIR="${VLLM_LOG_DIR:-logs}"
VLLM_PID_FILE="${VLLM_PID_FILE:-$VLLM_LOG_DIR/vllm_spark_${VLLM_PORT}.pid}"
VLLM_LOG_FILE="${VLLM_LOG_FILE:-$VLLM_LOG_DIR/vllm_spark_${VLLM_PORT}.log}"

mkdir -p "$VLLM_LOG_DIR"

# Accept either a bare directory name or an absolute host path.
if [[ "$VLLM_MODEL" == /* ]]; then
  host_model_dir="$VLLM_MODEL"
  VLLM_MODELS_DIR="$(dirname "$VLLM_MODEL")"
  container_model_path="/models/$(basename "$VLLM_MODEL")"
else
  host_model_dir="$VLLM_MODELS_DIR/$VLLM_MODEL"
  container_model_path="/models/$VLLM_MODEL"
fi
if [[ ! -f "$host_model_dir/config.json" ]]; then
  echo "model not found or incomplete: $host_model_dir (no config.json)" >&2
  exit 1
fi

health_url="http://127.0.0.1:${VLLM_PORT}/v1/models"
health_check() {
  python3 - "$health_url" <<'PY' 2>/dev/null
import sys, urllib.request
body = urllib.request.urlopen(sys.argv[1], timeout=2).read().decode()
print(body[:600])
PY
}

if health_check >/tmp/vllm_spark_health.txt; then
  if [[ "$VLLM_RESTART" != "1" ]]; then
    echo "vLLM API is already reachable at $health_url"
    cat /tmp/vllm_spark_health.txt
    echo "Set VLLM_RESTART=1 to restart it."
    exit 0
  fi
fi

existing="$(docker ps -aq --filter "name=^${VLLM_CONTAINER}$" || true)"
if [[ -n "$existing" ]]; then
  if [[ "$VLLM_RESTART" == "1" ]]; then
    echo "Removing existing container: $VLLM_CONTAINER"
    docker rm -f "$VLLM_CONTAINER" >/dev/null
  elif docker ps -q --filter "name=^${VLLM_CONTAINER}$" | grep -q .; then
    echo "Container $VLLM_CONTAINER is already running but not healthy yet; waiting."
  else
    docker rm -f "$VLLM_CONTAINER" >/dev/null
    existing=""
  fi
fi

if [[ -z "$existing" || "$VLLM_RESTART" == "1" ]]; then
  # Refuse to reuse a port another container already listens on.
  if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${VLLM_PORT}$"; then
    echo "port ${VLLM_PORT} is already in use on this host; pick another VLLM_PORT" >&2
    exit 1
  fi

  cmd=(
    docker run -d --name "$VLLM_CONTAINER"
    --gpus all --network host --ipc host --shm-size 16g
    --restart no
    -e HF_HUB_OFFLINE=1
    -e VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
    -v "$VLLM_MODELS_DIR:/models:ro"
    -v "$PWD:/work"
    -v "${VLLM_CACHE_DIR:-$HOME/agentrt/cache/vllm}:/root/.cache/vllm"
    "$VLLM_IMAGE"
    vllm serve "$container_model_path"
    --served-model-name "$VLLM_SERVED_NAME"
    --host "$VLLM_HOST"
    --port "$VLLM_PORT"
    --dtype bfloat16
    --max-model-len "$VLLM_MAX_MODEL_LEN"
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
    --max-num-seqs "$VLLM_MAX_NUM_SEQS"
    --trust-remote-code
    --generation-config vllm
  )
  # Same two profiles as the 5090 launcher: optimized keeps vLLM's defaults,
  # degraded reproduces the pre-2026-08 measurement setup.
  if [[ "$VLLM_SERVING_PROFILE" == "degraded" ]]; then
    cmd+=(--no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager)
  else
    cmd+=(--enable-prefix-caching --enable-chunked-prefill)
  fi

  echo "Starting vLLM on DGX Spark:"
  echo "  container: $VLLM_CONTAINER ($VLLM_IMAGE)"
  echo "  model:     $host_model_dir -> $container_model_path (served as $VLLM_SERVED_NAME)"
  echo "  port:      $VLLM_PORT"
  echo "  max model len / gpu util / max seqs: $VLLM_MAX_MODEL_LEN / $VLLM_GPU_MEMORY_UTILIZATION / $VLLM_MAX_NUM_SEQS"
  echo "  serving profile: $VLLM_SERVING_PROFILE"
  echo "  tool args: $VLLM_TOOL_ARGS"
  echo "  log file:  $VLLM_LOG_FILE"

  # shellcheck disable=SC2086
  "${cmd[@]}" $VLLM_TOOL_ARGS $VLLM_EXTRA_ARGS >/dev/null
  echo "$VLLM_CONTAINER" > "$VLLM_PID_FILE"
  nohup docker logs -f "$VLLM_CONTAINER" > "$VLLM_LOG_FILE" 2>&1 &
fi

echo "Waiting for $health_url (up to ${VLLM_READY_TIMEOUT_S}s)..."
deadline=$(( $(date +%s) + VLLM_READY_TIMEOUT_S ))
while (( $(date +%s) < deadline )); do
  if health_check; then
    echo "vLLM ready: $VLLM_CONTAINER"
    exit 0
  fi
  if ! docker ps -q --filter "name=^${VLLM_CONTAINER}$" | grep -q .; then
    echo "container exited; last log lines:" >&2
    docker logs --tail 40 "$VLLM_CONTAINER" >&2 || true
    exit 1
  fi
  sleep 5
done
echo "timed out waiting for vLLM; see $VLLM_LOG_FILE" >&2
exit 1
