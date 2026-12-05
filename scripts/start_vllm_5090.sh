#!/usr/bin/env bash
set -euo pipefail

# Start a local OpenAI-compatible vLLM server on an RTX 5090.
# Defaults are the stable smoke-test settings that worked on the rented 5090.
#
# Useful environment variables:
#   VLLM_MODEL=/root/autodl-tmp/modelscope/Qwen/Qwen2.5-1.5B-Instruct
#   VLLM_VENV_DIR=/root/autodl-tmp/venvs/pte
#   VLLM_HOST=0.0.0.0
#   VLLM_PORT=8000
#   VLLM_MAX_MODEL_LEN=1024
#   VLLM_GPU_MEMORY_UTILIZATION=0.50
#   VLLM_ATTENTION_BACKEND=TRITON_ATTN
#   VLLM_ENFORCE_EAGER=1
#   VLLM_SERVING_PROFILE=optimized|degraded   (default: optimized)
#   VLLM_BACKGROUND=1
#   VLLM_RESTART=1
#   VLLM_TOOL_ARGS='--enable-auto-tool-choice --tool-call-parser hermes'

cd "$(dirname "$0")/.."

venv_dir="${VLLM_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

VLLM_MODEL="${VLLM_MODEL:-/root/autodl-tmp/modelscope/Qwen/Qwen2.5-1.5B-Instruct}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1024}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.50}"
VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}"
# Serving profile controls whether the stock vLLM optimizations are active.
#   optimized (default): prefix caching, chunked prefill, and CUDA graphs on.
#                        This is what a real deployment runs, and it is the
#                        configuration every headline number must be measured on.
#   degraded:            the pre-2026-08 configuration, retained only so the
#                        earlier results remain reproducible and so the paper
#                        can report the sensitivity of its claims to cache reuse.
VLLM_SERVING_PROFILE="${VLLM_SERVING_PROFILE:-optimized}"
if [[ "$VLLM_SERVING_PROFILE" == "degraded" ]]; then
  VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
else
  VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
fi
VLLM_BACKGROUND="${VLLM_BACKGROUND:-1}"
VLLM_RESTART="${VLLM_RESTART:-0}"
VLLM_TOOL_ARGS="${VLLM_TOOL_ARGS:---enable-auto-tool-choice --tool-call-parser hermes}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_LOG_DIR="${VLLM_LOG_DIR:-logs}"
VLLM_PID_FILE="${VLLM_PID_FILE:-$VLLM_LOG_DIR/vllm_qwen25.pid}"
VLLM_LOG_FILE="${VLLM_LOG_FILE:-$VLLM_LOG_DIR/vllm_qwen25.log}"

mkdir -p "$VLLM_LOG_DIR"

export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

health_url="http://127.0.0.1:${VLLM_PORT}/v1/models"
if python - "$health_url" <<'PY' >/tmp/vllm_health_check.txt 2>/tmp/vllm_health_check.err
import sys
import urllib.request

body = urllib.request.urlopen(sys.argv[1], timeout=2).read().decode()
print(body[:1000])
PY
then
  if [[ "$VLLM_RESTART" != "1" ]]; then
    echo "vLLM API is already reachable at $health_url"
    cat /tmp/vllm_health_check.txt
    echo "Set VLLM_RESTART=1 to restart it."
    exit 0
  fi
fi

if [[ -f "$VLLM_PID_FILE" ]]; then
  old_pid="$(cat "$VLLM_PID_FILE" || true)"
  if [[ -n "${old_pid:-}" ]] && kill -0 "$old_pid" 2>/dev/null; then
    if [[ "$VLLM_RESTART" == "1" ]]; then
      echo "Stopping existing vLLM process: $old_pid"
      kill "$old_pid"
      sleep 3
    else
      echo "vLLM already appears to be running: $old_pid"
      echo "Set VLLM_RESTART=1 to stop it and start a fresh server."
      exit 0
    fi
  fi
fi

if [[ "$VLLM_RESTART" == "1" ]]; then
  mapfile -t existing_pids < <(pgrep -f "vllm.*serve.*--port ${VLLM_PORT}" || true)
  if [[ "${#existing_pids[@]}" -gt 0 ]]; then
    echo "Stopping vLLM process(es) on port $VLLM_PORT: ${existing_pids[*]}"
    kill "${existing_pids[@]}" || true
    sleep 3
  fi
fi

echo "Starting vLLM:"
echo "  model: $VLLM_MODEL"
echo "  host:  $VLLM_HOST"
echo "  port:  $VLLM_PORT"
echo "  max model len: $VLLM_MAX_MODEL_LEN"
echo "  gpu memory util: $VLLM_GPU_MEMORY_UTILIZATION"
echo "  attention backend: $VLLM_ATTENTION_BACKEND"
echo "  enforce eager: $VLLM_ENFORCE_EAGER"
echo "  serving profile: $VLLM_SERVING_PROFILE"
echo "  tool args: $VLLM_TOOL_ARGS"
echo "  log file: $VLLM_LOG_FILE"

cmd=(
  vllm serve "$VLLM_MODEL"
  --host "$VLLM_HOST"
  --port "$VLLM_PORT"
  --dtype auto
  --max-model-len "$VLLM_MAX_MODEL_LEN"
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
  --trust-remote-code
  --generation-config vllm
  --attention-backend "$VLLM_ATTENTION_BACKEND"
)

if [[ "$VLLM_ENFORCE_EAGER" == "1" ]]; then
  cmd+=(--enforce-eager)
fi

# The degraded profile reproduces the original measurement setup, which
# disabled cache reuse and chunked prefill. The optimized profile leaves vLLM's
# defaults in place so that AgentRT is measured against a serving stack that
# already mitigates context regrowth.
if [[ "$VLLM_SERVING_PROFILE" == "degraded" ]]; then
  cmd+=(--no-enable-prefix-caching --no-enable-chunked-prefill)
else
  cmd+=(--enable-prefix-caching --enable-chunked-prefill)
fi

if [[ "$VLLM_BACKGROUND" == "1" ]]; then
  # shellcheck disable=SC2086
  nohup "${cmd[@]}" $VLLM_TOOL_ARGS $VLLM_EXTRA_ARGS > "$VLLM_LOG_FILE" 2>&1 &
  pid="$!"
  echo "$pid" > "$VLLM_PID_FILE"
  echo "Started vLLM in background: $pid"
  echo "Waiting for /v1/models..."
  python - <<PY
import time
import urllib.request

url = "http://127.0.0.1:${VLLM_PORT}/v1/models"
for i in range(60):
    try:
        body = urllib.request.urlopen(url, timeout=2).read().decode()
        print(body[:1000])
        raise SystemExit(0)
    except Exception as exc:
        print(f"not ready {i}: {type(exc).__name__}: {exc}")
        time.sleep(2)
raise SystemExit(1)
PY
else
  # shellcheck disable=SC2086
  exec "${cmd[@]}" $VLLM_TOOL_ARGS $VLLM_EXTRA_ARGS
fi
