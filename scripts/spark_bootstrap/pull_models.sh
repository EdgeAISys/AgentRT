#!/usr/bin/env bash
# Set up ~/agentrt/venv (huggingface_hub only) and pull AgentRT models from hf-mirror
# into ~/models/<name>, which the NVIDIA vLLM container already bind-mounts as /models.
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
# hf-mirror cannot proxy the Xet CAS backend (401 from cas-server.xethub.hf.co); force plain HTTP.
export HF_HUB_DISABLE_XET=1
mkdir -p ~/agentrt/logs ~/models
cd ~/agentrt
if [ ! -x venv/bin/python ]; then python3 -m venv venv; fi
# shellcheck disable=SC1091
source venv/bin/activate
PIP_INDEX=""
if ! curl -s -m 6 -o /dev/null -w "%{http_code}" https://pypi.org/simple/pip/ | grep -q 200; then
  PIP_INDEX="-i https://pypi.tuna.tsinghua.edu.cn/simple"
  echo "pypi.org unreachable, using tuna mirror"
fi
echo "$PIP_INDEX" > ~/agentrt/pip_index.txt
pip install -q -U pip $PIP_INDEX
pip install -q -U "huggingface_hub[cli]" $PIP_INDEX
pip uninstall -q -y hf_xet >/dev/null 2>&1 || true
if command -v hf >/dev/null 2>&1; then DL="hf download"; else DL="huggingface-cli download"; fi
MODELS="${MODELS:-Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct}"
for m in $MODELS; do
  name=${m#*/}
  echo "[$(date +%F' '%T)] pulling $m -> ~/models/$name"
  for attempt in 1 2 3 4 5 6; do
    if $DL "$m" --local-dir ~/models/"$name" --max-workers 4; then break; fi
    echo "[$(date +%T)] attempt $attempt failed, retrying in 30s"; sleep 30
  done
  echo "[$(date +%F' '%T)] done $m: $(du -sh ~/models/"$name" 2>/dev/null | cut -f1)"
done
DATASETS="${DATASETS:-}"
for d in $DATASETS; do
  name=${d#*/}
  echo "[$(date +%F' '%T)] pulling dataset $d -> ~/agentrt/data/$name"
  for attempt in 1 2 3 4; do
    if $DL "$d" --repo-type dataset --local-dir ~/agentrt/data/"$name" --max-workers 4; then break; fi
    echo "[$(date +%T)] attempt $attempt failed, retrying in 30s"; sleep 30
  done
done
echo "[$(date +%F' '%T)] ALL DONE"
