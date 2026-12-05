#!/usr/bin/env bash
# Install the AgentRT evaluator dependencies into ~/agentrt/venv and sanity-check the host side.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
# shellcheck disable=SC1091
source ~/agentrt/venv/bin/activate
PIP_INDEX=$(cat ~/agentrt/pip_index.txt 2>/dev/null)
grep -viE '^\s*(#|$)|sandbox_fusion' requirements.txt > /tmp/req_nosandbox.txt
echo "[$(date +%T)] pip install requirements (index: ${PIP_INDEX:-pypi})"
pip install -q -r /tmp/req_nosandbox.txt sympy $PIP_INDEX 2>&1 | tail -5
pip install -q sandbox-fusion $PIP_INDEX 2>&1 | tail -1 || true
echo "[$(date +%T)] import check"
python - <<'PY'
import importlib
mods = ["openai","httpx","jsonlines","matplotlib","pandas","requests","tenacity","tqdm","transformers","yaml","numpy","scipy","sympy"]
bad = []
for m in mods:
    try: importlib.import_module(m)
    except Exception as e: bad.append(f"{m}: {type(e).__name__}: {e}")
print("missing:", bad if bad else "none")
try:
    import sandbox_fusion; print("sandbox_fusion: ok")
except Exception as e: print("sandbox_fusion: not available (fine for local-subprocess):", type(e).__name__)
PY
echo "[$(date +%T)] tokenizer check"
python - <<'PY'
import os
from transformers import AutoTokenizer
p = os.path.expanduser("~/models/Qwen2.5-7B-Instruct")
if os.path.exists(os.path.join(p, "tokenizer.json")):
    t = AutoTokenizer.from_pretrained(p); print("tokenizer ok, vocab", len(t))
else:
    print("model not fully downloaded yet; skip")
PY
echo "[$(date +%T)] nvidia-smi sampler check"
python -m edgepte.profiler.hardware --output /tmp/hw_test.csv --interval-s 0.5 --duration-s 2 && head -3 /tmp/hw_test.csv
echo "[$(date +%T)] SETUP DONE"
