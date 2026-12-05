#!/usr/bin/env bash
# Spark 2: (1) start the Qwen3.8-27B download in the background, (2) while it runs, redraws 2
# and 3 of the external end-to-end workloads on Qwen2.5-7B, (3) then the Qwen3.8-27B family
# matrix (smoke first) and its pre-executed AgentRT variants. Log: ~/agentrt/logs/fam_qwen38_27b.log
set -uo pipefail
log() { printf '[chain38 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
source ~/agentrt/venv/bin/activate
mkdir -p ~/agentrt/logs
cd ~/agentrt/tool-reasoning-framework-PTE
if [ ! -f ~/models/Qwen3.8-27B/config.json ] || [ "$(ls ~/models/Qwen3.8-27B/*.safetensors 2>/dev/null | wc -l)" -lt 18 ]; then
  log "downloading Qwen3.8-27B in the background"
  ( HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 \
      hf download Qwen/Qwen3.8-27B --local-dir ~/models/Qwen3.8-27B > ~/agentrt/logs/dl_qwen38_27b.log 2>&1; echo $? > ~/agentrt/logs/dl_qwen38_27b.rc ) &
  DL_PID=$!
else
  DL_PID=""
fi
# external redraws on Qwen2.5-7B (already on this board)
for s in 2 3; do
  EXT_SEED=$s EXT_TAG=ext-dmmath-7b EXT_WL=data/ext_dmmath_n300_r0p30_s${s}.json EXT_N=300 EXT_VLLM_RESTART=$([ $s = 2 ] && echo 1 || echo 0) \
    bash scripts/run_external_e2e_spark.sh
  EXT_SEED=$s EXT_TAG=ext-tabmwp-7b EXT_WL=data/ext_tabmwp_n300_r0p30_s${s}.json EXT_N=300 EXT_FILELOG=1 EXT_VLLM_RESTART=0 \
    bash scripts/run_external_e2e_spark.sh
done
log "EXT_REDRAWS_DONE"
if [ -n "$DL_PID" ]; then
  wait "$DL_PID"
  [ "$(cat ~/agentrt/logs/dl_qwen38_27b.rc)" = "0" ] || { log "DL_FAIL"; exit 1; }
fi
log "weights present: $(ls ~/models/Qwen3.8-27B/*.safetensors | wc -l) shards"
export FAMILY_TAG=qwen38-27b SPARK_MODEL=Qwen3.8-27B VLLM_GPU_MEMORY_UTILIZATION=0.75
export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml"
export VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false} --limit-mm-per-prompt {"image":0,"video":0}'
MODE=auto bash scripts/run_family_replication_spark.sh
log "family matrix finished"
FAM_VLLM_RESTART=0 bash scripts/run_preexec_variants_spark.sh
log "CHAIN38_END"
