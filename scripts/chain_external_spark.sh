#!/usr/bin/env bash
# One launch for the external-workload end-to-end campaign: DeepMind Mathematics (four arms),
# then TabMWP (four arms plus the file/log adapter arm). Log: ~/agentrt/logs/ext_e2e.log.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
mkdir -p ~/agentrt/logs
{
  echo "[chain $(date +%F' '%T)] start"
  EXT_TAG=ext-dmmath-7b EXT_WL=data/ext_dmmath_n300_r0p30_s1.json EXT_N=300 \
    bash scripts/run_external_e2e_spark.sh
  EXT_TAG=ext-tabmwp-7b EXT_WL=data/ext_tabmwp_n300_r0p30_s1.json EXT_N=300 EXT_FILELOG=1 EXT_VLLM_RESTART=0 \
    bash scripts/run_external_e2e_spark.sh
  echo "[chain $(date +%F' '%T)] CHAIN_DONE"
} 2>&1 | tee -a ~/agentrt/logs/ext_e2e.log
