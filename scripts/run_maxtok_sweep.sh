#!/usr/bin/env bash
# Experiment 2: does the PTE-versus-energy inversion survive a different generation cap?
#
# The paper reports that a token-level cost proxy ranks never-expose cheapest while
# measured energy ranks it most expensive, and attributes the gap to decode: never-expose
# runs to the cap on 31.5% of requests. That mechanism makes the result cap-dependent by
# construction, so a reviewer will ask what happens at a lower cap. Sweep it.
#
# Three policies are enough to make or break the claim: the one that hits the cap
# (never-expose), the strongest baseline, and ours. All three see the same cap within a
# sweep point, so each point is internally fair.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[maxtok %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT=8040
export VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "MAXTOK_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

WORKLOAD=data/e2_mixed_n200_r0p30_s1.json
VARIANTS="no-tool self-debug edgepte-learned-runtime-soft-truncate"

for cap in 256 512 768; do
  log "generation cap = $cap"
  OPENAI_API_EXTRA_PARAMS="{\"temperature\":0,\"max_tokens\":${cap}}" \
  PTE_DATASET="$WORKLOAD" PTE_SAMPLE_N=200 \
  PTE_RESULT_PREFIX="maxtok-${cap}-qwen25-7b" \
  PTE_VARIANTS="$VARIANTS" \
  EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED at cap=$cap (continuing)"

  python scripts/summarize_hardware_profiles.py \
    --glob "logs/hardware_profile_maxtok-${cap}-qwen25-7b_*_n200_*.csv" \
    --output-csv "results/policy_variants/maxtok-${cap}-qwen25-7b_hardware_energy_n200.csv" >/dev/null 2>&1
done

docker rm -f vllm-agentrt-8040 >/dev/null 2>&1
log "summary: does the proxy still invert the measured ranking?"
python scripts/analyze_goodput.py --filter maxtok- \
  --out-csv results/policy_variants/maxtok_goodput.csv \
  --out-md results/policy_variants/maxtok_goodput.md >/dev/null 2>&1
grep -E "^\| (no-tool|self-debug|edgepte)|maxtok-" results/policy_variants/maxtok_goodput.md 2>/dev/null | cut -c1-120
log "MAXTOK_DONE"
