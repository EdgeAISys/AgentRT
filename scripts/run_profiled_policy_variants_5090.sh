#!/usr/bin/env bash
set -euo pipefail

# Run policy variants while sampling physical GPU metrics.

cd "$(dirname "$0")/.."

mkdir -p logs

if [[ "${EDGEPTE_PROFILE_PER_VARIANT:-1}" == "1" ]]; then
  echo "Running policy variants with per-variant hardware profiles."
  EDGEPTE_PROFILE_PER_VARIANT=1 bash scripts/run_policy_variants_5090.sh
  echo "Per-variant profiles: logs/hardware_profile_${PTE_RESULT_PREFIX:-qwen25-7b-policy}_*_n${PTE_SAMPLE_N:-50}_*.csv"
  exit 0
fi

profile_csv="${EDGEPTE_PROFILE_CSV:-logs/hardware_profile_$(date +%Y%m%d_%H%M%S).csv}"

echo "Starting hardware profiler: $profile_csv"
EDGEPTE_PROFILE_DURATION_S="" bash scripts/profile_hardware_5090.sh "$profile_csv" &
profiler_pid="$!"

cleanup() {
  if kill -0 "$profiler_pid" 2>/dev/null; then
    kill "$profiler_pid" 2>/dev/null || true
    wait "$profiler_pid" 2>/dev/null || true
  fi
  pkill -f "edgepte.profiler.hardware --output ${profile_csv}" 2>/dev/null || true
}
trap cleanup EXIT

bash scripts/run_policy_variants_5090.sh

cleanup
echo "Hardware profile: $profile_csv"
