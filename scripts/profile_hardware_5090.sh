#!/usr/bin/env bash
set -euo pipefail

# Sample NVIDIA GPU utilization, memory, and power during EdgePTE runs.

cd "$(dirname "$0")/.."

venv_dir="${PTE_VENV_DIR:-/root/autodl-tmp/venvs/pte}"
if [[ -d "$venv_dir" ]]; then
  source "$venv_dir/bin/activate"
fi

output="${1:-logs/hardware_profile_$(date +%Y%m%d_%H%M%S).csv}"
interval_s="${EDGEPTE_PROFILE_INTERVAL_S:-1}"
duration_s="${EDGEPTE_PROFILE_DURATION_S:-}"

args=(--output "$output" --interval-s "$interval_s")
if [[ -n "$duration_s" ]]; then
  args+=(--duration-s "$duration_s")
fi

python -m edgepte.profiler.hardware "${args[@]}"

