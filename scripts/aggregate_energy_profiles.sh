#!/usr/bin/env bash
# Aggregate the per-variant hardware profiles this session's runs left in logs/ into the
# results/policy_variants/<prefix>_hardware_energy_n<N>.csv that analyze_goodput.py reads.
#
# run_policy_variants_5090.sh writes the per-variant profiles but never aggregates them;
# only the older per-workload wrappers (run_agentrt_mixed_workload_5090.sh and friends)
# did. Without this step every run in this session would report accuracy and PTE but no
# J/solved, which is the metric the paper now leads with. The raw samples are on disk, so
# this can be run at any time, including retroactively.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate

shopt -s nullglob
declare -A seen
for f in logs/hardware_profile_*_n*_*.csv; do
  base=$(basename "$f")
  # hardware_profile_<prefix>_<variant>_n<N>_<date>_<time>.csv
  rest=${base#hardware_profile_}
  n=$(echo "$rest" | grep -oE "_n[0-9]+_[0-9]{8}_[0-9]{6}\.csv$" | grep -oE "[0-9]+" | head -1)
  # The prefix is everything before the variant; recover it from the known run prefixes.
  for p in e2-7b-s1 e2-7b-s2 e2-7b-s3 c2-tableqa-7b trained-toolrl-s1 trained-smart-s1 \
           trained-smoke-toolrl trained-smoke-smart baseline-smoke-qwen25-1p5b; do
    if [[ "$rest" == "${p}_"* ]]; then
      key="${p}|${n}"
      [[ -n "${seen[$key]:-}" ]] && continue
      seen[$key]=1
      out="results/policy_variants/${p}_hardware_energy_n${n}.csv"
      python scripts/summarize_hardware_profiles.py \
        --glob "logs/hardware_profile_${p}_*_n${n}_*.csv" --output-csv "$out" >/dev/null 2>&1 \
        && echo "wrote $out ($(( $(wc -l < "$out") - 1 )) variants)"
      break
    fi
  done
done
