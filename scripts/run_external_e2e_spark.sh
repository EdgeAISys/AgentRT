#!/usr/bin/env bash
# End-to-end run of the four arms of the external-workload experiment on a DGX Spark.
#
# Follows the main-table protocol (Qwen2.5-7B-Instruct, vLLM, 4096-token context, c=32,
# temperature 0, 768 generated tokens per turn, per-variant board telemetry) on an external
# workload file produced by scripts/build_external_workloads.py:
#
#   TAG-s1                 no-tool tool-forced             (never-expose, always-expose)
#   TAG-sjson-unforced-s1  strict-json, tool_choice=auto  (the main table's strongest baseline)
#   TAG-direct-s1          AgentRT, direct route          (runtime executes and answers)
#
# Required: EXT_TAG (e.g. ext-dmmath-7b), EXT_WL (e.g. data/ext_dmmath_n300_r0p30_s1.json),
#           EXT_N (e.g. 300). Optional: SPARK_MODEL (default Qwen2.5-7B-Instruct), SPARK_PORT,
#           EXT_FILELOG=1 (table workloads: also run the agentrt-filelog-adapter arm),
#           EXT_SEED (draw number in the result prefixes, default 1).
# Before running: reserve the board, then copy edgepte/ scripts/ data/ to the board (the parser
# probe below refuses to run against a checkout whose parser is not the frozen one).
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[ext %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
: "${EXT_TAG:?set EXT_TAG}"; : "${EXT_WL:?set EXT_WL}"; : "${EXT_N:?set EXT_N}"
S="s${EXT_SEED:-1}"   # draw suffix of every result prefix
export SPARK_MODEL="${SPARK_MODEL:-Qwen2.5-7B-Instruct}" SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS="${VLLM_TOOL_ARGS:---enable-auto-tool-choice --tool-call-parser hermes}" VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
source scripts/spark_env.sh
export VLLM_RESTART="${EXT_VLLM_RESTART:-1}"
bash scripts/start_vllm_spark.sh || { echo "EXT_FAIL vllm"; exit 1; }
export VLLM_RESTART=0
python - <<'EOF' || { echo "EXT_FAIL parser probe"; exit 1; }
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/check_synth_paraphrase.py", "--bank", "original"], capture_output=True, text=True).stdout
assert "coverage (correct) 100.0%" in out, out
print("parser probe ok: 10/10 on the pre-registered paraphrases")
EOF
# Blob hashes of the working files (the board checkout is not a git repository).
git hash-object edgepte/policies/tool_synthesizer.py | grep -q '^7714668b' || { echo "EXT_FAIL tool_synthesizer.py is not the frozen blob 7714668b"; exit 1; }
git hash-object edgepte/runtime/file_log_adapter.py | grep -q '^6ba92052' || { echo "EXT_FAIL file_log_adapter.py is not the frozen blob 6ba92052"; exit 1; }

run_one() {  # prefix variants extra_env_assignments...
  local prefix="$1" variants="$2"; shift 2
  log "$prefix: $variants  ($EXT_WL, n=$EXT_N)"
  env "$@" \
    PTE_DATASET="$EXT_WL" PTE_SAMPLE_N="$EXT_N" \
    PTE_RESULT_PREFIX="$prefix" \
    PTE_VARIANTS="$variants" \
    EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED $prefix"
  python scripts/summarize_hardware_profiles.py \
    --glob "logs/hardware_profile_${prefix}_*_n${EXT_N}_*.csv" \
    --output-csv "results/policy_variants/${prefix}_hardware_energy_n${EXT_N}.csv" >/dev/null 2>&1
}

AGENTRT=edgepte-learned-runtime-soft-truncate
run_one "${EXT_TAG}-${S}" "no-tool tool-forced"
run_one "${EXT_TAG}-sjson-unforced-${S}" strict-json AGENTRT_BASELINE_TOOL_CHOICE=auto
run_one "${EXT_TAG}-direct-${S}" "$AGENTRT" AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1
# Table workloads: the file/log parser is a separate variant (the mixed-workload AgentRT
# variant never consults it), so EXT_FILELOG=1 adds it as a fifth arm.
if [[ "${EXT_FILELOG:-0}" == "1" ]]; then
  run_one "${EXT_TAG}-filelog-${S}" agentrt-filelog-adapter
fi

log "quick view"
for p in "${EXT_TAG}-${S}" "${EXT_TAG}-sjson-unforced-${S}" "${EXT_TAG}-direct-${S}" "${EXT_TAG}-filelog-${S}"; do
  f=$(ls results/policy_variants/${p}_*_combined.tsv 2>/dev/null | head -1)
  [ -f "$f" ] && { printf '%s  ' "$p"; cut -f1,3,10 "$f" | tail -n +2 | tr '\n' ' '; echo; }
done
echo "EXT_DONE $EXT_TAG"
