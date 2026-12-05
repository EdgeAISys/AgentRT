#!/usr/bin/env bash
# Second-model-family replication of the main-table rows, on a DGX Spark.
#
# The first draft verifies C1 (exposure costs accuracy on tool-negative requests) on one
# model family, Qwen2.5. This script re-measures the rows a reviewer would ask about on
# another served model, on the three ORIGINAL draws, with the same evaluator, the same
# 4096-token context, c=32, temperature 0 and 768 generated tokens per turn:
#
#   matrix   no-tool tool-forced react self-debug strict-json-guided AgentRT   (prefix TAG-s{1,2,3})
#   unforced strict-json with tool_choice=auto                                  (prefix TAG-sjson-unforced-s{s})
#   no-route AgentRT with the exact-compute route disabled                      (prefix TAG-notmpl-s{s})
#
# 8 evaluator runs per draw, 24 per model, about 1.5 to 2 hours at ~4 min each.
# Energy is only comparable within one board, so keep one model per Spark.
#
# Required environment:
#   FAMILY_TAG      result prefix, e.g. llama31-8b or qwen3-8b
#   SPARK_MODEL     directory under ~/models
#   VLLM_TOOL_ARGS  e.g. '--enable-auto-tool-choice --tool-call-parser llama3_json --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_llama3.1_json.jinja'
#   VLLM_EXTRA_ARGS e.g. '--default-chat-template-kwargs {"enable_thinking":false}'   (Qwen3)
# Optional:
#   MODE=smoke      one draw, N=8, tool-forced + AgentRT only, prefix TAG-smoke; then exit
#   MODE=auto       smoke, check it (8 rows, tool calls happen, no format collapse), then full
#   SPARK_PORT      default 8040
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[fam %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

: "${FAMILY_TAG:?set FAMILY_TAG}"
: "${SPARK_MODEL:?set SPARK_MODEL}"
: "${VLLM_TOOL_ARGS:?set VLLM_TOOL_ARGS}"
MODE="${MODE:-full}"
export SPARK_MODEL SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
export VLLM_TOOL_ARGS VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
source scripts/spark_env.sh
export VLLM_RESTART="${FAM_VLLM_RESTART:-1}"   # FAM_VLLM_RESTART=0 reuses a server already serving this model
bash scripts/start_vllm_spark.sh || { echo "FAM_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

# Refuse to run against a parser that is not the frozen one (same guard as the C2 campaign).
python - <<'EOF' || { echo "FAM_FAIL parser probe"; exit 1; }
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/check_synth_paraphrase.py", "--bank", "original"], capture_output=True, text=True).stdout
assert "coverage (correct) 100.0%" in out, out
print("parser probe ok: 10/10 on the pre-registered paraphrases")
EOF

run_one() {  # prefix variants workload n extra_env_assignments...
  local prefix="$1" variants="$2" wl="$3" n="$4"; shift 4
  log "$prefix: $variants  ($wl, n=$n)"
  env "$@" \
    PTE_DATASET="$wl" PTE_SAMPLE_N="$n" \
    PTE_RESULT_PREFIX="$prefix" \
    PTE_VARIANTS="$variants" \
    EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_policy_variants_5090.sh || log "FAILED $prefix"
  python scripts/summarize_hardware_profiles.py \
    --glob "logs/hardware_profile_${prefix}_*_n${n}_*.csv" \
    --output-csv "results/policy_variants/${prefix}_hardware_energy_n${n}.csv" >/dev/null 2>&1
}

AGENTRT=edgepte-learned-runtime-soft-truncate
MATRIX="no-tool tool-forced react self-debug strict-json-guided $AGENTRT"

if [[ "$MODE" == "smoke" || "$MODE" == "auto" ]]; then
  run_one "${FAMILY_TAG}-smoke" "tool-forced $AGENTRT" "data/e2_mixed_n200_r0p30_s1.json" 8
  log "smoke done"
  for f in results/policy_variants/${FAMILY_TAG}-smoke_*_combined.tsv; do
    [ -f "$f" ] && { echo "== $f"; cut -f1-12 "$f" | head -4; }
  done
  # MODE=auto: continue into the full campaign only if the smoke run looks like a working
  # tool loop: both variants have 8 rows, tool-forced actually calls the tool, no format collapse.
  python - "$FAMILY_TAG" <<'EOF' || { echo "FAM_FAIL smoke check"; exit 1; }
import csv, glob, sys
tag = sys.argv[1]
fs = glob.glob(f"results/policy_variants/{tag}-smoke_*_combined.tsv")
assert len(fs) == 1, fs
rows = {r["variant"]: r for r in csv.DictReader(open(fs[0]), delimiter="\t")}
assert set(rows) >= {"tool-forced", "edgepte-learned-runtime-soft-truncate"}, sorted(rows)
for v, r in rows.items():
    assert int(r["rows"]) == 8, (v, r["rows"])
    assert int(float(r["format_collapse"])) == 0, (v, r["format_collapse"])
assert float(rows["tool-forced"]["tool_calls_per_sample"]) >= 0.5, rows["tool-forced"]["tool_calls_per_sample"]
print("smoke check ok:", {v: (r["accuracy"], r["tool_calls_per_sample"]) for v, r in rows.items()})
EOF
  [[ "$MODE" == "smoke" ]] && exit 0
fi

for s in ${FAM_SEEDS:-1 2 3}; do
  wl="data/e2_mixed_n200_r0p30_s${s}.json"
  run_one "${FAMILY_TAG}-s${s}" "$MATRIX" "$wl" 200
  run_one "${FAMILY_TAG}-sjson-unforced-s${s}" strict-json "$wl" 200 AGENTRT_BASELINE_TOOL_CHOICE=auto
  run_one "${FAMILY_TAG}-notmpl-s${s}" "$AGENTRT" "$wl" 200 AGENTRT_TEMPLATE_SYNTH=0
done

log "all runs finished; quick accuracy/energy view"
for s in ${FAM_SEEDS:-1 2 3}; do
  for p in "${FAMILY_TAG}-s${s}" "${FAMILY_TAG}-sjson-unforced-s${s}" "${FAMILY_TAG}-notmpl-s${s}"; do
    f=$(ls results/policy_variants/${p}_*_combined.tsv 2>/dev/null | head -1)
    [ -f "$f" ] && { printf '%s  ' "$p"; cut -f1,3,10 "$f" | tail -n +2 | tr '\n' ' '; echo; }
  done
done
echo "FAM_DONE $FAMILY_TAG"
