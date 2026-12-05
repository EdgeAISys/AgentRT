#!/usr/bin/env bash
# C2 rescue, GPU phase, on a DGX Spark. Everything the paper needs to replace the
# "parsers matched to the generator's wording" limitation with a measurement:
#
#   (a) AgentRT re-measured on the three ORIGINAL draws with the semantic parser
#       (prefix e2-7b-v2). The parser now also recognises one genuine gcd request in the
#       Math500 half of every draw, so the main-table row must come from this run.
#   (b) The full ten-policy matrix on the HELD-OUT PARAPHRASED draws (prefix e2p-7b),
#       plus the no-route ablation on the same draws (prefix ablp-notmpl). Same
#       parameters and answers as the original draws; only the 60 synthetic requests
#       per draw are worded differently.
#   (c) The paraphrased file/log workload, all seven arms (prefix filelog-para-qwen25-7b).
#   (d) Model-written paraphrases (the served Qwen2.5-7B rewrites every synthetic and
#       file/log request), the coverage probes on them, and AgentRT on a third workload
#       built from them (prefix e2l-7b).
#
# Budget: ~46 evaluator runs at ~3.6 min each on GB10 at c=32, plus paraphrase
# generation; about 3.5 hours. Needs ~35% of unified memory for vLLM.
set -uo pipefail
cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
log() { printf '\n[c2 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

export SPARK_MODEL=Qwen2.5-7B-Instruct SPARK_PORT="${SPARK_PORT:-8040}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.35}" VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32
source scripts/spark_env.sh
export VLLM_RESTART=1
bash scripts/start_vllm_spark.sh || { echo "C2_FAIL vllm"; exit 1; }
export VLLM_RESTART=0

VARIANTS="no-tool tool-forced react tool-optional-fewshot self-debug confidence-gate self-route strict-json-guided prunetir edgepte-learned-runtime-soft-truncate"

run_one() {  # prefix variants workload n extra_env_assignments...
  local prefix="$1" variants="$2" wl="$3" n="$4"; shift 4
  log "$prefix: $variants  ($wl)"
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

# Refuse to run against a parser that is not the frozen one.
python - <<'EOF' || { echo "C2_FAIL parser probe"; exit 1; }
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/check_synth_paraphrase.py", "--bank", "original"], capture_output=True, text=True).stdout
assert "coverage (correct) 100.0%" in out, out
print("parser probe ok: 10/10 on the pre-registered paraphrases")
EOF

# (a) AgentRT on the original draws, semantic parser.
for s in 1 2 3; do
  run_one "e2-7b-v2-s${s}" edgepte-learned-runtime-soft-truncate "data/e2_mixed_n200_r0p30_s${s}.json" 200
done

# (b) Full matrix + no-route ablation on the held-out paraphrased draws.
for s in 1 2 3; do
  run_one "e2p-7b-s${s}" "$VARIANTS" "data/e2p_mixed_n200_r0p30_s${s}.json" 200
  run_one "ablp-notmpl-s${s}" edgepte-learned-runtime-soft-truncate "data/e2p_mixed_n200_r0p30_s${s}.json" 200 AGENTRT_TEMPLATE_SYNTH=0
done

# (c) Paraphrased file/log workload, same environment as run_agentrt_fileqa_5090.sh
#     (which would rebuild the workload from the generator, so it is not called here).
log "file/log paraphrased"
env AGENTRT_FORCE_TOOL_ROUTE_MODE=standard AGENTRT_TEMPLATE_PREEXEC=0 AGENTRT_TEMPLATE_SYNTH=0 AGENTRT_ADAPTIVE_FORCE_TOOL=0 \
    EDGEPTE_TRUNCATE_STDOUT_MAX_CHARS=2048 EDGEPTE_TRUNCATE_STDERR_MAX_CHARS=2048 \
    EDGEPTE_TRUNCATE_STDOUT_MAX_LINES=60 EDGEPTE_TRUNCATE_STDERR_MAX_LINES=60 \
    PTE_DATASET=data/agentrt_fileqa_n100_s20260519_paraphrased.json PTE_SAMPLE_N=100 \
    PTE_RESULT_PREFIX=filelog-para-qwen25-7b PTE_MAX_ASSISTANT_TURNS=5 \
    PTE_VARIANTS="no-tool tool-forced strict-json lint-repair-truncate budget-soft-fallback edgepte-learned-runtime-soft-truncate agentrt-filelog-adapter" \
    EDGEPTE_PROFILE_PER_VARIANT=1 \
    bash scripts/run_profiled_policy_variants_5090.sh || log "FAILED filelog-para"
python scripts/summarize_hardware_profiles.py \
  --glob "logs/hardware_profile_filelog-para-qwen25-7b_*_n100_*.csv" \
  --output-csv results/policy_variants/filelog-para-qwen25-7b_hardware_energy_n100.csv >/dev/null 2>&1

# (d) Model-written paraphrases: generate, probe, and run AgentRT on a third workload.
log "model-written paraphrases"
python scripts/gen_llm_paraphrases.py mixed   --out data/llm_paraphrases_mixed.json   || log "FAILED gen mixed"
python scripts/gen_llm_paraphrases.py filelog --out data/llm_paraphrases_filelog.json || log "FAILED gen filelog"
mkdir -p results/c2
python scripts/check_synth_paraphrase.py   --bank llm     > results/c2/llm_coverage_mixed.txt   2>&1
python scripts/check_filelog_paraphrase.py --bank llm     > results/c2/llm_coverage_filelog.txt 2>&1
python scripts/check_synth_paraphrase.py   --bank heldout > results/c2/heldout_coverage_mixed.txt   2>&1
python scripts/check_filelog_paraphrase.py --bank heldout > results/c2/heldout_coverage_filelog.txt 2>&1
for s in 1 2 3; do
  python scripts/build_paraphrased_workload.py mixed --bank llm --seed "$s" --output "data/e2l_mixed_n200_r0p30_s${s}.json" || { log "FAILED build e2l s$s"; continue; }
  run_one "e2l-7b-s${s}" edgepte-learned-runtime-soft-truncate "data/e2l_mixed_n200_r0p30_s${s}.json" 200
done

docker rm -f "vllm-agentrt-${SPARK_PORT}" >/dev/null 2>&1
log "results"
for p in e2-7b-v2 e2p-7b ablp-notmpl e2l-7b; do
  for s in 1 2 3; do
    f=$(ls results/policy_variants/${p}-s${s}_*_combined.tsv 2>/dev/null | head -1)
    [ -f "$f" ] && { printf '%s s%s\n' "$p" "$s"; cut -f1,3,10,13,14 "$f" | column -t -s $'\t'; }
  done
done
f=$(ls results/policy_variants/filelog-para-qwen25-7b_*_combined.tsv 2>/dev/null | head -1)
[ -f "$f" ] && { echo "filelog-para"; cut -f1,3,10,25,26 "$f" | column -t -s $'\t'; }
log "C2_DONE"
