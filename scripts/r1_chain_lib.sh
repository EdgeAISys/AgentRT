#!/usr/bin/env bash
# Shared functions for the R1 (Information Sciences first-round revision) relay chains:
#   scripts/chain_r1_spark1.sh  (held-out wording e2p, model-written e2l, Spark-1 models, E4)
#   scripts/chain_r1_spark2.sh  (main wording e2, load sweep, Spark-2 models)
# Sourced, never run. Expects R1_BOARD (1|2) to be set by the chain.
#
# One evaluator invocation per (prefix, variant) so every run is skippable, logged in the
# manifest and soft-failing. Markers in the log: R1_STAGE_BEGIN/END <stage>,
# R1_RUN_FAIL <prefix> <variant>, R1_RUN_SKIP, R1_RUN_DONE, R1_STOPPED, R1_CHAIN_END.
# Halt between runs:  touch ~/agentrt/R1_STOP   (the current run finishes first).

cd ~/agentrt/tool-reasoning-framework-PTE
source ~/agentrt/venv/bin/activate
mkdir -p results/policy_variants results/_r1_partial logs
R1_MANIFEST="results/policy_variants/r1_manifest_spark${R1_BOARD}.tsv"
[[ -f "$R1_MANIFEST" ]] || printf 'stage\tworkload\tdraw\tvariant\tprefix\textra_env\trows\taccuracy\tenergy_file\tresult_dir\tstart\tend\tstatus\n' > "$R1_MANIFEST"
R1_STAGE="init"
R1_SERVE=""            # profile currently served by this chain
declare -A R1_DISABLED  # smoke-gated features that failed

log() { printf '[r1 %s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
stage_begin() { R1_STAGE="$1"; log "R1_STAGE_BEGIN $1"; }
stage_end() { log "R1_STAGE_END $1"; }
stop_vllm() { docker rm -f "vllm-agentrt-${SPARK_PORT:-8040}" >/dev/null 2>&1 || true; }
check_stop() {
  if [[ -f ~/agentrt/R1_STOP ]]; then
    log "R1_STOPPED (found ~/agentrt/R1_STOP) in stage $R1_STAGE"
    stop_vllm
    log "R1_CHAIN_END stopped"
    exit 0
  fi
}

# ------------------------------------------------------------------ serving profiles
# Every variable is set explicitly so nothing leaks from the previous model (e.g. the
# 8192 context of Qwen3.8 must not survive into a 7B run). Values are copied from each
# model's original chain script.
set_profile() {
  unset OPENAI_API_EXTRA_PARAMS PTE_API_TIMEOUT_S
  export SPARK_PORT=8040 VLLM_MAX_MODEL_LEN=4096 VLLM_MAX_NUM_SEQS=32 PTE_MAX_CONCURRENT=32 VLLM_EXTRA_ARGS=""
  case "$1" in
    qwen7b)      export SPARK_MODEL=Qwen2.5-7B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.35
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" ;;
    qwen7b-load) export SPARK_MODEL=Qwen2.5-7B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.35 VLLM_MAX_NUM_SEQS=128
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" ;;
    qwen15b)     export SPARK_MODEL=Qwen2.5-1.5B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.15
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" ;;
    mistral7b)   export SPARK_MODEL=Mistral-7B-Instruct-v0.3 VLLM_GPU_MEMORY_UTILIZATION=0.35
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser mistral --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_mistral_parallel.jinja" ;;
    qwen3-8b)    export SPARK_MODEL=Qwen3-8B VLLM_GPU_MEMORY_UTILIZATION=0.35
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes"
                 export VLLM_EXTRA_ARGS='--default-chat-template-kwargs {"enable_thinking":false}' ;;
    llama8b)     export SPARK_MODEL=Llama-3.1-8B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.35
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser llama3_json --chat-template /opt/vllm/vllm-src/examples/tool_chat_template_llama3.1_json.jinja" ;;
    qwen32b)     export SPARK_MODEL=Qwen2.5-32B-Instruct VLLM_GPU_MEMORY_UTILIZATION=0.80
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser hermes" ;;
    qwen38-27b)  export SPARK_MODEL=Qwen3.8-27B VLLM_GPU_MEMORY_UTILIZATION=0.75 VLLM_MAX_MODEL_LEN=8192
                 export VLLM_TOOL_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_xml"
                 export VLLM_EXTRA_ARGS='--reasoning-parser qwen3 --default-chat-template-kwargs {"enable_thinking":false} --limit-mm-per-prompt {"image":0,"video":0}'
                 export OPENAI_API_EXTRA_PARAMS='{"temperature":0,"max_tokens":2048}' PTE_API_TIMEOUT_S=3600 ;;
    *) log "unknown profile $1"; return 1 ;;
  esac
  source scripts/spark_env.sh >/dev/null
}

served_model_ok() {
  python3 - "$SPARK_PORT" "$SPARK_MODEL" <<'EOF' 2>/dev/null
import json, sys, urllib.request
ids = [m["id"] for m in json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models", timeout=5))["data"]]
sys.exit(0 if ids == [sys.argv[2]] else 1)
EOF
}

# serve PROFILE: (re)start vLLM for this profile unless this chain already serves it.
serve() {
  local profile="$1"
  set_profile "$profile" || return 1
  if [[ "$R1_SERVE" == "$profile" ]] && served_model_ok; then return 0; fi
  log "serving $profile ($SPARK_MODEL, util $VLLM_GPU_MEMORY_UTILIZATION, seqs $VLLM_MAX_NUM_SEQS, ctx $VLLM_MAX_MODEL_LEN)"
  R1_SERVE=""
  VLLM_RESTART=1 bash scripts/start_vllm_spark.sh > "logs/r1_vllm_start_${profile}.log" 2>&1 || { log "vLLM start failed for $profile"; return 1; }
  served_model_ok || { log "served model is not $SPARK_MODEL"; return 1; }
  R1_SERVE="$profile"
}

# ------------------------------------------------------------------ one run
# run_one STAGE WORKLOAD N PREFIX VARIANT PROFILE [REQUIRES] -- [ENV=VALUE ...]
#   REQUIRES: a smoke feature name (fewshot|pf|neutral|toolrl) or "-".
run_one() {
  local stage="$1" wl="$2" n="$3" prefix="$4" variant="$5" profile="$6" req="${7:--}"
  shift 7; [[ "${1:-}" == "--" ]] && shift
  local extra=("$@") extra_str="${*:-}"
  local wstem; wstem="$(basename "$wl" .json)"
  local draw; draw="$(sed -E 's/.*_s([0-9]+)$/\1/' <<<"$wstem")"
  local rdir="results/smoke_${wstem}_${variant}_n${n}_${prefix}-${variant}-n${n}_n${n}"
  check_stop
  manifest() {  # status rows acc energy start end
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stage" "$wl" "$draw" "$variant" "$prefix" \
      "${extra_str:--}" "$2" "$3" "$4" "$rdir" "$5" "$6" "$1" >> "$R1_MANIFEST"
  }
  if [[ "$req" != "-" && -n "${R1_DISABLED[$req]:-}" ]]; then
    log "R1_RUN_FAIL $prefix $variant (disabled: smoke for $req failed)"; manifest disabled_by_smoke - - - - -; return 0
  fi
  if [[ ! -f "$wl" ]]; then log "R1_RUN_FAIL $prefix $variant (missing $wl)"; manifest missing_workload - - - - -; return 0; fi
  local stats; stats="$(eval_stats "$rdir" "$n")"
  if [[ "${stats%% *}" == "complete" ]]; then
    log "R1_RUN_SKIP $prefix $variant (complete: $stats)"; read -r _ rows acc <<<"$stats"; manifest skipped_complete "$rows" "$acc" - - -; return 0
  fi
  if [[ -d "$rdir" ]]; then  # partial output of an interrupted run of this chain: set aside, never delete
    local ts; ts="$(date +%Y%m%d_%H%M%S)"
    mv "$rdir" "results/_r1_partial/$(basename "$rdir").$ts"
    for f in logs/hardware_profile_${prefix}_${variant}_n${n}_*.csv; do [[ -f "$f" ]] && mv "$f" "results/_r1_partial/"; done
    log "moved partial $rdir to results/_r1_partial/"
  fi
  if ! serve "$profile" || ! served_model_ok; then
    log "R1_RUN_FAIL $prefix $variant (vLLM for $profile not serving)"; manifest fail_vllm - - - "$(date +%FT%T)" "$(date +%FT%T)"; return 0
  fi
  local combined="results/policy_variants/${prefix}_${wstem}_n${n}_combined.tsv" keep=""
  [[ -f "$combined" ]] && { keep="$(mktemp)"; cp "$combined" "$keep"; }
  local t0; t0="$(date +%FT%T)"
  log "run $prefix $variant ($wl n=$n${extra_str:+, $extra_str})"
  env "${extra[@]}" PTE_DATASET="$wl" PTE_SAMPLE_N="$n" PTE_RESULT_PREFIX="$prefix" PTE_VARIANTS="$variant" \
    EDGEPTE_PROFILE_PER_VARIANT=1 bash scripts/run_policy_variants_5090.sh > "logs/r1_run_${prefix}_${variant}_n${n}.log" 2>&1
  local rc=$?
  local t1; t1="$(date +%FT%T)"
  merge_combined "$combined" "$keep" "$variant"
  python scripts/summarize_hardware_profiles.py --glob "logs/hardware_profile_${prefix}_*_n${n}_*.csv" \
    --output-csv "results/policy_variants/${prefix}_hardware_energy_n${n}.csv" >/dev/null 2>&1
  local energy; energy="$(ls -t logs/hardware_profile_${prefix}_${variant}_n${n}_*.csv 2>/dev/null | head -1)"
  stats="$(eval_stats "$rdir" "$n")"
  read -r st rows acc <<<"$stats"
  if [[ $rc -eq 0 && "$st" == "complete" ]]; then
    log "R1_RUN_DONE $prefix $variant rows=$rows acc=$acc"; manifest ok "$rows" "$acc" "${energy:--}" "$t0" "$t1"
  else
    log "R1_RUN_FAIL $prefix $variant (rc=$rc, $stats; see logs/r1_run_${prefix}_${variant}_n${n}.log)"
    manifest "fail_rc${rc}" "${rows:--}" "${acc:--}" "${energy:--}" "$t0" "$t1"
  fi
  return 0
}

eval_stats() {  # dir n -> "complete|partial|none rows acc"
  python3 - "$1" "$2" <<'EOF'
import glob, json, sys
d, n = sys.argv[1], int(sys.argv[2])
fs = sorted(glob.glob(f"{d}/*/eval_results_*.jsonl"))
if not fs:
    print("none 0 -"); sys.exit()
rows = [json.loads(l) for f in fs for l in open(f) if l.strip()]
acc = sum(float(r.get("score") or 0) for r in rows) / max(len(rows), 1)
print(("complete" if len(fs) == 1 and len(rows) == n else "partial"), len(rows), f"{acc:.3f}")
EOF
}

merge_combined() {  # combined backup variant: the runner rewrites the per-prefix TSV, keep earlier variants' rows
  local combined="$1" keep="$2" variant="$3"
  [[ -n "$keep" && -f "$keep" ]] || return 0
  python3 - "$combined" "$keep" "$variant" <<'EOF'
import os, sys
combined, keep, variant = sys.argv[1:4]
old = open(keep).read().splitlines()
new = open(combined).read().splitlines() if os.path.exists(combined) else old[:1]
rows = [r for r in old[1:] if r.split("\t")[0] != variant] + new[1:]
open(combined, "w").write("\n".join([new[0] if new else old[0]] + rows) + "\n")
EOF
  rm -f "$keep"
}

# ------------------------------------------------------------------ smoke (n=8)
# smoke_check FEATURE PREFIX WORKLOAD -> disables FEATURE on failure.
smoke_check() {
  local feature="$1" wl="$2"; shift 2
  if python3 scripts/r1_smoke_check.py "$feature" "$wl" "$@" >> "logs/r1_smoke_checks_spark${R1_BOARD}.log" 2>&1; then
    log "smoke $feature OK: $(tail -1 logs/r1_smoke_checks_spark${R1_BOARD}.log)"
  else
    R1_DISABLED[$feature]=1
    log "smoke $feature FAILED, its stages are disabled: $(tail -1 logs/r1_smoke_checks_spark${R1_BOARD}.log)"
  fi
}

preflight() {
  log "free disk: $(df -h ~ | tail -1 | awk '{print $4}')"
  local free_gb; free_gb="$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)"
  if (( free_gb < 100 )); then log "less than 100 GB free; R1_CHAIN_END aborted"; exit 1; fi
  python - <<'EOF' || { log "parser probe failed; R1_CHAIN_END aborted"; exit 1; }
import subprocess, sys
out = subprocess.run([sys.executable, "scripts/check_synth_paraphrase.py", "--bank", "original"], capture_output=True, text=True).stdout
assert "coverage (correct) 100.0%" in out, out
print("parser probe ok")
EOF
  log "frozen-parser probe ok (100.0% on the pre-registered paraphrases)"
}
