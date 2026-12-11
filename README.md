# AgentRT: code release

This repository holds the code of the paper "AgentRT: A Runtime Control Plane for Tool
Exposure and Execution in LLM Agent Serving". It contains:

- the AgentRT runtime (`edgepte/`), including both frozen parsers and the admission gate;
- the gate weights (`configs/edgepte_tool_gate_math500_n200.json`);
- the evaluator and serving client it runs on (`evaluator/`, `core/`, `reward/`, `tools/`,
  `utils/`, `schemas/`, `services/`);
- the baseline arms and all system prompts (`scripts/build_policy_variants.py`,
  `edgepte/baselines/`);
- the workload generators and the paraphrase banks (`scripts/build_*.py`,
  `scripts/paraphrase_bank*.py`) and the generated workloads (`data/`);
- the run scripts and the GPU energy sampling (`scripts/run_policy_variants_5090.sh`,
  `scripts/profile_hardware_5090.sh`, `scripts/summarize_hardware_profiles.py`);
- the evaluation and analysis scripts (`scripts/analyze_*.py`, `scripts/make_*.py`,
  `analysis/`);
- the When2Tool integration (`third_party/when2tool_patches/`).

The per-request result logs are distributed separately (see "Result logs").

Repository: https://github.com/EdgeAISys/AgentRT. Licence: MIT for the files written for
AgentRT (`LICENSE`). `NOTICE.md` states which files this licence does not cover, and
`UPSTREAM_FILES.txt` lists the files of the base framework.

## Layout

| Path | Content |
|---|---|
| `edgepte/policies/tool_synthesizer.py` | Exact-computation parser (frozen) |
| `edgepte/runtime/file_log_adapter.py` | File/log parser (frozen) |
| `edgepte/policies/tool_gate.py` | Admission gate (frozen) |
| `edgepte/runtime/` | Trajectory budget, payload repair (linter), output guard |
| `edgepte/baselines/` | Baseline helpers (router, self-debugging) |
| `evaluator/`, `core/`, `reward/`, `tools/`, `utils/`, `schemas/`, `services/` | Base inference framework (see "Provenance") |
| `configs/` | Gate weights and tool configurations |
| `data/` | Workloads, paraphrase banks, census corpora |
| `scripts/` | Workload builders, run scripts, energy sampling, analysis |
| `analysis/` | Printers for the LaTeX rows of the tables, computed from the logs or the analysis JSON files |
| `third_party/when2tool_patches/` | Patched files for the When2Tool benchmark |
| `docker/` | Python sandbox image |
| `tests/` | Unit tests |
| `result_analysis/`, `examples/` | From the base framework |

Some file and variable names still use `edgepte`, an earlier name of AgentRT.

## Provenance of the base framework

AgentRT is built on the inference framework at
https://github.com/sqs-ustc/tool-reasoning-framework-PTE, commit `355ebc9`. That
commit has 47 files and no licence file. Four of its files are modified here:

- `evaluator/base_evaluator.py`
- `reward/reward_calculator.py`
- `tools/__init__.py`
- `tools/python_tool.py`

`README.md` is replaced by this file. The other 42 upstream files are unchanged. They are:
`STRUCTURE.md`, the five files under `configs/` other than the gate and AgentRT configs
(`example_tool_config.yaml`, `python_tool_config.yaml`,
`search_visit_python_tool_config.yaml`, `search_visit_tool_config.yaml`,
`search_visit_tool_config_nosummary.yaml`), `core/__init__.py`, `core/rollout_trace.py`,
`data/aime24.json`, `data/aime25.json`, `data/math500.json`, `data/simpleqa.json`,
`data/webinstruct.json`, `evaluator/__init__.py`, `evaluator/base_interaction.py`,
`examples/example_usage.py`, `requirements.txt`, the five files under `result_analysis/`,
`reward/__init__.py`, `reward/base_reward_calculator.py`, `schemas/__init__.py`,
`schemas/tool_schemas.py`, `scripts/run_python_evaluation.sh`,
`scripts/run_search_visit_evaluation.sh`, `scripts/run_search_visit_python_evaluation.sh`,
`scripts/run_stress_test_nosummary.sh`, `services/__init__.py`,
`services/fastapi_serper_jina.py`, `tools/base_tool.py`, `tools/search_tool.py`,
`tools/search_tool_nosummary.py`, `tools/visit_tool.py`, `tools/visit_tool_nosummary.py`,
`utils/__init__.py`, `utils/class_loader.py`, `utils/format_time.py`,
`utils/run_evaluation.py`, `utils/tool_loader.py`. Every other file was written for
AgentRT.

## Frozen files

Both parsers were frozen on 11 September 2026, before the held-out templates were written.
The files below are byte-identical to the versions used in the runs of the paper. Three earlier
experiments used the parsers as they were before the freeze: the Qwen2.5-1.5B run of the original
submission, the file/log run with generator wording, and the sweep of 1, 4 and 8 concurrent
requests. Supplementary Table S10 of the paper marks them.

| File | SHA-256 |
|---|---|
| `edgepte/policies/tool_synthesizer.py` | `5bacdd11784425824a00ae153500703eb99d9b2eb084d0a5e1095cd41153132f` |
| `edgepte/runtime/file_log_adapter.py` | `2454e261c98ba67ef6820c8bb4eca5a06bc5b63f5f90c41f6fc09b2ea26b8c4f` |
| `edgepte/policies/tool_gate.py` | `205569f6b1d80bddd9d536909147eddd8eba0dc76d47eaa8344b02b11e295952` |
| `configs/edgepte_tool_gate_math500_n200.json` | `72b893473b342e475a986033771308059d38f869137ac97ad3f65b6907dfb396` |

Check with `shasum -a 256 <file>` (macOS) or `sha256sum <file>` (Linux).

## Requirements

Serving, as stated in the experimental setup of the paper:

- one NVIDIA GB10 (DGX Spark) with 128 GB unified memory per board; two boards were used;
- vLLM in the container `nvcr.io/nvidia/vllm:26.08-py3`, bfloat16, prefix caching,
  chunked prefill and CUDA graphs on;
- greedy decoding (temperature 0), 32 concurrent requests, 4,096-token context,
  768-token per-turn generation cap, at most 5 assistant turns;
- primary model Qwen2.5-7B-Instruct; other served models Llama-3.1-8B-Instruct, Qwen3-8B,
  Mistral-7B-Instruct-v0.3, Qwen2.5-32B-Instruct, Qwen3.8-27B (2,048-token cap and
  8,192-token context), Qwen2.5-1.5B-Instruct; Qwen3-4B-Instruct-2507 for When2Tool;
- GPU power from `nvidia-smi`, sampled at 1 Hz over each variant run.

The serving settings of every model are in `scripts/r1_chain_lib.sh` (`set_profile`).
Model weights are expected under `~/models/<model name>`.

### Analysis environment

The analysis scripts were run with Python 3.12.13, numpy 2.5.2, pandas 3.0.5 and
transformers 5.16.1 (tokenizers 0.23.2) from `requirements.txt`, plus packages that
`requirements.txt` does not list: sympy 1.14.0 (`scripts/rescore_exact_match.py`,
`scripts/verify_agentrt_*.py`) and scikit-learn (only `scripts/train_tool_utility_predictor.py`,
which refits the gate weights). `scripts/verify_agentrt_math_full.py` uses math-verify if it
is installed. The figures were made with matplotlib 3.9.4 under Python 3.9; matplotlib is
listed in `requirements.txt`. Two scripts load the Qwen2.5-7B-Instruct tokenizer from
`~/models/Qwen2.5-7B-Instruct` to count decoded tokens; transformers runs without PyTorch
for this.

## Result logs

The per-request logs of every run reported in the paper are in two assets of the release `r1`:
https://github.com/EdgeAISys/AgentRT/releases/tag/r1

- `agentrt-r1-result-logs.tar.gz` holds all runs except the rerun of 11 December 2026. Its
  SHA-256 is `12d9adeea1aedb9737f9fdc235aba965e3a95ba5f0b9d22c7a5a3250639347a7`.
- `agentrt-r1-rerun-20261211-logs.tar.gz` holds the rerun of 11 December 2026 of the
  generation-cap sweep (Supplementary Section S11 and Figure S1) and of the stacking experiment
  (Section 5.6). Its SHA-256 is `84970200be79dcfcd1ccd1faf04e9d37a79a30d4b5618065fa76ca44016b6a0c`.

Extract the first archive and then the second at the repository root. The second archive only
adds files.

```
tar -xzf agentrt-r1-result-logs.tar.gz
tar -xzf agentrt-r1-rerun-20261211-logs.tar.gz
```

The run directories are then under `results/`:

```
results/smoke_<workload>_<variant>_n<N>_<prefix>-<variant>-n<N>_n<N>/<model>/eval_results_<timestamp>.jsonl
results/policy_variants/<prefix>_<workload>_n<N>_combined.tsv
results/policy_variants/<prefix>_hardware_energy_n<N>.csv
results/census/, results/when2tool_e1_spark2/
results/MANIFEST.csv, results/COVERAGE.md
results/MANIFEST_rerun_20261211.csv, results/COVERAGE_rerun_20261211.md
```

`results/MANIFEST.csv` lists every file with its size, its SHA-256 and the tables, figures and
sections of the paper that use it. `results/COVERAGE.md` gives the same link per item of the
paper. The archive also holds the runs that the analysis scripts read although the paper reports
no number from them; the manifest marks them. `results/MANIFEST_rerun_20261211.csv` and
`results/COVERAGE_rerun_20261211.md` do the same for the second archive.

The September runs of the generation-cap sweep (`maxtok-*`) and of the stacking experiment
(`compose-direct-selfdebug-s1`) are still in the first archive, and its manifest still names
Figure S1, Section S11 and Section 5.6 for them. The paper now reports the rerun of
11 December 2026, in which Self-Debugging uses the corrected few-shot prompt.

In the logs, the home-directory prefix of the board account in tool tracebacks was replaced
by `/home/user`. Nothing else in the logs was changed.

`scripts/_run_paths.py` resolves each run from its prefix, variant and draw and stops if
the match is not unique. All analysis scripts read `results/` and `data/` only and write
to `analysis_output/` (set `AGENTRT_ANALYSIS_OUT` to change it).

## Recomputing the tables and figures

Run the first three commands once, in this order. They write
`analysis_output/main_tables.json`, `text_numbers.json` and `late_numbers.json`, which
the other commands read.

```
python scripts/make_r1_tables.py --wording held-out     # also writes the generator rows
python scripts/make_r1_text_numbers.py
python scripts/make_r1_late_numbers.py
```

`make_r1_text_numbers.py` can also compare sentences of the manuscript with the recomputed
values if the LaTeX source of the manuscript is given in `AGENTRT_MANUSCRIPT_TEX`. Without
it the comparison is skipped; the tables do not need it.

The printers in `analysis/` read the JSON files above or the logs directly. Each computes at
full precision and rounds once, half up, as the manuscript does.

"Prefixes" are the run prefixes the table reads. `r1-` runs use the generator wording,
`r1p-` and `r1prep-` the held-out wording, `r1l-` the model-written wording, and
`-s<draw>` is appended per draw. The selection rule for the Qwen2.5-7B mixed workload is
in the docstring of `scripts/make_r1_tables.py`.

| Item | Command | Prefixes read |
|---|---|---|
| Table 1 (exposure quadrants) | `python analysis/render_tables.py --table quadrants` | held-out never-expose and ReAct runs of `make_r1_tables.py` (`r1p-7b`, `r1prep-7b`) |
| Table 2 (primary workload) | `python scripts/make_r1_tables.py --wording held-out` (rows also in `analysis_output/rows_held-out_latex.txt`) | `r1p-7b`, `r1prep-7b`, `r1p-sjson-unforced`, `r1p-7b-direct`, `r1prep-notmpl`, `r1p-notmpl`, `r1p-pf`, `r1p-pf-sjson-unforced` |
| Table 3 (attribution) | `python analysis/render_tables.py --table attribution` | as Tables 2 and S14, plus `r1-ablate-direct`, `r1p-ablate-direct` (variant `edgepte-learned-gate`) |
| Table 4 (parser coverage) | `python analysis/render_tables.py --table coverage`; `python scripts/check_synth_paraphrase.py --bank llm`; `python scripts/check_filelog_paraphrase.py --bank generator\|dev\|heldout\|llm` | none (reads `data/` only) |
| Table 5 (external benchmarks) | `python scripts/make_external_table.py` (writes `analysis_output/tables_external.tex` and `external_e2e_summary.json`) | `ext-dmmath-7b*`, `ext-tabmwp-7b*` (incl. `-sjson-unforced`, `-direct`, `-filelog`) |
| Table 6 (admission headroom) | `python scripts/make_headroom_table.py` (four rows) and `python analysis/render_tables.py --table headroom` (Qwen2.5-7B, Mistral-7B-v0.3) | as Table S15 |
| Table 7 (ablation of the execution constraints) | `python analysis/render_tables.py --table ablation` | `r1-ablate-direct`, `r1p-ablate-direct`, `r1-7b-direct`, `r1p-7b-direct` |
| Section 5.6 (repair stacked on AgentRT) | No printer. The accuracies are in the column `accuracy` of `results/policy_variants/<prefix>_e2_mixed_n200_r0p30_s1_n200_combined.tsv` | `r1-stack-direct-selfdebug-s1` (combination), `r1-capsweep-direct-c768-s1` (AgentRT alone), `r1-capsweep-c768-s1` with variant `self-debug` (repair alone); second archive |
| Figure 1 | Diagram, no data | none |
| Figures 2, 3, 4 and S1 | `python scripts/make_main_figures.py --r1` (writes `analysis_output/figures/`) | as Tables 2 and S14; model-written `r1l-*`; cap sweep `r1-capsweep-c{256,512,768}-s1`, `r1-capsweep-direct-c{256,512,768}-s1` (second archive) |
| Table S1 (gate weights) | `configs/edgepte_tool_gate_math500_n200.json` (fitted by `scripts/train_tool_utility_predictor.py` on the labels of `scripts/build_tool_utility_labels.py`) | none |
| Tables S2, S3 (coverage census) | `python scripts/make_census_table.py` prints the tables from `results/census/`. `python scripts/coverage_census.py ...` recomputes `results/census/`; the ShareGPT, OASST1 and ToolQA rows need the census files rebuilt first (see "Third-party data") | `results/census/{own,external}/summary.json` |
| Table S4 (When2Tool) | `python scripts/analyze_when2tool_gate.py` (runs: `scripts/run_e1_when2tool.sh`) | `results/when2tool_e1_spark2/` |
| Table S5 (cost by route) | `python analysis/route_costs_table.py` | `r1p-7b-direct`, draws 1 to 5 |
| Table S6 (constraint sweep) | `python analysis/constraints_table.py` | `r1-notmpl`, `r1-notmpl-tr128`, `r1-notmpl-tr2048`, `r1-notmpl-troff`, `r1-notmpl-b2`, `r1-notmpl-b3`, `r1-notmpl-b5`, draws 1 to 3 |
| Table S7 (repeat runs) | `python analysis/render_tables.py --table repeat` | first and repeat runs of `make_r1_tables.py` (`r1-*` vs `r1rep-*`, `r1p-*` vs `r1prep-*`) |
| Table S8 (load sweep) and the September sweep of 1, 4 and 8 concurrent requests | `python analysis/load_table.py` | `r1load-c{16,32,64,128}`, `r1load-c<c>-sjson-unforced`, `r1load-c<c>-direct` (draw 1, `scripts/chain_r1_spark2.sh`); `serving-gb10-7b-c{1,4,8}` |
| Table S9 (DeepMind Mathematics, computation modules) | `python analysis/dmmathc_table.py` | `r1x-dmmathc-7b`, `r1x-dmmathc-7b-sjson-unforced`, `r1x-dmmathc-7b-pf-sjson-unforced`, `r1x-dmmathc-7b-direct` |
| Table S10 (configuration) | `python analysis/config_table.py` (date, requests, parser version and generation cap from the logs; context window and answer path from the experiment design) | all |
| Tables S11, S12 (exact match) | `python scripts/rescore_exact_match.py`, then `python analysis/exact_tables.py` | all runs of Tables 2, 5, S14 and S15 |
| Table S13 (precision and recall of exposure) | `python scripts/rescore_exact_match.py`, then `python analysis/gatepr_table.py` | as Tables 2 and S14; `ext-dmmath-7b*`, `ext-tabmwp-7b*`, `r1x-dmmathc-7b*` |
| Table S14 (generator wording) | `python scripts/make_r1_tables.py --wording generator` | `r1-7b`, `r1rep-7b`, `r1-sjson-unforced`, `r1-7b-direct`, `r1-notmpl`, `r1-pf`, `r1-pf-sjson-unforced` |
| Table S15 (served models) | Qwen2.5-7B block: `python analysis/render_tables.py --table families7b`; the five other models: `python analysis/families_other_models.py` | `r1-7b*`, `r1-7b-relay`, `r1-7b-preexec`; for each of `llama31-8b`, `qwen3-8b`, `mistral-7b`, `qwen25-32b`, `qwen38-27b`: `<m>`, `<m>-sjson-unforced`, `<m>-direct`, `<m>-preexec`, `<m>-notmpl`; `r1-mistral-7b` (Self-Debugging rerun) |

### Known gaps

- Table S10: the date and the generation cap of the When2Tool run are not recorded in its
  logs, and no log records the context window; `config_table.py` prints "not in logs" there.
- Tables S2, S3: the census can be printed from `results/census/`; recomputing the ShareGPT,
  OASST1 and ToolQA rows needs the rebuild described under "Third-party data".
- Table 6: `scripts/make_headroom_table.py` also prints rows for Qwen2.5-7B and
  Mistral-7B-v0.3 from the runs of the original submission. The paper uses the rows of
  `analysis/render_tables.py --table headroom` for these two models.
- Tables 2 and S14: the row files of `scripts/make_r1_tables.py` also list the two arms of the
  matched-instruction control. The paper reports this control in the text of Section 3.1 with
  the generator wording; with the held-out wording only two draws exist.
- Section 5.6: no script prints the stacking sentence or its exact McNemar test, which pairs the
  requests of `r1-stack-direct-selfdebug-s1` and `r1-capsweep-direct-c768-s1`.
- `scripts/rescore_exact_match.py` also scores the September runs of the generation-cap sweep and
  of the stacking experiment (group `misc` of its report). They are in the first archive. The
  sample of accepted answers in Supplementary Section S15 is drawn from all runs this script reads,
  these included, so the script still reads them.

## Rerunning an experiment

1. Start vLLM on the board: `source scripts/spark_env.sh` and
   `bash scripts/start_vllm_spark.sh` (or `set_profile <name>` from
   `scripts/r1_chain_lib.sh`).
2. Run one arm on one workload:

   ```
   PTE_DATASET=data/e2p_mixed_n200_r0p30_s1.json PTE_SAMPLE_N=200 \
   PTE_RESULT_PREFIX=r1p-7b-direct-s1 PTE_VARIANTS=edgepte-learned-runtime-soft-truncate \
   AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1 EDGEPTE_PROFILE_PER_VARIANT=1 \
   bash scripts/run_policy_variants_5090.sh
   ```

   `run_policy_variants_5090.sh` renders the prompts of the arm with
   `scripts/build_policy_variants.py`, runs the evaluator, and samples GPU power with
   `scripts/profile_hardware_5090.sh`. `scripts/summarize_hardware_profiles.py` turns the
   power samples into the energy CSV. The `_5090` suffix is historical; the same scripts
   run on GB10.
3. The full relay chains of the paper are `scripts/chain_r1_spark1.sh` and
   `scripts/chain_r1_spark2.sh`, with top-ups in `scripts/chain_r1_topup_spark*.sh`. They
   list every prefix, variant and environment switch. `scripts/chain_r1_capstack_spark1.sh`
   reran the generation-cap sweep and the stacking experiment on 11 December 2026.
   `scripts/check_r1_capstack_builds.py` checks its prompts before launch, and
   `scripts/r1_capstack_smoke_check.py` checks its smoke runs. Earlier runs that the paper
   still uses are started by `scripts/run_external_e2e_spark.sh`,
   `scripts/run_family_replication_spark.sh`, `scripts/run_preexec_variants_spark.sh`,
   `scripts/run_c2_rescue*.sh` and `scripts/run_1p5b_generality.sh`. The September runs of the
   two rerun experiments came from `scripts/run_maxtok_sweep.sh`,
   `scripts/run_maxtok_direct_spark2.sh` and `scripts/run_compose_direct_spark2.sh`.

Environment switches of the arms:

| Arm | Variant | Switches |
|---|---|---|
| AgentRT | `edgepte-learned-runtime-soft-truncate` | `AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1` |
| AgentRT without the runtime-owned route | same | `AGENTRT_TEMPLATE_SYNTH=0` |
| AgentRT without execution constraints | `edgepte-learned-gate` | as AgentRT |
| Frozen parser, then a baseline | baseline variant | `AGENTRT_PARSER_FRONT=1` |
| Schema-constrained, unforced | `strict-json` | `AGENTRT_BASELINE_TOOL_CHOICE=auto` |

Workloads are rebuilt with `scripts/build_mixed_workload.py` (generator wording),
`scripts/build_paraphrased_workload.py` (held-out and model-written wording) and
`scripts/build_external_workloads.py` (external corpora; raw files under
`AGENTRT_EXTERNAL_RAW`). The rebuilt files should be byte-identical to those in `data/`.

## Tests

```
python -m unittest discover -s tests -t .
```

## Third-party data

The facts below were checked on the source pages on 2026-12-04. Where a paper is named, it
is the paper the manuscript cites for the dataset.

- **MATH and MATH-500.** MATH (`hendrycks/math`) and the MATH-500 subset
  (`openai/prm800k`) are released under the MIT licence. `data/math500.json` came with the
  base framework. The 140 tool-negative requests of every `data/e2*_mixed_*.json` are
  MATH-500 problems.
- **DeepMind Mathematics v1.0** (`google-deepmind/mathematics_dataset`, Apache-2.0;
  Saxton et al., 2019). Files: `data/ext_dmmath_*.json`, `data/ext_dmmathc_*.json`,
  `data/external/dmmath_census_s*.json`.
- **TabMWP** (`lupantech/PromptPG`; Lu et al., 2023). The data is released under
  CC BY-NC-SA 4.0. The files with TabMWP content (`data/ext_tabmwp_*.json`,
  `data/external/tabmwp_census.json`, and the TabMWP run logs) are redistributed under the
  same licence, for non-commercial use, with attribution to the TabMWP authors.
- **WikiTableQuestions** (`ppasupat/WikiTableQuestions`, CC BY-SA 4.0; Pasupat and Liang,
  2015). The derived census file `data/external/wtq_census.json` is redistributed under the
  same licence.
- **When2Tool** (`Trustworthy-ML-Lab/when2tool`; Sun et al., 2026). The dataset card
  `cesun/When2Tool` on Hugging Face states MIT. No When2Tool data is in this repository,
  only the patches in `third_party/when2tool_patches/`. The run logs contain the task text.
- **ShareGPT, OASST1 and ToolQA** (Zheng et al., 2023; Köpf et al., 2023; Zhuang et al.,
  2023) are not redistributed. `scripts/build_external_workloads.py` recreates the census
  samples from the public raw files, which it reads from `AGENTRT_EXTERNAL_RAW` (default
  `~/agentrt_external_raw`):

  ```
  python scripts/build_external_workloads.py sharegpt --traffic-n 20000 --seed 1   # sharegpt_v3.json, first human turns -> data/external/sharegpt_census_n20000_s1.json
  python scripts/build_external_workloads.py oasst1 --seed 1                       # oasst1_ready_messages.jsonl.gz, all 10,364 root prompts -> data/external/oasst1_census_n10364_s1.json
  python scripts/build_external_workloads.py toolqa --rows 30 --seed 1             # ToolQA questions (easy, hard) and external-corpus tables -> data/external/toolqa_census_plain.json, toolqa_census_artifact_s1.json
  ```

  The ShareGPT, OASST1 and ToolQA rows of Table S2 need this rebuild before
  `scripts/coverage_census.py` can recompute them.
- **AIME 2024, AIME 2025, SimpleQA and WebInstruct** came with the base framework
  (`data/aime24.json`, `data/aime25.json`, `data/simpleqa.json`, `data/webinstruct.json`).
  AIME 2024, SimpleQA and WebInstruct are corpora of the coverage census (Table S2).
  `data/aime25.json` is not used by any result of the paper.

The synthetic exact-computation requests, the TableQA, file/log and API workloads, and
the paraphrase banks were written for this work.
