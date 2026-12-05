# NOTICE

## 1. Files written for AgentRT

Copyright (c) 2026 The AgentRT authors. These files are released under the MIT licence in
`LICENSE`. They are all files of this repository that sections 2 to 4 do not name.

## 2. Base framework

This repository is a fork of https://github.com/sqs-ustc/tool-reasoning-framework-PTE at
commit 355ebc9. That repository holds the code of Su et al. (ACL 2026) and has no licence
file. `UPSTREAM_FILES.txt` lists its 47 paths.

- 42 files are byte-identical to that commit. They remain the work of the upstream authors.
  The `LICENSE` of this repository does not apply to them.
- Four files were changed for AgentRT: `evaluator/base_evaluator.py`,
  `reward/reward_calculator.py`, `tools/__init__.py` and `tools/python_tool.py`. The
  `LICENSE` applies to the changes only.
- `README.md` was replaced. No text of the upstream README is kept.

## 3. Third-party data

Files with content of a public dataset keep the licence of that dataset. The README section
"Third-party data" names the files.

| Dataset | Licence | Files |
|---|---|---|
| MATH, MATH-500 | MIT | `data/math500.json`, the 140 tool-negative requests of each `data/e2*_mixed_*.json` |
| DeepMind Mathematics v1.0 | Apache-2.0 | `data/ext_dmmath_*.json`, `data/ext_dmmathc_*.json`, `data/external/dmmath_census_s*.json` |
| TabMWP | CC BY-NC-SA 4.0 | `data/ext_tabmwp_*.json`, `data/external/tabmwp_census.json`, the TabMWP run logs |
| WikiTableQuestions | CC BY-SA 4.0 | `data/external/wtq_census.json` |

`data/aime24.json`, `data/aime25.json`, `data/simpleqa.json` and `data/webinstruct.json` came
with the base framework and fall under section 2. ShareGPT, OASST1 and ToolQA are not
redistributed.

## 4. When2Tool patches

`third_party/when2tool_patches/` holds patches for the When2Tool code and data
(https://github.com/Trustworthy-ML-Lab/when2tool). The dataset card `cesun/When2Tool` on
Hugging Face states MIT. No When2Tool data is in this repository. The result logs contain the
task text of the When2Tool runs.

## 5. Result logs

The log archive is an asset of the release `r1` of this repository. The logs of runs on
TabMWP contain TabMWP content and are under CC BY-NC-SA 4.0. The other logs are released
under the terms of section 1, except for the dataset content quoted in them, which keeps the
licence of its dataset.
