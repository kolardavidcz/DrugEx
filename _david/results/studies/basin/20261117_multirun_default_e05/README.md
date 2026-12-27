> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261117_multirun_default_e05` — Incomplete Early Pilot (Superseded)

**Status:** **Incomplete pilot — superseded by [`../20261117_metastudy_default_e05/AGENTS.md`](../20261117_metastudy_default_e05/AGENTS.md). Do not cite.**

## Why
Small pilot run of [`_david/code/micro_studies/basin/study.py`](../../../code/micro_studies/basin/study.py) prior to launching the sharded `2,900`-molecule metastudy.

## What (Setup & Provenance)
- [`membership.tsv`](membership.tsv) drew `128` unique molecules (`8/run × 13` `default, ε=0.05` RL runs + `24` `Prior`).
- [`eval_opt.tsv.gz`](eval_opt.tsv.gz) evaluated only `32` unique molecules (`128` rows = `32 × 4` `(C, K)` cells: `24` `Prior` + `8` from one `RL-m1` run). No `unopt` evaluation, joined table, or plot was produced.

## Results
From `eval_opt.tsv.gz` joined with `membership.tsv` at `C=20, K=4` (`opt` only):
- `Prior` (`n=24`): `collapse_ratio_025 = 0.0375`, `collapse_ratio_050 = 0.0669`, `rocs_combo_max = 0.7028`, `best_rocs_delta_e = 1.857 kcal/mol`.
- `RL-m1` (`n=8`, single run): `collapse_ratio_025 = 0.2082`, `collapse_ratio_050 = 0.3553`, `rocs_combo_max = 1.4823`, `best_rocs_delta_e = 3.928 kcal/mol`.

## Caveats & Limits
- Missing `75%` of sampled molecules (`96/128`), `RL-m0` arm, and the `unopt` baseline. Use `20261117_metastudy_default_e05` instead.

## Files
- [`membership.tsv`](membership.tsv) (`128` rows), [`unique_molecules.txt`](unique_molecules.txt), [`reference_opt_K4.sdf`](reference_opt_K4.sdf) (`4` confs), [`eval_opt.tsv.gz`](eval_opt.tsv.gz) (`128` rows).
