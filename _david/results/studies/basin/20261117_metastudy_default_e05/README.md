> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261117_metastudy_default_e05` — Multi-Run Basin Collapse & Exploitation Bias

**Status:** Complete **primary / authoritative** basin study. Supersedes [`../20261117_multirun_default_e05/AGENTS.md`](../20261117_multirun_default_e05/AGENTS.md).

## Why
Test whether `MMFF94s` conformer collapse, strain relief, and `opt` vs `unopt` scoring bias generalize across schemes (`PRCD`, `WS`), training minimization (`m0` vs `m1`), `±QED`, and `(C, K)` grid cells.

## What (Setup & Provenance)
- **Generator:** [`_david/code/micro_studies/basin/study.py`](../../../code/micro_studies/basin/study.py) (slice-once `C=30` pool, `K=4` diversity references [`reference_opt_K4.sdf`](reference_opt_K4.sdf) / [`reference_unopt_K4.sdf`](reference_unopt_K4.sdf)).
- **Cohort (`2,900` unique Murcko-capped molecules):** `200` molecules per run across `13` completed `color_ff=default, ε=0.05, w=0.5` RL runs + `300` `Prior` (`membership.tsv`); `11,580` paired evaluation rows across `C∈{20,30} × K∈{1,4}` (`Prior` pairs `295`, `RL-m0` `800`, `RL-m1` `1,800` per cell).

## Results
Verified from [`joined_multi_run.tsv.gz`](joined_multi_run.tsv.gz) and [`run_summary.tsv`](run_summary.tsv):

| `C` | `K` | Regime (`n`) | `collapse_025_opt` | `collapse_050_opt` | `collapse_025_unopt` | `rocs_opt` | `rocs_unopt` | Med `Δ` (`opt-unopt`) | `best_de_opt` | `best_de_unopt` |
| :-: | :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20` | `1` | `Prior` (`295`) | `0.0500` | `0.1375` | `0.0000` | `0.6421` | `0.6554` | `-0.0082` | `1.845` | `13.073` |
| `20` | `1` | `RL-m0` (`800`) | `0.1863` | `0.3250` | `0.0000` | `0.8140` | `0.8451` | `-0.0239` | `1.592` | `12.381` |
| `20` | `1` | `RL-m1` (`1,800`) | `0.1375` | `0.2721` | `0.0000` | `0.7917` | `0.8058` | `-0.0057` | `2.016` | `12.997` |
| `20` | `4` | `Prior` (`295`) | `0.0500` | `0.1375` | `0.0000` | `0.6932` | `0.7032` | **`-0.0090`** (`p=1.29e-5`) | `2.116` | `14.034` |
| `20` | `4` | `RL-m0` (`800`) | `0.1863` | `0.3250` | `0.0000` | `0.8635` | `0.8811` | **`-0.0261`** (`p=5.89e-37`) | `2.109` | `10.557` |
| `20` | `4` | `RL-m1` (`1,800`) | `0.1375` | `0.2721` | `0.0000` | `0.8431` | `0.8510` | **`+0.0007`** (`p=0.618`, null) | `2.221` | `12.429` |
| `30` | `4` | `Prior` / `RL-m0` / `RL-m1` | `0.066` / `0.203` / `0.151` | `0.167` / `0.349` / `0.296` | `0.000` | `0.697` / `0.866` / `0.844` | `0.705` / `0.884` / `0.854` | `-0.009` / `-0.026` / `-0.0001` | `2.10` / `2.15` / `2.28` | `14.22` / `10.89` / `13.11` |

- **By reward scheme (`run_summary.tsv` at `C=20, K=4`):** `PRCD` runs collapse `13.75%–26.32%` at `0.25 Å`, whereas low-pressure `WS` runs collapse `8.22%–12.92%` (`Prior = 5.00%`).
- **Key physical asymmetry:** `RL-m0` (unopt-trained) policies systematically lose ROCS score under `MMFF94s` relaxation (`-0.0261`, `p=5.89e-37`), whereas `RL-m1` (opt-trained) policies hold up cleanly (`+0.0007`, `p=0.618`). Winning unopt poses sit `10.56–14.03 kcal/mol` above `E_min`, vs `2.11–2.22 kcal/mol` after relaxation.
- **`K` vs `C`:** Increasing `K` `1→4` adds `~+0.05` `rocs_combo_max`; increasing `C` `20→30` adds only `0.001–0.004` (`+1.3–1.7 pp` more collapse).

## Caveats & Limits
- Covers only `color_ff=default, ε=0.05, w=0.5` runs (pre-`fdef, ε=0.10` flagship config).
- High `collapse_ratio` motivates testing post-`MMFF94s` RMSD deduplication, but wall-time speedup and score-drift bounds remain to be measured ([`_david/DIAGNOSTIC_NOTES.md`](../../../DIAGNOSTIC_NOTES.md) Item 1A).

## Files
| File | Contents |
| :--- | :--- |
| [`joined_multi_run.tsv.gz`](joined_multi_run.tsv.gz) | `11,580 × 48` paired `opt` + `unopt` table across all `(C, K)` cells |
| [`run_summary.tsv`](run_summary.tsv) | `56` rows (`14` sources × `4` `(C, K)` cells) |
| [`membership.tsv`](membership.tsv), [`unique_molecules.txt`](unique_molecules.txt) | `2,900` sampled molecules & run/regime metadata |
| [`reference_opt_K4.sdf`](reference_opt_K4.sdf), [`reference_unopt_K4.sdf`](reference_unopt_K4.sdf) | `4`-conformer diversity-selected EGCG banks |
| `eval_{opt,unopt}_shard{0..7}.tsv.gz` | `8` evaluation shards per arm |
| [`multi_run_basin_study.png`](multi_run_basin_study.png) | Summary multi-run figure |
