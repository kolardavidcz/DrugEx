> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261117_basin_collapse` — Paired `K=1` Conformer Collapse & Intra-Basin ROCS Spread

**Status:** Complete initial paired study (`K=1` reference). For multi-run `K=4` generalization, see [`../20261117_metastudy_default_e05/AGENTS.md`](../20261117_metastudy_default_e05/AGENTS.md).

## Why
First paired test quantifying whether `MMFF94s (D=78.4)` minimization collapses pre-pruned ETKDGv3 conformers into duplicate local minima, and how tightly ROCS scores cluster within each collapsed basin (`rocs_combo_spread`).

## What (Setup & Provenance)
- **Cohort:** `80` input -> `79` paired molecules (`39` `prior`, `40` `rl_desired`) in [`paired_molecules.tsv`](paired_molecules.tsv).
- **Evaluators:** `opt` (`MMFF94s`, `ε=78.4`) vs `unopt` (raw `ETKDGv3`), each scored against a `1`-conformer (`K=1`) EGCG bank (`opt/reference.sdf`, `unopt/reference.sdf`).
- **Basin definition:** Energy-sorted closest-leader clustering on symmetry-corrected heavy-atom RMSD at `τ ∈ {0.10, 0.25, 0.50} Å` (`opt/conformer_basins.tsv.gz`: `2,642` basins; `unopt/conformer_basins.tsv.gz`: `3,216` basins).

## Results
Verified directly from [`summary_stats.json`](summary_stats.json):

| Scope (`n`) | Metric | `unopt` median [IQR] | `opt` median [IQR] | Paired `Δ` (`opt - unopt`) | Wilcoxon `p` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Overall (`79`) | `collapse_ratio_025` | `0.0000` [0.000–0.000] | `0.1286` [0.013–0.244] | `+0.1286` | `1.11e-11` |
| Overall (`79`) | `collapse_ratio_050` | `0.0000` [0.000–0.000] | `0.2069` [0.065–0.368] | `+0.2069` | `7.63e-13` |
| Overall (`79`) | `energy_min` (kcal/mol) | `110.695` | `74.585` | `-36.049` | `1.15e-14` |
| Overall (`79`) | `energy_span` (kcal/mol) | `46.051` | `7.470` | `-38.388` | `1.15e-14` |
| Overall (`79`) | `best_rocs_delta_e` | `6.910` | `0.909` | `-6.198` | `6.33e-10` |
| Overall (`79`) | `basin_entropy` | `1.0000` | `0.9299` | `-0.0611` | `1.11e-11` |
| Overall (`79`) | `rmsd_median` (Å) | `1.6443` | `1.7559` | `+0.0902` | `6.48e-08` |
| `prior` (`39`) | `collapse_ratio_025` / `050` | `0.000` / `0.000` | `0.0500` / `0.1000` | `+0.050` / `+0.100` | `1.81e-5` / `3.78e-6` |
| `prior` (`39`) | `rocs_combo_max` | `0.6647` | `0.6476` | `-0.0198` | `7.94e-04` |
| `rl_desired` (`40`) | `collapse_ratio_025` / `050` | `0.000` / `0.000` | `0.1909` / `0.2858` | `+0.191` / `+0.286` | `1.14e-7` / `3.57e-8` |
| `rl_desired` (`40`) | `rocs_combo_max` | `0.9313` | `0.9446` | `+0.0207` | `1.05e-03` |

- **Intra-basin ROCS spread (`opt`, `2,642` total basins):** `407` basins (`15.4%`) have `count > 1` (max `9`); within collapsed basins, median ROCS spread is **`0.00034`**, `p95 = 0.01215` (`unopt`: `0` collapsed basins across `3,216`).

## Caveats & Limits
- Small single-source sample (`n=79`) evaluated against a **`K=1`** reference bank rather than the flagship `K=4` bank.
- Collapse does not automatically justify post-`MMFF94s` pruning without timing `GetBestRMS` overhead vs saved `rdShapeAlign` calls ([`_david/DIAGNOSTIC_NOTES.md`](../../../DIAGNOSTIC_NOTES.md) Item 1A).

## Files
| File / Dir | Contents |
| :--- | :--- |
| [`summary_stats.json`](summary_stats.json) | Complete overall, per-arm, and intra-basin spread statistics |
| [`paired_molecules.tsv`](paired_molecules.tsv) | `79 × 38` paired opt/unopt molecule metrics |
| [`basin_collapse_comparison.png`](basin_collapse_comparison.png) | Comparison figure across collapse ratio, strain, and ROCS |
| `opt/`, `unopt/` | `reference.sdf` (`1` conf), `conformer_basins.tsv.gz` (`2,642` / `3,216` rows), `molecule_basins_summary.tsv.gz` (`217` rows each) |
