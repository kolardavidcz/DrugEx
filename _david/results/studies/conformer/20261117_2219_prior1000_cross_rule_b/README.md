> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261117_2219_prior1000_cross_rule_b` — Primary `50×1,000` Cross-Study (`Rule B`)

**Status:** Complete **primary** multi-molecule cross-study (**Rule B**, matching live [`_david/code/rl/conformers.py`](../../../code/rl/conformers.py)). Paired directly against `20261116_0312_prior1000_cross` (`Rule A`) on the identical `1,000` molecules and `50` references.

## Why
Quantify cross-molecule ROCS background, self-recovery, `(K, C)` sensitivity, flexibility scaling, 2D/3D correlation, and exact Rule A → Rule B differences under the pipeline's Rule B bank rule.

## What (Setup & Provenance)
- **Code & host:** [`cross_study.py`](../../../code/micro_studies/conformer/cross_study.py) on MetaCentrum (`44` workers, `color_ff=default`, `w=0.5`, Rule B; [`config.json`](config.json)).
- **Cohort ([`sampling_summary.json`](sampling_summary.json)):** Byte-identical `1,000` accepted prior molecules and `50` references as `20261116_0312_prior1000_cross` (`100%` overlap verified in `molecules.tsv`); `50,000` pairs (`49,950` cross + `50` self).

## Results
Verified from [`cross_grid_summary.tsv`](cross_grid_summary.tsv), [`default_cell_pairs.tsv`](default_cell_pairs.tsv), and [`timing_summary.tsv`](timing_summary.tsv) at `K=4, C=20`:

| Method | `all_cross` med (`n=49,950`) | `ge_p85` cutoff / med | `ge_p95` med | `self_50` med (ceiling %) | `self` Rigid / Interm / Flex med | Total CPU (`K=4, C=20`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ETKDG` | `0.7484` | `0.8732` / `0.9276` | `1.0060` | `1.8592` (`0%`) | `1.971` / `1.911` / `1.471` | `40,038 s` (`0.743 s/pair`) |
| `MMFF94s_e78.4` | `0.7225` | `0.8439` / `0.8978` | `0.9752` | `1.9748` (`40%`) | `2.000` / `1.999` / `1.630` | `40,857 s` (`0.738 s/pair`) |
| `UFF` | `0.7275` | `0.8467` / `0.8996` | `0.9781` | `1.9886` (`48%`) | `2.000` / `2.000` / `1.557` | `40,533 s` (`0.735 s/pair`) |

- **Pure Rule A → Rule B shift (`K=1` vs `K=4`, `C=20`):** At `K=1`, Rule A and Rule B are **identical** (`0.7109 / 0.6929 / 0.6926`). At `K=4`, Rule B lowers random cross-molecule background (`MMFF94s` `0.7389 → 0.7225`, `ge_p85 0.9104 → 0.8978`) while increasing `self_50` recovery (`MMFF94s 1.9554 → 1.9748`, ceiling `34% → 40%`; `ETKDG 1.7726 → 1.8592`).
- **Method agreement (`n=49,950` non-self):** `ETKDG vs MMFF94s` `ρ = 0.8402` (`MAD = 0.0473`), `MMFF94s vs UFF` `ρ = 0.8405` (`MAD = 0.0416`), `ETKDG vs UFF` `ρ = 0.8204` (`MAD = 0.0483`). 2D ECFP4 vs 3D Combo: `ρ = 0.1046–0.1103`.

## Caveats & Limits
- Evaluates `color_ff=default` (not flagship `fdef`). The `1,000` prior molecules here also form the `Prior_1000` subset of `20261204_0212_conforge_ablation_v1`.

## Files
[`config.json`](config.json), [`sampling_summary.json`](sampling_summary.json), [`molecules.tsv`](molecules.tsv), [`cross_grid_summary.tsv`](cross_grid_summary.tsv), [`self_recovery.tsv`](self_recovery.tsv), [`default_cell_pairs.tsv`](default_cell_pairs.tsv), [`timing_summary.tsv`](timing_summary.tsv), `pair_scores.npz`, `01_cohort_flexibility.png`..`05_2d_vs_3d_similarity.png`, `version_presentation/04_self_recovery_large_sample.png`.
