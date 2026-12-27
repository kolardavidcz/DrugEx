> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261116_egcg_vs_prior1000` — EGCG Query vs 1,000 Prior Candidates (`Rule A`)

**Status:** Complete companion run to `20261116_0312_prior1000_cross` (**Rule A**, `color_ff=default`).

## Why
Quantify EGCG's own 3D background distribution, `p85` threshold, method agreement, and 2D-vs-3D correlation against the exact `1,000`-molecule prior cohort across `(method, K, C)`.

## What (Setup & Provenance)
- **Target & cohort:** EGCG reference (`14` embedded/parameterized poses; `MMFF94s_e78.4` lowest energy `90.721 kcal/mol`, max bank `6` at `K=8`; `UFF` `54.222`, max `7`; `ETKDG` max `8`) scored against the `1,000` prior candidates + EGCG self (`1,001` rows in [`egcg_default_cell_pairs.tsv`](egcg_default_cell_pairs.tsv); `color_ff=default`, `w=0.5`, Rule A).

## Results
Verified from [`egcg_summary.json`](egcg_summary.json), [`egcg_self_recovery.tsv`](egcg_self_recovery.tsv), [`egcg_cross_grid_summary.tsv`](egcg_cross_grid_summary.tsv), and [`egcg_default_cell_pairs.tsv`](egcg_default_cell_pairs.tsv) at `K=4, C=20`:

| Method | EGCG self-recovery (combo) | `all_cross` med (`n=1,000`) | `p85` (`ge_p85` med) | `p95` (`ge_p95` med) | `ge_p85` Shape / Colour med |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ETKDG` | `0.9940` (`1.9880`) | `0.7086` | `0.7884` (`0.8252`) | `0.8358` (`0.8597`) | `0.7131` / `0.1180` |
| `MMFF94s_e78.4` | `0.9996` (`1.9993`) | `0.6945` | `0.7736` (`0.8047`) | `0.8158` (`0.8445`) | `0.6884` / `0.1196` |
| `UFF` | `0.9999` (`1.9999`) | `0.7043` | `0.7750` (`0.8098`) | `0.8285` (`0.8564`) | `0.6987` / `0.1159` |

- **Cross-method rank agreement (`n=1,000` non-self):** `ETKDG vs MMFF94s` `ρ = 0.8833` (`MAD = 0.0289`), `MMFF94s vs UFF` `ρ = 0.8689` (`MAD = 0.0275`), `ETKDG vs UFF` `ρ = 0.8604` (`MAD = 0.0289`).
- **2D ECFP4 vs 3D `MMFF94s_e78.4` Combo (`n=1,000`):** Spearman `ρ = 0.0864` — EGCG's 3D prior ranks are virtually orthogonal to 2D ECFP4 similarity.

## Caveats & Limits
- Uses `color_ff=default` (not flagship `fdef`) and **Rule A** bank, with a single EGCG reference seed. The `p85` thresholds here (`0.7736` MMFF94s) apply to this `default` `N=1,000` sample, not the `5,000`-molecule RL `prior_calibration`.

## Files
[`egcg_summary.json`](egcg_summary.json), [`egcg_self_recovery.tsv`](egcg_self_recovery.tsv) (`48` rows), [`egcg_cross_grid_summary.tsv`](egcg_cross_grid_summary.tsv), [`egcg_default_cell_pairs.tsv`](egcg_default_cell_pairs.tsv) (`1,001` rows), `egcg_pair_scores.npz`.
