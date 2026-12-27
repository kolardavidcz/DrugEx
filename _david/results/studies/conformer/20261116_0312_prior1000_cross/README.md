> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261116_0312_prior1000_cross` — 50×1,000 Prior Cross-Study (`Rule A`)

**Status:** Complete historical baseline (**Rule A** farthest-point bank). Superseded for live pipeline comparison by [`../20261117_2219_prior1000_cross_rule_b/AGENTS.md`](../20261117_2219_prior1000_cross_rule_b/AGENTS.md), which evaluates the identical `1,000` molecules and `50` references under **Rule B**.

## Why
Move from single-molecule EGCG self-recovery to large-sample `50 × 1,000` cross-molecule ROCS distributions, self-vs-background margins, flexibility scaling, 2D-vs-3D correlation, and MetaCentrum runtime profiles.

## What (Setup & Provenance)
- **Code & host:** [`cross_study.py`](../../../code/micro_studies/conformer/cross_study.py) on MetaCentrum (`48` workers, `color_ff=default`, `w=0.5`, Rule A; [`config.json`](config.json)).
- **Cohort ([`sampling_summary.json`](sampling_summary.json)):** `1,063` prior draws → `1,000` accepted in-bounds unique molecules (`120` rigid `≤2 RotB`, `626` intermediate `3–6`, `254` flexible `≥7`), with `50` random references (`8` rigid, `28` intermediate, `14` flexible) = `50,000` pairs (`49,950` cross + `50` self). Grid: `{ETKDG, MMFF94s_e78.4, UFF} × K∈{1,2,4,8} × C∈{5,10,20,30}`.

## Results
Verified from [`cross_grid_summary.tsv`](cross_grid_summary.tsv), [`default_cell_pairs.tsv`](default_cell_pairs.tsv), and [`timing_summary.tsv`](timing_summary.tsv) at `K=4, C=20`:

| Method | `all_cross` med (`n=49,950`) | `ge_p85` cutoff / med (`n=7,493`) | `ge_p95` med | `self_50` med (ceiling %) | `self` Rigid / Interm / Flex med | Total CPU (`K=4, C=20`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ETKDG` | `0.7542` | `0.8759` / `0.9294` | `1.0066` | `1.7726` (`0%`) | `1.991` / `1.819` / `1.386` | `40,343 s` (`0.749 s/pair`) |
| `MMFF94s_e78.4` | `0.7389` | `0.8581` / `0.9104` | `0.9840` | `1.9554` (`34%`) | `2.000` / `1.988` / `1.551` | `44,901 s` (`0.819 s/pair`) |
| `UFF` | `0.7442` | `0.8590` / `0.9105` | `0.9846` | `1.9622` (`46%`) | `2.000` / `1.989` / `1.635` | `41,662 s` (`0.757 s/pair`) |

- **Method rank correlation (`n=49,950` cross pairs):** `ETKDG vs MMFF94s` `ρ = 0.8967` (`MAD = 0.0383`); `MMFF94s vs UFF` `ρ = 0.9036` (`MAD = 0.0336`); `ETKDG vs UFF` `ρ = 0.8895` (`MAD = 0.0382`).
- **2D vs 3D orthogonality (`n=49,950`):** Spearman `ρ` between `ECFP4` and 3D `Combo` is `0.0999` (`ETKDG`), `0.1132` (`MMFF94s`), and `0.1137` (`UFF`).
- **Cost split (`MMFF94s_e78.4`, `K=4, C=20`, `19.97M` alignments):** ROCS scoring `40,975 s` (`91.3%`), ETKDG embed `2,873 s` (`6.4%`), MMFF94s relax `1,053 s` (`2.3%`). Per method overall: `1` zero-bank ref, `4` zero-conf cands, `60` isomer timeouts.

## Caveats & Limits
- Uses **Rule A** reference bank and `color_ff=default` (not flagship `fdef`). Use `20261117_2219_prior1000_cross_rule_b` for current Rule B numbers.

## Files
[`config.json`](config.json), [`sampling_summary.json`](sampling_summary.json), [`molecules.tsv`](molecules.tsv) (`1,000`), [`cross_grid_summary.tsv`](cross_grid_summary.tsv) (`1,632`), [`self_recovery.tsv`](self_recovery.tsv) (`2,400`), [`default_cell_pairs.tsv`](default_cell_pairs.tsv) (`50,000`), [`timing_summary.tsv`](timing_summary.tsv) (`48`), `pair_scores.npz`, `cross_study_run.log`, `01_cohort_flexibility.png`..`05_2d_vs_3d_similarity.png`.
