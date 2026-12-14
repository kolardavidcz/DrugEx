# `_david/studies/svk_archive/` — Historical SVK Conference Archive

**Status:** Archived Nov 2026 validation tables and presentation slides (originally `_david/output/svk_validation/`).
> **TARGET WARNING (`DNMT1`):** [`chembl1993_scored.tsv`](chembl1993_scored.tsv) evaluates retired off-target **`ChEMBL1993` (`DNMT1`)** — **never cite it as `NMNAT2` biological validation**.

## Why
Early cross-scoring (`m0` ETKDG vs `m1` MMFF94s), medicinal-chemistry filtering (`+QED` / collapse), and campaign-navigation plots built for the SVK student conference presentation.

## What (Setup & Provenance)
- Four archived TSV datasets + two overview PNGs in the root folder, plus `slides/` ([`make_slide07.py`](slides/make_slide07.py) + 8 PNG slides rendered from `_david/output/collapse_scan.tsv`).
- Note: [`rl_cross_scored.tsv`](rl_cross_scored.tsv) (`n = 1,411`) was later reused as the `RL_Cross` cohort inside `conformer/20261204_0212_conforge_ablation_v1/`.

## Results
Verified directly from the four archived TSV files:

- **[`prior_baseline_m0_m1.tsv`](prior_baseline_m0_m1.tsv) (`n = 4,772` prior molecules):** `m0` median `0.6973` (`p85 = 0.7788`, `desired = 13.41%`) vs `m1` median `0.6886` (`p85 = 0.7670`, `desired = 13.31%`); Spearman `ρ = 0.8734`, `MAD = 0.0291`.
- **[`rl_cross_scored.tsv`](rl_cross_scored.tsv) (`n = 1,411`: `706` from `m0_etkdg`, `705` from `m1_mmff94s`; `top250 ∪ rand500` per arm):**
  - `m0`-trained molecules drop `-0.0383` median when rescored with `m1` (`0.9279 → 0.8941`, `ρ = 0.7671`).
  - `m1`-trained molecules gain `+0.0252` median under `m1` vs `m0` (`0.9074 → 0.9362`, `ρ = 0.7316`). Pooled `ρ = 0.6901`.
- **[`medchem_audit.tsv`](medchem_audit.tsv) (`5` arms):** Adding `+QED` (`p_m0e10r1c20q1`) reduces `PAINS` `11.2%–34.2% → 4.0%`, `BRENK` `26.3%–31.3% → 14.5%`, `catechol` `34.3%–39.0% → 13.0%`, and `pyrogallol` `4.4%–14.9% → 0.2%` while preserving `nonChrHop = 98.8%` and `ROCS med = 0.901`. Collapsed `dp_m0e05q0` concentrates to `61.3%` chromane, `75.5%` catechol, `56.1%` ester, and only `653` Murcko scaffolds.
- **[`chembl1993_scored.tsv`](chembl1993_scored.tsv) (`n = 277`, `276` non-EGCG — RETIRED OFF-TARGET `DNMT1`):** `m1_combo` ROC-AUC `0.5674` (`≤10 µM`) / `0.5637` (`≤1 µM`) vs `m0_combo` `0.5280 / 0.5119` vs `ecfp4_to_egcg` `0.4231 / 0.3585`. **Retired off-target history only; do not cite for `NMNAT2`.**

## Caveats & Limits
- Predates both the `2026-12-05` `NMNAT2` realignment and current `scorecard.py` / `diversity_audit` metrics (`Gate-0`, `Class B True Hops`).
- `slides/make_slide07.py` hardcodes the legacy output directory `_david/output/svk_validation/slides`.

## Files
| File / Dir | Contents |
| :--- | :--- |
| [`prior_baseline_m0_m1.tsv`](prior_baseline_m0_m1.tsv) | `4,772` prior molecules scored under `m0` & `m1` |
| [`rl_cross_scored.tsv`](rl_cross_scored.tsv) | `1,411` RL cross-scored molecules (`m0_etkdg` vs `m1_mmff94s`) |
| [`medchem_audit.tsv`](medchem_audit.tsv) | `5`-arm MedChem alert & scaffold comparison |
| [`chembl1993_scored.tsv`](chembl1993_scored.tsv) | `277` `ChEMBL1993 DNMT1` ligands *(retired off-target history)* |
| `svk_progression_and_navigation.png`, `svk_validation_summary.png` | Early SVK summary figures |
| `slides/` | `make_slide07.py` + `8` presentation slide PNGs (`slide04`, `slide05`, `5 × slide07_*`, `slide08`) |
