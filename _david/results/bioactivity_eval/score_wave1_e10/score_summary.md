> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# NMNAT2 Post-Hoc Bioactivity Triage — `20261219_0225_etk_e10_r4c20_s42`

- **Input:** `_david/output/archive/wave1_greedy_ref/20261219_0225_etk_e10_r4c20_s42/final_desired_ratio_at_stop.tsv` (`8490` valid unique molecules)
- **Stage-2 Calibrated Survivors (`PAINS_AB=0 & Glaxo=0` + drug-like floor):** `8007` (`94.3%`)
- **Stage-2b Advisory Clean Cores (no hard SAR trap, no oxidizable THQ / ester / MBI / catechol):** `7553` (`89.0%`)
- **Stage-3 3D-Scored Diverse Survivors (true Shape+Color `[0, 2]`):** `50` (`50` clean cores)
- *Note (`*`): `ESOL LogS` and `CNS MPO` are reported strictly as soft advisory annotations (never hard elimination walls, due to Crippen `+1.0–1.3` logP bias and `n=5` ESOL anti-correlation on NMNAT2 leads).*
- **Catalog-Search Export:** `_david/results/bioactivity_eval/score_wave1_e10/catalog_search_queries.tsv`
- **PyMOL Qualitative Overlay:** `_david/results/bioactivity_eval/score_wave1_e10/pymol_finalists/nmnat2_3dsar_overlay.pml`

## Pillar 1 — Calibrated Survival Funnel

| Stage | Count | Cumulative % | Stage-Conditional % |
| :--- | ---: | ---: | ---: |
| Stage 0: Valid & Unique | 8490 | 100.00% | 100.00% |
| Stage 1: Hard Drug-like Floor (MW<=500, SA<=4.5, QED>=0.40, RotB<=8) | 8235 | 97.00% | 97.00% |
| Stage 2: Calibrated MedChem Alerts (PAINS_AB=0 & Glaxo=0) | 8007 | 94.31% | 97.23% |
| Stage 2b (Advisory): Clean Core (No Hard SAR Trap & No Oxidizable THQ/Ester/MBI/Catechol) | 7553 | 88.96% | 94.33% |

## Pillar 3 — Top 10 Clean-Core 3D Shape+Color Finalists

| Rank | Multi-3D | EGCG Combo | EGCG Tvr(0.2/0.8) | THQ-Triad | Non-THQ | cLogP | TPSA | ESOL* | CNS MPO* | QED | SA | SMILES |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1.109 | 1.316 | 1.622 | 0.902 | 0.734 | 4.93 | 56.8 | -5.74 | 3.33 | 0.62 | 3.19 | `COc1cccc(C(=O)NC2Cc3c(C)cc(C)cc3OC2c2ccc(OC)c(F)c2)c1` |
| 2 | 1.055 | 1.215 | 1.655 | 0.894 | 0.744 | 4.37 | 47.6 | -5.17 | 3.98 | 0.73 | 3.06 | `COc1ccc(C(=O)NC2Cc3ccc(F)cc3OC2c2cccs2)cc1` |
| 3 | 1.038 | 1.161 | 1.458 | 0.916 | 0.663 | 3.80 | 67.9 | -4.95 | 4.00 | 0.64 | 2.78 | `COc1ccc(C(=O)NC2Cc3ccc(F)cc3C(=O)N2Cc2ccccc2)cc1OC` |
| 4 | 1.032 | 1.257 | 1.593 | 0.806 | 0.749 | 3.72 | 75.6 | -4.78 | 4.08 | 0.72 | 3.03 | `COc1cc(O)cc(C(=O)NC2Cc3ccccc3C(=O)C2c2ccccc2)c1` |
| 5 | 1.032 | 1.206 | 1.575 | 0.858 | 0.835 | 3.18 | 99.0 | -4.28 | 3.78 | 0.49 | 2.75 | `COc1cc(C(=O)NC(Cc2ccccc2)C(O)c2ccc(O)cc2)ccc1O` |
| 6 | 1.026 | 1.130 | 1.504 | 0.923 | 0.731 | 3.87 | 46.5 | -4.87 | 4.25 | 0.74 | 3.27 | `COc1ccc(C(=O)NC2Cc3c(ccn3C)N(C)C2c2ccc(C)cc2)cc1` |
| 7 | 1.018 | 1.164 | 1.488 | 0.872 | 0.709 | 2.97 | 89.3 | -4.28 | 4.66 | 0.65 | 3.33 | `COc1cc(C(=O)NC(Cc2ccc(F)cc2)C2CCn3c(C)nnc32)ccc1O` |
| 8 | 1.012 | 1.180 | 1.538 | 0.843 | 0.715 | 3.50 | 78.9 | -4.74 | 4.17 | 0.70 | 2.80 | `COc1cc(C(=O)NC2Cc3ccccc3C(=O)N2c2ccc(F)cc2)ccc1O` |
| 9 | 1.008 | 1.074 | 1.360 | 0.941 | 0.702 | 3.35 | 71.5 | -4.56 | 4.68 | 0.71 | 2.85 | `COc1ccc(C(=O)NC2Cc3ccccc3C(=O)N2Cc2cccnc2)cc1C` |
| 10 | 1.004 | 1.099 | 1.405 | 0.909 | 0.700 | 4.48 | 58.6 | -5.25 | 3.63 | 0.77 | 3.00 | `COc1cc(C(=O)NC2Cc3ccc(F)cc3C(=O)N2CC2CCCCC2)ccc1C` |
