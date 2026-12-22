> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# NMNAT2 Post-Hoc Bioactivity Triage — `20261220_2309_ns5k_e10`

- **Input:** `_david/output/new_runs/20261220_2309_ns5k_e10/final_desired_ratio_at_stop.tsv` (`9139` valid unique molecules)
- **Stage-2 Calibrated Survivors (`PAINS_AB=0 & Glaxo=0` + drug-like floor):** `8726` (`95.5%`)
- **Stage-2b Advisory Clean Cores (no hard SAR trap, no oxidizable THQ / ester / MBI / catechol):** `7417` (`81.2%`)
- **Stage-3 3D-Scored Diverse Survivors (true Shape+Color `[0, 2]`):** `50` (`50` clean cores)
- *Note (`*`): `ESOL LogS` and `CNS MPO` are reported strictly as soft advisory annotations (never hard elimination walls, due to Crippen `+1.0–1.3` logP bias and `n=5` ESOL anti-correlation on NMNAT2 leads).*
- **Catalog-Search Export:** `_david/results/bioactivity_eval/score_active_ns5k_e10/catalog_search_queries.tsv`
- **PyMOL Qualitative Overlay:** `_david/results/bioactivity_eval/score_active_ns5k_e10/pymol_finalists/nmnat2_3dsar_overlay.pml`

## Pillar 1 — Calibrated Survival Funnel

| Stage | Count | Cumulative % | Stage-Conditional % |
| :--- | ---: | ---: | ---: |
| Stage 0: Valid & Unique | 9139 | 100.00% | 100.00% |
| Stage 1: Hard Drug-like Floor (MW<=500, SA<=4.5, QED>=0.40, RotB<=8) | 8995 | 98.42% | 98.42% |
| Stage 2: Calibrated MedChem Alerts (PAINS_AB=0 & Glaxo=0) | 8726 | 95.48% | 97.01% |
| Stage 2b (Advisory): Clean Core (No Hard SAR Trap & No Oxidizable THQ/Ester/MBI/Catechol) | 7417 | 81.16% | 85.00% |

## Pillar 3 — Top 10 Clean-Core 3D Shape+Color Finalists

| Rank | Multi-3D | EGCG Combo | EGCG Tvr(0.2/0.8) | THQ-Triad | Non-THQ | cLogP | TPSA | ESOL* | CNS MPO* | QED | SA | SMILES |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1.147 | 1.210 | 1.630 | 1.083 | 0.898 | 5.07 | 38.7 | -5.64 | 3.58 | 0.68 | 3.08 | `Oc1ccc(C2Oc3cc(F)c(F)cc3CC2OCc2ccc(F)cc2)cc1` |
| 2 | 1.111 | 1.326 | 1.683 | 0.897 | 0.846 | 3.41 | 86.7 | -4.70 | 4.40 | 0.79 | 3.61 | `COc1cc(C2Oc3cc(F)cc(OC)c3CC2OC(=O)N2CCCOC2)ccc1O` |
| 3 | 1.108 | 1.298 | 1.712 | 0.918 | 0.872 | 4.07 | 68.2 | -4.90 | 4.13 | 0.87 | 3.06 | `COc1ccc(C2Oc3cc(O)ccc3CC2OC(=O)N2CCCCC2)cc1` |
| 4 | 1.090 | 1.253 | 1.671 | 0.927 | 0.777 | 4.50 | 32.3 | -5.30 | 3.57 | 0.73 | 2.90 | `CN1c2ccccc2CC(NC(=O)c2ccc(F)cc2)C1c1ccc(F)cc1` |
| 5 | 1.088 | 1.261 | 1.606 | 0.915 | 0.882 | 4.47 | 48.0 | -5.44 | 3.91 | 0.64 | 3.41 | `COc1ccc(C2Oc3cc(F)cc(F)c3OC2N2Cc3ccccc3C2=O)cc1` |
| 6 | 1.083 | 1.169 | 1.612 | 0.998 | 0.891 | 5.03 | 47.9 | -5.52 | 3.67 | 0.67 | 3.19 | `COc1cc(C2Oc3ccc(C)cc3CC2OCc2cccs2)ccc1O` |
| 7 | 1.083 | 1.186 | 1.566 | 0.980 | 0.884 | 5.41 | 36.9 | -5.92 | 3.47 | 0.56 | 3.16 | `COc1ccc(C2Oc3cc(F)cc(F)c3CC2Oc2ccc(C)cc2)cc1OC` |
| 8 | 1.079 | 1.232 | 1.659 | 0.901 | 0.926 | 4.31 | 57.1 | -5.05 | 3.85 | 0.80 | 3.66 | `COc1cc(C2Oc3cc(F)cc(F)c3CC2OCC2CCCCO2)ccc1O` |
| 9 | 1.072 | 1.270 | 1.655 | 0.874 | 0.854 | 3.75 | 66.5 | -4.83 | 4.25 | 0.72 | 3.55 | `COc1ccc(C2Oc3cc(F)cc(OC)c3CC2OC(=O)N2CCC(OC)C2)cc1` |
| 10 | 1.071 | 1.221 | 1.601 | 0.920 | 0.882 | 4.16 | 67.0 | -5.24 | 3.90 | 0.71 | 3.50 | `Cn1cc(C(=O)NC2Cc3ccc(F)cc3OC2c2ccc(Cl)cc2)cc1C#N` |
