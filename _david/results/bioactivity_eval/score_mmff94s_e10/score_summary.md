> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# NMNAT2 Post-Hoc Bioactivity Triage — `20261111_0443_p_m1e10r4c20q1`

- **Input:** `_david/output/archive/MMFF94s/QED/PRCD/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q1/final_desired_ratio_at_stop.tsv` (`4580` valid unique molecules)
- **Stage-2 Calibrated Survivors (`PAINS_AB=0 & Glaxo=0` + drug-like floor):** `4279` (`93.4%`)
- **Stage-2b Advisory Clean Cores (no hard SAR trap, no oxidizable THQ / ester / MBI / catechol):** `4065` (`88.8%`)
- **Stage-3 3D-Scored Diverse Survivors (true Shape+Color `[0, 2]`):** `50` (`50` clean cores)
- *Note (`*`): `ESOL LogS` and `CNS MPO` are reported strictly as soft advisory annotations (never hard elimination walls, due to Crippen `+1.0–1.3` logP bias and `n=5` ESOL anti-correlation on NMNAT2 leads).*
- **Catalog-Search Export:** `_david/results/bioactivity_eval/score_mmff94s_e10/catalog_search_queries.tsv`
- **PyMOL Qualitative Overlay:** `_david/results/bioactivity_eval/score_mmff94s_e10/pymol_finalists/nmnat2_3dsar_overlay.pml`

## Pillar 1 — Calibrated Survival Funnel

| Stage | Count | Cumulative % | Stage-Conditional % |
| :--- | ---: | ---: | ---: |
| Stage 0: Valid & Unique | 4580 | 100.00% | 100.00% |
| Stage 1: Hard Drug-like Floor (MW<=500, SA<=4.5, QED>=0.40, RotB<=8) | 4479 | 97.79% | 97.79% |
| Stage 2: Calibrated MedChem Alerts (PAINS_AB=0 & Glaxo=0) | 4279 | 93.43% | 95.53% |
| Stage 2b (Advisory): Clean Core (No Hard SAR Trap & No Oxidizable THQ/Ester/MBI/Catechol) | 4065 | 88.76% | 95.00% |

## Pillar 3 — Top 10 Clean-Core 3D Shape+Color Finalists

| Rank | Multi-3D | EGCG Combo | EGCG Tvr(0.2/0.8) | THQ-Triad | Non-THQ | cLogP | TPSA | ESOL* | CNS MPO* | QED | SA | SMILES |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1.068 | 1.189 | 1.575 | 0.948 | 0.906 | 3.05 | 77.5 | -4.37 | 4.97 | 0.85 | 3.22 | `COc1ccc(C2Oc3ccc(F)cc3CC2OC(=O)N2CCOCC2)cc1O` |
| 2 | 1.060 | 1.061 | 1.501 | 1.058 | 0.923 | 4.66 | 47.9 | -5.19 | 3.98 | 0.72 | 2.83 | `COc1ccc(C2Oc3ccc(O)cc3CC2OCc2ccccc2)cc1` |
| 3 | 1.039 | 1.094 | 1.479 | 0.900 | 0.985 | 2.73 | 103.3 | -4.01 | 4.50 | 0.83 | 3.18 | `COc1ccc(C2Oc3ccc(O)cc3CC2OC(=O)NC(C)=O)cc1OC` |
| 4 | 1.035 | 1.099 | 1.422 | 0.970 | 0.778 | 3.45 | 90.9 | -4.72 | 3.85 | 0.62 | 2.79 | `COc1cc(C2Nc3ccccc3C(=O)N2NC(=O)c2ccc(F)cc2)ccc1O` |
| 5 | 1.029 | 1.050 | 1.428 | 1.007 | 0.858 | 5.20 | 38.3 | -5.59 | 3.58 | 0.63 | 2.22 | `COc1ccc(CC(NC(=O)c2ccc(F)cc2)c2cccc(Cl)c2)cc1` |
| 6 | 1.028 | 1.174 | 1.614 | 0.868 | 0.881 | 4.99 | 77.3 | -5.54 | 3.59 | 0.79 | 3.54 | `COc1cccc(C2Oc3cccc(O)c3CC2OC(=O)N=C2CCCCC2)c1` |
| 7 | 1.021 | 1.079 | 1.465 | 0.963 | 0.835 | 3.37 | 90.9 | -4.60 | 4.01 | 0.63 | 2.94 | `COc1cc(C2Nc3ccccc3C(=O)N2NC(=O)c2cccs2)ccc1O` |
| 8 | 1.020 | 1.024 | 1.474 | 0.976 | 1.016 | 4.96 | 36.9 | -5.18 | 3.81 | 0.72 | 3.02 | `COc1ccc(C2Oc3cc(OC)ccc3CC2OCC2CCCC2)cc1` |
| 9 | 1.011 | 1.054 | 1.443 | 0.968 | 0.815 | 3.06 | 74.3 | -4.24 | 4.95 | 0.76 | 2.94 | `O=C(NN1C(=O)c2ccccc2NC1c1cccnc1)c1cccs1` |
| 10 | 1.011 | 1.111 | 1.530 | 0.865 | 0.911 | 4.67 | 48.0 | -5.27 | 4.01 | 0.78 | 2.97 | `COc1ccc(C2Oc3ccc(C)cc3CC2OC(=O)N2CCCCC2)cc1` |
