> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# NMNAT2 Post-Hoc Bioactivity Triage — `20261220_2309_ns5k_e10`

- **Input:** `_david/output/new_runs/20261220_2309_ns5k_e10/final_desired_ratio_at_stop.tsv` (`9139` valid unique molecules)
- **Potent THQ Baseline (`n = 20`):** median `ESOL LogS = -4.282`, median `CNS MPO = 3.351`
- **3D-Scored Diverse Stage-3 Survivors:** `50` (`4` meet all **Brancale Lab Value** criteria: non-oxidizable core, no known-inactive trap, `PAINS_AB=0`, `Glaxo=0`, `ESOL LogS > -4.282`, `CNS MPO >= 4.0`)
- **Catalog-Search Export:** `_david/results/bioactivity_eval/smoke_ns5k_e10/catalog_search_queries.tsv`
- **PyMOL 3D-SAR Overlay:** `_david/results/bioactivity_eval/smoke_ns5k_e10/pymol_finalists/nmnat2_3dsar_overlay.pml`

## Pillar 1 — HEDGEHOG Cumulative & Stage-Conditional Survival Funnel

| Stage | Count | Cumulative % | Stage-Conditional % |
| :--- | ---: | ---: | ---: |
| Stage 1: Valid & Distinct | 9139 | 100.00% | 100.00% |
| Stage 2: PhysChem + CNS/DMPK (HEDGEHOG) | 6537 | 71.53% | 71.53% |
| Stage 3: NMNAT2-Calibrated Alerts & No Inactive Traps | 6363 | 69.62% | 97.34% |
| Stage 4: Brancale Lab Value (Non-THQ + Better ESOL + CNS MPO>=4) | 4073 | 44.57% | 64.01% |

## Pillar 3 — Top 10 Brancale Lab Value Finalists

| Rank | Multi-3D | EGCG 3D | THQ-Triad | Pharm3D | FieldMap | ESOL LogS | CNS MPO | QED | SA | SMILES |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 0.848 | 0.906 | 0.789 | 0.949 | 0.119 | -4.17 | 5.25 | 0.91 | 3.50 | `O=C1C=C(C(=O)NC2Cc3ccccc3OC2c2ccc(Cl)cc2)C=N1` |
| 2 | 0.808 | 0.915 | 0.701 | 0.926 | 0.117 | -3.72 | 5.11 | 0.71 | 3.56 | `Cn1cc(C(=O)NC2Cc3ccccc3OC2c2ccc3c(c2)OCO3)[nH]c1=O` |
| 3 | 0.799 | 0.803 | 0.795 | 0.875 | -0.021 | -4.15 | 5.15 | 0.84 | 3.28 | `CCC(=O)OC1C(=O)c2ccc(F)cc2OC1c1ccc(O)c(OC)c1` |
| 4 | 0.754 | 0.842 | 0.666 | 0.873 | -0.032 | -4.05 | 4.41 | 0.83 | 3.21 | `O=C(OC1Cc2ccc(O)cc2OC1c1ccccc1)C1CCNCC1` |
