> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

> [!WARNING] CITATION & METHODOLOGY AUDIT FLAGS (`2026-12-25`) — STALE PRE-CLEANUP SNAPSHOT
> Generated before the `2026-12-20`/`2026-12-25` audits. Uses retired `consec_rotb ≤ 3`, hard `¬BRENK` (`~10%` false rejects on real `NMNAT2` actives), unbenchmarked `silly_walks ≤ 10%` (`Thomas 2022 [C-]`), superseded `#Circles`/`SEDiv@1k`, and retired `MMFF94s` / unlicensed `OE_Mills_Dean` runs. Do not cite verbatim; see [`../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md`](../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md).

# Tier-1 DrugEx Model Evaluation Scorecard (Upgraded with 3D HV, Pooled Pareto, Floppy & True-Hop Gates)

Gate definition for **Clean Hit** & **`#Clean Series`** (`ECFP4 Tanimoto < 0.4` sphere-exclusion centroids):
`Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` (strict RDKit rotatable-bond tree diameter) ∧ `silly_walks ≤ 10% (05.5++_combined_set_without_stereochemistry.tsv.xz: 288,195 mols / 176,262 unfolded ECFP4 keys)`.
Class B **True Topological Hops** (`true_hop_*`) additionally require `¬(chromane|tetralin|dihydrobenzofuran|benzodioxane|chromane_bioisostere)` ∧ `MACCS(EGCG) < 0.50` ∧ `GenMurk(EGCG) < 0.55`.

| arm | unique_ratio | desired_ratio | naive_uniq_x_des | sediv_1k | f50 | sse_10 | top_fused_core_pct | pains_ab_pct | brenk_pct | ortho_dioxy_pct | floppy_chain_gt3_pct | silly_walks_pct | clean_series_no_floppy | clean_hits | clean_hit_series | true_hop_hits | true_hop_series | hv_3d_clean | hv_3d_clean_non_chromane | hv_3d_true_hop | pooled_rank1_hits | pooled_mean_rank | nc_pooled_rank1_hits | nc_pooled_mean_rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior (fdef, MMFF94s) | 0.9544 | 0.1292 | 0.1233 | 0.934 | 0.4503 | 0.7052 | 2.7 | 4.55 | 37.62 | 7.88 | 20.39 | 9.95 | 294 | 258 | 241 | 204 | 193 | 0.49087 | 0.48888 | 0.48294 | 0 | 127.21 | 0 | 124.73 |
| Prior (default, ETKDG) | 0.9544 | 0.128 | 0.1222 | 0.934 | 0.4503 | 0.7052 | 2.7 | 4.55 | 37.62 | 7.88 | 20.39 | 9.95 | 261 | 230 | 215 | 188 | 178 | 0.47391 | 0.4628 | 0.45407 | 0 | 149.13 | 0 | 147.31 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 0.916 | 0.6164 | 0.5646 | 0.562 | 0.2387 | 0.9272 | 3.17 | 2.66 | 12.1 | 17.88 | 7.49 | 11.81 | 885 | 2199 | 672 | 1761 | 540 | 0.60539 | 0.55173 | 0.52336 | 3 | 70.23 | 1 | 68.65 |
| PRCD fdef MMFF94s K4 ε0.10 (no QED) | 0.927 | 0.8106 | 0.7514 | 0.528 | 0.1529 | 0.9549 | 7.29 | 13.46 | 32.21 | 23.88 | 16.09 | 8.8 | 611 | 1229 | 451 | 944 | 369 | 0.56939 | 0.56939 | 0.53942 | 0 | 80.79 | 3 | 77.61 |
| PRCD fdef ETKDG K4 ε0.10 +QED | 0.8916 | 0.6346 | 0.5658 | 0.582 | 0.2179 | 0.9093 | 2.85 | 3.01 | 13.1 | 19.54 | 8.7 | 9.33 | 903 | 2190 | 714 | 1383 | 531 | 0.58802 | 0.58759 | 0.54055 | 10 | 61.93 | 11 | 59.96 |
| PRCD fdef ETKDG K4 ε0.10 (no QED) | 0.9162 | 0.798 | 0.7311 | 0.475 | 0.1367 | 0.972 | 2.31 | 5.41 | 42.48 | 24.23 | 31.65 | 8.93 | 490 | 1023 | 307 | 844 | 265 | 0.58415 | 0.54525 | 0.5223 | 1 | 72.46 | 0 | 69.69 |
| Opt K=1 Trap (PRCD fdef MMFF94s +QED) | 0.8854 | 0.6216 | 0.5504 | 0.536 | 0.1831 | 0.9221 | 5.29 | 3.82 | 12.76 | 11.29 | 7.05 | 8.0 | 780 | 2097 | 649 | 1851 | 558 | 0.56078 | 0.5337 | 0.52645 | 0 | 81.0 | 0 | 78.96 |
| ETKDG K=1 (PRCD fdef +QED) | 0.916 | 0.6522 | 0.5974 | 0.523 | 0.3217 | 0.9557 | 7.31 | 3.32 | 14.91 | 12.55 | 10.52 | 10.92 | 836 | 2092 | 628 | 1724 | 506 | 0.543 | 0.543 | 0.53304 | 1 | 76.02 | 1 | 73.73 |
| PRCD default MMFF94s K4 ε0.10 +QED | 0.901 | 0.5328 | 0.4801 | 0.598 | 0.3145 | 0.9278 | 5.55 | 4.11 | 15.14 | 18.25 | 7.08 | 12.25 | 780 | 1894 | 612 | 1629 | 501 | 0.50467 | 0.50466 | 0.49385 | 0 | 102.67 | 0 | 100.19 |
| PRCD default MMFF94s K4 ε0.10 (no QED) | 0.878 | 0.7672 | 0.6736 | 0.435 | 0.0737 | 0.8338 | 17.84 | 30.89 | 27.63 | 32.73 | 10.82 | 7.2 | 401 | 794 | 315 | 705 | 268 | 0.48238 | 0.48238 | 0.48238 | 0 | 124.12 | 0 | 120.91 |
| PRCD default ETKDG K4 ε0.10 +QED | 0.9166 | 0.5418 | 0.4966 | 0.596 | 0.2708 | 0.9272 | 4.43 | 3.08 | 13.81 | 26.1 | 6.5 | 12.48 | 748 | 1914 | 603 | 1414 | 507 | 0.52982 | 0.52348 | 0.51935 | 0 | 95.39 | 0 | 93.21 |
| PRCD default ETKDG K4 ε0.10 (no QED) | 0.9266 | 0.7218 | 0.6688 | 0.637 | 0.3404 | 0.9839 | 4.42 | 9.97 | 34.17 | 37.19 | 18.61 | 13.6 | 640 | 1381 | 469 | 1123 | 390 | 0.57294 | 0.5399 | 0.51682 | 0 | 110.33 | 0 | 107.54 |
| EGCG Copy (default ETKDG K4 ε0.05 no QED) | 0.743 | 0.7102 | 0.5277 | 0.155 | 0.0076 | 0.6519 | 52.89 | 22.31 | 40.86 | 74.54 | 1.43 | 3.96 | 132 | 1324 | 108 | 41 | 35 | 0.65939 | 0.57702 | 0.48432 | 30 | 21.9 | 8 | 46.39 |
| OE_Mills_Dean MMFF94s K4 ε0.05 +QED | 0.7656 | 0.6812 | 0.5215 | 0.266 | 0.069 | 0.9308 | 33.62 | 1.04 | 10.48 | 66.12 | 2.69 | 7.52 | 374 | 2230 | 317 | 588 | 181 | 0.62879 | 0.61199 | 0.53522 | 19 | 44.67 | 30 | 50.21 |
| WS default MMFF94s K4 ε0.02 +QED | 0.9604 | 0.3886 | 0.3732 | 0.745 | 0.3266 | 0.9233 | 1.23 | 6.1 | 34.49 | 12.29 | 35.05 | 15.12 | 527 | 463 | 305 | 412 | 264 | 0.47576 | 0.47576 | 0.47447 | 0 | 143.59 | 0 | 140.35 |

## Top-10 Distinct Clean-Series Representatives — Flagship `20261111_0443_p_m1e10r4c20q1`

| arm | rank | Canonical | ROCS | QED | SA_raw | ECFP4_EGCG | MACCS_EGCG | GenMurk_EGCG | hop_class | consec_rotb | alien_ecfp4_pct | top_fused_core |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 1 | COc1ccc(C2(O)Oc3ccccc3CC2OC(=O)c2ccccc2)cc1 | 1.3243 | 0.7036 | 3.0541 | 0.2222 | 0.8056 | 1.0 | Class_A_Bioisostere | 1 | 8.51 | c1ccc2c(c1)CCCO2 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 2 | COc1ccc(C2Oc3cc(OC)ccc3CC2OCC2CCCC2)cc1 | 1.2575 | 0.7224 | 3.0153 | 0.2113 | 0.5909 | 0.4857 | Class_A_Bioisostere | 3 | 2.27 | c1ccc2c(c1)CCCO2 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 3 | COc1ccc(C2(NC(=O)C3CC(O)C(O)C3)CCc3ccccc3C2)cc1 | 1.1822 | 0.7596 | 3.5253 | 0.1139 | 0.5094 | 0.3636 | Class_A_Bioisostere | 2 | 2.13 | c1ccc2c(c1)CCCC2 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 4 | COc1cc(C2Nc3ccccc3C(=O)N2NC(=O)c2ccc(F)cc2)ccc1O | 1.1821 | 0.6163 | 2.7877 | 0.1707 | 0.4154 | 0.5789 | Class_A_Bioisostere | 1 | 1.79 | C1NCNc2ccccc21 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 5 | COc1cc(C2Oc3ccc(C)cc3CC2OC(=O)Nc2ccc3c(c2)OCO3)ccc1O | 1.1749 | 0.5944 | 3.2226 | 0.275 | 0.5273 | 0.5641 | Class_A_Bioisostere | 1 | 0.0 | c1ccc2c(c1)CCCO2;c1ccc2c(c1)OCO2 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 6 | COc1ccc(C2Oc3ccccc3C2C(=O)Nc2ccc(F)cc2)cc1 | 1.1355 | 0.7315 | 2.7237 | 0.1757 | 0.451 | 0.4615 | Class_A_Bioisostere | 1 | 4.35 | c1ccc2c(c1)CCO2 |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 7 | COc1cc(C(=O)NC2CCCCC2c2ccccc2)cc(F)c1O | 1.135 | 0.8822 | 2.8156 | 0.2027 | 0.4074 | 0.6875 | Class_A_Bioisostere | 1 | 0.0 |  |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 8 | COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1 | 1.1151 | 0.6976 | 1.8093 | 0.1013 | 0.2632 | 0.3421 | Class_B_True_Hop | 3 | 0.0 |  |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 9 | O=C(NC(C(=O)C1CCCCC1)c1ccccc1)c1ccccc1Cl | 1.1048 | 0.8234 | 2.4454 | 0.1111 | 0.2157 | 0.4 | Class_B_True_Hop | 3 | 5.13 |  |
| Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED | 10 | COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1 | 1.0979 | 0.8251 | 2.3284 | 0.1125 | 0.2899 | 0.3846 | Class_B_True_Hop | 3 | 0.0 |  |

## Top-15 Class B True Topological Hop Series — Flagship `20261111_0443_p_m1e10r4c20q1`

| rank | Canonical | ROCS | QED | SA_raw | ECFP4_EGCG | MACCS_EGCG | GenMurk_EGCG | consec_rotb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1 | 1.1151 | 0.6976 | 1.8093 | 0.1013 | 0.2632 | 0.3421 | 3 |
| 2 | O=C(NC(C(=O)C1CCCCC1)c1ccccc1)c1ccccc1Cl | 1.1048 | 0.8234 | 2.4454 | 0.1111 | 0.2157 | 0.4 | 3 |
| 3 | COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1 | 1.0979 | 0.8251 | 2.3284 | 0.1125 | 0.2899 | 0.3846 | 3 |
| 4 | CC(c1ccccc1)C(NC(=O)c1ccc(F)c(F)c1)c1ccc(F)cc1 | 1.0827 | 0.6428 | 2.6754 | 0.1233 | 0.2 | 0.3947 | 3 |
| 5 | O=C(NC(Cc1ccccc1)C(=O)N1CCCCC1)c1cncc(Br)c1 | 1.0695 | 0.8146 | 2.4613 | 0.1125 | 0.1449 | 0.3846 | 3 |
| 6 | COc1ccc(C2Nc3ccccc3C(=O)NC2CCc2ccccc2)cc1OC | 1.0678 | 0.6326 | 3.0388 | 0.1139 | 0.4561 | 0.381 | 3 |
| 7 | COc1cc(C2CCc3ccccc3N=C(c3ccc(C)cc3)O2)ccc1O | 1.064 | 0.6602 | 2.8398 | 0.1625 | 0.4898 | 0.3125 | 1 |
| 8 | COc1ccccc1NC(=O)C(OC(=O)c1ccc(F)cc1)c1ccc(F)cc1 | 1.0637 | 0.6219 | 2.303 | 0.1233 | 0.4 | 0.375 | 2 |
| 9 | COc1ccc(CC(NC(=O)c2cccc(C)c2)c2cccc(Cl)c2)cc1 | 1.0578 | 0.6248 | 2.2464 | 0.1111 | 0.28 | 0.3947 | 3 |
| 10 | COc1ccc(C2CC(c3ccccc3Cl)=NN2c2cc(C)ccn2)cc1OC | 1.0574 | 0.5664 | 2.7916 | 0.119 | 0.2923 | 0.3871 | 1 |
| 11 | COc1ccc(C(=O)NC(Cc2ccccc2)C(O)C(C)(C)C)cc1OC | 1.0573 | 0.7822 | 2.7209 | 0.1169 | 0.4423 | 0.3684 | 3 |
| 12 | O=C(Nc1ccc(F)cc1)N1CCc2sccc2C1c1ccc(F)cc1 | 1.057 | 0.6602 | 2.5222 | 0.1053 | 0.2273 | 0.3721 | 1 |
| 13 | O=C(NC(Cc1ccccc1)C1CCCCC1)c1ccc(F)cc1 | 1.0568 | 0.8445 | 2.2912 | 0.1233 | 0.1538 | 0.3947 | 3 |
| 14 | COc1ccc(NC(=O)C2C(c3ccc(OC)cc3)C(=O)N3CCCCC23)cc1 | 1.0557 | 0.8436 | 3.1444 | 0.1299 | 0.3492 | 0.3409 | 1 |
| 15 | Cc1cc(O)cc(C)c1CC(NC(=O)c1ccc(O)cc1)c1cccc(C#N)c1 | 1.0546 | 0.6094 | 2.7743 | 0.141 | 0.375 | 0.3947 | 3 |
