> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> **Leak-Free Pillar 2 Retrospective Benchmark** (`quickCopy=True` aligned poses, true Shape+Color Combo, strict Leave-Template-Out + Leave-One-Scaffold-Out, tie-averaged BEDROC/EF, 7D property-matched decoys excluding `WO_Ex17` & `T_ambig`).

# NMNAT2 Post-Hoc Bioactivity & 3D-SAR Retrospective Benchmark (Hardened)

## 1. Setup & Leakage-Control Audit

- **Curated cohort:** `105` tested non-EGCG NMNAT2 compounds (`35` clean non-EGCG actives, `20` clean potent `T3/T4 <= 500 nM`, `63` clean experimental inactives, `6` source-conflicted `T_ambig` rows excluded from primary splits).
- **7D Nearest-Neighbor Prior Decoys (`n = 350`):** Matched on `MW, cLogP, HBD, HBA, RotB, TPSA, RingCount` + exact formal charge + `ECFP4 Tc < 0.35`.
  - **1D Single-Property AUC Guard (`A1` all):** `mw=0.450`, `clogp=0.554`, `hbd=0.500`, `hba=0.556`, `rot_bonds=0.407`, `tpsa=0.415`, `ring_count=0.489`
  - **1D Single-Property AUC Guard (`A2` potent-matched):** `mw=0.428`, `clogp=0.564`, `hbd=0.500`, `hba=0.590`, `rot_bonds=0.403`, `tpsa=0.350`, `ring_count=0.506`
- **Retired scorers:** `Pharm3D` removed (sub-random de-leaked enrichment + feature-count bias); `NMNAT2FieldMap` demoted to qualitative PyMOL visual-overlay export only (`/home/kolar/DrugEx/_david/results/bioactivity_eval/pymol_3dsar/nmnat2_3dsar_overlay.pml`).
- **Potent THQ DMPK baseline (`n = 19`):** median `cLogP = 3.852` (note Crippen `+1.0–1.3` overestimation vs experimental `1.9–2.9`), median `ESOL LogS = -4.282`, median `CNS MPO = 3.351`.

---

## 2. Table A — Clean Actives & Potent vs. 7D Property-Matched Prior Decoys

### A1. Clean Actives (`n = 35`) vs. 7D Matched Decoys (`n = 350`)
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.7531** [0.6714, 0.8239] | 0.3184 | 3.48 | 2.26 |
| 3D EGCG 1:1 TanimotoCombo | **0.6687** [0.5646, 0.7650] | 0.2700 | 2.20 | 2.26 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.8001** [0.7027, 0.8900] | 0.5953 | 6.60 | 4.23 |
| 3D THQ Triad Max (Strict LTO) | **0.7975** [0.6803, 0.9127] | 0.8761 | 11.00 | 7.33 |
| 3D Non-THQ Active Max (Strict LTO) | **0.8613** [0.7797, 0.9378] | 0.8507 | 10.45 | 7.33 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.8623** [0.7798, 0.9419] | 0.8848 | 11.00 | 7.33 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.8077** [0.6990, 0.9068] | 0.8374 | 9.90 | 6.77 |

### A2. Clean Potent `<= 500 nM` (`n = 20`) vs. Potent-Matched Decoys
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.8244** [0.7325, 0.9035] | 0.4270 | 4.00 | 4.50 |
| 3D EGCG 1:1 TanimotoCombo | **0.7226** [0.6345, 0.8033] | 0.2531 | 3.00 | 2.00 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.8862** [0.8285, 0.9377] | 0.5468 | 6.00 | 3.50 |
| 3D THQ Triad Max (Strict LTO) | **0.9691** [0.9062, 1.0000] | 0.9658 | 11.00 | 9.00 |
| 3D Non-THQ Active Max (Strict LTO) | **0.9317** [0.8330, 0.9975] | 0.9280 | 11.00 | 8.50 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.9587** [0.8805, 1.0000] | 0.9625 | 11.00 | 9.00 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.9233** [0.8167, 0.9972] | 0.9176 | 11.00 | 8.50 |

---

## 3. Table B — Clean Actives & Potent vs. Real Experimental Inactives (`n = 63`)

### B1. Clean Actives vs. Real Inactives
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.2853** [0.1847, 0.3927] | 0.1954 | 0.55 | 0.28 |
| 3D EGCG 1:1 TanimotoCombo | **0.5498** [0.4299, 0.6649] | 0.3108 | 0.55 | 0.82 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.6098** [0.4898, 0.7187] | 0.1600 | 0.00 | 0.55 |
| 3D THQ Triad Max (Strict LTO) | **0.7487** [0.6340, 0.8527] | 0.8126 | 2.20 | 1.93 |
| 3D Non-THQ Active Max (Strict LTO) | **0.7443** [0.6323, 0.8457] | 0.6887 | 1.65 | 1.93 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.7566** [0.6503, 0.8549] | 0.7419 | 2.20 | 1.65 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.7513** [0.6424, 0.8497] | 0.7631 | 2.20 | 2.20 |

### B2. Clean Potent `<= 500 nM` vs. Real Inactives
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.2163** [0.1309, 0.3230] | 0.0001 | 0.00 | 0.00 |
| 3D EGCG 1:1 TanimotoCombo | **0.6167** [0.4952, 0.7334] | 0.1039 | 0.00 | 0.46 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.6802** [0.5675, 0.7873] | 0.0437 | 0.00 | 0.00 |
| 3D THQ Triad Max (Strict LTO) | **0.8968** [0.8206, 0.9619] | 0.8167 | 3.32 | 2.77 |
| 3D Non-THQ Active Max (Strict LTO) | **0.8429** [0.7286, 0.9365] | 0.5728 | 1.66 | 2.77 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.8563** [0.7587, 0.9405] | 0.6921 | 3.32 | 2.31 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.8579** [0.7555, 0.9437] | 0.7210 | 3.32 | 3.23 |

---

## 4. Table C — Non-THQ Scaffold Generalization Audit (Strict LTO & LOSO)

### C1. Non-THQ Actives vs. Real Experimental Inactives
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.4625** [0.2705, 0.6501] | 0.2541 | 1.68 | 0.84 |
| 3D EGCG 1:1 TanimotoCombo | **0.4574** [0.2569, 0.6580] | 0.2557 | 1.68 | 1.68 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.5339** [0.3188, 0.7330] | 0.0980 | 0.00 | 0.84 |
| 3D THQ Triad Max (Strict LTO) | **0.5180** [0.3347, 0.6912] | 0.0545 | 0.00 | 0.00 |
| 3D Non-THQ Active Max (Strict LTO) | **0.5844** [0.3694, 0.7922] | 0.4254 | 1.68 | 2.52 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.6032** [0.4213, 0.7749] | 0.3116 | 1.68 | 1.68 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.5613** [0.3636, 0.7460] | 0.2218 | 1.68 | 1.68 |

### C2. Non-THQ Actives vs. Matched Decoys
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.7335** [0.5435, 0.9005] | 0.4735 | 5.50 | 4.00 |
| 3D EGCG 1:1 TanimotoCombo | **0.5620** [0.3240, 0.7900] | 0.2780 | 1.83 | 2.00 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.7140** [0.4910, 0.9070] | 0.5333 | 5.50 | 5.00 |
| 3D THQ Triad Max (Strict LTO) | **0.5910** [0.3230, 0.8410] | 0.6725 | 7.33 | 5.00 |
| 3D Non-THQ Active Max (Strict LTO) | **0.8140** [0.6540, 0.9470] | 0.6871 | 9.17 | 5.00 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.7980** [0.6460, 0.9260] | 0.6786 | 9.17 | 5.00 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.6400** [0.4040, 0.8580] | 0.6304 | 7.33 | 5.00 |

---

## 5. Sensitivity Check (Including `T_ambig` Rows on Potent vs. Inactives)
| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |
| :--- | :---: | :---: | :---: | :---: |
| 2D ECFP4 -> EGCG (Neg Control) | **0.2250** [0.1354, 0.3246] | 0.0001 | 0.00 | 0.00 |
| 3D EGCG 1:1 TanimotoCombo | **0.6031** [0.4800, 0.7262] | 0.1021 | 0.00 | 0.47 |
| 3D EGCG Candidate-Fit TverskyCombo (0.2/0.8) | **0.6646** [0.5485, 0.7777] | 0.0427 | 0.00 | 0.00 |
| 3D THQ Triad Max (Strict LTO) | **0.8992** [0.8261, 0.9600] | 0.8140 | 3.40 | 2.83 |
| 3D Non-THQ Active Max (Strict LTO) | **0.8446** [0.7346, 0.9385] | 0.5743 | 1.70 | 2.83 |
| 3D Multi-Template Top-2 (Strict LTO) | **0.8592** [0.7638, 0.9377] | 0.6887 | 3.40 | 2.36 |
| 3D Multi-Template Top-2 (Strict LOSO) | **0.8600** [0.7623, 0.9438] | 0.7207 | 3.40 | 3.31 |
