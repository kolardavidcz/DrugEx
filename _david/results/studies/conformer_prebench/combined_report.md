> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# DrugEx 3D Conformer Calibration Report

Production query calibration using live pure-`ETKDGv3` + `rdShapeAlign` scoring, Populated-Basin MaxMin comparison, `2 × 2` conformer-symmetry validation, and full `K × C` grids.

## EGCG (3 rotors, 2 chiral) (`slug: egcg`)

- **Topology & Flexibility:** `N_HA = 33`, `N_R = 3`, `N_NARA = 3` (`N_ER = 3.6`) → PubChem3D `RMSD_pred = 0.6 Å` (`12` Taylor–Butina clusters from `250` pure `ETKDGv3` embeds).
- **Stereochemistry:** `2` stereocenters (`0` unassigned; `2^n = 4`).
- **Recommended RL Settings:** **`K = 4`**, **`C = 15 / isomer`**, **`I = 4`**, `equalize_stereo_confs = False`.
  - *K rationale:* coverage-and-RMSD criterion met at K=4 (cov=86.0% >= 80%, p90_RMSD=0.63 A <= 1.00 A)
  - *C rationale:* smallest C >= 5 within 0.02 of signal_to_decoy_margin peak (1.048 vs peak 1.048 in C <= 20)
- **Ready-to-Run Local RL:** `python -m _david.code.rl --profile egcg --tag egcg_prod`

### Chemistry & Sampling Warnings

- **Warning:** POLYPHENOL_PROTONATION: 8 phenolic -OH groups detected; keep PROTONATE=False (Dimorphite-DL over-deprotonates polyphenols at pH 7.4 and wipes H-bond donors).

### Panel A — Reference Bank `K` & Selection Method (`Held-Out Query Self-Recovery`)

| `K` | Butina `Cov %` | Butina `p10 / mean ComboT` | Butina `p90 RMSD` | Populated-MaxMin `p10 / mean` | `UFF-min` vs `ETKDG` (mismatch) |
|---:|---:|---:|---:|---:|---:|
| `1` | `30.8%` | `0.683 / 1.136` | `2.00 Å` | `0.683 / 1.136` | `0.627 / 0.878` |
| `2` | `61.2%` | `0.701 / 1.194` | `1.96 Å` | `1.031 / 1.402` | `0.838 / 1.053` |
| `3` | `75.2%` | `0.870 / 1.443` | `1.26 Å` | `1.208 / 1.506` | `0.838 / 1.064` |
| `4` | `86.0%` | `1.331 / 1.560` | `0.63 Å` | `1.327 / 1.571` | `0.994 / 1.157` |
| `6` | `96.0%` | `1.436 / 1.629` | `0.56 Å` | `1.436 / 1.629` | `1.071 / 1.284` |
| `8` | `98.0%` | `1.474 / 1.687` | `0.51 Å` | `1.474 / 1.687` | `1.071 / 1.284` |

- **Populated-Basin MaxMin clusters (1-based rank / pool %):** `[(1, 30.8), (4, 10.8), (3, 14.0), (5, 7.2), (2, 30.4), (6, 2.8), (7, 1.2), (8, 0.8)]` (zero singletons).
- **2×2 Conformer Symmetry (`K=4`, `ETKDG → UFF` shift `mean 0.72 Å`, `max 1.23 Å`):** `Butina→ETKDG = 1.573`, `UFF→UFF = 1.750`, mismatched `UFF→ETKDG = 1.157` / `Butina→UFF = 1.303`.

### 3D Reference Conformer Alignment & ROCS Invariance

- **Alignment (`mode = global`, anchor = Conformer `#1`, largest ring system = `10` heavy atoms):** raw unaligned heavy RMSD `[5.53, 3.47, 5.95] Å` → aligned symmetry-aware heavy RMSD `[1.09, 2.09, 1.89] Å` (ring-core RMSD `[0.62, 2.12, 1.62] Å`; max internal distance error `5.33e-15 Å`).
- **ROCS rigid-body invariance check:** max `|ΔComboT|` across all reference pairs before vs. after superposition = **`0.00e+00`**.
- **Scope caveat:** Rigid-body superposition makes `reference_recommended.sdf` / `reference_aligned.pdb` directly inspectable in 3D viewers (Mol*/PyMOL), showing the internal torsional/ring-pucker diversity of the `K`-pose bank. It is **not** a shared rigid pharmacophore frame used by ROCS during RL: `ComboROCSScorer` aligns each generated candidate independently onto each of the `K` poses in a rotation/translation-invariant inertial frame.

### Panel B — Candidate `C` & Stereoisomer Policy at `K = 4`

| `C` | Policy | `2D Self p25 / mean` (`I=4`) | `2D Self` (`I=all`) | `Prior p90` | **`Margin`** | `Chiral Δ(2−0)` | Mean Confs | Est. `100ep` (`ns=5k`, `16c`) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `per_iso` | `1.545 / 1.581` | `1.581` | `0.765` | **`+0.780`** | `+0.064` | `1.8` | `3.26 h` |
| `3` | `per_iso` | `1.796 / 1.855` | `1.855` | `0.772` | **`+1.023`** | `+0.064` | `5.2` | `9.20 h` |
| `5` | `per_iso` | `1.805 / 1.859` | `1.859` | `0.804` | **`+1.001`** | `+0.050` | `8.3` | `14.72 h` |
| `10` | `per_iso` | `1.817 / 1.873` | `1.873` | `0.814` | **`+1.004`** | `+0.050` | `15.5` | `27.35 h` |
| `15` | `per_iso` | `1.861 / 1.889` | `1.889` | `0.814` | **`+1.048`** | `+0.052` | `22.1` | `39.03 h` |
| `20` | `per_iso` | `1.861 / 1.889` | `1.889` | `0.814` | **`+1.048`** | `+0.050` | `28.4` | `50.31 h` |
| `30` | `per_iso` | `1.861 / 1.889` | `1.889` | `0.816` | **`+1.046`** | `+0.052` | `40.0` | `70.69 h` |
| `1` | `eq_tot` | `1.545 / 1.581` | `1.581` | `0.765` | **`+0.780`** | `+0.064` | `1.8` | `3.26 h` |
| `3` | `eq_tot` | `1.545 / 1.581` | `1.581` | `0.772` | **`+0.772`** | `+0.040` | `2.8` | `5.02 h` |
| `5` | `eq_tot` | `1.783 / 1.772` | `1.772` | `0.790` | **`+0.993`** | `+0.024` | `4.2` | `7.47 h` |
| `10` | `eq_tot` | `1.796 / 1.855` | `1.855` | `0.814` | **`+0.982`** | `+0.033` | `7.8` | `13.76 h` |
| `15` | `eq_tot` | `1.805 / 1.859` | `1.859` | `0.814` | **`+0.991`** | `+0.035` | `11.2` | `19.74 h` |
| `20` | `eq_tot` | `1.805 / 1.859` | `1.859` | `0.814` | **`+0.991`** | `+0.037` | `14.1` | `24.91 h` |
| `30` | `eq_tot` | `1.817 / 1.873` | `1.873` | `0.816` | **`+1.002`** | `+0.034` | `19.9` | `35.28 h` |

## Estradiol (0 rotors, 5 chiral) (`slug: estradiol`)

- **Topology & Flexibility:** `N_HA = 20`, `N_R = 0`, `N_NARA = 11` (`N_ER = 2.2`) → PubChem3D `RMSD_pred = 0.6 Å` (`2` Taylor–Butina clusters from `250` pure `ETKDGv3` embeds).
- **Stereochemistry:** `5` stereocenters (`0` unassigned; `2^n = 32`).
- **Recommended RL Settings:** **`K = 1`**, **`C = 5 / isomer`**, **`I = 4`**, `equalize_stereo_confs = False`.
  - *K rationale:* coverage-and-RMSD criterion met at K=1 (cov=99.2% >= 80%, p90_RMSD=0.51 A <= 1.00 A)
  - *C rationale:* smallest C >= 5 within 0.02 of signal_to_decoy_margin peak (0.725 vs peak 0.725 in C <= 20)
- **Ready-to-Run Local RL:** `python -m _david.code.rl --profile estradiol --tag estradiol_prod`

### Chemistry & Sampling Warnings

- **Warning:** STEREO_ENUMERATION_CAP: 5 chiral centers (32 stereoisomers) exceed max_isomers=4 (measured I=all vs I=4 self-recovery gap: +0.049 ComboT); stereo-blind 2D SMILES candidates cannot enumerate every stereoisomer without raising max_isomers.
- **Warning:** RIGID_QUERY: N_R=0 with only 2 Butina cluster(s) at RMSD_pred=0.6 A; K=1 suffices without wasted alignments.

### Panel A — Reference Bank `K` & Selection Method (`Held-Out Query Self-Recovery`)

| `K` | Butina `Cov %` | Butina `p10 / mean ComboT` | Butina `p90 RMSD` | Populated-MaxMin `p10 / mean` | `UFF-min` vs `ETKDG` (mismatch) |
|---:|---:|---:|---:|---:|---:|
| `1` | `99.2%` | `1.710 / 1.817` | `0.51 Å` | `1.710 / 1.817` | `1.705 / 1.797` |
| `2` | `100.0%` | `1.722 / 1.828` | `0.50 Å` | `1.722 / 1.828` | `1.705 / 1.797` |
| `3` | `100.0%` | `1.722 / 1.828` | `0.50 Å` | `1.722 / 1.828` | `1.705 / 1.797` |
| `4` | `100.0%` | `1.722 / 1.828` | `0.50 Å` | `1.722 / 1.828` | `1.705 / 1.797` |
| `6` | `100.0%` | `1.722 / 1.828` | `0.50 Å` | `1.722 / 1.828` | `1.705 / 1.797` |
| `8` | `100.0%` | `1.722 / 1.828` | `0.50 Å` | `1.722 / 1.828` | `1.705 / 1.797` |

- **Populated-Basin MaxMin clusters (1-based rank / pool %):** `[(1, 99.2), (2, 0.8)]` (zero singletons).
- **2×2 Conformer Symmetry (`K=1`, `ETKDG → UFF` shift `mean 0.36 Å`, `max 0.53 Å`):** `Butina→ETKDG = 1.859`, `UFF→UFF = 1.999`, mismatched `UFF→ETKDG = 1.827` / `Butina→UFF = 1.919`.

### Panel B — Candidate `C` & Stereoisomer Policy at `K = 1`

| `C` | Policy | `2D Self p25 / mean` (`I=4`) | `2D Self` (`I=all`) | `Prior p90` | **`Margin`** | `Chiral Δ(2−0)` | Mean Confs | Est. `100ep` (`ns=5k`, `16c`) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `per_iso` | `1.605 / 1.656` | `1.728` | `0.919` | **`+0.686`** | `-0.001` | `1.8` | `0.62 h` |
| `3` | `per_iso` | `1.627 / 1.691` | `1.769` | `0.966` | **`+0.662`** | `+0.009` | `5.2` | `1.75 h` |
| `5` | `per_iso` | `1.691 / 1.722` | `1.771` | `0.966` | **`+0.725`** | `+0.007` | `8.3` | `2.80 h` |
| `10` | `per_iso` | `1.691 / 1.725` | `1.791` | `0.966` | **`+0.725`** | `+0.011` | `15.5` | `5.20 h` |
| `15` | `per_iso` | `1.691 / 1.725` | `1.791` | `0.966` | **`+0.725`** | `+0.014` | `22.1` | `7.42 h` |
| `20` | `per_iso` | `1.691 / 1.728` | `1.795` | `0.966` | **`+0.725`** | `+0.013` | `28.4` | `9.57 h` |
| `30` | `per_iso` | `1.691 / 1.728` | `1.813` | `0.966` | **`+0.725`** | `+0.013` | `40.0` | `13.44 h` |
| `1` | `eq_tot` | `1.605 / 1.656` | `1.728` | `0.919` | **`+0.686`** | `-0.001` | `1.8` | `0.62 h` |
| `3` | `eq_tot` | `1.605 / 1.656` | `1.728` | `0.962` | **`+0.643`** | `-0.021` | `2.8` | `0.96 h` |
| `5` | `eq_tot` | `1.605 / 1.656` | `1.728` | `0.966` | **`+0.640`** | `-0.017` | `4.2` | `1.42 h` |
| `10` | `eq_tot` | `1.627 / 1.691` | `1.728` | `0.966` | **`+0.662`** | `-0.015` | `7.8` | `2.62 h` |
| `15` | `eq_tot` | `1.627 / 1.691` | `1.728` | `0.966` | **`+0.662`** | `-0.009` | `11.2` | `3.75 h` |
| `20` | `eq_tot` | `1.691 / 1.722` | `1.739` | `0.966` | **`+0.725`** | `-0.009` | `14.1` | `4.74 h` |
| `30` | `eq_tot` | `1.691 / 1.722` | `1.769` | `0.966` | **`+0.725`** | `+0.001` | `19.9` | `6.71 h` |

## Imatinib (7 rotors, 0 chiral) (`slug: imatinib`)

- **Topology & Flexibility:** `N_HA = 37`, `N_R = 7`, `N_NARA = 6` (`N_ER = 8.2`) → PubChem3D `RMSD_pred = 1.0 Å` (`48` Taylor–Butina clusters from `250` pure `ETKDGv3` embeds).
- **Stereochemistry:** `0` stereocenters (`0` unassigned; `2^n = 1`).
- **Recommended RL Settings:** **`K = 6`**, **`C = 5 / isomer`**, **`I = 4`**, `equalize_stereo_confs = False`.
  - *K rationale:* flexible-query Pareto elbow at K=6 (cov=60.4%, p10=0.930, p90_RMSD=2.04 A; marginal p10 gain < 0.025/ref)
  - *C rationale:* smallest C >= 5 within 0.02 of signal_to_decoy_margin peak (1.060 vs peak 1.076 in C <= 20)
- **Ready-to-Run Local RL:** `python -m _david.code.rl --profile imatinib --tag imatinib_prod`

### Chemistry & Sampling Warnings

- **Warning:** HIGH_FLEXIBILITY_QUERY: N_R=7, N_ER=8.2 (exponential conformational space, Borodina 2007); requires larger K (6-8) and/or coarsened RMSD cutoff.

### Panel A — Reference Bank `K` & Selection Method (`Held-Out Query Self-Recovery`)

| `K` | Butina `Cov %` | Butina `p10 / mean ComboT` | Butina `p90 RMSD` | Populated-MaxMin `p10 / mean` | `UFF-min` vs `ETKDG` (mismatch) |
|---:|---:|---:|---:|---:|---:|
| `1` | `20.8%` | `0.745 / 1.137` | `2.60 Å` | `0.745 / 1.137` | `0.462 / 0.533` |
| `2` | `32.8%` | `0.833 / 1.226` | `2.21 Å` | `0.908 / 1.190` | `0.488 / 0.557` |
| `3` | `43.6%` | `0.851 / 1.271` | `2.08 Å` | `0.915 / 1.199` | `0.488 / 0.557` |
| `4` | `50.4%` | `0.876 / 1.306` | `2.04 Å` | `0.932 / 1.234` | `0.620 / 0.743` |
| `6` | `60.4%` | `0.930 / 1.341` | `2.04 Å` | `1.018 / 1.266` | `0.798 / 0.928` |
| `8` | `66.4%` | `0.951 / 1.377` | `1.74 Å` | `1.049 / 1.348` | `0.835 / 1.011` |

- **Populated-Basin MaxMin clusters (1-based rank / pool %):** `[(1, 20.8), (11, 2.0), (12, 2.0), (6, 4.4), (10, 2.0), (9, 2.8), (7, 3.2), (2, 12.0)]` (zero singletons).
- **2×2 Conformer Symmetry (`K=4`, `ETKDG → UFF` shift `mean 1.18 Å`, `max 2.32 Å`):** `Butina→ETKDG = 1.356`, `UFF→UFF = 0.920`, mismatched `UFF→ETKDG = 0.769` / `Butina→UFF = 0.978`.

### 3D Reference Conformer Alignment & ROCS Invariance

- **Alignment (`mode = global`, anchor = Conformer `#1`, largest ring system = `6` heavy atoms):** raw unaligned heavy RMSD `[2.29, 12.51, 12.08, 3.62, 2.50] Å` → aligned symmetry-aware heavy RMSD `[1.78, 1.64, 1.99, 1.31, 1.66] Å` (ring-core RMSD `[0.72, 0.63, 0.99, 0.29, 0.46] Å`; max internal distance error `7.11e-15 Å`).
- **ROCS rigid-body invariance check:** max `|ΔComboT|` across all reference pairs before vs. after superposition = **`0.00e+00`**.
- **Scope caveat:** Rigid-body superposition makes `reference_recommended.sdf` / `reference_aligned.pdb` directly inspectable in 3D viewers (Mol*/PyMOL), showing the internal torsional/ring-pucker diversity of the `K`-pose bank. It is **not** a shared rigid pharmacophore frame used by ROCS during RL: `ComboROCSScorer` aligns each generated candidate independently onto each of the `K` poses in a rotation/translation-invariant inertial frame.

### Panel B — Candidate `C` & Stereoisomer Policy at `K = 6`

| `C` | Policy | `2D Self p25 / mean` (`I=4`) | `2D Self` (`I=all`) | `Prior p90` | **`Margin`** | `Chiral Δ(2−0)` | Mean Confs | Est. `100ep` (`ns=5k`, `16c`) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| `1` | `per_iso` | `1.618 / 1.591` | `1.591` | `0.666` | **`+0.953`** | `-0.004` | `1.8` | `3.57 h` |
| `3` | `per_iso` | `1.762 / 1.794` | `1.794` | `0.701` | **`+1.061`** | `-0.007` | `5.2` | `10.10 h` |
| `5` | `per_iso` | `1.777 / 1.818` | `1.818` | `0.717` | **`+1.060`** | `-0.006` | `8.3` | `16.16 h` |
| `10` | `per_iso` | `1.777 / 1.836` | `1.836` | `0.742` | **`+1.035`** | `-0.022` | `15.5` | `30.02 h` |
| `15` | `per_iso` | `1.781 / 1.837` | `1.837` | `0.754` | **`+1.027`** | `-0.029` | `22.1` | `42.84 h` |
| `20` | `per_iso` | `1.830 / 1.851` | `1.851` | `0.754` | **`+1.076`** | `-0.029` | `28.4` | `55.23 h` |
| `30` | `per_iso` | `1.830 / 1.851` | `1.851` | `0.768` | **`+1.062`** | `-0.027` | `40.0` | `77.60 h` |
| `1` | `eq_tot` | `1.618 / 1.591` | `1.591` | `0.666` | **`+0.953`** | `-0.004` | `1.8` | `3.57 h` |
| `3` | `eq_tot` | `1.762 / 1.794` | `1.794` | `0.688` | **`+1.073`** | `-0.029` | `2.8` | `5.51 h` |
| `5` | `eq_tot` | `1.777 / 1.818` | `1.818` | `0.701` | **`+1.077`** | `-0.034` | `4.2` | `8.19 h` |
| `10` | `eq_tot` | `1.777 / 1.836` | `1.836` | `0.722` | **`+1.056`** | `-0.037` | `7.8` | `15.11 h` |
| `15` | `eq_tot` | `1.781 / 1.837` | `1.837` | `0.746` | **`+1.034`** | `-0.044` | `11.2` | `21.67 h` |
| `20` | `eq_tot` | `1.830 / 1.851` | `1.851` | `0.754` | **`+1.076`** | `-0.034` | `14.1` | `27.34 h` |
| `30` | `eq_tot` | `1.830 / 1.851` | `1.851` | `0.761` | **`+1.069`** | `-0.039` | `19.9` | `38.72 h` |
