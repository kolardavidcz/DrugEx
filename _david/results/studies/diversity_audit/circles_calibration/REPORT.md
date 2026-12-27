> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `#Circles` & `#Scaffold-Circles` Hyperparameter Calibration Audit

## 1. External Ground-Truth Calibration (Part 1)

- **Papyrus prior null (`50,000` random pairs):** Folded `ECFP4-2048` `p99 = 0.2368` vs. Unfolded `ECFP4` `p99 = 0.2247`.
- **Bit-collision inflation (`folded - unfolded`):** mean `+0.01130`, `p99 = +0.04560`, max `+0.09739` (`85.7%` of pairs strictly higher when folded).

| Benchmark | Representation | ROC-AUC | Best `Tc*` (Youden $J$) | Max $J$ | TPR@`Tc*` | FPR@`Tc*` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `brancale_105_scaffold_family` | `ecfp4_2048` | `0.7954` | `0.200` | `0.4663` | `0.727` | `0.261` |
| `brancale_105_scaffold_family` | `ecfp4_unfold_bin` | `0.8007` | `0.200` | `0.4701` | `0.708` | `0.238` |
| `brancale_105_scaffold_family` | `ecfp6_2048` | `0.7866` | `0.150` | `0.4412` | `0.682` | `0.241` |
| `brancale_105_scaffold_family` | `fcfp4_2048` | `0.8257` | `0.275` | `0.5114` | `0.728` | `0.217` |
| `brancale_105_scaffold_family` | `murcko_2048` | `0.8359` | `0.350` | `0.5571` | `0.656` | `0.099` |
| `brancale_105_scaffold_family` | `murcko_unfold_bin` | `0.8425` | `0.350` | `0.5580` | `0.654` | `0.096` |
| `brancale_105_scaffold_family` | `genmurcko_2048` | `0.6186` | `0.800` | `0.2858` | `0.428` | `0.142` |
| `rl_same_murcko_vs_disjoint` | `ecfp4_2048` | `0.9583` | `0.250` | `0.7808` | `0.892` | `0.112` |
| `rl_same_fused_core_vs_disjoint` | `ecfp4_2048` | `0.8165` | `0.225` | `0.4726` | `0.654` | `0.181` |
| `rl_same_murcko_vs_disjoint` | `ecfp4_unfold_bin` | `0.9603` | `0.250` | `0.7864` | `0.878` | `0.092` |
| `rl_same_fused_core_vs_disjoint` | `ecfp4_unfold_bin` | `0.8122` | `0.200` | `0.4646` | `0.713` | `0.248` |
| `rl_same_murcko_vs_disjoint` | `ecfp6_2048` | `0.9508` | `0.175` | `0.7559` | `0.905` | `0.149` |
| `rl_same_fused_core_vs_disjoint` | `ecfp6_2048` | `0.8127` | `0.175` | `0.4763` | `0.625` | `0.149` |
| `rl_same_murcko_vs_disjoint` | `fcfp4_2048` | `0.9674` | `0.375` | `0.8097` | `0.883` | `0.073` |
| `rl_same_fused_core_vs_disjoint` | `fcfp4_2048` | `0.7739` | `0.300` | `0.4027` | `0.623` | `0.221` |
| `rl_same_fused_core_vs_disjoint` | `murcko_2048` | `0.8374` | `0.275` | `0.5099` | `0.697` | `0.187` |
| `rl_same_fused_core_vs_disjoint` | `murcko_unfold_bin` | `0.8379` | `0.250` | `0.5109` | `0.753` | `0.242` |
| `rl_same_fused_core_vs_disjoint` | `genmurcko_2048` | `0.7624` | `0.450` | `0.3793` | `0.591` | `0.212` |

## 2. Model-Ranking Stability & `K=4` vs. `K=1` Trap Separation (Part 2)

| Metric (Mode B Clean) | Flagship `K=4` opt | `K=4` unopt | `K=1` opt trap | `K=4 / K=1` | `PRCD` 3-seed | `PRTD` 3-seed | Kendall $\tau$ vs `ECFP4@0.40` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecfp4_2048_40` | `921` | `973` | `838` | **`1.10×`** | `920.7` | `855.7` | `1.000` |
| `ecfp4_2048_30` | `355` | `392` | `344` | **`1.03×`** | `368.3` | `343.0` | `0.787` |
| `ecfp4_2048_25` | `148` | `176` | `161` | **`0.92×`** | `158.3` | `152.3` | `0.658` |
| `ecfp4_unfold_bin_30` | `394` | `456` | `388` | **`1.01×`** | `411.3` | `387.0` | `0.797` |
| `ecfp4_unfold_bin_25` | `179` | `223` | `191` | **`0.94×`** | `198.3` | `186.3` | `0.667` |
| `unique_bm` | `1691` | `1680` | `1558` | **`1.08×`** | `1677.0` | `1620.0` | `0.744` |
| `murcko_unfold_bin_40` | `467` | `490` | `404` | **`1.16×`** | `465.3` | `433.0` | `0.718` |
| `murcko_unfold_bin_50` | `820` | `828` | `683` | **`1.20×`** | `789.3` | `732.7` | `0.795` |
| `genmurcko_2048_60` | `230` | `217` | `205` | **`1.12×`** | `212.7` | `192.7` | `0.769` |

## 3. Greedy Order Sensitivity (Part 3 — 20 Random Shuffles × 6 Representative Arms)

- Max random-shuffle CV across all 36 `(run, metric)` cells: **`6.34%`** (median `1.58%`).
- Median `ROCS-descending` relative bias vs. 20-shuffle mean: **`-1.45%`** (range `[-8.45%, +2.68%]`).

![Calibration and Sensitivity](fig1_circles_calibration_and_sensitivity.png)

## 4. Full-Campaign Sweep Across All 285 Complete Runs (Stage 2)

- Mode B rank correlation across all `285` runs: `ECFP4@0.40 ↔ Unfolded@0.30` Kendall $\tau = 0.817$ (Spearman $\rho = 0.929$); `ECFP4@0.40 ↔ Scaf@0.40` Kendall $\tau = 0.858$; `Unfolded@0.30 ↔ Scaf@0.40` Kendall $\tau = 0.851$.
- Across `QED+` runs (`n = 152`): median `B_scaf_bm_unfold_40` for `K=4` (`199`) vs. `K=1` (`377`); median sidechain-inflation index `B_c_ecfp4_40 / B_scaf_bm_unfold_40` = `1.84×`.

### Top 10 `QED+` Runs by Mode B Clean `Unfolded ECFP4 @ 0.30` (Renz 2024)

| Run | Scheme | Opt | K/C | `ε` | `ECFP4@0.40` | `Unfold@0.30` | `ECFP4@0.25` | `Scaf@0.40` | `GenScaf@0.60` | Top-20 ROCS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261112_0918_w_e05q1` | `WS` | `opt` | `K4/C20` | `0.05` | `849` | **`528`** | `230` | **`449`** | `212` | `1.032` |
| `20261112_2320_wso_e05c20q1` | `WS` | `opt` | `K1/C20` | `0.05` | `879` | **`521`** | `219` | **`481`** | `217` | `1.089` |
| `20261112_2318_wso_e10c20q1` | `WS` | `opt` | `K1/C20` | `0.1` | `751` | **`520`** | `263` | **`461`** | `203` | `1.001` |
| `20261111_0521_w_e05q1` | `WS` | `opt` | `K4/C20` | `0.05` | `794` | **`508`** | `221` | **`499`** | `211` | `1.078` |
| `20261112_1654_wcm_e05ffq1` | `WS` | `opt` | `K1/C20` | `0.05` | `766` | **`490`** | `233` | **`445`** | `207` | `1.041` |
| `20261112_2244_wcw_e05s50q1` | `WS` | `opt` | `K1/C20` | `0.05` | `799` | **`489`** | `216` | **`469`** | `212` | `0.942` |
| `20261112_2344_wsu_e05c30q1` | `WS` | `raw` | `K4/C30` | `0.05` | `783` | **`488`** | `222` | **`395`** | `167` | `1.074` |
| `20261112_2109_wcm_e10ffq1` | `WS` | `opt` | `K1/C20` | `0.1` | `704` | **`488`** | `239` | **`417`** | `204` | `0.988` |
| `20261111_0445_p_m1e10r1c10q1` | `PRCD` | `opt` | `K1/C10` | `0.1` | `1019` | **`482`** | `191` | **`476`** | `211` | `1.075` |
| `20261112_2328_wsu_e05c20q1` | `WS` | `raw` | `K4/C20` | `0.05` | `737` | **`481`** | `227` | **`455`** | `203` | `1.061` |

![Full 285-run sweep](fig2_full_campaign_285runs_circles_vs_scaffolds.png)
