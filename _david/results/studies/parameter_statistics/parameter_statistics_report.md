> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Supervisor-Grade Parameter Statistics & Blind-Spot Audit (NMNAT2 / DrugEx Campaign)

## 1. Epistemic Scope & Statistical Methodology

- **Dataset audited:** `315` complete 5,000-molecule RL runs (`verdict != pilot`) under human **NMNAT2 (`UniProt Q9BZQ4`)** / EGCG receptor-free 3D scaffold hopping (Papyrus `SequenceRNN`, `70` epochs), collapsed to **`293` unique `(config, seed)` runs** after merging `22` exact duplicate `(config, seed)` rerun group(s) so sample sizes are never inflated by pseudo-replication.
- **Why molecule-level $p$-values ($N = 5{,}000$) are forbidden here:** Comparing 5,000 generated molecules from Run A against 5,000 from Run B tests only sampling noise of two *fixed* trained weights, not RL training variance. All inference below operates strictly at the **run/config level**:
  1. **Empirical Seed-Noise Calibration:** Pooled within-config standard deviation ($\hat{\sigma}_{\text{seed}}$) across all 5 multi-seed blocks ($n = 3$–$5$ independent seeds, total $df = 16$). Two independent single-seed runs must differ by $> 2\sqrt{2}\,\hat{\sigma}_{\text{seed}} \approx 2.83\,\hat{\sigma}_{\text{seed}}$ to exceed 95% seed-noise separation.
  2. **True Multi-Seed Tests:** Exact all-combinations two-sided permutation tests ($\binom{10}{5} = 252$ or $\binom{8}{3} = 56$ splits) + Mann-Whitney $U$ + Hedges' $g$.
  3. **Exact Ceteris-Paribus Matched-Block Contrasts:** Multi-seed configs are first averaged to weight 1 per unique config cell; pairs match 100% identically on every other axis; tested with exact two-sided Wilcoxon signed-rank, exact sign test, Hodges-Lehmann median shift ($\hat{\Delta}_{\text{HL}}$), 10,000-resample bootstrap 95% CI, and Benjamini-Hochberg FDR $q$ within each contrast family.
  4. **Cross-Oracle Guard:** Self-scored `rocs_median` across incompatible oracles (`minimize=True` vs `False`, different `color_ff`, different `alignment_shape_weight`, or modified Tversky vs `1:1` TanimotoCombo) is explicitly tagged `Tier 3 (Oracle-Confounded)`.

### Strict Evidence Tiers
- **Tier 1 (Established — Definitely True within tested protocol):** Matched across $\ge 8$ exact ceteris-paribus blocks with BH-FDR $q < 0.05$ and $\ge 80\%$ directional consistency, OR exact multi-seed permutation $p < 0.05$ with $|\Delta| > 2\hat{\sigma}_{\text{seed}}$, and NOT oracle-confounded.
- **Tier 2 (Directional Signal / Context-Dependent Trade-Off):** Consistent direction or real multi-objective trade-off where $q \in [0.05, 0.15)$ or $3 \le n_{\text{pairs}} < 8$ with $|\Delta| > 2\hat{\sigma}_{\text{seed}}$ (cannot be stated as universally superior without specifying objective preference or adding replicate seeds).
- **Tier 3 (Unproven / Seed Noise / Oracle-Confounded — DO NOT CLAIM):** Within seed noise ($q \ge 0.15$ or single-seed $|\Delta| \le 2.83\,\hat{\sigma}_{\text{seed}}$) or confounded by differing reward scales.

## 2. Empirical RL Seed-Noise Floor (5 Multi-Seed Blocks, $df = 16$)

| metric | df | sd_seed | 2_sigma_seed | single_seed_diff_thresh_2.83s |
| --- | --- | --- | --- | --- |
| desired | 16 | 0.02844 | 0.05688 | 0.08044 |
| unique | 16 | 0.0105 | 0.02101 | 0.02971 |
| rocs_median | 16 | 0.0125 | 0.025 | 0.03536 |
| circles_unfolded_desired | 16 | 32.59303 | 65.18606 | 92.18701 |
| scaffold_circles_desired | 16 | 43.48008 | 86.96016 | 122.98023 |
| internal_div | 16 | 0.00434 | 0.00869 | 0.01229 |
| pains_ab_pct | 16 | 1.8503 | 3.7006 | 5.23344 |
| brenk_pct | 16 | 1.28669 | 2.57338 | 3.63932 |
| clean_desired | 16 | 0.02276 | 0.04552 | 0.06438 |
| mw_median | 16 | 3.47968 | 6.95936 | 9.84203 |
| hac_median | 16 | 0.51235 | 1.0247 | 1.44914 |
| hours | 16 | 1.58679 | 3.17359 | 4.48813 |

## 3. Regime Stability: Mode Collapse & Unlearned Rates (`scheme × epsilon`)

- **PRCD collapse cliff (`ε ≤ 0.02` vs `ε ≥ 0.05`):** `84/86` (97.7%) collapsed/concentrated at `ε ≤ 0.02` vs **`6/96` (6.2%)** at `ε ≥ 0.05` (exact Fisher $p = 1.23e-41$ — **Tier 1**).
- **PRTD collapse cliff (`ε ≤ 0.02` vs `ε ≥ 0.05`):** `12/12` (100.0%) collapsed/concentrated at `ε ≤ 0.02` vs **`1/17` (5.9%)** at `ε ≥ 0.05` (exact Fisher $p = 2.51e-07$ — **Tier 1**).
- **WS unlearned cliff (`ε = 0.10` vs `ε = 0.20`):** `6/20` (30.0%) unlearned at `ε = 0.10` vs **`11/14` (78.6%)** at `ε = 0.20` (exact Fisher $p = 1.34e-02$ — **Tier 1**).

| scheme | epsilon | n_runs | clean | clean_pct | clean_ci95 | collapsed_or_conc | coll_pct | coll_ci95 | unlearned | unlrn_pct | unlrn_ci95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRCD | 0.0 | 46 | 0 | 0.0 | [0.0, 7.7] | 46 | 100.0 | [92.3, 100.0] | 0 | 0.0 | [0.0, 7.7] |
| PRCD | 0.02 | 40 | 2 | 5.0 | [1.4, 16.5] | 38 | 95.0 | [83.5, 98.6] | 0 | 0.0 | [0.0, 8.8] |
| PRCD | 0.05 | 48 | 42 | 87.5 | [75.3, 94.1] | 6 | 12.5 | [5.9, 24.7] | 0 | 0.0 | [0.0, 7.4] |
| PRCD | 0.1 | 48 | 48 | 100.0 | [92.6, 100.0] | 0 | 0.0 | [0.0, 7.4] | 0 | 0.0 | [0.0, 7.4] |
| PRTD | 0.0 | 6 | 0 | 0.0 | [0.0, 39.0] | 6 | 100.0 | [61.0, 100.0] | 0 | 0.0 | [0.0, 39.0] |
| PRTD | 0.02 | 6 | 0 | 0.0 | [0.0, 39.0] | 6 | 100.0 | [61.0, 100.0] | 0 | 0.0 | [0.0, 39.0] |
| PRTD | 0.05 | 6 | 5 | 83.3 | [43.6, 97.0] | 1 | 16.7 | [3.0, 56.4] | 0 | 0.0 | [0.0, 39.0] |
| PRTD | 0.1 | 11 | 11 | 100.0 | [74.1, 100.0] | 0 | 0.0 | [0.0, 25.9] | 0 | 0.0 | [0.0, 25.9] |
| WS | 0.0 | 10 | 10 | 100.0 | [72.2, 100.0] | 0 | 0.0 | [0.0, 27.8] | 0 | 0.0 | [0.0, 27.8] |
| WS | 0.02 | 16 | 16 | 100.0 | [80.6, 100.0] | 0 | 0.0 | [0.0, 19.4] | 0 | 0.0 | [0.0, 19.4] |
| WS | 0.05 | 22 | 22 | 100.0 | [85.1, 100.0] | 0 | 0.0 | [0.0, 14.9] | 0 | 0.0 | [0.0, 14.9] |
| WS | 0.1 | 20 | 14 | 70.0 | [48.1, 85.5] | 0 | 0.0 | [0.0, 16.1] | 6 | 30.0 | [14.5, 51.9] |
| WS | 0.2 | 14 | 3 | 21.4 | [7.6, 47.6] | 0 | 0.0 | [0.0, 21.5] | 11 | 78.6 | [52.4, 92.4] |

## 4. True Multi-Seed Replicate Comparisons (`n = 3–5` Independent Seeds)

| comparison | metric | n_A | n_B | mean_A | sd_A | mean_B | sd_B | delta_A_minus_B | delta_in_sigma_seed | hedges_g | p_perm_exact | p_mannwhitney | q_bh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C: 20 vs 10 (PRCD, K=4) | desired | 5 | 5 | 0.63584 | 0.01724 | 0.63652 | 0.01252 | -0.00068 | -0.02 | -0.04 | 0.89683 | 0.84127 | 0.9688 |
| C: 20 vs 10 (PRCD, K=4) | rocs_median | 5 | 5 | 0.8767 | 0.00653 | 0.8682 | 0.00642 | 0.0085 | 0.68 | 1.19 | 0.07143 | 0.07491 | 0.25211 |
| C: 20 vs 10 (PRCD, K=4) | circles_unfolded_desired | 5 | 5 | 523.64 | 30.66173 | 516.63 | 34.01142 | 7.01 | 0.22 | 0.2 | 0.7381 | 1.0 | 0.86835 |
| C: 20 vs 10 (PRCD, K=4) | scaffold_circles_desired | 5 | 5 | 576.64 | 31.03541 | 598.33 | 58.67873 | -21.69 | -0.5 | -0.42 | 0.49206 | 0.54762 | 0.7483 |
| C: 20 vs 10 (PRCD, K=4) | pains_ab_pct | 5 | 5 | 3.14894 | 0.9806 | 3.11017 | 0.94546 | 0.03877 | 0.02 | 0.04 | 0.93651 | 0.84127 | 0.9688 |
| C: 20 vs 10 (PRCD, K=4) | brenk_pct | 5 | 5 | 13.03118 | 0.9673 | 13.51789 | 1.15537 | -0.48671 | -0.38 | -0.41 | 0.46825 | 0.42063 | 0.7483 |
| C: 20 vs 10 (PRCD, K=4) | hours | 5 | 5 | 17.9 | 0.55678 | 13.74 | 1.08305 | 4.16 | 2.62 | 4.36 | 0.00794 | 0.01193 | 0.1191 |
| K: 4 vs 1 (PRCD, C=10) | desired | 5 | 5 | 0.63652 | 0.01252 | 0.62152 | 0.04813 | 0.015 | 0.53 | 0.39 | 0.49206 | 0.84127 | 0.7483 |
| K: 4 vs 1 (PRCD, C=10) | rocs_median | 5 | 5 | 0.8682 | 0.00642 | 0.823 | 0.02009 | 0.0452 | 3.62 | 2.74 | 0.00794 | 0.00794 | 0.1191 |
| K: 4 vs 1 (PRCD, C=10) | circles_unfolded_desired | 5 | 5 | 516.63 | 34.01142 | 543.19 | 36.42793 | -26.56 | -0.81 | -0.68 | 0.27778 | 0.42063 | 0.55556 |
| K: 4 vs 1 (PRCD, C=10) | scaffold_circles_desired | 5 | 5 | 598.33 | 58.67873 | 529.27 | 39.29206 | 69.06 | 1.59 | 1.25 | 0.06349 | 0.09524 | 0.25211 |
| K: 4 vs 1 (PRCD, C=10) | pains_ab_pct | 5 | 5 | 3.11017 | 0.94546 | 4.60263 | 2.47008 | -1.49245 | -0.81 | -0.72 | 0.22222 | 0.22222 | 0.51147 |
| K: 4 vs 1 (PRCD, C=10) | brenk_pct | 5 | 5 | 13.51789 | 1.15537 | 13.4497 | 1.58781 | 0.06819 | 0.05 | 0.04 | 0.93651 | 1.0 | 0.9688 |
| K: 4 vs 1 (PRCD, C=10) | hours | 5 | 5 | 13.74 | 1.08305 | 14.42 | 2.69759 | -0.68 | -0.43 | -0.3 | 0.60317 | 1.0 | 0.8004 |
| K=4,C=20 vs K=1,C=10 (PRCD) | desired | 5 | 5 | 0.63584 | 0.01724 | 0.62152 | 0.04813 | 0.01432 | 0.5 | 0.36 | 0.56349 | 0.84127 | 0.78627 |
| K=4,C=20 vs K=1,C=10 (PRCD) | rocs_median | 5 | 5 | 0.8767 | 0.00653 | 0.823 | 0.02009 | 0.0537 | 4.3 | 3.25 | 0.00794 | 0.00794 | 0.1191 |
| K=4,C=20 vs K=1,C=10 (PRCD) | circles_unfolded_desired | 5 | 5 | 523.64 | 30.66173 | 543.19 | 36.42793 | -19.55 | -0.6 | -0.52 | 0.38889 | 0.42063 | 0.68628 |
| K=4,C=20 vs K=1,C=10 (PRCD) | scaffold_circles_desired | 5 | 5 | 576.64 | 31.03541 | 529.27 | 39.29206 | 47.37 | 1.09 | 1.21 | 0.07143 | 0.09524 | 0.25211 |
| K=4,C=20 vs K=1,C=10 (PRCD) | pains_ab_pct | 5 | 5 | 3.14894 | 0.9806 | 4.60263 | 2.47008 | -1.45368 | -0.79 | -0.7 | 0.24603 | 0.30952 | 0.52721 |
| K=4,C=20 vs K=1,C=10 (PRCD) | brenk_pct | 5 | 5 | 13.03118 | 0.9673 | 13.4497 | 1.58781 | -0.41852 | -0.33 | -0.29 | 0.62698 | 0.69048 | 0.8004 |
| K=4,C=20 vs K=1,C=10 (PRCD) | hours | 5 | 5 | 17.9 | 0.55678 | 14.42 | 2.69759 | 3.48 | 2.19 | 1.61 | 0.02381 | 0.03175 | 0.17858 |
| PRTD(min) vs PRCD (K=4,C=20) | desired | 3 | 5 | 0.62467 | 0.02836 | 0.63584 | 0.01724 | -0.01117 | -0.39 | -0.45 | 0.51786 | 0.57143 | 0.7483 |
| PRTD(min) vs PRCD (K=4,C=20) | rocs_median | 3 | 5 | 0.87467 | 0.00907 | 0.8767 | 0.00653 | -0.00203 | -0.16 | -0.24 | 0.71429 | 0.57143 | 0.85715 |
| PRTD(min) vs PRCD (K=4,C=20) | circles_unfolded_desired | 3 | 5 | 476.08333 | 23.04286 | 523.64 | 30.66173 | -47.55667 | -1.46 | -1.46 | 0.07143 | 0.07143 | 0.25211 |
| PRTD(min) vs PRCD (K=4,C=20) | scaffold_circles_desired | 3 | 5 | 541.83333 | 39.44408 | 576.64 | 31.03541 | -34.80667 | -0.8 | -0.89 | 0.16071 | 0.25 | 0.41924 |
| PRTD(min) vs PRCD (K=4,C=20) | pains_ab_pct | 3 | 5 | 2.85171 | 0.65225 | 3.14894 | 0.9806 | -0.29723 | -0.16 | -0.29 | 0.625 | 0.78571 | 0.8004 |
| PRTD(min) vs PRCD (K=4,C=20) | brenk_pct | 3 | 5 | 13.13923 | 1.13902 | 13.03118 | 0.9673 | 0.10805 | 0.08 | 0.09 | 0.85714 | 0.78571 | 0.95238 |
| PRTD(min) vs PRCD (K=4,C=20) | hours | 3 | 5 | 22.16667 | 1.61658 | 17.9 | 0.55678 | 4.26667 | 2.69 | 3.57 | 0.01786 | 0.03571 | 0.15309 |
| PRTD(min) vs PRCD (K=1,C=10) | desired | 3 | 5 | 0.63733 | 0.01121 | 0.62152 | 0.04813 | 0.01581 | 0.56 | 0.35 | 0.625 | 1.0 | 0.8004 |
| PRTD(min) vs PRCD (K=1,C=10) | rocs_median | 3 | 5 | 0.836 | 0.01389 | 0.823 | 0.02009 | 0.013 | 1.04 | 0.62 | 0.375 | 0.29383 | 0.68182 |
| PRTD(min) vs PRCD (K=1,C=10) | circles_unfolded_desired | 3 | 5 | 503.16667 | 33.46111 | 543.19 | 36.42793 | -40.02333 | -1.23 | -0.98 | 0.17857 | 0.25 | 0.44643 |
| PRTD(min) vs PRCD (K=1,C=10) | scaffold_circles_desired | 3 | 5 | 476.76667 | 40.83859 | 529.27 | 39.29206 | -52.50333 | -1.21 | -1.15 | 0.14286 | 0.25 | 0.40817 |
| PRTD(min) vs PRCD (K=1,C=10) | pains_ab_pct | 3 | 5 | 8.98509 | 3.32414 | 4.60263 | 2.47008 | 4.38246 | 2.37 | 1.37 | 0.07143 | 0.07143 | 0.25211 |
| PRTD(min) vs PRCD (K=1,C=10) | brenk_pct | 3 | 5 | 11.71337 | 1.53749 | 13.4497 | 1.58781 | -1.73633 | -1.35 | -0.96 | 0.21429 | 0.25 | 0.51147 |
| PRTD(min) vs PRCD (K=1,C=10) | hours | 3 | 5 | 16.4 | 0.1 | 14.42 | 2.69759 | 1.98 | 1.25 | 0.78 | 0.32143 | 0.78571 | 0.62212 |

## 5. Tier 1 — Statistically Established Matched-Block Contrasts (`n_pairs >= 8, q_BH < 0.05, >=80% wins`)

| contrast | metric | n_pairs | wins_A | wins_B | median_A | median_B | hl_shift_A_minus_B | ci95_lo | ci95_hi | p_wilcoxon | q_bh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| color_ff: fdef vs default | hours | 28 | 4 | 24 | 14.05 | 18.2 | -5.525 | -7.0 | -2.175 | 1.5e-05 | 0.00054 |
| color_ff: fdef vs oe_mills_dean | desired | 22 | 18 | 4 | 0.4405 | 0.3539 | 0.04485 | 0.0127 | 0.07495 | 0.000809 | 0.005825 |
| epsilon(PRCD): 0.02 vs 0.00 | desired | 26 | 25 | 1 | 0.5508 | 0.3776 | 0.1454 | 0.0932 | 0.1802 | 0.0 | 0.0 |
| epsilon(PRCD): 0.02 vs 0.00 | unique | 26 | 25 | 1 | 0.5831 | 0.4172 | 0.1502 | 0.1155 | 0.1804 | 0.0 | 0.0 |
| epsilon(PRCD): 0.02 vs 0.00 | circles_unfolded_desired | 26 | 26 | 0 | 52.325 | 27.875 | 25.9 | 19.75 | 31.35 | 0.0 | 0.0 |
| epsilon(PRCD): 0.02 vs 0.00 | scaffold_circles_desired | 26 | 26 | 0 | 60.825 | 31.075 | 32.425 | 22.275 | 39.3 | 0.0 | 0.0 |
| epsilon(PRCD): 0.02 vs 0.00 | clean_desired | 26 | 22 | 4 | 0.4197 | 0.2356 | 0.1403 | 0.0612 | 0.2029 | 2.7e-05 | 4.5e-05 |
| epsilon(PRCD): 0.02 vs 0.00 | hours | 20 | 16 | 4 | 12.25 | 11.65 | 1.7 | 0.8 | 2.3 | 0.005103 | 0.00662 |
| epsilon(PRCD): 0.05 vs 0.02 | desired | 28 | 28 | 0 | 0.6767 | 0.5508 | 0.13525 | 0.09775 | 0.1651 | 0.0 | 0.0 |
| epsilon(PRCD): 0.05 vs 0.02 | unique | 28 | 28 | 0 | 0.7503 | 0.5833 | 0.17225 | 0.1417 | 0.1994 | 0.0 | 0.0 |
| epsilon(PRCD): 0.05 vs 0.02 | circles_unfolded_desired | 28 | 28 | 0 | 156.925 | 52.65 | 97.225 | 86.0 | 116.35 | 0.0 | 0.0 |
| epsilon(PRCD): 0.05 vs 0.02 | scaffold_circles_desired | 28 | 27 | 1 | 183.525 | 60.825 | 114.74375 | 92.275 | 137.7375 | 0.0 | 0.0 |
| epsilon(PRCD): 0.05 vs 0.02 | internal_div | 28 | 26 | 2 | 0.7468 | 0.6613 | 0.09033 | 0.066 | 0.12065 | 0.0 | 0.0 |
| epsilon(PRCD): 0.05 vs 0.02 | clean_desired | 28 | 24 | 3 | 0.5267 | 0.4144 | 0.11715 | 0.0848 | 0.1499 | 6e-06 | 1.2e-05 |
| epsilon(PRCD): 0.05 vs 0.02 | rocs_median | 28 | 5 | 23 | 1.044 | 1.176 | -0.10988 | -0.1425 | -0.0655 | 0.000425 | 0.000658 |
| epsilon(PRCD): 0.05 vs 0.02 | pains_ab_pct | 28 | 5 | 23 | 7.94108 | 15.31815 | -6.62115 | -11.09701 | -0.78458 | 0.000583 | 0.000874 |
| epsilon(PRCD): 0.05 vs 0.02 | hac_median | 28 | 2 | 17 | 27.5 | 29.5 | -1.0 | -1.5 | 0.0 | 0.000857 | 0.001247 |
| epsilon(PRCD): 0.10 vs 0.00 | desired | 26 | 26 | 0 | 0.7097 | 0.3776 | 0.28472 | 0.2406 | 0.3276 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | unique | 26 | 26 | 0 | 0.90824 | 0.4172 | 0.4832 | 0.45234 | 0.5316 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | rocs_median | 26 | 0 | 26 | 0.8875 | 1.1675 | -0.27365 | -0.3175 | -0.2305 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | circles_unfolded_desired | 26 | 26 | 0 | 542.07 | 27.875 | 509.875 | 471.375 | 543.75 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | scaffold_circles_desired | 26 | 26 | 0 | 600.94 | 31.075 | 554.2 | 505.7 | 593.6 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | internal_div | 26 | 26 | 0 | 0.83073 | 0.62315 | 0.21035 | 0.17335 | 0.2436 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | clean_desired | 26 | 26 | 0 | 0.4932 | 0.2356 | 0.2751 | 0.22508 | 0.3428 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | mw_median | 26 | 0 | 26 | 361.4105 | 418.13025 | -51.572 | -65.362 | -36.9249 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | hours | 22 | 22 | 0 | 14.31 | 11.65 | 3.71 | 2.02 | 4.8 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.00 | hac_median | 26 | 0 | 25 | 26.0 | 28.5 | -3.0 | -3.6 | -2.6 | 1.1e-05 | 2e-05 |
| epsilon(PRCD): 0.10 vs 0.00 | pains_ab_pct | 26 | 5 | 21 | 4.90375 | 18.92829 | -29.11565 | -51.03063 | -6.61217 | 1.6e-05 | 2.7e-05 |
| epsilon(PRCD): 0.10 vs 0.05 | circles_unfolded_desired | 28 | 28 | 0 | 542.07 | 156.925 | 390.2 | 336.935 | 430.9 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.05 | scaffold_circles_desired | 28 | 28 | 0 | 600.94 | 183.525 | 408.6625 | 337.2325 | 457.85 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.05 | internal_div | 28 | 28 | 0 | 0.83073 | 0.7468 | 0.08464 | 0.0648 | 0.1027 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.05 | mw_median | 28 | 2 | 26 | 362.4605 | 387.89875 | -24.41805 | -31.22075 | -16.7915 | 0.0 | 0.0 |
| epsilon(PRCD): 0.10 vs 0.05 | unique | 28 | 27 | 1 | 0.91162 | 0.7503 | 0.15161 | 0.13165 | 0.1713 | 4e-06 | 8e-06 |
| epsilon(PRCD): 0.10 vs 0.05 | rocs_median | 28 | 0 | 28 | 0.884 | 1.044 | -0.14845 | -0.16415 | -0.123 | 4e-06 | 8e-06 |
| epsilon(PRCD): 0.10 vs 0.05 | hac_median | 28 | 0 | 26 | 26.0 | 27.5 | -1.75 | -2.0 | -1.0 | 7e-06 | 1.3e-05 |
| epsilon(PRCD): 0.10 vs 0.05 | hours | 22 | 18 | 4 | 14.86 | 13.45 | 2.26 | 1.65 | 2.9 | 0.001091 | 0.00154 |
| epsilon(WS): 0.10 vs 0.00 | desired | 8 | 0 | 8 | 0.2444 | 0.6874 | -0.43335 | -0.469 | -0.4192 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | unique | 8 | 8 | 0 | 0.93845 | 0.8983 | 0.04435 | 0.0286 | 0.0616 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | rocs_median | 8 | 0 | 8 | 0.74275 | 0.876 | -0.13025 | -0.146 | -0.1165 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | circles_unfolded_desired | 8 | 8 | 0 | 747.425 | 292.7 | 438.85 | 398.9 | 518.6 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | scaffold_circles_desired | 8 | 8 | 0 | 636.1 | 290.0 | 343.6625 | 242.4 | 433.025 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | internal_div | 8 | 8 | 0 | 0.87315 | 0.8042 | 0.06896 | 0.0615 | 0.0771 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | clean_desired | 8 | 0 | 8 | 0.1544 | 0.4614 | -0.31277 | -0.3734 | -0.2531 | 0.007812 | 0.023436 |
| epsilon(WS): 0.10 vs 0.00 | hac_median | 8 | 0 | 7 | 25.0 | 26.0 | -1.0 | -2.0 | -1.0 | 0.015625 | 0.03683 |
| epsilon(WS): 0.10 vs 0.05 | desired | 20 | 0 | 20 | 0.1972 | 0.2854 | -0.07782 | -0.09385 | -0.0596 | 2e-06 | 9.6e-05 |
| epsilon(WS): 0.10 vs 0.05 | rocs_median | 20 | 0 | 20 | 0.696 | 0.7125 | -0.018 | -0.0215 | -0.0145 | 8.8e-05 | 0.001056 |
| epsilon(WS): 0.10 vs 0.05 | internal_div | 20 | 20 | 0 | 0.8761 | 0.86763 | 0.00875 | 0.0072 | 0.00942 | 8.8e-05 | 0.001056 |
| epsilon(WS): 0.10 vs 0.05 | clean_desired | 20 | 0 | 20 | 0.1304 | 0.179 | -0.0497 | -0.0578 | -0.04205 | 8.8e-05 | 0.001056 |
| epsilon(WS): 0.10 vs 0.05 | brenk_pct | 20 | 16 | 4 | 39.17786 | 37.36229 | 1.87892 | 0.49602 | 3.4026 | 0.002712 | 0.014464 |
| epsilon(WS): 0.20 vs 0.10 | desired | 12 | 0 | 12 | 0.1773 | 0.1972 | -0.03343 | -0.04845 | -0.0156 | 0.000488 | 0.003346 |
| epsilon(WS): 0.20 vs 0.10 | internal_div | 12 | 12 | 0 | 0.8787 | 0.8767 | 0.00251 | 0.00083 | 0.00415 | 0.000488 | 0.003346 |
| epsilon(WS): 0.20 vs 0.10 | clean_desired | 12 | 0 | 12 | 0.1085 | 0.1304 | -0.01895 | -0.0304 | -0.0049 | 0.000488 | 0.003346 |
| epsilon(WS): 0.20 vs 0.10 | rocs_median | 12 | 1 | 11 | 0.65175 | 0.6605 | -0.00975 | -0.0135 | -0.0045 | 0.001465 | 0.00879 |
| epsilon(WS): 0.20 vs 0.10 | circles_unfolded_desired | 12 | 2 | 10 | 637.625 | 671.375 | -61.6 | -98.3125 | -26.3 | 0.009277 | 0.024739 |
| epsilon(WS): 0.20 vs 0.10 | scaffold_circles_desired | 12 | 2 | 10 | 545.9875 | 603.375 | -50.0375 | -71.2 | -27.825 | 0.016113 | 0.03683 |
| max_C: 20 vs 10 | hours | 26 | 24 | 2 | 13.0 | 11.15 | 1.7 | 1.35 | 2.2 | 4.8e-05 | 0.000576 |
| max_C: 30 vs 10 | hours | 24 | 24 | 0 | 16.35 | 11.45 | 5.09 | 3.6 | 6.5 | 1.8e-05 | 0.000324 |
| max_C: 30 vs 20 | hours | 38 | 36 | 2 | 18.05 | 14.35 | 4.2 | 2.55 | 5.45 | 0.0 | 0.0 |
| minimize: True vs False | hours | 72 | 60 | 11 | 15.55 | 12.35 | 2.4 | 1.5 | 2.65 | 0.0 | 0.0 |
| include_qed: True vs False | pains_ab_pct | 122 | 15 | 107 | 3.69752 | 16.13374 | -23.00828 | -20.13006 | -6.83499 | 0.0 | 0.0 |
| include_qed: True vs False | brenk_pct | 122 | 16 | 106 | 14.56958 | 43.18645 | -34.96819 | -37.06871 | -21.06452 | 0.0 | 0.0 |
| include_qed: True vs False | clean_desired | 122 | 105 | 17 | 0.4275 | 0.1942 | 0.1522 | 0.05596 | 0.1761 | 0.0 | 0.0 |
| include_qed: True vs False | mw_median | 122 | 19 | 103 | 361.40575 | 420.63425 | -46.75835 | -60.077 | -44.5045 | 0.0 | 0.0 |
| include_qed: True vs False | hac_median | 122 | 6 | 87 | 26.0 | 29.0 | -2.5 | -4.0 | -3.0 | 0.0 | 0.0 |
| ref_K: 4 vs 1 | rocs_median | 72 | 58 | 14 | 1.0655 | 0.9825 | 0.0435 | 0.033 | 0.053 | 0.000133 | 0.001596 |
| scheme: PRCD vs WS | unique | 52 | 1 | 51 | 0.6878 | 0.9378 | -0.26755 | -0.369 | -0.193 | 0.0 | 0.0 |
| scheme: PRCD vs WS | rocs_median | 52 | 52 | 0 | 1.0735 | 0.75 | 0.293 | 0.245 | 0.328 | 0.0 | 0.0 |
| scheme: PRCD vs WS | circles_unfolded_desired | 52 | 0 | 52 | 91.075 | 649.325 | -409.13375 | -528.4225 | -310.5 | 0.0 | 0.0 |
| scheme: PRCD vs WS | scaffold_circles_desired | 52 | 6 | 46 | 120.375 | 592.75 | -351.89375 | -455.275 | -305.2875 | 0.0 | 0.0 |
| scheme: PRCD vs WS | internal_div | 52 | 0 | 52 | 0.73305 | 0.85765 | -0.14106 | -0.16765 | -0.09085 | 0.0 | 0.0 |
| scheme: PRCD vs WS | hac_median | 52 | 41 | 4 | 28.0 | 26.0 | 3.0 | 1.75 | 4.0 | 0.0 | 0.0 |

## 6. Tier 2 — Directional Signals & Multi-Objective Trade-Offs (Needs Caution or More Seeds)

| contrast | metric | n_pairs | wins_A | wins_B | median_A | median_B | hl_shift_A_minus_B | shift_in_sigma_seed | p_wilcoxon | q_bh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| color_ff: fdef vs default | desired | 50 | 38 | 11 | 0.5062 | 0.4871 | 0.0561 | 1.97 | 0.000107 | 0.001926 |
| color_ff: fdef vs default | hac_median | 50 | 7 | 27 | 27.0 | 28.0 | -0.5 | -0.98 | 0.000199 | 0.002388 |
| color_ff: fdef vs default | pains_ab_pct | 50 | 13 | 37 | 4.33674 | 8.87825 | -4.99106 | -2.7 | 0.000298 | 0.002682 |
| color_ff: fdef vs default | circles_unfolded_desired | 50 | 35 | 15 | 90.9 | 99.75 | 19.5 | 0.6 | 0.00133 | 0.00798 |
| color_ff: fdef vs default | clean_desired | 50 | 38 | 12 | 0.2872 | 0.2584 | 0.0421 | 1.85 | 0.002436 | 0.012528 |
| color_ff: fdef vs oe_mills_dean | hac_median | 22 | 2 | 13 | 27.5 | 28.5 | -1.0 | -1.95 | 0.016171 | 0.064684 |
| color_ff: fdef vs oe_mills_dean | hours | 7 | 1 | 6 | 12.3 | 16.4 | -4.25 | -2.68 | 0.046875 | 0.153409 |
| epsilon(PRCD): 0.02 vs 0.00 | pains_ab_pct | 26 | 6 | 20 | 11.64358 | 18.92829 | -8.80505 | -4.76 | 0.003551 | 0.004735 |
| epsilon(PRCD): 0.02 vs 0.00 | mw_median | 26 | 7 | 19 | 407.914 | 418.13025 | -10.493 | -3.02 | 0.029151 | 0.035878 |
| epsilon(PRCD): 0.05 vs 0.02 | mw_median | 28 | 7 | 21 | 387.89875 | 407.914 | -16.9805 | -4.88 | 0.000342 | 0.000547 |
| epsilon(PRTD): 0.02 vs 0.00 | desired | 6 | 6 | 0 | 0.5364 | 0.355 | 0.1885 | 6.63 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | unique | 6 | 6 | 0 | 0.5656 | 0.3662 | 0.2024 | 19.27 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | circles_unfolded_desired | 6 | 6 | 0 | 65.45 | 32.625 | 29.3 | 0.9 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | scaffold_circles_desired | 6 | 6 | 0 | 82.425 | 40.0 | 37.925 | 0.87 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | clean_desired | 6 | 6 | 0 | 0.508 | 0.2895 | 0.2098 | 9.22 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | hours | 6 | 6 | 0 | 7.3 | 5.6 | 1.25 | 0.79 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.02 vs 0.00 | brenk_pct | 6 | 1 | 5 | 5.38379 | 14.37954 | -9.34173 | -7.26 | 0.0625 | 0.085714 |
| epsilon(PRTD): 0.02 vs 0.00 | pains_ab_pct | 6 | 1 | 5 | 2.051 | 11.43578 | -9.51255 | -5.14 | 0.09375 | 0.125 |
| epsilon(PRTD): 0.05 vs 0.02 | desired | 6 | 6 | 0 | 0.6596 | 0.5364 | 0.116 | 4.08 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.05 vs 0.02 | unique | 6 | 6 | 0 | 0.7262 | 0.5656 | 0.1718 | 16.36 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.05 vs 0.02 | circles_unfolded_desired | 6 | 6 | 0 | 137.125 | 65.45 | 75.525 | 2.32 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.05 vs 0.02 | scaffold_circles_desired | 6 | 6 | 0 | 180.45 | 82.425 | 95.325 | 2.19 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.05 vs 0.02 | clean_desired | 6 | 6 | 0 | 0.6122 | 0.508 | 0.1046 | 4.6 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.05 vs 0.02 | internal_div | 6 | 5 | 1 | 0.73725 | 0.68955 | 0.07035 | 16.19 | 0.0625 | 0.085714 |
| epsilon(PRTD): 0.10 vs 0.00 | desired | 6 | 6 | 0 | 0.6108 | 0.355 | 0.26383 | 9.28 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | unique | 6 | 6 | 0 | 0.9061 | 0.3662 | 0.55023 | 52.39 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | rocs_median | 6 | 0 | 6 | 0.8805 | 1.1625 | -0.2805 | -22.44 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | circles_unfolded_desired | 6 | 6 | 0 | 510.475 | 32.625 | 480.225 | 14.73 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | scaffold_circles_desired | 6 | 6 | 0 | 570.175 | 40.0 | 526.875 | 12.12 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | internal_div | 6 | 6 | 0 | 0.83187 | 0.68345 | 0.14283 | 32.87 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | clean_desired | 6 | 6 | 0 | 0.5178 | 0.2895 | 0.2261 | 9.93 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | mw_median | 6 | 0 | 6 | 343.4465 | 378.40325 | -34.6565 | -9.96 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | hours | 6 | 6 | 0 | 8.2 | 5.6 | 2.75 | 1.73 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.00 | pains_ab_pct | 6 | 1 | 5 | 3.04891 | 11.43578 | -8.01592 | -4.33 | 0.0625 | 0.085714 |
| epsilon(PRTD): 0.10 vs 0.00 | hac_median | 6 | 0 | 5 | 25.0 | 27.0 | -2.0 | -3.9 | 0.0625 | 0.085714 |
| epsilon(PRTD): 0.10 vs 0.05 | desired | 6 | 0 | 6 | 0.6108 | 0.6596 | -0.037 | -1.3 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | unique | 6 | 6 | 0 | 0.9061 | 0.7262 | 0.17503 | 16.66 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | rocs_median | 6 | 0 | 6 | 0.8805 | 1.064 | -0.1745 | -13.96 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | circles_unfolded_desired | 6 | 6 | 0 | 510.475 | 137.125 | 367.35 | 11.27 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | scaffold_circles_desired | 6 | 6 | 0 | 570.175 | 180.45 | 396.425 | 9.12 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | internal_div | 6 | 6 | 0 | 0.83187 | 0.73725 | 0.08885 | 20.45 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | pains_ab_pct | 6 | 6 | 0 | 3.04891 | 0.95472 | 2.2729 | 1.23 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | brenk_pct | 6 | 6 | 0 | 14.23953 | 5.70354 | 7.76831 | 6.04 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | clean_desired | 6 | 0 | 6 | 0.5178 | 0.6122 | -0.0858 | -3.77 | 0.03125 | 0.051724 |
| epsilon(PRTD): 0.10 vs 0.05 | hac_median | 6 | 0 | 5 | 25.0 | 26.0 | -1.0 | -1.95 | 0.0625 | 0.085714 |
| epsilon(PRTD): 0.10 vs 0.05 | hours | 6 | 5 | 1 | 8.2 | 7.1 | 0.5 | 0.32 | 0.0625 | 0.085714 |
| epsilon(WS): 0.05 vs 0.02 | desired | 6 | 0 | 6 | 0.2397 | 0.411 | -0.1685 | -5.93 | 0.03125 | 0.06 |
| epsilon(WS): 0.05 vs 0.02 | rocs_median | 6 | 0 | 6 | 0.7115 | 0.754 | -0.036 | -2.88 | 0.03125 | 0.06 |
| epsilon(WS): 0.05 vs 0.02 | internal_div | 6 | 6 | 0 | 0.86855 | 0.8456 | 0.02205 | 5.07 | 0.03125 | 0.06 |
| epsilon(WS): 0.05 vs 0.02 | clean_desired | 6 | 0 | 6 | 0.1569 | 0.2588 | -0.10055 | -4.42 | 0.03125 | 0.06 |
| epsilon(WS): 0.05 vs 0.02 | pains_ab_pct | 6 | 1 | 5 | 4.13189 | 6.33848 | -2.80122 | -1.51 | 0.0625 | 0.099043 |
| epsilon(WS): 0.10 vs 0.00 | brenk_pct | 8 | 6 | 2 | 39.2931 | 29.33645 | 9.0324 | 7.02 | 0.039062 | 0.072114 |
| epsilon(WS): 0.10 vs 0.00 | hours | 5 | 5 | 0 | 14.6 | 11.9 | 2.7 | 1.7 | 0.0625 | 0.099043 |
| epsilon(WS): 0.10 vs 0.05 | scaffold_circles_desired | 20 | 6 | 14 | 598.1 | 644.7125 | -45.51875 | -1.05 | 0.010689 | 0.027004 |
| epsilon(WS): 0.20 vs 0.10 | unique | 12 | 2 | 9 | 0.93575 | 0.93885 | -0.0047 | -0.45 | 0.041992 | 0.074652 |
| minimize: True vs False | hac_median | 88 | 17 | 45 | 27.0 | 27.0 | -0.5 | -0.98 | 0.008873 | 0.026619 |
| include_qed: True vs False | rocs_median | 122 | 33 | 86 | 0.943 | 1.072 | -0.0645 | -5.16 | 0.0 | 0.0 |
| include_qed: True vs False | internal_div | 122 | 88 | 34 | 0.7816 | 0.73415 | 0.04325 | 9.95 | 0.0 | 0.0 |
| include_qed: True vs False | scaffold_circles_desired | 122 | 88 | 34 | 240.725 | 166.925 | 24.85 | 0.57 | 0.000133 | 0.000177 |
| scheme: PRCD vs WS | pains_ab_pct | 52 | 40 | 12 | 13.27951 | 4.18209 | 12.04585 | 6.51 | 1e-06 | 6e-06 |
| scheme: PRCD vs WS | mw_median | 52 | 41 | 11 | 390.95 | 360.453 | 37.55213 | 10.79 | 1e-06 | 6e-06 |
| scheme: PRCD vs WS | desired | 52 | 40 | 12 | 0.5803 | 0.3594 | 0.20165 | 7.09 | 5e-05 | 0.000267 |
| scheme: PRTD(mean) vs PRCD | hours | 6 | 0 | 6 | 6.55 | 12.5 | -6.8 | -4.29 | 0.03125 | 0.115385 |
| scheme: PRTD(mutual) vs PRCD | scaffold_circles_desired | 8 | 1 | 7 | 103.6 | 143.875 | -23.32 | -0.54 | 0.023438 | 0.102275 |
| scheme: PRTD(mutual) vs PRCD | hours | 6 | 0 | 6 | 6.85 | 12.5 | -6.85 | -4.32 | 0.03125 | 0.115385 |

## 7. New `20261214` 3 × 3 Minimized Decoupled `C:S × C_alpha` ROCS Grid (Oracle-Independent Rulers + 40 Wet-Lab NMNAT2 Actives)

| run | C_to_S | C_alpha | desired_pct | unique_pct | hac_med | mw_med | pains_ab_pct | brenk_pct | mod_rocs_med | mod_rocs_top20 | tc11_med | tc11_top20 | shape_tan_med | color_tan_med | color_tvr_med | modeA_unf30 | modeA_scaf40 | modeB_unf30 | modeB_scaf40 | nmnat2_des_tc40 | nmnat2_des_tc45 | nmnat2_all_tc40 | nmnat2_all_tc45 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20261111_0443_p_m1e10r4c20q1 | 1.0:1.0 | 1.0 | 61.6 | 91.6 | 25.0 | 341.8 | 2.7 | 12.1 | 0.4357 | 0.6124 | 0.4357 | 0.6124 | 0.6752 | 0.1946 | 0.1946 | 477.2 | 561.4 | 399.1 | 482.7 | 35 | 30 | 38 | 36 |
| 20261204_1909_p_m1e10r4c20q1_s43 | 1.0:1.0 | 1.0 | 62.2 | 90.4 | 24.0 | 338.5 | 2.4 | 11.9 | 0.4351 | 0.5518 | 0.4351 | 0.5518 | 0.6823 | 0.1911 | 0.1911 | 516.1 | 542.5 | 420.4 | 443.2 | 39 | 35 | 39 | 39 |
| 20261204_1909_p_m1e10r4c20q1_s44 | 1.0:1.0 | 1.0 | 65.3 | 91.8 | 25.0 | 346.4 | 2.9 | 13.9 | 0.4388 | 0.649 | 0.4388 | 0.649 | 0.6808 | 0.1956 | 0.1956 | 528.9 | 599.3 | 429.9 | 498.1 | 36 | 29 | 36 | 32 |
| 20261204_1909_p_m1e10r4c20q1_s45 | 1.0:1.0 | 1.0 | 62.9 | 91.3 | 25.0 | 344.8 | 3.7 | 14.1 | 0.4381 | 0.5823 | 0.4381 | 0.5823 | 0.6822 | 0.1935 | 0.1935 | 517.4 | 588.4 | 423.2 | 467.3 | 40 | 34 | 40 | 36 |
| 20261204_1909_p_m1e10r4c20q1_s46 | 1.0:1.0 | 1.0 | 65.5 | 92.6 | 26.0 | 352.4 | 4.5 | 12.4 | 0.4435 | 0.6542 | 0.4435 | 0.6542 | 0.69 | 0.1975 | 0.1975 | 570.4 | 608.4 | 475.6 | 510.8 | 38 | 32 | 40 | 40 |
| 20261214_0050_rocs_cs10_ca07 | 1.0:1.0 | 0.7 | 64.8 | 91.1 | 25.0 | 342.5 | 2.0 | 11.9 | 0.4551 | 0.611 | 0.4357 | 0.5874 | 0.6676 | 0.2025 | 0.2393 | 456.1 | 505.4 | 376.7 | 420.2 | 40 | 33 | 40 | 36 |
| 20261214_0051_rocs_cs10_ca05 | 1.0:1.0 | 0.5 | 64.6 | 90.4 | 24.0 | 337.3 | 2.4 | 14.6 | 0.4697 | 0.6089 | 0.4338 | 0.568 | 0.6676 | 0.1966 | 0.266 | 478.8 | 473.6 | 393.6 | 379.3 | 38 | 37 | 39 | 38 |
| 20261214_0050_rocs_cs12_ca10 | 1.2:0.8 | 1.0 | 63.1 | 89.4 | 24.0 | 335.8 | 3.2 | 12.6 | 0.3889 | 0.54 | 0.4341 | 0.5881 | 0.6602 | 0.2077 | 0.2077 | 460.8 | 494.8 | 391.8 | 402.1 | 33 | 31 | 37 | 36 |
| 20261214_0050_rocs_cs12_ca07 | 1.2:0.8 | 0.7 | 65.3 | 92.1 | 24.0 | 339.4 | 4.2 | 19.9 | 0.4078 | 0.5589 | 0.4271 | 0.5823 | 0.6406 | 0.2081 | 0.2461 | 509.2 | 613.2 | 384.8 | 470.2 | 40 | 34 | 40 | 39 |
| 20261214_0053_rocs_cs12_ca05 | 1.2:0.8 | 0.5 | 66.8 | 88.3 | 24.0 | 336.2 | 4.1 | 17.5 | 0.434 | 0.5873 | 0.4274 | 0.5802 | 0.6339 | 0.2161 | 0.2929 | 486.2 | 492.6 | 378.2 | 398.6 | 37 | 33 | 37 | 35 |
| 20261214_0050_rocs_cs14_ca10 | 1.4:0.6 | 1.0 | 71.9 | 86.5 | 24.0 | 340.4 | 4.4 | 15.8 | 0.3777 | 0.661 | 0.4601 | 0.7341 | 0.6562 | 0.2588 | 0.2588 | 356.2 | 401.1 | 282.7 | 328.6 | 36 | 32 | 40 | 34 |
| 20261214_0051_rocs_cs14_ca07 | 1.4:0.6 | 0.7 | 67.5 | 87.8 | 23.0 | 325.4 | 5.8 | 22.6 | 0.3733 | 0.54 | 0.4157 | 0.569 | 0.595 | 0.2291 | 0.2728 | 383.2 | 383.9 | 295.6 | 300.4 | 36 | 32 | 38 | 34 |
| 20261214_0055_rocs_cs14_ca05 | 1.4:0.6 | 0.5 | 63.9 | 82.8 | 22.0 | 320.2 | 5.1 | 25.2 | 0.4009 | 0.6154 | 0.4137 | 0.6176 | 0.59 | 0.2289 | 0.3145 | 350.2 | 347.8 | 249.2 | 249.7 | 34 | 31 | 36 | 32 |

## 8. Complete 23-Run PRTD Matrix vs. Matched PRCD Baselines (`K=4, C=20, +QED, fdef`)

### PRCD vs. PRTD & Distance-Metric Synthesis (`min` / `mean` / `mutual`)
- **True multi-seed `PRTD(min)` (`n=3`) vs. `PRCD` (`n=5`):** Zero statistically established advantage of `PRTD(min)` on any chemical or diversity metric (`K=4, C=20, ε=0.10` `Unf@0.30`: `476.1 ± 23.0` vs. `523.6 ± 30.7`, exact permutation $p = 0.071$, $q_{\text{BH}} = 0.252$; `K=1, C=10`: `503.2` vs. `543.2`, $p = 0.179$).
- **Matched-block `PRTD` vs. `PRCD` (`n=8–9` cells):** Every chemical contrast for `min`, `mean`, and `mutual` vs. `PRCD` is Tier 3 (indistinguishable from noise), except `PRTD(mutual)` trending worse on `#Scaffold-Circles` (`1/8` wins, HL `-23.3`, $p = 0.023$, $q = 0.102$).
- **Pairwise `min` vs. `mean` vs. `mutual` (`n=8` cells):** All 36 pairwise contrasts are Tier 3 ($q_{\text{BH}} = 0.84$–$1.00$). An apparent `ε=0.05` vs. `ε=0.10` sign flip for `PRTD(mean)` (`128.2` vs. `163.0` at `ε=0.05`; `545.8` vs. `476.1` at `ε=0.10`) is currently `n=1` (`seed=42`) and inside the `±92.2` (`2.83 σ_seed`) single-seed noise floor.
- **Codebase-era walltime confound warning:** Do not read the apparent `-6.8 h` walltime drop for `PRTD(mean/mutual)` vs. `PRCD` in `matched_pair_contrasts.tsv` as a PRTD speedup: `20261208`/`20261214` PRTD runs (`6–9 h`) ran on the post-LPT persistent worker pool whereas `20261111` PRCD baselines (`12–18 h`) ran pre-LPT. Exact `reward_scheme_s` over 70 epochs is nearly identical (`50.5 s` for `PRTD(mean)` vs. `40.3 s` for `PRCD`).

| run | axis_scheme | eff_prtd_metric | axis_minimize | axis_epsilon | seed | verdict | desired | unique | rocs_median | circles_unfolded_desired | scaffold_circles_desired | pains_ab_pct | brenk_pct | clean_desired | hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20261111_0514_p_m0e00r4c20q1 | PRCD | - | False | 0.0 | 42 | concentrated | 0.3514 | 0.36 | 1.173 | 22.8 | 28.9 | 8.833333333333334 | 14.277777777777779 | 0.3018 | 12.3 |
| 20261208_0138_prtd_mean_m0_e00 | PRTD | mean | False | 0.0 | 42 | concentrated | 0.3602 | 0.37 | 1.213 | 23.0 | 37.4 | 13.08108108108108 | 17.945945945945947 | 0.2936 | 5.5 |
| 20261208_0138_prtd_min_m0_e00 | PRTD | min | False | 0.0 | 42 | collapsed | 0.3022 | 0.3148 | 1.36 | 26.1 | 28.9 | 12.007623888182973 | 13.913595933926302 | 0.2604 | 6.7 |
| 20261214_0103_prtd_mut_m0_e00_r2 | PRTD | mutual | False | 0.0 | 42 | concentrated | 0.3722 | 0.3866 | 1.154 | 31.4 | 39.25 | 16.658044490429383 | 23.331608898085875 | 0.2854 | 5.5 |
| 20261111_0458_p_m0e02r4c20q1 | PRCD | - | False | 0.02 | 42 | concentrated | 0.5454 | 0.569 | 1.189 | 65.25 | 76.7 | 2.5659050966608086 | 12.618629173989456 | 0.4772 | 11.1 |
| 20261208_0137_prtd_mean_m0_e02 | PRTD | mean | False | 0.02 | 42 | concentrated | 0.4762 | 0.4932 | 1.269 | 39.4 | 42.9 | 3.5685320356853203 | 6.528791565287916 | 0.4462 | 6.1 |
| 20261208_0138_prtd_min_m0_e02 | PRTD | min | False | 0.02 | 42 | concentrated | 0.5136 | 0.5412 | 1.222 | 55.95 | 80.2 | 1.0716925351071693 | 4.028085735402809 | 0.4948 | 7.1 |
| 20261214_0102_prtd_mut_m0_e02_r2 | PRTD | mutual | False | 0.02 | 42 | concentrated | 0.5396 | 0.565 | 1.168 | 58.5 | 63.8 | 0.21238938053097345 | 3.4690265486725664 | 0.5214 | 6.7 |
| 20261111_0449_p_m0e05r4c20q1 | PRCD | - | False | 0.05 | 42 | clean | 0.6762 | 0.7466 | 1.044 | 135.35 | 187.65 | 0.5893383337798017 | 5.0897401553710155 | 0.643 | 12.7 |
| 20261208_0138_prtd_mean_m0_e05 | PRTD | mean | False | 0.05 | 42 | clean | 0.6696 | 0.7268 | 1.096 | 103.55 | 124.6 | 0.5778756191524491 | 3.3847000550357733 | 0.6478 | 7.0 |
| 20261208_0138_prtd_min_m0_e05 | PRTD | min | False | 0.05 | 42 | clean | 0.6598 | 0.7644 | 1.043 | 146.1 | 197.15 | 0.8895866038723181 | 10.622710622710622 | 0.5952 | 7.2 |
| 20261214_0102_prtd_mut_m0_e05_r2 | PRTD | mutual | False | 0.05 | 42 | concentrated | 0.639 | 0.6874 | 1.085 | 108.3 | 121.4 | 0.6109979633401222 | 5.324410823392493 | 0.6046 | 7.0 |
| 20261111_0444_p_m0e10r4c20q1 | PRCD | - | False | 0.1 | 42 | clean | 0.6346 | 0.8916 | 0.895 | 557.75 | 624.4 | 3.00583221175415 | 13.100044863167339 | 0.5484 | 15.5 |
| 20261214_0055_prtd_mean_m0_e10_r2 | PRTD | mean | False | 0.1 | 42 | clean | 0.6018 | 0.9072 | 0.889 | 607.05 | 672.45 | 4.012345679012346 | 14.969135802469136 | 0.5096 | 7.3 |
| 20261208_0138_prtd_min_m0_e10 | PRTD | min | False | 0.1 | 42 | clean | 0.6114 | 0.905 | 0.885 | 513.45 | 579.8 | 2.9392265193370166 | 14.25414364640884 | 0.5168 | 8.0 |
| 20261214_0103_prtd_mut_m0_e10_r2 | PRTD | mutual | False | 0.1 | 42 | clean | 0.6102 | 0.8928 | 0.894 | 458.05 | 566.4 | 3.1586021505376345 | 14.224910394265233 | 0.5188 | 7.5 |
| 20261111_0605_c_e00ffs50q1 | PRCD | - | True | 0.0 | 42 | collapsed | 0.307 | 0.3222 | 1.108 | 35.35 | 49.1 | 16.573556797020483 | 20.608317815021724 | 0.2426 | 12.3 |
| 20261214_0056_prtd_mean_m1_e00_r2 | PRTD | mean | True | 0.0 | 42 | concentrated | 0.3498 | 0.3624 | 1.171 | 45.65 | 51.45 | 9.161147902869757 | 14.845474613686534 | 0.2976 | 5.7 |
| 20261208_0138_prtd_min_m1_e00 | PRTD | min | True | 0.0 | 42 | concentrated | 0.3754 | 0.3866 | 1.084 | 33.85 | 43.55 | 10.863942058975686 | 13.036730470770822 | 0.327 | 6.8 |
| 20261208_0141_prtd_mut_m1_e00 | PRTD | mutual | True | 0.0 | 42 | collapsed | 0.3042 | 0.316 | 1.093 | 34.4 | 40.75 | 2.5949367088607596 | 8.670886075949367 | 0.2784 | 4.9 |
| 20261111_0444_p_m1e02r4c20q1 | PRCD | - | True | 0.02 | 42 | concentrated | 0.47 | 0.5026 | 1.079 | 71.8 | 100.1 | 0.5173099880620772 | 8.714683645045762 | 0.4332 | — |
| 20261214_0055_prtd_mean_m1_e02_r2 | PRTD | mean | True | 0.02 | 42 | concentrated | 0.5594 | 0.5874 | 1.07 | 72.9 | 84.65 | 3.0303030303030303 | 7.320394960844399 | 0.5202 | 7.6 |
| 20261208_0137_prtd_min_m1_e02 | PRTD | min | True | 0.02 | 42 | concentrated | 0.5332 | 0.5662 | 1.069 | 76.05 | 102.65 | 0.2472624514305899 | 4.2387848816672555 | 0.5106 | 8.1 |
| 20261208_0143_prtd_mut_m1_e02 | PRTD | mutual | True | 0.02 | 42 | concentrated | 0.5854 | 0.6156 | 1.067 | 72.4 | 85.8 | 8.93437296946069 | 13.482781026640676 | 0.5054 | 7.5 |
| 20261111_0529_c_e05ffs50q1 | PRCD | - | True | 0.05 | 42 | clean | 0.6749 | 0.7564 | 1.0390000000000001 | 180.3 | 238.025 | 2.556050876166374 | 7.786766610136194 | 0.6225 | — |
| 20261214_0056_prtd_mean_m1_e05_r2 | PRTD | mean | True | 0.05 | 42 | clean | 0.6652 | 0.719 | 1.194 | 128.15 | 163.75 | 1.3351877607788596 | 6.036161335187761 | 0.629 | 8.6 |
| 20261208_0137_prtd_min_m1_e05 | PRTD | min | True | 0.05 | 42 | clean | 0.6594 | 0.7522 | 0.954 | 162.95 | 201.9 | 1.223078968359479 | 5.370911991491624 | 0.6198 | 6.8 |
| 20261208_0143_prtd_mut_m1_e05 | PRTD | mutual | True | 0.05 | 42 | clean | 0.6062 | 0.7256 | 0.95 | 176.45 | 218.85 | 1.0198456449834619 | 7.33186328555678 | 0.5626 | 8.7 |
| 20261206_0110_timing_flagship_70ep_c32 | PRCD | - | True | 0.1 | 42 | clean | 0.6192 | 0.912 | 0.8725 | 485.5 | 544.6500000000001 | 2.157868918684955 | 12.95332127811015 | 0.5356000000000001 | 17.5 |
| 20261204_1909_p_m1e10r4c20q1_s43 | PRCD | - | True | 0.1 | 43 | clean | 0.6224 | 0.9044 | 0.87 | 516.1 | 542.45 | 2.4325519681556833 | 11.853162317558603 | 0.5444 | 18.0 |
| 20261204_1909_p_m1e10r4c20q1_s44 | PRCD | - | True | 0.1 | 44 | clean | 0.6532 | 0.9184 | 0.878 | 528.9 | 599.3 | 2.8745644599303137 | 13.915505226480835 | 0.5572 | 18.8 |
| 20261204_1909_p_m1e10r4c20q1_s45 | PRCD | - | True | 0.1 | 45 | clean | 0.629 | 0.9132 | 0.876 | 517.35 | 588.4 | 3.7450722733245727 | 14.082347787998248 | 0.5322 | 17.8 |
| 20261204_1909_p_m1e10r4c20q1_s46 | PRCD | - | True | 0.1 | 46 | clean | 0.6554 | 0.9262 | 0.887 | 570.35 | 608.4 | 4.534657741308573 | 12.351543942992874 | 0.5594 | 17.4 |
| 20261214_0058_prtd_mean_m1_e10_r2 | PRTD | mean | True | 0.1 | 42 | clean | 0.6282 | 0.919 | 0.876 | 545.8 | 573.95 | 2.1980413492927093 | 16.256800870511427 | 0.5256 | 8.4 |
| 20261204_1920_t_m1e10r4c20q1_s42 | PRTD | min | True | 0.1 | 42 | clean | 0.5982 | 0.8846 | 0.871 | 468.55 | 501.7 | 2.667872484738865 | 13.45240786796292 | 0.5128 | 20.7 |
| 20261204_1920_t_m1e10r4c20q1_s43 | PRTD | min | True | 0.1 | 43 | clean | 0.6212 | 0.906 | 0.868 | 501.95 | 580.55 | 3.576158940397351 | 11.876379690949227 | 0.5336 | 21.9 |
| 20261204_1920_t_m1e10r4c20q1_s44 | PRTD | min | True | 0.1 | 44 | clean | 0.6546 | 0.9 | 0.885 | 457.75 | 543.25 | 2.311111111111111 | 14.088888888888889 | 0.5636 | 23.9 |
| 20261208_0144_prtd_mut_m1_e10 | PRTD | mutual | True | 0.1 | 42 | clean | 0.5826 | 0.9144 | 0.856 | 507.5 | 543.6 | 3.937007874015748 | 12.401574803149606 | 0.5026 | 9.1 |

## 9. Prioritized Experimental & Scientific Blind Spots

| priority | blind_spot | observed_coverage | scientific_risk | recommended_experiment |
| --- | --- | --- | --- | --- |
| P0 (Critical) | Pareto (PRCD & PRTD) upper exploration boundary: epsilon > 0.10 never tested | 0 Pareto runs at eps > 0.10 vs 18 WS(K=1) runs at eps=0.20 | epsilon=0.10 sits at the upper grid edge where PRCD/PRTD #Circles and clean rate are still at or near their peak; we do not know whether eps=0.15 or 0.20 improves #Circles further or hits WS's unlearned cliff. | Run PRCD + PRTD(min/mean) at eps in {0.15, 0.20, 0.25} (K=4, C=20, MMFF94s, +QED, fdef; 6-9 runs). |
| P0 (Critical) | Single-seed fragility across 95% of runs (especially PRTD mean/mutual, unopt, and decoupled ROCS) | 299/315 (94.9%) runs are seed=42; 0 multi-seed PRTD(mean/mutual) blocks; 0 multi-seed unopt blocks | Single-seed differences smaller than ~2.83*sigma_seed (~80-95 Unf@0.30 circles or ~5% desired) cannot be distinguished from RL trajectory noise. | Run n=5 seeds (s42..46) for the top 2-3 thesis finalists (e.g. PRTD(mean/mutual) at eps=0.10 and best eps=0.15 candidate) before freezing Results tables. |
| P1 (High) | Cross-oracle physical comparability (unopt vs opt; fdef vs default; Tversky vs Tanimoto) | Raw ROCS medians are self-scored on each run's own oracle; only 1 unopt-vs-opt pair was cross-evaluated on MMFF94s | Self-scored ROCS cannot prove one oracle beats another (e.g. unopt inflates ETKDGv3 self-scores; C_alpha<1 inflates ColorTversky while degrading ShapeTanimoto and BRENK). | Re-score top 500 desired molecules from every finalist arm on ONE shared physical ruler (MMFF94s + fdef + 1:1 TanimotoCombo + MedChem filters). |
| P1 (High) | Fixed RL / reward-shaping hyperparameters never varied | beta=0.0 in 315/315 runs; sa_reward_one=3.0 in 315/315 runs; threshold_percentile=[85.0] | DrugEx baseline subtraction (beta > 0), tighter SA cutoff (sa_reward_one=2.5), or stricter ROCS threshold (p90 vs p85) could shift the Pareto frontier more than minor ROCS weight tweaks. | Small 1D sensitivity check around Flagship: beta in {0.0, 0.1, 0.2} and threshold_percentile in {85, 90}. |
| P2 (Medium) | Missing interaction blocks (PRTD x QED-, PRTD x decoupled ROCS) | PRTD x QED- = 0 runs; PRTD x non-1:1 ROCS = 0 runs | PRTD comparisons currently generalize only to the 3-objective (+QED) regime; QED removal might interact differently with Tanimoto crowding than with objective crowding. | Only pursue if PRTD beats PRCD after n=5 seed confirmation at eps=0.10/0.15. |
| P2 (Medium) | Biological & structural NMNAT2 (Q9BZQ4) validation gap + neutral protonation assumption | 0 experimental PDBs / 0 ChEMBL records for NMNAT2; 40 wet-lab actives span only 14 EGCG-derived Murcko scaffolds; all 315 runs use protonate=False | High 3D ROCS overlap to EGCG does not prove binding for novel Class B scaffolds; basic amines/carboxylic acids generated by Papyrus RNN are scored neutral instead of pH 7.4 ionized. | Check pH 7.4 protonation sensitivity on top 50 Stage-1 leads and run AlphaFold/Boltz-2 NMNAT2 (Q9BZQ4) structural plausibility check as independent post-hoc triage. |

## 10. Anti-Pseudo-Replication Log

- 2 identical (config, seed=42) runs collapsed: 20261111_0441_p_m1e05r4c20q0, 20261111_0530_c_e05ffs50q0
- 2 identical (config, seed=42) runs collapsed: 20261111_0441_p_m1e05r4c20q1, 20261111_0529_c_e05ffs50q1
- 2 identical (config, seed=42) runs collapsed: 20261111_0443_p_m1e10r4c20q1, 20261206_0110_timing_flagship_70ep_c32
- 2 identical (config, seed=42) runs collapsed: 20261111_0444_p_m1e00r4c20q0, 20261111_0601_c_e00ffs50q0
- 2 identical (config, seed=42) runs collapsed: 20261111_0444_p_m1e00r4c20q1, 20261111_0605_c_e00ffs50q1
- 2 identical (config, seed=42) runs collapsed: 20261111_0444_w_e05q0, 20261112_0910_w_e05q0
- 2 identical (config, seed=42) runs collapsed: 20261111_0521_w_e00q0, 20261112_0925_w_e00q0
- 2 identical (config, seed=42) runs collapsed: 20261111_0521_w_e05q1, 20261112_0918_w_e05q1
- 2 identical (config, seed=42) runs collapsed: 20261111_0522_c_e05fds50q0, 20261114_0354_dp_m1e05q0
- 2 identical (config, seed=42) runs collapsed: 20261111_0522_w_e00q1, 20261116_0123_w_e00q1
- 2 identical (config, seed=42) runs collapsed: 20261111_0523_c_e05fds50q1, 20261114_0353_dp_m1e05q1
- 2 identical (config, seed=42) runs collapsed: 20261112_1453_wcm_e05fdq0, 20261112_2244_wcw_e05s50q0
- 2 identical (config, seed=42) runs collapsed: 20261112_1453_wcm_e05fdq1, 20261112_2244_wcw_e05s50q1
- 2 identical (config, seed=42) runs collapsed: 20261112_1516_wcm_e05ffq0, 20261112_2318_wso_e05c20q0
- 2 identical (config, seed=42) runs collapsed: 20261112_1654_wcm_e05ffq1, 20261112_2320_wso_e05c20q1
- 2 identical (config, seed=42) runs collapsed: 20261112_2058_wcm_e10ffq0, 20261112_2318_wso_e10c20q0
- 2 identical (config, seed=42) runs collapsed: 20261112_2109_wcm_e10ffq1, 20261112_2318_wso_e10c20q1
- 2 identical (config, seed=42) runs collapsed: 20261112_2121_wcm_e10fdq0, 20261113_0029_wcw_e10s50q0
- 2 identical (config, seed=42) runs collapsed: 20261112_2133_wcm_e20ffq0, 20261112_2331_wso_e20c20q0
- 2 identical (config, seed=42) runs collapsed: 20261112_2135_wcm_e20fdq0, 20261112_2256_wcw_e20s50q0
- 2 identical (config, seed=42) runs collapsed: 20261112_2135_wcm_e20fdq1, 20261112_2309_wcw_e20s50q1
- 2 identical (config, seed=42) runs collapsed: 20261112_2135_wcm_e20ffq1, 20261112_2330_wso_e20c20q1
