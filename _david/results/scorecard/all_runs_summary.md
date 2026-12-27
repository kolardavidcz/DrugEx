> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

> [!WARNING] CITATION & METHODOLOGY AUDIT FLAGS (`2026-12-25`) — STALE PRE-CLEANUP SNAPSHOT
> Generated before the `2026-12-20`/`2026-12-25` audits. Contains retired `consec_rotb ≤ 3`, hard `¬BRENK` (`~10%` false rejects on real `NMNAT2` actives; contradicts `bioactivity_eval.py` & `Brenk 2008 [B-] [USED]` / `Bruns 2012 [B+]`), unbenchmarked `silly_walks ≤ 10%` (`Thomas 2022 [C-]`), and retired `MMFF94s` / unlicensed `oe_mills_dean` runs. Do not cite verbatim; see [`../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md`](../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md).

# Full-Campaign DrugEx RL Scorecard (`n = 265` Complete Non-Pilot Runs)

Strict **Clean Hit** & **`#Clean Series`** (`ECFP4 < 0.4` sphere exclusion) gate:
`Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` (strict RDKit rotatable-bond tree diameter) ∧ `silly_walks ≤ 10% (05.5++_combined_set_without_stereochemistry.tsv.xz: 288,195 mols / 176,262 unfolded ECFP4 keys)`.

> **Cross-regime & chromane caveats:** Global `pooled_rank1_hits` / `pooled_mean_rank` pool all runs on their in-run ROCS scale (exact uncensored 3D NDS), whereas `regime_*` pools strictly within identical `(color_ff, minimize, alignment_shape_weight)` regimes. `hv_3d_clean_non_chromane` and `nc_*` columns isolate genuine non-chromane hops from collapsed chromane copies.

## 1. Factorial Breakdown: `scheme × color_ff × include_qed`

| scheme | color_ff | include_qed | n_runs | med_naive_uxd | med_clean_series | max_clean_series | med_true_hop_series | max_true_hop_series | med_hv_3d_clean | max_hv_3d_clean | sum_pooled_rank1 | med_floppy_gt3_pct | med_ortho_dioxy_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRCD | fdef | True | 56 | 0.375 | 187.0 | 750 | 151.5 | 675 | 0.6224 | 0.7173 | 160 | 2.9 | 20.7 |
| PRCD | default | True | 20 | 0.337 | 154.0 | 612 | 103.5 | 539 | 0.601 | 0.6811 | 13 | 1.5 | 46.5 |
| PRCD | fdef | False | 56 | 0.501 | 46.5 | 522 | 32.5 | 453 | 0.5356 | 0.6429 | 0 | 20.8 | 70.4 |
| WS | fdef | False | 21 | 0.291 | 371.0 | 482 | 341.0 | 462 | 0.5024 | 0.5459 | 0 | 24.0 | 6.6 |
| WS | default | False | 25 | 0.208 | 340.0 | 475 | 313.0 | 435 | 0.4651 | 0.5416 | 0 | 20.7 | 8.4 |
| WS | fdef | True | 21 | 0.313 | 352.0 | 472 | 325.0 | 416 | 0.5053 | 0.5325 | 0 | 24.3 | 7.1 |
| PRCD | default | False | 20 | 0.309 | 30.5 | 469 | 12.5 | 411 | 0.5342 | 0.675 | 6 | 2.2 | 88.1 |
| WS | oe_mills_dean | True | 3 | 0.179 | 337.0 | 469 | 319.0 | 417 | 0.4602 | 0.4681 | 0 | 19.6 | 7.6 |
| WS | default | True | 24 | 0.232 | 336.5 | 459 | 309.0 | 440 | 0.4624 | 0.5011 | 0 | 21.9 | 8.3 |
| WS | oe_mills_dean | False | 3 | 0.18 | 301.0 | 387 | 280.0 | 352 | 0.444 | 0.5067 | 0 | 19.5 | 6.5 |
| PRCD | oe_mills_dean | True | 8 | 0.308 | 125.5 | 317 | 67.0 | 215 | 0.6368 | 0.67 | 10 | 0.8 | 51.8 |
| PRCD | oe_mills_dean | False | 8 | 0.35 | 18.0 | 111 | 11.5 | 73 | 0.5194 | 0.643 | 0 | 3.4 | 91.1 |

## 1b. Campaign / Batch Breakdown (`PRCD` `p/c/dp` vs. `WS` `dw/wcm/wcw/wso/wsu/w`)

| batch | scheme | n_runs | color_ffs | med_naive_uxd | med_clean_series | max_clean_series | med_true_hop_series | max_true_hop_series | med_hv_3d_clean | max_hv_3d_clean | med_floppy_gt3_pct | med_silly_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p | PRCD | 96 | fdef | 0.44 | 111.0 | 750 | 83.5 | 675 | 0.5803 | 0.7173 | 7.8 | 7.5 |
| dp | PRCD | 24 | default | 0.333 | 113.5 | 612 | 63.5 | 539 | 0.588 | 0.6594 | 2.7 | 5.6 |
| wcm | WS | 18 | default,fdef,oe_mills_dean | 0.186 | 340.0 | 482 | 314.0 | 462 | 0.4669 | 0.5067 | 20.8 | 17.2 |
| dw | WS | 24 | default | 0.363 | 341.5 | 475 | 318.0 | 440 | 0.475 | 0.5416 | 22.6 | 13.8 |
| wso | WS | 16 | fdef | 0.268 | 363.5 | 472 | 335.5 | 433 | 0.4977 | 0.5427 | 24.2 | 14.9 |
| wcw | WS | 17 | default | 0.178 | 325.0 | 455 | 300.0 | 419 | 0.4602 | 0.5154 | 20.2 | 17.2 |
| w | WS | 8 | fdef | 0.423 | 320.0 | 453 | 294.5 | 411 | 0.512 | 0.5325 | 24.4 | 13.2 |
| wsu | WS | 14 | default,fdef | 0.282 | 345.5 | 428 | 323.0 | 388 | 0.5061 | 0.5459 | 24.3 | 14.3 |
| c | PRCD | 48 | default,fdef,oe_mills_dean | 0.313 | 67.5 | 364 | 46.0 | 310 | 0.5926 | 0.689 | 1.9 | 5.3 |

## 2. Top-15 Runs Ranked by Strict `#Clean Series` & Constrained 3D Hypervolume (`HV₃D`)

| run_id | config_sig | unique_ratio | desired_ratio | naive_uniq_x_des | clean_series_no_floppy | clean_hit_series | true_hop_series | clean_hits | hv_3d_clean | hv_3d_clean_non_chromane | hv_3d_true_hop | pooled_rank1_hits | regime_rank1_share_pct | pooled_mean_rank | regime_mean_rank | sse_10 | top_fused_core_pct | floppy_chain_gt3_pct | silly_walks_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20261111_0445_p_m1e10r1c10q1 | PRCD fdef MMFF94s K1 C10 w0.5 ε0.1 +QED | 0.9074 | 0.5772 | 0.5238 | 983 | 750 | 675 | 2039 | 0.52669 | 0.52669 | 0.50852 | 0 | 0.0 | 339.33 | 202.26 | 0.8842 | 3.53 | 8.95 | 12.52 |
| 20261112_0455_p_m1e10r1c30q1 | PRCD fdef MMFF94s K1 C30 w0.5 ε0.1 +QED | 0.9236 | 0.5934 | 0.5481 | 927 | 735 | 670 | 2087 | 0.51262 | 0.51262 | 0.51262 | 0 | 0.0 | 323.88 | 193.53 | 0.8943 | 2.69 | 8.92 | 8.83 |
| 20261111_0441_p_m1e10r4c10q1 | PRCD fdef MMFF94s K4 C10 w0.5 ε0.1 +QED | 0.913 | 0.6218 | 0.5677 | 934 | 717 | 585 | 2140 | 0.60568 | 0.55925 | 0.5442 | 0 | 0.0 | 284.2 | 169.38 | 0.8895 | 4.51 | 5.45 | 14.3 |
| 20261111_0444_p_m0e10r4c20q1 | PRCD fdef ETKDG K4 C20 w0.5 ε0.1 +QED | 0.8916 | 0.6346 | 0.5658 | 903 | 714 | 590 | 2190 | 0.58802 | 0.58759 | 0.54103 | 0 | 0.0 | 260.8 | 153.18 | 0.9093 | 2.85 | 8.7 | 9.33 |
| 20261111_0450_p_m0e10r1c10q1 | PRCD fdef ETKDG K1 C10 w0.5 ε0.1 +QED | 0.903 | 0.6274 | 0.5665 | 906 | 689 | 610 | 1927 | 0.56108 | 0.53227 | 0.51524 | 0 | 0.0 | 347.05 | 196.49 | 0.9488 | 2.48 | 8.22 | 14.06 |
| 20261111_0443_p_m1e10r4c20q1 | PRCD fdef MMFF94s K4 C20 w0.5 ε0.1 +QED | 0.916 | 0.6164 | 0.5646 | 885 | 672 | 596 | 2199 | 0.60539 | 0.55173 | 0.53418 | 0 | 0.0 | 280.91 | 167.19 | 0.9272 | 3.17 | 7.49 | 11.81 |
| 20261111_0450_p_m0e10r1c30q1 | PRCD fdef ETKDG K1 C30 w0.5 ε0.1 +QED | 0.8966 | 0.5798 | 0.5198 | 897 | 655 | 574 | 1807 | 0.5722 | 0.57128 | 0.5356 | 0 | 0.0 | 332.28 | 188.77 | 0.9203 | 5.93 | 7.34 | 14.97 |
| 20261111_0444_p_m1e10r1c20q1 | PRCD fdef MMFF94s K1 C20 w0.5 ε0.1 +QED | 0.8854 | 0.6216 | 0.5504 | 780 | 649 | 600 | 2097 | 0.56078 | 0.5337 | 0.53283 | 0 | 0.0 | 306.6 | 182.4 | 0.9221 | 5.29 | 7.05 | 8.0 |
| 20261111_2103_p_m1e10r4c30q1 | PRCD fdef MMFF94s K4 C30 w0.5 ε0.1 +QED | 0.9084 | 0.5808 | 0.5276 | 865 | 642 | 586 | 2040 | 0.53651 | 0.53651 | 0.53376 | 0 | 0.0 | 282.31 | 168.15 | 0.9205 | 2.62 | 9.07 | 12.73 |
| 20261111_0450_p_m0e10r1c20q1 | PRCD fdef ETKDG K1 C20 w0.5 ε0.1 +QED | 0.916 | 0.6522 | 0.5974 | 836 | 628 | 553 | 2092 | 0.543 | 0.543 | 0.53304 | 1 | 0.62 | 291.21 | 166.9 | 0.9557 | 7.31 | 10.52 | 10.92 |
| 20261116_0113_dp_m1e10q1 | PRCD default MMFF94s K4 C20 w0.5 ε0.1 +QED | 0.901 | 0.5328 | 0.4801 | 780 | 612 | 539 | 1894 | 0.50467 | 0.50466 | 0.49453 | 0 | 0.0 | 360.19 | 94.08 | 0.9278 | 5.55 | 7.08 | 12.25 |
| 20261111_0444_p_m0e10r4c30q1 | PRCD fdef ETKDG K4 C30 w0.5 ε0.1 +QED | 0.8978 | 0.5848 | 0.525 | 817 | 604 | 541 | 1927 | 0.59948 | 0.59948 | 0.54647 | 0 | 0.0 | 267.58 | 157.1 | 0.9715 | 8.49 | 8.93 | 13.92 |
| 20261114_0353_dp_m0e10q1 | PRCD default ETKDG K4 C20 w0.5 ε0.1 +QED | 0.9166 | 0.5418 | 0.4966 | 748 | 603 | 538 | 1914 | 0.52982 | 0.52348 | 0.52198 | 0 | 0.0 | 344.69 | 76.51 | 0.9272 | 4.43 | 6.5 | 12.48 |
| 20261111_0444_p_m0e10r4c10q1 | PRCD fdef ETKDG K4 C10 w0.5 ε0.1 +QED | 0.9062 | 0.6312 | 0.572 | 720 | 553 | 454 | 2150 | 0.61134 | 0.5962 | 0.53626 | 1 | 0.62 | 252.81 | 148.38 | 0.8927 | 4.3 | 8.14 | 12.03 |
| 20261111_0434_p_m1e10r4c10q0 | PRCD fdef MMFF94s K4 C10 w0.5 ε0.1 noQED | 0.9344 | 0.783 | 0.7316 | 704 | 522 | 453 | 1570 | 0.61353 | 0.58378 | 0.53376 | 0 | 0.0 | 347.85 | 214.16 | 0.9713 | 4.09 | 17.27 | 14.43 |

## 3. Top-8 Distinct Configurations — `10,000`-Replicate Bootstrap 95% CIs & Mean Win Rate

Note: Multinomial resampling of `N = 5,000` draws with replacement shrinks singleton series counts by `(1 - e^-1) ≈ 0.632` relative to `obs_clean_series` (expected finite-sample bootstrap behavior; pairwise win rates compare all finalists at identical `N`).

| arm | obs_clean_series | obs_hv_3d_clean | regime_r1_share_pct | boot_series_mean | boot_series_sd | boot_series_ci95_lo | boot_series_ci95_hi | boot_clean_yield_mean | boot_clean_yield_ci95_lo | boot_clean_yield_ci95_hi | boot_draw_yield_mean | mean_boot_win_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRCD fdef MMFF94s K1 C10 w0.5 ε0.1 +QED [p_m1e10r1c10q1] | 750 | 0.52669 | 0.0 | 572.6 | 10.4 | 552.0 | 593.0 | 0.2646 | 0.2572 | 0.2718 | 0.4571 | 94.1 |
| PRCD fdef MMFF94s K1 C30 w0.5 ε0.1 +QED [p_m1e10r1c30q1] | 735 | 0.51262 | 0.0 | 561.4 | 10.4 | 541.0 | 582.0 | 0.2684 | 0.261 | 0.2756 | 0.445 | 80.8 |
| PRCD fdef MMFF94s K4 C10 w0.5 ε0.1 +QED [p_m1e10r4c10q1] | 717 | 0.60568 | 0.0 | 557.5 | 10.0 | 538.0 | 577.0 | 0.277 | 0.2696 | 0.2842 | 0.4699 | 75.5 |
| PRCD fdef ETKDG K4 C20 w0.5 ε0.1 +QED [p_m0e10r4c20q1] | 714 | 0.58802 | 0.0 | 546.5 | 10.2 | 527.0 | 566.0 | 0.2865 | 0.279 | 0.294 | 0.5036 | 59.9 |
| PRCD fdef ETKDG K1 C10 w0.5 ε0.1 +QED [p_m0e10r1c10q1] | 689 | 0.56108 | 0.0 | 533.1 | 10.0 | 514.0 | 552.0 | 0.2502 | 0.243 | 0.2574 | 0.4252 | 42.8 |
| PRCD fdef MMFF94s K4 C20 w0.5 ε0.1 +QED [p_m1e10r4c20q1] | 672 | 0.60539 | 0.0 | 521.4 | 9.6 | 503.0 | 540.0 | 0.2859 | 0.2782 | 0.2934 | 0.4876 | 28.6 |
| PRCD fdef ETKDG K1 C30 w0.5 ε0.1 +QED [p_m0e10r1c30q1] | 655 | 0.5722 | 0.0 | 501.1 | 9.9 | 482.0 | 520.0 | 0.2352 | 0.2282 | 0.2422 | 0.4128 | 5.3 |
| PRCD fdef MMFF94s K1 C20 w0.5 ε0.1 +QED [p_m1e10r1c20q1] | 649 | 0.56078 | 0.0 | 508.5 | 9.3 | 490.0 | 526.0 | 0.2738 | 0.2664 | 0.2812 | 0.4842 | 13.1 |

## 4. Measured Cross-Run Replicate Variance (`21` Exact Duplicate Config Groups)

| config_sig | n_runs | n_evals | seeds | run_ids | series_mean | series_sd | series_range | hv_clean_mean | hv_clean_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WS fdef MMFF94s K1 C20 w0.5 ε0.05 +QED | 2 | 100,100 | 42,42 | 20261112_1654_wcm_e05ffq1,20261112_2320_wso_e05c20q1 | 454.5 | 24.7 | 35 | 0.5173 | 0.0184 |
| WS fdef MMFF94s K1 C20 w0.5 ε0.05 noQED | 2 | 100,100 | 42,42 | 20261112_1516_wcm_e05ffq0,20261112_2318_wso_e05c20q0 | 443.5 | 54.4 | 77 | 0.4964 | 0.0085 |
| WS fdef MMFF94s K4 C20 w0.5 ε0.05 noQED | 2 | 50,50 | 42,42 | 20261111_0444_w_e05q0,20261112_0910_w_e05q0 | 437.5 | 21.9 | 31 | 0.4947 | 0.0002 |
| WS fdef MMFF94s K4 C20 w0.5 ε0.05 +QED | 2 | 50,50 | 42,42 | 20261111_0521_w_e05q1,20261112_0918_w_e05q1 | 423.5 | 34.6 | 49 | 0.5002 | 0.0195 |
| WS fdef MMFF94s K1 C20 w0.5 ε0.1 noQED | 2 | 100,100 | 42,42 | 20261112_2058_wcm_e10ffq0,20261112_2318_wso_e10c20q0 | 423.5 | 6.4 | 9 | 0.5063 | 0.0098 |
| WS fdef MMFF94s K1 C20 w0.5 ε0.1 +QED | 2 | 100,100 | 42,42 | 20261112_2109_wcm_e10ffq1,20261112_2318_wso_e10c20q1 | 413.0 | 32.5 | 46 | 0.4774 | 0.0029 |
| WS default MMFF94s K1 C20 w0.5 ε0.05 noQED | 2 | 100,100 | 42,42 | 20261112_1453_wcm_e05fdq0,20261112_2244_wcw_e05s50q0 | 411.5 | 61.5 | 87 | 0.4905 | 0.0351 |
| WS default MMFF94s K1 C20 w0.5 ε0.05 +QED | 2 | 100,100 | 42,42 | 20261112_1453_wcm_e05fdq1,20261112_2244_wcw_e05s50q1 | 381.0 | 65.1 | 92 | 0.4743 | 0.0178 |
| WS default MMFF94s K1 C20 w0.5 ε0.1 noQED | 2 | 100,100 | 42,42 | 20261112_2121_wcm_e10fdq0,20261113_0029_wcw_e10s50q0 | 343.0 | 0.0 | 0 | 0.4651 | 0.0 |
| PRCD default MMFF94s K4 C20 w0.5 ε0.05 +QED | 2 | 50,100 | 42,42 | 20261111_0523_c_e05fds50q1,20261114_0353_dp_m1e05q1 | 336.0 | 26.9 | 38 | 0.5755 | 0.03 |
| WS fdef MMFF94s K1 C20 w0.5 ε0.2 noQED | 2 | 100,100 | 42,42 | 20261112_2133_wcm_e20ffq0,20261112_2331_wso_e20c20q0 | 317.5 | 23.3 | 33 | 0.4917 | 0.0004 |
| PRCD fdef MMFF94s K4 C20 w0.5 ε0.05 +QED | 2 | 50,50 | 42,42 | 20261111_0441_p_m1e05r4c20q1,20261111_0529_c_e05ffs50q1 | 316.0 | 62.2 | 88 | 0.6636 | 0.0438 |

## 5. Ready-to-Submit Multi-Seed (`seed = 43..46`) & `PRTD` Verification Commands (Not Submitted — Awaiting Approval)

Note: `0` `PRTD` runs exist in `_david/output/` yet, and all `265` completed runs used `seed = 42`.
To complete `5`-seed verification on the Top-3 finalists (`K4 C10`, `K4 C20`, `K1 C10`) plus the missing `PRTD` comparators (`K=4` & `K=1`):

```bash
PY=$HOME/.local/share/venvs/global/bin/python
# 1) Top K=4 finalist (PRCD fdef MMFF94s K4 C10 ε=0.10 +QED, 717 series, HV 0.6057) (seeds 43..46):
for s in 43 44 45 46; do
  $PY -m _david.code.metacentrum.submit submit --name "p_m1e10r4c10q1_s${s}" scheme=PRCD color_ff=fdef minimize=True reference_conformers=4 max_conformers=10 epsilon=0.1 include_qed=True seed=${s}
done
# 2) Flagship K=4 finalist (PRCD fdef MMFF94s K4 C20 ε=0.10 +QED, 672 series, 2,199 hits, HV 0.6054) (seeds 43..46):
for s in 43 44 45 46; do
  $PY -m _david.code.metacentrum.submit submit --name "p_m1e10r4c20q1_s${s}" scheme=PRCD color_ff=fdef minimize=True reference_conformers=4 max_conformers=20 epsilon=0.1 include_qed=True seed=${s}
done
# 3) Top K=1 finalist (PRCD fdef MMFF94s K1 C10 ε=0.10 +QED, 750 series, HV 0.5267) (seeds 43..46):
for s in 43 44 45 46; do
  $PY -m _david.code.metacentrum.submit submit --name "p_m1e10r1c10q1_s${s}" scheme=PRCD color_ff=fdef minimize=True reference_conformers=1 max_conformers=10 epsilon=0.1 include_qed=True seed=${s}
done
# 4) PRTD K=4 comparator (fdef MMFF94s K4 C20 ε=0.10 +QED) (seeds 42..44):
for s in 42 43 44; do
  $PY -m _david.code.metacentrum.submit submit --name "t_m1e10r4c20q1_s${s}" scheme=PRTD color_ff=fdef minimize=True reference_conformers=4 max_conformers=20 epsilon=0.1 include_qed=True seed=${s}
done
# 5) PRTD K=1 comparator (fdef MMFF94s K1 C10 ε=0.10 +QED) (seeds 42..44):
for s in 42 43 44; do
  $PY -m _david.code.metacentrum.submit submit --name "t_m1e10r1c10q1_s${s}" scheme=PRTD color_ff=fdef minimize=True reference_conformers=1 max_conformers=10 epsilon=0.1 include_qed=True seed=${s}
done
```
