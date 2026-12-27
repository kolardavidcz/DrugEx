> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Empirical Filter Calibration & Dual-Mode `#Circles` Audit (`NMNAT2`)

**Generator:** [`_david/code/micro_studies/filter_proof_audit.py`](../../../code/micro_studies/filter_proof_audit.py)  
**Target & Reference:** Human `NMNAT2` (`UniProt Q9BZQ4`), 40 non-EGCG wet-lab actives (`_david/data/references/nmnat2_egcg_analogs_curated.tsv`) + EGCG query + Flagship (`20261111_0443_p_m1e10r4c20q1`), Prior, `PRCD noQED` (`20261111_0443_p_m1e10r4c20q0`), and `WS +QED` (`20261111_0521_w_e05q1`).

---

## 1. Hard Proof on `consec_rotb <= 3` (`tables/consec_rotb_distribution.tsv`)

- **No ROCS reward hacking on Flagship or WS:**
  - **Flagship (`PRCD fdef +QED`, `n = 3,082` desired uniques):** `consec_rotb > 3` is `7.88%` (`243` mols: `5.55%` at `==4`, `1.85%` at `==5`, `0.49%` at `>=6`). ROCS is statistically indistinguishable between `>3` (`med = 0.9118`, `p90 = 1.0113`) and `<=3` (`med = 0.9140`, `p90 = 1.0061`; Mann–Whitney U `p = 0.469`, Cliff's `d = +0.028`). At `==4`, `med = 0.9075` (`p = 0.848`, `d = +0.009`), `QED med = 0.703`, `SA med = 2.64`.
  - **`PRCD fdef noQED` (`n = 4,053`):** `consec_rotb > 3` (`15.37%`) actually has **significantly lower** ROCS (`0.9336` vs `0.9674`, `p < 1e-5`, Cliff's `d = -0.275`; at `>=6`, `d = -0.540`).
  - **`WS fdef +QED` (`n = 1,693`):** `consec_rotb > 3` is `28.29%` (`16.95%` at `==4`, `7.32%` at `==5`, `4.02%` at `>=6`) with identical ROCS (`0.8729` vs `0.8707`, `p = 0.774`, `d = -0.009`); only `>=6` drops (`0.8531`, `p = 0.0034`, `d = -0.211`).
- **False rejections at `consec_rotb == 4` (`tables/consec_rotb_only_rejected_top.tsv`):**
  - Top Flagship hits passing QED, SA, PAINS, BRENK, NIBR, and **Lilly Demerits (`0.0`!)** rejected *solely* by `consec_rotb == 4` include clean `Phe`-like benzamides such as `O=C(NC(Cc1ccccc1)CC1CCCC1)c1ccc(F)cc1` (`ROCS 1.120`, `QED 0.816`, `SA 2.27`, `Lilly 0.0`) and `O=C(NC(C(=O)CC1CCCC1)c1ccccc1)c1ccc(F)cc1` (`ROCS 1.104`, `QED 0.845`, `SA 2.46`, `Lilly 0.0`).
- **Conclusion:** Remove `consec_rotb <= 3` as a hard pre-filter; retain `consec_rotb` as a soft diagnostic column (or cap only extreme `>= 6` spaghetti chains, `0.49%` on Flagship).

---

## 2. PAINS & Industry MedChem Catalogs + Live Badapple 2.0 (`tables/medchem_catalog_benchmark.tsv`, `tables/badapple_results.tsv`)

| Dataset | `n` | `PAINS_A` | `PAINS_B` | `PAINS_AB` | `Glaxo` | `BRENK`/`Dundee` | `SureChEMBL` | `NIBR` (Novartis) | `Lilly` Fail (Med Demerit) | Badapple 2.0 Med (`>=300`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **EGCG (query)** | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% (`248`) | `193.0` (`0%`) |
| **`NMNAT2` Actives** | 40 | **0.0%** | **2.5%** | **2.5%** | **2.5%** | **10.0%** | 10.0% | **2.5%** | **2.5%** (`0.0`) | **`16.0` (`2.5%`)** |
| **Prior (`fdef` Des)** | 646 | 2.5% | 2.0% | 4.3% | 4.5% | 34.5% | 18.0% | 4.5% | 29.3% (`26.0`) | — |
| **Flagship (`+QED` Des)** | 3,082 | 2.2% | 0.3% | **2.5%** | **1.8%** | 10.7% | 3.9% | **1.1%** | 11.0% (`13.0`) | Top-100: `159.0` (`4.6%`) |
| **`PRCD noQED` (Des)** | 4,053 | 11.4% | 3.0% | 14.2% | 2.1% | 30.7% | 13.1% | 9.8% | 33.4% (`40.0`) | — |
| **`WS +QED` (Des)** | 1,693 | 2.3% | 1.2% | 3.3% | 11.3% | 38.7% | 20.1% | 5.7% | 30.5% (`26.0`) | — |

- **Empirical validation of Baell & Nissink (2018) / Capuzzi et al. (2017):**
  - On the **40 real `NMNAT2` actives**, `PAINS_AB`, `Glaxo`, Novartis `NIBR`, and `Lilly` each flag only **1/40 (`2.5%`)** (the sole catechol active), whereas `BRENK`/`Dundee`/`SureChEMBL` flag **4/40 (`10.0%`)** (rejecting 2 active anilines + 1 alkyne).
  - Querying **Badapple 2.0** (`database='badapple2'`) live on all `77` Flagship `PAINS_AB` hits (`62` in DB): median `pScore = 200.5`, with **only `5/62` (`8.1%`) reaching high empirical promiscuity (`pScore >= 300`)** — compared to `4/87` (`4.6%`) on Flagship Top-100 `#Circles` and `1/40` (`2.5%`, median `16.0`) on `NMNAT2` actives. Thus PAINS should **not** be ignored (EGCG itself has `Lilly = 248`, `Badapple = 193`, and `noQED` explodes to `14.2%` `PAINS_AB` / `9.8%` `NIBR`), **nor** blindly used as a sole binary killer without tiered alerts (`NIBR` / `Lilly` demerits / `Badapple 2.0`).

---

## 3. Dual-Mode `#Circles` Waterfall & Post-Cluster Member Promotion (`tables/dual_mode_circles_waterfall.tsv`)

| Arm | Filter Profile | Mode A (`#Circles` Only) | Mode B1 (Filter-First) | Mode B2 Clean Centroids | Mode B2 Rescued Siblings | **Mode B2 Surviving** | All-Flagged Circles |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Flagship `+QED`** | `Tiered_MedChem` (`!PAINS_AB,!Glaxo,!NIBR`) | **1,079** | 961 | 953 | **+29** | **982 (`91.0%`)** | 97 |
| **Flagship `+QED`** | `Lilly_Tiered` (`!PAINS_AB,Lilly_pass`) | **1,079** | 888 | 866 | **+57** | **923 (`85.5%`)** | 156 |
| **Flagship `+QED`** | `Strict_Gate0` (`+!BRENK,rotb<=3`) | **1,079** | 802 | 769 | **+80** | **849 (`78.7%`)** | 230 |
| **`PRCD noQED`** | `Tiered_MedChem` | **1,362** | 753 | 663 | **+186** | **849 (`62.3%`)** | 513 |
| **`WS +QED`** | `Tiered_MedChem` | **1,301** | 860 | 835 | **+47** | **882 (`67.8%`)** | 419 |

**Takeaway:** Running **Mode A (`#Circles` ONLY)** proves generator diversity independently (`1,079` Flagship desired circles), while **Mode B2 (`#Circles`-first with full cluster retention + post-cluster member promotion)** rescues **29–80** circles on Flagship (and **181–186** on `noQED`) that blind centroid dropping would lose — outperforming filter-first Mode B1 on every RL arm.
