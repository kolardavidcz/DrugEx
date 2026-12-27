> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `_david/studies/filter_audit/` — Empirical Filter Proof & Dual-Mode `#Circles` Study

**Why:** Empirically test whether `consec_rotb <= 3` and binary PAINS/BRENK filters are scientifically justified for `NMNAT2` scaffold hopping from EGCG, benchmark modern industry alert suites (Novartis `NIBR`, Eli `Lilly` Demerits 2.1.0, RDKit 12 ChEMBL/NIH/Glaxo/Dundee catalogs, live UNM **Badapple 2.0** empirical promiscuity), and quantify Mode A (`#Circles` only) vs Mode B2 (`#Circles`-first + post-cluster member promotion).

**Producer:** [`_david/code/micro_studies/filter_proof_audit.py`](../../code/micro_studies/filter_proof_audit.py)  
**Implemented in production:** `scorecard.select_dual_mode_series()` and `scorecard.audit_medchem_catalogs()` in [`_david/code/analysis/scorecard.py`](../../code/analysis/scorecard.py).

## Contents
- [`Filter_Proof_Report.md`](Filter_Proof_Report.md) — Concise synthesis grounded in the tables below.
- [`tables/consec_rotb_distribution.tsv`](tables/consec_rotb_distribution.tsv) — Prevalence, ROCS/Shape/Color/QED/SA, MWU `p`, and Cliff's `d` across `<=3`, `==4`, `==5`, `>=6` bins.
- [`tables/consec_rotb_only_rejected_top.tsv`](tables/consec_rotb_only_rejected_top.tsv) — Top Flagship & WS molecules rejected *solely* by `consec_rotb > 3` (showing clean `Lilly=0.0, QED=0.71–0.85` `consec==4` benzamides).
- [`tables/medchem_catalog_benchmark.tsv`](tables/medchem_catalog_benchmark.tsv) — 16-catalog attrition table across EGCG, 40 wet-lab `NMNAT2` actives, Prior, Flagship, `PRCD noQED`, and `WS +QED`.
- [`tables/pains_alert_breakdown.tsv`](tables/pains_alert_breakdown.tsv) — Per-SMARTS rule hit counts and ROCS medians.
- [`tables/badapple_results.tsv`](tables/badapple_results.tsv) — Live UNM Badapple 2.0 (`database='badapple2'`) scaffold `pScore`s for `218` molecules (EGCG, 40 `NMNAT2` actives, Flagship Top-100 `#Circles`, and all 77 Flagship `PAINS_AB` hits).
- [`tables/dual_mode_circles_waterfall.tsv`](tables/dual_mode_circles_waterfall.tsv) — Mode A vs Mode B1 vs Mode B2 member-promotion rescue counts across 3 filter profiles.
- [`figures/`](figures/) — `fig01_consec_rotb_rocs.png`, `fig02_alert_catalogs_and_badapple.png`, `fig03_dual_mode_circles_rescue.png`.

## Key Settled Findings
1. `consec_rotb <= 3` is **not** justified as a hard gate: no ROCS hacking (`p = 0.469, d = +0.028` on Flagship), and `consec == 4` rejects drug-like `QED 0.71–0.85, Lilly 0.0` benzamides. Demote to soft diagnostic (or cap only `>= 6`).
2. `PAINS_AB`, `Glaxo`, Novartis `NIBR`, and `Lilly` each flag only **`2.5%` (1/40)** of wet-lab `NMNAT2` actives vs **`10.0%` (4/40)** for `BRENK`/`Dundee`/`SureChEMBL`.
3. Only `5/62` (`8.1%`) of Flagship `PAINS_AB` hits in Badapple 2.0 have high empirical promiscuity (`pScore >= 300`), supporting tiered post-cluster flagging (`NIBR` + `Lilly` demerits + `Badapple 2.0`) over blind binary deletion.
4. Dual-Mode `#Circles` + post-cluster member promotion retains **`982 / 1,079` (`91.0%`)** of Flagship Mode A circles under `Tiered_MedChem` (`+29` rescued; `+80` under `Strict_Gate0`; `+186` on `PRCD noQED`).
