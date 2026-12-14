# `diversity_audit` — Internal Diversity Metrics & Gate-0 MedChem Calibration

**Status:** Complete **AI-executed pre-research calibration** (`human_verified: false` in [`provenance.json`](provenance.json); generated `2026-12-05T21:26:40Z` at commit `548b47c7`).
> **CRITICAL STALENESS WARNING:** [`tables/*.tsv`](tables/), [`figures/`](figures/), and [`provenance.json`](provenance.json) reflect the **`2026-12-05` `NMNAT2` migration & `chromane_bioisostere` fix (`548b47c7`)**, whereas [`AGENT_FULL_CONTEXT.md`](AGENT_FULL_CONTEXT.md) and [`Diversity_and_Filter_Benchmark_Report.md`](Diversity_and_Filter_Benchmark_Report.md) / `.pdf` are **stale `2026-12-04` snapshots** still citing `ChEMBL DNMT1 (n=282)`, old pre-fix `Class B` counts (`596` vs live `540`), and pre-refactor code paths. **Always cite [`tables/*.tsv`](tables/) and [`provenance.json`](provenance.json), never the two stale `.md` reports.**

## Why
Calibrate post-RL diversity metrics (`#Circles`, `SEDiv@1k`, REINVENT 4 scaffold metrics, unfolded `#Substructures`), radius & runtime trade-offs, greedy shadowing order-of-operations, Gate-0 plausibility against real wet-lab `NMNAT2` actives, the `ECFP4 < 0.30` EGCG blind spot, and strict `Class B` scaffold-hop yield across `265` RL runs before final thesis analysis.

## What (Setup & Provenance)
- **Code & command:** [`_david/code/micro_studies/diversity_audit/`](../../code/micro_studies/diversity_audit/) (`python -m _david.code.micro_studies.diversity_audit`).
- **Benchmarks (`15` Tier-1 arms × `5,000` samples, `265` complete campaign runs, `40` curated `NMNAT2` actives):**
  - **Gate-0 (`clean_hit`):** `Desired == 1 ∧ QED ≥ 0.50 ∧ SA_raw ≤ 3.74 ∧ ¬PAINS_AB ∧ ¬BRENK ∧ ECFP4 < 0.30 ∧ consec_rotb ≤ 3 ∧ silly_walks ≤ 0.10`.
  - **Class B True Hop:** Gate-0 clean `∧ ¬{chromane, tetralin, dihydrobenzofuran, benzodioxane, chromane_bioisostere} ∧ MACCS < 0.50 ∧ GenMurk < 0.55`.

## Results
Verified directly from [`tables/`](tables/) and [`provenance.json`](provenance.json):

1. **Metric convergence vs `SEDiv@1k` inversion ([`metric_spearman_matrix.tsv`](tables/metric_spearman_matrix.tsv), [`tier1_12metric_benchmark.tsv`](tables/tier1_12metric_benchmark.tsv), `15` arms):**
   - `#Circles (d=0.60, Tc < 0.40)` correlates tightly with `R4_ScafSim70` (`ρ = 0.9679`), `Sub_clean` (`0.9679`), `R4_GenMurk` (`0.9464`), `TrueHop_d60` (`0.9393`), and `R4_IdMurk` (`0.9286`).
   - **`SEDiv_clean1k_d65` inverts winners** (`ρ = -0.1179` vs `Circ_d60`): dividing by `min(|S|, 1000)` ranks untrained `Prior (fdef, M1)` `#1` (`0.8992`, `258` clean hits) and low-yield `WS def M1 K4 +Q` (`0.4968`, `463` hits) far above `Flagship` (`0.2680`, `2,199` clean hits, `672` series). Never rank clean hits by `SEDiv@1k`; use `SEDiv_all_d65` only as an auxiliary collapse check (`EGCG Copy 0.121`, `OE_Mills_Dean 0.179` vs `Flagship 0.437`).
2. **Radius & runtime ([`tier1_12metric_benchmark.tsv`](tables/tier1_12metric_benchmark.tsv), [`runtime_benchmark.tsv`](tables/runtime_benchmark.tsv)):**
   - `Flagship / Prior` contrast is sharpest at `d=0.60` (`672 / 241 = 2.79×`) vs `d=0.65` (`437 / 232 = 1.88×`) vs `d=0.70` (`253 / 203 = 1.25×`).
   - Median `#Circles (d=0.60)` runtime across the 15 arms is **`40.31 ms/arm`** (`121.89 ms` on Flagship, max `419.56 ms`) — faster than `Sub_clean` (`95.22 ms` median).
3. **Greedy `#Circles` shadowing trap ([`shadowing_ablation.tsv`](tables/shadowing_ablation.tsv)):**
   - Filtering *after* `#Circles` wastes `34.79%–76.89%` of Stage-2 centers (`41.33%` / `446` dirty centers on Flagship) and silently drops `2.49%–19.22%` of valid clean series (`-39` / `-5.80%` Flagship; `-86` / `-19.07%` `fdef M1 K4 noQ`; `-59` / `-19.22%` `fdef M0 K4 noQ`). Always run **Gate-0 First → `#Circles`**.
4. **Gate-0 calibration on wet-lab `NMNAT2` actives (`n=40`, [`gate0_and_sillywalks_calibration.tsv`](tables/gate0_and_sillywalks_calibration.tsv)):**
   - Wet-lab `NMNAT2` actives trigger `PAINS_AB = 2.50%`, `BRENK = 10.00%`, `floppy_chain_gt3 = 0.00%`, and **`silly_walks = 0.00%`** (`p50 = 0.0556`, `p90 = 0.0650`), vs `7.20%–15.12%` `silly_walks` across RL arms (`11.81%` Flagship) — confirming Gate-0 cleanly admits true `NMNAT2` leads.
5. **`ECFP4 < 0.30` EGCG blind spot & Class A/B split ([`flagship_ecfp4_blindspot_all_clean.tsv`](tables/flagship_ecfp4_blindspot_all_clean.tsv), [`flagship_top10_vs_true_hops.tsv`](tables/flagship_top10_vs_true_hops.tsv)):**
   - Across Flagship's `2,199` clean hits (`ECFP4` `0.0482–0.2800`, med `0.1205`), **7 of Top-10 overall** are `Class A Bioisosteres` (Rank `#1` is a de-hydroxylated chromane benzoate: `ROCS = 1.3243`, `ECFP4 = 0.2222`, `MACCS = 0.8056`, `GenMurk = 1.0000`). Live Flagship partition: **`438` Class A hits (`172` series)** vs **`1,761` Class B True Hops (`540` `TrueHop_d60` series)**.
6. **265-run campaign robustness ([`campaign_265_class_b_factorial.tsv`](tables/campaign_265_class_b_factorial.tsv), [`campaign_265_epsilon_transition.tsv`](tables/campaign_265_epsilon_transition.tsv)):**
   - `PRCD fdef +QED` (`n=56`) holds `77 / 78` global pooled Class B Rank-1 Pareto hits (max `675` Class B series, max `HV_3D_true_hop 0.6137`). All `97` `WS` runs cap at `≤ 462` Class B series, `0` global Rank-1 hits, `19.5–24.3%` median floppy chains, and `14.5–19.6%` median `silly_walks`.
   - In `PRCD fdef +QED`, raising `ε` from `0.00` to `0.10` lifts median Class B series `11.6×` (`50.5 → 588.0`) while collapsing median top fused-core share `24.52% → 3.92%`.

## Caveats & Limits
- Marked `human_verified: false` in `provenance.json`; requires human review before final thesis inclusion.
- Do **not** edit existing hashed files inside `tables/`, `figures/`, or the two `.md`/`.pdf` reports without regenerating via `python -m _david.code.micro_studies.diversity_audit` (updating `provenance.json` SHA-256 digests).
- `AGENT_FULL_CONTEXT.md` and `Diversity_and_Filter_Benchmark_Report.{md,pdf}` contain stale pre-`ab53788c` `DNMT1` prose and numbers.

## Files
- **Live authoritative outputs:** [`provenance.json`](provenance.json), [`tables/`](tables/) (`9` TSVs), [`figures/`](figures/) (`fig01`..`fig05`).
- **Stale `2026-12-04` prose snapshots *(do not cite numbers from these)*:** [`AGENT_FULL_CONTEXT.md`](AGENT_FULL_CONTEXT.md), [`Diversity_and_Filter_Benchmark_Report.md`](Diversity_and_Filter_Benchmark_Report.md), `Diversity_and_Filter_Benchmark_Report.pdf`.
