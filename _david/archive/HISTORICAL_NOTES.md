# Retired / Superseded Historical Notes & Archived Docs

> [!CAUTION] PROVENANCE ARCHIVE ONLY — DO NOT TAKE INSPIRATION FROM PAST RUNS
> - **Never take design, hyperparameter, or methodological inspiration** from archived past runs (`_david/output/archive/`), archived reports (`_david/archive/old_reports/`), or any retired choice listed below.
> - Every retired setting was deliberately changed for documented scientific or supervisor reasons — do not copy, revive, or extrapolate from legacy configs, scoring schemes, or archived run trends when designing new experiments.
> - Consult this file strictly for audit provenance or source-paper errata. Design all new work exclusively from live [`../BASE_FACTS.md`](../BASE_FACTS.md) and [`../code/rl/config.py`](../code/rl/config.py).

## Stored Reference Errata & Zero-Context Provenance Notes

*(Also recorded directly inside each paper's `.md` conversion under `bakalarska_prace/papers/` and in the `notes` column of `_david/data/references/nmnat2_egcg_analogs_curated.tsv`.)*

- **`Cuřínová 2026`:** Table 2 (`p. 920`) misprints `R3 = H` for `7a–7e`; Scheme 3 (`p. 918`) and `WO2024170772A1` (`p. 114`) prove `R3 = Ph`. Scheme 3 also swaps `7e`/`7a`, `3b-Ar`/`3a-Ar`, and `R1`/`R4` labels on `11a/11b`.
- **`WO2024170772A1`:** Ex. `19, 24, 31, 36` misprint `ethenone` instead of `ethanone`; `Ex. 65` draws `N4-methyl` (`1-methyl-2-phenyl`) whereas `Cuřínová 2026` `7a` is `N1-methyl` (`1-methyl-3-phenyl`).
- **`Tribble 2024`:** Fig. 8D caption (`p. 10`) prints *"negative electrostatics (blue)"*, while main text (`p. 5`) and the legend confirm **positive electrostatics (blue)**.
- **Kumar & Zhang (2018):** Tversky equation & Fig. 3 misprint denominator as `O_ab + α O_a + β O_b` instead of `O_ab + α(O_a - O_ab) + β(O_b - O_ab)`.
- **Saldívar-González / Medina-Franco (2018):** 5-azacytidine appears only in §4 (*RASSF1A* comparator), not §3.
- **Saurabh et al. (2023):** cMyc inhibitor is `10074-A4`, not `10058-F4`.
- **TEMPL (Fülöp et al., 2025):** Polaris `<2 Å` is **`70.8%`** (Table 1A & Discussion), not `75.4%` in body text.
- **Riniker & Landrum (2015):** Fig. 7 plotted TFD ticks are `<0.05, <0.1, <0.15, <0.2, <0.3` (caption differs).

## Retired Pipeline & Filter Choices

- **[RETIRED 2026-12-19]** *`PRTD` (`ParetoTanimotoDistance`) reward scheme:* Dropped per supervisor feedback; active pure-`ETKDGv3` thesis runs use `PRCD` as the sole Pareto scheme. Historical `PRTD` runs remain archived under `_david/output/archive/`.
- **[ARCHIVED 2026-12-19]** *Legacy `_david/output/` run split:* Moved all pre-pure-`ETKDGv3` runs into `_david/output/archive/` (`archive/MMFF94s/` for `m=1`, `archive/ETKDG_mmff_ref/` for legacy `m=0` runs whose `reference.sdf` used MMFF94s energies & 70 epochs, and `archive/incomplete/` + `_david/output/.pull_ignore` for failed runs). Default `analysis/` scans exclude `archive/` so live views stay pure-`ETKDGv3`; pass `--include-archive` to cross-check archived runs.
- **[SUPERSEDED 2026-12-18 by pure `ETKDGv3`]** `2026-11-10` *`MMFF94s` (`dielectric = 78.4, dielectric_model = 1`) relaxation default:* Retired to [`code/mmff94s.py`](code/mmff94s.py) after supervisor feedback and the [`20261218_nmnat2_neutral_audit`](../results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md). Whenever referencing historical `minimize=True` runs in thesis prose, keep `dielectric = 78.4, model = 1` labelled **uniform dielectric screening**, never an implicit solvent model.
- **[SUPERSEDED 2026-12-20 by `Butina(RMSD_pred)`]** `2026-12-18` *Sequential greedy heavy-atom `RMSD > 0.5 Å` reference-bank selection (`greedy_rmsd`, previously misattributed to McNutt 2023 which used UFF-energy sorting):* Replaced by density-ranked Taylor–Butina (`Butina 1999`, `reordering=True`) on `M = 250` unpruned `ETKDGv3` conformers at PubChem3D's `RMSD_pred` cutoff (`Bolton et al. 2011`; `0.6 Å` for EGCG).
- **[SUPERSEDED 2026-12-18]** `2026-11-10` / `2026-11-17` *Farthest-point (Rule A) & ascending MMFF94s-energy (Rule B) reference-bank selection:* Retired alongside `MMFF94s` relaxation.
- **[SUPERSEDED 2026-12-18]** `2026-11-12` *MMFF94s stereo-inversion drop inside `_relax`:* Archived in [`code/mmff94s.py`](code/mmff94s.py); pure `ETKDGv3` reference stereo checking remains in [`../code/rl/conformers.py`](../code/rl/conformers.py).
- **[SUPERSEDED 2026-12-18 — v9 Gate-1]** *Hard `consec_rotb <= 3` MedChem exclusion:* Demoted to diagnostic-only (`DIAG_ROTB_THRESHOLD = 3`, `COLLAPSE_CACHE_VERSION = 9`) after [`Filter_Proof_Report.md`](../results/studies/filter_audit/Filter_Proof_Report.md) showed clean drug-like benzamides (`consec_rotb = 4`, `Lilly_demerits = 0`, `ROCS > 1.07`) were falsely excluded.
- **[SUPERSEDED 2026-12-17]** *Class B 6,6-benzofused (`chromane_bioisostere`) SMARTS ban:* Removed from Class A/B separation; live Class A/B uses pure 2D EGCG scaffold distance (`Murcko Tc >= 0.50` or `GenMurk Tc >= 0.70`).
- **[HISTORICAL NOTE — 2026-11-10]** *Unscaled `[0, 2]` ROCS in `WS`:* Live `rl/objectives.py` scales ROCS onto `[0, 1]` via `ROCS_PUBLISHED_MAX = 2.0`, superseding the early Nov 10 unscaled-`WS` note.
- **[REMOVED 2026-12-18]** Legacy off-target `ChEMBL1993 DNMT1` study folders (`20261204_0212_conforge_ablation_v1/`, `svk_archive/`) and the stale `2026-12-04` `Diversity_and_Filter_Benchmark_Report.pdf` were deleted from `_david/results/studies/`.

## Archived Old Reports (`old_reports/`)

**Naming convention:** Prefix archived files as `AI_UNREVIEWED_<name>` by default; use `FOR_HUMAN_<name>` when a file contains a synthesis David should still review. Every archived file carries a top editorial header recording when it was written, why it is retired, and the editorial comment date.

- [`old_reports/AI_UNREVIEWED_CHANGED.md`](old_reports/AI_UNREVIEWED_CHANGED.md) — **Written:** `2026-11-10` (updated `2026-12-05`) · **Editorial note (`2026-12-18`):** Describes retired `MMFF94s`/Rule-B pipeline and old `scorers/` layout; replaced by [`../code/AGENTS.md`](../code/AGENTS.md) and [`../BASE_FACTS.md`](../BASE_FACTS.md).
- [`old_reports/AI_UNREVIEWED_DIAGNOSTIC_NOTES.md`](old_reports/AI_UNREVIEWED_DIAGNOSTIC_NOTES.md) — **Written:** `2026-11-26` (updated `2026-12-05`) · **Editorial note (`2026-12-18`):** Proposed backlog whose items were either implemented in `rl/` + `analysis/` or retired alongside `MMFF94s`.
- [`old_reports/AI_UNREVIEWED_diversity_audit_AGENT_FULL_CONTEXT_20261204.md`](old_reports/AI_UNREVIEWED_diversity_audit_AGENT_FULL_CONTEXT_20261204.md) — **Written:** `2026-12-04` · **Editorial note (`2026-12-18`):** Pre-`NMNAT2` snapshot citing retired `ChEMBL1993 DNMT1` and pre-fix Class B counts; replaced by [`../results/studies/diversity_audit/tables/`](../results/studies/diversity_audit/tables/).
- [`old_reports/AI_UNREVIEWED_diversity_audit_Benchmark_Report_20261204.md`](old_reports/AI_UNREVIEWED_diversity_audit_Benchmark_Report_20261204.md) — **Written:** `2026-12-04` · **Editorial note (`2026-12-18`):** Same pre-`NMNAT2` snapshot with stale Class B counts; replaced by live `diversity_audit/tables/` and [`../results/studies/filter_audit/Filter_Proof_Report.md`](../results/studies/filter_audit/Filter_Proof_Report.md).
- [`old_reports/AI_UNREVIEWED_conforge_ablation_v1_report_dup_20261204.md`](old_reports/AI_UNREVIEWED_conforge_ablation_v1_report_dup_20261204.md) — **Written:** `2026-12-04` · **Editorial note (`2026-12-18`):** Duplicate lowercase report from the deleted off-target `DNMT1` CONFORGE ablation; superseded on `NMNAT2` by [`../results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md`](../results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md).
