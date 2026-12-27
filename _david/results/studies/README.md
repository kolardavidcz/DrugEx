> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `_david/results/studies/` — Standalone Micro-Studies Index

AI-assisted pre-research benchmarks and standalone audits. Verify numbers directly against the raw `.tsv` / `.json` files in each study folder and against [`../../BASE_FACTS.md`](../../BASE_FACTS.md) before citing in the thesis. For retired methods and archived reports, see [`../../archive/HISTORICAL_NOTES.md`](../../archive/HISTORICAL_NOTES.md).

## Study Categories

| Folder | Scope & Purpose | Primary Artifacts | Notes |
| :--- | :--- | :--- | :--- |
| [`conformer/README.md`](conformer/README.md) | Conformer engine, reference-bank, and `NMNAT2` validation studies (`6` folders) | [`20261218_nmnat2_neutral_audit/REPORT.md`](conformer/20261218_nmnat2_neutral_audit/REPORT.md), [`20261117_2219_prior1000_cross_rule_b/README.md`](conformer/20261117_2219_prior1000_cross_rule_b/README.md) | `20261218_nmnat2_neutral_audit` backs the live pure-`ETKDGv3` protocol |
| [`filter_audit/README.md`](filter_audit/README.md) | `consec_rotb` proof, 16-catalog MedChem benchmark, Badapple 2.0, and Dual-Mode `#Circles` rescue | [`Filter_Proof_Report.md`](filter_audit/Filter_Proof_Report.md), [`tables/`](filter_audit/tables/), [`figures/`](filter_audit/figures/) | Backs approved v9 Gate-1 (`consec_rotb` diagnostic-only) and `scorecard.select_dual_mode_series()` |
| [`diversity_audit/README.md`](diversity_audit/README.md) | FAIR calibration of `#Circles`, `SEDiv@1k`, `#Substructures`, and MedChem gates vs `NMNAT2` actives | [`tables/`](diversity_audit/tables/), [`figures/`](diversity_audit/figures/), [`provenance.json`](diversity_audit/provenance.json), [`circles_calibration/REPORT.md`](diversity_audit/circles_calibration/REPORT.md) | Use live `tables/*.tsv` (`2026-12-04` prose snapshots archived in `_david/archive/old_reports/`) |
| [`parameter_statistics/`](parameter_statistics/) | Run-level seed-noise floor, matched-block contrasts, and collapse cliffs across the campaign | [`parameter_statistics_report.md`](parameter_statistics/parameter_statistics_report.md) | Dec 14 audit (predates v9 Gate-1 and pure-`ETKDGv3` pivot) |
| [`basin/README.md`](basin/README.md) | Historical `MMFF94s (D=78.4)` conformer basin collapse and intra-basin ROCS spread (`3` folders) | [`20261117_metastudy_default_e05/README.md`](basin/20261117_metastudy_default_e05/README.md), [`20261117_basin_collapse/README.md`](basin/20261117_basin_collapse/README.md) | Historical provenance for retired `MMFF94s` runs |
| [`literature_audit/`](literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md) | 53-paper Citation Guard audit & ranked code/documentation weakspot review (`2026-12-25`) | [`AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md`](literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md) | Applies the 3-tag `[BENCHMARKED PARAMETER]` / `[BENCHMARKED OUTCOME]` / `[USED]` hierarchy to `_david/code/` and `bakalarska_prace/` |
| [`dossiers/`](dossiers/) | Standalone Typst decision-defense PDF dossiers grounded in `assets/dossier_data.json` | `01_Diversity_and_Circles_Dossier.pdf` .. `05_Compute_and_Pool_Dossier.pdf` | Built via `_david/code/micro_studies/build_dossier_assets.py` + `typst compile` |
