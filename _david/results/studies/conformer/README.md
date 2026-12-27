> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `_david/results/studies/conformer/` — Conformer Generation & Reference-Bank Studies

Live conformer protocol (`pure ETKDGv3`, greedy heavy-atom `RMSD > 0.5 Å` reference bank, `K = 4, C = 20`) is recorded in [`../../../BASE_FACTS.md`](../../../BASE_FACTS.md) and backed by [`20261218_nmnat2_neutral_audit/REPORT.md`](20261218_nmnat2_neutral_audit/REPORT.md). Earlier `MMFF94s` / Rule-A / Rule-B studies remain below for historical provenance (see [`../../../archive/HISTORICAL_NOTES.md`](../../../archive/HISTORICAL_NOTES.md)).

## Generator Code & Subfolder Router
Code lives in [`_david/code/micro_studies/conformer/`](../../../code/micro_studies/conformer/) (`nmnat2_neutral_audit.py`, `study.py`, `cross_study.py`, `protocol_ablation.py`, `figures.py`, `cross_figures.py`, `config.py`).

| Folder | Design & Cohort | Status / Key Outcome |
| :--- | :--- | :--- |
| [`20261218_nmnat2_neutral_audit`](20261218_nmnat2_neutral_audit/REPORT.md) | **Live neutral `NMNAT2` audit** (`103` wet-lab analogs + `80` RL leads: pure `ETKDGv3` vs `MMFF94s` vs `CONFORGE`) | Backs pure `ETKDGv3` (`p = 0.64–0.90` tied enrichment, `0/40` severe steric clashes, `200×` flatter rings) |
| [`20261117_2219_prior1000_cross_rule_b`](20261117_2219_prior1000_cross_rule_b/README.md) | `50 × 1,000` prior self-recovery & cross-similarity (`ETKDG`, `MMFF94s_e78.4`, `UFF`, `default`, 44c) | `ETKDG` hits `100%` Rank-1 (`49/49`) at `K=4, C=20`; `2D/3D ρ = 0.105–0.110` |
| [`20261117_2219_egcg_rule_b_self_similarity`](20261117_2219_egcg_rule_b_self_similarity/README.md) | Historical Rule-B EGCG self-recovery (`1,500` cells, `fdef`, MetaCentrum 44c) | Historical `MMFF94s` vs `ETKDG` vs `UFF` self-recovery archive |
| [`20261116_egcg_vs_prior1000`](20261116_egcg_vs_prior1000/README.md) | EGCG queried against `1,000` prior candidates (`default`) | Historical Rule-A baseline (`2D ECFP4 vs 3D ρ = 0.0864`) |
| [`20261116_0312_prior1000_cross`](20261116_0312_prior1000_cross/README.md) | `50 × 1,000` prior pairs (`Rule A`) | Superseded by `20261117_2219_prior1000_cross_rule_b` |
| [`20261111_0604_egcg_final_self_similarity`](20261111_0604_egcg_final_self_similarity/README.md) | Initial EGCG self-recovery (`Rule A`, WSL 4c) | Historical; has [`REPORT.md`](20261111_0604_egcg_final_self_similarity/REPORT.md) |
