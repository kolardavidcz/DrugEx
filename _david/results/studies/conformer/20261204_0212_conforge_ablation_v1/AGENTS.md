# `20261204_0212_conforge_ablation_v1` — Closing 5-Arm Conformer Ablation

**Status:** Complete **closing conformer study** (decision locked in [`../../../DECISIONS.md`](../../../DECISIONS.md) `2026-12-04`).
> **CRITICAL TARGET CAVEAT (`2026-12-05`):** Both [`REPORT.md`](REPORT.md) and [`report.md`](report.md) predate the `NMNAT2` target realignment and cite `ChEMBL1993 DNMT1` ROC-AUC as biological validation. **`DNMT1` (`CHEMBL1993`) is NOT the thesis target** (`NMNAT2`, `UniProt Q9BZQ4`). **Never cite `chembl_auc_*` / `ChEMBL_DNMT1` enrichment as biological validation for `NMNAT2`.**

## Why
Test whether deleting MMFF94s electrostatics (`NoEstat`), swapping `RDKit ETKDGv3` for `CDPKit CONFORGE`, or replacing stock `MMFF94s` with Wahl's `MMFF94S_RTOR` torsion library improves over our production `RDKit ETKDGv3 + MMFF94s (D=78.4)` pipeline.

## What (Setup & Provenance)
- **Code & PBS job:** [`protocol_ablation.py`](../../../code/micro_studies/conformer/protocol_ablation.py); PBS `26264947.pbs-m1.metacentrum.cz` (`16` CPUs / `13` workers, `01:41:31`, exit `0`; [`config.json`](config.json), [`submission.json`](submission.json)).
- **Cohort (`n = 2,688` unique in-bounds molecules, [`cohort.tsv`](cohort.tsv)):** `1` EGCG + `276` historical `ChEMBL1993 DNMT1` + `1,411` RL cross-sample (`280` `N`-aryl amides, `602` catechols/pyrogallols, `163` biaryls, `632` other) + `1,000` Papyrus prior. Settings: `K=4` Rule B EGCG bank (`references/egcg_*.sdf`), `C=20`, `max_isomers=4`.

## Results
Verified from [`arm_summary.tsv`](arm_summary.tsv), [`reference_audit.tsv`](reference_audit.tsv), [`summary.json`](summary.json), and [`cohort_metrics.tsv`](cohort_metrics.tsv):

| Arm | Label | Mean confs | Timeouts | Gen CPU (s/mol) | ROCS CPU (s/mol) | Total CPU (h) | Prior `p85` | RL amide twist (°) | RL catechol H-bond | Mean `R_gyr` (Å) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current` | `RDKit MMFF94s (D=78.4)` | `31.68` | `73` | `3.360` | `1.453` | `3.593` | `0.7715` | `2.39°` | `0.6778` | `4.4127` |
| `noestat` | `RDKit MMFF94s (NoEstat)` | `31.68` | `73` | `3.312` | `1.452` | `3.557` | `0.7718` | `2.39°` | `0.6720` | `4.4127` |
| `conforge_noestat` | `CONFORGE RTOR (NoEstat)` | `35.77` | `7` | `0.468` | `1.971` | `1.821` | `0.7806` | `0.41°` | **`1.0000`** | `4.3748` |
| `conforge_d78.4` | `CONFORGE RTOR (D=78.4)` | `35.76` | `8` | `0.751` | `1.974` | `2.034` | `0.7786` | `0.41°` | **`1.0000`** | `4.3749` |
| `conforge_stock_d78.4` | `CONFORGE Stock MMFF94s (D=78.4)` | `35.71` | `8` | `0.749` | `1.967` | `2.028` | `0.7786` | `0.29°` | **`1.0000`** | `4.3755` |

- **Null #1 (`noestat` vs `current`):** RL (`n=1,411`) `ρ = 0.99854`, `MAD = 0.00159`, `p = 0.249`, Top-250 Jaccard `0.9685`; All (`n=2,688`) `ρ = 0.99930`, `MAD = 0.00166`; EGCG ref bank mean heavy-atom RMSD `0.0057 Å`, cross-combo `1.99993`. `D=78.4` already damps Coulomb forces cleanly.
- **Null #2 (`RTOR` vs stock `MMFF94s` in CONFORGE):** RL `ρ = 0.99638`, `MAD = 0.00112`, `p = 0.337`, Top-250 Jaccard `0.9841`; `n=277` panel `ρ = 0.99913`, `MAD = 0.00015`, Top-250 Jaccard `1.000`.
- **Engine swap (`CONFORGE` vs `RDKit current`):** `4.5–7.2×` faster conformer generation (`0.468–0.751 s` vs `3.360 s/mol`), **but** diverges from our `265`-run baseline (`RL ρ = 0.788–0.797`, `MAD = 0.043`, Top-50 Jaccard `0.429–0.449`), flattens `N`-aryl amides (`0.29–0.41°` vs `2.39°`), locks **`100.0%`** of RL catechols into intramolecular *ortho* `O-H...O` H-bonds (`0.678` in RDKit), compacts `R_gyr` (`4.375` vs `4.413 Å`), and shifts EGCG colour agreement to `0.8847`.
- **Settled Decision:** Keep `RDKit ETKDGv3 + MMFF94s (D=78.4, model 1)` permanently; no RL reruns needed.

## Caveats & Limits
- Do **not** cite `chembl_auc_10uM` / `chembl_auc_1uM` / `EF5%` (`0.5625` vs `0.416–0.430`) as `NMNAT2` evidence ([`../../../DECISIONS.md`](../../../DECISIONS.md) `2026-12-04` & `2026-12-05`). Notice [`REPORT.md`](REPORT.md) and [`report.md`](report.md) still include that superseded `DNMT1` framing.
- Conformer-justification rests on cross-run comparability (`265+` runs), crystal benchmarks (`McNutt 2023`, `Gürsoy 2017`), and avoiding CONFORGE's `100%` catechol H-bond locking.

## Files
[`arm_summary.tsv`](arm_summary.tsv), [`reference_audit.tsv`](reference_audit.tsv), [`cohort_metrics.tsv`](cohort_metrics.tsv) (`96` rows), [`egcg_self_recovery.tsv`](egcg_self_recovery.tsv), [`cohort.tsv`](cohort.tsv), [`ablation_merged.tsv`](ablation_merged.tsv), `scores_{current,noestat,conforge_noestat,conforge_d78.4,conforge_stock_d78.4}.tsv`, [`summary.json`](summary.json), [`config.json`](config.json), [`submission.json`](submission.json), [`REPORT.md`](REPORT.md) *(pre-`NMNAT2`)*, [`report.md`](report.md) *(pre-`NMNAT2`)*, `figures/` (`01`..`04`), `references/` (`egcg_*.sdf`).
