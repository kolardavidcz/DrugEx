# `_david/BASE_FACTS.md` — Verified Human-Confirmed Project Ground Facts

> **Scope:** Strictly verified biological, data, and live-code ground facts confirmed directly by David.
> Unreviewed AI hypotheses live in [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md); retired methods, stored reference errata, and legacy-run caveats live in [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md).

---

## 1. Biological Target — Human `NMNAT2`

- **Thesis target:** Human **`NMNAT2`** (`UniProt Q9BZQ4`, `307 aa`; `0` experimental PDB structures and `0` ChEMBL records), receptor-free 3D ligand-based scaffold hopping starting from **`(-)-epigallocatechin-3-gallate (EGCG)`**, consulted with Prof. Andrea Brancale (UCT Prague).
- **Curated wet-lab benchmark (held-out validation only):** [`_david/data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) — `105` unique compounds (`EGCG` + `103` tested non-EGCG analogs [`40` active, `22` potent `≤ 500 nM`, `63` inactive] + `1` intermediate `6a`, compiled from Tribble et al. 2024, Patent `WO2024170772A1`, and Cuřínová et al. 2026).

## 2. Live Pipeline & Evaluation Ground Facts

- **Upstream core boundary:** `drugex/` stays read-only (`FAILURE_VALUES` in `drugex/training/scorers/properties.py` is the lone intentional exception).
- **Conformer protocol (pure `ETKDGv3`, Taylor–Butina on PubChem3D `RMSD_pred`, updated 2026-12-20):** Active RL (`_david/code/rl/`) uses pure RDKit `ETKDGv3`, `PROTONATE = False` (keeps neutral polyphenol EGCG), `CANONICALIZE_TAUTOMER = True`, stereo-verified `K = 4` EGCG reference bank selected via density-ranked Taylor–Butina sphere-exclusion clustering (`Butina 1999`, `reordering=True`) on exact symmetry-aware heavy-atom pairwise RMSDs of `M = 250` unpruned `ETKDGv3` conformers at PubChem3D's size/flexibility-scaled `RMSD_pred` cutoff (`Bolton et al. 2011` Eqs. 1–2; `Kim et al. 2013`; `0.6 Å` for EGCG, auto-capping rigid queries), and `C = 20` candidate conformers × up to `4` stereoisomers. **Why pure `ETKDGv3`:** CSD-calibrated torsion geometry avoids force-field ring distortion and compute overhead while matching `NMNAT2` active enrichment with zero steric-clash hacking on generated leads ([`20261218_nmnat2_neutral_audit/REPORT.md`](results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md)).
- **Reward schemes & ROCS scale:** Active pure-`ETKDGv3` thesis runs use **`PRCD` only** (`PRTD` retired `2026-12-19` per supervisor feedback; historical `PRTD` runs archived under `_david/output/archive/`). `PRCD` ranks on multi-objective Pareto fronts (ignoring objective `thresholds`); `WS` converts `thresholds` into adaptive per-batch weights (`drugex/training/rewards.py`). RDKit `TanimotoCombo` spans `[0, 2]`; `rl/objectives.py` scales onto `[0, 1]` via `ROCS_PUBLISHED_MAX = 2.0`, while `analysis/` reports `[0, 2]`.
- **Wave-1 RL calibration & sampling defaults (settled `2026-12-19`, synced with upstream `CDDLeiden/DrugEx` PR #25):** `n_samples = 1,000`, `batch_size = 128`, `epochs = 100`, `min_epochs = 40`, `patience = 20`, `criteria = desired_ratio` (protects against mode collapse via `unique.Desired / ntot`), `n_prior = 10,000`, `n_final = 10,000`; stopping thresholds `ROCS = prior p90`, `SA = EGCG (3.74)`, `QED = 0.50` (`qed_threshold`). Unified clustering standard across RL telemetry, analysis, and Atlas: deterministic density-ranked **Taylor–Butina** (`Butina 1999`, `reordering=True`).
- **Gate-1 MedChem filter & Class A/B hops (human-approved v9, 2026-12-18):**
  - **Gate-1 Clean:** `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK`.
  - **Class A vs Class B Hops:** Pure 2D EGCG scaffold distance (`Murcko Tc ≥ 0.50` or `GenMurk Tc ≥ 0.70` → Class A; otherwise Class B).
