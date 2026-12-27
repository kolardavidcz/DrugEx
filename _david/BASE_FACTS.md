# `_david/BASE_FACTS.md` — Verified Human-Confirmed Project Ground Facts

> **Scope:** Strictly verified biological, data, and live-code ground facts confirmed directly by David.
> Unreviewed AI hypotheses live in [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md); retired methods, stored reference errata, and legacy-run caveats live in [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md).

---

## 1. Biological Target — Human `NMNAT2`

- **Thesis target:** Human **`NMNAT2`** (`UniProt Q9BZQ4`, `307 aa`; `0` experimental PDB structures and `0` ChEMBL records; Prof. Brancale's group maintains an internal simulated `NMNAT2` model noted as limited early-stage utility in `Tribble 2024` / `Cuřínová 2026`), receptor-free 3D ligand-based scaffold hopping starting from **`(-)-epigallocatechin-3-gallate (EGCG)`**, consulted with Prof. Andrea Brancale (UCT Prague).
- **Curated wet-lab benchmark (held-out validation only — NOT complete ground truth):** [`_david/data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) — `107` unique compounds (`68` columns: `EGCG` + `105` tested non-EGCG analogs [`36` clean `≤ 5 µM` actives (`20` clean potent `T3/T4 ≤ 500 nM`, `4` `T2a`, `12` `T2u`), `20` weak/`50 µM` `T1`, `43` clean inactive `T0`, `6` `T_ambig`; raw flags incl. `T_ambig` equal `40` `is_active=1` / `22` `is_potent_500nM=1`] + `1` untested intermediate `6a`, compiled from Tribble et al. 2024, Patent `WO2024170772A1`, and Cuřínová et al. 2026). **Never overfit hyperparameters or structural priors (e.g., chirality counts) to this table:** most potent curated hits come from one mono-chiral tetrahydroquinoxaline series, and the group's top molecules remain unpublished secrets.

## 2. Live Pipeline & Evaluation Ground Facts

- **Upstream core boundary:** `drugex/` stays read-only (`FAILURE_VALUES` in `drugex/training/scorers/properties.py` is the lone intentional exception).
- **Conformer protocol (pure `ETKDGv3`, Taylor–Butina on PubChem3D `RMSD_pred`, updated 2026-12-20):** Active RL (`_david/code/rl/`) uses pure RDKit `ETKDGv3`, `PROTONATE = False` (keeps neutral polyphenol EGCG), `CANONICALIZE_TAUTOMER = True`, stereo-verified `K = 4` EGCG reference bank selected via density-ranked Taylor–Butina sphere-exclusion clustering (`Butina 1999`, `reordering=True`) on exact symmetry-aware heavy-atom pairwise RMSDs of `M = 250` unpruned `ETKDGv3` conformers at PubChem3D's size/flexibility-scaled `RMSD_pred` cutoff (`Bolton et al. 2011` Eq. 5; `Kim et al. 2013` Eqs. 3–4: `0.219 + 0.0099*N_NHA + 0.040*(N_R + N_NARA/5)` rounded to `0.2 Å` steps → `0.6897 → 0.6 Å` for EGCG with `N_NHA=33, N_R=3, N_NARA=3`, auto-capping rigid queries), and `C = 20` candidate conformers × up to `4` stereoisomers. **Why pure `ETKDGv3`:** CSD-calibrated torsion geometry avoids force-field ring distortion and compute overhead while matching `NMNAT2` active enrichment with zero steric-clash hacking on generated leads ([`20261218_nmnat2_neutral_audit/REPORT.md`](results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md)).
- **Reward schemes & ROCS scale:** Active pure-`ETKDGv3` thesis runs use **`PRCD` only** (`PRTD` retired `2026-12-19` per supervisor feedback; historical `PRTD` runs archived under `_david/output/archive/`). `PRCD` ranks on multi-objective Pareto fronts (ignoring objective `thresholds`); `WS` converts `thresholds` into adaptive per-batch weights (`drugex/training/rewards.py`). RDKit `TanimotoCombo` spans `[0, 2]`; `rl/objectives.py` scales onto `[0, 1]` via `ROCS_PUBLISHED_MAX = 2.0`, while `analysis/` reports `[0, 2]`.
- **Wave-1 RL calibration & sampling defaults (settled `2026-12-19`, synced with upstream `CDDLeiden/DrugEx` PR #25; `qed_reward_one = 0.80` updated `2026-12-26`):** `n_samples = 1,000`, `batch_size = 128`, `epochs = 100`, `min_epochs = 40`, `patience = 20`, `criteria = desired_ratio` (protects against mode collapse via `unique.Desired / ntot`), `n_prior = 10,000`, `n_final = 10,000`; stopping thresholds `ROCS = prior p90`, `SA = EGCG (3.74)`, `QED = 0.50` (`qed_threshold`) with flat-top `QED` reward target `qed_reward_one = 0.80` (optional `--set qed_reward_one=0.85` or `1.0`). Unified clustering standard across RL telemetry, analysis, and Atlas: deterministic density-ranked **Taylor–Butina** (`Butina 1999`, `reordering=True`).
- **Calibrated post-processing MedChem filter & Stage-3 triage (updated `2026-12-26` under AI-guided medchem ownership):**
  - **Hard Safety Gate:** `PAINS_A+B = 0` ∧ `CHEMBL_Glaxo = 0` (`0/20` clean potent `NMNAT2` false rejects) + drug-like floor (`QED ≥ 0.40` in `bioactivity_eval.py` / `≥ 0.50` in `scorecard.py`, `SA_raw ≤ 4.5` / `≤ 3.74`). **`BRENK`**, **`silly_walks`**, **`Lilly` demerits**, **`AiZynthFinder`**, **`SYBA`**, **`ESP-Sim`**, and DMPK/pH-`7.4` ionization annotations are strictly **diagnostic / advisory** (never hard deletion walls).
  - **Stage-3 Dual Ranking & Stereo Provenance (`sar_3d.py` / `bioactivity_eval.py`):** Stereo-enumerated pure `ETKDGv3` (`max_isomers=4`, equalized conformer budget, recovering winning `best_egcg_stereo_smiles`) exporting separate **Blind EGCG Scaffold-Hop** (`egcg_tversky_combo`, primary) and **Multi-Template Analog** (`multi_template_top2_lto`, secondary) rankings.
  - **Class A vs Class B Hops (campaign heuristic):** Pure 2D EGCG scaffold distance (`Murcko Tc ≥ 0.50` or `GenMurk Tc ≥ 0.70` → Class A; otherwise Class B).

---

## 3. Current Research Priority Order & Stage Status (Human-Confirmed `2026-12-20`)

Focus work strictly in this order; do **not** jump ahead to later stages or tune RL hyperparameters against wet-lab `NMNAT2` results:

### Training (Active Focus)
0. **Reference conformer selection:** **OK** (`Butina(RMSD_pred)` on pure `ETKDGv3`; `0.6 Å` for EGCG via PubChem3D formula).
1. **Training budget (`ACTIVE TODAY`):** `epochs` (how many, plus lowered `min_epochs` and `patience`) + `n_samples` (testing larger `n_samples` up to `5,000–10,000` on default `unopt, +QED, K=4, C=20, ε ∈ {0.05, 0.10, 0.15}` to determine where training truly converges and stops).
2. **Conformers:** conformer engine (`ETKDGv3` vs `CONFORGE` backup) + reference conformer bank size (`K`) and candidate conformer budget (`C`) + rigorous non-circular proof of `C = 40` inflation.
3. **2D Dissimilarity (fingerprint objective):** not started yet; wait until Steps 1–2 are settled.
4. **3D Scoring Variants:** `Color:Shape` weighting and `Alpha:Beta` `TverskyCombo` (variant of `TanimotoCombo`).

### Post-Processing
1. **Evaluating a single run:** **OK** (Taylor–Butina + native 3D + basic descriptors).
2. **Cross-evaluating models:** **OK** (Common 3D Ruler).
3. **Medicinal-chemistry post-evaluation (`PAINS_A+B`, `Glaxo`, advisory `BRENK`/`silly_walks`/`AiZynthFinder`, stereo-enumerated Stage-3 dual triage):** **CALIBRATED (`2026-12-26`)** under AI-guided refactoring (`bioactivity_eval.py`, `sar_3d.py`, `scorecard.py`, `diversity.py`); keep strictly post-hoc (never used to overfit RL rewards).
