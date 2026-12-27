> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> - **Status:** AI-unreviewed archived report
> - **Written:** `2026-11-26 (updated 2026-12-05)`
> - **Editorial review date:** `2026-12-18`
> - **Why no longer relevant / replacement:** Proposed diagnostic/optimization backlog whose items were either implemented in `rl/` + `analysis/` or retired alongside `MMFF94s`.

# Proposed Diagnostics & Benchmarks (Literature-Driven)

> **2026-12-05 Target Paradigm & Path Realignment:** The biological target of this thesis is **human `NMNAT2` (`UniProt Q9BZQ4`)** — NOT `DNMT1` (`CHEMBL1993`, `PDB 4WXX`). `NMNAT2` has **0 PDB crystal structures** and **0 ChEMBL bioactivity entries**; real wet-lab positive/negative controls live in [`_david/data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) (curated from Tribble et al. 2024, `WO2024170772A1`, and Cuřínová et al. 2026). Note also that `_david/code/scorers/` was refactored into [`_david/code/rl/`](code/rl/) (`config.py`, `conformers.py`, `rocs.py`, `objectives.py`), and parts of Items **2–3** (`#Substructures`, `silly_walks`, split `PAINS_A`/`PAINS_B`, `BRENK`, `max_consec_rotb`, Class B True Hops) are already implemented in [`_david/code/analysis/scorecard.py`](code/analysis/scorecard.py) and [`_david/code/micro_studies/diversity_audit/`](code/micro_studies/diversity_audit/).

Original draft dated `2026-11-26`. Actionable notes for high-ROI benchmarks and post-hoc diagnostics derived from [`bakalarska_prace/papers/READING_GUIDE.md`](../bakalarska_prace/papers/READING_GUIDE.md) and anchored to `_david/code/`.

> **Boundary vs. [`DECISIONS.md`](DECISIONS.md):** This file records *proposed* experiments and diagnostics, not settled pipeline changes. Parts **2–4** are strictly post-hoc (they read finished arm tables or score standalone subsets without modifying RL rewards or invalidating existing runs). Part **1** touches the scoring path and must pass its offline drift/speedup gate behind a `Config` flag before changing any default.

---

## Priority Overview

| # | Work Item | Source Backing | Touches RL? | Compute Cost | Main Code Touchpoints |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **1A** | Post-MMFF94s RMSD deduplication drift & speedup | Riniker & Landrum (2015, p. 2570) | Only if adopted | Minutes (existing `basin_study` data + 500-mol timing) | [`rl/conformers.py`](code/rl/conformers.py), [`analysis/basin_study.py`](code/analysis/basin_study.py) |
| **1B** | Cross-epoch canonical SMILES ROCS cache | Thomas et al. (2024 — MolScore) | Exact (`Δ = 0`) | Zero overhead; saves late-epoch ROCS | [`rl/rocs.py`](code/rl/rocs.py) |
| **2** | `#Substructures`, Outlier ECFP bits & `N`-scaling *(mostly implemented in `scorecard.py` + `diversity_audit/`)* | Özçelik & Grisoni (2025); MolScore (2024) | No (post-hoc) | Seconds per run on CPU | [`analysis/scorecard.py`](code/analysis/scorecard.py), [`analysis/diversity.py`](code/analysis/diversity.py) |
| **3** | Split `PAINS_A` / `PAINS_B` / `PAINS_C` + `BRENK` + scaffold-hop yield *(implemented in `scorecard.py`)* | Baell & Nissink (2018); Rossen et al. (2025); MolScore (2024) | No (post-hoc) | Seconds per run on CPU | [`analysis/scorecard.py`](code/analysis/scorecard.py), [`analysis/_helpers.py`](code/analysis/_helpers.py), [`analysis/report.py`](code/analysis/report.py) |
| **4** | Independent 3D control-oracle audit (`S_mc` / `S_dc` analog) | Langevin et al. (2022) | No (post-hoc) | Moderate (200 mols × key runs; MetaCentrum or local) | New standalone `analysis/control_oracle.py` |

---

## 1. Conformer & ROCS Runtime Optimizations

### 1A. Post-MMFF94s RMSD Deduplication (`conformers.py` / `basin_study.py`)

**Code gap.** Native `RDKitConformerGenerator._create_fresh_etkdg()` (`drugex/training/scorers/conformer_generators.py:477`) sets `pruneRmsThresh = 0.5 Å` *before* force-field relaxation. However, [`relax_sdf()`](code/rl/conformers.py) minimizes up to 20 conformers/isomer with MMFF94s and never removes conformers that converge into the same local minimum. Riniker & Landrum (2015, p. 2570) explicitly note that force-field minimization after embedding requires a second clustering pass to drop collapsed duplicates.

**What `_david/` has already measured.**
- [`20261117_basin_collapse/summary_stats.json`](output/conformer/20261117_basin_collapse/summary_stats.json) (`n = 79` paired molecules): unrelaxed ETKDGv3 has `0.0%` collapse at both `0.25 Å` and `0.50 Å`; after MMFF94s, median collapse rises to **`12.9%` [IQR `1.3–24.4%`]** at `0.25 Å` (`p = 1.1e-11`) and **`20.7%` [IQR `6.5–36.8%`]** at `0.50 Å` (`p = 7.6e-13`).
- [`20261117_metastudy_default_e05/run_summary.tsv`](output/conformer/20261117_metastudy_default_e05/run_summary.tsv) (`n = 200` per run, `C ∈ {20, 30}`): the Prior collapses `5.0–6.6%` at `0.25 Å`, whereas **PRCD RL runs collapse `19.8–27.6%` at `0.25 Å`** (and higher at `0.50 Å`).
- Every duplicate minimized basin runs `K × 4 = 16` redundant `rdShapeAlign.AlignMol` calls inside [`PoseSearch._best_of_group()`](code/rl/rocs.py).

**Two measurements still needed before changing `relax_sdf()`:**
1. **Score drift at zero extra ROCS cost:** Extend [`_cluster_slice_metrics()`](code/analysis/basin_study.py) (or analyze existing `pair_scores` / [`rocs_basin_tmp.py`](code/rl/rocs_basin_tmp.py) per-basin `rocs_combo_spread`) to measure:
   $$\Delta(\tau) = \max_{c \in \text{all}} S(c) - \max_{c \in \text{leaders}(\tau)} S(c)$$
   for energy-sorted greedy leaders at `τ ∈ {0.10, 0.25, 0.50} Å` across `C ∈ {20, 30}` and `K ∈ {1, 4}`. Report median, p95, p99, and max `|ΔTanimotoCombo|`, plus molecule-level Spearman `ρ`.
2. **Net wall-time speedup (accounting for RMSD pruning overhead):**
   - Do **not** materialize the full $O(C^2)$ pairwise matrix as `_heavy_rmsd_matrix()` does in [`rocs_basin_tmp.py`](code/rl/rocs_basin_tmp.py). Implement **incremental energy-sorted leader pruning** inside each `(isomer_id, stereo_key)` group: sort conformers by ascending MMFF94s `Energy`, keep the first conformer, and for each candidate break immediately on the first kept leader with `GetBestRMS <= τ` (reusing precomputed heavy-atom symmetry automorphism maps with `maxMatches=256`).
   - Time `(embed + relax + prune + ROCS)` on 500–1,000 molecules (`Prior` + `PRCD` stop arm) at `τ ∈ {None, 0.25, 0.50} Å`. Confirm `GetBestRMS` overhead is small relative to saved `rdShapeAlign` time.

**Adopt/reject gate:** Enable only via an explicit `Config` field (default `None` for backwards compatibility with completed runs) if `p99(|ΔTanimotoCombo|) ≤ 0.005`, Spearman `ρ ≥ 0.999`, and net wall-time drops by `≥ 15%` on RL-like batches.

### 1B. Exact Cross-Epoch Canonical SMILES ROCS Cache (`rl/rocs.py`)

**Code gap.** [`ComboROCSScorer.getScores()`](code/rl/rocs.py) deduplicates SMILES *within* one batch (`_deduplicate_smiles`), then discards `self.components` on the next call. Because ETKDGv3 uses a fixed seed (`0xc0ffee`), MMFF94s minimization is deterministic, and `reference.sdf` is fixed for the entire run, re-scoring the same canonical SMILES across epochs wastes full 3D conformer + ROCS compute (MolScore / Thomas et al., 2024 caches scores across all RL iterations in `manager.py`).

**Implementation note:**
- Maintain an optional `dict[str, tuple[float, float]]` keyed by canonical SMILES on `ComboROCSScorer` (spanning one run, cleared if references change).
- **Exactness:** `|ΔTanimotoCombo| = 0.0` by construction (verify with a unit test comparing cached vs. uncached scores across 2 epochs).
- **Guard:** Bypass or pair with cached basin diagnostics when `Config.track_conformer_basins = True` so `rocs_basin_tmp.py` logs remain complete.

---

## 2. Size-Consistent Diversity & Sample-Size Scaling (`diversity.py`)

**Literature backing.** Özçelik & Grisoni (2025) showed across $10^9$ designs that raw `Uniqueness` and `FCD` distort model rankings across sample sizes (`Size Trap`), and introduced **`#Substructures`** (unique Morgan radius-2 keys), which tracks `#Circles` with Pearson $r > 0.99$, avoids rank reversals across $N$, and runs up to 85× faster. Thomas et al. (2024 — MolScore) additionally track **Outlier ECFP4 Bits ("Silliness")** to flag atomic environments absent from the reference/prior distribution.

**Where to implement:** [`_david/code/analysis/diversity.py`](code/analysis/diversity.py) (`arm_profile()` at lines 308–339 and `_cross_profile()` at lines 247–260; bump `DIVERSITY_VERSION = 3 → 4`).

**Metrics to add:**
1. **`n_substructures`** (per arm): count of unique **unfolded** Morgan radius-2 keys across unique valid molecules:
   ```python
   # Use unfolded sparse keys (not folded 2048-bit collisions) to match Özçelik & Grisoni (2025).
   _SPARSE_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)
   keys: set[int] = set()
   for mol in valid_mols:
       keys.update(_SPARSE_MORGAN_GEN.GetSparseCountFingerprint(mol).GetNonzeroElements().keys())
   ```
   Also compute `n_substructures_desired` restricted to `Desired == 1` unique molecules.
2. **`outlier_ecfp_bit_rate` ("Silliness")** (in `_cross_profile`, stop vs. prior): fraction of stop-arm unfolded Morgan radius-2 keys never observed in `prior.tsv` (and per-molecule mean fraction of unseen keys). Flags chemically implausible motifs or ring-strain artifacts immediately.
3. **`#Substructures` vs. `N` scaling check (standalone script, optional thesis diagnostic):**
   - Load `desired_ratio_at_stop.pkg` for 3–4 representative runs (`healthy`, `series_lock`, `fragment_drift`), sample `N = 100,000` SMILES on GPU (seconds, no 3D ROCS needed), and evaluate `unique_ratio`, `effective_molecules`, and `n_substructures` at prefixes `N ∈ {50, 100, 1_000, 5_000, 100_000}`.
   - Directly demonstrates (a) why DrugEx's small per-epoch `n_eval = 100` misses collapse, and (b) whether our `n_final = 5,000` ranking agrees with `N = 100,000` (acknowledging Özçelik & Grisoni's $\ge 10^5$ recommendation while explaining the 3D ROCS compute constraint).
4. **Count-Trap likelihood check (optional follow-up):** Score length-normalized token log-likelihood $L_d$ under `desired_ratio_at_stop.pkg` on the 5,000 stop-arm draws to test whether high-multiplicity duplicates sit in the top likelihood decile (exploitation) or bottom decile (recurring simple hallucinations, Özçelik Fig. 4).

---

## 3. Medicinal-Chemistry, PAINS Family & Scaffold-Hop Audit (`_helpers.py`, `diversity.py`, `report.py`)

**Literature backing.**
- **Baell & Nissink (2018):** Electronic PAINS filters were derived from 100k WEHI compounds across 6 AlphaScreen PPI assays with detergent (50 µM). Three traps invalidate naive black-box RDKit PAINS reporting:
  1. RDKit's default `FilterCatalogs.PAINS` bundles all three families together, even though **`Family_Filter_A`** (16 filters, 58% of PAINS hits; 13 corroborated by AstraZeneca & Badapple) has strong statistical support while **`Family_Filter_C`** (409 of 480 filters, 15% of hits, 1–14 examples each) is statistically weak.
  2. SLN → SMARTS conversions can misclassify benign non-PAINS (Fig. 4).
  3. PAINS misses aggregators and reactive electrophiles excluded from WEHI (epoxides, aziridines, nitroalkenes, isothiazolones — Fig. 1).
- **Rossen et al. (2025 — RuSH):** Evaluates scaffold hopping via 2D scaffold ECFP6 Jaccard distance, **Scaled Shannon Entropy (SSE)** of Bemis–Murcko scaffolds, and retrieval curves — while flagging the ADCY10 trap where acyclic molecules collapse into `"no cyclic substructure(s)"`.
- **Thomas et al. (2024 — MolScore):** Penalized `max_consecutive_rotatable_bonds > 3` to stop RL hacking 3D scorers with floppy alkyl chains.
- **Gürsoy & Smieško (2017):** MMFF94s `< 1 Å` bioactive recovery drops from `79%` at `6 RotB` to `28%` at `11–15 RotB` (relevant because `Config.max_rotatable_bonds = 15`).

**Where to implement:**
- Build cached RDKit `FilterCatalog` instances once in [`_david/code/analysis/_helpers.py`](code/analysis/_helpers.py) (`PAINS_A`, `PAINS_B`, `PAINS_C`, `BRENK` separately via `rdkit.Chem.FilterCatalog`).
- Record per-arm summary metrics in [`diversity.py`](code/analysis/diversity.py) and surface them in [`report.py:_describe()`](code/analysis/report.py#L163-L186).

**Metrics to compute on unique valid AND unique desired molecules:**
- **Separated structural alerts:**
  - `pains_a_free` (high-confidence PAINS — notably includes EGCG's `catechol_A(92)`!)
  - `pains_bc_free` and `pains_abc_free` (full RDKit PAINS for comparability with literature)
  - `brenk_free` (catches reactive electrophiles/epoxides/nitroalkenes missed by PAINS)
  - `medchem_clean_rate` (`PAINS_A`-free AND `BRENK`-free)
- **Genuine EGCG scaffold-hop metrics:**
  - `egcg_ecfp6_sim_p50` (median 2D ECFP6 Tanimoto to `config.EGCG` — verify RL leaves EGCG's 2D polyphenol neighborhood).
  - `true_scaffold_hop_yield`: fraction of total draws that are unique, `Valid == 1`, `Desired == 1`, `PAINS_A`-free, `BRENK`-free, and 2D ECFP6 Tanimoto to EGCG `< 0.30`.
  - `acyclic_fraction`: fraction of unique valid molecules with empty `MurckoScaffoldSmiles` (currently silently dropped in [`diversity.py:_scaffold_counts()`](code/analysis/diversity.py#L151-L152) — track explicitly to avoid RuSH's ADCY10 artifact!).
- **Flexibility & 3D reward-hacking guards:**
  - `rotb_gt10_rate`: fraction with `#RotB > 10` (high conformer under-sampling regime).
  - `max_consec_rotb_gt3_rate`: fraction containing a contiguous chain of `> 3` rotatable bonds (MolScore floppy-chain hacking check).
  - `ShapeTanimoto` vs. `ColorTanimoto` median & ratio (from `ComboROCSScorer.component_frame` / saved TSV columns) to test whether RL games volume overlap while ignoring pharmacophore color.
- **Final shortlist check (manual, thesis candidates only):** Run the top-20 showcase leads through **Badapple** (`pScore < 100` clean, `100–300` moderate, `> 300` promiscuous) before placing them in thesis tables/figures, and verify `HBD`/`HBA`/aromatic counts against EGCG (`8 HBD`, `11 HBA`, `TPSA 197 Å²`).

---

## 4. Independent 3D Control-Oracle Audit (`S_mc` / `S_dc` Analog)

**Literature backing.** Langevin et al. (2022) showed that goal-directed optimization can gain high optimization score (`S_opt`) while stalling on a different-seed model (`S_mc`) or disjoint-data model (`S_dc`) — and separately showed that even when `S_opt ≈ S_mc ≈ S_dc`, SMILES-LSTM can still generate chemically poor structures.

In our 3D ROCS pipeline, an RL agent optimizes against one fixed `reference.sdf` ($K = 1$ or $K = 4$ EGCG poses) and one fixed candidate ETKDGv3 seed (`0xc0ffee`). Without a control-oracle audit, a thesis reviewer can ask: *"Did RL learn genuine 3D EGCG shape/color complementarity, or did it overfit to your 4 specific reference conformers and fixed embedding seed?"*

**Standalone protocol (new script `_david/code/analysis/control_oracle.py`, read-only on finished runs):**
1. **Sample set:** Take up to `N = 200` unique `Desired == 1` molecules from `final_desired_ratio_at_stop.tsv` (plus `200` unique molecules from `prior.tsv`) across a compact factorial slice of completed runs: e.g., `K ∈ {1, 4}` × `minimize ∈ {True, False}` × `scheme ∈ {PRCD, WS}` at `ε = 0.05`.
2. **Three scores per molecule:**
   - **`S_opt` (recorded):** Original `TanimotoCombo` from the run's TSV (scored against the run's `reference.sdf`, candidate seed `0xc0ffee`).
   - **`S_mc` (conformer-seed control):** Same `reference.sdf`, but embed candidate conformers with a **different ETKDGv3 `randomSeed`** (e.g., `0xbeef01`, via a thin standalone helper so `drugex/` stays untouched). Quantifies pure conformer-sampling noise / seed overfitting.
   - **`S_dc` (independent reference-bank control):** Build a **held-out EGCG reference bank** (`K = 4` and a dense `K = 16` reference pool) from an **independent ETKDGv3 seed** (e.g., `0xbeef02`, relaxed with the same MMFF94s protocol), and re-score with the independent candidate seed. Optionally add a second `S_dc_ff` check swapping `color_ff` (`default` ↔ `fdef`) to quantify pharmacophore-typing sensitivity.
3. **Diagnostic outputs & interpretation:**
   - **Plots (mirroring Langevin Fig. 3):** `S_opt` vs. `S_mc` and `S_opt` vs. `S_dc` scatter plots, plus **MAD** (`mean(|S_opt − S_dc|)`) and **Spearman `ρ`** stratified by `S_opt` quartile/decile.
   - **Direct scientific tests:**
     - Compare `MAD(S_opt, S_dc)` for **`K = 1` vs. `K = 4`** trained runs: if `K = 1` suffers larger drop on the held-out `K = 16` bank than `K = 4`, that directly proves multi-conformer banks regularize against single-pose overfitting.
     - Compare `MAD(S_opt, S_dc)` for **`m0` (unrelaxed) vs. `m1` (MMFF94s)** runs: tests whether unrelaxed training exploits strained ETKDG geometries that vanish under held-out relaxed scoring.
     - Cross-tabulate top-decile `S_dc` molecules against Part 3's `PAINS_A` / `BRENK` / `SA_raw` metrics to verify whether physics-based 3D RL also exhibits Langevin's second failure mode (strong oracle generalization + poor medicinal chemistry when SA/QED/PAINS are unconstrained).
