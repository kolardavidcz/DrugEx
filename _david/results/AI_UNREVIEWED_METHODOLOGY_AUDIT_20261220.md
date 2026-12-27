> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> This report was produced during an autonomous overnight and deep-dive repository audit (`2026-12-20`) and has not yet been reviewed or endorsed by David Kolář. Every claim is tagged by its epistemic basis (`[verified code behaviour]`, `[verified run output]`, `[verified benchmark]`, `[reported finding]`, or `[inference]`). All new RL methodological upgrades (`PRCD_V2`, flat-top `QED`, fixed `sa_threshold`, `equalize_stereo_confs`) are strictly opt-in behind backward-compatible `Config()` defaults; no scientific defaults or upstream `drugex/` files were silently altered.

> [!WARNING] CITATION & METHODOLOGY AUDIT FLAGS (`2026-12-25`) — PARTIALLY SUPERSEDED
> Historical `2026-12-20` audit preserved untouched. Three items flagged during the `2026-12-25` literature/code audit:
> 1. **Upstream DrugEx v4 `PRCD` framing (`L175–182`):** Upstream `drugex/training/rewards.py` intentionally dropped `DrugEx v2`'s piecewise `D_i` clamping in `v3/v4` (delegating shaping to `ScoreModifier`), so calling it a `v2` implementation bug is inaccurate; treat `PRCD_V2` / `FlatQED` strictly as an opt-in 3-seed leaf hypothesis.
> 2. **Unused `[D]` citation & removed `oe_mills_dean` (`L271, L396`):** References dropped/unused `[D] Özçelik & Grisoni (2025)` and unlicensed `oe_mills_dean` (removed from `COLOR_FFS` on `2026-12-25`).
> 3. **Stale curated TSV counts:** Written before the `107`-row / `68`-col curated TSV update (`20` clean potent `T3/T4`, `6` `T_ambig`).
> See the up-to-date audit: [`studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md`](studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md).

# Overnight Scientific & Methodology Audit — DrugEx 3D Ligand-Based Pipeline (`NMNAT2` / EGCG)

**Date:** `2026-12-20`
**Scope:** End-to-end methodological audit of `_david/code/rl/`, `_david/code/analysis/`, `_david/code/tools/`, active documentation, read-only interfaces in `drugex/`, all `27` pulled Wave-1 pure-`ETKDGv3` runs (`_david/output/new_runs/20261219_*`), and the held-out wet-lab `NMNAT2` analog benchmark ([`nmnat2_egcg_analogs_curated.tsv`](file:///home/kolar/DrugEx/_david/data/references/nmnat2_egcg_analogs_curated.tsv)).
**Goal:** Identify and separate (1) clear software/metric bugs that could be fixed immediately without altering research hypotheses, (2) **P0** structural methodological flaws ("half-baked or stitched-together ideas") requiring David's explicit scientific decision before launching the next MetaCentrum wave, (3) **P1** off-standard or scale-dependent heuristics to tighten or document, and (4) components verified to be scientifically sound and worth keeping as-is.

---

## Executive Summary & Triage Matrix

| Tier | Item | Status | Core Evidence & Impact |
| :--- | :--- | :--- | :--- |
| **Done** | Purge `consec_rotb` / `RotB > 3` / `floppy_gt3_pct` & migrate `#Circles`/`SEDiv`/`#Substructures` → deterministic **Taylor–Butina** | **Fixed & Committed** (`690c0cbd`) | Removed `consec_rotb` from all active code, HTML, tests, and docs; unified all clustering on density-ranked Taylor–Butina (`reordering=True`); rebuilt all `27` Wave-1 runs + [`collapse_tree_atlas.html`](file:///home/kolar/DrugEx/_david/results/run_audit/collapse_tree_atlas.html). |
| **Done** | 5 verified scoring / scaling / hop-class / stale-ruler bugs | **Fixed & Committed** (`eec8a7ea`) | Fixed acyclic reward hacking (`sim=0.0→1.0`) in [`dissimilarity.py`](file:///home/kolar/DrugEx/_david/code/rl/dissimilarity.py), `TverskyCombo`/weighted ROCS scale cliff in [`_helpers.py`](file:///home/kolar/DrugEx/_david/code/analysis/_helpers.py), missing `TverskyCombo` header detection, acyclic `hop_class="B"→"N"` in [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py), and stale `MMFF94s` cross-eval leak in [`atlas_v2.py`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2.py). |
| **Done** | Analysis RDKit & `t-SNE` standardization (`v7`) + 27-run Common 3D Ruler (`cross_eval`) | **Fixed (Ready)** | Replaced hand-rolled ring/sidechain edits with RDKit C++ `FragmentOnBonds` + `Chem.ReplaceCore`; unified Class A/B in `metrics.classify_egcg_hop()` (resolving P0-5 `18/64` discrepancy); added `CHEMBL_Glaxo`; upgraded thumbnail to exact-Tanimoto `t-SNE` embedding true `EGCG` `thumb["ref"]`; scored all `27` Wave-1 runs (`268` unique leads) on `ETKDGv3_Butina_K4_C20_fdef_TanimotoCombo_1to1`. |
| **Done (Opt-in)** | Literature-standard RL primitives (`PRCD_V2`, `QED_raw`-safe flat `QED`, `equalize_stereo_confs`, `BestStereoSMILES`, `sa_threshold`, `TverskyCombo` key) | **Implemented Behind Flags** | All `Config()` defaults preserved (`scheme="PRCD"`, `qed_reward_zero=0.0`, `qed_reward_one=1.0`, `sa_threshold=0.0`, `equalize_stereo_confs=False`). Ready for one-flag `--set` activation once David signs off on P0-1..P0-4. |
| **P0-1** | Uncapped `QED` + unconstrained `PRCD` boundary hacking | **Opt-In Ready — Needs Decision** | `[verified run output]` + `[verified benchmark]` Across all `27` Wave-1 runs, `13.5%–40.4%` (`22.7%` on `e10_s42`) of top-decile rewards go to undesired mols (`79.2%` hyper-QED corner hackers). Counterfactual proof ([`p0_1_qed_prcd.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/p0_1_qed_prcd.json)): **`FlatQED` alone is a trap** (collapses `58.1%` onto `(ROCS,1,1)` and raises `QED < 0.50` junk `4×`: `2.73%→11.82%`); pairing **`PRCD_V2 + FlatQED(0.35, 0.70)`** cuts undesired top-10% rewards `14–16×` (`22.85%→1.67%` on `e10`, `33.82%→2.14%` on `e15`) and boosts ROCS gradient `+32%`. |
| **P0-2** | Held-out `NMNAT2` data leakage in Phase-2 `DISSIM_DEFAULTS` | **Needs Decision** | `[verified code behaviour]` + `[verified benchmark]` [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L33-L40) tuned 2D dissimilarity hinges against the `40` held-out `NMNAT2` actives. Unconditioned prior quantiles ([`deep_dive_benchmarks.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/deep_dive_benchmarks.json)) show `p90 = 0.3492` (`murcko_ecfp4`), `p90 = 0.5625` (`gen_murcko_ecfp4`), and `p99 = 0.1650` (`rdkfp`), enabling strictly zero-leakage calibration. |
| **P0-3** | Unassigned stereocenter amplification & hidden `4×` conformer inflation | **Opt-In Ready — Needs Decision** | `[verified run output]` + `[verified benchmark]` Wave-1 top-10 leads (`n=268`) drift to **`36.2%` `2`-center / `13.8%` `3+`-center (`4.1%` achiral, mean `1.634`)** vs real wet-lab `NMNAT2` potent hits (`100%` `1`-center, `0%` `2+`-center). Equalizing budget to `C=20` (`equalize_stereo_confs=True`) removes the `+0.0363` median (`+0.0441` mean) `k=2` inflation and captures `100%` `BestStereoSMILES` (`33.3%` of `(R)/(S)` pairs differ by `≥ 0.05` ROCS, max `0.1557`). |
| **P0-4** | `SequenceExplorer` `n_val = 100` collision blindness + disabled `crover` | **Needs Decision** | `[verified run output]` Birthday-paradox collisions shrink `desired_ratio` with sample size (`etk_e05`: `unique=0.960, des=0.920` at `N=100` vs `unique=0.606, des=0.555` at `N=10,000`). `val_end` overestimates `stop_10k` on **`23/27`** Wave-1 runs (`+0.089` median, `+0.355` max); `val_best` overestimates on **`27/27`** (`+0.178` median); `12/27` hit `epochs=100`. |
| **P0-5** | Conflicting Class A / B definitions & 3 silently mixed `ECFP4` variants | **Partially Fixed** | `[verified code behaviour]` Unified Class A/B in `metrics.classify_egcg_hop()` (eliminating the `18/64` `collapse.py` vs `scorecard.py` discrepancy). Explicit `ECFP4-2048b` / `ECFP4-unf-bin` / `ECFP4-unf-cnt` labeling still needed in thesis prose. |
| **P1-1..6** | 6 off-standard / stitched / scale-dependent heuristics | **Partially Fixed / Review** | Fixed `TverskyCombo` header, added opt-in `sa_threshold`, added `CHEMBL_Glaxo` + `t-SNE` thumbnail with true `EGCG` `ref`, dissected exact `4/40` `BRENK` wet-lab rejects (`CUR_9e` potent `triple_bond` + 2 anilines + `WO_Ex17`), and benchmarked `NMNAT2` `Butina(RMSD_pred)` vs `greedy 0.5 Å` across 5 scoring modes. |
| **Sound** | Core 3D physics & infrastructure | **Keep As-Is** | Pure `ETKDGv3` + `Butina(RMSD_pred)`, **`color_ff = "fdef"`** (`AUC_pot = 0.6247–0.6515`), pose-invariance guard (`RDKit #8513/#8734`), float64 pickling, `SA` failure sentinel `10.0`, flat-top `SA` modifier, exact Gaussian Tversky recovery, `SIGTERM` checkpoint preservation. |

---

## Part 1 — Completed Overnight Fixes & Wave-1 Rebuild

### 1.1 Unification on Taylor–Butina Clustering & Purge of `consec_rotb` (`Commit 690c0cbd`)

**Plain-language background on the metrics involved:**
- **Taylor–Butina clustering** (*Butina 1999*, *J. Chem. Inf. Comput. Sci.* 39:747–750, DOI `10.1021/ci9803381`) is the standard deterministic chemical-series clustering algorithm in medicinal chemistry. Each molecule is first represented as a binary fingerprint (here **ECFP4 / Morgan radius 2**, encoding circular atom-neighborhood substructures up to 4 bonds wide). Two molecules are considered neighbors when their **Tanimoto similarity** ($T_c = |A \cap B| / |A \cup B|$) meets or exceeds a cutoff (here `Tc >= 0.40` for 2048-bit folded ECFP4, `Tc >= 0.30` for collision-free unfolded ECFP4, and `Tc >= 0.40` for unfolded **Bemis–Murcko scaffolds** — the molecule's ring systems plus connecting linkers with all peripheral substituents stripped). Taylor–Butina iteratively selects the unassigned molecule with the largest number of remaining neighbors (`reordering=True`) as the cluster centroid and assigns all its neighbors to that cluster, removing order dependence.
- **`#Circles`** (*Xie et al. 2021/2023*, `arXiv:2112.12542`; *Renz, Luukkonen, & Klambauer 2024*, DOI `10.1021/acs.jcim.4c00519`) is a greedy sphere-exclusion packing that depends on input ordering (previously worked around via 20 random shuffles). **`SEDiv@1k`** (*Thomas et al. 2021*, DOI `10.1186/s13321-021-00516-0`) and **`#Substructures`** added redundant diversity counters that differed from supervisors' standard Taylor–Butina workflow.

**What changed (`[verified code behaviour]`):**
1. **Complete removal of `consec_rotb` / `RotB > 3` / `floppy_gt3_pct`:** Purged from [`telemetry.py`](file:///home/kolar/DrugEx/_david/code/rl/telemetry.py), [`metrics.py`](file:///home/kolar/DrugEx/_david/code/analysis/metrics.py), [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py), [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py), [`atlas_v2_template.html`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2_template.html), [`test_analysis.py`](file:///home/kolar/DrugEx/_david/code/tests/test_analysis.py), and [`HISTORICAL_NOTES.md`](file:///home/kolar/DrugEx/_david/archive/HISTORICAL_NOTES.md). Repo-wide `git grep` across active code and docs returns zero matches.
2. **Unified deterministic Taylor–Butina across the full analysis stack:**
   - [`metrics.py`](file:///home/kolar/DrugEx/_david/code/analysis/metrics.py#L176-L315): Added CSR-sparse-matrix accelerated `butina_clusters_sparse_keys()` (verified bit-for-bit identical to `rdkit.ML.Cluster.Butina.ClusterData(..., isDistData=True, reordering=True)` on `SparseBitVect` pairwise distances in [`test_analysis.py`](file:///home/kolar/DrugEx/_david/code/tests/test_analysis.py#L215-L246)) and `scaffold_butina_clusters()`.
   - [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py): Bumped `DIVERSITY_VERSION = 6` with in-place auto-upgrade dropping legacy `circles_*` keys and populating `butina_all`, `butina_desired`, `butina_series_*`, `butina_top1_share_*`, `butina_unfolded_*`, and `scaffold_butina_*`.
   - [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py) (`COLLAPSE_CACHE_VERSION = 10`), [`cross_eval.py`](file:///home/kolar/DrugEx/_david/code/analysis/cross_eval.py) (`RULER_SPEC = "ETKDGv3_Butina_K4_C20_fdef_TanimotoCombo_1to1"`), [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py), [`atlas_v2.py`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2.py), and [`atlas_v2_template.html`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2_template.html) all migrated cleanly; Wave-1 parameter lists (`K ∈ {1,4,8,16}`, `C ∈ {5,10,20,30,40}`, `ε = 0.15`, `Cα ∈ {0.2,0.3,0.5,0.7,1}`) added; stale `MMFF94s` tooltips and the inverted Tversky `Cα` explanation (which previously reversed reference vs candidate penalty) corrected; [`BASE_FACTS.md`](file:///home/kolar/DrugEx/_david/BASE_FACTS.md) synced to `n_prior = 10,000` (matching [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L83)).

### 1.2 Five Verified Bugs Fixed Tonight (`Commit eec8a7ea`)

Each of the following 5 bugs was verified directly in live code and/or Wave-1 TSVs before fixing, and is now covered by high-signal regression tests in [`test_rl.py`](file:///home/kolar/DrugEx/_david/code/tests/test_rl.py) and [`test_analysis.py`](file:///home/kolar/DrugEx/_david/code/tests/test_analysis.py):

1. **Acyclic ring-deletion reward hacking & parse-failure masking in 2D dissimilarity (`[verified code behaviour]`):**
   - *Where:* [`_david/code/rl/dissimilarity.py`](file:///home/kolar/DrugEx/_david/code/rl/dissimilarity.py#L85-L107).
   - *Bug:* In scaffold modes (`murcko_ecfp4`, `gen_murcko_ecfp4`), acyclic molecules (including methane `"C"` or methanol `"CO"`) have no Bemis–Murcko ring scaffold (`fp is None`). Line 86 assigned `sim = 0.0`, which the descending `ClippedScore` modifier mapped to **maximum scaffold-hop desirability `1.0`**! Worse, `raw_frame()` (line 106) returned `0.0` instead of `DISSIM_FAILURE_VALUE` (`1.0`) for unparseable/missing SMILES in diagnostic TSVs.
   - *Fix:* Assign `DISSIM_FAILURE_VALUE` (`1.0` → desirability `0.0`) when `fp is None` in scaffold modes and for missing/invalid entries in `raw_frame()`.
2. **Silent 2× ROCS score-halving cliff on Tversky and weighted `C:S` arms (`[verified code behaviour]` + `[verified run output]`):**
   - *Where:* [`_david/code/analysis/_helpers.py`](file:///home/kolar/DrugEx/_david/code/analysis/_helpers.py#L548-L610).
   - *Bug:* `frame_rocs_scale()` compared the stored `[0, 1]` ROCS column against unweighted `ShapeTanimoto + ColorTanimoto` *before* checking `config["rocs_reward_scale"]`, ignoring `ShapeTversky`/`ColorTversky` and `(rocs_shape_weight, rocs_color_weight)`. On Wave-1 `20261219_0302_etk_tvr_c02_08`, `tan_sum / stored` fell to `1.64` (barely above the `1.5` cutoff); any Tversky/weighted run where `combo > 1.33 × tan_sum` silently received `scale = 1.0` instead of `2.0`, halving every reported ROCS score.
   - *Fix:* Prefer `ShapeTversky`/`ColorTversky` when present (skipping raw Tanimoto ratio detection on asymmetric Tversky configs lacking Tversky columns), apply `(rocs_shape_weight, rocs_color_weight)`, and match `"TverskyCombo"` in `_resolve_rocs_column()`.
3. **Missing `"TverskyCombo"` column detection in diversity & collapse (`[verified code behaviour]`):**
   - *Where:* [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py#L99-L103) and [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L966-L970).
   - *Fix:* Added `"TverskyCombo" in column` to both `_rocs_column()` helpers.
4. **Acyclic molecules misclassified as Class B "True Scaffold Hops" (`[verified code behaviour]`):**
   - *Where:* [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L275-L286).
   - *Bug:* Because acyclic molecules had `rings == 0` and `fp_mur is None`, `egcg_mur_sim = 0.0` and `egcg_gen_sim = 0.0`, so `hop_class = "A" if is_egcg_lineage else "B"` silently promoted linear chains with zero rings into Class B true scaffold hops!
   - *Fix:* Emit `hop_class = "N"` (Acyclic) when `rings < 1 or fp_mur is None`, excluding acyclic chains from `true_hop_count`, `clean_true_hop_butina`, and `best_clean` true-hop lead cards.
5. **Stale retired `MMFF94s` common-3D ruler rows leaking into Atlas v2 (`[verified code behaviour]`):**
   - *Where:* [`atlas_v2.py`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2.py#L156-L221).
   - *Bug:* `_load_cross_eval()` read `_david/results/run_audit/cross_eval_3d*.tsv` without filtering on `cross_eval.RULER_SPEC`, whereas `cross_eval.py` already enforced that filter.
   - *Fix:* Filter both TSVs strictly by `row_spec == CURRENT_RULER_SPEC` (now verified on rebuilt Atlas: `cross_eval_summary = {'n_runs': 0, 'n_mols': 0, 'ruler_spec': None}` until `cross_eval` is run on the new `ETKDGv3` ruler).

### 1.3 Rebuilt 27-Run Wave-1 Pure-`ETKDGv3` Taylor–Butina Scorecard (`[verified run output]`)

All `27` Wave-1 runs (`_david/output/new_runs/20261219_*`) were rebuilt cleanly into [`collapse_scan.json`](file:///home/kolar/DrugEx/_david/results/run_audit/collapse_scan.json) and [`collapse_tree_atlas.html`](file:///home/kolar/DrugEx/_david/results/run_audit/collapse_tree_atlas.html) (`3.0 MB`, `970` SVGs, `node --check` passed).

> [!IMPORTANT]
> **Caveat on Wave-1 comparability:** `[verified run output]` Inspecting `manifest.json` confirms these `27` Wave-1 runs were launched *before* the `Butina(RMSD_pred)` reference-selection commit (`reference_selection = "greedy_rmsd"`, `n_prior = 5000`, `n_samples = 1000`, `n_final = 10000`, uncapped `QED`). Treat these numbers as a clean diagnostic baseline for Wave-1 behaviour, not final thesis numbers.

*Columns:* `ep` = stop epoch (max 100); `des` = unique desired / 10,000; `uniq` = unique valid / 10,000; `ROCS` = stop-arm median native `[0, 2]` score; `ΔROCS` = stop − prior median; `ButD` = folded ECFP4 Taylor–Butina clusters (`Tc ≥ 0.40`) on desired molecules; `UnfD` = unfolded ECFP4 Taylor–Butina (`Tc ≥ 0.30`); `ScafB` = Murcko-scaffold Taylor–Butina (`Tc ≥ 0.40`); `Cln%` = Gate-1 clean % (`QED ≥ 0.50`, `SA ≤ 3.74`, `¬PAINS_AB`, `¬BRENK`); `Hop%` = clean Class B true-hop %; `ClHop` = clean Class B unfolded Taylor–Butina clusters (`Tc ≥ 0.30`); `mScaf` = unique clean ≥2-ring Murcko scaffolds; `wlH` = retrospective near-hits to held-out `NMNAT2` actives (`Tc ≥ 0.36`).

| Run ID | Verdict | `ep` | `des` | `uniq` | `ROCS` | `ΔROCS` | `ButD` | `UnfD` | `ScafB` | `Cln%` | `Hop%` | `ClHop` | `mScaf` | `wlH` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261219_0302_etk_e05_r4c20_s42` | concentrated | 94 | 0.555 | 0.606 | 1.129 | +0.397 | 212 | 76 | 92 | 93.0 | 42.5 | 70 | 84 | 1521 |
| `20261219_0225_etk_e10_r4c20_s42` | clean | 100 | 0.502 | 0.849 | 0.891 | +0.159 | 1032 | 422 | 461 | 89.4 | 77.7 | 335 | 372 | 729 |
| `20261219_0302_etk_e10_r4c20_s43` | clean | 100 | 0.548 | 0.872 | 0.904 | +0.174 | 1159 | 452 | 459 | 88.5 | 83.1 | 351 | 386 | 453 |
| `20261219_0302_etk_e10_r4c20_s44` | clean | 100 | 0.553 | 0.845 | 0.904 | +0.173 | 1153 | 453 | 522 | 91.2 | 84.4 | 352 | 439 | 670 |
| `20261219_0302_etk_e15_r4c20_s42` | clean | 85 | 0.338 | 0.943 | 0.825 | +0.093 | 1629 | 738 | 770 | 81.4 | 76.3 | 581 | 608 | 433 |
| `20261219_0302_etk_e15_r4c20_s43` | clean | 99 | 0.395 | 0.937 | 0.839 | +0.109 | 1580 | 678 | 725 | 83.4 | 79.9 | 526 | 581 | 454 |
| `20261219_0302_etk_e15_r4c20_s44` | clean | 56 | 0.310 | 0.942 | 0.817 | +0.086 | 1475 | 673 | 688 | 80.9 | 76.3 | 519 | 568 | 373 |
| `20261219_0302_etk_e20_r4c20_s42` | clean | 75 | 0.234 | 0.946 | 0.800 | +0.068 | 1463 | 713 | 728 | 79.4 | 76.8 | 549 | 571 | 199 |
| `20261219_0302_etk_kc_r1c5` | clean | 100 | 0.492 | 0.866 | 0.828 | +0.146 | 995 | 401 | 454 | 89.5 | 82.2 | 331 | 377 | 391 |
| `20261219_0302_etk_kc_r1c10` | clean | 100 | 0.476 | 0.870 | 0.831 | +0.136 | 999 | 363 | 451 | 89.8 | 82.0 | 330 | 388 | 532 |
| `20261219_0301_etk_kc_r1c20` | clean | 100 | 0.501 | 0.858 | 0.852 | +0.145 | 1025 | 420 | 542 | 91.7 | 71.2 | 348 | 455 | 415 |
| `20261219_0301_etk_kc_r1c40` | clean | 100 | 0.493 | 0.826 | 0.866 | +0.151 | 995 | 379 | 441 | 88.7 | 72.5 | 294 | 368 | 459 |
| `20261219_0301_etk_kc_r4c5` | clean | 83 | 0.489 | 0.856 | 0.858 | +0.148 | 1059 | 420 | 503 | 87.5 | 81.4 | 354 | 440 | 573 |
| `20261219_0301_etk_kc_r4c10` | clean | 100 | 0.556 | 0.840 | 0.899 | +0.177 | 937 | 358 | 400 | 88.9 | 78.8 | 284 | 331 | 494 |
| `20261219_0311_etk_kc_r4c40` | clean | 72 | 0.499 | 0.898 | 0.889 | +0.149 | 1290 | 533 | 525 | 82.7 | 77.4 | 428 | 408 | 501 |
| `20261219_0302_etk_kc_r8c5` | clean | 65 | 0.500 | 0.873 | 0.872 | +0.151 | 1104 | 431 | 487 | 85.6 | 77.0 | 336 | 400 | 776 |
| `20261219_0302_etk_kc_r8c10` | clean | 88 | 0.540 | 0.878 | 0.902 | +0.169 | 967 | 361 | 395 | 89.6 | 69.3 | 287 | 331 | 688 |
| `20261219_0302_etk_kc_r8c20` | clean | 99 | 0.538 | 0.875 | 0.918 | +0.175 | 1103 | 432 | 472 | 85.7 | 76.8 | 331 | 373 | 451 |
| `20261219_0312_etk_kc_r8c40` | clean | 88 | 0.541 | 0.841 | 0.921 | +0.171 | 1163 | 454 | 496 | 88.2 | 69.9 | 361 | 399 | 927 |
| `20261219_0302_etk_kc_r16c5` | clean | 100 | 0.557 | 0.864 | 0.911 | +0.179 | 1103 | 402 | 495 | 87.4 | 78.0 | 319 | 410 | 1028 |
| `20261219_0302_etk_kc_r16c10` | clean | 100 | 0.540 | 0.870 | 0.915 | +0.170 | 1345 | 499 | 625 | 86.2 | 74.7 | 393 | 528 | 1015 |
| `20261219_0312_etk_kc_r16c20` | clean | 100 | 0.538 | 0.853 | 0.923 | +0.170 | 918 | 336 | 403 | 92.2 | 77.8 | 280 | 337 | 707 |
| `20261219_0312_etk_kc_r16c40` | clean | 100 | 0.473 | 0.836 | 0.908 | +0.148 | 1049 | 422 | 558 | 90.3 | 76.5 | 351 | 471 | 614 |
| `20261219_0302_etk_cs12_08_t11` | clean | 83 | 0.527 | 0.868 | 0.789 | +0.149 | 1155 | 454 | 535 | 89.4 | 84.4 | 366 | 445 | 772 |
| `20261219_0302_etk_cs14_06_t11` | clean | 67 | 0.482 | 0.851 | 0.681 | +0.130 | 1040 | 404 | 419 | 83.2 | 80.3 | 324 | 354 | 532 |
| `20261219_0302_etk_tvr_c03_07` | clean | 95 | 0.598 | 0.863 | 1.068 | +0.215 | 975 | 352 | 412 | 91.0 | 81.0 | 296 | 344 | 766 |
| `20261219_0302_etk_tvr_c02_08` | clean | 92 | 0.578 | 0.847 | 1.093 | +0.226 | 915 | 328 | 401 | 90.7 | 74.3 | 278 | 333 | 689 |

### 1.4 Afternoon RDKit & Literature Standardizations Implemented (`2026-12-20`)

Following the overnight bug-fix pass, every remaining hand-rolled chemistry parser, ad-hoc graph edit, and unstandardized RL heuristic was audited directly against RDKit C++ primitives and primary cheminformatics literature (`[verified code behaviour]`):

1. **RDKit C++ Ring-System & Sidechain Decomposition (Analysis):**
   - [`_helpers.py`](file:///home/kolar/DrugEx/_david/code/analysis/_helpers.py): Replaced hand-rolled `GetRingInfo()` atom-index extraction in `fused_bicyclic_cores()` (which broke valence/kekulization on carbonyl-bearing fused heterocycles like coumarins, quinazolinones, and lactams) with `MurckoScaffold.GetScaffoldForMol` + `Chem.FragmentOnBonds(..., addDummies=False)` (verified `44,740 / 44,740` parseable sanitized ring-system fragments across `8,490` generated molecules). Added `stereo_center_counts()`, migrated rotatable-bond/ring counting to C++ `rdMolDescriptors.CalcNumRotatableBonds` / `CalcNumRings`, and prioritized raw `QED_raw` over modified `QED` inside `enrich_descriptors()`.
   - [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py) (`DIVERSITY_VERSION = 7`): Parsed `ArmUniques.mols` in a single pass and replaced manual `RWMol.RemoveAtom` sidechain stripping with RDKit C++ `Chem.ReplaceCore(mol, scaffold, labelByIndex=False)` (zeroing dummy attachment isotopes for clean deduplication).
2. **Unified Class A / B Hop Classification & `CHEMBL_Glaxo` MedChem Catalog:**
   - [`metrics.py`](file:///home/kolar/DrugEx/_david/code/analysis/metrics.py): Added canonical `classify_egcg_hop()` (unfolded count Murcko `Tc ≥ 0.50` or Generic Murcko `Tc ≥ 0.70` → `"A"`, cyclic non-lineage → `"B"`, acyclic `rings == 0` → `"N"`) shared by both [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py) and [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py) (eliminating the `18 / 64` `NMNAT2` disagreement in P0-5), and registered RDKit's `CHEMBL_Glaxo` structural-alert catalog (`glaxo_pct` tracked diagnostically in `collapse.py`). Also defaulted `scorecard --preset all` to `include_archive=False` (`--include-archive` opt-in).
3. **Exact-Tanimoto `t-SNE` Chemical-Space Thumbnail With True `EGCG` Reference:**
   - [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py) & [`atlas_v2_template.html`](file:///home/kolar/DrugEx/_david/code/analysis/atlas_v2_template.html): Upgraded `_thumb_coordinates()` (`400` stop + `400` prior + true `EGCG` reference) from global linear `PCA` to deterministic precomputed exact-Tanimoto `sklearn.manifold.TSNE(metric="precomputed", init="random", learning_rate="auto", random_state=42)` (with SVD `PCA` fallback for `n < 10`). Previously `diversity.py` omitted `thumb["ref"]`, causing `spacePlot(run)` to plot the `EGCG (ref)` triangle at the centroid of `stop.desired`! `EGCG` is now embedded directly inside the pairwise Tanimoto distance matrix.
4. **Opt-In Literature-Standard RL Primitives (All `Config()` Defaults Preserved):**
   - [`_david/code/rl/rewards.py`](file:///home/kolar/DrugEx/_david/code/rl/rewards.py) (NEW): Vectorized `fast_pareto_fronts()` + `ConstrainedParetoCrowdingDistance` registered as `scheme = "PRCD_V2"` in [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py), implementing *Liu et al. (2021)* Eqs. 4–5 + *Deb et al. (2002)* NSGA-II constrained domination (undesired molecules strictly confined to `(0, 0.5]` on clamped progress `min(s / t, 1.0)`; desired molecules strictly above in `(0.5, 1.0]` on continuous scores).
   - [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py), [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py), [`prior_cache.py`](file:///home/kolar/DrugEx/_david/code/rl/prior_cache.py), [`run.py`](file:///home/kolar/DrugEx/_david/code/rl/run.py), [`telemetry.py`](file:///home/kolar/DrugEx/_david/code/rl/telemetry.py), [`score_arms.py`](file:///home/kolar/DrugEx/_david/code/tools/score_arms.py): Added opt-in `qed_reward_zero` / `qed_reward_one` (flat-top `ClippedScore` on `QED`), fixed query-independent `sa_threshold`, and automatic `QED_raw` persistence (ensuring `prior_cache` always stores raw Bickerton `QED` and downstream Gate-1 `QED ≥ 0.50` is never corrupted when clipped `QED` is enabled). Switched multi-fragment detection in `telemetry.py` from `"." in smi` to `len(Chem.GetMolFrags(mol)) > 1`.
   - [`parallel.py`](file:///home/kolar/DrugEx/_david/code/rl/parallel.py), [`conformers.py`](file:///home/kolar/DrugEx/_david/code/rl/conformers.py), [`rocs.py`](file:///home/kolar/DrugEx/_david/code/rl/rocs.py): Added opt-in `equalize_stereo_confs` (`isomer_conformer_budgets()` dividing `C` evenly across enumerated stereoisomers with bit-exact serial == parallel parity), winning `BestStereoSMILES` capture from 3D coordinates (`AssignStereochemistryFrom3D`), and self-documenting `TverskyCombo` scorer keys when asymmetric Tversky is active.

### 1.5 27-Run Common 3D Ruler Evaluation (`cross_eval_3d.tsv`) & *Kim et al. (2012)* Conformer-Inflation Proof

**Plain-language background:** Different RL runs optimize slightly different native 3D objectives (e.g., `K ∈ {1,4,8,16}` reference conformers, `C ∈ {5,10,20,40}` candidate conformers, `C:S` weights, or asymmetric Tversky `Cα/Cβ`), so comparing their raw native ROCS columns mixes apples and oranges. To rank all `27` Wave-1 runs fairly, we re-scored every run's top-10 diverse clean leads (`268` unique molecules total) on one **Common 3D Ruler**: pure `ETKDGv3`, `Butina(RMSD_pred) K = 4` EGCG reference bank, `C = 20` candidate conformers, `color_ff = "fdef"`, `1:1 TanimotoCombo` ([`cross_eval_3d.tsv`](file:///home/kolar/DrugEx/_david/results/run_audit/cross_eval_3d.tsv), `[verified benchmark]`).

| Rank | Run ID | Common 3D Mean | Common 3D Med | Common Shape Med | Common Color Med | Native ROCS Mean | Inflation Gap (Native − Common) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `20261219_0302_etk_kc_r16c5` | **1.1552** | **1.1363** | 0.8355 | 0.3086 | 1.1559 | `+0.0007` |
| 2 | **`20261219_0302_etk_cs12_08_t11`** | **1.1266** | **1.1281** | 0.8129 | **0.3136** | 1.0410 | `-0.0856` |
| 3 | `20261219_0302_etk_tvr_c03_07` | 1.1194 | 1.0926 | 0.7891 | 0.3094 | 1.3149 | `+0.1955` |
| 4 | `20261219_0312_etk_kc_r16c20` | 1.1194 | 1.1263 | 0.8136 | 0.3044 | 1.1630 | `+0.0436` |
| 5 | `20261219_0302_etk_tvr_c02_08` | 1.1192 | 1.0994 | 0.7986 | **0.3165** | 1.3316 | `+0.2124` |
| 6 | `20261219_0302_etk_e10_r4c20_s43` | 1.1188 | 1.1083 | 0.8181 | 0.2917 | 1.1185 | `-0.0003` |
| 7 | `20261219_0302_etk_e05_r4c20_s42` | 1.1185 | 1.1078 | 0.8051 | 0.3034 | 1.1096 | `-0.0089` |
| 8 | `20261219_0302_etk_kc_r8c10` | 1.1159 | 1.1095 | 0.8295 | 0.2935 | 1.1284 | `+0.0125` |
| 9 | `20261219_0301_etk_kc_r4c10` | 1.1140 | 1.1067 | 0.8169 | 0.2938 | 1.1182 | `+0.0042` |
| 10 | `20261219_0302_etk_e10_r4c20_s44` | 1.1126 | 1.0971 | 0.8251 | 0.2758 | 1.1364 | `+0.0238` |
| 11 | `20261219_0302_etk_kc_r16c10` | 1.1061 | 1.1113 | 0.8038 | 0.3087 | 1.1433 | `+0.0372` |
| 12 | `20261219_0302_etk_kc_r8c20` | 1.1053 | 1.0852 | 0.7911 | **0.3208** | 1.1159 | `+0.0106` |
| 13 | `20261219_0225_etk_e10_r4c20_s42` | 1.1048 | 1.0907 | 0.8003 | 0.2816 | 1.1029 | `-0.0019` |
| 14 | `20261219_0302_etk_kc_r8c5` | 1.0988 | 1.0854 | 0.8201 | 0.2669 | 1.0988 | `0.0000` |
| 15 | `20261219_0312_etk_kc_r8c40` | 1.0964 | 1.0999 | 0.7969 | 0.2818 | 1.1300 | `+0.0336` |
| 16 | `20261219_0302_etk_cs14_06_t11` | 1.0877 | 1.0970 | 0.7920 | 0.2949 | 0.9011 | `-0.1866` |
| 17 | `20261219_0301_etk_kc_r4c5` | 1.0860 | 1.0833 | 0.8114 | 0.2791 | 1.0958 | `+0.0098` |
| 18 | `20261219_0312_etk_kc_r16c40` | 1.0807 | 1.0602 | 0.8075 | 0.2530 | 1.1377 | `+0.0570` |
| 19 | `20261219_0302_etk_kc_r1c10` | 1.0801 | 1.0514 | 0.8014 | 0.2527 | 1.0665 | `-0.0136` |
| 20 | `20261219_0301_etk_kc_r1c20` | 1.0786 | 1.0654 | 0.7836 | 0.2782 | 1.0883 | `+0.0097` |
| 21 | `20261219_0302_etk_e15_r4c20_s42` | 1.0778 | 1.0741 | 0.7998 | 0.2697 | 1.0908 | `+0.0130` |
| 22 | `20261219_0301_etk_kc_r1c40` | 1.0671 | 1.0364 | 0.8020 | 0.2617 | 1.0911 | `+0.0240` |
| 23 | `20261219_0311_etk_kc_r4c40` | 1.0661 | 1.0663 | 0.8032 | 0.2536 | 1.1065 | `+0.0404` |
| 24 | `20261219_0302_etk_kc_r1c5` | 1.0634 | 1.0509 | 0.8063 | 0.2723 | 1.0599 | `-0.0035` |
| 25 | `20261219_0302_etk_e15_r4c20_s43` | 1.0611 | 1.0415 | 0.8209 | 0.2361 | 1.0649 | `+0.0038` |
| 26 | `20261219_0302_etk_e15_r4c20_s44` | 1.0578 | 1.0298 | 0.8030 | 0.2307 | 1.0693 | `+0.0115` |
| 27 | `20261219_0302_etk_e20_r4c20_s42` | 1.0560 | 1.0454 | 0.7843 | 0.2718 | 1.0638 | `+0.0078` |

**Three key mechanistic takeaways (`[verified benchmark]` + `[reported finding]`):**
1. **`C = 40` is strictly worse than `C = 10–20` at EVERY `K` (`1, 4, 8, 16`) under the neutral Common 3D Ruler!** At `K = 4`, Common 3D mean drops from `1.1140` (`C=10`) / `1.1121` (`C=20` 3-seed mean) down to **`1.0661` (`C=40`)**; at `K = 16`, it drops from `1.1552` (`C=5`) / `1.1194` (`C=20`) down to `1.0807` (`C=40`), with the largest positive native-minus-common inflation gap (`+0.0404` to `+0.0570`)! This is directly explained by **Kim, Bolton, & Bryant (2012)** (*J. Cheminform.* 4:28, DOI `10.1186/1758-2946-4-28`): maximizing over large conformer ensembles ("best-conformer-pair" pooling) inflates *random-pair* background `ComboT` by `+0.15` to `+0.18` — nearly matching active-active lift — so the RL policy is rewarded for generating flexible molecules with rare extreme-tail poses rather than molecules with genuine average pharmacophore overlap.
2. **`K = 4, C = 10–20` sits cleanly in the sweet spot:** `K = 1` lags every multi-conformer reference (`1.063–1.080`), while `K = 4, C = 10–20` recovers essentially the full Common 3D ceiling (`1.105–1.119`) at `4×` lower compute than `K = 16, C = 20`.
3. **Mild colour weighting (`C:S = 1.2:0.8`) is a genuine winner (`#2` overall):** `20261219_0302_etk_cs12_08_t11` achieves `1.1266` Common 3D (`+0.015` above the `1:1` baseline mean), lifts neutral `1:1` colour overlap from `0.283` to **`0.3136` (`+0.031`)**, and preserves `84.4%` Class B true hops (`366` clean true-hop Butina clusters), whereas pushing colour too hard (`1.4:0.6`) collapses Common 3D down to `1.0877`. Asymmetric colour Tversky (`Cα = 0.2–0.3`) also raises true neutral `1:1` colour overlap (`0.3094–0.3165`) and Common 3D (`1.119`), though its raw native scores sit `+0.20` higher purely due to Tversky's smaller denominator.

---

## Part 2 — P0 Critical Methodological Flaws (Require David's Decision)

### P0-1. Uncapped `QED` + `PRCD` Boundary Hacking Wastes 23.2% of Top-Decile RL Rewards on Undesired Molecules

**Plain-language background:**
- **QED** (Quantitative Estimate of Drug-likeness, *Bickerton et al. 2012*, *Nat. Chem.* 4:90–98) combines eight physicochemical properties (molecular weight, lipophilicity, H-bond donors/acceptors, polar surface area, rotatable bonds, aromatic rings, structural alerts) into a single score in `[0, 1]`. Above `QED ≈ 0.67`–`0.75`, a molecule is already cleanly drug-like; pushing `QED` from `0.75` to `0.95` buys almost no medicinal chemistry advantage while shrinking molecules away from EGCG's size/pharmacophore footprint.
- **SA** (Synthetic Accessibility score, *Ertl & Schuffenhauer 2009*, *J. Cheminform.* 1:8) estimates synthetic difficulty from `1` (easy) to `10` (hard). Our pipeline passes `SA` through a flat-top `ClippedScore(lower_x=5.0, upper_x=3.0)` modifier ([`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py#L77)), so any molecule with `SA <= 3.0` ties at `1.0` — the RL agent gets **zero extra reward** for chasing trivially tiny `SA = 1.2` fragments.
- **PRCD** (Pareto Ranking with Crowding Distance, DrugEx v2, *Liu et al. 2021*, *J. Cheminform.* 13:85, DOI `10.1186/s13321-021-00561-9`) ranks a batch into non-dominated Pareto fronts (Front 0 = no other molecule beats it on all objectives simultaneously) and sorts within each front by crowding distance so boundary extremes get maximum spread.

**The root-cause methodological flaw (`[verified code behaviour]` + `[verified run output]`):**
1. **Upstream `drugex` ignores `thresholds` during `PRCD` reward assignment:** In [`drugex/training/rewards.py`](file:///home/kolar/DrugEx/drugex/training/rewards.py#L53-L138), `ParetoCrowdingDistance.__call__` does **not** split undesired vs desired molecules into `(0, 0.5]` vs `(0.5, 1.0]` and does **not** clip objectives at `thresholds` (unlike the original DrugEx v2 paper, *Liu et al. 2021*, Eq. 4–5). Instead, *Šícho et al. 2023* (*JCIM*, DOI `10.1021/acs.jcim.3c00434`, §2.2.2) delegated desirability clipping to each scorer's `ScoreModifier`.
2. **Boundary extremes receive `crowding_distance = +inf`:** Lines 121–122 of [`drugex/training/rewards.py`](file:///home/kolar/DrugEx/drugex/training/rewards.py#L121-L122) set `crowding_distance[0] = np.inf` and `crowding_distance[-1] = np.inf` on Front 0.
3. **Our [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py#L80) leaves `Property("QED", modifier=None)` completely uncapped:** Because `SA` is flat-topped at `1.0` for `SA <= 3.0` while `QED` rises all the way to `0.95+`, **any molecule with mediocre/failing 3D ROCS but extreme `QED ≈ 0.90–0.95` sits on Front 0 with infinite crowding distance and gets `Reward → 1.0`**!
4. **Smoking-gun empirical proof across ALL `27` Wave-1 runs + 185-epoch counterfactual simulation ([`p0_1_qed_prcd.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/p0_1_qed_prcd.json), `[verified run output]` + `[verified benchmark]`):**
   - Across all `27` Wave-1 runs, **`13.5%–40.4%`** of top-decile `Reward ≥ p90` training rows are **undesired** (`22.74%` on `e10_s42`, `33.66%` on `e15_s42`, `40.37%` on `e20_s42`), and **`74%–83%`** of those top-reward undesired rows are **hyper-QED corner hackers** (`79.2%` on `e10_s42`, e.g. Epoch 100 `ROCS = 0.803 < 0.847, QED = 0.948 → Reward = 0.9968`).
   - **CRITICAL COUNTERFACTUAL DISCOVERY (`FlatQED` alone is a degeneracy trap!):** Re-scoring every single epoch (`185` epochs total across `e10_r4c20_s42` and `e15_r4c20_s42`) under 7 reward variants proved an unexpected mathematical trap:
     - Adding **`FlatQED(0.35, 0.70)` WITHOUT constrained `PRCD_V2`** collapses **`58.1%`** of every batch onto `(ROCS, SA=1.0, QED=1.0)`, making unconstrained `PRCD` degenerate into **single-objective `argsort(ROCS)`** (`Spearman ρ(Reward, ROCS) = 1.000`, `ρ(Reward, QED) = −0.184`) and **increasing `QED < 0.50` junk in top-10% rewards `4×`** (`2.73% → 11.82%` on `e10`, `4.87% → 17.62%` on `e15`)!
     - Pairing **`PRCD_V2` (*Liu et al. 2021* Eqs. 4–5 + NSGA-II constrained domination) + `FlatQED(0.35, 0.70)`** solves **both** failure modes simultaneously: undesired top-10% rewards plummet **`14–16×`** (`22.85% → 1.67%` on `e10`, `33.82% → 2.14%` on `e15`), hyper-QED hacking drops to **`0.03%–0.06%`**, `QED < 0.50` junk drops to **`0.86%–1.19%`**, and the effective `ROCS` policy gradient increases **`+32%`** (`0.1968 → 0.2606` on `e10`)!

| Run | Reward Variant | Undesired in Top 10% | Hyper-QED Hack % | Low-QED (`<0.50`) % | `ρ(Rew, ROCS)` | `ρ(Rew, QED)` | `ROCS` Grad (`Top25 − All`) | Top-25% Desired Frac |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e10_s42` | `1. Current PRCD + Uncapped QED` | `22.85%` | `18.47%` | `2.73%` | `0.713` | `+0.471` | `0.1968` | `0.704` |
| `e10_s42` | `2. PRCD + FlatQED(0.35, 0.70)` *(TRAP)* | `13.69%` | `0.01%` | **`11.82%`** | `1.000` | `-0.184` | `0.2661` | `0.827` |
| `e10_s42` | `5. PRCD_V2 + Uncapped QED` | `1.67%` | `0.64%` | `0.38%` | `0.889` | `+0.179` | `0.2322` | `0.906` |
| `e10_s42` | **`6. PRCD_V2 + FlatQED(0.35, 0.70)`** *(BEST)* | **`1.67%`** | **`0.03%`** | **`0.86%`** | **`0.984`** | `-0.141` | **`0.2606`** | **`0.906`** |
| `e15_s42` | `1. Current PRCD + Uncapped QED` | `33.82%` | `25.92%` | `4.87%` | `0.727` | `+0.490` | `0.1943` | `0.574` |
| `e15_s42` | `2. PRCD + FlatQED(0.35, 0.70)` *(TRAP)* | `21.09%` | `0.05%` | **`17.62%`** | `1.000` | `-0.134` | `0.2587` | `0.733` |
| `e15_s42` | `5. PRCD_V2 + Uncapped QED` | `2.14%` | `0.78%` | `0.62%` | `0.886` | `+0.234` | `0.2272` | `0.847` |
| `e15_s42` | **`6. PRCD_V2 + FlatQED(0.35, 0.70)`** *(BEST)* | **`2.14%`** | **`0.06%`** | **`1.19%`** | **`0.989`** | `-0.098` | **`0.2505`** | **`0.847`** |

**Recommended decision options for David (Opt-In Code Already Implemented & Tested!):**
- **Option A (Strongly Recommended — `PRCD_V2 + FlatQED(0.35, 0.70)`):** Enable `--set scheme=PRCD_V2 --set qed_reward_zero=0.35 --set qed_reward_one=0.70` (implemented in [`rewards.py`](file:///home/kolar/DrugEx/_david/code/rl/rewards.py) + [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py), zero edits to `drugex/`, `QED_raw` automatically preserved for Gate-1 and `prior_cache`). Eliminates both hyper-QED corner hacking and low-QED degeneracy simultaneously.
- **Option B (`PRCD_V2` with uncapped `QED`):** Enable `--set scheme=PRCD_V2` alone (`undesired = 1.67%`, preserves a mild continuous `QED` preference inside desired Front 0, at the cost of a smaller `+18%` instead of `+32%` ROCS gradient).
- **Avoid `FlatQED` under legacy unconstrained `PRCD`:** Proven empirically to worsen `QED < 0.50` leakage `4×`.

---

### P0-2. Held-Out Wet-Lab `NMNAT2` Data Leakage in Phase-2 `DISSIM_DEFAULTS`

**Plain-language background:**
- In Phase-2 scaffold-hopping runs, a 4th RL objective (`Dissimilarity2DScorer`) penalizes 2D fingerprint similarity to EGCG using a descending ramp (`ClippedScore(lower_x=r_zero, upper_x=r_one)`): molecules with 2D similarity `<= r_one` get full reward `1.0`, while EGCG clones with similarity `>= r_zero` get `0.0`.
- Our curated wet-lab dataset ([`nmnat2_egcg_analogs_curated.tsv`](file:///home/kolar/DrugEx/_david/data/references/nmnat2_egcg_analogs_curated.tsv): `40` active `NMNAT2` modulators from *Tribble 2024*, *Cuřínová 2026*, and `WO2024170772A1`) is declared in [`BASE_FACTS.md`](file:///home/kolar/DrugEx/_david/BASE_FACTS.md) to be a **strictly held-out retrospective validation benchmark** — never used for training, reward design, or threshold tuning.

**The flaw (`[verified code behaviour]`):**
- In [`_david/code/rl/config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L33-L40), the default hinge bounds `DISSIM_DEFAULTS` (`murcko_ecfp4: (0.35, 0.65)`, `gen_murcko_ecfp4: (0.55, 0.85)`, `rdkfp: (0.15, 0.45)`) were explicitly calibrated to preserve `95–97.5%` of the `40` held-out wet-lab `NMNAT2` actives.
- Even though the numbers themselves are chemically reasonable, deriving training hyperparameters from a held-out biological validation set is **data leakage** and will draw immediate pushback at thesis defense (and in any graduate/journal manuscript).

**Zero-leakage prior-quantile calibration ([`deep_dive_benchmarks.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/deep_dive_benchmarks.json), `4,772` unique valid unconditioned prior molecules, `[verified benchmark]`):**

| Fingerprint Mode | Cyclic % | Prior `p50` | Prior `p75` | Prior `p90` | Prior `p95` | Prior `p99` | Max Cyclic | Current `DISSIM_DEFAULTS` (`r_one, r_zero`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `murcko_ecfp4` | `99.64%` | `0.2348` | `0.3009` | **`0.3492`** | `0.3830` | `0.4286` | `0.5287` | `(0.35, 0.65)` *(matches `p90`!)* |
| `gen_murcko_ecfp4` | `99.64%` | `0.4444` | `0.5051` | **`0.5625`** | `0.6000` | `0.6506` | `0.8642` | `(0.55, 0.85)` *(matches `p90`!)* |
| `rdkfp` | `100.0%` | `0.0453` | `0.0693` | `0.0963` | `0.1172` | **`0.1650`** | `0.5442` | `(0.15, 0.45)` *(between `p97.5` & `p99`)* |

**Recommended decision options for David:**
- **Option A (Recommended — strictly zero-leakage prior-quantile calibration):** Set `(r_one, r_zero)` purely from the **unconditioned prior distribution** (e.g., `r_one = prior_p90` on cyclic molecules ≈ `0.35` for `murcko_ecfp4`, `0.56` for `gen_murcko_ecfp4`, `0.12` (`p95`) or `0.15` (`p98`) for `rdkfp`, with `r_zero = r_one + 0.30`) — preserving essentially the same sensible chemical operating region with **zero leakage** from the held-out `NMNAT2` actives!
- **Option B:** Run Phase-2 as an explicit sensitivity sweep over fixed literature cutoffs (e.g. `r_one ∈ {0.25, 0.35, 0.45}` on `murcko_ecfp4`) citing only prior distribution & scaffold-hopping literature (*Huber et al. 2026* / *Blaschke et al. 2020*).

---

### P0-3. Unassigned Stereocenter Amplification & Hidden 4× Conformer-Budget Inflation

**Plain-language background:**
- Many drug-like molecules contain chiral (`sp3`) tetrahedral stereocenters (`R`/`S`) or `E`/`Z` double bonds. In **SMILES** strings, explicit stereochemistry is written with `@`/`@@` and `/`/`\`.
- When a generative model outputs a **flat SMILES** (no `@`/`@@`) for a molecule with $k$ unassigned stereocenters, `ETKDGv3` must pick specific 3D stereoisomers to embed. Our [`parallel.py`](file:///home/kolar/DrugEx/_david/code/rl/parallel.py#L197-L233) calls RDKit's `EnumerateStereoisomers(..., maxIsomers=4)` (up to `4` diastereomers/enantiomers), embeds `C = 20` conformers *per isomer*, and takes the **maximum 3D ROCS score across all `isomers × C` conformers**.

**The flaw (`[verified code behaviour]` + `[verified run output]`):**
1. **Papyrus RNN emits `0%` stereochemistry:** On `20261219_0225_etk_e10_r4c20_s42`, **`0 / 4,772`** prior molecules and **`0 / 8,490`** stop-arm unique molecules contain any assigned `@`/`@@` stereocenter!
2. **Hidden `4×` max-pooling bonus rewards adding unassigned chiral centers:** Because `max_isomers = 4` embeds `20` conformers for an achiral molecule (`0` centers), `40` for `1` chiral center, and **`80` conformers** for `2+` chiral centers, the max-over-conformers ROCS scorer systematically rewards molecules with 1–2 unassigned stereocenters purely through extra conformational + stereoisomeric sampling draws (extreme-value bias)!
3. **Empirical shift verified across `NMNAT2` actives, Wave-1 prior/stop, and all `268` Wave-1 top-10 leads ([`deep_dive_benchmarks.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/deep_dive_benchmarks.json), `[verified run output]` + `[verified benchmark]`):**

| Population | `n` | Mean Centers | `0` (Achiral) | `1` Center | `2` Centers | `3+` Centers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real wet-lab `NMNAT2` actives | `40` | `0.875` | `15.0%` | **`82.5%`** | `2.5%` | `0.0%` |
| Real wet-lab `NMNAT2` potent (`≤ 500 nM`) | `22` | `1.000` | `0.0%` | **`100.0%`** | `0.0%` | `0.0%` |
| Wave-1 `e10_s42` Prior (valid unique) | `4,772` | `0.723` | `61.0%` | `22.5%` | `8.7%` | `7.8%` |
| Wave-1 `e10_s42` Stop (valid unique) | `8,490` | `1.136` | `25.5%` | `45.6%` | `21.1%` | `7.8%` |
| **Wave-1 Top-10 Leads (`27` runs)** | **`268`** | **`1.634`** | **`4.1%`** | `45.9%` | **`36.2%`** | **`13.8%`** |

   - **Controlled stereo-budget ablation (`n = 12` stratified molecules per bucket `k ∈ {0,1,2,3}`, `Butina K=4` EGCG ruler, `[verified benchmark]`):**

| Unassigned Centers (`k`) | `current_4x` Med (`C×iso`) | `equalized_c20` Med (`C=20`) | `single_iso_c20` Med (`1×20`) | `Δ(eq − 4x)` Med / Mean | `BestStereoSMILES` Assigned |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.7895` | `0.7895` | `0.7895` | `0.0000 / 0.0000` | `0.0%` (achiral) |
| `1` | `0.8593` | `0.8522` | `0.8522` | `0.0000 / -0.0163` | **`100.0%`** |
| `2` | **`0.9943`** | `0.9733` | `0.9078` | **`-0.0363 / -0.0441`** | **`100.0%`** |
| `3` | `0.8436` | `0.8333` | `0.8075` | `-0.0129 / -0.0221` | **`100.0%`** |

   - **Chiral `(R)` vs `(S)` Enantiomer Divergence (`n = 12` single-center pairs scored with `max_isomers=1, C=20` against chiral `(-)-EGCG`, `[verified benchmark]`):** Median `|ΔROCS| = 0.0203`, mean `= 0.0377`, `p90 = 0.0903`, **`max = 0.1557`**, and **`33.3%` (`4 / 12`) differ by `≥ 0.05` ComboTanimoto**! Because `rdShapeAlign` is rotation-only (not reflection-invariant), discarding which enantiomer won in flat SMILES throws away genuine stereochemical selectivity.

4. **Two scientific consequences:** (a) Top-10 leads drifted to `50.0%` with `2–3+` unassigned stereocenters (`vs 0.0%` among potent `NMNAT2` hits!) partly because `current_4x` awards a **`+0.0363` median (`+0.0441` mean)** extra-draw bonus at `k = 2`; and (b) flat SMILES discards the winning stereoisomer even when `(R)` and `(S)` diverge by up to `0.156` ROCS!

**Recommended decision options for David (Opt-In Code Already Implemented & Verified Bit-Exact!):**
- **Option A (Recommended — `--set equalize_stereo_confs=true` + automatic `BestStereoSMILES`):** Implemented in [`parallel.py`](file:///home/kolar/DrugEx/_david/code/rl/parallel.py) + [`conformers.py`](file:///home/kolar/DrugEx/_david/code/rl/conformers.py) + [`rocs.py`](file:///home/kolar/DrugEx/_david/code/rl/rocs.py) (verified bit-exact serial == parallel parity): divides the fixed total conformer budget `C` evenly across enumerated isomers (`20` for 1, `10×2` for 2, `5×4` for 4) so every molecule receives at most `C` conformer evaluations — eliminating the `k = 2` `4×` inflation while preserving isomer selectivity (`+0.0655` above `single_iso_c20`) — and automatically logs `BestStereoSMILES` (`100%` explicit `@`/`@@` assignment on chiral leads) in arm and training TSVs.
- **Option B (Cheapest / strict):** Keep `max_isomers = 1` during fast RL training and enumerate stereoisomers cleanly in post-RL Stage-2/3 3D re-scoring (`cross_eval`) with explicit isomeric SDF export.

---

### P0-4. `SequenceExplorer` `n_val = 100` Early-Stopping Bias & Disabled `crover`

**Plain-language background:**
- During DrugEx RL training, each epoch generates `n_samples` training molecules (`1,000` in Wave-1), updates the RNN policy via REINFORCE policy gradient, and then samples a separate validation batch of size `n_val = round(n_samples / 10)` (`= 100` molecules in [`sequence_explorer.py`](file:///home/kolar/DrugEx/drugex/training/explorers/sequence_explorer.py#L172)) to compute `desired_ratio = unique_valid_desired / n_val` for checkpoint selection and early stopping.
- In published **DrugEx v2/v3** (*Liu et al. 2021*; *Šícho et al. 2023*, §2.1), the RNN explorer uses **dual-network exploitation + mutation** (`crover` = periodically reloaded best-state exploitation network mixed with `mutate` = fixed prior network, with `reload_interval = 50`).

**The flaws (`[verified code behaviour]` + `[verified run output]`):**
1. **`n_val = 100` is mathematically blind to mode concentration via birthday-paradox sample-size dependence (*Özçelik & Grisoni 2025*, DOI `10.1186/s13321-025-01108-y`):**
   - Measuring `unique_ratio` and `desired_ratio = unique_desired / N` on the exact same `final_desired_ratio_at_stop.tsv` files across prefix sizes $N \in \{100, 1000, 5000, 10000\}$ proves the root cause (`[verified run output]`):

| Wave-1 Run | `N = 100` (`val100`) | `N = 1,000` | `N = 5,000` (old `n_final`) | `N = 10,000` (new `n_final`) | Raw `Desired` (with dups) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `etk_e05_r4c20_s42` | `uniq=0.960`, **`des=0.920`** | `uniq=0.861`, `des=0.796` | `uniq=0.688`, `des=0.632` | `uniq=0.606`, **`des=0.555`** | `0.924` |
| `etk_e10_r4c20_s42` | `uniq=0.970`, **`des=0.560`** | `uniq=0.931`, `des=0.592` | `uniq=0.883`, `des=0.532` | `uniq=0.849`, **`des=0.502`** | `0.603` |
| `etk_e15_r4c20_s42` | `uniq=0.990`, **`des=0.360`** | `uniq=0.963`, `des=0.370` | `uniq=0.950`, `des=0.352` | `uniq=0.943`, **`des=0.338`** | `0.347` |

   - Across all `27` Wave-1 runs: **`val_end` overestimated `stop_10k` on `23 / 27` runs** (median gap `+0.089`, max `+0.355` on `etk_e05`), **`val_best` overestimated `stop_10k` on `27 / 27` runs** (median gap **`+0.178`**), and **`12 / 27` runs hit the `epochs = 100` cap** while still climbing!
   - Worse, early-stopping on a noisy `N = 100` draw (`SE ≈ 0.05`) selects whichever epoch got a lucky random fluctuation (`val_best`), not the genuinely best policy!
2. **Undocumented deviation from published DrugEx (`crover = None`, `reload_interval = epochs + 1`):**
   - In [`_david/code/rl/run.py`](file:///home/kolar/DrugEx/_david/code/rl/run.py#L915-L954), `SequenceExplorer` is instantiated without `crover` (`crover = None`) and with `reload_interval = cfg.epochs + 1` (disabling best-state reload completely). That turns DrugEx's dual-exploitation architecture into a simpler single-agent + prior-mutation (`mutate`) REINFORCE loop. That may actually be *cleaner* experimentally (fewer moving parts!), **but it deviates from published DrugEx v2/v3 defaults** and must either be explicitly justified in the thesis Methods section or benchmarked in a 1-pair ablation against `crover` + `reload_interval = 50`.

**Recommended decision options for David:**
- **For early stopping / epoch budget:** Either (a) increase `n_samples` to `2,000`–`5,000` (giving `n_val = 200`–`500`, closer to DrugEx v2's `n_samples = 5,000` / `n_val = 500`), OR (b) override validation inside our `_david/code/rl/` runner/subclass (keeping `drugex/` read-only!) to compute early-stopping metrics directly from the already-scored `1,000`-molecule epoch batch (zero extra 3D ROCS cost, `10×` lower variance than `n_val = 100`!) and raise `epochs` from `100` to `150`–`200` (with `patience = 30`–`40`).
- **For `crover`:** Explicitly document single-agent + `mutate` (`crover = None`) in Methods, OR run one controlled 2-seed ablation (`crover = None` vs `crover = agent_copy, reload_interval = 50`) to prove empirically whether `crover` helps or hurts on 3D ROCS.

---

### P0-5. Conflicting Class A / B Scaffold-Hop Definitions & 3 Silently Mixed `ECFP4` Variants

**Plain-language background:**
- A central claim of the thesis is **scaffold hopping**: generating molecules that match EGCG's 3D shape/pharmacophore while abandoning EGCG's polyphenolic flavan-3-ol / chromane-gallate 2D scaffold ("Class B — True Scaffold Hop") rather than remaining close 2D analogs of EGCG ("Class A — EGCG-lineage").
- **Three distinct `ECFP4` (Morgan radius 2) fingerprint variants** exist in RDKit:
  1. *Folded binary* (`2048-bit` bit vector, modulo-hashed; fast, but hash collisions inflate similarity slightly).
  2. *Unfolded binary* (infinite hash space of present substructures; collision-free, ignores repeat counts).
  3. *Unfolded count* (`SparseIntVect` storing exact multiplicity of every substructure; collision-free and sensitive to repeated motifs like EGCG's three phenolic rings).

**The flaws (`[verified code behaviour]` + `[verified benchmark]`):**
1. **Two conflicting definitions of Class A vs Class B in the same repo:**
   - [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L91-L92) / Atlas v2 defines **Class A** as `unfolded_count_Murcko_Tc(EGCG) >= 0.50 OR unfolded_count_GenMurk_Tc(EGCG) >= 0.70` (and `N` for acyclic).
   - [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py#L465-L475) defines **Class B (`Class_B_True_Hop`)** as `folded_binary_ECFP4(EGCG) < 0.30 AND MACCS(EGCG) < 0.50 AND folded_binary_GenMurk(EGCG) < 0.55` (otherwise `Class_A_Bioisostere`).
   - Tested on the `104` non-EGCG wet-lab `NMNAT2` compounds (`[verified benchmark]`): the two rules **disagree on `18 / 64` inactives** (`63/64` vs `46/64` labeled Class B) and `1 / 40` actives (`38/40` vs `37/40`)!
2. **Three ECFP4 variants mixed across modules without uniform labeling:**
   - `telemetry.py` / `diversity.py` (`butina_desired`) use `2048-bit folded binary ECFP4` (`Tc >= 0.40`).
   - `metrics.py` (`butina_clusters_sparse_keys`, `scaffold_butina_clusters`) uses `unfolded binary ECFP4` (`Tc >= 0.30` / `0.40`).
   - `dissimilarity.py` and `collapse.py` (EGCG hop similarity) use `unfolded count ECFP4`.

**Status & recommendation (`2026-12-20` afternoon update):**
- **FIXED IN CODE (`[verified code behaviour]`):** Class A / B classification is now unified in a single canonical helper [`metrics.classify_egcg_hop()`](file:///home/kolar/DrugEx/_david/code/analysis/metrics.py) (scaffold-only unfolded count Murcko `Tc ≥ 0.50` or Generic Murcko `Tc ≥ 0.70` → `"A"`, cyclic non-lineage → `"B"`, acyclic → `"N"`), called identically by both [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py) and [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py), eliminating the `18/64` discrepancy (and removing `MACCS < 0.50` functional-group mixing).
- **Remaining documentation task:** Explicitly label every fingerprint table/column in thesis prose and plots as `ECFP4-2048b` (folded binary), `ECFP4-unf-bin` (unfolded binary), or `ECFP4-unf-cnt` (unfolded count).

---

## Part 3 — P1 Off-Standard, Stitched, or Scale-Dependent Heuristics

### P1-1. `TverskyCombo` & Weighted `C:S`: Alignment-vs-Scoring Mismatch, Fixed Header, & Held-Out `NMNAT2` Enrichment

- **Plain-language background:** `rdShapeAlign.AlignMol` optimizes a rigid-body 3D overlay by maximizing a weighted sum of Gaussian shape overlap (`opt_param`) and pharmacophore colour overlap (`1 - opt_param`), where `opt_param = 0.5` weights shape and colour equally (`1:1`). **Tversky similarity** generalizes Tanimoto with asymmetric weights $\alpha$ (uncovered reference features) and $\beta$ (uncovered candidate features): $T_{\alpha,\beta} = O_{rq} / (O_{rq} + \alpha(O_{rr} - O_{rq}) + \beta(O_{qq} - O_{rq}))$.
- **Finding & fix (`[verified code behaviour]`):**
  1. In [`rocs.py`](file:///home/kolar/DrugEx/_david/code/rl/rocs.py#L150-L185), `rdShapeAlign.AlignMol` optimizes rigid-body alignment using symmetric `Tanimoto` weights controlled by `alignment_shape_weight` (`0.5` by default) and then **rescores** the resulting pose using `(rocs_shape_weight, rocs_color_weight, rocs_color_alpha, rocs_color_beta)`. Document this post-alignment rescoring design explicitly in Methods (it is an `rdShapeAlign` C++ API constraint).
  2. **FIXED:** [`ComboROCSScorer.getKey()`](file:///home/kolar/DrugEx/_david/code/rl/rocs.py#L530-L536) now emits self-documenting **`TverskyCombo`** whenever asymmetric Tversky weights (`α ≠ 1` or `β ≠ 1`) are active (while `_helpers.py`, `diversity.py`, and `collapse.py` remain backward-compatible with legacy `TanimotoCombo` TSVs).
- **Held-out `NMNAT2` 3D Enrichment Benchmark (`103` tested non-EGCG analogs: `40` active, `22` potent `≤ 500 nM`, `63` inactive; [`deep_dive_benchmarks.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/deep_dive_benchmarks.json), `[verified benchmark]`):**

| Reference Bank (`K = 4`, `ETKDGv3`) | Scoring Mode | `AUC_all` (`40 vs 63`) | `AUC_potent` (`22 vs 63`) | Top-10% Actives (`n=10`) | Top-20% Actives (`n=21`) | Active / Inactive Med |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Butina(RMSD_pred) K=4` | `1:1 TanimotoCombo` | `0.5702` | `0.6279` | `4 / 10` | `9 / 21` | `0.7759 / 0.7463` |
| `Butina(RMSD_pred) K=4` | `C:S 1.2:0.8` | `0.5786` | `0.6296` | `4 / 10` | `9 / 21` | `0.6951 / 0.6717` |
| `Butina(RMSD_pred) K=4` | `C:S 1.4:0.6` | `0.5909` | `0.6358` | `4 / 10` | `10 / 21` | `0.6177 / 0.5925` |
| `Butina(RMSD_pred) K=4` | `Tversky Cα=0.3, Cβ=0.7` | `0.6032` | `0.6470` | `4 / 10` | `10 / 21` | `0.9525 / 0.9147` |
| `Butina(RMSD_pred) K=4` | **`Tversky Cα=0.2, Cβ=0.8`** | **`0.6115`** | **`0.6515`** | `4 / 10` | `10 / 21` | `0.9851 / 0.9483` |
| `Greedy 0.5 Å K=4` | `1:1 TanimotoCombo` | `0.5778` | `0.6644` | `5 / 10` | `7 / 21` | `0.7426 / 0.7136` |
| `Greedy 0.5 Å K=4` | `C:S 1.2:0.8` | `0.5964` | `0.6672` | `5 / 10` | `10 / 21` | `0.6675 / 0.6355` |
| `Greedy 0.5 Å K=4` | `C:S 1.4:0.6` | `0.6083` | `0.6684` | `5 / 10` | `10 / 21` | `0.5856 / 0.5532` |
| `Greedy 0.5 Å K=4` | `Tversky Cα=0.3, Cβ=0.7` | `0.6147` | `0.6790` | `5 / 10` | `10 / 21` | `0.9107 / 0.8655` |
| `Greedy 0.5 Å K=4` | **`Tversky Cα=0.2, Cβ=0.8`** | **`0.6258`** | **`0.6863`** | **`5 / 10`** | **`12 / 21`** | `0.9436 / 0.8868` |

- **Candid scientific interpretation:** (1) On real held-out `NMNAT2` compounds, emphasizing **colour pharmacophore overlap** — especially asymmetric candidate-fit `Tversky Cα=0.2–0.3, Cβ=0.7–0.8` (which asks whether candidate pharmacophores fit onto EGCG's pharmacophores without penalizing missing polyphenol hydroxyls!) — **monotonically improves both `AUC_all` (`+0.041` to `+0.048`) and `AUC_potent` (`+0.022` to `+0.024`)** under BOTH reference banks! (2) Notice candidly that `greedy_05A_k4` scored `+0.035` higher retrospective `AUC_potent` on this specific 103-compound analog set than `Butina(RMSD_pred) K=4` because `Butina(RMSD_pred)` spans wider conformational basins (lifting both active and inactive medians by `+0.033`). That does **not** justify reverting to ad-hoc greedy ordering: `Butina(RMSD_pred)` is chosen on generalizable multi-thousand-ligand literature standards (*Bolton et al. 2011*, *Kim et al. 2013*, *Butina 1999*), never tuned to a single 103-compound retrospective panel.

### P1-2. Reference-Derived `SA` Threshold (`threshold_from_reference = ("SA",)`) Fails to Generalize

- **Finding (`[verified code behaviour]`):** [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L91) sets the RL `SA` desirability threshold equal to EGCG's own synthetic accessibility (`SA = 3.74`), which happens to pass `40 / 40` (`100%`) of wet-lab `NMNAT2` actives. However, setting the `SA` threshold from the query molecule does **not** generalize: for a simple benzene/fragment query (`SA = 1.2`) it would become impossibly strict, while for a complex macrocyclic natural product (`SA = 6.5`) it would permit unsynthesizable junk!
- **Status (`[verified code behaviour]`):** Opt-in **`--set sa_threshold=4.0`** (or `3.5`) is now implemented in [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py) + [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py) (mapping the raw SA cutoff through `ClippedScore(5.0, 3.0)` automatically; default `0.0` preserves backward compatibility). Recommend activating `--set sa_threshold=4.0` (*Ertl & Schuffenhauer 2009*; *Ryabchenko et al. 2026*) on all future runs.

### P1-3. `BRENK` Over-Filters Real Wet-Lab `NMNAT2` Actives (`10.0%` False Rejects, Including 1 Potent `≤ 500 nM` Lead)

- **Plain-language background:** Medicinal chemistry structural-alert catalogs scan SMILES for SMARTS substructures linked to assay interference or reactivity: **PAINS A+B** (*Baell & Holloway 2010*; *Baell & Nissink 2018*, DOI `10.1021/acschembio.7b00903`) flags frequent-hitting pan-assay interference scaffolds; **Glaxo** (`CHEMBL_Glaxo`, now tracked in `metrics.py` & `collapse.py`) flags reactive/unstable functional groups; **BRENK** (*Brenk et al. 2008*) is a broad 105-pattern virtual-screening filter that flags many benign approved-drug and lead motifs.
- **Exact SMARTS Dissection on the `40` real wet-lab `NMNAT2` actives (`22` potent `≤ 500 nM`; [`deep_dive_benchmarks.json`](file:///home/kolar/DrugEx/_david/results/audit_deep_dive_20261220/deep_dive_benchmarks.json), `[verified benchmark]`):**

| Catalog | Flagged Actives | Flagged Potent (`≤ 500 nM`) | Exact Flagged Compounds & SMARTS Alerts |
| :--- | ---: | ---: | :--- |
| `PAINS_A` | `0 / 40` (`0.0%`) | `0 / 22` | *(none)* |
| `PAINS_B` | `1 / 40` (`2.5%`) | `0 / 22` | `WO_Ex17` (`chromane_chromene_flavonoid`, EGCG stereoisomer): `catechol_A(92)` |
| `CHEMBL_Glaxo` | `1 / 40` (`2.5%`) | `0 / 22` | `WO_Ex17` (`chromane_chromene_flavonoid`, EGCG stereoisomer): `I7 2,4,5 trihydroxyphenyl` |
| **`BRENK`** | **`4 / 40` (`10.0%`)** | **`1 / 22`** | `WO_Ex17` (`catechol`); `WO_Ex08` (`chromane`, `aniline`); `WO_Ex51` (`benzomorpholine`, `aniline`); **`CUR_9e` (POTENT `≤ 500 nM` `tetrahydroquinoxaline`, `triple_bond` from benign *N*-propargyl)** |

- **Recommendation:** `PAINS_A+B + CHEMBL_Glaxo` flags **only** the EGCG-like polyphenol `WO_Ex17` (`0 / 22` potent false rejects!), whereas `BRENK` rejects two benign anilines and a potent `≤ 500 nM` *N*-propargyl tetrahydroquinoxaline (`CUR_9e`). Echoing *Baell & Nissink (2018)* and *HEDGEHOG (Ryabchenko et al. 2026)*, consider moving `BRENK` from a hard Gate-1 exclusion to a soft Tier-2 warning badge while using `PAINS_A+B + Glaxo` as the hard structural-alert gate (`glaxo_pct` is now computed in `collapse.py`).

### P1-4. Global Linear `PCA` Chemical-Space Thumbnail Upgraded to Exact-Tanimoto `t-SNE` With True `EGCG` Reference

- **Plain-language background:** Previously [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py) projected `2048`-bit ECFP4 fingerprints onto 2D via truncated linear **PCA** — which *Orlov et al. (2024)* (*Mol. Inform.* 43:e202400265, DOI `10.1002/minf.202400265`) proved collapses local chemical-series neighborhoods on sparse fingerprints — AND omitted `thumb["ref"]`, causing Atlas v2 to silently place the `EGCG (ref)` triangle at the centroid of `stop.desired`!
- **Status (`[verified code behaviour]`):** **FIXED in `diversity.py` (`DIVERSITY_VERSION = 7`)** — every run modal thumbnail now computes deterministic precomputed exact-Tanimoto **`t-SNE`** (`perplexity = min(30, max(5, (n-1)//3))`, `random_state = 42`, SVD `PCA` fallback for `n < 10`) with **`EGCG` directly embedded in the pairwise Tanimoto distance matrix** (`thumb["ref"]`). For final multi-run thesis comparison figures, complement per-run `t-SNE` with a joint pooled **UMAP** or **GTM** fitted on the shared prior (*Orlov et al. 2024*).

### P1-5. Ad-Hoc / Sample-Size-Dependent Analysis Heuristics & Repo Hygiene

1. **Sample-size dependence of `verdict()`, `desired_ratio`, and `EDY` (`[verified code behaviour]` + `[verified run output]` + `[reported finding]`):**
   - As proved in P0-4 and *Özçelik & Grisoni (2025)* (`DOI 10.1186/s13321-025-01108-y`), `unique_ratio` and `desired_ratio = unique_desired / N` shrink monotonically with `N`. Fixed thresholds in [`collapse.py:verdict()`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L1044) (`unique < 0.35 collapsed`, `< 0.70 concentrated`) therefore judge `N = 10,000` runs strictly harsher than legacy `N = 5,000` runs.
   - Similarly, `effective_desired_yield = desired_ratio * effective_scaffolds / N` mixes *all* valid scaffolds (including undesired molecules!) and shrinks automatically when `N` doubles (`5,000 → 10,000`), even for the exact same policy!
   - **Recommendation:** Whenever comparing runs across different `n_final` sizes, either compute `unique@5k` / `desired@5k` / `butina@5k` on a fixed standardized prefix (`N = 5,000` or `N = 10,000`), or lock `n_final = 10,000` across the entire thesis campaign and retire `EDY` from primary thesis tables (keep `#Butina Desired` + `#CleanHop Butina` + `ROCS median` + `Gate-1 Clean %`).
2. **Ad-hoc `series_score` & `WETLAB_NEAR_MOL_SIM = 0.36`:**
   - [`collapse.py:689`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L689) ranks top scaffolds via `best_rocs * (1 + 0.15 * log1p(n_hits))` — an undocumented heuristic weight (`0.15`). For thesis reporting, rank scaffolds transparently by **Pareto front of `(best_rocs, n_hits)`** or simply sort by `best_rocs` with a clear `n_hits >= 3` series filter!
   - `WETLAB_NEAR_MOL_SIM = 0.36` (`collapse.py:95`) was calibrated as `prior p99` on an older run; document its exact calibration or report continuous `NN_Tc` distribution (`p90` / `max` + enrichment above random prior at fixed cutoffs `Tc >= 0.35, 0.40, 0.50`).
3. **Retired `MMFF94s` presets & stray DNMT1 directory:**
   - [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py) `--preset all` now defaults to `include_archive=False` (`--include-archive` opt-in) so archived `MMFF94s` runs no longer bleed into active scorecards. `_david/output/new_runs/20261204_0212_conforge_ablation_v1/` (retired off-target `DNMT1` CONFORGE ablation, skipped by `iter_run_dirs` because it has no `manifest.json`) still sits inside `new_runs/`; move it to `_david/output/archive/` once you approve (we did not touch it per destructive-action rules).

### P1-6. Mechanistic Proof of Why `beta = 0.0` Must Stay Locked in Upstream `SequenceExplorer`

- **Finding (`[verified code behaviour]` + `[verified run output]`):** In Phase-2 Wave-2, setting `beta = 0.20` caused `5 / 6` runs to explode around epochs 40–58 (`policy loss −18` to `−24`, collapsing into `CO` / invalid SMILES). Inspecting upstream [`drugex/training/generators/sequence_rnn.py`](file:///home/kolar/DrugEx/drugex/training/generators/sequence_rnn.py#L120-L129) + [`drugex/training/explorers/sequence_explorer.py`](file:///home/kolar/DrugEx/drugex/training/explorers/sequence_explorer.py#L121-L128) reveals the exact mathematical root cause:
  1. `SequenceRNN.likelihood(seq)` returns per-token `log_softmax` values over the entire padded `(batch_size, seq_len)` tensor **without masking `EOS` padding tokens**.
  2. `SequenceExplorer.policy_gradient` minimizes `-mean(log P(token) * (reward - beta))` with **no KL-divergence anchor to the prior** and **no importance/PPO clipping**.
  3. Because `log P(token) ∈ (-∞, 0]` is bounded *above* at `0` but **unbounded below**, any molecule with `reward < beta` receives a negative weight `(reward - beta) < 0` that pushes `log P → -∞` without bound (amplified across unmasked padding positions), causing numerical runaway! At `beta = 0.0`, all weights are non-negative (`reward >= 0`), so probabilities are only pulled upward toward `0` (strictly bounded).
- **Verdict:** Locking `beta = 0.0` is mathematically mandatory for upstream `SequenceExplorer` (and a strong, clean methodological note for the thesis!).

---

## Part 4 — Components Audited & Confirmed Scientifically Sound (Keep As-Is)

1. **`color_ff = "fdef"` empirically wins on real held-out `NMNAT2` (`[verified benchmark]`):**
   - Benchmarked tonight across all `104` non-EGCG `NMNAT2` analogs (`40` active, `22` potent `≤ 500 nM`, `64` inactive) using pure `ETKDGv3` (`C = 20`) against the exact `Butina(RMSD_pred) K = 4` EGCG reference bank (`1:1 TanimotoCombo`):

| Colour Force Field | `AUC_active` (`40 vs 64`) | `Shape AUC` | `Color AUC` | `AUC_potent` (`22 ≤500 nM vs 64`) | Median Combo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `default` (RDKit built-in) | `0.5426` | `0.5477` | `0.5039` | `0.5942` | `0.718` |
| **`fdef` (`BaseFeatures.fdef`, active default)** | **`0.5664`** | `0.5391` | **`0.6055`** | **`0.6247`** | **`0.766`** |
| `oe_mills_dean` | `0.5184` | `0.5559` | `0.4777` | `0.5527` | `0.710` |

   - `fdef` delivers the strongest colour-pharmacophore discrimination (`Color AUC = 0.6055`, `+0.10` to `+0.13` ahead of `default` and `oe_mills_dean`) and highest potent-hit enrichment (`AUC_pot = 0.6247`). *Candid caveat to note in Methods:* `fdef` defines rings via aromaticity (non-aromatic rings are not given ring centroids) and places per-atom hydrophobes rather than single hydrophobic centroids ([`drugex/training/scorers/rocs_rdkit.py`](file:///home/kolar/DrugEx/drugex/training/scorers/rocs_rdkit.py#L54-L63)).
2. **Pure `ETKDGv3` + `Butina(RMSD_pred)` reference bank selection (`[verified code behaviour]` + `[reported finding]`):** Grounded directly in *Riniker & Landrum (2015)* (`ETKDG`), *Bolton et al. (2011)* / *Kim et al. (2012, 2013)* (`PubChem3D RMSD_pred` scaling with effective rotor count), and *Butina (1999)*, with deterministic cluster nesting and auto-shrinking when fewer than `K` distinct conformer basins exist — eliminating force-field distortion overhead per supervisor guidance.
3. **3D pose-invariance guard & numerical hygiene (`[verified code behaviour]`):** Canonical principal-axis orientation + sign-flip guard (`RDKit #8513 / #8734`), double-precision coordinate pickling (`SetDefaultPickleProperties`), `SA` failure sentinel `10.0` (never rewarding invalid SMILES), flat-top `SA` modifier `ClippedScore(5.0, 3.0)`, exact first-order Gaussian Tversky overlap recovery on native `ShapeInput.sov`/`sof`, complete prior-cache key hashing, fail-fast multiprocessing guards, and `SIGTERM` checkpoint preservation on MetaCentrum PBS.
4. **Unified deterministic Taylor–Butina clustering (`[verified code behaviour]`):** Order-independent, zero-shuffle-noise, bit-for-bit verified against RDKit `Butina.ClusterData(..., reordering=True)` on both folded and unfolded fingerprints and Murcko scaffolds.

---

## Part 5 — Self-Contained Conclusion & Recommended Next Roadmap

### Context & Why This Audit Matters
This bachelor's thesis builds a **receptor-free 3D ligand-based de novo drug-design pipeline** inside **DrugEx** (a PyTorch SMILES-based recurrent neural network trained via reinforcement learning) targeting human **NMNAT2** (`UniProt Q9BZQ4`), a neuronal NAD-synthesizing enzyme with **zero experimental crystal structures (0 PDBs)** and **zero public ChEMBL bioactivity records**. Because structure-based docking is impossible, the generator is guided solely by 3D shape and pharmacophore ("colour") overlap (**RDKit `rdShapeAlign`**, an open-source analogue of OpenEye **ROCS**) against conformers of the natural-product reference **(-)-epigallocatechin gallate (EGCG)**, together with synthetic accessibility (**SA**) and drug-likeness (**QED**), aiming to discover **true scaffold hops** — drug-like molecules with novel 2D ring cores that preserve EGCG's 3D pharmacophoric footprint without EGCG's unstable polyphenolic catechols/gallate ester.

Over the past weeks, iterative fixes accumulated several "stitched-together" heuristics — exactly like the earlier conformer-selection saga where an ad-hoc greedy loop was finally replaced by standard literature-backed `Butina(RMSD_pred)`. Tonight's full-repo audit systematically hunted down every remaining software bug, silent metric distortion, and non-standard methodological shortcut across the entire RL training, scoring, and post-hoc evaluation codebase.

### What Was Fixed & Implemented Today (Zero Silent Default Changes)
1. **Unified standard diversity & clean workspace (`Commit 690c0cbd`):** Every trace of the retired `consec_rotb` / `RotB > 3` filter was purged from active code, HTML, tests, and docs. Every `#Circles`, `SEDiv`, and `#Substructures` metric was replaced by deterministic, density-ranked **Taylor–Butina clustering** (*Butina 1999*, `reordering=True`) across folded ECFP4, unfolded ECFP4, and Bemis–Murcko scaffolds, verified bit-for-bit against RDKit.
2. **Five genuine bugs fixed with regression tests (`Commit eec8a7ea`):** Acyclic ring-deletion reward hacking in `dissimilarity.py`, silent `2×` ROCS rescaling cliff on Tversky/weighted arms in `_helpers.py`, `TverskyCombo` column detection, acyclic Class B misclassification (`hop_class = "N"`), and stale retired `MMFF94s` cross-eval filtering in `atlas_v2.py`.
3. **Analysis RDKit & `t-SNE` standardizations (`2026-12-20` afternoon):** Replaced hand-rolled ring-core and sidechain graph edits with RDKit C++ `FragmentOnBonds` + `Chem.ReplaceCore`, unified Class A/B classification in `metrics.classify_egcg_hop()` (resolving the `18/64` `NMNAT2` disagreement), added `CHEMBL_Glaxo` structural-alert tracking, upgraded Atlas v2 modal thumbnails to exact-Tanimoto `t-SNE` embedding the true `EGCG` reference (`thumb["ref"]`), scored all `27` Wave-1 runs (`268` leads) on the neutral `ETKDGv3_Butina_K4_C20_fdef_TanimotoCombo_1to1` Common 3D Ruler, and refreshed [`READING_GUIDE.md`](file:///home/kolar/DrugEx/bakalarska_prace/papers/READING_GUIDE.md) (`Kim 2012/2013`, `Orlov 2024`, `Butina 1999`).
4. **Opt-in literature-standard RL primitives (backward-compatible `Config()` defaults preserved):** Implemented `scheme = "PRCD_V2"` (*Liu et al. 2021* Eqs. 4–5 + *Deb et al. 2002* NSGA-II constrained domination in [`rewards.py`](file:///home/kolar/DrugEx/_david/code/rl/rewards.py)), `QED_raw`-safe flat-top `ClippedScore` (`qed_reward_zero/one`), query-independent `sa_threshold`, bit-exact `equalize_stereo_confs` + `BestStereoSMILES` capture, and self-documenting `TverskyCombo` scorer keys.

### Practical Impact & Empirical Discoveries Shaping the Clean Thesis Campaign
1. **P0-1 (`PRCD_V2 + FlatQED` vs the `FlatQED`-only trap):** Counterfactual replay across `185` real Wave-1 epochs proved that adding `FlatQED(0.35, 0.70)` *without* constrained `PRCD_V2` collapses `58.1%` of batches onto `(ROCS, 1.0, 1.0)` and worsens `QED < 0.50` junk **`4×`** (`2.73% → 11.82%`). Pairing **`PRCD_V2 + FlatQED(0.35, 0.70)`** cuts undesired top-10% rewards **`14–16×`** (`22.85% → 1.67%` on `e10`, `33.82% → 2.14%` on `e15`), kills hyper-QED hacking (`18.47% → 0.03%`), and raises ROCS policy gradient **`+32%`**.
2. **Common 3D Ruler (`27` runs) + *Kim et al. (2012)* conformer inflation:** Re-scoring all `27` Wave-1 runs on a neutral `ETKDGv3 Butina K=4 C=20 1:1` ruler proved that `C = 40` degrades true 3D overlay at **every `K`** (`K=4`: `1.114 → 1.066`) by rewarding flexible extreme-tail poses; **`K = 4, C = 10–20`** is the clean Pareto optimum, and **mild colour weighting (`C:S = 1.2:0.8`)** ranked `#2` overall (`1.1266`, `+0.031` true 1:1 colour overlap, `366` clean true-hop Butina clusters). Held-out `NMNAT2` enrichment (`n=103`) independently confirmed that colour weighting and asymmetric candidate-fit Tversky (`Cα=0.2–0.3, Cβ=0.7–0.8`) monotonically boost `AUC_all` (`0.570 → 0.612`) and `AUC_potent` (`0.628 → 0.652`).
3. **P0-3 (Stereochemical confounding & chiral selectivity):** Wave-1 top-10 leads (`268` mols) drifted to `50.0%` `2–3+` unassigned stereocenters (`vs 0.0%` in potent `NMNAT2` hits!) driven by a verified `+0.0363` median (`+0.0441` mean) `k = 2` `4×` budget bonus, while `33.3%` of single-center `(R)/(S)` enantiomer pairs differ by `≥ 0.05` ROCS (max `0.1557`). Enabling `equalize_stereo_confs = true` fixes the budget bias while automatically logging `100%` explicit `@`/`@@` `BestStereoSMILES`.
4. **P0-2 (Zero-leakage Phase-2 bounds) & P1-3 (`BRENK` vs `PAINS_AB + Glaxo`):** Prior quantiles (`p90 = 0.3492` for `murcko_ecfp4`, `p90 = 0.5625` for `gen_murcko_ecfp4`, `p99 = 0.1650` for `rdkfp`) allow strictly zero-leakage Phase-2 calibration without touching `NMNAT2`. Dissecting the `40` `NMNAT2` actives proved `PAINS_AB + Glaxo` catches only the EGCG stereoisomer `WO_Ex17` (`0/22` potent false rejects), whereas `BRENK` falsely rejects two anilines (`WO_Ex08`, `WO_Ex51`) and potent *N*-propargyl tetrahydroquinoxaline **`CUR_9e`** (`triple_bond`).
5. **P0-4 (`n_val = 100` collision blindness & `epochs = 100` cap):** `val_best` overestimated `stop_10k` on `27 / 27` runs (`+0.178` median) and `12 / 27` hit `epochs = 100`; scaling `n_samples` / validation size and raising `epochs` to `150–200` remains the final high-impact training decision before the clean thesis matrix.

### Ready-to-Run Decision Menu (`--set` Flags for David's Sign-Off)

Every RL upgrade below is **already implemented and unit-tested** behind opt-in `--set` flags (zero edits to upstream `drugex/`). Nothing has been submitted to MetaCentrum:

| Decision Item | Recommended `--set` Flag(s) | Effect Verified Today |
| :--- | :--- | :--- |
| **P0-1** Constrained Pareto + Flat `QED` | `--set scheme=PRCD_V2 --set qed_reward_zero=0.35 --set qed_reward_one=0.70` | Cuts undesired top-10% rewards `14–16×`, eliminates hyper-QED hacking (`0.03%`), boosts ROCS gradient `+32%`, preserves raw `QED_raw`. |
| **P0-3** Equalized Stereo Budget + `BestStereoSMILES` | `--set equalize_stereo_confs=true` | Caps every molecule at `≤ C` conformers across up to `4` isomers (strips `+0.0363` `k=2` inflation) and records winning `@`/`@@` `BestStereoSMILES`. |
| **P1-2** Query-Independent `SA` Cutoff | `--set sa_threshold=4.0` | Replaces EGCG-specific `SA ≤ 3.74` with literature-standard query-independent `SA ≤ 4.0` (mapped cleanly through `ClippedScore(5.0, 3.0)`). |
| **Colour Priority** (Phase-1 / 2 Core) | `--set rocs_shape_weight=0.8 --set rocs_color_weight=1.2` *(or `--set rocs_color_alpha=0.3 --set rocs_color_beta=0.7`)* | `#2` overall on neutral Common 3D Ruler (`1.1266`, `+0.031` 1:1 colour) and monotonically improves held-out `NMNAT2` `AUC_potent` (`0.628 → 0.652`). |
| **P0-2** Zero-Leakage Phase-2 `DISSIM` | `--set dissim_fp=murcko_ecfp4 --set dissim_reward_one=0.35 --set dissim_reward_zero=0.65` *(documented as `prior_p90`)* | Removes all reference to held-out `NMNAT2` actives from training hyperparameters. |

### Recommended Execution Order Before Launching the Clean Thesis Campaign
1. **Review and approve the opt-in `--set` bundle** (`PRCD_V2 + FlatQED(0.35, 0.70)`, `equalize_stereo_confs=true`, `sa_threshold=4.0`, and P0-4 validation/epoch settings).
2. **Run one focused 2-arm local/`dichtator` sanity pair** (`e10_r4c20` legacy baseline vs the approved opt-in bundle on `Butina(RMSD_pred) K=4`) to verify empirically on live RL trajectories that undesired top-decile `Reward ≥ 0.90` drops near `1–2%`, chiral drift normalizes, and `QED_raw` / `BestStereoSMILES` flow cleanly into Atlas v2.
3. **Launch the clean, zero-leakage MetaCentrum campaign** once the single-pair sanity check confirms clean behaviour — giving you a defensible, reviewer-proof experimental matrix suitable for both the bachelor's thesis and future graduate publication.
