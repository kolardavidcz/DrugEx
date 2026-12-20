> [!CAUTION]
> **AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.**
> This report was produced during an autonomous overnight repository audit (`2026-12-20`) and has not yet been reviewed or endorsed by David Kolář. Every claim is tagged by its epistemic basis (`[verified code behaviour]`, `[verified run output]`, `[verified benchmark]`, `[reported finding]`, or `[inference]`). No scientific hyperparameters, objective defaults, or upstream `drugex/` files were silently altered.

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
| **P0-1** | Uncapped `QED` + `PRCD` boundary hacking | **Needs Decision** | `[verified run output]` On Wave-1 baseline `20261219_0225_etk_e10_r4c20_s42`, **`2,207 / 9,519` (`23.2%`)** of top-decile `Reward >= 0.90` rows are **undesired**; **`80.7%`** of those are low-ROCS / hyper-QED corner hackers (e.g., `Reward = 0.9968` at `ROCS = 0.803 < 0.847, QED = 0.948`). |
| **P0-2** | Held-out `NMNAT2` data leakage in Phase-2 `DISSIM_DEFAULTS` | **Needs Decision** | `[verified code behaviour]` [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L33-L40) explicitly tuned 2D dissimilarity hinges `(0.35, 0.65)` / `(0.15, 0.45)` / `(0.55, 0.85)` to retain 95–97.5% of the held-out `40` `NMNAT2` actives, contradicting [`BASE_FACTS.md`](file:///home/kolar/DrugEx/_david/BASE_FACTS.md). |
| **P0-3** | Unassigned stereocenter amplification & hidden `4×` conformer inflation | **Needs Decision** | `[verified run output]` Papyrus RNN emits `0%` `@`/`@@` stereochemistry; `max_isomers = 4` ([`parallel.py`](file:///home/kolar/DrugEx/_david/code/rl/parallel.py#L197-L233)) grants 2-chiral-center molecules `80` conformers vs `20` for achiral (`0` centers drops `61.0% → 25.5%`; `2` centers rises `8.7% → 21.1%`), and flat output SMILES discards which stereoisomer matched EGCG. |
| **P0-4** | `SequenceExplorer` `n_val = 100` collision blindness + disabled `crover` | **Needs Decision** | `[verified run output]` Birthday-paradox collisions shrink `desired_ratio` with sample size (`etk_e05`: `unique=0.960, des=0.920` at `N=100` vs `unique=0.606, des=0.555` at `N=10,000`). `val_end` overestimates `stop_10k` on **`23/27`** Wave-1 runs (`+0.089` median, `+0.355` max); `val_best` overestimates on **`27/27`** (`+0.178` median); `12/27` hit `epochs=100`. |
| **P0-5** | Conflicting Class A / B definitions & 3 silently mixed `ECFP4` variants | **Needs Decision** | `[verified benchmark]` [`collapse.py`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L275-L280) and [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py#L465-L475) disagree on **`18 / 64`** `NMNAT2` inactives and `1 / 40` actives; folded binary, unfolded binary, and unfolded count `ECFP4` are mixed without uniform naming. |
| **P1-1..6** | 6 off-standard / stitched / scale-dependent heuristics | **Review & Tighten** | Tversky alignment-vs-scoring mismatch + `TanimotoCombo` header; reference-derived `SA <= 3.74`; `BRENK` rejecting `10%` of wet-lab `NMNAT2` actives; global linear `PCA` 2D thumbnail; scale-dependent `EDY`/`verdict()`/`series_score`; mechanistic confirmation of locking `beta = 0.0`. |
| **Sound** | Core 3D physics & infrastructure | **Keep As-Is** | Pure `ETKDGv3` + `Butina(RMSD_pred)`, **`color_ff = "fdef"`** (empirically verified winner on `NMNAT2`: `AUC_pot = 0.6247` vs `default 0.5942` and `oe_mills_dean 0.5527`), pose-invariance guard (`RDKit #8513/#8734`), float64 pickling, `SA` failure sentinel `10.0`, flat-top `SA` modifier, exact Gaussian Tversky recovery, `SIGTERM` checkpoint preservation. |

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
4. **Smoking-gun empirical proof (`[verified run output]`):** In `20261219_0225_etk_e10_r4c20_s42/rl_train_smiles.tsv` across all `100` epochs (`ROCS` desired threshold = `0.4237` scaled / `0.8474` on `[0, 2]`):
   - **`2,207 / 9,519` (`23.2%`)** of all molecules receiving top-decile `Reward >= 0.90` were **undesired** (`Desired == 0`)!
   - **`1,782 / 2,207` (`80.7%`)** of those top-reward undesired molecules were **low-ROCS (`< 0.8474`), hyper-QED (`>= 0.85`) corner hackers** — e.g., at Epoch 100, a molecule with `ROCS = 0.803` (failing the 3D threshold!) and `QED = 0.948` received **`Reward = 0.9968`**!

**Recommended decision options for David:**
- **Option A (Recommended — standard DrugEx v3 `ScoreModifier` design, zero edits to `drugex/`):** Add a flat-top modifier `ClippedScore(lower_x=0.35, upper_x=0.70)` (or `(0.40, 0.75)`) to `Property("QED")` in [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py#L80) — matching how `SA` already uses `ClippedScore(5.0, 3.0)` and how *Šícho et al. 2023* intended desirability saturation. Once `QED >= 0.70` saturates at `1.0`, chasing `QED = 0.95` gives **zero** Pareto advantage over a `QED = 0.72` molecule with much higher 3D ROCS!
- **Option B (Stronger — full DrugEx v2 constrained Pareto):** Implement a subclass of `RewardScheme` inside `_david/code/rl/` (keeping `drugex/` read-only!) that explicitly restores the *Liu et al. 2021* threshold split (all desired molecules strictly outrank all undesired molecules: undesired in `[0, 0.5)`, desired in `[0.5, 1.0]`), combined with Option A's flat-top `QED`.

---

### P0-2. Held-Out Wet-Lab `NMNAT2` Data Leakage in Phase-2 `DISSIM_DEFAULTS`

**Plain-language background:**
- In Phase-2 scaffold-hopping runs, a 4th RL objective (`Dissimilarity2DScorer`) penalizes 2D fingerprint similarity to EGCG using a descending ramp (`ClippedScore(lower_x=r_zero, upper_x=r_one)`): molecules with 2D similarity `<= r_one` get full reward `1.0`, while EGCG clones with similarity `>= r_zero` get `0.0`.
- Our curated wet-lab dataset ([`nmnat2_egcg_analogs_curated.tsv`](file:///home/kolar/DrugEx/_david/data/references/nmnat2_egcg_analogs_curated.tsv): `40` active `NMNAT2` modulators from *Tribble 2024*, *Cuřínová 2026*, and `WO2024170772A1`) is declared in [`BASE_FACTS.md`](file:///home/kolar/DrugEx/_david/BASE_FACTS.md) to be a **strictly held-out retrospective validation benchmark** — never used for training, reward design, or threshold tuning.

**The flaw (`[verified code behaviour]`):**
- In [`_david/code/rl/config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L33-L40), the default hinge bounds `DISSIM_DEFAULTS` (`murcko_ecfp4: (0.35, 0.65)`, `gen_murcko_ecfp4: (0.55, 0.85)`, `rdkfp: (0.15, 0.45)`) were explicitly calibrated to preserve `95–97.5%` of the `40` held-out wet-lab `NMNAT2` actives.
- Even though the numbers themselves are chemically reasonable, deriving training hyperparameters from a held-out biological validation set is **data leakage** and will draw immediate pushback at thesis defense (and in any graduate/journal manuscript).

**Recommended decision options for David:**
- **Option A (Recommended — reference-free / prior-anchored calibration):** Derive `(r_one, r_zero)` purely from the **unconditioned prior distribution** (e.g., `r_one = p95(prior_sim_to_ref)` or fixed literature-standard cutoffs such as `(0.30, 0.60)` for unfolded Murcko ECFP4, citing *Huber et al. 2026* / *Blaschke et al. 2020* without mentioning `NMNAT2` actives), and rewrite the comment/rationale cleanly before launching any Phase-2 runs.
- **Option B:** If you keep the exact numeric bounds, document transparently in Methods that any Phase-2 run using those bounds cannot claim zero-leakage validation on `NMNAT2` (or treat Phase-2 bounds as an explicit sensitivity sweep over e.g. `r_one ∈ {0.25, 0.35, 0.45}`).

---

### P0-3. Unassigned Stereocenter Amplification & Hidden 4× Conformer-Budget Inflation

**Plain-language background:**
- Many drug-like molecules contain chiral (`sp3`) tetrahedral stereocenters (`R`/`S`) or `E`/`Z` double bonds. In **SMILES** strings, explicit stereochemistry is written with `@`/`@@` and `/`/`\`.
- When a generative model outputs a **flat SMILES** (no `@`/`@@`) for a molecule with $k$ unassigned stereocenters, `ETKDGv3` must pick specific 3D stereoisomers to embed. Our [`parallel.py`](file:///home/kolar/DrugEx/_david/code/rl/parallel.py#L197-L233) calls RDKit's `EnumerateStereoisomers(..., maxIsomers=4)` (up to `4` diastereomers/enantiomers), embeds `C = 20` conformers *per isomer*, and takes the **maximum 3D ROCS score across all `isomers × C` conformers**.

**The flaw (`[verified code behaviour]` + `[verified run output]`):**
1. **Papyrus RNN emits `0%` stereochemistry:** On `20261219_0225_etk_e10_r4c20_s42`, **`0 / 4,772`** prior molecules and **`0 / 8,490`** stop-arm unique molecules contain any assigned `@`/`@@` stereocenter!
2. **Hidden `4×` max-pooling bonus rewards adding unassigned chiral centers:** Because `max_isomers = 4` embeds `20` conformers for an achiral molecule (`0` centers), `40` for `1` chiral center, and **`80` conformers** for `2+` chiral centers, the max-over-conformers ROCS scorer systematically rewards molecules with 1–2 unassigned stereocenters purely through extra conformational + stereoisomeric sampling draws (extreme-value bias)!
3. **Empirical shift verified on Wave-1 baseline (`20261219_0225_etk_e10_r4c20_s42`, `[verified run output]`):**

| Unassigned Stereocenters | Prior Share | Stop Share | Prior ROCS med | Stop ROCS med (`p90`) | Effective Conformer Draws (`C=20`) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `0` (achiral) | **61.0%** | **25.5%** | 0.725 | 0.801 | `20` |
| `1` | **22.5%** | **45.6%** | 0.749 | 0.913 | `40` (`2×`) |
| `2` | **8.7%** | **21.1%** | 0.752 | **0.952 (`1.104`)** | `80` (`4×`) |
| `3+` | **7.8%** | **7.8%** | 0.723 | 0.913 | `80` (capped; higher `SA`) |

4. **Two scientific consequences:** (a) Part of the apparent `K × C` and RL ROCS gain is confounded by the policy drifting from `61%` achiral molecules to `74.5%` unassigned-chiral molecules (`+2.4×` average conformer budget + stereoisomer cherry-picking); and (b) **the winning stereoisomer is discarded!** Only the flat SMILES is written to the TSV, so a medicinal chemist picking a lead does not know *which* enantiomer/diastereomer produced the reported 3D ROCS alignment to EGCG! (Notably, for enantiomeric pairs of a single stereocenter, `rdShapeAlign` is rotation-only — not reflection-invariant — so `(R)` and `(S)` genuinely score differently against chiral `(-)-EGCG`.)

**Recommended decision options for David:**
- **Option A (Recommended — fixed total conformer budget + log winning stereo SMILES):** Split the fixed total conformer budget `C` **evenly across enumerated isomers** (`per_isomer = max(1, C // n_isomers)`, e.g., `20` for 1 isomer, `10` each for 2 isomers, `5` each for 4 isomers) so every molecule receives at most `C` conformer evaluations regardless of chiral center count — AND record the winning **isomeric SMILES** (e.g., `BestStereoSMILES`) alongside flat `SMILES` in arm TSVs (and optionally cap `n_unassigned_chiral <= 2` in post-RL MedChem triage).
- **Option B (Cheapest / strict):** Keep `max_isomers = 1` during fast RL training (acknowledging flat-SMILES stereochemical uncertainty as a limitation of the Papyrus SMILES vocabulary) and enumerate all stereoisomers cleanly in post-RL Stage-2/3 3D re-scoring (`cross_eval`) with explicit isomeric SDF export.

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

**Recommended decision for David:**
- Pick **one canonical Class A / B rule** and put it in a single shared helper in [`metrics.py`](file:///home/kolar/DrugEx/_david/code/analysis/metrics.py) called by both `collapse.py` and `scorecard.py`! The cleaner, more defensible choice is `collapse.py`'s **scaffold-only unfolded count Murcko / Generic Murcko rule** (with explicit `hop_class = "N"` for acyclic molecules), because `scorecard.py`'s `MACCS < 0.50` mixes whole-molecule functional-group bits (hydroxyls/ethers) into what should be a scaffold-hop test.
- Explicitly label every fingerprint table/column in thesis prose and plots as `ECFP4-2048b` (folded binary), `ECFP4-unf-bin` (unfolded binary), or `ECFP4-unf-cnt` (unfolded count).

---

## Part 3 — P1 Off-Standard, Stitched, or Scale-Dependent Heuristics

### P1-1. `TverskyCombo` & Weighted `C:S`: Alignment-vs-Scoring Mismatch + Misleading TSV Header

- **Plain-language background:** `rdShapeAlign.AlignMol` optimizes a rigid-body 3D overlay by maximizing a weighted sum of Gaussian shape overlap (`opt_param`) and pharmacophore colour overlap (`1 - opt_param`), where `opt_param = 0.5` weights shape and colour equally (`1:1`). **Tversky similarity** generalizes Tanimoto with asymmetric weights $\alpha$ (uncovered reference features) and $\beta$ (uncovered candidate features): $T_{\alpha,\beta} = O_{rq} / (O_{rq} + \alpha(O_{rr} - O_{rq}) + \beta(O_{qq} - O_{rq}))$.
- **Finding (`[verified code behaviour]`):**
  1. In [`rocs.py`](file:///home/kolar/DrugEx/_david/code/rl/rocs.py#L150-L185), `rdShapeAlign.AlignMol` always optimizes rigid-body alignment using symmetric `Tanimoto` weights controlled by `alignment_shape_weight` (which stays `0.5` unless explicitly overridden!), and then **rescores** the resulting fixed pose using `(rocs_shape_weight, rocs_color_weight, rocs_color_alpha, rocs_color_beta)`. Thus, `C:S = 1.4:0.6` or `Cα = 0.2, Cβ = 0.8` changes *which conformer/pose wins* and *how strongly RL rewards it*, but does **not** re-optimize the 6-DOF rigid alignment directly under the Tversky objective (a known `rdShapeAlign` C++ API limitation).
  2. In [`objectives.py`](file:///home/kolar/DrugEx/_david/code/rl/objectives.py#L60), the scorer key is hard-coded as `TanimotoCombo` even when `TverskyCombo` or non-1:1 `C:S` weights are active! (We already fixed downstream scale reconstruction in Bug 2/3, and `ShapeTversky`/`ColorTversky`/`TanimotoCombo_1to1` columns are logged cleanly, but the main header name is still misleading.)
- **Recommendation:** Document the post-alignment Tversky rescoring caveat explicitly in Methods, and emit `TverskyCombo` (or `WeightedCombo`) in `objectives.py:60` for future runs (keeping backward compatibility in `_helpers.py`!).

### P1-2. Reference-Derived `SA` Threshold (`threshold_from_reference = ("SA",)`) Fails to Generalize

- **Finding (`[verified code behaviour]`):** [`config.py`](file:///home/kolar/DrugEx/_david/code/rl/config.py#L91) sets the RL `SA` desirability threshold equal to EGCG's own synthetic accessibility (`SA = 3.74`), which happens to pass `40 / 40` (`100%`) of wet-lab `NMNAT2` actives. However, setting the `SA` threshold from the query molecule does **not** generalize: for a simple benzene/fragment query (`SA = 1.2`) it would become impossibly strict, while for a complex macrocyclic natural product (`SA = 6.5`) it would permit unsynthesizable junk!
- **Recommendation:** Switch to a **query-independent literature-standard fixed cutoff** (`SA <= 4.0` or `SA <= 3.5`, *Ertl & Schuffenhauer 2009*, *J. Cheminform.* 1:8; *HEDGEHOG*, *Ryabchenko et al. 2026*) for future runs, keeping the flat-top `ClippedScore(5.0, 3.0)` modifier.

### P1-3. `BRENK` Over-Filters Real Wet-Lab `NMNAT2` Actives (`10.0%` False Rejects)

- **Plain-language background:** Medicinal chemistry structural-alert catalogs scan SMILES for SMARTS substructures linked to assay interference or reactivity: **PAINS A+B** (*Baell & Holloway 2010*; *Baell & Nissink 2018*, DOI `10.1021/acschembio.7b00903`) flags frequent-hitting pan-assay interference scaffolds; **Glaxo** flags reactive/unstable functional groups; **BRENK** (*Brenk et al. 2008*) is a broad 105-pattern virtual-screening filter that flags many benign approved-drug and lead motifs (e.g., Michael acceptors, certain hydrazones, imines, heterocycles, aliphatic chains).
- **Finding (`[verified benchmark]`):** On the `40` real wet-lab `NMNAT2` actives (`22` potent `≤ 500 nM`):
  - **`BRENK` rejects `4 / 40` (`10.0%`)** of real wet-lab actives, including **`1 / 22` potent (`≤ 500 nM`)** hits!
  - **`PAINS_A+B` rejects only `1 / 40` (`2.5%`, `0 / 22` potent)** and **`Glaxo` rejects only `1 / 40` (`2.5%`, `0 / 22` potent)**.
  - This directly echoes *Baell & Nissink (2018)* and *HEDGEHOG (Ryabchenko et al. 2026)*: broad SMARTS catalogs like `BRENK` should be used as **soft triage flags / medicinal-chemist warnings**, whereas `PAINS_A+B` + `Glaxo` (and `NIBR` when available) make a far better hard Gate-1 filter.
- **Recommendation:** Consider moving `BRENK` from a hard Gate-1 exclusion in `collapse.py` to an explicit warning pill / Tier-2 triage column (keeping `PAINS_A+B` + `Glaxo` as the hard structural-alert gate), so valid `NMNAT2`-like chemotypes are not silently dropped from `best_clean`.

### P1-4. Global Linear `PCA` Chemical-Space Thumbnail vs Nonlinear Projection Benchmarks

- **Plain-language background:** [`diversity.py`](file:///home/kolar/DrugEx/_david/code/analysis/diversity.py#L291-L335) projects `2048`-bit ECFP4 fingerprints onto 2D using truncated **PCA** (Principal Component Analysis, a global linear projection via SVD) for each run's modal chemical-space thumbnail.
- **Finding (`[reported finding]` + `[verified code behaviour]`):** In the large-scale chemical-space projection benchmark *Orlov et al. (2024)* (*Mol. Inform.* 43:e202400265, DOI `10.1002/minf.202400265` — `From_High_Dimensions_to_Human_Insight_Exploring.md` in `bakalarska_prace/papers/full_text_md/`), global linear `PCA` systematically collapses local chemical-series neighborhoods on sparse binary fingerprints; nonlinear methods (**t-SNE**, **UMAP**, or **GTM** — Generative Topographic Mapping, which also supports out-of-sample projection onto a fixed prior map) — and newer topology-preserving projections like **PAC** (*Surendran et al. 2026*, *Chem. Sci.*, DOI `10.1039/d6sc03716j`) — preserve both local series structure and global layout far better.
- **Recommendation:** Keep fast `PCA` only as an internal diagnostic thumbnail if speed matters, and use **UMAP** (fitted on the shared prior + projected per run, or pooled joint UMAP / GTM / t-SNE with fixed seed and explicitly documented perplexity/neighbors) for all **thesis figures** comparing chemical-space exploration!

### P1-5. Ad-Hoc / Sample-Size-Dependent Analysis Heuristics & Repo Hygiene

1. **Sample-size dependence of `verdict()`, `desired_ratio`, and `EDY` (`[verified code behaviour]` + `[verified run output]` + `[reported finding]`):**
   - As proved in P0-4 and *Özçelik & Grisoni (2025)* (`DOI 10.1186/s13321-025-01108-y`), `unique_ratio` and `desired_ratio = unique_desired / N` shrink monotonically with `N`. Fixed thresholds in [`collapse.py:verdict()`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L1044) (`unique < 0.35 collapsed`, `< 0.70 concentrated`) therefore judge `N = 10,000` runs strictly harsher than legacy `N = 5,000` runs.
   - Similarly, `effective_desired_yield = desired_ratio * effective_scaffolds / N` mixes *all* valid scaffolds (including undesired molecules!) and shrinks automatically when `N` doubles (`5,000 → 10,000`), even for the exact same policy!
   - **Recommendation:** Whenever comparing runs across different `n_final` sizes, either compute `unique@5k` / `desired@5k` / `butina@5k` on a fixed standardized prefix (`N = 5,000` or `N = 10,000`), or lock `n_final = 10,000` across the entire thesis campaign and retire `EDY` from primary thesis tables (keep `#Butina Desired` + `#CleanHop Butina` + `ROCS median` + `Gate-1 Clean %`).
2. **Ad-hoc `series_score` & `WETLAB_NEAR_MOL_SIM = 0.36`:**
   - [`collapse.py:689`](file:///home/kolar/DrugEx/_david/code/analysis/collapse.py#L689) ranks top scaffolds via `best_rocs * (1 + 0.15 * log1p(n_hits))` — an undocumented heuristic weight (`0.15`). For thesis reporting, rank scaffolds transparently by **Pareto front of `(best_rocs, n_hits)`** or simply sort by `best_rocs` with a clear `n_hits >= 3` series filter!
   - `WETLAB_NEAR_MOL_SIM = 0.36` (`collapse.py:95`) was calibrated as `prior p99` on an older run; document its exact calibration or report continuous `NN_Tc` distribution (`p90` / `max` + enrichment above random prior at fixed cutoffs `Tc >= 0.35, 0.40, 0.50`).
3. **Retired `MMFF94s` presets & stray DNMT1 directory:**
   - [`scorecard.py`](file:///home/kolar/DrugEx/_david/code/analysis/scorecard.py) still contains legacy CLI presets pointing to archived `MMFF94s` run directories, and `_david/output/new_runs/20261204_0212_conforge_ablation_v1/` (retired off-target `DNMT1` CONFORGE ablation, skipped by `iter_run_dirs` because it has no `manifest.json`) still sits inside `new_runs/`. Move it to `_david/output/archive/` once you approve (we did not touch it tonight per destructive-action rules).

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

### What Was Fixed Tonight (Zero Scientific-Default Changes)
1. **Unified standard diversity & clean workspace (`Commit 690c0cbd`):** Every trace of the retired `consec_rotb` / `RotB > 3` filter was purged from active code, HTML, tests, and docs. Every `#Circles`, `SEDiv`, and `#Substructures` metric was replaced by deterministic, density-ranked **Taylor–Butina clustering** (*Butina 1999*, `reordering=True`) across folded ECFP4, unfolded ECFP4, and Bemis–Murcko scaffolds, verified bit-for-bit against RDKit. All `27` Wave-1 pure-`ETKDGv3` runs were re-profiled and [`collapse_tree_atlas.html`](file:///home/kolar/DrugEx/_david/results/run_audit/collapse_tree_atlas.html) was rebuilt cleanly (`node --check` passed).
2. **Five genuine bugs fixed with regression tests (`Commit eec8a7ea`):**
   - Ring-deleted acyclic molecules (`"C"`, `"CCCCCC"`) can no longer hack Phase-2 Murcko dissimilarity for maximum reward `1.0` (they now score failure `1.0 → desirability 0.0`), and missing/invalid SMILES no longer write `0.0` into diagnostic TSVs.
   - Post-hoc ROCS `[0, 2]` rescaling now uses exact `ShapeTversky`/`ColorTversky` and `(rocs_shape_weight, rocs_color_weight)` instead of unweighted Tanimoto sums, eliminating a silent `2×` score-halving cliff on asymmetric Tversky/weighted runs.
   - `TverskyCombo` columns are now detected everywhere (`_helpers.py`, `diversity.py`, `collapse.py`).
   - Acyclic molecules (`rings == 0`) are now classified as `hop_class = "N"` (Acyclic) instead of being counted as Class B "True Scaffold Hops".
   - Atlas v2 now filters `cross_eval_3d*.tsv` strictly by the active `ETKDGv3_Butina_K4_C20_fdef_TanimotoCombo_1to1` ruler so retired `MMFF94s` scores can never bleed into current runs.

### Practical Impact & The 5 Decisions That Separate a Good Bachelor's Thesis from a Publication-Grade Pipeline
The overnight audit uncovered **five P0 structural flaws** that directly distort RL training and scientific claims if left unaddressed:

1. **P0-1 (Biggest training fix — high impact, 1-line surgical fix):** Because `QED` has no flat-top `ScoreModifier` while upstream `PRCD` gives infinite crowding distance to Front-0 extremes without checking `thresholds`, **`23.2%` of top-decile RL rewards (`Reward >= 0.90`) are wasted on undesired molecules** — `80.7%` of them chasing extreme `QED >= 0.85` while failing the 3D ROCS threshold! Putting a flat-top `ClippedScore(0.35, 0.70)` (or `(0.40, 0.75)`) on `QED` — matching our existing `SA` flat-top modifier and *Šícho et al. (2023)* — will immediately refocus RL gradient onto genuine 3D ROCS optimization.
2. **P0-2 (Zero-leakage academic integrity):** Phase-2 `DISSIM_DEFAULTS` in `config.py` were explicitly tuned against the `40` held-out `NMNAT2` actives. Replacing them with prior-calibrated or literature-fixed bounds before launching Phase-2 restores strict separation between training and retrospective biological validation.
3. **P0-3 (Eliminating silent stereochemical confounding):** Because the Papyrus RNN outputs `0%` stereochemistry while `max_isomers = 4` embeds `20` conformers per isomer, molecules with 2 unassigned chiral centers silently receive **`4×` more conformer draws (`80` vs `20`)**, driving the population from `61.0%` achiral in the prior down to `25.5%` at stop — while throwing away *which* stereoisomer actually aligned to EGCG. Dividing the fixed conformer budget `C` across isomers (`max(1, C // n_isomers)`) and logging `BestStereoSMILES` solves both issues cleanly.
4. **P0-4 (Fixing early-stopping blindness & epoch starvation):** `SequenceExplorer`'s `n_val = 100` validation probe suffers severe birthday-paradox sample-size blindness: `val_best` overestimated true `10,000`-molecule `desired_ratio` on **`27 / 27` Wave-1 runs** (median `+0.178`, up to `+0.395` on `etk_e05`), while `12 / 27` runs hit `epochs = 100` still climbing. Computing early-stopping validation on a larger draw (`n_samples = 2,000–5,000` or directly on the `1,000`-molecule epoch batch inside `_david/code/rl/`) and raising `epochs` to `150–200` fixes both checkpoint selection and convergence.
5. **P0-5 (Single source of truth for scaffold-hop metrics):** Unifying Class A / B classification into one shared `metrics.py` helper (removing the `18/64` discrepancy between `collapse.py` and `scorecard.py`) and explicitly labeling `ECFP4-2048b` vs `ECFP4-unf-bin` vs `ECFP4-unf-cnt` eliminates ambiguity across tables and thesis text.

### Recommended Execution Order Before Launching the Clean Wave-1 Re-Run
1. **Approve the P0 bundle** (at minimum: **P0-1** flat-top `QED`, **P0-3** equalized conformer budget + `BestStereoSMILES`, **P0-4** larger validation batch / `epochs = 150–200`, **P0-5** unified Class A/B helper, and **P1-2** fixed `SA <= 4.0` threshold; plus **P0-2** before Phase-2).
2. **Run a 1-day focused local/dichtator sanity pair** comparing old Wave-1 baseline (`etk_e10_r4c20_s42`) vs the fixed P0 bundle (`Butina(RMSD_pred) K=4`, flat-top `QED`, equalized stereo budget, fixed `SA <= 4.0`) to confirm empirically that undesired top-decile `Reward >= 0.90` drops near `0%` and achiral/chiral balance normalizes.
3. **Launch the clean, thesis-grade MetaCentrum campaign** once the single-pair sanity check confirms clean behaviour — giving you a rock-solid, zero-leakage, reviewer-proof experimental matrix suitable for both the bachelor's thesis and future graduate publication.
