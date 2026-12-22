> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> Synthesized from live empirical measurements across all 9 active pure-`ETKDGv3` + `Butina(RMSD_pred)` runs, 2 unconditioned prior baselines, and 3 matched legacy-era runs ([diversity_technologies_comparison.tsv](diversity_technologies_comparison.tsv)) alongside primary peer-reviewed literature (`Butina 1999`, `Polykovskiy et al. 2020`, `Thomas et al. 2021/2024`, `Xie et al. 2023`, `Renz et al. 2024`, `Orlov et al. 2024`, `Özçelik & Grisoni 2025`, `Rossen et al. 2025`, and `Fil, Šícho, & Svozil 2026`).

# Chemical Diversity Measurement Technologies for De Novo Molecular Generation — Pedagogical Guide & Live `#Circles` ↔ `Taylor–Butina` Calibration

---

## 1. Executive Decision Matrix (At a Glance)

When comparing reinforcement-learning (RL) checkpoints in de novo drug design, **"how diverse are the generated hits?"** is not one question — it is at least **four distinct questions**: (1) how many *chemically distinct regions* of space did the policy populate (absolute coverage/yield), (2) how *evenly* are samples spread across those regions (concentration vs. dominance by one core), (3) how many distinct *ring frameworks / scaffold topologies* were discovered, and (4) how *far* did the policy move from the prior without collapsing? No single scalar answers all four.

| Metric Family | Primary Citation | What It Measures | Key Strengths | Fatal Failure Modes | Role in This Thesis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Pairwise Average (`IntDiv1` / `IntDiv2`, `ScaffDiv`)** | Polykovskiy et al. (2020, *MOSES*) | Mean pairwise Tanimoto distance $1 - \frac{1}{|S|^2}\sum_{x,y}\text{Tc}(x,y)$ | Fast, bounded in $[0,1]$, widely known | **Saturates** near `0.80–0.85` on 4 collapsed clusters; non-monotonic (can *drop* when a new mode is added); size-biased (`GDB13 > GDB17`); $r = 0.01$ vs. real diverse hits (`Renz 2024`) | **Retired** (negative control only; never rank runs by `IntDiv`) |
| **2. Distribution & Ratio (`FCD`, `SNN`, `Uniqueness`)** | Preuer et al. (2018); Polykovskiy et al. (2020); Özçelik & Grisoni (2025) | Distance between latent/fingerprint distributions or fraction of unique strings | Good for checking whether an unconditioned prior learned chemistry | **Size Trap** (`/N` ratios decay mechanically with sample size $N$); `FCD` penalizes intentional shift away from PAINS & is blind to `E/Z` stereo; `SNN` rewards precision even when recall collapses (`AnCov 0.45 → 0.08`) | `Uniqueness` & `top10_share` used only as collapse diagnostics; never primary diversity |
| **3. Sphere Exclusion (`#Circles`, `SEDiv@1k`)** | Xie et al. (2023, *ICLR*); Thomas et al. (2021/2024, *MolScore*); Renz et al. (2024) | Maximum packing of non-overlapping Tanimoto spheres of radius $t$ (`#Circles`) or fraction per 1k draw (`SEDiv@1k`) | Directly counts distinct explored regions; satisfies monotonicity (adding a new region never lowers `#Circles`); `SEDiv@1k` decouples sample-size $N$ | **Order-dependent** (random input shuffle shifts counts by `±1–25`); **greedy shadowing trap** if run before quality filters; `SEDiv@1k` inverts winners by ranking low-yield untrained priors #1 | **Calibration bridge** (`#Circles`) & fixed-1k spread diagnostic (`SEDiv@1k` / `Butina@1k`) |
| **4. Density-First Clustering (`Taylor–Butina`, `reordering=True`)** | Butina (1999, *JCICS*); RDKit `ClusterData` | Deterministic partition into Tanimoto-radius clusters anchored at the densest remaining centroids | **100% deterministic (`SD = 0`)**; supervisor/industry standard in RDKit; gives *both* total regions (`#Butina`), populated series (`≥2` members), and mode-dominance (`top1_share`); tracks `#Circles` at $\rho = 0.983\text{–}0.996$ | Count grows with sample size $N$ (must compare at fixed `n_final`, e.g. `10,000`, or pair with `Butina@1k` when comparing `5k` vs. `10k` archives) | **Primary diversity backbone** (`folded@0.40`, `unfolded@0.30`, `scaffold@0.40`) |
| **5. Scaffold Frameworks (`MURCKO`, `CSK`, `SED`, `RS`, `ASER`)** | Bemis & Murcko (1996); **Fil, Šícho, & Svozil (2026, *J. Cheminform.*)** | Exact ring-system diversity (`MURCKO`) and heteroatom/bond-agnostic topology (`CSK`); ratio `SED = #scaf / N` | Directly measures **scaffold hopping** (ignoring side-chain noise); `CSK` strips heteroatom swaps; backed by empirical quartile interpretation thresholds (`Fil 2026 Table 1`) | `SED` is a `/N` ratio (inflated when `N_desired` is small, e.g., untrained prior!) and drops mechanically as `N` grows (`Fil 2026` recommends fixed `N` — ideally large subsets) | **Primary scaffold-level suite** (`#Murcko`, `#CSK`, `SED_CSK`, `Scaffold-Butina@0.40`) |
| **6. Information Entropy & 2D Projection (`exp(H)`, `SSE_10`, exact-Tanimoto `t-SNE`)** | Hill (1973); Rossen et al. (2025, *RuSH*); Orlov et al. (2024, *J. Cheminform.*) | Effective number of equally abundant scaffolds $\exp(H)$, top-10 concentration `SSE_10`, and neighborhood-preserving 2D chemical-space map | `exp(H)` smoothly penalizes uneven dominance (100 scaffolds where 1 holds 90% of hits gives `exp(H) ≈ 1.8`, not `100`!); exact-Tanimoto `t-SNE` visually exposes mode collapse vs. prior | `exp(H)` treats two nearly identical scaffolds (differing by 1 N→C swap) as totally unrelated; `t-SNE` preserves local neighborhoods, not global distances | **Complementary concentration & visual diagnostics** (`exp(H)` + Atlas `t-SNE` thumbnail) |

---

## 2. Pedagogical Deep Dive: How Each Technology Actually Works

### 2.1 Why Pairwise Internal Diversity (`IntDiv1`) Fails Silently
`IntDiv1` computes the average Tanimoto distance across all pairs of molecules in a generated set $S$:

$$\text{IntDiv}_1(S) = 1 - \frac{1}{|S|^2} \sum_{x \in S} \sum_{y \in S} \text{Tc}(x, y)$$

Intuitively, `IntDiv1` behaves like taking the average distance between people standing in a city. Suppose an RL policy collapses completely onto **four** tight chemical series that happen to sit far apart from each other. Because 75% of all molecule pairs come from *different* clusters (where $\text{Tc} \approx 0.15$), `IntDiv1` prints a glowing **`~0.75–0.84`** — virtually indistinguishable from a healthy run covering 400 series! Worse, if the generator later discovers a *fifth* series sitting partway between two existing clusters, the average pairwise distance actually **decreases** (violating monotonicity). In `Thomas et al. (2024, MolScore Fig. 12)`, `IntDiv1` stayed flat at `0.83` while true sphere-exclusion diversity (`SEDiv@1k`) collapsed from `0.86 → 0.27`, and `Renz et al. (2024, SI Fig. S1)` found a correlation of **$r = 0.01$** between `IntDiv` and real diverse hits on GSK3β.

### 2.2 Distribution & Ratio Metrics (`FCD`, `SNN`, `Uniqueness`) and the "Size Trap"
- **Fréchet ChemNet Distance (`FCD`)** compares the mean and covariance of neural activations of generated molecules against a reference library (e.g., Papyrus/ChEMBL). It works for pretraining sanity checks, **not** for goal-directed RL: shifting away from PAINS or toward a rare 3D pharmacophore *increases* `FCD` by definition, and `Özçelik & Grisoni (2025)` proved `FCD` hides `>10×` molecule repetition ("Count Trap").
- **Ratio metrics (`/N` such as `Uniqueness = #unique / N` or `SED = #scaffolds / N`)** suffer from the **Size Trap**: as you sample more molecules $N$, you inevitably revisit molecules and scaffolds you already saw, so every `/N` ratio decays mechanically with $N$. Comparing a `5,000`-molecule archived arm against a `10,000`-molecule new arm using raw `/N` ratios is apples-to-oranges unless you hold $N$ fixed (which is why our benchmark below reports `SEDiv@1k` and `Butina@1k` at fixed $k = 1,000$ alongside full-arm counts).

### 2.3 Sphere Exclusion (`#Circles` and `SEDiv@1k`): Counting Explored Regions
Introduced by **Xie et al. (2023, ICLR)** and championed by **Renz et al. (2024)**, `#Circles` asks a geometric packing question: *What is the largest subset $C \subseteq S$ of molecules such that no two selected molecules lie closer than Tanimoto distance $t$?*

$$\#\text{Circles}(S; t) = |C|, \qquad \forall x \neq y \in C:\; 1 - \text{Tc}(x, y) > t \iff \text{Tc}(x, y) < 1 - t$$

- **How it works algorithmically:** Shuffle (or iterate through) molecules one by one. Accept the first molecule as Circle #1. For every subsequent molecule, compute its Tanimoto similarity to all existing circle centers; if its maximum similarity is `< 1 - t`, open a new circle around it, otherwise discard it as "already covered."
- **Why `#Circles` was a huge leap over `IntDiv1`:** Adding a genuinely new chemotype can *never* lower `#Circles` (monotonicity), and generating 5,000 near-duplicate analogs of one scaffold still counts as **1 circle**.
- **Two practical weaknesses of `#Circles`:**
  1. **Order sensitivity (stochastic jitter):** Because `#Circles` is a greedy one-pass algorithm, the first molecule encountered in a region claims the center — even if it sits on the fringe of a dense cluster, splitting one natural chemical series into two partial circles or letting one molecule swallow two neighbors. Across just 3 random shuffles on your 9 new runs below, `#Circles` fluctuates by **`±1.0` to `±25.2`** circles!
  2. **The `SEDiv@1k` Inversion Trap:** **Thomas et al. (2021, *MolScore*)** normalized sphere exclusion to fixed draws of $k = 1,000$ molecules (`Tc = 0.35`, i.e., $t = 0.65$) divided by $k$, giving a `[0, 1]` score `SEDiv@1k`. That cleanly separates **intrinsic spread per 1,000 hits** from sample-size $N$ — **but** if applied to *filtered desired hits* without considering yield ($N_{\text{desired}}$), it **inverts the leaderboard**, ranking an untrained prior (`580` desired hits, `SEDiv@1k = 0.782`) nearly **3× higher** than a strong RL policy (`6,709` desired hits, `SEDiv@1k = 0.297`)!

### 2.4 Density-First `Taylor–Butina` Clustering (`reordering=True`): Deterministic Standard
Introduced by **Butina (1999, *JCICS*)** and built directly into RDKit (`rdkit.ML.Cluster.Butina.ClusterData(..., reordering=True)`), Taylor–Butina solves `#Circles`'s order-sensitivity problem by flipping the selection rule from **"first come, first served"** to **"densest neighborhood first"**:

1. Build the exact Tanimoto neighbor graph: link every pair of molecules with $\text{Tc}(x, y) \ge \tau$ (distance $\le 1 - \tau$).
2. Pick the molecule with the **largest number of unassigned neighbors** as Centroid #1; assign it and all its neighbors to Cluster #1, and remove them from the graph.
3. **Re-count remaining neighbor degrees (`reordering=True`)** and repeat until only singletons (degree 0) remain, each becoming its own size-1 cluster.

- **What we gain over `#Circles`:**
  - **Zero seed randomness (`SD = 0`):** Every scientist running on the same arm gets the exact same integer cluster count.
  - **Richer structural anatomy:** Instead of a single opaque count, Taylor–Butina partitions the entire pool into **populated chemical series** (`size >= 2`, `butina_series`) vs. **isolated singletons**, and exposes **`top1_share`** — the exact fraction of all desired hits trapped inside the single largest cluster (instant mode-collapse detector: at `ε = 0.05`, `top1_share = 43%–51%`, whereas at `ε = 0.10`, it drops to `9%–15%`!).
  - **Multi-resolution lens in our pipeline:**
    - `butina_fld_040` (`2048-bit ECFP4, Tc >= 0.40`): exact radius dual ($d = 0.60$) of `#Circles_fld@0.60`.
    - `butina_unf_030` (`unfolded ECFP4, Tc >= 0.30`): collision-free check eliminating 2048-bit hash collisions on large libraries; exact radius dual ($d = 0.70$) of `#Circles_unf@0.70`.
    - `scaffold_butina_040` (`Bemis–Murcko scaffolds only, Tc >= 0.40`): strips all side chains first so decoration swaps cannot inflate the cluster count!

### 2.5 Scaffold-Based Metrics (`Fil, Šícho, & Svozil 2026`, *J. Cheminform.*)
Your supervisor's group at UCT Prague & Leiden published a dedicated benchmark framework (*"Scaffold-based evaluation metrics for fair comparison of molecular generators"*, *J. Cheminform.* 2026, 18:84) introducing two scaffold granularities and three evaluation metrics:

1. **Two scaffold granularities:**
   - **`MURCKO` (RDKit Bemis–Murcko scaffold):** Ring systems + linkers connecting them, preserving heteroatoms, bond orders, and exocyclic double-bonded atoms (`=O`, `=N`).
   - **`CSK` (Cyclic Skeleton / Generic Murcko):** Converts every atom in `MURCKO` to carbon and every bond to a single bond — isolating **pure ring-graph topology**. Swapping an `O` for an `NH` or flipping a benzene to a pyridine changes `MURCKO` but keeps the *same* `CSK`.
2. **Three metrics (`Eqs. 1–3`):**
   - **SEt scaffold Diversity (`SED`):** $\text{SED} = \frac{|\text{Unique Scaffolds in OS}|}{|\text{OS}|} \in [0, 1]$ — measures exploration vs. exploitation (high `SED` = broad exploration; low `SED` = deep exploitation of fewer cores).
   - **Scaffold Recovery Score (`RS`)** and **Absolute SEt scaffold Recall (`ASER`)**: measure recovery of held-out known active scaffolds from a Recall Set (`RS = |Unique Active Scaffolds in OS| / |Unique Active Scaffolds in RS|`; `ASER = |Active Scaffolds in OS| / |OS|`). Because `NMNAT2` has zero ChEMBL records (only a small `~105`-compound Brancale series with `20/22` potent leads in one THQ family), `SED` applies directly during RL evaluation, while `RS`/`ASER` motivate our separate held-out retrospective NMNAT2 triage (`bioactivity_eval.py`).
3. **Practical guidance from `Fil et al. (2026)`:**
   - **Empirical interpretation thresholds (`Table 1`):** Differences in `SED_CSK` of $\Delta \le 0.045$ are trivial, $0.045 < \Delta \le 0.090$ small, $0.090 < \Delta \le 0.159$ moderate, and $\Delta > 0.159$ **large** (for `SED_MURCKO`: $\le 0.076$ trivial, $> 0.299$ large).
   - **Sample-size warning:** `SED` depends directly on output-set size (`|OS|`) — smaller sets inflate `SED` artificially because repetitions haven't accumulated yet! Always compare `SED` at matched output sizes (`n_final = 10,000`) and pair `SED` with absolute `#CSK` / `#Butina` counts.

### 2.6 Information Entropy (`exp(H)`, `SSE_10`) & Exact-Tanimoto `t-SNE`
- **Hill-1 Effective Number of Scaffolds ($\exp(H)$):** Given scaffold frequencies $p_i = n_i / N$, Shannon entropy is $H = -\sum_i p_i \ln p_i$, and $\exp(H)$ is the **equivalent number of equally populated scaffolds**. If a run generates `1,218` unique Murcko scaffolds (`ns1k_e05`) but concentrates half of its output on a handful of cores, $\exp(H)$ immediately collapses to **`196.0`** (just `16%` of raw scaffold count!), whereas a balanced `ns5k_e15` run reaches **`2,401.8`** (`69%` of its `3,480` Murcko scaffolds).
- **Scaled Shannon Entropy of Top-10 (`SSE_10`, `Rossen et al. 2025`):** Catches "top-decile monoculture" hidden behind a diverse tail.
- **Exact-Tanimoto `t-SNE` (`Orlov et al. 2024`, *J. Cheminform.*):** In Atlas v2, every run's stop arm, prior arm, and the true EGCG reference are projected jointly using a precomputed exact ECFP4 Tanimoto distance matrix (`metric="precomputed"`), which `Orlov et al. (2024)` showed preserves local chemical neighborhoods far more faithfully than PCA on folded bit vectors.

---

## 3. Live Empirical Comparison Across Your `9` New Runs, Prior & `3` Archived Eras

Every row below was computed directly from `final_desired_ratio_at_stop.tsv` (desired unique molecules, `N_eval`) or `prior.tsv` via [`compare_diversity_technologies.py`](../../../code/micro_studies/diversity_audit/compare_diversity_technologies.py) (exact parity between inverted-index sparse `#Circles` and RDKit `GetSparseFingerprint` verified on 200 molecules).

### 3.1 Master Benchmark Table (`14` Arms)

| Run ID | Era | $N_{\text{eval}}$ | ROCS Med | `#Circ` unf 0.75 (`±SD`) | `#Circ` unf 0.70 (`±SD`) | `#Circ` fld 0.60 (`±SD`) | **`#Butina` fld 0.40** | `top1%` | `#Butina` unf 0.30 | `#Scaf-But` 0.40 | `#CSK` | `SED_CSK` | `exp(H)` | `SEDiv@1k` | `But@1k` | `IntDiv1` |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: |
| `ns1k_e05` | Active (`Butina`) | 5,658 | 0.581 | 68.3 ± 4.2 | 136.0 ± 3.0 | 348.0 ± 6.1 | **281** | 44.7% | 105 | 125 | 456 | 0.081 | 196.0 | 0.086 | 92.3 | 0.701 |
| `ns2p5k_e05` | Active (`Butina`) | 6,856 | 0.593 | 61.3 ± 3.5 | 144.0 ± 4.6 | 369.7 ± 9.1 | **295** | 50.6% | 110 | 130 | 496 | 0.072 | 182.7 | 0.080 | 99.7 | 0.699 |
| `ns5k_e05` | Active (`Butina`) | 7,252 | 0.594 | 63.0 ± 1.0 | 139.3 ± 3.1 | 381.3 ± 15.5 | **283** | 43.4% | 110 | 123 | 455 | 0.063 | 210.7 | 0.084 | 100.7 | 0.711 |
| `ns1k_e10` | Active (`Butina`) | 5,847 | 0.488 | 182.7 ± 12.7 | 435.3 ± 9.0 | 1,131.0 ± 25.2 | **949** | 15.0% | 337 | 387 | 1,262 | 0.216 | 845.3 | 0.230 | 294.7 | 0.791 |
| `ns2p5k_e10` | Active (`Butina`) | 6,050 | 0.495 | 244.7 ± 2.1 | 564.7 ± 2.5 | 1,418.3 ± 6.7 | **1,197** | 14.6% | 446 | 459 | 1,527 | 0.252 | 1,286.0 | 0.276 | 341.3 | 0.802 |
| `ns5k_e10` | Active (`Butina`) | 6,709 | 0.501 | 240.0 ± 3.5 | 602.0 ± 14.0 | 1,612.0 ± 7.9 | **1,345** | 9.4% | 471 | 506 | 1,473 | 0.220 | 1,084.1 | 0.297 | 360.3 | 0.806 |
| `ns1k_e15` | Active (`Butina`) | 4,059 | 0.465 | 405.3 ± 5.7 | 906.7 ± 21.0 | 1,897.0 ± 12.3 | **1,682** | 5.1% | 733 | 792 | 1,857 | 0.458 | 2,248.0 | 0.477 | 564.3 | 0.837 |
| `ns2p5k_e15` | Active (`Butina`) | 4,642 | 0.464 | 446.7 ± 2.3 | 1,044.7 ± 8.3 | 2,177.0 ± 6.6 | **1,954** | 5.3% | 813 | 868 | 1,888 | 0.407 | 1,907.9 | 0.494 | 583.7 | 0.836 |
| `ns5k_e15` | Active (`Butina`) | 4,799 | 0.465 | 438.3 ± 14.4 | 1,022.3 ± 6.4 | 2,249.3 ± 6.7 | **2,006** | 4.0% | 802 | 815 | 1,937 | 0.404 | 2,401.8 | 0.496 | 592.0 | 0.833 |
| `PRIOR (all)` | Prior (`10k`) | 9,561 | 0.367 | 2,408.3 ± 15.5 | 4,347.7 ± 3.5 | 7,006.3 ± 6.0 | **6,578** | 0.4% | 3,716 | 3,191 | 5,915 | 0.619 | 6,874.9 | 0.874 | 929.3 | 0.880 |
| `PRIOR (des)` | Prior (`10k`) | 580 | 0.446 | 283.7 ± 0.6 | 406.7 ± 3.8 | 497.7 ± 1.5 | **484** | 1.0% | 375 | 334 | 458 | 0.790 | 524.0 | 0.782 | 484.0 | 0.871 |
| `wave1_e10` | `wave1_greedy` (`10k`) | 5,016 | 0.475 | 241.7 ± 4.2 | 533.0 ± 7.0 | 1,192.0 ± 25.2 | **1,032** | 12.3% | 422 | 461 | 1,338 | 0.267 | 985.1 | 0.274 | 311.3 | 0.800 |
| `m0e10r4c20q1` | `ETKDG_mmff` (`5k`)* | 3,173 | 0.468 | 273.0 ± 9.8 | 571.0 ± 20.0 | 1,211.3 ± 4.0 | **1,065** | 11.2% | 460 | 508 | 1,214 | 0.383 | 1,081.9 | 0.367 | 439.3 | 0.817 |
| `m1e10r4c20q1` | `MMFF94s` (`5k`)* | 3,082 | 0.457 | 222.0 ± 7.2 | 479.7 ± 15.0 | 1,086.7 ± 5.5 | **944** | 6.9% | 379 | 443 | 1,162 | 0.377 | 1,152.8 | 0.347 | 430.7 | 0.825 |

*\*Note on arm size: Active `new_runs/` and `wave1_greedy` use `n_final = 10,000`, whereas older `ETKDG_mmff_ref` and `MMFF94s` archives used `n_final = 5,000`. Use `SEDiv@1k` and `Butina@1k` for sample-size-normalized comparisons across `5k` vs. `10k` eras.*

---

### 3.2 Exact `#Circles` ↔ `Taylor–Butina` Translation Rules (Mental Calibration!)

If you built intuition around `#Circles` and are now reading `Taylor–Butina` in Atlas v2, here is the exact empirical translation across your `9` active runs:

1. **Same-Radius Folded Translation (`Tc = 0.40` ↔ `d = 0.60`):**
   - **Spearman rank correlation $\rho = 0.983$** (`#Butina_fld@0.40` vs. `#Circles_fld@0.60`).
   - **Conversion factor:** $\#\text{Butina}_{\text{fld@0.40}} \approx \mathbf{0.84} \times \#\text{Circles}_{\text{fld@0.60}}$ (median `0.839`, range `0.742–0.898`).
   - *Why ~16% smaller?* Because density-first Taylor–Butina centers spheres on dense cluster peaks instead of random fringe molecules, covering the same space more compactly — **and with `SD = 0.0`** (zero seed jitter, vs. `±6` to `±25` for `#Circles_fld@0.60`!).
2. **Same-Radius Unfolded Translation (`Tc = 0.30` ↔ `d = 0.70`):**
   - **Spearman rank correlation $\rho = 0.996$** (`#Butina_unf@0.30` vs. `#Circles_unf@0.70`) — virtually **identical** model ranking!
   - **Conversion factor:** $\#\text{Butina}_{\text{unf@0.30}} \approx \mathbf{0.78} \times \#\text{Circles}_{\text{unf@0.70}}$.
3. **Standard Xie et al. (2023) `#Circles_unf@0.75` (`Tc < 0.25`) Translation:**
   - **Spearman rank correlation $\rho = 0.900$** vs. `#Butina_fld@0.40` (and **$\rho = 0.967$** vs. `SEDiv@1k`).
   - **Conversion factor:** $\#\text{Butina}_{\text{fld@0.40}} \approx \mathbf{4.6} \times \#\text{Circles}_{\text{unf@0.75}}$ (median `4.576`, range `4.11–5.60`).
   - *Quick rule of thumb:* Divide Atlas v2's `#Butina Desired` by `~4.6` to mentally recover the stricter Xie-2023 `t = 0.75` `#Circles` scale (`~285` Butina ≈ `~63` coarse circles; `~1,345` Butina ≈ `~240` coarse circles; `~2,000` Butina ≈ `~440` coarse circles)!

### 3.3 Pairwise Spearman Rank Correlation Matrix Across the `9` Active Runs

| Metric | `Circ_u75` | `Circ_u70` | `Circ_f60` | **`But_f40`** | `But_u30` | `ScafBut40` | `SED_CSK` | `exp(H)` | `SEDiv@1k` | `But@1k` | `IntDiv1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Circ_unf@0.75`** | 1.000 | 0.917 | 0.917 | 0.900 | 0.929 | 0.933 | 0.933 | 0.933 | 0.967 | 0.917 | 0.917 |
| **`Circ_unf@0.70`** | 0.917 | 1.000 | 0.967 | **0.983** | **0.996** | **0.983** | 0.883 | 0.883 | 0.917 | 0.967 | 0.900 |
| **`Circ_fld@0.60`** | 0.917 | 0.967 | 1.000 | **0.983** | 0.979 | 0.933 | 0.850 | 0.950 | 0.950 | **1.000** | 0.917 |
| **`Butina_fld@0.40`** | 0.900 | **0.983** | **0.983** | **1.000** | 0.979 | 0.967 | 0.867 | 0.917 | 0.933 | 0.983 | 0.883 |
| **`Butina_unf@0.30`** | 0.929 | **0.996** | 0.979 | 0.979 | 1.000 | 0.971 | 0.879 | 0.904 | 0.929 | 0.979 | 0.921 |
| **`Scaf_Butina@0.40`** | 0.933 | 0.983 | 0.933 | 0.967 | 0.971 | 1.000 | 0.917 | 0.867 | 0.933 | 0.933 | 0.883 |
| **`SED_CSK`** | 0.933 | 0.883 | 0.850 | 0.867 | 0.879 | 0.917 | 1.000 | 0.900 | 0.900 | 0.850 | 0.933 |
| **`SEDiv@1k`** | 0.967 | 0.917 | 0.950 | 0.933 | 0.929 | 0.933 | 0.900 | 0.950 | 1.000 | 0.950 | 0.917 |

### 3.4 Four Scientific Insights Revealed by the Side-by-Side Data

1. **Switching to `Taylor–Butina` lost ZERO signal relative to `#Circles` — and gained determinism + `top1_share`:** Across the `9` new runs, `Butina_unf@0.30` agrees with `#Circles_unf@0.70` at **$\rho = 0.996$** and `Butina_fld@0.40` agrees with `#Circles_fld@0.60` at **$\rho = 0.983$**, while completely eliminating random-shuffle SD (`±1–25` → `0`) and adding `top1_share` dominance tracking.
2. **What your `9` new runs actually did (`n_samples` × `ε` physics):**
   - **`ε = 0.05` is mode-concentrated regardless of `n_samples`:** Increasing `n_samples` `5×` (`1k → 5k`) boosted desired yield (`5,658 → 7,252`) and ROCS median (`0.581 → 0.594`), yet `#Butina@0.40` stayed completely flat (`281 → 295 → 283`), `#Circ_u75` stayed flat (`61–68`), `SEDiv@1k` stayed flat (`0.080–0.086`), and **`43%–51%` of all desired hits landed in a single cluster (`top1_share`)**!
   - **`ε = 0.10` unlocks genuine `n_samples` scaling:** Moving `1k → 2.5k → 5k` raised *every* absolute & spread metric simultaneously: desired yield `5,847 → 6,050 → 6,709`, ROCS median `0.488 → 0.495 → 0.501`, `#Butina@0.40` **`949 → 1,197 → 1,345` (`+42%`)**, `#Circ_f60` **`1,131 → 1,418 → 1,612` (`+43%`)**, `#Scaf-Butina` **`387 → 459 → 506` (`+31%`)**, `Butina@1k` **`295 → 341 → 360` (`+22%`)**, while dropping `top1_share` from `15.0% → 9.4%`!
   - **`ε = 0.15` trades optimization strength for maximum exploration:** `#Butina@0.40` reaches `1,682–2,006` (`#Circ_u75 = 405–447`, `top1_share = 4%–5%`), at the cost of lower desired yield (`4,059–4,799`) and softer ROCS median (`0.464–0.465`).
3. **Active `Butina(RMSD_pred)` (`ns5k_e10`) beats `Wave-1 greedy` (`wave1_e10`) at matched `10k` final arms:** On identical `PRCD +QED K=4 C=20 fdef ε=0.10` with `n_final = 10,000`, `ns5k_e10` beats `wave1_e10` on desired hits (`6,709` vs `5,016`, **`+34%`**), ROCS median (`0.501` vs `0.475`), `#Butina@0.40` (`1,345` vs `1,032`, **`+30%`**), `#Circ_f60` (`1,612` vs `1,192`, **`+35%`**), `Butina@1k` (`360.3` vs `311.3`), and lower `top1_share` (`9.4%` vs `12.3%`).
4. **Why `/N` ratios (`SED_CSK`, `SEDiv@1k`) MUST NEVER be used without yield:** Look at `PRIOR (des)` (`N = 580`): it scores `SED_CSK = 0.790` and `SEDiv@1k = 0.782` — beating *every single trained RL model* by `1.6–9.8×` — even though it produces **11.6× fewer desired hits** (`580` vs `6,709`) and **2.8× fewer `#Butina` clusters** (`484` vs `1,345`) than `ns5k_e10`! Similarly, `IntDiv1` barely moves (`0.701 → 0.837`) across a **7×** jump in `#Butina` clusters (`281 → 2,006`), confirming why it was retired.

---

## 4. Conclusion

- **Specific question answered:** *How do different chemical-diversity measurement technologies compare conceptually, and how do our new `Taylor–Butina` numbers translate onto the `#Circles` scale across the 9 new pure-`ETKDGv3` + `Butina(RMSD_pred)` runs?*
- **What the numbers mean:** Across the 9 active runs, `Taylor–Butina` (`reordering=True`) and `#Circles` measure the **exact same underlying exploration axis** ($\rho = 0.983$ at matched folded radius `Tc = 0.40 / d = 0.60`, and $\rho = 0.996$ at matched unfolded radius `Tc = 0.30 / d = 0.70`), with clean rule-of-thumb conversion factors: `#Butina@0.40 ≈ 0.84 × #Circles_fld@0.60 ≈ 4.6 × #Circles_unf@0.75`. The crucial difference is that `Taylor–Butina` is **100% deterministic (`SD = 0`)**, directly aligned with standard RDKit and UCT Prague practice, and additionally exposes `top1_share` concentration (`43–51%` at `ε = 0.05` vs. `9–15%` at `ε = 0.10`), which `#Circles` hides.
- **Practical impact on thesis evaluation:** Keep **three orthogonal, non-redundant metrics** for every thesis table and figure:
  1. **Absolute chemical-space yield:** `#Butina Desired (Tc >= 0.40)` (backed by unfolded `Tc >= 0.30` and `Scaffold-Butina@0.40` in Supplementary checks) at fixed `n_final = 10,000`.
  2. **Scaffold topology & balance (`Fil, Šícho, & Svozil 2026`):** `#CSK` + `SED_CSK` + `exp(H)` effective scaffolds (paired with `top1_share` to detect single-series concentration).
  3. **Sample-size-normalized spread (for cross-era `5k` vs. `10k` comparisons only):** `Butina@1k` (or `SEDiv@1k`) — never as a standalone leaderboard ranker, because `/N` ratios artificially crown low-yield untrained priors.
- **Scientific interpretation of the `9` new runs:** Your new `Butina(RMSD_pred)` `n_samples × ε` grid is performing **strongly and cleanly** — `ns5k_e10` (`#Butina = 1,345`, `#Circles_fld@0.60 = 1,612`, `#Circles_unf@0.75 = 240`, `top1_share = 9.4%`, `6,709` desired unique hits) delivers `+30%` more diverse chemical clusters than the matched Wave-1 greedy-ref baseline while simultaneously raising desired yield by `+34%`.

---

## 5. Supplementary Materials & Provenance

- **Benchmark script:** [`_david/code/micro_studies/diversity_audit/compare_diversity_technologies.py`](../../../code/micro_studies/diversity_audit/compare_diversity_technologies.py)
- **Raw comparison table (`14` rows × `33` columns):** [`_david/results/studies/diversity_audit/diversity_technologies_comparison.tsv`](diversity_technologies_comparison.tsv)
- **Reproducibility command:**
  ```bash
  PY="$HOME/.local/share/venvs/global/bin/python"
  $PY -m _david.code.micro_studies.diversity_audit.compare_diversity_technologies
  ```
- **Algorithmic parity verification:** Inverted-index sparse `#Circles` (`sparse_morgan_keys`, radius=2) was asserted bit-identical against RDKit `rdFingerprintGenerator.GetMorganGenerator(radius=2).GetSparseFingerprint` Tanimoto on `200` molecules at both `t = 0.75` and `t = 0.70` prior to executing the 14-arm sweep.
- **Primary literature references:**
  - Butina, D. (1999). *J. Chem. Inf. Comput. Sci.* 39, 747–750.
  - Polykovskiy, D. et al. (2020). *Front. Pharmacol.* 11, 565644 (`MOSES` / `IntDiv1`).
  - Thomas, M. et al. (2021, *J. Cheminform.* 13:70; 2024, *J. Cheminform.* 16:64, `MolScore` / `SEDiv@1k`).
  - Xie, Y. et al. (2023). *ICLR 2023* (`#Circles`).
  - Renz, P., Luukkonen, S., & Klambauer, G. (2024). *J. Chem. Inf. Model.* 64, 5756–5761.
  - Orlov, A. et al. (2024). *J. Cheminform.* 16:124 (`t-SNE` exact Tanimoto).
  - Özçelik, R. & Grisoni, F. (2025). *J. Chem. Inf. Model.* 65 (`Size Trap` & `Count Trap`).
  - Rossen, R. et al. (2025). *J. Chem. Inf. Model.* (`RuSH` / `SSE_10`).
  - Fil, V., Van Den Broek, R. L., Šícho, M., Čmelo, I., Agea, M. I., Jespers, W., Van Westen, G. J. P., & Svozil, D. (2026). *J. Cheminform.* 18:84 (`MURCKO`, `CSK`, `RS`, `SED`, `ASER`).
