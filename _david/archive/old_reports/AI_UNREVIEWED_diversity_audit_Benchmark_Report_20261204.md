> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> - **Status:** AI-unreviewed archived report
> - **Written:** `2026-12-04`
> - **Editorial review date:** `2026-12-18`
> - **Why no longer relevant / replacement:** Pre-`NMNAT2` snapshot with stale Class B counts and retired `DNMT1` framing; replaced by `_david/results/studies/diversity_audit/tables/` and `_david/results/studies/filter_audit/Filter_Proof_Report.md`.

# Internal Pre-Research Calibration Note: Diversity Metrics and Post-RL Filtering for EGCG 3D Scaffold Hopping

**Document Type:** Internal Pre-Research Evaluation Calibration Note &nbsp;|&nbsp; **Date:** 2026-12-04 &nbsp;|&nbsp; **Branch / Commits:** `dev` @ `55419a98` (benchmarks) & `fbc20905` (figures, `tracked_dirty: false`) &nbsp;|&nbsp; **Scope:** 15 Tier-1 Arms · 265 Campaign Runs · 282 Curated ChEMBL DNMT1 Compounds

> **Caution — Internal Pre-Research Calibration Note (Full AI Work, Unverified by Human):** All code, benchmark computations, statistical tests, visualizations, and interpretive prose in this document were generated and executed autonomously by AI assistants as an **internal pre-research quality check** to calibrate evaluation metrics and post-RL filtering thresholds prior to main thesis analysis. This document is **not** a publishable thesis chapter, and no threshold, claim, or figure has yet undergone independent human verification or peer review. All raw tables and SHA-256 provenance digests are archived alongside this report for full auditability.

---

## 1. Abstract

Evaluating de novo 3D scaffold-hopping generators requires separating genuine multi-series chemical exploration from sidechain enumeration, mode collapse, and medicinal-chemistry proxy hacking. Prior to locking final evaluation settings for our DrugEx v2 reinforcement-learning (RL) campaign targeting epigallocatechin gallate (EGCG) as a DNMT1 3D shape-and-color query, we executed six reproducible internal calibration experiments across 15 curated Tier-1 benchmark arms (`N = 5,000` sampled molecules per arm), all 265 complete non-pilot RL runs, and 282 curated wet-lab ChEMBL DNMT1 reference compounds (`RDKit 2026.09.1`).

First, across all 15 Tier-1 arms, clean-gated diversity metrics converge strongly: sphere-exclusion `#Circles` ($d = 0.60$, Tanimoto $T_c < 0.40$) correlates tightly with REINVENT 4 `ScaffoldSimilarity (<0.70)` ($\rho = 0.9679$), `Generic Murcko` ($\rho = 0.9464$), clean unfolded `#Substructures` ($\rho = 0.9679$), and strict `Class B TrueHop` series ($\rho = 0.9383$). Conversely, `SEDiv@1k` inverts generator rankings even when restricted to clean hits ($\rho = -0.1179$ vs. `#Circles d = 0.60`), ranking untrained `Prior` (#1, `0.8992`) and low-yield `WS` (#3, `0.4968`) above the top-performing `Flagship` arm (#10, `0.2680`) because dividing by $\min(|S|, 1000)$ rewards sparse hit sets. Second, at `N = 5,000`, `#Circles (d = 0.60)` runs in a median of `67.4 ms/arm`—faster than unfolded `#Substructures` (`94.8 ms/arm`) and REINVENT 4 `ScaffoldSimilarity` (`117.4 ms/arm`)—eliminating any speed justification for surrogate approximations while delivering the cleanest `Flagship / Prior` contrast (`2.79×` at $d = 0.60$ vs. `1.88×` at $d = 0.65$ and `1.25×` at $d = 0.70$). Third, running greedy `#Circles` *before* Gate-0 filtering introduces a systematic **shadowing trap**: dirty high-ROCS centroids absorb clean neighbors inside their $T_c \ge 0.40$ exclusion ball and are later discarded, wasting `34.8%–76.9%` of Stage-2 centers and silently losing `2.5%–19.2%` of valid clean series (`39` series / `5.8%` on Flagship; `86` series / `19.1%` on `fdef M1 K4 noQ`). Fourth, calibrating Gate-0 against 282 wet-lab ChEMBL DNMT1 ligands confirms that `silly_walks` ($> 10\%$ alien ECFP4 keys) flags only `1.06%` of real actives (`p90 = 0.0455`) versus `8.0%–15.1%` of RL outputs, whereas strict `BRENK` (`67.7%`) and `consec_rotb > 3` (`64.2%`) behave as stringent synthetic-series prioritization filters rather than universal biological exclusions. Fifth, auditing all `2,199` Flagship clean hits exposes an `ECFP4 < 0.30` blind spot: deleting EGCG's eight phenolic `-OH` groups collapses ECFP4 to `0.11–0.22`, allowing an exact de-hydroxylated chromane benzoate (`GenMurk = 1.000`, `MACCS = 0.8056`) to rank #1 overall. Separating `Class A` de-PAINSed bioisosteres (`246` hits, `113` series) from strict `Class B True Topological Hops` (`1,953` hits, `596` series) resolves this ambiguity. Across all 265 campaign runs under strict Class B evaluation, all Top-10 runs are `PRCD fdef ε = 0.10 +QED` (`553–675` Class B series; `2.5%–8.5%` top fused core share), whereas all 97 `WS` runs cap at $\le 462$ series and `0` global Rank-1 Pareto hits.

---

## 2. Motivation & Calibration Questions

Before committing final thesis tables, multi-seed statistical comparisons, and downstream Stage-2/Stage-3 docking budgets, evaluation protocols must themselves be stress-tested against known failure modes of generative cheminformatics. Naive `Uniqueness × Desirability` fails to distinguish diverse scaffold discovery from repetitive peripheral decoration, while recent literature proposes competing internal-diversity metrics (`#Circles`, `SEDiv@1k`, REINVENT 4 scaffold counters, unfolded `#Substructures`) with incompatible mathematical behaviors on constrained hit sets.

This pre-research calibration resolves six concrete methodological questions:

1. **Metric Convergence vs. Inversion:** Do `#Circles`, REINVENT 4 scaffold-diversity filters, unfolded `#Substructures`, and `SEDiv@1k` agree on generator rankings across our DrugEx 3D ROCS arms, or do specific metrics invert true winners or reward collapsed policies?
2. **Threshold & Runtime Trade-Off:** Which sphere-exclusion distance radius ($d = 0.60$ vs. $0.65$ vs. $0.70$) maximizes signal contrast between converged RL runs and the untrained `Prior`, and is a fast surrogate such as `#Substructures` needed at `N = 5,000`?
3. **Order-of-Operations (Shadowing Trap):** Does applying greedy sphere exclusion *before* medicinal-chemistry Gate-0 filtering materially alter surviving chemical series counts?
4. **Empirical Calibration of Gate-0 Filters:** How aggressively do `PAINS_A+B`, `BRENK`, strict consecutive rotatable-bond chains (`consec_rotb > 3`), and Papyrus `silly_walks` ($> 10\%$ alien ECFP4 bits) reject real wet-lab DNMT1 actives relative to RL-generated molecules?
5. **The `ECFP4 < 0.30` Scaffold-Hop Blind Spot:** Can a molecule pass `ECFP4 < 0.30` relative to polyphenolic EGCG while retaining the intact EGCG bicyclic chromane or tetralin skeleton?
6. **Campaign-Scale Robustness:** Do the headline thesis conclusions (`PRCD` vs. `WS`, `fdef` vs. `default`/`oe_mills_dean`, `+QED` vs. `no-QED`, and the $\varepsilon = 0.10$ exploration threshold) survive across all 265 complete RL runs once evaluated strictly on non-EGCG `Class B True Topological Hops`?

---

## 3. Datasets, Mathematical Definitions & FAIR Protocol

### 3.1 Benchmark Datasets
- **Tier-1 Curated Arms (`15` arms, `N = 5,000` sampled SMILES each):** Defined by `FLAGSHIP_PRESET` in `_david/code/analysis/scorecard.py`, spanning two untrained `Prior` baselines (`fdef MMFF94s`, `default ETKDG`), the `Flagship` candidate (`PRCD fdef MMFF94s K4 ε=0.10 +QED`), matched `no-QED`, `ETKDG (M0)`, `K=1`, and `default` ablations, one `WS` arm (`WS def M1 K4 +QED`), and two deliberate collapse/bias controls (`EGCG Copy` at `ε=0.05` and `OE_Mills_Dean` catechol bias).
- **Full Campaign (`265` complete non-pilot runs):** Pre-aggregated in `_david/output/svk_validation/scorecard/all_runs_scorecard.tsv` (`PRCD`: 168 runs across `fdef`/`default`/`oe_mills_dean` × `±QED`; `WS`: 97 runs).
- **External Wet-Lab Calibration Set (`282` curated ChEMBL DNMT1 compounds):** Loaded from `_david/output/svk_validation/chembl1993_dnmt1_curated.tsv` (282 unique canonical SMILES curated from ChEMBL1993 DNMT1 assays; note that Figure 3C carries the legacy axis tag `n=277` from the in-bounds active subset label, while the underlying TSV computation spans all `282` unique curated entries).

### 3.2 Diversity Metric Formulations
Let $S$ denote an ordered set of unique valid molecules (either all unique valid samples $S_{\text{all}}$ or Gate-0 clean hits $S_{\text{clean}}$ sorted by descending 3D `ROCS`, descending `QED`, ascending `SA_raw`, and canonical SMILES tie-breaker), represented by 2048-bit Morgan fingerprints (radius 2, `ECFP4`) with Tanimoto distance $d_T(x, y) = 1 - T_c(x, y)$.

- **Greedy Sphere Exclusion (`#Circles`, Xie et al. 2023; Renz et al. 2024):** Iterating over $x \in S$ in priority order, $x$ is added to center set $C$ iff $\min_{c \in C} d_T(x, c) > d$ (equivalently $T_c(x, c) < 1 - d$). We benchmark $d \in \{0.60, 0.65, 0.70\}$ ($T_c < 0.40, 0.35, 0.30$).
- **Sphere-Exclusion Diversity (`SEDiv@k`, Thomas et al. 2021):** Drawing a deterministic subsample $S_k \subseteq S$ of size $m = \min(|S|, k)$ (`k = 1000`, `seed = 42`),
$$
\mathrm{SEDiv}@k(S; d) = \frac{|\mathrm{Circles}(S_k; d)|}{\min(|S|, k)}.
$$
Because the denominator scales with $|S|$ whenever $|S| < 1000$, sparse low-yield sets receive artificially high fractions close to `1.0`.
- **REINVENT 4 Scaffold Metrics (Loeffler et al. 2024):** On $S_{\text{clean}}$, we compute exact Bemis–Murcko scaffold count (`R4_IdMurk`), generic carbon-skeleton count (`R4_GenMurk`, via `MurckoScaffold.MakeScaffoldGeneric`), and greedy sphere exclusion over unique Bemis–Murcko scaffolds at $T_c < 0.70$ (`R4_ScafSim70`).
- **Unfolded Substructure Count (`#Substructures`, Özçelik & Grisoni 2025):** Cardinality of the union of sparse unfolded radius-2 Morgan environment keys across $S$ (`Sub_clean`, `Sub_truehop`, `Sub_all`).

### 3.3 Gate-0 MedChem Filter & Class A vs. Class B Hop Taxonomy
A valid unique molecule passes **Gate-0** (`clean_hit`) iff:
$$
\begin{aligned}
\text{Desired} = 1 \;\land\; \mathrm{QED} \ge 0.50 \;\land\; \mathrm{SA}_{\text{raw}} \le 3.74 \;\land\; \neg\mathrm{PAINS}_{A+B} \\
\land\; \neg\mathrm{BRENK} \;\land\; T_{\text{ECFP4}}(\cdot, \text{EGCG}) < 0.30 \;\land\; L_{\text{rotb}} \le 3 \;\land\; f_{\text{alien}} \le 0.10,
\end{aligned}
$$
where $L_{\text{rotb}}$ is the exact tree diameter (two-pass BFS over the forest induced by RDKit's strict `CalcNumRotatableBonds(..., Strict)` SMARTS, excluding rigid planar amides/esters) and $f_{\text{alien}}$ is the `silly_walks` fraction of unfolded ECFP4 keys absent from the Papyrus reference dictionary (`papyrus_sillywalks_ref.json`).

Every Gate-0 clean hit is partitioned into two mutually exclusive hop classes:
- **Class A (`De-PAINSed EGCG Bioisostere`):** Matches an EGCG-lineage bicyclic motif (`chromane`, saturated `tetralin`, `dihydrobenzofuran`, or `benzodioxane`), OR has `MACCS_EGCG >= 0.50`, OR has generic Murcko similarity `GenMurk_EGCG >= 0.55`.
- **Class B (`True Topological Hop`):** Passes all three strict exclusions ($\neg\text{lineage} \;\land\; \mathrm{MACCS}_{\text{EGCG}} < 0.50 \;\land\; \mathrm{GenMurk}_{\text{EGCG}} < 0.55$).

### 3.4 FAIR Provenance & Reproducibility
All 9 TSV benchmark tables were computed on clean local commit `55419a98`, followed by layout-only figure polish in `fbc20905` (`tracked_dirty: false`, `0` edits under read-only `drugex/`, `168/168` unit tests passing, `ruff check _david` clean). Full 40-character Git SHAs and SHA-256 digests of all 8 scripts, 32 input files, 9 TSV tables, 5 PNG figures, and both reports are archived verbatim in `results/provenance.json` and `results/AGENT_FULL_CONTEXT.md`.

---

## 4. Calibration Results

### 4.1 Test 1: 12-Metric Diversity Taxonomy & `SEDiv@1k` Winner Inversion

Pairwise Spearman rank correlations across all 15 Tier-1 arms separate cleanly into two orthogonal regimes (Figure 1A). Inside the **clean-gated block** (top-left $9 \times 9$), every series- and scaffold-level count metric agrees strongly: `#Circles (d = 0.60)` correlates at $\rho = 0.9679$ with `R4_ScafSim70`, $\rho = 0.9464$ with `R4_GenMurk`, $\rho = 0.9679$ with `Sub_clean`, $\rho = 0.9383$ with strict `Class B TrueHop`, and $\rho = 0.9286$ with `R4_IdMurk`. In stark contrast, the **normalized / unfiltered block** (`SEDiv@1k` clean, `SEDiv@1k` all 5k, and `Sub_all`) is orthogonal or negatively correlated with clean series yield ($\rho = -0.1179$, $-0.0179$, and $-0.0483$ vs. `#Circles d = 0.60`, respectively).

![](figures/fig01_metric_rank_heatmap_and_inversion.png)

*Figure 1. Pairwise Spearman rank correlations across all 15 Tier-1 arms (Panel A) and rank trajectories of six landmark arms across five representative metrics (Panel B). Clean-gated count metrics form a tight consensus block ($\rho = 0.80\text{–}0.99$), whereas `SEDiv@1k` (even restricted to clean hits) and unfiltered `#Substructures` invert generator winners by rewarding low-yield `Prior` and `WS` policies.*

| Landmark Arm (Selected from 15 Tier-1 Arms) | Clean Hits | `#Circles (0.60)` | `Class B TrueHop` | `R4 ScafSim<0.7` | `R4 GenMurk` | `R4 IdMurk` | `#Substruct (clean)` | `SEDiv@1k (clean)` | `SEDiv@1k (all 5k)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Flagship (`fdef M1 K4 +Q`)** | **2,199** | **672** | **596** | **1,030** | **781** | **1,283** | **7,682** | 0.2680 | 0.437 |
| `fdef M0 K4 +Q` | 2,190 | 714 | 590 | 1,007 | 746 | 1,241 | 7,733 | 0.3040 | 0.445 |
| `fdef M1 K1 +Q` | 2,097 | 649 | 600 | 970 | 645 | 1,242 | 6,819 | 0.2710 | 0.410 |
| `fdef M1 K4 noQ` | 1,229 | 451 | 394 | 616 | 400 | 738 | 5,089 | 0.2890 | 0.402 |
| `WS def M1 K4 +Q` | 463 | 305 | 278 | 352 | 272 | 372 | 3,597 | 0.4968 | 0.595 |
| `Prior (fdef, M1)` | 258 | 241 | 207 | 246 | 229 | 252 | 3,490 | **0.8992** | **0.874** |
| `OE_Mills_Dean (catechol)` | 2,230 | 317 | 199 | 661 | 409 | 951 | 5,029 | 0.1230 | 0.179 |
| `EGCG Copy (collapsed)` | 1,324 | 108 | 51 | 174 | 112 | 247 | 2,396 | 0.0680 | 0.121 |

> **Surprising Trap — Why `SEDiv@1k` Fails as a Primary Model-Selection Metric:** Even when restricted exclusively to Gate-0 clean hits (`SEDiv_clean1k_d65`), dividing by $\min(|S_{\text{clean}}|, 1000)$ ranks untrained `Prior (fdef, M1)` **#1** (`0.8992`, only `258` clean hits) and low-yield `WS def M1 K4 +Q` **#3** (`0.4968`, `463` clean hits), while burying `Flagship` (`2,199` clean hits, `672` distinct series) at **#10 of 15** (`0.2680`). Meanwhile, REINVENT 4 `IdenticalMurckoScaffold` (`R4_IdMurk`) suffers a milder collapse inflation: catechol-biased `OE_Mills_Dean` (`33.6%` top fused core) jumps to **#7** (`951` exact Murcko variants vs. only `199` Class B True-Hop series), and severely collapsed `EGCG Copy` (`52.9%` top core) matches `Prior` (`247` vs. `252`). `SEDiv@1k` should therefore be used **solely** on all 5,000 samples as an auxiliary mode-collapse diagnostic (`EGCG Copy = 0.121`, `OE_Mills_Dean = 0.179` vs. `Flagship = 0.437`).

---

### 4.2 Test 2: Sphere-Exclusion Radius Trade-Off & Runtime Reality Check

Selecting the sphere-exclusion radius balances chemical resolution against dynamic range between RL-optimized generators and the untrained `Prior` (Figure 2A). At $d = 0.60$ ($T_c < 0.40$), `Flagship` discovers `672` distinct clean series versus `241` for `Prior`—a **`2.79×`** contrast. Widening the exclusion ball to $d = 0.65$ (Thomas et al. 2021) shrinks contrast to **`1.88×`** (`437 / 232`), and widening to $d = 0.70$ (Renz et al. 2024 SI) severely compresses dynamic range to **`1.25×`** (`253 / 203`) because unrelated chemotypes begin merging inside overly broad ECFP4 spheres while sparse `Prior` hits remain almost isolated.

Equally important, wall-clock timing across all 15 arms (median of 3 repeats per arm on precomputed fingerprints/molecules; Figure 2B1) overturns the assumption that `#Circles` requires a fast surrogate at our thesis scale (`N = 5,000`). Across 15 arms, `#Circles (d = 0.60)` completes in a median of **`67.4 ms/arm`** (max `520.2 ms` on the largest `2,199`-hit Flagship arm), **faster** than both unfolded `#Substructures` (`94.8 ms/arm`) and REINVENT 4 `ScaffoldSimilarity (<0.70)` (`117.4 ms/arm`). The `85×` speedup reported by Özçelik & Grisoni (2025) applies only to $10^6\text{–}10^9$ molecule corpora where $O(N \cdot |C|)$ dominates; at $N = 5,000$, exact `#Circles` is sub-second and avoids `#Substructures`' peripheral sidechain vulnerability—visible in Figure 2B2, where `OE_Mills_Dean` sits sharply above the regression line (`5,029` unique ECFP4 keys despite only `317` `#Circles` series, nearly tying `fdef M1 K4 noQ`'s `5,089` keys / `451` series).

![](figures/fig02_radius_sensitivity_and_speed.png)

*Figure 2. Sphere-exclusion radius contrast across eight landmark arms showing peak `2.79×` Flagship/Prior dynamic range at $d = 0.60$ (Panel A), median wall-clock runtimes proving `#Circles (d = 0.60)` is sub-second and faster than `#Substructures` at `N = 5,000` (Panel B1), and positive-residual sidechain spam by `OE_Mills_Dean` under `#Substructures` (Panel B2).*

---

### 4.3 Test 3 & Test 4: Greedy `#Circles` Shadowing Trap & Gate-0 Calibration on ChEMBL DNMT1

Because greedy sphere exclusion selects the highest-ROCS centroid first and suppresses every neighbor within $T_c \ge 0.40$, **filter order is non-commutative** (Figure 3A). When greedy `#Circles` is applied directly to `Desired == 1` molecules *before* Gate-0 filtering (`#Circles → Gate-0`), high-ROCS PAINS catechols, BRENK alerts, or floppy chains frequently claim cluster centers and delete clean sibling analogs within their radius. When Stage-2 filtering later rejects those dirty centroids, every shadowed clean sibling is permanently lost.

Measuring this effect across all 15 Tier-1 arms (Figure 3B) reveals severe, non-uniform distortion:
- On **Flagship (`fdef M1 K4 +Q`)**, clustering before Gate-0 picks `1,079` centers, of which **`446` (`41.3%`)** fail Gate-0 (`218` dirty centers directly shadow clean siblings), reducing surviving clean series from `672` to `633` (**`-39` series / `-5.8%`** lost purely from wrong order).
- On **`no-QED` arms**, shadowing destroys **`13.7%–19.2%`** of valid chemical series (`-86` series / `-19.1%` on `fdef M1 K4 noQ`; `-59` series / `-19.2%` on `fdef M0 K4 noQ`) while wasting **`72.4%–76.9%`** of Stage-2 centers on dirty molecules. Even `WS def M1 K4 +Q` loses `10.2%` of clean series (`74.5%` wasted centers).

![](figures/fig03_shadowing_and_gate0_calibration.png)

*Figure 3. Geometric mechanism of the greedy `#Circles` shadowing trap (Panel A), measured percentage of clean series lost and Stage-2 centers wasted across all 15 Tier-1 arms when clustering precedes Gate-0 (Panel B), and prevalence of the four Gate-0 structural liability filters across all 15 arms compared against 282 curated wet-lab ChEMBL DNMT1 reference compounds (Panel C).*

| Arm / External Reference | Unique Mol | `PAINS_A+B` (%) | `BRENK` (%) | Strict `rotb > 3` (%) | `SillyWalks > 10%` (%) | `Silly` p90 | Shadowing Lost Series | Wasted Centers (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ChEMBL DNMT1 (`n = 282`)** | 282 | **2.13** | **67.73** | **64.18** | **1.06** | **0.0455** | — | — |
| **Flagship (`fdef M1 K4 +Q`)** | 4,580 | 2.66 | 12.10 | 7.49 | 11.81 | 0.1087 | `-39` (`5.8%`) | 41.3 |
| `fdef M1 K4 noQ` | 4,635 | 13.46 | 32.21 | 16.09 | 8.80 | 0.0962 | `-86` (`19.1%`) | 73.2 |
| `def M1 K4 noQ` | 4,390 | 30.89 | 27.63 | 10.82 | 7.20 | 0.0883 | `-43` (`13.7%`) | 73.6 |
| `WS def M1 K4 +Q` | 4,802 | 6.10 | 34.49 | 35.05 | 15.12 | 0.1167 | `-31` (`10.2%`) | 74.5 |
| `Prior (fdef, M1)` | 4,772 | 4.55 | 37.62 | 20.39 | 9.95 | 0.1000 | `-6` (`2.5%`) | 59.8 |
| `EGCG Copy (collapsed)` | 3,715 | 22.31 | 40.86 | 1.43 | 3.96 | 0.0732 | `-15` (`13.9%`) | 70.3 |
| `OE_Mills_Dean (catechol)` | 3,828 | 1.04 | 10.48 | 2.69 | 7.52 | 0.0909 | `-34` (`10.7%`) | 34.8 |

> **Key Insight — Dual Role of Gate-0 Filters Revealed by ChEMBL DNMT1 Calibration:** Benchmarking Gate-0 on 282 curated wet-lab ChEMBL DNMT1 compounds separates *chemical plausibility* from *medicinal-chemistry lead strictness*. Walters' Papyrus `silly_walks` ($> 10\%$ alien ECFP4 bits) exhibits a **`1.06%`** false-positive rate on real wet-lab DNMT1 ligands (`p90 = 0.0455`) versus **`8.0%–15.1%`** across RL generators (`11.81%` on Flagship, `15.12%` on `WS`), validating it as an objective synthetic-plausibility gate. `PAINS_A+B` is similarly selective (`2.13%` on ChEMBL DNMT1 vs. `13.5%–30.9%` in `no-QED` RL arms). By contrast, `BRENK` (`67.73%`) and strict `consec_rotb > 3` (`64.18%`) flag over half of known DNMT1 inhibitors—driven by nucleoside/SAM cofactor mimetics, long alkyl quinoline linkers (e.g., SGI-1027 analogs), and polyphenols in ChEMBL. Consequently, `BRENK` and `consec_rotb <= 3` must be reported transparently as **lead-like prioritization filters** designed to isolate clean, low-entropy non-nucleoside scaffolds rather than universal boundaries of DNMT1 activity.

---

### 4.4 Test 5: The `ECFP4 < 0.30` EGCG Blind Spot — Class A Bioisosteres vs. Class B True Hops

A critical structural surprise emerged upon visual inspection of Flagship's highest-ROCS clean leads (`n = 2,199` molecules, all satisfying `ECFP4_EGCG < 0.30`, range `0.0482–0.2800`, median `0.1205`). Because EGCG carries **eight phenolic `-OH` substituents** across three rings, stripping those hydroxyls changes nearly every circular atom-environment hash at radius 2, driving `ECFP4` down to `0.11–0.22` even when the underlying bicyclic scaffold is unchanged (Figure 4).

Specifically, **7 of the Top-10 overall Flagship centroids** under `ECFP4 < 0.30` retain EGCG-like skeletons (`Class A Bioisosteres`):
- **Overall Rank #1** (`ROCS = 1.3243`, `QED = 0.7036`, `SA = 3.05`) has `ECFP4 = 0.2222`, yet preserves the **exact carbon/oxygen framework of EGCG** (`GenMurk = 1.0000`, `MACCS = 0.8056`, chromane benzoate core).
- **Overall Rank #2** (`ROCS = 1.2575`) is a dimethoxy-chromane (`MACCS = 0.5909`, `GenMurk = 0.4857`).
- **Overall Rank #3** (`ROCS = 1.1822`) is a carba-chromane **tetralin** (`ECFP4 = 0.1139`, `MACCS = 0.5094`).

Across all `2,199` Flagship clean hits, `99` contain explicit EGCG-lineage cores (`42` chromanes), `118` have `MACCS >= 0.50`, and `99` have `GenMurk >= 0.55`, totaling **`246` Class A hits (`113` series)**. Excluding these leaves **`1,953` strict Class B True Topological Hops (`596` distinct series)** spanning genuine non-EGCG chemotypes such as diaryl ureas (`Hop #2`, `ROCS = 1.1151`, `SA = 1.81`, `MACCS = 0.2632`), $\alpha$-ketoamides (`Hop #3`, `ROCS = 1.1048`, `MACCS = 0.2157`), and morpholine amides (`Hop #4`, `ROCS = 1.0979`, `MACCS = 0.2899`).

![](figures/fig04_egcg_ecfp4_blindspot.png)

*Figure 4. Distribution of all `2,199` Gate-0 clean Flagship hits in `(ECFP4, MACCS)` space colored by Generic Murcko similarity to EGCG (Panel A), paired with RDKit 2D structures comparing reference EGCG against top Class A de-hydroxylated clones (Ranks #1 and #3) and genuine Class B True Topological Hops (Hops #2, #3, and #4) (Panel B).*

| Table Group | Rank | Representative Chemotype | `ROCS` | `QED` | `SA_raw` | `ECFP4` | `MACCS` | `GenMurk` | Assigned Class |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Reference | 0 | EGCG (8 phenolic `-OH`, PAINS) | 2.000 | 0.212 | 3.74 | 1.000 | 1.000 | 1.000 | `Reference_EGCG` |
| Overall Top-5 | 1 | De-hydroxylated chromane benzoate | 1.324 | 0.704 | 3.05 | 0.222 | **0.806** | **1.000** | `Class_A_Bioisostere` |
| Overall Top-5 | 2 | Dimethoxy-chromane ether | 1.258 | 0.722 | 3.02 | 0.211 | **0.591** | 0.486 | `Class_A_Bioisostere` |
| Overall Top-5 | 3 | Methoxyphenyl tetralin amide | 1.182 | 0.760 | 3.53 | 0.114 | **0.509** | 0.364 | `Class_A_Bioisostere` |
| Overall Top-5 | 4 | Quinazolinone hydrazide | 1.182 | 0.616 | 2.79 | 0.171 | 0.415 | **0.579** | `Class_A_Bioisostere` |
| Overall Top-5 | 5 | Benzodioxolyl chromane carbamate | 1.175 | 0.594 | 3.22 | 0.275 | **0.527** | **0.564** | `Class_A_Bioisostere` |
| Class B Top-4 | 1 | Benzodioxolyl quinazolinone hydrazide | 1.147 | 0.677 | 2.83 | 0.181 | 0.424 | 0.477 | **`Class_B_True_Hop`** |
| Class B Top-4 | 2 | Fluorophenyl-benzyl diaryl urea | 1.115 | 0.698 | 1.81 | 0.101 | 0.263 | 0.342 | **`Class_B_True_Hop`** |
| Class B Top-4 | 3 | Chlorobenzamide cyclohexyl ketoamide | 1.105 | 0.823 | 2.45 | 0.111 | 0.216 | 0.400 | **`Class_B_True_Hop`** |
| Class B Top-4 | 4 | Fluorophenyl-morpholine diamide | 1.098 | 0.825 | 2.33 | 0.113 | 0.290 | 0.385 | **`Class_B_True_Hop`** |

---

### 4.5 Test 6: Full 265-Run Campaign Under Strict Class B True Topological Hops

Re-evaluating all `265` complete non-pilot RL runs strictly on `Class B True Topological Hops` confirms that our core algorithmic rankings are **not** artifacts of EGCG-skeleton mimicry (Figure 5A). Every one of the **Top-10 runs** across the entire 265-run campaign belongs to **`PRCD fdef ε = 0.10 +QED`** (`553–675` Class B series; `77` of `78` pooled global Class B Rank-1 Pareto hits across the entire 265-run archive originate from `PRCD fdef +QED`, with `1` from `PRCD fdef no-QED` and **`0`** from any `WS`, `default`, or `oe_mills_dean` arm). All `97` `WS` runs cap at $\le 462$ Class B series (`max HV_3D_true_hop = 0.5323`) while carrying markedly higher floppy-linker (`19.5%–24.3%`) and `silly_walks` (`14.5%–19.6%`) medians.

![](figures/fig05_campaign_265_class_b_landscape.png)

*Figure 5. Strict Class B True Topological Hop landscape across all 265 complete non-pilot runs comparing `PRCD` vs. `WS` and `±QED` (Panel A), and the sharp exploration phase transition of `PRCD fdef +QED` across $\varepsilon \in \{0.00, 0.02, 0.05, 0.10\}$ showing an 11.6× jump in median Class B series alongside core lock-in collapse from `24.5%–27.1%` down to `3.9%` (Panel B).*

| Exploration $\varepsilon$ (`PRCD fdef +QED`) | Runs ($n$) | Med Clean Series | Med Class B Series | Max Class B Series | Med `HV_3D` (Class B) | Med Top Fused Core (%) | Max Top Fused Core (%) | Med Strict `rotb > 3` (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | 16 | 65.0 | 50.5 | 84 | 0.5635 | 24.52 | 84.33 | 1.46 |
| `0.02` | 12 | 114.0 | 86.0 | 166 | 0.5634 | 27.10 | 82.60 | 1.02 |
| `0.05` | 16 | 286.5 | 216.0 | 291 | 0.5543 | 12.29 | 59.71 | 3.05 |
| **`0.10`** | **12** | **663.5** | **588.0** | **675** | **0.5340** | **3.92** | **8.49** | **8.46** |

Across `PRCD fdef +QED` ($n = 56$ runs, Figure 5B), mutation rate $\varepsilon$ drives a sharp anti-collapse phase transition: moving from $\varepsilon \in \{0.00, 0.02\}$ to $\varepsilon = 0.10$ increases median Class B True-Hop series **`11.6×`** (`50.5 → 588.0`, max `675`) while cutting median top fused core share from `24.5%–27.1%` (max `84.3%`) down to **`3.92%`** (max `8.49%`, well below the `20%` lock-in threshold) at only a modest Pareto hypervolume trade-off (`0.5635 → 0.5340`).

---

## 5. Locked Evaluation Settings for Main Thesis Analysis

> **Practical Takeaway — Locked Pre-Research Evaluation Stack:** Every evaluation component below is now empirically calibrated on real DrugEx outputs and ChEMBL DNMT1 actives and is locked in `_david/code/analysis/scorecard.py` for the final multi-seed thesis tables.

| Evaluation Axis | Locked Setting | Primary Empirical Justification | Secondary / Auxiliary Companion |
| :--- | :--- | :--- | :--- |
| **Primary Diversity** | `#Circles` (`ECFP4`, $d = 0.60$, $T_c < 0.40$) on Gate-0 clean hits | Peak `2.79×` Flagship/Prior contrast, $\rho = 0.94\text{–}0.97$ with REINVENT 4 scaffolds, `67.4 ms/arm`, immune to sidechain spam | Report `d = 0.65` & `R4_ScafSim70` as sensitivity checks; `SEDiv@1k (all 5k)` **only** for collapse detection |
| **Filter Order** | **Gate-0 First → Greedy `#Circles` → Retain All Cluster Members** | Eliminates `5.8%–19.2%` shadowing loss and `35%–77%` wasted Stage-2 centers | Keep top backup analogs per cluster for Stage-2 rescoring |
| **Gate-0 Plausibility** | `PAINS_A+B`, `silly_walks <= 10%`, `QED >= 0.50`, `SA_raw <= 3.74`, `BRENK`, strict `consec_rotb <= 3` | `silly_walks` (`1.06%`) & `PAINS_A+B` (`2.13%`) validated on ChEMBL DNMT1; `BRENK`/`rotb` framed as lead-like prioritization | Audit `PAINS_C` separately (excluded by default) |
| **Scaffold-Hop Split** | **Class A** (De-PAINSed EGCG bioisosteres) vs. **Class B** (`¬lineage ∧ MACCS < 0.50 ∧ GenMurk < 0.55`) | Closes `ECFP4 < 0.30` blind spot that passed `GenMurk = 1.000` chromanes at Rank #1 | Retain Class A separately as bioisostere backup series |
| **Multi-Objective Quality** | Constrained 3D Dominated Hypervolume (`HV_3D`, exact $O(N \log^2 N)$ NDS) on Class B hits | Separates Pareto frontier quality (`K4` vs. `K1`) from raw series volume | Pooled global Rank-1 share + `10,000`-bootstrap win matrices |

---

## 6. Limitations, Scope Boundaries & FAIR Provenance Summary

1. **AI-Executed Pre-Research Status:** This study has not yet been independently audited by a human reviewer; all thresholds and claims remain subject to thesis-author and supervisor sign-off.
2. **Single-Seed Dominance in Current 15-Arm Subset:** The 15 Tier-1 arms represent single-seed (`seed = 42`) runs; statistical significance of `K4` vs. `K1`, `C20` vs. `C10`, and `PRCD` vs. `PRTD` awaits completion of the `18` multi-seed (`s43–s46` / `s42–s44`) MetaCentrum verification jobs currently queued/running on `q_1d`.
3. **2D Topological Proxy for 3D Hopping:** `Class B` guarantees 2D scaffold novelty (`ECFP4`, `MACCS`, `GenMurk`, and ring motifs) but does not replace 3D binding-mode validation (Stage-2 strain/conformer audit and Stage-3 DNMT1 docking/PoseBusters checks).
4. **ChEMBL Label Note:** Figure 3C displays the short label `ChEMBL DNMT1 (n=277)` while `gate0_and_sillywalks_calibration.tsv` evaluates all `282` unique canonical entries in `chembl1993_dnmt1_curated.tsv`.
5. **Exact Reproduction Command (WSL, clean commit `fbc20905`):**
```bash
$HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.diversity_audit
```
Full script/input/output SHA-256 hashes are archived in `results/provenance.json` and tabulated verbatim in `results/AGENT_FULL_CONTEXT.md`.

---

## 7. References

1. **Xie, Y., Xu, Z., Ma, J., & Mei, Q. (2023).** How Much Space Has Been Explored? Measuring the Chemical Space Covered by Rapid Examination of Large Chemical Libraries (`#Circles`). *ICLR 2023*.
2. **Renz, P., Luukkonen, S., & Klambauer, G. (2024).** Diverse Hits in De Novo Molecule Design: Diversity-Based Comparison of Goal-Directed Generators (`#Circles` & Supporting Information `ci4c00519_si_001.pdf`). *Journal of Chemical Information and Modeling*, 64(15), 5756–5761.
3. **Thomas, M., Smith, R. T., O'Boyle, N. M., de Graaf, C., & Bender, A. (2021).** Comparison of Structure- and Ligand-Based Scoring Functions for Deep Generative Models: A GPCR Case Study (`SEDiv@1k`). *Journal of Cheminformatics*, 13, 39.
4. **Loeffler, H. H., He, J., Tibo, A., Janet, J. P., Voronov, A., Mervin, L. H., & Engkvist, O. (2024).** REINVENT 4: Modern AI–Driven Generative Molecule Design (`IdenticalMurckoScaffold`, `ScaffoldSimilarity`). *Journal of Cheminformatics*, 16, 20.
5. **Özçelik, R., & Grisoni, F. (2025).** How Evaluation Choices Distort Generative Drug Discovery (`#Substructures`, Size/Count/Filtering Traps). *Journal of Cheminformatics*, 17.
6. **Blaschke, T., Engkvist, O., Bajorath, J., & Chen, H. (2020).** Memory-Assisted Reinforcement Learning for Diverse Molecular De Novo Design. *Journal of Cheminformatics*, 12, 68.
7. **Baell, J. B., & Holloway, G. A. (2010); Baell, J. B., & Nissink, J. W. M. (2018).** New Substructure Filters for Removal of Pan Assay Interference Compounds (PAINS); Seven Year Itch: Pan-Assay Interference Compounds (PAINS) in 2017—Utility and Limitations. *J. Med. Chem.* 53, 2719–2740; *ACS Chem. Biol.* 13, 36–44.
8. **Brenk, R., et al. (2008).** Lessons Learnt from Assembling Screening Libraries for Drug Discovery for Neglected Diseases (`BRENK`). *ChemMedChem*, 3(3), 435–444.
9. **Ertl, P., & Schuffenhauer, A. (2009); Bickerton, G. R., et al. (2012).** Estimation of Synthetic Accessibility Score (`SA_raw`) and Quantitative Estimate of Drug-likeness (`QED`). *J. Cheminf.* 1, 8; *Nature Chemistry* 4, 90–98.
10. **Walters, P. (2021).** `silly_walks`: Detecting Unusual Substructures Using Reference ECFP4 Bit Dictionaries (applied here against the Papyrus bioactivity corpus, Béquignon et al. 2023).
