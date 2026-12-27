> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Neutral NMNAT2 Conformer-Engine Validation: ETKDGv3 vs MMFF94s (D=78.4) vs CONFORGE

**Date:** 2026-12-18  
**Script:** [`_david/code/micro_studies/conformer/nmnat2_neutral_audit.py`](file:///home/kolar/DrugEx/_david/code/micro_studies/conformer/nmnat2_neutral_audit.py)  
**Settings pinned to RL production:** `K=4`, `C=20`, `max_isomers=4`, `prune_rms=0.5 A`, `color_ff=fdef`, `opt_param=0.5`, `1:1` TanimotoCombo (`rdShapeAlign`)

---

## Executive Verdict

- **Return DrugEx RL to `ETKDGv3`-only (`minimize=False`)** — and even **pure `ETKDGv3` (`etkdg_pure`, zero MMFF touched)** is empirically backed as at least equivalent (and on early enrichment and diversity, slightly stronger) while avoiding all force-field minimization overhead:
  - **No `NMNAT2` enrichment benefit from `MMFF94s`:** Across `103` held-out experimentally tested `NMNAT2` compounds (`40` actives, `22` potent `<= 500 nM`, `63` inactives), `etkdg_ruleb` (`AUC = 0.5794`), `etkdg_pure` (`0.5694`), `mmff94s` (`0.5821`), and neutral `conforge` (`0.5853`) are statistically indistinguishable (paired bootstrap `ΔAUC` `p = 0.64–0.90`), while **early enrichment favors pure `ETKDGv3`** (`BEDROC(20) = 0.2914`, `EF5% = 2.060` with `4/5` top-5 hits active vs `0.1607` / `0.515` [`1/5`] for `mmff94s` and `CONFORGE`). All 3D conformer engines substantially outperform 2D `ECFP4` (`AUC = 0.2958`, `ΔAUC = +0.284–+0.290`, `p < 0.0005`).
  - **Home-field artifact in prior cross-evaluation disappears on a neutral third ruler:** Across `4` matched `RAW (minimize=False)` vs `OPT (minimize=True)` RL pairs (`80` Gate-0 clean leads), `RAW` outperforms `OPT` on both `ETKDGv3` rulers (`+0.0310` pure; `+0.0505`, `p = 0.0053` Rule-B), while on **neutral `CONFORGE`** the `MMFF94s` advantage vanishes (`Δ(RAW−OPT) = -0.0078`, `p = 0.468`, with `PRTD_mean_e10` `RAW` beating `OPT` across **all four** rulers).
  - **Zero steric-clash hacking in `RAW` RL leads + lower Jain (2023) strain:** Winning `ETKDGv3` poses from `RAW (40)` RL leads show **`0/40` severe steric clashes** (`d < 0.70 · sum R_vdW`) and **`0/103` on `NMNAT2`**, and sit at lower post-relaxation Jain (2023) strain (`median 1.96 kcal/mol`, `8/40` `> UB95(N)`) than `MMFF94s`-selected poses (`2.90 kcal/mol`, `13/40` `> UB95(N)`).
  - **Self-ranking power (Top-1%) & speed:** On the `50 × 1,000` prior benchmark (`49/50` embeddable), unminimized `ETKDG` achieves **`100.0%` Top-1%** even at `K=1, C=5` and **`100.0%` Rank-1 (`49/49`, max rank `1`)** at `K=4, C=20`, whereas `MMFF94s (D=78.4)` drops flexible molecules (`mol=574`, `RotB=11`) to rank `735` (`K=1, C=5`) and rank `38` (`K=4, C=20`). On `NMNAT2`, `ETKDGv3` is faster (`0.742 s/mol` vs `1.075 s/mol`; `~2 h/run` faster in matched RL runs).
- **`CONFORGE (MMFF94S_RTOR_NO_ESTAT)`:** Ties `MMFF94s` on `NMNAT2` `AUC` (`0.5853`, `p = 0.903`) and runs `2.8×` faster than `ETKDGv3` (`0.265 s/mol`), correcting the earlier retired `DNMT1` rejection. However, it introduces **`17/80` severe (`59/80` mild) steric clashes** on RL leads (`min vdW ratio = 0.520`), `5/103` severe clashes on `NMNAT2`, `100%` catechol H-bond lock-in (`5/5` on `NMNAT2` and `4/4` on EGCG), and requires an external `CDPKit` dependency. Keep `CONFORGE` as an off-main-thread neutral validation engine / backup, not the default RL generator.

---

## 1. EGCG `K=4` Reference Bank Diagnostics

Built from `200` stereochemistry-preserving attempts (`REF_RMSD > 0.5 Å`).

| Bank | `n` | `Rgyr_mean` (Å) | `Rgyr_min` (Å) | Catechol H-bond frac | Severe clashes (`<0.70`) | Mild clashes (`<0.78`) | `min vdW ratio` | Max arom OOP (Å) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `etkdg_pure` | 4 | 4.372 | 4.078 | 0.50 | 0 | 0 | 0.7820 | 0.00004 |
| `etkdg_ruleb` | 4 | 4.326 | 4.258 | 0.25 | 0 | 0 | 0.8104 | 0.00007 |
| `mmff94s` | 4 | 4.279 | 4.187 | **1.00** | 0 | 2 | 0.7503 | 0.01369 |
| `conforge` | 4 | 4.197 | 4.138 | **1.00** | 0 | 1 | 0.7658 | 0.01023 |

Pairwise bank-to-bank mean minimum heavy-atom `GetBestRMS` (row bank → column bank, Å):
- `mmff94s` ↔ `conforge` are close (`0.33–0.45 Å`) because both optimize MMFF94s surfaces and lock all `4/4` EGCG conformers into intramolecular catechol H-bonds.
- `etkdg_pure` ↔ `etkdg_ruleb`: `0.98 / 1.10 Å`; `etkdg_pure` ↔ `mmff94s`: `0.94 / 0.99 Å`; `etkdg_ruleb` ↔ `mmff94s`: `0.80 / 0.83 Å`; `etkdg_ruleb` ↔ `conforge`: `0.69 / 0.78 Å`.

---

## 2. Held-Out Human `NMNAT2` Wet-Lab Enrichment (`n = 103`)

Non-EGCG tested cohort from [`nmnat2_egcg_analogs_curated.tsv`](file:///home/kolar/DrugEx/_david/data/references/nmnat2_egcg_analogs_curated.tsv): `40` actives (`is_active == 1`), `22` potent (`<= 500 nM`), `63` inactives; `74` with `patent_5uM_fold`, `24` with `curinova_5uM_fold`. Source: [`nmnat2_enrichment_summary.tsv`](file:///home/kolar/DrugEx/_david/results/studies/conformer/20261218_nmnat2_neutral_audit/nmnat2_enrichment_summary.tsv) and [`nmnat2_scores.tsv`](file:///home/kolar/DrugEx/_david/results/studies/conformer/20261218_nmnat2_neutral_audit/nmnat2_scores.tsv).

| Arm | `AUC (all 40)` [95% CI] | `AUC (Pot22 vs Inact63)` | `AUC (Pot22 vs Rest81)` | `BEDROC(20)` | `EF5%` (`Top-5`) | `EF10%` (`Top-10`) | `Cliff's d` (`MWU p`) | `ρ Patent (74)` | `ρ Curinova (24)` | Gen `s/mol` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `etkdg_pure` | 0.5694 [0.4579, 0.6810] | 0.6429 | 0.6347 | **0.2914** | **2.060** (`4/5`) | **1.288** (`5/10`, `3` pot) | 0.1389 (0.2377) | +0.0940 (0.4256) | -0.2692 (0.2033) | 0.742 |
| `etkdg_ruleb` | 0.5794 [0.4718, 0.6885] | 0.6501 | 0.6414 | 0.2112 | 1.030 (`2/5`) | 1.030 (`4/10`, `2` pot) | 0.1587 (0.1770) | +0.0702 (0.5524) | -0.2187 (0.3046) | 0.742 |
| `mmff94s` | 0.5821 [0.4738, 0.6901] | 0.6414 | 0.6296 | 0.1607 | 0.515 (`1/5`) | 1.030 (`4/10`, `2` pot) | 0.1643 (0.1623) | +0.0479 (0.6854) | -0.0653 (0.7616) | 1.075 |
| `conforge` | **0.5853** [0.4726, 0.6933] | **0.6530** | **0.6459** | 0.1633 | 0.515 (`1/5`) | 1.030 (`4/10`, `2` pot) | 0.1706 (0.1467) | +0.0927 (0.4323) | -0.2627 (0.2149) | **0.265** |
| `etkdg_vs_mmff_bank` | 0.5786 [0.4651, 0.6889] | 0.6522 | 0.6437 | 0.1950 | 1.030 | 1.030 | 0.1571 (0.1814) | +0.0524 (0.6576) | -0.0880 (0.6826) | 0.742 |
| `mmff_vs_etkdg_bank` | 0.5800 [0.4690, 0.6883] | 0.6396 | 0.6338 | 0.2090 | 0.515 | 1.030 | 0.1599 (0.1738) | +0.0506 (0.6687) | -0.0714 (0.7401) | 1.075 |
| `ecfp4_to_egcg` (2D) | 0.2958 [0.1994, 0.3998] | 0.2345 | 0.2764 | 0.1069 | 0.515 (`1/5`) | 0.258 (`1/10`, `0` pot) | -0.4083 (0.000504) | -0.3405 (0.00299) | -0.1804 (0.3988) | 0.000 |

**Paired stratified bootstrap `ΔAUC` (`2,000` resamples, all `40` actives vs `63` inactives):**
- `etkdg_ruleb − mmff94s`: `ΔAUC = -0.0028`, 95% CI `[-0.0389, +0.0325]`, `p = 0.8510`
- `etkdg_pure − mmff94s`: `ΔAUC = -0.0127`, 95% CI `[-0.0810, +0.0488]`, `p = 0.7100`
- `etkdg_pure − etkdg_ruleb`: `ΔAUC = -0.0099`, 95% CI `[-0.0758, +0.0552]`, `p = 0.7570`
- `conforge − mmff94s`: `ΔAUC = +0.0032`, 95% CI `[-0.0357, +0.0444]`, `p = 0.9030`
- `conforge − etkdg_ruleb`: `ΔAUC = +0.0060`, 95% CI `[-0.0222, +0.0349]`, `p = 0.6700`
- `conforge − etkdg_pure`: `ΔAUC = +0.0159`, 95% CI `[-0.0488, +0.0854]`, `p = 0.6390`
- `etkdg_vs_mmff_bank − mmff94s`: `ΔAUC = -0.0036`, 95% CI `[-0.0377, +0.0290]`, `p = 0.8340`
- `mmff_vs_etkdg_bank − etkdg_ruleb`: `ΔAUC = +0.0006`, 95% CI `[-0.0325, +0.0337]`, `p = 0.9970`
- 3D vs 2D `ecfp4_to_egcg`: `etkdg_ruleb` `+0.2835` (`p = 0.0000`), `mmff94s` `+0.2863` (`p = 0.0000`), `conforge` `+0.2895` (`p = 0.0000`).

**Honest limitations:** Global `AUC` (`0.57–0.59` all, `0.64–0.65` potent) is modest because many close flavonoid/chromenone inactives share EGCG's size/shape while single-atom substituent flips turn activity on/off (`ρ_curinova24` is negative and non-significant on the small `n=24` series). Still, 3D shape+colour rescues scaffold-hopping separation cleanly over 2D `ECFP4` (`AUC 0.2958`, which is strongly anti-correlated because proprietary patent actives were designed away from galloyl polyphenols). Crucially, `MMFF94s` adds zero enrichment over `ETKDGv3` (`ΔAUC = +0.0028`, `p = 0.851`) and actually drops `BEDROC(20)` (`0.2914 / 0.2112` → `0.1607`) and `Top-5` actives (`4/5` → `1/5`).

---

## 3. Symmetric 4-Ruler Cross-Evaluation of Matched RL Leads (`n = 80`)

Four matched `RAW (minimize=False)` vs `OPT (minimize=True)` RL pairs (`+QED, K=4, C=20, fdef, 1:1 TanimotoCombo`), taking the top `10` Gate-0 clean leads from [`collapse_scan.json`](file:///home/kolar/DrugEx/_david/results/run_audit/collapse_scan.json) (`40 RAW + 40 OPT = 80` leads, all `80` unique canonical SMILES). Source: [`rl_leads_symmetric_and_strain.tsv`](file:///home/kolar/DrugEx/_david/results/studies/conformer/20261218_nmnat2_neutral_audit/rl_leads_symmetric_and_strain.tsv).

| Matched Pair | `RAW` / `OPT` Run IDs | Ruler `etkdg_pure` (RAW / OPT / Δ) | Ruler `etkdg_ruleb` (RAW / OPT / Δ) | Ruler `mmff94s` (RAW / OPT / Δ) | Ruler `conforge` (RAW / OPT / Δ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `PRCD_e10` | `20261111_0444` / `20261204_1909` | 1.037 / 1.018 (+0.019) | 1.074 / 1.016 (+0.058) | 1.013 / 1.050 (-0.037) | 0.996 / 1.054 (-0.058) |
| `PRTD_mean_e10` | `20261214_0055` / `20261214_0058` | 1.070 / 1.040 (+0.030) | 1.089 / 1.025 (+0.063) | 1.062 / 1.027 (+0.035) | 1.087 / 1.040 (+0.046) |
| `PRTD_min_e10` | `20261208_0138` / `20261204_1920` | 1.019 / 0.996 (+0.023) | 1.040 / 0.985 (+0.054) | 0.979 / 1.013 (-0.034) | 0.976 / 0.992 (-0.016) |
| `PRCD_e05` | `20261111_0449` / `20261111_0441` | 1.088 / 1.036 (+0.052) | 1.069 / 1.043 (+0.027) | 1.044 / 1.061 (-0.016) | 1.056 / 1.060 (-0.003) |
| **Pooled (`40` vs `40`)** | **Mean (Med)** | **1.0535 / 1.0225 (+0.0310, `p=0.231`)** | **1.0679 / 1.0174 (+0.0505, `p=0.0053`)** | **1.0246 / 1.0376 (-0.0130, `p=0.306`)** | **1.0287 / 1.0365 (-0.0078, `p=0.468`)** |

**Key takeaway:** Each method scores slightly higher on its own ruler (symmetric self-selection), with `RAW` winning strongly on `etkdg_ruleb` (`+0.0505`, `p = 0.0053`) and statistically tying on **neutral `CONFORGE`** (`Δ = -0.0078`, `p = 0.4675`) and `mmff94s` (`Δ = -0.0130`, `p = 0.3055`). Earlier one-sided `cross_eval_3d.tsv` impressions that `OPT` leads were broadly superior (`~0.10` combo gap) were largely a single-ruler home-field effect.

---

## 4. Steric Clashes, Jain (2023) Strain, Local Relaxation & Ring/Amide Geometry

### 4.1 Steric clashes (`graph dist >= 4`: severe `< 0.70 · sum R_vdW`, mild `< 0.78 · sum R_vdW`)

| Cohort | Engine | Severe (`<0.70`) | Heavy-atom severe (`<0.70`) | Mild (`<0.78`) | `min vdW ratio` median (lowest) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NMNAT2` (`n=103`) | `ETKDGv3` | **0 / 103** | — | — | 0.850 |
| `NMNAT2` (`n=103`) | `MMFF94s` | 2 / 103 | — | — | 0.924 |
| `NMNAT2` (`n=103`) | `CONFORGE` | 5 / 103 | — | — | 0.837 |
| `RL RAW` (`n=40`) | `ETKDGv3` | **0 / 40** | **0 / 40** | 7 / 40 | 0.806 (0.706) |
| `RL RAW` (`n=40`) | `MMFF94s` | 0 / 40 | — | 0 / 40 | 0.871 (0.781) |
| `RL RAW` (`n=40`) | `CONFORGE` | 8 / 40 | — | 33 / 40 | 0.752 (0.651) |
| `RL ALL` (`n=80`) | `ETKDGv3` | **2 / 80** *(both in OPT)* | **0 / 80** | 15 / 80 | 0.807 (0.693) |
| `RL ALL` (`n=80`) | `MMFF94s` | 1 / 80 | — | 1 / 80 | 0.871 (0.691) |
| `RL ALL` (`n=80`) | `CONFORGE` | **17 / 80** | — | **59 / 80** | 0.756 (0.520) |

There is **zero evidence of steric-clash hacking** in `RAW (minimize=False)` RL leads (`0/40` severe clashes, `0/40` heavy-atom clashes).

### 4.2 Jain (2023) `UB95(N)` global conformational strain & local MMFF94s relaxation shift (`n = 80`)

Same-isomer global minimum estimated via `C=50` ETKDGv3 embeddings + `MMFF94s (D=78.4)` minimization. Median `UB95(N)` is `5.37 kcal/mol` (`RAW`) and `5.07 kcal/mol` (`OPT`).

| Metric | `RAW (40)` | `OPT (40)` | `ALL (80)` |
| :--- | :---: | :---: | :---: |
| `ETKDGv3` local-min strain median (`> UB95`) | **1.96 kcal/mol** (`8/40 = 20.0%`) | 2.22 kcal/mol (`12/40 = 30.0%`) | **2.08 kcal/mol** (`20/80 = 25.0%`) |
| `MMFF94s` winning-pose strain median (`> UB95`) | **2.90 kcal/mol** (`13/40 = 32.5%`) | 3.48 kcal/mol (`14/40 = 35.0%`) | **3.02 kcal/mol** (`27/80 = 33.8%`) |
| Single winning `ETKDGv3` pose relax RMSD (med / p90 / max) | 0.624 / 0.965 / 1.264 Å | 0.589 / 1.002 / 1.350 Å | 0.597 / 0.981 / 1.350 Å |
| `ΔE_relax = E_raw − E_rel` median | 44.97 kcal/mol | 42.29 kcal/mol | 43.44 kcal/mol |
| Single-pose ROCS drop after `MMFF94s` relax (med / mean) | +0.1149 / +0.1011 | +0.0720 / +0.0650 | +0.0825 / +0.0831 |

Why does relaxing the single winning `ETKDGv3` pose drop its single-pose ROCS by `+0.072` (`OPT`) to `+0.115` (`RAW`) while the **full ensemble** ties on `MMFF94s` and `CONFORGE`? Because `ΔE_relax ≈ 42–45 kcal/mol` appears identically in both `RAW` and `OPT` leads (uniform CSD-vs-MMFF bond-length harmonic offset), and maximizing over `20` `ETKDGv3` conformers picks whichever conformer happens to sit nearest the `etkdg_ruleb` bank — moving any single selected pose across force-field basins naturally regresses an extreme-value `argmax` toward the mean. Crucially, when judged against the **same-isomer `MMFF94s` global minimum**, relaxed `ETKDGv3` poses actually have **lower** conformational strain (`2.08` vs `3.02 kcal/mol`) than `MMFF94s`'s own winning poses.

### 4.3 Aromatic ring puckering & Wahl (2019) *N*-aryl amide torsions (balanced assessment)

- **Aromatic ring out-of-plane puckering (SVD plane fit, `max OOP Å`):** `ETKDGv3` preserves flat aromatic rings (`median 0.0000 Å`, `p95 = 0.0005 Å` on `NMNAT2`; `0.0000 / 0.0002 Å` on `RL ALL`), whereas `MMFF94s` (`median 0.0112 Å`, `p95 = 0.0163 Å` on `NMNAT2`; `0.0064 / 0.0158 Å` on `RL`) and `CONFORGE` (`0.0103 / 0.0163 Å` on `NMNAT2`; `0.0064 / 0.0162 Å` on `RL`) induce systematic ring puckering (confirming the teachers' critique on ring distortions).
- **Wahl (2019) *N*-aryl amide twists (two-sided caveat):**
  - On fused/cyclic lactams in `NMNAT2` (`n = 19–20`), `ETKDGv3` stays planar (`median 0.00°`), whereas `MMFF94s` (`5.17°`) and `CONFORGE` (`7.62°`) twist the fused amide.
  - Conversely, on the `12` acyclic *N*-aryl amide RL leads (verified on acetanilide), stock `ETKDGv3` frequently samples `±90°` orthogonal orientations (`median 89.99°`), whereas `MMFF94s` (`median 1.62°`) and `CONFORGE` (`2.78°`) collapse toward `0°` over-planarization (true CSD/QM optimum is ~20–35°). Neither engine gets acyclic *N*-aryl amides completely right, though `MMFF94s` only affects this small subset (`12/80` leads) and still gives zero `NMNAT2` enrichment gain.

---

## 5. Self-Ranking Power (`Top-1%` Metric, Prior `50 × 1,000` Rule-B Study)

Computed directly from [`_david/results/studies/conformer/20261117_2219_prior1000_cross_rule_b/pair_scores.npz`](file:///home/kolar/DrugEx/_david/results/studies/conformer/20261117_2219_prior1000_cross_rule_b/pair_scores.npz) (`49/50` embeddable reference molecules scored against `1,000` DrugEx prior molecules, including `14` flexible molecules with `RotB >= 7`).

| `(K, C)` | Engine | `Rank-1` | **`Top-1%` (`≤ 10 / 1000`)** | `Top-5%` (`≤ 50 / 1000`) | Worst rank | Flexible (`n=14`) `Rank-1` / `Top-1%` (Worst) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `K=1, C=5` | **`ETKDG` (unminimized)** | 85.7% | **100.0%** | 100.0% | **9** | 71.4% / **100.0%** (9) |
| `K=1, C=5` | `MMFF94s (D=78.4)` | 87.8% | 93.9% | 93.9% | **735** | 71.4% / 78.6% (735) |
| `K=1, C=5` | `UFF` | 81.6% | 85.7% | 93.9% | **798** | 64.3% / 64.3% (798) |
| `K=1, C=20` | **`ETKDG` (unminimized)** | **98.0%** | **100.0%** | 100.0% | **3** | **100.0% / 100.0%** (1) |
| `K=1, C=20` | `MMFF94s (D=78.4)` | 93.9% | 98.0% | 100.0% | 15 | 78.6% / 92.9% (15) |
| `K=4, C=10` | **`ETKDG` (unminimized)** | **100.0%** | **100.0%** | 100.0% | **1** | **100.0% / 100.0%** (1) |
| `K=4, C=10` | `MMFF94s (D=78.4)` | 98.0% | 98.0% | 100.0% | 35 | 92.9% / 92.9% (35) |
| **`K=4, C=20`** | **`ETKDG` (unminimized)** | **100.0%** | **100.0%** | **100.0%** | **1** | **100.0% / 100.0%** (1) |
| `K=4, C=20` | `MMFF94s (D=78.4)` | 98.0% | 98.0% | 100.0% | **38** | 92.9% / 92.9% (38) |

Anchoring `MMFF94s` Rule-B on the collapsed global minimum degrades flexible self-ranking (`mol=574`, `RotB=11`: rank `735` at `K=1, C=5`, still rank `38` at `K=4, C=20`), whereas unminimized `ETKDGv3` recovers `49/49` molecules at `Rank-1` (`100%`) at `K=4, C=10` and `K=4, C=20`.

---

## 6. Pending Decision (Config Intentionally Left Untouched)

`_david/code/rl/config.py` has **not** been modified yet. Based on the data above, there are two clean options to choose between:

1. **Revert `Config.minimize = False` in `_david/code/rl/config.py` (`etkdg_ruleb` mode — keeps existing `RAW` RL runs identically reproducible):** Uses upstream `ETKDGv3` conformers for candidates (`0` minimization overhead, `~2 h/run` faster) and keeps `build_reference()` ranking raw unminimized EGCG embeddings by single-point MMFF94s clash screening (`AUC = 0.5794`, `BEDROC(20) = 0.2112`, `0/4` EGCG clashes).
2. **Go fully MMFF-free (`etkdg_pure` mode in `build_reference()` + `Config.minimize = False`):** Drops even single-point MMFF94s from EGCG bank selection in favor of greedy RMSD > `0.5 Å` (`AUC = 0.5694`, `p = 0.757` vs `etkdg_ruleb`; highest `BEDROC(20) = 0.2914` and `EF5% = 2.060` on `NMNAT2`; `0/4` EGCG clashes), eliminating all force-field assumptions from the pipeline at the cost of breaking exact bank parity with existing `m0` runs (which already match Option 1).
