> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> - **Status:** AI-unreviewed archived report
> - **Written:** `2026-12-04`
> - **Editorial review date:** `2026-12-18`
> - **Why no longer relevant / replacement:** Pre-`NMNAT2` snapshot citing retired `ChEMBL1993 DNMT1` and pre-fix Class B counts; replaced by live tables in `_david/results/studies/diversity_audit/tables/` and `_david/BASE_FACTS.md`.

# AGENT FULL CONTEXT ARCHIVE — FAIR Pre-Research Calibration of Internal Structural Diversity Metrics & Post-RL Filters (`_david/code/analysis/diversity_audit/`)

> **⚠️ EXPLICIT AI-AUTHORSHIP & HUMAN-UNVERIFIED PRE-RESEARCH DISCLOSURE:**
> **THIS ENTIRE CALIBRATION BUNDLE IS 100% AUTONOMOUS AI WORK AND HAS NOT BEEN INDEPENDENTLY VERIFIED BY A HUMAN.**
> All code (`_david/code/analysis/diversity_audit/*.py`), benchmark computations (`tables/*.tsv`), visualizations (`figures/*.png`), FAIR provenance hashes (`provenance.json`), interpretive report (`Diversity_and_Filter_Benchmark_Report.{md,pdf}`), and this agent-handoff archive were generated and executed by AI assistants as an **internal pre-research quality calibration** prior to final bachelor's thesis analysis. Do **not** cite any threshold, claim, or figure as human-verified or peer-reviewed until David Kolář and his thesis supervisor independently audit and approve it.

---

## 1. Executive Summary for Future Agents

Before locking final thesis evaluation settings for David Kolář's DrugEx v2 3D ROCS scaffold-hopping campaign targeting epigallocatechin gallate (EGCG / DNMT1), we executed **6 reproducible pre-research calibration experiments** across:
- **15 curated Tier-1 arms** (`FLAGSHIP_PRESET`, `N = 5,000` sampled molecules per arm),
- **265 complete non-pilot RL runs** (`all_runs_scorecard.tsv`), and
- **282 curated wet-lab ChEMBL DNMT1 reference compounds** (`chembl1993_dnmt1_curated.tsv`).

### Key Quantitative Conclusions (All Verbatim From `tables/*.tsv`)
1. **Clean-Gated Diversity Convergence vs. `SEDiv@1k` Inversion (Test 1):**
   - Across all 15 Tier-1 arms, `#Circles (d = 0.60, Tc < 0.40)` converges tightly with REINVENT 4 `ScaffoldSimilarity (<0.70)` ($\rho = 0.9679$), `Generic Murcko` ($\rho = 0.9464$), clean unfolded `#Substructures` ($\rho = 0.9679$), strict `Class B TrueHop` ($\rho = 0.9383$), and `IdenticalMurcko` ($\rho = 0.9286$).
   - **`SEDiv@1k` inverts winners EVEN ON CLEAN HITS** ($\rho = -0.1179$ vs. `#Circles d = 0.60`): dividing by $\min(|S|, 1000)$ ranks untrained `Prior (fdef, M1)` **#1** (`0.8992`, `258` clean hits) and low-yield `WS def M1 K4 +Q` **#3** (`0.4968`, `463` clean hits), while burying `Flagship` (`2,199` clean hits, `672` series) at **#10 of 15** (`0.2680`). **Rule:** NEVER use `SEDiv@1k` to rank models on clean hits; use `SEDiv@1k (all 5k)` **only** as an auxiliary collapse check (`EGCG Copy = 0.121`, `OE_Mills_Dean = 0.179` vs. `Flagship = 0.437`).
   - **Collapse inflation traps:** `R4_IdMurk` inflates catechol-collapsed `OE_Mills_Dean` (`951`, rank #7 vs. `199` Class B series) and collapsed `EGCG Copy` (`247 ≈ Prior 252`); `Sub_clean` inflates `OE_Mills_Dean` (`5,029 ≈ fdef M1 K4 noQ 5,089`) via peripheral sidechain spam.
2. **Radius Choice & Runtime Reality Check (Test 2):**
   - `Flagship / Prior` dynamic range is sharpest at **`d = 0.60`** (`672 / 241 = 2.79×`), narrows at `d = 0.65` (`437 / 232 = 1.88×`, Thomas 2021), and compresses severely at `d = 0.70` (`253 / 203 = 1.25×`, Renz 2024 SI).
   - At `N = 5,000`, `#Circles (d = 0.60)` takes a median of **`67.43 ms/arm`** (max `520.16 ms` on Flagship)—**faster** than `#Substructures (clean)` (`94.80 ms/arm`) and `R4_ScafSim70` (`117.39 ms/arm`). Özçelik & Grisoni (2025)'s `85×` speedup applies only at $10^6\text{–}10^9$ molecules, NOT at $N = 5,000$.
3. **Greedy `#Circles` Shadowing Trap (Test 3):**
   - Running `#Circles` on `Desired == 1` *before* Gate-0 filtering lets high-ROCS dirty molecules claim centers and swallow clean siblings inside $T_c \ge 0.40$, wasting **`34.8%–76.9%`** of Stage-2 centers and losing **`2.5%–19.2%`** of valid clean series (`-39` / `-5.8%` on Flagship with `446` dirty centers = `41.3%`, `218` shadowing clean siblings; `-86` / `-19.1%` on `fdef M1 K4 noQ`; `-59` / `-19.2%` on `fdef M0 K4 noQ`). **Rule:** ALWAYS run **Gate-0 First → Greedy `#Circles` → Retain All Cluster Members**.
4. **Gate-0 Calibration on 282 Wet-Lab ChEMBL DNMT1 Compounds (Test 4):**
   - Papyrus `silly_walks` ($> 10\%$ alien ECFP4 bits) flags only **`1.06%`** of real wet-lab ChEMBL DNMT1 compounds (`p50 = 0.0`, `p90 = 0.0455`) vs. **`8.00%–15.12%`** across RL arms (`11.81%` Flagship, `15.12%` WS) — validated as a genuine synthetic-plausibility gate.
   - `PAINS_A+B` flags `2.13%` of ChEMBL DNMT1 vs. `13.46%–30.89%` in `no-QED` RL arms.
   - `BRENK` (`67.73%`) and strict `consec_rotb > 3` (`64.18%`) flag over half of known DNMT1 actives (nucleoside/SAM mimetics, long alkyl quinoline linkers, polyphenols) — therefore they are **lead-like prioritization filters**, NOT biological impossibility gates.
   - *Label transparency note:* Figure 3C prints short axis label `ChEMBL DNMT1 (n=277)` (from the in-bounds active count in earlier notes), whereas `gate0_and_sillywalks_calibration.tsv` evaluates all **`282`** unique canonical entries in `chembl1993_dnmt1_curated.tsv`.
5. **The `ECFP4 < 0.30` EGCG Blind Spot & Class A vs. Class B Split (Test 5):**
   - Deleting EGCG's 8 phenolic `-OH` groups drops `ECFP4` to `0.11–0.22`. Across Flagship's `2,199` clean hits (`ECFP4` range `0.0482–0.2800`, median `0.1205`), **7 of Top-10 overall centroids** retain EGCG-like skeletons (Rank #1 is an exact de-hydroxylated chromane benzoate: `ROCS = 1.3243`, `ECFP4 = 0.2222`, `GenMurk = 1.0000`, `MACCS = 0.8056`; Rank #3 is a tetralin with `ECFP4 = 0.1139`, `MACCS = 0.5094`).
   - Partitioning clean hits into **Class A** (`246` hits, `113` series: EGCG-lineage ring OR `MACCS >= 0.50` OR `GenMurk >= 0.55`; specifically `99` explicit lineage cores [`42` chromanes], `118` `MACCS >= 0.50`, `99` `GenMurk >= 0.55`) vs. **Class B True Topological Hops** (`1,953` hits, `596` series: `¬lineage ∧ MACCS < 0.50 ∧ GenMurk < 0.55`) cleanly isolates genuine non-EGCG chemotypes.
6. **Full 265-Run Campaign Robustness Under Strict Class B (Test 6):**
   - All **Top-10** of 265 runs are `PRCD fdef ε = 0.10 +QED` (`553–675` Class B series; `77/78` global pooled Class B Rank-1 Pareto hits across the entire 265-run campaign).
   - All `97` `WS` runs cap at `<= 462` Class B series, `max HV_3D_true_hop = 0.5323`, `0` global Rank-1 hits, with `19.5%–24.3%` median floppy chains and `14.5%–19.6%` median `silly_walks`.
   - Across `PRCD fdef +QED` ($n = 56$), raising $\varepsilon$ from `0.00` to `0.10` lifts median Class B series **`11.6×`** (`50.5 → 588.0`, max `675`) while collapsing median top fused core share from `24.52%–27.10%` (max `84.33%`) down to **`3.92%`** (max `8.49%`).

---

## 2. FAIR Provenance, Git Commits, Environment & Reproduction Commands

### Git Commit Lineage (Local `dev`, NOT Pushed, `0` Edits in Read-Only `drugex/`)
- **Commit 1 (Full 6-Test Benchmark Execution & TSV Generation):**
  - Full SHA: `55419a9847fea9d117752a8d92983c8268f51b18` (`55419a98`)
  - Message: `Add FAIR diversity-metric and MedChem filter calibration suite`
  - Verified state: `git diff --stat drugex/` empty, `ruff check _david` clean (`All checks passed!`), `unittest _david.code.tests` = **`168/168 OK`** (250.19s), `tracked_dirty: false`.
  - Produced all 9 byte-exact TSV tables under `_david/code/analysis/diversity_audit/results/tables/`.
- **Commit 1b (Visual-QA Layout Polish of `figures.py` Only):**
  - Full SHA: `fbc20905504c4b9a8e91406097b16dd415daad9a` (`fbc20905`)
  - Message: `Polish figure label and legend placements in diversity_audit`
  - Verified state: `tracked_dirty: false`, `ruff check _david` clean, re-rendered all 5 figures via `--figures-only` and visually verified all 5 PNGs + all 11 PDF pages with `read_file`. Recorded in `results/provenance.json["git"]["commit_sha"]`.

### Compute Environment (`provenance.json`)
- **Python:** `3.12.13` (`$HOME/.local/share/venvs/global/bin/python`)
- **Platform:** `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`4` CPUs)
- **Packages:** `rdkit 2026.09.1`, `numpy 2.5.4`, `pandas 3.1.0`, `scipy 1.18.1`, `matplotlib 3.11.2`

### Exact Reproduction Commands (Run from `/home/kolar/DrugEx`)
```bash
# 1. Full 6-test FAIR audit (tables + 5 figures + provenance.json; ~6-10 min on 4-core WSL)
$HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.diversity_audit

# 2. Fast re-render of all 5 figures from precomputed TSV tables (~5 s)
$HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.diversity_audit --figures-only

# 3. Render paper-like PDF from Diversity_and_Filter_Benchmark_Report.md (0 KaTeX errors)
export PATH="$HOME/.local/bin:$PATH"
uv run --no-project --with markdown-it-py --with playwright python \
  bakalarska_prace/papers/scripts/md_to_pdf.py \
  _david/code/analysis/diversity_audit/results/Diversity_and_Filter_Benchmark_Report.md

# 4. Refresh SHA-256 provenance ledger after editing reports/PDF
$HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.diversity_audit --refresh-provenance

# 5. Verify lint & full unit test suite (168 tests)
git diff --stat drugex/ && ruff check _david && \
  $HOME/.local/share/venvs/global/bin/python -m unittest _david.code.tests
```

---

## 3. Complete Verbatim SHA-256 Digest Ledger

> **Circular-Hashing Note:** `AGENT_FULL_CONTEXT.md` cannot contain its own SHA-256 hash; its final SHA-256 is written into `results/provenance.json` immediately after this file is saved via `--refresh-provenance`. Similarly, `results/provenance.json` excludes itself from `sha256_outputs`. All other 8 scripts, 31 input files, 9 TSV tables, 5 PNG figures, `Diversity_and_Filter_Benchmark_Report.md`, and `Diversity_and_Filter_Benchmark_Report.pdf` are verified byte-for-byte below.

### 3.1 Scripts (`sha256_scripts`, 8 files)
| File Path | SHA-256 |
| :--- | :--- |
| `_david/code/analysis/_helpers.py` | `1ab25b89a113aec3b7eb247b7c8cd7c95496ffac7699d3b148568c6a9bc1c9da` |
| `_david/code/analysis/diversity_audit/__init__.py` | `20348657728c4c8c6fb7a9351c44f411e388ff101209798af2b68d3829b97dc7` |
| `_david/code/analysis/diversity_audit/__main__.py` | `532ff707d823760a6acfb212ba2435278060beeb8f29fc359b4155de7e3ce8f8` |
| `_david/code/analysis/diversity_audit/audit.py` | `fa1e802a933e9277cdca3abecf60188f47cfe1386fedbd219c1b926fae2f62df` |
| `_david/code/analysis/diversity_audit/figures.py` | `c57b7cc012e7d2ebd9a2e74d2e31b67168c2c54a4c464cfa4cc5c99b15d48687` |
| `_david/code/analysis/scorecard.py` | `cf1ce50c05962b0df45ec464c9d107e1cb415c7f05522a9ee4ebee8ae54d622e` |
| `_david/code/config.py` | `1067566453ae3bbb9924ed0985f9350cc5484232b8f02138e2003d3a23e7686a` |
| `bakalarska_prace/papers/scripts/md_to_pdf.py` | `4b4c3f95193c294cca9a1fe9ab5ef17647f3310f6fad629b38a11e12b6191435` |

### 3.2 Input Datasets (`sha256_inputs`, 31 files)
| File Path | SHA-256 |
| :--- | :--- |
| `_david/output/Pareto/K4_opt/C20/default/e10/20261114_0349_dp_m1e10q0/config.json` | `048ecb6a4cad25ed28298c2275d2508046a845c0188d778cbf5abd0e6db4bdf3` |
| `_david/output/Pareto/K4_opt/C20/default/e10/20261114_0349_dp_m1e10q0/final_desired_ratio_at_stop.tsv` | `25d1594a7f0e68e34d1369e5593c3fc265e92e69b42174078a3edd2b425e2e14` |
| `_david/output/Pareto/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q0/config.json` | `5cc0116f54d39a1e492821cb54416f0dd4111b80e5938dfe08a29c4010f4aed0` |
| `_david/output/Pareto/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q0/final_desired_ratio_at_stop.tsv` | `5380c14ef86cfba90678dbc53f249f40608c4de870737600ccafcbaa3b7a2500` |
| `_david/output/Pareto/K4_raw/C20/default/e05/20261114_0353_dp_m0e05q0/config.json` | `7f1a3bc955d588cc70fa18ee022d0cc2fee080ffcbd01af28c44ced01df81a3c` |
| `_david/output/Pareto/K4_raw/C20/default/e05/20261114_0353_dp_m0e05q0/final_desired_ratio_at_stop.tsv` | `d3c69c995af43953ff9b38aacb4b424df127d0d2e7634140617b4d190f325372` |
| `_david/output/Pareto/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q0/config.json` | `e2d5b6f8a2fc2b79a228eb46cf665cc13813df8572ca8e51f883471f97861120` |
| `_david/output/Pareto/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q0/final_desired_ratio_at_stop.tsv` | `334f744955f957936241f99db499074e4b6e133930d93516f1b07015a3f25ec0` |
| `_david/output/Pareto/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q0/prior.tsv` | `67a47556ac743f7ec11c26debcbfc6232433089fe61b5a87ce5237e9fb1afd26` |
| `_david/output/Pareto/K4_raw/C20/fdef/e10/20261111_0443_p_m0e10r4c20q0/config.json` | `8c29eec1e11ae80697672903e0fd29b757c45d00d668720a98bd232b94793015` |
| `_david/output/Pareto/K4_raw/C20/fdef/e10/20261111_0443_p_m0e10r4c20q0/final_desired_ratio_at_stop.tsv` | `b04e0fc991df22bea130a305f784350a0ea07f014ecbc35a31c10b51031e8789` |
| `_david/output/svk_validation/chembl1993_dnmt1_curated.tsv` | `c510392bd4d037a646a97110b53baf731a1747400ef3145fe1b67a98f1fb7ec4` |
| `_david/output/svk_validation/papyrus_sillywalks_ref.json` | `7809f99b866435e36152fe151eced0516a2f0eb117ea2cd163b30d102302be08` |
| `_david/output/svk_validation/scorecard/all_runs_scorecard.tsv` | `2d50aadfd6fb64622b2f4b95b7c276217fcaf438652dfc5a4bb99d5456e37ad8` |
| `_david/output/with_QED/PRCD/K1_opt/C20/fdef/e10/20261111_0444_p_m1e10r1c20q1/config.json` | `6a86c0ce682a7d4da1a70f6b0df8392eda2c9fe2b38c79f81a3210814bb5d1e9` |
| `_david/output/with_QED/PRCD/K1_opt/C20/fdef/e10/20261111_0444_p_m1e10r1c20q1/final_desired_ratio_at_stop.tsv` | `afdaf2142e10158dd19effceab33b8764e5ec2c121939a2caf7f78b20394b0b0` |
| `_david/output/with_QED/PRCD/K1_raw/C20/fdef/e10/20261111_0450_p_m0e10r1c20q1/config.json` | `716fe1007a8875cf9917bbf9ad3ef6286161cb9e66b7cf0e29ce612af7db59c3` |
| `_david/output/with_QED/PRCD/K1_raw/C20/fdef/e10/20261111_0450_p_m0e10r1c20q1/final_desired_ratio_at_stop.tsv` | `f41f5681fa5ba8b8a7cfcd7721d35a33f838566690317a6729f901f65326ca89` |
| `_david/output/with_QED/PRCD/K4_opt/C20/default/e10/20261116_0113_dp_m1e10q1/config.json` | `4caa64fa74ef2656beafde56063e7810065166151994ed9b7fdd866e5f056b08` |
| `_david/output/with_QED/PRCD/K4_opt/C20/default/e10/20261116_0113_dp_m1e10q1/final_desired_ratio_at_stop.tsv` | `0ee3ff15f93c703aeb38393142648ea35acc3de843b1a0a907b52332a82f68e7` |
| `_david/output/with_QED/PRCD/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q1/config.json` | `ab6e29d6d29c6ef1d005e4ca2acfbbf1741a79ef1d9ea747e83f0cc75cdba904` |
| `_david/output/with_QED/PRCD/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q1/final_desired_ratio_at_stop.tsv` | `f140d574638d6b12497a17efef1fec67968afaaf31a1d80016c5b26c64c3d60a` |
| `_david/output/with_QED/PRCD/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q1/prior.tsv` | `7bc3700bc0bd8f3ed938fabb09125042053c85d1a73b96ae017e54ac36156bce` |
| `_david/output/with_QED/PRCD/K4_opt/C20/oe_mills_dean/e05/20261111_0530_c_e05fos50q1/config.json` | `0add5ce7405d163c889366e9761780ba8ad1fbaa5641eaf10aab23e3961124bc` |
| `_david/output/with_QED/PRCD/K4_opt/C20/oe_mills_dean/e05/20261111_0530_c_e05fos50q1/final_desired_ratio_at_stop.tsv` | `c5470133ad1ce7ebc2cb802bcf600d843a41bc151e889e412c4bb71358a1e4f3` |
| `_david/output/with_QED/PRCD/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q1/config.json` | `8fb252f1b7e87b960045252ef35dbf1ab032fc0949ae04e6b32fcedd3ebadeb4` |
| `_david/output/with_QED/PRCD/K4_raw/C20/default/e10/20261114_0353_dp_m0e10q1/final_desired_ratio_at_stop.tsv` | `3a4abbeb473b5274fad0ad6b3dd8723c3ac7aac04318474043ec75b331275442` |
| `_david/output/with_QED/PRCD/K4_raw/C20/fdef/e10/20261111_0444_p_m0e10r4c20q1/config.json` | `410acf96d5c5de58e7d6b7541a59f034b121683a218f31eb550b0d6a6d96f611` |
| `_david/output/with_QED/PRCD/K4_raw/C20/fdef/e10/20261111_0444_p_m0e10r4c20q1/final_desired_ratio_at_stop.tsv` | `c03975576fa3c6e610ab0650938016b1de2a6d47dd51d6b5689ccc06a307b231` |
| `_david/output/with_QED/WS/K4_opt/C20/default/e02/20261116_0156_dw_m1e02r4c20q1/config.json` | `cbd52e8c7541ba9d5c3a3e8ff2d0e79397ece8fb1c48e90686ea86ac220d9751` |
| `_david/output/with_QED/WS/K4_opt/C20/default/e02/20261116_0156_dw_m1e02r4c20q1/final_desired_ratio_at_stop.tsv` | `74abb3652918d6235abbdd45b5feedb33fcb2b658505b7c6807bd129ad18ffd2` |

### 3.3 Outputs (`sha256_outputs`, 16 pre-existing files + `AGENT_FULL_CONTEXT.md` added on final refresh)
| File Path | SHA-256 |
| :--- | :--- |
| `_david/code/analysis/diversity_audit/results/Diversity_and_Filter_Benchmark_Report.md` | `d73cc13d5705438cfc9ec7cec91ec14ad6a9b99138369ce3e2bdd2b4827f6d95` |
| `_david/code/analysis/diversity_audit/results/Diversity_and_Filter_Benchmark_Report.pdf` | `dfe2a4e75e6aab2d9c6181de9faa200bdf71411881270410f0129b74310af4ac` |
| `_david/code/analysis/diversity_audit/results/figures/fig01_metric_rank_heatmap_and_inversion.png` | `6218868b2f767ca02c56c8de041d979b6c3d2afdc337cfa347bacde2947a9c9c` |
| `_david/code/analysis/diversity_audit/results/figures/fig02_radius_sensitivity_and_speed.png` | `6a6b15ca52260c55f3df8ce8b49493b3e3e7f527c396dd2733c632203055e23e` |
| `_david/code/analysis/diversity_audit/results/figures/fig03_shadowing_and_gate0_calibration.png` | `fabe981fea4cc122d64c295a56b2e006595bac85340941a5ec95fae0b1d11624` |
| `_david/code/analysis/diversity_audit/results/figures/fig04_egcg_ecfp4_blindspot.png` | `9f273e8623b7cf03b8528ea1625357aaf69c7aea3d18a5b4330e606068bbf498` |
| `_david/code/analysis/diversity_audit/results/figures/fig05_campaign_265_class_b_landscape.png` | `73d20860668d98869a08164c470abe59cf2843876d9ab07d63320bbe565d8456` |
| `_david/code/analysis/diversity_audit/results/tables/campaign_265_class_b_factorial.tsv` | `aac138b8632e8e2115f8714f5b5b108132ee65701c18b26afac1d4a5c86b5cb0` |
| `_david/code/analysis/diversity_audit/results/tables/campaign_265_epsilon_transition.tsv` | `942c3e33e4fdd6ce847276c306070f8c05269ede0a374e8fc5ff35dd3e4ef44f` |
| `_david/code/analysis/diversity_audit/results/tables/flagship_ecfp4_blindspot_all_clean.tsv` | `bc214f1ea50135bb5a53fcf5c4637b25fe5b21f82174a755889ccea263e76816` |
| `_david/code/analysis/diversity_audit/results/tables/flagship_top10_vs_true_hops.tsv` | `ecd4c89b19349f7de87f11c0a153b21735530730c55bf13b5789d0a148602ca5` |
| `_david/code/analysis/diversity_audit/results/tables/gate0_and_sillywalks_calibration.tsv` | `f8281184387f7f88dc3bde28ba47f311187b3959dcfd37c04da07b375afce4ca` |
| `_david/code/analysis/diversity_audit/results/tables/metric_spearman_matrix.tsv` | `9c29d34e8fd7fc28fceed984a64ade75663ab5eacfe43f08ecd8df80999d6c47` |
| `_david/code/analysis/diversity_audit/results/tables/runtime_benchmark.tsv` | `a2ec62c457fb15273e3d3dfa8155d4c8c73dfb40866e87f6492327fc200ba5d6` |
| `_david/code/analysis/diversity_audit/results/tables/shadowing_ablation.tsv` | `bf629041714d129070597f3f34c43593e59ceb2dcf5b2fdce8082d7a43e79168` |
| `_david/code/analysis/diversity_audit/results/tables/tier1_12metric_benchmark.tsv` | `a44124e46a1bcec9951b279fe3df6cdcca07cb8f935f6782ae8c569563178bb1` |

---

## 4. Exact Code, SMARTS & Parameter Reference

### Core Implementation Locations
- `_david/code/analysis/scorecard.py`:
  - Lines `50–56`: `_ROTB_SMARTS` (exact RDKit `CalcNumRotatableBonds(..., Strict)` SMARTS):
    `[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])&!$([CD3](=[N+])-!@[#7!D1])&!$([#7!D1]-!@[CD3]=[N+])]-!@[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])]`
  - Lines `57–67`: `_MOTIF_SMARTS`:
    - `catechol`: `[#6;a]([OX2H]):[#6;a]([OX2H])`
    - `ortho_dioxy`: `[#6;a]([OX2]):[#6;a]([OX2])`
    - `pyrogallol`: `[#6;a]([OX2H]):[#6;a]([OX2H]):[#6;a]([OX2H])`
    - `ester`: `[#6][CX3](=O)[OX2][#6]`
    - `chromane`: `[#6]1~[#6]~[#6]~[#6]~2~[#6](~[#6]~1)~[#6]~[#6]~[#6]~[#8]~2`
    - `tetralin`: `c1ccc2c(c1)[CX4][CX4][CX4][CX4]2` (strict saturated carba-chromane; does NOT match aromatic naphthalene)
    - `dihydrobenzofuran`: `c1ccc2c(c1)[CX4][CX4][#8]2`
    - `benzodioxane`: `c1ccc2c(c1)OCCO2`
  - Line `254`: `alien_ecfp4_bit_ratio()` (Papyrus `silly_walks` fraction against `_david/output/svk_validation/papyrus_sillywalks_ref.json`).
  - Line `265`: `unfolded_substructure_count()` (sparse unfolded Morgan radius-2 keys, Özçelik & Grisoni 2025).
  - Line `276`: `sphere_exclusion_clusters(fps, sim_threshold=0.40)` (greedy `#Circles`).
  - Line `294`: `sediv_at_k(fps, k=1000, sim_threshold=0.35, seed=42)` (Thomas et al. 2021 `SEDiv@1k`).
  - Line `456`: `max_consecutive_rotatable_bonds()` (two-pass BFS forest tree diameter in $O(|E|)$).
  - Line `719`: `fast_pareto_ranks_3d()` (exact uncensored $O(N \log^2 N)$ 3D Non-Dominated Sorting).
  - Line `851`: `evaluate_arm()` (Gate-0 + Class A/B split + `#Circles` + 3D HV).
  - Line `2278`: `select_stage1_series()` (pooled `K=4 MMFF94s` Stage-1 series extraction).
- `_david/code/analysis/diversity_audit/`:
  - `audit.py`: `compute_shadowing_ablation()`, `run_full_audit()`, `write_provenance()`, `refresh_provenance()`.
  - `figures.py`: `plot_fig01_heatmap_and_inversion()` through `plot_fig05_campaign_265_class_b()`, `render_all_figures()`.
  - `__main__.py`: CLI flags `--output-root`, `--results-dir`, `--figures-only`, `--refresh-provenance`.

---

## 5. Complete Quantitative Archive (All 6 Calibration Tests)

### 5.1 Test 1 — Full 15-Arm 12-Metric Benchmark (`tables/tier1_12metric_benchmark.tsv`)
| Short Arm | Run ID | Group | Clean Hits | Class B Hits | `Circ_d60` | `Circ_d65` | `Circ_d70` | `TrueHop_d60` | `Bioiso_d60` | `R4_IdMurk` | `R4_ScafSim70` | `R4_GenMurk` | `Sub_clean` | `Sub_truehop` | `Sub_all` | `SEDiv_clean1k_d65` | `SEDiv_all_d65` | `SEDiv_all_d60` | `top_core%` | `HV_clean` | `HV_truehop` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Prior (fdef, M1)` | `20261111_0443_p_m1e10r4c20q1` | `prior` | 258 | 220 | 241 | 232 | 203 | 207 | 36 | 252 | 246 | 229 | 3490 | 3143 | 30055 | 0.8992 | 0.874 | 0.934 | 2.70 | 0.49087 | 0.48887 |
| `Prior (def, M0)` | `20261114_0353_dp_m0e10q0` | `prior` | 230 | 199 | 215 | 204 | 169 | 187 | 29 | 228 | 224 | 203 | 3220 | 2953 | 30055 | 0.8870 | 0.864 | 0.934 | 2.70 | 0.47391 | 0.46262 |
| `★ Flagship (fdef M1 K4 +Q)` | `20261111_0443_p_m1e10r4c20q1` | `flagship` | 2199 | 1953 | 672 | 437 | 253 | 596 | 113 | 1283 | 1030 | 781 | 7682 | 6893 | 17960 | 0.2680 | 0.437 | 0.562 | 3.17 | 0.60539 | 0.53418 |
| `fdef M1 K4 noQ` | `20261111_0443_p_m1e10r4c20q0` | `no_qed` | 1229 | 986 | 451 | 305 | 186 | 394 | 79 | 738 | 616 | 400 | 5089 | 4411 | 16596 | 0.2890 | 0.402 | 0.528 | 7.29 | 0.56939 | 0.53978 |
| `fdef M0 K4 +Q` | `20261111_0444_p_m0e10r4c20q1` | `qed_clean` | 2190 | 1507 | 714 | 507 | 289 | 590 | 154 | 1241 | 1007 | 746 | 7733 | 6548 | 17572 | 0.3040 | 0.445 | 0.582 | 2.85 | 0.58802 | 0.54103 |
| `fdef M0 K4 noQ` | `20261111_0443_p_m0e10r4c20q0` | `no_qed` | 1023 | 936 | 307 | 221 | 134 | 278 | 48 | 580 | 454 | 328 | 4000 | 3626 | 14652 | 0.2180 | 0.364 | 0.475 | 2.31 | 0.58415 | 0.52983 |
| `fdef M1 K1 +Q` | `20261111_0444_p_m1e10r1c20q1` | `k1_trap` | 2097 | 1948 | 649 | 441 | 245 | 600 | 82 | 1242 | 970 | 645 | 6819 | 6399 | 15338 | 0.2710 | 0.410 | 0.536 | 5.29 | 0.56078 | 0.53283 |
| `fdef M0 K1 +Q` | `20261111_0450_p_m0e10r1c20q1` | `k1_trap` | 2092 | 1835 | 628 | 453 | 256 | 553 | 107 | 1471 | 1108 | 787 | 6614 | 6069 | 16519 | 0.2560 | 0.417 | 0.523 | 7.31 | 0.54300 | 0.53304 |
| `def M1 K4 +Q` | `20261116_0113_dp_m1e10q1` | `qed_clean` | 1894 | 1728 | 612 | 430 | 269 | 539 | 94 | 1246 | 957 | 696 | 7145 | 6476 | 20037 | 0.2780 | 0.481 | 0.598 | 5.55 | 0.50467 | 0.49453 |
| `def M1 K4 noQ` | `20261114_0349_dp_m1e10q0` | `no_qed` | 794 | 714 | 315 | 227 | 144 | 277 | 52 | 544 | 450 | 297 | 4165 | 3795 | 15000 | 0.2859 | 0.347 | 0.435 | 17.84 | 0.48238 | 0.48238 |
| `def M0 K4 +Q` | `20261114_0353_dp_m0e10q1` | `qed_clean` | 1914 | 1640 | 603 | 428 | 249 | 538 | 98 | 1140 | 916 | 703 | 7395 | 6654 | 19635 | 0.2610 | 0.486 | 0.596 | 4.43 | 0.52982 | 0.52198 |
| `def M0 K4 noQ` | `20261114_0353_dp_m0e10q0` | `no_qed` | 1381 | 1188 | 469 | 333 | 189 | 411 | 87 | 895 | 737 | 556 | 6198 | 5461 | 21996 | 0.2770 | 0.498 | 0.637 | 4.42 | 0.57294 | 0.51711 |
| `EGCG Copy (collapsed)` | `20261114_0353_dp_m0e05q0` | `collapsed` | 1324 | 92 | 108 | 75 | 49 | 51 | 68 | 247 | 174 | 112 | 2396 | 1081 | 6817 | 0.0680 | 0.121 | 0.155 | 52.89 | 0.65939 | 0.51452 |
| `OE_Mills_Dean (catechol)` | `20261111_0530_c_e05fos50q1` | `other` | 2230 | 698 | 317 | 191 | 104 | 199 | 157 | 951 | 661 | 409 | 5029 | 3092 | 9091 | 0.1230 | 0.179 | 0.266 | 33.62 | 0.62879 | 0.53596 |
| `WS def M1 K4 +Q` | `20261116_0156_dw_m1e02r4c20q1` | `other` | 463 | 428 | 305 | 230 | 165 | 278 | 31 | 372 | 352 | 272 | 3597 | 3387 | 22402 | 0.4968 | 0.595 | 0.745 | 1.23 | 0.47576 | 0.47547 |

### 5.2 Test 1B — Full 12×12 Pairwise Spearman Matrix (`tables/metric_spearman_matrix.tsv`)
| Metric | `Circ_d60` | `Circ_d65` | `Circ_d70` | `TrueHop_d60` | `R4_ScafSim70` | `R4_GenMurk` | `R4_IdMurk` | `Sub_clean` | `Sub_truehop` | `SEDiv_clean1k_d65` | `SEDiv_all_d65` | `Sub_all` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Circ_d60` | 1.0000 | 0.9000 | 0.8000 | 0.9383 | 0.9679 | 0.9464 | 0.9286 | 0.9679 | 0.9107 | -0.1179 | -0.0179 | -0.0483 |
| `Circ_d65` | 0.9000 | 1.0000 | 0.9321 | 0.9401 | 0.8714 | 0.8500 | 0.8107 | 0.8536 | 0.8750 | 0.1429 | 0.2714 | 0.2216 |
| `Circ_d70` | 0.8000 | 0.9321 | 1.0000 | 0.8150 | 0.7750 | 0.7821 | 0.7286 | 0.8036 | 0.8250 | 0.2643 | 0.4536 | 0.4200 |
| `TrueHop_d60` | 0.9383 | 0.9401 | 0.8150 | 1.0000 | 0.9080 | 0.8722 | 0.8686 | 0.8919 | 0.9205 | -0.0322 | 0.1126 | 0.0716 |
| `R4_ScafSim70` | 0.9679 | 0.8714 | 0.7750 | 0.9080 | 1.0000 | 0.9857 | 0.9786 | 0.9214 | 0.8643 | -0.2429 | -0.0357 | -0.0804 |
| `R4_GenMurk` | 0.9464 | 0.8500 | 0.7821 | 0.8722 | 0.9857 | 1.0000 | 0.9643 | 0.9357 | 0.8857 | -0.2571 | 0.0000 | -0.0447 |
| `R4_IdMurk` | 0.9286 | 0.8107 | 0.7286 | 0.8686 | 0.9786 | 0.9643 | 1.0000 | 0.8893 | 0.8321 | -0.3321 | -0.1107 | -0.1430 |
| `Sub_clean` | 0.9679 | 0.8536 | 0.8036 | 0.8919 | 0.9214 | 0.9357 | 0.8893 | 1.0000 | 0.9536 | -0.1107 | 0.0429 | 0.0197 |
| `Sub_truehop` | 0.9107 | 0.8750 | 0.8250 | 0.9205 | 0.8643 | 0.8857 | 0.8321 | 0.9536 | 1.0000 | -0.0393 | 0.1429 | 0.1251 |
| `SEDiv_clean1k_d65` | -0.1179 | 0.1429 | 0.2643 | -0.0322 | -0.2429 | -0.2571 | -0.3321 | -0.1107 | -0.0393 | 1.0000 | 0.7107 | 0.7668 |
| `SEDiv_all_d65` | -0.0179 | 0.2714 | 0.4536 | 0.1126 | -0.0357 | 0.0000 | -0.1107 | 0.0429 | 0.1429 | 0.7107 | 1.0000 | 0.9777 |
| `Sub_all` | -0.0483 | 0.2216 | 0.4200 | 0.0716 | -0.0804 | -0.0447 | -0.1430 | 0.0197 | 0.1251 | 0.7668 | 0.9777 | 1.0000 |

### 5.3 Test 2 — Wall-Clock Runtime Benchmark (`tables/runtime_benchmark.tsv`, Median of 3 Repeats, ms/arm)
| Short Arm | Unique | Clean Hits | `#Circles (0.60)` ms | `#Circles (0.65)` ms | `#Substruct (clean)` ms | `SEDiv@1k (clean)` ms | `R4_ScafSim70` ms | Parse+FP+Silly Pass ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Prior (fdef, M1)` | 4772 | 258 | 9.01 | 7.34 | 25.33 | 9.39 | 9.67 | 6345.36 |
| `Prior (def, M0)` | 4772 | 230 | 3.97 | 3.92 | 14.64 | 3.80 | 4.26 | 1620.03 |
| `★ Flagship (fdef M1 K4 +Q)` | 4580 | 2199 | 520.16 | 599.32 | 612.54 | 83.66 | 1457.25 | 8696.92 |
| `fdef M1 K4 noQ` | 4635 | 1229 | 56.41 | 29.55 | 82.96 | 28.84 | 58.56 | 3206.92 |
| `fdef M0 K4 +Q` | 4458 | 2190 | 241.68 | 150.85 | 213.01 | 52.99 | 305.83 | 4458.43 |
| `fdef M0 K4 noQ` | 4581 | 1023 | 26.70 | 19.24 | 66.58 | 20.00 | 40.03 | 6101.09 |
| `fdef M1 K1 +Q` | 4427 | 2097 | 178.49 | 116.84 | 170.89 | 35.26 | 229.46 | 1462.79 |
| `fdef M0 K1 +Q` | 4580 | 2092 | 126.82 | 83.72 | 114.66 | 26.24 | 281.62 | 3171.62 |
| `def M1 K4 +Q` | 4505 | 1894 | 319.28 | 125.29 | 165.08 | 43.99 | 346.02 | 2154.46 |
| `def M1 K4 noQ` | 4390 | 794 | 20.99 | 14.65 | 47.71 | 16.97 | 35.27 | 1855.11 |
| `def M0 K4 +Q` | 4583 | 1914 | 103.77 | 67.19 | 113.42 | 23.85 | 202.37 | 1752.16 |
| `def M0 K4 noQ` | 4633 | 1381 | 69.54 | 40.91 | 94.80 | 30.42 | 117.39 | 1672.28 |
| `EGCG Copy (collapsed)` | 3715 | 1324 | 6.41 | 4.73 | 86.25 | 5.12 | 3.40 | 1478.89 |
| `OE_Mills_Dean (catechol)` | 3828 | 2230 | 67.43 | 38.50 | 194.93 | 19.77 | 174.37 | 1374.58 |
| `WS def M1 K4 +Q` | 4802 | 463 | 13.55 | 10.75 | 26.60 | 11.46 | 16.63 | 2087.13 |
| **15-Arm Median** | **4580** | **1381** | **67.43** | **38.50** | **94.80** | **23.85** | **117.39** | **2087.13** |

### 5.4 Test 3 — Greedy `#Circles` Shadowing Ablation (`tables/shadowing_ablation.tsv`)
| Short Arm | `Desired==1` Unique | Unfilt Centers | Dirty Centers Rejected | Dirty % | Dirty Centers Shadowing Clean | Surviving Clean Centers | Filter-First Series | Net Series Lost | Lost % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Prior (fdef, M1)` | 646 | 585 | 350 | 59.83 | 7 | 235 | 241 | 6 | 2.49 |
| `Prior (def, M0)` | 640 | 575 | 371 | 64.52 | 14 | 204 | 215 | 11 | 5.12 |
| `★ Flagship (fdef M1 K4 +Q)` | 3082 | 1079 | 446 | 41.33 | 218 | 633 | 672 | 39 | 5.80 |
| `fdef M1 K4 noQ` | 4053 | 1362 | 997 | 73.20 | 418 | 365 | 451 | 86 | 19.07 |
| `fdef M0 K4 +Q` | 3173 | 1216 | 549 | 45.15 | 213 | 667 | 714 | 47 | 6.58 |
| `fdef M0 K4 noQ` | 3990 | 1073 | 825 | 76.89 | 339 | 248 | 307 | 59 | 19.22 |
| `fdef M1 K1 +Q` | 3108 | 1024 | 417 | 40.72 | 198 | 607 | 649 | 42 | 6.47 |
| `fdef M0 K1 +Q` | 3261 | 1089 | 511 | 46.92 | 250 | 578 | 628 | 50 | 7.96 |
| `def M1 K4 +Q` | 2664 | 1016 | 428 | 42.13 | 167 | 588 | 612 | 24 | 3.92 |
| `def M1 K4 noQ` | 3836 | 1029 | 757 | 73.57 | 281 | 272 | 315 | 43 | 13.65 |
| `def M0 K4 +Q` | 2709 | 965 | 398 | 41.24 | 152 | 567 | 603 | 36 | 5.97 |
| `def M0 K4 noQ` | 3609 | 1455 | 1054 | 72.44 | 339 | 401 | 469 | 68 | 14.50 |
| `EGCG Copy (collapsed)` | 3551 | 313 | 220 | 70.29 | 105 | 93 | 108 | 15 | 13.89 |
| `OE_Mills_Dean (catechol)` | 3406 | 434 | 151 | 34.79 | 115 | 283 | 317 | 34 | 10.73 |
| `WS def M1 K4 +Q` | 1943 | 1074 | 800 | 74.49 | 174 | 274 | 305 | 31 | 10.16 |

### 5.5 Test 4 — Gate-0 & `silly_walks` Calibration (`tables/gate0_and_sillywalks_calibration.tsv`)
| Short Arm / External Ref | Unique | `PAINS_A+B` % | `BRENK` % | Strict `rotb > 3` % | `SillyWalks > 10%` % | `alien p50` | `alien p90` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Prior (fdef, M1)` | 4772 | 4.55 | 37.62 | 20.39 | 9.95 | 0.0000 | 0.1000 |
| `Prior (def, M0)` | 4772 | 4.55 | 37.62 | 20.39 | 9.95 | 0.0000 | 0.1000 |
| `★ Flagship (fdef M1 K4 +Q)` | 4580 | 2.66 | 12.10 | 7.49 | 11.81 | 0.0204 | 0.1087 |
| `fdef M1 K4 noQ` | 4635 | 13.46 | 32.21 | 16.09 | 8.80 | 0.0222 | 0.0962 |
| `fdef M0 K4 +Q` | 4458 | 3.01 | 13.10 | 8.70 | 9.33 | 0.0000 | 0.0976 |
| `fdef M0 K4 noQ` | 4581 | 5.41 | 42.48 | 31.65 | 8.93 | 0.0377 | 0.0976 |
| `fdef M1 K1 +Q` | 4427 | 3.82 | 12.76 | 7.05 | 8.00 | 0.0000 | 0.0928 |
| `fdef M0 K1 +Q` | 4580 | 3.32 | 14.91 | 10.52 | 10.92 | 0.0204 | 0.1053 |
| `def M1 K4 +Q` | 4505 | 4.11 | 15.14 | 7.08 | 12.25 | 0.0196 | 0.1091 |
| `def M1 K4 noQ` | 4390 | 30.89 | 27.63 | 10.82 | 7.20 | 0.0185 | 0.0883 |
| `def M0 K4 +Q` | 4583 | 3.08 | 13.81 | 6.50 | 12.48 | 0.0200 | 0.1111 |
| `def M0 K4 noQ` | 4633 | 9.97 | 34.17 | 18.61 | 13.60 | 0.0351 | 0.1111 |
| `EGCG Copy (collapsed)` | 3715 | 22.31 | 40.86 | 1.43 | 3.96 | 0.0192 | 0.0732 |
| `OE_Mills_Dean (catechol)` | 3828 | 1.04 | 10.48 | 2.69 | 7.52 | 0.0339 | 0.0909 |
| `WS def M1 K4 +Q` | 4802 | 6.10 | 34.49 | 35.05 | 15.12 | 0.0244 | 0.1167 |
| `ChEMBL DNMT1 Actives (curated TSV)` | 282 | 2.13 | 67.73 | 64.18 | 1.06 | 0.0000 | 0.0455 |

### 5.6 Test 5 — Flagship `ECFP4 < 0.30` Blind Spot (`tables/flagship_top10_vs_true_hops.tsv`)
- Full clean set (`tables/flagship_ecfp4_blindspot_all_clean.tsv`): `2,199` rows → `Class_B_True_Hop`: `1,953` (`MACCS` med `0.3099`, max `0.4915`), `Class_A_Bioisostere`: `246` (`MACCS` med `0.4715`, max `0.8056`); explicit EGCG-lineage motif matches: `99` (`42` chromanes); `MACCS >= 0.50`: `118`; `GenMurk >= 0.55`: `99`; `ECFP4` min/med/max: `0.0482 / 0.1205 / 0.2800`.

| Group | Rank | Canonical SMILES | `ROCS` | `QED` | `SA_raw` | `ECFP4` | `MACCS` | `GenMurk` | Class |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Reference_EGCG` | 0 | `C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O` | 2.0000 | 0.2115 | 3.7398 | 1.0000 | 1.0000 | 1.0000 | `Reference_EGCG` |
| `Overall_Top10` | 1 | `COc1ccc(C2(O)Oc3ccccc3CC2OC(=O)c2ccccc2)cc1` | 1.3243 | 0.7036 | 3.0541 | 0.2222 | 0.8056 | 1.0000 | `Class_A_Bioisostere` |
| `Overall_Top10` | 2 | `COc1ccc(C2Oc3cc(OC)ccc3CC2OCC2CCCC2)cc1` | 1.2575 | 0.7224 | 3.0153 | 0.2113 | 0.5909 | 0.4857 | `Class_A_Bioisostere` |
| `Overall_Top10` | 3 | `COc1ccc(C2(NC(=O)C3CC(O)C(O)C3)CCc3ccccc3C2)cc1` | 1.1822 | 0.7596 | 3.5253 | 0.1139 | 0.5094 | 0.3636 | `Class_A_Bioisostere` |
| `Overall_Top10` | 4 | `COc1cc(C2Nc3ccccc3C(=O)N2NC(=O)c2ccc(F)cc2)ccc1O` | 1.1821 | 0.6163 | 2.7877 | 0.1707 | 0.4154 | 0.5789 | `Class_A_Bioisostere` |
| `Overall_Top10` | 5 | `COc1cc(C2Oc3ccc(C)cc3CC2OC(=O)Nc2ccc3c(c2)OCO3)ccc1O` | 1.1749 | 0.5944 | 3.2226 | 0.2750 | 0.5273 | 0.5641 | `Class_A_Bioisostere` |
| `Overall_Top10` | 6 | `COc1ccc(C2Oc3ccccc3C2C(=O)Nc2ccc(F)cc2)cc1` | 1.1355 | 0.7315 | 2.7237 | 0.1757 | 0.4510 | 0.4615 | `Class_A_Bioisostere` |
| `Overall_Top10` | 7 | `COc1cc(C(=O)NC2CCCCC2c2ccccc2)cc(F)c1O` | 1.1350 | 0.8822 | 2.8156 | 0.2027 | 0.4074 | 0.6875 | `Class_A_Bioisostere` |
| `Overall_Top10` | 8 | `COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1` | 1.1151 | 0.6976 | 1.8093 | 0.1013 | 0.2632 | 0.3421 | `Class_B_True_Hop` |
| `Overall_Top10` | 9 | `O=C(NC(C(=O)C1CCCCC1)c1ccccc1)c1ccccc1Cl` | 1.1048 | 0.8234 | 2.4454 | 0.1111 | 0.2157 | 0.4000 | `Class_B_True_Hop` |
| `Overall_Top10` | 10 | `COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1` | 1.0979 | 0.8251 | 2.3284 | 0.1125 | 0.2899 | 0.3846 | `Class_B_True_Hop` |
| `Class_B_Top10` | 1 | `COc1ccc(C2Nc3ccccc3C(=O)N2NC(=O)c2ccc3c(c2)OCO3)cc1` | 1.1465 | 0.6770 | 2.8319 | 0.1807 | 0.4242 | 0.4773 | `Class_B_True_Hop` |
| `Class_B_Top10` | 2 | `COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1` | 1.1151 | 0.6976 | 1.8093 | 0.1013 | 0.2632 | 0.3421 | `Class_B_True_Hop` |
| `Class_B_Top10` | 3 | `O=C(NC(C(=O)C1CCCCC1)c1ccccc1)c1ccccc1Cl` | 1.1048 | 0.8234 | 2.4454 | 0.1111 | 0.2157 | 0.4000 | `Class_B_True_Hop` |
| `Class_B_Top10` | 4 | `COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1` | 1.0979 | 0.8251 | 2.3284 | 0.1125 | 0.2899 | 0.3846 | `Class_B_True_Hop` |
| `Class_B_Top10` | 5 | `CC(c1ccccc1)C(NC(=O)c1ccc(F)c(F)c1)c1ccc(F)cc1` | 1.0827 | 0.6428 | 2.6754 | 0.1233 | 0.2000 | 0.3947 | `Class_B_True_Hop` |
| `Class_B_Top10` | 6 | `O=C(NC(Cc1ccccc1)C(=O)N1CCCCC1)c1cncc(Br)c1` | 1.0695 | 0.8146 | 2.4613 | 0.1125 | 0.1449 | 0.3846 | `Class_B_True_Hop` |
| `Class_B_Top10` | 7 | `COc1ccc(C2Nc3ccccc3C(=O)NC2CCc2ccccc2)cc1OC` | 1.0678 | 0.6326 | 3.0388 | 0.1139 | 0.4561 | 0.3810 | `Class_B_True_Hop` |
| `Class_B_Top10` | 8 | `COc1cc(C2CCc3ccccc3N=C(c3ccc(C)cc3)O2)ccc1O` | 1.0640 | 0.6602 | 2.8398 | 0.1625 | 0.4898 | 0.3125 | `Class_B_True_Hop` |
| `Class_B_Top10` | 9 | `COc1ccccc1NC(=O)C(OC(=O)c1ccc(F)cc1)c1ccc(F)cc1` | 1.0637 | 0.6219 | 2.3030 | 0.1233 | 0.4000 | 0.3750 | `Class_B_True_Hop` |
| `Class_B_Top10` | 10 | `COc1ccc(CC(NC(=O)c2cccc(C)c2)c2cccc(Cl)c2)cc1` | 1.0578 | 0.6248 | 2.2464 | 0.1111 | 0.2800 | 0.3947 | `Class_B_True_Hop` |

### 5.7 Test 6 — Full 265-Run Campaign Factorial & $\varepsilon$ Phase Transition
#### Factorial Breakdown (`tables/campaign_265_class_b_factorial.tsv`)
| Scheme | `color_ff` | `include_qed` | Runs | Med Clean Series | Max Clean Series | Med Class B Series | Max Class B Series | Med `HV_3D` (Class B) | Max `HV_3D` (Class B) | Sum Pooled Rank-1 | Med `rotb > 3` % | Med `silly` % |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PRCD` | `fdef` | `True` | 56 | 187.0 | 750 | 151.5 | 675 | 0.5563 | 0.6137 | **77** | 2.85 | 6.36 |
| `PRCD` | `default` | `True` | 20 | 154.0 | 612 | 103.5 | 539 | 0.5309 | 0.5756 | 0 | 1.54 | 5.77 |
| `WS` | `fdef` | `False` | 21 | 371.0 | 482 | 341.0 | 462 | 0.4930 | 0.5264 | 0 | 23.98 | 15.04 |
| `PRCD` | `fdef` | `False` | 56 | 46.5 | 522 | 32.5 | 453 | 0.5180 | 0.5831 | 1 | 20.77 | 4.96 |
| `WS` | `default` | `True` | 24 | 336.5 | 459 | 309.0 | 440 | 0.4581 | 0.4818 | 0 | 21.90 | 16.38 |
| `WS` | `default` | `False` | 25 | 340.0 | 475 | 313.0 | 435 | 0.4558 | 0.4994 | 0 | 20.70 | 16.04 |
| `WS` | `oe_mills_dean` | `True` | 3 | 337.0 | 469 | 319.0 | 417 | 0.4567 | 0.4602 | 0 | 19.58 | 19.59 |
| `WS` | `fdef` | `True` | 21 | 352.0 | 472 | 325.0 | 416 | 0.5001 | 0.5323 | 0 | 24.33 | 14.51 |
| `PRCD` | `default` | `False` | 20 | 30.5 | 469 | 12.5 | 411 | 0.4737 | 0.5333 | 0 | 2.20 | 6.40 |
| `WS` | `oe_mills_dean` | `False` | 3 | 301.0 | 387 | 280.0 | 352 | 0.4428 | 0.4806 | 0 | 19.51 | 16.88 |
| `PRCD` | `oe_mills_dean` | `True` | 8 | 125.5 | 317 | 67.0 | 215 | 0.5314 | 0.5572 | 0 | 0.82 | 4.78 |
| `PRCD` | `oe_mills_dean` | `False` | 8 | 18.0 | 111 | 11.5 | 73 | 0.4562 | 0.5415 | 0 | 3.38 | 6.51 |

#### `PRCD fdef +QED` Exploration Phase Transition (`tables/campaign_265_epsilon_transition.tsv`)
| $\varepsilon$ | Runs | Med Clean Series | Med Class B Series | Max Class B Series | Med `HV_3D` (Class B) | Max `HV_3D` (Class B) | Med Top Fused Core % | Max Top Fused Core % | Med Strict `rotb > 3` % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | 16 | 65.0 | 50.5 | 84 | 0.5635 | 0.6137 | 24.52 | 84.33 | 1.46 |
| `0.02` | 12 | 114.0 | 86.0 | 166 | 0.5634 | 0.6126 | 27.10 | 82.60 | 1.02 |
| `0.05` | 16 | 286.5 | 216.0 | 291 | 0.5543 | 0.5994 | 12.29 | 59.71 | 3.05 |
| `0.10` | 12 | 663.5 | 588.0 | 675 | 0.5340 | 0.5465 | 3.92 | 8.49 | 8.46 |

---

## 6. Bugs, Algorithmic Traps & Methodology Corrections Caught During Pre-Research

1. **Greedy `#Circles` Shadowing Trap:** Clustering before Gate-0 destroys `5.8%–19.2%` of valid clean series and wastes `34.8%–76.9%` of Stage-2 centers. Fixed permanently by enforcing Gate-0 → `#Circles` → retain all members.
2. **`SEDiv@1k` Sparse-Set Denominator Inversion:** Dividing by $\min(|S|, 1000)$ ranks `Prior` #1 and `WS` #3 above `Flagship` (#10) even on clean hits ($\rho = -0.1179$). Demoted strictly to auxiliary collapse check on `all 5k`.
3. **Sidechain-Spam & Core-Inflation Traps:** `OE_Mills_Dean` inflates `#Substructures (clean)` (`5,029`) and `R4_IdMurk` (`951`) despite `33.6%` fused-core lock-in; `EGCG Copy` ties `Prior` on `R4_IdMurk` (`247` vs. `252`).
4. **`ECFP4 < 0.30` De-Hydroxylated EGCG Blind Spot:** Deleting 8 phenolic `-OH` groups collapses ECFP4 while preserving chromane/tetralin cores (`GenMurk = 1.000`). Closed via Class A vs. Class B (`¬lineage ∧ MACCS < 0.50 ∧ GenMurk < 0.55`).
5. **Naive vs. Strict Consecutive Rotatable Bonds Bug (Fixed in `scorecard.py`):** Naive rotatable-bond SMARTS + DFS overcounted rigid amides/esters and branched stars, inflating Flagship floppy chains from `7.49%` to `45.4%`. Replaced by exact RDKit `Strict` SMARTS + two-pass BFS forest tree diameter (`0 / 14,154` mismatches against RDKit).
6. **`os.fork()` Multi-Threaded Deadlock & Spawn Timeout in `tests.py`:** Fixed by setting `DRUGEX_MP_CONTEXT=spawn` at top of `_david/code/tests.py` and raising `StartMethod` `check_pool(timeout=90.0)`.
7. **`PriorCacheTests` Implicit Default Regression:** User edited `_david/code/config.py` changing `Config.color_ff` default `"default" → "fdef"`; fixed `PriorCacheTests.test_key_depends_only_on_prior_affecting_axes` to pass `color_ff="default"` explicitly and compare via `dataclasses.replace()`.
8. **`write_provenance` External `/tmp` Path Error:** Added `_rel_label()` fallback in `diversity_audit/audit.py` so `write_provenance()` handles output dirs outside `PROJECT_ROOT` cleanly.
9. **`md_to_pdf.py` External `.md` Path Guard:** Patched `bakalarska_prace/papers/scripts/md_to_pdf.py:828-830` with `pdf_path.is_relative_to(PAPERS_DIR)` so Markdown files outside `bakalarska_prace/papers/` render PDFs seamlessly.

---

## 7. Literature Grounding & Local File Map (`bakalarska_prace/papers/`)

- **Primary Diversity & Evaluation Literature (Local Copies):**
  - Renz, Luukkonen, & Klambauer (2024) *JCIM* (`#Circles`): `bakalarska_prace/papers/PDF/01_read_core/Diverse_Hits_in_De_Novo_Molecule_Design_Circles.pdf` + `full_text_md/Diverse_Hits_in_De_Novo_Molecule_Design_Circles.md` + unfiled SI `bakalarska_prace/papers/ci4c00519_si_001.pdf` (`d = 0.70` sensitivity).
  - Xie et al. (2023) *ICLR* (`#Circles` origin): `full_text_md/How_Much_Space_Has_Been_Explored_Circles.md` + unfiled PDF `bakalarska_prace/papers/62_how_much_of_the_chemical_space.pdf`.
  - Thomas et al. (2021) *J. Cheminf.* (`SEDiv@1k`): unfiled PDF `bakalarska_prace/papers/s13321-021-00516-0.pdf`.
  - Loeffler et al. (2024) *J. Cheminf.* (REINVENT 4 scaffold metrics): `full_text_md/REINVENT_4_Modern_AI_Driven_Generative_Molecule_Design.md`.
  - Özçelik & Grisoni (2025) *J. Cheminf.* (`#Substructures`): `PDF/SI/How_Evaluation_Choices_Distort_Generative_Drug_Discovery_SI.pdf` + `full_text_md/`.
  - Note: The 3 newly dropped PDFs (`ci4c00519_si_001.pdf`, `62_how_much_of_the_chemical_space.pdf`, `s13321-021-00516-0.pdf`) are intentionally left untouched at `bakalarska_prace/papers/` root pending user filing cleanup.

---

## 8. Open Items & Heads-Ups for Next Sessions

1. **18 Multi-Seed MetaCentrum Verification Jobs (Running/Queued on `q_1d`, Release `3f9b3c7cf1f2`):**
   - `p_m1e10r4c10q1_s{43..46}` (`26282189`, `26282190`, `26282191`, `26282193`)
   - `p_m1e10r4c20q1_s{43..46}` (`26282195`, `26282197`, `26282198`, `26282199`)
   - `p_m1e10r1c10q1_s{43..46}` (`26282202`, `26282207`, `26282208`, `26282210`)
   - `t_m1e10r4c20q1_s{42..44}` (`PRTD K4`, `26282211`, `26282212`, `26282213`)
   - `t_m1e10r1c10q1_s{42..44}` (`PRTD K1`, `26282214`, `26282217`, `26282218`)
   - Once complete, pull and re-run `scorecard --preset all` + `--preset flagship` to replace single-seed Tier-1 comparisons with multi-seed CIs.
2. **Gentle Config Audit Note (`_david/code/config.py`):** User recently updated defaults to `epochs=100`, `n_eval=500`, `epsilon=0.1`, `scheme="PRCD"`, `color_ff="fdef"`, while `include_qed` remains `False` (and upstream read-only `SequenceExplorer` hardcodes per-epoch evaluation size to `100` unless explicitly overridden). Confirm whether `include_qed=True` should also become the default before submitting future default-config jobs.
3. **Human Verification Required:** All outputs in `_david/code/analysis/diversity_audit/results/` remain `human_verified: false` until David Kolář reviews `Diversity_and_Filter_Benchmark_Report.pdf` and signs off on the locked thresholds.
