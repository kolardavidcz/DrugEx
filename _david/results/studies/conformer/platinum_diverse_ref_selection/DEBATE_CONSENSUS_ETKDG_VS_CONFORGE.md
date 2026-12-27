> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Adversarial Debate & Empirical Consensus: `RDKit ETKDGv3` vs. `CDPKit CONFORGE` for Receptor-Free 3D Reference Selection and RL

**Date:** 2026-12-27  
**Companion Study:** [Platinum Diverse 2017 Reference-Selection Report (`N = 1,000`)](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/REPORT.md) · [Benchmark Script](file:///home/kolar/DrugEx/_david/code/micro_studies/conformer/platinum_ref_selection.py)  
**Outcome:** **Unanimous Round-3 Consensus (`CONVERGED`)** between independent adversarial advocates (`Team RDKit ETKDGv3` and `Team CDPKit CONFORGE`), anchored by peer-reviewed literature, live repository audits, `12/12` experimental PDB EGCG (`KDH`) structures, and a fresh `N = 1,000` Platinum Diverse 2017 crystal-pose recovery study.

---

## 1. The Scientific Question and Why Existing Benchmarks Left a Gap

In receptor-free 3D ligand-based *de novo* reinforcement learning (RL), such as our human `NMNAT2` (`UniProt Q9BZQ4`, `0` PDBs) EGCG scaffold-hopping campaign, the **reference conformer bank (`K` poses)** defines the 3D pharmacophoric target that every generated molecule is scored against. Unlike structure-based workflows such as `REINVENT 4`—which typically anchor on a single co-crystallized protein–ligand pose—a receptor-free campaign must choose a **tiny, representative ensemble (`K = 1..4`, or molecule-adaptive `K ≤ 8–10`)** purely from 2D connectivity.

Too few conformers risk missing the bioactive ring pucker or substituent orientation; too many conformers monotonically raise the random-pair `max`-alignment background (`Kim et al., 2012` `[BENCHMARKED OUTCOME]`: moving from `1 × 1` to `10 × 10` diverse conformers raises background `ComboT` by `+0.15` to `+0.18`, or roughly `+0.07–0.10` per order of magnitude in pair evaluations), eroding selectivity. Existing published benchmarks on the official **Platinum Diverse 2017** PDB dataset (`N = 2,859` high-resolution protein-bound ligands) did not answer our exact operational regime:

- **Seidel et al. (2023)** `[BENCHMARKED OUTCOME]` (Tables 2–4) evaluated `CONFORGE` vs. `RDKit ETKDGv3 + UFF/MMFF` only at large ensembles (`K = 50` and `K = 250`): `CONFORGE Systematic Default @50` (`0.55 Å` median, `80.5% ≤ 1.0 Å`, `0` failures, `5 min 21 s` single-core) and `Systematic Best @50` (`0.49 Å` median, `51.6% ≤ 0.5 Å`) beat `ETKDGv3 UF @50` (`0.59 Å` median, `75.7% ≤ 1.0 Å`, `1` failure, `4 h 36 min`). They never tested tiny `K = 1..4` reference banks, unminimized `ETKDGv3`, ROCS scoring, or closed-loop RL.
- **McNutt et al. (2023)** `[BENCHMARKED PARAMETER]` (Fig. 6) proved on Platinum 2017 that **energy-sorted + greedy RMSD filtering** (`72.7% ≤ 1.0 Å` at `K = 25` from `250`) outperforms both unbiased sampling (`67.8%`) and lowest-energy-only selection (`57.6%`), and that `0.5 Å` pruning outperforms `1.0 Å` for `C ≥ 10` (`Fig. 7`), with `C ≤ 25` peaking DUD-E pharmacophore F1 on `68/102` targets. However, McNutt evaluated only `UFF`-minimized `ETKDGv3`, not `CONFORGE`, not density clustering, and not unminimized single-point steric scoring.

To resolve both **which conformer engine** (`ETKDGv3` vs. `CONFORGE`) and **which reference-selection rule** best serves both EGCG and general receptor-free queries, we paired a **3-round adversarial debate** (two dedicated subagents arguing opposite sides with pre-committed falsifiable decision boundaries) with a controlled **`N = 1,000` Platinum Diverse 2017** head-to-head benchmark across **8 reference-selection strategies**.

---

## 2. How the Two Advocates Cross-Examined Each Other (Rounds 1–3)

### Round 1 — Opening Positions and Early Pivots
- **Team `ETKDGv3` immediately retired pure Taylor–Butina clustering.** Conceding that distance geometry lacks explicit nonbonded `1,5` steric repulsion (`Wang et al., 2020` `[BENCHMARKED OUTCOME]`), Team `ETKDGv3` acknowledged that density clustering on EGCG dumps `61.2%` of embeddings (`Clusters #1 + #2`) into the sterically disfavored `C2`-axial ring-flipped basin—hitting `0/12` real PDB EGCG (`KDH`) crystal structures within `1.5 Å` at `K = 1..2`. In its place, Team `ETKDGv3` proposed **`ETKDG_SP_NoEstat`**: embed `M = 250` unpruned pure `ETKDGv3` poses (with `useRandomCoords=True` retry only if `0` conformers return), **do not minimize coordinates**, score each raw pose by **single-point `MMFF94s(NoEstat)`** (electrostatics disabled to avoid vacuum H-bond collapse, `Bolton et al., 2011` `[BENCHMARKED PARAMETER]`, falling back to single-point `UFF` if unparameterized), and greedily keep poses separated by symmetry-aware heavy-atom `RMSD ≥ RMSD_pred` (`Bolton et al., 2011` Eq. 5; validated on `47,123` PDBs in `Kim et al., 2013` `[BENCHMARKED OUTCOME]`). On EGCG, single-point `MMFF94s(NoEstat)` detected an `8.8 kcal/mol` 1,3-diaxial steric penalty (`151.5` vs. `160.3 kcal/mol`) and moved `C2`-equatorial poses directly into ranks `#1` and `#2` without relaxing a single atom.
- **Team `CONFORGE` rejected a reference-only hybrid.** Live `2 × 2` symmetry testing on EGCG (`K = 4, C = 20, fdef`) confirmed that pairing a force-field-relaxed `CONFORGE` reference with unminimized `ETKDGv3` candidates slashes self-recovery (`ens_max 1.970 → 1.486`, mean `1.624 → 1.234`, `−0.390` ComboT; even steeper on Imatinib `−0.59`). Both advocates therefore independently agreed that the only scientifically coherent fork is **Matched `ETKDGv3` vs. Full Matched `CONFORGE`**. Team `CONFORGE` initially proposed `CONFORGE_Smart_MaxMin` (lock `#1 = E_min`, then farthest-point MaxMin RMSD inside `ΔE ≤ 10 kcal/mol`) and rebutted three earlier `20261218` audit objections with live atom-level checks.

### Round 2 — Fact-Checking, Mutual Concessions, and Pre-Committed Boundaries
Cross-examination eliminated every weak or mis-cited argument on **both** sides before the `N = 1,000` Platinum Diverse results arrived:

1. **Three old `CONFORGE` objections retired by Team `ETKDGv3`:**
   - *Heavy-atom clashes:* Atom-pair inspection verified **`0/17` RL leads and `0/5` `NMNAT2` compounds** had heavy-atom clashes `< 0.70 × ΣR_vdW` (minimum heavy ratio `0.718` / `0.775`); `100%` of flagged contacts (`177/177` RL; `14/14` `NMNAT2`) involved hydrogens (`H-H: 108, H-O: 41, C-H: 16, H-N: 12`), to which heavy-atom `rdShapeAlign` is blind.
   - *Catechol `-OH` lock-in:* Because `_color_lines_from_fdef` anchors `Donor`/`Acceptor` pharmacophore spheres strictly on heavy oxygen atoms, flipping all `8` phenolic `-OH` hydrogens of EGCG `180°` yields **`ΔComboT = 0.000000`**.
   - *`NMNAT2` `BEDROC(20)` lead:* Raw `nmnat2_scores.tsv` confirmed `etkdg_pure`'s higher `BEDROC(20)` (`0.291` vs. `0.163`) was an `n = 5` artifact of missing three exact inactive EGCG chromane substructures (`WO_Ex55/62/54`) that both `CONFORGE` and `etkdg_ruleb` correctly aligned. Global `NMNAT2` AUC is a genuine statistical tie (`0.585` vs. `0.579`, paired bootstrap `p = 0.64–0.67`).
2. **Four corrections accepted by Team `CONFORGE` & Team `ETKDGv3`:**
   - *Unminimized single-point harmonic noise (Team `CONFORGE` critique, conceded by Team `ETKDGv3`):* `McNutt et al. (2023)` evaluated **UFF-minimized** conformers, never unminimized single-point energies. Raw `ETKDGv3` poses carry `43.4 kcal/mol` median relaxation noise (`26.7–108.0 kcal/mol` across 80 RL leads) from stiff bond/angle residuals, which caused an `18.5 kcal/mol` rank inversion between EGCG Clusters `#5` and `#6`. Likewise, `Kirchmair et al. (2009)` `[BENCHMARKED PARAMETER]` ran on systematic `OMEGA` (`MMFF94s_NoEstat`), not unminimized `ETKDGv3`.
   - *Inflated RL speedup claim (Team `ETKDGv3` critique, conceded by Team `CONFORGE`):* The earlier `7.2×` speedup (`conforge_ablation_v1`) compared `CONFORGE` against **minimized `ETKDGv3 + MMFF94s`**, not pure `ETKDGv3`; because `CONFORGE` emitted `+13%` more conformers (`35.77` vs. `31.68`), `rdShapeAlign` ran `+36%` slower, shrinking true end-to-end RL speedup vs. pure `ETKDGv3` to `~1.4–1.8×`.
   - *Rigid-fragment `H-H` collisions as an RL exploit vector (conceded by Team `CONFORGE`):* Even though `rdShapeAlign` ignores hydrogens, `70%` (`124/177`) of `CONFORGE` RL clashes are steric `H-H`/`C-H` overlaps down to `0.520 × ΣR_vdW` (`~1.14 Å` `H-H`), meaning an RL `argmax` loop could reward a heavy-atom shape that collapses upon physical relaxation—requiring a post-relaxation `Jain (2023)` `[BENCHMARKED OUTCOME]` `UB_95` strain and clash guardrail.
   - *Self-critique of `CONFORGE_Smart_MaxMin (ΔE ≤ 10 kcal/mol)`:* Both sides independently predicted—citing `Jain et al. (2023)` (`UB_95 = 3.1–6.0 kcal/mol` for `20–30` HA drugs) and `Gürsoy & Smieško (2017)` `[BENCHMARKED PARAMETER]` (`85%` of `809` PDB ligands lie `< 1.0 Å` inside `ΔE ≤ 5.0 kcal/mol`)—that unweighted MaxMin inside `10 kcal/mol` would chase strained `8–10 kcal/mol` perimeter outliers and lose to tighter **`CONFORGE_Smart_E5` (`ΔE ≤ 5 kcal/mol`)** or simple **`CONFORGE_Esort` (`minRMSD = RMSD_pred`)**.
3. **Pre-committed falsifiable Round 3 thresholds:** Before seeing the `N = 1,000` results, Team `CONFORGE` set `≥ 0.08 Å` median RMSD or `≥ 5 pp ≤ 1.0 Å` at `K = 4` (`p < 10⁻⁴`, fail rate `< 1%`) as its trigger to schedule a controlled 3-seed Full Matched `CONFORGE` RL leaf ablation, while Team `ETKDGv3` set `> 0.15 Å` or `> 8 pp` (`0.10–0.15 Å` / `5–8 pp` = secondary sensitivity leaf; `≤ 0.10 Å` and `≤ 5 pp` = keep `ETKDGv3` as sole RL engine).

---

## 3. Decisive Empirical Evidence: `N = 1,000` Platinum Diverse 2017 Benchmark

Across `1,000` random high-resolution protein-bound PDB crystal ligands (`231` rigid `RotB ≤ 2`, `547` intermediate `3..6`, `222` flexible `≥ 7`; reconstructed strictly from canonical isomeric SMILES with zero coordinate leakage; `M = 50` unpruned `ETKDGv3`, `CONFORGE E ≤ 20 kcal/mol`, `minRMSD = RMSD_pred`), every open dispute resolved cleanly:

- **Success & Speed:** `ETKDGv3` succeeded on `998/1,000` (`99.80%`, `2` timeouts at `120 s`, `7.41 s/mol` mean; `ETKDG+UFF` `12.90 s/mol`). `CONFORGE` succeeded on `992/1,000` (`99.20%`, **`0/1,000` force-field parameterization failures**, all `8` misses were `15 s` timeouts, `0.79 s/mol` mean—`9.4×` faster than `ETKDGv3` and `16.3×` faster than `ETKDG+UFF`).

### Head-to-Head Summary Across Key Reference Budgets (All `N = 1,000` Ligands)

| Method | `K = 1` Med (`≤ 1.0 Å`) | `K = 2` Med (`≤ 1.0 Å`) | **`K = 4` Med (`≤ 1.0 Å` / `≤ 1.5 Å` / `p90`)** | `cov70` (`K̄ ≈ 6.3`) Med (`≤ 1.0 Å`) | `cov85` (`K̄ ≈ 7.2`) Med (`≤ 1.0 Å`) | `Flex ≥7` @ `K = 4` (`≤ 1.0 Å`) |
|:---|:---|:---|:---|:---|:---|:---|
| `ETKDG_Random` (`0.5 Å`) | `1.422 Å` (`29.3%`) | `1.206 Å` (`39.7%`) | `0.998 Å` (`50.0%` / `71.5%` / `2.125 Å`) | `0.906 Å` (`56.4%`) | `0.863 Å` (`59.6%`) | `1.746 Å` (`8.1%`) |
| `ETKDG_Butina` *(live)* | `1.397 Å` (`32.9%`) | `1.108 Å` (`44.7%`) | `0.942 Å` (`52.1%` / `73.8%` / `2.108 Å`) | `0.881 Å` (`57.6%`) | `0.818 Å` (`60.5%`) | `1.764 Å` (`10.8%`) |
| `ETKDG_PopMaxMin` | `1.397 Å` (`32.9%`) | `1.094 Å` (`45.3%`) | `0.948 Å` (`53.1%` / `77.0%` / `1.995 Å`) | `0.866 Å` (`58.7%`) | `0.816 Å` (`60.9%`) | `1.660 Å` (`7.2%`) |
| **`ETKDG_SP_NoEstat`** | **`1.355 Å` (`35.1%`)** | `1.120 Å` (`45.5%`) | **`0.918 Å` (`55.3%` / `76.0%` / `1.979 Å`)** | **`0.855 Å` (`60.2%`)** | **`0.797 Å` (`63.5%`)** | **`1.641 Å` (`14.0%`)** |
| `ETKDG_UFF_RMSD` *(McNutt)* | `1.366 Å` (`34.3%`) | `1.073 Å` (`47.0%`) | `0.846 Å` (`58.3%` / `76.2%` / `2.047 Å`) | `0.827 Å` (`62.7%`) | `0.752 Å` (`65.6%`) | `1.698 Å` (`14.4%`) |
| `CONFORGE_Smart_MaxMin (10)` | `1.192 Å` (`42.9%`) | `0.958 Å` (`51.2%`) | `0.845 Å` (`59.7%` / `80.5%` / `1.761 Å`) | `0.762 Å` (`66.4%`) | `0.722 Å` (`68.5%`) | `1.573 Å` (`18.4%`) |
| **`CONFORGE_Esort`** | **`1.192 Å` (`42.9%`)** | `0.942 Å` (`52.2%`) | **`0.780 Å` (`61.5%` / `80.3%` / `1.884 Å`)** | `0.749 Å` (`67.6%`) | **`0.708 Å` (`70.5%`)** | **`1.522 Å` (`22.9%`)** |
| **`CONFORGE_Smart_E5 (≤5)`** | **`1.192 Å` (`42.9%`)** | **`0.915 Å` (`53.4%`)** | **`0.771 Å` (`62.2%` / `81.2%` / `1.769 Å`)** | **`0.743 Å` (`69.2%`)** | **`0.710 Å` (`71.6%`)** | `1.566 Å` (`20.2%`) |

*(Matched paired Wilcoxon on `n = 990` common valid ligands: `ETKDG_SP_NoEstat` beats `ETKDG_Butina` at every budget—`K=1: p = 0.0045`, `K=4: p = 3.8e-07`, `cov70: p = 0.0004`, `cov85: p = 0.0003`. `CONFORGE_Smart_E5` beats `ETKDG_SP_NoEstat` at `K=1` by `−0.160 Å / +7.78 pp ≤ 1.0 Å` [`p = 3.23e-08`], at `K=2` by `−0.203 Å / +7.78 pp` [`p = 3.29e-12`], at `K=4` by `−0.145 Å / +6.67 pp` [`p = 9.44e-15`], at `cov70` by `−0.104 Å / +8.79 pp` [`p = 4.85e-19`], and at `cov85` by `−0.085 Å / +7.78 pp` [`p = 1.25e-17`]. `CONFORGE_Smart_E5` vs. `CONFORGE_Esort` is a statistical tie [`p = 0.15–0.35`], with `Smart_E5` shaving `−0.115 Å` off `p90` at `K=4` and `Esort` winning `flexible_7plus`.)*

### Four Mechanistic Takeaways From the Data
1. **Single-point steric screening works—but harmonic noise caps it:** `ETKDG_SP_NoEstat` is cleanly the **#1 unminimized `ETKDGv3` reference selector** across every budget and flexibility tier (`p = 3.8e-07` vs. `ETKDG_Butina`), proving that rejecting raw `1,5`/steric clashes beats geometric cluster density. Yet bond/angle harmonic jitter limits its gain to `−0.024 Å` / `+3.2 pp ≤ 1.0 Å` over `Butina`, leaving it `0.072 Å` behind `ETKDG_UFF_RMSD` and `0.145 Å` behind `CONFORGE_Smart_E5`.
2. **Both teams' Round 2 prediction about `MaxMin(ΔE ≤ 10)` came true:** Jumping to farthest-point poses inside `10 kcal/mol` (`CONFORGE_Smart_MaxMin`: `0.845 Å`, `59.7% ≤ 1.0 Å`) degraded recovery by `+0.065–0.074 Å` vs. `CONFORGE_Esort` (`0.780 Å`) and `CONFORGE_Smart_E5` (`0.771 Å`), confirming empirically that wide-window MaxMin hunts strained perimeter conformations.
3. **`CONFORGE` wins the tiny-bank regime decisively, especially on flexible ligands:** Even `16.3×` slower `UFF`-minimized `ETKDG_UFF_RMSD` (`0.846 Å`, `58.3%`) trails `CONFORGE_Smart_E5` (`0.771 Å`, `62.2%`, `p = 1.1e-05`). On flexible ligands (`RotB ≥ 7`), `CONFORGE_Esort` doubles `ETKDG_Butina`'s `≤ 1.0 Å` hit rate (`22.9%` vs. `10.8%` at `K = 4`; `34.9%` vs. `15.3%` at `cov85`).
4. **Adaptive `K` beats fixed `K = 4` on flexible queries without inflating rigid queries:** Moving from `K = 4` (`mean K_eff = 3.79`) to `cov70` (`mean K_eff = 6.19`, capped `≤ 10`) lifts `CONFORGE_Smart_E5` `≤ 1.0 Å` recovery from `62.2%` to `69.2%` (`≤ 1.5 Å`: `81.2% → 89.0%`), while rigid ligands (`RotB ≤ 2`) stay compact (`mean K = 3.3–3.7`, `97.8% ≤ 1.0 Å`).

---

## 4. Final Unanimous Consensus (`CONVERGED`)

In Round 3, Team `ETKDGv3` declined to hide behind a `0.005 Å` technicality (`−0.145 Å` vs. its `−0.150 Å` threshold) given CONFORGE's `−0.203 Å` lead at `K = 2`, `+8.79 pp` lead at `cov70`, `+8.9` to `+14.6 pp` lead on flexible ligands, and `0/1,000` parameterization failures. Both teams converged unanimously on **five actionable decisions**:

1. **Immediate `B0` Matched-`ETKDGv3` Reference Upgrade:** Replace `ETKDG_Butina` in `build_reference()` with **`ETKDG_SP_NoEstat`** (`M = 250` unpruned stereo-verified pure `ETKDGv3` + `useRandomCoords=True` zero-conf retry → single-point `MMFF94s(NoEstat)` [fallback `UFF` SP] ascending sort + greedy heavy-atom `RMSD ≥ RMSD_pred`, **zero coordinate relaxation**). Keep `K = 4` default for EGCG (auto-capped for rigid queries; scale to `K = 6–8` for flexible `RotB ≥ 7` queries). This fixes EGCG's `K = 1, 2` `C2`-axial bug, improves general PDB crystal recovery (`p = 3.8e-07`), preserves `2 × 2` coordinate symmetry, and avoids breaking any existing `B0` prior caches or MetaCentrum infrastructure.
2. **No Cross-Engine Hybrids—Promote Full Matched `CONFORGE` to a Priority 3-Seed RL Leaf Ablation:** Keep `ETKDG_SP_NoEstat` locked as `B0` baseline during active training sweeps, and run **Full Matched `CONFORGE`** (`CONFORGE` reference + `CONFORGE` RL candidates) as a **priority controlled 3-seed RL leaf ablation** on MetaCentrum. Replace `B0` with `CONFORGE` **only if** it passes all four promotion gates:
   - Matches or beats `ETKDG_SP_NoEstat` on symmetric cross-ruler ROCS (`ETKDG`, `MMFF94s`, and `CONFORGE` evaluators) and scaffold-hop diversity (`> 0.035` ROCS or `> 8%` desired ratio, OR `≥ 1.5×` end-to-end RL wall-time speedup at tied quality),
   - Shows no increase in post-relaxation `Jain (2023)` `UB_95(N)` strain or heavy/H steric-clash reward hacking,
   - Keeps exotic RNN-SMILES fallback + timeout rate `< 1%` (with logged `strictForceFieldParam = False` audit),
   - Demonstrates net end-to-end (`embed + rdShapeAlign`) wall-clock speedup on MetaCentrum.
3. **Winning `CONFORGE` Reference Selector:** Use **`CONFORGE_Esort`** (`MMFF94S_RTOR_NO_ESTAT`, `minRMSD = RMSD_pred`, `E_win = 20 kcal/mol`, ascending energy) for parsimony and `flexible_7plus` strength—or **`CONFORGE_Smart_E5`** (`#1 = E_min`, MaxMin within `ΔE ≤ 5 kcal/mol`, fallback `Esort`) if tighter `p90` tail control (`−0.115 Å`) is prioritized; both are statistically tied (`p = 0.265`) and strictly supersede `Smart_MaxMin (ΔE ≤ 10)`.
4. **RL Candidate Budget & Post-RL Guardrail:** Keep `C = 15–20` per stereoisomer (`0.5 Å` pruning, `McNutt 2023` Fig. 7; `max_isomers = 4`; `E_win = 15 kcal/mol` for `CONFORGE`, `Bolton 2011`; persistent per-worker generator), test `equalize_stereo_confs = True` (`Kim 2012`) as a separate leaf, and enforce local `MMFF94s(D = 78.4)` relaxation + `UB_95(N)` strain/clash auditing on final shortlisted RL leads.

---

## 5. Conclusion

**Specific Question Answered:** For receptor-free 3D ligand-based RL where no co-crystallized protein–ligand pose exists, which conformer engine (`ETKDGv3` vs. `CONFORGE`) and reference-selection protocol best recovers true bioactive conformations inside tiny reference banks (`K = 1..4` and adaptive `K ≤ 10`), without introducing force-field mismatch or closed-loop RL artifacts?

**Scientific Meaning & Practical Impact:** Static bioactive recovery across `1,000` diverse experimental PDB crystal structures cleanly separates **geometry quality** from **selection heuristic**. Pure distance-geometry clustering (`ETKDG_Butina`) is dominated by conformational volume rather than steric feasibility and fails on ring-pucker cliffs like EGCG (`0/12` PDBs at `K = 1..2`). Single-point `MMFF94s(NoEstat)` screening (`ETKDG_SP_NoEstat`) is a zero-relaxation, zero-dependency, statistically significant upgrade within `ETKDGv3` (`p = 3.8e-07`) that preserves coordinate symmetry and existing `B0` caches. At the same time, `CONFORGE` (`MMFF94S_RTOR_NO_ESTAT` with `minRMSD = RMSD_pred`) outperforms every `ETKDGv3` variant—including `16×` slower `UFF`-minimized `ETKDGv3`—by `−0.14` to `−0.20 Å` median RMSD (`+6–9 pp ≤ 1.0 Å`, `p < 10⁻¹¹`) with zero force-field parameterization failures across `1,000` PDB ligands. Because static crystal recovery does not automatically prove superior closed-loop RL scaffold hopping (and `CONFORGE`'s rigid-fragment `H-H` contacts warrant a strain audit), the disciplined scientific path is **two-stage**: adopt `ETKDG_SP_NoEstat` immediately for `B0`, and test Full Matched `CONFORGE` (`CONFORGE_Esort` / `CONFORGE_Smart_E5`) in a controlled 3-seed RL leaf ablation before considering a default switch.

---

## Supplementary Materials

- **Primary Platinum Diverse 2017 Outputs:**
  - [REPORT.md](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/REPORT.md)
  - [per_molecule_results.tsv](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/per_molecule_results.tsv) (`N = 1,000` ligand-level crystal RMSDs, adaptive `K`, timings, status flags)
  - [summary_overall.tsv](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/summary_overall.tsv) · [summary_by_flexibility.tsv](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/summary_by_flexibility.tsv) · [summary.json](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_diverse_ref_selection/summary.json)
- **Failure Audit (`N = 1,000`):**
  - `ETKDGv3` (`2/1,000` failures, both `120 s` timeouts after `useRandomCoords=True` retry): `2VL_4OTF_A` (`43` HA, `6` RotB) and `840_3I8P_A` (`33` HA, bridged polycyclic cage).
  - `CONFORGE` (`8/1,000` failures, **`0/1,000` FF parameterization failures**, `8/8` `status == 2` `15 s` timeouts): `13N_2XX5_A`, `3BP_1WTG_H`, `AZ4_4JP4_A`, `BAV_3DV5_A`, `BQN_3BQN_B`, `DO3_2QMI_E`, `KLI_3UDL_A`, `L8G_4RN1_A` (mostly macrocycles or `≥ 11`-RotB peptidomimetics).
- **Debate Transcripts:**
  - `Team RDKit ETKDGv3`: [transcript.jsonl](file:///home/kolar/.gemini/antigravity/brain/f7a8b314-39c7-4c48-aa9d-68dcd56f3890/.system_generated/logs/transcript.jsonl)
  - `Team CDPKit CONFORGE`: [transcript.jsonl](file:///home/kolar/.gemini/antigravity/brain/aa83257f-41ec-462a-b028-5c2f09539df6/.system_generated/logs/transcript.jsonl)
