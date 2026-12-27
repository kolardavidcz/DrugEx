> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Final Conformer Engine & Reference-Selection Lock-In (Rounds 1–6 Consensus)

- **Date:** 2026-12-27 · **Status:** **UNANIMOUS `CONSENSUS_LOCKED`** (`Team RDKit ETKDGv3` + `Team CDPKit CONFORGE`) · **Verification:** `ruff check _david` clean + **`85 / 85` unit tests PASS**.
- **Scope:** Locks the exact **single production `CONFORGE` RL specification** (`CF_Best_Ref × CF_Best_Cand`) and the **strongest honest unminimized `ETKDGv3` control arm** (`ETKDG_SP_1.0xRP`) prior to any MetaCentrum RL runs.

---

## 1. Executive Decision Summary

After six adversarial debate rounds backed by four controlled empirical studies (`N = 1,000` Platinum Diverse RMSD, `N = 500` Platinum Diverse TFD + RMSD + 3D ROCS `ComboT_fdef`, the `Prior p90` + wet-lab `NMNAT2` selectivity guardrail, and the balanced `2 × 2` `CONFORGE Default` vs. `Systematic Best` candidate tie-breaker plus cold-process isolation checks), both advocates converged unanimously:

1. **Single Production `CONFORGE` Arm (`CF_Best_Ref × CF_Best_Cand`):** Retire `CF_Def_Cand` and retire custom `Boltz_KMed_*` selectors. Matched **`CONFORGE Systematic Best`** (`sampleAngleTolRanges = True`) everywhere strictly beats both `Default × Default` and mixed `Best × Default` across crystal recovery, EGCG basin purity, multi-query self-recovery & decoy selectivity, flexible timeouts, and steric clashes — at only **`~1.10–1.25×`** cold end-to-end RL wall-time overhead relative to `CF_Def_Cand` (and still far faster than `ETKDGv3`).
2. **Upgraded Pure `ETKDGv3` Control Arm (`B0 = ETKDG_SP_1.0xRP`):** Replace `ETKDG_Butina_1.0xRP` with **`ETKDG_SP_1.0xRP`** (unminimized `ETKDGv3` coordinates ranked by single-point `MMFF94s(NoEstat)` [fallback `UFF` SP] + greedy `1.0 × RMSD_pred`). It stays 100% unminimized (matching `ETKDGv3` candidates without geometry drift) while significantly beating `ETKDG_Butina_1.0xRP` on `N = 1,000` Platinum (`p = 3.8e-07`), `N = 500` TFD + RMSD + 3D ROCS (`p < 4e-4`), and EGCG `K = 1, 2`.
3. **Force Field & `RMSD_pred` Locked to Benchmarked Standards:**
   - Lock **`MMFF94S_RTOR_NO_ESTAT`** (Seidel et al., 2023 `[BENCHMARKED OUTCOME]` and CDPKit's built-in systematic default). Reject `MMFF94S_RTOR_XOOP_NO_ESTAT` — direct parameter inspection proved `XOOP` raises sulfonamide N out-of-plane `k_oop` from `0.00 → 0.15`, artificially flattening pyramidal sulfonamide nitrogens (`0 / 57` changes on nitrogen-free EGCG).
   - Keep **`1.0 × RMSD_pred`** (Bolton et al., 2011 Eq. 5; Kim et al., 2013 `[BENCHMARKED OUTCOME]` — Undermind verified no newer 2D formula has replaced it through 2026) applied via **two-stage post-filtering** (`0.3 Å` pool → greedy symmetry-aware `GetBestRMS >= 1.0 × RMSD_pred`), NOT CDPKit's native C++ `minRMSD = RMSD_pred` (which diverged by `0.72 Å` on EGCG and `1.92 Å` median across 9 queries).

---

## 2. Locked Production Specifications (Exact Parameter Table)

| Stage / Parameter | **Primary Candidate Arm: `CF_Best × CF_Best`** | **Control Arm (`B0`): `ETKDG_SP_1.0xRP`** | Grounding Tag |
| :--- | :--- | :--- | :--- |
| **Force field** | `ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT` (`strictForceFieldParam = False` on generator + `fragmentBuildSettings`, logged) | Unminimized `ETKDGv3` coordinates; single-point `MMFF94s(NoEstat)` (fallback `UFF` SP) for reference ranking only | Seidel 2023 `[BENCHMARKED OUTCOME]`; McNutt 2023 `[BENCHMARKED PARAMETER]` |
| **Reference pool generation** | `sampleAngleTolRanges = True` (**real C++ property**), `minRMSD = 0.3 Å`, `energyWindow = 15.0 kcal/mol`, `maxNumOutputConformers = 200`, `timeout = 20_000 ms` | `M = 250` unpruned `ETKDGv3` (`pruneRmsThresh = -1.0`, `useRandomCoords = True` fallback) | Seidel 2023 `[BENCHMARKED PARAMETER]`; Riniker & Landrum 2015 `[BENCHMARKED OUTCOME]` |
| **Reference selection (`K ≤ 4`)** | Stereo-verify → sort ascending by `CONFORGE` energy → greedy symmetry-aware heavy-atom `GetBestRMS >= 1.0 × RMSD_pred`, keep up to `K = 4` (auto-shrinks on rigid queries) | Stereo-verify → sort ascending by SP `MMFF94s(NoEstat)` energy → greedy symmetry-aware heavy-atom `GetBestRMS >= 1.0 × RMSD_pred`, keep up to `K = 4` | Bolton 2011 / Kim 2013 `[BENCHMARKED OUTCOME]`; McNutt 2023 `[BENCHMARKED PARAMETER]` |
| **RL candidate generation** | Persistent per-worker `ConformerGenerator`: **`sampleAngleTolRanges = True`**, `minRMSD = 0.5 Å`, `energyWindow = 15.0 kcal/mol`, `C = 20 / isomer`, `max_isomers = 4`, `timeout = 20_000 ms` | `ETKDGv3`, `pruneRmsThresh = 0.5 Å`, `C = 20 / isomer`, `max_isomers = 4`, `useRandomCoords = True` retry on 0-conf fail | McNutt 2023 Fig. 7 `[BENCHMARKED PARAMETER]`; Bolton 2011 `[BENCHMARKED PARAMETER]`; `task-13467` |
| **On `0`-conformer failure (`~1%`)** | **Recommended: score `0.0` + log CDPKit `ReturnCode`** (preserves engine purity & matches `_david/code/AGENTS.md` Hard Invariant #5; optional note: Team CONFORGE suggested `ETKDGv3` fallback, which risks cross-engine score bias) | Score `0.0` after `useRandomCoords = True` retry | `_david/code/AGENTS.md` Hard Invariant #5 |
| **3D ROCS alignment** | `rdShapeAlign(color_ff="fdef", opt_param=0.5)` with `_canonicalize_conformer_deterministic` (`SO(3)` full `(x, y, z)` sign resolution) | Identical | Live `rl/scorers/rocs.py` |

---

## 3. Why Matched `CF_Best × CF_Best` Won Every Decision Gate

### A. Bioactive Crystal Pose Recovery (`N = 500` Platinum Diverse, `K = 4`)
From [`platinum_experimental_tfd_rocs/REPORT.md`](file:///home/kolar/DrugEx/_david/results/studies/conformer/platinum_experimental_tfd_rocs/REPORT.md) (`497 / 500` valid `CONFORGE`, `500 / 500` `ETKDGv3`):
- `CF_Best_1.0xRP` significantly outperformed `CF_Def_1.0xRP` on both heavy-atom RMSD (`0.745` vs. `0.799 Å`, paired Wilcoxon `p = 0.037`) and 3D ROCS `ComboT_fdef` (`1.490` vs. `1.445`, `p = 0.037`), hitting `99.1% ≤ 1.0 Å` on rigid ligands (`0.267 Å` med) and `#1` on intermediate ligands (`0.778 Å` med), at `0.70 s/mol` (`5.7×` faster than `ETKDGv3 M = 50`).
- Custom `Boltz_KMed_*` selectors delivered **zero significant gain** over `CF_Best_1.0xRP` on RMSD (`p = 0.13–0.92`) or ROCS (`p = 0.33–0.87`) and were formally retired in favor of parsimony.
- Among unminimized `ETKDGv3` selectors, `ETKDG_SP_1.0xRP` beat `ETKDG_Butina_1.0xRP` on TFD, RMSD, and 3D ROCS across every `K` (`p < 4e-4` at `K = 4`; `p = 3.8e-07` on `N = 1,000` Platinum).

### B. EGCG Basin Purity & Clean `NMNAT2` Wet-Lab Enrichment (`T_ambig` & `T2u` Excluded)
From [`prior_selectivity_guardrail/raw_scores.jsonl`](file:///home/kolar/DrugEx/_david/results/studies/conformer/prior_selectivity_guardrail/raw_scores.jsonl) (`n = 99` clean all / `36` active; `n = 87` clean potent / `20` potent) and [`conforge_cand_best_vs_default/REPORT.md`](file:///home/kolar/DrugEx/_david/results/studies/conformer/conforge_cand_best_vs_default/REPORT.md):
- `CF_Best_Ref` puts **`4 / 4` (`100%`)** EGCG reference poses into the experimental `C2`-equatorial basin (`≤ 3.6 kcal/mol`), whereas `CF_Def_Ref` and `ETKDG_SP_1.0xRP` admit `+11.6 kcal/mol` `C2`-axial clutter at `K = 4`.
- At `K = 4`, **`CF_Best_Ref × CF_Best_Cand`** achieved the lowest `Prior p90` (`0.7596` vs. `0.7692` `Def × Def`), highest `Self − p90` (`+1.2404`), highest clean `NMNAT2` AUC (`0.5891` vs. `0.5644` `Def × Def` and `0.5653` `ETKDG_SP`), and `+0.033–0.040` higher clean potent-500nM AUC (`0.6410` vs. `0.6082` `Def × Def` and `0.6007` `ETKDG_SP`).

### C. Engine Symmetry, Clashes, Timeouts & True Cold-Process Speed
From [`conforge_cand_best_vs_default/REPORT.md`](file:///home/kolar/DrugEx/_david/results/studies/conformer/conforge_cand_best_vs_default/REPORT.md) + cold-process audits (`task-13558`, `task-13575`):
- **Mixing breaks symmetry:** Pairing `CF_Best_Ref × CF_Def_Cand` collapsed 9-query `Mean Self` from `2.0000 → 1.8678` (`Self − p90`: `+1.1279 → +1.0020`, `−0.126` penalty). Matching **`CF_Best_Ref × CF_Best_Cand`** restored `Mean Self = 2.0000` while lowering `Prior p90` below `Def × Def` (`0.8721` vs. `0.8839`).
- **Genuine steric-clash & timeout wins (verified in cold processes):** Sampling torsion tolerance ranges (`sampleAngleTolRanges = True`) relieves rigid-tree clashes, cutting severe all-atom clashes (`< 0.70 × sum vdW`) from **`38.4% → 24.8%`** (`Prior_200`), **`26.7% → 14.7%`** (`Prior_75_Flexible`), and **`25.0% → 16.0%`** in cold-process `PriorFlex_25` (`25/25` vs. `24/25` success; **`0` vs. `2–3` timeouts**).
- **Honest cold-process speed cost:** Isolated cold generation (`task-13558`) is `1.51×` slower on flexible decoys (`3.09` vs. `2.05 s/mol`) and `3.0×` slower on `NMNAT2_35` (`0.49` vs. `0.16 s/mol`), **but because `rdShapeAlign` takes `~3.2–3.5 s/mol`**, total end-to-end RL wall-time overhead is only **`~10–25%`** (and still much faster than `ETKDGv3`).

---

## 4. Mandatory Guardrails Before Promoting `CONFORGE` Over `ETKDG_SP_1.0xRP` in RL

Both advocates jointly require three guardrails when implementing and testing `CF_Best × CF_Best` in `_david/code/rl/`:
1. **Production API & Determinism Hygiene:** Use the real C++ property `s.sampleAngleTolRanges = True`, reuse one persistent `ConformerGenerator` per worker, add a unit test verifying batch-order determinism and bounded worker RSS under CDPKit's `FragmentConformerCache`, and log per-epoch `0`-conf failure + `strictForceFieldParam = False` fallback counts.
2. **Closed-Loop Clash & Strain Verification:** Because raw `CF_Best_Cand` still shows `3.0%` heavy-atom `< 0.70` contacts on prior molecules, monitor heavy-atom clashes (`< 0.70`), relaxed `MMFF94s(D=78.4)` `Jain (2023) UB_95` conformational strain, and symmetric 3-ruler (`ETKDG` + `MMFF94s` + `CONFORGE`) post-RL scoring on final leads.
3. **Controlled 3-Seed RL Promotion Gate (MetaCentrum):** Run a controlled 3-seed RL comparison (`CF_Best × CF_Best` vs. `ETKDG_SP_1.0xRP`) and promote `CONFORGE` as the thesis default only if it clears seed noise on cross-ruler 3D quality / desired ratio **or** achieves `≥ 1.5×` wall-clock speedup at tied quality and zero clash/strain inflation.

---

## 5. Conclusion

The six-round literature audit and empirical campaign settled all four conformer design questions cleanly without ad-hoc complexity. Both advocates rejected over-engineered clustering (`Boltz_KMed_*`), rejected `XOOP` nitrogen over-flattening, rejected mismatched `Best × Default` engine pairs, and converged on two crisp, reproducible, peer-reviewed protocols: **`CF_Best_Ref × CF_Best_Cand`** (`MMFF94S_RTOR_NO_ESTAT`, `sampleAngleTolRanges = True`, `1.0 × RMSD_pred` two-stage reference pruning) as the single `CONFORGE` production candidate and **`ETKDG_SP_1.0xRP`** as the upgraded pure `ETKDGv3` baseline. No further non-RL conformer micro-studies are warranted; the next meaningful decision gate is wiring these two protocols cleanly into `_david/code/rl/` and comparing them in a controlled 3-seed RL ablation on MetaCentrum.
