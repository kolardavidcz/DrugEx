> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Final 2×2 CONFORGE Candidate-Mode Tie-Breaker (`Default` vs. `Systematic Best`)

- **Date:** 2026-12-27 23:43 · **Wall time:** `27.83 min` · **Real C++ property verified:** `s.sampleAngleTolRanges` (`False` vs. `True`).
- **End-to-end (`gen + rdShapeAlign`) CPU on `105` `NMNAT2` compounds (`7` unique EGCG ref poses):** `CF_Def_Cand = 3.548 s/mol` vs. `CF_Best_Cand = 3.824 s/mol` (**ratio `1.08×`**, paired Wilcoxon `p = 7.46e-01`).
- **Native C++ `minRMSD = RMSD_pred` vs. `0.3 Å + greedy RMSD_pred` (`K=4`) max RMSD difference:** EGCG `0.7193 Å`, 9 prior queries median `1.9169 Å` (max `2.7964 Å`).

## 1. Speed, Emitted Conformers, Timeouts & Steric Clashes

> [!WARNING]
> **Warm `FragmentConformerCache` timing caveat in the `t_gen` column below:** Because each worker ran `CF_Def_Cand` immediately before `CF_Best_Cand` on the same molecule inside the same process, `CF_Def_Cand` paid cold ring-fragment generation while `CF_Best_Cand` hit CDPKit's process-wide `FragmentConformerCache`. In **separate cold processes** (`task-13558` & `task-13575`, zero shared cache), true generation times reverse to match Seidel et al. (2023):
> - **`NMNAT2_35` (cold):** `CF_Def_Cand = 0.164 s/mol` (`0` TO) vs. `CF_Best_Cand = 0.492 s/mol` (`3.0×` slower gen, `0` TO) — **only `~1.10×` slower end-to-end** once `rdShapeAlign` (`~3.2–3.5 s/mol`) is included.
> - **`PriorFlex_25` (cold):** `CF_Def_Cand = 2.046 s/mol` (`2` TO, `24/25` ok, **`25.0%`** severe all-atom clashes) vs. `CF_Best_Cand = 3.089 s/mol` (`1.51×` slower gen, **`0` TO**, **`25/25` ok**, **`16.0%`** severe all-atom clashes).
> Thus the **timeout reduction and `−9` to `−13.6` pp steric-clash drop are 100% genuine**; only the raw `t_gen` column below reflects shared fragment caching.

| Cohort | Candidate Mode | `N` | Mean Confs | `t_gen` (s) | Timeouts | Fails | `All <0.70` (H+Hvy) | `All <0.78` | **`Heavy <0.70`** |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Prior_200_All` | `CF_Def_Cand` | `200` | `16.84` | `2.5414` | `17` | `2` | `38.4%` | `77.8%` | **`4.0%`** |
| `Prior_200_All` | `CF_Best_Cand` | `200` | `17.55` | `1.8868` | `14` | `2` | `24.8%` | `63.6%` | **`3.0%`** |
| `Prior_75_Flexible` | `CF_Def_Cand` | `75` | `20.88` | `2.9507` | `3` | `0` | `26.7%` | `72.0%` | **`1.3%`** |
| `Prior_75_Flexible` | `CF_Best_Cand` | `75` | `21.33` | `2.5523` | `0` | `0` | `14.7%` | `52.0%` | **`1.3%`** |
| `NMNAT2_105` | `CF_Def_Cand` | `105` | `8.09` | `0.3318` | `0` | `0` | `14.3%` | `58.1%` | **`0.0%`** |
| `NMNAT2_105` | `CF_Best_Cand` | `105` | `9.30` | `0.0695` | `0` | `0` | `11.4%` | `65.7%` | **`0.0%`** |

## 2. EGCG `2 × 2` Matrix (`100` Balanced Stratified Prior Decoys + Clean `NMNAT2` [`T_ambig` & `T2u`-excluded], `K = 4`)

| Reference | Candidate | `Prior mean` | **`Prior p90`** | `EGCG Self` | **`Self − p90`** | `Z_self` | **`NMNAT2 AUC (clean)`** | **`AUC_pot (clean)`** | `BEDROC(20)` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CF_Def_Ref` | `CF_Def_Cand` | `0.6837` | **`0.7692`** | `2.0000` | **`+1.2308`** | `15.46` | **`0.5644`** | **`0.6082`** | `0.2405` |
| `CF_Def_Ref` | `CF_Best_Cand` | `0.6796` | **`0.7664`** | `2.0000` | **`+1.2336`** | `15.21` | **`0.5454`** | **`0.5888`** | `0.2120` |
| `CF_Best_Ref` | `CF_Def_Cand` | `0.6562` | **`0.7606`** | `2.0000` | **`+1.2394`** | `15.49` | **`0.5886`** | **`0.6455`** | `0.1998` |
| `CF_Best_Ref` | `CF_Best_Cand` | `0.6526` | **`0.7596`** | `2.0000` | **`+1.2404`** | `15.43` | **`0.5891`** | **`0.6410`** | `0.1936` |

## 3. Multi-Query `2 × 2` Matrix (`9` Stratified Prior Queries × `44` Balanced Stratified Prior Decoys, `K = 4`)

| Reference | Candidate | **`Prior p90`** | **`Mean Self`** | **`Self − p90`** | **`Z_self`** | `Rank-1` (`max`) |
|:---|:---|---:|---:|---:|---:|---:|
| `CF_Def_Ref` | `CF_Def_Cand` | **`0.8839`** | **`2.0000`** | **`+1.1161`** | **`11.02`** | `100%` (`#1`) |
| `CF_Def_Ref` | `CF_Best_Cand` | **`0.8837`** | **`1.9155`** | **`+1.0319`** | **`9.97`** | `100%` (`#1`) |
| `CF_Best_Ref` | `CF_Def_Cand` | **`0.8658`** | **`1.8678`** | **`+1.0020`** | **`10.28`** | `100%` (`#1`) |
| `CF_Best_Ref` | `CF_Best_Cand` | **`0.8721`** | **`2.0000`** | **`+1.1279`** | **`11.11`** | `100%` (`#1`) |
