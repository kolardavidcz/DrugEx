> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

> [!WARNING] CITATION & METHODOLOGY AUDIT FLAGS (`2026-12-25`) — STALE PRE-CLEANUP SNAPSHOT
> Generated from retired `20261111` `MMFF94s` runs using purged `consec_rotb ≤ 3`, hard `¬BRENK` (`~10%` false rejects on real `NMNAT2` actives), unbenchmarked `silly_walks ≤ 10%` (`Thomas 2022 [C-]`), superseded `#Circles`, and unflagged Stage-2 `AiZynthFinder` (`0.45` sensitivity = `55%` false negatives per `Skoraczyński 2023 [B]`). Do not cite verbatim; see [`../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md`](../studies/literature_audit/AI_UNREVIEWED_CITATION_AND_CODE_WEAKSPOTS_AUDIT.md).

# Stage-1 Clean Post-Processing & Stage-2 Handoff Summary

## Architecture (Clean Two-Stage Design)
1. **Gate-0 Fast MedChem Pre-Filter (prevents dirty-center `#Circles` shadowing):**
   `Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` ∧ `silly_walks ≤ 10% (05.5++_combined_set_without_stereochemistry.tsv.xz: 288,195 mols / 176,262 unfolded ECFP4 keys)`.
2. **Topology-Aware EGCG Separation:**
   - **Class B (True Topological Hops):** `¬(chromane | tetralin | dihydrobenzofuran | benzodioxane | chromane_bioisostere [6,6-benzofused aliphatic C/N/O/S: THQ, benzomorpholine/dihydrobenzoxazine, THQX, dihydroquinazolinone])` ∧ `MACCS(EGCG) < 0.50` ∧ `GenMurk(EGCG) < 0.55`.
   - **Class A (De-PAINSed EGCG / Brancale-Class NMNAT2 Bioisosteres & Close-Graph Hops):** Clean hits retaining an EGCG-lineage or 6,6-benzofused aliphatic core, or `MACCS ≥ 0.50` / `GenMurk ≥ 0.55`.
3. **Pareto-First `#Circles` (`ECFP4 < 0.4`) with Full Cluster Retention:**
   Exact uncensored 3D NDS (`ROCS`, `SA`, `QED`) runs inside each class; centroids are picked greedily in `(pareto_rank ASC, ROCS DESC)` order, and all non-centroid cluster members are retained in `*_all_clustered.tsv` as Stage-2 backups.
4. **Stage-2 Heavy Triage (Deferred — Ready to Plug In):**
   Feed top `~50–100` Class B (and optional Class A) centroids from `k4_mmff_stage1_centroids.tsv` into `AiZynthFinder` + `molbloom` (ZINC20) + `Badapple 2.0`.

## Funnel Counts

| Pool | Included Runs | Deduplicated Clean Hits | Class B True Hops (Hits → `#Circles` Series) | Class B Pareto Rank 1–2 Series | Class A Bioisosteres (Hits → `#Circles` Series) | Class A Pareto Rank 1–2 Series |
| --- | --- | --- | --- | --- | --- | --- |
| Flagship single run | `20261111_0443_p_m1e10r4c20q1` | 2199 | 1761 → **546** | 12 | 438 → **175** | 11 |
| Matched `K=4 MMFF94s fdef ε=0.10 +QED` | 3 runs (`20261111_0441_p_m1e10r4c10q1`, `20261111_0443_p_m1e10r4c20q1`, `20261111_2103_p_m1e10r4c30q1`) | 6299 | 4687 → **1301** | **16** | 1612 → **434** | **18** |

## Top-24 Class B True Topological Hop Series (Pareto-First `#Circles`, Matched `K=4 MMFF94s` Pool)

| compound_id | pareto_rank | ROCS | QED | SA_raw | ECFP4_EGCG | MACCS_EGCG | GenMurk_EGCG | cluster_size | n_source_runs | Canonical |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B001 | 1 | 1.1436 | 0.5923 | 3.0748 | 0.1795 | 0.4583 | 0.381 | 2 | 1 | O=C(Nc1ccc(F)c(Cl)c1)C1Cc2ccc(O)cc2C1c1cccc(O)c1 |
| B002 | 1 | 1.1436 | 0.7554 | 2.9114 | 0.119 | 0.3103 | 0.3478 | 6 | 1 | COc1ccc(C(=O)NC2(CC3CCCCC3)CCc3cc(F)ccc32)cc1 |
| B003 | 1 | 1.1048 | 0.8234 | 2.4454 | 0.1111 | 0.2157 | 0.4 | 27 | 1 | O=C(NC(C(=O)C1CCCCC1)c1ccccc1)c1ccccc1Cl |
| B004 | 1 | 1.0979 | 0.8251 | 2.3284 | 0.1125 | 0.2899 | 0.3846 | 72 | 1 | COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1 |
| B005 | 1 | 1.0564 | 0.9309 | 2.422 | 0.1299 | 0.3559 | 0.5294 | 23 | 1 | COc1ccc(NC(=O)C2Cc3ccccc3N2C(=O)C(C)C)cc1 |
| B006 | 1 | 0.9984 | 0.939 | 2.2811 | 0.1216 | 0.1406 | 0.4 | 52 | 2 | O=C(NC(C(=O)N1CCCC1)c1ccccc1)c1cccc(F)c1 |
| B007 | 1 | 0.9937 | 0.9403 | 3.0117 | 0.1184 | 0.2333 | 0.3333 | 1 | 1 | CC(NC(=O)c1ccc(F)cc1)C1(c2ccccc2)CCOC1 |
| B008 | 1 | 0.8213 | 0.9481 | 1.9817 | 0.2206 | 0.3571 | 0.4 | 1 | 1 | COc1ccc(C(=O)N2CC(c3ccc(F)c(O)c3)C2)cc1 |
| B009 | 2 | 1.1282 | 0.5054 | 2.2977 | 0.0972 | 0.3265 | 0.3611 | 2 | 1 | COC(c1ccccc1)(c1ccccc1)c1nc(-c2ccc(O)cc2)cs1 |
| B010 | 2 | 1.1226 | 0.543 | 3.078 | 0.1184 | 0.35 | 0.3939 | 2 | 1 | COc1ccc(C2CCN(c3ccc(F)cc3F)C(c3ccc(OC)cc3)O2)cc1 |
| B011 | 2 | 1.1178 | 0.7366 | 1.7445 | 0.1194 | 0.3137 | 0.3421 | 5 | 1 | O=C(Nc1ccccc1)N(Cc1ccccc1)c1ccc(O)cc1 |
| B012 | 2 | 1.1029 | 0.7483 | 2.0744 | 0.1333 | 0.3455 | 0.3333 | 33 | 1 | COc1ccc(C(=O)NC2(Cc3ccccc3)CCCCCC2)cc1OC |
| B013 | 2 | 1.0842 | 0.7692 | 2.8032 | 0.1266 | 0.3393 | 0.4 | 17 | 1 | COc1ccc(C(=O)NCC(c2ccccc2OC)C2CCSCC2)cc1 |
| B014 | 2 | 1.0724 | 0.8773 | 3.0077 | 0.1098 | 0.25 | 0.3409 | 8 | 1 | N#Cc1ccc(CC(NC(=O)c2ccc(F)cc2)C2CCCCC2=O)cc1 |
| B015 | 2 | 0.9653 | 0.9407 | 2.7639 | 0.125 | 0.4286 | 0.3333 | 53 | 1 | COc1ccc(C2CCC(=O)NC2c2cccc(OC)c2)cc1 |
| B016 | 2 | 0.9635 | 0.9446 | 2.8659 | 0.1429 | 0.2542 | 0.4167 | 1 | 1 | N#Cc1cccc(C2CCC(CO)CN2C(=O)c2ccccc2)c1 |
| B017 | 3 | 1.092 | 0.7557 | 2.4736 | 0.16 | 0.3864 | 0.3846 | 11 | 1 | COc1ccc(CC(OC(=O)c2cccc(F)c2)C2CC2)cc1 |
| B018 | 3 | 1.0875 | 0.7576 | 2.9228 | 0.1111 | 0.1373 | 0.4 | 19 | 1 | CC(NC(=O)c1ccc(F)cc1)C(c1ccc(F)cc1)C1CCCCC1 |
| B019 | 3 | 1.0695 | 0.8146 | 2.4613 | 0.1125 | 0.1449 | 0.3846 | 32 | 1 | O=C(NC(Cc1ccccc1)C(=O)N1CCCCC1)c1cncc(Br)c1 |
| B020 | 3 | 1.0191 | 0.9074 | 2.6819 | 0.1184 | 0.1719 | 0.4118 | 22 | 1 | O=C(NC(c1ccc(F)cc1)C1CCNCC1)c1cccs1 |
| B021 | 3 | 0.9918 | 0.933 | 3.0773 | 0.1098 | 0.3433 | 0.2857 | 1 | 1 | COc1ccc2c(c1)C(=O)N(CC1(c3ccccc3)CCC(=O)N1)C2 |
| B022 | 3 | 0.9605 | 0.938 | 2.3231 | 0.1282 | 0.2687 | 0.35 | 19 | 1 | COc1cccc(C2(NC(=O)c3ccncc3)CCN(C)CC2)c1 |
| B023 | 3 | 0.9417 | 0.9433 | 1.8989 | 0.1194 | 0.2222 | 0.4 | 6 | 2 | O=C(NCC(c1ccccc1)c1ccccc1)N1CCOCC1 |
| B024 | 3 | 0.9353 | 0.945 | 2.7987 | 0.0875 | 0.2963 | 0.2245 | 3 | 1 | Cc1ccc(NC(=O)C2(c3cccnc3)CCCC(=O)C2)cc1 |
