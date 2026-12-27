> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> - **Status:** AI-unreviewed archived report
> - **Written:** `2026-12-04`
> - **Editorial review date:** `2026-12-18`
> - **Why no longer relevant / replacement:** Duplicate lowercase report from the retired `ChEMBL1993 DNMT1` CONFORGE ablation (deleted from `_david/results/studies/` on `2026-12-18`); superseded on `NMNAT2` by `_david/results/studies/conformer/20261218_nmnat2_neutral_audit/REPORT.md`.

# Controlled 5-Arm Conformer Protocol Ablation (`20261204_0212_conforge_ablation_v1`)

- **PBS Job:** `26264947.pbs-m1.metacentrum.cz` (`Exit_status = 0`, `16` CPUs / `13` workers, `walltime = 01:41:31`, git `3f9b3c7c`)
- **Frozen Cohort (`n = 2,688` unique in-bounds ligands):** `277` curated ChEMBL `DNMT1` (`CHEMBL1993`), `1,411` DrugEx RL molecules (`280` `N`-aryl amides, `602` catechols/pyrogallols, `163` biaryls), and `1,000` `Papyrus` Prior baseline molecules (`max_isomers = 4`, `C = 20`, `K = 4` Rule-B EGCG reference bank, `RMSD > 0.5 Å`).

## 1. Headline Arm Summary (`arm_summary.tsv`)

| Arm | Protocol | Mean Confs | Timeouts | Gen CPU (`s/mol`) | ROCS CPU (`s/mol`) | Prior `p85` | `DNMT1` AUC (`≤10 µM`) | `DNMT1` AUC (`≤1 µM`) | RL Amide Med Twist (`°`) | RL Catechol H-Bond Frac |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`current`** | `RDKit ETKDGv3 + MMFF94s (D=78.4)` | `31.68` | `73` | `3.36` | `1.45` | **`0.7715`** | **`0.5625`** | **`0.5458`** | `2.39°` | `0.678` |
| **`noestat`** | `RDKit ETKDGv3 + MMFF94s (NoEstat)` | `31.68` | `73` | `3.31` | `1.45` | `0.7718` | **`0.5660`** | **`0.5491`** | `2.39°` | `0.672` |
| **`conforge_noestat`** | `CONFORGE MMFF94S_RTOR_NO_ESTAT` | `35.77` | `7` | **`0.47`** | `1.97` | `0.7806` | `0.4304` | `0.4355` | `0.41°` | `1.000` |
| **`conforge_d78.4`** | `CONFORGE MMFF94S_RTOR (D=78.4)` | `35.76` | `8` | `0.75` | `1.97` | `0.7786` | `0.4189` | `0.4147` | `0.41°` | `1.000` |
| **`conforge_stock_d78.4`** | `CONFORGE Stock MMFF94S (D=78.4)` | `35.71` | `8` | `0.75` | `1.97` | `0.7786` | `0.4162` | `0.4131` | `0.29°` | `1.000` |

## 2. Three Decisive Scientific Conclusions

1. **`D = 78.4` vs. `NoEstat` Is Effectively Identical (`ρ = 0.9993, MAD = 0.0017`):**
   - Screening `RDKit MMFF94s` with water's `25 °C` dielectric constant (`D = 78.4, m = 1`) damps vacuum Coulomb forces by `98.7%`, producing virtually identical 3D `TanimotoCombo` scores to complete Coulomb deletion (`SetMMFFEleTerm(False)`): `Spearman ρ = 0.9993` (`0.9994` fixed ref), `p95 |Δ| = 0.0050`, `Top-250 Jaccard = 0.976`, Prior `p85` shift `+0.0003`, and EGCG reference bank heavy-atom RMSD `0.0028 Å` min / `0.0057 Å` mean (`cross_combo = 1.99993`).
2. **Wahl's `RTOR` Dihedral Refits Have Negligible Impact on 3D ROCS (`ρ = 0.9986, MAD = 0.0014`):**
   - Isolating `RTOR` inside `CONFORGE` (`conforge_d78.4` vs. `conforge_stock_d78.4`) widens the upper quartile of `Ar–NH–C(=O)` twist angles on `280` RL `N`-aryl amides (`25° → 30°`, `figures/02_motif_geometry_and_shifts.png`), yet shifts `TanimotoCombo` by only `−0.00086` mean (`0.0000` median, `MAD = 0.0049`, `ρ = 0.9905`) on `N`-aryl amides and `MAD = 0.00015` (`ρ = 0.9991`, `Top-50 Jaccard = 1.000`) on ChEMBL `DNMT1`. Smooth `~2.7 Å` Gaussian overlays + `C = 20` multiconformer max-pooling absorb local torsion barrier differences cleanly.
3. **`RDKit ETKDGv3 + MMFF94s (D = 78.4)` Remains the Right Thesis Standard (Zero RL Reruns Needed):**
   - While `CONFORGE` accelerates conformer generation `4.5–7.2×` (`0.47–0.75 s` vs. `3.36 s/mol`; `~1.8–2.0×` end-to-end once `rdShapeAlign` `1.97 s/mol` is included), its torsion-library search locks `100%` of *ortho*-catechols into internal H-bonded rotamers and slightly more compact ensembles (`R_gyr = 4.375` vs. `4.413 Å`), **reducing ChEMBL `DNMT1` active enrichment (`AUC 0.42–0.43` vs. `RDKit 0.55–0.57`)**. Keeping `current` (`RDKit ETKDGv3 + MMFF94s, D = 78.4`) preserves full comparability across all `265+` completed DrugEx RL runs.
