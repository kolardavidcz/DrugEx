# 5-Arm Conformer Protocol Ablation Report (`20261204_0212_conforge_ablation_v1`)

**PBS Job:** `26264947.pbs-m1.metacentrum.cz` (`eluo1-2.hw.elixir-czech.cz`, 16 CPUs / 13 scoring workers, walltime `01:41:31`, exit status `0`)  
**Cohort:** `2,688` deduplicated molecules (`1` EGCG + `276` non-EGCG ChEMBL1993 DNMT1 bioactives/inactives + `1,411` DrugEx RL cross-sample molecules + `1,000` Papyrus Prior molecules)  
**Integrity Verification:** Exact SHA-256 match across all 23 remote and local output files (`LC_ALL=C`).

---

## 1. Executive Conclusion — Conformer Chapter Closed

1. **Electrostatic screening (`D = 78.4` vs. `NoEstat`) in RDKit is a statistical null ($\rho = 0.999$):**
   Uniform dielectric screening (`MMFF94s`, $\varepsilon = 78.4$, model 1) already damps intramolecular Coulomb terms by $78.4\times$. Zeroing electrostatics (`noestat`) produces virtually identical EGCG reference poses (mean heavy-atom RMSD `0.0057 Å`, cross-`TanimotoCombo` `1.99993`) and indistinguishable candidate rankings across RL (`Spearman ρ = 0.9985`, `MAD = 0.00159`, Wilcoxon `p = 0.249`, Top-250 Jaccard `0.9685`) and ChEMBL DNMT1 (`ρ = 0.9951`, `MAD = 0.00192`, `p = 0.257`, Top-250 Jaccard `0.9920`).
2. **CONFORGE `RTOR` torsion library vs. stock `MMFF94s` inside CONFORGE is also negligible ($\rho = 0.996\text{–}0.999$):**
   Holding the search engine fixed (`conforge_d78.4` vs. `conforge_stock_d78.4`), the ring/rotamer torsion potential (`MMFF94S_RTOR`) yields `ρ = 0.9964` (`MAD = 0.00112`, `p = 0.337`) on RL and `ρ = 0.9991` (`MAD = 0.00015`, Top-250 Jaccard `1.000`) on ChEMBL DNMT1.
3. **Engine swap (`CDPKit CONFORGE` vs. `RDKit ETKDGv3 + MMFF94s`) speeds up conformer generation `4.5–7.2×` (`0.47–0.75 s` vs. `3.36 s` CPU/mol), BUT degrades ChEMBL DNMT1 bioactive enrichment below random (`AUC 0.563 → 0.416–0.430`):**
   - On non-EGCG ChEMBL1993 DNMT1 (`n = 276`), RDKit `current` (`D = 78.4`) achieves `ROC-AUC = 0.5625` (`≤ 10 µM`, `EF5% = 1.160`) and `0.5458` (`≤ 1 µM`, `EF5% = 0.586`), whereas all three CONFORGE arms drop to **`0.4162–0.4304` (`≤ 10 µM`)** and **`0.4131–0.4355` (`≤ 1 µM`, `EF5% = 0.000–0.195`)**.
   - Mechanistic cause captured in `arm_summary.tsv` and `reference_audit.tsv`: CONFORGE flattens $N$-aryl amides (`0.29–0.41°` median twist vs. `2.39°` in RDKit), locks `100.0%` (`1.000` vs. `0.678`) of RL catechols/pyrogallols into intramolecular *ortho* $\text{O–H}\cdots\text{O}$ H-bonds (`< 2.4 Å`), compacts radius of gyration (`4.375 Å` vs. `4.413 Å`; EGCG bank `4.200 Å` vs. `4.279 Å`), and shifts EGCG colour self-agreement (`cross_colour_vs_current = 0.8847`, `cross_combo = 1.8668`), dropping RL Top-50 Jaccard overlap with RDKit to `0.429–0.449` (`ChEMBL` Top-50 Jaccard `0.299–0.333`).
4. **Decision:** Retain **`RDKit ETKDGv3 + MMFF94s (ε = 78.4, model 1)`** (`current`) permanently. No RL runs should be re-trained with `NoEstat` or `CONFORGE`.

---

## 2. Per-Arm Summary (`n = 2,688` Molecules)

| Arm | Label | Mean Confs | Timeouts | Gen CPU (s/mol) | ROCS CPU (s/mol) | Prior p85 Combo | ChEMBL AUC (≤10 µM) | ChEMBL AUC (≤1 µM) | ChEMBL EF5% (≤1 µM) | RL Amide Twist (°) | RL Catechol H-Bond | Mean $R_{\text{gyr}}$ (Å) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current` | RDKit MMFF94s (D=78.4) | 31.68 | 73 | 3.3595 | 1.4531 | 0.77145 | **0.5625** | **0.5458** | **0.586** | 2.39 | 0.6778 | 4.4127 |
| `noestat` | RDKit MMFF94s (NoEstat) | 31.68 | 73 | 3.3124 | 1.4516 | 0.77177 | **0.5660** | **0.5491** | **0.586** | 2.39 | 0.6720 | 4.4127 |
| `conforge_noestat` | CONFORGE RTOR (NoEstat) | 35.77 | 7 | **0.4677** | 1.9706 | 0.78064 | 0.4304 | 0.4355 | 0.000 | 0.41 | 1.0000 | 4.3748 |
| `conforge_d78.4` | CONFORGE RTOR (D=78.4) | 35.76 | 8 | 0.7509 | 1.9736 | 0.77857 | 0.4189 | 0.4147 | 0.195 | 0.41 | 1.0000 | 4.3749 |
| `conforge_stock_d78.4` | CONFORGE Stock MMFF94s (D=78.4) | 35.71 | 8 | 0.7490 | 1.9666 | 0.77857 | 0.4162 | 0.4131 | 0.195 | 0.29 | 1.0000 | 4.3755 |

---

## 3. Provenance Cross-Check: Rule-B vs. Farthest-Point EGCG `K = 4` Reference Bank

Comparing `references/egcg_current.sdf` (Rule B: ascending MMFF94s energy + greedy heavy-atom RMSD `> 0.5 Å`) against the frozen `reference.sdf` used by the Nov 11–16 RL runs (`20261111_0443_p_m1e10r4c20q1`, farthest-point diversity anchored at the global minimum):
- **3 of 4 EGCG poses are identical** (`min GetBestRMS = 0.0187 Å, 0.0304 Å, 0.0228 Å`), and the 4th pose sits `0.5837 Å` from its nearest neighbour in the farthest-point bank (`97.61` vs `98.49 kcal/mol` rotamer). Both banks share identical global minima and span the same conformational envelope.
