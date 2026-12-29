> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Experimental PDB EGCG (`KDH`) Conformational Diversity & Reference-Bank Recovery (`21` Unique Bound Poses Across `12` PDBs)

- **Date:** 2026-12-29 01:30 · **RDKit:** `2026.09.1` · **Wall time:** `138.3 s` · **EGCG `RMSD_pred`:** `0.6 Å`.
- **RCSB `KDH` Inventory:** `44` total instances across `12` PDB entries → **`44`** intact stereochemically verified `(2R,3R)`-EGCG poses (`0` excluded: none) → **`21`** unique-per-PDB poses (`≥ 0.50 Å` intra-PDB deduplication), including **`18`** high-resolution X-ray (`≤ 2.60 Å`) poses.
- **True Experimental EGCG Spread Across Protein Pockets (answering doc. Wim's question):**
  - All `21` unique bound poses: pairwise `GetBestRMS` median **`1.073 Å`**, IQR `0.775–1.557 Å`, range `0.076–2.317 Å`.
  - High-res X-ray (`≤ 2.60 Å`, `n = 18`): pairwise `GetBestRMS` median **`0.975 Å`**, IQR `0.738–1.230 Å`, range `0.076–2.183 Å`.

## 1. `K = 4` Recovery on High-Resolution X-Ray EGCG Crystal Poses (`n = 18`, `≤ 2.60 Å`)

| Method (`K = 4`) | **Med RMSD ↓** | Mean RMSD | Worst RMSD | `≤ 0.5 Å` | **`≤ 1.0 Å` ↑** | `≤ 1.5 Å` | **Med TFD ↓** | **Med ComboT ↑** |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETKDGv4_MinD78_1.0xRP` | **`0.511 Å`** | `0.588 Å` | `1.623 Å` | `50.0%` | **`88.9%`** | `94.4%` | **`0.0587`** | **`1.493`** |
| `CF_Best_1.0xRP` | **`0.518 Å`** | `0.663 Å` | `1.666 Å` | `33.3%` | **`94.4%`** | `94.4%` | **`0.0554`** | **`1.466`** |
| `ETKDGv3_MinD78_1.0xRP` | **`0.580 Å`** | `0.643 Å` | `1.625 Å` | `44.4%` | **`83.3%`** | `94.4%` | **`0.0630`** | **`1.470`** |
| `ETKDGv4_SP_1.0xRP` | **`0.746 Å`** | `0.808 Å` | `1.708 Å` | `5.6%` | **`88.9%`** | `94.4%` | **`0.0587`** | **`1.247`** |
| `ETKDGv3_SP_1.0xRP` | **`0.835 Å`** | `0.885 Å` | `1.462 Å` | `0.0%` | **`72.2%`** | `100.0%` | **`0.1041`** | **`1.273`** |
| `ETKDGv3_Butina_1.0xRP` | **`0.856 Å`** | `0.885 Å` | `1.413 Å` | `0.0%` | **`66.7%`** | `100.0%` | **`0.0955`** | **`1.222`** |
| `ETKDGv3_DistPCA` | **`0.887 Å`** | `0.888 Å` | `1.639 Å` | `5.6%` | **`66.7%`** | `94.4%` | **`0.0858`** | **`1.289`** |
| `ETKDGv4_DistPCA` | **`1.014 Å`** | `1.028 Å` | `1.417 Å` | `0.0%` | **`50.0%`** | `100.0%` | **`0.1192`** | **`1.210`** |

## 2. `K = 4` Recovery Across ALL Unique PDB EGCG Poses (`n = 21`, X-ray + Cryo-EM + NMR)

| Method (`K = 4`) | **Med RMSD ↓** | Mean RMSD | Worst RMSD | `≤ 0.5 Å` | **`≤ 1.0 Å` ↑** | `≤ 1.5 Å` | **Med TFD ↓** | **Med ComboT ↑** |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETKDGv4_MinD78_1.0xRP` | **`0.610 Å`** | `0.695 Å` | `1.762 Å` | `42.9%` | **`81.0%`** | `85.7%` | **`0.0662`** | **`1.459`** |
| `CF_Best_1.0xRP` | **`0.682 Å`** | `0.760 Å` | `1.908 Å` | `28.6%` | **`85.7%`** | `90.5%` | **`0.0626`** | **`1.427`** |
| `ETKDGv3_MinD78_1.0xRP` | **`0.714 Å`** | `0.742 Å` | `1.769 Å` | `38.1%` | **`76.2%`** | `85.7%` | **`0.0657`** | **`1.396`** |
| `ETKDGv4_SP_1.0xRP` | **`0.775 Å`** | `0.898 Å` | `1.769 Å` | `4.8%` | **`76.2%`** | `90.5%` | **`0.0662`** | **`1.216`** |
| `ETKDGv3_SP_1.0xRP` | **`0.859 Å`** | `0.934 Å` | `1.782 Å` | `0.0%` | **`66.7%`** | `95.2%` | **`0.1100`** | **`1.273`** |
| `ETKDGv3_Butina_1.0xRP` | **`0.867 Å`** | `0.924 Å` | `1.641 Å` | `0.0%` | **`61.9%`** | `95.2%` | **`0.0978`** | **`1.210`** |
| `ETKDGv3_DistPCA` | **`0.906 Å`** | `0.963 Å` | `1.956 Å` | `4.8%` | **`61.9%`** | `85.7%` | **`0.1033`** | **`1.261`** |
| `ETKDGv4_DistPCA` | **`1.091 Å`** | `1.064 Å` | `1.657 Å` | `0.0%` | **`47.6%`** | `95.2%` | **`0.1204`** | **`1.192`** |

## 3. `K = 1` Recovery Across ALL Unique PDB EGCG Poses (`n = 21`)

| Method (`K = 1`) | **Med RMSD ↓** | Mean RMSD | **`≤ 1.0 Å` ↑** | **Med TFD ↓** | **Med ComboT ↑** |
|:---|---:|---:|---:|---:|---:|
| `ETKDGv3_MinD78_1.0xRP` | **`0.761 Å`** | `0.821 Å` | **`76.2%`** | **`0.0739`** | **`1.334`** |
| `ETKDGv4_MinD78_1.0xRP` | **`0.765 Å`** | `0.822 Å` | **`76.2%`** | **`0.0735`** | **`1.337`** |
| `CF_Best_1.0xRP` | **`0.803 Å`** | `0.859 Å` | **`81.0%`** | **`0.0740`** | **`1.390`** |
| `ETKDGv4_SP_1.0xRP` | **`1.022 Å`** | `1.112 Å` | **`42.9%`** | **`0.1310`** | **`1.196`** |
| `ETKDGv3_SP_1.0xRP` | **`1.104 Å`** | `1.141 Å` | **`33.3%`** | **`0.1353`** | **`1.181`** |
| `ETKDGv3_DistPCA` | **`1.892 Å`** | `1.933 Å` | **`0.0%`** | **`0.1232`** | **`0.689`** |
| `ETKDGv4_DistPCA` | **`1.903 Å`** | `1.870 Å` | **`0.0%`** | **`0.1800`** | **`0.801`** |
| `ETKDGv3_Butina_1.0xRP` | **`1.913 Å`** | `1.958 Å` | **`0.0%`** | **`0.1149`** | **`0.668`** |

## 4. Per-PDB Experimental Pose Breakdown (`K = 4` Heavy-Atom RMSD in Å)

| PDB | Inst | Method | Res | Relax `ΔE` | `CF_Best` | `v3_SP` | `v3_Butina` | `v3_MinD78` | `v3_DistPCA` | `v4_SP` | `v4_DistPCA` | Target |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `12RH` | `A:200` | `X-RAY D` | `2.00 Å` | `+3.3` | **`0.51`** | `0.92` | `0.91` | `0.76` | `0.77` | `0.55` | `0.70` | Structure of turkey hemoglobin A covalently bound with epigalloca |
| `2KDH` | `A:1` | `SOLUTIO` | `NMR` | `+2.9` | **`0.68`** | `0.63` | `0.66` | `0.71` | `0.78` | `1.09` | `0.98` | The Solution Structure of Human Cardiac Troponin C in complex wit |
| `3NG5` | `A:128` | `X-RAY D` | `1.70 Å` | `+2.9` | **`0.37`** | `0.81` | `0.77` | `0.28` | `0.49` | `0.42` | `0.78` | Crystal Structure of V30M transthyretin complexed with (-)-epigal |
| `3NG5` | `A:129` | `X-RAY D` | `1.70 Å` | `+8.7` | **`0.82`** | `0.86` | `0.84` | `0.77` | `0.76` | `0.86` | `0.81` | Crystal Structure of V30M transthyretin complexed with (-)-epigal |
| `3OOB` | `A:402` | `X-RAY D` | `1.89 Å` | `+2.9` | **`0.49`** | `0.60` | `0.60` | `0.35` | `0.61` | `0.78` | `0.79` | Structural and functional insights of directly targeting Pin1 by  |
| `3OOB` | `A:403` | `X-RAY D` | `1.89 Å` | `+2.9` | **`0.44`** | `0.86` | `0.87` | `0.47` | `0.91` | `0.75` | `1.12` | Structural and functional insights of directly targeting Pin1 by  |
| `4AWM` | `A:911` | `X-RAY D` | `2.60 Å` | `+3.3` | **`0.88`** | `1.11` | `1.12` | `1.16` | `1.18` | `0.97` | `1.09` | Influenza strain pH1N1 2009 polymerase subunit PA endonuclease in |
| `4AWM` | `A:921` | `X-RAY D` | `2.60 Å` | `+8.7` | **`0.96`** | `1.02` | `1.00` | `0.93` | `0.93` | `0.91` | `0.94` | Influenza strain pH1N1 2009 polymerase subunit PA endonuclease in |
| `6S2G` | `A:1002` | `X-RAY D` | `2.03 Å` | `+2.9` | **`0.96`** | `1.44` | `1.19` | `1.01` | `1.18` | `0.74` | `1.33` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1003` | `X-RAY D` | `2.03 Å` | `+4.7` | **`0.78`** | `0.69` | `0.79` | `0.40` | `1.00` | `0.75` | `1.37` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1004` | `X-RAY D` | `2.03 Å` | `+2.9` | **`0.51`** | `0.91` | `0.91` | `0.61` | `0.87` | `0.62` | `1.10` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1006` | `X-RAY D` | `2.03 Å` | `+2.9` | **`0.52`** | `1.22` | `1.27` | `0.86` | `1.17` | `0.82` | `1.24` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1007` | `X-RAY D` | `2.03 Å` | `+2.9` | **`0.51`** | `0.64` | `0.62` | `0.40` | `0.62` | `0.72` | `0.83` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1008` | `X-RAY D` | `2.03 Å` | `+2.9` | **`0.70`** | `0.80` | `0.79` | `0.74` | `0.92` | `0.94` | `1.23` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `6S2G` | `A:1009` | `X-RAY D` | `2.03 Å` | `+8.7` | **`1.67`** | `1.46` | `1.41` | `1.62` | `1.64` | `1.71` | `1.42` | Structure Of D80A-Fructofuranosidase From Xanthophyllomyces Dendr |
| `7UPG` | `A:501` | `ELECTRO` | `3.80 Å` | `+13.0` | **`1.44`** | `1.27` | `1.17` | `1.53` | `1.51` | `1.45` | `1.21` | Tau Paired Helical Filament from Alzheimer's Disease incubated wi |
| `8QMU` | `A:901` | `X-RAY D` | `2.00 Å` | `+2.9` | **`0.30`** | `0.65` | `0.64` | `0.21` | `0.63` | `0.64` | `0.89` | The complex of Glycogen Phosphorylase with (-)-Epigallocatechin-3 |
| `8R53` | `A:928` | `X-RAY D` | `2.00 Å` | `+2.9` | **`0.35`** | `0.60` | `0.60` | `0.24` | `0.62` | `0.67` | `0.86` | The complex of Glycogen Phosphorylase with (-)-Epigallocatechin-3 |
| `8R6V` | `A:930` | `X-RAY D` | `2.50 Å` | `+2.9` | **`0.31`** | `0.56` | `0.54` | `0.21` | `0.52` | `0.61` | `0.83` | The complex of glycogen phosphorylase with EGCG (epigallocatechin |
| `8XWD` | `A:501` | `ELECTRO` | `3.10 Å` | `+3.3` | **`1.91`** | `1.78` | `1.64` | `1.77` | `1.96` | `1.77` | `1.66` | Croy-EM structure of alpha synuclein fibril with EGCG |
| `8ZVP` | `A:403` | `X-RAY D` | `2.50 Å` | `+4.7` | **`0.85`** | `0.78` | `1.03` | `0.55` | `1.17` | `1.10` | `1.17` | Human SIRT6 in complex with EGCG |
