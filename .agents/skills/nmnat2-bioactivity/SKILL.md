---
name: nmnat2-bioactivity
description: >-
  Authoritative bioactivity, SAR, 3D-SAR, DMPK, and post-hoc evaluation reference for human
  NMNAT2 (UniProt Q9BZQ4) EGCG-derived scaffold hopping (Tribble 2024, WO2024170772A1,
  Cuřínová 2026). Use whenever interpreting NMNAT2 biological context, evaluating or triaging
  DrugEx-generated molecules post-RL, running _david.code.analysis.bioactivity_eval or sar_3d,
  checking activity cliffs / DMPK liabilities, or preventing off-target DNMT1, errata, or
  protonation mistakes.
---

> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> Synthesized from verified full-text papers (`Tribble 2024`, `Cuřínová 2026` + SI, `WO2024170772A1`), the live `107`-compound curated TSV, and live `[AI-UNREVIEWED]` leak-free Pillar 2 benchmarks. Every claim below is tagged **`[Paper-Verified]`** or **`[AI-Observed]`**. Never treat individual compound numbers from prose as authoritative — always load the live TSV.

# NMNAT2 Bioactivity, 3D-SAR & Post-Hoc Evaluation Skill

## 1. Ground-Truth Data & Tool Pointers

- **Curated Wet-Lab Dataset (`107` unique compounds, `68` source-separated + consensus columns):**
  `_david/data/references/nmnat2_egcg_analogs_curated.tsv`
  - Contains `1` natural-product reference (`EGCG`), `105` tested non-EGCG analogs (`35` clean non-EGCG actives, `20` clean potent `T3/T4 <= 500 nM`, `63` clean experimental inactives, `6` source-conflicted `T_ambig` rows, `1` polyphenolic EGCG epimer `WO_Ex17/C12`), and `1` untested intermediate (`CUR_6a`).
  - Integrates `WO2024170772A1` (`74` examples + `Table 20` kinetic solubility), `Cuřínová 2026` (`Table 2` `50 nM / 500 nM / 5 µM`), and `Tribble 2024` (`MOESM4` `C1–C56` incl. `TRB_C2` & `TRB_C8` at `5/50 µM ± NAM`, `MOESM5` `±FK866`, Fig. `8C`/`8E` tissue & RGC explant outcomes).
  - Preserves ALL raw source columns untouched and adds reconciled `fold_50nM/500nM/5uM/50uM`, **tri-state `active_50nM/500nM/5uM/50uM` (`1` / `0` / `NA`, never coding untested as `0`)**, discrete ordinal `potency_tier` (`T4_50nM`, `T3_500nM`, `T2a_5uM_500nM_neg`, `T2u_5uM_500nM_untested`, `T1_weak_or_50uM`, `T0_inactive`, `T_ambig`), and `curation_flags`.
  - **Survivorship-bias rule:** Prof. Brancale's top proprietary leads are unpublished; `19/20` clean potent leads belong to one THQ series. Do NOT memorize individual compound numbers or SMILES — query the TSV programmatically.
- **3D Multi-Template Alignment & Qualitative PyMOL Overlay Module:** `_david/code/analysis/sar_3d.py` *(Note: `Pharm3D` was retired; `NMNAT2FieldMap` is strictly qualitative PyMOL visual-overlay export only).*
- **3-Pillar Post-Hoc Evaluator CLI:** `_david/code/analysis/bioactivity_eval.py`
- **Cached Assets:**
  - Canonical aligned templates (`CUR_4g` anchor, `quickCopy=True` + RDKit #8513 axis flips): `_david/data/cache/references/nmnat2_3dsar_templates.sdf`
  - All `105` aligned NMNAT2 poses (for qualitative PyMOL overlay): `_david/data/cache/references/nmnat2_aligned_104.sdf`
  - 7D property-matched ChEMBL + prior decoys (`n = 350`): `_david/data/cache/references/nmnat2_property_matched_decoys.tsv`
  - Same-concentration `rdMMPA` (`maxCuts <= 2`) cliffs (`69` pairs): `_david/results/bioactivity_eval/nmnat2_experimental_mmps.tsv`
  - PyMOL qualitative 3D-SAR volumetric `.cube`/`.pml` overlay: `_david/results/bioactivity_eval/pymol_3dsar/nmnat2_3dsar_overlay.pml`

---

## 2. Target Biology & Assay Ground Truth `[Paper-Verified]`

- **Target:** Human **`NMNAT2`** (`UniProt Q9BZQ4`, `307 aa`, monomeric cytoplasmic/Golgi & axonal-vesicle terminal enzyme of the NAD salvage pathway `NAM → NMN → NAD+`). **`0` experimental PDB crystal structures** and **`0` public ChEMBL bioactivity records** (`Cuřínová 2026 p. 917`: poor solubility and pronounced tendency to aggregate outside membranes; `Tribble 2024 p. 12` & `Mayer 2010`/`Lau 2010`: central low-homology `111–190` ISTID2 loop carries `Cys164/165` S-palmitoylation anchors and is predicted intrinsically disordered; *"limited utility of the previously developed homology model"*).
- **Why NMNAT1/NMNAT3 Crystal Structures Cannot Substitute for NMNAT2 Docking:** Although `12` experimental human PDB structures exist for nuclear `NMNAT1` (`Q9HAN9`, hexamer, ~35% global / 44% core id.) and mitochondrial `NMNAT3` (`Q96T66`, tetramer, ~37% global / 47% core id.), their conservation is restricted to the catalytic NMN/ATP site; Tribble's putative allosteric EGCG pocket (`Site 1`) straddles non-conserved Rossmann wall residues and NMNAT2's unique disordered `111–190` loop (deleted/unresolved in NMNAT1/3).
- **CRITICAL TARGET-ENGAGEMENT CAVEAT (`Cuřínová 2026 p. 922`):** **Direct biochemical binding or cell-free NMNAT2 enzymatic activation has NOT yet been confirmed for any of the synthetic analogs (`0/105`)** (*"we are developing biochemical and biophysical assays to demonstrate direct interaction with NMNAT2, which remains challenging due to the intrinsic instability of the protein outside the cellular environment"*). All curated labels come from a **2 h phenotypic primary mouse cortical-neuron NAD⁺ luminometry assay** (`±FK866` proves NAMPT/NMN-salvage dependence, and `Nmnat2gtBay/gtE` genetic epistasis in `Tribble 2024 Fig. 6C` was tested for EGCG only).
- **Mechanism, Kinetics & Physiological NAD Ceiling (`~2.0×`):** Low NMNAT2 elevates `NMN:NAD`, activating `SARM1` and driving Wallerian axon degeneration. Purified recombinant human NMNAT2 kinetics (`Berger 2005` / `Sorci 2007`, UniProt `Q9BZQ4`): `Km(NMN) = 32 µM`, `Km(ATP) = 204 µM`, `Vmax = 1.1 µmol/min/mg` *(do NOT cite `Cuřínová p. 921`'s unreferenced `82 µM / 4.20 nmol/min` figure, which carries an inline `[N.B. in mitochondrial preps]` caveat pointing to NMNAT3!)*. In cortical neurons, `~200%` (`~2.0×` vs DMSO) is the physiological saturation ceiling sufficient for neuroprotection.
- **Pathway & Ex Vivo Specificity (`Tribble 2024 Fig. 8B–C, E`, `MOESM1 Fig. S8B`):**
  - `FK866` blocks NAD boosting for `9/10` top leads (exception: `C54 [WO_Ex22]` gave `C54+FK866 = 1.154×` vs `FK866 = 0.704×`, `p = 0.011`, though NS vs untreated Ctrl).
  - Neuron-high (`cortex`) vs neuron-low (`liver, muscle, spleen`) tissue selectivity is largely retained (minor caveats: `C51/C56` muscle `<1.2×`; `C21/C55` spleen `~0.8×`; `C54` muscle `~0.9×`).
  - Ex vivo retinal explant axotomy protection: **`C54 (WO_Ex22)`** rescued RGCs at `0.5 µM` & `50 µM` (note high-dose cortical NAD toxicity `0.43×` at `50 µM`!); **`C55 (WO_Ex63 / CUR_1)`** rescued RGCs **only at `50 µM`** (inactive at `0.5`/`5 µM` in the 3-day explant — a stability/solubility warning!); **`C38 (WO_Ex23)`** (`0.5 µM`) and **`C56 (WO_Ex27)`** (`5 µM`; drops cortical NAD to `0.47×` & ΔΨ at `50 µM`) gave partial protection.
- **No Blind Automated Homology-Docking Rejection Gate (Internal Simulated Model Exists):** Never use automated homology-model docking (`Vina`/`Glide`) as an unsupervised 50k-molecule primary ranking wall (`Cuřínová 2026 p. 917`: *"limited utility of the previously developed homology model at this early stage of design optimization"*). However, note that Prof. Brancale's / C. Varricchio's team (`Tribble 2024 p. 5, 12, Fig. 7A–B`; `Cuřínová 2026 p. 922`) **does hold and is actively refining an internal simulated `NMNAT2` model** (`I-TASSER` + `DaReUS-Loop` `111–190` + `1 µs` `Desmond OPLS4` MD + `SiteMap/Glide SP` `Site 1`: `Gln71, Asp78, Lys151, Val156`), which is appropriate for **collaborative Stage-3 pose inspection of shortlisted scaffolds**.

---

## 3. Abstract 3D-SAR & Pharmacophore Model

### 3.1 Published Qualitative 3D-SAR `[Paper-Verified]`
- **Software & Template (`Cuřínová 2026 SI §1.6`, Cresset `Flare v10` `FieldTemplater` + `Activity Atlas`):**
  - Common 3D pharmacophore template built from **`CUR_4g`**, **`CUR_R-4b`**, and **`WO_Ex66 (7c)`** (`50:50` field:shape weight; template sim `0.79`, field `0.77`, shape `0.82`); aligned by Dice (`50:50`, `0.50 Å` RMSD, ≤100 confs, `1.0 Å` grid, Confidence Level `4.5`).
- **What Works (Positive Pharmacophore & Core Features):**
  1. **Positive electrostatic / H-bond donor (`N-H`) field at `N1/N4`:** Crucial for NAD boosting (`Tribble 2024 p. 5`, Fig. `8D` [corrected!]); keeping at least one free endocyclic `N-H` donor with low steric/polar bulk around `N1/N4` is essential (`Cuřínová 2026 p. 921–922`).
  2. **Bulky hydrophobic / aromatic pocket at `C2` (`Tribble Fig. 8D`) / `C3 (R3)` (`Cuřínová Fig. 2`):** Tolerates `phenyl` and `cyclohexyl` (`3h`, `4h`) at `R3`; ortho/meta/para halides, Me, OMe tolerated at `500 nM`; **`para-Me`, `para-iPr` (`3g`, `4g`, `R-4b`) and `para-Cl` (`3c`, `4c`)** occupy a favorable hydrophobic pocket giving `50 nM` activity (`1.31–1.43×`).
  3. **Small electron-withdrawing substituents on the fused aryl ring (`6-F`, `7-F`, `6,7-diF`):** Preferred across potent leads (`1`, `3a–h`, `4a–h`). `Tribble 2024 p. 5` introduced `-OH → -F` on the **chromene** core; on Cuřínová's non-phenolic THQs, `6-F >> 6-CF3 / 6-Me / 6-OMe` (`5a–c`) is attributed *"mainly [to] steric influences"* (`Cuřínová p. 921`; note all tested fluorinated THQs still had poor MLM stability `ER > 0.8`).
  4. **Minimal enantioselectivity (`R ≈ S`):** Separated enantiomers `R-4a/S-4a` and `R-4b/S-4b` show comparable NAD boosting and DMPK — racemic evaluation is viable at early hit-finding.
  5. **Validated multi-scaffold hopping trajectory (`Tribble 2024`):** Stepwise EGCG truncation (`chromene C18`) → `tetrahydroquinoline` (Group 2: potent `WO_Ex73`) → `benzomorpholine` (Group 3: `WO_Ex23/C38`, `WO_Ex52/C40`) → `N`-substituted benzomorpholine (Group 4: `WO_Ex24/C52`, `C51`) → `1,2,3,4-tetrahydroquinoxaline` (Group 5: `19/20` clean potent leads).

### 3.2 Leak-Free Open-Source 3D Benchmark `[AI-Observed · AI-UNREVIEWED]`
Live validation of hardened `_david/code/analysis/sar_3d.py` + `bioactivity_eval.py` (`quickCopy=True` aligned poses, true Shape+Color Combo `[0, 2]`, strict **Leave-Template-Out [LTO]** & **Leave-One-Scaffold-Out [LOSO]**, tie-averaged BEDROC/EF, excluding `6` `T_ambig` conflicted rows & `WO_Ex17` from decoy matching) across `35` clean non-EGCG actives (`20` clean potent `T3/T4 <= 500 nM`), `63` clean experimental inactives, and `350` 7D ChEMBL+prior property-matched decoys (`A1` 1D property AUCs: `mw=0.450, clogp=0.554, hbd=0.500, hba=0.556, rot_bonds=0.407, tpsa=0.415, ring_count=0.489`):

| Scorer (True Shape+Color `[0, 2]`) | `A2` Potent (`20`) vs. Matched Decoys (`AUC / BED20 / EF5%`) | `B2` Potent (`20`) vs. `63` Real Inactives (`AUC / BED20 / EF5%`) | `C1` Non-THQ Actives vs. `63` Inactives (`AUC / BED20 / EF5%`) | `C2` Non-THQ Actives vs. Matched Decoys (`AUC / BED20 / EF5%`) |
| :--- | :---: | :---: | :---: | :---: |
| `2D ECFP4 -> EGCG` (Neg Control) | `0.8244 / 0.4270 / 4.00` | `0.2163 / 0.0001 / 0.00` | `0.4625 / 0.2541 / 1.68` | `0.7335 / 0.4735 / 5.50` |
| `3D EGCG 1:1 TanimotoCombo` | `0.7226 / 0.2531 / 3.00` | `0.6167 / 0.1039 / 0.00` | `0.4574 / 0.2557 / 1.68` | `0.5620 / 0.2780 / 1.83` |
| **`3D EGCG TverskyCombo (0.2/0.8)`** | **`0.8862 / 0.5468 / 6.00`** | **`0.6802 / 0.0437 / 0.00`** | `0.5339 / 0.0980 / 0.00` | **`0.7140 / 0.5333 / 5.50`** |
| `3D THQ Triad Max (Strict LTO)` | `0.9691 / 0.9658 / 11.00` | `0.8968 / 0.8167 / 3.32` | `0.5180 / 0.0545 / 0.00` | `0.5910 / 0.6725 / 7.33` |
| **`3D Multi-Template Top-2 (Strict LTO)`** | **`0.9587 / 0.9625 / 11.00`** | **`0.8563 / 0.6921 / 3.32`** | **`0.6032 / 0.3116 / 1.68`** | **`0.7980 / 0.6786 / 9.17`** |
| **`3D Multi-Template Top-2 (Strict LOSO)`** | **`0.9233 / 0.9176 / 11.00`** | **`0.8579 / 0.7210 / 3.32`** | `0.5613 / 0.2218 / 1.68` | `0.6400 / 0.6304 / 7.33` |

- **Key `[AI-Observed]` Takeaways:**
  - Candidate-fit asymmetric **`3D EGCG TverskyCombo (0.2/0.8)`** beats symmetric `1:1 TanimotoCombo` on **every single split** (`+0.06` to `+0.16` AUC) because compact `250 Da` hops fit inside bulky `458 Da` EGCG without size penalty.
  - **`3D Multi-Template Top-2`** retains strong leak-free generalization even under strict **LOSO** (`0.923` vs decoys, `0.858` vs real inactives), while honestly exposing modest non-THQ vs real-inactive separation (`C1 LOSO AUC = 0.561`) — reinforcing why novel DrugEx scaffolds must never be discarded solely on THQ-anchored scores.
  - **`Pharm3D` retired** (feature-count bias `r = +0.67`, sub-random de-leaked AUC) and **`NMNAT2FieldMap` demoted** to qualitative PyMOL visual inspection only (after fixing `quickCopy=True` + exterior vdW interior masking `< 2.0 Å`).

---

## 4. What Fails — Experimental Activity Cliffs, Traps & DMPK Liabilities

### 4.1 Hard SAR Traps vs. DMPK Liabilities (`evaluate_nmnat2_sar_flags`, `0/20` clean potent FPs) `[Paper-Verified]`
**Hard experimental inactive-core traps (`any_hard_sar_trap`):**
1. **Flavones / chromones / coumarins / chroman-4-ones / dihydrocoumarins (`trap_flavone_chromone`):** Planar chromones (`WO_Ex02, 07, 09, 10`; borderline patent-only `WO_Ex03` is `T_ambig`) and saturated chroman-4-ones / dihydrocoumarins (`WO_Ex04, 11, 13, 15, 16, 54`) abolish activity (`Tribble 2024 p. 5`).
2. **2H-1,4-Benzoxazin-3(4H)-one lactams (`trap_benzoxazinone_lactam`):** `9/9` inactive at `5 µM` (`WO_Ex25, 40–43, 46, 48–50`).
3. **Fully aromatized quinoxalines (`trap_aromatic_quinoxaline`):** `CUR_4c-Ar`, `WO_Ex39`, and `CUR_3b-Ar` *(note Table 2 prints `1.7` at `5 µM` contradicting Cuřínová prose p. 921 "no significant activity" → flagged `T_ambig`)*.
4. **N-Acylated / N-sulfonylated THQs (`trap_n_acyl_or_sulfonyl_thq`, `[CX4][CX4]`):** `CUR_9a–c`, `10a` abolish activity.

**Advisory / Source-Conflicted SAR Flags (annotated, not blindly fused into hard traps):**
- **3,4-Dihydroquinoxalin-2(1H)-one lactams (`trap_oxo_thq_lactam`):** `CUR_6a` untested, `6b` absent from Table 2, `11a–b` inactive, while `WO_Ex74 (6c)` has non-monotonic `1.50–1.57×` at `500 nM` vs `1.06×` at `5 µM` (`T_ambig`).
- **Di-N-alkylated THQs (`trap_di_n_alkyl_thq`, `[CX4][CX4]`):** `CUR_8a` inactive; `WO_Ex64 (7e)` is `1.26×` at `500 nM` (`inactive`) yet `1.60–1.95×` at `5 µM` despite prose saying "virtually inactive" (`T_ambig`). Mono-N-alkylation: `CUR_7a` is `1.20×` at `500 nM` (weak), while `7b–d` retain `~1.5×` at `500 nM`.

**Separate DMPK / Stability Liabilities (`any_dmpk_liability`):**
- `is_oxidizable_thq` (strictly `[CX4][CX4]` non-amide/sulfonamide NH — `0` lactam FPs!), `liab_catechol_pyrogallol` (`EGCG`, `WO_Ex17`, `WO_Ex55–56, 58, 62` — note `WO_Ex57` is a monophenol, NOT a catechol!), `liab_ester` (esterase lability), and `liab_methylenedioxyphenyl_mbi` (CYP2D6/3A4 MBI alert).

### 4.2 Top Same-Concentration `rdMMPA` Cliffs (`69` pairs, `maxCuts <= 2`) `[AI-Observed]`
From `_david/results/bioactivity_eval/nmnat2_experimental_mmps.tsv` (strictly same-concentration deltas, zero loop clobber):
- **`R3` Para-Substituent Cliff (`500 nM`):** `CUR_4g (p-iPr, 2.00×)` / `CUR_R-4b (p-Me, 1.95×)` / `CUR_4f (o-F, 1.95×)` / `CUR_4c (p-Cl, 1.88×)` >> `WO_Ex70/4e (p-OMe, 0.95×; Δ = 0.93–1.05)` & `CUR_4d (p-F, 1.07×; Δ = 0.86–0.93)`; `CUR_3c (2.01×)` >> `WO_Ex69/3e (1.16×; Δ = 0.85)`.
- **Endocyclic `N-H` Disruption (`500 nM`):** `WO_Ex63 (2.09×)` >> `WO_Ex65 (1.04×, Δ = 1.05)` & `CUR_7a (1.20×, Δ = 0.89)`; `CUR_3c (2.01×)` >> `CUR_10a (N-SO2Me, 1.25×, Δ = 0.76)`.
- **6-Position Steric Cliff (`500 nM`):** `CUR_3c (6-F, 2.01×)` >> `CUR_5a (6-CF3, 1.20×)` / `CUR_5b (6-Me, 1.30×)` / `CUR_5c (6-OMe, 1.30×)`.

---

## 5. Chemical Stability, DMPK Bottlenecks & Calibrated Triage Architecture

1. **Oxidative Aromatization (`[Paper-Verified]` `Cuřínová Table 1` & `WO2024170772A1 Table 19`):** Unsubstituted THQ `3c` aromatizes to inactive `3c-Ar` (`23%` in `1 M HCl` 24 h; `100%` immediate in `NaH`; spontaneous in unfrozen DMSO); Patent `Table 19` 4 h plasma stability `46–73%` (`f_u = 1.28–6.51%`).
2. **Poor Aqueous Solubility (`[Paper-Verified]` `Cuřínová p. 922` & `WO2024170772A1 Table 20`):** Patent kinetic solubility: **`9.4–34.9 µM`** (`WO_Ex73: 9.4`, `WO_Ex23: 12.7`, `WO_Ex69: 21.3`, `WO_Ex71: 34.8`, `WO_Ex63: 34.9 µM`). **`[AI-Observed]` Warning:** Delaney `ESOL` overestimates these 5 compounds by `+0.43` to `+1.07` log units and correlates **negatively** (`r = -0.692`) due to missing crystal-packing/melting-point terms!
3. **Lipophilicity & Microsomal Stability (`[Paper-Verified]` `Cuřínová p. 922`):** Measured `1.9 < log P < 2.9` with good Caco-2 permeability / low efflux; poor MLM stability across all tested THQs (`ER > 0.8`); HLM improved for `3f` *(and text cites `4d`, though `4d` is absent from the listed 8-compound DMPK panel `(1, 3e, 3d, 3f, 4c, R/S-4b, 4f)` — verify Fig. S167 before citing `4d`!)*. **`[AI-Observed]` Warning:** RDKit Crippen `cLogP` overestimates measured THQ `log P` by **`+1.0–1.3` log units** (`n = 19` clean potent THQ median `cLogP = 3.852`, `ESOL = -4.282`, `CNS MPO = 3.351`), so hard `cLogP <= 4.5` or `CNS MPO >= 4.0` walls reject up to `95%` of real potent NMNAT2 leads!
4. **Hardened Post-Hoc Triage Funnel (`bioactivity_eval score`):**
   - **Hard Stage 1 (Drug-like Floor):** `MW <= 500`, `RotB <= 8`, `HBD <= 5`, `HBA <= 10`, `TPSA <= 140`, `SA <= 4.5`, `QED >= 0.40`.
   - **Hard Stage 2 (Calibrated Alerts):** `PAINS_A + PAINS_B + CHEMBL_Glaxo` (`0/20` clean potent FPs; `BRENK/NIH/LINT` diagnostic only).
   - **Stage 3 (3D Shape+Color FIRST on Stage 1+2 Survivors):** Multi-template `TanimotoCombo` + EGCG `TverskyCombo (0.2/0.8)` across diverse Murcko scaffolds, prioritizing `advisory_clean_core == 1` (no hard SAR trap, no oxidizable THQ / ester / MBI / catechol).
   - **Stage 4 (Soft Advisory ADMET Annotations — NEVER hard rejection walls):** `cLogP`, `TPSA`, `ESOL LogS`, `CNS MPO`, `undef_stereo`, `advisory_high_clogp`, `advisory_low_esol`.

---

## 6. Verified Errata Ledger & Non-Negotiable Guardrails

- **Off-Target `DNMT1` Guardrail:** Human `DNMT1` (`P26358`, `EC 2.1.1.37`, `PDB 4WXX`, `ChEMBL1993`) is an unrelated nuclear SAM-dependent DNA methyltransferase linked to EGCG purely via PAINS polyphenol promiscuity — never import DNMT1 pharmacophores, actives, or docking protocols.
- **Tribble (2024) Errata `[Paper-Verified]`:**
  - `Fig. 8D` caption (`p. 10`) misprints *"negative electrostatics (blue, at C1)"*; main text (`p. 5`) & legend confirm **positive electrostatics / HBD**.
  - `p. 5` calls `C56` *"Groups 2 and 3"* (`C56` is Group 5 THQ); `Data availability` (`p. 13`) prints `1KQN17` (`1KQN`); `MOESM1 Fig. S4A–B` misprints `NMNAT1(1NUS)` (`NMNAT3(1NUS)`); `MOESM1 Fig. S8B` prints `"0.5 µM and 0.5 µM"` (actually `0.5` & `50 µM`); `MOESM4` copy-pasted `C33`'s SMILES onto `C36` (fixed in our curated TSV).
- **Cuřínová (2026) Errata `[Paper-Verified]`:**
  - `Table 2` (`p. 920`) misprints `R3 = H` for `7a–7e` (`Scheme 3` & `WO2024170772A1 p. 114` prove `R3 = Ph`); `Scheme 3` (`p. 918`) swaps `7e`/`7a`, `3b-Ar`/`3a-Ar`, prints `11a` with `p-Cl-Ph` (actually `Ph`), and cites starting `6b, 6c` instead of `6a`.
  - `Table 1` `3c` HCl 24h = `23%` vs text `22%` vs SI `3a`; `p. 921` omits `nM` in `"(50, 500, and 5 μM)"`, prints `"tetrahydroquinazoline"` (`quinoxaline`), and misnumbers SI pointers (`Fig. S158 → S166`, `Fig. S159 → S167`); `p. 922` prints `"reflux"` (**efflux**) and lists `4d` for HLM outside the 8-compound DMPK panel.
- **WO2024170772A1 Errata `[Paper-Verified]`:** Examples `19, 24, 31, 36` misprint `ethenone` for `ethanone`; `Ex. 65` draws `N4-Me` vs Cuřínová `7a` `N1-Me`; `WO_Ex71 (3d)` vs `CUR_4d` has a `500 nM` regioisomer conflict (`2.05` vs `1.068` → `T_ambig`).
- **Protonation Guardrail (`PROTONATE = False` MANDATORY on EGCG) `[AI-Observed Live Code]`:**
  - `dimorphite_dl/smarts/site_substructures.smarts:180` maps all phenols/catechols/pyrogallols to `mean_pKa = 7.065 ± 3.28` (skewed by nitrophenols), causing upstream `drugex/training/scorers/protonation.py:35` at `pH = 7.4` to deprotonate all 8 EGCG `-OH` groups (`q = -8`, `8 → 0` H-bond donors!). At true physiological pH `7.4`, EGCG ($\text{p}K_{a1} \approx 7.6\text{–}7.8$) is predominantly neutral and `0/20` clean potent Brancale leads protonate. Keep `PROTONATE = False`.
- **No Small-N QSAR / No RL Overfitting Guardrail:** Never feed wet-lab labels into RL rewards or train black-box supervised classifiers on this `n = 105` THQ-dominated dataset.

---

## 7. CLI Recipes

```bash
PY="$HOME/.local/share/venvs/global/bin/python"

# 1. Extract same-concentration rdMMPA cliffs (maxCuts <= 2) from the 107-cpd curated TSV
$PY -m _david.code.analysis.bioactivity_eval mmps

# 2. Run [AI-UNREVIEWED] leak-free Pillar 2 benchmark (strict LTO + LOSO + 7D ChEMBL/prior decoys)
$PY -m _david.code.analysis.bioactivity_eval benchmark --decoy-ratio 10 --workers 2

# 3. Triage any DrugEx run (Stage 1+2 calibrated hard gates -> Stage 3 3D Shape+Color -> Soft Stage 4 ADMET)
$PY -m _david.code.analysis.bioactivity_eval score _david/output/new_runs/<run_dir> --top-3d 50 --workers 2
```
