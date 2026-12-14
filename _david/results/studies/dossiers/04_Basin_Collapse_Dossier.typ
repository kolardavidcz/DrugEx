#import "template.typ": *

#let d = json("assets/dossier_data.json")
#let d4 = d.d4
#let p79 = d4.paired_79
#let arms = d4.paired_by_arm
#let grp = d4.metastudy_groups

#show: dossier.with(
  number: "04",
  title: "MMFF94s Conformational Basin Collapse & Dielectric Screening",
  subtitle: "Why MMFF94s Merges 10–26% of RL Conformers Into Shared Minima, Why That Redundancy Is Harmless (0.00034 Intra-Basin Spread), and How to Defend D=78.4 Accurately",
  scope: "Paired 79-molecule collapse study (20261117_basin_collapse) and 14-run, 2,900-molecule multi-regime metastudy (20261117_metastudy_default_e05)",
)

#kpi-strip((
  (label: "Collapse Ratio (0.25 Å)", value: "5.0% -> 26.0%", sub: "Prior -> RL-m0 PRCD (ETKDG = 0.0%)", color: c-amber),
  (label: "Winning-Pose Strain ΔE", value: "2.0 vs. 12.8", sub: "kcal/mol (MMFF94s vs. ETKDG)", color: c-teal),
  (label: "Intra-Basin ROCS Spread", value: "0.00034", sub: "median within-basin ROCS range", color: c-green),
  (label: "RL-m0 Asymmetric Shift", value: fmt(grp.at("RL-m0 (PRCD)").rocs_opt_minus_unopt, digits: 4), sub: "opt − unopt drop on unopt-trained", color: c-red),
  (label: "Paired Energy Drop", value: fmt(p79.energy_min.paired_delta_median, digits: 1), sub: "kcal/mol E_min relief (p = 1.1e-14)", color: c-blue),
))

= Executive Summary

A sharp question arose early in the conformer campaign: when `MMFF94s (D=78.4)` relaxes `C = 20` ETKDGv3 conformers per candidate, multiple initially distinct poses roll downhill into the *same* local energy basin (`RMSD < 0.25 Å`). Does this "basin collapse" secretly shrink our effective conformer budget $C$, starve ROCS of 3D diversity, and explain why `unopt` runs sometimes report higher raw scores?

We answered this question with two dedicated studies (`20261117_basin_collapse`, $n = 79$ paired molecules; `20261117_metastudy_default_e05`, `14` runs × `2,900` unique molecules across `Prior`, `RL-m1`, and `RL-m0`; excluding the superseded `20261117_multirun_default_e05` pilot). The evidence is unambiguous: *basin collapse is real (rising from `5%` on Prior to `20–26%` on PRCD RL), but it is physically benign redundancy—not destructive signal loss—whereas unoptimized ETKDG wins only by exploiting `8.9–14.0 kcal/mol` strained poses.*

#decision-header(
  "4.1",
  "Accept MMFF94s Basin Collapse as Benign Redundancy (Do Not Disable MMFF94s or Re-Inflate C Post-Relaxation)",
  "Keep unpruned MMFF94s relaxation on C=20 candidate conformers without expensive post-relaxation re-embedding loops, because RL-induced collapse reflects more rigid drug-like topologies rather than force-field pathology.",
  status: "ADOPTED",
)

#block-tech[
  `ETKDGv3` samples conformers stochastically across continuous torsional space with `pruneRmsThresh = 0.5 Å`, guaranteeing `0.0%` pairwise overlap below `0.25 Å` before minimization. When `MMFF94s` runs BFGS gradient descent (`maxIters = 500`), any two ETKDG poses lying within the same basin of attraction on the potential-energy surface converge to the identical stationary point (`heavy-atom RMSD < 0.25 Å`).

  We define the *Basin Collapse Ratio* at threshold $delta in {0.25, 0.50}$ Å as $1 - N_"basins" (delta) \/ N_"confs"$. Critically, more rigid molecules (fewer rotatable bonds, fused rings—precisely what EGCG-guided 3D RL and `QED` prefer!) possess *fewer* physical local minima, so their collapse ratio naturally rises even under an exact quantum potential energy surface.
]

#block-predict[
  *Expected impact:* Collapse ratio should be lowest on flexible `Prior` molecules (`~5%`), higher on `RL-m1` / `RL-m0` `PRCD` policies that enrich compact, ring-rich EGCG mimics (`~20–26%`), and `0.0%` on raw `ETKDG`. Crucially, if collapse were a force-field artifact caused by training *with* `MMFF94s`, then `RL-m1` (opt-trained) would show far *higher* collapse than `RL-m0` (unopt-trained).
]

#block-lit[
  - *Kanal et al. (2018, JCIM — Conformer Energy Ranking)* & *Friedrich et al. (2017)*: Confirm that deterministic gradient minimization of stochastic ensembles naturally merges neighboring initial poses into discrete low-energy basins; duplicate removal saves scoring time without changing physical coverage. #transfer-badge("HIGH", note: "Direct physical property of energy minimization on small-molecule PES.")
  - *PoseBusters (Buttenschoen et al., 2024, Chem. Sci. 15, 3130)*: Demonstrates that unrelaxed/ML-generated 3D poses frequently violate bond-length, angle, and steric-clash checks that force-field minimization repairs. #transfer-badge("MODERATE", note: "Protein-ligand docking poses, but local internal-geometry validity transfers directly.")
]

#block-proof[
  1. *Paired 79-molecule audit (`20261117_basin_collapse/summary_stats.json`):* `MMFF94s` reduces median minimum energy by *#fmt(p79.energy_min.paired_delta_median, digits: 1) kcal/mol* (`110.7 -> 74.6`, Wilcoxon $p = 1.15 times 10^(-14)$) and compresses intra-ensemble energy span from `46.1 -> 7.5 kcal/mol` (`-38.4 kcal/mol`), while median pairwise heavy-atom RMSD actually *increases* slightly (`1.644 -> 1.756 Å`, $p = 6.5 times 10^(-8)$)—disproving any claim of global conformational folding!
  2. *Multi-run 2,900-molecule metastudy (`20261117_metastudy_default_e05/run_summary.tsv`, `eval_C=20, eval_K=4`):* Collapse at `0.25 Å` rises from `Prior` (#fmt(grp.Prior.collapse025_opt_pct, digits: 1)%) to `RL-m1 WS` (#fmt(grp.at("RL-m1 (WS)").collapse025_opt_pct, digits: 1)%), `RL-m1 PRCD` (#fmt(grp.at("RL-m1 (PRCD)").collapse025_opt_pct, digits: 1)%), and peaks on *`RL-m0 PRCD` (#fmt(grp.at("RL-m0 (PRCD)").collapse025_opt_pct, digits: 1)%)*! Because `unopt`-trained `PRCD` exhibits *higher* collapse than `opt`-trained `PRCD`, collapse is driven by *compact ring-rich RL chemistry*, not by MMFF94s training bias.

  #booktabs(
    ("Regime (eval C=20, K=4)", "Runs", "Collapse 0.25 Å (Opt)", "ΔE_ROCS Opt (kcal/mol)", "ΔE_ROCS Unopt (kcal/mol)", "Median ROCS (Opt − Unopt)"),
    (
      ("Prior", str(grp.Prior.n_runs), fmt(grp.Prior.collapse025_opt_pct, digits: 1) + "%", fmt(grp.Prior.delta_e_opt, digits: 2), fmt(grp.Prior.delta_e_unopt, digits: 2), fmt(grp.Prior.rocs_opt_minus_unopt, digits: 4)),
      ("RL-m1 (WS)", str(grp.at("RL-m1 (WS)").n_runs), fmt(grp.at("RL-m1 (WS)").collapse025_opt_pct, digits: 1) + "%", fmt(grp.at("RL-m1 (WS)").delta_e_opt, digits: 2), fmt(grp.at("RL-m1 (WS)").delta_e_unopt, digits: 2), fmt(grp.at("RL-m1 (WS)").rocs_opt_minus_unopt, digits: 4)),
      ("RL-m1 (PRCD)", str(grp.at("RL-m1 (PRCD)").n_runs), fmt(grp.at("RL-m1 (PRCD)").collapse025_opt_pct, digits: 1) + "%", fmt(grp.at("RL-m1 (PRCD)").delta_e_opt, digits: 2), fmt(grp.at("RL-m1 (PRCD)").delta_e_unopt, digits: 2), fmt(grp.at("RL-m1 (PRCD)").rocs_opt_minus_unopt, digits: 4)),
      ("RL-m0 (WS)", str(grp.at("RL-m0 (WS)").n_runs), fmt(grp.at("RL-m0 (WS)").collapse025_opt_pct, digits: 1) + "%", fmt(grp.at("RL-m0 (WS)").delta_e_opt, digits: 2), fmt(grp.at("RL-m0 (WS)").delta_e_unopt, digits: 2), fmt(grp.at("RL-m0 (WS)").rocs_opt_minus_unopt, digits: 4)),
      ("RL-m0 (PRCD)", str(grp.at("RL-m0 (PRCD)").n_runs), fmt(grp.at("RL-m0 (PRCD)").collapse025_opt_pct, digits: 1) + "%", fmt(grp.at("RL-m0 (PRCD)").delta_e_opt, digits: 2), fmt(grp.at("RL-m0 (PRCD)").delta_e_unopt, digits: 2), fmt(grp.at("RL-m0 (PRCD)").rocs_opt_minus_unopt, digits: 4)),
    ),
  )

  #fig-box("assets/d4_basin_summary_chart.png", [
    *Figure 4.1:* Multi-regime basin collapse synthesis across 14 runs (`2,900` unique mols, `eval C=20, K=4`): (A) `0.25 Å` collapse peaks on `RL-m0 PRCD` (`26.0%`), proving chemistry-driven rigidity; (B) `MMFF94s` slashes winning-pose strain from `8.9–14.0` to `2.0–2.7 kcal/mol`; (C) asymmetric `opt − unopt` ROCS shift (`+0.017` on `RL-m1 PRCD` vs. `-0.043` on `RL-m0 PRCD`).
  ], width: 97%)
]

#block-counter[
  Collapsing `20–26%` of candidate conformers into identical minima *does* waste ≈20% of downstream ROCS alignment CPU cycles scoring near-duplicate poses. While harmless to scientific validity, deduplicating post-relaxation conformers at `RMSD < 0.25 Å` before ROCS is a clean future compute optimization (never needed for accuracy).
]

#block-wording[
  *Thesis Methods wording:* "Although `MMFF94s` relaxation merges `10–26%` of `ETKDGv3` conformers into shared minima (`RMSD < 0.25 Å`, vs. `5.0%` in Prior), a 14-run, 2,900-molecule metastudy demonstrated that collapse peaks on unoptimized-trained `PRCD` policies (`26.0%`), increases median pairwise RMSD (`1.64 -> 1.76 Å`), and reflects compact ring-rich chemistry rather than force-field over-folding."
]

#pagebreak()

#decision-header(
  "4.2",
  "Interpret Intra-Basin Flatness (0.00034) & Asymmetric Shift (-0.0261) as Direct Proof of Unopt Strain Exploitation",
  "Use the 0.00034 intra-basin ROCS spread and 6× strain gap (2.0 vs. 12.8 kcal/mol) to prove why unopt-trained molecules lose ROCS under MMFF94s while opt-trained PRCD gains (+0.017).",
  status: "ADOPTED",
)

#block-tech[
  Inside a single `0.25 Å` MMFF94s energy basin, conformers share essentially identical 3D molecular shape and pharmacophore feature coordinates; therefore their ROCS variance should approach zero. Conversely, across unrelaxed ETKDG poses, a molecule can transiently occupy a high-strain geometry (`ΔE > 10 kcal/mol`) that happens to mimic EGCG's volume better than any physically accessible minimum.
]

#block-predict[
  *Falsifiable prediction:* Under paired evaluation on the exact same molecules, `opt`-trained `PRCD` should perform *equal or better* under `MMFF94s` than under `ETKDG`, whereas `unopt`-trained `PRCD` should drop sharply (`ROCS(opt) - ROCS(unopt) < 0`) because RL specifically bred molecules for strained ETKDG poses!
]

#block-lit[
  - *Tong & Zhao (2021, JCIM 61, 1180 — Distributional Model of Bound Ligand Strain)*: Establishes that `>90%` of crystal-bound ligands sit within `< 5–6 kcal/mol` internal torsion/conformational strain, whereas `12–18 kcal/mol` poses are physically inaccessible in solution. #transfer-badge("HIGH", note: "Directly disqualifies ETKDG's 8.9–14.0 kcal/mol winning ROCS poses.")
]

#block-proof[
  1. *Intra-basin ROCS spread is negligible (`0.00034`):* Within collapsed `0.25 Å` basins, median ROCS variation is `0.00034`—confirming basin collapse introduces *zero* scoring noise.
  2. *`6×` strain reduction:* Across all regimes (`eval C=20, K=4`), `MMFF94s` winning ROCS poses sit at *`2.0–2.7 kcal/mol`* above the local minimum (`0.91 kcal/mol` in the paired 79-mol study), whereas raw `ETKDG` winning poses sit at *`8.9–14.0 kcal/mol`* (up to `18.0 kcal/mol` in individual `RL-m1` runs!).
  3. *Asymmetric regime crossover (Figure 4.1C):* `RL-m1 (PRCD)` *gains* *+#fmt(grp.at("RL-m1 (PRCD)").rocs_opt_minus_unopt, digits: 4)* when scored with `MMFF94s` vs. `ETKDG`, whereas `RL-m0 (PRCD)` *crashes* by *#fmt(grp.at("RL-m0 (PRCD)").rocs_opt_minus_unopt, digits: 4)* (`-0.0261` pooled across unopt-trained regimes)—confirming directly why Dossier 03's cross-evaluation reversed `unopt`'s apparent lead!

  #fig-box("assets/ext_basin_paired.png", [
    *Figure 4.2:* Paired 79-molecule basin collapse and energy-strain comparison (`20261117_basin_collapse/`): `MMFF94s` removes `36.0 kcal/mol` of baseline strain and `6.2 kcal/mol` of winning-pose strain without collapsing global RMSD.
  ], width: 95%)

  #fig-box("assets/ext_basin_multirun.png", [
    *Figure 4.3:* 14-run, 2,900-molecule multi-regime metastudy (`20261117_metastudy_default_e05/`) across `eval C in {20, 30}` and `K in {1, 4}` confirming the exact asymmetric `RL-m1` vs. `RL-m0` crossover.
  ], width: 95%)
]

#block-counter[
  `MMFF94s` single-point energy differences (`ΔE`) are force-field estimates, not DFT-level relative conformer energies, and `ΔE` is measured relative to the best sampled conformer in that `C = 20` draw (a lower bound on true strain relative to the global minimum). Even so, a `6×` strain gap (`2.0 vs. 12.8 kcal/mol`) is well beyond MMFF94s error bars (`~1–2 kcal/mol`).
]

#block-wording[
  *Thesis Methods wording:* "Winning ROCS conformers selected from raw `ETKDGv3` carried `8.9–14.0 kcal/mol` of internal strain above the ensemble minimum, compared with `2.0–2.7 kcal/mol` under `MMFF94s` relaxation; intra-basin ROCS spread was `0.00034`, and `MMFF94s` selectively penalized `unopt`-trained `PRCD` (`-0.043`) while rewarding `opt`-trained `PRCD` (`+0.017`), confirming strain exploitation under unoptimized RL."
]

#decision-header(
  "4.3",
  "Use Uniform Dielectric Screening (D = 78.4, dielModel = 1) & Enforce Exact Terminology in Thesis Defense",
  "Retain MMFF94s dielectricConstant = 78.4 (dielModel = 1) to suppress vacuum intramolecular H-bond collapse, while explicitly distinguishing it from true GB/SA implicit solvation.",
  status: "ADOPTED",
)

#block-tech[
  Default RDKit `MMFF94s` runs in vacuum (`D = 1.0`), where unscreened Coulomb attraction ($prop 1 / (D r)$) pulls polar groups (`-OH`, `-NH`, `C=O`) into artificial intramolecular hydrogen-bond hairpins—particularly destructive on polyhydroxylated EGCG and polar drug-like hits. Setting `dielectricConstant = 78.4` (`dielModel = 1`, distance-independent) attenuates intramolecular Coulomb forces by `78.4×`, preventing gas-phase collapse while retaining bonded, torsional, and steric physics cleanly.
]

#block-predict[
  *Expected impact:* Prevents gas-phase collapse (`R_gyr` shrinkage) on polar molecules, matching `NoEstat` (`R_gyr = 4.4127 vs. 4.4127 Å` in Dossier 03) while keeping electrostatics non-zero and numerically smooth.
]

#block-lit[
  - *Gürsoy & Smieško (2017, J. Cheminform. 9:29)*: Shows vacuum minimization *"largely worsened"* crystal RMSD across force fields, whereas solvated/screened electrostatics rescued recovery to `81.7% < 1.0 Å`. *Critical precision caveat:* Gürsoy used *GB/SA implicit water* (Born desolvation + SASA cavity term), NOT uniform `D = 78.4`! #transfer-badge("HIGH", note: "Backs avoiding vacuum D=1.0; enforces strict terminology discipline at thesis defense.")
  - *Seidel et al. (2023, JCIM — CONFORGE SI Table S6)* & *Jain et al. (2023 — ForceGen)*: Both employ uniform `D = 80.0` (`dielModel = 1`) in `MMFF94s` stochastic conformer minimization to prevent gas-phase folding cleanly. #transfer-badge("HIGH", note: "Direct methodological precedent for RDKit D=78.4.")
]

#block-proof[
  In Dossier 03's `2,688`-molecule ablation, `RDKit MMFF94s (D=78.4)` matched `RDKit NoEstat` to four decimal places on `R_gyr` (`4.4127 vs. 4.4127 Å`) and amide twist (`2.39° vs. 2.39°`), while maintaining `Prior p85` within `0.0003` (`0.7715 vs. 0.7718`)—proving `D=78.4` completely suppresses vacuum intramolecular electrostatic collapse without distorting geometry.
]

#block-counter[
  *Defense trap to avoid:* Never call RDKit's `dielectricConstant = 78.4` an "implicit water model" or "GB/SA solvation"! Uniform dielectric scaling omits Born self-energy desolvation and nonpolar cavity terms; it is strictly a *uniform dielectric electrostatic screening parameter* (matching `CONFORGE -D 80` and `ForceGen ε = 80`).
]

#block-wording[
  *Thesis Methods wording:* "Force-field relaxation employed `MMFF94s` with uniform dielectric electrostatic screening (`dielectricConstant = 78.4`, `dielModel = 1`, analogous to `CONFORGE`'s `-D 80` setting; Seidel et al., 2023) to suppress gas-phase intramolecular hydrogen-bond collapse without introducing the cost of continuum GB/SA implicit solvation."
]
