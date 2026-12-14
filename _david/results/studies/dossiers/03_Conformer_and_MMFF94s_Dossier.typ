#import "template.typ": *

#let d = json("assets/dossier_data.json")
#let d3 = d.d3
#let ce = d3.cross_eval
#let wc = d3.winners_curse_top6
#let cf = d3.conforge_physical
#let sr = d3.egcg_self_recovery
#let p85 = d3.egcg_prior_p85

#show: dossier.with(
  number: "03",
  title: "3D Conformer Generation, MMFF94s Relaxation & ROCS Query Design",
  subtitle: "Physical Cross-Evaluation of ETKDGv3 vs. MMFF94s (D=78.4), Multi-Conformer Bank K=4 / C=20, CONFORGE Physical Geometry Ablation, Neutral Protonation & Symmetric TanimotoCombo",
  scope: "Unopt-vs-Opt MMFF94s cross-evaluation (n=140+20), EGCG self-recovery (1,500 cells), Prior-1000 cross-grid, and 5-arm CONFORGE physical geometry ablation (n=2,688 mols)",
)

#kpi-strip((
  (label: "Opt Calibration Drift", value: "0.00e+00", sub: "20/20 bit-exact on MMFF94s ruler", color: c-green),
  (label: "Unopt Clean-Circle Reversal", value: fmt(ce.unopt_mmff_est.ge_p85.est, digits: 1) + " vs. " + str(ce.opt_exact.ge_p85), sub: "raw +52 lead reverses (-60 circles!)", color: c-red),
  (label: "Top-40 Winner's Curse", value: fmt(ce.unopt_shift.top40_mean_delta, digits: 4), sub: "mean ΔROCS (" + fmt(ce.unopt_shift.pct_dropping, digits: 1) + "% drop)", color: c-amber),
  (label: "CONFORGE Amide Twist", value: "0.41° vs. 2.39°", sub: "RTOR flatter, but 1.36× slower ROCS", color: c-blue),
  (label: "Reference Bank", value: "K = 4, C = 20", sub: "Rule B >= 0.5 Å RMSD + MMFF94s", color: c-teal),
))

= Executive Summary

Because human *NMNAT2* (`UniProt Q9BZQ4`) lacks an experimental crystal structure, every RL reward signal flows through 3D ligand-based shape and pharmacophore alignment (`ROCS TanimotoCombo`) against *EGCG*. Small choices in 3D conformer physics—whether to relax ETKDGv3 poses with `MMFF94s (D=78.4)`, how many reference conformers $K$ and candidate conformers $C$ to sample, whether to switch generators (`CONFORGE` vs. `RDKit`), whether to protonate, and whether to use symmetric `TanimotoCombo` vs. asymmetric `Tversky`—directly reshape the RL optimization landscape.

This dossier resolves all four 3D conformer and ROCS design decisions from first principles and raw empirical studies, strictly focused on *physical geometry and NMNAT2 scaffold hopping* (excluding all retired off-target benchmarks).

#decision-header(
  "3.1",
  "Mandate MMFF94s (D=78.4) Conformer Relaxation Over Raw ETKDGv3 in Production RL",
  "Retain MMFF94s (dielectric D=78.4) relaxation for both reference and candidate ensembles: raw ETKDGv3's apparent +52 clean-circle advantage is a ruler artifact that reverses to -60 circles (-0.0723 Top-40 winner's curse) on a common physical MMFF94s ruler.",
  status: "ADOPTED",
)

#block-tech[
  `RDKit ETKDGv3` (Riniker & Landrum, 2015; Wang et al., 2020) embeds 3D coordinates via distance-geometry bounds plus CSD torsion-angle preferences, *without* an explicit non-bonded van der Waals or electrostatic energy minimization step. Consequently, raw `ETKDGv3` ensembles frequently contain strained ring puckers, steric clashes, and high internal strain (`ΔE = 8–18 kcal/mol` above the local minimum; see Dossier 04).

  Relaxing each embedded pose with `MMFF94s` (`dielModel = 1, D = 78.4` electrostatic screening, `maxIters = 500`) projects conformers onto physically accessible local minima. Crucially, comparing an `unopt`-trained RL run against an `opt`-trained run on their *own* respective training rulers is an apples-to-oranges comparison because each run's `p85` desirability cutoff and ROCS scores are measured against different EGCG reference geometries (`unopt p85` = #fmt(ce.thresholds.unopt_self_p85, digits: 4) vs. `opt p85` = #fmt(ce.thresholds.opt_mmff94s_p85, digits: 4)).
]

#block-predict[
  *Falsifiable prediction:* If `unopt` (`20261111_0444_p_m0e10r4c20q1`, raw `973` clean circles) genuinely discovered more physically viable EGCG mimics than `opt` (`20261111_0443_p_m1e10r4c20q1`, `921` clean circles), then re-scoring `unopt`'s clean circles with `MMFF94s` against the relaxed EGCG bank should preserve its `+52` lead and its `Top-20/Top-40` ROCS quality. Conversely, if `unopt` exploited unrelaxed strained geometries ("winner's curse"), its scores should drop sharply under `MMFF94s` relaxation.
]

#block-lit[
  - *Riniker & Landrum (2015, JCIM 55, 2562–2574 — ETKDG)* & *Friedrich et al. (2017, JCIM 57, 2719)*: Show ETKDG generates fast, CSD-informed initial geometries, while force-field relaxation eliminates steric clashes and improves local bond/angle/planarity accuracy. #transfer-badge("MODERATE", note: "Static conformer benchmarks do not experience RL adversarial selection for strained poses.")
  - *Perola & Charifson (2004)* & *Tong & Zhao (2021)*: Bound drug-like ligands overwhelmingly occupy low-strain conformations (`< 3–5 kcal/mol` above local minimum). #transfer-badge("HIGH", note: "RL without MMFF94s actively selects 10–18 kcal/mol strained poses that fail physically.")
]

#block-proof[
  Our stratified cross-evaluation (`cross_eval_unopt_vs_opt.py`, `n = 140` unopt clean circles: full census of Top-40 + 100 stratified across remaining 933 circles, plus `n = 20` opt calibration controls) settled the question decisively:
  1. *Zero ruler drift:* `20/20` `opt` calibration controls reproduced their stored ROCS scores to *`0.00e+00` max absolute error* (`frac_within_1e-5 = 1.000`).
  2. *Complete reversal of unopt's `+52` lead:* On the common physical `MMFF94s` ruler (`>= p85 = 0.8142`), `unopt`'s `973` clean circles shrink to *#fmt(ce.unopt_mmff_est.ge_p85.est, digits: 1)* (95% CI [#fmt(ce.unopt_mmff_est.ge_p85.ci95_lo, digits: 1), #fmt(ce.unopt_mmff_est.ge_p85.ci95_hi, digits: 1)]) — *strictly below `opt`'s exact #str(ce.opt_exact.ge_p85)*! Even under a generous upper bound assuming every failing multi-member circle rescues a sibling (#fmt(ce.unopt_mmff_est.ge_p85_upper_bound_if_multimember_promotes.est, digits: 1)), `opt` still leads (`921`).
  3. *Severe Top-40 Winner's Curse:* Overall *#fmt(ce.unopt_shift.pct_dropping, digits: 1)%* of `unopt` circles lose ROCS under `MMFF94s` (pop mean Δ = #fmt(ce.unopt_shift.pop_delta_rocs.mean, digits: 4)), and on the *Top-40 census*, mean ROCS collapses by *#fmt(ce.unopt_shift.top40_mean_delta, digits: 4)* (`Top-20` drops from `1.1657` → #fmt(ce.unopt_mmff_est.top20_from_top40_rocs, digits: 4) vs. `opt`'s exact #fmt(ce.opt_exact.top20_rocs, digits: 4)). Rank \#1 of `unopt` (`1.2901`) crashes by *`-0.2884`* to `1.0018` (`ΔShape = -0.155`, `ΔColor = -0.133`, Figure 3.2)!

  #booktabs(
    ("Metric (Common MMFF94s Ruler)", "Opt (Exact)", "Unopt (Self ETKDG)", "Unopt -> MMFF94s (95% CI)", "Verdict"),
    (
      ("Clean Circles >= p85", str(ce.opt_exact.ge_p85), str(ce.unopt_self_exact.ge_p85), fmt(ce.unopt_mmff_est.ge_p85.est, digits: 1) + " [" + fmt(ce.unopt_mmff_est.ge_p85.ci95_lo, digits: 1) + ", " + fmt(ce.unopt_mmff_est.ge_p85.ci95_hi, digits: 1) + "]", "Opt wins (+60)"),
      ("Clean Circles >= 0.90", str(ce.opt_exact.ge_090), str(ce.unopt_self_exact.ge_090), fmt(ce.unopt_mmff_est.ge_090.est, digits: 1) + " [" + fmt(ce.unopt_mmff_est.ge_090.ci95_lo, digits: 1) + ", " + fmt(ce.unopt_mmff_est.ge_090.ci95_hi, digits: 1) + "]", "Statistical tie"),
      ("Top-20 Mean ROCS", fmt(ce.opt_exact.top20_rocs, digits: 4), fmt(ce.unopt_self_exact.top20_rocs, digits: 4), fmt(ce.unopt_mmff_est.top20_from_top40_rocs, digits: 4), "Opt wins (+0.038)"),
      ("Top-40 Mean ROCS", fmt(ce.opt_exact.top40_rocs, digits: 4), fmt(ce.unopt_self_exact.top40_rocs, digits: 4), fmt(ce.unopt_mmff_est.top40_mean_rocs, digits: 4), "Opt wins (+0.054)"),
      ("Strict rotb<=3 >= p85", str(ce.opt_exact.strict_rotb3_circles), str(ce.unopt_self_exact.strict_rotb3_circles), fmt(ce.unopt_mmff_est.ge_p85_and_rotb_le3.est, digits: 1) + " [" + fmt(ce.unopt_mmff_est.ge_p85_and_rotb_le3.ci95_lo, digits: 1) + ", " + fmt(ce.unopt_mmff_est.ge_p85_and_rotb_le3.ci95_hi, digits: 1) + "]", "Opt wins (+52)"),
    ),
  )

  #fig-box("assets/ext_conf_cross_eval.png", [
    *Figure 3.1:* Stratified cross-evaluation of `unopt` (`20261111_0444_p_m0e10r4c20q1`) vs. `opt` (`20261111_0443_p_m1e10r4c20q1`) on the common `MMFF94s` physical ruler (`unopt_vs_opt_mmff94s_cross_eval/`).
  ], width: 95%)

  #fig-box("assets/d3_winners_curse_2d_gallery.png", [
    *Figure 3.2:* 2D structure gallery of the Top-6 steepest `unopt` winner's-curse collapses from `cross_eval_scores.tsv` (e.g., benzazepine Rank \#1 dropping `-0.288` once ETKDG ring/amide strain is relaxed by `MMFF94s`).
  ], width: 96%)
]

#block-counter[
  *Important nuance:* `MMFF94s` adds ≈12% walltime (`1.98 h` out of `16.67 h` on 32 cores; Dossier 05) and does *not* filter out unparameterized elements (`0.087%` non-DRUG\_10 in `unopt` vs. `0.092%` in `opt`, since `_david/code/rl/conformers.py` keeps unparameterized poses with energy recorded rather than dropping them). Also note that at `ROCS >= 0.90` (`498.1 vs 473`), `unopt` and `opt` tie within 95% CI (`[423.6, 563.7]`), so `unopt`'s failure is sharpest in the *extreme Top-40 tail* (where RL exploits strained geometries) and near the `p85` boundary.
]

#block-wording[
  *Thesis Methods wording:* "Relaxing ETKDGv3 conformers with `MMFF94s` ($D = 78.4$) proved essential to prevent conformational reward hacking: although unoptimized RL initially reported `+52` more clean `#Circles` on its native ETKDG ruler (`973 vs. 921`), cross-evaluation on a common `MMFF94s` physical ruler (`0.00` calibration drift, $n = 20$) reversed its count to `861.4` (`95% CI [814.9, 907.9]`) and exposed a `-0.0723` Top-40 winner's-curse collapse (`72.1%` dropping)."
]

#pagebreak()

#decision-header(
  "3.2",
  "Use K = 4 RMSD-Pruned Reference Conformers (Rule B >= 0.5 Å) and C = 20 Candidate Conformers",
  "Adopt K = 4 energy-sorted, symmetry-aware RMSD >= 0.5 Å EGCG reference conformers paired with C = 20 candidate conformers as the optimal variance–compute Pareto point.",
  status: "ADOPTED",
)

#block-tech[
  EGCG is a flexible polyphenol with 3 ester/glycosidic-like rotatable linkages and 8 phenolic `-OH` groups; its bioactive conformation inside NMNAT2 is unknown. With a single reference conformer (`K = 1`), the entire RL policy chases one arbitrary stochastic snapshot of EGCG's fold. Building a `K = 4` reference bank via *Rule B* (`conformers.build_reference`: embed oversampled pool, relax with `MMFF94s`, sort by ascending energy, greedily accept poses with symmetry-aware heavy-atom RMSD `>= 0.5 Å`) spans distinct low-energy 3D shapes of EGCG while bounding ROCS evaluations to $4 times C = 80$ alignments per candidate.
]

#block-predict[
  *Expected impact:* Raising `K = 1 -> 4` should drastically reduce stochastic seed variance in EGCG self-recovery (`q10` floor rises sharply) and eliminate the `K = 1` single-pose trap without paying the $O(K)$ walltime cost of `K = 10+`. Raising `C = 10 -> 20` recovers flexible-ligand shape alignment, whereas `C = 20 -> 30` yields diminishing returns (`< 0.01` ROCS gain for `+50%` compute).
]

#block-lit[
  - *Gürsoy & Smieško (2017, J. Cheminform. 9:29)*: Only *35.1%* of 809 PDB ligands sit within `< 1.0 Å` of their force-field global minimum—proving `K = 1` global-minimum queries miss nearly two-thirds of bioactive poses! #transfer-badge("HIGH", note: "Direct physical proof against K=1 when crystal pose is unknown.")
  - *Seidel et al. (2023, JCIM — CONFORGE Fig. 9)*: Uses the exact same ascending-energy greedy `RMSD >= 0.5 Å` pruning algorithm as `_david/` Rule B. #transfer-badge("HIGH", note: "Independent validation of our exact Rule B bank algorithm.")
  - *Hawkins et al. (2007)* & *Kirchmair et al. (2009)*: Multi-conformer query ensembles lift 3D shape screening recall significantly when the bioactive pose is unknown, saturating around `20–50` candidate conformers for drug-like flexibility. #transfer-badge("MODERATE", note: "VS database search; in RL, 100k+ molecule evaluations force a tighter C=20 Pareto budget.")
]

#block-proof[
  1. *EGCG self-recovery (`20261111_0604_egcg_final_self_similarity/measurements.tsv`, `C = 20`):* Moving `K = 1 -> 4` under `MMFF94s` lifts median self-recovery from #fmt(sr.MMFF94s_K1_C20.combo_med, digits: 4) to *#fmt(sr.MMFF94s_K4_C20.combo_med, digits: 4)*, raises the worst-decile `q10` floor from #fmt(sr.MMFF94s_K1_C20.combo_q10, digits: 4) to *#fmt(sr.MMFF94s_K4_C20.combo_q10, digits: 4)*, and slashes seed IQR from #fmt(sr.MMFF94s_K1_C20.combo_iqr, digits: 4) down to *#fmt(sr.MMFF94s_K4_C20.combo_iqr, digits: 4)*!
  2. *Prior-1000 cross-grid (`egcg_cross_grid_summary.tsv`):* Under `MMFF94s K=4`, increasing `C = 10 -> 20` lifts the Prior `p85` cutoff by *+#fmt(p85.MMFF94s_K4_C20.p85_cutoff - p85.MMFF94s_K4_C10.p85_cutoff, digits: 4)* (#fmt(p85.MMFF94s_K4_C10.p85_cutoff, digits: 4) → #fmt(p85.MMFF94s_K4_C20.p85_cutoff, digits: 4)), while `C = 20 -> 30` adds only +#fmt(p85.MMFF94s_K4_C30.p85_cutoff - p85.MMFF94s_K4_C20.p85_cutoff, digits: 4) (→ #fmt(p85.MMFF94s_K4_C30.p85_cutoff, digits: 4)) for `+50%` scoring cost.

  #fig-box("assets/ext_conf_egcg_pareto.png", [
    *Figure 3.3:* EGCG self-recovery Pareto frontier across `(method, K, C)` (`20261111_0604_egcg_final_self_similarity/`): `K = 4, C = 20` sits cleanly on the knee of accuracy vs. wall-clock cost.
  ], width: 92%)
]

#block-counter[
  Heavy-atom RMSD pruning (`>= 0.5 Å`) is blind to phenolic `-OH` hydrogen orientations on EGCG, which can still shift `ColorTanimoto` slightly across seeds (captured explicitly in Seidel 2023 caveats). In addition, `K = 4` `PRCD` runs can still show slightly higher `C = 10` `#Scaffold-Circles` on individual seeds (`566` on `C10` vs. `516` on `C20_s46`), so `C = 10` remains a viable compute-saving fallback when queue walltime is tight.
]

#block-wording[
  *Thesis Methods wording:* "Because only ≈35% of drug-like ligands adopt a bioactive pose within 1.0 Å of their global force-field minimum (Gürsoy & Smieško, 2017), EGCG was represented by a $K = 4$ low-energy, symmetry-aware RMSD ($>= 0.5$ Å) reference bank (reducing seed IQR by >60% in self-recovery), scored against $C = 20$ candidate conformers where Prior $p_(85)$ gains saturate."
]

#decision-header(
  "3.3",
  "Retain RDKit ETKDGv3 + MMFF94s (D=78.4) Over CONFORGE / NoEstat in the RL Loop",
  "Keep RDKit ETKDGv3 + MMFF94s (D=78.4) as the production RL conformer engine: CONFORGE cuts embedding CPU 4.5× and flattens amides (0.41° vs. 2.39°), but inflates ROCS alignment time 1.36× and introduces a non-standard C++ dependency.",
  status: "ADOPTED",
)

#block-tech[
  `CONFORGE` (Seidel et al., 2023, CDPKit C++) builds conformers via systematic fragment-tree assembly with `MMFF94s_RTOR` (Wahl 2019 improved amide/ester dihedral parameters), running `NoEstat` in systematic mode and `D = 80` in stochastic ring mode. We ran a 5-arm physical geometry & compute ablation (`20261204_0212_conforge_ablation_v1`, `n = 2,688` molecules) comparing `RDKit MMFF94s (D=78.4)`, `RDKit MMFF94s (NoEstat)`, and three `CONFORGE` variants (`RTOR NoEstat`, `RTOR D=78.4`, `Stock D=78.4`)—evaluating strictly physical geometry, timeouts, and CPU cost (all retired off-target enrichment metrics are excluded).
]

#block-predict[
  *Expected impact:* `CONFORGE` should reduce RDKit ETKDG timeouts (`73 -> <10`) and produce flatter amides (`RTOR` dihedrals) with fewer generation seconds, while producing slightly larger conformer ensembles (`~36` vs. `~32` confs/mol) that increase downstream ROCS alignment time.
]

#block-lit[
  - *Seidel et al. (2023, JCIM 63, 5549–5570 — CONFORGE)*: Shows `CONFORGE` runs `~60×` faster than default RDKit on Platinum Diverse (`0.09s` vs. `6.22s`), though Seidel's Zenodo scripts ran RDKit unpruned in vacuum (`D=1.0`), confounding `RDKit MF < UF`. #transfer-badge("MODERATE", note: "Huge speed win for static DB prep; in DrugEx RL, ROCS alignment & pool LPT dominate end-to-end cost.")
]

#block-proof[
  Physical geometry and compute metrics from `conforge_ablation_v1/summary.json` (`n = 2,688` molecules):
  - `RDKit D=78.4` vs. `RDKit NoEstat` are virtually identical on physical metrics (`amide twist 2.39° vs 2.39°`, `R_gyr 4.4127 vs 4.4127 Å`, `Prior p85 0.7715 vs 0.7718`), confirming `D=78.4` already screens electrostatics cleanly without zeroing partial charges.
  - `CONFORGE RTOR` improves amide planarity (`0.41°` vs. `2.39°`), enforces `100%` intramolecular catechol H-bonding (`1.00` vs. `0.68`), cuts timeouts `9×` (`7–8` vs. `73`), and lowers total CPU from `3.59 h -> 1.82–2.03 h`, *but* outputs more conformers (`35.8` vs. `31.7`), increasing `ROCS` CPU time `1.36×` (`1.45s -> 1.97s/mol`).

  #booktabs(
    ("Arm (n = 2,688 mols)", "Mean Confs", "Timeouts", "Gen CPU (s)", "ROCS CPU (s)", "Total CPU (h)", "Prior p85", "Amide Twist", "R_gyr (Å)"),
    cf.map(r => (
      r.label,
      fmt(r.mean_confs_all, digits: 2),
      str(r.total_timeouts),
      fmt(r.mean_gen_cpu_s, digits: 3),
      fmt(r.mean_rocs_cpu_s, digits: 3),
      fmt(r.total_cpu_h, digits: 3),
      fmt(r.prior_p85_combo, digits: 4),
      fmt(r.rl_amide_med_twist_deg, digits: 2) + "°",
      fmt(r.all_rgyr_mean_A, digits: 3),
    )),
  )
]

#block-counter[
  *Honest engineering trade-off:* `CONFORGE` genuinely produces cleaner amide planarity (`0.41°`) and `9×` fewer timeouts (`7 vs. 73`) at nearly half the CPU hours! We retained RDKit `ETKDGv3 + MMFF94s (D=78.4)` for campaign continuity across all 285+ runs and clean pure-RDKit portability on MetaCentrum PBS nodes, while flagging `CONFORGE` as an attractive Stage-3 rescoring / future-work upgrade.
]

#block-wording[
  *Thesis Methods wording:* "While a 2,688-molecule physical ablation confirmed that `CONFORGE (MMFF94s_RTOR)` lowers generation timeouts (`73 -> 8`) and improves amide planarity (`2.39° -> 0.41°`), RDKit `ETKDGv3 + MMFF94s (D = 78.4)` yielded nearly identical Prior `p85` calibration (`0.771 vs. 0.779`) and `R_gyr` (`4.41 vs. 4.37 Å`), avoided external CDPKit binary dependencies across HPC nodes, and maintained strict comparability across all 285 campaign runs."
]

#decision-header(
  "3.4",
  "Keep Neutral Protonation (PROTONATE = False) & Symmetric TanimotoCombo",
  "Retain neutral canonical protonation (PROTONATE = False) and symmetric TanimotoCombo (50/50 shape+color) rather than extreme 95/5 RefTversky/FitTversky.",
  status: "ADOPTED",
)

#block-tech[
  - *Protonation:* Charging ionizable amines/carboxylates at pH 7.4 inside continuum-free force fields (`MMFF94s`) triggers artificial intramolecular salt-bridge hairpins (collapse onto compact non-bioactive folds). Neutralizing inputs eliminates salt-bridge collapse while preserving neutral EGCG's 8 phenolic `-OH` (`pKa ~ 7.6–9`).
  - *Similarity metric:* Symmetric `TanimotoCombo` ($T_s + T_c in [0, 2]$) penalizes both missing query volume and excess candidate volume equally, whereas OpenEye's asymmetric `RefTversky (α=0.95)` ignores excess candidate volume (inviting RL molecular bloat) and `FitTversky (β=0.95)` ignores uncovered query volume (inviting tiny fragment collapse).
]

#block-predict[
  *Expected impact:* Neutral protonation prevents salt-bridge collapse in `MMFF94s`; symmetric `TanimotoCombo` prevents RL reward hacking via size drift (either molecular bloat or fragment collapse).
]

#block-lit[
  - *Gürsoy & Smieško (2017, J. Cheminform. 9:29, Table 2 & Fig. 3)*: Neutralizing charged ligands lifts `MMFF94s` bioactive recovery (`< 1.0 Å`) from `77.4% -> 81.7%` (tying commercial `OPLS3 81.7%`) by eliminating artificial salt-bridge hairpins! #transfer-badge("HIGH", note: "Direct physical justification for PROTONATE = False.")
  - *Chen, Mathai & Kirchmair (2020, JCIM 60, 2858–2875)*: Benchmarks 280 bulky natural products against 272,640 synthetic ChEMBL drugs: `TanimotoCombo` crushes `RefTversky`, `FitTversky`, and `ShapeTanimoto` (`30%` vs. `9–11%` Top-5) and avoids extreme MW bias (`FitTversky r = -0.37`, `RefTversky r = +0.43`). #transfer-badge("HIGH", note: "Closest published natural-product-to-synthetic 3D-ROCS benchmark; warns of single-query NP ceiling (23% Top-10).")
  - *Papadopoulos et al. (2021, BMC 44, 116308)*: Used `RefTversky` in 1-ligand RL ONLY because their query (haloperidol, `376 Da`) was manually stripped to 3 color spheres and guarded by a `3:1 MW < 550` penalty. #transfer-badge("MODERATE", note: "Explains why unguarded RefTversky fails on 8-OH EGCG.")
]

#block-proof[
  Live scoring of Cuřínová et al. (2026)'s nanomolar THQX leads against `_david/`'s `K = 4, fdef, MMFF94s` EGCG oracle confirms two structural realities: (i) symmetric `TanimotoCombo` cleanly bounds heavy-atom drift across all 285 runs (no uncontrolled bloat or fragment collapse), and (ii) EGCG's 8 phenolic `-OH` impose a real `ColorT` penalty on compact THQX leads (`R-4b = 0.851`, `4g = 0.786`, `1 = 0.759` vs. Prior `p85 = 0.814`), while single-query ROCS cannot resolve NMNAT2's local endocyclic `NH` activity cliff (`inactive 9b = 0.810`).
]

#block-counter[
  Chen et al. (2020) only tested extreme `95/5` Tversky weights (never moderate `0.4/0.6` or decoupled `ShapeTanimoto + ColorTversky`). While symmetric `TanimotoCombo` is the safest single-query RL baseline, multi-compound 3D-SAR refinement (incorporating Cuřínová's `4g + R-4b + 7c` field points) is required in Stage-2/3 to resolve local NMNAT2 SAR cliffs.
]

#block-wording[
  *Thesis Methods wording:* "All molecules were kept in neutral canonical state (`PROTONATE = False`), following Gürsoy & Smieško (2017), who showed neutralization eliminates intramolecular salt-bridge collapse in `MMFF94s` (`77.4% -> 81.7% < 1.0 Å`). Symmetric `TanimotoCombo` was chosen over extreme `RefTversky`/`FitTversky` to prevent RL molecular bloat or fragment collapse on a bulky polyhydroxylated natural-product query (Chen et al., 2020), while explicitly acknowledging the single-query pharmacophore ceiling on compact NMNAT2 leads."
]
