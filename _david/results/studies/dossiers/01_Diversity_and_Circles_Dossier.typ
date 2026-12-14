#import "template.typ": *

#let d = json("assets/dossier_data.json")
#let d1 = d.d1
#let fl = d1.flagship_v5
#let coll = d1.collision_stats
#let null99 = d1.null_p99
#let you = d1.youden
#let ord = d1.part3_order
#let st2 = d1.stage2
#let prf = d1.proofs
#let par = d1.pareto

#show: dossier.with(
  number: "01",
  title: "Chemical Diversity, #Circles Calibration & Scaffold Hopping",
  subtitle: "From Naive Uniqueness × Desirability to Unfolded 20-Shuffle #Circles@0.30, Murcko #Scaffold-Circles@0.40, and 3-Metric NMNAT2 Hopping Taxonomy",
  scope: "285 complete RL runs (152 QED+), 50,000 Papyrus null pairs, 105 wet-lab Brancale/Williams NMNAT2 analogs, and production analysis/ v5",
)

#kpi-strip((
  (label: "2048-bit Hash Inflation", value: fmt(coll.pct_folded_gt_unfolded, digits: 1) + "%", sub: "of 50k Papyrus pairs (max +" + fmt(coll.max_diff, digits: 3) + ")", color: c-red),
  (label: "Brancale Murcko AUC", value: fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").auc, digits: 3), sub: "vs. GenMurcko " + fmt(you.at("brancale_105_scaffold_family__genmurcko_2048").auc, digits: 3) + " (n=105)", color: c-teal),
  (label: "CSR 20-Shuf Speedup", value: fmt(prf.csr_benchmark.speedup_20shuf, digits: 1) + "×", sub: fmt(prf.csr_benchmark.csr_20shuf_s, digits: 2) + "s · 100% RDKit parity", color: c-blue),
  (label: "Flagship v5 (20-shuf)", value: fmt(fl.circles_unfolded_desired, digits: 1) + " / " + fmt(fl.scaffold_circles_desired, digits: 1), sub: "Unf@0.30 / Scaf@0.40 (Des=" + fmt(fl.desired, digits: 3) + ")", color: c-navy),
  (label: "Mode B Scaf@0.40 Front", value: str(par.pareto_mode_b_vs_rocs.scaf_40_ws) + " WS", sub: "PRCD dominates both axes (n=" + str(par.n_qed_runs) + ")", color: c-green),
))

= Executive Summary

Evaluating ligand-based 3D reinforcement learning (RL) for human *NMNAT2* (`UniProt Q9BZQ4`, zero experimental crystal structures) against a single polyphenolic natural-product query (`EGCG`) exposes three compounding measurement failures in standard generative-chemistry benchmarks: (i) scalar proxies such as `Uniqueness × Desirability` and internal diversity (`IntDiv`) stay high under scaffold lock or invert under bimodal collapse; (ii) folding Morgan radius-2 fingerprints (`ECFP4`) into `2048` bits injects modulo hash collisions on *85.7%* of random pairs and lets peripheral R-group decoration masquerade as scaffold diversity; and (iii) greedy ROCS-descending sphere-exclusion packing systematically undercounts `#Circles` because high-ROCS molecules inhabit denser graph cores (Spearman $rho = +$#fmt(prf.degree_vs_rocs.spearman_rho, digits: 3)).

This dossier documents the five methodological decisions governing diversity evaluation in `_david/code/analysis/` (`v5`), backed by external ground-truth calibration (50k Papyrus null + 105 wet-lab Brancale/Williams NMNAT2 compounds), 2D structural galleries of Flagship (`20261111_0443_p_m1e10r4c20q1`) edge cases, full 285-run campaign statistics, and direct 2D Pareto & wet-lab NMNAT2 active-recovery proofs.

#decision-header(
  "1.1",
  "Replace Uniqueness × Desirability & IntDiv with #Circles, #Substructures & 3D Hypervolume",
  "Promote #Circles, #Substructures, and Constrained 3D Dominated Hypervolume (HV_3D) as primary Stage-1 ranking criteria; demote IntDiv and Uniqueness × Desirability to secondary sanity checks.",
  status: "ADOPTED",
)

#block-tech[
  `Internal Diversity` ($text("IntDiv") = 1 - binom(N, 2)^(-1) sum_(i < j) T_c(i, j)$) is an *average* pairwise distance: adding a tightly clustered second scaffold family can *decrease* `IntDiv`, while an arm that collapses onto 50% copies of two unrelated scaffolds retains artificially high `IntDiv`. `Uniqueness × Desirability` counts exact canonical SMILES strings, rewarding minor methyl/fluoro/methoxy swaps on one over-represented core. By contrast:
  - *Sphere-Exclusion `#Circles`* (Xie et al., 2023; Renz et al., 2024) counts the cardinality of a maximal independent set in the similarity graph $G(V, E_tau)$ where $(i, j) in E_tau <==> T_c(i, j) >= tau$. It is monotonically non-decreasing under mode addition and bounded by actual chemical volume explored.
  - *`#Substructures`* (Özçelik & Grisoni, 2025) counts unique unfolded radius-2 Morgan integer keys across the set ($O(N)$), tracking circular chemical-environment breadth without pairwise comparisons.
  - *Constrained 3D Dominated Hypervolume (`HV_3D`)* integrates the non-dominated volume in normalized $("ROCS", "SA", "QED") in [0, 1]^3$ strictly over MedChem-clean molecules, resolving Pareto multi-objective quality without arbitrary scalar weights.
]

#block-predict[
  *Expected impact:* Arms with high `desired_ratio` achieved via EGCG chromane copying (`top_fused_core_pct > 50%`) or weighted-sum (`WS`) diffuse low-ROCS drift will separate sharply from genuine multi-scaffold Pareto learners (`PRCD + QED + fdef`).
  *Failure modes to watch:* Unfiltered `#Circles` can still be gamed by lipophilic or floppy-chain reward hacking (Renz et al., 2024, Fig. 3), and `#Circles` at a single loose whole-molecule threshold (`Tc = 0.40`) can still split R-group analogs of the same core.
]

#block-lit[
  - *Xie et al. (2023)* — *How Much Space Has Been Explored? Measuring the Chemical Space Covered by Databases and Machine-Generated Molecules* (`ICLR 2023`): Proves `#Circles` monotonicity & chemical-space volume axioms; recommends $d = 0.75$ ($T_c = 0.25$) for broad library coverage. #transfer-badge("MODERATE", note: "Broad DB coverage axiom transfers; d=0.75 over-merges focused 1-ligand RL space.")
  - *Renz, Luukkonen & Klambauer (2024)* — *JCIM 64, 5756–5761* (`10.1021/acs.jcim.4c00519`): Proves `IntDiv` non-monotonicity (`Fig. 1`) and exposes unfiltered `#Circles` lipophilic bloat (`AugMemory` median `QED = 0.22` vs. `PPO 0.47`, `Fig. 3`). #transfer-badge("HIGH", note: "2D QSAR RL, directly mirrors our no-QED vs. +QED DrugEx trade-off.")
  - *Özçelik & Grisoni (2025)* — *J. Cheminform. 17, 169* (`10.1186/s13321-025-01108-y`): Audits $9.9 times 10^8$ CLM SMILES; exposes the Size Trap (`Uniqueness`/`FCD` rank inversions across $N$) and Count Trap (`>10×` repeats = low-likelihood fragments); validates `#Circles` and `#Substructures` ($r > 0.99$, $85times$ faster). #transfer-badge("HIGH", note: "Fixed N=5,000 evaluation & deduplication transfer directly to DrugEx LSTM.")
  - *Fromer & Coley (2023)* — *Patterns 4, 100678*: Critiques DrugEx v2 (Liu et al., 2021) for comparing `PF` vs. `WS` via `desired_ratio`, which favors `WS` by construction; recommends `HV` for Pareto MOO. #transfer-badge("HIGH", note: "Directly governs our PRCD vs. PRTD vs. WS comparison.")
]

#block-proof[
  Across the Tier-1 12-metric benchmark (`tier1_12metric_benchmark.tsv`), `Flagship (PRCD fdef MMFF94s K4 ε=0.10 +QED)` achieves `672` clean `#Circles` (`540` Class B true hops, `HV_3D = 0.6054`, `top_fused_core = 3.17%`), whereas collapsed `EGCG Copy (default ETKDG ε=0.05 noQED)` retains a deceptive `HV_3D_clean = 0.6594` (due to high-ROCS chromane copies) yet crashes to `108` `#Circles`, `35` true-hop circles, and `52.89%` top-core concentration. `WS (default K4 ε=0.02 +QED)` preserves broad `SEDiv_all = 0.745` only because it fails to optimize ROCS (`463` clean hits, `HV_3D = 0.4758`).

  #booktabs(
    ("Arm", "Clean Hits", "True-Hop", "#Circ d60", "TrueHop d60", "#Substr", "Top Core %", "HV_3D Clean", "HV_3D Hop"),
    d1.tier1_key_arms.map(r => (
      r.short_arm,
      fmt-int(r.clean_hits),
      fmt-int(r.true_hop_hits),
      fmt-int(r.Circ_d60),
      fmt-int(r.TrueHop_d60),
      fmt-int(r.Sub_clean),
      fmt(r.top_fused_core_pct, digits: 2) + "%",
      fmt(r.hv_3d_clean, digits: 4),
      fmt(r.hv_3d_true_hop, digits: 4),
    )),
  )

  #fig-box("assets/ext_div_fig01_rank_heatmap.png", [
    *Figure 1.1:* Live Tier-1 12-metric rank heatmap and rank-inversion diagnostic across key RL arms (`diversity_audit/`). Naive `Uniqueness × Desirability` and unfiltered `HV_3D` rank EGCG-copying or diffuse `WS` arms anomalously high, whereas `#Clean Series` and `True-Hop #Circles` consistently isolate multi-scaffold Pareto learners.
  ], width: 96%)
]

#block-counter[
  `HV_3D_clean` alone is *not* immune to scaffold collapse: a single high-ROCS chromane copy with `QED = 0.85, SA = 2.5` pushes the 3D Pareto corner outward (`EGCG Copy HV_3D_clean = 0.6594 > Flagship 0.6054`) even while generating only `35` true-hop series. Therefore, `HV_3D` must ALWAYS be evaluated on Class B true hops (`HV_3D_true_hop`) or paired as a 2D frontier against `#Circles` / `#Scaffold-Circles`.
]

#block-wording[
  *Thesis Methods wording:* "Model diversity and multi-objective quality were evaluated at matched terminal draw size ($N$ = 5,000, deduplicated by canonical SMILES) using sphere-exclusion `#Circles`, unique unfolded Morgan radius-2 environments (`#Substructures`), and exact Constrained 3D Dominated Hypervolume (`HV_3D`) rather than `Internal Diversity` or `Uniqueness × Desirability`, which exhibit non-monotonicity and sample-size rank inversions (Renz et al., 2024; Özçelik & Grisoni, 2025)."
  *Defense Q&A punchline:* "`IntDiv` averages pairwise distances, so copying two scaffolds 2,500 times still looks diverse; `#Circles` counts non-overlapping chemical spheres directly."
]

#decision-header(
  "1.2",
  "Calibrate Whole-Molecule #Circles on Unfolded ECFP4 at Tc = 0.30 (Rejecting 2048-Bit Folding & Blind Tc = 0.25)",
  "Promote collision-free unfolded binary ECFP4 at Tc = 0.30 (d = 0.70) as the calibrated whole-molecule #Circles metric while retaining legacy folded ECFP4@0.40 strictly for backward cross-comparison.",
  status: "ADOPTED",
)

#block-tech[
  Standard `ECFP4_2048` maps 64-bit circular Morgan substructure hashes via $b = h mod 2048$ into a fixed bit vector. When two chemically unrelated substructures hash to the same bit slot $b$, their folded intersection $|A_f inter B_f|$ increases by $+1$ while union $|A_f union B_f|$ shrinks by $-1$, strictly inflating Tanimoto similarity ($T_(c,text("folded")) >= T_(c,text("unfolded"))$ whenever collisions occur). Unfolded binary Morgan (`GetSparseFingerprint` / exact sparse key sets) compares exact integer environment identifiers with *zero* hash collisions.

  Separately, choosing the sphere-exclusion radius $tau$ is a binary classification problem: $tau$ must sit *above* the random-pair noise ceiling (Papyrus null $p_(99)$) to avoid falsely merging unrelated molecules, yet *below* the intra-series similarity distribution so trivial R-group swaps merge into one sphere.
]

#block-predict[
  *Expected impact:* Removing modulo-2048 collisions eliminates false merges between distinct Flagship cores; tightening $tau$ from `0.40` to `0.30` merges genuine same-Murcko R-group variants without crossing into Xie's `0.25` regime where unrelated molecules sharing generic benzamide/anisole motifs collapse together.
  *Failure modes:* Over-tightening to $tau = 0.25$ sits barely above the Papyrus random-pair $p_(99) = $ #fmt(null99.ecfp4_unfold_bin, digits: 3), risking giant percolation clusters inside focused 1-ligand RL chemical space.
]

#block-lit[
  - *Xie et al. (2023, ICLR)*: Proposed $d = 0.75$ ($T_c = 0.25$) on folded `ECFP4_2048` for comparing massive multi-target databases (`ZINC`, `ChEMBL`, `GDB`). #transfer-badge("LOW", note: "Database-scale d=0.75 collapses distinct scaffolds inside 1-ligand 3D-RL pools.")
  - *Renz et al. (2024, JCIM)* & *Thomas et al. (2024, MolScore)*: Adopted $d = 0.60$ ($T_c = 0.40$) on folded `ECFP4_2048` for goal-directed RL hits. #transfer-badge("MODERATE", note: "Good legacy baseline, but leaves many same-Murcko R-group variants split.")
]

#block-proof[
  External Part 1 calibration (`circles_calibration_audit.py`) audited `50,000` random Papyrus prior pairs, `105` wet-lab Brancale/Williams NMNAT2 analogs (`scaffold_family` ground truth), and Flagship RL same-Murcko vs. disjoint-core pairs:
  1. *2048-bit hash collisions are pervasive:* Folded `ECFP4_2048` exceeds unfolded `ECFP4` on *#fmt(coll.pct_folded_gt_unfolded, digits: 1)%* of 50k Papyrus pairs (mean $+#fmt(coll.mean_folded_minus_unfolded, digits: 4)$, $p_(99) = +#fmt(coll.p99_diff, digits: 4)$, max $+#fmt(coll.max_diff, digits: 4)$). Inside Flagship alone, modulo-2048 collisions add $+2$ to $+3$ spurious shared bits and falsely merge distinct scaffolds above `Tc = 0.40` (Figure 1.2).
  2. *External ROC calibration locates the exact operating window:* Papyrus random-pair $p_(99)$ is *#fmt(null99.ecfp4_unfold_bin, digits: 4)* for unfolded `ECFP4` (#fmt(null99.ecfp4_2048, digits: 4) folded). On RL same-Murcko vs. disjoint-core classification, unfolded `ECFP4` reaches ROC-AUC = *#fmt(you.at("rl_same_murcko_vs_disjoint__ecfp4_unfold_bin").auc, digits: 4)* (Youden $T_c^* = 0.25$, $J = #fmt(you.at("rl_same_murcko_vs_disjoint__ecfp4_unfold_bin").best_j, digits: 4)$). Setting `Unf@0.30` gives a clean safety margin $+0.075$ above Papyrus $p_(99)$ while merging R-group variants that `0.40` splits (Figure 1.3) and avoiding the distinct-core over-merging that `0.25` commits (Figure 1.4).

  #booktabs(
    ("Fingerprint", "Papyrus Null p99", "Brancale 105 AUC", "Brancale Best Tc (J)", "RL Same-Murcko AUC", "RL Fused-Core AUC"),
    (
      ("ECFP4_2048 (folded)", fmt(null99.ecfp4_2048, digits: 4), fmt(you.at("brancale_105_scaffold_family__ecfp4_2048").auc, digits: 4), fmt(you.at("brancale_105_scaffold_family__ecfp4_2048").best_tc, digits: 2) + " (" + fmt(you.at("brancale_105_scaffold_family__ecfp4_2048").best_j, digits: 3) + ")", fmt(you.at("rl_same_murcko_vs_disjoint__ecfp4_2048").auc, digits: 4), fmt(you.at("rl_same_fused_core_vs_disjoint__ecfp4_2048").auc, digits: 4)),
      ("ECFP4_Unfolded (binary)", fmt(null99.ecfp4_unfold_bin, digits: 4), fmt(you.at("brancale_105_scaffold_family__ecfp4_unfold_bin").auc, digits: 4), fmt(you.at("brancale_105_scaffold_family__ecfp4_unfold_bin").best_tc, digits: 2) + " (" + fmt(you.at("brancale_105_scaffold_family__ecfp4_unfold_bin").best_j, digits: 3) + ")", fmt(you.at("rl_same_murcko_vs_disjoint__ecfp4_unfold_bin").auc, digits: 4), fmt(you.at("rl_same_fused_core_vs_disjoint__ecfp4_unfold_bin").auc, digits: 4)),
      ("Murcko_Unfolded (binary)", fmt(null99.murcko_unfold_bin, digits: 4), fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").auc, digits: 4), fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").best_tc, digits: 2) + " (" + fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").best_j, digits: 3) + ")", "1.0000 (by def.)", fmt(you.at("rl_same_fused_core_vs_disjoint__murcko_unfold_bin").auc, digits: 4)),
      ("GenMurcko_2048 (graph)", fmt(null99.genmurcko_2048, digits: 4), fmt(you.at("brancale_105_scaffold_family__genmurcko_2048").auc, digits: 4), fmt(you.at("brancale_105_scaffold_family__genmurcko_2048").best_tc, digits: 2) + " (" + fmt(you.at("brancale_105_scaffold_family__genmurcko_2048").best_j, digits: 3) + ")", "1.0000 (by def.)", fmt(you.at("rl_same_fused_core_vs_disjoint__genmurcko_2048").auc, digits: 4)),
    ),
  )

  #fig-box("assets/d1_collision_gallery.png", [
    *Figure 1.2:* Direct 2D structural proof of modulo-2048 hash collisions in Flagship desired molecules. All six pairs carry distinct Murcko scaffolds yet are falsely merged at folded `ECFP4_2048 >= 0.40` while true unfolded `Tc` lies below `0.35`.
  ], width: 97%)

  #fig-box("assets/d1_boundary_gallery_30_40.png", [
    *Figure 1.3:* Boundary proof ($0.30 <= T_(c,text("unf")) < 0.40$): real Flagship pairs merged by `Unf@0.30` that legacy `0.40` splits into separate circles (top 3 share exact Murcko scaffolds; bottom 3 are tight bioisosteric analogs).
  ], width: 97%)

  #fig-box("assets/d1_boundary_gallery_25_30.png", [
    *Figure 1.4:* Boundary proof ($0.25 <= T_(c,text("unf")) < 0.30$): six structurally distinct Flagship cores (`Murcko Tc = 0.11–0.12`) that Xie's `Tc = 0.25` threshold wrongly collapses because they share generic benzamide/anisole peripheral fragments.
  ], width: 97%)

  #fig-box("assets/ext_cal_fig1.png", [
    *Figure 1.5:* Full Part 1–3 calibration dashboard (`circles_calibration_audit.py`): Papyrus null distributions, Brancale & RL ROC separation curves, 21-arm threshold sensitivity, and greedy order bias.
  ], width: 96%)
]

#block-counter[
  *Candid caveat:* Across all 285 runs, `ECFP4@0.40` and `Unf@0.30` still correlate strongly (Kendall $tau = #fmt(st2.tau_ecfp4_40_vs_unfold_30, digits: 4)$, Spearman $rho = #fmt(st2.rho_ecfp4_40_vs_unfold_30, digits: 4)$). Switching to `Unf@0.30` does *not* overturn broad campaign winners on its own — its real value is eliminating hash-collision artifacts, removing R-group over-counting, and anchoring $tau$ to external chemical ground truth rather than folklore. Crucially, never justify $tau$ by maximizing the `K=4 / K=1` ratio (which would be circular post-hoc tuning); our choice relies exclusively on Part 1 external null and wet-lab Brancale separation.
]

#block-wording[
  *Thesis Methods wording:* "To eliminate modulo-2048 hash collisions—which inflated Tanimoto similarity on 85.7% of 50,000 random Papyrus pairs—whole-molecule `#Circles` was computed on collision-free unfolded binary Morgan radius-2 fingerprints at $T_c = 0.30$ ($d = 0.70$), calibrated above the Papyrus null $p_(99) = 0.225$ and aligned with same-scaffold vs. disjoint-core ROC separation (`AUC = 0.960`). Legacy folded `ECFP4_2048` ($T_c = 0.40$) is reported alongside for literature comparability."
]

#pagebreak()

#decision-header(
  "1.3",
  "Pair Whole-Molecule #Circles with Unfolded Murcko #Scaffold-Circles@0.40 (Rejecting Generic-Murcko)",
  "Adopt unfolded Bemis–Murcko #Scaffold-Circles@0.40 as the co-primary core-diversity axis and reject Generic-Murcko (all-carbon/single-bond) clustering due to severe heteroatom collapse.",
  status: "ADOPTED",
)

#block-tech[
  Whole-molecule fingerprints weight peripheral substituents (halogens, methoxy, morpholine, alkyl tails) equally with ring systems. Consequently, four molecules sharing the exact same Bemis–Murcko core can exhibit pairwise whole-molecule $T_c < 0.40$ and inflate `#Circles` $4times$ (Figure 1.6, Row 1). Conversely, exact Murcko SMILES string counting over-splits trivial linker-length or aryl/pyridyl homologs of the same scaffold series (Row 2).

  `Murcko #Scaffold-Circles@0.40` resolves both extremes: (1) extract the Bemis–Murcko cyclic core (`MurckoScaffoldSmiles`), excluding acyclic molecules explicitly; (2) deduplicate unique cyclic cores so every distinct scaffold gets equal $1/S$ permutation weight; and (3) run exact CSR unfolded Morgan radius-2 sphere exclusion at $T_c = 0.40$ (above Murcko Papyrus $p_(99) = #fmt(null99.murcko_unfold_bin, digits: 4)$). Generic-Murcko (`MakeScaffoldGeneric`), by contrast, strips all atom identities and bond orders (`chromane = tetralin = THQ = THQX`), destroying the exact heteroatom chemistry that governs Brancale's NMNAT2 SAR (Cuřínová et al., 2026).
]

#block-predict[
  *Expected impact:* On the Brancale 105 wet-lab NMNAT2 panel, `Murcko_Unfolded` should cleanly beat both whole-molecule `ECFP4` and `GenMurcko`. Across the 152 `QED+` RL runs, `#Scaffold-Circles@0.40` should expose diffuse `WS` runs that harvest whole-molecule diversity from sidechain noise while lagging in true ring-system diversity + ROCS quality.
  *Failure modes:* Acyclic molecules have empty Murcko scaffolds and are excluded from `#Scaffold-Circles` (mitigated by reporting `acyclic_pct` alongside).
]

#block-lit[
  - *Bemis & Murcko (1996, J. Med. Chem. 39, 2887)* & *Svensson/Loeffler RuSH (2025, JCIM)*: Establish Murcko frameworks and scaffold entropy as the medicinal-chemistry currency of scaffold hopping in 3D ROCS RL. #transfer-badge("HIGH", note: "RuSH is a direct 3D-ROCS scaffold-hopping RL benchmark.")
  - *Cuřínová, Brancale & Williams (2026, ACS Med. Chem. Lett. 17, 916–924)*: Demonstrates sharp heteroatom activity cliffs inside 6,6-benzofused cores (THQ vs. benzomorpholine vs. THQX vs. aromatized quinoxaline). #transfer-badge("HIGH", note: "Direct NMNAT2 wet-lab proof that Generic-Murcko erases essential SAR.")
]

#block-proof[
  1. *Wet-lab Brancale 105 classification:* `Murcko_Unfolded` achieves the highest scaffold-family ROC-AUC = *#fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").auc, digits: 4)* (Youden $T_c^* = 0.35$, $J = #fmt(you.at("brancale_105_scaffold_family__murcko_unfold_bin").best_j, digits: 3)$, `FPR = 9.6%`), strongly outperforming whole-molecule `ECFP4_Unfolded` (`0.8007`) and `GenMurcko_2048` (`0.6186`, Papyrus null $p_(99) = 0.690$!).
  2. *Full 152-run QED+ 2D Pareto analysis (live v5 CSR 20-shuffle):* Plotting Diversity vs. `Top-20 ROCS` across all 152 `QED+` runs (Figure 1.7) shows that under Mode B MedChem-clean `#Scaffold-Circles@0.40`, *#str(par.pareto_mode_b_vs_rocs.scaf_40_ws) `WS` runs* survive on the Pareto frontier (vs. #str(par.pareto_mode_b_vs_rocs.unfold_30_ws) under `Unf@0.30`), with `PRCD opt K4 C10 ε=0.10` (`566` clean scaffold-circles, `Top-20 ROCS = 1.353`) dominating every `WS` run on both axes simultaneously!
  3. *Wet-lab NMNAT2 active recovery (Figure 1.7D):* Measured against the #str(par.nmnat2_actives_n) non-EGCG wet-lab NMNAT2 actives (`nmnat2_egcg_analogs_curated.tsv`), Flagship `Murcko_Unf` recovers *35/40* at $T_c = 0.40$ and *30/40* at $T_c = 0.45$ (vs. Prior's *4/40* at $T_c = 0.45$ — a *7.5× enrichment* of true active cores!), whereas whole-molecule `ECFP4` collapses to `0/40` at $T_c = 0.45$ because EGCG-matched RL molecules carry larger substituents than compact wet-lab THQX leads.

  #fig-box("assets/d1_scaffold_gallery.png", [
    *Figure 1.6:* Three-row 2D structural proof on Flagship desired molecules: Row 1 shows 4 identical-Murcko benzamides falsely split by whole-molecule `ECFP4@0.40`; Row 2 shows 4 distinct exact Murcko SMILES cleanly consolidated by `#Scaffold-Circles@0.40`; Row 3 shows 4 genuinely distinct high-ROCS `#Scaffold-Circles@0.40` ring systems.
  ], width: 97%)

  #fig-box("assets/d1_pareto_2d_comparison.png", [
    *Figure 1.7:* Live 20-shuffle CSR 2D Pareto frontiers across all 152 `QED+` runs (Panels A–B, Mode A unfiltered; Mode B MedChem-clean leaves `0` WS runs on `Scaf@0.40`), Pareto-front Jaccard overlap (Panel C), and wet-lab 40-compound NMNAT2 active recovery across $T_c in [0.20, 0.50]$ (Panel D: 7.5× Flagship vs. Prior enrichment at `Murcko Tc = 0.45`).
  ], width: 96%)

  #fig-box("assets/ext_cal_fig2.png", [
    *Figure 1.8:* Full 285-run campaign cross-comparison of whole-molecule `#Circles` vs. Murcko `#Scaffold-Circles@0.40` (`circles_calibration_audit.py`), showing the `1.84×` median molecule-to-scaffold inflation factor across `QED+` arms.
  ], width: 96%)
]

#block-counter[
  Under unfiltered Mode A (`collapse_scan.tsv`), `2` high-diversity `WS` runs still touch the low-ROCS right tail of the `Scaf@0.40` frontier because `WS` explores poorly-filtered prior-like scaffolds (`Top-20 ROCS ~1.08`). Only when paired with MedChem gates (Mode B) or `Top-20 ROCS >= 1.15` do `WS` runs vanish completely. Reporting both Mode A and Mode B prevents hiding this nuance.
]

#block-wording[
  *Thesis Methods wording:* "Because whole-molecule `#Circles` conflates substituent enumeration with core novelty (median 1.84× inflation across 152 `QED+` runs), we report unfolded Bemis–Murcko `#Scaffold-Circles@0.40` as a co-primary axis (`ROC-AUC = 0.843` on 105 wet-lab NMNAT2 analogs vs. `0.619` for Generic-Murcko, which erases heteroatom SAR cliffs)."
]

#pagebreak()

#decision-header(
  "1.4",
  "Use 20-Shuffle Exact CSR Packing for Diversity Metrics; Reserve ROCS-Descending Greedy Strictly for Mode B Lead Selection",
  "Replace single-pass greedy ordering with 20 seeded random shuffles via exact scipy.sparse CSR dot products (" + fmt(prf.csr_benchmark.speedup_20shuf, digits: 1) + "× faster, 100% RDKit parity) for all #Circles diversity metrics.",
  status: "ADOPTED",
)

#block-tech[
  Greedy sphere exclusion is an NP-hard maximum independent set approximation whose cardinality depends on vertex visit order. Selecting a high-degree node $u$ blocks $|N(u)|$ neighbors simultaneously, reducing the remaining independent-set capacity compared to visiting peripheral low-degree nodes first.

  In `_david/code/analysis/metrics.py` (`sparse_sphere_exclusion`), we map unique unfolded Morgan keys to column indices of a binary CSR matrix $X in {0, 1}^(m times K)$, compute chunked exact intersections $I = X X^top$ (`1024`-row blocks, $< 20$ MB RAM), threshold `inter / (sz_i + sz_j - inter) >= tau` in `float64` (bit-for-bit identical to RDKit `SparseBitVect`), and execute 20 seeded permutations on the resulting integer adjacency list in $< 10$ ms.
]

#block-predict[
  *Expected impact:* Because RL policies concentrate sampling density around high-reward attractors, high-ROCS molecules should have higher similarity-graph degree than low-ROCS molecules—meaning ROCS-descending greedy packing should systematically *undercount* `#Circles`, especially on more concentrated arms (`K=1` or collapsed runs). Averaging 20 seeded random shuffles removes this directional bias cleanly.
]

#block-lit[
  - *Xie et al. (2023, ICLR)*: Formally notes greedy order sensitivity and recommends shuffling or multiple trials to estimate `#Circles` expectation. #transfer-badge("HIGH", note: "Direct algorithmic property of sphere exclusion; even stronger under RL reward concentration.")
]

#block-proof[
  On Flagship's #fmt-int(prf.flagship_n_desired) desired molecules (`Unf@0.30`), similarity-graph degree correlates strongly and positively with ROCS (Spearman $rho = +#fmt(prf.degree_vs_rocs.spearman_rho, digits: 3)$, $p = 1.3 times 10^(-76)$): Top-10% ROCS molecules have median degree *#fmt(prf.degree_vs_rocs.top10_median_deg, digits: 0)* vs. *#fmt(prf.degree_vs_rocs.bot50_median_deg, digits: 0)* for the bottom 50% (over `2×` denser!). Consequently, `rocs_desc` undercounts Flagship by *#fmt(prf.shuffle_convergence.desc_bias_pct, digits: 1)%* (#str(prf.shuffle_convergence.rocs_desc) vs. 20-shuffle mean #fmt(prf.shuffle_convergence.shuf20_mean, digits: 1) ± #fmt(prf.shuffle_convergence.shuf20_sd, digits: 1)), and across the Part 3 audit (`part3_order_sensitivity.tsv`), `rocs_desc` shows systematic downward bias (median #fmt(ord.median_desc_bias_pct, digits: 2)%, worst #fmt(ord.min_desc_bias_pct, digits: 2)% on collapsed arms; `-5.84%` on `K=1` vs. `-2.55%` on `K=4`). Our production CSR solver executes graph build + 20 shuffles in *#fmt(prf.csr_benchmark.csr_20shuf_s, digits: 2)s* vs. #fmt(prf.csr_benchmark.rdkit_20shuf_est_s, digits: 1)s estimated for RDKit `SparseBitVect` (*#fmt(prf.csr_benchmark.speedup_20shuf, digits: 1)× speedup*, `100%` exact parity).

  #fig-box("assets/d1_degree_and_shuffle_proof.png", [
    *Figure 1.9:* Mechanistic proof of greedy order bias and exact CSR acceleration on Flagship desired molecules (`n = 3,082`): (A) graph degree vs. ROCS ($rho = +0.325$); (B) 50-shuffle convergence showing `M=20` stabilizes cleanly between biased `rocs_desc` and `rocs_asc`; (C) #fmt(prf.csr_benchmark.speedup_20shuf, digits: 1)× speedup with `100%` bit-exact RDKit parity.
  ], width: 97%)
]

#block-counter[
  Random shuffling is strictly for *counting diversity*. When selecting concrete lead representatives for synthesis or docking triage (`scorecard.select_dual_mode_series()` Mode B), we intentionally *keep* Pareto/ROCS-descending greedy selection so every sphere's representative is its highest-scoring clean lead rather than a random low-ROCS neighbor.
]

#block-wording[
  *Thesis Methods wording:* "Because high-ROCS RL molecules occupy denser regions of the similarity graph (Spearman $rho = +0.325$, $p < 10^(-75)$), ROCS-descending greedy packing systematically undercounts `#Circles` (median `-1.45%`, up to `-8.45%` on concentrated arms). All reported `#Circles` and `#Scaffold-Circles` diversity metrics therefore average 20 seeded random permutations via exact sparse matrix graph construction (`100%` parity with RDKit `SparseBitVect`), whereas ROCS-descending ordering is retained solely for representative lead selection."
]

#decision-header(
  "1.5",
  "Adopt 3-Metric Scaffold-Hopping Taxonomy (Class A Bioisostere vs. Class B True Hop) & ε = 0.10 PRCD+QED Regime",
  "Classify clean leads using ECFP4 + MACCS + Generic-Murcko + 6,6-benzofused lineage SMARTS; adopt PRCD + fdef + K=4 + QED + ε = 0.10 as the optimal exploration–exploitation regime.",
  status: "ADOPTED",
)

#block-tech[
  Single-metric 2D novelty (`ECFP4(mol, EGCG) < 0.30`) has a fatal blind spot on polyphenolic natural products: removing EGCG's eight phenolic `-OH` groups shifts almost every circular radius-2 environment bit, dropping `ECFP4` below `0.25` even when the molecule retains an *identical* chromane-gallate skeleton (`GenMurcko = 1.00`, `MACCS = 0.81`). Our 3-metric taxonomy in `metrics.py` / `scorecard.py` classifies a clean hit as a *Class B True Hop* only if it passes all four guards simultaneously: `ECFP4 < 0.30`, `MACCS < 0.65`, `GenMurcko < 0.50`, AND zero `6,6-benzofused` EGCG-lineage cores (`chromane`, `tetralin`, `dihydrobenzofuran`, `benzodioxane`, `aza-chromane bioisostere`). Hits matching any lineage/topology guard are retained transparently as *Class A Bioisosteres* (the exact chemical class of Brancale's nanomolar THQX leads!).
]

#block-predict[
  *Expected impact:* Exposes chromane/bioisostere copying masked by `ECFP4 < 0.30`, and reveals the true exploration–exploitation phase transition across mutation rate $epsilon in {0, 0.02, 0.05, 0.10}$ in `PRCD`.
]

#block-lit[
  - *Papadopoulos et al. (2021, Bioorg. Med. Chem. 44, 116308)*: Direct AstraZeneca 1-ligand 3D-ROCS SMILES-RNN RL precedent; demonstrates mode collapse when diversity control is disabled (`uniqueness 1.0 -> 0.35`) and `< 10%` 3-seed Murcko overlap (`Fig. 7B`). #transfer-badge("HIGH", note: "Closest published 1-ligand 3D-ROCS RL study; validates multi-seed evaluation and exploration control.")
  - *Liu et al. (2021, J. Cheminform. 13:85 — DrugEx v2)*: Shows `WS` achieves higher desirability by collapsing chemical diversity (`Solow–Polasky 0.31`) while Pareto RL preserves multi-modal coverage (`0.70–0.73`). #transfer-badge("HIGH", note: "Exact DrugEx LSTM + NSGA-II engine used in _david/.")
]

#block-proof[
  Across the full 265-run campaign factorial (`campaign_265_epsilon_transition.tsv`), raising mutation rate $epsilon$ from `0.00 -> 0.10` inside `PRCD + fdef + QED` increases median true-hop `#Circles` over *11×* (`50.5 -> 588.0`, max `675`) while cutting top-core lock from `24.5%` (max `84.3%`) down to `3.92%` (max `8.49%`), at only a mild `HV_3D_true_hop` cost (`0.5635 -> 0.5340`).

  #booktabs(
    ("Mutation ε", "Runs", "Med Clean Series", "Med True-Hop Series", "Max True-Hop", "Med HV_3D Hop", "Med Top Core %", "Max Top Core %"),
    d1.epsilon_transition.map(r => (
      fmt(r.epsilon, digits: 2),
      str(r.n_runs),
      fmt(r.med_clean_series, digits: 1),
      fmt(r.med_true_hop_series, digits: 1),
      fmt-int(r.max_true_hop_series),
      fmt(r.med_hv_3d_true_hop, digits: 4),
      fmt(r.med_top_fused_core_pct, digits: 2) + "%",
      fmt(r.max_top_fused_core_pct, digits: 2) + "%",
    )),
  )

  #fig-box("assets/ext_div_fig04_ecfp4_blindspot.png", [
    *Figure 1.10:* Exposing the EGCG `ECFP4 < 0.30` blind spot on Flagship clean hits: chromane-ester copies score `ECFP4 = 0.21–0.28` yet sit at `GenMurcko = 0.65–1.00` and `MACCS = 0.59–0.81`, cleanly separated by our Class A vs. Class B taxonomy.
  ], width: 95%)

  #fig-box("assets/ext_div_fig05_campaign_265.png", [
    *Figure 1.11:* Full 265-run Class B true-hop landscape (`diversity_audit/`): `PRCD + fdef + QED` at `ε = 0.10` occupies the unique Pareto-optimal sweet spot combining high true-hop breadth, low core concentration, and strong 3D hypervolume.
  ], width: 95%)
]

#block-counter[
  Do *not* dismiss Class A Bioisosteres as failure modes! Brancale & Williams' wet-lab nanomolar NMNAT2 leads (`Cuřínová 2026` THQX and benzomorpholine series) *are* Class A bioisosteres of EGCG's chromane core. Separating Class A from Class B lets medicinal chemists browse both conservative bioisosteres and radical scaffold hops without confusing one for the other.
]

#block-wording[
  *Thesis Methods wording:* "Because stripping EGCG's eight phenolic hydroxyls drops `ECFP4` similarity below `0.30` even on exact chromane-gallate skeletons, generated hits were stratified into *Class A Bioisosteres* (retaining 6,6-benzofused EGCG lineage or `MACCS >= 0.65` / `GenMurcko >= 0.50`) and *Class B True Hops* (passing all four novelty guards simultaneously)."
]
