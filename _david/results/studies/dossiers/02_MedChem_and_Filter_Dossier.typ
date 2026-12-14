#import "template.typ": *

#let d = json("assets/dossier_data.json")
#let d2 = d.d2
#let bad = d2.badapple_summary

#show: dossier.with(
  number: "02",
  title: "Medicinal-Chemistry Filtering, Rotatable Chains & Dual-Mode Selection",
  subtitle: "Evidence-Based Calibration of PAINS A/B vs. C, Live Badapple 2.0 Promiscuity, Consecutive Rotatable Bonds, Dual-Mode Member Promotion, and QED in NMNAT2 RL",
  scope: "4 core RL/prior arms (15,000+ unique mols), 40 wet-lab NMNAT2 actives, 16 MedChem alert catalogs, and 218 live Badapple 2.0 API queries",
)

#kpi-strip((
  (label: "Flagship PAINS_AB", value: "2.50%", sub: "vs. no-QED 14.19% (5.7× higher)", color: c-teal),
  (label: "Clean rotb==4 ROCS", value: "p = 0.85", sub: "Cliff's δ = +0.009 (zero inflation!)", color: c-blue),
  (label: "NMNAT2 Actives rotb<=3", value: "40 / 40", sub: "100% compact; 97.5% PAINS_AB clean", color: c-green),
  (label: "Mode B Circle Rescue", value: "+80 to +186", sub: "promoted clean series inside circles", color: c-purple),
  (label: "Badapple High (>=300)", value: fmt(bad.at("Flagship_Top100_Circle").pct_high_ge300, digits: 1) + "%", sub: "Flagship Top-100 (EGCG = 193)", color: c-amber),
))

= Executive Summary

Medicinal-chemistry filters in generative drug design face two opposite traps: *under-filtering* lets 3D-ROCS RL exploit redox-cycling catechols (`EGCG` itself triggers `PAINS_B:catechol_A(92)` and `248` Lilly demerits!) or floppy high-entropy linkers, whereas *over-filtering* with blind SMARTS black boxes throws away synthetically clean, drug-like leads (`consec_rotb == 4` benzamides with `0` Lilly demerits) and conceals the underlying generative diversity of the RL policy.

This dossier grounds four concrete MedChem decisions in raw campaign tables (`filter_audit/tables/*.tsv`), 218 live `Badapple 2.0` PubChem HTS promiscuity queries, 40 wet-lab NMNAT2 actives (`WO2024170772A1` + `Cuřínová 2026`), and direct 2D RDKit structure galleries.

#decision-header(
  "2.1",
  "Split PAINS_A/B from Noisy PAINS_C, Pair with Tiered Catalogs & Cross-Check via Live Badapple 2.0",
  "Use PAINS_A/B + Glaxo/NIBR/Lilly as structured triage alerts (excluding noisy PAINS_C from hard gates), and audit shortlisted leads with empirical Badapple 2.0 HTS promiscuity scores.",
  status: "ADOPTED",
)

#block-tech[
  RDKit's `PAINS` catalog combines three vastly different empirical tiers from Baell & Holloway (2010): `PAINS_A` (`16` large families, $>=150$ analogues, `58%` HTS hit rate), `PAINS_B` (`55` medium families, `15–149` analogues—including `catechol_A(92)`, EGCG's exact ortho-quinone redox/chelation liability), and `PAINS_C` (`409` tiny families, `<15` analogues, `~15%` hit rate with frequent `SLN -> SMARTS` false positives). Crucially, PAINS was derived from detergent-buffered AlphaScreen assays, so it misses reactive electrophiles/alkylators—requiring complementary reactive-group catalogs (`Glaxo`, `NIBR`, `Lilly` demerits, or `BRENK`).

  `Badapple 2.0` (Ringer & Yang, 2025) provides an orthogonal *empirical* promiscuity check across `906` NIH PubChem HTS assays (`469,199` HierS scaffolds), using a shrinkage `pScore` (`<100` Low, `100–299` Moderate, `>=300` High; `~` Unknown = untested, never "clean").
]

#block-predict[
  *Expected impact:* Without `QED`, 3D-ROCS against EGCG should strongly enrich `PAINS_A/B` (`catechol_A(92)`, `mannich_A`, `anil_di_alk_C`). Across Flagship (`QED+`), `PAINS_AB` should stay low (`<3%`), while `BRENK` (which flags benign esters/imines/anilines) will over-flag `~10–35%` compared to modern `Glaxo`/`NIBR` tiers.
  *Failure modes:* Treating PAINS SMARTS as infallible truth discards low-`pScore` benign anilines, while treating Badapple `Unknown (~)` as clean misses truly novel reactive chemotypes.
]

#block-lit[
  - *Baell & Nissink (2018, ACS Chem. Biol. 13, 36–44 — "Seven Year Itch")*: Explicitly warns against black-boxing `PAINS_C` SMARTS, documents why PAINS misses reactive alkylators, and presents `Fig. 5` (in silico hop from PAINS quinone `pScore = 845` to clean PARG lead) as the exact blueprint for hopping off EGCG. #transfer-badge("HIGH", note: "Direct conceptual & methodological precedent for EGCG -> non-PAINS hopping.")
  - *Ringer, Lambert, Bradfute, Bologa & Yang (2025, JCIM 65, 12641–12647 — Badapple 2.0)*: Empirical `pScore` across 906 PubChem HTS assays (`r = 0.995` vs. Classic); proves `68.39%` of DB scaffolds are `~` Unknown and `100%` of `High (>=300)` scaffolds hit `>=40` targets across `>=5` families. #transfer-badge("HIGH", note: "Ideal orthogonal Stage-2/3 triage on shortlisted de novo leads; never use ~ as clean.")
]

#block-proof[
  Across `medchem_catalog_benchmark.tsv` (16 catalogs), EGCG itself fails `PAINS_B`, `BRENK`, `Glaxo`, `NIBR`, and `Lilly` (`248` demerits; `Badapple pScore = 193`), whereas `39/40` (`97.5%`) wet-lab NMNAT2 actives pass `PAINS_AB`, `Glaxo`, `NIBR`, and `Lilly` (only `WO_Ex17`, an EGCG stereoisomer, fails). In RL, omitting `QED` causes `PAINS_AB` to explode `5.7×` (`2.50% -> 14.19%`), driven by `anil_di_alk_C(246)` (`6.19%`), `mannich_A(296)` (`4.59%`), and `catechol_A(92)` (`2.44%`). Live `Badapple 2.0` auditing of Flagship's Top-100 circles confirms only *#fmt(bad.at("Flagship_Top100_Circle").pct_high_ge300, digits: 1)%* score `High (>=300)`, and splitting `PAINS_AB` hits by `pScore` cleanly distinguishes benign low-promiscuity `anil_di_alk`/`mannich` hits (`pScore = 1–3`) from genuine promiscuous `imine_one` / `hzone_phenol` bad actors (`pScore = 368–656`, Figure 2.2 Row 3).

  #booktabs(
    ("Dataset", "n", "PAINS_AB %", "PAINS_C %", "BRENK %", "Glaxo %", "NIBR Fail %", "Lilly Fail %", "Lilly Med"),
    d2.catalog_benchmark.map(r => (
      r.dataset,
      fmt-int(r.n_mols),
      fmt(r.PAINS_AB_pct, digits: 2) + "%",
      fmt(r.PAINS_C_pct, digits: 2) + "%",
      fmt(r.BRENK_pct, digits: 2) + "%",
      fmt(r.Glaxo_pct, digits: 2) + "%",
      fmt(r.MC_NIBR_fail_pct, digits: 2) + "%",
      fmt(r.Lilly_fail_pct, digits: 2) + "%",
      fmt(r.Lilly_demerit_med, digits: 0),
    )),
  )

  #fig-box("assets/ext_filt_fig02_alerts_badapple.png", [
    *Figure 2.1:* Cross-catalog alert rates across EGCG, 40 wet-lab NMNAT2 actives, Prior, and three RL regimes paired with live Badapple 2.0 `pScore` distributions (`filter_audit/`).
  ], width: 96%)
]

#block-counter[
  Even among wet-lab NMNAT2 actives, `WO_Ex03` (a fluorinated chromone) carries a `Badapple pScore = 349` (`High`) and `WO_Ex29`/`WO_Ex38` (THQ cores) carry `pScore = 187` (`Moderate`, `inDrug = True`). Empirical promiscuity scores are *advisory prioritization flags*, never blind auto-rejects—confirming Baell & Nissink's principle that chemists must inspect flagged series visually.
]

#block-wording[
  *Thesis Methods wording:* "Following Baell & Nissink (2018), RDKit `PAINS_A` and `PAINS_B` (capturing EGCG's `catechol_A(92)` redox liability) were separated from low-precision `PAINS_C`, paired with tiered medicinal-chemistry filters (`Glaxo`, `NIBR`, `Lilly` demerits), and cross-validated on shortlisted leads using empirical `Badapple 2.0` PubChem HTS promiscuity scores (Ringer & Yang, 2025), reporting untested scaffolds (`~`) separately from low-promiscuity cores."
]

#pagebreak()

#decision-header(
  "2.2",
  "Demote consec_rotb <= 3 from Hard Gate to Soft Flag (Hard Gate Only at consec_rotb >= 5)",
  "Keep consec_rotb <= 3 strictly as a soft medicinal-chemistry annotation and enforce any hard flexibility cutoff only at consec_rotb >= 5, because consec_rotb == 4 shows zero ROCS hacking and rejects clean Lilly=0 benzamides.",
  status: "REVISED",
)

#block-tech[
  `max_consecutive_rotatable_bonds` computes the longest simple path of strict RDKit rotatable bonds (`CalcNumRotatableBonds(..., Strict)`, excluding rigid planar amides/esters/terminal CX3). The original hypothesis behind `consec_rotb <= 3` was that 3D-ROCS alignment over `C = 20` conformers might allow long flexible aliphatic chains ("floppy snakes") to fold artificially onto EGCG's 3D volume, inflating ROCS scores with high entropic binding penalties.
]

#block-predict[
  *Falsifiable prediction:* If 3D-ROCS actively hacks flexible chains, molecules with `consec_rotb == 4` and `>= 5` should show *higher* ROCS distributions (`Cliff's δ > 0`, `p < 0.01`) than `consec_rotb <= 3` inside Flagship desired hits, and rejected `== 4` hits should look overtly non-drug-like.
]

#block-lit[
  - *Gürsoy & Smieško (2017, J. Cheminform. 9:29)*: Proves conformer bioactive recovery degrades steeply with *total* rotatable bonds (`r^2 = 0.546`, `0.13 Å/RotB`, dropping sharply at `#RotB >= 7`). #transfer-badge("MODERATE", note: "Supports flagging >=6–7 total/consecutive flexible bonds, not hard-rejecting compact rotb==4 benzamides.")
  - *Cuřínová et al. (2026)* & *WO2024170772A1*: All `40/40` wet-lab NMNAT2 actives have `consec_rotb <= 3` (median `tot_rotb = 1`), reflecting compact CNS/ocular leads (`MW 152–322`), though larger EGCG-sized scaffold hops naturally tolerate a 4-bond spacer between aromatic rings. #transfer-badge("HIGH", note: "Validates soft preference for compact leads without mandating a hard wall at 3.")
]

#block-proof[
  Our hypothesis test (`consec_rotb_distribution.tsv`) *refuted* ROCS reward hacking at `consec_rotb == 4`:
  - In `Flagship_PRCD_QED` desired hits (`n = 3,082`), `92.12%` already satisfy `<= 3`; `5.55%` (`171` mols) sit at `== 4`, `1.85%` (`57`) at `== 5`, and only `0.49%` (`15`) at `>= 6`.
  - Crucially, `== 4` has *zero ROCS advantage* over `<= 3` (`median 0.9075 vs. 0.9140`, Mann-Whitney `p = 0.848`, Cliff's `δ = +0.0087`), and in `PRCD_fdef_noQED`, flexible chains score *significantly WORSE* (`== 4`: `δ = -0.243`, `>= 6`: `δ = -0.540`, `p < 10^-10`)!
  - Visual inspection of top `consec_rotb == 4`-only rejections (Figure 2.2, Row 1) exposes clean, synthetically trivial diaryl/cyclopentyl benzamides with `ROCS = 1.08–1.12`, `QED = 0.71–0.85`, `SA = 1.65–2.46`, and *`0` Lilly demerits*! Genuine floppy chains (`consec_rotb >= 6`, Row 2) do degrade QED (`0.42–0.59`) and belong behind a `>= 5` hard gate.

  #fig-box("assets/ext_filt_fig01_rotb.png", [
    *Figure 2.2A:* Exact `consec_rotb` prevalence and ROCS distributions across Prior, Flagship `QED+`, `no-QED`, and `WS` (`filter_audit/`). Zero ROCS reward hacking occurs at `== 4`; in `no-QED`, flexible chains are penalized (`δ = -0.54`).
  ], width: 95%)

  #fig-box("assets/d2_filter_2d_gallery.png", [
    *Figure 2.2B:* Direct 2D structural proof: Row 1 shows clean Flagship `consec_rotb == 4` benzamides (`Lilly = 0`, `QED 0.71–0.85`) wrongly dropped by `<= 3`; Row 2 shows genuine floppy chains (`>= 6`); Row 3 shows `PAINS_AB` hits separated cleanly by live Badapple 2.0 `pScore` (`1–3` vs. `368–656`).
  ], width: 97%)
]

#block-counter[
  Wait: `Flagship` `== 5` showed a small, non-significant uptick (`median 0.9307`, `p = 0.090`, `δ = +0.131`, `n = 57`), and `100%` of wet-lab NMNAT2 actives have `<= 3`. Keeping `consec_rotb <= 3` as a visible soft flag while placing the hard cutoff at `>= 5` captures genuine aliphatic snakes without sacrificing clean `Lilly = 0` benzamides.
]

#block-wording[
  *Thesis Methods wording:* "Quantitative auditing of consecutive rotatable bonds (`consec_rotb`) revealed no 3D-ROCS score inflation at `consec_rotb = 4` (`Flagship median 0.908 vs. 0.914`, Cliff's $delta = +0.009$, $p = 0.85$), while hard rejection at `<= 3` discarded synthetically clean benzamides (`0` Lilly demerits, `QED 0.71–0.85`). Consequently, `consec_rotb <= 3` is reported as a soft compactness flag and hard exclusion is triggered only at `consec_rotb >= 5`."
]

#pagebreak()

#decision-header(
  "2.3",
  "Dual-Mode Reporting: Mode A (Unfiltered Model Diversity) + Mode B (Cluster-First Member Promotion)",
  "Report Mode A (unfiltered #Circles) alongside Mode B (cluster-first MedChem member promotion), separating policy diversity from filter survival and rescuing 80–186 chemical series per arm.",
  status: "ADOPTED",
)

#block-tech[
  Standard *filter-first* evaluation deletes flagged molecules before clustering. If a strict MedChem gate removes 50–70% of hits (e.g., on `no-QED` arms), a supervisor cannot tell whether the *RL model collapsed* or whether the *model explored diverse space that our stricter post-hoc filters trimmed*. Furthermore, if the \#1 ROCS centroid of a chemical series happens to carry a catechol `-OH` (`PAINS_B`), filter-first drops the centroid and can shift sphere boundaries unpredictably, while naive centroid-only filtering discards the entire series even when a clean O-methylated sibling sits at `Rank #2` inside the same circle (`Tc >= 0.40`).

  Our production `scorecard.select_dual_mode_series()` executes *cluster-first dual-mode selection*:
  - *Mode A (Model Diversity):* Cluster all valid desired molecules unfiltered (`#Circles`), with calibrated 20-shuffle `Unf@0.30` and `Scaf@0.40` appended to the audit waterfall.
  - *Mode B (Lead Selection & Member Promotion):* Within each Mode A circle, inspect every member in Pareto/ROCS order; keep clean centroids (`centroid_clean`), rescue circles whose centroid failed by promoting the highest-ranked passing sibling (`member_promoted`), and conserve `centroid_clean + member_promoted + all_flagged == Mode A circles` exactly.
]

#block-predict[
  *Expected impact:* Rescues dozens to hundreds of real clean chemical series (especially on `no-QED` arms where top centroids frequently retain EGCG catechols while rank \#2–3 siblings are clean O-methyl/fluoro analogues) while giving supervisors complete waterfall transparency.
]

#block-lit[
  - *Renz et al. (2024, JCIM)* & *HEDGEHOG (2025)*: Emphasize hierarchical funnel auditing—reporting raw generative diversity and post-filter survival separately so model behavior and filter stringency are never confounded. #transfer-badge("HIGH", note: "Directly motivates our exact Mode A / Mode B conservation waterfall.")
]

#block-proof[
  In `dual_mode_circles_waterfall.tsv`, Mode B member promotion rescues *+80* circles on Flagship under `Strict_Gate0` (`769 -> 849`, vs. `802` filter-first), *+29* under `Tiered_MedChem` (`953 -> 982`, `91.0%` of all `1,079` Mode A circles surviving!), and *+181 to +186* circles on `PRCD_fdef_noQED` (`429 -> 610` Strict, `663 -> 849` Tiered).

  #booktabs(
    ("Arm", "Filter Profile", "Mode A Circ", "Filter-First", "Centroid Clean", "Promoted (+)", "Mode B Total", "All Flagged"),
    d2.dual_mode_waterfall.filter(r => r.arm != "Prior_fdef").map(r => (
      r.arm,
      r.filter_profile.split(" ").at(0),
      fmt-int(r.modeA_circles),
      fmt-int(r.modeB1_filter_first_circles),
      fmt-int(r.modeB2_centroid_clean),
      "+" + fmt-int(r.modeB2_member_promoted),
      fmt-int(r.modeB2_total_surviving),
      fmt-int(r.modeB2_all_flagged),
    )),
  )

  #fig-box("assets/ext_filt_fig03_dual_mode.png", [
    *Figure 2.3:* Dual-Mode waterfall across Flagship `QED+`, `no-QED`, and `WS` (`filter_audit/`), showing exact series conservation and `+29` to `+186` member-promoted rescues per arm.
  ], width: 95%)
]

#block-counter[
  Member promotion can occasionally promote a sibling whose ROCS is `0.05–0.15` below the flagged centroid; therefore `select_dual_mode_series()` records `promoted_from_rank`, `centroid_alerts`, and `selected_alerts` verbatim on every row so promotion trade-offs remain auditable.
]

#block-wording[
  *Thesis Methods wording:* "Diversity and medicinal-chemistry triage were decoupled via cluster-first dual-mode analysis: Mode A quantifies unfiltered policy breadth (`#Circles`), while Mode B evaluates every cluster member and promotes the highest-ranked MedChem-clean analogue when a centroid triggers an alert (`centroid_clean + member_promoted + all_flagged = Mode A`), rescuing `29–186` clean chemical series per run without conflating generator diversity with filter attrition."
]

#decision-header(
  "2.4",
  "Retain QED in Multi-Objective NMNAT2 RL (QED+ vs. no-QED)",
  "Keep QED as a third Pareto objective in NMNAT2 RL: although QED was derived for oral drugs rather than ocular drops, removing QED degrades PAINS_AB 5.7×, triples BRENK/Lilly failure, and collapses clean true-hop yield.",
  status: "ADOPTED",
)

#block-tech[
  `QED` (Bickerton et al., 2012) is a geometric mean of 8 desirability functions (`MW`, `ALogP`, `HBD`, `HBA`, `PSA`, `ROTB`, `AROM`, `ALERTS`) calibrated to oral small-molecule drugs. Because *NMNAT2* neuroprotection targets retinal ganglion cells in glaucoma (potentially topical eye drops or systemic CNS delivery), one might legitimately ask whether an oral drug-likeness score is overly restrictive.
]

#block-predict[
  *Key question:* Does `QED` merely restrict ocular-compatible polarity, or does it act as an indispensable *anti-reward-hacking regularizer* against EGCG's `MW = 458, TPSA = 197 Å², 8 HBD` polyphenol bias?
]

#block-lit[
  - *Cuřínová, Brancale & Williams (2026, ACS Med. Chem. Lett. 17, 916–924)*: Their real wet-lab nanomolar NMNAT2 leads (`1, 3c, R-4b, S-4b, 4g`) have `MW 246–270`, `logP 1.9–2.9`, `QED 0.80–0.84`, and `SA 2.80–2.96`—confirming high QED aligns closely with real CNS/ocular NMNAT2 potency and Caco-2 permeability! #transfer-badge("HIGH", note: "Actual wet-lab NMNAT2 leads sit at QED 0.80–0.84.")
  - *Renz et al. (2024, JCIM Fig. 3)*: Demonstrates that unconstrained `#Circles` maximization (`AugMemory`) drifts into `MW 500–800, LogP 5–7.5, QED 0.22` chemistry. #transfer-badge("HIGH", note: "Exact parallel to our no-QED RL arms.")
]

#block-proof[
  In `medchem_catalog_benchmark.tsv` and `campaign_265_class_b_factorial.tsv`:
  - Removing `QED` (`PRCD fdef no-QED` vs. `Flagship QED+`) increases `PAINS_AB` `5.7×` (`2.50% -> 14.19%`), `BRENK` `2.9×` (`10.71% -> 30.74%`), `NIBR` failure `8.9×` (`1.10% -> 9.84%`), `Lilly` failure `3.0×` (`11.03% -> 33.41%`, median demerits `13 -> 40`), and `floppy > 3` `7.3×` (`2.85% -> 20.77%`).
  - Across all 56 `PRCD + fdef` runs per family, `QED+` delivers `4.7×` more median clean true-hop series (`151.5` vs. `32.5`, max `675` vs. `453`) and `77/78` (`98.7%`) pooled Rank-1 Pareto true hops!
]

#block-counter[
  `QED` is *not* an ocular-permeability predictor (corneal/retinal formulations also depend on aqueous solubility—an explicit DMPK bottleneck noted by Cuřínová et al., 2026—and `QED` modestly penalizes high-TPSA polar leads). In RL, `QED` should be framed honestly as a *physicochemical regularizer counteracting EGCG's polyphenolic bloat* rather than a bespoke eye-drop PK model.
]

#block-wording[
  *Thesis Methods wording:* "Although `QED` was originally parameterized on oral drugs rather than ocular therapeutics, retaining `QED` as a third Pareto objective proved essential as a physicochemical regularizer counteracting EGCG's polyphenolic bias (`QED = 0.21`): omitting `QED` increased `PAINS_A/B` alerts `5.7×` (`2.5% -> 14.2%`) and `NIBR` failures `8.9×` (`1.1% -> 9.8%`), while real wet-lab nanomolar NMNAT2 leads (`Cuřínová et al., 2026`) naturally cluster at `QED = 0.80–0.84`."
]
