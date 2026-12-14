# `_david/` — Empirical Truth & Studies Map

Verify numbers against the generating TSVs, `config.json`, and `manifest.json` before citing in the thesis. Files under `results/` and `studies/` are largely AI-assisted pre-analyses.

## Directory Map

| Path | Contents & Status |
| :--- | :--- |
| [`DECISIONS.md`](DECISIONS.md) | Settled scientific choices (conformer settings, Rule B reference bank, WS vs Pareto, stereo drop, 5-arm CONFORGE ablation, `NMNAT2` target paradigm). |
| [`CHANGED.md`](CHANGED.md) | Architecture diff vs archived `~/WITH_BUGS_drugex/`. |
| [`DIAGNOSTIC_NOTES.md`](DIAGNOSTIC_NOTES.md) | Proposed/unexecuted optimizations and diagnostic follow-ups. |
| [`data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) | Curated wet-lab `NMNAT2` benchmark (`105` unique compounds: EGCG + `103` tested analogs [`40` active, `22` potent at `500 nM`, `63` inactive] + `1` intermediate `6a` from `Tribble 2024`, `WO2024170772A1`, `Cuřínová 2026`). |
| `output/` | Completed RL runs (`QED/`, `no_QED/`, `shape_weight_ablation/`, `new_runs/`). Never hand-edit. |
| `results/` | Generated audits & candidate tables (`run_audit/`, `scorecard/`, `stage1_candidates/`). Re-verify against `output/` TSVs before citing. |
| [`studies/AGENTS.md`](studies/AGENTS.md) | Standalone mini-studies: `conformer/`, `basin/`, `diversity_audit/`, and `svk_archive/`. Note: historical `ChEMBL1993` tables (`svk_archive/`, `20261204_0212_conforge_ablation_v1/`) are retired off-target `DNMT1` history only. |

## Wet-Lab `NMNAT2` Source Errata (Already Fixed in Curated TSV)

- `Cuřínová 2026` Table 2 (`p. 920`) misprints `R3 = H` for `7a–7e`; Scheme 3 (`p. 918`) and `WO2024170772A1` (`p. 114`) prove `R3 = Ph`. Scheme 3 also swaps `7e`/`7a`, `3b-Ar`/`3a-Ar`, and `R1`/`R4` labels on `11a/11b`.
- `WO2024170772A1` Ex. `19, 24, 31, 36` misprint `ethenone` instead of `ethanone`; `Ex. 65` draws `N4-methyl` (`1-methyl-2-phenyl`) whereas `Cuřínová 2026` `7a` is `N1-methyl` (`1-methyl-3-phenyl`).
- `Tribble 2024` Fig. 8D caption (`p. 10`) prints *"negative electrostatics (blue)"*, while main text (`p. 5`) and the legend confirm **positive electrostatics (blue)**.
