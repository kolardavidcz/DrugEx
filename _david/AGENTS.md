# `_david/` — Empirical Truth & Studies Map

Verify numbers against the generating TSVs, `config.json`, and `manifest.json` before citing in the thesis. Files under `results/` are largely AI-assisted pre-analyses.

## Directory Map

| Path | Contents & Status |
| :--- | :--- |
| [`BASE_FACTS.md`](BASE_FACTS.md) | Strictly verified human-confirmed project ground facts (`NMNAT2` target, live pure-`ETKDGv3` & v9 Gate-1 invariants). |
| [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md) | **Pending unreviewed AI hypotheses only — never treat as settled truth.** Includes weekly review check (`last_human_review: 2026-12-18`, `review_cadence_days: 7`). |
| [`data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) | Curated held-out wet-lab `NMNAT2` benchmark (`105` unique compounds: EGCG + `103` tested analogs [`40` active, `22` potent at `500 nM`, `63` inactive] + `1` intermediate `6a` from `Tribble 2024`, `WO2024170772A1`, `Cuřínová 2026`). |
| `output/` | Completed RL runs (`QED/`, `no_QED/`, `shape_weight_ablation/`, `new_runs/`). Never hand-edit. |
| `results/` | Generated audits, scorecards, and candidate tables (`run_audit/`, `scorecard/`, `stage1_candidates/`). Re-verify against `output/` TSVs before citing. |
| [`results/studies/README.md`](results/studies/README.md) | Standalone mini-studies (`conformer/`, `filter_audit/`, `diversity_audit/`, `parameter_statistics/`, `basin/`, `dossiers/`). |
| [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md) | Retired methods, legacy-run caveats, archived code (`archive/code/mmff94s.py`), and historical prose snapshots. |

## Output Run Anatomy

Each completed run directory under `_david/output/.../<YYYYMMDD_HHMM_tag>/` stores:
- `config.json`, `manifest.json`, `reference.sdf` — resolved run parameters, provenance/timing, and reference conformer bank.
- `prior.tsv`, `rl_fit.tsv`, `final_desired_ratio_at_stop.tsv` — prior calibration, per-epoch trajectory, and stop-arm 5,000-molecule evaluation.
- `models/desired_ratio_at_stop.pkg` (or `models/interrupted.pkg` on `SIGTERM`) and `cache_stats/` — checkpoint weights and cached diversity/collapse stats.

## Study Report Standards

- Mark every newly created AI-authored study or report `.md` file as AI-unreviewed at the top (`> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.`).
- Write every report and audit to be **human-readable, context-rich, and explanation-rich**: always explain *what* a metric/change does, *why* it matters, and *how* it was measured — never write bare code-changelog lists without plain-language explanation.
- Briefly introduce cheminformatics-specific tools, representations, and metrics in plain scientific terms before citing numbers (skip generic CS basics like hashing).
- Include both verified data/findings and a **detailed, slow, self-contained conclusion** covering that study's specific question, data, practical impact, and scientific interpretation — assume David already knows the core thesis background (`NMNAT2`/EGCG/DrugEx) and do **not** repeat boilerplate project-intro paragraphs from scratch.

## Weekly Review Check

Check `last_human_review` at the top of [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md). If today's date is `≥ 7` days later and unreviewed items remain, briefly remind David once to manually review them (promote verified items to [`BASE_FACTS.md`](BASE_FACTS.md), move retired notes to [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md), and bump `last_human_review`).
