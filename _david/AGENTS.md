# `_david/` — Empirical Truth & Studies Map

Verify numbers against the generating TSVs, `config.json`, and `manifest.json` before citing in the thesis. Files under `results/` are largely AI-assisted pre-analyses.

## Directory Map

| Path | Contents & Status |
| :--- | :--- |
| [`BASE_FACTS.md`](BASE_FACTS.md) | Strictly verified human-confirmed project ground facts (`NMNAT2` target, live pure-`ETKDGv3` protocol, active research priority order). |
| [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md) | **Pending unreviewed AI hypotheses only — never treat as settled truth.** Includes weekly review check (`last_human_review: 2026-12-18`, `review_cadence_days: 7`). |
| [`data/references/nmnat2_egcg_analogs_curated.tsv`](data/references/nmnat2_egcg_analogs_curated.tsv) | Curated held-out wet-lab `NMNAT2` benchmark (`106` unique compounds, `58` source-separated cols: EGCG + `104` tested analogs [`40` active, `22` potent at `500 nM`, `64` inactive] + `1` intermediate `6a` from `Tribble 2024` `MOESM4/5`, `WO2024170772A1`, `Cuřínová 2026`). |
| [`../.agents/skills/nmnat2-bioactivity/SKILL.md`](../.agents/skills/nmnat2-bioactivity/SKILL.md) | Workspace agent skill (`[AI-UNREVIEWED]`): full `NMNAT2` biology, 3D-SAR pharmacophore, `rdMMPA` cliffs, DMPK bottlenecks, errata ledger, and `bioactivity_eval.py` recipes. |
| `output/` | Completed RL runs (`new_runs/` active, `archive/` retired/historical). Never hand-edit. |
| `results/` | Generated audits, scorecards, and candidate tables (`run_audit/`, `scorecard/`, `stage1_candidates/`). Re-verify against `output/` TSVs before citing. |
| [`results/studies/README.md`](results/studies/README.md) | Standalone mini-studies (`conformer/`, `filter_audit/`, `diversity_audit/`, `parameter_statistics/`, `basin/`, `dossiers/`). |
| [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md) | Retired methods, legacy-run caveats, archived code (`archive/code/mmff94s.py`), and historical prose snapshots. |

## Output Run Anatomy

Each completed run directory under `_david/output/.../<YYYYMMDD_HHMM_tag>/` stores:
- `config.json`, `manifest.json`, `reference.sdf` — resolved run parameters, provenance/timing, and reference conformer bank.
- `prior.tsv`, `rl_fit.tsv`, `final_desired_ratio_at_stop.tsv` — prior calibration, per-epoch trajectory, and stop-arm `Config.n_final` (`10,000`-molecule) evaluation.
- `models/desired_ratio_at_stop.pkg`, `models/best_desired_ratio.pkg` (or `models/interrupted.pkg` on `SIGTERM`), and `cache_stats/` — checkpoint weights and cached diversity/collapse stats.

## Study Report Standards

Follow the **Human-Readable, Pedagogical Study Reports** and **AI-Unreviewed Markdown Default** rules in global `AGENTS.md` (single source of truth).

## Weekly Review Check

Check `last_human_review` at the top of [`UNREVIEWED_AI_DECISIONS.md`](UNREVIEWED_AI_DECISIONS.md). If today's date is `≥ 7` days later and unreviewed items remain, briefly remind David once to manually review them (promote verified items to [`BASE_FACTS.md`](BASE_FACTS.md), move retired notes to [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md), and bump `last_human_review`).
