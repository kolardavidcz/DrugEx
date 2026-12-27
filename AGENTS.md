> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# DrugEx Bachelor's Thesis — Root Agent Guide

Clean fork of `CDDLeiden/DrugEx` on branch `dev`. Upstream `drugex/` stays **read-only**; all thesis code lives in `_david/`, and thesis drafts/literature live in `bakalarska_prace/`.

## Hard Invariants

1. **Read-only upstream core:** Never edit `drugex/` (`FAILURE_VALUES` in `drugex/training/scorers/properties.py` is the lone intentional exception).
2. **Biological target:** Human **`NMNAT2` (`UniProt Q9BZQ4`, `0` experimental PDBs, `0` ChEMBL records)** — receptor-free 3D ligand-based scaffold hopping from **EGCG** (consulted with Prof. Andrea Brancale, UCT Prague; held-out wet-lab benchmark in [`_david/data/references/nmnat2_egcg_analogs_curated.tsv`](_david/data/references/nmnat2_egcg_analogs_curated.tsv)).
3. **Truth hierarchy (higher wins):**
   1. Live code: [`_david/code/rl/config.py`](_david/code/rl/config.py), `_david/code/`, `drugex/`
   2. Run outputs (`_david/output/<run>/{config,manifest}.json`, `.tsv`) & `_david/data/references/`
   3. [`_david/BASE_FACTS.md`](_david/BASE_FACTS.md) (human-confirmed ground facts; [`_david/UNREVIEWED_AI_DECISIONS.md`](_david/UNREVIEWED_AI_DECISIONS.md) and `_david/results/studies/` are unreviewed AI hypotheses/pre-analyses — never cite as settled truth)
   4. `bakalarska_prace/papers/` (`full_text_md/` + `{A+,A,A-,B+,B,B-,C,C-,D,E}_`-graded PDFs; no `summaries/`)
   Re-read numbers from the code, run, or paper that produced them — never from a summary or prose note. At session start, if today is `≥ 7` days past `last_human_review` in [`_david/UNREVIEWED_AI_DECISIONS.md`](_david/UNREVIEWED_AI_DECISIONS.md) and unreviewed items remain, briefly remind David once to review them.
4. **Ownership boundary:** `_david/code/rl/` is human-steered. `_david/code/analysis/`, `_david/code/micro_studies/`, and `_david/results/` contain AI-assisted pre-analyses — verify numbers against raw TSVs/code before citing, and never assume David endorsed or mastered every script there.
5. **High-signal tests only:** Write tests ONLY for scoring/reward/Pareto math invariants, conformer/ROCS parity & determinism, RNG isolation, prior-cache soundness, multiprocessing fail-fast guards, PBS `SIGTERM` checkpoint preservation, and runtime import boundaries (`rl/` decoupling, `job.py` stdlib-only). Do NOT test `Config`/CLI validation or defaults, plotting/HTML/report formatting, `qstat`/stdout boilerplate, mocks, re-exports, read-only `drugex/`, or one-off `micro_studies/`.

## Hierarchical Context Router

Open the local hub matching your task before editing:

| Task | Read |
| :--- | :--- |
| RL pipeline, conformers, ROCS, objectives, analysis, tests | [`_david/code/AGENTS.md`](_david/code/AGENTS.md) |
| Base facts, unreviewed AI notes, mini-studies, scorecards, `NMNAT2` reference TSV | [`_david/AGENTS.md`](_david/AGENTS.md) |
| Retired methods, legacy-run caveats, and archived docs | [`_david/archive/HISTORICAL_NOTES.md`](_david/archive/HISTORICAL_NOTES.md) |
| Thesis writing, UCT Prague format, papers, Undermind/literature search & curation | [`bakalarska_prace/AGENTS.md`](bakalarska_prace/AGENTS.md) |
| Remote CPU cluster (MetaCentrum PBS Pro) | `$metacentrum-run` skill + [`_david/code/tools/metacentrum/README.md`](_david/code/tools/metacentrum/README.md) |
| Remote GPU lab host (`dichtator`, Cisco VPN) | `$dichtator-run` skill |
| Cloud / Antigravity Remote Agent VM | [`.agents/environment.json`](.agents/environment.json) + [`_david/code/tools/remote_agent_setup.sh`](_david/code/tools/remote_agent_setup.sh) |

## Quick Commands

```bash
# Local WSL2
PY="$HOME/.local/share/venvs/global/bin/python"
RUFF="$HOME/.local/bin/ruff"

# Cloud / Antigravity Remote Agent VM (when $PY above does not exist):
# bash _david/code/tools/remote_agent_setup.sh
# PY="$PWD/.venv_remote/bin/python"; RUFF="$PWD/.venv_remote/bin/ruff"

$PY -m _david.code.rl --tag probe
$PY -m _david.code.rl --tag probe_cf --set conformer_engine=CONFORGE
$PY -m unittest discover -b -s _david/code/tests -p "test_*.py"
$RUFF check _david
$PY -m _david.code.analysis.health
```
