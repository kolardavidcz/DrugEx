# DrugEx Bachelor's Thesis — Root Agent Guide

Clean fork of `CDDLeiden/DrugEx` on branch `dev`. Upstream `drugex/` stays **read-only**; all thesis code lives in `_david/`, and thesis drafts/literature live in `bakalarska_prace/`.

## Hard Invariants

1. **Read-only upstream core:** Never edit `drugex/` (`FAILURE_VALUES` in `drugex/training/scorers/properties.py` is the lone intentional exception).
2. **Biological target (`NMNAT2`, NOT `DNMT1`):** True thesis target is **human `NMNAT2` (`UniProt Q9BZQ4`, `0` experimental PDBs, `0` ChEMBL records)** — receptor-free 3D ligand-based scaffold hopping from **EGCG** (consulted with Prof. Andrea Brancale, UCT Prague; wet-lab benchmark in [`_david/data/references/nmnat2_egcg_analogs_curated.tsv`](_david/data/references/nmnat2_egcg_analogs_curated.tsv)). Never frame, benchmark, or dock against retired off-target `DNMT1` (`CHEMBL1993`, `PDB 4WXX`).
3. **Truth hierarchy (higher wins):**
   1. Live code: [`_david/code/rl/config.py`](_david/code/rl/config.py), `_david/code/`, `drugex/`
   2. Run outputs (`_david/output/<run>/{config,manifest}.json`, `.tsv`) & `_david/data/references/`
   3. [`_david/DECISIONS.md`](_david/DECISIONS.md) & `_david/studies/`
   4. `bakalarska_prace/papers/` (`full_text_md/` > `summaries/` > `meta_summaries/`)
   Re-read numbers from the code, run, or paper that produced them — never from a summary or prose note.
4. **Ownership boundary:** `_david/code/rl/` is human-steered. `_david/code/analysis/`, `_david/code/micro_studies/`, `_david/results/`, and `_david/studies/` contain AI-assisted pre-analyses — verify numbers against raw TSVs/code before citing, and never assume David endorsed or mastered every script there.
5. **High-signal tests only:** Write tests ONLY for scoring/reward/Pareto/MedChem math invariants, conformer/ROCS parity & determinism, RNG isolation, prior-cache soundness, multiprocessing fail-fast guards, PBS `SIGTERM` checkpoint preservation, and runtime import boundaries (`rl/` decoupling, `job.py` stdlib-only). Do NOT test `Config`/CLI validation or defaults, plotting/HTML/report formatting, `qstat`/stdout boilerplate, mocks, re-exports, read-only `drugex/`, or one-off `micro_studies/`.

## Hierarchical Context Router

Open the local hub matching your task before editing:

| Task | Read |
| :--- | :--- |
| RL pipeline, conformers, ROCS, objectives, analysis, tests | [`_david/code/AGENTS.md`](_david/code/AGENTS.md) |
| Settled decisions, mini-studies, scorecards, `NMNAT2` reference TSV | [`_david/AGENTS.md`](_david/AGENTS.md) |
| Thesis writing, UCT Prague format, papers, Undermind/literature search & curation | [`bakalarska_prace/AGENTS.md`](bakalarska_prace/AGENTS.md) |
| Remote CPU cluster (MetaCentrum PBS Pro) | `$metacentrum-run` skill + [`_david/code/tools/metacentrum/README.md`](_david/code/tools/metacentrum/README.md) |
| Remote GPU lab host (`dichtator`, Cisco VPN) | `$dichtator-run` skill |
| Environment traps (`qsprpred`, `pulp<3`, Zenodo UA, pretrained models) | [`ONBOARDING.md`](ONBOARDING.md) |

## Quick Commands

```bash
PY="$HOME/.local/share/venvs/global/bin/python"
$PY -m _david.code.rl --tag probe
$PY -m unittest discover -s _david/code/tests -p "test_*.py"
ruff check _david
$PY -m _david.code.analysis.health
```
