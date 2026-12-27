> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `_david/studies/basin/` — Conformer Basin Collapse Studies

**Status:** Complete empirical investigation across 2 finished studies and 1 superseded pilot.

## Why
Native DrugEx applies `pruneRmsThresh = 0.5 Å` during ETKDGv3 embedding *before* force-field relaxation, never after [`_david/code/rl/conformers.py`](../../code/rl/conformers.py) runs `MMFF94s (ε=78.4)`. Conformers that start `> 0.5 Å` apart can relax into the same local energy minimum, adding redundant `rdShapeAlign` work (`K × redundant_confs`). These studies measure:
1. How strongly `MMFF94s` collapses embedded conformers across `Prior`, `RL-m0`, and `RL-m1` molecules;
2. How much ROCS `TanimotoCombo` varies inside a collapsed basin (justifying post-`MMFF94s` RMSD deduplication checks in [`_david/DIAGNOSTIC_NOTES.md`](../../DIAGNOSTIC_NOTES.md) Item 1A);
3. Whether unrelaxed (`ETKDG`) vs relaxed (`MMFF94s`) training introduces asymmetric score inflation on strained geometries.

## Generator Code
- Multi-run slice-once studies (`metastudy` & `multirun`): [`_david/code/micro_studies/basin/study.py`](../../code/micro_studies/basin/study.py).
- `20261117_basin_collapse`: earlier single-run paired diagnostic (`K=1` reference).

## Subfolder Router

| Folder | Scope & Design | Key Result | Status |
| :--- | :--- | :--- | :--- |
| [`20261117_metastudy_default_e05/AGENTS.md`](20261117_metastudy_default_e05/AGENTS.md) | `2,900` unique mols (`13` `default, ε=0.05, w=0.5` RL runs + `Prior`), `C∈{20,30} × K∈{1,4} × {opt,unopt}` | `opt` `0.25 Å` collapse (`C=20`): `Prior 5.00%`, `RL-m1 13.75%`, `RL-m0 18.63%`; `RL-m0` loses `-0.0261` (`p=5.89e-37`) under `opt` | **Primary / Authoritative** |
| [`20261117_basin_collapse/AGENTS.md`](20261117_basin_collapse/AGENTS.md) | `79` paired mols (`39` Prior, `40` RL `Desired`), `opt` vs `unopt`, `K=1` ref | `0.25 Å` collapse rises `0.0% → 12.86%`; intra-basin `opt` ROCS spread median `0.00034` (`p95 0.01215`) | **Complete (`K=1` initial study)** |
| [`20261117_multirun_default_e05/AGENTS.md`](20261117_multirun_default_e05/AGENTS.md) | Early pilot sampling `128` mols across the 14 sources; only `32` mols (`Prior` + 1 `RL-m1` run) in `eval_opt.tsv.gz`; no `unopt` | Incomplete subset | **Superseded pilot — do not cite** |
