# `_david/studies/conformer/` — Conformer Generation, Reference-Bank & Ablation Studies

**Status:** Complete series closing conformer tuning (`MMFF94s`, `ε=78.4`, `K=4`, `C=20`, Rule B, `RDKit ETKDGv3`). Settled decisions live in [`../../DECISIONS.md`](../../DECISIONS.md).

## Why
Establish empirical, reproducible answers for four pipeline choices:
1. Force field & electrostatic screening (`ETKDG` vs `UFF` vs `MMFF94` vs `MMFF94s`, `ε=1` vs `ε=78.4` constant/distance-dependent vs `NoEstat`).
2. Reference bank size `K` and candidate conformer budget `C`.
3. Reference bank selector (**Rule A** farthest-point diversity vs **Rule B** ascending MMFF94s energy + greedy heavy-atom RMSD `> 0.5 Å` pruning, now standard in [`_david/code/rl/conformers.py`](../../code/rl/conformers.py)).
4. Search engine & torsion potential (`RDKit ETKDGv3 + MMFF94s` vs `CDPKit CONFORGE` / `MMFF94S_RTOR`).

## Bank-Rule Lineage
- **Rule A (`2026-11-11` to `2026-11-16`):** Global minimum-energy anchor + greedy farthest-point RMSD selection.
- **Rule B (`2026-11-17` to `2026-12-04`, live pipeline rule):** Ascending MMFF94s energy + greedy `RMSD > 0.5 Å` filter. Identical to Rule A at `K=1`; lowers random cross-molecule background (`0.7389 → 0.7225`) and sharpens self-recovery (`1.9554 → 1.9748`) at `K=4`.

## Generator Code & Subfolder Router
Code lives in [`_david/code/micro_studies/conformer/`](../../code/micro_studies/conformer/) (`study.py`, `cross_study.py`, `protocol_ablation.py`, `figures.py`, `cross_figures.py`, `config.py`).

| Folder | Design & Cohort | Bank Rule | Key Outcome |
| :--- | :--- | :--- | :--- |
| [`20261111_0604_egcg_final_self_similarity`](20261111_0604_egcg_final_self_similarity/AGENTS.md) | EGCG self-recovery (`6` methods × `5 K` × `5 C` × `10` seeds, `fdef`, WSL 4c) | Rule A | `MMFF94s_e78.4` leads median+p05 (`0.9992 / 0.9978`); has [`REPORT.md`](20261111_0604_egcg_final_self_similarity/REPORT.md) |
| [`20261116_0312_prior1000_cross`](20261116_0312_prior1000_cross/AGENTS.md) | `50 × 1,000 = 50,000` prior pairs (`ETKDG`, `MMFF94s_e78.4`, `UFF`, `default`, 48c) | Rule A | Historical Rule A baseline; superseded by `20261117_2219_prior1000_cross_rule_b` |
| [`20261116_egcg_vs_prior1000`](20261116_egcg_vs_prior1000/AGENTS.md) | EGCG queried against the `1,000` prior candidates (`default`) | Rule A | EGCG `p85 = 0.7736` (`MMFF94s_e78.4`); 2D ECFP4 vs 3D `ρ = 0.0864` |
| [`20261117_2219_egcg_rule_b_self_similarity`](20261117_2219_egcg_rule_b_self_similarity/AGENTS.md) | EGCG self-recovery rerun (`1,500` cells, `fdef`, MetaCentrum 44c) | **Rule B** | `MMFF94s_e78.4` retains top p05 (`0.9980`); `ε=1` tail drops (`0.9630 → 0.8029`) |
| [`20261117_2219_prior1000_cross_rule_b`](20261117_2219_prior1000_cross_rule_b/AGENTS.md) | **Primary multi-molecule cross-study** (`50 × 1,000` exact same mols, `default`, 44c) | **Rule B** | Isolates pure Rule A→B shift; 2D/3D `ρ = 0.105–0.110`; has `version_presentation/` |
| [`20261204_0212_conforge_ablation_v1`](20261204_0212_conforge_ablation_v1/AGENTS.md) | **Closing 5-arm ablation** (`2,688` mols: `RDKit D=78.4` vs `NoEstat` vs `3× CONFORGE`) | **Rule B** | `NoEstat` (`ρ=0.999`) & `RTOR` (`ρ=0.996`) null; CONFORGE locks `100%` catechols (**`DNMT1` caveat in reports!**) |

*Note:* [`notes2.txt`](notes2.txt) is a 7-line informal Czech scratch note by David.
