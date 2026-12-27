> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261111_0604_egcg_final_self_similarity` — EGCG Self-Recovery (`Rule A`)

**Status:** Complete historical baseline (**Rule A** farthest-point bank). See [`../20261117_2219_egcg_rule_b_self_similarity/AGENTS.md`](../20261117_2219_egcg_rule_b_self_similarity/AGENTS.md) for the live **Rule B** rerun, and [`REPORT.md`](REPORT.md) for full commentary.

## Why
Quantify how conformer minimization, dielectric model, reference bank cap `K`, and candidate budget `C` affect EGCG self-recovery (`max(shape + colour) / 2`) and CPU cost.

## What (Setup & Provenance)
- **Code & host:** `_david/code/micro_studies/conformer/study.py` on WSL (`n_jobs=4`, `color_ff=fdef`, `alignment_shape_weight=0.5`, Rule A bank; [`config.json`](config.json)).
- **Grid (`1,500` cells, `0` failures):** `6` methods (`ETKDG`, `UFF`, `MMFF94_e1`, `MMFF94s_e1`, `MMFF94s_e78.4`, `MMFF94s_e78.4r`) × `K ∈ {1, 2, 4, 8, 16}` × `C ∈ {10, 20, 25, 30, 40}` × `10` prime seeds (`1,080.3` ref CPU s + `5,779.2` cell CPU s).

## Results
Verified from [`measurements.tsv`](measurements.tsv) and [`references.tsv`](references.tsv):

| Method | `K=4, C=20` med (`min`, CPU s) | Overall med (`250` cells) | Overall `p05` | Overall `min` | Ceiling rate (`≥ 1 - 10⁻⁶`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ETKDG` | `0.9252` (`0.8071`, `2.53 s`) | `0.9297` | `0.7859` | `0.6539` | `0.0%` |
| `MMFF94_e1` / `MMFF94s_e1` | `0.9972` (`0.9894`, `3.89` / `3.63 s`) | `0.9944` | `0.9630` | `0.9490` | `48.0%` |
| `MMFF94s_e78.4` | **`0.9992`** (`0.9988`, `3.62 s`) | `0.9992` | **`0.9978`** | `0.7987` | `17.2%` |
| `MMFF94s_e78.4r` | `0.9993` (`0.9988`, `3.19 s`) | `0.9991` | `0.9977` | `0.8021` | `17.2%` |
| `UFF` | `0.9994` (`0.9984`, `3.59 s`) | `0.9993` | `0.9926` | `0.6048` | `18.0%` |

- **Overall ceiling rate:** `24.73%` (`371 / 1,500` cells) — self-recovery largely tracks basin funneling rather than conformational accuracy.
- **Levers & saturation (`C=20` across `K`, `K=4` across `C`):** On `ETKDG`, `K 1→8` gains `+0.1152` (`0.8527 → 0.9679`) vs `+0.0259` across `C 10→40` (`0.9035 → 0.9294`); minimized EGCG pools contain only `5–6` (`MMFF94*`) or `6` (`UFF`) distinct `> 0.5 Å` poses, so `K=8` and `K=16` yield identical banks.
- **`MMFF94 == MMFF94s` on EGCG:** Identical to every digit because EGCG (`C₂₂H₁₈O₁₁`) contains zero nitrogen atoms.
- **Constant vs distance-dependent dielectric (`78.4` vs `78.4r`):** Indistinguishable (`0.9992` vs `0.9991` overall median).

## Caveats & Limits
- Uses **Rule A** bank (pipeline switched to Rule B on `2026-11-17`).
- Self-recovery measures ensemble reproducibility / basin collapse, not bioactive crystal-pose recovery ([`../../../DECISIONS.md`](../../../DECISIONS.md) `2026-11-10`).
- Note `REPORT.md` reproduces an earlier module invocation (`_david.conformer`, now `_david.code.micro_studies.conformer`).

## Files
[`REPORT.md`](REPORT.md), [`config.json`](config.json), [`measurements.tsv`](measurements.tsv) (`1,500` rows), [`references.tsv`](references.tsv) (`60` rows), `01_omnibus.png`, `02_pareto.png`, `03_grids.png`, `04_spread.png`.
