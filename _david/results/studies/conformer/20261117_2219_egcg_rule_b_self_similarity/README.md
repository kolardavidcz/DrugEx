> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `20261117_2219_egcg_rule_b_self_similarity` — EGCG Self-Recovery (`Rule B`)

**Status:** Complete **Rule B** rerun of EGCG self-similarity (matches live [`_david/code/rl/conformers.py`](../../../code/rl/conformers.py) Rule B bank builder).

## Why
Re-benchmark the `1,500`-cell EGCG self-recovery grid after switching reference selection from farthest-point diversity (**Rule A**, `20261111`) to ascending MMFF94s energy + greedy `> 0.5 Å` RMSD pruning (**Rule B**).

## What (Setup & Provenance)
- **Code & host:** [`study.py`](../../../code/micro_studies/conformer/study.py) on MetaCentrum (`n_jobs=44`, `color_ff=fdef`, `w=0.5`, Rule B; [`config.json`](config.json)).
- **Grid (`1,500` cells, `0` failures):** `6` methods × `K ∈ {1,2,4,8,16}` × `C ∈ {10,20,25,30,40}` × `10` prime seeds (`322.8` ref CPU s + `1,687.3` cell CPU s).

## Results
Verified from [`measurements.tsv`](measurements.tsv) and [`references.tsv`](references.tsv):

| Method | `K=4, C=20` med (`min`, CPU s) | Overall med (`250` cells) | Overall `p05` | Overall `min` | Ceiling rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ETKDG` | `0.9705` (`0.9007`, `0.90 s`) | `0.9649` | `0.6876` | `0.6340` | `0.0%` |
| `MMFF94_e1` / `MMFF94s_e1` | `0.9926` (`0.9464`, `1.09` / `1.11 s`) | `0.9937` | `0.8029` | `0.6589` | `36.0%` |
| `MMFF94s_e78.4` | **`0.9993`** (`0.9982`, `0.91 s`) | `0.9992` | **`0.9980`** | **`0.7950`** | `15.6%` |
| `MMFF94s_e78.4r` | `0.9994` (`0.9982`, `0.72 s`) | `0.9992` | `0.9982` | `0.7953` | `18.0%` |
| `UFF` | `0.9995` (`0.9967`, `1.07 s`) | `0.9995` | `0.9935` | `0.7451` | `20.8%` |

- **Overall ceiling rate:** `21.07%` (`316 / 1,500` cells).
- **Rule A (`20261111`) → Rule B (`20261117`) shift:** `MMFF94s_e78.4` preserves the strongest 5th percentile (`0.9980`) and worst-case floor (`0.7950`), whereas unscreened `ε=1` drops steeply in its lower tail (`p05 0.9630 → 0.8029`, `min 0.9490 → 0.6589`) and `ETKDG` median at `K=4, C=20` rises (`0.9252 → 0.9705`).

## Caveats & Limits
- Shares single-molecule / basin-collapse ceiling limits with `20261111_0604_egcg_final_self_similarity`.
- Exact ETKDG embedded pool sizes/energies differ slightly from `20261111` (`4 / 60` identical `lowest_energy` rows) due to host/RDKit environment differences (`44`-core MetaCentrum vs `4`-core WSL).

## Files
[`config.json`](config.json), [`measurements.tsv`](measurements.tsv) (`1,500`), [`references.tsv`](references.tsv) (`60`), `01_omnibus.png`, `02_pareto.png`, `03_grids.png`, `04_spread.png`.
