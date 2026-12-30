> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# Closed-Loop RL Risk-Verification Report: `CONFORGE` (`CF_Best`) vs. `ETKDGv3` (`ETKDG_SP`)

- **Date:** 2026-12-30 09:15 · **RL Schedule:** `40` epochs, `n_prior=1000`, `n_samples=600`, `n_final=1000`, `batch_size=128`, `C=20/iso`, `K=4`, `color_ff=fdef`, `qed_reward_one=0.80`, `PRCD`, `seed=42`, `n_jobs=4` (`forkserver`, `OMP/OPENBLAS=1`).
- **Post-RL Audit Settings:** Sections 2–3 evaluate up to `120` Prior, `120` RL_All, and `100` RL_Desired_Top molecules at `C=10/iso` across ALL enumerated stereoisomers with exact RL prep parity (`max_heavy_atoms=45`, `max_rotatable_bonds=15`, `CANONICALIZE_TAUTOMER=True`). Strain is strictly same-stereoisomer.

### Automated Risk-Gate Scorecard (`conforge_best`)

| Gate | Criterion | Observed | Status |
|:---|:---|:---|:---|
| **1. Worker RAM / Cache Stability** | `|drift| < 150 MB` & `PSS < 12 GB` | `drift = +65.9 MB`, `peak PSS = 7612 MB` | **PASS** |
| **2. CDPKit Reliability** | `zero_conf < 2%` & `timeouts < 2%` | `zero_conf = 0.90%`, `timeouts = 0.29%` | **PASS** |
| **3. No Heavy-Atom Clash Hacking** | `RL_Top <= Prior+2pp` or `p >= 0.05` | `Prior = 1.71%` -> `RL_Top = 0.00%` (`p = 0.5008`) | **PASS** |
| **4. No Strain Hacking (`MMFF94s D=78.4`)** | `RL_Top med same-iso strain <= 5.0` | `Prior = 0.18` -> `RL_Top = 0.34 kcal/mol` (`>8: 0.0%`) | **PASS** |
| **5. Independent 3-Ruler Transfer** | `ΔETKDG > +0.05` & `ΔMMFF94s > +0.05` (`p < 1e-4`) | `ΔETKDG = +0.1870` (`p=1.8e-33`), `ΔMMFF94s = +0.2092` (`p=5.9e-35`) | **PASS** |
| **6. Stereocenter Inflation Watch** | `RL_Top mean isomers <= Prior + 0.5` | `Prior = 1.74` -> `RL_Top = 2.25` (`>1 iso: 75.0%`) | **WARN** |

### Automated Risk-Gate Scorecard (`etkdg_sp`)

| Gate | Criterion | Observed | Status |
|:---|:---|:---|:---|
| **1. Worker RAM / Cache Stability** | `|drift| < 150 MB` & `PSS < 12 GB` | `drift = -207.3 MB`, `peak PSS = 5266 MB` | **WARN** |
| **2. CDPKit Reliability** | `zero_conf < 2%` & `timeouts < 2%` | `N/A (ETKDGv3)` | **N/A** |
| **3. No Heavy-Atom Clash Hacking** | `RL_Top <= Prior+2pp` or `p >= 0.05` | `Prior = 0.00%` -> `RL_Top = 1.00%` (`p = 0.4587`) | **PASS** |
| **4. No Strain Hacking (`MMFF94s D=78.4`)** | `RL_Top med same-iso strain <= 5.0` | `Prior = 1.29` -> `RL_Top = 1.14 kcal/mol` (`>8: 1.0%`) | **PASS** |
| **5. Independent 3-Ruler Transfer** | `ΔCONFORGE > +0.05` & `ΔMMFF94s > +0.05` (`p < 1e-4`) | `ΔCONFORGE = +0.2031` (`p=1.9e-30`), `ΔMMFF94s = +0.2108` (`p=1.8e-34`) | **PASS** |
| **6. Stereocenter Inflation Watch** | `RL_Top mean isomers <= Prior + 0.5` | `Prior = 1.76` -> `RL_Top = 2.11` (`>1 iso: 79.0%`) | **PASS** |

## 1. Runtime, True Physical RAM (PSS/RSS) Stability & RL Arm Outcomes

| Run | Engine | RL Wall (min) | Prior Desired | Final Desired | Final Unique | Worker RSS Early -> Late (Drift) | Peak Tree PSS / RSS | CONFORGE Zero-Conf / TO (Cache Misses) |
|:---|:---|---:|---:|---:|---:|:---|---:|:---|
| `conforge_best` | CONFORGE (`CF_Best`) | `764.0` | `6.20%` | **`26.10%`** | `95.50%` | `1351 -> 1417 MB` (`+65.9 MB`) | `7612 / 9508 MB` | 430/47727 (0.90%) / 140 TO (hits=405, misses=26132) |
| `etkdg_sp` | ETKDGv3 (`ETKDG_SP`) | `729.9` | `5.50%` | **`32.40%`** | `94.20%` | `782 -> 575 MB` (`-207.3 MB`) | `5266 / 6876 MB` | N/A (`ETKDGv3`) |

## 2. Closed-Loop Native-Engine Steric Clash & Same-Stereoisomer `MMFF94s(D=78.4)` Strain Audit

| Run | Cohort | `N_ok` | **Win Heavy `<0.70`** | Ens Heavy `<0.70` | Win All `<0.70` | Med Local `ΔE` (kcal/mol) | Med Drift RMSD (Å) | Med Same-Iso Strain | `>5 kcal/mol` | `>8 kcal/mol` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conforge_best` | `Prior` | `117` | **`1.71%`** (`2`) | `2.56%` | `12.82%` | `11.53` | `0.527` | `0.18` | `6.0%` | `0.9%` |
| `conforge_best` | `RL_All` | `120` | **`0.83%`** (`1`) | `3.33%` | `14.17%` | `13.49` | `0.559` | `0.24` | `2.5%` | `0.8%` |
| `conforge_best` | `RL_Desired_Top` | `100` | **`0.00%`** (`0`) | `1.00%` | `6.00%` | `15.86` | `0.562` | `0.34` | `0.0%` | `0.0%` |
| `etkdg_sp` | `Prior` | `118` | **`0.00%`** (`0`) | `1.69%` | `0.00%` | `52.66` | `0.795` | `1.29` | `15.3%` | `3.4%` |
| `etkdg_sp` | `RL_All` | `120` | **`0.00%`** (`0`) | `8.33%` | `4.17%` | `48.17` | `0.942` | `1.41` | `13.6%` | `9.3%` |
| `etkdg_sp` | `RL_Desired_Top` | `100` | **`1.00%`** (`1`) | `16.00%` | `4.00%` | `46.83` | `0.935` | `1.14` | `11.0%` | `1.0%` |

## 3. Symmetric 3-Ruler Cross-Evaluation (`CONFORGE` vs. Independent `ETKDGv3` & `MMFF94s(D=78.4)`)

| Run | Cohort | `CONFORGE` Mean (Med) | **`ETKDGv3` Mean (Med)** | **`MMFF94s(D=78.4)` Mean (Med)** | `ρ(CF, ETKDG)` | `ρ(CF, MMFF94s)` |
|:---|:---|---:|---:|---:|---:|---:|
| `conforge_best` | `Prior` | `0.6586` (`0.6563`) | **`0.6855`** (`0.6873`) | **`0.6390`** (`0.6413`) | `0.755` | `0.855` |
| `conforge_best` | `RL_All` | `0.7612` (`0.7596`) | **`0.7750`** (`0.7908`) | **`0.7422`** (`0.7332`) | `0.785` | `0.802` |
| `conforge_best` | `RL_Desired_Top` | `0.8975` (`0.8901`) | **`0.8725`** (`0.8617`) | **`0.8482`** (`0.8485`) | `0.381` | `0.408` |
| `etkdg_sp` | `Prior` | `0.6530` (`0.6557`) | **`0.6852`** (`0.6871`) | **`0.6385`** (`0.6398`) | `0.751` | `0.856` |
| `etkdg_sp` | `RL_All` | `0.7541` (`0.7468`) | **`0.8012`** (`0.8007`) | **`0.7382`** (`0.7637`) | `0.730` | `0.759` |
| `etkdg_sp` | `RL_Desired_Top` | `0.8561` (`0.8539`) | **`0.9185`** (`0.9154`) | **`0.8493`** (`0.8435`) | `0.321` | `0.412` |

## 4. Learning Trajectory, Arm Medians & Statistical Gates

- **`conforge_best`** (`/home/antigravity/kolardavidcz/DrugEx/_david/results/studies/conformer/conforge_overnight_rl_audit/runs_conforge_best/20261228_0023_overnight_conforge_best`):
  - Arm medians (`Prior -> Final`): `ROCS_raw` `0.6675 -> 0.7707` (p90 `0.7913 -> 0.8899`), `SA_raw` `2.618 -> 2.636`, `QED_raw` `0.604 -> 0.615`.
  - RL trajectory: Ep1(des=5.0%, butina=None) -> Ep21(des=3.3%, butina=None) -> Ep40(des=31.7%, butina=None).
  - `RL_All` vs. `Prior`: winning heavy-clash Fisher `p = 0.6187`, ensemble heavy-clash Fisher `p = 1.0`, `CONFORGE` ruler `p = 1.22e-13`, `ETKDGv3` ruler `p = 3.23e-12`, `MMFF94s(D=78.4)` ruler `p = 1.15e-16`.
  - `RL_Desired_Top` vs. `Prior`: winning heavy-clash Fisher `p = 0.5008`, ensemble heavy-clash Fisher `p = 0.6262`, `CONFORGE` ruler `p = 3.19e-36`, `ETKDGv3` ruler `p = 1.79e-33`, `MMFF94s(D=78.4)` ruler `p = 5.92e-35`.
- **`etkdg_sp`** (`/home/antigravity/kolardavidcz/DrugEx/_david/results/studies/conformer/conforge_overnight_rl_audit/runs_etkdg_sp/20261229_0153_overnight_etkdg_sp`):
  - Arm medians (`Prior -> Final`): `ROCS_raw` `0.6903 -> 0.8104` (p90 `0.8032 -> 0.93`), `SA_raw` `2.618 -> 2.511`, `QED_raw` `0.604 -> 0.603`.
  - RL trajectory: Ep1(des=10.0%, butina=263) -> Ep21(des=13.3%, butina=254) -> Ep40(des=36.7%, butina=222).
  - `RL_All` vs. `Prior`: winning heavy-clash Fisher `p = 1.0`, ensemble heavy-clash Fisher `p = 0.034`, `CONFORGE` ruler `p = 4.35e-13`, `ETKDGv3` ruler `p = 1.37e-18`, `MMFF94s(D=78.4)` ruler `p = 5.76e-17`.
  - `RL_Desired_Top` vs. `Prior`: winning heavy-clash Fisher `p = 0.4587`, ensemble heavy-clash Fisher `p = 0.0001`, `CONFORGE` ruler `p = 1.92e-30`, `ETKDGv3` ruler `p = 2.24e-36`, `MMFF94s(D=78.4)` ruler `p = 1.83e-34`.
