> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# `_david/code/` — Pipeline Architecture & Silent Invariants

Code is the single source of truth. Read [`rl/config.py`](rl/config.py) (`Config`) for all live defaults, schemes (`PRCD`, `PRTD`, `WS`), `color_ff` profiles, conformer budgets, and thresholds — never rely on memorized constants.

## Package Map

| Package | Role | Key Modules |
| :--- | :--- | :--- |
| `rl/` | Human-steered RL training & 3D scoring loop | `config.py`, `objectives.py`, `run.py`, `scorers/{conformers,rocs,dissimilarity}.py`, `infra/{butina,parallel,prior_cache,provenance,query_profiles}.py` |
| `analysis/` | Post-hoc diagnostics & cross-run scorecards | `health.py`, `collapse.py`, `diversity.py`, `cross_eval.py`, `sar_3d.py`, `bioactivity_eval.py`, `conformer_prebench.py`, `prebench_html.py`, `atlas_v2.py` + `atlas_v2_assets/`, `scorecard.py`, `figures.py`, `metrics.py`, `report.py` |
| `tools/` | Stop-arm rebuild & MetaCentrum PBS tooling | `score_arms.py`, `metacentrum/{submit,monitor,job}.py`, `metacentrum/README.md` |
| `micro_studies/` | Standalone conformer/basin/diversity studies | `conformer/`, `basin/`, `diversity_audit/`, `campaign_history.py` *(study configs never auto-change `rl/config.py`)* |
| `tests/` | High-signal behavioural & invariant tests | `test_rl.py`, `test_analysis.py`, `test_bioactivity_eval.py`, `test_tools.py` |

**Acyclic dependency boundaries** (enforced by `TestArchitectureBoundaries` in `tests/test_rl.py`): `rl/` imports nothing from `tools/`, `analysis/`, `micro_studies/`, or `_david/archive/`; `tools/metacentrum/job.py` uses Python stdlib only.

## 5 Silent Runtime / RDKit Invariants

These failure modes corrupt numbers silently without raising exceptions:

1. **ROCS score scale (`[0, 2]` vs `[0, 1]`):** RDKit `TanimotoCombo = Shape + Color` lives on `[0, 2]`. `rl/objectives.py` divides by `ROCS_PUBLISHED_MAX = 2.0` (`[0, 1]`) for RL objective parity, while `analysis/` normalizes back to `[0, 2]`. Never compare raw and normalized columns across regimes.
2. **Disjoint conformer RNG streams:** RDKit seeds conformer `i` as `base_seed * (i + 1)` (`42 * 43 == 43 * 42` collides). Keep reference and candidate seeds disjoint and `seed * max_conformers < 2**31`.
3. **ETKDG & multiprocessing parity:** Create a fresh `ETKDGv3()` per molecule (`EmbedMultipleConfs` mutates `maxIterations` in place when `0`); enable double-precision all-properties pickle mode before pooling (default float32 pickle caused `0.069` overlay drift); keep `numThreads = 1` inside worker pools to prevent oversubscription.
4. **Conformer symmetry & ROCS rigid-body invariance:** Reference and candidate conformers share `rl/scorers/conformers.py` (pure `ETKDGv3`, `PROTONATE = False` so neutral EGCG is not deprotonated, `CANONICALIZE_TAUTOMER = True`, stereo-verified `K` reference bank via Taylor–Butina at PubChem3D `RMSD_pred`, rigid-body aligned onto `#1` via `align_conformers`). `rl/scorers/rocs.py:_canonicalize_conformer_deterministic` resolves the 4-way proper eigenvector sign ambiguity of `ComputeCanonicalTransform` via heavy-atom odd moments (`sum(x^3)` / `sum(Z*x)`), eliminating world-axis optimizer drift in `rdShapeAlign.AlignShapes` (`0.388` ComboT on `Imatinib` → `0.00e+00`).
5. **Reward, checkpoints & denominators:** `PRCD`/`PRTD` ignore `thresholds` in the reward (`WS` converts them to weights). Clean completion writes `models/desired_ratio_at_stop.pkg` and `models/best_desired_ratio.pkg`; `SIGTERM` writes `models/interrupted.pkg`.
   - Unscorable SA = `10.0` (worst) and failed ROCS = `0.0` — never silently drop failed parses from denominators.  
   - Upstream `SequenceExplorer` hardcodes per-epoch eval to `n_samples / 10` (`100` at `n_samples=1000`) vs `n_final = 10000`
   - pure-agent Taylor–Butina diversity telemetry runs separately via `rl/infra/butina.py`.

## Commands

```bash
PY="$HOME/.local/share/venvs/global/bin/python"
RUFF="$HOME/.local/bin/ruff"

# 1-epoch smoke repro (local WSL)
$PY -m _david.code.rl --tag repro \
  --set epochs=1 --set min_epochs=1 --set n_samples=10 --set batch_size=10 \
  --set n_prior=10 --set n_final=10 --set max_conformers=2 --set max_isomers=1 \
  --set output_root=/tmp/drugex_repro

# Tests & lint (use test_analysis.py / test_tools.py for ~2s iteration; full suite ~60s w/ real spawn pools)
$PY -m unittest discover -b -s _david/code/tests -p "test_*.py"
$RUFF check _david

# Pre-RL 3D conformer calibration for any medicine (saves 3D HTML bundle + registers profile)
$PY -m _david.code.analysis.conformer_prebench --smiles "<SMILES>" --name "<Drug>" --register
$PY -m _david.code.analysis.conformer_prebench --list-profiles
$PY -m _david.code.rl --profile <slug> --tag <run_tag>

# Post-run analysis & stop-arm recovery
$PY -m _david.code.analysis <run_dir>
$PY -m _david.code.analysis.health
$PY -m _david.code.analysis.collapse
$PY -m _david.code.analysis.atlas_v2
$PY -m _david.code.analysis.scorecard --preset all
$PY -m _david.code.analysis.bioactivity_eval score <run_dir> --top-3d 100
$PY -m _david.code.tools.score_arms <run_dir>
```
