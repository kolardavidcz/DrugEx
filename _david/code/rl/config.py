"""Experiment configuration: fixed protocol constants, typed specs, and validated RL settings."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from drugex.training.rewards import (
    ParetoCrowdingDistance,
    ParetoTanimotoDistance,
    WeightedSum,
)

# --------------------------------------------------------------------------------------
# Fixed protocol constants (decided for the thesis; never swept per run)
# --------------------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EGCG = "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"

#: Keep Dimorphite-DL protonation off: at pH 7.4 it deprotonates all 8 EGCG phenols (-8 anion),
#: breaking both default (ColorT 0.566) and fdef (ColorT 0.344, wiping out all 8 H-bond donors).
#: [AUDIT NOTE 2026-12-26] Under live color_ff='fdef', RDKit BaseFeatures.fdef uses SMARTS-based
#: BasicGroup/AcidicGroup rules so neutral aliphatic amines ALREADY perceive PosIonizable+Donor
#: (ColorT = 0.946 vs protonated); only carboxylic acids (-COOH vs -COO-, ColorT = 0.278) and
#: color_ff='default' (amine ColorT = 0.476) remain sensitive. Verify acid ionization post-hoc.
PROTONATE = False
#: Standardize tautomers via RDKit TautomerEnumerator (capped at 50 transforms in upstream DrugEx).
CANONICALIZE_TAUTOMER = True
#: Default conformer engine (Round-6 unanimous lock-in + 40-epoch 6-gate closed-loop RL GO;
#: override via ``--set conformer_engine=ETKDGv3`` for the ``ETKDG_SP_1.0xRP`` / ``Butina`` controls).
CONFORMER_ENGINE = "CONFORGE"
#: Supported conformer engines: pure RDKit ``ETKDGv3`` or CDPKit ``CONFORGE`` Systematic Best.
CONFORMER_ENGINES = ("ETKDGv3", "CONFORGE")
#: Default ETKDGv3 reference-bank selection (backward-compatible default).
REFERENCE_SELECTION = "butina_rmsd_pred"
#: Supported reference-bank selectors (empty string auto-resolves by ``conformer_engine``).
REFERENCE_SELECTIONS = (
    "",
    "butina_rmsd_pred",
    "sp_mmff94s_rmsd_pred",
    "conforge_best_rmsd_pred",
)
#: Locked CONFORGE Systematic Best protocol constants (Seidel 2023 [BENCHMARKED OUTCOME];
#: Bolton 2011 / Kim 2013 [BENCHMARKED OUTCOME]; McNutt 2023 Fig. 7 [BENCHMARKED PARAMETER]).
#: Note: ``MMFF94S_RTOR_XOOP_NO_ESTAT`` is intentionally excluded (forces pyramidal sulfonamide N
#: strictly planar at k_oop=0.15 vs 0.00; not Seidel 2023's benchmarked default).
CONFORGE_FORCE_FIELD = "MMFF94S_RTOR_NO_ESTAT"
CONFORGE_SAMPLE_ANGLE_TOL_RANGES = True
CONFORGE_REF_MIN_RMSD = 0.3
CONFORGE_REF_ENERGY_WINDOW = 15.0
CONFORGE_REF_MAX_OUT = 200
CONFORGE_CAND_MIN_RMSD = 0.5
CONFORGE_CAND_ENERGY_WINDOW = 15.0
#: Reference embedding seed (disjoint from candidate seed 0xC0FFEE; safe under seed * attempts < 2**31).
REFERENCE_EMBED_SEED = 1_000_003
#: Published TanimotoCombo ceiling [0, 2]; RL rewards are scaled onto [0, 1].
ROCS_PUBLISHED_MAX = 2.0
#: Objectives scored from 2D structure alone (reference value can stand in for a prior percentile).
MOLECULE_LEVEL = ("SA", "QED")

#: DrugEx reward schemes (canonical short names matching upstream ``drugex/train.py``).
SCHEMES: dict[str, type[Any]] = {
    "PRCD": ParetoCrowdingDistance,
    "PRTD": ParetoTanimotoDistance,
    "WS": WeightedSum,
}
#: Supported RDKit 3D colour force-field profiles.
COLOR_FFS = ("default", "fdef")
#: Supported Tanimoto distance aggregation modes when ``scheme`` is PRTD.
PRTD_METRICS = ("min", "mean", "mutual")
#: Supported 2D dissimilarity modes (empty string disables the 4th objective).
DISSIM_FPS = ("", "murcko_ecfp4", "gen_murcko_ecfp4", "murcko_ecfp6", "gen_murcko_ecfp6", "rdkfp", "gen_murcko_mcs")
#: Default ``(reward_one, reward_zero)`` hinge bounds per 2D mode (prior p90 + 0.30).
#: [AUDIT FLAG 2026-12-25] TEMPORARY HEURISTIC calibrated from an unreviewed AI prior probe;
#: never head-to-head benchmarked in RuSH (Rossen 2025 [A-]) or Hu et al. (2017 [B-]).
DISSIM_DEFAULTS: dict[str, tuple[float, float]] = {
    "murcko_ecfp4": (0.35, 0.65),
    "gen_murcko_ecfp4": (0.55, 0.85),
    "murcko_ecfp6": (0.28, 0.58),
    "gen_murcko_ecfp6": (0.44, 0.74),
    "rdkfp": (0.15, 0.45),
    "gen_murcko_mcs": (0.48, 0.78),
}

_T = TypeVar("_T")


# --------------------------------------------------------------------------------------
# Typed parameter views (constructed from flat Config fields for clean dispatch)
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TanimotoCombo:
    """Symmetric Tanimoto 3D shape + colour combo scoring on ``[0, 2]``."""
    shape_weight: float = 1.0
    color_weight: float = 1.0


@dataclass(frozen=True)
class TverskyCombo:
    """Asymmetric Tversky 3D shape + colour combo scoring on ``[0, 2]``."""
    shape_weight: float = 1.0
    color_weight: float = 1.0
    shape_alpha: float = 1.0
    shape_beta: float = 1.0
    color_alpha: float = 1.0
    color_beta: float = 1.0

RocsScoring = TanimotoCombo | TverskyCombo


@dataclass(frozen=True)
class FixedThreshold:
    """Explicit fixed Desired cutoff."""
    value: float

@dataclass(frozen=True)
class PriorPercentileThreshold:
    """Desired cutoff calibrated at a percentile of valid prior molecules."""
    percentile: float

@dataclass(frozen=True)
class ReferenceScoreThreshold:
    """Desired cutoff equal to the reference molecule's own objective score."""

ThresholdRule = FixedThreshold | PriorPercentileThreshold | ReferenceScoreThreshold


# --------------------------------------------------------------------------------------
# Experiment Config (flat fields for CLI ``--set name=value`` and ``config.json``)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Immutable, validated settings for one DrugEx RL run, conformer generator, and ROCS scorer."""

    reference_smiles: str = EGCG  # query molecule; its 3D conformer bank is built from this

    # Primary thesis experiment axes
    scheme: str = "PRCD"  # PRCD | PRTD | WS (matching upstream drugex/train.py)
    prtd_distance_metric: str = ""  # "" (unused) | min | mean | mutual (used only when scheme is PRTD)
    epsilon: float = 0.1  # per-token probability of mutating from the frozen prior
    include_qed: bool = True  # include QED alongside ROCS and SA
    # [AUDIT NOTE 2026-12-26] Knowledge-base rationale: RDKit's built-in "default" 5-pattern fallback has NO
    # hydrophobe class (drugex/training/scorers/rocs_rdkit.py:39-45), whereas BaseFeatures.fdef activates all 6
    # types incl. Hydrophobe (essential for NMNAT2 R3 hydrophobe SAR) + SMARTS-ionizable BasicGroup/AcidicGroup.
    # Caveat: earlier fdef > default RL stats predated ca712ab6's +H [D3,D4] fix; verify post-fix parity via 3-seed leaf.
    color_ff: str = "fdef"  # default | fdef
    alignment_shape_weight: float = 0.5  # rdShapeAlign pose-optimizer weight [0, 1]
    rocs_shape_weight: float = 1.0  # shape weight in combo scoring (>= 0; normalized by w_s + w_c)
    rocs_color_weight: float = 1.0  # colour weight in combo scoring (>= 0; normalized by w_s + w_c)
    rocs_shape_alpha: float = 1.0  # shape Tversky alpha (uncovered reference volume)
    rocs_shape_beta: float = 1.0  # shape Tversky beta (excess candidate volume)
    rocs_color_alpha: float = 1.0  # colour Tversky alpha (uncovered reference colour)
    rocs_color_beta: float = 1.0  # colour Tversky beta (excess candidate colour)
    reference_conformers: int = 4  # K: max Butina centroids kept in reference.sdf
    max_conformers: int = 20  # C: candidate conformers per stereoisomer
    dissim_fp: str = ""  # "" (off) | murcko_ecfp4 | gen_murcko_ecfp4 | murcko_ecfp6 | gen_murcko_ecfp6 | rdkfp | gen_murcko_mcs
    dissim_reward_one: float | None = None  # raw 2D sim <= this maps to 1.0 (None = FP default)
    dissim_reward_zero: float | None = None  # raw 2D sim >= this maps to 0.0 (None = FP default)
    dissim_threshold: float = 0.5  # [0, 1] Desired threshold on modified 2D dissimilarity
    dissim_alpha: float = 1.0  # 2D Tversky alpha (uncovered reference features; 1.0/1.0 = Tanimoto)
    dissim_beta: float = 1.0  # 2D Tversky beta (excess candidate features; 1.0/1.0 = Tanimoto)

    # RL schedule & calibration protocol
    epochs: int = 100  # hard cap; patience normally stops earlier
    patience: int = 20  # epochs without improvement before early stopping
    min_epochs: int = 40  # earliest epoch early stopping may trigger
    n_samples: int = 1000  # molecules scored per epoch for the policy gradient
    batch_size: int = 128  # molecules per policy-gradient step
    beta: float = 0.0  # reward baseline subtracted in the policy gradient
    use_crover: bool = False  # opt-in DrugEx v2/v3 independent crover RNN during exploration
    reload_interval: int = 0  # opt-in DrugEx v2/v3 crover reload interval in epochs (0 = disabled)

    n_prior: int = 10000  # prior molecules sampled to calibrate thresholds
    n_final: int = 10000  # molecules sampled from the final policy checkpoint

    # [AUDIT NOTE 2026-12-26] [USED] pragmatic calibrations: Ertl 2009 never ablated [3, 5] as an RL hinge.
    # qed_reward_one=0.80 keeps QED an active target up to the potent-drug median (0.804; 15.4% prior >= 0.80)
    # while blocking 0.80->0.95 corner hacking (22.9% of uncapped RL stops >= 0.90); pass --set qed_reward_one=0.85
    # (optional looser tradeoff, above potent p95=0.842) or 1.0 (uncapped legacy). Prior cache stores raw QED.
    sa_reward_zero: float = 5.0  # raw SA >= this maps to desirability 0.0
    sa_reward_one: float = 3.0  # raw SA <= this maps to desirability 1.0
    qed_reward_one: float = 0.80  # flat-top QED ceiling via ClippedScore(0, qed_reward_one); optional 0.85 or 1.0
    fixed_thresholds: tuple[float, ...] = ()  # explicit thresholds overriding per-objective rules
    threshold_percentile: float = 90.0  # [USED] prior percentile used to calibrate ROCS threshold
    qed_threshold: float = 0.5  # [0, 1] raw QED Desired threshold
    threshold_from_reference: tuple[str, ...] = ("SA",)  # objectives calibrated to reference score

    monitor_sample_size: int = 1000  # pure-agent draws per epoch for Taylor-Butina diversity (0 = off)

    # Conformer & reference-bank protocol (ETKDGv3 or CDPKit CONFORGE Systematic Best)
    conformer_engine: str = CONFORMER_ENGINE  # ETKDGv3 | CONFORGE
    reference_selection: str = ""  # "" (auto by engine) | butina_rmsd_pred | sp_mmff94s_rmsd_pred | conforge_best_rmsd_pred
    max_isomers: int = 4  # enumerated unassigned stereoisomers cap
    # [AUDIT FLAG 2026-12-25] Papyrus05.5 emits 0% @/@@ tokens, so False gives 2-chiral-center candidates
    # 4 x 20 = 80 confs vs 20 for achiral (4x max-pair extreme-value boost; Kim 2012 [B-] [BENCHMARKED OUTCOME]).
    # Kept False for B0 prior-cache compatibility; audit stereocenter inflation post-hoc or test True as a 3-seed leaf.
    equalize_stereo_confs: bool = False  # True splits max_conformers evenly across enumerated isomers
    max_heavy_atoms: int = 45  # candidates above this are skipped (score 0)
    max_rotatable_bonds: int = 15  # candidates above this are skipped (score 0)
    timeout: int = 20  # per-isomer ETKDG timeout in s (matches upstream DrugEx default; 0 = unlimited)
    reference_attempts: int = 250  # unpruned ETKDGv3 conformers embedded for Taylor-Butina density
    reference_rmsd: float | None = None  # angstrom override (None = PubChem3D RMSD_pred, Bolton 2011)

    # Execution
    seed: int = 42  # Python / NumPy / PyTorch seed
    # -1 = MetaCentrum PBS-calibrated (reads PBS_NUM_PPN / NCPUS, optionally capped by DRUGEX_SCORE_NJOBS)
    n_jobs: int = -1
    output_root: Path = PROJECT_ROOT / "_david" / "output"

    def __post_init__(self) -> None:
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {self.scheme!r}; expected one of {sorted(SCHEMES)}")
        if self.prtd_distance_metric and self.prtd_distance_metric not in PRTD_METRICS:
            raise ValueError(
                f"unknown prtd_distance_metric {self.prtd_distance_metric!r}; "
                f"expected '' or one of {PRTD_METRICS}"
            )
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")
        if self.color_ff not in COLOR_FFS:
            raise ValueError(f"unknown color_ff {self.color_ff!r}; expected one of {COLOR_FFS}")
        if not 0.0 <= self.alignment_shape_weight <= 1.0:
            raise ValueError("alignment_shape_weight must be in [0, 1]")
        for name in (
            "rocs_shape_weight",
            "rocs_color_weight",
            "rocs_shape_alpha",
            "rocs_shape_beta",
            "rocs_color_alpha",
            "rocs_color_beta",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.rocs_shape_weight + self.rocs_color_weight <= 0.0:
            raise ValueError("rocs_shape_weight + rocs_color_weight must be positive")
        if self.rocs_shape_alpha + self.rocs_shape_beta <= 0.0:
            raise ValueError("rocs_shape_alpha + rocs_shape_beta must be positive")
        if self.rocs_color_alpha + self.rocs_color_beta <= 0.0:
            raise ValueError("rocs_color_alpha + rocs_color_beta must be positive")

        if not all(map(math.isfinite, self.fixed_thresholds)):
            raise ValueError(f"fixed_thresholds must be finite, not {self.fixed_thresholds!r}")
        n_objectives = 2 + int(self.include_qed) + int(self.uses_2d_dissimilarity())
        if self.fixed_thresholds and len(self.fixed_thresholds) != n_objectives:
            raise ValueError(
                f"fixed_thresholds has {len(self.fixed_thresholds)} values for {n_objectives} objectives"
            )
        unknown_ref = set(self.threshold_from_reference) - set(MOLECULE_LEVEL)
        if unknown_ref:
            raise ValueError(
                f"threshold_from_reference names {sorted(unknown_ref)}; "
                f"choose from {sorted(MOLECULE_LEVEL)}"
            )
        if not 0.0 <= self.threshold_percentile <= 100.0:
            raise ValueError("threshold_percentile must be in [0, 100]")
        if not math.isfinite(self.qed_threshold) or not 0.0 <= self.qed_threshold <= 1.0:
            raise ValueError(
                f"qed_threshold must be finite in [0, 1], got {self.qed_threshold!r}"
            )
        if not math.isfinite(self.qed_reward_one) or not 0.0 < self.qed_reward_one <= 1.0:
            raise ValueError(
                f"qed_reward_one must be finite in (0, 1], got {self.qed_reward_one!r}"
            )

        if min(self.n_samples, self.epochs, self.batch_size, self.n_prior, self.n_final) < 1:
            raise ValueError("n_samples, epochs, batch_size, n_prior, and n_final must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.reload_interval < 0:
            raise ValueError(f"reload_interval must be >= 0, got {self.reload_interval!r}")
        if self.min_epochs > self.epochs:
            raise ValueError("min_epochs cannot exceed epochs")
        if not math.isfinite(self.beta):
            raise ValueError(f"beta must be finite, got {self.beta!r}")
        if not (math.isfinite(self.sa_reward_one) and math.isfinite(self.sa_reward_zero)):
            raise ValueError(
                f"sa_reward_one and sa_reward_zero must be finite, got {(self.sa_reward_one, self.sa_reward_zero)!r}"
            )
        if self.sa_reward_one >= self.sa_reward_zero:
            raise ValueError("sa_reward_one must be below sa_reward_zero")
        if self.monitor_sample_size < 0:
            raise ValueError("monitor_sample_size must be non-negative")

        if self.conformer_engine not in CONFORMER_ENGINES:
            raise ValueError(
                f"unknown conformer_engine {self.conformer_engine!r}; "
                f"expected one of {CONFORMER_ENGINES}"
            )
        if self.reference_selection not in REFERENCE_SELECTIONS:
            raise ValueError(
                f"unknown reference_selection {self.reference_selection!r}; "
                f"expected one of {REFERENCE_SELECTIONS}"
            )
        resolved_sel = self.resolved_reference_selection()
        if self.conformer_engine == "CONFORGE" and resolved_sel != "conforge_best_rmsd_pred":
            raise ValueError(
                f"conformer_engine='CONFORGE' requires reference_selection='' or "
                f"'conforge_best_rmsd_pred', got {self.reference_selection!r}"
            )
        if self.conformer_engine == "ETKDGv3" and resolved_sel == "conforge_best_rmsd_pred":
            raise ValueError(
                "reference_selection='conforge_best_rmsd_pred' requires conformer_engine='CONFORGE'"
            )
        if min(self.reference_attempts, self.reference_conformers, self.max_conformers, self.max_isomers) < 1:
            raise ValueError(
                "reference_attempts, reference_conformers, max_conformers, and max_isomers must be positive"
            )
        if self.max_heavy_atoms < 1 or self.max_rotatable_bonds < 0:
            raise ValueError("max_heavy_atoms must be >= 1 and max_rotatable_bonds >= 0")
        if self.timeout < 0:
            raise ValueError(f"timeout must be >= 0, got {self.timeout!r}")
        if self.reference_rmsd is not None and (
            not math.isfinite(self.reference_rmsd) or self.reference_rmsd <= 0.0
        ):
            raise ValueError(
                f"reference_rmsd must be None (PubChem3D RMSD_pred) or finite > 0, "
                f"got {self.reference_rmsd!r}"
            )

        if self.dissim_fp not in DISSIM_FPS:
            raise ValueError(
                f"unknown dissim_fp {self.dissim_fp!r}; expected one of {DISSIM_FPS}"
            )
        if not math.isfinite(self.dissim_threshold) or not 0.0 <= self.dissim_threshold <= 1.0:
            raise ValueError(
                f"dissim_threshold must be finite in [0, 1], got {self.dissim_threshold!r}"
            )
        for name in ("dissim_alpha", "dissim_beta"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.dissim_alpha + self.dissim_beta <= 0.0:
            raise ValueError("dissim_alpha + dissim_beta must be positive")
        if self.uses_2d_dissimilarity():
            r_one, r_zero = self.resolved_dissim_bounds()
            if not (math.isfinite(r_one) and math.isfinite(r_zero)):
                raise ValueError(f"dissim bounds must be finite, got {(r_one, r_zero)!r}")
            if not (0.0 <= r_one < r_zero <= 1.0):
                raise ValueError(
                    f"dissim bounds must satisfy 0 <= reward_one < reward_zero <= 1, "
                    f"got {(r_one, r_zero)!r}"
                )

    def resolved_reference_selection(self) -> str:
        """Resolved reference-bank selection strategy for ``self.conformer_engine``."""
        if self.reference_selection:
            return self.reference_selection
        if self.conformer_engine == "CONFORGE":
            return "conforge_best_rmsd_pred"
        return REFERENCE_SELECTION

    def resolved_prtd_metric(self) -> str:
        """Distance aggregation metric for PRTD (defaults to ``'min'`` when PRTD is active)."""
        if self.scheme == "PRTD":
            return self.prtd_distance_metric or "min"
        return ""

    def uses_2d_dissimilarity(self) -> bool:
        """Whether the 2D-dissimilarity scaffold-hopping objective is enabled."""
        return bool(self.dissim_fp)

    def resolved_dissim_bounds(self) -> tuple[float, float]:
        """Return ``(reward_one, reward_zero)`` using calibrated per-FP defaults when ``None``."""
        default_one, default_zero = DISSIM_DEFAULTS[self.dissim_fp]
        r_one = default_one if self.dissim_reward_one is None else float(self.dissim_reward_one)
        r_zero = default_zero if self.dissim_reward_zero is None else float(self.dissim_reward_zero)
        return r_one, r_zero

    def uses_tversky_rocs(self) -> bool:
        """Whether ROCS scoring uses asymmetric Tversky (any alpha/beta != 1.0)."""
        return not (
            self.rocs_shape_alpha == 1.0
            and self.rocs_shape_beta == 1.0
            and self.rocs_color_alpha == 1.0
            and self.rocs_color_beta == 1.0
        )

    def rocs_scoring(self) -> RocsScoring:
        """Return the typed :class:`TanimotoCombo` or :class:`TverskyCombo` parameter bundle."""
        if self.uses_tversky_rocs():
            return TverskyCombo(
                shape_weight=self.rocs_shape_weight,
                color_weight=self.rocs_color_weight,
                shape_alpha=self.rocs_shape_alpha,
                shape_beta=self.rocs_shape_beta,
                color_alpha=self.rocs_color_alpha,
                color_beta=self.rocs_color_beta,
            )
        return TanimotoCombo(
            shape_weight=self.rocs_shape_weight,
            color_weight=self.rocs_color_weight,
        )

    def uses_default_rocs_combo(self) -> bool:
        """Whether ROCS scoring uses standard symmetric 1:1 TanimotoCombo."""
        return (
            not self.uses_tversky_rocs()
            and self.rocs_shape_weight == 1.0
            and self.rocs_color_weight == 1.0
        )

    def threshold_rules(self, keys: Sequence[str]) -> dict[str, ThresholdRule]:
        """Map each objective key to its typed :data:`ThresholdRule`."""
        if self.fixed_thresholds:
            if len(self.fixed_thresholds) != len(keys):
                raise ValueError(
                    f"fixed_thresholds has {len(self.fixed_thresholds)} values for {len(keys)} objectives"
                )
            return {
                key: FixedThreshold(float(val))
                for key, val in zip(keys, self.fixed_thresholds, strict=True)
            }
        from_ref = set(self.threshold_from_reference)
        rules: dict[str, ThresholdRule] = {}
        for key in keys:
            if key in from_ref:
                rules[key] = ReferenceScoreThreshold()
            elif key == "QED":
                rules[key] = FixedThreshold(float(self.qed_threshold))
            elif key.startswith("Dissim2D_"):
                rules[key] = FixedThreshold(float(self.dissim_threshold))
            else:
                rules[key] = PriorPercentileThreshold(float(self.threshold_percentile))
        return rules

    @classmethod
    def from_dict(cls, recorded: Mapping[str, Any]) -> Config:
        """Restore a :class:`Config` from ``config.json``, normalizing legacy sentinels."""
        cleaned = dict(recorded)
        # Map legacy pre-CONFORGE configs (omitting conformer_engine) & sentinels onto ETKDGv3 defaults.
        if not cleaned.get("conformer_engine"):
            cleaned["conformer_engine"] = "ETKDGv3"
        if cleaned.get("reference_rmsd") == 0.0:
            cleaned["reference_rmsd"] = None
        if cleaned.get("reference_selection") == "greedy_rmsd":
            cleaned["reference_selection"] = ""
        for key in ("dissim_reward_one", "dissim_reward_zero"):
            if isinstance(cleaned.get(key), (int, float)) and float(cleaned[key]) < 0.0:
                cleaned[key] = None
        return dataclass_from_dict(cls, cleaned)

    def pretrained(self) -> tuple[Path, Path]:
        """Return ``(checkpoint_path, vocab_path)`` for the Papyrus pretrained SMILES-RNN."""
        base = PROJECT_ROOT / "tutorial/data/models/pretrained/smiles-rnn/Papyrus05.5_smiles_rnn_PT"
        paths = base / f"{base.name}.pkg", base / f"{base.name}.vocab"
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing pretrained model: " + ", ".join(missing))
        return paths


def coerce_field_value(field: dataclasses.Field[Any], raw: str) -> Any:
    """Coerce a CLI ``name=value`` string into ``field``'s declared type."""
    ann = str(field.type)
    if "None" in ann and raw.lower() in ("none", "null", ""):
        return None
    if "bool" in ann:
        if raw.lower() not in ("true", "false", "1", "0"):
            raise SystemExit(f"{field.name} is a boolean; got {raw!r}")
        return raw.lower() in ("true", "1")
    if "tuple" in ann:
        inner = float if "float" in ann else int if "int" in ann else str
        text = raw.strip().strip("()[]")
        return tuple(inner(p.strip()) for p in text.split(",") if p.strip()) if text else ()
    for name, cast in (("int", int), ("float", float), ("Path", Path)):
        if name in ann:
            return cast(raw)
    return raw


def parse_dataclass_overrides(cls: type[_T], overrides: Sequence[str]) -> _T:
    """Construct dataclass ``cls`` from repeatable ``name=value`` CLI overrides."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    values: dict[str, Any] = {}
    for item in overrides:
        name, sep, raw = item.partition("=")
        name = name.strip()
        if not sep:
            raise SystemExit(f"--set expects name=value, got {item!r}")
        if name not in fields:
            raise SystemExit(f"unknown setting {name!r}. Valid: {', '.join(sorted(fields))}")
        values[name] = coerce_field_value(fields[name], raw.strip())
    return cls(**values)


def dataclass_from_dict(cls: type[_T], recorded: Mapping[str, Any]) -> _T:
    """Restore dataclass ``cls`` from a JSON-like mapping, converting ``Path`` and ``tuple``."""
    values: dict[str, Any] = {}
    for field in dataclasses.fields(cls):
        value = recorded.get(field.name)
        if value is None:
            continue
        ann = str(field.type)
        if "Path" in ann:
            value = Path(value)
        elif "tuple" in ann:
            value = tuple(value)
        values[field.name] = value
    return cls(**values)
