"""Experiment configuration: every hyperparameter of one DrugEx RL run in one place."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from _david.code.rl.rewards import ConstrainedParetoCrowdingDistance
from drugex.training.rewards import (
    ParetoCrowdingDistance,
    ParetoTanimotoDistance,
    WeightedSum,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EGCG = "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"

#: DrugEx reward schemes by short name (PRCD/PRTD ignore thresholds; PRCD_V2/WS use thresholds).
SCHEMES = {
    "PRCD": ParetoCrowdingDistance,
    "PRCD_V2": ConstrainedParetoCrowdingDistance,
    "PRTD": ParetoTanimotoDistance,
    "WS": WeightedSum,
}
#: Supported RDKit 3D colour force-field profiles.
COLOR_FFS = ("default", "fdef", "oe_mills_dean")
#: Supported Tanimoto distance aggregation modes for ``ParetoTanimotoDistance`` (``PRTD``).
PRTD_METRICS = ("min", "mean", "mutual")
#: Supported 2D dissimilarity fingerprint modes (empty string disables the 4th objective).
DISSIM_FPS = ("", "murcko_ecfp4", "gen_murcko_ecfp4", "rdkfp")
#: Calibrated unfolded sparse-count ``(reward_one, reward_zero)`` hinge bounds per 2D FP mode
#: (at midpoint 0.50: murcko_ecfp4 & gen_murcko_ecfp4 preserve 95% [38/40] and rdkfp preserves
#: 97.5% [39/40] of non-EGCG wet-lab NMNAT2 actives while demoting EGCG/flavan/isostere clones).
DISSIM_DEFAULTS: dict[str, tuple[float, float]] = {
    "murcko_ecfp4": (0.35, 0.65),
    "rdkfp": (0.15, 0.45),
    "gen_murcko_ecfp4": (0.55, 0.85),
}
#: Published TanimotoCombo ceiling [0, 2]; rewards are scaled onto [0, 1].
ROCS_PUBLISHED_MAX = 2.0
#: Objectives scored from 2D structure alone (reference value can stand in for a prior percentile).
MOLECULE_LEVEL = ("SA", "QED")

_T = TypeVar("_T")


@dataclass(frozen=True)
class Config:
    """Immutable settings for one DrugEx RL run, conformer generator, and ROCS scorer."""

    reference_smiles: str = EGCG  # query molecule; its 3D conformer bank is built from this

    # Primary thesis experiment axes
    scheme: str = "PRCD"  # PRCD | PRCD_V2 | PRTD | WS
    prtd_distance_metric: str = "min"  # min | mean | mutual (used when scheme == "PRTD")
    epsilon: float = 0.1  # per-token probability of mutating from the frozen prior
    include_qed: bool = True  # include QED alongside ROCS and SA (prevents PAINS/polyphenol hacking)
    qed_reward_zero: float = 0.0  # raw QED <= this maps to 0.0 (0.0 with qed_reward_one=1.0 = unmodified)
    qed_reward_one: float = 1.0  # raw QED >= this saturates at 1.0 (e.g. 0.70 stops hyper-QED hacking)
    color_ff: str = "fdef"  # default | fdef | oe_mills_dean
    alignment_shape_weight: float = 0.5  # rdShapeAlign pose-optimizer weight [0, 1]
    rocs_shape_weight: float = 1.0  # shape weight in combo scoring (>= 0; normalized by w_s + w_c)
    rocs_color_weight: float = 1.0  # colour weight in combo scoring (>= 0; normalized by w_s + w_c)
    rocs_shape_alpha: float = 1.0  # shape Tversky alpha (uncovered reference volume)
    rocs_shape_beta: float = 1.0  # shape Tversky beta (excess candidate volume)
    rocs_color_alpha: float = 1.0  # colour Tversky alpha (uncovered reference colour)
    rocs_color_beta: float = 1.0  # colour Tversky beta (excess candidate colour)
    reference_conformers: int = 4  # K: poses kept in reference.sdf
    max_conformers: int = 20  # C: candidate conformers per stereoisomer
    dissim_fp: str = ""  # "" (off) | murcko_ecfp4 | gen_murcko_ecfp4 | rdkfp
    dissim_reward_one: float = -1.0  # raw 2D sim <= this maps to 1.0 (-1 = calibrated fp default)
    dissim_reward_zero: float = -1.0  # raw 2D sim >= this maps to 0.0 (-1 = calibrated fp default)
    dissim_threshold: float = 0.5  # [0, 1] Desired threshold on modified 2D dissimilarity

    # RL schedule & calibration protocol
    epochs: int = 100  # hard cap; patience normally stops earlier
    patience: int = 20  # epochs without improvement before early stopping
    min_epochs: int = 40  # earliest epoch early stopping may trigger
    n_samples: int = 1000  # molecules scored per epoch for the policy gradient
    batch_size: int = 128  # molecules per policy-gradient step
    beta: float = 0.0  # reward baseline subtracted in the policy gradient

    n_prior: int = 10000  # prior molecules sampled to calibrate thresholds
    n_final: int = 10000  # molecules sampled from the final policy checkpoint

    sa_reward_zero: float = 5.0  # raw SA >= this maps to desirability 0.0
    sa_reward_one: float = 3.0  # raw SA <= this maps to desirability 1.0
    sa_threshold: float = 0.0  # <= 0 uses threshold_from_reference/percentile; > 0 sets raw SA cutoff [1, 10]
    fixed_thresholds: tuple[float, ...] = ()  # explicit thresholds overriding percentile calibration
    threshold_percentile: float = 90.0  # prior percentile used to calibrate ROCS threshold
    qed_threshold: float = 0.5  # [0, 1] raw QED Desired threshold (mapped through QED modifier if clipped)
    threshold_from_reference: tuple[str, ...] = ("SA",)  # objectives calibrated to reference

    monitor_sample_size: int = 1000  # pure-agent draws per epoch for Taylor-Butina diversity (0 = off)

    # Conformer & reference-bank protocol (pure ETKDGv3 + Taylor-Butina on PubChem3D RMSD_pred)
    max_isomers: int = 4  # enumerated unassigned stereoisomers cap
    equalize_stereo_confs: bool = False  # True splits max_conformers across enumerated isomers (fixed total C)
    max_heavy_atoms: int = 45  # candidates above this are skipped (score 0)
    max_rotatable_bonds: int = 15  # candidates above this are skipped (score 0)
    timeout: int = 60  # per-isomer ETKDG timeout in seconds (0 = unlimited)
    reference_attempts: int = 250  # unpruned ETKDGv3 conformers embedded for Taylor-Butina density
    reference_rmsd: float = 0.0  # angstrom; <= 0 uses PubChem3D RMSD_pred (Bolton 2011), > 0 overrides

    # Execution
    seed: int = 42  # Python / NumPy / PyTorch seed
    n_jobs: int = -1  # -1 = all allocated cores (capped by DRUGEX_SCORE_NJOBS)
    output_root: Path = PROJECT_ROOT / "_david" / "output"

    def __post_init__(self) -> None:
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {self.scheme!r}; expected one of {sorted(SCHEMES)}")
        if self.prtd_distance_metric not in PRTD_METRICS:
            raise ValueError(
                f"unknown prtd_distance_metric {self.prtd_distance_metric!r}; "
                f"expected one of {PRTD_METRICS}"
            )
        if self.color_ff not in COLOR_FFS:
            raise ValueError(f"unknown color_ff {self.color_ff!r}; expected one of {COLOR_FFS}")
        if not all(map(math.isfinite, self.fixed_thresholds)):
            raise ValueError(f"fixed_thresholds must be finite, not {self.fixed_thresholds!r}")
        if not 0 <= self.alignment_shape_weight <= 1:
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
        if not 0 < self.threshold_percentile < 100:
            raise ValueError("threshold_percentile must be in (0, 100)")
        if not math.isfinite(self.qed_threshold) or not 0.0 <= self.qed_threshold <= 1.0:
            raise ValueError(
                f"qed_threshold must be finite in [0, 1], got {self.qed_threshold!r}"
            )
        if not (math.isfinite(self.qed_reward_zero) and math.isfinite(self.qed_reward_one)):
            raise ValueError(
                f"qed_reward bounds must be finite, got {(self.qed_reward_zero, self.qed_reward_one)!r}"
            )
        if not (0.0 <= self.qed_reward_zero < self.qed_reward_one <= 1.0):
            raise ValueError(
                f"qed_reward bounds must satisfy 0 <= qed_reward_zero < qed_reward_one <= 1, "
                f"got {(self.qed_reward_zero, self.qed_reward_one)!r}"
            )
        if not math.isfinite(self.sa_threshold) or (
            self.sa_threshold != 0.0 and not (1.0 <= self.sa_threshold <= 10.0)
        ):
            raise ValueError(
                f"sa_threshold must be 0.0 (auto) or finite in [1, 10], got {self.sa_threshold!r}"
            )
        if min(self.n_samples, self.epochs) < 1:
            raise ValueError("n_samples and epochs must be positive")
        if self.min_epochs > self.epochs:
            raise ValueError("min_epochs cannot exceed epochs")
        if self.sa_reward_one >= self.sa_reward_zero:
            raise ValueError("sa_reward_one must be below sa_reward_zero")
        if self.monitor_sample_size < 0:
            raise ValueError("monitor_sample_size must be non-negative")
        if self.reference_attempts < 1 or self.reference_conformers < 1:
            raise ValueError("reference_attempts and reference_conformers must be positive")
        if not math.isfinite(self.reference_rmsd) or self.reference_rmsd < 0.0:
            raise ValueError(
                f"reference_rmsd must be finite and >= 0 (0 = auto RMSD_pred), got {self.reference_rmsd!r}"
            )
        if self.dissim_fp not in DISSIM_FPS:
            raise ValueError(
                f"unknown dissim_fp {self.dissim_fp!r}; expected one of {DISSIM_FPS}"
            )
        if not math.isfinite(self.dissim_threshold) or not 0.0 <= self.dissim_threshold <= 1.0:
            raise ValueError(
                f"dissim_threshold must be finite in [0, 1], got {self.dissim_threshold!r}"
            )
        if self.uses_2d_dissimilarity():
            r_one, r_zero = self.resolved_dissim_bounds()
            if not (math.isfinite(r_one) and math.isfinite(r_zero)):
                raise ValueError(f"dissim bounds must be finite, got {(r_one, r_zero)!r}")
            if not (0.0 <= r_one < r_zero <= 1.0):
                raise ValueError(
                    f"dissim bounds must satisfy 0 <= reward_one < reward_zero <= 1, "
                    f"got {(r_one, r_zero)!r}"
                )

    def uses_2d_dissimilarity(self) -> bool:
        """Whether the Phase-2 2D-dissimilarity scaffold-hopping objective is enabled."""
        return bool(self.dissim_fp)

    def resolved_dissim_bounds(self) -> tuple[float, float]:
        """Return ``(reward_one, reward_zero)`` using calibrated per-FP defaults when ``< 0``."""
        default_one, default_zero = DISSIM_DEFAULTS[self.dissim_fp]
        r_one = default_one if self.dissim_reward_one < 0.0 else float(self.dissim_reward_one)
        r_zero = default_zero if self.dissim_reward_zero < 0.0 else float(self.dissim_reward_zero)
        return r_one, r_zero

    def uses_clipped_qed(self) -> bool:
        """Whether ``QED`` uses a non-identity ``ClippedScore`` desirability ramp."""
        return not (self.qed_reward_zero == 0.0 and self.qed_reward_one == 1.0)

    def uses_tversky_rocs(self) -> bool:
        """Whether ROCS scoring uses asymmetric Tversky (any alpha/beta != 1.0)."""
        return not (
            self.rocs_shape_alpha == 1.0
            and self.rocs_shape_beta == 1.0
            and self.rocs_color_alpha == 1.0
            and self.rocs_color_beta == 1.0
        )

    def uses_default_rocs_combo(self) -> bool:
        """Whether ROCS scoring uses standard symmetric 1:1 TanimotoCombo."""
        return (
            self.rocs_shape_weight == 1.0
            and self.rocs_color_weight == 1.0
            and self.rocs_shape_alpha == 1.0
            and self.rocs_shape_beta == 1.0
            and self.rocs_color_alpha == 1.0
            and self.rocs_color_beta == 1.0
        )

    @classmethod
    def from_dict(cls, recorded: Mapping[str, Any]) -> Config:
        """Restore a :class:`Config` from ``config.json``, ignoring obsolete legacy keys."""
        return dataclass_from_dict(cls, recorded)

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
