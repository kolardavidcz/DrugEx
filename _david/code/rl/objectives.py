"""Objective scorers, reward schemes, prior threshold calibration, and DrugEx environment."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.rl.config import MOLECULE_LEVEL, PRTD_METRICS, ROCS_PUBLISHED_MAX, SCHEMES, Config
from _david.code.rl.conformers import ETKDGConformerGenerator
from _david.code.rl.dissimilarity import Dissimilarity2DScorer
from _david.code.rl.rocs import ComboROCSScorer
from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import ParetoCrowdingDistance
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import Property

logger = logging.getLogger(__name__)


def reward_scheme(name: str, *, prtd_distance_metric: str = "min") -> Any:
    """Instantiate a DrugEx reward scheme from its short name (``PRCD``, ``PRTD``, ``WS``)."""
    if name not in SCHEMES:
        raise ValueError(
            f"unknown reward scheme {name!r}; expected one of {', '.join(sorted(SCHEMES))}"
        )
    if prtd_distance_metric not in PRTD_METRICS:
        raise ValueError(
            f"unknown prtd_distance_metric {prtd_distance_metric!r}; expected one of {PRTD_METRICS}"
        )
    if name == "PRTD":
        return SCHEMES[name](distance_metric=prtd_distance_metric)
    return SCHEMES[name]()


def scorer_key(scorer: Any) -> str:
    """Primary column key emitted by a single DrugEx scorer."""
    key = scorer.getKey()
    return str(key[0] if isinstance(key, list) else key)


def scorer_keys(scorers: Sequence[Any]) -> list[str]:
    """Flatten every column key emitted by ``scorers`` in order."""
    return [
        str(item)
        for scorer in scorers
        for item in (scorer.getKey() if isinstance(scorer.getKey(), list) else [scorer.getKey()])
    ]


def build_scorers(cfg: Config, references: list[Chem.Mol] | list[str]) -> list[Any]:
    """Build ordered objective scorers on [0, 1]: ROCS, SA desirability, and optional QED."""
    rocs = ComboROCSScorer(
        conformer_generator=ETKDGConformerGenerator(cfg),
        references=references,
        score_type="TanimotoCombo",
        color_ff=cfg.color_ff,
        n_jobs=cfg.n_jobs,
        show_progress=False,
        alignment_shape_weight=cfg.alignment_shape_weight,
        shape_weight=cfg.rocs_shape_weight,
        color_weight=cfg.rocs_color_weight,
        shape_alpha=cfg.rocs_shape_alpha,
        shape_beta=cfg.rocs_shape_beta,
        color_alpha=cfg.rocs_color_alpha,
        color_beta=cfg.rocs_color_beta,
    )
    # Scale ROCS [0, 2] -> [0, 1] so WeightedSum weights every objective on the same range.
    rocs.setModifier(ClippedScore(lower_x=0.0, upper_x=ROCS_PUBLISHED_MAX))
    # Descending SA modifier: DrugEx's unscorable SA=10.0 maps to 0.0, not 1.0.
    scorers: list[Any] = [
        rocs,
        Property("SA", modifier=ClippedScore(lower_x=cfg.sa_reward_zero, upper_x=cfg.sa_reward_one)),
    ]
    if cfg.include_qed:
        qed_mod = (
            ClippedScore(lower_x=cfg.qed_reward_zero, upper_x=cfg.qed_reward_one)
            if cfg.uses_clipped_qed()
            else None
        )
        scorers.append(Property("QED", modifier=qed_mod))
    if cfg.uses_2d_dissimilarity():
        r_one, r_zero = cfg.resolved_dissim_bounds()
        scorers.append(
            Dissimilarity2DScorer(
                cfg.reference_smiles,
                fp_type=cfg.dissim_fp,
                modifier=ClippedScore(lower_x=r_zero, upper_x=r_one),
            )
        )
    return scorers


def _reference_thresholds(
    cfg: Config, scorers: Sequence[Any], keys: Sequence[str]
) -> dict[str, float]:
    named = set(cfg.threshold_from_reference)
    unknown = named - set(MOLECULE_LEVEL)
    if unknown:
        raise ValueError(
            f"threshold_from_reference names {sorted(unknown)}; choose from {sorted(MOLECULE_LEVEL)}"
        )
    wanted = named & set(keys)
    if not wanted:
        return {}
    mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if mol is None:
        raise ValueError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    by_key = {scorer_key(scorer): scorer for scorer in scorers}
    return {name: float(np.asarray(by_key[name]([mol])).ravel()[0]) for name in sorted(wanted)}


def thresholds_from_scores(
    cfg: Config, scorers: Sequence[Any], scores: pd.DataFrame, keys: Sequence[str]
) -> list[float]:
    """Derive per-objective thresholds from a scored prior DataFrame."""
    valid = scores[scores["Valid"] == 1]
    if valid.empty:
        raise RuntimeError(f"prior produced 0 valid molecules out of {len(scores)}")

    if cfg.fixed_thresholds:
        if len(cfg.fixed_thresholds) != len(keys):
            raise ValueError(
                f"fixed_thresholds has {len(cfg.fixed_thresholds)} values for {len(keys)} objectives"
            )
        thresholds = [float(v) for v in cfg.fixed_thresholds]
        logger.info("fixed thresholds: %s", dict(zip(keys, [round(v, 4) for v in thresholds])))
        return thresholds

    from_ref = _reference_thresholds(cfg, scorers, keys)
    by_key = {scorer_key(scorer): scorer for scorer in scorers}
    thresholds: list[float] = []
    for key in keys:
        if key.startswith("Dissim2D_"):
            cut = float(cfg.dissim_threshold)
            thresholds.append(cut)
            logger.info("%s threshold %.4f taken from config dissim_threshold", key, cut)
        elif key == "SA" and cfg.sa_threshold > 0.0:
            mod = by_key[key].getModifier() if key in by_key else None
            cut = (
                float(np.asarray(mod(np.asarray([cfg.sa_threshold], dtype=float))).ravel()[0])
                if mod is not None
                else float(cfg.sa_threshold)
            )
            thresholds.append(cut)
            logger.info(
                "SA threshold %.4f taken from config sa_threshold=%.2f", cut, cfg.sa_threshold
            )
        elif key == "QED" and key not in from_ref:
            mod = by_key[key].getModifier() if key in by_key else None
            cut = (
                float(np.asarray(mod(np.asarray([cfg.qed_threshold], dtype=float))).ravel()[0])
                if mod is not None
                else float(cfg.qed_threshold)
            )
            thresholds.append(cut)
            logger.info(
                "QED threshold %.4f taken from config qed_threshold=%.2f", cut, cfg.qed_threshold
            )
        elif key in from_ref:
            thresholds.append(from_ref[key])
            logger.info("%s threshold %.4f taken from reference", key, from_ref[key])
        else:
            col = valid[key]
            cut = float(np.percentile(col, cfg.threshold_percentile))
            if cut >= col.max():
                logger.warning(
                    "%s threshold %.4f hits prior maximum (%d/%d tied)",
                    key,
                    cut,
                    int((col >= cut).sum()),
                    len(col),
                )
            thresholds.append(cut)

    logger.info(
        "thresholds at p%g of %d valid prior molecules: %s",
        cfg.threshold_percentile,
        len(valid),
        dict(zip(keys, [round(v, 4) for v in thresholds])),
    )
    return thresholds


def calibrate_thresholds(
    cfg: Config, scorers: Sequence[Any], prior_smiles: list[str]
) -> tuple[list[float], pd.DataFrame]:
    """Score the prior sample and calibrate per-objective thresholds from its valid rows."""
    probe = DrugExEnvironment(list(scorers), [0.0] * len(scorers), ParetoCrowdingDistance())
    scores = probe.getScores(prior_smiles)
    return thresholds_from_scores(cfg, scorers, scores, probe.getScorerKeys()), scores


def mark_desired(
    scores: pd.DataFrame, objectives: Sequence[str], thresholds: Sequence[float]
) -> pd.DataFrame:
    """Return a copy of ``scores`` with binary ``Desired`` set where valid rows clear all cuts."""
    marked = scores.copy()
    meets = (marked[list(objectives)] >= thresholds).all(axis=1)
    marked["Desired"] = (meets & marked["Valid"].eq(1)).astype(int)
    return marked


def build_environment(
    scorers: Sequence[Any], thresholds: Sequence[float], scheme: Any
) -> DrugExEnvironment:
    """Assemble the :class:`DrugExEnvironment` pairing scorers, thresholds, and reward scheme."""
    return DrugExEnvironment(list(scorers), list(thresholds), scheme)
