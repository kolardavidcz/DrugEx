"""Objective scorers, reward schemes, prior threshold calibration, and DrugEx environment."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.rl.config import (
    PRTD_METRICS,
    ROCS_PUBLISHED_MAX,
    SCHEMES,
    Config,
    FixedThreshold,
    PriorPercentileThreshold,
    ReferenceScoreThreshold,
    TverskyCombo,
)
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.scorers.conformers import build_conformer_generator
from _david.code.rl.scorers.dissimilarity import Dissimilarity2DScorer
from _david.code.rl.scorers.rocs import ComboROCSScorer
from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import ParetoCrowdingDistance, ParetoTanimotoDistance
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import Property

logger = logging.getLogger(__name__)


def reward_scheme(name: str, *, prtd_distance_metric: str = "") -> Any:
    """Instantiate a DrugEx reward scheme from its canonical name (``PRCD``, ``PRTD``, ``WS``)."""
    cls = SCHEMES.get(name)
    if cls is None:
        raise ValueError(f"unknown reward scheme {name!r}; expected one of {sorted(SCHEMES)}")
    if cls is ParetoTanimotoDistance:
        metric = prtd_distance_metric or "min"
        if metric not in PRTD_METRICS:
            raise ValueError(f"unknown prtd_distance_metric {metric!r}; expected one of {PRTD_METRICS}")
        return cls(distance_metric=metric)
    return cls()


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
    """Build ordered objective scorers on [0, 1]: ROCS, SA desirability, QED, and optional 2D dissim."""
    scoring = cfg.rocs_scoring()
    rocs_kwargs: dict[str, Any] = {
        "shape_weight": scoring.shape_weight,
        "color_weight": scoring.color_weight,
    }
    if isinstance(scoring, TverskyCombo):
        rocs_kwargs.update(
            shape_alpha=scoring.shape_alpha,
            shape_beta=scoring.shape_beta,
            color_alpha=scoring.color_alpha,
            color_beta=scoring.color_beta,
        )
    rocs = ComboROCSScorer(
        conformer_generator=build_conformer_generator(cfg),
        references=references,
        score_type="TanimotoCombo",
        color_ff=cfg.color_ff,
        n_jobs=resolve_workers(cfg.n_jobs),
        show_progress=False,
        alignment_shape_weight=cfg.alignment_shape_weight,
        **rocs_kwargs,
    )
    # Scale ROCS [0, 2] -> [0, 1] so every objective shares the same unit interval.
    rocs.setModifier(ClippedScore(lower_x=0.0, upper_x=ROCS_PUBLISHED_MAX))
    # Descending SA modifier: DrugEx's unscorable SA=10.0 maps to 0.0, not 1.0.
    scorers: list[Any] = [
        rocs,
        Property("SA", modifier=ClippedScore(lower_x=cfg.sa_reward_zero, upper_x=cfg.sa_reward_one)),
    ]
    if cfg.include_qed:
        qed_mod = (
            ClippedScore(lower_x=0.0, upper_x=cfg.qed_reward_one)
            if cfg.qed_reward_one < 1.0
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
                n_jobs=cfg.n_jobs,
                alpha=cfg.dissim_alpha,
                beta=cfg.dissim_beta,
            )
        )
    return scorers


def thresholds_from_scores(
    cfg: Config, scorers: Sequence[Any], scores: pd.DataFrame, keys: Sequence[str]
) -> list[float]:
    """Resolve per-objective Desired thresholds from ``cfg.threshold_rules(keys)``."""
    valid = scores[scores["Valid"] == 1]
    if valid.empty:
        raise RuntimeError(f"prior produced 0 valid molecules out of {len(scores)}")

    rules = cfg.threshold_rules(keys)
    by_key = {scorer_key(scorer): scorer for scorer in scorers}
    ref_mol: Chem.Mol | None = None
    thresholds: list[float] = []

    for key in keys:
        rule = rules[key]
        if isinstance(rule, FixedThreshold):
            cut = rule.value
            if key == "QED" and not cfg.fixed_thresholds:
                mod = by_key[key].getModifier()
                if mod is not None:
                    cut = float(np.asarray(mod(np.array([cut], dtype=float))).ravel()[0])
        elif isinstance(rule, ReferenceScoreThreshold):
            if ref_mol is None:
                ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
                if ref_mol is None:
                    raise ValueError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
            cut = float(np.asarray(by_key[key]([ref_mol])).ravel()[0])
        elif isinstance(rule, PriorPercentileThreshold):
            col = valid[key]
            cut = float(np.percentile(col, rule.percentile))
            if cut >= col.max():
                logger.warning(f"{key} threshold {cut:.4f} hits prior maximum ({int((col >= cut).sum())}/{len(col)} tied)")
        else:
            raise TypeError(f"unsupported threshold rule: {rule!r}")
        thresholds.append(cut)

    logger.info(f"resolved thresholds ({len(valid)} valid prior mols): {dict(zip(keys, [round(v, 4) for v in thresholds]))}")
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
