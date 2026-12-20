"""Literature-standard constrained Pareto reward schemes for DrugEx RL.

Implements DrugEx v2's threshold-constrained Pareto ranking (Liu et al. 2021, J. Cheminform.
13:85, Eqs. 4–5) paired with NSGA-II constrained-domination crowding distance (Deb et al. 2002,
Section IV-B), using vectorized non-dominated sorting without touching read-only ``drugex/``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from drugex.training.rewards import ParetoCrowdingDistance


def _pareto_front_mask(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (all columns maximized; identical ties kept)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    finite = np.all(np.isfinite(pts), axis=1)
    if not np.any(finite):
        return np.ones(n, dtype=bool)
    fin_idx = np.flatnonzero(finite)
    fin_pts = pts[fin_idx]
    order = np.argsort(-np.sum(fin_pts, axis=1), kind="mergesort")
    work = fin_pts[order]
    idx = fin_idx[order]
    pos = 0
    while pos < len(work):
        cur = work[pos]
        dominated = np.all(cur >= work, axis=1) & np.any(cur > work, axis=1)
        keep = ~dominated
        work = work[keep]
        idx = idx[keep]
        pos = int(keep[:pos].sum()) + 1
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def fast_pareto_fronts(scores: np.ndarray) -> list[np.ndarray]:
    """Partition ``scores`` into non-dominated fronts (most dominant first; ascending indices).

    Matches ``drugex.utils.get_Pareto_fronts`` front membership bit-for-bit using vectorized
    NumPy dominance checks instead of nested Python loops.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n = len(arr)
    if n == 0:
        return []
    rem_ids = np.arange(n, dtype=int)
    rem_scores = arr
    fronts: list[np.ndarray] = []
    while len(rem_scores) > 0:
        mask = _pareto_front_mask(rem_scores)
        fronts.append(rem_ids[mask])
        rem_scores = rem_scores[~mask]
        rem_ids = rem_ids[~mask]
    return fronts


class ConstrainedParetoCrowdingDistance(ParetoCrowdingDistance):
    """Constrained NSGA-II / DrugEx v2 Pareto crowding reward (``PRCD_V2``).

    Enforces Liu et al. (2021) Eqs. 4–5 and Deb et al. (2002) constrained domination:

    - **Desired tier** (``all(scores >= thresholds)``): ranked on continuous unclamped
      ``scores`` via non-dominated sorting + NSGA-II crowding distance and mapped evenly onto
      ``(0.5, 1.0]`` so every desired molecule strictly outranks every undesired molecule while
      retaining full continuous 3D ROCS gradient above threshold.
    - **Undesired tier** (``any(scores < thresholds)``): ranked on threshold-clamped progress
      ``min(score_i / threshold_i, 1.0)`` (Eq. 4) and mapped evenly onto ``(0.0, 0.5]`` so
      undesired corner-hackers (e.g., hyper-QED / low-ROCS molecules) cannot farm infinite
      boundary crowding reward on already-satisfied objectives, while valid undesired molecules
      remain strictly above invalid SMILES (``0.0``).
    """

    def getParetoFronts(self, scores: np.ndarray) -> list[np.ndarray]:
        """Return non-dominated fronts via fast vectorized dominance sorting."""
        return fast_pareto_fronts(np.asarray(scores, dtype=float))

    def __call__(
        self,
        smiles: Sequence[str],
        scores: np.ndarray,
        thresholds: Sequence[float],
    ) -> np.ndarray:
        """Compute constrained Pareto crowding rewards in ``(0.0, 0.5]`` / ``(0.5, 1.0]``."""
        _ = smiles
        s = np.asarray(scores, dtype=float)
        if s.ndim == 1:
            s = s.reshape(-1, 1)
        n = len(s)
        if n == 0:
            return np.zeros((0, 1), dtype=float)

        t = np.asarray(thresholds, dtype=float).reshape(1, -1)
        desired_mask = np.all(s >= t, axis=1)
        rewards = np.zeros((n, 1), dtype=float)

        undes_idx = np.flatnonzero(~desired_mask)
        n_u = len(undes_idx)
        if n_u > 0:
            denom = np.where(t > 1e-8, t, 1.0)
            d_u = np.where(t > 1e-8, np.minimum(s[undes_idx] / denom, 1.0), 1.0)
            fronts_u = fast_pareto_fronts(d_u)
            order_u = self.getMoleculeRank(fronts_u, scores=d_u)
            rewards[undes_idx[order_u], 0] = (np.arange(n_u, dtype=float) + 1.0) / (2.0 * n_u)

        des_idx = np.flatnonzero(desired_mask)
        n_d = len(des_idx)
        if n_d > 0:
            s_d = s[des_idx]
            fronts_d = fast_pareto_fronts(s_d)
            order_d = self.getMoleculeRank(fronts_d, scores=s_d)
            rewards[des_idx[order_d], 0] = 0.5 + (np.arange(n_d, dtype=float) + 1.0) / (2.0 * n_d)

        return rewards
