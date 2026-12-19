"""Per-run chemical-diversity profiling with a per-run cache.

    python -m _david.code.analysis.diversity [--workers N] [--force] [--limit N]

The collapse verdict sees *duplication*, but not chemical concentration: 1,200 distinct
canonicals can be one scaffold family wearing 1,200 hats, and a 50-draw per-epoch eval
cannot see either. So this module reads each run's arm tables molecule by molecule — the
stop arm (``final_desired_ratio_at_stop.tsv``, the live final policy) and its prior — and
computes the generative-modelling diversity repertoire on the unique valid molecules:

- **effective molecules / scaffolds** — exp(Shannon entropy) of the multiplicity and
  scaffold distributions: how many distinct findings the arm effectively holds, in the
  units of a uniform arm;
- **internal diversity and nearest-neighbour similarity** — 1 − mean pairwise Tanimoto,
  and each molecule's closest neighbour: a mode-collapsed arm clusters at NN ≈ 1 even
  when every canonical is distinct;
- **hierarchical internal diversity** — the same pairwise measure on the Murcko scaffolds
  alone and on the side chains left after cutting them away: an arm that varies only its
  substituents has breadth in the whole molecules but none in its scaffold families;
- **scaffold entropy ratio and effective desired yield** — effective scaffolds per
  effective molecule, and desired fraction × effective scaffolds per draw: how much of
  the reward a run buys is actually distinct chemistry rather than one series;
- **prior echo and novelty** — each stop-arm molecule's closest prior molecule: reward
  bought by re-describing the prior (echo) versus by finding new space (novelty);
- **a 2-D PCA thumbnail** of stop and prior unique molecules, fitted on both: the
  chemical-space picture of what training moved, for the atlases to draw.

Each profile lands in ``<run>/cache_stats/diversity.json``, keyed to the size and mtime
of the arm tables it was computed from: fresh profiles are skipped on re-run, and the
collapse scanner picks them up for the atlas payloads without recomputation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.analysis._helpers import iter_run_dirs, morgan_fp
from _david.code.analysis._helpers import read_table as _read_table
from _david.code.analysis.metrics import (
    CIRCLES_N_SHUFFLES,
    SCAFFOLD_CIRCLES_SIM,
    UNFOLDED_CIRCLES_SIM,
    scaffold_circles_unfolded,
    sparse_morgan_keys,
    sparse_sphere_exclusion,
    sphere_exclusion_clusters,
)
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.provenance import atomic_write_text

logger = logging.getLogger(__name__)

#: Bump when the profile's meaning changes, so every cache invalidates at once.
DIVERSITY_VERSION = 5
#: ECFP4 similarity cutoff for legacy folded #Circles (distance d = 0.60 -> Tc < 0.40).
CIRCLES_SIM = 0.40

#: A neighbour this close is the same finding twice; a prior match this close is an echo.
NEAR_DUP_SIM = 0.90
PRIOR_ECHO_SIM = 0.95
NOVEL_SIM = 0.60

#: Morgan fingerprint geometry and the thumbnail's point budget.
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048
THUMB_POINTS = 600

STOP_ARM = "final_desired_ratio_at_stop.tsv"
PRIOR_ARM = "prior.tsv"

_EMPTY_PAIRWISE: dict[str, Any] = {
    "internal_diversity": None,
    "nn_sim_p50": None,
    "nn_sim_p90": None,
    "nn_sim_max": None,
    "near_dup_rate": None,
    "min_sim": None,
}
_EMPTY_CROSS: dict[str, Any] = {
    "prior_sim_p50": None,
    "prior_echo_rate": None,
    "novelty_rate": None,
}


def _rocs_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if "TanimotoCombo" in column or column == "ROCS":
            return column
    return None


class ArmUniques:
    """One arm's unique valid molecules, with everything the profile needs of them.

    ``canonicals[i]`` appeared ``counts[i]`` times in the draw; ``desired[i]`` is the best
    Desired any of its copies reached (the same canonical can be scored differently in
    different rows — the draw, not the canonical, is what was scored).
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        self.canonicals: list[str] = []
        self.counts: list[int] = []
        self.desired: list[int] = []
        self.rocs: list[float] = []
        if frame.empty or "Canonical" not in frame.columns:
            return
        valid = frame[pd.to_numeric(frame.get("Valid"), errors="coerce").fillna(0) == 1].copy()
        valid["Canonical"] = valid["Canonical"].fillna("").astype(str)
        valid = valid[valid["Canonical"] != ""]
        if "Desired" in valid.columns:
            valid["Desired"] = pd.to_numeric(valid["Desired"], errors="coerce").fillna(0)
        rocs_col = _rocs_column(valid)
        if rocs_col is not None:
            valid["_rocs"] = pd.to_numeric(valid[rocs_col], errors="coerce")
        grouped = valid.groupby("Canonical", sort=True)
        self.canonicals = list(grouped.groups.keys())
        self.counts = [int(n) for n in grouped.size()]
        self.desired = [
            int(d)
            for d in (
                grouped["Desired"].max() if "Desired" in valid.columns else grouped.size() * 0
            )
        ]
        if rocs_col is not None:
            self.rocs = [
                float(v) if v is not None and math.isfinite(float(v)) else math.nan
                for v in grouped["_rocs"].max()
            ]
        else:
            self.rocs = [math.nan] * len(self.canonicals)

    def __len__(self) -> int:
        return len(self.canonicals)

    @cached_property
    def fingerprints(self) -> list[Any]:
        """Cached Morgan fingerprints of the unique canonicals, in the same order."""
        fps = []
        for canonical in self.canonicals:
            mol = Chem.MolFromSmiles(canonical)
            fps.append(morgan_fp(mol) if mol is not None else None)
        return fps


def _entropy_shannon(weights: list[int] | np.ndarray) -> float | None:
    """exp(H) of a distribution given by counts: its effective number of outcomes."""
    counts = np.asarray(weights, dtype=float)
    positive = counts[counts > 0]
    if positive.size < 1:
        return None
    shares = positive / positive.sum()
    return float(np.exp(-(shares * np.log(shares)).sum()))


def _scaffold_counts(canonicals: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for canonical in canonicals:
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:  # pragma: no cover - RDKit refuses some valences
            continue
        if scaffold:
            counts[scaffold] += 1
    return counts


def _sidechain_mol(mol: Chem.Mol, scaffold: Chem.Mol) -> Chem.Mol | None:
    """The substituents left when the Murcko scaffold's atoms are cut away.

    ``RWMol.RemoveAtom`` leaves ``RingInfo`` uninitialised, so the fragment is handed to
    :func:`Chem.FastFindRings` before it can be fingerprinted. Molecules that *are* their
    scaffold (benzene, no substituents) have no side chain and are skipped.
    """
    if scaffold is None or not scaffold.GetNumAtoms():
        return None
    match = mol.GetSubstructMatch(scaffold)
    if len(match) < scaffold.GetNumAtoms():
        return None
    editable = Chem.RWMol(mol)
    for index in sorted(match, reverse=True):
        editable.RemoveAtom(index)
    side = editable.GetMol()
    if not side.GetNumAtoms():
        return None
    Chem.FastFindRings(side)
    return side


def _hierarchical_fingerprints(canonicals: list[str]) -> tuple[list[Any], list[Any]]:
    """Morgan fingerprints of each molecule's Murcko scaffold and of its side chains."""
    scaffold_fps: list[Any] = []
    sidechain_fps: list[Any] = []
    for canonical in canonicals:
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        except Exception:  # pragma: no cover - RDKit refuses some valences
            continue
        try:
            if scaffold is not None and scaffold.GetNumAtoms():
                scaffold_fps.append(morgan_fp(scaffold))
            side = _sidechain_mol(mol, scaffold)
            if side is not None:
                sidechain_fps.append(morgan_fp(side))
        except Exception:  # pragma: no cover - an uninitialised RingInfo must not kill the run
            continue
    return scaffold_fps, sidechain_fps


def _mean_pairwise_diversity(fps: list[Any]) -> float | None:
    """1 − mean pairwise Tanimoto over the given fingerprints, or None below two."""
    usable = [fp for fp in fps if fp is not None]
    if len(usable) < 2:
        return None
    total, pairs = 0.0, 0
    for i in range(len(usable) - 1):
        sims = DataStructs.BulkTanimotoSimilarity(usable[i], usable[i + 1 :])
        total += float(np.sum(sims))
        pairs += len(sims)
    return round(1.0 - total / pairs, 4) if pairs else None


def _pairwise_profile(fps: list[Any]) -> dict[str, Any]:
    """Internal diversity and nearest-neighbour statistics over one arm's fingerprints.

    Computed row by row so the full similarity matrix is never materialised: one pass
    keeps the running mean, the global minimum (the arm's widest pair), and every
    molecule's closest neighbour.
    """
    usable = [fp for fp in fps if fp is not None]
    n = len(usable)
    if n < 2:
        return dict(_EMPTY_PAIRWISE)
    nearest = np.zeros(n)
    total, pairs = 0.0, 0
    minimum = 1.0
    for i in range(n - 1):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(usable[i], usable[i + 1 :]))
        total += float(sims.sum())
        pairs += sims.size
        nearest[i] = max(nearest[i], float(sims.max()))
        np.maximum(nearest[i + 1 :], sims, out=nearest[i + 1 :])
        minimum = min(minimum, float(sims.min()))
    if pairs == 0:
        return dict(_EMPTY_PAIRWISE)
    return {
        "internal_diversity": round(1.0 - total / pairs, 4),
        "nn_sim_p50": round(float(np.percentile(nearest, 50)), 4),
        "nn_sim_p90": round(float(np.percentile(nearest, 90)), 4),
        "nn_sim_max": round(float(nearest.max()), 4),
        "near_dup_rate": round(float((nearest >= NEAR_DUP_SIM).mean()), 4),
        "min_sim": round(minimum, 4),
    }


def _cross_profile(stop_fps: list[Any], prior_fps: list[Any]) -> dict[str, Any]:
    """Each stop-arm molecule's closest prior molecule: echo of, or distance from, home."""
    usable_stop = [fp for fp in stop_fps if fp is not None]
    usable_prior = [fp for fp in prior_fps if fp is not None]
    if not usable_stop or not usable_prior:
        return dict(_EMPTY_CROSS)
    closest = np.asarray(
        [max(DataStructs.BulkTanimotoSimilarity(fp, usable_prior)) for fp in usable_stop]
    )
    return {
        "prior_sim_p50": round(float(np.percentile(closest, 50)), 4),
        "prior_echo_rate": round(float((closest >= PRIOR_ECHO_SIM).mean()), 4),
        "novelty_rate": round(float((closest < NOVEL_SIM).mean()), 4),
    }


def _thumb_coordinates(stop: ArmUniques, prior: ArmUniques) -> dict[str, Any] | None:
    """2-D PCA of stop and prior unique molecules, fitted on both, subsampled for the atlas.

    Fitting on the union keeps both clouds on shared axes, and pairing ``(fp, desired)``
    before filtering out unparseable entries preserves strict label alignment.
    """
    stop_pairs = [
        (fp, flag)
        for fp, flag in zip(stop.fingerprints, stop.desired, strict=True)
        if fp is not None
    ]
    prior_pairs = [
        (fp, flag)
        for fp, flag in zip(prior.fingerprints, prior.desired, strict=True)
        if fp is not None
    ]
    fps = [fp for fp, _ in stop_pairs] + [fp for fp, _ in prior_pairs]
    n_stop = len(stop_pairs)
    if len(fps) < 3:
        return None
    matrix = np.zeros((len(fps), FINGERPRINT_BITS), dtype=np.float32)
    for row, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, matrix[row])
    centered = matrix - matrix.mean(axis=0)
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    projections = centered @ right[:2].T
    explained = singular[:2] ** 2 / max((singular**2).sum(), 1e-12)

    def subsample(points: np.ndarray, desired: list[int], budget: int) -> dict[str, Any]:
        step = max(1, len(points) // budget)
        picked = points[::step]
        flags = desired[::step]
        return {
            "x": [round(float(x), 2) for x in picked[:, 0]],
            "y": [round(float(y), 2) for y in picked[:, 1]],
            "desired": [int(d) for d in flags],
        }

    return {
        "explained": [round(float(v), 4) for v in explained],
        "stop": subsample(projections[:n_stop], [d for _, d in stop_pairs], THUMB_POINTS),
        "prior": subsample(projections[n_stop:], [d for _, d in prior_pairs], THUMB_POINTS),
    }


def _circles_for_arm(
    uniques: ArmUniques, sim_threshold: float = CIRCLES_SIM
) -> tuple[int, int]:
    """Compute unweighted ``(circles_all, circles_desired)`` ordered by ROCS then desired."""
    n = len(uniques)
    if n == 0:
        return 0, 0
    order = sorted(
        range(n),
        key=lambda i: (
            -uniques.rocs[i] if math.isfinite(uniques.rocs[i]) else math.inf,
            -uniques.desired[i],
            uniques.canonicals[i],
        ),
    )
    fps = uniques.fingerprints
    circles_all = len(sphere_exclusion_clusters([fps[i] for i in order], sim_threshold=sim_threshold))
    desired_order = [i for i in order if uniques.desired[i] == 1]
    circles_desired = len(
        sphere_exclusion_clusters([fps[i] for i in desired_order], sim_threshold=sim_threshold)
    )
    return circles_all, circles_desired


def _calibrated_circles_for_arm(
    uniques: ArmUniques,
    *,
    unfolded_sim: float = UNFOLDED_CIRCLES_SIM,
    scaffold_sim: float = SCAFFOLD_CIRCLES_SIM,
    n_shuffles: int = CIRCLES_N_SHUFFLES,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 20-shuffle unfolded #Circles@0.30 and Murcko #Scaffold-Circles@0.40."""
    n = len(uniques)
    if n == 0:
        return {
            "circles_unfolded_all": 0.0,
            "circles_unfolded_all_sd": 0.0,
            "circles_unfolded_desired": 0.0,
            "circles_unfolded_desired_sd": 0.0,
            "scaffold_circles_all": 0.0,
            "scaffold_circles_all_sd": 0.0,
            "scaffold_circles_desired": 0.0,
            "scaffold_circles_desired_sd": 0.0,
        }

    all_keys: list[set[int]] = []
    des_keys: list[set[int]] = []
    all_scafs: list[str] = []
    des_scafs: list[str] = []
    for can, des_flag in zip(uniques.canonicals, uniques.desired, strict=True):
        mol = Chem.MolFromSmiles(can)
        if mol is None:
            continue
        keys = sparse_morgan_keys(mol)
        try:
            bm = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ""
        except Exception:
            bm = ""
        all_keys.append(keys)
        all_scafs.append(bm)
        if des_flag == 1:
            des_keys.append(keys)
            des_scafs.append(bm)

    u_all = sparse_sphere_exclusion(
        all_keys, sim_threshold=unfolded_sim, n_shuffles=n_shuffles, seed=seed
    )
    u_des = sparse_sphere_exclusion(
        des_keys, sim_threshold=unfolded_sim, n_shuffles=n_shuffles, seed=seed
    )
    s_all = scaffold_circles_unfolded(
        scaffolds=all_scafs, sim_threshold=scaffold_sim, n_shuffles=n_shuffles, seed=seed
    )
    s_des = scaffold_circles_unfolded(
        scaffolds=des_scafs, sim_threshold=scaffold_sim, n_shuffles=n_shuffles, seed=seed
    )
    return {
        "circles_unfolded_all": u_all["mean"],
        "circles_unfolded_all_sd": u_all["sd"],
        "circles_unfolded_desired": u_des["mean"],
        "circles_unfolded_desired_sd": u_des["sd"],
        "scaffold_circles_all": s_all["mean"],
        "scaffold_circles_all_sd": s_all["sd"],
        "scaffold_circles_desired": s_des["mean"],
        "scaffold_circles_desired_sd": s_des["sd"],
    }


def arm_profile(uniques: ArmUniques) -> dict[str, Any]:
    """Compute all per-arm diversity statistics over ``uniques``."""
    effective = _entropy_shannon(uniques.counts)
    effective_molecules = round(effective, 1) if effective is not None else None
    scaffolds = _scaffold_counts(uniques.canonicals)
    effective_scaffolds = (
        round(_entropy_shannon(list(scaffolds.values())), 1) if scaffolds else None
    )
    scaffold_fps, sidechain_fps = _hierarchical_fingerprints(uniques.canonicals)
    circles_all, circles_desired = _circles_for_arm(uniques)
    calibrated = _calibrated_circles_for_arm(uniques)
    total_draws = float(sum(uniques.counts))
    desired = float(sum(1 for flag in uniques.desired if flag == 1))
    desired_ratio = desired / total_draws if total_draws else 0.0
    profile: dict[str, Any] = {
        "n_unique": len(uniques),
        "effective_molecules": effective_molecules,
        "scaffolds": len(scaffolds),
        "effective_scaffolds": effective_scaffolds,
        "circles_all": circles_all,
        "circles_desired": circles_desired,
        **calibrated,
        "scaffold_entropy_ratio": (
            round(effective_scaffolds / max(effective_molecules, 1.0), 4)
            if effective_scaffolds is not None and effective_molecules is not None
            else None
        ),
        "scaffold_internal_diversity": _mean_pairwise_diversity(scaffold_fps),
        "sidechain_internal_diversity": _mean_pairwise_diversity(sidechain_fps),
        "effective_desired_yield": (
            round(desired_ratio * effective_scaffolds / max(total_draws, 1.0), 4)
            if effective_scaffolds is not None
            else None
        ),
    }
    profile.update(_pairwise_profile(uniques.fingerprints))
    return profile


def profile_run(run: Path) -> dict[str, Any] | None:
    """Compute the full diversity profile of one run, or ``None`` if no readable prior arm."""
    prior_frame = _read_table(run / PRIOR_ARM)
    stop_path = run / STOP_ARM
    stop_frame = _read_table(stop_path) if stop_path.is_file() else pd.DataFrame()
    if prior_frame.empty:
        return None

    prior = ArmUniques(prior_frame)
    stop = ArmUniques(stop_frame)
    profile: dict[str, Any] = {
        "version": DIVERSITY_VERSION,
        "arms": {"prior": arm_profile(prior)},
    }
    if len(stop):
        profile["arms"]["stop"] = arm_profile(stop)
        profile["cross"] = _cross_profile(stop.fingerprints, prior.fingerprints)
        profile["thumb"] = _thumb_coordinates(stop, prior)
    return profile


def _sources(run: Path) -> dict[str, list[int]]:
    """The arm tables a profile depends on, as ``[size, mtime]`` pairs; ``-1`` marks absence."""
    sources = {}
    for name in (PRIOR_ARM, STOP_ARM):
        path = run / name
        stat = path.stat() if path.is_file() else None
        sources[name] = [stat.st_size, int(stat.st_mtime)] if stat else [-1, -1]
    return sources


def load_profile(run: Path) -> dict[str, Any] | None:
    """Return the run's cached profile if fresh, else ``None`` (single disk read)."""
    cache = run / "cache_stats" / "diversity.json"
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("version") != DIVERSITY_VERSION or (data.get("sources") or {}) != _sources(run):
        return None
    return data


def ensure_profile(run: Path, *, force: bool = False) -> dict[str, Any] | None:
    """Return a fresh v5 diversity profile for ``run``, upgrading fresh v3/v4 caches in-place."""
    if not force:
        fresh = load_profile(run)
        if fresh is not None:
            return fresh
        cache = run / "cache_stats" / "diversity.json"
        sources = _sources(run)
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        old_ver = data.get("version") if isinstance(data, dict) else None
        if (
            isinstance(data, dict)
            and old_ver in (3, 4)
            and (data.get("sources") or {}) == sources
            and isinstance(data.get("arms"), dict)
            and "prior" in data["arms"]
        ):
            for arm_name, filename in (("prior", PRIOR_ARM), ("stop", STOP_ARM)):
                arm_dict = data["arms"].get(arm_name)
                arm_path = run / filename
                if isinstance(arm_dict, dict) and arm_path.is_file():
                    uniques = ArmUniques(_read_table(arm_path))
                    if old_ver == 3 or "circles_all" not in arm_dict:
                        c_all, c_des = _circles_for_arm(uniques)
                        arm_dict["circles_all"] = c_all
                        arm_dict["circles_desired"] = c_des
                    arm_dict.update(_calibrated_circles_for_arm(uniques))
            data["version"] = DIVERSITY_VERSION
            atomic_write_text(cache, json.dumps(data))
            return data

    profile = profile_run(run)
    if profile is None:
        return None
    profile["sources"] = _sources(run)
    atomic_write_text(run / "cache_stats" / "diversity.json", json.dumps(profile))
    return profile


def profile_is_fresh(run: Path) -> bool:
    """Return ``True`` when the cached profile exists and every source table is unchanged."""
    return load_profile(run) is not None


def _worker(run: Path, force: bool = False) -> tuple[str, str, float]:
    """Compute and cache one run's profile; returns ``(name, status, seconds)``."""
    started = time.monotonic()
    try:
        profile = ensure_profile(run, force=force)
        if profile is None:
            return run.name, "no readable prior arm", 0.0
        return run.name, "ok", time.monotonic() - started
    except Exception as error:  # keep the batch alive; report and move on
        return run.name, f"failed: {error!r}", time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "_david" / "output")
    parser.add_argument(
        "--run",
        action="append",
        type=Path,
        default=None,
        help="profile only these specific run director(y/ies) instead of scanning --root",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="recompute fresh profiles too")
    parser.add_argument("--limit", type=int, default=None, help="profile at most N runs")
    parser.add_argument(
        "--include-archive",
        action="store_true",
        help="include archived legacy/MMFF94s runs under output/archive/",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    RDLogger.DisableLog("rdApp.*")

    if args.run:
        runs = []
        for raw_path in args.run:
            resolved = raw_path.resolve()
            if (resolved / PRIOR_ARM).is_file():
                runs.append(resolved)
            else:
                logger.warning("skipping %s: missing %s", resolved, PRIOR_ARM)
    else:
        runs = [
            run
            for run in iter_run_dirs(args.root, include_archive=args.include_archive)
            if (run / PRIOR_ARM).is_file()
        ]
    todo = [run for run in runs if args.force or not profile_is_fresh(run)]
    if args.limit is not None:
        todo = todo[: args.limit]
    logger.info(
        "%d runs, %d to profile (%d fresh skipped)", len(runs), len(todo), len(runs) - len(todo)
    )

    statuses: list[tuple[str, str, float]] = []
    if len(todo) == 1:
        result = _worker(todo[0], args.force)
        statuses.append(result)
        logger.info("[1/1] %s: %s (%.0fs)", *result)
    elif todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, run, args.force): run for run in todo}
            for i, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                statuses.append(result)
                logger.info("[%d/%d] %s: %s (%.0fs)", i, len(todo), *result)
    failed = [s for s in statuses if s[1].startswith("failed")]
    logger.info(
        "done: %d ok, %d failed, %.0fs total compute",
        len(statuses) - len(failed),
        len(failed),
        sum(s[2] for s in statuses),
    )
    for name, status, _ in failed:
        logger.error("%s: %s", name, status)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
