"""Per-run chemical-diversity profiling with a per-run cache.

    python -m _david.code.analysis.diversity [--workers N] [--force] [--limit N]

Reads each run's stop arm (``final_desired_ratio_at_stop.tsv``) and prior arm (``prior.tsv``)
and computes the thesis diversity repertoire using standard RDKit, SciPy, and scikit-learn:

- **Taylor-Butina clusters** (Butina 1999, ``reordering=True``) on folded ECFP4 (Tc >= 0.40),
  unfolded ECFP4 (Tc >= 0.30), and Bemis-Murcko scaffolds alone (Tc >= 0.40);
- **effective molecules & scaffolds** — ``exp(H)`` via :func:`scipy.stats.entropy`;
- **2-D exact-Tanimoto t-SNE thumbnail** (:class:`sklearn.manifold.TSNE` with
  :class:`sklearn.decomposition.PCA` fallback below 10 molecules) of stop, prior, and the true
  reference ligand on one shared ECFP4 Tanimoto distance space.

Profiles are cached at ``<run>/cache_stats/diversity.json`` keyed by arm file size and mtime.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.SimDivFilters import rdSimDivPickers
from scipy.stats import entropy as shannon_entropy
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from _david.code.analysis._helpers import iter_run_dirs, morgan_fp
from _david.code.analysis._helpers import read_table as _read_table
from _david.code.analysis.metrics import (
    BUTINA_SCAFFOLD_SIM,
    BUTINA_SIM_DEFAULT,
    BUTINA_UNFOLDED_SIM,
    butina_clusters_sparse_keys,
    butina_summary,
    scaffold_butina_clusters,
    sparse_morgan_keys,
)
from _david.code.rl.config import EGCG, PROJECT_ROOT
from _david.code.rl.infra.provenance import atomic_write_text

logger = logging.getLogger(__name__)

#: Bump when the profile schema changes so stale caches upgrade cleanly.
DIVERSITY_VERSION = 9

#: Morgan fingerprint bit width and thumbnail point budget per arm.
FINGERPRINT_BITS = 2048
THUMB_POINTS = 400

STOP_ARM = "final_desired_ratio_at_stop.tsv"
PRIOR_ARM = "prior.tsv"

_RETIRED_ARM_KEYS = (
    "internal_diversity",
    "scaffold_internal_diversity",
    "sidechain_internal_diversity",
    "effective_desired_yield",
    "nn_sim_p50",
    "nn_sim_p90",
    "nn_sim_max",
    "near_dup_rate",
    "min_sim",
)


def _rocs_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if "TanimotoCombo" in column or "TverskyCombo" in column or column == "ROCS":
            return column
    return None


class ArmUniques:
    """One arm's unique valid molecules, with cached RDKit Mol objects and ECFP4 fingerprints."""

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
    def mols(self) -> list[Chem.Mol | None]:
        """Cached RDKit molecules parsed once per unique canonical SMILES."""
        return [Chem.MolFromSmiles(canonical) if canonical else None for canonical in self.canonicals]

    @cached_property
    def fingerprints(self) -> list[Any]:
        """Cached Morgan fingerprints of the unique canonicals, in the same order."""
        return [morgan_fp(mol) if mol is not None else None for mol in self.mols]


def _entropy_shannon(weights: list[int] | np.ndarray) -> float | None:
    """``exp(H)`` of a count distribution via :func:`scipy.stats.entropy`."""
    counts = np.asarray(weights, dtype=float)
    positive = counts[counts > 0]
    if positive.size < 1:
        return None
    return float(math.exp(float(shannon_entropy(positive))))


def _scaffold_counts(
    canonicals: list[str],
    mols: list[Chem.Mol | None] | None = None,
    weights: list[int] | None = None,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    parsed = mols if mols is not None else [Chem.MolFromSmiles(c) for c in canonicals]
    mol_weights = weights if weights is not None else [1] * len(parsed)
    for mol, weight in zip(parsed, mol_weights, strict=True):
        if mol is None or weight <= 0:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:  # pragma: no cover - RDKit refuses some valences
            continue
        if scaffold:
            counts[scaffold] += int(weight)
    return counts


def _diverse_subsample(
    pairs: list[tuple[Any, int]], limit: int = THUMB_POINTS, *, seed: int = 42
) -> list[tuple[Any, int]]:
    """Select up to ``limit`` chemically diverse molecules via RDKit MaxMinPicker."""
    if len(pairs) <= limit:
        return pairs
    fps = [fp for fp, _ in pairs]
    picked = list(rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(fps, len(fps), limit, seed=seed))
    return [pairs[i] for i in picked]


def _thumb_coordinates(
    stop: Any,
    prior: Any,
    *,
    reference_smiles: str = EGCG,
) -> dict[str, Any] | None:
    """2-D exact-Tanimoto PCA-initialized t-SNE (Kobak & Berens 2019; Orlov et al. 2024).

    Samples up to ``THUMB_POINTS`` diverse molecules per arm via RDKit ``MaxMinPicker`` plus
    ``reference_smiles``, and embeds their shared ECFP4 Tanimoto distance matrix via PCA-initialized
    :class:`sklearn.manifold.TSNE` (falling back to :class:`sklearn.decomposition.PCA` when
    ``n < 10`` or ``init="random"`` if PCA initialization is degenerate).
    """
    stop_pairs = [
        (fp, int(flag))
        for fp, flag in zip(stop.fingerprints, stop.desired, strict=True)
        if fp is not None
    ]
    prior_pairs = [
        (fp, int(flag))
        for fp, flag in zip(prior.fingerprints, prior.desired, strict=True)
        if fp is not None
    ]
    if len(stop_pairs) + len(prior_pairs) < 3:
        return None

    sub_stop = _diverse_subsample(stop_pairs, THUMB_POINTS, seed=42)
    sub_prior = _diverse_subsample(prior_pairs, THUMB_POINTS, seed=42)

    ref_mol = Chem.MolFromSmiles(reference_smiles) if reference_smiles else None
    ref_fp = morgan_fp(ref_mol) if ref_mol is not None else None

    fps = [fp for fp, _ in sub_stop] + [fp for fp, _ in sub_prior]
    n_stop = len(sub_stop)
    n_prior = len(sub_prior)
    if ref_fp is not None:
        fps.append(ref_fp)
    n_all = len(fps)

    def _pack(coords: np.ndarray, flags: list[int]) -> dict[str, Any]:
        return {
            "x": [round(float(x), 2) for x in coords[:, 0]],
            "y": [round(float(y), 2) for y in coords[:, 1]],
            "desired": [int(d) for d in flags],
        }

    matrix = np.zeros((n_all, FINGERPRINT_BITS), dtype=np.float32)
    for row, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, matrix[row])

    if n_all >= 10:
        dist = np.zeros((n_all, n_all), dtype=np.float32)
        for i in range(n_all - 1):
            sims = np.asarray(
                DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]), dtype=np.float32
            )
            d_row = np.clip(1.0 - sims, 0.0, 1.0)
            dist[i, i + 1 :] = d_row
            dist[i + 1 :, i] = d_row
        perp = float(min(30, max(5, (n_all - 1) // 3)))
        init_opt: Any = "random"
        try:
            pca_xy = PCA(n_components=2, random_state=42).fit_transform(matrix).astype(np.float32)
            std0 = float(np.std(pca_xy[:, 0]))
            if math.isfinite(std0) and std0 > 1e-12 and np.all(np.isfinite(pca_xy)):
                init_opt = (pca_xy / std0 * 1e-4).astype(np.float32)
        except Exception:
            init_opt = "random"
        coords = TSNE(
            n_components=2,
            metric="precomputed",
            init=init_opt,
            learning_rate="auto",
            perplexity=perp,
            random_state=42,
        ).fit_transform(dist)
        ref_pt = (
            {"x": round(float(coords[-1, 0]), 2), "y": round(float(coords[-1, 1]), 2)}
            if ref_fp is not None
            else None
        )
        return {
            "method": "t-SNE (ECFP4 Tanimoto)",
            "perplexity": int(perp),
            "explained": None,
            "ref": ref_pt,
            "stop": _pack(coords[:n_stop], [d for _, d in sub_stop]),
            "prior": _pack(coords[n_stop : n_stop + n_prior], [d for _, d in sub_prior]),
        }

    pca = PCA(n_components=2)
    pca.fit(matrix[: n_stop + n_prior])
    projections = pca.transform(matrix)
    ref_pt = (
        {"x": round(float(projections[-1, 0]), 2), "y": round(float(projections[-1, 1]), 2)}
        if ref_fp is not None
        else None
    )
    return {
        "method": "PCA (ECFP4)",
        "explained": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "ref": ref_pt,
        "stop": _pack(projections[:n_stop], [d for _, d in sub_stop]),
        "prior": _pack(projections[n_stop : n_stop + n_prior], [d for _, d in sub_prior]),
    }


def _csk_from_murcko(bm_smi: str, cache: dict[str, str]) -> str:
    """Convert an RDKit MURCKO SMILES to its generic Cyclic Skeleton (CSK) SMILES with memoization."""
    if not bm_smi:
        return ""
    cached = cache.get(bm_smi)
    if cached is not None:
        return cached
    try:
        bm_mol = Chem.MolFromSmiles(bm_smi)
        csk = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(bm_mol)) if bm_mol is not None else ""
    except Exception:
        csk = ""
    cache[bm_smi] = csk
    return csk


def matched_sample_sed(
    scaffolds: Sequence[str],
    *,
    target_n: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute sample-size-matched ``MURCKO`` / ``CSK`` ``SED`` at fixed ``|OS| = target_n``.

    Addresses Fil et al. (2026 [C] [BENCHMARKED OUTCOME]): raw ``SED`` decreases non-linearly
    with output sample size ``|OS|``, so cross-era comparisons (e.g., archived ``n_final=5,000``
    vs active ``n_final=10,000``) must compare ``SED`` at an identical subsample size.
    Returns ``None`` ratios when ``len(scaffolds) < target_n``.
    """
    n_avail = len(scaffolds)
    if target_n < 1 or n_avail < target_n:
        return {
            "target_n": int(target_n),
            "n_available": int(n_avail),
            "sed_murcko_matched": None,
            "sed_csk_matched": None,
        }
    if n_avail == target_n:
        sample = list(scaffolds)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_avail, size=target_n, replace=False)
        sample = [scaffolds[int(i)] for i in idx]
    csk_cache: dict[str, str] = {}
    uniq_mur = {s for s in sample if s}
    uniq_csk = {c for s in uniq_mur if (c := _csk_from_murcko(s, csk_cache))}
    return {
        "target_n": int(target_n),
        "n_available": int(n_avail),
        "sed_murcko_matched": round(len(uniq_mur) / target_n, 4),
        "sed_csk_matched": round(len(uniq_csk) / target_n, 4),
    }


def _scaffold_sed_for_arm(
    uniques: ArmUniques,
    *,
    all_scafs: list[str] | None = None,
    des_scafs: list[str] | None = None,
) -> dict[str, Any]:
    """Compute MURCKO + generic CSK counts and Fil et al. (2026 [C]) Eq. 2 SED diversity ratios.

    Records ``sed_n_valid`` and ``sed_n_desired`` alongside raw ``SED`` so callers never compare
    ``SED`` blindly across unequal sample sizes (use :func:`matched_sample_sed` for cross-era runs).
    """
    n_unique = len(uniques)
    if n_unique == 0:
        return {
            "scaffolds_desired": 0,
            "csk_all": 0,
            "csk_desired": 0,
            "sed_n_valid": 0,
            "sed_n_desired": 0,
            "sed_murcko": 0.0,
            "sed_csk": 0.0,
            "sed_murcko_desired": 0.0,
            "sed_csk_desired": 0.0,
        }
    if all_scafs is None or des_scafs is None:
        all_scafs = []
        des_scafs = []
        for mol, des_flag in zip(uniques.mols, uniques.desired, strict=True):
            if mol is None:
                continue
            try:
                bm = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ""
            except Exception:
                bm = ""
            all_scafs.append(bm)
            if des_flag == 1:
                des_scafs.append(bm)

    n_valid = len(all_scafs)
    n_des = len(des_scafs)
    csk_cache: dict[str, str] = {}
    uniq_mur_all = {s for s in all_scafs if s}
    uniq_mur_des = {s for s in des_scafs if s}
    uniq_csk_all = {c for s in uniq_mur_all if (c := _csk_from_murcko(s, csk_cache))}
    uniq_csk_des = {c for s in uniq_mur_des if (c := _csk_from_murcko(s, csk_cache))}
    return {
        "scaffolds_desired": len(uniq_mur_des),
        "csk_all": len(uniq_csk_all),
        "csk_desired": len(uniq_csk_des),
        "sed_n_valid": n_valid,
        "sed_n_desired": n_des,
        "sed_murcko": round(len(uniq_mur_all) / n_valid, 4) if n_valid else 0.0,
        "sed_csk": round(len(uniq_csk_all) / n_valid, 4) if n_valid else 0.0,
        "sed_murcko_desired": round(len(uniq_mur_des) / n_des, 4) if n_des else 0.0,
        "sed_csk_desired": round(len(uniq_csk_des) / n_des, 4) if n_des else 0.0,
    }


def _butina_for_arm(
    uniques: ArmUniques,
    *,
    sim_threshold: float = BUTINA_SIM_DEFAULT,
    unfolded_sim: float = BUTINA_UNFOLDED_SIM,
    scaffold_sim: float = BUTINA_SCAFFOLD_SIM,
) -> dict[str, Any]:
    """Compute deterministic Taylor-Butina counts plus MURCKO/CSK SED scaffold diversity."""
    if len(uniques) == 0:
        return {
            "butina_all": 0,
            "butina_series_all": 0,
            "butina_top1_share_all": 0.0,
            "butina_desired": 0,
            "butina_series_desired": 0,
            "butina_top1_share_desired": 0.0,
            "butina_unfolded_all": 0,
            "butina_unfolded_desired": 0,
            "scaffold_butina_all": 0,
            "scaffold_butina_desired": 0,
            **_scaffold_sed_for_arm(uniques),
        }

    b_all = butina_summary(uniques.fingerprints, sim_threshold=sim_threshold)
    des_fps = [fp for fp, d in zip(uniques.fingerprints, uniques.desired, strict=True) if d == 1]
    b_des = butina_summary(des_fps, sim_threshold=sim_threshold)

    all_keys: list[set[int]] = []
    des_keys: list[set[int]] = []
    all_scafs: list[str] = []
    des_scafs: list[str] = []
    for mol, des_flag in zip(uniques.mols, uniques.desired, strict=True):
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

    u_all = butina_clusters_sparse_keys(all_keys, sim_threshold=unfolded_sim)
    u_des = butina_clusters_sparse_keys(des_keys, sim_threshold=unfolded_sim)
    s_all = scaffold_butina_clusters(scaffolds=all_scafs, sim_threshold=scaffold_sim)
    s_des = scaffold_butina_clusters(scaffolds=des_scafs, sim_threshold=scaffold_sim)
    sed = _scaffold_sed_for_arm(uniques, all_scafs=all_scafs, des_scafs=des_scafs)
    return {
        "butina_all": int(b_all["n_clusters"]),
        "butina_series_all": int(b_all["n_series"]),
        "butina_top1_share_all": float(b_all["top1_share"]),
        "butina_desired": int(b_des["n_clusters"]),
        "butina_series_desired": int(b_des["n_series"]),
        "butina_top1_share_desired": float(b_des["top1_share"]),
        "butina_unfolded_all": int(u_all["n_clusters"]),
        "butina_unfolded_desired": int(u_des["n_clusters"]),
        "scaffold_butina_all": int(s_all["n_clusters"]),
        "scaffold_butina_desired": int(s_des["n_clusters"]),
        **sed,
    }


def arm_profile(uniques: ArmUniques) -> dict[str, Any]:
    """Compute per-arm Taylor-Butina and effective scaffold diversity statistics."""
    effective = _entropy_shannon(uniques.counts)
    effective_molecules = round(effective, 1) if effective is not None else None
    scaffolds = _scaffold_counts(uniques.canonicals, mols=uniques.mols, weights=uniques.counts)
    effective_scaffolds = (
        round(_entropy_shannon(list(scaffolds.values())), 1) if scaffolds else None
    )
    butina_stats = _butina_for_arm(uniques)
    return {
        "n_unique": len(uniques),
        "effective_molecules": effective_molecules,
        "scaffolds": len(scaffolds),
        "effective_scaffolds": effective_scaffolds,
        **butina_stats,
        "scaffold_entropy_ratio": (
            round(effective_scaffolds / max(effective_molecules, 1.0), 4)
            if effective_scaffolds is not None and effective_molecules is not None
            else None
        ),
    }


def _reference_smiles(run: Path) -> str:
    """Resolve ``run``'s reference SMILES from ``config.json``, defaulting to ``EGCG``."""
    cfg_path = run / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if (
                isinstance(cfg, dict)
                and isinstance(cfg.get("reference_smiles"), str)
                and cfg["reference_smiles"]
            ):
                return cfg["reference_smiles"]
        except (OSError, json.JSONDecodeError):
            pass
    return EGCG


def profile_run(run: Path) -> dict[str, Any] | None:
    """Compute the full diversity profile of one run, or ``None`` if no readable prior arm."""
    prior_frame = _read_table(run / PRIOR_ARM)
    stop_path = run / STOP_ARM
    stop_frame = _read_table(stop_path) if stop_path.is_file() else pd.DataFrame()
    if prior_frame.empty:
        return None

    ref_smiles = _reference_smiles(run)
    prior = ArmUniques(prior_frame)
    stop = ArmUniques(stop_frame)
    profile: dict[str, Any] = {
        "version": DIVERSITY_VERSION,
        "arms": {"prior": arm_profile(prior)},
    }
    if len(stop):
        profile["arms"]["stop"] = arm_profile(stop)
        profile["thumb"] = _thumb_coordinates(stop, prior, reference_smiles=ref_smiles)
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
    """Return a fresh v9 diversity profile for ``run``, upgrading fresh v3-v8 caches in-place."""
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
            and old_ver in (3, 4, 5, 6, 7, 8)
            and (data.get("sources") or {}) == sources
            and isinstance(data.get("arms"), dict)
            and "prior" in data["arms"]
        ):
            data.pop("cross", None)
            prior = ArmUniques(_read_table(run / PRIOR_ARM))
            stop_path = run / STOP_ARM
            stop = ArmUniques(_read_table(stop_path)) if stop_path.is_file() else ArmUniques(pd.DataFrame())
            for arm_name, arm_u in (("prior", prior), ("stop", stop)):
                arm_dict = data["arms"].get(arm_name)
                if not isinstance(arm_dict, dict):
                    continue
                for retired in _RETIRED_ARM_KEYS:
                    arm_dict.pop(retired, None)
                for legacy_key in [k for k in list(arm_dict) if "circles" in k]:
                    arm_dict.pop(legacy_key, None)
                if old_ver < 6 and len(arm_u):
                    arm_dict.update(_butina_for_arm(arm_u))
                elif old_ver < 9:
                    arm_dict.update(_scaffold_sed_for_arm(arm_u))
            if old_ver < 7 and len(stop):
                data["thumb"] = _thumb_coordinates(
                    stop, prior, reference_smiles=_reference_smiles(run)
                )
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
                logger.warning(f"skipping {resolved}: missing {PRIOR_ARM}")
    else:
        runs = [
            run
            for run in iter_run_dirs(args.root, include_archive=args.include_archive)
            if (run / PRIOR_ARM).is_file()
        ]
    todo = [run for run in runs if args.force or not profile_is_fresh(run)]
    if args.limit is not None:
        todo = todo[: args.limit]
    logger.info(f"{len(runs)} runs, {len(todo)} to profile ({len(runs) - len(todo)} fresh skipped)")

    statuses: list[tuple[str, str, float]] = []
    if len(todo) == 1:
        result = _worker(todo[0], args.force)
        statuses.append(result)
        name, status, secs = result
        logger.info(f"[1/1] {name}: {status} ({secs:.0f}s)")
    elif todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, run, args.force): run for run in todo}
            for i, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                statuses.append(result)
                name, status, secs = result
                logger.info(f"[{i}/{len(todo)}] {name}: {status} ({secs:.0f}s)")
    failed = [s for s in statuses if s[1].startswith("failed")]
    logger.info(f"done: {len(statuses) - len(failed)} ok, {len(failed)} failed, {sum(s[2] for s in statuses):.0f}s total compute")
    for name, status, _ in failed:
        logger.error(f"{name}: {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
