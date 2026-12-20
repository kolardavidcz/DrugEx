"""Sparse Taylor-Butina clustering, pure-agent diversity, stop-arm diagnostics, and epoch TSV I/O.

Self-contained inside ``_david.code.rl`` (pure RDKit + stdlib + NumPy/Pandas; never imports
``_david.code.analysis`` so the acyclic package-layer boundary stays intact).
"""

from __future__ import annotations

import heapq
import math
import os
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import FilterCatalog, rdFingerprintGenerator

_MORGAN_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
#: Default ECFP4 Tanimoto similarity threshold for Taylor-Butina clustering (distance <= 0.60).
BUTINA_SIM_DEFAULT = 0.40


def butina_clusters(
    fps: Sequence[Any], *, sim_threshold: float = BUTINA_SIM_DEFAULT
) -> tuple[tuple[int, ...], ...]:
    """Exact sparse Taylor-Butina clustering (Butina 1999, ``reordering=True``) on Tanimoto distance.

    Produces clusters bit-identical to ``rdkit.ML.Cluster.Butina.ClusterData(dists, n, 1 - sim_threshold,
    isDistData=True, reordering=True)`` while storing only neighbor pairs with ``1 - Tanimoto <= dist_thresh``
    and maintaining dynamic degrees with a lazy max-heap (``O(E log N)`` instead of ``O(K * N log N)``).
    Indices in returned tuples correspond to positions in the input ``fps`` sequence (``None`` entries skipped).
    """
    valid_pos = [idx for idx, fp in enumerate(fps) if fp is not None]
    n = len(valid_pos)
    if n == 0:
        return ()
    if n == 1:
        return ((valid_pos[0],),)

    valid_fps = [fps[i] for i in valid_pos]
    dist_thresh = 1.0 - float(sim_threshold)
    neighbors: list[list[int]] = [[i] for i in range(n)]
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[i], valid_fps[:i])
        nbr_i = neighbors[i]
        for j, sim in enumerate(sims):
            if 1.0 - sim <= dist_thresh:
                neighbors[j].append(i)
                nbr_i.append(j)
        nbr_i.sort()

    deg = [len(nbrs) for nbrs in neighbors]
    heap: list[tuple[int, int]] = [(-deg[i], -i) for i in range(n) if deg[i] > 1]
    heapq.heapify(heap)
    seen = [False] * n
    clusters: list[tuple[int, ...]] = []

    while heap:
        neg_d, neg_idx = heapq.heappop(heap)
        idx = -neg_idx
        if seen[idx]:
            continue
        cur_d = deg[idx]
        if cur_d <= 1:
            continue
        if -neg_d != cur_d:
            heapq.heappush(heap, (-cur_d, neg_idx))
            continue

        members_local = [idx]
        seen[idx] = True
        for nbr in neighbors[idx]:
            if not seen[nbr]:
                members_local.append(nbr)
                seen[nbr] = True
        clusters.append(tuple(valid_pos[m] for m in members_local))

        affected: set[int] = set()
        for m in members_local:
            for nbr in neighbors[m]:
                if not seen[nbr]:
                    deg[nbr] -= 1
                    affected.add(nbr)
        for pt in affected:
            if deg[pt] > 1:
                heapq.heappush(heap, (-deg[pt], -pt))

    for idx in range(n - 1, -1, -1):
        if not seen[idx]:
            clusters.append((valid_pos[idx],))
    return tuple(clusters)


def butina_summary(
    fps: Sequence[Any], *, sim_threshold: float = BUTINA_SIM_DEFAULT
) -> dict[str, Any]:
    """Summarize Taylor-Butina cluster count, populated series (size >= 2), singletons, and top-cluster share."""
    n_valid = sum(1 for fp in fps if fp is not None)
    if n_valid == 0:
        return {
            "n_clusters": 0,
            "n_series": 0,
            "n_singletons": 0,
            "singleton_frac": 0.0,
            "top1_share": 0.0,
            "top5_share": 0.0,
            "top5_sizes": [],
        }
    clusters = butina_clusters(fps, sim_threshold=sim_threshold)
    n_cl = len(clusters)
    sizes = [len(c) for c in clusters]
    n_single = sum(1 for s in sizes if s == 1)
    n_series = n_cl - n_single
    return {
        "n_clusters": n_cl,
        "n_series": n_series,
        "n_singletons": n_single,
        "singleton_frac": round(n_single / n_cl, 4) if n_cl else 0.0,
        "top1_share": round(sizes[0] / n_valid, 4) if sizes else 0.0,
        "top5_share": round(sum(sizes[:5]) / n_valid, 4) if sizes else 0.0,
        "top5_sizes": sizes[:5],
    }


@lru_cache(maxsize=1)
def _medchem_catalogs() -> dict[str, FilterCatalog.FilterCatalog]:
    """Lazily build split RDKit ``PAINS_A``, ``PAINS_B``, and ``BRENK`` filter catalogs."""
    enums = FilterCatalog.FilterCatalogParams.FilterCatalogs
    specs = {
        "pains_a": enums.PAINS_A,
        "pains_b": enums.PAINS_B,
        "brenk": enums.BRENK,
    }
    catalogs: dict[str, FilterCatalog.FilterCatalog] = {}
    for name, cat_enum in specs.items():
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(cat_enum)
        catalogs[name] = FilterCatalog.FilterCatalog(params)
    return catalogs


def pure_agent_diversity(
    smiles: Sequence[str], *, sim_threshold: float = BUTINA_SIM_DEFAULT
) -> dict[str, float | int]:
    """Compute pure-agent Taylor-Butina diversity on per-epoch probe draws (no 3D ROCS).

    Clusters unique valid molecules with density-ranked Taylor-Butina (ECFP4 2048-bit,
    Tanimoto similarity cutoff ``sim_threshold = 0.40``, i.e. distance ``<= 0.60``).
    ``agent_butina_ratio_1k`` divides cluster count by ``len(smiles)`` so duplication or
    invalidity never inflates diversity during mode collapse.
    """
    n_total = len(smiles)
    if n_total == 0:
        return {
            "agent_valid_1k": 0.0,
            "agent_unique_1k": 0.0,
            "agent_butina_clusters_1k": 0,
            "agent_butina_ratio_1k": 0.0,
            "agent_butina_series_1k": 0,
            "agent_butina_top1_share_1k": 0.0,
        }

    n_valid = 0
    seen: set[str] = set()
    fps: list[Any] = []
    for smi in smiles:
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) > 1:
            continue
        n_valid += 1
        canonical = Chem.MolToSmiles(mol)
        if canonical in seen:
            continue
        seen.add(canonical)
        fps.append(_MORGAN_FP_GEN.GetFingerprint(mol))

    summary = butina_summary(fps, sim_threshold=sim_threshold)
    return {
        "agent_valid_1k": round(n_valid / n_total, 4),
        "agent_unique_1k": round(len(seen) / n_total, 4),
        "agent_butina_clusters_1k": int(summary["n_clusters"]),
        "agent_butina_ratio_1k": round(int(summary["n_clusters"]) / n_total, 4),
        "agent_butina_series_1k": int(summary["n_series"]),
        "agent_butina_top1_share_1k": float(summary["top1_share"]),
    }


def final_arm_diagnostics(
    table: pd.DataFrame,
    *,
    rocs_column: str | None = None,
    butina_sim: float = BUTINA_SIM_DEFAULT,
    qed_gate: float = 0.50,
    sa_gate: float = 3.74,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast end-of-run Taylor-Butina diversity and MedChem summary logged to ``manifest.json``."""
    _ = seed
    started = time.perf_counter()
    if table.empty or "Valid" not in table.columns:
        return {"n_unique_valid": 0, "elapsed_s": 0.0}

    valid = table[pd.to_numeric(table["Valid"], errors="coerce").fillna(0) == 1].copy()
    if valid.empty:
        return {"n_unique_valid": 0, "elapsed_s": round(time.perf_counter() - started, 3)}

    if "Canonical" not in valid.columns:
        valid["Canonical"] = [
            Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(str(s))) is not None else ""
            for s in valid.get("SMILES", pd.Series(dtype=str)).fillna("")
        ]
    valid["Canonical"] = valid["Canonical"].fillna("").astype(str)
    valid = valid[valid["Canonical"] != ""]
    if valid.empty:
        return {"n_unique_valid": 0, "elapsed_s": round(time.perf_counter() - started, 3)}

    if rocs_column is None:
        rocs_column = next(
            (
                col
                for col in valid.columns
                if "TanimotoCombo" in col or "TverskyCombo" in col or col == "ROCS"
            ),
            None,
        )
    valid["_desired"] = (
        pd.to_numeric(valid["Desired"], errors="coerce").fillna(0).astype(int)
        if "Desired" in valid.columns
        else 0
    )
    valid["_rocs"] = (
        pd.to_numeric(valid[rocs_column], errors="coerce").fillna(-math.inf)
        if rocs_column and rocs_column in valid.columns
        else 0.0
    )
    qed_col = "QED_raw" if "QED_raw" in valid.columns else ("QED" if "QED" in valid.columns else None)
    valid["_qed"] = (
        pd.to_numeric(valid[qed_col], errors="coerce").fillna(math.nan)
        if qed_col is not None
        else math.nan
    )
    valid["_sa_raw"] = (
        pd.to_numeric(valid["SA_raw"], errors="coerce").fillna(math.nan)
        if "SA_raw" in valid.columns
        else math.nan
    )

    grouped = (
        valid.groupby("Canonical", sort=False)
        .agg(
            desired=("_desired", "max"),
            rocs=("_rocs", "max"),
            qed=("_qed", "max"),
            sa_raw=("_sa_raw", "min"),
        )
        .reset_index()
        .sort_values(by=["rocs", "desired", "Canonical"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    catalogs = _medchem_catalogs()
    all_fps: list[Any] = []
    clean_desired_fps: list[Any] = []
    n_desired = 0
    n_pains_a = 0
    n_pains_b = 0
    n_pains_ab = 0
    n_brenk = 0

    for row in grouped.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.Canonical))
        if mol is None:
            continue
        fp = _MORGAN_FP_GEN.GetFingerprint(mol)
        all_fps.append(fp)
        hit_a = bool(catalogs["pains_a"].HasMatch(mol))
        hit_b = bool(catalogs["pains_b"].HasMatch(mol))
        hit_ab = hit_a or hit_b
        hit_brenk = bool(catalogs["brenk"].HasMatch(mol))
        n_pains_a += int(hit_a)
        n_pains_b += int(hit_b)
        n_pains_ab += int(hit_ab)
        n_brenk += int(hit_brenk)
        if int(row.desired) == 1:
            n_desired += 1
            qed_ok = math.isnan(float(row.qed)) or float(row.qed) >= qed_gate
            sa_ok = math.isnan(float(row.sa_raw)) or float(row.sa_raw) <= sa_gate
            if qed_ok and sa_ok and not (hit_ab or hit_brenk):
                clean_desired_fps.append(fp)

    n_unique = len(all_fps)
    denom = n_unique or 1
    all_butina = butina_summary(all_fps, sim_threshold=butina_sim)
    clean_butina = butina_summary(clean_desired_fps, sim_threshold=butina_sim)

    return {
        "n_unique_valid": n_unique,
        "n_unique_desired": n_desired,
        "butina_sim": float(butina_sim),
        "butina_clusters_all": int(all_butina["n_clusters"]),
        "butina_series_all": int(all_butina["n_series"]),
        "butina_ratio_all": round(int(all_butina["n_clusters"]) / denom, 4),
        "butina_singleton_frac_all": float(all_butina["singleton_frac"]),
        "butina_top1_share_all": float(all_butina["top1_share"]),
        "pains_a_pct": round(100.0 * n_pains_a / denom, 2),
        "pains_b_pct": round(100.0 * n_pains_b / denom, 2),
        "pains_ab_pct": round(100.0 * n_pains_ab / denom, 2),
        "brenk_pct": round(100.0 * n_brenk / denom, 2),
        "clean_desired_unique": len(clean_desired_fps),
        "clean_desired_butina_clusters": int(clean_butina["n_clusters"]),
        "clean_desired_butina_series": int(clean_butina["n_series"]),
        "clean_desired_butina_top1_share": float(clean_butina["top1_share"]),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


class EpochTableWriter:
    """Append-safe, line-flushed TSV writer for per-epoch FAIR training logs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._header_written = path.is_file() and path.stat().st_size > 0

    def append_frame(self, frame: pd.DataFrame) -> None:
        """Append ``frame`` to disk and flush immediately so interrupted runs keep prior epochs."""
        if frame.empty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self._header_written else "w"
        with self.path.open(mode, encoding="utf-8", newline="") as handle:
            frame.to_csv(
                handle,
                sep="\t",
                index=False,
                header=not self._header_written,
                na_rep="NA",
            )
            handle.flush()
            os.fsync(handle.fileno())
        self._header_written = True
