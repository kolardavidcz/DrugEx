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
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

_MORGAN_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
#: Default ECFP4 Tanimoto similarity threshold for Taylor-Butina clustering (distance <= 0.60).
#: [AUDIT FLAG 2026-12-25] [USED] cheminformatics convention on folded 2048-bit ECFP4
#: (Butina 1999 introduced the algorithm, not 0.40 on 2048-bit Morgan fingerprints).
BUTINA_SIM_DEFAULT = 0.40


def butina_from_neighbors(
    neighbors: list[list[int]], valid_pos: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    """Run density-ranked Taylor-Butina (``reordering=True``) from precomputed neighbor lists.

    Each ``neighbors[i]`` must contain ``i`` plus all local indices ``j`` within the distance
    threshold (sorted in ascending order). Returned tuples hold the corresponding positions from
    ``valid_pos`` (bit-identical to ``rdkit.ML.Cluster.Butina.ClusterData(..., reordering=True)``).
    """
    n = len(valid_pos)
    if n == 0:
        return ()
    if n == 1:
        return ((int(valid_pos[0]),),)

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
        clusters.append(tuple(int(valid_pos[m]) for m in members_local))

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
            clusters.append((int(valid_pos[idx]),))
    return tuple(clusters)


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

    return butina_from_neighbors(neighbors, valid_pos)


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
    seed: int = 42,
) -> dict[str, Any]:
    """Fast end-of-run Taylor-Butina molecule and Murcko-scaffold diversity logged to ``manifest.json``."""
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

    grouped = (
        valid.groupby("Canonical", sort=False)
        .agg(desired=("_desired", "max"), rocs=("_rocs", "max"))
        .reset_index()
        .sort_values(by=["rocs", "desired", "Canonical"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    all_fps: list[Any] = []
    desired_fps: list[Any] = []
    desired_scaf_fps: list[Any] = []
    seen_all_murcko: set[str] = set()
    seen_all_csk: set[str] = set()
    seen_desired_scaffolds: set[str] = set()
    seen_desired_csk: set[str] = set()
    csk_by_murcko: dict[str, str] = {}

    for row in grouped.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.Canonical))
        if mol is None:
            continue
        fp = _MORGAN_FP_GEN.GetFingerprint(mol)
        all_fps.append(fp)
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_smi = ""
        csk_smi = ""
        if scaf is not None and scaf.GetNumAtoms() > 0:
            scaf_smi = Chem.MolToSmiles(scaf)
            if scaf_smi:
                seen_all_murcko.add(scaf_smi)
                if scaf_smi in csk_by_murcko:
                    csk_smi = csk_by_murcko[scaf_smi]
                else:
                    try:
                        csk_smi = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf))
                    except Exception:
                        csk_smi = ""
                    csk_by_murcko[scaf_smi] = csk_smi
                if csk_smi:
                    seen_all_csk.add(csk_smi)
        if int(row.desired) == 1:
            desired_fps.append(fp)
            if scaf_smi and scaf_smi not in seen_desired_scaffolds:
                seen_desired_scaffolds.add(scaf_smi)
                desired_scaf_fps.append(_MORGAN_FP_GEN.GetFingerprint(scaf))
            if csk_smi:
                seen_desired_csk.add(csk_smi)

    n_unique = len(all_fps)
    n_desired = len(desired_fps)
    denom = n_unique or 1
    all_butina = butina_summary(all_fps, sim_threshold=butina_sim)
    des_butina = butina_summary(desired_fps, sim_threshold=butina_sim)
    scaf_butina = butina_summary(desired_scaf_fps, sim_threshold=butina_sim)

    return {
        "n_unique_valid": n_unique,
        "n_unique_desired": n_desired,
        "n_unique_scaffolds": len(seen_all_murcko),
        "n_unique_csk": len(seen_all_csk),
        "n_unique_desired_scaffolds": len(desired_scaf_fps),
        "n_unique_desired_csk": len(seen_desired_csk),
        "sed_murcko": round(len(seen_all_murcko) / denom, 4),
        "sed_csk": round(len(seen_all_csk) / denom, 4),
        "sed_murcko_desired": round(len(desired_scaf_fps) / n_desired, 4) if n_desired else 0.0,
        "sed_csk_desired": round(len(seen_desired_csk) / n_desired, 4) if n_desired else 0.0,
        "butina_sim": float(butina_sim),
        "butina_clusters_all": int(all_butina["n_clusters"]),
        "butina_series_all": int(all_butina["n_series"]),
        "butina_ratio_all": round(int(all_butina["n_clusters"]) / denom, 4),
        "butina_singleton_frac_all": float(all_butina["singleton_frac"]),
        "butina_top1_share_all": float(all_butina["top1_share"]),
        "butina_clusters_desired": int(des_butina["n_clusters"]),
        "butina_series_desired": int(des_butina["n_series"]),
        "butina_top1_share_desired": float(des_butina["top1_share"]),
        "scaffold_butina_clusters_desired": int(scaf_butina["n_clusters"]),
        "scaffold_butina_series_desired": int(scaf_butina["n_series"]),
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
