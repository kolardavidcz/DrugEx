"""RL telemetry: stage wall-clock timers, pure-agent diversity, FAIR training logs, and stop-arm filters.

Self-contained inside ``_david.code.rl`` (pure RDKit + stdlib + NumPy/Pandas; never imports
``_david.code.analysis`` so the acyclic package-layer boundary stays intact).
"""

from __future__ import annotations

import dataclasses
import heapq
import math
import os
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import FilterCatalog, rdFingerprintGenerator

_MORGAN_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
#: Default ECFP4 Tanimoto similarity threshold for Taylor-Butina clustering (distance <= 0.60).
BUTINA_SIM_DEFAULT = 0.40

# Exact RDKit CalcNumRotatableBonds(..., Strict) SMARTS: excludes rigid planar
# amide/ester/thioamide/amidine bonds and symmetric terminal CX3/t-Bu groups.
_ROTB_SMARTS = Chem.MolFromSmarts(
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])"
    "&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])&!$([CD3](=[N+])-!@[#7!D1])"
    "&!$([#7!D1]-!@[CD3]=[N+])]-!@"
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])]"
)


@dataclasses.dataclass(frozen=True)
class ScorerSnapshot:
    """Immutable cursor snapshot of cumulative :class:`ScorerTimings` and sample offsets."""

    embed_workers_s: float = 0.0
    embed_merge_s: float = 0.0
    sdf_read_s: float = 0.0
    rocs_workers_s: float = 0.0
    rocs_overhead_s: float = 0.0
    embed_cpu_s: float = 0.0
    rocs_cpu_s: float = 0.0
    n_unique: int = 0
    n_confs: int = 0
    rocs_timeouts: int = 0
    embed_offset: int = 0
    rocs_offset: int = 0


@dataclasses.dataclass
class ScorerTimings:
    """Mutually exclusive wall-clock buckets, worker CPU sums, and tail samples for 3D scoring."""

    embed_workers_s: float = 0.0
    embed_merge_s: float = 0.0
    sdf_read_s: float = 0.0
    rocs_workers_s: float = 0.0
    rocs_overhead_s: float = 0.0
    embed_cpu_s: float = 0.0
    rocs_cpu_s: float = 0.0
    n_unique: int = 0
    n_confs: int = 0
    rocs_timeouts: int = 0
    n_workers: int = 1
    embed_shard_times: list[float] = dataclasses.field(default_factory=list, repr=False)
    rocs_mol_times: list[float] = dataclasses.field(default_factory=list, repr=False)

    @property
    def embed_s(self) -> float:
        return self.embed_workers_s + self.embed_merge_s

    @property
    def rocs_s(self) -> float:
        return self.rocs_workers_s

    @property
    def total_wall_s(self) -> float:
        return (
            self.embed_workers_s
            + self.embed_merge_s
            + self.sdf_read_s
            + self.rocs_workers_s
            + self.rocs_overhead_s
        )

    @property
    def embed_shard_max_s(self) -> float:
        return max(self.embed_shard_times) if self.embed_shard_times else 0.0

    @property
    def embed_shard_min_s(self) -> float:
        return min(self.embed_shard_times) if self.embed_shard_times else 0.0

    @property
    def rocs_mol_max_s(self) -> float:
        return max(self.rocs_mol_times) if self.rocs_mol_times else 0.0

    @property
    def rocs_mol_p95_s(self) -> float:
        return float(np.percentile(self.rocs_mol_times, 95)) if self.rocs_mol_times else 0.0

    @property
    def rocs_mol_p50_s(self) -> float:
        return float(np.percentile(self.rocs_mol_times, 50)) if self.rocs_mol_times else 0.0

    @staticmethod
    def eff_cores(cpu_s: float, wall_s: float) -> float:
        return round(cpu_s / wall_s, 3) if wall_s > 1e-9 else 0.0

    def snapshot(self) -> ScorerSnapshot:
        """Return an immutable cursor snapshot of cumulative totals and sample offsets."""
        return ScorerSnapshot(
            embed_workers_s=self.embed_workers_s,
            embed_merge_s=self.embed_merge_s,
            sdf_read_s=self.sdf_read_s,
            rocs_workers_s=self.rocs_workers_s,
            rocs_overhead_s=self.rocs_overhead_s,
            embed_cpu_s=self.embed_cpu_s,
            rocs_cpu_s=self.rocs_cpu_s,
            n_unique=self.n_unique,
            n_confs=self.n_confs,
            rocs_timeouts=self.rocs_timeouts,
            embed_offset=len(self.embed_shard_times),
            rocs_offset=len(self.rocs_mol_times),
        )

    def delta(self, before: ScorerSnapshot | ScorerTimings) -> ScorerTimings:
        """Return the increment elapsed since ``before``."""
        e_off = before.embed_offset if isinstance(before, ScorerSnapshot) else len(before.embed_shard_times)
        o_off = before.rocs_offset if isinstance(before, ScorerSnapshot) else len(before.rocs_mol_times)
        return ScorerTimings(
            embed_workers_s=max(0.0, self.embed_workers_s - before.embed_workers_s),
            embed_merge_s=max(0.0, self.embed_merge_s - before.embed_merge_s),
            sdf_read_s=max(0.0, self.sdf_read_s - before.sdf_read_s),
            rocs_workers_s=max(0.0, self.rocs_workers_s - before.rocs_workers_s),
            rocs_overhead_s=max(0.0, self.rocs_overhead_s - before.rocs_overhead_s),
            embed_cpu_s=max(0.0, self.embed_cpu_s - before.embed_cpu_s),
            rocs_cpu_s=max(0.0, self.rocs_cpu_s - before.rocs_cpu_s),
            n_unique=max(0, self.n_unique - before.n_unique),
            n_confs=max(0, self.n_confs - before.n_confs),
            rocs_timeouts=max(0, self.rocs_timeouts - before.rocs_timeouts),
            n_workers=self.n_workers,
            embed_shard_times=list(self.embed_shard_times[e_off:]),
            rocs_mol_times=list(self.rocs_mol_times[o_off:]),
        )

    def clear_samples(self) -> None:
        """Clear per-window tail sample lists so memory stays O(1) across epochs."""
        self.embed_shard_times.clear()
        self.rocs_mol_times.clear()

    def as_dict(self) -> dict[str, float | int]:
        return {
            "embed_workers_s": round(self.embed_workers_s, 3),
            "embed_merge_s": round(self.embed_merge_s, 3),
            "embed_s": round(self.embed_s, 3),
            "sdf_read_s": round(self.sdf_read_s, 3),
            "rocs_workers_s": round(self.rocs_workers_s, 3),
            "rocs_overhead_s": round(self.rocs_overhead_s, 3),
            "rocs_s": round(self.rocs_s, 3),
            "total_wall_s": round(self.total_wall_s, 3),
            "embed_cpu_s": round(self.embed_cpu_s, 3),
            "rocs_cpu_s": round(self.rocs_cpu_s, 3),
            "embed_eff_cores": self.eff_cores(self.embed_cpu_s, self.embed_workers_s),
            "rocs_eff_cores": self.eff_cores(self.rocs_cpu_s, self.rocs_workers_s),
            "embed_shard_max_s": round(self.embed_shard_max_s, 3),
            "embed_shard_min_s": round(self.embed_shard_min_s, 3),
            "rocs_mol_max_s": round(self.rocs_mol_max_s, 3),
            "rocs_mol_p95_s": round(self.rocs_mol_p95_s, 3),
            "rocs_mol_p50_s": round(self.rocs_mol_p50_s, 3),
            "n_workers": int(self.n_workers),
            "n_unique": int(self.n_unique),
            "n_confs": int(self.n_confs),
            "rocs_timeouts": int(self.rocs_timeouts),
        }


def scorer_timings(env: Any) -> ScorerTimings | None:
    """Return the first scorer's :class:`ScorerTimings` accumulator on ``env``, if present."""
    for scorer in getattr(env, "scorers", ()):
        timings = getattr(scorer, "timings", None)
        if isinstance(timings, ScorerTimings):
            return timings
    return None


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
    # Match RDKit Butina.ClusterData neighbor order (ascending local index, self included).
    neighbors: list[list[int]] = [[i] for i in range(n)]
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[i], valid_fps[:i])
        nbr_i = neighbors[i]
        for j, sim in enumerate(sims):
            if 1.0 - sim <= dist_thresh:
                neighbors[j].append(i)
                nbr_i.append(j)
        # Keep ascending index order so cluster member lists match np.where(dist_matrix[i] <= distThresh).
        nbr_i.sort()

    # Exact degree tracking + lazy max-heap ordered by descending (unassigned_degree, local_idx).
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

        # Decrement unassigned neighbor count for every unassigned neighbor of every newly claimed point.
        affected: set[int] = set()
        for m in members_local:
            for nbr in neighbors[m]:
                if not seen[nbr]:
                    deg[nbr] -= 1
                    affected.add(nbr)
        for pt in affected:
            if deg[pt] > 1:
                heapq.heappush(heap, (-deg[pt], -pt))

    # Remaining singletons in descending original index order (matching Butina.ClusterData).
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


def _max_consecutive_rotatable_bonds(mol: Chem.Mol) -> int:
    """Longest simple path of adjacent strict rotatable bonds (MolScore floppy-chain guard)."""
    if mol is None or _ROTB_SMARTS is None:
        return 0
    matches = mol.GetSubstructMatches(_ROTB_SMARTS)
    if not matches:
        return 0
    adj: dict[int, list[int]] = {}
    for u, v in matches:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    best = 0
    visited: set[int] = set()

    def _dfs(node: int, length: int) -> None:
        nonlocal best
        if length > best:
            best = length
        for nxt in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                _dfs(nxt, length + 1)
                visited.remove(nxt)

    for start in adj:
        visited.add(start)
        _dfs(start, 0)
        visited.remove(start)
    return best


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
        if not isinstance(smi, str) or not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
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
    """Fast end-of-run Taylor-Butina diversity and Gate-1 Clean MedChem audit.

    Clusters unique valid molecules and Gate-1 Clean Desired molecules (``QED >= qed_gate`` when
    present, ``SA_raw <= sa_gate`` when present, ``not PAINS_A+B``, ``not BRENK``; floppy
    ``consec_rotb > 3`` is tracked diagnostically only) via sparse Taylor-Butina (Butina 1999).
    """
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
    valid["_qed"] = (
        pd.to_numeric(valid["QED"], errors="coerce").fillna(math.nan)
        if "QED" in valid.columns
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
    n_floppy = 0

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
        hit_floppy = _max_consecutive_rotatable_bonds(mol) > 3
        n_pains_a += int(hit_a)
        n_pains_b += int(hit_b)
        n_pains_ab += int(hit_ab)
        n_brenk += int(hit_brenk)
        n_floppy += int(hit_floppy)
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
        "floppy_gt3_pct": round(100.0 * n_floppy / denom, 2),
        "clean_desired_unique": len(clean_desired_fps),
        "clean_desired_butina_clusters": int(clean_butina["n_clusters"]),
        "clean_desired_butina_series": int(clean_butina["n_series"]),
        "clean_desired_butina_top1_share": float(clean_butina["top1_share"]),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


class EpochTableWriter:
    """Append-safe, line-flushed TSV writer for per-epoch FAIR training and timing logs."""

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

    def append_row(self, row: dict[str, Any]) -> None:
        """Append a single scalar dictionary row to disk."""
        self.append_frame(pd.DataFrame([row]))
