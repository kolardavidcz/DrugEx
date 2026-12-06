"""RL telemetry: stage wall-clock timers, pure-agent diversity, FAIR training logs, and stop-arm filters.

Self-contained inside ``_david.code.rl`` (pure RDKit + stdlib + NumPy/Pandas; never imports
``_david.code.analysis`` so the acyclic package-layer boundary stays intact).
"""

from __future__ import annotations

import dataclasses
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
_SPARSE_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)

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
    relax_read_s: float = 0.0
    relax_workers_s: float = 0.0
    relax_write_s: float = 0.0
    sdf_read_s: float = 0.0
    rocs_workers_s: float = 0.0
    rocs_overhead_s: float = 0.0
    embed_cpu_s: float = 0.0
    relax_cpu_s: float = 0.0
    rocs_cpu_s: float = 0.0
    n_unique: int = 0
    n_confs: int = 0
    rocs_timeouts: int = 0
    embed_offset: int = 0
    relax_offset: int = 0
    rocs_offset: int = 0


@dataclasses.dataclass
class ScorerTimings:
    """Mutually exclusive wall-clock buckets, worker CPU sums, and tail samples for 3D scoring."""

    embed_workers_s: float = 0.0
    embed_merge_s: float = 0.0
    relax_read_s: float = 0.0
    relax_workers_s: float = 0.0
    relax_write_s: float = 0.0
    sdf_read_s: float = 0.0
    rocs_workers_s: float = 0.0
    rocs_overhead_s: float = 0.0
    embed_cpu_s: float = 0.0
    relax_cpu_s: float = 0.0
    rocs_cpu_s: float = 0.0
    n_unique: int = 0
    n_confs: int = 0
    rocs_timeouts: int = 0
    n_workers: int = 1
    embed_shard_times: list[float] = dataclasses.field(default_factory=list, repr=False)
    relax_conf_maxes: list[float] = dataclasses.field(default_factory=list, repr=False)
    rocs_mol_times: list[float] = dataclasses.field(default_factory=list, repr=False)

    @property
    def embed_s(self) -> float:
        return self.embed_workers_s + self.embed_merge_s

    @property
    def relax_s(self) -> float:
        return self.relax_read_s + self.relax_workers_s + self.relax_write_s

    @property
    def rocs_s(self) -> float:
        return self.rocs_workers_s

    @property
    def total_wall_s(self) -> float:
        return (
            self.embed_workers_s
            + self.embed_merge_s
            + self.relax_read_s
            + self.relax_workers_s
            + self.relax_write_s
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
    def relax_conf_max_s(self) -> float:
        return max(self.relax_conf_maxes) if self.relax_conf_maxes else 0.0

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
            relax_read_s=self.relax_read_s,
            relax_workers_s=self.relax_workers_s,
            relax_write_s=self.relax_write_s,
            sdf_read_s=self.sdf_read_s,
            rocs_workers_s=self.rocs_workers_s,
            rocs_overhead_s=self.rocs_overhead_s,
            embed_cpu_s=self.embed_cpu_s,
            relax_cpu_s=self.relax_cpu_s,
            rocs_cpu_s=self.rocs_cpu_s,
            n_unique=self.n_unique,
            n_confs=self.n_confs,
            rocs_timeouts=self.rocs_timeouts,
            embed_offset=len(self.embed_shard_times),
            relax_offset=len(self.relax_conf_maxes),
            rocs_offset=len(self.rocs_mol_times),
        )

    def delta(self, before: ScorerSnapshot | ScorerTimings) -> ScorerTimings:
        """Return the increment elapsed since ``before``."""
        e_off = before.embed_offset if isinstance(before, ScorerSnapshot) else len(before.embed_shard_times)
        r_off = before.relax_offset if isinstance(before, ScorerSnapshot) else len(before.relax_conf_maxes)
        o_off = before.rocs_offset if isinstance(before, ScorerSnapshot) else len(before.rocs_mol_times)
        return ScorerTimings(
            embed_workers_s=max(0.0, self.embed_workers_s - before.embed_workers_s),
            embed_merge_s=max(0.0, self.embed_merge_s - before.embed_merge_s),
            relax_read_s=max(0.0, self.relax_read_s - before.relax_read_s),
            relax_workers_s=max(0.0, self.relax_workers_s - before.relax_workers_s),
            relax_write_s=max(0.0, self.relax_write_s - before.relax_write_s),
            sdf_read_s=max(0.0, self.sdf_read_s - before.sdf_read_s),
            rocs_workers_s=max(0.0, self.rocs_workers_s - before.rocs_workers_s),
            rocs_overhead_s=max(0.0, self.rocs_overhead_s - before.rocs_overhead_s),
            embed_cpu_s=max(0.0, self.embed_cpu_s - before.embed_cpu_s),
            relax_cpu_s=max(0.0, self.relax_cpu_s - before.relax_cpu_s),
            rocs_cpu_s=max(0.0, self.rocs_cpu_s - before.rocs_cpu_s),
            n_unique=max(0, self.n_unique - before.n_unique),
            n_confs=max(0, self.n_confs - before.n_confs),
            rocs_timeouts=max(0, self.rocs_timeouts - before.rocs_timeouts),
            n_workers=self.n_workers,
            embed_shard_times=list(self.embed_shard_times[e_off:]),
            relax_conf_maxes=list(self.relax_conf_maxes[r_off:]),
            rocs_mol_times=list(self.rocs_mol_times[o_off:]),
        )

    def clear_samples(self) -> None:
        """Clear per-window tail sample lists so memory stays O(1) across epochs."""
        self.embed_shard_times.clear()
        self.relax_conf_maxes.clear()
        self.rocs_mol_times.clear()

    def as_dict(self) -> dict[str, float | int]:
        return {
            "embed_workers_s": round(self.embed_workers_s, 3),
            "embed_merge_s": round(self.embed_merge_s, 3),
            "embed_s": round(self.embed_s, 3),
            "relax_read_s": round(self.relax_read_s, 3),
            "relax_workers_s": round(self.relax_workers_s, 3),
            "relax_write_s": round(self.relax_write_s, 3),
            "relax_s": round(self.relax_s, 3),
            "sdf_read_s": round(self.sdf_read_s, 3),
            "rocs_workers_s": round(self.rocs_workers_s, 3),
            "rocs_overhead_s": round(self.rocs_overhead_s, 3),
            "rocs_s": round(self.rocs_s, 3),
            "total_wall_s": round(self.total_wall_s, 3),
            "embed_cpu_s": round(self.embed_cpu_s, 3),
            "relax_cpu_s": round(self.relax_cpu_s, 3),
            "rocs_cpu_s": round(self.rocs_cpu_s, 3),
            "embed_eff_cores": self.eff_cores(self.embed_cpu_s, self.embed_workers_s),
            "relax_eff_cores": self.eff_cores(self.relax_cpu_s, self.relax_workers_s),
            "rocs_eff_cores": self.eff_cores(self.rocs_cpu_s, self.rocs_workers_s),
            "embed_shard_max_s": round(self.embed_shard_max_s, 3),
            "embed_shard_min_s": round(self.embed_shard_min_s, 3),
            "relax_conf_max_s": round(self.relax_conf_max_s, 3),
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


def _sphere_exclusion_count(fps: Sequence[Any], *, sim_threshold: float) -> int:
    """Greedy sphere-exclusion (#Circles) centroid count at ``Tanimoto < sim_threshold``."""
    centroids: list[Any] = []
    for fp in fps:
        if fp is None:
            continue
        if not centroids:
            centroids.append(fp)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, centroids)
        if not sims or max(sims) < sim_threshold:
            centroids.append(fp)
    return len(centroids)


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
    smiles: Sequence[str], *, sim_threshold: float = 0.35
) -> dict[str, float | int]:
    """Compute pure-agent ``SEDiv@1k`` (distance ``0.65``) and ``#Substructures@1k`` (no 3D ROCS).

    ``agent_sediv_1k`` divides greedy sphere-exclusion clusters (ECFP4 2048-bit, Tanimoto
    similarity cutoff ``sim_threshold = 0.35``, i.e. distance ``0.65`` per Thomas et al. 2024)
    by ``len(smiles)`` so duplication or invalidity never inflates the score during collapse.
    ``agent_substructures_1k`` counts unique unfolded Morgan radius-2 keys (Özçelik & Grisoni 2025).
    """
    n_total = len(smiles)
    if n_total == 0:
        return {
            "agent_valid_1k": 0.0,
            "agent_unique_1k": 0.0,
            "agent_sediv_1k": 0.0,
            "agent_substructures_1k": 0,
        }

    n_valid = 0
    seen: set[str] = set()
    fps: list[Any] = []
    substruct_keys: set[int] = set()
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
        substruct_keys.update(
            _SPARSE_MORGAN_GEN.GetSparseCountFingerprint(mol).GetNonzeroElements().keys()
        )

    n_circles = _sphere_exclusion_count(fps, sim_threshold=sim_threshold)
    return {
        "agent_valid_1k": round(n_valid / n_total, 4),
        "agent_unique_1k": round(len(seen) / n_total, 4),
        "agent_sediv_1k": round(n_circles / n_total, 4),
        "agent_substructures_1k": len(substruct_keys),
    }


def final_arm_diagnostics(
    table: pd.DataFrame,
    *,
    rocs_column: str | None = None,
    circles_sim_60: float = 0.40,
    circles_sim_65: float = 0.35,
    sediv_k: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast end-of-run ``#Circles``, ``SEDiv@1k``, ``#Substructures``, and Gate-0 MedChem audit.

    Runs in seconds on a 5,000-molecule stop arm; orders unique valid molecules by descending
    3D ROCS score before greedy sphere exclusion and computes Gate-0 clean ``#Circles``
    filter-first so PAINS/BRENK/floppy centers cannot shadow clean chemical series.
    """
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
            (col for col in valid.columns if "TanimotoCombo" in col or col == "ROCS"),
            None,
        )
    valid["_desired"] = (
        pd.to_numeric(valid["Desired"], errors="coerce").fillna(0).astype(int)
        if "Desired" in valid.columns
        else 0
    )
    if rocs_column and rocs_column in valid.columns:
        valid["_rocs"] = pd.to_numeric(valid[rocs_column], errors="coerce").fillna(-math.inf)
    else:
        valid["_rocs"] = 0.0

    grouped = (
        valid.groupby("Canonical", sort=False)
        .agg(desired=("_desired", "max"), rocs=("_rocs", "max"))
        .reset_index()
        .sort_values(by=["rocs", "desired", "Canonical"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    catalogs = _medchem_catalogs()
    all_fps: list[Any] = []
    clean_desired_fps: list[Any] = []
    substruct_keys: set[int] = set()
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
        substruct_keys.update(
            _SPARSE_MORGAN_GEN.GetSparseCountFingerprint(mol).GetNonzeroElements().keys()
        )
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
            if not (hit_ab or hit_brenk or hit_floppy):
                clean_desired_fps.append(fp)

    n_unique = len(all_fps)
    denom = n_unique or 1
    if n_unique > sediv_k:
        rng = np.random.default_rng(seed)
        sample_idx = sorted(int(i) for i in rng.choice(n_unique, size=sediv_k, replace=False))
        sediv_sample = [all_fps[i] for i in sample_idx]
    else:
        sediv_sample = all_fps
    sediv_val = (
        round(_sphere_exclusion_count(sediv_sample, sim_threshold=circles_sim_65) / len(sediv_sample), 4)
        if sediv_sample
        else 0.0
    )

    return {
        "n_unique_valid": n_unique,
        "n_unique_desired": n_desired,
        "circles_all_d60": _sphere_exclusion_count(all_fps, sim_threshold=circles_sim_60),
        "circles_all_d65": _sphere_exclusion_count(all_fps, sim_threshold=circles_sim_65),
        "sediv_1k_d65": sediv_val,
        "substructures_all": len(substruct_keys),
        "pains_a_pct": round(100.0 * n_pains_a / denom, 2),
        "pains_b_pct": round(100.0 * n_pains_b / denom, 2),
        "pains_ab_pct": round(100.0 * n_pains_ab / denom, 2),
        "brenk_pct": round(100.0 * n_brenk / denom, 2),
        "floppy_gt3_pct": round(100.0 * n_floppy / denom, 2),
        "clean_desired_unique": len(clean_desired_fps),
        "clean_desired_circles_d60": _sphere_exclusion_count(
            clean_desired_fps, sim_threshold=circles_sim_60
        ),
        "clean_desired_circles_d65": _sphere_exclusion_count(
            clean_desired_fps, sim_threshold=circles_sim_65
        ),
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
