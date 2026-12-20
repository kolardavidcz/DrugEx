"""Archived per-epoch micro-timing profiler for DrugEx RL runs.

Archived on 2026-12-21 from ``_david/code/rl/telemetry.py`` and ``_david/code/rl/run.py``.
Reason: 19-bucket per-epoch micro-timing (``rl_timing.tsv``) required monkey-patching six
upstream ``SequenceExplorer`` / ``DrugExEnvironment`` / ``SequenceRNN`` methods and added ~550
lines of complexity to the core RL runner once MetaCentrum worker scaling was already benchmarked.
Coarse per-stage wall-clock timings (``model_load_s``, ``env_prepare_s``, ``train_total_s``,
``final_score_s``, ``elapsed_seconds``) remain in ``manifest.json["timing"]``, and FAIR raw
training-batch logging (``rl_train_smiles.tsv``) remains in ``_david/code/rl/run.py``.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np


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
        e_off = (
            before.embed_offset
            if isinstance(before, ScorerSnapshot)
            else len(before.embed_shard_times)
        )
        o_off = (
            before.rocs_offset
            if isinstance(before, ScorerSnapshot)
            else len(before.rocs_mol_times)
        )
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


def elapsed_since(t0: float | None) -> float:
    """Wall-clock seconds elapsed since monotonic/perf timestamp ``t0``."""
    return (time.perf_counter() - t0) if t0 is not None else 0.0
