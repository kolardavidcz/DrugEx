"""Multiprocessing pool guards, float64 RDKit pickling, parallel embedding, and SDF I/O."""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

from rdkit import Chem

from _david.code.rl.config import Config
from drugex.training.scorers.conformer_generators import RDKitConformerGenerator
from drugex.training.scorers.parallel import capped_n_jobs, pool_context

logger = logging.getLogger(__name__)

_POOL_BROKEN = False
_T = TypeVar("_T")
_R = TypeVar("_R")

#: Unique molecules scored per ROCS chunk; keeps parent peak memory ~3 GB instead of ~32 GB.
SCORE_CHUNK = 500


def components(env: Any, smiles: list[str]) -> dict[str, list[float]]:
    """Return winning ``ShapeTanimoto``/``ColorTanimoto`` lists if any scorer records them."""
    for scorer in getattr(env, "scorers", ()):
        if hasattr(scorer, "component_frame"):
            return scorer.component_frame(smiles)
    return {}


def pool_can_run(worker_count: int, n_items: int, *, min_items: int) -> bool:
    """Whether spawning a multiprocessing pool is legal and worthwhile."""
    return (
        worker_count > 1
        and n_items >= min_items
        and not multiprocessing.current_process().daemon
        and not _POOL_BROKEN
    )


def _identity(value: _T) -> _T:
    return value


def check_pool(timeout: float = 30.0) -> str:
    """Verify worker-pool startup once before expensive stages; return the context status."""
    global _POOL_BROKEN
    _POOL_BROKEN = False
    context = pool_context()
    method = context.get_start_method()
    pool = None
    try:
        pool = context.Pool(2)
        pool.map_async(_identity, (1, 2)).get(timeout=timeout)
    except Exception as error:
        _POOL_BROKEN = True
        logger.error(
            "multiprocessing %r cannot start workers (%s: %s); run as `python -m _david.code.rl` "
            "or set DRUGEX_MP_CONTEXT=fork",
            method,
            type(error).__name__,
            error,
        )
        return f"{method} (broken: {type(error).__name__})"
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    logger.info("multiprocessing %r ready", method)
    return method


def serial_run_refusal(cfg: Config) -> str | None:
    """Explain why multi-core execution must refuse to run serially when the pool probe failed."""
    count = resolve_workers(cfg.n_jobs)
    if not _POOL_BROKEN or count <= 1:
        return None
    return (
        f"{count} cores requested but worker pool failed to start. Run as `python -m _david.code.rl`, "
        "set DRUGEX_MP_CONTEXT=fork, or pass --set n_jobs=1."
    )


def use_double_precision_pickling() -> None:
    """Ensure RDKit 3D conformers cross process boundaries as float64 rather than float32."""
    Chem.SetDefaultPickleProperties(
        Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
    )


def _allocated_cpus() -> int:
    for var in ("PBS_NUM_PPN", "NCPUS"):
        raw = os.getenv(var)
        if raw and raw.isdigit() and int(raw) > 0:
            return int(raw)
    return os.cpu_count() or 1


def resolve_workers(n_jobs: int) -> int:
    """Resolve an explicit or auto (``<= 0``) worker count against PBS allocation and env caps."""
    return int(capped_n_jobs(n_jobs if n_jobs > 0 else _allocated_cpus()))


def map_tasks(fn: Callable[[_T], _R], tasks: list[_T], n_jobs: int) -> list[_R]:
    """Map ``fn`` across a worker pool, failing fast if a healthy pool dies."""
    count = resolve_workers(n_jobs)
    if not pool_can_run(count, len(tasks), min_items=32):
        return [fn(task) for task in tasks]
    try:
        with pool_context().Pool(
            min(count, len(tasks)), initializer=use_double_precision_pickling
        ) as pool:
            return pool.map(fn, tasks, chunksize=max(1, len(tasks) // (count * 4)))
    except Exception as error:
        logger.error("worker pool failed (%s); aborting", error)
        raise RuntimeError(f"worker pool failed: {error}") from error


def read_sdf(path: Path) -> list[Chem.Mol]:
    """Read all valid hydrogens-retained molecules from ``path``."""
    return [mol for mol in Chem.SDMolSupplier(str(path), removeHs=False) if mol is not None]


def write_sdf(path: Path, records: Iterable[Chem.Mol]) -> int:
    """Write ``records`` to ``path``, retrying once without kekulization; return dropped count."""
    unwritable = 0
    writer = Chem.SDWriter(str(path))
    try:
        for mol in records:
            try:
                writer.write(mol)
            except Exception:
                try:
                    writer.SetKekulize(False)
                    writer.write(mol)
                except Exception as error:
                    unwritable += 1
                    logger.warning("conformer could not be written to SDF: %s", error)
                finally:
                    writer.SetKekulize(True)
    finally:
        writer.close()
    return unwritable


def _embed_shard(task: tuple[int, list[str], dict[str, Any], str]) -> tuple[int, str, float]:
    """Embed one SMILES shard in a worker process and return ``(offset, sdf_path, elapsed_s)``."""
    offset, smiles, kwargs, out_dir = task
    shard = Path(out_dir) / f"shard_{offset}"
    shard.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    produced = Path(
        RDKitConformerGenerator(**{**kwargs, "num_threads": 1}).genConformers(smiles, str(shard))
    )
    elapsed_s = time.perf_counter() - t0
    if not produced.is_file() or not produced.stat().st_size:
        return offset, "", elapsed_s
    return offset, str(produced), elapsed_s


def _rebase_mol_name(mol: Chem.Mol, offset: int) -> Chem.Mol:
    if offset and mol.HasProp("_Name"):
        head, _, isomer = mol.GetProp("_Name").partition("+")
        _, _, index = head.partition("_")
        if index.isdigit():
            mol.SetProp("_Name", f"mol_{offset + int(index)}" + (f"+{isomer}" if isomer else ""))
    return mol


def parallel_embed(
    smiles_list: list[str],
    out_dir: str | Path,
    *,
    n_jobs: int,
    native_kwargs: dict[str, Any],
    serial: Callable[[], str | Path],
    stats_out: dict[str, Any] | None = None,
) -> Path:
    """Shard ETKDGv3 embedding across workers and rebase molecule indices during parent merge."""
    count = resolve_workers(n_jobs)
    if not pool_can_run(count, sum(1 for s in smiles_list if s), min_items=8):
        t0 = time.perf_counter()
        out = Path(serial())
        dt = time.perf_counter() - t0
        if stats_out is not None:
            stats_out.update(
                {
                    "workers_s": dt,
                    "merge_s": 0.0,
                    "cpu_s": dt,
                    "shard_times": [dt],
                    "n_workers": 1,
                }
            )
        return out

    size = math.ceil(len(smiles_list) / count)
    shards = [
        (offset, smiles_list[offset : offset + size], native_kwargs, str(out_dir))
        for offset in range(0, len(smiles_list), size)
    ]
    t_pool = time.perf_counter()
    try:
        with pool_context().Pool(count) as pool:
            produced = pool.map(_embed_shard, shards)
    except Exception as error:
        logger.error("parallel embedding failed (%s); aborting", error)
        raise RuntimeError(f"parallel embedding failed: {error}") from error
    workers_s = time.perf_counter() - t_pool

    combined = Path(out_dir) / "conformers.sdf"
    t_merge = time.perf_counter()
    write_sdf(
        combined,
        (
            _rebase_mol_name(mol, offset)
            for offset, path, _ in produced
            if path
            for mol in read_sdf(Path(path))
        ),
    )
    merge_s = time.perf_counter() - t_merge
    shard_times = [dt for _, _, dt in produced]
    if stats_out is not None:
        stats_out.update(
            {
                "workers_s": workers_s,
                "merge_s": merge_s,
                "cpu_s": sum(shard_times),
                "shard_times": shard_times,
                "n_workers": min(count, len(shards)),
            }
        )
    return combined
