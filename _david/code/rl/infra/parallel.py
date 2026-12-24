"""Multiprocessing pool guards, float64 RDKit pickling, parallel embedding, and SDF I/O."""

from __future__ import annotations

import io
import logging
import math
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from _david.code.rl.config import Config
from drugex.training.scorers.conformer_generators import (
    _RDKIT_TAUTOMER_ENUMERATOR,
    _rdkit_protonate_smiles,
)
from drugex.training.scorers.parallel import capped_n_jobs, pool_context

logger = logging.getLogger(__name__)

_POOL_BROKEN = False
_T = TypeVar("_T")
_R = TypeVar("_R")

#: Unique molecules per ROCS batch; fused ETKDG scoring holds ~65 MB in parent even at 10,000 mols.
SCORE_CHUNK = 10_000


def components(env: Any, smiles: list[str]) -> dict[str, list[float]]:
    """Merge per-scorer numeric diagnostic columns (ROCS splits and optional 2D raw similarity)."""
    merged: dict[str, list[float]] = {}
    for scorer in getattr(env, "scorers", ()):
        if hasattr(scorer, "component_frame"):
            merged.update(scorer.component_frame(smiles))
        if hasattr(scorer, "raw_frame"):
            merged.update(scorer.raw_frame(smiles))
    return merged


def stereo_components(env: Any, smiles: list[str]) -> dict[str, list[str]]:
    """Merge per-scorer string stereochemistry diagnostics (e.g. winning ``BestStereoSMILES``)."""
    merged: dict[str, list[str]] = {}
    for scorer in getattr(env, "scorers", ()):
        if hasattr(scorer, "stereo_frame"):
            merged.update(scorer.stereo_frame(smiles))
    return merged


def isomer_conformer_budgets(
    max_conformers: int, n_isomers: int, *, equalize: bool
) -> list[int]:
    """Per-isomer ETKDGv3 conformer budgets (equalized splits fixed ``max_conformers`` across isomers)."""
    if n_isomers <= 0:
        return []
    budget = max(1, int(max_conformers))
    if not equalize or n_isomers == 1:
        return [budget] * n_isomers
    base, rem = divmod(budget, n_isomers)
    return [max(1, base + (1 if idx < rem else 0)) for idx in range(n_isomers)]


def close_scorers(env: Any, *, terminate: bool = False) -> None:
    """Close (or terminate on abnormal exit) any persistent worker pools owned by scorers."""
    for scorer in getattr(env, "scorers", ()):
        if terminate:
            abort = getattr(scorer, "_abort_pool", None)
            if callable(abort):
                try:
                    abort()
                    continue
                except Exception:
                    logger.debug("scorer abort failed", exc_info=True)
        close = getattr(scorer, "close", None)
        if callable(close):
            try:
                if terminate:
                    try:
                        close(terminate=True)
                        continue
                    except TypeError:
                        pass
                close()
            except Exception:
                logger.debug("scorer close failed", exc_info=True)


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


def check_pool(timeout: float = 180.0) -> str:
    """Verify worker-pool startup once before expensive stages; return the context status."""
    global _POOL_BROKEN
    _POOL_BROKEN = False
    context = pool_context()
    method = context.get_start_method()
    pool = None
    t0 = time.perf_counter()
    try:
        pool = context.Pool(1)
        pool.map_async(_identity, (1,)).get(timeout=timeout)
    except Exception as error:
        _POOL_BROKEN = True
        logger.error(f"multiprocessing {method!r} cannot start workers ({type(error).__name__}: {error}); run as `python -m _david.code.rl` or set DRUGEX_MP_CONTEXT=fork")
        return f"{method} (broken: {type(error).__name__})"
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    logger.info(f"multiprocessing {method!r} ready ({time.perf_counter() - t0:.1f}s)")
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


def map_tasks(
    fn: Callable[[_T], _R],
    tasks: list[_T],
    n_jobs: int,
    *,
    pool: Any = None,
    chunksize: int | None = None,
) -> list[_R]:
    """Map ``fn`` across a worker pool (reusing ``pool`` if provided), failing fast on crash."""
    if not tasks:
        return []
    count = resolve_workers(n_jobs)
    if pool is None and not pool_can_run(count, len(tasks), min_items=32):
        return [fn(task) for task in tasks]
    use_double_precision_pickling()
    cs = chunksize if chunksize is not None else max(1, len(tasks) // (max(count, 1) * 4))
    try:
        if pool is not None:
            return pool.map(fn, tasks, chunksize=cs)
        with pool_context().Pool(
            min(count, len(tasks)), initializer=use_double_precision_pickling
        ) as local_pool:
            return local_pool.map(fn, tasks, chunksize=cs)
    except Exception as error:
        logger.error(f"worker pool failed ({error}); aborting")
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
                    logger.warning(f"conformer could not be written to SDF: {error}")
                finally:
                    writer.SetKekulize(True)
    finally:
        writer.close()
    return unwritable


def _prep_smiles_batch(
    task: tuple[int, list[str], dict[str, Any]],
) -> list[tuple[tuple[int, int, int, int, int], int, int, Chem.Mol, int]]:
    """Parse, filter, tautomer-canonicalize, and enumerate stereoisomers for a SMILES slice.

    Matches ``RDKitConformerGenerator.genConformers`` semantics verbatim when
    ``equalize_stereo_confs=False`` and splits ``max_conformers`` evenly across enumerated
    stereoisomers when ``equalize_stereo_confs=True``.
    """
    offset, smiles_slice, kwargs = task
    max_isomers = int(kwargs.get("max_isomers", 4))
    max_conformers = int(kwargs.get("max_conformers", 10))
    equalize = bool(kwargs.get("equalize_stereo_confs", False))
    max_heavy = int(kwargs.get("max_heavy_atoms", 35))
    max_rotb = int(kwargs.get("max_rotatable_bonds", 15))
    protonate = bool(kwargs.get("protonate", False))
    canon_taut = bool(kwargs.get("canonicalize_tautomer", True))

    opts = StereoEnumerationOptions()
    opts.maxIsomers = max_isomers
    opts.onlyUnassigned = True
    opts.tryEmbedding = False
    opts.rand = 0xC0FFEE

    prepared: list[tuple[tuple[int, int, int, int, int], int, int, Chem.Mol, int]] = []
    for local_i, smi in enumerate(smiles_slice):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if (
            rdMolDescriptors.CalcNumHeavyAtoms(mol) > max_heavy
            or rdMolDescriptors.CalcNumRotatableBonds(mol) > max_rotb
        ):
            continue
        if canon_taut:
            try:
                mol = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(mol)
            except Exception:
                pass
        if protonate and _rdkit_protonate_smiles is not None:
            reparsed = Chem.MolFromSmiles(_rdkit_protonate_smiles(Chem.MolToSmiles(mol)))
            if reparsed is not None:
                mol = reparsed

        mol_idx = offset + local_i
        isomers_for_mol = list(EnumerateStereoisomers(mol, options=opts))
        budgets = isomer_conformer_budgets(
            max_conformers, len(isomers_for_mol), equalize=equalize
        )
        for iso_idx, (iso, iso_confs) in enumerate(
            zip(isomers_for_mol, budgets, strict=True)
        ):
            iso_h = Chem.AddHs(iso)
            iso_h.SetProp("_Name", f"mol_{mol_idx}+{iso_idx}")
            complexity = (
                int(rdMolDescriptors.CalcNumBridgeheadAtoms(iso_h) > 0),
                int(rdMolDescriptors.CalcNumSpiroAtoms(iso_h) > 0),
                int(rdMolDescriptors.CalcNumRings(iso_h)),
                int(rdMolDescriptors.CalcNumHeavyAtoms(iso_h)),
                int(rdMolDescriptors.CalcNumRotatableBonds(iso_h)),
            )
            prepared.append((complexity, mol_idx, iso_idx, iso_h, iso_confs))
    return prepared


def _embed_one_isomer_mols(
    task: tuple[int, int, Chem.Mol, int, int],
) -> tuple[int, int, list[Chem.Mol]]:
    """Embed one stereoisomer with ETKDGv3 and split conformers in memory (full float64 precision)."""
    mol_idx, iso_idx, iso, max_conformers, timeout = task
    etkdg = AllChem.ETKDGv3()
    etkdg.randomSeed = 0xC0FFEE
    etkdg.numThreads = 1
    etkdg.pruneRmsThresh = 0.5
    if timeout > 0:
        etkdg.timeout = timeout

    name = f"mol_{mol_idx}+{iso_idx}"
    iso.SetProp("_Name", name)
    confs: list[Chem.Mol] = []
    try:
        conf_ids = [
            cid
            for cid in AllChem.EmbedMultipleConfs(iso, numConfs=max_conformers, params=etkdg)
            if cid >= 0
        ]
        for conf_id in conf_ids:
            single = Chem.Mol(iso, True)
            single.AddConformer(iso.GetConformer(conf_id), assignId=True)
            single.SetProp("_Name", name)
            confs.append(single)
    except (RuntimeError, ValueError):
        confs = []
    return mol_idx, iso_idx, confs


def _embed_one_isomer(task: tuple[int, int, Chem.Mol, int, int]) -> tuple[int, int, str]:
    """Embed one stereoisomer with ETKDGv3 and format its SDF text in memory."""
    mol_idx, iso_idx, iso, max_conformers, timeout = task
    etkdg = AllChem.ETKDGv3()
    etkdg.randomSeed = 0xC0FFEE
    etkdg.numThreads = 1
    etkdg.pruneRmsThresh = 0.5
    if timeout > 0:
        etkdg.timeout = timeout

    sdf_text = ""
    iso.SetProp("_Name", f"mol_{mol_idx}+{iso_idx}")
    try:
        conf_ids = [cid for cid in AllChem.EmbedMultipleConfs(iso, numConfs=max_conformers, params=etkdg) if cid >= 0]
        if conf_ids:
            buf = io.StringIO()
            writer = Chem.SDWriter(buf)
            for conf_id in conf_ids:
                writer.write(iso, confId=conf_id)
            writer.close()
            sdf_text = buf.getvalue()
    except (RuntimeError, ValueError):
        sdf_text = ""
    return mol_idx, iso_idx, sdf_text


def parse_sdf_text(sdf_text: str) -> list[Chem.Mol]:
    """Parse an in-memory V2000 SDF block into hydrogens-retained RDKit conformers."""
    if not sdf_text:
        return []
    suppl = Chem.SDMolSupplier()
    suppl.SetData(sdf_text, removeHs=False)
    return [mol for mol in suppl if mol is not None]


def _lpt_sort_key(
    item: tuple[tuple[int, int, int, int, int], int, int, Chem.Mol, int],
) -> tuple[int, ...]:
    comp = item[0]
    return (-comp[0], -comp[1], -comp[2], -comp[3], -comp[4], item[1], item[2])


def build_embed_tasks(
    smiles_list: list[str],
    native_kwargs: dict[str, Any],
    *,
    worker_count: int,
    pool: Any = None,
) -> list[tuple[int, int, Chem.Mol, int, int]]:
    """Prepare, filter, tautomer-canonicalize, stereo-enumerate, and LPT-sort isomer embed tasks."""
    timeout = int(native_kwargs.get("timeout", 20))
    if pool is not None:
        n_prep = max(1, min(worker_count * 2, len(smiles_list)))
        prep_size = math.ceil(len(smiles_list) / n_prep)
        prep_batches = [
            (offset, smiles_list[offset : offset + prep_size], native_kwargs)
            for offset in range(0, len(smiles_list), prep_size)
        ]
        prep_results = pool.map(_prep_smiles_batch, prep_batches, chunksize=1)
        isomers = [item for batch in prep_results for item in batch]
    else:
        isomers = _prep_smiles_batch((0, smiles_list, native_kwargs))
    if not isomers:
        return []
    # LPT: bridged/spiro/high-ring/large stereoisomers launch first at t=0.
    isomers.sort(key=_lpt_sort_key)
    return [
        (mol_idx, iso_idx, iso_h, iso_confs, timeout)
        for _, mol_idx, iso_idx, iso_h, iso_confs in isomers
    ]


def serial_embed(
    smiles_list: list[str],
    out_dir: str | Path,
    native_kwargs: dict[str, Any],
) -> Path:
    """Serial ETKDGv3 embedding sharing exact per-isomer prep & budget logic with ``parallel_embed``."""
    timeout = int(native_kwargs.get("timeout", 20))
    items = _prep_smiles_batch((0, smiles_list, native_kwargs))
    combined = Path(out_dir) / "conformers.sdf"
    items.sort(key=lambda item: (item[1], item[2]))
    with combined.open("w", encoding="utf-8") as handle:
        for _, mol_idx, iso_idx, iso_h, iso_confs in items:
            _, _, sdf_text = _embed_one_isomer((mol_idx, iso_idx, iso_h, iso_confs, timeout))
            if sdf_text:
                handle.write(sdf_text)
    return combined


def parallel_embed(
    smiles_list: list[str],
    out_dir: str | Path,
    *,
    n_jobs: int,
    native_kwargs: dict[str, Any],
    serial: Callable[[], str | Path],
    pool: Any = None,
) -> Path:
    """Embed ETKDGv3 conformers in parallel per stereoisomer with LPT dynamic scheduling."""
    count = resolve_workers(n_jobs)
    if pool is None and not pool_can_run(count, sum(1 for s in smiles_list if s), min_items=8):
        return Path(serial())

    use_double_precision_pickling()

    def _run_on(active_pool: Any) -> list[tuple[int, int, str]]:
        embed_tasks = build_embed_tasks(
            smiles_list, native_kwargs, worker_count=count, pool=active_pool
        )
        if not embed_tasks:
            return []
        return active_pool.map(_embed_one_isomer, embed_tasks, chunksize=1)

    try:
        if pool is not None:
            embedded = _run_on(pool)
        else:
            with pool_context().Pool(count, initializer=use_double_precision_pickling) as local_pool:
                embedded = _run_on(local_pool)
    except Exception as error:
        logger.error(f"parallel embedding failed ({error}); aborting")
        raise RuntimeError(f"parallel embedding failed: {error}") from error

    combined = Path(out_dir) / "conformers.sdf"
    embedded.sort(key=lambda item: (item[0], item[1]))
    with combined.open("w", encoding="utf-8") as handle:
        for _, _, sdf_text in embedded:
            if sdf_text:
                handle.write(sdf_text)
    return combined
