"""3D ROCS shape + colour TanimotoCombo scorer extending DrugEx's RDKitROCSScorer."""

from __future__ import annotations

import gc
import logging
import math
import os
import tempfile
import time
import weakref
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdShapeAlign

from _david.code.rl.conformers import ETKDGConformerGenerator
from _david.code.rl.parallel import (
    SCORE_CHUNK,
    pool_can_run,
    resolve_workers,
    use_double_precision_pickling,
)
from _david.code.rl.telemetry import ScorerTimings
from drugex.training.scorers.parallel import (
    ScoreTimeout,
    mol_timeout,
    molecule_time_limit,
    pool_context,
)
from drugex.training.scorers.rocs_rdkit import (
    _AXIS_SIGN_FLIPS,
    RDKitROCSScorer,
    _annotate_color_features,
    _canonicalize_conformer_inplace,
    _flip_conformer,
    _normalize_color_props,
    _prepare_query_mol,
    _prepare_ref_mol,
    _self_overlaps,
    _tversky_from_tanimoto,
)

__all_reexports__ = (
    _AXIS_SIGN_FLIPS,
    _annotate_color_features,
    _canonicalize_conformer_inplace,
    _flip_conformer,
    _self_overlaps,
)

logger = logging.getLogger(__name__)

NO_OVERLAY = (0.0, 0.0)
NO_OVERLAY_QUAD = (0.0, 0.0, 0.0, 0.0)
_T = TypeVar("_T")


def _conformer_stereo_smiles(mol: Chem.Mol | None) -> str:
    """Canonical isomeric SMILES recovered from 3D coordinates of ``mol``."""
    if mol is None or mol.GetNumConformers() == 0:
        return ""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        return Chem.MolToSmiles(Chem.RemoveHs(probe), isomericSmiles=True)
    except Exception:
        return ""


def combo_score(
    shape: float,
    colour: float,
    *,
    shape_weight: float = 1.0,
    color_weight: float = 1.0,
) -> float:
    """Weighted combo score bounded on ``[0, 2]`` (maps to ``[0, 1]`` under ``ClippedScore(0, 2)``).

    Returns ``shape + colour`` directly at equal ``1:1`` weights to preserve bit-exact parity.
    """
    if shape_weight == 1.0 and color_weight == 1.0:
        return shape + colour
    return 2.0 * (shape_weight * shape + color_weight * colour) / (shape_weight + color_weight)


def lookup_by_smiles(mapping: Mapping[str, _T], value: Any) -> _T | None:
    """Look up ``value`` in ``mapping`` directly, falling back to canonical SMILES."""
    found = mapping.get(value)
    if found is None and isinstance(value, str):
        mol = Chem.MolFromSmiles(value)
        if mol is not None:
            found = mapping.get(Chem.MolToSmiles(mol))
    return found


def prepare_reference(
    reference: Chem.Mol, *, use_colors: bool = True, color_ff: str = "fdef"
) -> Chem.Mol:
    """Return a canonicalized, pharmacophore-annotated copy of ``reference``."""
    prepared = Chem.Mol(reference)
    _normalize_color_props(prepared, use_colors, False, color_ff)
    for conf in prepared.GetConformers():
        _canonicalize_conformer_inplace(prepared, conf.GetId())
    return prepared


def pair_scores(
    query: Chem.Mol,
    reference: Chem.Mol,
    *,
    opt_param: float,
    use_colors: bool = True,
    color_ff: str = "fdef",
    ref_prepared: bool = False,
    shape_weight: float = 1.0,
    color_weight: float = 1.0,
    shape_alpha: float = 1.0,
    shape_beta: float = 1.0,
    color_alpha: float = 1.0,
    color_beta: float = 1.0,
    ref_self_overlaps: Mapping[int, tuple[float, float]] | None = None,
    _prepared_query: list[tuple[int, list[Chem.Mol], float, float]] | None = None,
    _prepared_ref: list[tuple[Any, float, float]] | None = None,
) -> tuple[float, float, float, float]:
    """Align ``query`` onto ``reference`` and return winning ``(shape_tan, color_tan, shape_tvr, color_tvr)``.

    The winning overlay maximizes ``combo_score(shape_tvr, color_tvr, shape_weight, color_weight)``
    over all conformer pairs and RDKit #8513 inertial-axis flips; ``opt_param`` sets
    ``rdShapeAlign``'s pose objective. Uses pre-built ``rdShapeAlign.ShapeInput`` references
    and pre-flipped query conformers (matching upstream DrugEx PR #25) without mutating callers.
    """
    _ = ref_prepared, ref_self_overlaps
    if _prepared_query is None and (query is None or query.GetNumConformers() == 0):
        return NO_OVERLAY_QUAD
    if _prepared_ref is None and (reference is None or reference.GetNumConformers() == 0):
        return NO_OVERLAY_QUAD

    need_shape_tvr = not (shape_alpha == 1.0 and shape_beta == 1.0)
    need_color_tvr = not (color_alpha == 1.0 and color_beta == 1.0)
    need_tvr = need_shape_tvr or need_color_tvr

    prep_ref = (
        _prepared_ref
        if _prepared_ref is not None
        else _prepare_ref_mol(reference, use_colors, False, color_ff)
    )
    prep_query = (
        _prepared_query
        if _prepared_query is not None
        else _prepare_query_mol(query, use_colors, False, color_ff, need_tvr)
    )
    if not prep_query or not prep_ref:
        return NO_OVERLAY_QUAD

    best, best_total = NO_OVERLAY_QUAD, 0.0
    for q_cid, flipped_mols, sov_q, sof_q in prep_query:
        for ref_si, sov_r, sof_r in prep_ref:
            for flipped_mol in flipped_mols:
                try:
                    shape_tan, colour_tan = map(
                        float,
                        rdShapeAlign.AlignMol(
                            ref_si,
                            Chem.Mol(flipped_mol),
                            probeConfId=q_cid,
                            useColors=use_colors,
                            opt_param=opt_param,
                        ),
                    )
                except (RuntimeError, ValueError, TypeError):
                    continue
                if need_tvr:
                    shape_tvr = (
                        _tversky_from_tanimoto(shape_tan, sov_r, sov_q, shape_alpha, shape_beta)
                        if need_shape_tvr
                        else shape_tan
                    )
                    colour_tvr = (
                        _tversky_from_tanimoto(colour_tan, sof_r, sof_q, color_alpha, color_beta)
                        if need_color_tvr
                        else colour_tan
                    )
                else:
                    shape_tvr, colour_tvr = shape_tan, colour_tan
                total = combo_score(
                    shape_tvr,
                    colour_tvr,
                    shape_weight=shape_weight,
                    color_weight=color_weight,
                )
                if total > best_total:
                    best = (shape_tan, colour_tan, shape_tvr, colour_tvr)
                    best_total = total
    return best


def pair_components(
    query: Chem.Mol,
    reference: Chem.Mol,
    *,
    opt_param: float,
    use_colors: bool = True,
    color_ff: str = "fdef",
    ref_prepared: bool = False,
) -> tuple[float, float]:
    """Align ``query`` onto ``reference`` and return winning ``(ShapeTanimoto, ColorTanimoto)``."""
    shape_tan, colour_tan, _, _ = pair_scores(
        query,
        reference,
        opt_param=opt_param,
        use_colors=use_colors,
        color_ff=color_ff,
        ref_prepared=ref_prepared,
    )
    return shape_tan, colour_tan


@dataclass(frozen=True)
class PoseSearch:
    """Stateless worker payload scoring one molecule's conformers against pre-prepared references."""

    references: list[Chem.Mol]
    groups: list[list[int]]
    opt_param: float
    use_colors: bool = True
    color_ff: str = "fdef"
    inject_color: bool = False
    refs_prepared: bool = False
    shape_weight: float = 1.0
    color_weight: float = 1.0
    shape_alpha: float = 1.0
    shape_beta: float = 1.0
    color_alpha: float = 1.0
    color_beta: float = 1.0
    ref_self_overlaps: list[dict[int, tuple[float, float]]] | None = None

    def build_prepared_refs(self) -> list[list[tuple[Any, float, float]]]:
        """Build unpicklable ``rdShapeAlign.ShapeInput`` tuples once per process."""
        return [
            _prepare_ref_mol(ref, self.use_colors, self.inject_color, self.color_ff)
            for ref in self.references
        ]

    def best_timed_with_stereo(
        self,
        conformers: list[Chem.Mol],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> tuple[list[tuple[float, float, float, float]], str, float, bool]:
        """Return ``(group_quads, best_stereo_smiles, elapsed_s, timed_out)`` within the time limit."""
        t0 = time.perf_counter()
        try:
            refs_si = self.build_prepared_refs() if prepared_refs is None else prepared_refs
            with molecule_time_limit(mol_timeout()):
                paired = [
                    self._best_of_group_with_stereo(conformers, indices, prepared_refs=refs_si)
                    for indices in self.groups
                ]
            quads = [quad for quad, _ in paired]
            stereo = paired[0][1] if paired else ""
            return quads, stereo, time.perf_counter() - t0, False
        except ScoreTimeout as error:
            logger.warning("scoring timed out for one molecule (%s); scored 0.0", error)
            return [NO_OVERLAY_QUAD for _ in self.groups], "", time.perf_counter() - t0, True
        except (RuntimeError, ValueError, AttributeError, TypeError) as error:
            logger.warning("scoring failed for one molecule (%s); scored 0.0", error)
            return [NO_OVERLAY_QUAD for _ in self.groups], "", time.perf_counter() - t0, False

    def best_timed(
        self,
        conformers: list[Chem.Mol],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> tuple[list[tuple[float, float, float, float]], float, bool]:
        """Return ``(group_quads, elapsed_s, timed_out)`` within the per-molecule time limit."""
        quads, _stereo, elapsed, timed_out = self.best_timed_with_stereo(
            conformers, prepared_refs=prepared_refs
        )
        return quads, elapsed, timed_out

    def best(
        self,
        conformers: list[Chem.Mol],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> list[tuple[float, float, float, float]]:
        """Best ``(shape_tan, colour_tan, shape_tvr, colour_tvr)`` per reference group."""
        return self.best_timed(conformers, prepared_refs=prepared_refs)[0]

    def _best_of_group_with_stereo(
        self,
        conformers: list[Chem.Mol],
        indices: list[int],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> tuple[tuple[float, float, float, float], str]:
        need_tvr = not (
            self.shape_alpha == 1.0
            and self.shape_beta == 1.0
            and self.color_alpha == 1.0
            and self.color_beta == 1.0
        )
        best, best_total = NO_OVERLAY_QUAD, 0.0
        best_conf: Chem.Mol | None = None
        for conf in conformers:
            prep_q = _prepare_query_mol(
                conf, self.use_colors, self.inject_color, self.color_ff, need_tvr
            )
            if not prep_q:
                continue
            for idx in indices:
                found = pair_scores(
                    conf,
                    self.references[idx],
                    opt_param=self.opt_param,
                    use_colors=self.use_colors,
                    color_ff=self.color_ff,
                    ref_prepared=self.refs_prepared,
                    shape_weight=self.shape_weight,
                    color_weight=self.color_weight,
                    shape_alpha=self.shape_alpha,
                    shape_beta=self.shape_beta,
                    color_alpha=self.color_alpha,
                    color_beta=self.color_beta,
                    _prepared_query=prep_q,
                    _prepared_ref=(
                        prepared_refs[idx] if prepared_refs is not None else None
                    ),
                )
                total = combo_score(
                    found[2],
                    found[3],
                    shape_weight=self.shape_weight,
                    color_weight=self.color_weight,
                )
                if total > best_total:
                    best, best_total, best_conf = found, total, conf
        win_mol = best_conf if best_conf is not None else (conformers[0] if conformers else None)
        return best, _conformer_stereo_smiles(win_mol)

    def _best_of_group(
        self,
        conformers: list[Chem.Mol],
        indices: list[int],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> tuple[float, float, float, float]:
        return self._best_of_group_with_stereo(
            conformers, indices, prepared_refs=prepared_refs
        )[0]


_SEARCH: PoseSearch | None = None
_PREPARED_REFS: list[list[tuple[Any, float, float]]] | None = None


def _shutdown_pool(pool: Any, *, terminate: bool = False) -> None:
    """Safely close or terminate a worker pool (tolerates lightweight test doubles)."""
    action = getattr(pool, "terminate" if terminate else "close", None)
    if callable(action):
        try:
            action()
        except Exception:
            logger.debug("pool shutdown action failed", exc_info=True)
    join = getattr(pool, "join", None)
    if callable(join):
        try:
            join()
        except Exception:
            logger.debug("pool join failed", exc_info=True)


def _worker_init(search: PoseSearch) -> None:
    use_double_precision_pickling()
    global _SEARCH, _PREPARED_REFS
    _SEARCH = search
    _PREPARED_REFS = search.build_prepared_refs()


def _worker_score(
    task: tuple[int, list[Chem.Mol]],
) -> tuple[int, list[tuple[float, float, float, float]], str, float, bool]:
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_id, conformers = task
    groups, stereo, elapsed_s, timed_out = _SEARCH.best_timed_with_stereo(
        conformers, prepared_refs=_PREPARED_REFS
    )
    return mol_id, groups, stereo, elapsed_s, timed_out


def _group_conformers_by_mol(sdf_path: str) -> dict[int, list[Chem.Mol]]:
    by_mol: dict[int, list[Chem.Mol]] = defaultdict(list)
    if not os.path.exists(sdf_path):
        return by_mol
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
    if suppl is None:
        return by_mol
    for mol in suppl:
        if mol is None or not mol.HasProp("_Name"):
            continue
        parts = mol.GetProp("_Name").split("+")[0].split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            by_mol[int(parts[1])].append(mol)
    return by_mol


class ComboROCSScorer(RDKitROCSScorer):
    """``RDKitROCSScorer`` with configurable pose weighting, decoupled Tversky, and diagnostics."""

    def __init__(
        self,
        *args: Any,
        alignment_shape_weight: float = 0.5,
        shape_weight: float = 1.0,
        color_weight: float = 1.0,
        shape_alpha: float = 1.0,
        shape_beta: float = 1.0,
        color_alpha: float = 1.0,
        color_beta: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= alignment_shape_weight <= 1.0:
            raise ValueError(
                f"alignment_shape_weight must lie in [0, 1], got {alignment_shape_weight!r}"
            )
        for name, val in (
            ("shape_weight", shape_weight),
            ("color_weight", color_weight),
            ("shape_alpha", shape_alpha),
            ("shape_beta", shape_beta),
            ("color_alpha", color_alpha),
            ("color_beta", color_beta),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if shape_weight + color_weight <= 0.0:
            raise ValueError("shape_weight + color_weight must be positive")
        if shape_alpha + shape_beta <= 0.0:
            raise ValueError("shape_alpha + shape_beta must be positive")
        if color_alpha + color_beta <= 0.0:
            raise ValueError("color_alpha + color_beta must be positive")

        self.alignment_shape_weight = float(alignment_shape_weight)
        self.shape_weight = float(shape_weight)
        self.color_weight = float(color_weight)
        self.shape_alpha = float(shape_alpha)
        self.shape_beta = float(shape_beta)
        self.color_alpha = float(color_alpha)
        self.color_beta = float(color_beta)
        self.uses_tversky = not (
            self.shape_alpha == 1.0
            and self.shape_beta == 1.0
            and self.color_alpha == 1.0
            and self.color_beta == 1.0
        )
        self.uses_non_default_combo = self.uses_tversky or not (
            self.shape_weight == 1.0 and self.color_weight == 1.0
        )
        self.components: dict[str, tuple[float, float]] = {}
        self.tversky_components: dict[str, tuple[float, float]] = {}
        self.best_stereo: dict[str, str] = {}
        self.timings = ScorerTimings()
        self._score_cache: dict[
            str, tuple[np.ndarray, tuple[float, float], tuple[float, float], str]
        ] = {}
        self._last_chunk_timeouts: set[int] = set()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._search = PoseSearch(
            self.reference_mols,
            self.group_to_indices,
            self.alignment_shape_weight,
            self.use_colors,
            self.color_ff,
            inject_color=self.inject_color,
            refs_prepared=False,
            shape_weight=self.shape_weight,
            color_weight=self.color_weight,
            shape_alpha=self.shape_alpha,
            shape_beta=self.shape_beta,
            color_alpha=self.color_alpha,
            color_beta=self.color_beta,
        )
        self._pool: Any = None
        self._pool_workers: int = 0
        self._pool_finalizer: weakref.finalize | None = None

    def _acquire_pool(self, worker_count: int) -> Any:
        """Lazily create or reuse a persistent worker pool initialized with ``self._search``."""
        if self._pool is not None and self._pool_workers == worker_count:
            return self._pool
        if self._pool is not None:
            self.close()
        use_double_precision_pickling()
        pool = pool_context().Pool(worker_count, _worker_init, (self._search,))
        self._pool = pool
        self._pool_workers = worker_count
        self._pool_finalizer = weakref.finalize(self, _shutdown_pool, pool, terminate=True)
        return pool

    def close(self) -> None:
        """Gracefully close and join any persistent worker pool owned by this scorer."""
        pool, finalizer = self._pool, self._pool_finalizer
        self._pool = None
        self._pool_workers = 0
        self._pool_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        if pool is not None:
            _shutdown_pool(pool, terminate=False)

    def _abort_pool(self) -> None:
        """Immediately terminate and discard a broken worker pool so later calls do not hang."""
        pool, finalizer = self._pool, self._pool_finalizer
        self._pool = None
        self._pool_workers = 0
        self._pool_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        if pool is not None:
            _shutdown_pool(pool, terminate=True)

    def getKey(self) -> list[str]:
        """Emit self-documenting ``TverskyCombo`` column key when asymmetric Tversky is active."""
        keys = super().getKey()
        if self.uses_tversky:
            return [k.replace("TanimotoCombo", "TverskyCombo") for k in keys]
        return keys

    def _score_chunk(
        self, unique_smiles: list[str]
    ) -> tuple[
        np.ndarray,
        dict[int, tuple[float, float]],
        dict[int, tuple[float, float]],
        dict[int, str],
    ]:
        num_groups = len(self.group_to_indices)
        scores = np.zeros((len(unique_smiles), num_groups))
        by_id_tan: dict[int, tuple[float, float]] = {}
        by_id_tvr: dict[int, tuple[float, float]] = {}
        by_id_stereo: dict[int, str] = {}
        t_chunk = time.perf_counter()

        worker_count = resolve_workers(self.n_jobs)
        use_pool = pool_can_run(worker_count, len(unique_smiles), min_items=8)
        active_pool = None
        if use_pool:
            try:
                active_pool = self._acquire_pool(worker_count)
            except Exception as error:
                self._abort_pool()
                logger.error("parallel ROCS pool startup failed (%s); aborting", error)
                raise RuntimeError(f"parallel ROCS pool startup failed: {error}") from error

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            t_gen = time.perf_counter()
            if active_pool is not None and isinstance(
                self.conformer_generator, ETKDGConformerGenerator
            ):
                try:
                    conf_file = self.conformer_generator.genConformers(
                        unique_smiles, tmpdir, pool=active_pool
                    )
                except Exception:
                    self._abort_pool()
                    raise
            else:
                conf_file = self.conformer_generator.genConformers(unique_smiles, tmpdir)
            gen_wall = time.perf_counter() - t_gen
            embed_stats = getattr(self.conformer_generator, "last_embed_stats", None)
            if isinstance(embed_stats, dict) and embed_stats:
                emb_w = float(embed_stats.get("workers_s", 0.0))
                emb_m = float(embed_stats.get("merge_s", 0.0))
                emb_cpu = float(embed_stats.get("cpu_s", emb_w))
                emb_shards = [float(x) for x in embed_stats.get("shard_times", ())]
            else:
                emb_s_raw = getattr(self.conformer_generator, "last_embed_s", None)
                emb_w = float(emb_s_raw) if isinstance(emb_s_raw, (int, float)) else gen_wall
                emb_m = 0.0
                emb_cpu = emb_w
                emb_shards = [emb_w] if emb_w > 0 else []

            t_read = time.perf_counter()
            conformers_by_mol = _group_conformers_by_mol(conf_file)
            sdf_read_s = time.perf_counter() - t_read

        n_confs = sum(len(confs) for confs in conformers_by_mol.values())
        self.timings.embed_workers_s += emb_w
        self.timings.embed_merge_s += emb_m
        self.timings.embed_cpu_s += emb_cpu
        self.timings.embed_shard_times.extend(emb_shards)
        self.timings.sdf_read_s += sdf_read_s
        self.timings.n_unique += len(unique_smiles)
        self.timings.n_confs += n_confs
        self.timings.n_workers = worker_count

        self._last_chunk_timeouts = set()
        if not conformers_by_mol:
            chunk_wall = time.perf_counter() - t_chunk
            known = emb_w + emb_m + sdf_read_s
            self.timings.rocs_overhead_s += max(0.0, chunk_wall - known)
            return scores, by_id_tan, by_id_tvr, by_id_stereo

        tasks = [(mol_id, conformers_by_mol.get(mol_id, [])) for mol_id in range(len(unique_smiles))]
        t_rocs = time.perf_counter()
        if active_pool is not None:
            tasks_lpt = sorted(tasks, key=lambda item: len(item[1]), reverse=True)
            try:
                results = active_pool.map(_worker_score, tasks_lpt, chunksize=1)
            except Exception as error:
                self._abort_pool()
                logger.error("parallel ROCS failed (%s); aborting", error)
                raise RuntimeError(f"parallel ROCS failed: {error}") from error
        else:
            results = [
                (mol_id, *self._search.best_timed_with_stereo(confs, prepared_refs=self._prepared_refs))
                for mol_id, confs in tasks
            ]
        rocs_workers_s = time.perf_counter() - t_rocs

        mol_times = [dt for _, _, _, dt, _ in results]
        timed_out_ids = {mol_id for mol_id, _, _, _, timed_out in results if timed_out}
        self._last_chunk_timeouts = timed_out_ids
        n_timeouts = len(timed_out_ids)
        self.timings.rocs_workers_s += rocs_workers_s
        self.timings.rocs_cpu_s += sum(mol_times)
        self.timings.rocs_mol_times.extend(mol_times)
        self.timings.rocs_timeouts += n_timeouts

        for mol_id, groups, stereo, _, _ in results:
            for g_idx, (_shape_tan, _colour_tan, shape_tvr, colour_tvr) in enumerate(groups):
                scores[mol_id, g_idx] = combo_score(
                    shape_tvr,
                    colour_tvr,
                    shape_weight=self.shape_weight,
                    color_weight=self.color_weight,
                )
            if groups:
                by_id_tan[mol_id] = (groups[0][0], groups[0][1])
                by_id_tvr[mol_id] = (groups[0][2], groups[0][3])
            else:
                by_id_tan[mol_id] = NO_OVERLAY
                by_id_tvr[mol_id] = NO_OVERLAY
            by_id_stereo[mol_id] = stereo

        chunk_wall = time.perf_counter() - t_chunk
        known = emb_w + emb_m + sdf_read_s + rocs_workers_s
        self.timings.rocs_overhead_s += max(0.0, chunk_wall - known)
        return scores, by_id_tan, by_id_tvr, by_id_stereo

    def getScores(self, mols: Any, frags: Any = None) -> np.ndarray:
        """Deduplicate once, score in memory-bounded chunks, and record shape/colour/stereo splits."""
        _ = frags
        num_groups = len(self.group_to_indices)
        if num_groups == 0:
            raise ValueError("No reference groups configured")
        self.components = {}
        self.tversky_components = {}
        self.best_stereo = {}
        if not mols:
            return np.zeros((0, num_groups))

        t_outer = time.perf_counter()
        before_wall = self.timings.total_wall_s

        smiles_list = self._convert_to_smiles(mols)
        unique, unique_to_original = self._deduplicate_smiles(smiles_list)
        scores = np.zeros((len(mols), num_groups))
        if not unique:
            self.timings.rocs_overhead_s += max(0.0, time.perf_counter() - t_outer)
            return scores

        all_tan: dict[str, tuple[float, float]] = {}
        all_tvr: dict[str, tuple[float, float]] = {}
        all_stereo: dict[str, str] = {}
        missing: list[tuple[int, str]] = []
        for u_idx, smi in enumerate(unique):
            cached = self._score_cache.get(smi)
            if cached is not None:
                row_scores, tan_pair, tvr_pair, stereo_smi = cached
                self.cache_hits += 1
                all_tan[smi] = tan_pair
                all_tvr[smi] = tvr_pair
                all_stereo[smi] = stereo_smi
                for orig_idx in unique_to_original[u_idx]:
                    scores[orig_idx] = row_scores
            else:
                missing.append((u_idx, smi))

        for start in range(0, len(missing), SCORE_CHUNK):
            piece_pairs = missing[start : start + SCORE_CHUNK]
            piece = [smi for _, smi in piece_pairs]
            self.cache_misses += len(piece)
            chunk_res = self._score_chunk(piece)
            if len(chunk_res) == 4:
                piece_scores, piece_tan, piece_tvr, piece_stereo = chunk_res
            else:
                piece_scores, piece_tan, piece_tvr = chunk_res
                piece_stereo = {}
            timed_out = self._last_chunk_timeouts
            for local_id, (u_idx, smi) in enumerate(piece_pairs):
                tan_pair = piece_tan.get(local_id, NO_OVERLAY)
                tvr_pair = piece_tvr.get(local_id, NO_OVERLAY)
                stereo_smi = piece_stereo.get(local_id, "")
                all_tan[smi] = tan_pair
                all_tvr[smi] = tvr_pair
                all_stereo[smi] = stereo_smi
                if local_id not in timed_out:
                    self._score_cache[smi] = (
                        piece_scores[local_id].copy(),
                        tan_pair,
                        tvr_pair,
                        stereo_smi,
                    )
                for orig_idx in unique_to_original[u_idx]:
                    scores[orig_idx] = piece_scores[local_id]
            if len(missing) > SCORE_CHUNK:
                gc.collect()
        self.components = all_tan
        self.tversky_components = all_tvr
        self.best_stereo = all_stereo
        outer_wall = time.perf_counter() - t_outer
        inner_wall = self.timings.total_wall_s - before_wall
        self.timings.rocs_overhead_s += max(0.0, outer_wall - inner_wall)
        return scores

    def stereo_frame(self, smiles: list[str]) -> dict[str, list[str]]:
        """Aligned winning 3D-assigned isomeric SMILES (``BestStereoSMILES``) for ``smiles``."""
        return {
            "BestStereoSMILES": [lookup_by_smiles(self.best_stereo, smi) or "" for smi in smiles]
        }

    def component_frame(self, smiles: list[str]) -> dict[str, list[float]]:
        """Aligned Tanimoto (and Tversky when non-default) shape/colour lists for ``smiles``."""
        found_tan = [lookup_by_smiles(self.components, smi) or NO_OVERLAY for smi in smiles]
        out: dict[str, list[float]] = {
            "ShapeTanimoto": [shape for shape, _ in found_tan],
            "ColorTanimoto": [colour for _, colour in found_tan],
        }
        if self.uses_non_default_combo:
            found_tvr = [
                lookup_by_smiles(self.tversky_components, smi) or NO_OVERLAY for smi in smiles
            ]
            out["ShapeTversky"] = [shape for shape, _ in found_tvr]
            out["ColorTversky"] = [colour for _, colour in found_tvr]
            out["TanimotoCombo_1to1"] = [shape + colour for shape, colour in found_tan]
        return out
