"""3D ROCS shape + colour TanimotoCombo scorer extending DrugEx's RDKitROCSScorer."""

from __future__ import annotations

import gc
import logging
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

from _david.code.rl.conformers import RelaxingConformerGenerator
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
)

logger = logging.getLogger(__name__)

NO_OVERLAY = (0.0, 0.0)
_T = TypeVar("_T")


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
    if use_colors and color_ff != "default" and not prepared.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
        _annotate_color_features(prepared, color_ff=color_ff)
    for conf in prepared.GetConformers():
        _canonicalize_conformer_inplace(prepared, conf.GetId())
    return prepared


def pair_components(
    query: Chem.Mol,
    reference: Chem.Mol,
    *,
    opt_param: float,
    use_colors: bool = True,
    color_ff: str = "fdef",
    ref_prepared: bool = False,
) -> tuple[float, float]:
    """Align ``query`` onto ``reference`` and return winning ``(ShapeTanimoto, ColorTanimoto)``.

    The winning overlay maximizes ``ShapeTanimoto + ColorTanimoto`` over all conformer pairs
    and RDKit #8513 inertial-axis flips; ``opt_param`` sets ``rdShapeAlign``'s pose objective.
    """
    if query is None or reference is None:
        return NO_OVERLAY
    if query.GetNumConformers() == 0 or reference.GetNumConformers() == 0:
        return NO_OVERLAY

    if use_colors and color_ff != "default" and not query.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
        _annotate_color_features(query, color_ff=color_ff)
    ref_canon = (
        reference
        if ref_prepared
        else prepare_reference(reference, use_colors=use_colors, color_ff=color_ff)
    )

    best, best_total = NO_OVERLAY, 0.0
    for q_conf in query.GetConformers():
        probe_canon = Chem.Mol(query)
        _canonicalize_conformer_inplace(probe_canon, q_conf.GetId())
        for r_conf in ref_canon.GetConformers():
            for signs in _AXIS_SIGN_FLIPS:
                probe = _flip_conformer(probe_canon, q_conf.GetId(), signs)
                try:
                    shape, colour = map(
                        float,
                        rdShapeAlign.AlignMol(
                            ref_canon,
                            probe,
                            refConfId=r_conf.GetId(),
                            probeConfId=q_conf.GetId(),
                            useColors=use_colors,
                            opt_param=opt_param,
                        ),
                    )
                except (RuntimeError, ValueError, TypeError):
                    continue
                if shape + colour > best_total:
                    best, best_total = (shape, colour), shape + colour
    return best


@dataclass(frozen=True)
class PoseSearch:
    """Stateless worker payload scoring one molecule's conformers against pre-prepared references."""

    references: list[Chem.Mol]
    groups: list[list[int]]
    opt_param: float
    use_colors: bool = True
    color_ff: str = "fdef"
    refs_prepared: bool = True

    def best_timed(self, conformers: list[Chem.Mol]) -> tuple[list[tuple[float, float]], float, bool]:
        """Return ``(group_scores, elapsed_s, timed_out)`` within the per-molecule time limit."""
        t0 = time.perf_counter()
        try:
            with molecule_time_limit(mol_timeout()):
                out = [self._best_of_group(conformers, indices) for indices in self.groups]
            return out, time.perf_counter() - t0, False
        except ScoreTimeout as error:
            logger.warning("scoring timed out for one molecule (%s); scored 0.0", error)
            return [NO_OVERLAY for _ in self.groups], time.perf_counter() - t0, True
        except (RuntimeError, ValueError, AttributeError, TypeError) as error:
            logger.warning("scoring failed for one molecule (%s); scored 0.0", error)
            return [NO_OVERLAY for _ in self.groups], time.perf_counter() - t0, False

    def best(self, conformers: list[Chem.Mol]) -> list[tuple[float, float]]:
        """Best ``(shape, colour)`` per reference group within the per-molecule time limit."""
        return self.best_timed(conformers)[0]

    def _best_of_group(
        self, conformers: list[Chem.Mol], indices: list[int]
    ) -> tuple[float, float]:
        best = NO_OVERLAY
        for conf in conformers:
            for idx in indices:
                found = pair_components(
                    conf,
                    self.references[idx],
                    opt_param=self.opt_param,
                    use_colors=self.use_colors,
                    color_ff=self.color_ff,
                    ref_prepared=self.refs_prepared,
                )
                if sum(found) > sum(best):
                    best = found
        return best


_SEARCH: PoseSearch | None = None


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
    global _SEARCH
    _SEARCH = search


def _worker_score(
    task: tuple[int, list[Chem.Mol]],
) -> tuple[int, list[tuple[float, float]], float, bool]:
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_id, conformers = task
    groups, elapsed_s, timed_out = _SEARCH.best_timed(conformers)
    return mol_id, groups, elapsed_s, timed_out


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
    """``RDKitROCSScorer`` with configurable ``alignment_shape_weight`` and shape/colour diagnostics."""

    def __init__(self, *args: Any, alignment_shape_weight: float = 0.5, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= alignment_shape_weight <= 1.0:
            raise ValueError(
                f"alignment_shape_weight must lie in [0, 1], got {alignment_shape_weight!r}"
            )
        self.alignment_shape_weight = float(alignment_shape_weight)
        self.components: dict[str, tuple[float, float]] = {}
        self.timings = ScorerTimings()
        self._prepared_refs = [
            prepare_reference(ref, use_colors=self.use_colors, color_ff=self.color_ff)
            for ref in self.reference_mols
        ]
        self._search = PoseSearch(
            self._prepared_refs,
            self.group_to_indices,
            self.alignment_shape_weight,
            self.use_colors,
            self.color_ff,
            refs_prepared=True,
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

    def _score_chunk(self, unique_smiles: list[str]) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        num_groups = len(self.group_to_indices)
        scores = np.zeros((len(unique_smiles), num_groups))
        by_id: dict[int, tuple[float, float]] = {}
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
                self.conformer_generator, RelaxingConformerGenerator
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
            relax_stats = getattr(self.conformer_generator, "last_relax_stats", None)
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

            if isinstance(relax_stats, dict) and relax_stats:
                rel_r = float(relax_stats.get("read_s", 0.0))
                rel_w = float(relax_stats.get("workers_s", 0.0))
                rel_wr = float(relax_stats.get("write_s", 0.0))
                rel_cpu = float(relax_stats.get("cpu_s", rel_w))
                rel_cmax = float(relax_stats.get("conf_max_s", 0.0))
            else:
                rel_s_raw = getattr(self.conformer_generator, "last_relax_s", None)
                rel_r, rel_w, rel_wr = 0.0, (float(rel_s_raw) if isinstance(rel_s_raw, (int, float)) else 0.0), 0.0
                rel_cpu = rel_w
                rel_cmax = 0.0

            t_read = time.perf_counter()
            conformers_by_mol = _group_conformers_by_mol(conf_file)
            sdf_read_s = time.perf_counter() - t_read

        n_confs = sum(len(confs) for confs in conformers_by_mol.values())
        self.timings.embed_workers_s += emb_w
        self.timings.embed_merge_s += emb_m
        self.timings.embed_cpu_s += emb_cpu
        self.timings.embed_shard_times.extend(emb_shards)
        self.timings.relax_read_s += rel_r
        self.timings.relax_workers_s += rel_w
        self.timings.relax_write_s += rel_wr
        self.timings.relax_cpu_s += rel_cpu
        if rel_cmax > 0.0:
            self.timings.relax_conf_maxes.append(rel_cmax)
        self.timings.sdf_read_s += sdf_read_s
        self.timings.n_unique += len(unique_smiles)
        self.timings.n_confs += n_confs
        self.timings.n_workers = worker_count

        if not conformers_by_mol:
            chunk_wall = time.perf_counter() - t_chunk
            known = emb_w + emb_m + rel_r + rel_w + rel_wr + sdf_read_s
            self.timings.rocs_overhead_s += max(0.0, chunk_wall - known)
            return scores, by_id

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
            results = [(mol_id, *self._search.best_timed(confs)) for mol_id, confs in tasks]
        rocs_workers_s = time.perf_counter() - t_rocs

        mol_times = [dt for _, _, dt, _ in results]
        n_timeouts = sum(1 for _, _, _, timed_out in results if timed_out)
        self.timings.rocs_workers_s += rocs_workers_s
        self.timings.rocs_cpu_s += sum(mol_times)
        self.timings.rocs_mol_times.extend(mol_times)
        self.timings.rocs_timeouts += n_timeouts

        for mol_id, groups, _, _ in results:
            for g_idx, (shape, colour) in enumerate(groups):
                scores[mol_id, g_idx] = shape + colour
            by_id[mol_id] = groups[0] if groups else NO_OVERLAY

        chunk_wall = time.perf_counter() - t_chunk
        known = emb_w + emb_m + rel_r + rel_w + rel_wr + sdf_read_s + rocs_workers_s
        self.timings.rocs_overhead_s += max(0.0, chunk_wall - known)
        return scores, by_id

    def getScores(self, mols: Any, frags: Any = None) -> np.ndarray:
        """Deduplicate once, score in memory-bounded chunks, and record shape/colour splits."""
        _ = frags
        num_groups = len(self.group_to_indices)
        if num_groups == 0:
            raise ValueError("No reference groups configured")
        self.components = {}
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

        all_components: dict[str, tuple[float, float]] = {}
        for start in range(0, len(unique), SCORE_CHUNK):
            piece = unique[start : start + SCORE_CHUNK]
            piece_scores, piece_comp = self._score_chunk(piece)
            for local_id, smi in enumerate(piece):
                all_components[smi] = piece_comp.get(local_id, NO_OVERLAY)
                for orig_idx in unique_to_original[start + local_id]:
                    scores[orig_idx] = piece_scores[local_id]
            if len(unique) > SCORE_CHUNK:
                gc.collect()
        self.components = all_components
        outer_wall = time.perf_counter() - t_outer
        inner_wall = self.timings.total_wall_s - before_wall
        self.timings.rocs_overhead_s += max(0.0, outer_wall - inner_wall)
        return scores

    def component_frame(self, smiles: list[str]) -> dict[str, list[float]]:
        """Aligned ``ShapeTanimoto`` and ``ColorTanimoto`` lists for ``smiles``."""
        found = [lookup_by_smiles(self.components, smi) or NO_OVERLAY for smi in smiles]
        return {
            "ShapeTanimoto": [shape for shape, _ in found],
            "ColorTanimoto": [colour for _, colour in found],
        }
