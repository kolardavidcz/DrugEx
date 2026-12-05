"""3D ROCS shape + colour TanimotoCombo scorer extending DrugEx's RDKitROCSScorer."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdShapeAlign

from _david.code.rl.parallel import SCORE_CHUNK, pool_can_run, resolve_workers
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

    def best(self, conformers: list[Chem.Mol]) -> list[tuple[float, float]]:
        """Best ``(shape, colour)`` per reference group within the per-molecule time limit."""
        try:
            with molecule_time_limit(mol_timeout()):
                return [self._best_of_group(conformers, indices) for indices in self.groups]
        except (ScoreTimeout, RuntimeError, ValueError, AttributeError, TypeError) as error:
            logger.warning("scoring failed for one molecule (%s); scored 0.0", error)
            return [NO_OVERLAY for _ in self.groups]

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


def _worker_init(search: PoseSearch) -> None:
    global _SEARCH
    _SEARCH = search


def _worker_score(task: tuple[int, list[Chem.Mol]]) -> tuple[int, list[tuple[float, float]]]:
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_id, conformers = task
    return mol_id, _SEARCH.best(conformers)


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
        self._prepared_refs = [
            prepare_reference(ref, use_colors=self.use_colors, color_ff=self.color_ff)
            for ref in self.reference_mols
        ]

    def _score_chunk(self, unique_smiles: list[str]) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        num_groups = len(self.group_to_indices)
        scores = np.zeros((len(unique_smiles), num_groups))
        by_id: dict[int, tuple[float, float]] = {}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            conf_file = self.conformer_generator.genConformers(unique_smiles, tmpdir)
            conformers_by_mol = _group_conformers_by_mol(conf_file)

        if not conformers_by_mol:
            return scores, by_id

        search = PoseSearch(
            self._prepared_refs,
            self.group_to_indices,
            self.alignment_shape_weight,
            self.use_colors,
            self.color_ff,
            refs_prepared=True,
        )
        tasks = [(mol_id, conformers_by_mol.get(mol_id, [])) for mol_id in range(len(unique_smiles))]
        worker_count = resolve_workers(self.n_jobs)
        if pool_can_run(worker_count, len(unique_smiles), min_items=8):
            try:
                with pool_context().Pool(worker_count, _worker_init, (search,)) as pool:
                    results = pool.map(_worker_score, tasks)
            except Exception as error:
                logger.error("parallel ROCS failed (%s); aborting", error)
                raise RuntimeError(f"parallel ROCS failed: {error}") from error
        else:
            results = [(mol_id, search.best(confs)) for mol_id, confs in tasks]

        for mol_id, groups in results:
            for g_idx, (shape, colour) in enumerate(groups):
                scores[mol_id, g_idx] = shape + colour
            by_id[mol_id] = groups[0] if groups else NO_OVERLAY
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

        smiles_list = self._convert_to_smiles(mols)
        unique, unique_to_original = self._deduplicate_smiles(smiles_list)
        scores = np.zeros((len(mols), num_groups))
        if not unique:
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
        return scores

    def component_frame(self, smiles: list[str]) -> dict[str, list[float]]:
        """Aligned ``ShapeTanimoto`` and ``ColorTanimoto`` lists for ``smiles``."""
        found = [lookup_by_smiles(self.components, smi) or NO_OVERLAY for smi in smiles]
        return {
            "ShapeTanimoto": [shape for shape, _ in found],
            "ColorTanimoto": [colour for _, colour in found],
        }
