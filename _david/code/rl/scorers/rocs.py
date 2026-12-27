"""3D ROCS shape + colour combo scorer extending DrugEx's ``RDKitROCSScorer``."""

from __future__ import annotations

import gc
import logging
import math
import os
import tempfile
import weakref
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeAlign

from _david.code.rl.infra.parallel import (
    SCORE_CHUNK,
    _conforge_embed_one_isomer_mols,
    _embed_one_isomer_mols,
    build_embed_tasks,
    pool_can_run,
    resolve_workers,
    use_double_precision_pickling,
)
from _david.code.rl.scorers.conformers import (
    CONFORGEConformerGenerator,
    ETKDGConformerGenerator,
    stereo_smiles,
)
from drugex.training.scorers.parallel import (
    ScoreTimeout,
    mol_timeout,
    molecule_time_limit,
    pool_context,
)
from drugex.training.scorers.rocs_rdkit import (
    _AXIS_SIGN_FLIPS,
    _COLOR_FACTORY,
    _FAMILY_TO_COLOR,
    RDKitROCSScorer,
    _annotate_color_features,
    _canonicalize_conformer_inplace,
    _flip_conformer,
    _normalize_color_props,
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
#: RAM-safe SDF chunk cap for non-ETKDG fallback conformer generators.
FALLBACK_SDF_CHUNK = 1000
_T = TypeVar("_T")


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


_HAS_ALIGN_SHAPES_NO_NORM = hasattr(rdShapeAlign, "AlignShapes") and hasattr(
    rdShapeAlign.ShapeInputOptions(), "normalize"
)


def _shape_input_options(use_colors: bool) -> Any:
    """Build ``ShapeInputOptions`` with ``normalize=False`` so manual SO(3) flips stay intact."""
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = use_colors
    if hasattr(opts, "normalize"):
        opts.normalize = False
    return opts


def _normalize_color_props_fixed(
    mol: Chem.Mol, use_colors: bool, inject_color: bool, color_ff: str
) -> Chem.Mol:
    """Annotate ``PUBCHEM_PHARMACOPHORE_FEATURES`` with H-suppressed ``BaseFeatures.fdef``.

    RDKit's BSD-3 ``BaseFeatures.fdef`` defines ``Hydrophobe`` via ``[D3,D4]`` (explicit bond
    degree), assuming an H-suppressed graph. Evaluating it on H-retained conformers injects
    spurious hydrophobes on every aromatic ``cH`` and aliphatic ``CH2``/``CH3``. Perceiving on
    ``Chem.RemoveHs`` and mapping original 1-based heavy-atom indices back onto ``mol`` fixes
    the bug cleanly without modifying upstream ``drugex/``.
    """
    if mol is None:
        return mol
    # [AUDIT FLAG 2026-12-25] Unlicensed "oe_mills_dean" was removed from Config COLOR_FFS;
    # the != "oe_mills_dean" guard below is unreachable for active runs (kept only for historical replay).
    if use_colors and (inject_color or color_ff != "default") and color_ff != "oe_mills_dean":
        if _COLOR_FACTORY is None:
            if mol.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
                mol.ClearProp("PUBCHEM_PHARMACOPHORE_FEATURES")
            return mol
        tagged = Chem.Mol(mol)
        for atom in tagged.GetAtoms():
            atom.SetIntProp("_orig_idx", atom.GetIdx())
        heavy = Chem.RemoveHs(tagged)
        lines: list[str] = []
        for feat in _COLOR_FACTORY.GetFeaturesForMol(heavy):
            color = _FAMILY_TO_COLOR.get(feat.GetFamily())
            if color is None:
                continue
            ids = [
                str(heavy.GetAtomWithIdx(i).GetIntProp("_orig_idx") + 1)
                for i in feat.GetAtomIds()
            ]
            lines.append(f"{len(ids)} " + " ".join(ids) + f" {color}")
        mol.SetProp(
            "PUBCHEM_PHARMACOPHORE_FEATURES",
            f"{len(lines)}\n" + ("\n".join(lines) + "\n" if lines else ""),
        )
        return mol
    return _normalize_color_props(mol, use_colors, inject_color, color_ff)


def _canonicalize_conformer_deterministic(mol: Chem.Mol, conf_id: int) -> None:
    """Put one conformer into a unique right-handed inertial frame independent of input pose.

    Upstream ``_canonicalize_conformer_inplace`` aligns principal axes with ``det = +1``,
    leaving a 4-way proper eigenvector sign ambiguity ``(±1, ±1, ±1)`` that flips arbitrarily
    under rigid-body rotations. Because ``rdShapeAlign.AlignShapes`` (``pubchem-align3d``)
    perturbs orientations along world axes, rotating a reference conformer can flip its
    eigenvector signs and drift ``ComboT`` (measured up to ``0.388`` on ``Imatinib``).

    Resolving axis signs from intrinsic, pose-invariant heavy-atom odd moments across all
    three principal axes ``(x, y, z)`` (unweighted 3rd moment ``sum(u^3)``, falling back to
    atomic-number-weighted 1st/3rd moments ``sum(Z * u)`` / ``sum(Z * u^3)``) and enforcing
    ``fx * fy * fz == +1`` preserves ``det = +1`` (3D chirality intact) while mapping every
    rigid-body rotation/translation of an asymmetric, ``C_s``, or ``C_2v`` conformer to the
    identical frame (``~1e-14 A``), making ``pair_scores`` strictly rigid-body invariant for
    both query and reference. (Exact inertial eigenvalue degeneracy, e.g. ``D_6h`` / ``T_d``,
    retains an inherent ``SO(2)`` rotational symmetry in the degenerate subspace.)
    """
    _canonicalize_conformer_inplace(mol, conf_id)
    try:
        conf = mol.GetConformer(conf_id)
        pts = np.asarray(conf.GetPositions(), dtype=float)
        if pts.shape[0] < 3:
            return
        heavy_idx = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
        use_idx = heavy_idx if heavy_idx else list(range(pts.shape[0]))
        hpts = pts[use_idx]
        z_weights = np.asarray(
            [mol.GetAtomWithIdx(i).GetAtomicNum() for i in use_idx], dtype=float
        )

        def _axis_sign(col: np.ndarray) -> float | None:
            for moment in (
                float(np.sum(col**3)),
                float(np.sum(z_weights * col)),
                float(np.sum(z_weights * (col**3))),
            ):
                if abs(moment) > 1e-6:
                    return -1.0 if moment < 0.0 else 1.0
            return None

        sx = _axis_sign(hpts[:, 0])
        sy = _axis_sign(hpts[:, 1])
        sz = _axis_sign(hpts[:, 2])
        if sx is not None and sy is not None:
            fx, fy, fz = sx, sy, sx * sy
        elif sx is not None and sz is not None:
            fx, fz, fy = sx, sz, sx * sz
        elif sy is not None and sz is not None:
            fy, fz, fx = sy, sz, sy * sz
        elif sx is not None:
            fx, fy, fz = sx, sx, 1.0
        elif sy is not None:
            fx, fy, fz = sy, sy, 1.0
        elif sz is not None:
            fx, fy, fz = 1.0, sz, sz
        else:
            fx, fy, fz = 1.0, 1.0, 1.0

        if fx < 0.0 or fy < 0.0 or fz < 0.0:
            rdMolTransforms.TransformConformer(conf, np.diag([fx, fy, fz, 1.0]))
    except (RuntimeError, ValueError):  # pragma: no cover - degenerate conformer
        pass


def _prepare_query_mol_fixed(
    query_mol: Chem.Mol,
    use_colors: bool,
    inject_color: bool,
    color_ff: str,
    use_tversky: bool,
) -> list[tuple[int, list[Chem.Mol], float, float]]:
    """Pre-build canonicalized flipped probe copies and optional self-overlaps with fixed ``fdef``."""
    if query_mol is None or query_mol.GetNumConformers() == 0:
        return []
    query_work = Chem.Mol(query_mol)
    _normalize_color_props_fixed(query_work, use_colors, inject_color, color_ff)
    opts = _shape_input_options(use_colors) if use_tversky else None
    prepared: list[tuple[int, list[Chem.Mol], float, float]] = []
    for qc in query_work.GetConformers():
        qc_id = qc.GetId()
        probe_canon = Chem.Mol(query_work)
        _canonicalize_conformer_deterministic(probe_canon, qc_id)
        sov_q, sof_q = _self_overlaps(query_work, qc_id, opts) if use_tversky else (0.0, 0.0)
        flipped = [_flip_conformer(probe_canon, qc_id, signs) for signs in _AXIS_SIGN_FLIPS]
        prepared.append((qc_id, flipped, sov_q, sof_q))
    return prepared


def _prepare_ref_mol_no_norm(
    ref_mol: Chem.Mol, use_colors: bool, inject_color: bool, color_ff: str
) -> list[tuple[Any, float, float]]:
    """Build right-handed canonicalized ``ShapeInput`` tuples without RDKit re-normalization."""
    if ref_mol is None or ref_mol.GetNumConformers() == 0:
        return []
    ref_work = Chem.Mol(ref_mol)
    _normalize_color_props_fixed(ref_work, use_colors, inject_color, color_ff)
    for rc in ref_work.GetConformers():
        _canonicalize_conformer_deterministic(ref_work, rc.GetId())
    opts = _shape_input_options(use_colors) if _HAS_ALIGN_SHAPES_NO_NORM else rdShapeAlign.ShapeInputOptions()
    opts.useColors = use_colors
    return [
        (si, si.sov, si.sof)
        for rc in ref_work.GetConformers()
        for si in (rdShapeAlign.PrepareConformer(ref_work, rc.GetId(), opts),)
    ]


def prepare_reference(
    reference: Chem.Mol, *, use_colors: bool = True, color_ff: str = "fdef"
) -> Chem.Mol:
    """Return a canonicalized, pharmacophore-annotated copy of ``reference``."""
    prepared = Chem.Mol(reference)
    _normalize_color_props_fixed(prepared, use_colors, False, color_ff)
    for conf in prepared.GetConformers():
        _canonicalize_conformer_deterministic(prepared, conf.GetId())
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

    Maximizes ``combo_score(shape_tvr, color_tvr, shape_weight, color_weight)`` over all conformer
    pairs and RDKit #8513 inertial-axis flips using pre-built ``rdShapeAlign.ShapeInput`` references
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
        else _prepare_ref_mol_no_norm(reference, use_colors, False, color_ff)
    )
    prep_query = (
        _prepared_query
        if _prepared_query is not None
        else _prepare_query_mol_fixed(query, use_colors, False, color_ff, need_tvr)
    )
    if not prep_query or not prep_ref:
        return NO_OVERLAY_QUAD

    probe_opts = _shape_input_options(use_colors) if _HAS_ALIGN_SHAPES_NO_NORM else None
    best, best_total = NO_OVERLAY_QUAD, 0.0
    for q_cid, flipped_mols, sov_q, sof_q in prep_query:
        for ref_si, sov_r, sof_r in prep_ref:
            for flipped_mol in flipped_mols:
                try:
                    if _HAS_ALIGN_SHAPES_NO_NORM:
                        # Fresh ShapeInput per alignment because AlignShapes mutates probe_si in place.
                        probe_si = rdShapeAlign.PrepareConformer(flipped_mol, q_cid, probe_opts)
                        shape_raw, colour_raw, _ = rdShapeAlign.AlignShapes(
                            ref_si, probe_si, opt_param=opt_param
                        )
                        shape_tan, colour_tan = float(shape_raw), float(colour_raw)
                    else:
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
            _prepare_ref_mol_no_norm(ref, self.use_colors, self.inject_color, self.color_ff)
            for ref in self.references
        ]

    def best_with_stereo(
        self,
        conformers: list[Chem.Mol],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> tuple[list[tuple[float, float, float, float]], str, bool]:
        """Return ``(group_quads, best_stereo_smiles, timed_out)`` within the per-molecule timeout."""
        try:
            refs_si = self.build_prepared_refs() if prepared_refs is None else prepared_refs
            with molecule_time_limit(mol_timeout()):
                paired = [
                    self._best_of_group(conformers, indices, prepared_refs=refs_si)
                    for indices in self.groups
                ]
            quads = [quad for quad, _ in paired]
            stereo = paired[0][1] if paired else ""
            return quads, stereo, False
        except ScoreTimeout as error:
            logger.warning(f"scoring timed out for one molecule ({error}); scored 0.0")
            return [NO_OVERLAY_QUAD for _ in self.groups], "", True
        except (RuntimeError, ValueError, AttributeError, TypeError) as error:
            logger.warning(f"scoring failed for one molecule ({error}); scored 0.0")
            return [NO_OVERLAY_QUAD for _ in self.groups], "", False

    def best(
        self,
        conformers: list[Chem.Mol],
        *,
        prepared_refs: list[list[tuple[Any, float, float]]] | None = None,
    ) -> list[tuple[float, float, float, float]]:
        """Best ``(shape_tan, colour_tan, shape_tvr, colour_tvr)`` per reference group."""
        return self.best_with_stereo(conformers, prepared_refs=prepared_refs)[0]

    def _best_of_group(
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
            prep_q = _prepare_query_mol_fixed(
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
        return best, stereo_smiles(win_mol)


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
) -> tuple[int, list[tuple[float, float, float, float]], str, bool]:
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_id, conformers = task
    groups, stereo, timed_out = _SEARCH.best_with_stereo(conformers, prepared_refs=_PREPARED_REFS)
    return mol_id, groups, stereo, timed_out


def _worker_embed_and_score(
    task: tuple[int, int, Chem.Mol, int, int],
) -> tuple[int, int, bool, list[tuple[float, float, float, float]], str, bool]:
    """Embed one stereoisomer with ETKDGv3 and score its conformers in-memory against ``_PREPARED_REFS``."""
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_idx, iso_idx, confs = _embed_one_isomer_mols(task)
    if not confs:
        return mol_idx, iso_idx, False, [], "", False
    groups, stereo, timed_out = _SEARCH.best_with_stereo(confs, prepared_refs=_PREPARED_REFS)
    return mol_idx, iso_idx, True, groups, stereo, timed_out


def _worker_conforge_and_score(
    task: tuple[int, int, Chem.Mol, int, int],
) -> tuple[int, int, bool, list[tuple[float, float, float, float]], str, bool, int, bool]:
    """Generate CONFORGE Systematic Best conformers for one isomer and score them in memory.

    Per-isomer CONFORGE ``timeout`` (protocol cap, matching ETKDGv3) drops partial conformers and
    scores that isomer ``0.0`` without wiping valid sibling stereoisomers or blocking prior-cache
    publication; only ROCS ``SIGALRM`` ``ScoreTimeout`` sets the molecule-level ``timed_out`` flag.
    """
    if _SEARCH is None:
        raise RuntimeError("ROCS worker pool was not initialized")
    mol_idx, iso_idx, confs, status, cf_timeout = _conforge_embed_one_isomer_mols(task)
    if not confs:
        return mol_idx, iso_idx, False, [], "", False, status, cf_timeout
    groups, stereo, rocs_timeout = _SEARCH.best_with_stereo(confs, prepared_refs=_PREPARED_REFS)
    return mol_idx, iso_idx, True, groups, stereo, rocs_timeout, status, cf_timeout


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
        self._score_cache: dict[
            str, tuple[np.ndarray, tuple[float, float], tuple[float, float], str]
        ] = {}
        self._last_chunk_timeouts: set[int] = set()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.conforge_stats: dict[str, Any] = {
            "isomers_total": 0,
            "zero_conf_fails": 0,
            "timeouts": 0,
            "status_counts": {},
        }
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
        self._prepared_refs = self._search.build_prepared_refs()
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

    def close(self, *, terminate: bool = False) -> None:
        """Close (or terminate on abnormal exit) any persistent worker pool owned by this scorer."""
        pool, finalizer = self._pool, self._pool_finalizer
        self._pool = None
        self._pool_workers = 0
        self._pool_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        if pool is not None:
            _shutdown_pool(pool, terminate=terminate)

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

    def _merge_isomer_results(
        self,
        results: list[tuple[int, int, bool, list[tuple[float, float, float, float]], str, bool]],
        *,
        num_mols: int,
        num_groups: int,
    ) -> tuple[
        np.ndarray,
        dict[int, tuple[float, float]],
        dict[int, tuple[float, float]],
        dict[int, str],
    ]:
        scores = np.zeros((num_mols, num_groups))
        by_id_tan: dict[int, tuple[float, float]] = {}
        by_id_tvr: dict[int, tuple[float, float]] = {}
        by_id_stereo: dict[int, str] = {}
        timeouts: set[int] = set()

        by_mol: dict[int, list[tuple[int, int, bool, list[tuple[float, float, float, float]], str, bool]]] = defaultdict(list)
        for item in sorted(results, key=lambda row: (row[0], row[1])):
            by_mol[item[0]].append(item)

        for mol_idx, mol_results in by_mol.items():
            if any(timed_out for _, _, _, _, _, timed_out in mol_results):
                timeouts.add(mol_idx)
                by_id_tan[mol_idx] = NO_OVERLAY
                by_id_tvr[mol_idx] = NO_OVERLAY
                by_id_stereo[mol_idx] = ""
                continue
            if not any(has_confs for _, _, has_confs, _, _, _ in mol_results):
                continue
            for g_idx in range(num_groups):
                best_quad = NO_OVERLAY_QUAD
                best_total = 0.0
                best_stereo = ""
                first_stereo = ""
                for _, _, has_confs, groups, stereo, _ in mol_results:
                    if not has_confs or g_idx >= len(groups):
                        continue
                    if g_idx == 0 and not first_stereo and stereo:
                        first_stereo = stereo
                    quad = groups[g_idx]
                    total = combo_score(
                        quad[2],
                        quad[3],
                        shape_weight=self.shape_weight,
                        color_weight=self.color_weight,
                    )
                    if total > best_total:
                        best_quad, best_total = quad, total
                        if g_idx == 0:
                            best_stereo = stereo
                scores[mol_idx, g_idx] = best_total
                if g_idx == 0:
                    by_id_tan[mol_idx] = (best_quad[0], best_quad[1])
                    by_id_tvr[mol_idx] = (best_quad[2], best_quad[3])
                    by_id_stereo[mol_idx] = best_stereo or first_stereo

        self._last_chunk_timeouts = timeouts
        return scores, by_id_tan, by_id_tvr, by_id_stereo

    def _score_chunk_fused(
        self,
        unique_smiles: list[str],
        *,
        worker_count: int,
        active_pool: Any,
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
        self._last_chunk_timeouts = set()

        native_kwargs = self.conformer_generator._native_kwargs()
        if active_pool is not None:
            try:
                embed_tasks = build_embed_tasks(
                    unique_smiles, native_kwargs, worker_count=worker_count, pool=active_pool
                )
            except (KeyboardInterrupt, SystemExit):
                self._abort_pool()
                raise
            except Exception as error:
                self._abort_pool()
                logger.error(f"parallel ROCS failed ({error}); aborting")
                raise RuntimeError(f"parallel ROCS failed: {error}") from error
        else:
            embed_tasks = build_embed_tasks(
                unique_smiles, native_kwargs, worker_count=worker_count, pool=None
            )

        if not embed_tasks:
            return scores, by_id_tan, by_id_tvr, by_id_stereo

        n_embeddable = len({task[0] for task in embed_tasks})
        use_conforge = type(self.conformer_generator) is CONFORGEConformerGenerator
        if use_conforge:
            if active_pool is not None:
                try:
                    raw_cf = active_pool.map(_worker_conforge_and_score, embed_tasks, chunksize=1)
                except (KeyboardInterrupt, SystemExit):
                    self._abort_pool()
                    raise
                except Exception as error:
                    self._abort_pool()
                    logger.error(f"parallel ROCS failed ({error}); aborting")
                    raise RuntimeError(f"parallel ROCS failed: {error}") from error
            else:
                raw_cf = []
                for task in embed_tasks:
                    mol_idx, iso_idx, confs, status, cf_timeout = _conforge_embed_one_isomer_mols(
                        task
                    )
                    if not confs:
                        raw_cf.append(
                            (mol_idx, iso_idx, False, [], "", False, status, cf_timeout)
                        )
                        continue
                    groups, stereo, rocs_timeout = self._search.best_with_stereo(
                        confs, prepared_refs=self._prepared_refs
                    )
                    raw_cf.append(
                        (mol_idx, iso_idx, True, groups, stereo, rocs_timeout, status, cf_timeout)
                    )
            chunk_zero = 0
            chunk_to = 0
            status_counts: dict[str, int] = self.conforge_stats["status_counts"]
            results = []
            for (
                mol_idx,
                iso_idx,
                has_confs,
                groups,
                stereo,
                timed_out,
                status,
                cf_timeout,
            ) in raw_cf:
                self.conforge_stats["isomers_total"] += 1
                skey = str(status)
                status_counts[skey] = status_counts.get(skey, 0) + 1
                if not has_confs:
                    chunk_zero += 1
                    self.conforge_stats["zero_conf_fails"] += 1
                if cf_timeout:
                    chunk_to += 1
                    self.conforge_stats["timeouts"] += 1
                results.append((mol_idx, iso_idx, has_confs, groups, stereo, timed_out))
            if chunk_zero or chunk_to:
                logger.info(
                    f"CONFORGE chunk telemetry: isomers={len(raw_cf)} "
                    f"zero_conf={chunk_zero} timeouts={chunk_to}"
                )
        elif active_pool is not None:
            try:
                results = active_pool.map(_worker_embed_and_score, embed_tasks, chunksize=1)
            except (KeyboardInterrupt, SystemExit):
                self._abort_pool()
                raise
            except Exception as error:
                self._abort_pool()
                logger.error(f"parallel ROCS failed ({error}); aborting")
                raise RuntimeError(f"parallel ROCS failed: {error}") from error
        else:
            results = []
            for task in embed_tasks:
                mol_idx, iso_idx, confs = _embed_one_isomer_mols(task)
                if not confs:
                    results.append((mol_idx, iso_idx, False, [], "", False))
                    continue
                groups, stereo, timed_out = self._search.best_with_stereo(
                    confs, prepared_refs=self._prepared_refs
                )
                results.append((mol_idx, iso_idx, True, groups, stereo, timed_out))

        if not any(has_confs for _, _, has_confs, _, _, _ in results):
            if n_embeddable >= 10:
                msg = f"conformer generation produced no output for {n_embeddable} embeddable molecule(s)"
                logger.error(msg)
                raise RuntimeError(msg)
            logger.warning(f"conformer generation produced no output for {n_embeddable} molecule(s); shape scores will be 0.0")
            return scores, by_id_tan, by_id_tvr, by_id_stereo

        return self._merge_isomer_results(
            results, num_mols=len(unique_smiles), num_groups=num_groups
        )

    def _score_chunk_sdf(
        self,
        unique_smiles: list[str],
        *,
        active_pool: Any,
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
        all_timeouts: set[int] = set()

        for offset in range(0, len(unique_smiles), FALLBACK_SDF_CHUNK):
            sub_smiles = unique_smiles[offset : offset + FALLBACK_SDF_CHUNK]
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
                if active_pool is not None and isinstance(
                    self.conformer_generator, (ETKDGConformerGenerator, CONFORGEConformerGenerator)
                ):
                    try:
                        conf_file = self.conformer_generator.genConformers(
                            sub_smiles, tmpdir, pool=active_pool
                        )
                    except BaseException:
                        self._abort_pool()
                        raise
                else:
                    conf_file = self.conformer_generator.genConformers(sub_smiles, tmpdir)
                conformers_by_mol = _group_conformers_by_mol(conf_file)

            if not conformers_by_mol:
                continue

            tasks = [(mol_id, conformers_by_mol.get(mol_id, [])) for mol_id in range(len(sub_smiles))]
            if active_pool is not None:
                tasks_lpt = sorted(tasks, key=lambda item: len(item[1]), reverse=True)
                try:
                    results = active_pool.map(_worker_score, tasks_lpt, chunksize=1)
                except (KeyboardInterrupt, SystemExit):
                    self._abort_pool()
                    raise
                except Exception as error:
                    self._abort_pool()
                    logger.error(f"parallel ROCS failed ({error}); aborting")
                    raise RuntimeError(f"parallel ROCS failed: {error}") from error
            else:
                results = [
                    (mol_id, *self._search.best_with_stereo(confs, prepared_refs=self._prepared_refs))
                    for mol_id, confs in tasks
                ]

            for local_id, groups, stereo, timed_out in results:
                mol_id = offset + local_id
                if timed_out:
                    all_timeouts.add(mol_id)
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

        self._last_chunk_timeouts = all_timeouts
        return scores, by_id_tan, by_id_tvr, by_id_stereo

    def _score_chunk(
        self, unique_smiles: list[str]
    ) -> tuple[
        np.ndarray,
        dict[int, tuple[float, float]],
        dict[int, tuple[float, float]],
        dict[int, str],
    ]:
        worker_count = resolve_workers(self.n_jobs)
        use_pool = pool_can_run(worker_count, len(unique_smiles), min_items=8)
        active_pool = None
        if use_pool:
            try:
                active_pool = self._acquire_pool(worker_count)
            except Exception as error:
                self._abort_pool()
                logger.error(f"parallel ROCS pool startup failed ({error}); aborting")
                raise RuntimeError(f"parallel ROCS pool startup failed: {error}") from error

        if type(self.conformer_generator) in (ETKDGConformerGenerator, CONFORGEConformerGenerator):
            return self._score_chunk_fused(
                unique_smiles, worker_count=worker_count, active_pool=active_pool
            )
        return self._score_chunk_sdf(unique_smiles, active_pool=active_pool)

    def getScores(self, mols: Any, frags: Any = None) -> np.ndarray:
        """Deduplicate once, score in memory-bounded chunks, and record shape/colour/stereo splits."""
        _ = frags
        num_groups = len(self.group_to_indices)
        if num_groups == 0:
            raise ValueError("No reference groups configured")
        self.components = {}
        self.tversky_components = {}
        self.best_stereo = {}
        self._last_chunk_timeouts = set()
        if not mols:
            return np.zeros((0, num_groups))

        smiles_list = self._convert_to_smiles(mols)
        unique, unique_to_original = self._deduplicate_smiles(smiles_list)
        scores = np.zeros((len(mols), num_groups))
        if not unique:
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

        all_timeouts: set[int] = set()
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
            all_timeouts.update(piece_pairs[local_id][0] for local_id in timed_out)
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
        self._last_chunk_timeouts = all_timeouts
        self.components = all_tan
        self.tversky_components = all_tvr
        self.best_stereo = all_stereo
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
