"""Receptor-free 3D multi-template alignment, Shape+Color ROCS, and qualitative PyMOL 3D-SAR overlays.

Implements two complementary, receptor-free 3D ligand-based modules for human NMNAT2
(``UniProt Q9BZQ4``, 0 experimental PDBs) using pure RDKit + NumPy:

1. **Multi-template 3D Shape+Color ROCS scoring (``NMNAT2Scorer3D``):**
   - Canonical ``K=4`` pure-``ETKDGv3`` Taylor-Butina ``EGCG`` bank scored with BOTH symmetric
     1:1 ``TanimotoCombo`` (``[0, 2]``) and asymmetric candidate-fit ``TverskyCombo``
     (``alpha=0.2, beta=0.8`` on reference vs. candidate so compact drug-like hops are not
     penalized against 458 Da EGCG).
   - ``Cuřínová 2026 SI §1.6`` ``FieldTemplater`` triad (``CUR_4g``, ``CUR_R-4b``, ``WO_Ex66 [7c]``)
     plus diverse non-THQ active/potent scaffolds (``WO_Ex73`` tetrahydroquinoline,
     ``WO_Ex23 [C38]`` & ``WO_Ex52 [C40]`` benzomorpholines), all pose-invariantly aligned into
     ``CUR_4g``'s frame via ``rdShapeAlign.AlignShapes`` (``normalize=False``) with RDKit #8513 axis-sign flips.
   - Supports strict Leave-Template-Out exclusion (``exclude_template_ids``) for leak-free
     retrospective benchmarking.
2. **Qualitative PyMOL 3D-SAR visual-overlay generator (``NMNAT2FieldMap`` + ``export_pymol_3dsar``):**
   - **Qualitative visual inspection ONLY** (never used as a quantitative ranking score):
     exports ``1.0 Å`` Gaussian ``.cube`` grids of hydrophobic/aromatic density, H-bond donor
     density, inactive steric exclusion, and exterior-surface MMFF94 electrostatic difference
     (masking the van der Waals interior ``r < 2.0 Å``) alongside aligned templates and finalists.

*(Note: ``Pharm3D`` / ``ConsensusPharmacophore`` was retired after adversarial validation showed
feature-count bias ``r = +0.67`` and sub-random de-leaked enrichment ``AUC 0.30–0.48``.)*
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import (
    AllChem,
    rdForceFieldHelpers,
    rdMolChemicalFeatures,
    rdMolTransforms,
    rdShapeAlign,
)
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from _david.code.rl.config import PROJECT_ROOT, Config
from _david.code.rl.scorers.conformers import build_reference, stereo_smiles
from _david.code.rl.scorers.rocs import (
    _AXIS_SIGN_FLIPS,
    _canonicalize_conformer_deterministic,
    _flip_conformer,
    _normalize_color_props_fixed,
    pair_scores,
    prepare_reference,
)

logger = logging.getLogger(__name__)

CURATED_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
CACHE_DIR = PROJECT_ROOT / "_david" / "data" / "cache" / "references"
TEMPLATES_SDF = CACHE_DIR / "nmnat2_3dsar_templates.sdf"
ALIGNED_104_SDF = CACHE_DIR / "nmnat2_aligned_104.sdf"
EGCG_BANK_SDF = CACHE_DIR / "common_3d_ruler_egcg_butina_k4_etkdg.sdf"

#: Canonical Cuřínová 2026 SI §1.6 FieldTemplater triad (CUR_4g = coordinate-frame anchor).
THQ_TRIAD_IDS: tuple[str, ...] = ("CUR_4g", "CUR_R-4b", "WO_Ex66")
#: Diverse non-THQ active/potent scaffolds (THQ-line + benzomorpholines).
NON_THQ_TEMPLATE_IDS: tuple[str, ...] = ("WO_Ex73", "WO_Ex23", "WO_Ex52")
ALL_TEMPLATE_IDS: tuple[str, ...] = THQ_TRIAD_IDS + NON_THQ_TEMPLATE_IDS

PHARM_FAMILIES: tuple[str, ...] = ("Donor", "Acceptor", "Aromatic", "Hydrophobe")
_BOHR_PER_ANGSTROM = 1.8897259886
_FDEF_FACTORY: Any | None = None


def get_feature_factory() -> Any:
    """Return cached RDKit ``BaseFeatures.fdef`` pharmacophore feature factory."""
    global _FDEF_FACTORY
    if _FDEF_FACTORY is None:
        fdef_path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FDEF_FACTORY = rdMolChemicalFeatures.BuildFeatureFactory(fdef_path)
    return _FDEF_FACTORY


def smiles_seed(smiles: str) -> int:
    """Deterministic 31-bit integer seed derived from canonical SMILES (independent of list order)."""
    mol = Chem.MolFromSmiles(smiles)
    key = Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else smiles.strip()
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def embed_etkdg(
    smiles: str,
    *,
    n_confs: int = 15,
    seed: int | None = None,
    prune_rms: float = 0.5,
    enumerate_stereo: bool = True,
    max_isomers: int = 4,
) -> Chem.Mol | None:
    """Embed up to ``~n_confs`` deterministic pure-``ETKDGv3`` conformers (heavy atoms only).

    When ``enumerate_stereo=True`` and ``n_confs > 1`` on an input with unassigned chiral centers
    (e.g., ``Papyrus05.5`` RNN outputs lacking ``@``/``@@`` tokens), enumerates up to ``max_isomers``
    stereoisomers and equalizes the conformer budget across isomers (``ceil(n_confs / n_isomers)``
    each) so every stereoisomer is sampled fairly without ``4x`` extreme-value inflation (Kim 2012).
    Heavy-atom conformers are merged into one ``Chem.Mol`` with cleared chiral tags so downstream
    ``stereo_smiles(aligned_pose)`` recovers the exact winning ``(R)/(S)`` stereoisomer from 3D.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    use_seed = smiles_seed(smiles) if seed is None else int(seed)

    def _embed_single_isomer(iso_mol: Chem.Mol, count: int, iso_seed: int) -> Chem.Mol | None:
        mol_h = Chem.AddHs(iso_mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(iso_seed) & 0x7FFFFFFF
        params.numThreads = 1
        params.pruneRmsThresh = prune_rms
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=count, params=params))
        if not cids:
            params.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, count // 2), params=params))
        if not cids:
            return None
        return Chem.RemoveHs(mol_h)

    has_unassigned = any(
        ch == "?" for _, ch in Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    )
    if enumerate_stereo and n_confs > 1 and has_unassigned:
        iso_opts = StereoEnumerationOptions(
            tryEmbedding=False,
            unique=True,
            onlyUnassigned=True,
            maxIsomers=max(1, int(max_isomers)),
        )
        isomers = list(EnumerateStereoisomers(mol, options=iso_opts))
        if len(isomers) > 1:
            per_iso = max(1, math.ceil(n_confs / len(isomers)))
            combined = Chem.Mol(mol)
            for atom in combined.GetAtoms():
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            for idx, iso in enumerate(isomers):
                embedded = _embed_single_isomer(iso, per_iso, use_seed + idx * 1009)
                if embedded is None:
                    continue
                for conf in embedded.GetConformers():
                    combined.AddConformer(Chem.Conformer(conf), assignId=True)
            if combined.GetNumConformers() > 0:
                return combined

    return _embed_single_isomer(mol, n_confs, use_seed)


def _prepare_shape_input(mol: Chem.Mol, conf_id: int = 0) -> Any:
    """Canonicalize inertial frame, annotate ``fdef`` color features, and build ``ShapeInput``."""
    copy = Chem.Mol(mol)
    _canonicalize_conformer_deterministic(copy, conf_id)
    _normalize_color_props_fixed(copy, True, False, "fdef")
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if hasattr(opts, "normalize"):
        opts.normalize = False
    return rdShapeAlign.PrepareConformer(copy, conf_id, opts)


def align_best_conformer(
    query_mol: Chem.Mol,
    ref_shape: Any,
    *,
    opt_param: float = 0.5,
) -> tuple[Chem.Mol, float, float, float]:
    """Align every conformer (+ 4 RDKit #8513 axis-sign flips) onto ``ref_shape``.

    Returns ``(aligned_single_conf_mol, combo, shape, color)`` where
    ``aligned_single_conf_mol.GetNumConformers() == 1`` and ``confId == 0`` holds the
    winning aligned 3D pose in ``ref_shape``'s coordinate frame.
    """
    best_combo = -1.0
    best_shape = 0.0
    best_color = 0.0
    best_mol: Chem.Mol | None = None

    use_align_shapes = hasattr(rdShapeAlign, "AlignShapes") and hasattr(
        rdShapeAlign.ShapeInputOptions(), "normalize"
    )
    probe_opts = rdShapeAlign.ShapeInputOptions()
    probe_opts.useColors = True
    if hasattr(probe_opts, "normalize"):
        probe_opts.normalize = False

    base = Chem.Mol(query_mol)

    for conf in base.GetConformers():
        cid = conf.GetId()
        canon_mol = Chem.Mol(base, True)  # quickCopy=True strips conformers & props
        canon_mol.AddConformer(Chem.Conformer(base.GetConformer(cid)), assignId=True)
        _normalize_color_props_fixed(canon_mol, True, False, "fdef")
        _canonicalize_conformer_deterministic(canon_mol, 0)

        for signs in _AXIS_SIGN_FLIPS:
            probe = _flip_conformer(canon_mol, 0, signs) if signs != (1, 1, 1) else Chem.Mol(canon_mol)
            try:
                if use_align_shapes:
                    probe_si = rdShapeAlign.PrepareConformer(probe, 0, probe_opts)
                    shape_s, color_s, xform = rdShapeAlign.AlignShapes(
                        ref_shape, probe_si, opt_param=opt_param
                    )
                    mat = np.eye(4, dtype=float)
                    mat[:3, :3] = np.asarray(xform[:9], dtype=float).reshape(3, 3)
                    mat[:3, 3] = np.asarray(xform[9:12], dtype=float)
                    rdMolTransforms.TransformConformer(probe.GetConformer(0), mat)
                else:
                    shape_s, color_s = rdShapeAlign.AlignMol(
                        ref_shape,
                        probe,
                        probeConfId=0,
                        useColors=True,
                        opt_param=opt_param,
                        applyRefShift=True,
                    )
            except (RuntimeError, ValueError, TypeError):
                continue
            combo = float(shape_s) + float(color_s)
            if combo > best_combo:
                best_combo = combo
                best_shape = float(shape_s)
                best_color = float(color_s)
                single = Chem.Mol(probe, True)  # quickCopy=True ensures exactly 1 aligned conformer at confId=0
                single.AddConformer(Chem.Conformer(probe.GetConformer(0)), assignId=True)
                best_mol = single

    if best_mol is None:
        raise ValueError("query_mol has no conformers that could be aligned")
    return best_mol, best_combo, best_shape, best_color


def load_curated_records(tsv_path: Path = CURATED_TSV) -> list[dict[str, str]]:
    """Load the curated NMNAT2 EGCG-analog dataset TSV."""
    with tsv_path.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_egcg_bank() -> Chem.Mol:
    """Load (or build) the canonical ``K=4`` pure-``ETKDGv3`` Taylor-Butina EGCG reference bank."""
    mols: list[Chem.Mol] = []
    if EGCG_BANK_SDF.exists():
        suppl = Chem.SDMolSupplier(str(EGCG_BANK_SDF), removeHs=True)
        mols = [m for m in suppl if m is not None]
    if not mols:
        cfg = Config(
            conformer_engine="ETKDGv3",
            reference_selection="butina_rmsd_pred",
            reference_conformers=4,
        )
        EGCG_BANK_SDF.parent.mkdir(parents=True, exist_ok=True)
        mols = build_reference(cfg, EGCG_BANK_SDF)
        mols = [Chem.RemoveHs(m) for m in mols if m is not None]
    if not mols:
        raise RuntimeError("Failed to load or build EGCG K=4 reference bank")
    bank = Chem.Mol(mols[0], True)
    for m in mols:
        bank.AddConformer(Chem.Conformer(m.GetConformer(0)), assignId=True)
    return prepare_reference(bank, use_colors=True, color_ff="fdef")


def build_or_load_templates(
    *,
    force_rebuild: bool = False,
    tsv_path: Path = CURATED_TSV,
    cache_path: Path = TEMPLATES_SDF,
) -> dict[str, Chem.Mol]:
    """Build or load the 6 NMNAT2 3D-SAR templates aligned in ``CUR_4g``'s canonical frame."""
    if cache_path.exists() and not force_rebuild:
        suppl = Chem.SDMolSupplier(str(cache_path), removeHs=True)
        loaded: dict[str, Chem.Mol] = {}
        for mol in suppl:
            if mol is not None and mol.HasProp("_Name"):
                loaded[mol.GetProp("_Name")] = mol
        if all(tid in loaded for tid in ALL_TEMPLATE_IDS):
            return loaded

    records = {r["compound_id"]: r for r in load_curated_records(tsv_path)}
    anchor_id = THQ_TRIAD_IDS[0]
    anchor_multi = embed_etkdg(records[anchor_id]["canonical_smiles"], n_confs=20)
    if anchor_multi is None:
        raise RuntimeError(f"Failed to embed anchor template {anchor_id}")

    anchor = Chem.Mol(anchor_multi, True)  # quickCopy=True -> exactly 1 conformer at confId=0
    anchor.AddConformer(Chem.Conformer(anchor_multi.GetConformer(0)), assignId=True)
    _canonicalize_conformer_deterministic(anchor, 0)
    anchor.SetProp("_Name", anchor_id)
    anchor.SetProp("scaffold_family", records[anchor_id]["scaffold_family"])
    anchor_shape = _prepare_shape_input(anchor, conf_id=0)

    templates: dict[str, Chem.Mol] = {anchor_id: anchor}
    for tid in ALL_TEMPLATE_IDS[1:]:
        multi = embed_etkdg(records[tid]["canonical_smiles"], n_confs=20)
        if multi is None:
            raise RuntimeError(f"Failed to embed template {tid}")
        aligned, combo, shape_s, color_s = align_best_conformer(multi, anchor_shape, opt_param=0.5)
        aligned.SetProp("_Name", tid)
        aligned.SetProp("scaffold_family", records[tid]["scaffold_family"])
        aligned.SetProp("align_combo_to_anchor", f"{combo:.4f}")
        aligned.SetProp("align_shape_to_anchor", f"{shape_s:.4f}")
        aligned.SetProp("align_color_to_anchor", f"{color_s:.4f}")
        templates[tid] = aligned
        logger.info(
            f"Aligned template {tid} -> {anchor_id}: combo={combo:.4f} (shape={shape_s:.4f}, color={color_s:.4f})"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(cache_path))
    for tid in ALL_TEMPLATE_IDS:
        writer.write(templates[tid])
    writer.close()
    return templates


def build_or_load_aligned_cohort(
    templates: dict[str, Chem.Mol],
    *,
    force_rebuild: bool = False,
    n_confs: int = 15,
    tsv_path: Path = CURATED_TSV,
    cache_path: Path = ALIGNED_104_SDF,
) -> list[tuple[dict[str, str], Chem.Mol]]:
    """Align all tested non-EGCG NMNAT2 compounds into ``CUR_4g``'s frame (for PyMOL overlays)."""
    records = [r for r in load_curated_records(tsv_path) if r["is_tested"] == "1" and r["is_egcg"] != "1"]
    by_id = {r["compound_id"]: r for r in records}

    if cache_path.exists() and not force_rebuild:
        suppl = Chem.SDMolSupplier(str(cache_path), removeHs=True)
        cached: dict[str, Chem.Mol] = {}
        for mol in suppl:
            if mol is not None and mol.HasProp("_Name"):
                cached[mol.GetProp("_Name")] = mol
        if len(cached) == len(records) and all(cid in cached for cid in by_id):
            return [(r, cached[r["compound_id"]]) for r in records]

    anchor = templates[THQ_TRIAD_IDS[0]]
    anchor_shape = _prepare_shape_input(anchor, conf_id=0)
    aligned_pairs: list[tuple[dict[str, str], Chem.Mol]] = []
    failed: list[str] = []

    for rec in records:
        cid = rec["compound_id"]
        if cid in templates:
            aligned = Chem.Mol(templates[cid])
        else:
            multi = embed_etkdg(rec["canonical_smiles"], n_confs=n_confs)
            if multi is None:
                failed.append(cid)
                continue
            aligned, combo, shape_s, color_s = align_best_conformer(multi, anchor_shape, opt_param=0.5)
            aligned.SetProp("align_combo_to_anchor", f"{combo:.4f}")
            aligned.SetProp("align_shape_to_anchor", f"{shape_s:.4f}")
            aligned.SetProp("align_color_to_anchor", f"{color_s:.4f}")
        aligned.SetProp("_Name", cid)
        aligned.SetProp("is_active", rec["is_active"])
        aligned.SetProp("is_potent_500nM", rec["is_potent_500nM"])
        aligned.SetProp("scaffold_family", rec["scaffold_family"])
        aligned_pairs.append((rec, aligned))

    if failed:
        logger.warning(f"Failed to embed/align {len(failed)}/{len(records)} NMNAT2 compounds: {failed}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(cache_path))
    for _, mol in aligned_pairs:
        writer.write(mol)
    writer.close()
    return aligned_pairs


# ---------------------------------------------------------------------------
# Qualitative PyMOL 3D-SAR Volumetric Field Maps (VISUAL INSPECTION ONLY)
# ---------------------------------------------------------------------------


@dataclass
class FieldMapGrid:
    """Qualitative 3D-SAR volumetric difference grids for PyMOL visual inspection only."""

    origin: np.ndarray  # shape (3,) in Angstrom
    spacing: float
    shape: tuple[int, int, int]
    hydro_fav: np.ndarray  # favorable hydrophobic/aromatic density (Active > Inactive)
    donor_fav: np.ndarray  # favorable H-bond donor positive field (Active > Inactive)
    acceptor_fav: np.ndarray  # favorable H-bond acceptor field
    elec_diff: np.ndarray  # exterior electrostatic potential difference (Active - Inactive)
    steric_excl: np.ndarray  # unfavorable inactive-only steric bulk (Inactive > Active)


def _extract_mol_features(
    mol: Chem.Mol,
    conf_id: int = 0,
    families: tuple[str, ...] = PHARM_FAMILIES,
) -> list[tuple[str, np.ndarray]]:
    factory = get_feature_factory()
    fam_set = set(families)
    out: list[tuple[str, np.ndarray]] = []
    for feat in factory.GetFeaturesForMol(mol, confId=conf_id):
        fam = feat.GetFamily()
        if fam in fam_set:
            pos = feat.GetPos(confId=conf_id)
            out.append((fam, np.array([pos.x, pos.y, pos.z], dtype=np.float64)))
    return out


def _atomic_charges_with_hs(aligned_mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(coords_Angstrom, partial_charges)`` including explicit H atoms."""
    mol_h = Chem.AddHs(aligned_mol, addCoords=True)
    conf = mol_h.GetConformer(0)
    n_atoms = mol_h.GetNumAtoms()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_atoms)],
        dtype=np.float64,
    )
    mmff_props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
    charges = np.zeros(n_atoms, dtype=np.float64)
    if mmff_props is not None:
        for i in range(n_atoms):
            q = float(mmff_props.GetMMFFPartialCharge(i))
            charges[i] = q if math.isfinite(q) else 0.0
        return coords, charges

    AllChem.ComputeGasteigerCharges(mol_h)
    for i in range(n_atoms):
        atom = mol_h.GetAtomWithIdx(i)
        q = float(atom.GetDoubleProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
        charges[i] = q if math.isfinite(q) else 0.0
    return coords, charges


def _gaussian_field(grid_pts: np.ndarray, centers: list[np.ndarray], sigma: float) -> np.ndarray:
    out = np.zeros(grid_pts.shape[0], dtype=np.float32)
    if not centers:
        return out
    c_arr = np.vstack(centers).astype(np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for center in c_arr:
        d2 = np.sum((grid_pts - center) ** 2, axis=1)
        out += np.exp(-d2 * inv_2s2).astype(np.float32)
    return out


def _exterior_electrostatic_field(
    grid_pts: np.ndarray,
    coords: np.ndarray,
    charges: np.ndarray,
    heavy_coords: np.ndarray,
    *,
    vdw_mask_radius: float = 2.0,
) -> np.ndarray:
    """Exterior-surface distance-dependent dielectric potential (masks vdW interior ``< 2.0 Å``)."""
    out = np.zeros(grid_pts.shape[0], dtype=np.float32)
    if coords.shape[0] == 0:
        return out
    interior = np.zeros(grid_pts.shape[0], dtype=bool)
    r2_mask = vdw_mask_radius * vdw_mask_radius
    for hpos in heavy_coords:
        interior |= np.sum((grid_pts - hpos) ** 2, axis=1) < r2_mask
    ext_idx = np.flatnonzero(~interior)
    if ext_idx.size == 0:
        return out
    ext_pts = grid_pts[ext_idx]
    vals = np.zeros(ext_pts.shape[0], dtype=np.float32)
    min_r2 = 1.5 * 1.5
    for pos, q in zip(coords, charges, strict=True):
        if abs(q) < 1e-6:
            continue
        d2 = np.maximum(np.sum((ext_pts - pos) ** 2, axis=1), min_r2)
        vals += (q / (4.0 * d2)).astype(np.float32)
    out[ext_idx] = vals
    return out


def _compute_single_mol_grids(
    aligned_mol: Chem.Mol,
    grid_pts: np.ndarray,
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats = _extract_mol_features(aligned_mol, conf_id=0)
    hydro_pts = [xyz for fam, xyz in feats if fam in ("Hydrophobe", "Aromatic")]
    donor_pts = [xyz for fam, xyz in feats if fam == "Donor"]
    acc_pts = [xyz for fam, xyz in feats if fam == "Acceptor"]

    conf = aligned_mol.GetConformer(0)
    heavy_pts = [
        np.array([conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z], dtype=np.float64)
        for i in range(aligned_mol.GetNumAtoms())
        if aligned_mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    ]
    heavy_arr = np.vstack(heavy_pts) if heavy_pts else np.zeros((0, 3), dtype=np.float64)

    hydro = _gaussian_field(grid_pts, hydro_pts, sigma=1.2).reshape(grid_shape)
    donor = _gaussian_field(grid_pts, donor_pts, sigma=1.2).reshape(grid_shape)
    acceptor = _gaussian_field(grid_pts, acc_pts, sigma=1.2).reshape(grid_shape)
    steric = _gaussian_field(grid_pts, heavy_pts, sigma=1.0).reshape(grid_shape)
    coords_h, charges_h = _atomic_charges_with_hs(aligned_mol)
    elec = _exterior_electrostatic_field(grid_pts, coords_h, charges_h, heavy_arr).reshape(grid_shape)
    return hydro, donor, acceptor, elec, steric


class NMNAT2FieldMap:
    """Qualitative 3D-SAR volumetric overlay builder for PyMOL visual inspection ONLY.

    Intentionally does NOT expose quantitative scoring methods (demoted from lead ranking
    because 20/22 potent compounds belong to one congeneric THQ series, causing LOSO
    generalization to drop on novel non-THQ scaffolds).
    """

    def __init__(
        self,
        records: list[dict[str, str]],
        aligned_mols: list[Chem.Mol],
        *,
        spacing: float = 1.0,
        margin: float = 3.0,
    ) -> None:
        if len(records) != len(aligned_mols) or not records:
            raise ValueError("records and aligned_mols must be non-empty and equal length")
        self.records = list(records)
        self.aligned_mols = list(aligned_mols)
        self.spacing = float(spacing)
        self.margin = float(margin)

        all_coords: list[np.ndarray] = []
        for mol in aligned_mols:
            conf = mol.GetConformer(0)
            for i in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(i)
                all_coords.append(np.array([p.x, p.y, p.z], dtype=np.float64))
        stacked = np.vstack(all_coords)
        mins = np.floor(stacked.min(axis=0) - margin)
        maxs = np.ceil(stacked.max(axis=0) + margin)
        xs = np.arange(mins[0], maxs[0] + 1e-6, spacing)
        ys = np.arange(mins[1], maxs[1] + 1e-6, spacing)
        zs = np.arange(mins[2], maxs[2] + 1e-6, spacing)
        self.origin = np.array([xs[0], ys[0], zs[0]], dtype=np.float64)
        self.grid_shape = (len(xs), len(ys), len(zs))
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        n = len(aligned_mols)
        self.hydro = np.empty((n, *self.grid_shape), dtype=np.float32)
        self.donor = np.empty((n, *self.grid_shape), dtype=np.float32)
        self.acceptor = np.empty((n, *self.grid_shape), dtype=np.float32)
        self.elec = np.empty((n, *self.grid_shape), dtype=np.float32)
        self.steric = np.empty((n, *self.grid_shape), dtype=np.float32)

        for i, mol in enumerate(aligned_mols):
            h, d, a, e, s = _compute_single_mol_grids(mol, self.grid_pts, self.grid_shape)
            self.hydro[i] = h
            self.donor[i] = d
            self.acceptor[i] = a
            self.elec[i] = e
            self.steric[i] = s

        # Exclude ambiguous-tier rows when building qualitative active vs inactive maps
        self.is_active = np.array(
            [r.get("potency_tier", "") not in ("T_ambig",) and r["is_active"] == "1" for r in records],
            dtype=bool,
        )
        self.is_potent = np.array(
            [r.get("potency_tier", "") in ("T4_50nM", "T3_500nM") or (not r.get("potency_tier") and r["is_potent_500nM"] == "1") for r in records],
            dtype=bool,
        )
        self.is_inactive = np.array(
            [r.get("potency_tier", "") not in ("T_ambig",) and r["is_active"] == "0" for r in records],
            dtype=bool,
        )

    def build_maps(self, *, potent_weight: float = 1.5) -> FieldMapGrid:
        """Build qualitative Active-vs-Inactive 3D-SAR difference grids for PyMOL inspection."""
        if not np.any(self.is_active) or not np.any(self.is_inactive):
            raise ValueError("Need at least one active and one inactive molecule")
        w_act = np.where(self.is_potent[self.is_active], float(potent_weight), 1.0).astype(np.float32)
        w_act /= float(np.sum(w_act))

        def _wmean(arr: np.ndarray) -> np.ndarray:
            return np.tensordot(w_act, arr[self.is_active], axes=(0, 0)).astype(np.float32)

        hydro_act = _wmean(self.hydro)
        donor_act = _wmean(self.donor)
        acc_act = _wmean(self.acceptor)
        elec_act = _wmean(self.elec)
        steric_act = _wmean(self.steric)

        hydro_inact = self.hydro[self.is_inactive].mean(axis=0)
        donor_inact = self.donor[self.is_inactive].mean(axis=0)
        acc_inact = self.acceptor[self.is_inactive].mean(axis=0)
        elec_inact = self.elec[self.is_inactive].mean(axis=0)
        steric_inact = self.steric[self.is_inactive].mean(axis=0)

        return FieldMapGrid(
            origin=self.origin.copy(),
            spacing=self.spacing,
            shape=self.grid_shape,
            hydro_fav=np.maximum(hydro_act - hydro_inact, 0.0),
            donor_fav=np.maximum(donor_act - donor_inact, 0.0),
            acceptor_fav=np.maximum(acc_act - acc_inact, 0.0),
            elec_diff=(elec_act - elec_inact).astype(np.float32),
            steric_excl=np.maximum(steric_inact - steric_act, 0.0),
        )


# ---------------------------------------------------------------------------
# Quantitative 3D Electrostatic Potential + Shape Similarity (Bolcato et al. 2022 [B-])
# [AUDIT FLAG 2026-12-25] Bolcato 2022 only benchmarked dummy-anchored crystal fragments (CDK2/BACE1),
# NOT multi-ligand 3D-SAR; global gas-phase ESP vs 8-OH EGCG penalizes valid truncated 6,7-diF NMNAT2 hops.
# ---------------------------------------------------------------------------


def esp_shape_similarity(
    query_aligned: Chem.Mol,
    ref_mol: Chem.Mol,
    *,
    metric: str = "tanimoto",
    renormalize: bool = True,
    partial_charges: str = "mmff",
) -> tuple[float, float]:
    """Compute peer-reviewed 3D ``(esp_sim, shape_sim)`` via ``espsim`` on pre-aligned poses.

    Adds explicit hydrogens with 3D coordinates (required for accurate MMFF94 electrostatic
    potentials) without mutating callers. Returns ``(nan, nan)`` gracefully when ``espsim``
    is absent (e.g. on cluster hosts) or conformers/charges fail.
    """
    try:
        import espsim
    except ImportError:
        return math.nan, math.nan

    if (
        query_aligned is None
        or ref_mol is None
        or query_aligned.GetNumConformers() == 0
        or ref_mol.GetNumConformers() == 0
    ):
        return math.nan, math.nan

    try:
        q_h = Chem.AddHs(query_aligned, addCoords=True)
        r_h = Chem.AddHs(ref_mol, addCoords=True)
        shape_sim = float(espsim.GetShapeSim(q_h, r_h, prbCid=0, refCid=0))
        esp_sim = float(
            espsim.GetEspSim(
                q_h,
                r_h,
                prbCid=0,
                refCid=0,
                metric=metric,
                partialCharges=partial_charges,
                renormalize=renormalize,
                nocheck=True,
            )
        )
        if not (math.isfinite(esp_sim) and math.isfinite(shape_sim)):
            return math.nan, math.nan
        return esp_sim, shape_sim
    except Exception:
        return math.nan, math.nan


# ---------------------------------------------------------------------------
# Multi-Template 3D Shape+Color ROCS Scorer
# ---------------------------------------------------------------------------


class NMNAT2Scorer3D:
    """Receptor-free 3D Shape+Color ROCS evaluator (EGCG + THQ Triad + Non-THQ templates).

    Scores true 1:1 ``TanimotoCombo = ShapeTanimoto + ColorTanimoto`` (``[0, 2]``) plus
    asymmetric candidate-fit ``TverskyCombo`` (``alpha=0.2, beta=0.8`` against EGCG so
    compact drug-like hops are not size-penalized against 458 Da EGCG). Supports strict
    Leave-Template-Out exclusion via ``exclude_template_ids`` and optional post-hoc 3D
    electrostatic similarity via ``espsim`` (``include_esp=True``).
    """

    def __init__(
        self,
        *,
        templates: dict[str, Chem.Mol] | None = None,
        egcg_bank: Chem.Mol | None = None,
    ) -> None:
        self.templates = templates if templates is not None else build_or_load_templates()
        self.egcg_bank = egcg_bank if egcg_bank is not None else load_egcg_bank()
        self.prepared_templates = {
            tid: prepare_reference(mol, use_colors=True, color_ff="fdef")
            for tid, mol in self.templates.items()
        }
        self.anchor_shape = _prepare_shape_input(self.templates[THQ_TRIAD_IDS[0]], conf_id=0)
        self._egcg_singles: list[tuple[Chem.Mol, Any]] | None = None
        self._template_shapes: dict[str, Any] | None = None

    def _ensure_esp_shapes(self) -> None:
        if self._egcg_singles is None:
            singles: list[tuple[Chem.Mol, Any]] = []
            for conf in self.egcg_bank.GetConformers():
                single = Chem.Mol(self.egcg_bank, True)
                single.AddConformer(Chem.Conformer(conf), assignId=True)
                _canonicalize_conformer_deterministic(single, 0)
                singles.append((single, _prepare_shape_input(single, conf_id=0)))
            self._egcg_singles = singles
        if self._template_shapes is None:
            self._template_shapes = {
                tid: _prepare_shape_input(mol, conf_id=0) for tid, mol in self.templates.items()
            }

    def score_smiles(
        self,
        smiles: str,
        *,
        n_confs: int = 15,
        seed: int | None = None,
        exclude_template_ids: set[str] | frozenset[str] | None = None,
        include_aligned_pose: bool = False,
        include_esp: bool = False,
    ) -> dict[str, Any]:
        """Score ``smiles`` across EGCG and all non-excluded 3D templates (true Shape+Color)."""
        query = embed_etkdg(smiles, n_confs=n_confs, seed=seed)
        if query is None:
            empty_out: dict[str, Any] = {
                "embed_ok": False,
                "best_egcg_stereo_smiles": "",
                "egcg_combo": 0.0,
                "egcg_shape": 0.0,
                "egcg_color": 0.0,
                "egcg_tversky_combo": 0.0,
                "thq_triad_combo": 0.0,
                "non_thq_combo": 0.0,
                "multi_template_top2": 0.0,
                "per_template_combo": {},
            }
            if include_esp:
                empty_out["egcg_esp_sim"] = math.nan
                empty_out["thq_triad_esp_lto"] = math.nan
                empty_out["per_template_esp"] = {}
            return empty_out

        # 1. Symmetric 1:1 TanimotoCombo vs EGCG K=4 bank
        e_st, e_ct, _, _ = pair_scores(
            query,
            self.egcg_bank,
            opt_param=0.5,
            use_colors=True,
            color_ff="fdef",
            ref_prepared=True,
        )
        egcg_combo = float(e_st) + float(e_ct)

        # 2. Candidate-fit asymmetric TverskyCombo vs EGCG (alpha=0.2 ref, beta=0.8 candidate)
        _, _, e_sv, e_cv = pair_scores(
            query,
            self.egcg_bank,
            opt_param=0.5,
            use_colors=True,
            color_ff="fdef",
            ref_prepared=True,
            shape_alpha=0.2,
            shape_beta=0.8,
            color_alpha=0.2,
            color_beta=0.8,
        )
        egcg_tvr_combo = float(e_sv) + float(e_cv)

        # 3. Multi-template 1:1 TanimotoCombo (strictly respecting exclude_template_ids!)
        excluded = exclude_template_ids or frozenset()
        tmpl_scores: dict[str, float] = {}
        for tid, ref_mol in self.prepared_templates.items():
            if tid in excluded:
                continue
            s_t, c_t, _, _ = pair_scores(
                query,
                ref_mol,
                opt_param=0.5,
                use_colors=True,
                color_ff="fdef",
                ref_prepared=True,
            )
            tmpl_scores[tid] = float(s_t) + float(c_t)

        thq_vals = [tmpl_scores[tid] for tid in THQ_TRIAD_IDS if tid in tmpl_scores]
        non_thq_vals = [tmpl_scores[tid] for tid in NON_THQ_TEMPLATE_IDS if tid in tmpl_scores]
        thq_max = max(thq_vals) if thq_vals else 0.0
        non_thq_max = max(non_thq_vals) if non_thq_vals else 0.0

        pool = sorted([egcg_combo, *tmpl_scores.values()], reverse=True)
        top2_mean = float(np.mean(pool[:2])) if len(pool) >= 2 else (pool[0] if pool else 0.0)

        out: dict[str, Any] = {
            "embed_ok": True,
            "best_egcg_stereo_smiles": "",
            "egcg_combo": round(egcg_combo, 4),
            "egcg_shape": round(float(e_st), 4),
            "egcg_color": round(float(e_ct), 4),
            "egcg_tversky_combo": round(egcg_tvr_combo, 4),
            "thq_triad_combo": round(thq_max, 4),
            "non_thq_combo": round(non_thq_max, 4),
            "multi_template_top2": round(top2_mean, 4),
            "per_template_combo": {k: round(v, 4) for k, v in tmpl_scores.items()},
        }
        if include_esp:
            self._ensure_esp_shapes()
            assert self._egcg_singles is not None and self._template_shapes is not None
            best_egcg_combo = -1.0
            best_egcg_pair: tuple[Chem.Mol, Chem.Mol] | None = None
            for ref_single, ref_si in self._egcg_singles:
                try:
                    aln_q, cmb, _, _ = align_best_conformer(query, ref_si, opt_param=0.5)
                    if cmb > best_egcg_combo:
                        best_egcg_combo = cmb
                        best_egcg_pair = (aln_q, ref_single)
                except ValueError:
                    continue
            if best_egcg_pair is not None:
                out["best_egcg_stereo_smiles"] = stereo_smiles(best_egcg_pair[0])
                egcg_esp, _ = esp_shape_similarity(best_egcg_pair[0], best_egcg_pair[1])
            else:
                egcg_esp = math.nan

            per_esp: dict[str, float] = {}
            for tid in THQ_TRIAD_IDS:
                if tid in excluded or tid not in self._template_shapes:
                    continue
                try:
                    aln_q, _, _, _ = align_best_conformer(query, self._template_shapes[tid], opt_param=0.5)
                    esp_val, _ = esp_shape_similarity(aln_q, self.templates[tid])
                    if math.isfinite(esp_val):
                        per_esp[tid] = round(esp_val, 4)
                except ValueError:
                    continue
            out["egcg_esp_sim"] = round(egcg_esp, 4) if math.isfinite(egcg_esp) else math.nan
            out["thq_triad_esp_lto"] = max(per_esp.values()) if per_esp else math.nan
            out["per_template_esp"] = per_esp
        if include_aligned_pose:
            aligned_pose, _, _, _ = align_best_conformer(query, self.anchor_shape, opt_param=0.5)
            out["aligned_pose"] = aligned_pose
            if not out["best_egcg_stereo_smiles"]:
                out["best_egcg_stereo_smiles"] = stereo_smiles(aligned_pose)
        if not out["best_egcg_stereo_smiles"]:
            q_mol = Chem.MolFromSmiles(smiles)
            if q_mol is not None and not any(
                ch == "?" for _, ch in Chem.FindMolChiralCenters(q_mol, includeUnassigned=True)
            ):
                out["best_egcg_stereo_smiles"] = Chem.MolToSmiles(q_mol, isomericSmiles=True)
        return out


# ---------------------------------------------------------------------------
# PyMOL .pml & Gaussian .cube Export (Qualitative Visual Overlay Only)
# ---------------------------------------------------------------------------


def _write_gaussian_cube(path: Path, grid: np.ndarray, origin: np.ndarray, spacing: float, title: str) -> None:
    """Write a 3D volumetric NumPy array as a standard Gaussian ``.cube`` file (in Bohr)."""
    nx, ny, nz = grid.shape
    orig_bohr = origin * _BOHR_PER_ANGSTROM
    step_bohr = spacing * _BOHR_PER_ANGSTROM
    with path.open("w") as fh:
        fh.write(f"{title}\n")
        fh.write("Generated by _david.code.analysis.sar_3d (NMNAT2 Qualitative 3D-SAR Overlay)\n")
        fh.write(f"    1 {orig_bohr[0]:12.6f} {orig_bohr[1]:12.6f} {orig_bohr[2]:12.6f}\n")
        fh.write(f"{nx:5d} {step_bohr:12.6f} {0.0:12.6f} {0.0:12.6f}\n")
        fh.write(f"{ny:5d} {0.0:12.6f} {step_bohr:12.6f} {0.0:12.6f}\n")
        fh.write(f"{nz:5d} {0.0:12.6f} {0.0:12.6f} {step_bohr:12.6f}\n")
        fh.write(f"    1 {0.0:12.6f} {orig_bohr[0]:12.6f} {orig_bohr[1]:12.6f} {orig_bohr[2]:12.6f}\n")
        for ix in range(nx):
            for iy in range(ny):
                row = grid[ix, iy, :]
                for k in range(0, nz, 6):
                    chunk = " ".join(f"{float(v):13.5e}" for v in row[k : k + 6])
                    fh.write(f"{chunk}\n")


def export_pymol_3dsar(
    out_dir: Path,
    maps: FieldMapGrid,
    templates: dict[str, Chem.Mol],
    *,
    extra_leads: list[tuple[str, Chem.Mol]] | None = None,
) -> Path:
    """Export aligned templates, qualitative 3D-SAR Gaussian ``.cube`` grids & PyMOL ``.pml``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl_sdf = out_dir / "nmnat2_templates.sdf"
    writer = Chem.SDWriter(str(tmpl_sdf))
    for tid in ALL_TEMPLATE_IDS:
        if tid in templates:
            writer.write(templates[tid])
    writer.close()

    _write_gaussian_cube(out_dir / "hydro_fav.cube", maps.hydro_fav, maps.origin, maps.spacing, "NMNAT2 Hydrophobic Favorable")
    _write_gaussian_cube(out_dir / "donor_fav.cube", maps.donor_fav, maps.origin, maps.spacing, "NMNAT2 HBD Positive Favorable")
    _write_gaussian_cube(out_dir / "steric_excl.cube", maps.steric_excl, maps.origin, maps.spacing, "NMNAT2 Inactive Steric Exclusion")
    _write_gaussian_cube(out_dir / "elec_diff.cube", maps.elec_diff, maps.origin, maps.spacing, "NMNAT2 Exterior Electrostatic Diff (Act-Inact)")

    leads_sdf = out_dir / "top_drugex_leads.sdf"
    if extra_leads:
        lwriter = Chem.SDWriter(str(leads_sdf))
        for name, mol in extra_leads:
            copy = Chem.Mol(mol)
            copy.SetProp("_Name", name)
            lwriter.write(copy)
        lwriter.close()

    hydro_iso = max(0.05, float(np.percentile(maps.hydro_fav[maps.hydro_fav > 0], 85)) if np.any(maps.hydro_fav > 0) else 0.1)
    donor_iso = max(0.05, float(np.percentile(maps.donor_fav[maps.donor_fav > 0], 85)) if np.any(maps.donor_fav > 0) else 0.1)
    excl_iso = max(0.05, float(np.percentile(maps.steric_excl[maps.steric_excl > 0], 85)) if np.any(maps.steric_excl > 0) else 0.1)

    pml_lines = [
        "# NMNAT2 Qualitative 3D-SAR Visual Overlay (NOT a quantitative ranking score)",
        "bg_color white",
        "set valence, 1",
        "set stick_radius, 0.18",
        "load nmnat2_templates.sdf, templates",
        "split_states templates, prefix=tmpl_",
        "delete templates",
        "show sticks, tmpl_*",
        "util.cbac tmpl_0001  # CUR_4g anchor",
        "",
        "# Qualitative 3D-SAR Volumetric Field Maps (Green=Hydrophobic, Blue=HBD Positive, Purple=Inactive Steric Clash)",
        "load hydro_fav.cube, hydro_map",
        f"isosurface hydro_surf, hydro_map, {hydro_iso:.4f}",
        "color forest, hydro_surf",
        "set transparency, 0.55, hydro_surf",
        "",
        "load donor_fav.cube, donor_map",
        f"isosurface donor_surf, donor_map, {donor_iso:.4f}",
        "color marine, donor_surf",
        "set transparency, 0.55, donor_surf",
        "",
        "load steric_excl.cube, excl_map",
        f"isosurface excl_surf, excl_map, {excl_iso:.4f}",
        "color purple, excl_surf",
        "set transparency, 0.65, excl_surf",
    ]
    if extra_leads:
        pml_lines.extend(
            [
                "",
                "# Top DrugEx Finalists Aligned in NMNAT2 3D-SAR Frame",
                "load top_drugex_leads.sdf, drugex_leads",
                "show sticks, drugex_leads",
                "util.cbam drugex_leads",
            ]
        )
    pml_lines.append("zoom tmpl_0001, 4")

    pml_path = out_dir / "nmnat2_3dsar_overlay.pml"
    pml_path.write_text("\n".join(pml_lines) + "\n")
    return pml_path
