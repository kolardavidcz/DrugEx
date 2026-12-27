"""Conformer chemistry: RDKit ``ETKDGv3`` and CDPKit ``CONFORGE`` Systematic Best + reference banks."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors, rdMolTransforms
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.ML.Cluster import Butina

from _david.code.rl.config import (
    CANONICALIZE_TAUTOMER,
    CONFORGE_FORCE_FIELD,
    CONFORGE_REF_ENERGY_WINDOW,
    CONFORGE_REF_MAX_OUT,
    CONFORGE_REF_MIN_RMSD,
    CONFORGE_SAMPLE_ANGLE_TOL_RANGES,
    PROTONATE,
    REFERENCE_EMBED_SEED,
    Config,
)
from _david.code.rl.infra.parallel import (
    parallel_embed,
    resolve_workers,
    serial_embed,
    write_sdf,
)
from drugex.training.scorers.conformer_generators import (
    _RDKIT_TAUTOMER_ENUMERATOR,
    RDKitConformerGenerator,
)

logger = logging.getLogger(__name__)

#: Non-aromatic sp3-hybridized ring heavy atom (PubChem3D N_NARA term, Bolton et al. 2011).
_NON_AROM_SP3_RING_ATOM = Chem.MolFromSmarts("[R;!a;^3]")


def pubchem3d_rmsd_cutoff(mol: Chem.Mol) -> float:
    """PubChem3D size/flexibility-scaled exclusion radius ``RMSD_pred`` (Bolton et al. 2011).

    Computes effective rotors ``er = N_R + N_NARA / 5`` and
    ``RMSD_pred = max(0.4, round_0.2(0.219 + 0.0099 * N_NHA + 0.040 * er))`` on heavy atoms,
    where ``N_NHA`` is heavy-atom count, ``N_R`` is strict rotatable bonds, and ``N_NARA`` is
    non-aromatic sp3-hybridized ring atoms (Bolton et al. 2011, J. Cheminform. 3:4 Eq. 5
    ``[BENCHMARKED OUTCOME]`` for PubChem3D OMEGA conformer coverage; validated on 47,123 PDB
    ligands in Kim et al. 2013, J. Cheminform. 5:1 Eqs. 3-4).

    Note (Audit 2026-12-25): Pairing ``RMSD_pred`` with pure ``ETKDGv3`` + Taylor-Butina
    (``reordering=True``) for RL reference-bank selection is our thesis synthesis rather than
    a setting directly ablated by Bolton (2011) or Kim (2013).
    """
    nha = rdMolDescriptors.CalcNumHeavyAtoms(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    nara = len(mol.GetSubstructMatches(_NON_AROM_SP3_RING_ATOM))
    er = rb + nara / 5.0
    raw = 0.219 + 0.0099 * nha + 0.040 * er
    return round(max(0.4, round(raw / 0.2) * 0.2), 1)


def resolve_reference_rmsd(mol: Chem.Mol, configured_rmsd: float | None) -> float:
    """Resolve the reference-bank RMSD exclusion radius (``None`` selects PubChem3D ``RMSD_pred``)."""
    if configured_rmsd is None or configured_rmsd <= 0.0:
        return pubchem3d_rmsd_cutoff(mol)
    return float(configured_rmsd)


def stereo_smiles(mol: Chem.Mol | None) -> str:
    """Canonical isomeric SMILES recovered from the 3D coordinates of ``mol`` (``''`` on failure)."""
    if mol is None or mol.GetNumConformers() == 0:
        return ""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        return Chem.MolToSmiles(Chem.RemoveHs(probe), isomericSmiles=True)
    except Exception:
        return ""


def _rmsd(probe: Chem.Mol, other: Chem.Mol) -> float:
    """Symmetry-aware heavy-atom RMSD via RDKit ``GetBestRMS``."""
    return float(rdMolAlign.GetBestRMS(Chem.Mol(probe), Chem.Mol(other)))


_ALIGN_MODES = frozenset({"global", "core"})
_PDB_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def largest_ring_system_atoms(mol: Chem.Mol) -> list[int]:
    """Return heavy-atom indices of the largest connected fused/spiro ring system."""
    ring_sets = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    if not ring_sets:
        return []
    systems: list[set[int]] = []
    for ring in ring_sets:
        merged = set(ring)
        rest: list[set[int]] = []
        for sys_set in systems:
            if merged & sys_set:
                merged |= sys_set
            else:
                rest.append(sys_set)
        rest.append(merged)
        systems = rest
    systems.sort(key=lambda s: (len(s), -min(s)), reverse=True)
    return sorted(systems[0])


def _atom_subset_rmsd(prb: Chem.Mol, ref: Chem.Mol, indices: Sequence[int]) -> float:
    """Direct-index coordinate RMSD over ``indices`` without re-aligning."""
    if not indices:
        return 0.0
    c_p, c_r = prb.GetConformer(), ref.GetConformer()
    sq = sum(c_p.GetAtomPosition(i).Distance(c_r.GetAtomPosition(i)) ** 2 for i in indices)
    return math.sqrt(sq / len(indices))


def _heavy_distance_matrix(mol: Chem.Mol, heavy_indices: Sequence[int]) -> np.ndarray:
    """Pairwise Euclidean distance matrix over ``heavy_indices`` (rigid-body invariant check)."""
    pts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)[list(heavy_indices)]
    return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)


def align_conformers(
    mols: Sequence[Chem.Mol],
    *,
    mode: str = "global",
    min_core_atoms: int = 5,
) -> tuple[list[Chem.Mol], dict[str, Any]]:
    """Rigid-body superpose conformers ``#2..K`` onto anchor conformer ``#1`` (untouched).

    Applies exact proper-rotation (``det = +1``) rigid-body transforms so internal bond
    lengths, torsions, and 3D stereochemistry stay machine-precision invariant while removing
    arbitrary ``ETKDGv3`` embedding rotations/translations for visual inspection and clean SDFs.

    Modes:
    - ``"global"`` (default): symmetry-aware minimum all-heavy-atom RMSD
      (``rdMolAlign.GetBestAlignmentTransform``). Universal across fused-core, rigid, and
      linear multi-ring molecules; matches ``ROCS`` alignment closely without picking an
      arbitrary single ring on flexible linear drugs.
    - ``"core"``: symmetry-aware alignment on the largest fused/spiro ring system
      (:func:`largest_ring_system_atoms`). Ideal for inspecting substituent torsional swings
      relative to a rigid scaffold (e.g. ``EGCG`` chromane core), falling back to ``"global"``
      when fewer than ``min_core_atoms`` ring atoms exist.

    Note: ``ComboROCSScorer`` scores each candidate independently against each of the ``K``
    reference conformers in a rotation/translation-invariant inertial frame, so visual
    superposition never alters ROCS physics and should not be mistaken for a shared rigid
    pharmacophore frame used by ROCS.
    """
    if mode not in _ALIGN_MODES:
        raise ValueError(f"mode must be in {sorted(_ALIGN_MODES)}, got {mode!r}")
    if not mols:
        return [], {
            "mode": mode,
            "requested_mode": mode,
            "n_conformers": 0,
            "core_atom_count": 0,
            "raw_unaligned_rmsd": [],
            "aligned_sym_rmsd": [],
            "aligned_core_rmsd": [],
            "max_internal_dist_err": 0.0,
        }

    anchor = Chem.Mol(mols[0])
    heavy_orig = [a.GetIdx() for a in anchor.GetAtoms() if a.GetAtomicNum() > 1]
    core_orig = largest_ring_system_atoms(anchor)
    effective_mode = mode
    if mode == "core" and len(core_orig) < min_core_atoms:
        effective_mode = "global"

    if len(mols) == 1:
        return [anchor], {
            "mode": effective_mode,
            "requested_mode": mode,
            "n_conformers": 1,
            "core_atom_count": len(core_orig),
            "raw_unaligned_rmsd": [],
            "aligned_sym_rmsd": [],
            "aligned_core_rmsd": [],
            "max_internal_dist_err": 0.0,
        }

    anchor_tagged = Chem.Mol(anchor)
    for atom in anchor_tagged.GetAtoms():
        atom.SetIntProp("_orig_idx", atom.GetIdx())
    anchor_nh = Chem.RemoveHs(anchor_tagged)
    nh_to_orig = [atom.GetIntProp("_orig_idx") for atom in anchor_nh.GetAtoms()]
    orig_to_nh = {orig: idx for idx, orig in enumerate(nh_to_orig)}
    core_nh = [orig_to_nh[idx] for idx in core_orig if idx in orig_to_nh]
    core_maps: list[list[tuple[int, int]]] = []
    if core_nh:
        seen_maps: set[tuple[tuple[int, int], ...]] = set()
        for match in anchor_nh.GetSubstructMatches(anchor_nh, uniquify=False, maxMatches=1000):
            cmap = tuple((nh_to_orig[match[i]], nh_to_orig[i]) for i in core_nh)
            if cmap not in seen_maps:
                seen_maps.add(cmap)
                core_maps.append(list(cmap))

    aligned: list[Chem.Mol] = [anchor]
    raw_rmsds: list[float] = []
    sym_rmsds: list[float] = []
    core_rmsds: list[float] = []
    max_dm_err = 0.0

    for probe in mols[1:]:
        raw_rmsds.append(round(_atom_subset_rmsd(probe, anchor, heavy_orig), 3))
        orig_dm = _heavy_distance_matrix(probe, heavy_orig)

        if effective_mode == "core" and core_maps:
            best_rms = float("inf")
            best_mat: np.ndarray | None = None
            for cmap in core_maps:
                rms, mat = rdMolAlign.GetAlignmentTransform(probe, anchor, atomMap=cmap)
                if rms < best_rms:
                    best_rms = float(rms)
                    best_mat = np.asarray(mat, dtype=float)
            assert best_mat is not None
            transform = best_mat
        else:
            _, mat, _ = rdMolAlign.GetBestAlignmentTransform(
                Chem.RemoveHs(probe), anchor_nh, maxMatches=1000
            )
            transform = np.asarray(mat, dtype=float)

        if np.linalg.det(transform[:3, :3]) < 0.0:
            raise RuntimeError("conformer alignment produced an improper reflection (det < 0)")

        moved = Chem.Mol(probe)
        rdMolTransforms.TransformConformer(moved.GetConformer(), transform)
        moved_dm = _heavy_distance_matrix(moved, heavy_orig)
        max_dm_err = max(max_dm_err, float(np.max(np.abs(moved_dm - orig_dm))))
        sym_rmsds.append(
            round(float(rdMolAlign.CalcRMS(Chem.RemoveHs(moved), anchor_nh, maxMatches=1000)), 3)
        )
        if core_maps:
            c_moved = moved.GetConformer()
            c_anchor = anchor.GetConformer()
            best_core_rms = min(
                math.sqrt(
                    sum(
                        (
                            c_moved.GetAtomPosition(pa).x - c_anchor.GetAtomPosition(aa).x
                        )
                        ** 2
                        + (
                            c_moved.GetAtomPosition(pa).y - c_anchor.GetAtomPosition(aa).y
                        )
                        ** 2
                        + (
                            c_moved.GetAtomPosition(pa).z - c_anchor.GetAtomPosition(aa).z
                        )
                        ** 2
                        for pa, aa in cmap
                    )
                    / len(cmap)
                )
                for cmap in core_maps
            )
            core_rmsds.append(round(best_core_rms, 3))
        else:
            core_rmsds.append(
                round(_atom_subset_rmsd(moved, anchor, core_orig), 3) if core_orig else 0.0
            )
        aligned.append(moved)

    return aligned, {
        "mode": effective_mode,
        "requested_mode": mode,
        "n_conformers": len(aligned),
        "core_atom_count": len(core_orig),
        "raw_unaligned_rmsd": raw_rmsds,
        "aligned_sym_rmsd": sym_rmsds,
        "aligned_core_rmsd": core_rmsds,
        "max_internal_dist_err": max_dm_err,
    }


def export_aligned_ensemble_pdb(
    mols: Sequence[Chem.Mol],
    out_path: Path,
    *,
    include_hs: bool = False,
    resname: str = "LIG",
    remarks: Sequence[str] = (),
    max_chains: int | None = None,
) -> Path:
    """Export ``K`` aligned conformers as distinct chains (``A..Z, a..z, 0..9``) in one PDB file.

    Writing conformers as separate chains in a single model lets interactive 3D viewers (Mol*,
    PyMOL, ChimeraX) render all superposed poses simultaneously in stick mode and color or
    annotate each conformer or cluster tier independently by chain ID.
    """
    if not mols:
        raise ValueError("cannot export empty conformer list to PDB")
    if max_chains is not None and int(max_chains) < 1:
        raise ValueError(f"max_chains must be >= 1, got {max_chains}")
    cap = len(_PDB_CHAIN_IDS) if max_chains is None else min(int(max_chains), len(_PDB_CHAIN_IDS))
    truncated = len(mols) > cap
    export_mols = list(mols[:cap])
    clean_res = (resname.strip().upper()[:3] or "LIG").ljust(3)
    combined: Chem.Mol | None = None
    for idx, mol in enumerate(export_mols):
        sub = Chem.Mol(mol) if include_hs else Chem.RemoveHs(Chem.Mol(mol))
        chain_id = _PDB_CHAIN_IDS[idx]
        elem_counts: dict[str, int] = {}
        for atom in sub.GetAtoms():
            sym = atom.GetSymbol().upper()
            elem_counts[sym] = elem_counts.get(sym, 0) + 1
            raw_name = f"{sym}{elem_counts[sym]}"[:4]
            atom_name = f" {raw_name:<3}" if len(sym) == 1 and len(raw_name) < 4 else f"{raw_name:<4}"
            info = Chem.AtomPDBResidueInfo()
            info.SetName(atom_name)
            info.SetResidueName(clean_res)
            info.SetChainId(chain_id)
            info.SetResidueNumber(idx + 1)
            info.SetIsHeteroAtom(True)
            info.SetOccupancy(1.0)
            info.SetTempFactor(0.0)
            atom.SetMonomerInfo(info)
        combined = sub if combined is None else Chem.CombineMols(combined, sub)

    assert combined is not None
    pdb_body = Chem.MolToPDBBlock(combined)
    extra = (
        (f"Note: truncated PDB display to first {cap} of {len(mols)} clusters (full set in SDF)",)
        if truncated
        else ()
    )
    header = "".join(f"REMARK   1 {line}\n" for line in (*remarks, *extra))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + pdb_body, encoding="utf-8")
    return out_path


class ETKDGConformerGenerator(RDKitConformerGenerator):
    """Pure ETKDGv3 conformer generator extending DrugEx's ``RDKitConformerGenerator``.

    Adds three production safeguards over upstream ``RDKitConformerGenerator`` while keeping
    identical ETKDGv3 embedding chemistry:
    1. Per-isomer LPT parallel sharding across the persistent worker pool (cuts tail stalls).
    2. Optional ``equalize_stereo_confs`` splitting ``C`` evenly across enumerated stereoisomers.
    3. Fail-fast empty-SDF guard so scratch/TMPDIR exhaustion aborts instead of scoring 0.0.
    """

    def __init__(
        self,
        cfg: Config,
        max_conformers: int | None = None,
        timeout: int | None = None,
    ) -> None:
        super().__init__(
            max_conformers=cfg.max_conformers if max_conformers is None else max_conformers,
            max_isomers=cfg.max_isomers,
            max_heavy_atoms=cfg.max_heavy_atoms,
            max_rotatable_bonds=cfg.max_rotatable_bonds,
            num_threads=resolve_workers(cfg.n_jobs),
            timeout=cfg.timeout if timeout is None else timeout,
            protonate=PROTONATE,
            canonicalize_tautomer=CANONICALIZE_TAUTOMER,
            show_progress=False,
        )
        self.cfg = cfg

    def _native_kwargs(self) -> dict[str, Any]:
        return {
            "max_conformers": self.max_conformers,
            "max_isomers": self.max_isomers,
            "equalize_stereo_confs": bool(self.cfg.equalize_stereo_confs),
            "max_heavy_atoms": self.max_heavy_atoms,
            "max_rotatable_bonds": self.max_rotatable_bonds,
            "timeout": self.timeout,
            "protonate": self.protonate,
            "canonicalize_tautomer": self.canonicalize_tautomer,
            "show_progress": False,
        }

    def genConformers(
        self, smiles_list: list[str], out_dir: str | Path, *, pool: Any = None
    ) -> str:
        """Generate pure ETKDGv3 conformers into ``out_dir`` with no force-field minimization."""
        native_kw = self._native_kwargs()
        serial_fn = (
            (lambda: serial_embed(smiles_list, out_dir, native_kw))
            if self.cfg.equalize_stereo_confs
            else (lambda: RDKitConformerGenerator.genConformers(self, smiles_list, out_dir))
        )
        path = parallel_embed(
            smiles_list,
            out_dir,
            n_jobs=self.cfg.n_jobs,
            native_kwargs=native_kw,
            serial=serial_fn,
            pool=pool,
        )
        written = path.is_file() and path.stat().st_size > 0
        if not written and any(smiles_list):
            embeddable = sum(
                1
                for smi in smiles_list
                if isinstance(smi, str)
                and smi
                and (mol := Chem.MolFromSmiles(smi)) is not None
                and not self._filter_mol(smi, mol)
            )
            if embeddable >= 10:
                msg = f"conformer generation produced no output for {embeddable} embeddable molecule(s) in {out_dir}"
                logger.error(f"{msg}; check scratch/TMPDIR space")
                raise RuntimeError(f"{msg}; check scratch/TMPDIR space")
            logger.warning(f"conformer generation produced no output for {sum(1 for smi in smiles_list if smi)} molecule(s); shape scores will be 0.0")
        return str(path)


class CONFORGEConformerGenerator(RDKitConformerGenerator):
    """CDPKit ``CONFORGE`` Systematic Best conformer generator (``MMFF94S_RTOR_NO_ESTAT``).

    Matches the locked Round-6 consensus candidate settings:
    - ``sampleAngleTolRanges = True`` (real C++ boolean property)
    - ``minRMSD = 0.5 A``, ``energyWindow = 15.0 kcal/mol``, ``C = cfg.max_conformers / isomer``
    - Persistent per-worker ``ConfGen.ConformerGenerator`` for fused in-memory ROCS scoring
    - Zero-conformer failures return empty conformer lists (scored ``0.0``, no mid-epoch fallback).
    """

    def __init__(
        self,
        cfg: Config,
        max_conformers: int | None = None,
        timeout: int | None = None,
    ) -> None:
        super().__init__(
            max_conformers=cfg.max_conformers if max_conformers is None else max_conformers,
            max_isomers=cfg.max_isomers,
            max_heavy_atoms=cfg.max_heavy_atoms,
            max_rotatable_bonds=cfg.max_rotatable_bonds,
            num_threads=resolve_workers(cfg.n_jobs),
            timeout=cfg.timeout if timeout is None else timeout,
            protonate=PROTONATE,
            canonicalize_tautomer=CANONICALIZE_TAUTOMER,
            show_progress=False,
        )
        self.cfg = cfg

    def _native_kwargs(self) -> dict[str, Any]:
        return {
            "conformer_engine": "CONFORGE",
            "max_conformers": self.max_conformers,
            "max_isomers": self.max_isomers,
            "equalize_stereo_confs": bool(self.cfg.equalize_stereo_confs),
            "max_heavy_atoms": self.max_heavy_atoms,
            "max_rotatable_bonds": self.max_rotatable_bonds,
            "timeout": self.timeout,
            "protonate": self.protonate,
            "canonicalize_tautomer": self.canonicalize_tautomer,
            "show_progress": False,
        }

    def genConformers(
        self, smiles_list: list[str], out_dir: str | Path, *, pool: Any = None
    ) -> str:
        """Generate ``CONFORGE`` Systematic Best conformers into ``out_dir``."""
        native_kw = self._native_kwargs()
        path = parallel_embed(
            smiles_list,
            out_dir,
            n_jobs=self.cfg.n_jobs,
            native_kwargs=native_kw,
            serial=lambda: serial_embed(smiles_list, out_dir, native_kw),
            pool=pool,
        )
        written = path.is_file() and path.stat().st_size > 0
        if not written and any(smiles_list):
            embeddable = sum(
                1
                for smi in smiles_list
                if isinstance(smi, str)
                and smi
                and (mol := Chem.MolFromSmiles(smi)) is not None
                and not self._filter_mol(smi, mol)
            )
            if embeddable >= 10:
                msg = (
                    f"CONFORGE generation produced no output for {embeddable} embeddable "
                    f"molecule(s) in {out_dir}"
                )
                logger.error(f"{msg}; check CDPKit installation or scratch/TMPDIR space")
                raise RuntimeError(f"{msg}; check CDPKit installation or scratch/TMPDIR space")
            logger.warning(
                f"CONFORGE generation produced no output for "
                f"{sum(1 for smi in smiles_list if smi)} molecule(s); shape scores will be 0.0"
            )
        return str(path)


def build_conformer_generator(
    cfg: Config,
    *,
    max_conformers: int | None = None,
    timeout: int | None = None,
) -> ETKDGConformerGenerator | CONFORGEConformerGenerator:
    """Instantiate the configured conformer generator (``ETKDGv3`` or ``CONFORGE``)."""
    if cfg.conformer_engine == "CONFORGE":
        return CONFORGEConformerGenerator(cfg, max_conformers=max_conformers, timeout=timeout)
    return ETKDGConformerGenerator(cfg, max_conformers=max_conformers, timeout=timeout)


def _greedy_rmsd_select(
    ordered_mols: Sequence[Chem.Mol], cutoff: float, k_max: int
) -> list[int]:
    """Greedily pick up to ``k_max`` indices separated by symmetry-aware heavy RMSD ``>= cutoff``."""
    chosen: list[int] = []
    chosen_nh: list[Chem.Mol] = []
    for idx, mol in enumerate(ordered_mols):
        probe_nh = Chem.RemoveHs(Chem.Mol(mol))
        if all(_rmsd(probe_nh, prev) >= cutoff for prev in chosen_nh):
            chosen.append(idx)
            chosen_nh.append(probe_nh)
            if len(chosen) >= k_max:
                break
    return chosen


def _single_point_mmff94s_noestat_energy(mol: Chem.Mol) -> float:
    """Single-point ``MMFF94s(NoEstat)`` (fallback ``UFF``) energy on unminimized coordinates."""
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is not None:
        props.SetMMFFEleTerm(False)
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
        if ff is not None:
            e = float(ff.CalcEnergy())
            if math.isfinite(e):
                return e
    ff_uff = AllChem.UFFGetMoleculeForceField(mol, confId=0)
    if ff_uff is not None:
        e = float(ff_uff.CalcEnergy())
        if math.isfinite(e):
            return e
    return float("inf")


def _build_reference_conforge(
    cfg: Config,
    enumerated: Sequence[Chem.Mol],
    expected_stereo: str,
    cutoff: float,
    cutoff_src: str,
    out_path: Path,
) -> list[Chem.Mol]:
    """Build deterministic ``CONFORGE Systematic Best`` + greedy ``RMSD_pred`` reference bank."""
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = bool(CONFORGE_SAMPLE_ANGLE_TOL_RANGES)
    s.minRMSD = float(CONFORGE_REF_MIN_RMSD)
    s.energyWindow = float(CONFORGE_REF_ENERGY_WINDOW)
    s.maxNumOutputConformers = int(CONFORGE_REF_MAX_OUT)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = max(1, int(cfg.timeout)) * 1000 if int(cfg.timeout) > 0 else 0

    candidates: list[tuple[float, int, int, Chem.Mol]] = []
    total_generated = 0
    for iso_idx, iso_mol in enumerate(enumerated):
        iso_expected = Chem.MolToSmiles(iso_mol, isomericSmiles=True)
        cmol = CChem.BasicMolecule()
        if not CChem.parseSMILES(iso_expected, cmol):
            continue
        ConfGen.prepareForConformerGeneration(cmol)
        status = int(cg.generate(cmol))
        n_gen = int(cg.getNumConformers())
        if n_gen <= 0:
            logger.warning(
                f"CONFORGE generated 0 reference conformers for isomer {iso_idx} "
                f"(status={status}, smi={iso_expected!r})"
            )
            continue
        raw_e = [float(cg.getConformer(i).getEnergy()) for i in range(n_gen)]
        cg.setConformers(cmol)
        oss = CBase.StringIOStream()
        writer = CChem.SDFMolecularGraphWriter(oss)
        CChem.setMultiConfExportParameter(writer, True)
        CChem.setCoordinatesDimensionParameter(writer, 3)
        writer.write(cmol)
        writer.close()

        suppl = Chem.SDMolSupplier()
        suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        for local_idx, (rd_mol, energy) in enumerate(zip(suppl, raw_e)):
            if rd_mol is None:
                continue
            total_generated += 1
            if stereo_smiles(rd_mol) == iso_expected:
                candidates.append((energy, iso_idx, local_idx, rd_mol))

    if total_generated == 0:
        raise RuntimeError(
            f"CONFORGE generated no conformers for reference {cfg.reference_smiles!r}"
        )
    if len(candidates) != total_generated:
        logger.warning(
            f"CONFORGE reference generation dropped {total_generated - len(candidates)} "
            f"conformers not preserving stereochemistry (isomers={len(enumerated)})"
        )
    if not candidates:
        raise RuntimeError(
            f"none of {total_generated} CONFORGE reference conformers preserved stereochemistry "
            f"{expected_stereo}"
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    ordered_mols = [item[3] for item in candidates]
    ordered_e = [item[0] for item in candidates]
    kept = _greedy_rmsd_select(ordered_mols, cutoff, cfg.reference_conformers)
    raw_bank = [Chem.Mol(ordered_mols[idx]) for idx in kept]
    kept_e = [ordered_e[idx] for idx in kept]
    bank, align_info = align_conformers(raw_bank, mode="global")
    if len(bank) < cfg.reference_conformers:
        logger.warning(
            f"CONFORGE reference bank auto-capped at {len(bank)} distinct poses "
            f"(cutoff={cutoff:.2f} A [{cutoff_src}]; requested {cfg.reference_conformers})"
        )
    write_sdf(out_path, bank)

    probes = [Chem.RemoveHs(Chem.Mol(m)) for m in bank]
    pair_rmsds = [
        _rmsd(probes[a], probes[b])
        for a in range(len(probes))
        for b in range(a + 1, len(probes))
    ]
    rmsd_span = (
        f"{min(pair_rmsds):.2f}-{max(pair_rmsds):.2f} A" if pair_rmsds else "single-pose"
    )
    e_min = ordered_e[0]
    rel_e = [round(e - e_min, 2) for e in kept_e]
    logger.info(
        f"reference bank (CONFORGE Systematic Best {CONFORGE_FORCE_FIELD}, "
        f"cutoff={cutoff:.2f} A [{cutoff_src}], aligned={align_info['mode']}): "
        f"{len(candidates)} stereo-valid poses (pool<=0.3 A, dE<={CONFORGE_REF_ENERGY_WINDOW:.0f} kcal/mol) -> "
        f"kept {len(bank)} (dE={rel_e} kcal/mol, pairwise RMSD {rmsd_span})"
    )
    return bank


def build_reference(cfg: Config, out_path: Path) -> list[Chem.Mol]:
    """Build a deterministic reference conformer bank for ``cfg.conformer_engine``.

    Dispatches by ``cfg.resolved_reference_selection()``:
    - ``conforge_best_rmsd_pred`` (``CONFORGE``): ``CONFORGE Systematic Best``
      (``MMFF94S_RTOR_NO_ESTAT``, ``sampleAngleTolRanges=True``, ``minRMSD=0.3 A``,
      ``energyWindow=15 kcal/mol``, ``maxOut=200``) -> stereo check -> ascending-energy greedy
      symmetry-aware heavy-atom ``GetBestRMS >= cutoff`` (default ``1.0 * RMSD_pred``).
    - ``sp_mmff94s_rmsd_pred`` (``ETKDGv3``): ``M`` unpruned raw ``ETKDGv3`` conformers ->
      stereo check -> single-point ``MMFF94s(NoEstat)`` ranking (no minimization) -> greedy
      ``GetBestRMS >= cutoff``.
    - ``butina_rmsd_pred`` (``ETKDGv3`` legacy default): ``M`` unpruned raw ``ETKDGv3`` conformers
      -> stereo check -> density-ranked Taylor-Butina clustering at ``cutoff``.
    """
    ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if ref_mol is None:
        raise RuntimeError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    expected_stereo = Chem.MolToSmiles(ref_mol)
    cutoff = resolve_reference_rmsd(ref_mol, cfg.reference_rmsd)
    cutoff_src = "RMSD_pred" if cfg.reference_rmsd is None else "explicit"
    sel_mode = cfg.resolved_reference_selection()

    # 1. Tautomer standardization (preserving query stereochemistry)
    work = Chem.Mol(ref_mol)
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(work)
            if canon is not None and Chem.MolToSmiles(canon) == expected_stereo:
                work = canon
        except Exception:
            pass

    # Enumerate unassigned stereoisomers deterministically (no-op for fully assigned queries)
    stereo_opts = StereoEnumerationOptions(
        tryEmbedding=False,
        onlyUnassigned=True,
        unique=True,
        maxIsomers=max(1, int(cfg.max_isomers)),
        rand=0xC0FFEE,
    )
    enumerated = list(EnumerateStereoisomers(work, options=stereo_opts)) or [work]
    if sel_mode == "conforge_best_rmsd_pred":
        return _build_reference_conforge(
            cfg, enumerated, expected_stereo, cutoff, cutoff_src, out_path
        )

    # 2. Unpruned deterministic ETKDGv3 embedding
    n_isos = len(enumerated)
    base_n = int(cfg.reference_attempts) // n_isos
    rem_n = int(cfg.reference_attempts) % n_isos

    retained: list[Chem.Mol] = []
    total_embedded = 0
    for iso_idx, iso_mol in enumerate(enumerated):
        iso_expected = Chem.MolToSmiles(iso_mol, isomericSmiles=True)
        n_target = base_n + (1 if iso_idx < rem_n else 0)
        if n_target <= 0:
            continue
        embedded = Chem.AddHs(Chem.Mol(iso_mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = REFERENCE_EMBED_SEED + iso_idx
        params.numThreads = 1
        params.pruneRmsThresh = -1.0
        conf_ids = list(
            AllChem.EmbedMultipleConfs(embedded, numConfs=n_target, params=params)
        )
        if not conf_ids:
            params.useRandomCoords = True
            conf_ids = list(
                AllChem.EmbedMultipleConfs(embedded, numConfs=n_target, params=params)
            )
        total_embedded += len(conf_ids)
        for cid in conf_ids:
            if int(cid) < 0:
                continue
            single = Chem.Mol(embedded, True)
            single.AddConformer(embedded.GetConformer(int(cid)), assignId=True)
            if stereo_smiles(single) == iso_expected:
                retained.append(single)

    if total_embedded == 0:
        raise RuntimeError(f"no conformers generated for reference {cfg.reference_smiles!r}")
    if len(retained) != total_embedded:
        logger.warning(
            f"reference embedding dropped {total_embedded - len(retained)} conformers "
            f"not preserving stereochemistry (isomers={n_isos})"
        )
    if not retained:
        raise RuntimeError(
            f"none of {total_embedded} reference conformers preserved stereochemistry {expected_stereo}"
        )

    if sel_mode == "sp_mmff94s_rmsd_pred":
        sp_e = [_single_point_mmff94s_noestat_energy(m) for m in retained]
        order = sorted(range(len(retained)), key=lambda i: (sp_e[i], i))
        ordered_mols = [retained[i] for i in order]
        kept = _greedy_rmsd_select(ordered_mols, cutoff, cfg.reference_conformers)
        raw_bank = [Chem.Mol(ordered_mols[idx]) for idx in kept]
        bank, align_info = align_conformers(raw_bank, mode="global")
        if len(bank) < cfg.reference_conformers:
            logger.warning(
                f"ETKDG SP reference bank auto-capped at {len(bank)} distinct poses "
                f"(cutoff={cutoff:.2f} A [{cutoff_src}]; requested {cfg.reference_conformers})"
            )
        write_sdf(out_path, bank)
        probes = [Chem.RemoveHs(Chem.Mol(m)) for m in bank]
        pair_rmsds = [
            _rmsd(probes[a], probes[b])
            for a in range(len(probes))
            for b in range(a + 1, len(probes))
        ]
        rmsd_span = (
            f"{min(pair_rmsds):.2f}-{max(pair_rmsds):.2f} A" if pair_rmsds else "single-pose"
        )
        logger.info(
            f"reference bank (pure ETKDGv3 {sel_mode}, cutoff={cutoff:.2f} A [{cutoff_src}], "
            f"aligned={align_info['mode']}): {len(retained)} stereo-valid -> kept {len(bank)} "
            f"(pairwise RMSD {rmsd_span})"
        )
        return bank

    # 4. Symmetry-aware heavy-atom pairwise RMSD + density-ranked Taylor-Butina clustering
    heavy_stack = Chem.RemoveHs(Chem.Mol(retained[0], True))
    for single in retained:
        heavy_single = Chem.RemoveHs(single)
        heavy_stack.AddConformer(heavy_single.GetConformer(0), assignId=True)
    n_ret = len(retained)
    if n_ret == 1:
        clusters: tuple[tuple[int, ...], ...] = ((0,),)
    else:
        dists = list(rdMolAlign.GetAllConformerBestRMS(heavy_stack, numThreads=1))
        clusters = Butina.ClusterData(dists, n_ret, cutoff, isDistData=True, reordering=True)

    # 5. Top-K largest-cluster centroids -> rigid-body superposed onto #1 -> SDF
    kept = [int(cluster[0]) for cluster in clusters[: cfg.reference_conformers]]
    kept_sizes = [len(cluster) for cluster in clusters[: cfg.reference_conformers]]
    raw_bank = [Chem.Mol(retained[idx]) for idx in kept]
    bank, align_info = align_conformers(raw_bank, mode="global")
    if len(bank) < cfg.reference_conformers:
        logger.warning(f"reference bank auto-capped at {len(bank)} available Butina clusters (cutoff={cutoff:.2f} A [{cutoff_src}]; requested {cfg.reference_conformers})")
    write_sdf(out_path, bank)

    probes = [Chem.RemoveHs(Chem.Mol(m)) for m in bank]
    pair_rmsds = [
        _rmsd(probes[a], probes[b])
        for a in range(len(probes))
        for b in range(a + 1, len(probes))
    ]
    rmsd_span = (
        f"{min(pair_rmsds):.2f}-{max(pair_rmsds):.2f} A" if pair_rmsds else "single-pose"
    )
    coverage_pct = 100.0 * sum(kept_sizes) / n_ret
    logger.info(
        f"reference bank (pure ETKDGv3 {sel_mode}, cutoff={cutoff:.2f} A [{cutoff_src}], "
        f"aligned={align_info['mode']}): "
        f"{n_ret} stereo-valid embedded -> {len(clusters)} Butina clusters, kept top {len(bank)} "
        f"(sizes={kept_sizes}, {coverage_pct:.1f}% pool coverage, pairwise RMSD {rmsd_span})"
    )
    return bank
