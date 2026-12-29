"""Head-to-head test of Distance-Vector PCA Centroid Selection on ``ETKDGv3`` & ``ETKDGv4`` raw.

Zero-PyTorch, zero-scikit-learn standalone benchmark (fast startup, low worker RAM) comparing the
distance-vector PCA + closest-to-centroid(s) medoid selector suggested for unminimized ``ETKDG``
ensembles against ``Butina_1.0xRP``, ``SP_1.0xRP``, and ``CONFORGE Systematic Best``:

1. **EGCG deep diagnostic (`--egcg-only`):** generates ``M = 250`` unpruned conformers with raw
   ``ETKDGv3`` and raw ``ETKDGv4`` (``DG_EMBEDDING + EmbedFF.UFF``), selects ``K = 4`` via
   ``DistPCA_Centroid``, checks whether ``ETKDGv3`` and ``ETKDGv4`` pick the same top-4 poses
   (exact ``4 x 4`` symmetry-aware ``GetBestRMS`` + Hungarian 1-to-1 matching), tests for
   topological-symmetry duplicate picks (e.g., ``180°`` galloyl/B-ring flips), and compares both
   against ``CONFORGE Systematic Best`` (``CF_Best_1.0xRP``) and ``Butina_1.0xRP``.
2. **Platinum Diverse 2017 (`N = 500`, `K = 1, 2, 4` with `K = 4` headline):** evaluates
   ``ETKDGv3_DistPCA`` and ``ETKDGv4_DistPCA`` directly against ``Butina_1.0xRP``, ``SP_1.0xRP``
   (on the exact same raw pools), and ``CF_Best_1.0xRP`` across heavy-atom RMSD, TFD, 3D ROCS
   ``ComboT_fdef``, steric clashes, internal near-duplicate rate, and CPU speed.

Usage::

    python -m _david.code.micro_studies.conformer.distpca_platinum500_study --egcg-only
    python -m _david.code.micro_studies.conformer.distpca_platinum500_study --limit 500 --n-jobs 3 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import multiprocessing
import os
import tarfile
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Force BLAS/OpenMP single-threaded before numerical/RDKit worker imports.
for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import (
    AllChem,
    ChemicalFeatures,
    TorsionFingerprints,
    rdDistGeom,
    rdMolAlign,
    rdMolDescriptors,
    rdMolTransforms,
    rdShapeAlign,
)
from rdkit.ML.Cluster import Butina
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
EGCG = "C1[C@H]([C@H](OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"
REFERENCE_EMBED_SEED = 1_000_003
DEFAULT_SDF = (
    PROJECT_ROOT
    / "_david"
    / "data"
    / "cache"
    / "references"
    / "platinum_diverse"
    / "platinum_diverse_dataset_2017_01.sdf"
)
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "distpca_etkdg_v3_v4_platinum500"
)
PLATINUM_ZENODO_URL = (
    "https://zenodo.org/api/records/8137603/files/benchmarking_datasets_and_code.tar.gz/content"
)
PLATINUM_TAR_MEMBER = (
    "benchmarking_datasets_and_code/datasets/platinum_diverse_dataset_2017_01.sdf"
)
PLATINUM_SDF_SHA256 = "1f2385a3d1e77bd7416d5fa213f3a3705c8823a04dded5ea942063f2a255f92b"

METHODS: tuple[str, ...] = (
    "CF_Best_1.0xRP",
    "ETKDGv3_DistPCA",
    "ETKDGv4_DistPCA",
    "ETKDGv3_Butina_1.0xRP",
    "ETKDGv4_Butina_1.0xRP",
    "ETKDGv3_SP_1.0xRP",
    "ETKDGv4_SP_1.0xRP",
)
BUDGETS: tuple[int, ...] = (1, 2, 4)
FLEX_BINS: tuple[tuple[str, int, int], ...] = (
    ("rigid_0_2", 0, 2),
    ("intermediate_3_6", 3, 6),
    ("flexible_7plus", 7, 99),
)
MAX_RMS_MATCHES = 100
_NON_AROM_SP3_RING_ATOM = Chem.MolFromSmarts("[!a;R;^3]")
_PT = Chem.GetPeriodicTable()
_AXIS_SIGN_FLIPS = (
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
)
_COLOR_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)
_FAMILY_TO_COLOR = {
    "Donor": "donor",
    "Acceptor": "acceptor",
    "PosIonizable": "cation",
    "NegIonizable": "anion",
    "Aromatic": "rings",
    "Hydrophobe": "hydrophobe",
}
_HAS_ALIGN_SHAPES_NO_NORM = hasattr(rdShapeAlign, "AlignShapes") and hasattr(
    rdShapeAlign.ShapeInputOptions(), "normalize"
)

_W_CG_BEST: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None


@dataclass(frozen=True)
class DistPCAConfig:
    """Immutable configuration for the EGCG & Platinum-500 ``DistPCA`` comparison study."""

    sdf_path: Path = DEFAULT_SDF
    out_dir: Path = DEFAULT_OUT_DIR
    limit: int = 500
    sample_seed: int = 42
    m_pool: int = 50
    egcg_m_pool: int = 250
    etkdg_timeout_s: int = 60
    conforge_timeout_ms: int = 15_000
    n_jobs: int = 3
    resume: bool = False


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write and ``fsync`` UTF-8 text to ``path`` via sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_platinum_sdf(sdf_path: Path) -> None:
    """Ensure ``sdf_path`` exists, auto-downloading and SHA-256-verifying ``DEFAULT_SDF``."""
    if sdf_path.is_file():
        return
    if sdf_path.resolve() != DEFAULT_SDF.resolve():
        raise FileNotFoundError(f"Platinum SDF not found: {sdf_path}")
    sdf_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(PLATINUM_ZENODO_URL, headers={"User-Agent": "DrugEx-Research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        archive_bytes = resp.read()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        member = tf.extractfile(PLATINUM_TAR_MEMBER)
        if member is None:
            raise RuntimeError(f"Archive missing member {PLATINUM_TAR_MEMBER!r}")
        sdf_bytes = member.read()
    digest = hashlib.sha256(sdf_bytes).hexdigest()
    if digest != PLATINUM_SDF_SHA256:
        raise RuntimeError(f"SHA-256 mismatch: expected {PLATINUM_SDF_SHA256}, got {digest}")
    tmp_path = sdf_path.with_name(f".{sdf_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(sdf_bytes)
        os.replace(tmp_path, sdf_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _pubchem3d_rmsd_cutoff(mol: Chem.Mol) -> float:
    """PubChem3D size/flexibility-scaled exclusion radius ``RMSD_pred`` (Bolton et al. 2011 Eq. 5)."""
    nha = rdMolDescriptors.CalcNumHeavyAtoms(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    nara = len(mol.GetSubstructMatches(_NON_AROM_SP3_RING_ATOM))
    er = rb + nara / 5.0
    raw = 0.219 + 0.0099 * nha + 0.040 * er
    return round(max(0.4, round(raw / 0.2) * 0.2), 1)


def _stereo_smiles(mol: Chem.Mol | None) -> str:
    """Canonical isomeric SMILES recovered from 3D coordinates (``''`` on failure)."""
    if mol is None or mol.GetNumConformers() == 0:
        return ""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        return Chem.MolToSmiles(Chem.RemoveHs(probe), isomericSmiles=True)
    except Exception:
        return ""


def _init_worker(timeout_ms: int) -> None:
    """Initialize one persistent CDPKit ``CONFORGE Systematic Best`` generator per worker."""
    global _W_CG_BEST, _W_CChem, _W_CBase, _W_ConfGen
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase, _W_CChem, _W_ConfGen = CBase, CChem, ConfGen
    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = True
    s.minRMSD = 0.3
    s.energyWindow = 15.0
    s.maxNumOutputConformers = 200
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = int(timeout_ms)
    _W_CG_BEST = cg


def _annotate_fdef_heavy(mol: Chem.Mol) -> Chem.Mol:
    """Annotate ``PUBCHEM_PHARMACOPHORE_FEATURES`` via H-suppressed ``BaseFeatures.fdef``."""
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


def _canonicalize_conformer_deterministic(mol: Chem.Mol, conf_id: int) -> None:
    """Align conformer to unique right-handed principal-axis frame (exact parity with ``rocs.py``)."""
    try:
        conf = mol.GetConformer(conf_id)
        xf = rdMolTransforms.ComputeCanonicalTransform(conf)
        if float(np.linalg.det(xf[:3, :3])) < 0.0:
            xf[2, :3] *= -1.0
            xf[2, 3] *= -1.0
        rdMolTransforms.TransformConformer(conf, xf)

        pts = np.asarray(conf.GetPositions(), dtype=float)
        if pts.shape[0] < 3:
            return
        heavy_idx = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
        use_idx = heavy_idx if heavy_idx else list(range(pts.shape[0]))
        hpts = pts[use_idx]
        z_weights = np.asarray([mol.GetAtomWithIdx(i).GetAtomicNum() for i in use_idx], dtype=float)

        def _axis_sign(col: np.ndarray) -> float | None:
            for moment in (
                float(np.sum(col**3)),
                float(np.sum(z_weights * col)),
                float(np.sum(z_weights * (col**3))),
            ):
                if abs(moment) > 1e-6:
                    return -1.0 if moment < 0.0 else 1.0
            return None

        sx, sy, sz = _axis_sign(hpts[:, 0]), _axis_sign(hpts[:, 1]), _axis_sign(hpts[:, 2])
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
    except (RuntimeError, ValueError):
        pass


def _prepare_ref_rocs(ref_mol: Chem.Mol) -> Any:
    """Prepare one canonicalized ``ShapeInput`` for ``rdShapeAlign`` with ``BaseFeatures.fdef``."""
    ref_work = Chem.Mol(ref_mol)
    _annotate_fdef_heavy(ref_work)
    _canonicalize_conformer_deterministic(ref_work, 0)
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False
    return rdShapeAlign.PrepareConformer(ref_work, 0, opts)


def _rocs_combo_fdef(probe: Chem.Mol, ref_shape_input: Any) -> float:
    """Compute exact 4-orientation ``rdShapeAlign`` ``TanimotoCombo_fdef`` (``opt_param = 0.5``)."""
    work = Chem.Mol(probe)
    _annotate_fdef_heavy(work)
    _canonicalize_conformer_deterministic(work, 0)
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False

    best = 0.0
    for sx, sy, sz in _AXIS_SIGN_FLIPS:
        try:
            copy = Chem.Mol(work)
            if sx < 0.0 or sy < 0.0 or sz < 0.0:
                rdMolTransforms.TransformConformer(copy.GetConformer(0), np.diag([sx, sy, sz, 1.0]))
            if _HAS_ALIGN_SHAPES_NO_NORM:
                p_si = rdShapeAlign.PrepareConformer(copy, 0, opts)
                st, ct, _ = rdShapeAlign.AlignShapes(ref_shape_input, p_si, opt_param=0.5)
            else:
                st, ct = rdShapeAlign.AlignMol(
                    ref_shape_input, copy, probeConfId=0, opt_param=0.5, useColors=True
                )
            combo = float(st) + float(ct)
            if math.isfinite(combo) and combo > best:
                best = combo
        except Exception:
            continue
    return best


def _kmeans_numpy(
    scores: np.ndarray, n_clusters: int, *, n_init: int = 10, seed: int = 42, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy ``k-means++`` with empty-cluster relocation."""
    n, _ = scores.shape
    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=int)
    best_centers = scores[:n_clusters].copy()

    for _ in range(n_init):
        # k-means++ seeding
        c_idx = [int(rng.integers(0, n))]
        for _c in range(1, n_clusters):
            cur = scores[c_idx]
            d2 = np.min(np.sum((scores[:, None, :] - cur[None, :, :]) ** 2, axis=-1), axis=1)
            total = float(np.sum(d2))
            if total <= 1e-18:
                avail = [i for i in range(n) if i not in c_idx]
                c_idx.append(avail[0] if avail else 0)
            else:
                probs = d2 / total
                c_idx.append(int(rng.choice(n, p=probs)))
        centers = scores[c_idx].copy()

        labels = np.zeros(n, dtype=int)
        for _it in range(max_iter):
            d2_mat = np.sum((scores[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            new_labels = np.argmin(d2_mat, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for cid in range(n_clusters):
                mask = labels == cid
                if np.any(mask):
                    centers[cid] = scores[mask].mean(axis=0)
                else:
                    # Pick farthest point from a multi-member cluster so singletons are never stolen
                    counts = np.bincount(labels, minlength=n_clusters)
                    donor_mask = counts[labels] > 1
                    pt_d2 = np.sum((scores - centers[labels]) ** 2, axis=1)
                    if np.any(donor_mask):
                        pt_d2 = np.where(donor_mask, pt_d2, -1.0)
                    far = int(np.argmax(pt_d2))
                    centers[cid] = scores[far]
                    labels[far] = cid
        d2_mat = np.sum((scores[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(d2_mat, axis=1)
        inertia = float(np.sum((scores - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers


def _select_dist_pca_centroids(
    h_stack: Chem.Mol, *, n_components: int = 5, seed: int = 42
) -> dict[int, list[int]]:
    """Select conformer indices closest to centroid(s) after PCA on heavy atom-atom distances."""
    n_confs = h_stack.GetNumConformers()
    n_atoms = h_stack.GetNumAtoms()
    if n_confs == 0:
        return {k: [] for k in BUDGETS}
    if n_confs == 1 or n_atoms < 2:
        return {k: [0] for k in BUDGETS}

    iu, ju = np.triu_indices(n_atoms, k=1)
    x = np.empty((n_confs, len(iu)), dtype=np.float64)
    for ci in range(n_confs):
        pos = np.asarray(h_stack.GetConformer(ci).GetPositions(), dtype=np.float64)
        diff = pos[iu] - pos[ju]
        x[ci] = np.sqrt(np.sum(diff * diff, axis=-1))

    xc = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    n_nonzero = int(np.sum(s > 1e-9))
    if n_nonzero == 0:
        return {k: [0] for k in BUDGETS}
    d = min(int(n_components), n_nonzero)
    scores = u[:, :d] * s[:d]

    k1_idx = int(np.argmin(np.sum(scores * scores, axis=1)))
    n_uniq = len(np.unique(np.round(scores, 6), axis=0))
    out: dict[int, list[int]] = {}
    for k in BUDGETS:
        if k == 1:
            out[k] = [k1_idx]
            continue
        if n_confs <= k:
            out[k] = list(range(n_confs))
            continue
        n_cl = min(k, max(1, n_uniq))
        if n_cl == 1:
            out[k] = [k1_idx]
            continue
        labels, centers = _kmeans_numpy(scores, n_cl, n_init=10, seed=seed)
        counts = sorted([(int(np.sum(labels == c)), c) for c in range(n_cl)], key=lambda t: (-t[0], t[1]))
        picked: list[int] = []
        for _, cid in counts:
            members = np.flatnonzero(labels == cid)
            if len(members) == 0:
                continue
            d2 = np.sum((scores[members] - centers[cid]) ** 2, axis=1)
            best = int(members[int(np.argmin(d2))])
            if best not in picked:
                picked.append(best)
        out[k] = picked if picked else [k1_idx]
    return out


def _build_heavy_stack(mols: Sequence[Chem.Mol]) -> Chem.Mol:
    """Combine single-conformer H-bearing molecules into one heavy-atom multi-conformer ``Mol``."""
    base = Chem.RemoveHs(Chem.Mol(mols[0]))
    stack = Chem.Mol(base, True)
    for m in mols:
        nh = Chem.RemoveHs(Chem.Mol(m))
        stack.AddConformer(nh.GetConformer(0), assignId=True)
    return stack


def _pairwise_rmsd_condensed(heavy_stack: Chem.Mol) -> tuple[list[float], np.ndarray]:
    """Compute symmetry-aware heavy-atom pairwise RMSD matrix with bounded automorphisms."""
    n = heavy_stack.GetNumConformers()
    mat = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return [], mat
    dists = list(
        rdMolAlign.GetAllConformerBestRMS(heavy_stack, numThreads=1, maxMatches=MAX_RMS_MATCHES)
    )
    k = 0
    for i in range(1, n):
        for j in range(i):
            d = float(dists[k])
            mat[i, j] = d
            mat[j, i] = d
            k += 1
    return dists, mat


def _greedy_radius_order(
    rmat: np.ndarray, rank_order: Sequence[int], cutoff: float, k_max: int
) -> list[int]:
    """Greedily pick up to ``k_max`` indices separated by pairwise RMSD ``>= cutoff``."""
    chosen: list[int] = []
    for idx in rank_order:
        if all(rmat[idx, prev] >= cutoff for prev in chosen):
            chosen.append(int(idx))
            if len(chosen) >= k_max:
                break
    return chosen


def _greedy_rmsd_select(ordered_mols: Sequence[Chem.Mol], cutoff: float, k_max: int) -> list[int]:
    """Lazy greedy RMSD selection across ``ordered_mols`` (exact parity with production ``CONFORGE``)."""
    chosen: list[int] = []
    chosen_nh: list[Chem.Mol] = []
    for idx, mol in enumerate(ordered_mols):
        probe_nh = Chem.RemoveHs(Chem.Mol(mol))
        if all(
            float(rdMolAlign.GetBestRMS(Chem.Mol(probe_nh), prev, maxMatches=MAX_RMS_MATCHES)) >= cutoff
            for prev in chosen_nh
        ):
            chosen.append(idx)
            chosen_nh.append(probe_nh)
            if len(chosen) >= k_max:
                break
    return chosen


def _single_point_mmff94s_noestat_energies(mol: Chem.Mol) -> list[float]:
    """Single-point ``MMFF94s(NoEstat)`` (fallback ``UFF``) energies across all conformers."""
    n = mol.GetNumConformers()
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is not None:
        props.SetMMFFEleTerm(False)
    energies: list[float] = []
    for cid in range(n):
        e = float("inf")
        try:
            ff = (
                AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
                if props is not None
                else None
            )
            if ff is None:
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            if ff is not None:
                val = float(ff.CalcEnergy())
                if math.isfinite(val):
                    e = val
        except Exception:
            pass
        energies.append(e)
    return energies


def _embed_etkdg_pool(
    mol_2d: Chem.Mol,
    expected_stereo: str,
    *,
    version: int,
    m_pool: int,
    timeout_s: int,
    num_threads: int = 1,
) -> tuple[list[Chem.Mol], float]:
    """Chunk-embed ``m_pool`` unpruned ``ETKDGv3``/``ETKDGv4`` (DG+UFF) conformers and stereo-filter."""
    t0 = time.perf_counter()
    emb = Chem.AddHs(Chem.Mol(mol_2d))
    chunk_size = min(10 if num_threads == 1 else 50, max(1, int(m_pool)))
    n_chunks = max(1, math.ceil(int(m_pool) / chunk_size))
    per_chunk_timeout = max(12, math.ceil(int(timeout_s) / n_chunks) + 5)

    def _make_params(seed: int, t_lim: int, rand: bool) -> Any:
        p = rdDistGeom.ETKDGv4() if version == 4 else rdDistGeom.ETKDGv3()
        p.randomSeed = int(seed)
        p.numThreads = int(num_threads)
        p.clearConfs = False
        p.pruneRmsThresh = -1.0
        p.timeout = max(1, int(t_lim))
        p.useRandomCoords = bool(rand)
        if version == 4 and not rand:
            p.initialEmbeddingMode = rdDistGeom.DG_EMBEDDING
            p.embedForceField = rdDistGeom.EmbedFF.UFF
        return p

    try:
        remaining = int(m_pool)
        chunk_idx = 0
        while remaining > 0 and (time.perf_counter() - t0) < float(timeout_s):
            n_now = min(chunk_size, remaining)
            left_s = max(1, int(math.ceil(float(timeout_s) - (time.perf_counter() - t0))))
            rdDistGeom.EmbedMultipleConfs(
                emb,
                numConfs=n_now,
                params=_make_params(REFERENCE_EMBED_SEED + 100 * chunk_idx, min(per_chunk_timeout, left_s), False),
            )
            remaining -= n_now
            chunk_idx += 1
            if chunk_idx >= 2 and emb.GetNumConformers() == 0:
                break

        if emb.GetNumConformers() == 0 and (time.perf_counter() - t0) < 0.8 * float(timeout_s):
            remaining = int(m_pool)
            chunk_idx = 0
            while remaining > 0 and (time.perf_counter() - t0) < float(timeout_s):
                n_now = min(chunk_size, remaining)
                left_s = max(1, int(math.ceil(float(timeout_s) - (time.perf_counter() - t0))))
                rdDistGeom.EmbedMultipleConfs(
                    emb,
                    numConfs=n_now,
                    params=_make_params(
                        REFERENCE_EMBED_SEED + 10_000 + 100 * chunk_idx,
                        min(per_chunk_timeout, left_s),
                        True,
                    ),
                )
                remaining -= n_now
                chunk_idx += 1
    except Exception:
        return [], time.perf_counter() - t0

    raw: list[Chem.Mol] = []
    for conf in emb.GetConformers():
        if conf.GetId() < 0:
            continue
        single = Chem.Mol(emb, True)
        single.AddConformer(conf, assignId=True)
        raw.append(single)
    valid = [m for m in raw if _stereo_smiles(m) == expected_stereo]
    return valid, time.perf_counter() - t0


def _run_conforge_best(smi: str, expected_stereo: str) -> tuple[list[Chem.Mol], float]:
    """Generate stereo-verified ``CONFORGE Systematic Best`` poses sorted by energy."""
    t0 = time.perf_counter()
    try:
        cmol = _W_CChem.BasicMolecule()
        if not _W_CChem.parseSMILES(smi, cmol):
            return [], time.perf_counter() - t0
        _W_ConfGen.prepareForConformerGeneration(cmol)
        rc = _W_CG_BEST.generate(cmol)
        to_codes = {
            getattr(_W_ConfGen.ReturnCode, "TIMEOUT", -999),
            getattr(_W_ConfGen.ReturnCode, "FRAGMENT_CONF_GEN_TIMEOUT", -999),
        }
        if rc in to_codes:
            return [], time.perf_counter() - t0
        n_gen = int(_W_CG_BEST.getNumConformers())
        mols: list[Chem.Mol] = []
        if n_gen > 0:
            _W_CG_BEST.setConformers(cmol)
            oss = _W_CBase.StringIOStream()
            writer = _W_CChem.SDFMolecularGraphWriter(oss)
            _W_CChem.setMultiConfExportParameter(writer, True)
            _W_CChem.setCoordinatesDimensionParameter(writer, 3)
            writer.write(cmol)
            writer.close()
            suppl = Chem.SDMolSupplier()
            suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
            for rd_mol in suppl:
                if rd_mol is not None and _stereo_smiles(rd_mol) == expected_stereo:
                    mols.append(rd_mol)
        return mols, time.perf_counter() - t0
    except Exception:
        return [], time.perf_counter() - t0


def _nonbonded_clash_ratios(mol: Chem.Mol) -> tuple[float, float]:
    """Return ``(min_all_ratio, min_heavy_ratio)`` of ``d / (R_vdW_i + R_vdW_j)`` for >= 1-4 pairs."""
    n = mol.GetNumAtoms()
    if n < 2 or mol.GetNumConformers() == 0:
        return 2.0, 2.0
    pos = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64)
    z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)], dtype=int)
    r_vdw = np.array([_PT.GetRvdw(int(zi)) for zi in z], dtype=np.float64)
    dm = Chem.GetDistanceMatrix(mol)
    mask = np.triu(dm >= 3.0, k=1)
    if not np.any(mask):
        return 2.0, 2.0
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    ratios = dist / np.maximum(r_vdw[:, None] + r_vdw[None, :], 1e-6)
    min_all = float(np.min(ratios[mask]))
    h_mask = mask & (z[:, None] > 1) & (z[None, :] > 1)
    min_heavy = float(np.min(ratios[h_mask])) if np.any(h_mask) else 2.0
    return min_all, min_heavy


def _bank_clash_flags(
    mols: Sequence[Chem.Mol], cache_clash: dict[int, tuple[float, float]]
) -> tuple[float, float]:
    """Return ``(any_all_lt070, any_heavy_lt070)`` steric clash flags for ``mols``."""
    if not mols:
        return float("nan"), float("nan")
    min_all, min_hvy = 2.0, 2.0
    for m in mols:
        key = id(m)
        if key not in cache_clash:
            cache_clash[key] = _nonbonded_clash_ratios(m)
        ra, rh = cache_clash[key]
        min_all = min(min_all, ra)
        min_hvy = min(min_hvy, rh)
    return float(min_all < 0.70), float(min_hvy < 0.70)


def _sym_rmsd(m1: Chem.Mol, m2: Chem.Mol) -> float:
    """Symmetry-aware heavy-atom RMSD (``GetBestRMS``, A) with bounded automorphisms."""
    return float(
        rdMolAlign.GetBestRMS(
            Chem.RemoveHs(Chem.Mol(m1)), Chem.RemoveHs(Chem.Mol(m2)), maxMatches=MAX_RMS_MATCHES
        )
    )


def _cross_rmsd_matrix(set_a: Sequence[Chem.Mol], set_b: Sequence[Chem.Mol]) -> np.ndarray:
    """Pairwise symmetry-aware heavy-atom ``GetBestRMS`` matrix between two conformer banks."""
    mat = np.full((len(set_a), len(set_b)), float("nan"), dtype=np.float64)
    a_nh = [Chem.RemoveHs(Chem.Mol(m)) for m in set_a]
    b_nh = [Chem.RemoveHs(Chem.Mol(m)) for m in set_b]
    for i, ma in enumerate(a_nh):
        for j, mb in enumerate(b_nh):
            mat[i, j] = float(rdMolAlign.GetBestRMS(Chem.Mol(ma), mb, maxMatches=MAX_RMS_MATCHES))
    return mat


def _min_internal_rmsd(mols: Sequence[Chem.Mol]) -> float:
    """Minimum off-diagonal symmetry-aware heavy-atom RMSD inside ``mols`` (``inf`` if ``K_eff == 1``)."""
    if not mols:
        return float("nan")
    if len(mols) == 1:
        return float("inf")
    nh = [Chem.RemoveHs(Chem.Mol(m)) for m in mols]
    best = float("inf")
    for i in range(len(nh)):
        for j in range(i + 1, len(nh)):
            d = float(rdMolAlign.GetBestRMS(Chem.Mol(nh[i]), nh[j], maxMatches=MAX_RMS_MATCHES))
            if d < best:
                best = d
    return best if math.isfinite(best) else float("nan")


def _mmff94s_d78_relax_energy(mol: Chem.Mol, max_iters: int = 500) -> tuple[float, float]:
    """Return ``(relaxed_energy_kcal, drift_rmsd_A)`` under ``MMFF94s(D=78.4)``."""
    work = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if props is None:
        return float("nan"), float("nan")
    props.SetMMFFDielectricConstant(78.4)
    props.SetMMFFDielectricModel(1)
    ff = AllChem.MMFFGetMoleculeForceField(work, props, confId=0)
    if ff is None:
        return float("nan"), float("nan")
    ff.Minimize(maxIts=int(max_iters))
    return float(ff.CalcEnergy()), _sym_rmsd(mol, work)


def _dist_pca_diagnostics(pool: Sequence[Chem.Mol], k: int = 4) -> dict[str, Any]:
    """Run ``DistPCA_Centroid`` with full variance and cluster-size diagnostics."""
    if not pool:
        return {
            "n_confs": 0,
            "n_dist_pairs": 0,
            "pc_var_ratio_top5": [],
            "pc_var_cum_top5": 0.0,
            "picked_idx": [],
            "cluster_sizes": [],
            "picked_mols": [],
        }
    h_stack = _build_heavy_stack(pool)
    n_confs = h_stack.GetNumConformers()
    n_atoms = h_stack.GetNumAtoms()
    iu, ju = np.triu_indices(n_atoms, k=1)
    x = np.empty((n_confs, len(iu)), dtype=np.float64)
    for ci in range(n_confs):
        pos = np.asarray(h_stack.GetConformer(ci).GetPositions(), dtype=np.float64)
        diff = pos[iu] - pos[ju]
        x[ci] = np.sqrt(np.sum(diff * diff, axis=-1))
    xc = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    var = s**2
    var_ratio = var / max(float(np.sum(var)), 1e-12)
    n_nonzero = int(np.sum(s > 1e-9))
    if n_nonzero == 0 or n_confs <= 1:
        return {
            "n_confs": n_confs,
            "n_dist_pairs": int(len(iu)),
            "pc_var_ratio_top5": [round(float(v), 4) for v in var_ratio[:5]],
            "pc_var_cum_top5": round(float(np.sum(var_ratio[:5])), 4),
            "picked_idx": [0],
            "cluster_sizes": [n_confs],
            "picked_mols": [pool[0]],
        }
    d = min(5, n_nonzero)
    scores = u[:, :d] * s[:d]
    n_cl = min(k, n_confs, max(1, len(np.unique(np.round(scores, 6), axis=0))))

    labels, centers = _kmeans_numpy(scores, n_cl, n_init=10, seed=42)
    counts = sorted([(int(np.sum(labels == c)), c) for c in range(n_cl)], key=lambda t: (-t[0], t[1]))
    picked_idx: list[int] = []
    cluster_sizes: list[int] = []
    for cnt, cid in counts:
        members = np.flatnonzero(labels == cid)
        if len(members) == 0:
            continue
        d2 = np.sum((scores[members] - centers[cid]) ** 2, axis=1)
        picked_idx.append(int(members[int(np.argmin(d2))]))
        cluster_sizes.append(cnt)
    return {
        "n_confs": n_confs,
        "n_dist_pairs": int(len(iu)),
        "pc_var_ratio_top5": [round(float(v), 4) for v in var_ratio[:5]],
        "pc_var_cum_top5": round(float(np.sum(var_ratio[:5])), 4),
        "picked_idx": picked_idx,
        "cluster_sizes": cluster_sizes,
        "picked_mols": [pool[i] for i in picked_idx],
    }


def run_egcg_check(cfg: DistPCAConfig) -> dict[str, Any]:
    """Compare ``DistPCA_Centroid`` (``K = 4``) on raw ``ETKDGv3`` vs raw ``ETKDGv4`` on EGCG."""
    RDLogger.DisableLog("rdApp.*")
    _init_worker(cfg.conforge_timeout_ms)
    mol_2d = Chem.MolFromSmiles(EGCG)
    assert mol_2d is not None
    expected_stereo = Chem.MolToSmiles(mol_2d, isomericSmiles=True)
    rmsd_pred = _pubchem3d_rmsd_cutoff(mol_2d)
    egcg_threads = max(1, cfg.n_jobs if cfg.n_jobs > 0 else (os.cpu_count() or 1))

    p_v3, t_v3 = _embed_etkdg_pool(
        mol_2d,
        expected_stereo,
        version=3,
        m_pool=cfg.egcg_m_pool,
        timeout_s=max(240, cfg.etkdg_timeout_s),
        num_threads=egcg_threads,
    )
    p_v4, t_v4 = _embed_etkdg_pool(
        mol_2d,
        expected_stereo,
        version=4,
        m_pool=cfg.egcg_m_pool,
        timeout_s=max(240, cfg.etkdg_timeout_s),
        num_threads=egcg_threads,
    )
    cf_mols, t_cf = _run_conforge_best(expected_stereo, expected_stereo)
    cf_idx = _greedy_rmsd_select(cf_mols, 1.0 * rmsd_pred, 4)
    cf_top4 = [cf_mols[i] for i in cf_idx]

    d_v3, _ = _pairwise_rmsd_condensed(_build_heavy_stack(p_v3))
    cl_v3 = Butina.ClusterData(d_v3, len(p_v3), rmsd_pred, isDistData=True, reordering=True)
    v3_but4 = [p_v3[int(c[0])] for c in cl_v3[:4]]
    v3_but_sizes = [len(c) for c in cl_v3[:4]]

    d_v4, _ = _pairwise_rmsd_condensed(_build_heavy_stack(p_v4))
    cl_v4 = Butina.ClusterData(d_v4, len(p_v4), rmsd_pred, isDistData=True, reordering=True)
    v4_but4 = [p_v4[int(c[0])] for c in cl_v4[:4]]
    v4_but_sizes = [len(c) for c in cl_v4[:4]]

    pca_v3 = _dist_pca_diagnostics(p_v3, k=4)
    pca_v4 = _dist_pca_diagnostics(p_v4, k=4)
    m3 = pca_v3["picked_mols"]
    m4 = pca_v4["picked_mols"]

    cf_rel_e = [_mmff94s_d78_relax_energy(m)[0] for m in cf_top4]
    v3_rel = [_mmff94s_d78_relax_energy(m) for m in m3]
    v4_rel = [_mmff94s_d78_relax_energy(m) for m in m4]
    finite_e = [e for e in (cf_rel_e + [e for e, _ in v3_rel] + [e for e, _ in v4_rel]) if math.isfinite(e)]
    e_global_min = min(finite_e) if finite_e else float("nan")

    mat_v3_v4 = _cross_rmsd_matrix(m3, m4)
    r_ind, c_ind = linear_sum_assignment(mat_v3_v4)
    hung_v3_v4 = [(int(i), int(j), round(float(mat_v3_v4[i, j]), 3)) for i, j in zip(r_ind, c_ind)]

    mat_v3_cf = _cross_rmsd_matrix(m3, cf_top4)
    mat_v4_cf = _cross_rmsd_matrix(m4, cf_top4)
    mat_v3_but = _cross_rmsd_matrix(m3, v3_but4)
    mat_v4_but = _cross_rmsd_matrix(m4, v4_but4)
    mat_but3_but4 = _cross_rmsd_matrix(v3_but4, v4_but4)
    rb, cb = linear_sum_assignment(mat_but3_but4)
    hung_but = [(int(i), int(j), round(float(mat_but3_but4[i, j]), 3)) for i, j in zip(rb, cb)]

    def _direct_rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
        return float(rdMolAlign.AlignMol(Chem.RemoveHs(Chem.Mol(a)), Chem.RemoveHs(Chem.Mol(b))))

    def _pair_dup_info(mols: Sequence[Chem.Mol]) -> list[dict[str, Any]]:
        pairs: list[dict[str, Any]] = []
        for i in range(len(mols)):
            for j in range(i + 1, len(mols)):
                sym_r = _sym_rmsd(mols[i], mols[j])
                dir_r = _direct_rmsd(mols[i], mols[j])
                pairs.append(
                    {
                        "pair": f"#{i + 1}-#{j + 1}",
                        "sym_rmsd": round(sym_r, 3),
                        "direct_rmsd": round(dir_r, 3),
                        "ring_flip_split": bool(sym_r < 0.60 and dir_r - sym_r > 0.50),
                    }
                )
        return pairs

    summary: dict[str, Any] = {
        "rdkit_version": rdkit.__version__,
        "egcg_rmsd_pred": rmsd_pred,
        "m_pool": cfg.egcg_m_pool,
        "n_v3": len(p_v3),
        "n_v4": len(p_v4),
        "n_cf": len(cf_mols),
        "t_v3_s": round(t_v3, 2),
        "t_v4_s": round(t_v4, 2),
        "t_cf_s": round(t_cf, 2),
        "v3_pca": {k: v for k, v in pca_v3.items() if k != "picked_mols"},
        "v4_pca": {k: v for k, v in pca_v4.items() if k != "picked_mols"},
        "v3_butina_top4_sizes": v3_but_sizes,
        "v4_butina_top4_sizes": v4_but_sizes,
        "e_global_min_mmff94s_d78": round(e_global_min, 2) if math.isfinite(e_global_min) else float("nan"),
        "cf_top4_dE": [round(e - e_global_min, 2) for e in cf_rel_e],
        "v3_pca_dE": [round(e - e_global_min, 2) for e, _ in v3_rel],
        "v4_pca_dE": [round(e - e_global_min, 2) for e, _ in v4_rel],
        "mat_v3_vs_v4": np.round(mat_v3_v4, 3).tolist(),
        "hungarian_v3_vs_v4": hung_v3_v4,
        "hungarian_v3_vs_v4_mean": round(float(np.mean([x[2] for x in hung_v3_v4])), 3) if hung_v3_v4 else float("nan"),
        "hungarian_v3_vs_v4_max": round(float(np.max([x[2] for x in hung_v3_v4])), 3) if hung_v3_v4 else float("nan"),
        "hungarian_butina_v3_vs_v4": hung_but,
        "v3_self_pairs": _pair_dup_info(m3),
        "v4_self_pairs": _pair_dup_info(m4),
        "v3_vs_cf_min": [round(float(np.min(mat_v3_cf[i])), 3) for i in range(mat_v3_cf.shape[0])],
        "v3_vs_cf_best_idx": [int(np.argmin(mat_v3_cf[i])) + 1 for i in range(mat_v3_cf.shape[0])],
        "v4_vs_cf_min": [round(float(np.min(mat_v4_cf[i])), 3) for i in range(mat_v4_cf.shape[0])],
        "v4_vs_cf_best_idx": [int(np.argmin(mat_v4_cf[i])) + 1 for i in range(mat_v4_cf.shape[0])],
        "cf_covered_by_v3_pca": [round(float(np.min(mat_v3_cf[:, j])), 3) for j in range(mat_v3_cf.shape[1])],
        "cf_covered_by_v4_pca": [round(float(np.min(mat_v4_cf[:, j])), 3) for j in range(mat_v4_cf.shape[1])],
        "v3_vs_butina_min": [round(float(np.min(mat_v3_but[i])), 3) for i in range(mat_v3_but.shape[0])],
        "v4_vs_butina_min": [round(float(np.min(mat_v4_but[i])), 3) for i in range(mat_v4_but.shape[0])],
        "mat_v3_cf": np.round(mat_v3_cf, 3).tolist(),
        "mat_v4_cf": np.round(mat_v4_cf, 3).tolist(),
    }

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(cfg.out_dir / "egcg_distpca_check.json", json.dumps(summary, indent=2) + "\n")
    return summary


def _eval_bank_metrics(
    mols: Sequence[Chem.Mol],
    crys_nh: Chem.Mol,
    crys_rocs_ref: Any,
    cache_rms: dict[int, float],
    cache_tfd: dict[int, float],
    cache_rocs: dict[int, float],
) -> tuple[float, float, float]:
    """Return ``(min_RMSD, min_TFD, max_ComboT_fdef)`` of ``mols`` vs. crystal pose."""
    if not mols:
        return float("nan"), float("nan"), float("nan")
    best_rms = float("inf")
    best_tfd = float("inf")
    best_rocs = -1.0
    for m in mols:
        key = id(m)
        if key not in cache_rms:
            m_nh = Chem.RemoveHs(Chem.Mol(m))
            rms_v = float(
                rdMolAlign.GetBestRMS(Chem.Mol(m_nh), crys_nh, maxMatches=MAX_RMS_MATCHES)
            )
            try:
                tfd_raw = float(TorsionFingerprints.GetTFDBetweenMolecules(crys_nh, m_nh))
                tfd_v = tfd_raw if math.isfinite(tfd_raw) else float("nan")
            except Exception:
                tfd_v = float("nan")
            rocs_v = _rocs_combo_fdef(m, crys_rocs_ref)
            cache_rms[key] = rms_v
            cache_tfd[key] = tfd_v
            cache_rocs[key] = rocs_v
        if cache_rms[key] < best_rms:
            best_rms = cache_rms[key]
        if math.isfinite(cache_tfd[key]) and cache_tfd[key] < best_tfd:
            best_tfd = cache_tfd[key]
        if cache_rocs[key] > best_rocs:
            best_rocs = cache_rocs[key]
    return (
        best_rms if math.isfinite(best_rms) else float("nan"),
        best_tfd if math.isfinite(best_tfd) else float("nan"),
        best_rocs if best_rocs >= 0.0 else float("nan"),
    )


def _evaluate_one_platinum_mol(args: tuple[int, str, str, DistPCAConfig]) -> dict[str, Any]:
    """Evaluate ``DistPCA``, ``Butina``, ``SP``, and ``CF_Best`` on one Platinum crystal ligand."""
    idx, name, mol_block, cfg = args
    try:
        return _evaluate_one_platinum_inner(idx, name, mol_block, cfg)
    except Exception as exc:
        logger.warning(f"Molecule idx={idx} ({name}) failed: {exc!r}")
        return {"idx": idx, "name": name, "ok": False, "error": repr(exc)}


def _evaluate_one_platinum_inner(
    idx: int, name: str, mol_block: str, cfg: DistPCAConfig
) -> dict[str, Any]:
    """Inner per-molecule evaluator wrapped by :func:`_evaluate_one_platinum_mol`."""
    crys = Chem.MolFromMolBlock(mol_block, removeHs=False)
    if crys is None:
        return {"idx": idx, "name": name, "ok": False}

    Chem.AssignStereochemistryFrom3D(crys)
    crys_nh = Chem.RemoveHs(Chem.Mol(crys))
    smi = Chem.MolToSmiles(crys_nh, isomericSmiles=True)
    mol_2d = Chem.MolFromSmiles(smi)
    if mol_2d is None:
        return {"idx": idx, "name": name, "ok": False}

    expected_stereo = Chem.MolToSmiles(mol_2d, isomericSmiles=True)
    nha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol_2d))
    rot_b = int(rdMolDescriptors.CalcNumRotatableBonds(mol_2d))
    rmsd_pred = _pubchem3d_rmsd_cutoff(mol_2d)
    flex_bin = (
        "rigid_0_2" if rot_b <= 2 else ("intermediate_3_6" if rot_b <= 6 else "flexible_7plus")
    )
    crys_rocs_ref = _prepare_ref_rocs(crys_nh)
    selected: dict[str, dict[int, list[Chem.Mol]]] = {m: {k: [] for k in BUDGETS} for m in METHODS}

    def _run_raw_etkdg_selectors(pool: Sequence[Chem.Mol], tag: str) -> None:
        if not pool:
            return
        h_stack = _build_heavy_stack(pool)
        pca_picks = _select_dist_pca_centroids(h_stack)
        selected[f"{tag}_DistPCA"] = {k: [pool[i] for i in pca_picks[k]] for k in BUDGETS}

        dists, rmat = _pairwise_rmsd_condensed(h_stack)
        clusters = (
            ((0,),)
            if len(pool) == 1
            else Butina.ClusterData(dists, len(pool), rmsd_pred, isDistData=True, reordering=True)
        )
        but_idx = [int(c[0]) for c in clusters[:4]]
        selected[f"{tag}_Butina_1.0xRP"] = {k: [pool[i] for i in but_idx[:k]] for k in BUDGETS}

        emb_sp = Chem.Mol(pool[0], True)
        for m in pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        sp_10 = _greedy_radius_order(rmat, sp_order, 1.0 * rmsd_pred, 4)
        selected[f"{tag}_SP_1.0xRP"] = {k: [pool[i] for i in sp_10[:k]] for k in BUDGETS}

    p_v3, t_v3 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=3, m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s
    )
    _run_raw_etkdg_selectors(p_v3, "ETKDGv3")

    p_v4, t_v4 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s
    )
    _run_raw_etkdg_selectors(p_v4, "ETKDGv4")

    cf_mols, t_cf = _run_conforge_best(smi, expected_stereo)
    if cf_mols:
        i_cf = _greedy_rmsd_select(cf_mols, 1.0 * rmsd_pred, 4)
        selected["CF_Best_1.0xRP"] = {k: [cf_mols[i] for i in i_cf[:k]] for k in BUDGETS}

    cache_rms: dict[int, float] = {}
    cache_tfd: dict[int, float] = {}
    cache_rocs: dict[int, float] = {}
    cache_clash: dict[int, tuple[float, float]] = {}

    row: dict[str, Any] = {
        "idx": idx,
        "name": name,
        "ok": True,
        "smiles": smi,
        "nha": nha,
        "rot_bonds": rot_b,
        "flex_bin": flex_bin,
        "rmsd_pred": rmsd_pred,
        "n_etkdgv3": len(p_v3),
        "n_etkdgv4": len(p_v4),
        "n_cf_best": len(cf_mols),
        "t_etkdgv3_s": round(t_v3, 4),
        "t_etkdgv4_s": round(t_v4, 4),
        "t_cf_best_s": round(t_cf, 4),
    }

    for m_name in METHODS:
        by_k = selected[m_name]
        for k in BUDGETS:
            mols_k = by_k[k]
            try:
                rms_v, tfd_v, rocs_v = _eval_bank_metrics(
                    mols_k, crys_nh, crys_rocs_ref, cache_rms, cache_tfd, cache_rocs
                )
            except Exception:
                rms_v = tfd_v = rocs_v = float("nan")
            row[f"{m_name}_k{k}_rmsd"] = rms_v
            row[f"{m_name}_k{k}_tfd"] = tfd_v
            row[f"{m_name}_k{k}_rocs"] = rocs_v
            row[f"{m_name}_k{k}_keff"] = len(mols_k)
        c_all, c_hvy = _bank_clash_flags(by_k[4], cache_clash)
        row[f"{m_name}_k4_clash_all"] = c_all
        row[f"{m_name}_k4_clash_hvy"] = c_hvy
        row[f"{m_name}_k4_min_int_rmsd"] = _min_internal_rmsd(by_k[4])

    m3_4 = selected["ETKDGv3_DistPCA"][4]
    m4_4 = selected["ETKDGv4_DistPCA"][4]
    if len(m3_4) == 4 and len(m4_4) == 4:
        cmat = _cross_rmsd_matrix(m3_4, m4_4)
        ri, ci = linear_sum_assignment(cmat)
        matched = [float(cmat[i, j]) for i, j in zip(ri, ci)]
        row["v3_v4_distpca_hung_mean"] = round(float(np.mean(matched)), 4)
        row["v3_v4_distpca_hung_max"] = round(float(np.max(matched)), 4)
    else:
        row["v3_v4_distpca_hung_mean"] = float("nan")
        row["v3_v4_distpca_hung_max"] = float("nan")
    return row


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value over finite non-zero differences."""
    both = np.isfinite(a) & np.isfinite(b)
    diff = a[both] - b[both]
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 10:
        return float("nan")
    return float(wilcoxon(nz).pvalue)


def _fmt_p(p: float) -> str:
    """Format a p-value concisely for Markdown tables."""
    if not math.isfinite(p):
        return "—"
    return f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"


def _summarize_slice(df: pd.DataFrame, slice_label: str) -> list[dict[str, Any]]:
    """Aggregate unconditional hit rates, medians, clashes, duplicates, and Wilcoxon tests."""
    rows: list[dict[str, Any]] = []
    n_tot = len(df)
    for k in BUDGETS:
        cf_rms = df[f"CF_Best_1.0xRP_k{k}_rmsd"].to_numpy(dtype=float)
        cf_tfd = df[f"CF_Best_1.0xRP_k{k}_tfd"].to_numpy(dtype=float)
        cf_rocs = df[f"CF_Best_1.0xRP_k{k}_rocs"].to_numpy(dtype=float)
        sp3_rms = df[f"ETKDGv3_SP_1.0xRP_k{k}_rmsd"].to_numpy(dtype=float)
        pca3_rms = df[f"ETKDGv3_DistPCA_k{k}_rmsd"].to_numpy(dtype=float)
        for m in METHODS:
            rms = df[f"{m}_k{k}_rmsd"].to_numpy(dtype=float)
            tfd = df[f"{m}_k{k}_tfd"].to_numpy(dtype=float)
            rocs = df[f"{m}_k{k}_rocs"].to_numpy(dtype=float)
            keff = df[f"{m}_k{k}_keff"].to_numpy(dtype=float)
            r_ok = rms[np.isfinite(rms)]
            t_ok = tfd[np.isfinite(tfd)]
            c_ok = rocs[np.isfinite(rocs)]
            ch = df[f"{m}_k4_clash_hvy"].to_numpy(dtype=float)
            ch_ok = ch[np.isfinite(ch)]
            mi = df[f"{m}_k4_min_int_rmsd"].to_numpy(dtype=float)
            k4_keff = df[f"{m}_k4_keff"].to_numpy(dtype=float)
            # Treat valid K_eff == 1 banks as having 0 duplicates (only K_eff == 0 fails excluded)
            valid_dup = k4_keff >= 1
            n_dup_den = int(np.sum(valid_dup))
            dup_lt030 = float(np.sum(valid_dup & np.isfinite(mi) & (mi < 0.30))) / n_dup_den if n_dup_den else float("nan")
            dup_lt050 = float(np.sum(valid_dup & np.isfinite(mi) & (mi < 0.50))) / n_dup_den if n_dup_den else float("nan")
            rows.append(
                {
                    "slice": slice_label,
                    "k": k,
                    "method": m,
                    "n_valid": int(len(r_ok)),
                    "n_total": int(n_tot),
                    "mean_k_eff": round(float(np.mean(keff)), 2) if len(keff) else 0.0,
                    "med_rmsd": round(float(np.median(r_ok)), 4) if len(r_ok) else float("nan"),
                    "rms_le_0_5": round(100.0 * float(np.sum(r_ok <= 0.5)) / n_tot, 1) if n_tot else float("nan"),
                    "rms_le_1_0": round(100.0 * float(np.sum(r_ok <= 1.0)) / n_tot, 1) if n_tot else float("nan"),
                    "rms_le_1_5": round(100.0 * float(np.sum(r_ok <= 1.5)) / n_tot, 1) if n_tot else float("nan"),
                    "med_tfd": round(float(np.median(t_ok)), 4) if len(t_ok) else float("nan"),
                    "tfd_le_0_10": round(100.0 * float(np.sum(t_ok <= 0.10)) / n_tot, 1) if n_tot else float("nan"),
                    "med_rocs": round(float(np.median(c_ok)), 4) if len(c_ok) else float("nan"),
                    "rocs_ge_1_4": round(100.0 * float(np.sum(c_ok >= 1.40)) / n_tot, 1) if n_tot else float("nan"),
                    "k4_clash_hvy_pct": round(100.0 * float(np.mean(ch_ok)), 1) if len(ch_ok) else float("nan"),
                    "k4_dup_lt030_pct": round(100.0 * dup_lt030, 1) if math.isfinite(dup_lt030) else float("nan"),
                    "k4_dup_lt050_pct": round(100.0 * dup_lt050, 1) if math.isfinite(dup_lt050) else float("nan"),
                    "p_rms_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(rms, cf_rms),
                    "p_tfd_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(tfd, cf_tfd),
                    "p_rocs_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(rocs, cf_rocs),
                    "p_rms_vs_v3sp": float("nan") if m == "ETKDGv3_SP_1.0xRP" else _paired_wilcoxon_p(rms, sp3_rms),
                    "p_rms_vs_v3pca": float("nan") if m == "ETKDGv3_DistPCA" else _paired_wilcoxon_p(rms, pca3_rms),
                }
            )
    return rows


def _write_platinum_report(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_flex: pd.DataFrame,
    cfg: DistPCAConfig,
    wall_s: float,
    out_md: Path,
) -> None:
    """Write human-readable Markdown report comparing ``DistPCA`` (v3 & v4) vs ``CF_Best``."""
    n = len(df)
    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Distance-Vector PCA Centroid Selection (`ETKDGv3` & `ETKDGv4` Raw) vs. `CONFORGE Systematic Best` (Platinum Diverse 2017, `N = {n}`)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` · **Wall time:** `{wall_s / 60:.2f} min` · **Pool:** `M = {cfg.m_pool}` unpruned (`seed = {cfg.sample_seed}`).",
        f"- **Mean generation CPU / mol:** `CF_Best` **`{df['t_cf_best_s'].mean():.2f} s`** · `ETKDGv3 (M={cfg.m_pool})` **`{df['t_etkdgv3_s'].mean():.2f} s`** · `ETKDGv4 raw (DG+UFF, M={cfg.m_pool})` **`{df['t_etkdgv4_s'].mean():.2f} s`**.",
        "",
        "## 1. Headline `K = 4` Leaderboard (Sorted by Median Heavy-Atom RMSD)",
        "",
        "| Method | `N_ok` | `K̄` | **Med RMSD ↓** | `≤0.5 Å` | **`≤1.0 Å` ↑** | **Med TFD ↓** | **Med ComboT ↑** | `Hvy<0.70` | `NearDup <0.5Å` | `p_RMS vs CF` | `p_ROCS vs CF` | `p_RMS vs v3_SP` |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sub4 = overall[overall["k"] == 4].sort_values(by=["med_rmsd", "med_tfd"])
    for _, r in sub4.iterrows():
        lines.append(
            f"| `{r['method']}` | `{int(r['n_valid'])}/{int(r['n_total'])}` | `{r['mean_k_eff']:.2f}` | **`{r['med_rmsd']:.3f} Å`** | "
            f"`{r['rms_le_0_5']:.1f}%` | **`{r['rms_le_1_0']:.1f}%`** | **`{r['med_tfd']:.4f}`** | "
            f"**`{r['med_rocs']:.3f}`** | `{r['k4_clash_hvy_pct']:.1f}%` | `{r['k4_dup_lt050_pct']:.1f}%` | "
            f"`{_fmt_p(float(r['p_rms_vs_cf']))}` | `{_fmt_p(float(r['p_rocs_vs_cf']))}` | "
            f"`{_fmt_p(float(r['p_rms_vs_v3sp']))}` |"
        )

    lines.extend(
        [
            "",
            "## 2. `K = 4` Flexibility Breakdown (`rigid_0_2`, `intermediate_3_6`, `flexible_7plus`)",
            "",
            "| Tier | Method | `K̄` | Med RMSD | `≤1.0 Å` | Med TFD | Med ComboT | `NearDup <0.5Å` | `p_RMS vs CF` |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tier, _, _ in FLEX_BINS:
        sub_t = by_flex[(by_flex["slice"] == tier) & (by_flex["k"] == 4)].sort_values(
            by=["med_rmsd", "med_tfd"]
        )
        for _, r in sub_t.iterrows():
            lines.append(
                f"| `{tier}` | `{r['method']}` | `{r['mean_k_eff']:.2f}` | `{r['med_rmsd']:.3f} Å` | "
                f"`{r['rms_le_1_0']:.1f}%` | `{r['med_tfd']:.4f}` | `{r['med_rocs']:.3f}` | "
                f"`{r['k4_dup_lt050_pct']:.1f}%` | `{_fmt_p(float(r['p_rms_vs_cf']))}` |"
            )

    lines.extend(["", "## 3. `K = 1` and `K = 2` Summary", ""])
    for k in (1, 2):
        lines.extend(
            [
                f"### `K = {k}`",
                "",
                "| Method | `K̄` | **Med RMSD ↓** | `≤1.0 Å` | **Med TFD ↓** | **Med ComboT ↑** | `p_RMS vs CF` | `p_ROCS vs CF` |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        sub_k = overall[overall["k"] == k].sort_values(by=["med_rmsd", "med_tfd"])
        for _, r in sub_k.iterrows():
            lines.append(
                f"| `{r['method']}` | `{r['mean_k_eff']:.2f}` | **`{r['med_rmsd']:.3f} Å`** | "
                f"`{r['rms_le_1_0']:.1f}%` | **`{r['med_tfd']:.4f}`** | **`{r['med_rocs']:.3f}`** | "
                f"`{_fmt_p(float(r['p_rms_vs_cf']))}` | `{_fmt_p(float(r['p_rocs_vs_cf']))}` |"
            )
        lines.append("")

    hm = df["v3_v4_distpca_hung_mean"].dropna()
    hx = df["v3_v4_distpca_hung_max"].dropna()
    if len(hm):
        lines.extend(
            [
                "## 4. `ETKDGv3_DistPCA` vs. `ETKDGv4_DistPCA` Cross-Engine Agreement (`K = 4`)",
                "",
                f"- Across `{len(hm)}` ligands where both produced `K = 4`, optimal 1-to-1 Hungarian RMSD between `ETKDGv3_DistPCA` and `ETKDGv4_DistPCA` has **median mean-pair RMSD = `{hm.median():.3f} Å`** (`≤ 0.5 Å`: `{100.0 * float((hm <= 0.5).mean()):.1f}%`, `≤ 1.0 Å`: `{100.0 * float((hm <= 1.0).mean()):.1f}%`) and **median worst-pair RMSD = `{hx.median():.3f} Å`**.",
                "",
            ]
        )
    _atomic_write_text(out_md, "\n".join(lines))


def run_platinum_study(cfg: DistPCAConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the Platinum Diverse `N = 500` benchmark comparing ``DistPCA`` (v3 & v4) vs ``CF_Best``."""
    if not hasattr(rdDistGeom, "ETKDGv4"):
        raise RuntimeError(f"RDKit {rdkit.__version__} lacks rdDistGeom.ETKDGv4")
    _ensure_platinum_sdf(cfg.sdf_path)
    RDLogger.DisableLog("rdApp.*")
    suppl = Chem.SDMolSupplier(str(cfg.sdf_path), removeHs=False)
    raw_items: list[tuple[int, str, str]] = []
    for idx, mol in enumerate(suppl):
        if mol is None:
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"mol_{idx:04d}"
        raw_items.append((idx, name, Chem.MolToMolBlock(mol)))

    if cfg.limit > 0 and cfg.limit < len(raw_items):
        rng = np.random.default_rng(cfg.sample_seed)
        picks = sorted(int(i) for i in rng.choice(len(raw_items), size=cfg.limit, replace=False))
        raw_items = [raw_items[i] for i in picks]

    workers = max(1, int(cfg.n_jobs) if int(cfg.n_jobs) > 0 else (os.cpu_count() or 1))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.out_dir / "per_molecule_results.tsv"

    target_idx = {idx for idx, _, _ in raw_items}
    required_cols = (
        {"idx", "flex_bin"}
        | {f"{m}_k{k}_rmsd" for m in METHODS for k in BUDGETS}
        | {f"{m}_k4_clash_hvy" for m in METHODS}
        | {f"{m}_k4_min_int_rmsd" for m in METHODS}
    )
    results: list[dict[str, Any]] = []
    done_idx: set[int] = set()
    if cfg.resume and ckpt_path.is_file() and ckpt_path.stat().st_size > 0:
        prev_df = pd.read_csv(ckpt_path, sep="\t")
        missing_cols = sorted(required_cols - set(prev_df.columns))
        if missing_cols:
            raise ValueError(
                f"Cannot --resume from {ckpt_path}: schema mismatch (missing {len(missing_cols)} "
                f"column(s), e.g. {missing_cols[:4]}); run without --resume or choose a fresh --out-dir"
            )
        if len(prev_df):
            for rec in prev_df.to_dict(orient="records"):
                rec_idx = int(rec["idx"])
                if rec_idx not in target_idx or rec_idx in done_idx:
                    continue
                rec["ok"] = True
                results.append(rec)
                done_idx.add(rec_idx)
            logger.info(f"Resumed {len(done_idx)} completed molecule(s) from {ckpt_path}")

    tasks = [(idx, name, mb, cfg) for idx, name, mb in raw_items if idx not in done_idx]
    total_target = len(raw_items)
    logger.info(
        f"Launching DistPCA Platinum study (RDKit {rdkit.__version__}, zero-torch): "
        f"N={total_target} (todo={len(tasks)}, resumed={len(done_idx)}), "
        f"M={cfg.m_pool}, {len(METHODS)} methods, {workers} forkserver workers"
    )

    t_start = time.perf_counter()
    if tasks:
        if workers > 1 and len(tasks) >= 4:
            mp_ctx = multiprocessing.get_context("forkserver")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp_ctx,
                initializer=_init_worker,
                initargs=(cfg.conforge_timeout_ms,),
            ) as pool:
                futs = [pool.submit(_evaluate_one_platinum_mol, task) for task in tasks]
                for done_new, fut in enumerate(as_completed(futs), 1):
                    results.append(fut.result())
                    if done_new % 25 == 0 or done_new == len(tasks):
                        el = time.perf_counter() - t_start
                        eta = (len(tasks) - done_new) / max(done_new / max(el, 1e-6), 1e-6)
                        logger.info(
                            f"Progress: {len(done_idx) + done_new}/{total_target} "
                            f"({100.0 * (len(done_idx) + done_new) / max(total_target, 1):.1f}%) | "
                            f"elapsed {el:.1f}s | ETA {eta / 60:.1f} min"
                        )
                        valid_so_far = sorted(
                            (r for r in results if r.get("ok")), key=lambda r: int(r["idx"])
                        )
                        if valid_so_far:
                            _atomic_write_text(
                                ckpt_path, pd.DataFrame(valid_so_far).to_csv(sep="\t", index=False)
                            )
        else:
            _init_worker(cfg.conforge_timeout_ms)
            for done_new, task in enumerate(tasks, 1):
                results.append(_evaluate_one_platinum_mol(task))
                if done_new % 25 == 0 or done_new == len(tasks):
                    valid_so_far = sorted(
                        (r for r in results if r.get("ok")), key=lambda r: int(r["idx"])
                    )
                    if valid_so_far:
                        _atomic_write_text(
                            ckpt_path, pd.DataFrame(valid_so_far).to_csv(sep="\t", index=False)
                        )

    wall_s = time.perf_counter() - t_start
    valid_rows = sorted((r for r in results if r.get("ok")), key=lambda r: int(r["idx"]))
    n_failed = sum(1 for r in results if not r.get("ok"))
    if not valid_rows:
        raise RuntimeError(f"All {len(results)} molecules failed in DistPCA Platinum study")
    df = pd.DataFrame(valid_rows)
    overall_rows = _summarize_slice(df, "all")
    flex_rows: list[dict[str, Any]] = []
    for tier, _, _ in FLEX_BINS:
        sub_df = df[df["flex_bin"] == tier]
        if len(sub_df):
            flex_rows.extend(_summarize_slice(sub_df, tier))

    overall_df = pd.DataFrame(overall_rows)
    flex_df = pd.DataFrame(flex_rows)
    _atomic_write_text(ckpt_path, df.to_csv(sep="\t", index=False))
    _atomic_write_text(cfg.out_dir / "summary_overall.tsv", overall_df.to_csv(sep="\t", index=False))
    _atomic_write_text(cfg.out_dir / "summary_by_flexibility.tsv", flex_df.to_csv(sep="\t", index=False))
    _atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "rdkit_version": rdkit.__version__,
                "n_molecules": len(df),
                "n_failed_molecules": n_failed,
                "wall_s": round(wall_s, 2),
                "workers": workers,
                "methods": list(METHODS),
                "overall": overall_rows,
                "by_flexibility": flex_rows,
            },
            indent=2,
        )
        + "\n",
    )
    _write_platinum_report(df, overall_df, flex_df, cfg, wall_s, cfg.out_dir / "REPORT.md")
    logger.info(
        f"Completed N={len(df)} (failed={n_failed}) in {wall_s:.1f}s -> {cfg.out_dir / 'REPORT.md'}"
    )
    return df, overall_df, flex_df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for EGCG and Platinum-500 ``DistPCA`` benchmarks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egcg-only", action="store_true")
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--m-pool", type=int, default=50)
    parser.add_argument("--egcg-m-pool", type=int, default=250)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = DistPCAConfig(
        sdf_path=args.sdf,
        out_dir=args.out_dir,
        limit=args.limit,
        sample_seed=args.sample_seed,
        m_pool=args.m_pool,
        egcg_m_pool=args.egcg_m_pool,
        n_jobs=args.n_jobs,
        resume=args.resume,
    )
    if args.egcg_only:
        s = run_egcg_check(cfg)
        print(json.dumps(s, indent=2))
        return 0

    _, overall_df, _ = run_platinum_study(cfg)
    print("\n=== K = 4 Leaderboard (Sorted by Med RMSD) ===")
    sub = overall_df[overall_df["k"] == 4].sort_values(by=["med_rmsd", "med_tfd"])[
        [
            "method",
            "mean_k_eff",
            "med_rmsd",
            "rms_le_1_0",
            "med_tfd",
            "med_rocs",
            "k4_clash_hvy_pct",
            "k4_dup_lt050_pct",
            "p_rms_vs_cf",
            "p_rocs_vs_cf",
        ]
    ]
    print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
