"""Comprehensive RDKit ``ETKDGv4`` Platinum Diverse 2017 benchmark (23 ``ETKDGv4`` variants + 3 anchors).

Explores the full design space of RDKit ``2026.09``'s beta ``rdDistGeom.ETKDGv4()`` conformer
generator — comparing embedding strategies (``DG_EMBEDDING`` vs ``INTERNAL_COORDINATE_EMBEDDING``),
internal embedding force fields (``EmbedFF.UFF`` vs ``EmbedFF.MMFF``), post-embedding relaxation
(unminimized vs ``MMFF94s(NoEstat)`` vs ``MMFF94s(D=78.4)`` across ``v4_IC_MMFF``, ``v4_DG_UFF``,
and ``ETKDGv3`` controls), and 9 reference-selection algorithms (including distance-vector PCA
centroid medoids and pure energy-sorted Top-K) — directly against our locked ``CF_Best_1.0xRP``
(``CONFORGE Systematic Best``) and ``ETKDGv3`` anchors on experimental PDB crystal ligands
(Platinum Diverse 2017).

Every method is evaluated at ``K = 1, 2, 4`` (with ``K = 4`` headline leaderboards and flexibility
breakdowns) across four complementary axes with zero coordinate leakage (reconstructed strictly
from canonical isomeric SMILES):
1. **Heavy-atom RMSD (``GetBestRMS``, A):** symmetry-aware coordinate error.
2. **TFD (Torsion Fingerprint Deviation; Schulz-Gasch et al. 2012):** size-independent torsion
   basin accuracy on ``[0, 1]``.
3. **3D ROCS ``ComboT_fdef`` (``rdShapeAlign``, ``[0, 2]``):** exact thesis shape+pharmacophore
   recovery against the experimental crystal ligand.
4. **Steric clashes (``< 0.70 x sum R_vdW`` for >= 1-4 pairs) & CPU runtime / failure rates.**

Usage::

    python -m _david.code.micro_studies.conformer.etkdgv4_platinum_study --limit 60 --n-jobs 3
    python -m _david.code.micro_studies.conformer.etkdgv4_platinum_study --limit 1000 --n-jobs 4 --resume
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

# Force BLAS/OpenMP single-threaded before numerical/RDKit worker imports (overrides VM env).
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina
from scipy.stats import wilcoxon

from _david.code.micro_studies.conformer.conforge_experimental_tfd_study import (
    _eval_bank_metrics,
    _greedy_radius_order,
    _pairwise_tfd_matrix,
    _weighted_pam_kmedoids,
)
from _david.code.micro_studies.conformer.platinum_ref_selection import (
    DEFAULT_SDF,
    MAX_RMS_MATCHES,
    _build_heavy_stack,
    _pairwise_rmsd_condensed,
    _select_maxmin_order,
    _single_point_mmff94s_noestat_energies,
)
from _david.code.rl.config import PROJECT_ROOT, REFERENCE_EMBED_SEED
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import (
    pubchem3d_rmsd_cutoff,
    stereo_smiles,
)
from _david.code.rl.scorers.rocs import _prepare_ref_mol_no_norm

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "platinum_etkdgv4_study"
)
PLATINUM_ZENODO_URL = (
    "https://zenodo.org/api/records/8137603/files/benchmarking_datasets_and_code.tar.gz/content"
)
PLATINUM_TAR_MEMBER = (
    "benchmarking_datasets_and_code/datasets/platinum_diverse_dataset_2017_01.sdf"
)
PLATINUM_SDF_SHA256 = "1f2385a3d1e77bd7416d5fa213f3a3705c8823a04dded5ea942063f2a255f92b"

ETKDGV4_METHODS: tuple[str, ...] = (
    # Pool 1: ETKDGv4 stock default (DG_EMBEDDING + EmbedFF.UFF)
    "v4_DG_UFF_First",
    "v4_DG_UFF_Butina_1.0xRP",
    "v4_DG_UFF_DistPCA_Centroid",
    "v4_DG_UFF_SP_1.0xRP",
    "v4_DG_UFF_SP_1.5xRP",
    "v4_DG_UFF_SP_Fix1.0",
    "v4_DG_UFF_SP_MaxMin",
    "v4_DG_UFF_SP_KMed_TFD",
    # Pool 2: ETKDGv4 + INTERNAL_COORDINATE_EMBEDDING + EmbedFF.UFF
    "v4_IC_UFF_Butina_1.0xRP",
    "v4_IC_UFF_SP_1.0xRP",
    "v4_IC_UFF_SP_Fix1.0",
    # Pool 3: ETKDGv4 + DG_EMBEDDING + EmbedFF.MMFF
    "v4_DG_MMFF_Butina_1.0xRP",
    "v4_DG_MMFF_SP_1.0xRP",
    # Pool 4: ETKDGv4 + INTERNAL_COORDINATE_EMBEDDING + EmbedFF.MMFF
    "v4_IC_MMFF_First",
    "v4_IC_MMFF_Butina_1.0xRP",
    "v4_IC_MMFF_SP_1.0xRP",
    "v4_IC_MMFF_SP_1.5xRP",
    "v4_IC_MMFF_SP_Fix1.0",
    # Pool 5: Minimized ETKDGv4 (reuses Pool 4 and Pool 1 conformers; zero extra embedding)
    "v4_IC_MMFF_MinNoEstat_1.0xRP",
    "v4_IC_MMFF_MinNoEstat_Fix1.0",
    "v4_IC_MMFF_MinD78_1.0xRP",
    "v4_DG_UFF_MinD78_TopE",
    "v4_DG_UFF_MinD78_1.0xRP",
)
ANCHOR_METHODS: tuple[str, ...] = (
    "CF_Best_1.0xRP",
    "ETKDGv3_SP_1.0xRP",
    "ETKDGv3_MinD78_1.0xRP",
)
ALL_METHODS: tuple[str, ...] = ETKDGV4_METHODS + ANCHOR_METHODS
BUDGETS: tuple[int, ...] = (1, 2, 4)
FLEX_BINS: tuple[tuple[str, int, int], ...] = (
    ("rigid_0_2", 0, 2),
    ("intermediate_3_6", 3, 6),
    ("flexible_7plus", 7, 99),
)

_PT = Chem.GetPeriodicTable()
_W_CG_BEST: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None


@dataclass(frozen=True)
class V4StudyConfig:
    """Immutable settings for the comprehensive ``ETKDGv4`` Platinum Diverse study."""

    sdf_path: Path = DEFAULT_SDF
    out_dir: Path = DEFAULT_OUT_DIR
    limit: int = 1000
    sample_seed: int = 42
    m_pool: int = 50
    relax_max_iters: int = 200
    etkdg_timeout_s: int = 60
    conforge_timeout_ms: int = 15_000
    n_jobs: int = -1
    resume: bool = False


def _ensure_platinum_sdf(sdf_path: Path) -> None:
    """Ensure ``sdf_path`` exists, auto-downloading and SHA-256-verifying ``DEFAULT_SDF`` if needed."""
    if sdf_path.is_file():
        return
    if sdf_path.resolve() != DEFAULT_SDF.resolve():
        raise FileNotFoundError(f"Platinum SDF not found: {sdf_path}")
    logger.info(
        f"Platinum Diverse 2017 SDF missing at {sdf_path}; downloading official Seidel 2023 Zenodo archive..."
    )
    sdf_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        PLATINUM_ZENODO_URL,
        headers={"User-Agent": "DrugEx-Research/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        archive_bytes = resp.read()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        member = tf.extractfile(PLATINUM_TAR_MEMBER)
        if member is None:
            raise RuntimeError(f"Archive missing expected member {PLATINUM_TAR_MEMBER!r}")
        sdf_bytes = member.read()
    digest = hashlib.sha256(sdf_bytes).hexdigest()
    if digest != PLATINUM_SDF_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for downloaded Platinum SDF: expected {PLATINUM_SDF_SHA256}, got {digest}"
        )
    tmp_path = sdf_path.with_name(f".{sdf_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_bytes(sdf_bytes)
        os.replace(tmp_path, sdf_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info(f"Verified and cached Platinum Diverse 2017 SDF ({len(sdf_bytes) / 1e6:.2f} MB) -> {sdf_path}")


def _init_worker(cfg: V4StudyConfig) -> None:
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
    s.timeout = int(cfg.conforge_timeout_ms)
    _W_CG_BEST = cg


def _nonbonded_clash_ratios(mol: Chem.Mol) -> tuple[float, float]:
    """Return ``(min_all_atom_ratio, min_heavy_atom_ratio)`` of ``d / (R_vdW_i + R_vdW_j)`` for >= 1-4 pairs."""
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
    rsum = r_vdw[:, None] + r_vdw[None, :]
    ratios = dist / np.maximum(rsum, 1e-6)
    min_all = float(np.min(ratios[mask]))
    h_mask = mask & (z[:, None] > 1) & (z[None, :] > 1)
    min_heavy = float(np.min(ratios[h_mask])) if np.any(h_mask) else 2.0
    return min_all, min_heavy


def _bank_clash_flags(
    mols: Sequence[Chem.Mol], cache_clash: dict[int, tuple[float, float]]
) -> tuple[float, float]:
    """Return ``(any_all_lt070, any_heavy_lt070)`` as ``0.0/1.0`` (``nan`` if empty)."""
    if not mols:
        return float("nan"), float("nan")
    min_all = 2.0
    min_hvy = 2.0
    for m in mols:
        key = id(m)
        if key not in cache_clash:
            cache_clash[key] = _nonbonded_clash_ratios(m)
        ra, rh = cache_clash[key]
        if ra < min_all:
            min_all = ra
        if rh < min_hvy:
            min_hvy = rh
    return float(min_all < 0.70), float(min_hvy < 0.70)


def _make_etkdg_params(
    *,
    version: int,
    use_ic: bool,
    use_mmff_ff: bool,
    seed: int,
    timeout_s: int,
    use_random_coords: bool = False,
) -> Any:
    """Construct a fresh, unmutated ``ETKDGv3``/``ETKDGv4`` parameter object for one chunk."""
    params = rdDistGeom.ETKDGv4() if version == 4 else rdDistGeom.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.clearConfs = False
    params.pruneRmsThresh = -1.0
    params.timeout = max(1, int(timeout_s))
    params.useRandomCoords = bool(use_random_coords)
    if version == 4:
        params.embedForceField = rdDistGeom.EmbedFF.MMFF if use_mmff_ff else rdDistGeom.EmbedFF.UFF
        if not use_random_coords:
            params.initialEmbeddingMode = (
                rdDistGeom.INTERNAL_COORDINATE_EMBEDDING if use_ic else rdDistGeom.DG_EMBEDDING
            )
    return params


def _embed_etkdg_pool(
    mol_2d: Chem.Mol,
    expected_stereo: str,
    *,
    version: int,
    use_ic: bool,
    use_mmff_ff: bool,
    m_pool: int,
    timeout_s: int,
) -> tuple[list[Chem.Mol], float]:
    """Embed ``m_pool`` unpruned ``ETKDGv3``/``ETKDGv4`` conformers in chunks and strictly stereo-filter.

    Chunked embedding (10 confs/chunk, ``clearConfs=False``) prevents RDKit's whole-batch
    ``params.timeout`` from wiping already-embedded conformers to 0 on slow macrocycles/steroids.
    """
    t0 = time.perf_counter()
    emb = Chem.AddHs(Chem.Mol(mol_2d))
    chunk_size = min(10, max(1, int(m_pool)))
    n_chunks = max(1, math.ceil(int(m_pool) / chunk_size))
    per_chunk_timeout = max(12, math.ceil(int(timeout_s) / n_chunks) + 5)

    try:
        remaining = int(m_pool)
        chunk_idx = 0
        while remaining > 0 and (time.perf_counter() - t0) < float(timeout_s):
            n_now = min(chunk_size, remaining)
            left_s = max(1, int(math.ceil(float(timeout_s) - (time.perf_counter() - t0))))
            params = _make_etkdg_params(
                version=version,
                use_ic=use_ic,
                use_mmff_ff=use_mmff_ff,
                seed=REFERENCE_EMBED_SEED + 100 * chunk_idx,
                timeout_s=min(per_chunk_timeout, left_s),
                use_random_coords=False,
            )
            rdDistGeom.EmbedMultipleConfs(emb, numConfs=n_now, params=params)
            remaining -= n_now
            chunk_idx += 1

        # Retry with fresh random-coords params only on true DG embedding failure (not wall-clock timeout
        # and never overriding INTERNAL_COORDINATE_EMBEDDING into RANDOM_COORDINATE_EMBEDDING).
        if (
            emb.GetNumConformers() == 0
            and not use_ic
            and (time.perf_counter() - t0) < 0.8 * float(timeout_s)
        ):
            remaining = int(m_pool)
            chunk_idx = 0
            while remaining > 0 and (time.perf_counter() - t0) < float(timeout_s):
                n_now = min(chunk_size, remaining)
                left_s = max(1, int(math.ceil(float(timeout_s) - (time.perf_counter() - t0))))
                params_rand = _make_etkdg_params(
                    version=version,
                    use_ic=False,
                    use_mmff_ff=use_mmff_ff,
                    seed=REFERENCE_EMBED_SEED + 10_000 + 100 * chunk_idx,
                    timeout_s=min(per_chunk_timeout, left_s),
                    use_random_coords=True,
                )
                rdDistGeom.EmbedMultipleConfs(emb, numConfs=n_now, params=params_rand)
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
    valid = [m for m in raw if stereo_smiles(m) == expected_stereo]
    return valid, time.perf_counter() - t0


def _relax_pool_mmff94s(
    pool: Sequence[Chem.Mol],
    expected_stereo: str,
    *,
    dielectric: float | None,
    max_iters: int,
) -> tuple[list[Chem.Mol], list[float], float]:
    """Relax ``pool`` in RDKit ``MMFF94s`` (``NoEstat`` when ``dielectric=None``, else ``D=78.4``)."""
    t0 = time.perf_counter()
    if not pool:
        return [], [], 0.0
    # Combine into one multi-conformer copy for fast MMFF property setup
    work = Chem.Mol(pool[0], True)
    for m in pool:
        work.AddConformer(m.GetConformer(0), assignId=True)
    n = work.GetNumConformers()
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    use_mmff = props is not None
    if use_mmff:
        if dielectric is None:
            props.SetMMFFEleTerm(False)
        else:
            props.SetMMFFDielectricConstant(float(dielectric))
            props.SetMMFFDielectricModel(1)

    relaxed: list[Chem.Mol] = []
    energies: list[float] = []
    for cid in range(n):
        e_val = float("inf")
        try:
            ff = (
                AllChem.MMFFGetMoleculeForceField(work, props, confId=cid)
                if use_mmff
                else None
            )
            if ff is None:
                ff = AllChem.UFFGetMoleculeForceField(work, confId=cid)
            if ff is not None:
                rc = ff.Minimize(maxIts=int(max_iters))
                if rc == -1:
                    continue
                e_raw = float(ff.CalcEnergy())
                if math.isfinite(e_raw):
                    e_val = e_raw
        except Exception:
            continue
        if not math.isfinite(e_val):
            continue
        single = Chem.Mol(work, True)
        single.AddConformer(work.GetConformer(cid), assignId=True)
        if stereo_smiles(single) == expected_stereo:
            relaxed.append(single)
            energies.append(e_val)
    elapsed = time.perf_counter() - t0
    if not relaxed:
        return [], [], elapsed
    order = sorted(range(len(relaxed)), key=lambda i: (energies[i], i))
    return [relaxed[i] for i in order], [energies[i] for i in order], elapsed


def _run_conforge_best(smi: str, expected_stereo: str) -> tuple[list[Chem.Mol], float]:
    """Generate stereo-verified ``CONFORGE Systematic Best`` poses sorted by energy."""
    t0 = time.perf_counter()
    cmol = _W_CChem.BasicMolecule()
    if not _W_CChem.parseSMILES(smi, cmol):
        return [], time.perf_counter() - t0
    _W_ConfGen.prepareForConformerGeneration(cmol)
    _W_CG_BEST.generate(cmol)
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
            if rd_mol is None:
                continue
            if stereo_smiles(rd_mol) == expected_stereo:
                mols.append(rd_mol)
    return mols, time.perf_counter() - t0


def _greedy_rmsd_select_bounded(
    ordered_mols: Sequence[Chem.Mol], cutoff: float, k_max: int
) -> list[int]:
    """Lazy greedy RMSD selection with bounded automorphisms (``MAX_RMS_MATCHES``)."""
    chosen: list[int] = []
    chosen_nh: list[Chem.Mol] = []
    for idx, mol in enumerate(ordered_mols):
        probe_nh = Chem.RemoveHs(Chem.Mol(mol))
        if all(
            float(rdMolAlign.GetBestRMS(Chem.Mol(probe_nh), prev, maxMatches=MAX_RMS_MATCHES))
            >= cutoff
            for prev in chosen_nh
        ):
            chosen.append(idx)
            chosen_nh.append(probe_nh)
            if len(chosen) >= k_max:
                break
    return chosen


def _kmeans_numpy(
    scores: np.ndarray, n_clusters: int, *, n_init: int = 10, seed: int = 42, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy ``k-means++`` with empty-cluster relocation."""
    n = scores.shape[0]
    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=int)
    best_centers = scores[:n_clusters].copy()

    for _ in range(n_init):
        c_idx = [int(rng.integers(0, n))]
        for _c in range(1, n_clusters):
            cur = scores[c_idx]
            d2 = np.min(np.sum((scores[:, None, :] - cur[None, :, :]) ** 2, axis=-1), axis=1)
            total = float(np.sum(d2))
            if total <= 1e-18:
                avail = [i for i in range(n) if i not in c_idx]
                c_idx.append(avail[0] if avail else 0)
            else:
                c_idx.append(int(rng.choice(n, p=d2 / total)))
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
                    # Relocate empty cluster to point farthest from its assigned centroid
                    pt_d2 = np.sum((scores - centers[labels]) ** 2, axis=1)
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
    h_stack: Chem.Mol,
    *,
    n_components: int = 5,
    seed: int = 42,
) -> dict[int, list[int]]:
    """Select conformer indices closest to centroid(s) after PCA on heavy atom-atom distances.

    Projects each conformer's upper-triangular pairwise heavy-atom distance vector (rotation and
    translation invariant, no 3D alignment required) onto its top principal components via SVD.
    For ``K = 1``, returns the conformer nearest the global PCA centroid; for ``K > 1``, runs
    deterministic ``k-means++`` in PC space and picks the member closest to each cluster centroid
    (ordered from largest to smallest cluster).
    """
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

    global_d2 = np.sum(scores * scores, axis=1)
    k1_idx = int(np.argmin(global_d2))
    out: dict[int, list[int]] = {}
    n_uniq = len(np.unique(np.round(scores, 6), axis=0))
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
        labels, centers = _kmeans_numpy(scores, n_cl, n_init=10, seed=int(seed))
        counts = [(int(np.sum(labels == cid)), cid) for cid in range(n_cl)]
        counts.sort(key=lambda t: (-t[0], t[1]))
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


def _select_from_unmin_pool(
    pool: Sequence[Chem.Mol],
    rmsd_pred: float,
    *,
    prefix: str,
    include_first: bool = False,
    include_dist_pca: bool = False,
    include_15_and_fix: bool = False,
    include_fix_only: bool = False,
    include_maxmin_kmed: bool = False,
) -> dict[str, dict[int, list[Chem.Mol]]]:
    """Run Butina, SP-greedy, and optional First/DistPCA/MaxMin/KMed-TFD selectors on one unminimized pool."""
    keys = [f"{prefix}_Butina_1.0xRP", f"{prefix}_SP_1.0xRP"]
    if include_first:
        keys.append(f"{prefix}_First")
    if include_dist_pca:
        keys.append(f"{prefix}_DistPCA_Centroid")
    if include_15_and_fix:
        keys.extend([f"{prefix}_SP_1.5xRP", f"{prefix}_SP_Fix1.0"])
    elif include_fix_only:
        keys.append(f"{prefix}_SP_Fix1.0")
    if include_maxmin_kmed:
        keys.extend([f"{prefix}_SP_MaxMin", f"{prefix}_SP_KMed_TFD"])

    out: dict[str, dict[int, list[Chem.Mol]]] = {name: {k: [] for k in BUDGETS} for name in keys}
    if not pool:
        return out

    if include_first:
        out[f"{prefix}_First"] = {k: list(pool[:k]) for k in BUDGETS}

    h_stack = _build_heavy_stack(pool)
    if include_dist_pca:
        pca_picks = _select_dist_pca_centroids(h_stack)
        out[f"{prefix}_DistPCA_Centroid"] = {
            k: [pool[i] for i in pca_picks[k]] for k in BUDGETS
        }
    dists, rmat = _pairwise_rmsd_condensed(h_stack)
    clusters = (
        ((0,),)
        if len(pool) == 1
        else Butina.ClusterData(dists, len(pool), rmsd_pred, isDistData=True, reordering=True)
    )
    but_idx = [int(c[0]) for c in clusters[:4]]
    out[f"{prefix}_Butina_1.0xRP"] = {k: [pool[i] for i in but_idx[:k]] for k in BUDGETS}

    emb_sp = Chem.Mol(pool[0], True)
    for m in pool:
        emb_sp.AddConformer(m.GetConformer(0), assignId=True)
    sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
    sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))

    sp_10 = _greedy_radius_order(rmat, sp_order, 1.0 * rmsd_pred, 4)
    out[f"{prefix}_SP_1.0xRP"] = {k: [pool[i] for i in sp_10[:k]] for k in BUDGETS}

    if include_15_and_fix:
        sp_15 = _greedy_radius_order(rmat, sp_order, 1.5 * rmsd_pred, 4)
        out[f"{prefix}_SP_1.5xRP"] = {k: [pool[i] for i in sp_15[:k]] for k in BUDGETS}
        sp_f1 = _greedy_radius_order(rmat, sp_order, 1.0, 4)
        out[f"{prefix}_SP_Fix1.0"] = {k: [pool[i] for i in sp_f1[:k]] for k in BUDGETS}
    elif include_fix_only:
        sp_f1 = _greedy_radius_order(rmat, sp_order, 1.0, 4)
        out[f"{prefix}_SP_Fix1.0"] = {k: [pool[i] for i in sp_f1[:k]] for k in BUDGETS}

    if include_maxmin_kmed:
        low_n = max(4, min(len(sp_order), math.ceil(0.5 * len(sp_order))))
        low_idx = sp_order[:low_n]
        low_mols = [pool[i] for i in low_idx]
        low_rmat = rmat[np.ix_(low_idx, low_idx)]
        mm_idx = _select_maxmin_order(low_rmat, list(range(len(low_mols))), 4)
        out[f"{prefix}_SP_MaxMin"] = {k: [low_mols[i] for i in mm_idx[:k]] for k in BUDGETS}

        low_tfd = _pairwise_tfd_matrix(_build_heavy_stack(low_mols))
        low_w = np.full(len(low_mols), 1.0 / len(low_mols), dtype=np.float64)
        out[f"{prefix}_SP_KMed_TFD"] = {
            k: [low_mols[i] for i in _weighted_pam_kmedoids(low_tfd, low_w, k)] for k in BUDGETS
        }

    return out


def _evaluate_one_molecule(args: tuple[int, str, str, V4StudyConfig]) -> dict[str, Any]:
    """Run all 23 ``ETKDGv4`` variants + 3 locked anchors on one Platinum Diverse crystal ligand."""
    idx, name, mol_block, cfg = args
    try:
        return _evaluate_one_molecule_inner(idx, name, mol_block, cfg)
    except Exception as exc:
        logger.warning(f"Molecule idx={idx} ({name}) failed: {exc!r}")
        return {"idx": idx, "name": name, "ok": False, "error": repr(exc)}


def _evaluate_one_molecule_inner(
    idx: int, name: str, mol_block: str, cfg: V4StudyConfig
) -> dict[str, Any]:
    """Inner per-molecule evaluator wrapped by :func:`_evaluate_one_molecule`."""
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
    rmsd_pred = pubchem3d_rmsd_cutoff(mol_2d)
    flex_bin = (
        "rigid_0_2" if rot_b <= 2 else ("intermediate_3_6" if rot_b <= 6 else "flexible_7plus")
    )
    crys_rocs_ref = _prepare_ref_mol_no_norm(crys_nh, True, False, "fdef")
    selected: dict[str, dict[int, list[Chem.Mol]]] = {}

    # Pool 1: v4_DG_UFF
    p_dg_uff, t_dg_uff = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, use_ic=False, use_mmff_ff=False,
        m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s,
    )
    selected.update(
        _select_from_unmin_pool(
            p_dg_uff, rmsd_pred, prefix="v4_DG_UFF",
            include_first=True, include_dist_pca=True, include_15_and_fix=True, include_maxmin_kmed=True,
        )
    )

    # Pool 2: v4_IC_UFF
    p_ic_uff, t_ic_uff = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, use_ic=True, use_mmff_ff=False,
        m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s,
    )
    selected.update(
        _select_from_unmin_pool(p_ic_uff, rmsd_pred, prefix="v4_IC_UFF", include_fix_only=True)
    )

    # Pool 3: v4_DG_MMFF
    p_dg_mmff, t_dg_mmff = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, use_ic=False, use_mmff_ff=True,
        m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s,
    )
    selected.update(_select_from_unmin_pool(p_dg_mmff, rmsd_pred, prefix="v4_DG_MMFF"))

    # Pool 4: v4_IC_MMFF
    p_ic_mmff, t_ic_mmff = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, use_ic=True, use_mmff_ff=True,
        m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s,
    )
    selected.update(
        _select_from_unmin_pool(
            p_ic_mmff, rmsd_pred, prefix="v4_IC_MMFF", include_first=True, include_15_and_fix=True
        )
    )

    # Pool 5: Relaxed v4_IC_MMFF (MMFF94s NoEstat & D=78.4) + Relaxed v4_DG_UFF (MMFF94s D=78.4)
    p_min_ne, _, t_min_ne = _relax_pool_mmff94s(
        p_ic_mmff, expected_stereo, dielectric=None, max_iters=cfg.relax_max_iters
    )
    if p_min_ne:
        _, r_ne = _pairwise_rmsd_condensed(_build_heavy_stack(p_min_ne))
        ord_ne = list(range(len(p_min_ne)))
        i_ne_rp = _greedy_radius_order(r_ne, ord_ne, 1.0 * rmsd_pred, 4)
        i_ne_f1 = _greedy_radius_order(r_ne, ord_ne, 1.0, 4)
        selected["v4_IC_MMFF_MinNoEstat_1.0xRP"] = {k: [p_min_ne[i] for i in i_ne_rp[:k]] for k in BUDGETS}
        selected["v4_IC_MMFF_MinNoEstat_Fix1.0"] = {k: [p_min_ne[i] for i in i_ne_f1[:k]] for k in BUDGETS}
    else:
        selected["v4_IC_MMFF_MinNoEstat_1.0xRP"] = {k: [] for k in BUDGETS}
        selected["v4_IC_MMFF_MinNoEstat_Fix1.0"] = {k: [] for k in BUDGETS}

    p_min_d78, _, t_min_d78 = _relax_pool_mmff94s(
        p_ic_mmff, expected_stereo, dielectric=78.4, max_iters=cfg.relax_max_iters
    )
    if p_min_d78:
        _, r_d78 = _pairwise_rmsd_condensed(_build_heavy_stack(p_min_d78))
        i_d78 = _greedy_radius_order(r_d78, list(range(len(p_min_d78))), 1.0 * rmsd_pred, 4)
        selected["v4_IC_MMFF_MinD78_1.0xRP"] = {k: [p_min_d78[i] for i in i_d78[:k]] for k in BUDGETS}
    else:
        selected["v4_IC_MMFF_MinD78_1.0xRP"] = {k: [] for k in BUDGETS}

    p_dg_d78, _, t_dg_d78 = _relax_pool_mmff94s(
        p_dg_uff, expected_stereo, dielectric=78.4, max_iters=cfg.relax_max_iters
    )
    if p_dg_d78:
        _, r_dg_d78 = _pairwise_rmsd_condensed(_build_heavy_stack(p_dg_d78))
        i_dg_d78 = _greedy_radius_order(r_dg_d78, list(range(len(p_dg_d78))), 1.0 * rmsd_pred, 4)
        selected["v4_DG_UFF_MinD78_TopE"] = {k: list(p_dg_d78[:k]) for k in BUDGETS}
        selected["v4_DG_UFF_MinD78_1.0xRP"] = {k: [p_dg_d78[i] for i in i_dg_d78[:k]] for k in BUDGETS}
    else:
        selected["v4_DG_UFF_MinD78_TopE"] = {k: [] for k in BUDGETS}
        selected["v4_DG_UFF_MinD78_1.0xRP"] = {k: [] for k in BUDGETS}

    # Anchor 1: CF_Best_1.0xRP (lazy greedy across all stereo-valid poses with bounded automorphisms)
    cf_mols, t_cf = _run_conforge_best(smi, expected_stereo)
    if cf_mols:
        i_cf = _greedy_rmsd_select_bounded(cf_mols, 1.0 * rmsd_pred, 4)
        selected["CF_Best_1.0xRP"] = {k: [cf_mols[i] for i in i_cf[:k]] for k in BUDGETS}
    else:
        selected["CF_Best_1.0xRP"] = {k: [] for k in BUDGETS}

    # Anchors 2 & 3: ETKDGv3_SP_1.0xRP + ETKDGv3_MinD78_1.0xRP (MMFF94s D=78.4 attribution control)
    p_v3, t_v3 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=3, use_ic=False, use_mmff_ff=False,
        m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s,
    )
    if p_v3:
        _, r_v3 = _pairwise_rmsd_condensed(_build_heavy_stack(p_v3))
        emb_v3 = Chem.Mol(p_v3[0], True)
        for m in p_v3:
            emb_v3.AddConformer(m.GetConformer(0), assignId=True)
        e_v3 = _single_point_mmff94s_noestat_energies(emb_v3)
        ord_v3 = sorted(range(len(e_v3)), key=lambda i: (e_v3[i], i))
        i_v3 = _greedy_radius_order(r_v3, ord_v3, 1.0 * rmsd_pred, 4)
        selected["ETKDGv3_SP_1.0xRP"] = {k: [p_v3[i] for i in i_v3[:k]] for k in BUDGETS}
    else:
        selected["ETKDGv3_SP_1.0xRP"] = {k: [] for k in BUDGETS}

    p_v3_d78, _, t_v3_d78 = _relax_pool_mmff94s(
        p_v3, expected_stereo, dielectric=78.4, max_iters=cfg.relax_max_iters
    )
    if p_v3_d78:
        _, r_v3_d78 = _pairwise_rmsd_condensed(_build_heavy_stack(p_v3_d78))
        i_v3_d78 = _greedy_radius_order(r_v3_d78, list(range(len(p_v3_d78))), 1.0 * rmsd_pred, 4)
        selected["ETKDGv3_MinD78_1.0xRP"] = {k: [p_v3_d78[i] for i in i_v3_d78[:k]] for k in BUDGETS}
    else:
        selected["ETKDGv3_MinD78_1.0xRP"] = {k: [] for k in BUDGETS}

    # Evaluate RMSD, TFD, 3D ROCS ComboT_fdef, and K=4 steric clashes with per-mol caching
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
        "n_v4_dg_uff": len(p_dg_uff),
        "n_v4_ic_uff": len(p_ic_uff),
        "n_v4_dg_mmff": len(p_dg_mmff),
        "n_v4_ic_mmff": len(p_ic_mmff),
        "n_min_noestat": len(p_min_ne),
        "n_min_d78": len(p_min_d78),
        "n_v4_dg_uff_min_d78": len(p_dg_d78),
        "n_cf_best": len(cf_mols),
        "n_etkdgv3": len(p_v3),
        "n_v3_min_d78": len(p_v3_d78),
        "t_v4_dg_uff_s": round(t_dg_uff, 4),
        "t_v4_ic_uff_s": round(t_ic_uff, 4),
        "t_v4_dg_mmff_s": round(t_dg_mmff, 4),
        "t_v4_ic_mmff_s": round(t_ic_mmff, 4),
        "t_min_noestat_s": round(t_min_ne, 4),
        "t_min_d78_s": round(t_min_d78, 4),
        "t_v4_dg_uff_min_d78_s": round(t_dg_d78, 4),
        "t_cf_best_s": round(t_cf, 4),
        "t_etkdgv3_s": round(t_v3, 4),
        "t_v3_min_d78_s": round(t_v3_d78, 4),
    }
    for m_name in ALL_METHODS:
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
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _summarize_slice(df: pd.DataFrame, slice_label: str) -> list[dict[str, Any]]:
    """Aggregate unconditional recovery rates, medians, clashes, and Wilcoxon tests for one slice."""
    rows: list[dict[str, Any]] = []
    n_tot = len(df)
    for k in BUDGETS:
        cf_rms = df[f"CF_Best_1.0xRP_k{k}_rmsd"].to_numpy(dtype=float)
        cf_tfd = df[f"CF_Best_1.0xRP_k{k}_tfd"].to_numpy(dtype=float)
        cf_rocs = df[f"CF_Best_1.0xRP_k{k}_rocs"].to_numpy(dtype=float)
        v3_rms = df[f"ETKDGv3_SP_1.0xRP_k{k}_rmsd"].to_numpy(dtype=float)
        v3_tfd = df[f"ETKDGv3_SP_1.0xRP_k{k}_tfd"].to_numpy(dtype=float)
        v3_rocs = df[f"ETKDGv3_SP_1.0xRP_k{k}_rocs"].to_numpy(dtype=float)
        for m in ALL_METHODS:
            rms = df[f"{m}_k{k}_rmsd"].to_numpy(dtype=float)
            tfd = df[f"{m}_k{k}_tfd"].to_numpy(dtype=float)
            rocs = df[f"{m}_k{k}_rocs"].to_numpy(dtype=float)
            keff = df[f"{m}_k{k}_keff"].to_numpy(dtype=float)
            r_ok = rms[np.isfinite(rms)]
            t_ok = tfd[np.isfinite(tfd)]
            c_ok = rocs[np.isfinite(rocs)]
            c_all = df[f"{m}_k4_clash_all"].to_numpy(dtype=float)
            c_hvy = df[f"{m}_k4_clash_hvy"].to_numpy(dtype=float)
            ca_ok = c_all[np.isfinite(c_all)]
            ch_ok = c_hvy[np.isfinite(c_hvy)]
            rows.append(
                {
                    "slice": slice_label,
                    "k": k,
                    "method": m,
                    "n_valid": int(len(r_ok)),
                    "n_total": int(n_tot),
                    "mean_k_eff": round(float(np.mean(keff)), 2) if len(keff) else 0.0,
                    "med_rmsd": round(float(np.median(r_ok)), 4) if len(r_ok) else float("nan"),
                    "mean_rmsd": round(float(np.mean(r_ok)), 4) if len(r_ok) else float("nan"),
                    "rms_le_0_5": round(100.0 * float(np.sum(r_ok <= 0.5)) / n_tot, 1) if n_tot else float("nan"),
                    "rms_le_1_0": round(100.0 * float(np.sum(r_ok <= 1.0)) / n_tot, 1) if n_tot else float("nan"),
                    "rms_le_1_5": round(100.0 * float(np.sum(r_ok <= 1.5)) / n_tot, 1) if n_tot else float("nan"),
                    "med_tfd": round(float(np.median(t_ok)), 4) if len(t_ok) else float("nan"),
                    "tfd_le_0_10": round(100.0 * float(np.sum(t_ok <= 0.10)) / n_tot, 1) if n_tot else float("nan"),
                    "tfd_le_0_20": round(100.0 * float(np.sum(t_ok <= 0.20)) / n_tot, 1) if n_tot else float("nan"),
                    "med_rocs": round(float(np.median(c_ok)), 4) if len(c_ok) else float("nan"),
                    "rocs_ge_1_4": round(100.0 * float(np.sum(c_ok >= 1.40)) / n_tot, 1) if n_tot else float("nan"),
                    "rocs_ge_1_6": round(100.0 * float(np.sum(c_ok >= 1.60)) / n_tot, 1) if n_tot else float("nan"),
                    "k4_clash_all_pct": round(100.0 * float(np.mean(ca_ok)), 1) if len(ca_ok) else float("nan"),
                    "k4_clash_hvy_pct": round(100.0 * float(np.mean(ch_ok)), 1) if len(ch_ok) else float("nan"),
                    "p_rms_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(rms, cf_rms),
                    "p_tfd_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(tfd, cf_tfd),
                    "p_rocs_vs_cf": float("nan") if m == "CF_Best_1.0xRP" else _paired_wilcoxon_p(rocs, cf_rocs),
                    "p_rms_vs_v3": float("nan") if m == "ETKDGv3_SP_1.0xRP" else _paired_wilcoxon_p(rms, v3_rms),
                    "p_tfd_vs_v3": float("nan") if m == "ETKDGv3_SP_1.0xRP" else _paired_wilcoxon_p(tfd, v3_tfd),
                    "p_rocs_vs_v3": float("nan") if m == "ETKDGv3_SP_1.0xRP" else _paired_wilcoxon_p(rocs, v3_rocs),
                }
            )
    return rows


def _write_report(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_flex: pd.DataFrame,
    cfg: V4StudyConfig,
    wall_s: float,
    out_md: Path,
) -> None:
    """Write a complete, human-readable Markdown report focused on ``K = 4``."""
    n = len(df)
    pool_stats = [
        ("v4_DG_UFF", "n_v4_dg_uff", "t_v4_dg_uff_s", None),
        ("v4_IC_UFF", "n_v4_ic_uff", "t_v4_ic_uff_s", None),
        ("v4_DG_MMFF", "n_v4_dg_mmff", "t_v4_dg_mmff_s", None),
        ("v4_IC_MMFF", "n_v4_ic_mmff", "t_v4_ic_mmff_s", None),
        ("v4_IC_MMFF + MinNoEstat", "n_min_noestat", "t_min_noestat_s", ("v4_IC_MMFF", "t_v4_ic_mmff_s")),
        ("v4_IC_MMFF + MinD78", "n_min_d78", "t_min_d78_s", ("v4_IC_MMFF", "t_v4_ic_mmff_s")),
        ("v4_DG_UFF + MinD78", "n_v4_dg_uff_min_d78", "t_v4_dg_uff_min_d78_s", ("v4_DG_UFF", "t_v4_dg_uff_s")),
        ("CF_Best (CONFORGE)", "n_cf_best", "t_cf_best_s", None),
        ("ETKDGv3 (anchor)", "n_etkdgv3", "t_etkdgv3_s", None),
        ("ETKDGv3 + MinD78", "n_v3_min_d78", "t_v3_min_d78_s", ("ETKDGv3", "t_etkdgv3_s")),
    ]
    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Comprehensive RDKit `ETKDGv4` Platinum Diverse 2017 Benchmark (`N = {n}`, Focus on `K = 4`)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` (`ETKDGv4` beta) · **Wall time:** `{wall_s / 60:.2f} min` · **Pool:** `M = {cfg.m_pool}` unpruned (`relax_max_iters = {cfg.relax_max_iters}`), `seed = {cfg.sample_seed}`.",
        "- **Design Axes:** `DG_EMBEDDING` vs. `INTERNAL_COORDINATE_EMBEDDING` (`IC`), `EmbedFF.UFF` vs. `EmbedFF.MMFF`, unminimized vs. `MMFF94s(NoEstat)` / `MMFF94s(D=78.4)` relaxed, and 9 reference-selection rules (incl. `DistPCA_Centroid` & `MinD78_TopE`) — benchmarked directly against **`CF_Best_1.0xRP`**, **`ETKDGv3_SP_1.0xRP`**, and **`ETKDGv3_MinD78_1.0xRP`**. Threshold hit rates are unconditional over all `N` ligands (0-conf failures count as unrecovered).",
        "",
        "## 1. Headline `K = 4` Leaderboard (Sorted by Median Heavy-Atom RMSD)",
        "",
        "| Method | `N_ok` | `K̄` | **Med RMSD ↓** | `≤0.5 Å` | **`≤1.0 Å` ↑** | `≤1.5 Å` | **Med TFD ↓** | `TFD ≤0.10` | **Med ComboT ↑** | `≥1.40` | `All<0.70` | **`Hvy<0.70`** | `p_RMS vs CF` | `p_RMS vs v3` |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sub4 = overall[overall["k"] == 4].sort_values(by=["med_rmsd", "med_tfd"])
    for _, r in sub4.iterrows():
        lines.append(
            f"| `{r['method']}` | `{int(r['n_valid'])}/{int(r['n_total'])}` | `{r['mean_k_eff']:.2f}` | **`{r['med_rmsd']:.3f} Å`** | "
            f"`{r['rms_le_0_5']:.1f}%` | **`{r['rms_le_1_0']:.1f}%`** | `{r['rms_le_1_5']:.1f}%` | "
            f"**`{r['med_tfd']:.4f}`** | `{r['tfd_le_0_10']:.1f}%` | "
            f"**`{r['med_rocs']:.3f}`** | `{r['rocs_ge_1_4']:.1f}%` | "
            f"`{r['k4_clash_all_pct']:.1f}%` | **`{r['k4_clash_hvy_pct']:.1f}%`** | "
            f"`{_fmt_p(float(r['p_rms_vs_cf']))}` | `{_fmt_p(float(r['p_rms_vs_v3']))}` |"
        )

    lines.extend(
        [
            "",
            "## 2. `K = 4` Flexibility Breakdown (`rigid_0_2`, `intermediate_3_6`, `flexible_7plus`)",
            "",
            "| Tier | Method | `K̄` | Med RMSD | `≤1.0 Å` | Med TFD | Med ComboT | `p_RMS vs CF` |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|",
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
                f"`{_fmt_p(float(r['p_rms_vs_cf']))}` |"
            )

    lines.extend(["", "## 3. `K = 1` and `K = 2` Summary Tables", ""])
    for k in (1, 2):
        lines.extend(
            [
                f"### `K = {k}` (Sorted by Median RMSD)",
                "",
                "| Method | `K̄` | **Med RMSD ↓** | `≤1.0 Å` | **Med TFD ↓** | **Med ComboT ↑** | `p_RMS vs CF` | `p_RMS vs v3` |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        sub_k = overall[overall["k"] == k].sort_values(by=["med_rmsd", "med_tfd"])
        for _, r in sub_k.iterrows():
            lines.append(
                f"| `{r['method']}` | `{r['mean_k_eff']:.2f}` | **`{r['med_rmsd']:.3f} Å`** | "
                f"`{r['rms_le_1_0']:.1f}%` | **`{r['med_tfd']:.4f}`** | **`{r['med_rocs']:.3f}`** | "
                f"`{_fmt_p(float(r['p_rms_vs_cf']))}` | `{_fmt_p(float(r['p_rms_vs_v3']))}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Pool Speed, Failure Rates & `ETKDGv4` Design-Axis Summary",
            "",
            "| Pool / Engine | Valid (`N`) | Fail Rate | Mean CPU Time / mol | Note |",
            "|:---|---:|---:|---:|:---|",
        ]
    )
    for lbl, n_col, t_col, base_info in pool_stats:
        ok_cnt = int((df[n_col] > 0).sum()) if n else 0
        fail_pct = 100.0 * (n - ok_cnt) / max(n, 1)
        t_mean = float(df[t_col].mean()) if n else 0.0
        note = ""
        if base_info is not None:
            base_lbl, base_t_col = base_info
            base_mean = float(df[base_t_col].mean()) if n else 0.0
            note = f"relax only; total with `{base_lbl}` = `{base_mean + t_mean:.2f} s/mol`"
        lines.append(
            f"| `{lbl}` | `{ok_cnt}/{n}` | `{fail_pct:.2f}%` | **`{t_mean:.2f} s/mol`** | {note} |"
        )

    best_v4 = sub4[sub4["method"].isin(ETKDGV4_METHODS)].iloc[0]
    best_unmin = sub4[
        sub4["method"].isin([m for m in ETKDGV4_METHODS if "_Min" not in m])
    ].iloc[0]
    cf_row = sub4[sub4["method"] == "CF_Best_1.0xRP"].iloc[0]
    v3_row = sub4[sub4["method"] == "ETKDGv3_SP_1.0xRP"].iloc[0]
    lines.extend(
        [
            "",
            "### Key Takeaways (`K = 4`)",
            f"- **Best overall `ETKDGv4` variant:** `{best_v4['method']}` — Med RMSD `{best_v4['med_rmsd']:.3f} Å` (`≤1.0 Å: {best_v4['rms_le_1_0']:.1f}%`), Med TFD `{best_v4['med_tfd']:.4f}`, Med ComboT `{best_v4['med_rocs']:.3f}`, heavy clashes `{best_v4['k4_clash_hvy_pct']:.1f}%` (`p_RMS vs CF_Best = {_fmt_p(float(best_v4['p_rms_vs_cf']))}`, `p_RMS vs ETKDGv3 = {_fmt_p(float(best_v4['p_rms_vs_v3']))}`).",
            f"- **Best unminimized `ETKDGv4` variant:** `{best_unmin['method']}` — Med RMSD `{best_unmin['med_rmsd']:.3f} Å` (`≤1.0 Å: {best_unmin['rms_le_1_0']:.1f}%`), Med TFD `{best_unmin['med_tfd']:.4f}`, Med ComboT `{best_unmin['med_rocs']:.3f}` (`p_RMS vs CF_Best = {_fmt_p(float(best_unmin['p_rms_vs_cf']))}`).",
            f"- **Locked anchors (`K = 4`):** `CF_Best_1.0xRP` Med RMSD `{cf_row['med_rmsd']:.3f} Å` (`≤1.0 Å: {cf_row['rms_le_1_0']:.1f}%`, TFD `{cf_row['med_tfd']:.4f}`, ComboT `{cf_row['med_rocs']:.3f}`, heavy clashes `{cf_row['k4_clash_hvy_pct']:.1f}%`) vs. `ETKDGv3_SP_1.0xRP` Med RMSD `{v3_row['med_rmsd']:.3f} Å` (`≤1.0 Å: {v3_row['rms_le_1_0']:.1f}%`, TFD `{v3_row['med_tfd']:.4f}`, ComboT `{v3_row['med_rocs']:.3f}`).",
            "",
        ]
    )
    atomic_write_text(out_md, "\n".join(lines))


def _write_ckpt_atomic(ckpt_path: Path, results: Sequence[dict[str, Any]]) -> None:
    """Atomically write sorted valid per-molecule rows to ``ckpt_path``."""
    valid_rows = sorted((r for r in results if r.get("ok")), key=lambda r: int(r["idx"]))
    if valid_rows:
        atomic_write_text(ckpt_path, pd.DataFrame(valid_rows).to_csv(sep="\t", index=False))


def run_study(cfg: V4StudyConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the 26-method ``ETKDGv4`` Platinum Diverse study and persist all outputs."""
    if not all(
        hasattr(rdDistGeom, attr)
        for attr in ("ETKDGv4", "DG_EMBEDDING", "INTERNAL_COORDINATE_EMBEDDING", "EmbedFF")
    ):
        raise RuntimeError(
            f"RDKit {rdkit.__version__} lacks complete rdDistGeom.ETKDGv4 support; requires RDKit >= 2026.09"
        )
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

    workers = resolve_workers(cfg.n_jobs)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.out_dir / "per_molecule_results.tsv"

    target_idx = {idx for idx, _, _ in raw_items}
    results: list[dict[str, Any]] = []
    done_idx: set[int] = set()
    required_cols = (
        {"idx", "flex_bin"}
        | {f"{m}_k{k}_rmsd" for m in ALL_METHODS for k in BUDGETS}
        | {f"{m}_k4_clash_hvy" for m in ALL_METHODS}
    )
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
            logger.info(f"Resuming from checkpoint {ckpt_path}: {len(done_idx)} completed molecule(s)")

    tasks = [(idx, name, mb, cfg) for idx, name, mb in raw_items if idx not in done_idx]
    total_target = len(raw_items)
    logger.info(
        f"Launching ETKDGv4 Platinum Diverse study (RDKit {rdkit.__version__}): "
        f"N={total_target} (todo={len(tasks)}, resumed={len(done_idx)}), M={cfg.m_pool}, "
        f"{len(ALL_METHODS)} methods, {workers} forkserver workers"
    )

    t_start = time.perf_counter()
    if tasks:
        if workers > 1 and len(tasks) >= 4:
            mp_ctx = multiprocessing.get_context("forkserver")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp_ctx,
                initializer=_init_worker,
                initargs=(cfg,),
            ) as pool:
                futs = [pool.submit(_evaluate_one_molecule, task) for task in tasks]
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
                        _write_ckpt_atomic(ckpt_path, results)
        else:
            _init_worker(cfg)
            for done_new, task in enumerate(tasks, 1):
                results.append(_evaluate_one_molecule(task))
                if done_new % 25 == 0 or done_new == len(tasks):
                    _write_ckpt_atomic(ckpt_path, results)

    wall_s = time.perf_counter() - t_start
    valid_rows = sorted((r for r in results if r.get("ok")), key=lambda r: int(r["idx"]))
    n_failed = sum(1 for r in results if not r.get("ok"))
    if not valid_rows:
        raise RuntimeError(f"All {len(results)} molecules failed in ETKDGv4 study")
    df = pd.DataFrame(valid_rows)
    overall_rows = _summarize_slice(df, "all")
    flex_rows: list[dict[str, Any]] = []
    for tier, _, _ in FLEX_BINS:
        sub_df = df[df["flex_bin"] == tier]
        if len(sub_df):
            flex_rows.extend(_summarize_slice(sub_df, tier))

    overall_df = pd.DataFrame(overall_rows)
    flex_df = pd.DataFrame(flex_rows)
    atomic_write_text(ckpt_path, df.to_csv(sep="\t", index=False))
    atomic_write_text(cfg.out_dir / "summary_overall.tsv", overall_df.to_csv(sep="\t", index=False))
    atomic_write_text(cfg.out_dir / "summary_by_flexibility.tsv", flex_df.to_csv(sep="\t", index=False))
    atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "rdkit_version": rdkit.__version__,
                "n_molecules": len(df),
                "n_failed_molecules": n_failed,
                "wall_s": round(wall_s, 2),
                "workers": workers,
                "methods": list(ALL_METHODS),
                "overall": overall_rows,
                "by_flexibility": flex_rows,
            },
            indent=2,
        )
        + "\n",
    )
    _write_report(df, overall_df, flex_df, cfg, wall_s, cfg.out_dir / "REPORT.md")
    logger.info(
        f"Completed N={len(df)} (failed={n_failed}) in {wall_s:.1f}s -> {cfg.out_dir / 'REPORT.md'}"
    )
    return df, overall_df, flex_df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the ``ETKDGv4`` Platinum Diverse study."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--m-pool", type=int, default=50)
    parser.add_argument("--relax-iters", type=int, default=200)
    parser.add_argument("--etkdg-timeout", type=int, default=60)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = V4StudyConfig(
        sdf_path=args.sdf,
        out_dir=args.out_dir,
        limit=args.limit,
        sample_seed=args.sample_seed,
        m_pool=args.m_pool,
        relax_max_iters=args.relax_iters,
        etkdg_timeout_s=args.etkdg_timeout,
        n_jobs=args.n_jobs,
        resume=args.resume,
    )
    _, overall_df, _ = run_study(cfg)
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
            "p_rms_vs_cf",
            "p_rms_vs_v3",
        ]
    ]
    print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
