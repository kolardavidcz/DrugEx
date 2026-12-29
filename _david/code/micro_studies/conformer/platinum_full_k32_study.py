"""Full Platinum Diverse 2017 (``N = 2,859``) multi-budget (``K = 1..32``) conformer benchmark.

Evaluates 10 reference-selection methods across all 2,859 experimental PDB-bound crystal ligands
in the Platinum Diverse 2017 dataset, stratified by flexibility (``all``, ``rigid_0_2``,
``intermediate_3_6``, ``flexible_7plus``) across budgets ``K in (1, 2, 4, 8, 16, 32)`` on:

- Heavy-atom symmetry-aware crystal pose RMSD (``GetBestRMS``, unconditional failure handling)
- Torsion Fingerprint Deviation (``TFD``, lever-arm-invariant torsional fidelity)
- 3D ROCS pharmacophoric ``TanimotoCombo`` (H-suppressed ``BaseFeatures.fdef``, deterministic SO(3))
- Heavy-atom steric clash rate, near-duplicate rate (``< 0.30 A`` / ``< 0.50 A``), and effective
  bank size ``K_eff``.

Methods (generated from 3 shared conformer pools per ligand):
  1. ``CF_Best_1.0xRP``           - CONFORGE Systematic Best (``MMFF94S_RTOR_NO_ESTAT``), ``1.0 x RMSD_pred``
  2. ``CF_Best_Fixed05``          - CONFORGE Systematic Best, fixed ``0.5 A`` pruning baseline
  3. ``CF_Best_Fixed10``          - CONFORGE Systematic Best, fixed ``1.0 A`` pruning (McNutt 2023)
  4. ``ETKDGv4_MinNoEstat_1.0xRP``- ETKDGv4 + ``MMFF94s(NoEstat)`` relaxation, ``1.0 x RMSD_pred``
  5. ``ETKDGv4_SP_1.0xRP``        - Raw ETKDGv4 + single-point ``MMFF94s(NoEstat)``, ``1.0 x RMSD_pred``
  6. ``ETKDGv3_SP_1.0xRP``        - Raw ETKDGv3 + single-point ``MMFF94s(NoEstat)``, ``1.0 x RMSD_pred``
  7. ``ETKDGv4_Butina_1.0xRP``    - Raw ETKDGv4 + Taylor-Butina(``RMSD_pred``) largest clusters
  8. ``ETKDGv3_Butina_1.0xRP``    - Raw ETKDGv3 + Taylor-Butina(``RMSD_pred``) largest clusters
  9. ``ETKDGv4_DistPCA``          - Raw ETKDGv4 + heavy-atom distance-matrix PCA + k-means medoids
 10. ``ETKDGv3_DistPCA``          - Raw ETKDGv3 + heavy-atom distance-matrix PCA + k-means medoids

Zero-PyTorch, zero-sklearn, ``forkserver`` multiprocessing with atomic ``--resume`` checkpointing,
publication matplotlib figures (``.png`` + ``.svg``), and an interactive HTML dashboard.

Usage::

    python -m _david.code.micro_studies.conformer.platinum_full_k32_study --n-jobs 4 --resume
    python -m _david.code.micro_studies.conformer.platinum_full_k32_study --replot-only
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, TorsionFingerprints, rdDistGeom, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina

from _david.code.micro_studies.conformer.distpca_platinum500_study import (
    DEFAULT_SDF,
    MAX_RMS_MATCHES,
    PROJECT_ROOT,
    _atomic_write_text,
    _bank_clash_flags,
    _build_heavy_stack,
    _embed_etkdg_pool,
    _ensure_platinum_sdf,
    _fmt_p,
    _greedy_radius_order,
    _greedy_rmsd_select,
    _init_worker,
    _kmeans_numpy,
    _min_internal_rmsd,
    _paired_wilcoxon_p,
    _pairwise_rmsd_condensed,
    _prepare_ref_rocs,
    _pubchem3d_rmsd_cutoff,
    _rocs_combo_fdef,
    _run_conforge_best,
    _single_point_mmff94s_noestat_energies,
    _stereo_smiles,
)

matplotlib.use("Agg")
logger = logging.getLogger(__name__)

OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "platinum_full_2859_k32"

BUDGETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ROCS_BUDGETS: tuple[int, ...] = (1, 2, 4, 8)
SLICES: tuple[tuple[str, str], ...] = (
    ("all", "All Ligands"),
    ("rigid_0_2", "Rigid (0-2 RotB)"),
    ("intermediate_3_6", "Moderate (3-6 RotB)"),
    ("flexible_7plus", "Flexible (7+ RotB)"),
)

METHODS: tuple[str, ...] = (
    "CF_Best_1.0xRP",
    "CF_Best_Fixed05",
    "CF_Best_Fixed10",
    "ETKDGv4_MinNoEstat_1.0xRP",
    "ETKDGv4_SP_1.0xRP",
    "ETKDGv3_SP_1.0xRP",
    "ETKDGv4_Butina_1.0xRP",
    "ETKDGv3_Butina_1.0xRP",
    "ETKDGv4_DistPCA",
    "ETKDGv3_DistPCA",
)

METHOD_STYLE: dict[str, dict[str, str]] = {
    "CF_Best_1.0xRP": {"label": "CONFORGE Best (1.0xRP)", "color": "#1D4ED8", "ls": "-", "dash": "solid"},
    "CF_Best_Fixed05": {"label": "CONFORGE Best (0.5 A)", "color": "#0F766E", "ls": "--", "dash": "dashed"},
    "CF_Best_Fixed10": {"label": "CONFORGE Best (1.0 A)", "color": "#0284C7", "ls": "-.", "dash": "dashdot"},
    "ETKDGv4_MinNoEstat_1.0xRP": {"label": "ETKDGv4 + MMFF94s(NoEstat)", "color": "#7C3AED", "ls": "-", "dash": "solid"},
    "ETKDGv4_SP_1.0xRP": {"label": "ETKDGv4 SP(NoEstat)", "color": "#EA580C", "ls": "-", "dash": "solid"},
    "ETKDGv3_SP_1.0xRP": {"label": "ETKDGv3 SP(NoEstat)", "color": "#F59E0B", "ls": "--", "dash": "dashed"},
    "ETKDGv4_Butina_1.0xRP": {"label": "ETKDGv4 Butina(RP)", "color": "#059669", "ls": "-.", "dash": "dashdot"},
    "ETKDGv3_Butina_1.0xRP": {"label": "ETKDGv3 Butina(RP)", "color": "#65A30D", "ls": ":", "dash": "dotted"},
    "ETKDGv4_DistPCA": {"label": "ETKDGv4 DistPCA", "color": "#DC2626", "ls": "-", "dash": "solid"},
    "ETKDGv3_DistPCA": {"label": "ETKDGv3 DistPCA", "color": "#64748B", "ls": "--", "dash": "dashed"},
}

CDF_GRID: np.ndarray = np.round(np.arange(0.0, 3.001, 0.05), 2)


@dataclass(frozen=True)
class FullK32Config:
    """Configuration for the full Platinum Diverse 2017 ``K = 1..32`` study."""

    sdf_path: Path = DEFAULT_SDF
    out_dir: Path = OUT_DIR
    limit: int = 0  # 0 = all 2,859 ligands
    m_pool: int = 200
    min_preprune_cutoff: float = 0.25
    min_max_confs: int = 200
    min_max_iters: int = 500
    min_timeout_s: float = 40.0
    etkdg_timeout_s: int = 30
    conforge_timeout_ms: int = 15_000
    rocs_k_max: int = 8
    n_jobs: int = 4
    checkpoint_every: int = 50
    resume: bool = True


def _select_dist_pca_for_budgets(
    h_stack: Chem.Mol,
    *,
    budgets: Sequence[int] = BUDGETS,
    n_components: int = 5,
    seed: int = 42,
) -> dict[int, list[int]]:
    """Select conformer indices closest to k-means centroid(s) in heavy-atom distance PCA space."""
    n_confs = h_stack.GetNumConformers()
    n_atoms = h_stack.GetNumAtoms()
    if n_confs == 0:
        return {k: [] for k in budgets}
    if n_confs == 1 or n_atoms < 2:
        return {k: [0] for k in budgets}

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
        return {k: [0] for k in budgets}
    d = min(int(n_components), n_nonzero)
    scores = u[:, :d] * s[:d]

    k1_idx = int(np.argmin(np.sum(scores * scores, axis=1)))
    n_uniq = len(np.unique(np.round(scores, 6), axis=0))
    out: dict[int, list[int]] = {}
    for k in budgets:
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
        # Fewer restarts for K >= 16 keeps pure-NumPy k-means fast (<25 ms/mol) while deterministic.
        n_init = 10 if k <= 8 else 5
        labels, centers = _kmeans_numpy(scores, n_cl, n_init=n_init, seed=seed)
        counts = sorted(
            [(int(np.sum(labels == c)), c) for c in range(n_cl)], key=lambda t: (-t[0], t[1])
        )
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


def _relax_pool_mmff94s_noestat(
    pool: Sequence[Chem.Mol],
    expected_stereo: str,
    *,
    max_iters: int = 500,
    timeout_s: float = 40.0,
) -> tuple[list[Chem.Mol], float, bool, int, bool]:
    """Relax ``pool`` with RDKit ``MMFF94s(NoEstat)`` (``SetMMFFEleTerm(False)``; UFF fallback).

    Never mixes UFF and MMFF energies on the same molecule.
    Returns ``(energy_sorted_mols, elapsed_s, used_uff_fallback, n_unconverged, timed_out)``.
    """
    t0 = time.perf_counter()
    if not pool:
        return [], 0.0, False, 0, False
    work = Chem.Mol(pool[0], True)
    for m in pool:
        work.AddConformer(m.GetConformer(0), assignId=True)
    n = work.GetNumConformers()
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    use_mmff = props is not None
    if use_mmff:
        props.SetMMFFEleTerm(False)

    relaxed: list[Chem.Mol] = []
    energies: list[float] = []
    n_unconv = 0
    timed_out = False
    for cid in range(n):
        if cid > 0 and (time.perf_counter() - t0) > timeout_s:
            timed_out = True
            break
        e_val = float("inf")
        try:
            ff = (
                AllChem.MMFFGetMoleculeForceField(work, props, confId=cid)
                if use_mmff
                else AllChem.UFFGetMoleculeForceField(work, confId=cid)
            )
            if ff is not None:
                rc = ff.Minimize(maxIts=int(max_iters))
                if rc == -1:
                    continue
                if rc == 1:
                    n_unconv += 1
                e_raw = float(ff.CalcEnergy())
                if math.isfinite(e_raw):
                    e_val = e_raw
        except Exception:
            continue
        if not math.isfinite(e_val):
            continue
        single = Chem.Mol(work, True)
        single.AddConformer(work.GetConformer(cid), assignId=True)
        if _stereo_smiles(single) == expected_stereo:
            relaxed.append(single)
            energies.append(e_val)
    elapsed = time.perf_counter() - t0
    if not relaxed:
        return [], elapsed, not use_mmff, n_unconv, timed_out
    order = sorted(range(len(relaxed)), key=lambda i: (energies[i], i))
    return [relaxed[i] for i in order], elapsed, not use_mmff, n_unconv, timed_out


def _evaluate_one_mol(args: tuple[int, str, str, FullK32Config]) -> dict[str, Any]:
    """Evaluate all 10 conformer methods across ``K = 1..32`` on one Platinum ligand."""
    idx, name, mol_block, cfg = args
    try:
        return _evaluate_one_mol_inner(idx, name, mol_block, cfg)
    except Exception as exc:
        logger.warning(f"Ligand idx={idx} ({name}) failed: {exc!r}")
        return {"idx": idx, "name": name, "ok": False, "error": repr(exc)}


def _evaluate_one_mol_inner(
    idx: int, name: str, mol_block: str, cfg: FullK32Config
) -> dict[str, Any]:
    """Inner per-ligand evaluator wrapped by :func:`_evaluate_one_mol`."""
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
    try:
        t_lists = TorsionFingerprints.CalculateTorsionLists(crys_nh)
        has_tfd = int(bool(t_lists[0] or t_lists[1]))
    except Exception:
        has_tfd = 0
    crys_rocs_ref = _prepare_ref_rocs(crys_nh)
    k_max = max(BUDGETS)

    # Store per-method selected conformers as (pool_key, local_idx) to deduplicate metric compute
    pools: dict[str, list[Chem.Mol]] = {}
    selected: dict[str, dict[int, list[tuple[str, int]]]] = {
        m: {k: [] for k in BUDGETS} for m in METHODS
    }

    def _process_etkdg_family(
        pool: list[Chem.Mol], tag: str, *, run_min: bool
    ) -> tuple[float, int, bool, int, bool]:
        if not pool:
            return 0.0, 0, False, 0, False
        pools[tag] = pool
        h_stack = _build_heavy_stack(pool)

        # 1. DistPCA across all K in BUDGETS
        pca_picks = _select_dist_pca_for_budgets(h_stack, budgets=BUDGETS, seed=42)
        selected[f"{tag}_DistPCA"] = {k: [(tag, i) for i in pca_picks[k]] for k in BUDGETS}

        # 2. Shared pairwise RMSD matrix for Butina, SP, and optional 0.25 A pre-pruning before MinNoEstat
        dists, rmat = _pairwise_rmsd_condensed(h_stack)
        clusters = (
            ((0,),)
            if len(pool) == 1
            else Butina.ClusterData(dists, len(pool), rmsd_pred, isDistData=True, reordering=True)
        )
        but_idx = [int(c[0]) for c in clusters[:k_max]]
        selected[f"{tag}_Butina_1.0xRP"] = {
            k: [(tag, i) for i in but_idx[:k]] for k in BUDGETS
        }

        emb_sp = Chem.Mol(pool[0], True)
        for m in pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        sp_idx = _greedy_radius_order(rmat, sp_order, 1.0 * rmsd_pred, k_max)
        selected[f"{tag}_SP_1.0xRP"] = {
            k: [(tag, i) for i in sp_idx[:k]] for k in BUDGETS
        }

        if not run_min:
            return 0.0, 0, False, 0, False

        # 3. Pre-prune at 0.25 A (SP-energy-ordered, up to min_max_confs) then MMFF94s(NoEstat)
        pre_idx = _greedy_radius_order(rmat, sp_order, cfg.min_preprune_cutoff, cfg.min_max_confs)
        min_mols, t_min, uff_fb, n_unconv, min_to = _relax_pool_mmff94s_noestat(
            [pool[i] for i in pre_idx],
            expected_stereo,
            max_iters=cfg.min_max_iters,
            timeout_s=cfg.min_timeout_s,
        )
        min_key = f"{tag}_min"
        pools[min_key] = min_mols
        if min_mols:
            min_idx = _greedy_rmsd_select(min_mols, 1.0 * rmsd_pred, k_max)
            selected[f"{tag}_MinNoEstat_1.0xRP"] = {
                k: [(min_key, i) for i in min_idx[:k]] for k in BUDGETS
            }
        return t_min, len(min_mols), uff_fb, n_unconv, min_to

    # Generate all 3 pools (only ETKDGv4 gets full MMFF94s(NoEstat) relaxation)
    p_v3, t_v3 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=3, m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s
    )
    _process_etkdg_family(p_v3, "ETKDGv3", run_min=False)

    p_v4, t_v4 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, m_pool=cfg.m_pool, timeout_s=cfg.etkdg_timeout_s
    )
    t_min_v4, n_min_v4, uff_v4, unconv_v4, to_v4 = _process_etkdg_family(
        p_v4, "ETKDGv4", run_min=True
    )

    cf_mols, t_cf = _run_conforge_best(expected_stereo, expected_stereo)
    pools["CF"] = cf_mols
    if cf_mols:
        i_cf_rp = _greedy_rmsd_select(cf_mols, 1.0 * rmsd_pred, k_max)
        i_cf_05 = _greedy_rmsd_select(cf_mols, 0.5, k_max)
        i_cf_10 = _greedy_rmsd_select(cf_mols, 1.0, k_max)
        selected["CF_Best_1.0xRP"] = {k: [("CF", i) for i in i_cf_rp[:k]] for k in BUDGETS}
        selected["CF_Best_Fixed05"] = {k: [("CF", i) for i in i_cf_05[:k]] for k in BUDGETS}
        selected["CF_Best_Fixed10"] = {k: [("CF", i) for i in i_cf_10[:k]] for k in BUDGETS}

    # Evaluate RMSD, TFD (all K), and 3D ROCS ComboT_fdef (K <= rocs_k_max) with deduplication cache
    cache_rms: dict[tuple[str, int], float] = {}
    cache_tfd: dict[tuple[str, int], float] = {}
    cache_rocs: dict[tuple[str, int], float] = {}
    cache_clash: dict[int, tuple[float, float]] = {}

    def _ensure_scored(pkey: str, ci: int, *, need_rocs: bool) -> None:
        key = (pkey, ci)
        if key not in cache_rms:
            m = pools[pkey][ci]
            m_nh = Chem.RemoveHs(Chem.Mol(m))
            try:
                rms_raw = float(
                    rdMolAlign.GetBestRMS(Chem.Mol(m_nh), crys_nh, maxMatches=MAX_RMS_MATCHES)
                )
                rms_v = rms_raw if math.isfinite(rms_raw) else float("nan")
            except Exception:
                rms_v = float("nan")
            try:
                tfd_raw = float(TorsionFingerprints.GetTFDBetweenMolecules(crys_nh, m_nh))
                tfd_v = tfd_raw if math.isfinite(tfd_raw) else float("nan")
            except Exception:
                tfd_v = float("nan")
            cache_rms[key] = rms_v
            cache_tfd[key] = tfd_v
        if need_rocs and key not in cache_rocs:
            m_nh = Chem.RemoveHs(Chem.Mol(pools[pkey][ci]))
            cache_rocs[key] = _rocs_combo_fdef(m_nh, crys_rocs_ref)

    row: dict[str, Any] = {
        "idx": idx,
        "name": name,
        "ok": True,
        "smiles": smi,
        "nha": nha,
        "rot_bonds": rot_b,
        "flex_bin": flex_bin,
        "rmsd_pred": rmsd_pred,
        "has_tfd": has_tfd,
        "n_cf_best": len(cf_mols),
        "n_etkdgv3": len(p_v3),
        "n_etkdgv4": len(p_v4),
        "n_min_v4": n_min_v4,
        "uff_fb_v4": int(uff_v4),
        "min_unconv_v4": unconv_v4,
        "min_timeout_v4": int(to_v4),
        "t_cf_s": round(t_cf, 3),
        "t_v3_s": round(t_v3, 3),
        "t_v4_s": round(t_v4, 3),
        "t_min_v4_s": round(t_min_v4, 3),
    }

    for meth in METHODS:
        for k in BUDGETS:
            refs = selected[meth][k]
            row[f"{meth}_k{k}_keff"] = len(refs)
            if not refs:
                row[f"{meth}_k{k}_rms"] = float("nan")
                row[f"{meth}_k{k}_tfd"] = float("nan")
                row[f"{meth}_k{k}_rocs"] = float("nan")
                continue
            need_rocs = k <= cfg.rocs_k_max
            best_rms = float("inf")
            best_tfd = float("inf")
            best_rocs = -1.0
            for pkey, ci in refs:
                _ensure_scored(pkey, ci, need_rocs=need_rocs)
                rv = cache_rms[(pkey, ci)]
                tv = cache_tfd[(pkey, ci)]
                if math.isfinite(rv) and rv < best_rms:
                    best_rms = rv
                if math.isfinite(tv) and tv < best_tfd:
                    best_tfd = tv
                if need_rocs:
                    cv = cache_rocs[(pkey, ci)]
                    if math.isfinite(cv) and cv > best_rocs:
                        best_rocs = cv
            row[f"{meth}_k{k}_rms"] = round(best_rms, 4) if math.isfinite(best_rms) else float("nan")
            row[f"{meth}_k{k}_tfd"] = round(best_tfd, 4) if math.isfinite(best_tfd) else float("nan")
            row[f"{meth}_k{k}_rocs"] = (
                round(best_rocs, 4) if (need_rocs and best_rocs >= 0.0) else float("nan")
            )

        # Bank geometry quality diagnostics at K = 4 (float NaN when empty so failures never crash or dilute)
        bank4 = [pools[pk][ci] for pk, ci in selected[meth][4]]
        a_clash, h_clash = _bank_clash_flags(bank4, cache_clash)
        min_int = _min_internal_rmsd(bank4)
        row[f"{meth}_k4_hvy_clash"] = float(h_clash)
        row[f"{meth}_k4_all_clash"] = float(a_clash)
        if not bank4:
            row[f"{meth}_k4_dup03"] = float("nan")
            row[f"{meth}_k4_dup05"] = float("nan")
        else:
            row[f"{meth}_k4_dup03"] = float(math.isfinite(min_int) and min_int < 0.30)
            row[f"{meth}_k4_dup05"] = float(math.isfinite(min_int) and min_int < 0.50)

    return row


def _required_columns() -> set[str]:
    cols = {
        "idx",
        "name",
        "ok",
        "flex_bin",
        "rmsd_pred",
        "has_tfd",
        "uff_fb_v4",
        "min_timeout_v4",
        "t_cf_s",
        "t_v3_s",
        "t_v4_s",
        "t_min_v4_s",
    }
    for meth in METHODS:
        for k in BUDGETS:
            cols.add(f"{meth}_k{k}_rms")
            cols.add(f"{meth}_k{k}_tfd")
            cols.add(f"{meth}_k{k}_rocs")
            cols.add(f"{meth}_k{k}_keff")
        cols.add(f"{meth}_k4_hvy_clash")
        cols.add(f"{meth}_k4_all_clash")
        cols.add(f"{meth}_k4_dup03")
        cols.add(f"{meth}_k4_dup05")
    return cols


def _safe_float(v: float, ndigits: int) -> float | None:
    """Round finite float for strict JSON, converting ``NaN``/``inf`` to ``None``."""
    return round(float(v), ndigits) if isinstance(v, (int, float)) and math.isfinite(v) else None


def _summarize_all_slices(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute unconditional metrics + empirical CDF arrays across all slices and ``K = 1..32``."""
    summary_rows: list[dict[str, Any]] = []
    dashboard_payload: dict[str, Any] = {
        "n_total": int(len(df)),
        "budgets": list(BUDGETS),
        "x_cdf": [float(v) for v in CDF_GRID],
        "slices": {},
    }

    for slice_key, slice_label in SLICES:
        sub = df if slice_key == "all" else df[df["flex_bin"] == slice_key]
        n_tot = len(sub)
        if n_tot == 0:
            continue
        rp = sub["rmsd_pred"].to_numpy(dtype=float)
        slice_dict: dict[str, Any] = {"label": slice_label, "n": int(n_tot), "by_k": {}}

        for k in BUDGETS:
            cf_col = f"CF_Best_1.0xRP_k{k}_rms"
            cf_raw = sub[cf_col].to_numpy(dtype=float)
            k_list: list[dict[str, Any]] = []

            for meth in METHODS:
                rms_raw = sub[f"{meth}_k{k}_rms"].to_numpy(dtype=float)
                tfd_raw = sub[f"{meth}_k{k}_tfd"].to_numpy(dtype=float)
                rocs_raw = sub[f"{meth}_k{k}_rocs"].to_numpy(dtype=float)
                keff = sub[f"{meth}_k{k}_keff"].to_numpy(dtype=float)

                ok_mask = np.isfinite(rms_raw)
                n_ok = int(np.sum(ok_mask))
                fail_pct = 100.0 * (1.0 - n_ok / n_tot)

                # Unconditional RMSD (failures = +inf so medians and % <= X never inflate)
                rms_uncond = np.where(ok_mask, rms_raw, np.inf)
                med_rms = float(np.median(rms_uncond))
                p90_rms = float(np.quantile(rms_uncond, 0.90))
                p05 = 100.0 * float(np.mean(rms_uncond <= 0.5))
                p10 = 100.0 * float(np.mean(rms_uncond <= 1.0))
                p15 = 100.0 * float(np.mean(rms_uncond <= 1.5))
                prp = 100.0 * float(np.mean(rms_uncond <= rp))
                cdf = [round(100.0 * float(np.mean(rms_uncond <= x)), 1) for x in CDF_GRID]

                # Unconditional TFD across torsion-bearing ligands (failed embeddings = worst-case 1.0)
                has_tfd_arr = (
                    sub["has_tfd"].to_numpy(dtype=int) == 1
                    if "has_tfd" in sub.columns
                    else np.isfinite(tfd_raw)
                )
                tfd_elig = np.where(np.isfinite(tfd_raw), tfd_raw, 1.0)[has_tfd_arr]
                med_tfd = float(np.median(tfd_elig)) if len(tfd_elig) else float("nan")

                # Unconditional ROCS ComboT_fdef when evaluated (K <= rocs_k_max; failed = 0.0)
                if np.any(np.isfinite(rocs_raw)):
                    rocs_uncond = np.where(np.isfinite(rocs_raw), rocs_raw, 0.0)
                    med_rocs = float(np.median(rocs_uncond))
                    p_rocs14 = 100.0 * float(np.mean(rocs_uncond >= 1.40))
                else:
                    med_rocs = float("nan")
                    p_rocs14 = float("nan")

                paired_mask = np.isfinite(rms_raw) & np.isfinite(cf_raw)
                n_paired = int(np.sum(paired_mask))
                if meth == "CF_Best_1.0xRP":
                    p_str = "ref"
                elif n_paired == 0:
                    p_str = "n/a"
                else:
                    diffs = rms_raw[paired_mask] - cf_raw[paired_mask]
                    if np.all(diffs == 0.0):
                        p_str = "1.0000"
                    else:
                        p_vs_cf = _paired_wilcoxon_p(rms_raw, cf_raw)
                        p_str = _fmt_p(p_vs_cf) if math.isfinite(p_vs_cf) else "n/a"
                hvy_clash = (
                    100.0 * float(sub[f"{meth}_k4_hvy_clash"].mean()) if f"{meth}_k4_hvy_clash" in sub else float("nan")
                )
                dup03 = (
                    100.0 * float(sub[f"{meth}_k4_dup03"].mean()) if f"{meth}_k4_dup03" in sub else float("nan")
                )
                dup05 = (
                    100.0 * float(sub[f"{meth}_k4_dup05"].mean()) if f"{meth}_k4_dup05" in sub else float("nan")
                )

                rec = {
                    "slice": slice_key,
                    "n_total": int(n_tot),
                    "k": int(k),
                    "method": meth,
                    "n_ok": n_ok,
                    "fail_pct": round(fail_pct, 2),
                    "mean_keff": round(float(np.mean(keff)), 2),
                    "med_rms": round(med_rms, 4) if math.isfinite(med_rms) else float("nan"),
                    "p90_rms": round(p90_rms, 4) if math.isfinite(p90_rms) else float("nan"),
                    "pct_le_05": round(p05, 1),
                    "pct_le_10": round(p10, 1),
                    "pct_le_15": round(p15, 1),
                    "pct_le_rp": round(prp, 1),
                    "med_tfd": round(med_tfd, 4) if math.isfinite(med_tfd) else float("nan"),
                    "med_rocs": round(med_rocs, 4) if math.isfinite(med_rocs) else float("nan"),
                    "pct_rocs_ge_14": round(p_rocs14, 1) if math.isfinite(p_rocs14) else float("nan"),
                    "hvy_clash_k4_pct": round(hvy_clash, 2) if math.isfinite(hvy_clash) else float("nan"),
                    "dup03_k4_pct": round(dup03, 1) if math.isfinite(dup03) else float("nan"),
                    "dup05_k4_pct": round(dup05, 1) if math.isfinite(dup05) else float("nan"),
                    "n_paired_vs_cf": n_paired,
                    "p_rms_vs_cf": p_str,
                }
                summary_rows.append(rec)
                st = METHOD_STYLE[meth]
                k_list.append(
                    {
                        "key": meth,
                        "label": st["label"],
                        "color": st["color"],
                        "dash": st["dash"],
                        "med": _safe_float(med_rms, 4),
                        "p90": _safe_float(p90_rms, 4),
                        "p05": rec["pct_le_05"],
                        "p10": rec["pct_le_10"],
                        "p15": rec["pct_le_15"],
                        "prp": rec["pct_le_rp"],
                        "tfd": _safe_float(med_tfd, 4),
                        "rocs": _safe_float(med_rocs, 4),
                        "keff": rec["mean_keff"],
                        "fail": rec["fail_pct"],
                        "clash": _safe_float(hvy_clash, 2),
                        "dup03": _safe_float(dup03, 1),
                        "p_vs_cf": rec["p_rms_vs_cf"],
                        "cdf": cdf,
                    }
                )
            # Sort bars by med_rms ascending
            k_list.sort(key=lambda d: (d["med"] if isinstance(d["med"], (int, float)) and math.isfinite(d["med"]) else 999.0))
            slice_dict["by_k"][f"k{k}"] = k_list
        dashboard_payload["slices"][slice_key] = slice_dict

    return pd.DataFrame(summary_rows), dashboard_payload


def _generate_figures(sum_df: pd.DataFrame, payload: dict[str, Any], out_dir: Path) -> None:
    """Save static publication figures (``.png`` + ``.svg``) for thesis Methods/Results."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Figure 1: % <= 1.0 A crystal recovery vs K (1..32) split into 2x2 flexibility panels
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    x_pos = np.arange(len(BUDGETS))
    for ax, (skey, slabel) in zip(axes.flat, SLICES):
        sub = sum_df[sum_df["slice"] == skey]
        n_s = int(sub["n_total"].iloc[0]) if len(sub) else 0
        for meth in METHODS:
            msub = sub[sub["method"] == meth].sort_values("k")
            if msub.empty:
                continue
            st = METHOD_STYLE[meth]
            ax.plot(
                x_pos,
                msub["pct_le_10"].to_numpy(dtype=float),
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2.2 if meth in ("CF_Best_1.0xRP", "ETKDGv4_MinNoEstat_1.0xRP", "ETKDGv4_SP_1.0xRP") else 1.5,
                marker="o",
                markersize=4.5,
            )
        ax.set_title(f"{slabel} (n = {n_s:,})", fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(k) for k in BUDGETS])
        ax.set_ylim(0, 102)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.set_ylabel("% Ligands <= 1.0 A RMSD (Unconditional)")
        ax.set_xlabel("Reference Conformer Budget K")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        f"Platinum Diverse 2017 (N = {payload['n_total']:,}): Bioactive Pose Recovery Scaling (K = 1 to 32) by Flexibility",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    fig.savefig(out_dir / "fig1_scaling_pct10_by_flexibility.png", dpi=220)
    fig.savefig(out_dir / "fig1_scaling_pct10_by_flexibility.svg")
    plt.close(fig)

    # Figure 2: Median RMSD, Median TFD, and Median 3D ROCS ComboT_fdef vs K (All ligands)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    sub_all = sum_df[sum_df["slice"] == "all"]
    specs = [
        ("med_rms", "Median Crystal RMSD (A) [lower = better]", True),
        ("med_tfd", "Median Torsion Fingerprint Dev. (TFD) [lower = better]", True),
        ("med_rocs", "Median 3D ROCS ComboT_fdef [higher = better]", False),
    ]
    for ax, (col, ylabel, _) in zip(axes, specs):
        for meth in METHODS:
            msub = sub_all[sub_all["method"] == meth].sort_values("k")
            if msub.empty:
                continue
            st = METHOD_STYLE[meth]
            ax.plot(
                x_pos,
                msub[col].to_numpy(dtype=float),
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2.1 if meth in ("CF_Best_1.0xRP", "ETKDGv4_MinNoEstat_1.0xRP", "ETKDGv4_SP_1.0xRP") else 1.4,
                marker="o",
                markersize=4.2,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(k) for k in BUDGETS])
        ax.set_xlabel("Reference Conformer Budget K")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        f"Platinum Diverse 2017 (N = {payload['n_total']:,}): RMSD, Torsional (TFD), and 3D ROCS Scaling (K = 1 to 32)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.93))
    fig.savefig(out_dir / "fig2_rmsd_tfd_rocs_scaling.png", dpi=220)
    fig.savefig(out_dir / "fig2_rmsd_tfd_rocs_scaling.svg")
    plt.close(fig)

    # Figure 3: Empirical CDF curves at K = 1, K = 4, K = 16 (All ligands)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    x_cdf = np.asarray(payload["x_cdf"], dtype=float)
    for ax, k_val in zip(axes, (1, 4, 16)):
        rows = payload["slices"]["all"]["by_k"][f"k{k_val}"]
        for r in rows:
            st = METHOD_STYLE[r["key"]]
            ax.plot(
                x_cdf,
                r["cdf"],
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2.1 if r["key"] in ("CF_Best_1.0xRP", "ETKDGv4_MinNoEstat_1.0xRP", "ETKDGv4_SP_1.0xRP") else 1.4,
            )
        ax.axvline(1.0, color="#334155", linestyle="--", linewidth=1.1, alpha=0.7)
        ax.set_title(f"K = {k_val} Reference Conformers", fontweight="bold")
        ax.set_xlabel("Crystal Pose RMSD (A)")
        ax.set_xlim(0.0, 3.0)
        ax.set_ylim(0.0, 102.0)
        ax.grid(True, alpha=0.25, linestyle="--")
    axes[0].set_ylabel("Cumulative Ligands Recovered (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        f"Platinum Diverse 2017 (N = {payload['n_total']:,}): Empirical Crystal Recovery CDFs (K = 1, 4, 16)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.93))
    fig.savefig(out_dir / "fig3_cdf_k1_k4_k16.png", dpi=220)
    fig.savefig(out_dir / "fig3_cdf_k1_k4_k16.svg")
    plt.close(fig)


def _write_interactive_html(payload: dict[str, Any], out_path: Path) -> None:
    """Write standalone interactive HTML dashboard (``K = 1..32`` + flexibility slice toggle)."""
    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Platinum Diverse 2017 (N = {payload['n_total']:,}) K = 1..32 Benchmark</title>
  <style>
    :root {{
      --bg: #ffffff; --fg: #0f172a; --muted: #64748b; --card: #f8fafc; --border: #e2e8f0;
      --accent: #1d4ed8; --accent-fg: #ffffff;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120; --fg: #e2e8f0; --muted: #94a3b8; --card: #111827; --border: #1e293b;
        --accent: #3b82f6; --accent-fg: #ffffff;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 16px; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; }}
    .wrap {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
    .bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; padding-bottom: 10px; border-bottom: 1px solid var(--border); }}
    .grp {{ display: inline-flex; flex-wrap: wrap; gap: 4px; align-items: center; }}
    .btn {{ padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border); background: transparent; color: var(--fg); font-size: 12px; font-weight: 600; cursor: pointer; }}
    .btn.on {{ background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
    @media (max-width: 920px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
    .title {{ font-size: 13px; font-weight: 700; margin-bottom: 8px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--muted); }}
    .row-bar {{ display: grid; grid-template-columns: 220px 1fr 130px; gap: 8px; align-items: center; padding: 4px 6px; border-radius: 6px; cursor: pointer; transition: opacity 120ms ease; }}
    .row-bar:hover {{ background: rgba(100,116,139,0.12); }}
    .track {{ position: relative; height: 14px; background: rgba(148,163,184,0.2); border-radius: 4px; overflow: hidden; }}
    .seg {{ position: absolute; top: 0; bottom: 0; left: 0; border-radius: 4px; }}
    .mark {{ position: absolute; top: -1px; width: 2px; height: 16px; background: var(--fg); }}
    .strip {{ padding: 10px 12px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="grp" id="kBtns"></div>
    <div class="grp" id="sBtns"></div>
  </div>
  <div class="mono" id="subHdr"></div>
  <div class="grid">
    <div class="card">
      <div class="title">Cumulative Crystal Pose Recovery (% &le; RMSD)</div>
      <svg id="cdfSvg" viewBox="0 0 460 285" style="width:100%;height:auto;display:block;"></svg>
    </div>
    <div class="card">
      <div class="title">Accuracy Thresholds (&le;0.5 &middot; &le;1.0 &middot; &le;1.5 &Aring; &middot; | RMSD_pred)</div>
      <div id="barsBox"></div>
    </div>
  </div>
  <div class="card">
    <div class="title">Scaling Across Conformer Budget K = 1 &rarr; 32 (% Ligands &le; 1.0 &Aring; RMSD)</div>
    <svg id="scaleSvg" viewBox="0 0 1060 235" style="width:100%;height:auto;display:block;"></svg>
  </div>
  <div class="strip mono" id="detailStrip"></div>
</div>
<script>
const DATA = {data_json};
const DASH = {{ solid: "", dashed: "6,4", dashdot: "7,3,2,3", dotted: "2,3" }};
const svgNS = "http://www.w3.org/2000/svg";
let activeK = "k4";
let activeSlice = "all";
let hoverKey = null;

function el(tag, attrs, txt) {{
  const n = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, String(v));
  if (txt !== undefined) n.textContent = txt;
  return n;
}}

function fmt(v, d) {{ return (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(d) : "n/a"; }}

function renderButtons() {{
  const kb = document.getElementById("kBtns");
  kb.innerHTML = "";
  for (const k of DATA.budgets) {{
    const b = document.createElement("button");
    b.className = "btn" + (activeK === "k" + k ? " on" : "");
    b.textContent = k === 4 ? "K = 4 (RL)" : "K = " + k;
    b.onclick = () => {{ activeK = "k" + k; hoverKey = null; render(); }};
    kb.appendChild(b);
  }}
  const sb = document.getElementById("sBtns");
  sb.innerHTML = "";
  for (const [sk, sv] of Object.entries(DATA.slices)) {{
    const b = document.createElement("button");
    b.className = "btn" + (activeSlice === sk ? " on" : "");
    b.textContent = sv.label + " (" + sv.n + ")";
    b.onclick = () => {{ activeSlice = sk; hoverKey = null; render(); }};
    sb.appendChild(b);
  }}
}}

function renderDetail(row) {{
  const rows = DATA.slices[activeSlice].by_k[activeK];
  const r = row || rows[0];
  document.getElementById("detailStrip").innerHTML =
    `<span style="font-weight:700;color:${{r.color}}">${{r.label}}</span>` +
    `<span>Med RMSD <b>${{fmt(r.med, 3)}} &Aring;</b> (p90 ${{fmt(r.p90, 3)}})</span>` +
    `<span>&le;0.5: ${{fmt(r.p05, 1)}}% &middot; &le;1.0: <b>${{fmt(r.p10, 1)}}%</b> &middot; &le;1.5: ${{fmt(r.p15, 1)}}% &middot; &le;RP: ${{fmt(r.prp, 1)}}%</span>` +
    `<span>TFD <b>${{fmt(r.tfd, 4)}}</b> &middot; ROCS <b>${{fmt(r.rocs, 3)}}</b> &middot; K_eff ${{fmt(r.keff, 2)}}</span>` +
    `<span>p vs CF: ${{r.p_vs_cf}} &middot; K=4 Clash ${{fmt(r.clash, 2)}}% &middot; K=4 Dup&lt;0.3A ${{fmt(r.dup03, 1)}}%</span>`;
}}

function applyHover(key) {{
  hoverKey = key;
  const rows = DATA.slices[activeSlice].by_k[activeK];
  const matched = key ? rows.find((x) => x.key === key) : null;
  renderDetail(matched);
  document.querySelectorAll("[data-mkey]").forEach((node) => {{
    const m = node.getAttribute("data-mkey");
    const isHit = key !== null && m === key;
    const isActive = key === null || isHit;
    if (node.tagName === "polyline") {{
      node.setAttribute("stroke-width", isHit ? "3.2" : (isActive ? "2.0" : "1.0"));
      node.setAttribute("stroke-opacity", isActive ? "1.0" : "0.18");
    }} else if (node.tagName === "circle") {{
      node.setAttribute("r", isHit ? "4.3" : "3.0");
      node.setAttribute("opacity", isActive ? "1.0" : "0.18");
    }} else if (node.tagName === "text") {{
      node.setAttribute("opacity", isActive ? "1.0" : "0.30");
    }} else {{
      node.style.opacity = isActive ? "1" : "0.35";
    }}
  }});
}}

function renderCDF() {{
  const svg = document.getElementById("cdfSvg");
  svg.innerHTML = "";
  const rows = DATA.slices[activeSlice].by_k[activeK];
  const W = 460, H = 285, ml = 40, mr = 14, mt = 12, mb = 32;
  const pw = W - ml - mr, ph = H - mt - mb;
  const sx = (v) => ml + (v / 3.0) * pw;
  const sy = (v) => mt + ph - (v / 100.0) * ph;
  for (const yv of [0, 25, 50, 75, 100]) {{
    svg.appendChild(el("line", {{ x1: ml, y1: sy(yv), x2: W - mr, y2: sy(yv), stroke: "var(--border)", "stroke-width": 1 }}));
    svg.appendChild(el("text", {{ x: ml - 6, y: sy(yv) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 }}, yv + "%"));
  }}
  for (const xv of [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) {{
    svg.appendChild(el("line", {{ x1: sx(xv), y1: mt, x2: sx(xv), y2: H - mb, stroke: xv === 1.0 ? "var(--muted)" : "var(--border)", "stroke-width": xv === 1.0 ? 1.4 : 0.8, "stroke-dasharray": xv === 1.0 ? "4,3" : "" }}));
    svg.appendChild(el("text", {{ x: sx(xv), y: H - mb + 15, "text-anchor": "middle", fill: xv === 1.0 ? "var(--fg)" : "var(--muted)", "font-size": 11, "font-weight": xv === 1.0 ? "700" : "400" }}, xv.toFixed(1)));
  }}
  svg.appendChild(el("text", {{ x: ml + pw / 2, y: H - 2, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }}, "Crystal Pose RMSD (A)"));
  for (const r of [...rows].reverse()) {{
    const pts = DATA.x_cdf.map((x, i) => `${{sx(x).toFixed(1)}},${{sy(r.cdf[i]).toFixed(1)}}`).join(" ");
    const pl = el("polyline", {{ "data-mkey": r.key, fill: "none", stroke: r.color, "stroke-width": 2.0, "stroke-opacity": 1.0, "stroke-dasharray": DASH[r.dash] || "", points: pts, style: "cursor:pointer" }});
    pl.onmouseenter = () => applyHover(r.key);
    pl.onmouseleave = () => applyHover(null);
    svg.appendChild(pl);
  }}
}}

function renderBars() {{
  const box = document.getElementById("barsBox");
  box.innerHTML = "";
  const rows = DATA.slices[activeSlice].by_k[activeK];
  for (const r of rows) {{
    const d = document.createElement("div");
    d.className = "row-bar";
    d.setAttribute("data-mkey", r.key);
    d.innerHTML =
      `<div style="font-size:12px;font-weight:600;color:${{r.color}};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${{r.label}}">${{r.label}}</div>` +
      `<div class="track">` +
      `<div class="seg" style="width:${{r.p15}}%;background:${{r.color}};opacity:0.25;"></div>` +
      `<div class="seg" style="width:${{r.p10}}%;background:${{r.color}};opacity:0.62;"></div>` +
      `<div class="seg" style="width:${{r.p05}}%;background:${{r.color}};opacity:1.0;"></div>` +
      `<div class="mark" style="left:${{r.prp}}%;" title="<= RMSD_pred: ${{fmt(r.prp, 1)}}%"></div>` +
      `</div>` +
      `<div class="mono" style="text-align:right;"><b>${{fmt(r.p10, 1)}}%</b> &middot; ${{fmt(r.med, 2)}}A</div>`;
    d.onmouseenter = () => applyHover(r.key);
    d.onmouseleave = () => applyHover(null);
    box.appendChild(d);
  }}
}}

function renderScale() {{
  const svg = document.getElementById("scaleSvg");
  svg.innerHTML = "";
  const W = 1060, H = 235, ml = 46, mr = 270, mt = 14, mb = 32;
  const pw = W - ml - mr, ph = H - mt - mb;
  const ks = DATA.budgets;
  const sx = (i) => ml + (i / (ks.length - 1)) * pw;
  const sy = (v) => mt + ph - (v / 100.0) * ph;
  for (const yv of [0, 25, 50, 75, 100]) {{
    svg.appendChild(el("line", {{ x1: ml, y1: sy(yv), x2: W - mr, y2: sy(yv), stroke: "var(--border)", "stroke-width": 1 }}));
    svg.appendChild(el("text", {{ x: ml - 8, y: sy(yv) + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 }}, yv + "%"));
  }}
  ks.forEach((k, i) => {{
    const isAct = activeK === "k" + k;
    svg.appendChild(el("line", {{ x1: sx(i), y1: mt, x2: sx(i), y2: H - mb, stroke: isAct ? "var(--accent)" : "var(--border)", "stroke-width": isAct ? 1.8 : 0.8, "stroke-dasharray": isAct ? "4,3" : "" }}));
    svg.appendChild(el("text", {{ x: sx(i), y: H - mb + 16, "text-anchor": "middle", fill: isAct ? "var(--accent)" : "var(--muted)", "font-size": 11, "font-weight": isAct ? "700" : "400" }}, "K=" + k));
  }});
  const byK = DATA.slices[activeSlice].by_k;
  const k32Rows = [...byK["k" + ks[ks.length - 1]]].sort((a, b) => (b.p10 ?? -1) - (a.p10 ?? -1));
  k32Rows.forEach((refRow, rankIdx) => {{
    const pts = ks.map((k, i) => {{
      const found = byK["k" + k].find((x) => x.key === refRow.key);
      return [sx(i), sy(found ? found.p10 : 0)];
    }});
    const pl = el("polyline", {{
      "data-mkey": refRow.key,
      fill: "none", stroke: refRow.color,
      "stroke-width": 2.0, "stroke-opacity": 1.0,
      "stroke-dasharray": DASH[refRow.dash] || "",
      points: pts.map((p) => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" "),
      style: "cursor:pointer"
    }});
    pl.onmouseenter = () => applyHover(refRow.key);
    pl.onmouseleave = () => applyHover(null);
    svg.appendChild(pl);
    pts.forEach((p) => {{
      const c = el("circle", {{ "data-mkey": refRow.key, cx: p[0], cy: p[1], r: 3.0, fill: refRow.color, opacity: 1.0, style: "cursor:pointer" }});
      c.onmouseenter = () => applyHover(refRow.key);
      c.onmouseleave = () => applyHover(null);
      svg.appendChild(c);
    }});
    const lbl = el("text", {{
      "data-mkey": refRow.key, x: W - mr + 10, y: mt + 13 + rankIdx * 18,
      fill: refRow.color, "font-size": 11, "font-weight": "600", opacity: 1.0, style: "cursor:pointer"
    }}, `${{refRow.label}} (${{fmt(refRow.p10, 1)}}%)`);
    lbl.onmouseenter = () => applyHover(refRow.key);
    lbl.onmouseleave = () => applyHover(null);
    svg.appendChild(lbl);
  }});
}}

function render() {{
  renderButtons();
  const sl = DATA.slices[activeSlice];
  document.getElementById("subHdr").textContent = `Platinum Diverse 2017 · ${{sl.label}} (n = ${{sl.n}}) · Budget ${{activeK.toUpperCase()}} · Hover any method to highlight across all panels`;
  renderCDF();
  renderBars();
  renderScale();
  renderDetail(null);
}}
render();
</script>
</body>
</html>
"""
    _atomic_write_text(out_path, html)


def _write_report(df: pd.DataFrame, sum_df: pd.DataFrame, wall_s: float, cfg: FullK32Config) -> None:
    """Write human-readable pedagogical ``REPORT.md`` across ``K = 1..32`` and flexibility slices."""
    n_tot = len(df)
    fb = df["flex_bin"].value_counts().to_dict()
    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Full Platinum Diverse 2017 (`N = {n_tot:,}`) Multi-Budget (`K = 1..32`) Conformer Benchmark",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` · **Wall time:** `{wall_s / 60.0:.1f} min` (`{wall_s / max(n_tot, 1):.2f} s/mol` across `{cfg.n_jobs}` workers).",
        f"- **Dataset:** Full Platinum Diverse 2017 (`N = {n_tot:,}` experimental PDB crystal ligands: `{fb.get('rigid_0_2', 0):,}` rigid `0-2 RotB`, `{fb.get('intermediate_3_6', 0):,}` moderate `3-6 RotB`, `{fb.get('flexible_7plus', 0):,}` flexible `7+ RotB`).",
        f"- **Pools & Force Field:** `CONFORGE Systematic Best` (`M = 200`, `MMFF94S_RTOR_NO_ESTAT`, `E <= 15 kcal/mol`, `minRMSD = 0.3 A`) vs. `ETKDGv3` & `ETKDGv4` (`M = {cfg.m_pool}`). Minimized `ETKDGv4` uses **`MMFF94s(NoEstat)`** (`SetMMFFEleTerm(False)`, `0.25 A`-prepruned `<= {cfg.min_max_confs}` unique poses, stereo-verified; UFF fallback on `{int(df['uff_fb_v4'].sum())}` ligands). 3D ROCS evaluated through `K = {cfg.rocs_k_max}`; RMSD & TFD across all `K = 1..32`.",
        f"- **Mean Generator Wall Time (1-core):** `CF_Best = {df['t_cf_s'].mean():.2f} s/mol` · `ETKDGv3 = {df['t_v3_s'].mean():.2f} s/mol` · `ETKDGv4 = {df['t_v4_s'].mean():.2f} s/mol` (`+MinNoEstat {df['t_min_v4_s'].mean():.2f} s`).",
        "- **Interactive & Static Figures:** `platinum_full_2859_k32_dashboard.html`, `fig1_scaling_pct10_by_flexibility.{png,svg}`, `fig2_rmsd_tfd_rocs_scaling.{png,svg}`, `fig3_cdf_k1_k4_k16.{png,svg}`.",
        "",
        "## 1. Overall Scaling Across Conformer Budgets (`K = 1, 2, 4, 8, 16, 32` — All Ligands)",
        "",
        "| Method | `K=1` (`<=1A` / Med) | `K=2` (`<=1A` / Med) | **`K=4` (`<=1A` / Med / TFD / ROCS)** | `K=8` (`<=1A` / Med) | `K=16` (`<=1A` / Med) | `K=32` (`<=1A` / Med) | `K=4` `K_eff` | `K=4` Clash / Dup`<0.3A` |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sub_all = sum_df[sum_df["slice"] == "all"]
    order_k4 = sub_all[sub_all["k"] == 4].sort_values("med_rms")["method"].tolist()
    for meth in order_k4:
        m_by_k = {int(r["k"]): r for _, r in sub_all[sub_all["method"] == meth].iterrows()}
        r4 = m_by_k[4]
        cells = [
            f"`{m_by_k[k]['pct_le_10']:.1f}%` / `{m_by_k[k]['med_rms']:.3f}`"
            for k in (1, 2, 8, 16, 32)
        ]
        c4 = f"**`{r4['pct_le_10']:.1f}%` / `{r4['med_rms']:.3f}`** / `{r4['med_tfd']:.4f}` / `{r4['med_rocs']:.3f}`"
        lines.append(
            f"| `{meth}` | {cells[0]} | {cells[1]} | {c4} | {cells[2]} | {cells[3]} | {cells[4]} | "
            f"`{r4['mean_keff']:.2f}` | `{r4['hvy_clash_k4_pct']:.2f}%` / `{r4['dup03_k4_pct']:.1f}%` |"
        )

    for skey, slabel in SLICES[1:]:
        sub_s = sum_df[sum_df["slice"] == skey]
        n_s = int(sub_s["n_total"].iloc[0]) if len(sub_s) else 0
        lines.extend(
            [
                "",
                f"## Flexibility Slice: {slabel} (`n = {n_s:,}`)",
                "",
                "| Method | `K=1` (`<=1A` / Med) | `K=2` (`<=1A` / Med) | **`K=4` (`<=1A` / Med / TFD / ROCS)** | `K=8` (`<=1A` / Med) | `K=16` (`<=1A` / Med) | `K=32` (`<=1A` / Med) | `K=4` `p` vs `CF` |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        ord_s = sub_s[sub_s["k"] == 4].sort_values("med_rms")["method"].tolist()
        for meth in ord_s:
            m_by_k = {int(r["k"]): r for _, r in sub_s[sub_s["method"] == meth].iterrows()}
            r4 = m_by_k[4]
            cells = [
                f"`{m_by_k[k]['pct_le_10']:.1f}%` / `{m_by_k[k]['med_rms']:.3f}`"
                for k in (1, 2, 8, 16, 32)
            ]
            c4 = f"**`{r4['pct_le_10']:.1f}%` / `{r4['med_rms']:.3f}`** / `{r4['med_tfd']:.4f}` / `{r4['med_rocs']:.3f}`"
            lines.append(
                f"| `{meth}` | {cells[0]} | {cells[1]} | {c4} | {cells[2]} | {cells[3]} | {cells[4]} | `{r4['p_rms_vs_cf']}` |"
            )

    lines.append("")
    _atomic_write_text(cfg.out_dir / "REPORT.md", "\n".join(lines))


def _is_ok_flag(val: Any) -> bool:
    """Safely interpret boolean/string ``ok`` flags loaded from TSV checkpoints."""
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def run_study(cfg: FullK32Config, *, replot_only: bool = False) -> None:
    """Execute (or replot) the full Platinum Diverse 2017 ``K = 1..32`` study."""
    RDLogger.DisableLog("rdApp.*")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    per_mol_path = cfg.out_dir / "per_molecule_results.tsv"

    t0 = time.perf_counter()
    if replot_only:
        if not per_mol_path.exists() or per_mol_path.stat().st_size == 0:
            raise FileNotFoundError(f"Cannot --replot-only: missing or empty {per_mol_path}")
        df_raw = pd.read_csv(per_mol_path, sep="\t")
        df = df_raw[df_raw["ok"].map(_is_ok_flag)].copy()
        wall_s = 0.0
    else:
        if not hasattr(rdDistGeom, "ETKDGv4"):
            raise RuntimeError(
                f"RDKit {rdkit.__version__} does not expose rdDistGeom.ETKDGv4 (requires RDKit >= 2026.09)."
            )
        _ensure_platinum_sdf(cfg.sdf_path)
        suppl = Chem.SDMolSupplier(str(cfg.sdf_path), removeHs=False, sanitize=True)
        all_items: list[tuple[int, str, str]] = []
        for idx, m in enumerate(suppl):
            if m is None:
                continue
            name = m.GetProp("_Name") if m.HasProp("_Name") else f"lig_{idx}"
            all_items.append((idx, name, Chem.MolToMolBlock(m)))
        if cfg.limit > 0:
            # Deterministic nested permutation so smaller limits are strict prefixes of larger ones
            rng = np.random.default_rng(42)
            pick = sorted(int(i) for i in rng.permutation(len(all_items))[: min(cfg.limit, len(all_items))])
            all_items = [all_items[i] for i in pick]

        target_indices = {item[0] for item in all_items}
        done_rows: dict[int, dict[str, Any]] = {}
        if cfg.resume and per_mol_path.exists() and per_mol_path.stat().st_size > 0:
            prev = pd.read_csv(per_mol_path, sep="\t")
            if cfg.limit > 0 and len(prev) > cfg.limit:
                raise ValueError(
                    f"Refusing to --resume with --limit {cfg.limit} against {per_mol_path} "
                    f"which already holds {len(prev)} rows (would truncate checkpoint). "
                    "Use a separate --out-dir or omit --limit."
                )
            ok_prev = prev[prev["ok"].map(_is_ok_flag)] if "ok" in prev.columns else prev.iloc[0:0]
            if len(ok_prev) > 0:
                missing = _required_columns() - set(prev.columns)
                if missing:
                    raise ValueError(
                        f"Existing {per_mol_path} is missing required columns ({sorted(missing)[:5]}...); "
                        "delete it or run with --no-resume."
                    )
                for rec in ok_prev.to_dict(orient="records"):
                    r_idx = int(rec["idx"])
                    if r_idx in target_indices:
                        done_rows[r_idx] = rec
            logger.info(
                f"Resumed {len(done_rows)} / {len(all_items)} completed ligands from {per_mol_path}"
            )

        todo = [(idx, name, mb, cfg) for idx, name, mb in all_items if idx not in done_rows]
        logger.info(
            f"Running full Platinum K=1..32 study: {len(todo)} remaining / {len(all_items)} total "
            f"across {len(METHODS)} methods x {len(BUDGETS)} budgets using {cfg.n_jobs} forkserver workers..."
        )

        if todo:
            mp_ctx = multiprocessing.get_context("forkserver")
            done_since_ckpt = 0
            n_resumed = len(done_rows)
            with ProcessPoolExecutor(
                max_workers=cfg.n_jobs,
                mp_context=mp_ctx,
                initializer=_init_worker,
                initargs=(cfg.conforge_timeout_ms,),
            ) as pool:
                futures = [pool.submit(_evaluate_one_mol, item) for item in todo]
                for fut in as_completed(futures):
                    rec = fut.result()
                    done_rows[int(rec["idx"])] = rec
                    done_since_ckpt += 1
                    n_done = len(done_rows)
                    if done_since_ckpt >= cfg.checkpoint_every or n_done == len(all_items):
                        df_ckpt = pd.DataFrame([done_rows[k] for k in sorted(done_rows)])
                        _atomic_write_text(per_mol_path, df_ckpt.to_csv(sep="\t", index=False))
                        elapsed = time.perf_counter() - t0
                        done_new = n_done - n_resumed
                        rate = elapsed / max(done_new, 1)
                        eta_min = (len(all_items) - n_done) * rate / 60.0
                        logger.info(
                            f"Checkpoint: {n_done}/{len(all_items)} ({100.0 * n_done / len(all_items):.1f}%) | "
                            f"{rate:.2f} s/mol | elapsed {elapsed / 60.0:.1f} min | ETA {eta_min:.1f} min"
                        )
                        done_since_ckpt = 0

        df_all = pd.DataFrame([done_rows[k] for k in sorted(done_rows)])
        _atomic_write_text(per_mol_path, df_all.to_csv(sep="\t", index=False))
        df = df_all[df_all["ok"].map(_is_ok_flag)].copy()
        wall_s = time.perf_counter() - t0

    if df.empty:
        raise RuntimeError(f"No valid ligands evaluated in {per_mol_path}; aborting report generation.")

    sum_df, payload = _summarize_all_slices(df)
    _atomic_write_text(cfg.out_dir / "summary_overall_and_slices.tsv", sum_df.to_csv(sep="\t", index=False))
    _atomic_write_text(cfg.out_dir / "summary.json", json.dumps(payload, indent=2, allow_nan=False) + "\n")
    _generate_figures(sum_df, payload, cfg.out_dir)
    _write_interactive_html(payload, cfg.out_dir / "platinum_full_2859_k32_dashboard.html")
    _write_report(df, sum_df, wall_s, cfg)
    logger.info(
        f"DONE! Wrote REPORT.md, figures (.png/.svg), and HTML dashboard -> {cfg.out_dir} "
        f"(N={len(df)}, wall={wall_s / 60.0:.1f} min)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=0, help="0 = full 2,859 Platinum dataset")
    parser.add_argument("--m-pool", type=int, default=200)
    parser.add_argument("--rocs-k-max", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = FullK32Config(
        out_dir=Path(args.out_dir),
        limit=int(args.limit),
        m_pool=int(args.m_pool),
        min_max_confs=int(args.m_pool),
        rocs_k_max=int(args.rocs_k_max),
        n_jobs=int(args.n_jobs),
        checkpoint_every=int(args.checkpoint_every),
        resume=not bool(args.no_resume),
    )
    run_study(cfg, replot_only=bool(args.replot_only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
