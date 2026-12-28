"""Experimental CONFORGE & ETKDGv3 reference-selection study evaluated by TFD, RMSD, and 3D ROCS.

Tests whether scaling PubChem3D's ``RMSD_pred`` (``c * RMSD_pred`` for ``c in {1.0, 1.5, 2.0}``),
replacing it with fixed radii (``0.5 / 1.0 / 1.25 / 1.5 A``), or eliminating cutoffs altogether
via Boltzmann-weighted exact PAM ``K``-medoids (in RMSD, TFD torsion, or 3D ROCS ``ComboT``
space) improves tiny reference banks (``K = 1, 2, 4``) on **Platinum Diverse 2017** PDB
crystal structures.

Every method is evaluated simultaneously on three complementary bioactive recovery metrics
with zero coordinate leakage (reconstructed strictly from canonical isomeric SMILES):
1. **TFD (Torsion Fingerprint Deviation; Schulz-Gasch et al. 2012):** size-independent
   torsional basin deviation on ``[0, 1]`` (lower is better; ``<= 0.10`` = same sub-basin,
   ``<= 0.20`` = same macro-basin).
2. **Heavy-atom RMSD (``GetBestRMS``, A):** symmetry-aware coordinate error (lower is better).
3. **3D ROCS ``ComboT_fdef`` (``rdShapeAlign``, ``[0, 2]``):** exact thesis shape+pharmacophore
   recovery against the experimental crystal ligand (higher is better).

Usage::

    python -m _david.code.micro_studies.conformer.conforge_experimental_tfd_study --limit 20
    python -m _david.code.micro_studies.conformer.conforge_experimental_tfd_study --limit 500
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, TorsionFingerprints, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina
from scipy.stats import wilcoxon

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
from _david.code.rl.scorers.conformers import pubchem3d_rmsd_cutoff, stereo_smiles
from _david.code.rl.scorers.rocs import (
    _prepare_query_mol_fixed,
    _prepare_ref_mol_no_norm,
    pair_scores,
)
from drugex.training.scorers.parallel import pool_context

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "platinum_experimental_tfd_rocs"
)

CONFORGE_METHODS: tuple[str, ...] = (
    "CF_Def_1.0xRP",
    "CF_Def_SmartE5",
    "CF_Best_1.0xRP",
    "CF_Best_1.5xRP",
    "CF_Best_2.0xRP",
    "CF_Best_Fix_0.5",
    "CF_Best_Fix_1.0",
    "CF_Best_Fix_1.25",
    "CF_Best_Fix_1.5",
    "CF_Best_SmartE5",
    "CF_Best_SmartE5_Rgyr",
    "CF_Boltz_kT1_RMSD",
    "CF_Boltz_KMed_RMSD",
    "CF_Boltz_kT3_RMSD",
    "CF_Boltz_KMed_TFD",
    "CF_Boltz_KMed_ROCS",
)
ETKDG_METHODS: tuple[str, ...] = (
    "ETKDG_Butina_1.0xRP",
    "ETKDG_SP_1.0xRP",
    "ETKDG_SP_1.5xRP",
    "ETKDG_SP_KMed_RMSD",
    "ETKDG_SP_KMed_TFD",
)
LOCKED_CONFORGE_METHODS: tuple[str, ...] = (
    "CF_Def_1.0xRP",
    "CF_Best_1.0xRP",
)
LOCKED_ETKDG_METHODS: tuple[str, ...] = (
    "ETKDG_Butina_1.0xRP",
    "ETKDG_SP_1.0xRP",
)
BUDGETS: tuple[int, ...] = (1, 2, 4)
FLEX_BINS: tuple[tuple[str, int, int], ...] = (
    ("rigid_0_2", 0, 2),
    ("intermediate_3_6", 3, 6),
    ("flexible_7plus", 7, 99),
)

_W_CG_DEF: Any = None
_W_CG_BEST: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None


@dataclass(frozen=True)
class ExpStudyConfig:
    """Immutable configuration for the experimental TFD / RMSD / ROCS reference study."""

    sdf_path: Path = DEFAULT_SDF
    out_dir: Path = DEFAULT_OUT_DIR
    limit: int = 500
    sample_seed: int = 42
    m_pool_etkdg: int = 50
    etkdg_timeout_s: int = 60
    conforge_timeout_ms: int = 15_000
    boltz_kt_kcal: float = 2.0
    max_mat_confs: int = 60
    max_rocs_confs: int = 20
    skip_etkdg: bool = False
    locked_only: bool = False
    n_jobs: int = -1


def _init_worker(cfg: ExpStudyConfig) -> None:
    """Initialize persistent Default and Systematic-Best CDPKit generators per worker."""
    global _W_CG_DEF, _W_CG_BEST, _W_CChem, _W_CBase, _W_ConfGen
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase = CBase
    _W_CChem = CChem
    _W_ConfGen = ConfGen

    cg_def = ConfGen.ConformerGenerator()
    sd = cg_def.settings
    sd.energyWindow = 20.0
    sd.maxNumOutputConformers = 100
    sd.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    sd.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    sd.strictForceFieldParam = False
    sd.fragmentBuildSettings.strictForceFieldParam = False
    sd.timeout = int(cfg.conforge_timeout_ms)
    _W_CG_DEF = cg_def

    cg_best = ConfGen.ConformerGenerator()
    sb = cg_best.settings
    sb.sampleAngleTolRanges = True
    sb.minRMSD = 0.3
    sb.energyWindow = 15.0
    sb.maxNumOutputConformers = 200
    sb.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    sb.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    sb.strictForceFieldParam = False
    sb.fragmentBuildSettings.strictForceFieldParam = False
    sb.timeout = int(cfg.conforge_timeout_ms)
    _W_CG_BEST = cg_best


def _run_conforge(
    cg: Any,
    smi: str,
    expected_stereo: str,
    *,
    min_rmsd: float | None = None,
) -> tuple[list[Chem.Mol], list[float], int, float]:
    """Generate stereo-verified CONFORGE conformers into RDKit ``Chem.Mol`` objects."""
    t0 = time.perf_counter()
    cmol = _W_CChem.BasicMolecule()
    if not _W_CChem.parseSMILES(smi, cmol):
        return [], [], -1, time.perf_counter() - t0
    _W_ConfGen.prepareForConformerGeneration(cmol)
    if min_rmsd is not None:
        cg.settings.minRMSD = float(min_rmsd)
    status = int(cg.generate(cmol))
    n_gen = int(cg.getNumConformers())
    mols: list[Chem.Mol] = []
    energies: list[float] = []
    if n_gen > 0:
        raw_e = [float(cg.getConformer(i).getEnergy()) for i in range(n_gen)]
        cg.setConformers(cmol)
        oss = _W_CBase.StringIOStream()
        writer = _W_CChem.SDFMolecularGraphWriter(oss)
        _W_CChem.setMultiConfExportParameter(writer, True)
        _W_CChem.setCoordinatesDimensionParameter(writer, 3)
        writer.write(cmol)
        writer.close()
        suppl = Chem.SDMolSupplier()
        suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        for idx, (rd, e_val) in enumerate(zip(suppl, raw_e)):
            if rd is None:
                continue
            # Check stereochemistry strictly on top-60 (and keep remaining for large pools)
            if idx < 60 and stereo_smiles(rd) != expected_stereo:
                continue
            mols.append(rd)
            energies.append(e_val)
    return mols, energies, status, time.perf_counter() - t0


def _pairwise_tfd_matrix(heavy_stack: Chem.Mol) -> np.ndarray:
    """Compute symmetric ``N x N`` TFD matrix for a multi-conformer heavy-atom molecule."""
    n = heavy_stack.GetNumConformers()
    mat = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return mat
    try:
        dists = list(TorsionFingerprints.GetTFDMatrix(heavy_stack))
    except Exception:
        return mat
    k = 0
    for i in range(1, n):
        for j in range(i):
            d = float(dists[k]) if math.isfinite(float(dists[k])) else 0.0
            mat[i, j] = d
            mat[j, i] = d
            k += 1
    return mat


def _heavy_rgyr(mol: Chem.Mol) -> float:
    """Heavy-atom unweighted radius of gyration (A)."""
    nh = Chem.RemoveHs(mol)
    pts = np.asarray(nh.GetConformer(0).GetPositions(), dtype=np.float64)
    if len(pts) == 0:
        return 0.0
    centered = pts - pts.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def _greedy_radius_order(
    rmsd_mat: np.ndarray,
    order: Sequence[int],
    radius: float,
    k_max: int,
) -> list[int]:
    """Greedy ascending-order selection keeping poses with heavy-atom RMSD >= ``radius``."""
    chosen: list[int] = []
    for idx in order:
        if all(float(rmsd_mat[idx, prev]) >= radius for prev in chosen):
            chosen.append(int(idx))
            if len(chosen) >= k_max:
                break
    return chosen


def _smart_e5_order(
    rmsd_mat: np.ndarray,
    energies: Sequence[float],
    k_max: int,
    *,
    window_kcal: float = 5.0,
) -> list[int]:
    """Lock ``#1 = E_min``, then MaxMin RMSD inside ``dE <= window_kcal`` (fallback full pool)."""
    n = len(energies)
    if n == 0:
        return []
    e_min = min(energies)
    win = [i for i in range(n) if energies[i] - e_min <= window_kcal] or [0]
    chosen = _select_maxmin_order(rmsd_mat, win, k_max)
    if len(chosen) < min(k_max, n):
        rem = [i for i in range(n) if i not in chosen]
        while rem and len(chosen) < min(k_max, n):
            nxt = max(rem, key=lambda r: (min(float(rmsd_mat[r, c]) for c in chosen), -r))
            chosen.append(nxt)
            rem.remove(nxt)
    return chosen


def _smart_e5_rgyr_order(
    rmsd_mat: np.ndarray,
    energies: Sequence[float],
    rgyrs: Sequence[float],
    min_sep: float,
    k_max: int,
) -> list[int]:
    """Lock ``#1 = E_min``, ``#2 = max R_gyr`` inside ``dE <= 5``, then MaxMin inside ``dE <= 5``."""
    n = len(energies)
    if n == 0:
        return []
    e_min = min(energies)
    win = [i for i in range(n) if energies[i] - e_min <= 5.0] or [0]
    chosen = [win[0]]
    if len(chosen) < min(k_max, n):
        ext_cands = [i for i in win[1:] if float(rmsd_mat[i, chosen[0]]) >= min_sep]
        if not ext_cands:
            ext_cands = win[1:]
        if ext_cands:
            best_ext = max(ext_cands, key=lambda i: (rgyrs[i], -i))
            chosen.append(best_ext)
    # Fill remaining slots by MaxMin inside win, then full pool
    for pool in (win, list(range(n))):
        rem = [i for i in pool if i not in chosen]
        while rem and len(chosen) < min(k_max, n):
            nxt = max(rem, key=lambda r: (min(float(rmsd_mat[r, c]) for c in chosen), -r))
            chosen.append(nxt)
            rem.remove(nxt)
    return chosen


def _boltzmann_weights(energies: Sequence[float], kt_kcal: float) -> np.ndarray:
    """Normalized Boltzmann weights ``w_i ~ exp(-dE_i / kT)``."""
    e = np.asarray(energies, dtype=np.float64)
    de = np.maximum(0.0, e - float(np.min(e)))
    w = np.exp(-de / max(kt_kcal, 1e-6))
    s = float(np.sum(w))
    return w / s if s > 0.0 else np.full(len(e), 1.0 / max(len(e), 1), dtype=np.float64)


def _weighted_pam_kmedoids(dist_mat: np.ndarray, weights: np.ndarray, k: int) -> list[int]:
    """Exact/near-exact weighted PAM ``K``-medoids minimizing ``sum_i w_i min_{c in S} D[i, c]``."""
    n = dist_mat.shape[0]
    if n == 0:
        return []
    k_eff = min(k, n)
    if k_eff == n:
        return list(range(n))
    if k_eff == 1:
        costs = dist_mat @ weights
        return [int(np.argmin(costs))]
    if k_eff == 2 and n <= 80:
        # Exact global optimum over all C(n, 2) pairs
        best_cost = float("inf")
        best_pair = [0, 1]
        for i in range(n - 1):
            di = dist_mat[:, i]
            for j in range(i + 1, n):
                cost = float(np.dot(weights, np.minimum(di, dist_mat[:, j])))
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_pair = [i, j]
        return best_pair

    # Greedy submodular BUILD
    first = int(np.argmin(dist_mat @ weights))
    medoids = [first]
    cur_min = dist_mat[:, first].copy()
    while len(medoids) < k_eff:
        best_c = -1
        best_cost = float("inf")
        for c in range(n):
            if c in medoids:
                continue
            cost = float(np.dot(weights, np.minimum(cur_min, dist_mat[:, c])))
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_c = c
        if best_c < 0:
            break
        medoids.append(best_c)
        cur_min = np.minimum(cur_min, dist_mat[:, best_c])

    # 1-swap PAM refinement until convergence
    cur_cost = float(np.dot(weights, cur_min))
    for _ in range(15):
        improved = False
        for slot in range(len(medoids)):
            others = [m for idx_m, m in enumerate(medoids) if idx_m != slot]
            other_min = np.min(dist_mat[:, others], axis=1)
            best_c = medoids[slot]
            for c in range(n):
                if c in medoids:
                    continue
                cand_cost = float(np.dot(weights, np.minimum(other_min, dist_mat[:, c])))
                if cand_cost < cur_cost - 1e-12:
                    cur_cost = cand_cost
                    best_c = c
                    improved = True
            medoids[slot] = best_c
        if not improved:
            break
    return medoids


def _build_rocs_distance_matrix(mols: Sequence[Chem.Mol]) -> np.ndarray:
    """Pairwise ``2.0 - ComboT_fdef(i, j)`` matrix using exact thesis ``rdShapeAlign``."""
    n = len(mols)
    mat = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return mat
    p_refs = [_prepare_ref_mol_no_norm(m, True, False, "fdef") for m in mols]
    p_qs = [_prepare_query_mol_fixed(m, True, False, "fdef", False) for m in mols]
    for i in range(1, n):
        for j in range(i):
            st, ct, _, _ = pair_scores(
                mols[i],
                mols[j],
                opt_param=0.5,
                use_colors=True,
                color_ff="fdef",
                _prepared_query=p_qs[i],
                _prepared_ref=p_refs[j],
            )
            dist = max(0.0, 2.0 - (st + ct))
            mat[i, j] = dist
            mat[j, i] = dist
    return mat


def _eval_bank_metrics(
    mols: Sequence[Chem.Mol],
    crys_nh: Chem.Mol,
    crys_rocs_ref: list[tuple[Any, float, float]],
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
            cache_rms[key] = float(
                rdMolAlign.GetBestRMS(Chem.Mol(m_nh), crys_nh, maxMatches=MAX_RMS_MATCHES)
            )
            try:
                tfd_v = float(TorsionFingerprints.GetTFDBetweenMolecules(crys_nh, m_nh))
                cache_tfd[key] = tfd_v if math.isfinite(tfd_v) else float("nan")
            except Exception:
                cache_tfd[key] = float("nan")
            pq = _prepare_query_mol_fixed(m, True, False, "fdef", False)
            st, ct, _, _ = pair_scores(
                m,
                crys_nh,
                opt_param=0.5,
                use_colors=True,
                color_ff="fdef",
                _prepared_query=pq,
                _prepared_ref=crys_rocs_ref,
            )
            cache_rocs[key] = float(st + ct)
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


def _evaluate_one_molecule(args: tuple[int, str, str, ExpStudyConfig]) -> dict[str, Any]:
    """Run all experimental CONFORGE (+ optional ETKDGv3) selectors on one PDB crystal ligand."""
    idx, name, mol_block, cfg = args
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

    # Map method -> {k: list[Chem.Mol]}
    selected: dict[str, dict[int, list[Chem.Mol]]] = {}

    # ------------------------------------------------------------------
    # 1. CONFORGE Default (minRMSD = RMSD_pred, E <= 20, maxOut = 100)
    # ------------------------------------------------------------------
    def_mols, def_e, def_st, t_def = _run_conforge(
        _W_CG_DEF, smi, expected_stereo, min_rmsd=rmsd_pred
    )
    if def_mols:
        selected["CF_Def_1.0xRP"] = {k: def_mols[:k] for k in BUDGETS}
        if not cfg.locked_only:
            cap_d = min(len(def_mols), cfg.max_mat_confs)
            _, def_rmat = _pairwise_rmsd_condensed(_build_heavy_stack(def_mols[:cap_d]))
            smart_d = _smart_e5_order(def_rmat, def_e[:cap_d], 4)
            selected["CF_Def_SmartE5"] = {k: [def_mols[i] for i in smart_d[:k]] for k in BUDGETS}
    else:
        for m_name in (("CF_Def_1.0xRP",) if cfg.locked_only else ("CF_Def_1.0xRP", "CF_Def_SmartE5")):
            selected[m_name] = {k: [] for k in BUDGETS}

    # ------------------------------------------------------------------
    # 2. CONFORGE Systematic Best (sampleAngleTolRanges=True, 0.3 A, E<=15, maxOut=200)
    # ------------------------------------------------------------------
    best_mols, best_e, best_st, t_best = _run_conforge(_W_CG_BEST, smi, expected_stereo)
    t_rocs_mat = 0.0
    if best_mols:
        cap_b = min(len(best_mols), cfg.max_mat_confs)
        sub_b = best_mols[:cap_b]
        sub_e = best_e[:cap_b]
        h_stack = _build_heavy_stack(sub_b)
        _, b_rmat = _pairwise_rmsd_condensed(h_stack)
        b_order = list(range(cap_b))  # CONFORGE outputs sorted by ascending energy

        if cfg.locked_only:
            idxs = _greedy_radius_order(b_rmat, b_order, 1.0 * rmsd_pred, 4)
            selected["CF_Best_1.0xRP"] = {k: [sub_b[i] for i in idxs[:k]] for k in BUDGETS}
        else:
            b_tfd_mat = _pairwise_tfd_matrix(h_stack)
            # Scaled RMSD_pred & fixed target radii on fine Systematic Best pool
            for m_name, radius in (
                ("CF_Best_1.0xRP", 1.0 * rmsd_pred),
                ("CF_Best_1.5xRP", 1.5 * rmsd_pred),
                ("CF_Best_2.0xRP", 2.0 * rmsd_pred),
                ("CF_Best_Fix_0.5", 0.5),
                ("CF_Best_Fix_1.0", 1.0),
                ("CF_Best_Fix_1.25", 1.25),
                ("CF_Best_Fix_1.5", 1.5),
            ):
                idxs = _greedy_radius_order(b_rmat, b_order, radius, 4)
                selected[m_name] = {k: [sub_b[i] for i in idxs[:k]] for k in BUDGETS}

            smart_b = _smart_e5_order(b_rmat, sub_e, 4)
            selected["CF_Best_SmartE5"] = {k: [sub_b[i] for i in smart_b[:k]] for k in BUDGETS}

            rgyrs = [_heavy_rgyr(m) for m in sub_b]
            smart_rg = _smart_e5_rgyr_order(b_rmat, sub_e, rgyrs, rmsd_pred, 4)
            selected["CF_Best_SmartE5_Rgyr"] = {k: [sub_b[i] for i in smart_rg[:k]] for k in BUDGETS}

            # Cutoff-free Boltzmann-weighted exact PAM K-medoids (RMSD across kT=1/2/3 & TFD)
            w_kt1 = _boltzmann_weights(sub_e, 1.0)
            w_boltz = _boltzmann_weights(sub_e, cfg.boltz_kt_kcal)
            w_kt3 = _boltzmann_weights(sub_e, 3.0)
            selected["CF_Boltz_kT1_RMSD"] = {
                k: [sub_b[i] for i in _weighted_pam_kmedoids(b_rmat, w_kt1, k)] for k in BUDGETS
            }
            selected["CF_Boltz_KMed_RMSD"] = {
                k: [sub_b[i] for i in _weighted_pam_kmedoids(b_rmat, w_boltz, k)] for k in BUDGETS
            }
            selected["CF_Boltz_kT3_RMSD"] = {
                k: [sub_b[i] for i in _weighted_pam_kmedoids(b_rmat, w_kt3, k)] for k in BUDGETS
            }
            selected["CF_Boltz_KMed_TFD"] = {
                k: [sub_b[i] for i in _weighted_pam_kmedoids(b_tfd_mat, w_boltz, k)] for k in BUDGETS
            }

            # Cutoff-free Boltzmann-weighted PAM K-medoids in 3D ROCS ComboT_fdef space
            # Pre-thin duplicates < 0.5 A inside dE <= 10 kcal/mol (up to max_rocs_confs) for speed
            t_rm0 = time.perf_counter()
            e0_b = min(sub_e)
            win10_b = [i for i in range(cap_b) if sub_e[i] - e0_b <= 10.0] or [0]
            rocs_idx = _greedy_radius_order(b_rmat, win10_b, 0.5, cfg.max_rocs_confs)
            if not rocs_idx:
                rocs_idx = [0]
            rocs_mols = [sub_b[i] for i in rocs_idx]
            rocs_w = _boltzmann_weights([sub_e[i] for i in rocs_idx], cfg.boltz_kt_kcal)
            rocs_dmat = _build_rocs_distance_matrix(rocs_mols)
            selected["CF_Boltz_KMed_ROCS"] = {
                k: [rocs_mols[i] for i in _weighted_pam_kmedoids(rocs_dmat, rocs_w, k)]
                for k in BUDGETS
            }
            t_rocs_mat = time.perf_counter() - t_rm0
    else:
        for m_name in (("CF_Best_1.0xRP",) if cfg.locked_only else CONFORGE_METHODS[2:]):
            selected[m_name] = {k: [] for k in BUDGETS}

    # ------------------------------------------------------------------
    # 3. Optional ETKDGv3 anchor comparators (same ligands, TFD + RMSD + ROCS)
    # ------------------------------------------------------------------
    t_etkdg = 0.0
    etkdg_n = 0
    if not cfg.skip_etkdg:
        t_e0 = time.perf_counter()
        emb = Chem.AddHs(Chem.Mol(mol_2d))
        p_unp = AllChem.ETKDGv3()
        p_unp.randomSeed = REFERENCE_EMBED_SEED
        p_unp.numThreads = 1
        p_unp.pruneRmsThresh = -1.0
        p_unp.timeout = int(cfg.etkdg_timeout_s)
        AllChem.EmbedMultipleConfs(emb, numConfs=int(cfg.m_pool_etkdg), params=p_unp)
        if emb.GetNumConformers() == 0:
            p_unp.useRandomCoords = True
            AllChem.EmbedMultipleConfs(emb, numConfs=int(cfg.m_pool_etkdg), params=p_unp)
        etkdg_pool: list[Chem.Mol] = []
        for conf in emb.GetConformers():
            if conf.GetId() < 0:
                continue
            single = Chem.Mol(emb, True)
            single.AddConformer(conf, assignId=True)
            etkdg_pool.append(single)
        t_etkdg = time.perf_counter() - t_e0
        etkdg_n = len(etkdg_pool)

        if etkdg_pool:
            eh_stack = _build_heavy_stack(etkdg_pool)
            e_dists, e_rmat = _pairwise_rmsd_condensed(eh_stack)
            clusters = (
                ((0,),)
                if len(etkdg_pool) == 1
                else Butina.ClusterData(
                    e_dists, len(etkdg_pool), rmsd_pred, isDistData=True, reordering=True
                )
            )
            but_idx = [int(c[0]) for c in clusters[:4]]
            selected["ETKDG_Butina_1.0xRP"] = {
                k: [etkdg_pool[i] for i in but_idx[:k]] for k in BUDGETS
            }

            emb_sp = Chem.Mol(etkdg_pool[0], True)
            for m in etkdg_pool:
                emb_sp.AddConformer(m.GetConformer(0), assignId=True)
            sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
            sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
            # Filter stereo-valid lazily while picking greedy top-4
            valid_sp_order = [
                pos for pos in sp_order if stereo_smiles(etkdg_pool[pos]) == expected_stereo
            ] or sp_order
            sp_10 = _greedy_radius_order(e_rmat, valid_sp_order, 1.0 * rmsd_pred, 4)
            selected["ETKDG_SP_1.0xRP"] = {k: [etkdg_pool[i] for i in sp_10[:k]] for k in BUDGETS}
            if not cfg.locked_only:
                sp_15 = _greedy_radius_order(e_rmat, valid_sp_order, 1.5 * rmsd_pred, 4)
                selected["ETKDG_SP_1.5xRP"] = {k: [etkdg_pool[i] for i in sp_15[:k]] for k in BUDGETS}

                # Cutoff-free RMSD & TFD K-medoids on the lower-half steric-energy ETKDG tier
                low_n = max(4, min(len(valid_sp_order), math.ceil(0.5 * len(valid_sp_order))))
                low_idx = valid_sp_order[:low_n]
                low_mols = [etkdg_pool[i] for i in low_idx]
                low_rmat = e_rmat[np.ix_(low_idx, low_idx)]
                low_tfd_mat = _pairwise_tfd_matrix(_build_heavy_stack(low_mols))
                low_w = np.full(len(low_mols), 1.0 / len(low_mols), dtype=np.float64)
                selected["ETKDG_SP_KMed_RMSD"] = {
                    k: [low_mols[i] for i in _weighted_pam_kmedoids(low_rmat, low_w, k)]
                    for k in BUDGETS
                }
                selected["ETKDG_SP_KMed_TFD"] = {
                    k: [low_mols[i] for i in _weighted_pam_kmedoids(low_tfd_mat, low_w, k)]
                    for k in BUDGETS
                }
        else:
            for m_name in (LOCKED_ETKDG_METHODS if cfg.locked_only else ETKDG_METHODS):
                selected[m_name] = {k: [] for k in BUDGETS}

    # ------------------------------------------------------------------
    # 4. Evaluate RMSD, TFD, and 3D ROCS ComboT_fdef vs. experimental crystal
    # ------------------------------------------------------------------
    cache_rms: dict[int, float] = {}
    cache_tfd: dict[int, float] = {}
    cache_rocs: dict[int, float] = {}

    row: dict[str, Any] = {
        "idx": idx,
        "name": name,
        "ok": True,
        "smiles": smi,
        "nha": nha,
        "rot_bonds": rot_b,
        "flex_bin": flex_bin,
        "rmsd_pred": rmsd_pred,
        "cf_def_n": len(def_mols),
        "cf_best_n": len(best_mols),
        "cf_def_status": def_st,
        "cf_best_status": best_st,
        "etkdg_n": etkdg_n,
        "t_cf_def_s": round(t_def, 4),
        "t_cf_best_s": round(t_best, 4),
        "t_rocs_mat_s": round(t_rocs_mat, 4),
        "t_etkdg_s": round(t_etkdg, 4),
    }
    for m_name, by_k in selected.items():
        for k in BUDGETS:
            mols_k = by_k[k]
            rms_v, tfd_v, rocs_v = _eval_bank_metrics(
                mols_k, crys_nh, crys_rocs_ref, cache_rms, cache_tfd, cache_rocs
            )
            row[f"{m_name}_k{k}_rmsd"] = rms_v
            row[f"{m_name}_k{k}_tfd"] = tfd_v
            row[f"{m_name}_k{k}_rocs"] = rocs_v
            row[f"{m_name}_k{k}_keff"] = len(mols_k)
    return row


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    both = np.isfinite(a) & np.isfinite(b)
    diff = a[both] - b[both]
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 10:
        return float("nan")
    return float(wilcoxon(nz).pvalue)


def _summarize_slice(
    df: pd.DataFrame, methods: Sequence[str], slice_label: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in BUDGETS:
        ref_tfd = df[f"CF_Def_1.0xRP_k{k}_tfd"].to_numpy(dtype=float)
        ref_rms = df[f"CF_Def_1.0xRP_k{k}_rmsd"].to_numpy(dtype=float)
        ref_rocs = df[f"CF_Def_1.0xRP_k{k}_rocs"].to_numpy(dtype=float)
        for m in methods:
            tfd = df[f"{m}_k{k}_tfd"].to_numpy(dtype=float)
            rms = df[f"{m}_k{k}_rmsd"].to_numpy(dtype=float)
            rocs = df[f"{m}_k{k}_rocs"].to_numpy(dtype=float)
            keff = df[f"{m}_k{k}_keff"].to_numpy(dtype=float)
            vt = tfd[np.isfinite(tfd)]
            vr = rms[np.isfinite(rms)]
            vc = rocs[np.isfinite(rocs)]
            rows.append(
                {
                    "slice": slice_label,
                    "k": k,
                    "method": m,
                    "n_valid": int(len(vr)),
                    "mean_k_eff": round(float(np.mean(keff)), 2),
                    "med_tfd": round(float(np.median(vt)), 4) if len(vt) else float("nan"),
                    "mean_tfd": round(float(np.mean(vt)), 4) if len(vt) else float("nan"),
                    "tfd_le_0_10": round(100.0 * float(np.mean(vt <= 0.10)), 2) if len(vt) else 0.0,
                    "tfd_le_0_20": round(100.0 * float(np.mean(vt <= 0.20)), 2) if len(vt) else 0.0,
                    "med_rmsd": round(float(np.median(vr)), 3) if len(vr) else float("nan"),
                    "p90_rmsd": round(float(np.percentile(vr, 90)), 3) if len(vr) else float("nan"),
                    "rms_le_0_5": round(100.0 * float(np.mean(vr <= 0.5)), 2) if len(vr) else 0.0,
                    "rms_le_1_0": round(100.0 * float(np.mean(vr <= 1.0)), 2) if len(vr) else 0.0,
                    "med_rocs": round(float(np.median(vc)), 3) if len(vc) else float("nan"),
                    "rocs_ge_1_4": round(100.0 * float(np.mean(vc >= 1.4)), 2) if len(vc) else 0.0,
                    "p_tfd_vs_def": (
                        _paired_wilcoxon_p(tfd, ref_tfd) if m != "CF_Def_1.0xRP" else float("nan")
                    ),
                    "p_rms_vs_def": (
                        _paired_wilcoxon_p(rms, ref_rms) if m != "CF_Def_1.0xRP" else float("nan")
                    ),
                    "p_rocs_vs_def": (
                        _paired_wilcoxon_p(rocs, ref_rocs) if m != "CF_Def_1.0xRP" else float("nan")
                    ),
                }
            )
    return rows


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "—"
    return f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"


def write_report(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_flex: pd.DataFrame,
    cfg: ExpStudyConfig,
    wall_s: float,
    out_md: Path,
) -> None:
    """Write human-readable pedagogical Markdown report."""
    n_tot = len(df)
    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Experimental Reference-Selection Study: TFD, Heavy-Atom RMSD, and 3D ROCS ComboT (Platinum Diverse 2017, N = {n_tot:,})",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **Wall time:** `{wall_s / 60:.2f} min` · **Boltzmann `kT`:** `{cfg.boltz_kt_kcal:.1f} kcal/mol`",
        "- **Metrics:** Every method is evaluated against the experimental PDB crystal pose on **(1) TFD** (Torsion Fingerprint Deviation, Schulz-Gasch et al. 2012, `[0, 1]`, lower is better), **(2) heavy-atom RMSD** (`GetBestRMS`, `Å`, lower is better), and **(3) 3D ROCS `ComboT_fdef`** (`rdShapeAlign`, `[0, 2]`, higher is better).",
        f"- **Mean generation CPU / mol:** `CONFORGE Default` `{df['t_cf_def_s'].mean():.2f} s`, `CONFORGE Systematic Best` `{df['t_cf_best_s'].mean():.2f} s`, `ROCS pairwise matrix` `{df['t_rocs_mat_s'].mean():.2f} s`"
        + ("" if cfg.skip_etkdg else f", `ETKDGv3 (M={cfg.m_pool_etkdg})` `{df['t_etkdg_s'].mean():.2f} s`")
        + ".",
        "",
        "## 1. Overall Results Across `K = 1`, `K = 2`, and `K = 4` (Sorted by Median TFD)",
        "",
    ]

    for k in BUDGETS:
        sub = overall[overall["k"] == k].sort_values(by=["med_tfd", "med_rmsd"])
        lines.extend(
            [
                f"### Reference Bank Size `K = {k}`",
                "",
                "| Method | `K̄` | **Med TFD** | `TFD ≤ 0.10` | `TFD ≤ 0.20` | `p` (TFD vs Def) | **Med RMSD** | `RMSD ≤ 1.0 Å` | **Med ComboT** | `ComboT ≥ 1.4` | `p` (ROCS vs Def) |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['method']}` | `{r['mean_k_eff']:.2f}` | **`{r['med_tfd']:.4f}`** | "
                f"`{r['tfd_le_0_10']:.1f}%` | `{r['tfd_le_0_20']:.1f}%` | `{_fmt_p(float(r['p_tfd_vs_def']))}` | "
                f"**`{r['med_rmsd']:.3f} Å`** | `{r['rms_le_1_0']:.1f}%` | "
                f"**`{r['med_rocs']:.3f}`** | `{r['rocs_ge_1_4']:.1f}%` | `{_fmt_p(float(r['p_rocs_vs_def']))}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Flexibility Breakdown at `K = 4` (Top Methods per Tier)",
            "",
            "| Tier | Method | `K̄` | Med TFD | `TFD ≤ 0.10` | Med RMSD | `RMSD ≤ 1.0 Å` | Med ComboT |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tier, _, _ in FLEX_BINS:
        sub = by_flex[(by_flex["slice"] == tier) & (by_flex["k"] == 4)].sort_values(
            by=["med_tfd", "med_rmsd"]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{tier}` | `{r['method']}` | `{r['mean_k_eff']:.2f}` | `{r['med_tfd']:.4f}` | "
                f"`{r['tfd_le_0_10']:.1f}%` | `{r['med_rmsd']:.3f} Å` | `{r['rms_le_1_0']:.1f}%` | `{r['med_rocs']:.3f}` |"
            )
    lines.append("")
    atomic_write_text(out_md, "\n".join(lines))


def run_study(cfg: ExpStudyConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the experimental TFD / RMSD / ROCS benchmark and persist all outputs."""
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

    cf_m = LOCKED_CONFORGE_METHODS if cfg.locked_only else CONFORGE_METHODS
    etk_m = LOCKED_ETKDG_METHODS if cfg.locked_only else ETKDG_METHODS
    methods = cf_m if cfg.skip_etkdg else (cf_m + etk_m)
    workers = resolve_workers(cfg.n_jobs)
    logger.info(
        f"Launching experimental TFD/RMSD/ROCS study on N={len(raw_items)} Platinum Diverse "
        f"ligands ({workers} workers, {len(methods)} methods, skip_etkdg={cfg.skip_etkdg})"
    )
    tasks = [(idx, name, mb, cfg) for idx, name, mb in raw_items]

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.out_dir / "per_molecule_results.tsv"

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=pool_context(),
            initializer=_init_worker,
            initargs=(cfg,),
        ) as pool:
            for done, rec in enumerate(pool.map(_evaluate_one_molecule, tasks, chunksize=2), 1):
                results.append(rec)
                if done % 50 == 0 or done == len(tasks):
                    el = time.perf_counter() - t_start
                    eta = (len(tasks) - done) / max(done / max(el, 1e-6), 1e-6)
                    logger.info(
                        f"Progress: {done}/{len(tasks)} ({100.0 * done / len(tasks):.1f}%) | "
                        f"elapsed {el:.1f}s | ETA {eta / 60:.1f} min"
                    )
                    pd.DataFrame([r for r in results if r.get("ok")]).to_csv(
                        ckpt_path, sep="\t", index=False
                    )
    else:
        _init_worker(cfg)
        for task in tasks:
            results.append(_evaluate_one_molecule(task))

    wall_s = time.perf_counter() - t_start
    df = pd.DataFrame([r for r in results if r.get("ok")])
    overall_rows = _summarize_slice(df, methods, "all")
    flex_rows: list[dict[str, Any]] = []
    for tier, _, _ in FLEX_BINS:
        sub_df = df[df["flex_bin"] == tier]
        if len(sub_df):
            flex_rows.extend(_summarize_slice(sub_df, methods, tier))

    overall_df = pd.DataFrame(overall_rows)
    flex_df = pd.DataFrame(flex_rows)

    df.to_csv(ckpt_path, sep="\t", index=False)
    overall_df.to_csv(cfg.out_dir / "summary_overall.tsv", sep="\t", index=False)
    flex_df.to_csv(cfg.out_dir / "summary_by_flexibility.tsv", sep="\t", index=False)
    atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "n_molecules": len(df),
                "wall_s": round(wall_s, 2),
                "workers": workers,
                "methods": list(methods),
                "overall": overall_rows,
                "by_flexibility": flex_rows,
            },
            indent=2,
        )
        + "\n",
    )
    write_report(df, overall_df, flex_df, cfg, wall_s, cfg.out_dir / "REPORT.md")
    logger.info(f"Completed N={len(df)} in {wall_s:.1f}s -> {cfg.out_dir / 'REPORT.md'}")
    return df, overall_df, flex_df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the experimental TFD / RMSD / ROCS benchmark."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--m-pool", type=int, default=50)
    parser.add_argument("--boltz-kt", type=float, default=2.0)
    parser.add_argument("--skip-etkdg", action="store_true")
    parser.add_argument(
        "--locked-only",
        action="store_true",
        help="Evaluate only the 4 locked thesis contenders (CF_Def_1.0xRP, CF_Best_1.0xRP, ETKDG_Butina_1.0xRP, ETKDG_SP_1.0xRP).",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)

    cfg = ExpStudyConfig(
        sdf_path=args.sdf,
        out_dir=args.out_dir,
        limit=args.limit,
        m_pool_etkdg=args.m_pool,
        boltz_kt_kcal=args.boltz_kt,
        skip_etkdg=args.skip_etkdg,
        locked_only=args.locked_only,
        n_jobs=args.n_jobs,
    )
    _, overall_df, _ = run_study(cfg)
    for k in BUDGETS:
        print(f"\n=== K = {k} (sorted by Med TFD) ===")
        sub = overall_df[overall_df["k"] == k].sort_values(by=["med_tfd", "med_rmsd"])[
            ["method", "mean_k_eff", "med_tfd", "tfd_le_0_10", "med_rmsd", "rms_le_1_0", "med_rocs", "rocs_ge_1_4"]
        ]
        print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
