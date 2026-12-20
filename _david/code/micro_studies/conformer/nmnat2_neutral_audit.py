"""Neutral NMNAT2 conformer-engine validation: ETKDGv3 vs MMFF94s (D=78.4) vs CONFORGE.

Evaluates three independent lines of evidence before deciding whether to return DrugEx RL
from MMFF94s minimization back to pure ETKDGv3:

1. **Held-out human NMNAT2 enrichment** (``n = 103`` non-EGCG wet-lab tested compounds:
   40 actives, 22 potent <= 500 nM, 63 inactives) across:
   - ``etkdg_pure``: pure ETKDGv3 (greedy RMSD > 0.5 A bank, zero MMFF touched)
   - ``etkdg_ruleb``: live ``minimize=False`` (ETKDGv3 poses, Rule-B single-point EGCG bank)
   - ``mmff94s``: live ``minimize=True`` (ETKDGv3 + MMFF94s D=78.4, m=1)
   - ``conforge``: neutral third engine (CDPKit CONFORGE ``MMFF94S_RTOR_NO_ESTAT``)
   - two cross-bank hybrids (``etkdg_vs_mmff_bank``, ``mmff_vs_etkdg_bank``)
   - 2D ``ecfp4_2d`` baseline.
2. **Symmetric 3-ruler cross-evaluation** of 4 matched ``RAW (minimize=False)`` vs
   ``OPT (minimize=True)`` RL run pairs (``80`` Gate-0 clean leads from ``collapse_scan.json``)
   scored identically under ``etkdg_pure``, ``etkdg_ruleb``, ``mmff94s``, and neutral ``conforge``.
3. **Physical geometry, steric-clash, and Jain (2023) strain audit**:
   - Force-field-free non-bonded steric clashes (graph distance >= 4; <0.70 and <0.78 sum R_vdW)
   - Local MMFF94s relaxation of winning ETKDGv3 poses (RMSD, ΔE_relax, ROCS drop)
   - Same-isomer global conformational strain vs Jain (2023) ``UB95(N)``
   - Aromatic ring out-of-plane puckering (Å), Wahl (2019) *N*-aryl amide twist (°),
     heavy-atom ``R_gyr`` (Å), and catechol intramolecular H-bond rate across engines.

Usage::

    PYTHONPATH="/home/kolar/.cache/uv/archive-v0/HVVXMajGfUev4VD8:." \\
        python -u -m _david.code.micro_studies.conformer.nmnat2_neutral_audit
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdShapeAlign
from scipy.stats import mannwhitneyu, rankdata, spearmanr

from _david.code.micro_studies.conformer.cross_study import _cross_isomers, _embed_ids
from _david.code.micro_studies.conformer.protocol_ablation import (
    ARM_SPECS,
    _conforge_generate_isomers,
    _measure_geometry,
    _prepare_ref_shapes,
    _rdkit_mmff_field,
    select_rule_b_bank,
)
from _david.code.micro_studies.conformer.study import CANDIDATE_OFFSET, SEEDS
from _david.code.rl.config import EGCG, PROJECT_ROOT
from _david.code.rl.scorers.conformers import stereo_smiles as _stereo_key
from drugex.training.scorers.rocs_rdkit import (
    _AXIS_SIGN_FLIPS,
    _annotate_color_features,
    _canonicalize_conformer_inplace,
    _flip_conformer,
)

# Suppress noisy RDKit conformer/MMFF warnings during batch runs.
RDLogger.DisableLog("rdApp.*")

# Pinned RL production parameters
COLOR_FF = "fdef"
OPT_PARAM = 0.5
REF_ATTEMPTS = 200
REF_K = 4
REF_RMSD = 0.5
CAND_C = 20
MAX_ISOMERS = 4
PRUNE_RMS = 0.5
MAX_ITERS = 500
TIMEOUT_S = 30
STRAIN_POOL_C = 50
REF_SEED = SEEDS[0]
CAND_SEED = SEEDS[0] + CANDIDATE_OFFSET

NMNAT2_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
COLLAPSE_SCAN_JSON = PROJECT_ROOT / "_david" / "results" / "run_audit" / "collapse_scan.json"
OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "20261218_nmnat2_neutral_audit"

MATCHED_RL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("PRCD_e10", "20261111_0444_p_m0e10r4c20q1", "20261204_1909_p_m1e10r4c20q1_s46"),
    ("PRTD_mean_e10", "20261214_0055_prtd_mean_m0_e10_r2", "20261214_0058_prtd_mean_m1_e10_r2"),
    ("PRTD_min_e10", "20261208_0138_prtd_min_m0_e10", "20261204_1920_t_m1e10r4c20q1_s43"),
    ("PRCD_e05", "20261111_0449_p_m0e05r4c20q1", "20261111_0441_p_m1e05r4c20q1"),
)

MMFF_SPEC = ARM_SPECS["current"]
CONFORGE_SPEC = ARM_SPECS["conforge_noestat"]
_PTABLE = Chem.GetPeriodicTable()


# ---------------------------------------------------------------------------
# Physical geometry, steric clash, and Jain (2023) strain helpers
# ---------------------------------------------------------------------------


def jain_ub95(n_heavy: int) -> float:
    """Jain (2023) size-scaled 95th-percentile bound conformational strain upper bound (kcal/mol)."""
    if n_heavy <= 5:
        return 0.0
    d = float(n_heavy - 5)
    return 0.0030 * d * d + 0.1645 * d


def measure_steric_clashes(mol: Chem.Mol | None) -> dict[str, float]:
    """Force-field-free steric clash metrics over all non-bonded pairs >= 4 bonds apart."""
    if mol is None or mol.GetNumConformers() == 0:
        return {
            "severe_clashes_070": float("nan"),
            "mild_clashes_078": float("nan"),
            "heavy_severe_070": float("nan"),
            "min_vdw_ratio": float("nan"),
            "heavy_min_vdw_ratio": float("nan"),
        }
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float64)
    n = mol.GetNumAtoms()
    dmat = Chem.GetDistanceMatrix(mol)
    z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)], dtype=np.int32)
    rvdw = np.array([_PTABLE.GetRvdw(int(zi)) for zi in z], dtype=np.float64)

    # Upper triangle of pairs separated by >= 4 bonds (1-5+ non-bonded interactions)
    ii, jj = np.where(np.triu(dmat >= 4.0, k=1))
    if len(ii) == 0:
        return {
            "severe_clashes_070": 0.0,
            "mild_clashes_078": 0.0,
            "heavy_severe_070": 0.0,
            "min_vdw_ratio": float("nan"),
            "heavy_min_vdw_ratio": float("nan"),
        }

    dists = np.linalg.norm(pos[ii] - pos[jj], axis=1)
    vdw_sum = rvdw[ii] + rvdw[jj]
    ratios = dists / vdw_sum

    heavy_mask = (z[ii] > 1) & (z[jj] > 1)
    heavy_ratios = ratios[heavy_mask]

    return {
        "severe_clashes_070": float(np.sum(ratios < 0.70)),
        "mild_clashes_078": float(np.sum(ratios < 0.78)),
        "heavy_severe_070": float(np.sum(heavy_ratios < 0.70)) if len(heavy_ratios) else 0.0,
        "min_vdw_ratio": round(float(np.min(ratios)), 4),
        "heavy_min_vdw_ratio": round(float(np.min(heavy_ratios)), 4) if len(heavy_ratios) else float("nan"),
    }


def measure_aromatic_planarity(mol: Chem.Mol | None) -> tuple[float, float]:
    """Return ``(max_oop_A, mean_rms_oop_A)`` across all aromatic rings via SVD plane fit."""
    if mol is None or mol.GetNumConformers() == 0:
        return float("nan"), float("nan")
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float64)
    ri = mol.GetRingInfo()
    max_oops: list[float] = []
    rms_oops: list[float] = []
    for ring in ri.AtomRings():
        if len(ring) < 4:
            continue
        if not all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            continue
        pts = pos[list(ring)]
        centered = pts - pts.mean(axis=0)
        # Normal vector is the right singular vector for the smallest singular value
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
        perp = np.abs(centered @ normal)
        max_oops.append(float(np.max(perp)))
        rms_oops.append(float(np.sqrt(np.mean(perp * perp))))
    if not max_oops:
        return float("nan"), float("nan")
    return round(float(max(max_oops)), 5), round(float(np.mean(rms_oops)), 5)


def mmff_single_point(mol: Chem.Mol) -> float:
    """MMFF94s (D=78.4, m=1) single-point energy in kcal/mol, or ``inf``."""
    field = _rdkit_mmff_field(mol, MMFF_SPEC)
    if field is None:
        return math.inf
    try:
        energy = float(field.CalcEnergy())
    except RuntimeError:
        return math.inf
    return energy if math.isfinite(energy) else math.inf


def mmff_relax_copy(mol: Chem.Mol, max_iters: int = MAX_ITERS) -> tuple[Chem.Mol | None, float]:
    """Minimize a copy of ``mol`` with MMFF94s (D=78.4, m=1); return ``(mol, energy)``."""
    copy = Chem.Mol(mol)
    field = _rdkit_mmff_field(copy, MMFF_SPEC)
    if field is None:
        return None, math.inf
    try:
        field.Minimize(maxIts=max_iters)
        energy = float(field.CalcEnergy())
    except RuntimeError:
        return None, math.inf
    if not math.isfinite(energy):
        return None, math.inf
    copy.SetDoubleProp("Energy", energy)
    return copy, energy


def same_isomer_global_min(mol_template: Chem.Mol, *, seed: int) -> float:
    """Estimate global MMFF94s (D=78.4) minimum energy for ``mol_template``'s exact stereoisomer."""
    iso = Chem.Mol(mol_template)
    iso.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.pruneRmsThresh = PRUNE_RMS
    params.timeout = TIMEOUT_S

    ids, _ = _embed_ids(iso, STRAIN_POOL_C, params)
    best_e = math.inf
    for cid in ids:
        single = Chem.Mol(iso, confId=int(cid))
        _, e = mmff_relax_copy(single)
        if e < best_e:
            best_e = e
    return best_e


# ---------------------------------------------------------------------------
# Conformer generation & EGCG K=4 reference banks
# ---------------------------------------------------------------------------


def _etkdg_only_isomers(
    isomers: list[Chem.Mol],
    *,
    max_confs: int,
    seed: int,
    strict_stereo: bool = False,
) -> list[Chem.Mol]:
    """Pure ETKDGv3 conformer generation with zero force-field evaluation or minimization."""
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.pruneRmsThresh = PRUNE_RMS
    params.timeout = TIMEOUT_S

    out: list[Chem.Mol] = []
    for iso in isomers:
        working = Chem.Mol(iso)
        expected = _stereo_key(working) if strict_stereo else None
        ids, _ = _embed_ids(working, max_confs, params)
        for cid in ids:
            conf_mol = Chem.Mol(working, confId=int(cid))
            if strict_stereo and _stereo_key(conf_mol) != expected:
                continue
            out.append(conf_mol)
    return out


def _select_greedy_rmsd_bank(mols: list[Chem.Mol], cap: int, rmsd_cutoff: float) -> list[Chem.Mol]:
    """Greedy RMSD > cutoff bank in embedding order (zero force-field energy ranking)."""
    if not mols:
        return []
    probes = [Chem.RemoveHs(Chem.Mol(m)) for m in mols]
    kept = [0]
    for i in range(1, len(mols)):
        if len(kept) >= cap:
            break
        if all(
            float(rdMolAlign.GetBestRMS(Chem.Mol(probes[i]), Chem.Mol(probes[k]))) > rmsd_cutoff
            for k in kept
        ):
            kept.append(i)
    return [Chem.Mol(mols[i]) for i in kept]


def _mmff_relax_pool(mols: list[Chem.Mol], *, strict_stereo: bool = False) -> list[Chem.Mol]:
    """Relax an embedded conformer pool with MMFF94s (D=78.4, m=1)."""
    out: list[Chem.Mol] = []
    for raw in mols:
        expected = _stereo_key(raw) if strict_stereo else None
        rel, e = mmff_relax_copy(raw)
        if rel is None:
            # Unparameterized: keep raw with inf energy (matches live conformers.py)
            if _rdkit_mmff_field(raw, MMFF_SPEC) is None:
                copy = Chem.Mol(raw)
                copy.SetDoubleProp("Energy", math.inf)
                if not strict_stereo or _stereo_key(copy) == expected:
                    out.append(copy)
            continue
        if strict_stereo and _stereo_key(rel) != expected:
            continue
        rel.SetDoubleProp("Energy", e)
        out.append(rel)
    return out


def build_egcg_banks() -> tuple[dict[str, list[Chem.Mol]], dict[str, dict[str, Any]]]:
    """Build the four K=4 EGCG reference banks and compute bank-level physical diagnostics."""
    egcg_isomers = _cross_isomers(EGCG, 1)
    # 1) Pure ETKDGv3 embeddings (200 attempts, stereo-checked)
    raw_pool = _etkdg_only_isomers(egcg_isomers, max_confs=REF_ATTEMPTS, seed=REF_SEED, strict_stereo=True)
    if len(raw_pool) < REF_K:
        raise RuntimeError(f"EGCG ETKDGv3 produced only {len(raw_pool)} stereo-valid conformers")

    bank_etkdg_pure = _select_greedy_rmsd_bank(raw_pool, REF_K, REF_RMSD)

    # 2) Rule-B ETKDGv3 (zero atom movement; ranked by single-point MMFF94s energy)
    sp_pool: list[Chem.Mol] = []
    for m in raw_pool:
        c = Chem.Mol(m)
        c.SetDoubleProp("Energy", mmff_single_point(c))
        sp_pool.append(c)
    bank_etkdg_ruleb = select_rule_b_bank(sp_pool, REF_K, REF_RMSD)

    # 3) Rule-B MMFF94s (D=78.4, m=1 relaxed from the same 200 ETKDGv3 embeddings)
    mmff_pool = _mmff_relax_pool(raw_pool, strict_stereo=True)
    bank_mmff94s = select_rule_b_bank(mmff_pool, REF_K, REF_RMSD)

    # 4) Rule-B CONFORGE (MMFF94S_RTOR_NO_ESTAT, 200 max conformers)
    cf_pool, _, _ = _conforge_generate_isomers(
        egcg_isomers,
        CONFORGE_SPEC,
        max_confs=REF_ATTEMPTS,
        min_rmsd=PRUNE_RMS,
        energy_window=15.0,
        sample_tol=True,
        timeout=TIMEOUT_S,
        strict_stereo=True,
    )
    bank_conforge = select_rule_b_bank(cf_pool, REF_K, REF_RMSD)

    banks = {
        "etkdg_pure": bank_etkdg_pure,
        "etkdg_ruleb": bank_etkdg_ruleb,
        "mmff94s": bank_mmff94s,
        "conforge": bank_conforge,
    }

    diags: dict[str, dict[str, Any]] = {}
    for name, b in banks.items():
        geom = _measure_geometry(b)
        clashes = [measure_steric_clashes(m) for m in b]
        oops = [measure_aromatic_planarity(m) for m in b]
        diags[name] = {
            "n_confs": len(b),
            "rgyr_mean_A": geom["rgyr_mean_A"],
            "rgyr_min_A": geom["rgyr_min_A"],
            "catechol_hbond_frac": geom["catechol_hbond_frac"],
            "severe_clashes_total": int(sum(c["severe_clashes_070"] for c in clashes)),
            "mild_clashes_total": int(sum(c["mild_clashes_078"] for c in clashes)),
            "min_vdw_ratio": round(float(min(c["min_vdw_ratio"] for c in clashes)), 4),
            "arom_oop_max_A": round(float(max(x[0] for x in oops)), 5),
            "arom_oop_rms_A": round(float(np.mean([x[1] for x in oops])), 5),
        }
    return banks, diags


# ---------------------------------------------------------------------------
# Scoring helpers (returns best score AND winning conformer)
# ---------------------------------------------------------------------------


def score_ensemble_against_bank(
    candidates: list[Chem.Mol],
    ref_shapes: list[Any],
) -> tuple[float, float, float, Chem.Mol | None]:
    """Score ``candidates`` against ``ref_shapes`` (``fdef``, ``1:1``); return ``(s, c, combo, win_mol)``."""
    if not candidates or not ref_shapes:
        return 0.0, 0.0, 0.0, None

    opts = rdShapeAlign.ShapeInputOptions()
    best_s, best_c, best_tot = 0.0, 0.0, -1.0
    best_idx = -1

    for idx, raw in enumerate(candidates):
        mol = Chem.Mol(raw)
        if not mol.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
            _annotate_color_features(mol, color_ff=COLOR_FF)
        cid = mol.GetConformer().GetId()
        _canonicalize_conformer_inplace(mol, cid)
        for signs in _AXIS_SIGN_FLIPS:
            fp = _flip_conformer(mol, cid, signs)
            for r_si in ref_shapes:
                # Fresh PrepareConformer per alignment because AlignShapes mutates p_si in-place
                p_si = rdShapeAlign.PrepareConformer(fp, cid, opts)
                try:
                    res = rdShapeAlign.AlignShapes(r_si, p_si, opt_param=OPT_PARAM)
                except (RuntimeError, ValueError):
                    continue
                s, c = float(res[0]), float(res[1])
                if s + c > best_tot:
                    best_s, best_c, best_tot = s, c, s + c
                    best_idx = idx

    if best_tot < 0.0 or best_idx < 0:
        return 0.0, 0.0, 0.0, None
    return best_s, best_c, best_tot, Chem.Mol(candidates[best_idx])


# ---------------------------------------------------------------------------
# Multiprocessing worker state (initialized via spawn initializer)
# ---------------------------------------------------------------------------

_WORKER_SHAPES: dict[str, list[Any]] = {}


def _init_worker(bank_blocks: dict[str, list[str]]) -> None:
    """Reconstruct prepared ``rdShapeAlign`` EGCG banks in each spawned worker."""
    RDLogger.DisableLog("rdApp.*")
    global _WORKER_SHAPES
    _WORKER_SHAPES = {}
    for name, blocks in bank_blocks.items():
        mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in blocks]
        _WORKER_SHAPES[name] = _prepare_ref_shapes(mols, COLOR_FF)


def _eval_nmnat2_mol(task: tuple[int, str, str]) -> dict[str, Any]:
    """Worker: generate conformers + score all 6 3D arms + geometry diagnostics for one NMNAT2 compound."""
    idx, cid, smi = task
    isomers = _cross_isomers(smi, MAX_ISOMERS)

    # 1) Pure ETKDGv3
    t0 = time.perf_counter()
    etkdg_confs = _etkdg_only_isomers(isomers, max_confs=CAND_C, seed=CAND_SEED, strict_stereo=False)
    etkdg_gen_s = time.perf_counter() - t0

    # 2) MMFF94s (timed from scratch including ETKDGv3 embed + MMFF94s relax)
    t1 = time.perf_counter()
    mmff_confs = _mmff_relax_pool(etkdg_confs, strict_stereo=False)
    mmff_gen_s = etkdg_gen_s + (time.perf_counter() - t1)

    # 3) CONFORGE
    t2 = time.perf_counter()
    cf_confs, _, _ = _conforge_generate_isomers(
        isomers,
        CONFORGE_SPEC,
        max_confs=CAND_C,
        min_rmsd=PRUNE_RMS,
        energy_window=15.0,
        sample_tol=True,
        timeout=TIMEOUT_S,
        strict_stereo=False,
    )
    cf_gen_s = time.perf_counter() - t2

    # Score all 6 3D arms
    s_ep, c_ep, t_ep, win_ep = score_ensemble_against_bank(etkdg_confs, _WORKER_SHAPES["etkdg_pure"])
    s_er, c_er, t_er, win_er = score_ensemble_against_bank(etkdg_confs, _WORKER_SHAPES["etkdg_ruleb"])
    s_mm, c_mm, t_mm, win_mm = score_ensemble_against_bank(mmff_confs, _WORKER_SHAPES["mmff94s"])
    s_cf, c_cf, t_cf, win_cf = score_ensemble_against_bank(cf_confs, _WORKER_SHAPES["conforge"])
    _, _, t_e_vs_m, _ = score_ensemble_against_bank(etkdg_confs, _WORKER_SHAPES["mmff94s"])
    _, _, t_m_vs_e, _ = score_ensemble_against_bank(mmff_confs, _WORKER_SHAPES["etkdg_ruleb"])

    # Physical geometry & clash diagnostics on winning poses
    cl_er = measure_steric_clashes(win_er) if win_er is not None else measure_steric_clashes(None)
    cl_mm = measure_steric_clashes(win_mm) if win_mm is not None else measure_steric_clashes(None)
    cl_cf = measure_steric_clashes(win_cf) if win_cf is not None else measure_steric_clashes(None)
    oop_er_max, oop_er_rms = measure_aromatic_planarity(win_er)
    oop_mm_max, oop_mm_rms = measure_aromatic_planarity(win_mm)
    oop_cf_max, oop_cf_rms = measure_aromatic_planarity(win_cf)
    g_er = _measure_geometry(etkdg_confs)
    g_mm = _measure_geometry(mmff_confs)
    g_cf = _measure_geometry(cf_confs)

    return {
        "row_idx": idx,
        "compound_id": cid,
        "canonical_smiles": smi,
        "n_confs_etkdg": len(etkdg_confs),
        "n_confs_mmff94s": len(mmff_confs),
        "n_confs_conforge": len(cf_confs),
        "gen_s_etkdg": round(etkdg_gen_s, 4),
        "gen_s_mmff94s": round(mmff_gen_s, 4),
        "gen_s_conforge": round(cf_gen_s, 4),
        "etkdg_pure_shape": round(s_ep, 5),
        "etkdg_pure_color": round(c_ep, 5),
        "etkdg_pure": round(t_ep, 5),
        "etkdg_ruleb_shape": round(s_er, 5),
        "etkdg_ruleb_color": round(c_er, 5),
        "etkdg_ruleb": round(t_er, 5),
        "mmff94s_shape": round(s_mm, 5),
        "mmff94s_color": round(c_mm, 5),
        "mmff94s": round(t_mm, 5),
        "conforge_shape": round(s_cf, 5),
        "conforge_color": round(c_cf, 5),
        "conforge": round(t_cf, 5),
        "etkdg_vs_mmff_bank": round(t_e_vs_m, 5),
        "mmff_vs_etkdg_bank": round(t_m_vs_e, 5),
        "etkdg_severe_clashes": cl_er["severe_clashes_070"],
        "mmff_severe_clashes": cl_mm["severe_clashes_070"],
        "cf_severe_clashes": cl_cf["severe_clashes_070"],
        "etkdg_min_vdw_ratio": cl_er["min_vdw_ratio"],
        "mmff_min_vdw_ratio": cl_mm["min_vdw_ratio"],
        "cf_min_vdw_ratio": cl_cf["min_vdw_ratio"],
        "etkdg_arom_oop_max_A": oop_er_max,
        "mmff_arom_oop_max_A": oop_mm_max,
        "cf_arom_oop_max_A": oop_cf_max,
        "etkdg_arom_oop_rms_A": oop_er_rms,
        "mmff_arom_oop_rms_A": oop_mm_rms,
        "cf_arom_oop_rms_A": oop_cf_rms,
        "etkdg_amide_twist_deg": g_er["n_aryl_amide_twist_deg"],
        "mmff_amide_twist_deg": g_mm["n_aryl_amide_twist_deg"],
        "cf_amide_twist_deg": g_cf["n_aryl_amide_twist_deg"],
        "etkdg_rgyr_A": g_er["rgyr_mean_A"],
        "mmff_rgyr_A": g_mm["rgyr_mean_A"],
        "cf_rgyr_A": g_cf["rgyr_mean_A"],
        "etkdg_cat_hb": g_er["catechol_hbond_frac"],
        "mmff_cat_hb": g_mm["catechol_hbond_frac"],
        "cf_cat_hb": g_cf["catechol_hbond_frac"],
    }


def _eval_rl_lead(task: tuple[int, str]) -> dict[str, Any]:
    """Worker: symmetric 4-ruler scoring + clash/relaxation/Jain-strain/distortion audit for one RL lead."""
    idx, smi = task
    mol_2d = Chem.MolFromSmiles(smi)
    n_heavy = int(mol_2d.GetNumHeavyAtoms()) if mol_2d is not None else 0
    ub95 = jain_ub95(n_heavy)
    isomers = _cross_isomers(smi, MAX_ISOMERS)

    etkdg_confs = _etkdg_only_isomers(isomers, max_confs=CAND_C, seed=CAND_SEED, strict_stereo=False)
    mmff_confs = _mmff_relax_pool(etkdg_confs, strict_stereo=False)
    cf_confs, _, _ = _conforge_generate_isomers(
        isomers,
        CONFORGE_SPEC,
        max_confs=CAND_C,
        min_rmsd=PRUNE_RMS,
        energy_window=15.0,
        sample_tol=True,
        timeout=TIMEOUT_S,
        strict_stereo=False,
    )

    _, _, sc_ep, _ = score_ensemble_against_bank(etkdg_confs, _WORKER_SHAPES["etkdg_pure"])
    _, _, sc_er, win_er = score_ensemble_against_bank(etkdg_confs, _WORKER_SHAPES["etkdg_ruleb"])
    _, _, sc_mm, win_mm = score_ensemble_against_bank(mmff_confs, _WORKER_SHAPES["mmff94s"])
    _, _, sc_cf, win_cf = score_ensemble_against_bank(cf_confs, _WORKER_SHAPES["conforge"])

    # Force-field-free steric clashes on winning poses
    cl_er = measure_steric_clashes(win_er)
    cl_mm = measure_steric_clashes(win_mm)
    cl_cf = measure_steric_clashes(win_cf)

    # Ring planarity on winning poses + ensemble Wahl/R_gyr/catechol diagnostics
    oop_er_max, oop_er_rms = measure_aromatic_planarity(win_er)
    oop_mm_max, oop_mm_rms = measure_aromatic_planarity(win_mm)
    oop_cf_max, oop_cf_rms = measure_aromatic_planarity(win_cf)
    g_er = _measure_geometry(etkdg_confs)
    g_mm = _measure_geometry(mmff_confs)
    g_cf = _measure_geometry(cf_confs)

    # Local MMFF94s relaxation of winning ETKDGv3 pose + Jain (2023) strain
    relax_rmsd_A = float("nan")
    delta_e_relax = float("nan")
    rocs_after_relax = float("nan")
    rocs_drop_after_relax = float("nan")
    etkdg_strain_raw = float("nan")
    etkdg_strain_local = float("nan")
    mmff_strain = float("nan")

    if win_er is not None:
        e_raw = mmff_single_point(win_er)
        win_er_rel, e_rel = mmff_relax_copy(win_er)
        if win_er_rel is not None and math.isfinite(e_raw) and math.isfinite(e_rel):
            relax_rmsd_A = float(
                rdMolAlign.GetBestRMS(Chem.RemoveHs(Chem.Mol(win_er)), Chem.RemoveHs(Chem.Mol(win_er_rel)))
            )
            delta_e_relax = e_raw - e_rel
            _, _, rocs_after_relax, _ = score_ensemble_against_bank(
                [win_er_rel], _WORKER_SHAPES["etkdg_ruleb"]
            )
            rocs_drop_after_relax = sc_er - rocs_after_relax

            e_min_er_iso = same_isomer_global_min(win_er, seed=CAND_SEED + 7919 + idx)
            e_min_er = min(e_min_er_iso, e_rel)
            if math.isfinite(e_min_er):
                etkdg_strain_raw = e_raw - e_min_er
                etkdg_strain_local = e_rel - e_min_er

    if win_mm is not None:
        e_mm = win_mm.GetDoubleProp("Energy") if win_mm.HasProp("Energy") else mmff_single_point(win_mm)
        if math.isfinite(e_mm):
            # Reuse same-isomer global min if win_mm has the same stereoisomer as win_er
            same_iso = (
                win_er is not None
                and _stereo_key(win_er) is not None
                and _stereo_key(win_er) == _stereo_key(win_mm)
            )
            if same_iso and math.isfinite(etkdg_strain_local):
                e_min_mm = min(e_rel - etkdg_strain_local, e_mm)
            else:
                e_min_mm_iso = same_isomer_global_min(win_mm, seed=CAND_SEED + 15823 + idx)
                e_min_mm = min(e_min_mm_iso, e_mm)
            if math.isfinite(e_min_mm):
                mmff_strain = e_mm - e_min_mm

    return {
        "canonical_smiles": smi,
        "n_heavy": n_heavy,
        "jain_ub95_kcal": round(ub95, 3),
        "rocs_etkdg_pure": round(sc_ep, 5),
        "rocs_etkdg_ruleb": round(sc_er, 5),
        "rocs_mmff94s": round(sc_mm, 5),
        "rocs_conforge": round(sc_cf, 5),
        "etkdg_severe_clashes_070": cl_er["severe_clashes_070"],
        "etkdg_mild_clashes_078": cl_er["mild_clashes_078"],
        "etkdg_heavy_severe_070": cl_er["heavy_severe_070"],
        "etkdg_min_vdw_ratio": cl_er["min_vdw_ratio"],
        "mmff_severe_clashes_070": cl_mm["severe_clashes_070"],
        "mmff_mild_clashes_078": cl_mm["mild_clashes_078"],
        "mmff_min_vdw_ratio": cl_mm["min_vdw_ratio"],
        "cf_severe_clashes_070": cl_cf["severe_clashes_070"],
        "cf_mild_clashes_078": cl_cf["mild_clashes_078"],
        "cf_min_vdw_ratio": cl_cf["min_vdw_ratio"],
        "etkdg_relax_rmsd_A": round(relax_rmsd_A, 4) if math.isfinite(relax_rmsd_A) else float("nan"),
        "etkdg_delta_e_relax_kcal": round(delta_e_relax, 3) if math.isfinite(delta_e_relax) else float("nan"),
        "etkdg_rocs_after_relax": round(rocs_after_relax, 5)
        if math.isfinite(rocs_after_relax)
        else float("nan"),
        "etkdg_rocs_drop_after_relax": round(rocs_drop_after_relax, 5)
        if math.isfinite(rocs_drop_after_relax)
        else float("nan"),
        "etkdg_strain_raw_kcal": round(etkdg_strain_raw, 3)
        if math.isfinite(etkdg_strain_raw)
        else float("nan"),
        "etkdg_strain_local_kcal": round(etkdg_strain_local, 3)
        if math.isfinite(etkdg_strain_local)
        else float("nan"),
        "mmff_strain_kcal": round(mmff_strain, 3) if math.isfinite(mmff_strain) else float("nan"),
        "etkdg_local_exceeds_ub95": int(math.isfinite(etkdg_strain_local) and etkdg_strain_local > ub95),
        "mmff_exceeds_ub95": int(math.isfinite(mmff_strain) and mmff_strain > ub95),
        "etkdg_arom_oop_max_A": oop_er_max,
        "mmff_arom_oop_max_A": oop_mm_max,
        "cf_arom_oop_max_A": oop_cf_max,
        "etkdg_arom_oop_rms_A": oop_er_rms,
        "mmff_arom_oop_rms_A": oop_mm_rms,
        "cf_arom_oop_rms_A": oop_cf_rms,
        "etkdg_amide_twist_deg": g_er["n_aryl_amide_twist_deg"],
        "mmff_amide_twist_deg": g_mm["n_aryl_amide_twist_deg"],
        "cf_amide_twist_deg": g_cf["n_aryl_amide_twist_deg"],
        "etkdg_rgyr_A": g_er["rgyr_mean_A"],
        "mmff_rgyr_A": g_mm["rgyr_mean_A"],
        "cf_rgyr_A": g_cf["rgyr_mean_A"],
        "etkdg_cat_hb": g_er["catechol_hbond_frac"],
        "mmff_cat_hb": g_mm["catechol_hbond_frac"],
        "cf_cat_hb": g_cf["catechol_hbond_frac"],
    }


# ---------------------------------------------------------------------------
# Enrichment & bootstrap statistics
# ---------------------------------------------------------------------------


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (handles ties via mid-ranks)."""
    pos = labels == 1
    neg = labels == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def bedroc(scores: np.ndarray, labels: np.ndarray, alpha: float = 20.0) -> float:
    """Truchon & Bayly (2007) BEDROC(alpha) using descending mid-ranks (strictly in [0, 1])."""
    n = len(labels)
    n_act = int(np.sum(labels == 1))
    if n == 0 or n_act == 0 or n_act == n:
        return float("nan")
    ra = n_act / n
    # 1-indexed descending ranks (rank 1 = highest score); ties get mid-ranks
    ranks = rankdata(-scores, method="average")
    act_ranks = ranks[labels == 1]
    exp_sum = float(np.sum(np.exp(-alpha * act_ranks / n)))
    rie = (exp_sum / n_act) * ((1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0)) * (1.0 / ra)
    # Exact Truchon & Bayly (2007) Eq. (28) / (36) bounds
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    val = (rie - rie_min) / (rie_max - rie_min)
    return float(max(0.0, min(1.0, val)))


def enrichment_factor(scores: np.ndarray, labels: np.ndarray, frac: float) -> float:
    """Top-``frac`` enrichment factor (handling score ties conservatively by deterministic rank)."""
    n = len(labels)
    n_act = int(np.sum(labels == 1))
    k = max(1, int(round(frac * n)))
    if n == 0 or n_act == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    hits = int(np.sum(labels[order[:k]] == 1))
    return (hits / k) / (n_act / n)


def cliffs_delta(pos_vals: np.ndarray, neg_vals: np.ndarray) -> float:
    """Cliff's delta = P(pos > neg) - P(pos < neg)."""
    diff = pos_vals[:, None] - neg_vals[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_auc_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> tuple[float, float]:
    """Stratified bootstrap 95% CI for ROC-AUC."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    sub_labels = np.concatenate([np.ones(len(pos_idx), dtype=np.int32), np.zeros(len(neg_idx), dtype=np.int32)])
    for b in range(n_boot):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        sub_scores = np.concatenate([scores[pi], scores[ni]])
        aucs[b] = roc_auc(sub_scores, sub_labels)
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_delta_auc(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> tuple[float, float, float, float]:
    """Paired stratified bootstrap for ΔAUC = AUC(a) - AUC(b): ``(delta, lo, hi, two_sided_p)``."""
    delta_obs = roc_auc(scores_a, labels) - roc_auc(scores_b, labels)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    sub_labels = np.concatenate([np.ones(len(pos_idx), dtype=np.int32), np.zeros(len(neg_idx), dtype=np.int32)])
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pi, ni])
        deltas[b] = roc_auc(scores_a[idx], sub_labels) - roc_auc(scores_b[idx], sub_labels)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return float(delta_obs), float(lo), float(hi), float(p_two)


# ---------------------------------------------------------------------------
# Main audit orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(4, os.cpu_count() or 1)
    print(f"=== Neutral NMNAT2 Conformer Audit (workers={n_workers}, color_ff={COLOR_FF}, K={REF_K}, C={CAND_C}) ===")

    # 1. Build 4 EGCG reference banks
    print("\n[1/4] Building EGCG K=4 reference banks (etkdg_pure, etkdg_ruleb, mmff94s, conforge)...")
    banks, bank_diags = build_egcg_banks()
    print(f"{'bank':<14} {'n':>2} {'Rgyr_mean':>9} {'Rgyr_min':>8} {'CatHB':>6} {'Sev070':>6} {'Mld078':>6} {'MinVdW':>7} {'RingOOP':>8}")
    for name, d in bank_diags.items():
        print(
            f"{name:<14} {d['n_confs']:>2d} {d['rgyr_mean_A']:>9.3f} {d['rgyr_min_A']:>8.3f} "
            f"{d['catechol_hbond_frac']:>6.2f} {d['severe_clashes_total']:>6d} "
            f"{d['mild_clashes_total']:>6d} {d['min_vdw_ratio']:>7.4f} {d['arom_oop_max_A']:>8.5f}"
        )

    # Pairwise bank-to-bank mean min heavy-atom RMSD
    bank_names = list(banks.keys())
    print("\nPairwise EGCG bank similarity (mean min heavy-atom RMSD in A):")
    for b1 in bank_names:
        p1 = [Chem.RemoveHs(Chem.Mol(m)) for m in banks[b1]]
        parts: list[str] = []
        for b2 in bank_names:
            p2 = [Chem.RemoveHs(Chem.Mol(m)) for m in banks[b2]]
            d_12 = np.mean([min(rdMolAlign.GetBestRMS(Chem.Mol(a), Chem.Mol(b)) for b in p2) for a in p1])
            parts.append(f"{b2}={d_12:.2f}")
        print(f"  {b1:<12}: " + ", ".join(parts))

    # Serialize banks for spawned workers
    bank_blocks = {
        name: [Chem.MolToMolBlock(m) for m in mols] for name, mols in banks.items()
    }
    ctx = mp.get_context("spawn")

    # 2. Part 1: Held-out NMNAT2 enrichment (n = 103)
    print("\n[2/4] Scoring 103 held-out NMNAT2 wet-lab compounds...")
    df_bio = pd.read_csv(NMNAT2_TSV, sep="\t")
    df_bio = df_bio[(df_bio["is_tested"] == 1) & (df_bio["is_egcg"] == 0)].reset_index(drop=True)
    n_bio = len(df_bio)
    n_act = int(df_bio["is_active"].sum())
    n_pot = int(df_bio["is_potent_500nM"].sum())
    n_inact = n_bio - n_act
    print(f"Loaded NMNAT2 non-EGCG tested cohort: n={n_bio} (actives={n_act}, potent<=500nM={n_pot}, inactives={n_inact})")

    nmnat2_tasks = [
        (i, str(row["compound_id"]), str(row["canonical_smiles"]))
        for i, row in df_bio.iterrows()
    ]

    # 3. Load 4 matched RL pairs (80 lead slots) from collapse_scan.json
    scan = json.loads(COLLAPSE_SCAN_JSON.read_text())
    runs_by_id = {r["run"]: r for r in scan["runs"]}
    rl_slots: list[dict[str, Any]] = []
    for pair_name, raw_id, opt_id in MATCHED_RL_PAIRS:
        for arm_type, run_id in (("RAW", raw_id), ("OPT", opt_id)):
            run = runs_by_id[run_id]
            for rank_i, lead in enumerate(run["best_clean"], start=1):
                smi = str(lead["smiles"])
                can = Chem.MolToSmiles(Chem.MolFromSmiles(smi), canonical=True)
                rl_slots.append(
                    {
                        "pair": pair_name,
                        "arm": arm_type,
                        "run_id": run_id,
                        "lead_rank": rank_i,
                        "raw_smiles": smi,
                        "canonical_smiles": can,
                        "rl_rocs_reported": float(lead["rocs"]),
                        "rl_qed": float(lead["qed"]),
                        "rl_sa": float(lead["sa"]),
                        "hop_class": str(lead.get("hop_class", "")),
                    }
                )
    uniq_rl_smiles = sorted({s["canonical_smiles"] for s in rl_slots})
    print(f"Prepared {len(rl_slots)} RL lead slots ({len(uniq_rl_smiles)} unique canonical SMILES) across 4 matched pairs.")

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(bank_blocks,),
    ) as pool:
        t_p1 = time.perf_counter()
        nmnat2_rows = list(pool.map(_eval_nmnat2_mol, nmnat2_tasks))
        print(f"  NMNAT2 103 compounds completed in {time.perf_counter() - t_p1:.1f}s")

        print("\n[3/4] Running symmetric 4-ruler scoring + steric clash + Jain (2023) strain on RL leads...")
        t_p2 = time.perf_counter()
        rl_tasks = [(i, smi) for i, smi in enumerate(uniq_rl_smiles)]
        rl_eval_rows = list(pool.map(_eval_rl_lead, rl_tasks))
        print(f"  RL {len(uniq_rl_smiles)} unique leads completed in {time.perf_counter() - t_p2:.1f}s")

    # Assemble & save nmnat2_scores.tsv
    res_bio = pd.DataFrame(nmnat2_rows).sort_values("row_idx").reset_index(drop=True)
    merged_bio = pd.concat(
        [
            df_bio[
                [
                    "compound_id",
                    "scaffold_family",
                    "is_active",
                    "is_potent_500nM",
                    "patent_5uM_fold",
                    "curinova_5uM_fold",
                    "heavy_atoms",
                    "rot_bonds",
                    "ecfp4_to_egcg",
                ]
            ],
            res_bio.drop(columns=["row_idx", "compound_id"]),
        ],
        axis=1,
    )
    merged_bio.to_csv(OUT_DIR / "nmnat2_scores.tsv", sep="\t", index=False)

    # Compute Part 1 enrichment summary
    print("\n[4/4] Computing enrichment metrics, paired bootstrap ΔAUC, and RL physical diagnostics...")
    y_all = merged_bio["is_active"].to_numpy(dtype=np.int32)
    # Potent (22) vs Inactives (63)
    pot_inact_mask = (merged_bio["is_potent_500nM"] == 1) | (merged_bio["is_active"] == 0)
    y_pot_vs_inact = merged_bio.loc[pot_inact_mask, "is_potent_500nM"].to_numpy(dtype=np.int32)
    y_pot_vs_rest = merged_bio["is_potent_500nM"].to_numpy(dtype=np.int32)

    pat_mask = merged_bio["patent_5uM_fold"].notna()
    pat_vals = merged_bio.loc[pat_mask, "patent_5uM_fold"].to_numpy(dtype=np.float64)
    cur_mask = merged_bio["curinova_5uM_fold"].notna()
    cur_vals = merged_bio.loc[cur_mask, "curinova_5uM_fold"].to_numpy(dtype=np.float64)

    arm_cols = [
        ("etkdg_pure", "gen_s_etkdg"),
        ("etkdg_ruleb", "gen_s_etkdg"),
        ("mmff94s", "gen_s_mmff94s"),
        ("conforge", "gen_s_conforge"),
        ("etkdg_vs_mmff_bank", "gen_s_etkdg"),
        ("mmff_vs_etkdg_bank", "gen_s_mmff94s"),
        ("ecfp4_to_egcg", None),
    ]

    summary_rows: list[dict[str, Any]] = []
    for col, time_col in arm_cols:
        sc = merged_bio[col].to_numpy(dtype=np.float64)
        auc_all = roc_auc(sc, y_all)
        ci_lo, ci_hi = bootstrap_auc_ci(sc, y_all)
        auc_pot_inact = roc_auc(sc[pot_inact_mask.to_numpy()], y_pot_vs_inact)
        auc_pot_rest = roc_auc(sc, y_pot_vs_rest)
        bdr = bedroc(sc, y_all, alpha=20.0)
        assert 0.0 <= bdr <= 1.0, f"BEDROC out of [0,1] for {col}: {bdr}"
        ef5 = enrichment_factor(sc, y_all, 0.05)
        ef10 = enrichment_factor(sc, y_all, 0.10)
        pos_s, neg_s = sc[y_all == 1], sc[y_all == 0]
        cd = cliffs_delta(pos_s, neg_s)
        mwu_p = float(mannwhitneyu(pos_s, neg_s, alternative="two-sided").pvalue)
        rho_pat, p_pat = spearmanr(sc[pat_mask.to_numpy()], pat_vals)
        rho_cur, p_cur = spearmanr(sc[cur_mask.to_numpy()], cur_vals)
        mean_gen = float(merged_bio[time_col].mean()) if time_col else 0.0
        summary_rows.append(
            {
                "arm": col,
                "auc_all40": round(auc_all, 4),
                "auc_ci_lo": round(ci_lo, 4),
                "auc_ci_hi": round(ci_hi, 4),
                "auc_pot22_vs_inact63": round(auc_pot_inact, 4),
                "auc_pot22_vs_all81": round(auc_pot_rest, 4),
                "bedroc_20": round(bdr, 4),
                "ef_5pct": round(ef5, 3),
                "ef_10pct": round(ef10, 3),
                "cliffs_d": round(cd, 4),
                "mwu_p": float(f"{mwu_p:.4g}"),
                "spearman_patent74": round(float(rho_pat), 4),
                "p_patent74": float(f"{float(p_pat):.4g}"),
                "spearman_curinova24": round(float(rho_cur), 4),
                "p_curinova24": float(f"{float(p_cur):.4g}"),
                "mean_gen_s": round(mean_gen, 3),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_DIR / "nmnat2_enrichment_summary.tsv", sep="\t", index=False)

    print("\n=== PART 1: HELD-OUT NMNAT2 ENRICHMENT (n=103: 40 actives, 22 potent, 63 inactives) ===")
    print(df_summary.to_string(index=False))

    print("\nPaired Bootstrap ΔAUC (2000 stratified resamples, all 40 actives vs 63 inactives):")
    pairs_to_test = [
        ("etkdg_pure", "mmff94s"),
        ("etkdg_ruleb", "mmff94s"),
        ("etkdg_pure", "etkdg_ruleb"),
        ("conforge", "mmff94s"),
        ("conforge", "etkdg_ruleb"),
        ("conforge", "etkdg_pure"),
        ("etkdg_ruleb", "ecfp4_to_egcg"),
        ("mmff94s", "ecfp4_to_egcg"),
        ("conforge", "ecfp4_to_egcg"),
        ("etkdg_vs_mmff_bank", "mmff94s"),
        ("mmff_vs_etkdg_bank", "etkdg_ruleb"),
    ]
    for a, b in pairs_to_test:
        d, lo, hi, p = paired_bootstrap_delta_auc(
            merged_bio[a].to_numpy(dtype=np.float64),
            merged_bio[b].to_numpy(dtype=np.float64),
            y_all,
        )
        print(f"  {a:<19} - {b:<14}: ΔAUC = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p = {p:.4f}")

    # NMNAT2 geometry comparison across engines
    print("\nNMNAT2 (n=103) Winning-Pose Steric Clashes & Ring/Amide Geometry:")
    for pref, label in (("etkdg", "ETKDGv3"), ("mmff", "MMFF94s"), ("cf", "CONFORGE")):
        sev = merged_bio[f"{pref}_severe_clashes"]
        vdw = merged_bio[f"{pref}_min_vdw_ratio"]
        oop_m = merged_bio[f"{pref}_arom_oop_max_A"]
        am = merged_bio[f"{pref}_amide_twist_deg"].dropna()
        rg = merged_bio[f"{pref}_rgyr_A"]
        hb = merged_bio[f"{pref}_cat_hb"].dropna()
        print(
            f"  {label:<9}: sev_clash>0 = {int((sev > 0).sum())}/103 (max={int(sev.max())}), "
            f"min_vdW med={vdw.median():.3f}, arom_OOP_max med={oop_m.median():.4f} A (p95={oop_m.quantile(0.95):.4f} A), "
            f"amide_twist med={am.median() if len(am) else float('nan'):.2f} deg (n={len(am)}), "
            f"Rgyr med={rg.median():.3f} A, cat_HB={hb.mean() if len(hb) else float('nan'):.2f} (n={len(hb)})"
        )

    # Assemble & save Part 2 & 3 RL table
    rl_eval_by_smi = {r["canonical_smiles"]: r for r in rl_eval_rows}
    rl_full_rows: list[dict[str, Any]] = []
    for slot in rl_slots:
        ev = rl_eval_by_smi[slot["canonical_smiles"]]
        merged = {**slot, **{k: v for k, v in ev.items() if k != "canonical_smiles"}}
        rl_full_rows.append(merged)
    df_rl = pd.DataFrame(rl_full_rows)
    df_rl.to_csv(OUT_DIR / "rl_leads_symmetric_and_strain.tsv", sep="\t", index=False)

    print("\n=== PART 2: SYMMETRIC 4-RULER CROSS-EVALUATION (4 MATCHED RAW vs OPT RL PAIRS, n=80) ===")
    rulers = ("rocs_etkdg_pure", "rocs_etkdg_ruleb", "rocs_mmff94s", "rocs_conforge")
    for pair_name, _, _ in MATCHED_RL_PAIRS:
        sub = df_rl[df_rl["pair"] == pair_name]
        raw_s = sub[sub["arm"] == "RAW"]
        opt_s = sub[sub["arm"] == "OPT"]
        line = f"  {pair_name:<14}:"
        for r in rulers:
            rm, om = raw_s[r].mean(), opt_s[r].mean()
            line += f"  {r.replace('rocs_', ''):<11} RAW={rm:.3f} OPT={om:.3f} (Δ={rm - om:+.3f})"
        print(line)

    print("\nPooled (40 RAW leads vs 40 OPT leads, two-sided MWU p):")
    raw_all = df_rl[df_rl["arm"] == "RAW"]
    opt_all = df_rl[df_rl["arm"] == "OPT"]
    for r in rulers:
        rv = raw_all[r].to_numpy(dtype=np.float64)
        ov = opt_all[r].to_numpy(dtype=np.float64)
        p = float(mannwhitneyu(rv, ov, alternative="two-sided").pvalue)
        print(
            f"  Ruler {r.replace('rocs_', ''):<12}: RAW mean={rv.mean():.4f} (med={np.median(rv):.4f}) "
            f"vs OPT mean={ov.mean():.4f} (med={np.median(ov):.4f}) | Δ(RAW-OPT)={rv.mean() - ov.mean():+.4f} (MWU p={p:.4g})"
        )

    print("\n=== PART 3: STERIC CLASH, RELAXATION SHIFT, JAIN (2023) STRAIN & RING/AMIDE DISTORTION (n=80) ===")
    for arm_name, sub in (("RAW (40)", raw_all), ("OPT (40)", opt_all), ("ALL (80)", df_rl)):
        print(f"\n  Cohort: {arm_name}")
        print(
            f"    ETKDGv3 winning pose clashes: sev(<0.70) >0 in {int((sub['etkdg_severe_clashes_070'] > 0).sum())}/{len(sub)} "
            f"(heavy sev>0: {int((sub['etkdg_heavy_severe_070'] > 0).sum())}/{len(sub)}), "
            f"mild(<0.78) >0 in {int((sub['etkdg_mild_clashes_078'] > 0).sum())}/{len(sub)}, "
            f"min_vdW med={sub['etkdg_min_vdw_ratio'].median():.3f} (min={sub['etkdg_min_vdw_ratio'].min():.3f})"
        )
        print(
            f"    MMFF94s winning pose clashes: sev(<0.70) >0 in {int((sub['mmff_severe_clashes_070'] > 0).sum())}/{len(sub)}, "
            f"mild(<0.78) >0 in {int((sub['mmff_mild_clashes_078'] > 0).sum())}/{len(sub)}, "
            f"min_vdW med={sub['mmff_min_vdw_ratio'].median():.3f} (min={sub['mmff_min_vdw_ratio'].min():.3f})"
        )
        print(
            f"    CONFORGE winning pose clashes: sev(<0.70) >0 in {int((sub['cf_severe_clashes_070'] > 0).sum())}/{len(sub)}, "
            f"mild(<0.78) >0 in {int((sub['cf_mild_clashes_078'] > 0).sum())}/{len(sub)}, "
            f"min_vdW med={sub['cf_min_vdw_ratio'].median():.3f} (min={sub['cf_min_vdw_ratio'].min():.3f})"
        )
        print(
            f"    ETKDGv3 local relax shift: RMSD med={sub['etkdg_relax_rmsd_A'].median():.3f} A "
            f"(p90={sub['etkdg_relax_rmsd_A'].quantile(0.90):.3f} A, max={sub['etkdg_relax_rmsd_A'].max():.3f} A), "
            f"ΔE_relax med={sub['etkdg_delta_e_relax_kcal'].median():.2f} kcal/mol, "
            f"ROCS drop med={sub['etkdg_rocs_drop_after_relax'].median():+.4f} "
            f"(mean={sub['etkdg_rocs_drop_after_relax'].mean():+.4f}, max={sub['etkdg_rocs_drop_after_relax'].max():+.4f})"
        )
        print(
            f"    Jain (2023) strain (UB95 med={sub['jain_ub95_kcal'].median():.2f} kcal/mol): "
            f"ETKDG local-min strain med={sub['etkdg_strain_local_kcal'].median():.2f} kcal/mol "
            f"(exceeds UB95: {int(sub['etkdg_local_exceeds_ub95'].sum())}/{len(sub)}) | "
            f"MMFF94s strain med={sub['mmff_strain_kcal'].median():.2f} kcal/mol "
            f"(exceeds UB95: {int(sub['mmff_exceeds_ub95'].sum())}/{len(sub)})"
        )
        am_e = sub["etkdg_amide_twist_deg"].dropna()
        am_m = sub["mmff_amide_twist_deg"].dropna()
        am_c = sub["cf_amide_twist_deg"].dropna()
        hb_e = sub["etkdg_cat_hb"].dropna()
        hb_m = sub["mmff_cat_hb"].dropna()
        hb_c = sub["cf_cat_hb"].dropna()
        print(
            f"    Arom ring OOP max (med/p95 A): ETKDG={sub['etkdg_arom_oop_max_A'].median():.4f}/{sub['etkdg_arom_oop_max_A'].quantile(0.95):.4f}, "
            f"MMFF={sub['mmff_arom_oop_max_A'].median():.4f}/{sub['mmff_arom_oop_max_A'].quantile(0.95):.4f}, "
            f"CF={sub['cf_arom_oop_max_A'].median():.4f}/{sub['cf_arom_oop_max_A'].quantile(0.95):.4f}"
        )
        print(
            f"    N-aryl amide twist (med deg, n={len(am_e)}): ETKDG={am_e.median() if len(am_e) else float('nan'):.2f}, "
            f"MMFF={am_m.median() if len(am_m) else float('nan'):.2f}, "
            f"CF={am_c.median() if len(am_c) else float('nan'):.2f} | "
            f"Catechol HB (n={len(hb_e)}): ETKDG={hb_e.mean() if len(hb_e) else float('nan'):.2f}, "
            f"MMFF={hb_m.mean() if len(hb_m) else float('nan'):.2f}, "
            f"CF={hb_c.mean() if len(hb_c) else float('nan'):.2f}"
        )

    print(f"\nDone in {time.perf_counter() - t_start:.1f}s. Artifacts written to {OUT_DIR}")


if __name__ == "__main__":
    main()
