"""Platinum Diverse 2017 bioactive reference-conformer selection benchmark.

Evaluates eight reference-conformer selection strategies across the curated
**Platinum Diverse 2017** dataset (up to 2,859 high-resolution protein-bound PDB crystal
structures; Friedrich et al. 2017, JCIM; same benchmark used by Wang 2020, McNutt 2023,
and Seidel 2023) in the **tiny reference-bank regime** (``K = 1``, ``K = 2``, ``K = 4``,
and molecule-adaptive ``K`` matching ``70%`` / ``85%`` of ``ETKDGv3`` Taylor-Butina space)
that large-ensemble benchmarks (``K = 50 / 250``) do not cover.

Zero coordinate leakage: every input molecule is stripped of crystal coordinates and
reconstructed strictly from its stereo-preserving canonical isomeric SMILES before
conformer generation, then evaluated by symmetry-aware heavy-atom ``GetBestRMS`` against
the experimental PDB crystal pose.

Methods compared head-to-head on identical molecules and matched ``K`` budgets:
1. ``ETKDG_Butina``: Unpruned pure ``ETKDGv3`` -> Taylor-Butina (``reordering=True``) at
   PubChem3D ``RMSD_pred`` -> largest-cluster centroids first (live DrugEx pipeline).
2. ``ETKDG_PopMaxMin``: Anchor ``#1`` largest Butina cluster, then farthest-point MaxMin
   heavy-atom RMSD strictly inside populated (``>= 2%``) Butina clusters.
3. ``ETKDG_SP_NoEstat``: Unminimized pure ``ETKDGv3`` scored by single-point
   ``MMFF94s(NoEstat)`` (fallback single-point ``UFF``) -> ascending steric energy +
   greedy ``RMSD >= RMSD_pred`` filter (zero atoms relaxed).
4. ``ETKDG_Random``: Standard ``0.5 A``-pruned unbiased ``ETKDGv3`` first-``K`` baseline.
5. ``ETKDG_UFF_RMSD``: ``UFF``-minimized ``ETKDGv3`` pool -> ascending energy + greedy
   ``RMSD_pred`` filter (McNutt et al. 2023 baseline).
6. ``CONFORGE_Esort``: De novo CDPKit ``CONFORGE`` (``MMFF94S_RTOR_NO_ESTAT``,
   ``E <= 20 kcal/mol``, ``minRMSD = RMSD_pred``, non-strict FF fallback) -> ascending
   energy order (Seidel et al. 2023).
7. ``CONFORGE_Smart_E5``: Lock ``#1`` = global lowest-energy ``CONFORGE`` conformer,
   then farthest-point MaxMin RMSD inside a tight ``dE <= 5 kcal/mol`` window (fallback
   ``<= 20 kcal/mol``).
8. ``CONFORGE_Smart_MaxMin``: Lock ``#1`` = global lowest-energy ``CONFORGE`` conformer,
   then greedily pick ``#2..K`` by farthest-point MaxMin heavy-atom RMSD inside the
   biologically accessible ``dE <= 10 kcal/mol`` window (Perola & Charifson 2004),
   falling back to ``dE <= 20 kcal/mol`` only if fewer than ``K`` poses exist within
   ``10 kcal/mol``. Also evaluates ``CONFORGE_Smart_Auto`` (natural stopping when max-min
   distance drops below ``1.5 * RMSD_pred``, capped at ``K <= 8``).

Usage::

    python -m _david.code.micro_studies.conformer.platinum_ref_selection --limit 20
    python -m _david.code.micro_studies.conformer.platinum_ref_selection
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
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina
from scipy.stats import wilcoxon

from _david.code.rl.config import PROJECT_ROOT, REFERENCE_EMBED_SEED
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import pubchem3d_rmsd_cutoff, stereo_smiles
from drugex.training.scorers.parallel import pool_context

logger = logging.getLogger(__name__)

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
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "platinum_diverse_ref_selection"
)

METHODS: tuple[str, ...] = (
    "ETKDG_Butina",
    "ETKDG_PopMaxMin",
    "ETKDG_SP_NoEstat",
    "ETKDG_Random",
    "ETKDG_UFF_RMSD",
    "CONFORGE_Esort",
    "CONFORGE_Smart_E5",
    "CONFORGE_Smart_MaxMin",
)
BUDGETS: tuple[str, ...] = ("k1", "k2", "k4", "cov70", "cov85")
FLEX_BINS: tuple[tuple[str, int, int], ...] = (
    ("rigid_0_2", 0, 2),
    ("intermediate_3_6", 3, 6),
    ("flexible_7plus", 7, 99),
)
MAX_RMS_MATCHES = 100
ADAPTIVE_K_CAP = 10

_W_CG: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None


@dataclass(frozen=True)
class BenchmarkConfig:
    """Immutable settings for one Platinum Diverse reference-selection benchmark."""

    sdf_path: Path = DEFAULT_SDF
    out_dir: Path = DEFAULT_OUT_DIR
    m_pool: int = 50
    uff_max_iters: int = 200
    conforge_energy_window: float = 20.0
    conforge_smart_e5_window: float = 5.0
    conforge_smart_window: float = 10.0
    conforge_max_out: int = 100
    conforge_timeout_ms: int = 15_000
    etkdg_timeout_s: int = 60
    adaptive_k_cap: int = ADAPTIVE_K_CAP
    limit: int = 0
    sample_seed: int = 42
    n_jobs: int = -1


def _init_worker(cfg: BenchmarkConfig) -> None:
    """Initialize one reusable CDPKit ``ConformerGenerator`` per worker process."""
    global _W_CG, _W_CChem, _W_CBase, _W_ConfGen
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase = CBase
    _W_CChem = CChem
    _W_ConfGen = ConfGen
    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.energyWindow = float(cfg.conforge_energy_window)
    s.maxNumOutputConformers = int(cfg.conforge_max_out)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = int(cfg.conforge_timeout_ms)
    _W_CG = cg


def _build_heavy_stack(mols: Sequence[Chem.Mol]) -> Chem.Mol:
    """Assemble a contiguous-ID heavy-atom multi-conformer ``Chem.Mol``."""
    base = Chem.RemoveHs(Chem.Mol(mols[0], True))
    for m in mols:
        base.AddConformer(Chem.RemoveHs(m).GetConformer(0), assignId=True)
    return base


def _pairwise_rmsd_condensed(heavy_stack: Chem.Mol) -> tuple[list[float], np.ndarray]:
    """Compute symmetry-aware heavy-atom pairwise RMSD matrix with bounded automorphisms."""
    n = heavy_stack.GetNumConformers()
    mat = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return [], mat
    dists = list(
        rdMolAlign.GetAllConformerBestRMS(
            heavy_stack, numThreads=1, maxMatches=MAX_RMS_MATCHES
        )
    )
    k = 0
    for i in range(1, n):
        for j in range(i):
            d = float(dists[k])
            mat[i, j] = d
            mat[j, i] = d
            k += 1
    return dists, mat


def _min_rmsd_to_crystal(
    crystal_nh: Chem.Mol,
    mols: Sequence[Chem.Mol],
    cache: dict[int, float] | None = None,
) -> float:
    """Minimum symmetry-aware heavy-atom RMSD from ``mols`` to ``crystal_nh``."""
    if not mols:
        return float("nan")
    best = float("inf")
    for m in mols:
        key = id(m)
        if cache is not None and key in cache:
            d = cache[key]
        else:
            d = float(
                rdMolAlign.GetBestRMS(
                    Chem.RemoveHs(Chem.Mol(m)), crystal_nh, maxMatches=MAX_RMS_MATCHES
                )
            )
            if cache is not None:
                cache[key] = d
        if d < best:
            best = d
    return best if math.isfinite(best) else float("nan")


def _select_maxmin_order(
    rmsd_mat: np.ndarray,
    eligible_indices: Sequence[int],
    k_max: int,
    *,
    stop_min_dist: float | None = None,
) -> list[int]:
    """Anchor on ``eligible_indices[0]`` and greedily add farthest-point MaxMin RMSD poses."""
    if not eligible_indices:
        return []
    chosen = [int(eligible_indices[0])]
    remaining = [int(i) for i in eligible_indices[1:]]
    while remaining and len(chosen) < k_max:
        best_idx = max(
            remaining,
            key=lambda r: (min(float(rmsd_mat[r, c]) for c in chosen), -r),
        )
        best_dist = min(float(rmsd_mat[best_idx, c]) for c in chosen)
        if stop_min_dist is not None and best_dist < stop_min_dist:
            break
        chosen.append(best_idx)
        remaining.remove(best_idx)
    return chosen


def _k_for_coverage(sizes: Sequence[int], total: int, target_frac: float) -> int:
    """Smallest cluster count ``K`` covering at least ``target_frac`` of ``total``."""
    if not sizes or total <= 0:
        return 1
    cum = 0
    for idx, sz in enumerate(sizes, 1):
        cum += sz
        if cum / total >= target_frac:
            return idx
    return len(sizes)


def _conforge_generate(
    smi: str, rmsd_pred: float
) -> tuple[list[Chem.Mol], list[float], int, float]:
    """Generate ``CONFORGE`` conformers with ``minRMSD = rmsd_pred`` directly into RDKit."""
    t0 = time.perf_counter()
    cmol = _W_CChem.BasicMolecule()
    if not _W_CChem.parseSMILES(smi, cmol):
        return [], [], -1, time.perf_counter() - t0
    _W_ConfGen.prepareForConformerGeneration(cmol)
    _W_CG.settings.minRMSD = float(rmsd_pred)
    status = int(_W_CG.generate(cmol))
    n_gen = int(_W_CG.getNumConformers())
    mols: list[Chem.Mol] = []
    energies: list[float] = []
    # Export a single multi-conformer SDF block once rather than parsing N separate blocks
    if n_gen > 0:
        for i in range(n_gen):
            cd = _W_CG.getConformer(i)
            energies.append(float(cd.getEnergy()))
        _W_CG.setConformers(cmol)
        oss = _W_CBase.StringIOStream()
        writer = _W_CChem.SDFMolecularGraphWriter(oss)
        _W_CChem.setMultiConfExportParameter(writer, True)
        _W_CChem.setCoordinatesDimensionParameter(writer, 3)
        writer.write(cmol)
        writer.close()
        raw_energies = energies
        energies = []
        suppl = Chem.SDMolSupplier()
        suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        for rd, e_val in zip(suppl, raw_energies):
            if rd is not None:
                mols.append(rd)
                energies.append(e_val)
    return mols, energies, status, time.perf_counter() - t0


def _single_point_mmff94s_noestat_energies(emb: Chem.Mol) -> list[float]:
    """Compute single-point ``MMFF94s(NoEstat)`` (fallback ``UFF``) energies without relaxation."""
    n = emb.GetNumConformers()
    if n == 0:
        return []
    props = AllChem.MMFFGetMoleculeProperties(emb, mmffVariant="MMFF94s")
    if props is not None:
        props.SetMMFFEleTerm(False)
        energies: list[float] = []
        for pos in range(n):
            ff = AllChem.MMFFGetMoleculeForceField(emb, props, confId=pos)
            e = float(ff.CalcEnergy()) if ff is not None else float("inf")
            energies.append(e if math.isfinite(e) else float("inf"))
        return energies
    energies = []
    for pos in range(n):
        ff = AllChem.UFFGetMoleculeForceField(emb, confId=pos)
        e = float(ff.CalcEnergy()) if ff is not None else float("inf")
        energies.append(e if math.isfinite(e) else float("inf"))
    return energies


def _evaluate_one_molecule(args: tuple[int, str, str, BenchmarkConfig]) -> dict[str, Any]:
    """Evaluate all 7 reference-selection methods on one Platinum Diverse crystal ligand."""
    idx, name, mol_block, cfg = args
    crys = Chem.MolFromMolBlock(mol_block, removeHs=False)
    if crys is None:
        return {"idx": idx, "name": name, "ok": False, "error": "parse_failed"}

    Chem.AssignStereochemistryFrom3D(crys)
    crys_nh = Chem.RemoveHs(Chem.Mol(crys))
    smi = Chem.MolToSmiles(crys_nh, isomericSmiles=True)
    mol_2d = Chem.MolFromSmiles(smi)
    if mol_2d is None:
        return {"idx": idx, "name": name, "ok": False, "error": "smiles_roundtrip_failed"}
    expected_stereo = Chem.MolToSmiles(mol_2d, isomericSmiles=True)

    nha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol_2d))
    rot_b = int(rdMolDescriptors.CalcNumRotatableBonds(mol_2d))
    rmsd_pred = pubchem3d_rmsd_cutoff(mol_2d)
    flex_bin = "rigid_0_2" if rot_b <= 2 else ("intermediate_3_6" if rot_b <= 6 else "flexible_7plus")

    # ------------------------------------------------------------------
    # 1. Unpruned ETKDGv3 pool (M = cfg.m_pool) -> Butina, PopMaxMin, SP_NoEstat
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    emb = Chem.AddHs(Chem.Mol(mol_2d))
    p_unp = AllChem.ETKDGv3()
    p_unp.randomSeed = REFERENCE_EMBED_SEED
    p_unp.numThreads = 1
    p_unp.pruneRmsThresh = -1.0
    if cfg.etkdg_timeout_s > 0:
        p_unp.timeout = int(cfg.etkdg_timeout_s)
    AllChem.EmbedMultipleConfs(emb, numConfs=int(cfg.m_pool), params=p_unp)
    etkdg_used_rand_fallback = False
    if emb.GetNumConformers() == 0:
        etkdg_used_rand_fallback = True
        p_unp.useRandomCoords = True
        AllChem.EmbedMultipleConfs(emb, numConfs=int(cfg.m_pool), params=p_unp)
    etkdg_pool: list[Chem.Mol] = []
    for conf in emb.GetConformers():
        if conf.GetId() < 0:
            continue
        single = Chem.Mol(emb, True)
        single.AddConformer(conf, assignId=True)
        etkdg_pool.append(single)
    t_etkdg = time.perf_counter() - t0

    t1 = time.perf_counter()
    bank_sp_noestat: list[Chem.Mol] = []
    t_sp = 0.0
    if etkdg_pool:
        h_stack = _build_heavy_stack(etkdg_pool)
        dists, rmsd_mat_etk = _pairwise_rmsd_condensed(h_stack)
        clusters = (
            ((0,),)
            if len(etkdg_pool) == 1
            else Butina.ClusterData(
                dists, len(etkdg_pool), rmsd_pred, isDistData=True, reordering=True
            )
        )
        sizes = [len(c) for c in clusters]
        k_cov70_raw = _k_for_coverage(sizes, len(etkdg_pool), 0.70)
        k_cov85_raw = _k_for_coverage(sizes, len(etkdg_pool), 0.85)
        k_cov70 = min(k_cov70_raw, cfg.adaptive_k_cap)
        k_cov85 = min(k_cov85_raw, cfg.adaptive_k_cap)
        k_need = max(4, k_cov85)

        butina_centroids = [int(c[0]) for c in clusters[:k_need]]
        bank_butina = [etkdg_pool[i] for i in butina_centroids]

        # Populated-Basin MaxMin (>= 2% pool, fallback multi-member, fallback top clusters)
        min_sz = max(2, math.ceil(0.02 * len(etkdg_pool)))
        pop_cl = [i for i, sz in enumerate(sizes) if sz >= min_sz]
        if len(pop_cl) < min(k_need, len(clusters)):
            pop_cl = [i for i, sz in enumerate(sizes) if sz >= 2]
        if len(pop_cl) < min(k_need, len(clusters)):
            pop_cl = list(range(min(len(clusters), max(k_need, 12))))
        if 0 not in pop_cl:
            pop_cl.insert(0, 0)
        pop_cent_idx = [int(clusters[ci][0]) for ci in pop_cl]
        pop_order = _select_maxmin_order(rmsd_mat_etk, pop_cent_idx, k_need)
        bank_pop_maxmin = [etkdg_pool[i] for i in pop_order]
        t_butina = time.perf_counter() - t1

        # 1b. Single-point MMFF94s(NoEstat) ranking + greedy RMSD_pred (zero relaxation)
        t_sp0 = time.perf_counter()
        emb_sp = Chem.Mol(etkdg_pool[0], True)
        for m in etkdg_pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        sp_kept_idx: list[int] = []
        for pos in sp_order:
            if all(float(rmsd_mat_etk[pos, prev]) >= rmsd_pred for prev in sp_kept_idx):
                if stereo_smiles(etkdg_pool[pos]) == expected_stereo:
                    sp_kept_idx.append(pos)
                    bank_sp_noestat.append(etkdg_pool[pos])
                    if len(bank_sp_noestat) >= k_need:
                        break
        t_sp = time.perf_counter() - t_sp0
        # 2. Unbiased ETKDGv3 (0.5 A pruned in draw order, McNutt 2023 baseline)
        # Mathematically identical to pruneRmsThresh=0.5 on the exact same i.i.d. draw pool.
        t2 = time.perf_counter()
        rnd_kept_idx: list[int] = []
        bank_random = []
        for pos in range(len(etkdg_pool)):
            if all(float(rmsd_mat_etk[pos, prev]) >= 0.5 for prev in rnd_kept_idx):
                if stereo_smiles(etkdg_pool[pos]) == expected_stereo:
                    rnd_kept_idx.append(pos)
                    bank_random.append(etkdg_pool[pos])
                    if len(bank_random) >= k_need:
                        break
        t_random = time.perf_counter() - t2
    else:
        clusters, sizes = (), []
        k_cov70_raw = k_cov85_raw = k_cov70 = k_cov85 = 1
        k_need = 4
        bank_butina, bank_pop_maxmin, bank_random = [], [], []
        t_butina = time.perf_counter() - t1
        t_random = 0.0

    # ------------------------------------------------------------------
    # 3. ETKDGv3 + UFF energy-sorted + greedy RMSD_pred (McNutt 2023)
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    bank_uff: list[Chem.Mol] = []
    if etkdg_pool:
        emb_u = Chem.Mol(etkdg_pool[0], True)
        for m in etkdg_pool:
            emb_u.AddConformer(m.GetConformer(0), assignId=True)
        try:
            uff_res = AllChem.UFFOptimizeMoleculeConfs(
                emb_u, numThreads=1, maxIters=int(cfg.uff_max_iters)
            )
        except Exception:
            uff_res = [(1, float("inf")) for _ in range(emb_u.GetNumConformers())]
        uff_order = sorted(
            range(len(uff_res)),
            key=lambda i: (float(uff_res[i][1]) if math.isfinite(float(uff_res[i][1])) else float("inf"), i),
        )
        uff_heavy: list[Chem.Mol] = []
        for pos in uff_order:
            cand = Chem.Mol(emb_u, True)
            cand.AddConformer(emb_u.GetConformer(pos), assignId=True)
            cand_h = Chem.RemoveHs(cand)
            if all(
                float(
                    rdMolAlign.GetBestRMS(
                        Chem.Mol(cand_h), Chem.Mol(prev), maxMatches=MAX_RMS_MATCHES
                    )
                )
                >= rmsd_pred
                for prev in uff_heavy
            ):
                if stereo_smiles(cand) == expected_stereo:
                    bank_uff.append(cand)
                    uff_heavy.append(cand_h)
                    if len(bank_uff) >= k_need:
                        break
    t_uff = time.perf_counter() - t3

    # ------------------------------------------------------------------
    # 4 & 5. De novo CONFORGE (E <= 20, minRMSD = RMSD_pred) -> Esort & Smart_MaxMin
    # ------------------------------------------------------------------
    cf_mols, cf_energies, cf_status, t_cf = _conforge_generate(smi, rmsd_pred)
    # Verify stereochemistry on CONFORGE top-50 (fast check only on kept pool)
    if cf_mols:
        kept_cf: list[Chem.Mol] = []
        kept_e: list[float] = []
        for m, e in zip(cf_mols[:50], cf_energies[:50]):
            if stereo_smiles(m) == expected_stereo:
                kept_cf.append(m)
                kept_e.append(e)
        cf_mols = kept_cf + cf_mols[50:]
        cf_energies = kept_e + cf_energies[50:]
    bank_cf_esort = cf_mols[:k_need]

    bank_cf_e5: list[Chem.Mol] = []
    bank_cf_smart: list[Chem.Mol] = []
    bank_cf_auto: list[Chem.Mol] = []
    if cf_mols:
        if len(cf_mols) == 1:
            bank_cf_e5 = [cf_mols[0]]
            bank_cf_smart = [cf_mols[0]]
            bank_cf_auto = [cf_mols[0]]
        else:
            e_min = min(cf_energies)
            # Restrict MaxMin pool to top-50 lowest-energy CONFORGE poses for clean speed
            cap_pool = min(len(cf_mols), 50)
            cf_stack = _build_heavy_stack(cf_mols[:cap_pool])
            _, rmsd_mat_cf = _pairwise_rmsd_condensed(cf_stack)

            def _smart_window_order(max_de: float) -> list[int]:
                win = [i for i in range(cap_pool) if cf_energies[i] - e_min <= max_de]
                if not win:
                    win = [0]
                chosen_i = _select_maxmin_order(rmsd_mat_cf, win, k_need)
                if len(chosen_i) < min(k_need, cap_pool):
                    rem = [i for i in range(cap_pool) if i not in chosen_i]
                    while rem and len(chosen_i) < min(k_need, cap_pool):
                        nxt = max(
                            rem,
                            key=lambda r: (
                                min(float(rmsd_mat_cf[r, c]) for c in chosen_i),
                                -r,
                            ),
                        )
                        chosen_i.append(nxt)
                        rem.remove(nxt)
                return chosen_i

            bank_cf_e5 = [cf_mols[i] for i in _smart_window_order(cfg.conforge_smart_e5_window)]
            bank_cf_smart = [cf_mols[i] for i in _smart_window_order(cfg.conforge_smart_window)]

            # Natural self-sized CONFORGE Smart Auto: stop adding inside dE <= 10 kcal/mol
            # once no distinct basin lies >= 1.5 * RMSD_pred away (capped at K <= 8).
            win10 = [
                i
                for i in range(cap_pool)
                if cf_energies[i] - e_min <= cfg.conforge_smart_window
            ] or [0]
            auto_idx = _select_maxmin_order(
                rmsd_mat_cf,
                win10,
                k_max=8,
                stop_min_dist=1.5 * rmsd_pred,
            )
            bank_cf_auto = [cf_mols[i] for i in auto_idx]

    # ------------------------------------------------------------------
    # Evaluate exact crystal RMSD at K=1, K=2, K=4, K_cov70, K_cov85
    # ------------------------------------------------------------------
    banks_map: dict[str, list[Chem.Mol]] = {
        "ETKDG_Butina": bank_butina,
        "ETKDG_PopMaxMin": bank_pop_maxmin,
        "ETKDG_SP_NoEstat": bank_sp_noestat,
        "ETKDG_Random": bank_random,
        "ETKDG_UFF_RMSD": bank_uff,
        "CONFORGE_Esort": bank_cf_esort,
        "CONFORGE_Smart_E5": bank_cf_e5,
        "CONFORGE_Smart_MaxMin": bank_cf_smart,
    }
    budget_k: dict[str, int] = {
        "k1": 1,
        "k2": 2,
        "k4": 4,
        "cov70": k_cov70,
        "cov85": k_cov85,
    }

    row: dict[str, Any] = {
        "idx": idx,
        "name": name,
        "ok": True,
        "smiles": smi,
        "nha": nha,
        "rot_bonds": rot_b,
        "flex_bin": flex_bin,
        "rmsd_pred": rmsd_pred,
        "etkdg_pool_n": len(etkdg_pool),
        "etkdg_rand_fallback": int(etkdg_used_rand_fallback),
        "etkdg_n_clusters": len(clusters),
        "k_cov70_raw": k_cov70_raw,
        "k_cov85_raw": k_cov85_raw,
        "k_cov70": k_cov70,
        "k_cov85": k_cov85,
        "conforge_n_total": len(cf_mols),
        "conforge_status": cf_status,
        "t_etkdg_s": round(t_etkdg, 4),
        "t_butina_s": round(t_butina, 4),
        "t_sp_s": round(t_sp, 4),
        "t_random_s": round(t_random, 4),
        "t_uff_s": round(t_uff, 4),
        "t_conforge_s": round(t_cf, 4),
    }

    rms_cache: dict[int, float] = {}
    for m_name, bank in banks_map.items():
        for b_name, k_val in budget_k.items():
            sub = bank[:k_val]
            row[f"{m_name}_{b_name}_rmsd"] = _min_rmsd_to_crystal(crys_nh, sub, rms_cache)
            row[f"{m_name}_{b_name}_keff"] = len(sub)

    row["CONFORGE_Smart_Auto_rmsd"] = _min_rmsd_to_crystal(crys_nh, bank_cf_auto, rms_cache)
    row["CONFORGE_Smart_Auto_keff"] = len(bank_cf_auto)
    row["CONFORGE_All_rmsd"] = _min_rmsd_to_crystal(crys_nh, cf_mols, rms_cache)
    row["CONFORGE_All_keff"] = len(cf_mols)
    return row


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value on finite paired differences."""
    both = np.isfinite(a) & np.isfinite(b)
    diff = a[both] - b[both]
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 10:
        return float("nan")
    return float(wilcoxon(nz).pvalue)


def _summarize_slice(df: pd.DataFrame, slice_label: str) -> list[dict[str, Any]]:
    """Aggregate crystal-RMSD recovery statistics across all methods and budgets."""
    rows: list[dict[str, Any]] = []
    rmsd_pred = df["rmsd_pred"].to_numpy(dtype=float)

    for b_name in BUDGETS:
        butina_vals = df[f"ETKDG_Butina_{b_name}_rmsd"].to_numpy(dtype=float)
        esort_vals = df[f"CONFORGE_Esort_{b_name}_rmsd"].to_numpy(dtype=float)
        for m_name in METHODS:
            vals = df[f"{m_name}_{b_name}_rmsd"].to_numpy(dtype=float)
            keff = df[f"{m_name}_{b_name}_keff"].to_numpy(dtype=float)
            valid = np.isfinite(vals)
            v = vals[valid]
            rp = rmsd_pred[valid]
            n_ok = int(valid.sum())

            rows.append(
                {
                    "slice": slice_label,
                    "budget": b_name,
                    "method": m_name,
                    "n_total": len(df),
                    "n_valid": n_ok,
                    "mean_k_eff": round(float(np.mean(keff)), 2) if len(keff) else 0.0,
                    "med_rmsd": round(float(np.median(v)), 3) if n_ok else float("nan"),
                    "mean_rmsd": round(float(np.mean(v)), 3) if n_ok else float("nan"),
                    "p90_rmsd": round(float(np.percentile(v, 90)), 3) if n_ok else float("nan"),
                    "pct_le_0_5": round(100.0 * float(np.mean(v <= 0.5)), 2) if n_ok else 0.0,
                    "pct_le_1_0": round(100.0 * float(np.mean(v <= 1.0)), 2) if n_ok else 0.0,
                    "pct_le_1_5": round(100.0 * float(np.mean(v <= 1.5)), 2) if n_ok else 0.0,
                    "pct_le_rmsd_pred": round(100.0 * float(np.mean(v <= rp)), 2) if n_ok else 0.0,
                    "p_vs_butina": (
                        _paired_wilcoxon_p(vals, butina_vals)
                        if m_name != "ETKDG_Butina"
                        else float("nan")
                    ),
                    "p_vs_cf_esort": (
                        _paired_wilcoxon_p(vals, esort_vals)
                        if m_name != "CONFORGE_Esort"
                        else float("nan")
                    ),
                }
            )

    # Natural adaptive CONFORGE_Smart_Auto and full CONFORGE_All reference rows
    for extra_col, label in (
        ("CONFORGE_Smart_Auto", "CONFORGE_Smart_Auto (dE<=10, >=1.5xRMSD_pred)"),
        ("CONFORGE_All", "CONFORGE_All (E<=20, minRMSD=RMSD_pred)"),
    ):
        vals = df[f"{extra_col}_rmsd"].to_numpy(dtype=float)
        keff = df[f"{extra_col}_keff"].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        v, rp = vals[valid], rmsd_pred[valid]
        n_ok = int(valid.sum())
        rows.append(
            {
                "slice": slice_label,
                "budget": "auto",
                "method": label,
                "n_total": len(df),
                "n_valid": n_ok,
                "mean_k_eff": round(float(np.mean(keff)), 2) if len(keff) else 0.0,
                "med_rmsd": round(float(np.median(v)), 3) if n_ok else float("nan"),
                "mean_rmsd": round(float(np.mean(v)), 3) if n_ok else float("nan"),
                "p90_rmsd": round(float(np.percentile(v, 90)), 3) if n_ok else float("nan"),
                "pct_le_0_5": round(100.0 * float(np.mean(v <= 0.5)), 2) if n_ok else 0.0,
                "pct_le_1_0": round(100.0 * float(np.mean(v <= 1.0)), 2) if n_ok else 0.0,
                "pct_le_1_5": round(100.0 * float(np.mean(v <= 1.5)), 2) if n_ok else 0.0,
                "pct_le_rmsd_pred": round(100.0 * float(np.mean(v <= rp)), 2) if n_ok else 0.0,
                "p_vs_butina": float("nan"),
                "p_vs_cf_esort": float("nan"),
            }
        )
    return rows


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "—"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def write_report(
    df: pd.DataFrame,
    overall: pd.DataFrame,
    by_flex: pd.DataFrame,
    cfg: BenchmarkConfig,
    wall_s: float,
    out_md: Path,
) -> None:
    """Write human-readable pedagogical Markdown report for the Platinum Diverse benchmark."""
    n_tot = len(df)
    n_rigid = int((df["flex_bin"] == "rigid_0_2").sum())
    n_mid = int((df["flex_bin"] == "intermediate_3_6").sum())
    n_flex = int((df["flex_bin"] == "flexible_7plus").sum())
    t_etk = float(df["t_etkdg_s"].mean() + df["t_butina_s"].mean())
    t_uff = float(df["t_etkdg_s"].mean() + df["t_uff_s"].mean())
    t_cf = float(df["t_conforge_s"].mean())
    cf_ok_pct = 100.0 * float((df["conforge_n_total"] > 0).mean())
    etk_ok_pct = 100.0 * float((df["etkdg_pool_n"] > 0).mean())

    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Bioactive Crystal Pose Recovery in Tiny Reference Banks (Platinum Diverse 2017, N = {n_tot:,})",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **Wall time:** `{wall_s / 60:.2f} min` (`M = {cfg.m_pool}` unpruned `ETKDGv3`, `CONFORGE E <= {cfg.conforge_energy_window:.0f} kcal/mol`, `minRMSD = RMSD_pred`, adaptive `K` cap `{cfg.adaptive_k_cap}`)",
        f"- **Dataset:** Official **Platinum Diverse 2017** high-resolution protein-bound PDB crystal ligands (`{n_tot:,}` molecules: `{n_rigid}` rigid `RotB <= 2`, `{n_mid}` intermediate `3..6`, `{n_flex}` flexible `>= 7`). Zero coordinate leakage: every ligand is reconstructed strictly from its canonical isomeric SMILES.",
        "- **What literature already covers vs. what this benchmark adds:**",
        "  - **Published Platinum Diverse 2017 (`N = 2,859`) large-ensemble anchors — Seidel et al. (2023, Tables 2–4):**",
        "    - `CONFORGE Systematic Best`: `@50` mean `0.67 Å`, med `0.49 Å`, `<=0.5 Å: 51.6%`, `<=1.0 Å: 79.2%`, `0` fails (`00:08:56` 1-core); `@250` mean `0.55 Å`, med `0.41 Å`, `<=0.5 Å: 59.7%`, `<=1.0 Å: 86.8%` (`00:20:06`).",
        "    - `CONFORGE Systematic Default`: `@50` mean `0.68 Å`, med `0.55 Å`, `<=0.5 Å: 44.6%`, `<=1.0 Å: 80.5%`, `0` fails (`00:05:21` 1-core); `@250` mean `0.61 Å`, med `0.52 Å`, `<=0.5 Å: 47.5%`, `<=1.0 Å: 85.8%` (`00:12:49`).",
        "    - `RDKit ETKDGv3 UF` (UFF): `@50` mean `0.71 Å`, med `0.59 Å`, `<=0.5 Å: 40.9%`, `<=1.0 Å: 75.7%`, `1` fail (`04:36:43` 1-core); `@250` mean `0.60 Å`, med `0.52 Å`, `<=0.5 Å: 47.6%`, `<=1.0 Å: 84.9%` (`22:48:01`).",
        "    - `RDKit ETKDGv3 MF` (MMFF94): `@50` mean `0.74 Å`, med `0.63 Å`, `<=0.5 Å: 39.8%`, `<=1.0 Å: 73.8%`, `1` fail (`05:09:01` 1-core); `@250` mean `0.63 Å`, med `0.53 Å`, `<=0.5 Å: 46.7%`, `<=1.0 Å: 83.6%` (`25:44:29`).",
        "    - `OMEGA` (Friedrich et al. 2017 via Seidel Table 2/4): `@50` mean `0.67 Å`, med `0.51 Å`, `<=0.5 Å: 49%`, `<=1.0 Å: 80%`; `@250` mean `0.57 Å`, med `0.46 Å`, `<=0.5 Å: 56%`, `<=1.0 Å: 87%`.",
        "  - **McNutt et al. (2023, Fig. 6):** On Platinum 2017 selecting `K = 25` from `250` `ETKDGv3+UFF` poses, energy+`1.0 Å` RMSD pruning hits `72.7% <= 1.0 Å` vs `67.8%` unbiased and `57.6%` lowest-energy-only.",
        "  - **Gap filled here:** Neither paper tested **tiny receptor-free RL reference banks (`K = 1, 2, 4`, and `ETKDGv3` Taylor–Butina `70%` / `85%` space coverage with matched-`K` budgets)** across `ETKDG_Butina`, `ETKDG_PopMaxMin`, `ETKDG_SP_NoEstat`, `ETKDG_Random`, `ETKDG_UFF_RMSD`, `CONFORGE_Esort`, `CONFORGE_Smart_E5`, and `CONFORGE_Smart_MaxMin`.",
        f"- **Success rate & mean CPU time / molecule:** `ETKDGv3` `{etk_ok_pct:.2f}%` (`{t_etk:.2f} s/mol` incl. Butina; `ETKDG+UFF` `{t_uff:.2f} s/mol`), **`CONFORGE` `{cf_ok_pct:.2f}%` (`{t_cf:.2f} s/mol`)**.",
        "",
        "## 1. Overall Bioactive Crystal Pose Recovery (`All Molecules`)",
        "",
        "Every method is evaluated on the **exact same `K` budget per molecule** (`k1 = 1`, `k2 = 2`, `k4 = 4`, `cov70` = `K` covering `>= 70%` of `ETKDGv3` Butina space [capped `<= 10`], `cov85` = `>= 85%` [capped `<= 10`]). Paired two-sided Wilcoxon signed-rank `p`-values test crystal RMSD differences against `ETKDG_Butina` and `CONFORGE_Esort`.",
        "",
    ]

    for b_name, title in (
        ("k1", "Single Reference (`K = 1`)"),
        ("k2", "Two References (`K = 2`)"),
        ("k4", "Four References (`K = 4` — Thesis Default)"),
        ("cov70", "Adaptive `70%` ETKDG Space Coverage (Matched `K` per Molecule)"),
        ("cov85", "Adaptive `85%` ETKDG Space Coverage (Matched `K` per Molecule)"),
        ("auto", "CONFORGE Natural Self-Sized Reference Sets"),
    ):
        sub = overall[overall["budget"] == b_name]
        lines.extend(
            [
                f"### {title}",
                "",
                "| Method | `n_valid` | Mean `K_eff` | Median RMSD | Mean RMSD | `p90` RMSD | `<= 0.5 Å` | `<= 1.0 Å` | `<= 1.5 Å` | `<= RMSD_pred` | `p` vs `Butina` | `p` vs `CF_Esort` |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['method']}` | `{int(r['n_valid'])}` | `{r['mean_k_eff']:.2f}` | "
                f"**`{r['med_rmsd']:.3f} Å`** | `{r['mean_rmsd']:.3f} Å` | `{r['p90_rmsd']:.3f} Å` | "
                f"`{r['pct_le_0_5']:.1f}%` | **`{r['pct_le_1_0']:.1f}%`** | `{r['pct_le_1_5']:.1f}%` | "
                f"`{r['pct_le_rmsd_pred']:.1f}%` | `{_fmt_p(float(r['p_vs_butina']))}` | `{_fmt_p(float(r['p_vs_cf_esort']))}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Breakdown by Flexibility Tier (`K = 1`, `K = 4`, and Matched `cov85`)",
            "",
            "| Tier | Budget | Method | Mean `K_eff` | Median RMSD | `<= 0.5 Å` | `<= 1.0 Å` | `<= RMSD_pred` |",
            "|:---|:---|:---|---:|---:|---:|---:|---:|",
        ]
    )
    for tier, _, _ in FLEX_BINS:
        for b_name in ("k1", "k4", "cov85"):
            sub = by_flex[(by_flex["slice"] == tier) & (by_flex["budget"] == b_name)]
            for _, r in sub.iterrows():
                lines.append(
                    f"| `{tier}` | `{b_name}` | `{r['method']}` | `{r['mean_k_eff']:.2f}` | "
                    f"`{r['med_rmsd']:.3f} Å` | `{r['pct_le_0_5']:.1f}%` | `{r['pct_le_1_0']:.1f}%` | `{r['pct_le_rmsd_pred']:.1f}%` |"
                )

    lines.extend(
        [
            "",
            "## 3. Adaptive `K` Distribution (`ETKDGv3` Space Coverage vs. `CONFORGE_Smart_Auto`)",
            "",
            f"- Uncapped `ETKDGv3` Butina clusters needed for `70%` coverage: median `{df['k_cov70_raw'].median():.1f}`, mean `{df['k_cov70_raw'].mean():.2f}`, p90 `{np.percentile(df['k_cov70_raw'], 90):.1f}` (capped `<= {cfg.adaptive_k_cap}`: mean `{df['k_cov70'].mean():.2f}`).",
            f"- Uncapped `ETKDGv3` Butina clusters needed for `85%` coverage: median `{df['k_cov85_raw'].median():.1f}`, mean `{df['k_cov85_raw'].mean():.2f}`, p90 `{np.percentile(df['k_cov85_raw'], 90):.1f}` (capped `<= {cfg.adaptive_k_cap}`: mean `{df['k_cov85'].mean():.2f}`).",
            f"- `CONFORGE_Smart_Auto` (`dE <= {cfg.conforge_smart_window:.0f} kcal/mol`, stop when max-min `< 1.5 * RMSD_pred`, `K <= 8`): median `{df['CONFORGE_Smart_Auto_keff'].median():.1f}`, mean `{df['CONFORGE_Smart_Auto_keff'].mean():.2f}`.",
            "",
        ]
    )
    atomic_write_text(out_md, "\n".join(lines))


def run_benchmark(cfg: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the full Platinum Diverse 2017 benchmark and save TSV/JSON/MD outputs."""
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
    logger.info(
        f"Launching Platinum Diverse reference-selection benchmark on N={len(raw_items)} "
        f"PDB crystal ligands ({workers} workers, M={cfg.m_pool})"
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
                if done % 100 == 0 or done == len(tasks):
                    el = time.perf_counter() - t_start
                    rate = done / max(el, 1e-6)
                    eta = (len(tasks) - done) / max(rate, 1e-6)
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
    overall_rows = _summarize_slice(df, "all")
    flex_rows: list[dict[str, Any]] = []
    for tier, _, _ in FLEX_BINS:
        sub_df = df[df["flex_bin"] == tier]
        if len(sub_df):
            flex_rows.extend(_summarize_slice(sub_df, tier))

    overall_df = pd.DataFrame(overall_rows)
    flex_df = pd.DataFrame(flex_rows)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.out_dir / "per_molecule_results.tsv", sep="\t", index=False)
    overall_df.to_csv(cfg.out_dir / "summary_overall.tsv", sep="\t", index=False)
    flex_df.to_csv(cfg.out_dir / "summary_by_flexibility.tsv", sep="\t", index=False)
    atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "n_molecules": len(df),
                "wall_s": round(wall_s, 2),
                "workers": workers,
                "m_pool": cfg.m_pool,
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
    """CLI entry point for the Platinum Diverse 2017 reference-selection benchmark."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF, help="Platinum Diverse SDF.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--m-pool", type=int, default=50, help="Unpruned ETKDGv3 pool size M.")
    parser.add_argument("--limit", type=int, default=0, help="Subsample N ligands (0 = all 2,859).")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Worker processes (-1 = auto).")
    args = parser.parse_args(argv)

    cfg = BenchmarkConfig(
        sdf_path=args.sdf,
        out_dir=args.out_dir,
        m_pool=args.m_pool,
        limit=args.limit,
        n_jobs=args.n_jobs,
    )
    _, overall_df, _ = run_benchmark(cfg)
    for b_name in ("k1", "k4", "cov70", "cov85", "auto"):
        print(f"\n=== {b_name.upper()} ===")
        sub = overall_df[overall_df["budget"] == b_name][
            ["method", "mean_k_eff", "med_rmsd", "mean_rmsd", "pct_le_0_5", "pct_le_1_0", "pct_le_rmsd_pred"]
        ]
        print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
