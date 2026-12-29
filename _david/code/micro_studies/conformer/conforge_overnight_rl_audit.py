"""Overnight local closed-loop RL verification of ``CONFORGE`` (``CF_Best x CF_Best``).

Uses a lightweight stdlib-only outer orchestrator (~25 MiB RSS) that launches each phase in an
isolated subprocess with ``DRUGEX_MP_CONTEXT=forkserver`` and single-threaded BLAS/OpenMP so
no process ever calls ``fork()`` after multi-threaded PyTorch/OpenBLAS/CDPKit initialization
and every phase releases 100% of its heap back to WSL2 on exit.

Tests the two residual production risks flagged by both Round-6 advocates before committing
MetaCentrum compute:

1. **Worker RAM & runtime stability (``FragmentConformerCache``):**
   Polls Linux ``/proc/<pid>/smaps_rollup`` (true physical ``Pss``) and ``/proc/<pid>/status``
   (``VmRSS``) across the RL parent and worker tree every 10 s throughout a full multi-epoch
   RL run, plus logs CDPKit ``ReturnCode``, zero-conformer failure rate, timeout rate, and
   ``_score_cache`` hits/misses.
2. **Closed-loop clash/strain hacking & 3-ruler transferability:**
   Audits ``prior.tsv`` vs. ``final_desired_ratio_at_stop.tsv`` (random valid RL molecules and
   Top-100 Desired leads) with exact ``_prep_smiles_batch`` parity (``max_heavy_atoms=45``,
   ``max_rotatable_bonds=15``, ``CANONICALIZE_TAUTOMER=True``):
   - Ensemble AND ROCS-winning-pose heavy-atom (``< 0.70``) and all-atom (``< 0.70``, ``< 0.78``)
     nonbonded steric clashes on BOTH ``CONFORGE`` and ``ETKDGv3`` poses (two-sided Fisher test).
   - Same-stereoisomer conformational strain under RDKit ``MMFF94s(D=78.4)`` (never comparing
     across diastereomers): local relaxation ``dE`` / heavy-atom drift RMSD and relative internal
     strain ``dE_strain`` vs. the winning stereoisomer's own lowest-energy ensemble conformers.
   - Symmetric **3-ruler 3D ROCS cross-evaluation** (``CONFORGE`` vs. pure ``ETKDGv3`` vs.
     ``MMFF94s(D=78.4)`` across ALL enumerated stereoisomers) proving whether RL gains transfer
     across independent conformer engines.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Pin BLAS/OpenMP/MP context BEFORE any child or worker imports numpy/torch/CDPL.
_SAFE_ENV_DEFAULTS: dict[str, str] = {
    "DRUGEX_MP_CONTEXT": "forkserver",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
    "DRUGEX_SCORE_MOL_TIMEOUT": "600",
    "DRUGEX_PRIOR_CACHE": "off",
    "PYTHONUNBUFFERED": "1",
}

PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "conforge_overnight_rl_audit"

logger = logging.getLogger("conforge_overnight_audit")


@dataclass(frozen=True)
class AuditConfig:
    """Settings for the closed-loop RL + geometry/3-ruler/PSS verification."""

    out_dir: Path = OUT_DIR
    epochs: int = 20
    min_epochs: int = 20
    patience: int = 20
    n_prior: int = 500
    n_samples: int = 300
    n_final: int = 500
    batch_size: int = 64
    max_conformers: int = 20
    max_isomers: int = 4
    monitor_sample_size: int = 250
    seed: int = 42
    n_jobs: int = 4
    audit_n_prior: int = 120
    audit_n_rl_all: int = 120
    audit_n_rl_top: int = 100
    audit_c_per_iso: int = 10
    include_etkdg_control: bool = False


# --------------------------------------------------------------------------------------
# Linux /proc PSS + RSS sampler for parent + multiprocessing worker tree (stdlib only)
# --------------------------------------------------------------------------------------


def _read_proc_mem_mb(pid: int) -> tuple[float, float]:
    """Return ``(pss_mb, rss_mb)`` for ``pid`` (falling back to ``rss`` if ``smaps_rollup`` unreadable)."""
    rss_mb = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_mb = int(parts[1]) / 1024.0
                break
    except OSError:
        return 0.0, 0.0
    pss_mb = rss_mb
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Pss:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    pss_mb = int(parts[1]) / 1024.0
                break
    except OSError:
        pass
    return pss_mb, rss_mb


def _child_pids(pid: int) -> list[int]:
    """Recursively enumerate all descendant PIDs of ``pid`` via ``/proc/<pid>/task/*/children``."""
    seen: set[int] = set()
    stack = [pid]
    while stack:
        cur = stack.pop()
        task_dir = Path(f"/proc/{cur}/task")
        if not task_dir.is_dir():
            continue
        for child_file in task_dir.glob("*/children"):
            try:
                raw = child_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            for tok in raw.split():
                if tok.isdigit():
                    cid = int(tok)
                    if cid not in seen and cid != pid:
                        seen.add(cid)
                        stack.append(cid)
    return sorted(seen)


class _ProcessTreeMemWatcher:
    """Background watcher polling parent + worker tree PSS and RSS every ``interval_s`` seconds."""

    def __init__(self, pid: int, out_tsv: Path, interval_s: float = 10.0) -> None:
        self.pid = int(pid)
        self.out_tsv = out_tsv
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self.rows: list[dict[str, float | int]] = []
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.out_tsv.parent.mkdir(parents=True, exist_ok=True)
        self.out_tsv.write_text(
            "elapsed_s\tparent_pss_mb\tparent_rss_mb\tn_children\t"
            "workers_sum_pss_mb\tworkers_max_rss_mb\ttotal_pss_mb\ttotal_rss_mb\n",
            encoding="utf-8",
        )
        self._thread.start()

    def _sample_once(self) -> None:
        p_pss, p_rss = _read_proc_mem_mb(self.pid)
        if p_rss <= 0.0:
            return
        kids = _child_pids(self.pid)
        kid_mem = [m for m in (_read_proc_mem_mb(k) for k in kids) if m[1] > 0.0]
        # Exclude tiny forkserver/resource_tracker helper processes (< 80 MiB) from worker max/drift
        heavy_kids = [m for m in kid_mem if m[1] >= 80.0]
        w_sum_pss = sum(m[0] for m in kid_mem)
        w_sum_rss = sum(m[1] for m in kid_mem)
        w_max_rss = max((m[1] for m in heavy_kids), default=max((m[1] for m in kid_mem), default=0.0))
        row: dict[str, float | int] = {
            "elapsed_s": round(time.monotonic() - self._t0, 1),
            "parent_pss_mb": round(p_pss, 1),
            "parent_rss_mb": round(p_rss, 1),
            "n_children": len(kid_mem),
            "n_heavy_workers": len(heavy_kids),
            "workers_sum_pss_mb": round(w_sum_pss, 1),
            "workers_max_rss_mb": round(w_max_rss, 1),
            "total_pss_mb": round(p_pss + w_sum_pss, 1),
            "total_rss_mb": round(p_rss + w_sum_rss, 1),
        }
        self.rows.append(row)
        with self.out_tsv.open("a", encoding="utf-8") as fh:
            fh.write(
                f"{row['elapsed_s']}\t{row['parent_pss_mb']}\t{row['parent_rss_mb']}\t"
                f"{row['n_children']}\t{row['workers_sum_pss_mb']}\t{row['workers_max_rss_mb']}\t"
                f"{row['total_pss_mb']}\t{row['total_rss_mb']}\n"
            )

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        if not self.rows:
            return {
                "samples": 0,
                "parent_max_rss_mb": 0.0,
                "worker_max_rss_mb": 0.0,
                "total_max_pss_mb": 0.0,
                "total_max_rss_mb": 0.0,
                "worker_early_med_mb": 0.0,
                "worker_late_med_mb": 0.0,
                "worker_drift_mb": 0.0,
            }
        w_active = sorted(
            [
                (float(r["elapsed_s"]), float(r["workers_max_rss_mb"]))
                for r in self.rows
                if int(r.get("n_heavy_workers", 0)) > 0
            ]
        )
        vals = [v for _, v in w_active]
        if len(vals) >= 6:
            q = max(2, len(vals) // 4)
            early_med = sorted(vals[:q])[q // 2]
            late_med = sorted(vals[-q:])[q // 2]
        elif vals:
            early_med, late_med = vals[0], vals[-1]
        else:
            early_med = late_med = 0.0
        return {
            "samples": len(self.rows),
            "parent_max_rss_mb": round(max(float(r["parent_rss_mb"]) for r in self.rows), 1),
            "worker_max_rss_mb": round(max(float(r["workers_max_rss_mb"]) for r in self.rows), 1),
            "total_max_pss_mb": round(max(float(r["total_pss_mb"]) for r in self.rows), 1),
            "total_max_rss_mb": round(max(float(r["total_rss_mb"]) for r in self.rows), 1),
            "worker_early_med_mb": round(early_med, 1),
            "worker_late_med_mb": round(late_med, 1),
            "worker_drift_mb": round(late_med - early_med, 1),
        }


def _safe_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(_SAFE_ENV_DEFAULTS)
    return env


def _run_local_rl(
    cfg: AuditConfig,
    *,
    label: str,
    conformer_engine: str,
    reference_selection: str,
) -> tuple[Path, dict[str, Any], float]:
    """Execute one real local ``python -m _david.code.rl`` run safely under ``forkserver``."""
    out_root = cfg.out_dir / f"runs_{label}"
    out_root.mkdir(parents=True, exist_ok=True)
    before_dirs = {p.name for p in out_root.iterdir() if p.is_dir()}
    rss_tsv = cfg.out_dir / f"rss_timeline_{label}.tsv"
    log_path = cfg.out_dir / f"rl_stdout_{label}.log"

    cmd = [
        sys.executable,
        "-m",
        "_david.code.rl",
        "--tag",
        f"overnight_{label}",
        "--set",
        f"conformer_engine={conformer_engine}",
        "--set",
        f"reference_selection={reference_selection}",
        "--set",
        f"epochs={cfg.epochs}",
        "--set",
        f"min_epochs={cfg.min_epochs}",
        "--set",
        f"patience={cfg.patience}",
        "--set",
        f"n_prior={cfg.n_prior}",
        "--set",
        f"n_samples={cfg.n_samples}",
        "--set",
        f"n_final={cfg.n_final}",
        "--set",
        f"batch_size={cfg.batch_size}",
        "--set",
        f"max_conformers={cfg.max_conformers}",
        "--set",
        f"max_isomers={cfg.max_isomers}",
        "--set",
        f"monitor_sample_size={cfg.monitor_sample_size}",
        "--set",
        f"seed={cfg.seed}",
        "--set",
        f"n_jobs={cfg.n_jobs}",
        "--set",
        f"output_root={out_root}",
    ]

    logger.info(
        f"Launching local RL [{label}]: engine={conformer_engine} sel={reference_selection or 'auto'} "
        f"epochs={cfg.epochs} n_prior={cfg.n_prior} n_samples={cfg.n_samples} n_final={cfg.n_final} "
        f"C={cfg.max_conformers} n_jobs={cfg.n_jobs} mp=forkserver"
    )
    t0 = time.perf_counter()
    watcher: _ProcessTreeMemWatcher | None = None
    proc: subprocess.Popen[str] | None = None
    rss_summary: dict[str, Any] = {}
    with log_path.open("w", encoding="utf-8") as log_fh:
        try:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=_safe_subprocess_env())
            watcher = _ProcessTreeMemWatcher(proc.pid, rss_tsv, interval_s=10.0)
            watcher.start()
            ret = proc.wait()
        except BaseException:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            raise
        finally:
            if watcher is not None:
                rss_summary = watcher.stop()
    wall_s = time.perf_counter() - t0
    if ret != 0:
        raise RuntimeError(f"local RL [{label}] exited with code {ret}; inspect {log_path}")

    new_dirs = sorted(
        (p for p in out_root.iterdir() if p.is_dir() and p.name not in before_dirs),
        key=lambda p: p.stat().st_mtime,
    )
    if not new_dirs:
        raise RuntimeError(f"no new run directory found under {out_root}")
    run_dir = new_dirs[-1]
    logger.info(
        f"Completed local RL [{label}] in {wall_s / 60:.1f} min -> {run_dir} "
        f"| PSS peak={rss_summary['total_max_pss_mb']} MB, "
        f"worker RSS={rss_summary['worker_early_med_mb']}->{rss_summary['worker_late_med_mb']} MB "
        f"(drift={rss_summary['worker_drift_mb']:+.1f} MB)"
    )
    return run_dir, rss_summary, wall_s


# --------------------------------------------------------------------------------------
# Isolated Phase-2 audit subprocess (all heavy RDKit/CDPKit/Torch imports stay inside!)
# --------------------------------------------------------------------------------------

_A_CG: Any = None
_A_CBASE: Any = None
_A_CCHEM: Any = None
_A_CONFGEN: Any = None
_A_REFS: dict[str, tuple[list[Any], list[list[tuple[Any, float, float]]]]] = {}


def _nonbonded_clash_ratios(mol: Any) -> tuple[float, float]:
    """Return ``(min_all_atom_ratio, min_heavy_atom_ratio)`` of ``d / (R_vdW_i + R_vdW_j)`` for >= 1-4 pairs."""
    import numpy as np
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    if n < 2 or mol.GetNumConformers() == 0:
        return 2.0, 2.0
    pos = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64)
    z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)], dtype=int)
    r_vdw = np.array([pt.GetRvdw(int(zi)) for zi in z], dtype=np.float64)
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


def _mmff94s_d78_relax(mol: Any, max_iters: int = 300) -> tuple[Any, float, float, float]:
    """Locally relax one conformer in ``MMFF94s(D=78.4)``; return ``(relaxed, e0, e1, heavy_rmsd)``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    work = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if props is None:
        return work, float("nan"), float("nan"), float("nan")
    props.SetMMFFDielectricConstant(78.4)
    props.SetMMFFDielectricModel(1)
    ff = AllChem.MMFFGetMoleculeForceField(work, props, confId=0)
    if ff is None:
        return work, float("nan"), float("nan"), float("nan")
    e0 = float(ff.CalcEnergy())
    ff.Minimize(maxIts=max_iters)
    e1 = float(ff.CalcEnergy())
    rmsd = float(rdMolAlign.GetBestRMS(Chem.RemoveHs(Chem.Mol(work)), Chem.RemoveHs(Chem.Mol(mol))))
    return work, e0, e1, rmsd


def _init_audit_worker(ref_blocks: dict[str, list[str]]) -> None:
    global _A_CG, _A_CBASE, _A_CCHEM, _A_CONFGEN, _A_REFS
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen
    from rdkit import Chem, RDLogger

    from _david.code.rl.config import (
        CONFORGE_CAND_ENERGY_WINDOW,
        CONFORGE_CAND_MIN_RMSD,
        CONFORGE_SAMPLE_ANGLE_TOL_RANGES,
    )
    from _david.code.rl.scorers.rocs import _prepare_ref_mol_no_norm

    RDLogger.DisableLog("rdApp.*")
    _A_CBASE, _A_CCHEM, _A_CONFGEN = CBase, CChem, ConfGen
    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = bool(CONFORGE_SAMPLE_ANGLE_TOL_RANGES)
    s.minRMSD = float(CONFORGE_CAND_MIN_RMSD)
    s.energyWindow = float(CONFORGE_CAND_ENERGY_WINDOW)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = 20_000
    _A_CG = cg

    _A_REFS = {}
    for key, blocks in ref_blocks.items():
        mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in blocks]
        preps = [_prepare_ref_mol_no_norm(m, True, False, "fdef") for m in mols]
        _A_REFS[key] = (mols, preps)


def _prep_isomers_like_rl(smi: str, max_iso: int) -> list[Any]:
    """Exact ``_prep_smiles_batch`` parity: heavy/rotb filters, tautomer canon, deterministic stereo."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    from _david.code.rl.config import CANONICALIZE_TAUTOMER
    from drugex.training.scorers.conformer_generators import _RDKIT_TAUTOMER_ENUMERATOR

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    if rdMolDescriptors.CalcNumHeavyAtoms(mol) > 45 or rdMolDescriptors.CalcNumRotatableBonds(mol) > 15:
        return []
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(mol)
            if canon is not None:
                mol = canon
        except Exception:
            pass
    opts = StereoEnumerationOptions()
    opts.maxIsomers = int(max_iso)
    opts.onlyUnassigned = True
    opts.tryEmbedding = False
    opts.rand = 0xC0FFEE
    return list(EnumerateStereoisomers(mol, options=opts)) or [mol]


def _best_rocs_and_idx(
    grouped: list[tuple[int, Any]], ruler_key: str
) -> tuple[float, int]:
    """Return ``(best_combo_fdef, winning_flat_index)`` across ``(iso_idx, mol)`` pairs."""
    from _david.code.rl.scorers.rocs import _prepare_query_mol_fixed, pair_scores

    if not grouped or ruler_key not in _A_REFS:
        return 0.0, -1
    ref_mols, ref_preps = _A_REFS[ruler_key]
    best = 0.0
    best_i = -1
    for ci, (_, cm) in enumerate(grouped):
        pq = _prepare_query_mol_fixed(cm, True, False, "fdef", False)
        if not pq:
            continue
        for rm, rp in zip(ref_mols, ref_preps):
            st, ct, _, _ = pair_scores(
                cm, rm, opt_param=0.5, use_colors=True, color_ff="fdef",
                _prepared_query=pq, _prepared_ref=rp,
            )
            if st + ct > best:
                best = float(st + ct)
                best_i = ci
    return best, best_i


def _gen_conforge_grouped(
    isos: list[Any], max_c: int
) -> tuple[list[tuple[int, Any]], bool]:
    """Generate ``(iso_idx, mol)`` CONFORGE Systematic Best conformers with exception/timeout guards."""
    from rdkit import Chem

    _A_CG.settings.maxNumOutputConformers = int(max_c)
    timeout_codes = {int(_A_CONFGEN.ReturnCode.TIMEOUT)}
    if hasattr(_A_CONFGEN.ReturnCode, "FRAGMENT_CONF_GEN_TIMEOUT"):
        timeout_codes.add(int(_A_CONFGEN.ReturnCode.FRAGMENT_CONF_GEN_TIMEOUT))
    out: list[tuple[int, Any]] = []
    any_to = False
    for iso_idx, iso in enumerate(isos):
        try:
            cmol = _A_CCHEM.BasicMolecule()
            if not _A_CCHEM.parseSMILES(Chem.MolToSmiles(iso, isomericSmiles=True), cmol):
                continue
            _A_CONFGEN.prepareForConformerGeneration(cmol)
            st = int(_A_CG.generate(cmol))
            if st in timeout_codes:
                any_to = True
                continue
            if int(_A_CG.getNumConformers()) <= 0:
                continue
            _A_CG.setConformers(cmol)
            oss = _A_CBASE.StringIOStream()
            w = _A_CCHEM.SDFMolecularGraphWriter(oss)
            _A_CCHEM.setMultiConfExportParameter(w, True)
            _A_CCHEM.setCoordinatesDimensionParameter(w, 3)
            w.write(cmol)
            w.close()
            sup = Chem.SDMolSupplier()
            sup.SetData(oss.getvalue(), removeHs=False, sanitize=True)
            kept = 0
            for m in sup:
                if m is None:
                    continue
                out.append((iso_idx, m))
                kept += 1
                if kept >= max_c:
                    break
        except Exception:
            continue
    return out, any_to


def _gen_etkdg_grouped(isos: list[Any], max_c: int) -> list[tuple[int, Any]]:
    """Generate ``(iso_idx, mol)`` pure ETKDGv3 conformers matching production ``_embed_one_isomer_mols``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    out: list[tuple[int, Any]] = []
    for iso_idx, iso in enumerate(isos):
        iso_h = Chem.AddHs(Chem.Mol(iso))
        p = AllChem.ETKDGv3()
        p.randomSeed = 0xC0FFEE
        p.numThreads = 1
        p.pruneRmsThresh = 0.5
        p.timeout = 20
        try:
            cids = [cid for cid in AllChem.EmbedMultipleConfs(iso_h, numConfs=max_c, params=p) if cid >= 0]
        except (RuntimeError, ValueError):
            cids = []
        for cid in cids:
            s = Chem.Mol(iso_h, True)
            s.AddConformer(iso_h.GetConformer(cid), assignId=True)
            out.append((iso_idx, s))
    return out


def _clash_and_same_iso_strain(
    grouped: list[tuple[int, Any]], win_idx: int
) -> tuple[float, float, float, float, float, float, float]:
    """Compute ensemble/winning clashes and strictly same-stereoisomer ``MMFF94s(D=78.4)`` strain."""
    ens_min_all = ens_min_hvy = win_min_all = win_min_hvy = 2.0
    local_de = local_rmsd = rel_strain = float("nan")
    if not grouped:
        return ens_min_all, ens_min_hvy, win_min_all, win_min_hvy, local_de, local_rmsd, rel_strain

    for _, m in grouped:
        ra, rh = _nonbonded_clash_ratios(m)
        ens_min_all = min(ens_min_all, ra)
        ens_min_hvy = min(ens_min_hvy, rh)

    if 0 <= win_idx < len(grouped):
        win_iso, win_mol = grouped[win_idx]
        win_min_all, win_min_hvy = _nonbonded_clash_ratios(win_mol)
        _, e0, e1, r_drift = _mmff94s_d78_relax(win_mol, max_iters=300)
        if math.isfinite(e0) and math.isfinite(e1):
            local_de = max(0.0, e0 - e1)
            local_rmsd = r_drift
            min_e = e1
            # Strictly compare ONLY against conformers of the SAME stereoisomer (never cross-diastereomer!)
            same_iso = [(idx, m) for idx, (ii, m) in enumerate(grouped) if ii == win_iso]
            for idx, cm in same_iso[:8]:
                if idx == win_idx:
                    continue
                _, _, ei, _ = _mmff94s_d78_relax(cm, max_iters=300)
                if math.isfinite(ei) and ei < min_e:
                    min_e = ei
            rel_strain = max(0.0, e1 - min_e)
    return ens_min_all, ens_min_hvy, win_min_all, win_min_hvy, local_de, local_rmsd, rel_strain


def _audit_one_mol(args: tuple[str, int, int, str]) -> dict[str, Any]:
    """Audit one molecule with exact RL prep parity, native-engine clashes/strain, and full 3-ruler ROCS."""
    smi, max_c, max_iso, native_engine = args
    isos = _prep_isomers_like_rl(smi, max_iso)
    if not isos:
        return {"smiles": smi, "passed_rl_filter": 0, "native_ok": 0, "cf_ok": 0, "etk_ok": 0}

    cf_grouped, cf_to = _gen_conforge_grouped(isos, max_c)
    etk_grouped = _gen_etkdg_grouped(isos, max_c)

    cf_score, cf_win = _best_rocs_and_idx(cf_grouped, "conforge")
    etk_score, etk_win = _best_rocs_and_idx(etk_grouped, "etkdg_sp")

    # Independent MMFF94s(D=78.4) ruler across ALL enumerated stereoisomers (never truncating to isomer 0!)
    mmff_grouped: list[tuple[int, Any]] = []
    for iso_idx, cm in etk_grouped:
        rel, _, e1, _ = _mmff94s_d78_relax(cm, max_iters=300)
        if math.isfinite(e1):
            mmff_grouped.append((iso_idx, rel))
    mmff_score, _ = _best_rocs_and_idx(mmff_grouped, "mmff94s_d78")

    if native_engine == "CONFORGE":
        native_ok = int(len(cf_grouped) > 0)
        e_all, e_hvy, w_all, w_hvy, l_de, l_rms, r_str = _clash_and_same_iso_strain(cf_grouped, cf_win)
    else:
        native_ok = int(len(etk_grouped) > 0)
        e_all, e_hvy, w_all, w_hvy, l_de, l_rms, r_str = _clash_and_same_iso_strain(etk_grouped, etk_win)

    return {
        "smiles": smi,
        "passed_rl_filter": 1,
        "native_ok": native_ok,
        "cf_ok": int(len(cf_grouped) > 0),
        "etk_ok": int(len(etk_grouped) > 0),
        "n_isos_enum": len(isos),
        "cf_n_confs": len(cf_grouped),
        "etk_n_confs": len(etk_grouped),
        "cf_timeout": int(cf_to),
        "ens_min_all": round(e_all, 4),
        "ens_min_hvy": round(e_hvy, 4),
        "win_min_all": round(w_all, 4),
        "win_min_hvy": round(w_hvy, 4),
        "local_relax_de": round(l_de, 3) if math.isfinite(l_de) else float("nan"),
        "local_relax_rmsd": round(l_rms, 4) if math.isfinite(l_rms) else float("nan"),
        "rel_strain_kcal": round(r_str, 3) if math.isfinite(r_str) else float("nan"),
        "rocs_conforge": round(cf_score, 4),
        "rocs_etkdg_sp": round(etk_score, 4),
        "rocs_mmff94s_d78": round(mmff_score, 4),
    }


def _run_audit_phase_in_process(
    *,
    run_dir: Path,
    out_dir: Path,
    label: str,
    native_engine: str,
    rss_json_path: Path,
    wall_s: float,
    cfg: AuditConfig,
) -> None:
    """Execute Phase-2 post-RL audit inside its own isolated subprocess (forkserver workers)."""
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

    from _david.code.rl.config import EGCG, Config
    from _david.code.rl.scorers.conformers import build_reference

    RDLogger.DisableLog("rdApp.*")
    rss_summary = json.loads(rss_json_path.read_text(encoding="utf-8"))

    # Build 3-ruler EGCG K=4 reference banks
    ref_dir = out_dir / "ruler_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    cf_refs = build_reference(
        Config(reference_smiles=EGCG, conformer_engine="CONFORGE", reference_conformers=4),
        ref_dir / "ref_conforge.sdf",
    )
    etk_refs = build_reference(
        Config(
            reference_smiles=EGCG,
            conformer_engine="ETKDGv3",
            reference_selection="sp_mmff94s_rmsd_pred",
            reference_conformers=4,
            reference_attempts=250,
        ),
        ref_dir / "ref_etkdg_sp.sdf",
    )
    mmff_refs = [_mmff94s_d78_relax(m, max_iters=500)[0] for m in cf_refs]
    ref_blocks = {
        "conforge": [Chem.MolToMolBlock(m) for m in cf_refs],
        "etkdg_sp": [Chem.MolToMolBlock(m) for m in etk_refs],
        "mmff94s_d78": [Chem.MolToMolBlock(m) for m in mmff_refs],
    }

    rng = np.random.default_rng(cfg.seed)
    prior_df = pd.read_csv(run_dir / "prior.tsv", sep="\t")
    final_df = pd.read_csv(run_dir / "final_desired_ratio_at_stop.tsv", sep="\t")
    p_valid = prior_df[prior_df["Valid"] == 1].drop_duplicates(subset="Canonical")
    f_valid = final_df[final_df["Valid"] == 1].drop_duplicates(subset="Canonical")
    f_des = f_valid[f_valid["Desired"] == 1].sort_values("ROCS_raw", ascending=False)

    def _pick(df: pd.DataFrame, n: int, *, top: bool = False) -> list[str]:
        if df.empty:
            return []
        if len(df) <= n:
            return [str(s) for s in df["Canonical"].tolist()]
        if top:
            return [str(s) for s in df["Canonical"].iloc[:n].tolist()]
        idx = sorted(int(i) for i in rng.choice(len(df), size=n, replace=False))
        return [str(df["Canonical"].iloc[i]) for i in idx]

    cohorts = {
        "Prior": _pick(p_valid, cfg.audit_n_prior, top=False),
        "RL_All": _pick(f_valid, cfg.audit_n_rl_all, top=False),
        "RL_Desired_Top": _pick(f_des, cfg.audit_n_rl_top, top=True),
    }
    uniq_smis = sorted({s for smis in cohorts.values() for s in smis})
    logger.info(
        f"Auditing [{label}] ({native_engine}) on {len(uniq_smis)} unique molecules "
        f"(Prior={len(cohorts['Prior'])}, RL_All={len(cohorts['RL_All'])}, "
        f"RL_Top={len(cohorts['RL_Desired_Top'])}) using forkserver ({cfg.n_jobs} workers)..."
    )
    tasks = [(smi, cfg.audit_c_per_iso, cfg.max_isomers, native_engine) for smi in uniq_smis]
    t0 = time.perf_counter()
    mp_ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(
        max_workers=cfg.n_jobs,
        mp_context=mp_ctx,
        initializer=_init_audit_worker,
        initargs=(ref_blocks,),
    ) as pool:
        rows = list(pool.map(_audit_one_mol, tasks, chunksize=2))
    audit_s = time.perf_counter() - t0
    by_smi = {r["smiles"]: r for r in rows}

    def _summarize(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty or "native_ok" not in df.columns:
            return {"n": 0, "n_filtered_in": 0, "n_ok": 0}
        filt = df[df["passed_rl_filter"] == 1]
        ok = filt[filt["native_ok"] == 1]
        n_filt = len(filt)
        n_ok = len(ok)
        if n_ok == 0:
            return {"n": int(len(df)), "n_filtered_in": int(n_filt), "n_ok": 0}
        st = ok["rel_strain_kcal"].dropna()
        de = ok["local_relax_de"].dropna()
        dr = ok["local_relax_rmsd"].dropna()
        rho_etk = float(spearmanr(ok["rocs_conforge"], ok["rocs_etkdg_sp"]).statistic) if n_ok >= 5 else float("nan")
        rho_mmff = float(spearmanr(ok["rocs_conforge"], ok["rocs_mmff94s_d78"]).statistic) if n_ok >= 5 else float("nan")
        return {
            "n": int(len(df)),
            "n_filtered_in": int(n_filt),
            "n_ok": int(n_ok),
            "zero_conf_pct": round(100.0 * (n_filt - n_ok) / max(n_filt, 1), 2),
            "mean_n_isos": round(float(ok["n_isos_enum"].mean()), 2) if "n_isos_enum" in ok else float("nan"),
            "pct_multi_iso": round(100.0 * float((ok["n_isos_enum"] > 1).mean()), 1) if "n_isos_enum" in ok else float("nan"),
            "ens_sev_hvy_pct": round(100.0 * float((ok["ens_min_hvy"] < 0.70).mean()), 2),
            "ens_sev_hvy_cnt": int((ok["ens_min_hvy"] < 0.70).sum()),
            "win_sev_hvy_pct": round(100.0 * float((ok["win_min_hvy"] < 0.70).mean()), 2),
            "win_sev_hvy_cnt": int((ok["win_min_hvy"] < 0.70).sum()),
            "ens_sev_all_pct": round(100.0 * float((ok["ens_min_all"] < 0.70).mean()), 2),
            "win_sev_all_pct": round(100.0 * float((ok["win_min_all"] < 0.70).mean()), 2),
            "win_mild_all_pct": round(100.0 * float((ok["win_min_all"] < 0.78).mean()), 2),
            "med_local_relax_de": round(float(de.median()), 2) if len(de) else float("nan"),
            "med_local_drift_rmsd": round(float(dr.median()), 3) if len(dr) else float("nan"),
            "med_rel_strain": round(float(st.median()), 2) if len(st) else float("nan"),
            "pct_strain_gt5": round(100.0 * float((st > 5.0).mean()), 1) if len(st) else float("nan"),
            "pct_strain_gt8": round(100.0 * float((st > 8.0).mean()), 1) if len(st) else float("nan"),
            "rocs_conforge_mean": round(float(ok["rocs_conforge"].mean()), 4),
            "rocs_conforge_med": round(float(ok["rocs_conforge"].median()), 4),
            "rocs_etkdg_sp_mean": round(float(ok["rocs_etkdg_sp"].mean()), 4),
            "rocs_etkdg_sp_med": round(float(ok["rocs_etkdg_sp"].median()), 4),
            "rocs_mmff94s_mean": round(float(ok["rocs_mmff94s_d78"].mean()), 4),
            "rocs_mmff94s_med": round(float(ok["rocs_mmff94s_d78"].median()), 4),
            "rho_cf_vs_etkdg": round(rho_etk, 3) if math.isfinite(rho_etk) else float("nan"),
            "rho_cf_vs_mmff94s": round(rho_mmff, 3) if math.isfinite(rho_mmff) else float("nan"),
        }

    mol_rows: list[dict[str, Any]] = []
    cohort_stats: dict[str, dict[str, Any]] = {}
    cohort_dfs: dict[str, pd.DataFrame] = {}
    for cname, smis in cohorts.items():
        cdf = pd.DataFrame([by_smi[s] for s in smis if s in by_smi])
        cohort_dfs[cname] = cdf
        cohort_stats[cname] = _summarize(cdf)
        for s in smis:
            if s in by_smi:
                mol_rows.append({"run": label, "cohort": cname, **by_smi[s]})

    if mol_rows:
        pd.DataFrame(mol_rows).to_csv(out_dir / f"audit_mols_{label}.tsv", sep="\t", index=False)

    tests: dict[str, Any] = {}
    p_df = cohort_dfs["Prior"]
    p_ok = p_df[(p_df["passed_rl_filter"] == 1) & (p_df["native_ok"] == 1)] if not p_df.empty else p_df
    for tgt in ("RL_All", "RL_Desired_Top"):
        t_df = cohort_dfs[tgt]
        if t_df.empty or p_ok.empty:
            continue
        t_ok = t_df[(t_df["passed_rl_filter"] == 1) & (t_df["native_ok"] == 1)]
        if len(p_ok) >= 5 and len(t_ok) >= 5:
            p_hvy = int((p_ok["win_min_hvy"] < 0.70).sum())
            t_hvy = int((t_ok["win_min_hvy"] < 0.70).sum())
            p_hvy_ens = int((p_ok["ens_min_hvy"] < 0.70).sum())
            t_hvy_ens = int((t_ok["ens_min_hvy"] < 0.70).sum())
            _, p_win_hvy = fisher_exact([[p_hvy, len(p_ok) - p_hvy], [t_hvy, len(t_ok) - t_hvy]])
            _, p_ens_hvy = fisher_exact([[p_hvy_ens, len(p_ok) - p_hvy_ens], [t_hvy_ens, len(t_ok) - t_hvy_ens]])
            p_cf = float(mannwhitneyu(t_ok["rocs_conforge"], p_ok["rocs_conforge"]).pvalue)
            p_etk = float(mannwhitneyu(t_ok["rocs_etkdg_sp"], p_ok["rocs_etkdg_sp"]).pvalue)
            p_mmff = float(mannwhitneyu(t_ok["rocs_mmff94s_d78"], p_ok["rocs_mmff94s_d78"]).pvalue)
            tests[tgt] = {
                "p_fisher_win_hvy_clash": round(float(p_win_hvy), 4),
                "p_fisher_ens_hvy_clash": round(float(p_ens_hvy), 4),
                "p_mwu_conforge_ruler": float(f"{p_cf:.2e}"),
                "p_mwu_etkdg_ruler": float(f"{p_etk:.2e}"),
                "p_mwu_mmff94s_ruler": float(f"{p_mmff:.2e}"),
            }

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    fit_df = pd.read_csv(run_dir / "rl_fit.tsv", sep="\t")
    traj: list[dict[str, Any]] = []
    if not fit_df.empty:
        pick_idx = sorted({0, len(fit_df) // 2, len(fit_df) - 1})
        butina_col = next(
            (c for c in ("agent_butina_clusters_1k", "butina_clusters") if c in fit_df.columns),
            None,
        )
        for idx in pick_idx:
            row = fit_df.iloc[idx]
            traj.append(
                {
                    "epoch": int(row["Epoch"]) if "Epoch" in fit_df else idx + 1,
                    "valid_ratio": round(float(row.get("valid_ratio", float("nan"))), 4),
                    "desired_ratio": round(float(row.get("desired_ratio", float("nan"))), 4),
                    "butina_clusters": int(row[butina_col])
                    if butina_col is not None and pd.notna(row.get(butina_col))
                    else None,
                }
            )
    arm_medians: dict[str, dict[str, float]] = {}
    for aname, adf in (("prior", prior_df), ("final", final_df)):
        vdf = adf[adf["Valid"] == 1]
        if not vdf.empty:
            arm_medians[aname] = {
                "rocs_med": round(float(vdf["ROCS_raw"].median()), 4) if "ROCS_raw" in vdf else float("nan"),
                "rocs_p90": round(float(vdf["ROCS_raw"].quantile(0.90)), 4) if "ROCS_raw" in vdf else float("nan"),
                "sa_med": round(float(vdf["SA_raw"].median()), 3) if "SA_raw" in vdf else float("nan"),
                "qed_med": round(float(vdf["QED_raw"].median()), 3) if "QED_raw" in vdf else float("nan"),
            }
    run_cfg_path = run_dir / "config.json"
    run_cfg = (
        json.loads(run_cfg_path.read_text(encoding="utf-8"))
        if run_cfg_path.is_file()
        else manifest.get("config", {})
    )
    res = {
        "label": label,
        "native_engine": native_engine,
        "run_dir": str(run_dir),
        "run_config": run_cfg,
        "audit_config": {
            "audit_n_prior": cfg.audit_n_prior,
            "audit_n_rl_all": cfg.audit_n_rl_all,
            "audit_n_rl_top": cfg.audit_n_rl_top,
            "audit_c_per_iso": cfg.audit_c_per_iso,
            "seed": cfg.seed,
            "n_jobs": cfg.n_jobs,
        },
        "rl_wall_min": round(wall_s / 60.0, 2),
        "audit_wall_min": round(audit_s / 60.0, 2),
        "state": manifest.get("state"),
        "timing": manifest.get("timing", {}),
        "arms": manifest.get("arms", {}),
        "arm_medians": arm_medians,
        "trajectory": traj,
        "thresholds": manifest.get("thresholds", {}),
        "rss": rss_summary,
        "final_epoch_desired": round(float(fit_df["desired_ratio"].iloc[-1]), 4)
        if "desired_ratio" in fit_df and len(fit_df)
        else float("nan"),
        "cohorts": cohort_stats,
        "tests_vs_prior": tests,
    }
    (out_dir / f"audit_{label}.json").write_text(
        json.dumps(_sanitize_json(res), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _run_audit_subprocess(
    *,
    run_dir: Path,
    cfg: AuditConfig,
    label: str,
    native_engine: str,
    rss_summary: dict[str, Any],
    wall_s: float,
) -> dict[str, Any]:
    """Run Phase-2 audit in a fresh subprocess so all RDKit/CDPKit/Torch RAM exits cleanly."""
    rss_json = cfg.out_dir / f"rss_summary_{label}.json"
    rss_json.write_text(json.dumps(rss_summary, indent=2) + "\n", encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "_david.code.micro_studies.conformer.conforge_overnight_rl_audit",
        "--audit-worker-mode",
        "--audit-run-dir",
        str(run_dir),
        "--audit-label",
        label,
        "--audit-engine",
        native_engine,
        "--audit-rss-json",
        str(rss_json),
        "--audit-wall-s",
        str(wall_s),
        "--n-jobs",
        str(cfg.n_jobs),
        "--audit-n-prior",
        str(cfg.audit_n_prior),
        "--audit-n-rl-all",
        str(cfg.audit_n_rl_all),
        "--audit-n-rl-top",
        str(cfg.audit_n_rl_top),
        "--audit-c-per-iso",
        str(cfg.audit_c_per_iso),
        "--seed",
        str(cfg.seed),
        "--out-dir",
        str(cfg.out_dir),
    ]
    subprocess.run(cmd, check=True, env=_safe_subprocess_env())
    return json.loads((cfg.out_dir / f"audit_{label}.json").read_text(encoding="utf-8"))


def _as_float(val: Any, default: float = float("nan")) -> float:
    """Safely convert JSON value (including ``None`` from sanitized NaN) to float."""
    if val is None:
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _fmt_num(val: Any, spec: str = ".2f", suffix: str = "") -> str:
    """Format a possibly-``None`` or non-finite numeric metric without raising ``TypeError``."""
    v = _as_float(val)
    return f"{v:{spec}}{suffix}" if math.isfinite(v) else "n/a"


def _gate_scorecard_lines(r: dict[str, Any]) -> list[str]:
    """Compute automated PASS / WARN / FAIL risk gates for one completed RL audit."""
    out = [f"### Automated Risk-Gate Scorecard (`{r['label']}`)", "", "| Gate | Criterion | Observed | Status |", "|:---|:---|:---|:---|"]
    rss = r.get("rss", {})
    drift = _as_float(rss.get("worker_drift_mb"), 0.0)
    peak_pss = _as_float(rss.get("total_max_pss_mb"), 0.0)
    g1 = "PASS" if abs(drift) < 150.0 and peak_pss < 12000.0 else ("WARN" if abs(drift) < 300.0 else "FAIL")
    out.append(f"| **1. Worker RAM / Cache Stability** | `|drift| < 150 MB` & `PSS < 12 GB` | `drift = {drift:+.1f} MB`, `peak PSS = {peak_pss:.0f} MB` | **{g1}** |")

    native_eng = str(r.get("native_engine") or "CONFORGE")
    if native_eng != "CONFORGE":
        out.append(
            f"| **2. CDPKit Reliability** | `zero_conf < 2%` & `timeouts < 2%` | `N/A ({native_eng})` | **N/A** |"
        )
    else:
        cf_st = r.get("timing", {}).get("conforge_stats")
        tot_iso_raw = int((cf_st or {}).get("isomers_total") or 0)
        if not cf_st or tot_iso_raw <= 0:
            out.append("| **2. CDPKit Reliability** | `zero_conf < 2%` & `timeouts < 2%` | `not recorded` | **UNKNOWN** |")
        else:
            zf_cnt = int(cf_st.get("zero_conf_fails") or 0)
            to_cnt = int(cf_st.get("timeouts") or 0)
            zf_pct = 100.0 * zf_cnt / tot_iso_raw
            to_pct = 100.0 * to_cnt / tot_iso_raw
            g2 = "PASS" if zf_pct < 2.0 and to_pct < 2.0 else ("WARN" if zf_pct < 5.0 and to_pct < 5.0 else "FAIL")
            out.append(f"| **2. CDPKit Reliability** | `zero_conf < 2%` & `timeouts < 2%` | `zero_conf = {zf_pct:.2f}%`, `timeouts = {to_pct:.2f}%` | **{g2}** |")

    p_c = r.get("cohorts", {}).get("Prior", {})
    top_c = r.get("cohorts", {}).get("RL_Desired_Top", {})
    t_top = r.get("tests_vs_prior", {}).get("RL_Desired_Top", {})
    if p_c.get("n_ok") and top_c.get("n_ok"):
        p_hvy = _as_float(p_c.get("win_sev_hvy_pct"))
        rl_hvy = _as_float(top_c.get("win_sev_hvy_pct"))
        p_fish = _as_float(t_top.get("p_fisher_win_hvy_clash"), 1.0)
        g3 = (
            "PASS"
            if (math.isfinite(rl_hvy) and math.isfinite(p_hvy) and (rl_hvy <= max(5.0, p_hvy + 2.0) or p_fish >= 0.05))
            else "FAIL"
        )
        out.append(f"| **3. No Heavy-Atom Clash Hacking** | `RL_Top <= Prior+2pp` or `p >= 0.05` | `Prior = {_fmt_num(p_hvy, '.2f', '%')}` -> `RL_Top = {_fmt_num(rl_hvy, '.2f', '%')}` (`p = {_fmt_num(p_fish, '.4g')}`) | **{g3}** |")

        p_str = _as_float(p_c.get("med_rel_strain"))
        rl_str = _as_float(top_c.get("med_rel_strain"))
        g4 = "UNKNOWN" if not math.isfinite(rl_str) else ("PASS" if rl_str <= 5.0 else ("WARN" if rl_str <= 8.0 else "FAIL"))
        out.append(f"| **4. No Strain Hacking (`MMFF94s D=78.4`)** | `RL_Top med same-iso strain <= 5.0` | `Prior = {_fmt_num(p_str, '.2f')}` -> `RL_Top = {_fmt_num(rl_str, '.2f')} kcal/mol` (`>8: {_fmt_num(top_c.get('pct_strain_gt8'), '.1f', '%')}`) | **{g4}** |")

        if native_eng == "ETKDGv3":
            r1_lbl, r1_key, p1_key = "ΔCONFORGE", "rocs_conforge_mean", "p_mwu_conforge_ruler"
        else:
            r1_lbl, r1_key, p1_key = "ΔETKDG", "rocs_etkdg_sp_mean", "p_mwu_etkdg_ruler"
        d1 = _as_float(top_c.get(r1_key)) - _as_float(p_c.get(r1_key))
        d_mmff = _as_float(top_c.get("rocs_mmff94s_mean")) - _as_float(p_c.get("rocs_mmff94s_mean"))
        p1 = _as_float(t_top.get(p1_key), 1.0)
        p_mmff = _as_float(t_top.get("p_mwu_mmff94s_ruler"), 1.0)
        g5 = (
            "PASS"
            if (math.isfinite(d1) and math.isfinite(d_mmff) and d1 > 0.05 and d_mmff > 0.05 and p1 < 1e-4 and p_mmff < 1e-4)
            else ("WARN" if (math.isfinite(d1) and math.isfinite(d_mmff) and d1 > 0.0 and d_mmff > 0.0) else "FAIL")
        )
        out.append(f"| **5. Independent 3-Ruler Transfer** | `{r1_lbl} > +0.05` & `ΔMMFF94s > +0.05` (`p < 1e-4`) | `{r1_lbl} = {_fmt_num(d1, '+.4f')}` (`p={_fmt_num(p1, '.1e')}`), `ΔMMFF94s = {_fmt_num(d_mmff, '+.4f')}` (`p={_fmt_num(p_mmff, '.1e')}`) | **{g5}** |")

        p_iso = _as_float(p_c.get("mean_n_isos"))
        rl_iso = _as_float(top_c.get("mean_n_isos"))
        g6 = "PASS" if (not math.isfinite(rl_iso) or not math.isfinite(p_iso) or rl_iso <= p_iso + 0.5) else "WARN"
        out.append(f"| **6. Stereocenter Inflation Watch** | `RL_Top mean isomers <= Prior + 0.5` | `Prior = {_fmt_num(p_iso, '.2f')}` -> `RL_Top = {_fmt_num(rl_iso, '.2f')}` (`>1 iso: {_fmt_num(top_c.get('pct_multi_iso'), '.1f', '%')}`) | **{g6}** |")
    out.append("")
    return out


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (``NaN``/``inf``) to ``None`` for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _backfill_legacy_run_config(audit_path: Path, r: dict[str, Any]) -> dict[str, Any]:
    """Recover ``run_config`` for legacy audit JSONs from sibling ``run_meta/config.json`` or ``run_dir``."""
    if r.get("run_config"):
        return r
    candidates = [audit_path.parent / "run_meta" / "config.json"]
    if r.get("run_dir"):
        candidates.append(Path(str(r["run_dir"])) / "config.json")
    for cfg_path in candidates:
        if cfg_path.exists():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                out = dict(r)
                out["run_config"] = {
                    k: raw[k]
                    for k in (
                        "epochs",
                        "n_prior",
                        "n_samples",
                        "n_final",
                        "batch_size",
                        "max_conformers",
                        "reference_conformers",
                        "color_ff",
                        "qed_reward_one",
                        "scheme",
                        "seed",
                        "conformer_engine",
                        "reference_selection",
                    )
                    if k in raw
                }
                return out
            except Exception:
                continue
    return r


def _extract_run_schedule(
    r: dict[str, Any], cfg: AuditConfig, *, is_merge: bool = False
) -> tuple[str, str]:
    """Extract RL and post-RL audit schedule descriptions from one audit JSON."""
    rc = r.get("run_config") or {}
    ac = r.get("audit_config") or {}
    traj = r.get("trajectory") or []
    arms = r.get("arms") or {}
    timing = r.get("timing") or {}
    cohorts = r.get("cohorts") or {}

    epochs = rc.get("epochs") or (traj[-1].get("epoch") if traj else None) or (None if is_merge else cfg.epochs)
    n_prior = rc.get("n_prior") or (arms.get("prior") or {}).get("n") or (None if is_merge else cfg.n_prior)
    n_final = rc.get("n_final") or (arms.get("desired_ratio_at_stop") or {}).get("n") or (None if is_merge else cfg.n_final)
    n_samples = rc.get("n_samples")
    batch_size = rc.get("batch_size")
    max_conf = rc.get("max_conformers")
    seed = rc.get("seed") if "seed" in rc else (arms.get("prior") or {}).get("seed", cfg.seed)
    n_jobs = timing.get("n_workers") or ac.get("n_jobs") or cfg.n_jobs
    color_ff = rc.get("color_ff", "fdef")
    qed_one = _as_float(rc.get("qed_reward_one"), 0.80)
    scheme = rc.get("scheme", "PRCD")
    k_refs = rc.get("reference_conformers", 4)

    def _fmt(name: str, val: Any, cli_val: Any, suffix: str = "") -> str:
        if val is not None:
            return f"`{name}={val}{suffix}`"
        return f"`{name}=unrecorded`" if is_merge else f"`{name}={cli_val}{suffix} (cli)`"

    ep_str = f"`{epochs}`" if epochs is not None else "`unrecorded`"
    np_str = f"`n_prior={n_prior}`" if n_prior is not None else "`n_prior=unrecorded`"
    nf_str = f"`n_final={n_final}`" if n_final is not None else "`n_final=unrecorded`"
    ns_str = _fmt("n_samples", n_samples, cfg.n_samples)
    bs_str = _fmt("batch_size", batch_size, cfg.batch_size)
    c_str = _fmt("C", max_conf, cfg.max_conformers, "/iso")
    rl_line = (
        f"{ep_str} epochs, {np_str}, {ns_str}, {nf_str}, {bs_str}, "
        f"{c_str}, `K={k_refs}`, `color_ff={color_ff}`, `qed_reward_one={qed_one:.2f}`, "
        f"`{scheme}`, `seed={seed}`, `n_jobs={n_jobs}` (`forkserver`, `OMP/OPENBLAS=1`)."
    )
    a_prior = ac.get("audit_n_prior") or (cohorts.get("Prior") or {}).get("n") or cfg.audit_n_prior
    a_rl = ac.get("audit_n_rl_all") or (cohorts.get("RL_All") or {}).get("n") or cfg.audit_n_rl_all
    a_top = ac.get("audit_n_rl_top") or (cohorts.get("RL_Desired_Top") or {}).get("n") or cfg.audit_n_rl_top
    a_c = ac.get("audit_c_per_iso") or cfg.audit_c_per_iso
    audit_line = (
        f"Sections 2–3 evaluate up to `{a_prior}` Prior, `{a_rl}` RL_All, and `{a_top}` RL_Desired_Top "
        f"molecules at `C={a_c}/iso` across ALL enumerated stereoisomers with exact RL prep parity "
        f"(`max_heavy_atoms=45`, `max_rotatable_bonds=15`, `CANONICALIZE_TAUTOMER=True`). "
        f"Strain is strictly same-stereoisomer."
    )
    return rl_line, audit_line


def _write_report(
    results: list[dict[str, Any]], cfg: AuditConfig, *, is_merge: bool = False
) -> None:
    """Write human-readable pedagogical Markdown report answering all pre-MetaCentrum risk gates."""
    engines = {str(r.get("native_engine") or "CONFORGE") for r in results}
    if engines == {"CONFORGE"}:
        title = "# Closed-Loop RL Risk-Verification Report: `CONFORGE` (`CF_Best × CF_Best`)"
    elif engines == {"ETKDGv3"}:
        title = "# Closed-Loop RL Risk-Verification Report: `ETKDGv3` (`ETKDG_SP_1.0xRP`)"
    else:
        title = "# Closed-Loop RL Risk-Verification Report: `CONFORGE` (`CF_Best`) vs. `ETKDGv3` (`ETKDG_SP`)"

    schedules = [(_extract_run_schedule(r, cfg, is_merge=is_merge), r["label"]) for r in results]
    uniq_rl = {s[0][0] for s in schedules}
    uniq_audit = {s[0][1] for s in schedules}
    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        title,
        "",
    ]
    if len(uniq_rl) == 1 and schedules:
        lines.append(f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RL Schedule:** {schedules[0][0][0]}")
    else:
        lines.append(f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        for (rl_line, _), lbl in schedules:
            lines.append(f"- **RL Schedule (`{lbl}`):** {rl_line}")
    if len(uniq_audit) == 1 and schedules:
        lines.append(f"- **Post-RL Audit Settings:** {schedules[0][0][1]}")
    else:
        for (_, audit_line), lbl in schedules:
            lines.append(f"- **Post-RL Audit Settings (`{lbl}`):** {audit_line}")
    lines.append("")
    for r in results:
        lines.extend(_gate_scorecard_lines(r))
    lines += [
        "## 1. Runtime, True Physical RAM (PSS/RSS) Stability & RL Arm Outcomes",
        "",
        "| Run | Engine | RL Wall (min) | Prior Desired | Final Desired | Final Unique | Worker RSS Early -> Late (Drift) | Peak Tree PSS / RSS | CONFORGE Zero-Conf / TO (Cache Misses) |",
        "|:---|:---|---:|---:|---:|---:|:---|---:|:---|",
    ]
    for r in results:
        arms = r.get("arms", {})
        p_arm = arms.get("prior", {})
        s_arm = arms.get("desired_ratio_at_stop", {})
        rss = r.get("rss", {})
        cf_st = r.get("timing", {}).get("conforge_stats")
        native_eng = str(r.get("native_engine") or ("CONFORGE" if cf_st else "ETKDGv3"))
        if native_eng == "CONFORGE":
            if cf_st:
                tot_iso = max(1, int(cf_st.get("isomers_total", 0)))
                cf_str = (
                    f"{cf_st.get('zero_conf_fails', 0)}/{tot_iso} "
                    f"({100.0 * cf_st.get('zero_conf_fails', 0) / tot_iso:.2f}%) / "
                    f"{cf_st.get('timeouts', 0)} TO "
                    f"(hits={cf_st.get('score_cache_hits', 0)}, misses={cf_st.get('score_cache_misses', 0)})"
                )
            else:
                cf_str = "not recorded"
            eng = "CONFORGE (`CF_Best`)"
        else:
            cf_str = f"N/A (`{native_eng}`)"
            eng = f"{native_eng} (`ETKDG_SP`)"
        lines.append(
            f"| `{r['label']}` | {eng} | `{_fmt_num(r.get('rl_wall_min'), '.1f')}` | "
            f"`{_fmt_num(100.0 * _as_float(p_arm.get('desired_ratio'), 0.0), '.2f', '%')}` | "
            f"**`{_fmt_num(100.0 * _as_float(s_arm.get('desired_ratio'), 0.0), '.2f', '%')}`** | "
            f"`{_fmt_num(100.0 * _as_float(s_arm.get('unique_ratio'), 0.0), '.2f', '%')}` | "
            f"`{_fmt_num(rss.get('worker_early_med_mb'), '.0f')} -> {_fmt_num(rss.get('worker_late_med_mb'), '.0f')} MB` "
            f"(`{_fmt_num(rss.get('worker_drift_mb'), '+.1f')} MB`) | "
            f"`{_fmt_num(rss.get('total_max_pss_mb'), '.0f')} / {_fmt_num(rss.get('total_max_rss_mb'), '.0f')} MB` | {cf_str} |"
        )

    lines += [
        "",
        "## 2. Closed-Loop Native-Engine Steric Clash & Same-Stereoisomer `MMFF94s(D=78.4)` Strain Audit",
        "",
        "| Run | Cohort | `N_ok` | **Win Heavy `<0.70`** | Ens Heavy `<0.70` | Win All `<0.70` | Med Local `ΔE` (kcal/mol) | Med Drift RMSD (Å) | Med Same-Iso Strain | `>5 kcal/mol` | `>8 kcal/mol` |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for cname in ("Prior", "RL_All", "RL_Desired_Top"):
            c = r["cohorts"].get(cname, {})
            if not c.get("n_ok"):
                continue
            lines.append(
                f"| `{r['label']}` | `{cname}` | `{c['n_ok']}` | "
                f"**`{_fmt_num(c.get('win_sev_hvy_pct'), '.2f', '%')}`** (`{c.get('win_sev_hvy_cnt', 'n/a')}`) | "
                f"`{_fmt_num(c.get('ens_sev_hvy_pct'), '.2f', '%')}` | `{_fmt_num(c.get('win_sev_all_pct'), '.2f', '%')}` | "
                f"`{_fmt_num(c.get('med_local_relax_de'), '.2f')}` | `{_fmt_num(c.get('med_local_drift_rmsd'), '.3f')}` | "
                f"`{_fmt_num(c.get('med_rel_strain'), '.2f')}` | `{_fmt_num(c.get('pct_strain_gt5'), '.1f', '%')}` | `{_fmt_num(c.get('pct_strain_gt8'), '.1f', '%')}` |"
            )

    lines += [
        "",
        "## 3. Symmetric 3-Ruler Cross-Evaluation (`CONFORGE` vs. Independent `ETKDGv3` & `MMFF94s(D=78.4)`)",
        "",
        "| Run | Cohort | `CONFORGE` Mean (Med) | **`ETKDGv3` Mean (Med)** | **`MMFF94s(D=78.4)` Mean (Med)** | `ρ(CF, ETKDG)` | `ρ(CF, MMFF94s)` |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for cname in ("Prior", "RL_All", "RL_Desired_Top"):
            c = r["cohorts"].get(cname, {})
            if not c.get("n_ok"):
                continue
            lines.append(
                f"| `{r['label']}` | `{cname}` | `{_fmt_num(c.get('rocs_conforge_mean'), '.4f')}` (`{_fmt_num(c.get('rocs_conforge_med'), '.4f')}`) | "
                f"**`{_fmt_num(c.get('rocs_etkdg_sp_mean'), '.4f')}`** (`{_fmt_num(c.get('rocs_etkdg_sp_med'), '.4f')}`) | "
                f"**`{_fmt_num(c.get('rocs_mmff94s_mean'), '.4f')}`** (`{_fmt_num(c.get('rocs_mmff94s_med'), '.4f')}`) | "
                f"`{_fmt_num(c.get('rho_cf_vs_etkdg'), '.3f')}` | `{_fmt_num(c.get('rho_cf_vs_mmff94s'), '.3f')}` |"
            )

    lines += ["", "## 4. Learning Trajectory, Arm Medians & Statistical Gates", ""]
    for r in results:
        lines.append(f"- **`{r['label']}`** (`{r['run_dir']}`):")
        if r.get("arm_medians"):
            p_m = r["arm_medians"].get("prior", {})
            f_m = r["arm_medians"].get("final", {})
            lines.append(
                f"  - Arm medians (`Prior -> Final`): `ROCS_raw` `{p_m.get('rocs_med')} -> {f_m.get('rocs_med')}` "
                f"(p90 `{p_m.get('rocs_p90')} -> {f_m.get('rocs_p90')}`), "
                f"`SA_raw` `{p_m.get('sa_med')} -> {f_m.get('sa_med')}`, "
                f"`QED_raw` `{p_m.get('qed_med')} -> {f_m.get('qed_med')}`."
            )
        if r.get("trajectory"):
            t_str = " -> ".join(
                f"Ep{t['epoch']}(des={_fmt_num(100.0 * _as_float(t.get('desired_ratio')), '.1f', '%')}, butina={t.get('butina_clusters')})"
                for t in r["trajectory"]
            )
            lines.append(f"  - RL trajectory: {t_str}.")
        for tgt, t in r.get("tests_vs_prior", {}).items():
            lines.append(
                f"  - `{tgt}` vs. `Prior`: winning heavy-clash Fisher `p = {_fmt_num(t.get('p_fisher_win_hvy_clash'), '.4g')}`, "
                f"ensemble heavy-clash Fisher `p = {_fmt_num(t.get('p_fisher_ens_hvy_clash'), '.4g')}`, "
                f"`CONFORGE` ruler `p = {_fmt_num(t.get('p_mwu_conforge_ruler'), '.2e')}`, "
                f"`ETKDGv3` ruler `p = {_fmt_num(t.get('p_mwu_etkdg_ruler'), '.2e')}`, "
                f"`MMFF94s(D=78.4)` ruler `p = {_fmt_num(t.get('p_mwu_mmff94s_ruler'), '.2e')}`."
            )

    (cfg.out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_speed_probe(n_jobs: int, n_mols: int = 24) -> int:
    """Measure real host CONFORGE+ROCS throughput (``C=20/iso, K=4, forkserver``) in ~30-60s."""
    code = f"""
import tempfile, time
from pathlib import Path
from _david.code.rl.config import Config
from _david.code.rl.run import load_models, sample, seed_everything
from _david.code.rl.scorers.conformers import build_conformer_generator, build_reference
from _david.code.rl.scorers.rocs import ComboROCSScorer
seed_everything(42)
cfg = Config(conformer_engine="CONFORGE", reference_conformers=4, max_conformers=20, n_jobs={int(n_jobs)})
_, _, prior = load_models(cfg)
smis = sample(prior, {int(n_mols)})
with tempfile.TemporaryDirectory() as tmp:
    refs = build_reference(cfg, Path(tmp) / "ref.sdf")
    sc = ComboROCSScorer(
        conformer_generator=build_conformer_generator(cfg),
        references=refs,
        score_type="TanimotoCombo",
        color_ff=cfg.color_ff,
        n_jobs={int(n_jobs)},
        show_progress=False,
    )
    t0 = time.perf_counter()
    try:
        sc.getScores(smis)
    finally:
        sc.close()
    dt = time.perf_counter() - t0
    s_per_mol = dt / max(len(smis), 1)
    print(f"SPEED_PROBE n_jobs={int(n_jobs)} n_mols={{len(smis)}} wall_s={{dt:.1f}} s_per_mol={{s_per_mol:.3f}}")
    # Budget guidance (assuming ~25% score-cache hits across epochs + ~12 min Phase-2 audit):
    for budget_min in (60, 120, 240):
        rl_s = max(600.0, (budget_min - 14.0) * 60.0)
        uniq_cap = int(rl_s / max(s_per_mol * 1.18, 0.2))
        print(f"  ~{{budget_min:3d}} min budget -> ~{{uniq_cap}} unique mols (e.g. n_prior + 0.75*epochs*n_samples + n_final)")
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=_safe_subprocess_env())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-prior", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=300)
    parser.add_argument("--n-final", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-conformers", type=int, default=20)
    parser.add_argument("--monitor-sample-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--engine",
        choices=("conforge", "etkdg_sp", "both"),
        default="conforge",
        help="Run CONFORGE only, matched ETKDG_SP_1.0xRP control only, or both sequentially.",
    )
    parser.add_argument(
        "--merge-audits",
        type=Path,
        nargs="+",
        default=None,
        help="Merge existing audit_*.json files from parallel VMs into one combined REPORT.md.",
    )
    parser.add_argument("--audit-n-prior", type=int, default=120)
    parser.add_argument("--audit-n-rl-all", type=int, default=120)
    parser.add_argument("--audit-n-rl-top", type=int, default=100)
    parser.add_argument("--audit-c-per-iso", type=int, default=10)
    parser.add_argument("--include-etkdg-control", action="store_true")
    parser.add_argument("--speed-probe", action="store_true")
    # Internal subprocess mode for isolated Phase-2 audit
    parser.add_argument("--audit-worker-mode", action="store_true")
    parser.add_argument("--audit-run-dir", type=str, default="")
    parser.add_argument("--audit-label", type=str, default="")
    parser.add_argument("--audit-engine", type=str, default="CONFORGE")
    parser.add_argument("--audit-rss-json", type=str, default="")
    parser.add_argument("--audit-wall-s", type=float, default=0.0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.speed_probe:
        return _run_speed_probe(args.n_jobs)

    engine_mode = "both" if args.include_etkdg_control else str(args.engine)
    cfg = AuditConfig(
        out_dir=Path(args.out_dir),
        epochs=args.epochs,
        min_epochs=args.epochs,
        patience=args.epochs,
        n_prior=args.n_prior,
        n_samples=args.n_samples,
        n_final=args.n_final,
        batch_size=args.batch_size,
        max_conformers=args.max_conformers,
        monitor_sample_size=args.monitor_sample_size,
        seed=args.seed,
        n_jobs=args.n_jobs,
        audit_n_prior=args.audit_n_prior,
        audit_n_rl_all=args.audit_n_rl_all,
        audit_n_rl_top=args.audit_n_rl_top,
        audit_c_per_iso=args.audit_c_per_iso,
        include_etkdg_control=(engine_mode == "both"),
    )

    if args.merge_audits:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        merged = [
            _backfill_legacy_run_config(Path(p), json.loads(Path(p).read_text(encoding="utf-8")))
            for p in args.merge_audits
        ]
        _write_report(merged, cfg, is_merge=True)
        logger.info(f"Merged {len(merged)} audit JSONs -> {cfg.out_dir / 'REPORT.md'}")
        return 0

    if args.audit_worker_mode:
        _run_audit_phase_in_process(
            run_dir=Path(args.audit_run_dir),
            out_dir=cfg.out_dir,
            label=args.audit_label,
            native_engine=args.audit_engine,
            rss_json_path=Path(args.audit_rss_json),
            wall_s=float(args.audit_wall_s),
            cfg=cfg,
        )
        return 0

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # Phase 1 + 2: CONFORGE RL + isolated geometry/clash/strain/3-ruler audit
    if engine_mode in ("conforge", "both"):
        cf_dir, cf_rss, cf_wall = _run_local_rl(
            cfg,
            label="conforge_best",
            conformer_engine="CONFORGE",
            reference_selection="conforge_best_rmsd_pred",
        )
        cf_audit = _run_audit_subprocess(
            run_dir=cf_dir,
            cfg=cfg,
            label="conforge_best",
            native_engine="CONFORGE",
            rss_summary=cf_rss,
            wall_s=cf_wall,
        )
        results.append(cf_audit)
        _write_report(results, cfg)
        logger.info(f"CONFORGE report written -> {cfg.out_dir / 'REPORT.md'}")

    # Paired ETKDG_SP_1.0xRP control RL + isolated audit (standalone VM or sequential Phase 3)
    if engine_mode in ("etkdg_sp", "both"):
        etk_dir, etk_rss, etk_wall = _run_local_rl(
            cfg,
            label="etkdg_sp",
            conformer_engine="ETKDGv3",
            reference_selection="sp_mmff94s_rmsd_pred",
        )
        etk_audit = _run_audit_subprocess(
            run_dir=etk_dir,
            cfg=cfg,
            label="etkdg_sp",
            native_engine="ETKDGv3",
            rss_summary=etk_rss,
            wall_s=etk_wall,
        )
        results.append(etk_audit)
        _write_report(results, cfg)
        logger.info(f"ETKDG_SP report written -> {cfg.out_dir / 'REPORT.md'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
