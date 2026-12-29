"""Receptor-free DUD-E ``K_ref x C_cand`` 3D ROCS specificity & enrichment benchmark.

Directly tests whether ``CONFORGE Systematic Best`` maintains high **specificity / early ranking
power** (``BEDROC(alpha=20)``, ``EF 1%``, ``EF 5%``, ``ROC-AUC``, and ``Active Med - Decoy p90``)
relative to ``ETKDGv3``, ``ETKDGv4``, and the **Oracle PDB Crystal Query (``K = 1``)** across 15
flexibility-stratified DUD-E targets (5 rigid, 5 moderate, 5 flexible) and the full
``K in (1, 2, 4, 8, 16) x C in (1, 5, 10, 20)`` grid using exact single-pass matrix slicing.

Design highlights:
  - **De-biased active sampling:** deduplicates actives/decoys by uncharged InChIKey connectivity
    (eliminating duplicate Epik protomers and crystal-ligand leakage including deprotonated
    sulfonamides like ``cah2``), groups by Bemis-Murcko scaffold, and samples round-robin 1 active
    per unique scaffold first (default ``max_actives = 50``) with a matched ``decoy_ratio = 10``
    (``10:1`` ratio across targets so ``EF 1%`` ceilings ``11.0x`` and ``BEDROC`` baselines match).
  - **Exact single-pass ``(K x C)`` slicing:** aligns every unique ``(query_conf, cand_conf)`` pair
    once across 4 deterministic SO(3) inertial flips, computing BOTH symmetric ``TanimotoCombo``
    and asymmetric ``Tversky_0.3_0.7`` from the same alignments, and slices
    ``max(score[ref_pos < K, rank_within_iso < C])`` for all ``5 x 4 = 20`` ``(K, C)`` cells.
  - **Three matched engine pipelines:**
      1. ``CF_cand`` (CONFORGE Best ``C <= 20/iso``) vs ``Oracle_Crystal``, ``CF_Best_1.0xRP``,
         ``CF_Best_Fixed05``, ``CF_Best_Fixed10``
      2. ``ETKDGv3_cand`` (ETKDGv3 ``prune=0.5 A, C <= 20/iso``) vs ``Oracle_Crystal``,
         ``ETKDGv3_SP_1.0xRP``, ``ETKDGv3_Butina_1.0xRP``
      3. ``ETKDGv4_cand`` (ETKDGv4 ``prune=0.5 A, C <= 20/iso``) vs ``Oracle_Crystal``,
         ``ETKDGv4_SP_1.0xRP``
  - **Zero PyTorch, zero sklearn**, ``forkserver`` multiprocessing, per-target ``fsync`` atomic
    checkpointing with parameter-validated ``--resume``, live every-50-mol progress heartbeats,
    and publication figures (``.png`` + ``.svg``).

Usage::

    python -m _david.code.micro_studies.conformer.dude_kc_enrichment_study --n-jobs 4
    python -m _david.code.micro_studies.conformer.dude_kc_enrichment_study --replot-only
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import multiprocessing
import os
import time
import urllib.request
from collections import defaultdict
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
from rdkit.Chem import rdDistGeom, rdMolAlign, rdMolDescriptors, rdMolTransforms, rdShapeAlign
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from _david.code.micro_studies.conformer.distpca_platinum500_study import (
    _AXIS_SIGN_FLIPS,
    _HAS_ALIGN_SHAPES_NO_NORM,
    MAX_RMS_MATCHES,
    PROJECT_ROOT,
    REFERENCE_EMBED_SEED,
    _annotate_fdef_heavy,
    _atomic_write_text,
    _build_heavy_stack,
    _canonicalize_conformer_deterministic,
    _greedy_radius_order,
    _greedy_rmsd_select,
    _pairwise_rmsd_condensed,
    _pubchem3d_rmsd_cutoff,
    _single_point_mmff94s_noestat_energies,
)
from _david.code.micro_studies.conformer.nmnat2_alignment_weight_sweep import (
    _roc_auc,
    _tversky_from_tanimoto,
)

matplotlib.use("Agg")
logger = logging.getLogger(__name__)

CACHE_DIR = PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "dude_targets"
OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "dude_kc_enrichment"
DUDE_BASE_URL = "https://dude.docking.org/targets"

# 15 verified zero-radical DUD-E targets stratified into 5 rigid, 5 moderate, 5 flexible
DEFAULT_TARGETS: tuple[str, ...] = (
    # Rigid (0-2 RotB)
    "cah2",
    "mapk2",
    "kith",
    "comt",
    "dpp4",
    # Moderate (3-6 RotB)
    "abl1",
    "parp1",
    "hs90a",
    "fa10",
    "adrb2",
    # Flexible (7+ RotB)
    "vgfr2",
    "egfr",
    "pparg",
    "cdk2",
    "hivpr",
)

K_BUDGETS: tuple[int, ...] = (1, 2, 4, 8, 16)
C_BUDGETS: tuple[int, ...] = (1, 5, 10, 20)
SCORE_RULES: tuple[str, ...] = ("Tanimoto_1:1", "Tversky_0.3_0.7")

# (pipeline_id, cand_engine, query_method, is_oracle)
PIPELINES: tuple[tuple[str, str, str, bool], ...] = (
    ("CF_x_Oracle", "CF", "Oracle_Crystal", True),
    ("CF_x_CF_1.0xRP", "CF", "CF_Best_1.0xRP", False),
    ("CF_x_CF_Fixed05", "CF", "CF_Best_Fixed05", False),
    ("CF_x_CF_Fixed10", "CF", "CF_Best_Fixed10", False),
    ("ETKDGv3_x_Oracle", "ETKDGv3", "Oracle_Crystal", True),
    ("ETKDGv3_x_v3_SP", "ETKDGv3", "ETKDGv3_SP_1.0xRP", False),
    ("ETKDGv3_x_v3_Butina", "ETKDGv3", "ETKDGv3_Butina_1.0xRP", False),
    ("ETKDGv4_x_Oracle", "ETKDGv4", "Oracle_Crystal", True),
    ("ETKDGv4_x_v4_SP", "ETKDGv4", "ETKDGv4_SP_1.0xRP", False),
)

SLICES: tuple[tuple[str, str], ...] = (
    ("all", "All Targets"),
    ("rigid_0_2", "Rigid (0-2 RotB)"),
    ("intermediate_3_6", "Moderate (3-6 RotB)"),
    ("flexible_7plus", "Flexible (7+ RotB)"),
)

_NON_AROM_SP3_RING_ATOM = Chem.MolFromSmarts("[R;!a;^3]")
_UNCHARGER = rdMolStandardize.Uncharger()

# Per-worker state initialized via forkserver initializer
_W_CG_CAND: Any = None
_W_CBase: Any = None
_W_CChem: Any = None
_W_ConfGen: Any = None
_W_REFS: dict[str, tuple[Any, float, float]] = {}  # ref_key -> (ShapeInput, sov, sof)
_W_ENGINE_REF_KEYS: dict[str, list[str]] = {}  # cand_engine -> unique ref_keys to score
_W_PIPELINE_REF_MAP: dict[str, list[str]] = {}  # pipeline_id -> ordered list of ref_keys (len <= 16)
_W_CFG: DudeConfig | None = None


@dataclass(frozen=True)
class DudeConfig:
    """Configuration for the receptor-free DUD-E ``K x C`` enrichment benchmark."""

    targets: tuple[str, ...] = DEFAULT_TARGETS
    cache_dir: Path = CACHE_DIR
    out_dir: Path = OUT_DIR
    max_actives: int = 50
    decoy_ratio: int = 10
    max_heavy_atoms: int = 45
    max_rotatable_bonds: int = 15
    query_m_pool: int = 200
    cand_c_max: int = 20
    cand_max_isomers: int = 4
    conforge_query_timeout_ms: int = 20_000
    conforge_cand_timeout_ms: int = 12_000
    etkdg_query_timeout_s: int = 30
    etkdg_cand_timeout_s: int = 12
    progress_every: int = 50
    n_jobs: int = 4
    seed: int = 42
    resume: bool = True

    def run_params_dict(self) -> dict[str, Any]:
        """Schema-validated parameter fingerprint stored in per-target checkpoints."""
        return {
            "max_actives": self.max_actives,
            "decoy_ratio": self.decoy_ratio,
            "max_heavy_atoms": self.max_heavy_atoms,
            "max_rotatable_bonds": self.max_rotatable_bonds,
            "query_m_pool": self.query_m_pool,
            "cand_c_max": self.cand_c_max,
            "cand_max_isomers": self.cand_max_isomers,
            "seed": self.seed,
        }


def _safe_float(v: Any, ndigits: int = 4) -> float | None:
    """Convert finite floats for strict JSON (``NaN``/``inf`` -> ``None``)."""
    return round(float(v), ndigits) if isinstance(v, (int, float)) and math.isfinite(v) else None


def _uncharged_ik14(mol: Chem.Mol) -> str:
    """14-char connectivity InChIKey after uncharging (matches protomers/sulfonamides/tautomers)."""
    try:
        work = Chem.RemoveHs(Chem.Mol(mol))
        unch = _UNCHARGER.uncharge(work)
        ik = Chem.MolToInchiKey(unch)
        if ik and len(ik) >= 14:
            return ik[:14]
    except Exception:
        pass
    try:
        return Chem.MolToInchiKey(Chem.RemoveHs(Chem.Mol(mol)))[:14]
    except Exception:
        return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), isomericSmiles=False)


def _stereo_smiles_carbon(mol: Chem.Mol | None) -> str:
    """Canonical isomeric SMILES ignoring invertible chiral tags on protonated amines ``[N@H+]``.

    Removes explicit Hs *before* inspecting ``GetTotalNumHs(includeNeighbors=True)`` so explicit-H
    3D conformers from CONFORGE/ETKDG match implicit-H 2D graphs identically.
    """
    if mol is None or mol.GetNumConformers() == 0:
        return ""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        nh = Chem.RemoveHs(probe)
        for atom in nh.GetAtoms():
            if atom.GetAtomicNum() == 7 and atom.GetTotalNumHs(includeNeighbors=True) > 0:
                atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
        return Chem.MolToSmiles(nh, isomericSmiles=True)
    except Exception:
        return ""


def _canonical_smiles_no_amine_chiral(mol_2d: Chem.Mol) -> str:
    """Canonical isomeric SMILES of 2D graph matching :func:`_stereo_smiles_carbon`."""
    probe = Chem.RemoveHs(Chem.Mol(mol_2d))
    for atom in probe.GetAtoms():
        if atom.GetAtomicNum() == 7 and atom.GetTotalNumHs(includeNeighbors=True) > 0:
            atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(probe, isomericSmiles=True)


def _download_with_retries(url: str, dest: Path, *, timeout_s: int = 30, retries: int = 4) -> None:
    """Download ``url`` into ``dest`` atomically with exponential backoff."""
    if dest.is_file() and dest.stat().st_size > 0:
        return
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DrugEx-Research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            if not text.strip():
                raise RuntimeError(f"Empty response from {url}")
            _atomic_write_text(dest, text)
            return
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (2**attempt))
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_err!r}")


def _ensure_dude_target(target: str, cache_dir: Path) -> Path:
    """Ensure ``crystal_ligand.mol2``, ``actives_final.ism``, and ``decoys_final.ism`` are cached."""
    tdir = cache_dir / target
    tdir.mkdir(parents=True, exist_ok=True)
    for fname in ("crystal_ligand.mol2", "actives_final.ism", "decoys_final.ism"):
        _download_with_retries(f"{DUDE_BASE_URL}/{target}/{fname}", tdir / fname)
    return tdir


def _parse_and_filter_ism(
    path: Path, *, max_ha: int, max_rb: int, exclude_ik14: set[str]
) -> list[tuple[str, str, str, str]]:
    """Parse DUD-E ``.ism`` file into deduplicated ``(mol_id, canon_smi, murcko_smi, ik14)`` tuples.

    Deduplicates by uncharged InChIKey connectivity (``ik14``) so duplicate Epik protomers and
    protomer/tautomer variants of the crystal query or actives never leak across cohorts.
    """
    seen_ik14: set[str] = set()
    out: list[tuple[str, str, str, str]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        parts = raw.strip().split()
        if not parts:
            continue
        smi_in = parts[0]
        if "." in smi_in:
            continue
        mol = Chem.MolFromSmiles(smi_in)
        if mol is None:
            continue
        if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
            continue
        nha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol))
        rb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        if nha < 5 or nha > max_ha or rb > max_rb:
            continue
        ik14 = _uncharged_ik14(mol)
        if ik14 in seen_ik14 or ik14 in exclude_ik14:
            continue
        seen_ik14.add(ik14)
        canon = Chem.MolToSmiles(mol, isomericSmiles=True)
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or canon
        except Exception:
            scaf = canon
        mid = parts[-1] if len(parts) >= 2 else f"mol_{line_no}"
        out.append((mid, canon, scaf, ik14))
    return out


def _sample_decoys_ism(
    path: Path,
    *,
    max_ha: int,
    max_rb: int,
    exclude_ik14: set[str],
    n_want: int,
    seed: int,
) -> list[tuple[str, str, str]]:
    """Uniformly sample up to ``n_want`` unique decoys via shuffled early-stop parsing.

    Shuffles raw lines once and stops as soon as ``n_want`` filtered, ``uncharged_ik14``-unique,
    non-leaking decoys are collected — ~50-70x faster than parsing all 30k-40k decoy lines on
    large DUD-E targets while preserving exact uniform sampling across unique protomers.
    """
    raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw_lines))
    seen_ik14: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for idx in order:
        if len(out) >= n_want:
            break
        parts = raw_lines[int(idx)].split()
        if not parts:
            continue
        smi_in = parts[0]
        if "." in smi_in:
            continue
        mol = Chem.MolFromSmiles(smi_in)
        if mol is None:
            continue
        if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
            continue
        nha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol))
        rb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        if nha < 5 or nha > max_ha or rb > max_rb:
            continue
        ik14 = _uncharged_ik14(mol)
        if ik14 in seen_ik14 or ik14 in exclude_ik14:
            continue
        seen_ik14.add(ik14)
        canon = Chem.MolToSmiles(mol, isomericSmiles=True)
        mid = parts[-1] if len(parts) >= 2 else f"dec_{int(idx)}"
        out.append((mid, canon, ik14))
    return out


def _select_scaffold_diverse_actives(
    actives: list[tuple[str, str, str, str]], *, max_actives: int, seed: int
) -> list[tuple[str, str, str, str]]:
    """Round-robin sample 1 active per unique Bemis-Murcko scaffold to suppress analogue bias."""
    if len(actives) <= max_actives:
        return list(actives)
    rng = np.random.default_rng(seed)
    by_scaf: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for item in actives:
        by_scaf[item[2]].append(item)
    scaf_keys = sorted(by_scaf.keys())
    rng.shuffle(scaf_keys)
    for k in scaf_keys:
        idx = list(rng.permutation(len(by_scaf[k])))
        by_scaf[k] = [by_scaf[k][i] for i in idx]

    picked: list[tuple[str, str, str]] = []
    round_idx = 0
    while len(picked) < max_actives:
        added_any = False
        for k in scaf_keys:
            bucket = by_scaf[k]
            if round_idx < len(bucket):
                picked.append(bucket[round_idx])
                added_any = True
                if len(picked) >= max_actives:
                    break
        if not added_any:
            break
        round_idx += 1
    return picked


def _build_query_banks(
    crys_mol: Chem.Mol, cfg: DudeConfig
) -> tuple[dict[str, Any], dict[str, str], dict[str, list[str]]]:
    """Generate query crystal metadata + all 7 query conformer banks (``M = 200``, ``K <= 16``).

    Returns ``(query_meta, unique_ref_blocks, pipeline_ref_keys)``.
    """
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    Chem.AssignStereochemistryFrom3D(crys_mol)
    crys_nh = Chem.RemoveHs(Chem.Mol(crys_mol))
    query_smi_raw = Chem.MolToSmiles(crys_nh, isomericSmiles=True)
    mol_2d_raw = Chem.MolFromSmiles(query_smi_raw)
    if mol_2d_raw is None:
        raise ValueError(f"Failed to parse query SMILES {query_smi_raw!r}")

    expected_carbon = _canonical_smiles_no_amine_chiral(mol_2d_raw)
    query_ik14 = _uncharged_ik14(mol_2d_raw)
    mol_2d = Chem.MolFromSmiles(expected_carbon)
    if mol_2d is None:
        raise ValueError(f"Failed to parse amine-normalized SMILES {expected_carbon!r}")
    nha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol_2d))
    rot_b = int(rdMolDescriptors.CalcNumRotatableBonds(mol_2d))
    nara = len(mol_2d.GetSubstructMatches(_NON_AROM_SP3_RING_ATOM))
    eff_rot = round(rot_b + nara / 5.0, 2)
    rmsd_pred = _pubchem3d_rmsd_cutoff(mol_2d)
    flex_bin = (
        "rigid_0_2" if rot_b <= 2 else ("intermediate_3_6" if rot_b <= 6 else "flexible_7plus")
    )
    k_max = max(K_BUDGETS)

    # 1. CONFORGE Systematic Best query pool (uses expected_carbon so invertible [N@H+] isn't locked)
    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = True
    s.minRMSD = 0.3
    s.energyWindow = 15.0
    s.maxNumOutputConformers = int(cfg.query_m_pool)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = int(cfg.conforge_query_timeout_ms)

    cf_mols: list[Chem.Mol] = []
    cmol = CChem.BasicMolecule()
    if CChem.parseSMILES(expected_carbon, cmol):
        ConfGen.prepareForConformerGeneration(cmol)
        rc = cg.generate(cmol)
        to_codes = {
            getattr(ConfGen.ReturnCode, "TIMEOUT", -999),
            getattr(ConfGen.ReturnCode, "FRAGMENT_CONF_GEN_TIMEOUT", -999),
        }
        if rc not in to_codes and int(cg.getNumConformers()) > 0:
            cg.setConformers(cmol)
            oss = CBase.StringIOStream()
            writer = CChem.SDFMolecularGraphWriter(oss)
            CChem.setMultiConfExportParameter(writer, True)
            CChem.setCoordinatesDimensionParameter(writer, 3)
            writer.write(cmol)
            writer.close()
            suppl = Chem.SDMolSupplier()
            suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
            for rd_m in suppl:
                if rd_m is not None and _stereo_smiles_carbon(rd_m) == expected_carbon:
                    cf_mols.append(rd_m)

    # 2. ETKDGv3 & ETKDGv4 query pools (chunked, early random-coord fallback, carbon-stereo filter)
    def _embed_query_etkdg(version: int) -> list[Chem.Mol]:
        t0 = time.perf_counter()
        emb = Chem.AddHs(Chem.Mol(mol_2d))
        n_threads = min(4, max(1, cfg.n_jobs))
        chunk_size = min(50 if n_threads > 1 else 10, max(1, cfg.query_m_pool))
        per_chunk_timeout = max(12, math.ceil(cfg.etkdg_query_timeout_s / max(1, math.ceil(cfg.query_m_pool / chunk_size))) + 5)

        def _make_p(seed: int, t_lim: int, rand: bool) -> Any:
            p = rdDistGeom.ETKDGv4() if version == 4 else rdDistGeom.ETKDGv3()
            p.randomSeed = int(seed)
            p.numThreads = n_threads
            p.clearConfs = False
            p.pruneRmsThresh = -1.0
            p.timeout = max(1, int(t_lim))
            p.useRandomCoords = bool(rand)
            if version == 4:
                p.embedForceField = rdDistGeom.EmbedFF.UFF
                p.initialEmbeddingMode = (
                    rdDistGeom.RANDOM_COORDINATE_EMBEDDING if rand else rdDistGeom.DG_EMBEDDING
                )
            return p

        remaining = int(cfg.query_m_pool)
        chunk_idx = 0
        while remaining > 0 and (time.perf_counter() - t0) < float(cfg.etkdg_query_timeout_s):
            n_now = min(chunk_size, remaining)
            left_s = max(1, int(math.ceil(cfg.etkdg_query_timeout_s - (time.perf_counter() - t0))))
            rdDistGeom.EmbedMultipleConfs(
                emb,
                numConfs=n_now,
                params=_make_p(REFERENCE_EMBED_SEED + 100 * chunk_idx, min(per_chunk_timeout, left_s), False),
            )
            remaining -= n_now
            chunk_idx += 1
            if chunk_idx >= 2 and emb.GetNumConformers() == 0:
                break

        if emb.GetNumConformers() == 0:
            remaining = int(cfg.query_m_pool)
            chunk_idx = 0
            t_fb = time.perf_counter()
            while remaining > 0 and (time.perf_counter() - t_fb) < float(cfg.etkdg_query_timeout_s):
                n_now = min(chunk_size, remaining)
                left_s = max(1, int(math.ceil(cfg.etkdg_query_timeout_s - (time.perf_counter() - t_fb))))
                rdDistGeom.EmbedMultipleConfs(
                    emb,
                    numConfs=n_now,
                    params=_make_p(REFERENCE_EMBED_SEED + 10_000 + 100 * chunk_idx, min(per_chunk_timeout, left_s), True),
                )
                remaining -= n_now
                chunk_idx += 1

        out_m: list[Chem.Mol] = []
        for conf in emb.GetConformers():
            if conf.GetId() < 0:
                continue
            single = Chem.Mol(emb, True)
            single.AddConformer(conf, assignId=True)
            if _stereo_smiles_carbon(single) == expected_carbon:
                out_m.append(single)
        return out_m

    v3_mols = _embed_query_etkdg(3)
    v4_mols = _embed_query_etkdg(4)
    if not cf_mols or not v3_mols or not v4_mols:
        logger.warning(
            f"Empty query conformer pool detected for {expected_carbon[:40]}: "
            f"CF={len(cf_mols)}, v3={len(v3_mols)}, v4={len(v4_mols)}"
        )

    # Select ordered indices for every query method
    method_pools: dict[str, list[tuple[str, int, Chem.Mol]]] = {
        "Oracle_Crystal": [("oracle", 0, crys_nh)]
    }
    if cf_mols:
        i_rp = _greedy_rmsd_select(cf_mols, 1.0 * rmsd_pred, k_max)
        i_05 = _greedy_rmsd_select(cf_mols, 0.5, k_max)
        i_10 = _greedy_rmsd_select(cf_mols, 1.0, k_max)
        method_pools["CF_Best_1.0xRP"] = [("cf", i, cf_mols[i]) for i in i_rp]
        method_pools["CF_Best_Fixed05"] = [("cf", i, cf_mols[i]) for i in i_05]
        method_pools["CF_Best_Fixed10"] = [("cf", i, cf_mols[i]) for i in i_10]
    else:
        for kname in ("CF_Best_1.0xRP", "CF_Best_Fixed05", "CF_Best_Fixed10"):
            method_pools[kname] = []

    def _select_etkdg_sp_butina(
        pool: list[Chem.Mol], tag: str, *, include_butina: bool
    ) -> None:
        if not pool:
            method_pools[f"{tag}_SP_1.0xRP"] = []
            if include_butina:
                method_pools[f"{tag}_Butina_1.0xRP"] = []
            return
        h_stack = _build_heavy_stack(pool)
        dists, rmat = _pairwise_rmsd_condensed(h_stack)
        emb_sp = Chem.Mol(pool[0], True)
        for m in pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_order = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        sp_idx = _greedy_radius_order(rmat, sp_order, 1.0 * rmsd_pred, k_max)
        method_pools[f"{tag}_SP_1.0xRP"] = [(tag, i, pool[i]) for i in sp_idx]
        if include_butina:
            clusters = (
                ((0,),)
                if len(pool) == 1
                else Butina.ClusterData(dists, len(pool), rmsd_pred, isDistData=True, reordering=True)
            )
            but_idx = [int(c[0]) for c in clusters[:k_max]]
            method_pools[f"{tag}_Butina_1.0xRP"] = [(tag, i, pool[i]) for i in but_idx]

    _select_etkdg_sp_butina(v3_mols, "ETKDGv3", include_butina=True)
    _select_etkdg_sp_butina(v4_mols, "ETKDGv4", include_butina=False)

    # Deduplicate unique reference mol blocks + compute query crystal RMSD per method x K
    unique_ref_blocks: dict[str, str] = {}
    query_rmsds: dict[str, dict[str, float | None]] = {}
    query_keffs: dict[str, dict[str, int]] = {}
    for mname, entries in method_pools.items():
        rmsd_vals: list[float] = []
        for ptag, ci, mol in entries:
            rkey = f"{ptag}_{ci}"
            if rkey not in unique_ref_blocks:
                unique_ref_blocks[rkey] = Chem.MolToMolBlock(Chem.RemoveHs(Chem.Mol(mol)))
            try:
                rv = float(
                    rdMolAlign.GetBestRMS(
                        Chem.RemoveHs(Chem.Mol(mol)), crys_nh, maxMatches=MAX_RMS_MATCHES
                    )
                )
            except Exception:
                rv = float("nan")
            rmsd_vals.append(rv)
        if mname == "Oracle_Crystal":
            query_rmsds[mname] = {"k1": 0.0}
            query_keffs[mname] = {"k1": 1}
        else:
            query_rmsds[mname] = {}
            query_keffs[mname] = {}
            for k in K_BUDGETS:
                sub = [x for x in rmsd_vals[:k] if math.isfinite(x)]
                query_rmsds[mname][f"k{k}"] = _safe_float(min(sub), 4) if sub else None
                query_keffs[mname][f"k{k}"] = min(k, len(entries))

    pipeline_ref_keys: dict[str, list[str]] = {}
    for pid, _eng, qmeth, _is_or in PIPELINES:
        pipeline_ref_keys[pid] = [f"{ptag}_{ci}" for ptag, ci, _ in method_pools[qmeth]]

    query_meta: dict[str, Any] = {
        "query_smiles": expected_carbon,
        "query_ik14": query_ik14,
        "nha": nha,
        "rot_bonds": rot_b,
        "eff_rot": eff_rot,
        "rmsd_pred": rmsd_pred,
        "flex_bin": flex_bin,
        "n_pool_cf": len(cf_mols),
        "n_pool_v3": len(v3_mols),
        "n_pool_v4": len(v4_mols),
        "query_rmsds": query_rmsds,
        "query_keffs": query_keffs,
    }
    return query_meta, unique_ref_blocks, pipeline_ref_keys


def _init_dude_worker(
    ref_blocks: dict[str, str],
    pipeline_ref_keys: dict[str, list[str]],
    cfg: DudeConfig,
) -> None:
    """Initialize per-worker ``CONFORGE`` candidate generator and pre-prepared query ``ShapeInput``s."""
    global _W_CG_CAND, _W_CBase, _W_CChem, _W_ConfGen
    global _W_REFS, _W_ENGINE_REF_KEYS, _W_PIPELINE_REF_MAP, _W_CFG
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase, _W_CChem, _W_ConfGen = CBase, CChem, ConfGen
    _W_CFG = cfg
    _W_PIPELINE_REF_MAP = pipeline_ref_keys

    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = True
    s.minRMSD = 0.5
    s.energyWindow = 15.0
    s.maxNumOutputConformers = int(cfg.cand_c_max)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = int(cfg.conforge_cand_timeout_ms)
    _W_CG_CAND = cg

    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False
    _W_REFS = {}
    for rkey, mb in ref_blocks.items():
        rm = Chem.MolFromMolBlock(mb, removeHs=False)
        if rm is None:
            raise RuntimeError(f"Worker failed to reconstruct query reference {rkey!r}")
        _annotate_fdef_heavy(rm)
        _canonicalize_conformer_deterministic(rm, 0)
        si = rdShapeAlign.PrepareConformer(rm, 0, opts)
        _W_REFS[rkey] = (si, float(si.sov), float(si.sof))

    _W_ENGINE_REF_KEYS = {"CF": [], "ETKDGv3": [], "ETKDGv4": []}
    seen_eng: dict[str, set[str]] = {e: set() for e in _W_ENGINE_REF_KEYS}
    for pid, eng, _qm, _io in PIPELINES:
        for rk in pipeline_ref_keys.get(pid, []):
            if rk in _W_REFS and rk not in seen_eng[eng]:
                seen_eng[eng].add(rk)
                _W_ENGINE_REF_KEYS[eng].append(rk)


def _gen_cand_confs_ranked(
    smi: str, engine: str, cfg: DudeConfig
) -> list[tuple[int, Chem.Mol]]:
    """Generate ``(rank_within_iso, heavy_mol)`` conformers across up to ``cand_max_isomers``."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    iso_opts = StereoEnumerationOptions(
        tryEmbedding=False,
        unique=True,
        onlyUnassigned=True,
        maxIsomers=int(cfg.cand_max_isomers),
        rand=int(cfg.seed),
    )
    try:
        isos = list(EnumerateStereoisomers(mol, options=iso_opts))[: int(cfg.cand_max_isomers)]
    except Exception:
        isos = [mol]

    out: list[tuple[int, Chem.Mol]] = []
    if engine == "CF":
        to_codes = {
            getattr(_W_ConfGen.ReturnCode, "TIMEOUT", -999),
            getattr(_W_ConfGen.ReturnCode, "FRAGMENT_CONF_GEN_TIMEOUT", -999),
        }
        for iso in isos:
            iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
            try:
                cmol = _W_CChem.BasicMolecule()
                if not _W_CChem.parseSMILES(iso_smi, cmol):
                    continue
                _W_ConfGen.prepareForConformerGeneration(cmol)
                rc = _W_CG_CAND.generate(cmol)
                if rc in to_codes or int(_W_CG_CAND.getNumConformers()) <= 0:
                    continue
                _W_CG_CAND.setConformers(cmol)
                oss = _W_CBase.StringIOStream()
                writer = _W_CChem.SDFMolecularGraphWriter(oss)
                _W_CChem.setMultiConfExportParameter(writer, True)
                _W_CChem.setCoordinatesDimensionParameter(writer, 3)
                writer.write(cmol)
                writer.close()
                suppl = Chem.SDMolSupplier()
                suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
                rank = 0
                for rd_m in suppl:
                    if rd_m is not None:
                        out.append((rank, Chem.RemoveHs(rd_m)))
                        rank += 1
                        if rank >= cfg.cand_c_max:
                            break
            except Exception:
                continue
        return out

    # ETKDGv3 or ETKDGv4 candidate generation (exact DrugEx production pruneRmsThresh=0.5 A)
    version = 4 if engine == "ETKDGv4" else 3
    for iso in isos:
        try:
            emb = Chem.AddHs(Chem.Mol(iso))
            p = rdDistGeom.ETKDGv4() if version == 4 else rdDistGeom.ETKDGv3()
            p.randomSeed = int(cfg.seed)
            p.numThreads = 1
            p.pruneRmsThresh = 0.5
            p.timeout = int(cfg.etkdg_cand_timeout_s)
            if version == 4:
                p.initialEmbeddingMode = rdDistGeom.DG_EMBEDDING
                p.embedForceField = rdDistGeom.EmbedFF.UFF
            cids = list(rdDistGeom.EmbedMultipleConfs(emb, numConfs=int(cfg.cand_c_max), params=p))
            if not cids:
                p.useRandomCoords = True
                if version == 4:
                    p.initialEmbeddingMode = rdDistGeom.RANDOM_COORDINATE_EMBEDDING
                cids = list(
                    rdDistGeom.EmbedMultipleConfs(emb, numConfs=int(cfg.cand_c_max), params=p)
                )
            rank = 0
            for cid in cids:
                if cid < 0:
                    continue
                single = Chem.Mol(emb, True)
                single.AddConformer(emb.GetConformer(cid), assignId=True)
                out.append((rank, Chem.RemoveHs(single)))
                rank += 1
                if rank >= cfg.cand_c_max:
                    break
        except Exception:
            continue
    return out


def _score_one_candidate(args: tuple[str, str, int]) -> dict[str, Any]:
    """Score one DUD-E active or decoy across all 3 engines and all ``(K, C)`` cells."""
    mid, smi, is_active = args
    cfg = _W_CFG
    assert cfg is not None
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False

    row: dict[str, Any] = {"id": mid, "is_active": int(is_active)}

    for eng in ("CF", "ETKDGv3", "ETKDGv4"):
        ranked_confs = _gen_cand_confs_ranked(smi, eng, cfg)
        row[f"n_confs_{eng}"] = len(ranked_confs)
        ref_keys = _W_ENGINE_REF_KEYS.get(eng, [])

        # Prepare candidate flips once per conformer
        prep_cands: list[tuple[int, list[Chem.Mol], float, float]] = []
        for rank_i, hm in ranked_confs:
            work = Chem.Mol(hm)
            _annotate_fdef_heavy(work)
            _canonicalize_conformer_deterministic(work, 0)
            si0 = rdShapeAlign.PrepareConformer(work, 0, opts)
            sov_q, sof_q = float(si0.sov), float(si0.sof)
            flips: list[Chem.Mol] = []
            for sx, sy, sz in _AXIS_SIGN_FLIPS:
                cp = Chem.Mol(work)
                if sx < 0.0 or sy < 0.0 or sz < 0.0:
                    rdMolTransforms.TransformConformer(
                        cp.GetConformer(0), np.diag([sx, sy, sz, 1.0])
                    )
                flips.append(cp)
            prep_cands.append((rank_i, flips, sov_q, sof_q))

        # Compute per-(ref_key, c_budget) max Tanimoto & max Tversky_0.3_0.7 in a single pass
        ref_c_tan: dict[str, dict[int, float]] = {
            rk: {c: 0.0 for c in C_BUDGETS} for rk in ref_keys
        }
        ref_c_tv: dict[str, dict[int, float]] = {
            rk: {c: 0.0 for c in C_BUDGETS} for rk in ref_keys
        }

        for rank_i, flips, sov_q, sof_q in prep_cands:
            elig_cs = [c for c in C_BUDGETS if rank_i < c]
            if not elig_cs:
                continue
            for rk in ref_keys:
                ref_si, sov_r, sof_r = _W_REFS[rk]
                best_tan = 0.0
                best_tv = 0.0
                for fm in flips:
                    try:
                        p_si = rdShapeAlign.PrepareConformer(fm, 0, opts)
                        st_r, ct_r, _ = rdShapeAlign.AlignShapes(ref_si, p_si, opt_param=0.5)
                        st, ct = float(st_r), float(ct_r)
                    except Exception:
                        continue
                    if math.isfinite(st) and math.isfinite(ct):
                        tan = st + ct
                        if tan > best_tan:
                            best_tan = tan
                        tv = _tversky_from_tanimoto(st, sov_r, sov_q, 0.3, 0.7) + _tversky_from_tanimoto(
                            ct, sof_r, sof_q, 0.3, 0.7
                        )
                        if tv > best_tv:
                            best_tv = tv
                t_map = ref_c_tan[rk]
                v_map = ref_c_tv[rk]
                for c in elig_cs:
                    if best_tan > t_map[c]:
                        t_map[c] = best_tan
                    if best_tv > v_map[c]:
                        v_map[c] = best_tv

        # Slice out every (K, C) cell for all pipelines using this candidate engine
        for pid, p_eng, _qmeth, is_oracle in PIPELINES:
            if p_eng != eng:
                continue
            ordered_rks = _W_PIPELINE_REF_MAP.get(pid, [])
            ks_use = (1,) if is_oracle else K_BUDGETS
            for c in C_BUDGETS:
                cur_tan = 0.0
                cur_tv = 0.0
                pos_idx = 0
                for k in ks_use:
                    while pos_idx < min(k, len(ordered_rks)):
                        rk = ordered_rks[pos_idx]
                        if rk in ref_c_tan:
                            if ref_c_tan[rk][c] > cur_tan:
                                cur_tan = ref_c_tan[rk][c]
                            if ref_c_tv[rk][c] > cur_tv:
                                cur_tv = ref_c_tv[rk][c]
                        pos_idx += 1
                    row[f"{pid}_Tan_k{k}_c{c}"] = round(cur_tan, 6)
                    row[f"{pid}_Tv03_k{k}_c{c}"] = round(cur_tv, 6)

    return row


def _bedroc_exact(scores: np.ndarray, labels: np.ndarray, alpha: float = 20.0) -> float:
    """Exact tie-expectation Truchon & Bayly (2007) ``BEDROC(alpha)`` on ``[0, 1]``.

    Averages the exponential rank weights ``exp(-alpha * r / N)`` across each tie block (exact
    analytical expectation over all uniform tie permutations, avoiding Jensen's inequality bias).
    """
    n_tot = len(scores)
    n_act = int(np.sum(labels == 1))
    if n_tot == 0 or n_act == 0 or n_act == n_tot:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]
    rank_w = np.exp(-alpha * np.arange(1, n_tot + 1, dtype=np.float64) / n_tot)
    weights = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and s_sorted[j] == s_sorted[i]:
            j += 1
        weights[i:j] = float(np.mean(rank_w[i:j]))
        i = j

    ra = n_act / n_tot
    exp_sum = float(np.sum(weights[y_sorted == 1]))
    denom_rand = (1.0 - math.exp(-alpha)) / (math.exp(alpha / n_tot) - 1.0)
    rie = (exp_sum / n_act) / (denom_rand / n_tot)
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    if abs(rie_max - rie_min) <= 1e-12:
        return float("nan")
    val = (rie - rie_min) / (rie_max - rie_min)
    return max(0.0, min(1.0, val))


def _ef_exact(scores: np.ndarray, labels: np.ndarray, frac: float) -> float:
    """Exact tie-aware Enrichment Factor at top fraction ``frac`` (e.g. ``0.01`` or ``0.05``)."""
    n_tot = len(scores)
    n_act = int(np.sum(labels == 1))
    if n_tot == 0 or n_act == 0:
        return float("nan")
    k = max(1, int(math.floor(frac * n_tot)))
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    thresh = s_sorted[k - 1]
    above = s_sorted > thresh
    eq = s_sorted == thresh
    n_above = int(np.sum(above))
    hits_above = float(np.sum(y_sorted[above] == 1))
    rem = k - n_above
    n_eq = int(np.sum(eq))
    hits_eq = float(np.sum(y_sorted[eq] == 1))
    expected_hits = hits_above + (rem * (hits_eq / n_eq) if n_eq > 0 else 0.0)
    return float((expected_hits / k) / (n_act / n_tot))


def _evaluate_target_metrics(
    target: str,
    query_meta: dict[str, Any],
    df: pd.DataFrame,
    n_act_tot: int,
    n_dec_tot: int,
    wall_s: float,
) -> dict[str, Any]:
    """Compute all enrichment & score-inflation metrics for one completed DUD-E target."""
    labels = df["is_active"].to_numpy(dtype=int)
    act_mask = labels == 1
    dec_mask = labels == 0

    fail_rates = {}
    for eng in ("CF", "ETKDGv3", "ETKDGv4"):
        nc = df[f"n_confs_{eng}"].to_numpy(dtype=int)
        fail_rates[eng] = {
            "act_fail_pct": round(100.0 * float(np.mean(nc[act_mask] == 0)), 2),
            "dec_fail_pct": round(100.0 * float(np.mean(nc[dec_mask] == 0)), 2),
        }

    cell_rows: list[dict[str, Any]] = []
    for rule_short, rule_name in (("Tan", "Tanimoto_1:1"), ("Tv03", "Tversky_0.3_0.7")):
        for pid, eng, qmeth, is_oracle in PIPELINES:
            ks_use = (1,) if is_oracle else K_BUDGETS
            for k in ks_use:
                for c in C_BUDGETS:
                    col = f"{pid}_{rule_short}_k{k}_c{c}"
                    vals = np.nan_to_num(df[col].to_numpy(dtype=float), nan=0.0)
                    a_vals = vals[act_mask]
                    d_vals = vals[dec_mask]
                    auc = _roc_auc(a_vals, d_vals)
                    bed20 = _bedroc_exact(vals, labels, alpha=20.0)
                    ef1 = _ef_exact(vals, labels, 0.01)
                    ef5 = _ef_exact(vals, labels, 0.05)
                    act_med = float(np.median(a_vals))
                    dec_p90 = float(np.quantile(d_vals, 0.90))
                    cell_rows.append(
                        {
                            "target": target,
                            "flex_bin": query_meta["flex_bin"],
                            "query_rot_bonds": query_meta["rot_bonds"],
                            "query_eff_rot": query_meta["eff_rot"],
                            "query_nha": query_meta["nha"],
                            "query_rmsd_pred": query_meta["rmsd_pred"],
                            "rule": rule_name,
                            "pipeline": pid,
                            "cand_engine": eng,
                            "query_method": qmeth,
                            "is_oracle": int(is_oracle),
                            "k": int(k),
                            "c": int(c),
                            "query_rmsd": query_meta["query_rmsds"][qmeth].get(f"k{k}"),
                            "query_keff": query_meta["query_keffs"][qmeth].get(f"k{k}"),
                            "auc": _safe_float(auc, 4),
                            "bedroc20": _safe_float(bed20, 4),
                            "ef1": _safe_float(ef1, 3),
                            "ef5": _safe_float(ef5, 3),
                            "act_med": round(act_med, 4),
                            "dec_p90": round(dec_p90, 4),
                            "act_minus_dec_p90": round(act_med - dec_p90, 4),
                        }
                    )

    return {
        "target": target,
        "n_actives": int(n_act_tot),
        "n_decoys": int(n_dec_tot),
        "wall_s": round(wall_s, 2),
        "query_meta": query_meta,
        "fail_rates": fail_rates,
        "cells": cell_rows,
    }


def _run_one_target(target: str, cfg: DudeConfig) -> dict[str, Any]:
    """Download, build query banks, score all actives/decoys, and checkpoint one DUD-E target."""
    t0 = time.perf_counter()
    tdir = _ensure_dude_target(target, cfg.cache_dir)
    crys = Chem.MolFromMol2File(str(tdir / "crystal_ligand.mol2"), sanitize=True, removeHs=False)
    if crys is None:
        raise RuntimeError(f"Could not parse crystal_ligand.mol2 for {target}")

    query_meta, unique_ref_blocks, pipeline_ref_keys = _build_query_banks(crys, cfg)
    q_excl_ik14 = {str(query_meta["query_ik14"])}

    all_actives = _parse_and_filter_ism(
        tdir / "actives_final.ism",
        max_ha=cfg.max_heavy_atoms,
        max_rb=cfg.max_rotatable_bonds,
        exclude_ik14=q_excl_ik14,
    )
    picked_actives = _select_scaffold_diverse_actives(
        all_actives, max_actives=cfg.max_actives, seed=cfg.seed
    )
    act_ik14 = {x[3] for x in picked_actives}

    wanted_dec = cfg.decoy_ratio * len(picked_actives)
    dec_seed = cfg.seed + sum(ord(ch) for ch in target)
    picked_decoys = _sample_decoys_ism(
        tdir / "decoys_final.ism",
        max_ha=cfg.max_heavy_atoms,
        max_rb=cfg.max_rotatable_bonds,
        exclude_ik14=q_excl_ik14 | act_ik14,
        n_want=wanted_dec,
        seed=dec_seed,
    )
    if len(picked_decoys) < wanted_dec:
        logger.warning(
            f"[{target}] Only {len(picked_decoys)} filtered decoys available (wanted {wanted_dec} for "
            f"{cfg.decoy_ratio}:1 ratio with {len(picked_actives)} actives)."
        )

    tasks: list[tuple[str, str, int]] = [
        (f"ACT_{mid}", smi, 1) for mid, smi, _, _ in picked_actives
    ] + [(f"DEC_{mid}", smi, 0) for mid, smi, _ in picked_decoys]

    logger.info(
        f"[{target}] flex={query_meta['flex_bin']} (RotB={query_meta['rot_bonds']}, ER={query_meta['eff_rot']}) | "
        f"{len(picked_actives)} scaffold-diverse actives + {len(picked_decoys)} decoys "
        f"({len(unique_ref_blocks)} unique query refs) using {cfg.n_jobs} workers..."
    )

    mp_ctx = multiprocessing.get_context("forkserver")
    rows: list[dict[str, Any]] = []
    t_pool = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=cfg.n_jobs,
        mp_context=mp_ctx,
        initializer=_init_dude_worker,
        initargs=(unique_ref_blocks, pipeline_ref_keys, cfg),
    ) as pool:
        futures = [pool.submit(_score_one_candidate, item) for item in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
            n_done = len(rows)
            if (
                cfg.progress_every > 0
                and n_done % cfg.progress_every == 0
                and n_done < len(tasks)
            ):
                dt = time.perf_counter() - t_pool
                rate = dt / n_done
                eta_min = (len(tasks) - n_done) * rate / 60.0
                logger.info(
                    f"[{target}] {n_done}/{len(tasks)} ({100.0 * n_done / len(tasks):.1f}%) | "
                    f"{rate:.2f} s/mol | ETA {eta_min:.1f} min"
                )

    df = pd.DataFrame(rows)
    wall_s = time.perf_counter() - t0
    summary = _evaluate_target_metrics(
        target, query_meta, df, len(picked_actives), len(picked_decoys), wall_s
    )
    summary["run_params"] = cfg.run_params_dict()

    # True atomic fsync checkpoint per target (.tsv.gz + _summary.json)
    t_out = cfg.out_dir / "targets"
    t_out.mkdir(parents=True, exist_ok=True)
    scores_gz = t_out / f"{target}_scores.tsv.gz"
    tmp_gz = scores_gz.with_name(f".{scores_gz.name}.tmp.{os.getpid()}")
    try:
        with tmp_gz.open("wb") as raw_fh:
            with gzip.GzipFile(filename=scores_gz.name, mode="wb", fileobj=raw_fh) as gz_fh:
                gz_fh.write(df.to_csv(sep="\t", index=False).encode("utf-8"))
            raw_fh.flush()
            os.fsync(raw_fh.fileno())
        os.replace(tmp_gz, scores_gz)
    except Exception:
        tmp_gz.unlink(missing_ok=True)
        raise
    _atomic_write_text(
        t_out / f"{target}_summary.json",
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
    )
    logger.info(f"[{target}] DONE in {wall_s / 60.0:.1f} min ({wall_s / max(len(tasks), 1):.2f} s/mol)")
    return summary


def _aggregate_and_plot(summaries: list[dict[str, Any]], cfg: DudeConfig) -> None:
    """Aggregate per-target summaries into tables, static figures, HTML dashboard, and ``REPORT.md``."""
    all_cells: list[dict[str, Any]] = []
    for s in summaries:
        all_cells.extend(s["cells"])
    if not all_cells:
        raise RuntimeError("No target cells found to aggregate.")

    cell_df = pd.DataFrame(all_cells)
    _atomic_write_text(cfg.out_dir / "summary_by_target.tsv", cell_df.to_csv(sep="\t", index=False))

    # Build Oracle lookup per (target, rule, cand_engine, c) for "% of Oracle Crystal BEDROC"
    oracle_df = cell_df[cell_df["is_oracle"] == 1][
        ["target", "rule", "cand_engine", "c", "bedroc20", "ef1", "auc"]
    ].rename(
        columns={"bedroc20": "oracle_bedroc20", "ef1": "oracle_ef1", "auc": "oracle_auc"}
    )
    merged = cell_df.merge(oracle_df, on=["target", "rule", "cand_engine", "c"], how="left")
    merged["pct_oracle_bedroc20"] = np.where(
        merged["oracle_bedroc20"] > 1e-6,
        100.0 * merged["bedroc20"] / merged["oracle_bedroc20"],
        np.nan,
    )

    agg_rows: list[dict[str, Any]] = []
    for skey, _slabel in SLICES:
        sub = merged if skey == "all" else merged[merged["flex_bin"] == skey]
        if sub.empty:
            continue
        for (rule, pid, eng, qmeth, is_or, k, c), grp in sub.groupby(
            ["rule", "pipeline", "cand_engine", "query_method", "is_oracle", "k", "c"],
            sort=False,
        ):
            agg_rows.append(
                {
                    "slice": skey,
                    "n_targets": int(grp["target"].nunique()),
                    "rule": rule,
                    "pipeline": pid,
                    "cand_engine": eng,
                    "query_method": qmeth,
                    "is_oracle": int(is_or),
                    "k": int(k),
                    "c": int(c),
                    "mean_auc": _safe_float(grp["auc"].mean(), 4),
                    "med_auc": _safe_float(grp["auc"].median(), 4),
                    "mean_bedroc20": _safe_float(grp["bedroc20"].mean(), 4),
                    "med_bedroc20": _safe_float(grp["bedroc20"].median(), 4),
                    "mean_pct_oracle_bedroc20": _safe_float(grp["pct_oracle_bedroc20"].mean(), 1),
                    "mean_ef1": _safe_float(grp["ef1"].mean(), 3),
                    "mean_ef5": _safe_float(grp["ef5"].mean(), 3),
                    "mean_act_med": _safe_float(grp["act_med"].mean(), 4),
                    "mean_dec_p90": _safe_float(grp["dec_p90"].mean(), 4),
                    "mean_act_minus_dec_p90": _safe_float(grp["act_minus_dec_p90"].mean(), 4),
                    "mean_query_rmsd": _safe_float(grp["query_rmsd"].mean(), 3),
                    "mean_query_keff": _safe_float(grp["query_keff"].mean(), 2),
                }
            )
    agg_df = pd.DataFrame(agg_rows)
    _atomic_write_text(
        cfg.out_dir / "summary_overall_and_flexibility.tsv", agg_df.to_csv(sep="\t", index=False)
    )
    _atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "n_targets": len(summaries),
                "targets": [s["target"] for s in summaries],
                "per_target_meta": [
                    {
                        "target": s["target"],
                        "n_actives": s["n_actives"],
                        "n_decoys": s["n_decoys"],
                        "wall_s": s["wall_s"],
                        "fail_rates": s["fail_rates"],
                        **s["query_meta"],
                    }
                    for s in summaries
                ],
                "aggregate": agg_rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )

    _generate_dude_figures(agg_df, len(summaries), cfg.out_dir)
    _write_dude_report(summaries, agg_df, cfg)


def _generate_dude_figures(agg_df: pd.DataFrame, n_targets: int, out_dir: Path) -> None:
    """Save static publication figures (``.png`` + ``.svg``) for DUD-E specificity & ``K x C``."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Fig 1: Head-to-head Engine Specificity at K = 4, C = 20 (Tanimoto_1:1)
    tan_all = agg_df[(agg_df["rule"] == "Tanimoto_1:1") & (agg_df["c"] == 20)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    order_pids = [
        ("CF_x_Oracle", 1, "CF x Oracle (K=1)", "#0F172A"),
        ("CF_x_CF_1.0xRP", 4, "CF Best (1.0xRP, K=4)", "#1D4ED8"),
        ("CF_x_CF_Fixed05", 4, "CF Best (0.5 A, K=4)", "#0F766E"),
        ("CF_x_CF_Fixed10", 4, "CF Best (1.0 A, K=4)", "#0284C7"),
        ("ETKDGv4_x_Oracle", 1, "v4 x Oracle (K=1)", "#4C1D95"),
        ("ETKDGv4_x_v4_SP", 4, "ETKDGv4 SP (K=4)", "#EA580C"),
        ("ETKDGv3_x_Oracle", 1, "v3 x Oracle (K=1)", "#475569"),
        ("ETKDGv3_x_v3_SP", 4, "ETKDGv3 SP (K=4)", "#F59E0B"),
        ("ETKDGv3_x_v3_Butina", 4, "ETKDGv3 Butina (K=4)", "#65A30D"),
    ]
    sub_all = tan_all[tan_all["slice"] == "all"]
    for ax, (col, title) in zip(
        axes,
        [
            ("mean_bedroc20", "Mean BEDROC (alpha=20) [higher = better]"),
            ("mean_ef1", "Mean EF 1% [higher = better]"),
            ("mean_auc", "Mean ROC-AUC [higher = better]"),
        ],
    ):
        vals, labels, colors = [], [], []
        for pid, kv, lbl, colr in order_pids:
            m = sub_all[(sub_all["pipeline"] == pid) & (sub_all["k"] == kv)]
            v = float(m[col].iloc[0]) if not m.empty and pd.notna(m[col].iloc[0]) else 0.0
            vals.append(v)
            labels.append(lbl)
            colors.append(colr)
        y = np.arange(len(labels))
        ax.barh(y, vals, color=colors, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25, linestyle="--")
        vmax_bar = max(vals) if vals else 0.0
        ax.set_xlim(0.0, max(vmax_bar * 1.24, 0.1))
        for yi, v in enumerate(vals):
            ax.text(v + max(vmax_bar * 0.02, 0.005), yi, f"{v:.3f}", va="center", fontsize=8.5)
    fig.suptitle(
        f"Receptor-Free DUD-E ({n_targets} Targets, C = 20): CONFORGE vs. ETKDGv3/v4 Specificity vs. Oracle Crystal",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_dir / "fig1_dude_engine_specificity_k4_c20.png", dpi=220)
    fig.savefig(out_dir / "fig1_dude_engine_specificity_k4_c20.svg")
    plt.close(fig)

    # Fig 2: K x C BEDROC(alpha=20) Heatmaps for CF_Best_1.0xRP across Rigid / Moderate / Flexible
    cf_tan = agg_df[(agg_df["rule"] == "Tanimoto_1:1") & (agg_df["pipeline"] == "CF_x_CF_1.0xRP")]
    avail_slices = [(sk, sl) for sk, sl in SLICES if not cf_tan[cf_tan["slice"] == sk].empty]
    if avail_slices:
        fig, axes = plt.subplots(1, len(avail_slices), figsize=(max(6.0, 4.3 * len(avail_slices)), 4.4))
        if len(avail_slices) == 1:
            axes = [axes]
        for ax, (sk, sl) in zip(axes, avail_slices):
            sub = cf_tan[cf_tan["slice"] == sk]
            mat = np.full((len(K_BUDGETS), len(C_BUDGETS)), np.nan)
            for ki, k in enumerate(K_BUDGETS):
                for ci, c in enumerate(C_BUDGETS):
                    m = sub[(sub["k"] == k) & (sub["c"] == c)]
                    if not m.empty and pd.notna(m["mean_bedroc20"].iloc[0]):
                        mat[ki, ci] = float(m["mean_bedroc20"].iloc[0])
            im = ax.imshow(mat, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(C_BUDGETS)))
            ax.set_xticklabels([f"C={c}" for c in C_BUDGETS])
            ax.set_yticks(range(len(K_BUDGETS)))
            ax.set_yticklabels([f"K={k}" for k in K_BUDGETS])
            n_t = int(sub["n_targets"].iloc[0]) if not sub.empty else 0
            ax.set_title(f"{sl} (n={n_t})", fontweight="bold")
            finite_vals = mat[np.isfinite(mat)]
            vmin = float(np.min(finite_vals)) if len(finite_vals) else 0.0
            vmax = float(np.max(finite_vals)) if len(finite_vals) else 1.0
            for ki in range(len(K_BUDGETS)):
                for ci in range(len(C_BUDGETS)):
                    if math.isfinite(mat[ki, ci]):
                        norm_v = (mat[ki, ci] - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                        txt_col = "black" if norm_v > 0.55 else "white"
                        ax.text(ci, ki, f"{mat[ki, ci]:.3f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(
            f"CONFORGE Best (1.0xRP) K_ref x C_cand BEDROC(20) ({n_targets} DUD-E Targets)",
            fontsize=11.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
        fig.savefig(out_dir / "fig2_dude_kc_heatmap_by_flexibility.png", dpi=220)
        fig.savefig(out_dir / "fig2_dude_kc_heatmap_by_flexibility.svg")
        plt.close(fig)

    # Fig 3: K-scaling of BEDROC vs Oracle + Decoy p90 Inflation at C = 20
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x_k = np.arange(len(K_BUDGETS))
    style_map = [
        ("CF_x_CF_1.0xRP", "CONFORGE Best (1.0xRP)", "#1D4ED8", "-"),
        ("CF_x_CF_Fixed05", "CONFORGE Best (0.5 A)", "#0F766E", "--"),
        ("CF_x_CF_Fixed10", "CONFORGE Best (1.0 A)", "#0284C7", "-."),
        ("ETKDGv4_x_v4_SP", "ETKDGv4 SP(NoEstat)", "#EA580C", "-"),
        ("ETKDGv3_x_v3_SP", "ETKDGv3 SP(NoEstat)", "#F59E0B", "--"),
        ("ETKDGv3_x_v3_Butina", "ETKDGv3 Butina(RP)", "#65A30D", ":"),
    ]
    for ax, (col, ylabel) in zip(
        axes,
        [
            ("mean_bedroc20", "Mean BEDROC(alpha=20) [higher = better]"),
            ("mean_dec_p90", "Mean Decoy p90 ComboT (Kim 2012 Inflation)"),
        ],
    ):
        for pid, lbl, colr, ls in style_map:
            sub = sub_all[sub_all["pipeline"] == pid].sort_values("k")
            if sub.empty:
                continue
            xs = [K_BUDGETS.index(int(kv)) for kv in sub["k"] if int(kv) in K_BUDGETS]
            ys = [
                float(v)
                for kv, v in zip(sub["k"], sub[col])
                if int(kv) in K_BUDGETS
            ]
            if xs:
                ax.plot(xs, ys, label=lbl, color=colr, linestyle=ls, linewidth=2.0, marker="o")
        or_m = sub_all[(sub_all["pipeline"] == "CF_x_Oracle") & (sub_all["k"] == 1)]
        if not or_m.empty and pd.notna(or_m[col].iloc[0]):
            ax.axhline(
                float(or_m[col].iloc[0]),
                color="#0F172A",
                linestyle="--",
                linewidth=1.4,
                label="Oracle Crystal (CF cand, K=1)",
            )
        ax.set_xticks(x_k)
        ax.set_xticklabels([f"K={k}" for k in K_BUDGETS])
        ax.set_xlabel("Reference Conformer Budget K")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)
    fig.suptitle(
        f"DUD-E ({n_targets} Targets, C = 20): Early Enrichment vs. Decoy-Ceiling Inflation Across K = 1..16",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_dir / "fig3_dude_k_scaling_vs_oracle.png", dpi=220)
    fig.savefig(out_dir / "fig3_dude_k_scaling_vs_oracle.svg")
    plt.close(fig)


def _fmt(val: Any, spec: str = ".4f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{float(val):{spec}}{suffix}"


def _write_dude_report(
    summaries: list[dict[str, Any]], agg_df: pd.DataFrame, cfg: DudeConfig
) -> None:
    """Write human-readable pedagogical ``REPORT.md`` summarizing engine specificity & ``K x C``."""
    tot_act = sum(s["n_actives"] for s in summaries)
    tot_dec = sum(s["n_decoys"] for s in summaries)
    tot_min = sum(s["wall_s"] for s in summaries) / 60.0
    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Receptor-Free DUD-E `K_ref × C_cand` Specificity & Enrichment Benchmark (`{len(summaries)}` Targets)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` · **Total wall time:** `{tot_min:.1f} min` across `{cfg.n_jobs}` workers.",
        f"- **Cohort:** `{len(summaries)}` flexibility-stratified DUD-E targets (`{tot_act:,}` Bemis-Murcko scaffold-diverse actives + `{tot_dec:,}` matched decoys; target `{cfg.decoy_ratio}:1` ratio so `EF 1%` ceiling is `{cfg.decoy_ratio + 1:.1f}x`; query uncharged connectivity `InChIKey[:14]` strictly excluded from actives).",
        "- **Evaluated Grid:** Single-pass exact `(K x C)` slicing across `K in (1, 2, 4, 8, 16)` x `C in (1, 5, 10, 20)` (`max_isomers = 4`) for `Tanimoto_1:1` and `Tversky_0.3_0.7` (`color_ff = fdef`, H-suppressed, deterministic SO(3) 4-flip alignment).",
        "- **Static Figures:** `fig1_dude_engine_specificity_k4_c20.{png,svg}`, `fig2_dude_kc_heatmap_by_flexibility.{png,svg}`, `fig3_dude_k_scaling_vs_oracle.{png,svg}`.",
        "",
        "## 1. Engine Specificity Head-to-Head at `K = 4, C = 20` vs. Oracle PDB Crystal (`K = 1`)",
        "",
        "| Rule | Pipeline | **`BEDROC(20)` ↑** | `% Oracle BEDROC` | **`EF 1%` ↑** | `EF 5%` | **`ROC-AUC` ↑** | `Act Med` | `Dec p90` | `Act − Dec p90` | Query RMSD |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sub_all = agg_df[(agg_df["slice"] == "all") & (agg_df["c"] == 20)]
    for rule in SCORE_RULES:
        rsub = sub_all[sub_all["rule"] == rule]
        for pid, _eng, _qm, is_or in PIPELINES:
            kv = 1 if is_or else 4
            m = rsub[(rsub["pipeline"] == pid) & (rsub["k"] == kv)]
            if m.empty:
                continue
            r = m.iloc[0]
            lines.append(
                f"| `{rule}` | `{pid}` (`K={kv}`) | **`{_fmt(r['mean_bedroc20'], '.4f')}`** | "
                f"`{_fmt(r['mean_pct_oracle_bedroc20'], '.1f', '%')}` | **`{_fmt(r['mean_ef1'], '.2f')}x`** | "
                f"`{_fmt(r['mean_ef5'], '.2f')}x` | **`{_fmt(r['mean_auc'], '.4f')}`** | "
                f"`{_fmt(r['mean_act_med'], '.3f')}` | `{_fmt(r['mean_dec_p90'], '.3f')}` | "
                f"`{_fmt(r['mean_act_minus_dec_p90'], '+.3f')}` | `{_fmt(r['mean_query_rmsd'], '.2f', ' A')}` |"
            )

    lines.extend(
        [
            "",
            "## 2. `CONFORGE Best (1.0xRP)` `K_ref × C_cand` `BEDROC(20)` Surface by Query Flexibility (`Tanimoto_1:1`)",
            "",
        ]
    )
    cf_tan = agg_df[(agg_df["rule"] == "Tanimoto_1:1") & (agg_df["pipeline"] == "CF_x_CF_1.0xRP")]
    for skey, slabel in SLICES:
        sub = cf_tan[cf_tan["slice"] == skey]
        if sub.empty:
            continue
        n_t = int(sub["n_targets"].iloc[0])
        lines.append(f"### {slabel} (`n = {n_t}` targets)")
        lines.append("")
        hdr = "| `K_ref` | " + " | ".join(f"`C = {c}` (`BEDROC` / `EF1%` / `Dec p90`)" for c in C_BUDGETS) + " |"
        sep = "|---:|" + "---:|" * len(C_BUDGETS)
        lines.extend([hdr, sep])
        for k in K_BUDGETS:
            cells = []
            for c in C_BUDGETS:
                m = sub[(sub["k"] == k) & (sub["c"] == c)]
                if m.empty:
                    cells.append("n/a")
                else:
                    r = m.iloc[0]
                    cells.append(
                        f"**`{_fmt(r['mean_bedroc20'], '.3f')}`** / `{_fmt(r['mean_ef1'], '.2f')}x` / `{_fmt(r['mean_dec_p90'], '.3f')}`"
                    )
            lines.append(f"| **`K = {k}`** | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## 3. Target Inventory & Failure Rates",
            "",
            "| Target | Flexibility | Query `RotB` / `ER` / `NHA` | `RMSD_pred` | Actives / Decoys | CF Fail (Act/Dec) | v3 Fail (Act/Dec) | v4 Fail (Act/Dec) | Wall (min) |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in summaries:
        qm = s["query_meta"]
        fr = s["fail_rates"]
        lines.append(
            f"| `{s['target']}` | `{qm['flex_bin']}` | `{qm['rot_bonds']}` / `{qm['eff_rot']}` / `{qm['nha']}` | "
            f"`{qm['rmsd_pred']:.1f} A` | `{s['n_actives']}` / `{s['n_decoys']}` | "
            f"`{fr['CF']['act_fail_pct']:.1f}%`/`{fr['CF']['dec_fail_pct']:.1f}%` | "
            f"`{fr['ETKDGv3']['act_fail_pct']:.1f}%`/`{fr['ETKDGv3']['dec_fail_pct']:.1f}%` | "
            f"`{fr['ETKDGv4']['act_fail_pct']:.1f}%`/`{fr['ETKDGv4']['dec_fail_pct']:.1f}%` | "
            f"`{s['wall_s'] / 60.0:.1f}` |"
        )
    lines.append("")
    _atomic_write_text(cfg.out_dir / "REPORT.md", "\n".join(lines))


def run_study(cfg: DudeConfig, *, replot_only: bool = False) -> None:
    """Execute (or replot) the receptor-free DUD-E ``K x C`` enrichment study."""
    RDLogger.DisableLog("rdApp.*")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    t_out = cfg.out_dir / "targets"
    summaries: list[dict[str, Any]] = []

    if cfg.cand_c_max < max(C_BUDGETS):
        raise ValueError(
            f"cand_c_max={cfg.cand_c_max} must be >= max(C_BUDGETS)={max(C_BUDGETS)}"
        )
    if replot_only:
        for tgt in cfg.targets:
            p = t_out / f"{tgt}_summary.json"
            if p.exists():
                summaries.append(json.loads(p.read_text(encoding="utf-8")))
        if not summaries:
            raise FileNotFoundError(f"No per-target summaries found in {t_out}")
    else:
        if not hasattr(rdDistGeom, "ETKDGv4"):
            raise RuntimeError(
                f"RDKit {rdkit.__version__} lacks rdDistGeom.ETKDGv4 (requires RDKit >= 2026.09)."
            )
        expected_params = cfg.run_params_dict()
        for tgt in cfg.targets:
            ckpt = t_out / f"{tgt}_summary.json"
            if cfg.resume and ckpt.exists() and ckpt.stat().st_size > 0:
                loaded = json.loads(ckpt.read_text(encoding="utf-8"))
                if loaded.get("run_params") == expected_params:
                    logger.info(f"[{tgt}] Resuming verified checkpoint {ckpt}")
                    summaries.append(loaded)
                    continue
                logger.warning(
                    f"[{tgt}] Ignoring checkpoint {ckpt} (run_params mismatch: "
                    f"{loaded.get('run_params')} != {expected_params}); recomputing."
                )
            summaries.append(_run_one_target(tgt, cfg))

    _aggregate_and_plot(summaries, cfg)
    logger.info(f"ALL DONE -> {cfg.out_dir / 'REPORT.md'} ({len(summaries)} targets)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-actives", type=int, default=50)
    parser.add_argument("--decoy-ratio", type=int, default=10)
    parser.add_argument("--query-m-pool", type=int, default=200)
    parser.add_argument("--cand-c-max", type=int, default=20)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = DudeConfig(
        targets=tuple(str(t).lower() for t in args.targets),
        out_dir=Path(args.out_dir),
        max_actives=int(args.max_actives),
        decoy_ratio=int(args.decoy_ratio),
        query_m_pool=int(args.query_m_pool),
        cand_c_max=int(args.cand_c_max),
        progress_every=int(args.progress_every),
        n_jobs=int(args.n_jobs),
        seed=int(args.seed),
        resume=not bool(args.no_resume),
    )
    run_study(cfg, replot_only=bool(args.replot_only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
