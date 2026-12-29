"""Shared chemical descriptors, Morgan fingerprints, Pareto dominance, and 3D alignment."""

from __future__ import annotations

import gzip
import json
import logging
import math
import re
import tempfile
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    QED,
    Descriptors,
    FilterCatalog,
    rdDepictor,
    rdFingerprintGenerator,
    rdFMCS,
    rdMolDescriptors,
    rdShapeAlign,
)
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.rl.infra.provenance import iter_run_dirs
from drugex.training.scorers.sascorer import calculateScore as calculate_sa_score

logger = logging.getLogger(__name__)

#: Arms in reporting order: the baseline first, then what training produced.
ARMS = ("prior", "desired_ratio", "desired_ratio_at_stop", "gmean")

#: Shared ECFP4 Morgan fingerprint generator (radius=2, 2048 bits).
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: 2D descriptors of one molecule, keyed by (SMILES, reference SMILES). Pure function of
#: those two, cached per process to avoid reparsing the same molecules across figures.
_DESCRIPTORS: dict[tuple[str, str], tuple[Any, ...]] = {}
_EMPTY_DESC: tuple[Any, ...] = (
    "",
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    math.nan,
    "",
)

_RUN_DATE_RE = re.compile(r"^(\d{8})_\d{4}_")

__all_reexports__ = (iter_run_dirs,)


def morgan_fp(mol: Chem.Mol) -> Any:
    """Compute a 2048-bit radius-2 Morgan fingerprint via RDKit's modern generator API."""
    return _MORGAN_GEN.GetFingerprint(mol)


_FILTER_CATALOG_ALIASES = frozenset(
    {
        "pains_a",
        "pains_b",
        "pains_c",
        "pains_ab",
        "brenk",
        "glaxo",
        "surechembl",
        "bms",
        "nih",
        "lint",
    }
)


@cache
def get_filter_catalog(name: str) -> FilterCatalog.FilterCatalog:
    """Return a cached RDKit :class:`FilterCatalog` by canonical lowercase name.

    Supported names: ``pains_a``, ``pains_b``, ``pains_c``, ``pains_ab``, ``brenk``,
    ``glaxo``, ``surechembl``, ``bms``, ``nih``, ``lint``.
    """
    key = name.strip().lower()
    if key not in _FILTER_CATALOG_ALIASES:
        raise ValueError(
            f"Unknown filter catalog {name!r}; expected one of {sorted(_FILTER_CATALOG_ALIASES)}"
        )
    enums = FilterCatalog.FilterCatalogParams.FilterCatalogs
    params = FilterCatalog.FilterCatalogParams()
    if key == "pains_ab":
        params.AddCatalog(enums.PAINS_A)
        params.AddCatalog(enums.PAINS_B)
    else:
        mapping = {
            "pains_a": enums.PAINS_A,
            "pains_b": enums.PAINS_B,
            "pains_c": enums.PAINS_C,
            "brenk": enums.BRENK,
            "glaxo": enums.CHEMBL_Glaxo,
            "surechembl": enums.CHEMBL_SureChEMBL,
            "bms": enums.CHEMBL_BMS,
            "nih": enums.NIH,
            "lint": enums.CHEMBL_LINT,
        }
        params.AddCatalog(mapping[key])
    return FilterCatalog.FilterCatalog(params)


def get_filter_catalogs(names: Sequence[str]) -> dict[str, FilterCatalog.FilterCatalog]:
    """Return a dict mapping each requested catalog name to its shared cached RDKit catalog."""
    return {name: get_filter_catalog(name) for name in names}


def run_date(name: str) -> str | None:
    """Extract the leading ``YYYYMMDD`` date prefix from a run directory name, if present."""
    match = _RUN_DATE_RE.match(name)
    return match.group(1) if match else None


def read_table(path: Path, sep: str = "\t") -> pd.DataFrame:
    """Read a TSV/CSV (plain or ``.gz``) into a DataFrame, returning empty on read error."""
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return pd.read_csv(handle, sep=",")
        return pd.read_csv(path, sep=sep)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        logger.warning(f"{path.name} unreadable ({error})")
        return pd.DataFrame()


def cache_is_fresh(
    cache_path: Path,
    version: int,
    sources: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return parsed JSON cache payload if version, ``sources``, and ``extra`` keys all match."""
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != version or data.get("sources") != sources:
        return None
    if extra and any(data.get(k) != v for k, v in extra.items()):
        return None
    return data


def clean_sa_raw(mol: Chem.Mol | None, stored_val: float | None = None) -> float:
    """Return raw SA score in ``(0.5, 9.99)``, falling back to RDKit calculation or ``NaN``."""
    if stored_val is not None and math.isfinite(stored_val) and 0.5 < stored_val < 9.99:
        return float(stored_val)
    if mol is None:
        return math.nan
    try:
        val = float(calculate_sa_score(mol))
        return val if math.isfinite(val) and 0.5 < val < 9.99 else math.nan
    except Exception:
        return math.nan


def stereo_center_counts(mol: Chem.Mol | None) -> tuple[int, int]:
    """Return ``(total_atom_stereocenters, unspecified_atom_stereocenters)`` via RDKit C++."""
    if mol is None:
        return 0, 0
    total = int(rdMolDescriptors.CalcNumAtomStereoCenters(mol))
    unspec = int(rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol))
    return total, unspec


def fused_bicyclic_cores(mol: Chem.Mol, *, fallback_largest: bool = False) -> set[str]:
    """Canonical sanitized SMILES of fused/bridged ring-system cores (``>= 8`` ring atoms).

    Extracts the Bemis-Murcko scaffold (preserving exocyclic ``=O``/``=N``/``=S`` double bonds
    required for heteroaromatic valence on coumarins, quinazolinones, flavones, and lactams)
    and cleaves only acyclic single linker bonds via :func:`Chem.FragmentOnBonds`. When
    ``fallback_largest=True`` and no ring system reaches 8 ring atoms, falls back to the
    single largest ring system (matching Figure 07's scaffold-space summary).
    """
    if mol is None:
        return set()
    try:
        bm = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        bm = None
    if bm is None or bm.GetNumAtoms() == 0:
        return set()

    cut_bonds = [
        bond.GetIdx()
        for bond in bm.GetBonds()
        if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE
    ]
    fragmented = (
        Chem.FragmentOnBonds(bm, cut_bonds, addDummies=False) if cut_bonds else bm
    )
    try:
        raw_frags = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=False)
    except Exception:
        return set()

    try:
        import datamol as dm

        _ring_systems_fn = dm.compute_ring_system
    except ImportError:
        _ring_systems_fn = None

    ring_systems: list[tuple[int, str]] = []
    for frag in raw_frags:
        work = Chem.Mol(frag)
        try:
            Chem.SanitizeMol(work)
        except Exception:
            continue
        if _ring_systems_fn is not None:
            systems = _ring_systems_fn(work, include_spiro=True)
            n_ring_atoms = max((len(s) for s in systems), default=0)
        else:
            n_ring_atoms = sum(1 for atom in work.GetAtoms() if atom.IsInRing())
        if n_ring_atoms <= 0:
            continue
        try:
            smi = Chem.MolToSmiles(work, canonical=True)
        except Exception:
            continue
        if smi:
            ring_systems.append((n_ring_atoms, smi))

    cores = {smi for n_ra, smi in ring_systems if n_ra >= 8}
    if fallback_largest and not cores and ring_systems:
        _, largest_smi = max(ring_systems, key=lambda item: item[0])
        cores.add(largest_smi)
    return cores


def valid(arm: pd.DataFrame | None) -> pd.DataFrame:
    """Return valid rows only; invalid rows carry zeroed objectives and are not real molecules."""
    if arm is None or arm.empty:
        return pd.DataFrame()
    if "Valid" not in arm.columns:
        return arm.copy()
    return arm[pd.to_numeric(arm["Valid"], errors="coerce").fillna(0) == 1].copy()


def dedup_key(frame: pd.DataFrame) -> str:
    """Prefer ``Canonical`` over ``SMILES`` so distinct spellings of one molecule count once."""
    return "Canonical" if "Canonical" in frame.columns else "SMILES"


def unique_per_epoch(epochs: pd.DataFrame | None) -> pd.DataFrame:
    """Valid rows deduplicated by canonical structure within each epoch."""
    rows = valid(epochs)
    if rows.empty or "Epoch" not in rows.columns:
        return rows
    return rows.drop_duplicates(subset=["Epoch", dedup_key(rows)]).copy()


def unique(arm: pd.DataFrame | None) -> pd.DataFrame:
    """Valid rows, one per distinct canonical structure."""
    v = valid(arm)
    if v.empty:
        return v
    return v.drop_duplicates(subset=dedup_key(v)).copy()


def parse_mols(smiles: pd.Series) -> list[Chem.Mol]:
    """Parse all valid SMILES strings in ``smiles`` into RDKit molecules."""
    return [m for m in (Chem.MolFromSmiles(s) for s in smiles if isinstance(s, str)) if m]


def provenance_tag(config: dict[str, Any] | None, reference: Path | None = None) -> str:
    """Compact one-line provenance string stating every scoring and conformer axis.

    Figures from two colour typings, alignment weights, or relaxation regimes carry
    incomparable scores; stating these from ``config.json`` makes each PNG self-describing.
    """
    if not config:
        return ""
    color_ff = config.get("color_ff", "fdef")
    weight = config.get("alignment_shape_weight", 0.5)
    n_refs = config.get("reference_conformers", "?")
    if reference is not None and reference.is_file():
        try:
            refs = [m for m in Chem.SDMolSupplier(str(reference), removeHs=False) if m is not None]
            if refs:
                n_refs = len(refs)
        except Exception:
            pass
    eng = config.get("conformer_engine") or "ETKDGv3"
    minim = config.get("minimize", False)
    if eng == "CONFORGE":
        ff_str = "CONFORGE(MMFF94S_RTOR_NO_ESTAT)"
    elif minim:
        ff_str = f"{config.get('force_field', 'MMFF94s')}(eps={config.get('dielectric', 78.4):g})"
    else:
        ff_str = "ETKDGv3"
    max_c = config.get("max_conformers", "?")
    max_iso = config.get("max_isomers", "?")
    scheme = config.get("reward_scheme") or config.get("scheme", "PRCD")
    if config.get("scheme") == "PRTD" or scheme == "ParetoTanimotoDistance":
        scheme = f"{scheme}[{config.get('prtd_distance_metric', 'min')}]"
    eps = config.get("epsilon", 0.0)
    return (
        f"color_ff={color_ff} · alignment_shape_weight={weight:g} · ref_bank={n_refs} · "
        f"conformers={ff_str} ({max_iso} iso × {max_c} conf) · reward={scheme} (ε={eps:g})"
    )


def reference_properties(
    config: dict[str, Any] | None, reference: Path | None
) -> dict[str, float]:
    """Properties of the reference ligand computed from ``config`` / ``reference.sdf``."""
    smi = (config or {}).get("reference_smiles")
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    if mol is None and reference is not None and reference.is_file():
        try:
            suppl = Chem.SDMolSupplier(str(reference), removeHs=True)
            mol = next((m for m in suppl if m is not None), None)
        except Exception:
            mol = None
    if mol is None:
        return {}
    sa_raw = float(calculate_sa_score(mol))
    lo = float((config or {}).get("sa_reward_zero", 5.0))
    hi = float((config or {}).get("sa_reward_one", 3.0))
    sa_mod = float(np.clip((lo - sa_raw) / (lo - hi), 0.0, 1.0)) if lo != hi else 0.0
    return {
        "ROCS": 2.00,
        "MW": float(Descriptors.MolWt(mol)),
        "HAC": float(mol.GetNumHeavyAtoms()),
        "RotB": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "cLogP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "Fsp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "Rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "QED": float(QED.qed(mol)),
        "SA_raw": sa_raw,
        "SA": sa_mod,
    }


def _describe_smiles(smi: str, ref_key: str, ref_fp: Any) -> tuple[Any, ...]:
    key = (smi, ref_key)
    cached = _DESCRIPTORS.get(key)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        _DESCRIPTORS[key] = _EMPTY_DESC
        return _EMPTY_DESC
    can = Chem.MolToSmiles(mol)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaf = ""
    try:
        raw_s = float(calculate_sa_score(mol))
    except Exception:
        raw_s = math.nan
    if not math.isfinite(raw_s) or raw_s >= 9.99 or raw_s <= 0.5:
        raw_s = math.nan
    sim = (
        float(DataStructs.TanimotoSimilarity(ref_fp, morgan_fp(mol)))
        if ref_fp is not None
        else math.nan
    )
    entry = (
        can,
        float(Descriptors.MolWt(mol)),
        float(mol.GetNumHeavyAtoms()),
        float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        float(Descriptors.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(rdMolDescriptors.CalcFractionCSP3(mol)),
        float(rdMolDescriptors.CalcNumRings(mol)),
        float(QED.qed(mol)),
        raw_s,
        sim,
        scaf or "",
    )
    _DESCRIPTORS[key] = entry
    return entry


def enrich_descriptors(
    frame: pd.DataFrame,
    rocs_col: str | None = None,
    ref_smiles: str | None = None,
    config: dict[str, Any] | None = None,
    prior: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach 2D medicinal-chemistry descriptors, raw SA, Murcko scaffold, and seed similarity.

    Returns ROCS on published TanimotoCombo [0, 2] whatever units the frame stored it in
    (see :func:`frame_rocs_scale`), and masks unscorable SA sentinels (10.0) to NaN.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    df = frame.copy()
    scale = frame_rocs_scale(df, rocs_col, config, prior=prior)
    if rocs_col and rocs_col in df.columns:
        df["ROCS"] = pd.to_numeric(df[rocs_col], errors="coerce") * scale
    elif "ROCS" not in df.columns:
        rocs_cands = [c for c in df.columns if c.startswith("RDKit_")]
        if rocs_cands:
            df["ROCS"] = pd.to_numeric(df[rocs_cands[0]], errors="coerce") * scale

    ref_fp = None
    ref_key = ref_smiles if isinstance(ref_smiles, str) else ""
    if ref_key:
        ref_mol = Chem.MolFromSmiles(ref_key)
        if ref_mol is not None:
            ref_fp = morgan_fp(ref_mol)

    has_can = "Canonical" in df.columns
    has_smi = "SMILES" in df.columns
    if has_can and has_smi:
        smiles_seq = [
            str(c) if (pd.notna(c) and str(c)) else (str(s) if pd.notna(s) else "")
            for c, s in zip(df["Canonical"].tolist(), df["SMILES"].tolist(), strict=True)
        ]
    elif has_can:
        smiles_seq = [str(c) if pd.notna(c) else "" for c in df["Canonical"].tolist()]
    elif has_smi:
        smiles_seq = [str(s) if pd.notna(s) else "" for s in df["SMILES"].tolist()]
    else:
        smiles_seq = [""] * len(df)

    valid_flags = (
        pd.to_numeric(df["Valid"], errors="coerce").fillna(0).astype(int).tolist()
        if "Valid" in df.columns
        else [1] * len(df)
    )

    records = [
        _describe_smiles(smi, ref_key, ref_fp) if (is_val == 1 and smi) else _EMPTY_DESC
        for smi, is_val in zip(smiles_seq, valid_flags, strict=True)
    ]
    (
        canon_list,
        mw_l,
        hac_l,
        rotb_l,
        logp_l,
        tpsa_l,
        fsp3_l,
        rings_l,
        qed_l,
        sa_raw_l,
        sim_l,
        scaf_l,
    ) = (list(col) for col in zip(*records, strict=True))

    if "Canonical" not in df.columns:
        df["Canonical"] = canon_list
    df["MW"] = mw_l
    df["HAC"] = hac_l
    df["RotBonds"] = rotb_l
    df["LogP"] = logp_l
    df["TPSA"] = tpsa_l
    df["Fsp3"] = fsp3_l
    df["Rings"] = rings_l
    if "QED_raw" in df.columns:
        df["Raw_QED"] = pd.to_numeric(df["QED_raw"], errors="coerce")
        df["QED"] = df["Raw_QED"]
    elif "QED" not in df.columns:
        df["QED"] = qed_l
    else:
        df["QED"] = pd.to_numeric(df["QED"], errors="coerce")

    if "SA_raw" in df.columns:
        raw_col = pd.to_numeric(df["SA_raw"], errors="coerce")
        valid_series = (
            pd.to_numeric(df["Valid"], errors="coerce").fillna(0) == 1
            if "Valid" in df.columns
            else True
        )
        # Never let failure sentinel 10.0 or invalid 0.0 enter a distribution or rank as good.
        df["Raw_SA"] = raw_col.where(valid_series & (raw_col > 0.5) & (raw_col < 9.99))
    else:
        df["Raw_SA"] = sa_raw_l
        df["SA_raw"] = sa_raw_l

    if "SA" not in df.columns:
        lo = float((config or {}).get("sa_reward_zero", 5.0))
        hi = float((config or {}).get("sa_reward_one", 3.0))
        raw_arr = pd.to_numeric(df["Raw_SA"], errors="coerce").to_numpy(dtype=float)
        df["SA"] = np.where(
            np.isfinite(raw_arr) & (lo != hi),
            np.clip((lo - raw_arr) / (lo - hi), 0.0, 1.0),
            0.0,
        )
    df["SimToSeed"] = sim_l
    df["Scaffold"] = scaf_l
    return df


# --------------------------------------------------------------------------------------
# Non-dominated Pareto front and exact dominated hypervolume
# --------------------------------------------------------------------------------------


def scored_points(
    frame: pd.DataFrame,
    objectives: list[str],
    config: dict[str, Any] | None = None,
    prior: pd.DataFrame | None = None,
) -> np.ndarray:
    """Unique valid molecules as an objective point cloud with ROCS on published [0, 2]."""
    u = unique(frame)
    if u.empty or any(o not in u.columns for o in objectives):
        return np.empty((0, len(objectives)), dtype=float)
    # copy=True because pandas may return a read-only block view and ROCS is rescaled in place.
    pts = u[objectives].to_numpy(dtype=float, copy=True)
    if objectives:
        pts[:, 0] = pts[:, 0] * frame_rocs_scale(u, objectives[0], config, prior=prior)
    return pts[np.all(np.isfinite(pts), axis=1)]


def pareto_mask(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points (all columns maximized; ties kept)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if not pts.size:
        return np.zeros(n, dtype=bool)
    order = np.argsort(-np.nansum(pts, axis=1))
    work = pts[order]
    idx = order
    pos = 0
    while pos < len(work):
        cur = work[pos]
        dominated = np.all(cur >= work, axis=1) & np.any(cur > work, axis=1)
        keep = ~dominated
        work = work[keep]
        idx = idx[keep]
        pos = int(keep[:pos].sum()) + 1
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def dominated_volume(points: np.ndarray) -> float:
    """Exact hypervolume dominated by ``points`` above the origin in objective space."""
    points = np.asarray(points, dtype=float)
    if not points.size:
        return 0.0
    points = points[np.all(np.isfinite(points), axis=1)]
    if not points.size:
        return 0.0
    clipped = np.clip(points, 0.0, None)
    return _volume(clipped[pareto_mask(clipped)])


def _volume(points: np.ndarray) -> float:
    if not len(points):
        return 0.0
    if points.shape[1] == 1:
        return float(points[:, 0].max())
    if points.shape[1] == 2:
        return _area(points)
    if len(points) > 1:
        points = points[pareto_mask(points)]
    points = points[np.argsort(-points[:, -1])]
    vol, prev = 0.0, 0.0
    for idx in range(len(points)):
        level = float(points[idx, -1])
        if idx and level < prev:
            vol += (prev - level) * _volume(points[:idx, :-1])
        prev = level
    return vol + prev * _volume(points[:, :-1])


def _area(points: np.ndarray) -> float:
    ordered = points[np.argsort(-points[:, 0])]
    area, highest = 0.0, 0.0
    for idx in range(len(ordered)):
        x = float(ordered[idx, 0])
        right = float(ordered[idx + 1, 0]) if idx + 1 < len(ordered) else 0.0
        highest = max(highest, float(ordered[idx, 1]))
        area += max(x - right, 0.0) * highest
    return area


def compute_2d_skyline(
    x: np.ndarray,
    y: np.ndarray,
    maximize_x: bool = True,
    maximize_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical non-dominated 2D skyline (step-wise frontier)."""
    pts = np.column_stack([x, y])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return np.array([]), np.array([])
    sx = pts[:, 0] if maximize_x else -pts[:, 0]
    sy = pts[:, 1] if maximize_y else -pts[:, 1]
    order = np.lexsort((-sy, -sx))
    sorted_pts = pts[order]
    sorted_sy = sy[order]
    sky = []
    max_sy = -math.inf
    for pt, cur_sy in zip(sorted_pts, sorted_sy, strict=True):
        if cur_sy > max_sy:
            sky.append(pt)
            max_sy = cur_sy
    sky_arr = np.asarray(sky, dtype=float)
    if not len(sky_arr):
        return np.array([]), np.array([])
    sky_arr = sky_arr[np.argsort(sky_arr[:, 0])]
    return sky_arr[:, 0], sky_arr[:, 1]


#: Murcko scaffold SMILES -> generic graph framework cache.
_GENERIC_FRAMEWORKS: dict[str, str] = {}


def _graph_framework(scaffold_smiles: str, core: Chem.Mol) -> str:
    """Bemis-Murcko graph framework (all atoms carbon, all bonds single)."""
    cached = _GENERIC_FRAMEWORKS.get(scaffold_smiles)
    if cached is None:
        try:
            cached = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
        except Exception:
            cached = ""
        _GENERIC_FRAMEWORKS[scaffold_smiles] = cached
    return cached


def rocs_scale(config: dict[str, Any] | None) -> float:
    """Factor from a run's stored ROCS units to published TanimotoCombo on [0, 2]."""
    try:
        return float((config or {}).get("rocs_reward_scale", 1.0)) or 1.0
    except (TypeError, ValueError):
        return 1.0


def _resolve_rocs_column(frame: pd.DataFrame, rocs_col: str | None) -> str | None:
    if rocs_col and rocs_col in frame.columns:
        return rocs_col
    for candidate in frame.columns:
        if (
            candidate.startswith("RDKit_")
            or "TanimotoCombo" in candidate
            or "TverskyCombo" in candidate
        ):
            return candidate
    return "ROCS" if "ROCS" in frame.columns else None


def _is_asymmetric_tversky(config: dict[str, Any] | None) -> bool:
    cfg = config or {}
    return any(
        float(cfg.get(k, 1.0) if cfg.get(k) is not None else 1.0) != 1.0
        for k in ("rocs_shape_alpha", "rocs_shape_beta", "rocs_color_alpha", "rocs_color_beta")
    )


def frame_rocs_scale(
    frame: pd.DataFrame | None,
    rocs_col: str | None = None,
    config: dict[str, Any] | None = None,
    prior: pd.DataFrame | None = None,
) -> float:
    """Scale factor mapping ``frame``'s stored ROCS column onto published [0, 2].

    Arms written with ``ShapeTversky``/``ColorTversky`` or ``ShapeTanimoto``/``ColorTanimoto``
    carry their ground-truth [0, 2] weighted combo directly, catching mixed-scale rebuilt
    arms whose ``config.json`` predates ``rocs_reward_scale``. Per-epoch tables lack
    components and inherit from ``config`` or ``prior``.
    """
    if frame is not None and not frame.empty:
        col = _resolve_rocs_column(frame, rocs_col)
        comp_pair: tuple[str, str] | None = None
        if col and "ShapeTversky" in frame.columns and "ColorTversky" in frame.columns:
            comp_pair = ("ShapeTversky", "ColorTversky")
        elif (
            col
            and "ShapeTanimoto" in frame.columns
            and "ColorTanimoto" in frame.columns
            and not _is_asymmetric_tversky(config)
        ):
            comp_pair = ("ShapeTanimoto", "ColorTanimoto")
        if col and comp_pair is not None:
            stored = pd.to_numeric(frame[col], errors="coerce")
            s_comp = pd.to_numeric(frame[comp_pair[0]], errors="coerce")
            c_comp = pd.to_numeric(frame[comp_pair[1]], errors="coerce")
            raw_sw = (config or {}).get("rocs_shape_weight")
            raw_cw = (config or {}).get("rocs_color_weight")
            sw = 1.0 if raw_sw is None else float(raw_sw)
            cw = 1.0 if raw_cw is None else float(raw_cw)
            if sw == 1.0 and cw == 1.0:
                combo = s_comp + c_comp
            elif sw + cw > 0.0:
                combo = 2.0 * (sw * s_comp + cw * c_comp) / (sw + cw)
            else:
                combo = s_comp + c_comp
            mask = (stored > 1e-6) & combo.notna()
            if mask.any():
                ratio = float((combo[mask] / stored[mask]).median())
                return 2.0 if ratio >= 1.5 else 1.0
    if (config or {}).get("rocs_reward_scale") is not None:
        return rocs_scale(config)
    if prior is not None and prior is not frame:
        return frame_rocs_scale(prior, rocs_col, config)
    return rocs_scale(config)


def threshold_rocs_scale(
    config: dict[str, Any] | None = None,
    prior: pd.DataFrame | None = None,
    rocs_col: str | None = None,
) -> float:
    """Scale factor mapping ``config['thresholds'][0]`` (calibrated on the prior) onto [0, 2]."""
    if (config or {}).get("rocs_reward_scale") is not None:
        return rocs_scale(config)
    if prior is not None and not prior.empty:
        return frame_rocs_scale(prior, rocs_col, config)
    return rocs_scale(config)


def scaffold_counts(frame: pd.DataFrame, generic: bool = False) -> pd.Series:
    """Bemis-Murcko scaffold (or generic graph framework) value counts of unique valid molecules."""
    scaffolds: list[str] = []
    for mol in parse_mols(unique(frame)["SMILES"]):
        try:
            core = MurckoScaffold.GetScaffoldForMol(mol)
            smi = Chem.MolToSmiles(core)
        except Exception:
            continue
        if smi and generic:
            smi = _graph_framework(smi, core)
        if smi:
            scaffolds.append(smi)
    return pd.Series(scaffolds, dtype=str).value_counts()


def scaffold_rows(arms: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """Scaffold concentration and novelty vs the prior for figure 07 and ``report.md``."""
    counts = {name: scaffold_counts(arms[name]) for name in ARMS if name in arms}
    graphs = {name: scaffold_counts(arms[name], generic=True) for name in counts}
    prior = set(counts["prior"].index) if "prior" in counts else set()
    rows: dict[str, dict[str, Any]] = {}
    for name, series in counts.items():
        if series.empty:
            continue
        molecules = int(series.sum())
        novel = [s for s in series.index if s not in prior]
        graph = graphs.get(name, pd.Series(dtype=int))
        rows[name] = {
            "molecules": molecules,
            "scaffolds": int(series.size),
            "graph_frameworks": int(graph.size),
            "unique_fraction": round(series.size / molecules, 4),
            "top_share": round(float(series.iloc[0]) / molecules, 4),
            "de_novo_scaffolds": "n/a" if name == "prior" or not prior else len(novel),
            "de_novo_fraction": (
                "n/a" if name == "prior" or not prior else round(len(novel) / series.size, 4)
            ),
        }
    return rows


def pareto_rows(
    arms: dict[str, pd.DataFrame], objectives: list[str], config: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Non-dominated front counts and dominated volume per arm for figure 02 and ``report.md``."""
    rows: dict[str, dict[str, Any]] = {}
    prior = arms.get("prior")
    for name in ARMS:
        if name not in arms:
            continue
        pts = scored_points(arms[name], objectives, config, prior=prior)
        if not len(pts):
            continue
        front = int(pareto_mask(pts).sum())
        rows[name] = {
            "n scored": len(pts),
            "non-dominated": front,
            "front_fraction": round(front / len(pts), 4),
            "dominated_volume": round(dominated_volume(pts), 4),
        }
    return rows


# --------------------------------------------------------------------------------------
# 2D MCS-aligned depiction and 3D inertial-frame alignment
# --------------------------------------------------------------------------------------


class AlignedDepicter:
    """Renders 2D depictions aligned onto one shared core template (fast MCS, bounded timeout)."""

    def __init__(self, reference: str | Chem.Mol | None) -> None:
        if isinstance(reference, str):
            self.ref_mol = Chem.MolFromSmiles(reference) if reference else None
        else:
            self.ref_mol = reference
        if self.ref_mol is not None and self.ref_mol.GetNumConformers() == 0:
            rdDepictor.Compute2DCoords(self.ref_mol)
        self.ref_core = MurckoScaffold.GetScaffoldForMol(self.ref_mol) if self.ref_mol else None
        if self.ref_core and self.ref_core.GetNumHeavyAtoms() > 0:
            rdDepictor.Compute2DCoords(self.ref_core)
        elif self.ref_mol:
            self.ref_core = self.ref_mol
        self.template_mol: Chem.Mol | None = None

    def prepare_template(self, molecules: Sequence[Chem.Mol | None]) -> None:
        """Select a shared 2D alignment template if every molecule contains ``ref_core``."""
        mols = [Chem.RemoveHs(Chem.Mol(m)) for m in molecules if m is not None]
        if not mols:
            self.template_mol = None
            return
        core = self.ref_core
        if (
            core is not None
            and core.GetNumHeavyAtoms() >= 4
            and all(m.HasSubstructMatch(core) for m in mols)
        ):
            template = Chem.Mol(core)
            rdDepictor.Compute2DCoords(template)
            self.template_mol = template
            return
        self.template_mol = None

    def align_molecule(self, mol: Chem.Mol) -> Chem.Mol:
        """Compute 2D coordinates for a copy of ``mol``, aligned to the core or MCS."""
        mol_copy = Chem.Mol(mol)
        rdDepictor.Compute2DCoords(mol_copy)
        for template in (self.template_mol, self.ref_core):
            if template is None or template.GetNumHeavyAtoms() == 0:
                continue
            if not mol_copy.HasSubstructMatch(template):
                continue
            try:
                rdDepictor.GenerateDepictionMatching2DStructure(mol_copy, template)
                return mol_copy
            except (RuntimeError, ValueError):
                continue
        if self.ref_mol is not None and self.ref_mol.GetNumHeavyAtoms() >= 6:
            try:
                mcs_res = rdFMCS.FindMCS(
                    [self.ref_mol, mol_copy],
                    ringMatchesRingOnly=True,
                    completeRingsOnly=True,
                    timeout=1,
                )
                if mcs_res and mcs_res.numAtoms >= 6:
                    mcs_core = Chem.MolFromSmarts(mcs_res.smartsString)
                    if (
                        mcs_core is not None
                        and self.ref_mol.HasSubstructMatch(mcs_core)
                        and mol_copy.HasSubstructMatch(mcs_core)
                    ):
                        rdDepictor.GenerateDepictionMatching2DStructure(
                            mol_copy, self.ref_mol, refPatt=mcs_core
                        )
                        return mol_copy
            except (RuntimeError, ValueError):
                pass
        return mol_copy


def align_lead_to_bank(
    smiles: str,
    refs: list[Chem.Mol],
    generator: Any,
    color_ff: str = "fdef",
    alignment_shape_weight: float = 0.5,
) -> tuple[Chem.Mol, Chem.Mol, float, float, float, int] | None:
    """Generate conformers with ``generator`` and return the best overlay across ``refs``."""
    from rdkit.Chem import rdMolTransforms

    from _david.code.rl.scorers.rocs import (
        _HAS_ALIGN_SHAPES_NO_NORM,
        _normalize_color_props_fixed,
        _shape_input_options,
    )
    from drugex.training.scorers.rocs_rdkit import (
        _AXIS_SIGN_FLIPS,
        _canonicalize_conformer_inplace,
        _flip_conformer,
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = generator.genConformers([smiles], tmp)
        poses = [m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None]
    if not poses or not refs:
        return None

    probe_opts = _shape_input_options(True) if _HAS_ALIGN_SHAPES_NO_NORM else None
    prep_refs: list[tuple[Chem.Mol, int, Any]] = []
    for ref in refs:
        rc = Chem.Mol(ref)
        for cid in [c.GetId() for c in rc.GetConformers()]:
            _canonicalize_conformer_inplace(rc, cid)
        _normalize_color_props_fixed(rc, True, False, color_ff)
        ref_cid = rc.GetConformer().GetId()
        ref_si = (
            rdShapeAlign.PrepareConformer(rc, ref_cid, probe_opts)
            if _HAS_ALIGN_SHAPES_NO_NORM
            else None
        )
        prep_refs.append((rc, ref_cid, ref_si))

    best_combo = -1.0
    best_result = None
    for pose in poses:
        probe_base = Chem.Mol(pose)
        for cid in [c.GetId() for c in probe_base.GetConformers()]:
            _canonicalize_conformer_inplace(probe_base, cid)
        _normalize_color_props_fixed(probe_base, True, False, color_ff)

        for ref_idx, (ref_mol, ref_cid, ref_si) in enumerate(prep_refs):
            for probe_conf in probe_base.GetConformers():
                probe_cid = probe_conf.GetId()
                for signs in _AXIS_SIGN_FLIPS:
                    trial = _flip_conformer(probe_base, probe_cid, signs)
                    try:
                        if _HAS_ALIGN_SHAPES_NO_NORM:
                            probe_si = rdShapeAlign.PrepareConformer(trial, probe_cid, probe_opts)
                            sh_raw, col_raw, xform = rdShapeAlign.AlignShapes(
                                ref_si,
                                probe_si,
                                opt_param=float(alignment_shape_weight),
                            )
                            sh, col = float(sh_raw), float(col_raw)
                            mat = np.eye(4, dtype=float)
                            mat[:3, :3] = np.asarray(xform[:9], dtype=float).reshape(3, 3)
                            mat[:3, 3] = np.asarray(xform[9:12], dtype=float)
                            rdMolTransforms.TransformConformer(trial.GetConformer(probe_cid), mat)
                        else:
                            res = rdShapeAlign.AlignMol(
                                ref_mol,
                                trial,
                                refConfId=ref_cid,
                                probeConfId=probe_cid,
                                useColors=True,
                                opt_param=float(alignment_shape_weight),
                            )
                            if not isinstance(res, (tuple, list)) or len(res) < 2:
                                continue
                            sh, col = float(res[0]), float(res[1])
                    except Exception:
                        continue
                    if not (math.isfinite(sh) and math.isfinite(col)):
                        continue
                    combo = sh + col
                    if combo > best_combo:
                        best_combo = combo
                        best_result = (Chem.Mol(ref_mol), trial, combo, sh, col, ref_idx)
    return best_result
