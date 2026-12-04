"""Tier-1 & Full-Campaign Model Evaluation Scorecard for DrugEx 3D ROCS RL runs.

Replaces naive ``Uniqueness × Desirability`` with sidechain-invariant diversity,
top-core concentration, split medicinal-chemistry gates, floppy-linker & ``silly_walks``
plausibility checks, Constrained 3D Dominated Hypervolume (``HV``), pooled Non-Dominated
Sorting (``Rank 1`` share & mean rank), replicate variance, and ``10,000``-bootstrap win
matrices:

    $HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.scorecard --preset flagship
    $HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.scorecard --preset all --workers 4

Outputs land in ``_david/output/svk_validation/scorecard/`` (TSV, Markdown, PNG).
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, FilterCatalog, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.analysis import _helpers
from _david.code.analysis.collapse import PILOT_MAX_N, SINCE, _read_table
from _david.code.config import EGCG, PROJECT_ROOT, Config
from _david.code.reconstruct.provenance import atomic_write_text
from drugex.training.scorers.sascorer import calculateScore as calculate_sa_score

RDLogger.DisableLog("rdApp.*")

_SPARSE_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)
# Exact RDKit CalcNumRotatableBonds(..., Strict) SMARTS: excludes rigid planar
# amide/ester/thioamide/amidine bonds and symmetric terminal CX3/t-Bu groups.
_ROTB_SMARTS = Chem.MolFromSmarts(
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)"
    "&!$(C([CH3])([CH3])[CH3])&!$([CD3](=[N,O,S])-!@[#7,O,S!D1])"
    "&!$([#7,O,S!D1]-!@[CD3]=[N,O,S])&!$([CD3](=[N+])-!@[#7!D1])"
    "&!$([#7!D1]-!@[CD3]=[N+])]-!@"
    "[!$(*#*)&!D1&!$(C(F)(F)F)&!$(C(Cl)(Cl)Cl)&!$(C(Br)(Br)Br)&!$(C([CH3])([CH3])[CH3])]"
)
_MOTIF_SMARTS: dict[str, Chem.Mol] = {
    "catechol": Chem.MolFromSmarts("[#6;a]([OX2H]):[#6;a]([OX2H])"),
    "ortho_dioxy": Chem.MolFromSmarts("[#6;a]([OX2]):[#6;a]([OX2])"),
    "pyrogallol": Chem.MolFromSmarts("[#6;a]([OX2H]):[#6;a]([OX2H]):[#6;a]([OX2H])"),
    "ester": Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]"),
    "chromane": Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]~2~[#6](~[#6]~1)~[#6]~[#6]~[#6]~[#8]~2"),
    # Strict saturated tetralin (carba-chromane); does NOT match flat aromatic naphthalene.
    "tetralin": Chem.MolFromSmarts("c1ccc2c(c1)[CX4][CX4][CX4][CX4]2"),
    "dihydrobenzofuran": Chem.MolFromSmarts("c1ccc2c(c1)[CX4][CX4][#8]2"),
    "benzodioxane": Chem.MolFromSmarts("c1ccc2c(c1)OCCO2"),
}

DEFAULT_SILLY_REF_PATH = PROJECT_ROOT / "_david" / "output" / "svk_validation" / "papyrus_sillywalks_ref.json"

#: Curated 15-arm evaluation benchmark covering flagship winner, ablations, traps, and priors.
FLAGSHIP_PRESET: tuple[tuple[str, str, str, str], ...] = (
    ("Prior (fdef, MMFF94s)", "20261111_0443_p_m1e10r4c20q1", "prior.tsv", "prior"),
    ("Prior (default, ETKDG)", "20261114_0353_dp_m0e10q0", "prior.tsv", "prior"),
    (
        "Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED",
        "20261111_0443_p_m1e10r4c20q1",
        "final_desired_ratio_at_stop.tsv",
        "flagship",
    ),
    (
        "PRCD fdef MMFF94s K4 ε0.10 (no QED)",
        "20261111_0443_p_m1e10r4c20q0",
        "final_desired_ratio_at_stop.tsv",
        "no_qed",
    ),
    (
        "PRCD fdef ETKDG K4 ε0.10 +QED",
        "20261111_0444_p_m0e10r4c20q1",
        "final_desired_ratio_at_stop.tsv",
        "qed_clean",
    ),
    (
        "PRCD fdef ETKDG K4 ε0.10 (no QED)",
        "20261111_0443_p_m0e10r4c20q0",
        "final_desired_ratio_at_stop.tsv",
        "no_qed",
    ),
    (
        "Opt K=1 Trap (PRCD fdef MMFF94s +QED)",
        "20261111_0444_p_m1e10r1c20q1",
        "final_desired_ratio_at_stop.tsv",
        "k1_trap",
    ),
    (
        "ETKDG K=1 (PRCD fdef +QED)",
        "20261111_0450_p_m0e10r1c20q1",
        "final_desired_ratio_at_stop.tsv",
        "k1_trap",
    ),
    (
        "PRCD default MMFF94s K4 ε0.10 +QED",
        "20261116_0113_dp_m1e10q1",
        "final_desired_ratio_at_stop.tsv",
        "qed_clean",
    ),
    (
        "PRCD default MMFF94s K4 ε0.10 (no QED)",
        "20261114_0349_dp_m1e10q0",
        "final_desired_ratio_at_stop.tsv",
        "no_qed",
    ),
    (
        "PRCD default ETKDG K4 ε0.10 +QED",
        "20261114_0353_dp_m0e10q1",
        "final_desired_ratio_at_stop.tsv",
        "qed_clean",
    ),
    (
        "PRCD default ETKDG K4 ε0.10 (no QED)",
        "20261114_0353_dp_m0e10q0",
        "final_desired_ratio_at_stop.tsv",
        "no_qed",
    ),
    (
        "EGCG Copy (default ETKDG K4 ε0.05 no QED)",
        "20261114_0353_dp_m0e05q0",
        "final_desired_ratio_at_stop.tsv",
        "collapsed",
    ),
    (
        "OE_Mills_Dean MMFF94s K4 ε0.05 +QED",
        "20261111_0530_c_e05fos50q1",
        "final_desired_ratio_at_stop.tsv",
        "other",
    ),
    (
        "WS default MMFF94s K4 ε0.02 +QED",
        "20261116_0156_dw_m1e02r4c20q1",
        "final_desired_ratio_at_stop.tsv",
        "other",
    ),
)

_GROUP_COLORS: dict[str, str] = {
    "prior": "#64748b",
    "flagship": "#0f766e",
    "qed_clean": "#2563eb",
    "k1_trap": "#d97706",
    "no_qed": "#9333ea",
    "collapsed": "#dc2626",
    "other": "#475569",
}

_FLAG_KEYS: tuple[str, ...] = (
    "pains_a",
    "pains_b",
    "pains_c",
    "pains_ab",
    "pains_c_only",
    "pains_any",
    "brenk",
    "catechol",
    "ortho_dioxy",
    "pyrogallol",
    "ester",
    "chromane",
    "tetralin",
    "dihydrobenzofuran",
    "benzodioxane",
)
_FLAG_BIT: dict[str, int] = {k: 1 << i for i, k in enumerate(_FLAG_KEYS)}

#: Compact per-worker cache (no Chem.Mol retained) keyed by (canonical, include_pains_c).
#: Entry: [fp, sparse_keys_tuple, fused_cores_frozenset, consec_rotb, scaf, flags_mask, qed_opt, sa_opt]
_MOL_INTRINSIC_CACHE: dict[
    tuple[str, bool],
    list[Any],
] = {}
#: Lazy per-worker topology-hop fingerprint cache populated ONLY for Gate-0 clean hits: (maccs_fp, gen_murcko_fp).
_HOP_FP_CACHE: dict[str, tuple[Any, Any]] = {}
_MAX_INTRINSIC_CACHE = 40_000


@lru_cache(maxsize=1)
def _filter_catalogs() -> dict[str, FilterCatalog.FilterCatalog]:
    """Lazily construct RDKit PAINS (split A/B/C) and BRENK filter catalogs."""
    enums = FilterCatalog.FilterCatalogParams.FilterCatalogs
    specs = {
        "pains_a": enums.PAINS_A,
        "pains_b": enums.PAINS_B,
        "pains_c": enums.PAINS_C,
        "brenk": enums.BRENK,
    }
    out: dict[str, FilterCatalog.FilterCatalog] = {}
    for key, cat_enum in specs.items():
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(cat_enum)
        out[key] = FilterCatalog.FilterCatalog(params)
    return out


@lru_cache(maxsize=4)
def load_silly_walks_keys(path: Path | None = None) -> frozenset[int] | None:
    """Load known ECFP4 (radius-2 Morgan) sparse keys from a reference JSON dictionary."""
    target = path if path is not None else DEFAULT_SILLY_REF_PATH
    if not target.is_file():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    keys = payload.get("known_keys")
    if not isinstance(keys, list) or not keys:
        return None
    return frozenset(int(k) for k in keys)


def _silly_ref_description(path: Path | None) -> str:
    """Build a dynamic provenance label from a ``silly_walks`` reference JSON file."""
    if path is None or not path.is_file():
        return "reference ECFP4 keys"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return path.name
    src = str(payload.get("source") or path.name)
    n_valid = payload.get("n_valid")
    keys = payload.get("known_keys")
    n_keys = payload.get("n_unique_ecfp4_keys") or (len(keys) if isinstance(keys, list) else None)
    parts: list[str] = []
    if isinstance(n_valid, int) and n_valid > 0:
        parts.append(f"{n_valid:,} mols")
    if isinstance(n_keys, int) and n_keys > 0:
        parts.append(f"{n_keys:,} unfolded ECFP4 keys")
    return f"{src}: {' / '.join(parts)}" if parts else src


def sparse_morgan_keys(mol: Chem.Mol) -> set[int]:
    """Return the set of non-zero unfolded radius-2 Morgan keys on ``mol``."""
    if mol is None:
        return set()
    fp = _SPARSE_MORGAN_GEN.GetSparseCountFingerprint(mol)
    return set(fp.GetNonzeroElements().keys())


def alien_ecfp4_bit_ratio(mol_or_keys: Chem.Mol | Sequence[int] | set[int] | frozenset[int], known_keys: frozenset[int]) -> float:
    """Fraction of non-zero radius-2 Morgan keys absent from ``known_keys`` (Thomas et al. 2022)."""
    if not known_keys:
        return 0.0
    keys = sparse_morgan_keys(mol_or_keys) if isinstance(mol_or_keys, Chem.Mol) else mol_or_keys
    if not keys:
        return 0.0
    alien = sum(1 for k in keys if k not in known_keys)
    return alien / len(keys)


def unfolded_substructure_count(mols: Sequence[Chem.Mol]) -> int:
    """Count unique unfolded Morgan radius-2 keys (#Substructures, Özçelik 2025)."""
    keys: set[int] = set()
    for mol in mols:
        if mol is None:
            continue
        fp = _SPARSE_MORGAN_GEN.GetSparseCountFingerprint(mol)
        keys.update(fp.GetNonzeroElements().keys())
    return len(keys)


def sphere_exclusion_clusters(fps: Sequence[Any], sim_threshold: float = 0.40) -> list[int]:
    """Greedy sphere-exclusion (#Circles): returns centroid indices with pairwise Tanimoto < sim_threshold."""
    centroids: list[Any] = []
    chosen: list[int] = []
    for idx, fp in enumerate(fps):
        if fp is None:
            continue
        if not centroids:
            centroids.append(fp)
            chosen.append(idx)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, centroids)
        if not sims or max(sims) < sim_threshold:
            centroids.append(fp)
            chosen.append(idx)
    return chosen


def sediv_at_k(
    fps: Sequence[Any],
    k: int = 1000,
    sim_threshold: float = 0.40,
    seed: int = 42,
) -> float | None:
    """Sphere-exclusion diversity SEDiv@k (Thomas et al. 2024): clusters / min(n, k)."""
    usable = [fp for fp in fps if fp is not None]
    if not usable:
        return None
    if len(usable) > k:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(usable), size=k, replace=False)
        sample = [usable[int(i)] for i in sorted(idx)]
    else:
        sample = usable
    clusters = sphere_exclusion_clusters(sample, sim_threshold=sim_threshold)
    return round(len(clusters) / len(sample), 4)


def _scaled_shannon_entropy(counts: Sequence[int]) -> float | None:
    """Normalized Shannon entropy in [0, 1]: -sum(p log2 p) / log2(n) (RuSH SI Eq. S1)."""
    arr = np.asarray([c for c in counts if c > 0], dtype=float)
    n = arr.size
    if n == 0:
        return None
    if n == 1:
        return 0.0
    p = arr / arr.sum()
    return round(float(-(p * np.log2(p)).sum() / math.log2(n)), 4)


def scaffold_entropy_metrics(
    canonicals: Sequence[str],
    mols: Sequence[Chem.Mol | None] | None = None,
    scaffolds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute Murcko cyclic-scaffold metrics: F50, SSE_all, SSE_10, exp(H), and acyclic fraction."""
    if scaffolds is None:
        if mols is None:
            mols = [Chem.MolFromSmiles(c) if c else None for c in canonicals]
        valid_mols = [m for m in mols if m is not None]
        n_total = len(valid_mols)
        if n_total == 0:
            return {
                "scaffolds": 0,
                "eff_scaffolds": 0.0,
                "f50": None,
                "sse_all": None,
                "sse_10": None,
                "acyclic_pct": None,
            }
        scaf_list: list[str] = []
        for mol in valid_mols:
            try:
                scaf_list.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "")
            except Exception:
                scaf_list.append("")
    else:
        scaf_list = list(scaffolds)
        n_total = len(scaf_list)
        if n_total == 0:
            return {
                "scaffolds": 0,
                "eff_scaffolds": 0.0,
                "f50": None,
                "sse_all": None,
                "sse_10": None,
                "acyclic_pct": None,
            }

    counts: Counter[str] = Counter()
    acyclic = 0
    for scaf in scaf_list:
        if scaf:
            counts[scaf] += 1
        else:
            acyclic += 1

    acyclic_pct = round(100.0 * acyclic / n_total, 2)
    cyclic_total = sum(counts.values())
    if not counts or cyclic_total == 0:
        return {
            "scaffolds": 0,
            "eff_scaffolds": 0.0,
            "f50": 0.0,
            "sse_all": 0.0,
            "sse_10": 0.0,
            "acyclic_pct": acyclic_pct,
        }

    ordered = [cnt for _, cnt in counts.most_common()]
    arr = np.asarray(ordered, dtype=float)
    p = arr / arr.sum()
    eff_scaff = round(float(np.exp(-(p * np.log(p)).sum())), 1)

    target = 0.5 * cyclic_total
    cumsum = 0
    k50 = len(ordered)
    for idx, cnt in enumerate(ordered, start=1):
        cumsum += cnt
        if cumsum >= target:
            k50 = idx
            break
    f50 = round(k50 / len(ordered), 4)

    return {
        "scaffolds": len(ordered),
        "eff_scaffolds": eff_scaff,
        "f50": f50,
        "sse_all": _scaled_shannon_entropy(ordered),
        "sse_10": _scaled_shannon_entropy(ordered[:10]),
        "acyclic_pct": acyclic_pct,
    }


def _fused_bicyclic_cores(mol: Chem.Mol) -> set[str]:
    """Canonical SMILES of fused/bridged ring-system components (>= 8 ring atoms; skips single rings)."""
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()]
    merged: list[set[int]] = []
    for ring in rings:
        overlapping = [comp for comp in merged if comp & ring]
        if not overlapping:
            merged.append(set(ring))
        else:
            combined = set(ring).union(*overlapping)
            merged = [comp for comp in merged if not (comp & ring)] + [combined]
    cores: set[str] = set()
    for comp in merged:
        if len(comp) >= 8:
            try:
                cores.add(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(comp), canonical=True))
            except Exception:
                continue
    return cores


def _top_fused_core_from_sets(core_sets: Sequence[frozenset[str]]) -> dict[str, Any]:
    """Dominant fused/bridged (>= 8-atom) ring-system share from precomputed core sets."""
    n_valid = len(core_sets)
    if not n_valid:
        return {"top_fused_core_pct": None, "unique_fused_cores": 0, "top_fused_core": ""}
    core_counts: Counter[str] = Counter()
    for cores in core_sets:
        for core in cores:
            core_counts[core] += 1
    if not core_counts:
        return {"top_fused_core_pct": 0.0, "unique_fused_cores": 0, "top_fused_core": ""}
    top_core, top_n = core_counts.most_common(1)[0]
    return {
        "top_fused_core_pct": round(100.0 * top_n / n_valid, 2),
        "unique_fused_cores": len(core_counts),
        "top_fused_core": top_core,
    }


def top_fused_core_metrics(mols: Sequence[Chem.Mol]) -> dict[str, Any]:
    """Dominant fused/bridged (>= 8-atom) ring-system share across valid molecules."""
    valid_mols = [m for m in mols if m is not None]
    return _top_fused_core_from_sets([frozenset(_fused_bicyclic_cores(m)) for m in valid_mols])


def max_consecutive_rotatable_bonds(mol: Chem.Mol) -> int:
    """Return the longest simple atom-chain of consecutive strict rotatable bonds.

    Because every strict rotatable bond is acyclic (``!@``), the subgraph induced by
    matched rotatable bonds is guaranteed to be a forest. Two-pass BFS per connected
    component yields the exact longest simple path (tree diameter) in ``O(|E|)`` time,
    avoiding star-clique overcounting at branched atoms and excluding rigid planar
    amide/ester bonds (matching RDKit's ``Strict`` ``CalcNumRotatableBonds``).
    """
    if mol is None or _ROTB_SMARTS is None:
        return 0
    matches = mol.GetSubstructMatches(_ROTB_SMARTS)
    if not matches:
        return 0
    adj: dict[int, list[int]] = {}
    seen_edges: set[tuple[int, int]] = set()
    for a, b in matches:
        edge = (a, b) if a < b else (b, a)
        if edge in seen_edges:
            continue
        seen_edges.add(edge)
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    visited_global: set[int] = set()
    best = 0
    for start in adj:
        if start in visited_global:
            continue
        q: deque[tuple[int, int]] = deque([(start, 0)])
        seen = {start}
        far_node, far_d = start, 0
        while q:
            u, d = q.popleft()
            if d > far_d:
                far_node, far_d = u, d
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
        visited_global.update(seen)

        q = deque([(far_node, 0)])
        seen2 = {far_node}
        diam = 0
        while q:
            u, d = q.popleft()
            if d > diam:
                diam = d
            for v in adj[u]:
                if v not in seen2:
                    seen2.add(v)
                    q.append((v, d + 1))
        if diam > best:
            best = diam
    return best


def medchem_flags(mol: Chem.Mol, *, include_pains_c: bool = True) -> dict[str, bool]:
    """Evaluate split PAINS (A+B credible vs optional C-tail), BRENK, and EGCG-lineage alerts."""
    if mol is None:
        return {
            "pains_a": False,
            "pains_b": False,
            "pains_c": False,
            "pains_ab": False,
            "pains_c_only": False,
            "pains_any": False,
            "brenk": False,
            "catechol": False,
            "ortho_dioxy": False,
            "pyrogallol": False,
            "ester": False,
            "chromane": False,
            "tetralin": False,
            "dihydrobenzofuran": False,
            "benzodioxane": False,
        }
    cats = _filter_catalogs()
    pa = cats["pains_a"].HasMatch(mol)
    pb = cats["pains_b"].HasMatch(mol)
    # PAINS_C contains 409 tiny 1-14-compound filters (~70% of catalog runtime) and is excluded by default.
    pc = cats["pains_c"].HasMatch(mol) if include_pains_c else False
    brenk = cats["brenk"].HasMatch(mol)
    pab = pa or pb
    out = {
        "pains_a": pa,
        "pains_b": pb,
        "pains_c": pc,
        "pains_ab": pab,
        "pains_c_only": pc and not pab,
        "pains_any": pab or pc,
        "brenk": brenk,
    }
    for name, pat in _MOTIF_SMARTS.items():
        out[name] = bool(pat is not None and mol.HasSubstructMatch(pat))
    return out


def _clean_sa_raw(mol: Chem.Mol, stored_val: float | None) -> float:
    if stored_val is not None and math.isfinite(stored_val) and 0.5 < stored_val < 9.99:
        return float(stored_val)
    try:
        val = float(calculate_sa_score(mol))
        return val if math.isfinite(val) and 0.5 < val < 9.99 else math.nan
    except Exception:
        return math.nan


def _flags_to_mask(flags: dict[str, bool]) -> int:
    mask = 0
    for key, bit in _FLAG_BIT.items():
        if flags.get(key):
            mask |= bit
    return mask


def _generic_murcko_fp(mol: Chem.Mol | None) -> Any | None:
    """Compute ECFP4 fingerprint of a molecule's generic (all-carbon, single-bond) Murcko graph."""
    if mol is None:
        return None
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return None
        gen = MurckoScaffold.MakeScaffoldGeneric(sc)
        return _helpers.morgan_fp(gen)
    except Exception:
        return None


def _hop_fps(canonical: str) -> tuple[Any, Any]:
    """Lazily compute and cache ``(MACCS, generic-Murcko ECFP4)`` only for Gate-0 clean hits."""
    cached = _HOP_FP_CACHE.get(canonical)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return (None, None)
    entry = (MACCSkeys.GenMACCSKeys(mol), _generic_murcko_fp(mol))
    if len(_HOP_FP_CACHE) < _MAX_INTRINSIC_CACHE:
        _HOP_FP_CACHE[canonical] = entry
    return entry


def _intrinsic_mol_entry(
    canonical: str,
    *,
    include_pains_c: bool = False,
    need_qed: bool = False,
    need_sa: bool = False,
) -> tuple[Any, tuple[int, ...], frozenset[str], int, str, int, float | None, float | None] | None:
    """Compute and cache compact intrinsic 2D features without retaining heavy ``Chem.Mol`` objects."""
    cache_key = (canonical, include_pains_c)
    cached = _MOL_INTRINSIC_CACHE.get(cache_key)
    if cached is not None:
        if (need_qed and cached[6] is None) or (need_sa and cached[7] is None):
            mol = Chem.MolFromSmiles(canonical)
            if mol is not None:
                if need_qed and cached[6] is None:
                    cached[6] = float(QED.qed(mol))
                if need_sa and cached[7] is None:
                    cached[7] = _clean_sa_raw(mol, None)
        return (
            cached[0],
            cached[1],
            cached[2],
            cached[3],
            cached[4],
            cached[5],
            cached[6],
            cached[7],
        )
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    fp = _helpers.morgan_fp(mol)
    s_keys = tuple(sparse_morgan_keys(mol))
    fused_cores = frozenset(_fused_bicyclic_cores(mol))
    consec_rotb = max_consecutive_rotatable_bonds(mol)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ""
    except Exception:
        scaf = ""
    fl_mask = _flags_to_mask(medchem_flags(mol, include_pains_c=include_pains_c))
    qed_val = float(QED.qed(mol)) if need_qed else None
    sa_val = _clean_sa_raw(mol, None) if need_sa else None
    entry = [fp, s_keys, fused_cores, consec_rotb, scaf, fl_mask, qed_val, sa_val]
    if len(_MOL_INTRINSIC_CACHE) < _MAX_INTRINSIC_CACHE:
        _MOL_INTRINSIC_CACHE[cache_key] = entry
    return (fp, s_keys, fused_cores, consec_rotb, scaf, fl_mask, qed_val, sa_val)


# ---------------------------------------------------------------------------
# Fast exact 3D Non-Dominated Sorting & Constrained Hypervolume (Fromer 2023)
# ---------------------------------------------------------------------------


def normalized_objectives_3d(
    rocs_vals: Sequence[float] | np.ndarray,
    sa_raw_vals: Sequence[float] | np.ndarray,
    qed_vals: Sequence[float] | np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Map ``(ROCS [0,2], SA_raw [1,10], QED [0,1])`` onto DrugEx's exact ``[0, 1]^3`` reward cube."""
    rocs_arr = np.asarray(rocs_vals, dtype=float)
    sa_arr = np.asarray(sa_raw_vals, dtype=float)
    qed_arr = np.asarray(qed_vals, dtype=float)

    sa_zero = float((config or {}).get("sa_reward_zero", 5.0))
    sa_one = float((config or {}).get("sa_reward_one", 3.0))
    denom = sa_zero - sa_one if sa_zero != sa_one else 2.0

    rocs_norm = np.where(np.isfinite(rocs_arr), np.clip(rocs_arr / 2.0, 0.0, 1.0), 0.0)
    sa_norm = np.where(np.isfinite(sa_arr), np.clip((sa_zero - sa_arr) / denom, 0.0, 1.0), 0.0)
    qed_norm = np.where(np.isfinite(qed_arr), np.clip(qed_arr, 0.0, 1.0), 0.0)
    return np.column_stack([rocs_norm, sa_norm, qed_norm])


def fast_pareto_mask_3d(points: np.ndarray) -> np.ndarray:
    """Exact ``O(N log N)`` Kung-Luccio-Preparata 3D non-dominated mask (all columns maximized; ties kept)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return _helpers.pareto_mask(pts)

    # Deduplicate exact coordinate tuples so identical points receive identical dominance status.
    coord_to_indices: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    for idx, row in enumerate(pts):
        if not (math.isfinite(row[0]) and math.isfinite(row[1]) and math.isfinite(row[2])):
            continue
        coord_to_indices[(float(row[0]), float(row[1]), float(row[2]))].append(idx)

    if not coord_to_indices:
        return np.zeros(n, dtype=bool)

    unique_coords = sorted(coord_to_indices.keys(), key=lambda t: (-t[0], -t[1], -t[2]))
    sky_y: list[float] = []  # strictly ascending y
    sky_z: list[float] = []  # strictly descending z
    out = np.zeros(n, dtype=bool)

    for coord in unique_coords:
        _, y, z = coord
        pos = bisect.bisect_left(sky_y, y)
        if pos < len(sky_y) and sky_z[pos] >= z:
            continue
        for orig_i in coord_to_indices[coord]:
            out[orig_i] = True
        # Maintain strict 2D staircase invariant: remove entries with y <= cur_y and z <= cur_z.
        del_start = pos
        while del_start > 0 and sky_z[del_start - 1] <= z:
            del_start -= 1
        if pos < len(sky_y) and sky_y[pos] == y:
            sky_y[del_start : pos + 1] = [y]
            sky_z[del_start : pos + 1] = [z]
        else:
            sky_y[del_start:pos] = [y]
            sky_z[del_start:pos] = [z]
    return out


def fast_pareto_ranks_3d(points: np.ndarray, max_rank: int | None = None) -> np.ndarray:
    """Assign exact 1-based Non-Dominated Sorting (NDS) ranks in 3D in ``O(N log^2 N)`` time.

    Sorts unique finite points lexicographically descending by ``(x, y, z)`` and maintains a
    monotone 2D ``(y, z)`` Pareto skyline per front. Because dominance across fronts is monotone
    (every point in front ``r+1`` is dominated by some point in front ``r``), binary search over
    active fronts locates each point's exact rank in one pass without front-peeling overhead or
    artificial rank truncation. Non-finite rows receive rank ``0``; when ``max_rank`` is set,
    points beyond ``max_rank`` receive ``max_rank + 1``.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=int)

    coord_to_indices: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    for idx, row in enumerate(pts):
        if not (math.isfinite(row[0]) and math.isfinite(row[1]) and math.isfinite(row[2])):
            continue
        coord_to_indices[(float(row[0]), float(row[1]), float(row[2]))].append(idx)

    unique_coords = sorted(coord_to_indices.keys(), key=lambda t: (-t[0], -t[1], -t[2]))
    ranks = np.zeros(n, dtype=int)
    fronts_y: list[list[float]] = []  # each strictly ascending
    fronts_z: list[list[float]] = []  # each strictly descending

    for coord in unique_coords:
        _, y, z = coord
        lo, hi = 0, len(fronts_y)
        while lo < hi:
            mid = (lo + hi) // 2
            sy = fronts_y[mid]
            pos = bisect.bisect_left(sy, y)
            if pos < len(sy) and fronts_z[mid][pos] >= z:
                lo = mid + 1
            else:
                hi = mid

        rank_val = lo + 1
        if max_rank is not None and rank_val > max_rank:
            capped = max_rank + 1
            for orig_i in coord_to_indices[coord]:
                ranks[orig_i] = capped
            continue

        for orig_i in coord_to_indices[coord]:
            ranks[orig_i] = rank_val

        if lo == len(fronts_y):
            fronts_y.append([y])
            fronts_z.append([z])
        else:
            sy = fronts_y[lo]
            sz = fronts_z[lo]
            pos = bisect.bisect_left(sy, y)
            del_start = pos
            while del_start > 0 and sz[del_start - 1] <= z:
                del_start -= 1
            if pos < len(sy) and sy[pos] == y:
                sy[del_start : pos + 1] = [y]
                sz[del_start : pos + 1] = [z]
            else:
                sy[del_start:pos] = [y]
                sz[del_start:pos] = [z]
    return ranks


def exact_hv_3d(points: np.ndarray) -> float:
    """Exact 3D dominated hypervolume above origin ``(0, 0, 0)``, pruning dominated interior first."""
    pts = np.asarray(points, dtype=float)
    if not pts.size:
        return 0.0
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not pts.size:
        return 0.0
    front = pts[fast_pareto_mask_3d(pts)]
    return round(float(_helpers.dominated_volume(front)), 5)


def attach_pooled_pareto_metrics(
    summaries: list[dict[str, Any]],
    clean_tables: Sequence[pd.DataFrame],
    *,
    prefix: str = "pooled",
    max_rank: int | None = None,
) -> None:
    """Pool clean hits across compared arms and attach uncensored ``Rank 1`` share and mean NDS rank."""
    k_hits = f"{prefix}_rank1_hits"
    k_share = f"{prefix}_rank1_share_pct"
    k_mean = f"{prefix}_mean_rank"

    coords_list: list[np.ndarray] = []
    arm_ids: list[np.ndarray] = []
    for arm_idx, tbl in enumerate(clean_tables):
        if tbl.empty:
            continue
        pts = tbl[["rocs_norm", "sa_norm", "qed_norm"]].to_numpy(dtype=float)
        coords_list.append(pts)
        arm_ids.append(np.full(len(pts), arm_idx, dtype=int))

    if not coords_list:
        for s in summaries:
            s[k_hits] = 0
            s[k_share] = 0.0
            s[k_mean] = None
        return

    all_pts = np.vstack(coords_list)
    all_owners = np.concatenate(arm_ids)
    ranks = fast_pareto_ranks_3d(all_pts, max_rank=max_rank)
    total_rank1 = max(1, int((ranks == 1).sum()))

    for arm_idx, s in enumerate(summaries):
        mask = all_owners == arm_idx
        if not mask.any():
            s[k_hits] = 0
            s[k_share] = 0.0
            s[k_mean] = None
        else:
            arm_ranks = ranks[mask]
            valid_ranks = arm_ranks[arm_ranks > 0]
            r1 = int((valid_ranks == 1).sum())
            s[k_hits] = r1
            s[k_share] = round(100.0 * r1 / total_rank1, 2)
            s[k_mean] = round(float(valid_ranks.mean()), 2) if valid_ranks.size else None


# ---------------------------------------------------------------------------
# Per-arm evaluation & 10,000-replicate bootstrap win-frequency analysis
# ---------------------------------------------------------------------------


def evaluate_arm(
    name: str,
    frame: pd.DataFrame,
    reference_smiles: str = EGCG,
    *,
    config: dict[str, Any] | None = None,
    prior: pd.DataFrame | None = None,
    group: str = "other",
    qed_gate: float = 0.50,
    sa_gate: float = 3.74,
    hop_ecfp4_gate: float = 0.30,
    hop_maccs_gate: float = 0.50,
    hop_gen_murcko_gate: float = 0.55,
    floppy_gate: int | None = 3,
    silly_gate: float = 0.10,
    known_ecfp4_keys: frozenset[int] | None = None,
    cluster_sim: float = 0.40,
    seed: int = 42,
    include_pains_c: bool = False,
    return_clean_table: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame] | tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute Tier-1/2 scorecard metrics, clean-series centroids, and optional clean-hit table."""
    n_total = len(frame)
    if n_total == 0:
        raise ValueError(f"Arm {name!r} has an empty frame.")

    df = frame.copy()
    rocs_col = _helpers._resolve_rocs_column(df, None)
    scale = _helpers.frame_rocs_scale(df, rocs_col, config, prior=prior)
    if rocs_col and rocs_col in df.columns:
        df["_rocs"] = pd.to_numeric(df[rocs_col], errors="coerce") * scale
    else:
        df["_rocs"] = math.nan

    valid_df = _helpers.valid(df)
    n_valid = len(valid_df)
    if "Canonical" not in valid_df.columns:
        if "SMILES" in valid_df.columns and not valid_df.empty:
            valid_df["Canonical"] = [
                Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(str(s))) is not None else ""
                for s in valid_df["SMILES"].fillna("")
            ]
        else:
            valid_df["Canonical"] = pd.Series(dtype=str)
    valid_df["Canonical"] = valid_df["Canonical"].fillna("").astype(str)
    valid_df = valid_df[valid_df["Canonical"] != ""].copy()

    if "Desired" not in valid_df.columns:
        valid_df["Desired"] = 0
    valid_df["Desired"] = pd.to_numeric(valid_df["Desired"], errors="coerce").fillna(0).astype(int)

    sa_source = "SA_raw" if "SA_raw" in valid_df.columns else ("Raw_SA" if "Raw_SA" in valid_df.columns else None)
    agg_spec: dict[str, tuple[str, str]] = {
        "draw_count": ("Canonical", "count"),
        "desired": ("Desired", "max"),
        "rocs": ("_rocs", "max"),
    }
    if "QED" in valid_df.columns:
        valid_df["QED"] = pd.to_numeric(valid_df["QED"], errors="coerce")
        agg_spec["qed"] = ("QED", "first")
    if sa_source is not None:
        valid_df[sa_source] = pd.to_numeric(valid_df[sa_source], errors="coerce")
        agg_spec["sa_raw"] = (sa_source, "first")

    grouped = valid_df.groupby("Canonical", sort=False).agg(**agg_spec).reset_index()
    grouped = grouped.sort_values(
        by=["rocs", "desired", "Canonical"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    ref_mol = Chem.MolFromSmiles(reference_smiles)
    ref_fp = _helpers.morgan_fp(ref_mol) if ref_mol is not None else None
    ref_maccs = MACCSkeys.GenMACCSKeys(ref_mol) if ref_mol is not None else None
    ref_gen_fp = _generic_murcko_fp(ref_mol) if ref_mol is not None else None

    fps: list[Any] = []
    canonicals: list[str] = []
    scaffolds: list[str] = []
    core_sets: list[frozenset[str]] = []
    draw_counts: list[int] = []
    qed_vals: list[float] = []
    sa_vals: list[float] = []
    rocs_vals: list[float] = []
    desired_vals: list[int] = []
    ecfp4_ref_vals: list[float] = []
    consec_rotb_vals: list[int] = []
    alien_ratios: list[float] = []
    flag_masks: list[int] = []
    all_substruct_keys: set[int] = set()
    floppy_gt3 = 0
    silly_fail = 0

    has_qed_col = "qed" in grouped.columns
    has_sa_col = "sa_raw" in grouped.columns
    for row in grouped.itertuples(index=False):
        can = str(row.Canonical)
        q_stored = float(row.qed) if has_qed_col and row.qed is not None and math.isfinite(row.qed) else None
        sa_raw_raw = float(row.sa_raw) if has_sa_col and row.sa_raw is not None else None
        sa_stored = sa_raw_raw if (sa_raw_raw is not None and math.isfinite(sa_raw_raw) and 0.5 < sa_raw_raw < 9.99) else None
        intrinsic = _intrinsic_mol_entry(
            can,
            include_pains_c=include_pains_c,
            need_qed=(q_stored is None),
            need_sa=(sa_stored is None),
        )
        if intrinsic is None:
            continue
        fp, s_keys, fused_cores, consec_rotb, scaf, fl_mask, q_calc, sa_calc = intrinsic
        fps.append(fp)
        canonicals.append(can)
        scaffolds.append(scaf)
        core_sets.append(fused_cores)
        draw_counts.append(int(row.draw_count))
        all_substruct_keys.update(s_keys)
        desired_vals.append(int(row.desired))
        rocs_vals.append(float(row.rocs) if row.rocs is not None and math.isfinite(row.rocs) else math.nan)
        qed_vals.append(q_stored if q_stored is not None else (q_calc if q_calc is not None else math.nan))
        sa_vals.append(sa_stored if sa_stored is not None else (sa_calc if sa_calc is not None else math.nan))
        sim_ref = float(DataStructs.TanimotoSimilarity(ref_fp, fp)) if ref_fp is not None else 0.0
        ecfp4_ref_vals.append(sim_ref)
        consec_rotb_vals.append(consec_rotb)
        flag_masks.append(fl_mask)
        if consec_rotb > 3:
            floppy_gt3 += 1
        if known_ecfp4_keys is not None:
            a_ratio = alien_ecfp4_bit_ratio(s_keys, known_ecfp4_keys)
            alien_ratios.append(a_ratio)
            if a_ratio > silly_gate:
                silly_fail += 1
        else:
            alien_ratios.append(0.0)

    n_unique = len(canonicals)
    unique_ratio = round(n_unique / n_total, 4)
    # Match DrugEx / collapse.py / config.json convention: unique valid desired / n_total.
    desired_ratio = round(sum(desired_vals) / n_total, 4)
    valid_ratio = round(n_valid / n_total, 4)

    circles_all = len(sphere_exclusion_clusters(fps, sim_threshold=cluster_sim))
    sediv_1k = sediv_at_k(fps, k=1000, sim_threshold=cluster_sim, seed=seed)
    n_substructs = len(all_substruct_keys)
    scaf_stats = scaffold_entropy_metrics(canonicals, scaffolds=scaffolds)
    core_stats = _top_fused_core_from_sets(core_sets)

    def _pct(key: str) -> float:
        bit = _FLAG_BIT[key]
        return round(100.0 * sum(1 for m in flag_masks if m & bit) / n_unique, 2) if n_unique else 0.0

    pains_ab_bit = _FLAG_BIT["pains_ab"]
    brenk_bit = _FLAG_BIT["brenk"]
    chromane_bit = _FLAG_BIT["chromane"]
    egcg_lineage_mask = (
        _FLAG_BIT["chromane"]
        | _FLAG_BIT["tetralin"]
        | _FLAG_BIT["dihydrobenzofuran"]
        | _FLAG_BIT["benzodioxane"]
    )

    legacy_clean_indices: list[int] = []
    clean_indices: list[int] = []
    true_hop_indices: list[int] = []
    bioisostere_indices: list[int] = []
    maccs_by_idx: dict[int, float] = {}
    gen_by_idx: dict[int, float] = {}
    for idx in range(n_unique):
        fm = flag_masks[idx]
        base_ok = (
            desired_vals[idx] == 1
            and math.isfinite(qed_vals[idx])
            and qed_vals[idx] >= qed_gate
            and math.isfinite(sa_vals[idx])
            and sa_vals[idx] <= sa_gate
            and not (fm & pains_ab_bit)
            and not (fm & brenk_bit)
            and ecfp4_ref_vals[idx] < hop_ecfp4_gate
        )
        if not base_ok:
            continue
        legacy_clean_indices.append(idx)
        if floppy_gate is not None and consec_rotb_vals[idx] > floppy_gate:
            continue
        if known_ecfp4_keys is not None and alien_ratios[idx] > silly_gate:
            continue
        clean_indices.append(idx)
        maccs_fp, gen_murcko_fp = _hop_fps(canonicals[idx])
        sim_maccs = (
            float(DataStructs.TanimotoSimilarity(ref_maccs, maccs_fp))
            if (ref_maccs is not None and maccs_fp is not None)
            else 0.0
        )
        sim_gen = (
            float(DataStructs.TanimotoSimilarity(ref_gen_fp, gen_murcko_fp))
            if (ref_gen_fp is not None and gen_murcko_fp is not None)
            else 0.0
        )
        maccs_by_idx[idx] = sim_maccs
        gen_by_idx[idx] = sim_gen
        is_true_hop = (
            not (fm & egcg_lineage_mask)
            and sim_maccs < hop_maccs_gate
            and sim_gen < hop_gen_murcko_gate
        )
        if is_true_hop:
            true_hop_indices.append(idx)
        else:
            bioisostere_indices.append(idx)

    legacy_fps = [fps[i] for i in legacy_clean_indices]
    legacy_series_count = len(sphere_exclusion_clusters(legacy_fps, sim_threshold=cluster_sim))

    clean_fps = [fps[i] for i in clean_indices]
    clean_centroid_offsets = sphere_exclusion_clusters(clean_fps, sim_threshold=cluster_sim)
    clean_series_indices = [clean_indices[off] for off in clean_centroid_offsets]

    true_hop_fps = [fps[i] for i in true_hop_indices]
    true_hop_series_count = len(sphere_exclusion_clusters(true_hop_fps, sim_threshold=cluster_sim))
    bioisostere_fps = [fps[i] for i in bioisostere_indices]
    bioisostere_series_count = len(sphere_exclusion_clusters(bioisostere_fps, sim_threshold=cluster_sim))

    # Map every clean hit to its greedy sphere-exclusion series ID (0..S-1) for fast bootstrap resampling.
    centroid_fps = [clean_fps[off] for off in clean_centroid_offsets]
    clean_series_ids: list[int] = []
    for fp in clean_fps:
        if not centroid_fps:
            clean_series_ids.append(0)
        else:
            sims = DataStructs.BulkTanimotoSimilarity(fp, centroid_fps)
            clean_series_ids.append(int(np.argmax(sims)))

    all_pts_3d = normalized_objectives_3d(rocs_vals, sa_vals, qed_vals, config=config) if n_unique else np.empty((0, 3))
    clean_pts_3d = all_pts_3d[clean_indices] if clean_indices else np.empty((0, 3))
    nc_clean_indices = [i for i in clean_indices if not (flag_masks[i] & chromane_bit)]
    nc_clean_pts_3d = all_pts_3d[nc_clean_indices] if nc_clean_indices else np.empty((0, 3))
    true_hop_pts_3d = all_pts_3d[true_hop_indices] if true_hop_indices else np.empty((0, 3))
    hv_3d_all = exact_hv_3d(all_pts_3d)
    hv_3d_clean = exact_hv_3d(clean_pts_3d)
    hv_3d_clean_non_chromane = exact_hv_3d(nc_clean_pts_3d)
    hv_3d_true_hop = exact_hv_3d(true_hop_pts_3d)
    pareto_front_clean = int(fast_pareto_mask_3d(clean_pts_3d).sum()) if len(clean_pts_3d) else 0
    true_hop_set = set(true_hop_indices)

    leads_rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(clean_series_indices, start=1):
        fused_lbl = ";".join(sorted(core_sets[idx]))
        leads_rows.append(
            {
                "arm": name,
                "rank": rank,
                "Canonical": canonicals[idx],
                "ROCS": round(rocs_vals[idx], 4) if math.isfinite(rocs_vals[idx]) else math.nan,
                "QED": round(qed_vals[idx], 4),
                "SA_raw": round(sa_vals[idx], 4),
                "ECFP4_EGCG": round(ecfp4_ref_vals[idx], 4),
                "MACCS_EGCG": round(maccs_by_idx.get(idx, 0.0), 4),
                "GenMurk_EGCG": round(gen_by_idx.get(idx, 0.0), 4),
                "hop_class": "Class_B_True_Hop" if idx in true_hop_set else "Class_A_Bioisostere",
                "consec_rotb": consec_rotb_vals[idx],
                "alien_ecfp4_pct": round(100.0 * alien_ratios[idx], 2) if known_ecfp4_keys is not None else None,
                "top_fused_core": fused_lbl,
            }
        )

    clean_table = pd.DataFrame(
        {
            "arm": [name] * len(clean_indices),
            "Canonical": [canonicals[i] for i in clean_indices],
            "Scaffold": [scaffolds[i] for i in clean_indices],
            "draw_count": [draw_counts[i] for i in clean_indices],
            "series_id": clean_series_ids,
            "ROCS": [rocs_vals[i] for i in clean_indices],
            "QED": [qed_vals[i] for i in clean_indices],
            "SA_raw": [sa_vals[i] for i in clean_indices],
            "rocs_norm": clean_pts_3d[:, 0].tolist() if len(clean_pts_3d) else [],
            "sa_norm": clean_pts_3d[:, 1].tolist() if len(clean_pts_3d) else [],
            "qed_norm": clean_pts_3d[:, 2].tolist() if len(clean_pts_3d) else [],
            "ECFP4_EGCG": [ecfp4_ref_vals[i] for i in clean_indices],
            "MACCS_EGCG": [maccs_by_idx.get(i, 0.0) for i in clean_indices],
            "GenMurk_EGCG": [gen_by_idx.get(i, 0.0) for i in clean_indices],
            "consec_rotb": [consec_rotb_vals[i] for i in clean_indices],
            "alien_ecfp4_ratio": [alien_ratios[i] for i in clean_indices],
            "chromane": [bool(flag_masks[i] & chromane_bit) for i in clean_indices],
            "egcg_lineage": [bool(flag_masks[i] & egcg_lineage_mask) for i in clean_indices],
            "hop_class": [
                "Class_B_True_Hop" if i in true_hop_set else "Class_A_Bioisostere"
                for i in clean_indices
            ],
        }
    )

    rocs_clean = [r for r in rocs_vals if math.isfinite(r)]
    qed_clean = [q for q in qed_vals if math.isfinite(q)]
    sa_clean = [s for s in sa_vals if math.isfinite(s)]
    egcg_lineage_pct = round(100.0 * sum(1 for m in flag_masks if m & egcg_lineage_mask) / n_unique, 2) if n_unique else 0.0
    summary: dict[str, Any] = {
        "arm": name,
        "group": group,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_unique": n_unique,
        "valid_ratio": valid_ratio,
        "unique_ratio": unique_ratio,
        "desired_ratio": desired_ratio,
        "naive_uniq_x_des": round(unique_ratio * desired_ratio, 4),
        "rocs_med": round(float(np.median(rocs_clean)), 3) if rocs_clean else None,
        "rocs_p90": round(float(np.percentile(rocs_clean, 90)), 3) if rocs_clean else None,
        "qed_med": round(float(np.median(qed_clean)), 3) if qed_clean else None,
        "sa_med": round(float(np.median(sa_clean)), 3) if sa_clean else None,
        "circles_all": circles_all,
        "sediv_1k": sediv_1k,
        "substructures": n_substructs,
        **scaf_stats,
        **core_stats,
        "pains_any_pct": _pct("pains_any") if include_pains_c else None,
        "pains_a_pct": _pct("pains_a"),
        "pains_b_pct": _pct("pains_b"),
        "pains_ab_pct": _pct("pains_ab"),
        "pains_c_only_pct": _pct("pains_c_only") if include_pains_c else None,
        "brenk_pct": _pct("brenk"),
        "catechol_pct": _pct("catechol"),
        "ortho_dioxy_pct": _pct("ortho_dioxy"),
        "pyrogallol_pct": _pct("pyrogallol"),
        "ester_pct": _pct("ester"),
        "chromane_pct": _pct("chromane"),
        "egcg_lineage_pct": egcg_lineage_pct,
        "non_chromane_hop_pct": round(100.0 - _pct("chromane"), 2) if n_unique else 0.0,
        "floppy_chain_gt3_pct": round(100.0 * floppy_gt3 / n_unique, 2) if n_unique else 0.0,
        "silly_walks_pct": round(100.0 * silly_fail / n_unique, 2) if (n_unique and known_ecfp4_keys is not None) else None,
        "clean_hits_no_floppy": len(legacy_clean_indices),
        "clean_series_no_floppy": legacy_series_count,
        "clean_hits": len(clean_indices),
        "clean_hits_non_chromane": len(nc_clean_indices),
        "clean_hit_yield": round(len(clean_indices) / n_total, 4),
        "clean_hit_series": len(clean_series_indices),
        "bioisostere_hits": len(bioisostere_indices),
        "bioisostere_series": bioisostere_series_count,
        "true_hop_hits": len(true_hop_indices),
        "true_hop_series": true_hop_series_count,
        "pareto_front_clean": pareto_front_clean,
        "hv_3d_all": hv_3d_all,
        "hv_3d_clean": hv_3d_clean,
        "hv_3d_clean_non_chromane": hv_3d_clean_non_chromane,
        "hv_3d_true_hop": hv_3d_true_hop,
    }
    leads_df = pd.DataFrame(leads_rows)
    if return_clean_table:
        return summary, leads_df, clean_table
    return summary, leads_df


def bootstrap_finalist_wins(
    arm_names: Sequence[str],
    n_totals: Sequence[int],
    clean_tables: Sequence[pd.DataFrame],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ``10,000``-replicate multinomial bootstrap CIs and pairwise win frequencies (Simonyan 2026).

    For each arm of ``N = n_total`` draws, clean molecules have observed draw multiplicities
    ``c_1, ..., c_M`` and non-clean draws have ``N - sum(c_i)``. Resampling ``N`` draws with
    replacement follows ``Multinomial(N, [c_1/N, ..., c_M/N, p_non_clean])``, allowing exact
    vectorized resampling of series survival and clean yield across ``10,000`` replicates.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    rng = np.random.default_rng(seed)
    k_arms = len(arm_names)
    series_draws = np.zeros((k_arms, n_boot), dtype=float)
    yield_draws = np.zeros((k_arms, n_boot), dtype=float)
    draw_yield_draws = np.zeros((k_arms, n_boot), dtype=float)

    for idx, (n_tot, tbl) in enumerate(zip(n_totals, clean_tables, strict=True)):
        if tbl.empty or n_tot <= 0:
            continue
        counts = tbl["draw_count"].to_numpy(dtype=float)
        total_c = float(counts.sum())
        if total_c > float(n_tot) + 1e-9:
            raise ValueError(
                f"Arm {arm_names[idx]!r} clean draw_count sum ({total_c:.0f}) exceeds n_total ({n_tot})."
            )
        s_ids = tbl["series_id"].to_numpy(dtype=int)
        n_series = int(s_ids.max()) + 1 if len(s_ids) else 0
        p_clean = counts / float(n_tot)
        p_sum = float(p_clean.sum())
        if p_sum >= 1.0:
            p_clean = p_clean / p_sum
            probs = np.append(p_clean, 0.0)
        else:
            probs = np.append(p_clean, 1.0 - p_sum)

        # Multinomial sample: shape (n_boot, M + 1)
        sampled = rng.multinomial(int(n_tot), probs, size=n_boot)[:, :-1]
        yield_draws[idx] = (sampled > 0).sum(axis=1) / float(n_tot)
        draw_yield_draws[idx] = sampled.sum(axis=1) / float(n_tot)

        # Aggregate draw counts per series_id: a series survives in replicate b iff >=1 member is drawn.
        series_counts = np.zeros((n_boot, n_series), dtype=int)
        for col_i, sid in enumerate(s_ids):
            series_counts[:, sid] += sampled[:, col_i]
        series_draws[idx] = (series_counts > 0).sum(axis=1)

    ddof = 1 if n_boot > 1 else 0
    ci_rows: list[dict[str, Any]] = []
    for idx, arm in enumerate(arm_names):
        sd = series_draws[idx]
        yd = yield_draws[idx]
        dyd = draw_yield_draws[idx]
        ci_rows.append(
            {
                "arm": arm,
                "boot_series_mean": round(float(sd.mean()), 1),
                "boot_series_sd": round(float(sd.std(ddof=ddof)), 1),
                "boot_series_ci95_lo": round(float(np.percentile(sd, 2.5)), 1),
                "boot_series_ci95_hi": round(float(np.percentile(sd, 97.5)), 1),
                "boot_clean_yield_mean": round(float(yd.mean()), 4),
                "boot_clean_yield_ci95_lo": round(float(np.percentile(yd, 2.5)), 4),
                "boot_clean_yield_ci95_hi": round(float(np.percentile(yd, 97.5)), 4),
                "boot_draw_yield_mean": round(float(dyd.mean()), 4),
            }
        )

    win_matrix: dict[str, list[Any]] = {"arm": list(arm_names)}
    mean_wins: list[float] = []
    for i in range(k_arms):
        wins_against_others: list[float] = []
        for j in range(k_arms):
            if i == j:
                continue
            win_rate = float((series_draws[i] > series_draws[j]).mean() + 0.5 * (series_draws[i] == series_draws[j]).mean())
            wins_against_others.append(win_rate)
        mean_wins.append(round(100.0 * float(np.mean(wins_against_others)), 1) if wins_against_others else 50.0)
    win_matrix["mean_win_pct"] = mean_wins

    for j, col_arm in enumerate(arm_names):
        col_vals: list[float] = []
        for i in range(k_arms):
            if i == j:
                col_vals.append(50.0)
            else:
                w = float((series_draws[i] > series_draws[j]).mean() + 0.5 * (series_draws[i] == series_draws[j]).mean())
                col_vals.append(round(100.0 * w, 1))
        win_matrix[f"vs_{col_arm}"] = col_vals

    ci_df = pd.DataFrame(ci_rows)
    ci_df["mean_boot_win_pct"] = mean_wins
    return ci_df, pd.DataFrame(win_matrix)


# ---------------------------------------------------------------------------
# Plotting & Markdown formatting
# ---------------------------------------------------------------------------


def _place_scatter_labels(
    ax: Any,
    items: Sequence[tuple[float, float, str, float]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    fontsize: float = 6.9,
    obstacles: Sequence[tuple[float, float, float]] | None = None,
) -> None:
    """Place scatter-plot annotations deterministically without box/marker collisions."""
    x_span = max(1e-9, xlim[1] - xlim[0])
    y_span = max(1e-9, ylim[1] - ylim[0])
    pts_norm = [((x - xlim[0]) / x_span, (y - ylim[0]) / y_span, r_pt) for x, y, _, r_pt in items]
    obs_norm = (
        [((x - xlim[0]) / x_span, (y - ylim[0]) / y_span, r_pt) for x, y, r_pt in obstacles]
        if obstacles is not None
        else pts_norm
    )
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _box_for(xn: float, yn: float, text: str, dx_pt: float, dy_pt: float, ha: str) -> tuple[float, float, float, float]:
        # Approximate label footprint in normalized axes coordinates (tuned for 16.5x11.8 in 2x2 subplot).
        dx_n = dx_pt / 420.0
        dy_n = dy_pt / 290.0
        w_n = 0.0115 * len(text) * (fontsize / 6.9)
        h_n = 0.036 * (fontsize / 6.9)
        cx = xn + dx_n
        cy = yn + dy_n
        if ha == "left":
            x0, x1 = cx, cx + w_n
        elif ha == "right":
            x0, x1 = cx - w_n, cx
        else:
            x0, x1 = cx - 0.5 * w_n, cx + 0.5 * w_n
        return (x0, cy - 0.5 * h_n, x1, cy + 0.5 * h_n)

    def _penalty(box: tuple[float, float, float, float]) -> float:
        x0, y0, x1, y1 = box
        pen = 0.0
        if x0 < 0.01:
            pen += 100.0 * (0.01 - x0)
        if x1 > 0.99:
            pen += 100.0 * (x1 - 0.99)
        if y0 < 0.01:
            pen += 100.0 * (0.01 - y0)
        if y1 > 0.99:
            pen += 100.0 * (y1 - 0.99)
        for bx0, by0, bx1, by1 in placed_boxes:
            ox = min(x1, bx1) - max(x0, bx0)
            oy = min(y1, by1) - max(y0, by0)
            if ox > -0.004 and oy > -0.004:
                pen += 40.0 * (ox + 0.008) * (oy + 0.008) + 2.0
        for px, py, r_pt in obs_norm:
            rx = max(0.016, (r_pt + 3.0) / 420.0)
            ry = max(0.020, (r_pt + 3.0) / 290.0)
            if (x0 - rx) <= px <= (x1 + rx) and (y0 - ry) <= py <= (y1 + ry):
                pen += 1.5
        return pen

    for idx, (x_v, y_v, text, r_pt) in enumerate(items):
        xn, yn, _ = pts_norm[idx]
        pad = max(7.0, r_pt + 4.5)
        prefer_right = xn > 0.52
        base_cands = [
            (-pad, 4.0, "right") if prefer_right else (pad, 4.0, "left"),
            (pad, 4.0, "left") if prefer_right else (-pad, 4.0, "right"),
            (-pad, -10.0, "right") if prefer_right else (pad, -10.0, "left"),
            (pad, -10.0, "left") if prefer_right else (-pad, -10.0, "right"),
            (0.0, pad + 5.0, "center"),
            (0.0, -(pad + 6.0), "center"),
            (pad + 18.0, 6.0, "left"),
            (pad + 18.0, -14.0, "left"),
            (-pad - 5.0, 14.0, "right"),
            (pad + 5.0, 14.0, "left"),
            (-pad - 5.0, -16.0, "right"),
            (pad + 5.0, -16.0, "left"),
            (0.0, pad + 15.0, "center"),
            (0.0, -(pad + 16.0), "center"),
        ]
        best_cand = base_cands[0]
        best_box = _box_for(xn, yn, text, *best_cand)
        best_pen = _penalty(best_box)
        for cand in base_cands[1:]:
            box = _box_for(xn, yn, text, *cand)
            pen = _penalty(box)
            if pen < best_pen - 1e-6:
                best_pen = pen
                best_cand = cand
                best_box = box
                if best_pen == 0.0:
                    break
        placed_boxes.append(best_box)
        dx, dy, ha = best_cand
        dist = math.hypot(dx, dy)
        arrow = (
            {"arrowstyle": "-", "color": "#94a3b8", "lw": 0.65, "shrinkA": 0, "shrinkB": 2}
            if dist > pad + 7.5
            else None
        )
        ax.annotate(
            text,
            (x_v, y_v),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=fontsize,
            ha=ha,
            va="center",
            color="#1e293b",
            arrowprops=arrow,
        )


def _plot_scorecard(df: pd.DataFrame, out_png: Path) -> None:
    """Render a 2x2 Tier-1 Model Evaluation Scorecard diagnostic PNG."""
    df = df.reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.26, top=0.91, bottom=0.07, left=0.17, right=0.97)
    fig.suptitle(
        f"Tier-1 DrugEx Model Evaluation Scorecard (n = {len(df)} Arms · Constrained 3D HV, Floppy Gate & Clean Series)",
        fontsize=13.2,
        fontweight="bold",
    )

    colors = [_GROUP_COLORS.get(g, "#475569") for g in df["group"]]

    # Panel A: Constrained 3D Hypervolume vs. Distinct Clean Hit Series (size ~ pooled Rank 1 hits)
    ax = axes[0, 0]
    r1_sizes = [90.0 + 3.0 * float(r or 0) for r in df.get("pooled_rank1_hits", [0] * len(df))]
    ax.scatter(
        df["hv_3d_clean"],
        df["clean_hit_series"],
        c=colors,
        s=r1_sizes,
        edgecolors="#0f172a",
        linewidths=0.7,
        alpha=0.9,
        zorder=3,
    )
    x_lo = float(df["hv_3d_clean"].min())
    x_hi = float(df["hv_3d_clean"].max())
    x_pad = max(0.03, 0.16 * (x_hi - x_lo))
    xlim_a = (max(0.0, x_lo - x_pad), x_hi + x_pad)
    ylim_a = (float(df["clean_hit_series"].min()) - 45.0, float(df["clean_hit_series"].max()) + 65.0)
    ax.set_xlim(*xlim_a)
    ax.set_ylim(*ylim_a)
    items_a: list[tuple[float, float, str, float]] = []
    for row_idx, row in df.sort_values("clean_hit_series", ascending=False).iterrows():
        x_v = float(row["hv_3d_clean"])
        y_v = float(row["clean_hit_series"])
        if not (math.isfinite(x_v) and math.isfinite(y_v)):
            continue
        r_pt = math.sqrt(r1_sizes[int(row_idx)] / math.pi)
        items_a.append((x_v, y_v, _short_tag(str(row["arm"])), r_pt))
    _place_scatter_labels(ax, items_a, xlim_a, ylim_a, fontsize=6.9)
    ax.set_xlabel("Constrained 3D Dominated Hypervolume HV₃D (Clean Hits)", fontsize=10)
    ax.set_ylabel("#Distinct Clean Hit Series (ECFP4 < 0.4, consec_rotb ≤ 3)", fontsize=10)
    ax.set_title("A. Clean Series Yield vs. Constrained 3D HV (size ∝ Rank-1 share)", fontsize=10.8, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Silent Core Lock-In (Top Fused Core Share vs. SSE_10, size = F50)
    ax = axes[0, 1]
    sizes = [
        max(45.0, (float(f) if f is not None and math.isfinite(float(f)) else 0.01) * 1400.0)
        for f in df["f50"]
    ]
    ax.scatter(
        df["top_fused_core_pct"],
        df["sse_10"],
        c=colors,
        s=sizes,
        alpha=0.88,
        edgecolors="#0f172a",
        linewidths=0.7,
        zorder=3,
    )
    ax.axvline(20.0, color="#dc2626", linestyle="--", linewidth=1.2, label="20% lock-in bound (Slide 08)")
    xlim_b = (-2.0, 58.0)
    ylim_b = (0.63, 1.01)
    ax.set_xlim(*xlim_b)
    ax.set_ylim(*ylim_b)
    obs_b: list[tuple[float, float, float]] = []
    items_b: list[tuple[float, float, str, float]] = []
    for row_idx, row in df.sort_values("sse_10", ascending=False).iterrows():
        raw_x, raw_y, raw_f = row["top_fused_core_pct"], row["sse_10"], row["f50"]
        if any(v is None or not math.isfinite(float(v)) for v in (raw_x, raw_y, raw_f)):
            continue
        x_val, y_val, f50_val = float(raw_x), float(raw_y), float(raw_f)
        r_pt = math.sqrt(sizes[int(row_idx)] / math.pi)
        obs_b.append((x_val, y_val, r_pt))
        tag = _short_tag(str(row["arm"]))
        if x_val < 12.0 and y_val > 0.89:
            if str(row["group"]) != "flagship" and tag not in {"K1_opt+Q", "fdef M0 K4 ε0.10 noQ"}:
                continue
        if tag == "Prior (def, M0)":
            continue
        items_b.append((x_val, y_val, f"{tag} (F50={f50_val:.2f})", r_pt))
    _place_scatter_labels(ax, items_b, xlim_b, ylim_b, fontsize=6.8, obstacles=obs_b)
    ax.set_xlabel("Top Fused Bicyclic Core (>=8 atoms) Share (%)", fontsize=10)
    ax.set_ylabel("Top-10 Scaffold Scaled Shannon Entropy (SSE₁₀)", fontsize=10)
    ax.set_title("B. Core Concentration Check (marker size ∝ F50)", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Floppy-Chain & MedChem Purge Impact (Before vs After consec_rotb <= 3 + silly_walks)
    ax = axes[1, 0]
    order_df = df.sort_values("clean_hit_series", ascending=True).reset_index(drop=True)
    y = np.arange(len(order_df))
    labels = [_short_tag(str(a)) for a in order_df["arm"]]
    ax.barh(
        y + 0.16,
        order_df["clean_series_no_floppy"],
        height=0.30,
        color="#cbd5e1",
        edgecolor="#64748b",
        label="Before floppy/silly gate",
    )
    ax.barh(
        y - 0.16,
        order_df["clean_hit_series"],
        height=0.30,
        color="#0f766e",
        label="Strict Clean Series (consec_rotb ≤ 3)",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("#Distinct Clean Hit Series (ECFP4 Tanimoto < 0.4)", fontsize=10)
    ax.set_title("C. Impact of Floppy-Linker & Plausibility Gate", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    # Panel D: MedChem Liabilities (PAINS_A+B, BRENK, Floppy > 3, optional SillyWalks > 10%)
    ax = axes[1, 1]
    has_silly = "silly_walks_pct" in order_df.columns and order_df["silly_walks_pct"].notna().any()
    if has_silly:
        ax.barh(y - 0.30, order_df["pains_ab_pct"], height=0.19, color="#b91c1c", label="PAINS_A+B (%)")
        ax.barh(y - 0.10, order_df["brenk_pct"], height=0.19, color="#f59e0b", label="BRENK (%)")
        ax.barh(y + 0.10, order_df["floppy_chain_gt3_pct"], height=0.19, color="#6366f1", alpha=0.9, label="Floppy strict rotb > 3 (%)")
        ax.barh(y + 0.30, order_df["silly_walks_pct"].fillna(0.0), height=0.19, color="#0ea5e9", alpha=0.85, label="SillyWalks > 10% (%)")
    else:
        ax.barh(y - 0.24, order_df["pains_ab_pct"], height=0.22, color="#b91c1c", label="PAINS_A+B (%)")
        ax.barh(y, order_df["brenk_pct"], height=0.22, color="#f59e0b", label="BRENK (%)")
        ax.barh(y + 0.24, order_df["floppy_chain_gt3_pct"], height=0.22, color="#6366f1", alpha=0.85, label="Floppy strict rotb > 3 (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("Prevalence in Unique Valid Molecules (%)", fontsize=10)
    ax.set_title("D. Structural Alerts, Floppy-Linker & Plausibility Prevalence", fontsize=10.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_all_runs_overview(
    df: pd.DataFrame,
    boot_ci_df: pd.DataFrame,
    out_png: Path,
) -> None:
    """Render a 2x2 full-campaign diagnostic across all complete non-pilot RL runs."""
    fig, axes = plt.subplots(2, 2, figsize=(18.5, 12.0), dpi=180)
    plt.subplots_adjust(hspace=0.34, wspace=0.44, top=0.91, bottom=0.08, left=0.07, right=0.98)
    fig.suptitle(
        f"Full-Campaign DrugEx RL Evaluation (n = {len(df)} Complete Runs · PRCD vs. WS, Color FF, 3D HV & Bootstrap CIs)",
        fontsize=13.2,
        fontweight="bold",
    )

    # Panel A: Constrained 3D HV vs Strict #Clean Series across all runs (colored by scheme x include_qed)
    ax = axes[0, 0]
    strata = [
        ("PRCD", True, "#0f766e", "o", "PRCD +QED"),
        ("PRCD", False, "#9333ea", "^", "PRCD no-QED"),
        ("WS", True, "#2563eb", "s", "WS +QED"),
        ("WS", False, "#ea580c", "D", "WS no-QED"),
    ]
    for scheme, inc_q, col, marker, lbl in strata:
        sub = df[(df["scheme"] == scheme) & (df["include_qed"] == inc_q)]
        if sub.empty:
            continue
        ax.scatter(
            sub["hv_3d_clean"],
            sub["clean_hit_series"],
            c=col,
            marker=marker,
            s=46,
            alpha=0.78,
            edgecolors="#0f172a",
            linewidths=0.45,
            label=f"{lbl} (n={len(sub)})",
        )
    ax.set_xlabel("Constrained 3D Dominated Hypervolume HV₃D (Clean Hits)", fontsize=10)
    ax.set_ylabel("#Strict Clean Hit Series (ECFP4 < 0.4, consec_rotb ≤ 3)", fontsize=10)
    ax.set_title(f"A. Pareto vs. WeightedSum Across All {len(df)} Complete Runs", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.4)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Clean Series Yield by color_ff x scheme (+QED runs, ε > 0)
    ax = axes[0, 1]
    qed_df = df[(df["include_qed"] == True) & (df["epsilon"] > 0.0)].copy()  # noqa: E712
    groups_b: list[tuple[str, np.ndarray, str]] = []
    palette_b = {"PRCD": "#0f766e", "WS": "#2563eb"}
    for cff in ("fdef", "default", "oe_mills_dean"):
        for sch in ("PRCD", "WS"):
            vals = qed_df[(qed_df["color_ff"] == cff) & (qed_df["scheme"] == sch)]["clean_hit_series"].dropna().to_numpy()
            if len(vals):
                groups_b.append((f"{cff}\n({sch}, n={len(vals)})", vals, palette_b[sch]))
    if groups_b:
        bp = ax.boxplot(
            [g[1] for g in groups_b],
            tick_labels=[g[0] for g in groups_b],
            patch_artist=True,
            widths=0.55,
        )
        for patch, g in zip(bp["boxes"], groups_b, strict=True):
            patch.set_facecolor(g[2])
            patch.set_alpha(0.72)
    ax.set_ylabel("#Strict Clean Hit Series", fontsize=10)
    ax.set_title("B. Color Typing × Reward Scheme (+QED, ε > 0)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.3)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel C: Naive Uniqueness x Desirability vs Strict Clean Hit Series (revealing WS desirability bias!)
    ax = axes[1, 0]
    for scheme, inc_q, col, marker, lbl in strata:
        sub = df[(df["scheme"] == scheme) & (df["include_qed"] == inc_q)]
        if sub.empty:
            continue
        ax.scatter(
            sub["naive_uniq_x_des"],
            sub["clean_hit_series"],
            c=col,
            marker=marker,
            s=44,
            alpha=0.75,
            edgecolors="#0f172a",
            linewidths=0.4,
            label=lbl,
        )
    ax.set_xlabel("Naive Uniqueness × Desirability (desired_ratio bias)", fontsize=10)
    ax.set_ylabel("#Strict Clean Hit Series", fontsize=10)
    ax.set_title("C. Why Uniqueness × Desirability Misranks WS vs. PRCD", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.4)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel D: Top Finalists 10,000-Bootstrap 95% CIs (sorted monotonically by bootstrap mean)
    ax = axes[1, 1]
    if not boot_ci_df.empty:
        b_ord = boot_ci_df.sort_values(
            by=["boot_series_mean", "mean_boot_win_pct"], ascending=[True, True]
        ).reset_index(drop=True)
        y_pos = np.arange(len(b_ord))
        means = b_ord["boot_series_mean"].to_numpy(dtype=float)
        err_lo = means - b_ord["boot_series_ci95_lo"].to_numpy(dtype=float)
        err_hi = b_ord["boot_series_ci95_hi"].to_numpy(dtype=float) - means
        ax.barh(y_pos, means, xerr=[err_lo, err_hi], height=0.58, color="#0f766e", alpha=0.85, capsize=3.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([_short_tag(str(a)).replace(" w0.5", "") for a in b_ord["arm"]], fontsize=7.6)
        has_obs = "obs_clean_series" in b_ord.columns
        for yi, (_, r) in enumerate(b_ord.iterrows()):
            obs_str = f" · obs={int(r['obs_clean_series'])}" if has_obs else ""
            ax.text(
                float(r["boot_series_ci95_hi"]) + 6.0,
                yi,
                f"win={r['mean_boot_win_pct']:.0f}%{obs_str}",
                va="center",
                fontsize=7.3,
                color="#1e293b",
            )
        ax.set_xlim(0.0, float(b_ord["boot_series_ci95_hi"].max()) * 1.32)
    ax.set_xlabel("Bootstrap Resampled #Clean Series (Mean ± 95% CI, 10k reps)", fontsize=10)
    ax.set_title("D. Top-8 Distinct Configs (10,000-Bootstrap CIs & Win %)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _short_tag(arm: str) -> str:
    """Short readable label for plot annotations."""
    replacements = (
        ("Flagship ★ ", "★ "),
        ("PRCD ", ""),
        (" (no QED)", " noQ"),
        (" no QED", " noQ"),
        (" +QED", " +Q"),
        ("MMFF94s", "M1"),
        ("ETKDG", "M0"),
        ("default", "def"),
        ("OE_Mills_Dean", "OE"),
        ("Opt K=1 Trap (fdef M1 +Q)", "K1_opt+Q"),
        ("ETKDG K=1 (fdef +Q)", "K1_raw+Q"),
        ("M0 K=1 (fdef +Q)", "K1_raw+Q"),
        ("EGCG Copy (def M0 K4 ε0.05 noQ)", "EGCG_copy"),
    )
    out = arm
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def _df_to_markdown(frame: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown pipe table without optional tabulate."""
    headers = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = [str(v).replace("|", "\\|") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _eval_preset_worker(
    task: tuple[int, str, str, str, str, Path, bool, Path | None],
) -> tuple[int, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate one arm in a worker process and return summary, leads, and clean-hit table."""
    idx, label, run_id, arm_file, group, run_dir, include_pains_c, silly_ref_path = task
    arm_path = run_dir / arm_file
    if not arm_path.is_file():
        raise FileNotFoundError(f"Missing arm file {arm_path}")
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    prior_path = run_dir / "prior.tsv"
    prior_df = _read_table(prior_path) if prior_path.is_file() and arm_file != "prior.tsv" else None
    frame = _read_table(arm_path)
    ref_smi = str(cfg.get("reference_smiles") or EGCG)
    known_keys = load_silly_walks_keys(silly_ref_path) if silly_ref_path is not None else None
    res = evaluate_arm(
        label,
        frame,
        ref_smi,
        config=cfg,
        prior=prior_df,
        group=group,
        known_ecfp4_keys=known_keys,
        include_pains_c=include_pains_c,
        return_clean_table=True,
    )
    assert len(res) == 3
    summary, leads, clean_tbl = res
    summary["run_id"] = run_id
    summary["arm_file"] = arm_file
    return idx, summary, leads, clean_tbl


def run_preset_flagship(
    output_root: Path,
    out_dir: Path,
    *,
    workers: int | None = None,
    include_pains_c: bool = False,
    silly_ref_path: Path | None = DEFAULT_SILLY_REF_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the 15-arm ``FLAGSHIP_PRESET`` and write TSV, Markdown, and PNG deliverables."""
    runs_by_name = {p.name: p for p in _helpers.iter_run_dirs(output_root)}
    use_silly = silly_ref_path if (silly_ref_path is not None and silly_ref_path.is_file()) else None
    tasks: list[tuple[int, str, str, str, str, Path, bool, Path | None]] = []
    for idx, (label, run_id, arm_file, group) in enumerate(FLAGSHIP_PRESET):
        run_dir = runs_by_name.get(run_id)
        if run_dir is None:
            raise FileNotFoundError(f"Run directory not found for preset entry: {run_id}")
        tasks.append((idx, label, run_id, arm_file, group, run_dir, include_pains_c, use_silly))

    n_workers = max(1, workers or min(4, os.cpu_count() or 1))
    if n_workers == 1:
        results = [_eval_preset_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_eval_preset_worker, tasks))
    results.sort(key=lambda item: item[0])

    rows = [item[1] for item in results]
    clean_tables = [item[3] for item in results]
    nc_tables = [t[~t["chromane"]] if not t.empty else t for t in clean_tables]
    th_tables = [t[t["hop_class"] == "Class_B_True_Hop"] if not t.empty else t for t in clean_tables]
    attach_pooled_pareto_metrics(rows, clean_tables, prefix="pooled")
    attach_pooled_pareto_metrics(rows, nc_tables, prefix="nc_pooled")
    attach_pooled_pareto_metrics(rows, th_tables, prefix="th_pooled")
    flagship_leads = next((item[2] for item in results if item[1]["group"] == "flagship"), pd.DataFrame())
    flagship_clean = next((item[3] for item in results if item[1]["group"] == "flagship"), pd.DataFrame())
    flagship_th_centroids = pd.DataFrame()
    if not flagship_clean.empty:
        th_sub = flagship_clean[flagship_clean["hop_class"] == "Class_B_True_Hop"].sort_values(
            by=["ROCS", "QED", "SA_raw", "Canonical"], ascending=[False, False, True, True]
        ).reset_index(drop=True)
        if not th_sub.empty:
            th_fps = [_helpers.morgan_fp(Chem.MolFromSmiles(c)) for c in th_sub["Canonical"]]
            th_idx = sphere_exclusion_clusters(th_fps, sim_threshold=0.40)
            flagship_th_centroids = th_sub.iloc[th_idx].copy().reset_index(drop=True)
            flagship_th_centroids.insert(0, "rank", np.arange(1, len(flagship_th_centroids) + 1))

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "tier1_scorecard.tsv"
    df.to_csv(tsv_path, sep="\t", index=False)

    cols = [
        "arm",
        "unique_ratio",
        "desired_ratio",
        "naive_uniq_x_des",
        "sediv_1k",
        "f50",
        "sse_10",
        "top_fused_core_pct",
        "pains_ab_pct",
        "brenk_pct",
        "ortho_dioxy_pct",
        "floppy_chain_gt3_pct",
        *(["silly_walks_pct"] if use_silly is not None else []),
        "clean_series_no_floppy",
        "clean_hits",
        "clean_hit_series",
        "true_hop_hits",
        "true_hop_series",
        "hv_3d_clean",
        "hv_3d_clean_non_chromane",
        "hv_3d_true_hop",
        "pooled_rank1_hits",
        "pooled_mean_rank",
        "nc_pooled_rank1_hits",
        "nc_pooled_mean_rank",
    ]
    silly_desc = _silly_ref_description(use_silly) if use_silly is not None else ""
    gate_desc = (
        "`Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` "
        "∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` (strict RDKit rotatable-bond tree diameter)"
        + (f" ∧ `silly_walks ≤ 10% ({silly_desc})`." if use_silly is not None else ".")
        + "\nClass B **True Topological Hops** (`true_hop_*`) additionally require `¬(chromane|tetralin|dihydrobenzofuran|benzodioxane)` ∧ `MACCS(EGCG) < 0.50` ∧ `GenMurk(EGCG) < 0.55`."
    )
    md_lines = [
        "# Tier-1 DrugEx Model Evaluation Scorecard (Upgraded with 3D HV, Pooled Pareto, Floppy & True-Hop Gates)",
        "",
        "Gate definition for **Clean Hit** & **`#Clean Series`** (`ECFP4 Tanimoto < 0.4` sphere-exclusion centroids):",
        gate_desc,
        "",
        _df_to_markdown(df[cols]),
        "",
    ]
    if not flagship_leads.empty:
        md_lines.extend(
            [
                "## Top-10 Distinct Clean-Series Representatives — Flagship `20261111_0443_p_m1e10r4c20q1`",
                "",
                _df_to_markdown(flagship_leads.head(10)),
                "",
            ]
        )
    if not flagship_th_centroids.empty:
        th_cols = ["rank", "Canonical", "ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG", "consec_rotb"]
        th_show = flagship_th_centroids[th_cols].head(15).copy()
        for c in ("ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG"):
            th_show[c] = th_show[c].round(4)
        md_lines.extend(
            [
                "## Top-15 Class B True Topological Hop Series — Flagship `20261111_0443_p_m1e10r4c20q1`",
                "",
                _df_to_markdown(th_show),
                "",
            ]
        )
    atomic_write_text(out_dir / "tier1_scorecard.md", "\n".join(md_lines))
    _plot_scorecard(df, out_dir / "tier1_scorecard.png")
    return df, flagship_leads


def _config_signature(cfg_obj: Config) -> str:
    """Human-readable canonical configuration signature excluding execution plumbing."""
    m_tok = "MMFF94s" if cfg_obj.minimize else "ETKDG"
    q_tok = "+QED" if cfg_obj.include_qed else "noQED"
    return (
        f"{cfg_obj.scheme} {cfg_obj.color_ff} {m_tok} K{cfg_obj.reference_conformers} "
        f"C{cfg_obj.max_conformers} w{cfg_obj.alignment_shape_weight:g} ε{cfg_obj.epsilon:g} {q_tok}"
    )


def _batch_prefix(run_id: str) -> str:
    parts = run_id.split("_", 2)
    if len(parts) < 3:
        return "other"
    tail = parts[2]
    return tail.split("_", 1)[0]


def recommended_followup_specs() -> tuple[tuple[str, str, tuple[int, ...], tuple[str, ...]], ...]:
    """Return validated multi-seed finalist & ``PRTD`` comparator specs for ``_david.code.metacentrum.submit``.

    Each entry is ``(description, job_name_prefix, seeds, config_deltas_without_seed)``.
    """
    return (
        (
            "Top K=4 finalist (PRCD fdef MMFF94s K4 C10 ε=0.10 +QED, 717 series, HV 0.6057)",
            "p_m1e10r4c10q1",
            (43, 44, 45, 46),
            (
                "scheme=PRCD",
                "color_ff=fdef",
                "minimize=True",
                "reference_conformers=4",
                "max_conformers=10",
                "epsilon=0.1",
                "include_qed=True",
            ),
        ),
        (
            "Flagship K=4 finalist (PRCD fdef MMFF94s K4 C20 ε=0.10 +QED, 672 series, 2,199 hits, HV 0.6054)",
            "p_m1e10r4c20q1",
            (43, 44, 45, 46),
            (
                "scheme=PRCD",
                "color_ff=fdef",
                "minimize=True",
                "reference_conformers=4",
                "max_conformers=20",
                "epsilon=0.1",
                "include_qed=True",
            ),
        ),
        (
            "Top K=1 finalist (PRCD fdef MMFF94s K1 C10 ε=0.10 +QED, 750 series, HV 0.5267)",
            "p_m1e10r1c10q1",
            (43, 44, 45, 46),
            (
                "scheme=PRCD",
                "color_ff=fdef",
                "minimize=True",
                "reference_conformers=1",
                "max_conformers=10",
                "epsilon=0.1",
                "include_qed=True",
            ),
        ),
        (
            "PRTD K=4 comparator (fdef MMFF94s K4 C20 ε=0.10 +QED)",
            "t_m1e10r4c20q1",
            (42, 43, 44),
            (
                "scheme=PRTD",
                "color_ff=fdef",
                "minimize=True",
                "reference_conformers=4",
                "max_conformers=20",
                "epsilon=0.1",
                "include_qed=True",
            ),
        ),
        (
            "PRTD K=1 comparator (fdef MMFF94s K1 C10 ε=0.10 +QED)",
            "t_m1e10r1c10q1",
            (42, 43, 44),
            (
                "scheme=PRTD",
                "color_ff=fdef",
                "minimize=True",
                "reference_conformers=1",
                "max_conformers=10",
                "epsilon=0.1",
                "include_qed=True",
            ),
        ),
    )


def _format_followup_bash() -> list[str]:
    """Render ready-to-submit MetaCentrum commands using valid positional ``NAME=VALUE`` overrides."""
    lines = ["```bash", "PY=$HOME/.local/share/venvs/global/bin/python"]
    for idx, (desc, prefix, seeds, deltas) in enumerate(recommended_followup_specs(), start=1):
        seed_list = " ".join(str(s) for s in seeds)
        delta_str = " ".join(deltas)
        lines.extend(
            [
                f"# {idx}) {desc} (seeds {seeds[0]}..{seeds[-1]}):",
                f"for s in {seed_list}; do",
                f'  $PY -m _david.code.metacentrum.submit submit --name "{prefix}_s${{s}}" {delta_str} seed=${{s}}',
                "done",
            ]
        )
    lines.append("```")
    return lines


def run_preset_all(
    output_root: Path,
    out_dir: Path,
    *,
    since: str = SINCE,
    workers: int | None = None,
    include_pains_c: bool = False,
    silly_ref_path: Path | None = DEFAULT_SILLY_REF_PATH,
) -> pd.DataFrame:
    """Evaluate all complete non-pilot RL runs since ``since``, with pooled Pareto & bootstrap CIs."""
    use_silly = silly_ref_path if (silly_ref_path is not None and silly_ref_path.is_file()) else None
    tasks: list[tuple[int, str, str, str, str, Path, bool, Path | None]] = []
    run_configs: list[Config] = []

    for run_dir in _helpers.iter_run_dirs(output_root):
        rdate = _helpers.run_date(run_dir.name)
        if not rdate or rdate < since:
            continue
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("state") != "complete":
            continue
        stop_path = run_dir / "final_desired_ratio_at_stop.tsv"
        if not stop_path.is_file():
            continue
        raw_cfg = (
            json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            if (run_dir / "config.json").is_file()
            else manifest.get("config", {})
        )
        if int(raw_cfg.get("n_final") or 0) <= PILOT_MAX_N:
            continue
        cfg_obj = Config.from_dict(raw_cfg)
        sig = _config_signature(cfg_obj)
        group = "qed_clean" if cfg_obj.include_qed else "no_qed"
        idx = len(tasks)
        tasks.append((idx, sig, run_dir.name, "final_desired_ratio_at_stop.tsv", group, run_dir, include_pains_c, use_silly))
        run_configs.append(cfg_obj)

    n_workers = max(1, workers or min(4, os.cpu_count() or 1))
    if n_workers == 1:
        results = [_eval_preset_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_eval_preset_worker, tasks, chunksize=4))
    results.sort(key=lambda item: item[0])

    rows: list[dict[str, Any]] = []
    clean_tables: list[pd.DataFrame] = []
    for (_, summary, _, clean_tbl), cfg_obj in zip(results, run_configs, strict=True):
        summary["config_sig"] = _config_signature(cfg_obj)
        summary["batch"] = _batch_prefix(str(summary["run_id"]))
        summary["scheme"] = cfg_obj.scheme
        summary["color_ff"] = cfg_obj.color_ff
        summary["include_qed"] = cfg_obj.include_qed
        summary["epsilon"] = cfg_obj.epsilon
        summary["minimize"] = cfg_obj.minimize
        summary["reference_conformers"] = cfg_obj.reference_conformers
        summary["max_conformers"] = cfg_obj.max_conformers
        summary["alignment_shape_weight"] = cfg_obj.alignment_shape_weight
        summary["n_eval"] = cfg_obj.n_eval
        summary["seed"] = cfg_obj.seed
        rows.append(summary)
        clean_tables.append(clean_tbl)

    # Global pooled Pareto front across all arms + strictly comparable within-regime Pareto front
    # (same color_ff, minimize, and alignment_shape_weight so ROCS scores live on one identical scale),
    # computed on all clean hits, non-chromane clean hops, and strict Class B true topological hops.
    nc_tables = [t[~t["chromane"]] if not t.empty else t for t in clean_tables]
    th_tables = [t[t["hop_class"] == "Class_B_True_Hop"] if not t.empty else t for t in clean_tables]
    attach_pooled_pareto_metrics(rows, clean_tables, prefix="pooled")
    attach_pooled_pareto_metrics(rows, nc_tables, prefix="nc_pooled")
    attach_pooled_pareto_metrics(rows, th_tables, prefix="th_pooled")
    regime_buckets: dict[tuple[str, bool, float], list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        regime_key = (str(r["color_ff"]), bool(r["minimize"]), float(r["alignment_shape_weight"]))
        regime_buckets[regime_key].append(idx)
    for bucket_idxs in regime_buckets.values():
        sub_rows = [rows[i] for i in bucket_idxs]
        sub_tbls = [clean_tables[i] for i in bucket_idxs]
        sub_nc_tbls = [nc_tables[i] for i in bucket_idxs]
        sub_th_tbls = [th_tables[i] for i in bucket_idxs]
        attach_pooled_pareto_metrics(sub_rows, sub_tbls, prefix="regime")
        attach_pooled_pareto_metrics(sub_rows, sub_nc_tbls, prefix="nc_regime")
        attach_pooled_pareto_metrics(sub_rows, sub_th_tbls, prefix="th_regime")

    df = pd.DataFrame(rows)
    df_sorted = df.sort_values(
        by=["clean_hit_series", "hv_3d_clean", "pooled_rank1_hits"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(out_dir / "all_runs_scorecard.tsv", sep="\t", index=False)

    # 1. Replicate variance across exact duplicate Config pairs on disk
    cfg_key_cols = [
        "scheme",
        "color_ff",
        "include_qed",
        "epsilon",
        "minimize",
        "reference_conformers",
        "max_conformers",
        "alignment_shape_weight",
    ]
    rep_rows: list[dict[str, Any]] = []
    for _, grp in df.groupby(cfg_key_cols, dropna=False):
        if len(grp) > 1:
            rep_rows.append(
                {
                    "config_sig": str(grp["config_sig"].iloc[0]),
                    "n_runs": len(grp),
                    "n_evals": ",".join(str(int(v)) for v in grp["n_eval"].tolist()),
                    "seeds": ",".join(str(int(v)) for v in grp["seed"].tolist()),
                    "run_ids": ",".join(grp["run_id"].tolist()),
                    "series_mean": round(float(grp["clean_hit_series"].mean()), 1),
                    "series_sd": round(float(grp["clean_hit_series"].std(ddof=1)), 1),
                    "series_range": int(grp["clean_hit_series"].max() - grp["clean_hit_series"].min()),
                    "hv_clean_mean": round(float(grp["hv_3d_clean"].mean()), 4),
                    "hv_clean_sd": round(float(grp["hv_3d_clean"].std(ddof=1)), 4),
                }
            )
    rep_df = pd.DataFrame(rep_rows).sort_values("series_mean", ascending=False).reset_index(drop=True) if rep_rows else pd.DataFrame()
    if not rep_df.empty:
        rep_df.to_csv(out_dir / "replicate_variance.tsv", sep="\t", index=False)

    # 2. Top-8 distinct configurations for 10,000-replicate bootstrap CIs & pairwise win matrix
    run_id_to_pos = {str(r["run_id"]): idx for idx, r in enumerate(rows)}
    seen_sigs: set[str] = set()
    finalist_positions: list[int] = []
    finalist_labels: list[str] = []
    for _, r in df_sorted.iterrows():
        sig = str(r["config_sig"])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        pos = run_id_to_pos[str(r["run_id"])]
        finalist_positions.append(pos)
        finalist_labels.append(f"{sig} [{r['run_id'].split('_', 2)[-1]}]")
        if len(finalist_positions) >= 8:
            break

    boot_ci_df, boot_win_df = bootstrap_finalist_wins(
        finalist_labels,
        [int(rows[p]["n_total"]) for p in finalist_positions],
        [clean_tables[p] for p in finalist_positions],
        n_boot=10_000,
        seed=42,
    )
    boot_ci_df.insert(1, "obs_clean_series", [int(rows[p]["clean_hit_series"]) for p in finalist_positions])
    boot_ci_df.insert(2, "obs_hv_3d_clean", [float(rows[p]["hv_3d_clean"]) for p in finalist_positions])
    boot_ci_df.insert(3, "regime_r1_share_pct", [float(rows[p]["regime_rank1_share_pct"]) for p in finalist_positions])
    boot_ci_df.to_csv(out_dir / "finalist_bootstrap_cis.tsv", sep="\t", index=False)
    boot_win_df.to_csv(out_dir / "finalist_bootstrap_wins.tsv", sep="\t", index=False)

    # 3. Factorial summary tables (scheme x color_ff x include_qed AND batch campaign breakdown)
    fact_rows: list[dict[str, Any]] = []
    for (sch, cff, qed_flag), grp in df.groupby(["scheme", "color_ff", "include_qed"]):
        fact_rows.append(
            {
                "scheme": sch,
                "color_ff": cff,
                "include_qed": bool(qed_flag),
                "n_runs": len(grp),
                "med_naive_uxd": round(float(grp["naive_uniq_x_des"].median()), 3),
                "med_clean_series": round(float(grp["clean_hit_series"].median()), 1),
                "max_clean_series": int(grp["clean_hit_series"].max()),
                "med_true_hop_series": round(float(grp["true_hop_series"].median()), 1),
                "max_true_hop_series": int(grp["true_hop_series"].max()),
                "med_hv_3d_clean": round(float(grp["hv_3d_clean"].median()), 4),
                "max_hv_3d_clean": round(float(grp["hv_3d_clean"].max()), 4),
                "sum_pooled_rank1": int(grp["pooled_rank1_hits"].sum()),
                "med_floppy_gt3_pct": round(float(grp["floppy_chain_gt3_pct"].median()), 1),
                "med_ortho_dioxy_pct": round(float(grp["ortho_dioxy_pct"].median()), 1),
            }
        )
    fact_df = pd.DataFrame(fact_rows).sort_values(
        by=["max_clean_series", "max_hv_3d_clean"], ascending=[False, False]
    )

    batch_rows: list[dict[str, Any]] = []
    for (batch_name, sch), grp in df.groupby(["batch", "scheme"]):
        batch_rows.append(
            {
                "batch": batch_name,
                "scheme": sch,
                "n_runs": len(grp),
                "color_ffs": ",".join(sorted(grp["color_ff"].unique())),
                "med_naive_uxd": round(float(grp["naive_uniq_x_des"].median()), 3),
                "med_clean_series": round(float(grp["clean_hit_series"].median()), 1),
                "max_clean_series": int(grp["clean_hit_series"].max()),
                "med_true_hop_series": round(float(grp["true_hop_series"].median()), 1),
                "max_true_hop_series": int(grp["true_hop_series"].max()),
                "med_hv_3d_clean": round(float(grp["hv_3d_clean"].median()), 4),
                "max_hv_3d_clean": round(float(grp["hv_3d_clean"].max()), 4),
                "med_floppy_gt3_pct": round(float(grp["floppy_chain_gt3_pct"].median()), 1),
                "med_silly_pct": (
                    round(float(grp["silly_walks_pct"].dropna().median()), 1)
                    if use_silly is not None and grp["silly_walks_pct"].notna().any()
                    else None
                ),
            }
        )
    batch_df = pd.DataFrame(batch_rows).sort_values(
        by=["max_clean_series", "max_hv_3d_clean"], ascending=[False, False]
    )

    top15_cols = [
        "run_id",
        "config_sig",
        "unique_ratio",
        "desired_ratio",
        "naive_uniq_x_des",
        "clean_series_no_floppy",
        "clean_hit_series",
        "true_hop_series",
        "clean_hits",
        "hv_3d_clean",
        "hv_3d_clean_non_chromane",
        "hv_3d_true_hop",
        "pooled_rank1_hits",
        "regime_rank1_share_pct",
        "pooled_mean_rank",
        "regime_mean_rank",
        "sse_10",
        "top_fused_core_pct",
        "floppy_chain_gt3_pct",
        *(["silly_walks_pct"] if use_silly is not None else []),
    ]
    silly_desc = _silly_ref_description(use_silly) if use_silly is not None else ""
    md = [
        f"# Full-Campaign DrugEx RL Scorecard (`n = {len(df)}` Complete Non-Pilot Runs)",
        "",
        "Strict **Clean Hit** & **`#Clean Series`** (`ECFP4 < 0.4` sphere exclusion) gate:",
        "`Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` (strict RDKit rotatable-bond tree diameter)"
        + (f" ∧ `silly_walks ≤ 10% ({silly_desc})`." if use_silly is not None else "."),
        "",
        "> **Cross-regime & chromane caveats:** Global `pooled_rank1_hits` / `pooled_mean_rank` pool all runs on their in-run ROCS scale (exact uncensored 3D NDS), whereas `regime_*` pools strictly within identical `(color_ff, minimize, alignment_shape_weight)` regimes. `hv_3d_clean_non_chromane` and `nc_*` columns isolate genuine non-chromane hops from collapsed chromane copies.",
        "",
        "## 1. Factorial Breakdown: `scheme × color_ff × include_qed`",
        "",
        _df_to_markdown(fact_df),
        "",
        "## 1b. Campaign / Batch Breakdown (`PRCD` `p/c/dp` vs. `WS` `dw/wcm/wcw/wso/wsu/w`)",
        "",
        _df_to_markdown(batch_df),
        "",
        "## 2. Top-15 Runs Ranked by Strict `#Clean Series` & Constrained 3D Hypervolume (`HV₃D`)",
        "",
        _df_to_markdown(df_sorted[top15_cols].head(15)),
        "",
        "## 3. Top-8 Distinct Configurations — `10,000`-Replicate Bootstrap 95% CIs & Mean Win Rate",
        "",
        "Note: Multinomial resampling of `N = 5,000` draws with replacement shrinks singleton series counts by `(1 - e^-1) ≈ 0.632` relative to `obs_clean_series` (expected finite-sample bootstrap behavior; pairwise win rates compare all finalists at identical `N`).",
        "",
        _df_to_markdown(boot_ci_df),
        "",
    ]
    if not rep_df.empty:
        md.extend(
            [
                f"## 4. Measured Cross-Run Replicate Variance (`{len(rep_df)}` Exact Duplicate Config Groups)",
                "",
                _df_to_markdown(rep_df.head(12)),
                "",
            ]
        )
    md.extend(
        [
            "## 5. Ready-to-Submit Multi-Seed (`seed = 43..46`) & `PRTD` Verification Commands (Not Submitted — Awaiting Approval)",
            "",
            "Note: `0` `PRTD` runs exist in `_david/output/` yet, and all `265` completed runs used `seed = 42`.",
            "To complete `5`-seed verification on the Top-3 finalists (`K4 C10`, `K4 C20`, `K1 C10`) plus the missing `PRTD` comparators (`K=4` & `K=1`):",
            "",
            *_format_followup_bash(),
            "",
        ]
    )
    atomic_write_text(out_dir / "all_runs_summary.md", "\n".join(md))
    _plot_all_runs_overview(df_sorted, boot_ci_df, out_dir / "all_runs_overview.png")
    return df_sorted


# ---------------------------------------------------------------------------
# Clean Two-Stage Post-Processing: Stage-1 Pareto-Ordered #Circles & Handoff
# ---------------------------------------------------------------------------


def select_stage1_series(
    clean_df: pd.DataFrame,
    *,
    cluster_sim: float = 0.40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run clean Stage-1 selection on Gate-0 clean hits: Pareto NDS -> #Circles with full cluster retention.

    Within each ``hop_class`` (``Class_B_True_Hop`` and ``Class_A_Bioisostere``):
    1. Deduplicates by ``Canonical`` (keeping highest ``ROCS`` and merging ``source_runs``).
    2. Computes exact uncensored 3D NDS ``pareto_rank`` on ``(rocs_norm, sa_norm, qed_norm)``.
    3. Sorts by ``(pareto_rank ASC, ROCS DESC, QED DESC, SA_raw ASC, Canonical ASC)``.
    4. Runs greedy ``#Circles`` (``ECFP4 < cluster_sim``) in Pareto-first order so Pareto Rank 1–2
       hits automatically become series centroids, and assigns *every* hit to its nearest centroid
       (``cluster_id``, ``is_centroid``, ``cluster_size``, ``cluster_member_rank``) so Stage-2
       triage (``AiZynthFinder`` / ``molbloom`` / ``Badapple 2.0``) can test backup analogs inside
       a cluster if a centroid fails synthesis or promiscuity checks.
    """
    if clean_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = clean_df.copy()
    if "source_run" not in work.columns:
        work["source_run"] = work["arm"] if "arm" in work.columns else "single_run"
    if "hop_class" not in work.columns:
        work["hop_class"] = "Class_B_True_Hop"

    # Merge duplicate canonicals across pooled runs: preserve best ROCS row + all source runs.
    source_map = (
        work.groupby("Canonical", sort=False)["source_run"]
        .apply(lambda s: ";".join(sorted({str(v) for v in s if str(v)})))
        .to_dict()
    )
    run_count_map = (
        work.groupby("Canonical", sort=False)["source_run"].nunique().to_dict()
    )
    work = (
        work.sort_values(by=["ROCS", "QED", "SA_raw", "Canonical"], ascending=[False, False, True, True])
        .drop_duplicates(subset=["Canonical"], keep="first")
        .copy()
    )
    work["source_runs"] = work["Canonical"].map(source_map)
    work["n_source_runs"] = work["Canonical"].map(run_count_map).astype(int)

    centroid_parts: list[pd.DataFrame] = []
    clustered_parts: list[pd.DataFrame] = []
    class_order = ("Class_B_True_Hop", "Class_A_Bioisostere")
    extra_classes = tuple(c for c in work["hop_class"].unique() if c not in class_order)

    for hop_cls in (*class_order, *extra_classes):
        sub = work[work["hop_class"] == hop_cls].copy().reset_index(drop=True)
        if sub.empty:
            continue
        pts = sub[["rocs_norm", "sa_norm", "qed_norm"]].to_numpy(dtype=float)
        sub["pareto_rank"] = fast_pareto_ranks_3d(pts)
        sub = sub.sort_values(
            by=["pareto_rank", "ROCS", "QED", "SA_raw", "Canonical"],
            ascending=[True, False, False, True, True],
        ).reset_index(drop=True)

        fps = [
            _helpers.morgan_fp(m) if (m := Chem.MolFromSmiles(str(c))) is not None else None
            for c in sub["Canonical"]
        ]
        centroid_offsets = sphere_exclusion_clusters(fps, sim_threshold=cluster_sim)
        centroid_fps = [fps[i] for i in centroid_offsets]
        centroid_set = set(centroid_offsets)

        prefix = "B" if hop_cls == "Class_B_True_Hop" else ("A" if hop_cls == "Class_A_Bioisostere" else "C")
        cluster_ids: list[str] = []
        nearest_sim: list[float] = []
        is_centroid: list[bool] = []
        for idx, fp in enumerate(fps):
            if idx in centroid_set:
                c_pos = centroid_offsets.index(idx)
                cluster_ids.append(f"{prefix}{c_pos + 1:03d}")
                nearest_sim.append(1.0)
                is_centroid.append(True)
            elif fp is not None and centroid_fps:
                sims = DataStructs.BulkTanimotoSimilarity(fp, centroid_fps)
                best_j = int(np.argmax(sims))
                cluster_ids.append(f"{prefix}{best_j + 1:03d}")
                nearest_sim.append(round(float(sims[best_j]), 4))
                is_centroid.append(False)
            else:
                cluster_ids.append(f"{prefix}000")
                nearest_sim.append(0.0)
                is_centroid.append(False)

        sub["cluster_id"] = cluster_ids
        sub["is_centroid"] = is_centroid
        sub["sim_to_centroid"] = nearest_sim
        sizes = sub.groupby("cluster_id")["Canonical"].transform("count").astype(int)
        sub["cluster_size"] = sizes
        sub = sub.sort_values(
            by=["cluster_id", "is_centroid", "pareto_rank", "ROCS", "Canonical"],
            ascending=[True, False, True, False, True],
        ).reset_index(drop=True)
        sub["cluster_member_rank"] = sub.groupby("cluster_id").cumcount() + 1

        # Re-sort centroids in Pareto-first selection order.
        cents = (
            sub[sub["is_centroid"]]
            .sort_values(
                by=["pareto_rank", "ROCS", "QED", "SA_raw", "Canonical"],
                ascending=[True, False, False, True, True],
            )
            .reset_index(drop=True)
        )
        cents.insert(0, "class_rank", np.arange(1, len(cents) + 1))
        cents["compound_id"] = [f"{prefix}{r:03d}" for r in cents["class_rank"]]
        centroid_parts.append(cents)
        clustered_parts.append(sub)

    centroids_df = pd.concat(centroid_parts, ignore_index=True) if centroid_parts else pd.DataFrame()
    clustered_df = pd.concat(clustered_parts, ignore_index=True) if clustered_parts else pd.DataFrame()
    return centroids_df, clustered_df


def _egcg_reference_row() -> dict[str, Any]:
    """Reference EGCG row prepended to Stage-1 visual gallery and browser tables."""
    mol = Chem.MolFromSmiles(EGCG)
    qed_val = round(float(QED.qed(mol)), 4) if mol is not None else 0.2115
    sa_val = round(_clean_sa_raw(mol, None), 4) if mol is not None else 3.74
    rotb = max_consecutive_rotatable_bonds(mol) if mol is not None else 4
    return {
        "compound_id": "REF_EGCG",
        "class_rank": 0,
        "hop_class": "Reference_EGCG",
        "Canonical": EGCG,
        "ROCS": 2.0,
        "QED": qed_val,
        "SA_raw": sa_val,
        "ECFP4_EGCG": 1.0,
        "MACCS_EGCG": 1.0,
        "GenMurk_EGCG": 1.0,
        "pareto_rank": 0,
        "cluster_id": "REF",
        "cluster_size": 1,
        "consec_rotb": rotb,
        "n_source_runs": 0,
        "source_runs": "Reference_Ligand",
        "legend_label": f"ROCS=2.00 | QED={qed_val:.2f} | SA={sa_val:.2f} | REF",
    }


def _add_gallery_legend(df: pd.DataFrame) -> pd.DataFrame:
    """Attach compact, non-clipping 2-line legend strings for ACS 1996 2D PNG grids."""
    out = df.copy()
    if out.empty:
        out["legend_label"] = pd.Series(dtype=str)
        return out
    out["legend_label"] = [
        (
            f"R={float(r.ROCS):.2f} Q={float(r.QED):.2f} SA={float(r.SA_raw):.2f} "
            f"P{int(r.pareto_rank)} | M={float(r.MACCS_EGCG):.2f} G={float(r.GenMurk_EGCG):.2f}"
        )
        for r in out.itertuples(index=False)
    ]
    return out


def run_preset_stage1(
    output_root: Path,
    out_dir: Path,
    *,
    since: str = SINCE,
    workers: int | None = None,
    silly_ref_path: Path | None = DEFAULT_SILLY_REF_PATH,
    cluster_sim: float = 0.40,
) -> dict[str, Path]:
    """Execute Stage-1 clean topology-aware selection & export Stage-2 handoff tables + gallery CSVs.

    Exports:
      1. Flagship single-run Stage-1 centroids & full cluster buckets (``20261111_0443_p_m1e10r4c20q1``).
      2. Matched-regime ``K=4 MMFF94s fdef ε=0.10 +QED`` pooled handoff (automatically discovering
         all complete ``PRCD``/``PRTD`` runs on that exact ROCS scale, including future multi-seed runs).
      3. Gallery input CSVs (``REF_EGCG`` + top Class B True Hops / Class A Bioisosteres) and
         ``stage1_summary.md`` ready for ``draw_molecules.py``, ``interactive_grid_viewer.py``,
         and deferred Stage-2 (``AiZynthFinder`` + ``molbloom`` + ``Badapple 2.0``).
    """
    use_silly = silly_ref_path if (silly_ref_path is not None and silly_ref_path.is_file()) else None
    runs_by_name = {p.name: p for p in _helpers.iter_run_dirs(output_root)}

    # Discover all complete matched-regime K=4 MMFF94s fdef ε=0.10 +QED runs (PRCD & PRTD).
    matched_dirs: list[tuple[str, Path, dict[str, Any]]] = []
    for run_dir in _helpers.iter_run_dirs(output_root):
        rdate = _helpers.run_date(run_dir.name)
        if not rdate or rdate < since:
            continue
        manifest_path = run_dir / "manifest.json"
        stop_path = run_dir / "final_desired_ratio_at_stop.tsv"
        if not (manifest_path.is_file() and stop_path.is_file()):
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("state") != "complete":
            continue
        raw_cfg = (
            json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            if (run_dir / "config.json").is_file()
            else manifest.get("config", {})
        )
        if int(raw_cfg.get("n_final") or 0) <= PILOT_MAX_N:
            continue
        cfg_obj = Config.from_dict(raw_cfg)
        if (
            cfg_obj.scheme in ("PRCD", "PRTD")
            and cfg_obj.color_ff == "fdef"
            and cfg_obj.minimize is True
            and cfg_obj.reference_conformers == 4
            and math.isclose(cfg_obj.epsilon, 0.1, abs_tol=1e-6)
            and cfg_obj.include_qed is True
            and math.isclose(cfg_obj.alignment_shape_weight, 0.5, abs_tol=1e-6)
        ):
            matched_dirs.append((run_dir.name, run_dir, raw_cfg))
    matched_dirs.sort(key=lambda item: item[0])

    # Evaluate all matched runs (including Flagship) in parallel via _eval_preset_worker.
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    flagship_id = "20261111_0443_p_m1e10r4c20q1"
    flagship_dir = runs_by_name.get(flagship_id)
    if flagship_dir is None:
        raise FileNotFoundError(f"Flagship run directory not found: {flagship_id}")
    if all(rid != flagship_id for rid, _, _ in matched_dirs):
        f_cfg = json.loads((flagship_dir / "config.json").read_text(encoding="utf-8"))
        matched_dirs.insert(0, (flagship_id, flagship_dir, f_cfg))

    tasks: list[tuple[int, str, str, str, str, Path, bool, Path | None]] = [
        (idx, rid, rid, "final_desired_ratio_at_stop.tsv", "qed_clean", rdir, False, use_silly)
        for idx, (rid, rdir, _) in enumerate(matched_dirs)
    ]
    n_workers = max(1, min(len(tasks), workers or min(4, os.cpu_count() or 1)))
    if n_workers == 1:
        eval_results = [_eval_preset_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            eval_results = list(pool.map(_eval_preset_worker, tasks))
    eval_results.sort(key=lambda item: item[0])

    pool_tables: list[pd.DataFrame] = []
    flagship_clean = pd.DataFrame()
    for _, summ, _, clean_tbl in eval_results:
        rid = str(summ["run_id"])
        clean_tbl = clean_tbl.copy()
        clean_tbl["source_run"] = rid
        pool_tables.append(clean_tbl)
        if rid == flagship_id:
            flagship_clean = clean_tbl

    # 1. Flagship single-run Stage-1 export
    fl_cents, fl_clustered = select_stage1_series(flagship_clean, cluster_sim=cluster_sim)
    fl_cents_path = out_dir / "flagship_stage1_centroids.csv"
    fl_clust_path = out_dir / "flagship_stage1_all_clustered.tsv"
    fl_cents.to_csv(fl_cents_path, index=False)
    fl_clustered.to_csv(fl_clust_path, sep="\t", index=False)
    exported["flagship_centroids"] = fl_cents_path
    exported["flagship_clustered"] = fl_clust_path

    # 2. Matched-regime K=4 MMFF94s pooled Stage-1 handoff
    pooled_clean = pd.concat(pool_tables, ignore_index=True) if pool_tables else flagship_clean
    k4_cents, k4_clustered = select_stage1_series(pooled_clean, cluster_sim=cluster_sim)
    k4_cents_path = out_dir / "k4_mmff_stage1_centroids.tsv"
    k4_clust_path = out_dir / "k4_mmff_stage1_all_clustered.tsv"
    k4_cents.to_csv(k4_cents_path, sep="\t", index=False)
    k4_clustered.to_csv(k4_clust_path, sep="\t", index=False)
    exported["k4_centroids"] = k4_cents_path
    exported["k4_clustered"] = k4_clust_path

    # 3. Gallery & interactive viewer CSVs (with REF_EGCG prepended for visual contrast)
    ref_df = pd.DataFrame([_egcg_reference_row()])
    view_cols = [
        "compound_id",
        "class_rank",
        "hop_class",
        "Canonical",
        "ROCS",
        "QED",
        "SA_raw",
        "ECFP4_EGCG",
        "MACCS_EGCG",
        "GenMurk_EGCG",
        "pareto_rank",
        "cluster_id",
        "cluster_size",
        "consec_rotb",
        "n_source_runs",
        "source_runs",
        "legend_label",
    ]
    k4_b = _add_gallery_legend(k4_cents[k4_cents["hop_class"] == "Class_B_True_Hop"])
    k4_a = _add_gallery_legend(k4_cents[k4_cents["hop_class"] == "Class_A_Bioisostere"])

    b_gallery = pd.concat([ref_df, k4_b.head(24)], ignore_index=True)[view_cols]
    a_gallery = pd.concat([ref_df, k4_a.head(11)], ignore_index=True)[view_cols]
    viewer_df = pd.concat([ref_df, k4_b.head(120), k4_a.head(29)], ignore_index=True)[view_cols]
    for df_fmt in (b_gallery, a_gallery, viewer_df):
        for col in ("ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG"):
            df_fmt[col] = pd.to_numeric(df_fmt[col], errors="coerce").round(4)

    b_gal_path = out_dir / "k4_class_b_gallery_input.csv"
    a_gal_path = out_dir / "k4_class_a_gallery_input.csv"
    viewer_path = out_dir / "k4_mmff_stage1_viewer_input.csv"
    b_gallery.to_csv(b_gal_path, index=False)
    a_gallery.to_csv(a_gal_path, index=False)
    viewer_df.to_csv(viewer_path, index=False)
    exported["class_b_gallery_csv"] = b_gal_path
    exported["class_a_gallery_csv"] = a_gal_path
    exported["viewer_csv"] = viewer_path

    # 4. Crisp Stage-1 funnel & Stage-2 handoff summary Markdown
    fl_b_n = int((fl_clustered["hop_class"] == "Class_B_True_Hop").sum()) if not fl_clustered.empty else 0
    fl_b_s = int((fl_cents["hop_class"] == "Class_B_True_Hop").sum()) if not fl_cents.empty else 0
    fl_a_n = int((fl_clustered["hop_class"] == "Class_A_Bioisostere").sum()) if not fl_clustered.empty else 0
    fl_a_s = int((fl_cents["hop_class"] == "Class_A_Bioisostere").sum()) if not fl_cents.empty else 0

    k4_b_n = int((k4_clustered["hop_class"] == "Class_B_True_Hop").sum()) if not k4_clustered.empty else 0
    k4_b_s = int((k4_cents["hop_class"] == "Class_B_True_Hop").sum()) if not k4_cents.empty else 0
    k4_b_r12 = int(((k4_cents["hop_class"] == "Class_B_True_Hop") & (k4_cents["pareto_rank"] <= 2)).sum()) if not k4_cents.empty else 0
    k4_a_n = int((k4_clustered["hop_class"] == "Class_A_Bioisostere").sum()) if not k4_clustered.empty else 0
    k4_a_s = int((k4_cents["hop_class"] == "Class_A_Bioisostere").sum()) if not k4_cents.empty else 0
    k4_a_r12 = int(((k4_cents["hop_class"] == "Class_A_Bioisostere") & (k4_cents["pareto_rank"] <= 2)).sum()) if not k4_cents.empty else 0

    silly_desc = _silly_ref_description(use_silly) if use_silly is not None else "disabled"
    top_b_cols = [
        "compound_id",
        "pareto_rank",
        "ROCS",
        "QED",
        "SA_raw",
        "ECFP4_EGCG",
        "MACCS_EGCG",
        "GenMurk_EGCG",
        "cluster_size",
        "n_source_runs",
        "Canonical",
    ]
    top_b_tbl = k4_b[top_b_cols].head(24).copy()
    for col in ("ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG"):
        top_b_tbl[col] = top_b_tbl[col].round(4)

    summary_md = [
        "# Stage-1 Clean Post-Processing & Stage-2 Handoff Summary",
        "",
        "## Architecture (Clean Two-Stage Design)",
        "1. **Gate-0 Fast MedChem Pre-Filter (prevents dirty-center `#Circles` shadowing):**",
        f"   `Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30` ∧ `consec_rotb ≤ 3` ∧ `silly_walks ≤ 10% ({silly_desc})`.",
        "2. **Topology-Aware EGCG Separation:**",
        "   - **Class B (True Topological Hops):** `¬(chromane | tetralin | dihydrobenzofuran | benzodioxane)` ∧ `MACCS(EGCG) < 0.50` ∧ `GenMurk(EGCG) < 0.55`.",
        "   - **Class A (De-PAINSed EGCG Bioisosteres / Close-Graph Hops):** Clean hits retaining an EGCG-lineage bicyclic core or `MACCS ≥ 0.50` / `GenMurk ≥ 0.55`.",
        f"3. **Pareto-First `#Circles` (`ECFP4 < {cluster_sim:g}`) with Full Cluster Retention:**",
        "   Exact uncensored 3D NDS (`ROCS`, `SA`, `QED`) runs inside each class; centroids are picked greedily in `(pareto_rank ASC, ROCS DESC)` order, and all non-centroid cluster members are retained in `*_all_clustered.tsv` as Stage-2 backups.",
        "4. **Stage-2 Heavy Triage (Deferred — Ready to Plug In):**",
        "   Feed top `~50–100` Class B (and optional Class A) centroids from `k4_mmff_stage1_centroids.tsv` into `AiZynthFinder` + `molbloom` (ZINC20) + `Badapple 2.0`.",
        "",
        "## Funnel Counts",
        "",
        "| Pool | Included Runs | Deduplicated Clean Hits | Class B True Hops (Hits → `#Circles` Series) | Class B Pareto Rank 1–2 Series | Class A Bioisosteres (Hits → `#Circles` Series) | Class A Pareto Rank 1–2 Series |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| Flagship single run | `{flagship_id}` | {len(fl_clustered)} | {fl_b_n} → **{fl_b_s}** | {int(((fl_cents['hop_class'] == 'Class_B_True_Hop') & (fl_cents['pareto_rank'] <= 2)).sum()) if not fl_cents.empty else 0} | {fl_a_n} → **{fl_a_s}** | {int(((fl_cents['hop_class'] == 'Class_A_Bioisostere') & (fl_cents['pareto_rank'] <= 2)).sum()) if not fl_cents.empty else 0} |",
        f"| Matched `K=4 MMFF94s fdef ε=0.10 +QED` | {len(matched_dirs)} runs ({', '.join(f'`{r}`' for r, _, _ in matched_dirs)}) | {len(k4_clustered)} | {k4_b_n} → **{k4_b_s}** | **{k4_b_r12}** | {k4_a_n} → **{k4_a_s}** | **{k4_a_r12}** |",
        "",
        "## Top-24 Class B True Topological Hop Series (Pareto-First `#Circles`, Matched `K=4 MMFF94s` Pool)",
        "",
        _df_to_markdown(top_b_tbl),
        "",
    ]
    summary_path = out_dir / "stage1_summary.md"
    atomic_write_text(summary_path, "\n".join(summary_md))
    exported["summary_md"] = summary_path
    return exported


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Tier-1, Full-Campaign, or Stage-1 DrugEx Scorecard.")
    parser.add_argument(
        "--preset",
        choices=("flagship", "all", "stage1"),
        default="flagship",
        help="Evaluation preset: 'flagship' (15-arm), 'all' (265+ runs), or 'stage1' (clean Class A/B handoff).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "_david" / "output",
        help="Root directory holding DrugEx run directories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for outputs (defaults to svk_validation/scorecard or svk_validation/stage1_candidates).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel worker processes across arms.",
    )
    parser.add_argument(
        "--with-pains-c",
        action="store_true",
        help="Also scan the 409-filter PAINS_C tail (~2.5x slower).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    default_dir = (
        PROJECT_ROOT / "_david" / "output" / "svk_validation" / "stage1_candidates"
        if args.preset == "stage1"
        else PROJECT_ROOT / "_david" / "output" / "svk_validation" / "scorecard"
    )
    out_dir = args.out_dir if args.out_dir is not None else default_dir
    if args.preset == "all":
        df = run_preset_all(
            args.output_root,
            out_dir,
            workers=args.workers,
            include_pains_c=args.with_pains_c,
        )
        print(f"[ok] Evaluated {len(df)} complete runs -> {out_dir / 'all_runs_scorecard.tsv'}")
    elif args.preset == "stage1":
        paths = run_preset_stage1(args.output_root, out_dir, workers=args.workers)
        print(f"[ok] Exported Stage-1 Class A/B handoff -> {paths['summary_md']}")
    else:
        df, _ = run_preset_flagship(
            args.output_root,
            out_dir,
            workers=args.workers,
            include_pains_c=args.with_pains_c,
        )
        print(f"[ok] Evaluated {len(df)} arms -> {out_dir / 'tier1_scorecard.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
