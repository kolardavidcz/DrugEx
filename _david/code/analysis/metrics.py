"""Pure reusable cheminformatics diversity, MedChem, and 3D Pareto evaluation metrics.

Extracted from :mod:`_david.code.analysis.scorecard` so scorecard reporting, micro-studies,
and tests can import pure metrics without pulling in plotting or preset orchestration.
"""

from __future__ import annotations

import bisect
import json
import math
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, FilterCatalog, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse

from _david.code.analysis import _helpers
from _david.code.rl.config import PROJECT_ROOT

RDLogger.DisableLog("rdApp.*")

_SPARSE_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)

#: Calibrated unfolded ECFP4 Tanimoto threshold for #Circles (Papyrus p99=0.225, RL ROC AUC=0.960).
UNFOLDED_CIRCLES_SIM = 0.30
#: Calibrated unfolded Murcko ECFP4 Tanimoto threshold for #Scaffold-Circles (Brancale ROC AUC=0.843).
SCAFFOLD_CIRCLES_SIM = 0.40
#: Default number of seeded random permutations for order-invariant #Circles packing.
CIRCLES_N_SHUFFLES = 20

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
    # 6,6-benzofused aliphatic/partially-saturated C/N/O/S cores (aza-chromanes,
    # THQ, benzomorpholine/dihydrobenzoxazine, THQX, dihydroquinazolinone, chromanone);
    # excludes flat aromatic cores (naphthalene, quinoline, quinoxaline, coumarin, chromone).
    "chromane_bioisostere": Chem.MolFromSmarts(
        "c1ccc2c(c1)[#6,#7,#8,#16;R;!a][#6,#7,#8,#16;R;!a][#6,#7,#8,#16;R;!a][#6,#7,#8,#16;R;!a]2"
    ),
}

DEFAULT_SILLY_REF_PATH = (
    PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "papyrus_sillywalks_ref.json"
)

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
    "chromane_bioisostere",
)
_FLAG_BIT: dict[str, int] = {k: 1 << i for i, k in enumerate(_FLAG_KEYS)}

#: Compact per-worker cache (no Chem.Mol retained) keyed by (canonical, include_pains_c).
#: Entry: [fp, sparse_keys_tuple, fused_cores_frozenset, consec_rotb, scaf, flags_mask, qed_opt, sa_opt]
_MOL_INTRINSIC_CACHE: dict[tuple[str, bool], list[Any]] = {}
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


def murcko_sparse_keys(mol_or_smiles: Chem.Mol | str | None) -> tuple[str, set[int]]:
    """Return ``(murcko_smiles, unfolded_ecfp4_keys)`` for a molecule's Bemis-Murcko scaffold.

    Acyclic or unparseable inputs return ``("", set())``.
    """
    if mol_or_smiles is None:
        return "", set()
    mol = (
        mol_or_smiles
        if isinstance(mol_or_smiles, Chem.Mol)
        else Chem.MolFromSmiles(str(mol_or_smiles))
    )
    if mol is None:
        return "", set()
    try:
        bm_smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ""
    except Exception:
        return "", set()
    if not bm_smi:
        return "", set()
    bm_mol = Chem.MolFromSmiles(bm_smi)
    if bm_mol is None:
        return "", set()
    return bm_smi, sparse_morgan_keys(bm_mol)


def sparse_sphere_exclusion(
    key_sets: Sequence[set[int] | frozenset[int] | Sequence[int] | None],
    *,
    sim_threshold: float = UNFOLDED_CIRCLES_SIM,
    n_shuffles: int = CIRCLES_N_SHUFFLES,
    seed: int = 42,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Exact CSR-accelerated sphere-exclusion (#Circles) over unfolded Morgan key sets.

    Builds the exact binary Tanimoto adjacency graph via chunked ``scipy.sparse.csr_matrix``
    dot products (bit-for-bit identical to RDKit ``SparseBitVect`` Tanimoto comparisons) and
    evaluates both deterministic input-order packing and ``n_shuffles`` seeded random
    permutations to eliminate greedy order bias. ``None`` and empty key sets are skipped.
    """
    orig_idx: list[int] = []
    normalized: list[set[int]] = []
    for idx, ks in enumerate(key_sets):
        if not ks:
            continue
        kset = ks if isinstance(ks, set) else set(ks)
        if not kset:
            continue
        orig_idx.append(idx)
        normalized.append(kset)

    m = len(normalized)
    if m == 0:
        return {
            "mean": 0.0,
            "sd": 0.0,
            "min": 0,
            "max": 0,
            "deterministic_count": 0,
            "deterministic_indices": [],
            "n_items": 0,
        }

    key_to_col: dict[int, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    sizes = np.empty(m, dtype=np.int32)
    for row_i, kset in enumerate(normalized):
        sizes[row_i] = len(kset)
        for k in kset:
            col_j = key_to_col.get(k)
            if col_j is None:
                col_j = len(key_to_col)
                key_to_col[k] = col_j
            rows.append(row_i)
            cols.append(col_j)

    n_cols = len(key_to_col)
    data = np.ones(len(rows), dtype=np.int32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(m, n_cols), dtype=np.int32)
    mat_t = mat.T.tocsc()

    adj: list[list[int]] = [[] for _ in range(m)]
    step = max(1, int(chunk_size))
    for start in range(0, m, step):
        end = min(start + step, m)
        sub = (mat[start:end] @ mat_t).tocoo()
        if sub.nnz == 0:
            continue
        r_idx = sub.row + start
        c_idx = sub.col
        inter = sub.data
        denom = sizes[r_idx] + sizes[c_idx] - inter
        # Exact float64 division matches RDKit SparseBitVect::TanimotoSimilarity
        mask = (r_idx != c_idx) & (
            inter.astype(np.float64) / denom.astype(np.float64) >= sim_threshold
        )
        if np.any(mask):
            for u, v in zip(r_idx[mask].tolist(), c_idx[mask].tolist(), strict=True):
                adj[u].append(v)

    # Deterministic input-order greedy packing (matches sphere_exclusion_clusters order)
    blocked = bytearray(m)
    det_chosen: list[int] = []
    for u in range(m):
        if not blocked[u]:
            det_chosen.append(orig_idx[u])
            blocked[u] = 1
            for v in adj[u]:
                blocked[v] = 1

    if n_shuffles <= 0:
        cnt = len(det_chosen)
        return {
            "mean": float(cnt),
            "sd": 0.0,
            "min": cnt,
            "max": cnt,
            "deterministic_count": cnt,
            "deterministic_indices": det_chosen,
            "n_items": m,
        }

    rng = np.random.default_rng(seed)
    base = np.arange(m, dtype=np.int32)
    shuf_counts: list[int] = []
    for _ in range(n_shuffles):
        perm = rng.permutation(base)
        blocked = bytearray(m)
        cnt = 0
        for u in perm.tolist():
            if not blocked[u]:
                cnt += 1
                blocked[u] = 1
                for v in adj[u]:
                    blocked[v] = 1
        shuf_counts.append(cnt)

    return {
        "mean": round(float(np.mean(shuf_counts)), 2),
        "sd": round(float(np.std(shuf_counts, ddof=1)), 2) if len(shuf_counts) > 1 else 0.0,
        "min": int(min(shuf_counts)),
        "max": int(max(shuf_counts)),
        "deterministic_count": len(det_chosen),
        "deterministic_indices": det_chosen,
        "n_items": m,
    }


def scaffold_circles_unfolded(
    mols_or_canonicals: Sequence[Chem.Mol | str | None] = (),
    *,
    sim_threshold: float = SCAFFOLD_CIRCLES_SIM,
    n_shuffles: int = CIRCLES_N_SHUFFLES,
    seed: int = 42,
    scaffolds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute #Scaffold-Circles over unique non-empty Bemis-Murcko scaffolds (unfolded ECFP4).

    Deduplicates unique cyclic Bemis-Murcko scaffolds before sphere-exclusion packing so
    each distinct ring-system core receives equal weight in random shuffles and acyclic
    molecules are excluded cleanly.
    """
    seen: set[str] = set()
    unique_scaf_keys: list[set[int]] = []
    acyclic_count = 0

    if scaffolds is not None:
        for bm_smi in scaffolds:
            if not bm_smi:
                acyclic_count += 1
                continue
            if bm_smi in seen:
                continue
            seen.add(bm_smi)
            bm_mol = Chem.MolFromSmiles(bm_smi)
            if bm_mol is not None:
                keys = sparse_morgan_keys(bm_mol)
                if keys:
                    unique_scaf_keys.append(keys)
    else:
        for item in mols_or_canonicals:
            bm_smi, keys = murcko_sparse_keys(item)
            if not bm_smi or not keys:
                acyclic_count += 1
                continue
            if bm_smi in seen:
                continue
            seen.add(bm_smi)
            unique_scaf_keys.append(keys)

    res = sparse_sphere_exclusion(
        unique_scaf_keys,
        sim_threshold=sim_threshold,
        n_shuffles=n_shuffles,
        seed=seed,
    )
    res["unique_scaffolds"] = len(unique_scaf_keys)
    res["acyclic_count"] = acyclic_count
    return res


def alien_ecfp4_bit_ratio(
    mol_or_keys: Chem.Mol | Sequence[int] | set[int] | frozenset[int],
    known_keys: frozenset[int],
) -> float:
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
    return _helpers.fused_bicyclic_cores(mol, fallback_largest=False)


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
    """Return the longest simple atom-chain of consecutive strict rotatable bonds."""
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
        return {k: False for k in _FLAG_KEYS}
    cats = _filter_catalogs()
    pa = cats["pains_a"].HasMatch(mol)
    pb = cats["pains_b"].HasMatch(mol)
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
    return _helpers.clean_sa_raw(mol, stored_val)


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

    coord_to_indices: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    for idx, row in enumerate(pts):
        if not (math.isfinite(row[0]) and math.isfinite(row[1]) and math.isfinite(row[2])):
            continue
        coord_to_indices[(float(row[0]), float(row[1]), float(row[2]))].append(idx)

    if not coord_to_indices:
        return np.zeros(n, dtype=bool)

    unique_coords = sorted(coord_to_indices.keys(), key=lambda t: (-t[0], -t[1], -t[2]))
    sky_y: list[float] = []
    sky_z: list[float] = []
    out = np.zeros(n, dtype=bool)

    for coord in unique_coords:
        _, y, z = coord
        pos = bisect.bisect_left(sky_y, y)
        if pos < len(sky_y) and sky_z[pos] >= z:
            continue
        for orig_i in coord_to_indices[coord]:
            out[orig_i] = True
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
    """Assign exact 1-based Non-Dominated Sorting (NDS) ranks in 3D in ``O(N log^2 N)`` time."""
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
    fronts_y: list[list[float]] = []
    fronts_z: list[list[float]] = []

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
