"""Tier-1 Model Evaluation Scorecard for DrugEx 3D ROCS RL runs.

Replaces naive ``Uniqueness × Desirability`` with sidechain-invariant diversity,
top-core concentration, split medicinal-chemistry gates, and clean hit-series yield:

    $HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.scorecard --preset flagship

Outputs land in ``_david/output/svk_validation/scorecard/`` (TSV, Markdown, PNG).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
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
from rdkit.Chem import QED, FilterCatalog, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.analysis import _helpers, figures
from _david.code.analysis.collapse import _read_table
from _david.code.config import EGCG, PROJECT_ROOT
from _david.code.reconstruct.provenance import atomic_write_text
from drugex.training.scorers.sascorer import calculateScore as calculate_sa_score

RDLogger.DisableLog("rdApp.*")

_SPARSE_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)
_ROTB_SMARTS = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
_MOTIF_SMARTS: dict[str, Chem.Mol] = {
    "catechol": Chem.MolFromSmarts("[#6;a]([OX2H]):[#6;a]([OX2H])"),
    "ortho_dioxy": Chem.MolFromSmarts("[#6;a]([OX2]):[#6;a]([OX2])"),
    "pyrogallol": Chem.MolFromSmarts("[#6;a]([OX2H]):[#6;a]([OX2H]):[#6;a]([OX2H])"),
    "ester": Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]"),
    "chromane": Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]~2~[#6](~[#6]~1)~[#6]~[#6]~[#6]~[#8]~2"),
}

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
) -> dict[str, Any]:
    """Compute Murcko cyclic-scaffold metrics: F50, SSE_all, SSE_10, exp(H), and acyclic fraction."""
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

    counts: Counter[str] = Counter()
    acyclic = 0
    for mol in valid_mols:
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaf = ""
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


def top_fused_core_metrics(mols: Sequence[Chem.Mol]) -> dict[str, Any]:
    """Dominant fused/bridged (>= 8-atom) ring-system share across valid molecules."""
    valid_mols = [m for m in mols if m is not None]
    if not valid_mols:
        return {"top_fused_core_pct": None, "unique_fused_cores": 0, "top_fused_core": ""}
    core_counts: Counter[str] = Counter()
    for mol in valid_mols:
        for core in _fused_bicyclic_cores(mol):
            core_counts[core] += 1
    if not core_counts:
        return {"top_fused_core_pct": 0.0, "unique_fused_cores": 0, "top_fused_core": ""}
    top_core, top_n = core_counts.most_common(1)[0]
    return {
        "top_fused_core_pct": round(100.0 * top_n / len(valid_mols), 2),
        "unique_fused_cores": len(core_counts),
        "top_fused_core": top_core,
    }


def max_consecutive_rotatable_bonds(mol: Chem.Mol) -> int:
    """Return the longest simple chain of consecutive rotatable bonds (detects floppy linkers)."""
    if mol is None or _ROTB_SMARTS is None:
        return 0
    matches = mol.GetSubstructMatches(_ROTB_SMARTS)
    if not matches:
        return 0
    adj: dict[int, list[int]] = {i: [] for i in range(len(matches))}
    atom_to_edges: dict[int, list[int]] = {}
    for idx, (a, b) in enumerate(matches):
        atom_to_edges.setdefault(a, []).append(idx)
        atom_to_edges.setdefault(b, []).append(idx)
    for edge_idxs in atom_to_edges.values():
        if len(edge_idxs) > 1:
            for i in edge_idxs:
                for j in edge_idxs:
                    if i != j:
                        adj[i].append(j)

    best = 1
    # Bound exponential exploration only on pathological branched poly-ethers.
    for start in range(len(matches)):
        stack: list[tuple[int, int, int]] = [(start, 1 << start, 1)]
        seen_states = 0
        while stack and seen_states < 4096:
            node, mask, length = stack.pop()
            seen_states += 1
            if length > best:
                best = length
            for nxt in adj[node]:
                if not (mask & (1 << nxt)):
                    stack.append((nxt, mask | (1 << nxt), length + 1))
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
    cluster_sim: float = 0.40,
    seed: int = 42,
    include_pains_c: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute the Tier-1 scorecard metrics and representative clean-series leads for one arm."""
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
        valid_df["Canonical"] = [
            Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(str(s))) is not None else ""
            for s in valid_df["SMILES"].fillna("")
        ]
    valid_df["Canonical"] = valid_df["Canonical"].fillna("").astype(str)
    valid_df = valid_df[valid_df["Canonical"] != ""].copy()

    if "Desired" not in valid_df.columns:
        valid_df["Desired"] = 0
    valid_df["Desired"] = pd.to_numeric(valid_df["Desired"], errors="coerce").fillna(0).astype(int)

    sa_source = "SA_raw" if "SA_raw" in valid_df.columns else ("Raw_SA" if "Raw_SA" in valid_df.columns else None)
    agg_spec: dict[str, tuple[str, str]] = {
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

    mols: list[Chem.Mol] = []
    fps: list[Any] = []
    canonicals: list[str] = []
    qed_vals: list[float] = []
    sa_vals: list[float] = []
    rocs_vals: list[float] = []
    desired_vals: list[int] = []
    ecfp4_ref_vals: list[float] = []
    flags_list: list[dict[str, bool]] = []
    floppy_gt3 = 0

    has_qed_col = "qed" in grouped.columns
    has_sa_col = "sa_raw" in grouped.columns
    for row in grouped.itertuples(index=False):
        can = str(row.Canonical)
        mol = Chem.MolFromSmiles(can)
        if mol is None:
            continue
        mols.append(mol)
        fp = _helpers.morgan_fp(mol)
        fps.append(fp)
        canonicals.append(can)
        desired_vals.append(int(row.desired))
        rocs_vals.append(float(row.rocs) if row.rocs is not None and math.isfinite(row.rocs) else math.nan)
        q_val = float(row.qed) if has_qed_col and row.qed is not None and math.isfinite(row.qed) else float(QED.qed(mol))
        qed_vals.append(q_val)
        sa_stored = float(row.sa_raw) if has_sa_col and row.sa_raw is not None else None
        sa_vals.append(_clean_sa_raw(mol, sa_stored))
        sim_ref = float(DataStructs.TanimotoSimilarity(ref_fp, fp)) if ref_fp is not None else 0.0
        ecfp4_ref_vals.append(sim_ref)
        flags_list.append(medchem_flags(mol, include_pains_c=include_pains_c))
        if max_consecutive_rotatable_bonds(mol) > 3:
            floppy_gt3 += 1

    n_unique = len(mols)
    unique_ratio = round(n_unique / n_total, 4)
    desired_ratio = round(sum(desired_vals) / n_total, 4)
    valid_ratio = round(n_valid / n_total, 4)

    circles_all = len(sphere_exclusion_clusters(fps, sim_threshold=cluster_sim))
    sediv_1k = sediv_at_k(fps, k=1000, sim_threshold=cluster_sim, seed=seed)
    n_substructs = unfolded_substructure_count(mols)
    scaf_stats = scaffold_entropy_metrics(canonicals, mols)
    core_stats = top_fused_core_metrics(mols)

    def _pct(key: str) -> float:
        return round(100.0 * sum(1 for fl in flags_list if fl[key]) / n_unique, 2) if n_unique else 0.0

    clean_indices: list[int] = []
    for idx in range(n_unique):
        fl = flags_list[idx]
        if (
            desired_vals[idx] == 1
            and math.isfinite(qed_vals[idx])
            and qed_vals[idx] >= qed_gate
            and math.isfinite(sa_vals[idx])
            and sa_vals[idx] <= sa_gate
            and not fl["pains_ab"]
            and not fl["brenk"]
            and ecfp4_ref_vals[idx] < hop_ecfp4_gate
        ):
            clean_indices.append(idx)

    clean_fps = [fps[i] for i in clean_indices]
    clean_centroid_offsets = sphere_exclusion_clusters(clean_fps, sim_threshold=cluster_sim)
    clean_series_indices = [clean_indices[off] for off in clean_centroid_offsets]

    leads_rows = [
        {
            "arm": name,
            "rank": rank,
            "Canonical": canonicals[idx],
            "ROCS": round(rocs_vals[idx], 4) if math.isfinite(rocs_vals[idx]) else math.nan,
            "QED": round(qed_vals[idx], 4),
            "SA_raw": round(sa_vals[idx], 4),
            "ECFP4_EGCG": round(ecfp4_ref_vals[idx], 4),
            "top_fused_core": ";".join(sorted(figures._fused_cores(mols[idx]))),
        }
        for rank, idx in enumerate(clean_series_indices, start=1)
    ]

    rocs_clean = [r for r in rocs_vals if math.isfinite(r)]
    sa_clean = [s for s in sa_vals if math.isfinite(s)]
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
        "qed_med": round(float(np.median(qed_vals)), 3) if qed_vals else None,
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
        "non_chromane_hop_pct": round(100.0 - _pct("chromane"), 2) if n_unique else 0.0,
        "floppy_chain_gt3_pct": round(100.0 * floppy_gt3 / n_unique, 2) if n_unique else 0.0,
        "clean_hits": len(clean_indices),
        "clean_hit_yield": round(len(clean_indices) / n_total, 4),
        "clean_hit_series": len(clean_series_indices),
    }
    return summary, pd.DataFrame(leads_rows)


def _plot_scorecard(df: pd.DataFrame, out_png: Path) -> None:
    """Render a 2x2 Tier-1 Model Evaluation Scorecard diagnostic PNG."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.26, top=0.91, bottom=0.07, left=0.17, right=0.97)
    fig.suptitle(
        "Tier-1 DrugEx Model Evaluation Scorecard (n = 15 Arms · Sidechain-Invariant Diversity & Clean Hit Series)",
        fontsize=13.5,
        fontweight="bold",
    )

    colors = [_GROUP_COLORS.get(g, "#475569") for g in df["group"]]

    # Panel A: Naive Uniqueness x Desirability vs. Distinct Clean Hit Series
    ax = axes[0, 0]
    ax.scatter(
        df["naive_uniq_x_des"],
        df["clean_hit_series"],
        c=colors,
        s=95,
        edgecolors="#0f172a",
        linewidths=0.7,
        zorder=3,
    )
    a_offsets = {
        "Prior (fdef, MMFF94s)": (6, 5, "left"),
        "Prior (default, ETKDG)": (6, -10, "left"),
        "Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED": (-6, -12, "right"),
        "PRCD fdef ETKDG K4 ε0.10 +QED": (-6, 5, "right"),
        "Opt K=1 Trap (PRCD fdef MMFF94s +QED)": (-6, -12, "right"),
        "PRCD default MMFF94s K4 ε0.10 +QED": (-6, 5, "right"),
        "PRCD default ETKDG K4 ε0.10 +QED": (-6, -12, "right"),
        "EGCG Copy (default ETKDG K4 ε0.05 no QED)": (6, 4, "left"),
    }
    for idx, row in df.iterrows():
        arm_name = str(row["arm"])
        tag = _short_tag(arm_name)
        dx, dy, ha = a_offsets.get(
            arm_name,
            (-6, 5 if idx % 2 == 0 else -11, "right")
            if float(row["naive_uniq_x_des"]) > 0.55
            else (6, 5 if idx % 2 == 0 else -11, "left"),
        )
        ax.annotate(
            tag,
            (row["naive_uniq_x_des"], row["clean_hit_series"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            ha=ha,
            color="#1e293b",
        )
    ax.set_xlim(0.08, 0.82)
    ax.set_ylim(80, 960)
    ax.set_xlabel("Naive Uniqueness × Desirability", fontsize=10)
    ax.set_ylabel("#Distinct Clean Hit Series (ECFP4 Tanimoto < 0.4)", fontsize=10)
    ax.set_title("A. True Clean Series Yield vs. Naive Score", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Silent Core Lock-In (Top Fused Core Share vs. SSE_10, size = F50)
    ax = axes[0, 1]
    sizes = [max(45.0, float(f or 0.01) * 1400.0) for f in df["f50"]]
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
    for idx, row in df.iterrows():
        x_val = float(row["top_fused_core_pct"])
        y_val = float(row["sse_10"])
        if x_val < 12.0 and y_val > 0.89:
            # Annotate only outliers cleanly in the dense top-left cluster to avoid text overlap.
            if str(row["group"]) not in {"flagship", "k1_trap"} and "no QED" not in str(row["arm"]):
                continue
        ha = "right" if x_val > 45.0 else "left"
        dx = -6 if ha == "right" else 6
        dy = 4 if idx % 2 == 0 else -10
        ax.annotate(
            f"{_short_tag(str(row['arm']))} (F50={row['f50']:.2f})",
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            ha=ha,
            color="#1e293b",
        )
    ax.set_xlim(-1.0, 58.0)
    ax.set_ylim(0.63, 1.005)
    ax.set_xlabel("Top Fused Bicyclic Core (>=8 atoms) Share (%)", fontsize=10)
    ax.set_ylabel("Top-10 Scaffold Scaled Shannon Entropy (SSE₁₀)", fontsize=10)
    ax.set_title("B. Core Concentration Check (marker size ∝ F50)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Split MedChem Profile (PAINS_A+B vs BRENK vs Catechol)
    ax = axes[1, 0]
    order_df = df.sort_values("clean_hit_series", ascending=True).reset_index(drop=True)
    y = np.arange(len(order_df))
    labels = [_short_tag(str(a)) for a in order_df["arm"]]
    ax.barh(y - 0.22, order_df["pains_ab_pct"], height=0.22, color="#b91c1c", label="PAINS_A+B (%)")
    ax.barh(y, order_df["brenk_pct"], height=0.22, color="#f59e0b", label="BRENK (%)")
    ax.barh(y + 0.22, order_df["catechol_pct"], height=0.22, color="#4f46e5", alpha=0.85, label="Catechol OH (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("Prevalence in Unique Valid Molecules (%)", fontsize=10)
    ax.set_title("C. MedChem Liabilities (PAINS_A+B, BRENK, Catechol)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    # Panel D: #Circles vs #Substructures
    ax = axes[1, 1]
    ax.scatter(
        df["substructures"],
        df["circles_all"],
        c=colors,
        s=95,
        edgecolors="#0f172a",
        linewidths=0.7,
        zorder=3,
    )
    corr = float(df["substructures"].corr(df["circles_all"])) if len(df) > 2 else math.nan
    for idx, row in df.iterrows():
        x_val = float(row["substructures"])
        y_val = float(row["circles_all"])
        if str(row["arm"]) == "Prior (default, ETKDG)":
            continue  # identical coordinates to Prior (fdef, MMFF94s)
        if 14500 <= x_val <= 22000 and str(row["group"]) == "qed_clean" and "default" not in str(row["arm"]):
            continue
        ha = "right" if x_val > 26000 else "left"
        dx = -6 if ha == "right" else 6
        dy = 4 if idx % 2 == 0 else -10
        ax.annotate(
            _short_tag(str(row["arm"])),
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.9,
            ha=ha,
            color="#1e293b",
        )
    ax.set_xlim(5000, 31800)
    ax.set_ylim(200, 4200)
    ax.set_xlabel("#Substructures (Unique Unfolded Morgan r=2 Keys)", fontsize=10)
    ax.set_ylabel("#Circles (ECFP4 Tanimoto < 0.4 Clusters)", fontsize=10)
    ax.set_title(
        f"D. Sidechain-Invariant Diversity (Pearson r = {corr:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _short_tag(arm: str) -> str:
    """Short readable label for plot annotations."""
    replacements = (
        ("Flagship ★ ", "★ "),
        ("PRCD ", ""),
        (" (no QED)", " noQ"),
        (" +QED", " +Q"),
        ("MMFF94s", "M1"),
        ("ETKDG", "M0"),
        ("default", "def"),
        ("OE_Mills_Dean", "OE"),
        ("Opt K=1 Trap (fdef M1 +Q)", "K1_opt+Q"),
        ("ETKDG K=1 (fdef +Q)", "K1_raw+Q"),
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


def _eval_preset_worker(task: tuple[int, str, str, str, str, Path, bool]) -> tuple[int, dict[str, Any], pd.DataFrame]:
    """Evaluate one preset arm in a worker process."""
    idx, label, run_id, arm_file, group, run_dir, include_pains_c = task
    arm_path = run_dir / arm_file
    if not arm_path.is_file():
        raise FileNotFoundError(f"Missing arm file {arm_path}")
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    prior_path = run_dir / "prior.tsv"
    prior_df = _read_table(prior_path) if prior_path.is_file() and arm_file != "prior.tsv" else None
    frame = _read_table(arm_path)
    ref_smi = str(cfg.get("reference_smiles") or EGCG)
    summary, leads = evaluate_arm(
        label,
        frame,
        ref_smi,
        config=cfg,
        prior=prior_df,
        group=group,
        include_pains_c=include_pains_c,
    )
    summary["run_id"] = run_id
    summary["arm_file"] = arm_file
    return idx, summary, leads


def run_preset_flagship(
    output_root: Path,
    out_dir: Path,
    *,
    workers: int | None = None,
    include_pains_c: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the 15-arm ``FLAGSHIP_PRESET`` and write TSV, Markdown, and PNG deliverables."""
    runs_by_name = {p.name: p for p in _helpers.iter_run_dirs(output_root)}
    tasks: list[tuple[int, str, str, str, str, Path, bool]] = []
    for idx, (label, run_id, arm_file, group) in enumerate(FLAGSHIP_PRESET):
        run_dir = runs_by_name.get(run_id)
        if run_dir is None:
            raise FileNotFoundError(f"Run directory not found for preset entry: {run_id}")
        tasks.append((idx, label, run_id, arm_file, group, run_dir, include_pains_c))

    n_workers = max(1, workers or min(4, os.cpu_count() or 1))
    results: list[tuple[int, dict[str, Any], pd.DataFrame]] = []
    if n_workers == 1:
        results = [_eval_preset_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_eval_preset_worker, tasks))
    results.sort(key=lambda item: item[0])

    rows = [item[1] for item in results]
    flagship_leads = next((item[2] for item in results if item[1]["group"] == "flagship"), pd.DataFrame())

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "tier1_scorecard.tsv"
    df.to_csv(tsv_path, sep="\t", index=False)

    cols = [
        "arm",
        "unique_ratio",
        "desired_ratio",
        "naive_uniq_x_des",
        "circles_all",
        "sediv_1k",
        "substructures",
        "f50",
        "sse_10",
        "top_fused_core_pct",
        "pains_a_pct",
        "pains_b_pct",
        "pains_ab_pct",
        *(["pains_c_only_pct"] if include_pains_c else []),
        "brenk_pct",
        "catechol_pct",
        "ortho_dioxy_pct",
        "floppy_chain_gt3_pct",
        "clean_hits",
        "clean_hit_series",
    ]
    md_lines = [
        "# Tier-1 DrugEx Model Evaluation Scorecard",
        "",
        "Gate definition for **Clean Hit** & **`#Clean Series`** (`ECFP4 Tanimoto < 0.4` sphere-exclusion centroids):",
        "`Desired == 1` ∧ `QED ≥ 0.50` ∧ `SA_raw ≤ 3.74` ∧ `¬PAINS_A+B` ∧ `¬BRENK` ∧ `ECFP4(EGCG) < 0.30`.",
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
    atomic_write_text(out_dir / "tier1_scorecard.md", "\n".join(md_lines))
    _plot_scorecard(df, out_dir / "tier1_scorecard.png")
    return df, flagship_leads


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Tier-1 Model Evaluation Scorecard.")
    parser.add_argument(
        "--preset",
        choices=("flagship",),
        default="flagship",
        help="Evaluation preset to run (default: flagship 15-arm suite).",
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
        default=PROJECT_ROOT / "_david" / "output" / "svk_validation" / "scorecard",
        help="Destination directory for scorecard TSV/MD/PNG outputs.",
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
    df, _ = run_preset_flagship(
        args.output_root,
        args.out_dir,
        workers=args.workers,
        include_pains_c=args.with_pains_c,
    )
    print(f"[ok] Evaluated {len(df)} arms -> {args.out_dir / 'tier1_scorecard.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
