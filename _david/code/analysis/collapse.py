"""Scan every run for mode collapse: ``python -m _david.code.analysis.collapse``.

The per-epoch metrics cannot see collapse: they are computed on a small held-out draw, and
a policy that repeats one series every few hundred draws still looks unique at small n. The
5,000-molecule final arms can, file by file, so this module reads every arm table of every
run under the roots it is given, computes per-arm distribution statistics, and labels each
run.

Outputs ``collapse_scan.json`` and ``collapse_scan.tsv``; the self-contained atlas is the
tree atlas (``collapse_tree_atlas.html``, see :mod:`_david.code.analysis.atlas_v2`), which
reads the same scan.

Two rules fix the scope. Every judgement — verdict, frontier, medals — reads the **stop
arm** (``final_desired_ratio_at_stop.tsv``), the live final policy, never the gmean
checkpoint's arm. And only runs from :data:`SINCE` onwards are counted.

    python -m _david.code.analysis.collapse [--roots DIR ...] [--since YYYYMMDD]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.analysis._helpers import (
    frame_rocs_scale,
    get_filter_catalogs,
    iter_run_dirs,
    morgan_fp,
    pareto_mask,
    read_table,
    run_date,
)
from _david.code.analysis.metrics import (
    HOP_EGCG_GEN_GATE,
    HOP_EGCG_MURCKO_GATE,
    _clean_sa_raw,
    butina_clusters_sparse_keys,
    classify_egcg_hop,
)
from _david.code.rl.config import EGCG, PROJECT_ROOT
from _david.code.rl.infra.provenance import arm_is_complete, atomic_write_text

logger = logging.getLogger(__name__)

#: Only runs from this date onwards are counted (``YYYYMMDD`` prefix of the run dir name).
SINCE = "20261110"

#: Arms in reporting order, named by role.
ARM_ROLES = ("prior", "best", "stop", "gmean")

#: Verdict thresholds on this campaign's distribution.
#: [AUDIT FLAG 2026-12-25] TEMPORARY HEURISTIC — unbenchmarked campaign diagnostic cutoffs (not peer-reviewed standards).
COLLAPSED_UNIQUE = 0.35
CONCENTRATED_UNIQUE = 0.70
SERIES_LOCK_TOP10 = 0.60
SCAFFOLD_LOCK_TOP1 = 0.50
VALIDITY_FLOOR = 0.85
FRAGMENT_DRIFT_HAC = 0.80
NO_LEARNING_GAIN = 1.5
PILOT_MAX_N = 1000
SPARK_POINTS = 140

CURRENT_ARMS = {
    "prior": "prior.tsv",
    "best": "final_desired_ratio.tsv",
    "stop": "final_desired_ratio_at_stop.tsv",
    "gmean": "final_gmean.tsv",
}

COLLAPSE_CACHE_VERSION = 13

#: Unfolded radius-2 Morgan count generator (avoids folded bit-collision/size bias).
_MORGAN_UNFOLDED = rdFingerprintGenerator.GetMorganGenerator(radius=2)
#: Curated wet-lab NMNAT2 reference table (held-out retrospective validation ONLY).
WETLAB_REF_PATH = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"

#: Gate-1 MedChem & hop calibration constants (aligned with scorecard.py & metrics.py).
#: [AUDIT FLAG 2026-12-25] WETLAB_NEAR_* and LEAD_* similarity gates are TEMPORARY HEURISTICS (campaign-tuned, unbenchmarked).
CLEAN_QED_GATE = 0.50
CLEAN_SA_GATE = 3.74
LEAD_UNFOLDED_SIM_GATE = 0.30
LEAD_MURCKO_SIM_GATE = 0.40
WETLAB_NEAR_MOL_SIM = 0.36
WETLAB_NEAR_MURCKO_SIM = 0.50

#: canonical SMILES -> (heavy atoms, molecular weight, Murcko scaffold).
_MOLECULES: dict[str, tuple[int, float, str] | None] = {}
_MAX_MOLECULES_CACHE = 15_000
#: canonical SMILES -> compact 2D MedChem/fingerprint curation entry (no Chem.Mol retained).
_CURATE_MOL_CACHE: dict[str, dict[str, Any] | None] = {}
_MAX_CURATE_CACHE = 8_000
_run_date = run_date
_read_table = read_table


@lru_cache(maxsize=1)
def _egcg_refs() -> tuple[Any, Any, Any]:
    """Unfolded sparse-count ECFP4 fingerprints for EGCG (whole, Murcko, Generic-Murcko)."""
    mol = Chem.MolFromSmiles(EGCG)
    bm = MurckoScaffold.GetScaffoldForMol(mol)
    gm = MurckoScaffold.MakeScaffoldGeneric(bm)
    return (
        _MORGAN_UNFOLDED.GetSparseCountFingerprint(mol),
        _MORGAN_UNFOLDED.GetSparseCountFingerprint(bm),
        _MORGAN_UNFOLDED.GetSparseCountFingerprint(gm),
    )


@lru_cache(maxsize=1)
def _wetlab_actives() -> list[tuple[str, str, bool, Any, Any | None]]:
    """Load the 40 held-out non-EGCG wet-lab NMNAT2 actives for retrospective proximity scoring."""
    if not WETLAB_REF_PATH.is_file():
        return []
    try:
        df = pd.read_csv(WETLAB_REF_PATH, sep="\t")
    except Exception:
        return []
    if "canonical_smiles" not in df.columns or "is_active" not in df.columns:
        return []
    mask = df["is_active"].fillna(0).astype(int) == 1
    if "is_egcg" in df.columns:
        mask &= df["is_egcg"].fillna(0).astype(int) != 1
    actives: list[tuple[str, str, bool, Any, Any | None]] = []
    for _, row in df[mask].iterrows():
        mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if mol is None:
            continue
        fp_mol = _MORGAN_UNFOLDED.GetSparseCountFingerprint(mol)
        bm = MurckoScaffold.GetScaffoldForMol(mol)
        fp_mur = (
            _MORGAN_UNFOLDED.GetSparseCountFingerprint(bm)
            if (bm is not None and bm.GetNumAtoms() > 0)
            else None
        )
        actives.append(
            (
                str(row.get("compound_id") or ""),
                str(row.get("scaffold_family") or ""),
                bool(int(row.get("is_potent_500nM") or 0)),
                fp_mol,
                fp_mur,
            )
        )
    return actives


def wetlab_actives_metadata() -> dict[str, Any]:
    """Compact summary of the held-out wet-lab NMNAT2 active benchmark for atlas display."""
    actives = _wetlab_actives()
    families: dict[str, int] = {}
    for _, fam, _, _, _ in actives:
        if fam:
            families[fam] = families.get(fam, 0) + 1
    return {
        "n_actives": len(actives),
        "n_potent_500nM": sum(1 for _, _, pot, _, _ in actives if pot),
        "families": families,
    }


@lru_cache(maxsize=1)
def _wetlab_active_vectors() -> tuple[list[str], list[Any], list[Any], list[int]]:
    """Pre-packed wet-lab active IDs and unfolded fingerprints for C++ BulkTanimoto."""
    actives = _wetlab_actives()
    ids: list[str] = []
    mol_fps: list[Any] = []
    mur_fps: list[Any] = []
    mur_idx: list[int] = []
    for i, (cid, _fam, _pot, fp_mol, fp_mur) in enumerate(actives):
        ids.append(cid)
        mol_fps.append(fp_mol)
        if fp_mur is not None:
            mur_fps.append(fp_mur)
            mur_idx.append(i)
    return ids, mol_fps, mur_fps, mur_idx


def _curate_mol(
    canonical: str,
    sa_stored: float | None = None,
    qed_stored: float | None = None,
) -> dict[str, Any] | None:
    """Compute and cache compact 2D MedChem, EGCG-hop, scaffold, and wet-lab proximity fields."""
    if not canonical:
        return None
    if canonical in _CURATE_MOL_CACHE:
        return _CURATE_MOL_CACHE[canonical]
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        if len(_CURATE_MOL_CACHE) < _MAX_CURATE_CACHE:
            _CURATE_MOL_CACHE[canonical] = None
        return None

    qed_val = (
        float(qed_stored)
        if (qed_stored is not None and math.isfinite(qed_stored) and 0.0 <= qed_stored <= 1.0)
        else float(QED.qed(mol))
    )
    sa_hint = (
        float(sa_stored)
        if (sa_stored is not None and math.isfinite(sa_stored) and 1.0 <= sa_stored < 9.99)
        else None
    )
    sa_val = _clean_sa_raw(mol, sa_hint)
    cats = get_filter_catalogs(("pains_ab", "glaxo", "brenk"))
    pains_ab = bool(cats["pains_ab"].HasMatch(mol))
    glaxo = bool(cats["glaxo"].HasMatch(mol))
    brenk = bool(cats["brenk"].HasMatch(mol))

    fp_folded = morgan_fp(mol)
    hop_info = classify_egcg_hop(
        mol,
        reference_smiles=EGCG,
        murcko_gate=HOP_EGCG_MURCKO_GATE,
        gen_gate=HOP_EGCG_GEN_GATE,
    )
    fp_unfolded = hop_info["fp_unfolded"]
    sparse_keys = tuple(fp_unfolded.GetNonzeroElements().keys()) if fp_unfolded is not None else ()
    bm_smi = hop_info["scaffold"]
    gm_smi = hop_info["gen_murcko"]
    rings = int(hop_info["rings"])
    fp_mur = hop_info["fp_mur"]
    egcg_mol_sim = float(hop_info["ref_mol_sim"])
    egcg_mur_sim = float(hop_info["ref_murcko_sim"])
    egcg_gen_sim = float(hop_info["ref_gen_sim"])
    hop_class = str(hop_info["hop_class"])

    clean = (
        qed_val >= CLEAN_QED_GATE
        and math.isfinite(sa_val)
        and sa_val <= CLEAN_SA_GATE
        and not pains_ab
        and not glaxo
    )

    flags: list[str] = []
    if pains_ab:
        flags.append("PAINS")
    if glaxo:
        flags.append("GLAXO")
    if brenk:
        flags.append("BRENK")
    if qed_val < CLEAN_QED_GATE:
        flags.append("QED<0.5")
    if not math.isfinite(sa_val) or sa_val > CLEAN_SA_GATE:
        flags.append("SA>3.74")

    nearest_active_id = ""
    nearest_active_sim = 0.0
    wetlab_near_hit = False
    wl_ids, wl_mol_fps, wl_mur_fps, wl_mur_idx = _wetlab_active_vectors()
    if wl_mol_fps:
        mol_sims = DataStructs.BulkTanimotoSimilarity(fp_unfolded, wl_mol_fps)
        if mol_sims:
            best_i = max(range(len(mol_sims)), key=mol_sims.__getitem__)
            nearest_active_sim = float(mol_sims[best_i])
            nearest_active_id = wl_ids[best_i]
            if nearest_active_sim >= WETLAB_NEAR_MOL_SIM:
                wetlab_near_hit = True
        if not wetlab_near_hit and fp_mur is not None and wl_mur_fps:
            mur_sims = DataStructs.BulkTanimotoSimilarity(fp_mur, wl_mur_fps)
            if mur_sims and max(mur_sims) >= WETLAB_NEAR_MURCKO_SIM:
                wetlab_near_hit = True

    entry: dict[str, Any] = {
        "qed": qed_val,
        "sa": sa_val,
        "pains_ab": pains_ab,
        "glaxo": glaxo,
        "brenk": brenk,
        "clean": clean,
        "hop_class": hop_class,
        "flags": flags,
        "fp_folded": fp_folded,
        "fp_unfolded": fp_unfolded,
        "fp_mur": fp_mur,
        "sparse_keys": sparse_keys,
        "scaffold": bm_smi,
        "gen_murcko": gm_smi,
        "rings": rings,
        "egcg_mol": egcg_mol_sim,
        "egcg_murcko": egcg_mur_sim,
        "egcg_gen": egcg_gen_sim,
        "nearest_active_id": nearest_active_id,
        "nearest_active_sim": nearest_active_sim,
        "wetlab_near_hit": wetlab_near_hit,
    }
    if len(_CURATE_MOL_CACHE) >= _MAX_CURATE_CACHE:
        _CURATE_MOL_CACHE.clear()
    _CURATE_MOL_CACHE[canonical] = entry
    return entry


def _format_lead_card(
    smi: str,
    rocs: float,
    cur: dict[str, Any],
    *,
    include_flags: bool = False,
) -> dict[str, Any]:
    """Serialize one curated molecule into an atlas modal lead card."""
    card: dict[str, Any] = {
        "smiles": smi,
        "rocs": round(float(rocs), 3),
        "qed": round(float(cur["qed"]), 3),
        "sa": round(float(cur["sa"]), 2) if math.isfinite(cur["sa"]) else None,
        "hop_class": cur["hop_class"],
        "clean": bool(cur["clean"]),
        "egcg_murcko": round(float(cur["egcg_murcko"]), 3),
        "scaffold": cur["scaffold"],
        "rings": int(cur["rings"]),
        "nearest_active_id": cur["nearest_active_id"] or None,
        "nearest_active_sim": round(float(cur["nearest_active_sim"]), 3)
        if cur["nearest_active_id"]
        else None,
    }
    if include_flags:
        card["flags"] = list(cur["flags"])
    return card


def _extract_ranked_pool(
    frame: pd.DataFrame,
    rocs_column: str | None,
    scale: float,
    *,
    desired_only: bool,
    fallback_valid: bool,
) -> list[tuple[str, float, float | None, float | None]]:
    """Return unique canonical ``(smiles, rocs, sa_raw_hint, qed_hint)`` tuples sorted by ``ROCS DESC``."""
    if not len(frame) or rocs_column is None:
        return []
    valid = frame[_numeric(frame, "Valid").fillna(0) == 1].copy()
    if desired_only and "Desired" in valid.columns:
        pool = valid[_numeric(valid, "Desired").fillna(0) == 1].copy()
        if not len(pool) and fallback_valid:
            pool = valid
    else:
        pool = valid
    if not len(pool):
        return []
    col = "Canonical" if "Canonical" in pool.columns else "SMILES"
    if col not in pool.columns:
        return []
    pool["_rocs"] = _numeric(pool, rocs_column) * scale
    pool[col] = pool[col].fillna("").astype(str)
    pool = pool[(pool[col] != "") & pool["_rocs"].notna()]
    if pool.empty:
        return []
    # Never read the modified [0, 1] ``SA`` column as raw SA; only ``SA_raw`` holds raw [1, 10] SA.
    agg_spec: dict[str, tuple[str, str]] = {"rocs_val": ("_rocs", "max")}
    has_sa_raw = "SA_raw" in pool.columns
    qed_src = "QED_raw" if "QED_raw" in pool.columns else ("QED" if "QED" in pool.columns else None)
    has_qed = qed_src is not None
    if has_sa_raw:
        pool["_sa_raw"] = _numeric(pool, "SA_raw")
        agg_spec["sa_raw_val"] = ("_sa_raw", "first")
    if has_qed and qed_src is not None:
        pool["_qed"] = _numeric(pool, qed_src)
        agg_spec["qed_val"] = ("_qed", "first")

    grouped = (
        pool.groupby(col, sort=False)
        .agg(**agg_spec)
        .reset_index()
        .sort_values(by=["rocs_val", col], ascending=[False, True])
    )
    out: list[tuple[str, float, float | None, float | None]] = []
    for row in grouped.itertuples(index=False, name=None):
        smi = str(row[0])
        rocs_v = float(row[1])
        idx = 2
        sa_v: float | None = None
        qed_v: float | None = None
        if has_sa_raw:
            raw_sa = row[idx]
            idx += 1
            if raw_sa is not None and pd.notna(raw_sa):
                sa_v = float(raw_sa)
        if has_qed:
            raw_qed = row[idx]
            if raw_qed is not None and pd.notna(raw_qed):
                qed_v = float(raw_qed)
        out.append((smi, rocs_v, sa_v, qed_v))
    return out


def _select_clean_leads(
    items: list[tuple[str, float, dict[str, Any]]],
    count: int = 10,
) -> list[dict[str, Any]]:
    """Select up to ``count`` Gate-1 clean leads (Class B first, triple-distinct, ROCS DESC)."""
    clean_b = [it for it in items if it[2]["clean"] and it[2]["hop_class"] == "B"]
    clean_a = [it for it in items if it[2]["clean"] and it[2]["hop_class"] == "A"]

    out: list[dict[str, Any]] = []
    kept_unfolded: list[Any] = []
    kept_murcko: list[Any] = []
    kept_gen: set[str] = set()

    for bucket in (clean_b, clean_a):
        for smi, rocs, cur in bucket:
            if len(out) >= count:
                return out
            gm = cur["gen_murcko"]
            if gm and gm in kept_gen:
                continue
            fp_u = cur["fp_unfolded"]
            if kept_unfolded and max(DataStructs.BulkTanimotoSimilarity(fp_u, kept_unfolded)) >= (
                LEAD_UNFOLDED_SIM_GATE
            ):
                continue
            fp_m = cur["fp_mur"]
            if (
                fp_m is not None
                and kept_murcko
                and max(DataStructs.BulkTanimotoSimilarity(fp_m, kept_murcko))
                >= LEAD_MURCKO_SIM_GATE
            ):
                continue
            kept_unfolded.append(fp_u)
            if fp_m is not None:
                kept_murcko.append(fp_m)
            if gm:
                kept_gen.add(gm)
            out.append(_format_lead_card(smi, rocs, cur, include_flags=False))
    return out


def _select_raw_leads(
    items: list[tuple[str, float, dict[str, Any]]],
    count: int = 10,
    *,
    diverse_sim: float = LEAD_UNFOLDED_SIM_GATE,
) -> list[dict[str, Any]]:
    """Select up to ``count`` unfiltered diverse leads from already-curated ``items``."""
    out: list[dict[str, Any]] = []
    kept_folded: list[Any] = []
    kept_unfolded: list[Any] = []
    kept_scafs: set[str] = set()
    for smi, rocs, cur in items:
        fp_f = cur["fp_folded"]
        fp_u = cur["fp_unfolded"]
        if fp_f is None or fp_u is None:
            continue
        scaf = cur["scaffold"]
        if scaf and scaf in kept_scafs:
            continue
        if kept_folded and max(DataStructs.BulkTanimotoSimilarity(fp_f, kept_folded)) >= diverse_sim:
            continue
        if (
            kept_unfolded
            and max(DataStructs.BulkTanimotoSimilarity(fp_u, kept_unfolded)) >= diverse_sim
        ):
            continue
        kept_folded.append(fp_f)
        kept_unfolded.append(fp_u)
        if scaf:
            kept_scafs.add(scaf)
        out.append(_format_lead_card(smi, rocs, cur, include_flags=True))
        if len(out) >= count:
            break
    return out


def _curate_stop_arm(
    frame: pd.DataFrame,
    rocs_column: str | None,
    scale: float,
) -> dict[str, Any]:
    """Compute Gate-1 MedChem/hop stats, dual-tab leads, and meaningful scaffolds for one stop arm."""
    desired_pool = _extract_ranked_pool(
        frame, rocs_column, scale, desired_only=True, fallback_valid=False
    )
    if not desired_pool:
        raw_leads = _best_desired_molecules(
            frame, rocs_column, scale, count=10, diverse_sim=LEAD_UNFOLDED_SIM_GATE
        )
        return {
            "medchem": {
                "n_desired_unique": 0,
                "clean_count": 0,
                "clean_pct": None,
                "true_hop_count": 0,
                "true_hop_pct": None,
                "class_a_count": 0,
                "egcg_clone_pct": None,
                "pains_ab_pct": None,
                "brenk_pct": None,
                "qed_median": None,
                "sa_median": None,
                "clean_rocs_median": None,
                "true_hop_rocs_max": None,
                "clean_true_hop_butina": 0,
                "clean_meaningful_scaffolds": 0,
                "wetlab_active_sim_p90": None,
                "wetlab_near_hits": 0,
                "wetlab_best_sim": None,
                "wetlab_best_id": None,
            },
            "best_clean": [],
            "best_desired": raw_leads,
            "scaffolds_top": [],
            "clean_scaf_bag": [],
        }

    curated: list[tuple[str, float, dict[str, Any]]] = []
    for smi, rocs, sa_hint, qed_hint in desired_pool:
        cur = _curate_mol(smi, sa_stored=sa_hint, qed_stored=qed_hint)
        if cur is not None:
            curated.append((smi, rocs, cur))

    raw_leads = _select_raw_leads(curated, count=10, diverse_sim=LEAD_UNFOLDED_SIM_GATE)
    n_tot = len(curated)
    if n_tot == 0:
        return {
            "medchem": {
                "n_desired_unique": 0,
                "clean_count": 0,
                "clean_pct": None,
                "true_hop_count": 0,
                "true_hop_pct": None,
                "class_a_count": 0,
                "egcg_clone_pct": None,
                "pains_ab_pct": None,
                "brenk_pct": None,
                "qed_median": None,
                "sa_median": None,
                "clean_rocs_median": None,
                "true_hop_rocs_max": None,
                "clean_true_hop_butina": 0,
                "clean_meaningful_scaffolds": 0,
                "wetlab_active_sim_p90": None,
                "wetlab_near_hits": 0,
                "wetlab_best_sim": None,
                "wetlab_best_id": None,
            },
            "best_clean": [],
            "best_desired": raw_leads,
            "scaffolds_top": [],
            "clean_scaf_bag": [],
        }

    clean_all = [it for it in curated if it[2]["clean"]]
    clean_b = [it for it in clean_all if it[2]["hop_class"] == "B"]
    clean_a = [it for it in clean_all if it[2]["hop_class"] == "A"]
    n_clean = len(clean_all)
    n_true_hop = len(clean_b)
    n_egcg_clone = sum(1 for _, _, c in curated if c["hop_class"] == "A")
    n_pains = sum(1 for _, _, c in curated if c["pains_ab"])
    n_glaxo = sum(1 for _, _, c in curated if c.get("glaxo"))
    n_brenk = sum(1 for _, _, c in curated if c["brenk"])

    qed_vals = [c["qed"] for _, _, c in curated if math.isfinite(c["qed"])]
    sa_vals = [c["sa"] for _, _, c in curated if math.isfinite(c["sa"])]
    clean_rocs = [rocs for _, rocs, _ in clean_all]

    seen_2ring: set[str] = set()
    clean_2ring_keys: list[tuple[int, ...]] = []
    for _, _, c in clean_all:
        sc = c["scaffold"]
        if c["rings"] >= 2 and sc and sc not in seen_2ring and c["fp_mur"] is not None:
            seen_2ring.add(sc)
            keys = tuple(c["fp_mur"].GetNonzeroElements().keys())
            if keys:
                clean_2ring_keys.append(keys)
    clean_mean_scafs = (
        int(
            butina_clusters_sparse_keys(
                clean_2ring_keys,
                sim_threshold=LEAD_MURCKO_SIM_GATE,
            )["n_clusters"]
        )
        if clean_2ring_keys
        else 0
    )

    # Retrospective held-out wet-lab NMNAT2 proximity (clean desired preferred)
    wl_pool = clean_all if clean_all else curated
    wl_sims = [c["nearest_active_sim"] for _, _, c in wl_pool if c["nearest_active_id"]]
    wl_best_sim: float | None = None
    wl_best_id: str | None = None
    if wl_sims:
        best_wl_item = max(wl_pool, key=lambda it: it[2]["nearest_active_sim"])
        wl_best_sim = round(float(best_wl_item[2]["nearest_active_sim"]), 3)
        wl_best_id = best_wl_item[2]["nearest_active_id"] or None
    wl_p90 = round(float(np.percentile(wl_sims, 90)), 3) if wl_sims else None

    medchem: dict[str, Any] = {
        "n_desired_unique": n_tot,
        "clean_count": n_clean,
        "clean_pct": round(100.0 * n_clean / n_tot, 2),
        "true_hop_count": n_true_hop,
        "true_hop_pct": round(100.0 * n_true_hop / n_tot, 2),
        "class_a_count": len(clean_a),
        "egcg_clone_pct": round(100.0 * n_egcg_clone / n_tot, 2),
        "pains_ab_pct": round(100.0 * n_pains / n_tot, 2),
        "glaxo_pct": round(100.0 * n_glaxo / n_tot, 2),
        "brenk_pct": round(100.0 * n_brenk / n_tot, 2),
        "qed_median": round(float(np.median(qed_vals)), 3) if qed_vals else None,
        "sa_median": round(float(np.median(sa_vals)), 2) if sa_vals else None,
        "clean_rocs_median": round(float(np.median(clean_rocs)), 3) if clean_rocs else None,
        "true_hop_rocs_max": round(float(clean_b[0][1]), 3) if clean_b else None,
        "clean_meaningful_scaffolds": clean_mean_scafs,
        "wetlab_active_sim_p90": wl_p90,
        "wetlab_best_sim": wl_best_sim,
        "wetlab_best_id": wl_best_id,
    }

    best_clean = _select_clean_leads(curated, count=10)

    # Meaningful clean scaffolds (>= 2 rings)
    scaf_groups: dict[str, list[tuple[str, float, dict[str, Any]]]] = {}
    for item in clean_all:
        cur = item[2]
        if cur["rings"] >= 2 and cur["scaffold"]:
            scaf_groups.setdefault(cur["scaffold"], []).append(item)

    scaf_summaries: list[dict[str, Any]] = []
    for bm_smi, members in scaf_groups.items():
        # members already ordered by ROCS DESC
        best_smi, best_rocs, best_cur = members[0]
        n_hits = len(members)
        med_qed = float(np.median([m[2]["qed"] for m in members]))
        m_sa = [m[2]["sa"] for m in members if math.isfinite(m[2]["sa"])]
        med_sa = float(np.median(m_sa)) if m_sa else math.nan
        best_wl = max(members, key=lambda m: m[2]["nearest_active_sim"])
        scaf_summaries.append(
            {
                "smiles": bm_smi,
                "n_hits": n_hits,
                "best_rocs": round(float(best_rocs), 3),
                "med_qed": round(med_qed, 3),
                "med_sa": round(med_sa, 2) if math.isfinite(med_sa) else None,
                "hop_class": best_cur["hop_class"],
                "egcg_murcko": round(float(best_cur["egcg_murcko"]), 3),
                "rings": int(best_cur["rings"]),
                "best_mol_smiles": best_smi,
                "best_mol_rocs": round(float(best_rocs), 3),
                "nearest_active_id": best_wl[2]["nearest_active_id"] or None,
                "nearest_active_sim": round(float(best_wl[2]["nearest_active_sim"]), 3)
                if best_wl[2]["nearest_active_id"]
                else None,
                "_fp_mur": best_cur["fp_mur"],
                "_gen_murcko": best_cur["gen_murcko"],
            }
        )

    multi_hit = sorted(
        [s for s in scaf_summaries if s["n_hits"] >= 2],
        key=lambda s: (-s["best_rocs"], -s["n_hits"], s["smiles"]),
    )
    single_hit = sorted(
        [s for s in scaf_summaries if s["n_hits"] == 1],
        key=lambda s: (-s["best_rocs"], s["smiles"]),
    )

    scaffolds_top: list[dict[str, Any]] = []
    kept_scaf_fps: list[Any] = []
    kept_scaf_gen: set[str] = set()

    def _try_add_scaf(s: dict[str, Any]) -> bool:
        gm = s["_gen_murcko"]
        if gm and gm in kept_scaf_gen:
            return False
        fp_m = s["_fp_mur"]
        if (
            fp_m is not None
            and kept_scaf_fps
            and max(DataStructs.BulkTanimotoSimilarity(fp_m, kept_scaf_fps)) >= LEAD_MURCKO_SIM_GATE
        ):
            return False
        if fp_m is not None:
            kept_scaf_fps.append(fp_m)
        if gm:
            kept_scaf_gen.add(gm)
        scaffolds_top.append({k: v for k, v in s.items() if not k.startswith("_")})
        return True

    for s in multi_hit:
        if len(scaffolds_top) >= 10:
            break
        _try_add_scaf(s)
    if len(scaffolds_top) < 6:
        for s in single_hit:
            if len(scaffolds_top) >= 10:
                break
            _try_add_scaf(s)

    bag_sorted = sorted(
        scaf_summaries,
        key=lambda s: (-s["n_hits"], -s["best_rocs"], s["smiles"]),
    )
    clean_scaf_bag = [
        [
            s["smiles"],
            int(s["n_hits"]),
            s["best_rocs"],
            s["hop_class"],
            s["best_mol_smiles"],
            int(s["rings"]),
        ]
        for s in bag_sorted[:60]
    ]

    return {
        "medchem": medchem,
        "best_clean": best_clean,
        "best_desired": raw_leads,
        "scaffolds_top": scaffolds_top,
        "clean_scaf_bag": clean_scaf_bag,
    }


def _describe(canonical: str) -> tuple[int, float, str] | None:
    """Heavy-atom count, molecular weight, and Murcko scaffold of one canonical SMILES."""
    if canonical in _MOLECULES:
        return _MOLECULES[canonical]
    mol = Chem.MolFromSmiles(canonical) if canonical else None
    entry = None
    if mol is not None:
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = ""
        entry = (mol.GetNumHeavyAtoms(), float(Descriptors.MolWt(mol)), scaffold or "")
    if len(_MOLECULES) >= _MAX_MOLECULES_CACHE:
        _MOLECULES.clear()
    _MOLECULES[canonical] = entry
    return entry


# --------------------------------------------------------------------------------------
# Per-arm statistics, computed from the arm table itself
# --------------------------------------------------------------------------------------


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def arm_stats(frame: pd.DataFrame, rocs_column: str | None, scale: float) -> dict[str, Any]:
    """Compute per-arm distribution metrics matching :func:`_david.code.rl.run.write_arm`."""
    n = len(frame)
    if n == 0:
        return {
            "n": 0,
            "valid_ratio": None,
            "unique_ratio": None,
            "top1_share": None,
            "top10_share": None,
            "desired_ratio": None,
            "rocs_median": None,
            "rocs_max": None,
        }

    valid_mask = _numeric(frame, "Valid").fillna(0) == 1
    canon = (
        frame.loc[valid_mask, "Canonical"]
        if "Canonical" in frame.columns
        else pd.Series(dtype=str)
    )
    if canon.empty and "Canonical_SMILES" in frame.columns:
        canon = frame.loc[valid_mask, "Canonical_SMILES"]
    canon = canon.fillna("").astype(str)
    canon = canon[canon != ""]

    counts = canon.value_counts()
    n_unique = int(counts.size)
    stats: dict[str, Any] = {
        "n": n,
        "valid_ratio": round(float(valid_mask.mean()), 4),
        "unique_ratio": round(n_unique / n, 4),
        "top1_share": round(float(counts.iloc[0]) / n, 4) if n_unique else 0.0,
        "top10_share": round(float(counts.head(10).sum()) / n, 4) if n_unique else 0.0,
    }

    desired_col = _numeric(frame, "Desired")
    unique_rows = frame.loc[valid_mask].drop_duplicates(
        subset="Canonical" if "Canonical" in frame.columns else None
    )
    if len(unique_rows) and "Desired" in frame.columns:
        stats["desired_ratio"] = round(
            float(desired_col.loc[unique_rows.index].fillna(0).sum()) / n, 4
        )
    else:
        stats["desired_ratio"] = None

    rocs = _numeric(frame, rocs_column or "") * scale if rocs_column else None
    if rocs is not None:
        rocs = rocs.loc[unique_rows.index] if len(unique_rows) else rocs
        rocs = rocs.dropna()
    stats["rocs_median"] = round(float(rocs.median()), 3) if rocs is not None and len(rocs) else None
    stats["rocs_max"] = round(float(rocs.max()), 3) if rocs is not None and len(rocs) else None
    return stats


def chemistry_stats(canonicals: pd.Series) -> dict[str, Any]:
    """Medians and distinct Murcko scaffold concentration over one arm's unique valid molecules."""
    unique = [c for c in canonicals.fillna("").astype(str).unique() if c]
    described = [d for d in (_describe(c) for c in unique) if d is not None]
    if not described:
        return {"hac_median": None, "mw_median": None, "scaffolds": 0, "scaffold_top": None}
    hac = np.array([d[0] for d in described], dtype=float)
    scaffold_counts = pd.Series([d[2] for d in described if d[2]], dtype=str).value_counts()
    return {
        "hac_median": round(float(np.median(hac)), 1),
        "mw_median": round(float(np.median([d[1] for d in described])), 1),
        "scaffolds": int(scaffold_counts.size),
        "scaffold_top": round(float(scaffold_counts.iloc[0]) / len(described), 4)
        if scaffold_counts.size
        else None,
    }


def _top_molecules(
    frame: pd.DataFrame, rocs_column: str | None, scale: float, count: int
) -> list[dict[str, Any]]:
    """The most repeated molecules of an arm, with each one's best ROCS."""
    if "Canonical" not in frame.columns or not len(frame):
        return []
    valid = frame[_numeric(frame, "Valid").fillna(0) == 1].copy()
    valid["_canonical"] = valid["Canonical"].fillna("")
    repeats = valid["_canonical"].value_counts()
    valid["_rocs"] = _numeric(valid, rocs_column or "") * scale if rocs_column else math.nan
    out: list[dict[str, Any]] = []
    for canonical, n in repeats.head(count).items():
        if not canonical:
            continue
        rows = valid.loc[valid["_canonical"] == canonical, "_rocs"].dropna()
        out.append(
            {
                "smiles": canonical,
                "count": int(n),
                "rocs": round(float(rows.max()), 3) if len(rows) else None,
            }
        )
    return out


def _best_desired_molecules(
    frame: pd.DataFrame,
    rocs_column: str | None,
    scale: float,
    count: int = 10,
    *,
    diverse_sim: float | None = LEAD_UNFOLDED_SIM_GATE,
) -> list[dict[str, Any]]:
    """Top N unique desired molecules of an arm, ranked by ROCS (unfiltered, triple-diverse)."""
    ranked = _extract_ranked_pool(frame, rocs_column, scale, desired_only=True, fallback_valid=True)
    if not ranked or count < 1:
        return []
    curated: list[tuple[str, float, dict[str, Any]]] = []
    for smi, rocs, sa_hint, qed_hint in ranked:
        cur = _curate_mol(smi, sa_stored=sa_hint, qed_stored=qed_hint)
        if cur is None:
            continue
        curated.append((smi, rocs, cur))
        if (count <= 1 or diverse_sim is None) and len(curated) >= count:
            break
    if count <= 1 or diverse_sim is None:
        return [_format_lead_card(smi, rocs, cur, include_flags=True) for smi, rocs, cur in curated[:count]]
    return _select_raw_leads(curated, count=count, diverse_sim=diverse_sim)


def _lead_molecule(
    frame: pd.DataFrame, rocs_column: str | None, scale: float
) -> dict[str, Any] | None:
    """The single best desired molecule of an arm."""
    top = _best_desired_molecules(frame, rocs_column, scale, count=1)
    return top[0] if top else None


# --------------------------------------------------------------------------------------
# Schema adapters: one run directory -> frames and axes, whichever repo it lives in
# --------------------------------------------------------------------------------------


def _rocs_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if "TanimotoCombo" in column or "TverskyCombo" in column or column == "ROCS":
            return column
    return None


def _load_current(run: Path) -> dict[str, pd.DataFrame]:
    return {
        role: read_table(run / name)
        for role, name in CURRENT_ARMS.items()
        if (run / name).is_file()
    }


def _axes(config: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized campaign axes from a run configuration."""
    return {
        key: config.get(key)
        for key in (
            "scheme",
            "prtd_distance_metric",
            "epsilon",
            "n_samples",
            "epochs",
            "patience",
            "min_epochs",
            "minimize",
            "reference_conformers",
            "max_conformers",
            "include_qed",
            "color_ff",
            "alignment_shape_weight",
            "rocs_shape_weight",
            "rocs_color_weight",
            "rocs_shape_alpha",
            "rocs_shape_beta",
            "rocs_color_alpha",
            "rocs_color_beta",
            "beta",
            "dissim_fp",
            "dissim_reward_one",
            "dissim_reward_zero",
            "dissim_threshold",
        )
    }


def _training_curve(run: Path) -> dict[str, Any]:
    """Per-epoch desired/unique/valid trajectories, downsampled for atlas sparklines."""
    columns = {"desired": "desired_ratio", "unique": "unique_ratio", "valid": "valid_ratio"}
    fit_path = run / "rl_fit.tsv"
    if not fit_path.is_file():
        return {"epochs": 0}
    frame = read_table(fit_path)
    if not len(frame):
        return {"epochs": 0}
    step = max(1, math.ceil(len(frame) / SPARK_POINTS))
    frame = frame.iloc[::step]
    curve: dict[str, Any] = {
        "epochs": int(frame["Epoch"].iloc[-1]) if "Epoch" in frame else len(frame)
    }
    for key, column in columns.items():
        if column in frame.columns:
            curve[key] = [
                round(float(v), 4) if (pd.notna(v) and math.isfinite(float(v))) else None
                for v in frame[column]
            ]
    return curve


# --------------------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------------------


def verdict(
    stop: dict[str, Any],
    prior: dict[str, Any],
    stop_chemistry: dict[str, Any],
    prior_chemistry: dict[str, Any],
    n_expected: int,
) -> dict[str, Any]:
    """Assign a triage verdict label, flags, and reasons from the stop arm and prior."""
    flags: list[str] = []
    reasons: list[str] = []

    if stop["n"] < 0.9 * max(n_expected, 1):
        return {
            "label": "incomplete",
            "flags": ["incomplete"],
            "reasons": [f"stop arm holds {stop['n']} of {n_expected} molecules"],
        }
    if n_expected < PILOT_MAX_N:
        return {
            "label": "pilot",
            "flags": ["pilot"],
            "reasons": [f"n_final={n_expected}: too few draws to measure uniqueness"],
        }

    unique = stop["unique_ratio"]
    prior_unique = prior["unique_ratio"]
    if unique is not None and unique < COLLAPSED_UNIQUE:
        flags.append("collapse")
        reasons.append(
            f"only {unique:.2f} unique molecules per draw (prior {prior_unique:.2f})"
        )
    if stop["top10_share"] is not None and stop["top10_share"] > SERIES_LOCK_TOP10:
        flags.append("series_lock")
        reasons.append(f"top-10 molecules are {stop['top10_share']:.0%} of the whole draw")
    if stop["valid_ratio"] is not None and stop["valid_ratio"] < VALIDITY_FLOOR:
        flags.append("validity_collapse")
        reasons.append(
            f"validity fell to {stop['valid_ratio']:.2f} (prior {prior['valid_ratio']:.2f})"
        )

    hac = stop_chemistry.get("hac_median")
    prior_hac = prior_chemistry.get("hac_median")
    if hac and prior_hac and hac < FRAGMENT_DRIFT_HAC * prior_hac:
        flags.append("fragment_drift")
        reasons.append(
            f"median heavy atoms {hac:.0f} vs prior {prior_hac:.0f}: reward bought with fragments"
        )

    scaf_top = stop_chemistry.get("scaffold_top")
    if scaf_top is not None and scaf_top > SCAFFOLD_LOCK_TOP1:
        flags.append("scaffold_lock")
        reasons.append(
            f"top Murcko scaffold accounts for {scaf_top:.0%} of unique valid molecules"
        )

    desired = stop["desired_ratio"]
    prior_desired = prior["desired_ratio"]
    gained = (
        desired is not None
        and prior_desired is not None
        and desired > NO_LEARNING_GAIN * max(prior_desired, 1e-9)
    )
    if unique is not None and unique >= COLLAPSED_UNIQUE and not gained:
        flags.append("no_learning")
        reasons.append(
            f"desired {desired:.2f} barely moved from the prior's {prior_desired:.2f}"
            if desired is not None and prior_desired is not None
            else "desired ratio never left the prior's neighbourhood"
        )

    if "collapse" in flags or "series_lock" in flags or "validity_collapse" in flags:
        label = "collapsed"
    elif (
        (unique is not None and unique < CONCENTRATED_UNIQUE)
        or "fragment_drift" in flags
        or "scaffold_lock" in flags
    ):
        label = "concentrated"
        if unique is not None and unique < CONCENTRATED_UNIQUE:
            reasons.append(
                f"unique {unique:.2f} of the prior's {prior_unique:.2f}: partially concentrated"
            )
    elif "no_learning" in flags:
        label = "unlearned"
    else:
        label = "clean"
    return {"label": label, "flags": flags, "reasons": reasons}


# --------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------


def _diversity_version() -> int:
    try:
        from _david.code.analysis.diversity import DIVERSITY_VERSION

        return int(DIVERSITY_VERSION)
    except Exception:
        return 0


def _collapse_sources(run: Path) -> dict[str, list[int]]:
    """Size + integer-second mtime fingerprints of every file :func:`scan_run` depends on."""
    names = [
        "manifest.json",
        "config.json",
        "rl_fit.tsv",
        "run.log",
        "cache_stats/diversity.json",
        *CURRENT_ARMS.values(),
    ]
    out: dict[str, list[int]] = {}
    for rel in names:
        path = run / rel
        if path.is_file():
            st = path.stat()
            out[rel] = [int(st.st_size), int(st.st_mtime)]
        else:
            out[rel] = [-1, -1]
    return out


_RETIRED_DIV_KEYS = frozenset(
    {
        "internal_diversity",
        "scaffold_internal_diversity",
        "sidechain_internal_diversity",
        "effective_desired_yield",
        "nn_sim_p50",
        "nn_sim_p90",
        "nn_sim_max",
        "near_dup_rate",
        "min_sim",
        "novelty_rate",
        "prior_echo_rate",
        "series_score",
        "clean_true_hop_butina",
        "wetlab_near_hits",
        "cross",
        "prior_sim_p50",
        "rotb_gt3_pct",
    }
)


def _strip_retired_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``d`` with retired diversity/medchem keys removed."""
    return {
        k: v
        for k, v in d.items()
        if "circles" not in k and k not in _RETIRED_DIV_KEYS
    }


def _strip_retired_diversity(div: dict[str, Any]) -> dict[str, Any]:
    """Strip retired keys recursively from a run's ``diversity`` dict and its ``arms`` subdicts."""
    cleaned = _strip_retired_dict(div)
    arms = cleaned.get("arms")
    if isinstance(arms, dict):
        cleaned["arms"] = {
            arm_name: (_strip_retired_dict(arm_val) if isinstance(arm_val, dict) else arm_val)
            for arm_name, arm_val in arms.items()
        }
    return cleaned


def _load_collapse_cache(run: Path) -> dict[str, Any] | None:
    cache = run / "cache_stats" / "collapse_run.json"
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    record = data.get("record")
    if not isinstance(record, dict):
        return None

    # Fast read-through for frozen archived runs (version >= 9): avoids hours of recomputing
    # Butina/t-SNE across 368 historical MMFF94s / ETKDG_mmff_ref / wave1 runs while stripping
    # all retired metric keys so they never enter collapse_scan.json or Atlas v2.
    if "archive" in run.parts and int(data.get("version") or 0) >= 9:
        cfg_file = run / "config.json"
        if cfg_file.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg_raw, dict):
                    fresh_axes = _axes(cfg_raw)
                    cur_axes = record.get("axes")
                    if not isinstance(cur_axes, dict):
                        record["axes"] = fresh_axes
                    else:
                        for ak, av in fresh_axes.items():
                            if av is not None and cur_axes.get(ak) is None:
                                cur_axes[ak] = av
        div = record.get("diversity")
        if isinstance(div, dict):
            record["diversity"] = _strip_retired_diversity(div)
        else:
            record["diversity"] = {}
        if isinstance(record.get("medchem"), dict):
            record["medchem"] = _strip_retired_dict(record["medchem"])
        div_cache = run / "cache_stats" / "diversity.json"
        if div_cache.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                raw_prof = json.loads(div_cache.read_text(encoding="utf-8"))
                if isinstance(raw_prof, dict):
                    clean_prof = _strip_retired_diversity(raw_prof)
                    prof_ver = int(raw_prof.get("version") or 0)
                    rec_stop_div = (record["diversity"].get("arms") or {}).get("stop") or {}
                    prefer_fresh = prof_ver >= 9 and rec_stop_div.get("butina_desired") is None
                    for key in ("arms", "thumb"):
                        if clean_prof.get(key) and (prefer_fresh or not record["diversity"].get(key)):
                            record["diversity"][key] = clean_prof[key]
        return record

    if (
        data.get("version") != COLLAPSE_CACHE_VERSION
        or data.get("diversity_version") != _diversity_version()
    ):
        return None
    if data.get("sources") != _collapse_sources(run):
        return None
    return record


def _save_collapse_cache(run: Path, record: dict[str, Any]) -> None:
    payload = {
        "version": COLLAPSE_CACHE_VERSION,
        "diversity_version": _diversity_version(),
        "sources": _collapse_sources(run),
        "record": record,
    }
    with contextlib.suppress(OSError):
        atomic_write_text(run / "cache_stats" / "collapse_run.json", json.dumps(payload))


def _diversity_summary(
    run: Path, arms: dict[str, Any], n_expected: int
) -> dict[str, Any]:
    """Attach chemical-diversity metrics for ``run``, computing & caching implicitly if missing."""
    try:
        from _david.code.analysis.diversity import ensure_profile, load_profile

        profile = (
            ensure_profile(run)
            if arms.get("stop") and arms.get("prior")
            else load_profile(run)
        )
    except Exception:  # a missing/unreadable arm is not a scan failure
        return {}
    if not profile:
        return {}

    stop_div = (profile.get("arms") or {}).get("stop") or {}
    prior_div = (profile.get("arms") or {}).get("prior") or {}
    summary: dict[str, Any] = {
        "effective_molecules": stop_div.get("effective_molecules"),
        "prior_effective_molecules": prior_div.get("effective_molecules"),
        "effective_scaffolds": stop_div.get("effective_scaffolds"),
        "prior_effective_scaffolds": prior_div.get("effective_scaffolds"),
        "butina_all": stop_div.get("butina_all"),
        "butina_desired": stop_div.get("butina_desired"),
        "butina_series_desired": stop_div.get("butina_series_desired"),
        "butina_top1_share_desired": stop_div.get("butina_top1_share_desired"),
        "prior_butina_all": prior_div.get("butina_all"),
        "prior_butina_desired": prior_div.get("butina_desired"),
        "butina_unfolded_all": stop_div.get("butina_unfolded_all"),
        "butina_unfolded_desired": stop_div.get("butina_unfolded_desired"),
        "prior_butina_unfolded_all": prior_div.get("butina_unfolded_all"),
        "prior_butina_unfolded_desired": prior_div.get("butina_unfolded_desired"),
        "scaffold_butina_all": stop_div.get("scaffold_butina_all"),
        "scaffold_butina_desired": stop_div.get("scaffold_butina_desired"),
        "prior_scaffold_butina_all": prior_div.get("scaffold_butina_all"),
        "prior_scaffold_butina_desired": prior_div.get("scaffold_butina_desired"),
        "scaffolds_desired": stop_div.get("scaffolds_desired"),
        "csk_all": stop_div.get("csk_all"),
        "csk_desired": stop_div.get("csk_desired"),
        "prior_csk_desired": prior_div.get("csk_desired"),
        "sed_murcko": stop_div.get("sed_murcko"),
        "sed_csk": stop_div.get("sed_csk"),
        "sed_murcko_desired": stop_div.get("sed_murcko_desired"),
        "sed_csk_desired": stop_div.get("sed_csk_desired"),
        "prior_sed_murcko": prior_div.get("sed_murcko"),
        "prior_sed_csk": prior_div.get("sed_csk"),
        "scaffold_entropy_ratio": stop_div.get("scaffold_entropy_ratio"),
    }
    _ = n_expected
    for key in ("thumb", "arms"):
        if profile.get(key):
            summary[key] = profile[key]
    return summary


def _load_training_summary(run: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    summary = manifest.get("summary") or (manifest.get("config") or {}).get("summary") or {}
    if not summary and (run / "run.log").is_file():
        try:
            for line in (run / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
                if "training summary:" in line:
                    return ast.literal_eval(line.split("training summary: ", 1)[1].strip())
        except Exception:
            return {}
    return summary


def scan_run(run: Path, *, use_cache: bool = True) -> dict[str, Any] | None:
    """Compute every collapse/diversity/curve statistic for one run directory."""
    if use_cache:
        cached = _load_collapse_cache(run)
        if cached is not None:
            return cached
    manifest_path = run / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    config: dict[str, Any] = {}
    config_path = run / "config.json"
    if config_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            config = json.loads(config_path.read_text(encoding="utf-8"))
    if not config:
        config = manifest.get("config") or {}
    if not config:
        return None

    frames = _load_current(run)
    arm_scales: dict[str, float] = {}
    n_expected = int(config.get("n_final") or config.get("n_eval_samples") or 5000)
    arms: dict[str, Any] = {}
    for role in ARM_ROLES:
        frame = frames.get(role)
        if frame is None or not len(frame):
            arms[role] = None
            continue
        rocs_col = _rocs_column(frame)
        arm_scale = frame_rocs_scale(frame, rocs_col, config)
        arm_scales[role] = arm_scale
        arms[role] = arm_stats(frame, rocs_col, arm_scale)

    stop_chemistry: dict[str, Any] = {}
    prior_chemistry: dict[str, Any] = {}
    if arms.get("stop") and arms.get("prior"):
        for role in ("stop", "prior"):
            frame = frames[role]
            valid = frame[_numeric(frame, "Valid").fillna(0) == 1]
            column = "Canonical" if "Canonical" in frame.columns else "Canonical_SMILES"
            canonicals = valid[column].dropna().astype(str)
            canonicals = canonicals[canonicals != ""].drop_duplicates()
            chem = chemistry_stats(canonicals)
            if role == "stop":
                stop_chemistry = chem
            else:
                prior_chemistry = chem

    judged = arms.get("stop") or {"n": 0}
    result = verdict(
        judged, arms.get("prior") or {"n": 0}, stop_chemistry, prior_chemistry, n_expected
    )
    diversity_summary = _diversity_summary(run, arms, n_expected)

    hac = stop_chemistry.get("hac_median")
    hac_prior = prior_chemistry.get("hac_median")
    curve = _training_curve(run)
    summary = _load_training_summary(run, manifest)

    stop_epoch = summary.get("desired_ratio_freeze_epoch")
    best_desired_epoch = summary.get("best_desired_ratio_epoch")
    gmean_epoch = summary.get("best_avg_gmean_epoch")
    desired_frozen = summary.get("desired_ratio_frozen")

    if best_desired_epoch is None and curve.get("desired"):
        des_list = curve["desired"]
        if des_list:
            best_desired_epoch = max(range(len(des_list)), key=lambda i: des_list[i]) + 1
    if stop_epoch is None:
        stop_epoch = (
            summary.get("epochs_run") or curve.get("epochs") or len(curve.get("desired") or [])
        )

    curve["stop_epoch"] = stop_epoch
    curve["best_desired_epoch"] = best_desired_epoch
    curve["gmean_epoch"] = gmean_epoch
    curve["desired_frozen"] = desired_frozen

    record: dict[str, Any] = {
        "run": run.name,
        "label": run.name,
        "repo": "current",
        "legacy": False,
        "state": manifest.get("state", "unknown"),
        "axes": _axes(config),
        "family": "ROCS+SA+QED" if config.get("include_qed") else "ROCS+SA",
        "hours": round(manifest["elapsed_seconds"] / 3600, 1)
        if manifest.get("elapsed_seconds") is not None
        else None,
        "epochs_run": summary.get("epochs_run") or curve.get("epochs"),
        "n_expected": n_expected,
        "arms": arms,
        "chemistry": {"stop": stop_chemistry, "prior": prior_chemistry},
        "diversity": diversity_summary,
        "hac_drift": round(hac - hac_prior, 1) if hac and hac_prior else None,
        "postpeak_decay": round(arms["best"]["unique_ratio"] - arms["stop"]["unique_ratio"], 4)
        if arms.get("best") and arms.get("stop") and arms["best"]["unique_ratio"] is not None
        else None,
        "curve": curve,
        "stop_epoch": stop_epoch,
        "best_desired_epoch": best_desired_epoch,
        "gmean_epoch": gmean_epoch,
        "desired_frozen": desired_frozen,
        "verdict": result["label"],
        "flags": result["flags"],
        "reasons": result["reasons"],
    }

    stop_frame = frames.get("stop")
    if stop_frame is not None and len(stop_frame):
        stop_scale = arm_scales.get("stop", 1.0)
        rocs_col = _rocs_column(stop_frame)
        if result["label"] == "collapsed":
            record["repeats"] = _top_molecules(stop_frame, rocs_col, stop_scale, 3)
        curation = _curate_stop_arm(stop_frame, rocs_col, stop_scale)
        record["medchem"] = curation["medchem"]
        record["best_clean"] = curation["best_clean"]
        record["best_desired"] = curation["best_desired"]
        record["scaffolds_top"] = curation["scaffolds_top"]
        record["clean_scaf_bag"] = curation["clean_scaf_bag"]
        if curation["best_clean"]:
            record["lead"] = curation["best_clean"][0]
        elif curation["best_desired"]:
            record["lead"] = curation["best_desired"][0]

    if use_cache:
        _save_collapse_cache(run, record)
    return record


def missing_arms(run: Path, record: dict[str, Any]) -> list[str]:
    """Return missing stop-arm table filenames that a killed run still owes."""
    name = "final_desired_ratio_at_stop.tsv"
    if record["arms"].get("stop") is None or not arm_is_complete(run / name, record["n_expected"]):
        return [name]
    return []


# --------------------------------------------------------------------------------------
# Many runs: payload and highlights
# --------------------------------------------------------------------------------------


def _frontier(records: list[dict[str, Any]]) -> list[str]:
    """Runs not dominated on ``(desired, unique)`` per objective family among full-scale runs."""
    scored = [
        r
        for r in records
        if r["arms"].get("stop")
        and r["arms"]["stop"]["desired_ratio"] is not None
        and r["arms"]["stop"]["unique_ratio"] is not None
        and r["verdict"] not in ("pilot", "incomplete")
    ]
    if not scored:
        return []
    out: list[str] = []
    for include_qed in (False, True):
        group = [
            r for r in scored if bool((r.get("axes") or {}).get("include_qed")) == include_qed
        ]
        if not group:
            continue
        points = np.array(
            [
                [r["arms"]["stop"]["desired_ratio"], r["arms"]["stop"]["unique_ratio"]]
                for r in group
            ]
        )
        mask = pareto_mask(points)
        out.extend(r["run"] for r, on in zip(group, mask, strict=True) if on)
    return out


def _scan_run_worker(args: tuple[Path, bool]) -> tuple[Path, dict[str, Any] | None]:
    """Top-level picklable worker for parallel :func:`build`."""
    run, use_cache = args
    return run, scan_run(run, use_cache=use_cache)


def build(
    roots: list[Path],
    out: Path | None = None,
    since: str = SINCE,
    *,
    use_cache: bool = True,
    workers: int | None = None,
    include_archive: bool = False,
) -> Path:
    """Scan ``roots`` and write ``collapse_scan.json`` and ``collapse_scan.tsv``."""
    candidates: list[Path] = []
    for root in roots:
        if not root.is_dir():
            logger.warning(f"root {root} does not exist; skipping")
            continue
        candidates.extend(iter_run_dirs(root, include_archive=include_archive))

    chosen_dirs: dict[str, Path] = {}
    for run in sorted(candidates, key=lambda p: ("pilots_and_other" in p.parts, str(p))):
        chosen_dirs.setdefault(run.name, run)

    to_scan: list[Path] = []
    for run in sorted(chosen_dirs.values(), key=lambda p: (p.name, str(p))):
        date = run_date(run.name)
        if date is not None and date < since:
            continue
        to_scan.append(run)

    n_workers = min(4, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    if n_workers <= 1 or len(to_scan) <= 2:
        scanned = [(run, scan_run(run, use_cache=use_cache)) for run in to_scan]
    else:
        scanned = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for done, item in enumerate(
                pool.map(_scan_run_worker, [(run, use_cache) for run in to_scan]), start=1
            ):
                scanned.append(item)
                if done % 25 == 0 or done == len(to_scan):
                    logger.info(f"collapse scan progress: {done}/{len(to_scan)} runs")

    records: list[dict[str, Any]] = []
    for run, record in scanned:
        if record is None:
            logger.warning(f"{run.name}: no usable manifest; skipped")
            continue
        if record["state"] not in ("complete", "running"):
            record["missing"] = missing_arms(run, record)
        records.append(record)

    if not records:
        hint = " (pass --include-archive to include archived runs)" if not include_archive else ""
        raise SystemExit(f"no runs with a readable manifest under the given roots{hint}")

    frontier = set(_frontier(records))
    for record in records:
        record["frontier"] = record["run"] in frontier

    counts: dict[str, int] = {}
    for record in records:
        counts[record["verdict"]] = counts.get(record["verdict"], 0) + 1
    rebuildable = [r for r in records if r.get("missing")]

    payload = {
        "generated": datetime.now().isoformat(" ", "seconds"),
        "roots": [str(root) for root in roots],
        "since": since,
        "include_archive": bool(include_archive),
        "runs": records,
        "counts": counts,
        "totals": {
            "runs": len(records),
            "complete": sum(1 for r in records if r["state"] == "complete"),
            "killed": sum(1 for r in records if r["state"] != "complete"),
            "rebuildable": len(rebuildable),
            "frontier": len(frontier),
        },
    }

    target = out if out is not None and out.suffix == "" else (out.parent if out else roots[0])
    target.mkdir(parents=True, exist_ok=True)
    scan_path = target / "collapse_scan.json"
    atomic_write_text(scan_path, json.dumps(payload, indent=1))
    _write_tsv(payload, target / "collapse_scan.tsv")
    logger.info(f"wrote {scan_path} ({len(records)} runs)")
    return scan_path


def _write_tsv(payload: dict[str, Any], path: Path) -> None:
    """Write one flat summary row per run for spreadsheet/pandas inspection."""
    rows = []
    for r in payload["runs"]:
        stop = r["arms"].get("stop") or {}
        div = r.get("diversity") or {}
        mc = r.get("medchem") or {}
        rows.append(
            {
                "run": r["run"],
                "repo": r["repo"],
                "state": r["state"],
                "verdict": r["verdict"],
                "flags": ";".join(r["flags"]),
                "frontier": r["frontier"],
                **{f"axis_{k}": v for k, v in r["axes"].items()},
                "family": r["family"],
                "epochs": r["epochs_run"],
                "hours": r["hours"],
                "unique": stop.get("unique_ratio"),
                "top10": stop.get("top10_share"),
                "desired": stop.get("desired_ratio"),
                "valid": stop.get("valid_ratio"),
                "rocs_median": stop.get("rocs_median"),
                "rocs_max": stop.get("rocs_max"),
                "hac_median": (r["chemistry"].get("stop") or {}).get("hac_median"),
                "hac_drift": r["hac_drift"],
                "postpeak_decay": r["postpeak_decay"],
                "unique_prior": (r["arms"].get("prior") or {}).get("unique_ratio"),
                "desired_prior": (r["arms"].get("prior") or {}).get("desired_ratio"),
                "eff_molecules": div.get("effective_molecules"),
                "eff_scaffolds": div.get("effective_scaffolds"),
                "butina_desired": div.get("butina_desired"),
                "butina_all": div.get("butina_all"),
                "butina_series_desired": div.get("butina_series_desired"),
                "butina_top1_share_desired": div.get("butina_top1_share_desired"),
                "butina_desired_prior": div.get("prior_butina_desired"),
                "butina_all_prior": div.get("prior_butina_all"),
                "butina_unfolded_desired": div.get("butina_unfolded_desired"),
                "butina_unfolded_all": div.get("butina_unfolded_all"),
                "scaffold_butina_desired": div.get("scaffold_butina_desired"),
                "scaffold_butina_all": div.get("scaffold_butina_all"),
                "scaffolds_desired": div.get("scaffolds_desired"),
                "csk_all": div.get("csk_all"),
                "csk_desired": div.get("csk_desired"),
                "sed_murcko": div.get("sed_murcko"),
                "sed_csk": div.get("sed_csk"),
                "sed_murcko_desired": div.get("sed_murcko_desired"),
                "sed_csk_desired": div.get("sed_csk_desired"),
                "scaffold_entropy": div.get("scaffold_entropy_ratio"),
                "n_desired_unique": mc.get("n_desired_unique"),
                "qed_median": mc.get("qed_median"),
                "sa_median": mc.get("sa_median"),
            }
        )
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


# --------------------------------------------------------------------------------------
# Depictions (shared with atlas_v2)
# --------------------------------------------------------------------------------------


def _depict(smiles: str) -> str:
    """Render ``smiles`` as an inline SVG snippet (empty string on parse failure)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    drawer = Draw.rdMolDraw2D.MolDraw2DSVG(200, 150)
    drawer.drawOptions().clearBackground = False
    Draw.rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>", "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=None,
        help="run directories to scan (default: this repo's output)",
    )
    parser.add_argument(
        "--run",
        action="append",
        type=Path,
        default=None,
        help="scan and cache only these specific run director(y/ies) into cache_stats/collapse_run.json",
    )
    parser.add_argument(
        "--since",
        default=SINCE,
        metavar="YYYYMMDD",
        help=f"count only runs from this date onwards (default: {SINCE})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "_david" / "results" / "run_audit",
        help="directory for collapse_scan.{json,tsv} (default: _david/results/run_audit)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass per-run cache_stats/collapse_run.json and recompute from tables",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="parallel worker processes for scanning runs (default: min(4, cpu_count))",
    )
    parser.add_argument(
        "--include-archive",
        action="store_true",
        help="include archived legacy/MMFF94s runs under output/archive/",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.run:
        failed = 0
        for raw_path in args.run:
            resolved = raw_path.resolve()
            rec = scan_run(resolved, use_cache=not args.no_cache)
            if rec is None:
                logger.warning(f"{resolved.name}: no usable manifest; skipped")
                failed += 1
            else:
                logger.info(f"{resolved.name}: cached collapse_run.json (verdict={rec['verdict']})")
        return 1 if failed else 0

    roots = args.roots or [PROJECT_ROOT / "_david" / "output"]
    scan_path = build(
        roots,
        out=args.out,
        since=args.since,
        use_cache=not args.no_cache,
        workers=args.workers,
        include_archive=args.include_archive,
    )
    print(f"scan data: {scan_path}")
    print(f"scan table: {scan_path.with_suffix('.tsv')}")
    print("atlas: python -m _david.code.analysis.atlas_v2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
