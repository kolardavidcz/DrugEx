"""4-part #Circles & #Scaffold-Circles hyperparameter calibration audit + full 285-run sweep.

Calibrates whole-molecule and scaffold-level sphere-exclusion diversity (#Circles) across:
  - Part 1: External ground-truth calibration (Papyrus prior null + bit-collision inflation,
            Brancale/Williams 105 wet-lab NMNAT2 analog series, in-domain same-Murcko / same-fused-core
            vs. disjoint-scaffold pairs) -> ROC-AUC and Youden's J optimal Tc*.
  - Part 2: Model-ranking sensitivity & K=4 vs. K=1 trap separation across FLAGSHIP_PRESET + 6
            multi-seed PRCD/PRTD runs (Kendall tau / Spearman rho stability matrices).
  - Part 3: Greedy packing order sensitivity (ROCS-descending vs. 20 random permutations vs. ascending).
  - Stage 2 (--all-runs): Full calibrated #Circles + #Scaffold-Circles sweep across all complete runs
            in ``_david/output/`` (both Mode A unfiltered desired and Mode B MedChem-clean desired).

Usage:
    $HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.circles_calibration_audit --stage1-only
    $HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.circles_calibration_audit --all-runs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import kendalltau, spearmanr

from _david.code.analysis.metrics import (
    _fused_bicyclic_cores,
    max_consecutive_rotatable_bonds,
    medchem_flags,
    sphere_exclusion_clusters,
)
from _david.code.analysis.scorecard import FLAGSHIP_PRESET
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.provenance import STOP_ARM, iter_run_dirs

RDLogger.DisableLog("rdApp.*")

OUTPUT_ROOT = PROJECT_ROOT / "_david" / "output"
ANALOG_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
STUDY_DIR = PROJECT_ROOT / "_david" / "studies" / "diversity_audit" / "circles_calibration"

SEED = 42
MULTISEED_EXTRAS: tuple[tuple[str, str, str, str], ...] = (
    ("PRCD fdef MMFF94s K4 s43", "20261204_1909_p_m1e10r4c20q1_s43", f"final_{STOP_ARM}.tsv", "multiseed_prcd"),
    ("PRCD fdef MMFF94s K4 s44", "20261204_1909_p_m1e10r4c20q1_s44", f"final_{STOP_ARM}.tsv", "multiseed_prcd"),
    ("PRCD fdef MMFF94s K4 s45", "20261204_1909_p_m1e10r4c20q1_s45", f"final_{STOP_ARM}.tsv", "multiseed_prcd"),
    ("PRTD(min) fdef MMFF94s K4 s42", "20261204_1920_t_m1e10r4c20q1_s42", f"final_{STOP_ARM}.tsv", "multiseed_prtd"),
    ("PRTD(min) fdef MMFF94s K4 s43", "20261204_1920_t_m1e10r4c20q1_s43", f"final_{STOP_ARM}.tsv", "multiseed_prtd"),
    ("PRTD(min) fdef MMFF94s K4 s44", "20261204_1920_t_m1e10r4c20q1_s44", f"final_{STOP_ARM}.tsv", "multiseed_prtd"),
)

# Fingerprint generators (process-local singletons)
_GEN_ECFP4_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_GEN_ECFP4_UNFOLD = rdFingerprintGenerator.GetMorganGenerator(radius=2)
_GEN_ECFP6_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_GEN_FCFP4_2048 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)

FP_NAMES: tuple[str, ...] = (
    "ecfp4_2048",
    "ecfp4_unfold_bin",
    "ecfp4_unfold_cnt",
    "ecfp6_2048",
    "fcfp4_2048",
    "murcko_2048",
    "murcko_unfold_bin",
    "genmurcko_2048",
)


def _murcko_pair(mol: Chem.Mol) -> tuple[str, str, Chem.Mol | None, Chem.Mol | None]:
    """Return ``(bm_smiles, gen_smiles, bm_mol, gen_mol)``; empty strings/None for acyclic mols."""
    try:
        bm = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return "", "", None, None
    if bm is None or bm.GetNumAtoms() == 0:
        return "", "", None, None
    bm_smi = Chem.MolToSmiles(bm)
    try:
        gen = MurckoScaffold.MakeScaffoldGeneric(bm)
        gen_smi = Chem.MolToSmiles(gen) if gen is not None and gen.GetNumAtoms() > 0 else ""
    except Exception:
        gen, gen_smi = None, ""
    return bm_smi, gen_smi, bm, gen


def _compute_fp_bundle(mol: Chem.Mol) -> dict[str, Any]:
    """Compute all 8 fingerprint representations + scaffold strings for one molecule."""
    bm_smi, gen_smi, bm_mol, gen_mol = _murcko_pair(mol)
    return {
        "ecfp4_2048": _GEN_ECFP4_2048.GetFingerprint(mol),
        "ecfp4_unfold_bin": _GEN_ECFP4_UNFOLD.GetSparseFingerprint(mol),
        "ecfp4_unfold_cnt": _GEN_ECFP4_UNFOLD.GetSparseCountFingerprint(mol),
        "ecfp6_2048": _GEN_ECFP6_2048.GetFingerprint(mol),
        "fcfp4_2048": _GEN_FCFP4_2048.GetFingerprint(mol),
        "murcko_2048": _GEN_ECFP4_2048.GetFingerprint(bm_mol) if bm_mol is not None else None,
        "murcko_unfold_bin": (
            _GEN_ECFP4_UNFOLD.GetSparseFingerprint(bm_mol) if bm_mol is not None else None
        ),
        "genmurcko_2048": (
            _GEN_ECFP4_2048.GetFingerprint(gen_mol) if gen_mol is not None else None
        ),
        "bm_smi": bm_smi,
        "gen_smi": gen_smi,
    }


def _pair_sim(fp_a: Any, fp_b: Any) -> float:
    if fp_a is None or fp_b is None:
        return math.nan
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def _roc_auc_and_best_cut(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    """Exact Mann-Whitney ROC-AUC + Youden's J and F1 threshold sweep across [0.05, 0.85]."""
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return {"n_pos": len(pos), "n_neg": len(neg), "auc": math.nan}

    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    # Average ranks for ties
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    u = float(ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0)
    auc = u / (len(pos) * len(neg))

    grid = np.round(np.arange(0.05, 0.851, 0.025), 4)
    best_j = (-1.0, 0.0, 0.0, 0.0)
    best_f1 = (-1.0, 0.0, 0.0, 0.0)
    by_cut: dict[str, dict[str, float]] = {}
    for tc in grid:
        tpr = float((pos >= tc).mean())
        fpr = float((neg >= tc).mean())
        j_val = tpr - fpr
        tp = float((pos >= tc).sum())
        fp = float((neg >= tc).sum())
        fn = float((pos < tc).sum())
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        if j_val > best_j[0]:
            best_j = (j_val, float(tc), tpr, fpr)
        if f1 > best_f1[0]:
            best_f1 = (f1, float(tc), tpr, fpr)
        if tc in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70):
            by_cut[f"{tc:.2f}"] = {
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
                "youden_j": round(j_val, 4),
            }

    return {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "pos_median": round(float(np.median(pos)), 4),
        "neg_median": round(float(np.median(neg)), 4),
        "auc": round(float(auc), 4),
        "best_youden_tc": round(best_j[1], 3),
        "best_youden_j": round(best_j[0], 4),
        "best_youden_tpr": round(best_j[2], 4),
        "best_youden_fpr": round(best_j[3], 4),
        "best_f1_tc": round(best_f1[1], 3),
        "best_f1": round(best_f1[0], 4),
        "at_cuts": by_cut,
    }


def _load_arm_unique(arm_tsv: Path, *, desired_only: bool = True) -> pd.DataFrame:
    """Load unique valid (and optionally desired) molecules ordered by ROCS descending."""
    df = pd.read_csv(arm_tsv, sep="\t")
    rocs_col = next((c for c in df.columns if "TanimotoCombo" in c), None)
    v = df[df["Valid"] == 1].copy() if "Valid" in df.columns else df.copy()
    if rocs_col is not None:
        v["_rocs"] = pd.to_numeric(v[rocs_col], errors="coerce").fillna(0.0)
        if len(v) and v["_rocs"].max() <= 1.01:
            v["_rocs"] *= 2.0
    else:
        v["_rocs"] = 0.0
    v["_des"] = (
        pd.to_numeric(v["Desired"], errors="coerce").fillna(0).astype(int)
        if "Desired" in v.columns
        else 1
    )
    col = "Canonical" if "Canonical" in v.columns else "SMILES"
    v = v.dropna(subset=[col])
    v[col] = v[col].astype(str)
    v = v.sort_values(["_rocs", "_des"], ascending=[False, False]).drop_duplicates(subset=[col])
    if desired_only:
        v = v[v["_des"] == 1]
    return v.rename(columns={col: "canonical"}).reset_index(drop=True)


def _unique_scaffold_fps_ordered(
    bundles: Sequence[dict[str, Any]], smi_key: str, fp_key: str
) -> list[Any]:
    """Deduplicate non-empty scaffolds keeping first-seen (highest-ROCS) order."""
    seen: set[str] = set()
    fps: list[Any] = []
    for b in bundles:
        scaf = b[smi_key]
        if not scaf or scaf in seen:
            continue
        fp = b[fp_key]
        if fp is None:
            continue
        seen.add(scaf)
        fps.append(fp)
    return fps


def _run_part1_ground_truth(run_map: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Part 1: Papyrus null + bit-collision inflation, Brancale wet-lab analogs, and RL same-core calibration."""
    rng = np.random.default_rng(SEED)
    print("[Part 1] Computing Papyrus prior null & bit-collision inflation...", flush=True)
    prior_df = _load_arm_unique(run_map["20261111_0443_p_m1e10r4c20q1"] / "prior.tsv", desired_only=False)
    prior_mols = [m for s in prior_df["canonical"] if (m := Chem.MolFromSmiles(s)) is not None]
    prior_bundles = [_compute_fp_bundle(m) for m in prior_mols]
    n_pri = len(prior_bundles)

    n_pairs = 50_000
    idx_a = rng.integers(0, n_pri, size=n_pairs)
    idx_b = rng.integers(0, n_pri - 1, size=n_pairs)
    idx_b = np.where(idx_b >= idx_a, idx_b + 1, idx_b)

    null_rows: list[dict[str, Any]] = []
    null_arrays: dict[str, np.ndarray] = {}
    for fp_name in FP_NAMES:
        vals = np.array(
            [_pair_sim(prior_bundles[a][fp_name], prior_bundles[b][fp_name]) for a, b in zip(idx_a, idx_b)],
            dtype=float,
        )
        valid = vals[np.isfinite(vals)]
        null_arrays[fp_name] = valid
        null_rows.append(
            {
                "fp": fp_name,
                "n_pairs": int(len(valid)),
                "mean": round(float(valid.mean()), 4),
                "p50": round(float(np.percentile(valid, 50)), 4),
                "p90": round(float(np.percentile(valid, 90)), 4),
                "p95": round(float(np.percentile(valid, 95)), 4),
                "p99": round(float(np.percentile(valid, 99)), 4),
                "p999": round(float(np.percentile(valid, 99.9)), 4),
            }
        )

    # Bit-collision inflation: folded 2048 vs unfolded binary on identical pairs
    f_vals = np.array(
        [_pair_sim(prior_bundles[a]["ecfp4_2048"], prior_bundles[b]["ecfp4_2048"]) for a, b in zip(idx_a, idx_b)],
        dtype=float,
    )
    u_vals = np.array(
        [
            _pair_sim(prior_bundles[a]["ecfp4_unfold_bin"], prior_bundles[b]["ecfp4_unfold_bin"])
            for a, b in zip(idx_a, idx_b)
        ],
        dtype=float,
    )
    coll_diff = f_vals - u_vals
    collision_stats = {
        "n_pairs": int(n_pairs),
        "mean_folded_minus_unfolded": round(float(coll_diff.mean()), 5),
        "p95_diff": round(float(np.percentile(coll_diff, 95)), 5),
        "p99_diff": round(float(np.percentile(coll_diff, 99)), 5),
        "max_diff": round(float(coll_diff.max()), 5),
        "pct_folded_gt_unfolded": round(float(100.0 * (coll_diff > 1e-9).mean()), 2),
    }

    # Benchmark B: Brancale/Williams 105 wet-lab NMNAT2 compounds labeled by scaffold_family
    print("[Part 1] Evaluating Brancale/Williams 105 wet-lab NMNAT2 analog series...", flush=True)
    adf = pd.read_csv(ANALOG_TSV, sep="\t")
    a_mols: list[Chem.Mol] = []
    a_fams: list[str] = []
    for _, row in adf.iterrows():
        m = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if m is not None:
            a_mols.append(m)
            a_fams.append(str(row["scaffold_family"]))
    a_bundles = [_compute_fp_bundle(m) for m in a_mols]
    n_a = len(a_bundles)

    cal_rows: list[dict[str, Any]] = []
    plot_dists: dict[str, dict[str, np.ndarray]] = {}

    for fp_name in FP_NAMES:
        pos_list: list[float] = []
        neg_list: list[float] = []
        for i in range(n_a):
            for j in range(i + 1, n_a):
                s = _pair_sim(a_bundles[i][fp_name], a_bundles[j][fp_name])
                if not math.isfinite(s):
                    continue
                if a_fams[i] == a_fams[j]:
                    pos_list.append(s)
                else:
                    neg_list.append(s)
        pos_arr = np.asarray(pos_list, dtype=float)
        neg_arr = np.asarray(neg_list, dtype=float)
        stats = _roc_auc_and_best_cut(pos_arr, neg_arr)
        cal_rows.append({"benchmark": "brancale_105_scaffold_family", "fp": fp_name, **stats})
        if fp_name in ("ecfp4_2048", "ecfp4_unfold_bin", "murcko_unfold_bin", "genmurcko_2048"):
            plot_dists[f"brancale_{fp_name}"] = {"pos": pos_arr, "neg": neg_arr}

    # Benchmark C: In-domain RL hits (Flagship K=4 + K=1 trap)
    print("[Part 1] Evaluating in-domain RL same-Murcko / same-fused-core vs. disjoint-core pairs...", flush=True)
    rl_smis: list[str] = []
    seen_rl: set[str] = set()
    for tag in ("20261111_0443_p_m1e10r4c20q1", "20261111_0444_p_m1e10r1c20q1"):
        udf = _load_arm_unique(run_map[tag] / f"final_{STOP_ARM}.tsv", desired_only=True)
        for s in udf["canonical"]:
            if s not in seen_rl:
                seen_rl.add(s)
                rl_smis.append(s)
    rl_mols = [m for s in rl_smis if (m := Chem.MolFromSmiles(s)) is not None]
    rl_bundles = [_compute_fp_bundle(m) for m in rl_mols]
    rl_cores = [frozenset(_fused_bicyclic_cores(m)) for m in rl_mols]

    by_bm: dict[str, list[int]] = defaultdict(list)
    by_core: dict[str, list[int]] = defaultdict(list)
    for idx, (b, cs) in enumerate(zip(rl_bundles, rl_cores)):
        if b["bm_smi"]:
            by_bm[b["bm_smi"]].append(idx)
        for core in cs:
            by_core[core].append(idx)

    # Sample up to 15,000 same-BM pairs, 15,000 same-fused-core pairs, and 20,000 strictly disjoint pairs
    def _sample_within_groups(groups: dict[str, list[int]], max_pairs: int) -> list[tuple[int, int]]:
        multi = [g for g in groups.values() if len(g) >= 2]
        if not multi:
            return []
        weights = np.array([len(g) * (len(g) - 1) / 2.0 for g in multi], dtype=float)
        probs = weights / weights.sum()
        pairs: set[tuple[int, int]] = set()
        attempts = 0
        while len(pairs) < max_pairs and attempts < max_pairs * 8:
            attempts += 1
            g = multi[int(rng.choice(len(multi), p=probs))]
            a, b = rng.choice(g, size=2, replace=False)
            pair = (int(a), int(b)) if a < b else (int(b), int(a))
            pairs.add(pair)
        return list(pairs)

    same_bm_pairs = _sample_within_groups(by_bm, 12_000)
    same_core_pairs = _sample_within_groups(by_core, 12_000)
    # Disjoint pairs: different BM, different GenMurcko, disjoint fused cores
    disjoint_pairs: list[tuple[int, int]] = []
    n_rl = len(rl_bundles)
    while len(disjoint_pairs) < 20_000:
        a = int(rng.integers(0, n_rl))
        b = int(rng.integers(0, n_rl))
        if a == b:
            continue
        ba, bb = rl_bundles[a], rl_bundles[b]
        if not ba["bm_smi"] or not bb["bm_smi"]:
            continue
        if ba["bm_smi"] == bb["bm_smi"] or (ba["gen_smi"] and ba["gen_smi"] == bb["gen_smi"]):
            continue
        if rl_cores[a] and rl_cores[b] and not rl_cores[a].isdisjoint(rl_cores[b]):
            continue
        disjoint_pairs.append((a, b))

    for fp_name in FP_NAMES:
        neg_arr = np.array(
            [_pair_sim(rl_bundles[a][fp_name], rl_bundles[b][fp_name]) for a, b in disjoint_pairs],
            dtype=float,
        )
        # Same exact BM (evaluate on whole-molecule FPs only; scaffold FPs are trivially 1.0 for identical BM!)
        if not fp_name.startswith(("murcko_", "genmurcko_")):
            pos_bm = np.array(
                [_pair_sim(rl_bundles[a][fp_name], rl_bundles[b][fp_name]) for a, b in same_bm_pairs],
                dtype=float,
            )
            cal_rows.append(
                {
                    "benchmark": "rl_same_murcko_vs_disjoint",
                    "fp": fp_name,
                    **_roc_auc_and_best_cut(pos_bm, neg_arr),
                }
            )
            if fp_name in ("ecfp4_2048", "ecfp4_unfold_bin"):
                plot_dists[f"rl_bm_{fp_name}"] = {"pos": pos_bm, "neg": neg_arr}

        # Same fused bicyclic core (works for BOTH whole-molecule AND Murcko/GenMurcko FPs!)
        pos_core = np.array(
            [_pair_sim(rl_bundles[a][fp_name], rl_bundles[b][fp_name]) for a, b in same_core_pairs],
            dtype=float,
        )
        cal_rows.append(
            {
                "benchmark": "rl_same_fused_core_vs_disjoint",
                "fp": fp_name,
                **_roc_auc_and_best_cut(pos_core, neg_arr),
            }
        )
        if fp_name in ("ecfp4_2048", "ecfp4_unfold_bin", "murcko_unfold_bin", "genmurcko_2048"):
            plot_dists[f"rl_core_{fp_name}"] = {"pos": pos_core, "neg": neg_arr}

    null_df = pd.DataFrame(null_rows)
    cal_df = pd.DataFrame(cal_rows)
    extra = {
        "collision_stats": collision_stats,
        "null_arrays": null_arrays,
        "plot_dists": plot_dists,
    }
    return null_df, cal_df, extra


def _run_part2_and_part3(
    run_map: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Part 2 (sensitivity across 21 arms) & Part 3 (greedy order sensitivity on 6 arms)."""
    arms_spec = list(FLAGSHIP_PRESET) + list(MULTISEED_EXTRAS)
    print(f"[Part 2] Sweeping (fp, Tc) & #Scaffold-Circles across {len(arms_spec)} benchmark arms...", flush=True)

    whole_fps = ("ecfp4_2048", "ecfp4_unfold_bin", "ecfp6_2048", "fcfp4_2048")
    whole_cuts = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
    scaf_specs = (
        ("murcko_2048", "bm_smi", (0.25, 0.30, 0.40, 0.50, 0.60, 0.70)),
        ("murcko_unfold_bin", "bm_smi", (0.25, 0.30, 0.40, 0.50, 0.60, 0.70)),
        ("genmurcko_2048", "gen_smi", (0.30, 0.40, 0.50, 0.60, 0.70)),
    )

    # Cache parsed molecules across the 21 arms
    mol_cache: dict[str, tuple[dict[str, Any], bool]] = {}

    def _get_entry(smi: str) -> tuple[dict[str, Any], bool] | None:
        if smi in mol_cache:
            return mol_cache[smi]
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        fl = medchem_flags(m, include_pains_c=False)
        is_clean = (not fl["pains_ab"]) and (not fl["brenk"])
        entry = (_compute_fp_bundle(m), is_clean)
        mol_cache[smi] = entry
        return entry

    rows: list[dict[str, Any]] = []
    order_targets = {
        "20261111_0443_p_m1e10r4c20q1:final_desired_ratio_at_stop.tsv": "Flagship opt K4",
        "20261111_0444_p_m0e10r4c20q1:final_desired_ratio_at_stop.tsv": "unopt K4",
        "20261111_0444_p_m1e10r1c20q1:final_desired_ratio_at_stop.tsv": "K1 opt trap",
        "20261111_0443_p_m1e10r4c20q0:final_desired_ratio_at_stop.tsv": "noQED opt K4",
        "20261114_0353_dp_m0e05q0:final_desired_ratio_at_stop.tsv": "EGCG copy collapsed",
        "20261111_0443_p_m1e10r4c20q1:prior.tsv": "Prior (fdef MMFF94s)",
    }
    order_cache: dict[str, list[dict[str, Any]]] = {}

    for label, run_name, arm_file, group in arms_spec:
        if run_name not in run_map:
            continue
        arm_path = run_map[run_name] / arm_file
        if not arm_path.is_file():
            continue
        desired_only = arm_file != "prior.tsv"
        udf = _load_arm_unique(arm_path, desired_only=desired_only)
        all_bundles: list[dict[str, Any]] = []
        clean_bundles: list[dict[str, Any]] = []
        for smi in udf["canonical"]:
            ent = _get_entry(smi)
            if ent is None:
                continue
            b, is_clean = ent
            all_bundles.append(b)
            if is_clean:
                clean_bundles.append(b)

        key_id = f"{run_name}:{arm_file}"
        if key_id in order_targets:
            order_cache[order_targets[key_id]] = clean_bundles

        for mode_name, bundles in (("modeA_all_des", all_bundles), ("modeB_clean", clean_bundles)):
            n_mols = len(bundles)
            n_acyc = sum(1 for b in bundles if not b["bm_smi"])
            rec: dict[str, Any] = {
                "label": label,
                "run": run_name,
                "arm": arm_file,
                "group": group,
                "mode": mode_name,
                "n_mols": n_mols,
                "acyclic_pct": round(100.0 * n_acyc / max(n_mols, 1), 2),
                "unique_bm": len({b["bm_smi"] for b in bundles if b["bm_smi"]}),
                "unique_gen": len({b["gen_smi"] for b in bundles if b["gen_smi"]}),
            }
            for fp_name in whole_fps:
                fps = [b[fp_name] for b in bundles]
                for tc in whole_cuts:
                    rec[f"{fp_name}_{int(round(tc * 100)):02d}"] = len(
                        sphere_exclusion_clusters(fps, sim_threshold=tc)
                    )
            for fp_name, smi_key, cuts in scaf_specs:
                sfps = _unique_scaffold_fps_ordered(bundles, smi_key, fp_name)
                for tc in cuts:
                    rec[f"{fp_name}_{int(round(tc * 100)):02d}"] = len(
                        sphere_exclusion_clusters(sfps, sim_threshold=tc)
                    )
            rows.append(rec)

    sens_df = pd.DataFrame(rows)

    # Kendall tau rank-stability matrix on the 13 non-prior FLAGSHIP_PRESET RL arms (Mode B clean)
    mode_b = sens_df[(sens_df["mode"] == "modeB_clean") & (sens_df["group"] != "prior")].copy()
    flag_13 = mode_b[~mode_b["group"].str.startswith("multiseed_")].copy()

    metric_cols = [
        "ecfp4_2048_40",
        "ecfp4_2048_30",
        "ecfp4_2048_25",
        "ecfp4_2048_20",
        "ecfp4_unfold_bin_40",
        "ecfp4_unfold_bin_30",
        "ecfp4_unfold_bin_25",
        "ecfp6_2048_30",
        "fcfp4_2048_40",
        "unique_bm",
        "murcko_2048_40",
        "murcko_unfold_bin_40",
        "murcko_unfold_bin_50",
        "genmurcko_2048_50",
        "genmurcko_2048_60",
    ]
    tau_mat = pd.DataFrame(index=metric_cols, columns=metric_cols, dtype=float)
    rho_mat = pd.DataFrame(index=metric_cols, columns=metric_cols, dtype=float)
    for m1 in metric_cols:
        for m2 in metric_cols:
            t_val, _ = kendalltau(flag_13[m1], flag_13[m2])
            r_val, _ = spearmanr(flag_13[m1], flag_13[m2])
            tau_mat.loc[m1, m2] = round(float(t_val), 4)
            rho_mat.loc[m1, m2] = round(float(r_val), 4)

    # Trap separation & key pairwise checks
    by_run_b = mode_b.set_index("run")
    k4_opt = by_run_b.loc["20261111_0443_p_m1e10r4c20q1"]
    k4_unopt = by_run_b.loc["20261111_0444_p_m0e10r4c20q1"]
    k1_trap = by_run_b.loc["20261111_0444_p_m1e10r1c20q1"]
    egcg_col = by_run_b.loc["20261114_0353_dp_m0e05q0"]
    prcd_3 = mode_b[mode_b["run"].isin(["20261111_0443_p_m1e10r4c20q1", "20261204_1909_p_m1e10r4c20q1_s43", "20261204_1909_p_m1e10r4c20q1_s44"])]
    prtd_3 = mode_b[mode_b["run"].isin(["20261204_1920_t_m1e10r4c20q1_s42", "20261204_1920_t_m1e10r4c20q1_s43", "20261204_1920_t_m1e10r4c20q1_s44"])]

    sep_summary: dict[str, dict[str, Any]] = {}
    for m in metric_cols:
        sep_summary[m] = {
            "flagship_k4_opt": int(k4_opt[m]),
            "k4_unopt": int(k4_unopt[m]),
            "k1_trap": int(k1_trap[m]),
            "egcg_collapsed": int(egcg_col[m]),
            "ratio_k4_over_k1": round(float(k4_opt[m]) / max(float(k1_trap[m]), 1.0), 3),
            "ratio_k4_over_collapsed": round(float(k4_opt[m]) / max(float(egcg_col[m]), 1.0), 1),
            "prcd_3seed_mean": round(float(prcd_3[m].mean()), 1),
            "prtd_3seed_mean": round(float(prtd_3[m].mean()), 1),
            "unopt_beats_opt_raw": bool(k4_unopt[m] > k4_opt[m]),
            "tau_vs_ecfp4_40": float(tau_mat.loc["ecfp4_2048_40", m]),
        }

    # Part 3: Greedy packing order sensitivity (ROCS-desc vs 20 random vs ROCS-asc)
    print("[Part 3] Running greedy packing order sensitivity (20 random shuffles × 6 runs)...", flush=True)
    order_metrics = (
        ("ecfp4_2048_40", "ecfp4_2048", None, 0.40),
        ("ecfp4_2048_25", "ecfp4_2048", None, 0.25),
        ("ecfp4_unfold_bin_30", "ecfp4_unfold_bin", None, 0.30),
        ("murcko_unfold_bin_40", "murcko_unfold_bin", "bm_smi", 0.40),
        ("murcko_unfold_bin_50", "murcko_unfold_bin", "bm_smi", 0.50),
        ("genmurcko_2048_60", "genmurcko_2048", "gen_smi", 0.60),
    )
    order_rows: list[dict[str, Any]] = []
    for run_label, bundles in order_cache.items():
        for m_name, fp_key, smi_key, tc in order_metrics:
            if smi_key is None:
                fps = [b[fp_key] for b in bundles]
            else:
                fps = _unique_scaffold_fps_ordered(bundles, smi_key, fp_key)
            n_items = len(fps)
            c_desc = len(sphere_exclusion_clusters(fps, sim_threshold=tc))
            c_asc = len(sphere_exclusion_clusters(list(reversed(fps)), sim_threshold=tc))
            rand_counts: list[int] = []
            for seed_i in range(20):
                perm = np.random.default_rng(SEED + seed_i).permutation(n_items)
                rand_counts.append(
                    len(sphere_exclusion_clusters([fps[int(i)] for i in perm], sim_threshold=tc))
                )
            r_mean = float(np.mean(rand_counts))
            r_sd = float(np.std(rand_counts, ddof=1))
            cv_pct = 100.0 * r_sd / max(r_mean, 1e-9)
            rel_bias_pct = 100.0 * (c_desc - r_mean) / max(r_mean, 1e-9)
            order_rows.append(
                {
                    "run": run_label,
                    "metric": m_name,
                    "n_items": n_items,
                    "rocs_desc": c_desc,
                    "rocs_asc": c_asc,
                    "rand20_mean": round(r_mean, 2),
                    "rand20_sd": round(r_sd, 2),
                    "rand20_cv_pct": round(cv_pct, 2),
                    "desc_vs_rand_pct": round(rel_bias_pct, 2),
                }
            )
    order_df = pd.DataFrame(order_rows)
    return sens_df, tau_mat, order_df, {"sep_summary": sep_summary, "rho_mat": rho_mat.to_dict()}


# ---------------------------------------------------------------------------
# Stage 2: Parallel full-campaign sweep over all ~285 complete runs
# ---------------------------------------------------------------------------
_W_MOL_CACHE: dict[str, tuple[bool, int, Any, Any, str, str]] = {}
_W_SCAF_CACHE: dict[str, tuple[Any, Any]] = {}
_W_GEN_CACHE: dict[str, Any] = {}


def _worker_mol_entry(smi: str) -> tuple[bool, int, Any, Any, str, str] | None:
    cached = _W_MOL_CACHE.get(smi)
    if cached is not None:
        return cached
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fl = medchem_flags(mol, include_pains_c=False)
    is_clean = (not fl["pains_ab"]) and (not fl["brenk"])
    crot = max_consecutive_rotatable_bonds(mol)
    fp2048 = _GEN_ECFP4_2048.GetFingerprint(mol)
    fpunfold = _GEN_ECFP4_UNFOLD.GetSparseFingerprint(mol)
    bm_smi, gen_smi, bm_mol, gen_mol = _murcko_pair(mol)
    if bm_smi and bm_smi not in _W_SCAF_CACHE and bm_mol is not None:
        _W_SCAF_CACHE[bm_smi] = (
            _GEN_ECFP4_2048.GetFingerprint(bm_mol),
            _GEN_ECFP4_UNFOLD.GetSparseFingerprint(bm_mol),
        )
    if gen_smi and gen_smi not in _W_GEN_CACHE and gen_mol is not None:
        _W_GEN_CACHE[gen_smi] = _GEN_ECFP4_2048.GetFingerprint(gen_mol)
    entry = (is_clean, crot, fp2048, fpunfold, bm_smi, gen_smi)
    if len(_W_MOL_CACHE) < 120_000:
        _W_MOL_CACHE[smi] = entry
    return entry


def _score_subset_stage2(entries: list[tuple[bool, int, Any, Any, str, str]]) -> dict[str, Any]:
    n = len(entries)
    if n == 0:
        return {
            "n": 0,
            "rotb_le3": 0,
            "acyclic_pct": 0.0,
            "c_ecfp4_40": 0,
            "c_ecfp4_30": 0,
            "c_ecfp4_25": 0,
            "c_unfold_30": 0,
            "c_unfold_25": 0,
            "unique_bm": 0,
            "unique_gen": 0,
            "scaf_bm_unfold_35": 0,
            "scaf_bm_unfold_40": 0,
            "scaf_bm_unfold_50": 0,
            "scaf_bm_2048_40": 0,
            "scaf_gen_60": 0,
        }

    fps_2048 = [e[2] for e in entries]
    fps_unfold = [e[3] for e in entries]

    seen_bm: set[str] = set()
    bm_2048_list: list[Any] = []
    bm_unfold_list: list[Any] = []
    seen_gen: set[str] = set()
    gen_2048_list: list[Any] = []
    acyclic = 0
    rotb_le3 = 0

    for _, crot, _, _, bm_smi, gen_smi in entries:
        if crot <= 3:
            rotb_le3 += 1
        if not bm_smi:
            acyclic += 1
        elif bm_smi not in seen_bm:
            seen_bm.add(bm_smi)
            pair = _W_SCAF_CACHE.get(bm_smi)
            if pair is not None:
                bm_2048_list.append(pair[0])
                bm_unfold_list.append(pair[1])
        if gen_smi and gen_smi not in seen_gen:
            seen_gen.add(gen_smi)
            gfp = _W_GEN_CACHE.get(gen_smi)
            if gfp is not None:
                gen_2048_list.append(gfp)

    return {
        "n": n,
        "rotb_le3": rotb_le3,
        "acyclic_pct": round(100.0 * acyclic / n, 2),
        "c_ecfp4_40": len(sphere_exclusion_clusters(fps_2048, sim_threshold=0.40)),
        "c_ecfp4_30": len(sphere_exclusion_clusters(fps_2048, sim_threshold=0.30)),
        "c_ecfp4_25": len(sphere_exclusion_clusters(fps_2048, sim_threshold=0.25)),
        "c_unfold_30": len(sphere_exclusion_clusters(fps_unfold, sim_threshold=0.30)),
        "c_unfold_25": len(sphere_exclusion_clusters(fps_unfold, sim_threshold=0.25)),
        "unique_bm": len(seen_bm),
        "unique_gen": len(seen_gen),
        "scaf_bm_unfold_35": len(sphere_exclusion_clusters(bm_unfold_list, sim_threshold=0.35)),
        "scaf_bm_unfold_40": len(sphere_exclusion_clusters(bm_unfold_list, sim_threshold=0.40)),
        "scaf_bm_unfold_50": len(sphere_exclusion_clusters(bm_unfold_list, sim_threshold=0.50)),
        "scaf_bm_2048_40": len(sphere_exclusion_clusters(bm_2048_list, sim_threshold=0.40)),
        "scaf_gen_60": len(sphere_exclusion_clusters(gen_2048_list, sim_threshold=0.60)),
    }


def _process_one_run_stage2(run_dir_str: str) -> dict[str, Any] | None:
    run_dir = Path(run_dir_str)
    cfg_p = run_dir / "config.json"
    tsv_p = run_dir / f"final_{STOP_ARM}.tsv"
    if not (cfg_p.is_file() and tsv_p.is_file()):
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        df = pd.read_csv(tsv_p, sep="\t")
    except Exception:
        return None
    if "SMILES" not in df.columns or df.empty:
        return None

    rocs_col = next((c for c in df.columns if "TanimotoCombo" in c), None)
    v = df[df["Valid"] == 1].copy() if "Valid" in df.columns else df.copy()
    if rocs_col is not None:
        v["_rocs"] = pd.to_numeric(v[rocs_col], errors="coerce").fillna(0.0)
        if len(v) and v["_rocs"].max() <= 1.01:
            v["_rocs"] *= 2.0
    else:
        v["_rocs"] = 0.0
    v["_des"] = (
        pd.to_numeric(v["Desired"], errors="coerce").fillna(0).astype(int)
        if "Desired" in v.columns
        else 1
    )
    col = "Canonical" if "Canonical" in v.columns else "SMILES"
    v = v.dropna(subset=[col])
    v[col] = v[col].astype(str)
    v = v.sort_values(["_rocs", "_des"], ascending=[False, False]).drop_duplicates(subset=[col])
    n_unique_valid = len(v)
    des = v[v["_des"] == 1]

    all_entries: list[tuple[bool, int, Any, Any, str, str]] = []
    clean_entries: list[tuple[bool, int, Any, Any, str, str]] = []
    for smi in des[col]:
        ent = _worker_mol_entry(smi)
        if ent is None:
            continue
        all_entries.append(ent)
        if ent[0]:
            clean_entries.append(ent)

    m_a = _score_subset_stage2(all_entries)
    m_b = _score_subset_stage2(clean_entries)

    top20_rocs = round(float(des["_rocs"].nlargest(20).mean()), 4) if len(des) else 0.0
    med_rocs = round(float(des["_rocs"].median()), 4) if len(des) else 0.0
    des_ratio = round(float((df["Valid"].eq(1) & df["Desired"].eq(1)).mean()), 4) if "Desired" in df.columns else 0.0

    rec: dict[str, Any] = {
        "rel_path": str(run_dir.relative_to(OUTPUT_ROOT)),
        "run": run_dir.name,
        "scheme": cfg.get("scheme", ""),
        "prtd_metric": cfg.get("prtd_distance_metric", "min") if cfg.get("scheme") == "PRTD" else "",
        "minimize": bool(cfg.get("minimize", True)),
        "include_qed": bool(cfg.get("include_qed", True)),
        "color_ff": cfg.get("color_ff", ""),
        "K": int(cfg.get("reference_conformers", 0) or 0),
        "C": int(cfg.get("max_conformers", 0) or 0),
        "epsilon": float(cfg.get("epsilon", 0.0) or 0.0),
        "seed": int(cfg.get("seed", 42) or 42),
        "n_draws": len(df),
        "desired_ratio": des_ratio,
        "n_unique_valid": n_unique_valid,
        "top20_des_rocs": top20_rocs,
        "med_des_rocs": med_rocs,
    }
    for prefix, metrics in (("A", m_a), ("B", m_b)):
        for k, val in metrics.items():
            rec[f"{prefix}_{k}"] = val
    rec["B_mol_to_scaf_ratio"] = round(
        m_b["c_ecfp4_40"] / max(m_b["scaf_bm_unfold_40"], 1), 3
    )
    rec["B_unfold30_to_scaf40_ratio"] = round(
        m_b["c_unfold_30"] / max(m_b["scaf_bm_unfold_40"], 1), 3
    )
    return rec


def _run_stage2_all_runs(workers: int) -> pd.DataFrame:
    run_dirs = [
        str(d)
        for d in sorted(iter_run_dirs(OUTPUT_ROOT))
        if (d / "config.json").is_file() and (d / f"final_{STOP_ARM}.tsv").is_file()
    ]
    print(f"[Stage 2] Running calibrated #Circles + #Scaffold-Circles across {len(run_dirs)} complete runs ({workers} workers)...", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one_run_stage2, rd) for rd in run_dirs]
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                results.append(res)
            if done % 50 == 0 or done == len(run_dirs):
                print(f"  progress: {done}/{len(run_dirs)} runs ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(results).sort_values("B_c_unfold_30", ascending=False).reset_index(drop=True)
    print(f"[Stage 2] Finished {len(df)} runs in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _plot_fig1(
    null_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    tau_mat: pd.DataFrame,
    order_df: pd.DataFrame,
    sep_summary: dict[str, dict[str, Any]],
    extra: dict[str, Any],
    out_png: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.2), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, top=0.90, bottom=0.08, left=0.07, right=0.96)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel A: Same-series vs Different-series Tc distributions + Papyrus p99 null (unfolded ECFP4 vs Murcko unfolded)
    d_rl_u = extra["plot_dists"]["rl_bm_ecfp4_unfold_bin"]
    d_br_u = extra["plot_dists"]["brancale_ecfp4_unfold_bin"]
    null_u = extra["null_arrays"]["ecfp4_unfold_bin"]
    p99_u = float(np.percentile(null_u, 99))

    bins = np.linspace(0.0, 1.0, 41)
    ax_a.hist(null_u, bins=bins, density=True, alpha=0.30, color="#64748b", label=f"Papyrus prior null (p99={p99_u:.2f})")
    ax_a.hist(d_rl_u["neg"], bins=bins, density=True, alpha=0.35, color="#dc2626", label=f"RL disjoint cores (med={np.median(d_rl_u['neg']):.2f})")
    ax_a.hist(d_rl_u["pos"], bins=bins, density=True, alpha=0.45, color="#2563eb", label=f"RL same Murcko (med={np.median(d_rl_u['pos']):.2f})")
    ax_a.hist(d_br_u["pos"], bins=bins, density=True, histtype="step", lw=2.0, color="#0f766e", label=f"Brancale same family (med={np.median(d_br_u['pos']):.2f})")
    for xval, col, lbl in ((0.25, "#7c3aed", "Xie 0.25"), (0.30, "#0f766e", "Renz 0.30"), (0.40, "#d97706", "Current 0.40")):
        ax_a.axvline(xval, color=col, ls="--", lw=1.4)
        ax_a.text(xval + 0.008, ax_a.get_ylim()[1] * 0.92, lbl, color=col, fontsize=8.2, rotation=90, va="top")
    ax_a.set_xlim(0.0, 0.95)
    ax_a.set_xlabel("Unfolded ECFP4 Tanimoto Similarity (Tc)")
    ax_a.set_ylabel("Density")
    ax_a.set_title("A. External & In-Domain Series Separation (Unfolded ECFP4)")
    ax_a.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel B: Youden's J calibration curves across key representations (Brancale wet-lab + RL fused-core)
    grid = np.round(np.arange(0.05, 0.851, 0.025), 4)
    curve_specs = [
        ("rl_bm_ecfp4_2048", "RL same-BM: Folded ECFP4", "#d97706", "-"),
        ("rl_bm_ecfp4_unfold_bin", "RL same-BM: Unfolded ECFP4", "#2563eb", "-"),
        ("rl_core_murcko_unfold_bin", "RL same-core: Murcko Unfold", "#0f766e", "-"),
        ("rl_core_genmurcko_2048", "RL same-core: GenMurcko", "#7c3aed", "--"),
        ("brancale_ecfp4_unfold_bin", "Brancale 105: Unfolded ECFP4", "#0284c7", ":"),
        ("brancale_murcko_unfold_bin", "Brancale 105: Murcko Unfold", "#059669", ":"),
    ]
    for key, lbl, col, ls in curve_specs:
        d = extra["plot_dists"][key]
        js = [float((d["pos"] >= tc).mean() - (d["neg"] >= tc).mean()) for tc in grid]
        best_i = int(np.argmax(js))
        ax_b.plot(grid, js, color=col, ls=ls, lw=1.8, label=f"{lbl} (Tc*={grid[best_i]:.2f}, J={js[best_i]:.2f})")
        ax_b.scatter([grid[best_i]], [js[best_i]], color=col, s=28, zorder=5)
    ax_b.set_xlim(0.05, 0.85)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_xlabel("Tanimoto Similarity Cutoff (Tc)")
    ax_b.set_ylabel("Youden's J = TPR (merge same) − FPR (merge diff)")
    ax_b.set_title("B. Optimal Cutoff Calibration (Whole-Mol vs. Scaffold FPs)")
    ax_b.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel C: Kendall tau rank-stability heatmap across 10 representative metrics
    show_cols = [
        "ecfp4_2048_40",
        "ecfp4_2048_30",
        "ecfp4_2048_25",
        "ecfp4_unfold_bin_30",
        "ecfp4_unfold_bin_25",
        "fcfp4_2048_40",
        "unique_bm",
        "murcko_unfold_bin_40",
        "murcko_unfold_bin_50",
        "genmurcko_2048_60",
    ]
    short_lbls = [
        "ECFP4@40",
        "ECFP4@30",
        "ECFP4@25",
        "Unf@30",
        "Unf@25",
        "FCFP4@40",
        "#UniqBM",
        "Scaf@40",
        "Scaf@50",
        "GenScaf@60",
    ]
    sub = tau_mat.loc[show_cols, show_cols].to_numpy(dtype=float)
    im = ax_c.imshow(sub, vmin=0.5, vmax=1.0, cmap="YlGnBu")
    ax_c.set_xticks(range(len(short_lbls)))
    ax_c.set_yticks(range(len(short_lbls)))
    ax_c.set_xticklabels(short_lbls, rotation=40, ha="right", fontsize=8.2)
    ax_c.set_yticklabels(short_lbls, fontsize=8.2)
    for i in range(len(short_lbls)):
        for j in range(len(short_lbls)):
            val = sub[i, j]
            ax_c.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.3,
                color="white" if val >= 0.85 else "#0f172a",
            )
    fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03, label="Kendall τ (13 Flagship RL arms)")
    ax_c.set_title("C. Model-Ranking Stability Across (FP, Tc) & Scaffolds")

    # Panel D: K=4 Flagship / K=1 Trap separation ratio + greedy order CV% annotation
    bar_metrics = [
        ("ecfp4_2048_40", "ECFP4@0.40\n(current)"),
        ("ecfp4_unfold_bin_30", "Unfold@0.30\n(Renz)"),
        ("ecfp4_2048_25", "ECFP4@0.25\n(Xie)"),
        ("unique_bm", "#Unique\nMurcko"),
        ("murcko_unfold_bin_40", "Scaf-Circ\n@0.40"),
        ("murcko_unfold_bin_50", "Scaf-Circ\n@0.50"),
        ("genmurcko_2048_60", "GenScaf\n@0.60"),
    ]
    ratios = [sep_summary[m]["ratio_k4_over_k1"] for m, _ in bar_metrics]
    cols_d = ["#d97706", "#2563eb", "#7c3aed", "#94a3b8", "#0f766e", "#14b8a6", "#059669"]
    xs = np.arange(len(bar_metrics))
    bars = ax_d.bar(xs, ratios, color=cols_d, width=0.62, edgecolor="#1e293b", lw=0.6)
    ax_d.axhline(1.0, color="#dc2626", ls=":", lw=1.2)
    ymax = max(ratios) * 1.25
    ax_d.set_ylim(0, ymax)
    for idx, (bar, (m, _)) in enumerate(zip(bars, bar_metrics)):
        s = sep_summary[m]
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + ymax * 0.02,
            f"{bar.get_height():.2f}×\n({s['flagship_k4_opt']}/{s['k1_trap']})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if idx in (1, 4) else "normal",
        )
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([lbl for _, lbl in bar_metrics], fontsize=8.3)
    ax_d.set_ylabel("Separation Ratio: Flagship K=4 / K=1 Trap (Mode B Clean)")
    ax_d.set_title("D. K=4 Flagship vs. K=1 Sidechain-Trap Separation")

    # Compact order-sensitivity summary box in Panel D
    max_cv = float(order_df["rand20_cv_pct"].max())
    med_bias = float(order_df["desc_vs_rand_pct"].median())
    ax_d.text(
        0.02,
        0.96,
        f"Greedy order sensitivity (20 shuffles × 6 arms):\nmax CV = {max_cv:.2f}% · median ROCS-desc bias = {med_bias:+.2f}%",
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    cs = extra["collision_stats"]
    fig.suptitle(
        "#Circles & #Scaffold-Circles Hyperparameter Calibration Audit",
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.928,
        f"Papyrus prior null (50k pairs): Folded ECFP4 p99={null_df.loc[null_df['fp']=='ecfp4_2048','p99'].iloc[0]:.3f} vs. "
        f"Unfolded ECFP4 p99={null_df.loc[null_df['fp']=='ecfp4_unfold_bin','p99'].iloc[0]:.3f} "
        f"(collision inflation mean={cs['mean_folded_minus_unfolded']:+.4f}, p99={cs['p99_diff']:+.4f})",
        ha="center",
        fontsize=9.2,
        color="#334155",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_fig2(df285: pd.DataFrame, out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.4, 6.0), dpi=180)
    fig.subplots_adjust(wspace=0.52, top=0.82, bottom=0.18, left=0.05, right=0.98)

    qed = df285["include_qed"].astype(bool)
    k1 = df285["K"] == 1

    # Panel A: Current ECFP4@0.40 vs Renz Unfolded@0.30 (Mode B clean)
    for mask, col, mk, lbl in (
        ((~qed), "#94a3b8", "o", "noQED runs"),
        ((qed & k1), "#dc2626", "^", "QED+ K=1 runs"),
        ((qed & ~k1), "#0f766e", "o", "QED+ K=4 runs"),
    ):
        sub = df285[mask]
        ax1.scatter(sub["B_c_ecfp4_40"], sub["B_c_unfold_30"], s=28, alpha=0.78, color=col, marker=mk, edgecolors="white", lw=0.3, label=f"{lbl} (n={len(sub)})")
    tau_a, _ = kendalltau(df285["B_c_ecfp4_40"], df285["B_c_unfold_30"])
    rho_a, _ = spearmanr(df285["B_c_ecfp4_40"], df285["B_c_unfold_30"])
    ax1.set_xlabel("Current: Folded ECFP4 #Circles (Tc < 0.40, Mode B clean)")
    ax1.set_ylabel("Renz 2024: Unfolded ECFP4 #Circles (Tc < 0.30, Mode B clean)")
    ax1.set_title("A. Current @0.40 vs. Unfolded @0.30 (285 Runs)")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
    ax1.text(
        0.97,
        0.04,
        f"Kendall τ = {tau_a:.3f}\nSpearman ρ = {rho_a:.3f}\nMedian ratio = {(df285['B_c_unfold_30'] / df285['B_c_ecfp4_40'].clip(lower=1)).median():.2f}×",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel B: Whole-molecule Unfolded@0.30 vs Scaffold-Circles (Murcko Unfolded@0.40)
    for mask, col, mk, lbl in (
        ((~qed), "#94a3b8", "o", "noQED runs"),
        ((qed & k1), "#dc2626", "^", "QED+ K=1 runs"),
        ((qed & ~k1), "#2563eb", "o", "QED+ K=4 runs"),
    ):
        sub = df285[mask]
        ax2.scatter(sub["B_c_unfold_30"], sub["B_scaf_bm_unfold_40"], s=28, alpha=0.78, color=col, marker=mk, edgecolors="white", lw=0.3, label=lbl)
    # Highlight Flagship K4 opt and K1 trap
    for rname, tag, offset in (
        ("20261111_0443_p_m1e10r4c20q1", "Flagship K4", (-55, 18)),
        ("20261111_0444_p_m1e10r1c20q1", "K1 Trap", (12, -18)),
    ):
        hit = df285[df285["run"] == rname]
        if not hit.empty:
            r = hit.iloc[0]
            ax2.scatter([r["B_c_unfold_30"]], [r["B_scaf_bm_unfold_40"]], s=75, color="#f59e0b", edgecolors="#0f172a", lw=1.0, zorder=6)
            ax2.annotate(
                tag,
                (r["B_c_unfold_30"], r["B_scaf_bm_unfold_40"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#0f172a", "lw": 0.9},
            )
    tau_b, _ = kendalltau(df285["B_c_unfold_30"], df285["B_scaf_bm_unfold_40"])
    ax2.set_xlabel("Whole-Molecule Unfolded #Circles (Tc < 0.30, Mode B clean)")
    ax2.set_ylabel("Murcko #Scaffold-Circles (Unfolded Tc < 0.40, Mode B clean)")
    ax2.set_title("B. Whole-Molecule vs. Scaffold-Level #Circles")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
    ax2.text(
        0.97,
        0.04,
        f"Kendall τ = {tau_b:.3f}\nK=4 median Scaf@40 = {df285[qed & ~k1]['B_scaf_bm_unfold_40'].median():.0f}\nK=1 median Scaf@40 = {df285[qed & k1]['B_scaf_bm_unfold_40'].median():.0f}",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel C: Top-12 QED+ runs ranked by Mode B Scaf-Circles@0.40 (annotated with Top-20 ROCS)
    top_q = df285[qed].sort_values("B_scaf_bm_unfold_40", ascending=False).head(12).iloc[::-1]
    ys = np.arange(len(top_q))
    short_names = [
        f"{r['scheme']} {'opt' if r['minimize'] else 'raw'} K{r['K']}C{r['C']} ε{r['epsilon']:g} (R={r['top20_des_rocs']:.2f})"
        for _, r in top_q.iterrows()
    ]
    h = 0.27
    ax3.barh(ys + h, top_q["B_scaf_bm_unfold_40"], height=h, color="#0f766e", label="Scaf-Circ@0.40")
    ax3.barh(ys, top_q["B_c_unfold_30"], height=h, color="#2563eb", label="Unfold@0.30 (Renz)")
    ax3.barh(ys - h, top_q["B_c_ecfp4_25"], height=h, color="#7c3aed", label="ECFP4@0.25 (Xie)")
    ax3.set_yticks(ys)
    ax3.set_yticklabels(short_names, fontsize=7.8)
    ax3.set_xlabel("Mode B Clean Count (PAINS_AB + BRENK free)")
    ax3.set_title("C. Top-12 QED+ Runs by #Scaffold-Circles@0.40")
    ax3.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=3,
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
    )

    fig.suptitle(
        f"Full-Campaign #Circles & #Scaffold-Circles Audit Across All {len(df285)} Complete Runs",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "Mode B clean desired molecules (PAINS_AB + BRENK free) · ROCS-descending deterministic greedy packing",
        ha="center",
        fontsize=9.2,
        color="#334155",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _write_report(
    summary: dict[str, Any],
    null_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    order_df: pd.DataFrame,
    df285: pd.DataFrame | None,
    out_md: Path,
) -> None:
    cs = summary["part1"]["collision_stats"]
    sep = summary["part2"]["sep_summary"]
    lines = [
        "# `#Circles` & `#Scaffold-Circles` Hyperparameter Calibration Audit",
        "",
        "## 1. External Ground-Truth Calibration (Part 1)",
        "",
        f"- **Papyrus prior null (`50,000` random pairs):** Folded `ECFP4-2048` `p99 = {null_df.loc[null_df['fp']=='ecfp4_2048','p99'].iloc[0]:.4f}` vs. Unfolded `ECFP4` `p99 = {null_df.loc[null_df['fp']=='ecfp4_unfold_bin','p99'].iloc[0]:.4f}`.",
        f"- **Bit-collision inflation (`folded - unfolded`):** mean `{cs['mean_folded_minus_unfolded']:+.5f}`, `p99 = {cs['p99_diff']:+.5f}`, max `{cs['max_diff']:+.5f}` (`{cs['pct_folded_gt_unfolded']:.1f}%` of pairs strictly higher when folded).",
        "",
        "| Benchmark | Representation | ROC-AUC | Best `Tc*` (Youden $J$) | Max $J$ | TPR@`Tc*` | FPR@`Tc*` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cal_df.iterrows():
        if r["fp"] in ("ecfp4_2048", "ecfp4_unfold_bin", "ecfp6_2048", "fcfp4_2048", "murcko_2048", "murcko_unfold_bin", "genmurcko_2048"):
            lines.append(
                f"| `{r['benchmark']}` | `{r['fp']}` | `{r['auc']:.4f}` | `{r['best_youden_tc']:.3f}` | `{r['best_youden_j']:.4f}` | `{r['best_youden_tpr']:.3f}` | `{r['best_youden_fpr']:.3f}` |"
            )

    lines += [
        "",
        "## 2. Model-Ranking Stability & `K=4` vs. `K=1` Trap Separation (Part 2)",
        "",
        "| Metric (Mode B Clean) | Flagship `K=4` opt | `K=4` unopt | `K=1` opt trap | `K=4 / K=1` | `PRCD` 3-seed | `PRTD` 3-seed | Kendall $\\tau$ vs `ECFP4@0.40` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in (
        "ecfp4_2048_40",
        "ecfp4_2048_30",
        "ecfp4_2048_25",
        "ecfp4_unfold_bin_30",
        "ecfp4_unfold_bin_25",
        "unique_bm",
        "murcko_unfold_bin_40",
        "murcko_unfold_bin_50",
        "genmurcko_2048_60",
    ):
        s = sep[m]
        lines.append(
            f"| `{m}` | `{s['flagship_k4_opt']}` | `{s['k4_unopt']}` | `{s['k1_trap']}` | **`{s['ratio_k4_over_k1']:.2f}×`** | `{s['prcd_3seed_mean']}` | `{s['prtd_3seed_mean']}` | `{s['tau_vs_ecfp4_40']:.3f}` |"
        )

    lines += [
        "",
        "## 3. Greedy Order Sensitivity (Part 3 — 20 Random Shuffles × 6 Representative Arms)",
        "",
        f"- Max random-shuffle CV across all 36 `(run, metric)` cells: **`{order_df['rand20_cv_pct'].max():.2f}%`** (median `{order_df['rand20_cv_pct'].median():.2f}%`).",
        f"- Median `ROCS-descending` relative bias vs. 20-shuffle mean: **`{order_df['desc_vs_rand_pct'].median():+.2f}%`** (range `[{order_df['desc_vs_rand_pct'].min():+.2f}%, {order_df['desc_vs_rand_pct'].max():+.2f}%]`).",
        "",
        "![Calibration and Sensitivity](fig1_circles_calibration_and_sensitivity.png)",
    ]

    if df285 is not None and not df285.empty:
        s2 = summary["stage2_all_runs"]
        lines += [
            "",
            f"## 4. Full-Campaign Sweep Across All {len(df285)} Complete Runs (Stage 2)",
            "",
            f"- Mode B rank correlation across all `{len(df285)}` runs: `ECFP4@0.40 ↔ Unfolded@0.30` Kendall $\\tau = {s2['tau_ecfp4_40_vs_unfold_30']:.3f}$ (Spearman $\\rho = {s2['rho_ecfp4_40_vs_unfold_30']:.3f}$); `ECFP4@0.40 ↔ Scaf@0.40` Kendall $\\tau = {s2['tau_ecfp4_40_vs_scaf_40']:.3f}$; `Unfolded@0.30 ↔ Scaf@0.40` Kendall $\\tau = {s2['tau_unfold_30_vs_scaf_40']:.3f}$.",
            f"- Across `QED+` runs (`n = {s2['n_qed_runs']}`): median `B_scaf_bm_unfold_40` for `K=4` (`{s2['qed_k4_med_scaf40']:.0f}`) vs. `K=1` (`{s2['qed_k1_med_scaf40']:.0f}`); median sidechain-inflation index `B_c_ecfp4_40 / B_scaf_bm_unfold_40` = `{s2['qed_med_mol_to_scaf']:.2f}×`.",
            "",
            "### Top 10 `QED+` Runs by Mode B Clean `Unfolded ECFP4 @ 0.30` (Renz 2024)",
            "",
            "| Run | Scheme | Opt | K/C | `ε` | `ECFP4@0.40` | `Unfold@0.30` | `ECFP4@0.25` | `Scaf@0.40` | `GenScaf@0.60` | Top-20 ROCS |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        top10 = df285[df285["include_qed"]].sort_values("B_c_unfold_30", ascending=False).head(10)
        for _, r in top10.iterrows():
            lines.append(
                f"| `{r['run']}` | `{r['scheme']}` | `{'opt' if r['minimize'] else 'raw'}` | `K{r['K']}/C{r['C']}` | `{r['epsilon']:g}` | `{r['B_c_ecfp4_40']}` | **`{r['B_c_unfold_30']}`** | `{r['B_c_ecfp4_25']}` | **`{r['B_scaf_bm_unfold_40']}`** | `{r['B_scaf_gen_60']}` | `{r['top20_des_rocs']:.3f}` |"
            )
        lines += ["", "![Full 285-run sweep](fig2_full_campaign_285runs_circles_vs_scaffolds.png)"]

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-only", action="store_true", help="Run only Stage 1 (Parts 1–3) calibration audit.")
    parser.add_argument("--stage2-only", action="store_true", help="Reuse saved Stage 1 outputs and run only Stage 2 across all 285 runs.")
    parser.add_argument("--all-runs", action="store_true", help="Run Stage 1 + Stage 2 across all complete runs.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    STUDY_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage2_only:
        summary = json.loads((STUDY_DIR / "summary.json").read_text(encoding="utf-8"))
        null_df = pd.read_csv(STUDY_DIR / "part1_null_distributions.tsv", sep="\t")
        cal_df = pd.read_csv(STUDY_DIR / "part1_ground_truth_calibration.tsv", sep="\t")
        order_df = pd.read_csv(STUDY_DIR / "part3_order_sensitivity.tsv", sep="\t")
    else:
        run_map = {d.name: d for d in iter_run_dirs(OUTPUT_ROOT)}
        null_df, cal_df, extra = _run_part1_ground_truth(run_map)
        sens_df, tau_mat, order_df, p2_extra = _run_part2_and_part3(run_map)

        null_df.to_csv(STUDY_DIR / "part1_null_distributions.tsv", sep="\t", index=False)
        cal_df.drop(columns=["at_cuts"], errors="ignore").to_csv(
            STUDY_DIR / "part1_ground_truth_calibration.tsv", sep="\t", index=False
        )
        sens_df.to_csv(STUDY_DIR / "part2_flagship_sensitivity.tsv", sep="\t", index=False)
        tau_mat.to_csv(STUDY_DIR / "part2_rank_stability_kendall.tsv", sep="\t")
        order_df.to_csv(STUDY_DIR / "part3_order_sensitivity.tsv", sep="\t", index=False)

        _plot_fig1(
            null_df,
            cal_df,
            tau_mat,
            order_df,
            p2_extra["sep_summary"],
            extra,
            STUDY_DIR / "fig1_circles_calibration_and_sensitivity.png",
        )

        summary = {
            "elapsed_stage1_s": round(time.perf_counter() - t0, 1),
            "part1": {
                "collision_stats": extra["collision_stats"],
                "null_p99": {r["fp"]: r["p99"] for _, r in null_df.iterrows()},
                "best_youden_cutoffs": {
                    f"{r['benchmark']}__{r['fp']}": {
                        "auc": r["auc"],
                        "best_tc": r["best_youden_tc"],
                        "best_j": r["best_youden_j"],
                        "tpr": r["best_youden_tpr"],
                        "fpr": r["best_youden_fpr"],
                    }
                    for _, r in cal_df.iterrows()
                    if r["fp"] in ("ecfp4_2048", "ecfp4_unfold_bin", "murcko_unfold_bin", "genmurcko_2048")
                },
            },
            "part2": {
                "sep_summary": p2_extra["sep_summary"],
            },
            "part3": {
                "max_cv_pct": round(float(order_df["rand20_cv_pct"].max()), 2),
                "median_cv_pct": round(float(order_df["rand20_cv_pct"].median()), 2),
                "median_desc_bias_pct": round(float(order_df["desc_vs_rand_pct"].median()), 2),
                "min_desc_bias_pct": round(float(order_df["desc_vs_rand_pct"].min()), 2),
                "max_desc_bias_pct": round(float(order_df["desc_vs_rand_pct"].max()), 2),
            },
        }

    df285: pd.DataFrame | None = None
    if (args.all_runs or args.stage2_only) and not args.stage1_only:
        df285 = _run_stage2_all_runs(args.workers)
        df285.to_csv(STUDY_DIR / "all_285_runs_circles_and_scaffolds.tsv", sep="\t", index=False)
        _plot_fig2(df285, STUDY_DIR / "fig2_full_campaign_285runs_circles_vs_scaffolds.png")

        qed_df = df285[df285["include_qed"]]
        summary["stage2_all_runs"] = {
            "n_runs": int(len(df285)),
            "n_qed_runs": int(len(qed_df)),
            "tau_ecfp4_40_vs_unfold_30": round(float(kendalltau(df285["B_c_ecfp4_40"], df285["B_c_unfold_30"])[0]), 4),
            "rho_ecfp4_40_vs_unfold_30": round(float(spearmanr(df285["B_c_ecfp4_40"], df285["B_c_unfold_30"])[0]), 4),
            "tau_ecfp4_40_vs_xie_25": round(float(kendalltau(df285["B_c_ecfp4_40"], df285["B_c_ecfp4_25"])[0]), 4),
            "tau_ecfp4_40_vs_scaf_40": round(float(kendalltau(df285["B_c_ecfp4_40"], df285["B_scaf_bm_unfold_40"])[0]), 4),
            "tau_unfold_30_vs_scaf_40": round(float(kendalltau(df285["B_c_unfold_30"], df285["B_scaf_bm_unfold_40"])[0]), 4),
            "qed_k4_med_scaf40": round(float(qed_df[qed_df["K"] == 4]["B_scaf_bm_unfold_40"].median()), 1),
            "qed_k1_med_scaf40": round(float(qed_df[qed_df["K"] == 1]["B_scaf_bm_unfold_40"].median()), 1),
            "qed_med_mol_to_scaf": round(float(qed_df["B_mol_to_scaf_ratio"].median()), 3),
            "top5_qed_by_unfold30": qed_df.sort_values("B_c_unfold_30", ascending=False)[
                ["run", "scheme", "minimize", "K", "C", "epsilon", "B_c_ecfp4_40", "B_c_unfold_30", "B_c_ecfp4_25", "B_scaf_bm_unfold_40", "B_scaf_gen_60", "top20_des_rocs"]
            ].head(5).to_dict(orient="records"),
            "top5_qed_by_scaf40": qed_df.sort_values("B_scaf_bm_unfold_40", ascending=False)[
                ["run", "scheme", "minimize", "K", "C", "epsilon", "B_c_ecfp4_40", "B_c_unfold_30", "B_scaf_bm_unfold_40", "B_scaf_gen_60", "top20_des_rocs"]
            ].head(5).to_dict(orient="records"),
        }

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    (STUDY_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report(summary, null_df, cal_df, order_df, df285, STUDY_DIR / "REPORT.md")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
