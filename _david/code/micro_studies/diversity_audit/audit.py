"""Reproducible FAIR calibration audit of internal structural diversity metrics & MedChem/hop filters.

Executes all 6 pre-research calibration experiments across the 15 Tier-1 benchmark arms
(``FLAGSHIP_PRESET``), the full 265-run completed campaign (``all_runs_scorecard.tsv``), and
curated wet-lab human NMNAT2 EGCG-analog actives (``nmnat2_egcg_analogs_curated.tsv``):

  1. 12-metric diversity taxonomy & Spearman rank-inversion matrix across all 15 Tier-1 arms.
  2. Wall-clock runtime benchmark (median of 3 repeats per arm at N = 5,000).
  3. Greedy ``#Circles`` shadowing ablation (filter-first vs. cluster-first across all 15 arms).
  4. Gate-0 MedChem & ``silly_walks`` calibration against wet-lab NMNAT2 EGCG-analog actives.
  5. ``ECFP4 < 0.30`` EGCG blind spot (``MACCS`` + generic Murcko + EGCG-lineage audit on Flagship).
  6. Full 265-run campaign Class B True-Hop landscape (``PRCD`` vs. ``WS`` & ``epsilon`` phase transition).

All tables, figures, and SHA-256 + Git commit provenance are written under
``_david/studies/diversity_audit/``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import rdkit
import scipy
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

from _david.code.analysis import _helpers, scorecard
from _david.code.rl.config import EGCG, PROJECT_ROOT
from _david.code.rl.infra.provenance import atomic_write_text

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "_david" / "studies" / "diversity_audit"
DEFAULT_NMNAT2_REF_PATH = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
DEFAULT_ALL_RUNS_TSV = PROJECT_ROOT / "_david" / "results" / "scorecard" / "all_runs_scorecard.tsv"

AI_AUTHORSHIP_DISCLOSURE = (
    "PRE-RESEARCH INTERNAL CALIBRATION NOTE — FULLY AI-EXECUTED, NOT INDEPENDENTLY VERIFIED BY A HUMAN. "
    "All code, benchmark computations, figures, and interpretive prose in this calibration bundle were "
    "generated and executed autonomously by AI assistants as an internal pre-research quality check to "
    "calibrate evaluation metrics and post-processing filters before final thesis analysis. No claim, "
    "threshold, or figure has yet undergone independent human verification or peer review."
)

#: Ordered 12 diversity metrics compared in Test 1 & Figure 1.
METRIC_COLUMNS: tuple[str, ...] = (
    "Circ_d60",
    "Circ_d65",
    "Circ_d70",
    "TrueHop_d60",
    "R4_ScafSim70",
    "R4_GenMurk",
    "R4_IdMurk",
    "Sub_clean",
    "Sub_truehop",
    "SEDiv_clean1k_d65",
    "SEDiv_all_d65",
    "Sub_all",
)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``path`` in 64 KiB streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _git_metadata() -> dict[str, Any]:
    """Collect exact Git commit SHA, branch, origin URL, and tracked working-tree cleanliness."""

    def _run_git(*args: str) -> str:
        res = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else ""

    commit_sha = _run_git("rev-parse", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    remote_url = _run_git("config", "--get", "remote.origin.url")
    dirty_tracked = [
        line for line in _run_git("status", "--porcelain", "--untracked-files=no").splitlines() if line.strip()
    ]
    return {
        "commit_sha": commit_sha,
        "short_sha": commit_sha[:8] if commit_sha else "",
        "branch": branch,
        "remote_origin_url": remote_url,
        "tracked_dirty": bool(dirty_tracked),
        "dirty_tracked_files": dirty_tracked,
    }


def _short_arm_label(arm: str) -> str:
    """Concise, unambiguous display label for figures and tables."""
    mapping = {
        "Prior (fdef, MMFF94s)": "Prior (fdef, M1)",
        "Prior (default, ETKDG)": "Prior (def, M0)",
        "Flagship ★ PRCD fdef MMFF94s K4 ε0.10 +QED": "★ Flagship (fdef M1 K4 +Q)",
        "PRCD fdef MMFF94s K4 ε0.10 (no QED)": "fdef M1 K4 noQ",
        "PRCD fdef ETKDG K4 ε0.10 +QED": "fdef M0 K4 +Q",
        "PRCD fdef ETKDG K4 ε0.10 (no QED)": "fdef M0 K4 noQ",
        "Opt K=1 Trap (PRCD fdef MMFF94s +QED)": "fdef M1 K1 +Q",
        "ETKDG K=1 (PRCD fdef +QED)": "fdef M0 K1 +Q",
        "PRCD default MMFF94s K4 ε0.10 +QED": "def M1 K4 +Q",
        "PRCD default MMFF94s K4 ε0.10 (no QED)": "def M1 K4 noQ",
        "PRCD default ETKDG K4 ε0.10 +QED": "def M0 K4 +Q",
        "PRCD default ETKDG K4 ε0.10 (no QED)": "def M0 K4 noQ",
        "EGCG Copy (default ETKDG K4 ε0.05 no QED)": "EGCG Copy (collapsed)",
        "OE_Mills_Dean MMFF94s K4 ε0.05 +QED": "OE_Mills_Dean (catechol)",
        "WS default MMFF94s K4 ε0.02 +QED": "WS def M1 K4 +Q",
    }
    return mapping.get(arm, arm)


def compute_shadowing_ablation(
    fps_desired: Sequence[Any],
    is_clean_flags: Sequence[bool],
    *,
    sim_threshold: float = 0.40,
) -> dict[str, Any]:
    """Quantify clean series lost when greedy ``#Circles`` runs BEFORE Gate-0 MedChem filtering.

    Parameters
    ----------
    fps_desired:
        ECFP4 fingerprints for unique ``Desired == 1`` molecules sorted in selection order
        (descending ROCS).
    is_clean_flags:
        Boolean flags indicating whether each corresponding molecule passes Gate-0 MedChem filters.
    sim_threshold:
        Tanimoto similarity cutoff for sphere exclusion (default ``0.40``, i.e. distance ``0.60``).
    """
    n_des = len(fps_desired)
    if n_des != len(is_clean_flags):
        raise ValueError("fps_desired and is_clean_flags must have identical length.")
    if n_des == 0:
        return {
            "desired_unique": 0,
            "unfilt_centers": 0,
            "dirty_centers_rejected": 0,
            "dirty_centers_pct": 0.0,
            "dirty_centers_shadowing_clean": 0,
            "surviving_clean_centers": 0,
            "filter_first_series": 0,
            "net_series_lost": 0,
            "net_series_lost_pct": 0.0,
        }

    unfilt_idx = scorecard.sphere_exclusion_clusters(fps_desired, sim_threshold=sim_threshold)
    surviving = [i for i in unfilt_idx if is_clean_flags[i]]
    dirty_centers = [i for i in unfilt_idx if not is_clean_flags[i]]

    clean_indices = [i for i, ok in enumerate(is_clean_flags) if ok]
    clean_fps = [fps_desired[i] for i in clean_indices]
    filter_first = len(scorecard.sphere_exclusion_clusters(clean_fps, sim_threshold=sim_threshold))

    shadowing_count = 0
    if dirty_centers and clean_fps:
        for ci in dirty_centers:
            c_fp = fps_desired[ci]
            if c_fp is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(c_fp, clean_fps)
            if sims and max(sims) >= sim_threshold:
                shadowing_count += 1

    net_lost = filter_first - len(surviving)
    return {
        "desired_unique": n_des,
        "unfilt_centers": len(unfilt_idx),
        "dirty_centers_rejected": len(dirty_centers),
        "dirty_centers_pct": round(100.0 * len(dirty_centers) / len(unfilt_idx), 2) if unfilt_idx else 0.0,
        "dirty_centers_shadowing_clean": shadowing_count,
        "surviving_clean_centers": len(surviving),
        "filter_first_series": filter_first,
        "net_series_lost": net_lost,
        "net_series_lost_pct": round(100.0 * net_lost / filter_first, 2) if filter_first > 0 else 0.0,
    }


def _evaluate_reference_calibration(
    reference_path: Path,
    known_keys: frozenset[int] | None,
) -> dict[str, Any]:
    """Compute Gate-0 MedChem & ``silly_walks`` calibration rates on real wet-lab NMNAT2 actives."""
    df = pd.read_csv(reference_path, sep="\t")
    is_nmnat2 = "is_active" in df.columns and "is_egcg" in df.columns
    if is_nmnat2:
        df = df[(df["is_active"] == 1) & (df["is_egcg"] == 0)]
    smi_col = "canonical_smiles" if "canonical_smiles" in df.columns else "SMILES"
    smis = df[smi_col].dropna().astype(str).unique().tolist()
    pains_ab = 0
    brenk = 0
    floppy = 0
    silly_fail = 0
    aliens: list[float] = []
    n_valid = 0
    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_valid += 1
        fl = scorecard.medchem_flags(mol, include_pains_c=False)
        if fl["pains_ab"]:
            pains_ab += 1
        if fl["brenk"]:
            brenk += 1
        if scorecard.max_consecutive_rotatable_bonds(mol) > 3:
            floppy += 1
        ratio = scorecard.alien_ecfp4_bit_ratio(mol, known_keys) if known_keys else 0.0
        aliens.append(ratio)
        if ratio > 0.10:
            silly_fail += 1

    arr = np.asarray(aliens, dtype=float)
    arm_label = "NMNAT2 EGCG Analogs (wet-lab actives)" if is_nmnat2 else "Wet-Lab External Reference"
    short_label = f"NMNAT2 Actives (n={n_valid})" if is_nmnat2 else f"Wet-Lab Ref (n={n_valid})"
    return {
        "arm": arm_label,
        "short_arm": short_label,
        "group": "external_ref",
        "n_unique": n_valid,
        "pains_ab_pct": round(100.0 * pains_ab / n_valid, 2) if n_valid else 0.0,
        "brenk_pct": round(100.0 * brenk / n_valid, 2) if n_valid else 0.0,
        "floppy_chain_gt3_pct": round(100.0 * floppy / n_valid, 2) if n_valid else 0.0,
        "silly_walks_pct": round(100.0 * silly_fail / n_valid, 2) if n_valid else 0.0,
        "silly_alien_p50": round(float(np.median(arr)), 4) if arr.size else 0.0,
        "silly_alien_p90": round(float(np.percentile(arr, 90)), 4) if arr.size else 0.0,
    }


def _collect_input_paths(output_root: Path) -> list[Path]:
    """Collect all immutable input artifacts consumed by the 6-test calibration audit."""
    runs_by_name = {p.name: p for p in _helpers.iter_run_dirs(output_root)}
    seen: set[Path] = set()
    paths: list[Path] = []
    for _, run_id, arm_file, _ in scorecard.FLAGSHIP_PRESET:
        rdir = runs_by_name.get(run_id)
        if rdir is None:
            continue
        for candidate in (rdir / arm_file, rdir / "config.json"):
            if candidate.is_file() and candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
    for extra in (scorecard.DEFAULT_SILLY_REF_PATH, DEFAULT_NMNAT2_REF_PATH, DEFAULT_ALL_RUNS_TSV):
        if extra.is_file() and extra not in seen:
            seen.add(extra)
            paths.append(extra)
    return sorted(paths)


def write_provenance(
    output_root: Path,
    results_dir: Path,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write FAIR ``provenance.json`` with Git SHA, software versions, AI disclosure, and SHA-256 digests."""
    audit_pkg_dir = Path(__file__).resolve().parent
    script_candidates = sorted(
        [
            *audit_pkg_dir.glob("*.py"),
            PROJECT_ROOT / "_david" / "code" / "analysis" / "scorecard.py",
            PROJECT_ROOT / "_david" / "code" / "analysis" / "metrics.py",
            PROJECT_ROOT / "_david" / "code" / "analysis" / "_helpers.py",
            PROJECT_ROOT / "_david" / "code" / "rl" / "config.py",
            PROJECT_ROOT / "bakalarska_prace" / "papers" / "scripts" / "md_to_pdf.py",
        ]
    )
    def _rel_label(path: Path, fallback_root: Path) -> str:
        resolved = path.resolve()
        if resolved.is_relative_to(PROJECT_ROOT):
            return str(resolved.relative_to(PROJECT_ROOT))
        fb = fallback_root.resolve()
        if resolved.is_relative_to(fb):
            return str(resolved.relative_to(fb))
        return str(resolved)

    sha256_scripts: dict[str, str] = {}
    for p in script_candidates:
        if p.is_file():
            sha256_scripts[_rel_label(p, PROJECT_ROOT)] = sha256_file(p)

    sha256_inputs: dict[str, str] = {}
    for p in _collect_input_paths(output_root):
        sha256_inputs[_rel_label(p, output_root)] = sha256_file(p)

    sha256_outputs: dict[str, str] = {}
    if results_dir.is_dir():
        for p in sorted(results_dir.rglob("*")):
            if not p.is_file() or p.name == "provenance.json":
                continue
            sha256_outputs[_rel_label(p, results_dir)] = sha256_file(p)

    payload: dict[str, Any] = {
        "fair_schema_version": "1.0",
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "study_type": "internal_pre_research_evaluation_calibration",
        "human_verified": False,
        "ai_authorship_disclosure": AI_AUTHORSHIP_DISCLOSURE,
        "reproduce_command": (
            "$HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.diversity_audit"
        ),
        "git": _git_metadata(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "rdkit": rdkit.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "locked_parameters": {
            "gate0": {
                "desired": 1,
                "qed_min": 0.50,
                "sa_raw_max": 3.74,
                "pains_ab": False,
                "brenk": False,
                "ecfp4_to_egcg_max": 0.30,
                "consec_rotb_max": 3,
                "silly_walks_alien_max": 0.10,
            },
            "class_b_true_hop": {
                "exclude_motifs": [
                    "chromane",
                    "tetralin",
                    "dihydrobenzofuran",
                    "benzodioxane",
                    "chromane_bioisostere",
                ],
                "maccs_to_egcg_max": 0.50,
                "gen_murcko_to_egcg_max": 0.55,
            },
            "circles_primary": {
                "fingerprint": "ECFP4 (Morgan radius=2, 2048 bits)",
                "distance_threshold": 0.60,
                "similarity_threshold": 0.40,
            },
            "sediv_auxiliary_collapse": {
                "subsample_k": 1000,
                "distance_threshold_thomas2021": 0.65,
                "distance_threshold_scorecard": 0.60,
            },
        },
        "sha256_scripts": sha256_scripts,
        "sha256_inputs": sha256_inputs,
        "sha256_outputs": sha256_outputs,
    }
    if extra_metadata:
        payload["summary_metrics"] = extra_metadata

    prov_path = results_dir / "provenance.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(prov_path, json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return prov_path


def refresh_provenance(output_root: Path, results_dir: Path) -> Path:
    """Recompute output/script SHA-256s in ``provenance.json`` while preserving prior summary_metrics."""
    prov_path = results_dir / "provenance.json"
    prev_summary: dict[str, Any] | None = None
    if prov_path.is_file():
        try:
            prev_summary = json.loads(prov_path.read_text(encoding="utf-8")).get("summary_metrics")
        except Exception:
            prev_summary = None
    return write_provenance(output_root, results_dir, extra_metadata=prev_summary)


def run_full_audit(
    output_root: Path,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    reference_path: Path = DEFAULT_NMNAT2_REF_PATH,
    all_runs_tsv: Path = DEFAULT_ALL_RUNS_TSV,
    silly_ref_path: Path = scorecard.DEFAULT_SILLY_REF_PATH,
    timing_repeats: int = 3,
) -> Path:
    """Run all 6 FAIR calibration benchmarks, render all 5 figures, and write ``provenance.json``."""
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    runs_by_name = {p.name: p for p in _helpers.iter_run_dirs(output_root)}
    known_keys = scorecard.load_silly_walks_keys(silly_ref_path)

    ref_mol = Chem.MolFromSmiles(EGCG)
    ref_fp = _helpers.morgan_fp(ref_mol)
    ref_maccs = MACCSkeys.GenMACCSKeys(ref_mol)
    ref_gen_fp = scorecard._generic_murcko_fp(ref_mol)

    metric_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    shadow_rows: list[dict[str, Any]] = []
    gate0_rows: list[dict[str, Any]] = []
    flagship_clean_export: pd.DataFrame | None = None
    flagship_top_export: pd.DataFrame | None = None

    for arm_label, run_id, arm_file, group in scorecard.FLAGSHIP_PRESET:
        rdir = runs_by_name.get(run_id)
        if rdir is None:
            raise FileNotFoundError(f"Missing run directory for FLAGSHIP_PRESET: {run_id}")
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
        prior_df = scorecard._read_table(rdir / "prior.tsv") if arm_file != "prior.tsv" else None
        frame = scorecard._read_table(rdir / arm_file)
        ref_smi = str(cfg.get("reference_smiles") or EGCG)

        # Standard Gate-0 + Class A/B evaluation via scorecard.evaluate_arm
        res = scorecard.evaluate_arm(
            arm_label,
            frame,
            ref_smi,
            config=cfg,
            prior=prior_df,
            group=group,
            known_ecfp4_keys=known_keys,
            include_pains_c=False,
            return_clean_table=True,
        )
        assert len(res) == 3
        summ, leads_df, clean_tbl = res

        # Unique valid molecules & Desired==1 molecules sorted by ROCS DESC for Tests 1-4
        df_copy = frame.copy()
        rocs_col = _helpers._resolve_rocs_column(df_copy, None)
        scale = _helpers.frame_rocs_scale(df_copy, rocs_col, cfg, prior=prior_df)
        df_copy["_rocs"] = pd.to_numeric(df_copy[rocs_col], errors="coerce") * scale if rocs_col else math.nan
        vdf = _helpers.valid(df_copy).copy()
        vdf["Desired"] = pd.to_numeric(vdf["Desired"], errors="coerce").fillna(0).astype(int)
        vdf["Canonical"] = vdf["Canonical"].fillna("").astype(str)
        vdf = vdf[vdf["Canonical"] != ""]
        grp_all = (
            vdf.groupby("Canonical", sort=False)
            .agg(desired=("Desired", "max"), rocs=("_rocs", "max"))
            .reset_index()
            .sort_values(by=["rocs", "desired", "Canonical"], ascending=[False, False, True], na_position="last")
        )

        all_mols: list[Chem.Mol] = []
        all_fps: list[Any] = []
        all_aliens: list[float] = []
        des_fps: list[Any] = []
        des_clean_flags: list[bool] = []
        clean_set = set(clean_tbl["Canonical"].tolist())

        # Time Gate-0 pre-filter on all unique molecules (1 clean pass)
        t_g0_start = time.perf_counter()
        for row in grp_all.itertuples(index=False):
            mol = Chem.MolFromSmiles(row.Canonical)
            if mol is None:
                continue
            fp = _helpers.morgan_fp(mol)
            all_mols.append(mol)
            all_fps.append(fp)
            al = scorecard.alien_ecfp4_bit_ratio(mol, known_keys) if known_keys else 0.0
            all_aliens.append(al)
            if int(row.desired) == 1:
                des_fps.append(fp)
                des_clean_flags.append(row.Canonical in clean_set)
        t_gate0_ms = (time.perf_counter() - t_g0_start) * 1000.0

        # Clean-hit & True-Hop molecules/fingerprints (ordered by ROCS DESC as in clean_tbl)
        clean_mols = [Chem.MolFromSmiles(c) for c in clean_tbl["Canonical"]]
        clean_mols = [m for m in clean_mols if m is not None]
        clean_fps = [_helpers.morgan_fp(m) for m in clean_mols]
        th_smis = clean_tbl.loc[clean_tbl["hop_class"] == "Class_B_True_Hop", "Canonical"].tolist()
        th_mols = [m for c in th_smis if (m := Chem.MolFromSmiles(c)) is not None]

        # REINVENT 4 scaffold metrics on clean hits (IdenticalMurcko, ScaffoldSimilarity<0.70, IdenticalTopological)
        seen_murcko: set[str] = set()
        uniq_murcko_fps: list[Any] = []
        gen_murcko_set: set[str] = set()
        for mol in clean_mols:
            sc = MurckoScaffold.GetScaffoldForMol(mol)
            if sc is None or sc.GetNumAtoms() == 0:
                continue
            sc_smi = Chem.MolToSmiles(sc)
            if sc_smi not in seen_murcko:
                seen_murcko.add(sc_smi)
                uniq_murcko_fps.append(_helpers.morgan_fp(sc))
            try:
                gen_murcko_set.add(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)))
            except Exception:
                pass

        # Test 2: Median wall-clock timing across `timing_repeats` runs
        def _median_ms(fn: Any, *args: Any, **kwargs: Any) -> float:
            samples: list[float] = []
            for _ in range(max(1, timing_repeats)):
                t0 = time.perf_counter()
                fn(*args, **kwargs)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return round(float(np.median(samples)), 2)

        t_circ60 = _median_ms(scorecard.sphere_exclusion_clusters, clean_fps, sim_threshold=0.40)
        t_circ65 = _median_ms(scorecard.sphere_exclusion_clusters, clean_fps, sim_threshold=0.35)
        t_sub_clean = _median_ms(scorecard.unfolded_substructure_count, clean_mols)
        t_sediv_clean = _median_ms(scorecard.sediv_at_k, clean_fps, k=1000, sim_threshold=0.35, seed=42)
        t_r4_scafsim = _median_ms(scorecard.sphere_exclusion_clusters, uniq_murcko_fps, sim_threshold=0.70)

        c60 = len(scorecard.sphere_exclusion_clusters(clean_fps, sim_threshold=0.40))
        c65 = len(scorecard.sphere_exclusion_clusters(clean_fps, sim_threshold=0.35))
        c70 = len(scorecard.sphere_exclusion_clusters(clean_fps, sim_threshold=0.30))
        r4_scafsim70 = len(scorecard.sphere_exclusion_clusters(uniq_murcko_fps, sim_threshold=0.70))
        sub_clean = scorecard.unfolded_substructure_count(clean_mols)
        sub_th = scorecard.unfolded_substructure_count(th_mols)
        sediv_clean_65 = scorecard.sediv_at_k(clean_fps, k=1000, sim_threshold=0.35, seed=42) or 0.0
        sediv_all_65 = scorecard.sediv_at_k(all_fps, k=1000, sim_threshold=0.35, seed=42) or 0.0
        sediv_all_60 = float(summ["sediv_1k"] or 0.0)

        short_lbl = _short_arm_label(arm_label)
        metric_rows.append(
            {
                "arm": arm_label,
                "short_arm": short_lbl,
                "run_id": run_id,
                "group": group,
                "clean_hits": int(summ["clean_hits"]),
                "true_hop_hits": int(summ["true_hop_hits"]),
                "Circ_d60": c60,
                "Circ_d65": c65,
                "Circ_d70": c70,
                "TrueHop_d60": int(summ["true_hop_series"]),
                "Bioiso_d60": int(summ["bioisostere_series"]),
                "R4_IdMurk": len(seen_murcko),
                "R4_ScafSim70": r4_scafsim70,
                "R4_GenMurk": len(gen_murcko_set),
                "Sub_clean": sub_clean,
                "Sub_truehop": sub_th,
                "Sub_all": int(summ["substructures"]),
                "SEDiv_clean1k_d65": round(float(sediv_clean_65), 4),
                "SEDiv_all_d65": round(float(sediv_all_65), 4),
                "SEDiv_all_d60": round(sediv_all_60, 4),
                "top_fused_core_pct": float(summ["top_fused_core_pct"] or 0.0),
                "hv_3d_clean": float(summ["hv_3d_clean"]),
                "hv_3d_true_hop": float(summ["hv_3d_true_hop"]),
            }
        )
        runtime_rows.append(
            {
                "arm": arm_label,
                "short_arm": short_lbl,
                "n_unique": len(all_mols),
                "clean_hits": len(clean_mols),
                "circles_d60_ms": t_circ60,
                "circles_d65_ms": t_circ65,
                "substructures_clean_ms": t_sub_clean,
                "sediv_clean1k_ms": t_sediv_clean,
                "r4_scafsim70_ms": t_r4_scafsim,
                "parse_fp_silly_pass_ms": round(t_gate0_ms, 2),
            }
        )

        # Test 3: Greedy #Circles shadowing ablation
        sh = compute_shadowing_ablation(des_fps, des_clean_flags, sim_threshold=0.40)
        shadow_rows.append({"arm": arm_label, "short_arm": short_lbl, "group": group, **sh})

        # Test 4: Gate-0 & silly_walks calibration
        al_arr = np.asarray(all_aliens, dtype=float)
        gate0_rows.append(
            {
                "arm": arm_label,
                "short_arm": short_lbl,
                "group": group,
                "n_unique": int(summ["n_unique"]),
                "pains_ab_pct": float(summ["pains_ab_pct"]),
                "brenk_pct": float(summ["brenk_pct"]),
                "floppy_chain_gt3_pct": float(summ["floppy_chain_gt3_pct"]),
                "silly_walks_pct": float(summ["silly_walks_pct"] or 0.0),
                "silly_alien_p50": round(float(np.median(al_arr)), 4) if al_arr.size else 0.0,
                "silly_alien_p90": round(float(np.percentile(al_arr, 90)), 4) if al_arr.size else 0.0,
            }
        )

        # Test 5: Flagship ECFP4 < 0.30 blind-spot detailed table
        if group == "flagship":
            flagship_clean_export = clean_tbl[
                [
                    "Canonical",
                    "ROCS",
                    "QED",
                    "SA_raw",
                    "ECFP4_EGCG",
                    "MACCS_EGCG",
                    "GenMurk_EGCG",
                    "chromane",
                    "egcg_lineage",
                    "hop_class",
                    "consec_rotb",
                    "alien_ecfp4_ratio",
                ]
            ].copy()
            for c in ("ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG", "alien_ecfp4_ratio"):
                flagship_clean_export[c] = flagship_clean_export[c].round(4)

            # Compare Top-10 overall clean centroids vs Top-10 Class B True Hop centroids (plus EGCG ref)
            top_overall = leads_df.head(10).copy()
            top_overall["table_group"] = "Flagship_Top10_Overall_ECFP4_lt_0.30"

            th_only = clean_tbl[clean_tbl["hop_class"] == "Class_B_True_Hop"].sort_values(
                by=["ROCS", "QED", "SA_raw", "Canonical"], ascending=[False, False, True, True]
            ).reset_index(drop=True)
            th_fps = [_helpers.morgan_fp(Chem.MolFromSmiles(c)) for c in th_only["Canonical"]]
            th_cidx = scorecard.sphere_exclusion_clusters(th_fps, sim_threshold=0.40)[:10]
            top_th = th_only.iloc[th_cidx].copy().reset_index(drop=True)
            top_th.insert(0, "rank", np.arange(1, len(top_th) + 1))
            top_th["table_group"] = "Flagship_Top10_Class_B_True_Hops"

            ref_row = pd.DataFrame(
                [
                    {
                        "table_group": "Reference_EGCG",
                        "rank": 0,
                        "Canonical": EGCG,
                        "ROCS": 2.0,
                        "QED": round(float(QED.qed(ref_mol)), 4),
                        "SA_raw": round(scorecard._clean_sa_raw(ref_mol, None), 4),
                        "ECFP4_EGCG": round(float(DataStructs.TanimotoSimilarity(ref_fp, ref_fp)), 4),
                        "MACCS_EGCG": round(float(DataStructs.TanimotoSimilarity(ref_maccs, ref_maccs)), 4),
                        "GenMurk_EGCG": round(float(DataStructs.TanimotoSimilarity(ref_gen_fp, ref_gen_fp)), 4),
                        "hop_class": "Reference_EGCG",
                    }
                ]
            )
            keep = [
                "table_group",
                "rank",
                "Canonical",
                "ROCS",
                "QED",
                "SA_raw",
                "ECFP4_EGCG",
                "MACCS_EGCG",
                "GenMurk_EGCG",
                "hop_class",
            ]
            flagship_top_export = pd.concat([ref_row[keep], top_overall[keep], top_th[keep]], ignore_index=True)
            for c in ("ROCS", "QED", "SA_raw", "ECFP4_EGCG", "MACCS_EGCG", "GenMurk_EGCG"):
                flagship_top_export[c] = pd.to_numeric(flagship_top_export[c], errors="coerce").round(4)

    # Append wet-lab NMNAT2 EGCG-analog active calibration row
    if reference_path.is_file():
        gate0_rows.append(_evaluate_reference_calibration(reference_path, known_keys))

    metric_df = pd.DataFrame(metric_rows)
    runtime_df = pd.DataFrame(runtime_rows)
    shadow_df = pd.DataFrame(shadow_rows)
    gate0_df = pd.DataFrame(gate0_rows)

    # Full 12x12 Spearman rank-correlation matrix across all 15 Tier-1 arms
    spearman_mat = pd.DataFrame(index=list(METRIC_COLUMNS), columns=list(METRIC_COLUMNS), dtype=float)
    for m1 in METRIC_COLUMNS:
        for m2 in METRIC_COLUMNS:
            if m1 == m2:
                spearman_mat.loc[m1, m2] = 1.0
            else:
                rho, _ = spearmanr(metric_df[m1], metric_df[m2])
                spearman_mat.loc[m1, m2] = round(float(rho), 4)
    spearman_mat.index.name = "metric"

    metric_df.to_csv(tables_dir / "tier1_12metric_benchmark.tsv", sep="\t", index=False)
    spearman_mat.to_csv(tables_dir / "metric_spearman_matrix.tsv", sep="\t")
    runtime_df.to_csv(tables_dir / "runtime_benchmark.tsv", sep="\t", index=False)
    shadow_df.to_csv(tables_dir / "shadowing_ablation.tsv", sep="\t", index=False)
    gate0_df.to_csv(tables_dir / "gate0_and_sillywalks_calibration.tsv", sep="\t", index=False)

    if flagship_clean_export is not None:
        flagship_clean_export.to_csv(tables_dir / "flagship_ecfp4_blindspot_all_clean.tsv", sep="\t", index=False)
    if flagship_top_export is not None:
        flagship_top_export.to_csv(tables_dir / "flagship_top10_vs_true_hops.tsv", sep="\t", index=False)

    # Test 6: Full 265-run Class B campaign summary tables
    summary_meta: dict[str, Any] = {
        "n_tier1_arms": len(metric_df),
        "rho_circ60_vs_r4_scafsim70": float(spearman_mat.loc["Circ_d60", "R4_ScafSim70"]),
        "rho_circ60_vs_r4_genmurk": float(spearman_mat.loc["Circ_d60", "R4_GenMurk"]),
        "rho_circ60_vs_sub_clean": float(spearman_mat.loc["Circ_d60", "Sub_clean"]),
        "rho_circ60_vs_sediv_clean1k": float(spearman_mat.loc["Circ_d60", "SEDiv_clean1k_d65"]),
        "rho_circ60_vs_sediv_all_d65": float(spearman_mat.loc["Circ_d60", "SEDiv_all_d65"]),
        "rho_circ60_vs_sub_all": float(spearman_mat.loc["Circ_d60", "Sub_all"]),
        "median_circles_d60_ms": round(float(runtime_df["circles_d60_ms"].median()), 2),
        "median_substructures_clean_ms": round(float(runtime_df["substructures_clean_ms"].median()), 2),
    }
    if all_runs_tsv.is_file():
        all_df = pd.read_csv(all_runs_tsv, sep="\t")
        fact_rows: list[dict[str, Any]] = []
        for (sch, cff, inc_q), grp in all_df.groupby(["scheme", "color_ff", "include_qed"]):
            fact_rows.append(
                {
                    "scheme": sch,
                    "color_ff": cff,
                    "include_qed": bool(inc_q),
                    "n_runs": len(grp),
                    "med_clean_series": round(float(grp["clean_hit_series"].median()), 1),
                    "max_clean_series": int(grp["clean_hit_series"].max()),
                    "med_true_hop_series": round(float(grp["true_hop_series"].median()), 1),
                    "max_true_hop_series": int(grp["true_hop_series"].max()),
                    "med_hv_3d_true_hop": round(float(grp["hv_3d_true_hop"].median()), 4),
                    "max_hv_3d_true_hop": round(float(grp["hv_3d_true_hop"].max()), 4),
                    "sum_th_pooled_r1": int(grp["th_pooled_rank1_hits"].sum()),
                    "med_floppy_gt3_pct": round(float(grp["floppy_chain_gt3_pct"].median()), 2),
                    "med_silly_pct": round(float(grp["silly_walks_pct"].dropna().median()), 2),
                }
            )
        fact_df = pd.DataFrame(fact_rows).sort_values(
            by=["max_true_hop_series", "max_hv_3d_true_hop"], ascending=[False, False]
        )
        fact_df.to_csv(tables_dir / "campaign_265_class_b_factorial.tsv", sep="\t", index=False)

        pr_fdef_q = all_df[
            (all_df["scheme"] == "PRCD") & (all_df["color_ff"] == "fdef") & (all_df["include_qed"] == True)  # noqa: E712
        ]
        eps_rows: list[dict[str, Any]] = []
        for eps_val, grp in pr_fdef_q.groupby("epsilon"):
            eps_rows.append(
                {
                    "epsilon": float(eps_val),
                    "n_runs": len(grp),
                    "med_clean_series": round(float(grp["clean_hit_series"].median()), 1),
                    "med_true_hop_series": round(float(grp["true_hop_series"].median()), 1),
                    "max_true_hop_series": int(grp["true_hop_series"].max()),
                    "med_hv_3d_true_hop": round(float(grp["hv_3d_true_hop"].median()), 4),
                    "max_hv_3d_true_hop": round(float(grp["hv_3d_true_hop"].max()), 4),
                    "med_top_fused_core_pct": round(float(grp["top_fused_core_pct"].median()), 2),
                    "max_top_fused_core_pct": round(float(grp["top_fused_core_pct"].max()), 2),
                    "med_floppy_gt3_pct": round(float(grp["floppy_chain_gt3_pct"].median()), 2),
                }
            )
        pd.DataFrame(eps_rows).sort_values("epsilon").to_csv(
            tables_dir / "campaign_265_epsilon_transition.tsv", sep="\t", index=False
        )
        summary_meta["n_campaign_runs"] = len(all_df)

    # Render all 5 publication figures directly from the written TSVs
    from _david.code.micro_studies.diversity_audit.figures import render_all_figures

    render_all_figures(results_dir, all_runs_tsv=all_runs_tsv)
    return write_provenance(output_root, results_dir, extra_metadata=summary_meta)
