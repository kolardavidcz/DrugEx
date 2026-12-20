"""Cross-evaluate unoptimized (ETKDGv3) vs optimized (MMFF94s) RL stop arms on a common physical MMFF94s ruler.

Re-scores clean circle centroids from ``unopt`` (``20261111_0444_p_m0e10r4c20q1``) using the exact
MMFF94s conformer relaxation + 4-conformer relaxed EGCG reference bank of ``opt``
(``20261111_0443_p_m1e10r4c20q1``), plus a 20-molecule calibration check on ``opt`` centroids.

Usage:
    $HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.cross_eval_unopt_vs_opt
    $HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.cross_eval_unopt_vs_opt --full
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger

from _david.archive.code.mmff94s import RelaxingConformerGenerator
from _david.code.analysis._helpers import morgan_fp
from _david.code.analysis.metrics import max_consecutive_rotatable_bonds, medchem_flags
from _david.code.rl.config import Config
from _david.code.rl.infra.parallel import use_double_precision_pickling
from _david.code.rl.scorers.rocs import ComboROCSScorer

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OPT_DIR = (
    PROJECT_ROOT
    / "_david/output/QED/PRCD/K4_opt/C20/fdef/e10/20261111_0443_p_m1e10r4c20q1"
)
UNOPT_DIR = (
    PROJECT_ROOT
    / "_david/output/QED/PRCD/K4_raw/C20/fdef/e10/20261111_0444_p_m0e10r4c20q1"
)
OUT_DIR = PROJECT_ROOT / "_david/studies/conformer/unopt_vs_opt_mmff94s_cross_eval"

CLUSTER_SIM = 0.40
SEED = 42


def _extract_clean_circles(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return ``(config, clean_centroids_df)`` ordered by self-ROCS descending."""
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    df = pd.read_csv(run_dir / "final_desired_ratio_at_stop.tsv", sep="\t")
    rocs_col = next(c for c in df.columns if "TanimotoCombo" in c)
    v = df[df["Valid"] == 1].copy()
    v["_rocs"] = pd.to_numeric(v[rocs_col], errors="coerce").fillna(0.0)
    if v["_rocs"].max() <= 1.01:
        v["_rocs"] *= 2.0
    v["_des"] = pd.to_numeric(v["Desired"], errors="coerce").fillna(0).astype(int)
    col = "Canonical" if "Canonical" in v.columns else "SMILES"
    v = v.sort_values(["_rocs", "_des"], ascending=[False, False]).drop_duplicates(subset=[col])
    des = v[v["_des"] == 1].reset_index(drop=True)

    clean_records: list[dict[str, Any]] = []
    clean_fps: list[Any] = []
    for _, row in des.iterrows():
        smi = str(row[col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fl = medchem_flags(mol, include_pains_c=False)
        if fl["pains_ab"] or fl["brenk"]:
            continue
        clean_fps.append(morgan_fp(mol))
        clean_records.append(
            {
                "canonical": smi,
                "self_rocs": float(row["_rocs"]),
                "self_shape": float(row["ShapeTanimoto"]) if "ShapeTanimoto" in row else np.nan,
                "self_color": float(row["ColorTanimoto"]) if "ColorTanimoto" in row else np.nan,
                "qed": float(row["QED"]) if "QED" in row else np.nan,
                "sa_raw": float(row["SA_raw"]) if "SA_raw" in row else np.nan,
                "consec_rotb": int(max_consecutive_rotatable_bonds(mol)),
            }
        )

    centroids_fp: list[Any] = []
    chosen_idx: list[int] = []
    circle_sizes: list[int] = []
    for idx, fp in enumerate(clean_fps):
        if fp is None:
            continue
        if not centroids_fp:
            centroids_fp.append(fp)
            chosen_idx.append(idx)
            circle_sizes.append(1)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, centroids_fp)
        best_pos = int(np.argmax(sims))
        if sims[best_pos] < CLUSTER_SIM:
            centroids_fp.append(fp)
            chosen_idx.append(idx)
            circle_sizes.append(1)
        else:
            circle_sizes[best_pos] += 1

    out_rows: list[dict[str, Any]] = []
    for rank, (orig_i, size) in enumerate(zip(chosen_idx, circle_sizes, strict=True), start=1):
        rec = dict(clean_records[orig_i])
        rec["circle_rank"] = rank
        rec["circle_size"] = size
        out_rows.append(rec)
    return cfg, pd.DataFrame(out_rows)


def _select_stratified_sample(
    df: pd.DataFrame, *, n_top: int, n_deciles: int, per_decile: int, seed: int
) -> pd.DataFrame:
    """Select exact Top-``n_top`` census plus equal-decile stratified sample from the remainder."""
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []

    top = df.iloc[:n_top].copy()
    top["stratum"] = "top40_census"
    top["stratum_N"] = len(top)
    top["stratum_n"] = len(top)
    top["weight"] = 1.0
    parts.append(top)

    rest = df.iloc[n_top:].reset_index(drop=True)
    splits = np.array_split(np.arange(len(rest)), n_deciles)
    for d_idx, idxs in enumerate(splits, start=1):
        n_pop = len(idxs)
        n_take = min(per_decile, n_pop)
        picked = np.sort(rng.choice(idxs, size=n_take, replace=False))
        sub = rest.iloc[picked].copy()
        sub["stratum"] = f"decile_{d_idx:02d}"
        sub["stratum_N"] = n_pop
        sub["stratum_n"] = n_take
        sub["weight"] = n_pop / n_take
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def _select_calibration_sample(df: pd.DataFrame, *, n_deciles: int = 10, per_decile: int = 2, seed: int = SEED) -> pd.DataFrame:
    """Select stratified calibration centroids from ``opt``."""
    rng = np.random.default_rng(seed)
    splits = np.array_split(np.arange(len(df)), n_deciles)
    parts: list[pd.DataFrame] = []
    for d_idx, idxs in enumerate(splits, start=1):
        n_take = min(per_decile, len(idxs))
        picked = np.sort(rng.choice(idxs, size=n_take, replace=False))
        sub = df.iloc[picked].copy()
        sub["stratum"] = f"opt_cal_d{d_idx:02d}"
        sub["stratum_N"] = len(idxs)
        sub["stratum_n"] = n_take
        sub["weight"] = len(idxs) / n_take
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def _stratified_total_and_ci(
    df: pd.DataFrame, mask: np.ndarray, *, n_boot: int = 10_000, seed: int = SEED
) -> dict[str, float]:
    """Horvitz-Thompson stratified total, finite-population SE, and 10k stratified bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    total = 0.0
    var = 0.0
    boot_totals = np.zeros(n_boot, dtype=float)
    n_pop_all = 0
    for _, grp in df.groupby("stratum", sort=True):
        idx = grp.index.to_numpy()
        vals = mask[idx].astype(float)
        n_pop = int(grp["stratum_N"].iloc[0])
        n_sam = len(vals)
        n_pop_all += n_pop
        p_hat = float(vals.mean())
        total += n_pop * p_hat
        if n_sam < n_pop and n_sam > 1:
            fpc = (n_pop - n_sam) / n_pop
            s2 = float(np.var(vals, ddof=1))
            var += (n_pop**2) * fpc * (s2 / n_sam)
            draws = rng.integers(0, n_sam, size=(n_boot, n_sam))
            boot_totals += n_pop * vals[draws].mean(axis=1)
        else:
            boot_totals += n_pop * p_hat

    se = float(np.sqrt(max(var, 0.0)))
    lo_b, hi_b = np.percentile(boot_totals, [2.5, 97.5])
    return {
        "est": round(total, 1),
        "pct": round(100.0 * total / max(n_pop_all, 1), 2),
        "se": round(se, 1),
        "ci95_lo": round(float(lo_b), 1),
        "ci95_hi": round(float(hi_b), 1),
    }


def _weighted_mean_and_ci(
    df: pd.DataFrame, values: np.ndarray, *, n_boot: int = 10_000, seed: int = SEED
) -> dict[str, float]:
    """Stratified population mean and 10k stratified bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    n_pop_all = 0
    total = 0.0
    boot_totals = np.zeros(n_boot, dtype=float)
    for _, grp in df.groupby("stratum", sort=True):
        idx = grp.index.to_numpy()
        vals = values[idx].astype(float)
        n_pop = int(grp["stratum_N"].iloc[0])
        n_sam = len(vals)
        n_pop_all += n_pop
        total += n_pop * float(vals.mean())
        if n_sam < n_pop and n_sam > 1:
            draws = rng.integers(0, n_sam, size=(n_boot, n_sam))
            boot_totals += n_pop * vals[draws].mean(axis=1)
        else:
            boot_totals += n_pop * float(vals.mean())
    mean = total / max(n_pop_all, 1)
    lo_b, hi_b = np.percentile(boot_totals / max(n_pop_all, 1), [2.5, 97.5])
    return {
        "mean": round(float(mean), 4),
        "ci95_lo": round(float(lo_b), 4),
        "ci95_hi": round(float(hi_b), 4),
    }


def _plot_summary(
    unopt_scored: pd.DataFrame,
    summary: dict[str, Any],
    out_png: Path,
) -> None:
    """Render a clean 2-panel summary figure comparing unopt vs opt on the physical MMFF94s ruler."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.07, right=0.97)

    t_opt = summary["thresholds"]["opt_mmff94s_p85"]
    t_unopt = summary["thresholds"]["unopt_self_p85"]

    is_top = unopt_scored["stratum"] == "top40_census"
    rest = unopt_scored[~is_top]
    top = unopt_scored[is_top]

    lo = min(float(unopt_scored["self_rocs"].min()), float(unopt_scored["mmff_rocs"].min())) - 0.04
    hi = max(float(unopt_scored["self_rocs"].max()), float(unopt_scored["mmff_rocs"].max())) + 0.04
    ax1.plot([lo, hi], [lo, hi], "--", color="#64748b", lw=1.2, label="y = x (no shift)", zorder=1)
    ax1.axhline(t_opt, color="#dc2626", lw=1.2, ls=":", label=f"MMFF94s p85 ({t_opt:.3f})", zorder=1)
    ax1.axvline(t_unopt, color="#94a3b8", lw=1.0, ls=":", label=f"ETKDG p85 ({t_unopt:.3f})", zorder=1)

    ax1.scatter(
        rest["self_rocs"],
        rest["mmff_rocs"],
        s=32,
        alpha=0.78,
        color="#2563eb",
        edgecolors="white",
        linewidths=0.4,
        label=f"Ranks 41–973 sample (n={len(rest)})",
        zorder=3,
    )
    ax1.scatter(
        top["self_rocs"],
        top["mmff_rocs"],
        s=42,
        alpha=0.92,
        color="#d97706",
        edgecolors="#1e293b",
        linewidths=0.5,
        label=f"Top-40 census (n={len(top)})",
        zorder=4,
    )
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Self-scored ETKDGv3 TanimotoCombo (unrelaxed)")
    ax1.set_ylabel("Cross-scored MMFF94s TanimotoCombo (relaxed ruler)")
    ax1.set_title("A. Per-Centroid Score Shift Under MMFF94s Relaxation")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    shift = summary["unopt_shift"]
    box_txt = (
        f"Pop. mean Δ = {shift['pop_delta_rocs']['mean']:+.3f} "
        f"[{shift['pop_delta_rocs']['ci95_lo']:+.3f}, {shift['pop_delta_rocs']['ci95_hi']:+.3f}]\n"
        f"Top-40 mean Δ = {shift['top40_mean_delta']:+.3f}\n"
        f"Shape Δ = {shift['pop_delta_shape']['mean']:+.3f} · Color Δ = {shift['pop_delta_color']['mean']:+.3f}\n"
        f"Spearman ρ = {shift['spearman_rho']:.3f} · Drop rate = {shift['pct_dropping']:.1f}%"
    )
    ax1.text(
        0.03,
        0.97,
        box_txt,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Panel B: Clean #Circles across thresholds
    labels = [f"≥ {t_opt:.3f}\n(MMFF94s p85)", "≥ 0.90\n(strong)", "≥ 1.00\n(lead tier)"]
    opt_vals = [
        summary["opt_exact"]["ge_p85"],
        summary["opt_exact"]["ge_090"],
        summary["opt_exact"]["ge_100"],
    ]
    unopt_self_vals = [
        summary["unopt_self_exact"]["ge_p85"],
        summary["unopt_self_exact"]["ge_090"],
        summary["unopt_self_exact"]["ge_100"],
    ]
    unopt_mmff_stats = [
        summary["unopt_mmff_est"]["ge_p85"],
        summary["unopt_mmff_est"]["ge_090"],
        summary["unopt_mmff_est"]["ge_100"],
    ]
    unopt_mmff_vals = [s["est"] for s in unopt_mmff_stats]
    yerr_lo = [max(0.0, s["est"] - s["ci95_lo"]) for s in unopt_mmff_stats]
    yerr_hi = [max(0.0, s["ci95_hi"] - s["est"]) for s in unopt_mmff_stats]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax2.bar(x - w, opt_vals, width=w, color="#0f766e", label="opt (MMFF94s exact)")
    b2 = ax2.bar(x, unopt_self_vals, width=w, color="#93c5fd", edgecolor="#2563eb", lw=0.8, label="unopt (self ETKDGv3)")
    b3 = ax2.bar(
        x + w,
        unopt_mmff_vals,
        width=w,
        color="#dc2626",
        alpha=0.88,
        yerr=[yerr_lo, yerr_hi],
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": "#1e293b"},
        label="unopt (MMFF94s cross ±95% CI)",
    )

    ymax = max(max(opt_vals), max(unopt_self_vals), max(s["ci95_hi"] for s in unopt_mmff_stats))
    ax2.set_ylim(0, ymax * 1.24)
    for bars, is_est in ((b1, False), (b2, False), (b3, True)):
        for idx, bar in enumerate(bars):
            val = bar.get_height()
            top_y = (val + yerr_hi[idx]) if is_est else val
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y + ymax * 0.018,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold" if not is_est or idx == 0 else "normal",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Clean #Circles (PAINS_AB + BRENK free, Tc < 0.40)")
    ax2.set_title("B. Surviving Clean #Circles on Common MMFF94s Ruler")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    cal = summary["calibration_opt"]
    t20_opt = summary["opt_exact"]["top20_rocs"]
    t20_u_self = summary["unopt_self_exact"]["top20_rocs"]
    t20_u_mmff = summary["unopt_mmff_est"]["top20_from_top40_rocs"]
    fig.suptitle(
        "Unoptimized (ETKDGv3) vs. Optimized (MMFF94s) — Common Physical MMFF94s Ruler Cross-Evaluation",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        f"Top-20 Clean Centroid ROCS: opt = {t20_opt:.3f}  |  unopt self = {t20_u_self:.3f}  →  unopt MMFF94s = {t20_u_mmff:.3f}   ·   "
        f"Opt calibration (n={cal['n']}): mean bias = {cal['mean_bias']:+.4f}, median |Δ| = {cal['median_abs_diff']:.1e}",
        ha="center",
        fontsize=9.2,
        color="#334155",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Score all 973 unopt clean centroids instead of stratified 140 sample.")
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    t_start = time.perf_counter()
    use_double_precision_pickling()

    opt_cfg_dict, opt_cent = _extract_clean_circles(OPT_DIR)
    unopt_cfg_dict, unopt_cent = _extract_clean_circles(UNOPT_DIR)

    t_opt = float(opt_cfg_dict["thresholds"][0]) * 2.0
    t_unopt = float(unopt_cfg_dict["thresholds"][0]) * 2.0

    opt_cal_df = _select_calibration_sample(opt_cent, n_deciles=10, per_decile=2, seed=SEED)
    if args.full:
        unopt_sample_df = unopt_cent.copy()
        unopt_sample_df["stratum"] = "full_census"
        unopt_sample_df["stratum_N"] = len(unopt_sample_df)
        unopt_sample_df["stratum_n"] = len(unopt_sample_df)
        unopt_sample_df["weight"] = 1.0
    else:
        unopt_sample_df = _select_stratified_sample(
            unopt_cent, n_top=40, n_deciles=10, per_decile=10, seed=SEED
        )

    opt_cfg = replace(Config.from_dict(opt_cfg_dict), n_jobs=args.n_jobs)
    ref_sdf = OPT_DIR / "reference.sdf"
    scorer = ComboROCSScorer(
        conformer_generator=RelaxingConformerGenerator(
            opt_cfg,
            minimize=bool(opt_cfg_dict.get("minimize", True)),
            dielectric=float(opt_cfg_dict.get("dielectric", 78.4)),
            dielectric_model=int(opt_cfg_dict.get("dielectric_model", 1)),
            max_iterations=int(opt_cfg_dict.get("max_iterations", 500)),
        ),
        references=str(ref_sdf),
        score_type="TanimotoCombo",
        color_ff=opt_cfg.color_ff,
        n_jobs=args.n_jobs,
        show_progress=False,
        alignment_shape_weight=opt_cfg.alignment_shape_weight,
    )

    print(
        f"Scoring {len(opt_cal_df)} opt calibration + {len(unopt_sample_df)} unopt clean centroids "
        f"on MMFF94s ruler (n_jobs={args.n_jobs})...",
        flush=True,
    )
    try:
        t0 = time.perf_counter()
        cal_smis = opt_cal_df["canonical"].tolist()
        cal_scores = scorer.getScores(cal_smis)[:, 0]
        cal_comp = scorer.component_frame(cal_smis)
        opt_cal_df["mmff_rocs"] = cal_scores
        opt_cal_df["mmff_shape"] = cal_comp["ShapeTanimoto"]
        opt_cal_df["mmff_color"] = cal_comp["ColorTanimoto"]
        opt_cal_df["delta_rocs"] = opt_cal_df["mmff_rocs"] - opt_cal_df["self_rocs"]
        cal_wall = time.perf_counter() - t0
        print(
            f"Calibration done in {cal_wall:.1f}s | mean_bias={opt_cal_df['delta_rocs'].mean():+.5f} "
            f"| median_|diff|={opt_cal_df['delta_rocs'].abs().median():.2e} "
            f"| max_|diff|={opt_cal_df['delta_rocs'].abs().max():.2e}",
            flush=True,
        )

        t1 = time.perf_counter()
        u_smis = unopt_sample_df["canonical"].tolist()
        u_scores = scorer.getScores(u_smis)[:, 0]
        u_comp = scorer.component_frame(u_smis)
        unopt_sample_df["mmff_rocs"] = u_scores
        unopt_sample_df["mmff_shape"] = u_comp["ShapeTanimoto"]
        unopt_sample_df["mmff_color"] = u_comp["ColorTanimoto"]
        unopt_sample_df["delta_rocs"] = unopt_sample_df["mmff_rocs"] - unopt_sample_df["self_rocs"]
        unopt_sample_df["delta_shape"] = unopt_sample_df["mmff_shape"] - unopt_sample_df["self_shape"]
        unopt_sample_df["delta_color"] = unopt_sample_df["mmff_color"] - unopt_sample_df["self_color"]
        u_wall = time.perf_counter() - t1
        print(f"Unopt cross-scoring ({len(u_smis)} mols) done in {u_wall:.1f}s", flush=True)
    finally:
        scorer.close()

    # Exact stats on opt & unopt self
    opt_exact = {
        "n_clean_circles": int(len(opt_cent)),
        "ge_p85": int((opt_cent["self_rocs"] >= t_opt).sum()),
        "ge_090": int((opt_cent["self_rocs"] >= 0.90).sum()),
        "ge_100": int((opt_cent["self_rocs"] >= 1.00).sum()),
        "top20_rocs": round(float(opt_cent["self_rocs"].nlargest(20).mean()), 4),
        "top40_rocs": round(float(opt_cent["self_rocs"].nlargest(40).mean()), 4),
        "median_rocs": round(float(opt_cent["self_rocs"].median()), 4),
        "strict_rotb3_circles": int((opt_cent["consec_rotb"] <= 3).sum()),
    }
    unopt_self_exact = {
        "n_clean_circles": int(len(unopt_cent)),
        "ge_p85": int((unopt_cent["self_rocs"] >= t_opt).sum()),
        "ge_090": int((unopt_cent["self_rocs"] >= 0.90).sum()),
        "ge_100": int((unopt_cent["self_rocs"] >= 1.00).sum()),
        "top20_rocs": round(float(unopt_cent["self_rocs"].nlargest(20).mean()), 4),
        "top40_rocs": round(float(unopt_cent["self_rocs"].nlargest(40).mean()), 4),
        "median_rocs": round(float(unopt_cent["self_rocs"].median()), 4),
        "strict_rotb3_circles": int((unopt_cent["consec_rotb"] <= 3).sum()),
    }

    mmff_arr = unopt_sample_df["mmff_rocs"].to_numpy(dtype=float)
    ge_p85_mask = mmff_arr >= t_opt
    ge_090_mask = mmff_arr >= 0.90
    ge_100_mask = mmff_arr >= 1.00
    # Upper-bound survival assuming every multi-member failing circle promotes a surviving member
    upper_bound_mask = ge_p85_mask | (unopt_sample_df["circle_size"].to_numpy() >= 2)
    rotb3_surv_mask = ge_p85_mask & (unopt_sample_df["consec_rotb"].to_numpy() <= 3)

    top40_df = (
        unopt_sample_df.iloc[:40]
        if args.full
        else unopt_sample_df[unopt_sample_df["stratum"] == "top40_census"]
    )
    all_mmff_top20 = float(np.sort(mmff_arr)[-20:].mean())
    top40_mmff_top20 = float(top40_df["mmff_rocs"].nlargest(20).mean())
    top40_mmff_mean = float(top40_df["mmff_rocs"].mean())

    spearman_rho = float(unopt_sample_df["self_rocs"].corr(unopt_sample_df["mmff_rocs"], method="spearman"))
    pearson_r = float(unopt_sample_df["self_rocs"].corr(unopt_sample_df["mmff_rocs"], method="pearson"))

    summary: dict[str, Any] = {
        "mode": "full" if args.full else "stratified_sample",
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "n_jobs": args.n_jobs,
        "thresholds": {
            "opt_mmff94s_p85": round(t_opt, 6),
            "unopt_self_p85": round(t_unopt, 6),
        },
        "calibration_opt": {
            "n": int(len(opt_cal_df)),
            "mean_bias": round(float(opt_cal_df["delta_rocs"].mean()), 6),
            "median_abs_diff": float(opt_cal_df["delta_rocs"].abs().median()),
            "max_abs_diff": float(opt_cal_df["delta_rocs"].abs().max()),
            "frac_within_1e-5": round(float((opt_cal_df["delta_rocs"].abs() <= 1e-5).mean()), 4),
        },
        "opt_exact": opt_exact,
        "unopt_self_exact": unopt_self_exact,
        "unopt_mmff_est": {
            "n_scored": int(len(unopt_sample_df)),
            "ge_p85": _stratified_total_and_ci(unopt_sample_df, ge_p85_mask),
            "ge_p85_upper_bound_if_multimember_promotes": _stratified_total_and_ci(
                unopt_sample_df, upper_bound_mask
            ),
            "ge_090": _stratified_total_and_ci(unopt_sample_df, ge_090_mask),
            "ge_100": _stratified_total_and_ci(unopt_sample_df, ge_100_mask),
            "ge_p85_and_rotb_le3": _stratified_total_and_ci(unopt_sample_df, rotb3_surv_mask),
            "top40_ge_p85": int((top40_df["mmff_rocs"] >= t_opt).sum()),
            "top40_ge_090": int((top40_df["mmff_rocs"] >= 0.90).sum()),
            "top40_ge_100": int((top40_df["mmff_rocs"] >= 1.00).sum()),
            "top40_mean_rocs": round(top40_mmff_mean, 4),
            "top20_from_top40_rocs": round(top40_mmff_top20, 4),
            "top20_from_all_scored_rocs": round(all_mmff_top20, 4),
        },
        "unopt_shift": {
            "pop_delta_rocs": _weighted_mean_and_ci(
                unopt_sample_df, unopt_sample_df["delta_rocs"].to_numpy()
            ),
            "pop_delta_shape": _weighted_mean_and_ci(
                unopt_sample_df, unopt_sample_df["delta_shape"].to_numpy()
            ),
            "pop_delta_color": _weighted_mean_and_ci(
                unopt_sample_df, unopt_sample_df["delta_color"].to_numpy()
            ),
            "pop_mmff_rocs_mean": _weighted_mean_and_ci(
                unopt_sample_df, unopt_sample_df["mmff_rocs"].to_numpy()
            ),
            "top40_mean_delta": round(float(top40_df["delta_rocs"].mean()), 4),
            "sample_median_delta": round(float(unopt_sample_df["delta_rocs"].median()), 4),
            "pct_dropping": round(float(100.0 * (unopt_sample_df["delta_rocs"] < 0).mean()), 1),
            "spearman_rho": round(spearman_rho, 4),
            "pearson_r": round(pearson_r, 4),
            "failing_centroids_n": int((~ge_p85_mask).sum()),
            "failing_singletons_n": int(((~ge_p85_mask) & (unopt_sample_df["circle_size"] == 1)).sum()),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opt_cal_df["arm"] = "opt_calibration"
    unopt_sample_df["arm"] = "unopt_cross"
    combined = pd.concat([opt_cal_df, unopt_sample_df], ignore_index=True)
    combined.to_csv(OUT_DIR / "cross_eval_scores.tsv", sep="\t", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot_summary(unopt_sample_df, summary, OUT_DIR / "unopt_vs_opt_cross_eval.png")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
