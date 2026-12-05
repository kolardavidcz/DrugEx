"""Publication-grade 300-DPI diagnostic figures for the FAIR diversity-metric & filter calibration audit."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from _david.code.micro_studies.diversity_audit.audit import DEFAULT_ALL_RUNS_TSV, METRIC_COLUMNS
from _david.code.rl.config import EGCG

_PALETTE = {
    "navy": "#1a4971",
    "teal": "#0f766e",
    "blue": "#2563eb",
    "amber": "#d97706",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
    "bg_soft": "#f8fafc",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _render_mol_image(smiles: str, width: int = 440, height: int = 300) -> Image.Image:
    """Render a crisp ACS-styled 2D chemical structure on an opaque white canvas."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return Image.new("RGB", (width, height), "white")
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.fixedBondLength = 28.0
    opts.padding = 0.08
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def plot_fig01_heatmap_and_inversion(tables_dir: Path, out_png: Path) -> Path:
    """Fig 1: 12x12 Spearman rank correlation heatmap + rank-inversion slopegraph."""
    _apply_clean_style()
    m_df = pd.read_csv(tables_dir / "tier1_12metric_benchmark.tsv", sep="\t")
    sp_df = pd.read_csv(tables_dir / "metric_spearman_matrix.tsv", sep="\t", index_col=0)

    pretty_names = {
        "Circ_d60": "#Circles (0.60)",
        "Circ_d65": "#Circles (0.65)",
        "Circ_d70": "#Circles (0.70)",
        "TrueHop_d60": "Class B TrueHop",
        "R4_ScafSim70": "R4 ScafSim<0.7",
        "R4_GenMurk": "R4 GenMurk",
        "R4_IdMurk": "R4 IdMurk",
        "Sub_clean": "#Substruct (clean)",
        "Sub_truehop": "#Substruct (Class B)",
        "SEDiv_clean1k_d65": "SEDiv@1k (clean)",
        "SEDiv_all_d65": "SEDiv@1k (all 5k)",
        "Sub_all": "#Substruct (all 5k)",
    }

    fig = plt.figure(figsize=(15.4, 6.8), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28, left=0.11, right=0.96, top=0.86, bottom=0.17)
    fig.suptitle(
        "Figure 1. Clean-Gated Diversity Metrics Converge (ρ = 0.85–0.98), While SEDiv & Unfiltered Metrics Invert Winners",
        fontsize=11.8,
        fontweight="bold",
        color="#0f172a",
    )

    # Panel A: 12x12 Spearman heatmap
    ax_h = fig.add_subplot(gs[0, 0])
    cols = [c for c in METRIC_COLUMNS if c in sp_df.columns]
    mat = sp_df.loc[cols, cols].to_numpy(dtype=float)
    im = ax_h.imshow(mat, cmap="RdYlBu_r", vmin=-0.35, vmax=1.0, aspect="auto")
    lbls = [pretty_names.get(c, c) for c in cols]
    ax_h.set_xticks(np.arange(len(cols)))
    ax_h.set_yticks(np.arange(len(cols)))
    ax_h.set_xticklabels(lbls, rotation=42, ha="right", fontsize=7.6)
    ax_h.set_yticklabels(lbls, fontsize=7.8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = mat[i, j]
            txt_col = "white" if (v > 0.78 or v < -0.15) else "#0f172a"
            ax_h.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="medium")
    # Draw separator between clean-gated block (first 9) and SEDiv/unfiltered block (last 3)
    ax_h.axhline(8.5, color="#0f172a", linewidth=1.8, linestyle="--")
    ax_h.axvline(8.5, color="#0f172a", linewidth=1.8, linestyle="--")
    ax_h.set_title("A. Pairwise Spearman ρ Across All 15 Tier-1 Arms", pad=9)
    cbar = fig.colorbar(im, ax=ax_h, fraction=0.042, pad=0.03)
    cbar.set_label("Spearman ρ", fontsize=8.3)

    # Panel B: Rank-inversion slopegraph across 6 landmark arms
    ax_s = fig.add_subplot(gs[0, 1])
    stages = [
        ("SEDiv_all_d65", "SEDiv@1k\n(all 5k)"),
        ("SEDiv_clean1k_d65", "SEDiv@1k\n(clean hits)"),
        ("R4_IdMurk", "REINVENT 4\nIdMurk"),
        ("Circ_d60", "#Circles\n(d=0.60)"),
        ("TrueHop_d60", "Class B\nTrueHop"),
    ]
    landmarks = [
        ("★ Flagship (fdef M1 K4 +Q)", _PALETTE["teal"], "o", 2.6),
        ("fdef M0 K4 +Q", _PALETTE["blue"], "s", 2.0),
        ("OE_Mills_Dean (catechol)", _PALETTE["amber"], "^", 2.3),
        ("WS def M1 K4 +Q", _PALETTE["purple"], "D", 2.0),
        ("Prior (fdef, M1)", _PALETTE["slate"], "v", 2.2),
        ("EGCG Copy (collapsed)", _PALETTE["red"], "X", 2.2),
    ]
    # Compute rank (1 = best) across all 15 arms for each stage
    ranks_by_stage = {col: m_df[col].rank(ascending=False, method="min") for col, _ in stages}
    x_pos = np.arange(len(stages))
    for short_name, color, marker, lw in landmarks:
        match = m_df.index[m_df["short_arm"] == short_name]
        if len(match) == 0:
            continue
        r_idx = int(match[0])
        ys = [float(ranks_by_stage[col].iloc[r_idx]) for col, _ in stages]
        ax_s.plot(x_pos, ys, color=color, marker=marker, linewidth=lw, markersize=7.2, label=short_name, zorder=4)
        for xi, yi in zip(x_pos, ys, strict=True):
            below = short_name == "★ Flagship (fdef M1 K4 +Q)" and xi == 3
            ax_s.text(
                xi,
                yi + 0.45 if below else yi - 0.42,
                f"#{int(yi)}",
                ha="center",
                va="top" if below else "bottom",
                fontsize=7.0,
                color=color,
                fontweight="bold",
            )

    ax_s.invert_yaxis()
    ax_s.set_ylim(15.8, 0.2)
    ax_s.set_xlim(-0.35, len(stages) - 0.55)
    ax_s.set_xticks(x_pos)
    ax_s.set_xticklabels([lbl for _, lbl in stages], fontsize=8.3)
    ax_s.set_yticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax_s.set_ylabel("Rank Among All 15 Tier-1 Arms (1 = Best)")
    ax_s.set_title("B. Winner Inversion Under SEDiv vs. Collapse Exposure Under Class B", pad=9)
    ax_s.grid(True, axis="y", linestyle="--", alpha=0.35)
    _clean_spines(ax_s)
    ax_s.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=7.8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def plot_fig02_radius_and_speed(tables_dir: Path, out_png: Path) -> Path:
    """Fig 2: #Circles radius contrast (d=0.60/0.65/0.70) + runtime check & #Substructures outlier."""
    _apply_clean_style()
    m_df = pd.read_csv(tables_dir / "tier1_12metric_benchmark.tsv", sep="\t")
    r_df = pd.read_csv(tables_dir / "runtime_benchmark.tsv", sep="\t")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=300)
    plt.subplots_adjust(wspace=0.30, left=0.07, right=0.96, top=0.84, bottom=0.22)
    fig.suptitle(
        "Figure 2. Sphere-Exclusion Radius Trade-Off (d = 0.60 vs. 0.65 vs. 0.70) & Why #Circles Needs No Fast Surrogate at N = 5,000",
        fontsize=11.4,
        fontweight="bold",
        color="#0f172a",
    )

    # Panel A: Grouped bar across 6 landmark arms for d=0.60, 0.65, 0.70 + Flagship/Prior ratio callout
    sel_names = [
        "★ Flagship (fdef M1 K4 +Q)",
        "fdef M0 K4 +Q",
        "fdef M1 K1 +Q",
        "fdef M1 K4 noQ",
        "WS def M1 K4 +Q",
        "Prior (fdef, M1)",
        "OE_Mills_Dean (catechol)",
        "EGCG Copy (collapsed)",
    ]
    sub = m_df[m_df["short_arm"].isin(sel_names)].copy()
    sub["ord"] = sub["short_arm"].map({n: i for i, n in enumerate(sel_names)})
    sub = sub.sort_values("ord").reset_index(drop=True)

    x = np.arange(len(sub))
    w = 0.26
    ax_l.bar(x - w, sub["Circ_d60"], width=w, color=_PALETTE["teal"], label="d = 0.60 (Tc < 0.40) · Ours")
    ax_l.bar(x, sub["Circ_d65"], width=w, color=_PALETTE["blue"], label="d = 0.65 (Tc < 0.35) · Thomas 2021")
    ax_l.bar(x + w, sub["Circ_d70"], width=w, color=_PALETTE["amber"], label="d = 0.70 (Tc < 0.30) · Renz 2024 SI")

    # Compute exact Flagship / Prior ratios for the callout box
    fl_row = m_df[m_df["short_arm"] == "★ Flagship (fdef M1 K4 +Q)"].iloc[0]
    pr_row = m_df[m_df["short_arm"] == "Prior (fdef, M1)"].iloc[0]
    r60 = fl_row["Circ_d60"] / max(1, pr_row["Circ_d60"])
    r65 = fl_row["Circ_d65"] / max(1, pr_row["Circ_d65"])
    r70 = fl_row["Circ_d70"] / max(1, pr_row["Circ_d70"])
    callout = (
        f"Flagship / Prior dynamic range:\n"
        f"• d = 0.60:  {int(fl_row['Circ_d60'])} / {int(pr_row['Circ_d60'])} = {r60:.2f}×  (cleanest)\n"
        f"• d = 0.65:  {int(fl_row['Circ_d65'])} / {int(pr_row['Circ_d65'])} = {r65:.2f}×\n"
        f"• d = 0.70:  {int(fl_row['Circ_d70'])} / {int(pr_row['Circ_d70'])} = {r70:.2f}×  (compressed!)"
    )
    ax_l.text(
        0.98,
        0.96,
        callout,
        transform=ax_l.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(sub["short_arm"], rotation=28, ha="right", fontsize=7.8)
    ax_l.set_ylabel("#Circles Distinct Clean Series")
    ax_l.set_title("A. Radius Sensitivity Across Landmark Arms", pad=8)
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False, fontsize=7.9)
    _clean_spines(ax_l)

    # Panel B: Top = wall-clock timing bars, Bottom = #Substructures vs #Circles outlier check
    ax_r.set_visible(False)
    gs_r = GridSpec(2, 1, height_ratios=[0.85, 1.15], hspace=0.46, left=0.55, right=0.96, top=0.84, bottom=0.14)
    ax_t = fig.add_subplot(gs_r[0, 0])
    ax_b = fig.add_subplot(gs_r[1, 0])

    methods = [
        ("SEDiv@1k\n(clean)", float(r_df["sediv_clean1k_ms"].median()), _PALETTE["slate"]),
        ("#Circles\n(d=0.65)", float(r_df["circles_d65_ms"].median()), _PALETTE["blue"]),
        ("#Circles\n(d=0.60)", float(r_df["circles_d60_ms"].median()), _PALETTE["teal"]),
        ("R4 ScafSim\n(<0.70)", float(r_df["r4_scafsim70_ms"].median()), _PALETTE["purple"]),
        ("#Substruct\n(clean)", float(r_df["substructures_clean_ms"].median()), _PALETTE["amber"]),
    ]
    y_m = np.arange(len(methods))
    ax_t.barh(y_m, [v for _, v, _ in methods], color=[c for _, _, c in methods], height=0.62, alpha=0.9)
    for yi, (_, val, _) in enumerate(methods):
        ax_t.text(val + 5.0, yi, f"{val:.1f} ms", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax_t.set_yticks(y_m)
    ax_t.set_yticklabels([lbl.replace("\n", " ") for lbl, _, _ in methods], fontsize=8.0)
    ax_t.set_xlim(0, max(v for _, v, _ in methods) * 1.28)
    ax_t.set_xlabel("Median Wall-Clock Time per Arm (ms, 15 Arms, N = 5,000)")
    ax_t.set_title("B1. Runtime Reality Check: #Circles Is Sub-Second (< 0.2 s)", pad=7)
    ax_t.grid(True, axis="x", linestyle="--", alpha=0.35)
    _clean_spines(ax_t)

    # Bottom-right scatter: #Circles (d=0.60) vs #Substructures (clean) exposing OE_Mills_Dean inflation
    colors_b = []
    for g in m_df["group"]:
        colors_b.append(
            _PALETTE["teal"]
            if g == "flagship"
            else _PALETTE["red"]
            if g == "collapsed"
            else _PALETTE["amber"]
            if g == "other"
            else _PALETTE["blue"]
            if g == "qed_clean"
            else _PALETTE["slate"]
        )
    ax_b.scatter(
        m_df["Circ_d60"],
        m_df["Sub_clean"],
        c=colors_b,
        s=58,
        edgecolors="#0f172a",
        linewidths=0.65,
        alpha=0.9,
        zorder=3,
    )
    # Fit linear trend excluding OE_Mills_Dean to highlight its positive residual
    non_oe = m_df[m_df["short_arm"] != "OE_Mills_Dean (catechol)"]
    slope, intercept = np.polyfit(non_oe["Circ_d60"], non_oe["Sub_clean"], 1)
    xs_line = np.linspace(float(m_df["Circ_d60"].min()), float(m_df["Circ_d60"].max()), 50)
    ax_b.plot(xs_line, slope * xs_line + intercept, color="#94a3b8", linestyle="--", linewidth=1.1, zorder=2)

    annotate_map = {
        "★ Flagship (fdef M1 K4 +Q)": (-48, 18, "right"),
        "OE_Mills_Dean (catechol)": (12, 14, "left"),
        "fdef M1 K4 noQ": (10, -14, "left"),
        "Prior (fdef, M1)": (10, -10, "left"),
        "EGCG Copy (collapsed)": (10, 4, "left"),
    }
    for short_lbl, (dx, dy, ha) in annotate_map.items():
        row = m_df[m_df["short_arm"] == short_lbl]
        if row.empty:
            continue
        xv = float(row["Circ_d60"].iloc[0])
        yv = float(row["Sub_clean"].iloc[0])
        tag = "OE_Mills_Dean\n(sidechain spam!)" if "OE_" in short_lbl else short_lbl.replace("★ ", "")
        ax_b.annotate(
            tag,
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            ha=ha,
            va="center",
            color="#9a3412" if "OE_" in short_lbl else "#1e293b",
            fontweight="bold" if "OE_" in short_lbl or "Flagship" in short_lbl else "normal",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )
    ax_b.set_ylim(1800, 8650)
    ax_b.set_xlabel("#Circles Distinct Clean Series (d = 0.60)")
    ax_b.set_ylabel("#Substructures on Clean Hits (Unfolded ECFP4)")
    ax_b.set_title("B2. Sidechain Spam Outlier: OE_Mills_Dean Inflates #Substructures", pad=7)
    ax_b.grid(True, linestyle="--", alpha=0.35)
    _clean_spines(ax_b)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def plot_fig03_shadowing_and_gate0(tables_dir: Path, out_png: Path) -> Path:
    """Fig 3: Geometric shadowing schematic + 15-arm shadowing loss + Gate-0 & NMNAT2 calibration."""
    _apply_clean_style()
    sh_df = pd.read_csv(tables_dir / "shadowing_ablation.tsv", sep="\t")
    g0_df = pd.read_csv(tables_dir / "gate0_and_sillywalks_calibration.tsv", sep="\t")

    fig = plt.figure(figsize=(15.4, 7.6), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[0.78, 1.35], width_ratios=[1.05, 1.0], hspace=0.34, wspace=0.34, left=0.14, right=0.97, top=0.88, bottom=0.10)
    fig.suptitle(
        "Figure 3. Why Gate-0 Filtering Must Precede Greedy #Circles (Shadowing Trap) & Wet-Lab NMNAT2 Plausibility Calibration",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Top-spanning Panel A: Conceptual geometric schematic of greedy #Circles shadowing
    ax_sch = fig.add_subplot(gs[0, :])
    ax_sch.set_xlim(0, 10)
    ax_sch.set_ylim(0, 2.7)
    ax_sch.axis("off")
    ax_sch.set_title("A. Mechanism of the Greedy #Circles Shadowing Trap (Why Order of Operations Changes Results)", loc="left", pad=4)

    # Left box: WRONG order (Cluster first -> Filter later)
    ax_sch.add_patch(mpatches.FancyBboxPatch((0.1, 0.12), 4.65, 2.38, boxstyle="round,pad=0.08", facecolor="#fef2f2", edgecolor="#fca5a5", linewidth=1.1))
    ax_sch.text(2.42, 2.26, "WRONG ORDER: #Circles First → Gate-0 Later", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991b1b")
    # Dirty center + circle swallowing clean siblings
    ax_sch.add_patch(mpatches.Circle((1.35, 1.18), 0.78, facecolor="#fecaca", edgecolor="#dc2626", linestyle="--", linewidth=1.2, alpha=0.55))
    ax_sch.scatter([1.35], [1.18], s=125, c="#dc2626", marker="X", zorder=5)
    ax_sch.scatter([1.05, 1.65, 1.52], [0.85, 1.48, 0.88], s=62, c="#0f766e", edgecolors="#0f172a", linewidths=0.6, zorder=5)
    ax_sch.text(1.35, 0.28, "Dirty catechol (ROCS 1.28) picked first;\ndeletes 3 clean siblings inside Tc ≥ 0.40", ha="center", va="center", fontsize=7.2, color="#7f1d1d")
    ax_sch.annotate("", xy=(3.05, 1.18), xytext=(2.25, 1.18), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#991b1b"})
    ax_sch.text(2.65, 1.42, "Stage 2\ndrops PAINS", ha="center", va="center", fontsize=7.0, color="#991b1b", fontweight="bold")
    ax_sch.add_patch(mpatches.Circle((3.85, 1.18), 0.55, facecolor="white", edgecolor="#94a3b8", linestyle=":", linewidth=1.2))
    ax_sch.text(3.85, 1.18, "0 series\nSURVIVE!\n(lost forever)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991b1b")

    # Right box: CORRECT order (Filter first -> #Circles)
    ax_sch.add_patch(mpatches.FancyBboxPatch((5.25, 0.12), 4.65, 2.38, boxstyle="round,pad=0.08", facecolor="#f0fdfa", edgecolor="#5eead4", linewidth=1.1))
    ax_sch.text(7.57, 2.26, "CORRECT ORDER: Gate-0 First → #Circles (Retain Cluster Members)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f766e")
    ax_sch.scatter([6.35], [1.18], s=110, c="#cbd5e1", marker="X", zorder=4)
    ax_sch.text(6.35, 1.52, "PAINS removed\n(0.3 ms)", ha="center", va="center", fontsize=6.9, color="#64748b")
    ax_sch.scatter([6.05, 6.65, 6.52], [0.85, 1.48, 0.88], s=68, c="#0f766e", edgecolors="#0f172a", linewidths=0.6, zorder=5)
    ax_sch.annotate("", xy=(8.05, 1.18), xytext=(7.15, 1.18), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#0f766e"})
    ax_sch.text(7.60, 1.42, "Greedy\n#Circles", ha="center", va="center", fontsize=7.0, color="#0f766e", fontweight="bold")
    ax_sch.add_patch(mpatches.Circle((8.90, 1.18), 0.72, facecolor="#ccfbf1", edgecolor="#0f766e", linewidth=1.3, alpha=0.65))
    ax_sch.scatter([8.90], [1.28], s=115, c="#0f766e", marker="*", edgecolors="#0f172a", linewidths=0.6, zorder=6)
    ax_sch.scatter([8.62, 9.15], [0.95, 0.96], s=48, c="#14b8a6", edgecolors="#0f172a", linewidths=0.5, zorder=5)
    ax_sch.text(8.90, 0.28, "Best clean hit becomes centroid;\n2 backups kept for Stage-2!", ha="center", va="center", fontsize=7.2, color="#115e59")

    # Bottom-Left Panel B: Shadowing loss across all 15 Tier-1 arms
    ax_bl = fig.add_subplot(gs[1, 0])
    sh_ord = sh_df.sort_values("net_series_lost_pct", ascending=True).reset_index(drop=True)
    y = np.arange(len(sh_ord))
    ax_bl.barh(y, sh_ord["net_series_lost_pct"], color=_PALETTE["red"], alpha=0.82, height=0.66, label="% Clean Series Lost by Cluster-First")
    for yi, r in sh_ord.iterrows():
        ax_bl.text(
            float(r["net_series_lost_pct"]) + 0.5,
            yi,
            f"-{int(r['net_series_lost'])} ({r['net_series_lost_pct']:.1f}%) · {r['dirty_centers_pct']:.0f}% wasted",
            va="center",
            fontsize=6.9,
            color="#1e293b",
        )
    ax_bl.set_yticks(y)
    ax_bl.set_yticklabels(sh_ord["short_arm"], fontsize=7.5)
    ax_bl.set_xlim(0, max(20.0, float(sh_ord["net_series_lost_pct"].max()) * 1.65))
    ax_bl.set_xlabel("Clean Series Lost Purely From Wrong Filter Order (%)")
    ax_bl.set_title("B. Measured Shadowing Loss & Wasted Stage-2 Centers (All 15 Arms)", pad=7)
    ax_bl.grid(True, axis="x", linestyle="--", alpha=0.35)
    _clean_spines(ax_bl)

    # Bottom-Right Panel C: Gate-0 liabilities + wet-lab NMNAT2 silly_walks calibration
    ax_br = fig.add_subplot(gs[1, 1])
    g_ord = g0_df.sort_values("silly_walks_pct", ascending=True).reset_index(drop=True)
    yg = np.arange(len(g_ord))
    h = 0.20
    ax_br.barh(yg - 1.5 * h, g_ord["pains_ab_pct"], height=h, color="#b91c1c", label="PAINS_A+B (%)")
    ax_br.barh(yg - 0.5 * h, g_ord["brenk_pct"], height=h, color="#f59e0b", label="BRENK (%)")
    ax_br.barh(yg + 0.5 * h, g_ord["floppy_chain_gt3_pct"], height=h, color="#6366f1", label="Strict rotb > 3 (%)")
    ax_br.barh(yg + 1.5 * h, g_ord["silly_walks_pct"], height=h, color="#0ea5e9", label="SillyWalks > 10% (%)")
    # Highlight wet-lab external reference calibration line
    ref_row = g_ord[g_ord["group"] == "external_ref"]
    if not ref_row.empty:
        ref_silly = float(ref_row["silly_walks_pct"].iloc[0])
        ax_br.axvline(ref_silly, color="#0284c7", linestyle="--", linewidth=1.1, alpha=0.8)
    ax_br.set_yticks(yg)
    ax_br.set_yticklabels(g_ord["short_arm"], fontsize=7.4)
    ax_br.set_xlabel("Prevalence in Unique Valid Molecules (%)")
    ax_br.set_title("C. Gate-0 Liabilities vs. Wet-Lab NMNAT2 Calibration", pad=7)
    ax_br.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax_br.grid(True, axis="x", linestyle="--", alpha=0.35)
    _clean_spines(ax_br)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def plot_fig04_ecfp4_blindspot(tables_dir: Path, out_png: Path) -> Path:
    """Fig 4: ECFP4 < 0.30 blind-spot scatter + embedded 2D structures (EGCG vs Class A clones vs Class B hops)."""
    _apply_clean_style()
    cl_df = pd.read_csv(tables_dir / "flagship_ecfp4_blindspot_all_clean.tsv", sep="\t")
    top_df = pd.read_csv(tables_dir / "flagship_top10_vs_true_hops.tsv", sep="\t")

    fig = plt.figure(figsize=(15.4, 7.2), dpi=300)
    gs_outer = GridSpec(1, 2, width_ratios=[1.02, 1.15], wspace=0.18, left=0.06, right=0.98, top=0.86, bottom=0.10)
    fig.suptitle(
        "Figure 4. Why ECFP4 < 0.30 Alone Passes De-Hydroxylated EGCG Skeletons — And How Class A vs. Class B Separates Them",
        fontsize=11.4,
        fontweight="bold",
        color="#0f172a",
    )

    # Left: ECFP4 vs MACCS scatter of all 2,199 clean Flagship hits colored by GenMurk
    ax_sc = fig.add_subplot(gs_outer[0, 0])
    non_lin = cl_df[~cl_df["egcg_lineage"]]
    lin = cl_df[cl_df["egcg_lineage"]]
    sc1 = ax_sc.scatter(
        non_lin["ECFP4_EGCG"],
        non_lin["MACCS_EGCG"],
        c=non_lin["GenMurk_EGCG"],
        cmap="viridis",
        vmin=0.15,
        vmax=0.95,
        s=18,
        alpha=0.62,
        marker="o",
        label="Non-lineage ring core",
        zorder=2,
    )
    ax_sc.scatter(
        lin["ECFP4_EGCG"],
        lin["MACCS_EGCG"],
        c=lin["GenMurk_EGCG"],
        cmap="viridis",
        vmin=0.15,
        vmax=0.95,
        s=34,
        alpha=0.92,
        marker="^",
        edgecolors="#dc2626",
        linewidths=0.65,
        label="EGCG-lineage / 6,6-benzofused core",
        zorder=3,
    )
    ax_sc.axhline(0.50, color="#dc2626", linestyle="--", linewidth=1.2, label="Class B MACCS < 0.50 gate")
    ax_sc.axvline(0.30, color="#64748b", linestyle=":", linewidth=1.1, label="Legacy ECFP4 < 0.30 gate")

    # Shade Class B quadrant
    ax_sc.add_patch(
        mpatches.Rectangle((0.04, 0.05), 0.26, 0.45, facecolor="#ccfbf1", alpha=0.18, edgecolor="none", zorder=1)
    )
    n_b_hits = int((cl_df["hop_class"] == "Class_B_True_Hop").sum())
    t1_path = tables_dir / "tier1_12metric_benchmark.tsv"
    n_b_series: int | None = None
    if t1_path.is_file():
        t1_df = pd.read_csv(t1_path, sep="\t")
        fl_rows = t1_df[t1_df["group"] == "flagship"]
        if not fl_rows.empty and "TrueHop_d60" in fl_rows.columns:
            n_b_series = int(fl_rows["TrueHop_d60"].iloc[0])
    b_summary = (
        f"({n_b_hits:,} hits → {n_b_series:,} series)"
        if n_b_series is not None
        else f"({n_b_hits:,} hits)"
    )
    ax_sc.text(
        0.295,
        0.072,
        f"Class B True Hops\n{b_summary}\n¬lineage ∧ MACCS<0.50 ∧ GenM<0.55",
        fontsize=7.3,
        color="#0f766e",
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdfa", "edgecolor": "#5eead4", "alpha": 0.94},
        zorder=6,
    )
    ax_sc.text(0.048, 0.805, "BLIND SPOT: Passes ECFP4 < 0.30\nbut retains EGCG skeleton!", fontsize=7.6, color="#991b1b", fontweight="bold")

    # Call out Flagship Rank 1, Rank 2, Rank 3
    overall = top_df[top_df["table_group"] == "Flagship_Top10_Overall_ECFP4_lt_0.30"]
    for rk, dx, dy in ((1, -18, 6), (2, 10, 12), (3, 14, 14)):
        row = overall[overall["rank"] == rk]
        if row.empty:
            continue
        xv, yv, gm = float(row["ECFP4_EGCG"].iloc[0]), float(row["MACCS_EGCG"].iloc[0]), float(row["GenMurk_EGCG"].iloc[0])
        ax_sc.annotate(
            f"Rank #{rk}\n(GenM={gm:.2f})",
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold",
            color="#991b1b",
            ha="right" if dx < 0 else "left",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.9},
            zorder=6,
        )

    cbar = fig.colorbar(sc1, ax=ax_sc, fraction=0.044, pad=0.02)
    cbar.set_label("Generic Murcko Sim to EGCG (GenMurk)", fontsize=8.1)
    ax_sc.set_xlim(0.04, 0.32)
    ax_sc.set_ylim(0.05, 0.88)
    ax_sc.set_xlabel("ECFP4 Tanimoto to EGCG (All Clean Hits Already < 0.30)")
    ax_sc.set_ylabel("MACCS Key Tanimoto to EGCG")
    ax_sc.set_title(f"A. Flagship Clean Hits (n = {len(cl_df):,}): ECFP4 vs. MACCS & GenMurk", pad=8)
    ax_sc.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=6.9, framealpha=0.92)
    ax_sc.grid(True, linestyle="--", alpha=0.30)
    _clean_spines(ax_sc)

    # Right: 2x3 grid of crisp RDKit 2D chemical structures
    gs_mols = gs_outer[0, 1].subgridspec(2, 3, wspace=0.08, hspace=0.22)
    th_top = top_df[top_df["table_group"] == "Flagship_Top10_Class_B_True_Hops"]
    cards: list[tuple[str, str, str, str]] = [
        ("Reference: EGCG", EGCG, "8 phenolic -OH (PAINS)\nROCS=2.00 · QED=0.21", "#1e293b"),
    ]
    for rk, title in ((1, "Class A · Rank #1 (Chromane)"), (3, "Class A · Rank #3 (Tetralin)")):
        r = overall[overall["rank"] == rk].iloc[0]
        cards.append(
            (
                title,
                str(r["Canonical"]),
                f"ROCS={r['ROCS']:.2f} · E4={r['ECFP4_EGCG']:.2f}\nMACCS={r['MACCS_EGCG']:.2f} · GenM={r['GenMurk_EGCG']:.2f}",
                "#b91c1c",
            )
        )
    for rk, title in ((1, "Class B · Hop #1 (Urea)"), (2, "Class B · Hop #2 (Ketoamide)"), (3, "Class B · Hop #3 (Morpholine)")):
        r = th_top[th_top["rank"] == rk].iloc[0]
        cards.append(
            (
                title,
                str(r["Canonical"]),
                f"ROCS={r['ROCS']:.2f} · E4={r['ECFP4_EGCG']:.2f}\nMACCS={r['MACCS_EGCG']:.2f} · GenM={r['GenMurk_EGCG']:.2f}",
                "#0f766e",
            )
        )

    for idx, (title, smi, cap, col) in enumerate(cards):
        ax_m = fig.add_subplot(gs_mols[idx // 3, idx % 3])
        img = _render_mol_image(smi, width=440, height=300)
        ax_m.imshow(img)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.3 if idx > 0 else 1.5)
        ax_m.set_title(title, fontsize=7.9, fontweight="bold", color=col, pad=4)
        ax_m.set_xlabel(cap, fontsize=7.1, color="#334155", labelpad=3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def plot_fig05_campaign_265_class_b(tables_dir: Path, out_png: Path, *, all_runs_tsv: Path = DEFAULT_ALL_RUNS_TSV) -> Path:
    """Fig 5: All 265 runs Class B landscape (PRCD vs WS) + ε phase transition & K=1 vs K=4."""
    _apply_clean_style()
    all_df = pd.read_csv(all_runs_tsv, sep="\t")
    eps_df = pd.read_csv(tables_dir / "campaign_265_epsilon_transition.tsv", sep="\t")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.93, top=0.84, bottom=0.14)
    fig.suptitle(
        "Figure 5. Full 265-Run Campaign on Strict Class B True Topological Hops: PRCD vs. WS & the ε = 0.10 Anti-Collapse Transition",
        fontsize=11.3,
        fontweight="bold",
        color="#0f172a",
    )

    # Panel A: HV_3D_true_hop vs true_hop_series across all 265 runs
    strata = [
        ("PRCD", True, _PALETTE["teal"], "o", "PRCD +QED"),
        ("PRCD", False, _PALETTE["purple"], "^", "PRCD no-QED"),
        ("WS", True, _PALETTE["blue"], "s", "WS +QED"),
        ("WS", False, _PALETTE["amber"], "D", "WS no-QED"),
    ]
    for sch, inc_q, col, mk, lbl in strata:
        sub = all_df[(all_df["scheme"] == sch) & (all_df["include_qed"] == inc_q)]
        ax_l.scatter(
            sub["hv_3d_true_hop"],
            sub["true_hop_series"],
            c=col,
            marker=mk,
            s=42,
            alpha=0.78,
            edgecolors="#0f172a",
            linewidths=0.45,
            label=f"{lbl} (n={len(sub)})",
            zorder=3,
        )

    # Highlight WS upper bound box
    ws_all = all_df[all_df["scheme"] == "WS"]
    ax_l.axhline(float(ws_all["true_hop_series"].max()), color=_PALETTE["blue"], linestyle="--", linewidth=1.0, alpha=0.75)
    ax_l.text(0.02, float(ws_all["true_hop_series"].max()) + 12, f"WS max = {int(ws_all['true_hop_series'].max())} Class B series (97 runs, 0 Rank-1 hits)", fontsize=7.6, color=_PALETTE["blue"], fontweight="bold")
    ax_l.annotate(
        "Top-10 runs: all PRCD fdef ε=0.10 +QED\n(553–675 Class B series; K1=count, K4=HV)",
        xy=(0.541, 596),
        xytext=(0.14, 610),
        fontsize=7.7,
        fontweight="bold",
        color="#0f766e",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
    )
    ax_l.set_xlabel("Constrained 3D Dominated Hypervolume HV₃D (Class B True Hops)")
    ax_l.set_ylabel("Class B True Topological Hop Series (#Circles, d = 0.60)")
    ax_l.set_title(f"A. All {len(all_df)} Complete Runs: PRCD vs. WS on Non-EGCG Hops", pad=8)
    ax_l.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax_l.grid(True, linestyle="--", alpha=0.35)
    _clean_spines(ax_l)

    # Panel B: PRCD fdef +QED epsilon phase transition (dual axis: Class B series vs Top Fused Core %)
    x_e = np.arange(len(eps_df))
    eps_labels = [f"ε = {e:.2f}\n(n={int(n)})" for e, n in zip(eps_df["epsilon"], eps_df["n_runs"], strict=True)]
    bars = ax_r.bar(
        x_e - 0.16,
        eps_df["med_true_hop_series"],
        width=0.34,
        color=_PALETTE["teal"],
        alpha=0.88,
        label="Median Class B True-Hop Series",
        zorder=3,
    )
    for bar, v in zip(bars, eps_df["med_true_hop_series"], strict=True):
        ax_r.text(bar.get_x() + bar.get_width() / 2, v + 14, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")

    ax_r2 = ax_r.twinx()
    ax_r2.plot(
        x_e + 0.14,
        eps_df["med_top_fused_core_pct"],
        color=_PALETTE["red"],
        marker="o",
        linewidth=2.3,
        markersize=7.5,
        label="Median Top Fused Core Share (%)",
        zorder=5,
    )
    for xi, v in zip(x_e + 0.14, eps_df["med_top_fused_core_pct"], strict=True):
        ax_r2.text(xi + 0.08, v + 1.4, f"{v:.1f}%", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#b91c1c")
    ax_r2.axhline(20.0, color="#dc2626", linestyle=":", linewidth=1.1, alpha=0.75)
    ax_r2.text(-0.34, 20.6, "20% lock-in bound", ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#b91c1c")

    ax_r.set_xticks(x_e)
    ax_r.set_xticklabels(eps_labels, fontsize=8.5)
    ax_r.set_ylim(0, float(eps_df["med_true_hop_series"].max()) * 1.24)
    ax_r2.set_ylim(0, max(35.0, float(eps_df["med_top_fused_core_pct"].max()) * 1.32))
    ax_r.set_ylabel("Median Class B True-Hop Series (#Circles)", color="#0f766e")
    ax_r2.set_ylabel("Median Top Fused Bicyclic Core Share (%)", color="#b91c1c")
    ax_r.set_title("B. PRCD fdef +QED Phase Transition Across Exploration ε", pad=8)
    ax_r.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax_r.spines["top"].set_visible(False)
    ax_r2.spines["top"].set_visible(False)

    # Combined legend
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.9, framealpha=0.92)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def render_all_figures(
    results_dir: Path,
    *,
    all_runs_tsv: Path = DEFAULT_ALL_RUNS_TSV,
) -> list[Path]:
    """Render all 5 FAIR calibration figures from precomputed TSV tables."""
    tables_dir = results_dir / "tables"
    figs_dir = results_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_fig01_heatmap_and_inversion(tables_dir, figs_dir / "fig01_metric_rank_heatmap_and_inversion.png"),
        plot_fig02_radius_and_speed(tables_dir, figs_dir / "fig02_radius_sensitivity_and_speed.png"),
        plot_fig03_shadowing_and_gate0(tables_dir, figs_dir / "fig03_shadowing_and_gate0_calibration.png"),
        plot_fig04_ecfp4_blindspot(tables_dir, figs_dir / "fig04_egcg_ecfp4_blindspot.png"),
        plot_fig05_campaign_265_class_b(
            tables_dir, figs_dir / "fig05_campaign_265_class_b_landscape.png", all_runs_tsv=all_runs_tsv
        ),
    ]
