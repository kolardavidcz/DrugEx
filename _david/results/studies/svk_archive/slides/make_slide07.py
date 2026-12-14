from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 1.2,
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
})

out_root = Path("/home/kolar/DrugEx/_david/output")
out_dir = out_root / "svk_validation" / "slides"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(out_root / "collapse_scan.tsv", sep="\t")
PRIOR_ROCS = 0.725


def compute_pareto(df_sub: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    pts = df_sub[[x_col, y_col, "run"]].dropna().sort_values(x_col, ascending=True)
    front = []
    for i, r1 in pts.iterrows():
        dominated = False
        for j, r2 in pts.iterrows():
            if i == j:
                continue
            if (
                r2[x_col] >= r1[x_col]
                and r2[y_col] >= r1[y_col]
                and (r2[x_col] > r1[x_col] or r2[y_col] > r1[y_col])
            ):
                dominated = True
                break
        if not dominated:
            front.append(r1)
    return pd.DataFrame(front).sort_values(x_col, ascending=True) if front else pd.DataFrame()


def fmt_box(r: pd.Series, badge: str = "") -> str:
    sch = r["axis_scheme"]
    ff = "MMFF94s" if bool(r["axis_minimize"]) else "ETKDG"
    k = int(r["axis_reference_conformers"])
    c = int(r["axis_max_conformers"])
    eps = float(r["axis_epsilon"])
    des = float(r["desired"])
    uniq = float(r["unique"])
    sim = float(r["rocs_median"])
    delta = sim - PRIOR_ROCS
    sign = "+" if delta >= 0 else ""
    prefix = f"{badge} " if badge else ""
    return (
        f"{prefix}{sch} · {ff} · K={k}, C={c}, ε={eps:g}\n"
        f"Des {des:.2f} | Uniq {uniq:.2f} | 3D Sim {sim:.2f} ({sign}{delta:.2f})"
    )


def sim_size(sim_series: pd.Series, scale: float = 1.0) -> np.ndarray:
    """Scale marker area by 3D Similarity so high-3D-Sim gains pop visually."""
    norm = np.clip((sim_series.to_numpy(dtype=float) - 0.68) / (1.28 - 0.68), 0.0, 1.0)
    return (48.0 + 185.0 * (norm ** 1.15)) * scale


sub = df[
    (df["verdict"] != "pilot")
    & (df["state"] == "complete")
    & (df["axis_color_ff"] == "fdef")
    & (df["axis_alignment_shape_weight"] == 0.5)
    & df["axis_include_qed"].astype(bool)
    & (df["axis_epsilon"] > 0.0)
].dropna(subset=["unique", "desired", "rocs_median"]).copy()

prcd_mmff = sub[(sub["axis_scheme"] == "PRCD") & sub["axis_minimize"].astype(bool)].copy()
prcd_etkdg = sub[(sub["axis_scheme"] == "PRCD") & (~sub["axis_minimize"].astype(bool))].copy()
ws_all = sub[sub["axis_scheme"] == "WS"].copy()

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14.4, 6.2), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.0]}
)
fig.subplots_adjust(wspace=0.20, top=0.80, bottom=0.13, left=0.06, right=0.97)

# =========================================================================
# PANEL A: Full Active-Exploration Map (x = [0.47, 0.978], PRCD vs WS)
# =========================================================================
ax1.axvline(0.70, color="#d97706", linestyle="--", linewidth=1.25, alpha=0.75, zorder=2)
ax1.text(0.695, 0.425, "conc <0.70", color="#d97706", fontsize=8.6, fontweight="bold", ha="right", va="center")

ax1.axvline(0.954, color="#64748b", linestyle="--", linewidth=1.25, alpha=0.75, zorder=2)
ax1.text(0.949, 0.785, "prior 0.95", color="#475569", fontsize=8.6, fontweight="bold", ha="right", va="top")

ax1.axhline(0.131, color="#64748b", linestyle="--", linewidth=1.25, alpha=0.75, zorder=2)
ax1.text(
    0.482,
    0.141,
    "Prior Baseline (Des 0.13 | Uniq 0.95 | 3D Sim 0.73)",
    color="#475569",
    fontsize=8.6,
    fontweight="bold",
    va="bottom",
)

# Soft regime cluster tags (minimal, zero point occlusion)
ax1.text(0.555, 0.425, "ε = 0.02\n(conc.)", color="#475569", fontsize=8.6, fontweight="bold", ha="center", va="top")
ax1.text(0.768, 0.710, "ε = 0.05", color="#1e40af", fontsize=9.2, fontweight="bold", ha="center", va="bottom")

# Zoom rectangle around recommended ε = 0.10 zone
zoom_rect = mpatches.FancyBboxPatch(
    (0.878, 0.566),
    0.052,
    0.098,
    boxstyle="round,pad=0.004",
    facecolor="#dcfce7",
    edgecolor="#16a34a",
    linestyle="--",
    linewidth=1.8,
    alpha=0.55,
    zorder=2,
)
ax1.add_patch(zoom_rect)
ax1.text(0.904, 0.678, "ε = 0.10\n(Panel B →)", color="#15803d", fontsize=9.0, fontweight="bold", ha="center", va="bottom")

# Frontiers in Panel A
for grp_df, f_col, f_ls in [
    (prcd_mmff, "#2563eb", "--"),
    (prcd_etkdg, "#0d9488", "-."),
    (ws_all, "#ea580c", ":"),
]:
    front = compute_pareto(grp_df, "unique", "desired")
    if len(front) > 1:
        xs, ys = [front.iloc[0]["unique"]], [front.iloc[0]["desired"]]
        for k in range(len(front) - 1):
            x1, y1 = front.iloc[k]["unique"], front.iloc[k]["desired"]
            x2, y2 = front.iloc[k + 1]["unique"], front.iloc[k + 1]["desired"]
            xs.extend([x1, x2])
            ys.extend([y2, y2])
        ax1.plot(xs, ys, linestyle=f_ls, color=f_col, linewidth=1.9, alpha=0.82, zorder=4)

# Scatter points in Panel A (size ~ 3D Similarity)
ax1.scatter(
    ws_all["unique"], ws_all["desired"],
    s=sim_size(ws_all["rocs_median"], 0.9),
    color="#f97316", marker="^", alpha=0.88, edgecolors="#7c2d12", linewidths=0.95, zorder=5,
)
ax1.scatter(
    prcd_etkdg["unique"], prcd_etkdg["desired"],
    s=sim_size(prcd_etkdg["rocs_median"], 0.9),
    color="#14b8a6", marker="o", alpha=0.88, edgecolors="#134e4a", linewidths=1.0, zorder=6,
)
ax1.scatter(
    prcd_mmff["unique"], prcd_mmff["desired"],
    s=sim_size(prcd_mmff["rocs_median"], 0.9),
    color="#2563eb", marker="D", alpha=0.92, edgecolors="#1e3a8a", linewidths=1.0, zorder=7,
)

# Only TWO clean, zero-overlap callout boxes in Panel A
r_e05 = sub[sub["run"] == "20261111_0441_p_m1e05r4c20q1"].iloc[0]
ax1.scatter([r_e05["unique"]], [r_e05["desired"]], s=210, color="#2563eb", marker="D", edgecolors="#f59e0b", linewidths=2.2, zorder=9)
ax1.annotate(
    fmt_box(r_e05),
    xy=(r_e05["unique"], r_e05["desired"]),
    xytext=(0.485, 0.72),
    fontsize=8.3,
    fontweight="bold",
    color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#2563eb", lw=1.5),
    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.10", color="#2563eb", lw=1.4),
    zorder=10,
)

r_ws = sub[sub["run"] == "20261112_0918_w_e05q1"].iloc[0]
ax1.scatter([r_ws["unique"]], [r_ws["desired"]], s=155, color="#f97316", marker="^", edgecolors="#f59e0b", linewidths=2.2, zorder=9)
ax1.annotate(
    fmt_box(r_ws),
    xy=(r_ws["unique"], r_ws["desired"]),
    xytext=(0.515, 0.255),
    fontsize=8.3,
    fontweight="bold",
    color="#9a3412",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff7ed", edgecolor="#ea580c", lw=1.4),
    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.05", color="#ea580c", lw=1.4),
    zorder=10,
)

ax1.set_xlim(0.47, 0.978)
ax1.set_ylim(0.10, 0.81)
ax1.set_xlabel("Uniqueness Ratio", fontsize=11.0, fontweight="bold", color="#0f172a")
ax1.set_ylabel("Desired Ratio", fontsize=11.0, fontweight="bold", color="#0f172a")
ax1.set_title(f"A. All Active Campaigns (n={len(sub)}, ε > 0): PRCD vs. WS", fontsize=12.0, fontweight="bold", color="#0f172a", pad=10)
ax1.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
ax1.set_axisbelow(True)

# =========================================================================
# PANEL B: Zoom Right into Healthy ε = 0.10 Operating Window
# =========================================================================
z10 = sub[(sub["axis_scheme"] == "PRCD") & (sub["axis_epsilon"] == 0.10)].copy()
z_mmff = z10[z10["axis_minimize"].astype(bool)].copy()
z_etkdg = z10[~z10["axis_minimize"].astype(bool)].copy()

# Draw subtle trend lines for K=4 (C=10 -> C=20 -> C=30) so structure jumps out
for grp, col, ls in [(z_mmff, "#2563eb", "-"), (z_etkdg, "#0d9488", "-")]:
    k4 = grp[grp["axis_reference_conformers"] == 4].sort_values("axis_max_conformers")
    ax2.plot(k4["unique"], k4["desired"], color=col, linestyle=ls, linewidth=1.6, alpha=0.35, zorder=3)

# Scatter zoomed points with clear size = 3D Similarity + K=1 vs K=4 distinction
for grp_df, col, edge, mk in [
    (z_etkdg, "#14b8a6", "#134e4a", "o"),
    (z_mmff, "#2563eb", "#1e3a8a", "D"),
]:
    k4 = grp_df[grp_df["axis_reference_conformers"] == 4]
    k1 = grp_df[grp_df["axis_reference_conformers"] == 1]
    ax2.scatter(
        k1["unique"], k1["desired"],
        s=sim_size(k1["rocs_median"], 1.35),
        color="white", marker=mk, edgecolors=col, linewidths=2.0, alpha=0.95, zorder=5,
    )
    ax2.scatter(
        k4["unique"], k4["desired"],
        s=sim_size(k4["rocs_median"], 1.35),
        color=col, marker=mk, edgecolors=edge, linewidths=1.2, alpha=0.92, zorder=6,
    )

# Micro tags for non-featured points so every dot is readable with tiny text
micro_offsets = {
    "20261111_0450_p_m0e10r1c10q1": ("K1·C10 (0.84)", (0, -14), "#0f766e", "center"),
    "20261111_0450_p_m0e10r1c20q1": ("K1·C20 (0.86)", (-8, 7), "#0f766e", "right"),
    "20261111_0450_p_m0e10r1c30q1": ("K1·C30 (0.83)", (-8, -11), "#0f766e", "right"),
    "20261111_0444_p_m0e10r4c10q1": ("K4·C10 (0.88)", (8, 8), "#0f766e", "left"),
    "20261111_0444_p_m0e10r4c30q1": ("K4·C30 (0.89)", (8, -3), "#0f766e", "left"),
    "20261111_0445_p_m1e10r1c10q1": ("K1·C10 (0.80)", (-9, -3), "#1e40af", "right"),
    "20261111_0444_p_m1e10r1c20q1": ("K1·C20 (0.85)", (0, -15), "#1e40af", "center"),
    "20261112_0455_p_m1e10r1c30q1": ("K1·C30 (0.82)", (0, 11), "#1e40af", "center"),
    "20261111_0441_p_m1e10r4c10q1": ("K4·C10 (0.87)", (8, 9), "#1e40af", "left"),
    "20261111_2103_p_m1e10r4c30q1": ("K4·C30 (0.86)", (9, 5), "#1e40af", "left"),
}

for rid, (lbl, (dx, dy), col, ha) in micro_offsets.items():
    r = z10[z10["run"] == rid].iloc[0]
    ax2.annotate(
        lbl,
        xy=(r["unique"], r["desired"]),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color=col,
        ha=ha,
        va="center",
        zorder=8,
    )

# Showcase BOTH ETKDG (K=4, C=20, ε=0.1) and MMFF94s (K=4, C=20, ε=0.1) clearly
r_etk = z10[z10["run"] == "20261111_0444_p_m0e10r4c20q1"].iloc[0]
ax2.scatter([r_etk["unique"]], [r_etk["desired"]], s=235, color="#14b8a6", marker="o", edgecolors="#f59e0b", linewidths=2.4, zorder=9)
ax2.annotate(
    fmt_box(r_etk),
    xy=(r_etk["unique"], r_etk["desired"]),
    xytext=(0.8785, 0.659),
    fontsize=8.5,
    fontweight="bold",
    color="#134e4a",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#0d9488", lw=1.6),
    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.12", color="#0d9488", lw=1.5),
    zorder=10,
)

r_mmf = z10[z10["run"] == "20261111_0443_p_m1e10r4c20q1"].iloc[0]
ax2.scatter([r_mmf["unique"]], [r_mmf["desired"]], s=245, color="#2563eb", marker="D", edgecolors="#f59e0b", linewidths=2.6, zorder=9)
ax2.annotate(
    fmt_box(r_mmf, "★ Best:"),
    xy=(r_mmf["unique"], r_mmf["desired"]),
    xytext=(0.9005, 0.556),
    fontsize=8.5,
    fontweight="bold",
    color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#eff6ff", edgecolor="#2563eb", lw=1.8),
    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.12", color="#2563eb", lw=1.6),
    zorder=10,
)

ax2.set_xlim(0.876, 0.931)
ax2.set_ylim(0.548, 0.674)
ax2.set_xlabel("Uniqueness Ratio", fontsize=11.0, fontweight="bold", color="#0f172a")
ax2.set_ylabel("Desired Ratio", fontsize=11.0, fontweight="bold", color="#0f172a")
ax2.set_title("B. Zoom: Recommended ε = 0.10 Regime (Filled = K=4, Hollow = K=1)", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
ax2.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
ax2.set_axisbelow(True)

# Clean shared Legend
h_mmff = mlines.Line2D([], [], color="#2563eb", marker="D", linestyle="--", linewidth=1.9, markersize=8.5, markeredgecolor="#1e3a8a", label=f"PRCD · MMFF94s (n={len(prcd_mmff)})")
h_etkdg = mlines.Line2D([], [], color="#14b8a6", marker="o", linestyle="-.", linewidth=1.9, markersize=8.5, markeredgecolor="#134e4a", label=f"PRCD · ETKDG (n={len(prcd_etkdg)})")
h_ws = mlines.Line2D([], [], color="#f97316", marker="^", linestyle=":", linewidth=1.9, markersize=8.5, markeredgecolor="#7c2d12", label=f"WS (n={len(ws_all)})")
h_sz = mlines.Line2D([], [], color="#64748b", marker="o", linestyle="None", markersize=11.0, markerfacecolor="#94a3b8", markeredgecolor="#334155", label="Marker Size = 3D Similarity Gain")

fig.legend(
    handles=[h_mmff, h_etkdg, h_ws, h_sz],
    loc="upper center",
    bbox_to_anchor=(0.515, 0.925),
    ncol=4,
    fontsize=9.5,
    frameon=True,
    facecolor="white",
    edgecolor="#cbd5e1",
)

fig.suptitle(
    "SA + 3D Similarity + QED Navigation (fdef, shape_w = 0.5, ε > 0): Overview & ε = 0.10 Zoom",
    fontsize=13.6,
    fontweight="bold",
    color="#0f172a",
    y=0.975,
)
fig.savefig(out_dir / "slide07_rl_navigation_eff_molecules.png", dpi=220)
plt.close(fig)
print("Successfully rendered two-panel Overview + Zoom slide07_rl_navigation_eff_molecules.png")
