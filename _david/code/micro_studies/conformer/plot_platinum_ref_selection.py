"""Publication-grade comparison figures for the Platinum Diverse 2017 benchmark.

Generates three multi-panel figures (one each for ``K = 1``, ``K = 2``, and ``K = 4``
reference conformers) from ``per_molecule_results.tsv`` produced by
``platinum_ref_selection.py``:

- **Panel A:** Empirical cumulative recovery curve (``% ligands with crystal RMSD <= x``)
  for ``x in [0, 3.0] A`` with reference markers at ``0.5 / 1.0 / 1.5 A``.
- **Panel B:** Nested cumulative recovery bar chart (``<= 0.5 A``, ``<= 1.0 A``,
  ``<= 1.5 A``) plus PubChem3D ``<= RMSD_pred`` diamond markers, ordered best-to-worst.
- **Panel C:** Flexibility-tier profile (``Rigid 0-2`` -> ``Intermediate 3-6`` ->
  ``Flexible >=7`` rotatable bonds) showing median crystal RMSD (lower is better) and
  how the CONFORGE vs. ETKDGv3 gap widens with flexibility.

At ``K = 1``, identical ``#1`` selectors (``CONFORGE_*`` all pick global ``E_min``;
``ETKDG_Butina`` and ``ETKDG_PopMaxMin`` both pick the largest Butina cluster) are
collapsed into their five distinct curves so no line is hidden behind an identical twin.

Usage::

    python -m _david.code.micro_studies.conformer.plot_platinum_ref_selection
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from _david.code.rl.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_STUDY_DIR = (
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "platinum_diverse_ref_selection"
)


@dataclass(frozen=True)
class MethodStyle:
    """Visual styling metadata for one reference-selection method."""

    key: str
    label: str
    k1_label: str
    color: str
    mid_color: str
    light_color: str
    linestyle: str
    linewidth: float
    marker: str
    zorder: int


METHOD_STYLES: dict[str, MethodStyle] = {
    "CONFORGE_Smart_E5": MethodStyle(
        key="CONFORGE_Smart_E5",
        label="CONFORGE_Smart_E5 (ΔE≤5)",
        k1_label="CONFORGE (E_min; all 3)",
        color="#1D4ED8",
        mid_color="#60A5FA",
        light_color="#DBEAFE",
        linestyle="-",
        linewidth=2.5,
        marker="o",
        zorder=8,
    ),
    "CONFORGE_Esort": MethodStyle(
        key="CONFORGE_Esort",
        label="CONFORGE_Esort",
        k1_label="CONFORGE_Esort",
        color="#0F766E",
        mid_color="#2DD4BF",
        light_color="#CCFBF1",
        linestyle="-",
        linewidth=2.3,
        marker="s",
        zorder=7,
    ),
    "CONFORGE_Smart_MaxMin": MethodStyle(
        key="CONFORGE_Smart_MaxMin",
        label="CONFORGE_Smart_MaxMin (ΔE≤10)",
        k1_label="CONFORGE_Smart_MaxMin",
        color="#3B82F6",
        mid_color="#93C5FD",
        light_color="#EFF6FF",
        linestyle="--",
        linewidth=1.9,
        marker="^",
        zorder=5,
    ),
    "ETKDG_UFF_RMSD": MethodStyle(
        key="ETKDG_UFF_RMSD",
        label="ETKDG_UFF_RMSD (McNutt)",
        k1_label="ETKDG_UFF_RMSD (McNutt)",
        color="#7C3AED",
        mid_color="#A78BFA",
        light_color="#EDE9FE",
        linestyle="-.",
        linewidth=2.0,
        marker="D",
        zorder=6,
    ),
    "ETKDG_SP_NoEstat": MethodStyle(
        key="ETKDG_SP_NoEstat",
        label="ETKDG_SP_NoEstat",
        k1_label="ETKDG_SP_NoEstat",
        color="#EA580C",
        mid_color="#FB923C",
        light_color="#FFEDD5",
        linestyle="-",
        linewidth=2.4,
        marker="o",
        zorder=7,
    ),
    "ETKDG_Butina": MethodStyle(
        key="ETKDG_Butina",
        label="ETKDG_Butina (live)",
        k1_label="ETKDG_Butina (incl. PopMaxMin)",
        color="#D97706",
        mid_color="#FBBF24",
        light_color="#FEF3C7",
        linestyle="-",
        linewidth=1.9,
        marker="v",
        zorder=4,
    ),
    "ETKDG_PopMaxMin": MethodStyle(
        key="ETKDG_PopMaxMin",
        label="ETKDG_PopMaxMin",
        k1_label="ETKDG_PopMaxMin",
        color="#BE185D",
        mid_color="#F472B6",
        light_color="#FCE7F3",
        linestyle=":",
        linewidth=2.0,
        marker="P",
        zorder=4,
    ),
    "ETKDG_Random": MethodStyle(
        key="ETKDG_Random",
        label="ETKDG_Random (0.5 Å)",
        k1_label="ETKDG_Random (0.5 Å)",
        color="#64748B",
        mid_color="#94A3B8",
        light_color="#E2E8F0",
        linestyle="--",
        linewidth=1.8,
        marker="X",
        zorder=3,
    ),
}

K1_DISTINCT_METHODS: tuple[str, ...] = (
    "CONFORGE_Smart_E5",
    "ETKDG_SP_NoEstat",
    "ETKDG_UFF_RMSD",
    "ETKDG_Butina",
    "ETKDG_Random",
)
ALL_METHODS: tuple[str, ...] = (
    "CONFORGE_Smart_E5",
    "CONFORGE_Esort",
    "CONFORGE_Smart_MaxMin",
    "ETKDG_UFF_RMSD",
    "ETKDG_SP_NoEstat",
    "ETKDG_PopMaxMin",
    "ETKDG_Butina",
    "ETKDG_Random",
)
FLEX_TIERS: tuple[tuple[str, str], ...] = (
    ("rigid_0_2", "Rigid\n(0–2 RotB)"),
    ("intermediate_3_6", "Intermediate\n(3–6 RotB)"),
    ("flexible_7plus", "Flexible\n(≥7 RotB)"),
)


def _place_non_overlapping_y(values: list[float], min_gap: float) -> list[float]:
    """Adjust label y-positions gently so adjacent annotations never collide."""
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = [0.0] * len(values)
    prev_y = -1e9
    for idx in order:
        y = values[idx]
        if y < prev_y + min_gap:
            y = prev_y + min_gap
        placed[idx] = y
        prev_y = y
    return placed


def plot_budget_figure(
    df: pd.DataFrame,
    budget: str,
    title_suffix: str,
    out_stem: Path,
) -> tuple[Path, Path]:
    """Render one 3-panel comparison figure for ``budget`` (``k1``, ``k2``, or ``k4``)."""
    is_k1 = budget == "k1"
    method_keys = K1_DISTINCT_METHODS if is_k1 else ALL_METHODS
    rmsd_pred = df["rmsd_pred"].to_numpy(dtype=float)

    # Precompute per-method statistics for clean ordering (best <= 1.0 A first, tiebreak median)
    stats: dict[str, dict[str, float | np.ndarray]] = {}
    for m in method_keys:
        vals = df[f"{m}_{budget}_rmsd"].to_numpy(dtype=float)
        ok = np.isfinite(vals)
        v = vals[ok]
        rp = rmsd_pred[ok]
        stats[m] = {
            "vals": v,
            "med": float(np.median(v)),
            "mean": float(np.mean(v)),
            "p90": float(np.percentile(v, 90)),
            "p05": 100.0 * float(np.mean(v <= 0.5)),
            "p10": 100.0 * float(np.mean(v <= 1.0)),
            "p15": 100.0 * float(np.mean(v <= 1.5)),
            "prp": 100.0 * float(np.mean(v <= rp)),
            "n": float(ok.sum()),
        }

    ordered_methods = sorted(
        method_keys,
        key=lambda m: (-float(stats[m]["p10"]), float(stats[m]["med"])),
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig_h = 5.9 if is_k1 else 6.6
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19.2, fig_h),
        gridspec_kw={"width_ratios": [1.28, 1.32, 1.25], "wspace": 0.56},
        facecolor="white",
    )
    ax_cdf, ax_bar, ax_flex = axes

    # ------------------------------------------------------------------
    # Panel A: Empirical CDF (% ligands recovered <= RMSD)
    # ------------------------------------------------------------------
    x_grid = np.linspace(0.0, 3.0, 301)
    for thresh, txt in ((0.5, "0.5 Å"), (1.0, "1.0 Å"), (1.5, "1.5 Å")):
        ax_cdf.axvline(
            thresh,
            color="#94A3B8" if thresh != 1.0 else "#475569",
            linestyle=":" if thresh != 1.0 else "--",
            linewidth=1.0 if thresh != 1.0 else 1.2,
            zorder=1,
        )
        ax_cdf.text(
            thresh + 0.03,
            97.0,
            txt,
            fontsize=8.5,
            color="#475569",
            fontweight="bold" if thresh == 1.0 else "normal",
            va="top",
        )

    for m in ordered_methods:
        st = METHOD_STYLES[m]
        v = np.asarray(stats[m]["vals"], dtype=float)
        y_cdf = 100.0 * np.mean(v[:, None] <= x_grid[None, :], axis=0)
        lbl = st.k1_label if is_k1 else st.label
        ax_cdf.plot(
            x_grid,
            y_cdf,
            label=f"{lbl}  ({float(stats[m]['med']):.3f} Å)",
            color=st.color,
            linestyle=st.linestyle,
            linewidth=st.linewidth,
            zorder=st.zorder,
        )

    ax_cdf.set_xlim(0.0, 3.0)
    ax_cdf.set_ylim(0.0, 102.0)
    ax_cdf.set_xlabel("Heavy-Atom Crystal Pose RMSD (Å)  [lower is better]", fontweight="bold")
    ax_cdf.set_ylabel("Ligands Recovered ≤ RMSD (%)", fontweight="bold")
    ax_cdf.set_title(f"A. Cumulative Crystal Pose Recovery (All N = {len(df):,})", fontweight="bold", pad=10)
    ax_cdf.grid(True, color="#E2E8F0", linewidth=0.7, zorder=0)
    ax_cdf.spines["top"].set_visible(False)
    ax_cdf.spines["right"].set_visible(False)
    ax_cdf.legend(
        loc="lower right",
        fontsize=8.3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        title="Method  (Median RMSD)",
        title_fontsize=8.5,
    )

    # ------------------------------------------------------------------
    # Panel B: Nested Cumulative Threshold Bars (<=0.5, <=1.0, <=1.5 + RMSD_pred)
    # ------------------------------------------------------------------
    y_pos = np.arange(len(ordered_methods))[::-1]
    bar_h = 0.62 if is_k1 else 0.68

    for idx, m in enumerate(ordered_methods):
        y = float(y_pos[idx])
        st = METHOD_STYLES[m]
        p05 = float(stats[m]["p05"])
        p10 = float(stats[m]["p10"])
        p15 = float(stats[m]["p15"])
        prp = float(stats[m]["prp"])

        ax_bar.barh(y, p05, height=bar_h, color=st.color, edgecolor="white", linewidth=0.6, zorder=3)
        ax_bar.barh(
            y,
            max(0.0, p10 - p05),
            left=p05,
            height=bar_h,
            color=st.mid_color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax_bar.barh(
            y,
            max(0.0, p15 - p10),
            left=p10,
            height=bar_h,
            color=st.light_color,
            edgecolor="#CBD5E1",
            linewidth=0.6,
            zorder=3,
        )
        # PubChem3D adaptive RMSD_pred hit-rate marker
        ax_bar.scatter(
            [prp],
            [y],
            marker="D",
            s=46,
            facecolor="white",
            edgecolor="#0F172A",
            linewidth=1.3,
            zorder=6,
        )

        # Crisp inline/right labels
        if p05 >= 8.5:
            ax_bar.text(
                p05 / 2.0,
                y,
                f"{p05:.1f}%",
                color="white",
                fontsize=7.3 if p05 < 14.0 else 8.0,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
            )
        ax_bar.text(
            p15 + 1.6,
            y,
            f"≤1Å: {p10:.1f}%  |  ≤1.5Å: {p15:.1f}%",
            color="#0F172A",
            fontsize=8.3,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=5,
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(
        [
            (METHOD_STYLES[m].k1_label if is_k1 else METHOD_STYLES[m].label)
            for m in ordered_methods
        ],
        fontsize=8.7,
        fontweight="bold",
    )
    max_x = max(float(stats[m]["p15"]) for m in ordered_methods)
    ax_bar.set_xlim(0.0, max(108.0, max_x + 42.0))
    ax_bar.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_xlabel("Ligands Recovered Below Threshold (%)", fontweight="bold")
    ax_bar.set_title("B. Accuracy Thresholds & Adaptive RMSD_pred", fontweight="bold", pad=10)
    ax_bar.grid(True, axis="x", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    legend_b = [
        Patch(facecolor="#334155", edgecolor="white", label="≤ 0.5 Å"),
        Patch(facecolor="#94A3B8", edgecolor="white", label="0.5–1.0 Å (edge = ≤ 1.0 Å)"),
        Patch(facecolor="#E2E8F0", edgecolor="#CBD5E1", label="1.0–1.5 Å (edge = ≤ 1.5 Å)"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#0F172A",
            markeredgewidth=1.3,
            markersize=6,
            label="≤ RMSD_pred (PubChem3D)",
        ),
    ]
    ax_bar.legend(
        handles=legend_b,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.155),
        ncol=2,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.98,
    )

    # ------------------------------------------------------------------
    # Panel C: Flexibility-Tier Median Crystal RMSD Profile
    # ------------------------------------------------------------------
    x_tiers = np.array([0.0, 1.0, 2.0])
    tier_counts = [int((df["flex_bin"] == key).sum()) for key, _ in FLEX_TIERS]
    ax_flex.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_flex.text(
        2.06,
        1.03,
        "1.0 Å bioactive threshold",
        fontsize=8.1,
        color="#475569",
        va="bottom",
        ha="left",
        fontstyle="italic",
    )

    flex_end_vals: list[float] = []
    flex_end_methods: list[str] = []
    y_max_flex = 0.0
    for m in ordered_methods:
        st = METHOD_STYLES[m]
        meds = []
        for tier_key, _ in FLEX_TIERS:
            sub = df.loc[df["flex_bin"] == tier_key, f"{m}_{budget}_rmsd"].to_numpy(dtype=float)
            sub = sub[np.isfinite(sub)]
            meds.append(float(np.median(sub)))
        y_max_flex = max(y_max_flex, max(meds))
        ax_flex.plot(
            x_tiers,
            meds,
            color=st.color,
            linestyle=st.linestyle,
            linewidth=st.linewidth,
            marker=st.marker,
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=st.zorder,
        )
        flex_end_vals.append(meds[-1])
        flex_end_methods.append(m)

    # Non-overlapping right-hand labels on the Flexible (>=7 RotB) tier
    short_names = {
        "CONFORGE_Smart_E5": "CONFORGE" if is_k1 else "CF_Smart_E5",
        "CONFORGE_Esort": "CF_Esort",
        "CONFORGE_Smart_MaxMin": "CF_MaxMin10",
        "ETKDG_UFF_RMSD": "ET_UFF_RMSD",
        "ETKDG_SP_NoEstat": "ET_SP_NoEstat",
        "ETKDG_PopMaxMin": "ET_PopMaxMin",
        "ETKDG_Butina": "ET_Butina",
        "ETKDG_Random": "ET_Random",
    }
    min_gap = 0.085 if is_k1 else 0.078
    placed_y = _place_non_overlapping_y(flex_end_vals, min_gap=min_gap)
    for m, raw_y, lbl_y in zip(flex_end_methods, flex_end_vals, placed_y):
        st = METHOD_STYLES[m]
        short = short_names[m]
        ax_flex.plot([2.03, 2.09], [raw_y, lbl_y], color=st.color, linewidth=0.9, alpha=0.75)
        ax_flex.text(
            2.11,
            lbl_y,
            f"{short} ({raw_y:.2f} Å)",
            color=st.color,
            fontsize=8.1,
            fontweight="bold",
            va="center",
            ha="left",
        )

    ax_flex.set_xlim(-0.18, 3.26)
    ax_flex.set_ylim(0.0, max(y_max_flex, max(placed_y)) + 0.16)
    ax_flex.set_xticks(x_tiers)
    ax_flex.set_xticklabels(
        [f"{label}\n(n={cnt})" for (_, label), cnt in zip(FLEX_TIERS, tier_counts)],
        fontsize=8.8,
        fontweight="bold",
    )
    ax_flex.set_ylabel("Median Crystal Pose RMSD (Å)  [lower is better]", fontweight="bold")
    ax_flex.set_title("C. Scaling Across Flexibility Tiers", fontweight="bold", pad=10)
    ax_flex.grid(True, axis="y", color="#E2E8F0", linewidth=0.7, zorder=0)
    ax_flex.spines["top"].set_visible(False)
    ax_flex.spines["right"].set_visible(False)

    # Overall figure header
    k_eff_cf = float(df[f"CONFORGE_Esort_{budget}_keff"].mean())
    k_eff_et = float(df[f"ETKDG_SP_NoEstat_{budget}_keff"].mean())
    fig.suptitle(
        f"Platinum Diverse 2017 (N = {len(df):,} PDB Crystal Ligands) — {title_suffix}",
        fontsize=14.0,
        fontweight="bold",
        y=0.975,
        color="#0F172A",
    )
    subtitle = (
        f"Zero coordinate leakage (SMILES -> 3D) · Mean K_eff: CONFORGE {k_eff_cf:.2f}, ETKDG {k_eff_et:.2f} · "
        "Cool hues = CONFORGE (MMFF94S_RTOR_NO_ESTAT) · Purple = ETKDG+UFF · Warm hues = unminimized ETKDGv3"
    )
    fig.text(0.5, 0.922, subtitle, ha="center", va="center", fontsize=9.2, color="#475569")

    fig.subplots_adjust(left=0.042, right=0.985, top=0.84, bottom=0.19)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)
    logger.info(f"Saved {png_path} and {svg_path}")
    return png_path, svg_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to render ``K = 1``, ``K = 2``, and ``K = 4`` comparison figures."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=DEFAULT_STUDY_DIR,
        help="Directory containing per_molecule_results.tsv.",
    )
    args = parser.parse_args(argv)

    tsv_path = args.study_dir / "per_molecule_results.tsv"
    df = pd.read_csv(tsv_path, sep="\t")
    fig_dir = args.study_dir / "figures"

    specs = (
        ("k1", "Single Reference Bank (K = 1)", fig_dir / "platinum_k1_comparison"),
        ("k2", "Two-Conformer Reference Bank (K = 2)", fig_dir / "platinum_k2_comparison"),
        ("k4", "Four-Conformer Reference Bank (K = 4 — Thesis Default)", fig_dir / "platinum_k4_comparison"),
    )
    for budget, title, stem in specs:
        plot_budget_figure(df, budget, title, stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
