"""Generate a 6-panel publication-grade timing benchmark summary figure.

Reads the completed 70-epoch 32-core flagship timing run and 3-epoch 64-core
scaling run from ``_david/output/new_runs/`` and renders a single summary PNG at
``_david/studies/timing_benchmark/timing_benchmark_summary.png``.

Usage::

    python -m _david.code.micro_studies.plot_timing_benchmark
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN_C32 = PROJECT_ROOT / "_david/output/new_runs/20261206_0110_timing_flagship_70ep_c32"
RUN_C64 = PROJECT_ROOT / "_david/output/new_runs/20261206_0231_timing_scale_3ep_c64"
OUT_PNG = PROJECT_ROOT / "_david/studies/timing_benchmark/timing_benchmark_summary.png"

# Colorblind-friendly palette
C_TRAIN_EMB = "#d95f02"  # burnt orange / coral
C_EVAL_EMB = "#e6ab02"  # amber
C_ROCS = "#2563eb"  # blue
C_RELAX = "#0d9488"  # teal
C_RNN = "#7c3aed"  # purple
C_OTHER = "#64748b"  # slate
C_DARK = "#0f172a"  # near-black
C_RED = "#dc2626"  # crimson
C_GREEN = "#16a34a"  # green


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Load timing, RL fit, manifest, and 64-core scaling tables."""
    t32 = pd.read_csv(RUN_C32 / "rl_timing.tsv", sep="\t")
    f32 = pd.read_csv(RUN_C32 / "rl_fit.tsv", sep="\t")
    man32: dict[str, Any] = json.loads((RUN_C32 / "manifest.json").read_text())
    t64 = pd.read_csv(RUN_C64 / "rl_timing.tsv", sep="\t")
    return t32, f32, man32, t64


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean publication axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)
    ax.tick_params(labelsize=9)


def _panel_a_stacked_progression(ax: plt.Axes, t32: pd.DataFrame) -> None:
    """Panel A: Stacked area progression of per-epoch walltime across epochs 1..70."""
    ep = t32["Epoch"].to_numpy()
    tr_emb = (t32["train_embed_workers_s"] + t32["train_embed_merge_s"]).to_numpy()
    ev_emb = (t32["eval_embed_workers_s"] + t32["eval_embed_merge_s"]).to_numpy()
    tr_rocs = (
        t32["train_rocs_workers_s"] + t32["train_sdf_read_s"] + t32["train_rocs_overhead_s"]
    ).to_numpy()
    tr_rel = (
        t32["train_relax_workers_s"] + t32["train_relax_read_s"] + t32["train_relax_write_s"]
    ).to_numpy()
    rnn_pg = (t32["evolve_rnn_s"] + t32["evolve_decode_dedup_s"] + t32["pg_backward_s"]).to_numpy()
    other = np.maximum(
        0.0, t32["accounted_s"].to_numpy() - (tr_emb + ev_emb + tr_rocs + tr_rel + rnn_pg)
    )

    tot_rl = float(t32["epoch_total_s"].sum())
    series = [tr_emb, ev_emb, tr_rocs, tr_rel, rnn_pg, other]
    colors = [C_TRAIN_EMB, C_EVAL_EMB, C_ROCS, C_RELAX, C_RNN, C_OTHER]
    raw_names = [
        "Train Embed (work+merge)",
        "Eval Embed (work+merge)",
        "Train ROCS (work+read+oh)",
        "Train MMFF94s Relax",
        "RNN Evolve + PG Backward",
        "Eval Relax/ROCS + Monitor + Other",
    ]
    labels = [
        f"{name} ({100.0 * float(arr.sum()) / tot_rl:.1f}%, {float(arr.sum()) / 3600.0:.2f} h)"
        for name, arr in zip(raw_names, series, strict=True)
    ]

    ax.stackplot(ep, *series, labels=labels, colors=colors, alpha=0.88, linewidth=0.2)

    # 7-epoch centered rolling trend of epoch_total_s
    roll = t32["epoch_total_s"].rolling(window=7, center=True, min_periods=3).mean().to_numpy()
    early_mean = float(t32["epoch_total_s"].iloc[:10].mean())
    late_mean = float(t32["epoch_total_s"].iloc[-10:].mean())
    pct_drop = 100.0 * (late_mean / early_mean - 1.0)
    ax.plot(
        ep,
        roll,
        color=C_DARK,
        linewidth=2.2,
        linestyle="--",
        label=f"7-ep rolling total ({early_mean:.0f}s -> {late_mean:.0f}s, {pct_drop:+.1f}%)",
    )

    ax.set_xlim(1, int(ep[-1]))
    ax.set_ylim(0, max(float(t32["epoch_total_s"].max()) * 1.34, 1380.0))
    ax.set_xlabel("RL Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Walltime per Epoch (s)", fontsize=10, fontweight="bold")
    ax.set_title("A. Per-Epoch Walltime Breakdown Across Training (32 Cores)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(
        loc="upper right",
        fontsize=7.6,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cbd5e1",
        ncol=1,
    )
    _style_axis(ax)


def _panel_b_actual_vs_ideal(
    ax: plt.Axes, t32: pd.DataFrame, man32: dict[str, Any]
) -> None:
    """Panel B: Summary walltime budget comparing Actual vs Ideal balanced (CPU/32)."""
    tr_emb_act = float(t32["train_embed_workers_s"].sum()) / 3600.0
    tr_emb_id = float((t32["train_embed_cpu_s"] / 32.0).sum()) / 3600.0
    ev_emb_act = float(t32["eval_embed_workers_s"].sum()) / 3600.0
    ev_emb_id = float((t32["eval_embed_cpu_s"] / 32.0).sum()) / 3600.0
    tr_rocs_act = float(t32["train_rocs_workers_s"].sum()) / 3600.0
    tr_rocs_id = float((t32["train_rocs_cpu_s"] / 32.0).sum()) / 3600.0
    tr_rel_act = float(t32["train_relax_workers_s"].sum()) / 3600.0
    tr_rel_id = float((t32["train_relax_cpu_s"] / 32.0).sum()) / 3600.0

    rnn_pg_act = float(
        (t32["evolve_rnn_s"] + t32["evolve_decode_dedup_s"] + t32["pg_backward_s"]).sum()
    ) / 3600.0
    tot_rl_h = float(t32["epoch_total_s"].sum()) / 3600.0
    other_io_act = max(
        0.0,
        tot_rl_h - (tr_emb_act + ev_emb_act + tr_rocs_act + tr_rel_act + rnn_pg_act),
    )
    final_s = float(man32.get("timing", {}).get("final_score_s", 0.0))
    final_h = final_s / 3600.0
    final_bd = man32.get("timing", {}).get("final_rocs_breakdown", {})
    final_ideal_h = (
        float(final_bd.get("embed_cpu_s", 0.0))
        + float(final_bd.get("relax_cpu_s", 0.0))
        + float(final_bd.get("rocs_cpu_s", 0.0))
    ) / (32.0 * 3600.0)

    stages = [
        ("Train Embed\n(workers)", tr_emb_act, tr_emb_id, C_TRAIN_EMB, True),
        ("Train ROCS\n(workers)", tr_rocs_act, tr_rocs_id, C_ROCS, True),
        ("Eval Embed\n(workers)", ev_emb_act, ev_emb_id, C_EVAL_EMB, True),
        ("Train Relax\n(workers)", tr_rel_act, tr_rel_id, C_RELAX, True),
        ("Other / I/O /\nEval Relax+ROCS", other_io_act, other_io_act, C_OTHER, False),
        ("RNN Evolve +\nPG Backward", rnn_pg_act, rnn_pg_act, C_RNN, False),
        ("Final 5k\nScoring", final_h, final_ideal_h, "#0284c7", True),
    ]
    # Reverse so largest is on top
    stages = stages[::-1]
    y = np.arange(len(stages))
    h = 0.62

    for idx, (_lbl, act, ideal, color, has_parallel) in enumerate(stages):
        if has_parallel and ideal < act:
            ax.barh(idx, ideal, height=h, color=color, alpha=0.95, edgecolor=C_DARK, linewidth=0.5)
            ax.barh(
                idx,
                act - ideal,
                left=ideal,
                height=h,
                color=color,
                alpha=0.30,
                hatch="///",
                edgecolor=color,
                linewidth=0.8,
            )
            ratio = act / max(ideal, 1e-6)
            waste = act - ideal
            txt = f"{act:.2f} h  (ideal {ideal:.2f} h | waste {waste:.2f} h, {ratio:.1f}x)"
        else:
            ax.barh(idx, act, height=h, color=color, alpha=0.82, edgecolor=C_DARK, linewidth=0.5)
            txt = f"{act:.2f} h  (serial / I/O)"
        ax.text(act + 0.12, idx, txt, va="center", ha="left", fontsize=8.1, color=C_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in stages], fontsize=8.6)
    ax.set_xlim(0, 12.1)
    ax.set_xlabel("Cumulative 70-Epoch Walltime (Hours)", fontsize=10, fontweight="bold")
    ax.set_title(
        "B. Cumulative Walltime Budget: Actual vs Ideal Balanced (CPU / 32)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    savable_rl = (
        (tr_emb_act - tr_emb_id)
        + (ev_emb_act - ev_emb_id)
        + (tr_rocs_act - tr_rocs_id)
        + (tr_rel_act - tr_rel_id)
    )
    unacc_s = float(t32["unaccounted_s"].sum())
    unacc_pct = 100.0 * unacc_s / float(t32["epoch_total_s"].sum())
    total_run_h = float(man32.get("elapsed_seconds", 0.0)) / 3600.0

    callout = (
        f"Total Run: {total_run_h:.2f} h  (RL: {tot_rl_h:.2f} h + Final/Init: {total_run_h - tot_rl_h:.2f} h)\n"
        f"Savable RL Parallel Waste: {savable_rl:.2f} h ({100.0 * savable_rl / tot_rl_h:.1f}% of RL)\n"
        f"Unaccounted Clock Drift: {unacc_s:.2f} s ({unacc_pct:.3f}%)"
    )
    ax.text(
        0.98,
        0.05,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#94a3b8", "alpha": 0.95},
    )

    legend_handles = [
        Patch(facecolor="#475569", alpha=0.95, edgecolor=C_DARK, label="Ideal Balanced (CPU / 32) or Serial"),
        Patch(facecolor="#475569", alpha=0.30, hatch="///", edgecolor="#475569", label="Straggler / Pool Idle Waste"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.98, 0.28), fontsize=7.8, frameon=True, framealpha=0.92)
    _style_axis(ax)


def _panel_c_effective_cores(ax: plt.Axes, t32: pd.DataFrame) -> None:
    """Panel C: Effective core utilization across epochs vs 32 allocated cores."""
    ep = t32["Epoch"].to_numpy()
    series_spec = [
        ("train_rocs_eff_cores", "Train ROCS", C_ROCS, "-", 1.8),
        ("train_relax_eff_cores", "Train MMFF94s Relax", C_RELAX, "-", 1.8),
        ("epoch_eff_cores", "Whole-Epoch Parallel", C_DARK, "-", 2.0),
        ("train_embed_eff_cores", "Train Embed", C_TRAIN_EMB, "-", 1.8),
        ("eval_rocs_eff_cores", "Eval ROCS (100 mols)", C_EVAL_EMB, "--", 1.4),
    ]

    ax.axhline(32.0, color=C_RED, linestyle="--", linewidth=1.4, label="Allocated Ceiling (32 cores = 100%)")
    ax.axhspan(float(t32["epoch_eff_cores"].mean()), 32.0, color="#fee2e2", alpha=0.28)

    for col, label, color, ls, lw in series_spec:
        vals = t32[col].to_numpy()
        mean_v = float(np.mean(vals))
        ax.plot(
            ep,
            vals,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=0.92,
            label=f"{label} (mean {mean_v:.1f} / 32 = {100.0 * mean_v / 32.0:.0f}%)",
        )

    idle_pct = 100.0 * (1.0 - float(t32["epoch_eff_cores"].mean()) / 32.0)
    ax.text(
        35.5,
        20.5,
        f"~{idle_pct:.0f}% Average Idle Capacity (static sharding + serial timeouts)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff1f2", "edgecolor": "#fca5a5", "alpha": 0.94},
    )

    ax.set_xlim(1, int(ep[-1]))
    ax.set_ylim(0, 39.5)
    ax.set_xlabel("RL Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Effective Cores Utilized (CPU s / Wall s)", fontsize=10, fontweight="bold")
    ax.set_title("C. Effective Core Utilization Across Training (32 Cores Allocated)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#cbd5e1", ncol=2)
    _style_axis(ax)


def _panel_d_straggler_staircase(ax: plt.Axes, t32: pd.DataFrame) -> None:
    """Panel D: Root cause diagnosis — embed shard min/max gap & 4x30s timeout staircase."""
    ep = t32["Epoch"].to_numpy()
    smax = t32["train_embed_shard_max_s"].to_numpy()
    smin = t32["train_embed_shard_min_s"].to_numpy()
    ev_w = t32["eval_embed_workers_s"].to_numpy()

    ax.fill_between(ep, smin, smax, color=C_TRAIN_EMB, alpha=0.14)
    ax.plot(
        ep,
        smax,
        color=C_RED,
        linewidth=1.7,
        label=f"Train Embed Slowest Shard (med {np.median(smax):.0f}s, max {np.max(smax):.0f}s)",
    )
    ax.plot(
        ep,
        ev_w,
        color=C_EVAL_EMB,
        linewidth=1.3,
        marker="o",
        markersize=3.2,
        alpha=0.92,
        label=f"Eval Embed Walltime (100 mols, med {np.median(ev_w):.0f}s)",
    )
    ax.plot(
        ep,
        smin,
        color=C_RELAX,
        linewidth=1.6,
        label=f"Train Embed Fastest Shard (med {np.median(smin):.1f}s)",
    )

    for sec, tag in [(30.0, "30s (1x timeout)"), (60.0, "60s (2x)"), (120.0, "120s (4 isomers x 30s)")]:
        ax.axhline(sec, color="#475569", linestyle=":", linewidth=1.1, alpha=0.8)
        ax.text(
            69.3,
            sec + 3.0,
            tag,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#1e293b",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    med_ratio = float(np.median(smax / np.maximum(smin, 0.1)))
    ax.text(
        0.02,
        0.95,
        f"Median Max/Min Shard Ratio: {med_ratio:.0f}x\nEval jumps discretely at 30s / 120s\n(4 stereoisomers run serially on 1 core)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fefce8", "edgecolor": "#fde047", "alpha": 0.92},
    )

    ax.set_xlim(1, int(ep[-1]))
    ax.set_ylim(0, float(np.max(smax)) * 1.15)
    ax.set_xlabel("RL Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Walltime (s)", fontsize=10, fontweight="bold")
    ax.set_title("D. Root Cause: Embed Shard Stragglers & 4x30 s Timeout Staircase", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    _style_axis(ax)


def _panel_e_training_drift(ax: plt.Axes, t32: pd.DataFrame, f32: pd.DataFrame) -> None:
    """Panel E: Normalized % shift in CPU work & conformer counts vs RL convergence."""
    ep = t32["Epoch"].to_numpy()

    def _pct_vs_early(series: pd.Series) -> np.ndarray:
        base = float(series.iloc[:5].mean())
        return 100.0 * (series.to_numpy(dtype=float) / base - 1.0)

    def _delta_10(series: pd.Series) -> float:
        return 100.0 * (float(series.iloc[-10:].mean()) / float(series.iloc[:10].mean()) - 1.0)

    specs = [
        ("train_embed_cpu_s", "Train Embed CPU", C_TRAIN_EMB),
        ("n_confs", "Conformer Count (n_confs)", C_GREEN),
        ("train_rocs_cpu_s", "Train ROCS CPU", C_ROCS),
        ("train_relax_cpu_s", "Train Relax CPU", C_RELAX),
    ]

    ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    lines = []
    for col, label, color in specs:
        y_pct = pd.Series(_pct_vs_early(t32[col])).rolling(5, center=True, min_periods=2).mean().to_numpy()
        d10 = _delta_10(t32[col])
        (ln,) = ax.plot(
            ep,
            y_pct,
            color=color,
            linewidth=2.0,
            label=f"{label} (ep1-10 -> 61-70: {d10:+.1f}%)",
        )
        lines.append(ln)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    (ln_des,) = ax2.plot(
        f32["Epoch"].to_numpy(),
        f32["desired_ratio"].to_numpy(),
        color=C_DARK,
        linestyle="--",
        linewidth=1.6,
        alpha=0.80,
        label=f"Desired Ratio ({f32['desired_ratio'].iloc[0]:.2f} -> {f32['desired_ratio'].iloc[-1]:.2f})",
    )
    (ln_div,) = ax2.plot(
        f32["Epoch"].to_numpy(),
        f32["agent_sediv_1k"].to_numpy(),
        color=C_RNN,
        linestyle=":",
        linewidth=1.7,
        alpha=0.85,
        label=f"Agent SEDiv@1k ({f32['agent_sediv_1k'].iloc[0]:.2f} -> {f32['agent_sediv_1k'].iloc[-1]:.2f})",
    )
    lines.extend([ln_des, ln_div])

    ax.set_xlim(1, int(ep[-1]))
    ax.set_ylim(-78.0, 48.0)
    ax2.set_ylim(-0.28, 1.05)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("RL Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Change vs Epochs 1-5 Baseline (%, 5-ep smooth)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Desired Ratio / Agent SEDiv@1k", fontsize=9.5, fontweight="bold", color="#334155")
    ax2.tick_params(labelsize=9, colors="#334155")
    ax.set_title(
        "E. Opposing Training-Drift Forces: Cleaner SMILES vs More Conformers",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="lower left",
        fontsize=7.3,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cbd5e1",
        ncol=2,
    )
    _style_axis(ax)


def _panel_f_scaling_and_projection(
    ax: plt.Axes, t32: pd.DataFrame, t64: pd.DataFrame
) -> None:
    """Panel F: Core scaling wall (32 vs 64 cores, ep 1-3) & projected bit-identical speedup."""
    def _components(df: pd.DataFrame) -> tuple[float, float, float, float, float, float]:
        tr_emb = float((df["train_embed_workers_s"] + df["train_embed_merge_s"]).mean())
        ev_emb = float((df["eval_embed_workers_s"] + df["eval_embed_merge_s"]).mean())
        tr_rel = float((df["train_relax_workers_s"] + df["train_relax_read_s"] + df["train_relax_write_s"]).mean())
        tr_rocs = float((df["train_rocs_workers_s"] + df["train_sdf_read_s"] + df["train_rocs_overhead_s"]).mean())
        tot = float(df["epoch_total_s"].mean())
        other = max(0.0, tot - (tr_emb + ev_emb + tr_rel + tr_rocs))
        eff = float(df["epoch_eff_cores"].mean())
        return tr_emb, ev_emb, tr_rel, tr_rocs, other, eff

    c32_e3 = _components(t32.iloc[:3])
    c64_e3 = _components(t64)
    c32_70 = _components(t32)

    # Projected bit-identical c32 after dynamic per-isomer embed + single-chunk + LPT relax/ROCS
    # Realistic 1.20x parallel overhead over ideal CPU/32, and eval_embed capped at ~32s (1x30s timeout)
    proj_tr_emb = float((t32["train_embed_cpu_s"] / 32.0).mean()) * 1.20 + float(t32["train_embed_merge_s"].mean()) * 0.5
    proj_ev_emb = max(float((t32["eval_embed_cpu_s"] / 32.0).mean()) * 1.20, 32.0)
    proj_tr_rel = float((t32["train_relax_cpu_s"] / 32.0).mean()) * 1.20 + float((t32["train_relax_read_s"] + t32["train_relax_write_s"]).mean()) * 0.6
    proj_tr_rocs = float((t32["train_rocs_cpu_s"] / 32.0).mean()) * 1.20 + float(t32["train_sdf_read_s"].mean()) * 0.6 + 3.0
    proj_other = c32_70[4] * 0.90  # smaller pool-spawn overhead on eval relax/ROCS
    c32_proj = (proj_tr_emb, proj_ev_emb, proj_tr_rel, proj_tr_rocs, proj_other, 0.0)

    bars = [
        ("Measured c32\n(Ep 1-3)", c32_e3, False),
        ("Measured c64\n(Ep 1-3)", c64_e3, False),
        ("Measured c32\n(70-Ep Mean)", c32_70, False),
        ("Projected c32*\n(Bit-Identical Fix)", c32_proj, True),
    ]

    x = np.arange(len(bars))
    width = 0.56
    seg_colors = [C_TRAIN_EMB, C_EVAL_EMB, C_RELAX, C_ROCS, C_OTHER]
    seg_labels = ["Train Embed", "Eval Embed", "Train Relax", "Train ROCS", "RNN/PG/Eval/Other"]

    for bi, (_lbl, comp, is_proj) in enumerate(bars):
        bottom = 0.0
        for si in range(5):
            val = comp[si]
            ax.bar(
                x[bi],
                val,
                width=width,
                bottom=bottom,
                color=seg_colors[si],
                alpha=0.58 if is_proj else 0.90,
                hatch="///" if is_proj else None,
                edgecolor=C_DARK if is_proj else "white",
                linewidth=0.7,
                label=seg_labels[si] if bi == 0 else None,
            )
            if val >= 65.0:
                ax.text(
                    x[bi],
                    bottom + val / 2.0,
                    f"{val:.0f}s",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="white" if (not is_proj and si in (0, 2, 3, 4)) else C_DARK,
                    bbox=(
                        {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
                        if is_proj
                        else None
                    ),
                )
            bottom += val

        if bi == 0:
            ann = f"{bottom:.0f} s/ep\n({comp[5]:.1f}/32 eff)"
        elif bi == 1:
            speedup = sum(c32_e3[:5]) / bottom
            ann = f"{bottom:.0f} s/ep\n({comp[5]:.1f}/64 eff, {speedup:.2f}x)"
        elif bi == 2:
            ann = f"{bottom:.0f} s/ep\n({bottom * 70 / 3600:.1f} h RL)"
        else:
            speedup_70 = sum(c32_70[:5]) / bottom
            ann = f"~{bottom:.0f} s/ep\n(~{bottom * 70 / 3600:.1f} h RL, {speedup_70:.1f}x)"

        ax.text(
            x[bi],
            bottom + 18.0,
            ann,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_DARK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 1260.0)
    ax.set_ylabel("Mean Walltime per Epoch (s)", fontsize=10, fontweight="bold")
    ax.set_title(
        "F. Core Scaling Wall (32 vs 64 Cores) & Projected Bit-Identical Speedup",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#cbd5e1", ncol=2)
    ax.text(
        0.99,
        0.68,
        "*Projected: CPU/32 x 1.20 + 32s eval cap\n(per-isomer dynamic queue + 1 chunk;\nzero change to conformers or scores)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.9},
    )
    _style_axis(ax)


def main() -> None:
    """Build and save the 6-panel timing benchmark summary figure."""
    t32, f32, man32, t64 = _load_inputs()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(18.5, 12.2), dpi=200, facecolor="white")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.38, wspace=0.24, top=0.91, bottom=0.06, left=0.055, right=0.97)

    _panel_a_stacked_progression(fig.add_subplot(gs[0, 0]), t32)
    _panel_b_actual_vs_ideal(fig.add_subplot(gs[0, 1]), t32, man32)
    _panel_c_effective_cores(fig.add_subplot(gs[1, 0]), t32)
    _panel_d_straggler_staircase(fig.add_subplot(gs[1, 1]), t32)
    _panel_e_training_drift(fig.add_subplot(gs[2, 0]), t32, f32)
    _panel_f_scaling_and_projection(fig.add_subplot(gs[2, 1]), t32, t64)

    total_h = float(man32.get("elapsed_seconds", 0.0)) / 3600.0
    unacc_pct = 100.0 * float(t32["unaccounted_s"].sum()) / float(t32["epoch_total_s"].sum())
    host = man32.get("provenance", {}).get("host", "MetaCentrum")
    fig.suptitle(
        f"DrugEx 3D-ROCS Timing Benchmark — 70-Epoch Flagship "
        f"(32 Cores on {host}, {total_h:.2f} h Total, {unacc_pct:.3f}% Unaccounted)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
        color=C_DARK,
    )

    fig.savefig(OUT_PNG, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
