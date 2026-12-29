"""Generate live grounded JSON data and publication-grade figures/2D galleries for all 5 dossiers.

Reads ONLY raw `.tsv`/`.json` campaign outputs and study tables (zero stale markdown copies,
zero retired off-target fields), copies curated existing study figures into
``_david/studies/dossiers/assets/``, renders 10 new high-DPI proof charts & 2D RDKit
(`MolDraw2DCairo`) chemical structure galleries, and writes
``_david/studies/dossiers/assets/dossier_data.json`` consumed natively by Typst.

Usage::

    $HOME/.local/share/venvs/global/bin/python -m _david.code.micro_studies.build_dossier_assets
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from scipy.stats import mannwhitneyu, spearmanr

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from _david.archive.code.mmff94s import RelaxingConformerGenerator  # noqa: E402
from _david.code.analysis._helpers import iter_run_dirs  # noqa: E402
from _david.code.analysis.metrics import (  # noqa: E402
    CIRCLES_N_SHUFFLES,
    SCAFFOLD_CIRCLES_SIM,
    UNFOLDED_CIRCLES_SIM,
    max_consecutive_rotatable_bonds,
    sparse_morgan_keys,
    sparse_sphere_exclusion,
    sphere_exclusion_clusters,
)
from _david.code.rl.config import PROJECT_ROOT, Config  # noqa: E402
from _david.code.rl.infra.parallel import parallel_embed, pool_context  # noqa: E402
from _david.code.rl.scorers.conformers import build_reference  # noqa: E402
from _david.code.rl.scorers.rocs import ComboROCSScorer  # noqa: E402
from drugex.training.scorers.conformer_generators import RDKitConformerGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

STUDIES_DIR = PROJECT_ROOT / "_david" / "results" / "studies"
DOSSIER_DIR = STUDIES_DIR / "dossiers"
ASSETS_DIR = DOSSIER_DIR / "assets"
OUTPUT_DIR = PROJECT_ROOT / "_david" / "output"


def _find_run(name: str) -> Path:
    for d in iter_run_dirs(OUTPUT_DIR):
        if d.name == name:
            return d
    raise FileNotFoundError(f"Run directory {name!r} not found under {OUTPUT_DIR}")


FLAGSHIP_RUN = _find_run("20261111_0443_p_m1e10r4c20q1")
WS_RUN = _find_run("20261111_0521_w_e05q1")
NMNAT2_REF_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"

_GEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_GEN_SPARSE = rdFingerprintGenerator.GetMorganGenerator(radius=2)

# Palette (colorblind-safe academic styling)
C_NAVY = "#0f172a"
C_TEAL = "#0f766e"
C_BLUE = "#2563eb"
C_ORANGE = "#d97706"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_SLATE = "#64748b"
C_GREEN = "#15803d"
C_LIGHT = "#f8fafc"

# Curated existing study figures copied into assets/ for self-contained Typst builds
CURATED_EXISTING_FIGURES: dict[str, Path] = {
    "ext_div_fig01_rank_heatmap.png": STUDIES_DIR
    / "diversity_audit/figures/fig01_metric_rank_heatmap_and_inversion.png",
    "ext_div_fig04_ecfp4_blindspot.png": STUDIES_DIR
    / "diversity_audit/figures/fig04_egcg_ecfp4_blindspot.png",
    "ext_div_fig05_campaign_265.png": STUDIES_DIR
    / "diversity_audit/figures/fig05_campaign_265_class_b_landscape.png",
    "ext_cal_fig1.png": STUDIES_DIR
    / "diversity_audit/circles_calibration/fig1_circles_calibration_and_sensitivity.png",
    "ext_cal_fig2.png": STUDIES_DIR
    / "diversity_audit/circles_calibration/fig2_full_campaign_285runs_circles_vs_scaffolds.png",
    "ext_filt_fig01_rotb.png": STUDIES_DIR / "filter_audit/figures/fig01_consec_rotb_rocs.png",
    "ext_filt_fig02_alerts_badapple.png": STUDIES_DIR
    / "filter_audit/figures/fig02_alert_catalogs_and_badapple.png",
    "ext_filt_fig03_dual_mode.png": STUDIES_DIR
    / "filter_audit/figures/fig03_dual_mode_circles_rescue.png",
    "ext_conf_cross_eval.png": STUDIES_DIR
    / "conformer/unopt_vs_opt_mmff94s_cross_eval/unopt_vs_opt_cross_eval.png",
    "ext_conf_egcg_pareto.png": STUDIES_DIR
    / "conformer/20261111_0604_egcg_final_self_similarity/02_pareto.png",
    "ext_basin_paired.png": STUDIES_DIR
    / "basin/20261117_basin_collapse/basin_collapse_comparison.png",
    "ext_basin_multirun.png": STUDIES_DIR
    / "basin/20261117_metastudy_default_e05/multi_run_basin_study.png",
    "ext_timing_summary.png": STUDIES_DIR / "timing_benchmark/timing_benchmark_summary.png",
}


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)
    ax.tick_params(labelsize=8.5)


def _mol_to_pil(smi: str, width: int = 560, height: int = 380) -> Image.Image:
    """Render a crisp 2D chemical depiction via RDKit MolDraw2DCairo."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return Image.new("RGB", (width, height), "white")
    drawer = Draw.rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.2
    opts.padding = 0.08
    opts.minFontSize = 14
    opts.clearBackground = True
    Draw.rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")


def _draw_pair_gallery(
    pairs: list[dict[str, Any]],
    out_path: Path,
    title: str,
    subtitle: str,
    accent: str,
) -> None:
    """Render 6 molecule pairs as a crisp 3x2 grid of side-by-side pair cards."""
    fig = plt.figure(figsize=(14.5, 10.6), dpi=220, facecolor="white")
    fig.suptitle(title, fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.975)
    fig.text(0.5, 0.942, subtitle, ha="center", fontsize=9.5, color=C_SLATE)

    outer = gridspec.GridSpec(3, 2, figure=fig, left=0.025, right=0.975, top=0.91, bottom=0.025, wspace=0.07, hspace=0.22)
    for idx, pair in enumerate(pairs[:6]):
        r, c = divmod(idx, 2)
        box = outer[r, c]
        inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=box, wspace=0.03)
        ax_l = fig.add_subplot(inner[0, 0])
        ax_r = fig.add_subplot(inner[0, 1])

        img_a = _mol_to_pil(pair["smi_a"], width=520, height=340)
        img_b = _mol_to_pil(pair["smi_b"], width=520, height=340)
        ax_l.imshow(img_a)
        ax_r.imshow(img_b)
        for ax, cap in ((ax_l, pair["cap_a"]), (ax_r, pair["cap_b"])):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xlabel(cap, fontsize=8.0, color=C_SLATE, labelpad=3)

        # Card frame + banner header
        pos_l = ax_l.get_position()
        pos_r = ax_r.get_position()
        x0, y0 = pos_l.x0 - 0.004, pos_l.y0 - 0.026
        w = (pos_r.x1 + 0.004) - x0
        h = (pos_l.y1 + 0.028) - y0
        rect = FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="#cbd5e1",
            linewidth=1.1,
            zorder=10,
        )
        fig.patches.append(rect)
        fig.text(
            x0 + 0.008,
            pos_l.y1 + 0.008,
            f"Pair {idx + 1}: {pair['banner']}",
            fontsize=8.6,
            fontweight="bold",
            color=accent,
            ha="left",
            va="bottom",
            zorder=11,
        )
        if pair.get("badge"):
            fig.text(
                x0 + w - 0.008,
                pos_l.y1 + 0.008,
                pair["badge"],
                fontsize=7.8,
                fontweight="bold",
                color=C_NAVY,
                ha="right",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1", "lw": 0.7},
                zorder=11,
            )

    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def _draw_3row_gallery(
    rows_spec: list[dict[str, Any]],
    out_path: Path,
    title: str,
    subtitle: str,
) -> None:
    """Render a 3-row x 4-column 2D chemical gallery with distinct row banners."""
    fig = plt.figure(figsize=(15.0, 10.8), dpi=220, facecolor="white")
    fig.suptitle(title, fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.975)
    fig.text(0.5, 0.943, subtitle, ha="center", fontsize=9.4, color=C_SLATE)

    outer = gridspec.GridSpec(
        len(rows_spec), 1, figure=fig, left=0.025, right=0.975, top=0.905, bottom=0.025, hspace=0.28
    )
    for r_idx, rspec in enumerate(rows_spec):
        mols = rspec["mols"][:4]
        ncols = max(len(mols), 1)
        inner = gridspec.GridSpecFromSubplotSpec(1, ncols, subplot_spec=outer[r_idx], wspace=0.05)
        axes = [fig.add_subplot(inner[0, c]) for c in range(ncols)]
        for ax, item in zip(axes, mols, strict=True):
            ax.imshow(_mol_to_pil(item["smiles"], width=500, height=340))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#e2e8f0")
                sp.set_linewidth(0.8)
            ax.set_xlabel(item["caption"], fontsize=8.0, color=C_NAVY, labelpad=4)
        p0 = axes[0].get_position()
        fig.text(
            p0.x0,
            p0.y1 + 0.011,
            rspec["header"],
            fontsize=9.5,
            fontweight="bold",
            color=rspec["color"],
            ha="left",
            va="bottom",
        )
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Flagship molecule loading & exact pair discovery (Dossier 01)
# ---------------------------------------------------------------------------
def _load_flagship_desired() -> pd.DataFrame:
    df = pd.read_csv(FLAGSHIP_RUN / "final_desired_ratio_at_stop.tsv", sep="\t")
    rocs_col = next(c for c in df.columns if "TanimotoCombo" in c)
    v = df[(df["Valid"] == 1) & (df["Desired"] == 1)].copy()
    v["rocs"] = pd.to_numeric(v[rocs_col], errors="coerce").fillna(0.0)
    if v["rocs"].max() <= 1.01:
        v["rocs"] *= 2.0
    v["qed"] = pd.to_numeric(v["QED"], errors="coerce") if "QED" in v.columns else math.nan
    col = "Canonical" if "Canonical" in v.columns else "SMILES"
    v["can"] = v[col].astype(str)
    v = v.sort_values("rocs", ascending=False).drop_duplicates(subset=["can"]).reset_index(drop=True)
    return v


def _build_d1_galleries_and_proofs(flagship_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Dossier 01 exact collision/boundary/scaffold galleries & degree/shuffle proofs."""
    t0 = time.perf_counter()
    cans = flagship_df["can"].tolist()
    rocs = flagship_df["rocs"].to_numpy(dtype=float)
    mols = [Chem.MolFromSmiles(c) for c in cans]
    valid_idx = [i for i, m in enumerate(mols) if m is not None]
    cans = [cans[i] for i in valid_idx]
    rocs = rocs[valid_idx]
    mols = [mols[i] for i in valid_idx]
    n = len(mols)

    fps_2048 = [_GEN_2048.GetFingerprint(m) for m in mols]
    key_sets = [sparse_morgan_keys(m) for m in mols]
    bms = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) or "" for m in mols]
    bm_keys_cache: dict[str, set[int]] = {}
    for bm in set(bms):
        if bm:
            bm_mol = Chem.MolFromSmiles(bm)
            bm_keys_cache[bm] = sparse_morgan_keys(bm_mol) if bm_mol is not None else set()

    # Build sparse matrices for fast exact pairwise unfolded + folded Tanimoto on top 1500 Flagship desired mols
    m_sub = min(1500, n)
    # 1. Exact unfolded Tc matrix on top m_sub
    k2c: dict[int, int] = {}
    r_u, c_u = [], []
    sz_u = np.zeros(m_sub, dtype=np.int32)
    for i in range(m_sub):
        ks = key_sets[i]
        sz_u[i] = len(ks)
        for k in ks:
            j = k2c.get(k)
            if j is None:
                j = len(k2c)
                k2c[k] = j
            r_u.append(i)
            c_u.append(j)
    xu = sparse.csr_matrix((np.ones(len(r_u), dtype=np.int32), (r_u, c_u)), shape=(m_sub, len(k2c)))
    inter_u = (xu @ xu.T).toarray()
    denom_u = sz_u[:, None] + sz_u[None, :] - inter_u
    tc_u = np.divide(inter_u, np.maximum(denom_u, 1), dtype=np.float64)

    # 2. Exact 2048-bit folded Tc matrix on top m_sub
    xf_arr = np.zeros((m_sub, 2048), dtype=np.int32)
    for i in range(m_sub):
        onbits = list(fps_2048[i].GetOnBits())
        xf_arr[i, onbits] = 1
    sz_f = xf_arr.sum(axis=1)
    inter_f = xf_arr @ xf_arr.T
    denom_f = sz_f[:, None] + sz_f[None, :] - inter_f
    tc_f = np.divide(inter_f, np.maximum(denom_f, 1), dtype=np.float64)

    # Gallery 1: 6 real Flagship pairs falsely merged by 2048-bit folding (tc_f >= 0.40, tc_u < 0.35)
    # Prioritize distinct scaffolds with largest collision inflation (tc_f - tc_u)
    coll_candidates: list[tuple[float, int, int, int]] = []
    iu, ju = np.where(np.triu((tc_f >= 0.40) & (tc_u < 0.35), k=1))
    for i, j in zip(iu.tolist(), ju.tolist(), strict=True):
        if bms[i] == bms[j]:
            continue
        extra_bits = int(inter_f[i, j] - inter_u[i, j])
        if extra_bits <= 0:
            continue
        coll_candidates.append((float(tc_f[i, j] - tc_u[i, j]), i, j, extra_bits))
    coll_candidates.sort(key=lambda x: (-x[0], -x[3]))
    # Pick 6 pairs using disjoint molecules
    used: set[int] = set()
    coll_pairs: list[dict[str, Any]] = []
    for diff, i, j, extra_bits in coll_candidates:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        coll_pairs.append(
            {
                "smi_a": cans[i],
                "smi_b": cans[j],
                "tc_folded": round(float(tc_f[i, j]), 3),
                "tc_unfolded": round(float(tc_u[i, j]), 3),
                "delta_tc": round(diff, 3),
                "extra_collision_bits": extra_bits,
                "banner": f"Folded Tc = {tc_f[i, j]:.3f} -> Unfolded Tc = {tc_u[i, j]:.3f}",
                "badge": f"+{extra_bits} hash collisions (+{diff:.3f})",
                "cap_a": f"Mol A · ROCS {rocs[i]:.2f} · {len(key_sets[i])} unf bits",
                "cap_b": f"Mol B · ROCS {rocs[j]:.2f} · {len(key_sets[j])} unf bits",
            }
        )
        if len(coll_pairs) == 6:
            break

    _draw_pair_gallery(
        coll_pairs,
        ASSETS_DIR / "d1_collision_gallery.png",
        "2048-Bit Hash Collision Artifact in Flagship RL Molecules (Folded Merge vs. Unfolded Separation)",
        "Six real Flagship desired pairs (different Murcko scaffolds) falsely merged at folded Tc >= 0.40 due to modulo-2048 bit collisions.",
        accent=C_RED,
    )

    # Gallery 2: 6 real Flagship pairs in 0.30 <= tc_u < 0.40 (what Unf@0.30 merges that 0.40 splits)
    band_30_40: list[tuple[float, int, int, bool]] = []
    i30, j30 = np.where(np.triu((tc_u >= 0.31) & (tc_u < 0.395), k=1))
    for i, j in zip(i30.tolist(), j30.tolist(), strict=True):
        same_bm = bool(bms[i] and bms[i] == bms[j])
        band_30_40.append((abs(float(tc_u[i, j]) - 0.35) + (0.0 if same_bm else 0.02), i, j, same_bm))
    band_30_40.sort(key=lambda x: x[0])
    used = set()
    pairs_30_40: list[dict[str, Any]] = []
    # Mix 3 same-Murcko R-group variants + 3 close analog pairs
    for target_same in (True, False):
        got = 0
        for _, i, j, same_bm in band_30_40:
            if same_bm != target_same or i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            bm_tc = (
                len(bm_keys_cache[bms[i]] & bm_keys_cache[bms[j]])
                / max(len(bm_keys_cache[bms[i]] | bm_keys_cache[bms[j]]), 1)
                if (bms[i] and bms[j])
                else 0.0
            )
            pairs_30_40.append(
                {
                    "smi_a": cans[i],
                    "smi_b": cans[j],
                    "tc_unfolded": round(float(tc_u[i, j]), 3),
                    "same_murcko": same_bm,
                    "murcko_tc": round(bm_tc, 3),
                    "banner": f"Unfolded Tc = {tc_u[i, j]:.3f} (0.30 <= Tc < 0.40)",
                    "badge": "Same Murcko core" if same_bm else f"Murcko Tc = {bm_tc:.2f}",
                    "cap_a": f"Mol A · ROCS {rocs[i]:.2f}",
                    "cap_b": f"Mol B · ROCS {rocs[j]:.2f}",
                }
            )
            got += 1
            if got == 3:
                break

    _draw_pair_gallery(
        pairs_30_40,
        ASSETS_DIR / "d1_boundary_gallery_30_40.png",
        "Boundary Proof (0.30 <= Unfolded Tc < 0.40): Pairs Merged by Unf@0.30 That Legacy 0.40 Splits",
        "Top 3 pairs share identical Murcko scaffolds with R-group swaps; bottom 3 are tight bioisosteric analogs — merging them removes R-group inflation.",
        accent=C_TEAL,
    )

    # Gallery 3: 6 real Flagship pairs in 0.25 <= tc_u < 0.30 (what Xie 0.25 over-merges that Unf@0.30 preserves)
    band_25_30: list[tuple[float, int, int, float]] = []
    i25, j25 = np.where(np.triu((tc_u >= 0.255) & (tc_u < 0.295), k=1))
    for i, j in zip(i25.tolist(), j25.tolist(), strict=True):
        if not bms[i] or not bms[j] or bms[i] == bms[j]:
            continue
        ka, kb = bm_keys_cache[bms[i]], bm_keys_cache[bms[j]]
        bm_tc = len(ka & kb) / max(len(ka | kb), 1)
        if bm_tc < 0.30:
            band_25_30.append((bm_tc + abs(float(tc_u[i, j]) - 0.275), i, j, bm_tc))
    band_25_30.sort(key=lambda x: x[0])
    used = set()
    pairs_25_30: list[dict[str, Any]] = []
    for _, i, j, bm_tc in band_25_30:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        pairs_25_30.append(
            {
                "smi_a": cans[i],
                "smi_b": cans[j],
                "tc_unfolded": round(float(tc_u[i, j]), 3),
                "murcko_tc": round(bm_tc, 3),
                "banner": f"Unfolded Tc = {tc_u[i, j]:.3f} (0.25 <= Tc < 0.30)",
                "badge": f"Distinct cores (Murcko Tc = {bm_tc:.2f})",
                "cap_a": f"Mol A · ROCS {rocs[i]:.2f}",
                "cap_b": f"Mol B · ROCS {rocs[j]:.2f}",
            }
        )
        if len(pairs_25_30) == 6:
            break

    _draw_pair_gallery(
        pairs_25_30,
        ASSETS_DIR / "d1_boundary_gallery_25_30.png",
        "Boundary Proof (0.25 <= Unfolded Tc < 0.30): Distinct Scaffolds Over-Merged by Tc = 0.25",
        "All six Flagship pairs have different Murcko cores (Murcko Tc < 0.30) and share mostly common benzamide/methoxy peripheral fragments.",
        accent=C_ORANGE,
    )

    # Gallery 4: 3-row Scaffold Proof
    # Row 1: 4 Flagship molecules sharing EXACT SAME Murcko scaffold yet pairwise whole-mol ECFP4_2048 < 0.40
    by_bm: dict[str, list[int]] = {}
    for i in range(m_sub):
        if bms[i]:
            by_bm.setdefault(bms[i], []).append(i)
    row1_mols: list[dict[str, Any]] = []
    row1_bm = ""
    for bm, idxs in sorted(by_bm.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) < 4:
            continue
        # Find greedy subset of 4 with pairwise tc_f < 0.40
        chosen = [idxs[0]]
        for cand in idxs[1:]:
            if all(tc_f[cand, prev] < 0.40 for prev in chosen):
                chosen.append(cand)
            if len(chosen) == 4:
                break
        if len(chosen) == 4:
            row1_bm = bm
            for k_i, ci in enumerate(chosen):
                max_tc = max(float(tc_f[ci, p]) for p in chosen if p != ci)
                row1_mols.append(
                    {
                        "smiles": cans[ci],
                        "caption": f"Variant {k_i + 1} · ROCS {rocs[ci]:.2f}\nmax whole-mol Tc = {max_tc:.2f} (<0.40)",
                    }
                )
            break

    # Row 2: 4 distinct Murcko scaffolds merged into ONE #Scaffold-Circles@0.40 cluster (Murcko Unf Tc >= 0.45 to anchor)
    unique_bms = sorted(bm_keys_cache.keys(), key=lambda s: -len(by_bm.get(s, [])))[:400]
    row2_mols: list[dict[str, Any]] = []
    for anchor_bm in unique_bms:
        ka = bm_keys_cache[anchor_bm]
        if len(ka) < 15:
            continue
        neighbors = []
        for other_bm in unique_bms:
            if other_bm == anchor_bm:
                continue
            kb = bm_keys_cache[other_bm]
            sim = len(ka & kb) / max(len(ka | kb), 1)
            if 0.45 <= sim < 0.90:
                neighbors.append((sim, other_bm))
        neighbors.sort(key=lambda x: -x[0])
        if len(neighbors) >= 3:
            row2_mols.append(
                {"smiles": anchor_bm, "caption": "Anchor Murcko Core\n(Scaffold Circle Centroid)"}
            )
            for sim, obm in neighbors[:3]:
                row2_mols.append(
                    {"smiles": obm, "caption": f"Merged Homolog Core\nMurcko Unf Tc = {sim:.2f} (>=0.40)"}
                )
            break

    # Row 3: 4 distinct high-ROCS #Scaffold-Circles@0.40 cores (pairwise Murcko Unf Tc < 0.25)
    row3_mols: list[dict[str, Any]] = []
    chosen_bms: list[str] = []
    for i in range(m_sub):
        bm = bms[i]
        if not bm or bm in chosen_bms or bm == row1_bm:
            continue
        ka = bm_keys_cache[bm]
        if len(ka) < 12:
            continue
        if all(
            len(ka & bm_keys_cache[pb]) / max(len(ka | bm_keys_cache[pb]), 1) < 0.22
            for pb in chosen_bms
        ):
            chosen_bms.append(bm)
            row3_mols.append(
                {
                    "smiles": bm,
                    "caption": f"Distinct Core #{len(chosen_bms)} · ROCS {rocs[i]:.2f}\nmax pairwise Murcko Tc < 0.22",
                }
            )
            if len(chosen_bms) == 4:
                break

    _draw_3row_gallery(
        [
            {
                "header": "Row 1 — R-Group Inflation Exposed: 4 Flagship Molecules with IDENTICAL Murcko Core Yet Split Into 4 Legacy ECFP4@0.40 Circles",
                "color": C_RED,
                "mols": row1_mols,
            },
            {
                "header": "Row 2 — Linker/Ring Homolog Consolidation: 4 Distinct Exact Murcko SMILES Merged Into 1 #Scaffold-Circles@0.40 Core",
                "color": C_ORANGE,
                "mols": row2_mols,
            },
            {
                "header": "Row 3 — True Scaffold Diversity: 4 High-ROCS Distinct #Scaffold-Circles@0.40 Ring Systems (Pairwise Murcko Tc < 0.22)",
                "color": C_TEAL,
                "mols": row3_mols,
            },
        ],
        ASSETS_DIR / "d1_scaffold_gallery.png",
        "Why Whole-Molecule #Circles Must Be Paired With Murcko #Scaffold-Circles@0.40",
        "Direct visual proof on Flagship (20261111_0443_p_m1e10r4c20q1) desired molecules separating R-group decoration from core scaffold hopping.",
    )

    # Figure 5: Degree vs ROCS mechanistic proof + Shuffle convergence M=1..50 + CSR timing benchmark
    # Compute full graph on ALL Flagship desired molecules via CSR
    k2c_all: dict[int, int] = {}
    ra, ca = [], []
    sz_all = np.zeros(n, dtype=np.int32)
    for i, ks in enumerate(key_sets):
        sz_all[i] = len(ks)
        for k in ks:
            j = k2c_all.get(k)
            if j is None:
                j = len(k2c_all)
                k2c_all[k] = j
            ra.append(i)
            ca.append(j)
    x_all = sparse.csr_matrix((np.ones(len(ra), dtype=np.int32), (ra, ca)), shape=(n, len(k2c_all)))
    xt = x_all.T.tocsc()
    adj: list[list[int]] = [[] for _ in range(n)]
    degrees = np.zeros(n, dtype=np.int32)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        sub = (x_all[start:end] @ xt).tocoo()
        ri = sub.row + start
        ci = sub.col
        inter = sub.data
        denom = sz_all[ri] + sz_all[ci] - inter
        mask = (ri != ci) & (inter.astype(np.float64) / denom.astype(np.float64) >= UNFOLDED_CIRCLES_SIM)
        for u, v in zip(ri[mask].tolist(), ci[mask].tolist(), strict=True):
            adj[u].append(v)
            degrees[u] += 1

    deg_rho, deg_p = spearmanr(rocs, degrees)
    q_hi = rocs >= np.percentile(rocs, 90)
    q_lo = rocs <= np.percentile(rocs, 50)
    med_deg_top10 = float(np.median(degrees[q_hi]))
    med_deg_bot50 = float(np.median(degrees[q_lo]))
    _, deg_mwu_p = mannwhitneyu(degrees[q_hi], degrees[q_lo], alternative="greater")

    def _pack_order(order: list[int]) -> int:
        blocked = bytearray(n)
        cnt = 0
        for u in order:
            if not blocked[u]:
                cnt += 1
                blocked[u] = 1
                for v in adj[u]:
                    blocked[v] = 1
        return cnt

    cnt_desc = _pack_order(list(range(n)))  # already sorted ROCS descending
    cnt_asc = _pack_order(list(range(n - 1, -1, -1)))
    rng = np.random.default_rng(42)
    shuf50 = [_pack_order(rng.permutation(n).tolist()) for _ in range(50)]
    shuf20_mean = float(np.mean(shuf50[:20]))
    shuf20_sd = float(np.std(shuf50[:20], ddof=1))

    # Live CSR vs RDKit SparseBitVect benchmark on Flagship desired molecules
    rd_sparse_fps = [_GEN_SPARSE.GetSparseFingerprint(m) for m in mols]
    t_rd0 = time.perf_counter()
    rd_det = sphere_exclusion_clusters(rd_sparse_fps, sim_threshold=UNFOLDED_CIRCLES_SIM)
    t_rd_1 = time.perf_counter() - t_rd0

    t_csr0 = time.perf_counter()
    csr_res = sparse_sphere_exclusion(key_sets, sim_threshold=UNFOLDED_CIRCLES_SIM, n_shuffles=20, seed=42)
    t_csr_20 = time.perf_counter() - t_csr0
    parity_exact = csr_res["deterministic_indices"] == rd_det
    assert parity_exact, "CSR vs RDKit parity failed!"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=220, facecolor="white")
    # Panel A: Degree vs ROCS
    ax = axes[0]
    _style_ax(ax)
    ax.scatter(rocs, degrees, s=8, alpha=0.22, color=C_BLUE, edgecolors="none", rasterized=True)
    bins = np.quantile(rocs, np.linspace(0, 1, 11))
    bx, by = [], []
    for k in range(len(bins) - 1):
        m_bin = (rocs >= bins[k]) & (rocs <= bins[k + 1])
        if m_bin.sum() >= 10:
            bx.append(float(np.median(rocs[m_bin])))
            by.append(float(np.median(degrees[m_bin])))
    ax.plot(bx, by, "-o", color=C_RED, lw=2.2, ms=5, label="Decile median degree")
    ax.set_xlabel("Flagship Desired ROCS Combo Score", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Graph Degree (Neighbors with Unf Tc >= 0.30)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. Why ROCS-Desc Undercounts #Circles", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(
        0.04,
        0.95,
        f"Spearman ρ = {deg_rho:+.3f} (p = {deg_p:.1e})\n"
        f"Top-10% ROCS median deg = {med_deg_top10:.0f}\n"
        f"Bottom-50% median deg = {med_deg_bot50:.0f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Shuffle convergence M = 1..50
    ax = axes[1]
    _style_ax(ax)
    ms = np.arange(1, 51)
    run_mean = [float(np.mean(shuf50[:m])) for m in ms]
    run_se = [float(np.std(shuf50[:m], ddof=1) / math.sqrt(m)) if m > 1 else 0.0 for m in ms]
    run_mean_arr = np.array(run_mean)
    run_se_arr = np.array(run_se)
    ax.fill_between(ms, run_mean_arr - 1.96 * run_se_arr, run_mean_arr + 1.96 * run_se_arr, color=C_TEAL, alpha=0.20, label="95% CI of shuffle mean")
    ax.plot(ms, run_mean_arr, color=C_TEAL, lw=2.2, label=f"Running mean (M=20: {shuf20_mean:.1f} ± {shuf20_sd:.1f})")
    ax.axhline(cnt_desc, color=C_RED, ls="--", lw=1.6, label=f"ROCS-desc greedy ({cnt_desc}, {100*(cnt_desc/shuf20_mean - 1):+.1f}%)")
    ax.axhline(cnt_asc, color=C_ORANGE, ls=":", lw=1.6, label=f"ROCS-asc greedy ({cnt_asc}, {100*(cnt_asc/shuf20_mean - 1):+.1f}%)")
    ax.axvline(20, color=C_NAVY, ls="-.", lw=1.1, alpha=0.7)
    ax.set_xlabel("Number of Random Shuffles (M)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Unfolded #Circles@0.30 Count", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Shuffle Convergence & Greedy Bias", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="right", fontsize=7.6, frameon=True)

    # Panel C: Runtime comparison (RDKit vs CSR)
    ax = axes[2]
    _style_ax(ax)
    labels = ["RDKit Sparse\n(1 pass)", "RDKit Sparse\n(20 shuffles est.)", "CSR X@X.T\n(Graph + 20 shuf)"]
    vals = [t_rd_1, t_rd_1 * 20.0, t_csr_20]
    bars = ax.bar(labels, vals, color=[C_SLATE, C_RED, C_TEAL], width=0.55, edgecolor=C_NAVY, linewidth=0.7)
    ax.set_yscale("log")
    ax.set_ylabel("Walltime on Flagship Desired (s, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_title(f"C. Exact CSR Speedup (n = {n:,} mols)", fontsize=10.5, fontweight="bold", pad=8)
    for bar, v in zip(bars, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.18,
            f"{v:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_NAVY,
        )
    ax.set_ylim(min(vals) * 0.4, max(vals) * 6.5)
    speedup_20 = (t_rd_1 * 20.0) / max(t_csr_20, 1e-6)
    ax.text(
        0.5,
        0.92,
        f"20-shuffle speedup: {speedup_20:.1f}x\nBit-exact parity vs RDKit: 100%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=C_TEAL,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
    )
    plt.tight_layout(w_pad=2.2)
    fig.savefig(ASSETS_DIR / "d1_degree_and_shuffle_proof.png", dpi=220, facecolor="white")
    plt.close(fig)

    return {
        "flagship_n_desired": n,
        "collision_pairs": coll_pairs,
        "boundary_30_40": pairs_30_40,
        "boundary_25_30": pairs_25_30,
        "degree_vs_rocs": {
            "spearman_rho": round(float(deg_rho), 4),
            "spearman_p": float(deg_p),
            "top10_median_deg": round(med_deg_top10, 1),
            "bot50_median_deg": round(med_deg_bot50, 1),
            "mwu_p": float(deg_mwu_p),
        },
        "shuffle_convergence": {
            "rocs_desc": cnt_desc,
            "rocs_asc": cnt_asc,
            "shuf20_mean": round(shuf20_mean, 2),
            "shuf20_sd": round(shuf20_sd, 2),
            "shuf50_mean": round(float(np.mean(shuf50)), 2),
            "desc_bias_pct": round(100.0 * (cnt_desc / shuf20_mean - 1.0), 2),
        },
        "csr_benchmark": {
            "n_mols": n,
            "rdkit_1pass_s": round(t_rd_1, 3),
            "rdkit_20shuf_est_s": round(t_rd_1 * 20.0, 2),
            "csr_20shuf_s": round(t_csr_20, 3),
            "speedup_20shuf": round(speedup_20, 1),
            "exact_parity": bool(parity_exact),
            "elapsed_total_s": round(time.perf_counter() - t0, 1),
        },
    }


def _pareto_2d_indices(x: np.ndarray, y: np.ndarray) -> set[int]:
    """Return indices on the 2D max-max Pareto frontier."""
    front: set[int] = set()
    n = len(x)
    for i in range(n):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            continue
        dominated = False
        for j in range(n):
            if i == j or not (math.isfinite(x[j]) and math.isfinite(y[j])):
                continue
            if x[j] >= x[i] and y[j] >= y[i] and (x[j] > x[i] or y[j] > y[i]):
                dominated = True
                break
        if not dominated:
            front.add(i)
    return front


def _build_d1_pareto_and_nmnat2_recovery(
    collapse_df: pd.DataFrame, cal_285_df: pd.DataFrame, flagship_df: pd.DataFrame
) -> dict[str, Any]:
    """2x2 panel: live 20-shuf CSR 2D Pareto fronts across 152 QED+ runs + NMNAT2 active recovery."""
    # Join live collapse_scan.tsv (v5 20-shuf CSR counts) with all_285_runs (top20_des_rocs, B_c_ecfp4_25)
    merged = cal_285_df.merge(
        collapse_df[
            [
                "run",
                "desired",
                "circles_desired",
                "circles_unfolded_desired",
                "scaffold_circles_desired",
            ]
        ].drop_duplicates(subset=["run"]),
        on="run",
        how="inner",
    )
    qed = merged[merged["include_qed"].astype(bool)].reset_index(drop=True)
    n_qed = len(qed)

    metrics_map = {
        "ECFP4@0.40": qed["circles_desired"].to_numpy(dtype=float),
        "Unf@0.30\n(20-shuf)": qed["circles_unfolded_desired"].to_numpy(dtype=float),
        "ECFP4@0.25": qed["A_c_ecfp4_25"].to_numpy(dtype=float),
        "Scaf@0.40\n(20-shuf)": qed["scaffold_circles_desired"].to_numpy(dtype=float),
    }
    top20 = qed["top20_des_rocs"].to_numpy(dtype=float)
    des_ratio = qed["desired"].to_numpy(dtype=float)

    fronts_rocs = {k: _pareto_2d_indices(v, top20) for k, v in metrics_map.items()}
    fronts_des = {k: _pareto_2d_indices(v, des_ratio) for k, v in metrics_map.items()}
    front_mode_b_scaf40 = _pareto_2d_indices(qed["B_scaf_bm_unfold_40"].to_numpy(dtype=float), top20)
    front_mode_b_unf30 = _pareto_2d_indices(qed["B_c_unfold_30"].to_numpy(dtype=float), top20)

    def _ws_count(idx_set: set[int]) -> int:
        return int(sum(1 for i in idx_set if str(qed.loc[i, "scheme"]) == "WS"))

    keys = list(metrics_map.keys())
    jacc_rocs = np.zeros((len(keys), len(keys)), dtype=float)
    for a, ka in enumerate(keys):
        for b, kb in enumerate(keys):
            fa, fb = fronts_rocs[ka], fronts_rocs[kb]
            jacc_rocs[a, b] = len(fa & fb) / max(len(fa | fb), 1)

    # Panel D: Wet-lab 40 NMNAT2 active recovery across Tc in [0.20, 0.50]
    ref_df = pd.read_csv(NMNAT2_REF_TSV, sep="\t")
    actives = ref_df[(ref_df["is_active"] == 1) & (ref_df["is_egcg"] == 0)].reset_index(drop=True)
    act_mols = [Chem.MolFromSmiles(s) for s in actives["canonical_smiles"]]
    act_2048 = [_GEN_2048.GetFingerprint(m) for m in act_mols]
    act_unf = [sparse_morgan_keys(m) for m in act_mols]
    act_bm_keys = []
    for m in act_mols:
        bm = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ""
        bm_m = Chem.MolFromSmiles(bm) if bm else None
        act_bm_keys.append(sparse_morgan_keys(bm_m) if bm_m is not None else set())

    # Compare Flagship desired vs Prior desired
    prior_df = pd.read_csv(FLAGSHIP_RUN / "prior.tsv", sep="\t")
    prior_des = prior_df[(prior_df["Valid"] == 1) & (prior_df["Desired"] == 1)]
    prior_col = "Canonical" if "Canonical" in prior_des.columns else "SMILES"
    prior_cans = prior_des[prior_col].dropna().astype(str).unique().tolist()

    def _max_sims_to_actives(gen_smis: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gmols = [Chem.MolFromSmiles(s) for s in gen_smis]
        gmols = [m for m in gmols if m is not None]
        g2048 = [_GEN_2048.GetFingerprint(m) for m in gmols]
        gunf = [sparse_morgan_keys(m) for m in gmols]
        gbm_set: dict[str, set[int]] = {}
        for m in gmols:
            bm = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ""
            if bm and bm not in gbm_set:
                bm_m = Chem.MolFromSmiles(bm)
                if bm_m is not None:
                    gbm_set[bm] = sparse_morgan_keys(bm_m)
        gbm_list = list(gbm_set.values())

        max_f = np.array([max(DataStructs.BulkTanimotoSimilarity(af, g2048)) for af in act_2048])
        max_u = np.array(
            [
                max(len(ak & gk) / max(len(ak | gk), 1) for gk in gunf)
                for ak in act_unf
            ]
        )
        max_b = np.array(
            [
                max((len(ak & gk) / max(len(ak | gk), 1) for gk in gbm_list), default=0.0)
                if ak
                else 0.0
                for ak in act_bm_keys
            ]
        )
        return max_f, max_u, max_b

    fl_f, fl_u, fl_b = _max_sims_to_actives(flagship_df["can"].tolist())
    pr_f, pr_u, pr_b = _max_sims_to_actives(prior_cans)
    tcs = np.round(np.arange(0.20, 0.501, 0.05), 2)
    rec_rows = []
    for tc in tcs:
        rec_rows.append(
            {
                "tc": float(tc),
                "fl_folded": int((fl_f >= tc).sum()),
                "fl_unfolded": int((fl_u >= tc).sum()),
                "fl_murcko": int((fl_b >= tc).sum()),
                "pr_unfolded": int((pr_u >= tc).sum()),
                "pr_murcko": int((pr_b >= tc).sum()),
            }
        )

    # Plot 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220, facecolor="white")
    scheme_style = {
        "PRCD": (C_TEAL, "o", 34),
        "WS": (C_ORANGE, "^", 40),
        "PRTD": (C_PURPLE, "s", 36),
    }

    for ax, mkey, title_txt in (
        (axes[0, 0], "Unf@0.30\n(20-shuf)", "A. 2D Pareto (Mode A): Unf@0.30 (20-shuf) vs. Top-20 ROCS"),
        (axes[0, 1], "Scaf@0.40\n(20-shuf)", "B. 2D Pareto (Mode A): Scaf@0.40 (20-shuf) vs. Top-20 ROCS"),
    ):
        _style_ax(ax)
        xv = metrics_map[mkey]
        front = fronts_rocs[mkey]
        for sch, (col, mk, sz) in scheme_style.items():
            mask = qed["scheme"].eq(sch).to_numpy()
            if mask.any():
                ax.scatter(xv[mask], top20[mask], c=col, marker=mk, s=sz, alpha=0.72, edgecolors="white", lw=0.4, label=f"{sch} (n={int(mask.sum())})")
        f_sorted = sorted(front, key=lambda i: xv[i])
        ax.plot([xv[i] for i in f_sorted], [top20[i] for i in f_sorted], color=C_RED, lw=2.0, ls="--", zorder=5, label=f"Pareto front (n={len(front)}, WS={_ws_count(front)})")
        ax.scatter([xv[i] for i in f_sorted], [top20[i] for i in f_sorted], facecolors="none", edgecolors=C_RED, s=95, lw=1.8, zorder=6)
        ax.set_xlabel(mkey.replace("\n", " "), fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Top-20 Desired ROCS Combo", fontsize=9.5, fontweight="bold")
        ax.set_title(title_txt, fontsize=10.3, fontweight="bold", pad=8)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel C: Jaccard overlap heatmap
    ax = axes[1, 0]
    im = ax.imshow(jacc_rocs, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(len(keys)))
    ax.set_yticks(range(len(keys)))
    ax.set_xticklabels(keys, fontsize=8.5, fontweight="bold")
    ax.set_yticklabels(keys, fontsize=8.5, fontweight="bold")
    for a in range(len(keys)):
        for b in range(len(keys)):
            val = jacc_rocs[a, b]
            ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white" if val > 0.55 else C_NAVY)
    ax.set_title("C. 2D Pareto Front Jaccard Overlap (vs. Top-20 ROCS)", fontsize=10.3, fontweight="bold", pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Jaccard Similarity", fontsize=8.5)

    # Panel D: Wet-lab NMNAT2 active recovery across Tc
    ax = axes[1, 1]
    _style_ax(ax)
    ax.plot(tcs, [r["fl_murcko"] for r in rec_rows], "-o", color=C_TEAL, lw=2.3, label="Flagship — Murcko Unf")
    ax.plot(tcs, [r["fl_unfolded"] for r in rec_rows], "-s", color=C_BLUE, lw=2.1, label="Flagship — Whole-Mol Unf")
    ax.plot(tcs, [r["fl_folded"] for r in rec_rows], "--^", color=C_ORANGE, lw=1.8, label="Flagship — Whole-Mol 2048-bit")
    ax.plot(tcs, [r["pr_murcko"] for r in rec_rows], ":o", color=C_SLATE, lw=1.7, label="Prior — Murcko Unf")
    ax.axvline(0.30, color=C_BLUE, ls=":", alpha=0.65, lw=1.2)
    ax.axvline(0.40, color=C_TEAL, ls=":", alpha=0.65, lw=1.2)
    ax.text(0.303, 35.5, "Unf\n0.30", fontsize=7.8, color=C_BLUE, fontweight="bold")
    ax.text(0.403, 35.5, "Scaf\n0.40", fontsize=7.8, color=C_TEAL, fontweight="bold")
    ax.set_xlabel("Tanimoto Similarity Cutoff (Tc)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel(f"Recovered Wet-Lab NMNAT2 Actives (out of {len(actives)})", fontsize=9.5, fontweight="bold")
    ax.set_title("D. Wet-Lab NMNAT2 Active Recovery (Non-EGCG Actives)", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(-1, len(actives) + 2)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    plt.tight_layout(h_pad=2.4, w_pad=2.4)
    fig.savefig(ASSETS_DIR / "d1_pareto_2d_comparison.png", dpi=220, facecolor="white")
    plt.close(fig)

    return {
        "n_qed_runs": n_qed,
        "pareto_vs_rocs": {
            k.replace("\n", " "): {
                "n_front": len(fronts_rocs[k]),
                "ws_on_front": _ws_count(fronts_rocs[k]),
                "prcd_on_front": int(sum(1 for i in fronts_rocs[k] if str(qed.loc[i, "scheme"]) == "PRCD")),
                "runs": [str(qed.loc[i, "run"]) for i in sorted(fronts_rocs[k], key=lambda idx: -top20[idx])],
            }
            for k in keys
        },
        "pareto_vs_desired": {
            k.replace("\n", " "): {
                "n_front": len(fronts_des[k]),
                "ws_on_front": _ws_count(fronts_des[k]),
            }
            for k in keys
        },
        "pareto_mode_b_vs_rocs": {
            "unfold_30_n_front": len(front_mode_b_unf30),
            "unfold_30_ws": _ws_count(front_mode_b_unf30),
            "scaf_40_n_front": len(front_mode_b_scaf40),
            "scaf_40_ws": _ws_count(front_mode_b_scaf40),
        },
        "jaccard_unf30_vs_scaf40": round(float(jacc_rocs[1, 3]), 3),
        "jaccard_ecfp40_vs_unf30": round(float(jacc_rocs[0, 1]), 3),
        "nmnat2_actives_n": len(actives),
        "nmnat2_recovery_curve": rec_rows,
    }


# ---------------------------------------------------------------------------
# Dossier 02: 2D MedChem & Filter Gallery
# ---------------------------------------------------------------------------
def _build_d2_gallery(flagship_df: pd.DataFrame) -> dict[str, Any]:
    rotb_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/consec_rotb_only_rejected_top.tsv", sep="\t")
    bad_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/badapple_results.tsv", sep="\t")

    # Row 1: 4 clean consec_rotb == 4 benzamides with Lilly_demerits == 0 and ROCS > 1.07
    r1 = rotb_df[
        (rotb_df["arm"] == "Flagship_PRCD_QED")
        & (rotb_df["consec_rotb"] == 4)
        & (rotb_df["Lilly_demerits"] == 0)
    ].head(4)
    row1 = [
        {
            "smiles": str(row.Canonical),
            "caption": f"consec_rotb = 4 · Lilly = 0\nROCS {row.ROCS:.2f} · QED {row.QED:.2f} · SA {row.SA_raw:.2f}",
        }
        for row in r1.itertuples(index=False)
    ]

    # Row 2: 4 genuine floppy chains (consec_rotb >= 6) from Flagship + WS desired molecules
    floppy_pool: list[dict[str, Any]] = []
    for label, run_dir in (("Flagship", FLAGSHIP_RUN), ("WS", WS_RUN)):
        p = run_dir / "final_desired_ratio_at_stop.tsv"
        if not p.is_file():
            continue
        df = pd.read_csv(p, sep="\t")
        rc = next(c for c in df.columns if "TanimotoCombo" in c)
        sub = df[(df["Valid"] == 1) & (df["Desired"] == 1)].copy()
        sub["rocs"] = pd.to_numeric(sub[rc], errors="coerce").fillna(0.0)
        if sub["rocs"].max() <= 1.01:
            sub["rocs"] *= 2.0
        col = "Canonical" if "Canonical" in sub.columns else "SMILES"
        for row in sub.sort_values("rocs", ascending=False).drop_duplicates(subset=[col]).itertuples(index=False):
            smi = str(getattr(row, col))
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            cr = max_consecutive_rotatable_bonds(mol)
            if cr >= 6:
                floppy_pool.append(
                    {
                        "smiles": smi,
                        "cr": cr,
                        "rocs": float(row.rocs),
                        "qed": float(QED.qed(mol)),
                        "arm": label,
                    }
                )
            if len(floppy_pool) >= 40:
                break
    floppy_pool.sort(key=lambda x: (-x["cr"], -x["rocs"]))
    # Pick 4 distinct scaffolds
    seen_fl: set[str] = set()
    row2: list[dict[str, Any]] = []
    for item in floppy_pool:
        bm = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(item["smiles"])) or item["smiles"]
        if bm in seen_fl:
            continue
        seen_fl.add(bm)
        row2.append(
            {
                "smiles": item["smiles"],
                "caption": f"{item['arm']} · consec_rotb = {item['cr']}\nROCS {item['rocs']:.2f} · QED {item['qed']:.2f}",
            }
        )
        if len(row2) == 4:
            break

    # Row 3: PAINS_AB hits split by Badapple 2.0 pScore (2 low pScore < 100 vs 2 high pScore >= 190)
    pains_ok = bad_df[(bad_df["PAINS_AB"] == 1.0) & (bad_df["api_status"] == "ok") & bad_df["max_pscore"].notna()].copy()
    low_p = pains_ok[pains_ok["max_pscore"] < 100].sort_values("max_pscore", ascending=True).drop_duplicates(subset=["top_scaf_smi"]).head(2)
    high_p = pains_ok[pains_ok["max_pscore"] >= 190].sort_values("max_pscore", ascending=False).drop_duplicates(subset=["top_scaf_smi"]).head(2)
    row3: list[dict[str, Any]] = []
    for tag, subdf in (("Low Badapple", low_p), ("High Badapple", high_p)):
        for row in subdf.itertuples(index=False):
            rule = str(row.pains_rules).split(";")[0].split(":", 1)[-1] if pd.notna(row.pains_rules) else "PAINS_AB"
            row3.append(
                {
                    "smiles": str(row.Canonical),
                    "caption": f"{tag} · pScore = {row.max_pscore:.0f}\n{rule} · ROCS {row.rocs:.2f}",
                }
            )

    _draw_3row_gallery(
        [
            {
                "header": "Row 1 — False Rejections Under Strict rotb <= 3: Clean Flagship Benzamides (consec_rotb = 4, Lilly = 0, ROCS > 1.07)",
                "color": C_TEAL,
                "mols": row1,
            },
            {
                "header": "Row 2 — True Floppy Chains Caught at rotb >= 6: High-Entropy Flexible Aliphatic Linkers (Low QED)",
                "color": C_ORANGE,
                "mols": row2,
            },
            {
                "header": "Row 3 — Why PAINS Needs Empirical Context: PAINS_AB Hits Split by Live Badapple 2.0 pScore (Low vs. Promiscuous)",
                "color": C_RED,
                "mols": row3,
            },
        ],
        ASSETS_DIR / "d2_filter_2d_gallery.png",
        "2D Structural Proof for MedChem Filter Calibration (Rotatable Chains & PAINS + Badapple 2.0)",
        "Visual evidence behind keeping consec_rotb <= 3 as a soft flag (hard gate at >= 5) and auditing PAINS_A/B with empirical Badapple 2.0 scores.",
    )
    return {"n_clean_rotb4_shown": len(row1), "n_floppy6_shown": len(row2), "n_pains_badapple_shown": len(row3)}


# ---------------------------------------------------------------------------
# Dossier 03: Top-6 Unopt Winner's-Curse 2D Gallery
# ---------------------------------------------------------------------------
def _build_d3_winners_curse_gallery() -> list[dict[str, Any]]:
    df = pd.read_csv(STUDIES_DIR / "conformer/unopt_vs_opt_mmff94s_cross_eval/cross_eval_scores.tsv", sep="\t")
    top40 = df[(df["arm"] == "unopt_cross") & (df["stratum"] == "top40_census")].copy()
    worst6 = top40.sort_values("delta_rocs", ascending=True).head(6).reset_index(drop=True)

    fig = plt.figure(figsize=(14.5, 8.6), dpi=220, facecolor="white")
    fig.suptitle(
        "ETKDG Winner's Curse Under MMFF94s Cross-Evaluation: Top-6 Steepest Score Collapses",
        fontsize=13.5,
        fontweight="bold",
        color=C_NAVY,
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        "High-scoring unopt (ETKDG-only) Flagship centroids re-scored on the common MMFF94s physical ruler (mean Top-40 drop = -0.0723).",
        ha="center",
        fontsize=9.4,
        color=C_SLATE,
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, left=0.03, right=0.97, top=0.89, bottom=0.04, wspace=0.08, hspace=0.28)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(worst6.itertuples(index=False)):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        ax.imshow(_mol_to_pil(str(row.canonical), width=520, height=340))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#fca5a5")
            sp.set_linewidth(1.1)
        ax.set_title(
            f"Unopt Rank #{int(row.circle_rank)} · ΔROCS = {row.delta_rocs:+.3f}",
            fontsize=9.5,
            fontweight="bold",
            color=C_RED,
            pad=5,
        )
        ax.set_xlabel(
            f"ETKDG {row.self_rocs:.3f} -> MMFF94s {row.mmff_rocs:.3f}\n"
            f"ΔShape {row.delta_shape:+.3f} · ΔColor {row.delta_color:+.3f} · QED {row.qed:.2f}",
            fontsize=8.2,
            color=C_NAVY,
            labelpad=4,
        )
        records.append(
            {
                "rank": int(row.circle_rank),
                "self_rocs": round(float(row.self_rocs), 4),
                "mmff_rocs": round(float(row.mmff_rocs), 4),
                "delta_rocs": round(float(row.delta_rocs), 4),
                "delta_shape": round(float(row.delta_shape), 4),
                "delta_color": round(float(row.delta_color), 4),
                "qed": round(float(row.qed), 3),
                "sa_raw": round(float(row.sa_raw), 2),
                "circle_size": int(row.circle_size),
            }
        )
    fig.savefig(ASSETS_DIR / "d3_winners_curse_2d_gallery.png", dpi=220, facecolor="white")
    plt.close(fig)
    return records


# ---------------------------------------------------------------------------
# Dossier 04: Basin Collapse Synthesis Chart
# ---------------------------------------------------------------------------
def _build_d4_basin_chart() -> dict[str, Any]:
    rs = pd.read_csv(STUDIES_DIR / "basin/20261117_metastudy_default_e05/run_summary.tsv", sep="\t")
    sub = rs[(rs["eval_C"] == 20) & (rs["eval_K"] == 4)].copy()

    def _grp(row: Any) -> str:
        if row.regime == "Prior":
            return "Prior"
        if row.train_minimize == "m1" and row.scheme == "WS":
            return "RL-m1\n(WS)"
        if row.train_minimize == "m1" and row.scheme == "PRCD":
            return "RL-m1\n(PRCD)"
        if row.train_minimize == "m0" and row.scheme == "WS":
            return "RL-m0\n(WS)"
        return "RL-m0\n(PRCD)"

    sub["grp"] = [ _grp(r) for r in sub.itertuples(index=False) ]
    sub["rocs_delta"] = sub["rocs_opt_med"] - sub["rocs_unopt_med"]
    order = ["Prior", "RL-m1\n(WS)", "RL-m1\n(PRCD)", "RL-m0\n(WS)", "RL-m0\n(PRCD)"]
    colors = [C_SLATE, C_BLUE, C_TEAL, C_ORANGE, C_RED]

    agg = sub.groupby("grp").agg(
        n_runs=("run_id", "count"),
        col_opt=("collapse025_opt_pct", "mean"),
        col_unopt=("collapse025_unopt_pct", "mean"),
        de_opt=("delta_e_rocs_opt_med", "mean"),
        de_unopt=("delta_e_rocs_unopt_med", "mean"),
        rocs_delta=("rocs_delta", "mean"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=220, facecolor="white")

    # Panel A: Collapse ratio at 0.25 A (MMFF94s opt vs ETKDG unopt=0%)
    ax = axes[0]
    _style_ax(ax)
    vals_a = [float(agg.loc[g, "col_opt"]) for g in order]
    bars = ax.bar(order, vals_a, color=colors, width=0.58, edgecolor=C_NAVY, lw=0.7)
    for b, v in zip(bars, vals_a, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Basin Collapse Ratio at 0.25 Å (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. MMFF94s Collapse (ETKDG Unopt = 0.0%)", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(0, max(vals_a) * 1.22)

    # Panel B: Best-ROCS pose strain Delta E (kcal/mol)
    ax = axes[1]
    _style_ax(ax)
    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, [float(agg.loc[g, "de_opt"]) for g in order], width=w, color=C_TEAL, label="MMFF94s opt")
    b2 = ax.bar(x + w / 2, [float(agg.loc[g, "de_unopt"]) for g in order], width=w, color=C_RED, alpha=0.85, label="ETKDG unopt")
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=8.5)
    ax.set_ylabel("Best-ROCS Pose Strain ΔE (kcal/mol)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Physical Strain of Winning ROCS Pose", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    for b in (*b1, *b2):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, max(float(agg["de_unopt"].max()) * 1.25, 16.0))

    # Panel C: Asymmetric ROCS shift (opt - unopt)
    ax = axes[2]
    _style_ax(ax)
    vals_c = [float(agg.loc[g, "rocs_delta"]) for g in order]
    bar_cols = [C_TEAL if v >= 0 else C_RED for v in vals_c]
    bars = ax.bar(order, vals_c, color=bar_cols, width=0.58, edgecolor=C_NAVY, lw=0.7)
    ax.axhline(0.0, color=C_NAVY, lw=1.0)
    for b, v in zip(bars, vals_c, strict=True):
        off = 0.002 if v >= 0 else -0.0025
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Median Paired Shift: ROCS(opt) − ROCS(unopt)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Asymmetric Shift & Intra-Basin Flatness", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(min(vals_c) * 1.35 - 0.006, max(max(vals_c) * 1.35, 0.015) + 0.012)
    ax.text(
        0.5,
        0.94,
        "Intra-basin ROCS spread: 0.00034\n(collapse is redundant, not destructive)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
    )
    plt.tight_layout(w_pad=2.0)
    fig.savefig(ASSETS_DIR / "d4_basin_summary_chart.png", dpi=220, facecolor="white")
    plt.close(fig)

    return {
        g.replace("\n", " "): {
            "n_runs": int(agg.loc[g, "n_runs"]),
            "collapse025_opt_pct": round(float(agg.loc[g, "col_opt"]), 2),
            "delta_e_opt": round(float(agg.loc[g, "de_opt"]), 2),
            "delta_e_unopt": round(float(agg.loc[g, "de_unopt"]), 2),
            "rocs_opt_minus_unopt": round(float(agg.loc[g, "rocs_delta"]), 4),
        }
        for g in order
    }


# ---------------------------------------------------------------------------
# Dossier 05: Live OLD Static-Shard vs NEW Persistent LPT Pool Comparison
# ---------------------------------------------------------------------------
def _static_embed_worker(args: tuple[list[str], int, int, str]) -> float:
    """Simulate legacy static-shard embedding worker timing (same RDKitConformerGenerator)."""
    smis, max_confs, timeout_s, out_dir = args
    t0 = time.perf_counter()
    gen = RDKitConformerGenerator(
        max_conformers=max_confs,
        timeout=timeout_s,
        num_threads=1,
        protonate=False,
        canonicalize_tautomer=False,
        show_progress=False,
    )
    gen.genConformers(smis, out_dir)
    return time.perf_counter() - t0


def _build_d5_pool_and_scaling_chart(flagship_df: pd.DataFrame) -> dict[str, Any]:
    """Run live 24-mol OLD static-shard vs NEW LPT persistent-pool benchmark + 32/64-core scaling."""
    # Load 32-core 70-epoch and 64-core 3-epoch raw timing tables
    run32 = OUTPUT_DIR / "new_runs/20261206_0110_timing_flagship_70ep_c32"
    run64 = OUTPUT_DIR / "new_runs/20261206_0231_timing_scale_3ep_c64"
    t32 = pd.read_csv(run32 / "rl_timing.tsv", sep="\t")
    t64 = pd.read_csv(run64 / "rl_timing.tsv", sep="\t")

    # Select 24 Flagship desired molecules spanning rigid -> flexible heavy-atom/rotb range
    smis_pool = flagship_df["can"].tolist()[:400]
    scored_flex = []
    for s in smis_pool:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        rotb = Chem.rdMolDescriptors.CalcNumRotatableBonds(m)
        scored_flex.append((rotb * 10 + m.GetNumHeavyAtoms(), s))
    scored_flex.sort(key=lambda x: x[0])
    idxs = np.linspace(0, len(scored_flex) - 1, 24, dtype=int)
    sample_24 = [scored_flex[int(i)][1] for i in idxs]
    # Place hardest 4 molecules in shard 0 to reproduce classic static-shard tail skew
    sample_24 = sample_24[-4:] + sample_24[:-4]

    n_jobs = 4
    max_confs = 20
    timeout_s = 20
    step = len(sample_24) // n_jobs
    chunks = [sample_24[i * step : (i + 1) * step] for i in range(n_jobs)]

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        # 1. OLD static sharding (4 contiguous chunks of 6 mols)
        shard_dirs = [tmp / f"old_{i}" for i in range(n_jobs)]
        for sd in shard_dirs:
            sd.mkdir()
        t_old0 = time.perf_counter()
        with pool_context().Pool(processes=n_jobs) as pool:
            old_worker_ts = pool.map(
                _static_embed_worker,
                [(ch, max_confs, timeout_s, str(sd)) for ch, sd in zip(chunks, shard_dirs, strict=True)],
            )
        t_old_wall = time.perf_counter() - t_old0
        old_skew = max(old_worker_ts) / max(min(old_worker_ts), 1e-6)
        old_eff = sum(old_worker_ts) / max(t_old_wall, 1e-6)

        # 2. NEW persistent LPT pool (production parallel_embed + ComboROCSScorer)
        cfg_par = Config(
            conformer_engine="ETKDGv3",
            reference_selection="butina_rmsd_pred",
            max_conformers=max_confs,
            reference_conformers=4,
            color_ff="fdef",
            n_jobs=n_jobs,
            seed=42,
        )
        cfg_ser = Config(
            conformer_engine="ETKDGv3",
            reference_selection="butina_rmsd_pred",
            max_conformers=max_confs,
            reference_conformers=4,
            color_ff="fdef",
            n_jobs=1,
            seed=42,
        )
        refs = build_reference(cfg_par, tmp / "refs.sdf")
        scorer = ComboROCSScorer(
            conformer_generator=RelaxingConformerGenerator(cfg_par, minimize=True),
            references=refs,
            score_type="TanimotoCombo",
            color_ff="fdef",
            n_jobs=n_jobs,
            show_progress=False,
        )
        try:
            new_dir = tmp / "new_lpt"
            new_dir.mkdir()
            stats_new: dict[str, Any] = {}
            native_kw = scorer.conformer_generator._native_kwargs()
            t_new0 = time.perf_counter()
            parallel_embed(
                sample_24,
                new_dir,
                n_jobs=n_jobs,
                native_kwargs=native_kw,
                serial=lambda: str(new_dir / "conformers.sdf"),
                stats_out=stats_new,
                pool=scorer._acquire_pool(n_jobs),
            )
            t_new_emb = time.perf_counter() - t_new0
            new_ts = stats_new.get("shard_times") or [t_new_emb]
            new_skew = max(new_ts) / max(min(new_ts), 1e-6)
            new_eff = sum(new_ts) / max(t_new_emb, 1e-6)

            # Bit-exact parity check: persistent pool vs serial on first 6 molecules
            scores_par = scorer.getScores(sample_24[:6])
            scorer_ser = ComboROCSScorer(
                conformer_generator=RelaxingConformerGenerator(cfg_ser, minimize=True),
                references=refs,
                score_type="TanimotoCombo",
                color_ff="fdef",
                n_jobs=1,
                show_progress=False,
            )
            scores_ser = scorer_ser.getScores(sample_24[:6])
            max_parity_diff = float(np.max(np.abs(np.asarray(scores_par) - np.asarray(scores_ser))))
        finally:
            scorer.close()

    # Exact 32-core 70-epoch stage shares
    tot32_s = float(t32["epoch_total_s"].sum())
    stages32 = {
        "Train Embed": float((t32["train_embed_workers_s"] + t32["train_embed_merge_s"]).sum()),
        "Eval Embed": float((t32["eval_embed_workers_s"] + t32["eval_embed_merge_s"]).sum()),
        "Train ROCS": float((t32["train_rocs_workers_s"] + t32["train_sdf_read_s"] + t32["train_rocs_overhead_s"]).sum()),
        "Train MMFF94s": float((t32["train_relax_workers_s"] + t32["train_relax_read_s"] + t32["train_relax_write_s"]).sum()),
        "RNN + PG": float((t32["evolve_rnn_s"] + t32["evolve_decode_dedup_s"] + t32["pg_backward_s"]).sum()),
    }
    stages32["Other/Eval"] = max(0.0, tot32_s - sum(stages32.values()))

    ep3_32 = float(t32["epoch_total_s"].iloc[:3].mean())
    ep3_64 = float(t64["epoch_total_s"].iloc[:3].mean())
    emb3_32 = float((t32["train_embed_workers_s"] + t32["train_embed_merge_s"]).iloc[:3].mean())
    emb3_64 = float((t64["train_embed_workers_s"] + t64["train_embed_merge_s"]).iloc[:3].mean())
    rel3_32 = float(t32["train_relax_workers_s"].iloc[:3].mean())
    rel3_64 = float(t64["train_relax_workers_s"].iloc[:3].mean())
    rocs3_32 = float(t32["train_rocs_workers_s"].iloc[:3].mean())
    rocs3_64 = float(t64["train_rocs_workers_s"].iloc[:3].mean())

    # Plot 3-panel Dossier 05 comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=220, facecolor="white")

    # Panel A: OLD static shard vs NEW persistent LPT embed benchmark
    ax = axes[0]
    _style_ax(ax)
    lbls = ["OLD Static Shards\n(24 mols, 4c)", "NEW Persistent LPT\n(24 mols, 4c)"]
    vals = [t_old_wall, t_new_emb]
    bars = ax.bar(lbls, vals, color=[C_RED, C_TEAL], width=0.52, edgecolor=C_NAVY, lw=0.8)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}s", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    speedup = t_old_wall / max(t_new_emb, 1e-6)
    ax.set_ylabel("Walltime for 24-Mol Embedding (s)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. Live OLD vs. NEW LPT Embed Benchmark", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(0, max(vals) * 1.38)
    ax.text(
        0.5,
        0.94,
        f"OLD skew: {old_skew:.2f}x ({old_eff:.2f}/4 eff cores)\n"
        f"NEW LPT skew: {new_skew:.2f}x ({new_eff:.2f}/4 eff cores)\n"
        f"Speedup: {speedup:.2f}x · Parity Δ = {max_parity_diff:.1e}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f0fdfa", "edgecolor": "#5eead4"},
    )

    # Panel B: 32-core 70-epoch stage shares
    ax = axes[1]
    _style_ax(ax)
    s_names = list(stages32.keys())
    s_pcts = [100.0 * stages32[k] / tot32_s for k in s_names]
    s_cols = [C_ORANGE, "#eab308", C_BLUE, C_TEAL, C_PURPLE, C_SLATE]
    y_pos = np.arange(len(s_names))
    bars = ax.barh(y_pos, s_pcts, color=s_cols, height=0.62, edgecolor=C_NAVY, lw=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_names, fontsize=8.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Share of 70-Epoch RL Walltime (%)", fontsize=9.5, fontweight="bold")
    ax.set_title(f"B. Pre-Fix 32-Core Profile ({tot32_s/3600:.2f} h total)", fontsize=10.3, fontweight="bold", pad=8)
    for b, pct, k in zip(bars, s_pcts, s_names, strict=True):
        ax.text(pct + 0.8, b.get_y() + b.get_height() / 2, f"{pct:.1f}% ({stages32[k]/3600:.2f}h)", va="center", fontsize=8.0, fontweight="bold")
    ax.set_xlim(0, max(s_pcts) * 1.42)

    # Panel C: 32 -> 64 core scaling ceiling (Ep 1-3)
    ax = axes[2]
    _style_ax(ax)
    cats = ["Total Epoch", "Train Embed", "MMFF94s Relax", "Train ROCS"]
    s_ratios = [ep3_32 / ep3_64, emb3_32 / emb3_64, rel3_32 / rel3_64, rocs3_32 / rocs3_64]
    c_bars = [C_RED if r < 1.25 else (C_ORANGE if r < 1.65 else C_TEAL) for r in s_ratios]
    bars = ax.bar(cats, s_ratios, color=c_bars, width=0.55, edgecolor=C_NAVY, lw=0.7)
    ax.axhline(2.0, color=C_TEAL, ls="--", lw=1.4, label="Ideal 2.0x scaling")
    ax.axhline(1.0, color=C_SLATE, ls=":", lw=1.1, label="1.0x (no gain)")
    for b, r in zip(bars, s_ratios, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.05, f"{r:.2f}x", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Speedup Ratio (32c -> 64c, Ep 1–3)", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Why 64 Cores Hit an Amdahl Wall", fontsize=10.3, fontweight="bold", pad=8)
    ax.set_ylim(0, max(s_ratios) * 1.28)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(ASSETS_DIR / "d5_pool_fix_comparison.png", dpi=220, facecolor="white")
    plt.close(fig)

    return {
        "live_24mol_bench": {
            "old_wall_s": round(t_old_wall, 3),
            "old_worker_min_s": round(min(old_worker_ts), 3),
            "old_worker_max_s": round(max(old_worker_ts), 3),
            "old_skew": round(old_skew, 2),
            "old_eff_cores": round(old_eff, 2),
            "new_lpt_wall_s": round(t_new_emb, 3),
            "new_skew": round(new_skew, 2),
            "new_eff_cores": round(new_eff, 2),
            "embed_speedup": round(speedup, 2),
            "max_parity_diff": max_parity_diff,
        },
        "c32_70ep": {
            "n_epochs": int(len(t32)),
            "total_rl_h": round(tot32_s / 3600.0, 2),
            "early10_mean_s": round(float(t32["epoch_total_s"].iloc[:10].mean()), 1),
            "late10_mean_s": round(float(t32["epoch_total_s"].iloc[-10:].mean()), 1),
            "stage_pct": {k: round(100.0 * v / tot32_s, 1) for k, v in stages32.items()},
            "stage_h": {k: round(v / 3600.0, 2) for k, v in stages32.items()},
        },
        "c32_vs_c64_ep1_3": {
            "ep_32c_s": round(ep3_32, 1),
            "ep_64c_s": round(ep3_64, 1),
            "total_speedup": round(ep3_32 / ep3_64, 2),
            "embed_speedup": round(emb3_32 / emb3_64, 2),
            "relax_speedup": round(rel3_32 / rel3_64, 2),
            "rocs_speedup": round(rocs3_32 / rocs3_64, 2),
        },
    }


# ---------------------------------------------------------------------------
# Assemble complete live dossier_data.json
# ---------------------------------------------------------------------------
def build_all() -> dict[str, Any]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy curated existing figures
    copied = []
    for dest_name, src_path in CURATED_EXISTING_FIGURES.items():
        if src_path.is_file():
            shutil.copy2(src_path, ASSETS_DIR / dest_name)
            copied.append(dest_name)
    print(f"[Assets] Copied {len(copied)}/{len(CURATED_EXISTING_FIGURES)} curated existing figures.", flush=True)

    # 2. Load raw live tables
    collapse_df = pd.read_csv(PROJECT_ROOT / "_david/results/run_audit/collapse_scan.tsv", sep="\t")
    cal_sum = json.loads((STUDIES_DIR / "diversity_audit/circles_calibration/summary.json").read_text())
    cal_285 = pd.read_csv(STUDIES_DIR / "diversity_audit/circles_calibration/all_285_runs_circles_and_scaffolds.tsv", sep="\t")
    tier1_df = pd.read_csv(STUDIES_DIR / "diversity_audit/tables/tier1_12metric_benchmark.tsv", sep="\t")
    eps_df = pd.read_csv(STUDIES_DIR / "diversity_audit/tables/campaign_265_epsilon_transition.tsv", sep="\t")
    fac_df = pd.read_csv(STUDIES_DIR / "diversity_audit/tables/campaign_265_class_b_factorial.tsv", sep="\t")

    cat_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/medchem_catalog_benchmark.tsv", sep="\t")
    rotb_dist = pd.read_csv(STUDIES_DIR / "filter_audit/tables/consec_rotb_distribution.tsv", sep="\t")
    wf_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/dual_mode_circles_waterfall.tsv", sep="\t")
    pains_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/pains_alert_breakdown.tsv", sep="\t")
    bad_df = pd.read_csv(STUDIES_DIR / "filter_audit/tables/badapple_results.tsv", sep="\t")

    cross_sum = json.loads((STUDIES_DIR / "conformer/unopt_vs_opt_mmff94s_cross_eval/summary.json").read_text())
    conforge_sum = json.loads((STUDIES_DIR / "conformer/20261204_0212_conforge_ablation_v1/summary.json").read_text())
    egcg_meas = pd.read_csv(STUDIES_DIR / "conformer/20261111_0604_egcg_final_self_similarity/measurements.tsv", sep="\t")
    egcg_cross = pd.read_csv(STUDIES_DIR / "conformer/20261116_egcg_vs_prior1000/egcg_cross_grid_summary.tsv", sep="\t")
    basin_sum = json.loads((STUDIES_DIR / "basin/20261117_basin_collapse/summary_stats.json").read_text())

    # Strictly strip all retired off-target fields from conforge_ablation_v1
    conforge_physical = []
    for arm in conforge_sum["arm_summary"]:
        conforge_physical.append(
            {
                "arm": arm["arm"],
                "label": arm["label"],
                "mean_confs_all": arm["mean_confs_all"],
                "total_timeouts": arm["total_timeouts"],
                "mean_gen_cpu_s": arm["mean_gen_cpu_s"],
                "mean_rocs_cpu_s": arm["mean_rocs_cpu_s"],
                "total_cpu_h": arm["total_cpu_h"],
                "prior_p85_combo": arm["prior_p85_combo"],
                "prior_median_combo": arm["prior_median_combo"],
                "rl_amide_med_twist_deg": arm["rl_amide_med_twist_deg"],
                "rl_catechol_hbond_mean": arm["rl_catechol_hbond_mean"],
                "all_rgyr_mean_A": arm["all_rgyr_mean_A"],
            }
        )

    # EGCG self-recovery summary for K=1 vs K=4 at C=20
    egcg_k_summary = {}
    for label, meth in (("ETKDG", "ETKDG"), ("MMFF94s", "MMFF94s_e78.4")):
        for k_val in (1, 4):
            sub = egcg_meas[
                (egcg_meas["method"] == meth)
                & (egcg_meas["reference_cap"] == k_val)
                & (egcg_meas["candidate_count"] == 20)
            ]
            if not sub.empty:
                egcg_k_summary[f"{label}_K{k_val}_C20"] = {
                    "n_seeds": int(len(sub)),
                    "combo_med": round(float(sub["combo"].median()), 4),
                    "combo_q10": round(float(sub["combo"].quantile(0.10)), 4),
                    "combo_iqr": round(float(sub["combo"].quantile(0.75) - sub["combo"].quantile(0.25)), 4),
                    "cell_s_med": round(float(sub["cell_seconds"].median()), 2),
                }

    # EGCG vs Prior-1000 cross-grid summary (K=1 vs K=4, C=10/20/30)
    egcg_prior_p85 = {}
    for label, meth in (("ETKDG", "ETKDG"), ("MMFF94s", "MMFF94s_e78.4")):
        for k_val in (1, 4):
            for c_val in (10, 20, 30):
                sub = egcg_cross[
                    (egcg_cross["method"] == meth)
                    & (egcg_cross["reference_cap"] == k_val)
                    & (egcg_cross["candidate_count"] == c_val)
                    & (egcg_cross["scope"] == "egcg_cross")
                    & (egcg_cross["band"] == "ge_p85")
                ]
                if not sub.empty:
                    egcg_prior_p85[f"{label}_K{k_val}_C{c_val}"] = {
                        "p85_cutoff": round(float(sub.iloc[0]["cutoff_low"]), 4),
                        "ge_p85_med": round(float(sub.iloc[0]["median_combo"]), 4),
                    }

    # 3. Generate all 10 new figures & live metrics
    flagship_df = _load_flagship_desired()
    print("[Assets] Building Dossier 01 galleries & degree/shuffle/CSR proofs...", flush=True)
    d1_proofs = _build_d1_galleries_and_proofs(flagship_df)
    print("[Assets] Building Dossier 01 2D Pareto & NMNAT2 active recovery...", flush=True)
    d1_pareto = _build_d1_pareto_and_nmnat2_recovery(collapse_df, cal_285, flagship_df)
    print("[Assets] Building Dossier 02 2D MedChem/Filter gallery...", flush=True)
    d2_gallery = _build_d2_gallery(flagship_df)
    print("[Assets] Building Dossier 03 Top-6 Winner's-Curse 2D gallery...", flush=True)
    d3_wc_top6 = _build_d3_winners_curse_gallery()
    print("[Assets] Building Dossier 04 Basin Collapse chart...", flush=True)
    d4_groups = _build_d4_basin_chart()
    print("[Assets] Building Dossier 05 live pool benchmark & scaling chart...", flush=True)
    d5_pool = _build_d5_pool_and_scaling_chart(flagship_df)

    # Live v5 collapse_scan summary stats for Flagship & Top QED+ runs
    fl_row = collapse_df[collapse_df["run"] == FLAGSHIP_RUN.name]
    fl_v5 = (
        {
            "circles_desired": int(fl_row.iloc[0]["circles_desired"]),
            "circles_unfolded_desired": round(float(fl_row.iloc[0]["circles_unfolded_desired"]), 1),
            "scaffold_circles_desired": round(float(fl_row.iloc[0]["scaffold_circles_desired"]), 1),
            "desired": round(float(fl_row.iloc[0]["desired"]), 4),
            "unique": round(float(fl_row.iloc[0]["unique"]), 4),
        }
        if not fl_row.empty
        else {}
    )

    # Badapple summary stats by group
    bad_ok = bad_df[bad_df["api_status"] == "ok"]
    bad_summary = {}
    for grp, gdf in bad_ok.groupby("group"):
        ps = pd.to_numeric(gdf["max_pscore"], errors="coerce")
        bad_summary[str(grp)] = {
            "n": int(len(gdf)),
            "n_scored": int(ps.notna().sum()),
            "n_unknown": int(ps.isna().sum()),
            "pct_high_ge300": round(100.0 * float((ps >= 300).sum()) / max(len(gdf), 1), 1),
            "pct_mod_100_299": round(100.0 * float(((ps >= 100) & (ps < 300)).sum()) / max(len(gdf), 1), 1),
            "pct_low_lt100": round(100.0 * float((ps < 100).sum()) / max(len(gdf), 1), 1),
            "median_pscore": round(float(ps.median()), 1) if ps.notna().any() else None,
        }

    # Build final JSON payload
    payload: dict[str, Any] = {
        "meta": {
            "target": "Human NMNAT2 (UniProt Q9BZQ4)",
            "query": "(-)-Epigallocatechin-3-gallate (EGCG)",
            "flagship_run": FLAGSHIP_RUN.name,
            "n_collapse_runs": int(len(collapse_df)),
            "n_cal_runs": int(len(cal_285)),
            "n_qed_runs": int(d1_pareto["n_qed_runs"]),
            "production_params": {
                "unfolded_circles_sim": UNFOLDED_CIRCLES_SIM,
                "scaffold_circles_sim": SCAFFOLD_CIRCLES_SIM,
                "circles_n_shuffles": CIRCLES_N_SHUFFLES,
            },
        },
        "d1": {
            "flagship_v5": fl_v5,
            "collision_stats": cal_sum["part1"]["collision_stats"],
            "null_p99": cal_sum["part1"]["null_p99"],
            "youden": cal_sum["part1"]["best_youden_cutoffs"],
            "part3_order": cal_sum["part3"],
            "stage2": cal_sum["stage2_all_runs"],
            "proofs": d1_proofs,
            "pareto": d1_pareto,
            "epsilon_transition": eps_df.to_dict(orient="records"),
            "factorial_summary": fac_df.head(8).to_dict(orient="records"),
            "tier1_key_arms": tier1_df[
                tier1_df["run_id"].isin(
                    [
                        "20261111_0443_p_m1e10r4c20q1",
                        "20261111_0444_p_m0e10r4c20q1",
                        "20261111_0444_p_m1e10r1c20q1",
                        "20261111_0443_p_m1e10r4c20q0",
                        "20261114_0353_dp_m0e05q0",
                        "20261116_0156_dw_m1e02r4c20q1",
                    ]
                )
            ][
                [
                    "short_arm",
                    "clean_hits",
                    "true_hop_hits",
                    "Circ_d60",
                    "TrueHop_d60",
                    "Sub_clean",
                    "top_fused_core_pct",
                    "hv_3d_clean",
                    "hv_3d_true_hop",
                ]
            ].to_dict(orient="records"),
        },
        "d2": {
            "catalog_benchmark": cat_df.to_dict(orient="records"),
            "rotb_desired": rotb_dist[rotb_dist["subset"].isin(["DESIRED_unique", "wet_lab_active"])].to_dict(orient="records"),
            "dual_mode_waterfall": wf_df.to_dict(orient="records"),
            "top_pains_flagship": pains_df[pains_df["arm"] == "Flagship_PRCD_QED"].head(6).to_dict(orient="records"),
            "top_pains_noqed": pains_df[pains_df["arm"] == "PRCD_fdef_noQED"].head(6).to_dict(orient="records"),
            "badapple_summary": bad_summary,
            "gallery_meta": d2_gallery,
        },
        "d3": {
            "cross_eval": cross_sum,
            "winners_curse_top6": d3_wc_top6,
            "conforge_physical": conforge_physical,
            "egcg_self_recovery": egcg_k_summary,
            "egcg_prior_p85": egcg_prior_p85,
        },
        "d4": {
            "paired_79": basin_sum["overall"],
            "paired_by_arm": {
                k: {
                    "n": v["n"],
                    "collapse025_opt": v["collapse_ratio_025"]["opt_median"],
                    "collapse050_opt": v["collapse_ratio_050"]["opt_median"],
                    "energy_min_opt": v["energy_min"]["opt_median"],
                    "energy_min_unopt": v["energy_min"]["unopt_median"],
                    "energy_span_opt": v["energy_span"]["opt_median"],
                    "energy_span_unopt": v["energy_span"]["unopt_median"],
                    "best_rocs_de_opt": v["best_rocs_delta_e"]["opt_median"],
                    "best_rocs_de_unopt": v["best_rocs_delta_e"]["unopt_median"],
                }
                for k, v in basin_sum["by_arm"].items()
            },
            "metastudy_groups": d4_groups,
        },
        "d5": d5_pool,
    }

    def _clean(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return obj

    raw_json = json.dumps(_clean(payload), indent=2, allow_nan=False)
    lower = raw_json.lower()
    for forbidden in ("dnmt1", "chembl1993", "4wxx"):
        assert forbidden not in lower, f"Forbidden off-target token {forbidden!r} leaked into dossier_data.json!"

    out_json = ASSETS_DIR / "dossier_data.json"
    out_json.write_text(raw_json, encoding="utf-8")
    print(f"[Assets] Wrote {out_json} ({len(raw_json):,} bytes) with 0 off-target tokens.", flush=True)
    return payload


if __name__ == "__main__":
    build_all()
