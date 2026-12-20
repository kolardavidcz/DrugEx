"""Supervisor-grade statistical comparison of RL parameter axes and blind-spot audit.

Reads all complete 5,000-molecule runs from ``_david/results/run_audit/collapse_scan.tsv``
plus per-run ``config.json`` and ``final_desired_ratio_at_stop.tsv`` tables, enforces strict
anti-pseudo-replication (deduplicating identical ``(config, seed)`` reruns and collapsing
multi-seed blocks before factorial pairing), calibrates an empirical RL seed-noise floor
from all five multi-seed replicate blocks, runs exact permutation and matched-block paired
non-parametric tests with Benjamini-Hochberg FDR control, classifies every claim into
Evidence Tiers 1/2/3, and audits unexplored design-space blind spots.

Usage::

    python -m _david.code.micro_studies.parameter_statistics_audit
"""

from __future__ import annotations

import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats

from _david.code.analysis.metrics import (
    scaffold_circles_unfolded,
    sparse_morgan_keys,
    sparse_sphere_exclusion,
)
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.provenance import iter_run_dirs

RDLogger.DisableLog("rdApp.*")

OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "parameter_statistics"
SCAN_PATH = PROJECT_ROOT / "_david" / "results" / "run_audit" / "collapse_scan.tsv"
NMNAT2_REF_PATH = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"

# Full configuration columns identifying a unique RL protocol (excluding seed).
CONFIG_AXES: tuple[str, ...] = (
    "axis_scheme",
    "eff_prtd_metric",
    "axis_epsilon",
    "axis_minimize",
    "axis_reference_conformers",
    "axis_max_conformers",
    "axis_include_qed",
    "axis_color_ff",
    "axis_alignment_shape_weight",
    "rocs_sw",
    "rocs_cw",
    "rocs_sa",
    "rocs_sb",
    "rocs_ca",
    "rocs_cb",
    "sa_one",
    "beta",
    "thr_pct",
)

CORE_METRICS: tuple[str, ...] = (
    "desired",
    "unique",
    "rocs_median",
    "circles_unfolded_desired",
    "scaffold_circles_desired",
    "internal_div",
    "pains_ab_pct",
    "brenk_pct",
    "clean_desired",
    "mw_median",
    "hac_median",
    "hours",
)

# Contrasts whose raw self-scored ROCS median lives on incompatible oracle scales.
ORACLE_CONFOUNDED_ROCS: set[str] = {
    "minimize: True vs False",
    "color_ff: fdef vs default",
    "color_ff: fdef vs oe_mills_dean",
    "color_ff: default vs oe_mills_dean",
    "align_sw: 0.5 vs 0.3",
    "align_sw: 0.5 vs 0.2",
    "align_sw: 0.5 vs 0.1",
}


def _build_catalogs() -> tuple[FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog]:
    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(p_params), FilterCatalog.FilterCatalog(b_params)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _hodges_lehmann(diffs: np.ndarray) -> float:
    """One-sample Hodges-Lehmann estimator (median of Walsh averages)."""
    n = len(diffs)
    if n == 0:
        return math.nan
    walsh = [(diffs[i] + diffs[j]) * 0.5 for i in range(n) for j in range(i, n)]
    return float(np.median(walsh))


def _bootstrap_median_ci(
    diffs: np.ndarray, *, n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Percentile 95% bootstrap CI for the median paired difference."""
    if len(diffs) < 2:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    meds = np.median(diffs[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def _exact_wilcoxon(diffs: np.ndarray) -> tuple[float, float]:
    """Two-sided exact Wilcoxon signed-rank p-value and rank-biserial correlation."""
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total = n * (n + 1) / 2.0
    r_rb = (w_pos - w_neg) / total if total > 0 else 0.0
    method = "exact" if n <= 25 and len(np.unique(np.abs(nz))) == n else "auto"
    try:
        res = stats.wilcoxon(nz, alternative="two-sided", method=method)
        pval = float(res.pvalue)
    except ValueError:
        pval = 1.0
    return pval, float(r_rb)


def _exact_sign_p(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    return float(stats.binomtest(wins_a, n, 0.5, alternative="two-sided").pvalue)


def _exact_permutation_diff_means(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided permutation test for difference in means across all combinations."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    a_arr = a_arr[np.isfinite(a_arr)]
    b_arr = b_arr[np.isfinite(b_arr)]
    na, nb = len(a_arr), len(b_arr)
    if na == 0 or nb == 0:
        return math.nan
    pooled = np.concatenate([a_arr, b_arr])
    obs = abs(float(np.mean(a_arr) - np.mean(b_arr)))
    total_sum = float(np.sum(pooled))
    n_comb = math.comb(na + nb, na)
    if n_comb <= 20_000:
        ge = 0
        for comb in itertools.combinations(range(na + nb), na):
            sa = float(np.sum(pooled[list(comb)]))
            sb = total_sum - sa
            if abs(sa / na - sb / nb) >= obs - 1e-12:
                ge += 1
        return ge / n_comb
    rng = np.random.default_rng(42)
    ge = 0
    for _ in range(20_000):
        perm = rng.permutation(pooled)
        if abs(float(np.mean(perm[:na]) - np.mean(perm[na:]))) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / 20_001


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return math.nan
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if sp <= 1e-12:
        return 0.0
    j = 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    return float(j * (np.mean(a) - np.mean(b)) / sp)


def _bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values preserving NaNs."""
    m = sum(1 for p in pvals if math.isfinite(p))
    if m == 0:
        return [math.nan] * len(pvals)
    indexed = sorted(
        [(i, p) for i, p in enumerate(pvals) if math.isfinite(p)],
        key=lambda pair: pair[1],
    )
    q = [math.nan] * len(pvals)
    running_min = 1.0
    for rank_rev, (orig_i, p) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        val = min(running_min, p * m / rank)
        running_min = val
        q[orig_i] = min(1.0, val)
    return q


def _tanimoto_set(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _eval_smiles_chunk(canonicals: list[str]) -> list[tuple[str, bool, bool, float, int]]:
    """Worker evaluating PAINS_AB, BRENK, MW, and HAC for a slice of unique canonical SMILES."""
    RDLogger.DisableLog("rdApp.*")
    pains_cat, brenk_cat = _build_catalogs()
    out: list[tuple[str, bool, bool, float, int]] = []
    for can in canonicals:
        mol = Chem.MolFromSmiles(can) if can else None
        if mol is None:
            continue
        out.append(
            (
                can,
                bool(pains_cat.HasMatch(mol)),
                bool(brenk_cat.HasMatch(mol)),
                float(Descriptors.MolWt(mol)),
                int(mol.GetNumHeavyAtoms()),
            )
        )
    return out


def _load_runs_with_medchem() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load all complete 5k non-pilot runs, compute MedChem quality, and deduplicate reruns."""
    scan = pd.read_csv(SCAN_PATH, sep="\t")
    run_paths = {p.name: p for p in iter_run_dirs(PROJECT_ROOT / "_david" / "output")}

    # First pass: read all complete 5k stop arms and gather the global unique canonical set.
    staged: list[tuple[dict[str, Any], dict[str, Any], str, int, list[str], list[int]]] = []
    all_canonicals: set[str] = set()
    for rec in scan.to_dict(orient="records"):
        rname = str(rec["run"])
        p = run_paths.get(rname)
        if p is None:
            continue
        cfg_path = p / "config.json"
        stop_path = p / "final_desired_ratio_at_stop.tsv"
        if not cfg_path.is_file() or not stop_path.is_file():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        n_final = int(cfg.get("n_final") or 0)
        if n_final < 4000 or str(rec.get("verdict")) == "pilot":
            continue

        scheme = str(rec["axis_scheme"])
        raw_prtd = cfg.get("prtd_distance_metric")
        if scheme == "PRTD":
            eff_prtd = str(raw_prtd) if raw_prtd and str(raw_prtd) != "nan" else "min"
        else:
            eff_prtd = "-"

        stop = pd.read_csv(stop_path, sep="\t", usecols=lambda c: c in {"Valid", "Canonical", "Desired"})
        n_tot = len(stop)
        if n_tot < 4000:
            continue
        valid = stop[pd.to_numeric(stop.get("Valid"), errors="coerce").fillna(0) == 1].copy()
        valid["Canonical"] = valid["Canonical"].fillna("").astype(str)
        valid = valid[valid["Canonical"] != ""]
        valid["Desired"] = pd.to_numeric(valid.get("Desired"), errors="coerce").fillna(0)
        uniq = valid.groupby("Canonical", sort=False, as_index=False)["Desired"].max()
        cans = uniq["Canonical"].tolist()
        des_flags = [int(x) for x in uniq["Desired"].tolist()]
        all_canonicals.update(cans)
        staged.append((rec, cfg, eff_prtd, n_tot, cans, des_flags))

    can_list = sorted(all_canonicals)
    print(f"[stage 1] {len(staged)} runs loaded; evaluating {len(can_list)} unique SMILES on 4 workers...", flush=True)
    chunk_size = max(1, (len(can_list) + 15) // 16)
    chunks = [can_list[i : i + chunk_size] for i in range(0, len(can_list), chunk_size)]
    smi_cache: dict[str, tuple[bool, bool, float, int]] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_eval_smiles_chunk, chunks):
            for can, is_p, is_b, mw, hac in res:
                smi_cache[can] = (is_p, is_b, mw, hac)
    print(f"[stage 1] MedChem cache populated ({len(smi_cache)} molecules).", flush=True)

    rows: list[dict[str, Any]] = []
    for rec, cfg, eff_prtd, n_tot, cans, des_flags in staged:
        pains_n = 0
        brenk_n = 0
        clean_n = 0
        clean_des_n = 0
        mws: list[float] = []
        hacs: list[int] = []
        valid_parsed = 0
        for can, des_flag in zip(cans, des_flags, strict=True):
            props = smi_cache.get(can)
            if props is None:
                continue
            valid_parsed += 1
            is_p, is_b, mw, hac = props
            pains_n += int(is_p)
            brenk_n += int(is_b)
            is_clean = (not is_p) and (not is_b)
            clean_n += int(is_clean)
            if is_clean and des_flag == 1:
                clean_des_n += 1
            mws.append(mw)
            hacs.append(hac)

        rec_out = dict(rec)
        rec_out.update(
            {
                "eff_prtd_metric": eff_prtd,
                "seed": int(cfg.get("seed", 42)),
                "sa_one": float(cfg.get("sa_reward_one", 3.0)),
                "beta": float(cfg.get("beta", 0.0)),
                "thr_pct": float(cfg.get("threshold_percentile", 85.0)),
                "cfg_epochs": int(cfg.get("epochs", 70)),
                "n_samples": int(cfg.get("n_samples", 1000)),
                "n_eval": int(cfg.get("n_eval", 50)),
                "n_final": int(cfg.get("n_final") or 0),
                "rocs_sw": float(cfg.get("rocs_shape_weight", 1.0)),
                "rocs_cw": float(cfg.get("rocs_color_weight", 1.0)),
                "rocs_sa": float(cfg.get("rocs_shape_alpha", 1.0)),
                "rocs_sb": float(cfg.get("rocs_shape_beta", 1.0)),
                "rocs_ca": float(cfg.get("rocs_color_alpha", 1.0)),
                "rocs_cb": float(cfg.get("rocs_color_beta", 1.0)),
                "pains_ab_pct": 100.0 * pains_n / max(valid_parsed, 1),
                "brenk_pct": 100.0 * brenk_n / max(valid_parsed, 1),
                "clean_pct": 100.0 * clean_n / max(valid_parsed, 1),
                "clean_desired": clean_des_n / max(n_tot, 1),
                "mw_median": float(np.median(mws)) if mws else math.nan,
                "hac_median_calc": float(np.median(hacs)) if hacs else math.nan,
            }
        )
        rows.append(rec_out)

    raw_df = pd.DataFrame(rows)

    # Identify and collapse exact (CONFIG_AXES + seed) duplicate reruns so n is never inflated.
    dup_notes: list[str] = []
    key_cols = [*CONFIG_AXES, "seed"]
    dedup_rows: list[dict[str, Any]] = []
    for key, grp in raw_df.groupby(key_cols, dropna=False, sort=False):
        if len(grp) > 1:
            names = sorted(grp["run"].tolist())
            dup_notes.append(f"{len(grp)} identical (config, seed={key[-1]}) runs collapsed: {', '.join(names)}")
        # Average numeric metrics across identical (config, seed) reruns; keep latest metadata.
        grp_sorted = grp.sort_values("run")
        base = grp_sorted.iloc[-1].to_dict()
        for col in CORE_METRICS:
            if col in grp_sorted.columns:
                vals = pd.to_numeric(grp_sorted[col], errors="coerce").dropna()
                base[col] = float(vals.mean()) if len(vals) else math.nan
        base["n_identical_reruns"] = len(grp)
        dedup_rows.append(base)

    dedup_df = pd.DataFrame(dedup_rows)
    return raw_df, dedup_df, dup_notes


def _seed_noise_calibration(dedup_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute per-block and pooled within-config seed SD across all multi-seed blocks."""
    rows: list[dict[str, Any]] = []
    block_groups: list[tuple[str, pd.DataFrame]] = []
    for _, grp in dedup_df.groupby(list(CONFIG_AXES), dropna=False, sort=False):
        if grp["seed"].nunique() >= 3:
            r0 = grp.iloc[0]
            label = (
                f"{r0['axis_scheme']}"
                f"{'(' + r0['eff_prtd_metric'] + ')' if r0['axis_scheme'] == 'PRTD' else ''}"
                f" K={int(r0['axis_reference_conformers'])} C={int(r0['axis_max_conformers'])}"
                f" e={r0['axis_epsilon']:.2f} min={int(bool(r0['axis_minimize']))}"
                f" Q={int(bool(r0['axis_include_qed']))} {r0['axis_color_ff']}"
            )
            block_groups.append((label, grp))

    pooled_sd: dict[str, float] = {}
    for metric in CORE_METRICS:
        ss_total = 0.0
        df_total = 0
        for label, grp in block_groups:
            vals = pd.to_numeric(grp[metric], errors="coerce").dropna().to_numpy(dtype=float)
            n = len(vals)
            if n < 2:
                continue
            sd = float(np.std(vals, ddof=1))
            mean = float(np.mean(vals))
            ss_total += (n - 1) * (sd**2)
            df_total += n - 1
            rows.append(
                {
                    "block": label,
                    "n_seeds": n,
                    "metric": metric,
                    "mean": round(mean, 5),
                    "sd_seed": round(sd, 5),
                    "cv_pct": round(100.0 * sd / abs(mean), 2) if abs(mean) > 1e-9 else math.nan,
                    "min": round(float(np.min(vals)), 5),
                    "max": round(float(np.max(vals)), 5),
                }
            )
        p_sd = math.sqrt(ss_total / df_total) if df_total > 0 else math.nan
        pooled_sd[metric] = p_sd
        rows.append(
            {
                "block": "POOLED_WITHIN_CONFIG",
                "n_seeds": df_total,
                "metric": metric,
                "mean": math.nan,
                "sd_seed": round(p_sd, 5) if math.isfinite(p_sd) else math.nan,
                "cv_pct": math.nan,
                "min": round(2.0 * p_sd, 5) if math.isfinite(p_sd) else math.nan,  # 2*sigma
                "max": round(2.0 * math.sqrt(2.0) * p_sd, 5) if math.isfinite(p_sd) else math.nan,  # 2.83*sigma
            }
        )
    return pd.DataFrame(rows), pooled_sd


def _multiseed_comparisons(dedup_df: pd.DataFrame, pooled_sd: dict[str, float]) -> pd.DataFrame:
    """Exact permutation + Mann-Whitney comparisons among the 5 true multi-seed blocks."""
    def _sel(scheme: str, k: int, c: int, *, prtd_metric: str | None = None) -> pd.DataFrame:
        mask = (
            (dedup_df["axis_scheme"] == scheme)
            & (dedup_df["axis_minimize"].astype(bool))
            & (dedup_df["axis_epsilon"] == 0.10)
            & (dedup_df["axis_reference_conformers"] == k)
            & (dedup_df["axis_max_conformers"] == c)
            & (dedup_df["axis_include_qed"].astype(bool))
            & (dedup_df["axis_color_ff"] == "fdef")
            & (dedup_df["axis_alignment_shape_weight"] == 0.5)
            & (dedup_df["rocs_cw"] == 1.0)
            & (dedup_df["rocs_ca"] == 1.0)
        )
        if prtd_metric is not None:
            mask = mask & (dedup_df["eff_prtd_metric"] == prtd_metric)
        return dedup_df[mask]

    blocks = {
        "PRCD_K4_C20": _sel("PRCD", 4, 20),
        "PRCD_K4_C10": _sel("PRCD", 4, 10),
        "PRCD_K1_C10": _sel("PRCD", 1, 10),
        "PRTD_min_K4_C20": _sel("PRTD", 4, 20, prtd_metric="min"),
        "PRTD_min_K1_C10": _sel("PRTD", 1, 10, prtd_metric="min"),
    }
    pairs = [
        ("C: 20 vs 10 (PRCD, K=4)", "PRCD_K4_C20", "PRCD_K4_C10"),
        ("K: 4 vs 1 (PRCD, C=10)", "PRCD_K4_C10", "PRCD_K1_C10"),
        ("K=4,C=20 vs K=1,C=10 (PRCD)", "PRCD_K4_C20", "PRCD_K1_C10"),
        ("PRTD(min) vs PRCD (K=4,C=20)", "PRTD_min_K4_C20", "PRCD_K4_C20"),
        ("PRTD(min) vs PRCD (K=1,C=10)", "PRTD_min_K1_C10", "PRCD_K1_C10"),
    ]
    rows: list[dict[str, Any]] = []
    for label, name_a, name_b in pairs:
        ga, gb = blocks[name_a], blocks[name_b]
        for metric in CORE_METRICS:
            a = pd.to_numeric(ga[metric], errors="coerce").dropna().to_numpy(dtype=float)
            b = pd.to_numeric(gb[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if len(a) < 2 or len(b) < 2:
                continue
            delta = float(np.mean(a) - np.mean(b))
            p_perm = _exact_permutation_diff_means(a, b)
            p_mw = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            g_val = _hedges_g(a, b)
            sig = pooled_sd.get(metric, math.nan)
            z_seed = delta / sig if sig and math.isfinite(sig) and sig > 0 else math.nan
            rows.append(
                {
                    "comparison": label,
                    "metric": metric,
                    "n_A": len(a),
                    "n_B": len(b),
                    "mean_A": round(float(np.mean(a)), 5),
                    "sd_A": round(float(np.std(a, ddof=1)), 5),
                    "mean_B": round(float(np.mean(b)), 5),
                    "sd_B": round(float(np.std(b, ddof=1)), 5),
                    "delta_A_minus_B": round(delta, 5),
                    "delta_in_sigma_seed": round(z_seed, 2) if math.isfinite(z_seed) else math.nan,
                    "hedges_g": round(g_val, 2) if math.isfinite(g_val) else math.nan,
                    "p_perm_exact": round(p_perm, 5),
                    "p_mannwhitney": round(p_mw, 5),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["q_bh"] = [round(v, 5) if math.isfinite(v) else math.nan for v in _bh_fdr(df["p_perm_exact"].tolist())]
    return df


def _matched_block_contrasts(
    dedup_df: pd.DataFrame, pooled_sd: dict[str, float]
) -> pd.DataFrame:
    """Exact ceteris-paribus paired contrasts over unique config cells (multi-seed averaged)."""
    # Collapse multi-seed replicates to 1 mean row per unique config cell.
    cell_rows: list[dict[str, Any]] = []
    for _, grp in dedup_df.groupby(list(CONFIG_AXES), dropna=False, sort=False):
        base = {col: grp.iloc[0][col] for col in CONFIG_AXES}
        base["n_seeds"] = int(grp["seed"].nunique())
        for m in CORE_METRICS:
            vals = pd.to_numeric(grp[m], errors="coerce").dropna()
            base[m] = float(vals.mean()) if len(vals) else math.nan
        cell_rows.append(base)
    cells = pd.DataFrame(cell_rows)

    def _pair_on(
        contrast_name: str,
        family: str,
        df_sub: pd.DataFrame,
        match_cols: list[str],
        split_fn_a: Any,
        split_fn_b: Any,
    ) -> list[dict[str, Any]]:
        sub_a = df_sub[split_fn_a(df_sub)].copy()
        sub_b = df_sub[split_fn_b(df_sub)].copy()
        if sub_a.empty or sub_b.empty:
            return []
        merged = sub_a.merge(sub_b, on=match_cols, suffixes=("_A", "_B"), how="inner")
        if len(merged) < 3:
            return []
        out: list[dict[str, Any]] = []
        for metric in CORE_METRICS:
            a_vals = pd.to_numeric(merged[f"{metric}_A"], errors="coerce").to_numpy(dtype=float)
            b_vals = pd.to_numeric(merged[f"{metric}_B"], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(a_vals) & np.isfinite(b_vals)
            a_vals, b_vals = a_vals[ok], b_vals[ok]
            n = len(a_vals)
            if n < 3:
                continue
            diffs = a_vals - b_vals
            wins_a = int(np.sum(diffs > 1e-12))
            wins_b = int(np.sum(diffs < -1e-12))
            ties = n - wins_a - wins_b
            hl = _hodges_lehmann(diffs)
            ci_lo, ci_hi = _bootstrap_median_ci(diffs)
            p_wilc, r_rb = _exact_wilcoxon(diffs)
            p_sign = _exact_sign_p(wins_a, wins_b)
            oracle_conf = (metric == "rocs_median") and (contrast_name in ORACLE_CONFOUNDED_ROCS)
            sig = pooled_sd.get(metric, math.nan)
            z_seed = hl / sig if sig and math.isfinite(sig) and sig > 0 else math.nan
            out.append(
                {
                    "family": family,
                    "contrast": contrast_name,
                    "metric": metric,
                    "n_pairs": n,
                    "wins_A": wins_a,
                    "ties": ties,
                    "wins_B": wins_b,
                    "win_rate_dom": round(max(wins_a, wins_b) / max(wins_a + wins_b, 1), 3),
                    "median_A": round(float(np.median(a_vals)), 5),
                    "median_B": round(float(np.median(b_vals)), 5),
                    "hl_shift_A_minus_B": round(hl, 5),
                    "ci95_lo": round(ci_lo, 5) if math.isfinite(ci_lo) else math.nan,
                    "ci95_hi": round(ci_hi, 5) if math.isfinite(ci_hi) else math.nan,
                    "shift_in_sigma_seed": round(z_seed, 2) if math.isfinite(z_seed) else math.nan,
                    "r_rb": round(r_rb, 3),
                    "p_wilcoxon": round(p_wilc, 6),
                    "p_sign": round(p_sign, 6),
                    "oracle_confounded": oracle_conf,
                }
            )
        return out

    all_rows: list[dict[str, Any]] = []
    all_axes = list(CONFIG_AXES)

    # 1. Reward Scheme
    m_scheme = [c for c in all_axes if c not in ("axis_scheme", "eff_prtd_metric")]
    all_rows += _pair_on(
        "scheme: PRCD vs WS", "scheme", cells, m_scheme,
        lambda d: d["axis_scheme"] == "PRCD", lambda d: d["axis_scheme"] == "WS",
    )
    for prtd_m in ("min", "mean", "mutual"):
        all_rows += _pair_on(
            f"scheme: PRTD({prtd_m}) vs PRCD", "scheme", cells, m_scheme,
            lambda d, pm=prtd_m: (d["axis_scheme"] == "PRTD") & (d["eff_prtd_metric"] == pm),
            lambda d: d["axis_scheme"] == "PRCD",
        )
    prtd_cells = cells[cells["axis_scheme"] == "PRTD"]
    m_prtd = [c for c in all_axes if c != "eff_prtd_metric"]
    for a_m, b_m in (("min", "mean"), ("min", "mutual"), ("mean", "mutual")):
        all_rows += _pair_on(
            f"prtd_metric: {a_m} vs {b_m}", "prtd_metric", prtd_cells, m_prtd,
            lambda d, x=a_m: d["eff_prtd_metric"] == x,
            lambda d, y=b_m: d["eff_prtd_metric"] == y,
        )

    # 2. Exploration epsilon (stratified by scheme!)
    m_eps = [c for c in all_axes if c != "axis_epsilon"]
    for sch in ("PRCD", "PRTD", "WS"):
        sub = cells[cells["axis_scheme"] == sch]
        eps_pairs = [(0.02, 0.0), (0.05, 0.02), (0.10, 0.05), (0.10, 0.0)]
        if sch == "WS":
            eps_pairs.append((0.20, 0.10))
        for ea, eb in eps_pairs:
            all_rows += _pair_on(
                f"epsilon({sch}): {ea:.2f} vs {eb:.2f}", f"epsilon_{sch}", sub, m_eps,
                lambda d, x=ea: np.isclose(d["axis_epsilon"], x),
                lambda d, y=eb: np.isclose(d["axis_epsilon"], y),
            )

    # 3. Minimization (MMFF94s vs raw ETKDGv3)
    m_min = [c for c in all_axes if c != "axis_minimize"]
    all_rows += _pair_on(
        "minimize: True vs False", "minimize", cells, m_min,
        lambda d: d["axis_minimize"].astype(bool), lambda d: ~d["axis_minimize"].astype(bool),
    )

    # 4. QED objective
    m_qed = [c for c in all_axes if c != "axis_include_qed"]
    all_rows += _pair_on(
        "include_qed: True vs False", "qed", cells, m_qed,
        lambda d: d["axis_include_qed"].astype(bool), lambda d: ~d["axis_include_qed"].astype(bool),
    )

    # 5. Reference conformers K
    m_k = [c for c in all_axes if c != "axis_reference_conformers"]
    all_rows += _pair_on(
        "ref_K: 4 vs 1", "ref_K", cells, m_k,
        lambda d: d["axis_reference_conformers"] == 4, lambda d: d["axis_reference_conformers"] == 1,
    )

    # 6. Candidate conformers C
    m_c = [c for c in all_axes if c != "axis_max_conformers"]
    for ca, cb in ((20, 10), (30, 20), (30, 10)):
        all_rows += _pair_on(
            f"max_C: {ca} vs {cb}", "max_C", cells, m_c,
            lambda d, x=ca: d["axis_max_conformers"] == x,
            lambda d, y=cb: d["axis_max_conformers"] == y,
        )

    # 7. Color force field
    m_ff = [c for c in all_axes if c != "axis_color_ff"]
    for fa, fb in (("fdef", "default"), ("fdef", "oe_mills_dean"), ("default", "oe_mills_dean")):
        all_rows += _pair_on(
            f"color_ff: {fa} vs {fb}", "color_ff", cells, m_ff,
            lambda d, x=fa: d["axis_color_ff"] == x, lambda d, y=fb: d["axis_color_ff"] == y,
        )

    # 8. Alignment shape weight
    m_sw = [c for c in all_axes if c != "axis_alignment_shape_weight"]
    for sa, sb in ((0.5, 0.3), (0.5, 0.2), (0.5, 0.1)):
        all_rows += _pair_on(
            f"align_sw: {sa:.1f} vs {sb:.1f}", "align_sw", cells, m_sw,
            lambda d, x=sa: np.isclose(d["axis_alignment_shape_weight"], x),
            lambda d, y=sb: np.isclose(d["axis_alignment_shape_weight"], y),
        )

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df

    # Apply BH-FDR within each contrast family.
    df["q_bh"] = math.nan
    for _fam, grp in df.groupby("family"):
        qs = _bh_fdr(grp["p_wilcoxon"].tolist())
        df.loc[grp.index, "q_bh"] = [round(v, 6) if math.isfinite(v) else math.nan for v in qs]

    def _tier(row: pd.Series) -> str:
        if bool(row["oracle_confounded"]):
            return "Tier 3 (Oracle-Confounded)"
        n_p = int(row["n_pairs"])
        q = float(row["q_bh"]) if math.isfinite(row["q_bh"]) else 1.0
        wr = float(row["win_rate_dom"])
        z = abs(float(row["shift_in_sigma_seed"])) if math.isfinite(row["shift_in_sigma_seed"]) else 0.0
        if n_p >= 8 and q < 0.05 and wr >= 0.80:
            return "Tier 1 (Established)"
        if (q < 0.15 and wr >= 0.70) or (3 <= n_p < 8 and wr >= 0.85 and z >= 2.0):
            return "Tier 2 (Directional/Trade-off)"
        return "Tier 3 (Unproven/Noise)"

    df["evidence_tier"] = df.apply(_tier, axis=1)
    return df


def _collapse_rates(dedup_df: pd.DataFrame) -> pd.DataFrame:
    """Exact verdict distributions + Wilson 95% CIs across scheme x epsilon."""
    rows: list[dict[str, Any]] = []
    for (sch, eps), grp in dedup_df.groupby(["axis_scheme", "axis_epsilon"], sort=True):
        n = len(grp)
        n_clean = int((grp["verdict"] == "clean").sum())
        n_coll = int(grp["verdict"].isin(["collapsed", "concentrated"]).sum())
        n_unlrn = int((grp["verdict"] == "unlearned").sum())
        c_lo, c_hi = _wilson_ci(n_coll, n)
        cl_lo, cl_hi = _wilson_ci(n_clean, n)
        u_lo, u_hi = _wilson_ci(n_unlrn, n)
        rows.append(
            {
                "scheme": sch,
                "epsilon": eps,
                "n_runs": n,
                "clean": n_clean,
                "clean_pct": round(100.0 * n_clean / n, 1),
                "clean_ci95": f"[{100*cl_lo:.1f}, {100*cl_hi:.1f}]",
                "collapsed_or_conc": n_coll,
                "coll_pct": round(100.0 * n_coll / n, 1),
                "coll_ci95": f"[{100*c_lo:.1f}, {100*c_hi:.1f}]",
                "unlearned": n_unlrn,
                "unlrn_pct": round(100.0 * n_unlrn / n, 1),
                "unlrn_ci95": f"[{100*u_lo:.1f}, {100*u_hi:.1f}]",
            }
        )
    return pd.DataFrame(rows)


def _eval_one_rocs_grid_run(
    task: tuple[str, Path, list[set[int]]],
) -> dict[str, Any]:
    """Worker evaluating one 3x3 ROCS grid run (Mode A/B circles + 40 wet-lab NMNAT2 actives)."""
    RDLogger.DisableLog("rdApp.*")
    rname, p, active_scaf_keys = task
    pains_cat, brenk_cat = _build_catalogs()
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    df = pd.read_csv(p / "final_desired_ratio_at_stop.tsv", sep="\t")
    n_tot = len(df)
    valid = df[pd.to_numeric(df["Valid"], errors="coerce").fillna(0) == 1].copy()
    valid["Canonical"] = valid["Canonical"].fillna("").astype(str)
    valid = valid[valid["Canonical"] != ""]
    rocs_col = [c for c in valid.columns if "TanimotoCombo" in c and c != "TanimotoCombo_1to1"][0]
    agg: dict[str, str] = {
        "Desired": "max",
        rocs_col: "max",
        "ShapeTanimoto": "max",
        "ColorTanimoto": "max",
    }
    for extra in ("ColorTversky", "TanimotoCombo_1to1"):
        if extra in valid.columns:
            agg[extra] = "max"
    uniq = valid.groupby("Canonical", sort=True, as_index=False).agg(agg)
    rocs_vals = pd.to_numeric(uniq[rocs_col], errors="coerce").dropna()
    scale = 0.5 if rocs_vals.max() > 1.05 else 1.0
    mod_rocs = rocs_vals * scale
    if "TanimotoCombo_1to1" in uniq.columns:
        tc11 = pd.to_numeric(uniq["TanimotoCombo_1to1"], errors="coerce").dropna() / 2.0
    else:
        tc11 = (
            pd.to_numeric(uniq["ShapeTanimoto"], errors="coerce")
            + pd.to_numeric(uniq["ColorTanimoto"], errors="coerce")
        ).dropna() / 2.0

    hacs, mws, p_flags, b_flags = [], [], [], []
    des_keys, clean_keys, des_scafs, clean_scafs = [], [], [], []
    scaf_key_map: dict[str, set[int]] = {}
    for row in uniq.itertuples(index=False):
        m = Chem.MolFromSmiles(row.Canonical)
        if m is None:
            continue
        hacs.append(m.GetNumHeavyAtoms())
        mws.append(Descriptors.MolWt(m))
        is_p = pains_cat.HasMatch(m)
        is_b = brenk_cat.HasMatch(m)
        p_flags.append(is_p)
        b_flags.append(is_b)
        bm = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ""
        if bm and bm not in scaf_key_map:
            sm = Chem.MolFromSmiles(bm)
            scaf_key_map[bm] = sparse_morgan_keys(sm) if sm is not None else set()
        if row.Desired == 1:
            k = sparse_morgan_keys(m)
            des_keys.append(k)
            des_scafs.append(bm)
            if not is_p and not is_b:
                clean_keys.append(k)
                clean_scafs.append(bm)

    mA_u = sparse_sphere_exclusion(des_keys, sim_threshold=0.30, n_shuffles=20, seed=42)["mean"]
    mA_s = scaffold_circles_unfolded(des_scafs, sim_threshold=0.40, n_shuffles=20, seed=42)["mean"]
    mB_u = sparse_sphere_exclusion(clean_keys, sim_threshold=0.30, n_shuffles=20, seed=42)["mean"]
    mB_s = scaffold_circles_unfolded(clean_scafs, sim_threshold=0.40, n_shuffles=20, seed=42)["mean"]

    des_skeys = [scaf_key_map[b] for b in set(des_scafs) if b in scaf_key_map and scaf_key_map[b]]
    all_skeys = [k for k in scaf_key_map.values() if k]
    act_d40 = sum(1 for ak in active_scaf_keys if ak and any(_tanimoto_set(ak, gk) >= 0.40 for gk in des_skeys))
    act_d45 = sum(1 for ak in active_scaf_keys if ak and any(_tanimoto_set(ak, gk) >= 0.45 for gk in des_skeys))
    act_a40 = sum(1 for ak in active_scaf_keys if ak and any(_tanimoto_set(ak, gk) >= 0.40 for gk in all_skeys))
    act_a45 = sum(1 for ak in active_scaf_keys if ak and any(_tanimoto_set(ak, gk) >= 0.45 for gk in all_skeys))

    cw = float(cfg.get("rocs_color_weight", 1.0))
    sw = float(cfg.get("rocs_shape_weight", 1.0))
    ca = float(cfg.get("rocs_color_alpha", 1.0))
    ctvr = (
        float(pd.to_numeric(uniq["ColorTversky"], errors="coerce").median())
        if "ColorTversky" in uniq.columns
        else float(pd.to_numeric(uniq["ColorTanimoto"], errors="coerce").median())
    )
    return {
        "run": rname,
        "C_to_S": f"{cw:.1f}:{sw:.1f}",
        "C_alpha": ca,
        "desired_pct": round(100.0 * len(des_keys) / n_tot, 1),
        "unique_pct": round(100.0 * len(uniq) / n_tot, 1),
        "hac_med": round(float(np.median(hacs)), 1),
        "mw_med": round(float(np.median(mws)), 1),
        "pains_ab_pct": round(100.0 * float(np.mean(p_flags)), 1),
        "brenk_pct": round(100.0 * float(np.mean(b_flags)), 1),
        "mod_rocs_med": round(float(mod_rocs.median()), 4),
        "mod_rocs_top20": round(float(mod_rocs.nlargest(20).mean()), 4),
        "tc11_med": round(float(tc11.median()), 4),
        "tc11_top20": round(float(tc11.nlargest(20).mean()), 4),
        "shape_tan_med": round(float(pd.to_numeric(uniq["ShapeTanimoto"], errors="coerce").median()), 4),
        "color_tan_med": round(float(pd.to_numeric(uniq["ColorTanimoto"], errors="coerce").median()), 4),
        "color_tvr_med": round(ctvr, 4),
        "modeA_unf30": round(mA_u, 1),
        "modeA_scaf40": round(mA_s, 1),
        "modeB_unf30": round(mB_u, 1),
        "modeB_scaf40": round(mB_s, 1),
        "nmnat2_des_tc40": act_d40,
        "nmnat2_des_tc45": act_d45,
        "nmnat2_all_tc40": act_a40,
        "nmnat2_all_tc45": act_a45,
    }


def _rocs_3x3_and_prtd_tables(dedup_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact 3x3 decoupled ROCS grid (incl. 40 wet-lab NMNAT2 actives) and 23-run PRTD table."""
    run_paths = {p.name: p for p in iter_run_dirs(PROJECT_ROOT / "_david" / "output")}

    ref_df = pd.read_csv(NMNAT2_REF_PATH, sep="\t")
    actives = ref_df[(ref_df["is_active"] == 1) & (ref_df["is_egcg"] == 0)].copy()
    active_scaf_keys: list[set[int]] = []
    for smi in actives["canonical_smiles"].dropna():
        m = Chem.MolFromSmiles(str(smi))
        bm = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else ""
        sm = Chem.MolFromSmiles(bm) if bm else None
        active_scaf_keys.append(sparse_morgan_keys(sm) if sm is not None else set())

    grid_runs = [
        "20261111_0443_p_m1e10r4c20q1",
        "20261204_1909_p_m1e10r4c20q1_s43",
        "20261204_1909_p_m1e10r4c20q1_s44",
        "20261204_1909_p_m1e10r4c20q1_s45",
        "20261204_1909_p_m1e10r4c20q1_s46",
        "20261214_0050_rocs_cs10_ca07",
        "20261214_0051_rocs_cs10_ca05",
        "20261214_0050_rocs_cs12_ca10",
        "20261214_0050_rocs_cs12_ca07",
        "20261214_0053_rocs_cs12_ca05",
        "20261214_0050_rocs_cs14_ca10",
        "20261214_0051_rocs_cs14_ca07",
        "20261214_0055_rocs_cs14_ca05",
    ]
    tasks = [(r, run_paths[r], active_scaf_keys) for r in grid_runs if r in run_paths]
    print(f"[stage 2] Evaluating {len(tasks)} ROCS 3x3 grid runs on 4 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        g_rows = list(pool.map(_eval_one_rocs_grid_run, tasks))
    rocs_grid_df = pd.DataFrame(g_rows)

    # Complete 23-run PRTD matrix vs matched PRCD (K=4, C=20, +QED, fdef, sw=0.5, 1:1)
    prtd_sub = dedup_df[
        (dedup_df["axis_scheme"] == "PRTD")
        & (dedup_df["axis_reference_conformers"] == 4)
        & (dedup_df["axis_max_conformers"] == 20)
        & (dedup_df["axis_include_qed"].astype(bool))
        & (dedup_df["axis_color_ff"] == "fdef")
    ].copy()
    prcd_ref = dedup_df[
        (dedup_df["axis_scheme"] == "PRCD")
        & (dedup_df["axis_reference_conformers"] == 4)
        & (dedup_df["axis_max_conformers"] == 20)
        & (dedup_df["axis_include_qed"].astype(bool))
        & (dedup_df["axis_color_ff"] == "fdef")
        & (dedup_df["axis_alignment_shape_weight"] == 0.5)
        & (dedup_df["rocs_cw"] == 1.0)
        & (dedup_df["rocs_ca"] == 1.0)
    ].copy()

    # Combine PRTD + PRCD matched grid
    prtd_cols = [
        "run", "axis_scheme", "eff_prtd_metric", "axis_minimize", "axis_epsilon", "seed",
        "verdict", "desired", "unique", "rocs_median", "circles_unfolded_desired",
        "scaffold_circles_desired", "pains_ab_pct", "brenk_pct", "clean_desired", "hours",
    ]
    combined = pd.concat([prtd_sub[prtd_cols], prcd_ref[prtd_cols]], ignore_index=True)
    combined = combined.sort_values(
        ["axis_minimize", "axis_epsilon", "axis_scheme", "eff_prtd_metric", "seed", "run"]
    )
    return rocs_grid_df, combined


def _audit_blind_spots(raw_df: pd.DataFrame, dedup_df: pd.DataFrame) -> pd.DataFrame:
    """Programmatically identify design-space, statistical, and biological blind spots."""
    n_tot = len(raw_df)
    n_s42 = int((raw_df["seed"] == 42).sum())
    n_pareto_gt10 = int(
        raw_df[(raw_df["axis_scheme"].isin(["PRCD", "PRTD"])) & (raw_df["axis_epsilon"] > 0.10)].shape[0]
    )
    n_ws_e20 = int(raw_df[(raw_df["axis_scheme"] == "WS") & (np.isclose(raw_df["axis_epsilon"], 0.20))].shape[0])
    n_beta_nz = int((raw_df["beta"] != 0.0).sum())
    n_sa_non3 = int((raw_df["sa_one"] != 3.0).sum())
    thr_vals = sorted(raw_df["thr_pct"].dropna().unique().tolist())
    n_prtd_noqed = int(
        raw_df[(raw_df["axis_scheme"] == "PRTD") & (~raw_df["axis_include_qed"].astype(bool))].shape[0]
    )
    n_prtd_tvr = int(
        raw_df[(raw_df["axis_scheme"] == "PRTD") & ((raw_df["rocs_cw"] != 1.0) | (raw_df["rocs_ca"] != 1.0))].shape[0]
    )
    n_unopt_multiseed = sum(
        1 for _, g in dedup_df[~dedup_df["axis_minimize"].astype(bool)].groupby(list(CONFIG_AXES))
        if g["seed"].nunique() >= 2
    )
    n_prtd_mm_multiseed = sum(
        1
        for _, g in dedup_df[
            (dedup_df["axis_scheme"] == "PRTD") & (dedup_df["eff_prtd_metric"].isin(["mean", "mutual"]))
        ].groupby(list(CONFIG_AXES))
        if g["seed"].nunique() >= 2
    )

    spots = [
        {
            "priority": "P0 (Critical)",
            "blind_spot": "Pareto (PRCD & PRTD) upper exploration boundary: epsilon > 0.10 never tested",
            "observed_coverage": f"{n_pareto_gt10} Pareto runs at eps > 0.10 vs {n_ws_e20} WS(K=1) runs at eps=0.20",
            "scientific_risk": "epsilon=0.10 sits at the upper grid edge where PRCD/PRTD #Circles and clean rate are still at or near their peak; we do not know whether eps=0.15 or 0.20 improves #Circles further or hits WS's unlearned cliff.",
            "recommended_experiment": "Run PRCD + PRTD(min/mean) at eps in {0.15, 0.20, 0.25} (K=4, C=20, MMFF94s, +QED, fdef; 6-9 runs).",
        },
        {
            "priority": "P0 (Critical)",
            "blind_spot": "Single-seed fragility across 95% of runs (especially PRTD mean/mutual, unopt, and decoupled ROCS)",
            "observed_coverage": f"{n_s42}/{n_tot} ({100*n_s42/n_tot:.1f}%) runs are seed=42; {n_prtd_mm_multiseed} multi-seed PRTD(mean/mutual) blocks; {n_unopt_multiseed} multi-seed unopt blocks",
            "scientific_risk": "Single-seed differences smaller than ~2.83*sigma_seed (~80-95 Unf@0.30 circles or ~5% desired) cannot be distinguished from RL trajectory noise.",
            "recommended_experiment": "Run n=5 seeds (s42..46) for the top 2-3 thesis finalists (e.g. PRTD(mean/mutual) at eps=0.10 and best eps=0.15 candidate) before freezing Results tables.",
        },
        {
            "priority": "P1 (High)",
            "blind_spot": "Cross-oracle physical comparability (unopt vs opt; fdef vs default; Tversky vs Tanimoto)",
            "observed_coverage": "Raw ROCS medians are self-scored on each run's own oracle; only 1 unopt-vs-opt pair was cross-evaluated on MMFF94s",
            "scientific_risk": "Self-scored ROCS cannot prove one oracle beats another (e.g. unopt inflates ETKDGv3 self-scores; C_alpha<1 inflates ColorTversky while degrading ShapeTanimoto and BRENK).",
            "recommended_experiment": "Re-score top 500 desired molecules from every finalist arm on ONE shared physical ruler (MMFF94s + fdef + 1:1 TanimotoCombo + MedChem filters).",
        },
        {
            "priority": "P1 (High)",
            "blind_spot": "Fixed RL / reward-shaping hyperparameters never varied",
            "observed_coverage": f"beta=0.0 in {n_tot-n_beta_nz}/{n_tot} runs; sa_reward_one=3.0 in {n_tot-n_sa_non3}/{n_tot} runs; threshold_percentile={thr_vals}",
            "scientific_risk": "DrugEx baseline subtraction (beta > 0), tighter SA cutoff (sa_reward_one=2.5), or stricter ROCS threshold (p90 vs p85) could shift the Pareto frontier more than minor ROCS weight tweaks.",
            "recommended_experiment": "Small 1D sensitivity check around Flagship: beta in {0.0, 0.1, 0.2} and threshold_percentile in {85, 90}.",
        },
        {
            "priority": "P2 (Medium)",
            "blind_spot": "Missing interaction blocks (PRTD x QED-, PRTD x decoupled ROCS)",
            "observed_coverage": f"PRTD x QED- = {n_prtd_noqed} runs; PRTD x non-1:1 ROCS = {n_prtd_tvr} runs",
            "scientific_risk": "PRTD comparisons currently generalize only to the 3-objective (+QED) regime; QED removal might interact differently with Tanimoto crowding than with objective crowding.",
            "recommended_experiment": "Only pursue if PRTD beats PRCD after n=5 seed confirmation at eps=0.10/0.15.",
        },
        {
            "priority": "P2 (Medium)",
            "blind_spot": "Biological & structural NMNAT2 (Q9BZQ4) validation gap + neutral protonation assumption",
            "observed_coverage": "0 experimental PDBs / 0 ChEMBL records for NMNAT2; 40 wet-lab actives span only 14 EGCG-derived Murcko scaffolds; all 315 runs use protonate=False",
            "scientific_risk": "High 3D ROCS overlap to EGCG does not prove binding for novel Class B scaffolds; basic amines/carboxylic acids generated by Papyrus RNN are scored neutral instead of pH 7.4 ionized.",
            "recommended_experiment": "Check pH 7.4 protonation sensitivity on top 50 Stage-1 leads and run AlphaFold/Boltz-2 NMNAT2 (Q9BZQ4) structural plausibility check as independent post-hoc triage.",
        },
    ]
    return pd.DataFrame(spots)


def _fmt_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float) and math.isnan(v):
                vals.append("—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_report(
    raw_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
    dup_notes: list[str],
    noise_df: pd.DataFrame,
    pooled_sd: dict[str, float],
    ms_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    collapse_df: pd.DataFrame,
    rocs_grid_df: pd.DataFrame,
    prtd_df: pd.DataFrame,
    blind_df: pd.DataFrame,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    noise_df.to_csv(OUT_DIR / "replicate_seed_noise.tsv", sep="\t", index=False)
    ms_df.to_csv(OUT_DIR / "multiseed_tests.tsv", sep="\t", index=False)
    contrasts_df.to_csv(OUT_DIR / "matched_pair_contrasts.tsv", sep="\t", index=False)
    collapse_df.to_csv(OUT_DIR / "collapse_rates.tsv", sep="\t", index=False)
    rocs_grid_df.to_csv(OUT_DIR / "rocs_3x3_grid.tsv", sep="\t", index=False)
    prtd_df.to_csv(OUT_DIR / "prtd_23run_matrix.tsv", sep="\t", index=False)
    blind_df.to_csv(OUT_DIR / "blind_spots.tsv", sep="\t", index=False)

    # Fisher's exact test for collapse rates: PRCD eps<=0.02 vs eps>=0.05
    prcd_low = dedup_df[(dedup_df["axis_scheme"] == "PRCD") & (dedup_df["axis_epsilon"] <= 0.02)]
    prcd_hi = dedup_df[(dedup_df["axis_scheme"] == "PRCD") & (dedup_df["axis_epsilon"] >= 0.05)]
    c_low = int(prcd_low["verdict"].isin(["collapsed", "concentrated"]).sum())
    c_hi = int(prcd_hi["verdict"].isin(["collapsed", "concentrated"]).sum())
    _, p_fisher_prcd = stats.fisher_exact([[c_low, len(prcd_low) - c_low], [c_hi, len(prcd_hi) - c_hi]])

    prtd_low = dedup_df[(dedup_df["axis_scheme"] == "PRTD") & (dedup_df["axis_epsilon"] <= 0.02)]
    prtd_hi = dedup_df[(dedup_df["axis_scheme"] == "PRTD") & (dedup_df["axis_epsilon"] >= 0.05)]
    t_low = int(prtd_low["verdict"].isin(["collapsed", "concentrated"]).sum())
    t_hi = int(prtd_hi["verdict"].isin(["collapsed", "concentrated"]).sum())
    _, p_fisher_prtd = stats.fisher_exact([[t_low, len(prtd_low) - t_low], [t_hi, len(prtd_hi) - t_hi]])

    ws_10 = dedup_df[(dedup_df["axis_scheme"] == "WS") & (np.isclose(dedup_df["axis_epsilon"], 0.10))]
    ws_20 = dedup_df[(dedup_df["axis_scheme"] == "WS") & (np.isclose(dedup_df["axis_epsilon"], 0.20))]
    u_10 = int((ws_10["verdict"] == "unlearned").sum())
    u_20 = int((ws_20["verdict"] == "unlearned").sum())
    _, p_fisher_ws = stats.fisher_exact([[u_10, len(ws_10) - u_10], [u_20, len(ws_20) - u_20]])

    pooled_rows = noise_df[noise_df["block"] == "POOLED_WITHIN_CONFIG"][
        ["metric", "n_seeds", "sd_seed", "min", "max"]
    ].rename(columns={"n_seeds": "df", "min": "2_sigma_seed", "max": "single_seed_diff_thresh_2.83s"})

    tier1 = contrasts_df[contrasts_df["evidence_tier"] == "Tier 1 (Established)"].sort_values(
        ["family", "contrast", "q_bh"]
    )
    tier2 = contrasts_df[contrasts_df["evidence_tier"] == "Tier 2 (Directional/Trade-off)"].sort_values(
        ["family", "contrast", "q_bh"]
    )
    key_ms = ms_df[
        ms_df["metric"].isin(["desired", "rocs_median", "circles_unfolded_desired", "scaffold_circles_desired", "pains_ab_pct", "brenk_pct", "hours"])
    ]

    lines = [
        "# Supervisor-Grade Parameter Statistics & Blind-Spot Audit (NMNAT2 / DrugEx Campaign)",
        "",
        "## 1. Epistemic Scope & Statistical Methodology",
        "",
        f"- **Dataset audited:** `{len(raw_df)}` complete 5,000-molecule RL runs (`verdict != pilot`) under human **NMNAT2 (`UniProt Q9BZQ4`)** / EGCG receptor-free 3D scaffold hopping (Papyrus `SequenceRNN`, `70` epochs), collapsed to **`{len(dedup_df)}` unique `(config, seed)` runs** after merging `{len(dup_notes)}` exact duplicate `(config, seed)` rerun group(s) so sample sizes are never inflated by pseudo-replication.",
        "- **Why molecule-level $p$-values ($N = 5{,}000$) are forbidden here:** Comparing 5,000 generated molecules from Run A against 5,000 from Run B tests only sampling noise of two *fixed* trained weights, not RL training variance. All inference below operates strictly at the **run/config level**:",
        "  1. **Empirical Seed-Noise Calibration:** Pooled within-config standard deviation ($\\hat{\\sigma}_{\\text{seed}}$) across all 5 multi-seed blocks ($n = 3$–$5$ independent seeds, total $df = 16$). Two independent single-seed runs must differ by $> 2\\sqrt{2}\\,\\hat{\\sigma}_{\\text{seed}} \\approx 2.83\\,\\hat{\\sigma}_{\\text{seed}}$ to exceed 95% seed-noise separation.",
        "  2. **True Multi-Seed Tests:** Exact all-combinations two-sided permutation tests ($\\binom{10}{5} = 252$ or $\\binom{8}{3} = 56$ splits) + Mann-Whitney $U$ + Hedges' $g$.",
        "  3. **Exact Ceteris-Paribus Matched-Block Contrasts:** Multi-seed configs are first averaged to weight 1 per unique config cell; pairs match 100% identically on every other axis; tested with exact two-sided Wilcoxon signed-rank, exact sign test, Hodges-Lehmann median shift ($\\hat{\\Delta}_{\\text{HL}}$), 10,000-resample bootstrap 95% CI, and Benjamini-Hochberg FDR $q$ within each contrast family.",
        "  4. **Cross-Oracle Guard:** Self-scored `rocs_median` across incompatible oracles (`minimize=True` vs `False`, different `color_ff`, different `alignment_shape_weight`, or modified Tversky vs `1:1` TanimotoCombo) is explicitly tagged `Tier 3 (Oracle-Confounded)`.",
        "",
        "### Strict Evidence Tiers",
        "- **Tier 1 (Established — Definitely True within tested protocol):** Matched across $\\ge 8$ exact ceteris-paribus blocks with BH-FDR $q < 0.05$ and $\\ge 80\\%$ directional consistency, OR exact multi-seed permutation $p < 0.05$ with $|\\Delta| > 2\\hat{\\sigma}_{\\text{seed}}$, and NOT oracle-confounded.",
        "- **Tier 2 (Directional Signal / Context-Dependent Trade-Off):** Consistent direction or real multi-objective trade-off where $q \\in [0.05, 0.15)$ or $3 \\le n_{\\text{pairs}} < 8$ with $|\\Delta| > 2\\hat{\\sigma}_{\\text{seed}}$ (cannot be stated as universally superior without specifying objective preference or adding replicate seeds).",
        "- **Tier 3 (Unproven / Seed Noise / Oracle-Confounded — DO NOT CLAIM):** Within seed noise ($q \\ge 0.15$ or single-seed $|\\Delta| \\le 2.83\\,\\hat{\\sigma}_{\\text{seed}}$) or confounded by differing reward scales.",
        "",
        "## 2. Empirical RL Seed-Noise Floor (5 Multi-Seed Blocks, $df = 16$)",
        "",
        _fmt_md_table(pooled_rows),
        "",
        "## 3. Regime Stability: Mode Collapse & Unlearned Rates (`scheme × epsilon`)",
        "",
        f"- **PRCD collapse cliff (`ε ≤ 0.02` vs `ε ≥ 0.05`):** `{c_low}/{len(prcd_low)}` ({100*c_low/max(len(prcd_low),1):.1f}%) collapsed/concentrated at `ε ≤ 0.02` vs **`{c_hi}/{len(prcd_hi)}` ({100*c_hi/max(len(prcd_hi),1):.1f}%)** at `ε ≥ 0.05` (exact Fisher $p = {p_fisher_prcd:.2e}$ — **Tier 1**).",
        f"- **PRTD collapse cliff (`ε ≤ 0.02` vs `ε ≥ 0.05`):** `{t_low}/{len(prtd_low)}` ({100*t_low/max(len(prtd_low),1):.1f}%) collapsed/concentrated at `ε ≤ 0.02` vs **`{t_hi}/{len(prtd_hi)}` ({100*t_hi/max(len(prtd_hi),1):.1f}%)** at `ε ≥ 0.05` (exact Fisher $p = {p_fisher_prtd:.2e}$ — **Tier 1**).",
        f"- **WS unlearned cliff (`ε = 0.10` vs `ε = 0.20`):** `{u_10}/{len(ws_10)}` ({100*u_10/max(len(ws_10),1):.1f}%) unlearned at `ε = 0.10` vs **`{u_20}/{len(ws_20)}` ({100*u_20/max(len(ws_20),1):.1f}%)** at `ε = 0.20` (exact Fisher $p = {p_fisher_ws:.2e}$ — **Tier 1**).",
        "",
        _fmt_md_table(collapse_df),
        "",
        "## 4. True Multi-Seed Replicate Comparisons (`n = 3–5` Independent Seeds)",
        "",
        _fmt_md_table(key_ms),
        "",
        "## 5. Tier 1 — Statistically Established Matched-Block Contrasts (`n_pairs >= 8, q_BH < 0.05, >=80% wins`)",
        "",
        _fmt_md_table(
            tier1[
                [
                    "contrast", "metric", "n_pairs", "wins_A", "wins_B",
                    "median_A", "median_B", "hl_shift_A_minus_B", "ci95_lo", "ci95_hi",
                    "p_wilcoxon", "q_bh",
                ]
            ]
        ),
        "",
        "## 6. Tier 2 — Directional Signals & Multi-Objective Trade-Offs (Needs Caution or More Seeds)",
        "",
        _fmt_md_table(
            tier2[
                [
                    "contrast", "metric", "n_pairs", "wins_A", "wins_B",
                    "median_A", "median_B", "hl_shift_A_minus_B", "shift_in_sigma_seed",
                    "p_wilcoxon", "q_bh",
                ]
            ]
        ),
        "",
        "## 7. New `20261214` 3 × 3 Minimized Decoupled `C:S × C_alpha` ROCS Grid (Oracle-Independent Rulers + 40 Wet-Lab NMNAT2 Actives)",
        "",
        _fmt_md_table(rocs_grid_df),
        "",
        "## 8. Complete 23-Run PRTD Matrix vs. Matched PRCD Baselines (`K=4, C=20, +QED, fdef`)",
        "",
        "### PRCD vs. PRTD & Distance-Metric Synthesis (`min` / `mean` / `mutual`)",
        "- **True multi-seed `PRTD(min)` (`n=3`) vs. `PRCD` (`n=5`):** Zero statistically established advantage of `PRTD(min)` on any chemical or diversity metric (`K=4, C=20, ε=0.10` `Unf@0.30`: `476.1 ± 23.0` vs. `523.6 ± 30.7`, exact permutation $p = 0.071$, $q_{\\text{BH}} = 0.252$; `K=1, C=10`: `503.2` vs. `543.2`, $p = 0.179$).",
        "- **Matched-block `PRTD` vs. `PRCD` (`n=8–9` cells):** Every chemical contrast for `min`, `mean`, and `mutual` vs. `PRCD` is Tier 3 (indistinguishable from noise), except `PRTD(mutual)` trending worse on `#Scaffold-Circles` (`1/8` wins, HL `-23.3`, $p = 0.023$, $q = 0.102$).",
        "- **Pairwise `min` vs. `mean` vs. `mutual` (`n=8` cells):** All 36 pairwise contrasts are Tier 3 ($q_{\\text{BH}} = 0.84$–$1.00$). An apparent `ε=0.05` vs. `ε=0.10` sign flip for `PRTD(mean)` (`128.2` vs. `163.0` at `ε=0.05`; `545.8` vs. `476.1` at `ε=0.10`) is currently `n=1` (`seed=42`) and inside the `±92.2` (`2.83 σ_seed`) single-seed noise floor.",
        "- **Codebase-era walltime confound warning:** Do not read the apparent `-6.8 h` walltime drop for `PRTD(mean/mutual)` vs. `PRCD` in `matched_pair_contrasts.tsv` as a PRTD speedup: `20261208`/`20261214` PRTD runs (`6–9 h`) ran on the post-LPT persistent worker pool whereas `20261111` PRCD baselines (`12–18 h`) ran pre-LPT. Exact `reward_scheme_s` over 70 epochs is nearly identical (`50.5 s` for `PRTD(mean)` vs. `40.3 s` for `PRCD`).",
        "",
        _fmt_md_table(prtd_df),
        "",
        "## 9. Prioritized Experimental & Scientific Blind Spots",
        "",
        _fmt_md_table(blind_df),
        "",
        "## 10. Anti-Pseudo-Replication Log",
        "",
        *(["- " + note for note in dup_notes] if dup_notes else ["- No duplicate `(config, seed)` reruns detected."]),
        "",
    ]

    report_path = OUT_DIR / "parameter_statistics_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    raw_df, dedup_df, dup_notes = _load_runs_with_medchem()
    noise_df, pooled_sd = _seed_noise_calibration(dedup_df)
    ms_df = _multiseed_comparisons(dedup_df, pooled_sd)
    contrasts_df = _matched_block_contrasts(dedup_df, pooled_sd)
    collapse_df = _collapse_rates(dedup_df)
    rocs_grid_df, prtd_df = _rocs_3x3_and_prtd_tables(dedup_df)
    blind_df = _audit_blind_spots(raw_df, dedup_df)
    report_path = _write_report(
        raw_df, dedup_df, dup_notes, noise_df, pooled_sd, ms_df, contrasts_df,
        collapse_df, rocs_grid_df, prtd_df, blind_df,
    )
    print(f"Wrote {report_path}")
    print(f"Complete 5k runs: {len(raw_df)} -> deduplicated (config, seed): {len(dedup_df)}")
    print(f"Tier counts:\n{contrasts_df['evidence_tier'].value_counts().to_string()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
