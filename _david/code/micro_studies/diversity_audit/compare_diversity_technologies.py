"""Compare chemical-diversity measurement technologies across active and archived DrugEx runs.

Computes side-by-side metrics on the desired unique molecules of each run's stop arm
(``final_desired_ratio_at_stop.tsv``) plus a ``prior.tsv`` baseline:

1. **#Circles** (Xie et al. 2023, ICLR): greedy sphere exclusion on unfolded binary ECFP4
   (``t = 0.75`` and ``t = 0.70``, exact inverted-index sparse Tanimoto) and folded 2048-bit
   ECFP4 (``t = 0.75`` and ``t = 0.60``, exact radius dual of Taylor-Butina ``Tc >= 0.40``),
   averaged across 3 random input orderings to quantify order-dependence (mean +/- SD).
2. **Taylor-Butina** (Butina 1999, ``reordering=True``): folded ECFP4 ``Tc >= 0.40``
   (plus ``n_series`` >= 2 and ``top1_share``), unfolded ECFP4 ``Tc >= 0.30``, and
   Bemis-Murcko scaffold Butina ``Tc >= 0.40`` — reused from fresh v9 ``diversity.json``
   when present, or computed directly with ``chunk_size=256``.
3. **Scaffold & Entropy** (Fil, Sicho, & Svozil 2026; Hill 1973): ``#Murcko``, ``#CSK``,
   ``SED_MURCKO``, ``SED_CSK``, and effective scaffolds ``exp(H)``.
4. **SEDiv@1k** (Thomas et al. 2021, MolScore): fixed-sample-size (``k = 1000``) sphere
   exclusion at ``Tc = 0.35`` (5 random draws), plus fixed-``1k`` Taylor-Butina ``Tc >= 0.40``
   to decouple yield (``N_desired``) from intrinsic spread per 1,000 hits.
5. **IntDiv1** (Polykovskiy et al. 2020, MOSES): negative control showing saturation even
   when mode diversity shifts substantially.

Usage::

    $PY -m _david.code.micro_studies.diversity_audit.compare_diversity_technologies
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import entropy as shannon_entropy
from scipy.stats import spearmanr

from _david.code.analysis._helpers import read_table
from _david.code.analysis.diversity import DIVERSITY_VERSION, ArmUniques, _csk_from_murcko
from _david.code.analysis.metrics import (
    BUTINA_SCAFFOLD_SIM,
    BUTINA_SIM_DEFAULT,
    BUTINA_UNFOLDED_SIM,
    butina_clusters_sparse_keys,
    butina_summary,
    scaffold_butina_clusters,
    sparse_morgan_keys,
)
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.provenance import atomic_write_text

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "diversity_audit"
OUTPUT_TSV = OUTPUT_DIR / "diversity_technologies_comparison.tsv"

_UNFOLDED_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)

# Representative matched archived runs (all PRCD +QED K=4 C=20 fdef e=0.10) across legacy eras.
ARCHIVED_TARGETS: list[tuple[str, Path]] = [
    (
        "wave1_greedy",
        PROJECT_ROOT / "_david" / "output" / "archive" / "wave1_greedy_ref" / "20261219_0225_etk_e10_r4c20_s42",
    ),
    (
        "etkdg_mmff_ref",
        PROJECT_ROOT
        / "_david"
        / "output"
        / "archive"
        / "ETKDG_mmff_ref"
        / "QED"
        / "PRCD"
        / "K4_raw"
        / "C20"
        / "fdef"
        / "e10"
        / "20261111_0444_p_m0e10r4c20q1",
    ),
    (
        "mmff94s",
        PROJECT_ROOT
        / "_david"
        / "output"
        / "archive"
        / "MMFF94s"
        / "QED"
        / "PRCD"
        / "K4_opt"
        / "C20"
        / "fdef"
        / "e10"
        / "20261111_0443_p_m1e10r4c20q1",
    ),
]


def _circles_folded_single_order(fps: list[Any], dist_threshold: float, order: np.ndarray) -> int:
    """Greedy sphere exclusion (#Circles, Xie et al. 2023) on folded RDKit BitVects."""
    sim_cutoff = 1.0 - dist_threshold
    centers: list[Any] = []
    for idx in order:
        fp = fps[int(idx)]
        if not centers:
            centers.append(fp)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, centers)
        if max(sims) < sim_cutoff:
            centers.append(fp)
    return len(centers)


def _circles_sparse_single_order(key_sets: list[set[int]], dist_threshold: float, order: np.ndarray) -> int:
    """Exact inverted-index greedy sphere exclusion (#Circles) on unfolded binary Morgan key sets.

    Mathematically identical to RDKit ``GetSparseFingerprint`` binary Tanimoto similarity
    ``|A & B| / (|A| + |B| - |A & B|) < 1 - dist_threshold``.
    """
    sim_cutoff = 1.0 - dist_threshold
    postings: dict[int, list[int]] = defaultdict(list)
    center_lens: list[int] = []

    for idx in order:
        keys = key_sets[int(idx)]
        n_a = len(keys)
        if not center_lens:
            cid = 0
            center_lens.append(n_a)
            for b in keys:
                postings[b].append(cid)
            continue

        if n_a == 0:
            # Empty key set has Tc=0 to non-empty centers, Tc=1 to empty center.
            if 0 not in center_lens:
                center_lens.append(0)
            continue

        overlaps: dict[int, int] = {}
        for b in keys:
            plist = postings.get(b)
            if plist is not None:
                for c in plist:
                    overlaps[c] = overlaps.get(c, 0) + 1

        covered = False
        for c, inter in overlaps.items():
            denom = n_a + center_lens[c] - inter
            if denom > 0 and (inter / denom) >= sim_cutoff:
                covered = True
                break
        if not covered:
            cid = len(center_lens)
            center_lens.append(n_a)
            for b in keys:
                postings[b].append(cid)

    return len(center_lens)


def _verify_sparse_circles_parity(mols: list[Any], *, n_check: int = 200) -> None:
    """Assert bit-exact parity between inverted-index sparse #Circles and RDKit SparseBitVect."""
    sample = mols[: min(n_check, len(mols))]
    key_sets = [sparse_morgan_keys(m) for m in sample]
    rd_fps = [_UNFOLDED_MORGAN_GEN.GetSparseFingerprint(m) for m in sample]
    order = np.arange(len(sample), dtype=int)
    for dist_t in (0.75, 0.70):
        sim_cutoff = 1.0 - dist_t
        centers_rd: list[Any] = []
        for idx in order:
            fp = rd_fps[int(idx)]
            if not centers_rd or max(DataStructs.TanimotoSimilarity(fp, c) for c in centers_rd) < sim_cutoff:
                centers_rd.append(fp)
        inv_count = _circles_sparse_single_order(key_sets, dist_t, order)
        if inv_count != len(centers_rd):
            raise AssertionError(
                f"Inverted-index sparse #Circles mismatch at t={dist_t}: inv={inv_count} vs rdkit={len(centers_rd)}"
            )
    logger.info(f"Verified exact parity of inverted-index sparse #Circles vs RDKit GetSparseFingerprint on {len(sample)} mols.")


def _circles_multi_seed_folded(
    fps: list[Any],
    dist_threshold: float,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> tuple[float, float]:
    n = len(fps)
    if n == 0:
        return 0.0, 0.0
    counts = [
        _circles_folded_single_order(fps, dist_threshold, np.random.default_rng(seed).permutation(n))
        for seed in seeds
    ]
    arr = np.asarray(counts, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(counts) > 1 else 0.0


def _circles_multi_seed_sparse(
    key_sets: list[set[int]],
    dist_threshold: float,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> tuple[float, float]:
    n = len(key_sets)
    if n == 0:
        return 0.0, 0.0
    counts = [
        _circles_sparse_single_order(key_sets, dist_threshold, np.random.default_rng(seed).permutation(n))
        for seed in seeds
    ]
    arr = np.asarray(counts, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(counts) > 1 else 0.0


def _sediv_at_k(
    fps: list[Any],
    *,
    k: int = 1000,
    sim_cutoff: float = 0.35,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> tuple[float, float]:
    """MolScore ``SEDiv@k`` (Thomas et al. 2021): sphere exclusion fraction on random k-draws."""
    n = len(fps)
    if n == 0:
        return 0.0, 0.0
    sample_n = min(k, n)
    dist_threshold = 1.0 - sim_cutoff
    vals: list[float] = []
    for seed in seeds:
        rng = np.random.default_rng(100 + seed)
        chosen = rng.choice(n, size=sample_n, replace=False)
        n_spheres = _circles_folded_single_order(fps, dist_threshold, chosen)
        vals.append(n_spheres / sample_n)
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(vals) > 1 else 0.0


def _butina_at_k(
    fps: list[Any],
    *,
    k: int = 1000,
    sim_threshold: float = BUTINA_SIM_DEFAULT,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> float:
    """Fixed-sample-size Taylor-Butina cluster count on random ``k``-molecule draws."""
    n = len(fps)
    if n == 0:
        return 0.0
    sample_n = min(k, n)
    vals: list[int] = []
    for seed in seeds:
        rng = np.random.default_rng(200 + seed)
        chosen = rng.choice(n, size=sample_n, replace=False)
        sub_fps = [fps[int(i)] for i in chosen]
        vals.append(int(butina_summary(sub_fps, sim_threshold=sim_threshold)["n_clusters"]))
    return float(np.mean(vals))


def _intdiv1(fps: list[Any], *, max_n: int = 1000, seed: int = 42) -> float:
    """MOSES ``IntDiv1`` (Polykovskiy et al. 2020) on up to ``max_n`` sampled fingerprints."""
    n = len(fps)
    if n < 2:
        return 0.0
    if n > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
        sub = [fps[int(i)] for i in idx]
    else:
        sub = fps
    m = len(sub)
    sim_sum = float(m)
    for i in range(m - 1):
        sim_sum += 2.0 * float(sum(DataStructs.BulkTanimotoSimilarity(sub[i], sub[i + 1 :])))
    return 1.0 - (sim_sum / (m * m))


def _load_v9_arm_cache(run_dir: Path, arm_key: str) -> dict[str, Any] | None:
    """Return cached v9 ``diversity.json`` arm dict if available."""
    cache = run_dir / "cache_stats" / "diversity.json"
    if not cache.is_file():
        return None
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("version") != DIVERSITY_VERSION:
        return None
    arm = (data.get("arms") or {}).get(arm_key)
    return arm if isinstance(arm, dict) else None


def _evaluate_arm(
    *,
    run_id: str,
    era: str,
    arm_label: str,
    tsv_path: Path,
    run_dir: Path | None = None,
    cache_arm_key: str | None = None,
    use_all_valid: bool = False,
    verify_parity: bool = False,
) -> dict[str, Any]:
    """Compute all diversity technologies on one arm TSV (desired subset by default)."""
    t0 = time.perf_counter()
    frame = read_table(tsv_path)
    n_total = len(frame)
    valid_mask = pd.to_numeric(frame.get("Valid"), errors="coerce").fillna(0) == 1
    n_valid = int(valid_mask.sum())
    uniques = ArmUniques(frame)
    n_unique = len(uniques)

    if use_all_valid:
        sel_idx = [i for i, mol in enumerate(uniques.mols) if mol is not None]
    else:
        sel_idx = [
            i
            for i, (mol, des) in enumerate(zip(uniques.mols, uniques.desired, strict=True))
            if mol is not None and des == 1
        ]

    mols = [uniques.mols[i] for i in sel_idx if uniques.mols[i] is not None]
    fps_folded = [uniques.fingerprints[i] for i in sel_idx if uniques.mols[i] is not None]
    sparse_keys = [sparse_morgan_keys(m) for m in mols]

    if verify_parity and mols:
        _verify_sparse_circles_parity(mols, n_check=200)

    rocs_vals = [uniques.rocs[i] for i in sel_idx if math.isfinite(uniques.rocs[i])]
    rocs_med = float(np.median(rocs_vals)) if rocs_vals else math.nan

    # 1. #Circles (Xie et al. 2023) — 3 seeds each
    c_unf_75_m, c_unf_75_sd = _circles_multi_seed_sparse(sparse_keys, 0.75)
    c_unf_70_m, c_unf_70_sd = _circles_multi_seed_sparse(sparse_keys, 0.70)
    c_fld_75_m, c_fld_75_sd = _circles_multi_seed_folded(fps_folded, 0.75)
    c_fld_60_m, c_fld_60_sd = _circles_multi_seed_folded(fps_folded, 0.60)

    # 2 & 3. Taylor-Butina + Fil et al. (2026) Scaffold SED + Hill-1 exp(H)
    cached = _load_v9_arm_cache(run_dir, cache_arm_key) if (run_dir and cache_arm_key) else None
    n_eval = len(mols)

    # Compute per-subset effective scaffolds directly on evaluated subset (for exact desired exp(H))
    scaf_list: list[str] = []
    scaf_counts: Counter[str] = Counter()
    for m in mols:
        try:
            bm = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ""
        except Exception:
            bm = ""
        scaf_list.append(bm)
        if bm:
            scaf_counts[bm] += 1
    eff_scaffolds = (
        float(math.exp(float(shannon_entropy(np.asarray(list(scaf_counts.values()), dtype=float)))))
        if scaf_counts
        else 0.0
    )

    if cached is not None and not use_all_valid:
        b_fold_n = int(cached["butina_desired"])
        b_fold_series = int(cached["butina_series_desired"])
        b_fold_top1 = float(cached["butina_top1_share_desired"])
        b_unf_n = int(cached["butina_unfolded_desired"])
        b_scaf_n = int(cached["scaffold_butina_desired"])
        n_murcko = int(cached["scaffolds_desired"])
        n_csk = int(cached["csk_desired"])
        sed_murcko = float(cached["sed_murcko_desired"])
        sed_csk = float(cached["sed_csk_desired"])
    elif cached is not None and use_all_valid:
        b_fold_n = int(cached["butina_all"])
        b_fold_series = int(cached["butina_series_all"])
        b_fold_top1 = float(cached["butina_top1_share_all"])
        b_unf_n = int(cached["butina_unfolded_all"])
        b_scaf_n = int(cached["scaffold_butina_all"])
        n_murcko = int(cached["scaffolds"])
        n_csk = int(cached["csk_all"])
        sed_murcko = float(cached["sed_murcko"])
        sed_csk = float(cached["sed_csk"])
    else:
        b_fold = butina_summary(fps_folded, sim_threshold=BUTINA_SIM_DEFAULT)
        b_unf = butina_clusters_sparse_keys(sparse_keys, sim_threshold=BUTINA_UNFOLDED_SIM, chunk_size=256)
        b_scaf = scaffold_butina_clusters(scaffolds=scaf_list, sim_threshold=BUTINA_SCAFFOLD_SIM)
        csk_cache: dict[str, str] = {}
        uniq_murcko = {s for s in scaf_list if s}
        uniq_csk = {c for s in uniq_murcko if (c := _csk_from_murcko(s, csk_cache))}
        b_fold_n = int(b_fold["n_clusters"])
        b_fold_series = int(b_fold["n_series"])
        b_fold_top1 = float(b_fold["top1_share"])
        b_unf_n = int(b_unf["n_clusters"])
        b_scaf_n = int(b_scaf["n_clusters"])
        n_murcko = len(uniq_murcko)
        n_csk = len(uniq_csk)
        sed_murcko = n_murcko / n_eval if n_eval else 0.0
        sed_csk = n_csk / n_eval if n_eval else 0.0

    # 4. Fixed-1k normalized metrics (SEDiv@1k + Butina@1k)
    sediv_m, sediv_sd = _sediv_at_k(fps_folded, k=1000, sim_cutoff=0.35)
    butina_1k = _butina_at_k(fps_folded, k=1000, sim_threshold=BUTINA_SIM_DEFAULT)

    # 5. Negative control: IntDiv1
    intdiv1 = _intdiv1(fps_folded, max_n=1000)

    elapsed = time.perf_counter() - t0
    print(
        f"[{era:14s}] {run_id:34s} (N={n_eval:4d}): "
        f"#Circ_u75={c_unf_75_m:5.1f}±{c_unf_75_sd:3.1f} | "
        f"#Circ_f60={c_fld_60_m:5.1f} | "
        f"#But40={b_fold_n:4d} | "
        f"SED_CSK={sed_csk:.3f} | SEDiv@1k={sediv_m:.3f} | IntDiv1={intdiv1:.4f} ({elapsed:.1f}s)",
        flush=True,
    )

    return {
        "run_id": run_id,
        "era": era,
        "arm": arm_label,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_unique": n_unique,
        "n_eval": n_eval,
        "desired_ratio_unique": round(n_eval / max(n_total, 1), 4),
        "rocs_median": round(rocs_med, 4) if math.isfinite(rocs_med) else math.nan,
        "circles_unf_075_mean": round(c_unf_75_m, 1),
        "circles_unf_075_sd": round(c_unf_75_sd, 1),
        "circles_unf_070_mean": round(c_unf_70_m, 1),
        "circles_unf_070_sd": round(c_unf_70_sd, 1),
        "circles_fld_075_mean": round(c_fld_75_m, 1),
        "circles_fld_075_sd": round(c_fld_75_sd, 1),
        "circles_fld_060_mean": round(c_fld_60_m, 1),
        "circles_fld_060_sd": round(c_fld_60_sd, 1),
        "butina_fld_040": b_fold_n,
        "butina_series_040": b_fold_series,
        "butina_top1_share": round(b_fold_top1, 4),
        "butina_unf_030": b_unf_n,
        "scaffold_butina_040": b_scaf_n,
        "murcko_unique": n_murcko,
        "csk_unique": n_csk,
        "sed_murcko": round(sed_murcko, 4),
        "sed_csk": round(sed_csk, 4),
        "eff_scaffolds": round(eff_scaffolds, 1),
        "sediv_1k_mean": round(sediv_m, 4),
        "sediv_1k_sd": round(sediv_sd, 4),
        "butina_1k_040": round(butina_1k, 1),
        "intdiv1": round(intdiv1, 4),
        "ratio_butina40_to_circ_unf75": round(b_fold_n / max(c_unf_75_m, 1e-9), 3),
        "ratio_butina40_to_circ_fld60": round(b_fold_n / max(c_fld_60_m, 1e-9), 3),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    rows: list[dict[str, Any]] = []

    new_runs_dir = PROJECT_ROOT / "_david" / "output" / "new_runs"
    active_runs = sorted(
        p for p in new_runs_dir.iterdir() if p.is_dir() and (p / "final_desired_ratio_at_stop.tsv").is_file()
    )

    for idx, run_dir in enumerate(active_runs):
        rows.append(
            _evaluate_arm(
                run_id=run_dir.name,
                era="active_butina",
                arm_label="stop_desired",
                tsv_path=run_dir / "final_desired_ratio_at_stop.tsv",
                run_dir=run_dir,
                cache_arm_key="stop",
                verify_parity=(idx == 0),
            )
        )

    prior_run = new_runs_dir / "20261220_2309_ns5k_e10"
    if (prior_run / "prior.tsv").is_file():
        rows.append(
            _evaluate_arm(
                run_id="PRIOR_ns5k_e10_all",
                era="prior_baseline",
                arm_label="prior_all_valid",
                tsv_path=prior_run / "prior.tsv",
                run_dir=prior_run,
                cache_arm_key="prior",
                use_all_valid=True,
            )
        )
        rows.append(
            _evaluate_arm(
                run_id="PRIOR_ns5k_e10_des",
                era="prior_baseline",
                arm_label="prior_desired",
                tsv_path=prior_run / "prior.tsv",
                run_dir=prior_run,
                cache_arm_key="prior",
                use_all_valid=False,
            )
        )

    for era, run_dir in ARCHIVED_TARGETS:
        stop_tsv = run_dir / "final_desired_ratio_at_stop.tsv"
        if stop_tsv.is_file():
            rows.append(
                _evaluate_arm(
                    run_id=run_dir.name,
                    era=era,
                    arm_label="stop_desired",
                    tsv_path=stop_tsv,
                    run_dir=run_dir,
                    cache_arm_key="stop",
                )
            )

    df = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUTPUT_TSV, df.to_csv(sep="\t", index=False))
    print(f"\nWrote {OUTPUT_TSV} ({len(df)} rows)\n", flush=True)

    cols_preview = [
        "run_id",
        "era",
        "n_eval",
        "circles_unf_075_mean",
        "circles_unf_070_mean",
        "circles_fld_060_mean",
        "butina_fld_040",
        "butina_unf_030",
        "scaffold_butina_040",
        "sed_csk",
        "eff_scaffolds",
        "sediv_1k_mean",
        "butina_1k_040",
        "intdiv1",
    ]
    print(df[cols_preview].to_string(index=False), flush=True)

    act = df[df["era"] == "active_butina"].copy()
    metric_cols = [
        "circles_unf_075_mean",
        "circles_unf_070_mean",
        "circles_fld_075_mean",
        "circles_fld_060_mean",
        "butina_fld_040",
        "butina_unf_030",
        "scaffold_butina_040",
        "csk_unique",
        "sed_csk",
        "eff_scaffolds",
        "sediv_1k_mean",
        "butina_1k_040",
        "intdiv1",
    ]
    print("\n=== Pairwise Spearman rho across 9 active_butina runs ===", flush=True)
    corr = pd.DataFrame(index=metric_cols, columns=metric_cols, dtype=float)
    for c1 in metric_cols:
        for c2 in metric_cols:
            rho, _ = spearmanr(act[c1], act[c2])
            corr.loc[c1, c2] = round(float(rho), 3)
    print(corr.to_string(), flush=True)

    print("\n=== Ratio statistics across 9 active_butina runs ===", flush=True)
    r1 = act["ratio_butina40_to_circ_unf75"]
    r2 = act["ratio_butina40_to_circ_fld60"]
    print(f"Butina@0.40 / #Circles_unf@0.75: median={r1.median():.3f}, range=[{r1.min():.3f}, {r1.max():.3f}]", flush=True)
    print(f"Butina@0.40 / #Circles_fld@0.60: median={r2.median():.3f}, range=[{r2.min():.3f}, {r2.max():.3f}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
