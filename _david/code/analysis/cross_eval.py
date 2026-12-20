"""Common physical 3D cross-model evaluator: ``python -m _david.code.analysis.cross_eval``.

Re-scores top distinct lead molecules across runs on a single shared 3D ruler:
pure ``ETKDGv3`` conformers (``C=20``) aligned against the Taylor-Butina (``RMSD_pred``) ``K=4``
EGCG reference bank with ``fdef`` pharmacophore features and standard ``1:1``
``TanimotoCombo`` (``shape_weight=1, color_weight=1, alpha=beta=1``).

Comparing native training ROCS against this common physical ruler exposes scoring-function
inflation (e.g., unminimized conformer geometry or asymmetric Tversky/colour-weighted
scores) on an apples-to-apples scale without re-running full 5,000-molecule arms.

Results are deduplicated by canonical SMILES and cached incrementally in
``cross_eval_3d_mols.tsv`` so local representative sweeps and overnight MetaCentrum
full-archive sweeps resume seamlessly.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.rl.config import PROJECT_ROOT, Config
from _david.code.rl.infra.parallel import read_sdf
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import ETKDGConformerGenerator, build_reference
from _david.code.rl.scorers.rocs import ComboROCSScorer

logger = logging.getLogger(__name__)

RULER_SPEC = "ETKDGv3_Butina_K4_C20_fdef_TanimotoCombo_1to1"
DEFAULT_SCAN_PATH = PROJECT_ROOT / "_david" / "results" / "run_audit" / "collapse_scan.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "_david" / "results" / "run_audit"
DEFAULT_REF_SDF = (
    PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "common_3d_ruler_egcg_butina_k4_etkdg.sdf"
)
FLUSH_CHUNK = 48

MOL_COLUMNS = [
    "canonical_smiles",
    "common_rocs",
    "common_shape",
    "common_color",
    "ruler_spec",
]
RUN_COLUMNS = [
    "run",
    "n_leads",
    "n_scored",
    "common_rocs_mean",
    "common_rocs_median",
    "common_rocs_max",
    "common_shape_med",
    "common_color_med",
    "native_rocs_mean",
    "rocs_inflation_gap",
    "ruler_spec",
]


def _canonicalize(smiles: str) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else smiles


def _config_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Normalized experimental-setting tuple used by ``--representative`` deduplication."""
    ax = record.get("axes") or {}
    scheme = str(ax.get("scheme") or "?")
    return (
        scheme,
        str(ax.get("prtd_distance_metric") or "min") if scheme == "PRTD" else None,
        round(float(ax["epsilon"]), 4) if ax.get("epsilon") is not None else None,
        bool(ax.get("minimize")),
        int(ax.get("reference_conformers") or 1),
        int(ax.get("max_conformers") or 10),
        bool(ax.get("include_qed")),
        str(ax.get("color_ff") or "default"),
        round(float(ax.get("rocs_shape_weight") or 1.0), 3),
        round(float(ax.get("rocs_color_weight") or 1.0), 3),
        round(float(ax.get("rocs_color_alpha") or 1.0), 3),
        round(float(ax.get("rocs_color_beta") or 1.0), 3),
        round(float(ax.get("beta") or 0.0), 3),
        str(ax.get("dissim_fp") or "none"),
    )


def _run_leads(record: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
    """Return up to ``top_k`` leads for ``record`` (Gate-0 clean leads preferred over raw)."""
    leads = record.get("best_clean") or record.get("best_desired") or []
    return list(leads[: max(1, top_k)])


def _run_priority(record: dict[str, Any]) -> tuple[float, float, float, str]:
    mc = record.get("medchem") or {}
    stop = (record.get("arms") or {}).get("stop") or {}
    return (
        float(mc.get("clean_true_hop_butina") or 0),
        float(mc.get("true_hop_rocs_max") or 0.0),
        float(stop.get("desired_ratio") or 0.0),
        str(record.get("run") or ""),
    )


def select_runs(
    runs: list[dict[str, Any]],
    *,
    family: str = "qed",
    verdicts: tuple[str, ...] = ("clean", "concentrated"),
    representative: bool = False,
    max_runs: int = 0,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Filter campaign runs for cross-model 3D evaluation."""
    verdict_set = {v.strip() for v in verdicts if v.strip()}
    eligible: list[dict[str, Any]] = []
    for rec in runs:
        if verdict_set and rec.get("verdict") not in verdict_set:
            continue
        inc_qed = bool((rec.get("axes") or {}).get("include_qed"))
        if family == "qed" and not inc_qed:
            continue
        if family == "rocs" and inc_qed:
            continue
        if not _run_leads(rec, top_k):
            continue
        eligible.append(rec)

    if representative:
        best_by_cfg: dict[tuple[Any, ...], dict[str, Any]] = {}
        for rec in eligible:
            key = _config_key(rec)
            prev = best_by_cfg.get(key)
            if prev is None or _run_priority(rec) > _run_priority(prev):
                best_by_cfg[key] = rec
        chosen = list(best_by_cfg.values())
    else:
        chosen = eligible

    chosen.sort(key=_run_priority, reverse=True)
    if max_runs > 0:
        chosen = chosen[:max_runs]
    return chosen


def load_mol_cache(path: Path) -> dict[str, tuple[float, float, float]]:
    """Load existing ``cross_eval_3d_mols.tsv`` entries matching :data:`RULER_SPEC`."""
    if not path.is_file():
        return {}
    try:
        df = pd.read_csv(path, sep="\t")
    except Exception:
        return {}
    if not {"canonical_smiles", "common_rocs", "common_shape", "common_color"}.issubset(df.columns):
        return {}
    if "ruler_spec" in df.columns:
        df = df[df["ruler_spec"].astype(str) == RULER_SPEC]
    cache: dict[str, tuple[float, float, float]] = {}
    for row in df.itertuples(index=False):
        smi = str(getattr(row, "canonical_smiles", "") or "")
        if not smi:
            continue
        try:
            combo = float(row.common_rocs)
            shape = float(row.common_shape)
            color = float(row.common_color)
        except (TypeError, ValueError):
            continue
        if math.isfinite(combo) and math.isfinite(shape) and math.isfinite(color):
            cache[smi] = (combo, shape, color)
    return cache


def _write_mol_cache(path: Path, cache: dict[str, tuple[float, float, float]]) -> None:
    rows = [
        {
            "canonical_smiles": smi,
            "common_rocs": round(vals[0], 4),
            "common_shape": round(vals[1], 4),
            "common_color": round(vals[2], 4),
            "ruler_spec": RULER_SPEC,
        }
        for smi, vals in sorted(cache.items())
    ]
    df = pd.DataFrame(rows, columns=MOL_COLUMNS)
    atomic_write_text(path, df.to_csv(sep="\t", index=False))


def _load_or_build_reference(cfg: Config, ref_sdf: Path) -> list[Chem.Mol]:
    if ref_sdf.is_file():
        with contextlib.suppress(Exception):
            refs = read_sdf(ref_sdf)
            if len(refs) >= cfg.reference_conformers:
                return refs[: cfg.reference_conformers]
    ref_sdf.parent.mkdir(parents=True, exist_ok=True)
    return build_reference(cfg, ref_sdf)


def make_physical_scorer(
    *,
    workers: int = 4,
    ref_sdf: Path = DEFAULT_REF_SDF,
) -> tuple[Callable[[list[str]], dict[str, tuple[float, float, float]]], Callable[[], None]]:
    """Build a reusable physical 3D scorer and its cleanup callback."""
    cfg = Config(
        reference_conformers=4,
        max_conformers=20,
        color_ff="fdef",
        rocs_shape_weight=1.0,
        rocs_color_weight=1.0,
        rocs_shape_alpha=1.0,
        rocs_shape_beta=1.0,
        rocs_color_alpha=1.0,
        rocs_color_beta=1.0,
        n_jobs=max(1, int(workers)),
    )
    refs = _load_or_build_reference(cfg, ref_sdf)
    scorer = ComboROCSScorer(
        conformer_generator=ETKDGConformerGenerator(cfg),
        references=refs,
        score_type="TanimotoCombo",
        color_ff="fdef",
        n_jobs=cfg.n_jobs,
        show_progress=False,
    )

    def _score_batch(smiles_batch: list[str]) -> dict[str, tuple[float, float, float]]:
        if not smiles_batch:
            return {}
        raw = scorer.getScores(smiles_batch)
        comps = scorer.component_frame(smiles_batch)
        shapes = comps["ShapeTanimoto"]
        colors = comps["ColorTanimoto"]
        out: dict[str, tuple[float, float, float]] = {}
        for idx, smi in enumerate(smiles_batch):
            combo = float(raw[idx, 0]) if raw.size else 0.0
            sh = float(shapes[idx]) if idx < len(shapes) else 0.0
            co = float(colors[idx]) if idx < len(colors) else 0.0
            out[smi] = (combo, sh, co)
        return out

    return _score_batch, scorer.close


def evaluate_cross_3d(
    scan_path: Path = DEFAULT_SCAN_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    top_k: int = 10,
    family: str = "qed",
    verdicts: tuple[str, ...] = ("clean", "concentrated"),
    representative: bool = False,
    max_runs: int = 0,
    workers: int = 4,
    score_smiles_fn: Callable[[list[str]], dict[str, tuple[float, float, float]]] | None = None,
) -> tuple[Path, Path]:
    """Score selected runs' top leads on the common physical 3D ruler and write TSVs."""
    payload = json.loads(scan_path.read_text(encoding="utf-8"))
    all_runs: list[dict[str, Any]] = payload.get("runs") or []
    chosen = select_runs(
        all_runs,
        family=family,
        verdicts=verdicts,
        representative=representative,
        max_runs=max_runs,
        top_k=top_k,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    mols_path = out_dir / "cross_eval_3d_mols.tsv"
    runs_path = out_dir / "cross_eval_3d.tsv"
    cache = load_mol_cache(mols_path)

    run_lead_map: dict[str, list[tuple[str, float]]] = {}
    unique_smiles: list[str] = []
    seen_smiles: set[str] = set()
    for rec in chosen:
        pairs: list[tuple[str, float]] = []
        for card in _run_leads(rec, top_k):
            can = _canonicalize(str(card.get("smiles") or ""))
            rocs_val = card.get("rocs")
            if not can or rocs_val is None:
                continue
            pairs.append((can, float(rocs_val)))
            if can not in seen_smiles:
                seen_smiles.add(can)
                unique_smiles.append(can)
        if pairs:
            run_lead_map[rec["run"]] = pairs

    missing = [smi for smi in unique_smiles if smi not in cache]
    logger.info(
        "cross_eval: %d runs selected, %d unique leads (%d cached, %d to score)",
        len(run_lead_map),
        len(unique_smiles),
        len(unique_smiles) - len(missing),
        len(missing),
    )

    if missing:
        close_fn: Callable[[], None] | None = None
        if score_smiles_fn is None:
            scorer_fn, close_fn = make_physical_scorer(workers=workers)
        else:
            scorer_fn = score_smiles_fn
        t0 = time.perf_counter()
        try:
            for start in range(0, len(missing), FLUSH_CHUNK):
                batch = missing[start : start + FLUSH_CHUNK]
                scored = scorer_fn(batch)
                for smi, vals in scored.items():
                    cache[_canonicalize(smi)] = (float(vals[0]), float(vals[1]), float(vals[2]))
                _write_mol_cache(mols_path, cache)
                done = min(start + len(batch), len(missing))
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                logger.info(
                    "cross_eval: scored %d/%d leads (%.2f mol/s, %.1fs elapsed)",
                    done,
                    len(missing),
                    rate,
                    elapsed,
                )
        finally:
            if close_fn is not None:
                close_fn()
    else:
        _write_mol_cache(mols_path, cache)

    # Preserve previously evaluated runs not in this slice so sweeps are additive
    existing_rows: dict[str, dict[str, Any]] = {}
    if runs_path.is_file():
        with contextlib.suppress(Exception):
            prev_df = pd.read_csv(runs_path, sep="\t")
            if "run" in prev_df.columns:
                if "ruler_spec" in prev_df.columns:
                    prev_df = prev_df[prev_df["ruler_spec"].astype(str) == RULER_SPEC]
                for row in prev_df.to_dict(orient="records"):
                    existing_rows[str(row["run"])] = row

    for run_name, pairs in run_lead_map.items():
        combos: list[float] = []
        shapes: list[float] = []
        colors: list[float] = []
        natives: list[float] = []
        for can, native_rocs in pairs:
            hit = cache.get(can)
            if hit is None:
                continue
            combos.append(hit[0])
            shapes.append(hit[1])
            colors.append(hit[2])
            natives.append(native_rocs)
        if not combos:
            continue
        common_mean = float(np.mean(combos))
        native_mean = float(np.mean(natives))
        existing_rows[run_name] = {
            "run": run_name,
            "n_leads": len(pairs),
            "n_scored": len(combos),
            "common_rocs_mean": round(common_mean, 4),
            "common_rocs_median": round(float(np.median(combos)), 4),
            "common_rocs_max": round(float(np.max(combos)), 4),
            "common_shape_med": round(float(np.median(shapes)), 4),
            "common_color_med": round(float(np.median(colors)), 4),
            "native_rocs_mean": round(native_mean, 4),
            "rocs_inflation_gap": round(native_mean - common_mean, 4),
            "ruler_spec": RULER_SPEC,
        }

    ordered_rows = sorted(
        existing_rows.values(),
        key=lambda r: (-(r.get("common_rocs_mean") or 0.0), str(r.get("run") or "")),
    )
    out_df = pd.DataFrame(ordered_rows, columns=RUN_COLUMNS)
    atomic_write_text(runs_path, out_df.to_csv(sep="\t", index=False))
    logger.info("wrote %s (%d runs) and %s (%d molecules)", runs_path, len(out_df), mols_path, len(cache))
    return runs_path, mols_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scan", type=Path, default=DEFAULT_SCAN_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--family", choices=("qed", "rocs", "all"), default="qed")
    parser.add_argument(
        "--verdicts",
        default="clean,concentrated",
        help="comma-separated verdicts to include (empty = all)",
    )
    parser.add_argument(
        "--representative",
        action="store_true",
        help="score the top run per distinct configuration tuple",
    )
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    verdicts = tuple(v.strip() for v in args.verdicts.split(",") if v.strip())
    runs_path, mols_path = evaluate_cross_3d(
        scan_path=args.scan,
        out_dir=args.out_dir,
        top_k=args.top_k,
        family=args.family,
        verdicts=verdicts,
        representative=args.representative,
        max_runs=args.max_runs,
        workers=args.workers,
    )
    print(f"cross-eval runs: {runs_path}")
    print(f"cross-eval mols: {mols_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
