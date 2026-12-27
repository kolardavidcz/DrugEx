"""Implicit modifier-independent cache of ``reference.sdf`` + raw prior scores.

Keyed by every config axis that affects ``reference.sdf``, conformers, ROCS scores, or the
prior sample (independent of RL scheme, epsilon, modifiers, QED inclusion, or thresholds).
Always active by default; set ``DRUGEX_PRIOR_CACHE=off`` to bypass when debugging.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.rl.config import (
    CANONICALIZE_TAUTOMER,
    CONFORGE_CAND_ENERGY_WINDOW,
    CONFORGE_CAND_MIN_RMSD,
    CONFORGE_FORCE_FIELD,
    CONFORGE_REF_ENERGY_WINDOW,
    CONFORGE_REF_MAX_OUT,
    CONFORGE_REF_MIN_RMSD,
    CONFORGE_SAMPLE_ANGLE_TOL_RANGES,
    PROJECT_ROOT,
    PROTONATE,
    Config,
)
from _david.code.rl.infra.provenance import digest
from _david.code.rl.objectives import scorer_key
from _david.code.rl.scorers.rocs import combo_score
from drugex.training.scorers.properties import FAILURE_VALUES, Property
from drugex.training.scorers.sascorer import calculateScore

logger = logging.getLogger(__name__)

PRIOR_CACHE_SCHEMA_VERSION = 5
PRIOR_SCORE_COLUMNS = (
    "SMILES",
    "Canonical",
    "Valid",
    "ShapeTanimoto",
    "ColorTanimoto",
    "TanimotoCombo_raw",
    "SA_raw",
    "QED",
)
_OPTIONAL_DIAG_COLUMNS = ("ShapeTversky", "ColorTversky", "TanimotoCombo_1to1")
_OPTIONAL_STR_COLUMNS = ("BestStereoSMILES",)
# [AUDIT FLAG 2026-12-25] "oe_mills_dean" was removed from active Config COLOR_FFS (no OpenEye license);
# token "fo" is retained solely for reading legacy archive cache keys.
_COLOR_FF_TOKENS = {"default": "fd", "fdef": "ff", "oe_mills_dean": "fo"}
_DISABLE_TOKENS = frozenset({"0", "false", "off", "no"})


@dataclasses.dataclass(frozen=True)
class PriorBundle:
    """Cached ``reference.sdf`` + raw prior scores for one scoring-axis key."""

    key: str
    bundle_dir: Path
    reference_sdf: Path
    scores: pd.DataFrame
    meta: dict[str, Any]


def is_prior_cache_enabled() -> bool:
    """Whether the implicit prior cache is enabled (disable with ``DRUGEX_PRIOR_CACHE=off``)."""
    return os.environ.get("DRUGEX_PRIOR_CACHE", "").strip().lower() not in _DISABLE_TOKENS


def prior_cache_root() -> Path:
    """Resolve prior cache root (``DRUGEX_PRIOR_CACHE`` dir > ``$STORAGE_DIR`` > repo)."""
    env_val = os.environ.get("DRUGEX_PRIOR_CACHE", "").strip()
    if env_val and env_val.lower() not in _DISABLE_TOKENS:
        return Path(env_val)
    if storage_dir := os.environ.get("STORAGE_DIR"):
        return Path(storage_dir) / "_david" / "prior_cache"
    return PROJECT_ROOT / "_david" / "prior_cache"


def canonical_and_sa(
    smiles: Sequence[str], valid: Sequence[Any]
) -> tuple[list[str], list[float], list[Chem.Mol | None]]:
    """Compute canonical SMILES, raw SA scores, and parsed RDKit molecules in one pass."""
    canonical: list[str] = []
    sa_raw: list[float] = []
    mols: list[Chem.Mol | None] = []
    for smi, ok in zip(smiles, valid):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is None or int(ok) != 1:
            canonical.append(Chem.MolToSmiles(mol) if mol is not None else "")
            sa_raw.append(0.0)
            mols.append(None)
            continue
        canonical.append(Chem.MolToSmiles(mol))
        mols.append(mol)
        try:
            sa_raw.append(float(calculateScore(mol)))
        except Exception:
            sa_raw.append(float(FAILURE_VALUES["SA"]))
    return canonical, sa_raw, mols


def prior_cache_axes(cfg: Config) -> dict[str, object] | None:
    """Every config axis affecting ``reference.sdf`` or raw prior scores, or ``None`` if unhashable."""
    try:
        pkg, vocab = cfg.pretrained()
    except FileNotFoundError:
        return None
    pkg_sha, vocab_sha = digest(Path(pkg)), digest(Path(vocab))
    if not pkg_sha or not vocab_sha:
        return None
    ref_rmsd_val = 0.0 if cfg.reference_rmsd is None else round(float(cfg.reference_rmsd), 6)
    axes: dict[str, object] = {
        "schema_version": PRIOR_CACHE_SCHEMA_VERSION,
        "reference_smiles": str(cfg.reference_smiles),
        "reference_attempts": int(cfg.reference_attempts),
        "reference_conformers": int(cfg.reference_conformers),
        "reference_rmsd": ref_rmsd_val,
        "conformer_engine": str(cfg.conformer_engine),
        "reference_selection": str(cfg.resolved_reference_selection()),
        "protonate": bool(PROTONATE),
        "canonicalize_tautomer": bool(CANONICALIZE_TAUTOMER),
        "max_conformers": int(cfg.max_conformers),
        "max_isomers": int(cfg.max_isomers),
        "max_heavy_atoms": int(cfg.max_heavy_atoms),
        "max_rotatable_bonds": int(cfg.max_rotatable_bonds),
        "timeout": int(cfg.timeout),
        "color_ff": str(cfg.color_ff),
        "alignment_shape_weight": round(float(cfg.alignment_shape_weight), 6),
        "seed": int(cfg.seed),
        "n_prior": int(cfg.n_prior),
        "pretrained_pkg_sha256": pkg_sha,
        "pretrained_vocab_sha256": vocab_sha,
    }
    if cfg.conformer_engine == "CONFORGE":
        axes.update(
            {
                "conforge_force_field": CONFORGE_FORCE_FIELD,
                "conforge_sample_angle_tol_ranges": bool(CONFORGE_SAMPLE_ANGLE_TOL_RANGES),
                "conforge_ref_min_rmsd": float(CONFORGE_REF_MIN_RMSD),
                "conforge_ref_energy_window": float(CONFORGE_REF_ENERGY_WINDOW),
                "conforge_ref_max_out": int(CONFORGE_REF_MAX_OUT),
                "conforge_cand_min_rmsd": float(CONFORGE_CAND_MIN_RMSD),
                "conforge_cand_energy_window": float(CONFORGE_CAND_ENERGY_WINDOW),
            }
        )
    if cfg.equalize_stereo_confs:
        axes["equalize_stereo_confs"] = True
    if not cfg.uses_default_rocs_combo():
        axes.update(
            {
                "rocs_shape_weight": round(float(cfg.rocs_shape_weight), 6),
                "rocs_color_weight": round(float(cfg.rocs_color_weight), 6),
                "rocs_shape_alpha": round(float(cfg.rocs_shape_alpha), 6),
                "rocs_shape_beta": round(float(cfg.rocs_shape_beta), 6),
                "rocs_color_alpha": round(float(cfg.rocs_color_alpha), 6),
                "rocs_color_beta": round(float(cfg.rocs_color_beta), 6),
            }
        )
    return axes


def _key_from_axes(cfg: Config, axes: dict[str, object]) -> str:
    payload = json.dumps(axes, sort_keys=True, separators=(",", ":")).encode()
    digest_12 = hashlib.sha256(payload).hexdigest()[:12]
    if cfg.conformer_engine == "CONFORGE":
        engine_tok = "conforge"
    elif cfg.resolved_reference_selection() == "sp_mmff94s_rmsd_pred":
        engine_tok = "etkdg_sp"
    else:
        engine_tok = "etkdg"
    ff_tok = _COLOR_FF_TOKENS.get(
        cfg.color_ff, re.sub(r"[^A-Za-z0-9]+", "", str(cfg.color_ff))[:6] or "ff"
    )
    s_tok = f"s{round(float(cfg.alignment_shape_weight) * 100):02d}"
    extra = ""
    if not cfg.uses_default_rocs_combo():
        extra = (
            f"_cs{round(float(cfg.rocs_color_weight) * 10):02d}x"
            f"{round(float(cfg.rocs_shape_weight) * 10):02d}"
        )
        if cfg.rocs_shape_alpha != 1.0 or cfg.rocs_shape_beta != 1.0:
            extra += (
                f"_sa{round(float(cfg.rocs_shape_alpha) * 10):02d}"
                f"b{round(float(cfg.rocs_shape_beta) * 10):02d}"
            )
        if cfg.rocs_color_alpha != 1.0 or cfg.rocs_color_beta != 1.0:
            extra += (
                f"_ca{round(float(cfg.rocs_color_alpha) * 10):02d}"
                f"b{round(float(cfg.rocs_color_beta) * 10):02d}"
            )
    return (
        f"{engine_tok}_r{int(cfg.reference_conformers)}_c{int(cfg.max_conformers)}_"
        f"{ff_tok}_{s_tok}{extra}_n{int(cfg.n_prior)}_seed{int(cfg.seed)}_{digest_12}"
    )


def prior_cache_key(cfg: Config) -> str | None:
    """Deterministic human-readable slug + SHA-256 suffix, or ``None`` if unhashable."""
    axes = prior_cache_axes(cfg)
    return _key_from_axes(cfg, axes) if axes is not None else None


def load_prior_bundle(
    cfg: Config,
    prior_smiles: list[str] | None = None,
    *,
    cache_root: Path | None = None,
) -> PriorBundle | None:
    """Load an atomically cached prior bundle matching ``cfg``, or ``None`` on miss."""
    axes = prior_cache_axes(cfg)
    if axes is None:
        return None
    key = _key_from_axes(cfg, axes)
    bundle_dir = (cache_root or prior_cache_root()) / key
    ref_path = bundle_dir / "reference.sdf"
    tsv_path = bundle_dir / "prior_scores.tsv"
    meta_path = bundle_dir / "meta.json"
    if not (ref_path.is_file() and tsv_path.is_file()):
        return None

    df = pd.read_csv(
        tsv_path, sep="\t", dtype={"SMILES": str, "Canonical": str}, keep_default_na=False
    )
    if prior_smiles is not None and df["SMILES"].tolist() != prior_smiles:
        logger.warning(f"prior cache {key} SMILES sequence diverged from live sample; bypassing")
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return PriorBundle(key=key, bundle_dir=bundle_dir, reference_sdf=ref_path, scores=df, meta=meta)


def _project_column(
    scorer: Any, raw: np.ndarray, valid_mask: np.ndarray, *, invalid_input: float | None = None
) -> tuple[str, np.ndarray]:
    modifier = scorer.getModifier()
    values = np.where(valid_mask, raw, invalid_input) if invalid_input is not None else raw
    projected = np.asarray(modifier(values), dtype=float) if modifier is not None else raw.copy()
    return scorer_key(scorer), np.where(valid_mask, projected, 0.0)


def project_prior_scores(df: pd.DataFrame, cfg: Config, scorers: Sequence[Any]) -> pd.DataFrame:
    """Project raw cached prior metrics onto the exact DataFrame returned by ``probe.getScores``."""
    valid = df["Valid"].to_numpy(dtype=int)
    mask = valid == 1
    rocs_key, rocs_vals = _project_column(
        scorers[0], df["TanimotoCombo_raw"].to_numpy(dtype=float), mask
    )
    sa_key, sa_vals = _project_column(
        scorers[1],
        df["SA_raw"].to_numpy(dtype=float),
        mask,
        invalid_input=float(FAILURE_VALUES["SA"]),
    )
    cols: dict[str, object] = {"Valid": valid.astype(float), rocs_key: rocs_vals, sa_key: sa_vals}
    next_idx = 2
    if cfg.include_qed and len(scorers) > next_idx:
        qed_key, qed_vals = _project_column(scorers[next_idx], df["QED"].to_numpy(dtype=float), mask)
        cols[qed_key] = qed_vals
        next_idx += 1
    if cfg.uses_2d_dissimilarity() and len(scorers) > next_idx:
        dissim_scorer = scorers[next_idx]
        mols = [
            Chem.MolFromSmiles(smi) if (ok and isinstance(smi, str) and smi) else None
            for smi, ok in zip(df["SMILES"].tolist(), mask.tolist())
        ]
        raw_dissim = np.asarray(dissim_scorer(mols), dtype=float)
        cols[scorer_key(dissim_scorer)] = np.where(mask, raw_dissim, 0.0)
    cols["Desired"] = np.zeros(len(df), dtype=int)
    return pd.DataFrame(cols)


def project_prior_diagnostics(df: pd.DataFrame) -> dict[str, list[float]]:
    """Extract validity-masked ROCS diagnostic columns from cached prior scores."""
    mask = df["Valid"].to_numpy(dtype=int) == 1
    out: dict[str, list[float]] = {
        "ShapeTanimoto": np.where(mask, df["ShapeTanimoto"].to_numpy(dtype=float), 0.0).tolist(),
        "ColorTanimoto": np.where(mask, df["ColorTanimoto"].to_numpy(dtype=float), 0.0).tolist(),
    }
    for col in _OPTIONAL_DIAG_COLUMNS:
        if col in df.columns:
            out[col] = np.where(mask, df[col].to_numpy(dtype=float), 0.0).tolist()
    return out


def project_prior_stereo(df: pd.DataFrame) -> dict[str, list[str]]:
    """Extract validity-masked string stereochemistry diagnostics from cached prior scores."""
    mask = (df["Valid"].to_numpy(dtype=int) == 1).tolist()
    out: dict[str, list[str]] = {}
    for col in _OPTIONAL_STR_COLUMNS:
        if col in df.columns:
            vals = df[col].fillna("").astype(str).tolist()
            out[col] = [v if ok else "" for v, ok in zip(vals, mask, strict=True)]
    return out


def _publish_bundle(
    bundle_dir: Path,
    *,
    key: str,
    axes: dict[str, object],
    reference_sdf: Path,
    raw_df: pd.DataFrame,
    origin: str,
) -> PriorBundle:
    """Atomically publish an immutable bundle dir (no-op race if another job beat us to it)."""
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    host_tok = re.sub(r"[^A-Za-z0-9._-]+", "_", socket.gethostname()) or "host"
    tmp_dir = bundle_dir.parent / f".tmp.{key}.{host_tok}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "schema_version": PRIOR_CACHE_SCHEMA_VERSION,
        "cache_key": key,
        "axes": axes,
        "n_rows": len(raw_df),
        "n_valid": int((raw_df["Valid"] == 1).sum()),
        "origin": origin,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        shutil.copy2(reference_sdf, tmp_dir / "reference.sdf")
        extra_cols = [
            c for c in (*_OPTIONAL_DIAG_COLUMNS, *_OPTIONAL_STR_COLUMNS) if c in raw_df.columns
        ]
        raw_df = raw_df.loc[:, [*PRIOR_SCORE_COLUMNS, *extra_cols]]
        raw_df.to_csv(tmp_dir / "prior_scores.tsv", sep="\t", index=False)
        (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        try:
            tmp_dir.replace(bundle_dir)
        except OSError:
            if not (bundle_dir / "prior_scores.tsv").is_file():
                raise
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return PriorBundle(
        key=key,
        bundle_dir=bundle_dir,
        reference_sdf=bundle_dir / "reference.sdf",
        scores=raw_df,
        meta=meta,
    )


def save_prior_bundle(
    cfg: Config,
    reference_sdf: Path,
    prior_smiles: list[str],
    scores: pd.DataFrame,
    diagnostics: dict[str, list[float]],
    *,
    stereo_diagnostics: dict[str, list[str]] | None = None,
    origin: str,
    cache_root: Path | None = None,
) -> PriorBundle | None:
    """Persist raw prior scores and ``reference.sdf`` atomically for reuse by future runs."""
    axes = prior_cache_axes(cfg)
    if axes is None or not reference_sdf.is_file():
        return None
    key = _key_from_axes(cfg, axes)

    valid = scores["Valid"].to_numpy(dtype=int)
    mask = valid == 1
    zeros = [0.0] * len(prior_smiles)
    shape = np.where(mask, np.asarray(diagnostics.get("ShapeTanimoto", zeros), dtype=float), 0.0)
    color = np.where(mask, np.asarray(diagnostics.get("ColorTanimoto", zeros), dtype=float), 0.0)
    canonical, sa_raw, mols = canonical_and_sa(prior_smiles, valid)
    raw_qed = (
        scores["QED"].to_numpy(dtype=float)
        if ("QED" in scores.columns and cfg.qed_reward_one >= 1.0)
        else Property("QED").getScores(mols)
    )
    qed = [float(v) if int(ok) == 1 else 0.0 for v, ok in zip(raw_qed, valid)]

    raw_cols: dict[str, object] = {
        "SMILES": list(prior_smiles),
        "Canonical": canonical,
        "Valid": valid,
        "ShapeTanimoto": shape,
        "ColorTanimoto": color,
        "TanimotoCombo_raw": shape + color,
        "SA_raw": sa_raw,
        "QED": qed,
    }
    if not cfg.uses_default_rocs_combo():
        shape_tvr = np.where(
            mask, np.asarray(diagnostics.get("ShapeTversky", shape), dtype=float), 0.0
        )
        color_tvr = np.where(
            mask, np.asarray(diagnostics.get("ColorTversky", color), dtype=float), 0.0
        )
        raw_cols["TanimotoCombo_raw"] = np.where(
            mask,
            [
                combo_score(
                    float(s),
                    float(c),
                    shape_weight=cfg.rocs_shape_weight,
                    color_weight=cfg.rocs_color_weight,
                )
                for s, c in zip(shape_tvr, color_tvr)
            ],
            0.0,
        )
        for col in _OPTIONAL_DIAG_COLUMNS:
            if col in diagnostics:
                raw_cols[col] = np.where(mask, np.asarray(diagnostics[col], dtype=float), 0.0)
    for col in _OPTIONAL_STR_COLUMNS:
        if stereo_diagnostics and col in stereo_diagnostics and any(stereo_diagnostics[col]):
            raw_cols[col] = [
                str(v) if int(ok) == 1 else ""
                for v, ok in zip(stereo_diagnostics[col], valid, strict=True)
            ]
    raw_df = pd.DataFrame(raw_cols)
    return _publish_bundle(
        (cache_root or prior_cache_root()) / key,
        key=key,
        axes=axes,
        reference_sdf=reference_sdf,
        raw_df=raw_df,
        origin=origin,
    )
