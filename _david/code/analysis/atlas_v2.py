"""Render the collapse-aware experiment tree atlas: ``python -m _david.code.analysis.atlas_v2``.

Reads the scanner's ``collapse_scan.json`` (running the scanner first when it is missing or
``--rescan`` is given) and renders ``collapse_tree_atlas.html`` by stitching the modular
assets under ``atlas_v2_assets/`` (``layout.html``, ``styles.css``, and ``01_*.js``–``07_*.js``)
into a single self-contained offline HTML document: every run a leaf, every configuration axis a
reorderable floor, and each edge coloured by the collapsed fraction of the branch it carries.

Every judgement the tree encodes — verdict pills, the (desired, unique) frontier stars, the
per-family medals — reads the **stop arm** (``final_desired_ratio_at_stop.tsv``), the live
final policy, never the gmean checkpoint's arm. The gmean numbers are evidence in a run's
modal, not a basis for ranking.

    python -m _david.code.analysis.atlas_v2 [--scan FILE.json] [--out FILE.html] [--rescan]
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from _david.code.analysis._helpers import iter_run_dirs
from _david.code.analysis.collapse import _depict
from _david.code.analysis.collapse import build as scan_build
from _david.code.analysis.cross_eval import RULER_SPEC as CURRENT_RULER_SPEC
from _david.code.analysis.diversity import load_profile
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.provenance import atomic_write_text

logger = logging.getLogger(__name__)

OUTPUT_ROOT = PROJECT_ROOT / "_david" / "output"
ASSETS_DIR = Path(__file__).with_name("atlas_v2_assets")


def _load_template() -> str:
    """Assemble ``layout.html``, ``styles.css``, and ordered ``*.js`` partials into one offline template."""
    layout = (ASSETS_DIR / "layout.html").read_text(encoding="utf-8")
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    js = "".join(path.read_text(encoding="utf-8") for path in sorted(ASSETS_DIR.glob("*.js")))
    return layout.replace("/*__CSS__*/\n", css, 1).replace("/*__JS__*/\n", js, 1)

#: The tree's floors, configured in default hierarchy.
LAYERS: tuple[dict[str, str], ...] = (
    {"id": "n_samples", "label": "samples / epoch"},
    {"id": "reward", "label": "reward scheme"},
    {"id": "budget", "label": "conformer budget"},
    {"id": "geometry", "label": "geometry (refs · engine)"},
    {"id": "epsilon", "label": "exploration ε"},
    {"id": "color", "label": "colour force field"},
    {"id": "shape_color", "label": "shape/colour weight"},
    {"id": "dissim", "label": "2D dissim · β"},
)
DEFAULT_LAYERS = [layer["id"] for layer in LAYERS]

#: A family per objective set: the campaign's one split that changes what "desired" means.
FAMILIES = (
    {"key": "rocs", "label": "SA + ROCS"},
    {"key": "qed", "label": "SA + ROCS + QED"},
)

#: Verdicts that cannot win a medal.
UNMEDALABLE = ("collapsed", "pilot", "incomplete")

_HIER_KEYS = (
    "butina_all",
    "butina_desired",
    "butina_series_desired",
    "butina_top1_share_desired",
    "butina_unfolded_all",
    "butina_unfolded_desired",
    "scaffold_butina_all",
    "scaffold_butina_desired",
    "scaffolds_desired",
    "csk_all",
    "csk_desired",
    "sed_murcko",
    "sed_csk",
    "sed_murcko_desired",
    "sed_csk_desired",
    "scaffold_entropy_ratio",
)
_VERDICT_KEYS = ("collapsed", "concentrated", "clean", "unlearned")


def _factors(axes: dict[str, Any]) -> dict[str, str]:
    """Fold the campaign's axes onto the tree's floors as short strings."""
    epsilon = axes.get("epsilon")
    n_samples = axes.get("n_samples")
    refs, cons = axes.get("reference_conformers"), axes.get("max_conformers")
    weight = axes.get("alignment_shape_weight")
    scheme = str(axes.get("scheme") or "—")
    if scheme == "PRTD":
        metric = str(axes.get("prtd_distance_metric") or "min")
        reward = f"PRTD ({metric})"
    else:
        reward = scheme
    shape_color = "—" if weight is None else f"w {weight:g}"
    sw = axes.get("rocs_shape_weight")
    cw = axes.get("rocs_color_weight")
    sa = axes.get("rocs_shape_alpha")
    sb = axes.get("rocs_shape_beta")
    ca = axes.get("rocs_color_alpha")
    cb = axes.get("rocs_color_beta")
    extra_bits: list[str] = []
    if (cw is not None and cw != 1.0) or (sw is not None and sw != 1.0):
        extra_bits.append(f"CS {1.0 if cw is None else cw:g}:{1.0 if sw is None else sw:g}")
    if (sa is not None and sa != 1.0) or (sb is not None and sb != 1.0):
        extra_bits.append(f"S({1.0 if sa is None else sa:g},{1.0 if sb is None else sb:g})")
    if (ca is not None and ca != 1.0) or (cb is not None and cb != 1.0):
        extra_bits.append(f"C({1.0 if ca is None else ca:g},{1.0 if cb is None else cb:g})")
    if extra_bits:
        shape_color = f"{shape_color} · {' '.join(extra_bits)}"
    dissim_fp = axes.get("dissim_fp")
    beta = axes.get("beta")
    dissim_bits: list[str] = []
    if dissim_fp and str(dissim_fp) not in ("none", "off", "None"):
        dissim_bits.append(str(dissim_fp))
    if beta is not None and float(beta) > 0:
        dissim_bits.append(f"β={float(beta):g}")
    return {
        "n_samples": "—" if n_samples is None else f"N={int(n_samples):,}",
        "reward": reward,
        "epsilon": "—" if epsilon is None else f"{epsilon:g}",
        "geometry": (
            "—" if refs is None else f"K{refs:g} · {'opt' if axes.get('minimize') else 'raw'}"
        ),
        "budget": "—" if cons is None else f"C{cons:g}",
        "color": str(axes.get("color_ff") or "—"),
        "shape_color": shape_color,
        "dissim": " · ".join(dissim_bits) if dissim_bits else "off",
    }


def _constants(family_runs: list[dict[str, Any]], since: str | None) -> str:
    """Summarize the constants shared across one family's runs."""
    pinned = []
    for key in (
        "scheme",
        "epsilon",
        "minimize",
        "reference_conformers",
        "max_conformers",
        "color_ff",
        "alignment_shape_weight",
    ):
        values = {str(r["axes"].get(key)) for r in family_runs}
        if len(values) == 1:
            pinned.append(f"{key}={values.pop()}")
    draws = {r.get("n_expected") for r in family_runs if r.get("n_expected") is not None}
    scale = f"{max(draws):,}-molecule final arms" if draws else "final arms"
    bits = [
        f"runs from {since or 'the start'} onwards",
        scale,
        "judged on the stop arm (live policy)",
    ]
    if pinned:
        bits.append("pinned: " + ", ".join(pinned))
    return " · ".join(bits)


def _load_cross_eval(
    directory: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[float, float, float]], str | None]:
    """Load optional ``cross_eval_3d.tsv`` and ``cross_eval_3d_mols.tsv`` matching :data:`CURRENT_RULER_SPEC`."""
    if directory is None or not directory.is_dir():
        return {}, {}, None
    run_map: dict[str, dict[str, Any]] = {}
    mol_map: dict[str, tuple[float, float, float]] = {}
    ruler_spec: str | None = None

    runs_path = directory / "cross_eval_3d.tsv"
    if runs_path.is_file():
        with contextlib.suppress(Exception):
            df = pd.read_csv(runs_path, sep="\t")
            for row in df.to_dict(orient="records"):
                row_spec = str(row.get("ruler_spec") or "")
                if row_spec != CURRENT_RULER_SPEC:
                    continue
                run_id = str(row.get("run") or "")
                if not run_id:
                    continue
                if ruler_spec is None:
                    ruler_spec = row_spec
                run_map[run_id] = {
                    "n_leads": int(row["n_leads"]) if pd.notna(row.get("n_leads")) else 0,
                    "n_scored": int(row["n_scored"]) if pd.notna(row.get("n_scored")) else 0,
                    "common_rocs_mean": round(float(row["common_rocs_mean"]), 4)
                    if pd.notna(row.get("common_rocs_mean"))
                    else None,
                    "common_rocs_median": round(float(row["common_rocs_median"]), 4)
                    if pd.notna(row.get("common_rocs_median"))
                    else None,
                    "common_rocs_max": round(float(row["common_rocs_max"]), 4)
                    if pd.notna(row.get("common_rocs_max"))
                    else None,
                    "common_shape_med": round(float(row["common_shape_med"]), 4)
                    if pd.notna(row.get("common_shape_med"))
                    else None,
                    "common_color_med": round(float(row["common_color_med"]), 4)
                    if pd.notna(row.get("common_color_med"))
                    else None,
                    "native_rocs_mean": round(float(row["native_rocs_mean"]), 4)
                    if pd.notna(row.get("native_rocs_mean"))
                    else None,
                    "rocs_inflation_gap": round(float(row["rocs_inflation_gap"]), 4)
                    if pd.notna(row.get("rocs_inflation_gap"))
                    else None,
                    "ruler_spec": row_spec,
                }

    mols_path = directory / "cross_eval_3d_mols.tsv"
    if mols_path.is_file():
        with contextlib.suppress(Exception):
            mdf = pd.read_csv(mols_path, sep="\t")
            for row in mdf.itertuples(index=False):
                row_spec = str(getattr(row, "ruler_spec", "") or "")
                if row_spec != CURRENT_RULER_SPEC:
                    continue
                smi = str(getattr(row, "canonical_smiles", "") or "")
                if not smi:
                    continue
                if ruler_spec is None:
                    ruler_spec = row_spec
                try:
                    c_rocs = float(row.common_rocs)
                    c_shape = float(row.common_shape)
                    c_color = float(row.common_color)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(c_rocs):
                    mol_map[smi] = (c_rocs, c_shape, c_color)
    return run_map, mol_map, ruler_spec


def _attach_mol_3d(
    cards: list[dict[str, Any]], mol_map: dict[str, tuple[float, float, float]]
) -> list[dict[str, Any]]:
    if not cards:
        return []
    out: list[dict[str, Any]] = []
    for card in cards:
        item = dict(card)
        hit = mol_map.get(str(item.get("smiles") or ""))
        if hit is not None:
            item["common_rocs"] = round(hit[0], 3)
        out.append(item)
    return out


def _run_regime(run_dir: Path | None) -> tuple[bool, str]:
    """Classify a run directory as ``(is_archived, regime_key)`` from its path."""
    if run_dir is None:
        return False, "active_butina"
    parts = run_dir.parts
    if "archive" not in parts:
        return False, "active_butina"
    arch_idx = parts.index("archive")
    bucket = parts[arch_idx + 1] if arch_idx + 1 < len(parts) else ""
    if bucket == "wave1_greedy_ref":
        return True, "wave1_greedy"
    if bucket == "ETKDG_mmff_ref":
        return True, "etkdg_mmff_ref"
    if bucket == "MMFF94s":
        return True, "mmff94s"
    return True, "other_archive"


def _tree_run(
    record: dict[str, Any],
    run_dir: Path | None = None,
    *,
    run_3d_map: dict[str, dict[str, Any]] | None = None,
    mol_3d_map: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Convert one collapse scan record into the template's run object."""
    axes = record.get("axes") or {}
    is_archived, regime = _run_regime(run_dir)
    m3d = mol_3d_map or {}
    best_clean = _attach_mol_3d(record.get("best_clean") or [], m3d)
    best_desired = _attach_mol_3d(record.get("best_desired") or [], m3d)
    lead = dict(record["lead"]) if isinstance(record.get("lead"), dict) else record.get("lead")
    if isinstance(lead, dict) and lead.get("smiles") in m3d:
        lead["common_rocs"] = round(m3d[lead["smiles"]][0], 3)

    tree_run: dict[str, Any] = {
        "run_id": record["run"],
        "label": record["run"],
        "axes": axes,
        "verdict": record["verdict"],
        "repo": record["repo"],
        "legacy": bool(record.get("legacy")),
        "archived": is_archived,
        "regime": regime,
        "state": record["state"],
        "hours": record.get("hours"),
        "epochs_run": record.get("epochs_run"),
        "n_expected": record.get("n_expected"),
        "family_key": "qed" if axes.get("include_qed") else "rocs",
        "factors": _factors(axes),
        "arms": record.get("arms") or {},
        "chemistry": record.get("chemistry") or {},
        "medchem": {
            k: v
            for k, v in (record.get("medchem") or {}).items()
            if "circles" not in k
            and k not in ("wetlab_near_hits", "clean_true_hop_butina", "novelty_rate", "prior_echo_rate")
        },
        "hac_drift": record.get("hac_drift"),
        "postpeak_decay": record.get("postpeak_decay"),
        "curve": record.get("curve") or {},
        "stop_epoch": record.get("stop_epoch"),
        "best_desired_epoch": record.get("best_desired_epoch"),
        "gmean_epoch": record.get("gmean_epoch"),
        "desired_frozen": record.get("desired_frozen"),
        "repeats": record.get("repeats") or [],
        "lead": lead,
        "best_clean": best_clean,
        "best_desired": best_desired,
        "scaffolds_top": record.get("scaffolds_top") or [],
        "missing": record.get("missing") or [],
        "frontier": bool(record.get("frontier")),
        "reasons": record.get("reasons") or [],
        "flags": record.get("flags") or [],
    }
    if run_3d_map and record["run"] in run_3d_map:
        tree_run["common_3d"] = run_3d_map[record["run"]]

    from _david.code.analysis.collapse import _strip_retired_diversity

    target_dir = run_dir or (OUTPUT_ROOT / record["run"])
    profile = load_profile(target_dir)
    if profile is None and is_archived:
        raw_div_path = target_dir / "cache_stats" / "diversity.json"
        if raw_div_path.is_file():
            try:
                raw_prof = json.loads(raw_div_path.read_text(encoding="utf-8"))
                if isinstance(raw_prof, dict):
                    profile = _strip_retired_diversity(raw_prof)
            except (OSError, json.JSONDecodeError):
                profile = None
    summary = _strip_retired_diversity(record.get("diversity") or {})
    source = _strip_retired_diversity(profile) if isinstance(profile, dict) else summary
    diversity = {key: source[key] for key in ("arms", "thumb") if source.get(key)}
    if diversity:
        stop_arm = diversity.setdefault("arms", {}).setdefault("stop", {})
        for key in _HIER_KEYS:
            if stop_arm.get(key) is None and summary.get(key) is not None:
                stop_arm[key] = summary[key]
        tree_run["diversity"] = diversity
    return tree_run


def _medals(runs: list[dict[str, Any]]) -> None:
    """Rank 1–3 per family by stop-arm desired ratio among non-collapsed full-scale runs."""
    for family in {r["family_key"] for r in runs}:
        eligible = [
            r
            for r in runs
            if r["family_key"] == family
            and r["verdict"] not in UNMEDALABLE
            and (r["arms"].get("stop") or {}).get("desired_ratio") is not None
        ]
        eligible.sort(key=lambda r: -r["arms"]["stop"]["desired_ratio"])
        for rank, run in enumerate(eligible[:3], start=1):
            run["rank"] = rank


def _dedup_run_dirs(paths: list[Path]) -> dict[str, Path]:
    """Map run name -> directory, preferring organized/active dirs over ``pilots_and_other``."""
    chosen: dict[str, Path] = {}
    for path in sorted(paths, key=lambda p: ("pilots_and_other" in p.parts, str(p))):
        chosen.setdefault(path.name, path)
    return chosen


def _build_scaffold_index_and_campaign(
    unique_records: list[dict[str, Any]],
    runs: list[dict[str, Any]],
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    """Build compact global scaffold vocab, attach per-run ``scaf_bag``, and aggregate campaign scaffolds."""
    vocab_idx: dict[str, int] = {}
    vocab: list[str] = []

    def _intern(smi: str) -> int:
        idx = vocab_idx.get(smi)
        if idx is None:
            idx = len(vocab)
            vocab_idx[smi] = idx
            vocab.append(smi)
        return idx

    agg: dict[str, dict[str, Any]] = {}
    for rec, tr in zip(unique_records, runs, strict=True):
        raw_bag = rec.get("clean_scaf_bag") or []
        compact_bag: list[list[Any]] = []
        for entry in raw_bag:
            if not entry or not entry[0]:
                continue
            smi = str(entry[0])
            n_hits = int(entry[1])
            best_rocs = round(float(entry[2]), 3)
            is_b = 1 if str(entry[3]) == "B" else 0
            compact_bag.append([_intern(smi), n_hits, best_rocs, is_b])
        tr["scaf_bag"] = compact_bag

        if tr["verdict"] not in ("clean", "concentrated"):
            continue

        # Aggregate rich metadata from scaffolds_top + clean_scaf_bag across non-collapsed runs
        top_by_smi = {str(s["smiles"]): s for s in (rec.get("scaffolds_top") or []) if s.get("smiles")}
        seen_in_run: set[str] = set()
        for entry in raw_bag:
            if not entry or not entry[0]:
                continue
            smi = str(entry[0])
            n_hits = int(entry[1])
            best_rocs = float(entry[2])
            hop_cls = str(entry[3])
            seen_in_run.add(smi)
            slot = agg.get(smi)
            if slot is None:
                slot = {
                    "smiles": smi,
                    "n_runs": 0,
                    "total_hits": 0,
                    "best_rocs": -1.0,
                    "hop_class": hop_cls,
                    "best_run": tr["run_id"],
                    "families": set(),
                    "best_mol_smiles": None,
                    "best_mol_rocs": None,
                    "med_qed": None,
                    "med_sa": None,
                    "rings": None,
                    "egcg_murcko": None,
                    "nearest_active_id": None,
                    "nearest_active_sim": None,
                }
                agg[smi] = slot
            slot["n_runs"] += 1
            slot["total_hits"] += n_hits
            slot["families"].add(tr["family_key"])
            if best_rocs > slot["best_rocs"]:
                slot["best_rocs"] = round(best_rocs, 3)
                slot["best_run"] = tr["run_id"]
                if len(entry) >= 5 and entry[4]:
                    slot["best_mol_smiles"] = str(entry[4])
                    slot["best_mol_rocs"] = round(best_rocs, 3)
            if slot["rings"] is None and len(entry) >= 6 and entry[5] is not None:
                slot["rings"] = int(entry[5])
            if slot["best_mol_smiles"] is None and len(entry) >= 5 and entry[4]:
                slot["best_mol_smiles"] = str(entry[4])
                slot["best_mol_rocs"] = round(best_rocs, 3)
            meta = top_by_smi.get(smi)
            if meta:
                if slot["best_mol_rocs"] is None or (meta.get("best_mol_rocs") or 0) > (
                    slot["best_mol_rocs"] or 0
                ):
                    slot["best_mol_smiles"] = meta.get("best_mol_smiles")
                    slot["best_mol_rocs"] = meta.get("best_mol_rocs")
                    slot["med_qed"] = meta.get("med_qed")
                    slot["med_sa"] = meta.get("med_sa")
                    slot["rings"] = meta.get("rings")
                    slot["egcg_murcko"] = meta.get("egcg_murcko")
                if meta.get("nearest_active_sim") is not None and (
                    slot["nearest_active_sim"] is None
                    or float(meta["nearest_active_sim"]) > float(slot["nearest_active_sim"])
                ):
                    slot["nearest_active_sim"] = meta["nearest_active_sim"]
                    slot["nearest_active_id"] = meta.get("nearest_active_id")

        for smi, meta in top_by_smi.items():
            if smi in seen_in_run:
                continue
            slot = agg.get(smi)
            if slot is None:
                slot = {
                    "smiles": smi,
                    "n_runs": 1,
                    "total_hits": int(meta.get("n_hits") or 1),
                    "best_rocs": round(float(meta.get("best_rocs") or 0.0), 3),
                    "hop_class": str(meta.get("hop_class") or "B"),
                    "best_run": tr["run_id"],
                    "families": {tr["family_key"]},
                    "best_mol_smiles": meta.get("best_mol_smiles"),
                    "best_mol_rocs": meta.get("best_mol_rocs"),
                    "med_qed": meta.get("med_qed"),
                    "med_sa": meta.get("med_sa"),
                    "rings": meta.get("rings"),
                    "egcg_murcko": meta.get("egcg_murcko"),
                    "nearest_active_id": meta.get("nearest_active_id"),
                    "nearest_active_sim": meta.get("nearest_active_sim"),
                }
                agg[smi] = slot

    def _finalize(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in items:
            copy = dict(item)
            copy["families"] = sorted(item["families"])
            out.append(copy)
        return out

    all_slots = list(agg.values())
    consensus = sorted(
        all_slots,
        key=lambda s: (-s["n_runs"], -s["total_hits"], -s["best_rocs"], s["smiles"]),
    )[:30]
    top_rocs = sorted(
        [s for s in all_slots if s["best_mol_smiles"]],
        key=lambda s: (-s["best_rocs"], -s["total_hits"], s["smiles"]),
    )[:30]

    return vocab, {
        "consensus": _finalize(consensus),
        "top_rocs": _finalize(top_rocs),
    }


def tree_payload(
    scan: dict[str, Any],
    *,
    cross_eval_dir: Path | None = None,
    include_archive: bool = False,
) -> dict[str, Any]:
    """Assemble the complete JSON payload embedded in ``collapse_tree_atlas.html``."""
    run_dirs = _dedup_run_dirs(iter_run_dirs(OUTPUT_ROOT, include_archive=include_archive))
    ce_dir = cross_eval_dir if cross_eval_dir is not None else (PROJECT_ROOT / "_david" / "results" / "run_audit")
    run_3d_map, mol_3d_map, ruler_spec = _load_cross_eval(ce_dir)

    seen_ids: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for record in scan["runs"]:
        if record["run"] not in seen_ids:
            seen_ids.add(record["run"])
            unique_records.append(record)
    runs = [
        _tree_run(
            record,
            run_dirs.get(record["run"]),
            run_3d_map=run_3d_map,
            mol_3d_map=mol_3d_map,
        )
        for record in unique_records
    ]
    _medals(runs)
    scaffold_vocab, campaign_scaffolds = _build_scaffold_index_and_campaign(unique_records, runs)

    if len(unique_records) != len(scan["runs"]):
        counts: dict[str, int] = {}
        for record in unique_records:
            verdict = record.get("verdict") or "unknown"
            counts[verdict] = counts.get(verdict, 0) + 1
        totals: dict[str, Any] = {"runs": len(unique_records)}
        for verdict in _VERDICT_KEYS:
            totals[verdict] = counts.get(verdict, 0)
    else:
        counts = dict(scan.get("counts") or {})
        totals = dict(scan.get("totals") or {})
        for verdict in _VERDICT_KEYS:
            totals.setdefault(verdict, counts.get(verdict, 0))

    judged = [r for r in unique_records if r.get("diversity")]
    for verdict in ("collapsed", "concentrated", "clean"):
        values = sorted(
            r["diversity"]["effective_scaffolds"]
            for r in judged
            if r.get("verdict") == verdict
            and (r["diversity"].get("effective_scaffolds") is not None)
        )
        if values:
            totals[f"{verdict}_eff_scaffolds"] = values[len(values) // 2]
        butina_vals = sorted(
            r["diversity"]["butina_desired"]
            for r in judged
            if r.get("verdict") == verdict
            and (r["diversity"].get("butina_desired") is not None)
        )
        if butina_vals:
            totals[f"{verdict}_butina_desired"] = butina_vals[len(butina_vals) // 2]

    families = []
    for family in FAMILIES:
        family_records = [
            record
            for record in unique_records
            if ("qed" if (record.get("axes") or {}).get("include_qed") else "rocs")
            == family["key"]
        ]
        families.append({**family, "constants": _constants(family_records, scan.get("since"))})
    return {
        "generated": scan.get("generated"),
        "roots": scan.get("roots") or [],
        "since": scan.get("since"),
        "has_archived": any(r.get("archived") for r in runs),
        "runs": runs,
        "families": families,
        "available_layers": [dict(layer) for layer in LAYERS],
        "default_layers": list(DEFAULT_LAYERS),
        "counts": counts,
        "totals": totals,
        "scaffold_vocab": scaffold_vocab,
        "campaign_scaffolds": campaign_scaffolds,
        "cross_eval_summary": {
            "n_runs": len(run_3d_map),
            "n_mols": len(mol_3d_map),
            "ruler_spec": ruler_spec,
        },
    }


_SVG_STYLE_2PX_RE = re.compile(
    r"style='fill:none;(?:fill-rule:evenodd;)?stroke:(#[0-9A-Fa-f]{6});stroke-width:2\.0px;"
    r"stroke-linecap:butt;stroke-linejoin:miter;(?:stroke-miterlimit:10;)?stroke-opacity:1;?'"
)
_SVG_STYLE_GEN_RE = re.compile(
    r"style='fill:none;(?:fill-rule:evenodd;)?stroke:(#[0-9A-Fa-f]{6});stroke-width:([0-9.]+px);"
    r"stroke-linecap:butt;stroke-linejoin:miter;(?:stroke-miterlimit:10;)?stroke-opacity:1;?'"
)
_SVG_CLASS_RE = re.compile(r" class='(?:bond-\d+ atom-\d+(?: atom-\d+)?|atom-\d+)'")


def _compact_svg(svg: str) -> str:
    """Minify RDKit's repeated inline path styles into compact ``class='rdmol'`` SVG."""
    if not svg:
        return ""
    text = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("> <", "><")
    text = text.replace("<svg ", "<svg class='rdmol' ", 1)
    text = _SVG_CLASS_RE.sub("", text)
    text = _SVG_STYLE_2PX_RE.sub(r"stroke='\1'", text)
    return _SVG_STYLE_GEN_RE.sub(r"stroke='\1' stroke-width='\2'", text)


def render(payload: dict[str, Any], out: Path) -> None:
    """Attach deduplicated compact inline SVG depictions and write the self-contained atlas."""
    svgs: dict[str, str] = {}

    def _add(smi: Any) -> None:
        if smi and isinstance(smi, str) and smi not in svgs:
            svgs[smi] = _compact_svg(_depict(smi))

    for record in payload["runs"]:
        lead = record.get("lead")
        if lead and lead.get("smiles"):
            lead.pop("svg", None)
            _add(lead["smiles"])
        for mol in (record.get("best_clean") or [])[:10]:
            if mol.get("smiles"):
                mol.pop("svg", None)
                _add(mol["smiles"])
        for mol in (record.get("best_desired") or [])[:10]:
            if mol.get("smiles"):
                mol.pop("svg", None)
                _add(mol["smiles"])
        for scaf in (record.get("scaffolds_top") or [])[:10]:
            _add(scaf.get("smiles"))
            _add(scaf.get("best_mol_smiles"))
        for repeat in (record.get("repeats") or [])[:3]:
            if repeat.get("smiles"):
                repeat.pop("svg", None)
                _add(repeat["smiles"])

    for bucket in (payload.get("campaign_scaffolds") or {}).values():
        for scaf in bucket or []:
            _add(scaf.get("smiles"))
            _add(scaf.get("best_mol_smiles"))

    payload["svgs"] = svgs
    payload_no_svgs = _sanitize_json({**payload, "svgs": {}})
    serialized = json.dumps(
        payload_no_svgs, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    # Escape closing tag prefixes so embedded strings cannot terminate <script>.
    serialized = serialized.replace("</", "<\\/")
    svgs_raw = json.dumps(svgs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    svgs_gz_b64 = base64.b64encode(gzip.compress(svgs_raw, compresslevel=6)).decode("ascii")
    html = (
        _load_template()
        .replace("__PAYLOAD__", serialized, 1)
        .replace("__SVGS_GZ__", svgs_gz_b64, 1)
    )
    atomic_write_text(out, html, encoding="utf-8")
    logger.info(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(svgs)} SVGs)")


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None so JSON.parse never breaks."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _scan_is_stale(scan_path: Path, output_root: Path, *, include_archive: bool = False) -> bool:
    """Return True if ``scan_path`` is missing, mismatched on archive flag/run set, or older than a run."""
    if not scan_path.is_file():
        return True
    try:
        cached = json.loads(scan_path.read_text(encoding="utf-8"))
        if bool(cached.get("include_archive", False)) != bool(include_archive):
            return True
    except (OSError, UnicodeError, json.JSONDecodeError):
        return True
    cached_runs = {
        str(r.get("run") or "") for r in (cached.get("runs") or []) if isinstance(r, dict)
    }
    scan_mtime = scan_path.stat().st_mtime_ns
    disk_runs: set[str] = set()
    for run_dir in iter_run_dirs(output_root, include_archive=include_archive):
        manifest = run_dir / "manifest.json"
        if not manifest.is_file():
            continue
        disk_runs.add(run_dir.name)
        if manifest.stat().st_mtime_ns > scan_mtime:
            return True
    return disk_runs != cached_runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--scan",
        type=Path,
        default=None,
        help="collapse_scan.json to read (default: _david/results/run_audit/collapse_scan.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="atlas path (default: _david/results/run_audit/collapse_tree_atlas.html)",
    )
    parser.add_argument(
        "--rescan",
        action="store_true",
        help="force a collapse rescan before rendering (automatic when newer runs exist)",
    )
    parser.add_argument(
        "--include-archive",
        action="store_true",
        help="include archived legacy/MMFF94s runs in scan and Atlas",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    run_audit_dir = PROJECT_ROOT / "_david" / "results" / "run_audit"
    scan_path = args.scan or run_audit_dir / "collapse_scan.json"
    if (
        args.rescan
        or not scan_path.is_file()
        or (
            args.scan is None
            and _scan_is_stale(scan_path, OUTPUT_ROOT, include_archive=args.include_archive)
        )
    ):
        scan_build([OUTPUT_ROOT], out=scan_path.parent, include_archive=args.include_archive)
    scan = json.loads(scan_path.read_text(encoding="utf-8"))

    out = args.out or run_audit_dir / "collapse_tree_atlas.html"
    use_archive = bool(args.include_archive or scan.get("include_archive", False))
    render(tree_payload(scan, cross_eval_dir=scan_path.parent, include_archive=use_archive), out)
    print(f"tree atlas: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
