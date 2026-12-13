"""Render the collapse-aware experiment tree atlas: ``python -m _david.code.analysis.atlas_v2``.

Reads the scanner's ``collapse_scan.json`` (running the scanner first when it is missing or
``--rescan`` is given) and renders ``collapse_tree_atlas.html`` from
``atlas_v2_template.html``: every run a leaf, every configuration axis a reorderable floor,
and each edge coloured by the collapsed fraction of the branch it carries — the ε=0 branch
reads red at a glance, which is the whole point of the campaign's current question.

Every judgement the tree encodes — verdict pills, the (desired, unique) frontier stars, the
per-family medals — reads the **stop arm** (``final_desired_ratio_at_stop.tsv``), the live
final policy, never the gmean checkpoint's arm. The gmean numbers are evidence in a run's
modal, not a basis for ranking.

    python -m _david.code.analysis.atlas_v2 [--scan FILE.json] [--out FILE.html] [--rescan]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from _david.code.analysis._helpers import iter_run_dirs
from _david.code.analysis.collapse import _depict
from _david.code.analysis.collapse import build as scan_build
from _david.code.analysis.diversity import load_profile
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.provenance import atomic_write_text

logger = logging.getLogger(__name__)

OUTPUT_ROOT = PROJECT_ROOT / "_david" / "output"
TEMPLATE = Path(__file__).with_name("atlas_v2_template.html")

#: The tree's floors, configured in default hierarchy.
LAYERS: tuple[dict[str, str], ...] = (
    {"id": "reward", "label": "reward scheme"},
    {"id": "budget", "label": "conformer budget"},
    {"id": "geometry", "label": "geometry (refs · minimization)"},
    {"id": "epsilon", "label": "exploration ε"},
    {"id": "color", "label": "colour force field"},
    {"id": "shape_color", "label": "shape/colour weight"},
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
    "circles_all",
    "circles_desired",
    "circles_unfolded_all",
    "circles_unfolded_desired",
    "scaffold_circles_all",
    "scaffold_circles_desired",
    "scaffold_internal_diversity",
    "sidechain_internal_diversity",
    "scaffold_entropy_ratio",
    "effective_desired_yield",
)
_VERDICT_KEYS = ("collapsed", "concentrated", "clean", "unlearned")


def _factors(axes: dict[str, Any]) -> dict[str, str]:
    """Fold the campaign's axes onto the tree's six floors as short strings."""
    epsilon = axes.get("epsilon")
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
    return {
        "reward": reward,
        "epsilon": "—" if epsilon is None else f"{epsilon:g}",
        "geometry": (
            "—" if refs is None else f"K{refs:g} · {'opt' if axes.get('minimize') else 'raw'}"
        ),
        "budget": "—" if cons is None else f"C{cons:g}",
        "color": str(axes.get("color_ff") or "—"),
        "shape_color": shape_color,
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
    draws = {r.get("n_expected") for r in family_runs}
    scale = f"{max(draws):,}-molecule final arms" if draws else "final arms"
    bits = [
        f"runs from {since or 'the start'} onwards",
        scale,
        "judged on the stop arm (live policy)",
    ]
    if pinned:
        bits.append("pinned: " + ", ".join(pinned))
    return " · ".join(bits)


def _tree_run(record: dict[str, Any], run_dir: Path | None = None) -> dict[str, Any]:
    """Convert one collapse scan record into the template's run object."""
    axes = record.get("axes") or {}
    tree_run: dict[str, Any] = {
        "run_id": record["run"],
        "label": record["run"],
        "axes": axes,
        "verdict": record["verdict"],
        "repo": record["repo"],
        "legacy": bool(record.get("legacy")),
        "state": record["state"],
        "hours": record.get("hours"),
        "epochs_run": record.get("epochs_run"),
        "n_expected": record.get("n_expected"),
        "family_key": "qed" if axes.get("include_qed") else "rocs",
        "factors": _factors(axes),
        "arms": record.get("arms") or {},
        "chemistry": record.get("chemistry") or {},
        "hac_drift": record.get("hac_drift"),
        "postpeak_decay": record.get("postpeak_decay"),
        "curve": record.get("curve") or {},
        "stop_epoch": record.get("stop_epoch"),
        "best_desired_epoch": record.get("best_desired_epoch"),
        "gmean_epoch": record.get("gmean_epoch"),
        "desired_frozen": record.get("desired_frozen"),
        "repeats": record.get("repeats") or [],
        "lead": record.get("lead"),
        "best_desired": record.get("best_desired") or [],
        "missing": record.get("missing") or [],
        "frontier": bool(record.get("frontier")),
        "reasons": record.get("reasons") or [],
        "flags": record.get("flags") or [],
    }
    profile = load_profile(run_dir or (OUTPUT_ROOT / record["run"]))
    summary = record.get("diversity") or {}
    source = profile or summary
    diversity = {key: source[key] for key in ("arms", "cross", "thumb") if source.get(key)}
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


def tree_payload(scan: dict[str, Any]) -> dict[str, Any]:
    """Assemble the complete JSON payload embedded in ``collapse_tree_atlas.html``."""
    run_dirs = _dedup_run_dirs(iter_run_dirs(OUTPUT_ROOT))
    seen_ids: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for record in scan["runs"]:
        if record["run"] not in seen_ids:
            seen_ids.add(record["run"])
            unique_records.append(record)
    runs = [_tree_run(record, run_dirs.get(record["run"])) for record in unique_records]
    _medals(runs)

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
        circle_vals = sorted(
            r["diversity"]["circles_desired"]
            for r in judged
            if r.get("verdict") == verdict
            and (r["diversity"].get("circles_desired") is not None)
        )
        if circle_vals:
            totals[f"{verdict}_circles_desired"] = circle_vals[len(circle_vals) // 2]
    novelties = [
        r["diversity"]["novelty_rate"]
        for r in judged
        if r["diversity"].get("novelty_rate") is not None
    ]
    if novelties:
        totals["novelty_min"] = round(min(novelties), 3)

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
        "runs": runs,
        "families": families,
        "available_layers": [dict(layer) for layer in LAYERS],
        "default_layers": list(DEFAULT_LAYERS),
        "counts": counts,
        "totals": totals,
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
    for record in payload["runs"]:
        lead = record.get("lead")
        if lead and lead.get("smiles"):
            lead.pop("svg", None)
            smi = lead["smiles"]
            if smi not in svgs:
                svgs[smi] = _compact_svg(_depict(smi))
        for mol in (record.get("best_desired") or [])[:10]:
            if mol.get("smiles"):
                mol.pop("svg", None)
                smi = mol["smiles"]
                if smi not in svgs:
                    svgs[smi] = _compact_svg(_depict(smi))
        for repeat in record.get("repeats") or []:
            if repeat.get("smiles"):
                repeat.pop("svg", None)
                smi = repeat["smiles"]
                if smi not in svgs:
                    svgs[smi] = _compact_svg(_depict(smi))
    payload["svgs"] = svgs
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Escape closing tag prefixes so embedded strings cannot terminate <script>.
    serialized = serialized.replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD__", serialized)
    atomic_write_text(out, html, encoding="utf-8")
    logger.info("wrote %s (%.1f MB)", out, out.stat().st_size / 1e6)


def _scan_is_stale(scan_path: Path, output_root: Path) -> bool:
    """Return True if ``scan_path`` is missing or older than any run ``manifest.json``."""
    if not scan_path.is_file():
        return True
    scan_mtime = scan_path.stat().st_mtime_ns
    for run_dir in iter_run_dirs(output_root):
        manifest = run_dir / "manifest.json"
        if manifest.is_file() and manifest.stat().st_mtime_ns > scan_mtime:
            return True
    return False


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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    run_audit_dir = PROJECT_ROOT / "_david" / "results" / "run_audit"
    scan_path = args.scan or run_audit_dir / "collapse_scan.json"
    if args.rescan or not scan_path.is_file() or (args.scan is None and _scan_is_stale(scan_path, OUTPUT_ROOT)):
        scan_build([OUTPUT_ROOT], out=scan_path.parent)
    scan = json.loads(scan_path.read_text(encoding="utf-8"))

    out = args.out or run_audit_dir / "collapse_tree_atlas.html"
    render(tree_payload(scan), out)
    print(f"tree atlas: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
