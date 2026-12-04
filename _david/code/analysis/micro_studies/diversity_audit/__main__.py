"""CLI entry point for the FAIR diversity-metric & filter calibration audit."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from _david.code.analysis.micro_studies.diversity_audit.audit import (
    DEFAULT_RESULTS_DIR,
    refresh_provenance,
    run_full_audit,
)
from _david.code.config import PROJECT_ROOT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FAIR pre-research calibration of diversity metrics and MedChem/hop filters."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "_david" / "output",
        help="Root directory holding DrugEx RL run outputs.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Destination directory for FAIR tables, figures, and provenance.json.",
    )
    parser.add_argument(
        "--refresh-provenance",
        action="store_true",
        help="Recompute SHA-256 hashes of all scripts, inputs, and existing outputs in provenance.json without re-running benchmarks.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from already-computed TSV tables under --results-dir/tables.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.refresh_provenance:
        prov_path = refresh_provenance(args.output_root, args.results_dir)
        print(f"[ok] Refreshed FAIR provenance -> {prov_path}")
        return 0

    if args.figures_only:
        from _david.code.analysis.micro_studies.diversity_audit.figures import render_all_figures

        figs = render_all_figures(args.results_dir)
        prov_path = refresh_provenance(args.output_root, args.results_dir)
        print(f"[ok] Rendered {len(figs)} figures & refreshed {prov_path}")
        return 0

    manifest = run_full_audit(args.output_root, args.results_dir)
    print(f"[ok] Completed 6-test FAIR diversity audit -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
