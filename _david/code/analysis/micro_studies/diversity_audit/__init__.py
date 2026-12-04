"""FAIR-compliant pre-research audit of internal structural diversity metrics and MedChem/hop filters.

Entry point:
    $HOME/.local/share/venvs/global/bin/python -m _david.code.analysis.micro_studies.diversity_audit
"""

from __future__ import annotations

from _david.code.analysis.micro_studies.diversity_audit.audit import (
    AI_AUTHORSHIP_DISCLOSURE,
    DEFAULT_RESULTS_DIR,
    compute_shadowing_ablation,
    refresh_provenance,
    run_full_audit,
    sha256_file,
    write_provenance,
)

__all__ = [
    "AI_AUTHORSHIP_DISCLOSURE",
    "DEFAULT_RESULTS_DIR",
    "compute_shadowing_ablation",
    "refresh_provenance",
    "run_full_audit",
    "sha256_file",
    "write_provenance",
]
