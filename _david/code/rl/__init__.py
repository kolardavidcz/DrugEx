"""Core 3D shape-guided DrugEx reinforcement-learning pipeline.

This package is the self-contained, human-reviewed thesis RL implementation:
configuration, conformer generation, 3D ROCS scoring, objective calibration,
implicit prior caching, provenance, and the training runner. It has zero
dependencies on ``tools``, ``analysis``, or ``micro_studies``.
"""

from _david.code.rl.config import EGCG, PROJECT_ROOT, ROCS_PUBLISHED_MAX, SCHEMES, Config

__all__ = ["Config", "EGCG", "PROJECT_ROOT", "ROCS_PUBLISHED_MAX", "SCHEMES"]
