"""Core 3D shape-guided DrugEx reinforcement-learning pipeline.

Self-contained, human-reviewed thesis RL package organized in DrugEx style:
- Top level: ``config.py``, ``objectives.py``, ``run.py``
- ``scorers/``: ``conformers.py``, ``rocs.py``, ``dissimilarity.py``
- ``infra/``: ``parallel.py``, ``prior_cache.py``, ``provenance.py``, ``butina.py``

Has zero dependencies on ``tools``, ``analysis``, ``micro_studies``, or ``archive``.
"""

from _david.code.rl.config import (
    EGCG,
    PROJECT_ROOT,
    ROCS_PUBLISHED_MAX,
    SCHEMES,
    Config,
    FixedThreshold,
    PriorPercentileThreshold,
    ReferenceScoreThreshold,
    TanimotoCombo,
    TverskyCombo,
)

__all__ = [
    "Config",
    "EGCG",
    "FixedThreshold",
    "PROJECT_ROOT",
    "PriorPercentileThreshold",
    "ROCS_PUBLISHED_MAX",
    "ReferenceScoreThreshold",
    "SCHEMES",
    "TanimotoCombo",
    "TverskyCombo",
]
