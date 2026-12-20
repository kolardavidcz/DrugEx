"""Layered high-signal unit test suite for ``_david.code`` (``rl``, ``tools``, ``analysis``).

Testing Policy — High-Signal Tests Only:
  - Write tests ONLY for non-trivial invariants (scoring/reward/Pareto/MedChem math, conformer/ROCS
    parity & determinism, RNG isolation, prior-cache soundness, multiprocessing fail-fast guards,
    PBS SIGTERM checkpoint preservation, and runtime import boundaries).
  - Do NOT write tests for Config/CLI validation, defaults/constants, plotting/HTML/stdout formatting,
    mock-echoing glue, re-exports, upstream read-only ``drugex/``, or completed one-off scripts.
"""

from __future__ import annotations

import logging

# Keep passing unit tests quiet: hide routine INFO chatter while letting WARNING/ERROR surface.
for _name in ("_david", "drugex"):
    logging.getLogger(_name).setLevel(logging.WARNING)
