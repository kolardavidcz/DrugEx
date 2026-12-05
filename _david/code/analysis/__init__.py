"""AI-assisted post-hoc analysis, reporting, and plotting for finished DrugEx RL runs.

.. note::
   Modules in this package are AI-assisted post-hoc evaluation and visualization scripts.
   Verify key thesis numbers independently before citing. Nothing in ``_david.code.rl`` or
   ``_david.code.tools`` imports from here, and this package never imports from ``tools/``
   or ``micro_studies/``.
"""

from _david.code.analysis.report import analyse

__all__ = ["analyse"]
