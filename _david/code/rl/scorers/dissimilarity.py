"""2D unfolded sparse-count fingerprint/scaffold similarity scorer for scaffold hopping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.rl.config import DISSIM_FPS
from drugex.training.scorers.interfaces import Scorer

#: Failure score (maximum similarity = 1.0) so descending modifiers map failures to 0.0, never 1.0.
DISSIM_FAILURE_VALUE = 1.0

_SUPPORTED_FP_TYPES = tuple(fp for fp in DISSIM_FPS if fp)


def _build_generator(fp_type: str) -> Any:
    if fp_type in ("murcko_ecfp4", "gen_murcko_ecfp4"):
        return rdFingerprintGenerator.GetMorganGenerator(radius=2)
    if fp_type in ("murcko_ecfp6", "gen_murcko_ecfp6"):
        return rdFingerprintGenerator.GetMorganGenerator(radius=3)
    if fp_type == "rdkfp":
        return rdFingerprintGenerator.GetRDKitFPGenerator()
    raise ValueError(f"unknown dissim fp_type {fp_type!r}; expected one of {_SUPPORTED_FP_TYPES}")


def _fingerprint_for_mol(mol: Chem.Mol, fp_type: str, generator: Any) -> Any | None:
    """Return unfolded sparse count fingerprint for ``mol``, or ``None`` if acyclic in scaffold modes."""
    if fp_type == "rdkfp":
        return generator.GetSparseCountFingerprint(mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    if fp_type.startswith("gen_"):
        scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return generator.GetSparseCountFingerprint(scaffold)


class Dissimilarity2DScorer(Scorer):
    """Raw unfolded sparse-count 2D Tanimoto similarity to ``reference_smiles``.

    All five modes (``murcko_ecfp4``, ``gen_murcko_ecfp4``, ``murcko_ecfp6``,
    ``gen_murcko_ecfp6``, ``rdkfp``) compute unfolded sparse count Tanimoto similarity to avoid
    folded path-fingerprint bit collisions and molecular-size bias. Returns raw similarity in
    ``[0, 1]`` where ``0.0`` is maximally dissimilar and ``1.0`` is identical — or
    invalid/unparseable, or acyclic under scaffold modes (which lack a Bemis-Murcko ring
    scaffold, via :data:`DISSIM_FAILURE_VALUE`). Pair with a flat-top descending
    :class:`ClippedScore(lower_x=r_zero, upper_x=r_one)` so true cyclic hops tie at
    ``1.0`` while clones, invalid inputs, and ring-deleted acyclic chains map to ``0.0``.
    """

    def __init__(self, reference_smiles: str, *, fp_type: str, modifier: Any = None) -> None:
        super().__init__(modifier)
        if fp_type not in _SUPPORTED_FP_TYPES:
            raise ValueError(
                f"unknown dissim fp_type {fp_type!r}; expected one of {_SUPPORTED_FP_TYPES}"
            )
        ref_mol = Chem.MolFromSmiles(reference_smiles)
        if ref_mol is None:
            raise ValueError(f"reference_smiles does not parse: {reference_smiles!r}")
        self.reference_smiles = str(reference_smiles)
        self.fp_type = str(fp_type)
        self._generator = _build_generator(self.fp_type)
        ref_fp = _fingerprint_for_mol(ref_mol, self.fp_type, self._generator)
        if ref_fp is None:
            raise ValueError(
                f"reference_smiles {reference_smiles!r} has no ring scaffold for fp_type={fp_type!r}"
            )
        self._ref_fp = ref_fp
        self.raw_similarities: dict[str, float] = {}

    def getScores(self, mols: Sequence[Any], frags: Any = None) -> np.ndarray:
        """Compute raw 2D Tanimoto similarity to the reference for each molecule."""
        _ = frags
        scores = np.full(len(mols), DISSIM_FAILURE_VALUE, dtype=float)
        recorded: dict[str, float] = {}
        for idx, item in enumerate(mols):
            if item is None:
                continue
            mol = Chem.MolFromSmiles(item) if isinstance(item, str) else item
            if mol is None:
                continue
            try:
                fp = _fingerprint_for_mol(mol, self.fp_type, self._generator)
                sim = (
                    DISSIM_FAILURE_VALUE
                    if fp is None
                    else float(DataStructs.TanimotoSimilarity(self._ref_fp, fp))
                )
                scores[idx] = sim
                can = Chem.MolToSmiles(mol)
                recorded[can] = sim
                if isinstance(item, str):
                    recorded[item] = sim
            except Exception:
                scores[idx] = DISSIM_FAILURE_VALUE
        self.raw_similarities = recorded
        return scores

    def raw_frame(self, smiles: Sequence[str]) -> dict[str, list[float]]:
        """Aligned raw 2D Tanimoto similarities ``Sim2D_<fp_type>`` for diagnostic TSV logging."""
        values: list[float] = []
        for smi in smiles:
            val = self.raw_similarities.get(smi)
            if val is None and isinstance(smi, str) and smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    val = self.raw_similarities.get(Chem.MolToSmiles(mol))
            values.append(float(val) if val is not None else DISSIM_FAILURE_VALUE)
        return {f"Sim2D_{self.fp_type}": values}

    def getKey(self) -> str:
        return f"Dissim2D_{self.fp_type}"
