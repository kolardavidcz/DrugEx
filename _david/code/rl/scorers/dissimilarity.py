"""2D topological fingerprint and generic-scaffold MCS similarity scorer for scaffold hopping."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from _david.code.rl.config import DISSIM_FPS
from _david.code.rl.infra.parallel import map_tasks, resolve_workers
from drugex.training.scorers.interfaces import Scorer

#: Failure score (maximum similarity = 1.0) so descending modifiers map failures to 0.0, never 1.0.
DISSIM_FAILURE_VALUE = 1.0
#: Per-scaffold ``rdFMCS.FindMCS`` wall-clock timeout in seconds (canceled searches fail safe to 1.0).
MCS_TIMEOUT_SECONDS = 1

_SUPPORTED_FP_TYPES = tuple(fp for fp in DISSIM_FPS if fp)


@functools.lru_cache(maxsize=16)
def _cached_mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cached SMILES failed to parse: {smiles!r}")
    return mol


def _generic_scaffold_smiles(mol: Chem.Mol) -> str | None:
    """Return canonical SMILES of the generic Bemis-Murcko skeleton (CSK), or ``None`` if acyclic."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    generic = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(generic)


def _mcs_tanimoto_task(
    args: tuple[str, str] | tuple[str, str, float, float],
) -> tuple[float, bool]:
    """Compute exact MCS Tanimoto/Tversky similarity on generic Murcko graphs; fail safe on timeout."""
    if len(args) == 2:
        ref_gsc_smi, cand_gsc_smi = args
        alpha, beta = 1.0, 1.0
    else:
        ref_gsc_smi, cand_gsc_smi, alpha, beta = args
    if cand_gsc_smi == ref_gsc_smi:
        return 1.0, False
    ref_mol = _cached_mol(ref_gsc_smi)
    cand_mol = Chem.MolFromSmiles(cand_gsc_smi)
    if cand_mol is None:
        return DISSIM_FAILURE_VALUE, False
    res = rdFMCS.FindMCS(
        [ref_mol, cand_mol],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        timeout=MCS_TIMEOUT_SECONDS,
    )
    if res.canceled:
        return DISSIM_FAILURE_VALUE, True
    n_ref = ref_mol.GetNumAtoms()
    n_cand = cand_mol.GetNumAtoms()
    n_mcs = res.numAtoms
    denom = n_mcs + alpha * (n_ref - n_mcs) + beta * (n_cand - n_mcs)
    return (float(n_mcs / denom) if denom > 0.0 else 0.0), False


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
    """Raw 2D topological similarity to ``reference_smiles`` for scaffold hopping.

    Fingerprint modes (``murcko_ecfp4``, ``gen_murcko_ecfp4``, ``murcko_ecfp6``,
    ``gen_murcko_ecfp6``, ``rdkfp``) compute unfolded sparse-count Tanimoto similarity to avoid
    folded bit collisions and size bias. ``gen_murcko_mcs`` computes exact symmetric Maximum Common
    Substructure Tanimoto (``rdFMCS`` with ``ringMatchesRingOnly`` and ``completeRingsOnly``) on
    generic Bemis-Murcko skeletons, caching completed scaffolds across epochs and rejecting timed-out
    searches to :data:`DISSIM_FAILURE_VALUE` so partial MCS bounds cannot be reward-hacked.

    Returns raw similarity in ``[0, 1]`` where ``0.0`` is maximally dissimilar and ``1.0`` is
    identical — or invalid/unparseable, timed-out MCS, or acyclic under scaffold modes (via
    :data:`DISSIM_FAILURE_VALUE`). Pair with a flat-top descending
    :class:`ClippedScore(lower_x=r_zero, upper_x=r_one)` so true cyclic hops tie at ``1.0`` while
    clones, invalid inputs, and ring-deleted acyclic chains map to ``0.0``.
    """

    def __init__(
        self,
        reference_smiles: str,
        *,
        fp_type: str,
        modifier: Any = None,
        n_jobs: int = 1,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        super().__init__(modifier)
        if fp_type not in _SUPPORTED_FP_TYPES:
            raise ValueError(
                f"unknown dissim fp_type {fp_type!r}; expected one of {_SUPPORTED_FP_TYPES}"
            )
        for name, val in (("alpha", alpha), ("beta", beta)):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if alpha + beta <= 0.0:
            raise ValueError("alpha + beta must be positive")
        ref_mol = Chem.MolFromSmiles(reference_smiles)
        if ref_mol is None:
            raise ValueError(f"reference_smiles does not parse: {reference_smiles!r}")
        self.reference_smiles = str(reference_smiles)
        self.fp_type = str(fp_type)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._is_tanimoto = self.alpha == 1.0 and self.beta == 1.0
        self._n_jobs = int(n_jobs)
        self._mcs_cache: dict[str, float] = {}
        self._ref_gsc_smi: str | None = None
        if self.fp_type == "gen_murcko_mcs":
            ref_gsc_smi = _generic_scaffold_smiles(ref_mol)
            if ref_gsc_smi is None:
                raise ValueError(
                    f"reference_smiles {reference_smiles!r} has no ring scaffold for fp_type={fp_type!r}"
                )
            self._ref_gsc_smi = ref_gsc_smi
            self._mcs_cache[ref_gsc_smi] = 1.0
            self._generator = None
            self._ref_fp = None
        else:
            self._generator = _build_generator(self.fp_type)
            ref_fp = _fingerprint_for_mol(ref_mol, self.fp_type, self._generator)
            if ref_fp is None:
                raise ValueError(
                    f"reference_smiles {reference_smiles!r} has no ring scaffold for fp_type={fp_type!r}"
                )
            self._ref_fp = ref_fp
        self.raw_similarities: dict[str, float] = {}

    def _score_mcs_batch(self, mols: Sequence[Any]) -> np.ndarray:
        assert self._ref_gsc_smi is not None
        scores = np.full(len(mols), DISSIM_FAILURE_VALUE, dtype=float)
        recorded: dict[str, float] = {}
        entries: list[tuple[int, Any, str, str | None]] = []
        uncached: list[str] = []
        seen_uncached: set[str] = set()

        for idx, item in enumerate(mols):
            if item is None:
                continue
            mol = Chem.MolFromSmiles(item) if isinstance(item, str) else item
            if mol is None:
                continue
            try:
                can = Chem.MolToSmiles(mol)
                gsmi = _generic_scaffold_smiles(mol)
            except Exception:
                continue
            entries.append((idx, item, can, gsmi))
            if gsmi is not None and gsmi not in self._mcs_cache and gsmi not in seen_uncached:
                seen_uncached.add(gsmi)
                uncached.append(gsmi)

        batch_sims: dict[str, float] = {}
        if uncached:
            workers = max(resolve_workers(self._n_jobs), 1)
            chunk = max(1, min(8, len(uncached) // (workers * 8) or 1))
            tasks = [(self._ref_gsc_smi, gsmi, self.alpha, self.beta) for gsmi in uncached]
            results = map_tasks(_mcs_tanimoto_task, tasks, self._n_jobs, chunksize=chunk)
            for gsmi, (sim, canceled) in zip(uncached, results, strict=True):
                batch_sims[gsmi] = sim
                if not canceled:
                    self._mcs_cache[gsmi] = sim

        for idx, item, can, gsmi in entries:
            sim = (
                DISSIM_FAILURE_VALUE
                if gsmi is None
                else batch_sims.get(gsmi, self._mcs_cache.get(gsmi, DISSIM_FAILURE_VALUE))
            )
            scores[idx] = sim
            recorded[can] = sim
            if isinstance(item, str):
                recorded[item] = sim

        self.raw_similarities = recorded
        return scores

    def getScores(self, mols: Sequence[Any], frags: Any = None) -> np.ndarray:
        """Compute raw 2D Tanimoto similarity to the reference for each molecule."""
        _ = frags
        if self.fp_type == "gen_murcko_mcs":
            return self._score_mcs_batch(mols)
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
                if fp is None:
                    sim = DISSIM_FAILURE_VALUE
                elif self._is_tanimoto:
                    sim = float(DataStructs.TanimotoSimilarity(self._ref_fp, fp))
                else:
                    sim = float(DataStructs.TverskySimilarity(self._ref_fp, fp, self.alpha, self.beta))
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
