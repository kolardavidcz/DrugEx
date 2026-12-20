"""Pure ETKDGv3 conformer chemistry: parallel embedding, stereo recovery, and Taylor-Butina reference bank."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina

from _david.code.rl.config import (
    CANONICALIZE_TAUTOMER,
    PROTONATE,
    REFERENCE_EMBED_SEED,
    REFERENCE_SELECTION,
    Config,
)
from _david.code.rl.infra.parallel import (
    parallel_embed,
    resolve_workers,
    serial_embed,
    write_sdf,
)
from drugex.training.scorers.conformer_generators import (
    _RDKIT_TAUTOMER_ENUMERATOR,
    RDKitConformerGenerator,
)

logger = logging.getLogger(__name__)

#: Non-aromatic sp3-hybridized ring heavy atom (PubChem3D N_NARA term, Bolton et al. 2011).
_NON_AROM_SP3_RING_ATOM = Chem.MolFromSmarts("[R;!a;^3]")


def pubchem3d_rmsd_cutoff(mol: Chem.Mol) -> float:
    """PubChem3D size/flexibility-scaled exclusion radius ``RMSD_pred`` (Bolton et al. 2011).

    Computes effective rotors ``er = N_R + N_NARA / 5`` and
    ``RMSD_pred = max(0.4, round_0.2(0.219 + 0.0099 * N_NHA + 0.040 * er))`` on heavy atoms,
    where ``N_NHA`` is heavy-atom count, ``N_R`` is strict rotatable bonds, and ``N_NARA`` is
    non-aromatic sp3-hybridized ring atoms (Bolton et al. 2011, J. Cheminform. 3:4 Eq. 5 &
    3:32 Eqs. 1-2; validated on 47,123 PDB ligands in Kim et al. 2013, J. Cheminform. 5:1).
    """
    nha = rdMolDescriptors.CalcNumHeavyAtoms(mol)
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    nara = len(mol.GetSubstructMatches(_NON_AROM_SP3_RING_ATOM))
    er = rb + nara / 5.0
    raw = 0.219 + 0.0099 * nha + 0.040 * er
    return round(max(0.4, round(raw / 0.2) * 0.2), 1)


def resolve_reference_rmsd(mol: Chem.Mol, configured_rmsd: float | None) -> float:
    """Resolve the reference-bank RMSD exclusion radius (``None`` selects PubChem3D ``RMSD_pred``)."""
    if configured_rmsd is None or configured_rmsd <= 0.0:
        return pubchem3d_rmsd_cutoff(mol)
    return float(configured_rmsd)


def stereo_smiles(mol: Chem.Mol | None) -> str:
    """Canonical isomeric SMILES recovered from the 3D coordinates of ``mol`` (``''`` on failure)."""
    if mol is None or mol.GetNumConformers() == 0:
        return ""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        return Chem.MolToSmiles(Chem.RemoveHs(probe), isomericSmiles=True)
    except Exception:
        return ""


def _rmsd(probe: Chem.Mol, other: Chem.Mol) -> float:
    """Symmetry-aware heavy-atom RMSD via RDKit ``GetBestRMS``."""
    return float(rdMolAlign.GetBestRMS(Chem.Mol(probe), Chem.Mol(other)))


class ETKDGConformerGenerator(RDKitConformerGenerator):
    """Pure ETKDGv3 conformer generator extending DrugEx's ``RDKitConformerGenerator``.

    Adds three production safeguards over upstream ``RDKitConformerGenerator`` while keeping
    identical ETKDGv3 embedding chemistry:
    1. Per-isomer LPT parallel sharding across the persistent worker pool (cuts tail stalls).
    2. Optional ``equalize_stereo_confs`` splitting ``C`` evenly across enumerated stereoisomers.
    3. Fail-fast empty-SDF guard so scratch/TMPDIR exhaustion aborts instead of scoring 0.0.
    """

    def __init__(
        self,
        cfg: Config,
        max_conformers: int | None = None,
        timeout: int | None = None,
    ) -> None:
        super().__init__(
            max_conformers=cfg.max_conformers if max_conformers is None else max_conformers,
            max_isomers=cfg.max_isomers,
            max_heavy_atoms=cfg.max_heavy_atoms,
            max_rotatable_bonds=cfg.max_rotatable_bonds,
            num_threads=resolve_workers(cfg.n_jobs),
            timeout=cfg.resolved_timeout() if timeout is None else timeout,
            protonate=PROTONATE,
            canonicalize_tautomer=CANONICALIZE_TAUTOMER,
            show_progress=False,
        )
        self.cfg = cfg

    def _native_kwargs(self) -> dict[str, Any]:
        return {
            "max_conformers": self.max_conformers,
            "max_isomers": self.max_isomers,
            "equalize_stereo_confs": bool(self.cfg.equalize_stereo_confs),
            "max_heavy_atoms": self.max_heavy_atoms,
            "max_rotatable_bonds": self.max_rotatable_bonds,
            "timeout": self.timeout,
            "protonate": self.protonate,
            "canonicalize_tautomer": self.canonicalize_tautomer,
            "show_progress": False,
        }

    def genConformers(
        self, smiles_list: list[str], out_dir: str | Path, *, pool: Any = None
    ) -> str:
        """Generate pure ETKDGv3 conformers into ``out_dir`` with no force-field minimization."""
        native_kw = self._native_kwargs()
        serial_fn = (
            (lambda: serial_embed(smiles_list, out_dir, native_kw))
            if self.cfg.equalize_stereo_confs
            else (lambda: RDKitConformerGenerator.genConformers(self, smiles_list, out_dir))
        )
        path = parallel_embed(
            smiles_list,
            out_dir,
            n_jobs=self.cfg.n_jobs,
            native_kwargs=native_kw,
            serial=serial_fn,
            pool=pool,
        )
        written = path.is_file() and path.stat().st_size > 0
        if not written and any(smiles_list):
            embeddable = sum(
                1
                for smi in smiles_list
                if isinstance(smi, str)
                and smi
                and (mol := Chem.MolFromSmiles(smi)) is not None
                and not self._filter_mol(smi, mol)
            )
            if embeddable >= 10:
                msg = (
                    f"conformer generation produced no output for {embeddable} "
                    f"embeddable molecule(s) in {out_dir}"
                )
                logger.error("%s; check scratch/TMPDIR space", msg)
                raise RuntimeError(f"{msg}; check scratch/TMPDIR space")
            logger.warning(
                "conformer generation produced no output for %d molecule(s); shape scores will be 0.0",
                sum(1 for smi in smiles_list if smi),
            )
        return str(path)


def build_reference(cfg: Config, out_path: Path) -> list[Chem.Mol]:
    """Build a deterministic pure-ETKDGv3 reference conformer bank via Taylor-Butina clustering.

    Step-by-step protocol:
    1. Parse ``cfg.reference_smiles``, canonicalize its tautomer (50-transform cap) if doing so
       preserves stereochemistry, and resolve the RMSD cutoff (PubChem3D ``RMSD_pred`` unless
       ``cfg.reference_rmsd`` overrides it).
    2. Embed ``cfg.reference_attempts`` unpruned (``pruneRmsThresh=-1``) pure ETKDGv3 conformers
       on 1 thread using ``REFERENCE_EMBED_SEED`` so cluster density reflects CSD torsion priors.
    3. Verify every embedded conformer's 3D stereochemistry via :func:`stereo_smiles` and discard
       any stereo-flipped embedding.
    4. Compute the exact symmetry-aware heavy-atom pairwise RMSD matrix
       (``rdMolAlign.GetAllConformerBestRMS``) and cluster with Taylor-Butina
       (``Butina.ClusterData(..., reordering=True)``) at the resolved RMSD cutoff.
    5. Keep the top ``min(K, n_clusters)`` largest-cluster centroids (strictly nested across all
       ``K`` and auto-shrinking for rigid queries) and write them to ``out_path``.
    """
    ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if ref_mol is None:
        raise RuntimeError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    expected_stereo = Chem.MolToSmiles(ref_mol)
    cutoff = resolve_reference_rmsd(ref_mol, cfg.reference_rmsd)
    cutoff_src = "RMSD_pred" if cfg.reference_rmsd is None else "explicit"

    # 1. Tautomer standardization (preserving query stereochemistry)
    work = Chem.Mol(ref_mol)
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(work)
            if canon is not None and Chem.MolToSmiles(canon) == expected_stereo:
                work = canon
        except Exception:
            pass

    # 2. Unpruned deterministic ETKDGv3 embedding
    embedded = Chem.AddHs(work)
    params = AllChem.ETKDGv3()
    params.randomSeed = REFERENCE_EMBED_SEED
    params.numThreads = 1
    params.pruneRmsThresh = -1.0
    conf_ids = list(
        AllChem.EmbedMultipleConfs(
            embedded, numConfs=int(cfg.reference_attempts), params=params
        )
    )
    if not conf_ids:
        raise RuntimeError(f"no conformers generated for reference {cfg.reference_smiles!r}")

    # 3. 3D stereochemistry verification
    retained: list[Chem.Mol] = []
    for cid in conf_ids:
        single = Chem.Mol(embedded, True)
        single.AddConformer(embedded.GetConformer(int(cid)), assignId=True)
        if stereo_smiles(single) == expected_stereo:
            retained.append(single)
    if len(retained) != len(conf_ids):
        logger.warning(
            "reference embedding dropped %d conformers not matching %s",
            len(conf_ids) - len(retained),
            expected_stereo,
        )
    if not retained:
        raise RuntimeError(
            f"none of {len(conf_ids)} reference conformers preserved stereochemistry {expected_stereo}"
        )

    # 4. Symmetry-aware heavy-atom pairwise RMSD + density-ranked Taylor-Butina clustering
    heavy_stack = Chem.RemoveHs(Chem.Mol(retained[0], True))
    for single in retained:
        heavy_single = Chem.RemoveHs(single)
        heavy_stack.AddConformer(heavy_single.GetConformer(0), assignId=True)
    n_ret = len(retained)
    if n_ret == 1:
        clusters: tuple[tuple[int, ...], ...] = ((0,),)
    else:
        dists = list(rdMolAlign.GetAllConformerBestRMS(heavy_stack, numThreads=1))
        clusters = Butina.ClusterData(dists, n_ret, cutoff, isDistData=True, reordering=True)

    # 5. Top-K largest-cluster centroids -> SDF
    kept = [int(cluster[0]) for cluster in clusters[: cfg.reference_conformers]]
    kept_sizes = [len(cluster) for cluster in clusters[: cfg.reference_conformers]]
    bank = [Chem.Mol(retained[idx]) for idx in kept]
    if len(bank) < cfg.reference_conformers:
        logger.warning(
            "reference bank auto-capped at %d available Butina clusters (cutoff=%.2f A [%s]; requested %d)",
            len(bank),
            cutoff,
            cutoff_src,
            cfg.reference_conformers,
        )
    write_sdf(out_path, bank)

    probes = [Chem.RemoveHs(Chem.Mol(m)) for m in bank]
    pair_rmsds = [
        _rmsd(probes[a], probes[b])
        for a in range(len(probes))
        for b in range(a + 1, len(probes))
    ]
    rmsd_span = (
        f"{min(pair_rmsds):.2f}-{max(pair_rmsds):.2f} A" if pair_rmsds else "single-pose"
    )
    coverage_pct = 100.0 * sum(kept_sizes) / n_ret
    logger.info(
        "reference bank (pure ETKDGv3 %s, cutoff=%.2f A [%s]): %d stereo-valid embedded -> "
        "%d Butina clusters, kept top %d (sizes=%s, %.1f%% pool coverage, pairwise RMSD %s)",
        REFERENCE_SELECTION,
        cutoff,
        cutoff_src,
        n_ret,
        len(clusters),
        len(bank),
        kept_sizes,
        coverage_pct,
        rmsd_span,
    )
    return bank
