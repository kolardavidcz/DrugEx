"""Pure ETKDGv3 conformer chemistry: parallel embedding, stereo policy, and Taylor-Butina reference bank."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.ML.Cluster import Butina

from _david.code.rl.config import Config
from _david.code.rl.parallel import (
    parallel_embed,
    resolve_workers,
    serial_embed,
    write_sdf,
)
from drugex.training.scorers.conformer_generators import RDKitConformerGenerator

logger = logging.getLogger(__name__)

# Pin protonate=False so neutral polyphenol queries (EGCG) are not deprotonated by Dimorphite-DL.
PROTONATE = False
CANONICALIZE_TAUTOMER = True
CONFORMER_ENGINE = "ETKDGv3"
REFERENCE_SELECTION = "butina_rmsd_pred"
# Disjoint from RDKitConformerGenerator's 0xc0ffee candidate seed and safe under seed * attempts < 2**31.
REFERENCE_EMBED_SEED = 1_000_003
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def pubchem3d_rmsd_cutoff(mol: Chem.Mol) -> float:
    """PubChem3D size/flexibility-scaled exclusion radius ``RMSD_pred`` (Bolton et al. 2011).

    Computes effective rotors ``er = N_R + N_NARA / 5`` and
    ``RMSD_pred = max(0.4, round_0.2(0.219 + 0.0099 * N_NHA + 0.040 * er))`` on heavy atoms,
    where ``N_NHA`` is heavy-atom count, ``N_R`` is strict rotatable bonds, and ``N_NARA`` is
    non-aromatic sp3-hybridized ring atoms (Bolton et al. 2011, J. Cheminform. 3:4 Eq. 5 &
    3:32 Eqs. 1–2; validated on 47,123 PDB ligands in Kim et al. 2013, J. Cheminform. 5:1).
    """
    heavy = Chem.RemoveHs(mol)
    nha = heavy.GetNumHeavyAtoms()
    rb = rdMolDescriptors.CalcNumRotatableBonds(heavy)
    nara = sum(
        1
        for atom in heavy.GetAtoms()
        if atom.IsInRing()
        and not atom.GetIsAromatic()
        and atom.GetHybridization() == Chem.HybridizationType.SP3
    )
    er = rb + nara / 5.0
    raw = 0.219 + 0.0099 * nha + 0.040 * er
    return round(max(0.4, round(raw / 0.2) * 0.2), 1)


def resolve_reference_rmsd(mol: Chem.Mol, configured_rmsd: float) -> float:
    """Resolve the reference-bank RMSD exclusion radius (``<= 0`` selects PubChem3D ``RMSD_pred``)."""
    return pubchem3d_rmsd_cutoff(mol) if configured_rmsd <= 0.0 else float(configured_rmsd)


def _stereo_key(mol: Chem.Mol) -> str | None:
    """Canonical isomeric SMILES recovered from 3D coordinates."""
    try:
        probe = Chem.Mol(mol)
        Chem.AssignStereochemistryFrom3D(probe)
        return Chem.MolToSmiles(Chem.RemoveHs(probe))
    except Exception:
        return None


def _rmsd(probe: Chem.Mol, other: Chem.Mol) -> float:
    """Symmetry-aware heavy-atom RMSD via RDKit ``GetBestRMS``."""
    return float(rdMolAlign.GetBestRMS(Chem.Mol(probe), Chem.Mol(other)))


class ETKDGConformerGenerator(RDKitConformerGenerator):
    """Pure ETKDGv3 conformer generator with parallel sharding and fail-fast empty-output guard."""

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
            timeout=cfg.timeout if timeout is None else timeout,
            protonate=PROTONATE,
            canonicalize_tautomer=CANONICALIZE_TAUTOMER,
            show_progress=False,
        )
        self.cfg = cfg
        self.last_embed_s: float = 0.0
        self.last_embed_stats: dict[str, Any] = {}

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
        embed_stats: dict[str, Any] = {}
        t_embed = time.perf_counter()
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
            stats_out=embed_stats,
            pool=pool,
        )
        self.last_embed_s = time.perf_counter() - t_embed
        self.last_embed_stats = embed_stats or {
            "workers_s": self.last_embed_s,
            "merge_s": 0.0,
            "cpu_s": self.last_embed_s,
            "shard_times": [self.last_embed_s],
            "n_workers": 1,
        }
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
    """Build a pure-ETKDGv3 reference conformer bank via density-ranked Taylor-Butina clustering.

    Embeds ``cfg.reference_attempts`` unpruned (``pruneRmsThresh=-1``) pure ETKDGv3 conformers
    deterministically on 1 thread so cluster sizes reflect the true CSD torsion-angle density,
    filters out any stereo-flipped embeddings, computes exact symmetry-aware heavy-atom pairwise
    RMSDs (``GetAllConformerBestRMS``), and clusters via Taylor-Butina (Butina 1999,
    ``reordering=True``) at PubChem3D's ``RMSD_pred`` cutoff (or ``cfg.reference_rmsd`` if ``> 0``).
    Taking the top ``min(K, n_clusters)`` largest-cluster centroids is strictly nested
    (``K = 1 ⊂ 4 ⊂ 8 ⊂ n_clusters``) and automatically shrinks rigid queries without ad-hoc guards.
    """
    ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if ref_mol is None:
        raise RuntimeError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    expected_stereo = Chem.MolToSmiles(ref_mol)
    cutoff = resolve_reference_rmsd(ref_mol, cfg.reference_rmsd)
    cutoff_src = "RMSD_pred" if cfg.reference_rmsd <= 0.0 else "explicit"

    work = Chem.Mol(ref_mol)
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _TAUTOMER_ENUMERATOR.Canonicalize(work)
            if canon is not None and Chem.MolToSmiles(canon) == expected_stereo:
                work = canon
        except Exception:
            pass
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

    retained: list[Chem.Mol] = []
    for cid in conf_ids:
        single = Chem.Mol(embedded, True)
        single.AddConformer(embedded.GetConformer(int(cid)), assignId=True)
        if _stereo_key(single) == expected_stereo:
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

    # Stack heavy-atom conformers into one Mol for C++ symmetry-aware pairwise RMSD lower triangle.
    heavy_stack = Chem.RemoveHs(Chem.Mol(retained[0], True))
    for single in retained:
        heavy_single = Chem.RemoveHs(single)
        heavy_stack.AddConformer(heavy_single.GetConformer(0), assignId=True)
    n_ret = len(retained)
    if n_ret == 1:
        clusters: tuple[tuple[int, ...], ...] = ((0,),)
        dists: list[float] = []
    else:
        dists = list(rdMolAlign.GetAllConformerBestRMS(heavy_stack, numThreads=1))
        clusters = Butina.ClusterData(dists, n_ret, cutoff, isDistData=True, reordering=True)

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
