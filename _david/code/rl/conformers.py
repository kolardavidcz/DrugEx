"""Pure ETKDGv3 conformer chemistry: parallel embedding, stereo policy, and greedy-RMSD reference bank."""

from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from _david.code.rl.config import Config
from _david.code.rl.parallel import (
    parallel_embed,
    read_sdf,
    resolve_workers,
    write_sdf,
)
from drugex.training.scorers.conformer_generators import RDKitConformerGenerator

logger = logging.getLogger(__name__)

# Pin protonate=False so neutral polyphenol queries (EGCG) are not deprotonated by Dimorphite-DL.
PROTONATE = False
CANONICALIZE_TAUTOMER = True
CONFORMER_ENGINE = "ETKDGv3"
REFERENCE_SELECTION = "greedy_rmsd"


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
        path = parallel_embed(
            smiles_list,
            out_dir,
            n_jobs=self.cfg.n_jobs,
            native_kwargs=self._native_kwargs(),
            serial=lambda: RDKitConformerGenerator.genConformers(self, smiles_list, out_dir),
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
    """Build the pure-ETKDGv3 reference conformer bank via greedy heavy-atom RMSD diversity."""
    ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if ref_mol is None:
        raise RuntimeError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    expected_stereo = Chem.MolToSmiles(ref_mol)

    generator = ETKDGConformerGenerator(cfg, max_conformers=cfg.reference_attempts, timeout=0)
    with tempfile.TemporaryDirectory() as tmp:
        records = read_sdf(Path(generator.genConformers([cfg.reference_smiles], tmp)))
    if not records:
        raise RuntimeError(f"no conformers generated for reference {cfg.reference_smiles!r}")

    retained = [mol for mol in records if _stereo_key(mol) == expected_stereo]
    if len(retained) != len(records):
        logger.warning(
            "reference embedding dropped %d conformers not matching %s",
            len(records) - len(retained),
            expected_stereo,
        )
    if not retained:
        raise RuntimeError(
            f"none of {len(records)} reference conformers preserved stereochemistry {expected_stereo}"
        )
    if len(retained) < cfg.reference_conformers:
        logger.warning(
            "reference embedding produced %d/%d distinct conformers (fewer than requested %d)",
            len(retained),
            cfg.reference_attempts,
            cfg.reference_conformers,
        )

    # Unbiased ETKDGv3 embedding order + greedy heavy-atom RMSD diversity (McNutt 2023).
    probes = [Chem.RemoveHs(Chem.Mol(mol)) for mol in retained]
    kept = [0]
    for idx in range(1, len(retained)):
        if len(kept) >= cfg.reference_conformers:
            break
        if all(_rmsd(probes[idx], probes[k]) > cfg.reference_rmsd for k in kept):
            kept.append(idx)

    bank = [Chem.Mol(retained[idx]) for idx in kept]
    if len(bank) < cfg.reference_conformers:
        logger.warning(
            "reference bank capped at %d available conformers (> %.2f A RMSD; requested %d)",
            len(bank),
            cfg.reference_rmsd,
            cfg.reference_conformers,
        )
    write_sdf(out_path, bank)
    pair_rmsds = [
        _rmsd(probes[kept[a]], probes[kept[b]])
        for a in range(len(kept))
        for b in range(a + 1, len(kept))
    ]
    rmsd_span = (
        f"{min(pair_rmsds):.2f}-{max(pair_rmsds):.2f} A" if pair_rmsds else "single-pose"
    )
    logger.info(
        "reference bank (pure ETKDGv3 greedy_rmsd): %d stereo-valid embedded, %d kept at RMSD > %.2f A "
        "(pairwise heavy-atom RMSD %s)",
        len(retained),
        len(bank),
        cfg.reference_rmsd,
        rmsd_span,
    )
    return bank
