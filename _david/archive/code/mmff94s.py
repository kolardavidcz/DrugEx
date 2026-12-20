"""Archived MMFF94s conformer relaxation and Rule-B reference selection (retired 2026-12-18).

Preserved for reproducing historical ``minimize=True`` RL runs (via ``tools/score_arms.py`` and
``analysis/report.py``) and existing conformer/basin micro-studies. Active DrugEx RL runs use pure
``ETKDGv3`` with Vázquez (2024) ``QENS`` reference-bank selection in :mod:`_david.code.rl.conformers`.
"""

from __future__ import annotations

import logging
import math
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from _david.code.rl.config import Config
from _david.code.rl.infra.parallel import (
    map_tasks,
    pool_can_run,
    read_sdf,
    resolve_workers,
    write_sdf,
)
from _david.code.rl.scorers.conformers import (
    ETKDGConformerGenerator,
    _rmsd,
)
from _david.code.rl.scorers.conformers import (
    stereo_smiles as _stereo_key,
)

logger = logging.getLogger(__name__)

FORCE_FIELD = "MMFF94s"
DEFAULT_DIELECTRIC = 78.4
DEFAULT_DIELECTRIC_MODEL = 1
DEFAULT_MAX_ITERATIONS = 500


@dataclass(frozen=True)
class _RelaxParams:
    """Picklable MMFF94s relaxation parameters for multiprocessing workers."""

    dielectric: float = DEFAULT_DIELECTRIC
    dielectric_model: int = DEFAULT_DIELECTRIC_MODEL
    max_iterations: int = DEFAULT_MAX_ITERATIONS


def _mmff_attr(cfg: Any, name: str, default: Any) -> Any:
    """Read optional MMFF94s attribute from ``cfg`` (supports legacy configs and live ``Config``)."""
    return getattr(cfg, name, default) if cfg is not None else default


def _force_field(
    mol: Chem.Mol,
    cfg: Any = None,
    *,
    dielectric: float | None = None,
    dielectric_model: int | None = None,
) -> Any:
    """Return an MMFF94s force field for ``mol``, or ``None`` if unparameterized."""
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        return None
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=FORCE_FIELD)
    if props is None:
        return None
    diel = float(_mmff_attr(cfg, "dielectric", DEFAULT_DIELECTRIC) if dielectric is None else dielectric)
    model = int(
        _mmff_attr(cfg, "dielectric_model", DEFAULT_DIELECTRIC_MODEL)
        if dielectric_model is None
        else dielectric_model
    )
    props.SetMMFFDielectricConstant(diel)
    props.SetMMFFDielectricModel(model)
    return AllChem.MMFFGetMoleculeForceField(mol, props)


def single_point_energy(
    mol: Chem.Mol,
    cfg: Any = None,
    *,
    dielectric: float | None = None,
    dielectric_model: int | None = None,
) -> float:
    """MMFF94s single-point energy in kcal/mol, or ``inf`` when unparameterized/invalid."""
    field = _force_field(mol, cfg, dielectric=dielectric, dielectric_model=dielectric_model)
    if field is None:
        return math.inf
    try:
        energy = float(field.CalcEnergy())
    except RuntimeError:
        return math.inf
    return energy if math.isfinite(energy) else math.inf


def _relax(task: tuple[Chem.Mol, Any, bool]) -> tuple[Chem.Mol | None, str]:
    """Minimize one conformer with MMFF94s; verify stereo preservation only when ``strict_stereo``."""
    record, cfg, strict_stereo = task
    try:
        mol = Chem.Mol(record)
        field = _force_field(mol, cfg)
        if field is None:
            return record, "unparameterized"
        max_iters = int(_mmff_attr(cfg, "max_iterations", DEFAULT_MAX_ITERATIONS))
        try:
            status = int(field.Minimize(maxIts=max_iters))
            energy = float(field.CalcEnergy())
        except RuntimeError:
            return None, "solver_raised"
        if not math.isfinite(energy):
            return None, "non_finite_energy"

        mol.SetDoubleProp("Energy", energy)
        mol.SetIntProp("MinimizeStatus", status)

        if strict_stereo:
            before, after = _stereo_key(record), _stereo_key(mol)
            if before is None or after is None:
                return None, "stereo_uncheckable"
            if before != after:
                return None, "stereo_changed"

        return mol, "converged" if status == 0 else "unconverged"
    except Exception as error:
        logger.debug("relaxation raised for one conformer: %s", error)
        return record, "relax_raised"


def _relax_timed(task: tuple[Chem.Mol, Any, bool]) -> tuple[Chem.Mol | None, str, float]:
    """Worker wrapper returning ``(mol, reason, elapsed_s)`` without altering ``_relax``."""
    t0 = time.perf_counter()
    mol, reason = _relax(task)
    return mol, reason, time.perf_counter() - t0


def _molecule_of(mol: Chem.Mol) -> str:
    """Prefix ``mol_<idx>`` of DrugEx's ``mol_<idx>+<isomer_idx>`` SDF record name."""
    return mol.GetProp("_Name").split("+")[0] if mol.HasProp("_Name") else "?"


def relax_sdf(
    path: Path,
    cfg: Any,
    *,
    strict_stereo: bool = False,
    stats_out: dict[str, float] | None = None,
    pool: Any = None,
    dielectric: float | None = None,
    dielectric_model: int | None = None,
    max_iterations: int | None = None,
) -> tuple[list[Chem.Mol], Counter[str]]:
    """Minimize all conformers in ``path`` in place; return ``(kept_mols, reason_counts)``."""
    t_read = time.perf_counter()
    records = read_sdf(path)
    read_s = time.perf_counter() - t_read
    if not records:
        if stats_out is not None:
            stats_out.update(
                {
                    "read_s": read_s,
                    "workers_s": 0.0,
                    "write_s": 0.0,
                    "cpu_s": 0.0,
                    "conf_max_s": 0.0,
                }
            )
        return [], Counter()

    params = _RelaxParams(
        dielectric=float(
            _mmff_attr(cfg, "dielectric", DEFAULT_DIELECTRIC) if dielectric is None else dielectric
        ),
        dielectric_model=int(
            _mmff_attr(cfg, "dielectric_model", DEFAULT_DIELECTRIC_MODEL)
            if dielectric_model is None
            else dielectric_model
        ),
        max_iterations=int(
            _mmff_attr(cfg, "max_iterations", DEFAULT_MAX_ITERATIONS)
            if max_iterations is None
            else max_iterations
        ),
    )

    embedded, names = len(records), {_molecule_of(mol) for mol in records}
    n_jobs = int(_mmff_attr(cfg, "n_jobs", -1))
    count = resolve_workers(n_jobs)
    t_work = time.perf_counter()
    if pool is not None or pool_can_run(count, len(records), min_items=32):
        order = [
            i for i, _ in sorted(enumerate(records), key=lambda pair: pair[1].GetNumAtoms(), reverse=True)
        ]
        cs = max(1, min(16, len(records) // (max(count, 1) * 16)))
        mapped = map_tasks(
            _relax_timed,
            [(records[i], params, strict_stereo) for i in order],
            n_jobs,
            pool=pool,
            chunksize=cs,
        )
        results: list[tuple[Chem.Mol | None, str, float]] = [(None, "", 0.0)] * len(records)
        for orig_i, res in zip(order, mapped, strict=True):
            results[orig_i] = res
    else:
        results = [_relax_timed((mol, params, strict_stereo)) for mol in records]
    workers_s = time.perf_counter() - t_work
    del records

    kept = [mol for mol, _, _ in results if mol is not None]
    reasons = Counter(reason for _, reason, _ in results)
    cpu_s = sum(dt for _, _, dt in results)
    conf_max_s = max((dt for _, _, dt in results), default=0.0)

    t_write = time.perf_counter()
    unwritable = write_sdf(path, kept)
    write_s = time.perf_counter() - t_write
    if unwritable:
        reasons["unwritable"] += unwritable

    if stats_out is not None:
        stats_out.update(
            {
                "read_s": read_s,
                "workers_s": workers_s,
                "write_s": write_s,
                "cpu_s": cpu_s,
                "conf_max_s": conf_max_s,
            }
        )

    if len(kept) != embedded:
        orphaned = names - {_molecule_of(mol) for mol in kept}
        detail = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
        logger.warning(
            "relaxation dropped %d/%d conformers (%s); %d molecules left with none",
            embedded - len(kept),
            embedded,
            detail,
            len(orphaned),
        )
        if not kept and len(names) >= 10:
            raise RuntimeError(
                f"relaxation dropped all {embedded} conformers across {len(names)} molecules ({dict(reasons)})"
            )
    elif reasons["unparameterized"]:
        logger.warning(
            "%d/%d conformers had no %s parameters and were left unrelaxed",
            reasons["unparameterized"],
            embedded,
            FORCE_FIELD,
        )
    return kept, reasons


class RelaxingConformerGenerator(ETKDGConformerGenerator):
    """Archived ETKDGv3 conformer generator with optional MMFF94s relaxation."""

    def __init__(
        self,
        cfg: Config,
        max_conformers: int | None = None,
        timeout: int | None = None,
        strict_stereo: bool = False,
        *,
        minimize: bool | None = None,
        dielectric: float | None = None,
        dielectric_model: int | None = None,
        max_iterations: int | None = None,
    ) -> None:
        super().__init__(cfg, max_conformers=max_conformers, timeout=timeout)
        self.strict_stereo = bool(strict_stereo)
        self.minimize = bool(_mmff_attr(cfg, "minimize", True) if minimize is None else minimize)
        self.dielectric = float(
            _mmff_attr(cfg, "dielectric", DEFAULT_DIELECTRIC) if dielectric is None else dielectric
        )
        self.dielectric_model = int(
            _mmff_attr(cfg, "dielectric_model", DEFAULT_DIELECTRIC_MODEL)
            if dielectric_model is None
            else dielectric_model
        )
        self.max_iterations = int(
            _mmff_attr(cfg, "max_iterations", DEFAULT_MAX_ITERATIONS)
            if max_iterations is None
            else max_iterations
        )
        self.relaxation_counts: Counter[str] = Counter()
        self.last_relax_s: float = 0.0
        self.last_relax_stats: dict[str, float] = {}

    def genConformers(
        self, smiles_list: list[str], out_dir: str | Path, *, pool: Any = None
    ) -> str:
        """Generate conformers into ``out_dir``, relaxing with MMFF94s when ``self.minimize``."""
        path_str = super().genConformers(smiles_list, out_dir, pool=pool)
        path = Path(path_str)
        self.last_relax_s = 0.0
        self.last_relax_stats = {
            "read_s": 0.0,
            "workers_s": 0.0,
            "write_s": 0.0,
            "cpu_s": 0.0,
            "conf_max_s": 0.0,
        }
        written = path.is_file() and path.stat().st_size > 0
        if written and self.minimize:
            relax_stats: dict[str, float] = {}
            t_relax = time.perf_counter()
            _, reasons = relax_sdf(
                path,
                self.cfg,
                strict_stereo=self.strict_stereo,
                stats_out=relax_stats,
                pool=pool,
                dielectric=self.dielectric,
                dielectric_model=self.dielectric_model,
                max_iterations=self.max_iterations,
            )
            self.last_relax_s = time.perf_counter() - t_relax
            self.last_relax_stats = relax_stats
            self.relaxation_counts.update(reasons)
        return str(path)


def build_reference_rule_b(
    cfg: Config,
    out_path: Path,
    *,
    minimize: bool = True,
    dielectric: float = DEFAULT_DIELECTRIC,
    dielectric_model: int = DEFAULT_DIELECTRIC_MODEL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> list[Chem.Mol]:
    """Archived Rule-B reference bank: ascending MMFF94s energy + greedy RMSD pruning."""
    ref_mol = Chem.MolFromSmiles(cfg.reference_smiles)
    if ref_mol is None:
        raise RuntimeError(f"reference_smiles does not parse: {cfg.reference_smiles!r}")
    expected_stereo = Chem.MolToSmiles(ref_mol)

    generator = RelaxingConformerGenerator(
        cfg,
        max_conformers=cfg.reference_attempts,
        timeout=0,
        strict_stereo=True,
        minimize=minimize,
        dielectric=dielectric,
        dielectric_model=dielectric_model,
        max_iterations=max_iterations,
    )
    with tempfile.TemporaryDirectory() as tmp:
        records = read_sdf(Path(generator.genConformers([cfg.reference_smiles], tmp)))
    if not records:
        raise RuntimeError(f"no conformers generated for reference {cfg.reference_smiles!r}")

    retained = [mol for mol in records if _stereo_key(mol) == expected_stereo]
    if not retained:
        raise RuntimeError(
            f"none of {len(records)} reference conformers preserved stereochemistry {expected_stereo}"
        )

    ranked = sorted(
        (
            (single_point_energy(mol, dielectric=dielectric, dielectric_model=dielectric_model), mol)
            for mol in retained
        ),
        key=lambda r: r[0],
    )
    if not math.isfinite(ranked[0][0]):
        raise RuntimeError("no reference conformer could be assigned a finite MMFF94s energy")

    probes = [Chem.RemoveHs(Chem.Mol(mol)) for _, mol in ranked]
    kept = [0]
    for idx in range(1, len(ranked)):
        if len(kept) >= cfg.reference_conformers:
            break
        if all(_rmsd(probes[idx], probes[k]) > cfg.reference_rmsd for k in kept):
            kept.append(idx)

    bank: list[Chem.Mol] = []
    for idx in kept:
        energy, mol = ranked[idx]
        mol.SetDoubleProp("Energy", energy)
        bank.append(mol)
    write_sdf(out_path, bank)
    return bank
