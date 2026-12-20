"""Controlled conformer-protocol ablation: CONFORGE (RTOR) vs. RDKit MMFF94s (D=78.4) vs. NoEstat.

Evaluates a 5-arm identifiable factorial design on the real thesis chemical space (EGCG,
curated wet-lab human NMNAT2 EGCG-analog actives/inactives from Tribble 2024 / WO2024170772A1 /
Cuřínová 2026, DrugEx RL candidates, and DrugEx prior baseline):

1. ``current``             RDKit ETKDGv3 + MMFF94s (D=78.4, m=1)        [production baseline]
2. ``noestat``             RDKit ETKDGv3 + MMFF94s NoEstat              [isolates Coulomb]
3. ``conforge_noestat``    CDPKit CONFORGE + MMFF94S_RTOR_NO_ESTAT      [Seidel 2023 default]
4. ``conforge_d78.4``      CDPKit CONFORGE + MMFF94S_RTOR (D=78.4, m=1) [isolates RTOR + D=78.4]
5. ``conforge_stock_d78.4`` CDPKit CONFORGE + stock MMFF94S (D=78.4)    [isolates search vs RTOR]

All five arms receive identical tautomer-canonicalized, stereoisomer-enumerated inputs
(``max_isomers=4``), build matched Rule-B EGCG reference banks (``K=4``, ``RMSD > 0.5 A``),
and score identical ``rdShapeAlign`` TanimotoCombo overlays (``opt_param=0.5``,
``color_ff="default"``) against BOTH each arm's own EGCG bank (matched protocol) AND
``current``'s EGCG bank (fixed-reference control).

Usage::

    python -m _david.code.micro_studies.conformer.protocol_ablation --build-cohort _david/data/cache/references/ablation_cohort.tsv
    python -m _david.code.micro_studies.conformer.protocol_ablation --cohort _david/data/cache/references/ablation_cohort.tsv --tag smoke --set limit=15
    python -m _david.code.micro_studies.conformer.protocol_ablation --analyze-only _david/studies/conformer/<run_dir>
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdMolAlign, rdMolDescriptors, rdMolTransforms, rdShapeAlign

from _david.code.micro_studies.conformer.cross_study import _cross_isomers, _embed_ids
from _david.code.micro_studies.conformer.study import CANDIDATE_OFFSET, SEEDS
from _david.code.rl.config import EGCG, PROJECT_ROOT, parse_dataclass_overrides
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import stereo_smiles as _stereo_key
from drugex.training.scorers.parallel import pool_context
from drugex.training.scorers.rocs_rdkit import (
    _AXIS_SIGN_FLIPS,
    _annotate_color_features,
    _canonicalize_conformer_inplace,
    _flip_conformer,
)

logger = logging.getLogger(__name__)

#: Canonical 5-arm identifiable protocol table.
ARM_SPECS: dict[str, dict[str, Any]] = {
    "current": {
        "engine": "rdkit",
        "ff": "MMFF94s",
        "dielectric": 78.4,
        "dielectric_model": 1,
        "no_estat": False,
        "label": "RDKit MMFF94s (D=78.4)",
    },
    "noestat": {
        "engine": "rdkit",
        "ff": "MMFF94s",
        "dielectric": 78.4,
        "dielectric_model": 1,
        "no_estat": True,
        "label": "RDKit MMFF94s (NoEstat)",
    },
    "conforge_noestat": {
        "engine": "conforge",
        "ff": "MMFF94S_RTOR_NO_ESTAT",
        "dielectric": 78.4,
        "dielectric_model": 1,
        "no_estat": True,
        "label": "CONFORGE RTOR (NoEstat)",
    },
    "conforge_d78.4": {
        "engine": "conforge",
        "ff": "MMFF94S_RTOR",
        "dielectric": 78.4,
        "dielectric_model": 1,
        "no_estat": False,
        "label": "CONFORGE RTOR (D=78.4)",
    },
    "conforge_stock_d78.4": {
        "engine": "conforge",
        "ff": "MMFF94S",
        "dielectric": 78.4,
        "dielectric_model": 1,
        "no_estat": False,
        "label": "CONFORGE Stock MMFF94s (D=78.4)",
    },
}

DEFAULT_ARMS: tuple[str, ...] = (
    "current",
    "noestat",
    "conforge_noestat",
    "conforge_d78.4",
    "conforge_stock_d78.4",
)

MOTIF_SMARTS: dict[str, str] = {
    "has_n_aryl_amide": "[c;a]-[NH1,NH0]-[C](=[O])",
    "has_aryl_n5het": "[c;a]-[n;r5]",
    "has_aryl_ester": "[c;a]-[O]-[C](=[O])",
    "has_aryl_sulfonamide": "[c;a]-[S](=[O])(=[O])-[N]",
    "has_aryl_nitro": "[c;a]-[N+](=O)[O-]",
    "has_biaryl": "[c;a]-[c;a]",
    "has_catechol_pyrogallol": "c1ccc(O)c(O)c1",
}

_DIHEDRAL_PATTERNS: dict[str, str] = {
    "n_aryl_amide": "[c;a]:[c;a]-[NX3;H1,H0]-[CX3](=[OX1])",
    "aryl_n5het": "[c;a]:[c;a]-[n;r5]:[c,n;r5]",
    "biaryl": "[c;a]:[c;a]-[c;a]:[c;a]",
}
_CATECHOL_OH_SMARTS = "[OX2H1]-[c;a]:[c;a]-[OX2H1]"


@dataclass(frozen=True)
class AblationConfig:
    """Immutable configuration for one conformer-protocol ablation run."""

    name: str = "conforge_vs_current_vs_noestat"
    arms: tuple[str, ...] = DEFAULT_ARMS

    # Conformer protocol — pinned to _david/code/config.py defaults
    reference_smiles: str = EGCG
    reference_attempts: int = 200
    reference_conformers: int = 4
    reference_rmsd: float = 0.5
    max_conformers: int = 20
    max_isomers: int = 4
    max_iterations: int = 500
    prune_rms: float = 0.5
    timeout: int = 30  # seconds per isomer (RDKit s, CONFORGE ms = timeout*1000)

    # CONFORGE systematic/stochastic settings (Seidel 2023 Best-style)
    conforge_energy_window: float = 15.0
    conforge_sample_tol: bool = True

    # ROCS scoring — pinned to _david/code/config.py defaults
    alignment_shape_weight: float = 0.5
    color_ff: str = "default"

    # Seeds (identical disjoint prime convention as conformer/study.py)
    reference_seed: int = SEEDS[0]
    egcg_repeats: int = 10

    # Execution
    limit: int = 0  # >0 keeps a stratified subset for fast local smoke verification
    n_jobs: int = -1
    output_root: Path = PROJECT_ROOT / "_david" / "studies" / "conformer"

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("arms must be non-empty")
        unknown = [a for a in self.arms if a not in ARM_SPECS]
        if unknown:
            raise ValueError(f"unknown arm(s) {unknown}; valid: {sorted(ARM_SPECS)}")
        if "current" not in self.arms:
            raise ValueError("arms must include 'current' as the baseline & fixed reference")
        if self.reference_conformers < 1 or self.max_conformers < 1:
            raise ValueError("reference_conformers and max_conformers must be >= 1")
        if not 0.0 <= self.alignment_shape_weight <= 1.0:
            raise ValueError("alignment_shape_weight must lie in [0, 1]")


# ---------------------------------------------------------------------------
# Cohort manifest builder (frozen, deduplicated, motif-annotated)
# ---------------------------------------------------------------------------


def _canonical_smiles(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def build_cohort_manifest(
    out_path: Path,
    *,
    nmnat2_path: Path = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv",
    rl_path: Path = PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "rl_cross_sample_input.tsv",
    prior_path: Path = PROJECT_ROOT
    / "_david"
    / "studies"
    / "conformer"
    / "20261117_2219_prior1000_cross_rule_b"
    / "molecules.tsv",
) -> pd.DataFrame:
    """Compile the deduplicated 3-cohort ablation manifest with NMNAT2 bioactivity and motif flags."""
    bio_df = pd.read_csv(nmnat2_path, sep="\t")
    if "is_tested" in bio_df.columns:
        bio_df = bio_df[bio_df["is_tested"] == 1].copy()
    rl_df = pd.read_csv(rl_path, sep="\t")
    prior_df = pd.read_csv(prior_path, sep="\t")

    bio_map: dict[str, dict[str, Any]] = {}
    for row in bio_df.to_dict(orient="records"):
        can = _canonical_smiles(str(row["canonical_smiles"]))
        if can:
            bio_map[can] = row

    rl_map: dict[str, dict[str, Any]] = {}
    for row in rl_df.to_dict(orient="records"):
        can = _canonical_smiles(str(row["canonical_smiles"]))
        if can and can not in rl_map:
            rl_map[can] = row

    prior_set: set[str] = set()
    for smi in prior_df["canonical_smiles"]:
        can = _canonical_smiles(str(smi))
        if can:
            prior_set.add(can)

    all_smiles = sorted(set(bio_map) | set(rl_map) | prior_set)
    pats = {k: Chem.MolFromSmarts(v) for k, v in MOTIF_SMARTS.items()}
    egcg_can = _canonical_smiles(EGCG)
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    egcg_fp = mgen.GetFingerprint(Chem.MolFromSmiles(EGCG))

    records: list[dict[str, Any]] = []
    for idx, smi in enumerate(all_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        b_row = bio_map.get(smi)
        r_row = rl_map.get(smi)
        in_p = int(smi in prior_set)
        fp = mgen.GetFingerprint(mol)
        rec: dict[str, Any] = {
            "mol_idx": idx,
            "canonical_smiles": smi,
            "is_egcg": int(smi == egcg_can),
            "in_nmnat2": int(b_row is not None),
            "in_rl": int(r_row is not None),
            "in_prior": in_p,
            "nmnat2_id": b_row["compound_id"] if b_row else "",
            "active_primary": int(b_row["is_active"]) if b_row else -1,
            "active_potent": int(b_row["is_potent_500nM"]) if b_row else -1,
            "rl_source_arm": r_row["source_arm"] if r_row else "",
            "rl_in_top250": int(r_row["in_top250"]) if r_row else 0,
            "rl_in_rand500": int(r_row["in_rand500"]) if r_row else 0,
            "hac": int(mol.GetNumHeavyAtoms()),
            "rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "ecfp4_to_egcg": round(float(DataStructs.TanimotoSimilarity(fp, egcg_fp)), 5),
        }
        for key, pat in pats.items():
            rec[key] = int(mol.HasSubstructMatch(pat))
        records.append(rec)

    frame = pd.DataFrame(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, sep="\t", index=False)
    logger.info(
        "wrote cohort manifest (%d unique molecules: NMNAT2=%d, RL=%d, Prior=%d) to %s",
        len(frame),
        int(frame["in_nmnat2"].sum()),
        int(frame["in_rl"].sum()),
        int(frame["in_prior"].sum()),
        out_path,
    )
    return frame


def _stratified_subset(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Pick a deterministic stratified slice covering EGCG, wet-lab actives/inactives, RL motifs, and Prior."""
    if limit <= 0 or limit >= len(df):
        return df.reset_index(drop=True)
    picks: list[int] = []
    seen: set[int] = set()

    def _take(mask: pd.Series, k: int) -> None:
        for i in df.index[mask]:
            if i not in seen and len(picks) < limit:
                seen.add(int(i))
                picks.append(int(i))
                k -= 1
                if k <= 0:
                    break

    _take(df["is_egcg"] == 1, 1)
    q = max(1, (limit - 1) // 4)
    _take((df["in_rl"] == 1) & (df["has_n_aryl_amide"] == 1), q)
    _take((df["in_rl"] == 1) & (df["has_catechol_pyrogallol"] == 1), q)
    if "in_nmnat2" in df.columns:
        _take((df["in_nmnat2"] == 1) & (df["active_potent"] == 1), max(1, q // 2))
        _take((df["in_nmnat2"] == 1) & (df["active_primary"] == 0), max(1, q // 2))
    elif "in_chembl" in df.columns:
        _take((df["in_chembl"] == 1) & (df["active_1uM"] == 1), max(1, q // 2))
        _take((df["in_chembl"] == 1) & (df["active_10uM"] == 0), max(1, q // 2))
    _take(df["in_prior"] == 1, limit)
    _take(pd.Series(True, index=df.index), limit)
    return df.loc[sorted(picks)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Conformer generation engines (RDKit ETKDGv3 + MMFF94s; CDPKit CONFORGE)
# ---------------------------------------------------------------------------


def _require_cdpkit() -> tuple[Any, Any, Any]:
    """Import CDPL lazily so RDKit-only unit tests run without CDPKit installed."""
    try:
        import CDPL.Base as CBase
        import CDPL.Chem as CChem
        import CDPL.ConfGen as ConfGen
    except ImportError as exc:
        raise RuntimeError(
            "CDPKit (CDPL) is required for conforge_* arms. Install `cdpkit` or set "
            "PYTHONPATH to the unpacked cdpkit wheel directory."
        ) from exc
    return CBase, CChem, ConfGen


def _rdkit_mmff_field(mol: Chem.Mol, spec: dict[str, Any]) -> Any:
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        return None
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=spec["ff"])
    if props is None:
        return None
    props.SetMMFFDielectricConstant(float(spec["dielectric"]))
    props.SetMMFFDielectricModel(int(spec["dielectric_model"]))
    if spec["no_estat"]:
        props.SetMMFFEleTerm(False)
    return AllChem.MMFFGetMoleculeForceField(mol, props)


def _rdkit_generate_isomers(
    isomers: list[Chem.Mol],
    spec: dict[str, Any],
    *,
    max_confs: int,
    seed: int,
    prune_rms: float,
    max_iterations: int,
    timeout: int,
    strict_stereo: bool = False,
) -> tuple[list[Chem.Mol], int, int]:
    """Embed with ETKDGv3 and relax with MMFF94s (or NoEstat) across explicit stereoisomers."""
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.pruneRmsThresh = float(prune_rms)
    if timeout > 0:
        params.timeout = int(timeout)

    out: list[Chem.Mol] = []
    n_timeouts = 0
    n_unparam = 0
    for iso in isomers:
        working = Chem.Mol(iso)
        expected = _stereo_key(working) if strict_stereo else None
        ids, timed_out = _embed_ids(working, max_confs, params)
        if timed_out and not ids:
            n_timeouts += 1
        for cid in ids:
            conf_mol = Chem.Mol(working, confId=int(cid))
            field = _rdkit_mmff_field(conf_mol, spec)
            if field is None:
                n_unparam += 1
                conf_mol.SetDoubleProp("Energy", math.inf)
                if not strict_stereo or _stereo_key(conf_mol) == expected:
                    out.append(conf_mol)
                continue
            try:
                field.Minimize(maxIts=max_iterations)
                energy = float(field.CalcEnergy())
            except RuntimeError:
                continue
            if not math.isfinite(energy):
                continue
            if strict_stereo and _stereo_key(conf_mol) != expected:
                continue
            conf_mol.SetDoubleProp("Energy", energy)
            out.append(conf_mol)
    return out, n_timeouts, n_unparam


def _conforge_generate_isomers(
    isomers: list[Chem.Mol],
    spec: dict[str, Any],
    *,
    max_confs: int,
    min_rmsd: float,
    energy_window: float,
    sample_tol: bool,
    timeout: int,
    strict_stereo: bool = False,
) -> tuple[list[Chem.Mol], int, int]:
    """Generate conformers per explicit stereoisomer with CDPKit CONFORGE and bridge to RDKit."""
    CBase, CChem, ConfGen = _require_cdpkit()
    ff_enum = getattr(ConfGen.ForceFieldType, spec["ff"])

    out: list[Chem.Mol] = []
    n_timeouts = 0
    n_failed = 0
    for iso in isomers:
        expected = _stereo_key(iso) if strict_stereo else None
        iso_smi = Chem.MolToSmiles(Chem.RemoveHs(iso), isomericSmiles=True)

        cmol = CChem.BasicMolecule()
        if not CChem.parseSMILES(iso_smi, cmol):
            n_failed += 1
            continue
        ConfGen.prepareForConformerGeneration(cmol)
        cg = ConfGen.ConformerGenerator()
        s = cg.settings
        s.forceFieldTypeSystematic = ff_enum
        s.forceFieldTypeStochastic = ff_enum
        s.dielectricConstant = float(spec["dielectric"])
        s.distanceExponent = float(spec["dielectric_model"])
        s.maxNumOutputConformers = int(max_confs)
        s.minRMSD = float(min_rmsd)
        s.energyWindow = float(energy_window)
        s.sampleAngleToleranceRanges = bool(sample_tol)
        if timeout > 0:
            s.timeout = int(timeout) * 1000

        status = int(cg.generate(cmol))
        if status == int(ConfGen.ReturnCode.TIMEOUT):
            n_timeouts += 1
        n_gen = int(cg.getNumConformers())
        if n_gen == 0:
            n_failed += 1
            continue

        for i in range(n_gen):
            cd = cg.getConformer(i)
            energy = float(cd.getEnergy())
            CChem.set3DCoordinates(cmol, cd)
            oss = CBase.StringIOStream()
            writer = CChem.SDFMolecularGraphWriter(oss)
            CChem.setMultiConfExportParameter(writer, False)
            writer.write(cmol)
            writer.close()
            rdmol = Chem.MolFromMolBlock(oss.getvalue(), removeHs=False, sanitize=True)
            if rdmol is None:
                continue
            if strict_stereo and _stereo_key(rdmol) != expected:
                continue
            rdmol.SetDoubleProp("Energy", energy if math.isfinite(energy) else math.inf)
            out.append(rdmol)
    return out, n_timeouts, n_failed


def generate_conformers(
    smiles: str,
    arm: str,
    cfg: AblationConfig,
    *,
    max_confs: int,
    seed: int,
    strict_stereo: bool = False,
) -> tuple[list[Chem.Mol], int, int, int]:
    """Generate conformers for ``smiles`` under ``arm`` with matched stereoisomer enumeration."""
    spec = ARM_SPECS[arm]
    isomers = _cross_isomers(smiles, cfg.max_isomers)
    if spec["engine"] == "rdkit":
        mols, timeouts, unparam = _rdkit_generate_isomers(
            isomers,
            spec,
            max_confs=max_confs,
            seed=seed,
            prune_rms=cfg.prune_rms,
            max_iterations=cfg.max_iterations,
            timeout=cfg.timeout,
            strict_stereo=strict_stereo,
        )
        return mols, len(isomers), timeouts, unparam
    mols, timeouts, failed = _conforge_generate_isomers(
        isomers,
        spec,
        max_confs=max_confs,
        min_rmsd=cfg.prune_rms,
        energy_window=cfg.conforge_energy_window,
        sample_tol=cfg.conforge_sample_tol,
        timeout=cfg.timeout,
        strict_stereo=strict_stereo,
    )
    return mols, len(isomers), timeouts, failed


# ---------------------------------------------------------------------------
# Rule-B reference bank, physical geometry diagnostics, and rdShapeAlign seam
# ---------------------------------------------------------------------------


def select_rule_b_bank(mols: list[Chem.Mol], cap: int, rmsd_cutoff: float) -> list[Chem.Mol]:
    """Ascending-energy greedy selection keeping heavy-atom ``GetBestRMS > rmsd_cutoff``."""
    if not mols:
        return []
    ranked = sorted(
        mols,
        key=lambda m: m.GetDoubleProp("Energy") if m.HasProp("Energy") else math.inf,
    )
    probes = [Chem.RemoveHs(Chem.Mol(m)) for m in ranked]
    kept = [0]
    for i in range(1, len(ranked)):
        if len(kept) >= cap:
            break
        if all(
            float(rdMolAlign.GetBestRMS(Chem.Mol(probes[i]), Chem.Mol(probes[k]))) > rmsd_cutoff
            for k in kept
        ):
            kept.append(i)
    return [Chem.Mol(ranked[i]) for i in kept]


def _prepare_ref_shapes(bank: list[Chem.Mol], color_ff: str) -> list[Any]:
    opts = rdShapeAlign.ShapeInputOptions()
    prepared: list[Any] = []
    for raw in bank:
        mol = Chem.Mol(raw)
        if color_ff != "default" and not mol.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
            _annotate_color_features(mol, color_ff=color_ff)
        cid = mol.GetConformer().GetId()
        _canonicalize_conformer_inplace(mol, cid)
        prepared.append(rdShapeAlign.PrepareConformer(mol, cid, opts))
    return prepared


def score_against_banks(
    candidates: list[Chem.Mol],
    banks: dict[str, list[Any]],
    *,
    opt_param: float,
    color_ff: str,
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Return ``(scores_by_bank, timings_by_bank)`` where timings are ``(wall_s, cpu_s)``."""
    if not candidates:
        return (
            {name: (0.0, 0.0) for name in banks},
            {name: (0.0, 0.0) for name in banks},
        )

    opts = rdShapeAlign.ShapeInputOptions()
    tp0, cp0 = time.perf_counter(), time.process_time()
    flipped: list[tuple[Chem.Mol, int]] = []
    for raw in candidates:
        mol = Chem.Mol(raw)
        if color_ff != "default" and not mol.HasProp("PUBCHEM_PHARMACOPHORE_FEATURES"):
            _annotate_color_features(mol, color_ff=color_ff)
        cid = mol.GetConformer().GetId()
        _canonicalize_conformer_inplace(mol, cid)
        for signs in _AXIS_SIGN_FLIPS:
            flipped.append((_flip_conformer(mol, cid, signs), cid))
    prep_w, prep_c = time.perf_counter() - tp0, time.process_time() - cp0

    results: dict[str, tuple[float, float]] = {}
    timings: dict[str, tuple[float, float]] = {}
    for bank_name, ref_shapes in banks.items():
        tw0, tc0 = time.perf_counter(), time.process_time()
        b_s, b_c, b_tot = 0.0, 0.0, -1.0
        for fp, cid in flipped:
            for r_si in ref_shapes:
                p_si = rdShapeAlign.PrepareConformer(fp, cid, opts)
                try:
                    res = rdShapeAlign.AlignShapes(r_si, p_si, opt_param=opt_param)
                except (RuntimeError, ValueError):
                    continue
                s, c = float(res[0]), float(res[1])
                if s + c > b_tot:
                    b_s, b_c, b_tot = s, c, s + c
        results[bank_name] = (b_s, b_c) if b_tot >= 0.0 else (0.0, 0.0)
        timings[bank_name] = (
            prep_w + (time.perf_counter() - tw0),
            prep_c + (time.process_time() - tc0),
        )
    return results, timings


def _measure_geometry(conformers: list[Chem.Mol]) -> dict[str, float]:
    """Extract Wahl (2019) torsion twists, heavy-atom R_g, and ortho-catechol H-bond rate."""
    if not conformers:
        return {
            "n_aryl_amide_twist_deg": float("nan"),
            "aryl_n5het_twist_deg": float("nan"),
            "biaryl_twist_deg": float("nan"),
            "rgyr_mean_A": float("nan"),
            "rgyr_min_A": float("nan"),
            "catechol_hbond_frac": float("nan"),
        }

    compiled = {k: Chem.MolFromSmarts(v) for k, v in _DIHEDRAL_PATTERNS.items()}
    cat_pat = Chem.MolFromSmarts(_CATECHOL_OH_SMARTS)

    diheds: dict[str, list[float]] = {k: [] for k in compiled}
    rgyrs: list[float] = []
    cat_hits: list[int] = []

    for mol in conformers:
        conf = mol.GetConformer()
        pos = np.asarray(conf.GetPositions(), dtype=np.float64)
        heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        if heavy_idx:
            pts = pos[heavy_idx]
            centroid = pts.mean(axis=0)
            rgyrs.append(float(np.sqrt(np.mean(np.sum((pts - centroid) ** 2, axis=1)))))

        for key, pat in compiled.items():
            matches = mol.GetSubstructMatches(pat)
            if not matches:
                continue
            # Group by central rotatable bond (atom1, atom2) so symmetric ortho atoms average cleanly
            by_bond: dict[tuple[int, int], list[float]] = {}
            for m in matches:
                with contextlib.suppress(ValueError, RuntimeError):
                    ang = abs(float(rdMolTransforms.GetDihedralDeg(conf, m[0], m[1], m[2], m[3])))
                    twist = min(ang, 180.0 - ang)
                    bond_key = (min(m[1], m[2]), max(m[1], m[2]))
                    by_bond.setdefault(bond_key, []).append(twist)
            for vals in by_bond.values():
                diheds[key].append(float(np.mean(vals)))

        cat_matches = mol.GetSubstructMatches(cat_pat)
        if cat_matches:
            found_hb = 0
            for o1, _c1, _c2, o2 in cat_matches:
                for donor_o, acc_o in ((o1, o2), (o2, o1)):
                    for nbr in mol.GetAtomWithIdx(donor_o).GetNeighbors():
                        if nbr.GetAtomicNum() == 1:
                            dist = float(np.linalg.norm(pos[nbr.GetIdx()] - pos[acc_o]))
                            if dist < 2.4:
                                found_hb = 1
                                break
                    if found_hb:
                        break
                if found_hb:
                    break
            cat_hits.append(found_hb)

    return {
        "n_aryl_amide_twist_deg": round(float(np.median(diheds["n_aryl_amide"])), 3)
        if diheds["n_aryl_amide"]
        else float("nan"),
        "aryl_n5het_twist_deg": round(float(np.median(diheds["aryl_n5het"])), 3)
        if diheds["aryl_n5het"]
        else float("nan"),
        "biaryl_twist_deg": round(float(np.median(diheds["biaryl"])), 3)
        if diheds["biaryl"]
        else float("nan"),
        "rgyr_mean_A": round(float(np.mean(rgyrs)), 4) if rgyrs else float("nan"),
        "rgyr_min_A": round(float(np.min(rgyrs)), 4) if rgyrs else float("nan"),
        "catechol_hbond_frac": round(float(np.mean(cat_hits)), 4) if cat_hits else float("nan"),
    }


# ---------------------------------------------------------------------------
# Parallel worker execution for one arm
# ---------------------------------------------------------------------------

_W_CFG: AblationConfig | None = None
_W_ARM: str = ""
_W_BANKS: dict[str, list[Any]] = {}


def _arm_worker_init(
    cfg: AblationConfig,
    arm: str,
    own_bank_sdf: list[str],
    current_bank_sdf: list[str],
) -> None:
    global _W_CFG, _W_ARM, _W_BANKS
    _W_CFG = cfg
    _W_ARM = arm
    own_mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in own_bank_sdf]
    cur_mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in current_bank_sdf]
    banks = {"matched": _prepare_ref_shapes(own_mols, cfg.color_ff)}
    if arm != "current":
        banks["fixed_current"] = _prepare_ref_shapes(cur_mols, cfg.color_ff)
    _W_BANKS = banks


def _arm_worker_run(task: tuple[int, str]) -> dict[str, Any]:
    if _W_CFG is None:
        raise RuntimeError("ablation worker pool was not initialized")
    mol_idx, smi = task
    cfg = _W_CFG
    arm = _W_ARM
    cand_seed = cfg.reference_seed + CANDIDATE_OFFSET

    t0, c0 = time.perf_counter(), time.process_time()
    confs, n_isomers, n_timeouts, n_unparam = generate_conformers(
        smi,
        arm,
        cfg,
        max_confs=cfg.max_conformers,
        seed=cand_seed,
        strict_stereo=False,
    )
    gen_wall, gen_cpu = time.perf_counter() - t0, time.process_time() - c0

    geom = _measure_geometry(confs)

    scored, bank_timings = score_against_banks(
        confs,
        _W_BANKS,
        opt_param=cfg.alignment_shape_weight,
        color_ff=cfg.color_ff,
    )

    m_shape, m_colour = scored["matched"]
    m_rocs_wall, m_rocs_cpu = bank_timings["matched"]
    if arm == "current":
        f_shape, f_colour = m_shape, m_colour
        f_rocs_cpu = 0.0
    else:
        f_shape, f_colour = scored["fixed_current"]
        _, f_rocs_cpu = bank_timings["fixed_current"]

    return {
        "mol_idx": mol_idx,
        "canonical_smiles": smi,
        "arm": arm,
        "n_isomers": n_isomers,
        "n_confs_realized": len(confs),
        "n_timeouts": n_timeouts,
        "n_unparam_or_fail": n_unparam,
        "shape": round(m_shape, 6),
        "colour": round(m_colour, 6),
        "combo": round(m_shape + m_colour, 6),
        "shape_fixed_ref": round(f_shape, 6),
        "colour_fixed_ref": round(f_colour, 6),
        "combo_fixed_ref": round(f_shape + f_colour, 6),
        "gen_wall_s": round(gen_wall, 4),
        "gen_cpu_s": round(gen_cpu, 4),
        "rocs_wall_s": round(m_rocs_wall, 4),
        "rocs_cpu_s": round(m_rocs_cpu, 4),
        "rocs_fixed_cpu_s": round(f_rocs_cpu, 4),
        **geom,
    }


def _bank_to_molblocks(bank: list[Chem.Mol]) -> list[str]:
    return [Chem.MolToMolBlock(m) for m in bank]


def _write_bank_sdf(bank: list[Chem.Mol], path: Path) -> None:
    writer = Chem.SDWriter(str(path))
    for i, mol in enumerate(bank):
        copy = Chem.Mol(mol)
        copy.SetProp("_Name", f"egcg_ref_{i}")
        writer.write(copy)
    writer.close()


def _audit_reference_banks(
    banks: dict[str, list[Chem.Mol]],
    cfg: AblationConfig,
) -> pd.DataFrame:
    """Compare every arm's EGCG K=4 reference bank against ``current`` (RMSD, -OH, ROCS)."""
    cur_bank = banks["current"]
    cur_heavy = [Chem.RemoveHs(Chem.Mol(m)) for m in cur_bank]
    cur_shapes = _prepare_ref_shapes(cur_bank, cfg.color_ff)

    rows: list[dict[str, Any]] = []
    for arm, bank in banks.items():
        heavy = [Chem.RemoveHs(Chem.Mol(m)) for m in bank]
        heavy_mins = [
            min(float(rdMolAlign.GetBestRMS(Chem.Mol(h), Chem.Mol(ch))) for ch in cur_heavy)
            for h in heavy
        ]
        all_atom_mins: list[float] = []
        for m in bank:
            vals = []
            for cm in cur_bank:
                with contextlib.suppress(RuntimeError, ValueError):
                    vals.append(
                        float(rdMolAlign.GetBestRMS(Chem.Mol(m), Chem.Mol(cm), maxMatches=512))
                    )
            if vals:
                all_atom_mins.append(min(vals))

        geom = _measure_geometry(bank)
        cross_scores, _ = score_against_banks(
            bank,
            {"current": cur_shapes},
            opt_param=cfg.alignment_shape_weight,
            color_ff=cfg.color_ff,
        )
        cross = cross_scores["current"]
        energies = [
            float(m.GetDoubleProp("Energy"))
            for m in bank
            if m.HasProp("Energy") and math.isfinite(float(m.GetDoubleProp("Energy")))
        ]
        rows.append(
            {
                "arm": arm,
                "bank_size": len(bank),
                "min_energy": round(min(energies), 3) if energies else float("nan"),
                "energy_span": round(max(energies) - min(energies), 3) if len(energies) > 1 else 0.0,
                "heavy_rmsd_to_current_min": round(min(heavy_mins), 4) if heavy_mins else float("nan"),
                "heavy_rmsd_to_current_mean": round(float(np.mean(heavy_mins)), 4)
                if heavy_mins
                else float("nan"),
                "all_atom_rmsd_to_current_min": round(min(all_atom_mins), 4)
                if all_atom_mins
                else float("nan"),
                "all_atom_rmsd_to_current_mean": round(float(np.mean(all_atom_mins)), 4)
                if all_atom_mins
                else float("nan"),
                "cross_shape_vs_current": round(cross[0], 6),
                "cross_colour_vs_current": round(cross[1], 6),
                "cross_combo_vs_current": round(cross[0] + cross[1], 6),
                "rgyr_mean_A": geom["rgyr_mean_A"],
                "catechol_hbond_frac": geom["catechol_hbond_frac"],
            }
        )
    return pd.DataFrame(rows)


def _run_egcg_self_recovery(
    banks: dict[str, list[Chem.Mol]],
    cfg: AblationConfig,
) -> pd.DataFrame:
    """Measure EGCG self-recovery (10 prime seeds for RDKit, 1 deterministic pass for CONFORGE)."""
    rows: list[dict[str, Any]] = []
    for arm in cfg.arms:
        spec = ARM_SPECS[arm]
        ref_shapes = {"matched": _prepare_ref_shapes(banks[arm], cfg.color_ff)}
        seeds = SEEDS[: cfg.egcg_repeats] if spec["engine"] == "rdkit" else (SEEDS[0],)
        for seed in seeds:
            t0 = time.perf_counter()
            cands, _, timeouts, _ = generate_conformers(
                cfg.reference_smiles,
                arm,
                cfg,
                max_confs=cfg.max_conformers,
                seed=seed + CANDIDATE_OFFSET,
                strict_stereo=True,
            )
            gen_s = time.perf_counter() - t0
            self_scores, _ = score_against_banks(
                cands,
                ref_shapes,
                opt_param=cfg.alignment_shape_weight,
                color_ff=cfg.color_ff,
            )
            s, c = self_scores["matched"]
            rows.append(
                {
                    "arm": arm,
                    "seed": int(seed),
                    "n_confs": len(cands),
                    "n_timeouts": timeouts,
                    "shape": round(s, 6),
                    "colour": round(c, 6),
                    "combo": round(s + c, 6),
                    "self_recovery": round((s + c) / 2.0, 6),
                    "gen_s": round(gen_s, 4),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Analysis, statistics, and publication-grade diagnostics
# ---------------------------------------------------------------------------


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without external ML dependencies."""
    mask = np.isfinite(scores) & np.isin(y_true, (0, 1))
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    # Assign average ranks to ties
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _enrichment_factor(y_true: np.ndarray, scores: np.ndarray, frac: float) -> float:
    mask = np.isfinite(scores) & np.isin(y_true, (0, 1))
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    if n == 0 or n_pos == 0:
        return float("nan")
    k = max(1, int(math.ceil(n * frac)))
    top_idx = np.argsort(-s, kind="mergesort")[:k]
    hits = int(np.sum(y[top_idx] == 1))
    return (hits / k) / (n_pos / n)


def _top_k_jaccard(a: pd.Series, b: pd.Series, k: int) -> float:
    k_eff = min(k, len(a), len(b))
    if k_eff <= 0:
        return float("nan")
    top_a = set(a.nlargest(k_eff).index)
    top_b = set(b.nlargest(k_eff).index)
    return len(top_a & top_b) / len(top_a | top_b)


def _safe_corrs(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    from scipy import stats

    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 3 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return {
            "spearman_rho": float("nan"),
            "kendall_tau": float("nan"),
            "pearson_r": float("nan"),
            "wilcoxon_p": float("nan"),
        }
    rho = float(stats.spearmanr(xv, yv).statistic)
    tau = float(stats.kendalltau(xv, yv).statistic)
    r = float(stats.pearsonr(xv, yv).statistic)
    diff = yv - xv
    if np.all(diff == 0.0):
        wp = 1.0
    else:
        try:
            wp = float(stats.wilcoxon(diff).pvalue)
        except ValueError:
            wp = float("nan")
    return {
        "spearman_rho": round(rho, 5),
        "kendall_tau": round(tau, 5),
        "pearson_r": round(r, 5),
        "wilcoxon_p": wp,
    }


def analyze_and_plot(out_dir: Path) -> dict[str, Any]:
    """Compute cohort/motif/enrichment tables and render 4 diagnostic figures."""
    cohort = pd.read_csv(out_dir / "cohort.tsv", sep="\t")
    arm_files = sorted(out_dir.glob("scores_*.tsv"))
    if not arm_files:
        raise FileNotFoundError(f"no scores_*.tsv files found in {out_dir}")

    long_df = pd.concat([pd.read_csv(p, sep="\t") for p in arm_files], ignore_index=True)
    arms = [a for a in DEFAULT_ARMS if a in set(long_df["arm"])]
    for extra in sorted(set(long_df["arm"]) - set(arms)):
        arms.append(extra)

    # Merge into wide view keyed by mol_idx
    wide = cohort.copy()
    score_cols = [
        "combo",
        "shape",
        "colour",
        "combo_fixed_ref",
        "shape_fixed_ref",
        "colour_fixed_ref",
        "n_confs_realized",
        "n_timeouts",
        "gen_cpu_s",
        "rocs_cpu_s",
        "n_aryl_amide_twist_deg",
        "aryl_n5het_twist_deg",
        "biaryl_twist_deg",
        "rgyr_mean_A",
        "catechol_hbond_frac",
    ]
    for arm in arms:
        sub = long_df[long_df["arm"] == arm][["mol_idx", *score_cols]].copy()
        rename = {c: f"{arm}__{c}" for c in score_cols}
        wide = wide.merge(sub.rename(columns=rename), on="mol_idx", how="left")
    wide.to_csv(out_dir / "ablation_merged.tsv", sep="\t", index=False)

    # Pairwise comparisons against `current` AND factorial contrasts
    contrasts: list[tuple[str, str, str]] = [
        ("current", a, f"{a}_vs_current") for a in arms if a != "current"
    ]
    if "conforge_d78.4" in arms and "conforge_noestat" in arms:
        contrasts.append(("conforge_d78.4", "conforge_noestat", "conforge_noestat_vs_d78.4"))
    if "conforge_stock_d78.4" in arms and "conforge_d78.4" in arms:
        contrasts.append(("conforge_stock_d78.4", "conforge_d78.4", "rtor_effect_in_conforge"))

    # Detect active bioactivity schema: NMNAT2 (primary) vs archival off-target ChEMBL cohort
    use_nmnat2 = "in_nmnat2" in wide.columns
    bio_col = "in_nmnat2" if use_nmnat2 else "in_chembl"
    bio_subset_name = "NMNAT2_Analogs" if use_nmnat2 else "Archival_ChEMBL_DNMT1"
    bio_primary_col = "active_primary" if use_nmnat2 else "active_10uM"
    bio_potent_col = "active_potent" if use_nmnat2 else "active_1uM"
    bio_lbl_primary = "Active (5 µM / 500 nM)" if use_nmnat2 else "≤ 10 µM (archival)"
    bio_lbl_potent = "Potent (500 nM)" if use_nmnat2 else "≤ 1 µM (archival)"
    bio_ylabel = (
        "ROC-AUC (NMNAT2 EGCG Analogs, excl. EGCG)"
        if use_nmnat2
        else "ROC-AUC (Archival ChEMBL DNMT1 — off-target)"
    )

    cohorts_def: list[tuple[str, pd.Series]] = [
        ("all", pd.Series(True, index=wide.index)),
        (bio_subset_name, wide[bio_col] == 1),
        ("RL_Cross", wide["in_rl"] == 1),
        ("Prior_1000", wide["in_prior"] == 1),
        ("RL_N_aryl_amide", (wide["in_rl"] == 1) & (wide["has_n_aryl_amide"] == 1)),
        ("RL_catechol", (wide["in_rl"] == 1) & (wide["has_catechol_pyrogallol"] == 1)),
        ("RL_biaryl", (wide["in_rl"] == 1) & (wide["has_biaryl"] == 1)),
        (
            "RL_other",
            (wide["in_rl"] == 1)
            & (wide["has_n_aryl_amide"] == 0)
            & (wide["has_catechol_pyrogallol"] == 0),
        ),
    ]

    comparison_rows: list[dict[str, Any]] = []
    for base_arm, test_arm, label in contrasts:
        for cname, mask in cohorts_def:
            sub = wide[mask]
            if len(sub) < 2:
                continue
            for mode_suffix, col_prefix in (("matched", ""), ("fixed_ref", "_fixed_ref")):
                x = sub[f"{base_arm}__combo{col_prefix}"].to_numpy(dtype=float)
                y = sub[f"{test_arm}__combo{col_prefix}"].to_numpy(dtype=float)
                xs = sub[f"{base_arm}__shape{col_prefix}"].to_numpy(dtype=float)
                ys = sub[f"{test_arm}__shape{col_prefix}"].to_numpy(dtype=float)
                xc = sub[f"{base_arm}__colour{col_prefix}"].to_numpy(dtype=float)
                yc = sub[f"{test_arm}__colour{col_prefix}"].to_numpy(dtype=float)
                d = y - x
                corrs = _safe_corrs(x, y)
                row = {
                    "contrast": label,
                    "base_arm": base_arm,
                    "test_arm": test_arm,
                    "ref_mode": mode_suffix,
                    "subset": cname,
                    "n": len(sub),
                    **corrs,
                    "mad_combo": round(float(np.nanmean(np.abs(d))), 5),
                    "p95_abs_delta": round(float(np.nanpercentile(np.abs(d), 95)), 5),
                    "mean_delta_combo": round(float(np.nanmean(d)), 5),
                    "median_delta_combo": round(float(np.nanmedian(d)), 5),
                    "mean_delta_shape": round(float(np.nanmean(ys - xs)), 5),
                    "mean_delta_colour": round(float(np.nanmean(yc - xc)), 5),
                    "top50_jaccard": round(
                        _top_k_jaccard(
                            sub[f"{base_arm}__combo{col_prefix}"],
                            sub[f"{test_arm}__combo{col_prefix}"],
                            50,
                        ),
                        4,
                    ),
                    "top250_jaccard": round(
                        _top_k_jaccard(
                            sub[f"{base_arm}__combo{col_prefix}"],
                            sub[f"{test_arm}__combo{col_prefix}"],
                            250,
                        ),
                        4,
                    ),
                }
                comparison_rows.append(row)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "cohort_metrics.tsv", sep="\t", index=False)

    # Per-arm summary: wet-lab AUC/EF (excluding EGCG), Prior p85 threshold, runtime, geometry
    arm_rows: list[dict[str, Any]] = []
    bio_no_egcg = wide[(wide[bio_col] == 1) & (wide["is_egcg"] == 0)]
    prior_sub = wide[wide["in_prior"] == 1]
    rl_amide = wide[(wide["in_rl"] == 1) & (wide["has_n_aryl_amide"] == 1)]
    rl_cat = wide[(wide["in_rl"] == 1) & (wide["has_catechol_pyrogallol"] == 1)]

    for arm in arms:
        b_scores = bio_no_egcg[f"{arm}__combo"].to_numpy(dtype=float)
        y_prim = bio_no_egcg[bio_primary_col].to_numpy(dtype=int)
        y_pot = bio_no_egcg[bio_potent_col].to_numpy(dtype=int)
        p_scores = prior_sub[f"{arm}__combo"].to_numpy(dtype=float)
        arm_rows.append(
            {
                "arm": arm,
                "label": ARM_SPECS.get(arm, {}).get("label", arm),
                "mean_confs_all": round(float(wide[f"{arm}__n_confs_realized"].mean()), 2),
                "total_timeouts": int(wide[f"{arm}__n_timeouts"].sum()),
                "mean_gen_cpu_s": round(float(wide[f"{arm}__gen_cpu_s"].mean()), 4),
                "mean_rocs_cpu_s": round(float(wide[f"{arm}__rocs_cpu_s"].mean()), 4),
                "total_cpu_h": round(
                    float((wide[f"{arm}__gen_cpu_s"] + wide[f"{arm}__rocs_cpu_s"]).sum()) / 3600.0,
                    3,
                ),
                "prior_p85_combo": round(float(np.nanpercentile(p_scores, 85)), 5)
                if len(p_scores)
                else float("nan"),
                "prior_median_combo": round(float(np.nanmedian(p_scores)), 5)
                if len(p_scores)
                else float("nan"),
                "bio_auc_primary": round(_roc_auc(y_prim, b_scores), 4),
                "bio_ef5_primary": round(_enrichment_factor(y_prim, b_scores, 0.05), 3),
                "bio_auc_potent": round(_roc_auc(y_pot, b_scores), 4),
                "bio_ef5_potent": round(_enrichment_factor(y_pot, b_scores, 0.05), 3),
                "rl_amide_med_twist_deg": round(
                    float(rl_amide[f"{arm}__n_aryl_amide_twist_deg"].median()), 2
                )
                if len(rl_amide)
                else float("nan"),
                "rl_catechol_hbond_mean": round(
                    float(rl_cat[f"{arm}__catechol_hbond_frac"].mean()), 4
                )
                if len(rl_cat)
                else float("nan"),
                "all_rgyr_mean_A": round(float(wide[f"{arm}__rgyr_mean_A"].mean()), 4),
            }
        )
    arm_summary_df = pd.DataFrame(arm_rows)
    arm_summary_df.to_csv(out_dir / "arm_summary.tsv", sep="\t", index=False)

    summary = {
        "n_molecules": int(len(wide)),
        "bio_cohort": bio_subset_name,
        "arms": arms,
        "arm_summary": arm_rows,
        "key_rl_matched": comp_df[
            (comp_df["subset"] == "RL_Cross") & (comp_df["ref_mode"] == "matched")
        ].to_dict(orient="records")
        if not comp_df.empty
        else [],
        "key_bio_matched": comp_df[
            (comp_df["subset"] == bio_subset_name) & (comp_df["ref_mode"] == "matched")
        ].to_dict(orient="records")
        if not comp_df.empty
        else [],
    }
    atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")

    _render_figures(
        wide,
        comp_df,
        arm_summary_df,
        arms,
        out_dir / "figures",
        bio_lbl_primary=bio_lbl_primary,
        bio_lbl_potent=bio_lbl_potent,
        bio_ylabel=bio_ylabel,
    )
    return summary


def _render_figures(
    wide: pd.DataFrame,
    comp_df: pd.DataFrame,
    arm_df: pd.DataFrame,
    arms: list[str],
    fig_dir: Path,
    *,
    bio_lbl_primary: str = "Active (5 µM / 500 nM)",
    bio_lbl_potent: str = "Potent (500 nM)",
    bio_ylabel: str = "ROC-AUC (NMNAT2 EGCG Analogs, excl. EGCG)",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    test_arms = [a for a in arms if a != "current"]
    palette = {
        "current": "#1f4e79",
        "noestat": "#e07a5f",
        "conforge_noestat": "#2a9d8f",
        "conforge_d78.4": "#6a4c93",
        "conforge_stock_d78.4": "#b5838d",
    }

    # Figure 1: Scatter vs current + Shape vs Colour delta decomposition on all molecules
    if test_arms:
        fig, axes = plt.subplots(2, len(test_arms), figsize=(4.3 * len(test_arms), 7.6), squeeze=False)
        for col, arm in enumerate(test_arms):
            ax = axes[0, col]
            x = wide["current__combo"].to_numpy(dtype=float)
            y = wide[f"{arm}__combo"].to_numpy(dtype=float)
            amide_mask = wide["has_n_aryl_amide"].to_numpy(dtype=bool)
            ax.scatter(x[~amide_mask], y[~amide_mask], s=10, alpha=0.35, color="#457b9d", label="Other")
            ax.scatter(
                x[amide_mask],
                y[amide_mask],
                s=14,
                alpha=0.75,
                color="#d62828",
                label="N-aryl amide",
            )
            lo = min(np.nanmin(x), np.nanmin(y)) * 0.95
            hi = max(np.nanmax(x), np.nanmax(y)) * 1.02
            ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1)
            row = comp_df[
                (comp_df["contrast"] == f"{arm}_vs_current")
                & (comp_df["subset"] == "all")
                & (comp_df["ref_mode"] == "matched")
            ]
            rho = row["spearman_rho"].iloc[0] if len(row) else float("nan")
            mad = row["mad_combo"].iloc[0] if len(row) else float("nan")
            ax.set_title(f"{ARM_SPECS[arm]['label']}\nρ={rho:.4f}, MAD={mad:.4f}", fontsize=9.5)
            ax.set_xlabel("current TanimotoCombo")
            if col == 0:
                ax.set_ylabel("Arm TanimotoCombo (matched ref)")
                ax.legend(fontsize=8, loc="upper left")

            ax2 = axes[1, col]
            ds = wide[f"{arm}__shape"].to_numpy(dtype=float) - wide["current__shape"].to_numpy(dtype=float)
            dc = wide[f"{arm}__colour"].to_numpy(dtype=float) - wide["current__colour"].to_numpy(dtype=float)
            ax2.hist(ds[np.isfinite(ds)], bins=30, alpha=0.6, color="#2a9d8f", label=f"ΔShape ({np.nanmean(ds):+.3f})")
            ax2.hist(dc[np.isfinite(dc)], bins=30, alpha=0.6, color="#e76f51", label=f"ΔColor ({np.nanmean(dc):+.3f})")
            ax2.axvline(0.0, color="#333", lw=1, ls="--")
            ax2.set_xlabel("Arm − current")
            if col == 0:
                ax2.set_ylabel("Molecules")
            ax2.legend(fontsize=8)
        fig.suptitle("Matched-Protocol 3D ROCS Agreement vs. Current RDKit MMFF94s (D=78.4)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(fig_dir / "01_score_agreement_and_deltas.png", dpi=180)
        plt.close(fig)

    # Figure 2: Wahl N-aryl amide torsion twist + catechol H-bond fraction + motif delta
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    rl_amide = wide[(wide["in_rl"] == 1) & (wide["has_n_aryl_amide"] == 1)]
    rl_cat = wide[(wide["in_rl"] == 1) & (wide["has_catechol_pyrogallol"] == 1)]

    if len(rl_amide):
        data = [rl_amide[f"{a}__n_aryl_amide_twist_deg"].dropna().to_numpy() for a in arms]
        if any(len(d) for d in data):
            bp = axes[0].boxplot(data, tick_labels=[a.replace("_", "\n") for a in arms], patch_artist=True)
            for patch, a in zip(bp["boxes"], arms, strict=True):
                patch.set_facecolor(palette.get(a, "#888"))
                patch.set_alpha(0.75)
            axes[0].set_ylabel("Median Ar–NH–C(=O) twist (deg)")
            axes[0].set_title(f"RL N-aryl Amide Twist (n={len(rl_amide)})")
            axes[0].tick_params(axis="x", labelsize=8)

    if len(rl_cat):
        means = [float(rl_cat[f"{a}__catechol_hbond_frac"].mean()) for a in arms]
        axes[1].bar(
            range(len(arms)),
            means,
            color=[palette.get(a, "#888") for a in arms],
            alpha=0.85,
        )
        axes[1].set_xticks(range(len(arms)))
        axes[1].set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=8)
        axes[1].set_ylabel("Conformers with ortho O–H···O < 2.4 Å")
        axes[1].set_title(f"RL Catechol/Pyrogallol H-Bond Rate (n={len(rl_cat)})")
        axes[1].set_ylim(0, 1.05)

    sub_names = ["RL_N_aryl_amide", "RL_catechol", "RL_biaryl", "RL_other"]
    x_pos = np.arange(len(sub_names))
    width = 0.8 / max(1, len(test_arms))
    for i, arm in enumerate(test_arms):
        vals = []
        for sn in sub_names:
            r = comp_df[
                (comp_df["contrast"] == f"{arm}_vs_current")
                & (comp_df["subset"] == sn)
                & (comp_df["ref_mode"] == "matched")
            ]
            vals.append(float(r["mean_delta_combo"].iloc[0]) if len(r) else 0.0)
        axes[2].bar(
            x_pos + i * width - 0.4 + width / 2,
            vals,
            width=width,
            label=arm,
            color=palette.get(arm, "#888"),
        )
    axes[2].axhline(0.0, color="#333", lw=1)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(["N-aryl\namide", "Catechol", "Biaryl", "Other"], fontsize=8.5)
    axes[2].set_ylabel("Mean ΔTanimotoCombo (arm − current)")
    axes[2].set_title("Motif-Stratified Score Shift (RL)")
    axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_motif_geometry_and_shifts.png", dpi=180)
    plt.close(fig)

    # Figure 3: Wet-lab bioactive ROC-AUC & Prior 85th-percentile threshold shift
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    idx = np.arange(len(arm_df))
    w = 0.35
    b1 = axes[0].bar(idx - w / 2, arm_df["bio_auc_primary"], width=w, color="#1f4e79", label=bio_lbl_primary)
    b2 = axes[0].bar(idx + w / 2, arm_df["bio_auc_potent"], width=w, color="#2a9d8f", label=bio_lbl_potent)
    axes[0].axhline(0.5, color="#888", ls="--", lw=1)
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([a.replace("_", "\n") for a in arm_df["arm"]], fontsize=8)
    axes[0].set_ylim(0.0, 1.05)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if math.isfinite(h):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    axes[0].set_ylabel(bio_ylabel)
    axes[0].set_title("Bioactive Enrichment Across Conformer Protocols")
    axes[0].legend(fontsize=8.5)

    axes[1].bar(
        idx,
        arm_df["prior_p85_combo"],
        color=[palette.get(a, "#888") for a in arm_df["arm"]],
        alpha=0.85,
    )
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels([a.replace("_", "\n") for a in arm_df["arm"]], fontsize=8)
    axes[1].set_ylabel("Prior 85th-Percentile TanimotoCombo")
    axes[1].set_title("RL Threshold Calibration Stability (Prior 1,000)")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_bio_enrichment_and_prior_p85.png", dpi=180)
    plt.close(fig)

    # Figure 4: Single-core CPU cost breakdown & realized conformer counts
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    axes[0].bar(idx, arm_df["mean_gen_cpu_s"], color="#e76f51", label="Conformer gen + relax")
    axes[0].bar(
        idx,
        arm_df["mean_rocs_cpu_s"],
        bottom=arm_df["mean_gen_cpu_s"],
        color="#264653",
        label="rdShapeAlign ROCS",
    )
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([a.replace("_", "\n") for a in arm_df["arm"]], fontsize=8)
    axes[0].set_ylabel("Mean single-core CPU seconds / molecule")
    axes[0].set_title("Per-Molecule Computational Cost Breakdown")
    axes[0].legend(fontsize=8.5)

    axes[1].bar(
        idx,
        arm_df["mean_confs_all"],
        color=[palette.get(a, "#888") for a in arm_df["arm"]],
        alpha=0.85,
    )
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels([a.replace("_", "\n") for a in arm_df["arm"]], fontsize=8)
    axes[1].set_ylabel("Mean realized conformers / molecule")
    axes[1].set_title("Realized Conformer Pool Size (max 20/isomer)")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_runtime_and_conformer_budget.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_ablation(cfg: AblationConfig, cohort_path: Path, out_dir: Path) -> dict[str, Any]:
    """Execute all configured arms, audit reference banks, and write tables + figures."""
    if any(ARM_SPECS[a]["engine"] == "conforge" for a in cfg.arms):
        _require_cdpkit()  # fail fast before doing RDKit work

    out_dir.mkdir(parents=True, exist_ok=True)
    cohort_full = pd.read_csv(cohort_path, sep="\t")
    cohort = _stratified_subset(cohort_full, cfg.limit)
    cohort.to_csv(out_dir / "cohort.tsv", sep="\t", index=False)

    resolved = {
        k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()
    }
    resolved["cohort_source"] = str(cohort_path)
    resolved["n_molecules"] = len(cohort)
    atomic_write_text(out_dir / "config.json", json.dumps(resolved, indent=2) + "\n")

    # 1. Build Rule-B EGCG reference banks for every arm
    banks: dict[str, list[Chem.Mol]] = {}
    ref_dir = out_dir / "references"
    ref_dir.mkdir(exist_ok=True)
    for arm in cfg.arms:
        t0 = time.perf_counter()
        pool, _, timeouts, failed = generate_conformers(
            cfg.reference_smiles,
            arm,
            cfg,
            max_confs=cfg.reference_attempts,
            seed=cfg.reference_seed,
            strict_stereo=True,
        )
        bank = select_rule_b_bank(pool, cfg.reference_conformers, cfg.reference_rmsd)
        if not bank:
            raise RuntimeError(f"arm {arm!r} produced empty EGCG reference bank")
        banks[arm] = bank
        _write_bank_sdf(bank, ref_dir / f"egcg_{arm}.sdf")
        logger.info(
            "reference bank [%s]: pool=%d -> bank=%d (timeouts=%d, fail=%d) in %.2fs",
            arm,
            len(pool),
            len(bank),
            timeouts,
            failed,
            time.perf_counter() - t0,
        )

    ref_audit = _audit_reference_banks(banks, cfg)
    ref_audit.to_csv(out_dir / "reference_audit.tsv", sep="\t", index=False)

    egcg_self = _run_egcg_self_recovery(banks, cfg)
    egcg_self.to_csv(out_dir / "egcg_self_recovery.tsv", sep="\t", index=False)

    # 2. Score cohort across all arms in parallel
    tasks = [
        (int(row["mol_idx"]), str(row["canonical_smiles"]))
        for row in cohort[["mol_idx", "canonical_smiles"]].to_dict(orient="records")
    ]
    worker_count = resolve_workers(cfg.n_jobs)
    current_blocks = _bank_to_molblocks(banks["current"])

    for arm in cfg.arms:
        t0 = time.perf_counter()
        own_blocks = _bank_to_molblocks(banks[arm])
        logger.info(
            "starting arm [%s] on %d molecules (%d workers)",
            arm,
            len(tasks),
            worker_count,
        )
        if worker_count <= 1 or len(tasks) < 4:
            _arm_worker_init(cfg, arm, own_blocks, current_blocks)
            rows = [_arm_worker_run(t) for t in tasks]
        else:
            with pool_context().Pool(
                min(worker_count, len(tasks)),
                initializer=_arm_worker_init,
                initargs=(cfg, arm, own_blocks, current_blocks),
            ) as pool:
                rows = list(pool.imap_unordered(_arm_worker_run, tasks, chunksize=1))

        arm_df = pd.DataFrame(rows).sort_values("mol_idx")
        arm_df.to_csv(out_dir / f"scores_{arm}.tsv", sep="\t", index=False)
        logger.info(
            "finished arm [%s] in %.1fs wall (mean combo=%.4f, mean gen=%.2fs/mol, confs=%.1f)",
            arm,
            time.perf_counter() - t0,
            float(arm_df["combo"].mean()),
            float(arm_df["gen_cpu_s"].mean()),
            float(arm_df["n_confs_realized"].mean()),
        )

    return analyze_and_plot(out_dir)


def config_from_args(overrides: Sequence[str]) -> AblationConfig:
    """Build an :class:`AblationConfig` from repeatable ``name=value`` CLI overrides."""
    return parse_dataclass_overrides(AblationConfig, overrides)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-cohort",
        type=Path,
        default=None,
        help="build the frozen deduplicated cohort TSV at this path and exit",
    )
    parser.add_argument(
        "--cohort",
        type=Path,
        default=PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "ablation_cohort.tsv",
        help="path to frozen cohort manifest TSV",
    )
    parser.add_argument(
        "--analyze-only",
        type=Path,
        default=None,
        help="re-run analysis & plots on an existing output directory",
    )
    parser.add_argument("--tag", default=None, help="suffix for the output directory")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one AblationConfig field; repeatable",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.build_cohort is not None:
        build_cohort_manifest(args.build_cohort)
        print(args.build_cohort)
        return 0
    if args.analyze_only is not None:
        analyze_and_plot(args.analyze_only)
        print(args.analyze_only)
        return 0

    cfg = config_from_args(args.overrides)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = Path(cfg.output_root) / f"{stamp}_{args.tag or cfg.name}"
    run_ablation(cfg, args.cohort, out_dir)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
