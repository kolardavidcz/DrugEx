"""Three-pillar post-hoc NMNAT2 bioactivity, MedChem/DMPK & 3D-SAR evaluator.

CLI entrypoints::

    python -m _david.code.analysis.bioactivity_eval mmps
    python -m _david.code.analysis.bioactivity_eval benchmark --decoy-ratio 10
    python -m _david.code.analysis.bioactivity_eval score <run_dir_or_tsv> --top-3d 100

Architecture (post-hoc evaluation ONLY — never used to overfit RL rewards):

- **Pillar 1 — Calibrated Hard Safety Gates + Soft Advisory ADMET Profile:**
  - **Stage 1 (Valid & Drug-like Floor):** sanitized organic molecule, ``MW <= 500``,
    ``RotB <= 8``, ``HBD <= 5``, ``HBA <= 10``, ``TPSA <= 140``, ``SA <= 4.5``, ``QED >= 0.40``.
  - **Stage 2 (NMNAT2-Calibrated Hard Alerts):** ``PAINS_A + PAINS_B + CHEMBL_Glaxo``
    (``0/20`` clean potent ``T3/T4`` false rejects; ``6`` ``T_ambig`` excluded); ``BRENK`` / ``NIH`` / ``LINT`` are diagnostic only.
  - **Stage 3 (3D Multi-Template & EGCG Shape+Color Triage):** runs FIRST on Stage 1+2
    survivors using true Shape+Color ``TanimotoCombo`` and asymmetric ``TverskyCombo``
    (``alpha=0.2, beta=0.8`` vs EGCG).
  - **Stage 4 (Soft Advisory ADMET & Stability Annotations — NEVER a hard wall):**
    reports ``cLogP`` (Crippen; note ``+1.0–1.3`` THQX bias vs experimental ``logP``),
    ``TPSA``, ``ESOL LogS``, ``CNS MPO``, ``undef_stereo``, ``is_oxidizable_thq``,
    experimental SAR trap flags, and DMPK liabilities (catechol, ester, MBI benzodioxole)
    as ranking tie-breakers / chemist inspection columns.
- **Pillar 2 (``[AI-UNREVIEWED]``) — Leak-Free Retrospective Validation:**
  - Nearest-neighbor property-matched prior decoys matching ``MW, cLogP, HBD, HBA, RotB,
    TPSA, RingCount`` with automated 1D property-AUC verification (``[0.45, 0.55]``), paired
    with clean non-ambiguous real experimental inactives.
  - Strict **Leave-Template-Out (LTO)** and **Leave-One-Scaffold-Out (LOSO)** 3D Shape+Color
    scoring, tie-averaged ``BEDROC(20)`` / ``EF5%`` / ``EF10%``, and exact ``ROC-AUC`` with
    stratified bootstrap 95% CIs.
- **Pillar 3 — Same-Concentration ``rdMMPA`` (``maxCuts <= 2``) Activity Cliffs & PyMOL Overlays:**
  - Extracts verified single- and double-cut experimental activity cliffs strictly within a
    shared concentration (``500 nM``, ``5 µM``, or ``50 nM``) and exports qualitative PyMOL
    3D-SAR overlays (``NMNAT2FieldMap`` visual inspection only) + catalog-search TSVs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import subprocess
import tempfile
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    QED,
    Crippen,
    Descriptors,
    inchi,
    rdFingerprintGenerator,
    rdMMPA,
    rdMolDescriptors,
    rdRGroupDecomposition,
)
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import bootstrap as scipy_bootstrap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score as sklearn_roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from _david.code.analysis._helpers import clean_sa_raw, get_filter_catalog, stereo_center_counts
from _david.code.analysis.sar_3d import (
    ALL_TEMPLATE_IDS,
    CURATED_TSV,
    NMNAT2FieldMap,
    NMNAT2Scorer3D,
    build_or_load_aligned_cohort,
    build_or_load_templates,
    export_pymol_3dsar,
    load_curated_records,
    load_egcg_bank,
    smiles_seed,
)
from _david.code.rl.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = PROJECT_ROOT / "_david" / "results" / "bioactivity_eval"
DECOY_CACHE_PATH = PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "nmnat2_property_matched_decoys.tsv"
CHEMBL_DECOY_POOL_PATH = PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "chembl_low_tpsa_decoy_pool.tsv"
NEW_RUNS_DIR = PROJECT_ROOT / "_david" / "output" / "new_runs"
DECOY_CACHE_VERSION = "v5_chembl_prior_div"

#: Shared modern ECFP4 (radius=2, 2048-bit) fingerprint generator.
_MORGAN_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: Canonical 1,2,3,4-tetrahydroquinoxaline core SMARTS for RDKit R-group decomposition.
THQ_CORE_SMARTS = "c1ccc2c(c1)N([*:1])C([*:3])C([*:4])N2([*:2])"

#: Pat Walters RDKit-refitted ESOL fallback coefficients (used only when ``datamol`` is absent).
_ESOL_RDKIT_INTERCEPT = 0.26121066137801696
_ESOL_RDKIT_COEF = {
    "mw": -0.0066138847738667125,
    "clogp": -0.7416739523408995,
    "rotb": 0.003451545565957996,
    "ap": -0.42624840441316975,
}

# ---------------------------------------------------------------------------
# Pillar 1: Standard MedChem, ESOL LogS, Rule of CNS, SYBA, SPS & Alerts
# ---------------------------------------------------------------------------

_CATALOG_NAME_MAP: dict[str, str] = {
    "PAINS_AB": "pains_ab",
    "Glaxo": "glaxo",
    "BRENK": "brenk",
    "NIH": "nih",
    "LINT": "lint",
}


def _get_catalog(name: str) -> Any:
    return get_filter_catalog(_CATALOG_NAME_MAP.get(name, name))


def standardize_mol_chembl(mol_or_smiles: Chem.Mol | str) -> Chem.Mol | None:
    """Standardize and strip salts to parent molecule via ``chembl_structure_pipeline`` (Bento 2020).

    Falls back to RDKit largest-fragment sanitization on cluster hosts where
    ``chembl_structure_pipeline`` is not installed.
    """
    mol = (
        Chem.Mol(mol_or_smiles)
        if isinstance(mol_or_smiles, Chem.Mol)
        else (Chem.MolFromSmiles(str(mol_or_smiles)) if mol_or_smiles else None)
    )
    if mol is None:
        return None
    try:
        from chembl_structure_pipeline import standardizer

        parent, _ = standardizer.get_parent_mol(mol)
        if parent is not None:
            return standardizer.standardize_mol(parent)
    except ImportError:
        pass
    except Exception:
        pass

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    return max(frags, key=lambda frag: frag.GetNumHeavyAtoms())


def esol_log_s(mol: Chem.Mol) -> float:
    """RDKit-refitted Delaney ESOL aqueous solubility ``log10(mol/L)`` via ``datamol.predictors.esol``."""
    try:
        from datamol.predictors import esol as dm_esol

        return float(dm_esol(mol))
    except ImportError:
        pass
    clogp = float(Crippen.MolLogP(mol))
    mw = float(Descriptors.MolWt(mol))
    rotb = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    n_heavy = max(1, mol.GetNumHeavyAtoms())
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = n_arom / n_heavy
    return float(
        _ESOL_RDKIT_INTERCEPT
        + _ESOL_RDKIT_COEF["clogp"] * clogp
        + _ESOL_RDKIT_COEF["mw"] * mw
        + _ESOL_RDKIT_COEF["rotb"] * rotb
        + _ESOL_RDKIT_COEF["ap"] * ap
    )


def rule_of_cns(mol: Chem.Mol) -> bool:
    """Jeffrey & Summerfield (2010) CNS penetrance rule via ``medchem.rules.basic_rules.rule_of_cns``.

    Checks ``MW in [135, 582] & cLogP in [-0.2, 6.1] & TPSA in [3, 118] & HBD <= 3 & HBA <= 5``
    (soft advisory diagnostic; falls back to pure-RDKit evaluation when ``medchem`` is absent).
    """
    try:
        from medchem.rules.basic_rules import rule_of_cns as mc_rule_of_cns

        return bool(mc_rule_of_cns(mol))
    except ImportError:
        pass
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    return (
        135.0 <= mw <= 582.0
        and -0.2 <= clogp <= 6.1
        and 3.0 <= tpsa <= 118.0
        and hbd <= 3
        and hba <= 5
    )


def spacial_score(mol: Chem.Mol) -> float:
    """Spacial Score (SPS, Krzyzanowski et al. 2023) via ``medchem.complexity.SPS`` (``nan`` if absent)."""
    try:
        from medchem.complexity import SPS

        return float(SPS(mol))
    except (ImportError, Exception):
        return math.nan


@lru_cache(maxsize=1)
def _get_syba_classifier() -> Any | None:
    """Lazily load UCT Prague's published radius-2 SYBA classifier (Voršilák et al. 2020)."""
    try:
        import syba as syba_pkg
        from syba.syba import SybaClassifier

        counts_path = Path(syba_pkg.__file__).parent / "resources" / "syba.csv.gz"
        if not counts_path.is_file() or counts_path.stat().st_size < 1_000_000:
            return None
        clf = SybaClassifier(neighbourhood=2)
        with gzip.open(counts_path, mode="rt", encoding="utf-8") as fh:
            clf.fitFromCountFile(fh)
        return clf
    except (ImportError, OSError, gzip.BadGzipFile, Exception):
        return None


def syba_score(mol_or_smiles: Chem.Mol | str) -> float:
    """Compute UCT Prague SYBA synthetic accessibility score (positive = easier; ``nan`` if absent).

    [AUDIT FLAG 2026-12-25] Diagnostic column only: Skoraczyński et al. (2023 [B] [BENCHMARKED OUTCOME])
    found SYBA (Voršilák 2020 [C]) underperforms SAscore (AUC ~0.72 vs ~0.85) against retrosynthesis.
    """
    clf = _get_syba_classifier()
    if clf is None:
        return math.nan
    mol = (
        mol_or_smiles
        if isinstance(mol_or_smiles, Chem.Mol)
        else (Chem.MolFromSmiles(str(mol_or_smiles)) if mol_or_smiles else None)
    )
    if mol is None:
        return math.nan
    RDLogger.DisableLog("rdApp.*")
    try:
        return float(clf.predict(mol=mol))
    except Exception:
        return math.nan


def _attach_medchem_batch_columns(
    df: pd.DataFrame, *, include_lilly: bool = False
) -> pd.DataFrame:
    """Attach batch ``medchem`` structural & Bredt/ring-infraction columns (no-op if ``medchem`` absent)."""
    if df.empty or "canonical_smiles" not in df.columns:
        return df
    out = df.copy()
    try:
        import datamol as dm
        from medchem.functional import bredt_filter, ring_infraction_filter
        from medchem.structural import CommonAlertsFilters, NIBRFilters

        dm_mols = [dm.to_mol(str(s)) for s in out["canonical_smiles"].tolist()]
        nibr = NIBRFilters()(dm_mols)
        out["nibr_pass"] = nibr["pass_filter"].fillna(False).astype(int).tolist()
        out["nibr_severity"] = (
            pd.to_numeric(nibr["severity"], errors="coerce").fillna(0).astype(int).tolist()
        )
        common = CommonAlertsFilters()(dm_mols)
        out["common_alerts_pass"] = common["pass_filter"].fillna(False).astype(int).tolist()
        out["bredt_pass"] = [int(bool(v)) for v in bredt_filter(dm_mols, progress=False)]
        out["ring_infraction_pass"] = [
            int(bool(v)) for v in ring_infraction_filter(dm_mols, progress=False)
        ]
        if include_lilly:
            try:
                from medchem.structural.lilly_demerits import LillyDemeritsFilters

                lilly = LillyDemeritsFilters()(dm_mols)
                out["lilly_pass"] = lilly["pass_filter"].fillna(False).astype(int).tolist()
                out["lilly_demerits"] = (
                    pd.to_numeric(lilly["demerit_score"], errors="coerce").fillna(0.0).tolist()
                )
            except Exception:
                pass
    except ImportError:
        pass
    except Exception as exc:
        logger.warning(f"medchem batch filter annotation skipped: {exc}")
    return out


def run_aizynthfinder_routes(
    smiles_list: Sequence[str],
    *,
    aizynth_python: str | Path | None = None,
    config_yml: str | Path | None = None,
    timeout_s: int = 300,
) -> list[dict[str, Any]]:
    """Run ``aizynthcli`` / ``aizynthfinder`` in an isolated venv subprocess (never pollutes global RDKit).

    Resolve interpreter from ``aizynth_python`` or ``$AIZYNTH_PYTHON`` and config from ``config_yml``
    or ``$AIZYNTH_CONFIG``. Raises ``FileNotFoundError`` with exact setup instructions if unset.
    """
    py_path = Path(aizynth_python) if aizynth_python else (
        Path(os.environ["AIZYNTH_PYTHON"]) if os.environ.get("AIZYNTH_PYTHON") else None
    )
    cfg_path = Path(config_yml) if config_yml else (
        Path(os.environ["AIZYNTH_CONFIG"]) if os.environ.get("AIZYNTH_CONFIG") else None
    )
    if py_path is None or not py_path.is_file():
        raise FileNotFoundError(
            "Isolated AiZynthFinder Python not configured. Create a separate venv (do NOT install "
            "aizynthfinder into the global RDKit 2026 venv) and pass aizynth_python=... or set $AIZYNTH_PYTHON."
        )
    if cfg_path is None or not cfg_path.is_file():
        raise FileNotFoundError(
            "AiZynthFinder config.yml not found; pass config_yml=... or set $AIZYNTH_CONFIG."
        )
    clean_smiles = [str(s).strip() for s in smiles_list if str(s).strip()]
    if not clean_smiles:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        smi_file = Path(tmp) / "targets.smi"
        out_json = Path(tmp) / "routes.json"
        smi_file.write_text("\n".join(clean_smiles) + "\n", encoding="utf-8")
        cmd = [
            str(py_path),
            "-m",
            "aizynthfinder.interfaces.aizynthcli",
            "--smiles",
            str(smi_file),
            "--config",
            str(cfg_path),
            "--output",
            str(out_json),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"aizynthcli failed (exit {proc.returncode}): {proc.stderr[-500:]}")
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        rows = payload.get("data") if isinstance(payload, dict) else payload
        return list(rows) if isinstance(rows, list) else []


# ---------------------------------------------------------------------------
# Pillar 3B: Transparent Experimental SAR Traps & DMPK Liability Flags
# ---------------------------------------------------------------------------

_SAR_TRAP_SMARTS: dict[str, tuple[Chem.Mol, ...]] = {
    # Planar chromones/flavones/coumarins + saturated chroman-4-ones/flavanones/dihydrocoumarins
    "trap_flavone_chromone": (
        Chem.MolFromSmarts("O=c1ccoc2ccccc12"),
        Chem.MolFromSmarts("O=c1ccc2ccccc2o1"),
        Chem.MolFromSmarts("O=C1CCOc2ccccc21"),
        Chem.MolFromSmarts("O=C1CCc2ccccc2O1"),
    ),
    # 2H-1,4-benzoxazin-3(4H)-one lactams (9/9 inactive at 5 uM in Tribble/Patent)
    "trap_benzoxazinone_lactam": (Chem.MolFromSmarts("O=C1COc2ccccc2N1"),),
    # Fully aromatic quinoxaline (Curinova 3b-Ar, 4c-Ar; WO_Ex39)
    "trap_aromatic_quinoxaline": (Chem.MolFromSmarts("c1ccc2nccnc2c1"),),
    # 3,4-dihydroquinoxalin-2(1H)-one lactam core (Curinova 6a-c, 11a-b)
    "trap_oxo_thq_lactam": (Chem.MolFromSmarts("O=C1CNc2ccccc2N1"),),
    # N-acylated or N-sulfonylated 1,2,3,4-tetrahydroquinoxaline (restricted to [CX4][CX4])
    "trap_n_acyl_or_sulfonyl_thq": (
        Chem.MolFromSmarts("c1ccc2c(c1)N[CX4][CX4]N2C(=O)*"),
        Chem.MolFromSmarts("c1ccc2c(c1)N[CX4][CX4]N2S(=O)(=O)*"),
    ),
    # Di-N-substituted 1,2,3,4-tetrahydroquinoxaline ([CX4][CX4] avoids lactams; advisory: 7e active at 5 uM)
    "trap_di_n_alkyl_thq": (Chem.MolFromSmarts("c1ccc2c(c1)[NX3;H0][CX4][CX4][NX3;H0]2"),),
}

_DMPK_LIABILITY_SMARTS: dict[str, tuple[Chem.Mol, ...]] = {
    # Curinova Table 1 oxidative aromatization liability: strictly [CX4][CX4] & non-amide/sulfonamide NH
    "is_oxidizable_thq": (
        Chem.MolFromSmarts("c1ccc2c(c1)[NX3;H1;!$(NC=O);!$(NS=O)][CX4][CX4][NX3;!$(NC=O);!$(NS=O)]2"),
    ),
    # Polyphenolic catechol / pyrogallol (poor PK, redox/PAINS — EGCG liability)
    "liab_catechol_pyrogallol": (Chem.MolFromSmarts("c1cc([OX2H])c([OX2H])cc1"),),
    # Carboxylic ester (rapid plasma/CNS esterase hydrolysis — EGCG gallate ester liability)
    "liab_ester": (Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]"),),
    # Methylenedioxyphenyl / benzodioxole (classic CYP2D6/3A4 MBI alert)
    "liab_methylenedioxyphenyl_mbi": (Chem.MolFromSmarts("c1ccc2c(c1)OCO2"),),
}


def evaluate_nmnat2_sar_flags(mol: Chem.Mol) -> dict[str, int]:
    """Evaluate transparent experimental SAR trap flags and separate DMPK liability flags."""
    flags: dict[str, int] = {}
    for key, patterns in _SAR_TRAP_SMARTS.items():
        flags[key] = int(any(mol.HasSubstructMatch(pat) for pat in patterns))
    for key, patterns in _DMPK_LIABILITY_SMARTS.items():
        flags[key] = int(any(mol.HasSubstructMatch(pat) for pat in patterns))

    # Hard experimental inactive-core traps (excludes di-N-alkyl THQ 7e & lactam 6c which have source conflicts)
    flags["any_hard_sar_trap"] = int(
        flags["trap_flavone_chromone"]
        or flags["trap_benzoxazinone_lactam"]
        or flags["trap_aromatic_quinoxaline"]
        or flags["trap_n_acyl_or_sulfonyl_thq"]
    )
    flags["any_dmpk_liability"] = int(
        flags["is_oxidizable_thq"]
        or flags["liab_catechol_pyrogallol"]
        or flags["liab_ester"]
        or flags["liab_methylenedioxyphenyl_mbi"]
    )
    return flags


# Polyphenol-safe physiological pH 7.4 ionization SMARTS (mirrors RDKit BaseFeatures.fdef
# AcidicGroup/BasicGroup; leaves phenolic -OH [pKa ~9-10] neutral unlike dimorphite_dl).
_PH74_ACID_SMARTS: tuple[Chem.Mol, ...] = (
    Chem.MolFromSmarts("[C,S](=[O,S,P])-[O;H1,H0&-1]"),
    Chem.MolFromSmarts("c1nnn[nH]1"),  # 1H-tetrazole bioisostere (pKa ~4.9)
)
_PH74_BASE_SMARTS: tuple[Chem.Mol, ...] = (
    Chem.MolFromSmarts("[#7;X3;H2,H1,H0;!$(N[a]);!$(NC=O);!$(NS=O);!$(N=*)][#6;!$(C=O);!$(C=S)]"),
    Chem.MolFromSmarts("[#7;+;!$([N+]-[O-])]"),
    Chem.MolFromSmarts("NC(=N)N"),  # guanidine (pKa ~13)
    Chem.MolFromSmarts("[#6](=N)[#7;H2,H1]"),  # amidine (pKa ~11-12)
)


def ionization_class_ph74(mol: Chem.Mol) -> str:
    """Classify dominant physiological pH 7.4 ionization state without deprotonating phenols.

    Returns one of ``'neutral'``, ``'basic_cation'``, ``'acid_anion'``, or ``'zwitterion'``.
    Under live RL (``PROTONATE=False`` + ``color_ff='fdef'``), RDKit ``BaseFeatures.fdef`` already
    types neutral aliphatic amines as ``PosIonizable`` (``ColorT = 0.946`` vs protonated), whereas
    ``acid_anion`` / ``zwitterion`` candidates retain an extra neutral ``-OH`` Donor/Acceptor in
    ``-COOH`` and should be checked explicitly during Stage-2/3 triage.
    """
    is_acid = any(mol.HasSubstructMatch(p) for p in _PH74_ACID_SMARTS)
    is_base = any(mol.HasSubstructMatch(p) for p in _PH74_BASE_SMARTS)
    if is_acid and is_base:
        return "zwitterion"
    if is_acid:
        return "acid_anion"
    if is_base:
        return "basic_cation"
    return "neutral"


def compute_medchem_dmpk(mol: Chem.Mol) -> dict[str, Any]:
    """Compute Pillar 1 MedChem descriptors, calibrated alerts, SAR traps & DMPK liabilities."""
    total_stereo, undef_stereo = stereo_center_counts(mol)
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    scaf_smi = Chem.MolToSmiles(scaf) if scaf.GetNumAtoms() > 0 else ""
    clogp = float(Crippen.MolLogP(mol))
    logs = esol_log_s(mol)
    cns_ok = int(rule_of_cns(mol))
    sps_val = spacial_score(mol)
    ion_cls = ionization_class_ph74(mol)
    sar = evaluate_nmnat2_sar_flags(mol)
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 2),
        "clogp": round(clogp, 3),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "aliph_rings": int(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        "fsp3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3),
        "sps": round(sps_val, 3) if math.isfinite(sps_val) else math.nan,
        "qed": round(float(QED.qed(mol)), 4),
        "sa_raw": round(float(clean_sa_raw(mol)), 4),
        "esol_logs": round(logs, 3),
        "rule_of_cns": cns_ok,
        "ionization_ph74": ion_cls,
        "advisory_acid_ph74": int(ion_cls in ("acid_anion", "zwitterion")),
        "total_stereo": int(total_stereo),
        "undef_stereo": int(undef_stereo),
        "pains_ab": int(_get_catalog("PAINS_AB").HasMatch(mol)),
        "glaxo": int(_get_catalog("Glaxo").HasMatch(mol)),
        "brenk_diag": int(_get_catalog("BRENK").HasMatch(mol)),
        "nih_diag": int(_get_catalog("NIH").HasMatch(mol)),
        "lint_diag": int(_get_catalog("LINT").HasMatch(mol)),
        "advisory_high_clogp": int(clogp > 5.0),
        "advisory_low_esol": int(logs < -4.5),
        "murcko_scaffold": scaf_smi,
        **sar,
    }


def potent_thq_baselines(tsv_path: Path = CURATED_TSV) -> dict[str, float]:
    """Compute reference median descriptors across clean potent THQ leads (``T4_50nM`` / ``T3_500nM``)."""
    records = load_curated_records(tsv_path)
    logs_vals: list[float] = []
    cns_vals: list[int] = []
    clogp_vals: list[float] = []
    for r in records:
        tier = r.get("potency_tier", "")
        is_pot = tier in ("T4_50nM", "T3_500nM") if tier else (r["is_potent_500nM"] == "1")
        if is_pot and r["scaffold_family"] == "tetrahydroquinoxaline":
            mol = Chem.MolFromSmiles(r["canonical_smiles"])
            if mol is not None:
                logs_vals.append(esol_log_s(mol))
                cns_vals.append(int(rule_of_cns(mol)))
                clogp_vals.append(float(Crippen.MolLogP(mol)))
    return {
        "potent_thq_count": float(len(logs_vals)),
        "potent_thq_clogp_median": round(float(np.median(clogp_vals)), 3) if clogp_vals else 3.85,
        "potent_thq_esol_median": round(float(np.median(logs_vals)), 3) if logs_vals else -4.65,
        "potent_thq_rule_of_cns_rate": round(float(np.mean(cns_vals)), 3) if cns_vals else 0.95,
    }


def stage1_stage2_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return ``(stage1_druglike, stage2_medchem_alerts, advisory_clean_core)`` boolean masks."""
    s1 = (
        (df["mw"] <= 500.0)
        & (df["rot_bonds"] <= 8)
        & (df["hbd"] <= 5)
        & (df["hba"] <= 10)
        & (df["tpsa"] <= 140.0)
        & (df["sa_raw"] <= 4.5)
        & (df["qed"] >= 0.40)
    )
    s2 = s1 & (df["pains_ab"] == 0) & (df["glaxo"] == 0)
    clean_core = s2 & (df["any_hard_sar_trap"] == 0) & (df["any_dmpk_liability"] == 0)
    return s1, s2, clean_core


def calibrated_survival_funnel(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute cumulative & stage-conditional survival for the calibrated Pillar 1 funnel."""
    n0 = len(df)
    if n0 == 0:
        return []
    s0 = pd.Series(True, index=df.index)
    s1, s2, clean_core = stage1_stage2_masks(df)
    stages = [
        ("Stage 0: Valid & Unique", s0),
        ("Stage 1: Hard Drug-like Floor (MW<=500, SA<=4.5, QED>=0.40, RotB<=8)", s1),
        ("Stage 2: Calibrated MedChem Alerts (PAINS_AB=0 & Glaxo=0)", s2),
        ("Stage 2b (Advisory): Clean Core (No Hard SAR Trap & No Oxidizable THQ/Ester/MBI/Catechol)", clean_core),
    ]
    rows: list[dict[str, Any]] = []
    prev = n0
    for name, mask in stages:
        cnt = int(mask.sum())
        rows.append(
            {
                "stage": name,
                "count": cnt,
                "cum_pct": round(100.0 * cnt / n0, 2),
                "cond_pct": round(100.0 * cnt / prev, 2) if prev > 0 else 0.0,
            }
        )
        prev = cnt
    return rows


# ---------------------------------------------------------------------------
# Pillar 3B: RDKit rdMMPA Same-Concentration Activity-Cliff Extractor
# ---------------------------------------------------------------------------


def _concentration_readout(row: dict[str, str], conc: str) -> tuple[float | None, bool]:
    """Return ``(numeric_fold_or_None, explicit_not_active)`` for ``conc`` in ``{500nM, 5uM, 50nM}``."""
    col_map = {
        "500nM": ("fold_500nM", "curinova_500nM_fold"),
        "5uM": ("fold_5uM", "curinova_5uM_fold"),
        "50nM": ("fold_50nM", "curinova_50nM_fold"),
    }
    rec_col, raw_cur_col = col_map[conc]
    raw_val = (row.get(rec_col) or "").strip()
    if raw_val:
        try:
            return float(raw_val), False
        except ValueError:
            pass
    cur_raw = (row.get(raw_cur_col) or "").strip().lower()
    if cur_raw == "not_active":
        return 1.0, True  # baseline 1.0x inactive control for delta lower-bound
    return None, False


def _shared_concentration_delta(
    rec_a: dict[str, str], rec_b: dict[str, str]
) -> tuple[str, float | None, float | None, bool, bool]:
    """Find the highest-resolution concentration tested in BOTH compounds (never mix concentrations!)."""
    for conc in ("500nM", "5uM", "50nM"):
        fa, na_a = _concentration_readout(rec_a, conc)
        fb, na_b = _concentration_readout(rec_b, conc)
        if fa is not None and fb is not None:
            return conc, fa, fb, na_a, na_b
    return "", None, None, False, False


def extract_thq_rgroup_matrix(tsv_path: Path = CURATED_TSV) -> pd.DataFrame:
    """Decompose curated tetrahydroquinoxaline analogs via RDKit ``rdRGroupDecomposition``."""
    records = load_curated_records(tsv_path)
    thq_recs = [r for r in records if r.get("scaffold_family") == "tetrahydroquinoxaline"]
    core = Chem.MolFromSmarts(THQ_CORE_SMARTS)
    if core is None or not thq_recs:
        return pd.DataFrame()
    mols: list[Chem.Mol] = []
    kept_recs: list[dict[str, str]] = []
    for rec in thq_recs:
        mol = Chem.MolFromSmiles(rec["canonical_smiles"])
        if mol is not None:
            mols.append(mol)
            kept_recs.append(rec)
    if not mols:
        return pd.DataFrame()
    groups, unmatched = rdRGroupDecomposition.RGroupDecompose([core], mols, asSmiles=True)
    unmatched_set = set(unmatched)
    matched_recs = [rec for idx, rec in enumerate(kept_recs) if idx not in unmatched_set]
    rows: list[dict[str, Any]] = []
    for rec, grp in zip(matched_recs, groups, strict=True):
        rows.append(
            {
                "compound_id": rec["compound_id"],
                "curinova_id": rec.get("curinova_id", ""),
                "potency_tier": rec.get("potency_tier", ""),
                "is_active": int(rec["is_active"]) if rec.get("is_active") in ("0", "1") else -1,
                "canonical_smiles": rec["canonical_smiles"],
                **grp,
            }
        )
    return pd.DataFrame(rows)


def _mmpa_core_rgroups(mol: Chem.Mol, *, max_cuts: int = 2) -> set[tuple[str, str]]:
    """Return ``(shared_core, rgroup)`` pairs via standard Hussain-Rea SMARTS (``maxCuts <= 2``)."""
    flat_mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
    if flat_mol is None:
        return set()
    out: set[tuple[str, str]] = set()
    frags = rdMMPA.FragmentMol(
        flat_mol,
        pattern="[#6+0;!$(*=,#[!#6])]!@!=!#[*]",
        maxCuts=max_cuts,
        maxCutBonds=25,
        resultsAsMols=False,
    )
    for core_part, side_part in frags:
        if core_part and side_part:
            # 2-cut: core_part is central fragment (or scaffold), side_part has two pieces
            c_mol = Chem.MolFromSmiles(core_part)
            s_mol = Chem.MolFromSmiles(side_part)
            if c_mol is not None and s_mol is not None:
                nc, ns = c_mol.GetNumHeavyAtoms(), s_mol.GetNumHeavyAtoms()
                if nc >= 8 and ns <= 14:
                    out.add((core_part, side_part))
                elif ns >= 8 and nc <= 12:
                    out.add((side_part, core_part))
        elif side_part and "." in side_part:
            # 1-cut: side_part is "frag1.frag2"
            p1, p2 = side_part.split(".", 1)
            m1, m2 = Chem.MolFromSmiles(p1), Chem.MolFromSmiles(p2)
            if m1 is None or m2 is None:
                continue
            n1, n2 = m1.GetNumHeavyAtoms(), m2.GetNumHeavyAtoms()
            if n1 >= 8 and n1 >= n2 and n2 <= 12:
                out.add((p1, p2))
            if n2 >= 8 and n2 >= n1 and n1 <= 12:
                out.add((p2, p1))

    # Implicit-H substitutions (e.g., N-H >> N-Ac, Ar-H >> Ar-F, Ph-H >> Ph-iPr)
    if flat_mol.GetNumHeavyAtoms() >= 8:
        for atom in flat_mol.GetAtoms():
            if atom.GetTotalNumHs() <= 0 or atom.GetAtomicNum() not in (6, 7, 8):
                continue
            rw = Chem.RWMol(flat_mol)
            d_idx = rw.AddAtom(Chem.Atom(0))
            rw.GetAtomWithIdx(d_idx).SetAtomMapNum(1)
            rw.AddBond(atom.GetIdx(), d_idx, Chem.BondType.SINGLE)
            try:
                m2 = rw.GetMol()
                Chem.SanitizeMol(m2)
                out.add((Chem.MolToSmiles(m2, isomericSmiles=False), "[H][*:1]"))
            except Exception:
                continue
    return out


def extract_experimental_mmps(
    tsv_path: Path = CURATED_TSV,
    *,
    min_fold_delta: float = 0.35,
    max_cuts: int = 2,
) -> list[dict[str, Any]]:
    """Extract verified same-concentration ``rdMMPA`` activity cliffs without loop-variable clobber."""
    records = [
        r
        for r in load_curated_records(tsv_path)
        if r["is_tested"] == "1" and r["is_egcg"] != "1" and r.get("potency_tier", "") != "T_ambig"
    ]
    by_core: dict[str, list[tuple[dict[str, str], str]]] = defaultdict(list)
    by_flat: dict[str, list[tuple[dict[str, str], str]]] = defaultdict(list)

    for rec in records:
        mol = Chem.MolFromSmiles(rec["canonical_smiles"])
        if mol is None:
            continue
        flat_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        by_flat[flat_smi].append((rec, iso_smi))
        for core, rgroup in _mmpa_core_rgroups(mol, max_cuts=max_cuts):
            by_core[core].append((rec, rgroup))

    best_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    # Capture explicit stereoisomer / enantiomer pairs (identical flat connectivity, distinct stereo).
    for flat_smi, items in by_flat.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            rec_i, iso_i = items[i]
            for j in range(i + 1, len(items)):
                rec_j, iso_j = items[j]
                if rec_i["compound_id"] == rec_j["compound_id"] or iso_i == iso_j:
                    continue
                conc, fi, fj, na_i, na_j = _shared_concentration_delta(rec_i, rec_j)
                if not conc or fi is None or fj is None:
                    continue
                fold_delta = abs(fi - fj)
                act_col = f"active_{conc}"
                ai = rec_i.get(act_col, "")
                aj = rec_j.get(act_col, "")
                class_flip = bool(ai in ("0", "1") and aj in ("0", "1") and ai != aj)
                if not class_flip and fold_delta < min_fold_delta:
                    continue
                if fj > fi:
                    s_rec, s_fold, s_na, w_rec, w_fold, w_na = rec_j, fj, na_j, rec_i, fi, na_i
                else:
                    s_rec, s_fold, s_na, w_rec, w_fold, w_na = rec_i, fi, na_i, rec_j, fj, na_j
                pair_id = tuple(sorted((s_rec["compound_id"], w_rec["compound_id"])))
                best_by_pair[pair_id] = {
                    "id_strong": s_rec["compound_id"],
                    "id_weak": w_rec["compound_id"],
                    "curinova_strong": s_rec.get("curinova_id", ""),
                    "curinova_weak": w_rec.get("curinova_id", ""),
                    "scaffold_family": s_rec["scaffold_family"],
                    "shared_concentration": conc,
                    "shared_core": flat_smi,
                    "transform": "stereoisomer_pair",
                    "tier_strong": s_rec.get("potency_tier", ""),
                    "tier_weak": w_rec.get("potency_tier", ""),
                    "fold_strong": "not_active" if s_na else f"{s_fold:.2f}",
                    "fold_weak": "not_active" if w_na else f"{w_fold:.2f}",
                    "fold_delta": round(fold_delta, 3),
                    "class_flip": int(class_flip),
                }

    for core, items in by_core.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            rec_i, rg_i = items[i]
            for j in range(i + 1, len(items)):
                rec_j, rg_j = items[j]
                if rec_i["compound_id"] == rec_j["compound_id"] or rg_i == rg_j:
                    continue

                conc, fi, fj, na_i, na_j = _shared_concentration_delta(rec_i, rec_j)
                if not conc or fi is None or fj is None:
                    continue

                fold_delta = abs(fi - fj)
                act_col = f"active_{conc}"
                ai = rec_i.get(act_col, "")
                aj = rec_j.get(act_col, "")
                class_flip = bool(ai in ("0", "1") and aj in ("0", "1") and ai != aj)
                if not class_flip and fold_delta < min_fold_delta:
                    continue

                # Orient cleanly using fresh local variables (never mutate outer-loop rec_i, rg_i!)
                if fj > fi:
                    s_rec, s_rg, s_fold, s_na = rec_j, rg_j, fj, na_j
                    w_rec, w_rg, w_fold, w_na = rec_i, rg_i, fi, na_i
                else:
                    s_rec, s_rg, s_fold, s_na = rec_i, rg_i, fi, na_i
                    w_rec, w_rg, w_fold, w_na = rec_j, rg_j, fj, na_j

                pair_id = tuple(sorted((s_rec["compound_id"], w_rec["compound_id"])))
                candidate = {
                    "id_strong": s_rec["compound_id"],
                    "id_weak": w_rec["compound_id"],
                    "curinova_strong": s_rec.get("curinova_id", ""),
                    "curinova_weak": w_rec.get("curinova_id", ""),
                    "scaffold_family": s_rec["scaffold_family"],
                    "shared_concentration": conc,
                    "shared_core": core,
                    "transform": f"{s_rg} >> {w_rg}",
                    "tier_strong": s_rec.get("potency_tier", ""),
                    "tier_weak": w_rec.get("potency_tier", ""),
                    "fold_strong": "not_active" if s_na else f"{s_fold:.2f}",
                    "fold_weak": "not_active" if w_na else f"{w_fold:.2f}",
                    "fold_delta": round(fold_delta, 3),
                    "class_flip": int(class_flip),
                }
                # Prefer larger shared_core (more specific 1-cut) when same pair appears under multiple cuts
                prev = best_by_pair.get(pair_id)
                if prev is None or len(core) > len(prev["shared_core"]):
                    best_by_pair[pair_id] = candidate

    cliffs = list(best_by_pair.values())
    conc_rank = {"500nM": 3, "50nM": 2, "5uM": 1}
    cliffs.sort(
        key=lambda c: (c["class_flip"], conc_rank.get(c["shared_concentration"], 0), c["fold_delta"]),
        reverse=True,
    )
    return cliffs


# ---------------------------------------------------------------------------
# Pillar 2 [AI-UNREVIEWED]: Property-Matched Decoys & Leak-Free Validation
# ---------------------------------------------------------------------------

_DECOY_MATCH_PROPS: tuple[str, ...] = ("mw", "clogp", "hbd", "hba", "rot_bonds", "tpsa", "ring_count")
_DECOY_SCALES: np.ndarray = np.array([20.0, 0.4, 0.25, 0.5, 0.5, 4.0, 0.5], dtype=np.float64)


def _prop_vec(mol: Chem.Mol) -> np.ndarray:
    return np.array(
        [
            float(Descriptors.MolWt(mol)),
            float(Crippen.MolLogP(mol)),
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcTPSA(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
        ],
        dtype=np.float64,
    )


def collect_prior_smiles_pool(max_smiles: int = 80_000) -> list[str]:
    """Pool unique valid SMILES across all distinct-seed DrugEx ``prior.tsv`` files."""
    by_seed: dict[Any, Path] = {}
    all_priors = [*sorted(NEW_RUNS_DIR.glob("*/prior.tsv")), *sorted((PROJECT_ROOT / "_david" / "output" / "archive").rglob("prior.tsv"))]
    for pfile in all_priors:
        cfg_path = pfile.parent / "config.json"
        seed_key: Any = pfile.parent.name
        if cfg_path.is_file():
            try:
                seed_val = json.loads(cfg_path.read_text(encoding="utf-8")).get("seed")
                if seed_val is not None:
                    seed_key = int(seed_val)
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        if seed_key not in by_seed or pfile.stat().st_size > by_seed[seed_key].stat().st_size:
            by_seed[seed_key] = pfile

    pool: list[str] = []
    seen: set[str] = set()
    for pfile in by_seed.values():
        try:
            with pfile.open() as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                smi_col = (
                    "SMILES"
                    if reader.fieldnames and "SMILES" in reader.fieldnames
                    else (reader.fieldnames[0] if reader.fieldnames else "")
                )
                if not smi_col:
                    continue
                for row in reader:
                    smi = (row.get(smi_col) or "").strip()
                    if not smi or "." in smi or smi in seen:
                        continue
                    seen.add(smi)
                    pool.append(smi)
                    if len(pool) >= max_smiles:
                        return pool
        except OSError:
            continue
    return pool


def collect_chembl_matched_pool(
    *,
    cache_path: Path = CHEMBL_DECOY_POOL_PATH,
    force_rebuild: bool = False,
) -> list[str]:
    """Fetch & cache real drug-like low-TPSA ChEMBL molecules (Papyrus source corpus) for exact 7D decoy matching."""
    if cache_path.is_file() and not force_rebuild:
        lines = [ln.strip() for ln in cache_path.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
        if len(lines) >= 1000:
            return lines

    queries = [
        ("hbd=2&molecule_properties__psa__lte=26&molecule_properties__full_mwt__lte=420&molecule_properties__rtb__lte=4", 1000),
        ("hbd=2&molecule_properties__psa__lte=38&molecule_properties__full_mwt__lte=420&molecule_properties__rtb__lte=4", 2000),
        ("hbd=1&molecule_properties__psa__lte=45&molecule_properties__full_mwt__lte=420&molecule_properties__rtb__lte=4", 2000),
        ("hbd=0&molecule_properties__psa__lte=45&molecule_properties__full_mwt__lte=420&molecule_properties__rtb__lte=4", 1000),
    ]
    seen: set[str] = set()
    smiles_out: list[str] = []
    for q_tail, cap in queries:
        fetched = 0
        offset = 0
        while fetched < cap:
            url = f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_properties__{q_tail}&limit=1000&offset={offset}"
            try:
                req = urllib.request.Request(url, headers={"Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read())
            except Exception as exc:
                logger.warning(f"ChEMBL decoy pool fetch failed ({exc}); falling back to local pool.")
                break
            mols = payload.get("molecules") or []
            if not mols:
                break
            for item in mols:
                smi = ((item.get("molecule_structures") or {}).get("canonical_smiles") or "").strip()
                if not smi or "." in smi or smi in seen:
                    continue
                seen.add(smi)
                smiles_out.append(smi)
                fetched += 1
            if not (payload.get("page_meta") or {}).get("next"):
                break
            offset += 1000

    if smiles_out:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("canonical_smiles\n" + "\n".join(smiles_out) + "\n", encoding="utf-8")
        logger.info(f"Cached {len(smiles_out)} ChEMBL low-TPSA decoy-pool SMILES -> {cache_path}")
    return smiles_out


def audit_decoy_property_aucs(
    actives: list[dict[str, str]],
    decoys: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute 1D single-property ROC-AUC (actives vs decoys) across all 7 matched descriptors."""
    act_vecs: list[np.ndarray] = []
    for r in actives:
        m = Chem.MolFromSmiles(r["canonical_smiles"])
        if m is not None:
            act_vecs.append(_prop_vec(m))
    dec_vecs: list[np.ndarray] = []
    for d in decoys:
        m = Chem.MolFromSmiles(d["canonical_smiles"])
        if m is not None:
            dec_vecs.append(_prop_vec(m))
    if not act_vecs or not dec_vecs:
        return {}
    a_arr = np.vstack(act_vecs)
    d_arr = np.vstack(dec_vecs)
    y = np.concatenate([np.ones(len(a_arr), dtype=int), np.zeros(len(d_arr), dtype=int)])
    out: dict[str, float] = {}
    for idx, pname in enumerate(_DECOY_MATCH_PROPS):
        vals = np.concatenate([a_arr[:, idx], d_arr[:, idx]])
        out[pname] = round(roc_auc_score_exact(y, vals), 4)
    return out


def audit_decoy_multivariate_bias(
    actives: list[dict[str, str]],
    decoys: list[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Audit multivariate 7D property leakage via 5-fold stratified Random Forest CV ROC-AUC (Sieg 2019)."""
    act_vecs = [
        _prop_vec(m)
        for r in actives
        if (m := Chem.MolFromSmiles(r["canonical_smiles"])) is not None
    ]
    dec_vecs = [
        _prop_vec(m)
        for d in decoys
        if (m := Chem.MolFromSmiles(d["canonical_smiles"])) is not None
    ]
    if len(act_vecs) < 2 or len(dec_vecs) < 2:
        return {"rf_cv_auc": float("nan"), "n_splits": 0.0}
    x_mat = np.vstack([np.vstack(act_vecs), np.vstack(dec_vecs)])
    y_vec = np.concatenate([np.ones(len(act_vecs), dtype=int), np.zeros(len(dec_vecs), dtype=int)])
    k = min(int(n_splits), len(act_vecs), len(dec_vecs))
    if k < 2:
        return {"rf_cv_auc": float("nan"), "n_splits": 0.0}
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    probs = cross_val_predict(clf, x_mat, y_vec, cv=cv, method="predict_proba")[:, 1]
    return {
        "rf_cv_auc": round(float(sklearn_roc_auc_score(y_vec, probs)), 4),
        "n_splits": float(k),
    }


def generate_property_matched_decoys(
    actives: list[dict[str, str]],
    prior_smiles: list[str],
    *,
    ratio: int = 10,
    seed: int = 20261222,
    max_tc: float = 0.35,
    max_internal_tc: float = 0.60,
    cache_path: Path | None = DECOY_CACHE_PATH,
    force_rebuild: bool = False,
) -> list[dict[str, Any]]:
    """Select nearest-neighbor 7D property-matched decoys with decoy-to-decoy diversity guard.

    Excludes ``WO_Ex17`` (polyphenolic EGCG epimer) from decoy matching and from the
    ``ECFP4 Tc < max_tc`` exclusion list so decoys are not artificially pushed away from EGCG.
    Also enforces ``max_internal_tc`` between selected decoys (relaxing only if a round would
    otherwise yield no candidates) to limit redundant congeneric decoy clusters.
    """
    matchable_actives = [r for r in actives if r["compound_id"] != "WO_Ex17"]
    target_total = len(matchable_actives) * ratio
    if cache_path is not None and cache_path.exists() and not force_rebuild:
        with cache_path.open() as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        if (
            len(rows) >= int(0.90 * target_total)
            and rows
            and rows[0].get("cache_version") == DECOY_CACHE_VERSION
            and int(rows[0].get("ratio_tag", 0)) == ratio
        ):
            return rows

    act_data: list[tuple[str, np.ndarray, int]] = []
    act_fps: list[Any] = []
    act_smis: set[str] = set()
    for r in matchable_actives:
        mol = Chem.MolFromSmiles(r["canonical_smiles"])
        if mol is None:
            continue
        cs = Chem.MolToSmiles(mol, canonical=True)
        act_smis.add(cs)
        act_fps.append(_MORGAN_FP_GEN.GetFingerprint(mol))
        act_data.append((r["compound_id"], _prop_vec(mol), int(Chem.GetFormalCharge(mol))))

    rng = np.random.default_rng(seed)
    shuffled = list(prior_smiles)
    rng.shuffle(shuffled)

    cand_smiles: list[str] = []
    cand_vecs: list[np.ndarray] = []
    cand_charges: list[int] = []
    cand_tcs: list[float] = []
    cand_fps: list[Any] = []
    seen_canon: set[str] = set(act_smis)

    for smi in shuffled:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        cs = Chem.MolToSmiles(mol, canonical=True)
        if "." in cs or cs in seen_canon:
            continue
        seen_canon.add(cs)
        vec = _prop_vec(mol)
        if vec[0] < 120.0 or vec[0] > 500.0 or vec[5] > 95.0:
            continue
        fp = _MORGAN_FP_GEN.GetFingerprint(mol)
        top_tc = max(DataStructs.BulkTanimotoSimilarity(fp, act_fps))
        if top_tc >= max_tc:
            continue
        cand_smiles.append(cs)
        cand_vecs.append(vec)
        cand_charges.append(int(Chem.GetFormalCharge(mol)))
        cand_tcs.append(float(top_tc))
        cand_fps.append(fp)

    c_arr = np.vstack(cand_vecs) if cand_vecs else np.zeros((0, len(_DECOY_MATCH_PROPS)), dtype=np.float64)
    c_chg = np.asarray(cand_charges, dtype=int)
    used = np.zeros(len(cand_smiles), dtype=bool)
    selected_fps: list[Any] = []
    decoys: list[dict[str, Any]] = []

    # Round-robin 1 decoy per active per round with strict Tier-0/1/2 matching + internal Tc diversity.
    for _round in range(ratio):
        for aid, avec, achg in act_data:
            base_avail = (~used) & (c_chg == achg)
            if not np.any(base_avail):
                continue
            tier0 = (
                base_avail
                & (c_arr[:, 2] == avec[2])  # exact HBD
                & (c_arr[:, 3] == avec[3])  # exact HBA
                & (np.abs(c_arr[:, 5] - avec[5]) <= 2.0)  # exact/tight TPSA
                & (np.abs(c_arr[:, 4] - avec[4]) <= 1.0)  # tight RotB
                & (np.abs(c_arr[:, 0] - avec[0]) <= 50.0)  # MW
                & (np.abs(c_arr[:, 1] - avec[1]) <= 1.0)  # cLogP
            )
            if np.any(tier0):
                avail = tier0
            else:
                tier1 = (
                    base_avail
                    & (c_arr[:, 2] == avec[2])
                    & (np.abs(c_arr[:, 5] - avec[5]) <= 8.0)
                    & (np.abs(c_arr[:, 4] - avec[4]) <= 1.0)
                    & (np.abs(c_arr[:, 0] - avec[0]) <= 50.0)
                    & (np.abs(c_arr[:, 1] - avec[1]) <= 1.0)
                )
                if np.any(tier1):
                    avail = tier1
                else:
                    tier2 = (
                        base_avail
                        & (np.abs(c_arr[:, 2] - avec[2]) <= 1.0)
                        & (np.abs(c_arr[:, 5] - avec[5]) <= 15.0)
                        & (np.abs(c_arr[:, 4] - avec[4]) <= 2.0)
                    )
                    avail = tier2 if np.any(tier2) else base_avail
            diffs = (c_arr - avec) / _DECOY_SCALES
            dists = np.sqrt(np.sum(diffs * diffs, axis=1))
            dists[~avail] = np.inf
            order = np.argsort(dists)
            best_idx = -1
            fallback_idx = -1
            for cand_i in order:
                if not math.isfinite(dists[cand_i]):
                    break
                if fallback_idx < 0:
                    fallback_idx = int(cand_i)
                if (
                    not selected_fps
                    or max(DataStructs.BulkTanimotoSimilarity(cand_fps[cand_i], selected_fps))
                    < max_internal_tc
                ):
                    best_idx = int(cand_i)
                    break
            if best_idx < 0:
                best_idx = fallback_idx
            if best_idx < 0:
                continue
            used[best_idx] = True
            selected_fps.append(cand_fps[best_idx])
            v = c_arr[best_idx]
            decoys.append(
                {
                    "decoy_id": f"DEC_{len(decoys) + 1:04d}",
                    "matched_active_id": aid,
                    "canonical_smiles": cand_smiles[best_idx],
                    "mw": f"{v[0]:.2f}",
                    "clogp": f"{v[1]:.3f}",
                    "hbd": str(int(v[2])),
                    "hba": str(int(v[3])),
                    "rot_bonds": str(int(v[4])),
                    "tpsa": f"{v[5]:.2f}",
                    "ring_count": str(int(v[6])),
                    "formal_charge": str(achg),
                    "max_ecfp4_to_actives": f"{cand_tcs[best_idx]:.4f}",
                    "match_dist_7d": f"{float(dists[best_idx]):.3f}",
                    "ratio_tag": str(ratio),
                    "cache_version": DECOY_CACHE_VERSION,
                }
            )

    if cache_path is not None and decoys:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(decoys[0].keys())
        with cache_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(decoys)
    return decoys


def roc_auc_score_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with midrank tie handling via ``sklearn.metrics.roc_auc_score``."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    return float(sklearn_roc_auc_score(y, s))


def bedroc_score(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0) -> float:
    """Exact tie-averaged Truchon & Bayly (2007) BEDROC(alpha) on ``[0, 1]`` (zero order bias)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    if n == 0 or n_pos == 0 or n_pos == n:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Average exp(-alpha * r / n) across tied score blocks so input ordering never biases BEDROC.
    rie_num = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        n_pos_tie = int(np.sum(y_sorted[i:j] == 1))
        if n_pos_tie > 0:
            ranks_block = np.arange(i + 1, j + 1, dtype=np.float64)
            mean_weight = float(np.mean(np.exp(-alpha * ranks_block / n)))
            rie_num += n_pos_tie * mean_weight
        i = j

    ra = n_pos / n
    rie_denom = ra * (1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0)
    rie = rie_num / rie_denom
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    if abs(rie_max - rie_min) < 1e-12:
        return float("nan")
    return float(np.clip((rie - rie_min) / (rie_max - rie_min), 0.0, 1.0))


def enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, frac: float) -> float:
    """Tie-averaged Enrichment Factor at top ``frac`` (e.g., ``0.05`` for ``EF5%``)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    if n == 0 or n_pos == 0:
        return float("nan")
    k = max(1, int(math.ceil(frac * n)))
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    hits = 0.0
    i = 0
    while i < k and i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        block_size = j - i
        pos_in_block = float(np.sum(y_sorted[i:j] == 1))
        take = min(k - i, block_size)
        hits += pos_in_block * (take / block_size)
        i = j
    return float((hits / k) / (n_pos / n))


def stratified_bootstrap_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(auc, ci_low, ci_high)`` via ``scipy.stats.bootstrap(..., method="BCa")``.

    Resamples positives and negatives independently (stratified) and falls back cleanly to
    ``method="percentile"`` on degenerate inputs (all-tied scores or perfect separation).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    auc = roc_auc_score_exact(y, s)
    pos_s = s[y == 1]
    neg_s = s[y == 0]
    if len(pos_s) == 0 or len(neg_s) == 0:
        return auc, float("nan"), float("nan")
    y_b = np.concatenate([np.ones(len(pos_s), dtype=int), np.zeros(len(neg_s), dtype=int)])

    def _auc_stat(pos: np.ndarray, neg: np.ndarray) -> float:
        return float(sklearn_roc_auc_score(y_b, np.concatenate([pos, neg])))

    import warnings

    lo = float("nan")
    hi = float("nan")
    if len(pos_s) >= 2 and len(neg_s) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = scipy_bootstrap(
                    (pos_s, neg_s),
                    _auc_stat,
                    vectorized=False,
                    paired=False,
                    n_resamples=n_boot,
                    confidence_level=0.95,
                    method="BCa",
                    random_state=np.random.default_rng(seed),
                )
                lo = float(res.confidence_interval.low)
                hi = float(res.confidence_interval.high)
            except Exception:
                lo, hi = float("nan"), float("nan")
    if not (math.isfinite(lo) and math.isfinite(hi)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = scipy_bootstrap(
                (pos_s, neg_s),
                _auc_stat,
                vectorized=False,
                paired=False,
                n_resamples=n_boot,
                confidence_level=0.95,
                method="percentile",
                random_state=np.random.default_rng(seed),
            )
            lo = float(res.confidence_interval.low)
            hi = float(res.confidence_interval.high)
    return float(auc), lo, hi


# ---------------------------------------------------------------------------
# Parallel 3D Scoring Worker (RAM-safe: default <= 2 workers on 4.8 GiB WSL)
# ---------------------------------------------------------------------------

_WORKER_SCORER: NMNAT2Scorer3D | None = None
_WORKER_EGCG_FP: Any | None = None
_WORKER_TMPL_FAMILY: dict[str, str] = {}


def _init_3d_worker(force_rebuild: bool = False) -> None:
    global _WORKER_SCORER, _WORKER_EGCG_FP, _WORKER_TMPL_FAMILY
    templates = build_or_load_templates(force_rebuild=force_rebuild)
    egcg_bank = load_egcg_bank()
    _WORKER_SCORER = NMNAT2Scorer3D(templates=templates, egcg_bank=egcg_bank)
    _WORKER_TMPL_FAMILY = {
        tid: mol.GetProp("scaffold_family") if mol.HasProp("scaffold_family") else ""
        for tid, mol in templates.items()
    }
    egcg_row = [r for r in load_curated_records() if r["is_egcg"] == "1"][0]
    egcg_mol = Chem.MolFromSmiles(egcg_row["canonical_smiles"])
    _WORKER_EGCG_FP = _MORGAN_FP_GEN.GetFingerprint(egcg_mol)


def _score_one_3d_task(args: tuple[str, int, str, str, bool]) -> dict[str, Any]:
    """Score one SMILES deterministically (SMILES-hash seed) with strict LTO & LOSO columns."""
    smi, n_confs, exclude_id, exclude_family, include_esp = args
    assert _WORKER_SCORER is not None and _WORKER_EGCG_FP is not None
    seed = smiles_seed(smi)
    # Score once against ALL templates (returns per_template_combo) so we can derive exact
    # LTO (exclude self template) AND LOSO (exclude all templates of same scaffold_family) in O(1)!
    res = _WORKER_SCORER.score_smiles(smi, n_confs=n_confs, seed=seed, include_esp=include_esp)
    per_t: dict[str, float] = res.pop("per_template_combo", {})
    per_esp: dict[str, float] = res.pop("per_template_esp", {})

    # Strict Leave-Template-Out (exclude self ID)
    lto_thq = [per_t[t] for t in ("CUR_4g", "CUR_R-4b", "WO_Ex66") if t in per_t and t != exclude_id]
    lto_non = [per_t[t] for t in ("WO_Ex73", "WO_Ex23", "WO_Ex52") if t in per_t and t != exclude_id]
    lto_pool = sorted([res["egcg_combo"], *(v for t, v in per_t.items() if t != exclude_id)], reverse=True)
    res["thq_triad_lto"] = round(max(lto_thq) if lto_thq else 0.0, 4)
    res["non_thq_lto"] = round(max(lto_non) if lto_non else 0.0, 4)
    res["multi_template_top2_lto"] = round(float(np.mean(lto_pool[:2])) if len(lto_pool) >= 2 else (lto_pool[0] if lto_pool else 0.0), 4)
    if include_esp:
        lto_esp = [per_esp[t] for t in ("CUR_4g", "CUR_R-4b", "WO_Ex66") if t in per_esp and t != exclude_id]
        res["thq_triad_esp_lto"] = round(max(lto_esp), 4) if lto_esp else math.nan

    # Strict Leave-One-Scaffold-Out (exclude ALL templates sharing exclude_family)
    if exclude_family:
        loso_vals = [v for t, v in per_t.items() if t != exclude_id and _WORKER_TMPL_FAMILY.get(t, "") != exclude_family]
    else:
        loso_vals = [v for t, v in per_t.items() if t != exclude_id]
    loso_pool = sorted([res["egcg_combo"], *loso_vals], reverse=True)
    res["multi_template_top2_loso"] = round(float(np.mean(loso_pool[:2])) if len(loso_pool) >= 2 else (loso_pool[0] if loso_pool else 0.0), 4)

    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        fp = _MORGAN_FP_GEN.GetFingerprint(mol)
        res["ecfp4_to_egcg"] = round(float(DataStructs.TanimotoSimilarity(fp, _WORKER_EGCG_FP)), 4)
    else:
        res["ecfp4_to_egcg"] = 0.0
    res["canonical_smiles"] = smi
    return res


def _score_smiles_parallel(
    items: list[tuple[str, str, str]],
    *,
    n_confs: int = 15,
    workers: int | None = None,
    include_esp: bool = False,
) -> list[dict[str, Any]]:
    """Score ``[(smiles, exclude_id, exclude_family), ...]`` using up to 2 RAM-safe workers."""
    n_workers = workers if workers is not None else min(2, max(1, (os.cpu_count() or 2) - 1))
    tasks = [(smi, n_confs, ex_id, ex_fam, include_esp) for smi, ex_id, ex_fam in items]
    if n_workers <= 1 or len(tasks) <= 12:
        _init_3d_worker(False)
        return [_score_one_3d_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_3d_worker, initargs=(False,)) as ex:
        return list(ex.map(_score_one_3d_task, tasks, chunksize=max(1, len(tasks) // (n_workers * 4))))


# ---------------------------------------------------------------------------
# Benchmark Command (Pillar 2 [AI-UNREVIEWED])
# ---------------------------------------------------------------------------


def run_retrospective_benchmark(
    *,
    decoy_ratio: int = 10,
    n_confs: int = 15,
    workers: int | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run leak-free Pillar 2 retrospective benchmark (strict LTO + LOSO + 7D matched decoys)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    templates = build_or_load_templates(force_rebuild=force_rebuild)
    aligned_pairs = build_or_load_aligned_cohort(templates, force_rebuild=force_rebuild, n_confs=n_confs)
    cohort_recs = [r for r, _ in aligned_pairs]
    cohort_mols = [m for _, m in aligned_pairs]

    # Qualitative PyMOL 3D-SAR overlay ONLY (never used as quantitative ranking score)
    fmap = NMNAT2FieldMap(cohort_recs, cohort_mols)
    full_maps = fmap.build_maps()
    pymol_dir = out_dir / "pymol_3dsar"
    pml_path = export_pymol_3dsar(pymol_dir, full_maps, templates)

    # Clean primary active set: exclude T_ambig conflicted rows & WO_Ex17 EGCG epimer for decoy matching
    clean_actives = [
        r for r in cohort_recs if r.get("potency_tier", "") not in ("T_ambig",) and r["is_active"] == "1"
    ]
    prior_pool = collect_prior_smiles_pool()
    chembl_pool = collect_chembl_matched_pool(force_rebuild=force_rebuild)
    combined_pool = [*chembl_pool, *prior_pool]
    decoys = generate_property_matched_decoys(
        clean_actives,
        combined_pool,
        ratio=decoy_ratio,
        force_rebuild=force_rebuild,
    )

    # 1D single-property + 7D multivariate RF CV AUC sanity check on matched actives vs decoys
    matchable_actives = [r for r in clean_actives if r["compound_id"] != "WO_Ex17"]
    prop_aucs_all = audit_decoy_property_aucs(matchable_actives, decoys)
    mv_bias_all = audit_decoy_multivariate_bias(matchable_actives, decoys)
    clean_potent = [r for r in matchable_actives if r.get("potency_tier", "") in ("T4_50nM", "T3_500nM")]
    potent_ids = {r["compound_id"] for r in clean_potent}
    potent_decoys = [d for d in decoys if d["matched_active_id"] in potent_ids]
    prop_aucs_pot = audit_decoy_property_aucs(clean_potent, potent_decoys)
    mv_bias_pot = audit_decoy_multivariate_bias(clean_potent, potent_decoys)
    logger.info(f"Decoy 1D property AUCs (A1 all): {prop_aucs_all} | RF 7D CV AUC: {mv_bias_all}")
    logger.info(f"Decoy 1D property AUCs (A2 potent): {prop_aucs_pot} | RF 7D CV AUC: {mv_bias_pot}")

    logger.info(
        f"[AI-UNREVIEWED Pillar 2] Scoring {len(cohort_recs)} NMNAT2 compounds + "
        f"{len(decoys)} 7D-matched decoys (n_confs={n_confs}, true Shape+Color, LTO & LOSO)..."
    )
    cohort_items = [(r["canonical_smiles"], r["compound_id"], r["scaffold_family"]) for r in cohort_recs]
    decoy_items = [(d["canonical_smiles"], "", "") for d in decoys]
    cohort_3d = _score_smiles_parallel(cohort_items, n_confs=n_confs, workers=workers)
    decoy_3d = _score_smiles_parallel(decoy_items, n_confs=n_confs, workers=workers)

    rows_all: list[dict[str, Any]] = []
    for rec, sc in zip(cohort_recs, cohort_3d, strict=True):
        mol = Chem.MolFromSmiles(rec["canonical_smiles"])
        mc = compute_medchem_dmpk(mol) if mol is not None else {}
        tier = rec.get("potency_tier", "")
        is_ambig = int(tier == "T_ambig")
        is_pot = int(tier in ("T4_50nM", "T3_500nM")) if tier else int(rec["is_potent_500nM"])
        rows_all.append(
            {
                "id": rec["compound_id"],
                "matched_active_id": rec["compound_id"],
                "potency_tier": tier,
                "is_ambig": is_ambig,
                "is_active": int(rec["is_active"]),
                "is_potent": is_pot,
                "is_decoy": 0,
                "is_template": int(rec["compound_id"] in ALL_TEMPLATE_IDS),
                "scaffold_family": rec["scaffold_family"],
                "canonical_smiles": rec["canonical_smiles"],
                "ecfp4_to_egcg": sc["ecfp4_to_egcg"],
                "egcg_combo": sc["egcg_combo"],
                "egcg_shape": sc["egcg_shape"],
                "egcg_color": sc["egcg_color"],
                "egcg_tversky_combo": sc["egcg_tversky_combo"],
                "thq_triad_lto": sc["thq_triad_lto"],
                "non_thq_lto": sc["non_thq_lto"],
                "multi_template_top2_lto": sc["multi_template_top2_lto"],
                "multi_template_top2_loso": sc["multi_template_top2_loso"],
                "mw": mc.get("mw", float("nan")),
                "clogp": mc.get("clogp", float("nan")),
                "tpsa": mc.get("tpsa", float("nan")),
                "esol_logs": mc.get("esol_logs", float("nan")),
                "rule_of_cns": mc.get("rule_of_cns", 0),
                "sps": mc.get("sps", float("nan")),
            }
        )

    for drec, sc in zip(decoys, decoy_3d, strict=True):
        mol = Chem.MolFromSmiles(drec["canonical_smiles"])
        mc = compute_medchem_dmpk(mol) if mol is not None else {}
        rows_all.append(
            {
                "id": drec["decoy_id"],
                "matched_active_id": drec["matched_active_id"],
                "potency_tier": "decoy",
                "is_ambig": 0,
                "is_active": 0,
                "is_potent": 0,
                "is_decoy": 1,
                "is_template": 0,
                "scaffold_family": "prior_decoy",
                "canonical_smiles": drec["canonical_smiles"],
                "ecfp4_to_egcg": sc["ecfp4_to_egcg"],
                "egcg_combo": sc["egcg_combo"],
                "egcg_shape": sc["egcg_shape"],
                "egcg_color": sc["egcg_color"],
                "egcg_tversky_combo": sc["egcg_tversky_combo"],
                "thq_triad_lto": sc["thq_triad_lto"],
                "non_thq_lto": sc["non_thq_lto"],
                "multi_template_top2_lto": sc["multi_template_top2_lto"],
                "multi_template_top2_loso": sc["multi_template_top2_loso"],
                "mw": mc.get("mw", float("nan")),
                "clogp": mc.get("clogp", float("nan")),
                "tpsa": mc.get("tpsa", float("nan")),
                "esol_logs": mc.get("esol_logs", float("nan")),
                "rule_of_cns": mc.get("rule_of_cns", 0),
                "sps": mc.get("sps", float("nan")),
            }
        )

    df = pd.DataFrame(rows_all)
    scores_tsv = out_dir / "benchmark_scores.tsv"
    df.to_csv(scores_tsv, sep="\t", index=False)

    scorer_specs = [
        ("2D ECFP4 -> EGCG (Neg Control)", "ecfp4_to_egcg"),
        ("3D EGCG 1:1 TanimotoCombo", "egcg_combo"),
        ("3D EGCG Candidate-Fit TverskyCombo (0.2/0.8)", "egcg_tversky_combo"),
        ("3D THQ Triad Max (Strict LTO)", "thq_triad_lto"),
        ("3D Non-THQ Active Max (Strict LTO)", "non_thq_lto"),
        ("3D Multi-Template Top-2 (Strict LTO)", "multi_template_top2_lto"),
        ("3D Multi-Template Top-2 (Strict LOSO)", "multi_template_top2_loso"),
    ]

    def _eval_split(split_name: str, sub: pd.DataFrame, y_col: str) -> list[dict[str, Any]]:
        y = sub[y_col].to_numpy(dtype=int)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        out: list[dict[str, Any]] = []
        for label, col in scorer_specs:
            s = sub[col].to_numpy(dtype=np.float64)
            auc, lo, hi = stratified_bootstrap_auc(y, s)
            out.append(
                {
                    "split": split_name,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "scorer": label,
                    "col": col,
                    "auc": round(auc, 4),
                    "ci_lo": round(lo, 4),
                    "ci_hi": round(hi, 4),
                    "bedroc20": round(bedroc_score(y, s, 20.0), 4),
                    "ef5": round(enrichment_factor(y, s, 0.05), 3),
                    "ef10": round(enrichment_factor(y, s, 0.10), 3),
                }
            )
        return out

    # Strict primary splits: exclude T_ambig conflicted rows and WO_Ex17 (EGCG epimer) from decoy splits
    clean_df = df[df["is_ambig"] == 0].copy()
    sub_act_dec = clean_df[
        ((clean_df["is_active"] == 1) & (clean_df["id"] != "WO_Ex17")) | (clean_df["is_decoy"] == 1)
    ].copy()
    sub_pot_dec = clean_df[
        (clean_df["is_potent"] == 1) | ((clean_df["is_decoy"] == 1) & (clean_df["matched_active_id"].isin(potent_ids)))
    ].copy()
    sub_act_inact = clean_df[clean_df["is_decoy"] == 0].copy()
    sub_pot_inact = clean_df[(clean_df["is_potent"] == 1) | ((clean_df["is_decoy"] == 0) & (clean_df["is_active"] == 0))].copy()
    non_thq_act_mask = (clean_df["is_active"] == 1) & (clean_df["scaffold_family"] != "tetrahydroquinoxaline")
    non_thq_ids = set(clean_df.loc[non_thq_act_mask, "id"])
    sub_nonthq_inact = clean_df[non_thq_act_mask | ((clean_df["is_decoy"] == 0) & (clean_df["is_active"] == 0))].copy()
    sub_nonthq_dec = clean_df[
        (non_thq_act_mask & (clean_df["id"] != "WO_Ex17"))
        | ((clean_df["is_decoy"] == 1) & (clean_df["matched_active_id"].isin(non_thq_ids)))
    ].copy()

    # Sensitivity split: include T_ambig rows on B1/B2 to confirm conclusions don't hinge on exclusions
    sens_b2 = df[(df["is_potent"] == 1) | ((df["is_decoy"] == 0) & (df["is_active"] == 0))].copy()

    metric_rows: list[dict[str, Any]] = []
    metric_rows.extend(_eval_split("A1_CleanActives_vs_Decoys", sub_act_dec, "is_active"))
    metric_rows.extend(_eval_split("A2_CleanPotent_vs_MatchedDecoys", sub_pot_dec, "is_potent"))
    metric_rows.extend(_eval_split("B1_CleanActives_vs_RealInactives", sub_act_inact, "is_active"))
    metric_rows.extend(_eval_split("B2_CleanPotent_vs_RealInactives", sub_pot_inact, "is_potent"))
    metric_rows.extend(_eval_split("C1_NonTHQ_Actives_vs_RealInactives", sub_nonthq_inact, "is_active"))
    metric_rows.extend(_eval_split("C2_NonTHQ_Actives_vs_MatchedDecoys", sub_nonthq_dec, "is_active"))
    metric_rows.extend(_eval_split("S1_Sensitivity_WithAmbig_Potent_vs_Inact", sens_b2, "is_potent"))

    metrics_df = pd.DataFrame(metric_rows)
    metrics_tsv = out_dir / "benchmark_metrics.tsv"
    metrics_df.to_csv(metrics_tsv, sep="\t", index=False)

    baselines = potent_thq_baselines()
    _write_benchmark_report(
        out_dir / "benchmark_report.md",
        metrics_df=metrics_df,
        n_cohort=len(cohort_recs),
        n_clean_actives=len(matchable_actives),
        n_clean_potent=len(clean_potent),
        n_clean_inactives=int(((clean_df["is_decoy"] == 0) & (clean_df["is_active"] == 0)).sum()),
        n_ambig=int((df["is_ambig"] == 1).sum()),
        n_decoys=len(decoys),
        prop_aucs_all=prop_aucs_all,
        prop_aucs_pot=prop_aucs_pot,
        mv_bias_all=mv_bias_all,
        mv_bias_pot=mv_bias_pot,
        baselines=baselines,
        pml_path=pml_path,
    )
    return {
        "n_cohort": len(cohort_recs),
        "n_decoys": len(decoys),
        "prop_aucs_all": prop_aucs_all,
        "prop_aucs_pot": prop_aucs_pot,
        "mv_bias_all": mv_bias_all,
        "mv_bias_pot": mv_bias_pot,
        "metrics_tsv": str(metrics_tsv),
        "report_md": str(out_dir / "benchmark_report.md"),
        "pymol_pml": str(pml_path),
        "baselines": baselines,
    }


def _md_table_for_split(metrics_df: pd.DataFrame, split_name: str) -> str:
    sub = metrics_df[metrics_df["split"] == split_name]
    lines = [
        "| Scorer | ROC-AUC [95% Bootstrap CI] | BEDROC(20) | EF5% | EF10% |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['scorer']} | **{r['auc']:.4f}** [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | "
            f"{r['bedroc20']:.4f} | {r['ef5']:.2f} | {r['ef10']:.2f} |"
        )
    return "\n".join(lines)


def _write_benchmark_report(
    path: Path,
    *,
    metrics_df: pd.DataFrame,
    n_cohort: int,
    n_clean_actives: int,
    n_clean_potent: int,
    n_clean_inactives: int,
    n_ambig: int,
    n_decoys: int,
    prop_aucs_all: dict[str, float],
    prop_aucs_pot: dict[str, float],
    mv_bias_all: dict[str, float],
    mv_bias_pot: dict[str, float],
    baselines: dict[str, float],
    pml_path: Path,
) -> None:
    p_all_str = ", ".join(f"`{k}={v:.3f}`" for k, v in prop_aucs_all.items())
    p_pot_str = ", ".join(f"`{k}={v:.3f}`" for k, v in prop_aucs_pot.items())
    text = f"""> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.
> **Leak-Free Pillar 2 Retrospective Benchmark** (`quickCopy=True` aligned poses, true Shape+Color Combo, strict Leave-Template-Out + Leave-One-Scaffold-Out, tie-averaged BEDROC/EF, BCa bootstrap CIs, 7D property-matched diverse decoys excluding `WO_Ex17` & `T_ambig`).

# NMNAT2 Post-Hoc Bioactivity & 3D-SAR Retrospective Benchmark (Hardened)

## 1. Setup & Leakage-Control Audit

- **Curated cohort:** `{n_cohort}` tested non-EGCG NMNAT2 compounds (`{n_clean_actives}` clean non-EGCG actives, `{n_clean_potent}` clean potent `T3/T4 <= 500 nM`, `{n_clean_inactives}` clean experimental inactives, `{n_ambig}` source-conflicted `T_ambig` rows excluded from primary splits).
- **7D Nearest-Neighbor Prior Decoys (`n = {n_decoys}`):** Matched on `MW, cLogP, HBD, HBA, RotB, TPSA, RingCount` + exact formal charge + `ECFP4 Tc < 0.35` to actives + `max_internal_tc < 0.60` between decoys.
  - **1D Single-Property AUC Guard (`A1` all):** {p_all_str}
  - **1D Single-Property AUC Guard (`A2` potent-matched):** {p_pot_str}
  - **7D Multivariate Random Forest CV AUC Guard (Sieg 2019):** `A1 = {mv_bias_all.get('rf_cv_auc', float('nan')):.4f}`, `A2 = {mv_bias_pot.get('rf_cv_auc', float('nan')):.4f}`
- **Retired scorers:** `Pharm3D` removed (sub-random de-leaked enrichment + feature-count bias); `NMNAT2FieldMap` demoted to qualitative PyMOL visual-overlay export only (`{pml_path}`).
- **Potent THQ DMPK baseline (`n = {int(baselines['potent_thq_count'])}`):** median `cLogP = {baselines['potent_thq_clogp_median']:.3f}` (note Crippen `+1.0–1.3` overestimation vs experimental `1.9–2.9`), median RDKit-refitted `ESOL LogS = {baselines['potent_thq_esol_median']:.3f}`, Jeffrey-Summerfield `rule_of_cns` pass rate = `{100.0 * baselines['potent_thq_rule_of_cns_rate']:.1f}%`.

---

## 2. Table A — Clean Actives & Potent vs. 7D Property-Matched Prior Decoys

### A1. Clean Actives (`n = {n_clean_actives}`) vs. 7D Matched Decoys (`n = {n_decoys}`)
{_md_table_for_split(metrics_df, "A1_CleanActives_vs_Decoys")}

### A2. Clean Potent `<= 500 nM` (`n = {n_clean_potent}`) vs. Potent-Matched Decoys
{_md_table_for_split(metrics_df, "A2_CleanPotent_vs_MatchedDecoys")}

---

## 3. Table B — Clean Actives & Potent vs. Real Experimental Inactives (`n = {n_clean_inactives}`)

### B1. Clean Actives vs. Real Inactives
{_md_table_for_split(metrics_df, "B1_CleanActives_vs_RealInactives")}

### B2. Clean Potent `<= 500 nM` vs. Real Inactives
{_md_table_for_split(metrics_df, "B2_CleanPotent_vs_RealInactives")}

---

## 4. Table C — Non-THQ Scaffold Generalization Audit (Strict LTO & LOSO)

### C1. Non-THQ Actives vs. Real Experimental Inactives
{_md_table_for_split(metrics_df, "C1_NonTHQ_Actives_vs_RealInactives")}

### C2. Non-THQ Actives vs. Matched Decoys
{_md_table_for_split(metrics_df, "C2_NonTHQ_Actives_vs_MatchedDecoys")}

---

## 5. Sensitivity Check (Including `T_ambig` Rows on Potent vs. Inactives)
{_md_table_for_split(metrics_df, "S1_Sensitivity_WithAmbig_Potent_vs_Inact")}
"""
    path.write_text(text)


# ---------------------------------------------------------------------------
# Score Command (Hard Stage 1+2 -> Stage 3 3D First -> Soft Stage 4 Advisory)
# ---------------------------------------------------------------------------


def _resolve_input_table(target: Path) -> tuple[Path, str]:
    if target.is_dir():
        for candidate in ("final_desired_ratio_at_stop.tsv", "rl_smiles.tsv"):
            p = target / candidate
            if p.exists():
                return p, target.name
        raise FileNotFoundError(f"No final_desired_ratio_at_stop.tsv or rl_smiles.tsv in {target}")
    return target, target.stem


def score_run_or_table(
    target: Path,
    *,
    top_3d: int = 100,
    n_confs: int = 15,
    workers: int | None = None,
    out_dir: Path | None = None,
    export_pymol_top: int = 5,
) -> dict[str, Any]:
    """Run calibrated Stage 1+2 hard gates -> Stage 3 3D Shape+Color -> Soft Stage 4 annotations."""
    tsv_path, label = _resolve_input_table(target)
    dest = out_dir if out_dir is not None else (DEFAULT_OUT_DIR / f"score_{label}")
    dest.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(tsv_path, sep="\t")
    smi_col = next((c for c in ("SMILES", "canonical_smiles", "smiles") if c in raw_df.columns), None)
    if smi_col is None:
        raise ValueError(f"Could not find SMILES column in {tsv_path}; columns={list(raw_df.columns)}")

    native_rocs_col = (
        "ROCS_raw"
        if "ROCS_raw" in raw_df.columns
        else next(
            (c for c in raw_df.columns if "TanimotoCombo" in c or "TverskyCombo" in c),
            next((c for c in raw_df.columns if "ROCS" in c or "Tversky" in c or "Tanimoto" in c), None),
        )
    )

    seen: set[str] = set()
    p1_rows: list[dict[str, Any]] = []
    for _, row in raw_df.iterrows():
        smi = str(row[smi_col]).strip()
        if not smi or smi == "nan":
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        cs = Chem.MolToSmiles(mol, canonical=True)
        if cs in seen:
            continue
        seen.add(cs)
        mc = compute_medchem_dmpk(mol)
        mc["canonical_smiles"] = cs
        mc["inchikey"] = inchi.MolToInchiKey(mol)
        if native_rocs_col is not None:
            try:
                mc["native_rocs"] = round(float(row[native_rocs_col]), 4)
            except (TypeError, ValueError):
                mc["native_rocs"] = 0.0
        p1_rows.append(mc)

    df = pd.DataFrame(p1_rows)
    funnel = calibrated_survival_funnel(df)
    _, s2_mask, clean_core_mask = stage1_stage2_masks(df)
    df["passes_stage2"] = s2_mask.astype(int)
    df["advisory_clean_core"] = clean_core_mask.astype(int)

    # Stage 3: Select diverse Stage-2 survivors by native 3D ROCS (deduplicated by Murcko scaffold)
    # without turning soft DMPK advisories (advisory_clean_core) into a hard pre-selection wall.
    s2_df = df[s2_mask].copy()
    sort_cols = (
        ["native_rocs", "qed"]
        if "native_rocs" in s2_df.columns
        else ["qed"]
    )
    s2_df = s2_df.sort_values(sort_cols, ascending=False)

    top_pick = s2_df.drop_duplicates(subset=["murcko_scaffold"]).head(top_3d)
    if len(top_pick) < min(top_3d, len(s2_df)):
        remainder = s2_df.loc[~s2_df.index.isin(top_pick.index)].head(top_3d - len(top_pick))
        top_pick = pd.concat([top_pick, remainder], ignore_index=False)

    items = [(smi, "", "") for smi in top_pick["canonical_smiles"].tolist()]
    scored_3d = (
        _score_smiles_parallel(items, n_confs=n_confs, workers=workers, include_esp=True)
        if items
        else []
    )
    sc_df = pd.DataFrame(scored_3d)
    merged = top_pick.merge(sc_df, on="canonical_smiles", how="left") if len(sc_df) else top_pick.copy()
    if len(merged):
        merged = _attach_medchem_batch_columns(merged, include_lilly=True)
        merged["syba"] = [
            round(v, 3) if math.isfinite(v) else math.nan
            for v in (syba_score(s) for s in merged["canonical_smiles"].tolist())
        ]

        # Dual transparent rankings (W-03 fix):
        # 1) Blind receptor-free EGCG scaffold-hop rank (primary — zero THQ overfitting, no advisory wall).
        # 2) Multi-template LTO analog rank (secondary — explicitly labeled Brancale-series-guided;
        #    non-THQ LOSO AUC = 0.561 vs real inactives).
        merged = merged.sort_values(
            ["multi_template_top2_lto", "egcg_tversky_combo", "egcg_combo"],
            ascending=False,
        ).reset_index(drop=True)
        merged["rank_thq_analog"] = np.arange(1, len(merged) + 1)

        merged = merged.sort_values(
            ["egcg_tversky_combo", "egcg_combo", "qed"],
            ascending=False,
        ).reset_index(drop=True)
        merged["rank_egcg_hop"] = np.arange(1, len(merged) + 1)

    scored_tsv = dest / "scored_candidates.tsv"
    merged.to_csv(scored_tsv, sep="\t", index=False)

    catalog_cols = [
        c
        for c in (
            "rank_egcg_hop",
            "rank_thq_analog",
            "canonical_smiles",
            "best_egcg_stereo_smiles",
            "inchikey",
            "murcko_scaffold",
            "egcg_tversky_combo",
            "egcg_combo",
            "multi_template_top2_lto",
            "thq_triad_lto",
            "non_thq_lto",
            "egcg_esp_sim",
            "thq_triad_esp_lto",
            "advisory_clean_core",
            "ionization_ph74",
            "advisory_acid_ph74",
            "mw",
            "clogp",
            "tpsa",
            "esol_logs",
            "rule_of_cns",
            "sps",
            "syba",
            "qed",
            "sa_raw",
            "nibr_pass",
            "common_alerts_pass",
            "bredt_pass",
            "ring_infraction_pass",
            "lilly_pass",
            "lilly_demerits",
            "undef_stereo",
            "is_oxidizable_thq",
            "any_hard_sar_trap",
            "any_dmpk_liability",
            "advisory_high_clogp",
            "advisory_low_esol",
        )
        if c in merged.columns
    ]
    catalog_tsv = dest / "catalog_search_queries.tsv"
    thq_catalog_tsv = dest / "catalog_search_thq_analogs.tsv"
    merged[catalog_cols].head(25).to_csv(catalog_tsv, sep="\t", index=False)
    thq_sorted = (
        merged.sort_values("rank_thq_analog", ascending=True)
        if "rank_thq_analog" in merged.columns
        else merged
    )
    thq_sorted[catalog_cols].head(25).to_csv(thq_catalog_tsv, sep="\t", index=False)
    clean_finalists = merged[merged["advisory_clean_core"] == 1] if "advisory_clean_core" in merged.columns else merged

    # Optional qualitative PyMOL overlay of top blind EGCG hop finalists
    pml_path: Path | None = None
    if export_pymol_top > 0 and len(merged) > 0:
        templates = build_or_load_templates()
        aligned_pairs = build_or_load_aligned_cohort(templates)
        fmap = NMNAT2FieldMap([r for r, _ in aligned_pairs], [m for _, m in aligned_pairs])
        full_maps = fmap.build_maps()
        scorer = NMNAT2Scorer3D(templates=templates)
        lead_poses: list[tuple[str, Chem.Mol]] = []
        for rank, (_, frow) in enumerate(merged.head(export_pymol_top).iterrows(), start=1):
            res = scorer.score_smiles(frow["canonical_smiles"], n_confs=n_confs, include_aligned_pose=True)
            if res.get("embed_ok") and "aligned_pose" in res:
                lead_poses.append((f"lead_{rank:02d}_egcg_{res['egcg_tversky_combo']:.2f}", res["aligned_pose"]))
        if lead_poses:
            pml_path = export_pymol_3dsar(dest / "pymol_finalists", full_maps, templates, extra_leads=lead_poses)

    funnel_lines = [
        "| Stage | Count | Cumulative % | Stage-Conditional % |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for st in funnel:
        funnel_lines.append(f"| {st['stage']} | {st['count']} | {st['cum_pct']:.2f}% | {st['cond_pct']:.2f}% |")

    def _format_top_table(sub_df: pd.DataFrame) -> list[str]:
        rows_md = [
            "| Rank | EGCG Tvr | EGCG Combo | Multi-3D (THQ*) | Clean Core | pH7.4 Ion | cLogP | TPSA | SPS | SYBA* | QED | SA | Winning 3D Stereo SMILES |",
            "| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for rank, (_, r) in enumerate(sub_df.head(10).iterrows(), start=1):
            syba_v = r.get("syba", float("nan"))
            syba_s = f"{syba_v:.1f}" if pd.notna(syba_v) and math.isfinite(float(syba_v)) else "n/a"
            sps_v = r.get("sps", float("nan"))
            sps_s = f"{sps_v:.1f}" if pd.notna(sps_v) and math.isfinite(float(sps_v)) else "n/a"
            disp_smi = str(r.get("best_egcg_stereo_smiles") or r["canonical_smiles"])
            rows_md.append(
                f"| {rank} | {r.get('egcg_tversky_combo', 0):.3f} | {r.get('egcg_combo', 0):.3f} | "
                f"{r.get('multi_template_top2_lto', 0):.3f} | {int(r.get('advisory_clean_core', 0))} | "
                f"{r.get('ionization_ph74', 'neutral')} | {r.get('clogp', 0):.2f} | {r.get('tpsa', 0):.1f} | "
                f"{sps_s} | {syba_s} | {r.get('qed', 0):.2f} | {r.get('sa_raw', 0):.2f} | `{disp_smi}` |"
            )
        return rows_md

    top_egcg_lines = _format_top_table(merged)
    top_thq_lines = _format_top_table(thq_sorted)

    summary_md = dest / "score_summary.md"
    summary_md.write_text(
        f"""> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

# NMNAT2 Post-Hoc Bioactivity Triage — `{label}`

- **Input:** `{tsv_path}` (`{len(df)}` valid unique molecules)
- **Stage-2 Calibrated Survivors (`PAINS_AB=0 & Glaxo=0` + drug-like floor):** `{int(s2_mask.sum())}` (`{100.0 * s2_mask.mean():.1f}%`)
- **Stage-2b Advisory Clean Cores (diagnostic flag — NOT a hard ranking wall):** `{int(clean_core_mask.sum())}` (`{100.0 * clean_core_mask.mean():.1f}%`)
- **Stage-3 3D-Scored Diverse Survivors (stereo-enumerated `ETKDGv3` + true Shape+Color `[0, 2]` + diagnostic `espsim`/`SYBA`/`SPS`):** `{len(merged)}` (`{len(clean_finalists)}` clean cores)
- *Diagnostic notes (`*`):* `Multi-3D (THQ*)` has strict non-THQ LOSO AUC `0.561` vs real inactives (series-guided only); `SYBA*` underperforms `SAscore` (`AUC ~0.72` vs `~0.85`, `Skoraczyński 2023 [B]`); `espsim` (`Bolcato 2022 [B-]`) and `ESOL`/`rule_of_cns` are soft advisory columns only.
- **Catalog-Search Exports:** Blind EGCG Hops → `{catalog_tsv}` · Brancale-Series Analogs → `{thq_catalog_tsv}`
- **PyMOL Qualitative Overlay:** `{pml_path if pml_path else "none"}`

## Pillar 1 — Calibrated Survival Funnel

{chr(10).join(funnel_lines)}

## Pillar 3A — Top 10 Blind EGCG 3D Scaffold-Hop Finalists (Primary — Zero THQ Bias)

{chr(10).join(top_egcg_lines)}

## Pillar 3B — Top 10 Multi-Template Analog Finalists (Brancale-Series-Guided Reference)

{chr(10).join(top_thq_lines)}
"""
    )
    return {
        "label": label,
        "n_unique": len(df),
        "n_stage2": int(s2_mask.sum()),
        "n_clean_core": int(clean_core_mask.sum()),
        "n_scored_3d": len(merged),
        "n_clean_3d": len(clean_finalists),
        "top1_egcg_tversky": float(merged["egcg_tversky_combo"].iloc[0]) if len(merged) else 0.0,
        "top1_multi3d": float(thq_sorted["multi_template_top2_lto"].iloc[0]) if len(thq_sorted) else 0.0,
        "median_multi3d": float(merged["multi_template_top2_lto"].median()) if len(merged) else 0.0,
        "median_egcg_tvr": float(clean_finalists["egcg_tversky_combo"].median()) if len(clean_finalists) else 0.0,
        "funnel": funnel,
        "summary_md": str(summary_md),
        "scored_tsv": str(scored_tsv),
        "catalog_tsv": str(catalog_tsv),
        "pymol_pml": str(pml_path) if pml_path else "",
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="NMNAT2 3-pillar post-hoc bioactivity & 3D-SAR evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mmp = sub.add_parser("mmps", help="Extract same-concentration rdMMPA activity cliffs from curated NMNAT2 TSV")
    p_mmp.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "nmnat2_experimental_mmps.tsv")
    p_mmp.add_argument("--min-delta", type=float, default=0.35)
    p_mmp.add_argument("--max-cuts", type=int, default=2)

    p_bench = sub.add_parser("benchmark", help="Run [AI-UNREVIEWED] leak-free Pillar 2 retrospective benchmark")
    p_bench.add_argument("--decoy-ratio", type=int, default=10)
    p_bench.add_argument("--n-confs", type=int, default=15)
    p_bench.add_argument("--workers", type=int, default=None)
    p_bench.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_bench.add_argument("--force-rebuild", action="store_true")

    p_score = sub.add_parser("score", help="Score a DrugEx run directory or SMILES TSV through Pillars 1 & 3")
    p_score.add_argument("target", type=Path)
    p_score.add_argument("--top-3d", type=int, default=100)
    p_score.add_argument("--n-confs", type=int, default=15)
    p_score.add_argument("--workers", type=int, default=None)
    p_score.add_argument("--out-dir", type=Path, default=None)
    p_score.add_argument("--pymol-top", type=int, default=5)

    args = parser.parse_args(argv)
    if args.cmd == "mmps":
        cliffs = extract_experimental_mmps(min_fold_delta=args.min_delta, max_cuts=args.max_cuts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if cliffs:
            with args.out.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(cliffs[0].keys()), delimiter="\t")
                writer.writeheader()
                writer.writerows(cliffs)
        logger.info(f"Extracted {len(cliffs)} same-concentration rdMMPA activity cliffs -> {args.out}")
        for c in cliffs[:15]:
            logger.info(
                f"  [{c['shared_concentration']}] {c['id_strong']} ({c['fold_strong']}) -> "
                f"{c['id_weak']} ({c['fold_weak']}, d={c['fold_delta']:.2f}) | {c['transform']}"
            )
    elif args.cmd == "benchmark":
        res = run_retrospective_benchmark(
            decoy_ratio=args.decoy_ratio,
            n_confs=args.n_confs,
            workers=args.workers,
            out_dir=args.out_dir,
            force_rebuild=args.force_rebuild,
        )
        logger.info(f"Benchmark finished: {res}")
    elif args.cmd == "score":
        res = score_run_or_table(
            args.target,
            top_3d=args.top_3d,
            n_confs=args.n_confs,
            workers=args.workers,
            out_dir=args.out_dir,
            export_pymol_top=args.pymol_top,
        )
        logger.info(
            f"Score finished [{res['label']}]: unique={res['n_unique']}, stage2={res['n_stage2']}, "
            f"clean_core={res['n_clean_core']}, 3D={res['n_scored_3d']}, top1={res['top1_multi3d']:.3f} -> {res['summary_md']}"
        )


if __name__ == "__main__":
    main()
