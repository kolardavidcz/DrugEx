"""RL selectivity and Prior-p90 decoy-ceiling guardrail for reference-conformer selectors.

Tests whether top experimental ``CONFORGE`` and ``ETKDGv3`` reference-bank selectors from
our Platinum Diverse TFD/RMSD/ROCS benchmark inflate background random-decoy ``ComboT``
(``Prior p90 / p95 / mean``; Kim et al. 2012) or preserve/improve RL signal-to-decoy
separation and held-out human ``NMNAT2`` wet-lab bioactivity enrichment.

Two matched-engine experiments (reference and candidates always share the same engine):
- **Part A — EGCG Target Guardrail:** EGCG reference banks (``K = 1, 2, 4``) scored
  against ``150`` DrugEx Papyrus prior decoys (``C = 8 / isomer``) plus all ``105``
  held-out wet-lab tested human ``NMNAT2`` analogs (``C = 10 / isomer``, ``40`` active,
  ``22`` potent ``<= 500 nM``), plus EGCG self-recovery.
- **Part B — Multi-Query Generalizability Guardrail:** ``12`` stratified DrugEx prior
  reference queries (``4`` rigid, ``4`` intermediate, ``4`` flexible) scored against
  ``80`` DrugEx prior decoys + self-recovery (``C = 5 / isomer``), measuring paired
  ``Prior p90``, ``Delta Prior p90``, ``Self - Prior p90``, ``Z_self``, and ``Top-1%``
  ranking across selectors.

Deduplicates identical reference conformers (``heavy-atom RMSD < 0.05 A``) across all
selectors of the same engine so every ``(candidate, unique_ref_pose)`` pair is aligned
by ``rdShapeAlign(fdef)`` at most once.

Usage::

    python -m _david.code.micro_studies.conformer.prior_selectivity_guardrail
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.ML.Cluster import Butina
from rdkit.ML.Scoring import Scoring
from scipy.stats import mannwhitneyu, wilcoxon

from _david.code.micro_studies.conformer.conforge_experimental_tfd_study import (
    _boltzmann_weights,
    _build_rocs_distance_matrix,
    _greedy_radius_order,
    _pairwise_tfd_matrix,
    _smart_e5_order,
    _weighted_pam_kmedoids,
)
from _david.code.micro_studies.conformer.platinum_ref_selection import (
    MAX_RMS_MATCHES,
    _build_heavy_stack,
    _pairwise_rmsd_condensed,
    _single_point_mmff94s_noestat_energies,
)
from _david.code.rl.config import PROJECT_ROOT, REFERENCE_EMBED_SEED
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import pubchem3d_rmsd_cutoff, stereo_smiles
from _david.code.rl.scorers.rocs import (
    _prepare_query_mol_fixed,
    _prepare_ref_mol_no_norm,
    pair_scores,
)
from drugex.training.scorers.parallel import pool_context

logger = logging.getLogger(__name__)

PRIOR_MOL_TSV = (
    PROJECT_ROOT
    / "_david"
    / "results"
    / "studies"
    / "conformer"
    / "20261117_2219_prior1000_cross_rule_b"
    / "molecules.tsv"
)
NMNAT2_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "prior_selectivity_guardrail"
)
EGCG_SMILES = "O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1"

CF_SELECTORS: tuple[str, ...] = (
    "CF_Def_1.0xRP",
    "CF_Best_1.0xRP",
    "CF_Best_1.5xRP",
    "CF_Boltz_KMed_TFD",
    "CF_Boltz_KMed_ROCS",
)
ETKDG_SELECTORS: tuple[str, ...] = (
    "ETKDG_Butina_1.0xRP",
    "ETKDG_SP_1.0xRP",
)
BUDGETS: tuple[int, ...] = (1, 2, 4)

_W_CG_CAND: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None
_W_REF_PREPS: dict[str, list[list[tuple[Any, float, float]]]] = {}
_W_REF_MOLS: dict[str, list[Chem.Mol]] = {}


@dataclass(frozen=True)
class GuardrailConfig:
    """Immutable settings for the RL selectivity / Prior-p90 guardrail study."""

    out_dir: Path = DEFAULT_OUT_DIR
    n_egcg_decoys: int = 120
    egcg_decoy_confs: int = 8
    nmnat2_confs: int = 10
    nmnat2_limit: int = 0
    n_general_queries: int = 9
    n_general_decoys: int = 60
    general_confs: int = 5
    max_isomers: int = 4
    seed: int = 42
    n_jobs: int = -1


def _init_score_worker(ref_blocks_by_group: dict[str, list[str]]) -> None:
    """Initialize CDPKit candidate generator and pre-prepare unique reference poses per worker."""
    global _W_CG_CAND, _W_CChem, _W_CBase, _W_ConfGen, _W_REF_PREPS, _W_REF_MOLS
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase = CBase
    _W_CChem = CChem
    _W_ConfGen = ConfGen

    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.minRMSD = 0.5
    s.energyWindow = 15.0
    s.maxNumOutputConformers = 15
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = 10_000
    _W_CG_CAND = cg

    _W_REF_MOLS = {}
    _W_REF_PREPS = {}
    for group_key, blocks in ref_blocks_by_group.items():
        mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in blocks]
        _W_REF_MOLS[group_key] = mols
        _W_REF_PREPS[group_key] = [_prepare_ref_mol_no_norm(m, True, False, "fdef") for m in mols]


def _make_conforge_pool(
    smi: str,
    *,
    sample_tol: bool,
    min_rmsd: float,
    energy_win: float,
    max_out: int,
) -> tuple[list[Chem.Mol], list[float]]:
    """Generate a single-isomer stereo-verified CONFORGE reference pool on the main process."""
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    m2d = Chem.MolFromSmiles(smi)
    if m2d is None:
        return [], []
    # Pick first enumerated stereoisomer if query SMILES has unspecified stereo
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=1)
        )
    )
    iso = isos[0] if isos else m2d
    iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)

    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = bool(sample_tol)
    s.minRMSD = float(min_rmsd)
    s.energyWindow = float(energy_win)
    s.maxNumOutputConformers = int(max_out)
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = 20_000

    cmol = CChem.BasicMolecule()
    if not CChem.parseSMILES(iso_smi, cmol):
        return [], []
    ConfGen.prepareForConformerGeneration(cmol)
    cg.generate(cmol)
    n_gen = int(cg.getNumConformers())
    if n_gen == 0:
        return [], []
    raw_e = [float(cg.getConformer(i).getEnergy()) for i in range(n_gen)]
    cg.setConformers(cmol)
    oss = CBase.StringIOStream()
    w = CChem.SDFMolecularGraphWriter(oss)
    CChem.setMultiConfExportParameter(w, True)
    CChem.setCoordinatesDimensionParameter(w, 3)
    w.write(cmol)
    w.close()
    sup = Chem.SDMolSupplier()
    sup.SetData(oss.getvalue(), removeHs=False, sanitize=True)
    mols: list[Chem.Mol] = []
    energies: list[float] = []
    for idx, (rd, e_val) in enumerate(zip(sup, raw_e)):
        if rd is None:
            continue
        if idx < 60 and stereo_smiles(rd) != iso_smi:
            continue
        mols.append(rd)
        energies.append(e_val)
    return mols, energies


def _build_query_banks(
    smi: str, *, include_all_cf: bool = False
) -> tuple[
    list[Chem.Mol],
    dict[str, dict[int, list[int]]],
    list[Chem.Mol],
    dict[str, dict[int, list[int]]],
]:
    """Build deduplicated unique reference conformer lists + selector index maps for one query."""
    m2d = Chem.MolFromSmiles(smi)
    assert m2d is not None
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=1)
        )
    )
    iso = isos[0] if isos else m2d
    iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
    rmsd_pred = pubchem3d_rmsd_cutoff(iso)

    # --- CONFORGE reference selectors ---
    def_mols, def_e = _make_conforge_pool(
        iso_smi, sample_tol=False, min_rmsd=rmsd_pred, energy_win=20.0, max_out=100
    )
    best_mols, best_e = _make_conforge_pool(
        iso_smi, sample_tol=True, min_rmsd=0.3, energy_win=15.0, max_out=200
    )
    cf_banks_raw: dict[str, dict[int, list[Chem.Mol]]] = {}
    if def_mols:
        cf_banks_raw["CF_Def_1.0xRP"] = {k: def_mols[:k] for k in BUDGETS}
        if include_all_cf:
            cap_d = min(len(def_mols), 60)
            _, r_def = _pairwise_rmsd_condensed(_build_heavy_stack(def_mols[:cap_d]))
            s_def = _smart_e5_order(r_def, def_e[:cap_d], 4)
            cf_banks_raw["CF_Def_SmartE5"] = {k: [def_mols[i] for i in s_def[:k]] for k in BUDGETS}
    if best_mols:
        cap_b = min(len(best_mols), 60)
        sub_b, sub_e = best_mols[:cap_b], best_e[:cap_b]
        hb = _build_heavy_stack(sub_b)
        _, r_b = _pairwise_rmsd_condensed(hb)
        t_b = _pairwise_tfd_matrix(hb)
        wb = _boltzmann_weights(sub_e, 2.0)

        i10 = _greedy_radius_order(r_b, range(cap_b), rmsd_pred, 4)
        cf_banks_raw["CF_Best_1.0xRP"] = {k: [sub_b[i] for i in i10[:k]] for k in BUDGETS}
        i15 = _greedy_radius_order(r_b, range(cap_b), 1.5 * rmsd_pred, 4)
        cf_banks_raw["CF_Best_1.5xRP"] = {k: [sub_b[i] for i in i15[:k]] for k in BUDGETS}
        if include_all_cf:
            cf_banks_raw["CF_Boltz_KMed_RMSD"] = {
                k: [sub_b[i] for i in _weighted_pam_kmedoids(r_b, wb, k)] for k in BUDGETS
            }
        cf_banks_raw["CF_Boltz_KMed_TFD"] = {
            k: [sub_b[i] for i in _weighted_pam_kmedoids(t_b, wb, k)] for k in BUDGETS
        }

        e0 = min(sub_e)
        win10 = [i for i in range(cap_b) if sub_e[i] - e0 <= 10.0] or [0]
        r_idx = _greedy_radius_order(r_b, win10, 0.5, 20) or [0]
        r_mols = [sub_b[i] for i in r_idx]
        r_w = _boltzmann_weights([sub_e[i] for i in r_idx], 2.0)
        r_d = _build_rocs_distance_matrix(r_mols)
        cf_banks_raw["CF_Boltz_KMed_ROCS"] = {
            k: [r_mols[i] for i in _weighted_pam_kmedoids(r_d, r_w, k)] for k in BUDGETS
        }

    # --- ETKDGv3 reference selectors (M = 100 unpruned) ---
    emb = Chem.AddHs(Chem.Mol(iso))
    p = AllChem.ETKDGv3()
    p.randomSeed = REFERENCE_EMBED_SEED
    p.numThreads = 1
    p.pruneRmsThresh = -1.0
    p.timeout = 40
    AllChem.EmbedMultipleConfs(emb, numConfs=100, params=p)
    if emb.GetNumConformers() == 0:
        p.useRandomCoords = True
        AllChem.EmbedMultipleConfs(emb, numConfs=100, params=p)
    etk_pool: list[Chem.Mol] = []
    for c in emb.GetConformers():
        if c.GetId() < 0:
            continue
        s = Chem.Mol(emb, True)
        s.AddConformer(c, assignId=True)
        etk_pool.append(s)

    etk_banks_raw: dict[str, dict[int, list[Chem.Mol]]] = {}
    if etk_pool:
        he = _build_heavy_stack(etk_pool)
        dists, r_e = _pairwise_rmsd_condensed(he)
        clusters = (
            ((0,),)
            if len(etk_pool) == 1
            else Butina.ClusterData(
                dists, len(etk_pool), rmsd_pred, isDistData=True, reordering=True
            )
        )
        but = [int(c[0]) for c in clusters[:4]]
        etk_banks_raw["ETKDG_Butina_1.0xRP"] = {k: [etk_pool[i] for i in but[:k]] for k in BUDGETS}

        emb_sp = Chem.Mol(etk_pool[0], True)
        for m in etk_pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_ord = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        sp_val = [i for i in sp_ord if stereo_smiles(etk_pool[i]) == iso_smi] or sp_ord
        sp_idx = _greedy_radius_order(r_e, sp_val, rmsd_pred, 4)
        etk_banks_raw["ETKDG_SP_1.0xRP"] = {k: [etk_pool[i] for i in sp_idx[:k]] for k in BUDGETS}

    def _dedup(
        raw_map: dict[str, dict[int, list[Chem.Mol]]],
    ) -> tuple[list[Chem.Mol], dict[str, dict[int, list[int]]]]:
        uniq_full: list[Chem.Mol] = []
        uniq_nh: list[Chem.Mol] = []
        idx_map: dict[str, dict[int, list[int]]] = {}
        for sel_name, by_k in raw_map.items():
            idx_map[sel_name] = {}
            for k, mols_k in by_k.items():
                ids: list[int] = []
                for m in mols_k:
                    mh = Chem.RemoveHs(Chem.Mol(m))
                    found = -1
                    for ui, unh in enumerate(uniq_nh):
                        if (
                            float(
                                rdMolAlign.GetBestRMS(
                                    Chem.Mol(mh), Chem.Mol(unh), maxMatches=MAX_RMS_MATCHES
                                )
                            )
                            < 0.05
                        ):
                            found = ui
                            break
                    if found < 0:
                        found = len(uniq_full)
                        uniq_full.append(m)
                        uniq_nh.append(mh)
                    ids.append(found)
                idx_map[sel_name][k] = ids
        return uniq_full, idx_map

    cf_uniq, cf_map = _dedup(cf_banks_raw)
    etk_uniq, etk_map = _dedup(etk_banks_raw)
    return cf_uniq, cf_map, etk_uniq, etk_map


def _gen_cand_conforge(smi: str, max_c: int, max_isomers: int) -> list[Chem.Mol]:
    """Generate matched RL-style CONFORGE candidates (0.5 A, E <= 15) inside worker."""
    m2d = Chem.MolFromSmiles(smi)
    if m2d is None:
        return []
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=max_isomers)
        )
    ) or [m2d]
    _W_CG_CAND.settings.maxNumOutputConformers = int(max_c)
    out: list[Chem.Mol] = []
    for iso in isos:
        iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
        cmol = _W_CChem.BasicMolecule()
        if not _W_CChem.parseSMILES(iso_smi, cmol):
            continue
        _W_ConfGen.prepareForConformerGeneration(cmol)
        _W_CG_CAND.generate(cmol)
        if int(_W_CG_CAND.getNumConformers()) == 0:
            continue
        _W_CG_CAND.setConformers(cmol)
        oss = _W_CBase.StringIOStream()
        w = _W_CChem.SDFMolecularGraphWriter(oss)
        _W_CChem.setMultiConfExportParameter(w, True)
        _W_CChem.setCoordinatesDimensionParameter(w, 3)
        w.write(cmol)
        w.close()
        sup = Chem.SDMolSupplier()
        sup.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        out.extend([m for m in sup if m is not None][:max_c])
    return out


def _gen_cand_etkdg(smi: str, max_c: int, max_isomers: int, seed: int) -> list[Chem.Mol]:
    """Generate matched RL-style pure ETKDGv3 candidates (0.5 A pruning) inside worker."""
    m2d = Chem.MolFromSmiles(smi)
    if m2d is None:
        return []
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=max_isomers)
        )
    ) or [m2d]
    out: list[Chem.Mol] = []
    for iso_i, iso in enumerate(isos):
        emb = Chem.AddHs(Chem.Mol(iso))
        p = AllChem.ETKDGv3()
        p.randomSeed = int(seed + iso_i)
        p.numThreads = 1
        p.pruneRmsThresh = 0.5
        p.timeout = 15
        AllChem.EmbedMultipleConfs(emb, numConfs=int(max_c), params=p)
        if emb.GetNumConformers() == 0:
            p.useRandomCoords = True
            AllChem.EmbedMultipleConfs(emb, numConfs=int(max_c), params=p)
        for conf in emb.GetConformers():
            if conf.GetId() < 0:
                continue
            s = Chem.Mol(emb, True)
            s.AddConformer(conf, assignId=True)
            out.append(s)
            if len(out) >= max_c * len(isos):
                break
    return out


def _score_candidate_worker(
    args: tuple[str, str, int, int, list[str], int],
) -> tuple[str, dict[str, list[float]], dict[str, list[float]]]:
    """Score one candidate molecule against all unique CONFORGE & ETKDG ref poses in ``groups``."""
    mol_id, smi, max_c, max_isomers, group_keys, seed = args
    cf_cands = _gen_cand_conforge(smi, max_c, max_isomers)
    etk_cands = _gen_cand_etkdg(smi, max_c, max_isomers, seed)

    cf_pqs = [_prepare_query_mol_fixed(m, True, False, "fdef", False) for m in cf_cands]
    etk_pqs = [_prepare_query_mol_fixed(m, True, False, "fdef", False) for m in etk_cands]

    cf_scores: dict[str, list[float]] = {}
    etk_scores: dict[str, list[float]] = {}
    for gk in group_keys:
        cf_key = f"{gk}::cf"
        if cf_key in _W_REF_PREPS:
            ref_preps = _W_REF_PREPS[cf_key]
            ref_mols = _W_REF_MOLS[cf_key]
            vec: list[float] = []
            for rm, rp in zip(ref_mols, ref_preps):
                best = 0.0
                for cm, pq in zip(cf_cands, cf_pqs):
                    st, ct, _, _ = pair_scores(
                        cm, rm, opt_param=0.5, use_colors=True, color_ff="fdef",
                        _prepared_query=pq, _prepared_ref=rp,
                    )
                    val = st + ct
                    if val > best:
                        best = val
                vec.append(float(best))
            cf_scores[gk] = vec

        etk_key = f"{gk}::etk"
        if etk_key in _W_REF_PREPS:
            ref_preps = _W_REF_PREPS[etk_key]
            ref_mols = _W_REF_MOLS[etk_key]
            vec = []
            for rm, rp in zip(ref_mols, ref_preps):
                best = 0.0
                for cm, pq in zip(etk_cands, etk_pqs):
                    st, ct, _, _ = pair_scores(
                        cm, rm, opt_param=0.5, use_colors=True, color_ff="fdef",
                        _prepared_query=pq, _prepared_ref=rp,
                    )
                    val = st + ct
                    if val > best:
                        best = val
                vec.append(float(best))
            etk_scores[gk] = vec
    return mol_id, cf_scores, etk_scores


def _roc_auc_and_cliffs_d(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return ``(ROC_AUC, BEDROC_20, Cliffs_delta)`` for binary labels ``{0, 1}``."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")
    u_stat = float(mannwhitneyu(pos, neg, alternative="two-sided").statistic)
    auc = u_stat / (len(pos) * len(neg))
    cliffs = 2.0 * auc - 1.0
    order = np.argsort(-scores)
    ranked = [[int(labels[i])] for i in order]
    bedroc = float(Scoring.CalcBEDROC(ranked, 0, 20.0))
    return auc, bedroc, cliffs


def _max_over_indices(vec: Sequence[float], idxs: Sequence[int]) -> float:
    if not vec or not idxs:
        return float("nan")
    return float(max(vec[i] for i in idxs))


def run_guardrail(cfg: GuardrailConfig) -> None:
    """Execute Part A (EGCG + NMNAT2) and Part B (12 stratified prior queries) guardrails."""
    RDLogger.DisableLog("rdApp.*")
    t_all = time.perf_counter()
    prior_df = pd.read_csv(PRIOR_MOL_TSV, sep="\t")
    nmnat2_df = pd.read_csv(NMNAT2_TSV, sep="\t")
    nmnat2_test = nmnat2_df[(nmnat2_df["is_tested"] == 1) & (nmnat2_df["is_egcg"] == 0)].copy()
    if cfg.nmnat2_limit > 0:
        nmnat2_test = nmnat2_test.iloc[: cfg.nmnat2_limit].copy()

    rng = np.random.default_rng(cfg.seed)
    non_ref = prior_df[prior_df["is_reference"] == 0].reset_index(drop=True)
    decoy_idx = sorted(int(i) for i in rng.choice(len(non_ref), size=cfg.n_egcg_decoys, replace=False))
    egcg_decoys = [
        (f"prior_{int(non_ref.loc[i, 'mol_idx']):04d}", str(non_ref.loc[i, "canonical_smiles"]))
        for i in decoy_idx
    ]
    gen_decoys = egcg_decoys[: cfg.n_general_decoys]

    # Select 12 stratified general prior queries (4 rigid, 4 intermediate, 4 flexible)
    ref_pool = prior_df[prior_df["is_reference"] == 1].copy()
    per_tier = max(1, cfg.n_general_queries // 3)
    gen_queries: list[tuple[str, str, str]] = []
    for tier in ("rigid", "intermediate", "flexible"):
        sub = ref_pool[ref_pool["flexibility_class"] == tier].reset_index(drop=True)
        picks = sorted(int(i) for i in rng.choice(len(sub), size=min(per_tier, len(sub)), replace=False))
        for p in picks:
            gen_queries.append(
                (
                    f"q_{int(sub.loc[p, 'mol_idx']):04d}",
                    str(sub.loc[p, "canonical_smiles"]),
                    tier,
                )
            )

    logger.info(
        f"Building deduplicated reference banks for EGCG + {len(gen_queries)} stratified prior queries..."
    )
    ref_blocks: dict[str, list[str]] = {}
    sel_maps: dict[str, tuple[dict[str, dict[int, list[int]]], dict[str, dict[int, list[int]]]]] = {}

    cf_u, cf_m, etk_u, etk_m = _build_query_banks(EGCG_SMILES, include_all_cf=True)
    ref_blocks["EGCG::cf"] = [Chem.MolToMolBlock(m) for m in cf_u]
    ref_blocks["EGCG::etk"] = [Chem.MolToMolBlock(m) for m in etk_u]
    sel_maps["EGCG"] = (cf_m, etk_m)
    logger.info(
        f"  EGCG unique ref poses: CONFORGE={len(cf_u)} (7 selectors), ETKDG={len(etk_u)} (2 selectors)"
    )

    gen_query_keys: list[str] = []
    for qid, qsmi, qtier in gen_queries:
        cu, cm, eu, em = _build_query_banks(qsmi, include_all_cf=False)
        ref_blocks[f"{qid}::cf"] = [Chem.MolToMolBlock(m) for m in cu]
        ref_blocks[f"{qid}::etk"] = [Chem.MolToMolBlock(m) for m in eu]
        sel_maps[qid] = (cm, em)
        gen_query_keys.append(qid)
        logger.info(f"  {qid} ({qtier}): CF uniq={len(cu)}, ETKDG uniq={len(eu)}")

    workers = resolve_workers(cfg.n_jobs)
    # Build worker tasks:
    # 1. EGCG self + 150 prior decoys (scored against EGCG) + 105 NMNAT2 (scored against EGCG)
    # 2. 80 general decoys + 12 query self molecules (scored against all 12 general queries)
    tasks_a: list[tuple[str, str, int, int, list[str], int]] = [
        ("EGCG_SELF", EGCG_SMILES, cfg.nmnat2_confs, cfg.max_isomers, ["EGCG"], 7000)
    ]
    for i, (did, dsmi) in enumerate(egcg_decoys):
        tasks_a.append((did, dsmi, cfg.egcg_decoy_confs, cfg.max_isomers, ["EGCG"], 8000 + i * 10))
    for i, r in enumerate(nmnat2_test.itertuples(index=False)):
        tasks_a.append(
            (f"NM_{r.compound_id}", str(r.canonical_smiles), cfg.nmnat2_confs, cfg.max_isomers, ["EGCG"], 12000 + i * 10)
        )

    tasks_b: list[tuple[str, str, int, int, list[str], int]] = []
    for i, (did, dsmi) in enumerate(gen_decoys):
        tasks_b.append(
            (f"B_{did}", dsmi, cfg.general_confs, cfg.max_isomers, gen_query_keys, 20000 + i * 10)
        )
    for i, (qid, qsmi, _) in enumerate(gen_queries):
        tasks_b.append((f"SELF_{qid}", qsmi, cfg.general_confs, cfg.max_isomers, [qid], 30000 + i * 10))

    all_tasks = tasks_a + tasks_b
    logger.info(
        f"Scoring {len(tasks_a)} Part-A (EGCG/Prior/NMNAT2) + {len(tasks_b)} Part-B (12-query Prior) "
        f"tasks on {workers} workers..."
    )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt = cfg.out_dir / "raw_scores.jsonl"
    cf_res: dict[str, dict[str, list[float]]] = {}
    etk_res: dict[str, dict[str, list[float]]] = {}
    with (
        raw_ckpt.open("w", encoding="utf-8") as ckpt_f,
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=pool_context(),
            initializer=_init_score_worker,
            initargs=(ref_blocks,),
        ) as pool,
    ):
        for done, (mid, cs, es) in enumerate(pool.map(_score_candidate_worker, all_tasks, chunksize=2), 1):
            cf_res.setdefault(mid, {}).update(cs)
            etk_res.setdefault(mid, {}).update(es)
            ckpt_f.write(json.dumps({"id": mid, "cf": cs, "etk": es}) + "\n")
            if done % 25 == 0 or done == len(all_tasks):
                ckpt_f.flush()
            if done % 50 == 0 or done == len(all_tasks):
                el = time.perf_counter() - t_all
                eta = (len(all_tasks) - done) / max(done / max(el, 1e-6), 1e-6)
                logger.info(
                    f"Progress: {done}/{len(all_tasks)} ({100.0 * done / len(all_tasks):.1f}%) | "
                    f"elapsed {el:.1f}s | ETA {eta / 60:.1f} min"
                )

    # ------------------------------------------------------------------
    # Aggregate Part A: EGCG Prior Decoy Ceiling + NMNAT2 Wet-Lab
    # ------------------------------------------------------------------
    egcg_cf_map, egcg_etk_map = sel_maps["EGCG"]
    nm_ids = [f"NM_{cid}" for cid in nmnat2_test["compound_id"]]
    nm_act = nmnat2_test["is_active"].to_numpy(dtype=int)
    nm_pot = nmnat2_test["is_potent_500nM"].to_numpy(dtype=int)
    nm_tiers = nmnat2_test["potency_tier"].astype(str).to_numpy()
    nm_clean_mask = nm_tiers != "T_ambig"
    nm_pot_known_mask = nm_clean_mask & (nm_tiers != "T2u_5uM_500nM_untested")
    nm_pot_pos = np.isin(nm_tiers, ["T3_500nM", "T4_50nM"]).astype(int)
    decoy_ids = [did for did, _ in egcg_decoys]

    part_a_rows: list[dict[str, Any]] = []
    for engine, smap, res_dict in (
        ("CONFORGE", egcg_cf_map, cf_res),
        ("ETKDGv3", egcg_etk_map, etk_res),
    ):
        for sel_name, by_k in smap.items():
            for k in BUDGETS:
                idxs = by_k[k]
                dec_scores = np.array(
                    [_max_over_indices(res_dict[d]["EGCG"], idxs) for d in decoy_ids], dtype=float
                )
                dec_scores = dec_scores[np.isfinite(dec_scores)]
                self_sc = _max_over_indices(res_dict["EGCG_SELF"]["EGCG"], idxs)
                nm_scores = np.array(
                    [_max_over_indices(res_dict[nid]["EGCG"], idxs) for nid in nm_ids], dtype=float
                )
                p90 = float(np.percentile(dec_scores, 90))
                p95 = float(np.percentile(dec_scores, 95))
                pmean = float(np.mean(dec_scores))
                pstd = float(np.std(dec_scores, ddof=1))
                auc_all, bed_all, cliffs_all = _roc_auc_and_cliffs_d(
                    nm_scores[nm_clean_mask], nm_act[nm_clean_mask]
                )
                auc_pot, bed_pot, _ = _roc_auc_and_cliffs_d(
                    nm_scores[nm_pot_known_mask], nm_pot_pos[nm_pot_known_mask]
                )
                act_mean = float(np.mean(nm_scores[nm_clean_mask & (nm_act == 1)]))
                part_a_rows.append(
                    {
                        "engine": engine,
                        "selector": sel_name,
                        "k": k,
                        "k_eff": len(idxs),
                        "prior_mean": round(pmean, 4),
                        "prior_p90": round(p90, 4),
                        "prior_p95": round(p95, 4),
                        "prior_max": round(float(np.max(dec_scores)), 4),
                        "egcg_self": round(self_sc, 4),
                        "self_minus_p90": round(self_sc - p90, 4),
                        "z_self": round((self_sc - pmean) / max(pstd, 1e-9), 2),
                        "nm_auc_all40": round(auc_all, 4),
                        "nm_auc_pot22": round(auc_pot, 4),
                        "nm_bedroc20": round(bed_all, 4),
                        "nm_cliffs_d": round(cliffs_all, 4),
                        "nm_act_minus_p90": round(act_mean - p90, 4),
                    }
                )

    # ------------------------------------------------------------------
    # Aggregate Part B: 12 Stratified Prior Queries x 80 Prior Decoys
    # ------------------------------------------------------------------
    gen_decoy_ids = [f"B_{did}" for did, _ in gen_decoys]
    part_b_per_q: list[dict[str, Any]] = []
    for qid, _, qtier in gen_queries:
        cm, em = sel_maps[qid]
        for engine, smap, res_dict in (("CONFORGE", cm, cf_res), ("ETKDGv3", em, etk_res)):
            for sel_name, by_k in smap.items():
                for k in BUDGETS:
                    idxs = by_k[k]
                    if not idxs:
                        continue
                    dec = np.array(
                        [_max_over_indices(res_dict[d].get(qid, ()), idxs) for d in gen_decoy_ids],
                        dtype=float,
                    )
                    dec = dec[np.isfinite(dec)]
                    if len(dec) == 0:
                        continue
                    self_sc = _max_over_indices(res_dict[f"SELF_{qid}"].get(qid, ()), idxs)
                    if not math.isfinite(self_sc):
                        continue
                    p90 = float(np.percentile(dec, 90))
                    p95 = float(np.percentile(dec, 95))
                    pmean = float(np.mean(dec))
                    pstd = float(np.std(dec, ddof=1))
                    rank = 1 + int(np.sum(dec > self_sc))
                    part_b_per_q.append(
                        {
                            "qid": qid,
                            "tier": qtier,
                            "engine": engine,
                            "selector": sel_name,
                            "k": k,
                            "k_eff": len(idxs),
                            "prior_mean": pmean,
                            "prior_p90": p90,
                            "prior_p95": p95,
                            "self_score": self_sc,
                            "self_minus_p90": self_sc - p90,
                            "z_self": (self_sc - pmean) / max(pstd, 1e-9),
                            "rank": rank,
                        }
                    )

    df_a = pd.DataFrame(part_a_rows)
    df_bq = pd.DataFrame(part_b_per_q)

    # Summarize Part B across 12 queries with paired deltas vs CF_Def_1.0xRP
    part_b_sum: list[dict[str, Any]] = []
    for k in BUDGETS:
        sub_k = df_bq[df_bq["k"] == k]
        ref_k = sub_k[sub_k["selector"] == "CF_Def_1.0xRP"].set_index("qid")
        for (engine, sel_name), grp in sub_k.groupby(["engine", "selector"], sort=False):
            g = grp.set_index("qid")
            common = g.index.intersection(ref_k.index)
            dp90 = g.loc[common, "prior_p90"] - ref_k.loc[common, "prior_p90"]
            dmar = g.loc[common, "self_minus_p90"] - ref_k.loc[common, "self_minus_p90"]
            nz = dp90.to_numpy(float)
            nz = nz[np.abs(nz) > 1e-9]
            p_p90 = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")
            part_b_sum.append(
                {
                    "engine": engine,
                    "selector": sel_name,
                    "k": k,
                    "n_q": len(g),
                    "mean_k_eff": round(float(g["k_eff"].mean()), 2),
                    "mean_prior_mean": round(float(g["prior_mean"].mean()), 4),
                    "mean_prior_p90": round(float(g["prior_p90"].mean()), 4),
                    "delta_p90_vs_def": round(float(dp90.mean()), 4),
                    "p_p90_vs_def": p_p90,
                    "mean_self": round(float(g["self_score"].mean()), 4),
                    "mean_self_minus_p90": round(float(g["self_minus_p90"].mean()), 4),
                    "delta_margin_vs_def": round(float(dmar.mean()), 4),
                    "mean_z_self": round(float(g["z_self"].mean()), 2),
                    "pct_rank1": round(100.0 * float((g["rank"] == 1).mean()), 1),
                    "max_rank": int(g["rank"].max()),
                }
            )
    df_b = pd.DataFrame(part_b_sum)

    wall_s = time.perf_counter() - t_all
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    df_a.to_csv(cfg.out_dir / "part_a_egcg_nmnat2.tsv", sep="\t", index=False)
    df_bq.to_csv(cfg.out_dir / "part_b_per_query.tsv", sep="\t", index=False)
    df_b.to_csv(cfg.out_dir / "part_b_summary.tsv", sep="\t", index=False)
    atomic_write_text(
        cfg.out_dir / "summary.json",
        json.dumps(
            {
                "wall_s": round(wall_s, 2),
                "part_a": part_a_rows,
                "part_b": part_b_sum,
            },
            indent=2,
        )
        + "\n",
    )

    # Write clean REPORT.md
    n_clean_act = int(nm_act[nm_clean_mask].sum()) if "nm_clean_mask" in locals() else int(nm_act.sum())
    n_clean_pot = int(nm_pot_pos[nm_pot_known_mask].sum()) if "nm_pot_known_mask" in locals() else int(nm_pot.sum())
    n_per_tier = max(1, len(gen_queries) // 3)
    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        "# RL Selectivity & Prior-`p90` Decoy-Ceiling Guardrail Study",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **Wall time:** `{wall_s / 60:.2f} min` · **Scorer:** exact matched-engine `rdShapeAlign(fdef)` (`opt_param = 0.5`).",
        f"- **Part A (EGCG Target):** EGCG vs. `{cfg.n_egcg_decoys}` DrugEx Papyrus prior decoys (`C = {cfg.egcg_decoy_confs}/iso`) + `{len(nmnat2_test)}` wet-lab tested human `NMNAT2` analogs (`C = {cfg.nmnat2_confs}/iso`, `{n_clean_act}` clean active / `{n_clean_pot}` clean potent `<= 500 nM`, excluding `T_ambig` and untested `T2u` negatives).",
        f"- **Part B (Multi-Query Generalizability):** `{len(gen_queries)}` stratified DrugEx prior queries (`{n_per_tier}` rigid / `{n_per_tier}` intermediate / `{n_per_tier}` flexible) vs. `{cfg.n_general_decoys}` prior decoys (`C = {cfg.general_confs}/iso`).",
        "",
        "## Part A — EGCG Decoy Ceiling (`Prior p90`) & Held-Out `NMNAT2` Wet-Lab Enrichment",
        "",
    ]
    for k in BUDGETS:
        sub = df_a[df_a["k"] == k]
        lines.extend(
            [
                f"### EGCG `K = {k}`",
                "",
                "| Engine | Selector | `K_eff` | `Prior mean` | **`Prior p90` ↓** | `Prior p95` | `EGCG Self` | **`Self − p90` ↑** | `Z_self` | **`NMNAT2 AUC40` ↑** | **`AUC_pot22` ↑** | `BEDROC(20)` | `Cliff's d` |",
                "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['engine']}` | `{r['selector']}` | `{int(r['k_eff'])}` | `{r['prior_mean']:.4f}` | "
                f"**`{r['prior_p90']:.4f}`** | `{r['prior_p95']:.4f}` | `{r['egcg_self']:.4f}` | "
                f"**`{r['self_minus_p90']:+.4f}`** | `{r['z_self']:.2f}` | **`{r['nm_auc_all40']:.4f}`** | "
                f"**`{r['nm_auc_pot22']:.4f}`** | `{r['nm_bedroc20']:.4f}` | `{r['nm_cliffs_d']:+.4f}` |"
            )
        lines.append("")

    lines.extend(
        [
            f"## Part B — General Multi-Query Decoy Ceiling (`{len(gen_queries)}` Stratified Prior Queries × `{cfg.n_general_decoys}` Decoys)",
            "",
        ]
    )
    for k in BUDGETS:
        sub = df_b[df_b["k"] == k]
        lines.extend(
            [
                f"### Multi-Query `K = {k}`",
                "",
                "| Engine | Selector | `K̄` | `Prior mean` | **`Prior p90` ↓** | **`Δp90 vs Def`** | `p` | `Self` | **`Self − p90` ↑** | `Z_self` | `Rank-1` (`max`) |",
                "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in sub.iterrows():
            pv = float(r["p_p90_vs_def"])
            p_str = "—" if not math.isfinite(pv) else (f"{pv:.1e}" if pv < 1e-3 else f"{pv:.4f}")
            lines.append(
                f"| `{r['engine']}` | `{r['selector']}` | `{r['mean_k_eff']:.2f}` | `{r['mean_prior_mean']:.4f}` | "
                f"**`{r['mean_prior_p90']:.4f}`** | **`{r['delta_p90_vs_def']:+.4f}`** | `{p_str}` | `{r['mean_self']:.4f}` | "
                f"**`{r['mean_self_minus_p90']:+.4f}`** | `{r['mean_z_self']:.2f}` | `{r['pct_rank1']:.0f}%` (`#{int(r['max_rank'])}`) |"
            )
        lines.append("")

    atomic_write_text(cfg.out_dir / "REPORT.md", "\n".join(lines))
    logger.info(f"Completed selectivity guardrail in {wall_s:.1f}s -> {cfg.out_dir / 'REPORT.md'}")

    print("\n=== PART A: EGCG K = 4 ===")
    print(
        df_a[df_a["k"] == 4][
            ["engine", "selector", "prior_p90", "egcg_self", "self_minus_p90", "z_self", "nm_auc_all40", "nm_auc_pot22", "nm_bedroc20"]
        ].to_string(index=False)
    )
    print("\n=== PART B: 12 STRATIFIED PRIOR QUERIES K = 4 ===")
    print(
        df_b[df_b["k"] == 4][
            ["engine", "selector", "mean_k_eff", "mean_prior_p90", "delta_p90_vs_def", "mean_self_minus_p90", "mean_z_self", "pct_rank1"]
        ].to_string(index=False)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the RL selectivity / Prior-p90 guardrail study."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-egcg-decoys", type=int, default=120)
    parser.add_argument("--nmnat2-limit", type=int, default=0)
    parser.add_argument("--n-general-queries", type=int, default=9)
    parser.add_argument("--n-general-decoys", type=int, default=60)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    run_guardrail(
        GuardrailConfig(
            out_dir=args.out_dir,
            n_egcg_decoys=args.n_egcg_decoys,
            nmnat2_limit=args.nmnat2_limit,
            n_general_queries=args.n_general_queries,
            n_general_decoys=args.n_general_decoys,
            n_jobs=args.n_jobs,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
