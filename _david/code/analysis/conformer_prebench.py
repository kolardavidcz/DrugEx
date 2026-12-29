"""Production 3D conformer calibration & pre-benchmark suite for DrugEx RL.

Calibrates reference conformer count (``K``), reference selection rule, candidate conformer
budget (``C``), and stereoisomer enumeration policy (``I``, ``equalize_stereo_confs``) for ANY
query molecule BEFORE launching a multi-hour 3D shape-guided RL campaign.

Two operating modes share one exact single-pass alignment engine (bit-identical to live
``_david.code.rl.scorers.rocs`` and ``ETKDGv3`` attempt-indexed ``0.5 A`` pruning):

1. **Mode 1 — Blind Single-Query Pre-Flight (default; zero known actives required):**
   - *Panel A (Reference ``K`` & Method):* Scores an independent held-out unpruned ``ETKDGv3``
     query pool against ``butina_density`` (live pipeline), ``butina_populated_maxmin``
     (PubChem3D min-sum ``ComboT`` restricted to populated ``>= 2%`` basins, preventing the
     singleton-outlier trap), and ``uff_min_rmsd`` (McNutt et al. 2023), plus a ``2 x 2``
     conformer-symmetry cross-check quantifying cross-engine ``ETKDG`` vs ``UFF`` mismatch.
   - *Panel B (Full Dense ``K x C`` Grid vs. ``Papyrus05.5`` Decoys):* Measures ``2D-query``
     self-recovery against random and chiral-stratified (``0 / 1 / 2`` stereocenters) prior
     decoys, computing ``Signal-to-Decoy Margin``, ``Prior p90``, ``Chiral Δ(2 - 0)``, and
     projected 16-core MetaCentrum walltime across every ``(K, C)`` vertex.
2. **Mode 2 — External Active/Decoy or DUD-E Enrichment (``--actives`` + ``--decoys``):**
   - Evaluates exact tie-safe ``ROC-AUC``, ``EF1%``, ``EF5%``, and ``Max F1`` across the full
     ``K x C`` grid on any ``.ism/.smi/.tsv/.sdf`` active + decoy sets (e.g., DUD-E targets).

Every run writes a content-addressed bundle (``profile.json``, ``prebench_full.json``,
offline rotatable 3D surface ``report_3d.html``, ``report.md``, ``reference_recommended.sdf``)
under ``_david/data/cache/query_profiles/<slug>_<key8>/`` and optionally registers/approves
the profile in ``_david/data/query_profiles/registry.json`` for direct launch via
``python -m _david.code.rl --profile <slug>``.
"""

from __future__ import annotations

import argparse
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
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.ML.Cluster import Butina

from _david.code.analysis.prebench_html import write_3d_html_report
from _david.code.rl.config import (
    CANONICALIZE_TAUTOMER,
    EGCG,
    PROJECT_ROOT,
    REFERENCE_EMBED_SEED,
)
from _david.code.rl.infra.parallel import (
    isomer_conformer_budgets,
    resolve_workers,
    use_double_precision_pickling,
    write_sdf,
)
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.infra.query_profiles import (
    QUERY_PROFILE_CACHE_DIR,
    QUERY_PROFILE_REGISTRY,
    QueryProfileRecord,
    canonicalize_query_smiles,
    diagnose_query_warnings,
    load_registry,
    profile_cache_key,
    save_profile,
    select_candidate_c,
    select_reference_k,
    slugify_query_name,
    smiles_sha256,
)
from _david.code.rl.scorers.conformers import (
    align_conformers,
    export_aligned_ensemble_pdb,
    pubchem3d_rmsd_cutoff,
    stereo_smiles,
)
from _david.code.rl.scorers.rocs import (
    _prepare_query_mol_fixed,
    _prepare_ref_mol_no_norm,
    combo_score,
    pair_scores,
)
from drugex.training.scorers.conformer_generators import _RDKIT_TAUTOMER_ENUMERATOR
from drugex.training.scorers.parallel import pool_context

logger = logging.getLogger(__name__)

HOLDOUT_EMBED_SEED = 2_000_003
CANDIDATE_BASE_SEED = 0xC0FFEE
K_GRID_ALL: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 10)
C_GRID_ALL: tuple[int, ...] = (1, 3, 5, 10, 15, 20, 30, 50)

PRESET_QUERIES: dict[str, tuple[str, str, str]] = {
    "egcg": ("egcg", "EGCG (3 rotors, 2 chiral)", EGCG),
    "estradiol": (
        "estradiol",
        "Estradiol (0 rotors, 5 chiral)",
        "C[C@]12CC[C@@H]3c4ccc(O)cc4CC[C@H]3[C@@H]1CC[C@@H]2O",
    ),
    "imatinib": (
        "imatinib",
        "Imatinib (7 rotors, 0 chiral)",
        "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    ),
    "thqx4c": (
        "thqx4c",
        "THQX-4c (1 rotor, 1 unassigned chiral)",
        "Cc1ccc(C2CNc3cc(F)ccc3N2)cc1",
    ),
}


@dataclass(frozen=True)
class QueryProfile:
    """Topological, flexibility, and stereochemical metadata for one query molecule."""

    slug: str
    name: str
    input_smiles: str
    canonical_smiles: str
    achiral_smiles: str
    smiles_sha256: str
    n_heavy_atoms: int
    n_rotatable_bonds: int
    n_non_arom_sp3_ring_atoms: int
    effective_rotors: float
    rmsd_pred: float
    n_chiral_total: int
    n_chiral_unassigned: int
    theoretical_max_stereoisomers: int


def profile_query(name: str, smiles: str, *, slug: str | None = None) -> tuple[QueryProfile, Chem.Mol]:
    """Parse, canonicalize, and compute structural descriptors for ``smiles``."""
    work, canonical, achiral = canonicalize_query_smiles(smiles)
    nha = int(rdMolDescriptors.CalcNumHeavyAtoms(work))
    nr = int(rdMolDescriptors.CalcNumRotatableBonds(work))
    nara = len(work.GetSubstructMatches(Chem.MolFromSmarts("[R;!a;^3]")))
    er = round(nr + nara / 5.0, 2)
    rc = pubchem3d_rmsd_cutoff(work)
    centers_all = Chem.FindMolChiralCenters(work, includeUnassigned=True)
    n_unassigned = sum(1 for _, tag in centers_all if tag == "?")
    n_total = len(centers_all)
    prof = QueryProfile(
        slug=slugify_query_name(slug or name),
        name=name,
        input_smiles=smiles,
        canonical_smiles=canonical,
        achiral_smiles=achiral,
        smiles_sha256=smiles_sha256(canonical),
        n_heavy_atoms=nha,
        n_rotatable_bonds=nr,
        n_non_arom_sp3_ring_atoms=nara,
        effective_rotors=er,
        rmsd_pred=rc,
        n_chiral_total=n_total,
        n_chiral_unassigned=n_unassigned,
        theoretical_max_stereoisomers=2**n_total,
    )
    return prof, work


def load_smiles_file(path: Path, *, max_mols: int | None = None) -> list[str]:
    """Load unique valid SMILES from ``.ism``, ``.smi``, ``.tsv``, ``.csv``, ``.txt``, or ``.sdf``."""
    suffix = path.suffix.lower()
    raw: list[str] = []
    if suffix == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), removeHs=True)
        for mol in suppl:
            if mol is not None:
                raw.append(Chem.MolToSmiles(mol, isomericSmiles=True))
    elif suffix in {".tsv", ".csv"}:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        col = next(
            (c for c in ("SMILES", "Canonical", "smiles", "canonical_smiles") if c in df.columns),
            df.columns[0],
        )
        raw = [str(s).strip() for s in df[col].dropna() if str(s).strip()]
    else:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            token = stripped.split()[0]
            if token.lower() in {"smiles", "canonical"}:
                continue
            raw.append(token)

    seen: set[str] = set()
    valid: list[str] = []
    for smi in raw:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) > 1:
            continue
        if (
            rdMolDescriptors.CalcNumHeavyAtoms(mol) > 45
            or rdMolDescriptors.CalcNumRotatableBonds(mol) > 15
        ):
            continue
        canon = Chem.MolToSmiles(mol, isomericSmiles=False)
        if canon not in seen:
            seen.add(canon)
            valid.append(canon)
            if max_mols is not None and len(valid) >= max_mols:
                break
    return valid


def enrichment_metrics(
    active_scores: Sequence[float],
    decoy_scores: Sequence[float],
) -> dict[str, float]:
    """Compute exact tie-safe ``ROC-AUC``, ``EF1%``, ``EF5%``, and ``Max F1``.

    Uses exact mid-ranks for tied scores so flat score plateaus never bias AUC or enrichment
    factors upward or downward.
    """
    n_act = len(active_scores)
    n_dec = len(decoy_scores)
    n_tot = n_act + n_dec
    if n_act == 0 or n_dec == 0:
        return {"roc_auc": 0.0, "ef1": 0.0, "ef5": 0.0, "max_f1": 0.0}

    scores = np.concatenate(
        [np.asarray(active_scores, dtype=float), np.asarray(decoy_scores, dtype=float)]
    )
    labels = np.concatenate(
        [np.ones(n_act, dtype=int), np.zeros(n_dec, dtype=int)]
    )

    # Exact Mann-Whitney U via mid-ranks (ascending order)
    order_asc = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order_asc]
    sorted_y = labels[order_asc]
    ranks = np.empty(n_tot, dtype=float)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed mid-rank
        ranks[i:j] = avg_rank
        i = j
    sum_ranks_act = float(ranks[sorted_y == 1].sum())
    roc_auc = (sum_ranks_act - n_act * (n_act + 1) / 2.0) / (n_act * n_dec)

    # Tie-safe EF at top fraction chi (fractional credit if tie straddles cutoff)
    order_desc = np.argsort(-scores, kind="mergesort")
    desc_s = scores[order_desc]
    desc_y = labels[order_desc]

    def _ef(frac: float) -> float:
        k_top = max(1, math.ceil(frac * n_tot))
        if k_top >= n_tot:
            return 1.0
        cutoff_score = desc_s[k_top - 1]
        strict_mask = desc_s > cutoff_score
        tie_mask = desc_s == cutoff_score
        n_strict = int(strict_mask.sum())
        act_strict = int(desc_y[strict_mask].sum())
        slots_left = k_top - n_strict
        n_tie = int(tie_mask.sum())
        act_tie = int(desc_y[tie_mask].sum())
        expected_act = act_strict + (slots_left * act_tie / n_tie if n_tie else 0.0)
        base_rate = n_act / n_tot
        return float((expected_act / k_top) / base_rate)

    # Max F1 across all distinct score thresholds (>= t)
    max_f1 = 0.0
    tp = 0
    idx = 0
    while idx < n_tot:
        nxt = idx + 1
        while nxt < n_tot and desc_s[nxt] == desc_s[idx]:
            nxt += 1
        tp += int(desc_y[idx:nxt].sum())
        pred_pos = nxt
        f1 = (2.0 * tp) / (pred_pos + n_act) if (pred_pos + n_act) > 0 else 0.0
        if f1 > max_f1:
            max_f1 = f1
        idx = nxt

    return {
        "roc_auc": round(float(roc_auc), 4),
        "ef1": round(_ef(0.01), 3),
        "ef5": round(_ef(0.05), 3),
        "max_f1": round(float(max_f1), 4),
    }


def _embed_unpruned_pool(
    smiles: str,
    *,
    n_attempts: int,
    seed: int,
    max_isomers: int = 4,
) -> list[Chem.Mol]:
    """Embed stereo-verified unpruned pure-``ETKDGv3`` single-conformer ``Chem.Mol`` objects."""
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    opts = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=max_isomers, rand=0xC0FFEE)
    isomers = list(EnumerateStereoisomers(base, options=opts)) or [base]
    per_iso = max(1, math.ceil(n_attempts / len(isomers)))

    retained: list[Chem.Mol] = []
    for iso_idx, iso in enumerate(isomers):
        expected = Chem.MolToSmiles(iso, isomericSmiles=True)
        embedded = Chem.AddHs(Chem.Mol(iso))
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed + iso_idx * 10_007)
        params.numThreads = 1
        params.pruneRmsThresh = -1.0
        cids = list(AllChem.EmbedMultipleConfs(embedded, numConfs=per_iso, params=params))
        for cid in cids:
            single = Chem.Mol(embedded, True)
            single.AddConformer(embedded.GetConformer(int(cid)), assignId=True)
            if stereo_smiles(single) == expected:
                retained.append(single)
    return retained[:n_attempts]


def _pairwise_best_rmsd_matrix(mols: list[Chem.Mol]) -> tuple[list[float], np.ndarray]:
    """Compute symmetry-aware heavy-atom ``GetAllConformerBestRMS`` condensed list and dense matrix."""
    n = len(mols)
    mat = np.zeros((n, n), dtype=float)
    if n <= 1:
        return [], mat
    stack = Chem.RemoveHs(Chem.Mol(mols[0], True))
    for m in mols:
        hm = Chem.RemoveHs(m)
        stack.AddConformer(hm.GetConformer(0), assignId=True)
    dists = [float(x) for x in rdMolAlign.GetAllConformerBestRMS(stack, numThreads=1)]
    idx = 0
    for i in range(1, n):
        for j in range(i):
            d = dists[idx]
            idx += 1
            mat[i, j] = d
            mat[j, i] = d
    return dists, mat


def _pair_combo(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    *,
    color_ff: str = "fdef",
    opt_param: float = 0.5,
) -> float:
    """Symmetric 1:1 ``TanimotoCombo`` on ``[0, 2]`` between two single-conformer molecules."""
    st, ct, _, _ = pair_scores(
        mol_a,
        mol_b,
        opt_param=opt_param,
        use_colors=True,
        color_ff=color_ff,
    )
    return float(combo_score(st, ct))


def select_populated_maxmin_clusters(
    clusters: Sequence[Sequence[int]],
    pool_size: int,
    *,
    k_max: int,
    combo_matrix: np.ndarray,
    min_basin_frac: float = 0.02,
    fallback_mass_frac: float = 0.75,
) -> list[int]:
    """Run PubChem3D min-sum ``ComboT`` MaxMin strictly inside physically populated basins.

    Prevents the classic MaxMin outlier trap where unfiltered farthest-point selection picks
    ``0.4-0.8%`` singleton conformers on the strained boundary of conformational space.

    Returns 0-based cluster indices into ``clusters`` in chosen order (length ``<= k_max``).
    """
    n_cl = len(clusters)
    if n_cl <= 1:
        return list(range(n_cl))

    min_size = max(2, math.ceil(min_basin_frac * pool_size))
    eligible = [idx for idx, cl in enumerate(clusters) if len(cl) >= min_size]

    # For very flexible queries where few clusters reach >= 2%, keep multi-member basins up to
    # fallback_mass_frac (still excluding size-1 singletons whenever >= k_max multi-member exist)
    if len(eligible) < min(k_max, n_cl):
        multi = [idx for idx, cl in enumerate(clusters) if len(cl) >= 2]
        if len(multi) >= min(k_max, n_cl):
            cum = 0
            eligible = []
            for idx in multi:
                eligible.append(idx)
                cum += len(clusters[idx])
                if len(eligible) >= min(k_max, len(multi)) and (
                    cum / max(1, pool_size) >= fallback_mass_frac or len(eligible) >= 25
                ):
                    break
        else:
            eligible = list(range(min(n_cl, max(k_max, 12))))

    eligible = [idx for idx in eligible if idx < combo_matrix.shape[0]]
    if not eligible:
        return [0]
    if 0 not in eligible:
        eligible.insert(0, 0)

    chosen = [eligible[0]]
    remaining = [idx for idx in eligible[1:]]
    while remaining and len(chosen) < k_max:
        best_idx = min(
            remaining,
            key=lambda r: (sum(float(combo_matrix[r, c]) for c in chosen), r),
        )
        chosen.append(best_idx)
        remaining.remove(best_idx)
    return chosen


def build_reference_banks(
    build_pool: list[Chem.Mol],
    *,
    rmsd_cutoff: float,
    k_max: int = 8,
    color_ff: str = "fdef",
    opt_param: float = 0.5,
) -> tuple[dict[str, list[Chem.Mol]], dict[str, Any]]:
    """Construct up to ``k_max`` ordered reference conformers under 3 selection algorithms."""
    n = len(build_pool)
    dists, _ = _pairwise_best_rmsd_matrix(build_pool)
    clusters = (
        ((0,),)
        if n == 1
        else Butina.ClusterData(dists, n, rmsd_cutoff, isDistData=True, reordering=True)
    )
    sizes = [len(c) for c in clusters]

    # PubChem3D +0.2 A coarsening diagnostic when top-8 covers < 75% at base RMSD_pred
    rc_coarsened = rmsd_cutoff
    cl_coarsened = clusters
    while sum(len(c) for c in cl_coarsened[: min(8, len(cl_coarsened))]) / n < 0.75 and rc_coarsened < 2.4:
        rc_coarsened = round(rc_coarsened + 0.2, 1)
        cl_coarsened = Butina.ClusterData(
            dists, n, rc_coarsened, isDistData=True, reordering=True
        )
    cum = 0
    k_coarsened = min(8, len(cl_coarsened))
    for k_idx, cl in enumerate(cl_coarsened[:8], 1):
        cum += len(cl)
        if cum / n >= 0.75:
            k_coarsened = k_idx
            break

    # 1) Live pipeline: density-ranked Taylor-Butina centroids (top-k_max + full cluster catalog)
    butina_indices = [int(c[0]) for c in clusters[:k_max]]
    butina_bank = [Chem.Mol(build_pool[i]) for i in butina_indices]
    butina_all_bank = [Chem.Mol(build_pool[int(c[0])]) for c in clusters]

    # 2) Populated-Basin MaxMin (PubChem3D min-sum ComboT inside populated >= 2% basins)
    max_cand = min(len(clusters), 25)
    cand_centroids = [int(c[0]) for c in clusters[:max_cand]]
    c_mat = np.zeros((max_cand, max_cand), dtype=float)
    for a in range(max_cand):
        for b in range(a + 1, max_cand):
            val = _pair_combo(
                build_pool[cand_centroids[a]],
                build_pool[cand_centroids[b]],
                color_ff=color_ff,
                opt_param=opt_param,
            )
            c_mat[a, b] = val
            c_mat[b, a] = val
    pop_cluster_ids = select_populated_maxmin_clusters(
        clusters[:max_cand], n, k_max=k_max, combo_matrix=c_mat
    )
    pop_maxmin_bank = [Chem.Mol(build_pool[cand_centroids[cid]]) for cid in pop_cluster_ids]
    pop_maxmin_shares = [round(100.0 * sizes[cid] / n, 1) for cid in pop_cluster_ids]

    # 3) McNutt 2023 style: UFF-minimized energy sort + greedy RMSD_pred filter
    uff_mols: list[tuple[float, int, Chem.Mol]] = []
    for idx, single in enumerate(build_pool):
        work = Chem.Mol(single)
        energy = float("inf")
        try:
            ff = AllChem.UFFGetMoleculeForceField(work)
            if ff is not None:
                ff.Minimize(maxIts=400)
                energy = float(ff.CalcEnergy())
        except Exception:
            pass
        uff_mols.append((energy, idx, work))
    uff_mols.sort(key=lambda item: (item[0], item[1]))

    uff_bank: list[Chem.Mol] = []
    uff_heavy: list[Chem.Mol] = []
    for _, _, cand in uff_mols:
        cand_h = Chem.RemoveHs(cand)
        if all(
            float(
                rdMolAlign.GetBestRMS(
                    Chem.Mol(cand_h), Chem.Mol(prev_h), maxMatches=1000
                )
            )
            >= rmsd_cutoff
            for prev_h in uff_heavy
        ):
            uff_bank.append(cand)
            uff_heavy.append(cand_h)
            if len(uff_bank) >= k_max:
                break

    meta = {
        "n_build_pool": n,
        "rmsd_pred": rmsd_cutoff,
        "n_butina_clusters": len(clusters),
        "butina_all_sizes": sizes,
        "butina_top10_sizes": sizes[:10],
        "butina_top10_cum_coverage_pct": [
            round(100.0 * sum(sizes[:k]) / n, 1) for k in range(1, min(10, len(sizes)) + 1)
        ],
        "populated_maxmin_cluster_ranks_1based": [cid + 1 for cid in pop_cluster_ids],
        "populated_maxmin_cluster_shares_pct": pop_maxmin_shares,
        "coarsened_rc": rc_coarsened,
        "coarsened_k_cov75": k_coarsened,
        "coarsened_cov_pct": round(
            100.0 * sum(len(c) for c in cl_coarsened[:k_coarsened]) / n, 1
        ),
    }
    return {
        "butina_density": butina_bank,
        "butina_populated_maxmin": pop_maxmin_bank,
        "uff_min_rmsd": uff_bank,
        "butina_all_clusters": butina_all_bank,
    }, meta


def _conformer_symmetry_check(
    butina_bank: list[Chem.Mol],
    uff_bank: list[Chem.Mol],
    holdout_slice: list[Chem.Mol],
    *,
    color_ff: str = "fdef",
    opt_param: float = 0.5,
) -> dict[str, float | int]:
    """Compute the ``2 x 2`` matched vs. cross-engine ``ETKDGv3`` / ``UFF-min`` matrix."""
    k_chk = min(4, len(butina_bank), len(uff_bank))
    if k_chk == 0 or not holdout_slice:
        return {}
    uff_holdout: list[Chem.Mol] = []
    shifts: list[float] = []
    for h in holdout_slice:
        m_u = Chem.Mol(h)
        try:
            AllChem.UFFOptimizeMolecule(m_u, maxIters=400)
        except Exception:
            pass
        uff_holdout.append(m_u)
        shifts.append(
            float(
                rdMolAlign.GetBestRMS(
                    Chem.RemoveHs(Chem.Mol(h)),
                    Chem.RemoveHs(Chem.Mol(m_u)),
                    maxMatches=1000,
                )
            )
        )

    def _eval_pair(bank: list[Chem.Mol], hset: list[Chem.Mol]) -> tuple[float, float]:
        b_preps = [_prepare_ref_mol_no_norm(r, True, False, color_ff) for r in bank[:k_chk]]
        scores: list[float] = []
        for h in hset:
            pq = _prepare_query_mol_fixed(h, True, False, color_ff, False)
            best = 0.0
            for rp in b_preps:
                st, ct, _, _ = pair_scores(
                    h, h, opt_param=opt_param, use_colors=True, color_ff=color_ff,
                    _prepared_query=pq, _prepared_ref=rp,
                )
                best = max(best, float(combo_score(st, ct)))
            scores.append(best)
        arr = np.asarray(scores, dtype=float)
        return round(float(arr.mean()), 4), round(float(np.percentile(arr, 10)), 4)

    be_m, be_p = _eval_pair(butina_bank, holdout_slice)
    ue_m, ue_p = _eval_pair(uff_bank, holdout_slice)
    bu_m, bu_p = _eval_pair(butina_bank, uff_holdout)
    uu_m, uu_p = _eval_pair(uff_bank, uff_holdout)
    return {
        "k_checked": k_chk,
        "n_holdout": len(holdout_slice),
        "etkdg_to_uff_mean_rmsd": round(float(np.mean(shifts)), 3),
        "etkdg_to_uff_max_rmsd": round(float(np.max(shifts)), 3),
        "butina_vs_etkdg_mean": be_m,
        "butina_vs_etkdg_p10": be_p,
        "uff_vs_etkdg_mean": ue_m,
        "uff_vs_etkdg_p10": ue_p,
        "butina_vs_uff_mean": bu_m,
        "butina_vs_uff_p10": bu_p,
        "uff_vs_uff_mean": uu_m,
        "uff_vs_uff_p10": uu_p,
    }


# --------------------------------------------------------------------------------------
# Worker functions (top-level for clean spawn multiprocessing)
# --------------------------------------------------------------------------------------

_W_REFS: dict[str, list[list[tuple[Any, float, float]]]] = {}
_W_REF_HEAVY: dict[str, list[Chem.Mol]] = {}
_W_COLOR_FF: str = "fdef"
_W_OPT_PARAM: float = 0.5


def _init_holdout_worker(
    banks: dict[str, list[Chem.Mol]], color_ff: str, opt_param: float
) -> None:
    global _W_REFS, _W_REF_HEAVY, _W_COLOR_FF, _W_OPT_PARAM
    _W_COLOR_FF = color_ff
    _W_OPT_PARAM = opt_param
    _W_REFS = {
        method: [
            _prepare_ref_mol_no_norm(ref_mol, True, False, color_ff)
            for ref_mol in mol_list
        ]
        for method, mol_list in banks.items()
    }
    _W_REF_HEAVY = {
        method: [Chem.RemoveHs(Chem.Mol(ref_mol)) for ref_mol in mol_list]
        for method, mol_list in banks.items()
    }


def _eval_one_holdout(holdout_mol: Chem.Mol) -> dict[str, tuple[list[float], list[float]]]:
    prep_q = _prepare_query_mol_fixed(holdout_mol, True, False, _W_COLOR_FF, False)
    heavy_q = Chem.RemoveHs(Chem.Mol(holdout_mol))
    out: dict[str, tuple[list[float], list[float]]] = {}
    for method, ref_preps in _W_REFS.items():
        combos: list[float] = []
        rmsds: list[float] = []
        for ref_prep, ref_h in zip(ref_preps, _W_REF_HEAVY[method]):
            st, ct, _, _ = pair_scores(
                holdout_mol,
                holdout_mol,
                opt_param=_W_OPT_PARAM,
                use_colors=True,
                color_ff=_W_COLOR_FF,
                _prepared_query=prep_q,
                _prepared_ref=ref_prep,
            )
            combos.append(float(combo_score(st, ct)))
            rmsds.append(
                float(
                    rdMolAlign.GetBestRMS(
                        Chem.Mol(heavy_q), Chem.Mol(ref_h), maxMatches=1000
                    )
                )
            )
        out[method] = (combos, rmsds)
    return out


_WC_REF_PREPS: list[list[tuple[Any, float, float]]] = []
_WC_COLOR_FF: str = "fdef"
_WC_OPT_PARAM: float = 0.5
_WC_C_MAX: int = 30
_WC_TIMEOUT: int = 20


def _init_cand_worker(
    ref_bank: list[Chem.Mol],
    color_ff: str,
    opt_param: float,
    c_max: int,
    timeout: int,
) -> None:
    global _WC_REF_PREPS, _WC_COLOR_FF, _WC_OPT_PARAM, _WC_C_MAX, _WC_TIMEOUT
    _WC_COLOR_FF = color_ff
    _WC_OPT_PARAM = opt_param
    _WC_C_MAX = c_max
    _WC_TIMEOUT = timeout
    _WC_REF_PREPS = [
        _prepare_ref_mol_no_norm(ref_mol, True, False, color_ff) for ref_mol in ref_bank
    ]


def _score_candidate_task(
    task: tuple[int, str, int, int],
) -> tuple[int, int, list[list[tuple[int, list[float]]]], int, float]:
    """Embed and score one candidate SMILES across ``max_isomers`` and ``C_MAX`` attempts."""
    task_id, smi, base_seed, max_isomers = task
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return task_id, 0, [], 0, 0.0

    work = Chem.Mol(mol)
    if CANONICALIZE_TAUTOMER:
        try:
            canon = _RDKIT_TAUTOMER_ENUMERATOR.Canonicalize(work)
            if canon is not None:
                work = canon
        except Exception:
            pass

    opts = StereoEnumerationOptions(
        onlyUnassigned=True,
        maxIsomers=max_isomers,
        rand=0xC0FFEE,
    )
    isomers = list(EnumerateStereoisomers(work, options=opts)) or [work]

    per_iso_records: list[list[tuple[int, list[float]]]] = []
    n_align = 0
    t_align = 0.0

    for iso in isomers:
        mol_h = Chem.AddHs(Chem.Mol(iso))
        params = AllChem.ETKDGv3()
        params.randomSeed = int(base_seed)
        params.numThreads = 1
        params.pruneRmsThresh = -1.0
        if _WC_TIMEOUT > 0:
            params.timeout = _WC_TIMEOUT
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=_WC_C_MAX, params=params))
        valid_cids = {conf.GetId() for conf in mol_h.GetConformers()}
        if not valid_cids:
            per_iso_records.append([])
            continue

        mol_heavy = Chem.RemoveHs(mol_h)
        heavy_cids = {conf.GetId() for conf in mol_heavy.GetConformers()}
        kept_cids: list[int] = []
        iso_entries: list[tuple[int, list[float]]] = []
        for attempt_idx, raw_cid in enumerate(cids):
            cid = int(raw_cid)
            if cid < 0 or cid not in valid_cids or cid not in heavy_cids:
                continue
            if all(
                float(
                    rdMolAlign.GetBestRMS(
                        mol_heavy, mol_heavy, prbId=cid, refId=prev, maxMatches=1000
                    )
                )
                >= 0.5
                for prev in kept_cids
            ):
                kept_cids.append(cid)
                single = Chem.Mol(mol_h, True)
                single.AddConformer(mol_h.GetConformer(cid), assignId=True)
                t0 = time.perf_counter()
                prep_q = _prepare_query_mol_fixed(single, True, False, _WC_COLOR_FF, False)
                k_scores: list[float] = []
                for ref_prep in _WC_REF_PREPS:
                    st, ct, _, _ = pair_scores(
                        single,
                        single,
                        opt_param=_WC_OPT_PARAM,
                        use_colors=True,
                        color_ff=_WC_COLOR_FF,
                        _prepared_query=prep_q,
                        _prepared_ref=ref_prep,
                    )
                    k_scores.append(float(combo_score(st, ct)))
                t_align += time.perf_counter() - t0
                n_align += len(_WC_REF_PREPS)
                iso_entries.append((attempt_idx, k_scores))
        per_iso_records.append(iso_entries)

    return task_id, len(isomers), per_iso_records, n_align, t_align


def evaluate_record_at(
    per_iso_records: list[list[tuple[int, list[float]]]],
    *,
    k_ref: int,
    c_budget: int,
    max_isomers: int,
    equalize: bool,
) -> tuple[float, int]:
    """Read exact ``(best_ComboT, n_evaluated_conformers)`` from attempt-indexed scores."""
    sliced_isos = per_iso_records[:max_isomers]
    if not sliced_isos:
        return 0.0, 0
    budgets = isomer_conformer_budgets(c_budget, len(sliced_isos), equalize=equalize)
    best = 0.0
    n_confs = 0
    for entries, b in zip(sliced_isos, budgets):
        for attempt_idx, k_scores in entries:
            if attempt_idx >= b:
                break
            n_confs += 1
            sub = k_scores[:k_ref]
            val = max(sub) if sub else 0.0
            if val > best:
                best = val
    return best, n_confs


def find_default_prior_tsv(min_rows: int = 500) -> Path:
    """Locate a full cached ``Papyrus05.5`` prior TSV (``>= min_rows``; skips tiny test fixtures)."""
    best_path: Path | None = None
    best_size = -1
    for root in (PROJECT_ROOT / "_david" / "prior_cache", PROJECT_ROOT / "_david" / "output"):
        if not root.is_dir():
            continue
        for pat in ("**/prior_scores.tsv", "**/prior.tsv"):
            for candidate in sorted(root.glob(pat)):
                try:
                    with candidate.open("rb") as fh:
                        n_lines = sum(1 for _ in fh) - 1
                except OSError:
                    continue
                if n_lines >= min_rows:
                    return candidate
                if n_lines > best_size:
                    best_size = n_lines
                    best_path = candidate
    if best_path is not None:
        return best_path
    raise FileNotFoundError("No cached prior.tsv or prior_scores.tsv found under _david/")


def sample_stratified_prior_decoys(
    prior_tsv: Path,
    *,
    per_chiral_bucket: int = 16,
    n_natural: int = 50,
    seed: int = 42,
) -> tuple[dict[int, list[str]], list[str]]:
    """Sample natural + chiral-stratified ``Papyrus05.5`` prior decoys with maximum overlap."""
    df = pd.read_csv(prior_tsv, sep="\t")
    col = "Canonical" if "Canonical" in df.columns else "SMILES"
    if "Valid" in df.columns:
        df = df[pd.to_numeric(df["Valid"], errors="coerce").fillna(0) == 1]
    raw = [str(s) for s in df[col].dropna().unique() if isinstance(s, str) and s]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw))

    natural: list[str] = []
    buckets: dict[int, list[str]] = {0: [], 1: [], 2: []}
    seen_buckets: set[str] = set()

    for idx in order:
        mol = Chem.MolFromSmiles(raw[int(idx)])
        if mol is None or len(Chem.GetMolFrags(mol)) > 1:
            continue
        nha = rdMolDescriptors.CalcNumHeavyAtoms(mol)
        nr = rdMolDescriptors.CalcNumRotatableBonds(mol)
        if nha > 45 or nr > 15:
            continue
        smi_2d = Chem.MolToSmiles(mol, isomericSmiles=False)
        if len(natural) < n_natural:
            natural.append(smi_2d)
        if (
            smi_2d not in seen_buckets
            and rdMolDescriptors.CalcNumBridgeheadAtoms(mol) == 0
            and 20 <= nha <= 36
            and 2 <= nr <= 7
        ):
            nc = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
            if nc in buckets and len(buckets[nc]) < per_chiral_bucket:
                buckets[nc].append(smi_2d)
                seen_buckets.add(smi_2d)
        if len(natural) >= n_natural and all(len(v) >= per_chiral_bucket for v in buckets.values()):
            break

    return buckets, natural


def _summarize_reference_alignment(
    raw_refs: Sequence[Chem.Mol],
    *,
    align_mode: str = "global",
    color_ff: str = "fdef",
    opt_param: float = 0.5,
    verify_rocs: bool = True,
) -> tuple[list[Chem.Mol], list[Chem.Mol] | None, dict[str, Any]]:
    """Align ``raw_refs`` onto conformer ``#1``, optionally verify ROCS invariance, and build core overlay."""
    aligned_refs, align_meta = align_conformers(raw_refs, mode=align_mode)
    alt_core_refs: list[Chem.Mol] | None = None
    core_meta: dict[str, Any] | None = None
    if len(raw_refs) >= 2 and int(align_meta["core_atom_count"]) >= 8:
        if align_mode == "global":
            alt_core_refs, core_meta = align_conformers(raw_refs, mode="core")
        else:
            alt_core_refs = aligned_refs
            core_meta = align_meta

    # Verify ROCS rigid-body invariance before vs. after alignment on all (i, j) pairs
    max_rocs_diff = 0.0
    if verify_rocs and len(raw_refs) >= 2:
        raw_preps = [_prepare_ref_mol_no_norm(m, True, False, color_ff) for m in raw_refs]
        ali_preps = [_prepare_ref_mol_no_norm(m, True, False, color_ff) for m in aligned_refs]
        raw_q = [_prepare_query_mol_fixed(m, True, False, color_ff, False) for m in raw_refs]
        ali_q = [_prepare_query_mol_fixed(m, True, False, color_ff, False) for m in aligned_refs]
        for i in range(len(raw_refs)):
            for j in range(len(raw_refs)):
                st0, ct0, _, _ = pair_scores(
                    raw_refs[i],
                    raw_refs[j],
                    opt_param=opt_param,
                    use_colors=True,
                    color_ff=color_ff,
                    _prepared_query=raw_q[i],
                    _prepared_ref=raw_preps[j],
                )
                st1, ct1, _, _ = pair_scores(
                    aligned_refs[i],
                    aligned_refs[j],
                    opt_param=opt_param,
                    use_colors=True,
                    color_ff=color_ff,
                    _prepared_query=ali_q[i],
                    _prepared_ref=ali_preps[j],
                )
                max_rocs_diff = max(max_rocs_diff, abs((st1 + ct1) - (st0 + ct0)))

    summary: dict[str, Any] = {
        **align_meta,
        "rocs_invariance_max_diff": max_rocs_diff,
        "has_core_overlay_pdb": alt_core_refs is not None,
    }
    if core_meta is not None:
        summary["core_mode_aligned_core_rmsd"] = core_meta["aligned_core_rmsd"]
        summary["core_mode_aligned_sym_rmsd"] = core_meta["aligned_sym_rmsd"]
    return aligned_refs, alt_core_refs, summary


def run_calibration(
    name: str,
    smiles: str,
    *,
    slug: str | None = None,
    prior_tsv: Path,
    actives_smiles: Sequence[str] = (),
    decoys_smiles: Sequence[str] = (),
    m_build: int = 250,
    m_eval: int = 100,
    k_max: int = 8,
    c_max: int = 30,
    n_self_trials: int = 5,
    per_chiral_decoys: int = 16,
    n_natural_decoys: int = 50,
    color_ff: str = "fdef",
    opt_param: float = 0.5,
    align_mode: str = "global",
    n_jobs: int = -1,
) -> tuple[dict[str, Any], QueryProfileRecord, list[Chem.Mol], list[Chem.Mol]]:
    """Run full Mode-1 (+ optional Mode-2) calibration and return ``(report, profile, top_k_refs, all_cluster_refs)``."""
    t_start = time.perf_counter()
    workers = resolve_workers(n_jobs)
    use_double_precision_pickling()
    prof, query_mol = profile_query(name, smiles, slug=slug)
    k_grid = tuple(k for k in K_GRID_ALL if k <= k_max)
    c_grid = tuple(c for c in C_GRID_ALL if c <= c_max)

    logger.info(
        f"[{prof.name}] NHA={prof.n_heavy_atoms}, NR={prof.n_rotatable_bonds}, "
        f"RMSD_pred={prof.rmsd_pred:.1f} A, chiral={prof.n_chiral_total} "
        f"(unassigned={prof.n_chiral_unassigned}, 2^n={prof.theoretical_max_stereoisomers})"
    )

    # 1. Reference banks & held-out query ensemble
    build_pool = _embed_unpruned_pool(
        prof.canonical_smiles, n_attempts=m_build, seed=REFERENCE_EMBED_SEED, max_isomers=4
    )
    eval_max_iso = min(16, max(4, 2**prof.n_chiral_unassigned))
    holdout_pool = _embed_unpruned_pool(
        prof.canonical_smiles, n_attempts=m_eval, seed=HOLDOUT_EMBED_SEED, max_isomers=eval_max_iso
    )
    banks, bank_meta = build_reference_banks(
        build_pool, rmsd_cutoff=prof.rmsd_pred, k_max=k_max, color_ff=color_ff, opt_param=opt_param
    )

    # 2. Panel A: Held-out self-recovery across all 3 methods & K in k_grid
    panel_a_banks = {
        key: banks[key] for key in ("butina_density", "butina_populated_maxmin", "uff_min_rmsd")
    }
    ctx = pool_context()
    if workers > 1 and len(holdout_pool) >= 8:
        with ctx.Pool(
            min(workers, len(holdout_pool)), _init_holdout_worker, (panel_a_banks, color_ff, opt_param)
        ) as pool:
            holdout_raw = pool.map(_eval_one_holdout, holdout_pool, chunksize=4)
    else:
        _init_holdout_worker(panel_a_banks, color_ff, opt_param)
        holdout_raw = [_eval_one_holdout(m) for m in holdout_pool]

    panel_a: dict[str, list[dict[str, float | int]]] = {}
    butina_cov = bank_meta["butina_top10_cum_coverage_pct"]
    for method, ref_list in panel_a_banks.items():
        n_avail = len(ref_list)
        if n_avail == 0:
            panel_a[method] = []
            continue
        combo_mat = np.asarray([row[method][0] for row in holdout_raw], dtype=float)
        rmsd_mat = np.asarray([row[method][1] for row in holdout_raw], dtype=float)
        rows_k: list[dict[str, float | int]] = []
        for k_req in k_grid:
            k_eff = min(k_req, n_avail)
            best_combo = combo_mat[:, :k_eff].max(axis=1)
            best_rmsd = rmsd_mat[:, :k_eff].min(axis=1)
            cov = (
                butina_cov[k_eff - 1]
                if method == "butina_density" and k_eff - 1 < len(butina_cov)
                else -1.0
            )
            rows_k.append(
                {
                    "K_requested": int(k_req),
                    "K_effective": int(k_eff),
                    "pool_coverage_pct": float(cov),
                    "holdout_mean_combo": round(float(best_combo.mean()), 4),
                    "holdout_p50_combo": round(float(np.percentile(best_combo, 50)), 4),
                    "holdout_p10_combo": round(float(best_combo.min() if len(best_combo) < 5 else np.percentile(best_combo, 10)), 4),
                    "holdout_min_combo": round(float(best_combo.min()), 4),
                    "holdout_p90_rmsd": round(float(np.percentile(best_rmsd, 90)), 3),
                }
            )
        panel_a[method] = rows_k

    # Fast 2x2 conformer-symmetry check on 20 holdout poses
    symmetry_check = _conformer_symmetry_check(
        banks["butina_density"],
        banks["uff_min_rmsd"],
        holdout_pool[: min(20, len(holdout_pool))],
        color_ff=color_ff,
        opt_param=opt_param,
    )

    # 3. Panel B (+ optional Mode 2): Single-pass candidate scoring across full dense K x C grid
    primary_bank = banks["butina_density"]
    k_bank = len(primary_bank)
    i_full_query = min(16, max(4, prof.theoretical_max_stereoisomers))

    buckets, natural_decoys = sample_stratified_prior_decoys(
        prior_tsv, per_chiral_bucket=per_chiral_decoys, n_natural=n_natural_decoys
    )

    unique_cands: list[str] = []
    cand_idx_map: dict[str, int] = {}
    for group in (natural_decoys, buckets[0], buckets[1], buckets[2], actives_smiles, decoys_smiles):
        for smi in group:
            if smi not in cand_idx_map:
                cand_idx_map[smi] = len(unique_cands)
                unique_cands.append(smi)

    tasks: list[tuple[int, str, int, int]] = []
    for t_idx in range(n_self_trials):
        tasks.append((t_idx, prof.achiral_smiles, CANDIDATE_BASE_SEED + t_idx * 1009, i_full_query))
    offset_cands = len(tasks)
    for c_idx, smi in enumerate(unique_cands):
        tasks.append((offset_cands + c_idx, smi, CANDIDATE_BASE_SEED, 4))

    if workers > 1 and len(tasks) >= 8:
        with ctx.Pool(
            min(workers, len(tasks)),
            _init_cand_worker,
            (primary_bank, color_ff, opt_param, c_max, 20),
        ) as pool:
            cand_out = pool.map(_score_candidate_task, tasks, chunksize=2)
    else:
        _init_cand_worker(primary_bank, color_ff, opt_param, c_max, 20)
        cand_out = [_score_candidate_task(t) for t in tasks]

    cand_out.sort(key=lambda item: item[0])
    records = [item[2] for item in cand_out]
    total_align = sum(item[3] for item in cand_out)
    total_align_s = sum(item[4] for item in cand_out)
    ms_per_align = (1000.0 * total_align_s / total_align) if total_align else 25.0

    self_recs = records[:offset_cands]
    cand_recs = records[offset_cands:]
    nat_recs = [cand_recs[cand_idx_map[s]] for s in natural_decoys]
    b0_recs = [cand_recs[cand_idx_map[s]] for s in buckets[0]]
    b1_recs = [cand_recs[cand_idx_map[s]] for s in buckets[1]]
    b2_recs = [cand_recs[cand_idx_map[s]] for s in buckets[2]]
    act_recs = [cand_recs[cand_idx_map[s]] for s in actives_smiles]
    ext_dec_recs = [cand_recs[cand_idx_map[s]] for s in decoys_smiles]

    # Full dense K axis (every distinct available K in k_grid!)
    dense_k_axis = sorted({min(k, k_bank) for k in k_grid})
    panel_b_by_k: dict[str, dict[str, list[dict[str, float | int]]]] = {}
    mode2_by_k: dict[str, dict[str, list[dict[str, float | int]]]] = {}
    has_mode2 = bool(act_recs and ext_dec_recs)

    for k_eval in dense_k_axis:
        pol_tables: dict[str, list[dict[str, float | int]]] = {}
        m2_tables: dict[str, list[dict[str, float | int]]] = {}
        for pol_name, eq_flag in (("per_isomer", False), ("equalized_total", True)):
            c_rows: list[dict[str, float | int]] = []
            m2_rows: list[dict[str, float | int]] = []
            for c_val in c_grid:
                self_i4 = np.asarray(
                    [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in self_recs
                    ],
                    dtype=float,
                )
                self_ifull = np.asarray(
                    [
                        evaluate_record_at(
                            r,
                            k_ref=k_eval,
                            c_budget=c_val,
                            max_isomers=i_full_query,
                            equalize=eq_flag,
                        )[0]
                        for r in self_recs
                    ],
                    dtype=float,
                )
                nat_eval = [
                    evaluate_record_at(
                        r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                    )
                    for r in nat_recs
                ]
                nat_scores = np.asarray([x[0] for x in nat_eval], dtype=float)
                mean_confs_nat = float(np.mean([x[1] for x in nat_eval])) if nat_eval else 0.0

                s_b0 = np.asarray(
                    [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in b0_recs
                    ],
                    dtype=float,
                )
                s_b1 = np.asarray(
                    [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in b1_recs
                    ],
                    dtype=float,
                )
                s_b2 = np.asarray(
                    [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in b2_recs
                    ],
                    dtype=float,
                )
                m_b0 = float(s_b0.mean()) if len(s_b0) else 0.0
                m_b1 = float(s_b1.mean()) if len(s_b1) else 0.0
                m_b2 = float(s_b2.mean()) if len(s_b2) else 0.0
                chiral_shift = (m_b2 - m_b0) if (len(s_b2) and len(s_b0)) else 0.0

                self_p25 = float(np.percentile(self_i4, 25))
                decoy_p90 = float(np.percentile(nat_scores, 90))
                margin = self_p25 - decoy_p90
                sec_per_mol_16c = (mean_confs_nat * k_eval * (ms_per_align / 1000.0) * 1.35) / 16.0
                hrs_ns1k = (120_000 * sec_per_mol_16c) / 3600.0
                hrs_ns5k = (520_000 * sec_per_mol_16c) / 3600.0

                c_rows.append(
                    {
                        "C": int(c_val),
                        "self_2d_i4_mean": round(float(self_i4.mean()), 4),
                        "self_2d_i4_p25": round(self_p25, 4),
                        "self_2d_ifull_mean": round(float(self_ifull.mean()), 4),
                        "prior_decoy_mean": round(float(nat_scores.mean()), 4),
                        "prior_decoy_p90": round(decoy_p90, 4),
                        "signal_to_decoy_margin": round(margin, 4),
                        "decoy_chiral0_mean": round(m_b0, 4),
                        "decoy_chiral1_mean": round(m_b1, 4),
                        "decoy_chiral2_mean": round(m_b2, 4),
                        "chiral_shift_2_minus_0": round(chiral_shift, 4),
                        "mean_confs_evaluated": round(mean_confs_nat, 2),
                        "est_hours_100ep_ns1k_16c": round(hrs_ns1k, 2),
                        "est_hours_100ep_ns5k_16c": round(hrs_ns5k, 2),
                    }
                )

                if has_mode2:
                    a_sc = [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in act_recs
                    ]
                    d_sc = [
                        evaluate_record_at(
                            r, k_ref=k_eval, c_budget=c_val, max_isomers=4, equalize=eq_flag
                        )[0]
                        for r in ext_dec_recs
                    ]
                    em = enrichment_metrics(a_sc, d_sc)
                    m2_rows.append(
                        {
                            "C": int(c_val),
                            "n_actives": len(a_sc),
                            "n_decoys": len(d_sc),
                            **em,
                        }
                    )
            pol_tables[pol_name] = c_rows
            if has_mode2:
                m2_tables[pol_name] = m2_rows
        panel_b_by_k[str(k_eval)] = pol_tables
        if has_mode2:
            mode2_by_k[str(k_eval)] = m2_tables

    # 4. Automated decision rules + warnings + QueryProfileRecord
    rec_k, k_rationale = select_reference_k(
        panel_a["butina_density"], rmsd_pred=prof.rmsd_pred, k_cap=min(8, k_max)
    )
    k_key = str(min(rec_k, k_bank))
    if has_mode2:
        rec_c, c_rationale = select_candidate_c(
            mode2_by_k[k_key]["per_isomer"], metric_key="roc_auc", tolerance=0.01
        )
    else:
        rec_c, c_rationale = select_candidate_c(
            panel_b_by_k[k_key]["per_isomer"], metric_key="signal_to_decoy_margin"
        )

    sel_b_row = next(
        (r for r in panel_b_by_k[k_key]["per_isomer"] if int(r["C"]) == rec_c),
        panel_b_by_k[k_key]["per_isomer"][-1],
    )
    sel_a_row = next(
        (r for r in panel_a["butina_density"] if int(r["K_effective"]) == rec_k),
        panel_a["butina_density"][-1],
    )
    stereo_gap = float(sel_b_row["self_2d_ifull_mean"]) - float(sel_b_row["self_2d_i4_mean"])
    warnings = diagnose_query_warnings(
        query_mol,
        n_butina_clusters=int(bank_meta["n_butina_clusters"]),
        max_isomers=4,
        stereo_truncation_gap=stereo_gap if prof.theoretical_max_stereoisomers > 4 else None,
    )

    evidence: dict[str, Any] = {
        "rmsd_pred": prof.rmsd_pred,
        "n_butina_clusters": int(bank_meta["n_butina_clusters"]),
        "pool_coverage_pct": float(sel_a_row["pool_coverage_pct"]),
        "holdout_p10_combo": float(sel_a_row["holdout_p10_combo"]),
        "holdout_mean_combo": float(sel_a_row["holdout_mean_combo"]),
        "holdout_p90_rmsd": float(sel_a_row["holdout_p90_rmsd"]),
        "signal_to_decoy_margin": float(sel_b_row["signal_to_decoy_margin"]),
        "prior_p90": float(sel_b_row["prior_decoy_p90"]),
        "chiral_shift_2_minus_0": float(sel_b_row["chiral_shift_2_minus_0"]),
        "est_hours_100ep_ns5k_16c": float(sel_b_row["est_hours_100ep_ns5k_16c"]),
    }
    if has_mode2:
        sel_m2 = next(
            (r for r in mode2_by_k[k_key]["per_isomer"] if int(r["C"]) == rec_c),
            mode2_by_k[k_key]["per_isomer"][-1],
        )
        evidence.update(
            mode2_roc_auc=float(sel_m2["roc_auc"]),
            mode2_ef1=float(sel_m2["ef1"]),
            mode2_ef5=float(sel_m2["ef5"]),
            mode2_max_f1=float(sel_m2["max_f1"]),
        )

    cache_key = profile_cache_key(
        prof.canonical_smiles, color_ff=color_ff, alignment_shape_weight=opt_param
    )
    bundle_rel = f"_david/data/cache/query_profiles/{prof.slug}_{cache_key}"
    now_iso = datetime.now().isoformat(timespec="seconds")

    record = QueryProfileRecord(
        slug=prof.slug,
        name=prof.name,
        smiles=prof.canonical_smiles,
        smiles_sha256=prof.smiles_sha256,
        status="auto_calibrated",
        color_ff=color_ff,
        alignment_shape_weight=opt_param,
        reference_conformers=rec_k,
        max_conformers=rec_c,
        max_isomers=4,
        equalize_stereo_confs=False,
        reference_rmsd=None,
        reference_attempts=m_build,
        evidence=evidence,
        warnings=warnings,
        calibrated_at=now_iso,
        artifact_dir=bundle_rel,
        notes=f"{k_rationale}; {c_rationale}",
    )

    aligned_all, _, _ = _summarize_reference_alignment(
        banks["butina_all_clusters"],
        align_mode=align_mode,
        color_ff=color_ff,
        opt_param=opt_param,
        verify_rocs=False,
    )
    all_sizes = bank_meta["butina_all_sizes"]
    n_pool = max(1, int(bank_meta["n_build_pool"]))
    for idx, mol in enumerate(aligned_all):
        sz = int(all_sizes[idx]) if idx < len(all_sizes) else 1
        mol.SetProp("_Name", f"{prof.slug}_cluster_{idx + 1:02d}_n{sz}")
        mol.SetIntProp("cluster_rank", idx + 1)
        mol.SetIntProp("cluster_size", sz)
        mol.SetDoubleProp("cluster_share_pct", round(100.0 * sz / n_pool, 2))
        mol.SetBoolProp("in_recommended_top_k", idx < rec_k)

    aligned_refs, _, align_summary = _summarize_reference_alignment(
        primary_bank[:rec_k],
        align_mode=align_mode,
        color_ff=color_ff,
        opt_param=opt_param,
    )
    for idx, mol in enumerate(aligned_refs):
        sz = int(all_sizes[idx]) if idx < len(all_sizes) else 1
        mol.SetProp("_Name", f"{prof.slug}_cluster_{idx + 1:02d}_n{sz}")
        mol.SetIntProp("cluster_rank", idx + 1)
        mol.SetIntProp("cluster_size", sz)
        mol.SetDoubleProp("cluster_share_pct", round(100.0 * sz / n_pool, 2))

    elapsed = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "profile": prof.__dict__,
        "recommendation": {
            **record.to_dict(),
            "k_rationale": k_rationale,
            "c_rationale": c_rationale,
        },
        "warnings": list(warnings),
        "reference_bank_meta": bank_meta,
        "reference_alignment": align_summary,
        "conformer_symmetry_check": symmetry_check,
        "panel_a_reference_self_recovery": panel_a,
        "panel_b_candidate_vs_prior_by_k": panel_b_by_k,
        "mode2_enrichment_by_k": mode2_by_k,
        "timing": {
            "elapsed_s": elapsed,
            "workers": workers,
            "ms_per_alignment": round(ms_per_align, 3),
            "n_holdout_poses": len(holdout_pool),
            "n_natural_decoys": len(nat_recs),
            "n_stratified_per_bucket": len(b0_recs),
            "n_mode2_actives": len(act_recs),
            "n_mode2_decoys": len(ext_dec_recs),
        },
    }
    return report, record, aligned_refs, aligned_all


def write_markdown_report(results: Sequence[dict[str, Any]], out_md: Path) -> Path:
    """Write a human-readable pedagogical calibration report (AI-unreviewed header included)."""
    lines: list[str] = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        "# DrugEx 3D Conformer Calibration Report",
        "",
        "Production query calibration using live pure-`ETKDGv3` + `rdShapeAlign` scoring, "
        "Populated-Basin MaxMin comparison, `2 × 2` conformer-symmetry validation, and full `K × C` grids.",
        "",
    ]
    for res in results:
        p = res["profile"]
        r = res["recommendation"]
        m = res["reference_bank_meta"]
        k_rec = int(r["reference_conformers"])
        c_rec = int(r["max_conformers"])
        lines.extend(
            [
                f"## {p['name']} (`slug: {p['slug']}`)",
                "",
                f"- **Topology & Flexibility:** `N_HA = {p['n_heavy_atoms']}`, `N_R = {p['n_rotatable_bonds']}`, `N_NARA = {p['n_non_arom_sp3_ring_atoms']}` (`N_ER = {p['effective_rotors']}`) → PubChem3D `RMSD_pred = {p['rmsd_pred']:.1f} Å` (`{m['n_butina_clusters']}` Taylor–Butina clusters from `{m['n_build_pool']}` pure `ETKDGv3` embeds).",
                f"- **Stereochemistry:** `{p['n_chiral_total']}` stereocenters (`{p['n_chiral_unassigned']}` unassigned; `2^n = {p['theoretical_max_stereoisomers']}`).",
                f"- **Recommended RL Settings:** **`K = {k_rec}`**, **`C = {c_rec} / isomer`**, **`I = {r['max_isomers']}`**, `equalize_stereo_confs = {r['equalize_stereo_confs']}`.",
                f"  - *K rationale:* {r['k_rationale']}",
                f"  - *C rationale:* {r['c_rationale']}",
                f"- **Ready-to-Run Local RL:** `python -m _david.code.rl --profile {p['slug']} --tag {p['slug']}_prod`",
                "",
            ]
        )
        if res.get("warnings"):
            lines.append("### Chemistry & Sampling Warnings")
            lines.append("")
            for w in res["warnings"]:
                lines.append(f"- **Warning:** {w}")
            lines.append("")

        lines.extend(
            [
                "### Panel A — Reference Bank `K` & Selection Method (`Held-Out Query Self-Recovery`)",
                "",
                "| `K` | Butina `Cov %` | Butina `p10 / mean ComboT` | Butina `p90 RMSD` | Populated-MaxMin `p10 / mean` | `UFF-min` vs `ETKDG` (mismatch) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        pa = res["panel_a_reference_self_recovery"]
        bd_map = {row["K_requested"]: row for row in pa.get("butina_density", [])}
        pm_map = {row["K_requested"]: row for row in pa.get("butina_populated_maxmin", [])}
        uf_map = {row["K_requested"]: row for row in pa.get("uff_min_rmsd", [])}
        for k_val in sorted(bd_map):
            bd, pm, uf = bd_map[k_val], pm_map.get(k_val, {}), uf_map.get(k_val, {})
            cov_s = f"{bd['pool_coverage_pct']:.1f}%" if bd["pool_coverage_pct"] >= 0 else "—"
            lines.append(
                f"| `{k_val}` | `{cov_s}` | `{bd['holdout_p10_combo']:.3f} / {bd['holdout_mean_combo']:.3f}` | "
                f"`{bd['holdout_p90_rmsd']:.2f} Å` | "
                f"`{pm.get('holdout_p10_combo', 0):.3f} / {pm.get('holdout_mean_combo', 0):.3f}` | "
                f"`{uf.get('holdout_p10_combo', 0):.3f} / {uf.get('holdout_mean_combo', 0):.3f}` |"
            )

        sym = res.get("conformer_symmetry_check") or {}
        if sym:
            lines.extend(
                [
                    "",
                    f"- **Populated-Basin MaxMin clusters (1-based rank / pool %):** `{list(zip(m['populated_maxmin_cluster_ranks_1based'], m['populated_maxmin_cluster_shares_pct']))}` (zero singletons).",
                    f"- **2×2 Conformer Symmetry (`K={sym['k_checked']}`, `ETKDG → UFF` shift `mean {sym['etkdg_to_uff_mean_rmsd']:.2f} Å`, `max {sym['etkdg_to_uff_max_rmsd']:.2f} Å`):** "
                    f"`Butina→ETKDG = {sym['butina_vs_etkdg_mean']:.3f}`, `UFF→UFF = {sym['uff_vs_uff_mean']:.3f}`, "
                    f"mismatched `UFF→ETKDG = {sym['uff_vs_etkdg_mean']:.3f}` / `Butina→UFF = {sym['butina_vs_uff_mean']:.3f}`.",
                ]
            )

        ali = res.get("reference_alignment") or {}
        if ali and int(ali.get("n_conformers", 0)) >= 2:
            raw_r = ", ".join(f"{v:.2f}" for v in ali.get("raw_unaligned_rmsd", []))
            sym_r = ", ".join(f"{v:.2f}" for v in ali.get("aligned_sym_rmsd", []))
            core_r = ", ".join(f"{v:.2f}" for v in ali.get("aligned_core_rmsd", []))
            inv_diff = float(ali.get("rocs_invariance_max_diff", 0.0))
            lines.extend(
                [
                    "",
                    "### 3D Reference Conformer Alignment & ROCS Invariance",
                    "",
                    f"- **Alignment (`mode = {ali['mode']}`, anchor = Conformer `#1`, largest ring system = `{ali['core_atom_count']}` heavy atoms):** "
                    f"raw unaligned heavy RMSD `[{raw_r}] Å` → aligned symmetry-aware heavy RMSD `[{sym_r}] Å` "
                    f"(ring-core RMSD `[{core_r}] Å`; max internal distance error `{float(ali.get('max_internal_dist_err', 0.0)):.2e} Å`).",
                    f"- **ROCS rigid-body invariance check:** max `|ΔComboT|` across all reference pairs before vs. after superposition = **`{inv_diff:.2e}`**.",
                    "- **Scope caveat:** Rigid-body superposition makes `reference_recommended.sdf` / `reference_aligned.pdb` directly inspectable in 3D viewers (Mol*/PyMOL), showing the internal torsional/ring-pucker diversity of the `K`-pose bank. It is **not** a shared rigid pharmacophore frame used by ROCS during RL: `ComboROCSScorer` aligns each generated candidate independently onto each of the `K` poses in a rotation/translation-invariant inertial frame.",
                ]
            )

        k_key = str(k_rec) if str(k_rec) in res["panel_b_candidate_vs_prior_by_k"] else next(iter(res["panel_b_candidate_vs_prior_by_k"]))
        pb = res["panel_b_candidate_vs_prior_by_k"][k_key]
        lines.extend(
            [
                "",
                f"### Panel B — Candidate `C` & Stereoisomer Policy at `K = {k_key}`",
                "",
                "| `C` | Policy | `2D Self p25 / mean` (`I=4`) | `2D Self` (`I=all`) | `Prior p90` | **`Margin`** | `Chiral Δ(2−0)` | Mean Confs | Est. `100ep` (`ns=5k`, `16c`) |",
                "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pol_label, pol_key in (("per_iso", "per_isomer"), ("eq_tot", "equalized_total")):
            for row in pb[pol_key]:
                lines.append(
                    f"| `{row['C']}` | `{pol_label}` | `{row['self_2d_i4_p25']:.3f} / {row['self_2d_i4_mean']:.3f}` | "
                    f"`{row['self_2d_ifull_mean']:.3f}` | `{row['prior_decoy_p90']:.3f}` | "
                    f"**`{row['signal_to_decoy_margin']:+.3f}`** | `{row['chiral_shift_2_minus_0']:+.3f}` | "
                    f"`{row['mean_confs_evaluated']:.1f}` | `{row['est_hours_100ep_ns5k_16c']:.2f} h` |"
                )

        m2 = res.get("mode2_enrichment_by_k") or {}
        if m2 and k_key in m2:
            lines.extend(
                [
                    "",
                    f"### Mode 2 — External Active/Decoy Enrichment at `K = {k_key}` (`per_isomer`)",
                    "",
                    "| `C` | `ROC-AUC` | `EF1%` | `EF5%` | `Max F1` |",
                    "|---:|---:|---:|---:|---:|",
                ]
            )
            for row in m2[k_key]["per_isomer"]:
                lines.append(
                    f"| `{row['C']}` | `{row['roc_auc']:.4f}` | `{row['ef1']:.2f}` | `{row['ef5']:.2f}` | `{row['max_f1']:.4f}` |"
                )
        lines.append("")

    atomic_write_text(out_md, "\n".join(lines))
    return out_md


def persist_bundle(
    report: dict[str, Any],
    record: QueryProfileRecord,
    ref_mols: list[Chem.Mol],
    *,
    all_cluster_mols: Sequence[Chem.Mol] = (),
    register: bool = False,
    approve: bool = False,
    align_mode: str = "global",
    registry_path: Path = QUERY_PROFILE_REGISTRY,
    cache_root: Path = QUERY_PROFILE_CACHE_DIR,
) -> Path:
    """Save content-addressed bundle (JSON, 3D HTML, MD, aligned top-K + all-cluster SDF & PDB, profile)."""
    cache_key = profile_cache_key(
        record.smiles,
        color_ff=record.color_ff,
        alignment_shape_weight=record.alignment_shape_weight,
        conformer_engine=record.conformer_engine,
    )
    bundle_dir = cache_root / f"{record.slug}_{cache_key}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    final_record = (
        QueryProfileRecord(
            **{
                **{f.name: getattr(record, f.name) for f in record.__dataclass_fields__.values()},
                "status": "approved" if approve else record.status,
                "artifact_dir": str(bundle_dir.relative_to(PROJECT_ROOT))
                if bundle_dir.is_relative_to(PROJECT_ROOT)
                else str(bundle_dir),
            }
        )
    )
    atomic_write_text(bundle_dir / "profile.json", json.dumps(final_record.to_dict(), indent=2) + "\n")
    atomic_write_text(bundle_dir / "prebench_full.json", json.dumps(report, indent=2) + "\n")
    write_markdown_report([report], bundle_dir / "report.md")
    write_3d_html_report([report], bundle_dir / "report_3d.html")
    if ref_mols:
        aligned_refs, core_refs, _ = _summarize_reference_alignment(
            ref_mols,
            align_mode=align_mode,
            color_ff=record.color_ff,
            opt_param=record.alignment_shape_weight,
            verify_rocs=False,
        )
        write_sdf(bundle_dir / "reference_recommended.sdf", aligned_refs)
        export_aligned_ensemble_pdb(
            aligned_refs,
            bundle_dir / "reference_aligned.pdb",
            include_hs=False,
            resname="LIG",
            remarks=(
                f"DrugEx K={len(aligned_refs)} recommended reference conformers for {record.name} (slug={record.slug})",
                f"Alignment mode: {align_mode} (proper det=+1 rigid-body onto Conformer #1 / Chain A)",
                "Chains A, B, C, ... correspond to Taylor-Butina cluster centroids #1..K",
            ),
        )
        if core_refs is not None and align_mode != "core":
            export_aligned_ensemble_pdb(
                core_refs,
                bundle_dir / "reference_aligned_core.pdb",
                include_hs=False,
                resname="LIG",
                remarks=(
                    f"DrugEx K={len(core_refs)} core-anchored conformers for {record.name} (slug={record.slug})",
                    "Alignment mode: core (largest fused/spiro ring system anchored to Chain A)",
                    "Chains A, B, C, ... correspond to Taylor-Butina cluster centroids #1..K",
                ),
            )

    if all_cluster_mols:
        aligned_all, core_all, _ = _summarize_reference_alignment(
            all_cluster_mols,
            align_mode=align_mode,
            color_ff=record.color_ff,
            opt_param=record.alignment_shape_weight,
            verify_rocs=False,
        )
        write_sdf(bundle_dir / "reference_all_clusters.sdf", aligned_all)
        export_aligned_ensemble_pdb(
            aligned_all,
            bundle_dir / "reference_all_clusters_aligned.pdb",
            include_hs=False,
            resname="LIG",
            remarks=(
                f"DrugEx ALL {len(aligned_all)} Taylor-Butina cluster centroids for {record.name} (slug={record.slug})",
                f"Alignment mode: {align_mode} onto Chain A (includes minority clusters with <3 conformers)",
            ),
        )
        if core_all is not None and align_mode != "core":
            export_aligned_ensemble_pdb(
                core_all,
                bundle_dir / "reference_all_clusters_core.pdb",
                include_hs=False,
                resname="LIG",
                remarks=(
                    f"DrugEx ALL {len(core_all)} core-anchored Taylor-Butina centroids for {record.name} (slug={record.slug})",
                    "Alignment mode: core (largest fused/spiro ring system anchored to Chain A)",
                ),
            )

    if register or approve:
        save_profile(final_record, registry_path=registry_path, preserve_approved=not approve)
        logger.info(
            f"Registered query profile {final_record.slug!r} ({final_record.status}) in {registry_path}"
        )
    return bundle_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for production 3D conformer calibration."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List all registered query profiles in _david/data/query_profiles/registry.json and exit.",
    )
    parser.add_argument(
        "--preset",
        choices=("egcg", "estradiol", "imatinib", "thqx4c", "all3"),
        default="egcg",
        help="Built-in query preset ('all3' calibrates EGCG + Estradiol + Imatinib).",
    )
    parser.add_argument("--smiles", default="", help="Custom query SMILES overriding --preset.")
    parser.add_argument("--sdf", type=Path, default=None, help="Load first query molecule from SDF.")
    parser.add_argument("--name", default="", help="Display name for custom --smiles / --sdf.")
    parser.add_argument("--slug", default="", help="Registry slug override (default: slugified name).")
    parser.add_argument("--actives", type=Path, default=None, help="Mode-2 actives SMILES/SDF/TSV.")
    parser.add_argument("--decoys", type=Path, default=None, help="Mode-2 decoys SMILES/SDF/TSV.")
    parser.add_argument("--max-mode2-decoys", type=int, default=200, help="Cap Mode-2 decoys scored.")
    parser.add_argument("--prior-tsv", type=Path, default=None, help="Path to cached prior TSV.")
    parser.add_argument("--m-build", type=int, default=250, help="Reference embedding pool M.")
    parser.add_argument("--m-eval", type=int, default=100, help="Held-out query poses M_eval.")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum K evaluated (default: 8).")
    parser.add_argument("--c-max", type=int, default=30, help="Maximum C evaluated (default: 30).")
    parser.add_argument("--per-chiral-decoys", type=int, default=16, help="Decoys per chiral bin.")
    parser.add_argument("--n-natural-decoys", type=int, default=50, help="Natural prior decoys.")
    parser.add_argument("--n-self-trials", type=int, default=5, help="2D self-recovery seed trials.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Worker processes (-1 = auto).")
    parser.add_argument(
        "--align-mode",
        choices=("global", "core"),
        default="global",
        help="Rigid-body 3D superposition mode for K reference conformers ('global' = symmetry-aware all-heavy RMSD, 'core' = largest fused/spiro ring system).",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Upsert calibrated profile(s) into _david/data/query_profiles/registry.json.",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Mark calibrated profile(s) as human-approved in registry.json.",
    )
    parser.add_argument(
        "--combined-out",
        type=Path,
        default=None,
        help="Optional directory to also write a combined multi-molecule 3D HTML & Markdown summary.",
    )
    args = parser.parse_args(argv)

    if args.list_profiles:
        reg = load_registry()
        if not reg:
            print(f"No query profiles registered in {QUERY_PROFILE_REGISTRY}")
            return 0
        for slug, rec in reg.items():
            print(
                f"{slug:<14} [{rec.status:<15}] K={rec.reference_conformers} C={rec.max_conformers} "
                f"I={rec.max_isomers} eq={rec.equalize_stereo_confs} | {rec.name} ({rec.artifact_dir})"
            )
        return 0

    prior_tsv = args.prior_tsv or find_default_prior_tsv()
    actives_smi = load_smiles_file(args.actives) if args.actives else []
    decoys_smi = load_smiles_file(args.decoys, max_mols=args.max_mode2_decoys) if args.decoys else []

    if args.sdf is not None:
        suppl = Chem.SDMolSupplier(str(args.sdf), removeHs=True)
        mol0 = next((m for m in suppl if m is not None), None)
        if mol0 is None:
            raise SystemExit(f"No valid molecule found in SDF {args.sdf}")
        q_name = args.name or (mol0.GetProp("_Name") if mol0.HasProp("_Name") else args.sdf.stem)
        q_slug = args.slug or slugify_query_name(q_name)
        queries = [(q_slug, q_name, Chem.MolToSmiles(mol0, isomericSmiles=True))]
    elif args.smiles.strip():
        q_name = args.name or "CustomQuery"
        q_slug = args.slug or slugify_query_name(q_name)
        queries = [(q_slug, q_name, args.smiles.strip())]
    elif args.preset == "all3":
        queries = [PRESET_QUERIES[k] for k in ("egcg", "estradiol", "imatinib")]
    else:
        queries = [PRESET_QUERIES[args.preset]]

    reports: list[dict[str, Any]] = []
    for q_slug, q_name, q_smi in queries:
        report, record, ref_mols, all_cluster_mols = run_calibration(
            q_name,
            q_smi,
            slug=q_slug,
            prior_tsv=prior_tsv,
            actives_smiles=actives_smi,
            decoys_smiles=decoys_smi,
            m_build=args.m_build,
            m_eval=args.m_eval,
            k_max=args.k_max,
            c_max=args.c_max,
            n_self_trials=args.n_self_trials,
            per_chiral_decoys=args.per_chiral_decoys,
            n_natural_decoys=args.n_natural_decoys,
            align_mode=args.align_mode,
            n_jobs=args.n_jobs,
        )
        bundle_dir = persist_bundle(
            report,
            record,
            ref_mols,
            all_cluster_mols=all_cluster_mols,
            register=args.register,
            approve=args.approve,
            align_mode=args.align_mode,
        )
        logger.info(
            f"[{record.slug}] Recommended K={record.reference_conformers}, C={record.max_conformers} "
            f"-> bundle {bundle_dir} (3D HTML: {bundle_dir / 'report_3d.html'})"
        )
        reports.append(report)

    if args.combined_out is not None and reports:
        args.combined_out.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            args.combined_out / "combined_prebench.json",
            json.dumps(reports, indent=2) + "\n",
        )
        write_markdown_report(reports, args.combined_out / "combined_report.md")
        write_3d_html_report(reports, args.combined_out / "combined_3d.html")
        logger.info(f"Wrote combined multi-molecule 3D dashboard to {args.combined_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
