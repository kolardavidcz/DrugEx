"""Final 2x2 non-RL tie-breaker: CONFORGE Systematic Default vs. Best as RL candidate engine.

Settles the last open ``CONFORGE`` architectural fork requested unanimously by both debate
advocates in Round 5 (after discovering that legacy ``protocol_ablation.py`` assigned the
non-property ``sampleAngleToleranceRanges`` instead of CDPKit's real C++ boolean property
``sampleAngleTolRanges``):

- **Reference banks (``K = 4``, ``1.0 x RMSD_pred``):**
  - ``CF_Def_Ref``: ``sampleAngleTolRanges = False``, ``minRMSD = RMSD_pred``, ``E_win = 20``
  - ``CF_Best_Ref``: ``sampleAngleTolRanges = True``, ``minRMSD = RMSD_pred``, ``E_win = 15``
    (also verifies native C++ ``minRMSD = RMSD_pred`` vs ``0.3 A + greedy RMSD_pred`` on EGCG)
- **RL Candidate modes (``minRMSD = 0.5 A``, ``E_win = 15 kcal/mol``, ``max_isomers = 4``):**
  - **Arm A (``CF_Def_Cand``):** ``sampleAngleTolRanges = False``
  - **Arm B (``CF_Best_Cand``):** ``sampleAngleTolRanges = True``

Measures head-to-head:
1. Generation speed, emitted conformer counts, timeouts, and steric clashes
   (``< 0.70`` severe / ``< 0.78`` mild ``d / sum R_vdW``, split heavy-heavy vs H-involved)
   on ``200`` stratified DrugEx prior molecules (oversampling flexible ``RotB >= 7``) + ``105``
   wet-lab ``NMNAT2`` analogs.
2. End-to-end ``gen + rdShapeAlign(fdef)`` wall-clock cost, ``Prior p90``, ``EGCG Self``,
   ``NMNAT2 AUC40 / AUC_pot22 / BEDROC(20)`` across all 4 cells of the ``2 x 2`` matrix.
3. Multi-query ``Self``, ``Prior p90``, ``Self - p90``, ``Z_self``, and ``Rank-1`` across
   ``9`` stratified prior queries (``3`` rigid / ``3`` intermediate / ``3`` flexible) x ``40``
   prior decoys.

Usage::

    python -m _david.code.micro_studies.conformer.conforge_cand_best_vs_default
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from scipy.stats import wilcoxon

from _david.code.micro_studies.conformer.platinum_ref_selection import (
    MAX_RMS_MATCHES,
    _build_heavy_stack,
    _pairwise_rmsd_condensed,
)
from _david.code.micro_studies.conformer.prior_selectivity_guardrail import (
    EGCG_SMILES,
    NMNAT2_TSV,
    PRIOR_MOL_TSV,
    _make_conforge_pool,
    _roc_auc_and_cliffs_d,
)
from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.parallel import resolve_workers
from _david.code.rl.infra.provenance import atomic_write_text
from _david.code.rl.scorers.conformers import pubchem3d_rmsd_cutoff
from _david.code.rl.scorers.rocs import (
    _prepare_query_mol_fixed,
    _prepare_ref_mol_no_norm,
    pair_scores,
)
from drugex.training.scorers.parallel import pool_context

logger = logging.getLogger(__name__)

OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "conforge_cand_best_vs_default"

_PT = Chem.GetPeriodicTable()

_W_CG_DEF: Any = None
_W_CG_BEST: Any = None
_W_CChem: Any = None
_W_CBase: Any = None
_W_ConfGen: Any = None
_W_REF_PREPS: dict[str, list[list[tuple[Any, float, float]]]] = {}
_W_REF_MOLS: dict[str, list[Chem.Mol]] = {}


def _init_worker(ref_blocks: dict[str, list[str]]) -> None:
    global _W_CG_DEF, _W_CG_BEST, _W_CChem, _W_CBase, _W_ConfGen, _W_REF_PREPS, _W_REF_MOLS
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase = CBase
    _W_CChem = CChem
    _W_ConfGen = ConfGen

    def _make_cg(sample_tol: bool) -> Any:
        cg = ConfGen.ConformerGenerator()
        s = cg.settings
        s.sampleAngleTolRanges = bool(sample_tol)
        s.minRMSD = 0.5
        s.energyWindow = 15.0
        s.maxNumOutputConformers = 15
        s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
        s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
        s.strictForceFieldParam = False
        s.fragmentBuildSettings.strictForceFieldParam = False
        s.timeout = 10_000
        return cg

    _W_CG_DEF = _make_cg(False)
    _W_CG_BEST = _make_cg(True)

    _W_REF_MOLS = {}
    _W_REF_PREPS = {}
    for gk, blocks in ref_blocks.items():
        mols = [Chem.MolFromMolBlock(b, removeHs=False, sanitize=True) for b in blocks]
        _W_REF_MOLS[gk] = mols
        _W_REF_PREPS[gk] = [_prepare_ref_mol_no_norm(m, True, False, "fdef") for m in mols]


def _nonbonded_clash_ratios(mol: Chem.Mol) -> tuple[float, float]:
    """Return ``(min_all_atom_ratio, min_heavy_atom_ratio)`` of ``d / (R_vdW_i + R_vdW_j)`` for >= 1-4 pairs."""
    n = mol.GetNumAtoms()
    if n < 2 or mol.GetNumConformers() == 0:
        return 2.0, 2.0
    pos = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float64)
    z = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in range(n)], dtype=int)
    r_vdw = np.array([_PT.GetRvdw(int(zi)) for zi in z], dtype=np.float64)
    # Exclude 1-2 and 1-3 bonded pairs using topological distance matrix
    dm = Chem.GetDistanceMatrix(mol)
    mask = np.triu(dm >= 3.0, k=1)
    if not np.any(mask):
        return 2.0, 2.0
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    rsum = r_vdw[:, None] + r_vdw[None, :]
    ratios = dist / np.maximum(rsum, 1e-6)
    min_all = float(np.min(ratios[mask]))
    h_mask = mask & (z[:, None] > 1) & (z[None, :] > 1)
    min_heavy = float(np.min(ratios[h_mask])) if np.any(h_mask) else 2.0
    return min_all, min_heavy


def _gen_cands(cg: Any, smi: str, max_c: int, max_isomers: int) -> tuple[list[Chem.Mol], int, float]:
    """Generate candidates under ``cg`` and return ``(mols, n_timeouts, elapsed_s)``."""
    t0 = time.perf_counter()
    m2d = Chem.MolFromSmiles(smi)
    if m2d is None:
        return [], 0, time.perf_counter() - t0
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=max_isomers)
        )
    ) or [m2d]
    cg.settings.maxNumOutputConformers = int(max_c)
    out: list[Chem.Mol] = []
    n_to = 0
    for iso in isos:
        iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
        cmol = _W_CChem.BasicMolecule()
        if not _W_CChem.parseSMILES(iso_smi, cmol):
            continue
        _W_ConfGen.prepareForConformerGeneration(cmol)
        st = int(cg.generate(cmol))
        if st == int(_W_ConfGen.ReturnCode.TIMEOUT):
            n_to += 1
        if int(cg.getNumConformers()) == 0:
            continue
        cg.setConformers(cmol)
        oss = _W_CBase.StringIOStream()
        w = _W_CChem.SDFMolecularGraphWriter(oss)
        _W_CChem.setMultiConfExportParameter(w, True)
        _W_CChem.setCoordinatesDimensionParameter(w, 3)
        w.write(cmol)
        w.close()
        sup = Chem.SDMolSupplier()
        sup.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        out.extend([m for m in sup if m is not None][:max_c])
    return out, n_to, time.perf_counter() - t0


def _score_against_group(
    cands: list[Chem.Mol], group_key: str
) -> tuple[list[float], float]:
    """Align ``cands`` against every unique ref pose in ``group_key`` and return ``(scores, elapsed_s)``."""
    t0 = time.perf_counter()
    if not cands or group_key not in _W_REF_PREPS:
        return [], 0.0
    pqs = [_prepare_query_mol_fixed(m, True, False, "fdef", False) for m in cands]
    vec: list[float] = []
    for rm, rp in zip(_W_REF_MOLS[group_key], _W_REF_PREPS[group_key]):
        best = 0.0
        for cm, pq in zip(cands, pqs):
            st, ct, _, _ = pair_scores(
                cm, rm, opt_param=0.5, use_colors=True, color_ff="fdef",
                _prepared_query=pq, _prepared_ref=rp,
            )
            if st + ct > best:
                best = st + ct
        vec.append(float(best))
    return vec, time.perf_counter() - t0


def _eval_mol_worker(
    args: tuple[str, str, int, int, list[str], bool],
) -> dict[str, Any]:
    """Generate both Default and Best candidates, audit clashes, and score requested reference groups."""
    mid, smi, max_c, max_iso, score_groups, audit_clashes = args
    res: dict[str, Any] = {"id": mid}
    for mode, cg in (("def", _W_CG_DEF), ("best", _W_CG_BEST)):
        cands, n_to, t_gen = _gen_cands(cg, smi, max_c, max_iso)
        min_all = 2.0
        min_heavy = 2.0
        if audit_clashes and cands:
            # Check worst clash ratio across up to first 10 conformers
            for m in cands[:10]:
                a_r, h_r = _nonbonded_clash_ratios(m)
                if a_r < min_all:
                    min_all = a_r
                if h_r < min_heavy:
                    min_heavy = h_r
        scores: dict[str, list[float]] = {}
        t_rocs = 0.0
        for gk in score_groups:
            vec, dt = _score_against_group(cands, gk)
            scores[gk] = vec
            t_rocs += dt
        res[mode] = {
            "n_confs": len(cands),
            "n_to": n_to,
            "t_gen": t_gen,
            "t_rocs": t_rocs,
            "min_all_ratio": min_all,
            "min_heavy_ratio": min_heavy,
            "scores": scores,
        }
    return res


def _build_2x2_ref_bank(smi: str) -> tuple[list[Chem.Mol], dict[str, list[int]], float]:
    """Build deduplicated unique poses for ``CF_Def_Ref`` & ``CF_Best_Ref`` (K=4, 1.0xRMSD_pred)."""
    m2d = Chem.MolFromSmiles(smi)
    assert m2d is not None
    isos = list(
        EnumerateStereoisomers(
            m2d, StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=1)
        )
    )
    iso = isos[0] if isos else m2d
    iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
    rp = pubchem3d_rmsd_cutoff(iso)

    def_mols, _ = _make_conforge_pool(
        iso_smi, sample_tol=False, min_rmsd=rp, energy_win=20.0, max_out=100
    )
    # Direct native CDPKit C++ minRMSD = RMSD_pred with sampleAngleTolRanges = True
    best_native, _ = _make_conforge_pool(
        iso_smi, sample_tol=True, min_rmsd=rp, energy_win=15.0, max_out=40
    )
    # Also check 0.3 A + greedy RMSD_pred parity
    best_03, _ = _make_conforge_pool(
        iso_smi, sample_tol=True, min_rmsd=0.3, energy_win=15.0, max_out=200
    )
    best_greedy: list[Chem.Mol] = []
    if best_03:
        cap = min(len(best_03), 60)
        _, rmat = _pairwise_rmsd_condensed(_build_heavy_stack(best_03[:cap]))
        chosen: list[int] = []
        for i in range(cap):
            if all(float(rmat[i, p]) >= rp for p in chosen):
                chosen.append(i)
                if len(chosen) >= 4:
                    break
        best_greedy = [best_03[i] for i in chosen]

    # Measure max RMSD mismatch between native C++ minRMSD=rp vs 0.3A+greedy
    parity_rmsd = 0.0
    if best_native and best_greedy:
        for m_nat, m_gr in zip(best_native[:4], best_greedy[:4]):
            d = float(
                rdMolAlign.GetBestRMS(
                    Chem.RemoveHs(Chem.Mol(m_nat)),
                    Chem.RemoveHs(Chem.Mol(m_gr)),
                    maxMatches=MAX_RMS_MATCHES,
                )
            )
            parity_rmsd = max(parity_rmsd, d)

    uniq_full: list[Chem.Mol] = []
    uniq_nh: list[Chem.Mol] = []
    idx_map: dict[str, list[int]] = {}
    for label, mols_k in (("CF_Def_Ref", def_mols[:4]), ("CF_Best_Ref", best_native[:4])):
        ids: list[int] = []
        for m in mols_k:
            mh = Chem.RemoveHs(Chem.Mol(m))
            found = -1
            for ui, unh in enumerate(uniq_nh):
                if float(rdMolAlign.GetBestRMS(Chem.Mol(mh), Chem.Mol(unh), maxMatches=100)) < 0.05:
                    found = ui
                    break
            if found < 0:
                found = len(uniq_full)
                uniq_full.append(m)
                uniq_nh.append(mh)
            ids.append(found)
        idx_map[label] = ids
    return uniq_full, idx_map, parity_rmsd


def main() -> int:
    """Run the final 2x2 CONFORGE candidate preset tie-breaker."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()

    prior_df = pd.read_csv(PRIOR_MOL_TSV, sep="\t")
    nmnat2_df = pd.read_csv(NMNAT2_TSV, sep="\t")
    nmnat2_test = nmnat2_df[(nmnat2_df["is_tested"] == 1) & (nmnat2_df["is_egcg"] == 0)].copy()

    rng = np.random.default_rng(42)
    non_ref = prior_df[prior_df["is_reference"] == 0].copy()
    # 200 stratified prior molecules (50 rigid, 75 intermediate, 75 flexible) for speed + clash audit
    tier_lists: dict[str, list[tuple[str, str, str]]] = {}
    for tier, n_pick in (("rigid", 50), ("intermediate", 75), ("flexible", 75)):
        sub = non_ref[non_ref["flexibility_class"] == tier].reset_index(drop=True)
        picks = sorted(
            int(i) for i in rng.choice(len(sub), size=min(n_pick, len(sub)), replace=False)
        )
        items = [
            (f"P_{int(sub.loc[p, 'mol_idx']):04d}", str(sub.loc[p, "canonical_smiles"]), tier)
            for p in picks
        ]
        rng.shuffle(items)
        tier_lists[tier] = items

    # Stratified, balanced decoy cohorts (zero tier bias!)
    egcg_decoy_set = set(
        [m[0] for m in tier_lists["rigid"][:30]]
        + [m[0] for m in tier_lists["intermediate"][:35]]
        + [m[0] for m in tier_lists["flexible"][:35]]
    )
    gen_decoy_set = set(
        [m[0] for m in tier_lists["rigid"][:14]]
        + [m[0] for m in tier_lists["intermediate"][:15]]
        + [m[0] for m in tier_lists["flexible"][:15]]
    )
    audit_mols: list[tuple[str, str, str]] = (
        tier_lists["rigid"] + tier_lists["intermediate"] + tier_lists["flexible"]
    )
    egcg_decoy_ids = [mid for mid, _, _ in audit_mols if mid in egcg_decoy_set]
    gen_decoy_ids = [mid for mid, _, _ in audit_mols if mid in gen_decoy_set]

    # 9 stratified prior queries (3 rigid, 3 intermediate, 3 flexible)
    ref_pool = prior_df[prior_df["is_reference"] == 1].copy()
    gen_queries: list[tuple[str, str, str]] = []
    for tier in ("rigid", "intermediate", "flexible"):
        sub = ref_pool[ref_pool["flexibility_class"] == tier].reset_index(drop=True)
        picks = sorted(int(i) for i in rng.choice(len(sub), size=3, replace=False))
        for p in picks:
            gen_queries.append(
                (f"q_{int(sub.loc[p, 'mol_idx']):04d}", str(sub.loc[p, "canonical_smiles"]), tier)
            )

    ref_blocks: dict[str, list[str]] = {}
    ref_maps: dict[str, dict[str, list[int]]] = {}
    parities: dict[str, float] = {}

    u_egcg, m_egcg, par_egcg = _build_2x2_ref_bank(EGCG_SMILES)
    ref_blocks["EGCG"] = [Chem.MolToMolBlock(m) for m in u_egcg]
    ref_maps["EGCG"] = m_egcg
    parities["EGCG"] = par_egcg
    logger.info(f"EGCG unique poses={len(u_egcg)}, native-vs-greedy max RMSD={par_egcg:.4f} A")

    q_keys: list[str] = []
    for qid, qsmi, qtier in gen_queries:
        uq, mq, pq = _build_2x2_ref_bank(qsmi)
        ref_blocks[qid] = [Chem.MolToMolBlock(m) for m in uq]
        ref_maps[qid] = mq
        parities[qid] = pq
        q_keys.append(qid)
        logger.info(f"  {qid} ({qtier}): uniq={len(uq)}, native-vs-greedy max RMSD={pq:.4f} A")

    # Build worker tasks with uniform C = 10/iso across all 200 prior + 105 NMNAT2 molecules:
    # - EGCG_SELF + 105 NMNAT2 (score EGCG, clash audit)
    # - 200 stratified prior molecules (100 balanced score EGCG; 44 balanced score 9 queries)
    # - 9 query self molecules (score own qid)
    tasks: list[tuple[str, str, int, int, list[str], bool]] = [
        ("EGCG_SELF", EGCG_SMILES, 10, 4, ["EGCG"], True)
    ]
    for r in nmnat2_test.itertuples(index=False):
        tasks.append((f"NM_{r.compound_id}", str(r.canonical_smiles), 10, 4, ["EGCG"], True))
    for mid, smi, _ in audit_mols:
        groups: list[str] = []
        if mid in egcg_decoy_set:
            groups.append("EGCG")
        if mid in gen_decoy_set:
            groups.extend(q_keys)
        tasks.append((mid, smi, 10, 4, groups, True))
    for qid, qsmi, _ in gen_queries:
        tasks.append((f"SELF_{qid}", qsmi, 10, 4, [qid], False))

    workers = resolve_workers(-1)
    logger.info(f"Running {len(tasks)} tasks across {workers} workers...")
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=pool_context(),
        initializer=_init_worker,
        initargs=(ref_blocks,),
    ) as pool:
        for done, rec in enumerate(pool.map(_eval_mol_worker, tasks, chunksize=2), 1):
            results[rec["id"]] = rec
            if done % 50 == 0 or done == len(tasks):
                el = time.perf_counter() - t0
                eta = (len(tasks) - done) / max(done / max(el, 1e-6), 1e-6)
                logger.info(f"Progress: {done}/{len(tasks)} | elapsed {el:.1f}s | ETA {eta / 60:.1f} min")

    # 1. Throughput, emitted conformers, timeouts, & steric clashes on 200 prior + 105 NMNAT2
    audit_ids = [mid for mid, _, _ in audit_mols]
    tier_by_id = {mid: t for mid, _, t in audit_mols}
    nm_ids = [f"NM_{cid}" for cid in nmnat2_test["compound_id"]]
    nm_act = nmnat2_test["is_active"].to_numpy(dtype=int)

    # Clean NMNAT2 masks excluding T_ambig (source-conflicted) and never coding untested T2u as negative
    nm_tiers = nmnat2_test["potency_tier"].astype(str).to_numpy()
    nm_clean_mask = nm_tiers != "T_ambig"
    nm_pot_known_mask = nm_clean_mask & (nm_tiers != "T2u_5uM_500nM_untested")
    nm_pot_pos = np.isin(nm_tiers, ["T3_500nM", "T4_50nM"]).astype(int)

    speed_rows: list[dict[str, Any]] = []
    for cohort_name, id_list in (
        ("Prior_200_All", audit_ids),
        ("Prior_75_Flexible", [i for i in audit_ids if tier_by_id[i] == "flexible"]),
        ("NMNAT2_105", nm_ids),
    ):
        for mode in ("def", "best"):
            recs = [results[i][mode] for i in id_list]
            valid_recs = [r for r in recs if r["n_confs"] > 0]
            n_m = len(recs)
            t_gen = float(np.mean([r["t_gen"] for r in recs]))
            n_c = float(np.mean([r["n_confs"] for r in recs]))
            n_to = sum(r["n_to"] for r in recs)
            n_fail = n_m - len(valid_recs)
            sev_all = (
                100.0 * float(np.mean([r["min_all_ratio"] < 0.70 for r in valid_recs]))
                if valid_recs
                else 0.0
            )
            mild_all = (
                100.0 * float(np.mean([r["min_all_ratio"] < 0.78 for r in valid_recs]))
                if valid_recs
                else 0.0
            )
            sev_hvy = (
                100.0 * float(np.mean([r["min_heavy_ratio"] < 0.70 for r in valid_recs]))
                if valid_recs
                else 0.0
            )
            speed_rows.append(
                {
                    "cohort": cohort_name,
                    "cand_mode": f"CF_{mode.capitalize()}_Cand",
                    "n_mols": n_m,
                    "mean_confs": round(n_c, 2),
                    "mean_t_gen_s": round(t_gen, 4),
                    "timeouts": int(n_to),
                    "zero_conf_fails": int(n_fail),
                    "pct_sev_all_lt070": round(sev_all, 2),
                    "pct_mild_all_lt078": round(mild_all, 2),
                    "pct_sev_heavy_lt070": round(sev_hvy, 2),
                }
            )

    # 2. 2x2 EGCG + NMNAT2 matrix
    def _max_idx(vec: list[float], idxs: list[int]) -> float:
        return float(max(vec[i] for i in idxs)) if vec and idxs else float("nan")

    egcg_rows: list[dict[str, Any]] = []
    for ref_lbl in ("CF_Def_Ref", "CF_Best_Ref"):
        r_idxs = ref_maps["EGCG"][ref_lbl]
        for mode in ("def", "best"):
            dec = np.array(
                [_max_idx(results[d][mode]["scores"]["EGCG"], r_idxs) for d in egcg_decoy_ids],
                dtype=float,
            )
            dec = dec[np.isfinite(dec)]
            self_v = _max_idx(results["EGCG_SELF"][mode]["scores"]["EGCG"], r_idxs)
            nm_sc = np.array(
                [_max_idx(results[nid][mode]["scores"]["EGCG"], r_idxs) for nid in nm_ids],
                dtype=float,
            )
            p90 = float(np.percentile(dec, 90))
            pmean = float(np.mean(dec))
            pstd = float(np.std(dec, ddof=1))
            auc_clean, bed_clean, cliffs_clean = _roc_auc_and_cliffs_d(
                nm_sc[nm_clean_mask], nm_act[nm_clean_mask]
            )
            auc_pot_clean, _, _ = _roc_auc_and_cliffs_d(
                nm_sc[nm_pot_known_mask], nm_pot_pos[nm_pot_known_mask]
            )
            egcg_rows.append(
                {
                    "ref": ref_lbl,
                    "cand": f"CF_{mode.capitalize()}_Cand",
                    "prior_mean": round(pmean, 4),
                    "prior_p90": round(p90, 4),
                    "egcg_self": round(self_v, 4),
                    "self_minus_p90": round(self_v - p90, 4),
                    "z_self": round((self_v - pmean) / max(pstd, 1e-9), 2),
                    "nm_auc_clean": round(auc_clean, 4),
                    "nm_auc_pot_clean": round(auc_pot_clean, 4),
                    "nm_bedroc20_clean": round(bed_clean, 4),
                    "nm_cliffs_d": round(cliffs_clean, 4),
                }
            )

    # 3. 2x2 Multi-Query (9 queries x 40 prior decoys)
    mq_per_q: list[dict[str, Any]] = []
    for qid, _, qtier in gen_queries:
        for ref_lbl in ("CF_Def_Ref", "CF_Best_Ref"):
            r_idxs = ref_maps[qid][ref_lbl]
            for mode in ("def", "best"):
                dec = np.array(
                    [_max_idx(results[d][mode]["scores"][qid], r_idxs) for d in gen_decoy_ids],
                    dtype=float,
                )
                dec = dec[np.isfinite(dec)]
                sv = _max_idx(results[f"SELF_{qid}"][mode]["scores"][qid], r_idxs)
                p90 = float(np.percentile(dec, 90))
                pm = float(np.mean(dec))
                ps = float(np.std(dec, ddof=1))
                rank = 1 + int(np.sum(dec > sv))
                mq_per_q.append(
                    {
                        "qid": qid,
                        "tier": qtier,
                        "ref": ref_lbl,
                        "cand": f"CF_{mode.capitalize()}_Cand",
                        "prior_mean": pm,
                        "prior_p90": p90,
                        "self": sv,
                        "self_minus_p90": sv - p90,
                        "z_self": (sv - pm) / max(ps, 1e-9),
                        "rank": rank,
                    }
                )
    df_mq_q = pd.DataFrame(mq_per_q)
    mq_sum: list[dict[str, Any]] = []
    for (ref_lbl, cand_lbl), g in df_mq_q.groupby(["ref", "cand"], sort=False):
        mq_sum.append(
            {
                "ref": ref_lbl,
                "cand": cand_lbl,
                "mean_prior_p90": round(float(g["prior_p90"].mean()), 4),
                "mean_self": round(float(g["self"].mean()), 4),
                "mean_self_minus_p90": round(float(g["self_minus_p90"].mean()), 4),
                "mean_z_self": round(float(g["z_self"].mean()), 2),
                "pct_rank1": round(100.0 * float((g["rank"] == 1).mean()), 1),
                "max_rank": int(g["rank"].max()),
            }
        )

    # Exact end-to-end timing comparison on the 105 NMNAT2 molecules (pure EGCG scoring)
    t_tot_def = float(np.mean([results[i]["def"]["t_gen"] + results[i]["def"]["t_rocs"] for i in nm_ids]))
    t_tot_best = float(np.mean([results[i]["best"]["t_gen"] + results[i]["best"]["t_rocs"] for i in nm_ids]))
    # Paired Wilcoxon on end-to-end NMNAT2 CPU time
    dt_nm = np.array(
        [
            (results[i]["best"]["t_gen"] + results[i]["best"]["t_rocs"])
            - (results[i]["def"]["t_gen"] + results[i]["def"]["t_rocs"])
            for i in nm_ids
        ]
    )
    p_time = float(wilcoxon(dt_nm[np.abs(dt_nm) > 1e-9]).pvalue)

    wall_s = time.perf_counter() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(speed_rows).to_csv(OUT_DIR / "speed_and_clashes.tsv", sep="\t", index=False)
    pd.DataFrame(egcg_rows).to_csv(OUT_DIR / "egcg_nmnat2_2x2.tsv", sep="\t", index=False)
    pd.DataFrame(mq_sum).to_csv(OUT_DIR / "multiquery_2x2.tsv", sep="\t", index=False)
    df_mq_q.to_csv(OUT_DIR / "multiquery_per_q.tsv", sep="\t", index=False)
    atomic_write_text(
        OUT_DIR / "summary.json",
        json.dumps(
            {
                "wall_s": round(wall_s, 2),
                "nmnat2_e2e_def_s": round(t_tot_def, 4),
                "nmnat2_e2e_best_s": round(t_tot_best, 4),
                "nmnat2_e2e_ratio": round(t_tot_best / max(t_tot_def, 1e-9), 3),
                "p_time": p_time,
                "native_vs_greedy_max_rmsd": {k: round(v, 4) for k, v in parities.items()},
                "speed_and_clashes": speed_rows,
                "egcg_2x2": egcg_rows,
                "multiquery_2x2": mq_sum,
            },
            indent=2,
        )
        + "\n",
    )

    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        "# Final 2×2 CONFORGE Candidate-Mode Tie-Breaker (`Default` vs. `Systematic Best`)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **Wall time:** `{wall_s / 60:.2f} min` · **Real C++ property verified:** `s.sampleAngleTolRanges` (`False` vs. `True`).",
        f"- **End-to-end (`gen + rdShapeAlign`) CPU on `105` `NMNAT2` compounds (`{len(u_egcg)}` unique EGCG ref poses):** `CF_Def_Cand = {t_tot_def:.3f} s/mol` vs. `CF_Best_Cand = {t_tot_best:.3f} s/mol` (**ratio `{t_tot_best / max(t_tot_def, 1e-9):.2f}×`**, paired Wilcoxon `p = {p_time:.2e}`).",
        f"- **Native C++ `minRMSD = RMSD_pred` vs. `0.3 Å + greedy RMSD_pred` (`K=4`) max RMSD difference:** EGCG `{parities['EGCG']:.4f} Å`, 9 prior queries median `{np.median([parities[q] for q in q_keys]):.4f} Å` (max `{max(parities[q] for q in q_keys):.4f} Å`).",
        "",
        "## 1. Speed, Emitted Conformers, Timeouts & Steric Clashes",
        "",
        "| Cohort | Candidate Mode | `N` | Mean Confs | `t_gen` (s) | Timeouts | Fails | `All <0.70` (H+Hvy) | `All <0.78` | **`Heavy <0.70`** |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in speed_rows:
        lines.append(
            f"| `{r['cohort']}` | `{r['cand_mode']}` | `{r['n_mols']}` | `{r['mean_confs']:.2f}` | "
            f"`{r['mean_t_gen_s']:.4f}` | `{r['timeouts']}` | `{r['zero_conf_fails']}` | "
            f"`{r['pct_sev_all_lt070']:.1f}%` | `{r['pct_mild_all_lt078']:.1f}%` | **`{r['pct_sev_heavy_lt070']:.1f}%`** |"
        )
    lines.extend(
        [
            "",
            f"## 2. EGCG `2 × 2` Matrix (`{len(egcg_decoy_ids)}` Balanced Stratified Prior Decoys + Clean `NMNAT2` [`T_ambig` & `T2u`-excluded], `K = 4`)",
            "",
            "| Reference | Candidate | `Prior mean` | **`Prior p90`** | `EGCG Self` | **`Self − p90`** | `Z_self` | **`NMNAT2 AUC (clean)`** | **`AUC_pot (clean)`** | `BEDROC(20)` |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in egcg_rows:
        lines.append(
            f"| `{r['ref']}` | `{r['cand']}` | `{r['prior_mean']:.4f}` | **`{r['prior_p90']:.4f}`** | "
            f"`{r['egcg_self']:.4f}` | **`{r['self_minus_p90']:+.4f}`** | `{r['z_self']:.2f}` | "
            f"**`{r['nm_auc_clean']:.4f}`** | **`{r['nm_auc_pot_clean']:.4f}`** | `{r['nm_bedroc20_clean']:.4f}` |"
        )
    lines.extend(
        [
            "",
            f"## 3. Multi-Query `2 × 2` Matrix (`{len(gen_queries)}` Stratified Prior Queries × `{len(gen_decoy_ids)}` Balanced Stratified Prior Decoys, `K = 4`)",
            "",
            "| Reference | Candidate | **`Prior p90`** | **`Mean Self`** | **`Self − p90`** | **`Z_self`** | `Rank-1` (`max`) |",
            "|:---|:---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in mq_sum:
        lines.append(
            f"| `{r['ref']}` | `{r['cand']}` | **`{r['mean_prior_p90']:.4f}`** | **`{r['mean_self']:.4f}`** | "
            f"**`{r['mean_self_minus_p90']:+.4f}`** | **`{r['mean_z_self']:.2f}`** | `{r['pct_rank1']:.0f}%` (`#{r['max_rank']}`) |"
        )
    atomic_write_text(OUT_DIR / "REPORT.md", "\n".join(lines) + "\n")
    logger.info(f"Finished in {wall_s:.1f}s -> {OUT_DIR / 'REPORT.md'}")

    print("\n=== SPEED & CLASHES ===")
    print(pd.DataFrame(speed_rows).to_string(index=False))
    print(f"\nNMNAT2 E2E (gen+ROCS): Def={t_tot_def:.3f}s vs Best={t_tot_best:.3f}s ({t_tot_best/max(t_tot_def,1e-9):.2f}x, p={p_time:.2e})")
    print("\n=== EGCG + NMNAT2 2x2 ===")
    print(pd.DataFrame(egcg_rows).to_string(index=False))
    print("\n=== MULTI-QUERY 2x2 ===")
    print(pd.DataFrame(mq_sum).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
