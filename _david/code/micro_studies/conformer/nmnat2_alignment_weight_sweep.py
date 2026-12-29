"""Post-hoc sweep of 3D pose-alignment color priority (``alignment_shape_weight``) & ``TverskyCombo`` on wet-lab ``NMNAT2``.

Directly tests doc. Wim Dehaen's suggestion ("make the aligner optimize ColorTanimoto because it
is easier to have a color match with good shape match than vice versa") alongside candidate-fit
asymmetric ``TverskyCombo`` on the held-out wet-lab ``NMNAT2`` EGCG-analog dataset
(``_david/data/references/nmnat2_egcg_analogs_curated.tsv``) + 7D ChEMBL/prior property-matched
decoys (``_david/data/cache/references/nmnat2_property_matched_decoys.tsv``), strictly excluding
``T_ambig`` and ``WO_Ex17`` per ``nmnat2-bioactivity`` hygiene rules.

Uses locked ``CONFORGE Systematic Best`` (``CF_Best_Ref (K=4) x CF_Best_Cand (C=15/iso, I<=4)``)
and bit-exact zero-PyTorch ``rdShapeAlign`` (``BaseFeatures.fdef`` H-suppressed + deterministic
SO(3) canonicalization).

Usage::

    python -m _david.code.micro_studies.conformer.nmnat2_alignment_weight_sweep
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolTransforms, rdShapeAlign
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from _david.code.micro_studies.conformer.distpca_platinum500_study import (
    _AXIS_SIGN_FLIPS,
    _HAS_ALIGN_SHAPES_NO_NORM,
    EGCG,
    PROJECT_ROOT,
    _annotate_fdef_heavy,
    _atomic_write_text,
    _canonicalize_conformer_deterministic,
    _embed_etkdg_pool,
    _greedy_rmsd_select,
    _mmff94s_d78_relax_energy,
    _pubchem3d_rmsd_cutoff,
    _stereo_smiles,
)

logger = logging.getLogger(__name__)

ANALOGS_TSV = PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv"
DECOYS_TSV = (
    PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "nmnat2_property_matched_decoys.tsv"
)
OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "nmnat2_alignment_weight_sweep"

OPT_PARAMS: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)
SCORING_RULES: tuple[tuple[str, float, float, float, float], ...] = (
    # (label, shape_w, color_w, alpha_ref, beta_cand)
    ("Tanimoto_1:1", 1.0, 1.0, 1.0, 1.0),
    ("Tanimoto_ColorWt_0.6:1.4", 0.6, 1.4, 1.0, 1.0),
    ("Tversky_0.3_0.7", 1.0, 1.0, 0.3, 0.7),
    ("Tversky_0.2_0.8", 1.0, 1.0, 0.2, 0.8),
)

_W_REFS: list[tuple[Any, float, float]] = []
_W_CG_CAND: Any = None
_W_CBase: Any = None
_W_CChem: Any = None
_W_ConfGen: Any = None


def _tversky_from_tanimoto(
    tanimoto: float, self_a: float, self_b: float, alpha: float, beta: float
) -> float:
    """Exact Gaussian-overlap Tversky index from Tanimoto + self-overlaps (matches ``rocs_rdkit.py``)."""
    if not (math.isfinite(tanimoto) and math.isfinite(self_a) and math.isfinite(self_b)):
        return 0.0
    o_ab = tanimoto * (self_a + self_b) / (1.0 + tanimoto) if tanimoto > 0.0 else 0.0
    den = o_ab + alpha * (self_a - o_ab) + beta * (self_b - o_ab)
    if not math.isfinite(den) or den <= 1e-12:
        return 0.0
    val = o_ab / den
    return max(0.0, min(1.0, val)) if math.isfinite(val) else 0.0


def _combo(st: float, ct: float, sw: float, cw: float) -> float:
    """Weighted combo score bounded on ``[0, 2]``."""
    if sw == 1.0 and cw == 1.0:
        return st + ct
    return 2.0 * (sw * st + cw * ct) / (sw + cw)


def _roc_auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Tie-aware exact Mann-Whitney ROC-AUC."""
    p = np.asarray([x for x in pos if math.isfinite(x)], dtype=float)
    n = np.asarray([x for x in neg if math.isfinite(x)], dtype=float)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    diff = p[:, None] - n[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(p) * len(n)))


def _build_cf_egcg_refs() -> list[str]:
    """Build deterministic ``CONFORGE Systematic Best`` ``K = 4`` EGCG reference mol blocks."""
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    mol_2d = Chem.MolFromSmiles(EGCG)
    assert mol_2d is not None
    expected = Chem.MolToSmiles(mol_2d, isomericSmiles=True)
    rmsd_pred = _pubchem3d_rmsd_cutoff(mol_2d)

    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = True
    s.minRMSD = 0.3
    s.energyWindow = 15.0
    s.maxNumOutputConformers = 200
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = 20_000

    cmol = CChem.BasicMolecule()
    CChem.parseSMILES(expected, cmol)
    ConfGen.prepareForConformerGeneration(cmol)
    cg.generate(cmol)
    cg.setConformers(cmol)
    oss = CBase.StringIOStream()
    writer = CChem.SDFMolecularGraphWriter(oss)
    CChem.setMultiConfExportParameter(writer, True)
    CChem.setCoordinatesDimensionParameter(writer, 3)
    writer.write(cmol)
    writer.close()
    suppl = Chem.SDMolSupplier()
    suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
    mols = [m for m in suppl if m is not None and _stereo_smiles(m) == expected]
    idx = _greedy_rmsd_select(mols, 1.0 * rmsd_pred, 4)
    return [Chem.MolToMolBlock(mols[i]) for i in idx]


def _init_sweep_worker(ref_blocks: list[str]) -> None:
    """Initialize per-worker ``CONFORGE`` candidate generator and pre-prepared EGCG ``ShapeInput``s."""
    global _W_REFS, _W_CG_CAND, _W_CBase, _W_CChem, _W_ConfGen
    RDLogger.DisableLog("rdApp.*")
    import CDPL.Base as CBase
    import CDPL.Chem as CChem
    import CDPL.ConfGen as ConfGen

    _W_CBase, _W_CChem, _W_ConfGen = CBase, CChem, ConfGen
    cg = ConfGen.ConformerGenerator()
    s = cg.settings
    s.sampleAngleTolRanges = True
    s.minRMSD = 0.5
    s.energyWindow = 15.0
    s.maxNumOutputConformers = 15
    s.forceFieldTypeSystematic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.forceFieldTypeStochastic = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.fragmentBuildSettings.forceFieldType = ConfGen.ForceFieldType.MMFF94S_RTOR_NO_ESTAT
    s.strictForceFieldParam = False
    s.fragmentBuildSettings.strictForceFieldParam = False
    s.timeout = 15_000
    _W_CG_CAND = cg

    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False
    _W_REFS = []
    for mb in ref_blocks:
        rm = Chem.MolFromMolBlock(mb, removeHs=False)
        _annotate_fdef_heavy(rm)
        _canonicalize_conformer_deterministic(rm, 0)
        si = rdShapeAlign.PrepareConformer(rm, 0, opts)
        _W_REFS.append((si, float(si.sov), float(si.sof)))


def _gen_cand_confs(smi: str, max_isomers: int = 4) -> list[Chem.Mol]:
    """Generate ``CONFORGE Systematic Best`` conformers across up to ``max_isomers`` stereoisomers."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    opts = StereoEnumerationOptions(
        tryEmbedding=False, unique=True, onlyUnassigned=True, maxIsomers=max_isomers
    )
    isos = list(EnumerateStereoisomers(mol, options=opts))[:max_isomers]
    out: list[Chem.Mol] = []
    for iso in isos:
        iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
        cmol = _W_CChem.BasicMolecule()
        if not _W_CChem.parseSMILES(iso_smi, cmol):
            continue
        _W_ConfGen.prepareForConformerGeneration(cmol)
        _W_CG_CAND.generate(cmol)
        if int(_W_CG_CAND.getNumConformers()) <= 0:
            continue
        _W_CG_CAND.setConformers(cmol)
        oss = _W_CBase.StringIOStream()
        writer = _W_CChem.SDFMolecularGraphWriter(oss)
        _W_CChem.setMultiConfExportParameter(writer, True)
        _W_CChem.setCoordinatesDimensionParameter(writer, 3)
        writer.write(cmol)
        writer.close()
        suppl = Chem.SDMolSupplier()
        suppl.SetData(oss.getvalue(), removeHs=False, sanitize=True)
        for rd_m in suppl:
            if rd_m is not None:
                out.append(rd_m)
    return out


def _score_one_mol(args: tuple[str, str]) -> dict[str, Any]:
    """Generate ``CONFORGE`` poses once and sweep all ``OPT_PARAMS`` x ``SCORING_RULES``."""
    cid, smi = args
    confs = _gen_cand_confs(smi, max_isomers=4)
    row: dict[str, Any] = {"id": cid, "smiles": smi, "n_confs": len(confs)}
    if not confs:
        return row

    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False

    # Pre-canonicalize and pre-flip every candidate conformer once + extract self-overlaps
    prepared_cands: list[tuple[list[Chem.Mol], float, float]] = []
    for c in confs:
        work = Chem.Mol(c)
        _annotate_fdef_heavy(work)
        _canonicalize_conformer_deterministic(work, 0)
        si0 = rdShapeAlign.PrepareConformer(work, 0, opts)
        sov_q, sof_q = float(si0.sov), float(si0.sof)
        flips: list[Chem.Mol] = []
        for sx, sy, sz in _AXIS_SIGN_FLIPS:
            cp = Chem.Mol(work)
            if sx < 0.0 or sy < 0.0 or sz < 0.0:
                rdMolTransforms.TransformConformer(cp.GetConformer(0), np.diag([sx, sy, sz, 1.0]))
            flips.append(cp)
        prepared_cands.append((flips, sov_q, sof_q))

    for op in OPT_PARAMS:
        op_key = f"op{int(round(op * 100)):03d}"
        best_rule: dict[str, tuple[float, float, float]] = {
            rname: (0.0, 0.0, 0.0) for rname, *_ in SCORING_RULES
        }
        for flips, sov_q, sof_q in prepared_cands:
            for ref_si, sov_r, sof_r in _W_REFS:
                for fm in flips:
                    try:
                        p_si = rdShapeAlign.PrepareConformer(fm, 0, opts)
                        st_r, ct_r, _ = rdShapeAlign.AlignShapes(ref_si, p_si, opt_param=float(op))
                        st, ct = float(st_r), float(ct_r)
                    except Exception:
                        continue
                    for rname, sw, cw, alpha, beta in SCORING_RULES:
                        if alpha == 1.0 and beta == 1.0:
                            s_val, c_val = st, ct
                        else:
                            s_val = _tversky_from_tanimoto(st, sov_r, sov_q, alpha, beta)
                            c_val = _tversky_from_tanimoto(ct, sof_r, sof_q, alpha, beta)
                        tot = _combo(s_val, c_val, sw, cw)
                        if tot > best_rule[rname][0]:
                            best_rule[rname] = (tot, s_val, c_val)
        for rname, (tot, sv, cv) in best_rule.items():
            row[f"{op_key}_{rname}_combo"] = round(tot, 4)
            row[f"{op_key}_{rname}_shape"] = round(sv, 4)
            row[f"{op_key}_{rname}_color"] = round(cv, 4)
    return row


def _egcg_cross_engine_opt_param_check(ref_blocks: list[str]) -> list[dict[str, Any]]:
    """Test doc. Wim's ``opt_param`` dial directly on EGCG cross-engine self-recovery.

    Measures ``CF_Best (MMFF94S_RTOR_NO_ESTAT) K=4 ref`` and ``MMFF94s(D=78.4) K=4 ref``
    scored against ``C=40`` unminimized ``ETKDGv3`` EGCG candidate conformers across
    ``alignment_shape_weight in OPT_PARAMS``.
    """
    mol_2d = Chem.MolFromSmiles(EGCG)
    assert mol_2d is not None
    expected = Chem.MolToSmiles(mol_2d, isomericSmiles=True)
    etk_cands, _ = _embed_etkdg_pool(
        mol_2d, expected, version=3, m_pool=40, timeout_s=120, num_threads=max(1, os.cpu_count() or 1)
    )
    opts = rdShapeAlign.ShapeInputOptions()
    opts.useColors = True
    if _HAS_ALIGN_SHAPES_NO_NORM:
        opts.normalize = False

    cf_ref_mols = [Chem.MolFromMolBlock(mb, removeHs=False) for mb in ref_blocks]
    # Also build MMFF94s(D=78.4) relaxed versions of the K=4 EGCG refs
    from rdkit.Chem import AllChem

    mmff_ref_mols: list[Chem.Mol] = []
    for rm in cf_ref_mols:
        cp = Chem.Mol(rm)
        props = AllChem.MMFFGetMoleculeProperties(cp, mmffVariant="MMFF94s")
        if props is not None:
            props.SetMMFFDielectricConstant(78.4)
            props.SetMMFFDielectricModel(1)
            ff = AllChem.MMFFGetMoleculeForceField(cp, props, confId=0)
            if ff is not None:
                ff.Minimize(maxIts=500)
        mmff_ref_mols.append(cp)

    def _prep_refs(mols: Sequence[Chem.Mol]) -> list[Any]:
        out_r = []
        for m in mols:
            w = Chem.Mol(m)
            _annotate_fdef_heavy(w)
            _canonicalize_conformer_deterministic(w, 0)
            out_r.append(rdShapeAlign.PrepareConformer(w, 0, opts))
        return out_r

    cf_sis = _prep_refs(cf_ref_mols)
    mmff_sis = _prep_refs(mmff_ref_mols)
    _ = _mmff94s_d78_relax_energy  # keep symbol check clean

    prep_cands: list[list[Chem.Mol]] = []
    for c in etk_cands:
        w = Chem.Mol(c)
        _annotate_fdef_heavy(w)
        _canonicalize_conformer_deterministic(w, 0)
        flips = []
        for sx, sy, sz in _AXIS_SIGN_FLIPS:
            cp = Chem.Mol(w)
            if sx < 0.0 or sy < 0.0 or sz < 0.0:
                rdMolTransforms.TransformConformer(cp.GetConformer(0), np.diag([sx, sy, sz, 1.0]))
            flips.append(cp)
        prep_cands.append(flips)

    def _best_for(ref_sis: Sequence[Any], op: float) -> tuple[float, float, float]:
        best = (0.0, 0.0, 0.0)
        for flips in prep_cands:
            for rsi in ref_sis:
                for fm in flips:
                    p_si = rdShapeAlign.PrepareConformer(fm, 0, opts)
                    st_r, ct_r, _ = rdShapeAlign.AlignShapes(rsi, p_si, opt_param=float(op))
                    st, ct = float(st_r), float(ct_r)
                    if st + ct > best[0]:
                        best = (st + ct, st, ct)
        return best

    rows_out: list[dict[str, Any]] = []
    for op in OPT_PARAMS:
        cf_c, cf_s, cf_k = _best_for(cf_sis, op)
        mm_c, mm_s, mm_k = _best_for(mmff_sis, op)
        rows_out.append(
            {
                "opt_param": op,
                "cf_ref_vs_etkdg40_combo": round(cf_c, 3),
                "cf_ref_vs_etkdg40_shape": round(cf_s, 3),
                "cf_ref_vs_etkdg40_color": round(cf_k, 3),
                "mmff_ref_vs_etkdg40_combo": round(mm_c, 3),
                "mmff_ref_vs_etkdg40_shape": round(mm_s, 3),
                "mmff_ref_vs_etkdg40_color": round(mm_k, 3),
            }
        )
    return rows_out


def run_sweep(n_decoys: int = 150, n_jobs: int = 3) -> None:
    """Run the ``NMNAT2`` ``alignment_shape_weight`` + ``TverskyCombo`` sweep and write ``REPORT.md``."""
    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    analogs = pd.read_csv(ANALOGS_TSV, sep="\t")
    analogs = analogs[(analogs["is_tested"] == 1) & (analogs["is_egcg"] == 0)].copy()

    decoys_all = pd.read_csv(DECOYS_TSV, sep="\t")
    rng = np.random.default_rng(42)
    pick_d = sorted(int(i) for i in rng.choice(len(decoys_all), size=min(n_decoys, len(decoys_all)), replace=False))
    decoys = decoys_all.iloc[pick_d].copy()

    tasks: list[tuple[str, str]] = [
        (str(r["compound_id"]), str(r["canonical_smiles"])) for _, r in analogs.iterrows()
    ] + [(str(r["decoy_id"]), str(r["canonical_smiles"])) for _, r in decoys.iterrows()]

    ref_blocks = _build_cf_egcg_refs()
    logger.info("Running EGCG cross-engine opt_param check (MMFF94s / CONFORGE ref vs raw ETKDGv3 C=40)...")
    cross_rows = _egcg_cross_engine_opt_param_check(ref_blocks)
    logger.info(
        f"Running NMNAT2 alignment_shape_weight sweep on {len(analogs)} tested analogs + "
        f"{len(decoys)} 7D matched decoys across {len(OPT_PARAMS)} opt_params x {len(SCORING_RULES)} "
        f"rules using {n_jobs} forkserver workers..."
    )
    mp_ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(
        max_workers=n_jobs,
        mp_context=mp_ctx,
        initializer=_init_sweep_worker,
        initargs=(ref_blocks,),
    ) as pool:
        rows = list(pool.map(_score_one_mol, tasks, chunksize=4))

    score_df = pd.DataFrame(rows).set_index("id")
    a_df = analogs.set_index("compound_id").join(score_df, how="left")
    d_df = decoys.set_index("decoy_id").join(score_df, how="left")

    # Clean cohort definitions strictly matching nmnat2-bioactivity SKILL.md
    not_ambig = a_df["potency_tier"] != "T_ambig"
    not_epimer = a_df.index != "WO_Ex17"
    clean_mask = not_ambig & not_epimer
    potent = a_df[clean_mask & a_df["potency_tier"].isin(["T4_50nM", "T3_500nM"])]
    all_act = a_df[clean_mask & (a_df["is_active"] == 1)]
    inact = a_df[clean_mask & (a_df["potency_tier"] == "T0_inactive")]
    thq_potent = potent[potent["scaffold_family"].astype(str).str.contains("THQ|quinox", case=False, na=False)]

    summary_rows: list[dict[str, Any]] = []
    for rname, *_ in SCORING_RULES:
        for op in OPT_PARAMS:
            op_key = f"op{int(round(op * 100)):03d}"
            ccol = f"{op_key}_{rname}_combo"
            scol = f"{op_key}_{rname}_shape"
            kcol = f"{op_key}_{rname}_color"
            p_vals = potent[ccol].dropna()
            aa_vals = all_act[ccol].dropna()
            in_vals = inact[ccol].dropna()
            d_vals = d_df[ccol].dropna()
            thq_c = thq_potent[ccol].dropna()
            thq_s = thq_potent[scol].dropna()
            thq_k = thq_potent[kcol].dropna()
            dec_p90 = float(d_vals.quantile(0.90)) if len(d_vals) else float("nan")
            summary_rows.append(
                {
                    "rule": rname,
                    "alignment_shape_weight": op,
                    "auc_potent_vs_inact": round(_roc_auc(p_vals, in_vals), 4),
                    "auc_all_act_vs_inact": round(_roc_auc(aa_vals, in_vals), 4),
                    "auc_potent_vs_decoys": round(_roc_auc(p_vals, d_vals), 4),
                    "thq_med_combo": round(float(thq_c.median()), 3),
                    "thq_med_shape": round(float(thq_s.median()), 3),
                    "thq_med_color": round(float(thq_k.median()), 3),
                    "inact_med_combo": round(float(in_vals.median()), 3),
                    "decoy_p90": round(dec_p90, 3),
                    "potent_minus_decoy_p90": round(float(p_vals.median()) - dec_p90, 3),
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(OUT_DIR / "summary.tsv", sum_df.to_csv(sep="\t", index=False))
    _atomic_write_text(OUT_DIR / "analogs_scores.tsv", a_df.reset_index().to_csv(sep="\t", index=False))
    _atomic_write_text(OUT_DIR / "decoys_scores.tsv", d_df.reset_index().to_csv(sep="\t", index=False))

    wall_s = time.perf_counter() - t0
    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        "# Wet-Lab `NMNAT2` & EGCG Cross-Engine Color-Priority Alignment (`alignment_shape_weight`) & `TverskyCombo` Sweep",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` · **Wall time:** `{wall_s:.1f} s` · **Engine:** `CONFORGE Systematic Best` (`CF_Best_Ref K=4 x CF_Best_Cand C=15/iso, I<=4`, `color_ff=fdef`).",
        f"- **Clean Wet-Lab Cohorts (`T_ambig` & `WO_Ex17` excluded):** `{len(potent)}` clean potent (`<= 500 nM`, incl. `{len(thq_potent)}` THQ leads), `{len(all_act)}` clean all-actives, `{len(inact)}` clean experimental inactives (`T0_inactive`), and `{len(d_df)}` 7D property-matched ChEMBL+prior decoys.",
        "- **Parameter meaning:** `alignment_shape_weight` (`opt_param` in `rdShapeAlign`) = `0.0` optimizes pure pharmacophoric color alignment; `0.5` = current 50:50 default; `1.0` = pure shape alignment.",
        "",
        "## 1. Direct Test of Doc. Wim's Dial: EGCG Cross-Engine Self-Recovery (Minimized `K = 4` Ref vs. Raw `ETKDGv3` `C = 40`)",
        "",
        "| `opt_param` (Shape Wt) | **`MMFF94s(D=78.4)` Ref vs Raw `ETKDGv3`** (`ComboT`: `Shape / Color`) | **`CONFORGE` Ref vs Raw `ETKDGv3`** (`ComboT`: `Shape / Color`) |",
        "|---:|:---|:---|",
    ]
    for cr in cross_rows:
        lines.append(
            f"| `{cr['opt_param']:.2f}` | **`{cr['mmff_ref_vs_etkdg40_combo']:.3f}`** (`{cr['mmff_ref_vs_etkdg40_shape']:.3f} / {cr['mmff_ref_vs_etkdg40_color']:.3f}`) | "
            f"**`{cr['cf_ref_vs_etkdg40_combo']:.3f}`** (`{cr['cf_ref_vs_etkdg40_shape']:.3f} / {cr['cf_ref_vs_etkdg40_color']:.3f}`) |"
        )
    lines.extend(
        [
            "",
            "## 2. Wet-Lab `NMNAT2` Sweep: `alignment_shape_weight` × `TanimotoCombo` / `TverskyCombo`",
            "",
            "| Scoring Rule | `opt_param` (Shape Wt) | **`B2` Potent vs Inact AUC ↑** | `B1` All Act vs Inact AUC | **`A2` Potent vs Decoys AUC ↑** | THQ Med Combo | THQ Shape / Color | Decoy `p90` | `Potent − Decoy p90` |",
            "|:---|---:|---:|---:|---:|---:|:---|---:|---:|",
        ]
    )
    for _, r in sum_df.iterrows():
        lines.append(
            f"| `{r['rule']}` | `{r['alignment_shape_weight']:.2f}` | **`{r['auc_potent_vs_inact']:.4f}`** | "
            f"`{r['auc_all_act_vs_inact']:.4f}` | **`{r['auc_potent_vs_decoys']:.4f}`** | "
            f"`{r['thq_med_combo']:.3f}` | `{r['thq_med_shape']:.3f} / {r['thq_med_color']:.3f}` | "
            f"`{r['decoy_p90']:.3f}` | `{r['potent_minus_decoy_p90']:+.3f}` |"
        )
    lines.append("")
    _atomic_write_text(OUT_DIR / "REPORT.md", "\n".join(lines))
    _atomic_write_text(
        OUT_DIR / "summary.json",
        json.dumps({"egcg_cross_engine": cross_rows, "nmnat2_sweep": summary_rows}, indent=2) + "\n",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_sweep()
