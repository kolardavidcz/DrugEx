"""Empirical filter calibration & dual-mode #Circles audit for NMNAT2 scaffold hopping.

Produces hard empirical evidence under ``_david/studies/filter_audit/`` answering:
1. ``consec_rotb <= 3`` vs ``== 4`` vs ``>= 5``: prevalence, ROCS/Shape/Color/QED/SA
   distributions, Mann-Whitney U + Cliff's delta, and top molecules rejected *only* by
   ``consec_rotb > 3``.
2. Industry MedChem alert catalogs (RDKit PAINS_A/B/C, BRENK, Glaxo, Dundee, BMS,
   SureChEMBL, NIH, Inpharmatica, LINT, ZINC + ``medchem`` CommonAlerts, Novartis NIBR,
   Eli Lilly Demerits 2.1.0 + UNM Badapple 2.0 empirical bioassay promiscuity pScores)
   benchmarked on the 40 wet-lab NMNAT2 actives, EGCG, Prior, Flagship, noQED, and WS.
3. Dual-mode ``#Circles`` comparison: Mode A (unfiltered ``Desired`` -> ``#Circles``) vs
   Mode B1 (filter-first -> ``#Circles``) vs Mode B2 (``#Circles``-first with full cluster
   retention + post-cluster member promotion).

    python -m _david.code.micro_studies.filter_proof_audit
"""

from __future__ import annotations

import glob
import math
from collections import Counter
from pathlib import Path
from typing import Any

import datamol as dm
import matplotlib
import numpy as np
import pandas as pd
import requests
from medchem.structural import CommonAlertsFilters, NIBRFilters
from medchem.structural.lilly_demerits import LillyDemeritsFilters
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, FilterCatalog, rdMolDescriptors
from scipy.stats import mannwhitneyu

from _david.code.analysis._helpers import frame_rocs_scale, morgan_fp
from _david.code.analysis.metrics import (
    max_consecutive_rotatable_bonds,
    sphere_exclusion_clusters,
)
from _david.code.rl.config import EGCG, PROJECT_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RDLogger.DisableLog("rdApp.*")

STUDY_DIR = PROJECT_ROOT / "_david" / "studies" / "filter_audit"
TABLES_DIR = STUDY_DIR / "tables"
FIGS_DIR = STUDY_DIR / "figures"
BADAPPLE_URL = (
    "https://chiltepin.health.unm.edu/badapple2/api/v1/"
    "compound_search/get_associated_scaffolds_ordered"
)


def _locate_arm(run_id: str, filename: str) -> Path:
    hits = glob.glob(str(PROJECT_ROOT / "_david" / "output" / "**" / run_id / filename), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {run_id}/{filename}")
    return Path(hits[0])


def _rdkit_catalogs() -> dict[str, FilterCatalog.FilterCatalog]:
    enums = FilterCatalog.FilterCatalogParams.FilterCatalogs
    specs = {
        "PAINS_A": enums.PAINS_A,
        "PAINS_B": enums.PAINS_B,
        "PAINS_C": enums.PAINS_C,
        "BRENK": enums.BRENK,
        "Glaxo": enums.CHEMBL_Glaxo,
        "Dundee": enums.CHEMBL_Dundee,
        "BMS": enums.CHEMBL_BMS,
        "SureChEMBL": enums.CHEMBL_SureChEMBL,
        "NIH": enums.NIH,
        "Inpharmatica": enums.CHEMBL_Inpharmatica,
        "LINT": enums.CHEMBL_LINT,
        "ZINC": enums.ZINC,
    }
    out: dict[str, FilterCatalog.FilterCatalog] = {}
    for name, enum in specs.items():
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(enum)
        out[name] = FilterCatalog.FilterCatalog(params)
    return out


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return math.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def _load_unique_arm(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    rocs_col = next((c for c in df.columns if "TanimotoCombo" in c or c == "ROCS"), None)
    scale = frame_rocs_scale(df, rocs_col, {}) if rocs_col else 1.0
    valid = df[pd.to_numeric(df["Valid"], errors="coerce").fillna(0) == 1].copy()
    valid["Canonical"] = valid["Canonical"].fillna("").astype(str)
    valid = valid[valid["Canonical"] != ""]
    valid["_rocs"] = pd.to_numeric(valid[rocs_col], errors="coerce") * scale if rocs_col else math.nan
    valid["_shape"] = pd.to_numeric(valid.get("ShapeTanimoto", np.nan), errors="coerce")
    valid["_color"] = pd.to_numeric(valid.get("ColorTanimoto", np.nan), errors="coerce")
    valid["_qed"] = pd.to_numeric(valid.get("QED", np.nan), errors="coerce")
    sa_col = "SA_raw" if "SA_raw" in valid.columns else "Raw_SA"
    valid["_sa"] = pd.to_numeric(valid.get(sa_col, np.nan), errors="coerce")
    valid["_des"] = pd.to_numeric(valid.get("Desired", 0), errors="coerce").fillna(0).astype(int)
    u = (
        valid.groupby("Canonical", sort=False)
        .agg(
            rocs=("_rocs", "max"),
            shape=("_shape", "max"),
            color=("_color", "max"),
            qed=("_qed", "first"),
            sa=("_sa", "first"),
            desired=("_des", "max"),
        )
        .reset_index()
        .sort_values(by=["rocs", "desired", "Canonical"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    mols = [Chem.MolFromSmiles(s) for s in u["Canonical"]]
    u["qed"] = [
        float(q) if (q is not None and math.isfinite(float(q))) else (float(QED.qed(m)) if m else math.nan)
        for q, m in zip(u["qed"], mols, strict=True)
    ]
    u["consec_rotb"] = [max_consecutive_rotatable_bonds(m) if m else 0 for m in mols]
    u["total_rotb"] = [rdMolDescriptors.CalcNumRotatableBonds(m) if m else 0 for m in mols]
    u["hac"] = [m.GetNumHeavyAtoms() if m else 0 for m in mols]
    return u


def _annotate_filters(
    smiles_list: list[str],
    cats: dict[str, FilterCatalog.FilterCatalog],
    *,
    run_medchem: bool = True,
) -> pd.DataFrame:
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    rows: dict[str, list[Any]] = {"Canonical": list(smiles_list)}
    for cname, cat in cats.items():
        rows[cname] = [int(cat.HasMatch(m)) if m is not None else 0 for m in mols]
    rows["PAINS_AB"] = [int(a or b) for a, b in zip(rows["PAINS_A"], rows["PAINS_B"], strict=True)]

    if run_medchem and smiles_list:
        dm_mols = [dm.to_mol(s) for s in smiles_list]
        ca = CommonAlertsFilters()(dm_mols, n_jobs=4, scheduler="threads")
        nibr = NIBRFilters()(dm_mols, n_jobs=4, scheduler="threads")
        lilly = LillyDemeritsFilters()(dm_mols, n_jobs=4, scheduler="threads")
        rows["MC_CommonAlerts_fail"] = (~ca["pass_filter"].fillna(False)).astype(int).tolist()
        rows["MC_NIBR_fail"] = (~nibr["pass_filter"].fillna(False)).astype(int).tolist()
        rows["MC_NIBR_severity"] = pd.to_numeric(nibr["severity"], errors="coerce").fillna(0).astype(int).tolist()
        rows["Lilly_fail"] = (~lilly["pass_filter"].fillna(False)).astype(int).tolist()
        rows["Lilly_demerits"] = pd.to_numeric(lilly["demerit_score"], errors="coerce").fillna(0.0).tolist()
        rows["Lilly_status"] = lilly["status"].fillna("unknown").astype(str).tolist()
        rows["Lilly_reasons"] = lilly["reasons"].fillna("").astype(str).tolist()
        rows["NIBR_reasons"] = nibr["reasons"].fillna("").astype(str).tolist()
    return pd.DataFrame(rows)


def _query_badapple(items: list[tuple[str, str, str]], batch_size: int = 40) -> pd.DataFrame:
    """Query Badapple 2.0 (``database='badapple2'``) for ``(group, name, smiles)`` rows."""
    out_rows: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        payload = {
            "SMILES": [smi for _, _, smi in chunk],
            "Names": [name for _, name, _ in chunk],
            "max_rings": 6,
            "database": "badapple2",
        }
        try:
            resp = requests.post(BADAPPLE_URL, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as err:
            for grp, name, smi in chunk:
                out_rows.append(
                    {
                        "group": grp,
                        "name": name,
                        "Canonical": smi,
                        "max_pscore": math.nan,
                        "in_db_scafs": 0,
                        "n_scafs": 0,
                        "in_drug_any": False,
                        "top_scaf_smi": "",
                        "api_status": f"error:{type(err).__name__}",
                    }
                )
            continue
        for (grp, name, smi), item in zip(chunk, data, strict=True):
            scafs = item.get("scaffolds") or []
            pscores = [float(s["pscore"]) for s in scafs if s.get("pscore") is not None]
            in_db = sum(1 for s in scafs if s.get("in_db"))
            in_drug = any(bool(s.get("in_drug")) for s in scafs)
            top_scaf = ""
            if pscores:
                best_s = max((s for s in scafs if s.get("pscore") is not None), key=lambda s: float(s["pscore"]))
                top_scaf = str(best_s.get("scafsmi") or "")
            out_rows.append(
                {
                    "group": grp,
                    "name": name,
                    "Canonical": smi,
                    "max_pscore": round(max(pscores), 1) if pscores else math.nan,
                    "in_db_scafs": in_db,
                    "n_scafs": len(scafs),
                    "in_drug_any": in_drug,
                    "top_scaf_smi": top_scaf,
                    "api_status": "ok",
                }
            )
    return pd.DataFrame(out_rows)


def _dual_mode_eval(
    des_df: pd.DataFrame,
    pass_mask: np.ndarray,
    cluster_sim: float = 0.40,
) -> dict[str, int]:
    """Compare Mode A (unfiltered #Circles), Mode B1 (filter-first), and Mode B2 (cluster-first + rescue)."""
    fps = [morgan_fp(Chem.MolFromSmiles(s)) for s in des_df["Canonical"]]
    # Mode A: unfiltered #Circles
    c_idx = sphere_exclusion_clusters(fps, sim_threshold=cluster_sim)
    c_fps = [fps[i] for i in c_idx]
    members_by_cluster: dict[int, list[int]] = {k: [] for k in range(len(c_idx))}
    c_set = {idx: k for k, idx in enumerate(c_idx)}
    for i, fp in enumerate(fps):
        if i in c_set:
            members_by_cluster[c_set[i]].append(i)
        elif fp is not None and c_fps:
            sims = DataStructs.BulkTanimotoSimilarity(fp, c_fps)
            members_by_cluster[int(np.argmax(sims))].append(i)

    centroid_clean = 0
    member_promoted = 0
    all_flagged = 0
    for k, m_indices in members_by_cluster.items():
        cent_i = c_idx[k]
        if pass_mask[cent_i]:
            centroid_clean += 1
        elif any(pass_mask[j] for j in m_indices):
            member_promoted += 1
        else:
            all_flagged += 1

    # Mode B1: filter-first -> #Circles
    clean_fps = [fps[i] for i in range(len(fps)) if pass_mask[i]]
    b1_circles = len(sphere_exclusion_clusters(clean_fps, sim_threshold=cluster_sim))
    return {
        "desired_unique": len(des_df),
        "passing_unique": int(pass_mask.sum()),
        "modeA_circles": len(c_idx),
        "modeB1_filter_first_circles": b1_circles,
        "modeB2_centroid_clean": centroid_clean,
        "modeB2_member_promoted": member_promoted,
        "modeB2_total_surviving": centroid_clean + member_promoted,
        "modeB2_all_flagged": all_flagged,
    }


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    cats = _rdkit_catalogs()

    # Load wet-lab NMNAT2 actives
    ref_df = pd.read_csv(
        PROJECT_ROOT / "_david" / "data" / "references" / "nmnat2_egcg_analogs_curated.tsv", sep="\t"
    )
    act_df = ref_df[(ref_df["is_active"] == True) & (ref_df["is_egcg"] == False)].copy()  # noqa: E712

    arms_meta = [
        ("Prior_fdef", _locate_arm("20261111_0443_p_m1e10r4c20q1", "prior.tsv")),
        ("Flagship_PRCD_QED", _locate_arm("20261111_0443_p_m1e10r4c20q1", "final_desired_ratio_at_stop.tsv")),
        ("PRCD_fdef_noQED", _locate_arm("20261111_0443_p_m1e10r4c20q0", "final_desired_ratio_at_stop.tsv")),
        ("WS_fdef_QED", _locate_arm("20261111_0521_w_e05q1", "final_desired_ratio_at_stop.tsv")),
    ]
    arm_dfs: dict[str, pd.DataFrame] = {name: _load_unique_arm(p) for name, p in arms_meta}

    # ------------------------------------------------------------------
    # 1. consec_rotb hard-proof audit (<=3 vs ==4 vs ==5 vs >=6)
    # ------------------------------------------------------------------
    rotb_rows: list[dict[str, Any]] = []
    only_floppy_rows: list[dict[str, Any]] = []

    def _bin_label(v: int) -> str:
        if v <= 3:
            return "<=3"
        if v == 4:
            return "==4"
        if v == 5:
            return "==5"
        return ">=6"

    # Wet-lab NMNAT2 actives row
    rotb_rows.append(
        {
            "arm": "NMNAT2_Actives_n40",
            "subset": "wet_lab_active",
            "bin": "<=3",
            "n_mols": int((act_df["max_consec_rotb"] <= 3).sum()),
            "pct_of_subset": round(100.0 * (act_df["max_consec_rotb"] <= 3).mean(), 2),
            "rocs_med": math.nan,
            "rocs_p90": math.nan,
            "rocs_max": math.nan,
            "shape_med": math.nan,
            "color_med": math.nan,
            "qed_med": round(float(act_df["qed"].median()), 3),
            "sa_med": round(float(act_df["sa_raw"].median()), 2),
            "hac_med": round(float(act_df["heavy_atoms"].median()), 1),
            "tot_rotb_med": round(float(act_df["rot_bonds"].median()), 1),
            "mwu_p_vs_le3": math.nan,
            "cliffs_d_vs_le3": math.nan,
        }
    )

    arm_desired_filters: dict[str, pd.DataFrame] = {}
    for arm_name, u in arm_dfs.items():
        u = u.copy()
        u["rotb_bin"] = [_bin_label(v) for v in u["consec_rotb"]]
        for subset_name, sub in [("ALL_unique", u), ("DESIRED_unique", u[u["desired"] == 1])]:
            base_rocs = sub.loc[sub["consec_rotb"] <= 3, "rocs"].dropna().to_numpy()
            for bl in ("<=3", ">3_all", "==4", "==5", ">=6"):
                part = sub[sub["consec_rotb"] > 3] if bl == ">3_all" else sub[sub["rotb_bin"] == bl]
                r_arr = part["rocs"].dropna().to_numpy()
                if bl != "<=3" and len(r_arr) >= 5 and len(base_rocs) >= 5:
                    p_val = float(mannwhitneyu(r_arr, base_rocs, alternative="two-sided").pvalue)
                    cd = _cliffs_delta(r_arr, base_rocs)
                else:
                    p_val, cd = math.nan, math.nan
                rotb_rows.append(
                    {
                        "arm": arm_name,
                        "subset": subset_name,
                        "bin": bl,
                        "n_mols": len(part),
                        "pct_of_subset": round(100.0 * len(part) / max(len(sub), 1), 2),
                        "rocs_med": round(float(np.median(r_arr)), 4) if len(r_arr) else math.nan,
                        "rocs_p90": round(float(np.percentile(r_arr, 90)), 4) if len(r_arr) else math.nan,
                        "rocs_max": round(float(np.max(r_arr)), 4) if len(r_arr) else math.nan,
                        "shape_med": round(float(part["shape"].median()), 4) if len(part) else math.nan,
                        "color_med": round(float(part["color"].median()), 4) if len(part) else math.nan,
                        "qed_med": round(float(part["qed"].median()), 3) if len(part) else math.nan,
                        "sa_med": round(float(part["sa"].median()), 2) if len(part) else math.nan,
                        "hac_med": round(float(part["hac"].median()), 1) if len(part) else math.nan,
                        "tot_rotb_med": round(float(part["total_rotb"].median()), 1) if len(part) else math.nan,
                        "mwu_p_vs_le3": round(p_val, 5) if math.isfinite(p_val) else math.nan,
                        "cliffs_d_vs_le3": round(cd, 4) if math.isfinite(cd) else math.nan,
                    }
                )

        # Annotate all DESIRED molecules with full RDKit + medchem + Lilly catalogs
        des = u[u["desired"] == 1].copy().reset_index(drop=True)
        print(f"[audit] annotating {arm_name} ({len(des)} desired uniques)...", flush=True)
        filt = _annotate_filters(des["Canonical"].tolist(), cats, run_medchem=True)
        merged = pd.concat([des, filt.drop(columns=["Canonical"])], axis=1)
        arm_desired_filters[arm_name] = merged

        if arm_name in ("Flagship_PRCD_QED", "WS_fdef_QED"):
            only_fl = merged[
                (merged["consec_rotb"] > 3)
                & (merged["qed"] >= 0.50)
                & (merged["sa"] <= 3.74)
                & (merged["PAINS_AB"] == 0)
                & (merged["BRENK"] == 0)
            ]
            for grp_lbl, sub_fl in [("consec==4", only_fl[only_fl["consec_rotb"] == 4]), ("consec>=5", only_fl[only_fl["consec_rotb"] >= 5])]:
                for _, row in sub_fl.nlargest(8, "rocs").iterrows():
                    only_floppy_rows.append(
                        {
                            "arm": arm_name,
                            "bin": grp_lbl,
                            "consec_rotb": int(row["consec_rotb"]),
                            "total_rotb": int(row["total_rotb"]),
                            "ROCS": round(float(row["rocs"]), 4),
                            "QED": round(float(row["qed"]), 3),
                            "SA_raw": round(float(row["sa"]), 2),
                            "Lilly_demerits": float(row["Lilly_demerits"]),
                            "MC_NIBR_fail": int(row["MC_NIBR_fail"]),
                            "Canonical": row["Canonical"],
                        }
                    )

    rotb_df = pd.DataFrame(rotb_rows)
    rotb_df.to_csv(TABLES_DIR / "consec_rotb_distribution.tsv", sep="\t", index=False)
    pd.DataFrame(only_floppy_rows).to_csv(TABLES_DIR / "consec_rotb_only_rejected_top.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 2. MedChem catalog benchmark + PAINS rule breakdown + Badapple 2.0
    # ------------------------------------------------------------------
    act_filt = _annotate_filters(act_df["canonical_smiles"].tolist(), cats, run_medchem=True)
    egcg_filt = _annotate_filters([EGCG], cats, run_medchem=True)

    cat_cols = [
        "PAINS_A", "PAINS_B", "PAINS_C", "PAINS_AB", "BRENK", "Glaxo", "Dundee",
        "BMS", "SureChEMBL", "NIH", "Inpharmatica", "LINT", "ZINC",
        "MC_CommonAlerts_fail", "MC_NIBR_fail", "Lilly_fail",
    ]
    bench_rows: list[dict[str, Any]] = []
    for ds_name, fdf in [
        ("EGCG_query", egcg_filt),
        ("NMNAT2_Actives_n40", act_filt),
        *[(f"{k}_DESIRED", v) for k, v in arm_desired_filters.items()],
    ]:
        row: dict[str, Any] = {"dataset": ds_name, "n_mols": len(fdf)}
        for col in cat_cols:
            row[f"{col}_pct"] = round(100.0 * float(fdf[col].mean()), 2)
        row["Lilly_demerit_gt0_pct"] = round(100.0 * float((fdf["Lilly_demerits"] > 0).mean()), 2)
        row["Lilly_demerit_med"] = round(float(fdf["Lilly_demerits"].median()), 1)
        bench_rows.append(row)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(TABLES_DIR / "medchem_catalog_benchmark.tsv", sep="\t", index=False)

    # Per-rule PAINS_AB breakdown on Flagship & noQED
    rule_rows: list[dict[str, Any]] = []
    for arm_name in ("Flagship_PRCD_QED", "PRCD_fdef_noQED", "WS_fdef_QED", "Prior_fdef"):
        mdf = arm_desired_filters[arm_name]
        hits_df = mdf[mdf["PAINS_AB"] == 1]
        rule_counts: Counter[str] = Counter()
        rule_rocs: dict[str, list[float]] = {}
        for _, r in hits_df.iterrows():
            mol = Chem.MolFromSmiles(r["Canonical"])
            for cn in ("PAINS_A", "PAINS_B"):
                for entry in cats[cn].GetMatches(mol):
                    key = f"{cn}:{entry.GetDescription()}"
                    rule_counts[key] += 1
                    rule_rocs.setdefault(key, []).append(float(r["rocs"]))
        for rule_name, cnt in rule_counts.most_common(12):
            rule_rows.append(
                {
                    "arm": arm_name,
                    "rule": rule_name,
                    "n_hits": cnt,
                    "pct_of_desired": round(100.0 * cnt / len(mdf), 2),
                    "rocs_med": round(float(np.median(rule_rocs[rule_name])), 4),
                }
            )
    pd.DataFrame(rule_rows).to_csv(TABLES_DIR / "pains_alert_breakdown.tsv", sep="\t", index=False)

    # Badapple 2.0 live empirical promiscuity benchmark:
    # (1) EGCG, (2) 40 NMNAT2 actives, (3) top 100 Flagship unfiltered #Circles centroids,
    # (4) all Flagship PAINS_AB desired hits (to test Baell & Nissink 2018 / Capuzzi 2017!)
    fl_des = arm_desired_filters["Flagship_PRCD_QED"]
    fl_fps = [morgan_fp(Chem.MolFromSmiles(s)) for s in fl_des["Canonical"]]
    fl_c_idx = sphere_exclusion_clusters(fl_fps, sim_threshold=0.40)
    top100_fl = fl_des.iloc[fl_c_idx[:100]]
    pains_fl = fl_des[fl_des["PAINS_AB"] == 1]

    ba_query: list[tuple[str, str, str]] = [("EGCG", "EGCG", EGCG)]
    for _i, r in act_df.iterrows():
        ba_query.append(("NMNAT2_Active", str(r["compound_id"]), str(r["canonical_smiles"])))
    for rank, (_, r) in enumerate(top100_fl.iterrows(), start=1):
        ba_query.append(("Flagship_Top100_Circle", f"FL_C{rank:03d}", str(r["Canonical"])))
    for idx_i, (_, r) in enumerate(pains_fl.iterrows(), start=1):
        ba_query.append(("Flagship_PAINS_AB", f"FL_PAINS_{idx_i:03d}", str(r["Canonical"])))

    print(f"[audit] querying Badapple 2.0 for {len(ba_query)} molecules...", flush=True)
    ba_df = _query_badapple(ba_query, batch_size=40)
    # Merge Flagship alert annotations onto Badapple rows
    fl_lookup = fl_des.set_index("Canonical")[
        ["rocs", "qed", "sa", "PAINS_A", "PAINS_B", "PAINS_AB", "BRENK", "Glaxo", "MC_NIBR_fail", "Lilly_fail", "Lilly_demerits"]
    ]
    ba_df = ba_df.join(fl_lookup, on="Canonical")
    # Attach exact PAINS rule label for Flagship PAINS_AB hits
    pains_rules_col = []
    for smi, grp in zip(ba_df["Canonical"], ba_df["group"], strict=True):
        if grp == "Flagship_PAINS_AB":
            mol = Chem.MolFromSmiles(smi)
            tags = []
            for cn in ("PAINS_A", "PAINS_B"):
                for entry in cats[cn].GetMatches(mol):
                    tags.append(f"{cn}:{entry.GetDescription()}")
            pains_rules_col.append(";".join(tags))
        else:
            pains_rules_col.append("")
    ba_df["pains_rules"] = pains_rules_col
    ba_df.to_csv(TABLES_DIR / "badapple_results.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 3. Dual-mode #Circles waterfall (Mode A vs Mode B1 vs Mode B2 rescue)
    # ------------------------------------------------------------------
    wf_rows: list[dict[str, Any]] = []
    for arm_name, mdf in arm_desired_filters.items():
        profiles = {
            "Strict_Gate0 (QED>=0.5,SA<=3.74,!PAINS_AB,!BRENK,rotb<=3)": (
                (mdf["qed"] >= 0.50)
                & (mdf["sa"] <= 3.74)
                & (mdf["PAINS_AB"] == 0)
                & (mdf["BRENK"] == 0)
                & (mdf["consec_rotb"] <= 3)
            ).to_numpy(),
            "Tiered_MedChem (QED>=0.5,SA<=3.74,!PAINS_AB,!Glaxo,!NIBR)": (
                (mdf["qed"] >= 0.50)
                & (mdf["sa"] <= 3.74)
                & (mdf["PAINS_AB"] == 0)
                & (mdf["Glaxo"] == 0)
                & (mdf["MC_NIBR_fail"] == 0)
            ).to_numpy(),
            "Lilly_Tiered (QED>=0.5,SA<=3.74,!PAINS_AB,Lilly_pass)": (
                (mdf["qed"] >= 0.50)
                & (mdf["sa"] <= 3.74)
                & (mdf["PAINS_AB"] == 0)
                & (mdf["Lilly_fail"] == 0)
            ).to_numpy(),
        }
        for prof_name, mask in profiles.items():
            res = _dual_mode_eval(mdf, mask, cluster_sim=0.40)
            wf_rows.append({"arm": arm_name, "filter_profile": prof_name, **res})
    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(TABLES_DIR / "dual_mode_circles_waterfall.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 4. Generate 3 concise publication PNG figures
    # ------------------------------------------------------------------
    # Fig 01: consec_rotb ROCS & QED distributions on Flagship & WS
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    bins_order = ["<=3", "==4", "==5", ">=6"]
    for ax, arm_name, title in [
        (axes[0], "Flagship_PRCD_QED", "Flagship (PRCD fdef +QED)"),
        (axes[1], "WS_fdef_QED", "WS (fdef +QED)"),
    ]:
        des = arm_desired_filters[arm_name].copy()
        des["bin"] = [_bin_label(v) for v in des["consec_rotb"]]
        data_boxes = [des.loc[des["bin"] == b, "rocs"].dropna().to_numpy() for b in bins_order]
        counts = [len(a) for a in data_boxes]
        ax.boxplot(data_boxes, tick_labels=[f"{b}\n(n={c})" for b, c in zip(bins_order, counts, strict=True)], showfliers=False)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("ROCS TanimotoCombo (Desired)")
        ax.grid(axis="y", alpha=0.3)

    # Panel 3: % consec_rotb > 3 vs ==4 vs >=5 across datasets
    ax = axes[2]
    ds_labels = ["NMNAT2\nActives", "Prior\n(Des)", "Flagship\n(Des)", "PRCD\nnoQED", "WS\n+QED"]
    p4, p5p = [], []
    for _ds_k, sub_s in [
        ("act", act_df["max_consec_rotb"]),
        ("Prior_fdef", arm_desired_filters["Prior_fdef"]["consec_rotb"]),
        ("Flagship_PRCD_QED", arm_desired_filters["Flagship_PRCD_QED"]["consec_rotb"]),
        ("PRCD_fdef_noQED", arm_desired_filters["PRCD_fdef_noQED"]["consec_rotb"]),
        ("WS_fdef_QED", arm_desired_filters["WS_fdef_QED"]["consec_rotb"]),
    ]:
        p4.append(100.0 * float((sub_s == 4).mean()))
        p5p.append(100.0 * float((sub_s >= 5).mean()))
    x = np.arange(len(ds_labels))
    ax.bar(x, p4, label="consec_rotb == 4", color="#f59e0b")
    ax.bar(x, p5p, bottom=p4, label="consec_rotb >= 5", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=8.5)
    ax.set_ylabel("% of Molecules")
    ax.set_title("Consecutive Rotatable Bonds (>3 Split)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig01_consec_rotb_rocs.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 02: Filter catalog attrition on NMNAT2 Actives vs Flagship vs noQED + Badapple pScores
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160)
    show_cats = ["PAINS_A", "PAINS_B", "Glaxo", "NIH", "BMS", "SureChEMBL", "BRENK", "MC_NIBR_fail", "Lilly_fail"]
    x = np.arange(len(show_cats))
    w = 0.25
    for offset, ds_key, lbl, col in [
        (-w, "NMNAT2_Actives_n40", "NMNAT2 Actives (n=40)", "#16a34a"),
        (0.0, "Flagship_PRCD_QED_DESIRED", "Flagship +QED (Des)", "#2563eb"),
        (w, "PRCD_fdef_noQED_DESIRED", "PRCD noQED (Des)", "#dc2626"),
    ]:
        row_s = bench_df[bench_df["dataset"] == ds_key].iloc[0]
        vals = [float(row_s[f"{c}_pct"]) for c in show_cats]
        ax1.bar(x + offset, vals, width=w, label=lbl, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c.replace("MC_", "").replace("_fail", "") for c in show_cats], rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("% Flagged / Failed")
    ax1.set_title("Alert Catalog Attrition: Actives vs RL Desired", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Badapple pScore distribution across groups
    ba_groups = [
        ("NMNAT2_Active", "NMNAT2 Actives"),
        ("Flagship_Top100_Circle", "Flagship Top-100\n#Circles"),
        ("Flagship_PAINS_AB", "Flagship PAINS_AB\nHits"),
    ]
    ba_boxes, ba_labels = [], []
    for gk, glbl in ba_groups:
        vals = ba_df.loc[ba_df["group"] == gk, "max_pscore"].dropna().to_numpy()
        if len(vals):
            ba_boxes.append(vals)
            ba_labels.append(f"{glbl}\n(n={len(vals)})")
    if ba_boxes:
        ax2.boxplot(ba_boxes, tick_labels=ba_labels, showfliers=True)
        ax2.axhline(100, color="#f59e0b", ls="--", lw=1.2, label="Moderate (pScore >= 100)")
        ax2.axhline(300, color="#dc2626", ls="--", lw=1.2, label="High promiscuity (>= 300)")
        ax2.set_ylabel("Badapple 2.0 Max Scaffold pScore")
        ax2.set_title("Empirical PubChem Promiscuity (Badapple 2.0)", fontsize=10, fontweight="bold")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig02_alert_catalogs_and_badapple.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 03: Dual-mode #Circles Mode A vs Mode B2 rescue on Flagship & noQED
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=160)
    sub_wf = wf_df[wf_df["arm"].isin(["Flagship_PRCD_QED", "PRCD_fdef_noQED", "WS_fdef_QED"])].copy()
    sub_wf["short_prof"] = sub_wf["filter_profile"].str.split(" ").str[0]
    labels = [f"{r.arm.replace('_PRCD_QED','').replace('_fdef','')}\n{r.short_prof}" for r in sub_wf.itertuples()]
    x = np.arange(len(labels))
    c_clean = sub_wf["modeB2_centroid_clean"].to_numpy()
    c_resc = sub_wf["modeB2_member_promoted"].to_numpy()
    c_dead = sub_wf["modeB2_all_flagged"].to_numpy()
    ax.bar(x, c_clean, label="Mode B2: Centroid Clean", color="#16a34a")
    ax.bar(x, c_resc, bottom=c_clean, label="Mode B2: Rescued via Member Promotion", color="#0ea5e9")
    ax.bar(x, c_dead, bottom=c_clean + c_resc, label="All Cluster Members Flagged", color="#cbd5e1")
    ax.plot(x, sub_wf["modeB1_filter_first_circles"].to_numpy(), "ko--", ms=5, label="Mode B1: Filter-first #Circles")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("#Circles (d=0.60, ECFP4 Tc < 0.40)")
    ax.set_title("Dual-Mode #Circles: Mode A Total vs Mode B2 Post-Cluster Rescue vs Mode B1", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig03_dual_mode_circles_rescue.png", bbox_inches="tight")
    plt.close(fig)

    # Print crisp console summary for verification
    print("=== CONSEC_ROTB SUMMARY (DESIRED) ===")
    print(rotb_df[rotb_df["subset"].isin(["wet_lab_active", "DESIRED_unique"])].to_string(index=False))
    print("\n=== MEDCHEM CATALOG BENCHMARK ===")
    print(bench_df.to_string(index=False))
    print("\n=== BADAPPLE 2.0 SUMMARY ===")
    for gk, g in ba_df.groupby("group"):
        ok = g["max_pscore"].dropna()
        print(
            f"  {gk:24s}: total={len(g):3d}, in_db={len(ok):3d}, "
            f"med={ok.median() if len(ok) else math.nan:5.1f}, "
            f">=100: {int((ok>=100).sum()):2d} ({100*(ok>=100).mean() if len(ok) else 0:4.1f}%), "
            f">=300: {int((ok>=300).sum()):2d} ({100*(ok>=300).mean() if len(ok) else 0:4.1f}%)"
        )
    print("\n=== DUAL-MODE WATERFALL ===")
    print(wf_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
