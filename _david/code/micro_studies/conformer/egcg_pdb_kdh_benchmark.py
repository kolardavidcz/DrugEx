"""Benchmark ``K = 1, 2, 4`` EGCG reference banks against ALL experimental PDB ``KDH`` crystal structures.

Fetches every experimental protein-bound ``KDH`` (``(-)-epigallocatechin-3-gallate``, exact
``(2R,3R)``-EGCG) ligand instance from RCSB PDB via GraphQL + ModelServer SDF, filters for
intact 33-heavy-atom stereochemically verified ``(2R,3R)``-EGCG poses (flagging covalent adducts
or distorted/truncated structures transparently), measures EGCG's true experimental bioactive
conformational spread across protein pockets, and benchmarks 8 conformer reference-bank methods
(``CF_Best_1.0xRP``, ``ETKDGv3_SP_1.0xRP``, ``ETKDGv3_Butina_1.0xRP``, ``ETKDGv3_MinD78_1.0xRP``,
``ETKDGv3_DistPCA``, ``ETKDGv4_SP_1.0xRP``, ``ETKDGv4_MinD78_1.0xRP``, ``ETKDGv4_DistPCA``)
against both **all unique PDB-target instances** and **high-resolution X-ray (<= 2.6 A) targets**.

Usage::

    python -m _david.code.micro_studies.conformer.egcg_pdb_kdh_benchmark
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import urllib.request
from collections.abc import Sequence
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
from rdkit.Chem import AllChem, TorsionFingerprints
from rdkit.ML.Cluster import Butina

from _david.code.micro_studies.conformer.distpca_platinum500_study import (
    EGCG,
    PROJECT_ROOT,
    _atomic_write_text,
    _build_heavy_stack,
    _embed_etkdg_pool,
    _greedy_radius_order,
    _greedy_rmsd_select,
    _init_worker,
    _mmff94s_d78_relax_energy,
    _pairwise_rmsd_condensed,
    _prepare_ref_rocs,
    _pubchem3d_rmsd_cutoff,
    _rocs_combo_fdef,
    _run_conforge_best,
    _select_dist_pca_centroids,
    _single_point_mmff94s_noestat_energies,
    _stereo_smiles,
    _sym_rmsd,
)

logger = logging.getLogger(__name__)

OUT_DIR = PROJECT_ROOT / "_david" / "results" / "studies" / "conformer" / "egcg_pdb_kdh_benchmark"
CACHE_DIR = PROJECT_ROOT / "_david" / "data" / "cache" / "references" / "pdb_kdh_egcg"

METHODS: tuple[str, ...] = (
    "CF_Best_1.0xRP",
    "ETKDGv3_SP_1.0xRP",
    "ETKDGv3_Butina_1.0xRP",
    "ETKDGv3_MinD78_1.0xRP",
    "ETKDGv3_DistPCA",
    "ETKDGv4_SP_1.0xRP",
    "ETKDGv4_MinD78_1.0xRP",
    "ETKDGv4_DistPCA",
)
BUDGETS: tuple[int, ...] = (1, 2, 4)


def _relax_pool_mmff94s_d78(
    pool: Sequence[Chem.Mol], expected_stereo: str, max_iters: int = 300
) -> list[Chem.Mol]:
    """Relax ``pool`` in ``MMFF94s(D=78.4)`` and return stereo-valid poses sorted ascending by energy."""
    if not pool:
        return []
    work = Chem.Mol(pool[0], True)
    for m in pool:
        work.AddConformer(m.GetConformer(0), assignId=True)
    props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
    if props is None:
        return []
    props.SetMMFFDielectricConstant(78.4)
    props.SetMMFFDielectricModel(1)
    out: list[tuple[float, int, Chem.Mol]] = []
    for cid in range(work.GetNumConformers()):
        ff = AllChem.MMFFGetMoleculeForceField(work, props, confId=cid)
        if ff is None:
            continue
        if ff.Minimize(maxIts=int(max_iters)) == -1:
            continue
        e = float(ff.CalcEnergy())
        if not math.isfinite(e):
            continue
        single = Chem.Mol(work, True)
        single.AddConformer(work.GetConformer(cid), assignId=True)
        if _stereo_smiles(single) == expected_stereo:
            out.append((e, cid, single))
    out.sort(key=lambda t: (t[0], t[1]))
    return [m for _, _, m in out]


def _fetch_all_pdb_kdh(expected_stereo: str) -> list[dict[str, Any]]:
    """Fetch and cache all experimental RCSB PDB bound instances of ligand ``KDH`` (EGCG)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = CACHE_DIR / "kdh_entries.json"
    if meta_cache.is_file():
        entries = json.loads(meta_cache.read_text(encoding="utf-8"))
    else:
        search_q = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
                    "operator": "exact_match",
                    "value": "KDH",
                },
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": 100}},
        }
        req = urllib.request.Request(
            "https://search.rcsb.org/rcsbsearch/v2/query",
            data=json.dumps(search_q).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "DrugEx-Research/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            ids = [x["identifier"] for x in json.loads(r.read().decode()).get("result_set", [])]

        gql = """
        query($ids: [String!]!) {
          entries(entry_ids: $ids) {
            rcsb_id
            exptl { method }
            rcsb_entry_info { resolution_combined }
            struct { title }
            nonpolymer_entities {
              nonpolymer_comp { chem_comp { id } }
              nonpolymer_entity_instances {
                rcsb_nonpolymer_entity_instance_container_identifiers {
                  auth_asym_id auth_seq_id comp_id
                }
              }
            }
          }
        }
        """
        req2 = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=json.dumps({"query": gql, "variables": {"ids": ids}}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "DrugEx-Research/1.0"},
        )
        with urllib.request.urlopen(req2, timeout=20) as r:
            entries = json.loads(r.read().decode())["data"]["entries"]
        _atomic_write_text(meta_cache, json.dumps(entries, indent=2) + "\n")

    records: list[dict[str, Any]] = []
    for e in sorted(entries, key=lambda x: x["rcsb_id"]):
        pdb_id = str(e["rcsb_id"])
        method = str((e.get("exptl") or [{}])[0].get("method", "UNKNOWN"))
        res_l = (e.get("rcsb_entry_info") or {}).get("resolution_combined")
        res = float(res_l[0]) if res_l else float("nan")
        title = str((e.get("struct") or {}).get("title", ""))
        insts: list[tuple[str, str]] = []
        for ne in e.get("nonpolymer_entities") or []:
            if (ne.get("nonpolymer_comp") or {}).get("chem_comp", {}).get("id") == "KDH":
                for ins in ne.get("nonpolymer_entity_instances") or []:
                    c = ins["rcsb_nonpolymer_entity_instance_container_identifiers"]
                    insts.append((str(c["auth_asym_id"]), str(c["auth_seq_id"])))
        insts.sort()

        for chain, seq_id in insts:
            sdf_file = CACHE_DIR / f"{pdb_id}_{chain}_{seq_id}.sdf"
            if not sdf_file.is_file():
                url = (
                    f"https://models.rcsb.org/v1/{pdb_id}/ligand"
                    f"?auth_asym_id={chain}&auth_seq_id={seq_id}&encoding=sdf"
                )
                req3 = urllib.request.Request(url, headers={"User-Agent": "DrugEx-Research/1.0"})
                try:
                    with urllib.request.urlopen(req3, timeout=20) as r:
                        sdf_text = r.read().decode("utf-8", errors="replace")
                    _atomic_write_text(sdf_file, sdf_text)
                except Exception as exc:
                    logger.warning(f"Failed fetching {pdb_id} {chain}:{seq_id}: {exc!r}")
                    continue

            mol = Chem.MolFromMolFile(str(sdf_file), removeHs=False)
            if mol is None or mol.GetNumConformers() == 0:
                records.append(
                    {
                        "pdb_id": pdb_id,
                        "inst": f"{chain}:{seq_id}",
                        "method": method,
                        "resolution": res,
                        "title": title,
                        "valid_egcg": False,
                        "reason": "parse_failed",
                        "mol_nh": None,
                    }
                )
                continue
            Chem.AssignStereochemistryFrom3D(mol)
            nh = Chem.RemoveHs(Chem.Mol(mol))
            smi = Chem.MolToSmiles(nh, isomericSmiles=True)
            is_valid = (nh.GetNumAtoms() == 33) and (smi == expected_stereo)
            reason = (
                "ok"
                if is_valid
                else f"atoms={nh.GetNumAtoms()},stereo_match={smi == expected_stereo}"
            )
            records.append(
                {
                    "pdb_id": pdb_id,
                    "inst": f"{chain}:{seq_id}",
                    "method": method,
                    "resolution": res,
                    "title": title,
                    "valid_egcg": is_valid,
                    "reason": reason,
                    "mol_nh": nh if is_valid else None,
                    "mol_h": Chem.AddHs(Chem.Mol(nh), addCoords=True) if is_valid else None,
                }
            )
    return records


def _dedup_per_pdb_distinct(
    valid_recs: Sequence[dict[str, Any]], intra_pdb_cutoff: float = 0.50
) -> list[dict[str, Any]]:
    """Keep unique poses per PDB entry (dropping redundant identical asymmetric-unit copies < 0.5 A)."""
    kept: list[dict[str, Any]] = []
    by_pdb: dict[str, list[dict[str, Any]]] = {}
    for rec in valid_recs:
        by_pdb.setdefault(rec["pdb_id"], []).append(rec)
    for pdb_id in sorted(by_pdb):
        chosen: list[dict[str, Any]] = []
        for rec in by_pdb[pdb_id]:
            if all(_sym_rmsd(rec["mol_nh"], prev["mol_nh"]) >= intra_pdb_cutoff for prev in chosen):
                chosen.append(rec)
        kept.extend(chosen)
    return kept


def run_benchmark() -> None:
    """Execute the experimental PDB ``KDH`` (EGCG) reference-bank benchmark and write ``REPORT.md``."""
    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    mol_2d = Chem.MolFromSmiles(EGCG)
    assert mol_2d is not None
    expected_stereo = Chem.MolToSmiles(mol_2d, isomericSmiles=True)
    rmsd_pred = _pubchem3d_rmsd_cutoff(mol_2d)

    logger.info("Fetching all RCSB PDB KDH (EGCG) experimental ligand instances...")
    all_recs = _fetch_all_pdb_kdh(expected_stereo)
    valid_recs = [r for r in all_recs if r["valid_egcg"]]
    invalid_recs = [r for r in all_recs if not r["valid_egcg"]]
    uniq_recs = _dedup_per_pdb_distinct(valid_recs, intra_pdb_cutoff=0.50)
    xray_uniq = [r for r in uniq_recs if r["method"] == "X-RAY DIFFRACTION" and r["resolution"] <= 2.60]

    logger.info(
        f"Fetched {len(all_recs)} KDH instances across {len({r['pdb_id'] for r in all_recs})} PDBs: "
        f"{len(valid_recs)} intact (2R,3R)-EGCG ({len(invalid_recs)} excluded), "
        f"{len(uniq_recs)} unique-per-PDB poses ({len(xray_uniq)} X-ray <= 2.6 A)"
    )

    # Relax all unique PDB poses with MMFF94s(D=78.4) to inspect their physical basin energies
    for r in uniq_recs:
        e_rel, drift = _mmff94s_d78_relax_energy(r["mol_h"], max_iters=500)
        r["rel_e_mmff94s_d78"] = e_rel
        r["rel_drift_rmsd"] = drift
        r["rocs_ref"] = _prepare_ref_rocs(r["mol_nh"])

    # Generate all 8 candidate EGCG reference-bank methods (zero leakage from PDB!)
    _init_worker(20_000)
    n_threads = max(1, os.cpu_count() or 1)
    cf_mols, t_cf = _run_conforge_best(expected_stereo, expected_stereo)
    i_cf = _greedy_rmsd_select(cf_mols, 1.0 * rmsd_pred, 4)

    p_v3, t_v3 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=3, m_pool=200, timeout_s=240, num_threads=n_threads
    )
    p_v4, t_v4 = _embed_etkdg_pool(
        mol_2d, expected_stereo, version=4, m_pool=200, timeout_s=240, num_threads=n_threads
    )

    banks: dict[str, dict[int, list[Chem.Mol]]] = {}
    banks["CF_Best_1.0xRP"] = {k: [cf_mols[i] for i in i_cf[:k]] for k in BUDGETS}

    for tag, pool in (("ETKDGv3", p_v3), ("ETKDGv4", p_v4)):
        hs = _build_heavy_stack(pool)
        dists, rmat = _pairwise_rmsd_condensed(hs)
        emb_sp = Chem.Mol(pool[0], True)
        for m in pool:
            emb_sp.AddConformer(m.GetConformer(0), assignId=True)
        sp_e = _single_point_mmff94s_noestat_energies(emb_sp)
        sp_ord = sorted(range(len(sp_e)), key=lambda i: (sp_e[i], i))
        i_sp = _greedy_radius_order(rmat, sp_ord, 1.0 * rmsd_pred, 4)
        banks[f"{tag}_SP_1.0xRP"] = {k: [pool[i] for i in i_sp[:k]] for k in BUDGETS}

        if tag == "ETKDGv3":
            cl = Butina.ClusterData(dists, len(pool), rmsd_pred, isDistData=True, reordering=True)
            i_but = [int(c[0]) for c in cl[:4]]
            banks["ETKDGv3_Butina_1.0xRP"] = {k: [pool[i] for i in i_but[:k]] for k in BUDGETS}

        pca_picks = _select_dist_pca_centroids(hs)
        banks[f"{tag}_DistPCA"] = {k: [pool[i] for i in pca_picks[k]] for k in BUDGETS}

        min_pool = _relax_pool_mmff94s_d78(pool, expected_stereo, max_iters=300)
        i_min = _greedy_rmsd_select(min_pool, 1.0 * rmsd_pred, 4)
        banks[f"{tag}_MinD78_1.0xRP"] = {k: [min_pool[i] for i in i_min[:k]] for k in BUDGETS}

    cf_min_e = min(_mmff94s_d78_relax_energy(m)[0] for m in banks["CF_Best_1.0xRP"][4])
    e_global = min([cf_min_e] + [r["rel_e_mmff94s_d78"] for r in uniq_recs if math.isfinite(r["rel_e_mmff94s_d78"])])

    # Pairwise spread among unique PDB EGCG poses
    n_u = len(uniq_recs)
    pdb_pw = np.zeros((n_u, n_u), dtype=float)
    for i in range(n_u):
        for j in range(i + 1, n_u):
            d = _sym_rmsd(uniq_recs[i]["mol_nh"], uniq_recs[j]["mol_nh"])
            pdb_pw[i, j] = d
            pdb_pw[j, i] = d
    upper_all = pdb_pw[np.triu_indices(n_u, k=1)]

    xray_idx = [i for i, r in enumerate(uniq_recs) if r["method"] == "X-RAY DIFFRACTION" and r["resolution"] <= 2.60]
    upper_xray = (
        pdb_pw[np.ix_(xray_idx, xray_idx)][np.triu_indices(len(xray_idx), k=1)]
        if len(xray_idx) >= 2
        else np.array([])
    )

    # Score every method against every unique PDB pose
    per_pose_rows: list[dict[str, Any]] = []
    for r in uniq_recs:
        row: dict[str, Any] = {
            "pdb_id": r["pdb_id"],
            "inst": r["inst"],
            "method": r["method"],
            "resolution": round(r["resolution"], 2) if math.isfinite(r["resolution"]) else float("nan"),
            "dE_mmff94s_d78": round(r["rel_e_mmff94s_d78"] - e_global, 2),
            "relax_drift_rmsd": round(r["rel_drift_rmsd"], 3),
            "title": r["title"][:65],
        }
        for m_name in METHODS:
            for k in BUDGETS:
                mols_k = banks[m_name][k]
                rms = min(_sym_rmsd(m, r["mol_nh"]) for m in mols_k)
                tfd = min(
                    float(TorsionFingerprints.GetTFDBetweenMolecules(r["mol_nh"], Chem.RemoveHs(Chem.Mol(m))))
                    for m in mols_k
                )
                rocs = max(_rocs_combo_fdef(m, r["rocs_ref"]) for m in mols_k)
                row[f"{m_name}_k{k}_rmsd"] = round(rms, 3)
                row[f"{m_name}_k{k}_tfd"] = round(tfd, 4)
                row[f"{m_name}_k{k}_rocs"] = round(rocs, 3)
        per_pose_rows.append(row)

    df = pd.DataFrame(per_pose_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(OUT_DIR / "per_pdb_pose_results.tsv", df.to_csv(sep="\t", index=False))

    def _agg_table(sub_df: pd.DataFrame, k: int) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        for m_name in METHODS:
            r_col = sub_df[f"{m_name}_k{k}_rmsd"].to_numpy(float)
            t_col = sub_df[f"{m_name}_k{k}_tfd"].to_numpy(float)
            c_col = sub_df[f"{m_name}_k{k}_rocs"].to_numpy(float)
            out_rows.append(
                {
                    "method": m_name,
                    "med_rmsd": round(float(np.median(r_col)), 3),
                    "mean_rmsd": round(float(np.mean(r_col)), 3),
                    "max_rmsd": round(float(np.max(r_col)), 3),
                    "le_0_5": round(100.0 * float(np.mean(r_col <= 0.5)), 1),
                    "le_1_0": round(100.0 * float(np.mean(r_col <= 1.0)), 1),
                    "le_1_5": round(100.0 * float(np.mean(r_col <= 1.5)), 1),
                    "med_tfd": round(float(np.median(t_col)), 4),
                    "med_rocs": round(float(np.median(c_col)), 3),
                }
            )
        out_rows.sort(key=lambda x: (x["med_rmsd"], x["mean_rmsd"]))
        return out_rows

    df_xray = df[(df["method"] == "X-RAY DIFFRACTION") & (df["resolution"] <= 2.60)]
    agg_all_k4 = _agg_table(df, 4)
    agg_xray_k4 = _agg_table(df_xray, 4) if len(df_xray) else []
    agg_all_k1 = _agg_table(df, 1)

    wall_s = time.perf_counter() - t0
    excl_str = (
        ", ".join(f"{r['pdb_id']} {r['inst']} ({r['reason']})" for r in invalid_recs) or "none"
    )
    lines = [
        "> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.",
        "",
        f"# Experimental PDB EGCG (`KDH`) Conformational Diversity & Reference-Bank Recovery (`{len(uniq_recs)}` Unique Bound Poses Across `{df['pdb_id'].nunique()}` PDBs)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')} · **RDKit:** `{rdkit.__version__}` · **Wall time:** `{wall_s:.1f} s` · **EGCG `RMSD_pred`:** `{rmsd_pred} Å`.",
        f"- **RCSB `KDH` Inventory:** `{len(all_recs)}` total instances across `{len({r['pdb_id'] for r in all_recs})}` PDB entries → **`{len(valid_recs)}`** intact stereochemically verified `(2R,3R)`-EGCG poses (`{len(invalid_recs)}` excluded: {excl_str}) → **`{len(uniq_recs)}`** unique-per-PDB poses (`≥ 0.50 Å` intra-PDB deduplication), including **`{len(df_xray)}`** high-resolution X-ray (`≤ 2.60 Å`) poses.",
        "- **True Experimental EGCG Spread Across Protein Pockets (answering doc. Wim's question):**",
        f"  - All `{len(uniq_recs)}` unique bound poses: pairwise `GetBestRMS` median **`{np.median(upper_all):.3f} Å`**, IQR `{np.percentile(upper_all, 25):.3f}–{np.percentile(upper_all, 75):.3f} Å`, range `{np.min(upper_all):.3f}–{np.max(upper_all):.3f} Å`.",
    ]
    if len(upper_xray):
        lines.append(
            f"  - High-res X-ray (`≤ 2.60 Å`, `n = {len(df_xray)}`): pairwise `GetBestRMS` median **`{np.median(upper_xray):.3f} Å`**, IQR `{np.percentile(upper_xray, 25):.3f}–{np.percentile(upper_xray, 75):.3f} Å`, range `{np.min(upper_xray):.3f}–{np.max(upper_xray):.3f} Å`."
        )
    lines.extend(
        [
            "",
            f"## 1. `K = 4` Recovery on High-Resolution X-Ray EGCG Crystal Poses (`n = {len(df_xray)}`, `≤ 2.60 Å`)",
            "",
            "| Method (`K = 4`) | **Med RMSD ↓** | Mean RMSD | Worst RMSD | `≤ 0.5 Å` | **`≤ 1.0 Å` ↑** | `≤ 1.5 Å` | **Med TFD ↓** | **Med ComboT ↑** |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in agg_xray_k4:
        lines.append(
            f"| `{r['method']}` | **`{r['med_rmsd']:.3f} Å`** | `{r['mean_rmsd']:.3f} Å` | `{r['max_rmsd']:.3f} Å` | "
            f"`{r['le_0_5']:.1f}%` | **`{r['le_1_0']:.1f}%`** | `{r['le_1_5']:.1f}%` | **`{r['med_tfd']:.4f}`** | **`{r['med_rocs']:.3f}`** |"
        )

    lines.extend(
        [
            "",
            f"## 2. `K = 4` Recovery Across ALL Unique PDB EGCG Poses (`n = {len(df)}`, X-ray + Cryo-EM + NMR)",
            "",
            "| Method (`K = 4`) | **Med RMSD ↓** | Mean RMSD | Worst RMSD | `≤ 0.5 Å` | **`≤ 1.0 Å` ↑** | `≤ 1.5 Å` | **Med TFD ↓** | **Med ComboT ↑** |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in agg_all_k4:
        lines.append(
            f"| `{r['method']}` | **`{r['med_rmsd']:.3f} Å`** | `{r['mean_rmsd']:.3f} Å` | `{r['max_rmsd']:.3f} Å` | "
            f"`{r['le_0_5']:.1f}%` | **`{r['le_1_0']:.1f}%`** | `{r['le_1_5']:.1f}%` | **`{r['med_tfd']:.4f}`** | **`{r['med_rocs']:.3f}`** |"
        )

    lines.extend(
        [
            "",
            f"## 3. `K = 1` Recovery Across ALL Unique PDB EGCG Poses (`n = {len(df)}`)",
            "",
            "| Method (`K = 1`) | **Med RMSD ↓** | Mean RMSD | **`≤ 1.0 Å` ↑** | **Med TFD ↓** | **Med ComboT ↑** |",
            "|:---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in agg_all_k1:
        lines.append(
            f"| `{r['method']}` | **`{r['med_rmsd']:.3f} Å`** | `{r['mean_rmsd']:.3f} Å` | **`{r['le_1_0']:.1f}%`** | **`{r['med_tfd']:.4f}`** | **`{r['med_rocs']:.3f}`** |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-PDB Experimental Pose Breakdown (`K = 4` Heavy-Atom RMSD in Å)",
            "",
            "| PDB | Inst | Method | Res | Relax `ΔE` | `CF_Best` | `v3_SP` | `v3_Butina` | `v3_MinD78` | `v3_DistPCA` | `v4_SP` | `v4_DistPCA` | Target |",
            "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
        ]
    )
    for _, row in df.iterrows():
        res_s = f"{row['resolution']:.2f} Å" if pd.notna(row["resolution"]) else "NMR"
        lines.append(
            f"| `{row['pdb_id']}` | `{row['inst']}` | `{row['method'][:7]}` | `{res_s}` | "
            f"`+{row['dE_mmff94s_d78']:.1f}` | **`{row['CF_Best_1.0xRP_k4_rmsd']:.2f}`** | "
            f"`{row['ETKDGv3_SP_1.0xRP_k4_rmsd']:.2f}` | `{row['ETKDGv3_Butina_1.0xRP_k4_rmsd']:.2f}` | "
            f"`{row['ETKDGv3_MinD78_1.0xRP_k4_rmsd']:.2f}` | `{row['ETKDGv3_DistPCA_k4_rmsd']:.2f}` | "
            f"`{row['ETKDGv4_SP_1.0xRP_k4_rmsd']:.2f}` | `{row['ETKDGv4_DistPCA_k4_rmsd']:.2f}` | {row['title']} |"
        )
    lines.append("")
    _atomic_write_text(OUT_DIR / "REPORT.md", "\n".join(lines))
    _atomic_write_text(
        OUT_DIR / "summary.json",
        json.dumps(
            {
                "n_total_instances": len(all_recs),
                "n_valid_instances": len(valid_recs),
                "n_unique_poses": len(uniq_recs),
                "n_xray_unique": len(df_xray),
                "excluded": [{k: v for k, v in r.items() if k not in ("mol_nh", "mol_h")} for r in invalid_recs],
                "xray_k4": agg_xray_k4,
                "all_k4": agg_all_k4,
                "all_k1": agg_all_k1,
            },
            indent=2,
        )
        + "\n",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_benchmark()
