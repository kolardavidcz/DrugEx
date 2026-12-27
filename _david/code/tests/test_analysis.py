"""Unit tests for post-hoc analysis (``_david.code.analysis``) and completed micro-studies."""

from __future__ import annotations

import base64
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from _david.code.analysis import (
    _helpers as analysis_helpers,
)
from _david.code.analysis import (
    atlas_v2,
    collapse,
    cross_eval,
    diversity,
    metrics,
    scorecard,
)
from _david.code.analysis import (
    report as analysis,
)
from _david.code.rl.run import write_arm


class MetricsAndScale(unittest.TestCase):
    def test_desired_ratio_counts_molecule_once_and_empty_arm_reports_safely(self):
        frame = pd.DataFrame(
            {
                "SMILES": ["A", "A", "A", "B"],
                "Valid": [1] * 4,
                "Desired": [1, 1, 1, 0],
                "ROCS": [1.0] * 4,
            }
        )
        self.assertAlmostEqual(analysis._describe(frame, ["ROCS"])["desired"], 0.25)
        with tempfile.TemporaryDirectory() as directory:
            ratios = write_arm(
                Path(directory) / "arm.tsv", frame.drop(columns="SMILES"), ["A", "A", "A", "B"]
            )
        self.assertAlmostEqual(ratios["desired_ratio"], 0.25)
        self.assertAlmostEqual(ratios["unique_ratio"], 0.5)

        empty = pd.DataFrame({"SMILES": ["x"], "Valid": [0], "Desired": [0], "ROCS": [0.0]})
        self.assertEqual(analysis._table([], "arm"), "_none_")
        self.assertAlmostEqual(analysis._describe(empty, ["ROCS"])["desired"], 0.0)

    def test_rocs_scale_mixed_arms_and_shared_helpers(self):
        col = "RDKit_Aggregate_4refs_TanimotoCombo"
        prior = pd.DataFrame(
            {
                "SMILES": ["CCO", "CCN"],
                "Canonical": ["CCO", "CCN"],
                "Valid": [1, 1],
                "Desired": [1, 0],
                col: [1.4, 0.8],
                "ShapeTanimoto": [0.9, 0.5],
                "ColorTanimoto": [0.5, 0.3],
            }
        )
        rebuilt_stop = pd.DataFrame(
            {
                "SMILES": ["c1ccccc1", "CC(=O)O"],
                "Canonical": ["c1ccccc1", "CC(=O)O"],
                "Valid": [1, 1],
                "Desired": [1, 1],
                col: [0.8, 0.6],
                "ShapeTanimoto": [1.0, 0.8],
                "ColorTanimoto": [0.6, 0.4],
            }
        )
        halved_prior = prior.assign(**{col: [0.7, 0.4]})
        self.assertEqual(analysis_helpers.rocs_scale({}), 1.0)
        self.assertEqual(analysis_helpers.rocs_scale({"rocs_reward_scale": 2.0}), 2.0)
        self.assertEqual(analysis_helpers.frame_rocs_scale(prior, col, {}), 1.0)
        self.assertEqual(analysis_helpers.frame_rocs_scale(rebuilt_stop, col, {}), 2.0)
        self.assertEqual(analysis_helpers.threshold_rocs_scale({}, prior, col), 1.0)
        self.assertEqual(analysis_helpers.threshold_rocs_scale({}, halved_prior, col), 2.0)

        # Asymmetric TverskyCombo + weighted C:S must reconstruct scale from Tversky/weighted components
        # even when (ShapeTanimoto + ColorTanimoto) / stored < 1.5!
        tvr_col = "RDKit_Aggregate_4refs_TverskyCombo_fdef"
        tvr_frame = pd.DataFrame(
            {
                "SMILES": ["CCO", "CCN"],
                "Canonical": ["CCO", "CCN"],
                "Valid": [1, 1],
                "Desired": [1, 1],
                tvr_col: [0.70, 0.65],  # exact half of ShapeTversky + ColorTversky = 1.40, 1.30
                "ShapeTanimoto": [0.55, 0.50],
                "ColorTanimoto": [0.30, 0.25],  # tan_sum / stored = 1.21 < 1.5
                "ShapeTversky": [0.75, 0.70],
                "ColorTversky": [0.65, 0.60],
            }
        )
        tvr_cfg = {"rocs_color_alpha": 0.2, "rocs_color_beta": 0.8, "rocs_reward_scale": 2.0}
        self.assertEqual(diversity._rocs_column(tvr_frame), tvr_col)
        self.assertEqual(collapse._rocs_column(tvr_frame), tvr_col)
        self.assertEqual(analysis_helpers.frame_rocs_scale(tvr_frame, tvr_col, tvr_cfg), 2.0)
        # Weighted 1.4:0.6 TanimotoCombo (no Tversky cols): weighted combo = 2*(0.6*0.2 + 1.4*0.9)/2 = 1.38
        wt_frame = pd.DataFrame(
            {
                "SMILES": ["CCO"],
                "Canonical": ["CCO"],
                "Valid": [1],
                "Desired": [1],
                col: [0.69],
                "ShapeTanimoto": [0.20],
                "ColorTanimoto": [0.90],
            }
        )
        wt_cfg = {"rocs_shape_weight": 0.6, "rocs_color_weight": 1.4, "rocs_reward_scale": 2.0}
        self.assertEqual(analysis_helpers.frame_rocs_scale(wt_frame, col, wt_cfg), 2.0)

        enriched_stop = analysis_helpers.enrich_descriptors(rebuilt_stop, col, "", {})
        self.assertEqual(list(enriched_stop["ROCS"]), [1.6, 1.2])
        epochs = halved_prior[["SMILES", "Valid", col]]
        enriched_ep = analysis_helpers.enrich_descriptors(epochs, col, "", {}, prior=halved_prior)
        self.assertEqual(list(enriched_ep["ROCS"]), [1.4, 0.8])

        # Shared helper: fused_bicyclic_cores (fallback_largest=False vs True) & clean_sa_raw.
        benzene = Chem.MolFromSmiles("c1ccccc1")
        anthracene = Chem.MolFromSmiles("c1ccc2cc3ccccc3cc2c1")
        self.assertEqual(analysis_helpers.fused_bicyclic_cores(benzene, fallback_largest=False), set())
        self.assertEqual(len(analysis_helpers.fused_bicyclic_cores(benzene, fallback_largest=True)), 1)
        anth_cores = analysis_helpers.fused_bicyclic_cores(anthracene, fallback_largest=False)
        self.assertEqual(len(anth_cores), 1)
        self.assertEqual(Chem.MolFromSmiles(next(iter(anth_cores))).GetNumHeavyAtoms(), 14)
        self.assertTrue(math.isfinite(analysis_helpers.clean_sa_raw(benzene, 10.0)))


class DiversityProfile(unittest.TestCase):
    @staticmethod
    def _frame(rows):
        return pd.DataFrame(
            [r for canonical, count, desired in rows for r in [(canonical, desired)] * count],
            columns=["Canonical", "Desired"],
        ).assign(Valid=1)

    def test_diversity_layers_pairwise_and_none_fps(self):
        uniform = diversity.ArmUniques(self._frame([(f"C{'C' * i}O", 1, 1) for i in range(10)]))
        self.assertAlmostEqual(diversity._entropy_shannon(uniform.counts), 10.0)
        repeated = diversity.ArmUniques(self._frame([("CCO", 5, 1), ("CCCO", 5, 0)]))
        self.assertAlmostEqual(diversity._entropy_shannon(repeated.counts), 2.0)

        hats = [f"c1ccc(C{'C' * i})cc1" for i in range(1, 6)]
        p_hats = diversity.arm_profile(diversity.ArmUniques(self._frame([(s, 1, 1) for s in hats])))
        self.assertEqual(p_hats["scaffolds"], 1)
        self.assertEqual(p_hats["scaffold_butina_desired"], 1)
        self.assertNotIn("internal_diversity", p_hats)
        self.assertNotIn("effective_desired_yield", p_hats)

        skeletons = ["c1ccccc1CC", "c1ccncc1CC", "c1ccc2ccccc2c1CC", "C1CCCCC1CC"]
        p_skel = diversity.arm_profile(
            diversity.ArmUniques(self._frame([(s, 1, 1) for s in skeletons]))
        )
        self.assertEqual(p_skel["scaffolds"], 4)
        self.assertEqual(p_skel["scaffold_butina_desired"], 4)
        # Benzene, pyridine, and cyclohexane collapse to 1 generic CSK; naphthalene stays distinct -> 2 CSKs.
        self.assertEqual(p_skel["csk_all"], 2)
        self.assertEqual(p_skel["csk_desired"], 2)
        self.assertAlmostEqual(p_skel["sed_murcko"], 1.0, places=4)
        self.assertAlmostEqual(p_skel["sed_csk"], 0.5, places=4)
        self.assertAlmostEqual(p_skel["sed_murcko_desired"], 1.0, places=4)
        self.assertAlmostEqual(p_skel["sed_csk_desired"], 0.5, places=4)

        # None fingerprint resilience on thumbnail projection
        fp_a = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccccc1"))
        fp_b = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccncc1CC"))
        fp_c = analysis_helpers.morgan_fp(Chem.MolFromSmiles("C1CCCCC1CO"))
        mixed = [None, fp_a, None, fp_b, fp_c]
        thumb = diversity._thumb_coordinates(
            types.SimpleNamespace(fingerprints=mixed, desired=[1, 0, 1, 1, 0]),
            types.SimpleNamespace(fingerprints=[fp_a], desired=[0]),
        )
        self.assertEqual(thumb["stop"]["desired"], [0, 1, 0])
        self.assertEqual(thumb["method"], "PCA (ECFP4)")

    def test_butina_invariants_diverse_leads_and_v3_upgrade(self):
        # 5 molecules: 2 close benzene/toluene homologs + 3 distinct scaffolds, mixed Desired flags
        rocs_col = "RDKit_Aggregate_4refs_TanimotoCombo"
        rows = [
            ("c1ccccc1C(=O)Nc1ccccc1", 1, 1, 1.40),
            ("c1ccccc1C(=O)Nc1ccc(C)cc1", 1, 1, 1.35),  # near sibling (Tc >= 0.40 with row 0)
            ("COc1ccc(C(=O)N2CCOCC2)cc1", 1, 1, 1.25),
            ("c1ccc2ccccc2c1C(=O)O", 1, 1, 1.15),
            ("c1ccncc1NC(=O)C1CCCCC1", 1, 0, 1.10),
        ]
        df = pd.DataFrame(rows, columns=["SMILES", "Valid", "Desired", rocs_col]).assign(
            Canonical=[Chem.MolToSmiles(Chem.MolFromSmiles(r[0])) for r in rows]
        )
        uniques = diversity.ArmUniques(df)
        b_arm = diversity._butina_for_arm(uniques)
        self.assertLessEqual(b_arm["butina_desired"], b_arm["butina_all"])
        self.assertLessEqual(b_arm["butina_all"], len(uniques))
        sc_summary, _ = scorecard.evaluate_arm("arm", df, return_clean_table=False)
        self.assertEqual(b_arm["butina_all"], sc_summary["butina_all"])
        self.assertEqual(b_arm["butina_desired"], sc_summary["butina_desired"])
        for key in ("scaffolds_desired", "csk_all", "csk_desired", "sed_murcko", "sed_csk", "sed_murcko_desired", "sed_csk_desired"):
            self.assertEqual(b_arm[key], sc_summary[key])
        from _david.code.rl.infra import butina as rl_butina
        rl_diag = rl_butina.final_arm_diagnostics(df, rocs_column=rocs_col)
        self.assertEqual(rl_diag["n_unique_csk"], b_arm["csk_all"])
        self.assertEqual(rl_diag["n_unique_desired_csk"], b_arm["csk_desired"])
        self.assertAlmostEqual(rl_diag["sed_murcko"], b_arm["sed_murcko"], places=4)
        self.assertAlmostEqual(rl_diag["sed_csk"], b_arm["sed_csk"], places=4)
        self.assertAlmostEqual(rl_diag["sed_murcko_desired"], b_arm["sed_murcko_desired"], places=4)
        self.assertAlmostEqual(rl_diag["sed_csk_desired"], b_arm["sed_csk_desired"], places=4)

        diverse_top = collapse._best_desired_molecules(df, rocs_col, 1.0, count=5)
        self.assertEqual(diverse_top[0], collapse._lead_molecule(df, rocs_col, 1.0))
        rocs_vals = [entry["rocs"] for entry in diverse_top]
        self.assertEqual(rocs_vals, sorted(rocs_vals, reverse=True))
        fps = [analysis_helpers.morgan_fp(Chem.MolFromSmiles(e["smiles"])) for e in diverse_top]
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                self.assertLess(DataStructs.TanimotoSimilarity(fps[i], fps[j]), 0.40)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_v3"
            (run_dir / "cache_stats").mkdir(parents=True)
            df.to_csv(run_dir / diversity.PRIOR_ARM, sep="\t", index=False)
            df.iloc[:4].to_csv(run_dir / diversity.STOP_ARM, sep="\t", index=False)
            v3_payload = {
                "version": 3,
                "sources": diversity._sources(run_dir),
                "arms": {
                    "prior": {"internal_diversity": 0.777, "circles_all": 999},
                    "stop": {"internal_diversity": 0.654, "circles_desired": 888},
                },
                "cross": {"novelty_rate": 0.5},
                "thumb": {"sentinel": 123},
            }
            (run_dir / "cache_stats" / "diversity.json").write_text(
                json.dumps(v3_payload), encoding="utf-8"
            )
            upgraded = diversity.ensure_profile(run_dir)
            self.assertIsNotNone(upgraded)
            self.assertEqual(upgraded["version"], diversity.DIVERSITY_VERSION)
            self.assertNotIn("internal_diversity", upgraded["arms"]["stop"])
            self.assertNotIn("cross", upgraded)
            self.assertEqual(upgraded["thumb"]["method"], "t-SNE (ECFP4 Tanimoto)")
            self.assertIsNotNone(upgraded["thumb"]["ref"])
            self.assertNotIn("sidechain_internal_diversity", upgraded["arms"]["stop"])
            self.assertNotIn("circles_all", upgraded["arms"]["prior"])
            self.assertNotIn("circles_desired", upgraded["arms"]["stop"])
            self.assertEqual(upgraded["arms"]["prior"]["butina_all"], b_arm["butina_all"])
            self.assertEqual(upgraded["arms"]["prior"]["butina_desired"], b_arm["butina_desired"])
            stop_b = diversity._butina_for_arm(diversity.ArmUniques(df.iloc[:4]))
            self.assertEqual(upgraded["arms"]["stop"]["butina_all"], stop_b["butina_all"])
            self.assertEqual(upgraded["arms"]["stop"]["butina_desired"], stop_b["butina_desired"])
            self.assertEqual(
                upgraded["arms"]["stop"]["butina_unfolded_desired"],
                stop_b["butina_unfolded_desired"],
            )
            self.assertEqual(
                upgraded["arms"]["stop"]["scaffold_butina_desired"],
                stop_b["scaffold_butina_desired"],
            )
            self.assertEqual(upgraded["arms"]["stop"]["csk_desired"], stop_b["csk_desired"])
            self.assertEqual(upgraded["arms"]["stop"]["sed_csk"], stop_b["sed_csk"])
            # v8 -> v9 in-place upgrade preserves existing Butina/thumb while adding CSK & SED fields.
            v8_payload = json.loads((run_dir / "cache_stats" / "diversity.json").read_text(encoding="utf-8"))
            v8_payload["version"] = 8
            for arm_key in ("prior", "stop"):
                for new_k in ("csk_all", "csk_desired", "sed_murcko", "sed_csk", "sed_murcko_desired", "sed_csk_desired"):
                    v8_payload["arms"][arm_key].pop(new_k, None)
            (run_dir / "cache_stats" / "diversity.json").write_text(json.dumps(v8_payload), encoding="utf-8")
            upgraded_v9 = diversity.ensure_profile(run_dir)
            self.assertEqual(upgraded_v9["version"], diversity.DIVERSITY_VERSION)
            self.assertEqual(upgraded_v9["arms"]["stop"]["csk_desired"], stop_b["csk_desired"])
            self.assertEqual(upgraded_v9["arms"]["stop"]["sed_murcko_desired"], stop_b["sed_murcko_desired"])

    def test_sparse_unfolded_butina_parity_scaffolds_and_v5_upgrade(self):
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.ML.Cluster import Butina

        smis = [
            "c1ccccc1C(=O)Nc1ccccc1",
            "c1ccccc1C(=O)Nc1ccc(C)cc1",
            "c1ccccc1C(=O)Nc1ccc(OC)cc1",
            "COc1ccc(C(=O)N2CCOCC2)cc1",
            "CCc1ccc(C(=O)N2CCOCC2)cc1",
            "c1ccc2ccccc2c1C(=O)O",
            "c1ccncc1NC(=O)C1CCCCC1",
            "c1ccc2[nH]ccc2c1CC(=O)N1CCN(C)CC1",
            "CCCCCC(=O)OCC",  # acyclic
        ]
        mols = [Chem.MolFromSmiles(s) for s in smis]
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        rd_fps = [gen.GetSparseFingerprint(m) for m in mols]
        key_sets = [metrics.sparse_morgan_keys(m) for m in mols]

        # 1. Exact bit-for-bit parity vs RDKit Butina.ClusterData(..., reordering=True) on SparseBitVect
        for thr in (0.30, 0.40):
            dists: list[float] = []
            for i in range(1, len(rd_fps)):
                sims = DataStructs.BulkTanimotoSimilarity(rd_fps[i], rd_fps[:i])
                dists.extend(1.0 - s for s in sims)
            rd_clusters = Butina.ClusterData(
                dists, len(rd_fps), 1.0 - thr, isDistData=True, reordering=True
            )
            res = metrics.butina_clusters_sparse_keys(
                [None, *key_sets, set()], sim_threshold=thr, chunk_size=3
            )
            shifted = tuple(tuple(idx - 1 for idx in cl) for cl in res["clusters"])
            self.assertEqual(shifted, rd_clusters)
            self.assertEqual(res["n_clusters"], len(rd_clusters))

        # 2. Disjoint-clique invariance: 3 disconnected cliques -> exact 3 clusters, 3 series, 0 singletons
        cliques = [
            {1, 2, 3, 4}, {1, 2, 3, 5}, {1, 2, 3, 6},      # clique A (pairwise Tc=3/5=0.60)
            {101, 102, 103, 104}, {101, 102, 103, 105},     # clique B
            {201, 202, 203, 204}, {201, 202, 203, 205},     # clique C
        ]
        c_res = metrics.butina_clusters_sparse_keys(cliques, sim_threshold=0.50)
        self.assertEqual(c_res["n_clusters"], 3)
        self.assertEqual(c_res["n_series"], 3)
        self.assertEqual(c_res["n_singletons"], 0)
        self.assertAlmostEqual(c_res["top1_share"], round(3 / 7, 4))

        # 3. #Scaf-Butina: R-group analogs share 1 Murcko scaffold; acyclic molecules excluded
        r_group_analogs = [
            "Fc1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
            "COc1ccc(C(=O)Nc2ccc(C(F)(F)F)cc2)cc1",
            "CCc1ccc(C(=O)Nc2ccc(N(C)C)cc2)cc1",
            "CCCCCC(=O)O",  # acyclic
            "CCCCCCCCN",    # acyclic
        ]
        sc_res = metrics.scaffold_butina_clusters(r_group_analogs, sim_threshold=0.40)
        self.assertEqual(sc_res["unique_scaffolds"], 1)
        self.assertEqual(sc_res["acyclic_count"], 2)
        self.assertEqual(sc_res["n_clusters"], 1)

        # 4. Incremental v5 -> v6 diversity cache upgrade preserves existing non-cluster fields and drops circles_*
        rocs_col = "RDKit_Aggregate_4refs_TanimotoCombo"
        df = pd.DataFrame(
            [(s, 1, 1 if i < 6 else 0, 1.4 - 0.05 * i) for i, s in enumerate(smis)],
            columns=["SMILES", "Valid", "Desired", rocs_col],
        ).assign(Canonical=[Chem.MolToSmiles(m) for m in mols])
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_v5"
            (run_dir / "cache_stats").mkdir(parents=True)
            df.to_csv(run_dir / diversity.PRIOR_ARM, sep="\t", index=False)
            df.iloc[:6].to_csv(run_dir / diversity.STOP_ARM, sep="\t", index=False)
            v5_payload = {
                "version": 5,
                "sources": diversity._sources(run_dir),
                "arms": {
                    "prior": {
                        "internal_diversity": 0.812,
                        "circles_all": 99,
                        "circles_desired": 88,
                        "scaffold_circles_desired": 44.0,
                    },
                    "stop": {
                        "internal_diversity": 0.701,
                        "circles_all": 77,
                        "circles_desired": 66,
                        "circles_unfolded_desired": 55.0,
                    },
                },
                "cross": {"novelty_rate": 0.4},
                "thumb": {"sentinel": 456},
            }
            (run_dir / "cache_stats" / "diversity.json").write_text(
                json.dumps(v5_payload), encoding="utf-8"
            )
            upgraded = diversity.ensure_profile(run_dir)
            self.assertIsNotNone(upgraded)
            self.assertEqual(upgraded["version"], diversity.DIVERSITY_VERSION)
            self.assertNotIn("internal_diversity", upgraded["arms"]["stop"])
            self.assertNotIn("cross", upgraded)
            self.assertEqual(upgraded["thumb"]["method"], "t-SNE (ECFP4 Tanimoto)")
            self.assertIsNotNone(upgraded["thumb"]["ref"])
            self.assertNotIn("sidechain_internal_diversity", upgraded["arms"]["stop"])
            self.assertNotIn("circles_desired", upgraded["arms"]["stop"])
            self.assertNotIn("circles_unfolded_desired", upgraded["arms"]["stop"])
            self.assertNotIn("scaffold_circles_desired", upgraded["arms"]["prior"])
            expected = diversity._butina_for_arm(diversity.ArmUniques(df.iloc[:6]))
            for k, v in expected.items():
                self.assertEqual(upgraded["arms"]["stop"][k], v)


class Tier1Scorecard(unittest.TestCase):
    def test_split_medchem_flags(self):
        fl_cat = metrics.medchem_flags(Chem.MolFromSmiles("Oc1ccc(C(=O)OCC)cc1O"))
        self.assertTrue(fl_cat["pains_b"] and fl_cat["pains_ab"] and fl_cat["catechol"] and fl_cat["ester"])
        fl_q = metrics.medchem_flags(Chem.MolFromSmiles("O=C1C=CC(=O)C=C1"))
        self.assertTrue(fl_q["pains_a"] and fl_q["pains_ab"])

        # 6,6-benzofused aliphatic C/N/O/S cores (aza-chromanes / Brancale-class NMNAT2 bioisosteres)
        for smi in (
            "COc1ccc(C2Oc3ccccc3CN2CC(O)c2ccc(O)cc2)cc1",  # B001 dihydrobenzoxazine
            "COc1ccc(C2Nc3ccccc3C(=O)N2NC(=O)c2ccc3c(c2)OCO3)cc1",  # dihydroquinazolinone
            "c1ccc2c(c1)CCCN2",  # Brancale Group 2 THQ
            "c1ccc2c(c1)OCCN2",  # Brancale Groups 3-4 benzomorpholine
            "COc1ccc2c(c1)NCC(c1ccccc1)N2",  # Brancale Group 5 THQX
        ):
            self.assertTrue(metrics.medchem_flags(Chem.MolFromSmiles(smi))["chromane_bioisostere"], smi)
        # Flat aromatic bicyclics and true non-lineage hops must stay False
        for smi in (
            "c1ccc2ccccc2c1",  # naphthalene
            "c1ccc2ncccc2c1",  # quinoline
            "O=c1ccc2ccccc2o1",  # coumarin
            "c1ccc2[nH]ncc2c1",  # indazole
            "COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1",  # urea hop
        ):
            self.assertFalse(metrics.medchem_flags(Chem.MolFromSmiles(smi))["chromane_bioisostere"], smi)

    def test_fast_pareto_3d_exact_hv_and_pooled_nds(self):
        rng = np.random.default_rng(999)
        pts = np.round(rng.uniform(0.0, 1.0, size=(120, 3)), 2)
        pts = np.vstack([pts, pts[:10], [[math.nan, 0.5, 0.5], [1.0, math.inf, 0.2]]])
        finite = np.all(np.isfinite(pts), axis=1)
        expected_fin = analysis_helpers.pareto_mask(pts[finite])
        actual = metrics.fast_pareto_mask_3d(pts)
        np.testing.assert_array_equal(actual[finite], expected_fin)
        self.assertFalse(actual[~finite].any())

        ranks = metrics.fast_pareto_ranks_3d(pts)
        self.assertTrue((ranks[~finite] == 0).all())
        for k in range(1, int(ranks.max()) + 1):
            rem = ranks >= k
            np.testing.assert_array_equal(ranks[rem] == k, analysis_helpers.pareto_mask(pts[rem]))

        self.assertAlmostEqual(
            metrics.exact_hv_3d(np.array([[0.5, 1.0, 1.0], [1.0, 0.5, 1.0], [0.4, 0.4, 0.9]])), 0.75
        )

    def test_evaluate_arm_gates_bootstrap_and_class_a_b_stage1(self):
        chromane_clone = "COc1ccc(C2(O)Oc3ccccc3CC2OC(=O)c2ccccc2)cc1"
        tetralin_clone = "COc1ccc(C2(NC(=O)C3CC(O)C(O)C3)CCc3ccccc3C2)cc1"
        aza_chromane = "COc1ccc(C2Oc3ccccc3CN2CC(O)c2ccc(O)cc2)cc1"
        brancale_bmorph = "O=C(c1ccccc1)N1CCOc2ccc(F)cc21"
        urea_hop = "COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1"
        urea_hop_analog = "COc1cccc(CN(C(=O)Nc2ccc(C)cc2)c2ccc(F)cc2)c1"
        morph_hop = "COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1"
        frame = pd.DataFrame(
            {
                "SMILES": [
                    chromane_clone,
                    tetralin_clone,
                    aza_chromane,
                    brancale_bmorph,
                    urea_hop,
                    urea_hop_analog,
                    morph_hop,
                ],
                "Valid": [1] * 7,
                "Desired": [1] * 7,
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.32, 1.18, 1.179, 1.15, 1.12, 1.05, 1.10],
                "SA_raw": [3.05, 3.52, 3.04, 2.50, 1.81, 1.95, 2.33],
                "QED": [0.70, 0.76, 0.70, 0.78, 0.70, 0.68, 0.83],
            }
        )
        summary, leads, clean_tbl = scorecard.evaluate_arm("hop_arm", frame, return_clean_table=True)
        self.assertEqual(summary["clean_hits"], 7)
        self.assertEqual(summary["bioisostere_hits"], 2)
        self.assertEqual(summary["true_hop_hits"], 5)
        self.assertEqual(summary["true_hop_series"], 4)
        # Full EGCG chromane-gallate stays Class A via MACCS/GenMurk;
        # clean 6,6-benzofused benzomorpholine is NOT excluded by SMARTS and stays Class B.
        chrom_row = clean_tbl[clean_tbl["Canonical"] == Chem.MolToSmiles(Chem.MolFromSmiles(chromane_clone))]
        self.assertEqual(list(chrom_row["hop_class"]), ["Class_A_Bioisostere"])
        bm_row = clean_tbl[clean_tbl["Canonical"] == Chem.MolToSmiles(Chem.MolFromSmiles(brancale_bmorph))]
        self.assertEqual(list(bm_row["hop_class"]), ["Class_B_True_Hop"])
        cents, clustered = scorecard.select_stage1_series(clean_tbl, cluster_sim=0.40)
        b_cents = cents[cents["hop_class"] == "Class_B_True_Hop"].reset_index(drop=True)
        self.assertEqual(len(b_cents), 4)
        self.assertEqual(len(clustered), 7)

        # Bootstrap sanity
        tbl_a = clean_tbl.assign(series_id=list(range(len(clean_tbl))), draw_count=10)
        tbl_b = clean_tbl.iloc[:1].assign(series_id=0, draw_count=10)
        ci_df, win_df = scorecard.bootstrap_finalist_wins(
            ["arm_a", "arm_b"], [100, 100], [tbl_a, tbl_b], n_boot=500, seed=7
        )
        self.assertGreater(float(ci_df.loc[0, "mean_boot_win_pct"]), 95.0)
        self.assertEqual(float(win_df.loc[0, "vs_arm_a"]), 50.0)

    def test_dual_mode_butina_member_promotion_and_waterfall_conservation(self):
        # Cluster 1: high-ROCS catechol (fails PAINS_B) + close clean O-methyl sibling (Tc >= 0.40) -> rescued!
        # Cluster 2: distinct clean benzamide -> centroid_clean
        # Cluster 3: standalone catechol with no clean sibling -> all_flagged
        dirty_cent = "Oc1cc(C(=O)Nc2ccc(F)cc2)ccc1O"
        clean_sib = "COc1cc(C(=O)Nc2ccc(F)cc2)ccc1OC"
        clean_other = "COc1ccc(C(=O)N2CCOCC2)cc1"
        dirty_solo = "Oc1ccc(CCc2ccncc2)cc1O"
        frame = pd.DataFrame(
            {
                "SMILES": [dirty_cent, clean_sib, clean_other, dirty_solo],
                "Valid": [1, 1, 1, 1],
                "Desired": [1, 1, 1, 1],
                "ROCS": [1.30, 1.20, 1.15, 1.10],
                "QED": [0.75, 0.85, 0.84, 0.72],
                "SA_raw": [2.2, 2.1, 1.9, 2.3],
            }
        )
        mode_a, mode_b, wf = scorecard.select_dual_mode_series(
            frame, cluster_sim=0.40, filter_profile="tiered"
        )
        self.assertEqual(len(mode_a), 4)
        n_a = int(mode_a["is_centroid"].sum())
        self.assertEqual(n_a, 3)
        statuses = mode_b["cluster_status"].value_counts().to_dict()
        self.assertEqual(statuses.get("centroid_clean"), 1)
        self.assertEqual(statuses.get("member_promoted"), 1)
        self.assertEqual(statuses.get("all_flagged"), 1)
        promoted = mode_b[mode_b["cluster_status"] == "member_promoted"].iloc[0]
        self.assertEqual(int(promoted["promoted_from_rank"]), 2)
        self.assertEqual(promoted["Canonical"], Chem.MolToSmiles(Chem.MolFromSmiles(clean_sib)))
        wf_map = dict(zip(wf["stage"], wf["count"], strict=True))
        self.assertEqual(
            wf_map["modeB_centroid_clean"]
            + wf_map["modeB_member_promoted"]
            + wf_map["modeB_all_flagged_clusters"],
            wf_map["modeA_unfiltered_clusters"],
        )

    def test_diversity_cli_single_run_profiles_only_target_and_writes_fresh_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = root / "20261214_0001_target"
            run_b = root / "20261214_0002_untouched"
            smiles = ["c1ccccc1O", "c1ccncc1O", "CC(=O)Nc1ccc(O)cc1", "c1ccc2ccccc2c1"]
            frame = pd.DataFrame(
                {
                    "SMILES": smiles,
                    "Canonical": [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles],
                    "Valid": [1] * len(smiles),
                    "Desired": [1, 1, 0, 1],
                    "RDKit_Aggregate_4refs_TanimotoCombo": [0.7, 0.6, 0.5, 0.4],
                }
            )
            for r in (run_a, run_b):
                r.mkdir(parents=True)
                frame.to_csv(r / "prior.tsv", sep="\t", index=False)
                frame.to_csv(r / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)

            rc = diversity.main(["--run", str(run_a)])
            self.assertEqual(rc, 0)
            cached = diversity.load_profile(run_a)
            self.assertIsNotNone(cached)
            self.assertEqual(cached["version"], diversity.DIVERSITY_VERSION)
            self.assertIn("butina_unfolded_all", cached["arms"]["stop"])
            self.assertIn("scaffold_butina_all", cached["arms"]["stop"])
            self.assertFalse((run_b / "cache_stats" / "diversity.json").exists())

    def test_dominated_volume_4d_exact_and_fast(self):
        import time

        # Exact inclusion-exclusion check on 3 non-dominated 4D boxes.
        pts = np.array(
            [
                [0.8, 0.5, 0.6, 1.0],
                [0.6, 0.9, 0.5, 1.0],
                [0.7, 0.7, 0.8, 0.5],
            ]
        )
        # Union of [0, p_i] via inclusion-exclusion over 3 boxes:
        def _box_vol(p):
            return float(np.prod(p))

        expected = (
            _box_vol(pts[0])
            + _box_vol(pts[1])
            + _box_vol(pts[2])
            - _box_vol(np.minimum(pts[0], pts[1]))
            - _box_vol(np.minimum(pts[0], pts[2]))
            - _box_vol(np.minimum(pts[1], pts[2]))
            + _box_vol(np.minimum(np.minimum(pts[0], pts[1]), pts[2]))
        )
        self.assertAlmostEqual(analysis_helpers.dominated_volume(pts), expected, places=9)

        # Must stay fast on 5,000 realistic 4D objective rows (flat-top 4th axis like Dissim2D).
        rng = np.random.default_rng(42)
        big = np.column_stack(
            [
                rng.uniform(0.1, 0.9, 5000),
                rng.uniform(0.3, 1.0, 5000),
                rng.uniform(0.2, 0.95, 5000),
                np.where(rng.random(5000) < 0.85, 1.0, rng.uniform(0.0, 1.0, 5000)),
            ]
        )
        t0 = time.perf_counter()
        vol = analysis_helpers.dominated_volume(big)
        dt = time.perf_counter() - t0
        self.assertGreater(vol, 0.0)
        self.assertLessEqual(vol, 1.0)
        self.assertLess(dt, 1.0)

    def test_collapse_curate_dual_tab_triple_distinct_and_meaningful_scaffolds(self):
        rocs_col = "RDKit_Aggregate_4refs_TanimotoCombo"
        # Include modified SA=1.0 (without SA_raw) to prove modified [0,1] SA is never misread as raw SA=1.0.
        rows = [
            # Dirty high-ROCS PAINS (rhodanine) -> blocked from best_clean, shown with flags in best_desired
            ("O=C1NC(=S)SC1=Cc1ccccc1", 1.55),
            # High-ROCS clean drug-like amide -> passes Gate-1
            ("Cc1cc(C(=O)NC(C)COc2cccnc2)no1", 1.50),
            # Clean Class A (full EGCG flavan-gallate skeleton: Murcko=1.0, GenMurk=1.0)
            ("O=C(OC1Cc2ccccc2OC1c1ccccc1)c1ccccc1", 1.45),
            # Clean Class B 6,6-benzofused benzomorpholine (must NOT be excluded by SMARTS)
            ("CC(=O)N1CCOc2ccc(F)cc21", 1.40),
            # Clean Class B scaffold 1 (two analogs sharing exact Murcko + GenMurcko -> 1 lead, 2 scaffold hits)
            ("Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1", 1.35),
            ("COc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1", 1.30),
            # Clean Class B scaffold 2 (distinct >=2-ring core)
            ("O=C(c1ccc2[nH]cnc2c1)N1CCOCC1", 1.25),
            # Clean Class B single-ring molecule (must NOT enter >=2-ring scaffolds_top)
            ("CC(=O)Nc1ccc(C)cc1", 1.20),
            # Acyclic molecule (rings=0 -> hop_class="N", must NOT be counted as Class B true hop!)
            ("CCCC(=O)NCC(=O)NC", 1.52),
        ]
        can = [Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True) for s, _ in rows]
        df = pd.DataFrame(
            {
                "SMILES": [s for s, _ in rows],
                "Canonical": can,
                "Valid": [1] * len(rows),
                "Desired": [1] * len(rows),
                rocs_col: [r for _, r in rows],
                "SA": [1.0] * len(rows),
            }
        )
        collapse._CURATE_MOL_CACHE.clear()
        res = collapse._curate_stop_arm(df, rocs_col, 1.0)

        mc = res["medchem"]
        self.assertEqual(mc["n_desired_unique"], len(rows))
        self.assertGreater(mc["sa_median"], 1.2)
        self.assertGreater(mc["pains_ab_pct"], 0.0)
        self.assertNotIn("rotb_gt3_pct", mc)

        # Dual-tab contract: best_clean has only Gate-1 clean leads, Class B prioritized ahead of Class A
        clean = res["best_clean"]
        raw = res["best_desired"]
        self.assertGreaterEqual(len(clean), 5)
        self.assertTrue(all(c["clean"] for c in clean))
        self.assertTrue(all(c["sa"] > 1.2 for c in clean))
        self.assertEqual(clean[0]["smiles"], can[1])
        self.assertEqual(clean[1]["smiles"], can[3])  # 6,6-benzofused THQX stays Class B!
        self.assertEqual(clean[1]["hop_class"], "B")
        self.assertEqual(clean[-1]["smiles"], can[2])  # full EGCG skeleton stays Class A
        self.assertEqual(clean[-1]["hop_class"], "A")
        # Duplicate GenMurcko analog (row 5) must be excluded from best_clean by triple distinctness
        clean_smiles = {c["smiles"] for c in clean}
        self.assertNotIn(can[0], clean_smiles)  # PAINS rhodanine still blocked from best_clean
        self.assertNotIn(can[8], clean_smiles)  # acyclic molecule (hop_class="N") never a Class B lead
        self.assertEqual(mc["true_hop_count"], 6)  # 9 rows minus PAINS (0), Class A (2), and acyclic (8)
        self.assertIn(can[4], clean_smiles)
        self.assertNotIn(can[5], clean_smiles)
        # Raw tab retains top dirty molecules with explicit filter-failure flags (and acyclic hop_class="N")
        self.assertEqual(raw[0]["smiles"], can[0])
        self.assertTrue(any(f in raw[0]["flags"] for f in ("PAINS", "BRENK")))
        raw_by_smi = {m["smiles"]: m for m in raw}
        self.assertIn(can[1], raw_by_smi)
        self.assertEqual(raw_by_smi[can[1]]["flags"], [])
        self.assertEqual(raw_by_smi[can[8]]["hop_class"], "N")

        # Meaningful scaffolds: excludes single-ring cores (rings < 2) and aggregates multi-hit series
        scafs = res["scaffolds_top"]
        self.assertTrue(all(s["rings"] >= 2 for s in scafs))
        scaf_hits = {s["best_mol_smiles"]: s["n_hits"] for s in scafs}
        self.assertEqual(scaf_hits.get(can[4]), 2)

    def test_cross_eval_dedup_resume_and_inflation_gap(self):
        smi_shared = Chem.MolToSmiles(Chem.MolFromSmiles("O=C(c1ccc2[nH]cnc2c1)N1CCOCC1"))
        smi_a = Chem.MolToSmiles(Chem.MolFromSmiles("Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1"))
        smi_b = Chem.MolToSmiles(Chem.MolFromSmiles("c1ccc2ccccc2c1C(=O)N1CCCCC1"))
        scan = {
            "runs": [
                {
                    "run": "20261214_0001_opt",
                    "verdict": "clean",
                    "axes": {"include_qed": True, "minimize": True, "scheme": "PRCD"},
                    "arms": {"stop": {"desired_ratio": 0.6}},
                    "medchem": {"clean_true_hop_butina": 200, "true_hop_rocs_max": 1.2},
                    "best_clean": [
                        {"smiles": smi_shared, "rocs": 1.20},
                        {"smiles": smi_a, "rocs": 1.10},
                    ],
                },
                {
                    "run": "20261214_0002_raw",
                    "verdict": "clean",
                    "axes": {"include_qed": True, "minimize": False, "scheme": "PRCD"},
                    "arms": {"stop": {"desired_ratio": 0.5}},
                    "medchem": {"clean_true_hop_butina": 180, "true_hop_rocs_max": 1.3},
                    "best_clean": [
                        {"smiles": smi_shared, "rocs": 1.40},
                        {"smiles": smi_b, "rocs": 1.30},
                    ],
                },
            ]
        }
        calls: list[list[str]] = []
        fixed_scores = {
            smi_shared: (1.10, 0.70, 0.40),
            smi_a: (1.05, 0.65, 0.40),
            smi_b: (0.95, 0.60, 0.35),
        }

        def _fake_scorer(batch: list[str]) -> dict[str, tuple[float, float, float]]:
            calls.append(list(batch))
            return {s: fixed_scores[s] for s in batch}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scan_path = tmp_dir / "collapse_scan.json"
            scan_path.write_text(json.dumps(scan), encoding="utf-8")

            runs_path, mols_path = cross_eval.evaluate_cross_3d(
                scan_path=scan_path,
                out_dir=tmp_dir,
                top_k=5,
                family="qed",
                score_smiles_fn=_fake_scorer,
            )
            # Shared molecule scored exactly once across the two runs
            scored_list = [s for batch in calls for s in batch]
            self.assertEqual(len(scored_list), 3)
            self.assertEqual(set(scored_list), {smi_shared, smi_a, smi_b})

            df_runs = pd.read_csv(runs_path, sep="\t").set_index("run")
            # Run raw: native mean = 1.35, common mean = (1.10+0.95)/2 = 1.025 -> gap = +0.325
            self.assertAlmostEqual(float(df_runs.loc["20261214_0002_raw", "common_rocs_mean"]), 1.025, places=4)
            self.assertAlmostEqual(float(df_runs.loc["20261214_0002_raw", "rocs_inflation_gap"]), 0.325, places=4)
            self.assertTrue(mols_path.is_file())

            # Second invocation must hit cross_eval_3d_mols.tsv cache with 0 scorer calls
            calls.clear()
            cross_eval.evaluate_cross_3d(
                scan_path=scan_path,
                out_dir=tmp_dir,
                top_k=5,
                family="qed",
                score_smiles_fn=_fake_scorer,
            )
            self.assertEqual(calls, [])

    def test_atlas_v2_render_payload_vocab_and_native_dialog(self):
        smi_a = Chem.MolToSmiles(Chem.MolFromSmiles("Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1"))
        scaf_a = "O=c1[nH]c(-c2ccccc2)nc2ccccc12"
        scan = {
            "generated": "2026-12-15 12:00:00",
            "roots": ["/tmp/test"],
            "since": "20261110",
            "counts": {"clean": 1},
            "totals": {"runs": 1, "complete": 1, "killed": 0, "rebuildable": 0, "frontier": 1},
            "runs": [
                {
                    "run": "20261215_0001_test",
                    "repo": "current",
                    "state": "complete",
                    "verdict": "clean",
                    "n_expected": 5000,
                    "flags": [],
                    "reasons": [],
                    "frontier": True,
                    "axes": {
                        "scheme": "PRTD",
                        "prtd_distance_metric": "mean",
                        "n_samples": 5000,
                        "epsilon": 0.1,
                        "minimize": True,
                        "reference_conformers": 4,
                        "max_conformers": 20,
                        "include_qed": True,
                        "color_ff": "fdef",
                        "beta": 0.2,
                        "dissim_fp": "murcko_ecfp4",
                    },
                    "arms": {
                        "stop": {"n": 5000, "desired_ratio": 0.62, "unique_ratio": 0.91, "valid_ratio": 0.99, "rocs_median": 0.95},
                        "prior": {"n": 5000, "desired_ratio": 0.13, "unique_ratio": 0.96, "valid_ratio": 0.99, "rocs_median": 0.72},
                    },
                    "chemistry": {"stop": {"hac_median": 24}, "prior": {"hac_median": 24}},
                    "medchem": {
                        "n_desired_unique": 500,
                        "clean_count": 400,
                        "clean_pct": 80.0,
                        "true_hop_count": 320,
                        "true_hop_pct": 64.0,
                        "class_a_count": 80,
                        "clean_true_hop_butina": 140,
                        "clean_meaningful_scaffolds": 90,
                        "wetlab_near_hits": 12,
                    },
                    "lead": {"smiles": smi_a, "rocs": 1.22, "qed": 0.85, "sa": 2.4, "hop_class": "B", "clean": True},
                    "best_clean": [{"smiles": smi_a, "rocs": 1.22, "qed": 0.85, "sa": 2.4, "hop_class": "B", "clean": True}],
                    "best_desired": [{"smiles": smi_a, "rocs": 1.22, "qed": 0.85, "sa": 2.4, "hop_class": "B", "clean": True, "flags": []}],
                    "scaffolds_top": [
                        {
                            "smiles": scaf_a,
                            "n_hits": 5,
                            "best_rocs": 1.22,
                            "med_qed": 0.85,
                            "med_sa": 2.4,
                            "hop_class": "B",
                            "egcg_murcko": 0.12,
                            "rings": 3,
                            "series_score": 1.54,
                            "best_mol_smiles": smi_a,
                            "best_mol_rocs": 1.22,
                        }
                    ],
                    "clean_scaf_bag": [[scaf_a, 5, 1.22, "B", smi_a, 3]],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "run": "20261215_0001_test",
                        "n_leads": 1,
                        "n_scored": 1,
                        "common_rocs_mean": 1.15,
                        "common_rocs_median": 1.15,
                        "common_rocs_max": 1.15,
                        "common_shape_med": 0.72,
                        "common_color_med": 0.43,
                        "native_rocs_mean": 1.22,
                        "rocs_inflation_gap": 0.07,
                        "ruler_spec": cross_eval.RULER_SPEC,
                    },
                    {
                        "run": "20261214_9999_stale_mmff",
                        "n_leads": 1,
                        "n_scored": 1,
                        "common_rocs_mean": 1.40,
                        "common_rocs_median": 1.40,
                        "common_rocs_max": 1.40,
                        "common_shape_med": 0.80,
                        "common_color_med": 0.60,
                        "native_rocs_mean": 1.45,
                        "rocs_inflation_gap": 0.05,
                        "ruler_spec": "MMFF94s_K4_C20_fdef_TanimotoCombo_1to1",
                    },
                ]
            ).to_csv(tmp_dir / "cross_eval_3d.tsv", sep="\t", index=False)
            pd.DataFrame(
                [
                    {
                        "canonical_smiles": smi_a,
                        "common_rocs": 1.15,
                        "common_shape": 0.72,
                        "common_color": 0.43,
                        "ruler_spec": cross_eval.RULER_SPEC,
                    },
                    {
                        "canonical_smiles": "CCO",
                        "common_rocs": 1.40,
                        "common_shape": 0.80,
                        "common_color": 0.60,
                        "ruler_spec": "MMFF94s_K4_C20_fdef_TanimotoCombo_1to1",
                    },
                ]
            ).to_csv(tmp_dir / "cross_eval_3d_mols.tsv", sep="\t", index=False)

            run_ce, mol_ce, ce_spec = atlas_v2._load_cross_eval(tmp_dir)
            self.assertEqual(ce_spec, cross_eval.RULER_SPEC)
            self.assertEqual(list(run_ce.keys()), ["20261215_0001_test"])
            self.assertEqual(list(mol_ce.keys()), [smi_a])

            payload = atlas_v2.tree_payload(scan, cross_eval_dir=tmp_dir)
            self.assertEqual(payload["scaffold_vocab"], [scaf_a])
            run_obj = payload["runs"][0]
            self.assertEqual(run_obj["scaf_bag"], [[0, 5, 1.22, 1]])
            self.assertEqual(run_obj["factors"]["n_samples"], "N=5,000")
            self.assertEqual(run_obj["factors"]["dissim"], "murcko_ecfp4 · β=0.2")
            self.assertAlmostEqual(run_obj["common_3d"]["common_rocs_mean"], 1.15)
            self.assertAlmostEqual(run_obj["best_clean"][0]["common_rocs"], 1.15)
            self.assertEqual(len(payload["campaign_scaffolds"]["consensus"]), 1)

            out_html = tmp_dir / "atlas.html"
            atlas_v2.render(payload, out_html)
            html = out_html.read_text(encoding="utf-8")
            self.assertIn('<dialog class="modal-dialog" id="run-dialog" closedby="any"', html)
            self.assertIn('id="view-meeting"', html)
            self.assertIn('id="view-models"', html)
            self.assertIn('id="scatter-3d-canvas"', html)
            self.assertIn('id="view-trends"', html)
            self.assertIn('main_3d_rocs', html)
            self.assertIn('main_3d_rocs_gain', html)
            self.assertIn('role="tablist"', html)
            self.assertIn('hidden="until-found"', html)
            self.assertIn(smi_a, payload["svgs"])
            self.assertIn(scaf_a, payload["svgs"])
            gz_match = re.search(
                r'<script id="atlas-svgs-gz" type="text/plain">(.*?)</script>', html, re.S
            )
            self.assertIsNotNone(gz_match)
            decoded_svgs = json.loads(
                gzip.decompress(base64.b64decode(gz_match.group(1).strip())).decode("utf-8")
            )
            self.assertEqual(decoded_svgs, payload["svgs"])

            if shutil.which("node"):
                scripts = re.findall(
                    r'<script(?![^>]*type="(?:application/json|text/plain)")[^>]*>(.*?)</script>',
                    html,
                    re.S,
                )
                self.assertEqual(len(scripts), 1)
                js_source = scripts[0]
                for retired in (
                    "internal_diversity",
                    "scaffold_internal_diversity",
                    "sidechain_internal_diversity",
                    "novelty_rate",
                    "prior_echo_rate",
                    "effective_desired_yield",
                    "nn_sim_p50",
                    "near_dup_rate",
                    "series_score",
                    "clean_true_hop_butina",
                    "wetlab_near_hits",
                ):
                    self.assertNotIn(retired, js_source)
                js_path = tmp_dir / "atlas.js"
                js_path.write_text(js_source, encoding="utf-8")
                proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_rdkit_fused_cores_replacecore_sidechains_and_unified_hop_class(self):
        # 1. Exocyclic-carbonyl heterocycles and N-linked rings must yield 100% parseable SMILES.
        for smi, expected_core in [
            ("O=c1ccc2ccccc2o1", "O=c1ccc2ccccc2o1"),  # coumarin
            ("Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1", "O=c1[nH]cnc2ccccc12"),  # quinazolinone
            ("c1ccc2c(c1)ncn2Cc1ccccc1", "c1ccc2[nH]cnc2c1"),  # N-benzylbenzimidazole
        ]:
            cores = analysis_helpers.fused_bicyclic_cores(Chem.MolFromSmiles(smi))
            self.assertIn(expected_core, cores)
            for c in cores:
                self.assertIsNotNone(Chem.MolFromSmiles(c), c)

        # 2. Unified classify_egcg_hop agrees identically across collapse & scorecard,
        #    and QED_raw overrides modified ClippedScore QED for Gate-1 Clean evaluation.
        rocs_col = "RDKit_Aggregate_4refs_TanimotoCombo"
        rows = [
            ("O=C(OC1Cc2ccccc2OC1c1ccccc1)c1ccccc1", 1.35, 0.4286, 0.50),  # Class A, raw QED=0.50
            ("O=C(c1ccccc1)N1CCOc2ccc(F)cc21", 1.25, 0.4286, 0.50),  # Class B, raw QED=0.50
            ("CCCC(=O)NCC(=O)NC", 1.20, 0.4286, 0.50),  # Class N (acyclic), raw QED=0.50
        ]
        df = pd.DataFrame(
            {
                "SMILES": [r[0] for r in rows],
                "Canonical": [Chem.MolToSmiles(Chem.MolFromSmiles(r[0])) for r in rows],
                "Valid": [1, 1, 1],
                "Desired": [1, 1, 1],
                rocs_col: [r[1] for r in rows],
                "QED": [r[2] for r in rows],  # modified ClippedScore (< 0.50)
                "QED_raw": [r[3] for r in rows],  # raw Bickerton QED (== 0.50 -> passes!)
                "SA_raw": [2.8, 2.5, 2.2],
            }
        )
        collapse._CURATE_MOL_CACHE.clear()
        col_res = collapse._curate_stop_arm(df, rocs_col, 1.0)["medchem"]
        sc_sum, _ = scorecard.evaluate_arm("unified", df, return_clean_table=False)
        self.assertEqual(col_res["clean_count"], 3)
        self.assertEqual(sc_sum["clean_hits"], 3)
        self.assertEqual(col_res["class_a_count"], sc_sum["bioisostere_hits"])
        self.assertEqual(col_res["true_hop_count"], sc_sum["true_hop_hits"])
        self.assertEqual(sc_sum["acyclic_clean_hits"], 1)

    def test_4d_pareto_hv_collapse_verdicts_diversity_maxmin_and_medchem_audit(self):
        # 1. Exact 4D hypervolume & NDS ranks (tie-preserving).
        pts4 = np.array(
            [
                [1.0, 0.5, 0.5, 0.5],
                [1.0, 0.5, 0.5, 0.5],
                [0.5, 1.0, 0.5, 0.5],
                [0.2, 0.2, 0.2, 0.2],
            ],
            dtype=float,
        )
        self.assertAlmostEqual(metrics.exact_hv(pts4), 0.1875, places=5)
        self.assertEqual(metrics.pareto_ranks(pts4).tolist(), [1, 1, 1, 2])

        # 2. collapse.verdict() promotes fragment_drift and scaffold_lock out of "clean".
        stop_ok = {
            "n": 5000,
            "unique_ratio": 0.85,
            "top10_share": 0.05,
            "valid_ratio": 0.98,
            "desired_ratio": 0.40,
        }
        prior_ok = {
            "n": 5000,
            "unique_ratio": 0.99,
            "top10_share": 0.01,
            "valid_ratio": 0.99,
            "desired_ratio": 0.05,
        }
        v_frag = collapse.verdict(
            stop_ok, prior_ok, {"hac_median": 12.0, "scaffold_top": 0.10}, {"hac_median": 25.0}, 5000
        )
        self.assertIn("fragment_drift", v_frag["flags"])
        self.assertEqual(v_frag["label"], "concentrated")

        v_scaf = collapse.verdict(
            stop_ok, prior_ok, {"hac_median": 24.0, "scaffold_top": 0.65}, {"hac_median": 25.0}, 5000
        )
        self.assertIn("scaffold_lock", v_scaf["flags"])
        self.assertEqual(v_scaf["label"], "concentrated")

        # 3. MaxMinPicker + PCA-initialized precomputed t-SNE produces finite coordinates.
        smis = [
            "c1ccccc1C(=O)Nc1ccccc1",
            "COc1ccc(C(=O)N2CCOCC2)cc1",
            "c1ccc2ccccc2c1C(=O)O",
            "c1ccncc1NC(=O)C1CCCCC1",
            "c1ccc2[nH]ccc2c1CC(=O)N1CCN(C)CC1",
            "Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1",
            "Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2",
            "O=c1ccc2ccccc2o1",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "CC(=O)Nc1ccc(O)cc1",
            "O=C(O)c1ccccc1O",
        ]
        df_arm = pd.DataFrame(
            {
                "Canonical": [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smis],
                "Valid": [1] * len(smis),
                "Desired": [1] * 6 + [0] * 6,
            }
        )
        u_stop = diversity.ArmUniques(df_arm.iloc[:8])
        u_prior = diversity.ArmUniques(df_arm)
        thumb = diversity._thumb_coordinates(u_stop, u_prior)
        self.assertIsNotNone(thumb)
        self.assertEqual(thumb["method"], "t-SNE (ECFP4 Tanimoto)")
        self.assertEqual(len(thumb["stop"]["x"]), 8)
        self.assertTrue(all(math.isfinite(v) for v in thumb["stop"]["x"] + thumb["stop"]["y"]))

        # 4. Extended medchem audit returns NIBR, CommonAlerts, Bredt, ring_infraction, and SPS.
        aud = scorecard.audit_medchem_catalogs(
            ["c1ccc2c(c1)NCCC2", "C1=C2CCC1CC2"], use_medchem_pkg=True
        )
        for col in ("nibr_pass", "common_alerts_pass", "bredt_pass", "ring_infraction_pass", "sps"):
            self.assertIn(col, aud.columns)
        self.assertTrue(bool(aud.loc[0, "bredt_pass"]))
        self.assertFalse(bool(aud.loc[1, "bredt_pass"]))
        self.assertGreater(float(aud.loc[0, "sps"]), 10.0)

    def test_metacentrum_per_run_collapse_and_scorecard_caches_survive_rsync_mtime_truncation(self):
        rocs_col = "RDKit_Aggregate_4refs_TanimotoCombo"
        smis = [
            "O=C(c1ccccc1)N1CCOc2ccc(F)cc21",
            "Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2",
            "Cc1ccc(-c2nc3ccccc3c(=O)[nH]2)cc1",
            "COc1ccc(C(=O)N2CCOCC2)cc1",
        ]
        mols = [Chem.MolFromSmiles(s) for s in smis]
        arm_df = pd.DataFrame(
            {
                "SMILES": smis,
                "Canonical": [Chem.MolToSmiles(m) for m in mols],
                "Valid": [1, 1, 1, 1],
                "Desired": [1, 1, 1, 1],
                rocs_col: [0.72, 0.68, 0.65, 0.62],
                "ShapeTanimoto": [0.80, 0.76, 0.72, 0.70],
                "ColorTanimoto": [0.64, 0.60, 0.58, 0.54],
                "SA_raw": [2.4, 2.7, 2.3, 2.1],
                "QED_raw": [0.78, 0.80, 0.74, 0.82],
            }
        )
        cfg = {"scheme": "PRCD", "include_qed": True, "n_final": 4, "rocs_reward_scale": 2.0}
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261224_1200_cache_hit_test"
            run_dir.mkdir(parents=True)
            (run_dir / "config.json").write_text(json.dumps(cfg))
            (run_dir / "manifest.json").write_text(json.dumps({"state": "complete", "config": cfg}))
            arm_df.to_csv(run_dir / "prior.tsv", sep="\t", index=False)
            arm_df.to_csv(run_dir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)

            # 1. Pre-compute collapse_run.json and scorecard_arm.json via single-run CLI.
            self.assertEqual(collapse.main(["--run", str(run_dir)]), 0)
            self.assertEqual(scorecard.main(["--run", str(run_dir)]), 0)
            self.assertTrue((run_dir / "cache_stats" / "collapse_run.json").is_file())
            self.assertTrue((run_dir / "cache_stats" / "scorecard_arm.json").is_file())

            # 2. Simulate rsync -azu truncating sub-second mtime_ns to integer seconds.
            for fname in ("manifest.json", "config.json", "prior.tsv", "final_desired_ratio_at_stop.tsv"):
                p = run_dir / fname
                sec = int(p.stat().st_mtime)
                os.utime(p, ns=(sec * 1_000_000_000, sec * 1_000_000_000))

            # Both caches must HIT without recomputing!
            cached_col = collapse._load_collapse_cache(run_dir)
            self.assertIsNotNone(cached_col)
            self.assertEqual(cached_col["run"], run_dir.name)

            live_sum, live_leads, live_clean = scorecard.evaluate_arm(
                run_dir.name, arm_df, config=cfg, prior=arm_df, return_clean_table=True
            )
            cached_sum, cached_leads, cached_clean = scorecard.ensure_run_scorecard_cache(
                run_dir, silly_ref_path=None, force=True
            )
            # Re-truncate and confirm warm load hits identically and preserves boolean chromane dtype.
            reloaded_sum, reloaded_leads, reloaded_clean = scorecard.ensure_run_scorecard_cache(
                run_dir, silly_ref_path=None, force=False
            )
            self.assertEqual(reloaded_sum["clean_hits"], live_sum["clean_hits"])
            self.assertEqual(reloaded_sum["clean_hit_series"], live_sum["clean_hit_series"])
            self.assertEqual(reloaded_sum["hv_3d_clean"], live_sum["hv_3d_clean"])
            self.assertEqual(len(reloaded_leads), len(live_leads))
            self.assertEqual(len(reloaded_clean), len(live_clean))
            if "chromane" in reloaded_clean.columns:
                self.assertEqual(reloaded_clean["chromane"].dtype, bool)

    def test_silly_walks_diagnostic_only_default_and_matched_sample_sed(self):
        """Regression guard for W-02 (silly_walks advisory by default) and W-10 (Fil 2026 matched-N SED)."""
        df = pd.DataFrame(
            {
                "SMILES": ["c1ccc(CCc2ccncc2)cc1", "COc1ccc(C(=O)N2CCOCC2)cc1"],
                "Valid": [1, 1],
                "Desired": [1, 1],
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.10, 1.05],
                "SA_raw": [2.2, 2.0],
                "QED": [0.78, 0.82],
            }
        )
        # Disjoint known_ecfp4_keys forces 100% alien bits; default keeps silly_walks diagnostic-only.
        disjoint_keys: frozenset[int] = frozenset({-1})
        s_diag, _ = scorecard.evaluate_arm("diag", df, known_ecfp4_keys=disjoint_keys)
        self.assertEqual(s_diag["silly_walks_pct"], 100.0)
        self.assertEqual(s_diag["clean_hits"], 2)
        # Opt-in legacy mode still enforces the hard silly_gate when explicitly requested.
        s_hard, _ = scorecard.evaluate_arm("hard", df, known_ecfp4_keys=disjoint_keys, silly_as_hard_gate=True)
        self.assertEqual(s_hard["clean_hits"], 0)

        # Matched-sample SED determinism & under-budget guard
        scafs = ["c1ccccc1", "c1ccncc1", "c1ccc2ccccc2c1", "c1ccccc1", "c1ccoc1"]
        m1 = diversity.matched_sample_sed(scafs, target_n=4, seed=42)
        m2 = diversity.matched_sample_sed(scafs, target_n=4, seed=42)
        self.assertEqual(m1, m2)
        self.assertIsNotNone(m1["sed_murcko_matched"])
        under = diversity.matched_sample_sed(scafs, target_n=10, seed=42)
        self.assertIsNone(under["sed_murcko_matched"])

    def test_conformer_prebench_attempt_indexed_pruning_parity_and_prior_filter(self):
        """High-signal invariant: attempt-indexed 0.5 A pruning reproduces EmbedMultipleConfs across C."""
        from rdkit.Chem import AllChem, rdMolAlign

        from _david.code.analysis import conformer_prebench as prebench

        smi = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1"
        mol_all = Chem.AddHs(Chem.MolFromSmiles(smi))
        p_all = AllChem.ETKDGv3()
        p_all.randomSeed = 0xC0FFEE
        p_all.numThreads = 1
        p_all.pruneRmsThresh = -1.0
        cids_all = list(AllChem.EmbedMultipleConfs(mol_all, numConfs=15, params=p_all))
        heavy_all = Chem.RemoveHs(mol_all)
        kept: list[int] = []
        iso_entries: list[tuple[int, list[float]]] = []
        for attempt_idx, cid in enumerate(cids_all):
            if all(
                float(rdMolAlign.GetBestRMS(heavy_all, heavy_all, prbId=cid, refId=prev)) >= 0.5
                for prev in kept
            ):
                kept.append(cid)
                iso_entries.append((attempt_idx, [0.5 + 0.01 * attempt_idx, 0.8 + 0.01 * attempt_idx]))

        for c_budget in (1, 3, 8, 15):
            mol_c = Chem.AddHs(Chem.MolFromSmiles(smi))
            p_c = AllChem.ETKDGv3()
            p_c.randomSeed = 0xC0FFEE
            p_c.numThreads = 1
            p_c.pruneRmsThresh = 0.5
            AllChem.EmbedMultipleConfs(mol_c, numConfs=c_budget, params=p_c)
            best_k1, n_surv = prebench.evaluate_record_at(
                [iso_entries], k_ref=1, c_budget=c_budget, max_isomers=4, equalize=False
            )
            best_k2, _ = prebench.evaluate_record_at(
                [iso_entries], k_ref=2, c_budget=c_budget, max_isomers=4, equalize=False
            )
            self.assertEqual(n_surv, mol_c.GetNumConformers())
            self.assertGreater(best_k2, best_k1)

        # Equalized vs per-isomer budget split across 2 isomers
        two_isos = [
            [(0, [1.0]), (1, [1.1]), (2, [1.5]), (3, [1.9])],
            [(0, [1.2]), (1, [1.3]), (2, [1.7]), (3, [1.8])],
        ]
        score_per_iso, n_per_iso = prebench.evaluate_record_at(
            two_isos, k_ref=1, c_budget=4, max_isomers=4, equalize=False
        )
        score_eq, n_eq = prebench.evaluate_record_at(
            two_isos, k_ref=1, c_budget=4, max_isomers=4, equalize=True
        )
        self.assertEqual((score_per_iso, n_per_iso), (1.9, 8))
        self.assertEqual((score_eq, n_eq), (1.3, 4))

    def test_populated_maxmin_excludes_singletons_and_enrichment_tie_safety(self):
        """High-signal invariants: Populated-Basin MaxMin drops 0.4% singletons; Mode-2 AUC/EF/F1 are tie-safe."""
        from _david.code.analysis import conformer_prebench as prebench

        # 1. Populated-Basin MaxMin must ignore size-1/size-2 outliers even when ComboT=0.0 to seed #0
        clusters = [
            list(range(80)),          # #0: 32%
            list(range(80, 155)),     # #1: 30%
            list(range(155, 195)),    # #2: 16%
            list(range(195, 225)),    # #3: 12%
            list(range(225, 246)),    # #4: 8.4%
            [246, 247],               # #5: 0.8% noise
            [248],                    # #6: 0.4% singleton
            [249],                    # #7: 0.4% singleton
        ]
        c_mat = np.full((8, 8), 0.9, dtype=float)
        np.fill_diagonal(c_mat, 2.0)
        # Make outliers #5, #6, #7 maximally dissimilar (0.0) to #0..#4; #3 most dissimilar among real basins
        c_mat[:, 5:] = 0.0
        c_mat[5:, :] = 0.0
        c_mat[0, 3] = c_mat[3, 0] = 0.2
        chosen = prebench.select_populated_maxmin_clusters(
            clusters, pool_size=250, k_max=4, combo_matrix=c_mat
        )
        self.assertEqual(chosen[0], 0)
        self.assertEqual(chosen[1], 3)
        self.assertTrue(all(cid < 5 for cid in chosen), f"Selected noise cluster(s): {chosen}")

        # 2. Exact tie-safe enrichment metrics (ROC-AUC, EF1%, EF5%, Max F1)
        m_perfect = prebench.enrichment_metrics([0.9, 0.8, 0.7], [0.4, 0.3, 0.2, 0.1])
        self.assertEqual(m_perfect["roc_auc"], 1.0)
        self.assertEqual(m_perfect["max_f1"], 1.0)

        m_tied = prebench.enrichment_metrics([0.5, 0.5, 0.5], [0.5] * 97)
        self.assertEqual(m_tied["roc_auc"], 0.5)
        self.assertAlmostEqual(m_tied["ef1"], 1.0, places=3)
        self.assertAlmostEqual(m_tied["ef5"], 1.0, places=3)

        # Partial tie: 1 active above, 1 active tied with 1 decoy -> AUC = (1*2 + 0.5) / 4 = 0.625?
        # Actives=[0.9, 0.5], Decoys=[0.8, 0.5]: 0.9 beats both (2.0), 0.5 ties 0.5 (0.5) -> 2.5 / 4 = 0.625
        m_partial = prebench.enrichment_metrics([0.9, 0.5], [0.8, 0.5])
        self.assertAlmostEqual(m_partial["roc_auc"], 0.625, places=4)


if __name__ == "__main__":
    unittest.main()
