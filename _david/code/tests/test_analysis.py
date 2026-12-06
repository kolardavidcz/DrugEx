"""Unit tests for post-hoc analysis (``_david.code.analysis``) and completed micro-studies."""

from __future__ import annotations

import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.analysis import (
    _helpers as analysis_helpers,
)
from _david.code.analysis import (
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
        self.assertEqual(p_hats["scaffold_internal_diversity"], 0.0)
        self.assertGreater(p_hats["sidechain_internal_diversity"], 0.0)

        skeletons = ["c1ccccc1CC", "c1ccncc1CC", "c1ccc2ccccc2c1CC", "C1CCCCC1CC"]
        p_skel = diversity.arm_profile(
            diversity.ArmUniques(self._frame([(s, 1, 1) for s in skeletons]))
        )
        self.assertEqual(p_skel["scaffolds"], 4)
        self.assertGreater(p_skel["scaffold_internal_diversity"], 0.0)
        self.assertEqual(p_skel["sidechain_internal_diversity"], 0.0)

        # Pairwise + None fingerprint resilience
        fp_a = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccccc1"))
        fp_b = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccncc1CC"))
        fp_c = analysis_helpers.morgan_fp(Chem.MolFromSmiles("C1CCCCC1CO"))
        mixed = [None, fp_a, None, fp_b, fp_c]
        self.assertEqual(diversity._pairwise_profile(mixed), diversity._pairwise_profile([fp_a, fp_b, fp_c]))
        thumb = diversity._thumb_coordinates(
            types.SimpleNamespace(fingerprints=mixed, desired=[1, 0, 1, 1, 0]),
            types.SimpleNamespace(fingerprints=[fp_a], desired=[0]),
        )
        self.assertEqual(thumb["stop"]["desired"], [0, 1, 0])


class Tier1Scorecard(unittest.TestCase):
    def test_split_medchem_flags_and_consecutive_rotb(self):
        fl_cat = metrics.medchem_flags(Chem.MolFromSmiles("Oc1ccc(C(=O)OCC)cc1O"))
        self.assertTrue(fl_cat["pains_b"] and fl_cat["pains_ab"] and fl_cat["catechol"] and fl_cat["ester"])
        fl_q = metrics.medchem_flags(Chem.MolFromSmiles("O=C1C=CC(=O)C=C1"))
        self.assertTrue(fl_q["pains_a"] and fl_q["pains_ab"])
        self.assertEqual(metrics.max_consecutive_rotatable_bonds(Chem.MolFromSmiles("CCCCCC(=O)NC1CCCCC1")), 4)
        self.assertEqual(metrics.max_consecutive_rotatable_bonds(Chem.MolFromSmiles("c1ccc2ccccc2c1")), 0)
        self.assertEqual(metrics.max_consecutive_rotatable_bonds(Chem.MolFromSmiles("CCC(CC)(CC)CC")), 2)
        self.assertEqual(
            metrics.max_consecutive_rotatable_bonds(Chem.MolFromSmiles("O=C(NCc1ccccc1)c1ccccc1")), 2
        )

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
        urea_hop = "COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1"
        urea_hop_analog = "COc1cccc(CN(C(=O)Nc2ccc(C)cc2)c2ccc(F)cc2)c1"
        morph_hop = "COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1"
        frame = pd.DataFrame(
            {
                "SMILES": [chromane_clone, tetralin_clone, aza_chromane, urea_hop, urea_hop_analog, morph_hop],
                "Valid": [1] * 6,
                "Desired": [1] * 6,
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.32, 1.18, 1.179, 1.12, 1.05, 1.10],
                "SA_raw": [3.05, 3.52, 3.04, 1.81, 1.95, 2.33],
                "QED": [0.70, 0.76, 0.70, 0.70, 0.68, 0.83],
            }
        )
        summary, leads, clean_tbl = scorecard.evaluate_arm("hop_arm", frame, return_clean_table=True)
        self.assertEqual(summary["clean_hits"], 6)
        self.assertEqual(summary["bioisostere_hits"], 3)
        self.assertEqual(summary["true_hop_hits"], 3)
        self.assertEqual(summary["true_hop_series"], 2)
        aza_row = clean_tbl[clean_tbl["Canonical"] == Chem.MolToSmiles(Chem.MolFromSmiles(aza_chromane))]
        self.assertEqual(list(aza_row["hop_class"]), ["Class_A_Bioisostere"])
        cents, clustered = scorecard.select_stage1_series(clean_tbl, cluster_sim=0.40)
        b_cents = cents[cents["hop_class"] == "Class_B_True_Hop"].reset_index(drop=True)
        self.assertEqual(len(b_cents), 2)
        self.assertEqual(len(clustered), 6)

        # Bootstrap sanity
        tbl_a = clean_tbl.assign(series_id=list(range(len(clean_tbl))), draw_count=10)
        tbl_b = clean_tbl.iloc[:1].assign(series_id=0, draw_count=10)
        ci_df, win_df = scorecard.bootstrap_finalist_wins(
            ["arm_a", "arm_b"], [100, 100], [tbl_a, tbl_b], n_boot=500, seed=7
        )
        self.assertGreater(float(ci_df.loc[0, "mean_boot_win_pct"]), 95.0)
        self.assertEqual(float(win_df.loc[0, "vs_arm_a"]), 50.0)


if __name__ == "__main__":
    unittest.main()
