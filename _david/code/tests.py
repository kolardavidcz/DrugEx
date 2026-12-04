"""Behavioural tests: each pins a decision that was argued about, not a line of code."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import types
import unittest
import warnings
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from _david.code import run as runner
from _david.code.analysis import _helpers as analysis_helpers
from _david.code.analysis import atlas_v2, collapse, diversity, figures, scorecard
from _david.code.analysis import report as analysis
from _david.code.analysis.micro_studies.basin import study as basin_study
from _david.code.config import PROJECT_ROOT, SCHEMES, Config
from _david.code.metacentrum import campaign, memreport, monitor, queues
from _david.code.metacentrum import job as job_module
from _david.code.metacentrum import submit as submit_module
from _david.code.metacentrum.submit import Job
from _david.code.reconstruct import provenance
from _david.code.run import (
    arm_is_complete,
    config_from_args,
    incomplete_arms,
    recorded_arm_size,
    write_arm,
)
from _david.code.scorers import conformers, prior_cache, rocs, rocs_basin_tmp
from _david.code.scorers import objectives as scorers
from _david.code.scorers import utils as scorer_utils
from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import ParetoCrowdingDistance, WeightedSum
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import FAILURE_VALUES, Property

# PyTorch/OpenMP threads make os.fork() deadlock-prone inside the unittest process.
os.environ.setdefault("DRUGEX_MP_CONTEXT", "spawn")


def small(**changes) -> Config:
    cheap = {
        "max_conformers": 2,
        "max_isomers": 1,
        "reference_attempts": 4,
        "reference_conformers": 2,
        "n_jobs": 1,
    }
    return replace(Config(), **{**cheap, **changes})


class FailureValues(unittest.TestCase):

    def test_sa_failure_is_the_worst_value_not_the_best(self):
        mols = [Chem.MolFromSmiles("CCO"), None]
        raw = Property("SA").getScores(mols)
        self.assertAlmostEqual(raw[1], 10.0, msg="an unscorable SA must sit at the worst value")
        reward = Property("SA", modifier=ClippedScore(lower_x=5.0, upper_x=3.0))(mols)
        self.assertAlmostEqual(reward[1], 0.0, msg="the descending modifier must map it to 0")
        self.assertGreater(reward[0], reward[1], "ethanol must beat an unscorable molecule")

    def test_upward_properties_keep_zero_on_failure(self):
        for prop in ("QED", "MW", "logP"):
            self.assertEqual(FAILURE_VALUES.get(prop, 0.0), 0.0, prop)
            self.assertAlmostEqual(Property(prop).getScores([None])[0], 0.0, msg=prop)

    def test_unparameterized_energy_sorts_last_not_first(self):
        with patch.object(conformers, "_force_field", return_value=None):
            self.assertEqual(
                conformers.single_point_energy(Chem.MolFromSmiles("CCO"), small()), math.inf
            )

    def test_non_finite_energy_sorts_last(self):
        class NaNField:
            def CalcEnergy(self):
                return float("nan")

        with patch.object(conformers, "_force_field", return_value=NaNField()):
            self.assertEqual(
                conformers.single_point_energy(Chem.MolFromSmiles("CCO"), small()), math.inf
            )


class Thresholds(unittest.TestCase):
    def test_pareto_reward_ignores_thresholds(self):
        scheme = ParetoCrowdingDistance()
        values = np.array([[0.9, 0.2], [0.2, 0.9], [0.5, 0.5]])
        loose = scheme(["C", "CC", "CCC"], values, [0.0, 0.0])
        tight = scheme(["C", "CC", "CCC"], values, [9.9, 9.9])
        np.testing.assert_allclose(loose, tight)

    def test_invalid_rows_are_never_desired(self):
        frame = pd.DataFrame({"Valid": [1, 0], "ROCS": [0.5, 0.0], "SA": [0.5, 0.0]})
        marked = scorers.mark_desired(frame, ["ROCS", "SA"], [0.0, 0.0])
        self.assertEqual(marked["Desired"].tolist(), [1, 0])

    @staticmethod
    def _calibrate(cfg, frame, smiles):
        with (
            patch.object(DrugExEnvironment, "getScores", return_value=frame),
            patch.object(DrugExEnvironment, "getScorerKeys", return_value=["A", "B"]),
        ):
            return scorers.calibrate_thresholds(cfg, [None, None], smiles)

    def test_fixed_thresholds_bypass_the_percentile(self):
        frame = pd.DataFrame({"Valid": [1, 1], "A": [0.1, 2.0], "B": [0.1, 0.9]})
        thresholds, _ = self._calibrate(small(fixed_thresholds=(1.5, 0.25)), frame, ["C", "CC"])
        self.assertEqual(thresholds, [1.5, 0.25])

    def test_fixed_thresholds_must_match_the_objective_count(self):
        frame = pd.DataFrame({"Valid": [1], "A": [0.1], "B": [0.1]})
        with self.assertRaises(ValueError):
            self._calibrate(small(fixed_thresholds=(1.0,)), frame, ["C"])


class Metrics(unittest.TestCase):
    def test_desired_ratio_counts_a_molecule_once(self):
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
                Path(directory) / "arm.tsv",
                frame.drop(columns="SMILES"),
                ["A", "A", "A", "B"],
            )
        self.assertAlmostEqual(ratios["desired_ratio"], 0.25)
        self.assertAlmostEqual(ratios["unique_ratio"], 0.5)

    def test_empty_arm_reports_rather_than_raising(self):
        frame = pd.DataFrame({"SMILES": ["x"], "Valid": [0], "Desired": [0], "ROCS": [0.0]})
        self.assertEqual(analysis._table([], "arm"), "_none_")
        self.assertAlmostEqual(analysis._describe(frame, ["ROCS"])["desired"], 0.0)


class TrainingSummary(unittest.TestCase):
    def test_training_summary_detects_early_stop_and_epoch_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            fit_path = Path(directory) / "rl_fit.tsv"
            pd.DataFrame(
                {
                    "Epoch": [1, 2, 3, 4],
                    "desired_ratio": [0.9, 0.1, 0.1, 0.1],
                    "best_epoch": [1, 1, 1, 1],
                }
            ).to_csv(fit_path, sep="\t", index=False)
            summary = runner._training_summary(fit_path, small(epochs=10, patience=2, min_epochs=1))
            self.assertTrue(summary["desired_ratio_frozen"])
            self.assertEqual(summary["best_desired_ratio_epoch"], 1)
            self.assertEqual(summary["desired_ratio_freeze_epoch"], 4)
            self.assertAlmostEqual(summary["desired_ratio_at_stop"], 0.1)

            capped = runner._training_summary(fit_path, small(epochs=4, patience=2, min_epochs=1))
            self.assertFalse(capped["desired_ratio_frozen"])


class Relaxation(unittest.TestCase):
    @staticmethod
    def _both_arms(cfg, directory):
        return (
            conformers.build_reference(replace(cfg, minimize=True), Path(directory) / "a.sdf"),
            conformers.build_reference(replace(cfg, minimize=False), Path(directory) / "b.sdf"),
        )

    def test_minimization_lowers_the_energy_of_the_reference_bank(self):
        cfg = small()
        with tempfile.TemporaryDirectory() as directory:
            relaxed, plain = self._both_arms(cfg, directory)
        best_relaxed = min(conformers.single_point_energy(mol, cfg) for mol in relaxed)
        best_plain = min(conformers.single_point_energy(mol, cfg) for mol in plain)
        self.assertLess(best_relaxed, best_plain, "relaxation must reduce MMFF energy")

    def test_bank_size_does_not_depend_on_the_arm(self):
        cfg = replace(small(), reference_attempts=8, reference_conformers=3)
        with tempfile.TemporaryDirectory() as directory:
            relaxed, plain = self._both_arms(cfg, directory)
        self.assertEqual(
            len(relaxed), len(plain), "the two arms must offer the same number of poses"
        )

    def test_parallel_embedding_is_identical_to_serial(self):
        smiles = [
            "CCO",
            "CCN",
            "CCC",
            "c1ccccc1O",
            "CC(=O)Nc1ccccc1",
            "CCOC(=O)C",
            "CN1CCCC1",
            "CC(C)Cc1ccccc1",
            "CCCCO",
        ]
        cfg = replace(small(), max_conformers=2, max_isomers=1, minimize=False)

        def embed(n_jobs):
            with tempfile.TemporaryDirectory() as directory:
                generator = conformers.RelaxingConformerGenerator(replace(cfg, n_jobs=n_jobs))
                path = Path(generator.genConformers(smiles, directory))
                out = {}
                for mol in scorer_utils.read_sdf(path):
                    out.setdefault(mol.GetProp("_Name"), []).append(
                        mol.GetConformer().GetPositions()
                    )
                return out

        serial, parallel = embed(1), embed(4)
        self.assertEqual(set(serial), set(parallel), "the molecule indices must match")
        self.assertTrue(serial, "the serial path produced nothing to compare")
        for name, poses in serial.items():
            np.testing.assert_allclose(
                np.array(poses), np.array(parallel[name]), atol=1e-12, err_msg=name
            )

    def test_force_field_is_mmff94s_and_never_falls_back(self):
        self.assertEqual(conformers.FORCE_FIELD, "MMFF94s")
        with patch.object(AllChem, "MMFFHasAllMoleculeParams", return_value=False):
            self.assertIsNone(conformers._force_field(Chem.MolFromSmiles("CCO"), small()))

    def test_unconverged_conformers_are_kept_not_dropped(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)

        class Unconverged:
            def Minimize(self, maxIts=0):
                return 1

            def CalcEnergy(self):
                return 12.5

        with patch.object(conformers, "_force_field", return_value=Unconverged()):
            out, reason = conformers._relax((mol, small(minimize=True), False))
        self.assertIsNotNone(out, "an unconverged conformer must survive")
        self.assertEqual(reason, "unconverged")

    def test_a_conformer_fault_never_ends_the_run(self):
        class Exploding:
            def Minimize(self, maxIts=0):
                raise ValueError("bad direction")

            def CalcEnergy(self):
                return 0.0

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
        with patch.object(conformers, "_force_field", return_value=Exploding()):
            out, reason = conformers._relax((mol, small(), False))
        self.assertIsNotNone(out, "the molecule must survive a per-conformer fault")
        self.assertEqual(reason, "relax_raised")

    def test_unkekulizable_molecule_is_kept_not_filtered(self):
        self.assertIsNone(conformers._stereo_key(object()))

    def test_protonation_is_off_and_stated(self):
        self.assertFalse(conformers.PROTONATE)

    @staticmethod
    def _conformer():
        mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CC"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
        return mol

    def test_a_reference_conformer_that_changed_stereo_is_dropped(self):
        class Relaxed:
            def Minimize(self, maxIts=0):
                return 0

            def CalcEnergy(self):
                return 1.0

        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", side_effect=["before", "after"]),
        ):
            kept, reason = conformers._relax((self._conformer(), small(), True))
        self.assertIsNone(kept)
        self.assertEqual(reason, "stereo_changed")

    def test_a_candidate_conformer_that_changed_stereo_is_kept(self):
        class Relaxed:
            def Minimize(self, maxIts=0):
                return 0

            def CalcEnergy(self):
                return 1.0

        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", side_effect=["before", "after"]),
        ):
            kept, reason = conformers._relax((self._conformer(), small(), False))
        self.assertIsNotNone(kept)
        self.assertEqual(reason, "stereo_changed")

    def test_uncheckable_stereo_is_fatal_only_for_a_reference(self):
        class Relaxed:
            def Minimize(self, maxIts=0):
                return 0

            def CalcEnergy(self):
                return 1.0

        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", return_value=None),
        ):
            self.assertEqual(
                conformers._relax((self._conformer(), small(), True))[1], "stereo_uncheckable"
            )
            kept, reason = conformers._relax((self._conformer(), small(), False))
        self.assertIsNotNone(kept)
        self.assertEqual(reason, "stereo_uncheckable")

    def test_a_reference_bank_holds_exactly_the_supplied_stereoisomer(self):
        cfg = replace(
            small(),
            reference_smiles="C[C@H](O)CC",
            reference_attempts=4,
            reference_conformers=2,
            minimize=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            bank = conformers.build_reference(cfg, Path(directory) / "ref.sdf")
        expected = Chem.MolToSmiles(Chem.MolFromSmiles(cfg.reference_smiles))
        self.assertTrue(bank)
        self.assertEqual({conformers._stereo_key(mol) for mol in bank}, {expected})

    def test_a_reference_bank_refuses_to_ship_another_stereoisomer(self):
        cfg = replace(
            small(),
            reference_smiles="C[C@H](O)CC",
            reference_attempts=2,
            reference_conformers=1,
            minimize=False,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(conformers, "_stereo_key", return_value="unexpected"),
            self.assertRaises(RuntimeError),
        ):
            conformers.build_reference(cfg, Path(directory) / "ref.sdf")


class Rocs(unittest.TestCase):

    def _bank(self, directory):
        cfg = replace(
            small(),
            reference_smiles="CCO",
            reference_attempts=3,
            reference_conformers=2,
            minimize=False,
        )
        path = Path(directory) / "ref.sdf"
        conformers.build_reference(cfg, path)
        return cfg, path

    def _scorer(self, cfg, path, **changes):
        return rocs.ComboROCSScorer(
            conformer_generator=conformers.RelaxingConformerGenerator(cfg),
            references=str(path),
            score_type="TanimotoCombo",
            color_ff=cfg.color_ff,
            n_jobs=1,
            show_progress=False,
            alignment_shape_weight=0.5,
            **changes,
        )

    @staticmethod
    def _two_objectives(scorer):
        return scorers.build_environment(
            [scorer, Property("SA")], [0.0, 0.0], scorers.reward_scheme("PRCD")
        )

    def test_matches_native_bit_for_bit_at_equal_weight(self):
        from drugex.training.scorers.rocs_rdkit import RDKitROCSScorer

        with tempfile.TemporaryDirectory() as directory:
            cfg, path = self._bank(directory)
            mols = [Chem.MolFromSmiles(s) for s in ("CCO", "CCN", "c1ccccc1O")] + [None]
            native = RDKitROCSScorer(
                conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                references=str(path),
                score_type="TanimotoCombo",
                color_ff=cfg.color_ff,
                n_jobs=1,
                show_progress=False,
            )
            ours = self._scorer(cfg, path)
            np.testing.assert_allclose(ours.getScores(mols), native.getScores(mols), atol=0)
            self.assertEqual(ours.getKey(), native.getKey())

    def test_scoring_in_slices_gives_the_same_scores_and_components(self):
        # The whole point of slicing: the arm is the same arm, only its parent peak is
        # smaller. If a slice changed a conformer, every rebuilt arm would be suspect.
        with tempfile.TemporaryDirectory() as directory:
            cfg, path = self._bank(directory)
            smiles = ["CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CCCCO"]
            env = self._two_objectives(self._scorer(cfg, path))
            whole, whole_components = scorer_utils.score_in_chunks(env, smiles, chunk=len(smiles))
            sliced, sliced_components = scorer_utils.score_in_chunks(env, smiles, chunk=2)
        self.assertEqual(len(whole), len(smiles))
        pd.testing.assert_frame_equal(whole, sliced)
        self.assertEqual(sliced_components, whole_components, "the diagnostics merge in order")
        self.assertEqual(
            list(sliced_components["ShapeTanimoto"]),
            list(whole_components["ShapeTanimoto"]),
            "and stay aligned with the molecules",
        )

    def test_a_slice_cannot_be_zero(self):
        with self.assertRaises(ValueError):
            scorer_utils.score_in_chunks(None, ["CC"], chunk=0)

    def test_slices_preserve_the_order_of_the_batch(self):
        class Fake:
            def __init__(self):
                self.calls = []

            def getScores(self, smiles):
                self.calls.append(list(smiles))
                return pd.DataFrame(
                    {"SMILES": smiles, "Valid": 1, "Desired": 0, "ROCS": 0.5}
                )

        fake = Fake()
        frame, diagnostics = scorer_utils.score_in_chunks(
            fake, ["a", "b", "c", "d", "e"], chunk=2
        )
        self.assertEqual(fake.calls, [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual(list(frame["SMILES"]), ["a", "b", "c", "d", "e"])
        self.assertEqual(diagnostics, {}, "an environment without components reports none")
        empty = Fake()
        blank, blank_components = scorer_utils.score_in_chunks(empty, [], chunk=2)
        self.assertEqual(len(blank), 0)
        self.assertEqual(blank_components, {})

    def test_components_sum_to_the_reported_combo(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self._scorer(*self._bank(directory))
            smiles = ["CCO", "CCN"]
            scores = scorer.getScores([Chem.MolFromSmiles(s) for s in smiles]).ravel()
            for value, name in zip(scores, (Chem.CanonSmiles(s) for s in smiles), strict=True):
                shape, colour = scorer.components[name]
                self.assertAlmostEqual(shape + colour, float(value), places=9)

    def test_components_never_become_objectives(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self._scorer(*self._bank(directory))
            self.assertEqual(len(scorer.getKey()), 1)
            keys = self._two_objectives(scorer).getScorerKeys()
            self.assertEqual(len(keys), 2, f"the reward must see two objectives, saw {keys}")
            self.assertNotIn("ShapeTanimoto", keys)
            self.assertNotIn("ColorTanimoto", keys)

    def test_components_survive_the_environment_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self._scorer(*self._bank(directory))
            raw = ["C(C)O", "C(C)N"]  # deliberately non-canonical
            frame = self._two_objectives(scorer).getScores(raw)
            split = scorer.component_frame(raw)
            total = np.asarray(split["ShapeTanimoto"]) + np.asarray(split["ColorTanimoto"])
            combo = frame[scorer.getKey()[0]].to_numpy(dtype=float)
            np.testing.assert_allclose(total, combo, atol=1e-9)

    def test_alignment_weight_is_validated(self):
        with self.assertRaises(ValueError):
            replace(Config(), alignment_shape_weight=1.5)

    def test_malformed_align_result_costs_one_pose_not_the_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            _, path = self._bank(directory)
            reference = next(m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m)
            with patch.object(rocs.rdShapeAlign, "AlignMol", return_value=None):
                self.assertEqual(rocs.pair_components(reference, reference, opt_param=0.5), (0.0, 0.0))


class Provenance(unittest.TestCase):
    def test_kernel_hashes_cover_every_module_a_score_depends_on(self):
        digests = provenance.kernel_fingerprint(PROJECT_ROOT)
        self.assertEqual(set(digests), set(provenance.KERNEL_FILES))
        for name, value in digests.items():
            self.assertNotEqual(value, "missing", name)
            self.assertEqual(len(value), 64, name)

    def test_source_digests_cover_this_package(self):
        digests = provenance.source_digests(provenance.PACKAGE_ROOT)
        for name in (
            "run.py",
            "config.py",
            "archive/training.py",
            "reconstruct/provenance.py",
            "reconstruct/score_arms.py",
            "scorers/objectives.py",
            "scorers/conformers.py",
            "scorers/utils.py",
            "scorers/rocs.py",
            "archive/explorer.py",
            "analysis/report.py",
            "analysis/figures.py",
            "analysis/health.py",
            "analysis/micro_studies/conformer/cross_study.py",
            "analysis/micro_studies/conformer/cross_figures.py",
            "metacentrum/job.py",
            "metacentrum/submit.py",
            "metacentrum/monitor.py",
            "metacentrum/queues.py",
        ):
            self.assertIn(name, digests)

    def test_manifest_states_are_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            manifest = provenance.Manifest(path, run="x")
            self.assertEqual(json.loads(path.read_text())["state"], "running")
            manifest.update(state="failed", error="boom")
            self.assertEqual(json.loads(path.read_text())["state"], "failed")
            self.assertFalse(list(Path(directory).glob("*.tmp")), "no temporary left behind")


class Configuration(unittest.TestCase):
    def test_reversed_sa_clip_is_rejected(self):
        with self.assertRaises(ValueError):
            replace(Config(), sa_reward_zero=3.0, sa_reward_one=5.0)

    def test_unknown_override_is_rejected(self):
        with self.assertRaises(SystemExit):
            config_from_args(["not_a_field=1"])

    def test_override_and_from_dict_round_trip(self):
        cfg = config_from_args(["epochs=3", "min_epochs=1", "minimize=False", "fixed_thresholds=0.8,1.0"])
        self.assertEqual(cfg.epochs, 3)
        self.assertIs(cfg.minimize, False)
        self.assertEqual(cfg.fixed_thresholds, (0.8, 1.0))
        self.assertEqual(config_from_args(["fixed_thresholds="]).fixed_thresholds, ())
        restored = Config.from_dict({"epsilon": 0.02, "minimize": False, "unknown_legacy_key": 123})
        self.assertAlmostEqual(restored.epsilon, 0.02)
        self.assertFalse(restored.minimize)

    def test_min_epochs_cannot_exceed_epochs(self):
        with self.assertRaises(ValueError):
            replace(Config(), epochs=3, min_epochs=50)


class RewardSchemes(unittest.TestCase):

    def test_every_scheme_name_is_one_of_drugexs_own(self):
        self.assertIsInstance(scorers.reward_scheme("PRCD"), ParetoCrowdingDistance)
        self.assertIsInstance(scorers.reward_scheme("WS"), WeightedSum)
        self.assertEqual(sorted(SCHEMES), ["PRCD", "PRTD", "WS"])

    def test_an_unknown_scheme_is_rejected_by_name(self):
        with self.assertRaises(ValueError) as caught:
            scorers.reward_scheme("pareto")
        self.assertIn("PRCD", str(caught.exception))

    def test_weighted_sum_does_read_the_thresholds(self):
        scheme = scorers.reward_scheme("WS")
        values = np.array([[0.9, 0.2], [0.2, 0.9], [0.5, 0.5]])
        loose = scheme(["C", "CC", "CCC"], values, np.array([0.0, 0.0]))
        tight = scheme(["C", "CC", "CCC"], values, np.array([0.8, 0.1]))
        self.assertFalse(np.allclose(loose, tight), "WS must respond to its thresholds")

    def test_every_objective_reaches_the_reward_on_the_same_scale(self):
        for scheme in ("WS", "PRCD", "PRTD"):
            cfg = small(scheme=scheme)
            rocs = scorers.build_scorers(cfg, [Chem.MolFromSmiles("c1ccccc1")])[0]
            self.assertIsNotNone(rocs.getModifier(), scheme)
        modifier = scorers.build_scorers(
            small(scheme="WS"), [Chem.MolFromSmiles("c1ccccc1")]
        )[0].getModifier()
        np.testing.assert_allclose(
            modifier(np.array([0.0, 1.0, 2.0])), np.array([0.0, 0.5, 1.0]), atol=1e-9
        )

    def test_every_table_reports_rocs_on_zero_to_two_whatever_it_stored(self):
        raw = pd.DataFrame(
            {
                "SMILES": ["c1ccccc1", "CCO"],
                "Valid": [1, 1],
                "RDKit_Aggregate_1refs_TanimotoCombo": [1.4, 0.8],
                "ShapeTanimoto": [0.9, 0.5],
                "ColorTanimoto": [0.5, 0.3],
            }
        )
        modified = raw.assign(RDKit_Aggregate_1refs_TanimotoCombo=[0.7, 0.4])
        col = "RDKit_Aggregate_1refs_TanimotoCombo"
        self.assertEqual(analysis_helpers.rocs_scale({}), 1.0)
        self.assertEqual(analysis_helpers.rocs_scale({"rocs_reward_scale": 2.0}), 2.0)
        self.assertEqual(analysis_helpers.rocs_scale(None), 1.0)
        for frame, config in ((raw, {}), (modified, {"rocs_reward_scale": 2.0})):
            enriched = analysis_helpers.enrich_descriptors(frame, col, "", config)
            self.assertEqual(list(enriched["ROCS"]), [1.4, 0.8])
        # A per-epoch table has no components and must still come back on [0, 2].
        epochs = modified[["SMILES", "Valid", col]]
        enriched = analysis_helpers.enrich_descriptors(epochs, col, "", {"rocs_reward_scale": 2.0})
        self.assertEqual(list(enriched["ROCS"]), [1.4, 0.8])

    def test_the_environment_uses_the_scheme_it_was_given(self):
        env = scorers.build_environment([Property("SA")], [0.0], scorers.reward_scheme("WS"))
        self.assertIsInstance(env.rewardScheme, WeightedSum)

    def test_analyse_writes_report_and_figures_without_missing_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261115_0000_smoke_report"
            run_dir.mkdir(parents=True)
            cfg = {
                "objectives": ["RDKit_Aggregate_1refs_TanimotoCombo", "SA"],
                "thresholds": [0.35, 0.5],
                "scheme": "PRCD",
                "threshold_percentile": 85.0,
                "threshold_from_reference": ["SA"],
                "n_prior": 2,
                "n_final": 2,
                "rocs_reward_scale": 2.0,
                "sa_reward_zero": 5.0,
                "sa_reward_one": 3.0,
                "max_conformers": 2,
                "max_isomers": 1,
                "reference_conformers": 1,
                "color_ff": "default",
                "alignment_shape_weight": 0.5,
                "minimize": False,
                "reference_smiles": "CCO",
                "summary": {"epochs_run": 1},
            }
            (run_dir / "config.json").write_text(json.dumps(cfg))
            (run_dir / "manifest.json").write_text(json.dumps({"state": "complete", "config": cfg}))
            prior = pd.DataFrame(
                {
                    "SMILES": ["CCO", "c1ccccc1"],
                    "Canonical": ["CCO", "c1ccccc1"],
                    "Valid": [1, 1],
                    "Desired": [0, 1],
                    "RDKit_Aggregate_1refs_TanimotoCombo": [0.30, 0.45],
                    "SA": [0.4, 0.8],
                    "SA_raw": [4.2, 2.0],
                    "ShapeTanimoto": [0.4, 0.6],
                    "ColorTanimoto": [0.2, 0.3],
                }
            )
            stop = prior.assign(
                SMILES=["c1ccccc1O", "c1ccncc1O"],
                Canonical=["Oc1ccccc1", "Oc1cccnc1"],
                Desired=[1, 1],
                RDKit_Aggregate_1refs_TanimotoCombo=[0.60, 0.70],
                SA=[0.9, 0.85],
                SA_raw=[1.8, 2.1],
                ShapeTanimoto=[0.8, 0.9],
                ColorTanimoto=[0.4, 0.5],
            )
            prior.to_csv(run_dir / "prior.tsv", sep="\t", index=False)
            stop.to_csv(run_dir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)

            report_path = analysis.analyse(run_dir)
            text = report_path.read_text()
            self.assertIn("## the non-dominated front", text)
            self.assertIn("dominated_volume", text)
            # ROCS numbers in report.md must appear on [0, 2] (1.30 median for [0.60, 0.70] * 2)
            self.assertIn("1.3", text)
            self.assertTrue((run_dir / "figures").is_dir())


class ScoringBatches(unittest.TestCase):

    def _policy_gradient(self, molecules: int, batch_size: int) -> tuple[list[int], int]:
        from drugex.training.explorers.sequence_explorer import SequenceExplorer

        scored, steps = [], []

        class _Env:
            def getRewards(self, smiles, frags=None):
                scored.append(len(smiles))
                return np.ones((len(smiles), 1))

        class _Agent:
            def __init__(self):
                self.w = torch.nn.Parameter(torch.zeros(1))

            def likelihood(self, seq):  # native returns (batch, sequence length)
                return self.w * torch.ones(seq.shape, dtype=torch.float32)

        agent = _Agent()
        stub = types.SimpleNamespace(
            env=_Env(),
            agent=agent,
            batchSize=batch_size,
            beta=0.0,
            device="cpu",
            optim=torch.optim.SGD([agent.w], lr=0.0),
            monitor=types.SimpleNamespace(saveProgress=lambda *a, **k: steps.append(1)),
        )
        SequenceExplorer.policy_gradient(
            stub, [f"C{'C' * i}" for i in range(molecules)], torch.zeros(molecules, 4).long()
        )
        return scored, len(steps)

    def test_batch_size_splits_the_gradient_not_the_scoring(self):
        for batch_size, expected_steps in ((16, 32), (128, 4), (500, 1)):
            scored, steps = self._policy_gradient(500, batch_size)
            self.assertEqual(scored, [500], f"batch_size={batch_size} must not chunk scoring")
            self.assertEqual(steps, expected_steps, f"batch_size={batch_size} splits the gradient")


class _WedgedPool:

    def __init__(self):
        self.terminated = False

    def get_start_method(self):
        return "forkserver"

    def Pool(self, workers):
        return self

    def map_async(self, function, items):
        return self

    def get(self, timeout=None):
        raise mp.TimeoutError()

    def terminate(self):
        self.terminated = True

    def join(self):
        pass


class StartMethod(unittest.TestCase):

    def test_a_working_context_is_reported_by_its_name(self):
        with patch.dict("os.environ", {"DRUGEX_MP_CONTEXT": "spawn"}):
            self.assertEqual(scorer_utils.check_pool(timeout=90.0), "spawn")

    def test_a_pool_that_cannot_be_created_is_reported_not_raised(self):
        class _Dead:
            def get_start_method(self):
                return "forkserver"

            def Pool(self, workers):
                raise OSError(24, "Too many open files")

        with (
            patch.object(scorer_utils, "_POOL_BROKEN", False),
            patch.object(scorer_utils, "pool_context", return_value=_Dead()),
        ):
            self.assertIn("broken", scorer_utils.check_pool(timeout=1.0))

    def test_a_pool_that_hangs_is_bounded_and_terminated(self):
        wedged = _WedgedPool()
        started = time.perf_counter()
        with (
            patch.object(scorer_utils, "_POOL_BROKEN", False),
            patch.object(scorer_utils, "pool_context", return_value=wedged),
        ):
            result = scorer_utils.check_pool(timeout=0.2)
        self.assertIn("broken", result)
        self.assertTrue(wedged.terminated, "a wedged pool must be terminated, not left running")
        self.assertLess(time.perf_counter() - started, 10.0)

    def test_a_broken_probe_disables_production_pools(self):
        with (
            patch.object(scorer_utils, "_POOL_BROKEN", False),
            patch.object(scorer_utils, "pool_context", return_value=_WedgedPool()),
        ):
            self.assertIn("broken", scorer_utils.check_pool(timeout=0.01))
            self.assertFalse(scorer_utils.pool_is_healthy())
            # Forty records would pool, and the wedged stub has no map().
            self.assertEqual(
                scorer_utils.map_tasks(scorer_utils._touch, list(range(40)), small(n_jobs=2)),
                list(range(40)),
            )

    def test_a_multi_core_run_refuses_to_start_without_workers(self):
        with patch.object(scorer_utils, "_POOL_BROKEN", True):
            self.assertIsNone(
                runner.serial_run_refusal(small(n_jobs=1)),
                "a one-core run is serial anyway and must still run",
            )
            refusal = runner.serial_run_refusal(small(n_jobs=16))
            self.assertIsNotNone(refusal, "16 cores and no workers cannot finish a run")
            self.assertIn("DRUGEX_MP_CONTEXT=fork", refusal)
        with patch.object(scorer_utils, "_POOL_BROKEN", False):
            self.assertIsNone(runner.serial_run_refusal(small(n_jobs=16)))


class ArmCompleteness(unittest.TestCase):
    @staticmethod
    def _arm_frame(rows: int) -> pd.DataFrame:
        molecules = ["CC", "CCC", "CCCC"][:rows]
        return pd.DataFrame(
            {
                "SMILES": molecules,
                "Valid": [1] * rows,
                "ROCS": [0.5] * rows,
                "SA": [1.0] * rows,
                "Desired": [0] * rows,
                "ShapeTanimoto": [0.4] * rows,
                "ColorTanimoto": [0.1] * rows,
                "Canonical": molecules,
                "SA_raw": [2.5] * rows,
            }
        )

    def test_missing_short_and_unreadable_tables_are_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.tsv"
            self.assertFalse(arm_is_complete(path, 2))
            self._arm_frame(1).to_csv(path, sep="\t", index=False)
            self.assertFalse(arm_is_complete(path, 2), "a one-row table cannot satisfy n=2")
            path.write_text("SMILES\tCanonical\tValid\tDesired\nnot a complete row")
            self.assertFalse(arm_is_complete(path, 1), "a truncated row must be rebuilt")
            self._arm_frame(2).to_csv(path, sep="\t", index=False)
            self.assertTrue(arm_is_complete(path, 2))

    def test_a_row_cut_off_after_desired_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.tsv"
            table = self._arm_frame(2)
            table.to_csv(path, sep="\t", index=False)
            lines = path.read_text().splitlines()
            lines[-1] = "\t".join(lines[-1].split("\t")[:5])  # the writer died after Desired
            path.write_text("\n".join(lines) + "\n")
            self.assertFalse(
                arm_is_complete(path, 2),
                "a row truncated after Desired has no Canonical and must be rebuilt",
            )

    def test_an_empty_generated_smiles_is_still_a_complete_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.tsv"
            table = self._arm_frame(2)
            table.loc[1, ["SMILES", "Canonical"]] = ""
            table.loc[1, "Valid"] = 0
            table.to_csv(path, sep="\t", index=False)
            self.assertTrue(arm_is_complete(path, 2))

    def test_an_arm_records_where_its_molecules_came_from(self):
        frame = self._arm_frame(2).drop(columns="SMILES")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.tsv"
            rebuilt = write_arm(path, frame, ["CC", "CCC"], origin="rebuilt", seed=42)
            self.assertEqual(rebuilt["origin"], "rebuilt")
            self.assertEqual(rebuilt["seed"], 42)
            self.assertTrue(rebuilt["sampled"], "a rebuild samples a checkpoint")
            prior = write_arm(path, frame, ["CC", "CCC"], origin="prior", seed=42)
            self.assertEqual(prior["origin"], "prior")
            self.assertFalse(prior["sampled"], "the prior arm is not a checkpoint draw")
            with self.assertRaises(ValueError, msg="an origin names a known kind of arm"):
                write_arm(path, frame, ["CC", "CCC"], origin="guessed")

    def test_a_recorded_arm_size_survives_a_change_of_n_final(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            self._arm_frame(2).to_csv(
                run_dir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False
            )
            self.assertEqual(
                incomplete_arms(run_dir, 5000),
                ["desired_ratio_at_stop"],
                "without a recorded size the arm is judged against today's n_final",
            )
            (run_dir / "manifest.json").write_text(
                json.dumps({"arms": {"desired_ratio_at_stop": {"n": 2}}})
            )
            self.assertEqual(recorded_arm_size(run_dir, "desired_ratio_at_stop"), 2)
            self.assertEqual(
                incomplete_arms(run_dir, 5000),
                [],
                "a recorded n pins the arm to the size it was written at",
            )
            # The recorded size is not a way to bless a damaged table.
            table = pd.read_csv(run_dir / "final_desired_ratio_at_stop.tsv", sep="\t")
            table.iloc[:1].to_csv(
                run_dir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False
            )
            self.assertEqual(incomplete_arms(run_dir, 5000), ["desired_ratio_at_stop"])

    def test_the_original_run_cannot_finish_complete_with_a_missing_arm(self):
        cfg = small(n_final=2, fixed_thresholds=(0.5, 0.5))
        env = types.SimpleNamespace(
            getScorerKeys=lambda: ["ROCS", "SA"],
            getScores=lambda smiles: pd.DataFrame({"ROCS": [0.5] * len(smiles)}),
        )
        explorer = unittest.mock.Mock()
        explorer.getModel.return_value = {}

        def complete_file(path, n):
            return path.name != "final_desired_ratio_at_stop.tsv"

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            manifest = provenance.Manifest(run_dir / "manifest.json")
            resolved = {"thresholds": [0.5, 0.5]}
            with (
                patch.object(runner, "build_reference", return_value=[Chem.MolFromSmiles("CC")]),
                patch.object(Config, "pretrained", return_value=("agent", "vocabulary")),
                patch.object(runner.VocSmiles, "fromFile"),
                patch.object(runner, "load_model"),
                patch.object(runner, "sample", return_value=["CC", "CC"]),
                patch.object(
                    runner,
                    "calibrate_thresholds",
                    return_value=(
                        [0.5, 0.5],
                        pd.DataFrame({"ROCS": [0.6, 0.4], "SA": [1.0, 1.0], "Valid": [1, 1]}),
                    ),
                ),
                patch.object(runner, "build_environment", return_value=env),
                patch.object(runner, "build_scorers"),
                patch.object(runner, "write_arm", return_value={}),
                patch.object(runner, "components", return_value={}),
                patch.object(runner, "SequenceExplorer", return_value=explorer),
                patch.object(runner, "arm_is_complete", side_effect=complete_file),
                patch.object(analysis, "analyse"),
            ):
                status = runner._pipeline(cfg, run_dir, resolved, manifest, time.monotonic())
            self.assertEqual(status, 1)
            self.assertEqual(manifest.data["state"], "failed")
            self.assertIn("desired_ratio_at_stop", manifest.data["error"])


def _arm(scores: list[float], desired: list[int]) -> pd.DataFrame:
    molecules = ["CCO", "CCCO", "c1ccccc1O", "CC(=O)O", "CCN"][: len(scores)]
    return pd.DataFrame(
        {
            "SMILES": molecules,
            "Canonical": molecules,
            "Valid": [1] * len(scores),
            "Desired": desired,
            "ROCS": scores,
        }
    )


class BestModelGallery(unittest.TestCase):

    def test_the_prior_is_never_the_best_model(self):
        arms = {
            "prior": _arm([0.9, 0.9], [1, 1]),
            "gmean": _arm([0.1, 0.1], [0, 0]),
        }
        self.assertEqual(figures.best_arm(arms, ["ROCS"]), "gmean")

    def test_the_desired_ratio_decides_and_the_median_breaks_the_tie(self):
        arms = {
            "desired_ratio": _arm([0.9, 0.9], [1, 0]),
            "gmean": _arm([0.2, 0.2], [1, 1]),
        }
        self.assertEqual(figures.best_arm(arms, ["ROCS"]), "gmean", "ratio first")
        tied = {
            "desired_ratio": _arm([0.2, 0.2], [1, 1]),
            "gmean": _arm([0.9, 0.9], [1, 1]),
        }
        self.assertEqual(figures.best_arm(tied, ["ROCS"]), "gmean", "then the median")

    def test_the_gallery_draws_the_arm_it_was_asked_for(self):
        arms = {
            "prior": _arm([0.9, 0.9], [1, 1]),
            "gmean": _arm([0.5, 0.4], [1, 0]),
            "desired_ratio": _arm([0.6, 0.3], [1, 1]),
        }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            primary = figures.lead_structures_gallery(arms, ["ROCS"], out, name="05_gallery")
            secondary = figures.lead_structures_gallery(
                arms, ["ROCS"], out, arm="desired_ratio", name="05b_gallery"
            )
            for path in (primary, secondary):
                self.assertIsNotNone(path)
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(primary.name, "05_gallery.png")
            self.assertEqual(secondary.name, "05b_gallery.png")

    def test_the_shown_arm_falls_back_when_the_wanted_one_is_empty(self):
        arms = {"prior": _arm([0.9], [1]), "gmean": _arm([0.5, 0.4], [1, 0])}
        self.assertEqual(figures.shown_arm(arms, ["ROCS"], "gmean"), "gmean")
        # desired_ratio was never written, so the figure shows what the run has.
        self.assertEqual(figures.shown_arm(arms, ["ROCS"], "desired_ratio"), "gmean")
        self.assertIsNone(figures.shown_arm({"prior": _arm([0.9], [1])}, ["ROCS"], "gmean"))

    def test_no_trained_arm_means_no_figure(self):
        self.assertIsNone(figures.best_arm({"prior": _arm([0.9], [1])}, ["ROCS"]))

    def test_all_invalid_trained_arms_do_not_promise_a_gallery(self):
        invalid = _arm([0.0], [0])
        invalid["Valid"] = 0
        self.assertIsNone(figures.best_arm({"desired_ratio": invalid}, ["ROCS"]))


class MetaCentrumJobs(unittest.TestCase):
    """What the adapter refuses locally, before a queue wait can hide the mistake."""

    def test_a_walltime_is_hh_mm_ss(self):
        self.assertEqual(submit_module.walltime_seconds("24:00:00"), 86400)
        self.assertEqual(submit_module.walltime_seconds("01:02:03"), 3723)
        for bad in ("24", "24:00", "24:60:00", "1d", "-01:00:00"):
            with self.assertRaises(ValueError, msg=bad):
                submit_module.walltime_seconds(bad)

    def test_the_walltime_routes_the_queue(self):
        self.assertEqual(submit_module.routed_queue("02:00:00"), "q_2h")
        self.assertEqual(submit_module.routed_queue("24:00:00"), "q_1d")
        self.assertEqual(submit_module.routed_queue("48:00:00"), "q_2d")
        with self.assertRaises(ValueError):
            submit_module.routed_queue("400:00:00")
        with self.assertRaises(ValueError):
            Job(name="probe", walltime="400:00:00")
        Job(name="probe", walltime="400:00:00", queue="special")

    def test_a_job_name_is_a_pbs_name_and_a_run_tag(self):
        Job(name="egcg_gold-2")
        for bad in ("1leading_digit", "has.dot", "has space", "x" * 65, ""):
            with self.assertRaises(ValueError, msg=bad):
                Job(name=bad)

    def test_cores_cannot_be_raised_without_memory(self):
        Job(name="probe", ncpus=16, mem_gb=32)
        with self.assertRaises(ValueError):
            Job(name="probe", ncpus=16, mem_gb=31)
        with self.assertRaises(ValueError):
            Job(name="probe", ncpus=32, mem_gb=63)

    def test_every_campaign_run_is_a_legal_job_at_the_planned_memory(self):
        for batch in campaign.BATCHES.values():
            for name, _ in campaign.runs(batch):
                Job(name=name, ncpus=16, mem_gb=campaign.MEMORY_GB)
                self.assertRegex(name, submit_module._NAME_RE)

    def test_a_rebuild_job_names_runs_and_takes_no_deltas(self):
        job = Job(name="rebuild_1", mode="rebuild", runs=("20261111_0444_w_e05q0",))
        self.assertEqual(job.mode, "rebuild")
        with self.assertRaises(ValueError, msg="no runs"):
            Job(name="rebuild_1", mode="rebuild")
        with self.assertRaises(ValueError, msg="a delta would change the yardstick"):
            Job(name="rebuild_1", mode="rebuild", runs=("run_a",), args=("--set", "epsilon=0.1"))
        with self.assertRaises(ValueError, msg="runs belong to a rebuild"):
            Job(name="train_1", runs=("run_a",))
        with self.assertRaises(ValueError, msg="unknown mode"):
            Job(name="probe", mode="rescore")
        with self.assertRaises(ValueError, msg="a run name is also a path segment"):
            Job(name="rebuild_1", mode="rebuild", runs=("../escape",))

    def test_runs_are_split_into_nearly_equal_contiguous_groups(self):
        runs = [f"run_{index}" for index in range(7)]
        self.assertEqual(
            submit_module.slices(runs, 3),
            [("run_0", "run_1", "run_2"), ("run_3", "run_4"), ("run_5", "run_6")],
        )
        self.assertEqual(len(submit_module.slices(runs, 99)), len(runs), "one job per run")

    def test_a_rebuild_argv_carries_each_runs_own_conformer_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            storage = Path(directory)
            for run, conformers in (("run_a", 30), ("run_b", 10)):
                (storage / run).mkdir()
                (storage / run / "config.json").write_text(
                    json.dumps({"max_conformers": conformers})
                )
            spec = {
                "name": "rebuild_1",
                "mode": "rebuild",
                "runs": ["run_a", "run_b"],
                "args": [],
                "mem_gb": 32,
                "revision": "abc",
            }
            commands = job_module.commands_for(
                Path("/storage/.venv/bin/python"),
                Path("/scratch/output"),
                storage,
                16,
                spec,
            )
        self.assertEqual(len(commands), 2)
        self.assertIn("_david.code.reconstruct.score_arms", commands[0])
        self.assertEqual(commands[1][-3], f"{storage}/run_b")
        self.assertEqual(commands[0][-1], "8", "30 conformers: 8 workers in 32 GB")
        self.assertEqual(commands[1][-1], "16", "10 conformers fit all 16 cores")

    def test_a_train_spec_without_mode_still_trains(self):
        spec = {"name": "probe", "args": ["--set", "epochs=3"], "revision": "abc"}
        commands = job_module.commands_for(
            Path("/storage/.venv/bin/python"),
            Path("/scratch/output"),
            Path("/storage/_david/output"),
            16,
            spec,
        )
        self.assertEqual(len(commands), 1)
        self.assertIn("_david.code.run", commands[0])
        self.assertIn("n_jobs=16", commands[0])

    def test_a_rebuild_spec_without_runs_is_refused_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spec.json"
            base = {"name": "rebuild_1", "args": [], "source": "/rel", "revision": "abc"}
            path.write_text(json.dumps(base | {"mode": "rebuild"}))
            with self.assertRaises(job_module.JobError):
                job_module.read_spec(path)
            path.write_text(json.dumps(base | {"mode": "rebuild", "runs": ["run_a"]}))
            self.assertEqual(job_module.read_spec(path)["runs"], ["run_a"])
            path.write_text(json.dumps(base | {"mode": "teleport"}))
            with self.assertRaises(job_module.JobError):
                job_module.read_spec(path)

    def test_long_format_qstat_keeps_long_names_and_resolvable_nodes(self):
        text = """Job Id: 25256877.pbs-m1.metacentrum.cz
    Job_Name = ws_e05_noqed
    job_state = R
    queue = q_1d
    exec_host2 = eluo1-2.hw.elixir-czech.cz:15002/4*4
    resources_used.walltime = 01:02:03
    Resource_List.walltime = 24:00:00

Job Id: 25256880.pbs-m1.metacentrum.cz
    Job_Name = p_m1e10r4c10q0
    job_state = Q
    queue = q_1d
"""
        jobs = submit_module.parse_qstat_full(text)
        self.assertEqual([job.name for job in jobs], ["ws_e05_noqed", "p_m1e10r4c10q0"])
        running = jobs[0]
        self.assertEqual(running.short_id, "25256877")
        self.assertTrue(running.running)
        self.assertEqual(running.node, "eluo1-2.hw.elixir-czech.cz")
        self.assertEqual(running.elapsed, "01:02:03")
        self.assertFalse(jobs[1].running)
        self.assertEqual(jobs[1].node, "")

    def test_the_monitor_reads_the_epoch_table_by_its_sentinel_frames(self):
        text = (
            "SCRATCH=/scratch/job_1\n"
            "RUN=/scratch/job_1/output/20261112_1200_probe/\n"
            "COUNT=3\n"
            "HEADER<<@@@DRUGEX@@@\n"
            "Epoch\tDesired\n"
            "@@@DRUGEX@@@\n"
            "ROWS<<@@@DRUGEX@@@\n"
            "1\t0.2\n"
            "2\t0.3\n"
            "@@@DRUGEX@@@\n"
            "EPOCHS=70\n"
            "STATE=running\n"
        )
        probe = monitor.parse_probe(text)
        self.assertEqual(probe["header"], ["Epoch\tDesired"])
        self.assertEqual(probe["rows"], ["1\t0.2", "2\t0.3"])
        self.assertEqual(probe["epochs"], "70")
        self.assertEqual(probe["state"], "running")

    def test_a_32gb_request_caps_the_scoring_pool_below_the_oom_killer(self):
        # The measurement (memreport) says a worker needs 0.1 GB per conformer x 1.15;
        # at the default 20 conformers that is 2.3 GB, so 32 GB runs 13 workers.
        self.assertEqual(job_module.workers_for({"mem_gb": 32}, 16), 13)
        self.assertEqual(job_module.workers_for({"mem_gb": 64}, 16), 16)
        self.assertEqual(job_module.workers_for({"mem_gb": 32}, 8), 8)
        self.assertEqual(job_module.workers_for({}, 16), 16, "old specs stay all-cores")
        self.assertEqual(job_module.workers_for({"mem_gb": 4}, 16), 1)

    def test_the_worker_budget_follows_the_conformer_count(self):
        def workers(conformers: int, memory: int) -> int:
            return job_module.workers_for(
                {"mem_gb": memory}, 32, conformers=conformers
            )

        # 30 conformers measured 2.8 GB/worker, 10 measured 1.0: the same 32 GB must not
        # run the same pool for both.
        self.assertEqual(workers(10, 32), 26, "10 conformers: 1.15 GB per worker")
        self.assertEqual(workers(20, 32), 13, "20 conformers: 2.3 GB per worker")
        self.assertEqual(workers(30, 32), 8, "30 conformers: 3.45 GB per worker")
        self.assertEqual(workers(30, 64), 17, "64 GB allows more, not all, cores")
        self.assertAlmostEqual(job_module.gb_per_worker(30), 3.45)
        self.assertAlmostEqual(job_module.gb_per_worker(10), 1.15)

    def test_a_spec_delta_sets_the_conformer_budget_and_the_last_one_wins(self):
        spec = {"mem_gb": 32, "args": ["--set", "max_conformers=30"]}
        self.assertEqual(job_module.spec_max_conformers(spec), 30)
        self.assertEqual(job_module.workers_for(spec, 16), 8)
        spec["args"] += ["--set", "max_conformers=10"]
        self.assertEqual(job_module.spec_max_conformers(spec), 10)
        self.assertEqual(
            job_module.spec_max_conformers({"args": []}),
            job_module.DEFAULT_MAX_CONFORMERS,
        )
        self.assertEqual(
            job_module.spec_max_conformers({"args": ["--set", "max_conformers=lots"]}),
            job_module.DEFAULT_MAX_CONFORMERS,
            "an unparseable delta must not crash a job body",
        )

    def test_the_duplicated_conformer_default_matches_the_config(self):
        self.assertEqual(
            Config().max_conformers,
            job_module.DEFAULT_MAX_CONFORMERS,
            "job.py must not import Config (torch), so the test guards the duplicate",
        )

    def test_the_eta_is_marked_when_it_overruns_the_walltime(self):
        job = monitor.Job(
            job_id="1.pbs", short_id="1", name="wsu_e10c30q0", state="R", queue="q_1d",
            node="alfrid5", elapsed=3600, limit=86400, ncpus=16, memory_gb=32,
        )
        self.assertEqual(monitor._eta_cell(job, {"eta_s": 90000.0}), "!25:00:00")
        self.assertEqual(monitor._eta_cell(job, {"eta_s": 600.0}), "10:00")
        self.assertEqual(monitor._eta_cell(job, {}), "-", "no epoch, no estimate")

    def test_the_setup_before_epoch_one_is_taken_out_of_the_rate(self):
        job = monitor.Job(
            job_id="1.pbs", short_id="1", name="w_e00q1", state="R", queue="q_1d",
            node="adan5", elapsed=3600, limit=86400,
        )
        # The run started 3600 s ago, so it began at 96400; prior.tsv landed 600 s in.
        self.assertEqual(monitor.head_seconds(job, "97000", 100000.0), 600.0)
        self.assertIsNone(monitor.head_seconds(job, "", 100000.0), "no prior.tsv yet")

    def test_the_eta_counts_the_arms_that_run_after_the_last_epoch(self):
        self.assertEqual(monitor.tail_seconds(5000), 36 * 60)
        self.assertEqual(monitor.tail_seconds(1000), 36 * 60 / 5, "the tail re-scores n_final")
        self.assertEqual(monitor.tail_seconds(None), 36 * 60, "unknown n_final: assume the default")

    def test_the_eta_leaves_out_the_setup_and_keeps_the_tail(self):
        job = monitor.Job(
            job_id="1.pbs", short_id="1", name="w_e00q1", state="R", queue="q_1d",
            node="adan5", elapsed=3600, limit=86400,
        )
        now = 100_000.0
        probe = {
            "rows": ["10\t0.5"],
            "header": ["Epoch"],
            "count": "11",
            "mtime": str(now - 60),
            "epochs": "70",
            "prior": str(now - 3600 + 600),
            "final": "5000",
        }
        with (
            patch.object(monitor.time, "time", return_value=now),
            patch.object(monitor, "probe_node", return_value=probe),
        ):
            report = monitor.job_report(job, 5)
        self.assertAlmostEqual(report["sec_per_epoch"], 300.0, msg="(3600 - 600) s over 10 epochs")
        self.assertAlmostEqual(
            report["eta_s"],
            60 * 300.0 + 36 * 60.0,
            msg="60 epochs left, plus the three arms and the figures",
        )

    def test_a_pbs_memory_request_is_read_as_whole_gigabytes(self):
        self.assertEqual(monitor._memory_gb("32gb"), 32)
        self.assertEqual(monitor._memory_gb(" 64gb"), 64)
        self.assertIsNone(monitor._memory_gb(""))

    def test_the_monitor_extracts_scratchdir_continuation_and_surfaces_probe_errors(self):
        qstat_text = (
            "Job Id: 25615509.pbs-m1.metacentrum.cz\n"
            "    Job_Name = dp_m1e02r1c30q0\n"
            "    Job_Owner = kolardavidcz@tarkil.grid.cesnet.cz\n"
            "    job_state = R\n"
            "    queue = q_2d\n"
            "    exec_host2 = fobos10.meta.zcu.cz:15002/3*16\n"
            "    Variable_List = PBS_O_HOST=tarkil.grid.cesnet.cz,\n"
            "\tSCRATCHDIR=/scratch/local.ssd/kolardavidcz/job_25615509.pbs-m1,\n"
            "\tSCRATCH_TYPE=ssd\n"
        )
        jobs = monitor.parse_qstat_full(qstat_text)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].user, "kolardavidcz")
        self.assertEqual(
            jobs[0].scratch_dir,
            "/scratch/local.ssd/kolardavidcz/job_25615509.pbs-m1",
        )

        with patch.object(monitor, "_run_probe_ssh", return_value=("", "ssh timed out after 30s")) as ssh:
            probe = monitor.probe_node(
                jobs[0].node,
                jobs[0].short_id,
                5,
                scratch_dir=jobs[0].scratch_dir,
                user=jobs[0].user,
            )
        script = ssh.call_args.args[0][-1]
        self.assertIn("HINT='/scratch/local.ssd/kolardavidcz/job_25615509.pbs-m1'", script)
        self.assertNotIn("/scratch*/*/*/job_", script)
        self.assertEqual(probe["probe_error"], "ssh timed out after 30s")

        printed = StringIO()
        with redirect_stdout(printed):
            monitor.print_human(jobs, [{"id": jobs[0].short_id, "state": "R", **probe}])
        self.assertIn("(node probe failed: ssh timed out after 30s)", printed.getvalue())

    def test_the_table_command_streams_the_local_monitor(self):
        with patch.object(submit_module.subprocess, "run") as run:
            run.return_value.returncode = 0
            with self.assertRaises(SystemExit):
                submit_module.table("rebuild_1")
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], "ssh", "the table is read on the login node")
        self.assertIn("--table", argv[-1])
        self.assertIn("rebuild_1", argv[-1])
        self.assertIn(
            b"--table",
            run.call_args.kwargs["input"],
            "the script travels over stdin, so no sync is needed to see the new columns",
        )

    def test_long_format_queue_state_is_parsed(self):
        text = """Queue: q_1d
    total_jobs = 5454
    state_count = Transit:0 Queued:3873 Held:0 Waiting:0 Running:1581 Exiting:0 Begun:0
    resources_max.walltime = 24:00:00

Queue: q_2d
    total_jobs = 5253
    state_count = Transit:0 Queued:4986 Held:0 Waiting:0 Running:267 Exiting:0 Begun:0
    resources_max.walltime = 48:00:00
"""
        depth = {entry.name: entry for entry in queues.parse_queues(text)}
        self.assertEqual(depth["q_1d"].running, 1581)
        self.assertEqual(depth["q_1d"].queued, 3873)
        self.assertEqual(depth["q_1d"].max_walltime, "24:00:00")
        self.assertAlmostEqual(depth["q_2d"].pressure, 4986 / 267)
        self.assertEqual(depth["q_1d"].total, 5454)


class MemoryReport(unittest.TestCase):
    """The worker budget in ``job.py`` is checked against what PBS measured, not trusted."""

    #: Three finished jobs in the exact shape ``qstat -x -f`` prints: one killed at its
    #: cgroup, one healthy 30-conformer job, one 20-conformer job that nearly filled 32 GB.
    QSTAT = """Job Id: 25435602.pbs-m1.metacentrum.cz
    Job_Name = p_m1e10r4c30q0
    resources_used.mem = 33554432kb
    resources_used.ncpus = 16
    resources_used.walltime = 15:37:05
    job_state = F
    Resource_List.mem = 32gb
    Resource_List.ncpus = 16
    Resource_List.walltime = 24:00:00
    Exit_status = 137
Job Id: 25446304.pbs-m1.metacentrum.cz
    Job_Name = p_m1e00r1c30q1
    resources_used.mem = 38676060kb
    resources_used.ncpus = 16
    resources_used.walltime = 08:46:40
    job_state = F
    Resource_List.mem = 64gb
    Resource_List.ncpus = 16
    Resource_List.walltime = 48:00:00
    Exit_status = 0
Job Id: 25446500.pbs-m1.metacentrum.cz
    Job_Name = p_m1e10r1c20q0
    resources_used.mem = 31641600kb
    resources_used.ncpus = 16
    resources_used.walltime = 07:10:00
    job_state = F
    Resource_List.mem = 32gb
    Resource_List.ncpus = 16
    Resource_List.walltime = 24:00:00
    Exit_status = 0
"""

    #: Old specs carry no ``workers``, so the pool is the allocated core count.
    SPECS = """### p_m1e10r4c30q0/spec.json
{"name": "p_m1e10r4c30q0", "args": ["--set", "max_conformers=30"], "mem_gb": 32, "source": "/rel", "revision": "abc"}
### p_m1e00r1c30q1/spec.json
{"name": "p_m1e00r1c30q1", "args": ["--set", "max_conformers=30"], "mem_gb": 64, "source": "/rel", "revision": "abc"}
### p_m1e10r1c20q0/spec.json
{"name": "p_m1e10r1c20q0", "args": [], "mem_gb": 32, "source": "/rel", "revision": "abc"}
### gone/spec.json
{not json
"""

    def _rows(self):
        jobs = submit_module.parse_qstat_full(self.QSTAT)
        return memreport.finished_from_jobs(jobs, memreport.specs_from_stream(self.SPECS))

    def test_both_pbs_memory_spellings_are_gigabytes(self):
        self.assertEqual(memreport.parse_mem("32gb"), 32.0)
        self.assertEqual(memreport.parse_mem("33554432kb"), 32.0)
        self.assertEqual(memreport.parse_mem("512mb"), 0.5)
        self.assertEqual(memreport.parse_mem("1024b"), 1024 / 1024**3)
        for empty in ("", "  ", "nonsense", "32 goats", None):
            self.assertIsNone(memreport.parse_mem(empty), empty)

    def test_an_exit_137_at_the_request_is_an_oom_kill_not_a_tight_fit(self):
        oom, healthy, tight = self._rows()
        self.assertEqual(oom.exit_status, 137)
        self.assertEqual(oom.verdict, "OOM (killed at the request)")
        self.assertAlmostEqual(oom.requested_gb, 32.0)
        self.assertAlmostEqual(oom.peak_gb, 32.0)
        self.assertAlmostEqual(oom.fill, 1.0)
        self.assertEqual(oom.conformers, 30)
        self.assertEqual(oom.workers, 16, "an old spec ran every allocated core")
        self.assertAlmostEqual(oom.per_worker_gb, 2.0)
        self.assertAlmostEqual(healthy.per_worker_gb, 38676060 / 1024**2 / 16, places=6)
        self.assertEqual(healthy.verdict, "ok")
        self.assertEqual(tight.verdict, "tight", "94% of the request has no headroom")

    def test_a_job_without_a_staged_spec_reports_no_workers_rather_than_guessing(self):
        jobs = submit_module.parse_qstat_full(self.QSTAT)
        rows = memreport.finished_from_jobs(jobs, {})
        self.assertEqual([row.workers for row in rows], [None, None, None])
        self.assertEqual([row.conformers for row in rows], [None, None, None])
        self.assertIsNone(rows[0].per_worker_gb)
        self.assertIsNone(rows[0].budget_gb)

    def test_a_rebuild_spec_measures_fill_but_not_the_budget(self):
        jobs = submit_module.parse_qstat_full(self.QSTAT)
        specs = {"p_m1e00r1c30q1": {"mode": "rebuild", "args": [], "mem_gb": 64}}
        row = memreport.finished_from_jobs(jobs, specs)[1]
        self.assertIsNone(row.workers, "a rebuild spans runs of different shapes")
        self.assertIsNone(row.conformers)
        self.assertIsNone(row.per_worker_gb)
        self.assertIsNotNone(row.fill)

    def test_the_summary_calibrates_the_budget_from_the_worst_measured_job(self):
        stats = memreport.summary(self._rows())
        self.assertEqual(
            stats["measured"], 2, "the OOM job's peak is truncated by its cgroup"
        )
        self.assertEqual(stats["oom"], ["p_m1e10r4c30q0"])
        self.assertAlmostEqual(
            stats["per_conformer"]["30"]["worst_gb_per_worker"], 38676060 / 1024**2 / 16
        )
        self.assertAlmostEqual(
            stats["per_conformer"]["20"]["worst_gb_per_worker"],
            31641600 / 1024**2 / 16,
            places=6,
        )
        self.assertEqual(
            stats["suggested_gb_per_conformer"],
            job_module.MEM_GB_PER_CONFORMER,
            "a measurement below the budget must not lower it",
        )

    def test_a_measurement_above_the_budget_raises_the_coefficient(self):
        heavy = memreport.Finished(
            job_id="1.pbs",
            name="heavy",
            state="F",
            exit_status=0,
            requested_gb=128.0,
            peak_gb=80.0,
            ncpus=16,
            workers=16,
            conformers=40,
        )
        self.assertEqual(heavy.verdict, "over its budget")
        stats = memreport.summary([heavy])
        self.assertEqual(stats["over_budget"], ["heavy"])
        self.assertAlmostEqual(stats["suggested_gb_per_conformer"], 0.13)

    def test_the_reported_pool_matches_what_the_cap_would_choose(self):
        spec = {"mem_gb": 32, "args": ["--set", "max_conformers=30"]}
        row = memreport.Finished(
            job_id="1.pbs",
            name="p_m1e10r4c30q0",
            state="F",
            exit_status=0,
            requested_gb=32.0,
            peak_gb=20.0,
            ncpus=16,
            workers=job_module.workers_for(spec, 16),
            conformers=job_module.spec_max_conformers(spec),
        )
        self.assertEqual(row.workers, 8)
        self.assertLessEqual(row.per_worker_gb, row.budget_gb)

    def test_a_job_that_finished_at_its_request_is_censored_like_an_oom_kill(self):
        # The six rebuild jobs all ended at exactly 32.0 GB, five killed and one complete:
        # both numbers come from the cgroup, so neither can confirm a budget.
        full = memreport.Finished(
            job_id="2.pbs",
            name="p_m1e10r1c20q1",
            state="F",
            exit_status=0,
            requested_gb=32.0,
            peak_gb=32.0,
            ncpus=16,
            workers=13,
            conformers=20,
        )
        self.assertTrue(full.censored)
        self.assertEqual(full.verdict, "censored at the request")
        stats = memreport.summary([full])
        self.assertEqual(stats["measured"], 0, "a full request is a floor, not a measurement")
        self.assertEqual(stats["censored"], ["p_m1e10r1c20q1"])
        bucket = stats["per_conformer"]["20"]
        self.assertIsNone(bucket["worst_gb_per_worker"])
        self.assertAlmostEqual(bucket["lower_bound_gb_per_worker"], 32.0 / 13)
        self.assertAlmostEqual(bucket["worst_total_gb"], 32.0)
        self.assertEqual(
            stats["suggested_gb_per_conformer"],
            job_module.MEM_GB_PER_CONFORMER,
            "a censored job cannot move the coefficient in either direction",
        )
        text = memreport._summary_text(stats)
        self.assertIn("floor", text)

    def test_the_total_peak_per_shape_is_reported_beside_the_per_worker_split(self):
        stats = memreport.summary(self._rows())
        self.assertAlmostEqual(
            stats["per_conformer"]["30"]["worst_total_gb"], 38676060 / 1024**2, places=6
        )
        self.assertAlmostEqual(
            stats["per_conformer"]["20"]["worst_total_gb"], 31641600 / 1024**2, places=6
        )


class Campaign(unittest.TestCase):

    def test_every_delta_is_a_setting_the_pipeline_accepts(self):
        for batch in campaign.BATCHES.values():
            for name, settings in campaign.runs(batch):
                cfg = config_from_args(campaign.deltas(settings))
                for key, wanted in settings.items():
                    self.assertEqual(getattr(cfg, key), wanted, f"{name}: {key}")
                scorers.reward_scheme(cfg.scheme)

    def test_a_batch_changes_the_reward_scheme_only_by_being_about_it(self):
        for name, batch in campaign.BATCHES.items():
            self.assertNotIn("scheme", batch.axes, name)
            schemes = {settings["scheme"] for _, settings in campaign.runs(batch)}
            self.assertEqual(len(schemes), 1, f"{name} mixes reward schemes: {schemes}")

    def test_job_names_are_unique_across_every_batch(self):
        names = [name for batch in campaign.BATCHES.values() for name, _ in campaign.runs(batch)]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        self.assertFalse(duplicated, f"a repeated name overwrites a spec on storage: {duplicated}")

    def test_no_run_sets_a_setting_the_job_owns(self):
        for batch in campaign.BATCHES.values():
            for job, settings in campaign.runs(batch):
                for reserved in submit_module.RESERVED:
                    self.assertNotIn(reserved, settings, job)

    def test_every_run_asks_for_more_memory_than_its_cell_was_measured_to_use(self):
        # True peaks from resources_used.mem, by (minimize, max_conformers).
        measured = {
            (False, 10): 22.7,
            (False, 20): 28.0,
            (False, 30): 27.8,
            (True, 10): 22.1,
            (True, 20): 31.2,
        }
        for cell, peak in measured.items():
            # Twice the peak: siblings of one configuration differ by ~5 GB.
            self.assertGreaterEqual(campaign.MEMORY_GB, peak * 2.0, f"minimize/c{cell}")
        # The ad-hoc default is the fast-to-place 32 GB request; the planned sweep includes
        # the ~40 GB heavy cell and deliberately buys headroom instead of queue speed.
        self.assertEqual(submit_module.Job.mem_gb, submit_module.DEFAULT_MEM_GB)
        self.assertLess(submit_module.Job.mem_gb, campaign.MEMORY_GB)

    def test_a_repeated_configuration_is_reported_as_a_replicate(self):
        by_name = {
            name: settings
            for batch in campaign.BATCHES.values()
            for name, settings in campaign.runs(batch)
        }
        for repeat, original in campaign.duplicates():
            self.assertNotEqual(repeat, original)
            self.assertEqual(by_name[repeat], by_name[original], f"{repeat} is not a replicate")


class CollapseVerdict(unittest.TestCase):
    """The triage labels collapse.py hands out, and the statistics they are built on."""

    @staticmethod
    def _stop_arm(unique_ratio, desired=0.9, top10=0.1, valid=0.99):
        return {
            "n": 5000, "valid_ratio": valid, "unique_ratio": unique_ratio,
            "top1_share": top10 / 10, "top10_share": top10, "desired_ratio": desired,
            "rocs_median": None, "rocs_max": None,
        }

    PRIOR = {"n": 5000, "valid_ratio": 0.95, "unique_ratio": 0.95, "top1_share": 0.0,
             "top10_share": 0.003, "desired_ratio": 0.13, "rocs_median": None, "rocs_max": None}
    CHEMISTRY = {"hac_median": 27.0, "mw_median": 365.0, "scaffolds": 100, "scaffold_top": 0.1}

    def _verdict(self, stop, prior=None, n=5000):
        return collapse.verdict(
            stop, prior or self.PRIOR, self.CHEMISTRY, self.CHEMISTRY, n
        )

    def test_a_unique_arm_that_learned_is_clean(self):
        result = self._verdict(self._stop_arm(0.9, desired=0.8))
        self.assertEqual(result["label"], "clean")
        self.assertFalse(result["flags"], "a clean run needs no caveats attached")

    def test_a_unique_arm_that_never_left_the_prior_is_unlearned(self):
        # High uniqueness with no desired gain is the quiet failure: still the prior.
        result = self._verdict(self._stop_arm(0.9, desired=0.14))
        self.assertEqual(result["label"], "unlearned")
        self.assertIn("no_learning", result["flags"])

    def test_uniqueness_below_the_cut_is_collapse_whatever_the_reward(self):
        # The collapsed cluster sits at 0.25-0.33 unique with desired ~0.9: one series.
        result = self._verdict(self._stop_arm(0.25, desired=0.9))
        self.assertEqual(result["label"], "collapsed")
        self.assertIn("collapse", result["flags"])

    def test_a_series_lock_collapses_even_above_the_uniqueness_cut(self):
        # 0.5 unique but the top 10 are 70 % of the draw: it passes the cut, one finding.
        result = self._verdict(self._stop_arm(0.5, desired=0.9, top10=0.7))
        self.assertEqual(result["label"], "collapsed")
        self.assertIn("series_lock", result["flags"])

    def test_between_the_cuts_is_concentrated_not_collapsed(self):
        result = self._verdict(self._stop_arm(0.5, desired=0.9, top10=0.2))
        self.assertEqual(result["label"], "concentrated")

    def test_validity_loss_alone_cannot_label_a_run_clean(self):
        result = self._verdict(self._stop_arm(0.9, desired=0.8, valid=0.6))
        self.assertEqual(result["label"], "collapsed")
        self.assertIn("validity_collapse", result["flags"])

    def test_fragment_drift_is_flagged_from_the_heavy_atom_medians(self):
        thin = {"hac_median": 18.0, "mw_median": 250.0, "scaffolds": 50, "scaffold_top": 0.1}
        result = collapse.verdict(
            self._stop_arm(0.9, desired=0.8), self.PRIOR, thin, self.CHEMISTRY, 5000
        )
        self.assertIn("fragment_drift", result["flags"])

    def test_a_pilot_arm_is_never_judged(self):
        # Uniqueness at n=10 means nothing, or the smoke runs read as the most diverse.
        result = self._verdict(self._stop_arm(1.0, desired=0.5), n=10)
        self.assertEqual(result["label"], "pilot")

    def test_a_short_arm_is_incomplete_not_collapsed(self):
        # A walltime kill mid-write leaves a partial table; that is a rebuild, not a verdict.
        stop = self._stop_arm(0.2, desired=0.9)
        stop["n"] = 2000
        result = self._verdict(stop, n=5000)
        self.assertEqual(result["label"], "incomplete")

    def test_arm_stats_follow_write_arms_conventions(self):
        # The manifest's own definition, so the atlas and the manifest cannot disagree.
        frame = pd.DataFrame(
            {
                "Valid": [1, 1, 1, 1, 0],
                "Desired": [1, 1, 1, 0, 0],
                "Canonical": ["CCO", "CCO", "CCO", "CCN", ""],
                "RDKit_Aggregate_1refs_TanimotoCombo": [1.4, 1.4, 1.4, 1.0, 0.0],
            }
        )
        stats = collapse.arm_stats(frame, "RDKit_Aggregate_1refs_TanimotoCombo", 2.0)
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["unique_ratio"], 0.4)  # CCO and CCN of five draws
        self.assertAlmostEqual(stats["desired_ratio"], 0.2)  # CCO alone, once
        self.assertAlmostEqual(stats["rocs_median"], 2.4)  # published scale, deduped: median of 2.8 and 2.0
        self.assertAlmostEqual(stats["top1_share"], 0.6)

    def test_the_frontier_ignores_runs_the_verdict_cannot_trust(self):
        # Pilots would dominate (desired, unique) for free, and the frontier is the highlight.
        def run(name, desired, unique, verdict="clean", n=5000):
            return {
                "run": name, "verdict": verdict, "n_expected": n, "arms": {"stop": {
                    "n": n, "desired_ratio": desired, "unique_ratio": unique}},
                "axes": {},
            }

        records = [
            run("real", 0.6, 0.8),
            run("pilot", 1.0, 1.0, verdict="pilot", n=10),
            run("short", 0.9, 0.9, verdict="incomplete", n=2000),
            run("dominated", 0.5, 0.7),
        ]
        self.assertEqual(collapse._frontier(records), ["real"])

    def test_the_frontier_is_stratified_per_family(self):
        def run(name, desired, unique, qed=False):
            return {
                "run": name,
                "verdict": "clean",
                "n_expected": 5000,
                "arms": {"stop": {"n": 5000, "desired_ratio": desired, "unique_ratio": unique}},
                "axes": {"include_qed": qed},
            }

        records = [
            run("rocs_top", 0.85, 0.90, qed=False),
            run("qed_top", 0.72, 0.85, qed=True),
            run("qed_dominated", 0.65, 0.80, qed=True),
        ]
        self.assertEqual(collapse._frontier(records), ["rocs_top", "qed_top"])


class TreeAtlas(unittest.TestCase):
    """What the tree atlas celebrates, what it refuses to, and which runs it counts."""

    @staticmethod
    def _scan_run(name, verdict="clean", desired=0.5, unique=0.8, qed=False,
                  gmean_desired=0.0, n=5000):
        return {
            "run": name, "repo": "current", "legacy": False, "state": "complete",
            "verdict": verdict, "flags": [], "reasons": [],
            "axes": {"scheme": "PRCD", "epsilon": 0.05, "minimize": True,
                     "reference_conformers": 4, "max_conformers": 10,
                     "include_qed": qed, "color_ff": "fdef", "alignment_shape_weight": 0.5},
            "n_expected": n, "hours": 1.0, "epochs_run": 70,
            "arms": {"stop": {"desired_ratio": desired, "unique_ratio": unique},
                     "gmean": {"desired_ratio": gmean_desired}},
            "chemistry": {}, "curve": {}, "frontier": False,
        }

    def test_medals_rank_by_stop_arm_desired_and_skip_the_unmedallable(self):
        # "Read this run first": it follows the stop arm, never gmean, and never a collapsed
        # arm whose desired ratio is one series counted 5000 times.
        scan = {"generated": "now", "roots": [], "since": "20261110", "totals": {},
                "counts": {}, "runs": [
                    self._scan_run("winner", desired=0.8),
                    self._scan_run("second", desired=0.7, gmean_desired=0.95),
                    self._scan_run("collapsed_but_shiny", verdict="collapsed",
                                   desired=0.99, gmean_desired=1.0),
                    self._scan_run("pilot", verdict="pilot", desired=1.0, n=10),
                    self._scan_run("third", desired=0.6),
                    self._scan_run("fourth", desired=0.55),
                ]}
        payload = atlas_v2.tree_payload(scan)
        by_name = {r["run_id"]: r for r in payload["runs"]}
        self.assertEqual(by_name["winner"]["rank"], 1)  # gmean 0.95 on "second" loses
        self.assertEqual(by_name["second"]["rank"], 2)
        self.assertEqual(by_name["third"]["rank"], 3)
        self.assertNotIn("rank", by_name["collapsed_but_shiny"])
        self.assertNotIn("rank", by_name["pilot"])
        self.assertNotIn("rank", by_name["fourth"])  # three medals per family, no more

    def test_factors_fold_the_axes_onto_the_tree_floors(self):
        factors = atlas_v2._factors(
            {"scheme": "WS", "epsilon": 0.05, "minimize": False, "reference_conformers": 1,
             "max_conformers": 20, "color_ff": "oe_mills_dean", "alignment_shape_weight": 0.3}
        )
        self.assertEqual(factors, {
            "reward": "WS", "epsilon": "0.05", "geometry": "K1 · raw", "budget": "C20",
            "color": "oe_mills_dean", "shape_color": "w 0.3",
        })

    def test_tree_payload_deduplicates_runs_and_prefers_active_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "new_runs" / "20261112_0926_w_e00q1"
            stale = root / "pilots_and_other" / "20261112_0926_w_e00q1"
            active.mkdir(parents=True)
            stale.mkdir(parents=True)
            dedup = atlas_v2._dedup_run_dirs([stale, active])
            self.assertEqual(dedup["20261112_0926_w_e00q1"], active)
            scan = {
                "generated": "now",
                "roots": [],
                "since": "20261110",
                "totals": {},
                "counts": {},
                "runs": [
                    self._scan_run("20261112_0926_w_e00q1", desired=0.5),
                    self._scan_run("20261112_0926_w_e00q1", desired=0.4),
                ],
            }
            payload = atlas_v2.tree_payload(scan)
            self.assertEqual(len(payload["runs"]), 1)

    def test_the_scan_counts_only_runs_since_the_restart(self):
        # The 10.11 rule: WITH_BUGS runs and first probes stay out, whatever root holds them.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("20261108_1200_old_regime", "20261111_0400_new",
                         "20261112_0100_newer"):
                run = root / name
                run.mkdir()
                (run / "manifest.json").write_text(json.dumps({
                    "state": "complete",
                    "config": {"scheme": "PRCD", "epsilon": 0.05, "n_final": 10},
                }))
            collapse.build([root], root / "atlas.html", since="20261110")
            payload = json.loads((root / "collapse_scan.json").read_text())
            self.assertEqual([r["run"] for r in payload["runs"]],
                             ["20261111_0400_new", "20261112_0100_newer"])
            self.assertEqual(payload["since"], "20261110")

    def test_the_arm_layout_not_a_missing_file_decides_the_schema(self):
        # A current run whose prior.tsv was never downloaded keeps this repo's schema;
        # reading it as legacy rewrites its axes from reward_scheme and pins ROCS to 1.0.
        with tempfile.TemporaryDirectory() as tmp:
            current, legacy = Path(tmp) / "20261113_0100_current", Path(tmp) / "20260901_0100_old"
            current.mkdir()
            legacy.mkdir()
            (legacy / "raw_data").mkdir()
            self.assertFalse(collapse.is_legacy_layout(current))
            self.assertTrue(collapse.is_legacy_layout(legacy))

    def test_a_running_job_is_not_on_the_rebuild_queue(self):
        # A live job owes no arm yet; only a run that stopped without one is rebuildable.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "20261113_0200_live"
            run.mkdir()
            (run / "manifest.json").write_text(json.dumps({
                "state": "running", "config": {"scheme": "WS", "n_final": 4},
            }))
            collapse.build([root], root / "collapse_atlas.html", since="20261110")
            record = json.loads((root / "collapse_scan.json").read_text())["runs"][0]
            self.assertNotIn("missing", record)
            self.assertEqual(record["axes"]["scheme"], "WS")

    def test_the_scan_carries_hierarchical_diversity_and_effective_desired_yield(self):
        # Judged on the stop arm only: the EDY is the stop arm's desired fraction times its
        # effective scaffold families, normalised by the expected draw count.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261112_0300_hier"
            run.mkdir()
            columns = ["SMILES", "Canonical", "Valid", "Desired", "SA_raw"]
            pd.DataFrame({
                "SMILES": ["CCO", "CCN"], "Canonical": ["CCO", "CCN"],
                "Valid": [1, 1], "Desired": [0, 0], "SA_raw": [1.0, 1.0],
            }).to_csv(run / "prior.tsv", sep="\t", index=False, columns=columns)
            pd.DataFrame({
                "SMILES": ["c1ccccc1C", "c1ccncc1C", "C1CCCCC1C", "CCO"],
                "Canonical": ["c1ccccc1C", "c1ccncc1C", "C1CCCCC1C", "CCO"],
                "Valid": [1, 1, 1, 1], "Desired": [1, 1, 0, 0], "SA_raw": [1.0] * 4,
            }).to_csv(run / "final_desired_ratio_at_stop.tsv", sep="\t", index=False,
                      columns=columns)
            (run / "manifest.json").write_text(json.dumps({
                "state": "complete", "config": {"scheme": "PRCD", "n_final": 4},
            }))
            profile = {
                "version": diversity.DIVERSITY_VERSION,
                "arms": {
                    "prior": {},
                    "stop": {
                        "effective_scaffolds": 3.0,
                        "scaffold_internal_diversity": 0.4,
                        "sidechain_internal_diversity": 0.7,
                        "scaffold_entropy_ratio": 0.6,
                    },
                },
                "sources": diversity._sources(run),
            }
            (run / "cache_stats").mkdir()
            (run / "cache_stats" / "diversity.json").write_text(json.dumps(profile))
            record = collapse.scan_run(run, legacy=False)
            levelled = record["diversity"]
            self.assertEqual(levelled["scaffold_internal_diversity"], 0.4)
            self.assertEqual(levelled["sidechain_internal_diversity"], 0.7)
            self.assertEqual(levelled["scaffold_entropy_ratio"], 0.6)
            # Stop arm: 2 desired of 4 draws, 3.0 effective scaffolds -> 0.5 * 3 / 4.
            self.assertAlmostEqual(record["arms"]["stop"]["desired_ratio"], 0.5)
            self.assertAlmostEqual(levelled["effective_desired_yield"], 0.375)


class DiversityProfile(unittest.TestCase):
    """The chemical-diversity metrics and the cache that keeps them cheap."""

    @staticmethod
    def _frame(rows):
        # rows: (canonical, count, desired)
        return pd.DataFrame(
            [r for canonical, count, desired in rows for r in
             [(canonical, desired)] * count],
            columns=["Canonical", "Desired"],
        ).assign(Valid=1)

    def test_effective_molecules_counts_a_repeated_series_once(self):
        # 5,000 draws of 5 distinct molecules, 1,000 each: 5 effective findings, not 5,000.
        uniform = diversity.ArmUniques(self._frame([(f"C{'C' * i}O", 1, 1) for i in range(10)]))
        self.assertAlmostEqual(diversity._entropy_shannon(uniform.counts), 10.0)
        repeated = diversity.ArmUniques(self._frame([("CCO", 5, 1), ("CCCO", 5, 0)]))
        self.assertAlmostEqual(diversity._entropy_shannon(repeated.counts), 2.0)

    def test_a_collapsed_arm_has_no_effective_scaffolds_left(self):
        # The same scaffold wearing different hats: many canonicals, one family.
        hats = [f"c1ccc(C{'C' * i})cc1" for i in range(6)]
        uniques = diversity.ArmUniques(self._frame([(smi, 1, 1) for smi in hats]))
        profile = diversity.arm_profile(uniques)
        self.assertEqual(profile["n_unique"], 6)
        self.assertEqual(profile["scaffolds"], 1)
        self.assertAlmostEqual(profile["effective_scaffolds"], 1.0)
        self.assertLess(profile["internal_diversity"], 0.5)

    def test_pairwise_statistics_match_a_direct_similarity(self):
        # Two molecules: every pairwise statistic is that one similarity, to 4 places.
        methanol, ethanol = "CO", "CCO"
        fp = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048)
              for s in (methanol, ethanol)]
        expected = DataStructs.TanimotoSimilarity(*fp)
        profile = diversity._pairwise_profile(fp)
        self.assertAlmostEqual(profile["nn_sim_max"], expected, places=4)
        self.assertAlmostEqual(profile["nn_sim_p50"], expected, places=4)
        self.assertAlmostEqual(profile["nn_sim_p90"], expected, places=4)
        self.assertAlmostEqual(profile["internal_diversity"], 1 - expected, places=4)

    def test_prior_echo_of_a_molecule_the_prior_already_held(self):
        # A stop arm that regurgitates the prior: closest prior similarity is itself.
        prior = diversity.ArmUniques(self._frame([("CCO", 1, 0), ("c1ccccc1O", 1, 0)]))
        stop = diversity.ArmUniques(self._frame([("CCO", 3, 1)]))
        cross = diversity._cross_profile(stop.fingerprints, prior.fingerprints)
        self.assertAlmostEqual(cross["prior_sim_p50"], 1.0)
        self.assertAlmostEqual(cross["prior_echo_rate"], 1.0)
        self.assertAlmostEqual(cross["novelty_rate"], 0.0)

    def test_the_cache_is_fresh_only_while_its_sources_are(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "prior.tsv").write_text(
                self._frame([("CCO", 1, 0)]).to_csv(sep="\t", index=False))
            profile = diversity.profile_run(run)
            self.assertIsNotNone(profile)
            cache = run / "cache_stats"
            cache.mkdir()
            profile["sources"] = diversity._sources(run)
            (cache / "diversity.json").write_text(json.dumps(profile))
            self.assertTrue(diversity.profile_is_fresh(run))
            self.assertEqual(diversity.load_profile(run), profile)
            (run / "prior.tsv").write_text(  # same table plus one molecule: stale now
                self._frame([("CCO", 1, 0), ("CCCO", 1, 0)]).to_csv(sep="\t", index=False))
            self.assertFalse(diversity.profile_is_fresh(run))
            self.assertIsNone(diversity.load_profile(run))

    def test_the_thumbnail_shares_axes_between_stop_and_prior(self):
        prior = diversity.ArmUniques(self._frame(
            [(f"C{'C' * i}N", 1, 0) for i in range(12)]))
        stop = diversity.ArmUniques(self._frame(
            [(f"C{'C' * i}O", 1, 1) for i in range(12)]))
        thumb = diversity._thumb_coordinates(stop, prior)
        self.assertIsNotNone(thumb)
        self.assertEqual(len(thumb["stop"]["x"]), len(thumb["stop"]["desired"]))
        self.assertEqual(len(thumb["prior"]["x"]), len(thumb["stop"]["x"]))
        self.assertLessEqual(sum(thumb["explained"]), 1.0 + 1e-9)
        self.assertTrue(all(d == 1 for d in thumb["stop"]["desired"]))

    def test_scaffold_diversity_is_blind_to_decoration(self):
        # One benzene scaffold, five different side chains: the molecules differ and the
        # whole-molecule layer says so, but the arm holds a single scaffold family.
        hats = [f"c1ccc(C{'C' * i})cc1" for i in range(1, 6)]
        profile = diversity.arm_profile(
            diversity.ArmUniques(self._frame([(smi, 1, 1) for smi in hats]))
        )
        self.assertEqual(profile["scaffolds"], 1)
        self.assertEqual(profile["scaffold_internal_diversity"], 0.0)
        self.assertGreater(profile["internal_diversity"], 0.0)
        self.assertGreater(profile["sidechain_internal_diversity"], 0.0)

    def test_sidechain_diversity_is_blind_to_the_scaffold(self):
        # The mirror case: four ring systems wearing the same ethyl decoration. Breadth in
        # the scaffolds, none in the side chains — the layers must disagree by design.
        skeletons = ["c1ccccc1CC", "c1ccncc1CC", "c1ccc2ccccc2c1CC", "C1CCCCC1CC"]
        profile = diversity.arm_profile(
            diversity.ArmUniques(self._frame([(smi, 1, 1) for smi in skeletons]))
        )
        self.assertEqual(profile["scaffolds"], len(skeletons))
        self.assertGreater(profile["scaffold_internal_diversity"], 0.0)
        self.assertEqual(profile["sidechain_internal_diversity"], 0.0)

    def test_scaffold_entropy_ratio_is_scaffold_breadth_per_effective_molecule(self):
        # Ten uniform draws over one scaffold: 10 effective molecules, 1 effective family.
        hats = [f"c1ccc(C{'C' * i})cc1" for i in range(1, 11)]
        profile = diversity.arm_profile(
            diversity.ArmUniques(self._frame([(smi, 1, 1) for smi in hats]))
        )
        self.assertAlmostEqual(profile["effective_molecules"], 10.0)
        self.assertAlmostEqual(profile["effective_scaffolds"], 1.0)
        self.assertAlmostEqual(profile["scaffold_entropy_ratio"], 0.1)

    def test_effective_desired_yield_prices_reward_in_scaffold_families(self):
        # Same desired fraction (0.4), same draw count (5): the arm with five scaffold
        # families yields five times the distinct desired chemistry of the one with one.
        hats = [f"c1ccc(C{'C' * i})cc1" for i in range(1, 6)]
        skeletons = ["c1ccccc1CC", "c1ccncc1CC", "c1ccc2ccccc2c1CC", "C1CCCCC1CC", "c1ccoc1CC"]
        flags = [1, 1, 0, 0, 0]
        one_family = diversity.arm_profile(diversity.ArmUniques(
            self._frame([(smi, 1, flag) for smi, flag in zip(hats, flags, strict=True)])))
        five_families = diversity.arm_profile(diversity.ArmUniques(
            self._frame([(smi, 1, flag) for smi, flag in zip(skeletons, flags, strict=True)])))
        self.assertAlmostEqual(one_family["effective_desired_yield"], 0.4 / 5)
        self.assertAlmostEqual(
            five_families["effective_desired_yield"],
            5 * one_family["effective_desired_yield"],
        )


class DefaultColourAndRocsScaleTests(unittest.TestCase):
    def test_workers_returns_int_and_ignores_omp_single_thread_cap(self):
        cfg = small(n_jobs=-1)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "PBS_NUM_PPN": "8"}, clear=False):
            count = scorer_utils.workers(cfg)
            self.assertIsInstance(count, int)
            self.assertEqual(count, 8)

    def test_combo_rocs_chunks_internally_without_changing_scores_or_components(self):
        smiles = ["CCO", "CCN", "CCC", "CCO", "c1ccccc1"]
        with tempfile.TemporaryDirectory() as directory:
            cfg = small(n_jobs=1, minimize=False)
            ref = conformers.build_reference(cfg, Path(directory) / "ref.sdf")
            scorer = rocs.ComboROCSScorer(
                conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                references=ref,
                score_type="TanimotoCombo",
                color_ff=cfg.color_ff,
                n_jobs=cfg.n_jobs,
                show_progress=False,
                alignment_shape_weight=cfg.alignment_shape_weight,
            )
            whole = scorer.getScores(smiles)
            whole_comp = dict(scorer.components)
            with patch.object(rocs, "SCORE_CHUNK", 2):
                chunked = scorer.getScores(smiles)
                chunked_comp = dict(scorer.components)
        np.testing.assert_allclose(chunked, whole, atol=1e-9)
        self.assertEqual(set(chunked_comp), set(whole_comp))
        for key in whole_comp:
            np.testing.assert_allclose(chunked_comp[key], whole_comp[key], atol=1e-9)

    def test_mixed_scale_rebuilt_arms_and_missing_scale_report_on_zero_to_two(self):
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
        # Mixed scales without rocs_reward_scale: prior is [0, 2], rebuilt stop is [0, 1].
        self.assertEqual(analysis_helpers.frame_rocs_scale(prior, col, {}), 1.0)
        self.assertEqual(analysis_helpers.frame_rocs_scale(rebuilt_stop, col, {}), 2.0)
        self.assertEqual(analysis_helpers.threshold_rocs_scale({}, prior, col), 1.0)
        self.assertEqual(analysis_helpers.threshold_rocs_scale({}, halved_prior, col), 2.0)

        enriched_stop = analysis_helpers.enrich_descriptors(rebuilt_stop, col, "", {})
        self.assertEqual(list(enriched_stop["ROCS"]), [1.6, 1.2])
        # Epochs lack Shape/Color components and inherit from prior when rocs_reward_scale is absent.
        epochs = halved_prior[["SMILES", "Valid", col]]
        enriched_ep = analysis_helpers.enrich_descriptors(epochs, col, "", {}, prior=halved_prior)
        self.assertEqual(list(enriched_ep["ROCS"]), [1.4, 0.8])


class NestedLayoutAndPullTests(unittest.TestCase):
    @staticmethod
    def _make_run(path: Path, *, state: str = "complete", with_stop: bool = True) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.json").write_text(
            json.dumps(
                {
                    "state": state,
                    "config": {
                        "scheme": "PRCD",
                        "epsilon": 0.05,
                        "minimize": True,
                        "reference_conformers": 4,
                        "max_conformers": 20,
                        "include_qed": False,
                        "color_ff": "default",
                        "alignment_shape_weight": 0.5,
                        "rocs_reward_scale": 2.0,
                        "n_final": 2,
                    },
                }
            )
        )
        prior = pd.DataFrame(
            {
                "SMILES": ["CCO", "CCN"],
                "Canonical": ["CCO", "CCN"],
                "Valid": [1, 1],
                "Desired": [0, 0],
                "RDKit_Aggregate_4refs_TanimotoCombo": [0.4, 0.3],
                "ShapeTanimoto": [0.5, 0.4],
                "ColorTanimoto": [0.3, 0.2],
                "SA_raw": [2.0, 2.0],
            }
        )
        prior.to_csv(path / "prior.tsv", sep="\t", index=False)
        if with_stop:
            stop = prior.assign(
                SMILES=["c1ccccc1O", "c1ccncc1O"],
                Canonical=["Oc1ccccc1", "Oc1cccnc1"],
                Desired=[1, 1],
                RDKit_Aggregate_4refs_TanimotoCombo=[0.8, 0.7],
                ShapeTanimoto=[1.0, 0.9],
                ColorTanimoto=[0.6, 0.5],
            )
            stop.to_csv(path / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)

    def test_iter_run_dirs_finds_nested_runs_and_skips_internal_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = root / "Pareto" / "K4_opt" / "C20" / "e05" / "20261114_0100_dp_m1e05q0"
            run_b = root / "new_runs" / "20261114_0200_dw_m1e05q0"
            self._make_run(run_a)
            self._make_run(run_b)
            # Decoy internal directories must never be descended into or treated as runs.
            for decoy in (
                root / "conformer" / "fake",
                root / "rebuild_logs" / "fake",
                run_a / "models" / "nested",
            ):
                decoy.mkdir(parents=True, exist_ok=True)
                (decoy / "manifest.json").write_text('{"state": "complete"}')
            found = analysis_helpers.iter_run_dirs(root)
            self.assertEqual(found, [run_a, run_b])

    def test_organized_complete_runs_excludes_organized_complete_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            new_runs = root / "new_runs"
            done_org = root / "Pareto" / "20261114_0100_dp_done"
            running_org = root / "Pareto" / "20261114_0101_dp_running"
            no_arm_org = root / "Pareto" / "20261114_0102_dp_noarm"
            done_new = new_runs / "20261114_0103_dp_in_new"
            self._make_run(done_org, state="complete", with_stop=True)
            self._make_run(running_org, state="running", with_stop=True)
            self._make_run(no_arm_org, state="complete", with_stop=False)
            self._make_run(done_new, state="complete", with_stop=True)

            skipped = submit_module._organized_complete_runs(root, new_runs)
            self.assertEqual(skipped, ["20261114_0100_dp_done"])

    def test_pull_prunes_empty_dirs_and_respects_studies_and_pull_ignore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_root = base / "_david" / "output"
            studies_root = base / "_david" / "studies"
            new_runs = out_root / "new_runs"
            done_rl = out_root / "QED" / "PRCD" / "20261114_0100_dp_done"
            self._make_run(done_rl, state="complete", with_stop=True)
            study_done = studies_root / "conformer" / "20261204_0212_conforge_ablation_v1"
            study_done.mkdir(parents=True)
            (study_done / "summary.json").write_text("{}")
            (out_root / ".pull_ignore").write_text(
                "# deleted pilots\n20261111_0358_probe_fix\n\n20261112_0139_smoke_ws_opt # inline\n"
            )

            skipped = submit_module._organized_complete_runs(
                out_root, new_runs, studies_root=studies_root
            )
            self.assertEqual(
                skipped,
                [
                    "20261111_0358_probe_fix",
                    "20261112_0139_smoke_ws_opt",
                    "20261114_0100_dp_done",
                    "20261204_0212_conforge_ablation_v1",
                ],
            )

            captured: list[list[str]] = []

            def _fake_run(cmd, check=False):
                captured.append(list(cmd))

            with (
                patch.object(submit_module, "PROJECT_ROOT", base),
                patch.object(submit_module, "remote", return_value="ok"),
                patch.object(submit_module.subprocess, "run", side_effect=_fake_run),
            ):
                submit_module.pull("conforge_ablation_v1")
                submit_module.pull(None)

            self.assertEqual(len(captured), 2)
            # Both --name and bare pull must pass -m (--prune-empty-dirs) to rsync.
            self.assertIn("-azm", captured[0])
            self.assertIn("-azm", captured[1])
            self.assertIn("--exclude=/20261111_0358_probe_fix/", captured[1])
            self.assertIn("--exclude=/20261204_0212_conforge_ablation_v1/", captured[1])

    def test_collapse_atlas_handles_nested_single_arm_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "Pareto" / "K4_opt" / "C20" / "e05" / "20261114_0100_dp_m1e05q0"
            self._make_run(run, state="complete", with_stop=True)
            profile = {
                "version": diversity.DIVERSITY_VERSION,
                "arms": {"prior": {}, "stop": {"effective_scaffolds": 2.0}},
                "sources": diversity._sources(run),
            }
            (run / "cache_stats").mkdir()
            (run / "cache_stats" / "diversity.json").write_text(json.dumps(profile))

            scan_path = collapse.build([root], since="20261110")
            scan = json.loads(scan_path.read_text())
            self.assertEqual(len(scan["runs"]), 1)
            with patch.object(atlas_v2, "OUTPUT_ROOT", root):
                payload = atlas_v2.tree_payload(scan)
            self.assertEqual(len(payload["runs"]), 1)
            self.assertIn("diversity", payload["runs"][0])



class SignalHandlingTests(unittest.TestCase):
    def test_job_main_waits_for_child_checkpoint_before_copy_results(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            storage = root / "storage"
            release = root / "release"
            (release / "_david" / "code").mkdir(parents=True)
            (release / "_david" / "code" / "run.py").write_text("# stub\n")
            (storage / ".venv" / "bin").mkdir(parents=True)
            py_stub = storage / ".venv" / "bin" / "python"
            py_stub.symlink_to(sys.executable)
            spec = root / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "name": "sig_test",
                        "args": [],
                        "source": str(release),
                        "revision": "deadbeef",
                    }
                )
            )
            child_script = root / "child.py"
            child_script.write_text(
                "import pathlib, signal, sys, time\n"
                "out = pathlib.Path(sys.argv[1])\n"
                "(out / 'models').mkdir(parents=True, exist_ok=True)\n"
                "def handler(signum, frame):\n"
                "    time.sleep(0.15)\n"
                "    (out / 'models' / 'desired_ratio_at_stop.pkg').write_text('checkpoint')\n"
                "    raise SystemExit(128 + signum)\n"
                "signal.signal(signal.SIGTERM, handler)\n"
                "print('ready', flush=True)\n"
                "while True:\n"
                "    time.sleep(0.05)\n"
            )
            harness = root / "run_job.py"
            harness.write_text(
                "import os, sys\n"
                "from _david.code.metacentrum import job\n"
                "job.commands_for = lambda py, out_root, *_a: [[sys.executable, "
                f"{str(child_script)!r}, str(out_root / '20261115_0000_sig_test')]]\n"
                "job.clean_scratch = lambda s: None\n"
                "raise SystemExit(job.main())\n"
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(PROJECT_ROOT),
                "PBS_JOBID": "1.pbs",
                "SCRATCHDIR": str(scratch),
                "STORAGE_DIR": str(storage),
                "RUN_SPEC": str(spec),
                "NCPUS": "1",
            }
            with subprocess.Popen(
                [sys.executable, str(harness)],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                for line in iter(proc.stdout.readline, ""):
                    if line.strip() == "ready":
                        break
                proc.terminate()
                code = proc.wait(timeout=15)
            self.assertEqual(code, 143)
            copied = storage / "_david" / "output" / "20261115_0000_sig_test" / "models" / "desired_ratio_at_stop.pkg"
            self.assertTrue(copied.is_file(), "SIGTERM checkpoint must survive into copy_results")
            self.assertEqual(copied.read_text(), "checkpoint")


class HealthAndCacheTests(unittest.TestCase):
    def _arm_table(self, n: int = 10) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "SMILES": [f"C{'C' * (i % 4)}O" for i in range(n)],
                "Canonical": [f"C{'C' * (i % 4)}O" for i in range(n)],
                "Valid": [1] * n,
                "Desired": [1 if i % 2 == 0 else 0 for i in range(n)],
                "SA_raw": [2.2 + 0.1 * (i % 5) for i in range(n)],
                "RDKit_EGCG": [0.4 + 0.02 * i for i in range(n)],
                "SA": [0.9] * n,
            }
        )

    def _base_manifest(self, run_dir: Path, state: str = "complete") -> None:
        cfg = {
            "scheme": "PRCD",
            "epsilon": 0.02,
            "minimize": True,
            "reference_conformers": 4,
            "max_conformers": 20,
            "include_qed": False,
            "n_prior": 10,
            "n_final": 10,
            "objectives": ["RDKit_EGCG", "SA"],
            "thresholds": [0.45, 1.0],
            "rocs_reward_scale": 2.0,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg))
        (run_dir / "manifest.json").write_text(
            json.dumps({"run": run_dir.name, "state": state, "config": cfg})
        )

    def test_health_classifies_all_failure_stages_and_caches(self):
        from _david.code.analysis import health

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) no_model_saved (forkserver failure)
            r1 = root / "20261116_0100_dp_fail"
            r1.mkdir()
            self._base_manifest(r1, state="failed")
            (r1 / "run.log").write_text(
                "2026-11-16 01:00:00 ERROR _david: 16 cores were requested but no worker can start.\n"
            )

            # 2) no_eval_dataset (stop model saved, stop TSV missing)
            r2 = root / "20261116_0101_dp_nodata"
            (r2 / "models").mkdir(parents=True)
            self._base_manifest(r2, state="running")
            self._arm_table(10).to_csv(r2 / "prior.tsv", sep="\t", index=False)
            (r2 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            (r2 / "run.log").write_text(
                "2026-11-16 01:00:00 INFO _david: training summary: {'epochs_run': 70}\n"
            )

            # 3) missing_figures_or_report (TSVs complete, only 3 PNGs)
            r3 = root / "20261116_0102_dp_nofigs"
            (r3 / "models").mkdir(parents=True)
            (r3 / "figures").mkdir()
            self._base_manifest(r3, state="complete")
            self._arm_table(10).to_csv(r3 / "prior.tsv", sep="\t", index=False)
            self._arm_table(10).to_csv(r3 / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (r3 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            for slot in ("01_a.png", "02_b.png", "03_c.png"):
                (r3 / "figures" / slot).write_bytes(b"png")

            # 4) healthy (TSVs complete, all 9 PNG slots + report.md)
            r4 = root / "20261116_0103_dp_ok"
            (r4 / "models").mkdir(parents=True)
            (r4 / "figures").mkdir()
            self._base_manifest(r4, state="complete")
            self._arm_table(10).to_csv(r4 / "prior.tsv", sep="\t", index=False)
            self._arm_table(10).to_csv(r4 / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (r4 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            (r4 / "report.md").write_text("# report\n")
            for i in range(1, 10):
                (r4 / "figures" / f"{i:02d}_fig.png").write_bytes(b"png")

            payload = health.check_health(root)
            self.assertEqual(
                payload["counts"],
                {
                    "no_model_saved": 1,
                    "no_eval_dataset": 1,
                    "missing_figures_or_report": 1,
                    "healthy": 1,
                },
            )
            by_run = {row["run"]: row for row in payload["runs"]}
            self.assertIn("forkserver_pool_failure", by_run[r1.name]["reason"])
            self.assertIn("submit submit --name dp_fail", by_run[r1.name]["command"])
            self.assertIn("epsilon=0.02", by_run[r1.name]["command"])
            self.assertIn("submit rebuild --runs", by_run[r2.name]["command"])
            self.assertEqual(by_run[r3.name]["action"], "re_report")
            self.assertEqual(by_run[r3.name]["missing_figure_slots"], ["04", "05", "06", "07", "08", "09"])
            self.assertTrue((r4 / "cache_stats" / "health.json").is_file())
            self.assertTrue((root / "health_report.md").is_file())
            self.assertTrue((root / "health_report.tsv").is_file())

    def test_report_writes_cache_stats_and_collapse_uses_cache(self):
        from _david.code.analysis import collapse, report

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261116_0104_dp_cache"
            run.mkdir()
            cfg = {
                "scheme": "PRCD",
                "epsilon": 0.02,
                "minimize": True,
                "reference_conformers": 1,
                "max_conformers": 2,
                "include_qed": False,
                "n_prior": 8,
                "n_final": 8,
                "sa_reward_zero": 5.0,
                "sa_reward_one": 3.0,
                "threshold_percentile": 85.0,
                "color_ff": "default",
                "alignment_shape_weight": 0.5,
                "objectives": ["RDKit_EGCG", "SA"],
                "thresholds": [0.45, 1.0],
                "rocs_reward_scale": 2.0,
            }
            (run / "config.json").write_text(json.dumps(cfg))
            (run / "manifest.json").write_text(
                json.dumps({"run": run.name, "state": "complete", "config": cfg})
            )
            self._arm_table(8).to_csv(run / "prior.tsv", sep="\t", index=False)
            self._arm_table(8).to_csv(run / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (run / "run.log").write_text(
                "2026-11-16 01:00:00 WARNING _david.code.scorers.conformers: "
                "relaxation dropped 2/20 conformers (converged=17, unconverged=3); 1 molecules left with none\n"
            )

            with patch.object(report.figures_module, "render_all", return_value=[run / "figures" / "01_a.png"]):
                report.analyse(run)

            cache_file = run / "cache_stats" / "report_stats.json"
            self.assertTrue(cache_file.is_file())
            stats = json.loads(cache_file.read_text())
            self.assertEqual(stats["log_diagnostics"]["conformers_dropped"], 2)
            self.assertEqual(stats["log_diagnostics"]["zero_conformer_molecules"], 1)
            self.assertEqual(stats["figures"]["count"], 1)

            rec1 = collapse.scan_run(run, legacy=False, use_cache=True)
            self.assertIsNotNone(rec1)
            self.assertTrue((run / "cache_stats" / "collapse_run.json").is_file())
            # Cached call matches without touching tables.
            with patch.object(collapse, "_load_current", side_effect=AssertionError("should hit cache")):
                rec2 = collapse.scan_run(run, legacy=False, use_cache=True)
            self.assertEqual(rec2["verdict"], rec1["verdict"])


class PriorCacheTests(unittest.TestCase):
    def test_key_depends_only_on_prior_affecting_axes(self):
        base = small(
            scheme="PRCD",
            epsilon=0.05,
            include_qed=False,
            threshold_percentile=85.0,
            color_ff="default",
        )
        other_rl = small(
            scheme="WS",
            epsilon=0.2,
            beta=0.1,
            include_qed=True,
            sa_reward_zero=4.5,
            sa_reward_one=2.5,
            threshold_percentile=90.0,
            epochs=20,
            min_epochs=20,
            n_samples=200,
            color_ff="default",
        )
        self.assertEqual(prior_cache.prior_cache_key(base), prior_cache.prior_cache_key(other_rl))
        self.assertNotEqual(
            prior_cache.prior_cache_key(base),
            prior_cache.prior_cache_key(replace(base, minimize=False)),
        )
        self.assertNotEqual(
            prior_cache.prior_cache_key(base),
            prior_cache.prior_cache_key(replace(base, color_ff="fdef")),
        )
        self.assertNotEqual(
            prior_cache.prior_cache_key(base),
            prior_cache.prior_cache_key(replace(base, max_conformers=4)),
        )
        self.assertNotEqual(
            prior_cache.prior_cache_key(base),
            prior_cache.prior_cache_key(replace(base, alignment_shape_weight=0.2)),
        )
        with patch.object(Config, "pretrained", return_value=("missing.pkg", "missing.vocab")):
            self.assertIsNone(prior_cache.prior_cache_axes(base))
            self.assertIsNone(prior_cache.prior_cache_key(base))

    def test_roundtrip_projection_masks_invalid_sa_and_matches_live_scores(self):
        smiles = ["CCO", "c1ccccc1O", "not_a_smiles", "", "CCO.Cl"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            ref_sdf = root / "ref.sdf"
            cfg_no_qed = small(minimize=False, include_qed=False, n_prior=len(smiles))
            refs = conformers.build_reference(cfg_no_qed, ref_sdf)
            scorers_no_qed = scorers.build_scorers(cfg_no_qed, refs)
            live_thresh_no_qed, live_scores_no_qed = scorers.calibrate_thresholds(
                cfg_no_qed, scorers_no_qed, smiles
            )
            env_no_qed = scorers.build_environment(scorers_no_qed, live_thresh_no_qed, scorers.reward_scheme("PRCD"))
            diag = scorer_utils.components(env_no_qed, smiles)

            bundle = prior_cache.save_prior_bundle(
                cfg_no_qed,
                ref_sdf,
                smiles,
                live_scores_no_qed,
                diag,
                origin="test",
                cache_root=cache_dir,
            )
            self.assertIsNotNone(bundle)

            # Project onto include_qed=True and shifted SA modifier without rescoring.
            cfg_qed = small(
                minimize=False,
                include_qed=True,
                n_prior=len(smiles),
                sa_reward_zero=4.5,
                sa_reward_one=2.0,
            )
            loaded = prior_cache.load_prior_bundle(cfg_qed, smiles, cache_root=cache_dir)
            self.assertIsNotNone(loaded)
            scorers_qed = scorers.build_scorers(cfg_qed, refs)
            projected = prior_cache.project_prior_scores(loaded.scores, cfg_qed, scorers_qed)
            proj_keys = scorers.scorer_keys(scorers_qed)
            proj_thresh = scorers.thresholds_from_scores(cfg_qed, scorers_qed, projected, proj_keys)

            live_thresh_qed, live_scores_qed = scorers.calibrate_thresholds(cfg_qed, scorers_qed, smiles)
            np.testing.assert_allclose(proj_thresh, live_thresh_qed, atol=1e-6)
            for col in ("Valid", *proj_keys):
                np.testing.assert_allclose(projected[col].to_numpy(), live_scores_qed[col].to_numpy(), atol=1e-6)
            # Critical invariant: invalid rows never inherit SA=1.0 from SA_raw=0.0.
            invalid = projected["Valid"] == 0
            self.assertEqual(int(invalid.sum()), 3)
            self.assertTrue(np.allclose(projected.loc[invalid, "SA"], 0.0))

            # Divergent prior draw sequence invalidates lookup cleanly.
            self.assertIsNone(
                prior_cache.load_prior_bundle(cfg_qed, list(reversed(smiles)), cache_root=cache_dir)
            )

    def test_pipeline_hits_prior_cache_without_rebuilding_reference_or_rescoring(self):
        smiles = ["CCO", "CCN", "c1ccccc1O", "CC(=O)O"]
        explorer = unittest.mock.Mock()
        explorer.getModel.return_value = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            pkg = root / "model.pkg"
            vocab = root / "model.vocab"
            pkg.write_bytes(b"pkg-bytes")
            vocab.write_bytes(b"vocab-bytes")
            cfg = small(
                minimize=False,
                n_prior=len(smiles),
                n_final=len(smiles),
                epochs=1,
                min_epochs=1,
                patience=1,
                output_root=root / "out",
            )
            run1 = root / "run1"
            (run1 / "models").mkdir(parents=True)
            manifest1 = provenance.Manifest(run1 / "manifest.json")
            with (
                patch.dict(os.environ, {"DRUGEX_PRIOR_CACHE": str(cache_dir)}),
                patch.object(Config, "pretrained", return_value=(pkg, vocab)),
                patch.object(runner.VocSmiles, "fromFile"),
                patch.object(runner, "load_model"),
                patch.object(runner, "sample", return_value=smiles),
                patch.object(runner, "SequenceExplorer", return_value=explorer),
                patch.object(analysis, "analyse"),
            ):
                status1 = runner._pipeline(cfg, run1, {}, manifest1, time.monotonic())
            self.assertEqual(status1, 0)
            self.assertTrue(str(manifest1.data["prior_cache"]).startswith("miss:"))

            run2 = root / "run2"
            (run2 / "models").mkdir(parents=True)
            manifest2 = provenance.Manifest(run2 / "manifest.json")
            with (
                patch.dict(os.environ, {"DRUGEX_PRIOR_CACHE": str(cache_dir)}),
                patch.object(Config, "pretrained", return_value=(pkg, vocab)),
                patch.object(runner.VocSmiles, "fromFile"),
                patch.object(runner, "load_model"),
                patch.object(runner, "sample", return_value=smiles),
                patch.object(
                    runner, "build_reference", side_effect=AssertionError("should hit cache")
                ),
                patch.object(
                    runner, "calibrate_thresholds", side_effect=AssertionError("should hit cache")
                ),
                patch.object(runner, "SequenceExplorer", return_value=explorer),
                patch.object(analysis, "analyse"),
            ):
                status2 = runner._pipeline(cfg, run2, {}, manifest2, time.monotonic())
            self.assertEqual(status2, 0)
            self.assertTrue(str(manifest2.data["prior_cache"]).startswith("hit:"))
            self.assertEqual(manifest1.data["thresholds"], manifest2.data["thresholds"])
            p1 = pd.read_csv(run1 / "prior.tsv", sep="\t")
            p2 = pd.read_csv(run2 / "prior.tsv", sep="\t")
            pd.testing.assert_frame_equal(p1, p2)


class BasinTrackingROCSScorerTests(unittest.TestCase):
    def test_basin_scorer_matches_combo_rocs_and_streams_gzip_logs(self):
        # Mix rigid, flexible, unassigned chiral (multi-isomer), 1-atom, and invalid SMILES.
        smiles = ["CCO", "CCCCO", "CC(O)CC(F)C", "C", "not_a_smiles", "CCO"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for minimize in (True, False):
                cfg = small(minimize=minimize, max_conformers=6, max_isomers=4, n_jobs=1)
                refs = conformers.build_reference(cfg, root / f"ref_{minimize}.sdf")
                base = rocs.ComboROCSScorer(
                    conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                    references=refs,
                    score_type="TanimotoCombo",
                    color_ff=cfg.color_ff,
                    n_jobs=cfg.n_jobs,
                    show_progress=False,
                    alignment_shape_weight=cfg.alignment_shape_weight,
                )
                log_dir = root / f"basins_{minimize}"
                tracked = rocs_basin_tmp.BasinTrackingROCSScorer(
                    conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                    references=refs,
                    score_type="TanimotoCombo",
                    color_ff=cfg.color_ff,
                    n_jobs=cfg.n_jobs,
                    show_progress=False,
                    alignment_shape_weight=cfg.alignment_shape_weight,
                    cfg=cfg,
                    basin_log_dir=log_dir,
                    stage="prior",
                )
                expected = base.getScores(smiles)
                with patch.object(rocs_basin_tmp, "SCORE_CHUNK", 2):
                    actual = tracked.getScores(smiles)
                np.testing.assert_allclose(actual, expected, atol=1e-9)

                comp = tracked.component_frame(smiles)
                for col in ("ShapeTanimoto", "ColorTanimoto", *rocs_basin_tmp.BASIN_DIAGNOSTIC_KEYS):
                    self.assertIn(col, comp)
                    self.assertEqual(len(comp[col]), len(smiles))
                np.testing.assert_allclose(
                    comp["ShapeTanimoto"], base.component_frame(smiles)["ShapeTanimoto"], atol=1e-9
                )

                summary_df = pd.read_csv(log_dir / "molecule_basins_summary.tsv.gz", sep="\t")
                basins_df = pd.read_csv(log_dir / "conformer_basins.tsv.gz", sep="\t")
                self.assertEqual(tuple(summary_df.columns), rocs_basin_tmp.SUMMARY_COLUMNS)
                self.assertEqual(tuple(basins_df.columns), rocs_basin_tmp.BASIN_COLUMNS)
                self.assertTrue((summary_df["stage"] == "prior").all())
                if minimize:
                    self.assertGreater(int(summary_df["n_converged"].sum()), 0)
                else:
                    self.assertEqual(int(summary_df["n_converged"].sum()), 0)
                # Basin multiplicities sum to n_embedded per (call_id, smiles, isomer_id, ...).
                for (cid, smi, iso), grp in basins_df.groupby(["call_id", "smiles", "isomer_id"]):
                    sub = summary_df[
                        (summary_df["call_id"] == cid)
                        & (summary_df["smiles"] == smi)
                        & (summary_df["isomer_id"] == iso)
                    ]
                    self.assertEqual(int(grp["count"].sum()), int(sub["n_embedded"].sum()))


class BasinStudyTests(unittest.TestCase):
    def test_slice_grid_matches_basin_pose_search_and_plots(self):
        smiles = ["CCO", "CCCCO", "CC(O)CC(F)C"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = small(
                minimize=True,
                color_ff="default",
                reference_attempts=8,
                reference_conformers=4,
                max_conformers=6,
                max_isomers=2,
                n_jobs=1,
            )
            refs = conformers.build_reference(cfg, root / "ref.sdf")
            gen = conformers.RelaxingConformerGenerator(cfg)
            sdf = Path(gen.genConformers(smiles, str(root)))
            confs = scorer_utils.read_sdf(sdf)
            by_mol = {0: [], 1: [], 2: []}
            for mol in confs:
                head = mol.GetProp("_Name").split("+")[0]
                by_mol[int(head[4:])].append(mol)

            grid_search = basin_study.SliceGridSearch(
                references=refs,
                opt_param=cfg.alignment_shape_weight,
                cfg=cfg,
                color_ff=cfg.color_ff,
                grid_cells=((3, 1), (6, 4)),
            )
            base_search = rocs_basin_tmp.BasinPoseSearch(
                references=refs,
                groups=[list(range(len(refs)))],
                opt_param=cfg.alignment_shape_weight,
                cfg=cfg,
                color_ff=cfg.color_ff,
            )
            for idx, smi in enumerate(smiles):
                rows = grid_search.evaluate_molecule(smi, by_mol[idx])
                row_full = next(r for r in rows if r["C"] == 6 and r["K"] == 4)
                _, groups, iso_sum, _ = base_search.score_and_cluster(idx, by_mol[idx])
                diag = rocs_basin_tmp._aggregate_molecule_diagnostics(iso_sum)
                self.assertAlmostEqual(
                    float(row_full["rocs_combo_max"]), float(sum(groups[0])), places=5
                )
                self.assertAlmostEqual(
                    float(row_full["collapse_ratio_025"]),
                    float(diag["collapse_ratio_025"]),
                    places=5,
                )
                self.assertAlmostEqual(
                    float(row_full["energy_min"]), float(diag["energy_min"]), places=4
                )

            # End-to-end sample + evaluate + plot on two tiny mock runs.
            runs_root = root / "runs"
            for name, train_min in (("run_m1", True), ("run_m0", False)):
                rdir = runs_root / name
                rdir.mkdir(parents=True)
                (rdir / "manifest.json").write_text(
                    json.dumps(
                        {
                            "state": "complete",
                            "config": {
                                "color_ff": "default",
                                "epsilon": 0.05,
                                "alignment_shape_weight": 0.5,
                                "scheme": "PRCD",
                                "minimize": train_min,
                                "reference_conformers": 4,
                                "max_conformers": 20,
                                "include_qed": True,
                            },
                        }
                    )
                )
                pd.DataFrame(
                    {
                        "Canonical": ["CCO", "CCCCO", "CC(O)C"],
                        "Valid": [1, 1, 1],
                        "Desired": [1, 1, 1],
                    }
                ).to_csv(rdir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
                pd.DataFrame(
                    {"Canonical": ["CCO", "c1ccccc1"], "Valid": [1, 1]}
                ).to_csv(rdir / "prior.tsv", sep="\t", index=False)

            study_dir = root / "study"
            membership, uniq = basin_study.sample_runs(
                [runs_root / "run_m1", runs_root / "run_m0"],
                study_dir,
                per_run=2,
                n_prior=2,
                max_per_scaffold=2,
            )
            self.assertGreaterEqual(len(uniq), 2)
            self.assertIn("Prior", set(membership["regime"]))
            with patch.object(basin_study, "Config", side_effect=lambda **kw: small(**kw)):
                basin_study.evaluate_molecules(study_dir, minimize=True, n_jobs=1, chunk_size=2)
                basin_study.evaluate_molecules(study_dir, minimize=False, n_jobs=1, chunk_size=2)
            fig_path = basin_study.plot_multi_run_study(study_dir)
            self.assertTrue(fig_path.is_file())
            self.assertTrue((study_dir / "run_summary.tsv").is_file())


class FailFastErrorPropagation(unittest.TestCase):
    def test_healthy_pools_raise_instead_of_falling_back_to_serial(self):
        class _CrashingPool:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def map(self, *_args, **_kwargs):
                raise OSError("worker died")

        class _CrashingContext:
            def Pool(self, *_args, **_kwargs):
                return _CrashingPool()

        cfg = small(n_jobs=4)
        with (
            patch.object(scorer_utils, "_POOL_BROKEN", False),
            patch.object(scorer_utils, "pool_context", return_value=_CrashingContext()),
        ):
            with self.assertRaises(RuntimeError):
                scorer_utils.map_tasks(scorer_utils._touch, list(range(40)), cfg)

            gen = conformers.RelaxingConformerGenerator(cfg)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
                scorer_utils.parallel_embed(
                    gen,
                    ["CCO"] * 10,
                    tmp,
                    native_kwargs=gen._native_kwargs(),
                    serial=lambda: str(Path(tmp) / "serial.sdf"),
                )

        ref = Chem.MolFromSmiles("CCO")
        AllChem.EmbedMolecule(ref)
        with tempfile.TemporaryDirectory() as tmp:
            ref_sdf = Path(tmp) / "ref.sdf"
            scorer_utils.write_sdf(ref_sdf, [ref])
            scorer = rocs.ComboROCSScorer(
                conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                references=[str(ref_sdf)],
                n_jobs=4,
            )
            basin_scorer = rocs_basin_tmp.BasinTrackingROCSScorer(
                conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                references=[str(ref_sdf)],
                n_jobs=4,
                cfg=cfg,
            )
            confs = {idx: [ref] for idx in range(10)}
            with (
                patch.object(scorer_utils, "_POOL_BROKEN", False),
                patch.object(rocs, "pool_context", return_value=_CrashingContext()),
                patch.object(rocs_basin_tmp, "pool_context", return_value=_CrashingContext()),
            ):
                with self.assertRaises(RuntimeError):
                    scorer._score_sequential(10, confs, 1)
                with self.assertRaises(RuntimeError):
                    basin_scorer._score_sequential(10, confs, 1)

    def test_empty_conformer_output_raises_for_embeddable_batch_but_warns_for_single(self):
        cfg = small(n_jobs=1, minimize=False)
        gen = conformers.RelaxingConformerGenerator(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            empty_sdf = Path(tmp) / "conformers.sdf"
            empty_sdf.write_text("")
            with patch.object(conformers, "parallel_embed", return_value=empty_sdf):
                # Single molecule or unparseable inputs still warn & return empty SDF path.
                self.assertEqual(gen.genConformers(["CCO"], tmp), str(empty_sdf))
                self.assertEqual(gen.genConformers(["invalid_smiles"] * 12, tmp), str(empty_sdf))
                # Batch of >=10 valid embeddable molecules with no output must fail fast.
                with self.assertRaises(RuntimeError):
                    gen.genConformers(["CCO"] * 10, tmp)

    def test_relax_sdf_raises_when_all_conformers_across_many_molecules_drop(self):
        cfg = small(n_jobs=1, minimize=True)
        mols = []
        for idx in range(10):
            mol = Chem.MolFromSmiles("CCO")
            AllChem.EmbedMolecule(mol)
            mol.SetProp("_Name", f"mol_{idx}+0")
            mols.append(mol)
        with tempfile.TemporaryDirectory() as tmp:
            sdf = Path(tmp) / "conformers.sdf"
            scorer_utils.write_sdf(sdf, mols)
            with (
                patch.object(
                    conformers, "_relax", side_effect=lambda t: (None, "solver_raised")
                ),
                self.assertRaises(RuntimeError),
            ):
                conformers.relax_sdf(sdf, cfg)

    def test_basin_study_refuses_silent_serial_when_multi_core_pool_is_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            study_dir = Path(tmp)
            (study_dir / "unique_molecules.txt").write_text("CCO\n")
            with (
                patch.object(basin_study, "check_pool", return_value="forkserver (broken)"),
                patch.object(scorer_utils, "_POOL_BROKEN", True),
                self.assertRaises(RuntimeError),
            ):
                basin_study.evaluate_molecules(study_dir, minimize=False, n_jobs=4)

    def test_job_main_exits_nonzero_when_run_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = root / "storage"
            scratch = root / "scratch"
            release = root / "release"
            (storage / ".venv" / "bin").mkdir(parents=True)
            python_bin = storage / ".venv" / "bin" / "python"
            python_bin.write_text("#!/bin/sh\nexit 0\n")
            python_bin.chmod(0o755)
            (release / "_david" / "code").mkdir(parents=True)
            (release / "_david" / "code" / "run.py").write_text("")
            scratch.mkdir()
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "fail_test",
                        "args": [],
                        "source": str(release),
                        "revision": "deadbeef",
                    }
                )
            )
            env = {
                "PBS_JOBID": "12345.meta",
                "SCRATCHDIR": str(scratch),
                "STORAGE_DIR": str(storage),
                "RUN_SPEC": str(spec_path),
                "NCPUS": "4",
            }

            class _FailingProc:
                def poll(self):
                    return 1

                def wait(self):
                    return 1

            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(job_module.subprocess, "Popen", return_value=_FailingProc()),
            ):
                rc = job_module.main(["--release", str(release)])
            self.assertEqual(rc, 1)


class RefactorRegressionTests(unittest.TestCase):
    """Pin real bugs fixed during the codebase-wide refactor."""

    def test_diversity_handles_none_fingerprints_and_preserves_desired_alignment(self):
        fp_a = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccccc1"))
        fp_b = analysis_helpers.morgan_fp(Chem.MolFromSmiles("c1ccncc1CC"))
        fp_c = analysis_helpers.morgan_fp(Chem.MolFromSmiles("C1CCCCC1CO"))
        mixed = [None, fp_a, None, fp_b, fp_c]
        profile = diversity._pairwise_profile(mixed)
        clean_profile = diversity._pairwise_profile([fp_a, fp_b, fp_c])
        self.assertEqual(profile, clean_profile)
        self.assertGreater(profile["internal_diversity"], 0.0)

        fake_stop = types.SimpleNamespace(fingerprints=mixed, desired=[1, 0, 1, 1, 0])
        fake_prior = types.SimpleNamespace(fingerprints=[fp_a], desired=[0])
        thumb = diversity._thumb_coordinates(fake_stop, fake_prior)
        self.assertIsNotNone(thumb)
        self.assertEqual(thumb["stop"]["desired"], [0, 1, 0])

    def test_prior_cache_atomic_write_restores_backup_on_swap_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_dir = root / "bundle"
            bundle_dir.mkdir()
            sentinel = bundle_dir / "meta.json"
            sentinel.write_text('{"keep": true}\n', encoding="utf-8")

            ref_sdf = root / "ref.sdf"
            mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(mol, randomSeed=42)
            writer = Chem.SDWriter(str(ref_sdf))
            writer.write(mol)
            writer.close()

            raw_df = pd.DataFrame(
                {
                    "SMILES": ["CCO"],
                    "Canonical": ["CCO"],
                    "Valid": [1],
                    "ShapeTanimoto": [0.5],
                    "ColorTanimoto": [0.2],
                    "TanimotoCombo_raw": [0.7],
                    "SA_raw": [2.0],
                    "QED": [0.4],
                }
            )
            orig_replace = Path.replace

            def failing_replace(self_path: Path, target: Path):
                if self_path.name.startswith(".tmp.") and target == bundle_dir:
                    raise OSError("simulated swap failure")
                return orig_replace(self_path, target)

            with (
                patch.object(Path, "replace", failing_replace),
                self.assertRaises(OSError),
            ):
                prior_cache._write_bundle_atomic(
                    bundle_dir,
                    key="k",
                    axes={"seed": 1},
                    reference_sdf=ref_sdf,
                    raw_df=raw_df,
                    origin="test",
                )

            self.assertTrue(bundle_dir.is_dir())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"keep": true}\n')

    def test_collapse_chemistry_stats_counts_distinct_scaffolds_and_load_current_is_quiet(self):
        # Three alkylbenzenes share one Murcko scaffold (benzene) plus one pyridine -> 2 scaffolds.
        canonicals = pd.Series(["c1ccccc1CC", "c1ccccc1CCC", "c1ccccc1CCCC", "c1ccncc1CC"])
        stats = collapse.chemistry_stats(canonicals)
        self.assertEqual(stats["scaffolds"], 2)
        self.assertAlmostEqual(stats["scaffold_top"], 0.75)

        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertNoLogs(collapse.logger, level="WARNING"),
        ):
            arms = collapse._load_current(Path(tmp))
        self.assertEqual(arms, {})

    def test_plot_kde_out_of_range_values_emit_no_warning_and_fused_cores_merge_bridges(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                figures._plot_kde(
                    ax,
                    np.array([15.0, 15.0]),
                    "#000000",
                    "out",
                    np.linspace(0.0, 5.0, 20),
                )
            runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warnings, [])
        finally:
            plt.close(fig)

        # Anthracene is one fused 14-atom tricyclic system regardless of ring iteration order.
        anthracene = Chem.MolFromSmiles("c1ccc2cc3ccccc3cc2c1")
        cores = figures._fused_cores(anthracene)
        self.assertEqual(len(cores), 1)
        core_mol = Chem.MolFromSmiles(next(iter(cores)))
        self.assertIsNotNone(core_mol)
        self.assertEqual(core_mol.GetNumHeavyAtoms(), 14)

    def test_job_unit_name_reports_rebuild_run_name_not_worker_count(self):
        spec = {"mode": "rebuild", "name": "rebuild_1", "runs": ["20261110_1200_run_a"]}
        cmd = [
            "/venv/bin/python",
            "-u",
            "-m",
            "_david.code.reconstruct.score_arms",
            "/storage/output/20261110_1200_run_a",
            "--n-jobs",
            "13",
        ]
        self.assertEqual(job_module._unit_name(spec, cmd), "20261110_1200_run_a")
        self.assertEqual(
            job_module._unit_name({"mode": "train", "name": "p_m1"}, ["python", "-m", "run"]),
            "p_m1",
        )

    def test_submit_and_queues_parsers_merge_tab_continuations(self):
        qstat_text = (
            "Job Id: 999.meta-pbs.metacentrum.cz\n"
            "    Job_Name = cont_job\n"
            "    job_state = Q\n"
            "    comment = Not Running: waiting for\n"
            "\t free nodes on cluster\n"
        )
        jobs = submit_module.parse_qstat_full(qstat_text)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].comment, "Not Running: waiting for free nodes on cluster")

        queue_text = (
            "Queue: q_1d\n"
            "    state_count = Transit:0 Queued:10\n"
            "\t Running:5 Held:1\n"
            "    resources_max.walltime = 24:00:00\n"
        )
        parsed = queues.parse_queues(queue_text)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].queued, 10)
        self.assertEqual(parsed[0].running, 5)
        self.assertEqual(parsed[0].held, 1)

    def test_monitor_memory_gb_handles_units_and_print_table_tolerates_missing_report(self):
        self.assertEqual(monitor._memory_gb("32gb"), 32)
        self.assertEqual(monitor._memory_gb("32768mb"), 32)
        self.assertEqual(monitor._memory_gb("33554432kb"), 32)
        self.assertEqual(monitor._memory_gb("1tb"), 1024)
        self.assertIsNone(monitor._memory_gb("32unknown"))

        job = monitor.Job(
            job_id="123.meta",
            short_id="123",
            name="job_a",
            state="R",
            queue="q_1d",
            node="n1",
            elapsed=600,
            limit=3600,
        )
        buf = StringIO()
        with redirect_stdout(buf):
            monitor.print_table([job], [])
        self.assertIn("job_a", buf.getvalue())


class Tier1Scorecard(unittest.TestCase):
    def test_f50_sse_and_acyclic_tracking(self):
        # 5 benzenes, 3 pyridines, 1 naphthalene, 1 acyclic hexane -> 9 cyclic across 3 scaffolds.
        smis = ["c1ccccc1"] * 5 + ["c1ccncc1"] * 3 + ["c1ccc2ccccc2c1", "CCCCCC"]
        stats = scorecard.scaffold_entropy_metrics(smis)
        self.assertEqual(stats["scaffolds"], 3)
        self.assertAlmostEqual(stats["acyclic_pct"], 10.0)
        # First scaffold has 5 / 9 >= 0.5 -> k50 = 1 -> F50 = 1/3
        self.assertAlmostEqual(stats["f50"], round(1 / 3, 4))
        self.assertGreater(stats["sse_all"], 0.0)
        self.assertEqual(stats["sse_all"], stats["sse_10"])

    def test_sphere_exclusion_catches_sidechain_spam(self):
        # Three trivial halogen/methyl swaps on one biphenyl-amide vs an unrelated steroid-like scaffold.
        analogs = [
            "O=C(Nc1ccccc1)c1ccc(C)cc1",
            "O=C(Nc1ccccc1)c1ccc(F)cc1",
            "O=C(Nc1ccccc1)c1ccc(Cl)cc1",
            "CC(=O)OC1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C",
        ]
        mols = [Chem.MolFromSmiles(s) for s in analogs]
        fps = [analysis_helpers.morgan_fp(m) for m in mols]
        clusters = scorecard.sphere_exclusion_clusters(fps, sim_threshold=0.40)
        self.assertEqual(len(clusters), 2)
        self.assertGreater(scorecard.unfolded_substructure_count(mols), 10)
        sediv = scorecard.sediv_at_k(fps, k=100, sim_threshold=0.40)
        self.assertAlmostEqual(sediv, 0.5)

    def test_split_medchem_flags_and_consecutive_rotb(self):
        catechol_ester = Chem.MolFromSmiles("Oc1ccc(C(=O)OCC)cc1O")
        fl_cat = scorecard.medchem_flags(catechol_ester)
        # RDKit places catechol_A(92) in PAINS_B (55 mid-pop filters); A+B flags it credibly.
        self.assertTrue(fl_cat["pains_b"])
        self.assertTrue(fl_cat["pains_ab"])
        self.assertTrue(fl_cat["catechol"])
        self.assertTrue(fl_cat["ester"])

        quinone = Chem.MolFromSmiles("O=C1C=CC(=O)C=C1")
        fl_q = scorecard.medchem_flags(quinone)
        self.assertTrue(fl_q["pains_a"])
        self.assertTrue(fl_q["pains_ab"])

        floppy = Chem.MolFromSmiles("CCCCCC(=O)NC1CCCCC1")
        self.assertEqual(scorecard.max_consecutive_rotatable_bonds(floppy), 4)

        rigid = Chem.MolFromSmiles("c1ccc2ccccc2c1")
        self.assertEqual(scorecard.max_consecutive_rotatable_bonds(rigid), 0)

        # Star-branched carbon has max simple atom path of 2 (never 4 from line-graph clique bug).
        star = Chem.MolFromSmiles("CCC(CC)(CC)CC")
        self.assertEqual(scorecard.max_consecutive_rotatable_bonds(star), 2)

        # Planar amide bond C(=O)-N is excluded under strict rotatable bonds -> max chain is 2.
        benzylbenzamide = Chem.MolFromSmiles("O=C(NCc1ccccc1)c1ccccc1")
        self.assertEqual(scorecard.max_consecutive_rotatable_bonds(benzylbenzamide), 2)

    def test_evaluate_arm_gates_clean_series(self):
        frame = pd.DataFrame(
            {
                "SMILES": [
                    "O=C(Nc1ccccc1)c1ccc(F)cc1",  # clean, desired, hop
                    "O=C(Nc1ccccc1)c1ccc(Cl)cc1",  # same series as row 0 -> 1 cluster
                    "Oc1ccc(C(=O)OCC)cc1O",  # catechol PAINS_B -> rejected from clean_hits
                    "Cc1ccc(-c2ccc3[nH]ncc3c2)cc1",  # clean & desired indazole -> 2nd cluster
                    "INVALID_SMILES",
                ],
                "Valid": [1, 1, 1, 1, 0],
                "RDKit_Aggregate_4refs_TanimotoCombo": [0.55, 0.52, 0.65, 0.50, 0.0],
                "Desired": [1, 1, 1, 1, 0],
                "ShapeTanimoto": [0.80, 0.78, 0.90, 0.74, 0.0],
                "ColorTanimoto": [0.30, 0.26, 0.40, 0.26, 0.0],
            }
        )
        summary, leads = scorecard.evaluate_arm("unit_arm", frame)
        self.assertEqual(summary["n_total"], 5)
        self.assertEqual(summary["n_unique"], 4)
        self.assertEqual(summary["clean_hits"], 3)
        self.assertEqual(summary["clean_hit_series"], 2)
        self.assertEqual(len(leads), 2)
        self.assertGreater(summary["rocs_med"], 1.0)
        self.assertGreater(summary["hv_3d_clean"], 0.0)

    def test_fast_pareto_3d_matches_exact_dominance_and_handles_ties_and_nonfinite(self):
        rng = np.random.default_rng(12345)
        pts = np.round(rng.uniform(0.0, 1.0, size=(120, 3)), 2)
        # Inject exact duplicate rows and non-finite rows to test edge cases.
        pts_all = np.vstack([pts, pts[:10], [[math.nan, 0.5, 0.5], [1.0, 1.0, math.inf]]])
        finite = np.all(np.isfinite(pts_all), axis=1)

        expected_fin = analysis_helpers.pareto_mask(pts_all[finite])
        actual_all = scorecard.fast_pareto_mask_3d(pts_all)
        np.testing.assert_array_equal(actual_all[finite], expected_fin)
        self.assertFalse(actual_all[~finite].any())
        self.assertEqual(scorecard.fast_pareto_mask_3d(np.empty((0, 3))).size, 0)

        ranks = scorecard.fast_pareto_ranks_3d(pts_all)
        np.testing.assert_array_equal(ranks[finite] == 1, expected_fin)
        self.assertTrue((ranks[~finite] == 0).all())
        # Removing rank 1 (and non-finite rank 0) must make rank 2 match pareto_mask on remainder.
        rem_mask = ranks > 1
        np.testing.assert_array_equal(
            ranks[rem_mask] == 2,
            analysis_helpers.pareto_mask(pts_all[rem_mask]),
        )

        # Exact 3D hypervolume edge cases: empty, non-finite, utopian cube, and two-point union.
        self.assertEqual(scorecard.exact_hv_3d(np.empty((0, 3))), 0.0)
        self.assertEqual(scorecard.exact_hv_3d(np.array([[math.nan, 0.5, 0.5]])), 0.0)
        self.assertAlmostEqual(scorecard.exact_hv_3d(np.array([[1.0, 1.0, 1.0]])), 1.0)
        # Union of [0,0.5]x[0,1]x[0,1] (vol=0.5) and [0,1]x[0,0.5]x[0,1] (vol=0.5), overlap=0.25 -> 0.75.
        self.assertAlmostEqual(
            scorecard.exact_hv_3d(np.array([[0.5, 1.0, 1.0], [1.0, 0.5, 1.0], [0.4, 0.4, 0.9]])),
            0.75,
        )

    def test_floppy_silly_gates_pooled_pareto_and_bootstrap_wins(self):
        rigid_clean = "O=C(Nc1ccccc1)c1ccc(F)cc1"
        floppy_clean = "c1ccc(CCOc2ccccc2)cc1"  # BRENK-clean, 4 strict consecutive rotb -> purged by floppy_gate=3
        silly_clean = "Cc1ccc(-c2ccc3[nH]ncc3c2)cc1"  # BRENK-clean & rigid, alien keys absent from ref_keys
        ref_keys = frozenset(
            scorecard.sparse_morgan_keys(Chem.MolFromSmiles(rigid_clean))
            | scorecard.sparse_morgan_keys(Chem.MolFromSmiles(floppy_clean))
        )
        frame_a = pd.DataFrame(
            {
                "SMILES": [rigid_clean, floppy_clean, silly_clean],
                "Valid": [1, 1, 1],
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.50, 1.60, 1.45],
                "Desired": [1, 1, 1],
                "ShapeTanimoto": [0.90, 0.95, 0.85],
                "ColorTanimoto": [0.60, 0.65, 0.60],
                "SA_raw": [2.2, 2.4, 2.3],
                "QED": [0.82, 0.72, 0.80],
            }
        )
        sum_a, _, tbl_a = scorecard.evaluate_arm(
            "arm_a",
            frame_a,
            floppy_gate=3,
            silly_gate=0.10,
            known_ecfp4_keys=ref_keys,
            return_clean_table=True,
        )
        self.assertEqual(sum_a["clean_hits_no_floppy"], 3)
        self.assertEqual(sum_a["clean_hits"], 1)
        self.assertEqual(sum_a["clean_hit_series"], 1)
        self.assertGreater(sum_a["hv_3d_clean"], 0.0)
        self.assertGreater(sum_a["silly_walks_pct"], 0.0)

        # Inferior arm dominated in all 3 objectives by rigid_clean, plus empty-clean arm:
        frame_b = pd.DataFrame(
            {
                "SMILES": ["c1ccc(-c2ccncc2)cc1"],
                "Valid": [1],
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.10],
                "Desired": [1],
                "ShapeTanimoto": [0.70],
                "ColorTanimoto": [0.40],
                "SA_raw": [3.2],
                "QED": [0.65],
            }
        )
        sum_b, _, tbl_b = scorecard.evaluate_arm("arm_b", frame_b, return_clean_table=True)
        empty_sum = {"arm": "empty"}
        summaries = [sum_a, sum_b, empty_sum]
        scorecard.attach_pooled_pareto_metrics(summaries, [tbl_a, tbl_b, pd.DataFrame()], prefix="pooled")
        self.assertEqual(sum_a["pooled_rank1_hits"], 1)
        self.assertEqual(sum_a["pooled_rank1_share_pct"], 100.0)
        self.assertEqual(sum_b["pooled_rank1_hits"], 0)
        self.assertEqual(sum_b["pooled_mean_rank"], 2.0)
        self.assertEqual(empty_sum["pooled_rank1_hits"], 0)
        self.assertIsNone(empty_sum["pooled_mean_rank"])

        # Multiply draw counts to simulate a 100-draw arm where arm_a has 4 series vs arm_b 1 series.
        tbl_a4 = pd.concat(
            [tbl_a.assign(series_id=i, draw_count=15) for i in range(4)],
            ignore_index=True,
        )
        tbl_b1 = tbl_b.assign(series_id=0, draw_count=15)
        ci_df, win_df = scorecard.bootstrap_finalist_wins(
            ["arm_a", "arm_b"], [100, 100], [tbl_a4, tbl_b1], n_boot=1000, seed=7
        )
        self.assertGreater(float(ci_df.loc[0, "mean_boot_win_pct"]), 95.0)
        self.assertEqual(float(win_df.loc[0, "vs_arm_a"]), 50.0)
        self.assertAlmostEqual(float(ci_df.loc[0, "boot_draw_yield_mean"]), 0.60, delta=0.05)

    def test_uncensored_3d_nds_bicyclic_leads_non_chromane_and_edge_cases(self):
        # 1. Uncensored O(N log^2 N) 3D NDS ranks > 50 without censoring & matches iterative peeling on plateaus/ties.
        chain = np.column_stack([np.linspace(1.0, 0.01, 100)] * 3)
        chain_ranks = scorecard.fast_pareto_ranks_3d(chain)
        np.testing.assert_array_equal(chain_ranks, np.arange(1, 101))

        # Plateau at sa_norm=1.0 + tied x + exact duplicates + non-finite rows
        rng = np.random.default_rng(999)
        pts = np.round(rng.uniform(0.0, 1.0, size=(150, 3)), 2)
        pts[rng.random(len(pts)) < 0.5, 1] = 1.0
        pts[rng.random(len(pts)) < 0.2, 0] = 0.5
        pts = np.vstack([pts, pts[:10], [[math.nan, 0.5, 0.5], [1.0, math.inf, 0.2]]])
        ranks_all = scorecard.fast_pareto_ranks_3d(pts)
        # Iteratively verify every rank layer k equals pareto_mask on points with rank >= k.
        for k in range(1, int(ranks_all.max()) + 1):
            rem = ranks_all >= k
            np.testing.assert_array_equal(
                ranks_all[rem] == k,
                analysis_helpers.pareto_mask(pts[rem]),
            )
        # max_rank truncation matches uncensored clipped at max_rank + 1
        ranks_cap = scorecard.fast_pareto_ranks_3d(pts, max_rank=4)
        expected_cap = np.where(ranks_all > 4, 5, ranks_all)
        np.testing.assert_array_equal(ranks_cap, expected_cap)

        # attach_pooled_pareto_metrics must not censor mean rank at 51 and must ignore rank-0 non-finite rows.
        chain_tbl = pd.DataFrame(
            {
                "rocs_norm": np.append(chain[:, 0], math.nan),
                "sa_norm": np.append(chain[:, 1], 0.5),
                "qed_norm": np.append(chain[:, 2], 0.5),
            }
        )
        pooled_sum = [{"arm": "chain"}]
        scorecard.attach_pooled_pareto_metrics(pooled_sum, [chain_tbl], prefix="pooled")
        self.assertEqual(pooled_sum[0]["pooled_rank1_hits"], 1)
        self.assertAlmostEqual(pooled_sum[0]["pooled_mean_rank"], 50.5, places=2)

        # 2. leads top_fused_core reports >=8-atom fused cores only (never single benzene) & non-chromane HV excludes chromane.
        chromane_hit = "COc1ccc(C2Oc3ccccc3CC2)cc1"
        single_ring_hit = "O=C(Nc1ccccc1)c1ccc(F)cc1"
        indazole_hit = "Cc1ccc(-c2ccc3[nH]ncc3c2)cc1"
        frame_nc = pd.DataFrame(
            {
                "SMILES": [chromane_hit, single_ring_hit, indazole_hit],
                "Valid": [1, 1, 1],
                "Desired": [1, 1, 1],
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.70, 1.30, 1.25],
                "ShapeTanimoto": [0.95, 0.80, 0.78],
                "ColorTanimoto": [0.75, 0.50, 0.47],
                "SA_raw": [2.2, 2.0, 2.3],
                "QED": [0.85, 0.82, 0.80],
            }
        )
        sum_nc, leads_nc, _ = scorecard.evaluate_arm("nc_arm", frame_nc, return_clean_table=True)
        self.assertEqual(sum_nc["clean_hits"], 3)
        self.assertEqual(sum_nc["clean_hits_non_chromane"], 2)
        self.assertGreater(sum_nc["hv_3d_clean"], sum_nc["hv_3d_clean_non_chromane"])
        leads_by_smi = dict(zip(leads_nc["Canonical"], leads_nc["top_fused_core"], strict=True))
        self.assertEqual(leads_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(single_ring_hit))], "")
        self.assertNotEqual(leads_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(indazole_hit))], "")

        # 3. Degenerate arms: 0 valid rows, and 0 desired rows with PAINS_C + missing QED/SA_raw.
        f_zero_valid = pd.DataFrame({"SMILES": ["BAD1", "BAD2"], "Valid": [0, 0], "Desired": [0, 0]})
        s_zv, l_zv, t_zv = scorecard.evaluate_arm("zero_valid", f_zero_valid, return_clean_table=True)
        self.assertEqual(s_zv["n_unique"], 0)
        self.assertEqual(s_zv["hv_3d_clean"], 0.0)
        self.assertTrue(l_zv.empty and t_zv.empty)

        f_zero_des = pd.DataFrame({"SMILES": ["c1ccccc1", "CCO"], "Valid": [1, 1], "Desired": [0, 0]})
        s_zd, _, _ = scorecard.evaluate_arm("zero_des", f_zero_des, include_pains_c=True, return_clean_table=True)
        self.assertEqual(s_zd["clean_hits"], 0)
        self.assertIsNotNone(s_zd["pains_any_pct"])
        self.assertIsNotNone(s_zd["qed_med"])

        # 4. Bootstrap edge cases: n_boot=1, full draw_count == n_total, invalid n_boot / draw_count > n_total.
        tbl_full = pd.DataFrame({"draw_count": [1] * 25, "series_id": list(range(25))})
        ci1, win1 = scorecard.bootstrap_finalist_wins(["full"], [25], [tbl_full], n_boot=1, seed=1)
        self.assertEqual(len(ci1), 1)
        self.assertEqual(float(win1.loc[0, "mean_win_pct"]), 50.0)
        with self.assertRaises(ValueError):
            scorecard.bootstrap_finalist_wins(["full"], [25], [tbl_full], n_boot=0)
        with self.assertRaises(ValueError):
            scorecard.bootstrap_finalist_wins(
                ["over"], [10], [pd.DataFrame({"draw_count": [12], "series_id": [0]})], n_boot=5
            )

        # 5. Dynamic silly_walks provenance helper & valid MetaCentrum submit.py follow-up commands.
        with tempfile.TemporaryDirectory() as tmp:
            custom_ref = Path(tmp) / "custom_ref.json"
            custom_ref.write_text(
                json.dumps({"source": "custom_test.tsv", "n_valid": 42, "known_keys": [1, 2, 3]}),
                encoding="utf-8",
            )
            desc = scorecard._silly_ref_description(custom_ref)
            self.assertIn("custom_test.tsv", desc)
            self.assertIn("42 mols", desc)
            self.assertIn("3 unfolded ECFP4 keys", desc)

        for _, prefix, seeds, deltas in scorecard.recommended_followup_specs():
            for s in seeds:
                submit_module.validate_deltas([*deltas, f"seed={s}"])
                job = Job(
                    name=f"{prefix}_s{s}",
                    args=tuple(part for d in (*deltas, f"seed={s}") for part in ("--set", d)),
                )
                self.assertEqual(job.name, f"{prefix}_s{s}")
        bash_text = "\n".join(scorecard._format_followup_bash())
        self.assertNotIn("--args", bash_text)
        self.assertIn("scheme=PRTD", bash_text)

    def test_class_a_b_topology_hop_partition_and_stage1_selection(self):
        # 1. Strict tetralin SMARTS matches saturated tetralin, NOT flat aromatic naphthalene.
        tet_flags = scorecard.medchem_flags(Chem.MolFromSmiles("c1ccc2c(c1)CCCC2"), include_pains_c=False)
        naph_flags = scorecard.medchem_flags(Chem.MolFromSmiles("c1ccc2ccccc2c1"), include_pains_c=False)
        self.assertTrue(tet_flags["tetralin"])
        self.assertFalse(naph_flags["tetralin"])

        # 2. Class A (EGCG-lineage bioisosteres) vs Class B (True Topological Hops) partition.
        chromane_clone = "COc1ccc(C2(O)Oc3ccccc3CC2OC(=O)c2ccccc2)cc1"  # GenMurk = 1.00, chromane
        tetralin_clone = "COc1ccc(C2(NC(=O)C3CC(O)C(O)C3)CCc3ccccc3C2)cc1"  # tetralin
        urea_hop = "COc1cccc(CN(C(=O)Nc2ccccc2)c2ccc(F)cc2)c1"  # Class B
        urea_hop_analog = "COc1cccc(CN(C(=O)Nc2ccc(C)cc2)c2ccc(F)cc2)c1"  # Class B neighbor (ECFP4 >= 0.40)
        morph_hop = "COc1ccc(C(=O)NC(Cc2ccc(F)cc2)C(=O)N2CCOCC2)cc1"  # Class B distinct series

        frame = pd.DataFrame(
            {
                "SMILES": [chromane_clone, tetralin_clone, urea_hop, urea_hop_analog, morph_hop],
                "Valid": [1, 1, 1, 1, 1],
                "Desired": [1, 1, 1, 1, 1],
                "RDKit_Aggregate_4refs_TanimotoCombo": [1.32, 1.18, 1.12, 1.05, 1.10],
                "SA_raw": [3.05, 3.52, 1.81, 1.95, 2.33],
                "QED": [0.70, 0.76, 0.70, 0.68, 0.83],
            }
        )
        summary, leads, clean_tbl = scorecard.evaluate_arm("hop_arm", frame, return_clean_table=True)
        self.assertEqual(summary["clean_hits"], 5)
        self.assertEqual(summary["bioisostere_hits"], 2)
        self.assertEqual(summary["true_hop_hits"], 3)
        self.assertEqual(summary["clean_hits"], summary["true_hop_hits"] + summary["bioisostere_hits"])
        self.assertLessEqual(summary["hv_3d_true_hop"], summary["hv_3d_clean"])
        self.assertEqual(summary["true_hop_series"], 2)  # urea_hop + urea_hop_analog collapse into 1 series

        cls_by_smi = dict(zip(clean_tbl["Canonical"], clean_tbl["hop_class"], strict=True))
        self.assertEqual(cls_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(chromane_clone))], "Class_A_Bioisostere")
        self.assertEqual(cls_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(tetralin_clone))], "Class_A_Bioisostere")
        self.assertEqual(cls_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(urea_hop))], "Class_B_True_Hop")
        self.assertEqual(cls_by_smi[Chem.MolToSmiles(Chem.MolFromSmiles(morph_hop))], "Class_B_True_Hop")
        self.assertIn("MACCS_EGCG", leads.columns)
        self.assertIn("GenMurk_EGCG", leads.columns)

        # 3. Stage-1 Pareto-first #Circles selection preserves all backup cluster members & enforces ECFP4 < 0.40.
        cents, clustered = scorecard.select_stage1_series(clean_tbl, cluster_sim=0.40)
        self.assertEqual(len(clustered), 5)
        b_cents = cents[cents["hop_class"] == "Class_B_True_Hop"].reset_index(drop=True)
        self.assertEqual(len(b_cents), 2)
        self.assertTrue((b_cents["pareto_rank"].diff().dropna() >= 0).all())
        self.assertEqual(int(clustered[clustered["hop_class"] == "Class_B_True_Hop"]["cluster_id"].nunique()), 2)
        # Verify the analog cluster retains size == 2 with member ranks 1 and 2.
        urea_cid = clustered.loc[
            clustered["Canonical"] == Chem.MolToSmiles(Chem.MolFromSmiles(urea_hop)), "cluster_id"
        ].iloc[0]
        urea_grp = clustered[clustered["cluster_id"] == urea_cid]
        self.assertEqual(len(urea_grp), 2)
        self.assertEqual(sorted(urea_grp["cluster_member_rank"].tolist()), [1, 2])
        self.assertEqual(int(urea_grp["is_centroid"].sum()), 1)
        # Pairwise centroid similarity inside Class B must be strictly < 0.40.
        fp0 = analysis_helpers.morgan_fp(Chem.MolFromSmiles(b_cents.loc[0, "Canonical"]))
        fp1 = analysis_helpers.morgan_fp(Chem.MolFromSmiles(b_cents.loc[1, "Canonical"]))
        self.assertLess(DataStructs.TanimotoSimilarity(fp0, fp1), 0.40)

    def test_diversity_audit_shadowing_and_provenance(self):
        from _david.code.analysis.micro_studies import diversity_audit

        # 1. Shadowing math: dirty high-ROCS analog shadows clean sibling when clustered first.
        dirty_top = analysis_helpers.morgan_fp(Chem.MolFromSmiles("COc1ccc(C(=O)Nc2ccccc2)cc1O"))
        clean_sib = analysis_helpers.morgan_fp(Chem.MolFromSmiles("COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"))
        clean_other = analysis_helpers.morgan_fp(Chem.MolFromSmiles("O=C(N1CCOCC1)c1cccs1"))
        res = diversity_audit.compute_shadowing_ablation(
            [dirty_top, clean_sib, clean_other],
            [False, True, True],
            sim_threshold=0.40,
        )
        self.assertEqual(res["desired_unique"], 3)
        self.assertEqual(res["unfilt_centers"], 2)  # dirty_top swallows clean_sib
        self.assertEqual(res["dirty_centers_rejected"], 1)
        self.assertEqual(res["dirty_centers_shadowing_clean"], 1)
        self.assertEqual(res["surviving_clean_centers"], 1)
        self.assertEqual(res["filter_first_series"], 2)
        self.assertEqual(res["net_series_lost"], 1)

        # 2. SHA-256 and FAIR provenance.json integrity.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sample = tmp_dir / "sample.txt"
            sample.write_text("fair-test\n", encoding="utf-8")
            self.assertEqual(len(diversity_audit.sha256_file(sample)), 64)
            prov = diversity_audit.write_provenance(PROJECT_ROOT / "_david" / "output", tmp_dir)
            payload = json.loads(prov.read_text(encoding="utf-8"))
            self.assertFalse(payload["human_verified"])
            self.assertIn("NOT INDEPENDENTLY VERIFIED BY A HUMAN", payload["ai_authorship_disclosure"])
            self.assertIn(
                "_david/code/analysis/micro_studies/diversity_audit/audit.py",
                payload["sha256_scripts"],
            )
            self.assertTrue(payload["git"]["commit_sha"])


if __name__ == "__main__":
    unittest.main()
