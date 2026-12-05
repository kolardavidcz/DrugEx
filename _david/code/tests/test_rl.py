"""Unit tests for the sacred RL core (``_david.code.rl``) and architecture boundaries."""

from __future__ import annotations

import ast
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from _david.code.rl import (
    config as cfg_mod,
)
from _david.code.rl import (
    conformers,
    objectives,
    parallel,
    prior_cache,
    provenance,
    rocs,
)
from _david.code.rl import (
    run as runner,
)
from _david.code.rl.config import (
    PROJECT_ROOT,
    SCHEMES,
    Config,
    parse_dataclass_overrides,
)
from _david.code.rl.provenance import (
    STOP_ARM,
    arm_is_complete,
    iter_run_dirs,
    recorded_arm_size,
    stop_arm_complete,
)
from _david.code.rl.run import write_arm
from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import ParetoCrowdingDistance, WeightedSum
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import FAILURE_VALUES, Property

# PyTorch/OpenMP threads make os.fork() deadlock-prone inside the unittest process.
os.environ.setdefault("DRUGEX_MP_CONTEXT", "spawn")

CODE_ROOT = PROJECT_ROOT / "_david" / "code"


def small(**changes) -> Config:
    cheap = {
        "max_conformers": 2,
        "max_isomers": 1,
        "reference_attempts": 4,
        "reference_conformers": 2,
        "n_jobs": 1,
    }
    return replace(Config(), **{**cheap, **changes})


def _imported_modules(py_file: Path) -> set[str]:
    """Return every top-level or inline imported module name in ``py_file`` via AST."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class TestArchitectureBoundaries(unittest.TestCase):
    """AST guard enforcing the strictly acyclic 5-layer package architecture."""

    def _assert_no_imports(self, directory: Path, forbidden_prefixes: tuple[str, ...]) -> None:
        for py_file in sorted(directory.rglob("*.py")):
            imports = _imported_modules(py_file)
            for mod in sorted(imports):
                for prefix in forbidden_prefixes:
                    if mod == prefix or mod.startswith(prefix + "."):
                        self.fail(
                            f"Architecture violation: {py_file.relative_to(PROJECT_ROOT)} "
                            f"imports forbidden module {mod!r} (rule: no {prefix!r})"
                        )

    def test_rl_core_never_imports_tools_analysis_or_micro_studies(self):
        self._assert_no_imports(
            CODE_ROOT / "rl",
            (
                "_david.code.tools",
                "_david.code.analysis",
                "_david.code.micro_studies",
            ),
        )

    def test_tools_never_imports_analysis_or_micro_studies(self):
        self._assert_no_imports(
            CODE_ROOT / "tools",
            ("_david.code.analysis", "_david.code.micro_studies"),
        )

    def test_analysis_never_imports_tools_or_micro_studies(self):
        self._assert_no_imports(
            CODE_ROOT / "analysis",
            ("_david.code.tools", "_david.code.micro_studies"),
        )

    def test_pure_tsv_analysis_modules_never_import_rl_run_or_torch(self):
        pure_modules = (
            "_helpers.py",
            "metrics.py",
            "scorecard.py",
            "collapse.py",
            "diversity.py",
            "atlas_v2.py",
            "health.py",
        )
        for name in pure_modules:
            path = CODE_ROOT / "analysis" / name
            imports = _imported_modules(path)
            for forbidden in ("_david.code.rl.run", "torch"):
                for mod in imports:
                    if mod == forbidden or mod.startswith(forbidden + "."):
                        self.fail(f"{name} must stay pure TSV (no {forbidden!r}), found {mod!r}")

    def test_metacentrum_job_uses_stdlib_only(self):
        job_py = CODE_ROOT / "tools" / "metacentrum" / "job.py"
        imports = _imported_modules(job_py)
        for mod in imports:
            top = mod.split(".", 1)[0]
            self.assertNotIn(
                top,
                {"_david", "drugex", "torch", "rdkit", "numpy", "pandas", "scipy", "matplotlib"},
                f"job.py must stay stdlib-only, found {mod!r}",
            )


class FailureValues(unittest.TestCase):
    def test_sa_failure_is_the_worst_value_not_the_best(self):
        mols = [Chem.MolFromSmiles("CCO"), None]
        raw = Property("SA").getScores(mols)
        self.assertAlmostEqual(raw[1], 10.0)
        reward = Property("SA", modifier=ClippedScore(lower_x=5.0, upper_x=3.0))(mols)
        self.assertAlmostEqual(reward[1], 0.0)
        self.assertGreater(reward[0], reward[1])

    def test_upward_properties_keep_zero_on_failure(self):
        for prop in ("QED", "MW", "logP"):
            self.assertEqual(FAILURE_VALUES.get(prop, 0.0), 0.0, prop)
            self.assertAlmostEqual(Property(prop).getScores([None])[0], 0.0, msg=prop)

    def test_unparameterized_and_non_finite_energy_sort_last(self):
        with patch.object(conformers, "_force_field", return_value=None):
            self.assertEqual(
                conformers.single_point_energy(Chem.MolFromSmiles("CCO"), small()), math.inf
            )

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
        marked = objectives.mark_desired(frame, ["ROCS", "SA"], [0.0, 0.0])
        self.assertEqual(marked["Desired"].tolist(), [1, 0])

    @staticmethod
    def _calibrate(cfg, frame, smiles):
        with (
            patch.object(DrugExEnvironment, "getScores", return_value=frame),
            patch.object(DrugExEnvironment, "getScorerKeys", return_value=["A", "B"]),
        ):
            return objectives.calibrate_thresholds(cfg, [None, None], smiles)

    def test_fixed_thresholds_bypass_percentile_and_validate_length(self):
        frame = pd.DataFrame({"Valid": [1, 1], "A": [0.1, 2.0], "B": [0.1, 0.9]})
        thresholds, _ = self._calibrate(small(fixed_thresholds=(1.5, 0.25)), frame, ["C", "CC"])
        self.assertEqual(thresholds, [1.5, 0.25])
        with self.assertRaises(ValueError):
            self._calibrate(small(fixed_thresholds=(1.0,)), frame, ["C", "CC"])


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

    def test_minimization_lowers_reference_energy_and_keeps_bank_size(self):
        cfg = replace(small(), reference_attempts=8, reference_conformers=3)
        with tempfile.TemporaryDirectory() as directory:
            relaxed, plain = self._both_arms(cfg, directory)
        self.assertEqual(len(relaxed), len(plain))
        best_relaxed = min(conformers.single_point_energy(mol, cfg) for mol in relaxed)
        best_plain = min(conformers.single_point_energy(mol, cfg) for mol in plain)
        self.assertLess(best_relaxed, best_plain)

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
                for mol in parallel.read_sdf(path):
                    out.setdefault(mol.GetProp("_Name"), []).append(
                        mol.GetConformer().GetPositions()
                    )
                return out

        serial, par = embed(1), embed(4)
        self.assertEqual(set(serial), set(par))
        self.assertTrue(serial)
        for name, poses in serial.items():
            np.testing.assert_allclose(
                np.array(poses), np.array(par[name]), atol=1e-12, err_msg=name
            )

    def test_force_field_is_mmff94s_never_falls_back_and_protonate_is_off(self):
        self.assertEqual(conformers.FORCE_FIELD, "MMFF94s")
        self.assertFalse(conformers.PROTONATE)
        with patch.object(AllChem, "MMFFHasAllMoleculeParams", return_value=False):
            self.assertIsNone(conformers._force_field(Chem.MolFromSmiles("CCO"), small()))

    def test_unconverged_and_faulting_conformers_survive_with_energy_recorded(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)

        class Unconverged:
            def Minimize(self, maxIts=0):
                return 1

            def CalcEnergy(self):
                return 12.5

        with patch.object(conformers, "_force_field", return_value=Unconverged()):
            out, reason = conformers._relax((mol, small(minimize=True), False))
        self.assertIsNotNone(out)
        self.assertEqual(reason, "unconverged")
        self.assertAlmostEqual(out.GetDoubleProp("Energy"), 12.5)
        self.assertEqual(out.GetIntProp("MinimizeStatus"), 1)

        class Exploding:
            def Minimize(self, maxIts=0):
                raise ValueError("bad direction")

            def CalcEnergy(self):
                return 0.0

        with patch.object(conformers, "_force_field", return_value=Exploding()):
            out2, reason2 = conformers._relax((mol, small(), False))
        self.assertIsNotNone(out2)
        self.assertEqual(reason2, "relax_raised")

    def test_strict_stereo_applies_only_to_reference_and_candidates_skip_stereo_key(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CC"))
        AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)

        class Relaxed:
            def Minimize(self, maxIts=0):
                return 0

            def CalcEnergy(self):
                return 1.0

        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", side_effect=["before", "after"]),
        ):
            kept, reason = conformers._relax((mol, small(), True))
        self.assertIsNone(kept)
        self.assertEqual(reason, "stereo_changed")

        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", return_value=None),
        ):
            self.assertEqual(
                conformers._relax((mol, small(), True))[1], "stereo_uncheckable"
            )

        # Candidate relaxation (strict_stereo=False) must skip _stereo_key completely and still record Energy.
        with (
            patch.object(conformers, "_force_field", return_value=Relaxed()),
            patch.object(conformers, "_stereo_key", side_effect=AssertionError("must skip")),
        ):
            kept_cand, reason_cand = conformers._relax((mol, small(), False))
        self.assertIsNotNone(kept_cand)
        self.assertEqual(reason_cand, "converged")
        self.assertAlmostEqual(kept_cand.GetDoubleProp("Energy"), 1.0)
        self.assertEqual(kept_cand.GetIntProp("MinimizeStatus"), 0)

    def test_per_instance_relaxation_counts_and_reference_stereoisomer_guard(self):
        cfg = replace(
            small(),
            reference_smiles="C[C@H](O)CC",
            reference_attempts=4,
            reference_conformers=2,
            minimize=True,
        )
        gen_a = conformers.RelaxingConformerGenerator(cfg)
        gen_b = conformers.RelaxingConformerGenerator(cfg)
        with tempfile.TemporaryDirectory() as directory:
            gen_a.genConformers(["CCO"], directory)
            self.assertGreater(sum(gen_a.relaxation_counts.values()), 0)
            self.assertEqual(gen_b.relaxation_counts, {})

            bank = conformers.build_reference(replace(cfg, minimize=False), Path(directory) / "ref.sdf")
            expected = Chem.MolToSmiles(Chem.MolFromSmiles(cfg.reference_smiles))
            self.assertTrue(bank)
            self.assertEqual({conformers._stereo_key(m) for m in bank}, {expected})

            with (
                patch.object(conformers, "_stereo_key", return_value="unexpected"),
                self.assertRaises(RuntimeError),
            ):
                conformers.build_reference(replace(cfg, minimize=False), Path(directory) / "bad.sdf")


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
        return objectives.build_environment(
            [scorer, Property("SA")], [0.0, 0.0], objectives.reward_scheme("PRCD")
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

    def test_internal_chunking_deduplicates_across_chunks_and_preserves_components(self):
        smiles = ["CCO", "CCN", "CCC", "CCO", "c1ccccc1", "CCO"]
        with tempfile.TemporaryDirectory() as directory:
            cfg, path = self._bank(directory)
            scorer = self._scorer(cfg, path)
            whole = scorer.getScores(smiles)
            whole_comp = dict(scorer.components)
            with patch.object(rocs, "SCORE_CHUNK", 2):
                chunked = scorer.getScores(smiles)
                chunked_comp = dict(scorer.components)
        np.testing.assert_allclose(chunked, whole, atol=1e-9)
        self.assertEqual(set(chunked_comp), set(whole_comp))
        for key in whole_comp:
            np.testing.assert_allclose(chunked_comp[key], whole_comp[key], atol=1e-9)

    def test_components_sum_to_combo_and_survive_environment_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self._scorer(*self._bank(directory))
            self.assertEqual(len(scorer.getKey()), 1)
            env = self._two_objectives(scorer)
            keys = env.getScorerKeys()
            self.assertEqual(len(keys), 2)
            self.assertNotIn("ShapeTanimoto", keys)
            self.assertNotIn("ColorTanimoto", keys)

            raw = ["C(C)O", "C(C)N"]  # non-canonical
            frame = env.getScores(raw)
            split = scorer.component_frame(raw)
            total = np.asarray(split["ShapeTanimoto"]) + np.asarray(split["ColorTanimoto"])
            combo = frame[scorer.getKey()[0]].to_numpy(dtype=float)
            np.testing.assert_allclose(total, combo, atol=1e-9)

    def test_alignment_weight_validation_and_malformed_align_handling(self):
        with self.assertRaises(ValueError):
            replace(Config(), alignment_shape_weight=1.5)
        with tempfile.TemporaryDirectory() as directory:
            _, path = self._bank(directory)
            reference = next(m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m)
            with patch.object(rocs.rdShapeAlign, "AlignMol", return_value=None):
                self.assertEqual(rocs.pair_components(reference, reference, opt_param=0.5), (0.0, 0.0))


class Provenance(unittest.TestCase):
    def test_kernel_hashes_and_rl_scoped_source_digests(self):
        digests = provenance.kernel_fingerprint(PROJECT_ROOT)
        self.assertEqual(set(digests), set(provenance.KERNEL_FILES))
        for name, value in digests.items():
            self.assertNotEqual(value, "missing", name)
            self.assertEqual(len(value), 64, name)

        src = provenance.source_digests()
        for expected in (
            "config.py",
            "conformers.py",
            "objectives.py",
            "parallel.py",
            "prior_cache.py",
            "provenance.py",
            "rocs.py",
            "run.py",
        ):
            self.assertIn(expected, src)
        # Must stay scoped strictly to rl/ (no tools/analysis/micro_studies paths).
        self.assertFalse(any("/" in key for key in src))

    def test_manifest_states_are_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            manifest = provenance.Manifest(path, run="x")
            self.assertEqual(json.loads(path.read_text())["state"], "running")
            manifest.update(state="failed", error="boom")
            self.assertEqual(json.loads(path.read_text())["state"], "failed")
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    def test_iter_run_dirs_finds_nested_runs_and_skips_internal_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = root / "QED" / "PRCD" / "20261114_0100_dp_m1e05q1"
            run_b = root / "new_runs" / "20261114_0200_dw_m1e05q0"
            for r in (run_a, run_b):
                r.mkdir(parents=True)
                (r / "manifest.json").write_text('{"state": "complete"}')
            for decoy in (
                root / "conformer" / "fake",
                root / "rebuild_logs" / "fake",
                run_a / "models" / "nested",
            ):
                decoy.mkdir(parents=True, exist_ok=True)
                (decoy / "manifest.json").write_text('{"state": "complete"}')
            self.assertEqual(iter_run_dirs(root), [run_a, run_b])


class Configuration(unittest.TestCase):
    def test_default_includes_qed_and_validates_scheme_and_color_ff(self):
        self.assertTrue(Config().include_qed)
        with self.assertRaises(ValueError):
            replace(Config(), sa_reward_zero=3.0, sa_reward_one=5.0)
        with self.assertRaises(ValueError):
            replace(Config(), epochs=3, min_epochs=50)
        with self.assertRaises(ValueError):
            replace(Config(), scheme="BOGUS")
        with self.assertRaises(ValueError):
            replace(Config(), color_ff="unknown_ff")

    def test_override_and_legacy_from_dict_round_trip(self):
        with self.assertRaises(SystemExit):
            parse_dataclass_overrides(Config, ["not_a_field=1"])
        cfg = parse_dataclass_overrides(
            Config, ["epochs=3", "min_epochs=1", "minimize=False", "fixed_thresholds=0.8,1.0"]
        )
        self.assertEqual(cfg.epochs, 3)
        self.assertIs(cfg.minimize, False)
        self.assertEqual(cfg.fixed_thresholds, (0.8, 1.0))
        self.assertEqual(
            parse_dataclass_overrides(Config, ["fixed_thresholds="]).fixed_thresholds, ()
        )
        # Legacy runs record include_qed=False and obsolete fields (n_eval, track_conformer_basins).
        restored = Config.from_dict(
            {
                "epsilon": 0.02,
                "minimize": False,
                "include_qed": False,
                "n_eval": 500,
                "track_conformer_basins": False,
                "use_prior_cache": True,
            }
        )
        self.assertAlmostEqual(restored.epsilon, 0.02)
        self.assertFalse(restored.minimize)
        self.assertFalse(restored.include_qed)
        self.assertFalse(hasattr(restored, "n_eval"))
        self.assertIsNotNone(cfg_mod.EGCG)


class RewardSchemes(unittest.TestCase):
    def test_schemes_weights_and_environment(self):
        self.assertIsInstance(objectives.reward_scheme("PRCD"), ParetoCrowdingDistance)
        self.assertIsInstance(objectives.reward_scheme("WS"), WeightedSum)
        self.assertEqual(sorted(SCHEMES), ["PRCD", "PRTD", "WS"])
        with self.assertRaises(ValueError) as caught:
            objectives.reward_scheme("pareto")
        self.assertIn("PRCD", str(caught.exception))

        ws = objectives.reward_scheme("WS")
        values = np.array([[0.9, 0.2], [0.2, 0.9], [0.5, 0.5]])
        loose = ws(["C", "CC", "CCC"], values, np.array([0.0, 0.0]))
        tight = ws(["C", "CC", "CCC"], values, np.array([0.8, 0.1]))
        self.assertFalse(np.allclose(loose, tight))

        for scheme in ("WS", "PRCD", "PRTD"):
            rocs_s = objectives.build_scorers(small(scheme=scheme), [Chem.MolFromSmiles("c1ccccc1")])[0]
            self.assertIsNotNone(rocs_s.getModifier(), scheme)
        modifier = objectives.build_scorers(
            small(scheme="WS"), [Chem.MolFromSmiles("c1ccccc1")]
        )[0].getModifier()
        np.testing.assert_allclose(
            modifier(np.array([0.0, 1.0, 2.0])), np.array([0.0, 0.5, 1.0]), atol=1e-9
        )
        env = objectives.build_environment([Property("SA")], [0.0], objectives.reward_scheme("WS"))
        self.assertIsInstance(env.rewardScheme, WeightedSum)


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

            def likelihood(self, seq):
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

    def test_batch_size_splits_gradient_not_scoring(self):
        for batch_size, expected_steps in ((16, 32), (128, 4), (500, 1)):
            scored, steps = self._policy_gradient(500, batch_size)
            self.assertEqual(scored, [500])
            self.assertEqual(steps, expected_steps)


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
    def test_workers_returns_int_and_ignores_omp_cap(self):
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "PBS_NUM_PPN": "8"}, clear=False):
            count = parallel.resolve_workers(-1)
            self.assertIsInstance(count, int)
            self.assertEqual(count, 8)

    def test_working_broken_and_wedged_pools(self):
        with patch.dict("os.environ", {"DRUGEX_MP_CONTEXT": "spawn"}):
            self.assertEqual(parallel.check_pool(timeout=90.0), "spawn")

        class _Dead:
            def get_start_method(self):
                return "forkserver"

            def Pool(self, workers):
                raise OSError(24, "Too many open files")

        with (
            patch.object(parallel, "_POOL_BROKEN", False),
            patch.object(parallel, "pool_context", return_value=_Dead()),
        ):
            self.assertIn("broken", parallel.check_pool(timeout=1.0))

        wedged = _WedgedPool()
        started = time.perf_counter()
        with (
            patch.object(parallel, "_POOL_BROKEN", False),
            patch.object(parallel, "pool_context", return_value=wedged),
        ):
            result = parallel.check_pool(timeout=0.2)
            self.assertIn("broken", result)
            self.assertTrue(wedged.terminated)
            self.assertLess(time.perf_counter() - started, 10.0)
            self.assertEqual(parallel.map_tasks(parallel._identity, list(range(40)), 2), list(range(40)))

    def test_multi_core_run_refuses_to_start_without_workers(self):
        with patch.object(parallel, "_POOL_BROKEN", True):
            self.assertIsNone(parallel.serial_run_refusal(small(n_jobs=1)))
            refusal = parallel.serial_run_refusal(small(n_jobs=16))
            self.assertIsNotNone(refusal)
            self.assertIn("DRUGEX_MP_CONTEXT=fork", refusal)
        with patch.object(parallel, "_POOL_BROKEN", False):
            self.assertIsNone(parallel.serial_run_refusal(small(n_jobs=16)))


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

    def test_complete_incomplete_truncated_and_empty_smiles_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.tsv"
            self.assertFalse(arm_is_complete(path, 2))
            self._arm_frame(1).to_csv(path, sep="\t", index=False)
            self.assertFalse(arm_is_complete(path, 2))
            path.write_text("SMILES\tCanonical\tValid\tDesired\nnot a complete row")
            self.assertFalse(arm_is_complete(path, 1))
            table = self._arm_frame(2)
            table.to_csv(path, sep="\t", index=False)
            self.assertTrue(arm_is_complete(path, 2))

            lines = path.read_text().splitlines()
            lines[-1] = "\t".join(lines[-1].split("\t")[:5])
            path.write_text("\n".join(lines) + "\n")
            self.assertFalse(arm_is_complete(path, 2))

            table.loc[1, ["SMILES", "Canonical"]] = ""
            table.loc[1, "Valid"] = 0
            table.to_csv(path, sep="\t", index=False)
            self.assertTrue(arm_is_complete(path, 2))

    def test_write_arm_origin_and_recorded_arm_size(self):
        frame = self._arm_frame(2).drop(columns="SMILES")
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            path = run_dir / "arm.tsv"
            rebuilt = write_arm(path, frame, ["CC", "CCC"], origin="rebuilt", seed=42)
            self.assertEqual(rebuilt["origin"], "rebuilt")
            self.assertTrue(rebuilt["sampled"])
            prior = write_arm(path, frame, ["CC", "CCC"], origin="prior", seed=42)
            self.assertFalse(prior["sampled"])
            with self.assertRaises(ValueError):
                write_arm(path, frame, ["CC", "CCC"], origin="guessed")

            self._arm_frame(2).to_csv(
                run_dir / f"final_{STOP_ARM}.tsv", sep="\t", index=False
            )
            self.assertFalse(stop_arm_complete(run_dir, 5000))
            (run_dir / "manifest.json").write_text(
                json.dumps({"arms": {STOP_ARM: {"n": 2}}})
            )
            self.assertEqual(recorded_arm_size(run_dir, STOP_ARM), 2)
            self.assertTrue(stop_arm_complete(run_dir, 5000))

    def test_metrics_monitor_suppresses_rl_pkg_and_closes_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            mon = runner._MetricsMonitor(str(Path(directory) / "rl"), save_smiles=True)
            try:
                mon.saveModel(object())
                self.assertFalse((Path(directory) / "rl.pkg").exists())
            finally:
                mon.close()
            self.assertTrue(mon.outLog.closed)

    def test_pipeline_checkpoint_and_incomplete_arm_guards(self):
        cfg = small(n_final=2, fixed_thresholds=(0.5, 0.5), include_qed=False)
        env = types.SimpleNamespace(
            getScorerKeys=lambda: ["ROCS", "SA"],
            getScores=lambda smiles: pd.DataFrame({"ROCS": [0.5] * len(smiles)}),
        )
        explorer = unittest.mock.Mock()
        explorer.getModel.return_value = {}

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run_incomplete"
            (run_dir / "models").mkdir(parents=True)
            manifest = provenance.Manifest(run_dir / "manifest.json")
            with (
                patch.dict(os.environ, {"DRUGEX_PRIOR_CACHE": "off"}),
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
                patch.object(runner, "stop_arm_complete", return_value=False),
            ):
                status = runner._pipeline(cfg, run_dir, {"thresholds": [0.5, 0.5]}, manifest, time.monotonic())
            self.assertEqual(status, 1)
            self.assertEqual(manifest.data["state"], "failed")
            self.assertTrue((run_dir / "models" / f"{STOP_ARM}.pkg").is_file())
            self.assertFalse((run_dir / "models" / "interrupted.pkg").exists())

            # Interrupted training must write interrupted.pkg, NOT desired_ratio_at_stop.pkg.
            run_int = Path(directory) / "run_interrupted"
            (run_int / "models").mkdir(parents=True)
            agent = unittest.mock.Mock()
            agent.getModel.return_value = {"w": 1}
            interrupted_explorer = unittest.mock.Mock()
            interrupted_explorer.getModel.return_value = {"w": 1}
            interrupted_explorer.fit.side_effect = KeyboardInterrupt()
            with (
                patch.object(runner, "SequenceExplorer", return_value=interrupted_explorer),
                self.assertRaises(KeyboardInterrupt),
            ):
                runner._train_policy(cfg, run_int, agent, agent, env)
            self.assertTrue((run_int / "models" / "interrupted.pkg").is_file())
            self.assertFalse((run_int / "models" / f"{STOP_ARM}.pkg").exists())


class PriorCacheTests(unittest.TestCase):
    def test_implicit_enable_and_escape_hatch(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DRUGEX_PRIOR_CACHE", None)
            self.assertTrue(prior_cache.is_prior_cache_enabled())
        for off in ("0", "off", "false", "no"):
            with patch.dict(os.environ, {"DRUGEX_PRIOR_CACHE": off}):
                self.assertFalse(prior_cache.is_prior_cache_enabled(), off)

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
        for mutated in (
            replace(base, minimize=False),
            replace(base, color_ff="fdef"),
            replace(base, max_conformers=4),
            replace(base, alignment_shape_weight=0.2),
        ):
            self.assertNotEqual(
                prior_cache.prior_cache_key(base), prior_cache.prior_cache_key(mutated)
            )
        with patch.object(Config, "pretrained", return_value=(Path("missing.pkg"), Path("missing.vocab"))):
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
            scorers_no_qed = objectives.build_scorers(cfg_no_qed, refs)
            live_thresh, live_scores = objectives.calibrate_thresholds(cfg_no_qed, scorers_no_qed, smiles)
            env = objectives.build_environment(scorers_no_qed, live_thresh, objectives.reward_scheme("PRCD"))
            diag = parallel.components(env, smiles)

            bundle = prior_cache.save_prior_bundle(
                cfg_no_qed, ref_sdf, smiles, live_scores, diag, origin="test", cache_root=cache_dir
            )
            self.assertIsNotNone(bundle)

            cfg_qed = small(
                minimize=False,
                include_qed=True,
                n_prior=len(smiles),
                sa_reward_zero=4.5,
                sa_reward_one=2.0,
            )
            loaded = prior_cache.load_prior_bundle(cfg_qed, smiles, cache_root=cache_dir)
            self.assertIsNotNone(loaded)
            scorers_qed = objectives.build_scorers(cfg_qed, refs)
            projected = prior_cache.project_prior_scores(loaded.scores, cfg_qed, scorers_qed)
            proj_keys = objectives.scorer_keys(scorers_qed)
            proj_thresh = objectives.thresholds_from_scores(cfg_qed, scorers_qed, projected, proj_keys)

            live_thresh_qed, live_scores_qed = objectives.calibrate_thresholds(cfg_qed, scorers_qed, smiles)
            np.testing.assert_allclose(proj_thresh, live_thresh_qed, atol=1e-6)
            for col in ("Valid", *proj_keys):
                np.testing.assert_allclose(
                    projected[col].to_numpy(), live_scores_qed[col].to_numpy(), atol=1e-6
                )
            invalid = projected["Valid"] == 0
            self.assertEqual(int(invalid.sum()), 3)
            self.assertTrue(np.allclose(projected.loc[invalid, "SA"], 0.0))
            self.assertIsNone(
                prior_cache.load_prior_bundle(cfg_qed, list(reversed(smiles)), cache_root=cache_dir)
            )

    def test_pipeline_hits_prior_cache_and_atomic_publish_is_safe(self):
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
            ):
                status2 = runner._pipeline(cfg, run2, {}, manifest2, time.monotonic())
            self.assertEqual(status2, 0)
            self.assertTrue(str(manifest2.data["prior_cache"]).startswith("hit:"))
            self.assertEqual(manifest1.data["thresholds"], manifest2.data["thresholds"])
            pd.testing.assert_frame_equal(
                pd.read_csv(run1 / "prior.tsv", sep="\t"),
                pd.read_csv(run2 / "prior.tsv", sep="\t"),
            )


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
            patch.object(parallel, "_POOL_BROKEN", False),
            patch.object(parallel, "pool_context", return_value=_CrashingContext()),
        ):
            with self.assertRaises(RuntimeError):
                parallel.map_tasks(parallel._identity, list(range(40)), 4)

            gen = conformers.RelaxingConformerGenerator(cfg)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
                parallel.parallel_embed(
                    ["CCO"] * 10,
                    tmp,
                    n_jobs=4,
                    native_kwargs=gen._native_kwargs(),
                    serial=lambda: str(Path(tmp) / "serial.sdf"),
                )

        ref = Chem.MolFromSmiles("CCO")
        AllChem.EmbedMolecule(ref)
        with tempfile.TemporaryDirectory() as tmp:
            ref_sdf = Path(tmp) / "ref.sdf"
            parallel.write_sdf(ref_sdf, [ref])
            scorer = rocs.ComboROCSScorer(
                conformer_generator=conformers.RelaxingConformerGenerator(cfg),
                references=[str(ref_sdf)],
                n_jobs=4,
            )
            with (
                patch.object(parallel, "_POOL_BROKEN", False),
                patch.object(rocs, "pool_context", return_value=_CrashingContext()),
                patch.object(scorer.conformer_generator, "genConformers", return_value=str(ref_sdf)),
                patch.object(rocs, "_group_conformers_by_mol", return_value={i: [ref] for i in range(10)}),
                self.assertRaises(RuntimeError),
            ):
                scorer._score_chunk([f"C{'C' * i}" for i in range(10)])

    def test_empty_conformer_output_and_all_dropped_relaxation_fail_fast(self):
        cfg = small(n_jobs=1, minimize=False)
        gen = conformers.RelaxingConformerGenerator(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            empty_sdf = Path(tmp) / "conformers.sdf"
            empty_sdf.write_text("")
            with patch.object(conformers, "parallel_embed", return_value=empty_sdf):
                self.assertEqual(gen.genConformers(["CCO"], tmp), str(empty_sdf))
                self.assertEqual(gen.genConformers(["invalid_smiles"] * 12, tmp), str(empty_sdf))
                with self.assertRaises(RuntimeError):
                    gen.genConformers(["CCO"] * 10, tmp)

        cfg_min = small(n_jobs=1, minimize=True)
        mols = []
        for idx in range(10):
            mol = Chem.MolFromSmiles("CCO")
            AllChem.EmbedMolecule(mol)
            mol.SetProp("_Name", f"mol_{idx}+0")
            mols.append(mol)
        with tempfile.TemporaryDirectory() as tmp:
            sdf = Path(tmp) / "conformers.sdf"
            parallel.write_sdf(sdf, mols)
            with (
                patch.object(conformers, "_relax", side_effect=lambda t: (None, "solver_raised")),
                self.assertRaises(RuntimeError),
            ):
                conformers.relax_sdf(sdf, cfg_min)


if __name__ == "__main__":
    unittest.main()
