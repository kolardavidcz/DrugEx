"""Unit tests for the sacred RL core (``_david.code.rl``) and architecture boundaries."""

from __future__ import annotations

import ast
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
from rdkit.Chem import AllChem, rdMolTransforms

from _david.code.rl import objectives
from _david.code.rl import run as runner
from _david.code.rl.config import (
    EGCG,
    PROJECT_ROOT,
    ROCS_PUBLISHED_MAX,
    Config,
    FixedThreshold,
    PriorPercentileThreshold,
    ReferenceScoreThreshold,
    TanimotoCombo,
    TverskyCombo,
)
from _david.code.rl.infra import butina, parallel, prior_cache, provenance, query_profiles
from _david.code.rl.infra.provenance import STOP_ARM
from _david.code.rl.scorers import conformers, dissimilarity, rocs
from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import ParetoCrowdingDistance
from drugex.training.scorers.modifiers import ClippedScore
from drugex.training.scorers.properties import Property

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
                "_david.archive",
            ),
        )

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


class Conformers(unittest.TestCase):
    def test_build_reference_is_deterministic_preserves_stereo_and_enforces_rmsd_diversity(self):
        cfg = replace(
            small(),
            conformer_engine="ETKDGv3",
            reference_smiles="C[C@H](O)CC(=O)Nc1ccccc1",
            reference_attempts=24,
            reference_conformers=3,
            reference_rmsd=0.5,
        )
        expected = Chem.MolToSmiles(Chem.MolFromSmiles(cfg.reference_smiles))
        with tempfile.TemporaryDirectory() as directory:
            bank_a = conformers.build_reference(cfg, Path(directory) / "a.sdf")
            bank_b = conformers.build_reference(cfg, Path(directory) / "b.sdf")
            self.assertGreaterEqual(len(bank_a), 2)
            self.assertLessEqual(len(bank_a), cfg.reference_conformers)
            self.assertEqual(len(bank_a), len(bank_b))
            self.assertEqual({conformers.stereo_smiles(m) for m in bank_a}, {expected})
            for ma, mb in zip(bank_a, bank_b, strict=True):
                np.testing.assert_allclose(
                    ma.GetConformer().GetPositions(), mb.GetConformer().GetPositions(), atol=0
                )
            probes = [Chem.RemoveHs(Chem.Mol(m)) for m in bank_a]
            for i in range(len(probes)):
                for j in range(i + 1, len(probes)):
                    self.assertGreater(conformers._rmsd(probes[i], probes[j]), cfg.reference_rmsd)

            with (
                patch.object(conformers, "stereo_smiles", return_value="unexpected"),
                self.assertLogs("_david.code.rl.scorers.conformers", level="WARNING") as logs,
                self.assertRaises(RuntimeError),
            ):
                conformers.build_reference(cfg, Path(directory) / "bad.sdf")
            self.assertTrue(any("reference embedding dropped" in msg for msg in logs.output))

    def test_pubchem3d_rmsd_pred_and_butina_auto_shrink_and_nesting(self):
        # Verify PubChem3D RMSD_pred across rigid, moderate, and flexible archetypes (Bolton 2011).
        cases = [
            ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0.4),  # Caffeine (rigid)
            ("CC(=O)Oc1ccccc1C(=O)O", 0.4),  # Aspirin
            (EGCG, 0.6),  # EGCG (33 HA, 3 rotB, 3 sp3 ring atoms)
            ("O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1", 0.8),  # Haloperidol (6 rotB)
        ]
        for smi, expected_cut in cases:
            mol = Chem.MolFromSmiles(smi)
            self.assertEqual(conformers.pubchem3d_rmsd_cutoff(mol), expected_cut)

        # Rigid molecule must auto-shrink to 1 conformer even when K=4 is requested.
        with tempfile.TemporaryDirectory() as directory:
            caff_cfg = replace(
                small(),
                conformer_engine="ETKDGv3",
                reference_smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                reference_attempts=20,
                reference_conformers=4,
                reference_rmsd=None,
            )
            caff_bank = conformers.build_reference(caff_cfg, Path(directory) / "caff.sdf")
            self.assertEqual(len(caff_bank), 1)

            # Nesting invariant: top K=1 centroid must be bit-identical to first centroid of K=3.
            flex_cfg1 = replace(
                small(),
                conformer_engine="ETKDGv3",
                reference_smiles="C[C@H](O)CC(=O)Nc1ccccc1",
                reference_attempts=30,
                reference_conformers=1,
                reference_rmsd=None,
            )
            flex_cfg3 = replace(flex_cfg1, reference_conformers=3)
            b1 = conformers.build_reference(flex_cfg1, Path(directory) / "f1.sdf")
            b3 = conformers.build_reference(flex_cfg3, Path(directory) / "f3.sdf")
            self.assertGreaterEqual(len(b3), 2)
            np.testing.assert_allclose(
                b1[0].GetConformer().GetPositions(), b3[0].GetConformer().GetPositions(), atol=0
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
        cfg = replace(small(), max_conformers=2, max_isomers=1)

        def embed(n_jobs):
            with tempfile.TemporaryDirectory() as directory:
                generator = conformers.ETKDGConformerGenerator(replace(cfg, n_jobs=n_jobs))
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

    def test_parallel_embedding_multi_isomer_is_bit_identical_to_serial(self):
        smiles = [
            "CC(C)C(N)C(=O)NC(Cc1ccccc1)C(=O)O",  # 2 stereocenters -> 4 isomers
            "C1CC2CCC1C2",  # bridged bicyclic
            "not_a_smiles",  # invalid
            "C" * 60,  # exceeds max_atoms (50)
            "CC(O)CC(N)C",  # 2 stereocenters -> 4 isomers
            "CC(=O)Nc1ccccc1",
            "CCOC(=O)C(C)O",
            "CN1CCCC1C(=O)O",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "c1ccc2c(c1)ccc(O)c2",
        ]
        cfg = replace(small(), max_conformers=4, max_isomers=4)

        def embed(n_jobs):
            with tempfile.TemporaryDirectory() as directory:
                generator = conformers.ETKDGConformerGenerator(replace(cfg, n_jobs=n_jobs))
                path = Path(generator.genConformers(smiles, directory))
                raw_sdf = path.read_text(encoding="utf-8")
                coords = {}
                for mol in parallel.read_sdf(path):
                    coords.setdefault(mol.GetProp("_Name"), []).append(
                        mol.GetConformer().GetPositions()
                    )
                return raw_sdf, coords

        serial_sdf, serial_coords = embed(1)
        par_sdf, par_coords = embed(4)
        self.assertTrue(any("+1" in name for name in serial_coords))
        self.assertEqual(par_sdf, serial_sdf)
        self.assertEqual(set(par_coords), set(serial_coords))
        for name, poses in serial_coords.items():
            np.testing.assert_allclose(
                np.array(poses), np.array(par_coords[name]), atol=0, err_msg=name
            )

    def test_align_conformers_preserves_geometry_stereo_and_exports_multichain_pdb(self):
        # Embed 3 distinct EGCG poses, scramble poses #2..3 with large proper rigid transforms,
        # and verify global + core alignment preserve internal geometry/stereo while reducing RMSD.
        mol = Chem.AddHs(Chem.MolFromSmiles(EGCG))
        params = AllChem.ETKDGv3()
        params.randomSeed = 17
        params.numThreads = 1
        params.pruneRmsThresh = -1.0
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=6, params=params))
        raw: list[Chem.Mol] = []
        for cid in cids[:3]:
            single = Chem.Mol(mol, True)
            single.AddConformer(mol.GetConformer(int(cid)), assignId=True)
            raw.append(single)
        rng = np.random.default_rng(7)
        for m in raw[1:]:
            q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if np.linalg.det(q_mat) < 0:
                q_mat[:, 0] *= -1
            tf = np.eye(4)
            tf[:3, :3] = q_mat
            tf[:3, 3] = rng.uniform(8.0, 20.0, size=3)
            rdMolTransforms.TransformConformer(m.GetConformer(), tf)

        expected_stereo = conformers.stereo_smiles(raw[0])
        for mode in ("global", "core"):
            aligned, info = conformers.align_conformers(raw, mode=mode)
            self.assertEqual(len(aligned), len(raw))
            self.assertEqual(info["mode"], mode)
            # Anchor conformer #1 stays bit-identical (preserves K-nesting invariant)
            np.testing.assert_allclose(
                aligned[0].GetConformer().GetPositions(),
                raw[0].GetConformer().GetPositions(),
                atol=0,
            )
            # Zero internal distortion & exact stereochemistry preservation
            self.assertLess(info["max_internal_dist_err"], 1e-11)
            self.assertEqual({conformers.stereo_smiles(m) for m in aligned}, {expected_stereo})
            # Raw scrambled RMSD (> 10 A) strictly collapses after superposition
            for raw_r, ali_r in zip(info["raw_unaligned_rmsd"], info["aligned_sym_rmsd"], strict=True):
                self.assertGreater(raw_r, 5.0)
                self.assertLess(ali_r, raw_r)
            if mode == "core":
                self.assertEqual(info["core_atom_count"], 10)
                self.assertTrue(all(r < 0.6 for r in info["aligned_core_rmsd"]))

        with tempfile.TemporaryDirectory() as directory:
            pdb_path = conformers.export_aligned_ensemble_pdb(
                aligned, Path(directory) / "egcg_aligned.pdb", include_hs=False
            )
            parsed = Chem.MolFromPDBFile(str(pdb_path), removeHs=False, sanitize=False)
            self.assertIsNotNone(parsed)
            chains = sorted({a.GetPDBResidueInfo().GetChainId() for a in parsed.GetAtoms()})
            self.assertEqual(chains, ["A", "B", "C"])


class Rocs(unittest.TestCase):
    def _bank(self, directory):
        cfg = replace(
            small(),
            reference_smiles="CCO",
            reference_attempts=3,
            reference_conformers=1,
        )
        path = Path(directory) / "ref.sdf"
        conformers.build_reference(cfg, path)
        return cfg, path

    def _scorer(self, cfg, path, **changes):
        return rocs.ComboROCSScorer(
            conformer_generator=conformers.ETKDGConformerGenerator(cfg),
            references=str(path),
            score_type="TanimotoCombo",
            color_ff=cfg.color_ff,
            n_jobs=cfg.n_jobs,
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
            # Include featureless cyclohexane ("C1CCCCC1") to verify PR #25 6-type "0\n" parity,
            # and >= 8 unique molecules so the parallel worker pool (worker-side PrepareConformer) runs.
            smis = (
                "C1CCCCC1",
                "CCO",
                "CCN",
                "CCC",
                "c1ccccc1O",
                "CC(=O)O",
                "CCOC",
                "CC(C)O",
            )
            mols = [Chem.MolFromSmiles(s) for s in smis] + [None]
            # Compare against read-only upstream RDKitROCSScorer under color_ff="default"
            # (upstream fdef still passes explicit-H conformers into BaseFeatures.fdef).
            cfg_def = replace(cfg, color_ff="default")
            native = RDKitROCSScorer(
                conformer_generator=conformers.ETKDGConformerGenerator(cfg_def),
                references=str(path),
                score_type="TanimotoCombo",
                color_ff=cfg_def.color_ff,
                n_jobs=1,
                show_progress=False,
            )
            ours = self._scorer(cfg_def, path)
            ours_par = self._scorer(replace(cfg_def, n_jobs=2), path)
            ours_fdef = self._scorer(cfg, path)
            ours_fdef_par = self._scorer(replace(cfg, n_jobs=2), path)
            try:
                expected = native.getScores(mols)
                got_ser = ours.getScores(mols)
                got_par = ours_par.getScores(mols)
                np.testing.assert_allclose(got_par, got_ser, atol=0)
                # Under RDKit >=2026.09, AlignShapes(normalize=False) explores all 4 SO(3) flips
                # and in-memory float64 conformers avoid V2000 4-decimal truncation vs upstream RDKitROCSScorer.
                self.assertTrue(np.all(got_ser >= expected - 1e-4))
                np.testing.assert_allclose(got_ser, expected, atol=1e-3)
                self.assertEqual(ours.getKey(), native.getKey())
                # Fixed H-suppressed fdef keeps bit-exact serial == parallel parity.
                np.testing.assert_allclose(
                    ours_fdef_par.getScores(mols), ours_fdef.getScores(mols), atol=0
                )
            finally:
                ours_par.close()
                ours_fdef_par.close()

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

    def test_persistent_pool_reuses_workers_and_matches_serial_bit_for_bit(self):
        batch_a = [
            "CCO",
            "CCN",
            "CC(O)CC",
            "c1ccccc1O",
            "CC(=O)Nc1ccccc1",
            "CCOC(=O)C",
            "CN1CCCC1",
            "CC(C)Cc1ccccc1",
            "CCCCO",
            "not_a_smiles",
        ]
        batch_b = [
            "CC(O)CC(N)C",
            "C1CC2CCC1C2",
            "CCC(=O)O",
            "c1ccncc1",
            "COc1ccccc1",
            "CCN(CC)CC",
            "CC(C)O",
            "CC(=O)OC",
            "Cc1ccccc1O",
            "CCCCl",
        ]
        with tempfile.TemporaryDirectory() as directory:
            cfg, path = self._bank(directory)
            cfg_ser = replace(cfg, max_conformers=3, max_isomers=2, n_jobs=1)
            cfg_par = replace(cfg_ser, n_jobs=4)

            serial_scorer = self._scorer(cfg_ser, path)
            ser_a = serial_scorer.getScores(batch_a)
            ser_comp_a = dict(serial_scorer.components)
            ser_b = serial_scorer.getScores(batch_b)
            ser_comp_b = dict(serial_scorer.components)

            real_ctx = rocs.pool_context()
            counts = {"rocs": 0, "parallel": 0}

            class _SpyContext:
                def __init__(self, key):
                    self._key = key

                def Pool(self, *args, **kwargs):
                    counts[self._key] += 1
                    return real_ctx.Pool(*args, **kwargs)

            par_scorer = self._scorer(cfg_par, path)
            try:
                with (
                    patch.object(rocs, "pool_context", return_value=_SpyContext("rocs")),
                    patch.object(parallel, "pool_context", return_value=_SpyContext("parallel")),
                ):
                    par_a = par_scorer.getScores(batch_a)
                    par_comp_a = dict(par_scorer.components)
                    par_b = par_scorer.getScores(batch_b)
                    par_comp_b = dict(par_scorer.components)
            finally:
                par_scorer.close()

        self.assertEqual(counts["rocs"], 1)
        self.assertEqual(counts["parallel"], 0)
        np.testing.assert_allclose(par_a, ser_a, atol=0)
        np.testing.assert_allclose(par_b, ser_b, atol=0)
        self.assertEqual(par_comp_a, ser_comp_a)
        self.assertEqual(par_comp_b, ser_comp_b)

    def test_rigid_body_rotation_and_translation_invariance_for_query_and_reference(self):
        # Verify deterministic principal-axis sign disambiguation keeps ROCS strictly invariant
        # under arbitrary proper SO(3) rotations + translations of BOTH query and reference.
        smiles_pair = (
            "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",  # Imatinib (flexible)
            EGCG,
        )
        mols = []
        for idx, smi in enumerate(smiles_pair):
            m = Chem.AddHs(Chem.MolFromSmiles(smi))
            params = AllChem.ETKDGv3()
            params.randomSeed = 101 + idx
            params.numThreads = 1
            AllChem.EmbedMolecule(m, params)
            mols.append(m)

        rng = np.random.default_rng(42)
        for q_mol, r_mol in ((mols[0], mols[0]), (mols[0], mols[1]), (mols[1], mols[0])):
            base = rocs.pair_scores(q_mol, r_mol, opt_param=0.5, color_ff="fdef")
            for _ in range(4):
                def _rand_tf() -> np.ndarray:
                    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                    if np.linalg.det(q_mat) < 0:
                        q_mat[:, 0] *= -1
                    tf = np.eye(4)
                    tf[:3, :3] = q_mat
                    tf[:3, 3] = rng.uniform(-30.0, 30.0, size=3)
                    return tf

                q_rot = Chem.Mol(q_mol)
                r_rot = Chem.Mol(r_mol)
                rdMolTransforms.TransformConformer(q_rot.GetConformer(), _rand_tf())
                rdMolTransforms.TransformConformer(r_rot.GetConformer(), _rand_tf())
                got = rocs.pair_scores(q_rot, r_rot, opt_param=0.5, color_ff="fdef")
                np.testing.assert_allclose(got, base, atol=1e-6)

    def test_decoupled_tversky_and_weights_bound_to_unit_interval_and_match_serial(self):
        with tempfile.TemporaryDirectory() as directory:
            # Polyhydroxylated catechol reference vs smaller phenol/benzene queries so ref color > query color.
            cfg_base = replace(
                small(),
                reference_smiles="Oc1cc(O)c(O)cc1O",
                reference_attempts=3,
                reference_conformers=2,
                max_conformers=3,
                n_jobs=1,
            )
            path = Path(directory) / "ref.sdf"
            conformers.build_reference(cfg_base, path)
            batch = [
                "Oc1ccccc1",
                "c1ccccc1",
                "COc1ccccc1",
                "CC(=O)Nc1ccccc1",
                "Oc1ccc(O)cc1",
                "CN1CCCC1",
                "CCO",
                "CCN",
                "CC(O)CC",
                "not_a_smiles",
            ]

            cfg_mod = replace(
                cfg_base,
                alignment_shape_weight=0.3,
                rocs_shape_weight=0.6,
                rocs_color_weight=1.4,
                rocs_shape_alpha=1.0,
                rocs_shape_beta=1.0,
                rocs_color_alpha=0.5,
                rocs_color_beta=1.0,
            )
            refs = parallel.read_sdf(path)
            ser_scorers = objectives.build_scorers(cfg_mod, refs)
            ser_rocs = ser_scorers[0]
            ser_raw = ser_rocs.getScores(batch).ravel()
            ser_diag = ser_rocs.component_frame(batch)
            ser_mod = np.asarray(ser_rocs.getModifier()(ser_raw), dtype=float)

            self.assertEqual(
                set(ser_diag.keys()),
                {
                    "ShapeTanimoto",
                    "ColorTanimoto",
                    "ShapeTversky",
                    "ColorTversky",
                    "TanimotoCombo_1to1",
                },
            )
            # Strict [0, 2] raw / [0, 1] modified bounds for any parameter combination.
            self.assertTrue(np.all((ser_raw >= 0.0) & (ser_raw <= 2.0)))
            self.assertTrue(np.all((ser_mod >= 0.0) & (ser_mod <= 1.0)))
            # Symmetric shape Tversky == native ShapeTanimoto; TanimotoCombo_1to1 == Shape + Color.
            np.testing.assert_allclose(ser_diag["ShapeTversky"], ser_diag["ShapeTanimoto"], atol=1e-12)
            np.testing.assert_allclose(
                ser_diag["TanimotoCombo_1to1"],
                np.asarray(ser_diag["ShapeTanimoto"]) + np.asarray(ser_diag["ColorTanimoto"]),
                atol=1e-12,
            )
            # Reconstructed weighted combo matches raw score identically.
            expected_raw = [
                rocs.combo_score(s, c, shape_weight=0.6, color_weight=1.4)
                for s, c in zip(ser_diag["ShapeTversky"], ser_diag["ColorTversky"])
            ]
            np.testing.assert_allclose(ser_raw, expected_raw, atol=1e-9)
            # Relaxing C_alpha to 0.5 strictly raises ColorTversky above ColorTanimoto on smaller-color phenol.
            self.assertGreater(ser_diag["ColorTversky"][0], ser_diag["ColorTanimoto"][0])

            # Parallel persistent pool matches serial bit-for-bit on decoupled Tversky.
            par_scorers = objectives.build_scorers(replace(cfg_mod, n_jobs=2), refs)
            par_rocs = par_scorers[0]
            try:
                par_raw = par_rocs.getScores(batch).ravel()
                par_diag = par_rocs.component_frame(batch)
            finally:
                par_rocs.close()
            np.testing.assert_allclose(par_raw, ser_raw, atol=0)
            for key in ser_diag:
                np.testing.assert_allclose(par_diag[key], ser_diag[key], atol=0)

    def test_fused_etkdg_scoring_matches_sdf_and_native_bit_for_bit_without_disk_sdf(self):
        from drugex.training.scorers.rocs_rdkit import RDKitROCSScorer

        batch = [
            "CC(O)CC(N)C",
            "CC(F)C(Cl)Br",
            "C1CCCCC1",
            "c1ccccc1O",
            "CC(=O)Nc1ccccc1",
            "CN1CCCC1",
            "CCO",
            "CCN",
            "CC(C)O",
            "not_a_smiles",
        ]
        with tempfile.TemporaryDirectory() as directory:
            cfg, path = self._bank(directory)
            for equalize in (False, True):
                cfg_ser = replace(
                    cfg,
                    max_conformers=4,
                    max_isomers=4,
                    equalize_stereo_confs=equalize,
                    n_jobs=1,
                )
                cfg_par = replace(cfg_ser, n_jobs=2)
                sdf_scorer = self._scorer(cfg_ser, path)
                fused_ser = self._scorer(cfg_ser, path)
                fused_par = self._scorer(cfg_par, path)
                try:
                    sdf_scores, sdf_tan, _, sdf_stereo = sdf_scorer._score_chunk_sdf(
                        batch, active_pool=None
                    )
                    with (
                        patch.object(
                            fused_ser.conformer_generator,
                            "genConformers",
                            side_effect=AssertionError("fused path must not write disk SDF"),
                        ),
                        patch.object(
                            fused_par.conformer_generator,
                            "genConformers",
                            side_effect=AssertionError("fused path must not write disk SDF"),
                        ),
                    ):
                        ser_scores = fused_ser.getScores(batch)
                        ser_comp = fused_ser.component_frame(batch)
                        ser_stereo = fused_ser.stereo_frame(batch)["BestStereoSMILES"]
                        par_scores = fused_par.getScores(batch)
                        par_comp = fused_par.component_frame(batch)
                        par_stereo = fused_par.stereo_frame(batch)["BestStereoSMILES"]

                    # Serial and parallel fused float64 paths match bit-for-bit; V2000 SDF rounds to 4 decimals.
                    np.testing.assert_allclose(par_scores, ser_scores, atol=0)
                    np.testing.assert_allclose(ser_scores, sdf_scores, atol=1e-4)
                    np.testing.assert_allclose(par_scores, sdf_scores, atol=1e-4)
                    for idx in range(len(batch)):
                        exp_tan = sdf_tan.get(idx, rocs.NO_OVERLAY)
                        self.assertEqual(par_comp["ShapeTanimoto"][idx], ser_comp["ShapeTanimoto"][idx])
                        self.assertEqual(par_comp["ColorTanimoto"][idx], ser_comp["ColorTanimoto"][idx])
                        self.assertAlmostEqual(ser_comp["ShapeTanimoto"][idx], exp_tan[0], delta=1e-4)
                        self.assertAlmostEqual(ser_comp["ColorTanimoto"][idx], exp_tan[1], delta=1e-4)
                        self.assertEqual(par_stereo[idx], ser_stereo[idx])
                        self.assertEqual(ser_stereo[idx], sdf_stereo.get(idx, ""))

                    if not equalize:
                        cfg_def = replace(cfg_ser, color_ff="default")
                        native = RDKitROCSScorer(
                            conformer_generator=conformers.ETKDGConformerGenerator(cfg_def),
                            references=str(path),
                            score_type="TanimotoCombo",
                            color_ff="default",
                            n_jobs=1,
                            show_progress=False,
                        )
                        ours_def = self._scorer(cfg_def, path)
                        expected = native.getScores(batch)
                        got_def = ours_def.getScores(batch)
                        self.assertTrue(np.all(got_def >= expected - 1e-4))
                        np.testing.assert_allclose(got_def, expected, atol=1e-3)
                        np.testing.assert_allclose(par_scores, ser_scores, atol=0)
                finally:
                    fused_par.close()

            # Fused empty-embedding fail-fast guard for >= 10 embeddable molecules.
            guard_scorer = self._scorer(replace(cfg, n_jobs=1), path)
            with (
                patch.object(rocs, "_embed_one_isomer_mols", side_effect=lambda t: (t[0], t[1], [])),
                self.assertLogs("_david.code.rl.scorers.rocs", level="ERROR") as err_logs,
                self.assertRaises(RuntimeError),
            ):
                guard_scorer.getScores([f"C{'C' * i}O" for i in range(10)])
            self.assertTrue(any("embeddable molecule" in msg for msg in err_logs.output))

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
            self.assertLogs("_david.code.rl.infra.parallel", level="ERROR") as dead_logs,
        ):
            self.assertIn("broken", parallel.check_pool(timeout=1.0))
        self.assertTrue(any("Too many open files" in msg for msg in dead_logs.output))

        wedged = _WedgedPool()
        started = time.perf_counter()
        with (
            patch.object(parallel, "_POOL_BROKEN", False),
            patch.object(parallel, "pool_context", return_value=wedged),
            self.assertLogs("_david.code.rl.infra.parallel", level="ERROR") as wedged_logs,
        ):
            result = parallel.check_pool(timeout=0.2)
            self.assertIn("broken", result)
            self.assertTrue(wedged.terminated)
            self.assertLess(time.perf_counter() - started, 10.0)
            self.assertEqual(parallel.map_tasks(parallel._identity, list(range(40)), 2), list(range(40)))
        self.assertTrue(any("TimeoutError" in msg for msg in wedged_logs.output))

    def test_multi_core_run_refuses_to_start_without_workers(self):
        with patch.object(parallel, "_POOL_BROKEN", True):
            self.assertIsNone(parallel.serial_run_refusal(small(n_jobs=1)))
            refusal = parallel.serial_run_refusal(small(n_jobs=16))
            self.assertIsNotNone(refusal)
            self.assertIn("DRUGEX_MP_CONTEXT=fork", refusal)
        with patch.object(parallel, "_POOL_BROKEN", False):
            self.assertIsNone(parallel.serial_run_refusal(small(n_jobs=16)))


class ArmCompleteness(unittest.TestCase):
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
                self.assertLogs("_david.rl", level="ERROR") as arm_logs,
            ):
                status = runner._pipeline(cfg, run_dir, {"thresholds": [0.5, 0.5]}, manifest, time.monotonic())
            self.assertTrue(any("incomplete stop arm" in msg for msg in arm_logs.output))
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
        for metric in ("min", "mean", "mutual"):
            prtd_cfg = replace(base, scheme="PRTD", prtd_distance_metric=metric)
            self.assertEqual(prior_cache.prior_cache_key(base), prior_cache.prior_cache_key(prtd_cfg))
            self.assertEqual(
                objectives.reward_scheme("PRTD", prtd_distance_metric=metric).distance_metric,
                metric,
            )
        with self.assertRaises(ValueError):
            objectives.reward_scheme("PRTD", prtd_distance_metric="bogus")
        self.assertEqual(prior_cache.PRIOR_CACHE_SCHEMA_VERSION, 5)
        base_key = prior_cache.prior_cache_key(base)
        self.assertIsNotNone(base_key)
        self.assertTrue(str(base_key).startswith("conforge_"))
        # Legacy pre-CONFORGE config.json omitting conformer_engine must restore cleanly as ETKDGv3.
        legacy_cfg = Config.from_dict({"reference_selection": "butina_rmsd_pred"})
        self.assertEqual(legacy_cfg.conformer_engine, "ETKDGv3")
        self.assertEqual(legacy_cfg.resolved_reference_selection(), "butina_rmsd_pred")
        for mutated in (
            replace(base, color_ff="fdef"),
            replace(base, max_conformers=4),
            replace(base, reference_rmsd=0.8),
            replace(base, alignment_shape_weight=0.2),
            replace(base, rocs_color_weight=1.2, rocs_shape_weight=0.8),
            replace(base, rocs_color_alpha=0.5),
            replace(base, rocs_shape_alpha=0.8),
        ):
            self.assertNotEqual(
                prior_cache.prior_cache_key(base), prior_cache.prior_cache_key(mutated)
            )
        # Default all-1.0 ROCS fields must not alter legacy prior cache axes/key.
        self.assertTrue(base.uses_default_rocs_combo())
        self.assertNotIn("rocs_color_alpha", prior_cache.prior_cache_axes(base) or {})
        with patch.object(Config, "pretrained", return_value=(Path("missing.pkg"), Path("missing.vocab"))):
            self.assertIsNone(prior_cache.prior_cache_axes(base))
            self.assertIsNone(prior_cache.prior_cache_key(base))

    def test_default_thresholds_use_prior_p90_reference_sa_and_config_qed(self):
        cfg = Config()
        self.assertEqual(cfg.n_final, 10000)
        self.assertEqual(cfg.threshold_percentile, 90.0)
        self.assertEqual(cfg.qed_threshold, 0.5)
        self.assertAlmostEqual(cfg.qed_reward_one, 0.80, places=12)
        self.assertEqual(cfg.threshold_from_reference, ("SA",))
        with tempfile.TemporaryDirectory() as directory:
            ref_path = Path(directory) / "ref.sdf"
            conformers.build_reference(
                replace(cfg, reference_smiles="CCO", reference_attempts=3, reference_conformers=1),
                ref_path,
            )
            refs = parallel.read_sdf(ref_path)
            scorers = objectives.build_scorers(cfg, refs)
            keys = objectives.scorer_keys(scorers)
            rocs_vals = np.linspace(0.1, 1.0, 10)
            scores = pd.DataFrame(
                {
                    "Valid": [1] * 10,
                    keys[0]: rocs_vals,
                    keys[1]: [0.8] * 10,
                    keys[2]: [0.7] * 10,
                }
            )
            cuts = objectives.thresholds_from_scores(cfg, scorers, scores, keys)
            self.assertAlmostEqual(cuts[0], float(np.percentile(rocs_vals, 90.0)), places=12)
            self.assertAlmostEqual(cuts[1], 0.6301024548027128, places=4)
            self.assertAlmostEqual(cuts[2], 0.5 / cfg.qed_reward_one, places=12)

    def test_roundtrip_projection_masks_invalid_sa_and_matches_live_scores(self):
        smiles = ["CCO", "c1ccccc1O", "not_a_smiles", "", "CCO.Cl"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            ref_sdf = root / "ref.sdf"
            cfg_no_qed = small(include_qed=False, n_prior=len(smiles))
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
            with self.assertLogs("_david.code.rl.infra.prior_cache", level="WARNING") as cache_logs:
                self.assertIsNone(
                    prior_cache.load_prior_bundle(
                        cfg_qed, list(reversed(smiles)), cache_root=cache_dir
                    )
                )
            self.assertTrue(any("diverged" in msg for msg in cache_logs.output))

            # Decoupled Tversky + C:S weighted prior bundle roundtrips identically to live scoring.
            cfg_tvr = small(
                include_qed=True,
                n_prior=len(smiles),
                alignment_shape_weight=0.4,
                rocs_shape_weight=0.8,
                rocs_color_weight=1.2,
                rocs_color_alpha=0.5,
                rocs_color_beta=1.0,
            )
            scorers_tvr = objectives.build_scorers(cfg_tvr, refs)
            live_t_tvr, live_s_tvr = objectives.calibrate_thresholds(cfg_tvr, scorers_tvr, smiles)
            env_tvr = objectives.build_environment(
                scorers_tvr, live_t_tvr, objectives.reward_scheme("PRCD")
            )
            diag_tvr = parallel.components(env_tvr, smiles)
            bundle_tvr = prior_cache.save_prior_bundle(
                cfg_tvr, ref_sdf, smiles, live_s_tvr, diag_tvr, origin="test_tvr", cache_root=cache_dir
            )
            self.assertIsNotNone(bundle_tvr)
            loaded_tvr = prior_cache.load_prior_bundle(cfg_tvr, smiles, cache_root=cache_dir)
            self.assertIsNotNone(loaded_tvr)
            self.assertNotEqual(loaded_tvr.key, bundle.key)
            proj_tvr = prior_cache.project_prior_scores(loaded_tvr.scores, cfg_tvr, scorers_tvr)
            proj_diag_tvr = prior_cache.project_prior_diagnostics(loaded_tvr.scores)
            self.assertIn("ColorTversky", proj_diag_tvr)
            self.assertIn("TanimotoCombo_1to1", proj_diag_tvr)
            for col in ("Valid", *objectives.scorer_keys(scorers_tvr)):
                np.testing.assert_allclose(
                    proj_tvr[col].to_numpy(), live_s_tvr[col].to_numpy(), atol=1e-6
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
            with (
                self.assertLogs("_david.code.rl.infra.parallel", level="ERROR") as map_logs,
                self.assertRaises(RuntimeError),
            ):
                parallel.map_tasks(parallel._identity, list(range(40)), 4)
            self.assertTrue(any("worker died" in msg for msg in map_logs.output))

            gen = conformers.ETKDGConformerGenerator(cfg)
            with (
                tempfile.TemporaryDirectory() as tmp,
                self.assertLogs("_david.code.rl.infra.parallel", level="ERROR") as emb_logs,
                self.assertRaises(RuntimeError),
            ):
                parallel.parallel_embed(
                    ["CCO"] * 10,
                    tmp,
                    n_jobs=4,
                    native_kwargs=gen._native_kwargs(),
                    serial=lambda: str(Path(tmp) / "serial.sdf"),
                )
            self.assertTrue(any("worker died" in msg for msg in emb_logs.output))

        ref = Chem.MolFromSmiles("CCO")
        AllChem.EmbedMolecule(ref)
        with tempfile.TemporaryDirectory() as tmp:
            ref_sdf = Path(tmp) / "ref.sdf"
            parallel.write_sdf(ref_sdf, [ref])
            scorer = rocs.ComboROCSScorer(
                conformer_generator=conformers.ETKDGConformerGenerator(cfg),
                references=[str(ref_sdf)],
                n_jobs=4,
            )
            with (
                patch.object(parallel, "_POOL_BROKEN", False),
                patch.object(rocs, "pool_context", return_value=_CrashingContext()),
                patch.object(scorer.conformer_generator, "genConformers", return_value=str(ref_sdf)),
                patch.object(rocs, "_group_conformers_by_mol", return_value={i: [ref] for i in range(10)}),
                self.assertLogs("_david.code.rl.scorers.rocs", level="ERROR") as rocs_logs,
                self.assertRaises(RuntimeError),
            ):
                scorer._score_chunk([f"C{'C' * i}" for i in range(10)])
            self.assertTrue(any("worker died" in msg for msg in rocs_logs.output))

    def test_empty_conformer_output_fails_fast(self):
        cfg = small(n_jobs=1)
        gen = conformers.ETKDGConformerGenerator(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            empty_sdf = Path(tmp) / "conformers.sdf"
            empty_sdf.write_text("")
            with patch.object(conformers, "parallel_embed", return_value=empty_sdf):
                with self.assertLogs("_david.code.rl.scorers.conformers", level="WARNING") as warn_logs:
                    self.assertEqual(gen.genConformers(["CCO"], tmp), str(empty_sdf))
                    self.assertEqual(gen.genConformers(["invalid_smiles"] * 12, tmp), str(empty_sdf))
                self.assertEqual(len(warn_logs.output), 2)
                with (
                    self.assertLogs("_david.code.rl.scorers.conformers", level="ERROR") as err_logs,
                    self.assertRaises(RuntimeError),
                ):
                    gen.genConformers(["CCO"] * 10, tmp)
                self.assertTrue(any("embeddable molecule" in msg for msg in err_logs.output))


class TelemetryAndMonitorTests(unittest.TestCase):
    def test_sparse_butina_matches_rdkit_clusterdata_bit_for_bit(self):
        from rdkit import DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.ML.Cluster import Butina

        from _david.code.rl.infra.butina import butina_clusters

        smis = [
            "CCO",
            "CCCO",
            "CCCCO",
            "c1ccccc1",
            "Cc1ccccc1",
            "CCc1ccccc1",
            "c1ccccc1O",
            "Cc1ccccc1O",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(=O)Nc1ccc(O)cc1",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
            "O=C(O)c1ccccc1O",
            "O=C(O)c1ccc(O)cc1",
        ]
        mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [mgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]
        n = len(fps)
        dists = []
        for i in range(1, n):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend([1.0 - s for s in sims])
        for sim_t in (0.25, 0.40, 0.60):
            expected = Butina.ClusterData(dists, n, 1.0 - sim_t, isDistData=True, reordering=True)
            actual = butina_clusters(fps, sim_threshold=sim_t)
            self.assertEqual(actual, expected)

    def test_pure_agent_monitor_logs_butina_and_preserves_torch_rng(self):
        pool = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "INVALID_SMILES", "CCO.Cl", "CCO"]

        class _StubAgent:
            def __init__(self) -> None:
                self.training = True

            def eval(self) -> None:
                self.training = False

            def train(self, mode: bool = True) -> None:
                self.training = mode

            def sample(self, batch_size: int) -> list[str]:
                idx = torch.randint(0, len(pool), (batch_size,)).tolist()
                return [pool[i] for i in idx]

        agent = _StubAgent()
        torch.manual_seed(12345)
        expected_after = torch.rand(8)

        torch.manual_seed(12345)
        with tempfile.TemporaryDirectory() as tmp:
            mon = runner._MetricsMonitor(
                str(Path(tmp) / "rl"),
                save_smiles=False,
                agent=agent,
                sample_size=24,
                seed=42,
            )
            try:
                mon.savePerformanceInfo({"Epoch": 1, "desired_ratio": 0.25})
            finally:
                mon.close()
            actual_after = torch.rand(8)
            fit = pd.read_csv(Path(tmp) / "rl_fit.tsv", sep="\t")

        torch.testing.assert_close(actual_after, expected_after)
        self.assertTrue(agent.training)
        for col in (
            "agent_valid_1k",
            "agent_unique_1k",
            "agent_butina_clusters_1k",
            "agent_butina_ratio_1k",
            "agent_butina_series_1k",
            "agent_butina_top1_share_1k",
        ):
            self.assertIn(col, fit.columns)
        self.assertGreater(float(fit.loc[0, "agent_valid_1k"]), 0.0)
        self.assertGreater(int(fit.loc[0, "agent_butina_clusters_1k"]), 0)

    def test_train_batch_logger_records_all_raw_draws_and_restores_hooks(self):
        from drugex.training.explorers.sequence_explorer import SequenceExplorer

        vocab_list = ["CCO", "c1ccccc1", "CCO", "CCN"]

        class _Voc:
            def decode(self, seq: torch.Tensor, is_tk: bool = False) -> str:
                _ = is_tk
                return vocab_list[int(seq[0].item()) % len(vocab_list)]

        class _MiniAgent(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))
                self.voc = _Voc()

            def evolve(self, batch_size: int, **_kwargs) -> torch.Tensor:
                return torch.arange(batch_size, dtype=torch.long).unsqueeze(1)

            def likelihood(self, seq: torch.Tensor) -> torch.Tensor:
                return self.w * torch.ones(seq.shape, dtype=torch.float32)

            def sample(self, batch_size: int) -> list[str]:
                return [vocab_list[i % len(vocab_list)] for i in range(batch_size)]

            def evaluate(self, smiles, evaluator=None, no_multifrag_smiles=True):
                return evaluator.getScores(smiles, no_multifrag_smiles=no_multifrag_smiles)

        agent = _MiniAgent()
        env = DrugExEnvironment(
            [Property("SA", modifier=ClippedScore(lower_x=5.0, upper_x=3.0))],
            [0.5],
            ParetoCrowdingDistance(),
        )
        orig_get_rewards = env.getRewards

        cfg = small(
            epochs=2,
            min_epochs=2,
            patience=5,
            n_samples=10,
            batch_size=4,
            monitor_sample_size=6,
            include_qed=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "models").mkdir()
            with patch.object(runner, "SequenceExplorer", SequenceExplorer):
                runner._train_policy(cfg, run_dir, agent, agent, env)

            self.assertTrue((run_dir / "models" / "desired_ratio_at_stop.pkg").is_file())
            self.assertTrue((run_dir / "models" / "best_desired_ratio.pkg").is_file())
            self.assertFalse((run_dir / "rl_timing.tsv").exists())
            train_log = pd.read_csv(run_dir / "rl_train_smiles.tsv", sep="\t")
            fit_log = pd.read_csv(run_dir / "rl_fit.tsv", sep="\t")
            probe_ep1 = pd.read_csv(run_dir / "eval_probes" / "epoch_001.tsv", sep="\t")
            probe_ep2 = pd.read_csv(run_dir / "eval_probes" / "epoch_002.tsv", sep="\t")

        # Every raw training draw (10 per epoch x 2 epochs = 20 rows), including duplicates.
        self.assertEqual(len(train_log), 20)
        self.assertEqual(train_log["Epoch"].tolist(), [1] * 10 + [2] * 10)
        self.assertEqual(int(train_log["DuplicateInBatch"].sum()), 14)
        self.assertIn("Reward", train_log.columns)
        self.assertIn("Canonical", train_log.columns)
        self.assertEqual(list(probe_ep1.columns), ["Epoch", "DrawIdx", "SMILES", "Canonical", "Valid"])
        self.assertEqual(len(probe_ep1), 6)
        self.assertEqual(len(probe_ep2), 6)
        self.assertEqual(probe_ep1["Epoch"].unique().tolist(), [1])
        self.assertEqual(probe_ep2["Epoch"].unique().tolist(), [2])
        self.assertIn("agent_butina_clusters_1k", fit_log.columns)
        self.assertIn("agent_butina_ratio_1k", fit_log.columns)
        # Wrapped methods must be restored cleanly after training exits.
        self.assertEqual(env.getRewards, orig_get_rewards)
        self.assertIsNotNone(butina.BUTINA_SIM_DEFAULT)

    def test_config_typed_rocs_scoring_threshold_rules_and_legacy_from_dict(self):
        cfg_default = Config()
        self.assertEqual(cfg_default.prtd_distance_metric, "")
        self.assertEqual(cfg_default.timeout, 20)
        self.assertEqual(Config.from_dict({"timeout": None}).timeout, 20)
        self.assertEqual(Config.from_dict({"timeout": 60}).timeout, 60)
        self.assertIsInstance(cfg_default.rocs_scoring(), TanimotoCombo)
        tvr_cfg = replace(cfg_default, rocs_color_alpha=0.3, rocs_color_beta=0.7)
        self.assertIsInstance(tvr_cfg.rocs_scoring(), TverskyCombo)
        rules = cfg_default.threshold_rules(["ROCS", "SA", "QED"])
        self.assertEqual(
            rules,
            {
                "ROCS": PriorPercentileThreshold(90.0),
                "SA": ReferenceScoreThreshold(),
                "QED": FixedThreshold(0.5),
            },
        )
        # Legacy config.json sentinels (0.0 / -1.0) normalize cleanly to None on load.
        restored = Config.from_dict(
            {"reference_rmsd": 0.0, "dissim_reward_one": -1.0, "dissim_reward_zero": -1.0}
        )
        self.assertIsNone(restored.reference_rmsd)
        self.assertIsNone(restored.dissim_reward_one)
        self.assertIsNone(restored.dissim_reward_zero)
        # Single canonical DrugEx scheme names only (no duplicate full-class-name aliases).
        self.assertIs(type(objectives.reward_scheme("PRCD")), ParetoCrowdingDistance)
        with self.assertRaises(ValueError):
            objectives.reward_scheme("ParetoCrowdingDistance")


class Phase2DissimilarityAndCache(unittest.TestCase):
    def test_dissim2d_failure_is_worst_value_not_best(self):
        egcg = Config().reference_smiles
        cyclic_hop = "O=C(c1ccc2[nH]cnc2c1)N1CCOCC1"
        for fp_type in (
            "murcko_ecfp4",
            "gen_murcko_ecfp4",
            "murcko_ecfp6",
            "gen_murcko_ecfp6",
            "rdkfp",
            "gen_murcko_mcs",
        ):
            cfg = small(dissim_fp=fp_type)
            r_one, r_zero = cfg.resolved_dissim_bounds()
            scorer = dissimilarity.Dissimilarity2DScorer(
                egcg, fp_type=fp_type, modifier=ClippedScore(lower_x=r_zero, upper_x=r_one)
            )
            if fp_type != "gen_murcko_mcs":
                self.assertIn("SparseIntVect", type(scorer._ref_fp).__name__)
            mols = [
                Chem.MolFromSmiles(egcg),
                Chem.MolFromSmiles("CCCCCC"),
                Chem.MolFromSmiles("C"),
                None,
                Chem.MolFromSmiles(cyclic_hop),
            ]
            raw = scorer.getScores(mols)
            mod = scorer(mols)
            # Self-similarity = 1.0 -> desirability 0.0; None/failure = 1.0 -> desirability 0.0.
            self.assertAlmostEqual(raw[0], 1.0, places=6)
            self.assertAlmostEqual(mod[0], 0.0, places=6)
            self.assertAlmostEqual(raw[3], dissimilarity.DISSIM_FAILURE_VALUE, places=6)
            self.assertAlmostEqual(mod[3], 0.0, places=6)
            # Genuine cyclic scaffold hop -> low similarity <= r_one, desirability 1.0 in all modes.
            self.assertLessEqual(raw[4], r_one)
            self.assertAlmostEqual(mod[4], 1.0, places=6)
            if fp_type != "rdkfp":
                # Acyclic molecules lack a Murcko scaffold -> failure sentinel 1.0, never rewarded!
                self.assertAlmostEqual(raw[1], dissimilarity.DISSIM_FAILURE_VALUE, places=6)
                self.assertAlmostEqual(mod[1], 0.0, places=6)
                self.assertAlmostEqual(raw[2], dissimilarity.DISSIM_FAILURE_VALUE, places=6)
                self.assertAlmostEqual(mod[2], 0.0, places=6)
            else:
                self.assertLessEqual(raw[1], r_one)
                self.assertAlmostEqual(mod[1], 1.0, places=6)
                self.assertAlmostEqual(raw[2], 0.0, places=6)
                self.assertAlmostEqual(mod[2], 1.0, places=6)
            # raw_frame must emit DISSIM_FAILURE_VALUE (1.0) on invalid/missing SMILES, never 0.0.
            diag = scorer.raw_frame([egcg, "not_a_smiles", "CCCCCC"])[f"Sim2D_{fp_type}"]
            self.assertAlmostEqual(diag[0], 1.0, places=6)
            self.assertAlmostEqual(diag[1], dissimilarity.DISSIM_FAILURE_VALUE, places=6)
            if fp_type != "rdkfp":
                self.assertAlmostEqual(diag[2], dissimilarity.DISSIM_FAILURE_VALUE, places=6)

    def test_dissim2d_prior_cache_parity(self):
        base_cfg = small(n_prior=4, include_qed=True)
        prior_smis = [
            "c1ccccc1O",
            "CC(=O)Nc1ccc(O)cc1",
            Config().reference_smiles,
            "not_a_smiles",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_root = root / "cache"
            ref_sdf = root / "ref.sdf"
            refs = conformers.build_reference(base_cfg, ref_sdf)
            base_scorers = objectives.build_scorers(base_cfg, refs)
            _, base_scores = objectives.calibrate_thresholds(base_cfg, base_scorers, prior_smis)
            base_diag = base_scorers[0].component_frame(prior_smis)
            saved = prior_cache.save_prior_bundle(
                base_cfg,
                ref_sdf,
                prior_smis,
                base_scores,
                base_diag,
                origin="test",
                cache_root=cache_root,
            )
            self.assertIsNotNone(saved)

            for fp_type in ("murcko_ecfp4", "rdkfp", "gen_murcko_mcs"):
                cfg = small(n_prior=4, include_qed=True, dissim_fp=fp_type)
                # Key stays identical to the 3-objective baseline so existing caches hit immediately.
                self.assertEqual(prior_cache.prior_cache_key(cfg), prior_cache.prior_cache_key(base_cfg))
                loaded = prior_cache.load_prior_bundle(cfg, prior_smis, cache_root=cache_root)
                self.assertIsNotNone(loaded)
                scorers_cached = objectives.build_scorers(cfg, refs)
                proj = prior_cache.project_prior_scores(loaded.scores, cfg, scorers_cached)
                thr_cached = objectives.thresholds_from_scores(
                    cfg, scorers_cached, proj, objectives.scorer_keys(scorers_cached)
                )

                scorers_live = objectives.build_scorers(cfg, refs)
                thr_live, live = objectives.calibrate_thresholds(cfg, scorers_live, prior_smis)

                self.assertEqual(thr_cached, thr_live)
                self.assertAlmostEqual(thr_live[-1], cfg.dissim_threshold, places=9)
                for col in objectives.scorer_keys(scorers_live):
                    np.testing.assert_allclose(proj[col].to_numpy(), live[col].to_numpy(), atol=1e-12)
                self.assertEqual(
                    scorers_cached[-1].raw_frame(prior_smis),
                    scorers_live[-1].raw_frame(prior_smis),
                )

    def test_dissim2d_gen_murcko_mcs_invariants_and_parallel_parity(self):
        egcg = Config().reference_smiles
        cfg = small(dissim_fp="gen_murcko_mcs")
        r_one, r_zero = cfg.resolved_dissim_bounds()
        modifier = ClippedScore(lower_x=r_zero, upper_x=r_one)

        ser = dissimilarity.Dissimilarity2DScorer(egcg, fp_type="gen_murcko_mcs", modifier=modifier, n_jobs=1)
        probes = [
            "O=C(NC1Cc2ccccc2CC1c1ccccc1)c1ccccc1",  # heteroatom swap -> identical 25/25 generic skeleton
            "c1ccc(C2CCc3ccccc3O2)cc1",  # core-only flavan -> 16/25 = 0.64 -> rejected (< dissim_threshold 0.5)
            "O=C(c1ccc2[nH]cnc2c1)N1CCOCC1",  # genuine cyclic hop -> <= 0.48 -> full 1.0 reward
        ]
        raw = ser.getScores(probes)
        mod = ser(probes)
        self.assertAlmostEqual(raw[0], 1.0, places=6)
        self.assertAlmostEqual(mod[0], 0.0, places=6)
        self.assertAlmostEqual(raw[1], 16.0 / 25.0, places=6)
        self.assertLess(mod[1], cfg.dissim_threshold)
        self.assertLessEqual(raw[2], r_one)
        self.assertAlmostEqual(mod[2], 1.0, places=6)

        # 36 distinct small cyclic generic scaffolds (> map_tasks min_items=32) for serial == parallel parity.
        batch = (
            [f"c1ccc({'C' * k}c2ccccc2)cc1" for k in range(1, 13)]
            + [f"c1ccc({'C' * k}C2CCCC2)cc1" for k in range(1, 13)]
            + [f"c1ccc({'C' * k}C2CC2)cc1" for k in range(1, 13)]
        )
        ser_fresh = dissimilarity.Dissimilarity2DScorer(egcg, fp_type="gen_murcko_mcs", modifier=modifier, n_jobs=1)
        par_fresh = dissimilarity.Dissimilarity2DScorer(egcg, fp_type="gen_murcko_mcs", modifier=modifier, n_jobs=2)
        s_scores = ser_fresh.getScores(batch)
        p_scores = par_fresh.getScores(batch)
        np.testing.assert_allclose(s_scores, p_scores, atol=0.0)
        # Second call hits cross-epoch scaffold cache identically.
        np.testing.assert_allclose(par_fresh.getScores(batch), p_scores, atol=0.0)

    def test_rocs_cross_epoch_cache_bit_exact_and_skips_timeout(self):
        cfg = small(n_jobs=1, max_conformers=2, max_isomers=1)
        ref = Chem.MolFromSmiles("c1ccccc1")
        AllChem.EmbedMolecule(ref, randomSeed=42)
        with tempfile.TemporaryDirectory() as tmp:
            ref_sdf = Path(tmp) / "ref.sdf"
            parallel.write_sdf(ref_sdf, [ref])
            scorer = rocs.ComboROCSScorer(
                conformer_generator=conformers.ETKDGConformerGenerator(cfg),
                references=[str(ref_sdf)],
                n_jobs=1,
            )
            mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("c1ccccc1O")]
            first = scorer.getScores(mols)
            first_tan = dict(scorer.components)
            self.assertEqual(scorer.cache_hits, 0)
            self.assertEqual(scorer.cache_misses, 2)

            with patch.object(scorer, "_score_chunk", side_effect=AssertionError("should hit cache")):
                second = scorer.getScores(mols)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(scorer.components, first_tan)
            self.assertEqual(scorer.cache_hits, 2)

            # A timed-out molecule must NOT enter the cross-epoch cache.
            def _fake_timeout_chunk(piece):
                scorer._last_chunk_timeouts = {0}
                return np.zeros((len(piece), 1)), {0: (0.0, 0.0)}, {0: (0.0, 0.0)}

            with patch.object(scorer, "_score_chunk", side_effect=_fake_timeout_chunk):
                scorer.getScores([Chem.MolFromSmiles("CCC")])
            self.assertNotIn("CCC", scorer._score_cache)

    def test_write_arm_logs_raw_and_scaled_objectives_with_best_stereo(self):
        smiles = ["CCO", "c1ccccc1C(=O)Nc1ccccc1", "CC(O)Cc1ccccc1", "not_a_smiles"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_sdf = root / "ref.sdf"
            cfg = small(include_qed=True, qed_threshold=0.50, n_prior=len(smiles))
            refs = conformers.build_reference(cfg, ref_sdf)
            scorers = objectives.build_scorers(cfg, refs)
            cuts, live_scores = objectives.calibrate_thresholds(cfg, scorers, smiles)
            env = objectives.build_environment(scorers, cuts, objectives.reward_scheme(cfg.scheme))
            diag = parallel.components(env, smiles)
            s_diag = parallel.stereo_components(env, smiles)

            arm_path = root / "arm.tsv"
            runner.write_arm(
                arm_path,
                objectives.mark_desired(live_scores, objectives.scorer_keys(scorers), cuts),
                smiles,
                diag,
                stereo_diagnostics=s_diag,
                qed_modified=cfg.qed_reward_one < 1.0,
            )
            written = pd.read_csv(arm_path, sep="\t")
            rocs_key = objectives.scorer_key(scorers[0])
            for col in (rocs_key, "ROCS_raw", "SA", "SA_raw", "QED", "QED_raw", "BestStereoSMILES"):
                self.assertIn(col, written.columns)
            valid = written["Valid"] == 1
            np.testing.assert_allclose(
                written.loc[valid, "ROCS_raw"].to_numpy(dtype=float),
                written.loc[valid, rocs_key].to_numpy(dtype=float) * ROCS_PUBLISHED_MAX,
                atol=1e-6,
            )
            expected_qed_mod = np.clip(
                written.loc[valid, "QED_raw"].to_numpy(dtype=float) / cfg.qed_reward_one, 0.0, 1.0
            )
            np.testing.assert_allclose(
                written.loc[valid, "QED"].to_numpy(dtype=float),
                expected_qed_mod,
                atol=1e-6,
            )
            self.assertTrue((written.loc[valid, "SA_raw"] >= 1.0).all())
            self.assertEqual(float(written.loc[~valid, "ROCS_raw"].iloc[0]), 0.0)
            self.assertEqual(float(written.loc[~valid, "QED_raw"].iloc[0]), 0.0)
            self.assertIn("@", str(written.loc[2, "BestStereoSMILES"]))

    def test_equalize_stereo_confs_parity_best_stereo_and_tversky_key(self):
        self.assertEqual(parallel.isomer_conformer_budgets(20, 1, equalize=True), [20])
        self.assertEqual(parallel.isomer_conformer_budgets(20, 2, equalize=True), [10, 10])
        self.assertEqual(parallel.isomer_conformer_budgets(20, 3, equalize=True), [7, 7, 6])
        self.assertEqual(parallel.isomer_conformer_budgets(20, 4, equalize=True), [5, 5, 5, 5])

        batch = [
            "c1ccccc1C(=O)Nc1ccccc1",  # 0 chiral centers -> 1 isomer (<= 8 confs)
            "CC(O)Cc1ccccc1",  # 1 chiral center -> 2 isomers (4 + 4 <= 8 confs)
            "CC(O)CC(N)c1ccccc1",  # 2 chiral centers -> 4 isomers (2 + 2 + 2 + 2 <= 8 confs)
            "CC(F)c1ccc(C(C)O)cc1",
            "CCOC(=O)C(C)O",
            "CC(C)Cc1ccccc1",
            "c1ccc2ccccc2c1O",
            "CC(=O)Nc1ccc(F)cc1",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ref_sdf = Path(tmp) / "ref.sdf"
            cfg_ser = small(
                reference_smiles="C[C@H](O)c1ccccc1",
                reference_attempts=6,
                reference_conformers=1,
                max_conformers=8,
                max_isomers=4,
                equalize_stereo_confs=True,
                rocs_color_alpha=0.3,
                rocs_color_beta=0.7,
                n_jobs=1,
            )
            refs = conformers.build_reference(cfg_ser, ref_sdf)
            self.assertNotEqual(
                prior_cache.prior_cache_key(cfg_ser),
                prior_cache.prior_cache_key(replace(cfg_ser, equalize_stereo_confs=False)),
            )

            # Verify <= max_conformers total conformers per molecule and serial == parallel bit-exactness.
            gen_ser = conformers.ETKDGConformerGenerator(cfg_ser)
            gen_par = conformers.ETKDGConformerGenerator(replace(cfg_ser, n_jobs=2))
            (Path(tmp) / "s").mkdir(exist_ok=True)
            (Path(tmp) / "p").mkdir(exist_ok=True)
            sdf_ser = Path(gen_ser.genConformers(batch, Path(tmp) / "s"))
            sdf_par = Path(gen_par.genConformers(batch, Path(tmp) / "p"))
            self.assertEqual(sdf_ser.read_text(encoding="utf-8"), sdf_par.read_text(encoding="utf-8"))
            counts_by_mol: dict[int, int] = {}
            for m in parallel.read_sdf(sdf_ser):
                mol_id = int(m.GetProp("_Name").split("+")[0].split("_")[1])
                counts_by_mol[mol_id] = counts_by_mol.get(mol_id, 0) + 1
            for mol_id, n_confs in counts_by_mol.items():
                self.assertLessEqual(n_confs, cfg_ser.max_conformers, f"mol_{mol_id}")

            sc_ser = objectives.build_scorers(cfg_ser, refs)[0]
            sc_par = objectives.build_scorers(replace(cfg_ser, n_jobs=2), refs)[0]
            try:
                self.assertIn("TverskyCombo", sc_ser.getKey()[0])
                raw_ser = sc_ser.getScores(batch)
                raw_par = sc_par.getScores(batch)
                st_ser = sc_ser.stereo_frame(batch)["BestStereoSMILES"]
                st_par = sc_par.stereo_frame(batch)["BestStereoSMILES"]
            finally:
                sc_par.close()
            np.testing.assert_allclose(raw_par, raw_ser, atol=0)
            self.assertEqual(st_par, st_ser)
            self.assertIn("@", st_ser[1])  # 1-chiral-center molecule gets explicit 3D stereochemistry
            self.assertIn("@", st_ser[2])  # 2-chiral-center molecule gets explicit 3D stereochemistry


class TestPreFreezeAuditInvariants(unittest.TestCase):
    """High-signal regressions for SO(3) AlignShapes, no_grad sampling, schemas, and PBS workers."""

    def test_align_shapes_so3_rigid_rotation_invariance(self):
        from rdkit.Chem import rdMolTransforms

        egcg = Chem.AddHs(Chem.MolFromSmiles(EGCG))
        qry = Chem.AddHs(Chem.MolFromSmiles("CC(C)c1ccc(C2CNc3cc(F)c(F)cc3N2)cc1"))
        p = AllChem.ETKDGv3()
        p.randomSeed = 42
        AllChem.EmbedMolecule(egcg, p)
        AllChem.EmbedMolecule(qry, p)

        s_self, c_self, _, _ = rocs.pair_scores(egcg, egcg, opt_param=0.5, color_ff="fdef")
        self.assertAlmostEqual(s_self, 1.0, places=5)
        self.assertAlmostEqual(c_self, 1.0, places=5)

        rng = np.random.default_rng(7)
        combos: list[float] = []
        for _ in range(6):
            u, _, vh = np.linalg.svd(rng.normal(size=(3, 3)))
            rot = u @ vh
            if np.linalg.det(rot) < 0:
                rot[:, 0] *= -1
            mat = np.eye(4, dtype=float)
            mat[:3, :3] = rot
            mat[:3, 3] = rng.uniform(-30.0, 30.0, size=3)
            rotated = Chem.Mol(qry)
            rdMolTransforms.TransformConformer(rotated.GetConformer(0), mat)
            sh, co, _, _ = rocs.pair_scores(rotated, egcg, opt_param=0.5, color_ff="fdef")
            combos.append(sh + co)
        self.assertLess(max(combos) - min(combos), 1e-5)

    def test_sample_runs_under_torch_no_grad(self):
        observed_grad_flags: list[bool] = []

        class _StubModel:
            def sample(self, k: int) -> list[str]:
                observed_grad_flags.append(torch.is_grad_enabled())
                return ["CCO"] * k

        out = runner.sample(_StubModel(), 5, batch=2)  # type: ignore[arg-type]
        self.assertEqual(len(out), 5)
        self.assertTrue(observed_grad_flags)
        self.assertTrue(all(flag is False for flag in observed_grad_flags))

    def test_final_arm_diagnostics_survives_hypervalent_scaffold(self):
        df = pd.DataFrame(
            {
                "SMILES": [
                    "c1ccc(P(c2ccccc2)(c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
                    "Oc1ccccc1",
                ],
                "Valid": [1, 1],
                "Desired": [1, 1],
                "RDKit_Aggregate_4refs_TanimotoCombo_fdef": [0.6, 0.5],
            }
        )
        diag = butina.final_arm_diagnostics(df)
        self.assertEqual(diag["n_unique_valid"], 2)
        self.assertEqual(diag["n_unique_desired"], 2)

    def test_train_batch_logger_locks_stereo_schema_across_empty_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            stub_env = types.SimpleNamespace(getScorerKeys=lambda: ["ROCS", "SA"])
            stub_exp = types.SimpleNamespace(env=stub_env)
            logger_obj = runner._TrainBatchLogger(stub_exp, run_dir)

            scores_1 = pd.DataFrame({"Valid": [1], "Desired": [1], "ROCS": [0.5], "SA": [0.8]})
            logger_obj._epoch = 1
            logger_obj._append_batch(
                ["CC(O)c1ccccc1"],
                scores_1,
                np.array([[0.75]]),
                {"ShapeTanimoto": [0.6]},
                {"BestStereoSMILES": ["C[C@H](O)c1ccccc1"]},
            )
            logger_obj._epoch = 2
            logger_obj._append_batch(
                ["CCO"],
                scores_1,
                np.array([[0.25]]),
                {"ShapeTanimoto": [0.0]},
                {"BestStereoSMILES": [""]},
            )
            loaded = pd.read_csv(run_dir / "rl_train_smiles.tsv", sep="\t", keep_default_na=False)
            self.assertEqual(len(loaded), 2)
            self.assertIn("BestStereoSMILES", loaded.columns)
            self.assertEqual(loaded["BestStereoSMILES"].tolist(), ["C[C@H](O)c1ccccc1", ""])
            np.testing.assert_allclose(loaded["Reward"].astype(float).to_numpy(), [0.75, 0.25])

    def test_prepare_environment_survives_prior_cache_publish_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            cfg = small(n_prior=2, n_jobs=1)
            ref_mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(ref_mol, AllChem.ETKDGv3())
            fake_scores = pd.DataFrame(
                {
                    "Valid": [1.0, 1.0],
                    "RDKit_Supermol_TanimotoCombo_fdef": [0.4, 0.5],
                    "SA": [0.8, 0.9],
                    "QED": [0.5, 0.6],
                }
            )
            with (
                patch.object(runner, "is_prior_cache_enabled", return_value=True),
                patch.object(runner, "load_prior_bundle", return_value=None),
                patch.object(runner, "build_reference", return_value=[ref_mol]),
                patch.object(runner, "calibrate_thresholds", return_value=([0.45, 0.5, 0.5], fake_scores)),
                patch.object(runner, "save_prior_bundle", side_effect=OSError("simulated NFS race")),
            ):
                *_, status = runner._prepare_environment(
                    cfg, run_dir, ["CCO", "CCN"], ParetoCrowdingDistance()
                )
            self.assertEqual(status, "publish_failed")

    def test_build_scorers_resolves_auto_n_jobs_from_pbs_env(self):
        ref_mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(ref_mol, AllChem.ETKDGv3())
        with patch.dict(os.environ, {"PBS_NUM_PPN": "2", "DRUGEX_SCORE_NJOBS": ""}, clear=False):
            sc = objectives.build_scorers(small(n_jobs=-1), [ref_mol])[0]
            self.assertEqual(sc.n_jobs, 2)

    def test_fdef_is_explicit_h_invariant_and_eliminates_spurious_hydrophobes(self):
        p = AllChem.ETKDGv3()
        p.randomSeed = 42

        egcg_h = Chem.AddHs(Chem.MolFromSmiles(EGCG))
        AllChem.EmbedMolecule(egcg_h, p)
        egcg_noh = Chem.RemoveHs(egcg_h)

        # Verify H-suppressed BaseFeatures.fdef counts on EGCG (+H) and cyclohexane (+H).
        egcg_annot = rocs._normalize_color_props_fixed(Chem.Mol(egcg_h), True, False, "fdef")
        lines = [ln for ln in egcg_annot.GetProp("PUBCHEM_PHARMACOPHORE_FEATURES").splitlines()[1:] if ln]
        self.assertEqual(len(lines), 25)
        self.assertEqual(sum(1 for ln in lines if ln.endswith(" hydrophobe")), 3)

        cyc_h = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
        cyc_annot = rocs._normalize_color_props_fixed(Chem.Mol(cyc_h), True, False, "fdef")
        self.assertEqual(cyc_annot.GetProp("PUBCHEM_PHARMACOPHORE_FEATURES"), "0\n")

        # Cross-alignment of +H vs noH EGCG must be exact (1.0, 1.0).
        sh, co, sh_t, co_t = rocs.pair_scores(egcg_h, egcg_noh, opt_param=0.5, color_ff="fdef")
        self.assertAlmostEqual(sh, 1.0, places=5)
        self.assertAlmostEqual(co, 1.0, places=5)
        self.assertAlmostEqual(sh_t, 1.0, places=5)
        self.assertAlmostEqual(co_t, 1.0, places=5)

        # Interleaved explicit H (atom 0 is H) must also map 1-based indices cleanly.
        inter = Chem.MolFromSmiles("[H]c1ccccc1O", sanitize=False)
        Chem.SanitizeMol(inter)
        inter_h = Chem.AddHs(inter)
        AllChem.EmbedMolecule(inter_h, p)
        inter_noh = Chem.RemoveHs(inter_h)
        sh2, co2, _, _ = rocs.pair_scores(inter_h, inter_noh, opt_param=0.5, color_ff="fdef")
        self.assertAlmostEqual(sh2, 1.0, places=5)
        self.assertAlmostEqual(co2, 1.0, places=5)

    def test_opt_in_qed_cap_2d_tversky_and_crover_reload_knobs(self):
        # 1. Opt-in QED flat-top cap clips rewards, projects threshold, and keeps QED_raw intact.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_sdf = root / "ref.sdf"
            cfg_qed = small(qed_reward_one=0.75, qed_threshold=0.5, include_qed=True)
            refs = conformers.build_reference(cfg_qed, ref_sdf)
            scorers = objectives.build_scorers(cfg_qed, refs)
            qed_scorer = scorers[2]
            self.assertIsNotNone(qed_scorer.getModifier())

            smiles = ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2"]
            mols = [Chem.MolFromSmiles(s) for s in smiles]
            raw_qed = Property("QED").getScores(mols)
            mod_qed = qed_scorer(mols)
            np.testing.assert_allclose(mod_qed, np.clip(raw_qed / 0.75, 0.0, 1.0), atol=1e-9)

            keys = objectives.scorer_keys(scorers)
            df = pd.DataFrame(
                {
                    "Valid": [1, 1],
                    keys[0]: [0.8, 0.6],
                    keys[1]: [0.9, 0.8],
                    "QED": mod_qed,
                    "Desired": [1, 1],
                }
            )
            cuts = objectives.thresholds_from_scores(cfg_qed, scorers, df, keys)
            self.assertAlmostEqual(cuts[2], 0.5 / 0.75, places=9)

            arm_path = root / "arm.tsv"
            runner.write_arm(arm_path, df, smiles, qed_modified=True)
            written = pd.read_csv(arm_path, sep="\t")
            np.testing.assert_allclose(written["QED_raw"].to_numpy(), raw_qed, atol=1e-6)
            np.testing.assert_allclose(written["QED"].to_numpy(), mod_qed, atol=1e-6)

            bundle = prior_cache.save_prior_bundle(
                cfg_qed, ref_sdf, smiles, df, {"ShapeTanimoto": [0.5, 0.5], "ColorTanimoto": [0.3, 0.3]},
                origin="test_qed_cap", cache_root=root / "cache",
            )
            self.assertIsNotNone(bundle)
            np.testing.assert_allclose(bundle.scores["QED"].to_numpy(), raw_qed, atol=1e-6)

        # 2. Opt-in asymmetric 2D Tversky differs from symmetric Tanimoto on smaller scaffold.
        egcg = Config().reference_smiles
        small_hop = Chem.MolFromSmiles("Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2")
        for fp_type in ("murcko_ecfp6", "gen_murcko_mcs"):
            s_tan = dissimilarity.Dissimilarity2DScorer(egcg, fp_type=fp_type, alpha=1.0, beta=1.0)
            s_tvr = dissimilarity.Dissimilarity2DScorer(egcg, fp_type=fp_type, alpha=0.2, beta=0.8)
            v_tan = float(s_tan.getScores([small_hop])[0])
            v_tvr = float(s_tvr.getScores([small_hop])[0])
            self.assertGreater(v_tvr, v_tan)
            self.assertAlmostEqual(float(s_tvr.getScores([Chem.MolFromSmiles(egcg)])[0]), 1.0, places=6)

        # 3. Opt-in use_crover + reload_interval wire cleanly into SequenceExplorer.
        cfg_cr = small(use_crover=True, reload_interval=25, epochs=50, min_epochs=10)
        explorer_mock = unittest.mock.Mock()
        explorer_mock.getModel.return_value = {}
        agent = unittest.mock.Mock()
        crover = unittest.mock.Mock()
        env = types.SimpleNamespace(getScorerKeys=lambda: ["ROCS", "SA"])
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "models").mkdir()
            with patch.object(runner, "SequenceExplorer", return_value=explorer_mock) as exp_cls:
                runner._train_policy(cfg_cr, run_dir, agent, agent, env, crover=crover)
            self.assertIs(exp_cls.call_args.kwargs["crover"], crover)
            self.assertEqual(explorer_mock.fit.call_args.kwargs["reload_interval"], 25)

    def test_query_profile_integrity_precedence_and_selection_invariants(self):
        """High-signal invariants: SHA-256 guard, --set > --profile precedence, and K/C selection."""
        _, canon_egcg, _ = query_profiles.canonicalize_query_smiles(EGCG)
        good_hash = query_profiles.smiles_sha256(canon_egcg)

        # 1. Corrupted SMILES hash fails fast
        with self.assertRaises(ValueError):
            query_profiles.QueryProfileRecord(
                slug="egcg", name="EGCG", smiles=canon_egcg, smiles_sha256="0" * 64
            )

        rec_approved = query_profiles.QueryProfileRecord(
            slug="egcg",
            name="EGCG",
            smiles=canon_egcg,
            smiles_sha256=good_hash,
            status="approved",
            reference_conformers=4,
            max_conformers=20,
            max_isomers=4,
            equalize_stereo_confs=False,
        )
        # 2. --set overrides always take precedence over --profile
        cfg_prof = query_profiles.apply_profile_to_config(
            rec_approved, ("max_conformers=10", "reference_conformers=3")
        )
        self.assertEqual(cfg_prof.reference_smiles, canon_egcg)
        self.assertEqual(cfg_prof.reference_conformers, 3)
        self.assertEqual(cfg_prof.max_conformers, 10)

        # 3. preserve_approved keeps human-approved (K, C) when auto_calibrated refreshes evidence
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            query_profiles.save_profile(rec_approved, registry_path=reg_path, preserve_approved=False)
            rec_auto = query_profiles.QueryProfileRecord(
                slug="egcg",
                name="EGCG",
                smiles=canon_egcg,
                smiles_sha256=good_hash,
                status="auto_calibrated",
                reference_conformers=4,
                max_conformers=15,
                evidence={"signal_to_decoy_margin": 1.049},
            )
            query_profiles.save_profile(rec_auto, registry_path=reg_path, preserve_approved=True)
            reloaded = query_profiles.load_profile("egcg", registry_path=reg_path)
            self.assertEqual(reloaded.status, "approved")
            self.assertEqual(reloaded.max_conformers, 20)
            self.assertEqual(reloaded.evidence["auto_recommended_c"], 15)

            # Slug collision with a DIFFERENT molecule must refuse to clobber approved profile
            _, other_smi, _ = query_profiles.canonicalize_query_smiles("CCO")
            rec_collide = query_profiles.QueryProfileRecord(
                slug="egcg",
                name="Collision",
                smiles=other_smi,
                smiles_sha256=query_profiles.smiles_sha256(other_smi),
                status="auto_calibrated",
            )
            with self.assertRaises(ValueError):
                query_profiles.save_profile(rec_collide, registry_path=reg_path, preserve_approved=True)

        # 4. Pure K & C selection math across rigid (K=1,C=5), EGCG (K=4,C=15), flexible (K=6,C=20)
        k_rigid, _ = query_profiles.select_reference_k(
            [{"K_requested": 1, "K_effective": 1, "pool_coverage_pct": 99.2, "holdout_p10_combo": 1.71, "holdout_p90_rmsd": 0.51}],
            rmsd_pred=0.6,
        )
        k_egcg, _ = query_profiles.select_reference_k(
            [
                {"K_requested": 1, "K_effective": 1, "pool_coverage_pct": 30.8, "holdout_p10_combo": 0.683, "holdout_p90_rmsd": 2.00},
                {"K_requested": 3, "K_effective": 3, "pool_coverage_pct": 75.2, "holdout_p10_combo": 0.870, "holdout_p90_rmsd": 1.26},
                {"K_requested": 4, "K_effective": 4, "pool_coverage_pct": 86.0, "holdout_p10_combo": 1.331, "holdout_p90_rmsd": 0.63},
                {"K_requested": 6, "K_effective": 6, "pool_coverage_pct": 96.0, "holdout_p10_combo": 1.436, "holdout_p90_rmsd": 0.56},
            ],
            rmsd_pred=0.6,
        )
        k_flex, _ = query_profiles.select_reference_k(
            [
                {"K_requested": 1, "K_effective": 1, "pool_coverage_pct": 20.8, "holdout_p10_combo": 0.745, "holdout_p90_rmsd": 2.60},
                {"K_requested": 4, "K_effective": 4, "pool_coverage_pct": 50.4, "holdout_p10_combo": 0.876, "holdout_p90_rmsd": 2.04},
                {"K_requested": 6, "K_effective": 6, "pool_coverage_pct": 60.4, "holdout_p10_combo": 0.930, "holdout_p90_rmsd": 2.04},
                {"K_requested": 8, "K_effective": 8, "pool_coverage_pct": 66.4, "holdout_p10_combo": 0.951, "holdout_p90_rmsd": 1.74},
            ],
            rmsd_pred=1.0,
        )
        self.assertEqual((k_rigid, k_egcg, k_flex), (1, 4, 6))

        c_rigid, _ = query_profiles.select_candidate_c(
            [{"C": 1, "signal_to_decoy_margin": 0.68}, {"C": 5, "signal_to_decoy_margin": 0.715}, {"C": 20, "signal_to_decoy_margin": 0.715}]
        )
        c_flex, _ = query_profiles.select_candidate_c(
            [{"C": 5, "signal_to_decoy_margin": 1.03}, {"C": 15, "signal_to_decoy_margin": 1.03}, {"C": 20, "signal_to_decoy_margin": 1.078}, {"C": 30, "signal_to_decoy_margin": 1.064}]
        )
        self.assertEqual((c_rigid, c_flex), (5, 20))

    def test_build_reference_unassigned_stereo_and_cs_canonicalization(self):
        # 1. Unassigned-stereo query (THQX4c) must succeed via stereo enumeration without crashing
        thqx_smi = "Cc1ccc(C2CNc3cc(F)ccc3N2)cc1"
        cfg = replace(
            Config(),
            conformer_engine="ETKDGv3",
            reference_smiles=thqx_smi,
            reference_conformers=2,
            reference_attempts=12,
            max_isomers=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            bank = conformers.build_reference(cfg, Path(tmp) / "ref.sdf")
            self.assertGreaterEqual(len(bank), 1)
            for m in bank:
                st = conformers.stereo_smiles(m)
                self.assertIn("@", st)

        # 2. C_s mirror-plane conformer (x=0 mirror plane, nonzero y & z odd moments) must be
        # strictly SO(3)-invariant under _canonicalize_conformer_deterministic
        mol = Chem.MolFromSmiles("CC(=O)C")
        conf = Chem.Conformer(mol.GetNumAtoms())
        coords = [(0.0, 1.25, -0.4), (0.0, 0.0, 0.2), (0.0, 0.0, 1.42), (0.0, -1.25, -0.4)]
        # Break y symmetry slightly while keeping exact x=0 mirror plane
        coords[0] = (0.0, 1.35, -0.35)
        for idx, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(idx, (x, y, z))
        mol.AddConformer(conf, assignId=True)

        base = Chem.Mol(mol)
        rocs._canonicalize_conformer_deterministic(base, 0)
        base_pos = np.asarray(base.GetConformer(0).GetPositions(), dtype=float)

        rng = np.random.default_rng(12345)
        for _ in range(12):
            a = rng.normal(size=(3, 3))
            q, r = np.linalg.qr(a)
            q *= np.sign(np.diag(r))
            if np.linalg.det(q) < 0:
                q[:, 0] *= -1.0
            rot_m = Chem.Mol(mol)
            xform = np.eye(4, dtype=float)
            xform[:3, :3] = q
            Chem.rdMolTransforms.TransformConformer(rot_m.GetConformer(0), xform)
            rocs._canonicalize_conformer_deterministic(rot_m, 0)
            got_pos = np.asarray(rot_m.GetConformer(0).GetPositions(), dtype=float)
            self.assertLess(float(np.max(np.abs(got_pos - base_pos))), 1e-6)


class TestConforgeAndEtkdgSpInvariants(unittest.TestCase):
    """High-signal parity, determinism, stereo, and cache-isolation tests for CONFORGE & ETKDG_SP."""

    def test_conforge_reference_determinism_stereo_rmsd_and_rigid_cap(self):
        cfg_egcg = replace(
            Config(),
            conformer_engine="CONFORGE",
            reference_conformers=4,
            max_conformers=10,
        )
        self.assertEqual(cfg_egcg.resolved_reference_selection(), "conforge_best_rmsd_pred")
        cutoff = conformers.resolve_reference_rmsd(Chem.MolFromSmiles(cfg_egcg.reference_smiles), None)
        expected_stereo = Chem.MolToSmiles(Chem.MolFromSmiles(cfg_egcg.reference_smiles))

        with tempfile.TemporaryDirectory() as tmp:
            bank_a = conformers.build_reference(cfg_egcg, Path(tmp) / "a.sdf")
            bank_b = conformers.build_reference(cfg_egcg, Path(tmp) / "b.sdf")
            self.assertEqual(len(bank_a), 4)
            self.assertEqual(len(bank_b), 4)
            for ma, mb in zip(bank_a, bank_b, strict=True):
                self.assertEqual(conformers.stereo_smiles(ma), expected_stereo)
                self.assertAlmostEqual(
                    conformers._rmsd(Chem.RemoveHs(ma), Chem.RemoveHs(mb)),
                    0.0,
                    places=5,
                )
            probes = [Chem.RemoveHs(m) for m in bank_a]
            for i in range(len(probes)):
                for j in range(i + 1, len(probes)):
                    self.assertGreaterEqual(
                        conformers._rmsd(probes[i], probes[j]), cutoff - 1e-6
                    )

            # Rigid molecule (caffeine) must auto-shrink to K=1
            cfg_caff = replace(
                Config(),
                conformer_engine="CONFORGE",
                reference_smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                reference_conformers=4,
            )
            caff_bank = conformers.build_reference(cfg_caff, Path(tmp) / "caff.sdf")
            self.assertEqual(len(caff_bank), 1)

            # Unassigned chiral query (THQX4c) must succeed cleanly
            cfg_thqx = replace(
                Config(),
                conformer_engine="CONFORGE",
                reference_smiles="Cc1ccc(C2CNc3cc(F)ccc3N2)cc1",
                reference_conformers=2,
                max_isomers=2,
            )
            thqx_bank = conformers.build_reference(cfg_thqx, Path(tmp) / "thqx.sdf")
            self.assertGreaterEqual(len(thqx_bank), 1)
            for m in thqx_bank:
                self.assertIn("@", conformers.stereo_smiles(m))

    def test_conforge_batch_order_determinism_and_serial_parallel_parity(self):
        """CONFORGE fused scoring must match serial==parallel and be invariant to batch order under FragmentConformerCache."""
        cfg = replace(
            Config(),
            conformer_engine="CONFORGE",
            reference_conformers=2,
            max_conformers=5,
            max_isomers=2,
            n_jobs=1,
        )
        batch_a = [
            cfg.reference_smiles,
            "Cc1ccc(C(=O)Nc2ccccc2)cc1",
            "COc1ccc(CC(=O)O)cc1",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "Cc1ccc(C2CNc3cc(F)ccc3N2)cc1",
            "O=C(Nc1ccccc1)c1ccncc1",
            "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
            "c1ccc2c(c1)ccc1ccccc12",
        ]
        batch_b = list(reversed(batch_a))

        with tempfile.TemporaryDirectory() as tmp:
            refs = conformers.build_reference(cfg, Path(tmp) / "ref.sdf")
            scorer_ser = rocs.ComboROCSScorer(
                conformer_generator=conformers.build_conformer_generator(cfg),
                references=refs,
                score_type="TanimotoCombo",
                color_ff=cfg.color_ff,
                n_jobs=1,
                show_progress=False,
            )
            scorer_par_a = rocs.ComboROCSScorer(
                conformer_generator=conformers.build_conformer_generator(replace(cfg, n_jobs=2)),
                references=refs,
                score_type="TanimotoCombo",
                color_ff=cfg.color_ff,
                n_jobs=2,
                show_progress=False,
            )
            scorer_par_b = rocs.ComboROCSScorer(
                conformer_generator=conformers.build_conformer_generator(replace(cfg, n_jobs=2)),
                references=refs,
                score_type="TanimotoCombo",
                color_ff=cfg.color_ff,
                n_jobs=2,
                show_progress=False,
            )
            try:
                s_ser = scorer_ser.getScores(batch_a)[:, 0]
                s_par_a = scorer_par_a.getScores(batch_a)[:, 0]
                s_par_b_rev = scorer_par_b.getScores(batch_b)[:, 0][::-1]
                # Self-score on EGCG must hit exact 2.000
                self.assertAlmostEqual(float(s_ser[0]), 2.0, places=4)
                # Serial == parallel parity
                np.testing.assert_allclose(s_ser, s_par_a, atol=1e-6)
                # Batch-order invariance under FragmentConformerCache
                np.testing.assert_allclose(s_par_a, s_par_b_rev, atol=1e-6)
                self.assertGreater(scorer_par_a.conforge_stats["isomers_total"], 0)
            finally:
                scorer_ser.close()
                scorer_par_a.close()
                scorer_par_b.close()

    def test_etkdg_sp_reference_and_prior_cache_key_isolation(self):
        cfg_butina = replace(
            Config(), conformer_engine="ETKDGv3", reference_conformers=2, reference_attempts=20
        )
        cfg_sp = replace(
            Config(),
            conformer_engine="ETKDGv3",
            reference_selection="sp_mmff94s_rmsd_pred",
            reference_conformers=2,
            reference_attempts=20,
        )
        cfg_cf = replace(Config(), conformer_engine="CONFORGE", reference_conformers=2)

        with tempfile.TemporaryDirectory() as tmp:
            b1 = conformers.build_reference(cfg_sp, Path(tmp) / "sp1.sdf")
            b2 = conformers.build_reference(cfg_sp, Path(tmp) / "sp2.sdf")
            self.assertEqual(len(b1), len(b2))
            self.assertGreaterEqual(len(b1), 1)
            for m1, m2 in zip(b1, b2, strict=True):
                self.assertAlmostEqual(
                    conformers._rmsd(Chem.RemoveHs(m1), Chem.RemoveHs(m2)),
                    0.0,
                    places=5,
                )

        k_but = prior_cache.prior_cache_key(cfg_butina)
        k_sp = prior_cache.prior_cache_key(cfg_sp)
        k_cf = prior_cache.prior_cache_key(cfg_cf)
        if k_but is not None:
            self.assertTrue(k_but.startswith("etkdg_r"))
            self.assertTrue(k_sp is not None and k_sp.startswith("etkdg_sp_r"))
            self.assertTrue(k_cf is not None and k_cf.startswith("conforge_r"))
            self.assertEqual(len({k_but, k_sp, k_cf}), 3)


if __name__ == "__main__":
    unittest.main()
