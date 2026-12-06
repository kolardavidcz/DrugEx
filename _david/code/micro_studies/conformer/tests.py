"""Tests for the self-similarity study: ``python -m unittest _david.code.micro_studies.conformer.tests``.

Two of these exist to stop specific, previously-made mistakes rather than to raise
coverage: that the study's force field is still the pipeline's force field, and that the
reference and candidate conformers really are independent draws.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.micro_studies.conformer import figures, study
from _david.code.micro_studies.conformer.config import METHODS, StudyConfig
from _david.code.rl.config import Config
from _david.code.rl.conformers import single_point_energy

#: Small, rigid and fully specified: one stereoisomer, embeds in milliseconds.
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"


def small(**changes) -> StudyConfig:
    cheap = {
        "smiles": IBUPROFEN,
        "name": "test",
        "methods": ("ETKDG", "MMFF94s_e78.4"),
        "reference_caps": (1, 2),
        "candidate_counts": (3,),
        "repeats": 2,
        "reference_attempts": 6,
        "max_isomers": 1,
        "n_jobs": 1,
    }
    return replace(StudyConfig(), **{**cheap, **changes})


class ForceFieldMatchesThePipeline(unittest.TestCase):
    """The study exists to choose pipeline settings, so it must measure the pipeline."""

    def test_mmff94s_e784_energy_equals_the_pipelines_own(self):
        cfg = small()
        mol = Chem.AddHs(Chem.MolFromSmiles(IBUPROFEN))
        from rdkit.Chem import AllChem

        params = AllChem.ETKDGv3()
        params.randomSeed = 1234
        AllChem.EmbedMolecule(mol, params=params)

        mine = study._energy(mol, METHODS["MMFF94s_e78.4"], cfg)
        # The pipeline's own call, with the settings the pipeline ships.
        theirs = single_point_energy(mol, Config(dielectric=78.4, dielectric_model=1))
        self.assertTrue(math.isfinite(mine), "the study could not score a drug-like molecule")
        self.assertAlmostEqual(
            mine,
            theirs,
            places=6,
            msg="the study's MMFF94s eps=78.4 has drifted from _david/code/scorers/conformers.py",
        )

    def test_mmff94_and_mmff94s_agree_only_when_there_is_no_nitrogen(self):
        """Why the grid's MMFF94 and MMFF94s rows are identical for EGCG, and not a bug.

        MMFF94s differs from MMFF94 in one respect: it planarises delocalised trigonal
        nitrogen. EGCG is C22H18O11 and has none, so the two are the same force field for
        it. The second half of this test is what makes the first half meaningful -- an
        implementation that ignored ``mmffVariant`` entirely would pass the first.
        """
        cfg = small()
        from rdkit.Chem import AllChem

        params = AllChem.ETKDGv3()
        params.randomSeed = 7

        from _david.code.rl.config import EGCG

        nitrogen_free = Chem.AddHs(Chem.MolFromSmiles(EGCG))
        AllChem.EmbedMolecule(nitrogen_free, params=params)
        self.assertEqual(
            sum(1 for a in nitrogen_free.GetAtoms() if a.GetSymbol() == "N"), 0, "EGCG has no N"
        )
        self.assertEqual(
            study._energy(nitrogen_free, METHODS["MMFF94_e1"], cfg),
            study._energy(nitrogen_free, METHODS["MMFF94s_e1"], cfg),
        )

        amide = Chem.AddHs(Chem.MolFromSmiles("c1ccc(cc1)N(C)C(=O)C"))
        AllChem.EmbedMolecule(amide, params=params)
        self.assertNotEqual(
            study._energy(amide, METHODS["MMFF94_e1"], cfg),
            study._energy(amide, METHODS["MMFF94s_e1"], cfg),
            "the variant is being ignored: MMFF94s must differ on a delocalised amide N",
        )

    def test_an_unparameterisable_molecule_scores_infinity_not_zero(self):
        """0.0 would sort first and seed the bank with a failure -- the original bug."""
        cfg = small()
        mol = Chem.AddHs(Chem.MolFromSmiles("[Xe]"))
        value = study._energy(mol, METHODS["MMFF94s_e78.4"], cfg)
        self.assertEqual(value, math.inf)
        self.assertFalse(value < 0.0)

class IndependentStreams(unittest.TestCase):
    def test_candidate_and_reference_conformers_are_different_draws(self):
        """Adjacent seeds would score an ensemble against conformers it already holds."""
        cfg = small()
        seed = study.SEEDS[0]
        references = study._embed(cfg.smiles, 6, seed, cfg)
        candidates = study._embed(cfg.smiles, 6, seed + study.CANDIDATE_OFFSET, cfg)
        self.assertTrue(references and candidates)
        reference_coords = [m.GetConformer().GetPositions() for m in references]
        for candidate in candidates:
            coords = candidate.GetConformer().GetPositions()
            for other in reference_coords:
                if coords.shape == other.shape:
                    self.assertFalse(
                        np.allclose(coords, other),
                        "a candidate conformer is bit-identical to a reference conformer: "
                        "the two embedding streams are not independent",
                    )

class Parameterisation(unittest.TestCase):
    def test_a_force_field_that_covers_nothing_is_refused_not_relabelled(self):
        """Otherwise the row is the ETKDG control wearing a minimised method's name."""
        # Boron has no MMFF parameters, so MMFF94s covers none of this molecule.
        cfg = small(smiles="B(O)(O)c1ccccc1", methods=("MMFF94s_e78.4",), reference_attempts=4)
        with self.assertRaises(SystemExit) as caught:
            study._one_stream((cfg, "MMFF94s_e78.4", study.SEEDS[0]))
        self.assertIn("cannot parameterise", str(caught.exception))


class Ceiling(unittest.TestCase):
    def test_the_ceiling_tolerance_is_about_pose_not_float_equality(self):
        """ROCS aligns before scoring, so 2.0 means the same pose, not the same numbers.

        A float-exact test reported 2.7% of this study's cells against the 24.7% that are
        actually indistinguishable from a perfect overlay -- a tenfold understatement of
        the caveat the whole study turns on.
        """
        frame = pd.DataFrame({"combo": [2.0, 2.0 - 1e-9, 2.0 - 5e-7, 2.0 - 1e-4, 1.5]})
        self.assertEqual(list(figures.at_ceiling(frame)), [True, True, True, False, False])


class CrossStudyTests(unittest.TestCase):
    def test_non_default_color_ff_matches_pair_components(self):
        from _david.code.micro_studies.conformer import cross_study
        from _david.code.rl.rocs import pair_components

        smi_ref = "c1ccccc1OCC(=O)O"
        smi_cand = "c1ccccc1NC(=O)C"
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            smi_file = tmp / "fdef.smi"
            smi_file.write_text(f"{smi_ref}\n{smi_cand}\n")
            cfg = cross_study.CrossStudyConfig(
                n_molecules=2,
                n_references=1,
                methods=("ETKDG",),
                reference_caps=(1,),
                candidate_counts=(2,),
                reference_attempts=2,
                max_isomers=1,
                color_ff="fdef",
                representative_k=1,
                representative_c=2,
                n_jobs=1,
            )
            molecules_df, _, _, _ = cross_study.run(cfg, tmp / "out", smiles_file=smi_file)
            with np.load(tmp / "out" / "pair_scores.npz") as data:
                ref_idx = int(data["ref_mol_indices"][0])
                other_idx = 1 - ref_idx
                got_combo = float(data["shape"][0, 0, other_idx, 0, 0] + data["colour"][0, 0, other_idx, 0, 0])

            study_cfg = cfg.as_study_config("ETKDG")
            ref_smi = molecules_df.loc[ref_idx, "canonical_smiles"]
            cand_smi = molecules_df.loc[other_idx, "canonical_smiles"]
            bank = study.select_bank(
                cross_study._embed_tagged(ref_smi, cfg.reference_attempts, cfg.reference_seed, cfg),
                1,
                METHODS["ETKDG"],
                study_cfg,
            )
            cands = cross_study._embed_tagged(
                cand_smi, 2, cfg.reference_seed + study.CANDIDATE_OFFSET, cfg
            )
            best_sc = (0.0, 0.0)
            for cm in cands:
                for rm in bank:
                    sc = pair_components(cm, rm, opt_param=0.5, use_colors=True, color_ff="fdef")
                    if sum(sc) > sum(best_sc):
                        best_sc = sc
            self.assertAlmostEqual(got_combo, sum(best_sc), places=5)


class ProtocolAblationTests(unittest.TestCase):
    """Fast invariants for MMFF94s NoEstat, protocol_ablation, and MetaCentrum ablation mode."""

    def test_noestat_zeroes_coulomb_term_on_polar_molecule(self):
        cfg = small()
        from rdkit.Chem import AllChem

        from _david.code.rl.config import EGCG

        mol = Chem.AddHs(Chem.MolFromSmiles(EGCG))
        params = AllChem.ETKDGv3()
        params.randomSeed = 7
        AllChem.EmbedMolecule(mol, params=params)

        e_d78 = study._energy(mol, METHODS["MMFF94s_e78.4"], cfg)
        e_no = study._energy(mol, METHODS["MMFF94s_noestat"], cfg)
        self.assertTrue(math.isfinite(e_d78) and math.isfinite(e_no))
        self.assertNotAlmostEqual(e_d78, e_no, places=3)

    def test_ablation_rocs_matches_pipeline_pair_components(self):
        from _david.code.micro_studies.conformer import protocol_ablation as pa
        from _david.code.rl.rocs import pair_components

        cfg = pa.AblationConfig(arms=("current",), max_conformers=2, max_isomers=1, n_jobs=1)
        ref_mols, _, _, _ = pa.generate_conformers(
            IBUPROFEN, "current", cfg, max_confs=2, seed=42, strict_stereo=False
        )
        cand_mols, _, _, _ = pa.generate_conformers(
            "Cc1ccccc1NC(=O)C", "current", cfg, max_confs=2, seed=101, strict_stereo=False
        )
        banks = {"matched": pa._prepare_ref_shapes(ref_mols, "default")}
        got_scores, _ = pa.score_against_banks(
            cand_mols, banks, opt_param=0.5, color_ff="default"
        )
        got = got_scores["matched"]

        best = (0.0, 0.0)
        for cm in cand_mols:
            for rm in ref_mols:
                sc = pair_components(cm, rm, opt_param=0.5, use_colors=True, color_ff="default")
                if sum(sc) > sum(best):
                    best = sc
        self.assertAlmostEqual(sum(got), sum(best), places=5)


if __name__ == "__main__":
    unittest.main()
