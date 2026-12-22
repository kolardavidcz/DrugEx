"""High-signal numerical and scientific invariant tests for NMNAT2 bioactivity evaluation."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from _david.code.analysis.bioactivity_eval import (
    bedroc_score,
    calibrated_survival_funnel,
    cns_mpo,
    compute_medchem_dmpk,
    enrichment_factor,
    esol_log_s,
    evaluate_nmnat2_sar_flags,
    extract_experimental_mmps,
    generate_property_matched_decoys,
    roc_auc_score_exact,
)
from _david.code.analysis.sar_3d import (
    NMNAT2FieldMap,
    NMNAT2Scorer3D,
    _prepare_shape_input,
    align_best_conformer,
    build_or_load_templates,
    embed_etkdg,
    load_curated_records,
)


class TestBioactivityInvariants(unittest.TestCase):
    def test_esol_and_cns_mpo_bounds_and_sanity(self) -> None:
        caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        egcg = Chem.MolFromSmiles(
            "O=C(O[C@@H]1Cc2c(O)cc(O)cc2O[C@@H]1c1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1"
        )
        cur3c = Chem.MolFromSmiles("Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2")
        assert caffeine is not None and egcg is not None and cur3c is not None

        for mol in (caffeine, egcg, cur3c):
            mpo = cns_mpo(mol)
            self.assertGreaterEqual(mpo, 0.0)
            self.assertLessEqual(mpo, 6.0)
            self.assertTrue(math.isfinite(esol_log_s(mol)))

        self.assertGreater(cns_mpo(caffeine), 5.0)
        self.assertLess(cns_mpo(egcg), 3.5)
        self.assertGreater(esol_log_s(caffeine), esol_log_s(cur3c))

    def test_align_best_conformer_quickcopy_single_aligned_pose(self) -> None:
        """Regression guard for Bug 0A: aligned output must have 1 conformer at confId=0 that actually moved."""
        ref_mol = embed_etkdg("CC(C)c1ccc(C2CNc3cc(F)ccc3N2)cc1", n_confs=1, seed=42)
        qry_mol = embed_etkdg("Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2", n_confs=5, seed=7)
        assert ref_mol is not None and qry_mol is not None

        ref_shape = _prepare_shape_input(ref_mol, conf_id=0)
        aligned, combo, shape_s, color_s = align_best_conformer(qry_mol, ref_shape, opt_param=0.5)
        self.assertEqual(aligned.GetNumConformers(), 1)
        self.assertAlmostEqual(combo, shape_s + color_s, places=6)
        self.assertGreater(color_s, 0.0)

        # Verify conf 0 coordinates actually differ from raw unaligned conf 0 (no quickCopy=False bug!)
        raw_coords = np.array(
            [[qry_mol.GetConformer(0).GetAtomPosition(i).x, qry_mol.GetConformer(0).GetAtomPosition(i).y, qry_mol.GetConformer(0).GetAtomPosition(i).z] for i in range(qry_mol.GetNumAtoms())]
        )
        aln_coords = np.array(
            [[aligned.GetConformer(0).GetAtomPosition(i).x, aligned.GetConformer(0).GetAtomPosition(i).y, aligned.GetConformer(0).GetAtomPosition(i).z] for i in range(aligned.GetNumAtoms())]
        )
        raw_diff = float(np.sqrt(np.mean(np.sum((aln_coords - raw_coords) ** 2, axis=1))))
        self.assertGreater(raw_diff, 0.1)
        # Ensure aligned geometry is still valid (finite best RMS against some conformer)
        best_internal = min(rdMolAlign.GetBestRMS(aligned, qry_mol, prbId=0, refId=c.GetId()) for c in qry_mol.GetConformers())
        self.assertLess(best_internal, 1e-3)

    def test_align_best_conformer_preserves_fdef_and_so3_invariance(self) -> None:
        from rdkit.Chem import rdMolTransforms

        ref_mol = embed_etkdg("CC(C)c1ccc(C2CNc3cc(F)ccc3N2)cc1", n_confs=1, seed=42)
        qry_mol = embed_etkdg("Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2", n_confs=1, seed=7)
        assert ref_mol is not None and qry_mol is not None
        ref_shape = _prepare_shape_input(ref_mol, conf_id=0)

        rng = np.random.default_rng(11)
        combos: list[float] = []
        for _ in range(6):
            u, _, vh = np.linalg.svd(rng.normal(size=(3, 3)))
            rot = u @ vh
            if np.linalg.det(rot) < 0:
                rot[:, 0] *= -1
            mat = np.eye(4, dtype=float)
            mat[:3, :3] = rot
            mat[:3, 3] = rng.uniform(-25.0, 25.0, size=3)
            rotated = Chem.Mol(qry_mol)
            rdMolTransforms.TransformConformer(rotated.GetConformer(0), mat)
            aln, combo, _, color_s = align_best_conformer(rotated, ref_shape, opt_param=0.5)
            self.assertGreater(color_s, 0.2)
            self.assertLess(rdMolAlign.GetBestRMS(aln, qry_mol, prbId=0, refId=0), 1e-3)
            combos.append(combo)
        self.assertLess(max(combos) - min(combos), 1e-4)

    def test_scorer3d_shape_plus_color_and_leave_template_out(self) -> None:
        """Regression guard for Bug 0B (color channel preserved) & strict Leave-Template-Out."""
        templates = build_or_load_templates()
        scorer = NMNAT2Scorer3D(templates=templates)
        records = {r["compound_id"]: r for r in load_curated_records()}
        smi_4g = records["CUR_4g"]["canonical_smiles"]

        res_full = scorer.score_smiles(smi_4g, n_confs=5)
        res_lto = scorer.score_smiles(smi_4g, n_confs=5, exclude_template_ids={"CUR_4g"})
        self.assertTrue(res_full["embed_ok"])
        self.assertAlmostEqual(res_full["egcg_combo"], res_full["egcg_shape"] + res_full["egcg_color"], places=3)
        self.assertGreater(res_full["egcg_color"], 0.05)
        self.assertGreater(res_full["egcg_tversky_combo"], res_full["egcg_combo"])
        # Excluding self template must drop self-match from ~2.0 to neighbor similarity
        self.assertGreater(res_full["thq_triad_combo"], 1.75)
        self.assertLess(res_lto["thq_triad_combo"], res_full["thq_triad_combo"])

    def test_qualitative_field_map_exterior_masking(self) -> None:
        specs = [
            ("ACT_1", "1", "T4_50nM", "Fc1cc2c(cc1F)NC(c1ccccc1)CN2"),
            ("ACT_2", "1", "T3_500nM", "Fc1ccc2c(c1)NCC(c1ccc(Cl)cc1)N2"),
            ("INACT_1", "0", "T0_inactive", "Fc1ccc2ncc(-c3ccc(Cl)cc3)nc2c1"),
            ("INACT_2", "0", "T0_inactive", "CC(=O)N1CC(c2ccc(Cl)cc2)Nc2cc(F)ccc21"),
        ]
        recs: list[dict[str, str]] = []
        mols: list[Chem.Mol] = []
        for idx, (cid, act, tier, smi) in enumerate(specs):
            m = embed_etkdg(smi, n_confs=1, seed=10 + idx)
            assert m is not None
            recs.append({"compound_id": cid, "is_active": act, "is_potent_500nM": "1" if act == "1" else "0", "potency_tier": tier})
            mols.append(m)

        fmap = NMNAT2FieldMap(recs, mols, spacing=1.5, margin=2.0)
        maps = fmap.build_maps()
        self.assertTrue(np.all(np.isfinite(maps.elec_diff)))
        self.assertGreater(float(np.max(maps.hydro_fav)), 0.0)
        # Verify exterior masking zeroed out nuclear interior voxels (max |elec| stays bounded)
        self.assertLess(float(np.max(np.abs(fmap.elec))), 1.0)

    def test_curated_107_tsv_repairs_tristate_and_smarts_fixes(self) -> None:
        rows = load_curated_records()
        self.assertEqual(len(rows), 107)
        by_id = {r["compound_id"]: r for r in rows}

        # Fixed C33/C36 swap + added C8 + T_ambig conflicts + tri-state NA on untested 500nM actives
        self.assertEqual(by_id["WO_Ex41"]["tribble_id"], "C33")
        self.assertEqual(by_id["WO_Ex40"]["tribble_id"], "C36")
        self.assertIn("TRB_C8", by_id)
        self.assertEqual(by_id["WO_Ex22"]["active_500nM"], "NA")
        self.assertEqual(by_id["WO_Ex23"]["active_500nM"], "NA")
        self.assertEqual(by_id["WO_Ex74"]["potency_tier"], "T_ambig")
        self.assertEqual(by_id["WO_Ex71"]["potency_tier"], "T_ambig")

        # Hard SAR traps + calibrated PAINS_AB/Glaxo must pass >= 90% of clean potent leads (0 alert FPs!)
        clean_potent_rows = []
        for r in rows:
            if r["potency_tier"] in ("T4_50nM", "T3_500nM"):
                mol = Chem.MolFromSmiles(r["canonical_smiles"])
                assert mol is not None
                mc = compute_medchem_dmpk(mol)
                clean_potent_rows.append(mc)
                self.assertEqual(mc["pains_ab"], 0, msg=f"PAINS_AB FP on {r['compound_id']}")
                self.assertEqual(mc["glaxo"], 0, msg=f"Glaxo FP on {r['compound_id']}")
                self.assertEqual(mc["any_hard_sar_trap"], 0, msg=f"Hard SAR trap FP on {r['compound_id']}")

        funnel = calibrated_survival_funnel(pd.DataFrame(clean_potent_rows))
        stage2_pct = funnel[2]["cum_pct"]
        self.assertGreaterEqual(stage2_pct, 90.0)

        # Specific SMARTS regression guards:
        # 1. Lactam WO_Ex74 must NOT trigger is_oxidizable_thq ([CX4][CX4] fix)
        mol_74 = Chem.MolFromSmiles(by_id["WO_Ex74"]["canonical_smiles"])
        assert mol_74 is not None
        self.assertEqual(evaluate_nmnat2_sar_flags(mol_74)["is_oxidizable_thq"], 0)
        # 2. Saturated chroman-4-one / dihydrocoumarin WO_Ex11 & WO_Ex04 MUST trigger trap_flavone_chromone
        for cid in ("WO_Ex11", "WO_Ex04", "WO_Ex07"):
            mol = Chem.MolFromSmiles(by_id[cid]["canonical_smiles"])
            assert mol is not None
            self.assertEqual(evaluate_nmnat2_sar_flags(mol)["trap_flavone_chromone"], 1, msg=cid)
        # 3. Benzoxazinone lactam WO_Ex48 caught
        mol_48 = Chem.MolFromSmiles(by_id["WO_Ex48"]["canonical_smiles"])
        assert mol_48 is not None
        self.assertEqual(evaluate_nmnat2_sar_flags(mol_48)["trap_benzoxazinone_lactam"], 1)
        # 4. Ester & benzodioxole MBI flags caught
        ester = Chem.MolFromSmiles("CCC(=O)Oc1ccccc1")
        mbi = Chem.MolFromSmiles("c1ccc2c(c1)OCO2")
        assert ester is not None and mbi is not None
        self.assertEqual(evaluate_nmnat2_sar_flags(ester)["liab_ester"], 1)
        self.assertEqual(evaluate_nmnat2_sar_flags(mbi)["liab_methylenedioxyphenyl_mbi"], 1)

    def test_tie_averaged_bedroc_and_ef_are_order_invariant(self) -> None:
        y_pos_first = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        y_neg_first = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        ties = np.ones(10, dtype=np.float64)

        b1 = bedroc_score(y_pos_first, ties, alpha=20.0)
        b2 = bedroc_score(y_neg_first, ties, alpha=20.0)
        self.assertAlmostEqual(b1, b2, places=10)
        # Analytical neutral BEDROC(20) at Ra=0.30 (RIE = 1.0) is ~0.3007 (never 1.0 or 0.0!)
        self.assertAlmostEqual(b1, 0.30074489, places=5)

        ef1 = enrichment_factor(y_pos_first, ties, 0.20)
        ef2 = enrichment_factor(y_neg_first, ties, 0.20)
        self.assertAlmostEqual(ef1, 1.0, places=10)
        self.assertAlmostEqual(ef2, 1.0, places=10)
        self.assertAlmostEqual(roc_auc_score_exact(y_pos_first, ties), 0.5, places=10)

    def test_same_concentration_mmp_recovers_dropped_cliffs(self) -> None:
        cliffs = extract_experimental_mmps(min_fold_delta=0.35, max_cuts=2)
        self.assertGreaterEqual(len(cliffs), 50)
        # Verify loop-clobber fix recovered #1 500nM cliff CUR_4g vs WO_Ex70 (2.00 vs 0.95)
        pairs = {(c["id_strong"], c["id_weak"]): c for c in cliffs}
        self.assertIn(("CUR_4g", "WO_Ex70"), pairs)
        self.assertEqual(pairs[("CUR_4g", "WO_Ex70")]["shared_concentration"], "500nM")
        self.assertAlmostEqual(pairs[("CUR_4g", "WO_Ex70")]["fold_delta"], 1.05, places=2)
        # Every extracted cliff must declare a single shared concentration
        for c in cliffs:
            self.assertIn(c["shared_concentration"], ("500nM", "5uM", "50nM"))

    def test_property_matched_decoy_7d_determinism(self) -> None:
        actives = [
            {"compound_id": "A1", "canonical_smiles": "Fc1cc2c(cc1F)NC(c1ccccc1)CN2"},
        ]
        pool = [
            "Fc1cc2c(cc1F)NC(c1ccccc1)CN2",
            "Cc1ccc(NC(=O)c2ccc(C)cc2)cc1",
            "CC(C)c1ccc(NC(=O)Nc2ccccc2)cc1",
            "COc1ccc(C2=NOC(c3ccccc3)C2)cc1",
            "Cc1ccc(-c2nc3ccccc3[nH]2)cc1",
            "CCc1ccc(NCCc2ccc(F)cc2)cc1",
            "Cc1cc(C)c(NC(=O)c2ccncc2)c(C)c1",
            "COc1ccc(NC(=O)Cc2ccccc2)cc1",
        ]
        d1 = generate_property_matched_decoys(actives, pool, ratio=3, seed=123, max_tc=0.35, cache_path=None)
        d2 = generate_property_matched_decoys(actives, pool, ratio=3, seed=123, max_tc=0.35, cache_path=None)
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1), 3)
        for row in d1:
            self.assertLess(float(row["max_ecfp4_to_actives"]), 0.35)
            self.assertIn("tpsa", row)
            self.assertIn("ring_count", row)


if __name__ == "__main__":
    unittest.main()
