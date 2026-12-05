"""Unit tests for post-hoc analysis (``_david.code.analysis``) and completed micro-studies."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import types
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem

from _david.code.analysis import (
    _helpers as analysis_helpers,
)
from _david.code.analysis import (
    atlas_v2,
    collapse,
    diversity,
    figures,
    health,
    metrics,
    scorecard,
)
from _david.code.analysis import (
    report as analysis,
)
from _david.code.micro_studies import campaign_history, diversity_audit
from _david.code.micro_studies.basin import study as basin_study
from _david.code.rl import conformers, objectives
from _david.code.rl.config import PROJECT_ROOT, Config, parse_dataclass_overrides
from _david.code.rl.run import write_arm
from _david.code.tools.metacentrum import submit as submit_module
from _david.code.tools.metacentrum.submit import Job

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


class BestModelGalleryAndReport(unittest.TestCase):
    def test_best_arm_shown_arm_and_gallery_drawing(self):
        self.assertEqual(
            figures.best_arm(
                {"prior": _arm([0.9, 0.9], [1, 1]), "gmean": _arm([0.1, 0.1], [0, 0])}, ["ROCS"]
            ),
            "gmean",
        )
        self.assertEqual(
            figures.best_arm(
                {"desired_ratio": _arm([0.9, 0.9], [1, 0]), "gmean": _arm([0.2, 0.2], [1, 1])},
                ["ROCS"],
            ),
            "gmean",
        )
        self.assertEqual(
            figures.best_arm(
                {"desired_ratio": _arm([0.2, 0.2], [1, 1]), "gmean": _arm([0.9, 0.9], [1, 1])},
                ["ROCS"],
            ),
            "gmean",
        )
        self.assertIsNone(figures.best_arm({"prior": _arm([0.9], [1])}, ["ROCS"]))
        invalid = _arm([0.0], [0])
        invalid["Valid"] = 0
        self.assertIsNone(figures.best_arm({"desired_ratio": invalid}, ["ROCS"]))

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
            self.assertIsNotNone(primary)
            self.assertIsNotNone(secondary)
            self.assertGreater(primary.stat().st_size, 0)
            self.assertGreater(secondary.stat().st_size, 0)

    def test_analyse_defaults_to_no_3d_rescoring_and_derives_n_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261115_0000_smoke_report"
            run_dir.mkdir(parents=True)
            cfg = {
                "objectives": ["RDKit_Aggregate_1refs_TanimotoCombo", "SA"],
                "thresholds": [0.35, 0.5],
                "scheme": "PRCD",
                "threshold_percentile": 85.0,
                "threshold_from_reference": ["SA"],
                "n_samples": 1000,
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
            (run_dir / "reference.sdf").write_text("dummy-sdf\n")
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

            with patch.object(
                conformers,
                "RelaxingConformerGenerator",
                side_effect=AssertionError("with_3d=False must never instantiate generator"),
            ):
                report_path = analysis.analyse(run_dir)
            text = report_path.read_text()
            self.assertIn("n_eval = 100", text)
            self.assertIn("1.3", text)
            self.assertFalse(list((run_dir / "figures").glob("08_*.png")))


class CollapseVerdict(unittest.TestCase):
    @staticmethod
    def _stop_arm(unique_ratio, desired=0.9, top10=0.1, valid=0.99):
        return {
            "n": 5000,
            "valid_ratio": valid,
            "unique_ratio": unique_ratio,
            "top1_share": top10 / 10,
            "top10_share": top10,
            "desired_ratio": desired,
            "rocs_median": None,
            "rocs_max": None,
        }

    PRIOR = {
        "n": 5000,
        "valid_ratio": 0.95,
        "unique_ratio": 0.95,
        "top1_share": 0.0,
        "top10_share": 0.003,
        "desired_ratio": 0.13,
        "rocs_median": None,
        "rocs_max": None,
    }
    CHEMISTRY = {"hac_median": 27.0, "mw_median": 365.0, "scaffolds": 100, "scaffold_top": 0.1}

    def _verdict(self, stop, prior=None, n=5000):
        return collapse.verdict(stop, prior or self.PRIOR, self.CHEMISTRY, self.CHEMISTRY, n)

    def test_verdict_labels_and_frontier_stratification(self):
        self.assertEqual(self._verdict(self._stop_arm(0.9, desired=0.8))["label"], "clean")
        self.assertEqual(self._verdict(self._stop_arm(0.9, desired=0.14))["label"], "unlearned")
        self.assertEqual(self._verdict(self._stop_arm(0.25, desired=0.9))["label"], "collapsed")
        self.assertEqual(
            self._verdict(self._stop_arm(0.5, desired=0.9, top10=0.7))["label"], "collapsed"
        )
        self.assertEqual(
            self._verdict(self._stop_arm(0.5, desired=0.9, top10=0.2))["label"], "concentrated"
        )
        self.assertEqual(
            self._verdict(self._stop_arm(0.9, desired=0.8, valid=0.6))["label"], "collapsed"
        )
        self.assertEqual(self._verdict(self._stop_arm(1.0, desired=0.5), n=10)["label"], "pilot")
        short = self._stop_arm(0.2, desired=0.9)
        short["n"] = 2000
        self.assertEqual(self._verdict(short, n=5000)["label"], "incomplete")

        thin = {"hac_median": 18.0, "mw_median": 250.0, "scaffolds": 50, "scaffold_top": 0.1}
        self.assertIn(
            "fragment_drift",
            collapse.verdict(
                self._stop_arm(0.9, desired=0.8), self.PRIOR, thin, self.CHEMISTRY, 5000
            )["flags"],
        )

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
        self.assertAlmostEqual(stats["unique_ratio"], 0.4)
        self.assertAlmostEqual(stats["desired_ratio"], 0.2)
        self.assertAlmostEqual(stats["rocs_median"], 2.4)
        self.assertAlmostEqual(stats["top1_share"], 0.6)

        def run_rec(name, desired, unique, qed=False, verdict="clean", n=5000):
            return {
                "run": name,
                "verdict": verdict,
                "n_expected": n,
                "arms": {"stop": {"n": n, "desired_ratio": desired, "unique_ratio": unique}},
                "axes": {"include_qed": qed},
            }

        self.assertEqual(
            collapse._frontier(
                [
                    run_rec("rocs_top", 0.85, 0.90, qed=False),
                    run_rec("pilot", 1.0, 1.0, qed=False, verdict="pilot", n=10),
                    run_rec("qed_top", 0.72, 0.85, qed=True),
                    run_rec("qed_dom", 0.65, 0.80, qed=True),
                ]
            ),
            ["rocs_top", "qed_top"],
        )

    def test_scan_run_implicitly_computes_missing_diversity_and_prefers_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261112_0300_implicit_div"
            run.mkdir()
            columns = ["SMILES", "Canonical", "Valid", "Desired", "SA_raw"]
            pd.DataFrame(
                {
                    "SMILES": ["CCO", "CCN"],
                    "Canonical": ["CCO", "CCN"],
                    "Valid": [1, 1],
                    "Desired": [0, 0],
                    "SA_raw": [1.0, 1.0],
                }
            ).to_csv(run / "prior.tsv", sep="\t", index=False, columns=columns)
            pd.DataFrame(
                {
                    "SMILES": ["c1ccccc1C", "c1ccncc1C", "C1CCCCC1C", "CCO"],
                    "Canonical": ["c1ccccc1C", "c1ccncc1C", "C1CCCCC1C", "CCO"],
                    "Valid": [1, 1, 1, 1],
                    "Desired": [1, 1, 0, 0],
                    "SA_raw": [1.0] * 4,
                }
            ).to_csv(
                run / "final_desired_ratio_at_stop.tsv", sep="\t", index=False, columns=columns
            )
            (run / "config.json").write_text(json.dumps({"scheme": "PRTD", "n_final": 4}))
            (run / "manifest.json").write_text(
                json.dumps({"state": "complete", "config": {"scheme": "PRCD", "n_final": 4}})
            )

            self.assertFalse((run / "cache_stats" / "diversity.json").exists())
            rec = collapse.scan_run(run, use_cache=True)
            self.assertIsNotNone(rec)
            # config.json takes precedence over manifest.config.
            self.assertEqual(rec["axes"]["scheme"], "PRTD")
            # Missing diversity.json was computed & cached implicitly!
            self.assertTrue((run / "cache_stats" / "diversity.json").is_file())
            self.assertGreater(rec["diversity"]["effective_scaffolds"], 0.0)


class TreeAtlas(unittest.TestCase):
    @staticmethod
    def _scan_run(name, verdict="clean", desired=0.5, unique=0.8, qed=False, gmean_desired=0.0, n=5000):
        return {
            "run": name,
            "repo": "current",
            "legacy": False,
            "state": "complete",
            "verdict": verdict,
            "flags": [],
            "reasons": [],
            "axes": {
                "scheme": "PRCD",
                "epsilon": 0.05,
                "minimize": True,
                "reference_conformers": 4,
                "max_conformers": 10,
                "include_qed": qed,
                "color_ff": "fdef",
                "alignment_shape_weight": 0.5,
            },
            "n_expected": n,
            "hours": 1.0,
            "epochs_run": 70,
            "arms": {
                "stop": {"desired_ratio": desired, "unique_ratio": unique},
                "gmean": {"desired_ratio": gmean_desired},
            },
            "chemistry": {},
            "curve": {},
            "frontier": False,
        }

    def test_medals_factors_dedup_and_implicit_staleness_rescan(self):
        scan = {
            "generated": "now",
            "roots": [],
            "since": "20261110",
            "totals": {},
            "counts": {},
            "runs": [
                self._scan_run("winner", desired=0.8),
                self._scan_run("second", desired=0.7, gmean_desired=0.95),
                self._scan_run("collapsed", verdict="collapsed", desired=0.99),
                self._scan_run("pilot", verdict="pilot", desired=1.0, n=10),
                self._scan_run("third", desired=0.6),
                self._scan_run("fourth", desired=0.55),
            ],
        }
        payload = atlas_v2.tree_payload(scan)
        by_name = {r["run_id"]: r for r in payload["runs"]}
        self.assertEqual(by_name["winner"]["rank"], 1)
        self.assertEqual(by_name["second"]["rank"], 2)
        self.assertEqual(by_name["third"]["rank"], 3)
        self.assertNotIn("rank", by_name["collapsed"])
        self.assertNotIn("rank", by_name["pilot"])
        self.assertNotIn("rank", by_name["fourth"])

        self.assertEqual(
            atlas_v2._factors(
                {
                    "scheme": "WS",
                    "epsilon": 0.05,
                    "minimize": False,
                    "reference_conformers": 1,
                    "max_conformers": 20,
                    "color_ff": "oe_mills_dean",
                    "alignment_shape_weight": 0.3,
                }
            ),
            {
                "reward": "WS",
                "epsilon": "0.05",
                "geometry": "K1 · raw",
                "budget": "C20",
                "color": "oe_mills_dean",
                "shape_color": "w 0.3",
            },
        )

        # Implicit staleness check: newer manifest.json marks scan_path stale.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan_path = root / "collapse_scan.json"
            scan_path.write_text("{}")
            time.sleep(0.02)
            run = root / "20261114_0100_new_run"
            run.mkdir()
            (run / "manifest.json").write_text('{"state": "complete"}')
            self.assertTrue(atlas_v2._scan_is_stale(scan_path, root))
            time.sleep(0.02)
            scan_path.write_text("{}")
            self.assertFalse(atlas_v2._scan_is_stale(scan_path, root))


class DiversityProfile(unittest.TestCase):
    @staticmethod
    def _frame(rows):
        return pd.DataFrame(
            [r for canonical, count, desired in rows for r in [(canonical, desired)] * count],
            columns=["Canonical", "Desired"],
        ).assign(Valid=1)

    def test_diversity_layers_pairwise_cache_and_none_fps(self):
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

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "prior.tsv").write_text(self._frame([("CCO", 1, 0)]).to_csv(sep="\t", index=False))
            profile = diversity.profile_run(run)
            (run / "cache_stats").mkdir()
            profile["sources"] = diversity._sources(run)
            (run / "cache_stats" / "diversity.json").write_text(json.dumps(profile))
            self.assertTrue(diversity.profile_is_fresh(run))
            (run / "prior.tsv").write_text(
                self._frame([("CCO", 1, 0), ("CCCO", 1, 0)]).to_csv(sep="\t", index=False)
            )
            self.assertFalse(diversity.profile_is_fresh(run))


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
            "threshold_percentile": 85.0,
            "objectives": ["RDKit_EGCG", "SA"],
            "thresholds": [0.45, 1.0],
            "rocs_reward_scale": 2.0,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg))
        (run_dir / "manifest.json").write_text(
            json.dumps({"run": run_dir.name, "state": state, "config": cfg})
        )

    def test_pure_local_health_audit_and_tools_remediation_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r1 = root / "20261116_0100_dp_fail"
            r1.mkdir()
            self._base_manifest(r1, state="failed")
            (r1 / "run.log").write_text(
                "2026-11-16 01:00:00 ERROR _david: 16 cores were requested but no worker can start.\n"
            )

            r2 = root / "20261116_0101_dp_nodata"
            (r2 / "models").mkdir(parents=True)
            self._base_manifest(r2, state="running")
            self._arm_table(10).to_csv(r2 / "prior.tsv", sep="\t", index=False)
            (r2 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            (r2 / "run.log").write_text(
                "2026-11-16 01:00:00 INFO _david: training summary: {'epochs_run': 70}\n"
            )

            r3 = root / "20261116_0102_dp_nofigs"
            (r3 / "models").mkdir(parents=True)
            (r3 / "figures").mkdir()
            self._base_manifest(r3, state="complete")
            self._arm_table(10).to_csv(r3 / "prior.tsv", sep="\t", index=False)
            self._arm_table(10).to_csv(r3 / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (r3 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            for slot in ("01_a.png", "02_b.png", "03_c.png"):
                (r3 / "figures" / slot).write_bytes(b"png")

            # Healthy run with the 8 table-only slots (01..07, 09) — Figure 08 is opt-in (--with-3d).
            r4 = root / "20261116_0103_dp_ok"
            (r4 / "models").mkdir(parents=True)
            (r4 / "figures").mkdir()
            self._base_manifest(r4, state="complete")
            self._arm_table(10).to_csv(r4 / "prior.tsv", sep="\t", index=False)
            self._arm_table(10).to_csv(r4 / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (r4 / "models" / "desired_ratio_at_stop.pkg").write_bytes(b"pkg")
            (r4 / "report.md").write_text("# report\n")
            for slot in analysis.EXPECTED_FIGURE_SLOTS:
                (r4 / "figures" / f"{slot}_fig.png").write_bytes(b"png")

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
            self.assertIn("_david.code.tools.metacentrum.submit submit --name dp_fail", by_run[r1.name]["command"])
            self.assertIn("_david.code.tools.metacentrum.submit rebuild --runs", by_run[r2.name]["command"])
            self.assertEqual(by_run[r3.name]["missing_figure_slots"], ["04", "05", "06", "07", "09"])

    def test_report_cache_stats_and_collapse_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20261116_0104_dp_cache"
            run.mkdir()
            self._base_manifest(run, state="complete")
            self._arm_table(10).to_csv(run / "prior.tsv", sep="\t", index=False)
            self._arm_table(10).to_csv(run / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
            (run / "run.log").write_text(
                "2026-11-16 01:00:00 WARNING _david.code.rl.conformers: "
                "relaxation dropped 2/20 conformers (converged=17, unconverged=3); 1 molecules left with none\n"
            )
            with patch.object(
                analysis.figures_module, "render_all", return_value=[run / "figures" / "01_a.png"]
            ):
                analysis.analyse(run)
            stats = json.loads((run / "cache_stats" / "report_stats.json").read_text())
            self.assertEqual(stats["log_diagnostics"]["conformers_dropped"], 2)

            rec1 = collapse.scan_run(run, use_cache=True)
            self.assertIsNotNone(rec1)
            with patch.object(collapse, "_load_current", side_effect=AssertionError("cache miss")):
                rec2 = collapse.scan_run(run, use_cache=True)
            self.assertEqual(rec2["verdict"], rec1["verdict"])


class CampaignHistoryTests(unittest.TestCase):
    def test_campaign_deltas_names_and_replicates_stay_valid(self):
        by_name = {}
        for batch_name, batch in campaign_history.BATCHES.items():
            self.assertNotIn("scheme", batch.axes, batch_name)
            for name, settings in campaign_history.runs(batch):
                self.assertNotIn(name, by_name, f"duplicate job name {name}")
                by_name[name] = settings
                cfg = parse_dataclass_overrides(Config, campaign_history.deltas(settings))
                for key, wanted in settings.items():
                    self.assertEqual(getattr(cfg, key), wanted, f"{name}: {key}")
                objectives.reward_scheme(cfg.scheme)
                Job(name=name, ncpus=16, mem_gb=campaign_history.MEMORY_GB)
                for reserved in submit_module.RESERVED:
                    self.assertNotIn(reserved, settings, name)
        for repeat, original in campaign_history.duplicates():
            self.assertEqual(by_name[repeat], by_name[original])


class BasinStudyTests(unittest.TestCase):
    def test_slice_grid_end_to_end_sample_evaluate_and_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
                    {"Canonical": ["CCO", "CCCCO", "CC(O)C"], "Valid": [1, 1, 1], "Desired": [1, 1, 1]}
                ).to_csv(rdir / "final_desired_ratio_at_stop.tsv", sep="\t", index=False)
                pd.DataFrame({"Canonical": ["CCO", "c1ccccc1"], "Valid": [1, 1]}).to_csv(
                    rdir / "prior.tsv", sep="\t", index=False
                )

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


class RefactorRegressionTests(unittest.TestCase):
    def test_collapse_chemistry_stats_and_kde_out_of_range_no_warning(self):
        import matplotlib.pyplot as plt

        canonicals = pd.Series(["c1ccccc1CC", "c1ccccc1CCC", "c1ccccc1CCCC", "c1ccncc1CC"])
        stats = collapse.chemistry_stats(canonicals)
        self.assertEqual(stats["scaffolds"], 2)
        self.assertAlmostEqual(stats["scaffold_top"], 0.75)

        with tempfile.TemporaryDirectory() as tmp, self.assertNoLogs(collapse.logger, level="WARNING"):
            self.assertEqual(collapse._load_current(Path(tmp)), {})

        fig, ax = plt.subplots()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                figures._plot_kde(ax, np.array([15.0, 15.0]), "#000000", "out", np.linspace(0.0, 5.0, 20))
            self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
        finally:
            plt.close(fig)


class Tier1Scorecard(unittest.TestCase):
    def test_metrics_module_and_scorecard_reexports(self):
        self.assertIs(scorecard.sphere_exclusion_clusters, metrics.sphere_exclusion_clusters)
        self.assertIs(scorecard.sediv_at_k, metrics.sediv_at_k)
        self.assertIs(scorecard.fast_pareto_ranks_3d, metrics.fast_pareto_ranks_3d)
        self.assertIs(scorecard.medchem_flags, metrics.medchem_flags)

        smis = ["c1ccccc1"] * 5 + ["c1ccncc1"] * 3 + ["c1ccc2ccccc2c1", "CCCCCC"]
        stats = metrics.scaffold_entropy_metrics(smis)
        self.assertEqual(stats["scaffolds"], 3)
        self.assertAlmostEqual(stats["acyclic_pct"], 10.0)
        self.assertAlmostEqual(stats["f50"], round(1 / 3, 4))

        analogs = [
            "O=C(Nc1ccccc1)c1ccc(C)cc1",
            "O=C(Nc1ccccc1)c1ccc(F)cc1",
            "O=C(Nc1ccccc1)c1ccc(Cl)cc1",
            "CC(=O)OC1CCC2C3CCC4=CC(=O)CCC4(C)C3CCC12C",
        ]
        mols = [Chem.MolFromSmiles(s) for s in analogs]
        fps = [analysis_helpers.morgan_fp(m) for m in mols]
        self.assertEqual(len(metrics.sphere_exclusion_clusters(fps, sim_threshold=0.40)), 2)
        self.assertGreater(metrics.unfolded_substructure_count(mols), 10)
        self.assertAlmostEqual(metrics.sediv_at_k(fps, k=100, sim_threshold=0.40), 0.5)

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

    def test_diversity_audit_shadowing_and_provenance(self):
        dirty_top = analysis_helpers.morgan_fp(Chem.MolFromSmiles("COc1ccc(C(=O)Nc2ccccc2)cc1O"))
        clean_sib = analysis_helpers.morgan_fp(Chem.MolFromSmiles("COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"))
        clean_other = analysis_helpers.morgan_fp(Chem.MolFromSmiles("O=C(N1CCOCC1)c1cccs1"))
        res = diversity_audit.compute_shadowing_ablation(
            [dirty_top, clean_sib, clean_other], [False, True, True], sim_threshold=0.40
        )
        self.assertEqual(res["net_series_lost"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prov = diversity_audit.write_provenance(PROJECT_ROOT / "_david" / "output", tmp_dir)
            payload = json.loads(prov.read_text(encoding="utf-8"))
            self.assertFalse(payload["human_verified"])
            self.assertIn("_david/code/micro_studies/diversity_audit/audit.py", payload["sha256_scripts"])
            self.assertIn("_david/code/analysis/metrics.py", payload["sha256_scripts"])
            self.assertTrue(payload["git"]["commit_sha"])


if __name__ == "__main__":
    unittest.main()
