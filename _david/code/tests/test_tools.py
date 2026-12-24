"""Unit tests for operational & MetaCentrum cluster tooling (``_david.code.tools``)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from _david.code.rl.config import PROJECT_ROOT
from _david.code.rl.infra.provenance import iter_run_dirs
from _david.code.tools.metacentrum import job as job_module
from _david.code.tools.metacentrum import monitor as monitor_module
from _david.code.tools.metacentrum import submit as submit_module


def _make_run(path: Path, *, state: str = "complete", with_stop: bool = True) -> None:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "scheme": "PRCD",
        "epsilon": 0.05,
        "minimize": True,
        "reference_conformers": 4,
        "max_conformers": 20,
        "include_qed": True,
        "color_ff": "fdef",
        "alignment_shape_weight": 0.5,
        "rocs_reward_scale": 2.0,
        "n_final": 2,
    }
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "manifest.json").write_text(json.dumps({"state": state, "config": cfg}))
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


class NestedLayoutAndPullTests(unittest.TestCase):

    def test_pull_implicitly_prunes_empty_dirs_and_respects_studies_and_pull_ignore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_root = base / "_david" / "output"
            studies_root = base / "_david" / "studies"
            new_runs = out_root / "new_runs"
            done_rl = out_root / "QED" / "PRCD" / "20261114_0100_dp_done"
            _make_run(done_rl, state="complete", with_stop=True)
            archived_rl = out_root / "archive" / "MMFF94s" / "20261114_0100_dp_arch"
            _make_run(archived_rl, state="complete", with_stop=True)
            study_done = studies_root / "conformer" / "20261204_0212_conforge_ablation_v1"
            study_done.mkdir(parents=True)
            (study_done / "summary.json").write_text("{}")
            (out_root / ".pull_ignore").write_text(
                "# deleted pilots\n20261111_0358_probe_fix\n\n20261112_0139_smoke_ws_opt # inline\n"
            )
            # Pre-seed an empty skeleton inside new_runs to verify local post-pass pruning.
            stale_empty = new_runs / "20261111_0000_ghost" / "models"
            stale_empty.mkdir(parents=True)

            # Default discovery excludes archive/; explicit include_archive=True finds it.
            self.assertEqual([p.name for p in iter_run_dirs(out_root)], ["20261114_0100_dp_done"])
            self.assertEqual(
                [p.name for p in iter_run_dirs(out_root, include_archive=True)],
                ["20261114_0100_dp_arch", "20261114_0100_dp_done"],
            )
            self.assertEqual(job_module.THREAD_ENV["DRUGEX_SCORE_MOL_TIMEOUT"], "600")

            skipped = submit_module._organized_complete_runs(
                out_root, new_runs, studies_root=studies_root
            )
            self.assertEqual(
                skipped,
                [
                    "20261111_0358_probe_fix",
                    "20261112_0139_smoke_ws_opt",
                    "20261114_0100_dp_arch",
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
                patch.object(submit_module.sys.stdout, "isatty", return_value=False),
            ):
                submit_module.pull("conforge_ablation_v1")
                submit_module.pull(None)
            with (
                patch.object(submit_module, "PROJECT_ROOT", base),
                patch.object(submit_module, "remote", return_value="ok"),
                patch.object(submit_module.subprocess, "run", side_effect=_fake_run),
                patch.object(submit_module.sys.stdout, "isatty", return_value=True),
            ):
                submit_module.pull("conforge_ablation_v1")

            self.assertEqual(len(captured), 3)
            # Both --name and bare pull unconditionally pass --prune-empty-dirs.
            self.assertIn("--prune-empty-dirs", captured[0])
            self.assertIn("--prune-empty-dirs", captured[1])
            self.assertIn("--info=stats1", captured[0])
            self.assertIn("--info=stats1", captured[1])
            self.assertIn("--info=progress2", captured[2])
            self.assertIn("--exclude=/20261111_0358_probe_fix/", captured[1])
            self.assertIn("--exclude=/20261204_0212_conforge_ablation_v1/", captured[1])
            # Local empty skeleton was cleaned up implicitly while new_runs itself remains.
            self.assertTrue(new_runs.is_dir())
            self.assertFalse((new_runs / "20261111_0000_ghost").exists())


class SignalHandlingTests(unittest.TestCase):
    def test_job_main_waits_for_child_checkpoint_before_copy_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            storage = root / "storage"
            release = root / "release"
            (release / "_david" / "code" / "rl").mkdir(parents=True)
            (release / "_david" / "code" / "rl" / "run.py").write_text("# stub\n")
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
                "    (out / 'models' / 'interrupted.pkg').write_text('checkpoint')\n"
                "    raise SystemExit(128 + signum)\n"
                "signal.signal(signal.SIGTERM, handler)\n"
                "print('ready', flush=True)\n"
                "while True:\n"
                "    time.sleep(0.05)\n"
            )
            harness = root / "run_job.py"
            harness.write_text(
                "import os, sys\n"
                "from _david.code.tools.metacentrum import job\n"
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
            copied = (
                storage / "_david" / "output" / "20261115_0000_sig_test" / "models" / "interrupted.pkg"
            )
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_text(), "checkpoint")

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
            (release / "_david" / "code" / "rl").mkdir(parents=True)
            (release / "_david" / "code" / "rl" / "run.py").write_text("")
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

            err_buf = io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(job_module.subprocess, "Popen", return_value=_FailingProc()),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(err_buf),
            ):
                rc = job_module.main(["--release", str(release)])
            self.assertEqual(rc, 1)
            self.assertIn("FAILED (1)", err_buf.getvalue())

    def test_job_main_runs_post_analysis_on_success_and_stays_nonfatal_on_post_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = root / "storage"
            scratch = root / "scratch"
            release = root / "release"
            (storage / ".venv" / "bin").mkdir(parents=True)
            python_bin = storage / ".venv" / "bin" / "python"
            python_bin.write_text("#!/bin/sh\nexit 0\n")
            python_bin.chmod(0o755)
            (release / "_david" / "code" / "rl").mkdir(parents=True)
            (release / "_david" / "code" / "rl" / "run.py").write_text("")
            scratch.mkdir()
            spec_path = root / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "name": "post_test",
                        "args": [],
                        "source": str(release),
                        "revision": "deadbeef",
                    }
                )
            )
            env = {
                "PBS_JOBID": "12346.meta",
                "SCRATCHDIR": str(scratch),
                "STORAGE_DIR": str(storage),
                "RUN_SPEC": str(spec_path),
                "NCPUS": "4",
            }
            run_name = "20261214_0000_post_test"
            scratch_run = scratch / "output" / run_name
            seen: list[list[str]] = []

            class _Proc:
                def __init__(self, rc: int) -> None:
                    self._rc = rc

                def poll(self) -> int:
                    return self._rc

                def wait(self) -> int:
                    return self._rc

            def _fake_popen(cmd, **_kwargs):
                seen.append(list(cmd))
                if "_david.code.rl.run" in cmd:
                    _make_run(scratch_run)
                    return _Proc(0)
                if "_david.code.analysis" in cmd:
                    (Path(cmd[-1]) / "report.md").write_text("# ok\n")
                    return _Proc(0)
                if "_david.code.analysis.diversity" in cmd:
                    return _Proc(1)  # simulate non-fatal post-run failure
                return _Proc(0)

            err_buf = io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(job_module.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(job_module, "clean_scratch", lambda _s: None),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(err_buf),
            ):
                rc = job_module.main(["--release", str(release)])

            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), 5)
            self.assertIn("POST-RUN WARNING (1)", err_buf.getvalue())
            self.assertIn("_david.code.rl.run", seen[0])
            self.assertEqual(seen[1][-2:], ["_david.code.analysis", str(scratch_run)])
            self.assertEqual(
                seen[2][-3:], ["_david.code.analysis.diversity", "--run", str(scratch_run)]
            )
            self.assertEqual(
                seen[3][-3:], ["_david.code.analysis.collapse", "--run", str(scratch_run)]
            )
            self.assertEqual(
                seen[4][-3:], ["_david.code.analysis.scorecard", "--run", str(scratch_run)]
            )
            copied = storage / "_david" / "output" / run_name
            self.assertTrue((copied / "prior.tsv").is_file())
            self.assertTrue((copied / "report.md").is_file())

    def test_walltime_seconds_rejects_zero(self):
        with self.assertRaises(ValueError):
            submit_module.walltime_seconds("00:00:00")

    def test_job_main_preserves_completed_training_on_post_analysis_sigterm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch = root / "scratch"
            storage = root / "storage"
            release = root / "release"
            (release / "_david" / "code" / "rl").mkdir(parents=True)
            (release / "_david" / "code" / "rl" / "run.py").write_text("# stub\n")
            (storage / ".venv" / "bin").mkdir(parents=True)
            (storage / ".venv" / "bin" / "python").symlink_to(sys.executable)
            spec = root / "spec.json"
            spec.write_text(
                json.dumps(
                    {
                        "name": "post_sig",
                        "args": [],
                        "source": str(release),
                        "revision": "deadbeef",
                    }
                )
            )
            train_script = root / "train_ok.py"
            train_script.write_text(
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[1])\n"
                "(out / 'models').mkdir(parents=True, exist_ok=True)\n"
                "(out / 'config.json').write_text('{}')\n"
                "(out / 'prior.tsv').write_text('SMILES\\tValid\\nCCO\\t1\\n')\n"
                "(out / 'models' / 'desired_ratio_at_stop.pkg').write_text('trained_weights')\n"
            )
            post_script = root / "post_slow.py"
            post_script.write_text(
                "import time\n"
                "print('post_ready', flush=True)\n"
                "while True:\n"
                "    time.sleep(0.05)\n"
            )
            harness = root / "run_post_sig.py"
            harness.write_text(
                "import sys\n"
                "from _david.code.tools.metacentrum import job\n"
                "job.commands_for = lambda py, out_root, *_a: [[sys.executable, "
                f"{str(train_script)!r}, str(out_root / '20261222_0000_post_sig')]]\n"
                "job.post_analysis_commands = lambda py, out_root, *_a: [[sys.executable, "
                f"{str(post_script)!r}]]\n"
                "job.clean_scratch = lambda s: None\n"
                "raise SystemExit(job.main())\n"
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(PROJECT_ROOT),
                "PBS_JOBID": "2.pbs",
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
                    if line.strip() == "post_ready":
                        break
                proc.terminate()
                code = proc.wait(timeout=15)
            self.assertEqual(code, 0)
            copied = (
                storage / "_david" / "output" / "20261222_0000_post_sig" / "models" / "desired_ratio_at_stop.pkg"
            )
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_text(), "trained_weights")

    def test_copy_results_merges_post_analysis_into_colliding_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch_out = root / "scratch_out"
            storage_out = root / "storage_out"
            run_name = "20261222_1200_collide"
            (storage_out / run_name).mkdir(parents=True)
            (scratch_out / run_name).mkdir(parents=True)
            (scratch_out / run_name / "prior.tsv").write_text("SMILES\nCCO\n")

            copied_map: dict[str, Path] = {}
            first = job_module.copy_results(
                scratch_out, storage_out, existing_destinations=copied_map
            )
            self.assertEqual([p.name for p in first], [f"{run_name}_2"])
            self.assertEqual(copied_map, {run_name: storage_out / f"{run_name}_2"})

            (scratch_out / run_name / "report.md").write_text("# post\n")
            second = job_module.copy_results(
                scratch_out, storage_out, existing_destinations=copied_map
            )
            self.assertEqual([p.name for p in second], [f"{run_name}_2"])
            self.assertFalse((storage_out / f"{run_name}_3").exists())
            self.assertTrue((storage_out / f"{run_name}_2" / "prior.tsv").is_file())
            self.assertTrue((storage_out / f"{run_name}_2" / "report.md").is_file())

    def test_job_rejects_bare_deltas_and_commands_for_normalizes_legacy_args(self):
        with self.assertRaises(ValueError):
            submit_module.Job(name="bad_bare", args=("epochs=10",))
        ok_job = submit_module.Job(name="good_set", args=("--set", "epochs=10"))
        self.assertEqual(ok_job.args, ("--set", "epochs=10"))
        cmd = job_module.commands_for(
            Path("python"),
            Path("/tmp/out"),
            Path("/tmp/storage"),
            8,
            {"name": "legacy_bare", "mode": "train", "args": ["epochs=10", "--set", "epsilon=0.1"]},
        )[0]
        self.assertEqual(
            cmd,
            [
                "python",
                "-u",
                "-m",
                "_david.code.rl.run",
                "--tag",
                "legacy_bare",
                "--set",
                "epochs=10",
                "--set",
                "epsilon=0.1",
                "--set",
                "output_root=/tmp/out",
                "--set",
                "n_jobs=8",
            ],
        )

    def test_monitor_parses_cpu_percent_and_collapses_ssh_unreachable_spam(self):
        qstat_text = "\n".join(
            f"Job Id: {26719320 + i}.pbs-m1.metacentrum.cz\n"
            f"    Job_Name = v2_run_{i}\n"
            f"    Job_Owner = kolardavidcz@tarkil.metacentrum.cz\n"
            f"    job_state = R\n"
            f"    queue = q_2d\n"
            f"    exec_host = tyra{i}/0*32\n"
            f"    resources_used.walltime = 10:00:00\n"
            f"    resources_used.cput = 220:00:00\n"
            f"    resources_used.cpupercent = {2200 + i}\n"
            f"    Resource_List.walltime = 48:00:00\n"
            for i in range(4)
        )
        jobs = monitor_module.parse_qstat_full(qstat_text)
        self.assertEqual(len(jobs), 4)
        self.assertEqual(jobs[0].cpu_pct, 2200)
        self.assertEqual(jobs[0].cput, 220 * 3600)
        reports = [
            {
                "id": j.short_id,
                "name": j.name,
                "probe_error": "Connection closed by 78.128.238.23 port 22",
            }
            for j in jobs
        ]
        rows = monitor_module.table_rows(jobs, reports)
        self.assertIn("CPU%", rows[0])
        self.assertIn("2200%", rows[1])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            monitor_module.print_table(jobs, reports)
        rendered = buf.getvalue()
        self.assertIn("compute-node SSH unreachable on 4 running jobs", rendered)
        self.assertIn("CPU% above is read live from qstat", rendered)
        self.assertNotIn("unreachable v2_run_0", rendered)


if __name__ == "__main__":
    unittest.main()
