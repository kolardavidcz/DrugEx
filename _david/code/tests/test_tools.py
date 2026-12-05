"""Unit tests for operational & MetaCentrum cluster tooling (``_david.code.tools``)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from _david.code.rl.config import PROJECT_ROOT
from _david.code.tools import score_arms
from _david.code.tools.metacentrum import job as job_module
from _david.code.tools.metacentrum import monitor
from _david.code.tools.metacentrum import submit as submit_module
from _david.code.tools.metacentrum.submit import Job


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


class MetaCentrumJobs(unittest.TestCase):
    """Local validation, release staging, queue parsing, and PBS job runner tests."""

    def test_walltime_and_queue_routing(self):
        self.assertEqual(submit_module.walltime_seconds("24:00:00"), 86400)
        self.assertEqual(submit_module.walltime_seconds("01:02:03"), 3723)
        for bad in ("24", "24:00", "24:60:00", "1d", "-01:00:00"):
            with self.assertRaises(ValueError, msg=bad):
                submit_module.walltime_seconds(bad)

        self.assertEqual(submit_module.routed_queue("02:00:00"), "q_2h")
        self.assertEqual(submit_module.routed_queue("24:00:00"), "q_1d")
        self.assertEqual(submit_module.routed_queue("48:00:00"), "q_2d")
        with self.assertRaises(ValueError):
            submit_module.routed_queue("400:00:00")
        with self.assertRaises(ValueError):
            Job(name="probe", walltime="400:00:00")
        Job(name="probe", walltime="400:00:00", queue="special")

    def test_job_name_memory_and_mode_validation(self):
        Job(name="egcg_gold-2", ncpus=16, mem_gb=32)
        for bad in ("1leading_digit", "has.dot", "has space", "x" * 65, ""):
            with self.assertRaises(ValueError, msg=bad):
                Job(name=bad)
        with self.assertRaises(ValueError):
            Job(name="probe", ncpus=16, mem_gb=31)
        with self.assertRaises(ValueError):
            Job(name="probe", ncpus=32, mem_gb=63)

        job = Job(name="rebuild_1", mode="rebuild", runs=("20261111_0444_w_e05q0",))
        self.assertEqual(job.mode, "rebuild")
        with self.assertRaises(ValueError):
            Job(name="rebuild_1", mode="rebuild")
        with self.assertRaises(ValueError):
            Job(name="rebuild_1", mode="rebuild", runs=("run_a",), args=("--set", "epsilon=0.1"))
        with self.assertRaises(ValueError):
            Job(name="train_1", runs=("run_a",))
        with self.assertRaises(ValueError):
            Job(name="probe", mode="ablation")
        with self.assertRaises(ValueError):
            Job(name="rebuild_1", mode="rebuild", runs=("../escape",))

    def test_slices_and_commands_for_train_and_rebuild(self):
        runs = [f"run_{index}" for index in range(7)]
        self.assertEqual(
            submit_module.slices(runs, 3),
            [("run_0", "run_1", "run_2"), ("run_3", "run_4"), ("run_5", "run_6")],
        )
        self.assertEqual(len(submit_module.slices(runs, 99)), len(runs))

        train_spec = {"name": "probe", "args": ["--set", "epochs=3"], "revision": "abc"}
        train_cmds = job_module.commands_for(
            Path("/storage/.venv/bin/python"),
            Path("/scratch/output"),
            Path("/storage/_david/output"),
            16,
            train_spec,
        )
        self.assertEqual(len(train_cmds), 1)
        self.assertIn("_david.code.rl.run", train_cmds[0])
        self.assertIn("n_jobs=16", train_cmds[0])

        rebuild_spec = {
            "name": "rebuild_1",
            "mode": "rebuild",
            "runs": ["run_a", "run_b"],
            "args": [],
            "mem_gb": 32,
            "revision": "abc",
        }
        rebuild_cmds = job_module.commands_for(
            Path("/storage/.venv/bin/python"),
            Path("/scratch/output"),
            Path("/storage/_david/output"),
            16,
            rebuild_spec,
        )
        self.assertEqual(len(rebuild_cmds), 2)
        self.assertIn("_david.code.tools.score_arms", rebuild_cmds[0])
        self.assertEqual(rebuild_cmds[1][-3], "/storage/_david/output/run_b")
        self.assertEqual(rebuild_cmds[0][-1], "16")
        self.assertEqual(job_module._unit_name(rebuild_spec, rebuild_cmds[0]), "run_a")
        self.assertEqual(job_module._unit_name(train_spec, train_cmds[0]), "probe")

    def test_read_spec_validates_modes_and_runs(self):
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

    def test_ensure_release_implicitly_skips_already_staged_sha(self):
        with (
            patch.object(submit_module, "head_revision", return_value="abc123"),
            patch.object(submit_module, "_release_exists", return_value=True),
            patch.object(submit_module, "remote", return_value="") as mock_remote,
            patch.object(submit_module, "_run") as mock_run,
        ):
            rev = submit_module.ensure_release()
        self.assertEqual(rev, "abc123")
        mock_run.assert_not_called()
        mock_remote.assert_called_once()
        self.assertIn("ln -sfn", mock_remote.call_args.args[0])

    def test_monitor_parsers_eta_and_tail_minutes(self):
        self.assertEqual(monitor.TAIL_MINUTES, 12.0)
        self.assertEqual(monitor.tail_seconds(5000), 12 * 60)
        self.assertEqual(monitor.tail_seconds(1000), 12 * 60 / 5)
        self.assertEqual(monitor.tail_seconds(None), 12 * 60)

        qstat_text = (
            "Job Id: 25615509.pbs-m1.metacentrum.cz\n"
            "    Job_Name = dp_m1e02r1c30q0\n"
            "    Job_Owner = kolardavidcz@tarkil.grid.cesnet.cz\n"
            "    job_state = R\n"
            "    queue = q_2d\n"
            "    exec_host2 = fobos10.meta.zcu.cz:15002/3*16\n"
            "    comment = Not Running: waiting for\n"
            "\t free nodes on cluster\n"
            "    Variable_List = PBS_O_HOST=tarkil.grid.cesnet.cz,\n"
            "\tSCRATCHDIR=/scratch/local.ssd/kolardavidcz/job_25615509.pbs-m1,\n"
            "\tSCRATCH_TYPE=ssd\n"
        )
        jobs = monitor.parse_qstat_full(qstat_text)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].short_id, "25615509")
        self.assertEqual(jobs[0].node, "fobos10.meta.zcu.cz")
        self.assertEqual(jobs[0].comment, "Not Running: waiting for free nodes on cluster")
        self.assertEqual(
            jobs[0].scratch_dir, "/scratch/local.ssd/kolardavidcz/job_25615509.pbs-m1"
        )

        queue_text = (
            "Queue: q_1d\n"
            "    total_jobs = 5454\n"
            "    state_count = Transit:0 Queued:3873\n"
            "\t Running:1581 Held:1\n"
            "    resources_max.walltime = 24:00:00\n"
        )
        depth = {entry.name: entry for entry in monitor.parse_queues(queue_text)}
        self.assertEqual(depth["q_1d"].running, 1581)
        self.assertEqual(depth["q_1d"].queued, 3873)
        self.assertEqual(depth["q_1d"].held, 1)
        self.assertEqual(depth["q_1d"].max_walltime, "24:00:00")

        self.assertEqual(monitor._memory_gb("32gb"), 32)
        self.assertEqual(monitor._memory_gb("32768mb"), 32)
        self.assertEqual(monitor._memory_gb("33554432kb"), 32)
        self.assertEqual(monitor._memory_gb("1tb"), 1024)
        self.assertIsNone(monitor._memory_gb("32unknown"))

        job = monitor.Job(
            job_id="1.pbs",
            short_id="1",
            name="w_e00q1",
            state="R",
            queue="q_1d",
            node="adan5",
            elapsed=3600,
            limit=86400,
        )
        self.assertEqual(monitor._eta_cell(job, {"eta_s": 90000.0}), "!25:00:00")
        self.assertEqual(monitor._eta_cell(job, {"eta_s": 600.0}), "10:00")
        self.assertEqual(monitor._eta_cell(job, {}), "-")
        self.assertEqual(monitor.head_seconds(job, "97000", 100000.0), 600.0)
        self.assertIsNone(monitor.head_seconds(job, "", 100000.0))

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
            rep = monitor.job_report(job, 5)
        self.assertAlmostEqual(rep["sec_per_epoch"], 300.0)
        self.assertAlmostEqual(rep["eta_s"], 60 * 300.0 + 12 * 60.0)

        buf = StringIO()
        with redirect_stdout(buf):
            monitor.print_table([job], [])
        self.assertIn("w_e00q1", buf.getvalue())

    def test_status_streams_local_monitor_with_table_and_queues(self):
        with patch.object(submit_module.subprocess, "run") as run:
            run.return_value.returncode = 0
            with self.assertRaises(SystemExit) as caught:
                submit_module.run_status(job="rebuild_1", watch=0, queues=False, raw=False)
        self.assertEqual(caught.exception.code, 0)
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], "ssh")
        self.assertIn("--table", argv[-1])
        self.assertIn("rebuild_1", argv[-1])
        self.assertIn(b"--table", run.call_args.kwargs["input"])

    def test_score_arms_skips_already_complete_stop_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261114_0100_complete"
            _make_run(run_dir, state="complete", with_stop=True)
            (run_dir / "reference.sdf").write_text("dummy\n")
            manifest = json.loads((run_dir / "manifest.json").read_text())
            manifest["arms"] = {"desired_ratio_at_stop": {"n": 2}}
            (run_dir / "manifest.json").write_text(json.dumps(manifest))
            # Already complete -> rebuild returns {} without touching checkpoints.
            self.assertEqual(score_arms.rebuild(run_dir, n_jobs=1, force=False), {})


class NestedLayoutAndPullTests(unittest.TestCase):
    def test_organized_complete_runs_excludes_organized_complete_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            new_runs = root / "new_runs"
            done_org = root / "QED" / "PRCD" / "20261114_0100_dp_done"
            running_org = root / "QED" / "PRCD" / "20261114_0101_dp_running"
            no_arm_org = root / "QED" / "PRCD" / "20261114_0102_dp_noarm"
            done_new = new_runs / "20261114_0103_dp_in_new"
            _make_run(done_org, state="complete", with_stop=True)
            _make_run(running_org, state="running", with_stop=True)
            _make_run(no_arm_org, state="complete", with_stop=False)
            _make_run(done_new, state="complete", with_stop=True)

            skipped = submit_module._organized_complete_runs(root, new_runs)
            self.assertEqual(skipped, ["20261114_0100_dp_done"])

    def test_pull_implicitly_prunes_empty_dirs_and_respects_studies_and_pull_ignore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out_root = base / "_david" / "output"
            studies_root = base / "_david" / "studies"
            new_runs = out_root / "new_runs"
            done_rl = out_root / "QED" / "PRCD" / "20261114_0100_dp_done"
            _make_run(done_rl, state="complete", with_stop=True)
            study_done = studies_root / "conformer" / "20261204_0212_conforge_ablation_v1"
            study_done.mkdir(parents=True)
            (study_done / "summary.json").write_text("{}")
            (out_root / ".pull_ignore").write_text(
                "# deleted pilots\n20261111_0358_probe_fix\n\n20261112_0139_smoke_ws_opt # inline\n"
            )
            # Pre-seed an empty skeleton inside new_runs to verify local post-pass pruning.
            stale_empty = new_runs / "20261111_0000_ghost" / "models"
            stale_empty.mkdir(parents=True)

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
            # Both --name and bare pull unconditionally pass --prune-empty-dirs.
            self.assertIn("--prune-empty-dirs", captured[0])
            self.assertIn("--prune-empty-dirs", captured[1])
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

            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(job_module.subprocess, "Popen", return_value=_FailingProc()),
            ):
                rc = job_module.main(["--release", str(release)])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
