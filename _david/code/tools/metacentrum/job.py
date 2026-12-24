"""Worker-node PBS job runner for DrugEx training and stop-arm rebuild jobs.

Stdlib-only by design: executed directly by ``pbs_launcher.sh`` on worker nodes before
importing any scientific stack, so it must never import ``_david`` or third-party packages.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import traceback
from contextlib import suppress
from pathlib import Path
from typing import Any

ENTRY_POINT = Path("_david") / "code" / "rl" / "run.py"
SPEC_KEYS = ("name", "args", "source", "revision")
REQUIRED_ENV = ("PBS_JOBID", "SCRATCHDIR", "STORAGE_DIR", "RUN_SPEC")
MODES = ("train", "rebuild")

THREAD_ENV = {
    "MPLBACKEND": "Agg",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "DRUGEX_MP_CONTEXT": "forkserver",
    "DRUGEX_SCORE_MOL_TIMEOUT": "600",
}
TEMP_ENV_KEYS = ("TMPDIR", "TMP", "TEMP")


class JobError(RuntimeError):
    pass


class _SignalExit(SystemExit):
    pass


def read_spec(path: Path) -> dict[str, Any]:
    """Read and validate a staged PBS ``spec.json`` file."""
    try:
        spec = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise JobError(f"job spec is gone: {path}") from error
    except json.JSONDecodeError as error:
        raise JobError(f"job spec is not valid JSON: {path} ({error})") from error
    missing = [key for key in SPEC_KEYS if key not in spec]
    if missing:
        raise JobError(f"job spec {path} is missing {', '.join(missing)}")
    if not isinstance(spec["args"], list) or not all(isinstance(a, str) for a in spec["args"]):
        raise JobError(f"job spec {path} has a non-list 'args'")
    spec.setdefault("mode", "train")
    if spec["mode"] not in MODES:
        raise JobError(f"job spec {path} has mode {spec['mode']!r}, not one of {MODES}")
    if spec["mode"] == "rebuild":
        runs = spec.get("runs")
        if not isinstance(runs, list) or not runs or not all(isinstance(r, str) for r in runs):
            raise JobError(f"job spec {path} is a rebuild with no run directories")
    return spec


def staged_job(env: dict[str, str], release_arg: Path | None) -> tuple[dict[str, Any], Path]:
    """Verify the PBS environment, storage venv, job spec, and staged release directory."""
    missing = [name for name in REQUIRED_ENV if not env.get(name)]
    if missing:
        raise JobError(
            f"missing PBS environment: {', '.join(missing)}. Submit through "
            "`python -m _david.code.tools.metacentrum.submit submit`."
        )
    python = venv_python(Path(env["STORAGE_DIR"]))
    if not (python.is_file() and os.access(python, os.X_OK)):
        raise JobError(f"missing validated environment: {python}")
    spec = read_spec(Path(env["RUN_SPEC"]))
    declared = Path(spec["source"]).resolve()
    if release_arg and declared != release_arg:
        raise JobError(f"spec points at {declared} but the launcher came from {release_arg}")
    release = release_arg or declared
    if not (release / ENTRY_POINT).is_file():
        raise JobError(f"release is incomplete or gone: {release}")
    return spec, release


def venv_python(storage: Path) -> Path:
    """Path to the validated storage virtualenv interpreter."""
    return storage / ".venv" / "bin" / "python"


def allocated_cpus(env: dict[str, str]) -> int:
    """CPU count allocated to this PBS job (nodefile > ``NCPUS`` > host CPU count)."""
    nodefile = Path(env.get("PBS_NODEFILE", ""))
    if nodefile.is_file():
        lines = [line for line in nodefile.read_text().splitlines() if line.strip()]
        if lines:
            return len(lines)
    with suppress(ValueError, TypeError):
        return max(1, int(env.get("NCPUS", "")))
    return os.cpu_count() or 1


def job_environment(
    env: dict[str, str],
    release_copy: Path,
    temp_root: Path,
    revision: str | None = None,
) -> dict[str, str]:
    """Build the child-process environment with thread pinning, temp dir, and ``PYTHONPATH``."""
    merged = dict(env) | THREAD_ENV
    if revision:
        merged["DRUGEX_SOURCE_REVISION"] = revision
    for key in TEMP_ENV_KEYS:
        merged[key] = str(temp_root)
    existing = merged.get("PYTHONPATH", "")
    merged["PYTHONPATH"] = f"{release_copy}:{existing}" if existing else str(release_copy)
    return merged


def commands_for(
    python: Path, output_root: Path, storage_output: Path, cpus: int, spec: dict[str, Any]
) -> list[list[str]]:
    """One argv per unit of work: a train job has one; a rebuild has one per run."""
    if spec.get("mode") == "rebuild":
        return [
            [
                str(python),
                "-u",
                "-m",
                "_david.code.tools.score_arms",
                str(storage_output / run),
                "--n-jobs",
                str(cpus),
            ]
            for run in spec["runs"]
        ]
    normalized_args: list[str] = []
    raw_args = list(spec["args"])
    idx = 0
    while idx < len(raw_args):
        token = str(raw_args[idx])
        if token == "--set" and idx + 1 < len(raw_args):
            normalized_args.extend(["--set", str(raw_args[idx + 1])])
            idx += 2
        elif not token.startswith("-") and "=" in token:
            normalized_args.extend(["--set", token])
            idx += 1
        else:
            normalized_args.append(token)
            idx += 1
    return [
        [
            str(python),
            "-u",
            "-m",
            "_david.code.rl.run",
            "--tag",
            spec["name"],
            *normalized_args,
            "--set",
            f"output_root={output_root}",
            "--set",
            f"n_jobs={cpus}",
        ]
    ]


def post_analysis_commands(
    python: Path, output_root: Path, storage_output: Path, spec: dict[str, Any]
) -> list[list[str]]:
    """Per-run report/figures, diversity, collapse, and scorecard cache commands for completed jobs."""
    if not spec.get("post_analysis", True):
        return []
    if spec.get("mode") == "rebuild":
        candidates = [storage_output / run for run in spec["runs"]]
    elif output_root.is_dir():
        candidates = sorted(path for path in output_root.iterdir() if path.is_dir())
    else:
        candidates = []

    commands: list[list[str]] = []
    for run_dir in candidates:
        if (run_dir / "config.json").is_file() and (run_dir / "prior.tsv").is_file():
            commands.append([str(python), "-u", "-m", "_david.code.analysis", str(run_dir)])
            commands.append(
                [str(python), "-u", "-m", "_david.code.analysis.diversity", "--run", str(run_dir)]
            )
            commands.append(
                [str(python), "-u", "-m", "_david.code.analysis.collapse", "--run", str(run_dir)]
            )
            if (run_dir / "final_desired_ratio_at_stop.tsv").is_file():
                commands.append(
                    [str(python), "-u", "-m", "_david.code.analysis.scorecard", "--run", str(run_dir)]
                )
    return commands


def free_destination(root: Path, name: str) -> Path:
    candidate, suffix = root / name, 2
    while candidate.exists():
        candidate = root / f"{name}_{suffix}"
        suffix += 1
    return candidate


def copy_results(
    output_root: Path,
    storage_output: Path,
    submission: Path | None = None,
    *,
    existing_destinations: dict[str, Path] | None = None,
) -> list[Path]:
    if not output_root.is_dir():
        return []
    directories = sorted(path for path in output_root.iterdir() if path.is_dir())
    if submission and submission.is_file():
        for run_dir in directories:
            shutil.copy2(submission, run_dir / "submission.json")
    storage_output.mkdir(parents=True, exist_ok=True)
    copied = []
    for run_dir in directories:
        if existing_destinations and run_dir.name in existing_destinations:
            destination = existing_destinations[run_dir.name]
            shutil.copytree(run_dir, destination, symlinks=True, dirs_exist_ok=True)
        else:
            destination = free_destination(storage_output, run_dir.name)
            shutil.copytree(run_dir, destination, symlinks=True)
            if existing_destinations is not None:
                existing_destinations[run_dir.name] = destination
        copied.append(destination)
    return copied


def clean_scratch(scratch: Path) -> None:
    cleaner = shutil.which("clean_scratch")
    if cleaner:
        subprocess.run([cleaner], check=False)
        return
    if scratch.is_dir():
        for child in scratch.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)


def install_signal_handlers() -> None:
    """Convert SIGTERM/SIGINT into ``_SignalExit`` so partial scratch results copy back."""

    def handler(signum: int, _frame: object) -> None:
        raise _SignalExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, handler)


def _unit_name(spec: dict[str, Any], command: list[str]) -> str:
    if spec.get("mode") == "rebuild":
        for index, arg in enumerate(command[:-1]):
            if arg == "_david.code.tools.score_arms":
                return Path(command[index + 1]).name
    return str(spec["name"])


def _banner(
    env: dict[str, str],
    spec: dict[str, Any],
    cpus: int,
    scratch: Path,
    release: Path,
    results: Path,
) -> None:
    rows = [
        ("job", env.get("PBS_JOBID", "?")),
        ("name", spec["name"]),
        ("mode", spec.get("mode", "train")),
        ("node", os.uname().nodename),
        ("queue", env.get("PBS_QUEUE", "unknown")),
        ("cpus", cpus),
        ("memory", f"{spec.get('mem_gb', '?')} GB"),
        ("scratch", scratch),
        ("release", release),
        ("revision", spec["revision"]),
    ]
    if spec.get("mode") == "rebuild":
        rows.append(("runs", f"{len(spec['runs'])}: {' '.join(spec['runs'])}"))
    else:
        rows.append(("deltas", " ".join(spec["args"]) or "(none)"))
        rows.append(("results", results))
    print("================ DrugEx v2 job ================")
    for key, value in rows:
        print(f"{key:<9}: {value}")
    print("===============================================", flush=True)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    release_arg = Path(argv[1]).resolve() if argv[:1] == ["--release"] and len(argv) > 1 else None
    env = dict(os.environ)
    try:
        spec, release = staged_job(env, release_arg)
    except JobError as error:
        print(str(error), file=sys.stderr)
        return 1

    storage, scratch = Path(env["STORAGE_DIR"]), Path(env["SCRATCHDIR"])
    output_root, storage_output = scratch / "output", storage / "_david" / "output"
    release_copy, temp_root = scratch / "DrugEx", scratch / "tmp"
    cpus = allocated_cpus(env)
    _banner(env, spec, cpus, scratch, release, storage_output)

    install_signal_handlers()
    status = 1
    submission = None
    copied_destinations: dict[str, Path] = {}
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        temp_root.mkdir(parents=True, exist_ok=True)
        if release_copy.exists():
            shutil.rmtree(release_copy)
        shutil.copytree(release, release_copy, symlinks=True)
        submission = Path(env["RUN_SPEC"])

        commands = commands_for(venv_python(storage), output_root, storage_output, cpus, spec)
        env_for_job = job_environment(env, release_copy, temp_root, spec.get("revision"))
        status, failed = 0, []
        active: subprocess.Popen | None = None
        try:
            for command in commands:
                active = subprocess.Popen(command, cwd=release_copy, env=env_for_job)
                returncode = active.wait()
                active = None
                code = 128 - returncode if returncode < 0 else returncode
                if code:
                    unit = _unit_name(spec, command)
                    failed.append((unit, code))
                    print(f"FAILED ({code}): {' '.join(command)}", file=sys.stderr)
                status = status or code
        except _SignalExit:
            for signum in (signal.SIGTERM, signal.SIGINT):
                signal.signal(signum, signal.SIG_IGN)
            if active is not None and active.poll() is None:
                with suppress(OSError):
                    active.terminate()
                try:
                    active.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        active.kill()
                    with suppress(OSError):
                        active.wait()
            raise

        if status == 0:
            # Persist completed training outputs BEFORE post-analysis so walltime SIGTERM
            # during figures/diversity can never destroy a finished training run.
            for destination in copy_results(
                output_root,
                storage_output,
                submission,
                existing_destinations=copied_destinations,
            ):
                print(f"results copied to {destination}", flush=True)
            post_cmds = post_analysis_commands(
                venv_python(storage), output_root, storage_output, spec
            )
            if post_cmds:
                post_active: subprocess.Popen | None = None
                try:
                    for post_cmd in post_cmds:
                        try:
                            post_active = subprocess.Popen(post_cmd, cwd=release_copy, env=env_for_job)
                            returncode = post_active.wait()
                            post_active = None
                        except OSError as error:
                            post_active = None
                            print(
                                f"POST-RUN WARNING ({error}): {' '.join(post_cmd)}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        code = 128 - returncode if returncode < 0 else returncode
                        if code:
                            print(
                                f"POST-RUN WARNING ({code}): {' '.join(post_cmd)}",
                                file=sys.stderr,
                                flush=True,
                            )
                except _SignalExit:
                    for signum in (signal.SIGTERM, signal.SIGINT):
                        signal.signal(signum, signal.SIG_IGN)
                    if post_active is not None and post_active.poll() is None:
                        with suppress(OSError):
                            post_active.terminate()
                        try:
                            post_active.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            with suppress(OSError):
                                post_active.kill()
                            with suppress(OSError):
                                post_active.wait()
                    print(
                        "POST-RUN WARNING: signalled during post-analysis; training results already preserved",
                        file=sys.stderr,
                        flush=True,
                    )
                if copied_destinations:
                    with suppress(OSError, shutil.Error):
                        copy_results(
                            output_root,
                            storage_output,
                            submission,
                            existing_destinations=copied_destinations,
                        )
        if failed:
            print(f"{len(failed)} of {len(commands)} unit(s) failed: {failed}", file=sys.stderr)
    except _SignalExit as error:
        print(f"signalled, copying partial results back (exit {error.code})", file=sys.stderr)
        status = error.code if isinstance(error.code, int) and error.code else 143
    except Exception:
        traceback.print_exc()
        status = 1
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        if not copied_destinations:
            try:
                for destination in copy_results(output_root, storage_output, submission):
                    print(f"results copied to {destination}")
            except (OSError, shutil.Error) as error:
                print(f"result transfer FAILED ({error}); scratch kept at {scratch}", file=sys.stderr)
                return 1
        clean_scratch(scratch)
    return status


if __name__ == "__main__":
    with suppress(BrokenPipeError):
        sys.exit(main())
