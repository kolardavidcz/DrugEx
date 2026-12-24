"""MetaCentrum CLI: ``python -m _david.code.tools.metacentrum.submit <command>``.

    check                     verify SSH, storage venv, staged release, and queue
    submit --name <name>      implicitly stage HEAD if missing and queue one RL job
    rebuild [--all|--runs …]  rebuild missing stop arms for walltime-killed runs
    status [-w N|--queues]    live epoch table (default), watch loop, queue depths, or raw qstat
    logs <name> [-f]          PBS stdout for a job
    cancel <name|id> ...      qdel jobs by id or name
    pull [--name <tag>]       rsync finished runs into _david/output/new_runs (empty dirs pruned implicitly)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from _david.code.rl.config import PROJECT_ROOT, Config, parse_dataclass_overrides
from _david.code.rl.infra.provenance import STOP_ARM, iter_run_dirs
from _david.code.rl.objectives import reward_scheme
from _david.code.tools.metacentrum.job import MODES
from _david.code.tools.metacentrum.monitor import (
    format_queues,
    human_seconds,
    parse_qstat_full,
    parse_queues,
)

HOST = "meta"
USER = "kolardavidcz"
PACKAGE = "_david/code"
STORAGE = f"/storage/brno2/brno2/{USER}/DrugEx"
RESERVED = ("output_root", "n_jobs")
CPU_FLOOR = "8.0"
MEM_GB_PER_CORE = 2
DEFAULT_MEM_GB = 32
DEFAULT_WALLTIME = "24:00:00"
DEFAULT_QUEUE = "q_1d"

QUEUE_ROUTING: tuple[tuple[int, str], ...] = (
    (2, "q_2h"),
    (4, "q_4h"),
    (24, "q_1d"),
    (48, "q_2d"),
    (96, "q_4d"),
    (168, "q_1w"),
    (336, "q_2w"),
)
_WALLTIME_RE = re.compile(r"^(\d{1,3}):([0-5]\d):([0-5]\d)$")
_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_ENTRYPOINTS = (
    f"{PACKAGE}/rl/run.py",
    f"{PACKAGE}/analysis/report.py",
    f"{PACKAGE}/analysis/diversity.py",
    f"{PACKAGE}/analysis/collapse.py",
    f"{PACKAGE}/analysis/scorecard.py",
    f"{PACKAGE}/tools/metacentrum/job.py",
    f"{PACKAGE}/tools/metacentrum/pbs_launcher.sh",
)
_SYNC_REFERENCE_FILES = (
    Path("_david/data/references/nmnat2_egcg_analogs_curated.tsv"),
    Path("_david/data/cache/references/papyrus_sillywalks_ref.json"),
)
_STUDY_COMPLETE_MARKERS = ("summary.json", "report.md", "REPORT.md", "config.json")


def walltime_seconds(value: str) -> int:
    match = _WALLTIME_RE.match(value.strip())
    if not match:
        raise ValueError(f"Invalid walltime {value!r}: expected HH:MM:SS")
    hours, minutes, seconds = (int(part) for part in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    if total <= 0:
        raise ValueError(f"Walltime must be positive, got {value!r}")
    return total


def routed_queue(walltime: str) -> str:
    seconds = walltime_seconds(walltime)
    for hours, queue in QUEUE_ROUTING:
        if seconds <= hours * 3600:
            return queue
    raise ValueError(f"Walltime {walltime} exceeds longest routed queue ({QUEUE_ROUTING[-1][0]} h)")


@dataclass(frozen=True)
class Job:
    """One PBS job: a unique name plus the ``Config`` deltas that differ from defaults."""

    name: str
    args: tuple[str, ...] = ()
    ncpus: int = 16
    mem_gb: int = DEFAULT_MEM_GB
    scratch_gb: int = 15
    walltime: str = DEFAULT_WALLTIME
    queue: str | None = None
    mode: str = "train"
    runs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _NAME_RE.fullmatch(self.name):
            raise ValueError(
                f"Invalid job name {self.name!r}: letters, digits, '_' or '-', starting with a letter."
            )
        if self.mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}, not {self.mode!r}")
        if self.mode == "rebuild":
            if not self.runs:
                raise ValueError("a rebuild job needs at least one run directory")
            for run in self.runs:
                if not _RUN_RE.fullmatch(run):
                    raise ValueError(f"invalid run directory name {run!r}")
            if self.args:
                raise ValueError("a rebuild takes no deltas: it replays the run's config")
        elif self.runs:
            raise ValueError("runs only apply to mode='rebuild'")
        elif self.args:
            if len(self.args) % 2 != 0:
                raise ValueError(
                    "Job.args for mode='train' must be ('--set', 'NAME=VALUE') pairs"
                )
            for idx in range(0, len(self.args), 2):
                flag, value = self.args[idx], self.args[idx + 1]
                if flag != "--set" or "=" not in value or value.startswith("-"):
                    raise ValueError(
                        f"Job.args for mode='train' must be ('--set', 'NAME=VALUE') pairs, "
                        f"got ({flag!r}, {value!r})"
                    )
        if min(self.ncpus, self.mem_gb, self.scratch_gb) < 1:
            raise ValueError("PBS resources must be positive")
        needed = MEM_GB_PER_CORE * self.ncpus
        if self.mem_gb < needed:
            raise ValueError(f"{self.ncpus} cores need at least --mem {needed}")
        walltime_seconds(self.walltime)
        if self.queue is None:
            routed_queue(self.walltime)

    @property
    def queue_label(self) -> str:
        return self.queue or f"{routed_queue(self.walltime)} (default router)"

    @property
    def resources(self) -> str:
        return (
            f"select=1:ncpus={self.ncpus}:mem={self.mem_gb}gb:"
            f"scratch_local={self.scratch_gb}gb:spec={CPU_FLOOR}"
        )


def validate_resources(
    ncpus: int, mem_gb: int, scratch_gb: int, walltime: str, queue: str | None
) -> None:
    try:
        Job(name="probe", ncpus=ncpus, mem_gb=mem_gb, scratch_gb=scratch_gb, walltime=walltime, queue=queue)
    except ValueError as error:
        raise SystemExit(f"invalid resources: {error}") from None


def _run(command: list[str], stdin: bytes | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(command, input=stdin, capture_output=True)
    if result.returncode != 0:
        output = (result.stderr or result.stdout).decode("utf-8", "replace").strip()
        raise SystemExit(f"{command[0]} failed ({result.returncode}): {output}")
    return result


def _git(*args: str) -> str:
    return _run(["git", "-C", str(PROJECT_ROOT), *args]).stdout.decode()


def remote(command: str, stdin: bytes | None = None) -> str:
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", HOST, command], input=stdin, capture_output=True
    )
    output = (result.stdout + result.stderr).decode("utf-8", "replace")
    if result.returncode != 0:
        lowered = output.lower()
        if any(word in lowered for word in ("kerberos", "credential", "permission denied")):
            raise SystemExit(
                f"ssh {HOST} was refused. Refresh your local MetaCentrum Kerberos ticket interactively:\n"
                f"    meta-auth\n"
                f"    # or: kinit -f -l 24h -r 7d {USER}@META\n\n{output.strip()}"
            )
        raise SystemExit(f"remote command failed on {HOST}: {command}\n{output.strip()}")
    return result.stdout.decode("utf-8", "replace")


def validate_deltas(deltas: list[str]) -> None:
    malformed = [delta for delta in deltas if delta.startswith("-") or "=" not in delta]
    if malformed:
        raise SystemExit("deltas are bare NAME=VALUE pairs. Offending: " + " ".join(malformed))
    try:
        cfg = parse_dataclass_overrides(Config, list(deltas))
        reward_scheme(cfg.scheme, prtd_distance_metric=cfg.prtd_distance_metric)
    except (SystemExit, ValueError, TypeError) as error:
        raise SystemExit(f"delta rejected locally, nothing submitted: {error}") from None


def head_revision() -> str:
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(
            "tracked files are modified; commit first because jobs run `git archive HEAD`:\n"
            + dirty
        )
    tracked = {
        line.strip()
        for line in _git("ls-tree", "-r", "--name-only", "HEAD", "--", PACKAGE).splitlines()
        if line.strip()
    }
    missing = [path for path in _ENTRYPOINTS if path not in tracked]
    if missing:
        raise SystemExit("missing required entrypoints in HEAD: " + ", ".join(missing))
    return _git("rev-parse", "HEAD").strip()


def _release_exists(revision: str) -> bool:
    release = f"{STORAGE}/releases/{revision}"
    pkg_rel = "tutorial/data/models/pretrained/smiles-rnn/Papyrus05.5_smiles_rnn_PT/Papyrus05.5_smiles_rnn_PT.pkg"
    probe = (
        f"test -d {shlex.quote(release)} && test -f {shlex.quote(f'{release}/{pkg_rel}')} "
        "&& echo yes || echo no"
    )
    return remote(probe).strip() == "yes"


def ensure_release(revision: str | None = None, *, force: bool = False) -> str:
    """Implicitly stage ``$STORAGE/releases/<sha>`` atomically only if absent (or ``force=True``)."""
    revision = (
        _git("rev-parse", "--verify", f"{revision}^{{commit}}").strip()
        if revision
        else head_revision()
    )
    release = f"{STORAGE}/releases/{revision}"
    if not force and _release_exists(revision):
        remote(f"ln -sfn {shlex.quote(release)} {shlex.quote(STORAGE + '/current')}")
        return revision

    tmp_release = f"{STORAGE}/releases/.tmp.{revision}.{os.getpid()}"
    archive = _run(["git", "-C", str(PROJECT_ROOT), "archive", revision]).stdout
    try:
        remote(
            f"rm -rf {shlex.quote(tmp_release)} && mkdir -p {shlex.quote(tmp_release)} "
            f"&& tar -xf - -C {shlex.quote(tmp_release)}",
            stdin=archive,
        )

        pkg, vocab = Config().pretrained()
        relative = pkg.parent.relative_to(PROJECT_ROOT)
        remote(f"mkdir -p {shlex.quote(f'{tmp_release}/{relative}')}")
        _run(["rsync", "-a", str(pkg), str(vocab), f"{HOST}:{tmp_release}/{relative}/"])
        for rel_ref in _SYNC_REFERENCE_FILES:
            local_ref = PROJECT_ROOT / rel_ref
            if local_ref.is_file():
                remote_parent = f"{tmp_release}/{rel_ref.parent.as_posix()}"
                remote(f"mkdir -p {shlex.quote(remote_parent)}")
                _run(["rsync", "-a", str(local_ref), f"{HOST}:{remote_parent}/"])

        if force:
            remote(
                f"rm -rf {shlex.quote(release)} && mv {shlex.quote(tmp_release)} {shlex.quote(release)}"
            )
        else:
            remote(
                f"if test -d {shlex.quote(release)}; then rm -rf {shlex.quote(tmp_release)}; "
                f"else mv {shlex.quote(tmp_release)} {shlex.quote(release)}; fi"
            )
    except BaseException:
        try:
            remote(f"rm -rf {shlex.quote(tmp_release)}")
        except BaseException:
            pass
        raise

    local_cache = PROJECT_ROOT / "_david" / "prior_cache"
    if local_cache.is_dir() and any(local_cache.iterdir()):
        remote(f"mkdir -p {shlex.quote(STORAGE + '/_david/prior_cache')}")
        _run(["rsync", "-a", f"{local_cache}/", f"{HOST}:{STORAGE}/_david/prior_cache/"])

    remote(f"ln -sfn {shlex.quote(release)} {shlex.quote(STORAGE + '/current')}")
    print(f"release : {release}")
    return revision


def stage_spec(job: Job, revision: str) -> str:
    directory = f"{STORAGE}/jobs/{job.name}"
    path = f"{directory}/spec.json"
    spec = {
        "name": job.name,
        "mode": job.mode,
        "runs": list(job.runs),
        "args": list(job.args),
        "mem_gb": job.mem_gb,
        "source": f"{STORAGE}/releases/{revision}",
        "revision": revision,
    }
    payload = json.dumps(spec, indent=2).encode()
    remote(f"mkdir -p {shlex.quote(directory)} && cat > {shlex.quote(path)}", stdin=payload)
    return path


def submit(job: Job, revision: str | None = None, *, force_sync: bool = False) -> str:
    """Ensure release is staged (implicit), upload spec, and queue one PBS job."""
    for delta in job.args:
        name = delta.split("=", 1)[0].strip()
        if name in RESERVED:
            raise SystemExit(f"{name} is owned by the PBS job; drop it from deltas")

    active_ids = remote(
        f"qselect -u {shlex.quote(USER)} -N {shlex.quote(job.name)} 2>/dev/null || true"
    ).split()
    if active_ids:
        raise SystemExit(
            f"active PBS job(s) already exist with name {job.name!r} ({', '.join(active_ids)}); "
            "pick a unique --name or cancel the existing job first to avoid clobbering spec.json"
        )

    revision = ensure_release(revision, force=force_sync)
    release = f"{STORAGE}/releases/{revision}"
    spec = stage_spec(job, revision)
    command = ["qsub", "-N", job.name]
    if job.queue:
        command += ["-q", job.queue]
    command += [
        "-l",
        job.resources,
        "-l",
        f"walltime={job.walltime}",
        "-v",
        f"RUN_SPEC={spec},STORAGE_DIR={STORAGE},RELEASE_DIR={release}",
        f"{release}/{PACKAGE}/tools/metacentrum/pbs_launcher.sh",
    ]
    job_id = remote(shlex.join(command)).strip()
    detail = (
        f"rebuild={len(job.runs)}({','.join(job.runs)})"
        if job.mode == "rebuild"
        else (" ".join(job.args) or "(defaults)")
    )
    print(
        f"submitted {job.name}: {job_id} "
        f"[{job.queue_label}, {job.ncpus}c/{job.mem_gb}g/{job.walltime}] {detail}"
    )
    return job_id


def queue_status() -> str:
    ids = remote(f"qselect -u {shlex.quote(USER)} 2>/dev/null || true").split()
    if not ids:
        return ""
    jobs = parse_qstat_full(remote("qstat -f " + " ".join(shlex.quote(i) for i in ids)))
    lines = [
        f"{j.short_id:<12} {j.state:<2} {j.queue:<8} {human_seconds(j.elapsed):>9} "
        f"{j.name:<28} {j.node}"
        for j in jobs
    ]
    return "\n".join(lines)


def logs(name: str, lines: int, follow: bool) -> None:
    pattern = f"$HOME/{name}.o*"
    path = remote(f"ls -t {pattern} 2>/dev/null | head -1").strip()
    if not path:
        raise SystemExit(f"no PBS log matching {pattern} yet")
    if follow:
        raise SystemExit(
            subprocess.run(["ssh", "-t", HOST, f"tail -n {lines} -f {shlex.quote(path)}"]).returncode
        )
    print(remote(f"tail -n {lines} {shlex.quote(path)}"), end="")


def cancel(targets: list[str]) -> list[str]:
    resolved: list[str] = []
    for target in targets:
        if re.fullmatch(r"\d+(?:\..*)?", target):
            resolved.append(target.split(".")[0])
            continue
        out = remote(f"qselect -u {shlex.quote(USER)} -N {shlex.quote(target)} 2>/dev/null || true")
        matches = [line.strip() for line in out.splitlines() if line.strip()]
        if not matches:
            print(f"no queued job named {target!r}")
        resolved.extend(matches)
    if not resolved:
        return []
    remote("qdel " + " ".join(shlex.quote(job) for job in resolved))
    return resolved


def _pull_ignore_runs(output_root: Path) -> set[str]:
    ignore_file = output_root / ".pull_ignore"
    if not ignore_file.is_file():
        return set()
    ignored: set[str] = set()
    for raw in ignore_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and _RUN_RE.fullmatch(line):
            ignored.add(line)
    return ignored


def _organized_complete_runs(
    output_root: Path,
    new_runs_dir: Path,
    *,
    studies_root: Path | None = None,
) -> list[str]:
    """Run names already organized locally (or listed in ``.pull_ignore``) to skip on ``pull``."""
    skip: set[str] = _pull_ignore_runs(output_root)
    for run_dir in iter_run_dirs(output_root, include_archive=True):
        if new_runs_dir == run_dir or new_runs_dir in run_dir.parents:
            continue
        if not (run_dir / f"final_{STOP_ARM}.tsv").is_file():
            continue
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if manifest.get("state") == "complete":
            skip.add(run_dir.name)

    roots: list[Path] = []
    if studies_root is not None:
        roots.append(studies_root)
        moved = studies_root.parent / "results" / "studies"
        if moved != studies_root:
            roots.append(moved)
    for root in roots:
        if not root.is_dir():
            continue
        for category in root.iterdir():
            if not category.is_dir():
                continue
            for study_dir in category.iterdir():
                if not study_dir.is_dir() or not _RUN_RE.fullmatch(study_dir.name):
                    continue
                if any((study_dir / marker).is_file() for marker in _STUDY_COMPLETE_MARKERS):
                    skip.add(study_dir.name)

    return sorted(skip)


def _prune_empty_dirs(root: Path) -> int:
    """Remove any empty subdirectories left inside ``root`` (bottom-up)."""
    removed = 0
    if not root.is_dir():
        return 0
    for path in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
        try:
            next(path.iterdir())
        except StopIteration:
            path.rmdir()
            removed += 1
        except OSError:
            pass
    return removed


def pull(name: str | None) -> None:
    """Copy finished runs from MetaCentrum into ``_david/output/new_runs``.

    ``--prune-empty-dirs`` and local empty-dir cleanup are always implicit. Already-organized
    complete runs, archived studies under ``_david/studies/``, and ``.pull_ignore`` entries are
    skipped unless ``--name`` selects a tag explicitly.
    """
    remote_root = f"{STORAGE}/_david/output"
    if name is not None and not _NAME_RE.fullmatch(name):
        raise SystemExit(f"invalid run tag {name!r}: expected suffix after run timestamp")
    probe = (
        f"ls -d {remote_root}/*_{shlex.quote(name)} 2>/dev/null | head -1"
        if name
        else f"test -d {shlex.quote(remote_root)} && echo {shlex.quote(remote_root)} || true"
    )
    if not remote(probe).strip():
        target = f"{remote_root}/*_{name}" if name else remote_root
        raise SystemExit(f"nothing to pull: {HOST}:{target} does not exist yet.")

    output_root = PROJECT_ROOT / "_david" / "output"
    studies_root = PROJECT_ROOT / "_david" / "studies"
    destination = output_root / "new_runs"
    destination.mkdir(parents=True, exist_ok=True)
    info_flag = "--info=progress2" if sys.stdout.isatty() else "--info=stats1"
    command = ["rsync", "-azu", "--prune-empty-dirs", info_flag]
    if name:
        command += ["--include=*/", f"--include=*_{name}/***", "--exclude=*"]
    else:
        command += ["--exclude=/rebuild_logs/", "--exclude=/conformer/"]
        for run_name in _organized_complete_runs(
            output_root, destination, studies_root=studies_root
        ):
            command.append(f"--exclude=/{run_name}/")
    command += [f"{HOST}:{remote_root}/", f"{destination}/"]
    subprocess.run(command, check=True)
    _prune_empty_dirs(destination)
    print(f"pulled into {destination}")


def check() -> None:
    print(remote("hostname").strip(), "reachable")
    venv = f"{STORAGE}/.venv/bin/python"
    print("storage venv:", remote(f"test -x {venv} && echo present || echo MISSING").strip())
    revision = _git("rev-parse", "HEAD").strip()
    print(f"HEAD {revision[:12]} staged: {'yes' if _release_exists(revision) else 'no'}")
    current = remote(f"readlink {shlex.quote(STORAGE + '/current')} 2>/dev/null || true").strip()
    print("current release:", current or "(none)")
    print("default lane:", f"{DEFAULT_WALLTIME} -> {DEFAULT_QUEUE} (default router)")
    print(queue_status() or "queue: nothing of yours is queued")


def run_status(
    *, job: str | None = None, watch: int = 0, queues: bool = False, raw: bool = False
) -> None:
    if queues:
        print(format_queues(parse_queues(remote("qstat -Qf")), DEFAULT_QUEUE))
        return
    if raw:
        print(queue_status() or "nothing of yours is queued")
        return
    args = ["--table"]
    if job:
        args += ["--job", job]
    if watch:
        args += ["--watch", str(watch)]
    script = (PROJECT_ROOT / PACKAGE / "tools" / "metacentrum" / "monitor.py").read_bytes()
    command = " ".join(
        shlex.quote(part)
        for part in [f"{STORAGE}/.venv/bin/python", "-", "--user", USER, *args]
    )
    ssh = ["ssh", "-t", HOST, command] if watch else ["ssh", HOST, command]
    raise SystemExit(subprocess.run(ssh, input=script).returncode)


def stale_runs() -> list[str]:
    script = (
        f"cd {shlex.quote(STORAGE + '/_david/output')} 2>/dev/null || exit 0\n"
        'for d in */; do d=${d%/}; '
        '[ -f "$d/manifest.json" ] && [ -f "$d/models/desired_ratio_at_stop.pkg" ] || continue; '
        f'[ -f "$d/final_{STOP_ARM}.tsv" ] && continue; '
        'echo "$d"; done'
    )
    return [line.strip() for line in remote(script).splitlines() if line.strip()]


def slices(items: list[str], jobs: int) -> list[tuple[str, ...]]:
    jobs = max(1, min(jobs, len(items)))
    base, extra = divmod(len(items), jobs)
    groups, start = [], 0
    for index in range(jobs):
        size = base + (1 if index < extra else 0)
        groups.append(tuple(items[start : start + size]))
        start += size
    return groups


def rebuild_runs(args: argparse.Namespace) -> int:
    runs = list(args.runs)
    if args.all:
        if runs:
            raise SystemExit("--all and --runs are alternatives")
        runs = stale_runs()
    if not runs:
        print("every run on storage has its stop arm; nothing to rebuild")
        return 0
    validate_resources(args.ncpus, args.mem, args.scratch, args.walltime, args.queue)
    groups = slices(runs, args.jobs)
    print(f"{len(runs)} run(s) missing stop arm -> {len(groups)} job(s)")
    for index, group in enumerate(groups, 1):
        print(f"  {args.prefix}{index:<3} {len(group):>2} run(s)  {' '.join(group)}")
    if args.dry_run:
        return 0
    revision = ensure_release(args.revision, force=args.force_sync)
    for index, group in enumerate(groups, 1):
        submit(
            Job(
                name=f"{args.prefix}{index}",
                mode="rebuild",
                runs=group,
                ncpus=args.ncpus,
                mem_gb=args.mem,
                scratch_gb=args.scratch,
                walltime=args.walltime,
                queue=args.queue,
            ),
            revision=revision,
        )
    return 0


def _resource_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ncpus", type=int, default=Job.ncpus)
    parser.add_argument("--mem", type=int, default=Job.mem_gb)
    parser.add_argument("--scratch", type=int, default=Job.scratch_gb)
    parser.add_argument("--walltime", default=Job.walltime)
    parser.add_argument("--queue", default=None)
    parser.add_argument("--revision", default=None, help="stage this commit instead of HEAD")
    parser.add_argument("--force-sync", action="store_true", help="re-upload release even if staged")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")

    st = sub.add_parser("status", help="live epoch table (default), watch loop, or queue depths")
    st.add_argument("--job", default=None, help="filter to one job id or name")
    st.add_argument("-w", "--watch", type=int, default=0, help="refresh every N seconds")
    st.add_argument("--queues", action="store_true", help="show q_4h/q_1d/q_2d queue depths")
    st.add_argument("--raw", action="store_true", help="show compact qstat list without node probe")

    run = sub.add_parser("submit", help="stage release if needed and queue one RL job")
    run.add_argument("--name", required=True, help="PBS job name and run tag")
    _resource_flags(run)
    run.add_argument("deltas", nargs="*", metavar="NAME=VALUE", help="Config overrides")

    reb = sub.add_parser("rebuild", help="rebuild missing stop arms on storage")
    reb.add_argument("--all", action="store_true")
    reb.add_argument("--runs", nargs="*", default=[], metavar="RUN")
    reb.add_argument("--jobs", type=int, default=4)
    reb.add_argument("--prefix", default="rebuild_")
    reb.add_argument("--dry-run", action="store_true")
    _resource_flags(reb)

    log = sub.add_parser("logs", help="show PBS stdout for a job")
    log.add_argument("name")
    log.add_argument("-n", "--lines", type=int, default=60)
    log.add_argument("-f", "--follow", action="store_true")

    sub.add_parser("cancel", help="qdel by job id or name").add_argument("targets", nargs="+")
    sub.add_parser("pull", help="rsync finished runs into _david/output/new_runs").add_argument(
        "--name", default=None, help="pull one run tag instead of all"
    )

    args = parser.parse_args(argv)
    if args.command == "check":
        check()
    elif args.command == "status":
        run_status(job=args.job, watch=args.watch, queues=args.queues, raw=args.raw)
    elif args.command == "rebuild":
        return rebuild_runs(args)
    elif args.command == "submit":
        validate_deltas(args.deltas)
        validate_resources(args.ncpus, args.mem, args.scratch, args.walltime, args.queue)
        submit(
            Job(
                name=args.name,
                args=tuple(part for delta in args.deltas for part in ("--set", delta)),
                ncpus=args.ncpus,
                mem_gb=args.mem,
                scratch_gb=args.scratch,
                walltime=args.walltime,
                queue=args.queue,
            ),
            revision=args.revision,
            force_sync=args.force_sync,
        )
    elif args.command == "logs":
        logs(args.name, args.lines, args.follow)
    elif args.command == "cancel":
        cancelled = cancel(args.targets)
        if cancelled:
            print("cancelled:", " ".join(cancelled))
    elif args.command == "pull":
        pull(args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
