"""Run this pipeline on MetaCentrum: ``python -m _david.code.metacentrum.submit <command>``.

    check                     ssh, the storage venv, the staged release, the queue
    sync                      stage HEAD on storage without submitting
    submit --name <name>      stage, upload the spec, qsub  [-- name=value ...]
    rebuild [--all|--runs …]  complete the arms of runs a walltime kill left unfinished
    status                    the user's queue, from long-format qstat
    memreport [--last N]      requested vs peak memory of finished jobs
    health [--remote]         audit runs locally (+ live MetaCentrum check) and report issues
    table                     one row per job, with the epoch it is on
    watch [-i 60]             live epochs of running jobs, read on the login node
    logs <name> [-f]          the PBS stdout of the job, not merely of its name
    cancel <name|id> ...      qdel, resolving names through qselect
    pull [--name <tag>]       copy finished runs back into _david/output/new_runs

One job at a time; the planned sweep lives in ``campaign.py`` and calls into this. A job runs
``git archive <revision>``, so a fix travels through a commit, never through an edit on
storage. Resource defaults are the ones measured for this pipeline; ``--revision`` reruns a
release that is already staged, and ``--no-sync`` is for when you know it is there.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from _david.code.config import PROJECT_ROOT, Config
from _david.code.metacentrum.job import workers_for

HOST = "meta"
USER = "kolardavidcz"
PACKAGE = "_david/code"
STORAGE = f"/storage/brno2/brno2/{USER}/DrugEx"
RESERVED = ("output_root", "n_jobs")
CPU_FLOOR = "8.0"

#: Memory a scoring worker keeps alive. Doubling the pool without doubling memory is an
#: OOM kill after the queue wait, so a job refuses a starved core/memory pairing.
MEM_GB_PER_CORE = 2

#: Default allocation: fast to place (32 GB queues roughly 3x faster than 64 GB on our
#: account). The job body caps scoring workers to fit it, honouring the conformer budget;
#: a shape measured above it asks for 64 up front (see ``memreport``).
DEFAULT_MEM_GB = 32

#: The default and only lane used for training: 24 h routes to ``q_1d``. A training run
#: needs the whole day; shrinking the walltime to reach a shallower queue truncates it.
DEFAULT_WALLTIME = "24:00:00"
DEFAULT_QUEUE = "q_1d"

#: Walltime ceiling (hours) -> execution queue chosen by the ``default`` router. Frontends
#: cannot submit to an execution queue directly (``q_2h``... are ``from_route_only``), so
#: the requested walltime is what actually routes the job. Verified on tarkil 2026-11-04.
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

#: A run directory: ``YYYYmmdd_HHMM_<tag>``, so it may start with a digit and may not carry
#: a path separator. Named apart from ``_NAME_RE`` because a job name cannot start with one.
_RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

#: What a job body does: start a run, complete killed arms, or run a conformer ablation.
MODES = ("train", "rebuild", "ablation")

#: Files the job body imports. A release missing one of these fails only after the queue
#: wait, so `head_revision` checks them before anything is staged.
REQUIRED = (
    "__init__.py",
    "config.py",
    "run.py",
    "archive/__init__.py",
    "archive/explorer.py",
    "archive/training.py",
    "reconstruct/__init__.py",
    "reconstruct/provenance.py",
    "reconstruct/score_arms.py",
    "scorers/__init__.py",
    "scorers/conformers.py",
    "scorers/prior_cache.py",
    "scorers/rocs.py",
    "scorers/rocs_basin_tmp.py",
    "scorers/objectives.py",
    "scorers/utils.py",
    "analysis/__init__.py",
    "analysis/__main__.py",
    "analysis/_helpers.py",
    "analysis/report.py",
    "analysis/figures.py",
    "analysis/micro_studies/basin/study.py",
    "metacentrum/__init__.py",
    "metacentrum/job.py",
    "metacentrum/monitor.py",
    "metacentrum/queues.py",
    "metacentrum/pbs_launcher.sh",
)


def walltime_seconds(value: str) -> int:
    """``HH:MM:SS`` -> seconds; raises ``ValueError`` on anything else."""
    match = _WALLTIME_RE.match(value.strip())
    if not match:
        raise ValueError(f"Invalid walltime {value!r}: expected HH:MM:SS")
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def routed_queue(walltime: str) -> str:
    """Execution queue the ``default`` router picks for this walltime."""
    seconds = walltime_seconds(walltime)
    for hours, queue in QUEUE_ROUTING:
        if seconds <= hours * 3600:
            return queue
    raise ValueError(
        f"Walltime {walltime} exceeds the longest routed queue "
        f"({QUEUE_ROUTING[-1][0]} h); submit to a special queue explicitly."
    )


@dataclass(frozen=True)
class Job:
    """One PBS job: a unique name plus the deltas that differ from ``Config`` defaults."""

    name: str
    args: tuple[str, ...] = ()
    ncpus: int = 16
    mem_gb: int = DEFAULT_MEM_GB
    scratch_gb: int = 15
    walltime: str = DEFAULT_WALLTIME
    queue: str | None = None
    #: ``train`` starts a new run from ``Config``; ``rebuild`` completes the arms of runs
    #: that already exist on storage, from their own recorded config.
    mode: str = "train"
    #: Run directories a ``rebuild`` job completes, in order. Ignored by ``train``.
    runs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not _NAME_RE.fullmatch(self.name):
            raise ValueError(
                f"Invalid job name {self.name!r}: letters, digits, '_' or '-', starting "
                "with a letter, at most 64 characters. It also becomes the run tag."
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
                # A rebuild is scored with the run's own recorded config; a delta here would
                # quietly change the yardstick and make the rebuilt arm incomparable.
                raise ValueError("a rebuild takes no deltas: it replays the run's config")
        elif self.runs:
            raise ValueError("runs only apply to mode='rebuild'")
        if min(self.ncpus, self.mem_gb, self.scratch_gb) < 1:
            raise ValueError("PBS resources must be positive")
        needed = MEM_GB_PER_CORE * self.ncpus
        if self.mem_gb < needed:
            raise ValueError(
                f"{self.ncpus} cores need --mem {needed}: the scoring pool keeps "
                f"~{MEM_GB_PER_CORE} GB per worker alive, so cores cannot be raised alone."
            )
        walltime_seconds(self.walltime)
        if self.queue is None:
            routed_queue(self.walltime)  # fail now if no routed queue can hold it

    @property
    def queue_label(self) -> str:
        """What the operator should expect: an explicit queue, or the routed default."""
        if self.queue:
            return self.queue
        return f"{routed_queue(self.walltime)} (default router)"

    @property
    def resources(self) -> str:
        return (
            f"select=1:ncpus={self.ncpus}:mem={self.mem_gb}gb:"
            f"scratch_local={self.scratch_gb}gb:spec={CPU_FLOOR}"
        )


def validate_resources(
    ncpus: int,
    mem_gb: int,
    scratch_gb: int,
    walltime: str,
    queue: str | None,
) -> None:
    """Validate a resource block once, before a plan prints or a batch starts."""
    try:
        Job(
            name="probe",
            ncpus=ncpus,
            mem_gb=mem_gb,
            scratch_gb=scratch_gb,
            walltime=walltime,
            queue=queue,
        )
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
    """An expired ticket comes back as the fix for it."""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", HOST, command], input=stdin, capture_output=True
    )
    output = (result.stdout + result.stderr).decode("utf-8", "replace")
    if result.returncode != 0:
        lowered = output.lower()
        if any(word in lowered for word in ("kerberos", "credential", "permission denied")):
            raise SystemExit(
                f"ssh {HOST} was refused. The ticket is interactive and needs 2FA, so run "
                f"it yourself:\n    ssh {HOST} kinit {USER}@META\n\n{output.strip()}"
            )
        raise SystemExit(f"remote command failed on {HOST}: {command}\n{output.strip()}")
    return result.stdout.decode("utf-8", "replace")


def validate_deltas(deltas: list[str]) -> None:
    """Parsed here, so a bad override fails now and not after the queue wait."""
    from _david.code.run import config_from_args
    from _david.code.scorers.objectives import reward_scheme

    malformed = [delta for delta in deltas if delta.startswith("-") or "=" not in delta]
    if malformed:
        raise SystemExit(
            "deltas are bare NAME=VALUE pairs; the --set is added here. Offending: "
            + " ".join(malformed)
        )
    try:
        reward_scheme(config_from_args(list(deltas)).scheme)  # a string field: parsing is not enough
    except SystemExit as error:
        raise SystemExit(f"delta rejected locally, nothing submitted: {error}") from None
    except (ValueError, TypeError) as error:
        raise SystemExit(
            f"delta rejected locally, nothing submitted: {type(error).__name__}: {error}"
        ) from None


def validate_ablation_deltas(deltas: list[str]) -> None:
    """Validate ``AblationConfig`` overrides locally before staging or submitting."""
    from _david.code.analysis.micro_studies.conformer.protocol_ablation import config_from_args

    malformed = [delta for delta in deltas if delta.startswith("-") or "=" not in delta]
    if malformed:
        raise SystemExit(
            "deltas are bare NAME=VALUE pairs; the --set is added here. Offending: "
            + " ".join(malformed)
        )
    try:
        config_from_args(list(deltas))
    except SystemExit as error:
        raise SystemExit(f"delta rejected locally, nothing submitted: {error}") from None
    except (ValueError, TypeError) as error:
        raise SystemExit(
            f"delta rejected locally, nothing submitted: {type(error).__name__}: {error}"
        ) from None


def head_revision() -> str:
    """HEAD, refusing to stage a release that is not what the working tree holds."""
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(
            "tracked files are modified. A job runs `git archive HEAD`, so these changes "
            "would not be in it; commit them first:\n" + dirty
        )

    listing = _git("ls-tree", "-r", "--name-only", "HEAD", "--", PACKAGE)
    tracked = {line.strip() for line in listing.splitlines() if line.strip()}
    missing = [name for name in REQUIRED if f"{PACKAGE}/{name}" not in tracked]
    if missing:
        raise SystemExit(
            "these files are not in HEAD, so `git archive HEAD` would stage a release "
            "without them and the job would fail on the cluster:\n  "
            + "\n  ".join(f"{PACKAGE}/{name}" for name in missing)
            + "\n\ncommit them first."
        )

    local = {
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / PACKAGE).rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".sh", ".toml", ".md"}
        and "__pycache__" not in path.parts
    }
    untracked = sorted(local - tracked)
    if untracked:
        print(
            "warning: these files exist locally but not in HEAD, so they will not be in the "
            "release:\n  " + "\n  ".join(untracked)
        )
    return _git("rev-parse", "HEAD").strip()


def sync(revision: str | None = None) -> str:
    """Stage an immutable ``$STORAGE/releases/<sha>`` and repoint ``current``."""
    revision = revision or head_revision()
    release = f"{STORAGE}/releases/{revision}"
    archive = _run(["git", "-C", str(PROJECT_ROOT), "archive", revision]).stdout
    remote(f"mkdir -p {shlex.quote(release)} && tar -xf - -C {shlex.quote(release)}", stdin=archive)

    pkg, vocab = Config().pretrained()
    relative = pkg.parent.relative_to(PROJECT_ROOT)
    remote(f"mkdir -p {shlex.quote(f'{release}/{relative}')}")
    _run(["rsync", "-a", str(pkg), str(vocab), f"{HOST}:{release}/{relative}/"])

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
    if job.mode == "train":
        # Recorded, not inferred later: memreport divides a job's peak by the pool it ran,
        # and after a rebudget a recalculated count would no longer be the one it used.
        spec["workers"] = workers_for(
            {"mem_gb": job.mem_gb, "args": list(job.args)}, job.ncpus
        )
    payload = json.dumps(spec, indent=2).encode()
    remote(f"mkdir -p {shlex.quote(directory)} && cat > {shlex.quote(path)}", stdin=payload)
    return path


def _release_exists(revision: str) -> bool:
    probe = f"test -d {shlex.quote(f'{STORAGE}/releases/{revision}')} && echo yes || echo no"
    return remote(probe).strip() == "yes"


def submit(job: Job, revision: str | None = None, no_sync: bool = False) -> str:
    """Stage, upload and queue one job; a campaign stages once and passes ``revision`` in."""
    for delta in job.args:
        name = delta.split("=", 1)[0]
        if name in RESERVED:
            raise SystemExit(
                f"{name} is owned by the job (it is the scratch directory the results are "
                "copied back from); drop it from the deltas"
            )

    if no_sync and not revision:
        raise SystemExit("--no-sync needs --revision: it never guesses which release to use")
    if no_sync:
        if not _release_exists(revision):
            raise SystemExit(
                f"release {revision} is not staged; run `sync` or drop --no-sync"
            )
    elif revision:
        sync(revision)
    else:
        revision = sync()

    release = f"{STORAGE}/releases/{revision}"
    spec = stage_spec(job, revision)
    command = ["qsub", "-N", job.name]
    if job.queue:
        command += ["-q", job.queue]  # frontends cannot submit into an execution queue
    command += [
        "-l",
        job.resources,
        "-l",
        f"walltime={job.walltime}",
        "-v",
        f"RUN_SPEC={spec},STORAGE_DIR={STORAGE},RELEASE_DIR={release}",
        f"{release}/{PACKAGE}/metacentrum/pbs_launcher.sh",
    ]
    print(f"queue    : {job.queue_label}")
    print(f"resources: {job.resources}, walltime={job.walltime}")
    if job.mode == "rebuild":
        print(f"rebuild  : {len(job.runs)} run(s) -> {' '.join(job.runs)}")
    else:
        print(f"deltas   : {' '.join(job.args) or '(none)'}")
    job_id = remote(shlex.join(command)).strip()
    print(f"\nsubmitted {job.name}: {job_id}")
    return job_id


# --------------------------------------------------------------------------- #
# supervision
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RemoteJob:
    """One row of ``qstat -f`` that a human cares about."""

    job_id: str
    name: str
    state: str
    queue: str = ""
    node: str = ""
    elapsed: str = ""
    walltime: str = ""
    comment: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def short_id(self) -> str:
        return self.job_id.split(".")[0]

    @property
    def running(self) -> bool:
        return self.state == "R"


def parse_qstat_full(text: str) -> list[RemoteJob]:
    """Parse long-format ``qstat -f`` blocks (``Key = Value`` lines + tab continuations).

    PBS output is column-based in the short format and shifts with long job names, so the
    long format is parsed instead of slicing whitespace. ``qstat -u <user> -f`` on this
    build prints the short table regardless, which is why :func:`list_jobs` resolves ids
    first and expands them one ``qstat -f`` call.
    """
    jobs: list[RemoteJob] = []
    current: dict[str, str] | None = None
    last_key: str | None = None
    for line in text.splitlines():
        if line.startswith("Job Id:"):
            if current and "Job_Name" in current:
                jobs.append(_job_from_fields(current))
            current = {"Job_Id": line.split(":", 1)[1].strip()}
            last_key = None
            continue
        if current is None:
            continue
        if last_key is not None and line.startswith("\t"):
            current[last_key] += line[1:].rstrip()
            continue
        match = re.match(r"\s+([A-Za-z_][\w.\-]*)\s*=\s*(.*)$", line)
        if match:
            last_key = match.group(1)
            current[last_key] = match.group(2).strip()
    if current and "Job_Name" in current:
        jobs.append(_job_from_fields(current))
    return jobs


def _node_name(fields: dict[str, str]) -> str:
    """Resolvable worker name: ``exec_host2`` has the domain, ``exec_host`` may be short."""
    for key in ("exec_host2", "exec_host"):
        raw = fields.get(key, "").strip()
        if raw:
            return raw.split("/")[0].split(":")[0].strip()
    return ""


def _job_from_fields(fields: dict[str, str]) -> RemoteJob:
    return RemoteJob(
        job_id=fields.get("Job_Id", ""),
        name=fields.get("Job_Name", "?"),
        state=fields.get("job_state", "?"),
        queue=fields.get("queue", ""),
        node=_node_name(fields),
        elapsed=fields.get("resources_used.walltime", ""),
        walltime=fields.get("Resource_List.walltime", ""),
        comment=fields.get("comment", ""),
        extra=fields,
    )


def list_jobs() -> list[RemoteJob]:
    """Current queue contents for the user (running + queued + held)."""
    ids = remote(f"qselect -u {shlex.quote(USER)}").split()
    if not ids:
        return []
    listing = remote("qstat -f " + " ".join(shlex.quote(job) for job in ids))
    return parse_qstat_full(listing)


def queue_status() -> str:
    """A stable table: state, queue, elapsed/limit, id, name."""
    jobs = list_jobs()
    if not jobs:
        return ""
    jobs.sort(key=lambda job: (job.state != "R", job.name, job.job_id))
    rows = [f"{'ID':<12} {'S':<2} {'QUEUE':<10} {'ELAPSED/LIMIT':<15} {'NAME'}"]
    for job in jobs:
        elapsed = f"{job.elapsed or '?'}/{job.walltime or '?'}"
        rows.append(
            f"{job.short_id:<12} {job.state:<2} {job.queue:<10} {elapsed:<15} {job.name}"
        )
        if job.comment:
            rows.append(f"{'':<12}   {job.comment}")
    return "\n".join(rows)


def log_path(name: str) -> str:
    """PBS stdout for this job, not merely for its name.

    Reusing ``--name`` leaves earlier attempts' logs in ``$HOME``; a newest-by-mtime glob
    then shows a stale failure while the current job is still in setup. Resolve the live
    job id from PBS first and look for ``<name>.o<id>``; a finished job with no live entry
    falls back to the newest file, which is its last attempt.
    """
    quoted = shlex.quote(name)
    ids = [job.short_id for job in list_jobs() if job.name == name]
    for job_id in ids:
        found = remote(
            f"ls $HOME/{quoted}.o{shlex.quote(job_id)}* 2>/dev/null | head -1"
        ).strip()
        if found:
            return found
    if ids:
        return ""  # live job, log not written yet: never show an older attempt
    return remote(f"ls -t $HOME/{quoted}.o* 2>/dev/null | head -1").strip()


def logs(name: str, lines: int, follow: bool) -> None:
    path = log_path(name)
    if not path:
        if any(job.name == name for job in list_jobs()):
            raise SystemExit(
                f"{name!r} is queued or just started and has not written its PBS log yet; "
                "`status` shows the state, `watch` shows epochs once they exist"
            )
        raise SystemExit(f"no PBS log for {name!r}; `status` shows whether it ever ran")
    if follow:
        subprocess.run(["ssh", "-t", HOST, f"tail -n {lines} -f {shlex.quote(path)}"])
    else:
        print(remote(f"tail -n {lines} {shlex.quote(path)}"))


def cancel(targets: list[str]) -> list[str]:
    """``qdel`` by job id or by job name (all matching jobs)."""
    resolved: list[str] = []
    for target in targets:
        if re.fullmatch(r"\d+(?:\..*)?", target):
            resolved.append(target.split(".")[0])
            continue
        out = remote(f"qselect -u {shlex.quote(USER)} -N {shlex.quote(target)}")
        matches = [line.strip() for line in out.splitlines() if line.strip()]
        if not matches:
            print(f"no queued job named {target!r}")
        resolved.extend(matches)
    if not resolved:
        return []
    remote("qdel " + " ".join(shlex.quote(job) for job in resolved))
    return resolved


_STUDY_COMPLETE_MARKERS = ("summary.json", "report.md", "REPORT.md", "config.json")


def _pull_ignore_runs(output_root: Path) -> set[str]:
    """Run directory names explicitly excluded from bare ``pull`` via ``.pull_ignore``."""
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
    from _david.code.analysis._helpers import iter_run_dirs

    skip: set[str] = _pull_ignore_runs(output_root)
    for run_dir in iter_run_dirs(output_root):
        if new_runs_dir == run_dir or new_runs_dir in run_dir.parents:
            continue
        if not (run_dir / "final_desired_ratio_at_stop.tsv").is_file():
            continue
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if manifest.get("state") == "complete":
            skip.add(run_dir.name)

    if studies_root is not None and studies_root.is_dir():
        for category in studies_root.iterdir():
            if not category.is_dir():
                continue
            for study_dir in category.iterdir():
                if not study_dir.is_dir() or not _RUN_RE.fullmatch(study_dir.name):
                    continue
                if any((study_dir / marker).is_file() for marker in _STUDY_COMPLETE_MARKERS):
                    skip.add(study_dir.name)

    return sorted(skip)


def pull(name: str | None) -> None:
    """MetaCentrum to here only; nothing is pushed the other way.

    New runs land in ``_david/output/new_runs``; ``--prune-empty-dirs`` prevents rsync from
    creating empty skeleton trees for excluded runs. Already-organized complete RL runs,
    archived study runs under ``_david/studies/``, and entries in ``_david/output/.pull_ignore``
    are skipped unless ``--name`` names a tag explicitly.
    """
    remote_root = f"{STORAGE}/_david/output"
    if name is not None and not _NAME_RE.fullmatch(name):
        raise SystemExit(
            f"invalid run tag {name!r}: it is the suffix after the run timestamp"
        )
    probe = (
        f"ls -d {remote_root}/*_{shlex.quote(name)} 2>/dev/null | head -1"
        if name
        else f"test -d {shlex.quote(remote_root)} && echo {shlex.quote(remote_root)} || true"
    )
    if not remote(probe).strip():
        target = f"{remote_root}/*_{name}" if name else remote_root
        raise SystemExit(
            f"nothing to pull: {HOST}:{target} does not exist yet. A run directory appears "
            "there when a job finishes or is killed."
        )

    output_root = PROJECT_ROOT / "_david" / "output"
    studies_root = PROJECT_ROOT / "_david" / "studies"
    destination = output_root / "new_runs"
    destination.mkdir(parents=True, exist_ok=True)
    # -m (--prune-empty-dirs) stops rsync from materialising empty skeletons for excluded dirs.
    command = ["rsync", "-azm", "--info=progress2"]
    if name:
        # A run directory is `<YYYYmmdd_HHMM>_<tag>`: the job name is only a suffix.
        command += ["--include=*/", f"--include=*_{name}/***", "--exclude=*"]
    else:
        command += ["--exclude=/rebuild_logs/", "--exclude=/conformer/"]
        for run_name in _organized_complete_runs(
            output_root, destination, studies_root=studies_root
        ):
            command.append(f"--exclude=/{run_name}/")
    command += [f"{HOST}:{remote_root}/", f"{destination}/"]
    subprocess.run(command, check=True)
    print(f"pulled into {destination}")


def check() -> None:
    """Everything a submission depends on, in the order it would fail."""
    print(remote("hostname").strip(), "reachable")
    venv = f"{STORAGE}/.venv/bin/python"
    print("storage venv:", remote(f"test -x {venv} && echo present || echo MISSING").strip())
    revision = _git("rev-parse", "HEAD").strip()
    staged = "yes" if _release_exists(revision) else "no"
    print(f"HEAD {revision[:12]} staged: {staged}")
    current = remote(f"readlink {shlex.quote(STORAGE + '/current')} 2>/dev/null || true").strip()
    print("current release:", current or "(none)")
    print(
        "default lane:",
        f"{DEFAULT_WALLTIME} -> {DEFAULT_QUEUE} (default router; the training lane)",
    )
    print("queue depths:", "python -m _david.code.metacentrum.queues")
    print(queue_status() or "queue: nothing of yours is queued")


def watch(interval: int, lines: int, job: str | None) -> None:
    """Run the read-only monitor on the login node, where qstat and node ssh exist."""
    arguments = ["--lines", str(lines)]
    if job:
        arguments += ["--job", job]
    if interval:
        arguments += ["--watch", str(interval)]
    _monitor(arguments, interactive=bool(interval))


def table(job: str | None) -> None:
    """One row per job, with the epoch it is on: ``submit table``.

    The local ``monitor.py`` is streamed over stdin rather than read from
    ``$STORAGE/current``: a one-shot view must show the code you are reading, and after a
    commit the staged release is older than the tree (``sync`` even refuses while the tree
    is dirty). ``watch`` keeps using the staged copy, because a live loop should survive a
    broken local tree.
    """
    arguments = ["--table"]
    if job:
        arguments += ["--job", job]
    script = (PROJECT_ROOT / PACKAGE / "metacentrum" / "monitor.py").read_bytes()
    command = " ".join(
        shlex.quote(part)
        for part in [f"{STORAGE}/.venv/bin/python", "-", "--user", USER, *arguments]
    )
    raise SystemExit(subprocess.run(["ssh", HOST, command], input=script).returncode)


def _monitor(arguments: list[str], interactive: bool = False) -> None:
    script = f"{STORAGE}/current/{PACKAGE}/metacentrum/monitor.py"
    python = f"{STORAGE}/.venv/bin/python"
    command = " ".join(
        shlex.quote(part) for part in [python, script, "--user", USER, *arguments]
    )
    ssh = ["ssh", "-t"] if interactive else ["ssh"]
    raise SystemExit(subprocess.run([*ssh, HOST, command]).returncode)


def _resource_flags(parser: argparse.ArgumentParser) -> None:
    """Flags a PBS job reads the same way whether it trains or rebuilds."""
    parser.add_argument("--ncpus", type=int, default=Job.ncpus)
    parser.add_argument(
        "--mem",
        type=int,
        default=Job.mem_gb,
        help=f"GB; default {Job.mem_gb}, which places ~3x faster than 64 GB. The job "
        "derives its scoring workers from this number and the run's conformer budget, so "
        "a smaller request only makes epochs slower",
    )
    parser.add_argument("--scratch", type=int, default=Job.scratch_gb, help="GB")
    parser.add_argument(
        "--walltime",
        default=Job.walltime,
        help="compute budget, not a queue knob: it is what routes the queue",
    )
    parser.add_argument("--queue", default=None, help="only when you know you need one")
    parser.add_argument(
        "--revision",
        default=None,
        help="stage this commit instead of HEAD (a rerun of a known-good release)",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="use --revision exactly as staged; never archive or upload",
    )


def stale_runs() -> list[str]:
    """Runs on storage that hold checkpoints but never wrote a stop arm.

    That shape means the walltime killed the job during final scoring, which is the one
    failure a rebuild fixes: the policy is in ``models/``, only the arm table is missing.
    """
    script = (
        f"cd {shlex.quote(STORAGE + '/_david/output')} 2>/dev/null || exit 0\n"
        'for d in */; do d=${d%/}; '
        '[ -f "$d/manifest.json" ] && [ -d "$d/models" ] || continue; '
        '[ -f "$d/final_desired_ratio_at_stop.tsv" ] && continue; '
        'echo "$d"; done'
    )
    return [line.strip() for line in remote(script).splitlines() if line.strip()]


def slices(items: list[str], jobs: int) -> list[tuple[str, ...]]:
    """``jobs`` contiguous groups of nearly equal size; never more groups than items."""
    jobs = max(1, min(jobs, len(items)))
    base, extra = divmod(len(items), jobs)
    groups, start = [], 0
    for index in range(jobs):
        size = base + (1 if index < extra else 0)
        groups.append(tuple(items[start : start + size]))
        start += size
    return groups


def rebuild_runs(args: argparse.Namespace) -> int:
    """Plan, then queue, rebuild jobs for runs that never wrote their stop arm."""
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
    print(
        f"{len(runs)} run(s) missing a stop arm -> {len(groups)} job(s), "
        f"{args.ncpus} cpus / {args.mem} GB / {args.walltime} each"
    )
    for index, group in enumerate(groups, 1):
        print(f"  {args.prefix}{index:<3} {len(group):>2} run(s)  {' '.join(group)}")
    if args.dry_run:
        print("\nnothing submitted. Drop --dry-run to queue these.")
        return 0

    if args.no_sync:
        if not args.revision:
            raise SystemExit("--no-sync needs --revision: it never guesses which release")
        revision = args.revision
    else:
        revision = sync(args.revision)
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
            no_sync=True,  # staged once, above: every job of the batch uses that release
        )
    print(f"\nqueued {len(groups)} rebuild job(s) over {len(runs)} run(s)")
    return 0


def _forward_health_args(args: argparse.Namespace) -> list[str]:
    """Build CLI argv for :func:`_david.code.analysis.health.main` from parsed flags."""
    forwarded: list[str] = []
    for flag, attr in (("--root", "root"), ("--out", "out"), ("--since", "since")):
        value = getattr(args, attr, None)
        if value is not None:
            forwarded.extend([flag, str(value)])
    for flag, attr in (
        ("--remote", "remote"),
        ("--fix-reports", "fix_reports"),
        ("--no-cache", "no_cache"),
        ("--json", "json"),
    ):
        if getattr(args, attr, False):
            forwarded.append(flag)
    return forwarded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("sync")
    sub.add_parser("status")

    memory = sub.add_parser(
        "memreport",
        help="requested vs peak memory of finished jobs, against the worker budget",
    )
    memory.add_argument(
        "--last", type=int, default=20, help="how many finished jobs to read (default 20)"
    )
    memory.add_argument("--json", action="store_true", help="machine-readable output")

    health_p = sub.add_parser(
        "health",
        help="audit runs (models, eval TSVs, figures/reports) and emit remediation report",
    )
    health_p.add_argument("--root", type=Path, default=None, help="override output root directory")
    health_p.add_argument("--out", type=Path, default=None, help="override health_report.{md,tsv} output dir")
    health_p.add_argument("--since", default=None, metavar="YYYYMMDD", help="only audit runs on/after date")
    health_p.add_argument("--remote", action="store_true", help="cross-check MetaCentrum queue and storage")
    health_p.add_argument("--fix-reports", action="store_true", help="regenerate missing figures/reports locally")
    health_p.add_argument("--no-cache", action="store_true", help="bypass cache_stats/health.json")
    health_p.add_argument("--json", action="store_true", help="machine-readable output")

    run = sub.add_parser("submit", help="stage a release and queue one job")
    run.add_argument("--name", required=True, help="PBS job name and the run's tag")
    _resource_flags(run)
    run.add_argument(
        "deltas",
        nargs="*",
        metavar="NAME=VALUE",
        help="Config overrides, each forwarded as `--set NAME=VALUE`",
    )

    abl = sub.add_parser(
        "ablation",
        help="stage a release and queue a conformer-protocol ablation job",
    )
    abl.add_argument("--name", required=True, help="PBS job name and output directory tag")
    _resource_flags(abl)
    abl.add_argument(
        "deltas",
        nargs="*",
        metavar="NAME=VALUE",
        help="AblationConfig overrides, each forwarded as `--set NAME=VALUE`",
    )

    rebuild = sub.add_parser(
        "rebuild",
        help="complete the arms of runs a walltime kill left unfinished",
    )
    rebuild.add_argument(
        "--all", action="store_true", help="every stale run on storage (needs check)"
    )
    rebuild.add_argument(
        "--runs", nargs="*", default=[], metavar="RUN", help="run directories to rebuild"
    )
    rebuild.add_argument(
        "--jobs", type=int, default=4, help="how many PBS jobs to spread the runs over"
    )
    rebuild.add_argument(
        "--prefix", default="rebuild_", help="job names are <prefix><n> (default rebuild_)"
    )
    rebuild.add_argument(
        "--dry-run", action="store_true", help="print the grouping, then stop"
    )
    _resource_flags(rebuild)

    status = sub.add_parser("watch", help="live epochs of running jobs")
    status.add_argument("-i", "--interval", type=int, default=0, help="refresh every N seconds")
    status.add_argument("-n", "--lines", type=int, default=5, help="epoch rows per job")
    status.add_argument("--job", default=None, help="only this job id or name")

    board = sub.add_parser(
        "table",
        help="one row per job: state, queue, elapsed, live epoch, rate, ETA, request, node",
    )
    board.add_argument("--job", default=None, help="only this job id or name")

    log = sub.add_parser("logs")
    log.add_argument("name")
    log.add_argument("-n", "--lines", type=int, default=60)
    log.add_argument("-f", "--follow", action="store_true")

    sub.add_parser("cancel", help="qdel by job id or name").add_argument(
        "targets", nargs="+"
    )
    sub.add_parser("pull").add_argument(
        "--name", default=None, help="one run tag instead of all"
    )

    args = parser.parse_args(argv)
    if args.command == "check":
        check()
    elif args.command == "sync":
        sync()
    elif args.command == "status":
        print(queue_status() or "nothing of yours is queued")
    elif args.command == "memreport":
        from _david.code.metacentrum import memreport

        print(memreport.report(args.last, args.json))
    elif args.command == "health":
        from _david.code.analysis import health

        return health.main(_forward_health_args(args))
    elif args.command == "rebuild":
        return rebuild_runs(args)
    elif args.command == "submit":
        validate_deltas(args.deltas)
        validate_resources(
            args.ncpus, args.mem, args.scratch, args.walltime, args.queue
        )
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
            no_sync=args.no_sync,
        )
    elif args.command == "ablation":
        validate_ablation_deltas(args.deltas)
        validate_resources(
            args.ncpus, args.mem, args.scratch, args.walltime, args.queue
        )
        submit(
            Job(
                name=args.name,
                mode="ablation",
                args=tuple(part for delta in args.deltas for part in ("--set", delta)),
                ncpus=args.ncpus,
                mem_gb=args.mem,
                scratch_gb=args.scratch,
                walltime=args.walltime,
                queue=args.queue,
            ),
            revision=args.revision,
            no_sync=args.no_sync,
        )
    elif args.command == "watch":
        watch(args.interval, args.lines, args.job)
    elif args.command == "table":
        table(args.job)
    elif args.command == "logs":
        logs(args.name, args.lines, args.follow)
    elif args.command == "cancel":
        cancelled = cancel(args.targets)
        if cancelled:
            print("cancelled " + " ".join(cancelled))
    elif args.command == "pull":
        pull(args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
