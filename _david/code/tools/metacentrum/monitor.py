#!/usr/bin/env python3
"""Live epoch monitor and shared PBS parser for DrugEx jobs on MetaCentrum.

Stdlib-only and read-only: streamed to or executed on the login node without importing
the DrugEx package.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

SENTINEL = "@@@DRUGEX@@@"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-T"]
FIT_NAME = "rl_fit.tsv"
PBS_LOG_LINES = 12
STALE_EPOCH_SECONDS = 1800
PROBE_WORKERS = 8

#: Post-training tail for one 5,000-molecule stop arm (no in-job figures).
TAIL_MINUTES = 12.0
TAIL_REFERENCE_N = 5000

QUEUES = ("q_4h", "q_1d", "q_2d", "q_4d", "q_1w")
QUEUE_ROLE = {
    "q_4h": "probe/inspection only -- NOT for training",
    "q_1d": "DEFAULT -- standard training run (24 h)",
    "q_2d": "large n_samples=5k/10k or ep=150 runs (48 h)",
    "q_4d": "extended training runs (96 h)",
    "q_1w": "week-long runs (168 h)",
}
_MEM_UNIT_GB: dict[str, float] = {
    "": 1.0,
    "b": 1.0 / (1024**3),
    "kb": 1.0 / (1024**2),
    "mb": 1.0 / 1024,
    "gb": 1.0,
    "tb": 1024.0,
}


def run(argv: list[str], timeout: int = 30) -> str:
    """Return stdout of ``argv`` (empty on failure)."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout


def _run_probe_ssh(argv: list[str], timeout: int = 30) -> tuple[str, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", f"ssh timed out after {timeout}s"
    except OSError as exc:
        return "", str(exc)
    if proc.returncode != 0 and not proc.stdout.strip():
        err = (proc.stderr or "").strip().splitlines()
        return "", err[-1] if err else f"ssh exited {proc.returncode}"
    return proc.stdout, ""


@dataclass
class Job:
    job_id: str
    short_id: str
    name: str
    state: str
    queue: str
    node: str
    elapsed: int | None
    limit: int | None
    comment: str = ""
    ncpus: int | None = None
    memory_gb: int | None = None
    scratch_dir: str = ""
    user: str = ""
    cpu_pct: int | None = None
    cput: int | None = None


@dataclass(frozen=True)
class QueueDepth:
    name: str
    running: int
    queued: int
    held: int
    total: int
    max_walltime: str

    @property
    def pressure(self) -> float | None:
        return self.queued / self.running if self.running else None


def parse_walltime(value: str) -> int | None:
    """``HH:MM:SS`` (PBS) to seconds; ``None`` when unset or malformed."""
    parts = value.strip().split(":")
    if not parts or len(parts) > 3:
        return None
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        return None
    while len(numbers) < 3:
        numbers.insert(0, 0)
    hours, minutes, seconds = numbers
    return hours * 3600 + minutes * 60 + seconds


def _parse_kv_blocks(text: str, header_prefix: str, id_key: str) -> list[dict[str, str]]:
    """Parse PBS ``<Header>: <id>`` blocks with indented ``Key = Value`` continuations."""
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    last_key: str | None = None
    for line in text.splitlines():
        if line.startswith(header_prefix):
            if current:
                blocks.append(current)
            current = {id_key: line.split(":", 1)[1].strip()}
            last_key = None
        elif current:
            if last_key and line.startswith("\t"):
                current[last_key] += line[1:].rstrip()
                continue
            match = re.match(r"\s+([A-Za-z_][\w.\-]*)\s*=\s*(.*)$", line)
            if match:
                last_key = match.group(1)
                current[last_key] = match.group(2).strip()
    if current:
        blocks.append(current)
    return blocks


def _as_int(value: str | None) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _memory_gb(value: str) -> int | None:
    match = re.match(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)", value or "")
    if not match:
        return None
    scale = _MEM_UNIT_GB.get(match.group(2).lower())
    return round(float(match.group(1)) * scale) if scale is not None else None


def _node_name(fields: dict[str, str]) -> str:
    for key in ("exec_host2", "exec_host"):
        raw = fields.get(key, "").strip()
        if raw:
            return raw.split("/")[0].split(":")[0].strip()
    return "unknown"


def _scratch_dir(fields: dict[str, str]) -> str:
    match = re.search(r"(?:^|,)SCRATCHDIR=([^,]+)", fields.get("Variable_List", ""))
    return match.group(1).strip() if match else ""


def parse_qstat_full(text: str) -> list[Job]:
    """Parse long-format ``qstat -f`` blocks into :class:`Job` records."""
    jobs: list[Job] = []
    for fields in _parse_kv_blocks(text, "Job Id:", "Job_Id"):
        job_id = fields.get("Job_Id", "")
        if not job_id:
            continue
        owner = fields.get("Job_Owner", "").strip().split("@", 1)[0]
        jobs.append(
            Job(
                job_id=job_id,
                short_id=job_id.split(".")[0],
                name=fields.get("Job_Name", "?"),
                state=fields.get("job_state", "?"),
                queue=fields.get("queue", ""),
                node=_node_name(fields),
                elapsed=parse_walltime(fields.get("resources_used.walltime", "")),
                limit=parse_walltime(fields.get("Resource_List.walltime", "")),
                comment=fields.get("comment", ""),
                ncpus=_as_int(fields.get("Resource_List.ncpus") or fields.get("NCPUS")),
                memory_gb=_memory_gb(fields.get("Resource_List.mem", "")),
                scratch_dir=_scratch_dir(fields),
                user=owner,
                cpu_pct=_as_int(fields.get("resources_used.cpupercent")),
                cput=parse_walltime(fields.get("resources_used.cput", "")),
            )
        )
    return jobs


def parse_queues(text: str) -> list[QueueDepth]:
    """Parse long-format ``qstat -Qf`` blocks into :class:`QueueDepth` records."""
    depths: list[QueueDepth] = []
    for fields in _parse_kv_blocks(text, "Queue:", "Queue"):
        states: dict[str, int] = {}
        for token in fields.get("state_count", "").split():
            key, sep, num = token.partition(":")
            if sep and num.isdigit():
                states[key] = int(num)
        total = _as_int(fields.get("total_jobs")) or sum(states.values())
        depths.append(
            QueueDepth(
                name=fields.get("Queue", "?"),
                running=states.get("Running", 0),
                queued=states.get("Queued", 0),
                held=states.get("Held", 0),
                total=total,
                max_walltime=fields.get("resources_max.walltime", "?"),
            )
        )
    return depths


def format_queues(depths: list[QueueDepth], default_queue: str = "q_1d") -> str:
    by_name = {d.name: d for d in depths}
    selected = [
        by_name.get(q, QueueDepth(q, 0, 0, 0, 0, "MISSING")) for q in QUEUES
    ]
    lines = [
        f"{'QUEUE':<7} {'RUNNING':>8} {'QUEUED':>7} {'HELD':>5} {'TOTAL':>7} "
        f"{'MAX WALLTIME':>12} {'QUEUED/RUNNING':>14}"
    ]
    for entry in selected:
        pressure = "n/a" if entry.pressure is None else f"{entry.pressure:.1f}x"
        lines.append(
            f"{entry.name:<7} {entry.running:>8} {entry.queued:>7} {entry.held:>5} "
            f"{entry.total:>7} {entry.max_walltime:>12} {pressure:>14}"
        )
    lines.append("")
    for name in QUEUES:
        marker = "  <-- default" if name == default_queue else ""
        lines.append(f"{name:<6} {QUEUE_ROLE[name]}{marker}")
    return "\n".join(lines)


def queue_snapshot(user: str) -> list[Job]:
    ids = run(["qselect", "-u", user]).split()
    return parse_qstat_full(run(["qstat", "-f", *ids])) if ids else []


def probe_node(
    node: str, short_id: str, lines: int, *, scratch_dir: str = "", user: str = ""
) -> dict[str, object]:
    if not node or node == "unknown":
        return {}
    if user and re.fullmatch(r"[A-Za-z0-9_.-]+", user):
        globs = (
            f"/scratch*/job_{short_id}* "
            f"/scratch*/{user}/job_{short_id}* "
            f"/scratch*/*/{user}/job_{short_id}*"
        )
    else:
        globs = f"/scratch*/job_{short_id}* /scratch*/*/job_{short_id}* /scratch*/*/*/job_{short_id}*"
    hint = scratch_dir.replace("'", "'\"'\"'") if scratch_dir else ""
    script = f"""
set +e
S=""
HINT='{hint}'
if [ -n "$HINT" ] && [ -d "$HINT" ]; then
    S="$HINT"
else
    for d in {globs}; do
        if [ -d "$d" ]; then S="$d"; break; fi
    done
fi
echo "SCRATCH=$S"
[ -n "$S" ] || exit 0
R=$(ls -td "$S"/output/*/ 2>/dev/null | head -1)
echo "RUN=$R"
[ -n "$R" ] || exit 0
F="${{R}}{FIT_NAME}"
echo "FIT=$F"
if [ -f "$F" ]; then
    echo "COUNT=$(wc -l < "$F")"
    echo "MTIME=$(stat -c %Y "$F" 2>/dev/null)"
    echo "HEADER<<{SENTINEL}"
    head -1 "$F"
    echo "{SENTINEL}"
    echo "ROWS<<{SENTINEL}"
    tail -n {lines} "$F"
    echo "{SENTINEL}"
fi
M="${{R}}manifest.json"
if [ -f "$M" ]; then
    echo "EPOCHS=$(grep -m1 '"epochs"' "$M" | tr -dc '0-9')"
    echo "STATE=$(grep -m1 '"state"' "$M" | cut -d'"' -f4)"
fi
echo "PRIOR=$(stat -c %Y "${{R}}"prior.tsv 2>/dev/null)"
echo "FINAL=$(grep -m1 '"n_final"' "${{R}}"config.json 2>/dev/null | tr -dc '0-9')"
"""
    stdout, err = _run_probe_ssh(["ssh", *SSH_OPTS, node, script])
    return {"probe_error": err} if err else parse_probe(stdout)


def parse_probe(text: str) -> dict[str, object]:
    result: dict[str, object] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.endswith(f"<<{SENTINEL}"):
            key = line[: -len(f"<<{SENTINEL}")].strip()
            index += 1
            chunk: list[str] = []
            while index < len(lines) and lines[index].strip() != SENTINEL:
                chunk.append(lines[index])
                index += 1
            result[key.lower()] = chunk
        elif "=" in line:
            key, value = line.split("=", 1)
            result[key.strip().lower()] = value.strip()
        index += 1
    return result


def human_seconds(value: float | int | None) -> str:
    if value is None or int(value) < 0:
        return "?"
    hours, rest = divmod(int(value), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def pbs_log_tail(name: str, lines: int, short_id: str | None = None) -> tuple[str, str]:
    pattern = f"{name}.o{short_id}*" if short_id else f"{name}.o*"
    candidates = list(Path.home().glob(pattern))
    if not candidates:
        return "", ""
    path = max(candidates, key=lambda p: p.stat().st_mtime)
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            tail = handle.readlines()[-lines:]
    except OSError:
        return str(path), ""
    return str(path), "".join(tail).rstrip()


def tail_seconds(n_final: int | None) -> float:
    if not isinstance(n_final, int) or n_final <= 0:
        return TAIL_MINUTES * 60.0
    return TAIL_MINUTES * 60.0 * n_final / TAIL_REFERENCE_N


def head_seconds(job: Job, prior_mtime: object, now: float) -> float | None:
    if not job.elapsed:
        return None
    try:
        written = float(str(prior_mtime))
    except (TypeError, ValueError):
        return None
    return max(written - (now - job.elapsed), 0.0)


def job_report(job: Job, lines: int) -> dict[str, object]:
    probe = (
        probe_node(job.node, job.short_id, lines, scratch_dir=job.scratch_dir, user=job.user)
        if job.state == "R"
        else {}
    )
    now = time.time()
    report: dict[str, object] = {
        "id": job.short_id,
        "name": job.name,
        "state": job.state,
        "queue": job.queue,
        "node": job.node,
        "elapsed_s": job.elapsed,
        "limit_s": job.limit,
        "cpu_pct": job.cpu_pct,
        "cput_s": job.cput,
        "comment": job.comment,
        "run_dir": probe.get("run", ""),
        "scratch": probe.get("scratch", ""),
    }
    if probe.get("probe_error"):
        report["probe_error"] = probe["probe_error"]
    rows = probe.get("rows")
    if isinstance(rows, list) and rows:
        header = probe.get("header")
        report["header"] = header[0] if isinstance(header, list) and header else ""
        report["rows"] = rows
        done = max((_as_int(probe.get("count")) or 0) - 1, 0)
        report["epochs_done"] = done
        try:
            report["last_epoch_age_s"] = max(now - float(str(probe.get("mtime"))), 0)
        except (TypeError, ValueError):
            report["last_epoch_age_s"] = None
        target = str(probe.get("epochs") or "").strip()
        target_epochs = int(target) if target.isdigit() else None
        report["epochs_target"] = target_epochs
        report["manifest_state"] = probe.get("state", "")
        report["n_final"] = _as_int(probe.get("final"))
        head = head_seconds(job, probe.get("prior"), now)
        report["head_s"] = head
        if job.elapsed and done:
            working = job.elapsed - head if head is not None else job.elapsed
            per_epoch = max(working, 0.0) / done
            report["sec_per_epoch"] = per_epoch
            if target_epochs and done >= 2:
                report["eta_s"] = max(target_epochs - done, 0) * per_epoch + tail_seconds(
                    report["n_final"]
                )
    elif job.state == "R":
        path, tail = pbs_log_tail(job.name, PBS_LOG_LINES, job.short_id)
        report["pbs_log"] = path
        report["log_tail"] = tail
    return report


def probe_all(jobs: list[Job], lines: int = 0) -> list[dict[str, object]]:
    running = [job for job in jobs if job.state == "R"]
    probes: dict[str, dict[str, object]] = {}
    if running:
        with concurrent.futures.ThreadPoolExecutor(max_workers=PROBE_WORKERS) as pool:
            futures = {job.short_id: pool.submit(job_report, job, lines) for job in running}
            probes = {key: future.result() for key, future in futures.items()}
    return [probes[job.short_id] if job.state == "R" else job_report(job, lines) for job in jobs]


def _rate(seconds: object) -> str:
    if not isinstance(seconds, (int, float)) or seconds <= 0:
        return "-"
    minutes = seconds / 60
    return f"{minutes:.0f}m" if minutes < 100 else f"{minutes / 60:.1f}h"


def _epoch_cell(report: dict[str, object]) -> str:
    done = report.get("epochs_done")
    return f"{done}/{report.get('epochs_target') or '?'}" if isinstance(done, int) else "-"


def _eta_cell(job: Job, report: dict[str, object]) -> str:
    eta, elapsed, limit = report.get("eta_s"), job.elapsed, job.limit
    if not isinstance(eta, (int, float)):
        return "-"
    if elapsed and limit and eta > limit - elapsed:
        return f"!{human_seconds(eta)}"
    return human_seconds(eta)


def _cpu_cell(job: Job) -> str:
    if job.state != "R" or job.cpu_pct is None:
        return "-"
    return f"{job.cpu_pct}%"


def table_rows(jobs: list[Job], reports: list[dict[str, object]]) -> list[str]:
    by_id = {report["id"]: report for report in reports}
    ordered = sorted(jobs, key=lambda job: (job.state != "R", job.name))
    width = max([len(job.name) for job in ordered] + [4])
    rows = [
        f"{'NAME':<{width}} {'QUEUE':<6} {'ELAPSED':>10} {'CPU%':>6} {'EPOCH':>7} {'RATE':>5} {'ETA':>10}"
    ]
    for job in ordered:
        report = by_id.get(job.short_id, {})
        rows.append(
            f"{job.name:<{width}} {job.queue:<6} {human_seconds(job.elapsed):>10} "
            f"{_cpu_cell(job):>6} {_epoch_cell(report):>7} {_rate(report.get('sec_per_epoch')):>5} "
            f"{_eta_cell(job, report):>10}"
        )
    return rows


def print_table(jobs: list[Job], reports: list[dict[str, object]]) -> None:
    print(
        f" METACENTRUM  {time.strftime('%Y-%m-%d %H:%M:%S')}   "
        f"{sum(job.state == 'R' for job in jobs)} running, "
        f"{sum(job.state != 'R' for job in jobs)} queued"
    )
    if not jobs:
        print("\n nothing of yours is queued or running")
        return
    print()
    for row in table_rows(jobs, reports):
        print(f" {row}")

    by_id = {report["id"]: report for report in reports}
    overrun, stale, unreachable, queued = [], [], [], []
    has_eta = False
    for job in jobs:
        report = by_id.get(job.short_id, {})
        if isinstance(report.get("eta_s"), (int, float)):
            has_eta = True
        if job.state == "R":
            if _eta_cell(job, report).startswith("!"):
                overrun.append(job.name)
            age = report.get("last_epoch_age_s")
            if isinstance(age, (int, float)) and age > STALE_EPOCH_SECONDS:
                stale.append(f"{job.name} {age / 60:.0f}m")
            if err := report.get("probe_error"):
                unreachable.append(f"{job.name} ({job.node}: {err})")
        elif job.comment:
            queued.append(f"{job.name}: {job.comment}")

    print()
    if overrun:
        print(f" ! ETA overruns walltime left ({len(overrun)}): {', '.join(overrun)}")
    if stale:
        print(f" no new epoch for 30+ min: {', '.join(stale)}")
    if len(unreachable) > 2:
        sample = unreachable[0].split("(", 1)[-1].rstrip(")")
        print(
            f" compute-node SSH unreachable on {len(unreachable)} running jobs ({sample}); "
            "CPU% above is read live from qstat"
        )
    else:
        for line in unreachable:
            print(f" unreachable {line}")
    for line in queued:
        print(f" queued {line}")
    if has_eta:
        print(
            f" ETA = epochs left at RATE + {TAIL_MINUTES:.0f} min tail "
            f"(1 stop arm at n_final={TAIL_REFERENCE_N})"
        )


def print_human(jobs: list[Job], reports: list[dict[str, object]]) -> None:
    print("=" * 78)
    print(f" METACENTRUM LIVE MONITOR   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)
    queued = [job for job in jobs if job.state != "R"]
    running = [job for job in jobs if job.state == "R"]
    if queued:
        print(f"\nQueued / held ({len(queued)}):")
        for job in queued:
            comment = f"  -- {job.comment}" if job.comment else ""
            print(f"  {job.short_id:<12} {job.state:<2} {job.queue:<10} {job.name}{comment}")
    if not running:
        print("\nNothing running.\n" + "=" * 78)
        return
    by_id = {report["id"]: report for report in reports}
    print(f"\nRunning ({len(running)}):")
    for job in running:
        report = by_id.get(job.short_id, {})
        print(f"\n>>> {job.short_id}  {job.name}  [{job.queue}]  node {job.node}")
        cpu_note = (
            f"  cpu {job.cpu_pct}% (cput {human_seconds(job.cput)})"
            if job.cpu_pct is not None
            else ""
        )
        print(f"    walltime {human_seconds(job.elapsed)} / {human_seconds(job.limit)}{cpu_note}")
        rows = report.get("rows")
        if isinstance(rows, list) and rows:
            done = int(report.get("epochs_done") or 0)
            target = report.get("epochs_target")
            print(f"    epoch {done}/{target or '?'}")
            if header := report.get("header"):
                print(f"    {header}")
            for row in rows:
                print(f"    {row}")
        elif run_dir := report.get("run_dir"):
            print(f"    scratch run dir: {run_dir} (setup still running)")
        elif err := report.get("probe_error"):
            print(f"    (node probe failed: {err})")
        elif tail := report.get("log_tail"):
            for line in str(tail).splitlines()[-PBS_LOG_LINES:]:
                print(f"    {line}")
    print("\n" + "=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live DrugEx epoch monitor on MetaCentrum.")
    parser.add_argument("--user", default=os.environ.get("USER", "kolardavidcz"))
    parser.add_argument("--job", default=None, help="only this job id or name")
    parser.add_argument("--lines", type=int, default=5)
    parser.add_argument("--watch", type=int, default=0, help="refresh every N seconds")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args(argv)

    if shutil.which("qstat") is None:
        print("qstat not found. Run this on a MetaCentrum login node (ssh meta).", file=sys.stderr)
        return 2

    try:
        while True:
            jobs = queue_snapshot(args.user)
            if args.job:
                wanted = args.job.split(".")[0]
                jobs = [job for job in jobs if job.short_id == wanted or job.name == args.job]
            reports = probe_all(jobs, args.lines)
            if args.json:
                print(
                    json.dumps(
                        {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "user": args.user, "jobs": reports},
                        indent=2,
                    )
                )
            else:
                if args.watch and sys.stdout.isatty():
                    print("\033[2J\033[H", end="")
                (print_table if args.table else print_human)(jobs, reports)
            if not args.watch:
                return 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
