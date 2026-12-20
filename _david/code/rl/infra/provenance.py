"""Run provenance fingerprinting, atomic writes, manifest state, and arm-completeness checks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
from importlib import import_module
from pathlib import Path

import pandas as pd

KERNEL_FILES = (
    "drugex/training/scorers/rocs_rdkit.py",
    "drugex/training/scorers/conformer_generators.py",
    "drugex/training/scorers/properties.py",
    "drugex/training/rewards.py",
)
LIBRARIES = (
    ("rdkit", "rdkit.rdBase", "rdkitVersion"),
    ("torch", "torch", "__version__"),
    ("numpy", "numpy", "__version__"),
    ("pandas", "pandas", "__version__"),
)
RL_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STOP_ARM = "desired_ratio_at_stop"
ARTIFACTS = {
    "prior.tsv": "Scored pre-training baseline",
    f"final_{STOP_ARM}.tsv": "Samples from the policy at the epoch training stopped",
    "rl_fit.tsv": "Per-epoch training diagnostics",
    "rl_smiles.tsv": "Scored held-out evaluation samples by epoch",
    "rl_train_smiles.tsv": "Every molecule generated and scored during training epochs (FAIR)",
    "eval_probes": "Per-epoch pure-agent eval probe SMILES (Taylor-Butina diversity)",
    "reference.sdf": "Reference conformer bank",
    "config.json": "Resolved configuration and final summary",
    f"models/{STOP_ARM}.pkg": "Policy checkpoint saved at stop",
    "models/best_desired_ratio.pkg": "Peak-desired_ratio policy checkpoint (recovery safeguard)",
}
TRACKED_ENV = (
    "DRUGEX_MP_CONTEXT",
    "DRUGEX_SCORE_NJOBS",
    "DRUGEX_SCORE_MOL_TIMEOUT",
    "DRUGEX_PRIOR_CACHE",
    "DRUGEX_SOURCE_REVISION",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PBS_JOBID",
    "SCRATCHDIR",
)
_NON_RUN_DIRS = frozenset(
    {"conformer", "rebuild_logs", "figures", "models", "cache_stats", "raw_data", "eval_probes"}
)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write ``text`` atomically via a PID-scoped sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(text, encoding=encoding)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def digest(path: Path) -> str | None:
    """Hex SHA-256 of ``path``, or ``None`` if absent."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def source_digests(package: Path = RL_PACKAGE_ROOT) -> dict[str, str]:
    """SHA-256 of every ``.py`` file inside the RL core ``package``."""
    return {
        str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob("*.py"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def kernel_fingerprint(root: Path) -> dict[str, str]:
    """SHA-256 of upstream DrugEx modules that can directly affect molecule scores."""
    return {rel: digest(root / rel) or "missing" for rel in KERNEL_FILES}


def _git(root: Path, *args: str) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def source_revision(root: Path) -> dict[str, object]:
    """Current git commit (or staged release env var) for ``root``."""
    if declared := os.environ.get("DRUGEX_SOURCE_REVISION"):
        return {"revision": declared, "source": "DRUGEX_SOURCE_REVISION", "dirty": None}
    rev = _git(root, "rev-parse", "HEAD")
    if rev is None:
        return {"revision": None, "source": "unavailable", "dirty": None}
    return {
        "revision": rev,
        "source": "git",
        "dirty": bool(_git(root, "status", "--porcelain", "-uno")),
    }


def imported_drugex() -> str | None:
    """Resolved package directory of the imported ``drugex`` module."""
    import drugex

    return str(Path(drugex.__file__).resolve().parent)


def describe(root: Path) -> dict[str, object]:
    """Snapshot host, library versions, git/release revision, and RL core source digests."""
    versions = {"python": platform.python_version()} | {
        name: str(getattr(import_module(mod), attr)) for name, mod, attr in LIBRARIES
    }
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "versions": versions,
        "source": source_revision(root),
        "kernel_sha256": kernel_fingerprint(root),
        "drugex_imported_from": imported_drugex(),
        "kernel_hashed_from": str(root),
        "source_sha256": source_digests(RL_PACKAGE_ROOT),
        "determinism": "Seeded RNGs; deterministic GPU kernels are not enforced",
        "environment": {name: os.environ.get(name) for name in TRACKED_ENV},
    }


def iter_run_dirs(root: Path, *, include_archive: bool = False) -> list[Path]:
    """Return every run directory (holding ``manifest.json``) anywhere under ``root``.

    Excludes ``archive/`` subdirectories by default so active analysis stays pure-ETKDGv3;
    pass ``include_archive=True`` to include archived legacy/MMFF94s runs.
    """
    found: list[Path] = []
    if not root.is_dir():
        return found

    def _walk(directory: Path) -> None:
        if (directory / "manifest.json").is_file():
            found.append(directory)
            return
        for child in sorted(directory.iterdir()):
            if (
                not child.is_dir()
                or child.name.startswith(".")
                or child.name in _NON_RUN_DIRS
                or (not include_archive and child.name == "archive")
            ):
                continue
            _walk(child)

    _walk(root)
    return sorted(found, key=lambda p: (p.name, str(p)))


def arm_is_complete(path: Path, n: int) -> bool:
    """Whether ``path`` holds ``n`` non-truncated arm rows."""
    try:
        table = pd.read_csv(path, sep="\t")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
    required = {"SMILES", "Canonical", "Valid", "Desired", "SA_raw"}
    return (
        len(table) == n
        and required.issubset(table.columns)
        and not table[["Valid", "Desired", "SA_raw"]].isna().any().any()
    )


def recorded_arm_size(run_dir: Path, name: str = STOP_ARM) -> int | None:
    """Return the ``n`` recorded for ``name`` in ``manifest.json``, if present."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    arm = (manifest.get("arms") or {}).get(name)
    size = arm.get("n") if isinstance(arm, dict) else None
    return size if isinstance(size, int) and size > 0 else None


def stop_arm_complete(run_dir: Path, n_final: int) -> bool:
    """Whether the run's stop arm TSV exists with all expected rows."""
    expected = recorded_arm_size(run_dir, STOP_ARM) or n_final
    return arm_is_complete(run_dir / f"final_{STOP_ARM}.tsv", expected)


class Manifest:
    """Run state on disk, rewritten atomically after every stage."""

    def __init__(self, path: Path, **fields: object) -> None:
        self.path = path
        self.data: dict[str, object] = {"state": "running", **fields}
        self.update()

    def update(self, **fields: object) -> None:
        """Merge ``fields`` into the manifest and persist atomically."""
        self.data.update(fields)
        atomic_write_text(self.path, json.dumps(self.data, indent=2, default=str) + "\n")
