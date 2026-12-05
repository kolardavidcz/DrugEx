"""One 3D shape-guided DrugEx RL run: ``python -m _david.code.rl [--set k=v ...] [--tag name]``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import random
import shutil
import signal
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from _david.code.rl.config import (
    PROJECT_ROOT,
    ROCS_PUBLISHED_MAX,
    Config,
    parse_dataclass_overrides,
)
from _david.code.rl.conformers import FORCE_FIELD, build_reference
from _david.code.rl.objectives import (
    build_environment,
    build_scorers,
    calibrate_thresholds,
    mark_desired,
    reward_scheme,
    scorer_keys,
    thresholds_from_scores,
)
from _david.code.rl.parallel import (
    check_pool,
    components,
    read_sdf,
    serial_run_refusal,
    use_double_precision_pickling,
)
from _david.code.rl.prior_cache import (
    canonical_and_sa,
    is_prior_cache_enabled,
    load_prior_bundle,
    project_prior_diagnostics,
    project_prior_scores,
    save_prior_bundle,
)
from _david.code.rl.provenance import (
    ARTIFACTS,
    STOP_ARM,
    Manifest,
    atomic_write_text,
    describe,
    digest,
    stop_arm_complete,
)
from drugex import DEFAULT_DEVICE, DEFAULT_GPUS
from drugex.data.corpus.vocabulary import VocSmiles
from drugex.training.explorers.sequence_explorer import SequenceExplorer
from drugex.training.generators.sequence_rnn import SequenceRNN
from drugex.training.monitors import FileMonitor

logger = logging.getLogger("_david.rl")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_directory(cfg: Config, tag: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    name = f"{stamp}_{tag}" if tag else stamp
    path, suffix = Path(cfg.output_root) / name, 2
    while path.exists():
        path = Path(cfg.output_root) / f"{name}_{suffix}"
        suffix += 1
    (path / "models").mkdir(parents=True)
    return path


def load_model(voc: VocSmiles, checkpoint: Path) -> SequenceRNN:
    """Load a :class:`SequenceRNN` checkpoint onto the active device."""
    model = SequenceRNN(voc, device=DEFAULT_DEVICE, use_gpus=DEFAULT_GPUS)
    model.loadStatesFromFile(str(checkpoint))
    return model


def load_models(cfg: Config) -> tuple[VocSmiles, SequenceRNN, SequenceRNN]:
    """Load vocabulary, trainable agent, and frozen prior (independent weights)."""
    checkpoint, vocabulary = cfg.pretrained()
    voc = VocSmiles.fromFile(str(vocabulary), encode_frags=False)
    agent = load_model(voc, checkpoint)
    prior = load_model(voc, checkpoint)
    for param in prior.parameters():
        param.requires_grad_(False)
    prior.eval()
    return voc, agent, prior


def sample(model: SequenceRNN, n: int, batch: int = 500) -> list[str]:
    """Sample exactly ``n`` SMILES from ``model`` in batches of ``batch``."""
    drawn: list[str] = []
    while len(drawn) < n:
        drawn.extend(model.sample(min(batch, n - len(drawn))))
    return drawn[:n]


def write_arm(
    path: Path,
    scores: pd.DataFrame,
    smiles: list[str],
    diagnostics: dict[str, list[float]] | None = None,
    *,
    origin: str = "run",
    seed: int | None = None,
    precomputed: tuple[list[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Atomically write one scored molecule arm TSV and return summary ratios."""
    if origin not in {"prior", "run", "rebuilt"}:
        raise ValueError(f"unknown arm origin {origin!r}; expected 'prior', 'run', or 'rebuilt'")
    table = scores.copy()
    table.insert(0, "SMILES", smiles)
    for col, values in (diagnostics or {}).items():
        table[col] = values
    invalid = table["Valid"] == 0
    for col in ("Desired", *(diagnostics or {})):
        if col in table:
            table.loc[invalid, col] = 0
    if precomputed is not None:
        table["Canonical"], table["SA_raw"] = precomputed
    else:
        canonical, sa_raw, _ = canonical_and_sa(smiles, table["Valid"])
        table["Canonical"] = canonical
        table["SA_raw"] = sa_raw

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        table.to_csv(tmp, sep="\t", index=False)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    n = len(table)
    denom = n or 1
    valid = table[~invalid]
    unique = valid.drop_duplicates(subset="Canonical")
    ratios: dict[str, Any] = {
        "n": n,
        "valid_ratio": len(valid) / denom,
        "unique_ratio": len(unique) / denom,
        "desired_ratio": float(unique["Desired"].sum()) / denom,
        "origin": origin,
        "seed": seed,
        "sampled": origin != "prior",
    }
    logger.info(
        "%s: n=%d valid=%.4f unique=%.4f desired=%.4f",
        path.name,
        n,
        ratios["valid_ratio"],
        ratios["unique_ratio"],
        ratios["desired_ratio"],
    )
    return ratios


def _save_model(state: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class _MetricsMonitor(FileMonitor):
    """``FileMonitor`` that writes ``rl_fit.tsv`` + ``rl_smiles.tsv`` without extra ``rl.pkg`` dumps."""

    def saveModel(self, model: Any, identifier: Any = None) -> None:
        _ = model, identifier


def _training_summary(fit_path: Path, cfg: Config) -> dict[str, Any]:
    if not fit_path.is_file():
        return {}
    fit = pd.read_csv(fit_path, sep="\t")
    if fit.empty or "desired_ratio" not in fit.columns or fit["desired_ratio"].isna().all():
        return {}
    epochs_run = int(fit["Epoch"].iloc[-1])
    best_idx = int(fit["desired_ratio"].idxmax())
    best_desired = float(fit.loc[best_idx, "desired_ratio"])
    last_save = (
        int(fit["best_epoch"].iloc[-1])
        if "best_epoch" in fit.columns
        else int(fit.loc[best_idx, "Epoch"])
    )
    best_epoch = last_save if last_save > 0 else int(fit.loc[best_idx, "Epoch"])
    frozen = bool(
        epochs_run < cfg.epochs
        and epochs_run >= cfg.min_epochs
        and (epochs_run - last_save) > cfg.patience
    )
    return {
        "epochs_run": epochs_run,
        "best_desired_ratio": best_desired,
        "best_desired_ratio_epoch": best_epoch,
        "desired_ratio_frozen": frozen,
        "desired_ratio_freeze_epoch": epochs_run,
        "desired_ratio_at_stop": float(fit["desired_ratio"].iloc[-1]),
    }


def _relaxation_summary(env: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for scorer in getattr(env, "scorers", ()):
        gen = getattr(scorer, "conformer_generator", None)
        if gen is not None and hasattr(gen, "relaxation_counts"):
            counts.update(gen.relaxation_counts)
    return dict(sorted(counts.items()))


def _prepare_environment(
    cfg: Config, run_dir: Path, prior_smiles: list[str], scheme: Any
) -> tuple[
    list[Chem.Mol],
    Any,
    list[float],
    pd.DataFrame,
    dict[str, list[float]],
    tuple[list[str], list[float]] | None,
    str,
]:
    """Build or load the reference bank, calibrate prior thresholds, and assemble the RL env."""
    use_cache = is_prior_cache_enabled()
    cached = load_prior_bundle(cfg, prior_smiles) if use_cache else None
    if cached is not None:
        shutil.copy2(cached.reference_sdf, run_dir / "reference.sdf")
        references = read_sdf(run_dir / "reference.sdf")
        scorers = build_scorers(cfg, references)
        prior_scores = project_prior_scores(cached.scores, cfg, scorers)
        prior_diag = project_prior_diagnostics(cached.scores)
        precomputed = (
            cached.scores["Canonical"].tolist(),
            cached.scores["SA_raw"].astype(float).tolist(),
        )
        thresholds = thresholds_from_scores(cfg, scorers, prior_scores, scorer_keys(scorers))
        env = build_environment(scorers, thresholds, scheme)
        logger.info("prior cache hit: %s (%d molecules)", cached.key, len(prior_smiles))
        return references, env, thresholds, prior_scores, prior_diag, precomputed, f"hit:{cached.key}"

    references = build_reference(cfg, run_dir / "reference.sdf")
    scorers = build_scorers(cfg, references)
    thresholds, prior_scores = calibrate_thresholds(cfg, scorers, prior_smiles)
    env = build_environment(scorers, thresholds, scheme)
    prior_diag = components(env, prior_smiles)
    saved = (
        save_prior_bundle(
            cfg,
            run_dir / "reference.sdf",
            prior_smiles,
            prior_scores,
            prior_diag,
            origin=f"run:{run_dir.name}",
        )
        if use_cache
        else None
    )
    status = f"miss:{saved.key}" if saved is not None else "bypassed"
    return references, env, thresholds, prior_scores, prior_diag, None, status


def _train_policy(
    cfg: Config, run_dir: Path, agent: SequenceRNN, prior: SequenceRNN, env: Any
) -> dict[str, Any]:
    """Run policy-gradient training; save ``desired_ratio_at_stop.pkg`` only on clean completion."""
    explorer = SequenceExplorer(
        agent=agent,
        env=env,
        mutate=prior,
        batch_size=cfg.batch_size,
        epsilon=cfg.epsilon,
        beta=cfg.beta,
        n_samples=cfg.n_samples,
        device=DEFAULT_DEVICE,
        use_gpus=DEFAULT_GPUS,
    )
    stop_path = run_dir / "models" / f"{STOP_ARM}.pkg"
    interrupted_path = run_dir / "models" / "interrupted.pkg"
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if on_main else None

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    if on_main:
        signal.signal(signal.SIGTERM, _on_sigterm)

    monitor = _MetricsMonitor(str(run_dir / "rl"), save_smiles=True)
    completed = False
    try:
        explorer.fit(
            monitor=monitor,
            epochs=cfg.epochs,
            patience=cfg.patience,
            reload_interval=cfg.epochs + 1,
            criteria="desired_ratio",
            min_epochs=cfg.min_epochs,
        )
        completed = True
    finally:
        if on_main:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            monitor.close()
        except Exception:
            pass
        target = stop_path if completed else interrupted_path
        try:
            _save_model(explorer.getModel(), target)
        except Exception:
            logger.exception("failed to save %s", target.name)
        if on_main and previous is not None:
            signal.signal(signal.SIGTERM, previous)

    summary = _training_summary(run_dir / "rl_fit.tsv", cfg)
    logger.info("training summary: %s", summary)
    return summary


def _evaluate_stop_arm(
    cfg: Config, run_dir: Path, agent: SequenceRNN, env: Any
) -> dict[str, dict[str, Any]]:
    """Sample and score ``n_final`` molecules directly from the live trained policy."""
    try:
        smiles = sample(agent, cfg.n_final)
        scores = env.getScores(smiles)
        diag = components(env, smiles)
        ratios = write_arm(
            run_dir / f"final_{STOP_ARM}.tsv",
            scores,
            smiles,
            diag,
            origin="run",
            seed=cfg.seed,
        )
        return {STOP_ARM: ratios}
    except Exception:
        logger.exception(
            "stop arm failed; rebuild later with: python -m _david.code.tools.score_arms %s",
            run_dir,
        )
        return {}


def _pipeline(
    cfg: Config, run_dir: Path, resolved: dict[str, Any], manifest: Manifest, started: float
) -> int:
    scheme = reward_scheme(cfg.scheme)
    _, agent, prior = load_models(cfg)

    logger.info("sampling %d molecules from prior to calibrate thresholds", cfg.n_prior)
    prior_smiles = sample(prior, cfg.n_prior)
    references, env, thresholds, prior_scores, prior_diag, precomputed, cache_status = (
        _prepare_environment(cfg, run_dir, prior_smiles, scheme)
    )
    objectives = env.getScorerKeys()

    resolved.update(
        force_field=FORCE_FIELD if cfg.minimize else None,
        reward_scheme=type(scheme).__name__,
        rocs_reward_scale=ROCS_PUBLISHED_MAX,
        objectives=objectives,
        thresholds=thresholds,
    )
    atomic_write_text(run_dir / "config.json", json.dumps(resolved, indent=2) + "\n")
    manifest.update(
        config=resolved,
        objectives=objectives,
        thresholds=dict(zip(objectives, thresholds)),
        threshold_source="fixed" if cfg.fixed_thresholds else f"p{cfg.threshold_percentile:g}",
        prior_cache=cache_status,
        reference_conformers=len(references),
        reference_sha256=digest(run_dir / "reference.sdf"),
        reference_energies=[
            round(float(m.GetDoubleProp("Energy")), 3) for m in references if m.HasProp("Energy")
        ],
    )

    arms: dict[str, dict[str, Any]] = {
        "prior": write_arm(
            run_dir / "prior.tsv",
            mark_desired(prior_scores, objectives, thresholds),
            prior_smiles,
            prior_diag,
            origin="prior",
            seed=cfg.seed,
            precomputed=precomputed,
        )
    }

    summary = _train_policy(cfg, run_dir, agent, prior, env)
    arms.update(_evaluate_stop_arm(cfg, run_dir, agent, env))

    resolved.update(summary=summary, arms=arms)
    atomic_write_text(run_dir / "config.json", json.dumps(resolved, indent=2) + "\n")
    complete = stop_arm_complete(run_dir, cfg.n_final)
    if not complete:
        logger.error("incomplete stop arm: %s", STOP_ARM)
    manifest.update(
        summary=summary,
        arms=arms,
        relaxation=_relaxation_summary(env),
        checkpoints={
            STOP_ARM: {
                "file": f"models/{STOP_ARM}.pkg",
                "sha256": digest(run_dir / "models" / f"{STOP_ARM}.pkg"),
            }
        },
        artifacts={name: desc for name, desc in ARTIFACTS.items() if (run_dir / name).exists()},
        state="complete" if complete else "failed",
        finished=datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(time.monotonic() - started, 1),
        error=None if complete else f"incomplete final arm: {STOP_ARM}",
    )
    logger.info("done: %s", run_dir)
    return 0 if complete else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one Config field (repeatable)",
    )
    parser.add_argument("--tag", help="suffix for the run directory name")
    args = parser.parse_args(argv)

    cfg = parse_dataclass_overrides(Config, args.overrides)
    run_dir = _run_directory(cfg, args.tag)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")],
        force=True,
    )
    seed_everything(cfg.seed)
    use_double_precision_pickling()

    resolved: dict[str, Any] = {
        k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()
    }
    logger.info("run directory %s (device=%s, gpus=%s)", run_dir, DEFAULT_DEVICE, DEFAULT_GPUS)

    manifest = Manifest(
        run_dir / "manifest.json",
        run=run_dir.name,
        query=cfg.reference_smiles,
        started=datetime.now().isoformat(timespec="seconds"),
        command=" ".join(sys.argv),
        device=str(DEFAULT_DEVICE),
        gpus=list(DEFAULT_GPUS) if DEFAULT_GPUS else [],
        provenance=describe(PROJECT_ROOT),
        mp_context=check_pool(),
        config=resolved,
    )
    source = manifest.data["provenance"]["source"]  # type: ignore[index]
    logger.info("source %s (dirty=%s)", source["revision"], source["dirty"])

    if refusal := serial_run_refusal(cfg):
        logger.error("%s", refusal)
        manifest.update(state="failed", error=refusal)
        return 2

    started = time.monotonic()
    try:
        return _pipeline(cfg, run_dir, resolved, manifest, started)
    except BaseException as error:
        manifest.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
