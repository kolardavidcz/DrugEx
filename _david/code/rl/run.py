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
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from _david.code.rl.config import (
    CONFORGE_FORCE_FIELD,
    PROJECT_ROOT,
    ROCS_PUBLISHED_MAX,
    Config,
    parse_dataclass_overrides,
)
from _david.code.rl.infra.butina import (
    EpochTableWriter,
    final_arm_diagnostics,
    pure_agent_diversity,
)
from _david.code.rl.infra.parallel import (
    check_pool,
    close_scorers,
    components,
    read_sdf,
    resolve_workers,
    serial_run_refusal,
    stereo_components,
    use_double_precision_pickling,
)
from _david.code.rl.infra.prior_cache import (
    canonical_and_sa,
    is_prior_cache_enabled,
    load_prior_bundle,
    project_prior_diagnostics,
    project_prior_scores,
    project_prior_stereo,
    save_prior_bundle,
)
from _david.code.rl.infra.provenance import (
    ARTIFACTS,
    STOP_ARM,
    Manifest,
    atomic_write_text,
    describe,
    digest,
    stop_arm_complete,
)
from _david.code.rl.infra.query_profiles import (
    QueryProfileRecord,
    apply_profile_to_config,
    load_profile,
)
from _david.code.rl.objectives import (
    build_environment,
    build_scorers,
    calibrate_thresholds,
    mark_desired,
    reward_scheme,
    scorer_keys,
    thresholds_from_scores,
)
from _david.code.rl.scorers.conformers import build_reference, resolve_reference_rmsd
from drugex import DEFAULT_DEVICE, DEFAULT_GPUS
from drugex.data.corpus.vocabulary import VocSmiles
from drugex.training.explorers.sequence_explorer import SequenceExplorer
from drugex.training.generators.sequence_rnn import SequenceRNN
from drugex.training.monitors import FileMonitor
from drugex.training.scorers.properties import Property

logger = logging.getLogger("_david.rl")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_cpu_threads(cfg: Config) -> int:
    """Use up to 4 intra-op CPU threads for parent PyTorch RNN work (workers keep OMP=1)."""
    if DEFAULT_DEVICE.type == "cpu":
        target = min(4, resolve_workers(cfg.n_jobs))
        if target > 1:
            torch.set_num_threads(target)
    return int(torch.get_num_threads())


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
    """Sample exactly ``n`` SMILES from ``model`` in batches of ``batch`` under ``torch.no_grad()``."""
    drawn: list[str] = []
    with torch.no_grad():
        while len(drawn) < n:
            drawn.extend(model.sample(min(batch, n - len(drawn))))
    return drawn[:n]


def write_arm(
    path: Path,
    scores: pd.DataFrame,
    smiles: list[str],
    diagnostics: dict[str, list[float]] | None = None,
    *,
    stereo_diagnostics: dict[str, list[str]] | None = None,
    origin: str = "run",
    seed: int | None = None,
    precomputed: tuple[list[str], list[float]] | None = None,
    raw_qed: list[float] | None = None,
    qed_modified: bool = False,
    compute_diversity: bool = False,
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
    for col, values in (stereo_diagnostics or {}).items():
        if any(values):
            table[col] = values
            table.loc[invalid, col] = ""
    parsed_mols: list[Chem.Mol | None] | None = None
    if precomputed is not None:
        table["Canonical"], table["SA_raw"] = precomputed
    else:
        canonical, sa_raw, parsed_mols = canonical_and_sa(smiles, table["Valid"])
        table["Canonical"] = canonical
        table["SA_raw"] = sa_raw

    rocs_col = next(
        (
            c
            for c in table.columns
            if c.startswith("RDKit_") or "TanimotoCombo" in c or "TverskyCombo" in c
        ),
        None,
    )
    if rocs_col is not None and "ROCS_raw" not in table.columns:
        raw_rocs = pd.to_numeric(table[rocs_col], errors="coerce").fillna(0.0) * ROCS_PUBLISHED_MAX
        table["ROCS_raw"] = np.where(invalid, 0.0, raw_rocs)
    if "QED" in table.columns and "QED_raw" not in table.columns:
        if raw_qed is not None:
            qed_raw_vals = np.asarray(raw_qed, dtype=float)
        elif qed_modified:
            if parsed_mols is None:
                _, _, parsed_mols = canonical_and_sa(smiles, table["Valid"])
            qed_raw_vals = np.asarray(Property("QED").getScores(parsed_mols), dtype=float)
        else:
            qed_raw_vals = pd.to_numeric(table["QED"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        table["QED_raw"] = np.where(invalid, 0.0, qed_raw_vals)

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
    if compute_diversity:
        div = final_arm_diagnostics(table, seed=seed if seed is not None else 42)
        ratios["diversity"] = div
        logger.info(
            f"{path.name} diversity: butina_all={div.get('butina_clusters_all')} "
            f"(series={div.get('butina_series_all')}, top1={100.0 * float(div.get('butina_top1_share_all', 0.0)):.1f}%) "
            f"butina_des={div.get('butina_clusters_desired')} (series={div.get('butina_series_desired')}) "
            f"scaf_des={div.get('scaffold_butina_clusters_desired')} ({float(div.get('elapsed_s', 0.0)):.2f}s)"
        )
    logger.info(f"{path.name}: n={n} valid={ratios['valid_ratio']:.4f} unique={ratios['unique_ratio']:.4f} desired={ratios['desired_ratio']:.4f}")
    return ratios


def _save_model(state: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class _MetricsMonitor(FileMonitor):
    """``FileMonitor`` that suppresses ``rl.pkg`` and logs pure-agent Taylor-Butina diversity.

    Pure-agent probe draws run inside ``torch.random.fork_rng`` + ``torch.no_grad`` so
    per-epoch diversity monitoring never perturbs the RL training RNG stream.
    """

    def __init__(
        self,
        path: str,
        save_smiles: bool = True,
        *,
        agent: Any = None,
        sample_size: int = 0,
        seed: int = 42,
        probe_dir: Path | None = None,
    ) -> None:
        super().__init__(path, save_smiles=save_smiles)
        self.agent = agent
        self.sample_size = int(sample_size)
        self.seed = int(seed)
        self.probe_dir = probe_dir

    def saveModel(self, model: Any, identifier: Any = None) -> None:
        _ = model, identifier

    def _probe_pure_agent(self, epoch: int) -> tuple[dict[str, float | int], list[str]]:
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        was_training = bool(getattr(self.agent, "training", False))
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                probe_seed = self.seed + 1_000_003 * epoch
                torch.manual_seed(probe_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(probe_seed)
                if hasattr(self.agent, "eval"):
                    self.agent.eval()
                probe_smiles = sample(self.agent, self.sample_size)
        finally:
            if hasattr(self.agent, "train"):
                self.agent.train(was_training)
        return pure_agent_diversity(probe_smiles), probe_smiles

    def _write_probe_smiles(self, epoch: int, smiles: list[str]) -> None:
        if self.probe_dir is None or not smiles:
            return
        lines = ["Epoch\tDrawIdx\tSMILES\tCanonical\tValid"]
        for draw_idx, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            canonical = Chem.MolToSmiles(mol) if mol is not None else ""
            valid = 1 if mol is not None else 0
            lines.append(f"{epoch}\t{draw_idx}\t{smi}\t{canonical}\t{valid}")
        atomic_write_text(self.probe_dir / f"epoch_{epoch:03d}.tsv", "\n".join(lines) + "\n")

    def savePerformanceInfo(
        self, performance_dict: dict[str, Any], df_smiles: pd.DataFrame | None = None
    ) -> None:
        epoch = int(performance_dict.get("Epoch", 0))
        probe_smiles: list[str] = []
        payload = dict(performance_dict)
        if self.agent is not None and self.sample_size > 0:
            div, probe_smiles = self._probe_pure_agent(epoch)
            payload.update(div)
        super().savePerformanceInfo(payload, df_smiles=df_smiles)
        if probe_smiles:
            self._write_probe_smiles(epoch, probe_smiles)


class _TrainBatchLogger:
    """Lightweight context manager recording every raw training batch to ``rl_train_smiles.tsv``.

    Hooks only ``explorer.forward``, ``explorer.policy_gradient``, and ``env.getRewards`` so
    upstream ``drugex/`` stays untouched, restores them on exit, and no-ops on test mocks.
    """

    def __init__(self, explorer: Any, run_dir: Path) -> None:
        self.explorer = explorer
        self.active = isinstance(SequenceExplorer, type) and isinstance(explorer, SequenceExplorer)
        self.writer = EpochTableWriter(run_dir / "rl_train_smiles.tsv")
        self._saved: list[tuple[Any, str, Any]] = []
        self._epoch = 0
        self._raw_smiles: list[str] | None = None
        self._stereo_keys: list[str] | None = None

    def _patch(self, obj: Any, attr: str, replacement: Any) -> None:
        self._saved.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, replacement)

    def _append_batch(
        self,
        scored_smiles: list[str],
        scores_df: pd.DataFrame,
        rewards: np.ndarray,
        diag: dict[str, list[float]],
        stereo_diag: dict[str, list[str]],
    ) -> None:
        raw_smiles = self._raw_smiles or scored_smiles
        obj_keys = list(self.explorer.env.getScorerKeys())
        flat_rewards = np.asarray(rewards, dtype=float).ravel()
        if self._stereo_keys is None:
            self._stereo_keys = list(stereo_diag.keys())
        locked_stereo_keys = self._stereo_keys

        by_raw: dict[str, dict[str, Any]] = {}
        for idx, smi in enumerate(scored_smiles):
            row = scores_df.iloc[idx]
            valid = int(row["Valid"]) if "Valid" in scores_df.columns else 0
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            entry: dict[str, Any] = {
                "Canonical": Chem.MolToSmiles(mol) if mol is not None else "",
                "Valid": valid,
                "Desired": int(row["Desired"]) if "Desired" in scores_df.columns else 0,
                "Reward": round(float(flat_rewards[idx]), 6) if idx < len(flat_rewards) else 0.0,
            }
            for key in obj_keys:
                val = row[key] if key in scores_df.columns else 0.0
                entry[key] = round(float(val), 6) if pd.notna(val) else 0.0
            for dkey, dvals in diag.items():
                entry[dkey] = round(float(dvals[idx]), 6) if idx < len(dvals) and valid == 1 else 0.0
            for skey in locked_stereo_keys:
                svals = stereo_diag.get(skey, ())
                entry[skey] = str(svals[idx]) if idx < len(svals) and valid == 1 else ""
            by_raw[smi] = entry

        seen: set[str] = set()
        records: list[dict[str, Any]] = []
        for draw_idx, smi in enumerate(raw_smiles):
            dup = int(smi in seen)
            seen.add(smi)
            matched = by_raw.get(smi)
            rec: dict[str, Any] = {
                "Epoch": self._epoch,
                "DrawIdx": draw_idx,
                "SMILES": smi,
                "Canonical": matched["Canonical"] if matched else "",
                "Valid": matched["Valid"] if matched else 0,
                "Desired": matched["Desired"] if matched else 0,
                "DuplicateInBatch": dup,
            }
            for key in obj_keys:
                rec[key] = matched[key] if matched else 0.0
            for dkey in diag:
                rec[dkey] = matched[dkey] if matched else 0.0
            for skey in locked_stereo_keys:
                rec[skey] = matched[skey] if matched else ""
            rec["Reward"] = matched["Reward"] if matched else 0.0
            records.append(rec)
        self.writer.append_frame(pd.DataFrame(records))

    def __enter__(self) -> _TrainBatchLogger:
        if not self.active:
            return self
        explorer, agent, env = self.explorer, self.explorer.agent, self.explorer.env
        orig_forward = explorer.forward
        orig_pg = explorer.policy_gradient
        orig_get_rewards = env.getRewards

        def _wrapped_forward() -> tuple[Any, Any]:
            captured: list[torch.Tensor] = []
            orig_evolve = agent.evolve

            def _capture_evolve(*args: Any, **kwargs: Any) -> torch.Tensor:
                seq = orig_evolve(*args, **kwargs)
                captured.append(seq.detach().cpu())
                return seq

            agent.evolve = _capture_evolve
            try:
                smiles, seqs = orig_forward()
            finally:
                agent.evolve = orig_evolve

            if captured:
                full_seqs = torch.cat(captured, dim=0)[: explorer.nSamples, :]
                self._raw_smiles = [agent.voc.decode(s, is_tk=False) for s in full_seqs]
            else:
                self._raw_smiles = list(smiles)
            return smiles, seqs

        def _wrapped_pg(
            smiles: Any = None,
            seqs: Any = None,
            epoch: int | None = None,
            epochs: int | None = None,
        ) -> float:
            self._epoch = int(epoch or 0)
            return orig_pg(smiles=smiles, seqs=seqs, epoch=epoch, epochs=epochs)

        def _wrapped_get_rewards(smiles: Any, frags: Any = None) -> np.ndarray:
            rewards = orig_get_rewards(smiles, frags=frags)
            scores_df = getattr(env, "scores", None)
            if isinstance(scores_df, pd.DataFrame):
                scored_list = list(smiles)
                self._append_batch(
                    scored_list,
                    scores_df,
                    rewards,
                    components(env, scored_list),
                    stereo_components(env, scored_list),
                )
            return rewards

        self._patch(explorer, "forward", _wrapped_forward)
        self._patch(explorer, "policy_gradient", _wrapped_pg)
        self._patch(env, "getRewards", _wrapped_get_rewards)
        return self

    def __exit__(self, *_exc: Any) -> None:
        for obj, attr, original in reversed(self._saved):
            setattr(obj, attr, original)
        self._saved.clear()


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


def _prepare_environment(
    cfg: Config, run_dir: Path, prior_smiles: list[str], scheme: Any
) -> tuple[
    list[Chem.Mol],
    Any,
    list[float],
    pd.DataFrame,
    dict[str, list[float]],
    dict[str, list[str]],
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
        prior_stereo = project_prior_stereo(cached.scores)
        for scorer in scorers:
            if hasattr(scorer, "raw_frame"):
                prior_diag.update(scorer.raw_frame(prior_smiles))
        precomputed = (
            cached.scores["Canonical"].tolist(),
            cached.scores["SA_raw"].astype(float).tolist(),
        )
        thresholds = thresholds_from_scores(cfg, scorers, prior_scores, scorer_keys(scorers))
        env = build_environment(scorers, thresholds, scheme)
        logger.info(f"prior cache hit: {cached.key} ({len(prior_smiles)} molecules)")
        return (
            references,
            env,
            thresholds,
            prior_scores,
            prior_diag,
            prior_stereo,
            precomputed,
            f"hit:{cached.key}",
        )

    references = build_reference(cfg, run_dir / "reference.sdf")
    scorers = build_scorers(cfg, references)
    thresholds, prior_scores = calibrate_thresholds(cfg, scorers, prior_smiles)
    env = build_environment(scorers, thresholds, scheme)
    prior_diag = components(env, prior_smiles)
    prior_stereo = stereo_components(env, prior_smiles)
    had_timeouts = any(bool(getattr(s, "_last_chunk_timeouts", None)) for s in getattr(env, "scorers", ()))
    if not use_cache:
        status = "bypassed"
    elif had_timeouts:
        logger.warning("prior scoring had per-molecule timeouts; skipping prior cache publish")
        status = "skipped:timeout"
    else:
        try:
            saved = save_prior_bundle(
                cfg,
                run_dir / "reference.sdf",
                prior_smiles,
                prior_scores,
                prior_diag,
                stereo_diagnostics=prior_stereo,
                origin=f"run:{run_dir.name}",
            )
            status = f"miss:{saved.key}" if saved is not None else "bypassed"
        except OSError as exc:
            logger.warning(f"prior cache publish failed ({exc}); continuing with local prior scores")
            status = "publish_failed"
    return references, env, thresholds, prior_scores, prior_diag, prior_stereo, None, status


def _train_policy(
    cfg: Config,
    run_dir: Path,
    agent: SequenceRNN,
    prior: SequenceRNN,
    env: Any,
    *,
    crover: SequenceRNN | None = None,
) -> dict[str, Any]:
    """Run policy-gradient training; save ``desired_ratio_at_stop.pkg`` only on clean completion."""
    explorer_kwargs: dict[str, Any] = {
        "agent": agent,
        "env": env,
        "mutate": prior,
        "batch_size": cfg.batch_size,
        "epsilon": cfg.epsilon,
        "beta": cfg.beta,
        "n_samples": cfg.n_samples,
        "device": DEFAULT_DEVICE,
        "use_gpus": DEFAULT_GPUS,
    }
    if crover is not None:
        explorer_kwargs["crover"] = crover
    explorer = SequenceExplorer(**explorer_kwargs)
    stop_path = run_dir / "models" / f"{STOP_ARM}.pkg"
    interrupted_path = run_dir / "models" / "interrupted.pkg"
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGTERM) if on_main else None

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    if on_main:
        signal.signal(signal.SIGTERM, _on_sigterm)

    # Wrap upstream SequenceRNN.sample/evolve in torch.no_grad() (11x faster, zero backprop graph).
    saved_agent_methods: list[tuple[str, bool, Any]] = []
    for attr in ("sample", "evolve"):
        orig_method = getattr(agent, attr, None)
        if callable(orig_method):
            had_inst = attr in getattr(agent, "__dict__", {})
            saved_agent_methods.append((attr, had_inst, orig_method))

            def _make_nograd(fn: Any) -> Any:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    with torch.no_grad():
                        return fn(*args, **kwargs)

                return _wrapped

            setattr(agent, attr, _make_nograd(orig_method))

    try:
        with _TrainBatchLogger(explorer, run_dir):
            monitor = _MetricsMonitor(
                str(run_dir / "rl"),
                save_smiles=True,
                agent=agent if cfg.monitor_sample_size > 0 else None,
                sample_size=cfg.monitor_sample_size,
                seed=cfg.seed,
                probe_dir=run_dir / "eval_probes" if cfg.monitor_sample_size > 0 else None,
            )
            completed = False
            try:
                reload_int = cfg.reload_interval if cfg.reload_interval > 0 else cfg.epochs + 1
                explorer.fit(
                    monitor=monitor,
                    epochs=cfg.epochs,
                    patience=cfg.patience,
                    reload_interval=reload_int,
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
                    logger.exception(f"failed to save {target.name}")
                best_state = getattr(explorer, "bestState", None)
                if isinstance(best_state, dict):
                    try:
                        _save_model(best_state, run_dir / "models" / "best_desired_ratio.pkg")
                    except Exception:
                        logger.exception("failed to save best_desired_ratio.pkg")
                if on_main and previous is not None:
                    signal.signal(signal.SIGTERM, previous)
    finally:
        for attr, had_inst, orig_method in saved_agent_methods:
            if had_inst:
                setattr(agent, attr, orig_method)
            elif attr in getattr(agent, "__dict__", {}):
                delattr(agent, attr)

    summary = _training_summary(run_dir / "rl_fit.tsv", cfg)
    logger.info(f"training summary: {summary}")
    return summary


def _evaluate_stop_arm(
    cfg: Config, run_dir: Path, agent: SequenceRNN, env: Any
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Sample and score ``n_final`` molecules directly from the live trained policy."""
    timing: dict[str, Any] = {}
    try:
        t0 = time.perf_counter()
        smiles = sample(agent, cfg.n_final)
        timing["final_sample_s"] = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        scores = env.getScores(smiles)
        timing["final_score_s"] = round(time.perf_counter() - t1, 3)

        diag = components(env, smiles)
        s_diag = stereo_components(env, smiles)
        ratios = write_arm(
            run_dir / f"final_{STOP_ARM}.tsv",
            scores,
            smiles,
            diag,
            stereo_diagnostics=s_diag,
            origin="run",
            seed=cfg.seed,
            qed_modified=cfg.qed_reward_one < 1.0,
            compute_diversity=True,
        )
        if "diversity" in ratios and isinstance(ratios["diversity"], dict):
            timing["final_diversity_s"] = ratios["diversity"].get("elapsed_s", 0.0)
        return {STOP_ARM: ratios}, timing
    except Exception:
        logger.exception(f"stop arm failed; rebuild later with: python -m _david.code.tools.score_arms {run_dir}")
        return {}, timing


def _pipeline(
    cfg: Config, run_dir: Path, resolved: dict[str, Any], manifest: Manifest, started: float
) -> int:
    pipeline_timing: dict[str, Any] = {"n_workers": resolve_workers(cfg.n_jobs)}
    scheme = reward_scheme(cfg.scheme, prtd_distance_metric=cfg.resolved_prtd_metric())

    t_load = time.perf_counter()
    voc, agent, prior = load_models(cfg)
    crover = load_model(voc, cfg.pretrained()[0]) if cfg.use_crover else None
    pipeline_timing["model_load_s"] = round(time.perf_counter() - t_load, 3)

    logger.info(f"sampling {cfg.n_prior} molecules from prior to calibrate thresholds")
    t_ps = time.perf_counter()
    prior_smiles = sample(prior, cfg.n_prior)
    pipeline_timing["prior_sample_s"] = round(time.perf_counter() - t_ps, 3)

    t_env = time.perf_counter()
    references, env, thresholds, prior_scores, prior_diag, prior_stereo, precomputed, cache_status = (
        _prepare_environment(cfg, run_dir, prior_smiles, scheme)
    )
    pipeline_timing["env_prepare_s"] = round(time.perf_counter() - t_env, 3)
    abnormal = True
    try:
        objectives = env.getScorerKeys()
        ref_mol_for_rmsd = Chem.MolFromSmiles(cfg.reference_smiles)
        ref_rmsd_resolved = (
            resolve_reference_rmsd(ref_mol_for_rmsd, cfg.reference_rmsd)
            if ref_mol_for_rmsd is not None
            else (0.0 if cfg.reference_rmsd is None else float(cfg.reference_rmsd))
        )
        resolved_sel = cfg.resolved_reference_selection()
        resolved.update(
            conformer_engine=cfg.conformer_engine,
            reference_selection=resolved_sel,
            reference_rmsd_resolved=ref_rmsd_resolved,
            reference_conformers_actual=len(references),
            force_field=CONFORGE_FORCE_FIELD if cfg.conformer_engine == "CONFORGE" else None,
            minimize=False,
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
            reference_selection=resolved_sel,
            reference_rmsd_resolved=ref_rmsd_resolved,
            reference_sha256=digest(run_dir / "reference.sdf"),
        )

        arms: dict[str, dict[str, Any]] = {
            "prior": write_arm(
                run_dir / "prior.tsv",
                mark_desired(prior_scores, objectives, thresholds),
                prior_smiles,
                prior_diag,
                stereo_diagnostics=prior_stereo,
                origin="prior",
                seed=cfg.seed,
                precomputed=precomputed,
                qed_modified=cfg.qed_reward_one < 1.0,
            )
        }

        t_train = time.perf_counter()
        summary = _train_policy(cfg, run_dir, agent, prior, env, crover=crover)
        pipeline_timing["train_total_s"] = round(time.perf_counter() - t_train, 3)

        stop_arms, stop_timing = _evaluate_stop_arm(cfg, run_dir, agent, env)
        arms.update(stop_arms)
        pipeline_timing.update(stop_timing)
        scorers_list = getattr(env, "scorers", None) or ()
        conforge_telemetry = (
            {
                **dict(scorers_list[0].conforge_stats),
                "score_cache_hits": int(getattr(scorers_list[0], "cache_hits", 0)),
                "score_cache_misses": int(getattr(scorers_list[0], "cache_misses", 0)),
            }
            if cfg.conformer_engine == "CONFORGE"
            and scorers_list
            and hasattr(scorers_list[0], "conforge_stats")
            else None
        )
        abnormal = False
    finally:
        close_scorers(env, terminate=abnormal)

    if conforge_telemetry is not None:
        pipeline_timing["conforge_stats"] = conforge_telemetry

    resolved.update(summary=summary, arms=arms)
    atomic_write_text(run_dir / "config.json", json.dumps(resolved, indent=2) + "\n")
    complete = stop_arm_complete(run_dir, cfg.n_final)
    if not complete:
        logger.error(f"incomplete stop arm: {STOP_ARM}")
    checkpoints: dict[str, dict[str, str | None]] = {
        STOP_ARM: {
            "file": f"models/{STOP_ARM}.pkg",
            "sha256": digest(run_dir / "models" / f"{STOP_ARM}.pkg"),
        }
    }
    best_ckpt = run_dir / "models" / "best_desired_ratio.pkg"
    if best_ckpt.is_file():
        checkpoints["best_desired_ratio"] = {
            "file": "models/best_desired_ratio.pkg",
            "sha256": digest(best_ckpt),
        }
    manifest.update(
        summary=summary,
        arms=arms,
        timing=pipeline_timing,
        checkpoints=checkpoints,
        artifacts={name: desc for name, desc in ARTIFACTS.items() if (run_dir / name).exists()},
        state="complete" if complete else "failed",
        finished=datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(time.monotonic() - started, 1),
        error=None if complete else f"incomplete final arm: {STOP_ARM}",
    )
    logger.info(f"done: {run_dir}")
    return 0 if complete else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default=None,
        metavar="SLUG_OR_JSON",
        help="load a calibrated query profile from _david/data/query_profiles/registry.json or JSON path",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one Config field (repeatable; takes precedence over --profile)",
    )
    parser.add_argument("--tag", help="suffix for the run directory name")
    args = parser.parse_args(argv)

    profile: QueryProfileRecord | None = None
    if args.profile:
        try:
            profile = load_profile(args.profile)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"failed to load --profile {args.profile!r}: {exc}") from exc
        cfg = apply_profile_to_config(profile, args.overrides)
    else:
        cfg = parse_dataclass_overrides(Config, args.overrides)
    run_dir = _run_directory(cfg, args.tag)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")],
        force=True,
    )
    seed_everything(cfg.seed)
    cpu_threads = _configure_cpu_threads(cfg)
    use_double_precision_pickling()

    resolved: dict[str, Any] = {
        k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()
    }
    if profile is not None:
        from _david.code.rl.infra.query_profiles import smiles_sha256

        live_hash = smiles_sha256(cfg.reference_smiles)
        smiles_overridden = live_hash != profile.smiles_sha256
        resolved["query_profile"] = {
            "slug": profile.slug,
            "name": profile.name,
            "status": profile.status,
            "smiles_sha256": profile.smiles_sha256,
            "live_smiles_sha256": live_hash,
            "smiles_overridden": smiles_overridden,
            "artifact_dir": profile.artifact_dir,
        }
        if smiles_overridden:
            logger.warning(
                f"query profile {profile.slug!r} SMILES was overridden via --set "
                f"(profile={profile.smiles_sha256}, live={live_hash})"
            )
        logger.info(
            f"loaded query profile {profile.slug!r} ({profile.status}): "
            f"K={cfg.reference_conformers}, C={cfg.max_conformers}, I={cfg.max_isomers}, "
            f"equalize={cfg.equalize_stereo_confs}"
        )
        for warning in profile.warnings:
            logger.warning(f"[profile:{profile.slug}] {warning}")
    logger.info(f"run directory {run_dir} (device={DEFAULT_DEVICE}, gpus={DEFAULT_GPUS}, torch_threads={cpu_threads})")

    manifest_extra: dict[str, Any] = {}
    if profile is not None:
        manifest_extra["query_profile"] = resolved["query_profile"]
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
        **manifest_extra,
    )
    source = manifest.data["provenance"]["source"]  # type: ignore[index]
    logger.info(f"source {source['revision']} (dirty={source['dirty']})")

    if refusal := serial_run_refusal(cfg):
        logger.error(refusal)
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
