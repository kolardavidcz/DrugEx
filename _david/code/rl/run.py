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
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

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
    scorer_key,
    scorer_keys,
    thresholds_from_scores,
)
from _david.code.rl.parallel import (
    check_pool,
    close_scorers,
    components,
    read_sdf,
    resolve_workers,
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
from _david.code.rl.telemetry import (
    EpochTableWriter,
    ScorerSnapshot,
    ScorerTimings,
    final_arm_diagnostics,
    pure_agent_diversity,
    scorer_timings,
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
    if compute_diversity:
        div = final_arm_diagnostics(table, seed=seed if seed is not None else 42)
        ratios["diversity"] = div
        logger.info(
            "%s diversity: circles_d60=%s clean_des_circles_d60=%s sediv1k=%s substruct=%s "
            "pains_ab=%.1f%% brenk=%.1f%% (%.2fs)",
            path.name,
            div.get("circles_all_d60"),
            div.get("clean_desired_circles_d60"),
            div.get("sediv_1k_d65"),
            div.get("substructures_all"),
            float(div.get("pains_ab_pct", 0.0)),
            float(div.get("brenk_pct", 0.0)),
            float(div.get("elapsed_s", 0.0)),
        )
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
    """``FileMonitor`` that suppresses ``rl.pkg`` and optionally logs pure-agent ``SEDiv@1k``.

    Pure-agent probe draws execute inside ``torch.random.fork_rng`` + ``torch.no_grad`` so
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
        on_monitor_active: Callable[[bool], None] | None = None,
        on_epoch_logged: Callable[[int, float, float, float], None] | None = None,
    ) -> None:
        super().__init__(path, save_smiles=save_smiles)
        self.agent = agent
        self.sample_size = int(sample_size)
        self.seed = int(seed)
        self.probe_dir = probe_dir
        self.on_monitor_active = on_monitor_active
        self.on_epoch_logged = on_epoch_logged

    def saveModel(self, model: Any, identifier: Any = None) -> None:
        _ = model, identifier

    def _probe_pure_agent(
        self, epoch: int
    ) -> tuple[dict[str, float | int], list[str], float, float]:
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        was_training = bool(getattr(self.agent, "training", False))
        if self.on_monitor_active is not None:
            self.on_monitor_active(True)
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                probe_seed = self.seed + 1_000_003 * epoch
                torch.manual_seed(probe_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(probe_seed)
                if hasattr(self.agent, "eval"):
                    self.agent.eval()
                t_sample = time.perf_counter()
                probe_smiles = sample(self.agent, self.sample_size)
                sample_s = time.perf_counter() - t_sample
        finally:
            if hasattr(self.agent, "train"):
                self.agent.train(was_training)
            if self.on_monitor_active is not None:
                self.on_monitor_active(False)

        t_metrics = time.perf_counter()
        div = pure_agent_diversity(probe_smiles)
        metrics_s = time.perf_counter() - t_metrics
        return div, probe_smiles, sample_s, metrics_s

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
        sample_s, metrics_s = 0.0, 0.0
        probe_smiles: list[str] = []
        payload = dict(performance_dict)
        if self.agent is not None and self.sample_size > 0:
            div, probe_smiles, sample_s, metrics_s = self._probe_pure_agent(epoch)
            payload.update(div)
        t_io = time.perf_counter()
        super().savePerformanceInfo(payload, df_smiles=df_smiles)
        if probe_smiles:
            self._write_probe_smiles(epoch, probe_smiles)
        io_s = time.perf_counter() - t_io
        if self.on_epoch_logged is not None:
            self.on_epoch_logged(epoch, sample_s, metrics_s, io_s)


class _TrainingTelemetry:
    """Zero-intrusion FAIR molecule logger and per-stage wall-clock profiler for ``SequenceExplorer``.

    Wraps ``explorer``, ``env``, and ``agent.sample`` without modifying read-only upstream
    ``drugex/`` sources, and acts as a no-op when ``explorer`` is a test mock.
    """

    def __init__(self, explorer: Any, run_dir: Path, cfg: Config | None = None) -> None:
        self.explorer = explorer
        self.active = isinstance(SequenceExplorer, type) and isinstance(explorer, SequenceExplorer)
        self.train_writer = EpochTableWriter(run_dir / "rl_train_smiles.tsv")
        self.timing_writer = EpochTableWriter(run_dir / "rl_timing.tsv")
        self._saved: list[tuple[Any, str, Any]] = []
        self._in_monitor = False
        self._in_train_rewards = False
        self._max_ha = cfg.max_heavy_atoms if cfg is not None else 45
        self._max_rotb = cfg.max_rotatable_bonds if cfg is not None else 15
        if cfg is None and self.active:
            for scorer in getattr(explorer.env, "scorers", ()):
                gen = getattr(scorer, "conformer_generator", None)
                if gen is not None:
                    self._max_ha = int(getattr(gen, "max_heavy_atoms", self._max_ha))
                    self._max_rotb = int(getattr(gen, "max_rotatable_bonds", self._max_rotb))
                    break
        self._state: dict[str, Any] = {}
        self._reset_epoch()

    def _reset_epoch(self) -> None:
        self._state = {
            "epoch": 0,
            "epoch_t0": None,
            "raw_smiles": None,
            "n_raw": 0,
            "n_scored_raw_unique": 0,
            "n_valid_unique": 0,
            "n_filtered_size": 0,
            "mean_ha": 0.0,
            "mean_rotb": 0.0,
            "n_canonical_unique": 0,
            "n_confs": 0,
            "n_workers": 1,
            # Training wall-clock buckets (16 mutually exclusive)
            "evolve_rnn_s": 0.0,
            "evolve_decode_dedup_s": 0.0,
            "train_smiles_parse_s": 0.0,
            "train_embed_workers_s": 0.0,
            "train_embed_merge_s": 0.0,
            "train_relax_read_s": 0.0,
            "train_relax_workers_s": 0.0,
            "train_relax_write_s": 0.0,
            "train_sdf_read_s": 0.0,
            "train_rocs_workers_s": 0.0,
            "train_rocs_overhead_s": 0.0,
            "train_sa_s": 0.0,
            "train_qed_s": 0.0,
            "reward_scheme_s": 0.0,
            "fair_log_s": 0.0,
            "pg_backward_s": 0.0,
            # Worker CPU sums & tail stats (training)
            "train_embed_cpu_s": 0.0,
            "train_embed_shard_max_s": 0.0,
            "train_embed_shard_min_s": 0.0,
            "train_relax_cpu_s": 0.0,
            "train_relax_conf_max_s": 0.0,
            "train_rocs_cpu_s": 0.0,
            "train_rocs_mol_max_s": 0.0,
            "train_rocs_mol_p95_s": 0.0,
            "train_rocs_timeouts": 0,
            # Internal subtraction helper
            "get_rewards_and_log_s": 0.0,
            # Eval wall-clock buckets (9 mutually exclusive) + CPU sums
            "eval_sample_s": 0.0,
            "eval_embed_workers_s": 0.0,
            "eval_embed_merge_s": 0.0,
            "eval_relax_read_s": 0.0,
            "eval_relax_workers_s": 0.0,
            "eval_relax_write_s": 0.0,
            "eval_sdf_read_s": 0.0,
            "eval_rocs_workers_s": 0.0,
            "eval_other_s": 0.0,
            "eval_embed_cpu_s": 0.0,
            "eval_relax_cpu_s": 0.0,
            "eval_rocs_cpu_s": 0.0,
        }

    def set_monitor_active(self, flag: bool) -> None:
        self._in_monitor = flag

    def _patch(self, obj: Any, attr: str, replacement: Any) -> None:
        self._saved.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, replacement)

    def _log_training_molecules(
        self,
        epoch: int,
        scored_smiles: list[str],
        scores_df: pd.DataFrame,
        rewards: np.ndarray,
        diag: dict[str, list[float]],
    ) -> None:
        raw_smiles = self._state.get("raw_smiles") or scored_smiles
        obj_keys = list(self.explorer.env.getScorerKeys())
        flat_rewards = np.asarray(rewards, dtype=float).ravel()

        by_raw: dict[str, dict[str, Any]] = {}
        seen_canonical: set[str] = set()
        ha_vals: list[int] = []
        rotb_vals: list[int] = []
        n_filtered_size = 0

        for idx, smi in enumerate(scored_smiles):
            row = scores_df.iloc[idx]
            valid = int(row["Valid"]) if "Valid" in scores_df.columns else 0
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            canonical = Chem.MolToSmiles(mol) if mol is not None else ""
            if mol is not None and valid == 1 and canonical and canonical not in seen_canonical:
                seen_canonical.add(canonical)
                ha = int(rdMolDescriptors.CalcNumHeavyAtoms(mol))
                rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
                ha_vals.append(ha)
                rotb_vals.append(rotb)
                if ha > self._max_ha or rotb > self._max_rotb:
                    n_filtered_size += 1
            entry: dict[str, Any] = {
                "Canonical": canonical,
                "Valid": valid,
                "Desired": int(row["Desired"]) if "Desired" in scores_df.columns else 0,
                "Reward": round(float(flat_rewards[idx]), 6) if idx < len(flat_rewards) else 0.0,
            }
            for key in obj_keys:
                val = row[key] if key in scores_df.columns else 0.0
                entry[key] = round(float(val), 6) if pd.notna(val) else 0.0
            for dkey, dvals in diag.items():
                entry[dkey] = round(float(dvals[idx]), 6) if idx < len(dvals) and valid == 1 else 0.0
            by_raw[smi] = entry

        self._state["n_valid_unique"] = len(seen_canonical)
        self._state["n_filtered_size"] = n_filtered_size
        self._state["mean_ha"] = float(np.mean(ha_vals)) if ha_vals else 0.0
        self._state["mean_rotb"] = float(np.mean(rotb_vals)) if rotb_vals else 0.0

        seen: set[str] = set()
        records: list[dict[str, Any]] = []
        for draw_idx, smi in enumerate(raw_smiles):
            dup = int(smi in seen)
            seen.add(smi)
            matched = by_raw.get(smi)
            if matched is None:
                rec: dict[str, Any] = {
                    "Epoch": epoch,
                    "DrawIdx": draw_idx,
                    "SMILES": smi,
                    "Canonical": "",
                    "Valid": 0,
                    "Desired": 0,
                    "DuplicateInBatch": dup,
                }
                for key in obj_keys:
                    rec[key] = 0.0
                for dkey in diag:
                    rec[dkey] = 0.0
                rec["Reward"] = 0.0
            else:
                rec = {
                    "Epoch": epoch,
                    "DrawIdx": draw_idx,
                    "SMILES": smi,
                    "Canonical": matched["Canonical"],
                    "Valid": matched["Valid"],
                    "Desired": matched["Desired"],
                    "DuplicateInBatch": dup,
                }
                for key in obj_keys:
                    rec[key] = matched[key]
                for dkey in diag:
                    rec[dkey] = matched[dkey]
                rec["Reward"] = matched["Reward"]
            records.append(rec)

        self.train_writer.append_frame(pd.DataFrame(records))

    def on_epoch_logged(
        self,
        epoch: int,
        monitor_sample_s: float,
        monitor_metrics_s: float,
        monitor_io_s: float,
    ) -> None:
        if not self.active:
            return
        t0 = self._state.get("epoch_t0")
        total_s = (time.perf_counter() - t0) if t0 is not None else 0.0
        s = self._state

        wall_buckets = (
            float(s["evolve_rnn_s"]),
            float(s["evolve_decode_dedup_s"]),
            float(s["train_smiles_parse_s"]),
            float(s["train_embed_workers_s"]),
            float(s["train_embed_merge_s"]),
            float(s["train_relax_read_s"]),
            float(s["train_relax_workers_s"]),
            float(s["train_relax_write_s"]),
            float(s["train_sdf_read_s"]),
            float(s["train_rocs_workers_s"]),
            float(s["train_rocs_overhead_s"]),
            float(s["train_sa_s"]),
            float(s["train_qed_s"]),
            float(s["reward_scheme_s"]),
            float(s["fair_log_s"]),
            float(s["pg_backward_s"]),
            float(s["eval_sample_s"]),
            float(s["eval_embed_workers_s"]),
            float(s["eval_embed_merge_s"]),
            float(s["eval_relax_read_s"]),
            float(s["eval_relax_workers_s"]),
            float(s["eval_relax_write_s"]),
            float(s["eval_sdf_read_s"]),
            float(s["eval_rocs_workers_s"]),
            float(s["eval_other_s"]),
            float(monitor_sample_s),
            float(monitor_metrics_s),
            float(monitor_io_s),
        )
        accounted_s = sum(wall_buckets)
        unaccounted_s = total_s - accounted_s

        par_wall_s = (
            float(s["train_embed_workers_s"])
            + float(s["train_relax_workers_s"])
            + float(s["train_rocs_workers_s"])
            + float(s["eval_embed_workers_s"])
            + float(s["eval_relax_workers_s"])
            + float(s["eval_rocs_workers_s"])
        )
        serial_wall_s = max(0.0, accounted_s - par_wall_s)
        par_cpu_s = (
            float(s["train_embed_cpu_s"])
            + float(s["train_relax_cpu_s"])
            + float(s["train_rocs_cpu_s"])
            + float(s["eval_embed_cpu_s"])
            + float(s["eval_relax_cpu_s"])
            + float(s["eval_rocs_cpu_s"])
        )
        n_canon = int(s["n_canonical_unique"])
        n_confs = int(s["n_confs"])

        row: dict[str, Any] = {
            "Epoch": epoch,
            "n_workers": int(s["n_workers"]),
            "n_raw": int(s["n_raw"]),
            "n_scored_raw_unique": int(s["n_scored_raw_unique"]),
            "n_canonical_unique": n_canon,
            "n_valid_unique": int(s["n_valid_unique"]),
            "n_filtered_size": int(s["n_filtered_size"]),
            "mean_ha": round(float(s["mean_ha"]), 2),
            "mean_rotb": round(float(s["mean_rotb"]), 2),
            "n_confs": n_confs,
            "mean_confs_per_mol": round(n_confs / n_canon, 2) if n_canon else 0.0,
            # 28 mutually exclusive wall-clock buckets
            "evolve_rnn_s": round(float(s["evolve_rnn_s"]), 3),
            "evolve_decode_dedup_s": round(float(s["evolve_decode_dedup_s"]), 3),
            "train_smiles_parse_s": round(float(s["train_smiles_parse_s"]), 3),
            "train_embed_workers_s": round(float(s["train_embed_workers_s"]), 3),
            "train_embed_merge_s": round(float(s["train_embed_merge_s"]), 3),
            "train_relax_read_s": round(float(s["train_relax_read_s"]), 3),
            "train_relax_workers_s": round(float(s["train_relax_workers_s"]), 3),
            "train_relax_write_s": round(float(s["train_relax_write_s"]), 3),
            "train_sdf_read_s": round(float(s["train_sdf_read_s"]), 3),
            "train_rocs_workers_s": round(float(s["train_rocs_workers_s"]), 3),
            "train_rocs_overhead_s": round(float(s["train_rocs_overhead_s"]), 3),
            "train_sa_s": round(float(s["train_sa_s"]), 3),
            "train_qed_s": round(float(s["train_qed_s"]), 3),
            "reward_scheme_s": round(float(s["reward_scheme_s"]), 3),
            "fair_log_s": round(float(s["fair_log_s"]), 3),
            "pg_backward_s": round(float(s["pg_backward_s"]), 3),
            "eval_sample_s": round(float(s["eval_sample_s"]), 3),
            "eval_embed_workers_s": round(float(s["eval_embed_workers_s"]), 3),
            "eval_embed_merge_s": round(float(s["eval_embed_merge_s"]), 3),
            "eval_relax_read_s": round(float(s["eval_relax_read_s"]), 3),
            "eval_relax_workers_s": round(float(s["eval_relax_workers_s"]), 3),
            "eval_relax_write_s": round(float(s["eval_relax_write_s"]), 3),
            "eval_sdf_read_s": round(float(s["eval_sdf_read_s"]), 3),
            "eval_rocs_workers_s": round(float(s["eval_rocs_workers_s"]), 3),
            "eval_other_s": round(float(s["eval_other_s"]), 3),
            "monitor_sample_s": round(float(monitor_sample_s), 3),
            "monitor_metrics_s": round(float(monitor_metrics_s), 3),
            "monitor_io_s": round(float(monitor_io_s), 3),
            # Closure & scaling totals
            "accounted_s": round(accounted_s, 3),
            "unaccounted_s": round(unaccounted_s, 3),
            "epoch_total_s": round(total_s, 3),
            "train_embed_cpu_s": round(float(s["train_embed_cpu_s"]), 3),
            "train_embed_eff_cores": ScorerTimings.eff_cores(
                float(s["train_embed_cpu_s"]), float(s["train_embed_workers_s"])
            ),
            "train_embed_shard_max_s": round(float(s["train_embed_shard_max_s"]), 3),
            "train_embed_shard_min_s": round(float(s["train_embed_shard_min_s"]), 3),
            "train_relax_cpu_s": round(float(s["train_relax_cpu_s"]), 3),
            "train_relax_eff_cores": ScorerTimings.eff_cores(
                float(s["train_relax_cpu_s"]), float(s["train_relax_workers_s"])
            ),
            "train_relax_conf_max_s": round(float(s["train_relax_conf_max_s"]), 3),
            "train_rocs_cpu_s": round(float(s["train_rocs_cpu_s"]), 3),
            "train_rocs_eff_cores": ScorerTimings.eff_cores(
                float(s["train_rocs_cpu_s"]), float(s["train_rocs_workers_s"])
            ),
            "train_rocs_mol_max_s": round(float(s["train_rocs_mol_max_s"]), 3),
            "train_rocs_mol_p95_s": round(float(s["train_rocs_mol_p95_s"]), 3),
            "train_rocs_timeouts": int(s["train_rocs_timeouts"]),
            "eval_embed_cpu_s": round(float(s["eval_embed_cpu_s"]), 3),
            "eval_relax_cpu_s": round(float(s["eval_relax_cpu_s"]), 3),
            "eval_rocs_cpu_s": round(float(s["eval_rocs_cpu_s"]), 3),
            "eval_rocs_eff_cores": ScorerTimings.eff_cores(
                float(s["eval_rocs_cpu_s"]), float(s["eval_rocs_workers_s"])
            ),
            "epoch_parallel_wall_s": round(par_wall_s, 3),
            "epoch_serial_wall_s": round(serial_wall_s, 3),
            "epoch_parallel_cpu_s": round(par_cpu_s, 3),
            "epoch_eff_cores": ScorerTimings.eff_cores(par_cpu_s, par_wall_s),
            "epoch_serial_frac": round(serial_wall_s / total_s, 4) if total_s > 1e-9 else 0.0,
        }
        self.timing_writer.append_row(row)
        logger.info(
            "epoch %d timing: total=%.1fs eff_cores=%.2f serial=%.1f%% unacc=%.3fs "
            "(emb=%.1f rel=%.1f rocs=%.1f pg=%.2f fair=%.2f eval=%.1f mon=%.2f)",
            epoch,
            row["epoch_total_s"],
            row["epoch_eff_cores"],
            100.0 * row["epoch_serial_frac"],
            row["unaccounted_s"],
            row["train_embed_workers_s"] + row["train_embed_merge_s"],
            row["train_relax_workers_s"] + row["train_relax_read_s"] + row["train_relax_write_s"],
            row["train_rocs_workers_s"] + row["train_rocs_overhead_s"],
            row["pg_backward_s"],
            row["fair_log_s"],
            row["eval_sample_s"]
            + row["eval_embed_workers_s"]
            + row["eval_relax_workers_s"]
            + row["eval_rocs_workers_s"]
            + row["eval_other_s"],
            row["monitor_sample_s"] + row["monitor_metrics_s"] + row["monitor_io_s"],
        )
        if (st := scorer_timings(self.explorer.env)) is not None:
            st.clear_samples()
        self._reset_epoch()

    def __enter__(self) -> _TrainingTelemetry:
        if not self.active:
            return self
        explorer = self.explorer
        agent = explorer.agent
        env = explorer.env
        orig_forward = explorer.forward
        orig_pg = explorer.policy_gradient
        orig_get_rewards = env.getRewards
        orig_get_scores = env.getScores
        orig_reward_scheme = env.rewardScheme
        orig_agent_sample = agent.sample

        for scorer in getattr(env, "scorers", ()):
            if isinstance(getattr(scorer, "timings", None), ScorerTimings):
                continue
            key = scorer_key(scorer)
            orig_scorer_get = scorer.getScores

            def _make_scorer_wrapper(fn: Any, obj_key: str) -> Any:
                def _wrapped_scorer_get(*args: Any, **kwargs: Any) -> Any:
                    t0 = time.perf_counter()
                    out = fn(*args, **kwargs)
                    dt = time.perf_counter() - t0
                    if self._in_train_rewards:
                        if obj_key == "SA":
                            self._state["train_sa_s"] += dt
                        elif obj_key == "QED":
                            self._state["train_qed_s"] += dt
                    return out

                return _wrapped_scorer_get

            self._patch(scorer, "getScores", _make_scorer_wrapper(orig_scorer_get, key))

        def _wrapped_forward() -> tuple[Any, Any]:
            self._state["epoch_t0"] = time.perf_counter()
            captured_seqs: list[torch.Tensor] = []
            evolve_rnn_s = 0.0
            orig_evolve = agent.evolve

            def _capture_evolve(*args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal evolve_rnn_s
                t_ev = time.perf_counter()
                seq = orig_evolve(*args, **kwargs)
                evolve_rnn_s += time.perf_counter() - t_ev
                captured_seqs.append(seq.detach().cpu())
                return seq

            agent.evolve = _capture_evolve
            t0 = time.perf_counter()
            try:
                smiles, seqs = orig_forward()
            finally:
                agent.evolve = orig_evolve
            forward_wall = time.perf_counter() - t0
            self._state["evolve_rnn_s"] = evolve_rnn_s
            self._state["evolve_decode_dedup_s"] = max(0.0, forward_wall - evolve_rnn_s)

            t_raw = time.perf_counter()
            if captured_seqs:
                full_seqs = torch.cat(captured_seqs, dim=0)[: explorer.nSamples, :]
                raw = [agent.voc.decode(s, is_tk=False) for s in full_seqs]
            else:
                raw = list(smiles)
            self._state["fair_log_s"] += time.perf_counter() - t_raw
            self._state["raw_smiles"] = raw
            self._state["n_raw"] = len(raw)
            self._state["n_scored_raw_unique"] = len(smiles)
            return smiles, seqs

        def _wrapped_get_scores(smiles: Any, *args: Any, **kwargs: Any) -> pd.DataFrame:
            timings = scorer_timings(env)
            before = timings.snapshot() if timings is not None else ScorerSnapshot()
            sa_before = float(self._state["train_sa_s"])
            qed_before = float(self._state["train_qed_s"])
            t0 = time.perf_counter()
            scores_df = orig_get_scores(smiles, *args, **kwargs)
            wall = time.perf_counter() - t0
            delta = timings.delta(before) if timings is not None else ScorerTimings()
            if self._in_train_rewards:
                sa_dt = float(self._state["train_sa_s"]) - sa_before
                qed_dt = float(self._state["train_qed_s"]) - qed_before
                self._state["train_embed_workers_s"] += delta.embed_workers_s
                self._state["train_embed_merge_s"] += delta.embed_merge_s
                self._state["train_relax_read_s"] += delta.relax_read_s
                self._state["train_relax_workers_s"] += delta.relax_workers_s
                self._state["train_relax_write_s"] += delta.relax_write_s
                self._state["train_sdf_read_s"] += delta.sdf_read_s
                self._state["train_rocs_workers_s"] += delta.rocs_workers_s
                self._state["train_rocs_overhead_s"] += delta.rocs_overhead_s
                self._state["train_smiles_parse_s"] += max(
                    0.0, wall - delta.total_wall_s - sa_dt - qed_dt
                )
                self._state["train_embed_cpu_s"] += delta.embed_cpu_s
                self._state["train_embed_shard_max_s"] = max(
                    float(self._state["train_embed_shard_max_s"]), delta.embed_shard_max_s
                )
                if delta.embed_shard_min_s > 0.0:
                    prev_min = float(self._state["train_embed_shard_min_s"])
                    self._state["train_embed_shard_min_s"] = (
                        delta.embed_shard_min_s if prev_min == 0.0 else min(prev_min, delta.embed_shard_min_s)
                    )
                self._state["train_relax_cpu_s"] += delta.relax_cpu_s
                self._state["train_relax_conf_max_s"] = max(
                    float(self._state["train_relax_conf_max_s"]), delta.relax_conf_max_s
                )
                self._state["train_rocs_cpu_s"] += delta.rocs_cpu_s
                self._state["train_rocs_mol_max_s"] = max(
                    float(self._state["train_rocs_mol_max_s"]), delta.rocs_mol_max_s
                )
                self._state["train_rocs_mol_p95_s"] = max(
                    float(self._state["train_rocs_mol_p95_s"]), delta.rocs_mol_p95_s
                )
                self._state["train_rocs_timeouts"] += delta.rocs_timeouts
                self._state["n_workers"] = delta.n_workers
                self._state["n_canonical_unique"] += delta.n_unique
                self._state["n_confs"] += delta.n_confs
            else:
                eval_3d = (
                    delta.embed_workers_s
                    + delta.embed_merge_s
                    + delta.relax_read_s
                    + delta.relax_workers_s
                    + delta.relax_write_s
                    + delta.sdf_read_s
                    + delta.rocs_workers_s
                )
                self._state["eval_embed_workers_s"] += delta.embed_workers_s
                self._state["eval_embed_merge_s"] += delta.embed_merge_s
                self._state["eval_relax_read_s"] += delta.relax_read_s
                self._state["eval_relax_workers_s"] += delta.relax_workers_s
                self._state["eval_relax_write_s"] += delta.relax_write_s
                self._state["eval_sdf_read_s"] += delta.sdf_read_s
                self._state["eval_rocs_workers_s"] += delta.rocs_workers_s
                self._state["eval_other_s"] += max(0.0, wall - eval_3d)
                self._state["eval_embed_cpu_s"] += delta.embed_cpu_s
                self._state["eval_relax_cpu_s"] += delta.relax_cpu_s
                self._state["eval_rocs_cpu_s"] += delta.rocs_cpu_s
            return scores_df

        def _wrapped_reward_scheme(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            out = orig_reward_scheme(*args, **kwargs)
            if self._in_train_rewards:
                self._state["reward_scheme_s"] += time.perf_counter() - t0
            return out

        def _wrapped_get_rewards(smiles: Any, frags: Any = None) -> np.ndarray:
            self._in_train_rewards = True
            t_rew = time.perf_counter()
            try:
                rewards = orig_get_rewards(smiles, frags=frags)
            finally:
                self._in_train_rewards = False
            rew_wall = time.perf_counter() - t_rew

            t_log = time.perf_counter()
            scores_df = getattr(env, "scores", None)
            if isinstance(scores_df, pd.DataFrame):
                scored_list = list(smiles)
                diag = components(env, scored_list)
                self._log_training_molecules(
                    int(self._state["epoch"]), scored_list, scores_df, rewards, diag
                )
            log_wall = time.perf_counter() - t_log
            self._state["fair_log_s"] += log_wall
            self._state["get_rewards_and_log_s"] = rew_wall + log_wall
            return rewards

        def _wrapped_pg(
            smiles: Any = None,
            seqs: Any = None,
            epoch: int | None = None,
            epochs: int | None = None,
        ) -> float:
            self._state["epoch"] = int(epoch or 0)
            t0 = time.perf_counter()
            loss = orig_pg(smiles=smiles, seqs=seqs, epoch=epoch, epochs=epochs)
            pg_total = time.perf_counter() - t0
            self._state["pg_backward_s"] = max(
                0.0, pg_total - float(self._state["get_rewards_and_log_s"])
            )
            return loss

        def _wrapped_agent_sample(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            out = orig_agent_sample(*args, **kwargs)
            if not self._in_monitor and not self._in_train_rewards:
                self._state["eval_sample_s"] += time.perf_counter() - t0
            return out

        self._patch(explorer, "forward", _wrapped_forward)
        self._patch(explorer, "policy_gradient", _wrapped_pg)
        self._patch(env, "getScores", _wrapped_get_scores)
        self._patch(env, "rewardScheme", _wrapped_reward_scheme)
        self._patch(env, "getRewards", _wrapped_get_rewards)
        self._patch(agent, "sample", _wrapped_agent_sample)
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
        for scorer in scorers:
            if hasattr(scorer, "raw_frame"):
                prior_diag.update(scorer.raw_frame(prior_smiles))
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

    with _TrainingTelemetry(explorer, run_dir, cfg) as telemetry:
        monitor = _MetricsMonitor(
            str(run_dir / "rl"),
            save_smiles=True,
            agent=agent if cfg.monitor_sample_size > 0 else None,
            sample_size=cfg.monitor_sample_size,
            seed=cfg.seed,
            probe_dir=run_dir / "eval_probes" if cfg.monitor_sample_size > 0 else None,
            on_monitor_active=telemetry.set_monitor_active,
            on_epoch_logged=telemetry.on_epoch_logged,
        )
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
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Sample and score ``n_final`` molecules directly from the live trained policy."""
    timing: dict[str, Any] = {}
    try:
        t0 = time.perf_counter()
        smiles = sample(agent, cfg.n_final)
        timing["final_sample_s"] = round(time.perf_counter() - t0, 3)

        st = scorer_timings(env)
        before = st.snapshot() if st is not None else ScorerTimings()
        t1 = time.perf_counter()
        scores = env.getScores(smiles)
        timing["final_score_s"] = round(time.perf_counter() - t1, 3)
        if st is not None:
            timing["final_rocs_breakdown"] = st.delta(before).as_dict()
            st.clear_samples()

        diag = components(env, smiles)
        ratios = write_arm(
            run_dir / f"final_{STOP_ARM}.tsv",
            scores,
            smiles,
            diag,
            origin="run",
            seed=cfg.seed,
            compute_diversity=True,
        )
        if "diversity" in ratios and isinstance(ratios["diversity"], dict):
            timing["final_diversity_s"] = ratios["diversity"].get("elapsed_s", 0.0)
        return {STOP_ARM: ratios}, timing
    except Exception:
        logger.exception(
            "stop arm failed; rebuild later with: python -m _david.code.tools.score_arms %s",
            run_dir,
        )
        return {}, timing


def _pipeline(
    cfg: Config, run_dir: Path, resolved: dict[str, Any], manifest: Manifest, started: float
) -> int:
    pipeline_timing: dict[str, Any] = {"n_workers": resolve_workers(cfg.n_jobs)}
    scheme = reward_scheme(cfg.scheme, prtd_distance_metric=cfg.prtd_distance_metric)

    t_load = time.perf_counter()
    _, agent, prior = load_models(cfg)
    pipeline_timing["model_load_s"] = round(time.perf_counter() - t_load, 3)

    logger.info("sampling %d molecules from prior to calibrate thresholds", cfg.n_prior)
    t_ps = time.perf_counter()
    prior_smiles = sample(prior, cfg.n_prior)
    pipeline_timing["prior_sample_s"] = round(time.perf_counter() - t_ps, 3)

    t_env = time.perf_counter()
    references, env, thresholds, prior_scores, prior_diag, precomputed, cache_status = (
        _prepare_environment(cfg, run_dir, prior_smiles, scheme)
    )
    pipeline_timing["env_prepare_s"] = round(time.perf_counter() - t_env, 3)
    try:
        if (st := scorer_timings(env)) is not None:
            pipeline_timing["prior_rocs_breakdown"] = st.as_dict()
            st.clear_samples()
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

        t_train = time.perf_counter()
        summary = _train_policy(cfg, run_dir, agent, prior, env)
        pipeline_timing["train_total_s"] = round(time.perf_counter() - t_train, 3)

        stop_arms, stop_timing = _evaluate_stop_arm(cfg, run_dir, agent, env)
        arms.update(stop_arms)
        pipeline_timing.update(stop_timing)
        relaxation_summary = _relaxation_summary(env)
    finally:
        close_scorers(env)

    resolved.update(summary=summary, arms=arms)
    atomic_write_text(run_dir / "config.json", json.dumps(resolved, indent=2) + "\n")
    complete = stop_arm_complete(run_dir, cfg.n_final)
    if not complete:
        logger.error("incomplete stop arm: %s", STOP_ARM)
    manifest.update(
        summary=summary,
        arms=arms,
        timing=pipeline_timing,
        relaxation=relaxation_summary,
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
    cpu_threads = _configure_cpu_threads(cfg)
    use_double_precision_pickling()

    resolved: dict[str, Any] = {
        k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()
    }
    logger.info(
        "run directory %s (device=%s, gpus=%s, torch_threads=%d)",
        run_dir,
        DEFAULT_DEVICE,
        DEFAULT_GPUS,
        cpu_threads,
    )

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
