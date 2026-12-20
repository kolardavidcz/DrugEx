"""Rebuild a missing stop arm from a saved checkpoint: ``python -m _david.code.tools.score_arms <run>``."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from _david.code.rl.config import ROCS_PUBLISHED_MAX, Config
from _david.code.rl.infra.parallel import (
    check_pool,
    close_scorers,
    components,
    serial_run_refusal,
    stereo_components,
    use_double_precision_pickling,
)
from _david.code.rl.infra.provenance import STOP_ARM, atomic_write_text, stop_arm_complete
from _david.code.rl.objectives import build_environment, build_scorers, reward_scheme
from _david.code.rl.run import load_model, sample, seed_everything, write_arm
from drugex.data.corpus.vocabulary import VocSmiles

logger = logging.getLogger(__name__)


def recorded_thresholds(recorded: dict[str, Any]) -> list[float]:
    """Return recorded thresholds, rescaling legacy [0, 2] ROCS cuts onto [0, 1]."""
    stored = recorded["thresholds"]
    thresholds = (
        [float(stored[key]) for key in recorded["objectives"]]
        if isinstance(stored, dict)
        else [float(value) for value in stored]
    )
    scale = float(recorded.get("rocs_reward_scale", 1.0)) or 1.0
    if thresholds and scale != ROCS_PUBLISHED_MAX:
        thresholds[0] = thresholds[0] * scale / ROCS_PUBLISHED_MAX
    return thresholds


def rebuild(
    run_dir: Path,
    *,
    force: bool = False,
    n_jobs: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Resample and score ``final_desired_ratio_at_stop.tsv`` from the saved stop checkpoint."""
    run_dir = Path(run_dir)
    recorded = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Config.from_dict(recorded)
    if n_jobs is not None:
        cfg = replace(cfg, n_jobs=n_jobs)

    reference = run_dir / "reference.sdf"
    if not reference.is_file():
        raise SystemExit(f"{reference} is missing; cannot rebuild against the original bank")

    if not force and stop_arm_complete(run_dir, cfg.n_final):
        logger.info("stop arm is already complete; nothing to rebuild")
        return {}

    model_path = run_dir / "models" / f"{STOP_ARM}.pkg"
    if not model_path.is_file():
        logger.warning("no stop checkpoint at %s; skipping", model_path)
        return {}

    check_pool()
    if refusal := serial_run_refusal(cfg):
        raise SystemExit(refusal)
    use_double_precision_pickling()
    seed_everything(cfg.seed)

    scorers = build_scorers(cfg, [str(reference)])
    if recorded.get("minimize"):
        from _david.archive.code.mmff94s import RelaxingConformerGenerator

        scorers[0].conformer_generator = RelaxingConformerGenerator(
            cfg,
            minimize=True,
            dielectric=float(recorded.get("dielectric", 78.4)),
            dielectric_model=int(recorded.get("dielectric_model", 1)),
            max_iterations=int(recorded.get("max_iterations", 500)),
        )
    env = build_environment(
        scorers,
        recorded_thresholds(recorded),
        reward_scheme(cfg.scheme, prtd_distance_metric=cfg.resolved_prtd_metric()),
    )
    try:
        _, vocabulary = cfg.pretrained()
        voc = VocSmiles.fromFile(str(vocabulary), encode_frags=False)

        logger.info("rebuilding %s from %s", STOP_ARM, model_path.name)
        smiles = sample(load_model(voc, model_path), cfg.n_final)
        scores = env.getScores(smiles)
        diag = components(env, smiles)
        stereo_diag = stereo_components(env, smiles)
        ratios = write_arm(
            run_dir / f"final_{STOP_ARM}.tsv",
            scores,
            smiles,
            diag,
            stereo_diagnostics=stereo_diag,
            origin="rebuilt",
            seed=cfg.seed,
        )
    finally:
        close_scorers(env)
    rebuilt = {STOP_ARM: ratios}
    _update_manifest(run_dir, cfg, rebuilt)
    return rebuilt


def _update_manifest(run_dir: Path, cfg: Config, rebuilt: dict[str, dict[str, Any]]) -> None:
    path = run_dir / "manifest.json"
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.setdefault("arms", {}).update(rebuilt)
    manifest.pop("error", None)
    manifest["arms_rebuilt"] = sorted(rebuilt)
    manifest["state"] = "complete" if stop_arm_complete(run_dir, cfg.n_final) else "running"
    atomic_write_text(path, json.dumps(manifest, indent=2, default=str) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="rescore even if stop arm is complete")
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    for name, ratios in rebuild(args.run_dir, force=args.force, n_jobs=args.n_jobs).items():
        print(f"{name}: {ratios}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
