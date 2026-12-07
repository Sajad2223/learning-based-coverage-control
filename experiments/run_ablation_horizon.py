"""RL horizon ablation: sweep episode length, lambda_cov, lambda_smooth."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.data.synthetic_poisson import SpatiotemporalPoissonProcess, StaticMultimodalConfig
from learned_density.density.rl_estimator.trainer import RLDensityEstimator
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.runner import seed_everything
from learned_density.analysis.density_metrics import held_out_log_likelihood

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("results")


def run_one(seed: int, episode_length: int, lambda_cov: float, lambda_smooth: float) -> float:
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    env = build_simple_rect("synth", 5.0, 5.0, grid_resolution=1.0)
    rate_fn = StaticMultimodalConfig(
        means=[[2.5, 2.5]], bandwidths=[1.0], amplitudes=[1.0]
    ).build()
    proc = SpatiotemporalPoissonProcess(env, rate_fn, rng, max_rate=3.0)
    train_events = proc.sample(0.0, 30.0)[:100]
    test_events = proc.sample(30.0, 40.0)

    rl = RLDensityEstimator(
        grid_h=8,
        grid_w=8,
        episode_length=episode_length,
        lambda_cov=lambda_cov,
        lambda_smooth=lambda_smooth,
        seed=seed,
    )
    rl.fit(train_events, env)
    return held_out_log_likelihood(rl, test_events)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    episode_lengths = [20] if args.quick else [50, 100, 200, 500]
    lambda_covs = [0.1] if args.quick else [0.0, 0.05, 0.1, 0.5]
    lambda_smooths = [0.01] if args.quick else [0.0, 0.01, 0.05]

    results: list[dict] = []
    for ep in episode_lengths:
        for lcov in lambda_covs:
            for lsm in lambda_smooths:
                lls = [run_one(s, ep, lcov, lsm) for s in args.seeds]
                entry = {
                    "episode_length": ep,
                    "lambda_cov": lcov,
                    "lambda_smooth": lsm,
                    "ll_mean": float(np.mean(lls)),
                    "ll_std": float(np.std(lls)),
                }
                results.append(entry)
                logger.info(
                    "ep=%d lcov=%.2f lsm=%.3f LL=%.3f±%.3f",
                    ep, lcov, lsm, entry["ll_mean"], entry["ll_std"],
                )

    out = OUT_DIR / "logs" / "ablation_horizon"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.json").open("w") as f:
        json.dump(results, f, indent=2)

    logger.info("Horizon ablation complete")


if __name__ == "__main__":
    main()
