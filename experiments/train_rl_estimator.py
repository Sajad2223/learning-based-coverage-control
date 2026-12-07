"""Train the RL density estimator with PPO.

Usage::

    python experiments/train_rl_estimator.py \
        --env configs/env/synthetic_mixed_dim.yaml \
        --density configs/density/rl_estimator.yaml \
        --seed 0 \
        --output models/rl_estimator/
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.density.rl_estimator.trainer import RLDensityTrainer
from learned_density.environments.builder import build_from_config
from learned_density.simulation.runner import seed_everything

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="configs/env/synthetic_mixed_dim.yaml")
    parser.add_argument("--density", default="configs/density/rl_estimator.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="models/rl_estimator/")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--quick", action="store_true", help="1000 timesteps for smoke testing")
    args = parser.parse_args()

    seed_everything(args.seed)

    with open(args.env) as f:
        env_cfg = yaml.safe_load(f)
    with open(args.density) as f:
        den_cfg = yaml.safe_load(f)

    env = build_from_config(env_cfg)
    total_ts = 1000 if args.quick else int(den_cfg.get("total_timesteps", 5_000_000))

    trainer = RLDensityTrainer(
        env=env,
        grid_h=int(den_cfg.get("grid_h", 32)),
        grid_w=int(den_cfg.get("grid_w", 32)),
        episode_length=int(den_cfg.get("episode_length", 200)),
        lambda_cov=float(den_cfg.get("lambda_cov", 0.1)),
        lambda_smooth=float(den_cfg.get("lambda_smooth", 0.01)),
        total_timesteps=total_ts,
        n_envs=int(den_cfg.get("n_envs", 1)),
        learning_rate=float(den_cfg.get("learning_rate", 3e-4)),
        checkpoint_dir=Path(args.output),
        seed=args.seed,
    )
    resume = Path(args.resume) if args.resume else None
    trainer.train(resume_from=resume)
    logger.info("RL training complete")


if __name__ == "__main__":
    main()
