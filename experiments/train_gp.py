"""Train and checkpoint a sparse GP density estimator.

Usage::

    python experiments/train_gp.py \
        --env configs/env/synthetic_mixed_dim.yaml \
        --density configs/density/gp_sparse.yaml \
        --n-events 5000 \
        --seed 0 \
        --output models/gp_sparse/
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.data.synthetic_poisson import (
    SpatiotemporalPoissonProcess,
    StaticMultimodalConfig,
)
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.environments.builder import build_from_config
from learned_density.simulation.runner import seed_everything

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="configs/env/synthetic_mixed_dim.yaml")
    parser.add_argument("--density", default="configs/density/gp_sparse.yaml")
    parser.add_argument("--n-events", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="models/gp_sparse/model.pt")
    args = parser.parse_args()

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    with open(args.env) as f:
        env_cfg = yaml.safe_load(f)
    with open(args.density) as f:
        den_cfg = yaml.safe_load(f)

    env = build_from_config(env_cfg)
    logger.info("Environment: %s", env)

    rate_fn = StaticMultimodalConfig(
        means=[[2.5, 2.5], [7.5, 2.5]],
        bandwidths=[0.8, 0.8],
        amplitudes=[1.0, 0.7],
    ).build()

    proc = SpatiotemporalPoissonProcess(env, rate_fn, rng, max_rate=3.0)
    events = proc.sample(0.0, 200.0)[: args.n_events]
    logger.info("Sampled %d events", len(events))

    gp = SparseGPDensity(
        num_inducing=int(den_cfg.get("num_inducing", 100)),
        kernel_name=str(den_cfg.get("kernel", "matern52")),
        learning_rate=float(den_cfg.get("learning_rate", 0.01)),
        num_epochs=int(den_cfg.get("num_epochs", 200)),
        ucb_beta=float(den_cfg.get("ucb_beta", 1.0)),
        rng=rng,
    )
    gp.fit(events, env)
    logger.info("GP training complete")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    gp.save(out)
    logger.info("Saved to %s", out)


if __name__ == "__main__":
    main()
