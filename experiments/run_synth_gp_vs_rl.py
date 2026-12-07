"""Experiment: GP vs RL density quality as a function of training events.

Produces learning curves (log-likelihood, RMSE, KL) for both estimators
on all three synthetic rate families.

Usage::

    python experiments/run_synth_gp_vs_rl.py --quick
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.data.synthetic_poisson import (
    SpatiotemporalPoissonProcess,
    StaticMultimodalConfig,
    DriftingMultimodalConfig,
    RegimeSwitchingConfig,
)
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.density.kde import KDEDensity
from learned_density.density.oracle import OracleDensity
from learned_density.density.rl_estimator.trainer import RLDensityEstimator
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.runner import seed_everything
from learned_density.analysis.density_metrics import all_density_metrics
from learned_density.viz.density_plots import plot_learning_curves
from learned_density.viz.greenhouse_plots import save_figure

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("results")


def build_rate_fn(family: str, env, rng):
    if family == "static_multimodal":
        return StaticMultimodalConfig(
            means=[[2.0, 2.0], [6.0, 6.0]],
            bandwidths=[1.0, 1.0],
            amplitudes=[1.0, 0.8],
        ).build()
    if family == "drifting_multimodal":
        return DriftingMultimodalConfig(
            means_0=[[2.0, 2.0], [6.0, 6.0]],
            amplitudes=[1.0, 0.8],
            amplitudes_drift=[[0.5, 0.5], [0.5, 0.5]],
            bandwidths=[1.0, 1.0],
            frequencies=[0.1, 0.15],
            phases=[0.0, 1.0],
        ).build()
    # regime_switching
    cfg_a = StaticMultimodalConfig(means=[[2.0, 2.0]], bandwidths=[1.0], amplitudes=[1.0])
    cfg_b = StaticMultimodalConfig(means=[[6.0, 6.0]], bandwidths=[1.0], amplitudes=[1.0])
    rate_fn, _ = RegimeSwitchingConfig(configs_a=cfg_a, configs_b=cfg_b).build(rng)
    return rate_fn


def run_one(seed: int, family: str, n_train_list: list[int], quick: bool) -> dict:
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    env = build_simple_rect("synth", 8.0, 8.0, grid_resolution=1.0 if quick else 0.5)
    rate_fn = build_rate_fn(family, env, rng)
    proc = SpatiotemporalPoissonProcess(env, rate_fn, rng, max_rate=3.0)
    all_events = proc.sample(0.0, 200.0)
    test_events = proc.sample(200.0, 250.0)

    grid = env.grid_points()
    oracle = OracleDensity(rate_fn)
    oracle.fit([], env)
    oracle_vals = oracle.field(grid)

    metrics_gp: dict[str, list[float]] = {"log_likelihood": [], "rmse": [], "kl_divergence": []}
    metrics_rl: dict[str, list[float]] = {"log_likelihood": [], "rmse": [], "kl_divergence": []}

    for n in n_train_list:
        train = all_events[:n]

        gp = SparseGPDensity(
            num_inducing=10 if quick else 30,
            num_epochs=5 if quick else 50,
            rng=np.random.default_rng(seed),
        )
        gp.fit(train, env)
        m_gp = all_density_metrics(gp, test_events, grid, oracle_values=oracle_vals)
        for k in metrics_gp:
            metrics_gp[k].append(m_gp.get(k, float("nan")))

        rl = RLDensityEstimator(grid_h=8, grid_w=8, episode_length=5, seed=seed)
        rl.fit(train, env)
        m_rl = all_density_metrics(rl, test_events, grid, oracle_values=oracle_vals)
        for k in metrics_rl:
            metrics_rl[k].append(m_rl.get(k, float("nan")))

    return {"gp_sparse": metrics_gp, "rl_estimator": metrics_rl}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    families = ["static_multimodal"] if args.quick else [
        "static_multimodal", "drifting_multimodal", "regime_switching"
    ]
    n_train_list = [50, 200] if args.quick else [100, 500, 1000, 5000, 10000]

    for family in families:
        all_results: dict[str, dict[str, list[list[float]]]] = {}
        for s in args.seeds:
            r = run_one(s, family, n_train_list, args.quick)
            for est_name, mets in r.items():
                all_results.setdefault(est_name, {})
                for k, vals in mets.items():
                    all_results[est_name].setdefault(k, []).append(vals)

        out = OUT_DIR / "logs" / f"synth_gp_vs_rl_{family}"
        out.mkdir(parents=True, exist_ok=True)
        with (out / "metrics.json").open("w") as f:
            json.dump(all_results, f)

        fig, ax = plt.subplots()
        lc_data = {
            name: {k: np.array(v) for k, v in mets.items()}
            for name, mets in all_results.items()
        }
        plot_learning_curves(lc_data, metric_key="log_likelihood", ax=ax,
                             n_events_axis=n_train_list)
        ax.set_title(f"GP vs RL — {family}")
        fig_dir = OUT_DIR / "figures" / "synth_gp_vs_rl"
        fig_dir.mkdir(parents=True, exist_ok=True)
        save_figure(fig, str(fig_dir), f"learning_curves_{family}")
        plt.close(fig)
        logger.info("Done: %s", family)


if __name__ == "__main__":
    main()
