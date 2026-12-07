"""Experiment: plug each density estimator into the coverage controller.

Produces coverage cost vs time curves for: oracle, uniform, KDE, GP, RL.

Usage::

    python experiments/run_synth_oracle_vs_learned.py --seed 0 --quick
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.agents import Agent
from learned_density.controller.greedy import GreedyCoverageController
from learned_density.data.synthetic_poisson import (
    SpatiotemporalPoissonProcess,
    StaticMultimodalConfig,
)
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.density.kde import KDEDensity
from learned_density.density.oracle import OracleDensity
from learned_density.density.rl_estimator.trainer import RLDensityEstimator
from learned_density.density.uniform import UniformDensity
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.runner import seed_everything
from learned_density.simulation.simulator import Simulator
from learned_density.viz.controller_plots import plot_coverage_cost
from learned_density.viz.density_plots import plot_density_comparison, plot_field_with_trajectories
from learned_density.viz.greenhouse_plots import save_figure

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("results")


def run_one_seed(seed: int, quick: bool = False) -> tuple:
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    n_steps = 30 if quick else 200
    n_train = 200 if quick else 2000
    n_agents = 2
    dt = 0.1

    env = build_simple_rect("synth", 8.0, 8.0, grid_resolution=0.5 if quick else 0.25)

    rate_fn = StaticMultimodalConfig(
        means=[[2.0, 2.0], [6.0, 6.0]],
        bandwidths=[1.0, 1.0],
        amplitudes=[1.0, 0.8],
    ).build()

    proc = SpatiotemporalPoissonProcess(env, rate_fn, rng, max_rate=3.0)
    train_events = proc.sample(0.0, 50.0)[:n_train]

    estimators = {
        "oracle": OracleDensity(rate_fn),
        "uniform": UniformDensity(),
        "kde": KDEDensity(),
        "gp_sparse": SparseGPDensity(
            num_inducing=20 if quick else 50,
            num_epochs=20 if quick else 100,
            rng=rng,
        ),
        "rl_estimator": RLDensityEstimator(grid_h=8, grid_w=8, episode_length=20, seed=seed),
    }

    histories: dict[str, list[float]] = {}
    final_fields: dict[str, np.ndarray] = {}
    final_trajectories: dict[str, list] = {}
    grid = env.grid_points()

    for name, est in estimators.items():
        logger.info("Seed %d | estimator: %s", seed, name)
        est.fit(train_events, env)

        agents = Agent.default_fleet(
            n_agents,
            positions=[[1.0, 1.0], [7.0, 7.0]],
            dt=dt,
        )
        ctrl = GreedyCoverageController(env, est, dt=dt)
        sim = Simulator(env, agents, ctrl, est)
        result = sim.run(n_steps=n_steps, dt=dt)
        histories[name] = result.cost_history
        final_fields[name] = est.field(grid)
        final_trajectories[name] = result.position_history

    return histories, final_fields, final_trajectories, env, rate_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else args.seeds

    all_histories: dict[str, list[list[float]]] = {}
    last_fields: dict[str, np.ndarray] = {}
    last_trajectories: dict[str, list] = {}
    last_env = None
    last_rate_fn = None

    for s in seeds:
        h, fields, trajs, env, rate_fn = run_one_seed(s, quick=args.quick)
        for name, costs in h.items():
            all_histories.setdefault(name, []).append(costs)
        # Keep fields/trajectories from seed 0 for visualisation
        if last_env is None:
            last_fields = fields
            last_trajectories = trajs
            last_env = env
            last_rate_fn = rate_fn

    # Save results
    out = OUT_DIR / "logs" / "synth_oracle_vs_learned"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cost_histories.json").open("w") as f:
        json.dump(all_histories, f)

    # Metrics table
    rows = []
    for name, histories in all_histories.items():
        mean_costs = [h[-1] for h in histories]
        rows.append(f"{name} & {np.mean(mean_costs):.4f} & {np.std(mean_costs):.4f} \\\\")

    table_dir = OUT_DIR / "tables" / "synth_oracle_vs_learned"
    table_dir.mkdir(parents=True, exist_ok=True)
    with (table_dir / "coverage_cost.tex").open("w") as f:
        f.write("\\begin{tabular}{lrr}\n\\toprule\n")
        f.write("Estimator & Mean $\\mathcal{H}_\\infty$ & Std \\\\\n\\midrule\n")
        f.write("\n".join(rows) + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    fig_dir = OUT_DIR / "figures" / "synth_oracle_vs_learned"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: coverage cost vs time
    fig, ax = plt.subplots()
    plot_coverage_cost(all_histories, ax=ax, dt=0.1)
    ax.set_title("Coverage cost vs time")
    save_figure(fig, str(fig_dir), "coverage_cost")
    plt.close(fig)

    # Figure 2: density field comparison (oracle vs all estimators)
    if last_env is not None and last_rate_fn is not None:
        grid = last_env.grid_points()
        oracle_vals = last_fields.get("oracle", last_rate_fn(grid, 0.0))
        learned_fields = {k: v for k, v in last_fields.items() if k != "oracle"}
        fig_cmp = plot_density_comparison(last_env, oracle_vals, learned_fields)
        fig_cmp.suptitle("Density field comparison (seed 0, final step)", y=1.02)
        save_figure(fig_cmp, str(fig_dir), "density_field_comparison")
        plt.close(fig_cmp)

        # Figure 3: GP field with agent trajectories
        if "gp_sparse" in last_fields and "gp_sparse" in last_trajectories:
            fig_traj, ax_traj = plt.subplots(figsize=(5, 5))
            plot_field_with_trajectories(
                last_env,
                last_fields["gp_sparse"],
                last_trajectories["gp_sparse"],
                ax=ax_traj,
                title=r"GP $\hat{\phi}(q)$ with agent trajectories",
            )
            save_figure(fig_traj, str(fig_dir), "gp_field_with_trajectories")
            plt.close(fig_traj)

    logger.info("Saved figures and table to %s", OUT_DIR)


if __name__ == "__main__":
    main()
