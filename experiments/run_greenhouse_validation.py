"""Greenhouse validation experiment.

Trains GP and RL estimators on the training split of the user's greenhouse
data and evaluates on the held-out test split.

Usage::

    python experiments/run_greenhouse_validation.py \
        --raw data/raw \
        --seed 0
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

from learned_density.data.greenhouse_loader import GreenhouseDataset, GreenhouseDatasetError
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.density.rl_estimator.trainer import RLDensityEstimator
from learned_density.environments.greenhouse import GreenhouseEnvironment
from learned_density.simulation.runner import seed_everything
from learned_density.analysis.density_metrics import held_out_log_likelihood
from learned_density.analysis.calibration import calibration_summary
from learned_density.viz.density_plots import plot_density_field, plot_pit_histogram
from learned_density.viz.greenhouse_plots import save_figure

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    raw_dir = Path(args.raw)
    if not raw_dir.exists():
        logger.error(
            "Raw data directory not found: %s\n"
            "Please follow data/README.md to place your greenhouse data.",
            raw_dir,
        )
        return

    try:
        dataset = GreenhouseDataset(raw_dir)
    except GreenhouseDatasetError as e:
        logger.error("Data loading failed:\n%s", e)
        return

    logger.info("Loaded %d experiments", len(dataset.experiment_ids))

    # Build environment from layout
    layout_candidates = list(raw_dir.glob("greenhouse_layout.*"))
    env = GreenhouseEnvironment.from_layout(layout_candidates[0])

    split = dataset.sequential_split()
    train_events = split.train.events
    test_events = split.test.events
    logger.info("Train: %d events, Test: %d events", len(train_events), len(test_events))

    n_inducing = 20 if args.quick else 50
    n_epochs = 10 if args.quick else 100

    results: dict[str, dict[str, float]] = {}
    fig_dir = OUT_DIR / "figures" / "greenhouse_validation"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir = OUT_DIR / "tables" / "greenhouse_validation"
    table_dir.mkdir(parents=True, exist_ok=True)

    # --- GP ---
    logger.info("Training GP estimator...")
    gp = SparseGPDensity(num_inducing=n_inducing, num_epochs=n_epochs, rng=rng)
    gp.fit(train_events, env)
    ll_gp = held_out_log_likelihood(gp, test_events)
    results["gp_sparse"] = {"log_likelihood": ll_gp}

    # Calibration (GP only)
    if test_events:
        grid = env.grid_points()
        positions = np.array([[e.x, e.y] for e in test_events[:200]])
        mu, sigma = gp.predict_with_uncertainty(positions)
        obs_proxy = gp.predict(positions)
        cal = calibration_summary(obs_proxy, mu, sigma)
        results["gp_sparse"]["sharpness"] = float(cal["sharpness"])

        # PIT histogram
        fig_pit, ax_pit = plt.subplots()
        plot_pit_histogram(cal["pit"], ax=ax_pit, estimator_name="GP")
        save_figure(fig_pit, str(fig_dir), "gp_pit_histogram")
        plt.close(fig_pit)

        # Density heatmap
        phi_gp = gp.field(grid)
        fig_heat, ax_heat = plt.subplots()
        plot_density_field(env, phi_gp, ax=ax_heat, title=r"GP $\hat{\phi}(q)$")
        save_figure(fig_heat, str(fig_dir), "gp_density_field")
        plt.close(fig_heat)

    # --- RL ---
    logger.info("Training RL estimator...")
    rl = RLDensityEstimator(grid_h=8, grid_w=8, episode_length=10, seed=args.seed)
    rl.fit(train_events, env)
    ll_rl = held_out_log_likelihood(rl, test_events)
    results["rl_estimator"] = {"log_likelihood": ll_rl}

    # Save metrics
    out_log = OUT_DIR / "logs" / "greenhouse_validation"
    out_log.mkdir(parents=True, exist_ok=True)
    with (out_log / "metrics.json").open("w") as f:
        json.dump(results, f, indent=2)

    # LaTeX table
    rows = [
        f"GP (Matérn-5/2) & {results['gp_sparse']['log_likelihood']:.2f} \\\\",
        f"RL estimator & {results['rl_estimator']['log_likelihood']:.2f} \\\\",
    ]
    with (table_dir / "held_out_ll.tex").open("w") as f:
        f.write("\\begin{tabular}{lr}\n\\toprule\n")
        f.write("Estimator & Held-out log-likelihood \\\\\n\\midrule\n")
        f.write("\n".join(rows) + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    logger.info("Results: %s", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
