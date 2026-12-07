"""Kernel ablation: Matérn-5/2 vs Matérn-3/2 vs RBF, geodesic vs Euclidean."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.data.synthetic_poisson import SpatiotemporalPoissonProcess, StaticMultimodalConfig
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.density.oracle import OracleDensity
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.runner import seed_everything
from learned_density.analysis.density_metrics import all_density_metrics

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("results")


def run_one(seed: int, kernel: str, embedding: str, n_train: int, quick: bool) -> dict:
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    env = build_simple_rect("synth", 8.0, 8.0, grid_resolution=1.0 if quick else 0.5)
    rate_fn = StaticMultimodalConfig(
        means=[[2.0, 2.0], [6.0, 6.0]],
        bandwidths=[1.0, 1.0],
        amplitudes=[1.0, 0.8],
    ).build()

    proc = SpatiotemporalPoissonProcess(env, rate_fn, rng, max_rate=3.0)
    train_events = proc.sample(0.0, 100.0)[:n_train]
    test_events = proc.sample(100.0, 120.0)

    oracle = OracleDensity(rate_fn)
    oracle.fit([], env)
    grid = env.grid_points()
    oracle_vals = oracle.field(grid)

    gp = SparseGPDensity(
        num_inducing=10 if quick else 30,
        kernel_name=kernel,
        embedding=embedding,
        num_epochs=5 if quick else 80,
        rng=np.random.default_rng(seed),
    )
    gp.fit(train_events, env)
    return all_density_metrics(gp, test_events, grid, oracle_values=oracle_vals)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    kernels = ["matern52"] if args.quick else ["matern52", "matern32", "rbf"]
    embeddings = ["geodesic"] if args.quick else ["geodesic", "euclidean"]
    n_train = 200 if args.quick else 5000

    all_results: dict[str, dict[str, list[float]]] = {}
    for kernel in kernels:
        for emb in embeddings:
            key = f"{kernel}_{emb}"
            all_results[key] = {}
            for s in args.seeds:
                m = run_one(s, kernel, emb, n_train, args.quick)
                for metric, val in m.items():
                    all_results[key].setdefault(metric, []).append(val)
            logger.info(
                "%s: LL=%.3f ± %.3f",
                key,
                np.mean(all_results[key]["log_likelihood"]),
                np.std(all_results[key]["log_likelihood"]),
            )

    out = OUT_DIR / "logs" / "ablation_kernel"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.json").open("w") as f:
        json.dump(all_results, f, indent=2)

    # LaTeX table
    table_dir = OUT_DIR / "tables" / "ablation_kernel"
    table_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, mets in all_results.items():
        ll_vals = np.array(mets.get("log_likelihood", [0.0]))
        rmse_vals = np.array(mets.get("rmse", [0.0]))
        rows.append(
            f"{key} & {ll_vals.mean():.3f} & {rmse_vals.mean():.4f} \\\\"
        )
    with (table_dir / "kernel_ablation.tex").open("w") as f:
        f.write("\\begin{tabular}{lrr}\n\\toprule\n")
        f.write("Kernel & Log-likelihood & RMSE \\\\\n\\midrule\n")
        f.write("\n".join(rows) + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    logger.info("Kernel ablation complete")


if __name__ == "__main__":
    main()
