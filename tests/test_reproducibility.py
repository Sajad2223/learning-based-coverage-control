"""Reproducibility test: same seed → bitwise-identical metrics."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.agents import Agent, AgentConfig
from learned_density.controller.greedy import GreedyCoverageController
from learned_density.data.synthetic_poisson import SpatiotemporalPoissonProcess, StaticMultimodalConfig
from learned_density.density.kde import KDEDensity
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.runner import seed_everything
from learned_density.simulation.simulator import Simulator


def _run_once(seed: int) -> dict[str, float]:
    """Run a minimal experiment and return scalar metrics."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    env = build_simple_rect("repro", 5.0, 5.0, grid_resolution=0.5)

    cfg = StaticMultimodalConfig(
        means=[[2.5, 2.5]], bandwidths=[1.0], amplitudes=[1.0]
    )
    proc = SpatiotemporalPoissonProcess(env, cfg.build(), rng, max_rate=3.0)
    events = proc.sample(0.0, 20.0)

    density = KDEDensity()
    density.fit(events, env)

    agents = Agent.default_fleet(
        2, positions=[[1.0, 2.5], [4.0, 2.5]], v_maxes=[1.0, 1.0], dt=0.1
    )
    ctrl = GreedyCoverageController(env, density, dt=0.1)
    sim = Simulator(env, agents, ctrl, density)
    result = sim.run(n_steps=10, dt=0.1)

    return {
        "n_events": float(len(events)),
        "cost_mean": float(np.mean(result.cost_history)),
        "cost_final": float(result.cost_history[-1]),
    }


def test_identical_seeds_produce_identical_metrics():
    """Two runs with the same seed must return bitwise-identical results."""
    seed = 42
    m1 = _run_once(seed)
    m2 = _run_once(seed)

    for key in m1:
        assert m1[key] == m2[key], (
            f"Metric '{key}' differs: {m1[key]} vs {m2[key]}"
        )


def test_different_seeds_produce_different_n_events():
    """Different seeds should (almost always) yield different event counts."""
    m1 = _run_once(0)
    m2 = _run_once(999)
    # Statistically, these will differ almost always
    # (not a strict guarantee but highly reliable)
    assert m1["n_events"] != m2["n_events"] or m1["cost_mean"] != m2["cost_mean"]
