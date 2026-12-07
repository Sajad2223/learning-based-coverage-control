"""Tests for the RL density estimator wrapper."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.density.rl_estimator.trainer import RLDensityEstimator
from learned_density.density.oracle import OracleDensity
from learned_density.environments.builder import build_simple_rect
from learned_density.controller.greedy import GreedyCoverageController
from learned_density.data.schemas import Event


@pytest.fixture
def env():
    return build_simple_rect("rl_trainer_test", 5.0, 5.0, grid_resolution=1.0)


@pytest.fixture
def rl_estimator():
    return RLDensityEstimator(grid_h=8, grid_w=8, episode_length=5, seed=0)


def test_rl_fit_and_predict(rl_estimator, env):
    events = [
        Event(event_id=f"e{i}", timestamp=float(i), x=2.5, y=2.5)
        for i in range(10)
    ]
    rl_estimator.fit(events, env)
    q = env.grid_points()[:4]
    phi = rl_estimator.predict(q)
    assert phi.shape == (4,)
    assert np.all(phi > 0)


def test_rl_field_positive(rl_estimator, env):
    rl_estimator.fit([], env)
    grid = env.grid_points()
    phi = rl_estimator.field(grid)
    assert phi.shape == (len(grid),)
    assert np.all(phi > 0)


def test_rl_uncertainty_zeros(rl_estimator, env):
    rl_estimator.fit([], env)
    q = env.grid_points()[:5]
    mean, std = rl_estimator.predict_with_uncertainty(q)
    assert np.all(std == 0.0)


def test_rl_interchangeable_with_gp_in_controller(rl_estimator, env):
    """RL estimator should drop in as a density in GreedyCoverageController."""
    rl_estimator.fit([], env)
    controller = GreedyCoverageController(env, rl_estimator, dt=0.1)
    from learned_density.agents import Agent, AgentConfig
    agent = Agent(AgentConfig(agent_id=0, initial_position=[1.0, 1.0]))
    cost = controller.coverage_cost([agent])
    assert np.isfinite(cost)
    assert cost > 0


def test_rl_save_load(rl_estimator, env, tmp_path):
    rl_estimator.fit([], env)
    path = tmp_path / "rl_est.pkl"
    rl_estimator.save(path)

    rl2 = RLDensityEstimator(grid_h=8, grid_w=8)
    rl2.load(path)
    grid = env.grid_points()[:3]
    phi1 = rl_estimator.predict(grid)
    phi2 = rl2.predict(grid)
    assert np.allclose(phi1, phi2, rtol=1e-5)
