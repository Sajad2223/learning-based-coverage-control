"""Tests for the greedy coverage controller."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.agents import Agent, AgentConfig
from learned_density.controller.greedy import GreedyCoverageController
from learned_density.density.oracle import OracleDensity
from learned_density.density.uniform import UniformDensity
from learned_density.environments.builder import build_simple_rect


@pytest.fixture
def env():
    return build_simple_rect("ctrl_test", 6.0, 6.0, grid_resolution=0.5)


@pytest.fixture
def uniform_density(env):
    d = UniformDensity()
    d.fit([], env)
    return d


@pytest.fixture
def agents():
    return Agent.default_fleet(
        2,
        positions=[[1.0, 3.0], [5.0, 3.0]],
        v_maxes=[1.0, 1.0],
        dt=0.1,
    )


def test_step_returns_targets_for_each_agent(env, uniform_density, agents):
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    targets = ctrl.step(agents)
    assert len(targets) == 2
    for t in targets:
        assert t.shape == (2,)


def test_targets_inside_environment(env, uniform_density, agents):
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    targets = ctrl.step(agents)
    bb = env.bounding_box()
    for t in targets:
        assert bb[0] - 0.1 <= t[0] <= bb[2] + 0.1
        assert bb[1] - 0.1 <= t[1] <= bb[3] + 0.1


def test_coverage_cost_positive(env, uniform_density, agents):
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    cost = ctrl.coverage_cost(agents)
    assert cost > 0
    assert np.isfinite(cost)


def test_cost_decreases_over_steps(env, uniform_density):
    """Cost should generally decrease as agents move to optimal positions."""
    agents = Agent.default_fleet(
        2, positions=[[0.2, 0.2], [0.3, 0.3]], dt=0.1
    )
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    cost_init = ctrl.coverage_cost(agents)
    history = ctrl.run(agents, n_steps=20, record_cost=True)
    cost_final = history["cost"][-1]
    # Cost should decrease or stay within tolerance
    assert cost_final <= cost_init * 1.05, (
        f"Cost increased: {cost_init:.4f} → {cost_final:.4f}"
    )


def test_run_returns_history_structure(env, uniform_density, agents):
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    history = ctrl.run(agents, n_steps=5)
    assert "positions" in history
    assert "cost" in history
    assert len(history["positions"]) == 5
    assert len(history["cost"]) == 5


def test_single_agent_moves_toward_centroid(env, uniform_density):
    """A single agent on uniform density should move toward the spatial centroid."""
    agent = Agent(AgentConfig(agent_id=0, initial_position=[0.5, 0.5], v_max=2.0), dt=0.1)
    ctrl = GreedyCoverageController(env, uniform_density, dt=0.1)
    bb = env.bounding_box()
    centre = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
    ctrl.run([agent], n_steps=30)
    dist_to_centre = float(np.linalg.norm(agent.position - centre))
    assert dist_to_centre < 2.0, f"Agent not converging to centre: pos={agent.position}"
