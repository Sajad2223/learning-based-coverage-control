"""Tests for the MPC controller (falls back to greedy when CasADi absent)."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.agents import Agent, AgentConfig
from learned_density.controller.mpc import MPCCoverageController
from learned_density.density.uniform import UniformDensity
from learned_density.environments.builder import build_simple_rect


@pytest.fixture
def env():
    return build_simple_rect("mpc_test", 5.0, 5.0, grid_resolution=0.5)


def test_mpc_step_returns_targets(env):
    density = UniformDensity()
    density.fit([], env)
    ctrl = MPCCoverageController(env, density, dt=0.1, horizon=3)
    agents = Agent.default_fleet(2, [[1.0, 1.0], [4.0, 4.0]], dt=0.1)
    targets = ctrl.step(agents)
    assert len(targets) == 2
    for t in targets:
        assert t.shape == (2,)


def test_mpc_coverage_cost_finite(env):
    density = UniformDensity()
    density.fit([], env)
    ctrl = MPCCoverageController(env, density, dt=0.1)
    agents = Agent.default_fleet(1, [[2.5, 2.5]], dt=0.1)
    cost = ctrl.coverage_cost(agents)
    assert np.isfinite(cost)
    assert cost > 0
