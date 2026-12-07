"""Tests for the simulation engine."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.agents import Agent, AgentConfig
from learned_density.controller.greedy import GreedyCoverageController
from learned_density.density.uniform import UniformDensity
from learned_density.environments.builder import build_simple_rect
from learned_density.simulation.simulator import Simulator


@pytest.fixture
def env():
    return build_simple_rect("sim_test", 5.0, 5.0, grid_resolution=0.5)


@pytest.fixture
def setup(env):
    density = UniformDensity()
    density.fit([], env)
    agents = Agent.default_fleet(2, [[1.0, 2.5], [4.0, 2.5]], dt=0.1)
    controller = GreedyCoverageController(env, density, dt=0.1)
    return env, density, agents, controller


def test_simulator_run_produces_cost_history(setup):
    env, density, agents, controller = setup
    sim = Simulator(env, agents, controller, density)
    result = sim.run(n_steps=10, dt=0.1)
    assert len(result.cost_history) == 10
    assert all(np.isfinite(c) for c in result.cost_history)
    assert all(c > 0 for c in result.cost_history)


def test_simulator_positions_shape(setup):
    env, density, agents, controller = setup
    sim = Simulator(env, agents, controller, density)
    result = sim.run(n_steps=5, dt=0.1)
    assert len(result.position_history) == 5
    for step_positions in result.position_history:
        assert len(step_positions) == 2  # 2 agents
        for pos in step_positions:
            assert pos.shape == (2,)


def test_simulator_snapshots_captured(setup):
    env, density, agents, controller = setup
    sim = Simulator(env, agents, controller, density, snapshot_steps=[0, 4])
    result = sim.run(n_steps=10, dt=0.1)
    assert 0 in result.density_snapshots
    assert 4 in result.density_snapshots


def test_simulator_with_event_source(setup, env):
    env, density, agents, controller = setup
    from learned_density.data.schemas import Event

    counter = [0]

    def event_src(t0: float, t1: float):
        counter[0] += 1
        return [Event(event_id=f"e{counter[0]}", timestamp=t0, x=2.5, y=2.5)]

    sim = Simulator(env, agents, controller, density, event_source=event_src)
    result = sim.run(n_steps=5, dt=0.1)
    assert counter[0] == 5  # called once per step


def test_simulator_cost_finite_after_many_steps(setup):
    env, density, agents, controller = setup
    sim = Simulator(env, agents, controller, density)
    result = sim.run(n_steps=50, dt=0.1)
    assert all(np.isfinite(c) for c in result.cost_history)
