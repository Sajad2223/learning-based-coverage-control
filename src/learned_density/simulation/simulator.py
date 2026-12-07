"""Simulation engine coupling agents, density estimators, and controllers."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from learned_density.agents import Agent
from learned_density.controller.base import CoverageController
from learned_density.data.schemas import Event
from learned_density.density.base import DensityEstimator
from learned_density.environments.base import Environment

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Container for simulation outputs.

    Parameters
    ----------
    cost_history : list of float  coverage cost at each step
    position_history : list of positions per agent per step
    density_snapshots : dict of {step: density array} at selected steps
    t_final : float
    """

    cost_history: list[float] = field(default_factory=list)
    position_history: list[list[NDArray[np.float64]]] = field(default_factory=list)
    density_snapshots: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    t_final: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "cost_history": self.cost_history,
            "n_steps": len(self.cost_history),
            "t_final": self.t_final,
        }


class Simulator:
    """Simulation engine for coverage control with learned density.

    Parameters
    ----------
    env : Environment
    agents : list of Agent
    controller : CoverageController
    density : DensityEstimator
    event_source : callable | None
        If provided, called as ``event_source(t, t + dt) -> list[Event]``
        at each step.  New events are fed to :meth:`density.update`.
    snapshot_steps : list of int | None
        Steps at which to record density snapshots.
    """

    def __init__(
        self,
        env: Environment,
        agents: list[Agent],
        controller: CoverageController,
        density: DensityEstimator,
        event_source: Any = None,
        snapshot_steps: list[int] | None = None,
    ) -> None:
        self.env = env
        self.agents = agents
        self.controller = controller
        self.density = density
        self.event_source = event_source
        self.snapshot_steps = set(snapshot_steps or [])

    def run(
        self,
        n_steps: int,
        dt: float = 0.1,
        t_start: float = 0.0,
    ) -> SimulationResult:
        """Run the simulation.

        Parameters
        ----------
        n_steps : int
        dt : float
        t_start : float

        Returns
        -------
        SimulationResult
        """
        from learned_density.environments.movement_graph import (
            graph_shortest_path,
            nearest_node,
        )

        graph = self.env.movement_graph()

        # Snap all agents to the nearest graph node before the first step
        for agent in self.agents:
            if agent.node_idx is None:
                agent.snap_to_graph(graph)  # type: ignore[arg-type]

        result = SimulationResult()
        t = t_start

        for step in range(n_steps):
            # 1. Optionally sample new events and update density
            if self.event_source is not None:
                new_events: list[Event] = self.event_source(t, t + dt)
                if new_events:
                    self.density.update(new_events)

            # 2. Compute targets (already snapped to graph nodes by controller)
            targets = self.controller.step(self.agents, t=t)

            # 3. Move agents along graph edges toward their target nodes
            for agent, tgt in zip(self.agents, targets):
                tgt_node = nearest_node(graph, tgt)
                path = graph_shortest_path(graph, agent.node_idx, tgt_node)  # type: ignore[arg-type]
                max_hops = max(1, round(agent.v_max * dt / self.env.grid_resolution))
                agent.advance_on_graph(graph, path, max_hops=max_hops)  # type: ignore[arg-type]

            # 4. Record
            cost = self.controller.coverage_cost(self.agents, t=t)
            result.cost_history.append(cost)
            result.position_history.append([a.position.copy() for a in self.agents])

            if step in self.snapshot_steps:
                grid = self.env.grid_points()
                result.density_snapshots[step] = self.density.field(grid, t=t)

            if step % 100 == 0:
                logger.debug("Step %d/%d  cost=%.4f  t=%.2f", step, n_steps, cost, t)

            t += dt

        result.t_final = t
        return result
