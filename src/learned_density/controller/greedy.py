"""Greedy coverage controller implementing locational-optimisation updates.

At each discrete step:
1. Compute the adjusted geodesic Voronoi partition.
2. For each agent, find the density-weighted centroid of its cell.
3. Move each agent one step toward its centroid along the geodesic.

The cost integrand is  d_g(p_i, q)^2 · ϕ(q).

References
----------
Cortes, Martinez, Karatas, Bullo (2004), IEEE TAC 49(8), Theorem 2.
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from learned_density.agents import Agent
from learned_density.density.base import DensityEstimator
from learned_density.environments.base import Environment
from learned_density.environments.movement_graph import nearest_node

from .base import CoverageController
from .voronoi import GeodesicVoronoi

logger = logging.getLogger(__name__)


class GreedyCoverageController(CoverageController):
    """Greedy (gradient-descent) coverage controller.

    Parameters
    ----------
    env : Environment
    density : DensityEstimator
    dt : float
        Simulation time step (s).
    """

    def __init__(
        self,
        env: Environment,
        density: DensityEstimator,
        dt: float = 0.1,
    ) -> None:
        super().__init__(env, density, dt)
        self._voronoi = GeodesicVoronoi(env)
        self._graph: nx.Graph | None = None

    def step(
        self,
        agents: list[Agent],
        t: float = 0.0,
    ) -> list[NDArray[np.float64]]:
        """Compute geodesic-centroid targets for each agent.

        Parameters
        ----------
        agents : list of Agent
        t : float  current simulation time

        Returns
        -------
        targets : list of shape-(2,) targets, one per agent
        """
        positions = np.array([a.position for a in agents], dtype=np.float64)
        v_maxes = np.array([a.v_max for a in agents], dtype=np.float64)

        grid = self.env.grid_points()
        phi = self.density.field(grid, t=t)

        graph = self._get_graph()

        targets: list[NDArray[np.float64]] = []
        for i in range(len(agents)):
            centroid = self._voronoi.mass_centroid(positions, v_maxes, phi, i)
            # Snap centroid to the nearest graph node so the target is reachable
            node = nearest_node(graph, centroid)
            targets.append(np.array(graph.nodes[node]["pos"], dtype=np.float64))

        return targets

    def _get_graph(self) -> nx.Graph:
        if self._graph is None:
            self._graph = self.env.movement_graph()  # type: ignore[assignment]
        return self._graph

    def run(
        self,
        agents: list[Agent],
        n_steps: int,
        t_start: float = 0.0,
        record_cost: bool = True,
    ) -> dict[str, object]:
        """Run the controller for ``n_steps`` steps.

        Parameters
        ----------
        agents : list of Agent
        n_steps : int
        t_start : float
        record_cost : bool  if True, record coverage cost at every step

        Returns
        -------
        history : dict with keys ``positions`` (list per step) and ``cost``
                  (list of floats, only if ``record_cost=True``)
        """
        positions_history: list[list[NDArray[np.float64]]] = []
        cost_history: list[float] = []

        from learned_density.environments.movement_graph import graph_shortest_path

        graph = self._get_graph()
        # Snap all agents to the graph on first call
        for agent in agents:
            if agent.node_idx is None:
                agent.snap_to_graph(graph)

        t = t_start
        for step in range(n_steps):
            targets = self.step(agents, t=t)

            # Move agents along graph edges toward their target nodes
            for agent, tgt in zip(agents, targets):
                tgt_node = nearest_node(graph, tgt)
                path = graph_shortest_path(graph, agent.node_idx, tgt_node)  # type: ignore[arg-type]
                max_hops = max(1, round(agent.v_max * self.dt / self.env.grid_resolution))
                agent.advance_on_graph(graph, path, max_hops=max_hops)

            if record_cost:
                cost_history.append(self.coverage_cost(agents, t=t))

            positions_history.append([a.position for a in agents])
            t += self.dt

            if step % 50 == 0:
                cost_str = f"{cost_history[-1]:.4f}" if cost_history else "n/a"
                logger.debug("Step %d/%d  cost=%s", step, n_steps, cost_str)

        return {
            "positions": positions_history,
            "cost": cost_history,
            "t_final": t,
        }
