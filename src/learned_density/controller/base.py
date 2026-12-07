"""Abstract base class for coverage controllers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from learned_density.agents import Agent
    from learned_density.density.base import DensityEstimator
    from learned_density.environments import Environment


class CoverageController(ABC):
    """Abstract coverage controller.

    A controller receives the current agent positions and a density estimate,
    and outputs a target position (or control action) for each agent.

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
        self.env = env
        self.density = density
        self.dt = dt

    @abstractmethod
    def step(
        self,
        agents: list[Agent],
        t: float = 0.0,
    ) -> list[NDArray[np.float64]]:
        """Compute target positions for all agents.

        Parameters
        ----------
        agents : list of Agent
        t : float  current simulation time

        Returns
        -------
        targets : list of shape-(2,) target positions, one per agent
        """

    def coverage_cost(
        self,
        agents: list[Agent],
        t: float = 0.0,
    ) -> float:
        """Evaluate the coverage cost H = ∫_Q min_i d_g(p_i, q)^2 ϕ(q) dq.

        Uses the discretised grid and the density estimator.

        Parameters
        ----------
        agents : list of Agent
        t : float

        Returns
        -------
        float
        """
        from learned_density.environments.geodesic import geodesic_field

        grid = self.env.grid_points()
        phi = self.density.field(grid, t=t)
        n_grid = len(grid)

        # For each grid point find the minimum weighted distance
        min_cost = np.full(n_grid, np.inf, dtype=np.float64)
        for agent in agents:
            dists = geodesic_field(self.env, agent.position, grid)
            cost = dists**2 * phi
            np.minimum(min_cost, cost, out=min_cost)

        cell_area = self.env.grid_resolution**2
        return float(np.sum(min_cost) * cell_area)
