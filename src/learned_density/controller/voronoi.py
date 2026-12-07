"""Adjusted geodesic Voronoi partition for heterogeneous-speed agents.

The speed-scaled Voronoi cell for agent i is

    V_i = { q ∈ Q : d_g(p_i, q) / v_i^max  ≤  d_g(p_j, q) / v_j^max  ∀ j ≠ i }

This is the *geodesic power diagram* weighted by agent speed.  We compute it
by discretising Q via the environment grid and assigning each grid point to
the agent that can reach it fastest.

References
----------
Cortes, Martinez, Karatas, Bullo (2004), "Coverage Control for Mobile Sensing
Networks", IEEE TAC 49(8).
"""
from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from learned_density.environments.base import Environment
from learned_density.environments.geodesic import geodesic_field

logger = logging.getLogger(__name__)


class GeodesicVoronoi:
    """Adjusted geodesic Voronoi partition.

    Parameters
    ----------
    env : Environment
    """

    def __init__(self, env: Environment) -> None:
        self.env = env

    def compute(
        self,
        positions: NDArray[np.float64],
        v_maxes: NDArray[np.float64],
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Compute the Voronoi partition over the environment grid.

        Parameters
        ----------
        positions : shape-(n_agents, 2)
        v_maxes   : shape-(n_agents,) maximum speeds

        Returns
        -------
        assignment : shape-(N,) int array mapping each grid point to its agent index
        scaled_dists : shape-(n_agents, N) speed-scaled geodesic distances
        """
        grid = self.env.grid_points()
        n_agents = len(positions)
        n_grid = len(grid)

        scaled = np.full((n_agents, n_grid), np.inf, dtype=np.float64)
        for i, (pos, v) in enumerate(zip(positions, v_maxes)):
            raw = geodesic_field(self.env, pos, grid)
            scaled[i] = raw / max(v, 1e-9)

        assignment = np.argmin(scaled, axis=0).astype(np.int64)
        logger.debug("Voronoi: %d grid points, %d agents", n_grid, n_agents)
        return assignment, scaled

    def cell_grid_points(
        self,
        positions: NDArray[np.float64],
        v_maxes: NDArray[np.float64],
        agent_idx: int,
    ) -> NDArray[np.float64]:
        """Return grid points belonging to agent ``agent_idx``'s cell.

        Parameters
        ----------
        positions : shape-(n_agents, 2)
        v_maxes   : shape-(n_agents,)
        agent_idx : int

        Returns
        -------
        points : shape-(M, 2)
        """
        grid = self.env.grid_points()
        assignment, _ = self.compute(positions, v_maxes)
        return grid[assignment == agent_idx]

    def mass_centroid(
        self,
        positions: NDArray[np.float64],
        v_maxes: NDArray[np.float64],
        density: NDArray[np.float64],
        agent_idx: int,
    ) -> NDArray[np.float64]:
        """Compute the density-weighted centroid of agent ``agent_idx``'s cell.

        The centroid is the minimiser of the localised coverage cost

            C_i(p) = ∫_{V_i} d_g(p, q)^2 ϕ(q) dq

        approximated as the density-weighted mean of cell grid points.

        Parameters
        ----------
        positions : shape-(n_agents, 2)
        v_maxes   : shape-(n_agents,)
        density   : shape-(N,) density values at grid points
        agent_idx : int

        Returns
        -------
        centroid : shape-(2,)
        """
        grid = self.env.grid_points()
        assignment, _ = self.compute(positions, v_maxes)
        mask = assignment == agent_idx
        cell_pts = grid[mask]
        cell_phi = density[mask]

        if len(cell_pts) == 0:
            return positions[agent_idx].copy()

        total_mass = float(np.sum(cell_phi))
        if total_mass < 1e-12:
            return cell_pts.mean(axis=0)

        centroid = np.average(cell_pts, weights=cell_phi, axis=0)
        return centroid.astype(np.float64)
