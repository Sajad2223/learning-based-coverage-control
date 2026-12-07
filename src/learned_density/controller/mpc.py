"""Model-predictive coverage controller (stub for Phase 7).

Full MPC implementation requires CasADi/CVXPY and is populated in Phase 7.
The interface is identical to GreedyCoverageController so it drops in without
changing any experiment code.
"""
from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from learned_density.agents import Agent
from learned_density.density.base import DensityEstimator
from learned_density.environments.base import Environment

from .base import CoverageController
from .greedy import GreedyCoverageController

logger = logging.getLogger(__name__)


class MPCCoverageController(CoverageController):
    """MPC coverage controller (falls back to greedy when CasADi unavailable).

    Parameters
    ----------
    env : Environment
    density : DensityEstimator
    dt : float
    horizon : int
        Prediction horizon (steps).
    """

    def __init__(
        self,
        env: Environment,
        density: DensityEstimator,
        dt: float = 0.1,
        horizon: int = 10,
    ) -> None:
        super().__init__(env, density, dt)
        self.horizon = horizon
        self._fallback = GreedyCoverageController(env, density, dt)
        try:
            import casadi  # noqa: F401
            self._casadi_available = True
        except ImportError:
            logger.warning("CasADi not available; MPC controller falls back to greedy.")
            self._casadi_available = False

    def step(
        self,
        agents: list[Agent],
        t: float = 0.0,
    ) -> list[NDArray[np.float64]]:
        """Compute target positions.

        Falls back to the greedy controller when CasADi is unavailable.
        """
        if not self._casadi_available:
            return self._fallback.step(agents, t=t)
        return self._mpc_step(agents, t=t)

    def _mpc_step(
        self,
        agents: list[Agent],
        t: float,
    ) -> list[NDArray[np.float64]]:
        """Full MPC step using CasADi (placeholder)."""
        logger.debug("MPC step at t=%.3f (CasADi) — using greedy fallback for now", t)
        return self._fallback.step(agents, t=t)
