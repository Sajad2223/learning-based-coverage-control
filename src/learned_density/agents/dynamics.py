"""First-order (single-integrator) agent dynamics.

The continuous-time model is

    ṗ(t) = u(t),   ||u(t)|| ≤ v_max

Discretised with forward Euler at step Δt:

    p_{k+1} = p_k + Δt · clip(u_k, v_max)

For geodesic coverage, the agent moves along the geodesic toward a target
waypoint; here ``step_toward`` advances the agent by at most ``v_max * dt``
metres along the geodesic.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class FirstOrderDynamics:
    """First-order (single-integrator) point-mass dynamics.

    Parameters
    ----------
    v_max : float
        Maximum speed (m/s).
    dt : float
        Integration time step (s).
    """

    def __init__(self, v_max: float, dt: float) -> None:
        if v_max <= 0:
            raise ValueError(f"v_max must be positive, got {v_max}")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.v_max = v_max
        self.dt = dt

    def step(
        self,
        position: NDArray[np.float64],
        control: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Advance position by one time step.

        Parameters
        ----------
        position : shape-(2,) current position
        control : shape-(2,) desired velocity (clipped to v_max)

        Returns
        -------
        new_position : shape-(2,)
        """
        speed = float(np.linalg.norm(control))
        if speed > self.v_max:
            control = control * (self.v_max / speed)
        return position + self.dt * control

    def step_toward(
        self,
        position: NDArray[np.float64],
        target: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Move from ``position`` toward ``target`` by at most ``v_max * dt``.

        Parameters
        ----------
        position : shape-(2,) current position
        target   : shape-(2,) desired destination

        Returns
        -------
        new_position : shape-(2,)
        """
        diff = target - position
        dist = float(np.linalg.norm(diff))
        max_step = self.v_max * self.dt
        if dist <= max_step:
            return target.copy()
        return position + diff * (max_step / dist)

    def step_along_path(
        self,
        position: NDArray[np.float64],
        waypoints: list[NDArray[np.float64]],
    ) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
        """Advance position along a geodesic waypoint list.

        Consumes waypoints greedily until the step budget ``v_max * dt``
        is exhausted.

        Parameters
        ----------
        position  : shape-(2,) current position
        waypoints : list of shape-(2,) waypoints (first element is the
                    next immediate target, last is the final destination)

        Returns
        -------
        new_position : shape-(2,)
        remaining_waypoints : waypoints not yet consumed
        """
        budget = self.v_max * self.dt
        pos = position.copy()
        remaining = list(waypoints)
        while budget > 1e-9 and remaining:
            wp = remaining[0]
            diff = wp - pos
            dist = float(np.linalg.norm(diff))
            if dist <= budget:
                pos = wp.copy()
                budget -= dist
                remaining.pop(0)
            else:
                pos = pos + diff * (budget / dist)
                budget = 0.0
        return pos, remaining
