"""Controller performance metrics.

Metrics reported when a density estimator is plugged into the coverage
controller:

* Steady-state coverage cost H_∞
* Time to reach within 5 % of H_∞
* Number of mode switches (cost-trajectory change-points)
* Maximum cost-jump magnitude at mode switches
"""
from __future__ import annotations

import numpy as np


def steady_state_cost(
    cost_history: list[float],
    window: int = 20,
) -> float:
    """Estimate the steady-state coverage cost H_∞ as the mean over the
    last ``window`` steps.

    Parameters
    ----------
    cost_history : list of float
    window : int

    Returns
    -------
    float
    """
    arr = np.array(cost_history, dtype=np.float64)
    return float(arr[-min(window, len(arr)):].mean())


def time_to_threshold(
    cost_history: list[float],
    threshold_frac: float = 0.05,
    dt: float = 0.1,
) -> float:
    """Return the first time the cost is within ``threshold_frac`` of H_∞.

    Parameters
    ----------
    cost_history : list of float
    threshold_frac : float  e.g. 0.05 → within 5 % of H_∞
    dt : float  time step

    Returns
    -------
    float  time (seconds); returns ``len(cost_history) * dt`` if never reached
    """
    arr = np.array(cost_history, dtype=np.float64)
    h_inf = steady_state_cost(cost_history)
    target = h_inf * (1.0 + threshold_frac)
    idxs = np.where(arr <= target)[0]
    if len(idxs) == 0:
        return float(len(arr)) * dt
    return float(idxs[0]) * dt


def mode_switch_count(
    cost_history: list[float],
    jump_threshold_frac: float = 0.1,
) -> int:
    """Count the number of abrupt cost jumps (mode switches).

    A mode switch is a single-step increase in cost exceeding
    ``jump_threshold_frac`` of the mean cost.

    Parameters
    ----------
    cost_history : list of float
    jump_threshold_frac : float

    Returns
    -------
    int
    """
    arr = np.array(cost_history, dtype=np.float64)
    if len(arr) < 2:
        return 0
    diffs = np.diff(arr)
    threshold = float(np.mean(arr)) * jump_threshold_frac
    return int(np.sum(diffs > threshold))


def max_jump_magnitude(cost_history: list[float]) -> float:
    """Return the magnitude of the largest single-step cost increase.

    Parameters
    ----------
    cost_history : list of float

    Returns
    -------
    float
    """
    arr = np.array(cost_history, dtype=np.float64)
    if len(arr) < 2:
        return 0.0
    return float(np.max(np.diff(arr)))


def all_controller_metrics(
    cost_history: list[float],
    dt: float = 0.1,
) -> dict[str, float]:
    """Compute all controller metrics.

    Parameters
    ----------
    cost_history : list of float
    dt : float

    Returns
    -------
    dict mapping metric name to float
    """
    return {
        "h_inf": steady_state_cost(cost_history),
        "time_to_5pct": time_to_threshold(cost_history, threshold_frac=0.05, dt=dt),
        "mode_switches": float(mode_switch_count(cost_history)),
        "max_jump": max_jump_magnitude(cost_history),
    }
