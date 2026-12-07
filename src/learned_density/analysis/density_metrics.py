"""Density-quality metrics.

Metrics:
* Held-out log-likelihood: Σ_{e ∈ test} log ϕ̂(q_e, t_e)
* RMSE on grid (synthetic only): sqrt(|G|^{-1} Σ_c (ϕ̂(q_c) - ϕ⋆(q_c))^2)
* KL divergence KL(ϕ⋆ || ϕ̂) (synthetic only)
* Coverage gap: cost(ϕ̂) / cost(ϕ⋆)
* CRPS (GP only)
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from learned_density.data.schemas import Event
from learned_density.density.base import DensityEstimator

logger = logging.getLogger(__name__)

_EPS = 1e-9


def held_out_log_likelihood(
    estimator: DensityEstimator,
    test_events: list[Event],
    t: Optional[float] = None,
) -> float:
    """Compute held-out log-likelihood Σ_{e ∈ test} log ϕ̂(q_e, t_e).

    Parameters
    ----------
    estimator : DensityEstimator
    test_events : list of Event
    t : float | None  use event-specific timestamps if None

    Returns
    -------
    float  (higher is better)
    """
    if not test_events:
        return float("-inf")
    positions = np.array([[e.x, e.y] for e in test_events], dtype=np.float64)
    ts = [e.timestamp for e in test_events] if t is None else [t] * len(test_events)
    log_ll = 0.0
    for i, (pos, ti) in enumerate(zip(positions, ts)):
        phi = float(estimator.predict(pos[None, :], t=ti)[0])
        log_ll += np.log(max(phi, _EPS))
    return log_ll


def grid_rmse(
    estimator: DensityEstimator,
    oracle_values: NDArray[np.float64],
    grid: NDArray[np.float64],
    t: Optional[float] = None,
) -> float:
    """RMSE between estimator and oracle on a grid (synthetic only).

    Parameters
    ----------
    estimator : DensityEstimator
    oracle_values : shape-(N,) true density values ϕ⋆(q_c)
    grid : shape-(N, 2) grid points
    t : float | None

    Returns
    -------
    float (lower is better)
    """
    phi_hat = estimator.field(grid, t=t)
    return float(np.sqrt(np.mean((phi_hat - oracle_values) ** 2)))


def kl_divergence(
    oracle_values: NDArray[np.float64],
    estimated_values: NDArray[np.float64],
) -> float:
    """KL(ϕ⋆ || ϕ̂) on a discrete grid (synthetic only).

    Parameters
    ----------
    oracle_values : shape-(N,) true density values
    estimated_values : shape-(N,) estimated density values

    Returns
    -------
    float (lower is better; 0 when estimator = oracle)
    """
    p = np.maximum(oracle_values, _EPS)
    q = np.maximum(estimated_values, _EPS)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def coverage_gap(
    cost_learned: float,
    cost_oracle: float,
) -> float:
    """Coverage-gap ratio: cost(ϕ̂) / cost(ϕ⋆).

    A value of 1.0 means the learned density achieves oracle performance.
    Values > 1 indicate degradation.

    Parameters
    ----------
    cost_learned : float  coverage cost with learned density
    cost_oracle : float   coverage cost with oracle density

    Returns
    -------
    float
    """
    return cost_learned / max(cost_oracle, _EPS)


def crps_gaussian(
    obs: NDArray[np.float64],
    mu: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> float:
    """Continuous Ranked Probability Score for Gaussian predictive distributions.

    CRPS(μ, σ, y) = σ · (z · (2Φ(z) - 1) + 2φ(z) - 1/√π)
    where z = (y - μ) / σ.

    Parameters
    ----------
    obs : shape-(N,) observed values
    mu : shape-(N,) predicted means
    sigma : shape-(N,) predicted standard deviations

    Returns
    -------
    float  mean CRPS (lower is better)
    """
    sigma = np.maximum(sigma, _EPS)
    z = (obs - mu) / sigma
    crps_per = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps_per))


def pit_values(
    obs: NDArray[np.float64],
    mu: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute probability integral transform (PIT) values.

    For a well-calibrated Gaussian predictive distribution, PIT values
    should be uniformly distributed on [0, 1].

    Parameters
    ----------
    obs : shape-(N,) observed values
    mu : shape-(N,) predicted means
    sigma : shape-(N,) predicted standard deviations

    Returns
    -------
    pit : shape-(N,) values in [0, 1]
    """
    sigma = np.maximum(sigma, _EPS)
    return norm.cdf((obs - mu) / sigma)


def all_density_metrics(
    estimator: DensityEstimator,
    test_events: list[Event],
    grid: NDArray[np.float64],
    oracle_values: Optional[NDArray[np.float64]] = None,
    t: Optional[float] = None,
) -> dict[str, float]:
    """Compute all applicable density metrics.

    Parameters
    ----------
    estimator : DensityEstimator
    test_events : list of Event
    grid : shape-(N, 2)
    oracle_values : shape-(N,) | None  (required for RMSE, KL)
    t : float | None

    Returns
    -------
    dict mapping metric name to float
    """
    metrics: dict[str, float] = {}
    metrics["log_likelihood"] = held_out_log_likelihood(estimator, test_events, t=t)

    if oracle_values is not None:
        est_values = estimator.field(grid, t=t)
        metrics["rmse"] = grid_rmse(estimator, oracle_values, grid, t=t)
        metrics["kl_divergence"] = kl_divergence(oracle_values, est_values)

    if estimator.is_probabilistic() and test_events:
        positions = np.array([[e.x, e.y] for e in test_events], dtype=np.float64)
        mu, sigma = estimator.predict_with_uncertainty(positions, t=t)
        obs_rates = np.ones(len(test_events))  # proxy
        metrics["crps"] = crps_gaussian(obs_rates, mu, sigma)

    return metrics
