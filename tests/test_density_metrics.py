"""Tests for density quality metrics."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.analysis.density_metrics import (
    held_out_log_likelihood,
    grid_rmse,
    kl_divergence,
    coverage_gap,
    crps_gaussian,
    pit_values,
    all_density_metrics,
)
from learned_density.data.schemas import Event
from learned_density.density.oracle import OracleDensity
from learned_density.density.uniform import UniformDensity
from learned_density.environments.builder import build_simple_rect


@pytest.fixture
def env():
    return build_simple_rect("test", 5.0, 5.0, grid_resolution=0.5)


@pytest.fixture
def rate_fn():
    def fn(q: np.ndarray, t: float) -> np.ndarray:
        return np.exp(-0.5 * np.sum((q - 2.5) ** 2, axis=1)) + 0.1
    return fn


@pytest.fixture
def oracle(rate_fn, env):
    est = OracleDensity(rate_fn)
    est.fit([], env)
    return est


@pytest.fixture
def test_events(env):
    rng = np.random.default_rng(0)
    grid = env.grid_points()
    pts = grid[rng.choice(len(grid), 50, replace=False)]
    return [
        Event(event_id=f"e{i}", timestamp=float(i), x=float(p[0]), y=float(p[1]))
        for i, p in enumerate(pts)
    ]


def test_held_out_log_likelihood_oracle_finite(oracle, test_events, env):
    ll = held_out_log_likelihood(oracle, test_events)
    assert np.isfinite(ll)


def test_held_out_log_likelihood_empty_events(oracle, env):
    ll = held_out_log_likelihood(oracle, [])
    assert ll == float("-inf")


def test_held_out_ll_oracle_higher_at_peak_events(oracle, env):
    """Oracle LL is higher than uniform when events cluster at the density peak."""
    # Manufacture events at the density peak (2.5, 2.5) where oracle rate > 1
    peak_events = [
        Event(event_id=f"peak_{i}", timestamp=float(i), x=2.5, y=2.5)
        for i in range(20)
    ]
    uniform = UniformDensity()
    uniform.fit([], env)
    ll_oracle = held_out_log_likelihood(oracle, peak_events)
    ll_uniform = held_out_log_likelihood(uniform, peak_events)
    # At the peak the oracle rate is exp(0)+0.1 ≈ 1.1 > 1 = uniform
    assert ll_oracle >= ll_uniform, f"ll_oracle={ll_oracle:.2f}, ll_uniform={ll_uniform:.2f}"


def test_grid_rmse_oracle_zero(oracle, env):
    grid = env.grid_points()
    oracle_vals = oracle.field(grid)
    rmse = grid_rmse(oracle, oracle_vals, grid)
    assert rmse == pytest.approx(0.0, abs=1e-9)


def test_kl_divergence_self_zero(env):
    grid = env.grid_points()
    vals = np.random.default_rng(0).uniform(0.1, 1.0, size=len(grid))
    kl = kl_divergence(vals, vals.copy())
    assert kl == pytest.approx(0.0, abs=1e-6)


def test_kl_divergence_nonneg():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.5, 0.3])
    assert kl_divergence(p, q) >= 0.0


def test_coverage_gap_oracle_is_one(env):
    cost = 3.14
    gap = coverage_gap(cost, cost)
    assert gap == pytest.approx(1.0)


def test_crps_perfect_forecast_low():
    obs = np.array([1.0, 2.0, 3.0])
    mu = obs.copy()
    sigma = np.full_like(obs, 0.01)
    crps = crps_gaussian(obs, mu, sigma)
    assert crps < 0.1


def test_pit_uniform_for_correct_model():
    rng = np.random.default_rng(7)
    mu = rng.uniform(0, 5, size=500)
    sigma = rng.uniform(0.5, 2.0, size=500)
    obs = rng.normal(mu, sigma)
    pits = pit_values(obs, mu, sigma)
    assert pits.shape == (500,)
    assert np.all(pits >= 0) and np.all(pits <= 1)
    # Kolmogorov-Smirnov test against Uniform[0,1]
    from scipy.stats import kstest
    stat, p_val = kstest(pits, "uniform")
    assert p_val > 0.01, f"PIT not uniform (p={p_val:.4f})"


def test_all_metrics_returns_dict(oracle, test_events, env):
    grid = env.grid_points()
    oracle_vals = oracle.field(grid)
    metrics = all_density_metrics(oracle, test_events, grid, oracle_values=oracle_vals)
    assert "log_likelihood" in metrics
    assert "rmse" in metrics
    assert "kl_divergence" in metrics
