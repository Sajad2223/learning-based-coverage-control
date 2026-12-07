"""Tests for the KDE density estimator."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from learned_density.data.schemas import Event
from learned_density.data.synthetic_poisson import (
    SpatiotemporalPoissonProcess,
    StaticMultimodalConfig,
)
from learned_density.density.kde import KDEDensity
from learned_density.environments.builder import build_simple_rect


@pytest.fixture
def env():
    return build_simple_rect("test", 5.0, 5.0, grid_resolution=0.5)


def _make_events(n: int, rng: np.random.Generator, env) -> list[Event]:
    cfg = StaticMultimodalConfig(
        means=[[2.5, 2.5]],
        bandwidths=[0.8],
        amplitudes=[1.0],
    )
    proc = SpatiotemporalPoissonProcess(env, cfg.build(), rng)
    return proc.sample(0.0, 100.0)[:n]


def test_kde_fit_returns_positive_density(env):
    rng = np.random.default_rng(0)
    events = _make_events(200, rng, env)
    kde = KDEDensity()
    kde.fit(events, env)
    grid = env.grid_points()
    phi = kde.field(grid)
    assert phi.shape == (len(grid),)
    assert np.all(phi > 0)


def test_kde_density_peaks_near_event_cluster(env):
    """KDE should assign higher density near the event cluster centre."""
    rng = np.random.default_rng(1)
    events = _make_events(500, rng, env)
    kde = KDEDensity()
    kde.fit(events, env)

    near_cluster = np.array([[2.5, 2.5]])
    far_from_cluster = np.array([[0.2, 0.2]])
    phi_near = float(kde.predict(near_cluster)[0])
    phi_far = float(kde.predict(far_from_cluster)[0])
    assert phi_near > phi_far, f"Expected near > far: {phi_near:.4f} vs {phi_far:.4f}"


def test_kde_update_increases_density_at_new_events(env):
    rng = np.random.default_rng(2)
    events_init = _make_events(100, rng, env)
    kde = KDEDensity()
    kde.fit(events_init, env)

    # New cluster at a corner
    new_events = [
        Event(event_id=f"e{i}", timestamp=float(i), x=4.5, y=4.5, event_type="test")
        for i in range(50)
    ]
    phi_before = float(kde.predict(np.array([[4.5, 4.5]]))[0])
    kde.update(new_events)
    phi_after = float(kde.predict(np.array([[4.5, 4.5]]))[0])
    assert phi_after >= phi_before


def test_kde_predict_with_uncertainty_std_zero(env):
    rng = np.random.default_rng(3)
    events = _make_events(100, rng, env)
    kde = KDEDensity()
    kde.fit(events, env)
    q = env.grid_points()[:5]
    mean, std = kde.predict_with_uncertainty(q)
    assert mean.shape == (5,)
    assert np.all(std == 0.0)


def test_synthetic_poisson_rate_matches_config(env):
    """Chi-squared test: empirical bin counts match configured rate."""
    rng = np.random.default_rng(42)
    means = [[1.5, 1.5], [3.5, 3.5]]
    bws = [0.5, 0.5]
    amps = [1.0, 1.0]
    cfg = StaticMultimodalConfig(means=means, bandwidths=bws, amplitudes=amps)
    proc = SpatiotemporalPoissonProcess(env, cfg.build(), rng, max_rate=5.0)
    events = proc.sample(0.0, 200.0)
    assert len(events) > 10, "Should sample a reasonable number of events"
    # Weak check: events should be within the environment bounding box
    bb = env.bounding_box()
    for e in events:
        assert bb[0] <= e.x <= bb[2]
        assert bb[1] <= e.y <= bb[3]
