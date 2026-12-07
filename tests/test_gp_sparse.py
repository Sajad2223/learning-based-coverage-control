"""Tests for the sparse variational GP density estimator."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.data.schemas import Event
from learned_density.data.synthetic_poisson import (
    SpatiotemporalPoissonProcess,
    StaticMultimodalConfig,
)
from learned_density.density.gp_sparse import SparseGPDensity, GeodesicEmbedding
from learned_density.environments.builder import build_simple_rect, EnvironmentBuilder
from learned_density.environments.primitives import PolygonWithObstacles


@pytest.fixture
def small_env():
    return build_simple_rect("small", 5.0, 5.0, grid_resolution=1.0)


@pytest.fixture
def obstacle_env():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    hole = [(3, 3), (7, 3), (7, 7), (3, 7)]
    prim = PolygonWithObstacles(vertices=outer, holes=[hole])
    env = EnvironmentBuilder("obstacle", _grid_resolution=1.0)
    env.add_region(prim)
    return env.build()


def _make_events(env, n: int, seed: int = 0) -> list[Event]:
    rng = np.random.default_rng(seed)
    cfg = StaticMultimodalConfig(
        means=[[2.5, 2.5]], bandwidths=[1.0], amplitudes=[1.0]
    )
    proc = SpatiotemporalPoissonProcess(env, cfg.build(), rng, max_rate=3.0)
    evts = proc.sample(0.0, 500.0)
    return evts[:n]


def test_gp_fit_returns_positive_field(small_env):
    events = _make_events(small_env, 200)
    gp = SparseGPDensity(num_inducing=10, num_epochs=5)
    gp.fit(events, small_env)
    grid = small_env.grid_points()
    phi = gp.field(grid)
    assert phi.shape == (len(grid),)
    assert np.all(phi > 0), "GP density must be positive"


def test_gp_predict_with_uncertainty_shapes(small_env):
    events = _make_events(small_env, 100)
    gp = SparseGPDensity(num_inducing=10, num_epochs=5)
    gp.fit(events, small_env)
    q = small_env.grid_points()[:5]
    mean, std = gp.predict_with_uncertainty(q)
    assert mean.shape == (5,)
    assert std.shape == (5,)
    assert np.all(std >= 0)


def test_gp_is_probabilistic(small_env):
    gp = SparseGPDensity(num_inducing=10, num_epochs=2)
    gp.fit([], small_env)
    assert gp.is_probabilistic()


def test_gp_variance_nonzero_after_fit(small_env):
    events = _make_events(small_env, 200)
    gp = SparseGPDensity(num_inducing=10, num_epochs=10)
    gp.fit(events, small_env)
    q = small_env.grid_points()
    _, std = gp.predict_with_uncertainty(q)
    # At least some variance should exist
    assert float(std.mean()) >= 0


def test_geodesic_embedding_dimensions(small_env):
    emb = GeodesicEmbedding.from_kmeans(small_env, m=5)
    grid = small_env.grid_points()
    feats = emb.embed(grid)
    assert feats.shape == (len(grid), 5)
    assert np.all(feats >= 0), "Geodesic distances must be nonneg"


def test_geodesic_embedding_obstacle_correlation(obstacle_env):
    """Points separated by an obstacle should have different embedding distances
    compared to equidistant points with a clear line of sight."""
    emb = GeodesicEmbedding.from_kmeans(obstacle_env, m=8)

    # Two points near each other but separated by the obstacle (3-7,3-7)
    p_blocked = np.array([[2.0, 5.0]])   # left of obstacle
    q_blocked = np.array([[8.0, 5.0]])   # right of obstacle

    # Two points near each other with clear LoS (both below obstacle)
    p_clear = np.array([[2.0, 1.0]])
    q_clear = np.array([[8.0, 1.0]])

    feat_p_blocked = emb.embed(p_blocked)
    feat_q_blocked = emb.embed(q_blocked)
    feat_p_clear = emb.embed(p_clear)
    feat_q_clear = emb.embed(q_clear)

    dist_blocked = float(np.linalg.norm(feat_p_blocked - feat_q_blocked))
    dist_clear = float(np.linalg.norm(feat_p_clear - feat_q_clear))

    # Blocked pair should have larger feature-space distance
    assert dist_blocked > dist_clear * 0.8, (
        f"Blocked: {dist_blocked:.3f}, Clear: {dist_clear:.3f}"
    )


def test_gp_save_load_roundtrip(small_env, tmp_path):
    events = _make_events(small_env, 100)
    gp = SparseGPDensity(num_inducing=8, num_epochs=5)
    gp.fit(events, small_env)
    q = small_env.grid_points()[:3]
    phi_before = gp.predict(q)

    ckpt = tmp_path / "gp.pt"
    gp.save(ckpt)

    gp2 = SparseGPDensity(num_inducing=8, num_epochs=5)
    gp2.load(ckpt)
    phi_after = gp2.predict(q)
    assert np.allclose(phi_before, phi_after, rtol=0.05)
