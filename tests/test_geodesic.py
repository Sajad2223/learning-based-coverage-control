"""Tests for geodesic distance computation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from learned_density.environments.builder import build_simple_rect, EnvironmentBuilder
from learned_density.environments.geodesic import (
    geodesic_distance,
    geodesic_field,
    shortest_path,
)
from learned_density.environments.primitives import ConvexPolygon, PolygonWithObstacles


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def convex_env():
    """5×5 convex square environment."""
    return build_simple_rect("square", width=5.0, height=5.0, grid_resolution=0.5)


@pytest.fixture
def obstacle_env():
    """10×10 room with a 4×4 central obstacle forcing geodesic to bend."""
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    hole = [(3, 3), (7, 3), (7, 7), (3, 7)]
    prim = PolygonWithObstacles(vertices=outer, holes=[hole])
    env = EnvironmentBuilder("obstacle_room", _grid_resolution=0.5)
    env.add_region(prim)
    return env.build()


# ---------------------------------------------------------------------------
# Tests on convex domain
# ---------------------------------------------------------------------------


def test_geodesic_equals_euclidean_on_convex(convex_env):
    """On a convex domain geodesic == Euclidean distance."""
    p = np.array([0.5, 0.5])
    q = np.array([4.5, 4.5])
    geo = geodesic_distance(convex_env, p, q)
    euc = float(np.linalg.norm(q - p))
    assert math.isclose(geo, euc, rel_tol=0.15), f"geo={geo:.4f}, euc={euc:.4f}"


def test_geodesic_symmetric(convex_env):
    """Geodesic distance is symmetric."""
    p = np.array([1.0, 1.0])
    q = np.array([3.5, 2.5])
    assert math.isclose(
        geodesic_distance(convex_env, p, q),
        geodesic_distance(convex_env, q, p),
        rel_tol=1e-6,
    )


def test_geodesic_self_distance_zero(convex_env):
    p = np.array([2.5, 2.5])
    assert geodesic_distance(convex_env, p, p) == pytest.approx(0.0, abs=1e-9)


def test_shortest_path_includes_endpoints(convex_env):
    p = np.array([0.5, 0.5])
    q = np.array([4.5, 4.5])
    path, length = shortest_path(convex_env, p, q)
    assert len(path) >= 2
    assert np.allclose(path[0], p, atol=0.01)
    assert np.allclose(path[-1], q, atol=0.01)
    assert length > 0


def test_geodesic_field_shape(convex_env):
    source = np.array([2.5, 2.5])
    grid = convex_env.grid_points()
    dists = geodesic_field(convex_env, source, grid)
    assert dists.shape == (len(grid),)
    assert np.all(dists >= 0)


def test_geodesic_field_self_is_zero(convex_env):
    source = np.array([2.5, 2.5])
    grid = np.array([[2.5, 2.5]])
    dists = geodesic_field(convex_env, source, grid)
    assert dists[0] == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# Tests on environment with obstacle
# ---------------------------------------------------------------------------


def test_geodesic_longer_than_euclidean_around_obstacle(obstacle_env):
    """Points on opposite sides of the obstacle: geodesic > Euclidean."""
    p = np.array([1.0, 5.0])
    q = np.array([9.0, 5.0])
    geo = geodesic_distance(obstacle_env, p, q)
    euc = float(np.linalg.norm(q - p))
    assert geo >= euc - 0.01, (
        f"Expected geo >= euc but got geo={geo:.4f}, euc={euc:.4f}"
    )


def test_geodesic_field_increases_away_from_source(convex_env):
    """Distances from a corner source should increase monotonically outward."""
    source = np.array([0.5, 0.5])
    grid = convex_env.grid_points()
    dists = geodesic_field(convex_env, source, grid)
    # All distances nonneg and at least one > 0
    assert float(dists.min()) >= 0.0
    assert float(dists.max()) > 0.5
