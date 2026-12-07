"""Tests for the adjusted geodesic Voronoi partition."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.environments.builder import build_simple_rect
from learned_density.controller.voronoi import GeodesicVoronoi


@pytest.fixture
def square_env():
    return build_simple_rect("square", 10.0, 10.0, grid_resolution=0.5)


def test_voronoi_assignment_covers_all_grid(square_env):
    """Every grid point must be assigned to some agent."""
    voronoi = GeodesicVoronoi(square_env)
    positions = np.array([[2.5, 5.0], [7.5, 5.0]], dtype=float)
    v_maxes = np.array([1.0, 1.0])
    assignment, _ = voronoi.compute(positions, v_maxes)
    grid = square_env.grid_points()
    assert assignment.shape == (len(grid),)
    assert set(assignment).issubset({0, 1})


def test_voronoi_symmetric_split(square_env):
    """Equal-speed agents on opposite sides should get roughly equal cells."""
    voronoi = GeodesicVoronoi(square_env)
    positions = np.array([[2.5, 5.0], [7.5, 5.0]], dtype=float)
    v_maxes = np.array([1.0, 1.0])
    assignment, _ = voronoi.compute(positions, v_maxes)
    n0 = int(np.sum(assignment == 0))
    n1 = int(np.sum(assignment == 1))
    ratio = min(n0, n1) / max(n0, n1)
    assert ratio > 0.7, f"Asymmetric split: {n0} vs {n1}"


def test_voronoi_faster_agent_gets_more_cells(square_env):
    """A faster agent should claim more grid cells."""
    voronoi = GeodesicVoronoi(square_env)
    positions = np.array([[2.5, 5.0], [7.5, 5.0]], dtype=float)
    v_maxes = np.array([2.0, 1.0])  # agent 0 is twice as fast
    assignment, _ = voronoi.compute(positions, v_maxes)
    n0 = int(np.sum(assignment == 0))
    n1 = int(np.sum(assignment == 1))
    assert n0 > n1, f"Faster agent 0 should have more cells: {n0} vs {n1}"


def test_mass_centroid_inside_environment(square_env):
    voronoi = GeodesicVoronoi(square_env)
    positions = np.array([[2.5, 5.0], [7.5, 5.0]], dtype=float)
    v_maxes = np.array([1.0, 1.0])
    n_grid = len(square_env.grid_points())
    phi = np.ones(n_grid)
    c0 = voronoi.mass_centroid(positions, v_maxes, phi, agent_idx=0)
    bb = square_env.bounding_box()
    assert bb[0] <= c0[0] <= bb[2]
    assert bb[1] <= c0[1] <= bb[3]


def test_voronoi_single_agent_gets_all(square_env):
    voronoi = GeodesicVoronoi(square_env)
    positions = np.array([[5.0, 5.0]], dtype=float)
    v_maxes = np.array([1.0])
    assignment, _ = voronoi.compute(positions, v_maxes)
    assert np.all(assignment == 0)
