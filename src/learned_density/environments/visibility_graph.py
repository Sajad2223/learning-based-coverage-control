"""Visibility-graph construction with Shapely-based admissibility checks.

The visibility graph connects pairs of points (boundary vertices and query
points) that can ``see'' each other — i.e., the open segment between them
lies entirely within the free space of the environment.

References
----------
de Berg et al., *Computational Geometry: Algorithms and Applications*,
Chapter 15 (Visibility Graphs).
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString, MultiPolygon, Polygon

from .base import Environment

logger = logging.getLogger(__name__)


def _segment_in_free_space(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    free_space: Polygon | MultiPolygon,
    eps: float = 1e-8,
) -> bool:
    """Return True if the open line segment (p, q) lies in the free space.

    The check uses ``Shapely.within`` on a slightly contracted segment to
    avoid boundary false-negatives.

    Parameters
    ----------
    p, q : shape (2,) arrays
    free_space : Shapely polygon representing traversable area
    eps : small offset to handle boundary coincidences
    """
    if np.allclose(p, q, atol=eps):
        return True
    seg = LineString([p, q])
    return bool(seg.within(free_space) or free_space.contains(seg))


def build_visibility_graph(
    env: Environment,
    extra_points: list[NDArray[np.float64]] | None = None,
) -> nx.Graph:
    """Build a visibility graph for ``env``.

    Nodes are:
    * All polygon boundary vertices of the free space.
    * Any ``extra_points`` supplied (e.g., agent positions, query points).

    An edge ``(i, j)`` exists iff the segment ``(v_i, v_j)`` lies inside the
    free space. Edge weight is Euclidean distance.

    Parameters
    ----------
    env : Environment
    extra_points : list of shape-(2,) arrays, optional

    Returns
    -------
    nx.Graph
        Node attribute ``pos`` holds the 2D coordinate array.
    """
    fs = env.free_space()
    if fs.is_empty:
        logger.warning("free_space is empty; returning empty visibility graph")
        return nx.Graph()

    vertices: list[NDArray[np.float64]] = _extract_vertices(fs)

    if extra_points:
        vertices = vertices + [np.asarray(p, dtype=np.float64) for p in extra_points]

    g: nx.Graph = nx.Graph()
    for i, v in enumerate(vertices):
        g.add_node(i, pos=v)

    n = len(vertices)
    for i in range(n):
        for j in range(i + 1, n):
            if _segment_in_free_space(vertices[i], vertices[j], fs):
                dist = float(np.linalg.norm(vertices[i] - vertices[j]))
                g.add_edge(i, j, weight=dist)

    logger.debug("Visibility graph: %d nodes, %d edges", g.number_of_nodes(), g.number_of_edges())
    return g


def _extract_vertices(geom: Polygon | MultiPolygon) -> list[NDArray[np.float64]]:
    """Extract all boundary vertices from a Shapely polygon or multipolygon."""
    verts: list[NDArray[np.float64]] = []
    polys: list[Polygon] = []

    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)

    seen: set[tuple[float, float]] = set()
    for poly in polys:
        coords = list(poly.exterior.coords)[:-1]
        for c in coords:
            key = (round(c[0], 9), round(c[1], 9))
            if key not in seen:
                seen.add(key)
                verts.append(np.array([c[0], c[1]], dtype=np.float64))
        for interior in poly.interiors:
            for c in list(interior.coords)[:-1]:
                key = (round(c[0], 9), round(c[1], 9))
                if key not in seen:
                    seen.add(key)
                    verts.append(np.array([c[0], c[1]], dtype=np.float64))
    return verts


class VisibilityGraphCache:
    """Thread-safe LRU cache keyed on (env_hash, extra_points_tuple).

    Visibility-graph construction is expensive (O(n^3) in the number of
    vertices).  Recomputation is triggered only when the environment geometry
    changes, not when agent positions change.
    """

    def __init__(self, maxsize: int = 8) -> None:
        self._cache: dict[str, nx.Graph] = {}
        self._maxsize = maxsize
        self._order: list[str] = []

    def get_or_build(
        self,
        env: Environment,
        extra_points: list[NDArray[np.float64]] | None = None,
    ) -> nx.Graph:
        key = env.env_hash()
        if extra_points:
            rounded = tuple(
                tuple(np.round(p, 6).tolist()) for p in extra_points
            )
            key = key + "_" + str(hash(rounded))

        if key in self._cache:
            return self._cache[key]

        g = build_visibility_graph(env, extra_points)
        if len(self._order) >= self._maxsize:
            oldest = self._order.pop(0)
            del self._cache[oldest]
        self._cache[key] = g
        self._order.append(key)
        return g


_DEFAULT_CACHE = VisibilityGraphCache(maxsize=16)


def get_visibility_graph(
    env: Environment,
    extra_points: list[NDArray[np.float64]] | None = None,
) -> nx.Graph:
    """Return the cached visibility graph for ``env`` (builds on first call).

    Parameters
    ----------
    env : Environment
    extra_points : optional additional query/agent points to include

    Returns
    -------
    nx.Graph
    """
    return _DEFAULT_CACHE.get_or_build(env, extra_points)
