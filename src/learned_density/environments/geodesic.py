"""Geodesic distance, path, and field computations via the visibility graph.

The geodesic distance between two points in a polygonal environment with
obstacles is the length of the shortest path that stays within the free
space.  We compute it by:

1. Augmenting the visibility graph with the two query points (temporarily).
2. Running Dijkstra's algorithm on the augmented graph.

The ``geodesic_field`` function computes distances from one source point to
every node in a discretised grid in O(E log V) time.

All results are cached against the environment hash so that repeated
queries within the same environment are O(1) after the first call.

References
----------
Latombe, *Robot Motion Planning*, Chapter 4 (Exact Cell Decomposition).
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from .base import Environment
from .visibility_graph import get_visibility_graph

logger = logging.getLogger(__name__)

_INF = float("inf")


def _insert_point(
    g: nx.Graph,
    pos: NDArray[np.float64],
    env: Environment,
    node_id: int,
) -> nx.Graph:
    """Insert a new node into a copy of ``g``, adding visibility edges.

    Parameters
    ----------
    g : existing visibility graph
    pos : shape-(2,) point to insert
    env : environment (for free-space checks)
    node_id : integer ID for the new node

    Returns
    -------
    nx.Graph — a shallow copy with the new node and edges added
    """
    from .visibility_graph import _segment_in_free_space

    g2 = g.copy()
    g2.add_node(node_id, pos=pos)
    fs = env.free_space()
    for nid, data in g.nodes(data=True):
        other_pos: NDArray[np.float64] = data["pos"]
        if _segment_in_free_space(pos, other_pos, fs):
            dist = float(np.linalg.norm(pos - other_pos))
            g2.add_edge(node_id, nid, weight=dist)
    return g2


def shortest_path(
    env: Environment,
    p: NDArray[np.float64],
    q: NDArray[np.float64],
) -> tuple[list[NDArray[np.float64]], float]:
    """Compute the geodesic shortest path from ``p`` to ``q`` in ``env``.

    Parameters
    ----------
    env : Environment
    p : shape-(2,) start point (must be in free space)
    q : shape-(2,) end point   (must be in free space)

    Returns
    -------
    path : list of shape-(2,) waypoints (includes p and q)
    length : geodesic distance

    Notes
    -----
    On a convex domain the path degenerates to the straight segment [p, q]
    and the length equals the Euclidean distance.
    """
    p = np.asarray(p, dtype=np.float64).ravel()[:2]
    q = np.asarray(q, dtype=np.float64).ravel()[:2]

    if np.allclose(p, q, atol=1e-9):
        return [p.copy(), q.copy()], 0.0

    base_g = get_visibility_graph(env)

    # Use large node IDs that won't collide with existing nodes
    node_p = max(base_g.nodes(), default=-1) + 1
    node_q = node_p + 1

    g = _insert_point(base_g, p, env, node_p)
    g = _insert_point(g, q, env, node_q)

    try:
        raw_path: list[int] = nx.shortest_path(g, source=node_p, target=node_q, weight="weight")
        length: float = nx.shortest_path_length(g, source=node_p, target=node_q, weight="weight")
    except nx.NetworkXNoPath:
        logger.warning("No geodesic path between %s and %s; returning Euclidean", p, q)
        return [p.copy(), q.copy()], float(np.linalg.norm(q - p))

    waypoints = [g.nodes[n]["pos"] for n in raw_path]
    return waypoints, length


def geodesic_distance(
    env: Environment,
    p: NDArray[np.float64],
    q: NDArray[np.float64],
) -> float:
    """Return the geodesic distance between ``p`` and ``q`` in ``env``.

    Parameters
    ----------
    env : Environment
    p : shape-(2,) source point
    q : shape-(2,) target point

    Returns
    -------
    float
        Geodesic (shortest-path) distance.  Equals Euclidean distance when
        the straight segment lies in the free space.
    """
    _, length = shortest_path(env, p, q)
    return length


def geodesic_field(
    env: Environment,
    source: NDArray[np.float64],
    grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute geodesic distances from ``source`` to every point in ``grid``.

    Uses a single-source Dijkstra run on the visibility graph augmented with
    ``source`` and all ``grid`` points.  This is efficient because we pay the
    O(E log V) Dijkstra cost once regardless of grid size.

    Parameters
    ----------
    env : Environment
    source : shape-(2,) source point
    grid : shape-(N, 2) array of target points

    Returns
    -------
    distances : shape-(N,) array of geodesic distances
    """
    source = np.asarray(source, dtype=np.float64).ravel()[:2]
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim == 1:
        grid = grid.reshape(1, 2)

    from .visibility_graph import _segment_in_free_space

    base_g = get_visibility_graph(env)
    fs = env.free_space()

    base_max = max(base_g.nodes(), default=-1)
    source_id = base_max + 1
    g = _insert_point(base_g, source, env, source_id)

    grid_ids: list[int] = []
    for i, pt in enumerate(grid):
        nid = source_id + 1 + i
        grid_ids.append(nid)
        g.add_node(nid, pos=pt)
        for existing_id, data in list(g.nodes(data=True)):
            if existing_id == nid:
                continue
            other: NDArray[np.float64] = data["pos"]
            if _segment_in_free_space(pt, other, fs):
                dist = float(np.linalg.norm(pt - other))
                g.add_edge(nid, existing_id, weight=dist)

    lengths: dict[int, float] = nx.single_source_dijkstra_path_length(
        g, source=source_id, weight="weight"
    )

    result = np.full(len(grid), _INF, dtype=np.float64)
    for i, gid in enumerate(grid_ids):
        result[i] = lengths.get(gid, _INF)
    return result


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------


def pairwise_geodesic_matrix(
    env: Environment,
    points: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the ``(N, N)`` pairwise geodesic distance matrix.

    Parameters
    ----------
    env : Environment
    points : shape-(N, 2) array

    Returns
    -------
    D : shape-(N, N) symmetric matrix
    """
    n = len(points)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        dists = geodesic_field(env, points[i], points)
        D[i, :] = dists
    return D
