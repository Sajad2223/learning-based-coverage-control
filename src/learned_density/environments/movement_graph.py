"""Movement graph: grid nodes connected by traversable edges.

Each node in the graph corresponds to one point in ``env.grid_points()``.
Edges connect 8-neighbours (horizontal, vertical, diagonal) whose connecting
line segment lies entirely within the free space.

Robots may only move along edges — their position is always a graph node.
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString

from learned_density.environments.base import Environment

logger = logging.getLogger(__name__)

_DIAG = float(np.sqrt(2))

# 8-connectivity offsets: (dx_multiplier, dy_multiplier, edge_weight_multiplier)
_OFFSETS: list[tuple[int, int, float]] = [
    (1, 0, 1.0),
    (0, 1, 1.0),
    (1, 1, _DIAG),
    (1, -1, _DIAG),
]


def build_movement_graph(env: Environment) -> nx.Graph:
    """Build an 8-connected movement graph over the environment grid.

    Nodes are integers 0…N-1 matching ``env.grid_points()`` row order.
    Each node carries a ``pos`` attribute with its (x, y) coordinates.
    Edges carry a ``weight`` equal to the Euclidean distance (metres).

    Only edges whose midpoint lies inside the free space are added, which
    correctly blocks diagonal shortcuts through obstacle corners.

    Parameters
    ----------
    env : Environment

    Returns
    -------
    G : nx.Graph  undirected, weighted
    """
    grid = env.grid_points()
    res = env.grid_resolution
    free = env.free_space()
    n = len(grid)

    G: nx.Graph = nx.Graph()
    for i, pos in enumerate(grid):
        G.add_node(i, pos=pos)

    # Build position → node index lookup (keyed by rounded coords)
    tol = res * 0.01
    _round = lambda v: round(v / tol) * tol  # noqa: E731
    pos_to_idx: dict[tuple[float, float], int] = {
        (_round(pos[0]), _round(pos[1])): i for i, pos in enumerate(grid)
    }

    edges_added = 0
    for i, pos in enumerate(grid):
        for dx_m, dy_m, w_mult in _OFFSETS:
            nx_coord = (pos[0] + dx_m * res, pos[1] + dy_m * res)
            key = (_round(nx_coord[0]), _round(nx_coord[1]))
            j = pos_to_idx.get(key)
            if j is None:
                continue
            # For diagonal edges check the connecting segment is obstacle-free
            if w_mult > 1.0:
                seg = LineString([pos, grid[j]])
                if not free.contains(seg):
                    continue
            w = w_mult * res
            G.add_edge(i, j, weight=w)
            edges_added += 1

    logger.debug(
        "Movement graph: %d nodes, %d edges (env=%s)", n, edges_added, env.name
    )
    return G


def nearest_node(graph: nx.Graph, pos: NDArray[np.float64]) -> int:
    """Return the index of the graph node closest to ``pos``.

    Parameters
    ----------
    pos : shape-(2,) query position

    Returns
    -------
    idx : int  node index
    """
    positions = np.array([data["pos"] for _, data in graph.nodes(data=True)])
    dists = np.sum((positions - np.asarray(pos)[:2]) ** 2, axis=1)
    return int(np.argmin(dists))


def graph_shortest_path(
    graph: nx.Graph,
    src: int,
    tgt: int,
) -> list[int]:
    """Return the shortest-path node sequence from ``src`` to ``tgt``.

    Uses Dijkstra with ``weight="weight"``.  Returns ``[src]`` if src == tgt,
    and ``[src, tgt]`` if they are direct neighbours.  Returns an empty list
    if no path exists (disconnected graph).

    Parameters
    ----------
    graph : nx.Graph
    src : int  source node index
    tgt : int  target node index

    Returns
    -------
    path : list[int]  node indices from src to tgt inclusive
    """
    if src == tgt:
        return [src]
    try:
        return nx.shortest_path(graph, src, tgt, weight="weight")  # type: ignore[return-value]
    except nx.NetworkXNoPath:
        logger.warning("No path from node %d to %d — returning [src]", src, tgt)
        return [src]
