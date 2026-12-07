"""Seven primitive geometry types that compose mixed-dimensional environments.

Each primitive exposes:
* ``to_shapely()``  — Shapely geometry for free-space / obstacle queries
* ``to_dict()``     — JSON-serialisable dict for hashing
* ``sample(n, rng)``— draw ``n`` uniform random points from the primitive
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from shapely.geometry import (
    LineString,
    MultiPolygon,
    Point,
    Polygon,
)

logger = logging.getLogger(__name__)

Coords2D = list[tuple[float, float]]


class Primitive(ABC):
    """Abstract base for all environment primitives."""

    @abstractmethod
    def to_shapely(self) -> Polygon | MultiPolygon | LineString | Point | None:
        """Return the Shapely geometry representing the traversable area."""

    @abstractmethod
    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation for hashing."""

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        """Draw ``n`` uniform random points from the primitive."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Topological dimension (0=point, 1=curve, 2=region)."""


# ---------------------------------------------------------------------------
# 2D region primitives
# ---------------------------------------------------------------------------


@dataclass
class ConvexPolygon(Primitive):
    """A convex polygon traversable region.

    Parameters
    ----------
    vertices : list of (x, y) tuples
        Counter-clockwise ordered vertices. Must form a convex polygon.
    """

    vertices: Coords2D

    @property
    def dimension(self) -> int:
        return 2

    def to_shapely(self) -> Polygon:
        return Polygon(self.vertices)

    def to_dict(self) -> dict[str, object]:
        return {"type": "convex_polygon", "vertices": self.vertices}

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        poly = self.to_shapely()
        bounds = poly.bounds
        pts: list[NDArray[np.float64]] = []
        while len(pts) < n:
            xs = rng.uniform(bounds[0], bounds[2], size=n * 4)
            ys = rng.uniform(bounds[1], bounds[3], size=n * 4)
            cands = np.column_stack([xs, ys])
            for p in cands:
                if poly.contains(Point(p)):
                    pts.append(p)
                    if len(pts) == n:
                        break
        return np.array(pts[:n], dtype=np.float64)


@dataclass
class ConcavePolygon(Primitive):
    """A general (possibly non-convex) polygon without holes.

    Parameters
    ----------
    vertices : list of (x, y) tuples
        Boundary vertices (any winding order; Shapely normalises).
    """

    vertices: Coords2D

    @property
    def dimension(self) -> int:
        return 2

    def to_shapely(self) -> Polygon:
        return Polygon(self.vertices)

    def to_dict(self) -> dict[str, object]:
        return {"type": "concave_polygon", "vertices": self.vertices}

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        poly = self.to_shapely()
        bounds = poly.bounds
        pts: list[NDArray[np.float64]] = []
        while len(pts) < n:
            xs = rng.uniform(bounds[0], bounds[2], size=n * 4)
            ys = rng.uniform(bounds[1], bounds[3], size=n * 4)
            cands = np.column_stack([xs, ys])
            for p in cands:
                if poly.contains(Point(p)):
                    pts.append(p)
                    if len(pts) == n:
                        break
        return np.array(pts[:n], dtype=np.float64)


@dataclass
class PolygonWithObstacles(Primitive):
    """A polygon region containing internal polygonal obstacles (holes).

    Parameters
    ----------
    vertices : list of (x, y) tuples
        Outer boundary (CCW).
    holes : list of list of (x, y) tuples
        Each inner list is a CW-ordered hole boundary.
    """

    vertices: Coords2D
    holes: list[Coords2D] = field(default_factory=list)

    @property
    def dimension(self) -> int:
        return 2

    def to_shapely(self) -> Polygon:
        return Polygon(self.vertices, self.holes)

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "polygon_with_obstacles",
            "vertices": self.vertices,
            "holes": self.holes,
        }

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        poly = self.to_shapely()
        bounds = poly.bounds
        pts: list[NDArray[np.float64]] = []
        while len(pts) < n:
            xs = rng.uniform(bounds[0], bounds[2], size=n * 8)
            ys = rng.uniform(bounds[1], bounds[3], size=n * 8)
            cands = np.column_stack([xs, ys])
            for p in cands:
                if poly.contains(Point(p)):
                    pts.append(p)
                    if len(pts) == n:
                        break
        return np.array(pts[:n], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1D primitives
# ---------------------------------------------------------------------------


@dataclass
class LineSegment(Primitive):
    """A straight 1D line segment (e.g., a crop row).

    Parameters
    ----------
    start : (x, y) tuple
    end   : (x, y) tuple
    """

    start: tuple[float, float]
    end: tuple[float, float]

    @property
    def dimension(self) -> int:
        return 1

    def to_shapely(self) -> LineString:
        return LineString([self.start, self.end])

    def to_dict(self) -> dict[str, object]:
        return {"type": "line_segment", "start": self.start, "end": self.end}

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        t = rng.uniform(0.0, 1.0, size=n)
        s = np.array(self.start, dtype=np.float64)
        e = np.array(self.end, dtype=np.float64)
        return s[None, :] + t[:, None] * (e - s)[None, :]

    def length(self) -> float:
        s = np.array(self.start)
        e = np.array(self.end)
        return float(np.linalg.norm(e - s))


@dataclass
class ParametricCurve(Primitive):
    """A 1D curve defined by a parametric function ``f(t) -> (x, y)``.

    Parameters
    ----------
    fn : Callable[[float], tuple[float, float]]
        Maps parameter ``t ∈ [0, 1]`` to a 2D point.
    num_samples : int
        Number of samples used to approximate the curve as a polyline.
    """

    fn: Callable[[float], tuple[float, float]]
    num_samples: int = 200

    @property
    def dimension(self) -> int:
        return 1

    def _polyline(self) -> list[tuple[float, float]]:
        ts = np.linspace(0.0, 1.0, self.num_samples)
        return [self.fn(float(t)) for t in ts]

    def to_shapely(self) -> LineString:
        return LineString(self._polyline())

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "parametric_curve",
            "polyline": self._polyline(),
            "num_samples": self.num_samples,
        }

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        ts = rng.uniform(0.0, 1.0, size=n)
        return np.array([self.fn(float(t)) for t in ts], dtype=np.float64)


# ---------------------------------------------------------------------------
# 0D primitive
# ---------------------------------------------------------------------------


@dataclass
class IsolatedPoint(Primitive):
    """A single isolated point (e.g., an equipment station or sensor node).

    Parameters
    ----------
    position : (x, y) tuple
    """

    position: tuple[float, float]

    @property
    def dimension(self) -> int:
        return 0

    def to_shapely(self) -> Point:
        return Point(self.position)

    def to_dict(self) -> dict[str, object]:
        return {"type": "isolated_point", "position": self.position}

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        return np.tile(np.array(self.position, dtype=np.float64), (n, 1))


# ---------------------------------------------------------------------------
# Graph primitive
# ---------------------------------------------------------------------------


@dataclass
class DiscreteGraph(Primitive):
    """A discrete graph of nodes connected by edges (e.g., a navigation network).

    Parameters
    ----------
    nodes : list of (x, y) tuples
        Node positions.
    edges : list of (i, j) index pairs
        Undirected edges between nodes.
    """

    nodes: list[tuple[float, float]]
    edges: list[tuple[int, int]] = field(default_factory=list)

    @property
    def dimension(self) -> int:
        return 1

    def to_networkx(self) -> nx.Graph:
        g: nx.Graph = nx.Graph()
        for i, pos in enumerate(self.nodes):
            g.add_node(i, pos=np.array(pos, dtype=np.float64))
        for i, j in self.edges:
            ni = np.array(self.nodes[i])
            nj = np.array(self.nodes[j])
            weight = float(np.linalg.norm(ni - nj))
            g.add_edge(i, j, weight=weight)
        return g

    def to_shapely(self) -> MultiPolygon | None:
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "discrete_graph",
            "nodes": list(self.nodes),
            "edges": list(self.edges),
        }

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        idx = rng.integers(0, len(self.nodes), size=n)
        return np.array([self.nodes[i] for i in idx], dtype=np.float64)
