"""Base Environment class that composes primitives into a navigable domain."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

if TYPE_CHECKING:
    from .primitives import Primitive

logger = logging.getLogger(__name__)


@dataclass
class Environment:
    """A mixed-dimensional navigable environment.

    Composes a list of :class:`~learned_density.environments.primitives.Primitive`
    objects into a single domain that supports:

    * Membership queries (``contains``)
    * Obstacle-awareness for visibility and geodesic computations
    * A discrete grid of sample points for density evaluation

    Parameters
    ----------
    name : str
        Human-readable identifier used in figure titles and log messages.
    primitives : list[Primitive]
        Ordered list of primitive components.
    grid_resolution : float
        Spacing (in metres) between adjacent grid nodes.
    """

    name: str
    primitives: list[Primitive] = field(default_factory=list)
    grid_resolution: float = 0.25

    # Cached attributes (not part of equality / hash)
    _free_space: MultiPolygon | Polygon | None = field(default=None, init=False, repr=False)
    _grid: NDArray[np.float64] | None = field(default=None, init=False, repr=False)
    _obstacle_union: MultiPolygon | Polygon | None = field(default=None, init=False, repr=False)
    _hash: str | None = field(default=None, init=False, repr=False)
    _movement_graph: object | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def free_space(self) -> Polygon | MultiPolygon:
        """Return the union of all traversable 2D regions as a Shapely geometry."""
        if self._free_space is None:
            polys: list[Polygon] = []
            for p in self.primitives:
                geom = p.to_shapely()
                if geom is not None and not geom.is_empty:
                    if isinstance(geom, Polygon):
                        polys.append(geom)
                    elif isinstance(geom, MultiPolygon):
                        polys.extend(geom.geoms)
            self._free_space = unary_union(polys) if polys else Polygon()
        return self._free_space  # type: ignore[return-value]

    def obstacle_union(self) -> Polygon | MultiPolygon:
        """Return the union of all internal obstacles."""
        if self._obstacle_union is None:
            obs: list[Polygon] = []
            for p in self.primitives:
                for hole_coords in getattr(p, "holes", []):
                    obs.append(Polygon(hole_coords))
            self._obstacle_union = unary_union(obs) if obs else Polygon()
        return self._obstacle_union  # type: ignore[return-value]

    def contains(self, q: NDArray[np.float64]) -> bool:
        """Return True if point ``q`` lies in the free space."""
        return bool(self.free_space().contains(Point(q[:2])))

    def bounding_box(self) -> tuple[float, float, float, float]:
        """Return ``(x_min, y_min, x_max, y_max)`` of the free space."""
        bounds = self.free_space().bounds
        return (bounds[0], bounds[1], bounds[2], bounds[3])

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    def grid_points(self) -> NDArray[np.float64]:
        """Return an ``(N, 2)`` array of 2D grid points inside the free space.

        Grid is constructed by sampling a regular lattice over the bounding box
        and retaining only points inside the free-space polygon.
        """
        if self._grid is not None:
            return self._grid
        x_min, y_min, x_max, y_max = self.bounding_box()
        xs = np.arange(x_min, x_max + self.grid_resolution, self.grid_resolution)
        ys = np.arange(y_min, y_max + self.grid_resolution, self.grid_resolution)
        xx, yy = np.meshgrid(xs, ys)
        candidates = np.column_stack([xx.ravel(), yy.ravel()])
        fs = self.free_space()
        mask = np.array([fs.contains(Point(p)) for p in candidates], dtype=bool)
        self._grid = candidates[mask]
        logger.debug("Grid: %d points at resolution %.3f m", len(self._grid), self.grid_resolution)
        return self._grid

    # ------------------------------------------------------------------
    # Identity / caching support
    # ------------------------------------------------------------------

    def env_hash(self) -> str:
        """Return a stable SHA-256 hash that uniquely identifies this geometry.

        Changes only when primitives or grid resolution change, *not* when
        agent positions change. Used to key geodesic caches.
        """
        if self._hash is not None:
            return self._hash
        payload = json.dumps(
            {
                "name": self.name,
                "primitives": [p.to_dict() for p in self.primitives],
                "grid_resolution": self.grid_resolution,
            },
            sort_keys=True,
        ).encode()
        self._hash = hashlib.sha256(payload).hexdigest()
        return self._hash

    # ------------------------------------------------------------------
    # Movement graph
    # ------------------------------------------------------------------

    def movement_graph(self) -> object:
        """Return a cached 8-connected NetworkX graph over the grid.

        Nodes are integers matching :meth:`grid_points` row order.
        Edges carry ``weight`` = Euclidean distance in metres.
        Robots may only occupy nodes and traverse edges.

        Returns
        -------
        G : nx.Graph
        """
        if self._movement_graph is None:
            from learned_density.environments.movement_graph import build_movement_graph
            self._movement_graph = build_movement_graph(self)
        return self._movement_graph

    def invalidate_cache(self) -> None:
        """Clear all cached geometry; call after mutating primitives."""
        self._free_space = None
        self._grid = None
        self._obstacle_union = None
        self._hash = None
        self._movement_graph = None

    def __repr__(self) -> str:
        n_prims = len(self.primitives)
        return f"Environment(name={self.name!r}, primitives={n_prims}, res={self.grid_resolution})"
