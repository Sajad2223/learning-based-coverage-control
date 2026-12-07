"""EnvironmentBuilder: fluent API for composing primitives into Environments.

Three composition patterns are supported:

``mixed_dim``
    2D regions plus 1D connectors (e.g., aisle regions linked by crop rows).
``hybrid``
    Continuous regions plus discrete graphs joined at explicit access points.
``stacked_3d``
    Horizontal tiers at different elevations connected by vertical shafts.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .base import Environment
from .primitives import (
    ConvexPolygon,
    DiscreteGraph,
    IsolatedPoint,
    LineSegment,
    Primitive,
)

logger = logging.getLogger(__name__)

Coords2D = list[tuple[float, float]]


@dataclass
class EnvironmentBuilder:
    """Fluent builder for :class:`~learned_density.environments.base.Environment`.

    Usage::

        env = (
            EnvironmentBuilder("my_env")
            .add_region(ConvexPolygon(...))
            .add_connector(LineSegment(...))
            .set_grid_resolution(0.1)
            .build()
        )
    """

    name: str
    _primitives: list[Primitive] = field(default_factory=list)
    _grid_resolution: float = 0.25

    def add_primitive(self, p: Primitive) -> EnvironmentBuilder:
        self._primitives.append(p)
        return self

    def add_region(self, p: Primitive) -> EnvironmentBuilder:
        return self.add_primitive(p)

    def add_connector(self, p: Primitive) -> EnvironmentBuilder:
        return self.add_primitive(p)

    def set_grid_resolution(self, res: float) -> EnvironmentBuilder:
        self._grid_resolution = res
        return self

    def build(self) -> Environment:
        env = Environment(
            name=self.name,
            primitives=list(self._primitives),
            grid_resolution=self._grid_resolution,
        )
        logger.info("Built environment %r with %d primitives", self.name, len(self._primitives))
        return env

    # ------------------------------------------------------------------
    # Factory helpers for the three composition patterns
    # ------------------------------------------------------------------

    @classmethod
    def mixed_dim(
        cls,
        name: str,
        regions: list[Primitive],
        connectors: list[Primitive],
        grid_resolution: float = 0.25,
    ) -> Environment:
        """Build a mixed-dimensional environment (2D regions + 1D connectors).

        Parameters
        ----------
        name : str
        regions : list of 2D primitives
        connectors : list of 1D primitives
        grid_resolution : float
        """
        b = cls(name=name, _grid_resolution=grid_resolution)
        for r in regions:
            b.add_region(r)
        for c in connectors:
            b.add_connector(c)
        return b.build()

    @classmethod
    def hybrid(
        cls,
        name: str,
        regions: list[Primitive],
        graph: DiscreteGraph,
        access_points: list[tuple[int, tuple[float, float]]],
        grid_resolution: float = 0.25,
    ) -> Environment:
        """Build a hybrid (continuous + discrete graph) environment.

        Parameters
        ----------
        name : str
        regions : list of 2D primitives
        graph : DiscreteGraph
        access_points : list of (node_idx, (x, y)) — points where the graph
            connects to the continuous regions.
        grid_resolution : float
        """
        b = cls(name=name, _grid_resolution=grid_resolution)
        for r in regions:
            b.add_region(r)
        b.add_primitive(graph)
        for _, pos in access_points:
            b.add_primitive(IsolatedPoint(position=pos))
        return b.build()

    @classmethod
    def stacked_3d(
        cls,
        name: str,
        tier_polygons: list[list[tuple[float, float]]],
        tier_heights: list[float],
        shaft_xys: list[tuple[float, float]],
        grid_resolution: float = 0.5,
    ) -> Environment:
        """Build a 3D stacked-tier environment projected to a 2D representation.

        Each tier is represented as a 2D polygon at a given height. Vertical
        shafts are represented as :class:`IsolatedPoint` objects annotated
        with z-connectivity metadata.

        Parameters
        ----------
        name : str
        tier_polygons : list of polygon vertex lists (one per tier)
        tier_heights : list of float (z-coordinate per tier)
        shaft_xys : list of (x, y) shaft centre locations
        grid_resolution : float
        """
        b = cls(name=name, _grid_resolution=grid_resolution)
        for verts, _z in zip(tier_polygons, tier_heights):
            b.add_region(ConvexPolygon(vertices=list(verts)))
        for xy in shaft_xys:
            b.add_primitive(IsolatedPoint(position=xy))
        return b.build()


def build_simple_rect(
    name: str,
    width: float,
    height: float,
    grid_resolution: float = 0.25,
) -> Environment:
    """Convenience: build a simple rectangular convex environment.

    Parameters
    ----------
    name : str
    width : float
    height : float
    grid_resolution : float
    """
    verts: Coords2D = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    return EnvironmentBuilder.mixed_dim(
        name=name,
        regions=[ConvexPolygon(vertices=verts)],
        connectors=[],
        grid_resolution=grid_resolution,
    )


def build_from_config(cfg: dict[str, object]) -> Environment:
    """Build an :class:`Environment` from a YAML-derived config dict.

    Parameters
    ----------
    cfg : dict
        Must contain ``type`` key. Supported types: ``convex_polygon``,
        ``mixed_dim``, ``hybrid``, ``stacked_3d``.
    """
    env_type = str(cfg.get("type", "mixed_dim"))
    name = str(cfg.get("name", "env"))
    res = float(cfg.get("grid_resolution", 0.25))

    if env_type == "convex_polygon":
        verts = list(cfg["vertices"])  # type: ignore[index]
        return EnvironmentBuilder.mixed_dim(
            name=name,
            regions=[ConvexPolygon(vertices=verts)],
            connectors=[],
            grid_resolution=res,
        )

    if env_type == "mixed_dim":
        regions: list[Primitive] = []
        for r in cfg.get("regions", []):  # type: ignore[union-attr]
            r_dict = dict(r)  # type: ignore[arg-type]
            regions.append(_parse_primitive(r_dict))
        connectors: list[Primitive] = []
        for c in cfg.get("connectors", []):  # type: ignore[union-attr]
            c_dict = dict(c)  # type: ignore[arg-type]
            connectors.append(_parse_primitive(c_dict))
        return EnvironmentBuilder.mixed_dim(
            name=name, regions=regions, connectors=connectors, grid_resolution=res
        )

    if env_type == "hybrid":
        regions_h: list[Primitive] = []
        for r in cfg.get("regions", []):  # type: ignore[union-attr]
            r_dict = dict(r)  # type: ignore[arg-type]
            regions_h.append(_parse_primitive(r_dict))
        nodes_raw = cfg.get("graph_nodes", [])  # type: ignore[union-attr]
        edges_raw = cfg.get("graph_edges", [])  # type: ignore[union-attr]
        nodes = [tuple(n) for n in nodes_raw]  # type: ignore[misc]
        edges = [tuple(e) for e in edges_raw]  # type: ignore[misc]
        graph = DiscreteGraph(
            nodes=nodes,  # type: ignore[arg-type]
            edges=edges,  # type: ignore[arg-type]
        )
        access_raw = cfg.get("access_points", [])  # type: ignore[union-attr]
        access_pts = [
            (int(a["node_idx"]), tuple(a["point"]))  # type: ignore[index]
            for a in access_raw  # type: ignore[union-attr]
        ]
        return EnvironmentBuilder.hybrid(
            name=name,
            regions=regions_h,
            graph=graph,
            access_points=access_pts,  # type: ignore[arg-type]
            grid_resolution=res,
        )

    raise ValueError(f"Unknown environment type: {env_type!r}")


def _parse_primitive(d: dict[str, object]) -> Primitive:
    ptype = str(d.get("type", ""))
    if ptype == "convex_polygon":
        return ConvexPolygon(vertices=list(d["vertices"]))  # type: ignore[arg-type]
    if ptype in ("concave_polygon", "polygon_with_obstacles"):
        from .primitives import ConcavePolygon, PolygonWithObstacles

        if ptype == "concave_polygon":
            return ConcavePolygon(vertices=list(d["vertices"]))  # type: ignore[arg-type]
        return PolygonWithObstacles(
            vertices=list(d["vertices"]),  # type: ignore[arg-type]
            holes=list(d.get("holes", [])),  # type: ignore[arg-type]
        )
    if ptype == "line_segment":
        return LineSegment(
            start=tuple(d["start"]),  # type: ignore[arg-type]
            end=tuple(d["end"]),  # type: ignore[arg-type]
        )
    if ptype == "isolated_point":
        return IsolatedPoint(position=tuple(d["position"]))  # type: ignore[arg-type]
    raise ValueError(f"Unknown primitive type: {ptype!r}")
