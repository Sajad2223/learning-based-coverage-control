"""Parametric greenhouse environments for 2D and 3D tiered configurations.

Two concrete environment types:

``Greenhouse2D``
    Rectangular grow area with parallel crop rows (1D LineSegment connectors),
    aisles (2D ConvexPolygon regions), and equipment stations (IsolatedPoints).
    Configurable via YAML or ``from_layout(layout_file)``.

``Greenhouse3DTiered``
    Stacked horizontal grow tiers connected by vertical shafts.  The 3D
    geometry is projected into a flat 2D representation for the coverage
    controller while preserving z-connectivity metadata.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .base import Environment
from .builder import EnvironmentBuilder
from .primitives import ConvexPolygon, IsolatedPoint, LineSegment

logger = logging.getLogger(__name__)


@dataclass
class Greenhouse2DConfig:
    """Configuration for a parametric 2D greenhouse.

    Parameters
    ----------
    width_meters : float
        Total greenhouse width (X direction).
    height_meters : float
        Total greenhouse depth (Y direction).
    num_rows : int
        Number of parallel crop rows.
    row_spacing_meters : float
        Centre-to-centre spacing between adjacent rows.
    aisle_width_meters : float
        Width of the main aisle (Y direction, centred).
    row_length_meters : float
        Length of each crop row.
    row_start_x_meters : float
        X coordinate where rows begin.
    equipment_stations : list of [x, y]
        Positions of fixed equipment/charging stations.
    grid_resolution : float
    """

    width_meters: float = 20.0
    height_meters: float = 10.0
    num_rows: int = 8
    row_spacing_meters: float = 1.0
    aisle_width_meters: float = 1.5
    row_length_meters: float = 18.0
    row_start_x_meters: float = 1.0
    equipment_stations: list[list[float]] = field(
        default_factory=lambda: [[0.5, 5.0], [19.5, 5.0]]
    )
    grid_resolution: float = 0.25


@dataclass
class Greenhouse3DConfig:
    """Configuration for a 3D tiered greenhouse.

    Parameters
    ----------
    width_meters, depth_meters : float
        Horizontal footprint.
    num_tiers : int
        Number of stacked grow tiers.
    tier_height_meters : float
        Vertical spacing between tiers.
    shaft_locations : list of [x, y]
        XY positions of vertical shafts connecting tiers.
    shaft_radius_meters : float
    num_rows_per_tier : int
    row_spacing_meters : float
    row_length_meters : float
    grid_resolution : float
    """

    width_meters: float = 20.0
    depth_meters: float = 10.0
    num_tiers: int = 3
    tier_height_meters: float = 2.0
    shaft_locations: list[list[float]] = field(
        default_factory=lambda: [[2.0, 5.0], [18.0, 5.0]]
    )
    shaft_radius_meters: float = 0.5
    num_rows_per_tier: int = 8
    row_spacing_meters: float = 1.0
    row_length_meters: float = 18.0
    grid_resolution: float = 0.5


def build_greenhouse_2d(cfg: Greenhouse2DConfig) -> Environment:
    """Build a 2D greenhouse :class:`~learned_density.environments.base.Environment`.

    Layout
    ------
    The greenhouse is a rectangle [0, W] × [0, H].  Crop rows run parallel
    to the X-axis.  Row centres are spaced ``row_spacing_meters`` apart,
    centred vertically in the greenhouse.  The main aisle occupies a band
    around y = H/2 of width ``aisle_width_meters``.

    Parameters
    ----------
    cfg : Greenhouse2DConfig

    Returns
    -------
    Environment
    """
    builder = EnvironmentBuilder(name="greenhouse_2d", _grid_resolution=cfg.grid_resolution)

    # Full greenhouse floor as one convex polygon
    floor_verts = [
        (0.0, 0.0),
        (cfg.width_meters, 0.0),
        (cfg.width_meters, cfg.height_meters),
        (0.0, cfg.height_meters),
    ]
    builder.add_region(ConvexPolygon(vertices=floor_verts))

    # Crop rows as LineSegments
    y_start = (cfg.height_meters - (cfg.num_rows - 1) * cfg.row_spacing_meters) / 2.0
    row_end_x = cfg.row_start_x_meters + cfg.row_length_meters
    for i in range(cfg.num_rows):
        y = y_start + i * cfg.row_spacing_meters
        builder.add_connector(
            LineSegment(
                start=(cfg.row_start_x_meters, y),
                end=(min(row_end_x, cfg.width_meters - 0.5), y),
            )
        )

    # Equipment stations
    for pos in cfg.equipment_stations:
        builder.add_primitive(IsolatedPoint(position=(float(pos[0]), float(pos[1]))))

    env = builder.build()
    logger.info(
        "Built 2D greenhouse: %.1f×%.1f m, %d rows, res=%.3f",
        cfg.width_meters,
        cfg.height_meters,
        cfg.num_rows,
        cfg.grid_resolution,
    )
    return env


def build_greenhouse_3d_tiered(cfg: Greenhouse3DConfig) -> Environment:
    """Build a 3D tiered greenhouse projected to a 2D environment.

    Each tier is laid out side-by-side horizontally (offset in Y by
    ``depth_meters * tier_index``) so that agents can navigate across tiers
    via shaft access points.  This is a pragmatic 2D representation that
    preserves spatial relationships within a tier and marks shaft positions.

    Parameters
    ----------
    cfg : Greenhouse3DConfig

    Returns
    -------
    Environment
    """
    builder = EnvironmentBuilder(
        name="greenhouse_3d_tiered",
        _grid_resolution=cfg.grid_resolution,
    )
    for tier_idx in range(cfg.num_tiers):
        y_offset = tier_idx * cfg.depth_meters
        tier_verts = [
            (0.0, y_offset),
            (cfg.width_meters, y_offset),
            (cfg.width_meters, y_offset + cfg.depth_meters),
            (0.0, y_offset + cfg.depth_meters),
        ]
        builder.add_region(ConvexPolygon(vertices=tier_verts))

        # Crop rows within this tier
        y_row_start = y_offset + (
            cfg.depth_meters - (cfg.num_rows_per_tier - 1) * cfg.row_spacing_meters
        ) / 2.0
        for i in range(cfg.num_rows_per_tier):
            y_row = y_row_start + i * cfg.row_spacing_meters
            if y_row > y_offset + cfg.depth_meters or y_row < y_offset:
                continue
            builder.add_connector(
                LineSegment(
                    start=(1.0, y_row),
                    end=(cfg.width_meters - 1.0, y_row),
                )
            )

    # Shaft access points (replicated per tier boundary)
    for shaft_xy in cfg.shaft_locations:
        for tier_idx in range(cfg.num_tiers):
            y_boundary = tier_idx * cfg.depth_meters
            builder.add_primitive(
                IsolatedPoint(position=(float(shaft_xy[0]), float(y_boundary)))
            )

    env = builder.build()
    logger.info(
        "Built 3D greenhouse: %d tiers, %.1f×%.1f m each, res=%.3f",
        cfg.num_tiers,
        cfg.width_meters,
        cfg.depth_meters,
        cfg.grid_resolution,
    )
    return env


class GreenhouseEnvironment:
    """Factory that produces :class:`~.base.Environment` objects for greenhouse setups.

    Supports construction from:
    * YAML/JSON layout files (``from_layout``)
    * Parametric configs (``from_2d_config``, ``from_3d_config``)
    * Direct config dicts (``from_dict``)
    """

    @staticmethod
    def from_2d_config(cfg: Greenhouse2DConfig) -> Environment:
        """Build from a :class:`Greenhouse2DConfig`."""
        return build_greenhouse_2d(cfg)

    @staticmethod
    def from_3d_config(cfg: Greenhouse3DConfig) -> Environment:
        """Build from a :class:`Greenhouse3DConfig`."""
        return build_greenhouse_3d_tiered(cfg)

    @staticmethod
    def from_layout(layout_file: Path | str) -> Environment:
        """Build a greenhouse environment from a JSON or YAML layout file.

        The layout file must contain a ``geometry`` section describing the
        physical dimensions and row/aisle arrangement of the greenhouse.

        Expected keys::

            geometry:
              width_meters: 20.0
              height_meters: 10.0
              num_rows: 8
              row_spacing_meters: 1.0
              aisle_width_meters: 1.5
              ...

        Crop rows listed under ``geometry.rows`` (if present) override the
        parametric row generation.

        Parameters
        ----------
        layout_file : path to ``.json`` or ``.yaml`` file

        Returns
        -------
        Environment
        """
        path = Path(layout_file)
        if not path.exists():
            raise FileNotFoundError(f"Layout file not found: {path}")

        with path.open() as f:
            if path.suffix in {".yaml", ".yml"}:
                raw: dict[str, Any] = yaml.safe_load(f)
            else:
                raw = json.load(f)

        layout_type = raw.get("type", "greenhouse_2d")

        if "greenhouse_3d" in layout_type or "tiered" in layout_type:
            geom = raw.get("geometry", raw)
            cfg3 = Greenhouse3DConfig(
                width_meters=float(geom.get("width_meters", 20.0)),
                depth_meters=float(geom.get("depth_meters", geom.get("height_meters", 10.0))),
                num_tiers=int(geom.get("num_tiers", 3)),
                tier_height_meters=float(geom.get("tier_height_meters", 2.0)),
                shaft_locations=list(geom.get("shaft_locations", [[2.0, 5.0], [18.0, 5.0]])),
                shaft_radius_meters=float(geom.get("shaft_radius_meters", 0.5)),
                num_rows_per_tier=int(geom.get("num_rows_per_tier", 8)),
                row_spacing_meters=float(geom.get("row_spacing_meters", 1.0)),
                row_length_meters=float(geom.get("row_length_meters", 18.0)),
                grid_resolution=float(geom.get("grid_resolution", 0.5)),
            )
            env = build_greenhouse_3d_tiered(cfg3)
        else:
            geom = raw.get("geometry", raw)
            cfg2 = Greenhouse2DConfig(
                width_meters=float(geom.get("width_meters", 20.0)),
                height_meters=float(geom.get("height_meters", 10.0)),
                num_rows=int(geom.get("num_rows", 8)),
                row_spacing_meters=float(geom.get("row_spacing_meters", 1.0)),
                aisle_width_meters=float(geom.get("aisle_width_meters", 1.5)),
                row_length_meters=float(geom.get("row_length_meters", 18.0)),
                row_start_x_meters=float(geom.get("row_start_x_meters", 1.0)),
                equipment_stations=list(
                    geom.get("equipment_stations", [[0.5, 5.0], [19.5, 5.0]])
                ),
                grid_resolution=float(geom.get("grid_resolution", 0.25)),
            )

            # Override with explicit row list if present
            builder = EnvironmentBuilder(
                name=raw.get("name", "greenhouse_2d"),
                _grid_resolution=cfg2.grid_resolution,
            )
            floor_verts = [
                (0.0, 0.0),
                (cfg2.width_meters, 0.0),
                (cfg2.width_meters, cfg2.height_meters),
                (0.0, cfg2.height_meters),
            ]
            builder.add_region(ConvexPolygon(vertices=floor_verts))

            explicit_rows = geom.get("rows", [])
            if explicit_rows:
                for row in explicit_rows:
                    builder.add_connector(
                        LineSegment(
                            start=(float(row["start"][0]), float(row["start"][1])),
                            end=(float(row["end"][0]), float(row["end"][1])),
                        )
                    )
            else:
                # Parametric row generation
                y_start = (
                    cfg2.height_meters - (cfg2.num_rows - 1) * cfg2.row_spacing_meters
                ) / 2.0
                row_end_x = cfg2.row_start_x_meters + cfg2.row_length_meters
                for i in range(cfg2.num_rows):
                    y = y_start + i * cfg2.row_spacing_meters
                    builder.add_connector(
                        LineSegment(
                            start=(cfg2.row_start_x_meters, y),
                            end=(min(row_end_x, cfg2.width_meters - 0.5), y),
                        )
                    )

            sensors = geom.get("sensors", []) or geom.get("equipment_stations", [])
            for s in sensors:
                pos = s if isinstance(s, list) else [s["x"], s["y"]]
                builder.add_primitive(IsolatedPoint(position=(float(pos[0]), float(pos[1]))))

            env = builder.build()

        logger.info("Loaded greenhouse environment from %s", path)
        return env

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Environment:
        """Build from a config dict (e.g., loaded from YAML)."""
        env_type = str(d.get("type", "greenhouse_2d"))
        if "3d" in env_type or "tiered" in env_type:
            cfg = Greenhouse3DConfig(**{
                k: v for k, v in d.items()
                if k in Greenhouse3DConfig.__dataclass_fields__
            })
            return build_greenhouse_3d_tiered(cfg)
        cfg2 = Greenhouse2DConfig(**{
            k: v for k, v in d.items()
            if k in Greenhouse2DConfig.__dataclass_fields__
        })
        return build_greenhouse_2d(cfg2)
