"""Pydantic schemas for event records and related data structures.

The canonical event record is :class:`Event`.  Every data source
(greenhouse loader, synthetic Poisson generator) produces ``list[Event]``
objects that flow into density estimators.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field


class Event(BaseModel):
    """A single spatiotemporal event.

    Parameters
    ----------
    event_id : str
    timestamp : float
        Seconds since the dataset epoch (aligned by the loader).
    x : float
        X-coordinate in metres.
    y : float
        Y-coordinate in metres.
    z : float | None
        Z-coordinate in metres (3D environments only).
    event_type : str
        Free-form type label (e.g., ``"growth_anomaly"``, ``"pest"``).
    severity : float | None
        Optional severity score in [0, 1].
    source_sensor : str | None
    confidence : float | None
        Confidence in [0, 1] from the source detector.
    """

    event_id: str
    timestamp: float = Field(..., description="Seconds since dataset epoch")
    x: float
    y: float
    z: Optional[float] = None
    event_type: str = "unknown"
    severity: Optional[float] = Field(None, ge=0.0, le=1.0)
    source_sensor: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)

    @property
    def position_2d(self) -> NDArray[np.float64]:
        """Return (x, y) as a shape-(2,) array."""
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def position_3d(self) -> NDArray[np.float64]:
        """Return (x, y, z) as a shape-(3,) array; z defaults to 0."""
        return np.array([self.x, self.y, self.z or 0.0], dtype=np.float64)

    model_config = {"frozen": False}


class EventBatch(BaseModel):
    """An ordered, time-sorted collection of events.

    Parameters
    ----------
    events : list of Event
    t_start : float  start of the time window
    t_end : float    end of the time window
    experiment_id : str | None
    """

    events: list[Event] = Field(default_factory=list)
    t_start: float = 0.0
    t_end: float = 1.0
    experiment_id: Optional[str] = None

    @property
    def positions_2d(self) -> NDArray[np.float64]:
        """Return shape-(N, 2) array of event positions."""
        if not self.events:
            return np.zeros((0, 2), dtype=np.float64)
        return np.array([[e.x, e.y] for e in self.events], dtype=np.float64)

    @property
    def timestamps(self) -> NDArray[np.float64]:
        """Return shape-(N,) array of event timestamps."""
        return np.array([e.timestamp for e in self.events], dtype=np.float64)

    def time_slice(self, t0: float, t1: float) -> EventBatch:
        """Return a new batch restricted to events in ``[t0, t1]``.

        Parameters
        ----------
        t0, t1 : float
        """
        filtered = [e for e in self.events if t0 <= e.timestamp <= t1]
        return EventBatch(
            events=filtered,
            t_start=t0,
            t_end=t1,
            experiment_id=self.experiment_id,
        )

    def __len__(self) -> int:
        return len(self.events)


class GreenhouseLayoutSchema(BaseModel):
    """Schema for the ``greenhouse_layout.{json,yaml}`` file.

    Parameters
    ----------
    name : str
    type : str
        ``"greenhouse_2d"`` or ``"greenhouse_3d_tiered"``.
    geometry : dict
        Passed to :class:`~learned_density.environments.greenhouse.GreenhouseEnvironment`.
    """

    name: str
    type: str = "greenhouse_2d"
    geometry: dict[str, object]


class ExperimentMetadata(BaseModel):
    """Schema for ``events/<experiment_id>/metadata.json``.

    Parameters
    ----------
    experiment_id : str
    date_start : str  ISO-8601 date string
    date_end : str
    treatment : str  e.g. ``"LED_full_spectrum"``
    cultivar : str
    sensor_config : dict | None
    notes : str | None
    """

    experiment_id: str
    date_start: str
    date_end: str
    treatment: str = "unknown"
    cultivar: str = "unknown"
    sensor_config: Optional[dict[str, object]] = None
    notes: Optional[str] = None
