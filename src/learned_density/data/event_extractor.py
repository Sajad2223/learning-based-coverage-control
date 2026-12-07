"""Event extractor: convert continuous sensor time series to discrete events.

Three thresholding strategies:

``zscore``
    An event fires when |x - μ| > k·σ (rolling statistics).

``quantile``
    An event fires when x exceeds the (1 - α) empirical quantile.

``changepoint``
    Uses Bayesian online change-point detection via the ``ruptures`` library.

The extractor is used only when pre-labelled ``events.csv`` files are not
available; otherwise the loader uses labelled events directly.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .schemas import Event

logger = logging.getLogger(__name__)


class ExtractionMethod(str, Enum):
    ZSCORE = "zscore"
    QUANTILE = "quantile"
    CHANGEPOINT = "changepoint"


@dataclass
class ZScoreConfig:
    """Parameters for z-score thresholding.

    Parameters
    ----------
    k : float
        Number of standard deviations above which an event fires.
    window : int
        Rolling window size for computing μ and σ.
    """

    k: float = 3.0
    window: int = 50


@dataclass
class QuantileConfig:
    """Parameters for quantile thresholding.

    Parameters
    ----------
    alpha : float
        Events fire when x > quantile(1 - alpha).
    """

    alpha: float = 0.05


@dataclass
class ChangepointConfig:
    """Parameters for change-point detection via ``ruptures``.

    Parameters
    ----------
    model : str
        Cost function passed to ``ruptures.Binseg``.
    min_size : int
        Minimum segment length.
    penalty : float
        Penalty for the number of change points.
    """

    model: str = "rbf"
    min_size: int = 5
    penalty: float = 3.0


class EventExtractor:
    """Convert a continuous time series to discrete spatiotemporal events.

    Parameters
    ----------
    method : ExtractionMethod or str
    config : ZScoreConfig | QuantileConfig | ChangepointConfig | None
    sensor_id : str
    x_pos, y_pos : float
        Spatial location of the sensor.
    """

    def __init__(
        self,
        method: ExtractionMethod | str = ExtractionMethod.ZSCORE,
        config: ZScoreConfig | QuantileConfig | ChangepointConfig | None = None,
        sensor_id: str = "sensor_0",
        x_pos: float = 0.0,
        y_pos: float = 0.0,
    ) -> None:
        self.method = ExtractionMethod(method)
        self.sensor_id = sensor_id
        self.x_pos = x_pos
        self.y_pos = y_pos

        if config is None:
            if self.method == ExtractionMethod.ZSCORE:
                config = ZScoreConfig()
            elif self.method == ExtractionMethod.QUANTILE:
                config = QuantileConfig()
            else:
                config = ChangepointConfig()
        self.config = config

        self._event_counter = 0

    def extract(
        self,
        timestamps: NDArray[np.float64],
        values: NDArray[np.float64],
        event_type: str = "sensor_anomaly",
    ) -> list[Event]:
        """Extract events from a time series.

        Parameters
        ----------
        timestamps : shape-(T,) array of time values (seconds)
        values : shape-(T,) array of sensor readings
        event_type : str

        Returns
        -------
        list of Event (sorted by timestamp)
        """
        if self.method == ExtractionMethod.ZSCORE:
            return self._zscore_extract(timestamps, values, event_type)
        if self.method == ExtractionMethod.QUANTILE:
            return self._quantile_extract(timestamps, values, event_type)
        return self._changepoint_extract(timestamps, values, event_type)

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _zscore_extract(
        self,
        ts: NDArray[np.float64],
        vals: NDArray[np.float64],
        event_type: str,
    ) -> list[Event]:
        assert isinstance(self.config, ZScoreConfig)
        cfg = self.config
        s = pd.Series(vals)
        roll = s.rolling(window=cfg.window, min_periods=1)
        mu = roll.mean().to_numpy()
        sigma = roll.std(ddof=0).to_numpy()
        sigma = np.where(sigma < 1e-9, 1.0, sigma)
        zscores = np.abs((vals - mu) / sigma)
        mask = zscores > cfg.k
        return self._mask_to_events(ts, mask, event_type)

    def _quantile_extract(
        self,
        ts: NDArray[np.float64],
        vals: NDArray[np.float64],
        event_type: str,
    ) -> list[Event]:
        assert isinstance(self.config, QuantileConfig)
        threshold = float(np.quantile(vals, 1.0 - self.config.alpha))
        mask = vals > threshold
        return self._mask_to_events(ts, mask, event_type)

    def _changepoint_extract(
        self,
        ts: NDArray[np.float64],
        vals: NDArray[np.float64],
        event_type: str,
    ) -> list[Event]:
        assert isinstance(self.config, ChangepointConfig)
        try:
            import ruptures as rpt
        except ImportError as exc:
            raise ImportError(
                "ruptures is required for change-point detection. "
                "Install with: pip install ruptures"
            ) from exc

        cfg = self.config
        algo = rpt.Binseg(model=cfg.model, min_size=cfg.min_size).fit(vals.reshape(-1, 1))
        breakpoints = algo.predict(pen=cfg.penalty)
        # Each breakpoint index marks a change-point event
        events: list[Event] = []
        for bp in breakpoints[:-1]:  # last entry is len(signal)
            if bp < len(ts):
                self._event_counter += 1
                events.append(
                    Event(
                        event_id=f"{self.sensor_id}_cp_{self._event_counter:06d}",
                        timestamp=float(ts[bp]),
                        x=self.x_pos,
                        y=self.y_pos,
                        event_type=event_type,
                        source_sensor=self.sensor_id,
                    )
                )
        events.sort(key=lambda e: e.timestamp)
        return events

    def _mask_to_events(
        self,
        ts: NDArray[np.float64],
        mask: NDArray[np.bool_],
        event_type: str,
    ) -> list[Event]:
        events: list[Event] = []
        for t in ts[mask]:
            self._event_counter += 1
            events.append(
                Event(
                    event_id=f"{self.sensor_id}_evt_{self._event_counter:06d}",
                    timestamp=float(t),
                    x=self.x_pos,
                    y=self.y_pos,
                    event_type=event_type,
                    source_sensor=self.sensor_id,
                )
            )
        events.sort(key=lambda e: e.timestamp)
        return events
