"""Kernel Density Estimate (KDE) density baseline.

Uses a Gaussian kernel over Euclidean spatial coordinates (ignores geodesic
geometry).  Serves as a non-Bayesian, non-geodesic baseline that quantifies
the benefit of the geodesic feature embedding.

The KDE density is

    ϕ̂(q) = (1/N) Σ_n K((q - q_n) / h)

where K is the Gaussian kernel and h is the bandwidth selected by
Scott's rule or supplied explicitly.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import KernelDensity

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from .base import DensityEstimator

logger = logging.getLogger(__name__)


class KDEDensity(DensityEstimator):
    """Gaussian KDE density estimator over Euclidean coordinates.

    Parameters
    ----------
    bandwidth : float | None
        If None, bandwidth is selected by Scott's rule after observing data.
    kernel : str
        Kernel name passed to sklearn KernelDensity (default ``"gaussian"``).
    """

    def __init__(
        self,
        bandwidth: Optional[float] = None,
        kernel: str = "gaussian",
    ) -> None:
        self._bandwidth = bandwidth
        self._kernel = kernel
        self._kde: Optional[KernelDensity] = None
        self._n_events: int = 0
        self._positions: Optional[NDArray[np.float64]] = None
        self._env: Optional[Environment] = None
        self._scale: float = 1.0

    def fit(self, events: list[Event], env: Environment) -> None:
        self._env = env
        if not events:
            logger.warning("KDE.fit called with empty event list")
            return
        positions = np.array([[e.x, e.y] for e in events], dtype=np.float64)
        self._positions = positions
        self._n_events = len(events)
        self._fit_kde(positions)

    def _fit_kde(self, positions: NDArray[np.float64]) -> None:
        n, d = positions.shape
        if self._bandwidth is None:
            # Scott's rule: h = n^(-1/(d+4))
            bw = n ** (-1.0 / (d + 4))
        else:
            bw = self._bandwidth
        self._kde = KernelDensity(bandwidth=bw, kernel=self._kernel)
        self._kde.fit(positions)
        # Normalisation constant so that mean density ≈ 1
        grid = self._env.grid_points() if self._env is not None else positions
        log_dens = self._kde.score_samples(grid)
        self._scale = float(np.exp(np.max(log_dens)))
        logger.debug("KDE fitted: n=%d, bw=%.4f, scale=%.4f", n, bw, self._scale)

    def update(self, new_events: list[Event]) -> None:
        """Refit the KDE with the union of old and new events."""
        if not new_events:
            return
        new_pos = np.array([[e.x, e.y] for e in new_events], dtype=np.float64)
        if self._positions is None:
            self._positions = new_pos
        else:
            self._positions = np.vstack([self._positions, new_pos])
        self._n_events = len(self._positions)
        self._fit_kde(self._positions)

    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        q = np.atleast_2d(q)
        if self._kde is None:
            return np.ones(len(q), dtype=np.float64)
        log_dens = self._kde.score_samples(q)
        raw = np.exp(log_dens)
        return np.maximum(raw / max(self._scale, 1e-12), 1e-9)

    def predict_with_uncertainty(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        mean = self.predict(q, t)
        return mean, np.zeros_like(mean)

    def field(
        self,
        grid: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        return self.predict(grid, t)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "kde": self._kde,
                    "positions": self._positions,
                    "n_events": self._n_events,
                    "scale": self._scale,
                    "bandwidth": self._bandwidth,
                    "kernel": self._kernel,
                },
                f,
            )

    def load(self, path: Path) -> None:
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        self._kde = state["kde"]
        self._positions = state["positions"]
        self._n_events = state["n_events"]
        self._scale = state["scale"]
        self._bandwidth = state["bandwidth"]
        self._kernel = state["kernel"]

    @property
    def name(self) -> str:
        return "kde"
