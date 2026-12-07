"""Uniform density baseline: ϕ ≡ 1 everywhere.

Used as a lower-bound baseline that assigns equal importance to all
locations regardless of event history.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from .base import DensityEstimator


class UniformDensity(DensityEstimator):
    """Uniform (uninformative) density ϕ ≡ 1.

    Serves as the trivial lower-bound baseline.
    """

    def __init__(self) -> None:
        self._env: Optional[Environment] = None

    def fit(self, events: list[Event], env: Environment) -> None:
        self._env = env

    def update(self, new_events: list[Event]) -> None:
        pass

    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        q = np.atleast_2d(q)
        return np.ones(len(q), dtype=np.float64)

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
            pickle.dump({}, f)

    def load(self, path: Path) -> None:
        pass

    @property
    def name(self) -> str:
        return "uniform"
