"""Oracle density estimator: returns the true rate function exactly.

Only applicable to synthetic experiments where the true rate function ϕ⋆ is
known.  Used as an upper-bound baseline.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from .base import DensityEstimator

RateFn = Callable[[NDArray[np.float64], float], NDArray[np.float64]]


class OracleDensity(DensityEstimator):
    """Oracle density estimator with access to the true rate function ϕ⋆.

    Parameters
    ----------
    rate_fn : Callable[[NDArray, float], NDArray]
        The true rate function ϕ(q, t) → shape-(N,).
    """

    def __init__(self, rate_fn: RateFn) -> None:
        self._rate_fn = rate_fn
        self._env: Optional[Environment] = None

    def fit(self, events: list[Event], env: Environment) -> None:
        self._env = env

    def update(self, new_events: list[Event]) -> None:
        pass  # Oracle does not learn from data

    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        q = np.atleast_2d(q)
        return self._rate_fn(q, t or 0.0)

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
            pickle.dump(self._rate_fn, f)

    def load(self, path: Path) -> None:
        with Path(path).open("rb") as f:
            self._rate_fn = pickle.load(f)

    @property
    def name(self) -> str:
        return "oracle"
