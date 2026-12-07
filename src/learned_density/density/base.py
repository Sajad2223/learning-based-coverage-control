"""Abstract DensityEstimator interface.

Every density estimator (oracle, KDE, GP, RL) must implement this interface.
The coverage controller uses only this interface — estimators are plug-and-play.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment


class DensityEstimator(ABC):
    """Abstract spatiotemporal density estimator.

    The density function ϕ: Q × ℝ → ℝ₊₀ assigns a nonnegative rate to each
    (location, time) pair.  It is used to weight the coverage cost:

        H = ∫_Q min_i d_g(p_i, q)^2 · ϕ(q, t) dq

    Subclasses must implement all abstract methods.
    """

    @abstractmethod
    def fit(self, events: list[Event], env: Environment) -> None:
        """Fit the estimator on a list of observed events.

        Parameters
        ----------
        events : list of Event
        env : Environment
        """

    @abstractmethod
    def update(self, new_events: list[Event]) -> None:
        """Incrementally update the estimator with new events.

        Parameters
        ----------
        new_events : list of Event received since the last call
        """

    @abstractmethod
    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        """Return the posterior mean density at locations ``q``.

        Parameters
        ----------
        q : shape-(N, 2) array of query points
        t : float | None  query time (ignored by time-stationary estimators)

        Returns
        -------
        phi_hat : shape-(N,) nonneg array
        """

    @abstractmethod
    def predict_with_uncertainty(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return posterior mean and standard deviation.

        Parameters
        ----------
        q : shape-(N, 2) query points
        t : float | None

        Returns
        -------
        mean : shape-(N,)
        std  : shape-(N,) (returns zeros for deterministic estimators)
        """

    @abstractmethod
    def field(
        self,
        grid: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        """Return density values over an entire grid.

        Convenience wrapper around :meth:`predict`.

        Parameters
        ----------
        grid : shape-(N, 2) grid points
        t : float | None

        Returns
        -------
        phi_hat : shape-(N,)
        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """Serialise estimator state to ``path``."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load estimator state from ``path``."""

    # ------------------------------------------------------------------
    # Optional helpers with default implementations
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def is_probabilistic(self) -> bool:
        """Return True if the estimator provides meaningful uncertainty."""
        return False
