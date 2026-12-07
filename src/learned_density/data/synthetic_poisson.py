"""Synthetic spatiotemporal Poisson event generators.

Three rate-function families:

``static_multimodal``
    Sum of K Gaussian peaks with fixed means and bandwidths.

``drifting_multimodal``
    Gaussian peaks whose centres follow a slow harmonic drift
    μ_k(t) = μ_k^(0) + A_k sin(ω_k t + φ_k).

``regime_switching``
    Rate switches between two configurations at random times
    drawn from an exponential distribution.

References
----------
Kingman, *Poisson Processes*, Oxford (1993), Chapter 5.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

logger = logging.getLogger(__name__)


RateFn = Callable[[NDArray[np.float64], float], NDArray[np.float64]]


# ---------------------------------------------------------------------------
# Rate function families
# ---------------------------------------------------------------------------


@dataclass
class StaticMultimodalConfig:
    """Configuration for a static multimodal Poisson rate.

    Parameters
    ----------
    means : list of [x, y]  peak centres
    bandwidths : list of float  Gaussian σ per peak
    amplitudes : list of float  peak heights (rate contribution)
    """

    means: list[list[float]]
    bandwidths: list[float]
    amplitudes: list[float]

    def build(self) -> RateFn:
        """Return the rate function ϕ(q, t) -> shape-(N,) rates."""
        means_arr = np.array(self.means, dtype=np.float64)
        bws = np.array(self.bandwidths, dtype=np.float64)
        amps = np.array(self.amplitudes, dtype=np.float64)

        def rate_fn(q: NDArray[np.float64], t: float) -> NDArray[np.float64]:
            # q: (N, 2)
            result = np.zeros(len(q), dtype=np.float64)
            for mu, sigma, amp in zip(means_arr, bws, amps):
                sq_dist = np.sum((q - mu) ** 2, axis=1)
                result += amp * np.exp(-0.5 * sq_dist / sigma**2)
            return np.maximum(result, 1e-9)

        return rate_fn


@dataclass
class DriftingMultimodalConfig:
    """Configuration for a drifting multimodal Poisson rate.

    Parameters
    ----------
    means_0 : list of [x, y]  initial peak centres
    amplitudes : list of float
    amplitudes_drift : list of [ax, ay]  harmonic drift amplitudes
    bandwidths : list of float
    frequencies : list of float  angular frequencies ω_k
    phases : list of float  phases φ_k
    """

    means_0: list[list[float]]
    amplitudes: list[float]
    amplitudes_drift: list[list[float]]
    bandwidths: list[float]
    frequencies: list[float]
    phases: list[float]

    def build(self) -> RateFn:
        mu0 = np.array(self.means_0, dtype=np.float64)
        amps = np.array(self.amplitudes, dtype=np.float64)
        A = np.array(self.amplitudes_drift, dtype=np.float64)
        bws = np.array(self.bandwidths, dtype=np.float64)
        omegas = np.array(self.frequencies, dtype=np.float64)
        phases = np.array(self.phases, dtype=np.float64)

        def rate_fn(q: NDArray[np.float64], t: float) -> NDArray[np.float64]:
            result = np.zeros(len(q), dtype=np.float64)
            for k in range(len(mu0)):
                mu_t = mu0[k] + A[k] * np.sin(omegas[k] * t + phases[k])
                sq_dist = np.sum((q - mu_t) ** 2, axis=1)
                result += amps[k] * np.exp(-0.5 * sq_dist / bws[k] ** 2)
            return np.maximum(result, 1e-9)

        return rate_fn


@dataclass
class RegimeSwitchingConfig:
    """Configuration for a regime-switching Poisson rate.

    Parameters
    ----------
    configs_a, configs_b : StaticMultimodalConfig
        The two rate configurations.
    switch_rate : float
        Rate parameter λ of the exponential holding-time distribution.
    """

    configs_a: StaticMultimodalConfig
    configs_b: StaticMultimodalConfig
    switch_rate: float = 0.1

    def build(self, rng: np.random.Generator) -> tuple[RateFn, Callable[[float], int]]:
        """Return (rate_fn, regime_fn).

        Parameters
        ----------
        rng : np.random.Generator

        Returns
        -------
        rate_fn : ϕ(q, t) -> shape-(N,)
        regime_fn : t -> 0 or 1 (current regime)
        """
        fn_a = self.configs_a.build()
        fn_b = self.configs_b.build()
        fns = [fn_a, fn_b]

        # Pre-sample regime change times over a long horizon
        n_switches = 10_000
        holding_times = rng.exponential(1.0 / self.switch_rate, size=n_switches)
        switch_times = np.concatenate([[0.0], np.cumsum(holding_times)])
        initial_regime = int(rng.integers(0, 2))

        def regime_at(t: float) -> int:
            idx = np.searchsorted(switch_times, t, side="right") - 1
            return (initial_regime + int(idx)) % 2

        def rate_fn(q: NDArray[np.float64], t: float) -> NDArray[np.float64]:
            return fns[regime_at(t)](q, t)

        return rate_fn, regime_at


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------


class SpatiotemporalPoissonProcess:
    """Spatiotemporal inhomogeneous Poisson process by thinning (Lewis-Shedler).

    Parameters
    ----------
    env : Environment
        Used for the spatial domain (bounding box).
    rate_fn : Callable[[NDArray, float], NDArray]
        ``ϕ(q, t)`` → shape-(N,) nonnegative rates.
    rng : np.random.Generator
    max_rate : float | None
        Upper bound on ``ϕ`` for the thinning proposal.  If ``None``,
        estimated automatically by evaluating ``rate_fn`` on the grid.
    """

    def __init__(
        self,
        env: Environment,
        rate_fn: RateFn,
        rng: np.random.Generator,
        max_rate: float | None = None,
    ) -> None:
        self.env = env
        self.rate_fn = rate_fn
        self.rng = rng
        self._max_rate = max_rate
        self._event_counter = 0

    def _estimate_max_rate(self, t: float) -> float:
        """Estimate the spatial maximum of ϕ(·, t) over the grid."""
        grid = self.env.grid_points()
        rates = self.rate_fn(grid, t)
        return float(np.max(rates)) * 2.0

    def sample(
        self,
        t_start: float,
        t_end: float,
    ) -> list[Event]:
        """Sample events from the Poisson process on ``[t_start, t_end]``.

        Uses the thinning method (superposition of a homogeneous Poisson
        process at rate ``max_rate`` over the spatial domain, followed by
        acceptance-rejection).

        Parameters
        ----------
        t_start, t_end : float

        Returns
        -------
        list of Event, sorted by timestamp
        """
        bb = self.env.bounding_box()
        area = (bb[2] - bb[0]) * (bb[3] - bb[1])
        dt = t_end - t_start
        if dt <= 0:
            return []

        # Estimate max rate at midpoint
        t_mid = (t_start + t_end) / 2.0
        max_rate = self._max_rate or self._estimate_max_rate(t_mid)
        proposal_rate = max_rate * area * dt

        # Proposal: homogeneous Poisson on the bounding-box × time
        n_proposal = self.rng.poisson(proposal_rate)
        if n_proposal == 0:
            return []

        # Uniform spatial proposals over bounding box
        xs = self.rng.uniform(bb[0], bb[2], size=n_proposal)
        ys = self.rng.uniform(bb[1], bb[3], size=n_proposal)
        ts = self.rng.uniform(t_start, t_end, size=n_proposal)
        proposals = np.column_stack([xs, ys])

        events: list[Event] = []
        fs = self.env.free_space()

        for i in range(n_proposal):
            q = proposals[i]
            from shapely.geometry import Point

            if not fs.contains(Point(q)):
                continue
            actual_rate = float(self.rate_fn(q[None, :], float(ts[i]))[0])
            accept_prob = actual_rate / max_rate
            if self.rng.uniform() < accept_prob:
                self._event_counter += 1
                events.append(
                    Event(
                        event_id=f"synth_{self._event_counter:08d}",
                        timestamp=float(ts[i]),
                        x=float(q[0]),
                        y=float(q[1]),
                        event_type="synthetic",
                    )
                )

        events.sort(key=lambda e: e.timestamp)
        logger.debug(
            "Sampled %d events from t=%.2f to t=%.2f (proposal=%d)",
            len(events),
            t_start,
            t_end,
            n_proposal,
        )
        return events


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------


def make_static_rate(
    env: Environment,
    means: list[list[float]] | None = None,
    bandwidths: list[float] | None = None,
    amplitudes: list[float] | None = None,
) -> RateFn:
    """Build a static multimodal rate function with sensible defaults.

    Parameters
    ----------
    env : Environment
    means, bandwidths, amplitudes : optional overrides

    Returns
    -------
    RateFn
    """
    bb = env.bounding_box()
    cx = (bb[0] + bb[2]) / 2.0
    cy = (bb[1] + bb[3]) / 2.0
    w = bb[2] - bb[0]
    h = bb[3] - bb[1]

    if means is None:
        means = [
            [cx - w * 0.25, cy - h * 0.2],
            [cx + w * 0.25, cy + h * 0.2],
            [cx, cy],
        ]
    if bandwidths is None:
        bandwidths = [min(w, h) * 0.15] * len(means)
    if amplitudes is None:
        amplitudes = [1.0] * len(means)

    cfg = StaticMultimodalConfig(means=means, bandwidths=bandwidths, amplitudes=amplitudes)
    return cfg.build()


def make_drifting_rate(
    env: Environment,
    n_peaks: int = 2,
    rng: np.random.Generator | None = None,
) -> RateFn:
    """Build a drifting multimodal rate function with random drift parameters.

    Parameters
    ----------
    env : Environment
    n_peaks : int
    rng : np.random.Generator (default: system default)

    Returns
    -------
    RateFn
    """
    if rng is None:
        rng = np.random.default_rng()
    bb = env.bounding_box()
    w = bb[2] - bb[0]
    h = bb[3] - bb[1]

    means_0 = [
        [
            float(rng.uniform(bb[0] + 0.1 * w, bb[2] - 0.1 * w)),
            float(rng.uniform(bb[1] + 0.1 * h, bb[3] - 0.1 * h)),
        ]
        for _ in range(n_peaks)
    ]
    drifts = [[float(rng.uniform(0.05, 0.15) * w), float(rng.uniform(0.05, 0.15) * h)]
              for _ in range(n_peaks)]
    bws = [min(w, h) * 0.15] * n_peaks
    amps = [1.0] * n_peaks
    freqs = [float(rng.uniform(0.05, 0.2))] * n_peaks
    phases = [float(rng.uniform(0, 2 * np.pi))] * n_peaks

    cfg = DriftingMultimodalConfig(
        means_0=means_0,
        amplitudes=amps,
        amplitudes_drift=drifts,
        bandwidths=bws,
        frequencies=freqs,
        phases=phases,
    )
    return cfg.build()
