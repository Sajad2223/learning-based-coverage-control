"""Gymnasium environment for RL-based density estimation.

State: 5-channel (C, H, W) tensor
  Ch 0: log empirical event count per cell (recent window)
  Ch 1: time-since-last-event per cell
  Ch 2: current density estimate (mean)
  Ch 3: current density variance proxy
  Ch 4: agent occupancy heatmap

Action: continuous Δ ∈ ℝ^(H×W) — additive adjustment to current density
         after softplus normalisation.

Reward: r_t = -KL(ϕ_t || ϕ̂_t) + λ_cov · ΔH_cov_t - λ_smooth · TV(ϕ̂_t)
"""
from __future__ import annotations

import logging
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from .reward import compute_reward

logger = logging.getLogger(__name__)

_SOFTPLUS_THRESHOLD = 20.0  # numerical stability


def softplus(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable softplus: log(1 + exp(x))."""
    return np.where(
        x > _SOFTPLUS_THRESHOLD,
        x,
        np.log1p(np.exp(np.clip(x, -500, _SOFTPLUS_THRESHOLD))),
    )


class DensityEstimationEnv(gym.Env):
    """Gymnasium environment for density-estimation as a sequential decision problem.

    Parameters
    ----------
    env : Environment
    grid_h, grid_w : int
        Resolution of the density grid.
    episode_length : int
        Maximum steps per episode.
    lambda_cov : float
    lambda_smooth : float
    event_window : int
        Number of recent time steps used for the event-count channel.
    phi_ref_fn : callable | None
        Function returning the reference density (oracle for synthetic).
    seed : int | None
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        env: Environment,
        grid_h: int = 32,
        grid_w: int = 32,
        episode_length: int = 200,
        lambda_cov: float = 0.1,
        lambda_smooth: float = 0.01,
        event_window: int = 10,
        phi_ref_fn: Any = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self._env = env
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.episode_length = episode_length
        self.lambda_cov = lambda_cov
        self.lambda_smooth = lambda_smooth
        self.event_window = event_window
        self.phi_ref_fn = phi_ref_fn

        n_cells = grid_h * grid_w
        n_channels = 5

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_channels, grid_h, grid_w),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(grid_h * grid_w,),
            dtype=np.float32,
        )

        # Internal state
        self._step_count: int = 0
        self._phi_hat: NDArray[np.float64] = np.ones(n_cells)
        self._phi_var: NDArray[np.float64] = np.ones(n_cells)
        self._event_counts: NDArray[np.float64] = np.zeros(n_cells)
        self._time_since_event: NDArray[np.float64] = np.ones(n_cells) * float(event_window)
        self._agent_heatmap: NDArray[np.float64] = np.zeros(n_cells)
        self._prev_coverage_cost: float = 0.0

        self._np_rng = np.random.default_rng(seed)
        self._event_buffer: list[Event] = []
        self._grid_coords: NDArray[np.float64] = self._make_grid_coords()

    def _make_grid_coords(self) -> NDArray[np.float64]:
        bb = self._env.bounding_box()
        xs = np.linspace(bb[0], bb[2], self.grid_w)
        ys = np.linspace(bb[1], bb[3], self.grid_h)
        xx, yy = np.meshgrid(xs, ys)
        return np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        if seed is not None:
            self._np_rng = np.random.default_rng(seed)
        n_cells = self.grid_h * self.grid_w
        self._step_count = 0
        self._phi_hat = np.ones(n_cells)
        self._phi_var = np.ones(n_cells)
        self._event_counts = np.zeros(n_cells)
        self._time_since_event = np.ones(n_cells) * float(self.event_window)
        self._agent_heatmap = np.zeros(n_cells)
        self._prev_coverage_cost = 0.0
        self._event_buffer = []
        obs = self._get_obs()
        return obs, {}

    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], SupportsFloat, bool, bool, dict[str, Any]]:
        action_np = np.asarray(action, dtype=np.float64).ravel()

        # Apply softplus to enforce non-negativity; additive update
        delta = softplus(action_np)
        self._phi_hat = softplus(np.log1p(self._phi_hat) + delta * 0.1)
        # Normalise to mean 1
        mean_phi = float(self._phi_hat.mean())
        if mean_phi > 1e-9:
            self._phi_hat = self._phi_hat / mean_phi

        # Increment time-since-event
        self._time_since_event = np.minimum(
            self._time_since_event + 1.0, float(self.event_window)
        )

        # Compute coverage cost proxy
        curr_cost = float(np.sum(self._phi_hat * np.arange(len(self._phi_hat)) * 0.01))
        delta_cov = self._prev_coverage_cost - curr_cost
        self._prev_coverage_cost = curr_cost

        # Reference density
        phi_ref = None
        if self.phi_ref_fn is not None:
            t = float(self._step_count)
            phi_ref = np.maximum(
                self.phi_ref_fn(self._grid_coords, t), 1e-9
            )

        reward = compute_reward(
            phi_hat=self._phi_hat,
            phi_ref=phi_ref,
            delta_cov=delta_cov,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            lambda_cov=self.lambda_cov,
            lambda_smooth=self.lambda_smooth,
        )

        self._step_count += 1
        terminated = False
        truncated = self._step_count >= self.episode_length
        obs = self._get_obs()
        info: dict[str, Any] = {"coverage_cost": curr_cost}
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> NDArray[np.float32]:
        h, w = self.grid_h, self.grid_w

        # Ch 0: log event count (normalised by running max)
        max_count = float(self._event_counts.max()) or 1.0
        ch0 = np.log1p(self._event_counts / max_count).reshape(h, w)

        # Ch 1: time-since-last-event (normalised)
        ch1 = (self._time_since_event / float(self.event_window)).reshape(h, w)

        # Ch 2: current density estimate
        max_phi = float(self._phi_hat.max()) or 1.0
        ch2 = (self._phi_hat / max_phi).reshape(h, w)

        # Ch 3: variance proxy
        max_var = float(self._phi_var.max()) or 1.0
        ch3 = (self._phi_var / max_var).reshape(h, w)

        # Ch 4: agent heatmap
        max_heat = float(self._agent_heatmap.max()) or 1.0
        ch4 = (self._agent_heatmap / max_heat).reshape(h, w)

        obs = np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32)
        return obs

    def inject_events(self, events: list[Event]) -> None:
        """Inject new events into the observation state.

        Parameters
        ----------
        events : list of Event
        """
        for e in events:
            # Find nearest cell
            dists = np.sum((self._grid_coords - np.array([e.x, e.y])) ** 2, axis=1)
            idx = int(np.argmin(dists))
            self._event_counts[idx] += 1.0
            self._time_since_event[idx] = 0.0

    def inject_agent_positions(self, positions: NDArray[np.float64]) -> None:
        """Update the agent occupancy heatmap channel.

        Parameters
        ----------
        positions : shape-(n_agents, 2)
        """
        self._agent_heatmap[:] = 0.0
        for pos in positions:
            dists = np.sum((self._grid_coords - pos) ** 2, axis=1)
            idx = int(np.argmin(dists))
            self._agent_heatmap[idx] += 1.0
