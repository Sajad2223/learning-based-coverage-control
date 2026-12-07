"""RL density estimator trainer and DensityEstimator wrapper.

Uses Stable-Baselines3 PPO with:
* SubprocVecEnv for parallelism
* VecNormalize for reward/observation normalisation
* Checkpoint every 10^5 steps
* Tensorboard logging

The :class:`RLDensityEstimator` wraps the trained policy in the
:class:`~learned_density.density.base.DensityEstimator` interface.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from ..base import DensityEstimator
from .env import DensityEstimationEnv

logger = logging.getLogger(__name__)


def _make_env_fn(
    env: Environment,
    grid_h: int,
    grid_w: int,
    episode_length: int,
    lambda_cov: float,
    lambda_smooth: float,
    phi_ref_fn: Any,
    seed: int,
) -> Callable[[], DensityEstimationEnv]:
    def _init() -> DensityEstimationEnv:
        e = DensityEstimationEnv(
            env=env,
            grid_h=grid_h,
            grid_w=grid_w,
            episode_length=episode_length,
            lambda_cov=lambda_cov,
            lambda_smooth=lambda_smooth,
            phi_ref_fn=phi_ref_fn,
            seed=seed,
        )
        return e

    return _init


class RLDensityTrainer:
    """PPO trainer for the density-estimation environment.

    Parameters
    ----------
    env : Environment
    grid_h, grid_w : int
    episode_length : int
    lambda_cov, lambda_smooth : float
    total_timesteps : int
    n_envs : int  number of parallel worker environments
    learning_rate : float
    n_steps, batch_size, n_epochs : int  PPO hyperparameters
    gamma, gae_lambda : float
    clip_range : float
    checkpoint_dir : Path | str
    checkpoint_freq : int
    phi_ref_fn : callable | None
    seed : int
    """

    def __init__(
        self,
        env: Environment,
        grid_h: int = 32,
        grid_w: int = 32,
        episode_length: int = 200,
        lambda_cov: float = 0.1,
        lambda_smooth: float = 0.01,
        total_timesteps: int = 5_000_000,
        n_envs: int = 8,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        checkpoint_dir: Path | str = "models/rl_estimator",
        checkpoint_freq: int = 100_000,
        phi_ref_fn: Any = None,
        seed: int = 0,
    ) -> None:
        self._env = env
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.episode_length = episode_length
        self.lambda_cov = lambda_cov
        self.lambda_smooth = lambda_smooth
        self.total_timesteps = total_timesteps
        self.n_envs = n_envs
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_freq = checkpoint_freq
        self.phi_ref_fn = phi_ref_fn
        self.seed = seed
        self._model: Any = None  # SB3 PPO

    def train(self, resume_from: Path | None = None) -> Any:
        """Train the PPO agent.

        Parameters
        ----------
        resume_from : Path | None  checkpoint to resume from

        Returns
        -------
        trained SB3 PPO model
        """
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.env_util import make_vec_env
            from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
        except ImportError as exc:
            raise ImportError(
                "stable-baselines3 is required for RL training. "
                "Install with: pip install stable-baselines3"
            ) from exc

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        env_fns = [
            _make_env_fn(
                self._env,
                self.grid_h,
                self.grid_w,
                self.episode_length,
                self.lambda_cov,
                self.lambda_smooth,
                self.phi_ref_fn,
                seed=self.seed + i,
            )
            for i in range(self.n_envs)
        ]
        vec_env = SubprocVecEnv(env_fns) if self.n_envs > 1 else make_vec_env(
            env_fns[0], n_envs=1
        )
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

        if resume_from and resume_from.exists():
            logger.info("Resuming from checkpoint %s", resume_from)
            self._model = PPO.load(resume_from, env=vec_env)
        else:
            self._model = PPO(
                policy="CnnPolicy",
                env=vec_env,
                learning_rate=self.learning_rate,
                n_steps=self.n_steps,
                batch_size=self.batch_size,
                n_epochs=self.n_epochs,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                clip_range=self.clip_range,
                tensorboard_log=str(self.checkpoint_dir / "tb_logs"),
                seed=self.seed,
                verbose=1,
            )

        self._model.learn(
            total_timesteps=self.total_timesteps,
            callback=self._make_checkpoint_callback(),
        )
        self._model.save(str(self.checkpoint_dir / "final_model"))
        return self._model

    def _make_checkpoint_callback(self) -> Any:
        try:
            from stable_baselines3.common.callbacks import CheckpointCallback
            return CheckpointCallback(
                save_freq=max(self.checkpoint_freq // self.n_envs, 1),
                save_path=str(self.checkpoint_dir),
                name_prefix="rl_density",
            )
        except ImportError:
            return None


class RLDensityEstimator(DensityEstimator):
    """DensityEstimator interface wrapping a trained SB3 PPO policy.

    Parameters
    ----------
    grid_h, grid_w : int
    episode_length : int
    lambda_cov, lambda_smooth : float
    model_path : Path | None  path to a saved PPO checkpoint
    seed : int
    """

    def __init__(
        self,
        grid_h: int = 32,
        grid_w: int = 32,
        episode_length: int = 200,
        lambda_cov: float = 0.1,
        lambda_smooth: float = 0.01,
        model_path: Optional[Path] = None,
        seed: int = 0,
    ) -> None:
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.episode_length = episode_length
        self.lambda_cov = lambda_cov
        self.lambda_smooth = lambda_smooth
        self._model_path = model_path
        self.seed = seed

        self._env_instance: Optional[DensityEstimationEnv] = None
        self._sb3_model: Any = None
        self._phi_hat: NDArray[np.float64] = np.ones(grid_h * grid_w)
        self._obs: Optional[NDArray[np.float32]] = None

    def fit(self, events: list[Event], env: Environment) -> None:
        self._env_instance = DensityEstimationEnv(
            env=env,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            episode_length=self.episode_length,
            lambda_cov=self.lambda_cov,
            lambda_smooth=self.lambda_smooth,
            seed=self.seed,
        )
        obs, _ = self._env_instance.reset()
        self._obs = obs
        if events:
            self._env_instance.inject_events(events)
        self._phi_hat = self._env_instance._phi_hat.copy()
        logger.info("RLDensityEstimator.fit: %d events", len(events))

    def update(self, new_events: list[Event]) -> None:
        if self._env_instance is None or not new_events:
            return
        self._env_instance.inject_events(new_events)
        # Run one policy step if model available
        if self._sb3_model is not None and self._obs is not None:
            action, _ = self._sb3_model.predict(self._obs, deterministic=True)
            obs, _, _, _, _ = self._env_instance.step(action)
            self._obs = obs
        self._phi_hat = self._env_instance._phi_hat.copy()

    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        if self._env_instance is None:
            return np.ones(len(np.atleast_2d(q)))
        q = np.atleast_2d(q)
        grid = self._env_instance._grid_coords
        phi = self._phi_hat
        # Interpolate to query points using nearest-neighbour
        result = np.zeros(len(q))
        for i, pt in enumerate(q):
            dists = np.sum((grid - pt) ** 2, axis=1)
            idx = int(np.argmin(dists))
            result[i] = max(phi[idx], 1e-9)
        return result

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
        state = {
            "phi_hat": self._phi_hat,
            "grid_h": self.grid_h,
            "grid_w": self.grid_w,
        }
        with path.open("wb") as f:
            pickle.dump(state, f)
        if self._sb3_model is not None:
            self._sb3_model.save(str(path.with_suffix(".sb3")))

    def load(self, path: Path) -> None:
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        self._phi_hat = state["phi_hat"]
        sb3_path = Path(path).with_suffix(".sb3.zip")
        if sb3_path.exists():
            try:
                from stable_baselines3 import PPO
                self._sb3_model = PPO.load(str(sb3_path))
            except ImportError:
                logger.warning("stable-baselines3 not installed; cannot load SB3 model")

    @property
    def name(self) -> str:
        return "rl_estimator"
