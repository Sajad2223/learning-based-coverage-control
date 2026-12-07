"""Tests for the RL density-estimation Gymnasium environment."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.density.rl_estimator.env import DensityEstimationEnv
from learned_density.environments.builder import build_simple_rect


@pytest.fixture
def env():
    return build_simple_rect("rl_test", 5.0, 5.0, grid_resolution=0.5)


@pytest.fixture
def rl_env(env):
    return DensityEstimationEnv(env, grid_h=8, grid_w=8, episode_length=10, seed=0)


def test_observation_space_shape(rl_env):
    obs, _ = rl_env.reset()
    assert obs.shape == rl_env.observation_space.shape
    assert obs.shape == (5, 8, 8)


def test_action_space_shape(rl_env):
    assert rl_env.action_space.shape == (64,)


def test_reset_returns_valid_obs(rl_env):
    obs, info = rl_env.reset()
    assert obs.dtype == np.float32
    assert obs.shape == (5, 8, 8)
    assert isinstance(info, dict)


def test_step_returns_correct_types(rl_env):
    rl_env.reset()
    action = rl_env.action_space.sample()
    obs, reward, terminated, truncated, info = rl_env.step(action)
    assert obs.shape == (5, 8, 8)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_episode_terminates_after_max_steps(rl_env):
    rl_env.reset()
    truncated = False
    for _ in range(10):
        action = rl_env.action_space.sample()
        _, _, terminated, truncated, _ = rl_env.step(action)
    assert truncated or terminated


def test_inject_events_updates_count_channel(rl_env, env):
    from learned_density.data.schemas import Event
    rl_env.reset()
    ev = Event(event_id="e1", timestamp=0.0, x=2.5, y=2.5)
    rl_env.inject_events([ev])
    # Channel 0 should have at least one non-zero cell
    obs = rl_env._get_obs()
    assert obs[0].max() > 0  # log-count channel


def test_density_stays_positive(rl_env):
    rl_env.reset()
    for _ in range(5):
        action = rl_env.action_space.sample()
        rl_env.step(action)
    assert np.all(rl_env._phi_hat > 0)


def test_observation_channels_finite(rl_env):
    rl_env.reset()
    for _ in range(3):
        action = rl_env.action_space.sample()
        obs, _, _, _, _ = rl_env.step(action)
    assert np.all(np.isfinite(obs))
