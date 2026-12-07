"""Convolutional actor-critic policy for the density-estimation RL agent.

Architecture
------------
Shared backbone: 3 conv layers (32, 64, 64 channels, 3×3 kernel, ReLU).

Actor head: 1×1 conv → per-cell mean + single global log-variance.

Critic head: spatial average pooling → MLP → scalar value.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ConvBackbone(nn.Module):
    """Shared convolutional feature extractor.

    Parameters
    ----------
    in_channels : int  number of observation channels (default 5)
    """

    def __init__(self, in_channels: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ActorCriticPolicy(nn.Module):
    """Convolutional actor-critic policy.

    Parameters
    ----------
    grid_h, grid_w : int  spatial grid dimensions
    in_channels : int     number of observation channels
    """

    def __init__(
        self,
        grid_h: int = 32,
        grid_w: int = 32,
        in_channels: int = 5,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.backbone = ConvBackbone(in_channels)

        # Actor: per-cell mean adjustment
        self.actor_mean = nn.Conv2d(64, 1, kernel_size=1)
        # Learnable global log-variance (single scalar)
        self.log_std = nn.Parameter(torch.zeros(1))

        # Critic: spatial average pool → FC → value
        self.critic_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(64 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )

    def forward(
        self, obs: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Forward pass.

        Parameters
        ----------
        obs : shape-(B, C, H, W)

        Returns
        -------
        action_mean : shape-(B, H*W)
        log_std     : shape-(1,) broadcast to (B, H*W)
        value       : shape-(B, 1)
        """
        features = self.backbone(obs)
        mean = self.actor_mean(features).view(obs.shape[0], -1)
        value = self.critic_head(features)
        return mean, self.log_std.expand_as(mean), value
