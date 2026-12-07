"""Greenhouse-specific visualization utilities."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from numpy.typing import NDArray

from . import style as _  # noqa: F401


def plot_greenhouse_3d(
    tier_bounds: list[tuple[float, float, float, float, float]],
    agent_positions: NDArray[np.float64],
    density_grids: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    ax: Optional[Axes3D] = None,
) -> Axes3D:
    """3D visualization of a tiered greenhouse with density heatmap.

    Parameters
    ----------
    tier_bounds : list of (x_min, x_max, y_min, y_max, z) per tier
    agent_positions : shape-(n_agents, 3) positions
    density_grids : list of (grid_xy, density_values) per tier
    ax : Axes3D | None

    Returns
    -------
    Axes3D
    """
    if ax is None:
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111, projection="3d")  # type: ignore[assignment]

    for bounds, (grid_xy, density) in zip(tier_bounds, density_grids):
        x_min, x_max, y_min, y_max, z = bounds
        norm_d = density / max(density.max(), 1e-9)
        cmap = plt.get_cmap("viridis")
        colors = cmap(norm_d)
        ax.scatter(grid_xy[:, 0], grid_xy[:, 1], z,  # type: ignore[union-attr]
                   c=colors, s=2, alpha=0.4)

    if len(agent_positions) > 0:
        ax.scatter(  # type: ignore[union-attr]
            agent_positions[:, 0],
            agent_positions[:, 1],
            agent_positions[:, 2] if agent_positions.shape[1] > 2
            else np.zeros(len(agent_positions)),
            c="red", s=30, marker="^", zorder=5, label="Agents",
        )

    ax.set_xlabel(r"$x$ (m)")  # type: ignore[union-attr]
    ax.set_ylabel(r"$y$ (m)")  # type: ignore[union-attr]
    ax.set_zlabel(r"$z$ (m)")  # type: ignore[union-attr]
    ax.legend()  # type: ignore[union-attr]
    return ax  # type: ignore[return-value]


def save_figure(
    fig: plt.Figure,
    output_dir: str,
    name: str,
) -> None:
    """Save a figure in PDF, EPS, and PNG at 300 DPI.

    Parameters
    ----------
    fig : matplotlib Figure
    output_dir : str
    name : str  filename without extension
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    for ext in ["pdf", "eps", "png"]:
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
