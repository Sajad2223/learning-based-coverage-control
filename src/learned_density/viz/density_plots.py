"""Density field visualization utilities."""
from __future__ import annotations

from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

from . import style as _  # apply style on import  # noqa: F401


def plot_environment_with_events(
    env: Environment,
    events: list[Event],
    ax: Optional[Axes] = None,
    event_color: str = "tab:red",
    alpha: float = 0.4,
) -> Axes:
    """Plot the environment geometry with an event scatter overlay.

    Parameters
    ----------
    env : Environment
    events : list of Event
    ax : Axes | None
    event_color : str
    alpha : float

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    fs = env.free_space()
    if not fs.is_empty:
        from shapely.geometry import MultiPolygon

        def _draw_poly(poly: Any, ax: Axes) -> None:
            xy = np.array(poly.exterior.coords)
            ax.fill(xy[:, 0], xy[:, 1], fc="lightgray", ec="black", lw=0.5, alpha=0.3)
            for hole in poly.interiors:
                hxy = np.array(hole.coords)
                ax.fill(hxy[:, 0], hxy[:, 1], fc="white", ec="black", lw=0.5)

        if isinstance(fs, MultiPolygon):
            for g in fs.geoms:
                _draw_poly(g, ax)
        else:
            _draw_poly(fs, ax)

    if events:
        xs = [e.x for e in events]
        ys = [e.y for e in events]
        ax.scatter(xs, ys, s=5, c=event_color, alpha=alpha, linewidths=0, zorder=3)

    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    return ax


def plot_density_field(
    env: Environment,
    density_values: NDArray[np.float64],
    ax: Optional[Axes] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "viridis",
    title: str = r"$\hat{\phi}(q)$",
) -> Axes:
    """Render a density field as a scatter heatmap over the environment grid.

    Parameters
    ----------
    env : Environment
    density_values : shape-(N,) values at grid points
    ax : Axes | None
    vmin, vmax : float | None
    cmap : str
    title : str

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    grid = env.grid_points()
    sc = ax.scatter(
        grid[:, 0], grid[:, 1],
        c=density_values,
        cmap=cmap,
        s=4,
        vmin=vmin,
        vmax=vmax,
        linewidths=0,
    )
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    return ax


def plot_density_comparison(
    env: Environment,
    oracle_values: NDArray[np.float64],
    estimates: dict[str, NDArray[np.float64]],
    figsize: Optional[tuple[float, float]] = None,
) -> Figure:
    """Side-by-side multi-panel density comparison.

    Parameters
    ----------
    env : Environment
    oracle_values : shape-(N,) ground-truth density
    estimates : dict mapping estimator name to shape-(N,) density values
    figsize : tuple | None

    Returns
    -------
    Figure
    """
    n_panels = 1 + len(estimates)
    if figsize is None:
        figsize = (3.5 * n_panels, 2.5)
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    vmax = float(max(
        np.max(oracle_values),
        *(np.max(v) for v in estimates.values())
    ))

    plot_density_field(env, oracle_values, ax=axes[0], vmax=vmax, title=r"Oracle $\phi^\star$")
    for i, (name, vals) in enumerate(estimates.items()):
        plot_density_field(env, vals, ax=axes[i + 1], vmax=vmax, title=name)

    fig.tight_layout()
    return fig


def plot_learning_curves(
    metrics_by_estimator: dict[str, dict[str, list[float]]],
    metric_key: str = "log_likelihood",
    ax: Optional[Axes] = None,
    n_events_axis: Optional[list[int]] = None,
) -> Axes:
    """Plot metric vs. number of training events with shaded confidence intervals.

    Parameters
    ----------
    metrics_by_estimator : dict[estimator_name, dict[metric, list_over_seeds]]
    metric_key : str  metric to plot
    ax : Axes | None
    n_events_axis : list of int | None  x-axis tick positions

    Returns
    -------
    ax
    """
    from . import style as sty

    if ax is None:
        _, ax = plt.subplots()

    for name, metrics in metrics_by_estimator.items():
        vals = np.array(metrics.get(metric_key, []))
        if vals.ndim == 1:
            ax.plot(vals, label=name,
                    color=sty.COLORS.get(name, None),
                    linestyle=sty.LINESTYLES.get(name, "-"))
        else:
            mean = vals.mean(axis=0)
            sem = vals.std(axis=0) / np.sqrt(vals.shape[0])
            xs = n_events_axis if n_events_axis else np.arange(len(mean))
            ax.plot(xs, mean, label=name,
                    color=sty.COLORS.get(name, None),
                    linestyle=sty.LINESTYLES.get(name, "-"))
            ax.fill_between(xs, mean - sem, mean + sem, alpha=0.2,
                            color=sty.COLORS.get(name, None))

    ax.set_xlabel("Training events $L$")
    ax.set_ylabel(metric_key.replace("_", r"\_"))
    ax.legend()
    return ax


def plot_field_with_trajectories(
    env: Environment,
    density_values: NDArray[np.float64],
    position_history: list[list[NDArray[np.float64]]],
    ax: Optional[Axes] = None,
    cmap: str = "plasma",
    title: str = r"$\hat{\phi}(q)$ with agent trajectories",
) -> Axes:
    """Density heatmap with agent trajectories and final positions overlaid.

    Parameters
    ----------
    env : Environment
    density_values : shape-(N,) values at grid points
    position_history : list of per-step agent positions  [step][agent] → (2,)
    ax : Axes | None
    cmap : str
    title : str

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    grid = env.grid_points()
    ax.scatter(grid[:, 0], grid[:, 1], c=density_values, cmap=cmap,
               s=4, linewidths=0, alpha=0.85, zorder=1)

    if not position_history:
        return ax

    n_agents = len(position_history[0])
    agent_colors = plt.cm.get_cmap("tab10", n_agents)

    for i in range(n_agents):
        traj = np.array([step[i] for step in position_history])
        ax.plot(traj[:, 0], traj[:, 1], "-",
                color=agent_colors(i), linewidth=1.2, alpha=0.8, zorder=2,
                label=f"Agent {i}")
        ax.plot(*traj[0], "o", ms=6, color=agent_colors(i),
                markeredgecolor="k", markeredgewidth=0.5, zorder=3)
        ax.plot(*traj[-1], "s", ms=7, color=agent_colors(i),
                markeredgecolor="k", markeredgewidth=0.5, zorder=3)

    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.legend(fontsize=6, loc="upper right")
    return ax


def plot_pit_histogram(
    pit_values: NDArray[np.float64],
    ax: Optional[Axes] = None,
    n_bins: int = 20,
    estimator_name: str = "GP",
) -> Axes:
    """Plot a PIT histogram for calibration diagnosis.

    Parameters
    ----------
    pit_values : shape-(N,) PIT values
    ax : Axes | None
    n_bins : int
    estimator_name : str

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    ax.hist(pit_values, bins=n_bins, density=True, color="steelblue", edgecolor="white", lw=0.3)
    ax.axhline(1.0, color="black", linestyle="--", lw=0.8, label="Ideal (uniform)")
    ax.set_xlabel("PIT value")
    ax.set_ylabel("Density")
    ax.set_title(f"{estimator_name} calibration (PIT)")
    ax.legend()
    return ax
