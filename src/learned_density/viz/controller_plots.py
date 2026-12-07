"""Coverage controller result visualizations."""
from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray

from . import style as _  # noqa: F401
from . import style as sty


def plot_coverage_cost(
    history_by_estimator: dict[str, list[list[float]]],
    ax: Optional[Axes] = None,
    dt: float = 0.1,
) -> Axes:
    """Plot coverage cost vs time for multiple estimators with shaded CIs.

    Parameters
    ----------
    history_by_estimator : dict[name, list_of_cost_histories_over_seeds]
    ax : Axes | None
    dt : float  time step

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    for name, histories in history_by_estimator.items():
        mat = np.array(histories)  # (n_seeds, n_steps)
        mean = mat.mean(axis=0)
        sem = mat.std(axis=0) / np.sqrt(mat.shape[0])
        ts = np.arange(len(mean)) * dt
        ax.plot(
            ts, mean, label=name,
            color=sty.COLORS.get(name, None),
            linestyle=sty.LINESTYLES.get(name, "-"),
        )
        ax.fill_between(ts, mean - sem, mean + sem, alpha=0.15,
                        color=sty.COLORS.get(name, None))

    ax.set_xlabel(r"Time $t$ (s)")
    ax.set_ylabel(r"Coverage cost $\mathcal{H}$")
    ax.legend()
    return ax


def plot_posterior_contraction_fit(
    n_events: NDArray[np.float64],
    sup_errors: NDArray[np.float64],
    fit: dict[str, float],
    ax: Optional[Axes] = None,
) -> Axes:
    """Log-log plot of contraction rate with fitted power-law line.

    Parameters
    ----------
    n_events : shape-(K,)
    sup_errors : shape-(K,)
    fit : dict from :func:`~analysis.consistency.fit_contraction_rate`
    ax : Axes | None

    Returns
    -------
    ax
    """
    if ax is None:
        _, ax = plt.subplots()

    ax.loglog(n_events, sup_errors, "o", ms=3, label="Observed", color="steelblue")

    if not np.isnan(fit.get("beta", float("nan"))):
        C = fit["C"]
        beta = fit["beta"]
        n_fit = np.logspace(np.log10(n_events.min()), np.log10(n_events.max()), 100)
        ax.loglog(n_fit, C * n_fit ** (-beta), "--",
                  label=rf"$\hat{{C}} L^{{-{beta:.2f}}}$", color="firebrick")

    ax.set_xlabel(r"Training events $L$")
    ax.set_ylabel(r"$\|\hat{\phi}_L - \phi^\star\|_\infty$")
    ax.legend()
    return ax
