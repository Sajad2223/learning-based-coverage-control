"""Publication-quality matplotlib style sheet.

Imports of this module automatically apply the IEEE-journal style.
Falls back gracefully when LaTeX is unavailable (e.g., in CI).
"""
from __future__ import annotations

import logging
import subprocess

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

_IEEE_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.usetex": True,
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.figsize": (3.5, 2.5),
    "lines.linewidth": 1.0,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
}

_FALLBACK_PARAMS = {
    k: v for k, v in _IEEE_PARAMS.items() if k not in {"font.family", "font.serif", "text.usetex"}
}
_FALLBACK_PARAMS["text.usetex"] = False


def _latex_available() -> bool:
    try:
        result = subprocess.run(
            ["latex", "--version"], capture_output=True, timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def apply_style(force_no_latex: bool = False) -> None:
    """Apply the IEEE publication style sheet.

    Parameters
    ----------
    force_no_latex : bool  skip LaTeX even if available
    """
    if not force_no_latex and _latex_available():
        try:
            plt.rcParams.update(_IEEE_PARAMS)
            logger.debug("Applied LaTeX-enabled IEEE style")
        except Exception:
            plt.rcParams.update(_FALLBACK_PARAMS)
            logger.debug("LaTeX style failed; using fallback")
    else:
        plt.rcParams.update(_FALLBACK_PARAMS)
        logger.debug("Applied fallback (no-LaTeX) IEEE style")


# Apply automatically on import
apply_style()

# Color palette consistent with IEEE colour guidelines
COLORS = {
    "oracle": "#2c7bb6",
    "uniform": "#d7191c",
    "kde": "#fdae61",
    "gp_matern52": "#1a9641",
    "gp_matern32": "#a6d96a",
    "gp_rbf": "#ffffbf",
    "rl_estimator": "#762a83",
}

LINESTYLES = {
    "oracle": "-",
    "uniform": "--",
    "kde": "-.",
    "gp_matern52": "-",
    "gp_matern32": "--",
    "rl_estimator": ":",
}
