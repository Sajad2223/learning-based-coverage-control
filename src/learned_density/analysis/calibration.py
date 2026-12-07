"""GP calibration diagnostics: reliability diagrams and sharpness measures.

The RL estimator does not produce well-defined uncertainty; these diagnostics
apply only to probabilistic estimators (GP).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .density_metrics import pit_values


def reliability_diagram(
    pit: NDArray[np.float64],
    n_bins: int = 10,
) -> dict[str, NDArray[np.float64]]:
    """Compute observed coverage frequencies vs. nominal confidence levels.

    For a well-calibrated forecast the observed frequency in each bin
    should equal the nominal probability.

    Parameters
    ----------
    pit : shape-(N,) PIT values in [0, 1]
    n_bins : int

    Returns
    -------
    dict with keys:
      ``nominal`` : shape-(n_bins,) centre of each probability bin
      ``observed`` : shape-(n_bins,) empirical coverage frequency
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(pit, bins=bins)
    nominal = (bins[:-1] + bins[1:]) / 2.0
    observed = counts / max(len(pit), 1)
    return {"nominal": nominal, "observed": observed}


def sharpness(
    sigma: NDArray[np.float64],
) -> float:
    """Mean predictive standard deviation (sharpness).

    Lower σ̄ indicates sharper (more confident) predictions.

    Parameters
    ----------
    sigma : shape-(N,) predictive standard deviations

    Returns
    -------
    float
    """
    return float(np.mean(sigma))


def dispersion_score(
    pit: NDArray[np.float64],
) -> float:
    """Mean absolute deviation of PIT values from 0.5.

    A perfectly calibrated forecaster has a score of 0.25 (uniform on [0,1]).
    Scores much below 0.25 indicate overconfidence (sharp peaks near 0.5);
    scores much above indicate under-confidence.

    Parameters
    ----------
    pit : shape-(N,)

    Returns
    -------
    float
    """
    return float(np.mean(np.abs(pit - 0.5)))


def calibration_summary(
    obs: NDArray[np.float64],
    mu: NDArray[np.float64],
    sigma: NDArray[np.float64],
    n_bins: int = 10,
) -> dict[str, object]:
    """Full calibration summary for a Gaussian probabilistic forecast.

    Parameters
    ----------
    obs : shape-(N,) observations
    mu : shape-(N,) predictive means
    sigma : shape-(N,) predictive standard deviations
    n_bins : int

    Returns
    -------
    dict containing ``pit``, ``reliability``, ``sharpness``, ``dispersion``
    """
    pit = pit_values(obs, mu, sigma)
    rel = reliability_diagram(pit, n_bins=n_bins)
    return {
        "pit": pit,
        "reliability": rel,
        "sharpness": sharpness(sigma),
        "dispersion": dispersion_score(pit),
    }
