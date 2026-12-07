"""Posterior contraction rate fitting.

Fits the power-law model

    ||ϕ̂_L - ϕ⋆||_∞  ≈  C · L^{-β}

to the GP estimator's error trajectory as a function of the number of
training events L.  Returns β with a bootstrap confidence interval.

This is the empirical correlate of the theoretical Bayesian posterior-
consistency rate; a higher β indicates faster contraction.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def fit_contraction_rate(
    n_events: NDArray[np.float64],
    sup_errors: NDArray[np.float64],
    n_bootstrap: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, float]:
    """Fit C·L^{-β} to empirical error-vs-sample-count data.

    Parameters
    ----------
    n_events : shape-(K,) number of training events at each evaluation point
    sup_errors : shape-(K,) sup-norm errors ||ϕ̂ - ϕ⋆||_∞ at each evaluation
    n_bootstrap : int  number of bootstrap replicates for confidence interval
    rng : np.random.Generator | None

    Returns
    -------
    dict with keys: ``C``, ``beta``, ``beta_ci_lower``, ``beta_ci_upper``,
                    ``r_squared``
    """
    if rng is None:
        rng = np.random.default_rng()

    n = np.asarray(n_events, dtype=np.float64)
    e = np.asarray(sup_errors, dtype=np.float64)
    mask = (n > 0) & (e > 0)
    n, e = n[mask], e[mask]

    if len(n) < 3:
        logger.warning("Too few points (%d) to fit contraction rate", len(n))
        return {"C": float("nan"), "beta": float("nan"),
                "beta_ci_lower": float("nan"), "beta_ci_upper": float("nan"),
                "r_squared": float("nan")}

    log_n = np.log(n)
    log_e = np.log(e)

    def model(log_n_arr: NDArray[np.float64], log_c: float, beta: float) -> NDArray[np.float64]:
        return log_c - beta * log_n_arr

    try:
        popt, _ = curve_fit(model, log_n, log_e, p0=[0.0, 0.5])
        log_c_fit, beta_fit = popt
    except RuntimeError:
        logger.warning("curve_fit failed; returning NaN")
        return {"C": float("nan"), "beta": float("nan"),
                "beta_ci_lower": float("nan"), "beta_ci_upper": float("nan"),
                "r_squared": float("nan")}

    # Bootstrap CI
    betas: list[float] = []
    k = len(n)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, k, size=k)
        try:
            p, _ = curve_fit(model, log_n[idx], log_e[idx], p0=[log_c_fit, beta_fit])
            betas.append(float(p[1]))
        except RuntimeError:
            continue

    betas_arr = np.array(betas)
    ci_lo = float(np.percentile(betas_arr, 2.5)) if len(betas_arr) > 0 else float("nan")
    ci_hi = float(np.percentile(betas_arr, 97.5)) if len(betas_arr) > 0 else float("nan")

    # R² in log-log space
    ss_res = float(np.sum((log_e - model(log_n, log_c_fit, beta_fit)) ** 2))
    ss_tot = float(np.sum((log_e - log_e.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        "C": float(np.exp(log_c_fit)),
        "beta": float(beta_fit),
        "beta_ci_lower": ci_lo,
        "beta_ci_upper": ci_hi,
        "r_squared": r2,
    }
