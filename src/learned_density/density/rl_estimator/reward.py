"""Reward computation for the density-estimation RL environment.

Reward at step t:

    r_t = -KL(ϕ_t || ϕ̂_t)  +  λ_cov · ΔH_cov_t  -  λ_smooth · TV(ϕ̂_t)

* The first term is the primary density-quality signal (only available when
  a reference/oracle density ϕ_t exists; otherwise it is replaced by the
  negative log-probability of held-out events).
* The second term rewards reductions in the downstream coverage cost.
* The third term penalises total-variation roughness.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def kl_divergence_grid(
    phi_true: NDArray[np.float64],
    phi_hat: NDArray[np.float64],
    eps: float = 1e-9,
) -> float:
    """Compute KL(ϕ_true || ϕ̂) approximated on a discrete grid.

    Parameters
    ----------
    phi_true : shape-(N,)
    phi_hat  : shape-(N,)
    eps      : clip floor to avoid log(0)

    Returns
    -------
    float  nonneg KL divergence
    """
    p = np.maximum(phi_true, eps)
    q = np.maximum(phi_hat, eps)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def total_variation(phi: NDArray[np.float64], h: int, w: int) -> float:
    """Isotropic total variation of a density field.

    Parameters
    ----------
    phi : shape-(H*W,) flattened density
    h, w : grid dimensions

    Returns
    -------
    float
    """
    img = phi.reshape(h, w)
    dy = np.diff(img, axis=0)
    dx = np.diff(img, axis=1)
    tv = float(np.abs(dy).sum() + np.abs(dx).sum())
    return tv / max(phi.sum(), 1e-9)


def compute_reward(
    phi_hat: NDArray[np.float64],
    phi_ref: NDArray[np.float64] | None,
    delta_cov: float,
    grid_h: int,
    grid_w: int,
    lambda_cov: float = 0.1,
    lambda_smooth: float = 0.01,
) -> float:
    """Compute the step reward.

    Parameters
    ----------
    phi_hat : shape-(H*W,) current density estimate
    phi_ref : shape-(H*W,) | None reference density (oracle for synthetic)
    delta_cov : float  reduction in coverage cost (positive = improvement)
    grid_h, grid_w : int
    lambda_cov : float
    lambda_smooth : float

    Returns
    -------
    float
    """
    kl_term = 0.0
    if phi_ref is not None:
        kl_term = -kl_divergence_grid(phi_ref, phi_hat)

    cov_term = lambda_cov * delta_cov
    tv_term = -lambda_smooth * total_variation(phi_hat, grid_h, grid_w)

    return kl_term + cov_term + tv_term
