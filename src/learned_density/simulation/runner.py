"""High-level experiment runner utilities."""
from __future__ import annotations

import logging
import random
from typing import Any, Callable

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Seed all randomness sources for reproducibility.

    Parameters
    ----------
    seed : int
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.debug("Seeded with %d", seed)


def run_over_seeds(
    run_fn: Callable[[int], dict[str, Any]],
    seeds: list[int],
    n_jobs: int = 1,
) -> list[dict[str, Any]]:
    """Run an experiment function over multiple random seeds.

    Parameters
    ----------
    run_fn : Callable[[int], dict]  function taking a seed, returning metrics
    seeds : list of int
    n_jobs : int  number of parallel workers (1 = sequential)

    Returns
    -------
    list of metric dicts
    """
    if n_jobs == 1:
        return [run_fn(s) for s in seeds]

    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(run_fn)(s) for s in seeds)
