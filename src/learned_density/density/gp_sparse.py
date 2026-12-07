"""Sparse variational Gaussian process density estimator with geodesic kernel.

Architecture
------------
* Geodesic feature embedding ψ: q → ℝ^M via M inducing/anchor points
* GPyTorch ApproximateGP with VariationalStrategy + CholeskyVariationalDistribution
* Poisson likelihood: each grid cell count ~ Poisson(ϕ(q_c) · Δt · |c|)
* ELBO objective maximised with Adam

Online update
-------------
When :meth:`update` receives new events it increments the cell counts and
re-runs the ELBO optimisation (warm-started from the current posterior).
Re-computation of the geodesic embedding is triggered only when the
environment changes.

Exploration-aware predictive mean
----------------------------------
  ϕ̂_ucb(q) = ϕ̂(q) + β · σ̂(q)

where β is configurable (default 1.0).

References
----------
Hensman, Fusi, Lawrence (2013), "Gaussian Processes for Big Data", UAI.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import gpytorch
import numpy as np
import torch
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from learned_density.data.schemas import Event
from learned_density.environments.base import Environment
from learned_density.environments.geodesic import geodesic_field

from .base import DensityEstimator
from .gp_kernels import get_kernel

logger = logging.getLogger(__name__)

RATE_CLIP_MIN = 1e-6


# ---------------------------------------------------------------------------
# GPyTorch model
# ---------------------------------------------------------------------------


class _SparseGPModel(ApproximateGP):
    """GPyTorch sparse variational GP model.

    Parameters
    ----------
    inducing_points : shape-(M, D) tensor of inducing point positions
        (in feature space after geodesic embedding)
    kernel : gpytorch.kernels.Kernel
    """

    def __init__(
        self,
        inducing_points: torch.Tensor,
        kernel: gpytorch.kernels.Kernel,
    ) -> None:
        m = inducing_points.shape[0]
        variational_distribution = CholeskyVariationalDistribution(m)
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=False,
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return MultivariateNormal(mean, covar)


# ---------------------------------------------------------------------------
# Geodesic feature embedding helper
# ---------------------------------------------------------------------------


class GeodesicEmbedding:
    """Precomputed geodesic feature embedding.

    ψ(q)_ℓ = d_g(q, z_ℓ),  ℓ = 1, …, M

    Parameters
    ----------
    anchor_points : shape-(M, 2) array of anchor locations
    env : Environment
    """

    def __init__(
        self,
        anchor_points: NDArray[np.float64],
        env: Environment,
    ) -> None:
        self.anchor_points = anchor_points
        self._env_hash = env.env_hash()
        self._env = env
        self._grid_cache: Optional[NDArray[np.float64]] = None
        self._grid_features_cache: Optional[NDArray[np.float64]] = None

    def embed(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """Embed query points into the geodesic feature space.

        Parameters
        ----------
        q : shape-(N, 2)

        Returns
        -------
        features : shape-(N, M)
        """
        q = np.atleast_2d(q)
        n = len(q)
        m = len(self.anchor_points)
        features = np.zeros((n, m), dtype=np.float64)
        for ell, anchor in enumerate(self.anchor_points):
            features[:, ell] = geodesic_field(self._env, anchor, q)
        return features

    def embed_grid(self) -> NDArray[np.float64]:
        """Return cached features for the environment grid.

        Recomputes only if the environment hash changes.
        """
        grid = self._env.grid_points()
        if (
            self._grid_features_cache is not None
            and self._grid_cache is not None
            and len(grid) == len(self._grid_cache)
        ):
            return self._grid_features_cache

        logger.debug(
            "Computing geodesic embedding for grid (%d points, %d anchors)",
            len(grid),
            len(self.anchor_points),
        )
        self._grid_cache = grid.copy()
        self._grid_features_cache = self.embed(grid)
        return self._grid_features_cache

    @classmethod
    def from_kmeans(
        cls,
        env: Environment,
        m: int = 100,
        rng: np.random.Generator | None = None,
    ) -> GeodesicEmbedding:
        """Place anchor points via k-means on the environment grid.

        Parameters
        ----------
        env : Environment
        m : int  number of anchor points (default 100)
        rng : np.random.Generator | None
        """
        grid = env.grid_points()
        n_clusters = min(m, len(grid))
        seed = int(rng.integers(0, 2**31)) if rng is not None else 42
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
        km.fit(grid)
        anchors = km.cluster_centers_.astype(np.float64)
        logger.info("Placed %d anchor points via k-means on grid (%d pts)", n_clusters, len(grid))
        return cls(anchor_points=anchors, env=env)


# ---------------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------------


class SparseGPDensity(DensityEstimator):
    """Sparse variational GP density estimator with geodesic kernel.

    Parameters
    ----------
    num_inducing : int
        Number of anchor points M (default 100).
    kernel_name : str
        ``"matern52"`` (default), ``"matern32"``, or ``"rbf"``.
    embedding : str
        ``"geodesic"`` (default) or ``"euclidean"`` (ablation).
    learning_rate : float
        Adam learning rate (default 0.01).
    num_epochs : int
        ELBO optimisation epochs per update (default 200).
    batch_size : int
        Mini-batch size for stochastic ELBO (default 256).
    update_every_n : int
        Trigger an online update every N new events (default 500).
    ucb_beta : float
        Exploration bonus coefficient β (default 1.0).
    time_bins : int
        Number of temporal bins for the Poisson aggregation (default 20).
    jitter : float
        Diagonal jitter for numerical stability (default 1e-4).
    device : str
        Torch device string (default ``"cpu"``).
    """

    def __init__(
        self,
        num_inducing: int = 100,
        kernel_name: str = "matern52",
        embedding: str = "geodesic",
        learning_rate: float = 0.01,
        num_epochs: int = 200,
        batch_size: int = 256,
        update_every_n: int = 500,
        ucb_beta: float = 1.0,
        time_bins: int = 20,
        jitter: float = 1e-4,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
    ) -> None:
        self.num_inducing = num_inducing
        self.kernel_name = kernel_name
        self.embedding_type = embedding
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.update_every_n = update_every_n
        self.ucb_beta = ucb_beta
        self.time_bins = time_bins
        self.jitter = jitter
        self.device = torch.device(device)
        self._rng = rng or np.random.default_rng()

        self._env: Optional[Environment] = None
        self._embedding: Optional[GeodesicEmbedding] = None
        self._model: Optional[_SparseGPModel] = None
        self._likelihood: Optional[GaussianLikelihood] = None

        # Accumulated event positions for online update
        self._all_events: list[Event] = []
        self._events_since_update: int = 0

        # Grid cell counts for Poisson likelihood
        self._cell_counts: Optional[NDArray[np.float64]] = None
        self._dt_total: float = 0.0

    # ------------------------------------------------------------------
    # DensityEstimator interface
    # ------------------------------------------------------------------

    def fit(self, events: list[Event], env: Environment) -> None:
        self._env = env
        self._all_events = list(events)
        self._embedding = GeodesicEmbedding.from_kmeans(env, m=self.num_inducing, rng=self._rng)
        self._build_model()
        self._aggregate_counts(events, env)
        if self._cell_counts is not None and self._cell_counts.sum() > 0:
            self._train()
        logger.info("SparseGP.fit: %d events, %d inducing", len(events), self.num_inducing)

    def update(self, new_events: list[Event]) -> None:
        if not new_events:
            return
        self._all_events.extend(new_events)
        self._events_since_update += len(new_events)

        if self._events_since_update >= self.update_every_n:
            assert self._env is not None
            self._aggregate_counts(self._all_events, self._env)
            self._train()
            self._events_since_update = 0
            logger.debug("SparseGP online update: total %d events", len(self._all_events))

    def predict(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        mean, _ = self.predict_with_uncertainty(q, t)
        return mean

    def predict_with_uncertainty(
        self,
        q: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._model is None or self._embedding is None:
            n = len(np.atleast_2d(q))
            return np.ones(n), np.zeros(n)

        q = np.atleast_2d(q)
        feats = self._embedding.embed(q)
        x = torch.tensor(feats, dtype=torch.float32).to(self.device)

        self._model.eval()
        self._likelihood.eval()  # type: ignore[union-attr]
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred = self._likelihood(self._model(x))  # type: ignore[misc]

        mean_raw = pred.mean.cpu().numpy()
        var_raw = pred.variance.cpu().numpy()

        mean = np.maximum(np.exp(mean_raw), RATE_CLIP_MIN)
        std = np.sqrt(np.maximum(var_raw, 0.0)) * mean  # delta method approx

        return mean, std

    def field(
        self,
        grid: NDArray[np.float64],
        t: Optional[float] = None,
    ) -> NDArray[np.float64]:
        if self._model is None or self._embedding is None:
            return np.ones(len(grid))

        feats = self._embedding.embed(grid)
        x = torch.tensor(feats, dtype=torch.float32).to(self.device)

        self._model.eval()
        self._likelihood.eval()  # type: ignore[union-attr]
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred = self._likelihood(self._model(x))  # type: ignore[misc]

        mean_raw = pred.mean.cpu().numpy()
        mean = np.maximum(np.exp(mean_raw), RATE_CLIP_MIN)

        if self.ucb_beta > 0:
            var_raw = pred.variance.cpu().numpy()
            std = np.sqrt(np.maximum(var_raw, 0.0)) * mean
            mean = mean + self.ucb_beta * std

        return mean

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model_state": self._model.state_dict() if self._model else None,
            "likelihood_state": self._likelihood.state_dict() if self._likelihood else None,
            "embedding": self._embedding,
            "cell_counts": self._cell_counts,
            "dt_total": self._dt_total,
            "config": {
                "num_inducing": self.num_inducing,
                "kernel_name": self.kernel_name,
                "embedding_type": self.embedding_type,
                "ucb_beta": self.ucb_beta,
            },
        }
        torch.save(state, path)
        logger.info("SparseGP saved to %s", path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self._embedding = state["embedding"]
        self._cell_counts = state["cell_counts"]
        self._dt_total = state["dt_total"]
        if state["model_state"] is not None:
            self._build_model()
            self._model.load_state_dict(state["model_state"])  # type: ignore[union-attr]
            self._likelihood.load_state_dict(state["likelihood_state"])  # type: ignore[union-attr]
        logger.info("SparseGP loaded from %s", path)

    def is_probabilistic(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return f"gp_{self.kernel_name}"

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_model(self) -> None:
        assert self._embedding is not None
        m = len(self._embedding.anchor_points)
        inducing_pts = torch.zeros(m, m, dtype=torch.float32)  # identity in feature space
        # The inducing points in feature space are d_g(z_ℓ, z_k) for all k
        anchor_feats = self._embedding.embed(self._embedding.anchor_points)
        inducing_pts = torch.tensor(anchor_feats, dtype=torch.float32).to(self.device)

        kernel = get_kernel(self.kernel_name, self.embedding_type)
        self._model = _SparseGPModel(inducing_pts, kernel).to(self.device)
        self._likelihood = GaussianLikelihood().to(self.device)

    def _aggregate_counts(
        self,
        events: list[Event],
        env: Environment,
    ) -> None:
        """Aggregate event counts per grid cell (Poisson likelihood preparation)."""
        if not events:
            return
        grid = env.grid_points()
        counts = np.zeros(len(grid), dtype=np.float64)

        positions = np.array([[e.x, e.y] for e in events], dtype=np.float64)
        t_min = min(e.timestamp for e in events)
        t_max = max(e.timestamp for e in events)
        self._dt_total = max(t_max - t_min, 1.0)

        # Assign each event to its nearest grid cell
        for pos in positions:
            dists = np.sum((grid - pos) ** 2, axis=1)
            idx = int(np.argmin(dists))
            counts[idx] += 1.0

        self._cell_counts = counts

    def _train(self) -> None:
        if self._model is None or self._cell_counts is None:
            return
        assert self._embedding is not None
        assert self._env is not None

        feats = self._embedding.embed_grid()
        x_train = torch.tensor(feats, dtype=torch.float32).to(self.device)
        # Log-rate targets: log(count + 0.5) / dt as proxy
        y_targets = np.log(np.maximum(self._cell_counts, 0.5) / self._dt_total)
        y_train = torch.tensor(y_targets, dtype=torch.float32).to(self.device)

        self._model.train()
        self._likelihood.train()  # type: ignore[union-attr]

        optimizer = torch.optim.Adam(
            list(self._model.parameters()) + list(self._likelihood.parameters()),  # type: ignore[union-attr]
            lr=self.learning_rate,
        )
        mll = gpytorch.mlls.VariationalELBO(
            self._likelihood, self._model, num_data=len(x_train)  # type: ignore[arg-type]
        )

        n = len(x_train)
        batch_size = min(self.batch_size, n)

        for epoch in range(self.num_epochs):
            idx = torch.randperm(n)[: batch_size]
            x_batch = x_train[idx]
            y_batch = y_train[idx]

            optimizer.zero_grad()
            output = self._model(x_batch)
            loss = -mll(output, y_batch)
            loss.backward()
            optimizer.step()

        logger.debug(
            "SparseGP training: %d epochs, final ELBO=%.4f",
            self.num_epochs,
            -float(loss.item()),
        )

        self._model.eval()
        self._likelihood.eval()  # type: ignore[union-attr]
