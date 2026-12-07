# Density Estimators

This document describes each estimator in `src/learned_density/density/`.

## Interface

All estimators implement `DensityEstimator` (`density/base.py`):

| Method | Signature | Notes |
|--------|-----------|-------|
| `fit` | `(events, env)` | Initial fit; sets up model, embedding, training. |
| `update` | `(new_events)` | Online update with new events (no-op if not supported). |
| `predict` | `(q, t) → mean` | Pointwise density estimate at query locations. |
| `predict_with_uncertainty` | `(q, t) → (mean, std)` | Returns std=0 for non-probabilistic estimators. |
| `field` | `(grid, t) → values` | Dense evaluation over a pre-computed grid. |
| `is_probabilistic` | `() → bool` | True for GP; False for KDE/Oracle/Uniform. |
| `save` / `load` | `(path)` | Checkpoint to/from disk. |

---

## Baseline Estimators

### UniformDensity

Returns a constant rate ϕ(q,t) = 1 everywhere.  
Used as a null baseline in log-likelihood comparisons.

```python
from learned_density.density.uniform import UniformDensity
est = UniformDensity()
est.fit(events, env)
phi = est.field(grid)  # all ones
```

### OracleDensity

Wraps a ground-truth rate function λ*(q,t).  
Used to compute the theoretical upper bound on every metric.

```python
from learned_density.density.oracle import OracleDensity
est = OracleDensity(rate_fn=lambda q, t: np.ones(len(q)))
est.fit(events, env)
```

### KDEDensity

Gaussian kernel density estimator over observed event positions,
bandwidth selected by Scott's rule.

```python
from learned_density.density.kde import KDEDensity
est = KDEDensity()
est.fit(events, env)
```

---

## Sparse Variational GP (`SparseGPDensity`)

**Module**: `density/gp_sparse.py`

### Architecture

```
events → aggregate Poisson counts per grid cell
                        ↓
               log-rate targets  y = log(count + 0.5) / Δt
                        ↓
   Geodesic embedding  ψ(q)_ℓ = d_g(q, z_ℓ),  ℓ = 1…M
                        ↓
   ApproximateGP  [CholeskyVariationalDistribution + VariationalStrategy]
        kernel: ScaleKernel(MaternKernel(ν=5/2))
                        ↓
   ELBO maximisation (Adam, warm-started on online update)
                        ↓
   Predictive: ϕ̂_ucb(q) = exp(μ(q)) + β·σ(q)·exp(μ(q))
```

### Geodesic Embedding

M anchor points are placed via k-means on the environment grid.
Each query location q is embedded as its geodesic distances to all anchors:

```
ψ(q) = [d_g(q, z₁), …, d_g(q, z_M)]  ∈ ℝᴹ
```

This makes the covariance structure respect topology (obstacles, narrow passages).
The full-grid embedding is computed once and cached (`embed_grid()`).

### Kernels

All kernels are `ScaleKernel(InnerKernel)` so both outputscale and
lengthscale are trainable.

| `kernel_name` | Inner kernel | ν |
|---------------|-------------|---|
| `matern52` (default) | `MaternKernel` | 2.5 |
| `matern32` | `MaternKernel` | 1.5 |
| `rbf` | `RBFKernel` | — |

Euclidean ablation (`embedding="euclidean"`) skips the geodesic step and
operates on raw (x, y) coordinates.

### Key Hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `num_inducing` | 100 | Number of anchor/inducing points M |
| `num_epochs` | 200 | ELBO steps per training call |
| `learning_rate` | 0.01 | Adam lr |
| `update_every_n` | 500 | Trigger online retrain after N new events |
| `ucb_beta` | 1.0 | UCB exploration bonus (0 = posterior mean only) |
| `batch_size` | 256 | Mini-batch size for stochastic ELBO |
| `time_bins` | 20 | Temporal bins (reserved for future temporal kernel) |

### Usage

```python
from learned_density.density.gp_sparse import SparseGPDensity
from learned_density.environments.builder import build_simple_rect

env = build_simple_rect("field", 10.0, 10.0, grid_resolution=0.5)
est = SparseGPDensity(num_inducing=50, kernel_name="matern52")
est.fit(events, env)

grid = env.grid_points()
phi_mean = est.field(grid)             # UCB mean
phi_m, phi_s = est.predict_with_uncertainty(grid)  # mean + std
```

### Online Update

```python
est.update(new_events)  # accumulates; retrains every update_every_n events
```

### Saving / Loading

```python
est.save("checkpoints/gp.pt")
est2 = SparseGPDensity()
est2.load("checkpoints/gp.pt")
```

---

## RL Density Estimator (`RLDensityEstimator`)

**Module**: `density/rl_estimator/`

### Architecture

```
Gymnasium env (DensityEstimationEnv)
  ├─ Observation: 5-channel (H × W) grid
  │     ch 0: current density estimate ϕ̂
  │     ch 1: event count map (current bin)
  │     ch 2: agent position map
  │     ch 3: cumulative event count (normalised)
  │     ch 4: time-since-last-event map
  └─ Action: H × W density increment (softplus-normalised)

PPO (Stable-Baselines3)
  + SubprocVecEnv  (n_envs parallel workers)
  + VecNormalize   (running obs/reward normalisation)
  + CheckpointCallback
```

### Reward

```
r_t = -KL(ϕ_t ‖ ϕ̂_t) + λ_cov·ΔH_cov_t - λ_smooth·TV(ϕ̂_t)
```

- `KL` term: forces estimate to match ground-truth density
- `ΔH_cov_t`: improvement in coverage cost (incentivises accuracy where it matters)
- `TV` term: total variation smoothness regularisation

### Training

```python
from learned_density.density.rl_estimator.trainer import RLDensityTrainer

trainer = RLDensityTrainer(env, total_timesteps=500_000, n_envs=4)
trainer.train(events)
estimator = trainer.get_estimator()
```

### Notes

- RL estimator is a **functional stub** — PPO training works but is not tuned.
- For paper results, GP (Phase 3) is the primary learned estimator.
- RL estimator is the ablation baseline in Phase 7 experiments.

---

## Adding a New Estimator

1. Create `src/learned_density/density/my_estimator.py`
2. Subclass `DensityEstimator` and implement all abstract methods
3. Add to `__init__.py` exports
4. Register in `experiments/configs/estimators.yaml`

See `docs/extending.md` for a full worked example.
