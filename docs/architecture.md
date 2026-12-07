# Architecture

## Module Map

```
src/learned_density/
├── environments/        Domain geometry and navigation
│   ├── base.py          Environment dataclass (grid, free-space, hash)
│   ├── primitives.py    Seven primitive types
│   ├── builder.py       EnvironmentBuilder + build_from_config
│   ├── greenhouse.py    Greenhouse2D, Greenhouse3DTiered, from_layout
│   ├── visibility_graph.py  O(n²) visibility graph + LRU cache
│   └── geodesic.py      shortest_path, geodesic_distance, geodesic_field
│
├── data/                Event data layer
│   ├── schemas.py       Event, EventBatch, ExperimentMetadata (pydantic)
│   ├── synthetic_poisson.py  Inhomogeneous Poisson (thinning method)
│   ├── greenhouse_loader.py  GreenhouseDataset with strict validation
│   ├── event_extractor.py    Z-score / quantile / change-point extraction
│   └── splits.py        Sequential, rolling-origin, LOO splits
│
├── density/             Density estimators
│   ├── base.py          DensityEstimator ABC
│   ├── oracle.py        Ground-truth rate (synthetic only)
│   ├── uniform.py       ϕ ≡ 1 baseline
│   ├── kde.py           Gaussian KDE over Euclidean coordinates
│   ├── gp_kernels.py    Matérn-5/2, Matérn-3/2, RBF, Euclidean kernels
│   ├── gp_sparse.py     SparseGPDensity + GeodesicEmbedding
│   └── rl_estimator/
│       ├── env.py       DensityEstimationEnv (gymnasium)
│       ├── policy.py    ConvBackbone + ActorCriticPolicy
│       ├── reward.py    KL + coverage + TV reward
│       └── trainer.py   RLDensityTrainer (SB3 PPO) + RLDensityEstimator
│
├── controller/          Coverage controllers
│   ├── base.py          CoverageController ABC + coverage_cost()
│   ├── voronoi.py       GeodesicVoronoi (speed-scaled partition)
│   ├── greedy.py        GreedyCoverageController (locational optimisation)
│   └── mpc.py           MPCCoverageController (CasADi, falls back to greedy)
│
├── agents/              Heterogeneous agent model
│   ├── agent.py         Agent + AgentConfig + default_fleet
│   ├── dynamics.py      FirstOrderDynamics (step, step_toward, step_along_path)
│   └── battery.py       BatteryModel ABC + LinearBattery
│
├── simulation/
│   ├── simulator.py     Simulator (couples env/agents/controller/density)
│   └── runner.py        seed_everything, run_over_seeds
│
├── analysis/
│   ├── density_metrics.py   LL, RMSE, KL, coverage gap, CRPS, PIT
│   ├── consistency.py       Power-law contraction rate fit + bootstrap CI
│   ├── calibration.py       Reliability diagram, sharpness, dispersion
│   └── controller_metrics.py H_∞, time-to-5%, mode switches, max jump
│
└── viz/
    ├── style.py              IEEE rcParams (LaTeX + fallback)
    ├── density_plots.py      Environment, field, comparison, learning curves
    ├── controller_plots.py   Coverage cost, contraction fit
    └── greenhouse_plots.py   3D tier plot, save_figure (PDF/EPS/PNG)
```

## Data Flow

```
Raw greenhouse files  ──►  GreenhouseDataset  ──►  list[Event]
                                                         │
Synthetic Poisson gen ──────────────────────────────────►│
                                                         ▼
                                               DensityEstimator.fit()
                                                         │
                                              ┌──────────▼──────────┐
                                              │  SparseGPDensity    │
                                              │  RLDensityEstimator │
                                              │  KDEDensity         │
                                              │  OracleDensity      │
                                              └──────────┬──────────┘
                                                         │ .field(grid, t)
                                                         ▼
                                          GreedyCoverageController
                                                         │ .step(agents)
                                                         ▼
                                                    Simulator.run()
                                                         │
                                                         ▼
                                                  SimulationResult
                                                         │
                                              analysis/ + viz/ modules
                                                         │
                                                results/figures/*.pdf
                                                results/tables/*.tex
```

## Key Design Decisions

**Environment hashing** — `env.env_hash()` is a SHA-256 of the primitive list
and grid resolution.  All geodesic caches key on this hash, so recomputation
occurs only when the geometry changes, not when agent positions change.

**Geodesic embedding** — `GeodesicEmbedding.embed_grid()` caches the
O(M · |grid|) embedding matrix after first construction.  This is the most
expensive operation in the GP pipeline.

**DensityEstimator as protocol** — `CoverageController` uses only the
`DensityEstimator` interface.  Swapping oracle → KDE → GP → RL requires
zero controller changes.

**RL reward** — The KL term requires a reference density.  For synthetic
experiments the oracle provides it.  For greenhouse data the KL term is
dropped (only coverage + TV remain), which is documented in
`docs/density_estimators.md`.
