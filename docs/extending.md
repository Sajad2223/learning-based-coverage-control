# Extending the Codebase

## Adding a New Density Estimator

1. Create `src/learned_density/density/my_estimator.py`
2. Subclass `DensityEstimator` and implement all abstract methods:
   - `fit(events, env)`, `update(new_events)`
   - `predict(q, t)`, `predict_with_uncertainty(q, t)`, `field(grid, t)`
   - `save(path)`, `load(path)`
3. If probabilistic, override `is_probabilistic()` to return `True`
4. Add a YAML config to `configs/density/my_estimator.yaml`
5. Register it in experiment scripts alongside the other estimators

```python
# src/learned_density/density/my_estimator.py
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
from numpy.typing import NDArray
from learned_density.density.base import DensityEstimator
from learned_density.data.schemas import Event
from learned_density.environments.base import Environment

class MyEstimator(DensityEstimator):
    def fit(self, events: list[Event], env: Environment) -> None: ...
    def update(self, new_events: list[Event]) -> None: ...
    def predict(self, q: NDArray, t: Optional[float] = None) -> NDArray: ...
    def predict_with_uncertainty(self, q, t=None): ...
    def field(self, grid: NDArray, t: Optional[float] = None) -> NDArray:
        return self.predict(grid, t)
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
```

## Adding a New Environment Primitive

1. Subclass `Primitive` in `environments/primitives.py`
2. Implement `to_shapely()`, `to_dict()`, `sample()`, and `dimension`
3. Register in `environments/builder._parse_primitive()`

## Adding a New Kernel

1. Subclass `gpytorch.kernels.Kernel` in `density/gp_kernels.py`
2. Set `has_lengthscale = True`
3. Implement `forward(x1, x2)` using the geodesic feature vectors
4. Register in `get_kernel(kernel_name, embedding)`
5. Add to `configs/experiments/ablation_kernel.yaml`

## Adding a New Experiment

1. Create `experiments/run_my_experiment.py` following the pattern:
   - Load YAML config
   - Run over seeds with `seed_everything(seed)`
   - Save metrics JSON to `results/logs/`
   - Generate figures with `save_figure()` to `results/figures/`
   - Emit LaTeX table to `results/tables/`
2. Add to the `EXPERIMENTS` list in `experiments/run_all.py`

## Adding a New Controller

1. Subclass `CoverageController` in `controller/my_controller.py`
2. Implement `step(agents, t)` returning a target per agent
3. The base class provides `coverage_cost(agents, t)` for free

## Running a Single Seed Quickly

```bash
python experiments/run_synth_oracle_vs_learned.py --seed 0 --quick
```

## Testing a New Component

```bash
# Run a specific test file
pytest tests/test_my_component.py -v

# Run with coverage
pytest tests/ --cov=learned_density --cov-report=term-missing
```
