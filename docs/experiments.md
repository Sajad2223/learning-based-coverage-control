# Experiments

This document describes the experiment scripts in `experiments/` and how to run them.

## Quick Start

```bash
# Run all experiments (quick mode: 5 seeds, small grid)
make experiments-quick

# Run full paper experiments (≥20 seeds, full grid) — takes hours
make experiments-full

# Run a single experiment
python experiments/run_synth_gp_vs_rl.py --seed 0 --quick
```

---

## Experiment Scripts

### `run_synth_oracle_vs_learned.py`

Compares oracle, uniform, KDE, and GP estimators on synthetic Poisson data.

**What it measures**:
- Held-out log-likelihood vs. number of events (L)
- Grid RMSE vs. L
- KL divergence vs. L
- Posterior contraction rate β̂ (fitted to ‖ϕ̂_L − ϕ*‖_∞ ≈ C·L^{-β})

**Output**:
- `results/synth_oracle_vs_learned/figures/` — convergence curves (PDF + PNG)
- `results/synth_oracle_vs_learned/tables/` — LaTeX table for paper
- `results/synth_oracle_vs_learned/metrics.csv` — raw numbers

**Key flags**:
```
--seed INT        RNG seed (default 42)
--quick           5 seeds, L ∈ {50,100,250}
--n-agents INT    Number of agents (default 3)
--rate-family STR static|drifting|regime (default static)
```

---

### `run_synth_gp_vs_rl.py`

Ablation: GP (Matérn-5/2 geodesic) vs RL density estimator, synthetic env.

**What it measures**:
- Coverage cost H(t) vs. simulation time (averaged over seeds)
- Final coverage gap relative to oracle
- Training wall-clock time

**Output**:
- `results/synth_gp_vs_rl/figures/coverage_cost_curve.pdf`
- `results/synth_gp_vs_rl/tables/ablation_table.tex`

---

### `run_kernel_ablation.py`

Compares kernel choices on log-likelihood and RMSE:
- `matern52_geodesic` (primary)
- `matern32_geodesic`
- `rbf_geodesic`
- `rbf_euclidean` (non-geodesic baseline)

**Output**: `results/kernel_ablation/`

---

### `run_greenhouse_validation.py`

Full validation on real greenhouse data.

**Prerequisites**:
1. Place `greenhouse_layout.yaml` in `data/raw/<exp_id>/`
2. Place `events/<exp_id>/events.csv` under `data/raw/`
3. Run `prepare-greenhouse-data --data-dir data/raw/`

**What it measures**:
- Sequential held-out LL on real event streams
- Coverage cost improvement vs. uniform density baseline
- Calibration (PIT histogram, CRPS)

**Output**: `results/greenhouse_validation/`

---

### `run_all.py`

Orchestrator that runs all experiments in sequence.

```bash
python experiments/run_all.py --quick          # CI-suitable subset
python experiments/run_all.py --full           # paper results
python experiments/run_all.py --skip-greenhouse  # skip real data
```

---

## Reproducibility

All experiments call `seed_everything(seed)` from `learned_density.utils.reproducibility`:

```python
from learned_density.utils.reproducibility import seed_everything
seed_everything(42)
```

This sets NumPy, Python `random`, and PyTorch seeds.

The `configs/` directory holds YAML files that pin all hyperparameters used
in the paper. To reproduce paper table numbers exactly:

```bash
make experiments-full CONFIG=configs/paper_final.yaml
```

---

## Adding a New Experiment

1. Create `experiments/run_my_experiment.py`
2. Use `seed_everything`, `build_from_config`, and the standard estimator interface
3. Write results to `results/my_experiment/` via `pathlib.Path`
4. Add a `make` target and register in `run_all.py`
5. Add a row to `RESULTS.md`

---

## Results Directory Layout

```
results/
├── synth_oracle_vs_learned/
│   ├── figures/
│   │   ├── convergence_ll.pdf
│   │   └── convergence_rmse.pdf
│   ├── tables/
│   │   └── convergence_table.tex
│   └── metrics.csv
├── synth_gp_vs_rl/
├── kernel_ablation/
└── greenhouse_validation/
```

All figures are produced at 300 DPI, saved as PDF + EPS + PNG.
LaTeX tables use `\toprule / \midrule / \bottomrule` (booktabs).
