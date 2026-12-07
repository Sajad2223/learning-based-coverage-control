# Learning-Based Coverage Control

A Python research package that learns the event-density field used by a multi-agent coverage controller. It compares sparse Gaussian-process and reinforcement-learning estimators with oracle, uniform and kernel-density baselines.

## Getting started

Python 3.11+ and the dependencies in pyproject.toml. The default environment includes PyTorch, GPyTorch and Stable-Baselines3; solver and development tools are optional extras.

Run from the repository root:

```sh
python -m pip install -e .
python experiments/run_synth_oracle_vs_learned.py --seed 0 --quick
```

## Project structure

`src/learned_density/` contains environments, density estimators, agents and controllers. `configs/`, `scripts/`, `experiments/` and `tests/` support the studies.

## Configuration

Select synthetic environments, estimators and controller settings in `configs/`. Greenhouse studies require separately supplied data; synthetic studies can run independently.
