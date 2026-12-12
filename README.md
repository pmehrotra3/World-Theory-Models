# World Theory Models

**CS 839 (Fall 2026) Final Project**<br>
Pranav Mehrotra and Aniket Patel<br>
University of Wisconsin–Madison

## Overview

A **World Theory Model (WTM)** models pixel-based environments using an explicit, editable set of action-conditioned rules, with one rule per action component. When the environment undergoes a dynamics shift (such as a disabled, weakened, or swapped actuator), the WTM repairs only the affected rules rather than retraining the entire dynamics network from scratch.

This repository benchmarks WTMs against **World Models** and five additional dynamics baselines (**DreamerV3-style**, **TD-MPC2-style**, **RIM**, official **DreamerV3 RSSM**, and official **TD-MPC2 dynamics**). All models share the same Variational Autoencoder (VAE), training data, and evaluation protocol: open-loop 10-step prediction error after observing *n* transitions from the modified environment.

| Artifact | Location |
| :--- | :--- |
| Technical Report | [`report/main.pdf`](report/main.pdf) |
| Experimental Results | [`results/results.csv`](results/results.csv) |
| AI Usage Documentation | [`AI_USAGE.md`](AI_USAGE.md) |
| Source Code | `algorithms/`, `envs/`, `scripts/`, `configs/`, `tests/` |

---

## Installation

Python 3.10 or newer is required.

```bash
git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
cd World-Theory-Models
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Required on headless Linux systems
export MUJOCO_GL=egl
```

## Running Experiments

A single command executes the complete experimental pipeline, including data collection, VAE and dynamics training for all seven models, environment modification, adaptation, evaluation, and plotting. It runs all six tasks, or a single task when `--task` is given:

```bash
bash scripts/run.sh --name <name> [--task <task>]
```

### Configuration Options

Environment variables (`QUICK`, `DEVICE`, `PARALLEL`, and `ALGORITHMS`) should be specified before the command.

| Option | Description | Default |
| :--- | :--- | :--- |
| `--name <name>` | Run identifier; all outputs are written to `runs/<name>/` | Required |
| `--task <task>` | Target environment: `cheetah_run`, `walker_walk`, `hopper_stand`, `finger_spin`, `reacher_easy`, or `carracing` | All six tasks, one after the other |
| `QUICK=1` | Reduced-scale verification run (~30 minutes on 8 CPU cores) to confirm end-to-end execution; metrics are not representative of full-scale results | Full scale |
| `DEVICE` | Compute backend: `auto`, `gpu`, or `cpu` (`auto` selects a GPU if available) | `auto` |
| `PARALLEL` | Number of adaptation and evaluation jobs executed concurrently. There is no fixed limit; the jobs share the machine's CPU cores, so the largest useful value is the number of cores (e.g., `PARALLEL=8` on an 8-core machine) | `1` |
| `ALGORITHMS` | Space-separated list of models to evaluate (e.g., `"world_models world_theory_model"`) | All seven |

### Usage Examples

```bash
# Lightweight end-to-end verification (CPU only)
QUICK=1 bash scripts/run.sh --name quick --task cheetah_run

# Full experimental run for a single task
bash scripts/run.sh --name run1 --task cheetah_run

# Full experimental run on GPU with 8 parallel workers
DEVICE=gpu PARALLEL=8 bash scripts/run.sh --name run1 --task cheetah_run

# Full experimental run across all six tasks
bash scripts/run.sh --name run1
```

### Outputs and Logging

- **Metrics:** `runs/<name>/results.csv` (follows the schema of `results/results.csv`).
- **Figures:** `runs/<name>/figures/curves.pdf` and `curves.png` (open-loop 10-step prediction error as a function of *n*; the figure of the reported results is shown under [Results](#results)).
- **Logs:** `runs/<name>/<task>/logs/` (execution terminates upon the first error and reports the corresponding log file).

> **Note:** Full-scale experiments train all models from scratch and require multiple GPU hours per task. Use `QUICK=1` to validate the environment before launching full runs.

## Experimental Pipeline

| Stage | Script(s) | Description |
| :--- | :--- | :--- |
| 1 | `scripts/01_collect.py` | Collects random-policy episodes in the unchanged and modified environments |
| 2 | `scripts/02_train_vae.py` | Trains the shared VAE mapping 64×64 RGB frames to 32-dimensional latent vectors |
| 3 | `scripts/03_encode.py` | Encodes all collected frames into 32-dimensional latent representations |
| 4 | `scripts/04_train_memory.py` | Trains the dynamics modules for all seven models on the unchanged environment |
| 5 | `scripts/07_adapt.py` | Adapts each model across *n* = 0, 1, 5, …, 10,000 post-change transitions (3 seeds) |
| 6 | `scripts/08_evaluate_prediction.py` | Evaluates each adapted model on 20 fixed held-out episodes per modified environment |
| 7 | `scripts/09_collect_results.py`, `scripts/11_plot_results.py` | Aggregates evaluation metrics into `results.csv` and generates the `curves` figure |

**Auxiliary scripts:** `scripts/05_train_controller.py` and `scripts/06_evaluate_controller.py` train and evaluate controllers for the WTM and World Models (excluded from the main report). `scripts/10_results_tables.py` formats aggregated results as Markdown tables.

## Results

The reported results are stored in the same layout as the output of a run: [`results/results.csv`](results/results.csv) and [`results/figures/curves.pdf`](results/figures/curves.pdf).

![Open-loop 10-step prediction error of every model against the number of post-change transitions, one panel per task](results/figures/curves.png)

`results/results.csv` contains one row per (task, modified environment, model) combination, reporting open-loop 10-step prediction error at *n* = 0, 1, 5, 20, 50, 100, 500, 2,500, and 10,000 transitions (CarRacing is evaluated up to *n* = 100).

- All reported values are means over three random seeds (lower is better).
- Rows labeled `ALL (mean)` represent the task-level average across all modified environments, corresponding to the curves in the report.
- `Nothing changes` is a static reference baseline that predicts no state transition from the current frame.

## Testing

To execute the test suite:

```bash
bash scripts/run_tests.sh
```

## Repository Structure

```text
├── algorithms/
│   ├── world_theory_model/   # World Theory Model architecture and structured repair algorithm
│   ├── world_models/         # PyTorch implementation of World Models
│   ├── dreamer_style/        # Compact DreamerV3-style baseline
│   ├── tdmpc2_style/         # Compact TD-MPC2-style baseline
│   ├── rim_style/            # RIM baseline (our implementation)
│   ├── dreamerv3_official/   # Official DreamerV3 RSSM baseline (MIT, in third_party/)
│   └── tdmpc2_official/      # Official TD-MPC2 dynamics baseline (MIT, in third_party/)
├── envs/                     # Environment definitions for all six tasks and 62 modified worlds
├── configs/                  # Per-task hyperparameter configurations
├── scripts/                  # Pipeline scripts and run.sh (the single entry point)
├── tests/                    # Unit and integration tests
├── results/                  # Reported results: results.csv and figures/
├── report/                   # LaTeX source, figures, tables, and compiled PDF
└── third_party/              # Original World Models submodule (used for verification tests)
```
