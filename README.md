# World Theory Models

CS 839 (Fall 2026) final project by Pranav Mehrotra and Aniket Patel, University of Wisconsin-Madison.

A World Theory Model (WTM) models pixel-based environments using an explicit, editable set of action-conditioned
rules, with one rule per action component. When the environment undergoes a dynamics shift (such as a disabled,
weakened, or swapped actuator), the WTM repairs only the affected rules rather than retraining the entire dynamics
network from scratch.

This repository benchmarks the WTM against World Models and five additional dynamics baselines (DreamerV3-style,
TD-MPC2-style, RIM, official DreamerV3 RSSM, and official TD-MPC2 dynamics). All models share the same VAE, training
data, and evaluation protocol: open-loop 10-step prediction error after observing n transitions from the modified
environment.

| What | Where |
|---|---|
| Report | [report/main.pdf](report/main.pdf) |
| Results | [results/results.csv](results/results.csv) |
| Documentation of AI usage | [AI_USAGE.md](AI_USAGE.md) |
| Code | `algorithms/`, `envs/`, `scripts/`, `configs/`, `tests/` |

## Setup

Python 3.10 or newer is required.

    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    export MUJOCO_GL=egl          # required on headless Linux systems

## Run

A single command executes the complete experimental pipeline for a task: data collection, VAE and dynamics training
for all seven models, environment modification, adaptation, evaluation, and plotting.

    bash scripts/run.sh <task> --name <name>

| Option | Description | Default |
|---|---|---|
| `<task>` | `cheetah_run`, `walker_walk`, `hopper_stand`, `finger_spin`, `reacher_easy`, or `carracing` | required |
| `--name <name>` | run identifier; all outputs are written to `runs/<name>/` | current date |
| `QUICK=1` | reduced-scale verification run (about 30 minutes on 8 CPU cores) that confirms end-to-end execution; its numbers are not representative | full scale |
| `DEVICE` | `auto`, `gpu`, or `cpu` (`auto` selects a GPU if one is available) | `auto` |
| `PARALLEL` | number of adaptation and evaluation jobs executed at the same time | `1` |
| `ALGORITHMS` | space-separated list of models to run, for example `"world_models world_theory_model"` | all seven |

`QUICK`, `DEVICE`, `PARALLEL`, and `ALGORITHMS` are written in front of the command. Examples:

    QUICK=1 bash scripts/run.sh cheetah_run --name quick                   # quick end-to-end check, no GPU needed
    bash scripts/run.sh cheetah_run --name run1                            # full experiment for one task
    DEVICE=gpu PARALLEL=8 bash scripts/run.sh cheetah_run --name run1      # on a GPU, 8 jobs at a time
    bash scripts/run_all.sh --name run1                                    # all six tasks, one after the other

**Output.** `runs/<name>/results.csv` holds the results of the run in the same layout as
[results/results.csv](results/results.csv), and `runs/<name>/figures/curves.pdf` shows the 10-step prediction error
of every model against n. Logs are in `runs/<name>/<task>/logs/`; the run stops at the first error and names the log.

Full-scale experiments train all models from scratch and require multiple GPU hours per task. Use `QUICK=1` to check
the installation before launching a full run.

## What the command runs

| Step | Script | Description |
|---|---|---|
| 1 | `scripts/01_collect.py` | collects random-policy episodes in the unchanged and the modified environments |
| 2 | `scripts/02_train_vae.py` | trains the shared VAE that maps 64x64 RGB frames to 32-dimensional latent vectors |
| 3 | `scripts/03_encode.py` | encodes all collected frames into latent vectors |
| 4 | `scripts/04_train_memory.py` | trains the dynamics modules of all seven models on the unchanged environment |
| 5 | `scripts/07_adapt.py` | adapts each model to n = 0, 1, 5, ..., 10,000 post-change transitions (three seeds) |
| 6 | `scripts/08_evaluate_prediction.py` | evaluates each adapted model on 20 fixed held-out episodes per modified environment |
| 7 | `scripts/09_collect_results.py`, `scripts/11_plot_results.py` | aggregates the evaluation into `results.csv` and draws `curves.pdf` |

Auxiliary scripts: `scripts/05_train_controller.py` and `scripts/06_evaluate_controller.py` train and evaluate
controllers for the WTM and World Models (not part of the report); `scripts/10_results_tables.py` formats the
aggregated results as Markdown tables.

## Results

[results/results.csv](results/results.csv) contains one row per task, modified environment, and model, reporting the
open-loop 10-step prediction error at n = 0, 1, 5, 20, 50, 100, 500, 2,500, and 10,000 transitions (CarRacing is
evaluated up to n = 100). All values are means over three random seeds; lower is better. Rows labeled `ALL (mean)`
are the task-level averages over all modified environments, corresponding to the curves in the report.
`Nothing changes` is a reference that predicts no change from the current frame.

## Tests

    bash scripts/run_tests.sh

## Repository layout

    algorithms/     the seven models, one folder each
        world_theory_model/     World Theory Model architecture and structured repair algorithm
        world_models/           PyTorch implementation of World Models
        dreamer_style/          compact DreamerV3-style baseline
        tdmpc2_style/           compact TD-MPC2-style baseline
        rim_style/              RIM baseline (our implementation)
        dreamerv3_official/     official DreamerV3 RSSM baseline (MIT, in its third_party/)
        tdmpc2_official/        official TD-MPC2 dynamics baseline (MIT, in its third_party/)
    envs/           environment definitions for the six tasks and their modified worlds
    configs/        per-task hyper-parameter configurations
    scripts/        pipeline scripts, run.sh (one task), and run_all.sh (all tasks)
    tests/          unit and integration tests
    results/        results.csv
    report/         LaTeX source, figures, tables, and compiled PDF
    third_party/    original World Models code (a git submodule), used by one test
