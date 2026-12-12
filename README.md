# World Theory Models

CS 839 (Fall 2026) final project by Pranav Mehrotra and Aniket Patel, University of Wisconsin-Madison.

A World Theory Model (WTM) predicts an environment from camera pictures with a small set of rules, one per action
component. When the environment changes (for example an actuator is disabled), it repairs the few rules that changed
instead of retraining everything. We compare it with World Models and five further baselines, all with the same VAE,
the same training data and the same evaluation: how well does each model predict the changed environment after seeing
n transitions of it?

| What | Where |
|---|---|
| Report | [report/main.pdf](report/main.pdf) |
| Results | [results/results.csv](results/results.csv) |
| Documentation of AI usage | [AI_USAGE.md](AI_USAGE.md) |
| Code | `algorithms/`, `envs/`, `scripts/`, `configs/`, `tests/` |

## Setup

Python 3.10 or newer.

    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    export MUJOCO_GL=egl          # on a Linux machine without a screen

## Run

One command runs the whole experiment for a task: it collects the data, trains the VAE and the seven models, changes
the environment, lets every model adapt, evaluates them and writes the results.

    bash scripts/run.sh <task> --name <name>

| Option | Meaning | Default |
|---|---|---|
| `<task>` | `cheetah_run`, `walker_walk`, `hopper_stand`, `finger_spin`, `reacher_easy` or `carracing` | required |
| `--name <name>` | the name of the run; everything is written to `runs/<name>/` | today's date |
| `QUICK=1` | a small version of the experiment (about half an hour on 8 CPU cores) that checks that everything works; its numbers mean nothing | full size |
| `DEVICE=auto`, `gpu` or `cpu` | `auto` uses a GPU if the machine has one and the CPU otherwise | `auto` |
| `PARALLEL=8` | how many adaptation runs and evaluations run at the same time | `1` |
| `ALGORITHMS="..."` | the models to run, for example `"world_models world_theory_model"` | all seven |

`QUICK`, `DEVICE`, `PARALLEL` and `ALGORITHMS` go in front of the command. Examples:

    QUICK=1 bash scripts/run.sh cheetah_run --name quick       # a quick check, no GPU needed
    bash scripts/run.sh cheetah_run --name run1                # the experiment of the report for one task
    DEVICE=gpu PARALLEL=8 bash scripts/run.sh cheetah_run --name run1
    bash scripts/run_all.sh --name run1                        # all six tasks, one after the other

**Output.** `runs/<name>/results.csv` holds the results of the run in the same layout as
[results/results.csv](results/results.csv), and `runs/<name>/figures/curves.pdf` shows the error of every model
against n. Logs are in `runs/<name>/<task>/logs/`; the run stops at the first command that fails and names its log.

The full-size experiment trains from scratch and takes many GPU hours per task; use `QUICK=1` to see every step work.

## What the command runs

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_collect.py` | records random-policy episodes of the unchanged environment and of every changed one |
| 2 | `scripts/02_train_vae.py` | trains the VAE shared by all models (64x64 frame to 32 numbers) |
| 3 | `scripts/03_encode.py` | turns every recorded frame into its 32-number code |
| 4 | `scripts/04_train_memory.py` | trains the dynamics of each of the seven models on the unchanged environment |
| 5 | `scripts/07_adapt.py` | changes the environment and lets every model adapt to n = 0, 1, 5, ... , 10,000 transitions (three seeds) |
| 6 | `scripts/08_evaluate_prediction.py` | scores every adapted model on the same 20 held-out episodes of each changed environment |
| 7 | `scripts/09_collect_results.py`, `scripts/11_plot_results.py` | collects the scores and writes `results.csv` and `curves.pdf` |

`scripts/05_train_controller.py` and `scripts/06_evaluate_controller.py` train and score a controller for the two
main models; they are not part of the reported experiment. `scripts/10_results_tables.py` writes the scores as
Markdown tables.

## Results

[results/results.csv](results/results.csv) has one row per task, changed environment and model, with the 10-step
prediction error after n = 0, 1, 5, 20, 50, 100, 500, 2,500 and 10,000 transitions (CarRacing stops at 100). The
values are means over three seeds; lower is better. Rows marked `ALL (mean)` are the means over a task's changed
environments, as plotted in the report. `Nothing changes` is the reference that predicts that the picture stays the
same.

## Tests

    bash scripts/run_tests.sh

## Repository layout

    algorithms/     the seven models, one folder each
        world_theory_model/     our model and its repair process
        world_models/           World Models (PyTorch port of the original code)
        dreamer_style/  tdmpc2_style/  rim_style/     our implementations of three baselines
        dreamerv3_official/  tdmpc2_official/          baselines built on official code (in their third_party/, MIT)
    envs/           the six tasks: the unchanged environment and the changed ones of each
    configs/        every setting, one folder per task
    scripts/        the steps of the experiment, run.sh (one task) and run_all.sh (all tasks)
    tests/          the tests
    results/        results.csv
    report/         the report (LaTeX and PDF) with its figures and tables
    third_party/    the original World Models code and weights (a git submodule), used by one test
