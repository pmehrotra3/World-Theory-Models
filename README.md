# World Theory Models

CS 839 (Fall 2026) final project by Pranav Mehrotra and Aniket Patel, University of Wisconsin-Madison.

**Where things are for grading**

| What | Where |
|---|---|
| Code | `algorithms/`, `envs/`, `scripts/`, `configs/`, `tests/` |
| Executable | `scripts/run_all.sh` (every task) and `scripts/run.sh` (one task) |
| How to run | [Quick start](#quick-start) below, then [How to run it](#how-to-run-it) for every option |
| Documentation of AI usage | [AI_USAGE.md](AI_USAGE.md) |
| Report and slides | `report/main.pdf`, `report/slides.pdf` |
| Logged results behind every number | `results/` |

## Repository layout

    algorithms/     the seven models, one folder each (shared nothing, so each can be read on its own)
        world_theory_model/     our model and its repair process
        world_models/           World Models (PyTorch port of the original code)
        dreamer_style/  tdmpc2_style/  rim_style/           our implementations of three baselines
        dreamerv3_official/  tdmpc2_official/                baselines built on the official code (in their third_party/)
    envs/           the six tasks: the unchanged world and the changed worlds of each
    configs/        every setting (sizes, counts, learning rates), one folder per task
    scripts/        the experiment, stage by stage (01 to 08), the report scripts (12, 13, 16), run.sh and run_all.sh
    tests/          the tests (bash scripts/run_tests.sh)
    results/        the logged results behind every number of the report (CSV tables, collected data, settings)
    report/         the course report and the slides (LaTeX and PDF), with their figures and tables
    third_party/    the original World Models code and weights (a git submodule), used by one test
    AI_USAGE.md     documentation of AI usage
    requirements.txt    the Python packages to install

A longer description of every folder is in [What is where](#what-is-where) at the end.

## How the pieces fit

    run the experiment          log the results               collect                 visualise
    scripts/run.sh       -->    one CSV table per       -->   one JSON data    -->    figures and tables
    (stages 01 to 08)           changed world                 file                    (what the report shows)

                                scripts/08_fair_test.py       scripts/12_report_      scripts/16_visualize.py
                                                              data.py

    your own run:               runs/<name>/<task>/           runs/<name>/            runs/<name>/figures/
                                matched/<world>.csv           results.json            curves.pdf, summary.csv

    the report's results:       results/csv/<task>/...        results/                report/figures/*.pdf
                                (released in this repo)       report_data.json        report/tables/*.tex

Every number in the report is read from `results/csv/` by these scripts; none is typed in by hand.

## Quick start

Run these from a terminal, in order. Python 3.10 or newer is needed (if your system has no `python` command, type
`python3` in the `python -m venv` line). Every later command uses the Python in `.venv/` by itself.

    # 1. Get the code and install it. --recurse-submodules also fetches the official World Models code and
    #    weights, which one test (tests/test_port.py) compares our port against.
    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

    # On a Linux machine without a screen, let MuJoCo draw the camera pictures off-screen. egl works with or
    # without a GPU; osmesa is the alternative if the OSMesa library is installed.
    export MUJOCO_GL=egl

    # 2. Check the install.
    bash scripts/run_tests.sh

    # 3. Rebuild every table and figure of the report from the released results (no training).
    bash scripts/run_all.sh report

    # 4. A small version of the whole experiment: every stage and all seven models, at a small size (a few dozen
    #    episodes, 20 training steps, short fits after the change, 2 changed worlds, n up to 20). Its numbers
    #    mean nothing; it shows that every stage works. No GPU is needed.
    QUICK=1 bash scripts/run_all.sh --name quick --only cheetah_run

    # 5. The experiment of the report for one task, at full size (trains from scratch; use a GPU).
    bash scripts/run_all.sh --name run1 --only cheetah_run

    # 6. The whole study: all six tasks at full size.
    bash scripts/run_all.sh --name run1

**The options of the command** (`bash scripts/run_all.sh [--name <name>] [--only <task>] [stages...]`):

| Option | What it does | If left out |
|---|---|---|
| `--name <name>` | the name of the run; everything it makes goes to `runs/<name>/<task>/` | today's date is used as the name |
| `--only <task>` | run one task only: `cheetah_run`, `walker_walk`, `hopper_stand`, `finger_spin`, `reacher_easy` or `carracing` | all six tasks run, one after the other |
| `[stages...]` | run only the named stages, in order: `data`, `vision`, `encode`, `memory`, `adapt`, `test`, `plot` | every stage runs |
| `report` | rebuild the report's tables and figures from the released results; no training | |
| `QUICK=1` (in front of the command) | a small version of every stage, as a check that everything works | the full-size experiment |
| `PARALLEL=8` (in front of the command) | run eight adaptation runs and fair tests at the same time | one at a time |
| `ALGORITHMS="..."` (in front of the command) | the models to run, for example `"world_models world_theory_model"` | all seven models |

For example, `QUICK=1 bash scripts/run_all.sh --name quick --only cheetah_run` is a small check run named `quick` on the
cheetah task only. What each stage reads and writes is in [How to run it](#how-to-run-it).

Steps 4 to 6 run the same stages and end by writing `runs/<name>/figures/curves.pdf` (the 10-step prediction error
of every model against n, the number of transitions seen of the changed world) and `summary.csv` (the same numbers as
a table). Steps 5 and 6 are the full-size runs behind the report; they were run on a lab server and a campus
cluster and take far longer than step 4. `PARALLEL=8` in front of the command runs eight adaptation runs at a time.

These steps were checked on a fresh copy of the repository on a Linux cluster node with 8 CPU cores and no GPU
(Python 3.12): the install took 2 minutes, step 2 between 7 and 13 minutes, step 3 a few seconds and step 4
27 minutes. Step 4 was also checked on a node with one GPU.

If you cloned without `--recurse-submodules`, fetch the official World Models code with
`git submodule update --init` before step 2.

## What the project is

Can an agent understand *why* its world behaves the way it does, so that it can fix its understanding quickly when the
world changes?

This project compares memories that learn to predict the world from camera pictures alone, with the same eyes (a
VAE that turns a 64x64 picture into 32 numbers), the same training data and the same test. The two main ones:

- **World Models** (Ha & Schmidhuber, 2018). One recurrent network learns to predict what comes next. When the world
  changes, it can only fine-tune its weights.
- **World Theory Model (WTM).** It learns a small *theory* of the world: one rule per motor (what the motor does), a
  setting per rule (how strongly), a gain and a direction per motor (the "motor knobs"), a link that says which rule
  each motor follows, and a background term. When the world changes, it searches for the smallest edit of the theory
  that explains the new transitions: a setting, a knob, a link, a new rule; it fine-tunes only as a last resort, and
  every edit must pass a held-out check.

Five further rivals adapt like World Models, by fine-tuning: DreamerV3-style, TD-MPC2-style and RIM-style
re-implementations and the official DreamerV3 and TD-MPC2 world models (one folder each under `algorithms/`).

The question is how many transitions of the changed world each memory needs before it predicts it well again.

## The tasks and the changes

| Task | Motors | Source |
|---|---|---|
| `cheetah_run`, `walker_walk`, `hopper_stand`, `finger_spin`, `reacher_easy` | 6, 6, 4, 2, 2 | DeepMind Control Suite (MuJoCo) |
| `carracing` | 3 (steer, gas, brake) | Gymnasium Box2D |

Each robot task has ten changed worlds: five that touch one motor (dead, weak, crossed with another, reversed, and a
change of the ground or the joints) and five massive ones (half the motors dead, every motor weak, left and right
swapped, every motor reversed, gravity or damping changed). The car has twelve (pedals crossed, gas weak, dead or stuck
on, brake dead, steering reversed, weak, dead or stuck to one side, low grip, two at once). They are defined in `envs/<task>/changed.py` and listed in `configs/<task>/experiment.yaml`.

## The setting of the reported results

- Every memory is trained on 1,000 random-policy episodes of the **normal world only**: no memory sees a changed or
  randomised world in training. The shared VAE (the eyes) is trained once per task on frames of the task's training
  worlds, which vary motor strength, damping and friction but look the same.
- After the change, every memory gets the same n transitions of random exploration, for n = 0, 1, 5, 20, 50, 100, 500, 2,500
  and 10,000 (the car stops at 100), three times with different random seeds for the fitting.
- The fair test (`scripts/08_fair_test.py`) scores every adapted memory on the same 20 fixed held-out episodes of the
  changed world: the 10-step open-loop prediction error, in units of one typical normal-world step, next to a baseline
  that predicts that nothing changes.
- Fine-tuning uses the same learning rates and the same held-out acceptance rule for every memory; each may continue
  from its last adapted model if it predicts held-out transitions better.
- Five more rivals (`algorithms/dreamer_style`, `tdmpc2_style`, `rim_style`, `dreamerv3_official`, `tdmpc2_official`)
  are trained on the same latents with the same recipe and adapt by fine-tuning under the same rule.
- CarRacing explores after the change, and is tested, with the official World Models data-collection controller (the
  policy that made the training data); every episode has its own random track, so the fair test scores every model on
  the same 20 fixed episodes. The World Theory Model's edits on the car are bounded, keep each pedal in its range, and
  must pass a rollout guard and a training-world check (see `results/hyperparameters.md`).

The results, tables and the settings of every run are in `results/` (see its README).

## How to run it

Install first, as in steps 1 and 2 of the [Quick start](#quick-start). A GPU makes the memory training much faster.

### One command

`scripts/run.sh <task>` runs every stage of the study for one task. `scripts/run_all.sh` loops it over all six tasks
and takes the same stage names.

    bash scripts/run_all.sh --name run1                      # all six tasks, every stage, into runs/run1/<task>/
    bash scripts/run_all.sh --name run1 --only cheetah_run   # just cheetah, every stage
    bash scripts/run_all.sh --name run1 memory adapt test    # just these stages, every task
    bash scripts/run_all.sh report                           # rebuild the report's data, tables and figures (no training)

Settings are read from the environment (all optional):

| Setting | What it does | Default |
|---|---|---|
| `ALGORITHMS` | the models to run | all seven: `world_models world_theory_model dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official` |
| `REPEATS` | the adaptation repeats (different random seeds for the fitting; the exploration and the test episodes stay the same) | `0 1 2`, as in the report (`0` with `QUICK=1`) |
| `PARALLEL` | how many adaptation runs and fair tests run at the same time (they share the CPU cores) | `1` |
| `WORKERS` | worker processes for collecting episodes | the machine's CPU cores |
| `QUICK` | `QUICK=1` runs a small version of every stage as a check | off |

For example, the two main models only, eight runs at a time:

    ALGORITHMS="world_models world_theory_model" PARALLEL=8 bash scripts/run_all.sh --name run1 --only cheetah_run

Everything of a run (data, models, results, logs) goes to `runs/<name>/<task>/`, with one log per command in
`runs/<name>/<task>/logs/`. The run stops at the first stage that fails and names the log to read; re-run with the same
`--name` and the remaining stages to continue.

### The stages, and what each one reads and writes

The stages run in this order, each reading the previous one's files. Each calls one or more of the numbered scripts
in `scripts/` (every script also runs on its own with `--env <task>`; `--help` lists its options). Shared data (the
episodes, the VAE and the codes) lives under `runs/<name>/<task>/shared/0/`.

| Stage | Script(s) | Reads | Writes |
|---|---|---|---|
| `data` | `01_collect.py` | the task's worlds | `shared/0/episodes*/` — raw random-policy episodes (frames + actions): the frames the VAE is trained on, 1,000 episodes of the normal world, and one held-out set per changed world |
| `vision` | `02_train_vae.py` | the recorded frames | `shared/0/vae.pt` — the shared VAE (64×64 frame → 32 numbers) |
| `encode` | `03_encode.py` | `vae.pt`, the episodes | `shared/0/series_normal1000.npz` (the memories' training data) and one `series_*.npz` per episode set — every frame as its 32-number code |
| `memory` | `04_train_memory.py`, once per model | `series_normal1000.npz` | `<model>/0/memory.pt` — the trained memory of each model, plus `memory_train_log.csv` |
| `adapt` | `07_adapt.py`, per model × changed world × repeat | `memory.pt`, fresh changed-world transitions | `<model>/0/phase2/<world>/round_<n>/memory.pt` — each memory after n = 0, 1, 5, … , 10,000 transitions (repeats in `<model>_r1`, `<model>_r2`) |
| `test` | `08_fair_test.py`, per changed world | every adapted `memory.pt` | **`matched/<world>.csv`** — the logged results: one row per model, repeat and n with its 10-step error, beside the "nothing changes" baseline |
| `plot` | `12_report_data.py`, `16_visualize.py` | the `matched/*.csv` of every task of the run | `runs/<name>/results.json` (the collected data), `runs/<name>/figures/curves.pdf` and `summary.csv` |

Two more stages are not part of the reported study and run only when named: `controller` (`05_train_controller.py`,
a linear controller for the two main models, trained in the real environment) and `score` (`06_evaluate.py`, its
returns in the normal world and in every changed world), for example
`bash scripts/run.sh cheetah_run --name run1 controller score`.

To plot a run again without re-running it:

    .venv/bin/python scripts/12_report_data.py runs/run1 runs/run1/results.json
    .venv/bin/python scripts/16_visualize.py --data runs/run1/results.json --out runs/run1/figures

More analysis scripts were run by hand on the finished runs of the study and are not part of `run.sh`:
`10_base_check.py` (how well each memory predicts the unchanged world), `11_filmstrip.py` (pictures of predicted
against real frames) and `14_motion_score.py` (pose- and pixel-space scores); `--help` lists their options.
`15_probe_summary.py` collects the released probe scores into `results/probe_data.json` and
`results/probe_tables.md` (the command is in `results/README.md`).

### Rebuild the report from the released results (no training)

The result tables of the study are in `results/csv/`, so the report rebuilds without running any experiment:

    bash scripts/run_all.sh report                  # results/csv -> results/report_data.json, results/tables.md -> report/figures/, report/tables/
    (cd report && tectonic -X compile main.tex)      # the course report (ICML layout)
    (cd report && tectonic -X compile slides.tex)    # the lightning-talk slides

### Tests

    bash scripts/run_tests.sh

## What is where

| Folder or file | What it holds |
|---|---|
| `scripts/run.sh`, `scripts/run_all.sh`, `scripts/run_tests.sh` | run the experiment for one task or all six; run every test |
| `scripts/01_collect.py` … `08_fair_test.py` | the stages of the experiment, numbered in order |
| `scripts/12_report_data.py`, `13_report_tables.py`, `16_visualize.py` | collect the result tables into one data file; write the Markdown tables; draw the figures |
| `scripts/09_figures.py`, `10_base_check.py`, `11_filmstrip.py`, `14_motion_score.py`, `15_probe_summary.py` | further analysis scripts |
| `algorithms/world_models/` | World Models (a PyTorch port of the original code) and its fine-tuning adaptation |
| `algorithms/world_theory_model/` | the World Theory Model and its repair (the search over theory edits) |
| `algorithms/dreamer_style/`, `tdmpc2_style/`, `rim_style/`, `dreamerv3_official/`, `tdmpc2_official/` | the other rivals, one folder each: DreamerV3-style, TD-MPC2-style and RIM-style re-implementations, and the official DreamerV3 and TD-MPC2 world models, all over the same latents (the two official folders hold the vendored official code in `third_party/`, MIT) |
| `envs/` | one folder per task: its normal world and its changed worlds |
| `configs/<task>/` | every size, count and learning rate; `stages/` holds the sensitivity and ablation variants (see `configs/README.md`) |
| `tests/` | the tests |
| `results/` | the logged results of the study: the raw CSV tables, the collected data file, the Markdown tables, the hyper-parameters and the findings (see its README) |
| `report/` | the course report and the lightning-talk slides (LaTeX and PDF); `figures/` and `tables/` are written by `scripts/16_visualize.py` |
| `AI_USAGE.md` | documentation of AI usage |
| `third_party/WorldModelsExperiments` | the official World Models code and weights (a git submodule), used by one test |
| `runs/` | made by the scripts, not in git: one folder per run name, then per task |

The algorithm folders share no code on purpose, so each can be read on its own.
