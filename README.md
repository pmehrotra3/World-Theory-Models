# World Theory Models

CS 839 (Fall 2026) final project by Pranav Mehrotra and Aniket Patel, University of Wisconsin-Madison.

**Where things are for grading**

| What | Where |
|---|---|
| Code | `algorithms/`, `envs/`, `scripts/`, `configs/`, `tests/` |
| Executable | `scripts/run_all.sh` (the whole study) and `scripts/run.sh` (one task) |
| How to run | [Quick start](#quick-start) below, then [How to run it](#how-to-run-it) for every option |
| Documentation of AI usage | [AI_USAGE.md](AI_USAGE.md) |
| Report and slides | `report/main.pdf`, `report/slides.pdf` |
| Results behind every number | `report_material/` |

## Quick start

Run these from a terminal, in order. Python 3.10 or newer is needed.

    # 1. Get the code and install it. --recurse-submodules also fetches the official World Models code and
    #    weights, which one test (tests/test_port.py) compares our port against.
    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

    # 2. Check the install (no GPU needed).
    bash scripts/run_tests.sh

    # 3. Rebuild every table and figure of the report from the released result files (no training).
    bash scripts/run_all.sh report

    # 4. Run the experiment itself for one task with the two main models (trains from scratch).
    ALGORITHMS="world_models world_theory_model" bash scripts/run_all.sh --name run1 --only cheetah_run

    # 5. Run the whole study: all six tasks and all seven models.
    bash scripts/run_all.sh --name run1

Step 4 writes its result to `runs/run1/cheetah_run/matched/<change>.csv`: the 10-step prediction error of each model
after n transitions of each changed world. Steps 4 and 5 train neural networks; use a machine with a GPU. The full
study in step 5 took about 2,100 core-hours on a cluster. On a Linux machine without a screen, set
`export MUJOCO_GL=osmesa` (or `egl` with a GPU) before steps 4 and 5 so MuJoCo can draw the camera pictures.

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
swapped, every motor reversed, gravity or damping changed). The car has eight (pedals crossed, gas weak or dead, brake
dead, steering reversed or weak, low grip, two at once). They are defined in `envs/<task>/changed.py`.

## The setting of the reported results

- Both memories are trained on 1,000 random-policy episodes of the **normal world only**: no changed or randomised
  world is ever seen in training, by either model.
- After the change, both get the same n transitions of random exploration, for n = 0, 1, 5, 20, 50, 100, 500, 2,500
  and 10,000 (the car stops at 100), three times with different random numbers.
- The fair test (`scripts/08_fair_test.py`) scores every adapted memory on the same 20 fixed held-out episodes of the
  changed world: the 10-step open-loop prediction error, in units of one typical normal-world step, next to a baseline
  that predicts that nothing changes.
- Fine-tuning uses the same learning rates and the same held-out acceptance rule for both memories; both may continue
  from their last adapted model if it predicts held-out transitions better.
- Five more rivals (`algorithms/dreamer_style`, `tdmpc2_style`, `rim_style`, `dreamerv3_official`, `tdmpc2_official`)
  are trained on the same latents with the same recipe and adapt by fine-tuning under the same rule.
- CarRacing explores after the change, and is tested, with the official World Models data-collection controller (the
  policy that made the training data); every episode has its own random track, so the fair test scores every model on
  the same 20 fixed episodes. The World Theory Model's edits on the car are bounded, keep each pedal in its range, and
  must pass a rollout guard and a training-world check (see `report_material/hyperparameters.md`).

The results, tables, figures and the settings of every run are in `report_material/` (see its README).

## How to run it

Install first, as in steps 1 and 2 of the [Quick start](#quick-start). A GPU makes the memory training much faster.

### One command for the whole study

`scripts/run_all.sh` runs every stage for every task, in order. `scripts/run.sh` does the same for a single task;
`run_all.sh` simply loops it over all six.

    bash scripts/run_all.sh --name run1                      # all six tasks, every stage, into runs/run1/<task>/
    bash scripts/run_all.sh --name run1 --only cheetah_run   # just cheetah, every stage
    bash scripts/run_all.sh --name run1 vision               # just the VAE stage, every task
    bash scripts/run_all.sh --name run1 memory adapt test    # just these stages, every task
    bash scripts/run_all.sh report                           # rebuild the report data, tables and figures (no training)

To run fewer models in the `memory`, `adapt` and `test` stages, set `ALGORITHMS` (default: all seven):

    ALGORITHMS="world_models world_theory_model" bash scripts/run_all.sh --name run1 memory

Everything of a run (data, models, results, logs) goes to `runs/<name>/<task>/`, with the logs in
`runs/<name>/<task>/logs/`. The run stops at the first stage that fails; re-run with the same `--name` and the
remaining stages to continue where it stopped.

### The stages, and what each one reads and writes

The stages run in this order, each reading the previous one's files. Each calls one or more of the numbered scripts
in `scripts/` (every script also runs on its own with `--env <task>`; `--help` lists its options). Shared data (the
episodes, the VAE and the codes) lives under `runs/<name>/<task>/shared/<seed>/`.

| Stage | Script(s) | Reads | Writes |
|---|---|---|---|
| `data` | `01_collect.py` | the task's normal, training and changed worlds | `shared/<seed>/episodes/*.npz` — raw episodes (frames + actions): the normal world, the training worlds, and one held-out set per changed world |
| `vision` | `02_train_vae.py` | the recorded frames | `shared/<seed>/vae.pt` — the shared VAE (64×64 frame → 32 numbers), plus `vae_train_log.csv` |
| `encode` | `03_encode.py` | `vae.pt`, the episodes | `shared/<seed>/series.npz` (and `series_normal.npz`, one per changed world) — every frame as its 32-number code |
| `memory` | `04_train_memory.py`, once per model | `series.npz` | `<algo>/<seed>/memory.pt` — the trained memory of World Models, the World Theory Model and the five rivals (plus `memory_last.pt`, `memory_train_log.csv`) |
| `controller` *(optional, not in the study)* | `05_train_controller.py` | `vae.pt`, `memory.pt` | `<algo>/<seed>/controller.pt` — a linear controller trained in the dream |
| `score` *(optional)* | `06_evaluate.py` | the controllers | returns in the normal and changed worlds |
| `adapt` | `07_adapt.py`, per model × per change | `memory.pt`, fresh changed-world transitions | `<algo>/<seed>/phase2/<change>/round_<n>/memory.pt` — each memory after n = 0, 1, 5, … , 10000 transitions |
| `test` | `08_fair_test.py`, per change | every adapted `memory.pt`, the held-out episodes | `matched/<change>.csv` — the 10-step error of every model at every n (the headline numbers), beside the "nothing changes" baseline |
| `figures` | `09_figures.py` | the CSVs (`adapt_results.csv`) | `figures/*.pdf`, `summary_table.csv` — the per-task figures |

Three more analysis scripts are run on their own (not part of `run_all.sh`'s stages), on a finished run:

    python scripts/10_base_check.py --env hopper_stand                    # how well each memory predicts the UNCHANGED world
    python scripts/14_motion_score.py --env cheetah_run --change Swap03   # pose- and pixel-space scores
    python scripts/15_probe_summary.py "$PWD" report_material/probe_data.json report_material/probe_tables.md

### Rebuild the report, tables and figures from the CSVs (no training)

The released results are already in `report_material/`, so the documents rebuild without running anything:

    bash scripts/run_all.sh report                  # -> report_material/report_data.json, tables.md; report/figures/, report/tables/
    (cd report && tectonic -X compile main.tex)      # the course report (ICML layout)
    (cd report && tectonic -X compile slides.tex)    # the lightning-talk slides

### Tests

The tests are separate from the pipeline; run them once after installing:

    bash scripts/run_tests.sh

## What is where

| Folder or file | What it holds |
|---|---|
| `scripts/run.sh`, `scripts/run_tests.sh` | run the experiment, or some of its steps; run every test |
| `scripts/01_collect.py` … `08_fair_test.py` | the steps of the experiment, numbered in order |
| `scripts/09_figures.py` … `13_report_tables.py` | figures, the base-model check, the filmstrips, the report data file and its tables |
| `algorithms/world_models/` | World Models (a PyTorch port of the original code) and its fine-tuning adaptation |
| `algorithms/world_theory_model/` | the World Theory Model and its repair (the search over theory edits) |
| `algorithms/dreamer_style/`, `tdmpc2_style/`, `rim_style/`, `dreamerv3_official/`, `tdmpc2_official/` | the other rivals, one folder each: DreamerV3-style, TD-MPC2-style and RIM-style re-implementations, and the official DreamerV3 and TD-MPC2 world models, all over the same latents (the two official folders hold the vendored official code in `third_party/`, MIT) |
| `envs/` | one folder per task: its normal world and its changed worlds |
| `configs/<task>/` | every size, count and learning rate; `stages/` holds the sensitivity, ablation and retraining variants (see `configs/README.md`) |
| `tests/` | the tests |
| `cluster/` | HTCondor submit files, job scripts and container recipes (see `cluster/README.md`) |
| `report/` | the course report and the lightning-talk slides (LaTeX and PDF), with `make_figures.py`, which builds `figures/` and `tables/` from the result files |
| `AI_USAGE.md` | documentation of AI usage |
| `report_material/` | the results: tables, data file, the raw CSVs, the filmstrips, hyper-parameters, findings (see its README) |
| `runs/` | made by the scripts, not in git: one folder per run name, then per task |

The two algorithm folders share no code on purpose, so each can be read on its own.
