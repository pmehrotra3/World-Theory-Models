# World Theory Models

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

Quick start (one task, end to end, on a machine with a GPU for the memory training; about a day for cheetah):

    git clone https://github.com/pmehrotra3/World-Theory-Models.git && cd World-Theory-Models
    python -m venv .venv && .venv/bin/pip install -r requirements.txt
    bash scripts/run_tests.sh                       # every test must pass
    bash scripts/run.sh cheetah_run --name first_try   # collect, train the VAE and both memories, adapt, fair test
    cat runs/first_try/cheetah_run/matched/*.csv       # the fair-test results (one CSV per changed world)

The tables of the report are rebuilt from the released CSVs without running anything:

    python3 scripts/12_report_data.py "$PWD" report_material/report_data.json
    python3 scripts/13_report_tables.py report_material/report_data.json report_material/tables.md
    python3 paper/make_figures.py && (cd paper && tectonic -X compile main.tex)   # the paper
    (cd report && tectonic -X compile main.tex && tectonic -X compile slides.tex)  # the course report and the slides


Install once:

    git clone https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

Check that everything works:

    bash scripts/run_tests.sh

Run the whole experiment for one task (collect data, train, break the world, adapt, test):

    bash scripts/run.sh cheetah_run

Give the run a name, run only some steps, or continue an earlier named run:

    bash scripts/run.sh cheetah_run --name first_try
    bash scripts/run.sh cheetah_run --name first_try adapt test

Everything of a run (data, trained models, results and logs) goes to `runs/<name>/<task>/`. The steps are `data`,
`vision`, `encode`, `memory`, `controller`, `score`, `adapt`, `test` and `figures`; each calls one or more of the
numbered scripts in `scripts/`, which can also be run on their own (every one takes `--env`, and `--help` lists its
options). The reported results use the prediction steps only (`data`, `vision`, `encode`, `memory`, `adapt`, `test`);
the controller steps exist and work but were not part of the study.

The whole study ran on an HTCondor pool; the submit files and job scripts are in `cluster/`.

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
| `report_material/` | the results: tables, data file, the raw CSVs, the filmstrips, hyper-parameters, findings (see its README) |
| `runs/` | made by the scripts, not in git: one folder per run name, then per task |

The two algorithm folders share no code on purpose, so each can be read on its own.
