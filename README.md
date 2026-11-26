# World Theory Models

Can an agent understand *why* its world behaves the way it does, so that it can fix its understanding quickly when the
world changes?

This project compares two agents that learn to act from camera pictures alone:

- **World Models** (Ha & Schmidhuber, 2018). One recurrent network learns to predict what comes next. When the world
  changes, it has to retrain its weights.
- **World Theory Model (WTM).** It learns a small *theory* of the world: one rule per motor (what the motor does), a
  setting per rule (how strongly), and a link that says which rule each motor follows. When the world changes, it
  repairs the part of the theory that is wrong: a setting, a link, or a new rule. It only retrains as a last resort.

Both agents have the same eyes (a VAE that turns a 64x64 picture into 32 numbers) and the same kind of controller (a
linear map trained with CMA-ES). Only the memory, the part that predicts the world, is different.

## The tasks

| Task | What the agent must do | Motors |
|---|---|---|
| `carracing` | drive a car round a track | 3 (steer, gas, brake) |
| `cheetah_run` | run forward | 6 |
| `walker_walk` | stand up and walk | 6 |
| `hopper_stand` | stand up on one leg | 4 |
| `finger_spin` | flick a body so it keeps spinning | 2 |
| `reacher_easy` | touch a target with an arm | 2 |

The five robot tasks come from the DeepMind Control Suite.

## How the world breaks

In the middle of an episode the world changes. Each robot task has five big changes, one for each kind of repair:

| Change | What happens | The repair the WTM should find |
|---|---|---|
| DisableHalf | half of the motors stop working | unlink them |
| WeakAll | every motor has a fifth of its strength | turn the settings down |
| SwapSides | the motors' wires are crossed (walker: hip and knee) | re-link them |
| FlipAll | every motor pushes the wrong way | learn new rules |
| HeavyGravity or HugeDamping | gravity 3 times as strong, or joints 20 times as stiff | change the background setting |

Smaller changes (one motor dead, weak, crossed or reversed) are also available; see `envs/<task>/changed.py`.

## How to run it

Install once:

    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

Check that everything works:

    python run_tests.py

Run the whole experiment for one task (collect data, train, score, break the world, adapt, test):

    python run.py --env cheetah_run

Run only some steps, or start in the middle:

    python run.py --env cheetah_run --steps adapt test
    python run.py --env cheetah_run --from memory
    python run.py --env cheetah_run --dry-run          # only print what would run

The steps are `data`, `vision`, `encode`, `memory`, `controller`, `score`, `adapt`, `test` and `figures`. Each step
calls one or more scripts in `scripts/`, which can also be run on their own (every script takes `--env`, and `--help`
lists its options). Results go to `runs/<task>/` and logs to `runs/logs/<task>/`.

## How the comparison is kept fair

- Both agents see the same pictures, the same actions and the same transitions after the change.
- When the world breaks, both may start again from their original model or continue from their last adapted one,
  and both keep whichever predicts held-back transitions better.
- World Models' retraining uses the same learning rates and the same rule for keeping a change as the WTM's last-resort
  retraining.
- The test (`scripts/11_matched_heldout.py`) runs every adapted model on new episodes of the broken world. It reports
  the prediction error over 10 steps and the share of predictions that are close to the truth, next to a baseline that
  predicts that nothing changes.

## What is where

| Folder or file | What it holds |
|---|---|
| `run.py` | runs the whole experiment, or some of its steps |
| `run_tests.py` | runs every test and prints PASS or FAIL |
| `algorithms/world_models/` | World Models (a PyTorch port of the original code) |
| `algorithms/world_theory_model/` | the World Theory Model and its repair |
| `envs/` | one folder per task: its normal, training and broken worlds |
| `configs/` | one folder per task: every size, count and learning rate |
| `scripts/` | the steps of the experiment, numbered in order |
| `tests/` | the tests |
| `runs/` | made by the scripts: data, trained models and results |

The two algorithm folders share no code on purpose, so each can be read on its own.
