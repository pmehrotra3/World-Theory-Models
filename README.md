# World Theory Models

World Models (Ha & Schmidhuber, 2018) and the World Theory Model (WTM) from pixels, on CarRacing-v3 and five tasks of
the DeepMind Control Suite, in PyTorch.

The agents are Vision (VAE) -> Memory -> Controller. They share the same vision model and the same linear
controller trained with CMA-ES in the real environment. Only the memory differs:

- **World Models** uses an MDN-RNN.
- **World Theory Model** uses learned rules, one per action dimension, with settings and links that can be repaired
  from a few real transitions after the world changes.
- **World Theory Model aux** is the same, with an auxiliary mixture-density head on the memory during training, and
  a memory that reads the raw action.

Results and figures: open `reports/final_report.html`.

## Install

    git lfs install
    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest tests/ -q

## Run (from the project root)

    python scripts/01_collect.py --seed 0                    # random-policy episodes in randomized worlds
    python scripts/01_collect.py --seed 0 --normal-world     # standard-car episodes
    python scripts/02_train_vae.py --seed 0                  # vision model
    python scripts/03_encode.py --seed 0                     # frames -> latents
    python scripts/03_encode.py --seed 0 --normal-world
    python scripts/04_train_memory.py --algo world_models --seed 0
    python scripts/05_train_controller.py --algo world_models --method cmaes --seed 0
    python scripts/06_evaluate.py --algo world_models --seed 0         # add --env-id CarRacingWM-LowGrip-v0 for a changed world

After a change (needs the held-out data of that change first):

    python scripts/01_collect.py --seed 0 --heldout-change SwapPedals
    python scripts/03_encode.py --seed 0 --heldout-change SwapPedals
    python scripts/07_adapt.py --algo world_models --seed 0 --change SwapPedals
    python scripts/07_adapt.py --algo world_theory_model --seed 0 --change SwapPedals     # --relink-first changes the edit order

Test the adapted memories on new episodes with the same kind of actions they adapted on:

    python scripts/11_matched_heldout.py --env cheetah_run --change Swap03

Figures and report:

    python scripts/08_figures.py
    python scripts/09_prediction_examples.py --world normal
    python scripts/10_report.py

`--algo` is `world_models`, `world_theory_model` or `world_theory_model_aux`, the same names as the folders in
`algorithms/`. Every training and evaluation script also takes `--run-name` to choose its folder under `runs/carracing/`.

## Folders

| Folder | Content |
|---|---|
| `algorithms/world_models/` | PyTorch port of the official World Models code |
| `algorithms/world_theory_model/` | the normal World Theory Model |
| `algorithms/world_theory_model_aux/` | the World Theory Model with the auxiliary head |
| `envs/` | one self-contained folder per environment: normal, randomized and altered worlds |
| `configs/` | one folder per environment: every size, count and learning rate |
| `scripts/` | the pipeline, in order |
| `tests/` | unit tests, and the check of the port against the official trained weights |
| `references/` | the official code (submodule) and the World Models paper |
| `runs/carracing/` | data, trained models and results |

## Trained models in `runs/carracing/`

| Folder | Model |
|---|---|
| `shared` | data and the VAE used by every model |
| `world_models`, `world_models_controller_seed1` | World Models, two controller seeds |
| `world_theory_model` | normal WTM, memory reads [z, E] |
| `world_theory_model_aux` | WTM aux, memory reads [z, a], head weight 4 at t+1, t+5, t+10 |
| `ablation_normal_action_input` | normal WTM reading [z, a] (`configs/carracing/ablations/normal_action_input.yaml`) |
| `ablation_aux_weight1`, `ablation_aux_weight1_controller_seed1` | WTM aux with a weaker head (`configs/carracing/ablations/aux_weight1.yaml`), two controller seeds |

Each folder in `algorithms/` is self-contained and shares no code with the others.

## Environments

| `--env` | Task | Normal world | Altered worlds |
|---|---|---|---|
| `carracing` | CarRacing-v3 | `CarRacingWM-v0` | SwapPedals, WeakGas, NoBrake, NoGas, FlipSteer, WeakSteer, LowGrip, SwapPedalsWeakSteer |
| `cheetah_run` | HalfCheetah (DMC cheetah-run) | `CheetahRunWM-v0` | Disable0 to Disable5, Weak3, Swap03, Flip0, LowFriction |
| `walker_walk` | DMC walker-walk | `WalkerWalkWM-v0` | Disable0, Weak3, Swap03, Flip0, LowFriction |
| `hopper_stand` | DMC hopper-stand | `HopperStandWM-v0` | Disable0, Weak2, Swap02, Flip0, LowFriction |
| `finger_spin` | DMC finger-spin | `FingerSpinWM-v0` | Disable0, Weak1, Swap01, Flip0, LowFriction |
| `reacher_easy` | DMC reacher-easy | `ReacherEasyWM-v0` | Disable0, Weak1, Swap01, Flip0, HighDamping |

Each environment has its own self-contained folder in `envs/`, its own configs in `configs/` and its own results in
`runs/`. Every script takes `--env` (default `carracing`). All observations are 64x64 pixels. The altered world
`<prefix>-<name>-v0` and the randomized training worlds `<prefix>-Random-v0` are registered for each.

Retrain a controller in an altered world, starting from the trained one:

    python scripts/05_train_controller.py --env cheetah_run --algo world_models --method cmaes --change Swap03 --generations 10
