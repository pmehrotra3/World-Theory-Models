# World Theory Models

World Models (Ha & Schmidhuber, 2018) and the World Theory Model (WTM) on CarRacing-v3, in PyTorch.

Both agents are Vision (VAE) -> Memory -> Controller. They share the same vision model and the same linear
controller trained with CMA-ES in the real environment. Only the memory differs:

- **World Models** uses an MDN-RNN.
- **World Theory Model** uses learned rules, one per action dimension, with settings and links that can be repaired
  from a few real transitions after the world changes.

Results and figures: open `reports/final_report.html`.

## Install

    git lfs install
    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt pytest
    .venv/bin/python -m pytest tests/ -q

## Run (from the project root)

    python scripts/01_collect.py --seed 0                    # random-policy episodes in randomized worlds
    python scripts/01_collect.py --seed 0 --normal-world     # standard-car episodes
    python scripts/02_train_vae.py --seed 0                  # vision model
    python scripts/03_encode.py --seed 0                     # frames -> latents
    python scripts/03_encode.py --seed 0 --normal-world
    python scripts/04_train_memory.py --algo wm --seed 0     # MDN-RNN (use --algo wtm for the WTM)
    python scripts/05_train_controller.py --algo wm --method cmaes --seed 0
    python scripts/06_evaluate.py --algo wm --seed 0         # add --env-id CarRacingWM-LowGrip-v0 for a changed world

After a change (needs the held-out data of that change first):

    python scripts/01_collect.py --seed 0 --heldout-change SwapPedals
    python scripts/03_encode.py --seed 0 --heldout-change SwapPedals
    python scripts/07_adapt.py --algo wm --seed 0 --change SwapPedals
    python scripts/07_adapt.py --algo wtm --seed 0 --change SwapPedals     # --relink-first changes the edit order

Figures and report:

    python scripts/08_figures.py --wm-run wm_cmaes --wtm-runs "wtm_cmaes=WTM [z E],wtm_aux=WTM [z a] + aux head"
    python scripts/09_prediction_examples.py --world normal
    python scripts/10_report.py

Every training and evaluation script takes `--run-name` to choose its folder under `runs/carracing/`.

## Folders

| Folder | Content |
|---|---|
| `algorithms/world_models/` | PyTorch port of the official World Models code |
| `algorithms/world_theory_model/` | the World Theory Model (self-contained; shares no code with the folder above) |
| `envs/` | the standard, randomized and changed CarRacing environments |
| `configs/` | every size, count and learning rate |
| `scripts/` | the pipeline, in order |
| `tests/` | unit tests, and the check of the port against the official trained weights |
| `references/` | the official code (submodule) and the World Models paper |
| `runs/carracing/` | data, trained models and results |

## Trained models in `runs/carracing/`

| Folder | Model |
|---|---|
| `shared` | data and the VAE used by every model |
| `wm_cmaes`, `wm_cmaes_s1` | World Models, controller seeds 0 and 1 |
| `wtm_cmaes` | WTM, memory reads [z, E] (the rules' total effect) |
| `wtm_actmem` | WTM, memory reads [z, a] (the raw action) |
| `wtm_aux`, `wtm_aux_s1` | WTM [z, a] with an auxiliary MDN head, controller seeds 0 and 1 |
| `wtm_aux2` | WTM [z, a] with a stronger auxiliary head (`configs/world_theory_model_strong_aux.yaml`) |

## Changed environments

`SwapPedals`, `WeakGas`, `NoBrake`, `NoGas`, `FlipSteer`, `WeakSteer`, `LowGrip`, `SwapPedalsWeakSteer`
(environment id `CarRacingWM-<name>-v0`).
