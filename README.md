# World Models vs. World Theory Model on CarRacing with changed worlds

Code for the paper "World Theory Models for Reinforcement Learning". The agent is Vision (VAE) -> Memory (M) ->
Controller (C). World Models (WM) uses an MDN-RNN as M; the World Theory Model (WTM) replaces M with learned,
repairable rules. See PROGRESS.md for the current state and DEVIATIONS.md for differences from the official code.

## Where to run
Edit on the laptop, run on obsidian (see "WHERE THINGS RUN" in PROGRESS.md). On obsidian:

    cd ~/world_theory_models
    .venv/bin/python -m pytest tests/ -q

## Stages (one command each, run from the project root)

    python scripts/01_collect.py --seed 0                              # random-policy episodes
    python scripts/01_collect.py --seed 0 --normal-world               # standard-car episodes (for the WTM's theta)
    python scripts/02_train_vae.py --seed 0                            # VAE
    python scripts/03_encode.py --seed 0                               # frames -> mu, logvar (add --normal-world too)
    python scripts/04_train_memory.py --algo wm|wtm --seed 0           # memory model + speed probe
    python scripts/05_train_controller.py --algo wm|wtm --method ppo|cmaes --seed 0   # (not written yet)
    python scripts/06_evaluate.py --algo wm|wtm --seed 0               # (not written yet)
    python scripts/07_adapt.py --algo wm|wtm --change SwapPedals --seed 0             # (not written yet)
    python scripts/08_figures.py                                       # (not written yet)

Outputs go to `runs/<experiment>/<algo>/<seed>/`; data and the VAE shared by both algorithms go to
`runs/<experiment>/shared/<seed>/`. Logs go to `runs/logs/`. Every script prints timestamped progress and ends
its log with `DONE` or `FAILED: <reason>`.

## Folders
- `configs/` every size, count and learning rate.
- `envs/` CarRacingWM-v0, CarRacingWM-Random-v0 and one env per change.
- `algorithms/world_models/` faithful PyTorch port. `algorithms/world_theory_model/` ours.
  Each of the two folders is self-contained on purpose: it has its own copy of data.py, dream_env.py and the VAE,
  even where the copies are identical. There is no shared `common` folder.
- `references/WorldModelsExperiments/` the official code and trained weights (ground truth for the port).
