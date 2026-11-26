# World Theory Models

World Models (Ha & Schmidhuber, 2018) and the World Theory Model (WTM), learned from 64x64 pixels, in PyTorch.
Six tasks: CarRacing-v3 and five tasks of the DeepMind Control Suite. We compare the agents in the normal world, in
worlds that break during an episode, and while they adapt to the break.

## The three algorithms

Every agent is Vision (a VAE, 32 numbers per frame) -> Memory -> Controller (a linear map from [z, h] to the action,
trained with CMA-ES in the real environment). Vision and the kind of controller are the same for all three. Only the
memory differs.

| `--algo` | Memory | After the world breaks |
|---|---|---|
| `world_models` | MDN-RNN | fine-tunes all weights |
| `world_theory_model` | one learned rule per motor, with a setting and a link; predicts the next latent directly (`prediction: direct`) | repairs settings, links or rules, fine-tunes last |
| `world_theory_model_aux` | the same, plus auxiliary heads during training (t+1, t+5, t+10), and the memory reads the raw action | the same repairs |

Each folder in `algorithms/` is self-contained and shares no code with the others.

## The tasks and the altered worlds

| `--env` | Task | Motors | Altered worlds used for adaptation |
|---|---|---|---|
| `carracing` | CarRacing-v3 | 3 | SwapPedals, WeakGas |
| `cheetah_run` | cheetah-run | 6 | DisableHalf, WeakAll, SwapSides, FlipAll, HeavyGravity |
| `walker_walk` | walker-walk | 6 | DisableHalf, WeakAll, SwapHipKnee, FlipAll, HeavyGravity |
| `hopper_stand` | hopper-stand | 4 | DisableHalf, WeakAll, SwapSides, FlipAll, HeavyGravity |
| `finger_spin` | finger-spin | 2 | DisableHalf, WeakAll, SwapSides, FlipAll, HugeDamping |
| `reacher_easy` | reacher-easy | 2 | DisableHalf, WeakAll, SwapSides, FlipAll, HugeDamping |

DisableHalf: the first half of the motors does nothing. WeakAll: every motor at one fifth of its strength.
SwapSides: the motors' commands are crossed (on walker, hip and knee in both legs). FlipAll: every motor is reversed.
HeavyGravity: 3 times the gravity. HugeDamping: 20 times the joint damping. Each of these changes at least 60% of the
motion the same actions cause over 5 steps. Milder worlds (one motor disabled, weakened, crossed or reversed) are also
registered; see `envs/<env>/changed.py`.

Each environment has its own folder in `envs/`, its own configs in `configs/<env>/` and its results in `runs/<env>/`.
IDs: `<Prefix>-v0` (normal), `<Prefix>-Random-v0` (training worlds with random motor strength, damping and friction)
and `<Prefix>-<Change>-v0`.

## Install

    git lfs install
    git clone --recurse-submodules https://github.com/pmehrotra3/World-Theory-Models.git
    cd World-Theory-Models
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest tests/ -q

## Run, for one task (from the project root)

    E=cheetah_run
    python scripts/01_collect.py --env $E                  # random-policy episodes in the randomized worlds
    python scripts/01_collect.py --env $E --normal-world   # episodes in the normal world
    python scripts/02_train_vae.py --env $E
    python scripts/03_encode.py --env $E
    python scripts/03_encode.py --env $E --normal-world
    python scripts/04_train_memory.py --env $E --algo world_models          # and the two WTM algorithms
    python scripts/05_train_controller.py --env $E --algo world_models     # CMA-ES in the real environment
    python scripts/06_evaluate.py --env $E --algo world_models             # add --env-id CheetahRunWM-FlipAll-v0 for an altered world

After a change (each change needs its held-out data first):

    python scripts/01_collect.py --env $E --heldout-change FlipAll
    python scripts/03_encode.py --env $E --heldout-change FlipAll
    python scripts/07_adapt.py --env $E --algo world_theory_model --change FlipAll      # --relink-first: re-link edits first
    python scripts/11_matched_heldout.py --env $E --change FlipAll                       # the fair test of every adapted round

Retrain a controller in an altered world, starting from the trained one:

    python scripts/05_train_controller.py --env $E --algo world_models --change SwapSides --generations 10

Figures: `scripts/08_figures.py --env $E`, prediction examples: `scripts/09_prediction_examples.py`, the CarRacing
report: `scripts/10_report.py`.

## How adaptation is compared

After 60 steps of random actions in the normal world, the world changes in the middle of the episode. Both memories
adapt on the same real transitions (uniformly random actions, fixed seeds) after 0, 1, 5, 20, 50 and 100 steps and
after 1, 5 and 20 whole episodes. Each round may start again from the pre-change model or continue from the previous
round's model; the one with the lower error on the held-out last 20% of the transitions is kept. Both algorithms use the
same learning rates, the same 5% rule for keeping a fine-tune and the same clean targets (the latent means).
`11_matched_heldout.py` then tests every round on new episodes with the same kind of actions, together with a
baseline that predicts that nothing changes. The error is the squared error of the predicted latent mean, divided by
the typical one-step change, averaged over 10 open-loop steps.

## Folders

| Folder | Content |
|---|---|
| `algorithms/` | the three algorithms, each self-contained |
| `envs/` | one folder per task: normal, randomized and altered worlds |
| `configs/` | one folder per task: every size, count and learning rate |
| `scripts/` | the pipeline, in order |
| `tests/` | unit tests, and the check of the port against the official World Models weights |
| `references/` | the official World Models code (submodule) and the paper |
| `reports/` | the reports |
| `runs/` | data, trained models and results, one folder per task |
