# Configs

One folder per task. In each:

| File | What it holds |
|---|---|
| `experiment.yaml` | the task: environment id, data collection, the changed worlds, the adaptation rounds, the fair test |
| `world_models.yaml` | the MDN-RNN (the official World Models sizes and training recipe) and its fine-tuning |
| `world_theory_model.yaml` | the World Theory Model: its sizes, training recipe and the repair (the search over theory edits); the car's file also holds the fit bounds (`theta_bound`, gain and offset ranges, `command_low` / `command_high`), the rollout guard (`rollout_guard*`) and the training-world check (`normal_guard*`) |
| `baselines.yaml` | the five rivals (one folder each under `algorithms/`): the shared recipe plus one section per model |
| `stages/` | the variants of the ablation, sensitivity and retraining runs (below) |

## The variants in `stages/`

| File | What changes | Where it was run |
|---|---|---|
| `world_theory_model_noknobs.yaml` | the motor knobs off | every task (the "no knobs" rows) |
| `world_theory_model_hold00/05/10.yaml` | held-out gate 0%, 5%, 10% instead of 2% | cheetah (hold05 also hopper) |
| `world_theory_model_nofinetune.yaml` | no fine-tune edit | cheetah, hopper |
| `world_theory_model_norelink.yaml`, `_nosettings.yaml` | no re-link edit; no settings edit | cheetah |
| `world_theory_model_strict20.yaml`, `_strict20_hold05.yaml` | every edit needs 20 transitions (and a 5% gate) | cheetah, hopper, finger |
| `world_theory_model_prior05.yaml`, `experiment_n0.yaml` | the hedged start (every gain 0.5) at n = 0 only | cheetah, hopper, finger |
| `world_theory_model_wd.yaml`, `_slow.yaml` | training with an L2 penalty; a third of the learning rate and twice the steps | hopper, walker (retrains; both worse than plain early stopping) |
| `world_theory_model_ms.yaml`, `world_models_ms.yaml` | training with the 10-step rollout loss, for both memories | hopper, walker |
| `world_theory_model_shared.yaml`, `_ms_shared.yaml` | one settings table shared by every training episode (alone, and with the rollout loss) | hopper, walker |

The results of these runs are in `report_material/tables.md` (sensitivity and ablation section, base-model check) and the
settings are explained in `report_material/hyperparameters.md`.
