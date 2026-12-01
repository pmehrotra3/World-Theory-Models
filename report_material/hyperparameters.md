# Settings used, and how each was chosen

All values are in the config files (`configs/<task>/experiment.yaml`, `world_theory_model.yaml`, `world_models.yaml`); the
stage files under `configs/<task>/stages/` hold the ablation and sensitivity variants.

## Data and vision (identical for both models)

| Setting | Value | How chosen |
|---|---|---|
| Training episodes | 1,000 per task, normal world only, random policy, 500 frames (CarRacing: 1,000) | the strict setting agreed on 30 Nov: no randomised or changed worlds in training |
| Held-out share | the last 5% of the training episodes (held-out loss during training) | same as the earlier randomised-world runs |
| VAE | 64×64 frames → 32 latents, the task's existing VAE (trained earlier on the task's frames) | kept; appearance does not change with the physics |
| Error unit | the standard deviation of the one-step latent change in the training data | makes errors comparable across tasks |

## Memory training (identical for both models)

| Setting | Value | How chosen |
|---|---|---|
| Steps / batch / learning rate | 4,000 Adam steps, 100 episodes per batch, 1e-3 | the official World Models recipe (`rnn_train.py`); unchanged |
| Gradient clipping | each gradient value clipped to [-1, 1] | official recipe |
| MDN-RNN | 256 LSTM units, 5 Gaussians, temperature 1 | official recipe |
| World Theory Model | 256 LSTM units; 6 rule codes + 2 spare (16 numbers each); 2 settings per rule and for the background; action, background and mixing networks of 256 hidden units | ported from the NEO-T code; only the number of motors changes per task |
| Settings penalty | 0.001 | NEO-T code |

## Repair of the World Theory Model (the search)

| Setting | Value | How chosen |
|---|---|---|
| Edit order | settings → re-link → new rule → fine-tune | NEO-T's Algorithm 1 |
| Accepting an edit | it must remove ≥ 10% of the remaining excess error (α) and ≥ 5% of the original excess (β) | NEO-T code (Eq. 14) |
| Held-out gate | the last 20% of the buffer is never fitted; an edit is kept only if its error there drops by ≥ 2% | added after over-fitting of 5–20 transitions was seen; **the sensitivity variable (0 / 2 / 5 / 10%)** |
| Minimum transitions | 2 for settings, re-link and new rule; 5 for fine-tune | NEO-T used 1 for re-link, which picked wrong edits; **the strict20 variant raises these to 20** |
| Settings fit | 100 Adam steps at 0.05 on one row of the settings table | NEO-T code |
| Motor knobs | one gain per motor and one common gain, fit like a setting; a discrete reversal; a re-link resets the gain to 1 | added 30 Nov after the state-based NEO-T; **the no-knobs variant switches them off** |
| New rule | the code of a spare slot trained for 100 steps at 0.01, then its setting | NEO-T code |
| Fine-tune (both models) | 200 steps at the best of {1e-5, 1e-4, 3e-4, 1e-3}, fitted on the first 80% of the buffer and kept if the last 20% improves ≥ 5% | the same budget and rule for World Models' only edit; **the no-fine-tune variant drops this stage** |
| Continue from the previous round | both models may start from the previous round's adapted model if its held-out error is lower | same for both |
| Spare rules at repair | one per motor | so every motor can get a new rule |
| Hedged start (test only) | every motor gain 0.5 before any data | tested at n = 0 only (`prior05`) |

## Rounds, repeats and the fair test

| Setting | Value | How chosen |
|---|---|---|
| Rounds | n = 0, 1, 5, 20, 50, 100 transitions of random exploration, then 1, 5 and 20 whole random episodes (≈ 500, 2,500, 10,000); CarRacing stops at 100 | fixed before the runs; the same episode seeds for both models |
| Repeats | 3 per model and world (different exploration random numbers); cheetah also a second training run on another machine | the report's bands and spread tables |
| Fair test | 20 fixed episodes per changed world (seeds 950,000+), 10-step open-loop rollouts from every 10th frame, mean over episodes and starts; a second score on the adaptation held-out set | one measure for every model, independent of each model's own loss |
| Worlds | 10 per task: 5 one-motor changes (dead, weak, swapped, reversed, background) and 5 massive ones (half the motors dead, all weak, sides swapped, all reversed, gravity or damping); CarRacing its 8 pedal/steering/grip changes | the user's requirement that massive changes be included |
