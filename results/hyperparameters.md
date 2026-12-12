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
| Minimum transitions | 2 for settings, re-link and new rule; 5 for fine-tune (CarRacing: 10 for settings, re-link and new rule, so the held-out part has at least 2 transitions) | NEO-T used 1 for re-link, which picked wrong edits; **the strict20 variant raises these to 20**; the car's 10 came after edits fitted on 4 transitions ran away on test episodes |
| Settings fit | 100 Adam steps at 0.05 on one row of the settings table | NEO-T code |
| Motor knobs | one gain per motor and one common gain, fit like a setting; a discrete reversal; a re-link resets the gain to 1 | added 30 Nov after the state-based NEO-T; **the no-knobs variant switches them off** |
| New rule | the code of a spare slot trained for 100 steps at 0.01, then its setting | NEO-T code |
| Fine-tune (both models) | 200 steps at the best of {1e-5, 1e-4, 3e-4, 1e-3}, fitted on the first 80% of the buffer and kept if the last 20% improves ≥ 5% | the same budget and rule for World Models' only edit; **the no-fine-tune variant drops this stage**. The one kept edit of the final car run that blew up (StuckLeft, one repeat, n = 5: 10.5 → 77.6, replaced at n = 20) was a fine-tune accepted on five transitions whose held-out part was one transition |
| Continue from the previous round | both models may start from the previous round's adapted model if its held-out error is lower | same for both |
| Spare rules at repair | one per motor | so every motor can get a new rule |
| Hedged start (test only) | every motor gain 0.5 before any data | tested at n = 0 only (`prior05`) |
| Early stopping (retrains, 2 Dec) | the checkpoint with the lowest held-out loss is kept (`--keep-best`, checked every 250 steps) | the WTM's held-out loss rose after step 1,500 on hopper and walker; applied to every memory trained from then on |
| Multi-step loss (retrains, 2 Dec) | 10-step open-loop rollout loss, weight 1, 8 start frames per batch, for BOTH memories on hopper and walker (`stages/*_ms.yaml`) | against the 10-step drift of the base-model check; selected on the normal world only |
| Offset knob (2 Dec, CarRacing) | one offset per motor added after the gain (command' = gain x command + offset), fitted like a gain by the settings stage, reset to 0 by a re-link (`motor_offsets`) | a command stuck at some value (the steering stuck full right) becomes a one-number edit |
| Fit bounds (2 Dec, CarRacing) | settings within +-1.5, gains within +-3, offsets within +-1 | settings fitted from four transitions ran away on the car |
| Per-command ranges (2 Dec, CarRacing) | steer in [-1, 1], gas and brake in [0, 1]: a pedal's gain stays in [0, 3] and its offset in [0, 1] (weak or dead, never reversed), the re-link never reverses a pedal, and the command after the knobs is clipped to its range as the simulator does | a negative gas gain fed the rules values they had never seen and the rollouts ran away |
| Rollout guard (2 Dec, CarRacing) | a kept edit must not raise the open-loop rollout error on the buffer above twice its value before the edit (`rollout_guard`, factor 2); since the sixth car run the rollouts are 10 steps long and start every 10 frames along the whole buffer, as the fair test measures (before: one 20-step rollout from the first frame) | bounded edits still passed the one-step held-out check and blew up open loop |
| Training-world check (2 Dec, CarRacing, sixth run) | a kept edit must keep the one-step error on 8 training-world episodes below 3 times the larger of the model's own error there and its error on the changed-world buffer (`normal_guard`, factor 3) | edits fitted on one track passed the held-out part of that track and predicted changes a hundred times too large on other tracks (one repeat's held-out error went from 0.5 to 311); a real repair makes the theory about as wrong on the old world as the change made it on the new one, never absurd. Every edit of the final car run passed it |
| Shared settings table (retrains, 2 Dec) | one settings row for every training episode instead of one per episode (`shared_theta`) | all training episodes are the same world, so a per-episode table only memorises episodes |

## Rounds, repeats and the fair test

| Setting | Value | How chosen |
|---|---|---|
| Rounds | n = 0, 1, 5, 20, 50, 100 transitions of random exploration, then 1, 5 and 20 whole random episodes (≈ 500, 2,500, 10,000); CarRacing stops at 100 | fixed before the runs; the same episode seeds for both models |
| Repeats | 3 per model and world (different exploration random numbers); cheetah also a second training run on another machine | the report's bands and spread tables |
| Fair test | 20 fixed episodes per changed world (seeds 950,000+), 10-step open-loop rollouts from every 50th frame, mean over episodes and starts; a second score on the adaptation held-out set | one measure for every model, independent of each model's own loss |
| Worlds | 10 per task: 5 one-motor changes (dead, weak, swapped, reversed, background) and 5 massive ones (half the motors dead, all weak, sides swapped, all reversed, gravity or damping); CarRacing: 7 main worlds (pedals crossed, gas dead, steering reversed, steering stuck right or left, gas stuck on, steering dead) plus 5 subtle ones in the appendix | the user's requirement that massive, visible changes be included |
| CarRacing exploration and test episodes | the transitions after the change and the fair test's 20 matched episodes use the official World Models data-collection controller (a random linear policy, re-drawn each episode; `algorithms/world_models/random_policy.py`), the same policy that made the training data | with uniformly random pedals the car only crawls and "nothing changes" passes the test; a hand-made "driving" policy was tried and dropped for the official one; the MuJoCo tasks keep uniformly random actions |

## The baselines (added 1 December; `configs/<task>/baselines.yaml`; one folder per model under `algorithms/`)

Every baseline sees the same 32 VAE latents and actions, trains with the same recipe as the two main memories (4,000
Adam steps, 100 episodes per batch, learning rate 0.001 unless stated, gradient values clipped to [-1, 1], early
stopping on the held-out loss), and adapts by fine-tuning under World Models' rule (same learning-rate menu, same
held-out acceptance). Its training loss is the squared error of the next latent mean in the common unit plus its own
term.

| Baseline | What it is | Sizes and own term |
|---|---|---|
| DreamerV3-style | compact RSSM (GRU memory, categorical stochastic state), as in the NEO-T paper | 256-unit GRU, 16 x 16 classes, 1% uniform mix; KL with balancing 0.5 / 0.1 and free bits 1 nat |
| TD-MPC2-style | compact latent dynamics with a SimNorm state and a GRU memory, as in the NEO-T paper | 128-number state (groups of 8), 256-unit GRU; consistency term (predicted vs stop-gradient encoded next state), weight 1 |
| RIM-style | recurrent independent mechanisms: modules chosen by input attention, as in the NEO-T paper | 6 modules of 64, 3 active per step, 64-number tokens, 4 heads; no extra term |
| official DreamerV3 | the RSSM of the NM512 PyTorch port (its GRU cell, learned initial state, unimix, KL balancing, free bits), with the port's vector encoder/decoder style | 256-unit memory and hidden layers, 32 x 32 classes; decoder loss in the common unit instead of symlog MSE |
| official TD-MPC2 | the encoder and latent dynamics of nicklashansen/tdmpc2 (its layers, SimNorm, initialisation, multi-step consistency), plus a read-out to the next latent since TD-MPC2 has no decoder; no memory across steps | latent 512, MLP 512, encoder 256, SimNorm 8; consistency over 3 steps, rho 0.5, coefficient 20; learning rate 0.0003 (the authors') |


## Probe scores (post hoc, added 4 December after the filmstrips raised the question; `scripts/14_motion_score.py`)

| Setting | Value | How chosen |
|---|---|---|
| Episodes and rollouts | the fair test's own held-out episodes (matched set: seeds 950000+, same policy; official set: the recorded held-out episodes replayed by seed and actions), the same starts, horizon 30, real past, real actions | the three scores must be computed on exactly the predictions the fair test scores |
| Pose read-out | one network per task, 32 → 256 → 256 → state size (ReLU), standardised inputs and outputs, Adam 1e-3, 8 passes over 200,000 normal-world training frames, then frozen; the same network for every model | a linear read-out explained only about half of the joint angles; the network reaches R² 0.93–0.99 on held-out normal frames for height, hips and knees |
| Pose numbers used | the joint positions whose held-out R² is ≥ 0.5; the body's position along the track (`rootx`) is excluded (the camera follows the body, so no frame shows it) | the read-out must not add noise of its own; its remaining error on the real frame's code is reported as the floor |
| Pose score | root-mean-square error of the read-out pose against MuJoCo's recorded joint positions, in radians (height in metres), at 1 step and over steps 1–10 | the state's own units, readable without a scale |
| Pixel score | mean squared error of the decoded prediction (shared VAE decoder) against the shared VAE's reconstruction of the real frame, pixels in [0, 1]; also against the real frame; steps 1–10 | against the reconstruction the VAE's own limits (identical for both models) drop out; the VAE's reconstruction error is reported as the floor |
| Latent score | the fair test's error, recomputed | so the three scores sit on the same rows |
