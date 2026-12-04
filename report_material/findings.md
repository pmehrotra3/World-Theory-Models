# Findings in words (final, 2 December 2026)

## The question and the answer

Question: given identical experience of only the normal world, does a model with an explicit, editable theory of how
commands act (the World Theory Model, WTM) adapt to a changed world in fewer transitions than a monolithic network
(World Models) that fine-tunes its weights, and than five further monolithic rivals that fine-tune the same way?

Answer: yes, by a wide margin, on cheetah, finger, reacher and CarRacing; yes on hopper and walker once both memories
are trained with the same 10-step rollout loss (the single-step WTM memory loses there, because it is the weaker
predictor of the normal world to begin with). Numbers: 10-step open-loop prediction error on 20 fixed held-out episodes
of the changed world, in units of one normal-world step, mean of 3 adaptation repeats, "matched" held-out set (see
`tables.md` for the second set and every per-world number).

| task | n = 20: WTM vs World Models | worlds won at n = 20 | at n = 500 | worlds won at n = 500 |
|---|---|---|---|---|
| Cheetah | 4.36 vs 11.28 (−61%) | 10 / 10 | 2.26 vs 11.34 (−80%) | 9 / 10 |
| Finger | 1.91 vs 6.91 (−72%) | 10 / 10 | 3.28 vs 6.96 (−53%) | 8 / 10 |
| Reacher | 7.21 vs 27.91 (−74%) | 10 / 10 | 6.67 vs 28.21 (−76%) | 10 / 10 |
| CarRacing (7 main worlds; to n = 100) | 7.16 vs 8.75 (−18%) | 8 / 12 | 6.21 vs 9.05 (−31%) at n = 100 | 8 / 12 |
| Hopper, single-step memories | 11.25 vs 9.76 (+15%, a loss) | 3 / 10 | 8.01 vs 9.55 (−16%) | 5 / 10 |
| Hopper, multi-step memories (both) | 6.84 vs 8.95 (−24%) | 7 / 10 | 4.98 vs 8.98 (−45%) | 10 / 10 |
| Walker, single-step memories | 6.89 vs 5.28 (+31%, a loss) | 2 / 10 | 6.29 vs 5.20 (+21%, a loss) | 3 / 10 |
| Walker, multi-step memories (both) | 4.08 vs 5.21 (−22%) | 6 / 10 | 3.81 vs 5.27 (−28%) | 7 / 10 |

At n = 10,000 (20 whole episodes) the gap stays: cheetah 1.84 vs 10.78, finger 2.00 vs 6.92, reacher 5.81 vs 27.33,
hopper (multi-step) 4.48 vs 8.85, walker (multi-step) 3.79 vs 5.05.

## Why it works where it works

- A change of the world is a small edit of the theory: one motor re-linked, one gain set to −1 or 0.2, one offset, one
  setting moved. The search finds that edit from 5–50 transitions (steps-to-recover tables), where a network needs
  thousands or never gets there: in the strict setting the networks' fine-tuning rarely passes its own held-out check,
  and when it does it often over-fits a one-episode buffer.
- The theory is readable: in DisableHalf the kept edits say "unlink motors 0, 1, 2", which is exactly what was broken;
  in the car's SwapPedals the kept edit re-links the gas rule to the brake command and the brake rule to the gas; in
  StuckLeft the kept edit is a steering offset of about −0.55 (the steering stuck at full left is a constant push).
- The motor knobs (a gain, a reversal and an offset per motor, fitted like settings) carry the reversed, weakened and
  stuck worlds: cheetah FlipAll 2.9 with knobs against 18.9 without at n = 20, WeakAll 0.29 against 3.9; the same on
  finger, reacher and the car (SwapPedals 0.03 with knobs against 3.85 without at n = 20). They never hurt. Without
  them the WTM still beats World Models everywhere it does with them (cheetah 6.55 vs 11.28 at n = 20, finger 3.38 vs
  6.91, reacher 10.95 vs 27.91, car 7.63 vs 8.75).
- The result replicated: the whole cheetah adaptation and fair test were also run on a second machine (the same
  trained memories, independent exploration random numbers and test episodes) and gave the same shape (3.9 vs 10.7 at
  n = 20, 9 of 10 worlds).

## The five further rivals (same latents, same training recipe, same fine-tuning rule, 3 repeats)

DreamerV3-style, TD-MPC2-style and RIM-style compact re-implementations, and the official DreamerV3 RSSM and official
TD-MPC2 dynamics, each in its own folder under `algorithms/`, each adapting by fine-tuning under World Models' rule.
None adapts quickly. At n = 20 on the matched set the best rival is: cheetah RIM-style 12.62 (WTM 4.36), finger
RIM-style 5.35 (WTM 1.91), reacher RIM-style 16.41 (WTM 7.21), hopper TD-MPC2 official 11.28 (multi-step WTM 6.84),
walker RIM-style 5.86 (multi-step WTM 4.08), CarRacing TD-MPC2-style 7.63 (WTM 7.16). Fine-tuning usually makes the
rivals worse first (finger TD-MPC2-style 8.88 → 28.13 at n = 20; cheetah TD-MPC2 official 12.68 → 22.70 at n = 5) and
only the compact Dreamer and TD-MPC2 models recover with whole episodes (cheetah 4.6 and 4.6 at n = 10,000, against the
WTM's 1.84 and World Models' 10.78). RIM-style barely moves. The one rival that is level with the WTM is the compact
TD-MPC2-style model on CarRacing, and only on the mean: it starts from the best normal-world car memory (5.46 at n = 0
against the WTM's 7.05) and its fine-tuning gains nothing (6.12 at n = 100, after a detour to 11.80 at n = 5), while the
WTM repairs the worlds that are edits (SwapPedals 0.04 vs 0.72, NoGas 0.76 vs 2.22, NoSteer 1.17 vs 1.32) and loses the
stuck worlds (below). Every rival's numbers at every n are in `tables.md` and on the results page.

## Hopper and walker: the loss, its cause and its fix

The single-step WTM memories of hopper and walker are poor 10-step predictors before any change (base-model check:
hopper 12.34 against World Models' 7.63 on the normal world itself; walker 11.32 against 5.61), although their 1-step
predictions are the better ones (hopper 2.71 vs 6.14; walker 3.11 vs 3.63). Their held-out training loss rose after
step 1,500: the memory over-fitted the normal world and drifts over 10 steps. Early stopping (the checkpoint with the
lowest held-out loss) helps but does not close the gap (hopper 10.64, walker 8.37 at n = 0); a shared settings table
helps a little; an L2 penalty and a slower learning rate do not. Training BOTH memories with a 10-step open-loop
rollout loss, selected on the normal world only, does close it (hopper 6.23 vs 6.55, walker 5.72 vs 5.78 on the normal
world) and with those memories the claim holds there too: hopper 6.84 vs 8.95 at n = 20 and 4.98 vs 8.98 at n = 500
(10 of 10 worlds); walker 4.08 vs 5.21 and 3.81 vs 5.27 (7 of 10). The repair settings were not the problem: none of the
repair variants (no fine-tune, 5% gate, 20-transition minimum) moved hopper's single-step mean by more than 0.2.

The honest statement is: with the memory the other four tasks use, the WTM loses on hopper and walker; the loss is in
the base model, not in the theory or the search; a training loss that both models get fixes it. All four memories'
results are reported (rows "WTM (search + knobs)", "World Models", "WTM (multi-step memory)" and "World Models
(multi-step memory)"; the early-stopped WTM memory is also shown).

## CarRacing: drastic worlds, bounded edits and the honest losses

The car has 12 changed worlds; 7 are the main ones (pedals crossed, gas dead, steering reversed, steering stuck right or
left, gas stuck on, steering dead) and 5 subtle ones are in the per-world tables only. Every episode has its own random
track. The transitions after the change and the 20 fixed test episodes use the official World Models data-collection
controller (a random linear policy re-drawn each episode), the same policy that made the training data; with uniformly
random pedals the car only crawled and "predict no change" passed the test.

Where the change is an edit of the theory the WTM repairs it from 20 transitions and World Models does not (n = 20,
matched): SwapPedals 0.03 vs 6.08, SwapPedalsWeakSteer 0.03 vs 6.57, NoGas 2.99 vs 7.39 (0.76 vs 7.77 at n = 100),
FlipSteer 3.29 vs 6.64, NoSteer 1.39 vs 3.11, WeakGas 1.68 vs 5.04, WeakSteer 1.61 vs 4.22. Where the car leaves the
track both models fail together and the WTM is not better: AlwaysGas 16.96 vs 12.61 (15.80 vs 12.30 at n = 100),
StuckRight 12.96 vs 12.76, StuckLeft 12.49 vs 12.63 (9.73 vs 12.63 at n = 100, the one stuck world the offset knob
does repair), NoBrake 17.81 vs 12.70 (12.60 vs 12.16 at n = 100), LowGrip 13.44 vs 12.32. In these worlds the stuck
steering or the stuck gas drives the car off the road within a few steps of every test start, and both memories must
predict frames of grass and sky that the training data (a car on the road) never showed; the error is then about the
error of "nothing changes" for both, whatever edit the theory kept. The AlwaysGas repeats show the edits there are
sometimes worse than no edit (14.3 at n = 0; 17.1, 14.3 and 19.5 at n = 20).

The car needed three guards on the search, all added on 2 December after edits fitted on one track predicted changes a
hundred times too large on other tracks: bounded fits (settings within ±1.5, gains within ±3, offsets within ±1,
per-command ranges so a pedal is weak or dead but never reversed), a rollout guard (a kept edit must not raise the
10-step open-loop error along the buffer above twice its value before the edit) and a training-world check (a kept edit
must stay sane on 8 training-world episodes). With them no kept edit of the final run blew up at n ≥ 20; one repeat of
StuckLeft kept a fine-tune at n = 5 (five transitions, held-out part one transition) that sent its error from 10.5 to
77.6, and the settings edit at n = 20 replaced it (9.0). The n = 5 car column is therefore noisy and the claims above
are made at n = 20 and n = 100. All of this is in `hyperparameters.md`.

## Other places where the theory falls short

1. **Before any data (n = 0).** The WTM commits to its rules; the mixture network hedges. On finger (8.34 vs 6.90) and
   the single-step hopper and walker memories the WTM starts worse. A hedged start (every motor gain 0.5 until data
   arrives) removes most of the gap at no data cost: cheetah 9.5 (was 11.3; World Models 11.3), hopper 9.6 (was 12.3),
   finger 6.9 (was 8.3). It helps big changes and hurts small ones, and changes nothing from n = 1 on.
2. **Late fine-tuning can undo a correct repair.** Finger Disable0: 0.59 at n = 20, 7.0 at n = 500, 0.7 at n = 10,000;
   cheetah WeakAll and HeavyGravity show the same shape. The fine-tune is accepted on the last 20% of a correlated
   buffer. The no-fine-tune ablation and the held-out-gate sweep (0 / 2 / 5 / 10%) tested the two obvious remedies:
   neither fixes it without costing more elsewhere (below). The car's rollout guard and training-world check are the
   remedy that did work there; they were not re-run on the MuJoCo tasks.
3. **Gravity and friction.** No one-number edit exists for them in a theory that has only motor rules and a
   two-number background setting; both models fall back to fine-tuning there, and the WTM's advantage shrinks
   (cheetah HeavyGravity 20.5 vs 21.3 at n = 20; walker LowFriction and Swap03 are the worlds the multi-step WTM
   loses).

## What the sensitivity and ablation runs showed (cheetah unless noted; one repeat per variant; `tables.md`)

- **The held-out gate hardly matters.** With the acceptance gate at 0%, 2% (the setting used) or 5%, the mean error is
  the same to within 0.1 at every n (3.89 / 3.89 / 3.82 at n = 20 over all ten worlds); at 10% it is within 0.1 of the
  main run as well. The variant runs share the exploration seed of the main run's first repeat, so where the per-world
  numbers are identical to the last digit the gate never changed a single accept-or-reject decision. The result is not
  tuned to this number.
- **Fine-tuning helps on average, even though it hurts in a few worlds.** Without it the error is 3.66 vs 2.70 at
  n = 100 and 3.19 vs 1.87 at n = 10,000.
- **Requiring 20 transitions before an edit destroys the early advantage** (10.8 vs 4.1 at n = 20) and gains nothing
  later (2.31 vs 2.32 at n = 500). The 2-transition minimum is right for the MuJoCo tasks; the car uses 10 because its
  edits fitted on 4 transitions ran away.
- **Every edit kind earns its place.** Without re-link: 5.05 vs 4.12 at n = 20. Without the settings edit: 7.31 vs 3.89
  at n = 20 (it is the first thing that works with very little data). Without the knobs (3 repeats, every task): see
  above.
- **Hopper is not a repair-settings problem.** None of the variants moves hopper's single-step mean by more than 0.2 at
  any n; the multi-step memory does (above).

## How good each model was before anything changed

The normal-world check was run for every trained memory in one pass (all models on the same 20 new normal-world
episodes; `tables.md`, "Base-model check, every model"; `csv/<task>/base_check_all/`). 10-step error, matched set:

| task | WTM | World Models | DreamerV3-style | TD-MPC2-style | RIM-style | DreamerV3 official | TD-MPC2 official | nothing changes |
|---|---|---|---|---|---|---|---|---|
| Cheetah | **1.83** | 2.12 | 3.31 | 3.43 | 10.63 | 4.49 | 11.72 | 18.47 |
| Finger | **3.26** | 4.95 | 4.75 | 4.09 | 6.57 | 4.94 | 6.30 | 7.58 |
| Reacher | **8.03** | 17.98 | 15.22 | 11.21 | 16.91 | 18.50 | 17.49 | 21.38 |
| CarRacing | **3.49** | 5.52 | 4.89 | 3.89 | 4.59 | 4.78 | 6.90 | 8.58 |
| Hopper | 11.49 | **7.07** | 9.34 | 8.76 | 10.80 | 9.33 | 11.63 | 14.80 |
| Walker | 11.03 | **5.50** | 8.73 | 9.69 | 8.57 | 9.54 | 10.18 | 10.69 |
| Hopper, multi-step memories | **5.58** | 5.98 | | | | | | |
| Walker, multi-step memories | **5.57** | 5.70 | | | | | | |

So on cheetah, finger, reacher and the car the WTM is already the best predictor of the world it was trained on, and
the adaptation results above start from that; on hopper and walker its single-step memory is the worst of the eight,
which is the loss explained in the previous section, and the multi-step memory is the best. The rivals' memories sit
between the two main ones everywhere except RIM-style and the official TD-MPC2 dynamics, which are the weakest base
models on four tasks. (The numbers here were measured on the lab server in one pass and differ by a few percent from the
CHTC base check of the two main memories in the previous section, because the two machines render slightly different
test episodes; the ordering is the same.)

## The baselines, honestly

World Models in the strict setting barely adapts at all: in most worlds its error after 10,000 transitions equals its
error before any data, because the fine-tune rarely passes the held-out check (the same protocol under which the
randomised-world World Models adapted well). In the second-machine run of cheetah the same World Model memory did
adapt (2.4 at n = 10,000 against 10.8 on CHTC, where its fine-tunes failed the held-out check): its adaptation is
fragile and depends on the exploration it happens to get. Both runs are reported. The five further
rivals adapt no faster, and the compact Dreamer and TD-MPC2 models need whole episodes to get below their start. Every
rival starts from its own memory, so their n = 0 errors differ from World Models'; the comparison that matters is how
far each gets from its own start with the same transitions.

## What the pictures show (`figures/rounds/`, and the results page)

Each filmstrip replays one held-out episode of a changed world to a start frame, then holds one motor at full command
for 60 steps (all motors for the massive and background changes; a pedal or the steering for the car). The top row is
what really happened; below it each model's own 60-step imagination from the start frame, decoded to pixels, before
any data (n = 0), after 20 transitions and after 500 (car: 100). Cheetah Swap03 and finger Swap01 are the clear cases:
at n = 20 the World Model still moves the wrong joint for all 60 steps while the WTM's row matches the real one. In the
car's SwapPedals the WTM at n = 0 imagines the car driving off and at n = 20 has learned that the pedal no longer moves
it, exactly like the real still car; the World Model keeps driving forward. Every car strip uses one and the same
held-out episode for every row (fixed seed); neither model can know the road beyond the visible start frame, so a wrong
curve far ahead is not a motor-rule error (the fair test scores the next 10 steps of motion, which the start frame does
determine). Reacher Flip0 shows the limit of a 60-step picture: the WTM gets the first 10–20 steps right and then
drifts, as both models do. The hopper and walker strips show the single-step memories (the losing pair): both models'
imagined bodies fold over within 10 steps and stay wrong.

## What the evidence rests on

1,668 adaptation runs on the UW CHTC pool feed the final tables: cheetah 240, walker 330, hopper 330, finger 240,
reacher 240 (8 models, with the two multi-step memories and the early-stopped WTM memory on hopper and walker, 10
worlds, 3 repeats) and CarRacing 288 (8 models, 12 worlds, 3 repeats), scored by 62 fair tests (one per world, every
model on the same 20 fixed episodes). Added to that: the cheetah replicate on the lab server (20 runs, 2 fair tests),
and 200 adaptation runs with 20 fair tests for the sweeps and ablations. Fixed held-out episodes shared by every model;
one error unit per task; the same budgets and the same acceptance rule for every fine-tuning model; no changed or
randomised world in training for any model. Every number in this file and on the results page is read from the CSVs in
`csv/` by `scripts/12_report_data.py`; nothing is typed in by hand.

## Motion against looks: the probe scores (added 4 December, after the main study)

The filmstrips raised a question the latent error cannot answer: in walker Disable0 the WTM at n = 20 holds the dead
motor still like the real world while World Models lifts the leg, yet the latent number prefers World Models. The
latent error mixes the pose with the appearance of the frame. So the same adapted memories were scored again on the
same held-out episodes two more ways (`probe_tables.md`, `probe_data.json`, `csv/<task>/motion_normal/`,
`scripts/14_motion_score.py`, run as one CHTC job per world): a **pose** score (a read-out network from code to
MuJoCo joint angles, fit once on normal-world frames and frozen, the same for every model; root-mean-square error in
radians against the recorded pose) and a **pixel** score (the decoded prediction against the shared VAE's own
reconstruction of the real frame, which removes the VAE's limits, identical for both models). Matched set, n = 20,
WTM vs World Models:

| task | latent (10 steps) | pose, radians | pixel vs reconstruction (x1000) |
|---|---|---|---|
| Cheetah | **4.86** vs 12.00 | **0.069** vs 0.129 (10/10) | **0.59** vs 1.44 (8/10) |
| Finger | **1.93** vs 6.95 | **0.230** vs 0.686 (10/10) | **0.60** vs 5.00 (10/10) |
| Reacher | **7.23** vs 27.80 | **0.260** vs 0.419 (9/10; shoulder only) | **0.36** vs 1.53 (9/10) |
| CarRacing (12 worlds) | **6.97** vs 8.38 | no readable pose | 1.32 vs **1.00** (5/12); n = 100: **1.01** vs 1.02 (7/12) |
| Hopper, single-step | 11.47 vs **10.00** | **0.588** vs 0.670 (6/10) | **0.89** vs 1.15 (6/10) |
| Walker, single-step | 6.98 vs **5.35** | **0.535** vs 0.647 (6/10) | **5.41** vs 7.49 (6/10) |
| Hopper, multi-step | **7.05** vs 9.20 | **0.543** vs 0.610 (10/10) | **0.79** vs 1.15 (8/10) |
| Walker, multi-step | **4.14** vs 5.27 | **0.505** vs 0.647 (7/10) | **5.12** vs 7.44 (7/10) |

Where the latent score prefers World Models (hopper and walker with the single-step memories) the pose and the pixel
scores prefer the WTM: the latent number charged the WTM for drift in the appearance dimensions of the code, not for
a wrong motion. On the car the pixel score splits the way the latent one does per world (the WTM wins the pedal and
steering edits, SwapPedals 0.00 vs 0.27, and loses the off-road worlds), but its mean over the 12 worlds favours World
Models at n = 20 because NoBrake dominates (7.2 vs 4.5). The read-out explains 85-99% of every joint used on cheetah,
finger and hopper (floors 0.05, 0.13 and 0.45 rad), 73-96% on walker (0.37 rad), only the shoulder on the reacher
(its sine and cosine; 0.24 rad), and nothing on the car. The latent numbers here differ by a few percent from the main
tables because the held-out episodes were collected again on the pool's machines (chaotic divergence after contacts);
every model is scored on the same new episodes. The strips in `figures/probe/` carry the VAE reconstruction as row 2.
This scoring was added after the pictures raised the question and is reported next to the fair test, not instead of it.
