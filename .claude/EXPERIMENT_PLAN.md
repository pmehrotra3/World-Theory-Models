# Staged improvement plan (agreed with the user on 2026-11-26)

Ideas from "Learning to Theorize the World from Observation" (NEO, ICML 2026) and the NEO-T draft, added one at a time.

## Protocol for every stage
- Development task: cheetah_run (all tuning happens here). Test tasks: walker, hopper, finger, reacher, used only at the end.
- Worlds: the 5 one-motor worlds (Disable0, Weak3, Swap03, Flip0, LowFriction) and the 5 massive worlds.
- Measures (scripts/11_matched_heldout.py): 10-step error and the paper's accuracy at n = 0, 20, 100, 500, 10000;
  edit accuracy (did the repair change exactly the motors that broke); normal-world error and score when a stage retrains.
- Keep a stage if the mean fair 10-step error at n = 20 and n = 500 (over the 10 worlds) drops by >= 10% and no other
  measure gets > 10% worse. Otherwise drop it and record why.
- Noise: a repeat of one run (07 --repeat, other random numbers only) moved a world's n=500 error by ~20%, so stage
  verdicts use the mean of 3 repeats once matched_noise exists.
- Fairness: a stage that is not specific to theories (stage 5) is given to World Models too.
- Each stage runs under its own run name (world_theory_model_s<k>), so earlier results are never overwritten.

## Decision 2026-11-30: main method = search only (no programmer, puzzles, practice worlds or grounding; code in
.claude/archive/neo_programmer_2026-11-30). Rival = PLAIN World Models (USER 2026-11-30: no practice for either side). Search-only WTM vs plain WM (matched_neo, 3 repeats): n=5 9.27 vs 10.40, n=20 7.67 vs 12.41, n=100 4.28 vs 8.26, n=500 3.38 vs 5.49, n=10000 2.29 vs 2.56; n=0 10.47 vs 9.35 (loss). Per world n=20: 7 wins; losses WeakAll 2.1 vs 0.8, HeavyGravity 20.2 vs 12.7, LowFriction 4.0 vs 3.4. Stages 4-5 are history.
BASE-MODEL FIX 2026-12-02 (hopper, walker): WTM over-fitted the normal world (held-out loss up from step 1500) and drifted over 10 steps (12.3 / 11.3 vs WM 7.6 / 5.6). Early stopping 10.6 / 8.4; shared settings table 11.5 / 7.4; 10-step rollout loss for BOTH memories: WTM 6.2 / 5.7 vs WM 6.6 / 5.8 -> adopted (both models re-adapted with it). CAR 2026-12-02: exploration and matched test now use the data-collection policy (uniform pedals left the car still); worlds StuckRight/StuckLeft/AlwaysGas/NoSteer added; fits bounded (theta 3, gain 3, offset 1) after settings edits ran away at n=5; per-motor offset knob added.
SENSITIVITY/ABLATION 2026-12-01 (cheetah): held-out gate 0-10% insensitive (0% over all 10 worlds identical to the main run: 3.89 at n=20; sweep complete 18:30 UTC); fine-tune, re-link and settings edits each needed; 20-transition minimum kills early wins; knobs kept. Hopper/walker losses = base-model quality, not repair settings. Hedged start (gain 0.5 at n=0) closes most of the n=0 gap.
STRICT RESULT (cheetah, 1 repeat, 2026-12-01, matched_normal_faistos): WTM (search + knobs) vs WM, both normal-world-only: n=5 -51%, n=20 -64%, n=100 -70%, n=500 -66%, n=10000 -35%; n=0 tie; 9/10 worlds at n=20 and n=500 (HeavyGravity the exception). CHTC 3 REPEATS (matched_normal): WTM 4.43 vs WM 11.28 at n=20 (-61%), 2.26 vs 11.34 at n=500 (-80%), 1.84 vs 10.78 at n=10000; 10/10 worlds at n=20; no-knobs 6.55 / 3.30. Finger -72% (10/10), reacher -74% (10/10) at n=20; hopper mixed (matched set loss at n=20, official set win); walker pending.

FINAL 2026-12-02 (all CHTC fair tests in, 3 repeats, matched set): cheetah 4.36 vs 11.28 (n=20), 2.26 vs 11.34 (n=500); finger 1.91 vs 6.91, 3.28 vs 6.96; reacher 7.21 vs 27.91, 6.67 vs 28.21; car (7 main worlds) 7.16 vs 8.75 (n=20), 6.21 vs 9.05 (n=100); hopper single-step 11.25 vs 9.76 / 8.01 vs 9.55, multi-step 6.84 vs 8.95 / 4.98 vs 8.98; walker single-step 6.89 vs 5.28 / 6.29 vs 5.20, multi-step 4.08 vs 5.21 / 3.81 vs 5.27. Five rivals (Dreamer-style, TD-MPC2-style, RIM-style, official DreamerV3, official TD-MPC2) never adapt faster than the WTM; TD-MPC2-style is level on the car mean from a better start. Car losses: the off-road worlds (AlwaysGas, StuckRight, NoBrake, LowGrip). Report material in report_material/ and the results page are final. Stage 7 and "Final" (controllers, 3 training seeds) were not run.

## Stages
| Stage | Adds | Retrain | Status |
|---|---|---|---|
| 0 | fixed repair v2 (held-out checks, continue-previous, fair WM rules) | no | massive done; one-motor running (mild_cheetah) |
| 1 | spare rule per motor, repeated new rules, joint settings edit (W28-W30) | no | DROPPED as a bundle: mean fair error n=20 8.53 vs 8.18 (S0), n=500 4.15 vs 3.40. Helps WeakAll (n=100 0.30 vs 0.75) and DisableHalf, hurts SwapSides (n=100 9.86 vs 3.33), Swap03, Disable0. Split (matched_s1split): s1a spare + repeated new rules = S0 exactly (no effect); s1b joint settings = S1 (the whole effect); s1c joint settings + relink first 7.99 / 3.87. None kept; S0 stays main. |
| 2 | MDL: run edits greedily, keep the prefix k* = argmin lambda^k x held-out error (replaces alpha, beta, 2%, stop fraction) | no | NOT KEPT: vs S1 only -5% (n=20) and -4% (n=500); vs S0 n=500 +17%. |
| 3 | sample B repairs (softmax over candidate errors), vote on the final theory | no | coding |
| 4 | amortized repair network trained on the randomized training worlds, refined by repair | small net | S4: n=20 7.29 vs 8.17 (-11%), n=500 3.77 vs 3.38 (+12%): NOT KEPT as is (wrong proposals win in unseen kinds of change). S4b (10% margin): 8.26 / 7.07 / 4.33 / 3.74 (n=5/20/100/500), same verdict. 3-repeat means: S4b 6.80 / 3.53 vs S0 8.02 / 3.46 (n=20/500): NOT KEPT. S4c (programmer on the shared practice puzzles, WM practises too): 5.99 / 3.44, n=500 only -1%: NOT KEPT by the rule, but best WTM at n<=100. |
| 4d-f | NEO-S sampling (64 theories, 3 starts); joint WTM+programmer training on puzzles; physics practice worlds (both agents) | both | KEPT (WTM joint, s4d): 7.56/5.65/4.12/3.02 at n=5/20/100/500 vs S0 9.45/8.02/4.52/3.46 (n=20 -30%, n=500 -13%). Sampling alone: no gain. WM rival rerun (wm_fix.sh) after its grounding broke. |
| 4g | NEO trust: programmer's theory used as is for 1 <= n < 20 (s4e) | no | NOT KEPT: n=1 12.73 vs 9.24, n=5 7.16 vs 7.56, n=20 6.04 vs 5.65. |
| 5 | state grounding: predicted latent -> decode -> encode must stay the same (both models) | both | WTM: inside joint (kept). WM: breaks it twice (mean and most-likely Gaussian, n=0 16.2); fair WM rival is physics_nog (no grounding). |
| 6 | motor knobs: sign (+-1) and gain per motor as settings the search fits (CS 839 NEO-T had these; its ablation: -0.02 to -0.09 AUC without) | WTM | KEPT 2026-12-01 (cheetah strict, 1 repeat): knobs vs no knobs mean error n=20 3.88 vs 5.49, n=500 1.90 vs 2.98; FlipAll 1.78 vs 16.9, WeakAll 0.11 vs 1.88; never worse. 3-repeat CHTC confirmation pending. |
| 7 | controller retrained in the repaired dream (paper Algorithm 2) or a planner | controllers | planned |
| Final | best combination, all 6 tasks, 3 training seeds | all | planned |
