# Staged improvement plan (agreed with the user on 2026-11-26)

Ideas from "Learning to Theorize the World from Observation" (NEO, ICML 2026) and the NEO-T draft, added one at a time.

## Protocol for every stage
- Development task: cheetah_run (all tuning happens here). Test tasks: walker, hopper, finger, reacher, used only at the end.
- Worlds: the 5 one-motor worlds (Disable0, Weak3, Swap03, Flip0, LowFriction) and the 5 massive worlds.
- Measures (scripts/11_matched_heldout.py): 10-step error and the paper's accuracy at n = 0, 20, 100, 500, 10000;
  edit accuracy (did the repair change exactly the motors that broke); normal-world error and score when a stage retrains.
- Keep a stage if the mean fair 10-step error at n = 20 and n = 500 (over the 10 worlds) drops by >= 10% and no other
  measure gets > 10% worse. Otherwise drop it and record why.
- Fairness: a stage that is not specific to theories (stage 5) is given to World Models too.
- Each stage runs under its own run name (world_theory_model_s<k>), so earlier results are never overwritten.

## Stages
| Stage | Adds | Retrain | Status |
|---|---|---|---|
| 0 | fixed repair v2 (held-out checks, continue-previous, fair WM rules) | no | massive done; one-motor running (mild_cheetah) |
| 1 | spare rule per motor, repeated new rules, joint settings edit (W28-W30) | no | coded |
| 2 | MDL: run edits greedily, keep the prefix k* = argmin lambda^k x held-out error (replaces alpha, beta, 2%, stop fraction) | no | coding |
| 3 | sample B repairs (softmax over candidate errors), vote on the final theory | no | coding |
| 4 | amortized repair network trained on the randomized training worlds, refined by repair | small net | planned |
| 5 | state grounding: predicted latent -> decode -> encode must stay the same (both models) | both | planned |
| 6 | dictionary rules (VQ choice per motor) + latent program for changes no action explains | WTM | planned |
| 7 | controller retrained in the repaired dream (paper Algorithm 2) or a planner | controllers | planned |
| Final | best combination, all 6 tasks, 3 training seeds | all | planned |
