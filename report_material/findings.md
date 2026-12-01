# Findings in words (1 December 2026)

## The question and the answer

Question: given identical experience of only the normal world, does a model with an explicit, editable theory of how
commands act (the World Theory Model, WTM) adapt to a changed world in fewer transitions than a monolithic network
(World Models) that fine-tunes its weights?

Answer: yes, by a wide margin, on four of the six tasks; no on two, where the WTM's own normal-world model is the weaker
predictor to begin with. Numbers: 10-step open-loop prediction error on fixed held-out episodes of the changed world,
mean of 3 adaptation repeats, "matched" held-out set (see `tables.md` for the second set and every per-world number).

| task | n = 20: WTM vs World Models | worlds won at n = 20 | at n = 500 |
|---|---|---|---|
| Cheetah | 4.43 vs 11.28 (−61%) | 10 / 10 | 2.26 vs 11.34 (−80%) |
| Finger | 1.91 vs 6.91 (−72%) | 10 / 10 | 3.28 vs 6.96 (−53%) |
| Reacher | 7.21 vs 27.91 (−74%) | 10 / 10 | 6.67 vs 28.21 (−76%) |
| CarRacing (to n = 100) | 3.07 vs 7.44 (−59%) | 8 / 8 | 2.86 vs 7.16 at n = 100 |
| Hopper | 11.25 vs 9.76 (+15%, a loss) | 3 / 10 | 8.01 vs 9.55 (−16%) |
| Walker | 6.96 vs 5.28 (+32%, a loss) | 2 / 10 | 6.29 vs 5.20 (+21%) |

## Why it works where it works

- A change of the world is a small edit of the theory: one motor re-linked, one gain set to −1 or 0.2, one setting
  moved. The search finds that edit from 5–50 transitions (steps-to-recover tables), where the network needs
  thousands or never gets there: in the strict setting World Models' fine-tuning rarely passes its own held-out check,
  and when it does it often over-fits a one-episode buffer.
- The theory is readable: in DisableHalf the kept edits say "unlink motors 0, 1, 2", which is exactly what was broken.
- The motor knobs (a gain per motor and a reversal, added on 30 November) carry the reversed and weakened worlds:
  cheetah FlipAll 2.9 with knobs against 18.9 without at n = 20, WeakAll 0.29 against 3.9; the same on finger, reacher
  and the car. They never hurt.
- The result replicated: a separately trained cheetah WTM on a second machine gave the same shape (3.9 vs 10.7 at
  n = 20, 9 of 10 worlds).

## Where it does not, and what the tests say

1. **Hopper and walker.** Both WTM memories are poor 10-step predictors before any change (at n = 0 they are worse than
   predicting "nothing changes" on the matched set). No repair can take them below a World Model that starts from a
   better place. On the second held-out set the two models are level on walker and the WTM wins on hopper from
   n = 20, so part of this is which episodes are scored; the honest statement is that the claim does not hold there.
   The hopper logs show a second cause: wrong edits (new rules, a wrong re-link) accepted from 5–20 transitions; the
   stricter-edit test (minimum 20 transitions per edit) was run to address this and did not help (see the sweep
   section below): the loss is in the base model, not in the repair settings.
2. **Before any data (n = 0).** The WTM commits to its rules; the mixture network hedges. A hedged start (every motor
   gain 0.5 until data arrives) removes most of the gap at no data cost: cheetah 9.5 (was 11.3; World Models 11.3),
   hopper 9.6 (was 12.3; World Models 8.7), finger 6.9 (was 8.3; World Models 6.9). It helps big changes and hurts
   small ones, and changes nothing from n = 1 on.
3. **Late fine-tuning can undo a correct repair.** Finger Disable0: 0.59 at n = 20, 7.0 at n = 500, 0.7 at n = 10,000;
   cheetah WeakAll and HeavyGravity show the same shape. The fine-tune is accepted on the last 20% of a correlated
   buffer. The no-fine-tune ablation and the held-out-gate sweep (0 / 2 / 5 / 10%) tested the two obvious remedies:
   neither fixes it without costing more elsewhere (sweep section below).
4. **Gravity and friction.** No one-number edit exists for them in a theory that has only motor rules and a
   two-number background setting; both models fall back to fine-tuning there, and the WTM's advantage shrinks
   (cheetah HeavyGravity 20.5 vs 21.3 at n = 20).

## What the sensitivity and ablation runs showed (cheetah unless noted; one repeat per variant; `tables.md`)

- **The held-out gate hardly matters.** With the acceptance gate at 0%, 2% (the setting used) or 5%, the mean error is
  the same to within 0.1 at every n (3.89 / 3.89 / 3.82 at n = 20 over all ten worlds); at 10% it is within 0.1 of
  the main run as well (4.00 vs 4.07 on nine worlds). The variant runs share the exploration seed of the main run's
  first repeat, so where the per-world numbers are identical to the last digit (every world at 0%, most at 5%) the gate
  never changed a single accept-or-reject decision. The result is not tuned to this number.
- **Fine-tuning helps on average, even though it hurts in a few worlds.** Without it the error is 3.66 vs 2.70 at
  n = 100 and 3.19 vs 1.87 at n = 10,000. The drift seen in finger Disable0 and cheetah WeakAll is a cost worth paying
  overall; the remedy would be a better acceptance test for fine-tuning, not its removal.
- **Requiring 20 transitions before an edit destroys the early advantage** (10.8 vs 4.1 at n = 20) and gains nothing
  later (2.31 vs 2.32 at n = 500). The 2-transition minimum is right.
- **Every edit kind earns its place.** Without re-link: 5.05 vs 4.12 at n = 20 and 2.21 vs 1.96 at n = 10,000. Without
  the settings edit: 7.31 vs 3.89 at n = 20 (it is the first thing that works with very little data). Without the knobs
  (3 repeats): 6.55 vs 4.43 at n = 20, with FlipAll and WeakAll the big losers.
- **Hopper is not a repair-settings problem.** None of the variants (no fine-tune, 5% gate, 20-transition minimum,
  both) moves hopper's mean by more than 0.2 at any n; the stricter minimum makes n = 20 worse (13.0 vs 11.3). The
  loss on hopper comes from the base model, as the n = 0 numbers already said.

## The baseline, honestly

World Models in the strict setting barely adapts at all: in most worlds its error after 10,000 transitions equals its
error before any data, because the fine-tune rarely passes the held-out check (the same protocol under which the
randomised-world World Models adapted well). A second training run of the cheetah World Model did adapt (2.4 at
n = 10,000 against 10.8 for the CHTC copy): its adaptation is fragile. Both copies are reported.

## What the pictures show (`figures/*_big_*`, and the results page)

Each filmstrip replays one held-out episode of a changed world to a start frame, then holds one motor at full command
for 60 steps. The top row is what really happened; below it each model's own 60-step imagination from the start
frame, decoded to pixels, before any data (n = 0) and after 20 transitions (n = 20), with an error row under the
later one (bright where the imagined frame differs from the real one). Cheetah Swap03 and finger Swap01 are the clear
cases: at n = 20 the World Model still moves the wrong joint for all 60 steps (bright error row) while the WTM's row is
near dark. In the car's SwapPedals the WTM at n = 0 imagines the car driving off (the road curves away) and at n = 20
has learned that the pedal no longer moves it; the World Model predicts "no motion" from the start and so looks right
here for the wrong reason. Note for CarRacing: every episode has its own random track, so a strip uses one and the same
held-out episode for every row (fixed seed), and the fair test scores every model on the same 20 fixed episodes. Neither
model can know the road beyond the visible start frame, so a wrong curve far ahead is not a motor-rule error; the fair
test scores the next 10 steps of motion, which the start frame does determine. Reacher Flip0 shows the limit of a 60-step picture: the WTM gets the first 10–20 steps right
and then drifts, as both models do (the fair test scores 10 steps). Hopper Disable0 and walker Swap03 are the losing
cases: both models' imagined hoppers fold over within 10 steps and stay wrong, the WTM no better than the World Model.

## What the evidence rests on

450 adaptation runs and 50 fair tests on the UW CHTC pool plus 20 runs and 2 fair tests on the lab server for the main
comparison; 200 further adaptation runs and 20 fair tests for the sweeps and ablations; 3 adaptation repeats per model and world in the main
comparison; fixed held-out episodes shared by every model; one error unit per task; the same budgets for both
models; no changed or randomised world in training for either.
