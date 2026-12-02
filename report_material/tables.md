# World Theory Model against World Models, strict setting: tables

Both models trained on the normal world only (1,000 random-policy episodes per task, the task's VAE). After the change, each adapts from the same n transitions (random exploration). Fair test: 10-step open-loop prediction error on fixed held-out episodes of the changed world, in units of one normal-world step; mean of 3 adaptation repeats. "matched" = the same 20 fixed episodes for every model; "official" = the held-out set used during adaptation.

## Summary, matched set (mean over each task's worlds)

| task | n | World Models | WTM (search + knobs) | WTM better by | WTM (no knobs) | worlds won (WTM vs WM) |
|---|---|---|---|---|---|---|
| Cheetah | 0 | 11.25 | 11.26 | -0% | 11.26 | 5 / 10 |
| Cheetah | 20 | 11.28 | 4.43 | +61% | 6.55 | 10 / 10 |
| Cheetah | 100 | 12.48 | 2.72 | +78% | 4.37 | 9 / 10 |
| Cheetah | 500 | 11.34 | 2.26 | +80% | 3.30 | 9 / 10 |
| Cheetah | 10000 | 10.78 | 1.84 | +83% | 2.30 | 10 / 10 |
| Walker | 0 | 5.21 | 8.57 | -65% | 8.57 | 0 / 10 |
| Walker | 20 | 5.28 | 6.96 | -32% | 8.17 | 2 / 10 |
| Walker | 100 | 5.17 | 7.06 | -37% | 8.22 | 2 / 10 |
| Walker | 500 | 5.20 | 6.29 | -21% | 7.10 | 3 / 10 |
| Walker | 10000 | 5.13 | 5.63 | -10% | 5.95 | 4 / 10 |
| Hopper | 0 | 8.71 | 12.34 | -42% | 12.34 | 0 / 10 |
| Hopper | 20 | 9.76 | 11.25 | -15% | 12.52 | 3 / 10 |
| Hopper | 100 | 8.71 | 8.62 | +1% | 9.03 | 5 / 10 |
| Hopper | 500 | 9.55 | 8.01 | +16% | 8.62 | 5 / 10 |
| Hopper | 10000 | 8.76 | 7.63 | +13% | 7.87 | 5 / 10 |
| Finger | 0 | 6.90 | 8.34 | -21% | 8.34 | 2 / 10 |
| Finger | 20 | 6.91 | 1.91 | +72% | 3.38 | 10 / 10 |
| Finger | 100 | 6.97 | 1.88 | +73% | 3.14 | 10 / 10 |
| Finger | 500 | 6.96 | 3.28 | +53% | 3.48 | 8 / 10 |
| Finger | 10000 | 6.92 | 2.00 | +71% | 2.91 | 10 / 10 |
| Reacher | 0 | 27.26 | 17.47 | +36% | 17.47 | 10 / 10 |
| Reacher | 20 | 27.91 | 7.21 | +74% | 10.95 | 10 / 10 |
| Reacher | 100 | 27.51 | 5.60 | +80% | 8.09 | 10 / 10 |
| Reacher | 500 | 28.21 | 6.67 | +76% | 9.70 | 10 / 10 |
| Reacher | 10000 | 27.33 | 5.81 | +79% | 7.72 | 10 / 10 |
| CarRacing | 0 | 8.69 | 7.14 | +18% | 7.14 | 9 / 12 |
| CarRacing | 20 | 9.00 | 20966 | -232979% | 20.23 | 6 / 12 |
| CarRacing | 100 | 9.30 | 482 | -5081% | 6.23 | 8 / 12 |

## Summary, official set (mean over each task's worlds)

| task | n | World Models | WTM (search + knobs) | WTM better by | WTM (no knobs) | worlds won (WTM vs WM) |
|---|---|---|---|---|---|---|
| Cheetah | 0 | 5.54 | 5.09 | +8% | 5.09 | 8 / 10 |
| Cheetah | 20 | 5.60 | 2.38 | +58% | 3.29 | 10 / 10 |
| Cheetah | 100 | 6.92 | 1.41 | +80% | 2.11 | 9 / 10 |
| Cheetah | 500 | 5.97 | 1.39 | +77% | 1.95 | 9 / 10 |
| Cheetah | 10000 | 5.31 | 1.10 | +79% | 1.44 | 10 / 10 |
| Walker | 0 | 1.74 | 2.28 | -31% | 2.28 | 0 / 10 |
| Walker | 20 | 1.78 | 1.74 | +2% | 2.21 | 5 / 10 |
| Walker | 100 | 1.74 | 1.81 | -4% | 2.37 | 4 / 10 |
| Walker | 500 | 1.75 | 1.77 | -1% | 1.86 | 5 / 10 |
| Walker | 10000 | 1.73 | 1.51 | +13% | 1.65 | 6 / 10 |
| Hopper | 0 | 3.92 | 4.42 | -13% | 4.42 | 3 / 10 |
| Hopper | 20 | 4.75 | 3.84 | +19% | 4.27 | 6 / 10 |
| Hopper | 100 | 3.92 | 2.94 | +25% | 3.03 | 8 / 10 |
| Hopper | 500 | 4.60 | 2.67 | +42% | 2.95 | 9 / 10 |
| Hopper | 10000 | 3.96 | 2.64 | +33% | 2.73 | 8 / 10 |
| Finger | 0 | 4.20 | 3.88 | +8% | 3.88 | 6 / 10 |
| Finger | 20 | 4.21 | 0.80 | +81% | 1.45 | 10 / 10 |
| Finger | 100 | 4.27 | 0.80 | +81% | 1.34 | 10 / 10 |
| Finger | 500 | 4.27 | 1.44 | +66% | 1.54 | 10 / 10 |
| Finger | 10000 | 4.22 | 0.91 | +78% | 1.75 | 10 / 10 |
| Reacher | 0 | 20.19 | 6.68 | +67% | 6.68 | 10 / 10 |
| Reacher | 20 | 20.70 | 3.14 | +85% | 4.49 | 10 / 10 |
| Reacher | 100 | 20.45 | 2.46 | +88% | 3.54 | 10 / 10 |
| Reacher | 500 | 20.68 | 2.69 | +87% | 4.05 | 10 / 10 |
| Reacher | 10000 | 20.32 | 2.52 | +88% | 3.48 | 10 / 10 |
| CarRacing | 0 | 7.50 | 5.71 | +24% | 5.71 | 9 / 12 |
| CarRacing | 20 | 7.77 | 19035 | -244906% | 173 | 7 / 12 |
| CarRacing | 100 | 8.03 | 6656 | -82757% | 4.87 | 8 / 12 |

## Cheetah

### Mean 10-step error over 10 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 15.39 | – | – | – | – | – | – | – | – |
| World Models | 11.25 | 11.25 | 11.59 | 11.28 | 11.18 | 12.48 | 11.34 | 10.85 | 10.78 |
| WTM (search + knobs) | 11.26 | 11.26 | 6.40 | 4.43 | 3.03 | 2.72 | 2.26 | 1.91 | 1.84 |
| WTM (no knobs) | 11.26 | 11.26 | 9.07 | 6.55 | 5.45 | 4.37 | 3.30 | 2.60 | 2.30 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5.01 | 1.29 | 1.28 |
| DisableHalf | 7.68 | 3.94 | 5.51 |
| Flip0 | 10.46 | 2.10 | 4.21 |
| FlipAll | 31.28 | 2.92 | 18.93 |
| HeavyGravity | 21.32 | 20.50 | 17.00 |
| LowFriction | 2.93 | 2.80 | 3.85 |
| Swap03 | 8.62 | 2.00 | 2.45 |
| SwapSides | 15.44 | 6.62 | 6.62 |
| Weak3 | 2.60 | 1.82 | 1.76 |
| WeakAll | 7.47 | 0.29 | 3.89 |

### Per world at n=500, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 4.23 | 1.44 | 1.43 |
| DisableHalf | 7.68 | 0.87 | 0.93 |
| Flip0 | 10.49 | 1.72 | 3.88 |
| FlipAll | 35.53 | 1.98 | 8.88 |
| HeavyGravity | 18.73 | 7.05 | 7.23 |
| LowFriction | 2.93 | 2.93 | 2.93 |
| Swap03 | 8.62 | 2.43 | 2.71 |
| SwapSides | 15.44 | 1.68 | 1.95 |
| Weak3 | 2.59 | 1.73 | 1.85 |
| WeakAll | 7.12 | 0.74 | 1.17 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=10000), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5 / 20 | 0 / 0 | 5 / 20 |
| DisableHalf | 20 / 500 | 0 / 0 | 50 / 100 |
| Flip0 | 5 / 5 | 0 / 0 | 5 / 20 |
| FlipAll | 5 / 5 | 2500 / 2500 | 50 / 2500 |
| HeavyGravity | 100 / 2500 | 500 / 500 | 500 / 2500 |
| LowFriction | 10000 / 10000 | 0 / 0 | 10000 / 10000 |
| Swap03 | 20 / 20 | 0 / 0 | 20 / 20 |
| SwapSides | 20 / 50 | 0 / 0 | 20 / 100 |
| Weak3 | 20 / 50 | 0 / 0 | 20 / 50 |
| WeakAll | 5 / 5 | 10000 / 10000 | 20 / 500 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| world_models_normal | 11.25 | 11.25 | 11.25 | 11.28 | 11.07 | 12.06 | 11.92 | 10.92 | 10.80 |
| world_models_normal_r1 | 11.25 | 11.25 | 11.79 | 11.27 | 11.21 | 12.31 | 11.05 | 10.66 | 10.56 |
| world_models_normal_r2 | 11.25 | 11.25 | 11.72 | 11.29 | 11.27 | 13.06 | 11.04 | 10.97 | 10.97 |
| world_theory_model_normal | 11.26 | 11.26 | 6.14 | 3.89 | 3.14 | 2.70 | 2.33 | 1.93 | 1.87 |
| world_theory_model_normal_r1 | 11.26 | 11.26 | 6.66 | 5.33 | 3.06 | 2.72 | 2.06 | 1.88 | 1.84 |
| world_theory_model_normal_r2 | 11.26 | 11.26 | 6.41 | 4.07 | 2.88 | 2.75 | 2.38 | 1.93 | 1.82 |
| world_theory_model_normal_noknobs | 11.26 | 11.26 | 9.09 | 6.11 | 5.55 | 4.32 | 3.42 | 2.73 | 2.48 |
| world_theory_model_normal_noknobs_r1 | 11.26 | 11.26 | 8.88 | 6.75 | 5.62 | 4.59 | 3.16 | 2.51 | 2.21 |
| world_theory_model_normal_noknobs_r2 | 11.26 | 11.26 | 9.24 | 6.80 | 5.17 | 4.21 | 3.30 | 2.56 | 2.20 |

### Mean 10-step error over 10 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 5.78 | – | – | – | – | – | – | – | – |
| World Models | 5.54 | 5.54 | 5.86 | 5.60 | 5.49 | 6.92 | 5.97 | 5.35 | 5.31 |
| WTM (search + knobs) | 5.09 | 5.09 | 3.41 | 2.38 | 1.78 | 1.41 | 1.39 | 1.08 | 1.10 |
| WTM (no knobs) | 5.09 | 5.09 | 4.47 | 3.29 | 2.68 | 2.11 | 1.95 | 1.46 | 1.44 |

## Walker

### Mean 10-step error over 10 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 7.04 | – | – | – | – | – | – | – | – |
| World Models | 5.21 | 5.21 | 5.21 | 5.28 | 5.17 | 5.17 | 5.20 | 5.16 | 5.13 |
| WTM (search + knobs) | 8.57 | 8.57 | 7.76 | 6.96 | 6.59 | 7.06 | 6.29 | 6.01 | 5.63 |
| WTM (no knobs) | 8.57 | 8.57 | 8.52 | 8.17 | 7.65 | 8.22 | 7.10 | 6.75 | 5.95 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 4.02 | 4.70 | 5.54 |
| DisableHalf | 4.08 | 4.69 | 6.62 |
| Flip0 | 7.60 | 10.98 | 12.52 |
| FlipAll | 8.16 | 10.64 | 12.99 |
| HeavyGravity | 3.67 | 1.09 | 4.41 |
| LowFriction | 5.27 | 10.84 | 10.99 |
| Swap03 | 4.96 | 9.42 | 9.42 |
| SwapSides | 6.13 | 10.06 | 10.30 |
| Weak3 | 3.55 | 6.90 | 7.33 |
| WeakAll | 5.36 | 0.23 | 1.61 |

### Per world at n=500, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 3.98 | 4.77 | 4.65 |
| DisableHalf | 4.08 | 3.91 | 4.16 |
| Flip0 | 7.60 | 11.92 | 10.80 |
| FlipAll | 8.16 | 8.27 | 11.88 |
| HeavyGravity | 3.53 | 1.28 | 2.30 |
| LowFriction | 5.27 | 10.13 | 10.72 |
| Swap03 | 4.96 | 8.55 | 8.71 |
| SwapSides | 5.67 | 8.49 | 10.30 |
| Weak3 | 3.55 | 5.30 | 6.24 |
| WeakAll | 5.19 | 0.24 | 1.20 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=10000), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5 / 10000 | 0 / 0 | 5 / 10000 |
| DisableHalf | 20 / 500 | 0 / 0 | 500 / 500 |
| Flip0 | 2500 / 10000 | 0 / 0 | 50 / 10000 |
| FlipAll | 20 / 500 | 0 / 0 | 2500 / 10000 |
| HeavyGravity | 20 / 20 | 500 / 10000 | 50 / 2500 |
| LowFriction | 10000 / 10000 | 0 / 0 | 10000 / 10000 |
| Swap03 | 10000 / 10000 | 0 / 0 | 10000 / 10000 |
| SwapSides | 50 / 500 | 0 / 0 | 10000 / 10000 |
| Weak3 | 500 / 500 | 0 / 0 | 2500 / 10000 |
| WeakAll | 5 / 5 | 50 / 10000 | 20 / 2500 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| world_models_normal | 5.21 | 5.21 | 5.21 | 5.30 | 5.15 | 5.15 | 5.23 | 5.18 | 5.18 |
| world_models_normal_r1 | 5.21 | 5.21 | 5.21 | 5.27 | 5.21 | 5.21 | 5.23 | 5.16 | 5.10 |
| world_models_normal_r2 | 5.21 | 5.21 | 5.21 | 5.27 | 5.15 | 5.15 | 5.14 | 5.16 | 5.11 |
| world_theory_model_normal | 8.57 | 8.57 | 7.51 | 7.24 | 6.47 | 7.00 | 6.30 | 5.97 | 5.66 |
| world_theory_model_normal_r1 | 8.57 | 8.57 | 8.17 | 6.77 | 6.76 | 7.49 | 6.36 | 6.00 | 5.63 |
| world_theory_model_normal_r2 | 8.57 | 8.57 | 7.61 | 6.86 | 6.53 | 6.68 | 6.20 | 6.05 | 5.61 |
| world_theory_model_normal_noknobs | 8.57 | 8.57 | 8.20 | 8.14 | 7.70 | 8.28 | 7.25 | 6.80 | 6.00 |
| world_theory_model_normal_noknobs_r1 | 8.57 | 8.57 | 8.81 | 8.18 | 7.52 | 8.61 | 7.08 | 6.74 | 5.94 |
| world_theory_model_normal_noknobs_r2 | 8.57 | 8.57 | 8.54 | 8.19 | 7.75 | 7.78 | 6.95 | 6.71 | 5.90 |

### Mean 10-step error over 10 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 2.05 | – | – | – | – | – | – | – | – |
| World Models | 1.74 | 1.74 | 1.74 | 1.78 | 1.74 | 1.74 | 1.75 | 1.74 | 1.73 |
| WTM (search + knobs) | 2.28 | 2.28 | 2.00 | 1.74 | 1.66 | 1.81 | 1.77 | 1.58 | 1.51 |
| WTM (no knobs) | 2.28 | 2.28 | 2.24 | 2.21 | 2.03 | 2.37 | 1.86 | 1.75 | 1.65 |

## Hopper

### Mean 10-step error over 10 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 10.74 | – | – | – | – | – | – | – | – |
| World Models | 8.71 | 8.71 | 8.74 | 9.76 | 8.71 | 8.71 | 9.55 | 8.93 | 8.76 |
| WTM (search + knobs) | 12.34 | 12.34 | 13.71 | 11.25 | 9.76 | 8.62 | 8.01 | 7.77 | 7.63 |
| WTM (no knobs) | 12.34 | 12.34 | 14.35 | 12.52 | 10.25 | 9.03 | 8.62 | 8.29 | 7.87 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 6.51 | 13.60 | 14.23 |
| DisableHalf | 14.55 | 4.65 | 4.47 |
| Flip0 | 12.18 | 12.91 | 14.71 |
| FlipAll | 14.71 | 13.55 | 19.76 |
| HeavyGravity | 4.94 | 5.81 | 5.81 |
| LowFriction | 8.37 | 16.39 | 16.39 |
| Swap02 | 9.88 | 15.28 | 14.79 |
| SwapSides | 13.28 | 14.65 | 14.65 |
| Weak2 | 6.62 | 14.68 | 14.68 |
| WeakAll | 6.58 | 0.98 | 5.71 |

### Per world at n=500, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 6.78 | 8.44 | 8.16 |
| DisableHalf | 7.00 | 3.97 | 2.82 |
| Flip0 | 10.24 | 11.77 | 12.10 |
| FlipAll | 15.73 | 9.51 | 14.01 |
| HeavyGravity | 6.01 | 2.71 | 5.65 |
| LowFriction | 8.37 | 12.55 | 12.55 |
| Swap02 | 9.64 | 10.58 | 10.58 |
| SwapSides | 18.06 | 11.94 | 10.90 |
| Weak2 | 6.84 | 8.18 | 8.50 |
| WeakAll | 6.84 | 0.42 | 0.90 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=10000), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 50 / 2500 | 0 / 0 | 50 / 100 |
| DisableHalf | 20 / 2500 | 0 / 0 | 20 / 100 |
| Flip0 | 20 / 2500 | 0 / 0 | 100 / 10000 |
| FlipAll | 20 / 500 | 0 / 0 | 100 / 10000 |
| HeavyGravity | 50 / 2500 | 0 / 0 | 2500 / 10000 |
| LowFriction | 0 / 0 | 0 / 0 | 0 / 0 |
| Swap02 | 100 / 100 | 0 / 0 | 100 / 100 |
| SwapSides | 20 / 500 | 0 / 0 | 100 / 500 |
| Weak2 | 500 / 10000 | 0 / 0 | 10000 / 10000 |
| WeakAll | 5 / 5 | 0 / 0 | 50 / 50 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| world_models_normal | 8.71 | 8.71 | 8.71 | 9.80 | 8.71 | 8.71 | 9.68 | 9.00 | 8.74 |
| world_models_normal_r1 | 8.71 | 8.71 | 8.80 | 9.54 | 8.71 | 8.71 | 9.76 | 8.87 | 8.75 |
| world_models_normal_r2 | 8.71 | 8.71 | 8.71 | 9.95 | 8.71 | 8.71 | 9.21 | 8.92 | 8.79 |
| world_theory_model_normal | 12.34 | 12.34 | 12.42 | 11.32 | 9.50 | 8.62 | 8.08 | 7.84 | 7.70 |
| world_theory_model_normal_r1 | 12.34 | 12.34 | 14.33 | 10.94 | 10.31 | 8.46 | 7.89 | 7.70 | 7.56 |
| world_theory_model_normal_r2 | 12.34 | 12.34 | 14.36 | 11.50 | 9.48 | 8.76 | 8.05 | 7.76 | 7.64 |
| world_theory_model_normal_noknobs | 12.34 | 12.34 | 13.34 | 11.85 | 10.19 | 8.87 | 8.57 | 8.28 | 7.83 |
| world_theory_model_normal_noknobs_r1 | 12.34 | 12.34 | 14.86 | 13.30 | 9.96 | 8.84 | 8.47 | 8.25 | 7.89 |
| world_theory_model_normal_noknobs_r2 | 12.34 | 12.34 | 14.86 | 12.41 | 10.61 | 9.39 | 8.82 | 8.33 | 7.87 |

### Mean 10-step error over 10 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 3.97 | – | – | – | – | – | – | – | – |
| World Models | 3.92 | 3.92 | 3.94 | 4.75 | 3.92 | 3.92 | 4.60 | 4.09 | 3.96 |
| WTM (search + knobs) | 4.42 | 4.42 | 4.63 | 3.84 | 3.50 | 2.94 | 2.67 | 2.65 | 2.64 |
| WTM (no knobs) | 4.42 | 4.42 | 4.79 | 4.27 | 3.66 | 3.03 | 2.95 | 2.77 | 2.73 |

## Finger

### Mean 10-step error over 10 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 5.11 | – | – | – | – | – | – | – | – |
| World Models | 6.90 | 6.90 | 6.91 | 6.91 | 6.95 | 6.97 | 6.96 | 6.94 | 6.92 |
| WTM (search + knobs) | 8.34 | 8.34 | 2.80 | 1.91 | 1.92 | 1.88 | 3.28 | 2.22 | 2.00 |
| WTM (no knobs) | 8.34 | 8.34 | 5.25 | 3.38 | 3.34 | 3.14 | 3.48 | 3.15 | 2.91 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5.86 | 0.59 | 0.70 |
| DisableHalf | 5.80 | 0.56 | 0.66 |
| Flip0 | 9.50 | 2.85 | 9.55 |
| FlipAll | 10.16 | 3.20 | 9.52 |
| HugeDamping | 6.21 | 0.22 | 0.47 |
| LowFriction | 5.14 | 3.51 | 3.51 |
| Swap01 | 8.10 | 2.76 | 2.76 |
| SwapSides | 8.02 | 2.67 | 2.67 |
| Weak1 | 4.57 | 2.38 | 2.66 |
| WeakAll | 5.72 | 0.33 | 1.30 |

### Per world at n=500, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 6.06 | 7.02 | 3.71 |
| DisableHalf | 5.90 | 6.96 | 3.66 |
| Flip0 | 9.50 | 2.78 | 7.20 |
| FlipAll | 10.22 | 4.44 | 7.59 |
| HugeDamping | 6.38 | 0.22 | 0.47 |
| LowFriction | 5.14 | 3.25 | 3.25 |
| Swap01 | 8.10 | 2.76 | 2.78 |
| SwapSides | 7.99 | 2.67 | 2.69 |
| Weak1 | 4.58 | 2.39 | 2.57 |
| WeakAll | 5.77 | 0.35 | 0.92 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=10000), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5 / 5 | 0 / 0 | 5 / 20 |
| DisableHalf | 5 / 5 | 0 / 0 | 5 / 20 |
| Flip0 | 5 / 5 | 0 / 0 | 5 / 500 |
| FlipAll | 5 / 5 | 0 / 0 | 5 / 100 |
| HugeDamping | 5 / 5 | 0 / 0 | 5 / 20 |
| LowFriction | 0 / 0 | 0 / 0 | 0 / 0 |
| Swap01 | 20 / 20 | 0 / 0 | 20 / 20 |
| SwapSides | 20 / 20 | 0 / 0 | 20 / 20 |
| Weak1 | 5 / 20 | 0 / 0 | 5 / 5 |
| WeakAll | 5 / 5 | 20 / 20 | 5 / 50 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| world_models_normal | 6.90 | 6.90 | 6.90 | 6.89 | 6.93 | 6.94 | 6.99 | 6.92 | 6.90 |
| world_models_normal_r1 | 6.90 | 6.90 | 6.91 | 6.90 | 6.93 | 6.94 | 6.94 | 6.94 | 6.94 |
| world_models_normal_r2 | 6.90 | 6.90 | 6.91 | 6.93 | 6.99 | 7.03 | 6.97 | 6.94 | 6.91 |
| world_theory_model_normal | 8.34 | 8.34 | 2.06 | 1.93 | 1.92 | 1.88 | 3.83 | 2.22 | 2.01 |
| world_theory_model_normal_r1 | 8.34 | 8.34 | 3.20 | 1.91 | 1.93 | 1.89 | 2.14 | 2.21 | 1.96 |
| world_theory_model_normal_r2 | 8.34 | 8.34 | 3.14 | 1.88 | 1.92 | 1.88 | 3.88 | 2.21 | 2.04 |
| world_theory_model_normal_noknobs | 8.34 | 8.34 | 4.82 | 3.50 | 3.49 | 3.18 | 4.47 | 3.13 | 2.86 |
| world_theory_model_normal_noknobs_r1 | 8.34 | 8.34 | 5.41 | 3.41 | 3.36 | 3.22 | 3.00 | 3.18 | 2.97 |
| world_theory_model_normal_noknobs_r2 | 8.34 | 8.34 | 5.53 | 3.23 | 3.19 | 3.01 | 2.97 | 3.14 | 2.90 |

### Mean 10-step error over 10 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 2.29 | – | – | – | – | – | – | – | – |
| World Models | 4.20 | 4.20 | 4.20 | 4.21 | 4.25 | 4.27 | 4.27 | 4.24 | 4.22 |
| WTM (search + knobs) | 3.88 | 3.88 | 1.25 | 0.80 | 0.81 | 0.80 | 1.44 | 0.97 | 0.91 |
| WTM (no knobs) | 3.88 | 3.88 | 2.34 | 1.45 | 1.44 | 1.34 | 1.54 | 1.40 | 1.75 |

## Reacher

### Mean 10-step error over 10 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 12.04 | – | – | – | – | – | – | – | – |
| World Models | 27.26 | 27.26 | 27.80 | 27.91 | 27.97 | 27.51 | 28.21 | 27.45 | 27.33 |
| WTM (search + knobs) | 17.47 | 17.47 | 11.08 | 7.21 | 6.21 | 5.60 | 6.67 | 6.18 | 5.81 |
| WTM (no knobs) | 17.47 | 17.47 | 12.23 | 10.95 | 9.46 | 8.09 | 9.70 | 9.11 | 7.72 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 24.45 | 5.22 | 6.58 |
| DisableHalf | 24.53 | 5.14 | 6.51 |
| Flip0 | 37.94 | 10.25 | 22.85 |
| FlipAll | 38.78 | 18.17 | 20.95 |
| HighDamping | 22.76 | 2.19 | 3.98 |
| HugeDamping | 22.65 | 0.29 | 0.48 |
| Swap01 | 33.32 | 9.43 | 18.58 |
| SwapSides | 33.54 | 9.33 | 18.67 |
| Weak1 | 17.45 | 10.19 | 8.53 |
| WeakAll | 23.70 | 1.91 | 2.43 |

### Per world at n=500, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 24.83 | 8.03 | 8.01 |
| DisableHalf | 24.66 | 7.98 | 7.96 |
| Flip0 | 37.36 | 8.83 | 20.51 |
| FlipAll | 39.19 | 8.77 | 19.60 |
| HighDamping | 23.14 | 1.78 | 2.28 |
| HugeDamping | 22.34 | 0.28 | 0.49 |
| Swap01 | 33.93 | 10.89 | 14.19 |
| SwapSides | 34.52 | 10.75 | 14.04 |
| Weak1 | 17.88 | 8.12 | 8.28 |
| WeakAll | 24.28 | 1.23 | 1.67 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=10000), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| Disable0 | 5 / 5 | 0 / 0 | 5 / 5 |
| DisableHalf | 5 / 5 | 0 / 0 | 5 / 5 |
| Flip0 | 20 / 20 | 0 / 0 | 100 / 10000 |
| FlipAll | 50 / 500 | 0 / 0 | 20 / 10000 |
| HighDamping | 5 / 20 | 0 / 0 | 5 / 500 |
| HugeDamping | 5 / 5 | 0 / 0 | 5 / 5 |
| Swap01 | 20 / 20 | 0 / 0 | 50 / 100 |
| SwapSides | 20 / 20 | 0 / 0 | 50 / 100 |
| Weak1 | 50 / 2500 | 0 / 0 | 100 / 2500 |
| WeakAll | 5 / 5 | 0 / 0 | 5 / 50 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| world_models_normal | 27.26 | 27.26 | 28.02 | 28.12 | 27.49 | 27.36 | 28.09 | 27.48 | 27.32 |
| world_models_normal_r1 | 27.26 | 27.26 | 27.55 | 27.64 | 28.68 | 27.77 | 28.44 | 27.62 | 27.43 |
| world_models_normal_r2 | 27.26 | 27.26 | 27.83 | 27.98 | 27.75 | 27.41 | 28.11 | 27.26 | 27.26 |
| world_theory_model_normal | 17.47 | 17.47 | 11.37 | 7.42 | 5.81 | 5.75 | 6.49 | 6.15 | 5.81 |
| world_theory_model_normal_r1 | 17.47 | 17.47 | 10.80 | 7.11 | 6.56 | 5.76 | 7.24 | 6.13 | 5.82 |
| world_theory_model_normal_r2 | 17.47 | 17.47 | 11.06 | 7.11 | 6.26 | 5.28 | 6.27 | 6.27 | 5.80 |
| world_theory_model_normal_noknobs | 17.47 | 17.47 | 12.60 | 9.36 | 9.15 | 7.95 | 8.68 | 8.49 | 7.32 |
| world_theory_model_normal_noknobs_r1 | 17.47 | 17.47 | 12.19 | 11.93 | 9.70 | 8.33 | 11.82 | 10.33 | 8.44 |
| world_theory_model_normal_noknobs_r2 | 17.47 | 17.47 | 11.90 | 11.57 | 9.53 | 7.99 | 8.62 | 8.50 | 7.39 |

### Mean 10-step error over 10 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| Nothing changes | 4.64 | – | – | – | – | – | – | – | – |
| World Models | 20.19 | 20.19 | 20.69 | 20.70 | 20.87 | 20.45 | 20.68 | 20.37 | 20.32 |
| WTM (search + knobs) | 6.68 | 6.68 | 4.51 | 3.14 | 2.70 | 2.46 | 2.69 | 2.56 | 2.52 |
| WTM (no knobs) | 6.68 | 6.68 | 4.83 | 4.49 | 3.99 | 3.54 | 4.05 | 3.82 | 3.48 |

## CarRacing

### Mean 10-step error over 12 worlds, matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 |
|---|---|---|---|---|---|---|
| Nothing changes | 14.20 | – | – | – | – | – |
| World Models | 8.69 | 8.69 | 9.27 | 9.00 | 9.30 | 9.30 |
| WTM (search + knobs) | 7.14 | 7.14 | 1194 | 20966 | 21461 | 482 |
| WTM (no knobs) | 7.14 | 7.14 | 33.55 | 20.23 | 6.76 | 6.23 |

### Per world at n=20, matched set

| world | World Models | WTM (search + knobs) | WTM (no knobs) |
|---|---|---|---|
| AlwaysGas | 13.68 | 97.99 | 27.59 |
| FlipSteer | 6.87 | 4.60 | 4.61 |
| LowGrip | 11.03 | 30.24 | 30.24 |
| NoBrake | 11.87 | 16.95 | 14.73 |
| NoGas | 7.38 | 1.68 | 1.76 |
| NoSteer | 3.22 | 81.10 | 81.11 |
| StuckLeft | 13.02 | 146562 | 11.67 |
| StuckRight | 12.63 | 14.21 | 14.21 |
| SwapPedals | 6.17 | 0.30 | 0.65 |
| SwapPedalsWeakSteer | 6.52 | 0.29 | 0.68 |
| WeakGas | 4.32 | 1.64 | 1.67 |
| WeakSteer | 4.09 | 1.96 | 1.49 |

### Steps to recover (first n with 50% / 90% of the error drop from n=0 to n=100), matched set

| world | WTM (search + knobs) | World Models | WTM (no knobs) |
|---|---|---|---|
| AlwaysGas | 0 / 0 | 0 / 0 | 100 / 100 |
| FlipSteer | 20 / 50 | 0 / 0 | 20 / 20 |
| LowGrip | 0 / 0 | 0 / 0 | 0 / 0 |
| NoBrake | 100 / 100 | 0 / 0 | 20 / 20 |
| NoGas | 20 / 50 | 0 / 0 | 20 / 50 |
| NoSteer | 0 / 0 | 0 / 0 | 50 / 50 |
| StuckLeft | 0 / 0 | 0 / 0 | 0 / 0 |
| StuckRight | 0 / 0 | 0 / 0 | 0 / 0 |
| SwapPedals | 20 / 20 | 0 / 0 | 20 / 20 |
| SwapPedalsWeakSteer | 20 / 20 | 0 / 0 | 20 / 20 |
| WeakGas | 0 / 0 | 0 / 0 | 50 / 50 |
| WeakSteer | 50 / 50 | 0 / 0 | 0 / 0 |

### Repeat spread (mean over worlds, per adaptation repeat), matched set

| run | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 |
|---|---|---|---|---|---|---|
| world_models_normal | 8.05 | 8.05 | 8.36 | 8.08 | 8.27 | 8.29 |
| world_models_normal_r1 | 8.05 | 8.05 | 8.65 | 8.63 | 8.45 | 8.48 |
| world_models_normal_r2 | 8.05 | 8.05 | 8.75 | 8.49 | 8.95 | 8.98 |
| world_theory_model_normal | 7.06 | 7.06 | 8.74 | 6.42 | 6.25 | 5536 |
| world_theory_model_normal_r1 | 7.06 | 7.06 | 212 | 36690 | 29866 | 12.59 |
| world_theory_model_normal_r2 | 7.06 | 7.06 | 4248 | 6.48 | 7692 | 832 |
| world_theory_model_normal_noknobs | 7.06 | 7.06 | 8.62 | 6.47 | 6.43 | 7.24 |
| world_theory_model_normal_noknobs_r1 | 7.06 | 7.06 | 212 | 35.23 | 6.83 | 6.21 |
| world_theory_model_normal_noknobs_r2 | 7.06 | 7.06 | 13.22 | 5.91 | 6.38 | 6.21 |

### Mean 10-step error over 12 worlds, official set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 |
|---|---|---|---|---|---|---|
| Nothing changes | 11.21 | – | – | – | – | – |
| World Models | 7.50 | 7.50 | 8.02 | 7.77 | 8.02 | 8.03 |
| WTM (search + knobs) | 5.71 | 5.71 | 1435 | 19035 | 21467 | 6656 |
| WTM (no knobs) | 5.71 | 5.71 | 341 | 173 | 5.37 | 4.87 |

## Cheetah, independent replicate (faistos, separately trained memories, 1 adaptation repeat), matched set

| model | n=0 | n=1 | n=5 | n=20 | n=50 | n=100 | n=500 | n=2500 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| World Models | 11.22 | 11.22 | 12.39 | 10.74 | 10.63 | 9.79 | 5.61 | 3.17 | 2.38 |
| WTM (search + knobs) | 11.27 | 11.27 | 6.11 | 3.88 | 3.17 | 2.94 | 1.90 | 1.60 | 1.54 |
| WTM (no knobs) | 11.27 | 11.27 | 9.10 | 5.49 | 4.41 | 3.81 | 2.98 | 2.28 | 2.12 |

## Sensitivity and ablation (cheetah and hopper; one adaptation repeat per variant; matched set)

Each variant is compared with the main WTM and World Models on the same worlds (the main run's first repeat, which uses the variant's exploration seed). Mean 10-step error.

### Cheetah

| variant | worlds | n=0 | n=5 | n=20 | n=100 | n=500 | n=10000 |
|---|---|---|---|---|---|---|---|
| **held-out gate 0% (main: 2%)** | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| main WTM, same worlds | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| World Models, same worlds | 10 | 11.25 | 11.25 | 11.28 | 12.06 | 11.92 | 10.80 |
| **held-out gate 5%** | 10 | 11.26 | 6.30 | 3.82 | 2.65 | 2.35 | 1.87 |
| main WTM, same worlds | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| World Models, same worlds | 10 | 11.25 | 11.25 | 11.28 | 12.06 | 11.92 | 10.80 |
| **held-out gate 10%** | 9 | 11.11 | 6.80 | 4.00 | 2.71 | 2.30 | 1.80 |
| main WTM, same worlds | 9 | 11.11 | 6.62 | 4.07 | 2.81 | 2.40 | 1.85 |
| World Models, same worlds | 9 | 11.34 | 11.34 | 11.38 | 12.24 | 12.08 | 10.84 |
| **no fine-tune edit** | 10 | 11.26 | 6.14 | 4.23 | 3.66 | 3.24 | 3.19 |
| main WTM, same worlds | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| World Models, same worlds | 10 | 11.25 | 11.25 | 11.28 | 12.06 | 11.92 | 10.80 |
| **no re-link edit** | 8 | 12.04 | 5.94 | 5.05 | 4.01 | 3.20 | 2.21 |
| main WTM, same worlds | 8 | 12.04 | 6.04 | 4.12 | 2.85 | 2.51 | 1.96 |
| World Models, same worlds | 8 | 12.03 | 12.03 | 12.06 | 13.04 | 12.86 | 11.46 |
| **no settings edit** | 10 | 11.26 | 9.62 | 7.31 | 3.07 | 2.76 | 1.97 |
| main WTM, same worlds | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| World Models, same worlds | 10 | 11.25 | 11.25 | 11.28 | 12.06 | 11.92 | 10.80 |
| **edits need 20 transitions (main: 2)** | 9 | 11.60 | 11.60 | 10.80 | 2.81 | 2.31 | 1.85 |
| main WTM, same worlds | 9 | 11.60 | 6.20 | 4.11 | 2.78 | 2.32 | 1.85 |
| World Models, same worlds | 9 | 11.55 | 11.55 | 11.57 | 12.45 | 12.28 | 11.04 |
| **20 transitions and a 5% gate** | 10 | 11.26 | 11.26 | 10.57 | 2.88 | 2.47 | 1.86 |
| main WTM, same worlds | 10 | 11.26 | 6.14 | 3.89 | 2.70 | 2.33 | 1.87 |
| World Models, same worlds | 10 | 11.25 | 11.25 | 11.28 | 12.06 | 11.92 | 10.80 |

### Hopper

| variant | worlds | n=0 | n=5 | n=20 | n=100 | n=500 | n=10000 |
|---|---|---|---|---|---|---|---|
| **held-out gate 5%** | 10 | 12.34 | 12.22 | 11.32 | 8.70 | 8.13 | 7.65 |
| main WTM, same worlds | 10 | 12.34 | 12.42 | 11.32 | 8.62 | 8.08 | 7.70 |
| World Models, same worlds | 10 | 8.71 | 8.71 | 9.80 | 8.71 | 9.68 | 8.74 |
| **no fine-tune edit** | 10 | 12.34 | 12.42 | 11.12 | 8.62 | 8.08 | 7.80 |
| main WTM, same worlds | 10 | 12.34 | 12.42 | 11.32 | 8.62 | 8.08 | 7.70 |
| World Models, same worlds | 10 | 8.71 | 8.71 | 9.80 | 8.71 | 9.68 | 8.74 |
| **edits need 20 transitions (main: 2)** | 10 | 12.34 | 12.34 | 13.01 | 8.52 | 7.97 | 7.74 |
| main WTM, same worlds | 10 | 12.34 | 12.42 | 11.32 | 8.62 | 8.08 | 7.70 |
| World Models, same worlds | 10 | 8.71 | 8.71 | 9.80 | 8.71 | 9.68 | 8.74 |
| **20 transitions and a 5% gate** | 10 | 12.34 | 12.34 | 13.01 | 8.59 | 8.02 | 7.68 |
| main WTM, same worlds | 10 | 12.34 | 12.42 | 11.32 | 8.62 | 8.08 | 7.70 |
| World Models, same worlds | 10 | 8.71 | 8.71 | 9.80 | 8.71 | 9.68 | 8.74 |

## Base-model check: the unchanged normal world (no change, no adaptation)

10-step open-loop error of the two trained memories on the normal world itself, same unit as above. "official" = the held-out episodes of the training series; "matched" = 20 new episodes with uniformly random actions. A model that is already weak here cannot be rescued by adaptation.

| task | set | nothing changes | World Models | WTM | WTM early-stopped | WTM multi-step | World Models multi-step | WTM 1-step | World Models 1-step |
|---|---|---|---|---|---|---|---|---|---|
| Cheetah | matched | 19.79 | 2.64 | 2.36 | – | – | – | 1.45 | 2.22 |
| Cheetah | official | 8.04 | 1.03 | 0.79 | – | – | – | 0.55 | 0.84 |
| Walker | matched | 10.99 | 5.61 | 11.32 | 8.37 | 5.72 | 5.78 | 3.11 | 3.63 |
| Walker | official | 3.65 | 1.88 | 3.81 | 3.12 | 1.83 | 1.95 | 0.87 | 1.06 |
| Hopper | matched | 15.69 | 7.63 | 12.34 | 10.64 | 6.23 | 6.55 | 2.71 | 6.14 |
| Hopper | official | 5.08 | 2.66 | 3.16 | 3.11 | 1.79 | 1.97 | 0.70 | 2.07 |
| Finger | matched | 7.73 | 5.08 | 3.29 | – | – | – | 0.92 | 3.27 |
| Finger | official | 3.52 | 3.15 | 1.27 | – | – | – | 0.33 | 2.75 |
| Reacher | matched | 21.23 | 17.83 | 8.21 | – | – | – | 1.63 | 15.14 |
| Reacher | official | 8.09 | 15.32 | 4.03 | – | – | – | 0.69 | 14.07 |
| CarRacing | matched | 0.14 | 3.12 | 0.11 | – | – | – | 0.01 | 3.09 |
| CarRacing | official | 9.71 | 5.73 | 3.98 | – | – | – | 0.47 | 4.64 |

## Hedged start at n = 0 (every motor gain 0.5 until data arrives), matched set

Mean 10-step error before any data of the changed world, and per world. "Nothing changes" predicts no change.

### Cheetah

| world | nothing changes | World Models | WTM | WTM, hedged start |
|---|---|---|---|---|
| **mean** | 15.39 | 11.25 | 11.26 | 9.54 |
| Disable0 | 17.17 | 4.23 | 3.84 | 6.34 |
| DisableHalf | 10.78 | 7.68 | 8.02 | 5.56 |
| Flip0 | 18.01 | 10.49 | 12.53 | 9.60 |
| FlipAll | 17.35 | 31.28 | 31.82 | 20.95 |
| HeavyGravity | 18.21 | 22.00 | 19.62 | 18.75 |
| LowFriction | 18.78 | 2.93 | 2.80 | 6.96 |
| Swap03 | 17.86 | 8.62 | 8.19 | 8.64 |
| SwapSides | 17.79 | 15.44 | 15.81 | 12.23 |
| Weak3 | 16.58 | 2.56 | 2.20 | 4.86 |
| WeakAll | 1.41 | 7.30 | 7.72 | 1.54 |

### Hopper

| world | nothing changes | World Models | WTM | WTM, hedged start |
|---|---|---|---|---|
| **mean** | 10.74 | 8.71 | 12.34 | 9.56 |
| Disable0 | 11.57 | 6.48 | 10.20 | 8.77 |
| DisableHalf | 4.49 | 6.56 | 8.01 | 4.59 |
| Flip0 | 15.30 | 10.24 | 14.77 | 13.84 |
| FlipAll | 13.51 | 14.71 | 20.55 | 14.52 |
| HeavyGravity | 3.82 | 4.94 | 6.78 | 2.76 |
| LowFriction | 16.86 | 8.37 | 12.55 | 14.06 |
| Swap02 | 14.46 | 9.61 | 14.87 | 12.33 |
| SwapSides | 14.09 | 13.10 | 17.95 | 14.21 |
| Weak2 | 12.65 | 6.62 | 9.10 | 8.73 |
| WeakAll | 0.68 | 6.43 | 8.66 | 1.82 |

### Finger

| world | nothing changes | World Models | WTM | WTM, hedged start |
|---|---|---|---|---|
| **mean** | 5.11 | 6.90 | 8.34 | 6.86 |
| Disable0 | 2.23 | 5.85 | 7.62 | 4.54 |
| DisableHalf | 2.17 | 5.77 | 7.54 | 4.48 |
| Flip0 | 7.16 | 9.50 | 13.34 | 10.70 |
| FlipAll | 7.45 | 10.16 | 14.37 | 11.22 |
| HugeDamping | 0.40 | 6.09 | 6.57 | 3.51 |
| LowFriction | 7.87 | 5.14 | 3.25 | 6.81 |
| Swap01 | 7.78 | 8.10 | 10.39 | 9.40 |
| SwapSides | 7.60 | 7.99 | 10.23 | 9.24 |
| Weak1 | 6.87 | 4.60 | 3.24 | 5.64 |
| WeakAll | 1.54 | 5.83 | 6.81 | 3.05 |

