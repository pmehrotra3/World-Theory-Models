# Notes on the paper draft: "Theory-Based Dynamics Models for Continuous Control"

Source: the PDF draft "NEOT (2) copy.pdf" that the user shared in chat on 2026-11-20 (HalfCheetah version).
These notes are the architecture reference for `algorithms/world_theory_model/` (wtm.py, repair.py).
Where the CarRacing task description (Part 4b) differs from the draft, Part 4b wins; differences are listed at the end.

## 4.1 The model: f = <K, theta, l, u, mu, g, nu>
- **Codebook K** = {c_1..c_K}, K >= m, learned codes c_k in R^{d_c}, one per rule. A code says WHAT a rule does.
  Codes used by no action dimension are spare and can hold new rules.
- **Settings theta** = (theta_0, theta_1..theta_K, theta_r). theta_k in R^{d_theta} adjusts rule k (e.g. its
  strength): HOW the rule acts in the current world. theta_0 adjusts the background, theta_r the reward.
- **Links l**: {1..m} -> {1..K} or "none". Each action dimension follows one rule. An unlinked dimension has no effect.
- **Action network u** (shared by all rules): takes (code, setting, state, value of that one action dimension),
  returns an effect in R^{d_e}. Because u is shared, a new rule needs only a new code.
- **Mixing network mu**: turns the summed effect into a change of state.
- **Background network g**: the change of state when no action is taken, g(s; theta_0).
- **Reward network nu**: r_hat = nu(s, a, s_hat_next; theta_r). Kept separate from the rules.

## 4.2 One prediction step
1. Effect of each dimension (Eq. 8):  e_i = u(c_k, theta_k, s, a_i) - u(c_k, theta_k, s, 0),  k = l(i).
   The subtraction makes a zero action have exactly zero effect. Unlinked: e_i = 0.
2. Combine (Eq. 9):  E = sum_i e_i.  Effects are ADDED before mixing, so rules can be recombined after a re-link.
3. Next state (Eq. 10):  s_hat_next = s + g(s, theta_0) + mu(s, E) - mu(s, 0).  With no action only g moves the state.
4. Reward (Eq. 11):  r_hat = nu(s, a, s_hat_next, theta_r).

## 4.3 Training
- **Data**: episodes from many worlds with different physics; each transition stores its episode index j.
- **Rules** (Eq. 12): codes, u, mu, g and ONE setting per episode theta^(j) are trained together.
  Loss = sum_t ( ||s_hat_next - s_next||^2 + eta * ||theta^(j_t)||^2 ).
  The error is measured after dividing each state dimension by the typical size of its one-step change.
  The penalty keeps settings small, so settings hold only what differs between worlds; rules hold what is shared.
- **Links** are discrete, not trained. Fixed to l(i) = i during training. Spare codes get no gradient.
- **Reward** (Eq. 13): nu and theta_r trained with their own loss, sum_t (nu(s, a, s_next_REAL, theta_r) - r)^2.
  nu gets the REAL next state in training, so its error never reaches the codes or dynamics networks.
  One reward network and one theta_r serve all worlds of a task. In imagined rollouts nu gets the PREDICTED next state.
- **After training**: freeze codes and all networks, discard the per-episode settings. Fit ONE theta to transitions
  from the world the agent acts in, by gradient descent from zero with everything else fixed. This theta and
  l(i) = i are the starting theory. Errors on held-out transitions of this world give the noise floors
  eps_0 (state) and eps_0^r (reward).

## 4.4 Repair
- **Trigger**: after each step compare the state error of the newest transition with eps_0. If error > kappa * eps_0
  (kappa > 1), start a buffer B of transitions from the changed world. Repair after EVERY new transition until B
  holds n_B transitions. Each repair starts from the model BEFORE the change, so edits do not pile up.
- **Edits, always in this order** (Algorithm 1):
  1. Refit a setting (e.g. a motor weakens).
  2. Re-link an action dimension to another rule or to none (e.g. crossed motors, a failed motor).
  3. Add a rule from a spare code (an action has a new effect no rule explains).
  4. Fine-tune the codes and networks (last resort).
- **Algorithm 1**:
      E0 = Err_s(f, B) - eps_0
      for edit type in (setting, re-link, new rule, fine-tune):
          repeat: find the edit of this type with the lowest error on B; apply it if it passes Eq. 14
          until no edit of this type passes
          if Err_s(f, B) - eps_0 < 0.2 * E0: return f
      return f
- **Acceptance (Eq. 14)**: keep an edit that lowers the error from E to E' only if
      E - E' >= max( alpha * (E - eps_0), beta * E0 ).
  Each kept edit must remove a clear share of the remaining excess error (rejects edits that only fit noise).
- Settings refit and new rule need >= 2 transitions; fine-tune needs >= 5.
- **Task change**: if only the REWARD error rises above kappa * eps_0^r, refit theta_r alone.

## 4.5 The agent (Algorithm 2)
- PPO policy and value function trained on imagined rollouts: each starts from a real state in D, runs H steps
  through the model, rewards from nu. Short rollouts keep model errors from compounding.
- Rounds: collect episodes with pi, add to D, retrain the model, retrain pi.
- After each repair: fine-tune pi with PPO in the repaired model, rollouts starting from the states in B.
  No new real interaction is needed for the policy to adapt.
- Loop: execute a ~ pi(s); x = (s, a, r, s'). If B is not empty or Err_s(f, x) > kappa*eps_0: add x to B,
  f = REPAIR(f_old, B, eps_0), fine-tune pi; when |B| = n_B: f_old = f, B = empty.
  Else if Err_r(nu, x) > kappa*eps_0^r: refit theta_r, fine-tune pi.

## 5 HalfCheetah results in the draft (for orientation, not our target numbers)
- Normal world: accuracy 0.972 (theory) vs 0.937 (plain); PPO return 675 vs 693; planner 393 vs 135.
- After a change, from 1 transition: accuracy on the changed joint 0.23 -> 0.85. With 20 transitions PPO in the
  repaired model closes about 40% of the gap to an oracle trained with 200k real transitions.
- Repair edited exactly the changed motors in 19-20 of 24 runs.
- Accuracy = share of predictions within half a typical one-step change.

## How the CarRacing version (task Part 4b) differs from the draft
| Draft (HalfCheetah) | CarRacing version |
|---|---|
| State s is the true robot state | State is the VAE latent z (32 numbers); m = 3 actions (steer, gas, brake) |
| No memory | An LSTM memory (256 units) with input [z_t, E_t]; every network also receives h_t |
| Predicts s_next directly | Predicts the NORMALIZED change of the latent mean: g + mu(z,h,E) - mu(z,h,0); target (mu_next - mu_t)/std(delta mu); inputs use sampled z |
| Minibatches of single transitions | Whole-episode sequences, same batch/optimizer/clipping as the MDN-RNN |
| nu(s, a, s_next, theta_r) | nu(z_t, a_t, z_hat_next, h_next.detach(), theta_r); trained on the real next mean, h detached |
| Repair triggered online by kappa*eps_0, buffer up to n_B | Rounds at fixed n in {0, 1, 5, 20, 50, 100} real transitions since the change; each repair starts from the pre-change model |
| No memory to replay | Store (h, c) with each transition; replay the buffer in order; LSTM frozen except in fine-tuning |
| Sizes: not given in the draft | K = m + 2 = 5, d_c = 16, d_theta = 2, d_e = 64, MLPs 256 wide (u: 2 layers, mu: 3, g: 2, nu: 2), SiLU, eta = 1e-3, alpha = 0.1, beta = 0.05 |
| Edit order fixed: setting first | Also run re-link first on SwapPedals (in HalfCheetah, settings-first absorbed a swap) |

## Still not specified anywhere (my choices will be listed in DEVIATIONS.md)
- How "find the edit of this type with the lowest error" enumerates candidates: which settings are refit together,
  which re-links are tried (single dimension to another rule / to none, or also swaps of two dimensions).
- How a new rule's spare code is initialised and trained (code only, or code + its setting).
- Optimizer, steps and learning rate of fit_theta, new-rule training and fine-tuning.
