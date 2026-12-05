# PROGRESS

## RUNNING JOBS (2026-12-04 09:10 UTC) - READ FIRST
- NONE. The probe study is complete (62/62 worlds; reacher and car re-run after the read-out fix), the WTM-vs-WM page
  is at version 6 with all strips carrying the reconstruction row, the paper (paper/main.pdf, 18 pages) and the report
  material include the probe scores; everything committed and pushed. Nothing runs on faistos or CHTC.

## PROBE STUDY (history, 4 Dec)
- PROBE STUDY (user, 4 Dec: "do on chtc"): a post-hoc second score that separates motion from looks, because the
  Walker Disable0 strip shows the WTM pose right while the latent number says World Models wins. scripts/14_motion_score.py
  (pose error through a fixed linear read-out code -> MuJoCo state, pixel error vs real and vs the VAE reconstruction,
  latent error as before) + scripts/11_filmstrip.py --recon-row (row 2 = shared VAE reconstruction) on CHTC:
  cluster/{probe.sub,run_probe.sh,make_jobs_probe.sh}, one job per world (62), outputs/probe/probe_<task>_<world>.tar.gz.
  Smoke test on faistos passed (walker Disable0: read-out R^2 0.93-0.96 on height/hips/knees; WTM n=20 wins pose
  0.545 vs 0.587 and pixel 0.0072 vs 0.0083 while losing latent 4.55 vs 3.98). SUBMITTED 06:05 UTC: clusters 9195835
  cheetah, 9195836 finger, 9195837 hopper, 9195838 reacher, 9196042 walker (10 jobs each), 9196043 car (12 jobs), all
  submitted by 06:12 UTC (the AP's stray carracing_* copies were deleted and the car folder re-synced from
  adapt_car_final before the car submit). Collect with cluster/collect_probe.sh, summarise with
  scripts/15_probe_summary.py (tested on the smoke CSV).
  07:02 UTC: the CHTC ssh master DIED (control socket gone) with 42 of 62 results in and 20 jobs running; one login
  attempt failed (gssapi/keyboard-interactive). DO NOT retry logins: ask the user to open a new master (Duo), then
  `ssh -O check chtc`, collect_probe.sh, 15_probe_summary.py, paper/make_figures.py, fill paper/sections/probe_text.tex,
  republish the WTM-vs-WM page section 4.
- COURSE REPORT + SLIDES (user, 4 Dec): report/main.tex (CS 839 format: 2 columns, 1-inch margins, question /
  hypotheses / accept-reject / ablation / sensitivity / hyper-parameters / AI usage) and report/slides.tex (beamer,
  9 slides for the 5-minute lightning talk); both read ../paper/tables and ../paper/figures; build with tectonic.
- PAPER (user, 4 Dec): paper/main.tex + sections/ in the ICML 2026 format of the user's draft "Theory-Based Dynamics
  Models for Continuous Control"; every table/figure from paper/make_figures.py (report_data.json, probe_data.json);
  builds with `cd paper && tectonic -X compile main.tex` (17 pages).
  Results: outputs/probe/probe_<task>_<world>.tar.gz (runs/<task>/motion_normal/<world>.csv + _readout.json,
  figures_probe[_ms]/). Reported NEXT TO the fair test, never instead (post hoc).
- The main study stays final: report material and results page version 23; the WTM-vs-WM page
  https://claude.ai/artifact/Lqe4kExpmc4CWxib6LVYSm (version 4). GitHub private repo pushed to e471ae8 (4 Dec).

## MUJOCO TASKS (2026-11-24) - user said "yes sure this works, build everything"; CPU LIMIT NOW 100 CORES
- One self-contained folder per environment (user instruction): envs/{carracing,cheetah_run,walker_walk,hopper_stand,
  finger_spin,reacher_easy}, configs/<env>/, runs/<env>/. Every script takes --env. The common envs/dmc (51 tasks) is
  in .claude/archive/envs_common_dmc (laptop and faistos).
- Action repeat 2 -> 500 actions per episode. action_mapping identity. CMA-ES: 100 generations.
- 07_adapt: rounds [0,1,5,20,50,100] transitions, then episode_rounds [1,5,20] whole episodes (segments of 50).
- 05 --change X = retrain the controller in an altered world (warm start), output in <run>/retrain/X/.
- CarRacing proven unchanged (12 returns identical). 35 tests pass with CUDA_VISIBLE_DEVICES="" (GPU 0 can be full).
- Rendering needs MUJOCO_EGL_DEVICE_ID: check nvidia-smi first; on 11-24 device 3 = physical GPU 0.
- Plan: per task collect -> VAE -> encode -> 3 memories (GPU, parallel) -> 3 controllers (100 cores, one at a time)
  -> evaluation in normal + altered worlds -> adaptation -> retraining for Swap* and Disable0.

## THREE ALGORITHMS (2026-11-23 23:40 CST)
- algorithms/: world_models, world_theory_model (normal, no aux head code), world_theory_model_aux. --algo takes these
  names. Runs renamed: wm_cmaes->world_models, wtm_cmaes->world_theory_model, wtm_aux2->world_theory_model_aux,
  wtm_aux->ablation_aux_weight1, wtm_actmem->ablation_normal_action_input, *_s1->*_controller_seed1. Same on faistos.
- Split verified: all 5 trained memories give bit-identical outputs; 28 tests pass.
- BASELINE (nothing changes): SwapPedals held-out set is useless (95% still frames, baseline beats all models).
  Normal/WeakGas: WTMs beat baseline and MDN-RNN to 10 steps; MDN-RNN is ahead at 30 steps in the normal world.

## LAYOUT CHANGE (2026-11-23 23:30 CST) - read first; older paths below use the OLD names
- The repository was cleaned into a finished product on the user's request. This file, DEVIATIONS.md and
  paper_method_notes.md now live in .claude/. Development configs, job scripts, diagnostics, logs and runs are in
  .claude/archive/ (moved, nothing deleted). The gates no longer apply: never bring them back into the project.
- runs/pilot -> runs/carracing; configs/experiment_pilot.yaml -> configs/experiment.yaml;
  world_theory_model_aux2.yaml -> world_theory_model_strong_aux.yaml; runs/gate1 -> runs/official_weights_check;
  diag_prediction_examples.py -> 09_prediction_examples.py; 09_report.py -> 10_report.py. Same layout on faistos.
- runs/<wm,wtm,wtm_tau*,wtm_fresh_noise,wtm_actmem_s1> and phase2_v1_dream_adapt are in .claude/archive/.
- The report text was corrected (it no longer claims faster adaptation). 20 tests pass after the change.
- Keep project comments free of gates, run history, user decisions and server names.

## WHERE THINGS RUN (read this first)
- ALL code and config changes are made on the laptop FIRST, in `~/Desktop/World Theory Models` (the project root),
  then synced to the server. Never edit code on the server (user instruction, 2026-11-20).
- NOTHING is run on the laptop: no experiments, no tests, no data collection (user instruction, 2026-11-20).
- Everything runs on **faistos**: `ssh faistos` (user pmehrotra3). Project copy: `~/world_theory_models`.
  Python: `.venv/bin/python` (3.12). Its clock is UTC (laptop CST + 6 h).
- Limits on faistos (shared machine, 128 logical cores, 4 x RTX 6000 Ada): use at most **80 CPU cores** in total.
  Use the GPUs for whatever is better on a GPU (VAE, encoding, memory-model training, PPO in the dream).
  The GPUs are shared and busy: before a GPU job, pick the GPU with the most free memory (`nvidia-smi`).
  Only about 30 GB of disk is free: keep an eye on `df -h ~`.
- obsidian is no longer used. Its project folder was deleted on the user's request (2026-11-20).
- Sync code laptop -> faistos before starting a job (ALWAYS exclude `runs`, or remote logs get overwritten):
  `rsync -az --exclude 'runs' --exclude '__pycache__' --exclude '.venv' --exclude '.DS_Store' ./ faistos:world_theory_models/`
- Start jobs detached, so ssh returns at once:
  `ssh faistos 'cd ~/world_theory_models && nohup .venv/bin/python scripts/X.py ARGS > runs/logs/NAME.log 2>&1 < /dev/null & echo $!'`
- Check jobs: `ssh faistos 'ps -p PID; tail -30 ~/world_theory_models/runs/logs/NAME.log'`.
  (Do not use `pkill -f` / `pgrep -f <script name>` inside an ssh command or a chain script: the pattern also matches
  the ssh / sh -c command line itself. pkill killed ssh once; a `while pgrep -f` wait loop deadlocked three chains
  on 2026-11-21. Use `kill PID` and `while kill -0 PID` waits.)
- Run tests on faistos: `ssh faistos 'cd ~/world_theory_models && .venv/bin/python -m pytest tests/ -q'`.
- EVERY wake-up, bring results back to the laptop (user instruction): logs, CSVs, PNGs, figures, checkpoints,
  everything except the raw episode frames:
  `rsync -az --exclude 'pilot/shared/*/episodes' faistos:world_theory_models/runs/ ./runs/`

## CURRENT STAGE
GATE 3 (paper's controller, CMA-ES in the real env, 100 episodes, same seeds) - COMPLETE FOR FOUR AGENTS:
    WM 889.9 +- 59.7 | WTM [z,E] 869.4 +- 64.8 | WTM [z,a] 843.7 +- 106.8 | WTM [z,a]+aux head 873.4 +- 74.5
  (mean-solution checkpoints at gens 25/50/75/100/125/150: WM 801/?/?/864/850/853; aux 711/828/838/861/857/860)
  The auxiliary head (W19) lifted the [z, a] WTM by 30 points to within 16 of World Models: inside one-run noise.
  Error bars (second CMA-ES seed for WM and wtm_aux) are queued (errorbar_chain) and decide whether any gap is real.
GATE 4 (corrected pass, W21 held-out acceptance + W22 fixed controller) DONE 14:12 CST for World Models and three
  WTM versions ([z,E] wtm_cmaes, [z,a] wtm_actmem, [z,a]+aux wtm_aux): CSVs, figures with every version on one
  plot, summary_table.csv ("first n within tolerance of best"), and the HTML report reports/final_report.html.
  Error bars done (two CMA-ES seeds: WM 884, WTM aux 877 on average). See the 14:20 LOG entry for findings.
PILOT COMPLETE 18:10 CST: wtm_aux2 controller 882.2 +- 65.2 (best WTM, 8 below WM), its Phase 2 done, figures
  with 4 WTM versions, report rebuilt (reports/final_report.html, 3.7 MB), 20 tests pass. NOTHING RUNNING.
  Possible follow-ups (user's call): LowGrip as a change that keeps the car moving; second seeds for wtm_aux2 and
  the Phase 2 episode; controller adaptation that works (real-env CMA-ES from the parked controller).
USER'S FINAL EXPECTATION (13:20 CST): complete WM and WTM implementations on CarRacing (VAE, MDN-RNN / WTM memory,
  controller), trained and run on normal CarRacing and on changed versions; report (1) controller reward,
  (2) next-state prediction error, (3) how much experience each needs to learn the change. "Compare World Models
  with the different versions of WTM" (not only wtm_aux).
DELIVERABLES: Gate 3 table above; sweep table (8 changed envs); Phase 2 CSVs + figures for all versions
  (runs/pilot/figures, ~15:45 CST for 3 WTM versions); DEVIATIONS.md (#1-#25, W1-W22); PROGRESS.md.
  First Phase 2 pass (dream controller adaptation, buffer-only acceptance) kept in runs/pilot/<run>/0/phase2_v1_dream_adapt.
OPEN (user decisions): LowGrip as a second change (WeakGas is too mild to need repair); extending World Models'
  rounds past 100 transitions if it never learns the change inside one episode.
## RUNNING JOBS (faistos, 2026-11-23 18:15 CST): NONE. phase2_all_chain finished "ALL DONE (phase2 all)" 18:10 CST.
## (history of the last chain)
- phase2_all_chain.sh (PID 723952, log runs/logs/phase2_all_chain.log): waits for the wtm_aux_s1 seed (PID 3297495,
  gen 145/150) -> 100-episode evals of wm_cmaes_s1 and wtm_aux_s1 (error bars) -> renames the first Phase 2 pass
  to phase2_v1_dream_adapt -> corrected Phase 2 (W21 + W22) for wm_cmaes, wtm_cmaes, wtm_actmem, wtm_aux (2 jobs
  at a time, 40 eval workers each) -> 08_figures with all 3 WTM versions (~15:45 CST) -> wtm_aux2 CMA-ES + eval
  (80 workers, ~3.5 h) -> wtm_aux2 Phase 2 -> figures with 4 WTM versions ("ALL DONE (phase2 all)", ~19:30 CST).
  Logs: phase2_07_<run>_<change>[_relink_first].log, phase2_08_figures_all.log, cmaes_05/06_wtm_aux2.log.
- Error bars DONE 13:33 CST: wm_cmaes_s1 878.2 +- 67.6, wtm_aux_s1 879.6 +- 90.7 (100 episodes each).
- phase2_all_chain RESTARTED 13:40 CST (new PID 849846, same log) after the evaluation-reuse fix in 07_adapt.py
  (see LOG); it skips the finished seed evals and redoes Phase 2 from wm_cmaes. Expected: figures with 3 WTM
  versions ~15:15 CST, then wtm_aux2 CMA-ES (~3.5 h) + its Phase 2 + 4-version figures ~19:30 CST.
  After each figures step: rerun `scripts/09_report.py` on faistos and copy reports/final_report.html back.
- 04_train_memory wtm_aux2: FINISHED 11:12 CST (DONE). Held-out at step 4000: state 0.590, reward 0.1744
  (wtm_aux: 0.604 / 0.175; wtm_actmem: 0.645 / 0.1755); speed probe R^2 0.713 (aux 0.724, actmem 0.732);
  epsilon_0 state 0.505, reward 0.184. Checkpoint 5.5 MB copied to the laptop. 20 tests pass.
- aux_chain: FINISHED 06:51 CST (CMA-ES, eval, Phase 2 for wtm_aux, figures with --wtm-run wtm_aux).

## PHASE 2 RESULTS FOR wtm_aux (CSVs in runs/pilot/wtm_aux/0/phase2/*/adapt_results.csv; figures redrawn)
- SwapPedals, settings first: return -92 at every n. Settings refits accepted at n>=5; the changed-world held-out
  native error went 0.04 -> 0.086 (n=5) -> 159.9 (n=20) -> 5.0 -> 1.2: the refits fit the buffer and wreck the model.
- SwapPedals, re-link first: n=5 found the swap (dim1->rule2, dim2->rule1) then added dim1->rule0 -> links [0,0,1];
  n>=20: dim1->rule0, dim2->rule0 -> links [0,0,0] (both pedals on the steering rule). Held-out native error 0.2-8.3.
  Return -92 throughout (the dream CMA-ES never produced a driving controller from the parked one).
- WeakGas: n=0: 871.7 (WM 880); n=5: 876; n=20: 554; n=50: 818; n=100: 785. Held-out native error 0.13 -> 1.9-8.4
  after settings refits. The model does not need repair here and repair makes it worse.
- CONCLUSION: the acceptance rule (buffer error only) over-fits 5-20 transitions. Implemented W21 (held-out check,
  config repair.holdout_check, default on) and phase2.adapt_controller (default true; false keeps the Phase 1
  controller). Both are in the code, synced, tests pass (see LOG). A corrected Phase 2 rerun (~1 h, needs the 80
  cores now used by the error-bar seeds) waits for the user's go.
## REWARD MODEL FIX (2026-11-20 15:20 CST) - read before touching rewards
A test run of PPO in the WM dream showed +2.2 predicted reward per step (real is about 0). Diagnosis on real data:
- The MDN-RNN reward head was trained on the real next latent MEAN, but the WM dream gives it an MDN SAMPLE.
  Real-data reward error: 0.26 with means, 17.6 with sampled latents. Fix: train it on the sampled next z
  (`reward_head_next_latent: sampled` in configs/world_models.yaml). DEVIATIONS.md #18.
- Off-field steps were masked out of the reward loss, so the head was undefined there (+0.56 per step) and 29% of
  dream starts were off-field. Fix: off-field reward target is -0.1 (data.py OFF_FIELD_REWARD, both copies), and
  collect_start_states drops off-field starts (dream_env.py, both copies). DEVIATIONS.md #16.
- Reward head quality even on means is modest: error 0.259 vs variance 0.372 (about 30% explained); tile bonuses are
  on only 2.9% of steps. Watch this at Gate 3.
- The runs trained before the fix are kept (not deleted) on faistos in runs/old_reward_mask_version/.
- After the WM retrain: re-run `05_train_controller.py --algo wm` and check "mean dream reward/step" is near the real
  mean (about 0 for random driving, and it should RISE during PPO), then `06_evaluate.py --algo wm`.
  That run is a code test and an early look at the Gate 3 risk; the official Gate 3 needs both algorithms.

## EARLY RESULT (not the Gate 3 result; Gate 3 needs both algorithms)
WM retrained with the reward fix: held-out state loss 0.948, reward loss 0.1745, speed probe 0.731 (z alone 0.362).
WM PPO in the dream (2M imagined steps, 95 s): mean dream reward/step rose from 0.00 to about 0.03-0.05.
WM real evaluation, 100 episodes, CarRacingWM-v0: **563.3 +- 244.9** (runs/pilot/wm/0/eval_CarRacingWM-v0.txt).

## CODE WRITTEN SO FAR (20 tests pass on faistos)
Both algorithm folders: data.py, dream_env.py (MemoryModel, collect_start_states, DreamEnv), ppo.py, real_env.py,
vision/vae.py. WM: memory/mdn_rnn.py, controller/linear.py. WTM: memory/wtm.py, memory/repair.py (ported from
neotm.py; + pair swaps, see DEVIATIONS W8), controller/policy.py. Scripts 01-06 (05: ppo only, cmaes raises).
Tests: envs, vae shapes, port, wtm zero action, wtm relink, wtm repair.
Also written: world_models/memory/adapt.py, scripts/07_adapt.py, envs change switch (apply_change_to_env).
STILL TO WRITE: scripts/08_figures.py, world_models/controller/cmaes.py.

## FINISHED JOBS
- 01_collect seed 0 on faistos: DONE 20:31 UTC. 1000 episodes, 707 MB, runs/pilot/shared/0/episodes.
- 02_train_vae seed 0: DONE 21:00 UTC, 10.8 min on GPU. Held-out loss per epoch 27.26 -> 21.64 (recon 10.39 -> 5.26,
  KL 16.9 -> 16.4, floor is 16). runs/pilot/shared/0/vae.pt; vae_reconstructions.png looks right (road, car,
  grass, black off-map frames; grass patches blurred as expected).
- 03_encode seed 0: DONE 21:00 UTC with the FINAL vae.pt (a first run at 20:59 used a mid-training checkpoint by
  my mistake and was overwritten). series.npz: mu (1000, 1000, 32), 50 held-out episodes, mean sigma 0.76.
- (superseded, kept in runs/old_reward_mask_version/) 04_train_memory --algo wm seed 0: DONE 21:10 UTC, 9.5 min. Held-out state loss 0.979 -> 0.948 (falling smoothly
  every 500 steps, no sign of overfitting), reward loss 0.251 -> 0.246. runs/pilot/wm/0/memory.pt.
  SPEED PROBE: R^2 from [z, h] = 0.731, from z alone = 0.362.
- 01_collect --normal-world + 03_encode --normal-world: DONE 21:07 UTC. 100 episodes in CarRacingWM-v0,
  series_normal.npz (20 held-out). Used by the WTM's finish_training.
- pytest on faistos: 17 passed (envs, VAE shapes, port, WTM zero action, WTM re-link).
- PyTorch on faistos is 2.14.1+cu126 (GPU works).

## GATE RESULTS
- Gate 1 (official weights in PyTorch, 100 episodes, CarRacingWM-v0, seeds 1000-1099): **772.8 +- 72.2**
  (min 576.5, max 910.5; paper 906 +- 21 on CarRacing-v0). Threshold 800 -> below it, but the user said "go with 1" (2026-11-20): **PASS, ACCEPTED BY USER**. Continue to Gate 2.
  What passed: all official weights load with matching shapes; VAE reconstructions look right
  (runs/gate1/vae_reconstruction.png, pixel MSE < 0.01); MDN-RNN one-step loss on real next z is 0.99 (the level the
  official training reaches) vs 1.28 for a "nothing changes" baseline; decoded predictions are plausible
  (runs/gate1/rnn_one_step_prediction.png).
  Diagnostic (50 episodes each, seeds 2000-2049):
    official preprocessing   772.3 +- 81.4 | 87.2% of tiles visited | 6/50 laps finished | mean speed 44.4
    our plain preprocessing  737.5 +- 86.6 | 83.7% of tiles         | 2/50              | mean speed 42.2
    official, mu instead of sampled z  703.8 +- 89.9 | 80.4%        | 1/50              | mean speed 40.1
  Best guess: the port is right, and the agent is simply slower in CarRacing-v3. It does not crash; it runs out of
  the 1000 steps after about 87% of the track, where the paper's agent finished the lap in about 900 steps.
  The score moves with small pixel changes (official vs plain preprocessing: 35 points), so the likely cause is the
  different renderer (v3 draws with pygame and anti-aliased down-scaling; v0 drew 96x96 directly with OpenGL), which
  shifts the frames away from what the official VAE and controller were trained on. Not ruled out: a physics
  difference between v0 and v3, or a small remaining difference in my emulation of scipy's imresize.
  Note: Part 7 of the task says "v3 differs, so report the number rather than forcing it"; loop.md says 800.
- Gate 2 (our VAE + memory): **PASS, ACCEPTED BY USER** 2026-11-21 ~01:50 CST (probes below 0.8, see checks). Checks:
  * VAE reconstructions sane: PASS (runs/pilot/shared/0/vae_reconstructions.png; held-out loss 27.3 -> 21.6).
  * Held-out losses stable: PASS. WM state loss 0.979 -> 0.948 (falls at every check). WTM held-out state error
    0.806 -> 0.676 (falls until the reboot, flat at ~0.67 after the resume). Reward losses 0.175 (WM), 0.177 (WTM).
  * Linear probe [z, h] -> car speed, R^2 on held-out episodes: WM **0.731**, WTM **0.757**; z alone 0.36 for both.
    BELOW the 0.8 line in loop.md -> the gate waits for the user. The memory doubles the speed information.
  * WTM after training (normal world, 80 fit / 20 held-out episodes): epsilon_0 = 0.548, epsilon_0 reward = 0.201.
    The fitted settings theta are small (|theta| < 0.2) and change the normal-world error by < 1% (0.550 -> 0.548):
    the settings carry almost nothing for the standard car. Expected if the standard car sits in the middle of the
    training range, but it means the "settings" repair edit has little to work with. Tell the user.
  * WTM reward network refitted (DEVIATIONS W11): reward loss 0.165 on training rows; on the smoke copy the dream
    reward dropped from +0.73 to about -0.02 per step. Not yet checked on the FINAL model (needs 05 = past the gate).
- Gate 3 with the ORIGINAL controller (CMA-ES in the real env, DEVIATIONS #24-25), 100 episodes each: WM 889.9 +- 59.7,
  WTM [z, E] 869.4 +- 64.8, WTM [z, a] 843.7 +- 106.8, WTM [z, a] + auxiliary head 873.4 +- 74.5 (2026-11-23).
- Gate 3 (PPO in the dream, 2M imagined steps each, then 100 real episodes in CarRacingWM-v0, same seeds):
  **WM 563.3 +- 244.9, WTM 273.9 +- 173.3** (2026-11-21 01:55 CST). Recorded; per loop.md the gate continues.
  The task expected them to be similar; they are not. One seed, one PPO run each, and PPO noise alone is about
  +-200 (see the WeakGas rounds), so the gap is suggestive, not established. WTM dream reward/step started at 0.01
  and rose to 0.06 (WM: 0.00 -> 0.03-0.05), so the WTM reward fix holds on the final model.
- Gate 4, CORRECTED PASS (W21 held-out acceptance, W22 fixed controller; WM vs four WTM versions; 2026-11-23 18:10 CST):
  **DONE**. CSVs runs/pilot/<run>/0/phase2/{SwapPedals,SwapPedals_relink_first,WeakGas}/adapt_results.csv; figures
  with every version on one plot + all_results.csv + summary_table.csv in runs/pilot/figures; report
  reports/final_report.html. Normal-world returns (100 episodes): WM 889.9 (2nd seed 878.2) | WTM [z,E] 869.4 |
  [z,a] 843.7 | [z,a]+aux 873.4 (2nd seed 879.6) | [z,a]+strong aux 882.2. Phase 2 10-step error at n=0/100,
  SwapPedals: WM 2.86/2.86 (37.5 at n=20 after fine-tune); [z,E] 0.75/0.47 (re-link first: 0.031 at n=20-50);
  [z,a] 0.064/0.029; aux 0.049/0.049; aux2 0.038/0.117. WeakGas: WM 3.5/15.1; [z,E] 1.26/1.30; [z,a] 1.06/1.40;
  aux 0.96/0.96; aux2 0.99/0.99. Returns: SwapPedals -92/-93 for all (fixed controller); WeakGas WM 879-882,
  [z,E] 833 -> 846-865, [z,a] 833 flat, aux 872 flat, aux2 883 flat.
- Gate 4, FIRST VERSION (WM wm_cmaes vs WTM wtm_actmem [z, a], paper's controller, fixes W16-W18, 50 eval episodes
  per round; 2026-11-22 21:06 CST): CSVs runs/pilot/<run>/0/phase2/<change>/adapt_results.csv, figures
  runs/pilot/figures/*.png (+ all_results.csv). Findings:
  * Prediction (Figure 1): WTM far better at every n (10-step error 0.03-0.07 vs WM 2.9; WeakGas 1.1-1.4 vs 3.5).
    WM fine-tuning makes its model 6-13x WORSE whenever accepted (n=20, 100 SwapPedals; n=20, 50 WeakGas).
  * Return (Figure 2): SwapPedals stays parked (-92) for both at every n. WeakGas: adaptation HURTS both: WM 880 ->
    445/384 when fine-tuned; WTM 833 -> 574/619/404/579 after settings refits. Rounds with an unchanged model keep
    the high return, so the damage comes from the CONTROLLER adaptation in the dream (20 CMA-ES generations,
    sigma 0.02) and, for WM, also from the fine-tuned model. Dream-based controller adaptation is harmful here.
  * Repair edits: settings-first order never re-links. Re-link-first at n=5 found the swap (dim1->rule2, dim2->rule1)
    but then ADDED a wrong re-link (dim1->rule0) and a settings refit; links ended [0,0,1]; held-out error rose
    (0.042 -> 0.085). Repair over-fits the 5-transition buffer: the acceptance test on buffer error is too loose, or
    a held-out check per edit is needed. At n=100 only settings were kept.
  * Status: the figures exist (Gate 4 technically met), but the Phase 2 story is not yet the one the paper needs.
    Pending: wtm_aux results; then the user decides on repair/adaptation fixes (held-out acceptance test, stronger or
    no dream controller adaptation, LowGrip as a second change).

## BLOCKERS
(none open)
- RESOLVED 2026-11-21 13:30 CST: ssh to faistos was unreachable 03:43-13:30 CST while the machine stayed up (uptime
  19 h, no reboot) and answered ping: a block/filter of port 22 from this laptop's network, not a crash. Jobs ran on.
  Lesson: a long ssh outage does not mean the jobs died; keep trying once per wake-up.

## DONE SO FAR (files)
- configs/ (3 yaml), requirements.txt, README.md, DEVIATIONS.md, references/paper_method_notes.md
- envs/: preprocess.py, base.py, randomized.py, changed.py, __init__.py (10 registered IDs)
- algorithms/world_models: data.py, dream_env.py (MemoryModel base class only), vision/vae.py, memory/mdn_rnn.py,
  controller/linear.py
- algorithms/world_theory_model: data.py, dream_env.py (base class only), vision/vae.py (own copy),
  memory/wtm.py (model, loss, dream step, fit_theta, finish_training)
- scripts/01_collect.py, 02_train_vae.py, 03_encode.py, 04_train_memory.py
- tests/: test_envs, test_vae_shapes, test_port, test_wtm_zero_action, test_wtm_relink

## STILL TO WRITE
DreamEnv + ppo.py (both folders), world_theory_model/memory/repair.py, world_theory_model/controller/policy.py,
world_models/memory/adapt.py, world_models/controller/cmaes.py, scripts 05-08.

## NOTES FOR LATER STAGES
- Official random policy: set_model_params divides the random VAE/RNN weights by 10000 (vae.py line 150, rnn.py
  line 226), so only the controller is really random. 01_collect.py copies this.
- With full_episode=True about 1/3 of random episodes drive off the playfield and then get reward -100 on EVERY
  step. The episode files store the real "terminated" flag; the reward heads must mask steps after the first one.
- car_dynamics limits the front wheel angle to +-0.4, so steering commands above 0.4 saturate. WeakSteer (x0.5)
  and steering gains above 0.4 therefore only matter for small commands. Tell the user before using WeakSteer.
- gymnasium is 1.4.0 on faistos (1.2.3 on the laptop). CarRacing-v3 in both.
- 217 episodes collected on the laptop before the "run on obsidian" instruction are in runs/pilot/shared/0/episodes
  on the laptop. They are unused; never delete them without asking.

## CORRECTIONS (2026-11-23 23:13 CST) - these OVERRIDE the older LOG / GATE 4 text and reports/final_report.html
- Correct SwapPedals links are [0,2,1]. WTM [z,E] re-link-first at n=20 gave [-1,2,2] (steer unlinked, both pedals
  on the brake rule): NOT the right repair, although its error fell. Only wtm_aux2 reached [0,2,1], at n=100, with
  no error gain. The first wtm_aux pass found the swap at n=5 and then over-edited it.
- Repair DOES damage models: on WeakGas every WTM version had a round with a higher 10-step error (up to ~2x).
- No evidence yet that the WTM adapts faster: error is usually lowest at n=0 ("first n = 0" = no learning measured).
- The WTM-vs-WM error gap exists in the normal world too and may reflect the "predict a change" design. A
  "nothing changes" baseline was NEVER run. "The random driver mostly brakes" was never tested.
- "890 vs 882" is WM vs the best of 4 WTM versions. Example start frames were moved to 60,130 after 100,400,700
  were mostly off the track. The aux SwapPedals/WeakGas returns quoted in chat were 50-episode Phase 2 values.
- wtm_cmaes/0/phase2_v1_dream_adapt holds PARTIAL output of a killed job, not a first pass.
- Coverage: 8 changed envs exist (not 12). Zero-shot missing for wtm_aux and wtm_aux2 in all 8 (16 evals).
  Phase 2 done only for SwapPedals and WeakGas (6 envs missing). The report is NOT corrected yet.
- Remote: github.com/pmehrotra3/World-Theory-Models (private), all faistos files copied and pushed (9c3b9c0).

## LOG (newest first)
- 2026-12-04 06:00 UTC — Probe study started (see RUNNING JOBS): 14_motion_score.py written, 11_filmstrip.py gained
  --recon-row and an episode replay fallback (the cluster has no frame files), cluster probe job files written. Archive
  upload to the AP and the faistos smoke test running. Next: read the smoke test, fix, stage code.tar.gz, submit 62 jobs.
- 2026-12-02 23:35 UTC — Normal-world base check for EVERY model (user request): the five rivals' CHTC-trained memories and
  the hopper/walker ms/kb memories staged on faistos; .claude/jobs/base_check_all.sh (EGL rendering, one process per
  task) wrote runs/<task>/base_check_all/Normal.csv (copies in report_material/csv/<task>/base_check_all/). Matched set:
  WTM best on cheetah 1.83, finger 3.26, reacher 8.03, car 3.49; WM best on hopper 7.07 (WTM 11.49) and walker 5.50
  (WTM 11.03); multi-step pair WTM 5.58 vs 5.98 and 5.57 vs 5.70. Added to 12/13 scripts (base_all), tables.md,
  findings.md, the page (version 23). Found that the cheetah "replicate" used the same trained memories as CHTC
  (identical md5 for WM): wording corrected everywhere (same memories, adaptation + fair test rerun). Committed.
- 2026-12-02 23:30 UTC — EVERYTHING DONE AND FINAL. Walker, hopper and car all-models fair tests landed (10 + 10 + 12
  outputs), collected into runs/. Matched set, 3 repeats: hopper single-step WTM 11.25 vs WM 9.76 (n=20), 8.01 vs 9.55
  (n=500); multi-step pair 6.84 vs 8.95, 4.98 vs 8.98 (10/10 worlds). Walker single-step 6.89 vs 5.28, 6.29 vs 5.20
  (loss); multi-step 4.08 vs 5.21, 3.81 vs 5.27 (7/10). Car (7 main worlds) 7.16 vs 8.75 (n=20), 6.21 vs 9.05 (n=100);
  rivals never adapt faster; TD-MPC2-style level on the car mean from a better start. One car StuckLeft repeat kept a
  bad fine-tune at n=5 (10.5 -> 77.6, replaced at n=20); reported in findings.md and on the page. Archived the last
  adapt outputs (walker 330, hopper 330, car 6th run 288 in trash/chtc_archive/outputs/adapt_car_final/, 136 fair
  tars), byte counts equal, then removed them from the AP (3.3 GB left). Report rebuilt from the final CSVs:
  report_data.json, tables.md (car heading now says 7 main worlds of 12), findings.md rewritten, READMEs,
  hyperparameters.md, configs/README.md, CSV copies; page published as version 21 (final text, 57 strips, all 8 models
  plus the multi-step memories). Synced to faistos. One commit. Nothing is running anywhere. Next: nothing; the user
  writes the report and slides from report_material/.
- 2026-12-02 20:45 UTC — cheetah fair-all DONE and collected (10 worlds, 8 models x 3 repeats). Mean 10-step error at
  n=0/20/500: WTM 11.26/4.36/2.26, noknobs 11.26/6.55/3.30, WM 11.25/11.28/11.34, Dreamer-style 15.45/16.54/8.83, DreamerV3
  15.78/16.02/8.76, TD-MPC2 12.68/15.52/13.10, TD-MPC2-style 16.35/18.17/9.83, RIM 12.52/12.62/10.29. Cheetah adapt
  folder archived (240 = 240) and removed from the AP. Still running: car all-models 4 left, walker 8 left (2 in),
  hopper 10. AP 35 GB. Next tick: collect the rest; when all are in, the final report pass.
- 2026-12-02 20:15 UTC — finger and reacher fair-alls DONE (10 worlds, 8 models x 3 repeats each) and collected. Mean
  10-step error over worlds and repeats at n=20: finger WTM 1.91 (n=0 8.34) vs WM 6.91, Dreamer-style 9.44, DreamerV3
  9.37, TD-MPC2 11.54, TD-MPC2-style 28.13, RIM 5.35; reacher WTM 7.21 (n=0 17.47) vs WM 27.91, Dreamer-style 18.03,
  DreamerV3 17.83, TD-MPC2 23.64, TD-MPC2-style 17.78, RIM 16.41. Their adapt folders archived (240 = 240 files) and
  removed from the AP. Cheetah fair-all 4/10 in, car all-models 12 running, walker/hopper fair-alls submitted (stragglers
  finished). Car strips (6th run) done on faistos, copied to report_material/figures/rounds/carracing_* (the 5th-run
  versions kept in runs/carracing/figures_official_run5/).
- 2026-12-02 19:55 UTC — final car round memories (6th run, repeat 0, WM + WTM, 7 main worlds) staged on faistos from the AP
  (~/car_final_outputs, unpacked into runs/carracing/*/0/phase2/); strips_car_official.sh started on faistos (log
  runs/logs/strips_car_official.log, ends "ALL STRIPS DONE"). Output runs/carracing/figures_official/ -> report_material.
- 2026-12-02 19:45 UTC — car 6th run (guards) fair test collected (matched_official, final car WTM/WM numbers). Means of
  3 repeats at n=20, WTM vs WM: SwapPedals 0.03 vs 6.07, SwapPedalsWeakSteer 0.03 vs 6.56, NoGas 3.01 vs 7.28 (0.78 vs
  7.67 at n=100), FlipSteer 2.61 vs 5.52, NoSteer 1.33 vs 3.07, WeakGas 1.80 vs 5.18, WeakSteer 1.78 vs 3.95; losses:
  StuckRight 12.35 vs 12.19, StuckLeft 13.00 vs 13.02 (9.77 vs 13.02 at n=100), AlwaysGas 16.36 vs 12.64, NoBrake 12.18 vs
  9.59 (7.97 vs 9.10 at n=100), LowGrip 9.43 vs 9.84. No blow-up left: the worst WTM repeat is StuckLeft r? 19.9 at n=20
  (2x its start), where the 5th run had 46-311. The guards made the repair more cautious on NoGas at n=20 (3.01 vs 1.89
  before). Cheetah fair-all fired (9146253); finger 7 running, reacher 10 running, car all-models 8 running; walker/hopper
  still wait for 1 dv3 straggler each. AP 49.0 GB. Next: collect fair-alls, archive+delete finished tasks' adapt folders,
  stage the final car memories on faistos for the strips.
- 2026-12-02 19:15 UTC — tick: 10 running / 36 idle (fair tests starting: car main-runs 7 running), 0 held, AP 48.9 GB.
  First 6th-run car result (SwapPedals): WTM 0.03/0.04/0.03 at n=20 in all three repeats (WM 5.4/7.6/5.3); noknobs still
  bumpy (7.08 at n=20 in r2, 4.67 at n=50 in r0, all <= 1.0 by n=100). dv3 stragglers still running (6 h).
  Next tick: collect finished fair tests.
- 2026-12-02 18:45 UTC (tick) — 3 running / 44 idle (all four fair tests still waiting for 8-core slots), 0 held, AP 48.9 GB.
  Cheetah/walker/hopper still 1 dv3 straggler each. Next tick: fair outputs -> collect; check the idle fair jobs if none
  started.
- 2026-12-02 18:45 UTC — car 6th run (guards) 72/72, 0 failed -> the waiter submitted the car main-runs fair test
  (9146173, 12 jobs); car at 288/288 -> fair-all submitted by hand (9146181, 12 jobs; marker was set earlier). Finger and
  reacher fair-alls fired (9146178, 9146179, 10 jobs each). Cheetah/walker/hopper each wait for ONE dv3 straggler on a
  slow node (their n=2500 rounds took ~65 min; the last round n=5000 should land 13:00-14:00 CST). AP 48.9 GB.
- 2026-12-02 18:15 UTC — tick: 30 running / 0 idle, 0 held, AP 48.2 GB (hard 51.2): the remaining 12 dv3 + 18 car WTM
  outputs add ~1.1 GB, then the fair-alls free the tasks. Removed the superseded inputs/shared_carracing_8worlds.tar.gz
  (362 MB); re-rsyncing the new non-car adapt outputs and the training outputs (300 MB) to the laptop archive.
  Finalize: cheetah 239/240, walker 329/330, hopper 328/330, finger 237/240, reacher 235/240, car 270/288 (6th run 54/72,
  0 failed). Next tick: fair-alls should have fired; archive-then-delete each finished task's adapt folder.
- 2026-12-02 17:45 UTC — tick: 105 running / 25 idle, 0 held, AP 44.1 GB after removing the archived 5th-run car folder
  (84 files, verified on the laptop first). Finalize: cheetah 237/240, walker 326/330, hopper 319/330, finger 213/240,
  reacher 217/240, car 226/288. dv3 118/174, RIM 96/96 (all in), car 6th run 10/72 done, 0 failed; the first logs show
  no blow-ups (NoGas noknobs r1 0.078->0.027 at n=100), noknobs FlipSteer r1 now only unlinks the steering at n=100
  (more conservative than before). Next tick: same checks; cheetah's fair-all should fire.
- 2026-12-02 17:30 UTC — car 5th run (ten-transition rule) fair test collected: no more n=5 blow-ups, but 3 of 36 main
  WTM runs and 3 of 36 noknobs runs still keep one over-fitted edit at n>=20 (FlipSteer r1 n=100: held-out error 0.5->311;
  StuckLeft r1 n=20: rollout 7->46; noknobs AlwaysGas r1 n=20: 1.6->182). The adaptation logs show the gate passing them:
  the edit fits the one track in the buffer (held-out part of the same track too) and is absurd elsewhere. Fix (sixth car
  run): (1) the rollout guard rolls 10 steps from every 10th frame of the whole buffer (as the fair test measures), (2) a
  training-world check: a kept edit must keep the one-step error on 8 training-world episodes below 3x the larger of its
  own error there and its error on the buffer (configs/carracing/*: rollout_guard_horizon/start_every, normal_guard*;
  repair.py passes_holdout; 07 passes data["normal"]). Unit test added; the 10-transition config had also broken two
  repair tests (fixtures of 2/10 transitions) -> fixtures raised to 20; 11 WTM tests pass on faistos. 5th-run outputs and
  fair CSVs moved to outputs/car_official_tenrule/ on the AP and archived to the laptop (trash/chtc_archive/outputs/
  car_official_tenrule/, 84 files); the car's automatic fair-all is blocked by its marker until the 6th run is in.
  72 jobs submitted (9145356); waiter submits fair_car_official.sub at 72/72 and stops on any 07 FAILED.
- 2026-12-02 16:45 UTC — tick: 172 running / 41 idle, 0 held, AP 41.8 GB. Finalize: cheetah 232/240, walker 305/330,
  hopper 288/330, finger 210/240, reacher 180/240, car 252/288. dv3 adaptations 63/174, RIM adaptations 18/96, car
  main-runs fair test 0/12 (12 running). No new failed jobs (all FAILED logs are from 30 Nov or before the dv3 fix).
  Next tick: same checks; cheetah's fair-all should trigger within an hour.
- 2026-12-02 16:20 UTC — car WTM 5th run (ten-transition rule) 72/72, 0 failed. The waiter submitted the car's main-runs
  fair test (fair_car_official.sub, 12 worlds, cluster 9145153) into matched_official. When it lands: collect, check the
  repeats for blow-ups, and if clean these are the car's final WTM/WM numbers for the page.
- 2026-12-02 16:15 UTC — tick: 164 running / 65 idle, 0 held, AP 41.1 GB (over the 40 GB soft limit, 6-day grace; hard
  51.2). Finalize: cheetah 225/240, walker 303/330, hopper 270/330, finger 210/240, reacher 180/240, car 251/288.
  dv3 adaptations 54/174, car WTM 5th run 71/72 (fair test auto-submits at 72), RIM adaptations 0/96 (hopper 30 running).
  The rsync of outputs/adapt to the laptop archive finished without errors (44 GB archive). Next tick: same checks.
- 2026-12-02 15:55 UTC — RIM retrains (tanh-bounded memories) DONE; the waiter staged the memories and submitted the
  RIM adaptations: hopper 30 (9145062), reacher 30 (9145063). The car's 12 old RIM results (750-byte files from the
  non-finite training) were set aside in outputs/stale_rim_car/ and ALL 36 car RIM adaptations resubmitted (9145066); the
  waiter's 24-job duplicate (9145064, all idle) removed. Queue 168 running / 94 idle. Car expected count stays 288.
- 2026-12-02 15:45 UTC — tick: 182 running / 0 idle, 0 held, AP 39.5 GB (hard limit 51.2). Finalize: cheetah 213/240,
  walker 300/330, hopper 270/330, finger 210/240, reacher 180/240, car 230/288. dv3 adaptations 39/174 (3 cheetah in;
  60 MB each, the 147 pending ones add ~9 GB), car WTM 5th run 38/72. Forecast peak ~49.5 GB before the first fair-all
  frees a task: started a background rsync of outputs/adapt (36 GB) to the laptop's trash/chtc_archive/outputs/adapt/
  so a finished task can be removed from the AP at once. RIM last retrain still running. Next tick: same checks + rsync.
- 2026-12-02 15:15 UTC — tick: 86 running / 137 idle, 0 held, AP 38.4 GB. Finalize unchanged except hopper 270/330.
  dv3 adaptations: 85 running (cheetah 30 at 130 min, walker 30, hopper 25), none finished yet; a look inside a running
  sandbox shows normal progress (cheetah Swap03 r0 at round n=2500, ~32 min per round, no errors), so they are only slow.
  RIM last retrain still running. Car WTM 5th run 0/72 idle. Next tick: same checks.
- 2026-12-02 14:45 UTC — tick: 61 running / 163 idle, 0 held, AP 38.4 GB. Finalize: cheetah 210/240, walker 300/330,
  hopper 269/330, finger 210/240, reacher 180/240, car 192/288. dv3 adaptations: 59 running (cheetah 30 since ~99 min,
  walker 29), one job takes 60-80 min, so the 150 non-car ones need ~4 h at ~60 slots. RIM retrains 2 done, 1 running.
  Car WTM 5th run 0/72 still idle behind the dv3 jobs. Nothing to collect. Next tick: same checks.
- 2026-12-02 14:15 UTC — tick: 46 running / 187 idle, 0 held, AP 38.2 GB. Finalize: cheetah 210/240, walker 299/330,
  hopper 263/330, finger 210/240, reacher 180/240, car 192/288. Car WTM 5th run 0/72 (queued), RIM retrains 3 queued (GPU),
  dv3 adaptations 36/174. Nothing to collect yet. Next tick: same checks; car fair test auto-submits at 72/72.
- 2026-12-02 14:00 UTC — car final main-runs fair test: repeat 0 clean (SwapPedals 0.06, NoGas 0.95, NoSteer 2.68,
  StuckLeft 9.99 vs WM 13.4 at n=20) but repeat 1 still has settings-edit blow-ups at n=5 (NoSteer 687; noknobs 163-923):
  edits fitted on 4 transitions. Last car iteration: edits need >= 10 transitions (held-out check >= 2), theta bound 1.5
  (car configs only). 72 WTM jobs resubmitted; previous outputs in carracing_ranges/. If repeats still blow up,
  report them as they are.
- 2026-12-02 13:45 UTC — tick: 59 running / 115 idle, 0 held, AP 39.7 GB. dv3 adaptations 36/174 (incl. the car's 24
  older ones); RIM retrains still queued for a GPU; car main-runs fair test 0/12 (queued).
- 2026-12-02 13:40 UTC — car WTM final adaptations 72/72 (0 failed). The car's fair-all waits for its RIM runs (264/288);
  the main-runs fair test (fair_car_official.sub, 12 jobs) submitted now so the car's final WTM/WM numbers reach the page early.
- 2026-12-02 13:15 UTC — tick: 32 running / 136 idle (the pool gives fewer slots now), 0 held, AP 39.6 GB. Car WTM final
  67/72; dv3 adaptations and RIM retrains queued; counts otherwise unchanged.
- 2026-12-02 13:25 UTC — RIM bounded memory: quick hopper training finite and learning (0.94 at 400 small-batch steps).
  3 RIM retrains submitted (train_rim.sub); a watcher resubmits their 90 adaptations when the memories land. No partial
  outputs among the failed runs (the FAILED .out files left no result files); the car's dreamerv3_official adaptations
  succeeded with the old code (no crash there) and stand.
- 2026-12-02 13:15 UTC — dreamerv3_official adaptation smoke DONE after the detach; code uploaded; all its adaptations
  resubmitted per task (adapt_dv3_<task>.sub). RIM quick training check running; train_rim.sub staged. Committed.
- 2026-12-02 13:10 UTC — rim_style: its TRAINING diverged (loss not finite at step 73-237) on hopper, reacher, car, so
  no memory.pt existed (cheetah/walker/finger trained fine). Cause: the communication sum left the GRU memory unbounded
  -> tanh after the exchange. Quick hopper training check running; then retrain the 3 (train_rim.sub), re-adapt (90),
  and rerun all dreamerv3_official adaptations (174) with the detached initial state.
- 2026-12-02 13:00 UTC — dreamerv3_official fails in fine-tune: its learned initial state carries a gradient graph and
  is reused across fine-tune steps ('backward through the graph a second time') -> initial_state detached. rim_style
  adapts fine on cheetah in the smoke (hopper/reacher/car failures: reading their logs).
- 2026-12-02 12:50 UTC — the 'missing' baseline adaptations are NOT a quota effect: every dreamerv3_official run (all
  tasks) and rim_style on hopper/reacher/car fails in 07 ('RuntimeError: cannot schedule new futures after shutdown';
  resubmits completed without output). These two never went through 07 in the smoke test. Reproducing on faistos
  with the cheetah memories to get the traceback.
- 2026-12-02 12:40 UTC — 14 tests pass (reversal test now flips the steering; offset test keeps commands in range).
  Car WTM adaptations resubmitted a 4th and final time (72, ranges); the guarded outputs archived to the laptop; car
  fair-all (9144424) removed, resubmitted automatically at 72/72 via finalize_task.sh. Committed.
- 2026-12-02 12:25 UTC — ROOT CAUSE of the car blow-ups: a NEGATIVE GAIN fitted on gas/brake (one-sided commands in
  [0,1]; a reversed pedal feeds the rule values never seen). Fix: per-command ranges (command_low/high clip after the
  knobs, gain_low/high and offset_low/high per dimension, no reversal of one-sided commands) in the car configs; MuJoCo
  unchanged. AlwaysGas r2 smoke no longer explodes. 2 unit tests fail after the change -> checking.
- 2026-12-02 12:15 UTC — tick: 110 running, 0 held, AP 39.4 GB. Car reached 288/288 -> fair-all submitted; it had the
  uniform matched policy (make_jobs_extra fair kind) -> removed and resubmitted with --matched-policy official into
  matched_official (fixed in make_jobs_extra.sh). Car guarded fair tests 12/12 collected.
- 2026-12-02 12:00 UTC — tick: 123 running / 72 idle, 0 held, AP 39.5 GB. Baselines: cheetah 127, walker 121, hopper
  90, finger 120, reacher 90 (resubmits running), car 156 (24 missing resubmitted now); kb 59/60; ms 96/120; car fair
  (guarded) 1/12. Final car strips rendered. USER: finish it off, run extensively.
- 2026-12-02 11:45 UTC — car WTM guarded adaptations 72/72 (0 failed); 12 fair tests running; car strips re-rendering
  from these final runs (staging via the laptop, no leftovers on the AP).
- 2026-12-02 11:35 UTC — variants archived (trash/chtc_archive); 210 missing MuJoCo baseline adaptations resubmitted
  (clusters 9144351-9144355); the car's 24 missing ones after its queued 5 finish. Queue 256 (46 running).
- 2026-12-02 11:20 UTC — the jobs held on the quota and released 'completed' WITHOUT delivering: ~210 baseline
  adaptation outputs missing (cheetah/walker/finger 30 each, hopper/reacher 60 each). Fix: the sweep-variant outputs
  (hold*, nofinetune, norelink, nosettings, strict20*, prior05; their CSVs are collected) archived to the laptop and
  removed from the AP; cluster/resubmit_missing_list.sh resubmits exactly the missing lines of each baseline list.
- 2026-12-02 10:50 UTC — AP DISK QUOTA HIT (51.2 GB hard limit; outputs/adapt 42 GB): 29 jobs held on output transfer.
  Freed 5 GB of staging duplicates, released all; archiving the superseded car outputs (uniform/unbounded/bounded, 5.3 GB)
  and bad trainings to the laptop's trash/chtc_archive/ then deleting them on the AP. Remaining jobs need ~15 GB more ->
  per task: run fair-all as soon as a task is complete, then archive that task's outputs to the laptop.
- 2026-12-02 10:15 UTC — tick: 130 running / 73 idle, 0 held. Car WTM guarded 45/72; kb 58/60; ms 72/120; baseline
  adaptations 594/930. faistos idle, 4.7 GB free.
- 2026-12-02 09:45 UTC — tick: all 30 baseline trainings in; the car's 180 baseline adaptations submitted (9144245).
  81 running / 49 idle, 0 held. Baseline adaptations 539; kb 56/60; ms 67/120; car WTM guarded run 0/72 (queued).
- 2026-12-02 10:05 UTC — guard tested: 14 tests pass; the car smoke keeps an OFFSET edit on the steering at n=20
  (settings:dim0->offset). Car WTM adaptations resubmitted a third time (72, with bounds + offsets + rollout guard);
  previous outputs in outputs/adapt/carracing_bounded/. Folder split + guard committed.
- 2026-12-02 09:55 UTC — repair.py: rollout_guard (config, car only): a kept edit must not raise the open-loop rollout
  error on the buffer (up to 20 steps, fed back, real actions) above 2x its value before the edit; checked in
  passes_holdout, so settings, re-link, new-rule and fine-tune edits all pass through it. Testing on faistos.
- 2026-12-02 09:40 UTC — USER: one folder per baseline model -> algorithms/{dreamer_style,tdmpc2_style,rim_style,
  dreamerv3_official,tdmpc2_official}/ (common.py, adapt.py, data.py copied into each; official ones carry third_party/);
  scripts/tests import per folder; algorithms/baselines removed. Car fair tests of the BOUNDED WTM: repeat-0 numbers fine
  (SwapPedals 0.07, NoGas 1.07, NoSteer 2.62 at n=20) but r1/r2 still blow up at n=5 (AlwaysGas 16,929; NoGas 7,213;
  LowFriction 60,388 at n=100): bounded settings still give unstable open-loop rollouts. Next: an open-loop guard on
  every accepted edit (rollout error on the buffer must not get worse). Page not republished with these numbers.
- 2026-12-02 09:15 UTC — tick: 91 running / 0 idle, 0 held. Car fair tests 3/12 in; kb 54/60; ms 61/120; baseline
  adaptations 524; car DreamerV3 official training still running.
- 2026-12-02 08:45 UTC — tick: 120 running / 12 idle (car fair tests; requests lowered to 4 cpus / 8 GB to get slots),
  0 held. Baseline adaptations 497; kb 45/60; ms 60/120; car DreamerV3 official training still running.
- 2026-12-02 08:35 UTC — base check of the shared-settings memories: alone it helps a little (hopper 12.34 -> 11.45, walker
  11.32 -> 7.42); with the multi-step loss it equals the multi-step memory (6.26 vs 6.23; 5.83 vs 5.72). The multi-step
  memory stays the choice; shared settings are an ablation row. Base CSVs merged, tables rebuilt.
- 2026-12-02 08:15 UTC — tick: 208 running / 12 idle (the car fair tests), 0 held. Baseline adaptations 447; kb 38/60;
  ms 60/120; car WTM redo done (72/72, 0 failed); strips re-rendering on faistos; base_shared still waiting.
- 2026-12-02 07:55 UTC — 29/30 baseline trainings in; the car's official DreamerV3 (1,000-frame episodes) is at 3h50 and
  still running; the car's 180 baseline adaptations submit automatically when it lands.
- 2026-12-02 07:45 UTC — tick: 253 running / 86 idle, 0 held. Baseline adaptations 366; kb 33/60; ms 60/120; car WTM
  redo 28/72; base_shared still out. faistos 4.7 GB free.
- 2026-12-02 07:15 UTC — tick: 274 running / 132 idle, 0 held. Baselines trained 29/30 (car DreamerV3 official left);
  cheetah baseline adaptations submitted (9144011); baseline adaptations done 281; kb 22/60; ms 0/120 and car WTM redo
  0/72 still queued behind the baseline jobs; base_shared running.
- 2026-12-02 06:50 UTC — tick: 286 running / 286 idle, 0 held. Baselines trained 28/30, baseline adaptations 177; shared
  retrains 4/4; kb 20/60; ms 0/120; car WTM redo 0/72 (queued). faistos 4.3 GB free.
- 2026-12-02 07:55 UTC — WTM gained an OFFSET knob per motor (action' = gain*a + offset; settings-stage candidates
  'offset d', reset by a re-link) and bounds on every fit (theta 3, gain 3, offset 1; car configs only, MuJoCo unchanged).
  Tests: 13 WTM tests pass incl. tests/test_wtm_offset.py. Car WTM adaptations resubmitted (72). Committed.
- 2026-12-02 07:25 UTC — CAR BLOW-UPS FOUND: in several car worlds a SETTINGS edit accepted at n=5 (4 transitions fitted,
  1 held out) drives the 10-step error to 10^2-10^5 on the test episodes (AlwaysGas r1: 1-step error 1,802 after
  'settings:dim0->rule0'; StuckLeft r1 n=20: 439,666). The car's n=5/20/50 means on page v20 are dominated by these.
  Fix in progress: bound every fitted setting/knob to the range seen in training (a prior, not a new search rule).
- 2026-12-02 07:10 UTC — CAR REDONE (official policy, matched_official, WTM vs WM at n=20): SwapPedals 0.15 vs 5.48,
  NoGas 1.18 vs 6.80, NoSteer 0.72 vs 3.22 (wins; note nothing-changes = 0 on SwapPedals/NoGas: the car stands still there
  by construction); FlipSteer 5.20 vs 6.44 (base-model lead, little adaptation); StuckLeft 9.9 vs 13.0 (base lead);
  StuckRight 13.8 vs 12.6, AlwaysGas 14.2 vs 13.4 (no repair found: a constant push is outside the theory's edits).
  Page v20. NEXT: a per-motor OFFSET knob (action' = gain*a + offset) so 'stuck' commands become a settings edit.
- 2026-12-02 06:50 UTC — MULTI-STEP LOSS CLOSES THE GAP (base check, matched 10-step, normal world): hopper WTM 12.34 ->
  wtm_ms 6.23 vs wm_ms 6.55 (WM was 7.63); walker 11.32 -> 5.72 vs wm_ms 5.78 (WM 5.61). Both memories improve; the WTM is
  now level or ahead on the normal world. DECISION: hopper and walker use the multi-step memories for BOTH models.
  Adaptation of wtm_ms + wm_ms submitted (10 worlds x 3 repeats x 2 tasks = 120 jobs); fair-all includes them.
- 2026-12-02 06:30 UTC — 4 multi-step retrains done (hopper WTM: best held-out at step 4000 = no over-fitting under the
  rollout loss); base_ms submitted (9143917).
- 2026-12-02 06:15 UTC — tick: 273 running / 131 idle, 0 held. Baselines trained 28/30; reacher baseline adaptations
  submitted (9143890); baseline adaptations done 63; car official fair tests 0/12 (running); ms 3/4, shared 1/4; kb 10/60.
- 2026-12-02 06:00 UTC — car redo: 108/108 adaptations, 0 failed; 12 official-policy fair tests submitted; round memories
  of the 7 main worlds staged to faistos, strips_car_official.sh rendering -> runs/carracing/figures_official/.
- 2026-12-02 05:45 UTC — tick: 174 running / 183 idle, 0 held. Baselines trained 27/30; finger baseline adaptations
  submitted (9143820); baseline adaptations done 12; car redo 105/108; ms 3/4; kb 2/60. faistos 4.4 GB free.
- 2026-12-02 05:15 UTC — tick: 123 running / 2 idle, 0 held. Baselines trained 25/30; walker and hopper baseline
  adaptations submitted (clusters 9143726/9143727, 150 each); car redo 54/108; ms retrains 2/4; kb adaptations 0/60
  (long rounds). faistos 4.4 GB free.
- 2026-12-02 05:00 UTC — smoke of the official exploration in 07 passes on faistos (StuckRight rounds 0/5/20 DONE); 08
  with --matched-policy official gives moving test episodes (nothing-changes 27 on StuckRight). 108 car adaptation jobs
  queued (9143695). Committed a560a62.
- 2026-12-02 05:40 UTC — CAR ROOT CAUSE: the training data and held-out sets come from the OFFICIAL random policy (a
  random linear controller: the car drives), but the adaptation exploration (07) and the matched test (08) used uniformly
  random pedals (the car crawls). On 'driving' test episodes both models are poor (14-27) and the WTM adapted on crawling
  data blows up at speed (NoGas n=100: 15,082). Fix: algorithms/world_models/random_policy.py (the official policy as a
  module), 07 phase2.exploration_policy: official (car), 08/10 --matched-policy official -> matched_official. All 108
  car adaptations (12 worlds x WM/WTM/noknobs x 3) redone; fair tests follow. Smoke on faistos first (background).
- 2026-12-02 04:45 UTC — tick: 70 running / 6 idle, 0 held; baselines trained 23/30; car driving fair 10/11; StuckLeft
  adaptations 9/9 -> its driving fair test submitted; kb adaptations still running (none finished); final-layout commit
  04afb8a; test suite rerunning on faistos (4.4 GB free, release reserve_06 if below 3 GB).
- 2026-12-02 05:00 UTC — car driving fair tests came back with no model rows: run_fair.sh read the run list AFTER the
  new 'shift 5' (empty). Fixed (list read before the shift); 11 jobs resubmitted. Side note: on SwapPedals and NoGas the
  driving policy still leaves the car still (gas brakes / gas dead) -> 'nothing changes' = 0 there by construction.
- 2026-12-02 04:15 UTC — tick: 75 running / 12 idle, 0 held; baselines trained 20/30; car driving fair tests 5/11;
  StuckLeft 6/9; kb adaptations and ms/shared retrains running. faistos 5.1 GB free.
- 2026-12-02 04:50 UTC — car new-world fair tests in: WTM 0.10-0.37 vs WM 3.3-5.0 at n=20 BUT 'nothing changes' = 0.14-0.48:
  with uniformly random pedals the test car crawls, so the matched test is nearly static and the WM's poor car base
  model (3.1 on the normal world) is all that shows. Fix: 08/10 --matched-policy driving (gas in [0.3,1], no brake) ->
  series_matched_driving_<change>.npz, folder matched_driving; 11 car fair tests resubmitted with it; report data
  uses matched_driving for the car when present. Car numbers on the page wait for these.
- 2026-12-02 04:30 UTC — USER: why can't the WTM match WM on the normal world? Diagnosis: (a) over-fitting (held-out
  loss rises from step 1500) partly via the per-EPISODE settings table (1000 rows, a memorisation channel that has no
  purpose when every episode is the same world); (b) 10-step drift of a mean-regression model on contact dynamics.
  Added wtm 'shared_theta' (one settings row); variants wtm_shared and wtm_ms_shared (+ rollout loss) submitted for
  hopper/walker (cluster 9143577); base_shared.sub auto-submits. StuckLeft car world added (9 adapt jobs, 9143563).
  Page v18: six-world car gallery, early-stopped column in the base table. WTM tests pass (10).
- 2026-12-02 04:00 UTC — car strips for StuckRight/AlwaysGas/NoSteer rendered (faistos) and copied (figures/rounds, 61
  files). Preparing: car main set in the report data (mean over 6 main worlds, all 11 per world), page gallery + wins.
- 2026-12-02 03:45 UTC — tick: 69 running / 13 idle, 0 held; baselines trained 15/30; ms retrains, car fair tests, kb
  adaptations in progress; car strips staging. faistos 5.2 GB free.
- 2026-12-02 03:55 UTC — car new-world adaptations all in (27, none failed); 3 fair tests submitted.
- 2026-12-02 03:40 UTC — multi-step-loss configs (stages/world_theory_model_ms.yaml, world_models_ms.yaml) for hopper and
  walker; 4 GPU trainings submitted (train_ms.sub). code.tar.gz refreshed.
- 2026-12-02 03:30 UTC — BASE CHECK of the real early-stopped memories (matched, 10-step): hopper WTM 12.34 -> wtm_kb 10.64
  (WM 7.63); walker 11.32 -> 8.37 (WM 5.61); 1-step better than WM on both. Helps, does not close the gap: drift over
  10 steps remains. wtm_kb adaptations submitted anyway (60 jobs). Next lever: the multi-step training loss (rollout
  loss already in both memories' code), applied to BOTH memories on hopper and walker, selected on the normal world.
- 2026-12-02 03:15 UTC — tick: 11 running / 12 idle, 0 held. Baselines trained 10/30; wtm_kb retrains (fixed) done ->
  staged, base_fix resubmitted; car new-world adaptations 24/27. faistos 5.2 GB free.
- 2026-12-02 02:55 UTC — car: env tests pass (5), 3 held-out sets (20 episodes each) encoded; shared_carracing.tar.gz
  (370 MB, 11 worlds) and code.tar.gz on CHTC; 27 car adaptation jobs submitted (9143287); baseline car list now 165.
- 2026-12-02 02:47 UTC — tick: CHTC 4 running / 27 idle, 0 held, 1 baseline training done; car held-out sets for
  StuckRight/AlwaysGas/NoSteer encoded on faistos (packing shared_carracing next). faistos 5.5 GB free.
- 2026-12-02 02:40 UTC — USER: update the page; CarRacing's changes are not visible in next-state prediction -> reduce
  to drastic ones ('turn extreme right no matter what'). Added car worlds StuckRight (steer gain 0 + offset 1), AlwaysGas
  (gas gain 0 + offset 1), NoSteer (steer gain 0) in envs/carracing (steer_offset/gas_offset in the base env). Plan: car
  main set = SwapPedals, NoGas, FlipSteer, StuckRight, AlwaysGas, NoSteer; the 5 subtle worlds stay in the appendix.
  Page v17 carries an 'in progress' note. Next: collect+encode the 3 held-out sets on faistos, restage shared_carracing,
  adapt (WM, WTM, noknobs, baselines) x 3 repeats on CHTC, fair tests, strips.
- 2026-12-02 02:15 UTC — tick: CHTC 3 running / 29 idle (GPU queue), 0 held; faistos idle, 5.3 GB free. Waiting.
- 2026-12-02 02:15 UTC — prepared the downstream pieces: cluster/make_jobs_extra.sh (baselines / kb / fair-all job lists;
  baseline adaptation lists generated on the AP), report scripts know the baseline run names and wtm_kb.
- 2026-12-02 02:05 UTC — quick check OK (baseline held-out loss ~1.0 -> 0.97 in 150 small-batch steps, the WTM's
  range). Fixes committed. 30 baseline trainings resubmitted (new code.tar.gz). Pollers now stop when the ssh master
  is gone (no failed logins).
- 2026-12-02 02:00 UTC — correction to 'bug 2': the flat ~485 / ~2050 was the VAE sampling-noise FLOOR of a loss against
  sampled targets (noise var / scale^2 ~ 5,700 cheetah, 16,400 hopper), not a non-learning model. The WTM trains on the
  change of the latent MEANS; the baselines now do exactly the same (predict normalized change, target = mean change).
  Quick CPU check rerunning; retraining the 30 anyway (the old ones were trained on a noise-dominated target).
- 2026-12-02 01:47 UTC — tick: wtm_kb retrains running (cluster 9143155, 2 jobs); baseline quick learning check on
  faistos CPU in progress; old baseline trainings removed and set aside. No holds.
- 2026-12-02 01:50 UTC — back online. TWO BUGS FOUND: (1) --keep-best was undone for the WTM: finish_training ran on the
  last weights and saved them over the best checkpoint -> the 'retrained' hopper/walker memories were identical to the
  originals (base check: 12.34 / 11.32, same to the digit). Fixed in 04 (load the best checkpoint back before the finishing
  step); wtm_kb retrains resubmitted (train_fix2.sub; slow variants were worse anyway: hopper 0.732, walker 0.762).
  (2) the 30 baseline trainings did not learn (held-out loss flat at ~485 cheetah / ~2050 hopper = predicting a constant):
  predicting the ABSOLUTE next latent in change units starts at an error of hundreds, and the element-wise gradient clip
  turns every gradient into its sign. Fixed: baselines now predict the normalized CHANGE (z + scale * head), like the WTM.
  Quick CPU check on faistos running; then the 30 trainings are resubmitted.
- 2026-12-02 01:15 UTC — tick: no CHTC master, faistos unreachable; nothing attempted.
- 2026-12-02 00:45 UTC — tick: no CHTC master, faistos unreachable; nothing attempted.
- 2026-12-02 00:15 UTC — tick: no CHTC master, faistos unreachable; nothing attempted.
- 2026-12-01 23:45 UTC — tick: still no CHTC master and faistos unreachable; nothing attempted.
- 2026-12-01 23:15 UTC — tick: no CHTC master (needs Duo) and faistos unreachable (VPN off?). Nothing attempted; jobs
  keep running on CHTC. Waiting for the user.
- 2026-12-01 22:46 UTC — tick: CHTC ssh master dropped again (no socket). All chtc pollers stopped at once (no failed
  logins -> no IP block). Waiting for the user's Duo login (ssh chtc). Pending there: base_fix results (2 files present),
  slow retrains, 30 baseline trainings (cluster 9142130).
- 2026-12-01 22:00 UTC — smoke chains clean for all 5 baselines (train, adapt, fair test). Baselines committed; 30 GPU
  trainings submitted on CHTC. base_fix (retrained hopper/walker memories) running.
- 2026-12-01 21:50 UTC — smoke chain: 3 compact baselines train/adapt/test fine end to end; the 2 official ones hit CUDA OOM
  (faistos GPUs full, another user) -> rerun on CPU (smoke_baselines2.sh). Retrains in: hopper kb best held-out 0.689 at
  step 1250 (was 0.731 at 4000), kb_wd 0.803 (worse), walker kb 0.740 at step 750 (was 0.797); slow variants still running.
  Base check of the retrained memories submitted (base_fix.sub; outputs/base/base_<task>_fix.tar.gz). New code.tar.gz on CHTC
  (with algorithms/baselines and cluster/).
- 2026-12-01 21:28 UTC — tick: retrains 5 running (52 min) / 1 idle; smoke_baselines started on faistos (first training
  running, 6.8 GB free); nothing failed.
- 2026-12-01 22:40 UTC — USER: baselines = World Models + DreamerV3 + TD-MPC2 (official where possible) + the compact
  DreamerV3-/TD-MPC2-/RIM-style models of the NEO-T paper; final package = clean repo + the results page. Cleanup committed
  (656864c; 10/10 test files pass on faistos). algorithms/baselines/ written: common LatentModel interface (same as the two
  memories), dreamer_style, tdmpc2_style, rim_style, dreamerv3_official (vendored NM512 RSSM), tdmpc2_official (vendored
  layers), adapt.py (WM's fine-tune rule); configs/<task>/baselines.yaml; 04/07/08/10/run.sh hooks; tests/test_baselines.py
  PASSES on faistos. Smoke chain running; then 30 GPU trainings on CHTC, then 540 adaptation jobs + fair tests.
- 2026-12-01 21:35 UTC — strips_rounds FINISHED: 58 strips (all worlds, 6 tasks; real + each model at n=0/20/500, car 0/20/100,
  no error rows) -> runs/<task>/figures_rounds/, report_material/figures/rounds/, page v16 gallery grouped by task.
- 2026-12-01 20:48 UTC — tick: retrains 4 running (12 min) / 2 idle (cluster 9141693); base check done (page v15);
  strip checkpoints (1.06 GB) still being copied to faistos (7.1 GB free), strips start after. Nothing failed.
- 2026-12-01 21:20 UTC — BASE CHECK in (cluster 9141695; runs/<task>/base_check/Normal.csv): 10-step error on the UNCHANGED
  normal world, matched set, WM vs WTM: cheetah 2.64 vs 2.36, finger 5.08 vs 3.29, reacher 17.8 vs 8.2, car 3.12 vs 0.11,
  hopper 7.63 vs 12.34, walker 5.61 vs 11.32. WTM 1-step error is lower everywhere (hopper 2.7 vs 6.1), so the hopper/walker
  problem is 10-step DRIFT of an over-fitted base model, not the adaptation. USER: strips for all environments -> round
  0/20/500 checkpoints of both main runs, all 58 worlds, staged from CHTC to faistos (1.06 GB); strips_rounds.sh (58 strips).
- 2026-12-01 21:00 UTC — USER: strips should show n=0, 20, 500 per model and NO error rows -> filmstrip.py --rounds
  option; strips_rounds.sh started on faistos.
- 2026-12-01 20:45 UTC — USER: (1) say that CarRacing tracks are random -> page v14 + findings: same fixed episode/track
  for every row and model, road beyond the start frame unknown to both. (2) 'I do not like failure, try more knobs, it
  should work' -> diagnosis: WTM held-out loss RISES on hopper from step 1500 (0.69 -> 0.73) and is flat on walker
  (0.78 -> 0.80) while train loss falls (over-fitting); cheetah/finger fine. Fix = early stopping (--keep-best, new in 04,
  applies to both models; WM's last checkpoint is already its best) + 2 regularised variants; selection on the normal
  world only (fair). 04 gained --keep-best, --eval-every, weight_decay. Base check + 6 GPU retrains submitted (see RUNNING).
- 2026-12-01 20:18 UTC — tick: CHTC ssh master dropped (Duo needed again; no jobs were queued there anyway); faistos idle,
  7.5 GB free. USER asked how hopper/walker were lost -> answered (base-model gap at n=0). Page v13 (big strips back after
  the user said the strips were not the problem; waiting to hear what to undo).
- 2026-12-01 19:15 UTC — tick: CHTC 0 jobs; faistos 7.5 GB free, 3.6 cores (checked what). Material complete, page v11.
- 2026-12-01 18:45 UTC — tick: nothing running (CHTC 0 jobs, faistos 0.8 cores, 7.5 GB free). Material pack complete,
  page v11. Nothing pending in the plan; the loop only watches from here.
- 2026-12-01 18:30 UTC — cheetah HeavyGravity sensitivity fair test back (cluster 9140091.0); all 120 sweep runs now scored.
  0% gate over 10 worlds = main run exactly (3.89 at n=20; no decision flipped). make_tables.py now writes the sweep and
  hedged sections itself (tables.md 569 lines). findings/README: no missing cell. Page republish with new data next.
- 2026-12-01 18:15 UTC — tick: the last sweep job (hold00 HeavyGravity) finished by itself at 17:56 UTC (DONE, 12 h). Cheetah
  HeavyGravity sensitivity fair test resubmitted (cluster 9140091.0; the 9-world tarball kept as old_*). Waiting in the
  background; then collect, rebuild report_data.json / tables.md, republish the page, fix the 'missing cell' sentences.
  faistos idle, 7.5 GB free.
- 2026-12-01 17:45 UTC — tick: CHTC one job left (9127078.9, cheetah hold00 HeavyGravity, 11.6 h, running); faistos idle
  (0.8 cores, 7.5 GB free). Material complete (page v10, big strips, README/findings current). Next: at the first tick
  after 18:15 UTC remove 9127078.9 if still running; that cell stays missing.
- 2026-12-01 17:58 UTC — material text brought up to date: README (big strips are the ones to use; nothing pending;
  one missing sweep cell), findings.md (pending sentences replaced by the sweep results, a 'what the pictures show'
  section, seed note on the gate sweep). Verified the 0%-gate rows: config is 0.0 and Flip0 differs at n=10000, so the
  identical numbers are real (no decision flipped). Last job 9127078.9 (hold00 HeavyGravity) still running at 11.5 h;
  remove at the 18:37 UTC tick if still running.
- 2026-12-01 17:50 UTC — USER: car strips not clearly visible -> filmstrip.py gained --diff (error rows) ; all strips regenerated
  large (60 steps, every 10th, 4x, error rows): runs/<task>/figures_big/, report_material/figures/*_big_*; page v10 uses them.
  CarRacing strips added (SwapPedals, FlipSteer, NoGas, WeakGas).
- 2026-12-01 17:15 UTC — tick: the one cheetah sweep job (hold00 HeavyGravity) still running (11.2 h). Plan: if it is still
  running at 18:15 UTC, remove it (condor_rm 9127078.9) and record that cell as missing; everything else is final.
- 2026-12-01 16:45 UTC — tick: one cheetah sweep job left (hold00 HeavyGravity, 10.7 h, alive), 0 held, 0 failures; all
  material final except that single cell.
- 2026-12-01 16:15 UTC — tick: hopper sweep fair tests (complete) in -> data, tables.md and page refreshed (v7). One cheetah
  sweep job left (hold00 HeavyGravity, 10 h, alive); its complete cheetah rerun auto-submits when it ends. 0 held, 0 failures.
- 2026-12-01 15:45 UTC — tick: hopper sweep complete (40/40) -> its 10 fair tests rerun on the full set; cheetah 79/80 (hold00
  HeavyGravity still running, 9.7 h) -> checking whether it is stuck. 0 held, 0 failures.
- 2026-12-01 15:15 UTC — tick: 2 sweep jobs left (cheetah hold00 HeavyGravity, one hopper strict20), 0 held, 0 failures.
- 2026-12-01 14:45 UTC — tick: 3 sweep jobs left (cheetah 79/80, hopper 38/40), 0 held, 0 failures.
- 2026-12-01 14:15 UTC — tick: 4 sweep jobs left (cheetah 79/80, hopper 37/40), 0 held, 0 failures; nothing else pending.
- 2026-12-01 13:45 UTC — tick: 5 sweep jobs left (cheetah 79/80, hopper 36/40), 0 held, 0 failures. Page v6 has the
  sensitivity/ablation and hedged-start sections; material pack complete pending the final sweep rerun.
- 2026-12-01 13:25 UTC — SWEEP RESULTS (cheetah, 1 repeat, matched; variant vs main on the same worlds): held-out gate 0/2/5%
  identical within 0.1 (2.49/2.49/2.41 at n=20), 10% within 0.1 -> insensitive. No fine-tune: worse at n>=100 (3.66 vs 2.70;
  3.19 vs 1.87) -> keep it. strict20: 10.8 vs 4.1 at n=20, equal later -> keep minimum 2. No relink: 5.05 vs 4.12 / 2.21 vs
  1.96. No settings: 7.31 vs 3.89 at n=20. HOPPER: no variant moves it (> 0.2); strict20_hold05 worse early -> base-model
  problem confirmed. 5 sweep jobs still running (complete fair rerun will follow). Material: findings.md + tables.md updated.
- 2026-12-01 13:15 UTC — tick: sweep fair tests DONE (20, on 115/120 results; 5 jobs still running) -> analysing matched_sens.
  0 held, 0 failures.
- 2026-12-01 12:45 UTC — tick: sweeps 110/120, 10 long jobs left (6.7 h); submitted the 20 sweep fair tests now on the 110
  results (a complete rerun follows automatically at 120). 0 held, 0 failures.
- 2026-12-01 12:15 UTC — tick: sweeps 109/120 (11 running, the slow n=10000 rounds), 0 held, 0 failures. fair_sens auto-submits
  at 80/40.
- 2026-12-01 11:45 UTC — tick: sweeps 105/120 (15 running), 0 held, 0 failures. Material pack complete except the sweep
  section (report_material/findings.md written).
- 2026-12-01 11:30 UTC — MATERIAL PACK written to report_material/ (README, tables.md 467 lines, report_data.json, 29 figures,
  hyperparameters.md, AI_USAGE_draft.md; findings.md to follow after the sweeps). Scripts: scratchpad report_data.py,
  make_tables.py (copies worth keeping in .claude/chtc/ before the session ends).
- 2026-12-01 11:15 UTC — tick: sweeps 102/120 (18 running), 0 held, 0 failures; fair_sens.sub ready. Page v5 (six tasks).
  Building the material pack (report_material/: tables.md, hyperparameters.md, AI_USAGE_draft.md, figures, data).
- 2026-12-01 10:50 UTC — CARRACING FAIR TEST (3 repeats, matched; rounds only up to n=100 in its config): WTM 5.13/3.26/3.07/
  2.86 vs WM 6.69/7.24/7.44/7.16 at n=0/5/20/100 (-59% at n=20); 8/8 worlds at n=20; per world WTM ~0.01-0.16 vs WM ~3-4,
  except NoBrake (24 vs 33, both bad). WTM better even at n=0. No knobs: 5.12 at n=20 (knobs matter for the car too).
- 2026-12-01 10:45 UTC — tick: CarRacing fair tests DONE (8) -> analysing. Sweeps 87/120, 33 running, 0 held, 0 failures.
- 2026-12-01 10:15 UTC — tick: CarRacing 72/72 results -> watcher submitted its 8 fair tests (10:09 UTC). Sweeps 71/120.
  57 running, 0 held, 0 failures.
- 2026-12-01 09:50 UTC — cause of the CarRacing no-knobs re-failure: resubmit_missing.sh built its submit file from the generic
  adapt.sub (MuJoCo image, no Box2D). Fixed to use adapt_<task>.sub (wtm-car.sif for the car); resubmitted.
- 2026-12-01 09:45 UTC — tick: sweeps 54/120 results; CarRacing 47 results but 24 noknobs jobs FAILED again after the
  resubmission -> investigating. 67 running, 0 held.
- 2026-12-01 09:25 UTC — CarRacing no-knobs config was missing (same mistake as before, 6th task) -> created, code re-staged,
  16 doomed queued jobs removed, stubs deleted, missing lines resubmitted (64, deduplicated against running copies).
- 2026-12-01 09:15 UTC — tick: CarRacing WTM memory done -> watcher submitted its 72 adaptation jobs (09:01 UTC); 7 FAILED outs
  in 30 min -> checking (likely CarRacing). Sweeps: 32/120 results. 0 held.
- 2026-12-01 08:45 UTC — tick: 113 running, sweep results 5 (cheetah) + 3 (hopper) of 120, 0 held, 0 failures; page v3 with
  n=500 strips and two loss-case strips. CarRacing WTM training 2 h 43 min (checking its step).
- 2026-12-01 08:15 UTC — tick: 119 running, first 2 sweep results in, 0 held, 0 failures. CarRacing WTM training 2 h 13 min.
  Making n=500 push filmstrips + loss-case strips (hopper Disable0, walker Swap03) on faistos.
- 2026-12-01 08:15 UTC — tick: unchanged, 121 running (sweeps 1 h 45 / 50 min in; CarRacing WTM training 1 h 43 min, its
  episodes are twice as long), 0 held, 0 failures.
- 2026-12-01 07:45 UTC — tick: 121 running (120 sweep/strictness jobs, CarRacing WTM training 1 h 13 min), 0 held, 0
  failures. Page v2 published with walker + filmstrips. Waiting on: sweeps (~3 h), CarRacing memory -> 72 jobs -> 8 fair tests.
- 2026-12-01 07:30 UTC — WALKER FAIR TEST (3 repeats, matched): WTM LOSES: 8.57/7.76/6.96/7.06/6.29/5.63 vs WM 5.21/5.21/5.28/
  5.17/5.20/5.13 at n=0/5/20/100/500/10000; wins only HeavyGravity (1.09 vs 3.67) and WeakAll (0.23 vs 5.36); WTM n=0 (8.57) worse
  than nothing-changes (7.04): the walker WTM memory itself rolls out badly. HEDGED START n=0 (prior gain 0.5): cheetah 9.54 (was
  11.26; WM 11.25), hopper 9.56 (was 12.34; WM 8.71), finger 6.86 (was 8.34; WM 6.90): removes most of the n=0 gap; per world it
  helps big changes and hurts small ones. Push filmstrips made for 6 worlds (runs/<task>/figures/*push*.png).
- 2026-12-01 07:20 UTC — INCIDENT: an rsync meant to fetch 12 result tarballs from CHTC copied whole result folders (10 GB) to
  the laptop scratch and then to faistos, filling faistos's disk (0 free). Deleted the copies on both machines (duplicates of
  CHTC originals; nothing else touched); faistos back to 7.8 GB free. Lesson: never rsync with a pattern in the remote path;
  extract the needed files on the access point and copy those.
- 2026-12-01 07:00 UTC — filmstrips (.claude/chtc/filmstrip.py, run on faistos): real vs WM vs WTM imagined frames for cheetah
  Swap03/FlipAll/WeakAll at n=20 and 500 -> runs/cheetah_run/figures/ (local copy). Walker 90/90 -> fair tests running. n=0
  hedged-start runs done (30) -> fair tests submitted (matched_n0). CarRacing WM training 3rd try finished -> checking.
- 2026-12-01 07:10 UTC — USER: test whether the shortfalls can be fixed. Submitted on CHTC: (a) hopper strict20 (min
  transitions for relink/settings/new rule 2 -> 20), strict20_hold05, hold05, nofinetune x 10 worlds (40 jobs); cheetah strict20,
  strict20_hold05 (20); (b) hedged start prior_gain 0.5 (repair.py, default off) at n=0 only (stages/experiment_n0.yaml) for
  cheetah, hopper, finger (30 short jobs). Fair tests for all of these by hand when done (folders matched_sens*, matched_n0).
- 2026-12-01 06:50 UTC — CarRacing WM training failed AGAIN on the same node: an RTX PRO 6000 Blackwell (capability 12.0), too
  NEW for the cu126 torch build. train.sub now asks for capability 8.0-9.0. Resubmitted (3rd try). WTM CarRacing training runs
  on another node.
- 2026-12-01 06:45 UTC — tick: 62 running (walker's last job in its n=10000 round; 60 sweep jobs; CarRacing WTM training);
  CarRacing WM training resubmitted and finished -> checking its log. 0 held.
- 2026-12-01 06:25 UTC — CarRacing WM training FAILED on a P100 node (torch build has no kernel for it) and pip hit PEP 668 on
  that node's image copy. Fixes: train.sub gpus_minimum_capability = 8.0; run_train.sh pip --break-system-packages with
  fallback. Bad output set aside (outputs/train/FAILED_...), WM training resubmitted; the WTM one is running. The '30 sens
  outputs' were a glob false alarm (matched noknobs); the sweep is running (26 jobs).
- 2026-12-01 06:15 UTC — tick: results page published (https://claude.ai/artifact/GYdZUsRk2vXThTf9wDP6UX, data file
  report_data.json; rebuild with scratchpad/report_data.py then republish). Walker 89/90 (one slow job), CarRacing WM memory
  trained, WTM training; sensitivity/ablation 26 running; 1 FAILED .out in the last 30 min -> checking.
- 2026-12-01 06:10 UTC — HOPPER FAIR TEST complete (3 repeats, matched set): WTM 12.34/13.71/11.25/8.62/8.01/7.63 vs WM
  8.71/8.74/9.76/8.71/9.55/8.76 at n=0/5/20/100/500/10000; no knobs 12.34/14.35/12.52/9.03/8.62/7.87. LOSS at n<=20 (3/10 worlds),
  tie at n=100, -16% at n=500 (5/10), -13% at n=10000. WTM n=0 worse than nothing-changes (12.3 vs 10.7): the hopper WTM memory
  rolls out poorly on the matched episodes; on the 'official' set it wins from n=20. Weak spots: one-motor worlds (Disable0 13.6
  vs 6.5, Weak2 14.7 vs 6.6, LowFriction 16.4 vs 8.4). CarRacing data done; shared tar -> CHTC; 2 GPU trainings submitted.
- 2026-12-01 06:05 UTC — USER: all submission MATERIAL ready by end of 1 Dec (they write the report/slides). Launched on CHTC
  (cluster 9127078, 60 cheetah jobs, 1 repeat, knobs on): SENSITIVITY holdout_min_improvement 0/0.05/0.10 (main 0.02) and
  ABLATIONS norelink / nosettings / nofinetune (stages/world_theory_model_<v>.yaml). Fair test for them by hand when done
  (output folder matched_sens, with the 3 main runs for reference). CarRacing: image wtm-car.sif OK (705 MB), data collecting
  on faistos (carracing_data.sh PID 716139), 72+8 jobs pre-generated, watcher knows the task.
- 2026-12-01 05:45 UTC — tick: hopper 90/90 -> fair tests submitted (05:39 UTC, running). Walker 88/90 (2 running). 0 held,
  0 failures. Preparing the report data script meanwhile.
- 2026-12-01 05:15 UTC — tick: 10 jobs left (walker 82/90, hopper 88/90), 0 held, 0 failures. When the queue empties: run
  resubmit_missing.sh for any straggler, then the watcher submits the two fair tests.
- 2026-12-01 04:50 UTC — FINGER FAIR TEST, 3 repeats, complete: WTM knobs 8.34/2.80/1.91/1.88/3.28/2.00 at n=0/5/20/100/500/10000;
  no knobs 8.34/5.25/3.38/3.14/3.48/2.91; WM 6.90/6.91/6.91/6.97/6.96/6.92. WTM -72% at n=20, 10/10 worlds; at n=500 8/10
  (Disable0/DisableHalf 7.0 vs 6.1: the late fine-tune undoes the n=20 repair 0.59 -> 7.0, back to 0.7 at 10000). n=0: WTM 8.34
  worse than WM 6.90 and nothing-changes 5.11 (finger WTM over-confident before data). Knobs: Flip0 2.85 vs 9.55, FlipAll 3.2 vs 9.5.
- 2026-12-01 04:45 UTC — tick: finger fair test (complete set) DONE -> analysing. Walker 66, hopper 86 real results; 28 running,
  0 held, 0 failures.
- 2026-12-01 04:15 UTC — tick: finger 90/90 -> fair tests resubmitted by the watcher (04:07 UTC, complete set). Walker 63, hopper
  82 still running (45 jobs), 0 held, 0 failures.
- 2026-12-01 03:50 UTC — CHEETAH FAIR TEST, CHTC, 3 REPEATS (strict, matched set): WTM knobs 11.26/6.40/4.43/2.72/2.26/1.84 at
  n=0/5/20/100/500/10000; no knobs 11.26/9.07/6.55/4.37/3.30/2.30; WM 11.25/11.59/11.28/12.48/11.34/10.78. WTM -61% at n=20, -80%
  at n=500; wins 10/10 worlds at n=20 (HeavyGravity 20.5 vs 21.3 marginal), 9/10 + tie at n=500. Repeat spread WTM n=20
  3.89/5.33/4.07, WM 11.28/11.27/11.29. NOTE: this CHTC-trained WM never improved (10.8 at n=10000) while the faistos WM
  replicate reached 2.38: the WM fine-tune acceptance is fragile; report both replicates.
- 2026-12-01 03:45 UTC — tick: cheetah fair test (CHTC, 3 repeats) DONE -> analysing. 49 running (walker 63, hopper 69, finger
  89 real results), 0 held, 0 failures. Local CSVs: runs/<task>/matched_normal/.
- 2026-12-01 03:15 UTC — tick: cheetah 90/90 real results -> watcher submitted its 10 fair tests (03:01 UTC, queued). Walker 60,
  hopper 69, finger 83 still running their last lines; 62 running, 0 held, 0 failures.
- 2026-12-01 02:45 UTC — tick: CHTC 73 running, 0 held, 0 failures. Real results: cheetah 88/90, walker 60, hopper 66, finger 78,
  reacher 90 (fair done). Waiting for the last long runs; fair tests follow via the watcher. faistos idle.
- 2026-12-01 02:20 UTC — KNOBS ABLATION (cheetah, faistos, 1 repeat, fair test): mean n=5/20/100/500: knobs 6.11/3.88/2.94/1.90,
  no knobs 9.10/5.49/3.81/2.98, WM 12.39/10.74/9.79/5.61. Knobs matter where motors are reversed or weak: FlipAll 1.78 vs 16.9,
  Flip0 1.79 vs 4.10, WeakAll 0.11 vs 1.88 at n=20; elsewhere equal. Without knobs the WTM still beats WM at every n >= 5.
- 2026-12-01 02:15 UTC — tick: CHTC 85 running, 0 held, 0 failures; real results cheetah 85, walker 60, hopper 66, finger 76,
  reacher 90. faistos normal_noknobs.sh DONE (fair test with knobs vs no knobs, 1 repeat) -> analysing. Nothing left running on
  faistos (2 cores, 9.1 GB free).
- 2026-12-01 02:05 UTC — resubmit_missing.sh detection fixed (same bug); 68 stubs deleted; missing lines resubmitted (walker 32,
  hopper 24, finger 14, cheetah 8; duplicates of still-running jobs removed). Fair test sets: 'matched' (on-the-fly 20 episodes
  for worlds without a stored set; harder, errors ~2.5x) vs 'official' (adaptation held-out set). Hopper disagrees between them:
  matched n=20 WTM 11.3 vs WM 9.8, official 3.84 vs 4.75; n=500 both favour WTM. Report both. Finger/reacher clear on both.
- 2026-12-01 02:00 UTC — FAIR TESTS (CHTC, 3 repeats, matched set): finger WTM 1.91 vs WM 6.91 at n=20 (-72%), 10/10 worlds;
  reacher 7.21 vs 27.9 (-74%), 10/10 at every n, knobs clearly better than no-knobs (Flip0 10.3 vs 22.9); hopper WEAK: n=20 11.3 vs
  9.8 (loss), n=500 8.0 vs 9.6, WTM n=0 12.3 worse than nothing-changes 10.7 -> checking matched vs official sets. BUG: the
  watcher counted FAILED stubs (the FAILED line is not the log's last line) -> hopper/finger fair tests ran before all no-knobs
  results existed (noknobs columns mostly missing). Fixed detection, stubs deleted, fair markers for hopper/finger cleared ->
  the watcher reruns them when the 90 real results are in. Reacher's fair test is complete and valid. Cheetah 82/90, walker 88/90.
- 2026-12-01 01:20 UTC — CHTC back. hopper/finger/reacher adaptations COMPLETE (90 each); cheetah 72/90, walker 82/90. Their
  30 fair-test jobs were HELD: the run list had commas, which split the submit file's queue line (wrong arguments, wrong output
  name). Fix: ';' between runs in fair_jobs (make_jobs.sh), run_fair.sh converts back. Held jobs removed, markers cleared, the
  watcher resubmits. No adaptation failures in the last hour.
- 2026-12-01 01:15 UTC — tick: CHTC still unreachable (user login needed). faistos normal_noknobs.sh running, 0/10 done yet
  (WTM runs take ~3-4 h), 13 cores, 9.2 GB free.
- 2026-12-01 00:45 UTC — tick: CHTC still unreachable (needs user Duo login since ~23:30 UTC). faistos normal_noknobs.sh
  running (10 adaptations, 12 cores), 9.2 GB free. Nothing else to do until CHTC is back.
- 2026-12-01 00:15 UTC — STRICT SETTING, CHEETAH, FAIR TEST (faistos, 1 repeat, both trained on the normal world only; WTM =
  search + knobs): mean 10-step error WTM vs WM: n=0 11.27 vs 11.22 (tie), n=5 6.11 vs 12.39 (-51%), n=20 3.88 vs 10.74 (-64%),
  n=100 2.94 vs 9.79 (-70%), n=500 1.90 vs 5.61 (-66%), n=10000 1.54 vs 2.38 (-35%). Per world n=20: WTM wins 9/10 (loses
  HeavyGravity 18.9 vs 14.3); n=500: 9/10 (HeavyGravity 5.68 vs 5.27 ~tie). Knobs did it: FlipAll 1.78 vs 27.2, Flip0 1.79 vs
  11.8, WeakAll 0.11 vs 6.7 at n=20. Steps to 90% recovery: WTM 5-100 in 8 worlds; WM 2500-10000 almost everywhere. Also beats
  the OLD randomised-world WTM (e.g. FlipAll 22.7). Caveat: 1 repeat; CHTC gives 3 repeats + no-knobs ablation. normal_noknobs.sh
  now running on faistos. CHTC still unreachable (user Duo).
- 2026-11-30 23:45 UTC — tick: CHTC connection dropped again (needs the user's Duo login); jobs and watcher run on without
  it. faistos normal.sh 18/20 adaptations done, 2 cores, 9.9 GB free. First cheetah WTM results (DisableHalf, no knobs): 2.02 ->
  0.16 at n=100 (true theory found), 0.39 at n=10000 (fine-tune after n=100 slightly hurts the fixed set); WM flat at 2.83.
- 2026-11-30 23:15 UTC — tick: CHTC 227 running, 0 held, 0 new failures. Results: cheetah 32 (first 2 WTM done after ~2.5 h),
  walker 61, hopper 57, finger 84, reacher 41. faistos normal.sh 13/20, 7 cores, 10 GB.
- 2026-11-30 22:45 UTC — tick: CHTC ~255 running, no new failures, watcher auto-released one memory hold. Results: walker 60,
  hopper 57, finger 65, reacher 18, cheetah WM 30; cheetah WTM 60 still running (2 h). faistos normal.sh 12/20, 8 cores, 11 GB.
- 2026-11-30 22:26 UTC — peek into a running cheetah WTM job (Swap03, knobs): at round n=500 after ~80 min; its held-out
  rollout error 0.54 vs World Models 3.01 on the same held-out set (07's own measure). Rounds 2500 and 10000 remain (~1-2 h).
  Watcher now auto-releases memory-held jobs (+6 GB).
- 2026-11-30 22:22 UTC — CHTC back (user re-logged). 250 running, 50 idle; reacher's 90 jobs submitted by the watcher (9120157).
  3 adaptation jobs held at 10 GB (finger, reacher) -> RequestMemory 16 GB for held + idle jobs, released; adapt.sub 16GB.
  Cheetah WTM jobs (60) 1 h 35 min in, none finished yet (the long ones). Results in: walker 60, hopper 56, finger 56, cheetah 30 WM.
- 2026-11-30 22:15 UTC — tick: faistos normal.sh 10/20 adaptations done (WTM ones still running), 10 cores, 11 GB free.
  CHTC UNREACHABLE: the ssh master connection dropped (Permission denied in BatchMode = new login needs Duo). Jobs keep running
  there under HTCondor and the watcher. Asked the user to run `ssh chtc` once.
- 2026-11-30 21:47 UTC — tick: faistos normal.sh 10/20 adaptations done, 10 cores, 11 GB free. CHTC 229 running: the 35 recent
  FAILED outs are stragglers of the removed old finger batch (wrong worlds / old code), not new failures. Watcher now counts only
  results whose 07 log says DONE, deletes FAILED stubs, ignores folders outside the task's world list; junk world folders
  removed. One finger job held at 10 GB -> 16 GB, released. No cheetah WTM job finished yet (60 running, ~1 h).
- 2026-11-30 21:27 UTC — code re-staged (4 new noknobs configs), per-task world lists regenerated, resubmitted missing jobs:
  walker 30 (9119918), hopper 44 (9119919), finger 76 (9119920); old finger batch 9119874 removed; watcher resumed (PID 2976768).
  Running: cheetah WTM 60 (9119833), walker/hopper knobs+WM remainder, reacher WTM training. Helper: .claude/chtc/resubmit_missing.sh.
- 2026-11-30 21:20 UTC — tick: faistos normal.sh adapting (20 runs, 36 cores); WTM normal memory done (epsilon_0 0.188).
  DISK: released reserve_07.bin (7 GB) at 3.7 GB free -> 11 GB. CHTC: 72 adaptation jobs FAILED fast for two reasons: (1) the
  no-knobs stage config existed only for cheetah -> created for the 4 other tasks; (2) make_jobs.sh used cheetah's world names
  for every task (hopper has Swap02/Weak2, finger/reacher Swap01/Weak1, no HeavyGravity for finger/reacher, reacher HighDamping)
  -> per-task world lists. 1 job held (6 GB memory) -> request_memory 10 GB, released. Watcher paused; wrong queued jobs removed.
  Next: re-stage code, regenerate lists, resubmit missing (resubmit_missing.sh), resume watcher.
- 2026-11-30 20:45 UTC — tick: walker WTM memory trained on CHTC -> watcher submitted walker's 90 adaptation jobs (cluster
  9119830). Cheetah WTM memory trained on CHTC too (run_world_theory_model_normal_chtc): DECISION: use it as THE cheetah WTM on
  CHTC (all 5 tasks then CHTC-trained, same recipe); faistos's copy (step 3500/4000) stays as an independent replicate via
  normal.sh. Building inputs/run_cheetah_run_world_theory_model_normal.tar.gz (memory + old WTM policy file) -> watcher submits
  cheetah's 60 WTM jobs. faistos 1 core, 4.1 GB free; no failures anywhere.
- 2026-11-30 20:15 UTC — tick: faistos WTM step 2500/4000 (held-out 0.383), ~21:10 UTC; 4 cores, 4.1 GB free. CHTC: 5 WTM
  trainings running (cheetah 44 min, others ~33 min), 30 cheetah WM results in, no holds/failures, watcher alive. Job log file
  names now carry the task. Next: WTM memories -> watcher submits 4 x 90 adaptations; copy cheetah WTM memory from faistos.
- 2026-11-30 20:15 UTC — CHTC: all 30 cheetah WM adaptations DONE (~19 min each). Render check inside the container OK.
  WM fine-tune accepted in 10/90 rounds (FlipAll etc.), never in the swap worlds; on faistos the same model accepted lr 1e-3 at
  n=500 in Swap03 and its fixed held-out error went 2.25 -> 9.94 (over-fits a one-episode buffer): the baseline's honest
  behaviour, same protocol as before. 07 fix: controller optional when policy.pt is missing (prediction-only runs; CHTC-trained
  memories have none). adapt.py now logs every fine-tune try. Code re-staged to CHTC, watcher restarted. Clean-up: run folder
  world_models_normal_smoke on faistos (smoke test only).
- 2026-11-30 19:47 UTC — tick: faistos normal.sh alive (WTM step 1600/4000, ~21:10 UTC), 1 core, 4.1 GB free. CHTC: 34 jobs
  running (30 cheetah WM adaptations, 4 GPU trainings), 3 idle; walker + hopper WM memories already trained (4 min each on an
  L40S); watcher alive. No failures, no held jobs. Next: WTM memories -> watcher submits adaptations.
- 2026-11-30 19:58 UTC — CHTC smoke test PASSED. Per-task output layout + watcher in place (see RUNNING JOBS). 30 cheetah
  WM adaptation jobs running/queued (9119335); 9 GPU trainings queued/running. faistos: WTM memory step ~1700/4000 (slower, GPU
  shared), ~21:20 UTC. Next: copy the cheetah WTM run tar to CHTC when done; watch outputs.
- 2026-11-30 19:50 UTC — image OK (3rd build, OSMesa verified). Run-file names now carry the task (run_<task>_<name>.tar.gz)
  to stop walker/hopper/finger trainings overwriting each other: cluster 9119266 removed, resubmitted as 9119320 (6 GPU jobs);
  reacher trainings submitted; cheetah WM adaptation 30 jobs queued (9119295/6); smoke test 9119294 queued. 4-task data done.
- 2026-11-30 19:40 UTC — CHTC: smoke test ran end to end but 07 failed: no OSMesa in the image (apt-get failed in the build
  sandbox: no /tmp; %post did not stop). Def fixed (set -e, mkdir /tmp, -dev packages), 3rd build running. 30 WM adaptation jobs
  removed before running. USER: plan + times given (stage table in chat): cheetah fair test ~20:30 CST, 4 tasks ~22:00 CST,
  returns overnight, report Tue morning. ssh config: ControlPersist yes (new master 13:35 CST). Data: walker, hopper, finger
  normal-world series done on faistos (reacher running); walker + hopper shared tars on CHTC. faistos disk 4.6 GB free.
- 2026-11-30 19:28 UTC — CHTC: CPU image wtm-cpu.sif (503 MB, python 3.12 + torch 2.14.1 cpu + mujoco 4.0.1 + dm_control + OSMesa)
  built in an interactive build job and placed in chtc:~/wtm/. Submit-file bug fixed ("env" is reserved -> "task"). Smoke test
  adaptation job (cluster 9119183: world_models_normal, Weak3, rounds 0/1/5 + 1 episode) submitted. Next: check it, then the 90
  cheetah adaptation jobs once the WTM memory (faistos) is done.
- 2026-11-30 19:22 UTC — tick: normal.sh alive (WM normal trained: held-out 0.956, probe 0.83; WTM at step 1000/4000, held-out
  0.543, no NaN), ~21:05 UTC done, then adaptation. 1 core, 7.2 GB free. CHTC: account works (ap2002, HTCondor 26.2), hello job
  queued; job files in .claude/chtc/ (Dockerfile, run_*.sh, *.sub, make_jobs.sh, stage_inputs.sh); cheetah inputs (270 MB) and 90+10
  job lines staged in chtc:~/wtm. BLOCKED on the container: needs Docker Desktop + docker login on the laptop (asked the user).
  USER: leave faistos running, redo everything on CHTC, target 8 h. Next: build+push image, test 1 job of each kind, launch.
- 2026-11-30 19:15 UTC — MOTOR KNOBS implemented (wtm.py model.gain + fit_gain; repair.py: reverse candidate in relink, gain
  rows + one common gain in settings, relink resets gain to 1; config repair.motor_knobs, true in main configs, false in stages).
  10 repair tests pass on faistos (reversed motor -> gain -1.01, weak motor -> gain 0.40). normal.sh: data done in 4 min (1000
  episodes), both memories training since 18:47 UTC; its WTM adaptation will use the knobs (main config); the no-knobs ablation
  is queued (normal_noknobs.sh). Next: memories done ~22:00 UTC, adaptation, fair test.
- 2026-11-30 18:42 UTC — status loop restarted (cron 80445423, every 30 min, .claude/loop.md rewritten: report + recover,
  no new phases without the user). normal.sh alive 6 min, still in pytest (machine load 31), 1 core, 9.6 GB free. Next: data collection.
- 2026-11-30 18:30 UTC — USER DECISION: main method = search-only WTM, no programmer, no puzzles, no practice worlds,
  no grounding ("the perfect thing: better without seeing those environments"). Code moved to
  .claude/archive/neo_programmer_2026-11-30/ (programmer.py, practice.py x2, joint.py, grounding.py x2, practice_worlds.py,
  test_wtm_programmer.py, stage s4* configs); repair.py, wtm.py, mdn_rnn.py, 04, 07, 01, envs/__init__.py and all configs
  stripped. NOT YET SYNCED OR TESTED on faistos (VPN down). USER 2026-11-30 later: the rival is PLAIN World Models (no practice for either side); vs plain WM the search-only WTM wins at every n >= 5 (see EXPERIMENT_PLAN). For the record, vs practised WM (physics_nog):
  n=5 9.27 vs 9.05, n=20 7.67 vs 5.15 (loss = FlipAll 22.7 vs 5.6, HeavyGravity 20.2 vs 7.5; other 8 worlds 4.23 vs 4.81),
  n=50 4.78 vs 5.09, n=100 4.28 vs 4.75, n=500 3.38 vs 4.40, n=10000 2.29 vs 2.53. Next: sync + pytest; then motor knobs
  (sign +-1 and gain per motor as settings, as the CS 839 state-based NEO-T had); check why the background settings edit
  fails at n=20 in HeavyGravity (joint model reached 9.1 with the same search); rerun 10 worlds x 3.
- 2026-11-30 16:15 UTC — wm_fix + neo DONE, results in runs/cheetah_run/matched_neo (copied local). Mean fair 10-step error
  n=0/5/20/100/500/10000: WM physics_nog (no grounding, strongest WM) 4.43/9.05/5.15/4.75/4.40/2.53; WM physics2 (grounding on
  most likely Gaussian) 16.23/16.62/16.37/15.24/8.45/3.47 = grounding still breaks WM; WTM joint 9.24/7.56/5.65/4.12/3.02/2.09;
  WTM neo (trust programmer n<20) n=1 12.73 (joint 9.24), n=5 7.16, n=20 6.04: NOT KEPT. WTM joint loses n=0 and n=20 (FlipAll
  20.68 vs 5.63), wins n=5 and n>=50. Next: fix FlipAll / n=0 (WTM too sure of its links), then stages 6-7.
- 2026-11-29 17:00 CST: physics.sh results (matched_physics, 3-repeat means, n=0/5/20/100/500/2500/10000):
  WTM joint 9.24/7.56/5.65/4.12/3.02/2.48/2.09 = best WTM everywhere; vs S0 (10.47/9.45/8.02/4.52/3.46/2.67/2.27)
  n=20 -30%, n=500 -13%: STAGE KEPT (first one). WTM+sample 10.47/10.19/5.94/4.38/3.50/2.96/2.28: sampling alone no
  gain (n=5 worse). WM+practice 5.06/6.13/5.80/5.26/4.35/3.28/2.51 vs WTM joint: WM better n<=5, tie n=20, WTM -22%
  n=100, -31% n=500. WM+physics+grounding BROKEN (16.2 at n=0, worse than nothing-changes): grounding the mixture
  mean is exploitable. Fixed (ground the most likely Gaussian) and started wm_fix.sh. Released reserve_08 (6.4 -> 14 GB).
- 2026-11-28 08:58 CST: physics.sh training done. Joint WTM: train state 0.204, but normal-world held-out error
  (epsilon_0) 0.332 vs 0.365 of the original WTM (-9%); link accuracy 0.94. WM physics held-out 0.953 (orig 0.972).
  Sampling runs done; 51/90 adaptations done, 0 failed. Released disk reserve_09 (free was 4.2 GB, now 12 GB).
  Next: remaining adaptations, then fair test in matched_physics.
- 2026-11-28 02:55 CST: user asked "do all three" (NEO-S sampling, joint training with state grounding, physics
  practice for both). Code: programmer.propose_theories, repair programmer_samples/starts, wtm soft links, joint.py,
  grounding.py (both algos), 04 --grounding/--train-joint, practice_worlds.py, 01 --seed-offset. physics.sh started.
  First lines: WM step 100 4.7 min/100 (GPUs shared at 99%); joint step 100 13 min/100 (~9 h), state 0.376 (trained
  WTM 0.147): watch whether it recovers; link accuracy 0.92. Next: check joint state loss by step 500.
- 2026-11-28 02:25 CST: practice.sh and noise.sh done (results copied to runs/cheetah_run/matched_practice, matched_noise).
  Mean fair 10-step error, 10 worlds, mean of 3 repeats [min-max]: n=0/5/20/100/500/2500:
  WM 9.35/10.20/12.39/8.24/5.47/3.23; WM+practice 5.06/6.13/5.80/5.26/4.35/3.28; WTM S0 10.47/9.45/8.02/4.52/3.46/2.67;
  S4b 10.47/8.64/6.80/4.32/3.53/2.80; WTM+practice 10.47/8.22/5.99/4.21/3.44/2.93. Repeat spread of the 10-world mean is
  small (n=500 about +-4%). Practice helps WM far more (n=20 -53%) than the WTM (-25%); both practised: tie at n=20, WTM
  -20% at n=100 and -21% at n=500, WM better at n<=5. WTM+practice vs S0 fails the keep rule (n=500 -1%). WM practice
  held-out normal loss 0.940 (before 0.972), no loss in the normal world. Next: stage 3 fair test (still running).
- 2026-11-27 17:05 CST - USER: "world models should also be trained like that ... we want to see if wtm adapts better to
  multiple worlds". Built shared practice puzzles (weak and reversed added; theta loss only where strength kept), 04
  --practice (WM) and the programmer on the same puzzles; test_wtm_programmer.py adds test_practice_puzzles. STARTED
  practice.sh. noise.sh near its end (48+/60).
- 2026-11-27 16:57 CST - status: noise.sh 48 of 60 adapted (S0 repeats at their last round, S4b repeats n=500-10000).
  s3: 5 worlds at n=500. Disk was 3.4 GB: RELEASED ~/disk_reserve/reserve_10.bin (7 GB), now 11 GB free (reserve_01-09 left).
- 2026-11-27 14:33 CST - tick: noise.sh 15 of 60 adapted (WM repeats done), WTM repeats n=50-500. s3: 5 worlds at n=500.
  No tracebacks. Disk 4.1 GB. The 20-minute loop cron (9642ae12) reached its 7-day end and was deleted; no more ticks
  unless the user asks for it again.
- 2026-11-27 14:13 CST - tick: noise.sh 3 of 60 adapted (WM repeats at their last round), WTM repeats n=20-100. s3 unchanged.
  No tracebacks. Disk 4.2 GB. Next: noise fair test (2-3 h).
- 2026-11-27 13:53 CST - tick: noise.sh: WM repeats near the end, WTM S0/S4b repeats at n=20-50. s3 unchanged. No tracebacks.
  Disk 4.3 GB. Next: noise fair test.
- 2026-11-27 13:33 CST - tick: noise.sh 1 of 60 adapted, 69 adapt workers; we use the full 100 cores (taskset), load 300 from
  threads, so all runs are slower. s3: 4 worlds at n=500. No tracebacks. Disk 4.7 GB (falling ~1 GB/20 min with the
  repeats' checkpoints): release reserve_10 if below 3 GB. Next: noise fair test.
- 2026-11-27 13:14 CST - S4b FAIR TEST (matched_s4b, mean n=5/20/100/500): S0 9.27/8.17/4.32/3.38, S4 8.27/7.29/4.30/3.77,
  S4b 8.26/7.07/4.33/3.74. The 10% margin changed only LowFriction n=20 (3.83 vs 6.00) and Disable0 n=500: the proposals win
  by large margins. Not kept (n=500 +11%). NOISE FOUND: HeavyGravity n=500 S4b made the same edits as S0 (no programmer) but
  got 8.68 vs 7.29 only through a different random-number state, so one run per stage cannot resolve 10%. Added 07 --repeat
  and STARTED noise.sh (WM, S0, S4b x repeats 1, 2) to measure the spread before judging stages.
- 2026-11-27 12:53 CST - tick: s4b 9 of 10 adapted (SwapSides at n=2500). s3: 3 worlds at n=500. No tracebacks. Disk 5.7 GB.
  Next: s4b fair test (soon).
- 2026-11-27 12:33 CST - tick: s4b 4 of 10 adapted, rest n=2500. s3: DisableHalf reached n=500 (votes end at 100, so faster
  now). No tracebacks. Disk 5.7 GB. Next: s4b fair test.
- 2026-11-27 12:13 CST - tick: s4b at n=500-2500, no tracebacks. s3 unchanged. Disk 5.8 GB. Next: s4b fair test (~1 h).
- 2026-11-27 11:53 CST - tick: s4b at n=100-500, no tracebacks. s3 unchanged (7 at n=100). Disk 5.8 GB. Next: s4b fair test.
- 2026-11-27 11:33 CST - tick: s4b at n=50-100, no tracebacks. s3: 7 worlds at n=100. Disk 5.9 GB. Next: s4b fair test.
- 2026-11-27 11:13 CST - tick: s4b adapting (n=20-50), no tracebacks. s3: 6 worlds at n=100. Disk 5.9 GB. Next: s4b fair test.
- 2026-11-27 10:57 CST - S4 FAIR TEST (matched_s4; mean 10-step error over 10 worlds, n=5/20/100/500): WM 10.40/12.41/8.26/5.49,
  S0 9.27/8.17/4.32/3.38, S4 8.27/7.29/4.30/3.77. n=20 -11% (passes) but n=500 +12% (fails): NOT KEPT as is. Big wins:
  Swap03 n=20 2.89 vs 9.17, FlipAll n=5 14.3 vs 22.7, SwapSides n=20 9.7 vs 13.2. Losses: DisableHalf n=20 6.09 vs 2.12,
  LowFriction, WeakAll n=20 (the proposal for an unseen kind of change, e.g. wrong links in WeakAll, won on the short held-out
  tail). Added repair.programmer_min_improvement (0.0 everywhere; s4b 0.1) and STARTED s4b (PID 98790). Test passed.
- 2026-11-27 10:33 CST - tick: s4 5 of 10 adapted, rest at n=2500-10000. s3 unchanged. No tracebacks. Disk 6.4 GB.
  Next: s4 fair test.
- 2026-11-27 10:13 CST - tick: s4 1 of 10 adapted (DisableHalf), rest n=500-2500. s3: 5 worlds at n=100. No tracebacks.
  Disk 6.4 GB. Next: s4 fair test.
- 2026-11-27 09:53 CST - tick: s4 at n=100-2500, no tracebacks. s3 unchanged (3 worlds at n=100). Disk 6.5 GB.
  Next: s4 fair test (likely within ~1 h).
- 2026-11-27 09:33 CST - tick: all alive, no tracebacks. s4 at n=50-100 (rounds ~12-20 min). s3: 3 worlds at n=100.
  Disk 6.6 GB (falling ~0.2 GB/20 min; release a reserve file below 3 GB). Next: wait for s4 fair test.
- 2026-11-27 09:13 CST - tick: s4 adapting (n=20-50). First signs (07's own held-out 1-step error, S4 vs S0): Swap03 n=20
  0.52 vs 2.32 (programmer proposed links [3,1,2,0,4,5], exactly the swap), SwapSides n=5 2.86 vs 4.24, Disable0 same,
  DisableHalf WORSE n=20 1.35 vs 0.85, n=50 0.87 vs 0.46 (a programmer start won on the buffer's held-out tail). Fair test
  decides. s3: Flip0, WeakAll reached n=100. Disk 7.0 GB.
- 2026-11-27 08:53 CST - tick: PROGRAMMER TRAINED (20000 steps, 36 min): link loss 0.127, link accuracy 0.966 on training
  windows, setting loss 0.013. s4 starts its adaptation within a minute. s3 still in n=100 vote round. Disk 7.2 GB.
- 2026-11-27 08:33 CST - tick: programmer at step 8500/20000, link accuracy 0.90-0.93 (0.61 at step 500), setting loss 0.019.
  s4 waiting for it. s3 all 10 worlds still in n=100 vote round. Disk 7.2 GB. Next: s4 adaptation (~20 min from now).
- 2026-11-27 08:18 CST - STAGE 4 WIRED: programmer.py (+ "no rule" labels from random commands), repair_with_previous(...,
  programmer) adds the proposal as one more start (held-out best wins; proposal made from the fitting part only), 07 loads
  programmer.pt when repair.use_programmer, 04 --train-programmer, configs: use_programmer in every WTM config, programmer
  section in cheetah, stages/world_theory_model_s4.yaml (= S0 + programmer). Main configs: settings_try_all_rows false.
  New test tests/test_wtm_programmer.py: 4 passed on faistos. STARTED programmer training. s3 unchanged (n=50).
- 2026-11-27 07:55 CST - S1 SPLIT VERDICT (runs/cheetah_run/matched_s1split, mean 10-step error n=20 / n=500, 10 worlds):
  WM 12.41/5.49, S0 8.17/3.38, S1 8.51/4.15, s1a 8.17/3.38 (= S0 exactly: spare slots + repeated new rules never changed an
  edit), s1b 8.51/4.15 (= S1: the joint settings edit is the whole S1 effect), s1c 7.99/3.87 (relink first; Swap03 n=20 2.64
  vs 9.17, SwapSides n=500 2.52, but FlipAll and HeavyGravity worse). None passes the 10% rule: S0 stays the main WTM.
  Joint settings wins WeakAll/DisableHalf but absorbs FlipAll/SwapSides. Next: stage 3 result, then stage 4.
- 2026-11-27 07:33 CST - tick: s1_split ADAPTATION DONE, 30 of 30, no failures (its all-stages fair test still waits for
  stages123). Added --output-folder to 08_fair_test.py (default unchanged) and STARTED s1_split_test (PID 4027781) so the
  split is scored now. s3 still at its n=100 vote round. Disk 7.3 GB. Next: split verdict; pick the stage 1 part(s) to keep.
- 2026-11-27 07:13 CST - tick: s1_split 16 of 30 adapted, no failures. s3 still in its n=100 vote round. No tracebacks.
  Disk 7.4 GB. Next: wait; fair test after the three chains.
- 2026-11-27 06:53 CST - tick: s1_split 7 of 30 adapted, rest at n=100-10000, no failures. s3 still in its n=100 vote round
  (started ~08:00-10:30 UTC; workers at 100% CPU). No tracebacks. Disk 7.4 GB. Next: wait; fair test after the three chains.
- 2026-11-27 06:33 CST - tick: s1_split 4 of 30 adapted, rest at n=100-10000, no failures. s3 unchanged (n=50, HeavyGravity
  n=20). No tracebacks. Disk 7.5 GB. Next: wait; fair test of all stages after the three chains.
- 2026-11-27 06:13 CST - tick: s1_split first two done (s1b DisableHalf, s1c WeakAll); the rest at n=50-2500. s3: 9 of 10
  at n=50 (HeavyGravity n=20). No tracebacks. Disk 7.6 GB. Next: wait; fair test of all stages after the three chains.
- 2026-11-27 05:53 CST - tick: all alive, no tracebacks. s1_split: most worlds n=50, s1b DisableHalf n=2500, s1b/s1c WeakAll
  n=500. s3: 8 of 10 worlds at n=50. Disk 7.8 GB. Next: wait; fair test of all stages after the three chains.
- 2026-11-27 05:33 CST - tick: all 30 s1_split runs alive and moving fast (n=20-100 in 20 min); 40 adapt workers, load 52.
  Stage 3 unchanged (n=20-50). No tracebacks. Disk 7.9 GB. Next: wait; fair test of all stages after the three chains.
- 2026-11-27 05:13 CST - tick: only 10 of 100 cores busy (stage 3), so STARTED s1_split (PID 3769481): configs
  stages/world_theory_model_s1a/s1b/s1c.yaml. Stage 3 unchanged (n=20-50, 100% CPU each). Disk 8.4 GB.
  Next: s1 parts' adaptation (hours), then one fair test for all stages after stages123 and s3_redo finish.
- 2026-11-27 04:53 CST - tick: no change. 10 stage 3 workers alive, each at 100% CPU (one core each, so a 3-4 h n=100 round is
  normal, not a stall). No tracebacks. Disk 8.4 GB. Next: stage 3 fair test; stage 1 split waits for the user.
- 2026-11-27 04:33 CST - tick: stages 1 and 2 adaptation all done (s2 HeavyGravity finished 10:24 UTC); stages123 now on stage 3.
  Stage 3: WeakAll reached n=50 (held-out 1-step 0.22, down from 0.65 at n=20); others at n=20-50. No tracebacks ("nan" is the
  skipped real return). Disk 8.4 GB. Next: stage 3 fair test when done; stage 1 split waits for the user.
- 2026-11-27 04:15 CST - tick: stages123 (PID 3501214) and s3_redo (3516511) alive, no errors. Stage 3 slow: 3-4 h per round,
  most worlds at n=50 (FlipAll, SwapSides, HeavyGravity, WeakAll at n=20); votes stop after n=100 so later rounds are faster.
  s2 HeavyGravity at n=2500, last s1/s2 world. Load 23, disk 8.4 GB. Next: fair test of stage 3; stage 1 split waits for the user.
- 2026-11-27 04:05 CST - STAGES 1-2 FAIR TEST (cheetah, 10 worlds, mean 10-step error n=20 / n=500): WM 12.46 / 5.55; S0 8.18 / 3.40;
  S1 8.53 / 4.15; S2 8.11 / 3.97. S0 beats WM by 34% / 39%. Stage 1 FAILS the keep rule as a bundle (helps WeakAll n=100 0.30 vs 0.75 and
  DisableHalf, hurts SwapSides n=100 9.86 vs 3.33, Swap03, Disable0). Stage 2 gains <10% over S1. Plan updated. Proposal: split stage 1
  into its three parts (likely the joint settings edit absorbs crossed wires before the re-link runs).
- 2026-11-27 03:53 CST - tick: s1+s2 fair test at SwapSides (8/10). stages123 19/30 adapted. Next: compare stages 0/1/2 against the keep rule.
- 2026-11-27 03:40 CST - VPN back. stages123: tests 35 passed; s1 all 10 worlds adapted, s2 9/10 (HeavyGravity left), s3 very slow (vote = 16
  repairs per round up to n=100; rounds of 1-3 h). Fair test for s1+s2 started by hand (08_fair_test_s12_<world>.log), at Flip0 (4/10).
  Stage 4 (theory programmer) module written on the laptop: algorithms/world_theory_model/memory/programmer.py (not yet wired or synced).
  Disk 8.4 GB.
- 2026-11-27 03:13 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 02:53 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 02:33 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 02:13 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 01:53 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 01:33 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 01:13 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 00:53 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 00:33 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-27 00:13 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 23:54 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 23:35 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 23:14 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 22:55 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 22:38 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 22:17 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 21:54 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 21:35 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 21:15 CST - tick: faistos still unreachable (no VPN). Jobs run on their own.
- 2026-11-26 20:55 CST - tick: faistos unreachable (SSH timeout; VPN likely off). stages123 and s3_redo state unknown; they run without the laptop.
- 2026-11-26 20:15 CST - BUG in stage 3 (mine): the vote scored repairs on an empty buffer at n=0 -> "stack expects a non-empty
  TensorList"; 4 s3 worlds failed twice. Fixed (vote only for 2 <= n <= vote_max_transitions), synced repair.py, started s3_redo.sh.
  s1 and s2 running fine (n=5-20). CPU 10 cores. Disk 9.3 GB.
- 2026-11-26 19:55 CST - MILD_CHEETAH ALL DONE. FAIR TEST one-motor worlds, 10-step error at n=0/5/20/100/500/10000:
  Disable0 WM 4.36/4.36/4.36/4.36/4.36/2.15, WTM 4.31/2.42/1.98/1.98/1.98/2.07; Weak3 WM 2.61/3.22/2.61/2.61/2.61/2.76, WTM
  2.56/2.86/1.95/1.98/1.93/1.96; Swap03 WM 8.37/9.09/13.22/8.37/8.37/3.04, WTM relink-first 8.43/8.43/2.64/2.44/2.44/2.36; Flip0 WM
  9.88/10.12/9.46/9.71/9.03/3.03, WTM 9.30/6.02/4.30/5.14/4.04/2.84; LowFriction WM 3.36/../3.36/2.58, WTM 3.33/../3.33/2.74 (no gain).
  = the paper's pattern: WTM drops within 5-20 transitions, WM flat until 10000. stages123 first try stopped: tests/test_port.py could
  not find the official code (faistos still had references/ at the old path). Moved it to .claude/references on faistos (4/4 pass),
  moved stale old scripts to .claude/archive/scripts_removed, restarted stages123 (PID 3501214). Matched CSVs copied to the laptop.
- 2026-11-26 19:45 CST - User asked why we used ~1 core. Stopped the waiting stage job, ARCHIVED every pre-stage run on faistos to
  .claude/archive/runs_before_stages/ (4.2 GB; kept each task's shared/ data and the cheetah stage-0 runs + matched), archived old logs,
  synced the cleaned code (md5 of repair.py and 07 match), restarted stages123 (10 at once, no wait for mild). mild_cheetah is in its
  fair test (old 11_matched_heldout.py, still on faistos).
- 2026-11-26 19:33 CST - tick: WTM Flip0 DONE (n=10000 1.04 vs WM 2.34, 07's own); LowFriction n=2500 1.06 (WM 1.33). Then the fair test. Disk 9.4 GB.
- 2026-11-26 19:13 CST - tick: mild_cheetah last 2: WTM Flip0 n=2500 1.16 (WM 2.34 at 10000), LowFriction n=500 1.14 (WM 1.33). No errors. Disk 9.4 GB.
- 2026-11-26 18:53 CST - tick: retries succeeded: WTM Swap03 relink-first and Weak3 DONE (07's own n=10000 0.75 / 0.62 vs WM 3.18 / 1.72). Left:
  WTM Flip0 (n=100 1.47) and LowFriction (n=100 1.14), then the fair test. Disk 9.5 GB.
- 2026-11-26 18:33 CST - tick: no new failures (the 2 OOM lines are the old try-1 ones). WM all 5 one-motor worlds DONE; WTM Swap03 and Disable0
  DONE (07's own n=10000: 0.75 / 0.59 vs WM 3.18 / 1.62). WTM Weak3 n=500 0.56, Flip0 n=50 1.39, LowFriction n=20 1.48, relink-first n=2500.
  obsidian: user asked its cores; no SSH entry, obsidian.ece.wisc.edu does not answer even with VPN; asked the user for the login. Disk 9.5 GB.
- 2026-11-26 18:13 CST - tick: retries running fine (no new OOM; GPUs freer: 15-41 GB used). WTM Swap03 DONE (n=10000 0.75 vs WM 3.18, 07's own);
  WM Flip0 done (2.34), WTM Flip0 at n=5 (1.64). Weak3 and relink-first retries at n=50-100. Disk 9.6 GB.
- 2026-11-26 17:53 CST - tick: mild_cheetah: WTM Swap03 relink-first and WTM Weak3 try 1 FAILED with CUDA out of memory (GPUs 0/2/3 at
  40-46 of 49 GB, other users); both on try 2 now. If try 2 fails, rerun by hand pinned to the freest GPU. WTM Swap03 settings-first n=2500
  0.75, Disable0 n=2500 0.59 (07's own). Disk 9.7 GB.
- 2026-11-26 17:13 CST - tick: mild_cheetah alive (49 min), no errors; stages123 waiting. WTM (07's own): Swap03 settings-first n=100 0.75
  (relink-first n=500 0.72), Disable0 n=50 0.52, Weak3 n=100 0.56; WM Disable0/Weak3/Swap03 done (1.62/1.72/3.18 at n=10000). Disk 9.8 GB.
  Agreed with user: after mild ends, move every pre-stage run on faistos to .claude/archive/runs_before_stages/ (keep each task's shared/
  data and VAE), then sync and start stages.
- 2026-11-26 16:53 CST - tick: mild_cheetah alive (28 min), no errors; stages123 waiting. 07's own 10-step, one-motor worlds: WTM Disable0 n=20
  0.52 vs WM n=10000 1.62; WTM Weak3 n=50 0.56 vs WM n=10000 1.72; WTM Swap03 relink-first n=50 0.78 vs WM 3.18. Disk 9.8 GB.
- 2026-11-26 16:45 CST - User-led clean-up (pushed): aux/ablations/variants removed; PPO removed; references -> .claude/references;
  trash -> .claude/archive/trash; scripts renumbered (08_fair_test.py, 09_figures.py); scripts/run.sh (named runs ->
  runs/<name>/<task>/) and scripts/run_tests.sh; config key skip_controller_if_model_unchanged; README rewritten.
  SYNC NOTE: when mild_cheetah ends, rsync algorithms scripts configs tests (NOT --delete: stages123.sh still calls the old
  scripts/11_matched_heldout.py on faistos, which must stay), then touch .claude/jobs/CODE_SYNCED_STAGES.
- 2026-11-26 16:55 CST - User agreed to a STAGED plan (.claude/EXPERIMENT_PLAN.md): dev task cheetah, test tasks the other 4; keep a stage
  only if mean fair 10-step error at n=20 and 500 drops >=10%. CODED (laptop, unsynced): stage 2 MDL (acceptance: mdl, keep the prefix
  argmin mdl_lambda^k x held-out error), stage 3 sample-and-vote (vote_samples, softmax over candidate errors, theory_signature vote),
  07 --repair-config and --skip-returns, stage configs configs/cheetah_run/stages/. Queued stages123 (waits for mild + sync marker).
- 2026-11-26 16:34 CST - tick: mild_cheetah alive (10 min), no errors. WM Swap03 done (07's own n=10000 3.18); WTM Swap03 relink-first at n=20
  already 0.78, settings-first n=20 3.04. Laptop repo cleaned (runs/ removed from git, data in trash/), aux code removed; user read the NEO
  paper (Learning to Theorize, ICML 2026); proposed: sample-and-vote repairs + MDL rule; waiting for the user's go. Disk 10 GB.
- 2026-11-26 16:55 CST - User: check more rules/codebooks, take ideas from the paper. FOUND: only 2 spare rule slots (FlipAll needs up to 6)
  and new_rule_stage added at most ONE rule per repair (paper says repeat) -> FlipAll fell back to fine-tune. CODED on the laptop, NOT
  synced (mild_cheetah is running and must keep one code version): spare slots added at repair time (spare_rules_at_repair: motors),
  repeated new rules, joint settings edit (settings_try_all_rows); DEVIATIONS W28-W30. Plan after mild_cheetah: sync, tests, rerun WTM
  in the 5 massive cheetah worlds as run world_theory_model_v3 (copy of the main memory/policy), 11 with --extra-runs. Also proposed:
  the paper's planner (393 vs 135), which uses the repaired model with no controller retraining.
- 2026-11-26 16:40 CST - User: wants graphs where WTM drops sharply and WM converges slowly, plus controller retraining after adaptation for
  both (paper Algorithm 2). Told them: the paper's wins were on ONE-MOTOR changes; all worlds will be reported. Released reserve_11.bin
  (disk 3.1 -> 11 GB). STARTED mild_cheetah (A). Planned B: dream controller retraining after each round, same budget both; C: a repair
  edit that refits all motors' settings together (for WeakAll).
- 2026-11-26 16:13 CST - tick: nothing running. Waiting for user's choice of the next step. Disk ~3.1 GB free.
- 2026-11-26 15:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 15:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 15:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 14:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 14:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 14:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 13:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 13:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 13:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 12:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 12:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 12:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 11:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 11:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 11:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 10:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 10:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 10:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 09:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 09:33 CST - tick: nothing running. Waiting for user's choice of the next step. Disk 4.1 GB free, falling (other users).
- 2026-11-26 09:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 08:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 08:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 08:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 07:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 07:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 07:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 06:53 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 06:33 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 06:13 CST - tick: nothing running. Waiting for user's choice of the next step.
- 2026-11-26 05:53 CST - tick: nothing running. WAITING FOR USER: next step (paper Algorithm 2 controller retraining / wider training worlds /
  other 4 tasks).
- 2026-11-26 05:33 CST - SWEEP2 ALL DONE; nothing of ours running. Fair test, best vs best (WTM theta8 vs WM mix10), WTM lower in: n=100 3/5,
  n=500 5/5, n=10000 3/5 (WeakAll and HeavyGravity to WM). Main WTM (theta2) vs WM mix10: 3/5, 4/5, 2/5. theta8 is not clearly better
  than theta2 for adaptation (better at 100 in DisableHalf/SwapSides, at 500 FlipAll; worse at 20 DisableHalf, 100 WeakAll). Before data
  (n=0) WTM still much worse in DisableHalf (7.2-7.5 vs 3.0) and WeakAll (6.8-7.0 vs 0.8). Normal scores: WM10 327, WTM 321, WTM8 285,
  WM 277. Results copied to the laptop. Next: user decision on the paper's Algorithm 2 (controller retrained in the repaired model).
- 2026-11-26 05:13 CST - tick: sweep2 adaptation ALL DONE (theta8 FlipAll n=10000 1.66, HeavyGravity 4.14, 07's own); 11 for all runs running
  (DisableHalf, WeakAll done). Disk 4.7 GB.
- 2026-11-26 04:53 CST - tick: sweep2 alive, no errors. theta8 relink-first done (0.60); FlipAll n=500 2.78, HeavyGravity n=2500 5.58. Then 11.
  Disk 4.7 GB.
- 2026-11-26 04:33 CST - tick: sweep2 alive, no errors. theta8 WTM FlipAll n=100 6.24, HeavyGravity n=100 8.58, relink-first n=50 already 0.60.
  Disk 4.7 GB.
- 2026-11-26 04:13 CST - tick: sweep2 alive, no errors. WM mix10 all 5 adapted (HeavyGravity n=10000 3.43). theta8 WTM SwapSides done (0.60);
  FlipAll n=50 6.46, HeavyGravity n=20, relink-first started. Remaining ~2.5 h, then 11 for all runs. Disk 4.7 GB.
- 2026-11-26 03:53 CST - tick: sweep2 alive, no errors. theta8 WTM DisableHalf and WeakAll done (07's own n=10000 0.30 / 0.28), SwapSides n=500
  0.60, FlipAll started; WM mix10 FlipAll done (2.58), HeavyGravity n=50. Disk 4.9 GB (slowly falling).
- 2026-11-26 03:33 CST - tick: sweep2 alive, no errors. theta8 WTM (07's own): DisableHalf n=2500 0.31, WeakAll n=500 0.52, SwapSides n=50 3.17.
  WM mix10 FlipAll and HeavyGravity queued. Disk 5.0 GB.
- 2026-11-26 03:13 CST - tick: sweep2 alive. WM mix10 scores (100 ep): normal 327 (main WM 277; WTM main 321, WTM theta8 285), DisableHalf 11,
  WeakAll 6, SwapSides 7, FlipAll 8, HeavyGravity 61. WM mix10 adapted in WeakAll, DisableHalf, SwapSides; theta8 WTM adaptation running.
  Disk 5.3 GB.
- 2026-11-26 02:53 CST - CHEETAH_V2 ALL DONE (08:40 UTC). Fair test, 10-step error (accuracy), WM vs WTM at n=0/20/100/500/10000:
  DisableHalf WM 2.91/2.69/2.91/2.51/1.02, WTM 7.54/2.12/1.81/1.32/0.88; WeakAll WM 0.81/0.81/0.58/0.54/0.17, WTM 7.04/2.10/0.76/0.49/0.32;
  SwapSides WM 14.23/29.21/14.23/7.54/3.81, WTM 14.98/13.18/3.35/2.54/2.41 (relink-first 9.87 at 20, 2.52 at 100); FlipAll WM
  29.27/45.72/25.54/10.29/4.36, WTM 29.12/22.74/12.83/8.40/4.33; HeavyGravity WM 17.70/12.68/10.91/6.27/2.64, WTM 18.11/20.17/9.57/7.29/3.00.
  WTM lower than WM: n=100 4/5, n=500 4/5, n=10000 3/5; n=0 0/5 (much worse in DisableHalf and WeakAll). Results copied to laptop.
  WM mix10 controller done; its adaptation running (sweep2).
- 2026-11-26 02:33 CST - tick: cheetah_v2 adaptation ALL DONE (aux relink-first try 2 ok); 11 running, DisableHalf done. FAIR TEST DisableHalf,
  10-step err (acc) at n=0/20/100/500/2500/10000: WM 2.91/2.69/2.91/2.51/1.54/1.02 (acc .27->.46); WTM 7.54/2.12/1.81/1.32/0.99/0.88
  (acc .17->.52); aux 4.28/3.75/2.04/1.57/1.21/1.00. OLD WTM was 10.33/22.78/3.99/2.81/2.38/2.01. WTM beats WM from n=20 on, sharp drop
  7.5 -> 2.1 at 20 transitions; still worse at n=0. WM mix10 controller EVAL 75 = 298. Disk 5.4 GB.
- 2026-11-26 02:13 CST - tick: both alive, no new errors. aux relink-first try 2 at n=500 (4.64). WM mix10 controller EVAL 50 = 287
  (main WM cheetah: normal score 277 over 100 episodes). Disk 5.4 GB.
- 2026-11-26 01:53 CST - tick: both alive. cheetah_v2: aux FlipAll and HeavyGravity DONE (n=10000 3.23 / 6.22); only aux relink-first left
  (try 2, n=100), then 11. sweep2: WM mix10 controller EVAL 25 = 258 (main WM 269 at 25), gen 38. Disk 5.4 GB.
- 2026-11-26 01:33 CST - tick: WTM theta8 controller DONE (EVAL 75/100 = 296/291), 100 episodes: normal 285 (main WTM 321, WM 277),
  DisableHalf 10, WeakAll 4, SwapSides 14, FlipAll 29, HeavyGravity 165. Better prediction did NOT give a better score. WM mix10 controller
  running. cheetah_v2 aux relink-first try 1 FAILED (framebuffer again, same full GPU), try 2 at n=50; rerun by hand if it fails.
  aux FlipAll n=2500 3.41, HeavyGravity n=500 6.62. Disk 5.4 GB.
- 2026-11-26 01:13 CST - tick: both alive, no errors. WTM theta8 controller EVAL 75 = 296 (main WTM 301 at 75). cheetah_v2 aux FlipAll n=500 4.62,
  HeavyGravity n=50 10.3, relink n=500 4.64. Disk 5.5 GB.
- 2026-11-26 00:53 CST - tick: both alive, no errors. cheetah_v2 aux SwapSides done (n=10000 2.33); aux FlipAll n=50, HeavyGravity n=20 8.47,
  relink n=100. sweep2 WTM theta8 controller EVAL 25/50 = 240/278 (main WTM had 249/280), gen 71. Disk 5.5 GB.
- 2026-11-26 00:33 CST - tick: HeavyGravity rerun FINISHED (07's own 10-step n=10000 6.34; WM 4.17): removed from RUNNING JOBS; sweep2's 11
  covers it. cheetah_v2: aux WeakAll and DisableHalf done (n=10000 0.26 / 0.50); aux FlipAll n=50, SwapSides n=2500, relink n=50; aux
  HeavyGravity still to run. sweep2: WTM theta8 controller gen 46/100, pop mean 214. Disk 5.5 GB.
- 2026-11-25 23:56 CST - SWEEP1 DONE (normal-world held-out, 1/10/30-step error): WM mix5 0.683/0.845/1.037, mix3 0.718/0.882/1.053,
  mix10 0.634/0.788/0.977; WTM theta2 0.391/0.604/0.799, theta4 0.408/0.632/0.860, theta8 0.397/0.544/0.762. Winners: WM mix10, WTM theta8
  (one training run each; theta4 < theta2 shows the noise). 11 got --extra-runs (default unchanged). STARTED sweep2 (PID 1552653).
  cheetah_v2: aux WeakAll n=2500 0.26, aux SwapSides n=500 4.64; HeavyGravity rerun n=500 8.33. Disk 5.7 GB.
- 2026-11-25 23:33 CST - tick: all 3 alive, no errors. aux WeakAll n=500 0.45, aux SwapSides n=50 5.79, HeavyGravity rerun n=100 8.03.
  sweep1 WTM memories finishing (expected ~midnight CST), then the error table. Disk 5.7 GB.
- 2026-11-25 23:13 CST - tick: all 3 alive, no new errors. WTM FlipAll DONE: n=10000 2.21 (WM 2.77, 07's own). aux DisableHalf n=500 0.66,
  WeakAll n=50 0.39, SwapSides n=20. HeavyGravity rerun n=50 11.5. sweep1 WTM memories 3600/4000. Disk 5.7 GB.
- 2026-11-25 22:53 CST - tick: all 3 alive. HeavyGravity rerun working (n=20, no framebuffer errors). aux DisableHalf n=50, aux WeakAll n=20;
  WTM FlipAll in its n=10000 round. sweep1 WTM memories near 3300/4000. Disk 5.8 GB.
- 2026-11-25 22:35 CST - tick: cheetah_v2 WTM HeavyGravity FAILED both tries (framebuffer, physical GPU 2 at 48/49 GB); the aux DisableHalf
  retry works (n=50). Started the WTM HeavyGravity rerun by hand without EGL device 1 (PID 1451269); failed log kept as
  07_world_theory_model_HeavyGravity_failed_try2.log. WTM FlipAll n=2500 2.53. sweep1 3000-3100/4000. Disk 5.8 GB.
- 2026-11-25 22:14 CST - tick: cheetah_v2 aux DisableHalf try 1 FAILED at 04:02 UTC: mujoco "Offscreen framebuffer is not complete" in an
  evaluation worker (GPU memory nearly full: physical GPU 2 48.2/49.1 GB, others 31-41 GB, mostly other users). Try 2 is running (n=5).
  If it fails again the chain skips it: rerun by hand with RENDER_DEVICES set to the EGL ids of the GPUs with room (EGL 0=GPU3, 1=GPU2,
  2=GPU1, 3=GPU0). WTM HeavyGravity n=100 8.03, FlipAll n=500 3.90, relink-first done (n=10000 0.70). sweep1 2700-2800/4000. Disk 5.8 GB.
- 2026-11-25 21:53 CST - tick: both alive, no errors. cheetah_v2 WTM HeavyGravity n=50 11.5, relink-first n=2500 0.69, FlipAll n=100 4.91.
  sweep1 WTM theta4 2500/4000 (held-out 0.477), theta8 2400/4000. Disk 6.0 GB.
- 2026-11-25 21:33 CST - tick: both alive, no errors. cheetah_v2 WTM SwapSides DONE: n=10000 0.70 (WM 2.04, 07's own). FlipAll n=100 4.91,
  HeavyGravity n=20 14.0 (from 16.9), relink-first n=500 0.69. sweep1 WTM memories 2100-2200/4000. Disk 6.0 GB.
- 2026-11-25 21:13 CST - tick: both alive, no errors. Read the paper notes: biggest gap = paper Algorithm 2 (retrain the policy in the repaired
  model) is off (W22); added the paper's accuracy to 11 (synced, W27); DEVIATIONS W23-W27 written. cheetah_v2 WTM: SwapSides relink-first n=50
  0.69, FlipAll n=50 5.25 (from 11.2). sweep1 WTM memories 1800/4000. Disk 6.0 GB.
- 2026-11-25 20:53 CST - tick: both alive, no errors. cheetah_v2: WTM WeakAll and DisableHalf DONE (07's own 10-step at n=10000: 0.16 / 0.28;
  WM 0.13 / 0.48); WTM SwapSides n=2500, relink-first n=20 (4.48), FlipAll n=20 (8.52 from 11.2), HeavyGravity next, then aux x6.
  Each WTM world takes ~2.2 h, 3 at a time -> cheetah_v2 ends about 3-4 AM CST (later than said). sweep1 WTM memories at 1500/4000.
- 2026-11-25 20:33 CST - tick: both alive, no errors. sweep1 WTM theta4 1200/4000, theta8 1100/4000. cheetah_v2 WTM first 3 worlds at
  n=2500-10000 (no new rounds in 20 min; rounds are slow, not stalled: logs updated in the last 40 min). Disk 6.3 GB.
- 2026-11-25 20:13 CST - tick: both alive, no errors. sweep1 WTM theta4/theta8 at 800/4000 (~3.4 h total, done ~22:55 CST).
  cheetah_v2 WTM (07's own 10-step): DisableHalf n=2500 0.30, WeakAll 0.47, SwapSides n=500 0.70. Disk 6.3 GB.
- 2026-11-25 19:53 CST - tick: both alive, no errors/NaN. sweep1: WM mix3 and mix10 DONE (WM trains in minutes); WTM theta4 at 500/4000,
  theta8 at 400/4000 (~2.5 h more). cheetah_v2: WTM DisableHalf n=500 0.64 (07's own). Disk 6.3 GB.
- 2026-11-25 19:33 CST - tick: both jobs alive, no errors. sweep1: all 4 memories training (WTM theta4 at 100/4000, 4 min per 100 steps ->
  ~2.7 h; WM mix3 600/4000, mix10 100/4000). cheetah_v2 WTM at n=100: DisableHalf 1.29, WeakAll 0.50, SwapSides 1.12. Disk 6.4 GB.
- 2026-11-25 19:28 CST - user said "start" on: bigger settings + choose hand-set numbers by test. STARTED sweep1 (PID 1279047): new cheetah
  memories WTM theta_size 4 and 8 (main 2), WM num_mixture 3 and 10 (main 5), same number of trials each; choice ONLY by normal-world
  held-out error. Plan after: winner -> controller -> adaptation; repair thresholds tuned on the MILD worlds (Weak3, Disable0, Swap03,
  Flip0, LowFriction), massive worlds stay the untouched test. Found: training worlds never vary gravity and every massive change is outside
  the training ranges (strength 0.3-1.3, damping 0.5-2, friction 0.5-1.5) -> option 3 (wider training worlds) if gravity stays the gap.
- 2026-11-25 19:13 CST - tick: cheetah_v2 alive (50 min), no errors. WTM at n=50 (07's own 10-step): DisableHalf 1.14, WeakAll 0.69,
  SwapSides 1.12 (WM at n=50: 0.92 / -- / 5.46). WTM rounds n=100+ are slow (~15 min each). Disk 6.5 GB.
- 2026-11-25 18:53 CST - tick: cheetah_v2 alive, no errors. WM all 5 worlds adapted. NEW REPAIR WORKS ON SMALL n (07's own 10-step, new vs old
  fix B): DisableHalf n=5 1.41 vs 9.93, n=20 1.52 vs 21.9, n=50 1.14 vs 8.17 (correct edits: settings of motors 0,1,2); WeakAll n=20 0.82 vs
  18.4; SwapSides n=5 6.73 vs 14.5, n=20 5.86 vs 24.9. No more jump up at 5-20. WM at the same n on DisableHalf: 1.09 / 0.89 (still
  lower there). Disk 6.5 GB. Next: wait for the matched test.
- 2026-11-25 18:33 CST - tick: cheetah_v2 alive (10 min), no errors. WM done in DisableHalf/SwapSides/WeakAll (07's own 10-step at n=10000:
  0.48 / 2.04 / 0.13, all with continue_previous); WM FlipAll n=100, HeavyGravity n=50; WTM DisableHalf n=1. Disk 6.8 GB.
  Laptop (not synced): README rewritten, requirements adds mujoco, 16 config comments fixed, 3 test headers fixed.
- 2026-11-25 18:33 CST - User asked: deleted ~/llm-training, ~/neo_hrl, ~/.cache on faistos (checked first: not git, no processes; user
  confirmed after being told neo_hrl results would be lost). Home 166 -> 89 GB. User then chose to hold the freed space: ~/disk_reserve has
  11 x 7 GB placeholder files (fallocate). Disk 6.8 GB free. RULE: if free < 3 GB, rm one reserve file and log it. Python env still works.
  cheetah_v2: tests 35 passed; WM DisableHalf and SwapSides adapted (n=10000 10-step 0.48 / 2.04 on 07's own set).
- 2026-11-25 18:24 CST - VPN back. Code synced (md5 of repair.py, adapt.py, 07, cheetah WTM config match the laptop). STARTED cheetah_v2
  (PID 1195907, pinned 0-99): old cheetah phase2/matched and the change-mode WTMs archived, direct runs renamed (memory configs say
  prediction: direct). Tests running first. Disk 6.7 GB free (LOW; 07 writes ~1 GB). Next: read the pytest result.
- 2026-11-25 17:53 CST - tick: faistos unreachable (no VPN). cheetah_v2 not started. Waiting for the VPN.
- 2026-11-25 17:33 CST - tick: faistos unreachable (no VPN). cheetah_v2 not started. Waiting for the VPN.
- 2026-11-25 17:13 CST - tick: faistos unreachable (no VPN). Nothing of ours running. cheetah_v2 ready but NOT started; code changes not
  synced. Next: on reconnect rsync code (algorithms, scripts, configs, tests, envs, .claude/jobs), start cheetah_v2 pinned to cores 0-99.
- 2026-11-25 17:10 CST - USER GOALS (memory wtm-rerun-goals): WTM must hold its own on returns, beat WM at prediction (normal and broken)
  and after adaptation, error must drop sharply, controller must use the model; repo concise and correct. User chose fix B as main WTM,
  cheetah first. Three read-only reviews done (WTM code, fairness, repo). FIXED on the laptop (not yet synced): repair held-out check
  rebuilds the memory with the candidate model and needs a 2% drop, reference updated after every kept edit, fine-tune passes the outer
  check, E0 floor (min_excess_fraction 0.1); WM adapt: same lr list as WTM [1e-5,1e-4,3e-4,1e-3], chosen by mean error in change_scale
  units, 5% margin, keeps the checked 80% model, trains on latent means; both may continue from the previous round (keep the better on
  held-out); shared random warm-up; reseed before held-out batch; direct-mode dream bug; 05 default cmaes; cheetah WTM configs
  prediction: direct. Job .claude/jobs/cheetah_v2.sh written (archives old cheetah results, renames *_direct runs to the main names,
  runs tests, 07 for 3 algos x 5 worlds, 11). NOT STARTED: faistos unreachable (VPN). Repo cleanup waits until no job runs.
- 2026-11-25 16:33 CST - tick: faistos reachable again (VPN on). 0 of our jobs running. Disk 8.1 GB free (was 8.5; not ours, nothing of ours ran).
  Waiting for user: WM fairness rerun (finger, reacher); walker WTM second seed + fix A; push to GitHub.
- 2026-11-25 16:13 CST - tick: faistos unreachable (no VPN). Nothing running at last check (15:14). Nothing changed. Waiting for user.
- 2026-11-25 15:53 CST - tick: faistos unreachable again (SSH timeout, route via en0 172.16.0.1, no VPN tunnel). No jobs were running when last
  checked at 15:14, and all results are on the laptop. Nothing was changed or started.
  WAITING FOR USER: WM fairness rerun (finger, reacher); walker WTM second seed + fix A; push to GitHub. Needs the VPN for any run.
- 2026-11-25 15:33 CST - tick: nothing running. All of faistos runs/ copied to the laptop (12,409 files, 9.9 GB, names+sizes match; 3,127 result and
  model files match by md5); .claude/archive completed (1,255 files, 280 MB). Nothing pushed. Built reports/multi_task_report.html (template
  reports/multi_task_template.html, data and film strips from .claude/jobs/report_assets.py on faistos, assembled by build_report.py).
  Reacher normal scores have a spread of ~300, so the three models cannot be told apart there.
  WAITING FOR USER: WM fine-tune fairness rerun (finger, reacher); walker WTM second seed + fix A; push to GitHub; disk 8.5 GB.
- 2026-11-25 15:14 CST - tick: faistos back (VPN reconnected 15:09; the outage was the VPN). No reboot (up 4 d 21 h). ALL FOUR CHAINS DONE (controller2
  08:08, adapt2 10:03, retrain_test 03:04, variants2 07:07 UTC 11-25), no tracebacks. Nothing is running now. Disk 8.5 GB free. csv/txt/log/
  png/yaml/json results rsynced to laptop runs/ (no checkpoints, not pushed). The pytest rerun after this was stopped by the user; result unknown.
  NORMAL: reacher WM 178 / WTM 165 / aux 197; finger 278/318/289; cheetah aux+A 309, aux+B 302. MATCHED 10-step error, 25 massive worlds, WTM lower
  than WM in 5/15/18/19 at n=0/100/500/10000; below the nothing-changes baseline WTM 2/10/14/20, WM 10/8/10/9. Per task at n=100: cheetah 2/5,
  walker 0/5, hopper 3/5, finger 5/5, reacher 5/5. Retraining (10 gens) does nothing on walker/hopper/finger; cheetah improves.
  OPEN FAIRNESS ISSUE: WM adaptation picks the learning rate (1e-5,1e-4,1e-3) by held-out MDN NLL, but the score is the mixture-MEAN error; on
  finger/reacher that error gets worse (reacher DisableHalf matched 20.7 -> 122.6 at n=10000, lr 1e-4). WM starts above the
  baseline there (20.7 vs 7.5). Do not claim those wins before checking. Walker seed/fix-A offer unanswered. Next: final report.
- 2026-11-25 14:53 CST - tick: faistos and obsidian STILL unreachable from UWNet (gateway 10.140.0.1, no VPN route). Job state unknown since
  20:13 CST 11-24. Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 14:34 CST - tick: laptop is now on UWNet (uwnet.wisc.edu, gateway 10.140.0.1), no VPN address. faistos and obsidian port 22 STILL do
  not answer; best-tux, www.ece.wisc.edu and github do. So being off campus is not enough to explain it: either ECE research hosts also need
  the VPN from UWNet, or ECE/both servers are down. Job state unknown since 20:13 CST 11-24. Nothing was changed or restarted.
  Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 14:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 13:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 13:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 13:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 12:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 12:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  User asked for status at 12:20 and was told to reconnect GlobalProtect. Nothing was changed or restarted.
  Next: retry; on reconnect check uptime and disk first, then the four chains.
- 2026-11-25 12:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 11:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 11:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 11:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 10:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 10:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 10:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 09:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 09:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 09:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 08:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 08:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 08:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 07:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 07:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 07:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 06:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 06:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 06:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 05:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 05:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 05:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 04:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 04:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 04:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 03:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 03:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 03:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 02:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 02:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 02:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 01:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 01:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 01:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 00:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 00:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-25 00:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13 CST 11-24.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 23:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 23:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 22:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 22:33 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 22:13 CST - tick: faistos STILL unreachable (SSH timeout; route via en0, no VPN tunnel). Job state unknown since 20:13.
  Nothing was changed or restarted. Next: retry; on reconnect check uptime, then the four chains.
- 2026-11-24 21:53 CST - tick: faistos STILL unreachable (SSH timeout; route via en0 / 192.168.0.1, no VPN tunnel). Job state unknown since 20:13.
  Likely GlobalProtect is disconnected; user asked to reconnect. Nothing was changed or restarted.
  Next: retry; on reconnect check uptime first (reboot?), then the four chains, then log results.
- 2026-11-24 21:36 CST - tick: CANNOT REACH faistos (port 22 times out, ping 100% loss) since some time after 20:13 CST. Laptop internet works,
  www.wisc.edu and www.ece.wisc.edu and best-tux answer, obsidian.ece.wisc.edu does not either, laptop gateway is 192.168.0.1. Two ECE
  servers at once suggests this laptop is off the campus network/VPN, or an ECE network outage; NOT shown to be a faistos crash. Not the
  Saturday reboot. Job state UNKNOWN; jobs are nohup and should continue if the server is up. Next: retry every tick, then read all logs.
- 2026-11-24 20:13 CST - tick: 4 chains alive, no errors/NaN/stalls/FAILED. walker_relink DONE (WTM and aux, outputs in phase2/SwapHipKnee_relink_first).
  Relink-first gives the WTM the SAME 10-step numbers as settings-first (4.14 n=500, 5.34 n=2500, 4.10 n=10000); aux stays at its n=0 5.13 at
  n=2500/10000. Walker WTM FlipAll at n=10000 10-step 3.09 vs 2.84 (n=0), HeavyGravity 0.51 at n=500 but 0.89 at n=2500 (n=0 0.91); aux
  DisableHalf done 1.18 -> 0.96. WM retrain DisableHalf original 7 -> 58 over 20 gens, r500 gen 16. Reacher WM gen 79 mean 167; cheetah aux
  variants gen 30-33. CPU 81, disk 13 GB. Removed the relink job from RUNNING JOBS. Walker seed/fix-A offer unanswered.
- 2026-11-24 19:34 CST - tick: 4 chains + walker_relink alive, no errors/NaN/stalls/FAILED. EXPLAINED: each 07 round restarts from the
  unchanged model and repair() may accept no edit (edits [], two acceptance conditions, held-out check); walker WTM SwapHipKnee and FlipAll at n=2500 accepted none, so
  the error equals n=0 (not a bug); at n=10000 SwapHipKnee found the correct re-link (dim0<->1, dim3<->4). Cheetah edits are always found
  at 2500/10000. Walker re-link-first at n=100 (WTM) and n=500 (aux, at n=0 error). Reacher WM gen 43 mean 188; cheetah aux variants
  gen 14-16, mean 147-152; WM retrain DisableHalf original gen 18 mean 41. CPU 56, disk 14 GB. Seed/fix-A walker offer unanswered.
- 2026-11-24 19:13 CST - tick: 4 chains + walker_relink alive, no errors/NaN/stalls/FAILED. CHEETAH VARIANTS zero-shot massive worlds done
  (DisableHalf/WeakAll/SwapSides/FlipAll/HeavyGravity): WTM+A 21/8/7/13/171, WTM+B 36/4/11/14/190, plain WTM 35/5/33/15/35, aux
  13/4/7/8/139, WM 6/9/4/7/201, WM+A 19/6/4/7/181. A and B raise HeavyGravity (35 -> 171/190) but lower SwapSides (33 -> 7/11); one run.
  Walker WTM FlipAll 10-step 2.84 (n=0..100) -> 2.54 (n=500); HeavyGravity n=50 worse than n=0 (0.91 -> 2.02), WTM aux DisableHalf n=50
  0.98 (n=0 1.18). Aux variants of cheetah gen 6-7; reacher WM gen 25 mean 167; WM retrain DisableHalf original gen 9 mean 21.
  CPU 61, disk 14 GB. Seed/fix-A walker offer unanswered.
- 2026-11-24 18:57 CST - tick: 4 chains alive, no errors/NaN/stalls/FAILED. FINGER AUX 289 (WM 278, WTM 318). CHEETAH normal: WTM+A 374.0
  (plain WTM 374.4: different files, coincidence), WTM+B 321: A changes nothing, B is lower on return; both one run. Massive
  DisableHalf/WeakAll/SwapSides: WTM+A 21/8/7, WTM+B 36/4/11, plain 35/5/33. Retrain DisableHalf WTM r2500 ended 75 (started 20;
  original 38->71, r500 39->74): all end the same, the adapted memory starts lower and catches up. WM DisableHalf retraining started.
  Walker WTM DisableHalf/SwapHipKnee/WeakAll adapted; SwapHipKnee 10-step at n=10000 4.10 (n=0 5.34).
  STARTED walker_relink.sh (SwapHipKnee --relink-first, WTM and aux, log runs/logs/walker_relink.log, ends "ALL DONE (walker_relink)");
  must finish before adapt2 reaches walker's matched retest. CPU 64 before this start, disk 14 GB. Seed/fix-A offer unanswered.
- 2026-11-24 18:34 CST - tick: 4 chains alive, no errors/NaN/stalls/FAILED. Walker WTM DisableHalf adaptation DONE (identical errors at
  n=2500 and n=10000). Walker WTM SwapHipKnee got worse 4.14 -> 5.34 (n=500 -> 2500, biased held-out); FlipAll at n=20.
  CORRECTION to 17:54: baselines are the n=0 rows, 10-step DisableHalf 1.32, WeakAll 0.93, SwapHipKnee 5.34. Versus n=0: DisableHalf 1.32
  -> 0.76, WeakAll 0.93 -> 0.21 (n=500), SwapHipKnee 5.34 -> 4.14 (n=500) and back to exactly n=0 at n=2500 (no edit accepted, see 19:34).
  Retrain DisableHalf WTM r2500 is much lower than original/r500 at gen 1 (pop mean 18 vs 35/38). Finger aux gen 92 mean 229; WTM+A gen 93
  mean 330; WTM+B gen 94 mean 295. CPU 85, disk 14 GB. Walker seed/fix-A offer unanswered.
- 2026-11-24 18:14 CST - tick: 4 chains alive, no errors/NaN/stalls/FAILED. Retrain DisableHalf WTM r500 done: EVAL 39 -> 74 over 20 gens
  (original 38 -> 71), a 3-point difference in one run = no real effect; r2500 at gen 1. Walker WTM (biased held-out), 10-step: WeakAll
  0.98 (n=100) -> 0.21 (n=500); DisableHalf 0.75 -> 0.76 (n=500 -> 2500, flat); SwapHipKnee 4.14 (n=500).
  Finger aux gen 74 mean 185; WTM+A gen 84 mean 313; WTM+B gen 84 mean 268. CPU 92, disk 14 GB. Walker seed/fix-A offer unanswered.
- 2026-11-24 17:54 CST - tick: 4 chains alive, no errors/NaN/stalls/FAILED. Walker WTM (07's own held-out, biased): DisableHalf 10-step
  error 1.54 (n=5) -> 0.75 (n=500), WeakAll 1.68 (n=5) -> 0.98 (n=100); returns flat. Finger aux gen 55 mean 165; WTM+A gen 75 mean 305,
  WTM+B gen 76 mean 260; retrain DisableHalf r500 gen 12 mean 55 (original was 54 at gen 12). CPU 94, disk 14 GB.
  User asked why WTM is down on walker: told them not proven (one seed; WTM CMA-ES stalls from gen 50; velocity probe equal; aux changes
  two things). OFFERED, waiting for user's answer: walker WTM second seed + walker WTM with fix A after reacher controllers.
- 2026-11-24 17:38 CST - tick: 4 chains alive, no errors/NaN/stalls. Tests: 35 passed (512 s, runs/logs/pytest_tick.log), so the 17:22
  timeout was only the time limit. Retrain DisableHalf WTM original done: 38 -> 71 over 20 gens; r500 at gen 3 mean 39. WTM+A gen 67 mean
  305, WTM+B gen 67 mean 253, finger aux gen 37 mean 121. Walker WTM: DisableHalf n=100, SwapHipKnee n=50, WeakAll n=50.
  ETA CORRECTED: cheetah adaptation took 5 h 20 min, walker WTM is slower at the same rounds, so adapt2 ends about Wed 2-5 PM CST (not
  6 AM-noon). CPU 94 (limit 100), disk 14 GB. Next: SwapHipKnee --relink-first by hand when walker finishes.
- 2026-11-24 17:22 CST - tick: 4 chains alive, no errors/NaN/stalls in recent logs. Walker WM massive adaptation finished (5/5 worlds,
  outputs present); walker WTM running (DisableHalf n=50, WeakAll n=5, SwapHipKnee n=5). 07's OWN held-out (biased, not for claims):
  WM never below its n=0 1-step error in any walker world; at n=10000 it rises in 4/5 (DisableHalf 0.50 -> 2.68); returns flat.
  Wait for the matched retest (11). WTM+A gen 58 mean 279, WTM+B gen 58 mean 240, finger aux gen 18 mean 56, retrain DisableHalf
  WTM original gen 14 mean 54. Pytest hit the 500 s limit at 22 dots (machine load 219): NOT a pass; rerun in background,
  runs/logs/pytest_tick.log (PID 2371786). CPU 63, disk 14 GB. Next: read pytest_tick.log.
- 2026-11-24 16:55 CST - tick: no errors. FINGER WTM 318 vs WM 278 (normal, 100 ep); massive worlds 0-6 for both. Finger aux
  controller started. Walker massive: WM DisableHalf/WeakAll/SwapHipKnee adapted. Retrain WM SwapSides original/r500/r2500 at
  gen 20 = 18/7.5/6.5 (repaired memory worse for WM); WTM DisableHalf original gen 6 mean 41. WTM+A gen 49 mean 249,
  WTM+B gen 48 mean 222. CPU 56, disk 14 GB.
- 2026-11-24 16:38 CST - tick: no errors. CHEETAH MASSIVE MATCHED RETEST DONE (runs/cheetah_run/matched/*.csv). 10-step, n = 0
  / 100 / 500 / 10000: SwapSides WM 14.2/27.9/15.9/7.5, WTM relink-first 19.4/5.9/5.9/5.9, aux 18.2/16.5/13.7/8.3;
  DisableHalf WM 2.9/3.8/3.1/3.0, WTM 10.3/4.0/2.8/2.0, aux 7.7/7.3/3.2/1.8; WeakAll WM 0.8/1.7/1.2/1.7, WTM
  9.0/3.1/2.0/1.8 (baseline 1.4), aux 5.2/3.6/0.8/0.9; FlipAll WM 29/46/36/9.4, WTM 40/23/17/10.3, aux 39/24/20/10.6;
  HeavyGravity WM 17.7/8.7/7.3/4.5, WTM 19.0/17.2/12.5/7.4, aux 19.5/23.3/10.7/5.5. Walker massive adaptation running (WM
  at n=2500). Finger WTM gen 94, EVAL 75 = 300. WTM+A gen 41 mean 249, WTM+B gen 41 mean 215. CPU 87, disk 14 GB.
- 2026-11-24 16:14 CST - tick: no errors. Cheetah massive adaptation ALL DONE (WM, WTM, aux); matched retest next. Retrain
  SwapSides WM r500 EVAL 20 = 7.5 (original 18): repaired memory did not help WM either. WTM+A EVAL 25 = 257, WTM+B 249
  (original WTM 197 at 25, aux 254). Finger WTM EVAL 25/50 = 218/279 (WM 122/...). CPU 96, disk 14 GB.
- 2026-11-24 15:55 CST - tick: no errors. WM+A evaluated in all massive worlds (318; DisableHalf 19, WeakAll 6, SwapSides 4,
  FlipAll 7, HeavyGravity 181). WTM+A gen 22 mean 171, WTM+B gen 22 mean 152. Finger WTM gen 52 mean 250. Aux FlipAll
  n=2500 10-step 8.6, HeavyGravity evaluating. Retrain WM SwapSides r500 gen 16 mean 6. CPU 96, disk 14 GB.
- 2026-11-24 15:35 CST - tick: no errors. CHEETAH WM + FIX A: 318 +- ? (WM 277, WTM 374). Variants WTM+A gen 13 mean 147,
  WTM+B gen 13 mean 129 (~3 min/gen). Retrain SwapSides WM original done: EVAL 20 = 18 (WTM original 58); WM r500 gen 6 mean 5.
  Finger WTM gen 32 mean 195. Aux FlipAll/HeavyGravity n=500 (11.7 / 8.2). CPU 85, disk 14 GB.
- 2026-11-24 15:15 CST - tick: no errors. FINGER WM 278 (massive 0-2). Controllers: WM rollout gen 95 mean 289; WTM direct
  gen 5; WTM rollout gen 5 (~140 s/gen, ~4 h each); finger WTM gen 16 mean 134. Retrain test now on WM SwapSides original
  (gen 17, mean 13). Cheetah aux adaptation FlipAll/HeavyGravity at n=100. CPU 58, disk 14 GB.
- 2026-11-24 14:58 CST - tick: FIX A AND B BOTH WORK (cheetah, normal world, fair error 1 / 10 / 30 steps): WM
  0.683/0.845/1.037, WM+A 0.533/0.786/0.994, WTM 0.344/1.361/2.238, WTM+B direct 0.391/0.604/0.799, aux
  0.320/1.086/2.029, aux+A 0.326/0.683/0.882, aux+B 0.390/0.618/0.930 (WTM+A finishing). So the 10-step weakness WAS the
  accumulating change: B fixes it without any rollout loss, and then the WTM beats WM at 1, 10 AND 30 steps. B changes the
  paper's Eq. 10. Retrain r2500 done: EVAL 20 = 46 vs original 58 (r500 51): the repaired memory did not help retraining.
  Finger WM 278 (normal), massive worlds 0-1. variants_controllers.sh stopped; variants2.sh (2 controllers at once, 18
  workers, pinned) does controllers, evaluations and the massive adaptation of the direct WTM. CPU pinned to 0-99.
- 2026-11-24 14:34 CST - tick: no errors. REACHER REDO DONE (memories trained). Retrain r2500 EVAL 2-16 =
  13/14/17/19/19/25/28/35 (original 36/33/39/42/42/43/48/52): not ahead. Cheetah aux adaptation: DisableHalf, WeakAll,
  SwapSides done; FlipAll, HeavyGravity, relink-first running. Finger WM gen 81, mean 204. WM rollout controller gen 75,
  mean 262. Variants: aux rollout 3900, rollout 3500, direct 3700, aux direct 3600. CPU 96, disk 15 GB.
- 2026-11-24 14:16 CST - tick: no errors. CPU touched 104 twice, so ALL our processes were pinned to cores 0-99 with taskset
  (children inherit; new chains started by hand must be pinned too: taskset -c 0-99). Retrain r500 done: EVAL 20 = 51 vs
  original 58; r2500 (correct links) gen 6 = 17. Finger WM gen 58, mean 135. Reacher WTM memory finishing. Variants 3100-3600.
- 2026-11-24 13:54 CST - tick: no errors. Cheetah WTM massive adaptation COMPLETE; aux at n=20-100. Retrain r500 EVAL 2-18 =
  18/20/24/26/32/35/38/44/49 vs original .../58 at 20: catching up but not ahead. Finger WM controller gen 38, EVAL 25 =
  122. WM rollout controller gen 58, mean 247. Variants 2800-3200 of 4000; reacher WTMs 3500+. CPU 101, disk 15 GB.
- 2026-11-24 13:34 CST - tick: no errors. All hopper done. Finger WM controller gen 18, mean 53. Cheetah WTM massive
  adaptation done except FlipAll (n=2500: 6.7); aux started (n=20). Retrain SwapSides WTM r500 (partly correct links):
  EVAL 2-10 = 18/20/24/26/32 vs original 36/33/39/42/42: the repaired memory is NOT ahead so far. WM rollout controller
  gen 50, mean 220. Variants 2400-2800 of 4000. CPU 94, disk 15 GB.
- 2026-11-24 13:14 CST - tick: no errors. HOPPER AUX 122 (WM 157, WTM 391). Retrain test SwapSides WTM ORIGINAL memory done:
  EVAL 2-20 = 36/33/39/42/42/43/48/52/51/58; r500 (round 500 memory has only a partly correct swap [3,6,5,0,4,2]) gen 2 = 18.
  Cheetah WTM FlipAll n=500 (10-step 9.6), HeavyGravity n=2500 (7.9). WM rollout controller gen 42, mean 204. Variants
  2100-2400 of 4000. Reacher WTMs 2800/2700. CPU 55, disk 15 GB. Finger controllers start next.
- 2026-11-24 12:54 CST - tick: no errors. Cheetah WTM SwapSides re-link-first: n=100 10-step 1.43 (start 8.61, official
  test). Retrain test SwapSides, WTM, ORIGINAL memory: EVAL 2-12 = 36/33/39/42/42/43. Hopper aux gen 81, mean 83. WM
  rollout controller gen 33. Variants 1700-2000 of 4000. Reacher WTMs 2400/2300. CPU 43, disk 15 GB.
- 2026-11-24 12:34 CST - tick: no errors. Cheetah WTM: DisableHalf, WeakAll, SwapSides done; FlipAll, HeavyGravity, relink
  running. Retrain test (SwapSides, WTM, original memory) gen 5, EVAL 4 = 33. Hopper aux gen 58, mean 49. WM rollout
  controller gen 25, mean 171. Variants (of 4000): 1300-1600. Reacher WTMs 2000/1900. CPU 92, disk 15 GB.
- 2026-11-24 12:20 CST - user: retrain the controller and see. Added --memory-file/--tag to 05. retrain_test.sh (log
  retrain_test.log): cheetah SwapSides + DisableHalf, WTM and WM, memories original / r500 / r2500, 20 generations, 16
  workers, EVAL every 2 gens. Compares retraining on an unrepaired vs a repaired memory, same budget. WTM aux not included.
- 2026-11-24 12:14 CST - tick: no errors. Cheetah WTM massive adaptation at n=2500 (SwapSides, DisableHalf), n=500 (WeakAll).
  Hopper aux controller gen 37, mean 8. Variants (of 4000): rollout WTM 1000+, aux 1200; direct WTM 1000+, aux 900. WM
  rollout controller gen 17, mean 151 (plain WM had ~120 there). Reacher WTMs 1600/1500. CPU 81, disk 15 GB.
- 2026-11-24 11:54 CST - tick: no errors. HOPPER WTM 391 vs WM 157 (normal, 100 ep). All massive worlds stop every hopper
  agent (1-6). Walker SwapHipKnee (WM/WTM/aux): 30/41/54, so it IS massive. Cheetah WTM massive adaptation at n=50-100.
  Variants: WTM/aux rollout 600-700, direct 500-600 of 4000; WM rollout controller gen 8, mean 108. Reacher WTMs 1100.
  CPU 83 cores, disk 15 GB. Results synced to the laptop (not pushed).
- 2026-11-24 11:37 CST - tick: no errors. Walker SwapSides is NOT massive (identical legs; WM 511 vs 524): replaced by
  SwapHipKnee in walker's config (walker_fix.sh collects, encodes and evaluates it; log walker_fix.log). NOTE: adapt2
  runs --relink-first only for SwapSides, so walker's SwapHipKnee relink-first must be run by hand; retraining2 uses
  SwapSides for walker. Massive zero-shot, walker (normal/DisableHalf/WeakAll/FlipAll/HeavyGravity): WM 524/64/28/39/84,
  WTM 337/71/27/64/54, aux 480/57/27/40/86. Variant controllers restarted with 14 workers (we had touched 104 cores).
  Variants, 10-step normal-world error: WM 0.845 -> rollout 0.786 (1-step 0.683 -> 0.533); WTM 1.361, aux 1.086 (variants
  still training). Hopper WTM controller done (gen 100), mean 339 in training.
- 2026-11-24 11:25 CST - user: try BOTH fixes for the WTM's 10-step error. Implemented: A = multi-step loss (rollout_weight
  1, horizon 10, 4 starts per episode) identical for MDN-RNN, WTM and WTM aux; B = prediction: direct (next latent itself)
  for both WTMs. Configs configs/cheetah_run/{rollout,direct}/, runs runs/cheetah_run/<algo>_{rollout,direct}. Old models
  bit-identical, 23 tests pass. variants.sh (PID 1431509) trains the 5 memories from scratch; variants_controllers.sh
  makes the error table (runs/cheetah_run/variants_errors.csv), controllers (24 workers) and evaluations. Neither A nor B
  is in the World Models paper; A is given to WM too so the comparison is fair. Same seed and budget as the originals.
- 2026-11-24 11:15 CST - tick: no new errors. heldout2 DONE. Cheetah zero-shot in massive worlds (normal / DisableHalf /
  WeakAll / SwapSides / FlipAll / HeavyGravity): WM 277/6/9/4/7/201, WTM 374/35/5/33/15/35, aux 354/13/4/7/-/-.
  Cheetah WM massive adaptation at n=2500. Hopper WTM controller gen 74, mean 292. Reacher WM memory DONE, WTMs 200/4000.
  OPEN QUESTION TO USER: multi-step rollout loss for the WTM. World Models does NOT do it (one-step teacher forcing). NOT
  implemented, no code changed. The aux WTM's heads at t+5, t+10 are ALSO something World Models does not have.
- 2026-11-24 11:00 CST - tick: new chains alive. Cheetah held-out sets of the massive worlds done; WM zero-shot there:
  DisableHalf 6, WeakAll 9 (normal 277). Hopper WTM controller gen 56, mean 240 (WM final 157). Reacher redo: data and
  VAE done, memories training. Disk 16 GB.
- 2026-11-24 10:57 CST - user: changed worlds must be massive, adapt only there. Added FlipAll, SwapSides, DisableHalf,
  WeakAll, StrongAll, HeavyGravity, HugeDamping to all MuJoCo tasks (gravity_scale and multi-pair swap are new in
  base.py); measured all changes; configs now use only the massive ones; mild-world chains stopped.
- 2026-11-24 10:45 CST - BUG FOUND: reacher's randomized worlds were 5-20x over-damped (MIN_DAMPING 0.1 from neotm.py vs
  the reacher's own 0.01), so the normal world was outside the training data. All reacher results so far are INVALID.
  Fixed envs/reacher_easy/base.py (MIN_DAMPING 0.0); old runs and logs moved to .claude/archive/*reacher_easy_bad_damping;
  reverse_stream stopped (PIDs 313086, 662803 and its workers); redo_reacher.sh (log redo_reacher.log) redoes data, VAE,
  encoding and memories. Hopper is mildly affected (damping 1-4x, its own value is at the edge); cheetah, walker, finger
  not. Hopper was NOT redone (flagged to the user).
  WHY WTM LAGS (measured): (a) not consistent: WTM wins cheetah, loses walker; (b) fair normal-world error: WTM is
  ~half of WM at 1 step in cheetah/walker but worse at 10 steps in cheetah/walker/hopper(plain): its error compounds;
  (c) velocity info in [z,h] (ridge probe) is about equal for all three, so the controller's input is not the
  difference on cheetah (0.92/0.87/0.91) or walker (0.47/0.46/0.43); (d) WTM training error 0.16 uses the learned
  per-episode theta; with theta=0 it is 0.39 on both train and held-out, i.e. the gap is the missing world setting,
  not memorization, on cheetah and finger; hopper and reacher show real overfitting (held-out >> train at theta=0);
  (e) one seed each.
- 2026-11-24 09:15 CST - tick: no errors. WALKER AUX 480 +- 62 (WM 524, WTM 337); altered so far Disable0 81, Weak3 281,
  Swap03 337. Reacher WM controller DONE (EVAL 100 = 217), reacher WTM gen 1. Walker WTM adaptation: Flip0 and
  LowFriction left. Disk 16 GB (was 19), load 125.
- 2026-11-24 08:54 CST - tick: no errors. Walker aux controller gen 77, EVAL 25/50/75 = 216/333/422 (WM 269/405/500, WTM
  223/301/318): aux is well above the plain WTM on walker. Walker WTM adaptation: Weak3, Swap03 (both orders) DONE.
  Reacher WM controller gen 78, EVAL 139/235/212. Disk 19 GB, load 87.
- 2026-11-24 08:35 CST - tick: no errors. Walker aux controller gen 48, mean 234; walker WTM adaptation at n=100 (4 jobs,
  ~1 h each). Reacher WM controller gen 60, mean 155. Remaining stages now project to end ~9 PM Tue - 1 AM Wed.
  Disk 19 GB, load 81.
- 2026-11-24 08:14 CST - tick: no errors. WALKER WTM 337 +- 57 (WM 524 +- 50). Altered, WTM (WM): Disable0 79 (150),
  Weak3 233 (332), Swap03 154 (483), Flip0 71 (42), LowFriction 257 (457): WM clearly ahead on walker. Walker aux
  controller gen 20, mean 143. Walker WTM adaptation running (n=20-50). Reacher WM controller gen 41, mean 109.
  Disk 19 GB, load 94.
- 2026-11-24 07:57 CST - tick: no errors. CHEETAH ADAPTATION + MATCHED RETEST DONE (runs/cheetah_run/matched/*.csv).
  Matched 10-step error: unadapted WM is LOWER than both WTMs in all 5 worlds (e.g. Weak3 2.6 vs 5.1/4.5). WTM repair
  helps from 500 transitions: Swap03 11.6 -> 5.7 (WM needs 10,000 for 6.0; at 500 WM 8.8), Flip0 13.8 -> 7.5 (WM 9.9 at
  500, 6.0 at 10,000), Disable0 7.7 -> 4.4 (WM already 4.4). Below 100 transitions repair often hurts; so does WM
  fine-tuning. All beat "nothing changes" (17-19) except a few bad rounds.
  Walker WTM controller gen 99, EVAL 25/50/75 = 223/301/318 (WM 269/405/500). Walker WM adaptation DONE (4 of 5).
  Reacher WM controller (reverse stream) gen 19, mean 108, best 554. Disk 19 GB, load 80.
- 2026-11-24 07:36 CST - tick: no errors. Cheetah adaptation: only aux Flip0 left. Walker WTM controller gen 72, EVAL
  25/50 = 223/301 (WM 269/405): BEHIND WM on walker. GPUs 0 and 1 are nearly free. Started reverse_stream.sh (reacher's
  3 controllers, 24 workers, RENDER_DEVICES=3); it must finish before controller_chain reaches reacher. Disk 19 GB.
- 2026-11-24 07:14 CST - tick: no errors. ALL 15 MEMORIES DONE. Walker WM evals done; walker WTM controller gen 31,
  mean 181. Cheetah aux adaptation: Weak3, Disable0 done, rest running. Disk 19 GB, load 64.
- 2026-11-24 06:55 CST - tick: no errors. CHEETAH: controllers, evaluations and retraining all DONE; WTM adaptation
  DONE; aux adaptation running. All memories DONE except reacher aux (finishing). Controller chain moves to walker
  (its WM controller is skipped as done). GPUs are freeing. Disk 19 GB, load 63.
  Reacher memories overfit (held-out state error rises, reward error ~0.7): watch its controllers.
- 2026-11-24 06:35 CST - tick: no errors. CHEETAH AUX 354 +- 54 (normal); altered: Disable0 115, 1 190, 2 173, 3 231,
  4 169, 5 333, Weak3 325, Swap03 18, Flip0 8, LowFriction 244. (WM 277, WTM 374 normal.) Retraining running: WM
  Disable0 and Swap03 done. Aux adaptation n=50. Finger memories 3900/3800, reacher 3800/3500 of 4000 (reacher aux
  held-out reward error 0.72 vs training 0.01: check). Disk 19 GB.
- 2026-11-24 06:14 CST - tick: no errors. Cheetah aux controller DONE: EVAL 25/50/75/100 = 254/308/342/347 (WM
  225/255/277/271, WTM 197/326/364/373), evals running. WTM adaptation: Disable0, Weak3, Swap03 (both orders) DONE;
  correct edits at n>=500: Disable0 unlink dim0, Weak3 setting dim3, Swap03 relink 0<->3. Flip0/LowFriction at n=50.
  Finger 3300/3300, reacher 3200/3000 of 4000. Disk 20 GB.
- 2026-11-24 05:54 CST - tick: no errors. Cheetah aux controller gen 70, mean 300. Cheetah WTM adaptation at the
  2,500-transition round: errors now BELOW the unrepaired model (10-step: Disable0 1.83->1.13, Swap03 3.16->1.42).
  Finger 2700/2800, reacher 2700/2400 of 4000. Load 64, disk 20 GB.
- 2026-11-24 05:34 CST - tick: no errors. Cheetah aux controller gen 37, mean 215. Cheetah WTM adaptation: 4 jobs at the
  n=100 round (slow: ~10 min for that round on the busy GPUs). Finger 2200/2300, reacher 2200/1800 of 4000. Load 56.
  New estimate: controllers end ~midnight Tue, last adaptation ~3-7 AM Wed.
- 2026-11-24 05:14 CST - tick: no errors. CHEETAH WTM 374.4 +- 84.8 (100 ep) vs WM 276.9 +- 46.4. Altered, no adaptation,
  WTM (WM): Disable0 86 (56), 1 297 (188), 2 154 (206), 3 284 (171), 4 199 (154), 5 344 (257), Weak3 356 (252),
  Swap03 12 (12), Flip0 22 (7), LowFriction 317 (204). WTM adaptation running (4 jobs); aux controller gen 3.
  Hopper: all memories done, WM controller DONE. Finger 1700/1700, reacher 1600/1300 of 4000. Disk 20 GB, load 103.
- 2026-11-24 04:53 CST - tick: no errors. Cheetah WTM controller gen 86, EVAL 25/50/75 = 197/326/364 (WM 225/255/277).
  Hopper WM controller gen 81, EVAL 4/97/119. Hopper WTM memory DONE, aux 3900; finger 1200/1200, reacher 1200/800.
  Disk 20 GB, load 85. Next: cheetah WTM 100-episode evals ~05:10, aux controller.
- 2026-11-24 04:33 CST - tick: no errors. Cheetah WTM controller gen 62, mean 272. Hopper WM controller gen 60, mean 83
  (best 186). Memories (of 4000): hopper 3800/3500, finger 800/800, reacher 700/400. Disk 20 GB, load 91.
- 2026-11-24 04:14 CST - tick: no errors. All 3 cheetah and all 3 walker memories DONE; all remaining memories are
  running (hopper 3400/3100, finger 300, reacher 300/0 of 4000). Cheetah WTM controller gen 37, mean 210. Hopper WM
  controller gen 41, mean 38, best 120 (slowly improving). Disk 20 GB, load 91.
- 2026-11-24 03:54 CST - tick: no errors. Cheetah WTM memory DONE (03:43), its controller gen 12/100, mean 111 (WM had
  about 110-120 there). Walker aux memory DONE, walker WTM finishing. Cheetah aux 3700, hopper ~3000/2700. Finger WM
  memory DONE, finger WTM training. Hopper WM controller gen 23, mean 6 (hardly learning, best 32). Disk 20 GB, load 87.
- 2026-11-24 03:35 CST - tick: no errors. Walker WM controller DONE (gap job). Memories (of 4000): cheetah 3700/3200,
  walker 3500/3500, hopper 2500/2200. Cores idle until ~03:50, so started hopper's WM controller by hand (34 workers;
  controller_chain will skip it when its log ends in DONE). Disk 20 GB. Next: cheetah WTM memory and controller.
- 2026-11-24 03:13 CST - tick: no errors. Walker WM controller (gap job) gen 78/100, mean 425 (so walker IS learnable
  despite the lying-down data). Memories (of 4000): cheetah 3100/2700, walker 2900/2900, hopper 1900/1700. Load 63,
  disk 20 GB. Next: cheetah WTM memory ~03:50, then its controller.
- 2026-11-24 02:57 CST - tick: no errors. All 5 cheetah WM adaptations done. Walker WM controller gen 46, mean 268.
  Memories (of 4000): cheetah 2500/2200, walker 2300/2300, hopper 1400/1200. Disk 20 GB.
  FAIRNESS FIX: 07_adapt adapts on uniform actions but tests on the gentler official policy. New
  scripts/11_matched_heldout.py retests every saved round on matched data + "nothing changes" baseline
  (runs/<env>/matched/<change>.csv); matched_chain.sh runs it after each task's adaptation (log matched_chain.log,
  end "ALL DONE (matched)"). Cheetah WM Swap03, 10-step matched error: n=0 8.4, n=50 14.0, n=2500 7.6, n=10000 6.0
  (official set: 2.0 -> 3.7). Models beat the baseline on both sets (17.9 / 6.9). CarRacing Phase 2 has the same
  mismatch: its adaptation errors must not be quoted as "fine-tuning makes it worse" without this retest.
- 2026-11-24 02:35 CST - tick: FIRST CONTROLLER: cheetah WM 276.9 +- 46.4 (normal, 100 ep). Altered, no adaptation:
  Disable0 56, Disable1 188, Disable2 206, Disable3 171, Disable4 154, Disable5 257, Weak3 252, Swap03 12, Flip0 7,
  LowFriction 204. Cheetah WM adaptation: Weak3 and Swap03 done, others on the 20-episode round. Memories: cheetah WTM
  step 2000, aux 1700; walker 1700-1800; hopper 700-900 of 4000. Walker WM controller (gap job) gen 14, mean 107.
  No errors, disk 20 GB, load 97. Results synced to the laptop (not pushed).
- 2026-11-24 02:14 CST - tick: cheetah WM controller gen 93/100, mean 262 (done ~02:20, then 11 evals). WM memories done:
  cheetah, walker, hopper. Cheetah WTMs step 1300-1400, walker 1200, hopper 200-500 of 4000. No errors, disk 20 GB.
  Added fill_gap.sh: walker's WM controller uses the cores while the chain waits for cheetah's WTM memories (~03:50);
  controller_chain skips it when it gets there.
- 2026-11-24 01:53 CST - tick: DATA STAGE DONE for all 5 tasks. Hopper's "data done" marker had been overwritten in
  data_chain.log (redo script appended while the chain wrote from its own offset); restored, hopper memories started.
  Cheetah WM controller gen 59/100, mean 238 (33 s/gen). Cheetah WTMs step 900, walker 600-700 of 4000 (~2.5-3 s/step).
  No errors. Disk 20 GB. Next: first controller ~02:20 CST, then its 11 evaluations.
- 2026-11-24 01:36 CST - tick: no new errors. VAEs done for cheetah, walker, hopper, finger (recon 0.75/15.2/2.3/2.3);
  reacher's training. WM memories done: cheetah, walker. WTMs training (cheetah step 300/500, walker 100, ~2.5 s/step).
  Cheetah WM controller gen 25/100, mean 152 (47 s/gen while data runs). Disk 20 GB, load 103 (data + CMA-ES).
  RISK: walker and hopper lie on the floor in most random data, so the VAE/memories hardly see them upright; walker
  reconstruction is blurred. May limit these two tasks (paper's remedy: data rounds with the trained controller).
- 2026-11-24 01:16 CST - tick: walker and hopper VAE and 2 tries of cheetah's normal WTM FAILED: pick_device opened
  every GPU to ask for its free memory and GPU 0 was full. Fixed in all three data.py (nvidia-smi + CUDA_VISIBLE_DEVICES
  set before PyTorch opens a GPU); checked on faistos, rendering still works. VAE+encoding of walker and hopper redone
  with .claude/jobs/data_redo.sh (writes "<env> data done (redo)" to data_chain.log; memory_chain waits for it).
  Cheetah: VAE done (recon 0.75), WM memory DONE; normal WTM try 3 at 01:16; aux ~2.6 s/step (~2.9 h).
  Next: check try 3 of the cheetah WTM and the finger/reacher VAEs.
- 2026-11-24 00:49 CST - tick: all four chains alive (data 5 min in). Cheetah: 1000 + 100 episodes and held-out sets
  collected, LowFriction (last one) running, then its VAE. Memory/controller/adapt chains waiting. No errors. Load 72,
  disk 23 GB. Smoke test on the aux WTM memory. Next: cheetah VAE check (reconstructions), memories start.
- 2026-11-24 00:12 CST - tick: no change, nothing of ours running on faistos. Waiting for the user on the DMC plan.
- 2026-11-23 23:56 CST - tick: nothing of ours running on faistos. Five DMC tasks + altered worlds pushed (0ec16fb).
  Waiting for the user: start the DMC plan? retrain the controller after a change?
- 2026-11-23 23:41 CST - tick: no experiment running. The leftover pytest from the interrupted DMC command ended by itself (result not seen).
  DMC work stays stopped and uncommitted; main is at the three-algorithm split. Disk 24 GB. Waiting for the user.
- 2026-11-23 23:13 CST - tick: nothing running on faistos, disk 25 GB, all gates done. Added the CORRECTIONS
  section above. Repo created and everything pushed at 9c3b9c0; this PROGRESS.md edit is not pushed.
  Next (user's call): correct the report + "nothing changes" baseline; then the missing envs; which 12 envs?
- 2026-11-23 ~20:30 CST — three loop ticks arrived together; ssh to faistos timed out (port 22 block again, as on
  11-21/11-22). Nothing of ours was running there (confirmed 18:33), all deliverables are already on the laptop,
  so nothing is lost. Pilot complete; waiting for the user.
- 2026-11-23 18:33 CST — tick: nothing of ours runs on faistos (0 python jobs), disk 25 GB. Pilot complete; all
  deliverables on the laptop (reports/final_report.html, runs/pilot/figures, CSVs, PROGRESS.md, DEVIATIONS.md).
  Waiting for the user on follow-ups (LowGrip, second seeds, controller adaptation). Loop can be cancelled.
- 2026-11-23 18:15 CST — PILOT COMPLETE. phase2_all_chain ALL DONE 18:10 CST: wtm_aux2 CMA-ES (best checkpoint
  864.0 at gen 75; 100-episode eval 882.2 +- 65.2, the best WTM, 8 below WM 889.9); its Phase 2: SwapPedals
  settings refits only (10-step error 0.038 -> 0.12-0.13, native 0.04 -> 0.25-0.71: the held-out check lets
  small damage through); re-link-first finds dim1->rule2 only at n=100 after wrong unlinks at n=50; WeakGas
  settings refits worsen the error (0.99 -> 1.6-2.0) with the return flat at 883. Figures with 4 WTM versions,
  summary_table.csv, report rebuilt (3.7 MB) and copied back with CSVs/logs/controllers; 20 tests pass.
  Nothing running. Gate results: see GATE RESULTS. Waiting for user on follow-ups.
- 2026-11-23 17:53 CST — tick: wtm_aux2 CMA-ES gen 147/150 (pop mean 854, best 920); final checkpoint eval and
  DONE ~18:00 CST, then the 100-episode eval, Phase 2 (3 jobs) and 4-version figures (~18:40 CST). Load 132,
  disk 25 GB. Nothing else running. Next: rebuild the report after the figures.
- 2026-11-23 17:33 CST — tick: wtm_aux2 CMA-ES gen 133/150, gen-125 checkpoint 860.2 (best so far 864.0 at gen 75;
  wtm_aux 857, WM 850 at gen 125); pop mean 853, best 912; 85 s/gen -> ~17:58 CST, then eval + Phase 2 + figures
  (~18:35 CST). Load 196, disk 25 GB. Nothing else running.
- 2026-11-23 17:13 CST — tick: wtm_aux2 CMA-ES gen 120/150 (pop mean 857, best 914; 89 s/gen -> ~17:40 CST incl.
  the gen-125/150 checkpoint evals), then 100-episode eval, Phase 2 (3 jobs, ~15 min), 4-version figures
  (~18:15 CST). Load 186, disk 25 GB. Nothing else running. Next: rebuild the report after the figures.
- 2026-11-23 16:53 CST — tick: wtm_aux2 CMA-ES gen 106/150, gen-100 checkpoint 845.9 (best so far 864.0 at gen 75;
  wtm_aux 861, WM 864 at gen 100); pop mean 843, best 914; 88 s/gen -> ~17:30 CST. Load 199 (other users),
  disk 25 GB. Nothing else running.
- 2026-11-23 16:33 CST — tick: wtm_aux2 CMA-ES gen 93/150 (pop mean 850, best 916; 87 s/gen -> ~17:30 CST).
  Load 185 (other users), disk 25 GB. Nothing else running. Next: gen-100 checkpoint at the next tick.
- 2026-11-23 16:13 CST — tick: wtm_aux2 CMA-ES gen 79/150, gen-75 checkpoint 864.0 (wtm_aux 838, WM 870 at gen 75);
  pop mean 841, best 915; 89 s/gen -> ~17:35 CST. Load 144, disk 25 GB. Nothing else running.
- 2026-11-23 15:53 CST — tick: wtm_aux2 CMA-ES gen 66/150 (pop mean 842, best 917; 87 s/gen -> ~17:35 CST).
  Load 146, disk 25 GB. Nothing else running. Next: gen-75 checkpoint at the next tick.
- 2026-11-23 15:33 CST — tick: wtm_aux2 CMA-ES gen 53/150, gen-50 checkpoint 824.3 (wtm_aux 827.7, WM 827.0 at
  gen 50); pop mean 747, best 899; 89 s/gen -> ~17:35 CST. Load 128, disk 25 GB. Nothing else running.
- 2026-11-23 15:13 CST — tick: wtm_aux2 CMA-ES gen 39/150 (pop mean 665, best 896; 91 s/gen -> ~17:40 CST).
  Load 156 (other users), disk 25 GB. Nothing else running. Next: gen-50 checkpoint at the next tick.
- 2026-11-23 14:53 CST — tick: wtm_aux2 CMA-ES gen 26/150, gen-25 checkpoint 777.5 (wtm_aux 711, WM 801 at the
  same point); pop mean 551, best 855; ~90 s/gen -> ~17:40 CST. Load 135, disk 25 GB. Nothing else running.
- 2026-11-23 14:33 CST — tick: wtm_aux2 CMA-ES at gen 13/150 (pop mean 272, best 592; ~90 s/gen with 80 workers
  -> ~17:40 CST incl. checkpoint evals), then its 100-episode eval, Phase 2 (3 jobs) and 4-version figures
  (~18:30 CST). Load 139 (other users), disk 25 GB. Nothing else running. Next: monitor; rebuild the report after
  the 4-version figures.
- 2026-11-23 14:20 CST — GATE 4 (corrected pass, W21+W22) DONE for WM + 3 WTM versions: CSVs in
  runs/pilot/<run>/0/phase2/*, figures (all versions on one plot, incl. SwapPedals_relink_first) + all_results.csv +
  summary_table.csv in runs/pilot/figures; report rebuilt (reports/final_report.html, 3.5 MB) and copied back.
  Findings: WTM [z,E] re-link-first finds gas->brake rule at n=20 (10-step error 0.75 -> 0.031, links [-1,2,2]);
  [z,a] settings refits 0.064 -> 0.029 at n=20; [z,a]+aux: held-out check rejected every edit except one wrong
  relink (dim1->rule0) at n=20/50 -> error flat at 0.049 (its pre-change error in the SwapPedals set is already
  tiny: the random driver mostly brakes there). WeakGas returns (fixed controller): WM 879-882, aux 872 flat,
  [z,E] 833 -> 865/846/849 after settings refits, [z,a] 833 flat. WM fine-tune still 4-6x worse at n=20/100.
  Chain now: wtm_aux2 CMA-ES (80 workers, started 14:12, ~17:45 CST) -> its Phase 2 -> 4-version figures.
  Next: rebuild the report with the corrected text; monitor aux2.
- 2026-11-23 14:00 CST — tick: chain 16 min in; wm_cmaes and wtm_cmaes Phase 2 DONE, wtm_actmem running (n=50).
  Evaluation fix works: WM WeakGas return now re-measured when the model changed (882 at n=20, 879 at n=100,
  despite a 4-6x worse fine-tuned model: the fixed controller is robust to h). WTM [z,E] corrected results:
  SwapPedals re-link-first at n=20 finds gas->brake rule and unlinks steer -> 10-step error 0.75 -> 0.031;
  settings-first keeps only small refits (0.47-1.36); WeakGas settings refits raise the fixed controller's return
  833 -> 865/846/849 (held-out check keeps the model sane, native error 0.15-0.19). Returns under SwapPedals
  stay parked (fixed controller), as expected. Load 60, disk 26 GB. Next: wtm_aux, figures ~14:45 CST, report.
- 2026-11-23 13:45 CST — tick: phase2_all_chain (PID 849846) 1 min in, the two wm_cmaes Phase 2 jobs running
  (rounds n=0,1 done, WeakGas return 879.7). The wtm_cmaes logs are leftovers of the killed jobs and will be
  overwritten. Load 91, disk 26 GB. Next: wtm_cmaes/actmem/aux Phase 2, figures ~15:15 CST, rebuild the report.
- 2026-11-23 13:40 CST — ERROR BARS DONE: second CMA-ES seeds, 100 episodes: WM 878.2 +- 67.6 (first 889.9),
  WTM [z,a]+aux 879.6 +- 90.7 (first 873.4) -> two-seed means 884 vs 877: parity. REPORT: scripts/09_report.py +
  reports/report_template.html build reports/final_report.html (one file, images embedded; built on faistos,
  copied back, 3.3 MB). New diag_prediction_examples.py made runs/pilot/figures/examples_{normal,SwapPedals,
  WeakGas}.png/.csv (open-loop 10-step frames, both models). BUG FOUND in the corrected Phase 2: 07_adapt reused
  the previous evaluation whenever the controller was not fine-tuned, even if the memory changed -> with
  adapt_controller false Figure 2 would be flat by construction. Fixed (reuse only if model AND controller
  unchanged), synced; chain stopped and RESTARTED (phase2_all_chain, seeds/evals skipped). WM Phase 2 is redone.
  (Lesson again: `grep "07_adap[t].py"` still matched the ssh bash -c and the kill dropped the ssh session; use
  the PIDs from the chain log / ps -C python instead.)
- 2026-11-23 13:30 CST — User: compare World Models with EVERY WTM version; final expectation restated (see CURRENT
  STAGE). Code (laptop first, synced, compiled on faistos): 08_figures.py draws several WTM runs (`--wtm-runs
  folder=label,...`), adds re-link-first figures and summary_table.csv (first n within 20%/10% of best);
  experiment_pilot.yaml phase2.adapt_controller false (DEVIATIONS W22); new scripts/jobs/phase2_all_chain.sh.
  Stopped errorbar_chain.sh (shell only), started phase2_all_chain (PID 723952) waiting for the wtm_aux_s1 seed
  (gen 145/150). wm_cmaes_s1 CMA-ES DONE (853.8). Downloaded the World Models paper to references/papers/.
  Next: watch phase2_all_chain.log; figures with 3 WTM versions ~15:45 CST.
- 2026-11-23 12:53 CST — error-bar seeds at gens 141/132: wtm_aux s1 gen-125 checkpoint 859.6 (first run 857);
  WM s1 pop mean 844, best 907; wtm_aux s1 pop mean 842, best 920 -> WM ~13:20, wtm_aux ~13:45 CST, then evals,
  then wtm_aux2's CMA-ES. Load 160 (other users). Disk 26 GB. Still waiting for the user's choice (1 or 2) on
  the Phase 2 rerun.
- 2026-11-23 12:33 CST — error-bar seeds at gens 133/124 (WM s1 pop mean 845, best 909; wtm_aux s1 pop mean 846,
  best 915; wtm_aux s1 gen-125 eval due next) -> WM ~13:20, wtm_aux ~13:45 CST, then evals, then wtm_aux2's
  CMA-ES. Machine load 182 (other users; our 80 workers still ~155 s/gen). Disk 26 GB. Still waiting for the
  user's choice (1 or 2) on the Phase 2 rerun.
- 2026-11-23 12:13 CST — error-bar seeds at gens 125/117: WM s1 gen-125 checkpoint 850.5 (first run 850); wtm_aux
  s1 pop mean 825, best 916 -> WM ~13:20, wtm_aux ~13:45 CST (machine load rose to 136, gens now ~200 s), then
  evals, then wtm_aux2's CMA-ES. Nothing else running. Disk 26 GB. Still waiting for the user's choice (1 or 2)
  on the Phase 2 rerun.
- 2026-11-23 11:53 CST — error-bar seeds at gens 118/110 (WM s1 pop mean 843, best 904; wtm_aux s1 pop mean 827,
  best 910) -> WM ~13:15, wtm_aux ~13:40 CST, then evals, then wtm_aux2's CMA-ES. Nothing else running.
  Disk 26 GB, load 118. Still waiting for the user's choice on the Phase 2 rerun.
- 2026-11-23 11:33 CST — error-bar seeds at gens 110/102: gen-100 checkpoints WM s1 853.8, wtm_aux s1 843.2
  (first runs 864 / 861); pop means 822 / 790, bests 916 / 910 -> ~13:50 CST, then evals, then wtm_aux2's CMA-ES.
  Nothing else running. Disk 26 GB, load 108. Still waiting for the user's choice on the Phase 2 rerun.
- 2026-11-23 11:15 CST — wtm_aux2 retrain DONE (11:12 CST): held-out state 0.590 / reward 0.1744 (slightly better
  than wtm_aux 0.604), speed probe 0.713, epsilon_0 state 0.505; checkpoint and logs synced to the laptop; 20 tests
  pass on faistos. Error-bar seeds at gens 103/95: WM s1 gen-100 checkpoint 853.8 (first run 864); wtm_aux s1 pop
  mean 780, best 903 -> ~13:50 CST, then evals, then wtm_aux2's CMA-ES (~17:30 CST). Disk 26 GB. Still waiting
  for the user's choice on the Phase 2 rerun.
- 2026-11-23 10:53 CST — error-bar seeds at gens 95/88 (WM s1 pop mean 828, best 916; wtm_aux s1 pop mean 773,
  best 911) -> ~13:50 CST. aux2 retrain step 3900/4000, loss 4.31 (step-3500 checkpoint saved); finish_training
  next, then the chain starts its CMA-ES (80 workers). Disk 26 GB, load 111. Still waiting for the user's choice
  on the Phase 2 rerun.
- 2026-11-23 10:33 CST — error-bar seeds at gens 87/81: gen-75 checkpoints WM s1 849.3, wtm_aux s1 821.1 (first
  runs: 864 / 838); pop means 827 / 802, bests 905 / 909 -> ~13:50 CST. aux2 retrain step 3700/4000 (~11:15 CST).
  Logs synced to the laptop. Disk 26 GB, load 117 on 128 cores (ours 80). Still waiting for the user's choice on
  the Phase 2 rerun.
- 2026-11-23 10:13 CST — error-bar seeds at gens 79/74: WM s1 gen-75 checkpoint 849.3 on 64 episodes (first WM
  run: 864 at gen 75); pop mean 823, best 909; wtm_aux s1 pop mean 753, best 904 (gen-75 eval pending)
  -> ~13:50 CST. aux2 retrain step 3600/4000 (~11:15 CST incl. finish_training). Disk 26 GB. Still waiting for
  the user's choice on the Phase 2 rerun.
- 2026-11-23 09:53 CST — error-bar seeds at gens 72/66 (WM s1 mean 778, best 898; wtm_aux s1 mean 704, best 873)
  -> ~13:50 CST. aux2 retrain step 3400/4000 (~11:15 CST incl. finish_training). Disk 26 GB. Still waiting for
  the user's choice on the Phase 2 rerun.
- 2026-11-23 09:33 CST — error-bar seeds at gens 64/59 (WM s1 mean 800, best 907; wtm_aux s1 mean 665, best 913)
  -> ~13:50 CST. aux2 retrain step 3200/4000 (~11:00 CST). Disk 26 GB. Still waiting for the user's choice on
  the Phase 2 rerun.
- 2026-11-23 09:13 CST — error-bar seeds' gen-50 checkpoints: WM s1 840.9, wtm_aux s1 802.9 (first wtm_aux run:
  827.7 at gen 50); gens 56/52 (bests 901/860) -> ~13:45 CST. aux2 retrain step 3000/4000, held-out state 0.598
  (~11:00 CST). Disk 26 GB. Still waiting for the user's choice on the Phase 2 rerun.
- 2026-11-23 08:53 CST — error-bar seeds at gens 49/45 (WM s1 mean 752, best 877; wtm_aux s1 mean 568, best 870),
  ~160 s/gen -> ~13:40 CST. aux2 retrain step 2800/4000 (~11:05 CST). Disk 26 GB. Still waiting for the user's
  choice on the Phase 2 rerun.
- 2026-11-23 08:33 CST — error-bar seeds at gens 41/38 (WM s1 mean 728, best 885; wtm_aux s1 mean 540, best 858)
  -> ~13:15 CST. aux2 retrain step 2600/4000 (~10:50 CST). Disk 26 GB. Still waiting for the user's choice on the
  Phase 2 rerun.
- 2026-11-23 08:13 CST — error-bar seeds' gen-25 checkpoints: WM s1 787.6 (first WM run: 801), wtm_aux s1 734.0
  (first wtm_aux run: 711); now gens 33/30 (bests 907/831) -> ~13:15 CST. aux2 retrain step 2500/4000, held-out
  state 0.608 (~10:50 CST). Disk 26 GB. Still waiting for the user's choice on the Phase 2 rerun.
- 2026-11-23 07:53 CST — error-bar seeds: WM s1 gen 24 (mean 461, best 855), wtm_aux s1 gen 23 (mean 393, best
  736), ~150 s/gen -> ~13:15 CST. aux2 retrain step 2300/4000 (~10:50 CST). Disk 26 GB. Still waiting for the
  user's choice on the Phase 2 rerun.
- 2026-11-23 07:33 CST — error-bar seeds: WM s1 gen 16 (mean 357, best 770), wtm_aux s1 gen 15 (mean 310, best
  733), ~150 s/gen -> ~13:15 CST. aux2 retrain step 2100/4000 (~10:50 CST). Disk 26 GB. Still waiting for the
  user's choice on the Phase 2 rerun.
- 2026-11-23 07:13 CST — error-bar seeds at gen 8/150 each (136-157 s/gen with 40 workers each -> ~13:00 CST).
  aux2 retrain step 1900/4000 (~10:45 CST). Disk 26 GB. Waiting for the user's choice on the Phase 2 rerun.
- 2026-11-23 07:05 CST — aux_chain ALL DONE: wtm_aux Phase 2 + figures. Repair over-fits the buffer (details in
  PHASE 2 RESULTS FOR wtm_aux). Implemented W21 held-out acceptance + adapt_controller switch; synced. Error-bar
  seeds running since 06:52. Asked the user: rerun Phase 2 with W21 now (pausing the seeds) or after the deadline.
- 2026-11-23 06:40 CST — wtm_aux CMA-ES DONE: 873.4 +- 74.5 (WM 889.9). aux_chain now runs Phase 2 for wtm_aux.
  Results synced. Next: Phase 2 + figures ~08:00; then error bars.
- 2026-11-23 06:33 CST — wtm_aux CMA-ES gen 147/150 (pop mean 826, best 914); final eval ~06:45. aux2 retrain step
  1400/4000. Disk 26 GB. Waiting for the eval in this tick.
- 2026-11-23 06:13 CST — wtm_aux CMA-ES: gen-125 EVAL 857.3 (best 861.4 at gen 100; WM had 850 at 125); gen 132/150,
  pop mean 843, best 913 -> DONE ~06:40, 100-episode eval ~06:45, Phase 2 + figures ~08:00. aux2 retrain step
  1200/4000 (~10:55 CST). Disk 26 GB. No action.
- 2026-11-23 05:53 CST — wtm_aux CMA-ES gen 117/150 (pop mean 803, best 912) -> DONE ~06:25, then eval, Phase 2,
  figures (~08:00). aux2 retrain step 1000/4000, held-out state 0.707. Disk 26 GB. No action.
- 2026-11-23 05:33 CST — wtm_aux CMA-ES: gen-100 EVAL 861.4 (WM had 864 at gen 100; [z,E] 828; [z,a] 813). Gen
  102/150, pop mean 816, best 920 -> DONE ~06:30. aux2 retrain step 800/4000 (~10:50 CST). Disk 26 GB. No action.
- 2026-11-23 05:13 CST — wtm_aux CMA-ES: gen-75 EVAL 838.0 (711 -> 828 -> 838); gen 88/150, pop mean 807, best 918
  -> DONE ~06:35. aux2 retrain step 600/4000 (~11:05 CST). errorbar_chain waiting. Disk 26 GB. No action.
- 2026-11-23 04:53 CST — wtm_aux CMA-ES gen 74/150 (pop mean 741, best 903; gen-50 EVAL 827.7) -> DONE ~06:40.
  aux2 retrain step 400/4000 (~11:00 CST). errorbar_chain waiting. Disk 26 GB. No action.
- 2026-11-23 04:33 CST — wtm_aux CMA-ES: gen-50 EVAL 827.7 (gen-25 was 711); gen 60/150, pop mean 673, best 879.
  aux2 retrain at step 200/4000 (10 min per 100 steps -> ~10:50 CST). Disk 26 GB. No action.
- 2026-11-23 04:12 CST (tick) — wtm_aux CMA-ES gen 46/150 (pop mean 657, best 873); aux2 retrain 3 min in;
  errorbar_chain waiting. Disk 27 GB free (was 35; Phase 2 round folders) - fine for now, watch it. No action.
- 2026-11-23 04:15 CST — User: do both (error bars + stronger head). Started wtm_aux2 retrain (W20), queued
  errorbar_chain (2nd CMA-ES seeds after the aux chain, then aux2's CMA-ES). Ran the state probe: all memories
  carry about the same readable state. Fixed a checkpoint-key compatibility bug for wtm_aux.
- 2026-11-23 04:03 CST — wtm_aux CMA-ES at gen 39/150: gen-25 EVAL 711.2 (WM 801, [z,E] 751, [z,a] 625 at gen 25);
  pop mean 497, best 852. Reward-network error 0.186 (same as the other WTMs, ~0.18). No action.
- 2026-11-23 03:15 CST — wtm_aux retrain DONE (held-out 0.487, probe 0.724). aux_chain started its CMA-ES at 03:07
  (gen 5/150, 85 s/gen). ETA: CMA-ES ~06:40, eval, Phase 2 + figures ~08:15 CST. No action.
- 2026-11-23 02:36 CST — wtm_aux retrain at step 3500/4000; held-out state 0.597 (best of the three WTM models at
  this step). ~10 min per 100 steps now. ETA retrain ~03:40, CMA-ES ~03:40-07:45, Phase 2 + figures ~09:15 CST.
  aux_chain waiting. No action.
- 2026-11-23 02:13 CST — wtm_aux retrain at step 3300/4000 (14.7 min per 100 steps). ETA retrain ~04:10, CMA-ES
  ~04:10-08:20, Phase 2 + figures ~09:50 CST. aux_chain waiting. No action.
- 2026-11-23 01:53 CST — wtm_aux retrain at step 3100/4000 (16.6 min per 100 steps; GPUs 100% from others). ETA
  retrain ~04:40, CMA-ES ~04:40-08:50, Phase 2 + figures ~10:20 CST. aux_chain waiting. No action.
- 2026-11-23 01:33 CST — wtm_aux retrain at step 3000/4000; held-out state 0.602 (still improving; [z,E] had 0.671
  here). ETA retrain ~04:35, CMA-ES ~04:35-08:45, Phase 2 + figures ~10:15 CST. aux_chain waiting. No action.
- 2026-11-23 01:13 CST — wtm_aux retrain at step 2900/4000 (15.7 min per 100 steps). ETA retrain ~04:20, CMA-ES
  ~04:20-08:30, Phase 2 + figures ~10:00 CST. aux_chain waiting. No action.
- 2026-11-23 00:53 CST — wtm_aux retrain at step 2700/4000 (17.5 min per 100 steps; GPUs 100% from others). ETA
  unchanged (~05:00 retrain, ~09:00 CMA-ES, ~10:30 Phase 2 + figures). aux_chain waiting. No action.
- 2026-11-23 00:33 CST — wtm_aux retrain at step 2600/4000 (17.7 min per 100 steps; all 4 GPUs at 100% from other
  users). ETA unchanged: retrain ~05:00, CMA-ES ~09:00, Phase 2 + figures ~10:30 CST. aux_chain waiting. No action.
- 2026-11-23 00:14 CST — ssh back on the user's prompt. wtm_aux retrain at step 2500/4000 but slowed to ~10.5 s/step
  (other users' load); held-out state 0.608 (better than [z,E]'s 0.663 at 2500). New ETA: retrain ~05:00, CMA-ES
  ~05:00-09:00, Phase 2 + figures ~10:30 CST. Still before the afternoon deadline, little margin.
- 2026-11-23 00:09-00:13 CST — ssh to faistos timed out three times (intermittent block). Retrain + aux_chain run
  unattended; retrain DONE expected ~01:15 CST, then the wtm_aux CMA-ES starts by itself.
- 2026-11-22 22:37 CST — wtm_aux retrain at step 1900/4000 (~4.5 s/step now; other users' load 15) -> DONE ~01:15 CST,
  CMA-ES ~01:15-05:00, Phase 2 + figures ~06:30. aux_chain waiting. No action.
- 2026-11-22 22:13 CST — wtm_aux retrain at step 1500/4000: held-out state 0.646 (the [z,E] model had 0.697 at the
  same step), machine quiet. aux_chain waiting. No action.
- 2026-11-22 21:54 CST — ssh timed out once, then connected. wtm_aux retrain at step 1400/4000 (3.5 s/step since
  the seeds were stopped; DONE ~00:30 CST). final_chain's leftover step-D evals were stuck with 80 idle workers;
  cleaned up (final_chain is finished: sweep, Phase 2, figures all done). aux_chain intact.
- 2026-11-22 21:33 CST — The error-bar CMA-ES seeds (step D) slowed the wtm_aux retrain to 10.9 min/100 steps
  (deadline risk), so I stopped them (they were to be killed by aux_chain anyway; rerun after the deadline if
  wanted). Retrain at step 700/4000. aux_chain will start the wtm_aux CMA-ES when the retrain prints DONE.
- 2026-11-22 21:13 CST — final_chain: Phase 2 DONE and figures DONE (03:06 UTC); step D (error-bar seeds) running
  until the aux chain stops it. wtm_aux retrain at step 600/4000 (~midnight). Results + figures synced to the laptop
  (runs/pilot/figures). Details in the 21:15 report.
- 2026-11-22 20:53 CST — Sweep DONE (table in the 20:53 report): LowGrip is the only mild-but-real change (WM 451,
  WTM[z,a] 396, WTM[z,E] 532); FlipSteer/NoGas/SwapPedals park everyone; WeakGas/NoBrake/WeakSteer ~no effect.
  Phase 2 SwapPedals done for both; WeakGas running. wtm_aux retrain at step 300/4000 (loss falling). See CSVs.
- 2026-11-22 20:33 CST — Sweep in progress (10 of 24 evals). Early picture, no adaptation: WeakGas barely hurts
  (WM 882, WTM[z,a] 835, WTM[z,E] 843 vs normal 890/844/869); NoBrake no effect; SwapPedals and NoGas park every
  agent (-93). wtm_aux retrain 2 min in. No action.
- 2026-11-22 20:35 CST — [z, a] CMA-ES DONE: 843.7 +- 106.8. User: make h encode like the MDN-RNN -> added an
  auxiliary MDN head (W19); retrain wtm_aux started; aux_chain queued (CMA-ES + Phase 2 for wtm_aux, ahead of the
  error-bar seeds). final_chain started its sweep at 20:26. Next: read both chain logs each wake-up.
- 2026-11-22 20:12 CST — ssh back. [z, a] CMA-ES at gen 141/150: mean-solution EVALs 813.3 (gen 100), 801.6 (gen 125)
  (WTM [z,E]: 828/809; WM: 864/850). DONE + 100-episode eval ~20:35 CST, then the final chain starts. No action.
- 2026-11-22 20:00-20:01 CST — ssh to faistos timed out three times (the intermittent block again). The CMA-ES run
  and the final chain do not need ssh. Wait; one attempt per wake-up.
- 2026-11-22 17:38 CST — [z, a] CMA-ES at gen 31/150 (87 s/gen; gen-25 EVAL 624.8); final chain waiting behind
  it. Healthy. No action.
- 2026-11-22 17:50 CST — Applied the five Phase 2 fixes, smoke-tested 07 with the linear controller (works), and
  launched the unattended final chain (sweep -> Phase 2 -> figures -> error-bar seeds) behind the actmem CMA-ES.
  Next wake-ups: read final_chain.log and report each completed step.
- 2026-11-22 17:12 CST — [z, a] WTM CMA-ES at generation 14/150 (pop mean 221, best 474), 82 s/gen, healthy.
  First EVAL at gen 25 (~17:30). No action.
- 2026-11-22 17:10 CST — User: use the [z, a] WTM; wants its CMA-ES performance. Run at generation 8/150, 82 s per
  generation with 80 workers (pop mean 83, best 438 at gen 8) -> DONE ~20:20 CST. No other action.
- 2026-11-22 16:55 CST — ssh back after 25 h. CMA-ES Gate 3: WM 889.9 +- 59.7, WTM [z,E] 869.4 +- 64.8 (100 eps).
  WTM [z,a] retrain DONE; started its CMA-ES (80 workers, ~3.5 h). Results synced to the laptop.
- 2026-11-22 16:32 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~25 h). No action.
- 2026-11-22 16:12 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 24.5 h). No action.
- 2026-11-22 15:52 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 24 h). No action.
- 2026-11-22 15:32 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~24 h). No action.
- 2026-11-22 15:16 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 23.5 h). No action.
- 2026-11-22 13:13 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 21.5 h). No action.
- 2026-11-22 12:48 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 21 h). No action.
- 2026-11-22 12:13 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 20.5 h). No action.
- 2026-11-22 11:55 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 20 h). No action.
- 2026-11-22 11:38 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~20 h). No action.
- 2026-11-22 11:12 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 19.5 h). No action.
- 2026-11-22 10:47 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 19 h). No action.
- 2026-11-22 10:12 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 18.5 h). No action.
- 2026-11-22 09:57 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 18 h). No action.
- 2026-11-22 09:38 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~18 h). No action.
- 2026-11-22 09:13 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 17.5 h). No action.
- 2026-11-22 08:52 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 17 h). No action.
- 2026-11-22 08:36 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~17 h). No action.
- 2026-11-22 08:18 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 16.5 h). No action.
- 2026-11-22 08:00 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 16 h). No action.
- 2026-11-22 07:27 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 15.5 h). No action.
- 2026-11-22 07:00 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 15 h). No action.
- 2026-11-22 06:43 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~15 h). No action.
- 2026-11-22 06:26 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 14.5 h). No action.
- 2026-11-22 05:49 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 14 h). No action.
- 2026-11-22 05:25 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 13.5 h). No action.
- 2026-11-22 04:58 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 13 h). No action.
- 2026-11-22 04:42 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~13 h). No action.
- 2026-11-22 04:26 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 12.5 h). No action.
- 2026-11-22 03:54 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 12 h). No action.
- 2026-11-22 03:38 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~12 h). No action.
- 2026-11-22 03:22 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 11.5 h). No action.
- 2026-11-22 02:53 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 11 h). No action.
- 2026-11-22 02:37 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~11 h). No action.
- 2026-11-22 02:21 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 10.5 h). No action.
- 2026-11-22 01:59 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 10 h). No action.
- 2026-11-22 01:35 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, ~10 h). No action.
- 2026-11-22 01:19 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 9.5 h). No action.
- 2026-11-22 00:52 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 9 h). No action.
- 2026-11-22 00:35 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, nearly 9 h). No action.
- 2026-11-22 00:19 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 8.5 h). No action.
- 2026-11-22 00:02 CST — faistos still unreachable (ssh timeout; since 2026-11-21 ~15:50, 8 h). No action.
- 2026-11-21 23:27 CST — faistos still unreachable (ssh timeout; since ~15:50, 7.5 h). No action.
- 2026-11-21 22:54 CST — faistos still unreachable (ssh timeout; since ~15:50, 7 h). No action.
- 2026-11-21 22:36 CST — faistos still unreachable (ssh timeout; since ~15:50, nearly 7 h). No action.
- 2026-11-21 22:20 CST — faistos still unreachable (ssh timeout; since ~15:50, 6.5 h). No action.
- 2026-11-21 22:01 CST — faistos still unreachable (ssh timeout; since ~15:50, 6 h). No action.
- 2026-11-21 21:36 CST — faistos still unreachable (ssh timeout; since ~15:50, almost 6 h). No action.
- 2026-11-21 21:06 and 21:20 CST — faistos still unreachable (ssh timeouts; since ~15:50, 5.5 h). No action.
- 2026-11-21 19:51 CST — faistos still unreachable (ssh timeout; since ~15:50, 4 h). No action.
- 2026-11-21 19:19 CST — faistos still unreachable (ssh timeout; since ~15:50, 3.5 h). No action.
- 2026-11-21 18:35 CST — faistos still unreachable (ssh timeout; since ~15:50). No action.
- 2026-11-21 18:27 CST — faistos still unreachable (ssh timeout; since ~15:50, 2.5 h). No action.
- 2026-11-21 17:54 CST — faistos still unreachable (ssh timeout; since ~15:50, 2 h). No action.
- 2026-11-21 17:33 CST — faistos still unreachable (ssh timeout; since ~15:50). No action.
- 2026-11-21 17:15 CST — faistos still unreachable (ssh timeout; since ~15:50). No action.
- 2026-11-21 16:58 CST — faistos still unreachable (ssh timeout; since ~15:50). No action.
- 2026-11-21 16:38 CST — faistos still unreachable (ssh timeout; since ~15:50). No action.
- 2026-11-21 16:21 CST — faistos still unreachable (ssh timeout; since ~15:50). Jobs run detached. No action.
- 2026-11-21 16:02 CST — ssh to faistos timed out twice (the same intermittent block as 03:43-13:30 today). Jobs run
  detached (CMA-ES x2, WTM actmem retrain). No action; retry next wake-up.
- 2026-11-21 15:35 CST — CMA-ES gen 23 (WM mean 506, best 804) / gen 21 (WTM mean 425, best 721); generations now
  ~240-250 s (3 jobs share the machine) -> 150 gens ends ~00:30 CST. WTM actmem retrain just started. No action.
- 2026-11-21 15:35 CST — User: WTM memory must read the raw action, not E. Added memory_input config (W15), tests pass,
  started the WTM retrain (wtm_actmem, ~4 h). CMA-ES runs continue. Next: CMA-ES EVAL at gen 25; later CMA-ES for
  wtm_actmem.
- 2026-11-21 15:12 CST — CMA-ES gen 17 (WM mean 379, best 799) / gen 15 (WTM mean 260, best 576). Generations
  slowed to 180-240 s (shared machine). First EVAL at gen 25 ~15:45 CST. No action.
- 2026-11-21 14:52 CST — CMA-ES at generation 10 (WM: pop mean 266, best 705) / 9 (WTM: mean 200, best 631),
  ~140-150 s per generation. Both learning fast. First EVAL at generation 25 (~15:30 CST). No action.
- 2026-11-21 14:33 CST — CMA-ES runs healthy, generation 2 in progress for both. (Earlier entries stamped 14:35-14:40
  were written a few minutes ahead of the laptop clock.) No action.
- 2026-11-21 14:40 CST — CMA-ES generation 1 done for both (163 s / 166 s per generation; gen-1 best 42 / 13).
  Full 150 generations will take ~7 h (DONE ~21:40 CST). Next wake-ups: watch the EVAL lines every 25 generations.
- 2026-11-21 14:35 CST — User: use the paper's controller (linear + CMA-ES in the real env) for both, separately.
  Ported train.py/es.py (cmaes.py in both folders), 05 --method cmaes, 06 loads linear controllers; smoke-tested.
  Started both CMA-ES runs (~2.7 h). Next: watch generations; read Gate 3 (CMA-ES) ~17:30 CST.
- 2026-11-21 14:12 CST — Waiting for the user's decision (stop / allow changes beyond the paper / re-scope).
  Nothing running on faistos. No action.
- 2026-11-21 14:00 CST — Round 1 complete (3 PPO runs each): WM 566 sampled / 499 mean; WTM 459 / 132. WM ahead
  both ways; requirement not met with paper-only changes. Reported to the user; waiting for direction.
- 2026-11-21 ~13:50 CST — round1_seeds.sh running: 3 of 4 PPO trainings done, evaluations next (~10 min).
  WTM round-1 policy.pt with sampled actions: 402.3 +- 206.2 (WM round 1: 596.1). No action.
- 2026-11-21 13:35 CST — ssh back (machine never went down). WTM round 1 finished: 114 with mean actions (bad).
  Started its stochastic eval and 2 extra PPO seeds per algorithm on the round-1 models (both eval modes).
  Next: read all round-1 numbers; report Gate 3 after round 1 both ways.
- 2026-11-21 13:22 CST — faistos still unreachable (two ssh attempts timed out; down from here since 03:43, ~10 h).
  No action.
- 2026-11-21 12:06 CST — faistos still unreachable (ssh timed out; down from here since 03:43). No action.
- 2026-11-21 11:33 CST — faistos still unreachable (ssh timed out; down from here since 03:43, ~8 h). No action.
- 2026-11-21 08:30 CST — faistos still unreachable (ssh timed out; down since 03:43, ~5 h). No action.
- 2026-11-21 07:29 CST — faistos still unreachable (ssh timed out; down since 03:43, ~4 h). No action.
- 2026-11-21 06:28 CST — faistos still unreachable (ssh timed out; down since 03:43). No action.
- 2026-11-21 05:59 CST — faistos still unreachable (since 03:43). No action.
- 2026-11-21 05:08 CST — ssh attempt to faistos pending/timing out (unreachable since 03:43). No action.
- 2026-11-21 04:02 CST — faistos still unreachable (ssh timeout, no ping; laptop internet fine). Since 03:43.
  WTM round-1 chain should finish ~04:30 if the machine is up. No action; one attempt per wake-up.
- 2026-11-21 03:43 CST — ssh to faistos timed out (first attempt). WTM round-1 retrain was at step ~100/1000 at
  03:20; it runs detached. If ssh stays down: wait, do not diagnose (see BLOCKERS history: the Nov 21 reboot).
- 2026-11-21 03:20 CST (laptop clock) — WTM round-1 retrain at step 100/1000, healthy (5.9 min per 100 steps;
  DONE incl. finish_training + 05/06 near 04:30 CST). WM round 1 done (683 mean / 596 sampled). No action.
- 2026-11-21 03:50 CST — Stochastic evals of all 3 PPO seeds: WTM 560 vs WM 457 (mean actions: 352 vs 566). WM data
  round 1 DONE: 683 (mean actions). WTM round 1 retrain at step 100/1000 (~04:30 CST). Next: WTM round-1 result,
  evaluate it both ways, then report Gate 3 both ways and decide on Phase 2.
- 2026-11-21 03:30 CST — Stochastic (as-trained) evaluation reverses Gate 3: WTM 587 vs WM 381 (mean actions: 386 vs
  563). Running the same for PPO seeds s1/s2 of both. Round 1 chains still running (WTM retrain ~until 04:25).
- 2026-11-21 03:20 CST — User: start data round 1. Both round chains running (WM fast; WTM retrain ~1 h). Found that
  action sampling flips the ranking in the collection data; launched stochastic evaluations of both round-0 agents.
  Added --stochastic/--memory-file/--policy-file to 06. Next: read the stochastic evals; then the round-1 results.
- 2026-11-21 03:45 CST — Waiting for the user's go on data round 1 (asked 03:30). Nothing running. Results
  synced to the laptop. No action.
- 2026-11-21 03:25 CST — Temperature sweep done: WTM with resampling ~350 at any tau vs WM 566. User restricts
  fixes to the World Models paper's own changes. Wrote the iterative-training (data round) code. Next: user's go
  for data round 1 (both algorithms), else stop and report.
- 2026-11-21 03:00 CST — Noise check: WM 566 vs WTM 158 (3 runs each) -> real gap. Fresh-noise WTM dream (paper's
  resampling trick): 386. User: apply the World Models paper's changes. Added dream temperature; launched a sweep
  tau {0.5,1,1.5,2} x 2 seeds. Next: read the sweep, pick tau, decide if parity is reached.
- 2026-11-21 02:20 CST — All 5 controller trainings DONE but the chains had deadlocked (pgrep -f matched their own
  shell). Replaced by runs/logs/eval_chain.sh (PID 162868): 4 noise evals, then wait for the fresh-noise refit
  (PID 160374) -> 05 -> 06. First number: wm policy_s1 = 434.1 +- 208.3 (main run was 563.3): PPO noise is large.
- 2026-11-21 02:40 CST — User: WTM must match WM in the normal world (Gate 3) or it is not viable. Put Phase 2 on
  hold. Drift diag: no drift difference; only noise handling differs. Launched PPO noise seeds (2 per algo) and a
  fresh-noise WTM dream variant. First WTM Phase 2 look: repair cannot find SwapPedals from a parked car (design
  issue). Next: read the noise seeds + variant; pick the next fix.
- 2026-11-21 01:55 CST — Gate 3: WTM 273.9 +- 173.3 vs WM 563.3 +- 244.9 (100 real episodes each). WTM dream
  reward sane. Next: code the fair error measure + return-noise handling, rerun both Phase 2 sides, figures.
- 2026-11-21 01:50 CST — User accepted Gate 2. Started wtm 05 -> 06 chain (Gate 3). Next: read Gate 3; then apply
  the two recommendations (fair error measure, return-noise handling) BEFORE the wtm Phase 2 runs, rerun WM Phase 2
  with the same settings, then 08_figures (Gate 4).
- 2026-11-21 01:41 CST — No change: Gate 2 waiting for the user, nothing running on faistos. No action taken.
- 2026-11-21 00:32 CST — No change: Gate 2 waiting for the user, nothing running on faistos. No action taken.
- 2026-11-21 00:15 CST — WTM training DONE (held-out state 0.676, probe 0.757), reward refit DONE (epsilon_0 0.548).
  Gate 2 = WAITING FOR USER (probes 0.73 / 0.76 < 0.8). Nothing running. Next: user decision, then 05/06 wtm.
- 2026-11-20 23:55 CST — WTM at step 3900/4000; held-out state flat at 0.67 since the resume. Queued the reward
  refit to run right after DONE (refit_chain.sh). Next wake-up: read the final speed probe + epsilon_0 line and the
  refit log; decide Gate 2 (user has not answered on the 0.8 line); then 05/06 for wtm (Gate 3).
- 2026-11-20 23:32 CST — Resumed WTM at step 3400/4000, healthy (2.7 s/step). DONE expected ~00:10 CST.
  Nothing else to run.
- 2026-11-20 23:12 CST — Resumed WTM at step 3000/4000: held-out state 0.671 (0.663 at 2500; small bump after the
  Adam reset, as expected), 2.7 s/step. DONE expected ~00:10 CST. Nothing else to run.
- 2026-11-20 22:52 CST — Resumed WTM training running (3 min in, first progress line due at step 2600, ~5 min).
  Nothing else to run. Next: check it at the next wake-up; DONE expected ~00:25 CST, then the reward refit.
- 2026-11-20 22:50 CST — ssh back: faistos had a scheduled reboot at 00:04 UTC that killed the WTM training at step
  2900. Added --resume-step to 04_train_memory.py and resumed from the step-2500 checkpoint (~80 min + 10 min).
  Next wake-up: check it is running; at ~00:25 CST it should be DONE -> run the reward refit, then Gate 2 decision.
- 2026-11-20 22:45 CST — ssh to faistos still times out (one attempt; several queued wake-ups handled as one).
  Unreachable since 17:30 CST. WTM training should have finished near 19:05 CST but is unverified.
  Waiting for the user. Next wake-up: one attempt again, nothing else.
- 2026-11-20 17:50 CST — ssh to faistos still times out (one attempt, per BLOCKERS). Nothing checked or synced.
  Waiting for the user. Next wake-up: one attempt again, nothing else.
- 2026-11-20 17:30 CST — Could not reach faistos over ssh (port 22 timeout; ping works). Nothing checked or
  synced this wake-up. WTM training was healthy at 17:10 (step 2000). Next: retry ssh once; see BLOCKERS.
- 2026-11-20 17:10 CST — WTM at step ~2000/4000, healthy. Reward refit smoke test passed (dream reward -0.02/step).
  Nothing else to run. Next: when WTM prints DONE (~19:05 CST), run the reward refit as written above.
- 2026-11-20 17:00 CST — WTM at step 1600/4000, held-out state 0.70. Diagnosed the WTM dream reward on a checkpoint:
  inflated (+0.73/step). Wrote the fix (reward network trained on sampled z + real change) and a
  --refit-reward-only path so the 3.7 h training need not restart. Next: when WTM is DONE, run the reward refit.
- 2026-11-20 16:35 CST — WTM training at step 1300/4000, healthy (held-out state 0.81 -> 0.73). Smoke-tested the wtm
  side of 05/06/07 on a mid-training checkpoint: code runs end to end. Found that the WM and WTM held-out state
  errors are not comparable as defined, and a possibly inflated WTM dream reward. Next: wait for WTM (19:05 CST).
- 2026-11-20 16:20 CST — WM Phase 2 runs DONE for SwapPedals and WeakGas (numbers in PROGRESS). Wrote
  08_figures.py and drew WM-only test figures. Finding: PPO fine-tune noise alone moves the return by +-200.
  WTM training at step ~1000/4000 (ends ~19:05 CST). Next: nothing to run until the WTM finishes; then Gate 2,
  wtm controller + Gate 3, wtm Phase 2, figures (Gate 4).
- 2026-11-20 16:15 CST — Wrote adapt.py (WM fine-tune), the in-episode world switch, 07_adapt.py, held-out sets for
  both changes (20 tests pass). WM SwapPedals test ran end to end: pre-change policy gets -93; fine-tuning on 1
  transition destroyed the MDN-RNN, so fine-tuning now needs >= 5 transitions. Started the 2 WM Phase 2 runs.
  WTM training at step 900/4000. Next: write 08_figures.py; when WTM is DONE decide Gate 2 and run the wtm side.
- 2026-11-20 15:50 CST — WM retrain DONE (probe 0.731 again). WM PPO in dream + 100 real episodes: 563.3 +- 244.9,
  dream rewards now sane. Wrote repair.py (port of neotm.py PART 6, plus pair swaps) and test_wtm_repair (20 tests
  pass). WTM training at step ~500/4000. Next: write adapt.py, the env change helper, 07_adapt.py, 08_figures.py.
- 2026-11-20 15:25 CST — Wrote DreamEnv, PPO, real_env (both folders), policy.py, scripts 05 and 06 (17 tests pass).
  A WM PPO test run exposed a broken reward model in the dream (+2.2/step). Fixed reward-head training (sampled z)
  and off-field rewards (-0.1); archived old runs; restarted WTM (~3.7 h) and WM (~10 min) memory training.
  Next: check WM retrain, re-run WM PPO test + real evaluation, then write repair.py, adapt.py, 07, 08.
- 2026-11-20 15:15 CST — VAE DONE (held-out 21.64), encode DONE, MDN-RNN DONE (held-out 0.948, speed probe 0.731).
  Removed algorithms/common: each algorithm folder now has its own copies (user decision). Wrote wtm.py (ported
  from neotm.py), 2 WTM tests (17 tests pass), 03/04 scripts, normal-world data. WTM training started (~3.7 h).
  Next: write DreamEnv, PPO, repair.py, policy, adapt, scripts 05-08 while the WTM trains; then decide Gate 2.
- 2026-11-20 14:55 CST — User accepted Gate 1 (772.8) as PASS. Saved the paper's method to
  references/paper_method_notes.md; user added .claude/neotm.py. Wrote scripts/02_train_vae.py and started it on a
  faistos GPU (1.1 min/epoch). Next: check VAE DONE + look at vae_reconstructions.png, write 03_encode + data
  batches + 04_train_memory (wm), then read neotm.py and write wtm.py.
- 2026-11-20 14:50 CST — Collection DONE (1000 episodes, 707 MB). GPU PyTorch fixed. Wrote tests/test_port.py;
  12 tests pass. Gate 1 = 772.8 +- 72.2 (< 800): WAITING FOR USER. Diagnostic says the agent is slower in v3
  (87% of tiles in 1000 steps), most likely a rendering difference. Results copied to runs/ on the laptop.
  Next: wait for the user's decision on Gate 1; meanwhile only write code (02_train_vae, 03_encode, data batches).
- 2026-11-20 14:28 CST — Moved all running from obsidian to faistos on the user's request (80 cores, GPUs allowed).
  Deleted the obsidian copy. Built the venv on faistos, 8 tests pass. Started 01_collect seed 0 there (80 workers).
  Next: confirm collection DONE, reinstall torch cu126, write tests/test_port.py, run Gate 1, sync results back.
- 2026-11-20 14:20 CST — Setup. Wrote envs, WM modules, collect script, 2 test files. Moved all running to obsidian
  (venv built, 8 tests pass there). Started 01_collect seed 0 on obsidian (170/1000 after 2 min).
  Next: check collection is DONE, write tests/test_port.py, run Gate 1 on obsidian, write README + DEVIATIONS.
