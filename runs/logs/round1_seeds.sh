#!/bin/sh
# Extra PPO seeds on the round-1 memory models, evaluated both ways (mean and sampled actions).
cd ~/world_theory_models
F=configs/experiment_pilot_wtm_fresh_noise.yaml
for k in 1 2; do
  .venv/bin/python scripts/05_train_controller.py --algo wtm --seed 0 --run-name wtm_fresh_noise --policy-seed $k --experiment-config $F > runs/logs/round1_05_wtm_fresh_noise_s$k.log 2>&1
  .venv/bin/python scripts/05_train_controller.py --algo wm --seed 0 --policy-seed $k > runs/logs/round1_05_wm_s$k.log 2>&1
done
for k in 1 2; do
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_fresh_noise --policy-seed $k --experiment-config $F --workers 40 > runs/logs/round1_06_wtm_fresh_noise_s$k.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_fresh_noise --policy-seed $k --experiment-config $F --stochastic --workers 40 > runs/logs/round1_06_wtm_fresh_noise_s${k}_stochastic.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wm --seed 0 --policy-seed $k --workers 40 > runs/logs/round1_06_wm_s$k.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wm --seed 0 --policy-seed $k --stochastic --workers 40 > runs/logs/round1_06_wm_s${k}_stochastic.log 2>&1
done
