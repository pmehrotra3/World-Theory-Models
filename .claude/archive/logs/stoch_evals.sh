#!/bin/sh
cd ~/world_theory_models
F=configs/experiment_pilot_wtm_fresh_noise.yaml
for k in 1 2; do
  [ -f runs/logs/06_wm_s${k}_stochastic.log ] && grep -q "EVAL RESULT" runs/logs/06_wm_s${k}_stochastic.log || .venv/bin/python scripts/06_evaluate.py --algo wm --seed 0 --stochastic --memory-file memory_round0.pt --policy-file policy_s$k.pt --workers 40 > runs/logs/06_wm_s${k}_stochastic.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_fresh_noise --experiment-config $F --stochastic --memory-file memory_round0.pt --policy-file policy_s$k.pt --workers 40 > runs/logs/06_wtm_fresh_s${k}_stochastic.log 2>&1
done
