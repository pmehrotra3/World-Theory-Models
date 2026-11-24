#!/bin/sh
cd ~/world_theory_models
for k in 1 2; do .venv/bin/python scripts/06_evaluate.py --algo wm --policy-seed $k --seed 0 > runs/logs/06_wm_s$k.log 2>&1; done
for k in 1 2; do .venv/bin/python scripts/06_evaluate.py --algo wtm --policy-seed $k --seed 0 > runs/logs/06_wtm_s$k.log 2>&1; done
while kill -0 160374 2>/dev/null; do sleep 15; done
C=configs/experiment_pilot_wtm_fresh_noise.yaml
.venv/bin/python scripts/05_train_controller.py --algo wtm --seed 0 --run-name wtm_fresh_noise --experiment-config $C > runs/logs/05_wtm_fresh_noise.log 2>&1
.venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_fresh_noise --experiment-config $C > runs/logs/06_wtm_fresh_noise.log 2>&1
