#!/bin/sh
# Smoke test of CMA-ES (tiny budget) for one algorithm: $1 = algo, $2 = run name under runs/smoke.
cd ~/world_theory_models
.venv/bin/python scripts/05_train_controller.py --algo $1 --method cmaes --seed 0 --run-name $2 --experiment-config configs/experiment_smoke.yaml --cmaes-config configs/world_models_smoke.yaml --workers 8 > runs/logs/smoke_05_cmaes_$1.log 2>&1
.venv/bin/python scripts/06_evaluate.py --algo $1 --seed 0 --run-name $2 --experiment-config configs/experiment_smoke.yaml --episodes 4 --workers 4 > runs/logs/smoke_06_cmaes_$1.log 2>&1
