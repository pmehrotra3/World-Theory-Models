#!/bin/sh
# Gate 3 with the original controller: CMA-ES in the real env for one algorithm, then 100-episode evaluation.
# $1 = algo (wm|wtm), $2 = run name under runs/pilot, $3 = experiment config, $4 = workers.
cd ~/world_theory_models
.venv/bin/python scripts/05_train_controller.py --algo $1 --method cmaes --seed 0 --run-name $2 --experiment-config $3 --workers $4 > runs/logs/cmaes_05_$2.log 2>&1
.venv/bin/python scripts/06_evaluate.py --algo $1 --seed 0 --run-name $2 --experiment-config $3 --workers $4 > runs/logs/cmaes_06_$2.log 2>&1
