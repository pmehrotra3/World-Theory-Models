#!/bin/sh
# Data round 1 for one algorithm: $1 = algo (wm|wtm), $2 = run name, $3 = experiment config.
cd ~/world_theory_models
A=$1; R=$2; C=$3; D=runs/pilot/$R/0
cp $D/memory.pt $D/memory_round0.pt; cp $D/policy.pt $D/policy_round0.pt; cp $D/eval_CarRacingWM-v0.txt $D/eval_CarRacingWM-v0_round0.txt 2>/dev/null
.venv/bin/python scripts/01_collect.py --seed 0 --experiment-config $C --policy-run $R --policy-algo $A --round 1 --num-workers 20 > runs/logs/round1_01_$R.log 2>&1 || exit 1
.venv/bin/python scripts/03_encode.py --seed 0 --experiment-config $C --episodes-dir $D/episodes_round1 --output-name series_round1.npz > runs/logs/round1_03_$R.log 2>&1 || exit 1
.venv/bin/python scripts/04_train_memory.py --algo $A --seed 0 --run-name $R --experiment-config $C --extra-series $D/series_round1.npz --init-from $D/memory_round0.pt --num-steps 1000 > runs/logs/round1_04_$R.log 2>&1 || exit 1
.venv/bin/python scripts/05_train_controller.py --algo $A --seed 0 --run-name $R --experiment-config $C > runs/logs/round1_05_$R.log 2>&1 || exit 1
.venv/bin/python scripts/06_evaluate.py --algo $A --seed 0 --run-name $R --experiment-config $C --workers 40 > runs/logs/round1_06_$R.log 2>&1
