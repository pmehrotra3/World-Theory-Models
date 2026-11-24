#!/bin/sh
# After the aux chain is done: (1) error bars = a second CMA-ES seed for World Models and the [z, a]+head WTM,
# 40 workers each; (2) then CMA-ES + eval for the stronger-head variant wtm_aux2 once its retrain (PID $1) is done.
cd ~/world_theory_models
while ! grep -q "ALL DONE (aux)" runs/logs/aux_chain.log 2>/dev/null; do sleep 60; done
echo "errorbar chain start $(date -u)"
mkdir -p runs/pilot/wm_cmaes_s1/0 runs/pilot/wtm_aux_s1/0
cp runs/pilot/wm_cmaes/0/memory.pt runs/pilot/wm_cmaes_s1/0/memory.pt
cp runs/pilot/wtm_aux/0/memory.pt runs/pilot/wtm_aux_s1/0/memory.pt
.venv/bin/python scripts/05_train_controller.py --algo wm  --method cmaes --seed 0 --run-name wm_cmaes_s1 --cma-seed 1 --workers 40 > runs/logs/cmaes_05_wm_cmaes_s1.log 2>&1 &
.venv/bin/python scripts/05_train_controller.py --algo wtm --method cmaes --seed 0 --run-name wtm_aux_s1  --cma-seed 1 --workers 40 > runs/logs/cmaes_05_wtm_aux_s1.log 2>&1 &
wait
.venv/bin/python scripts/06_evaluate.py --algo wm  --seed 0 --run-name wm_cmaes_s1 --workers 80 > runs/logs/cmaes_06_wm_cmaes_s1.log 2>&1
.venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_aux_s1  --workers 80 > runs/logs/cmaes_06_wtm_aux_s1.log 2>&1
echo "error bars done $(date -u)"
while kill -0 $1 2>/dev/null; do sleep 60; done
grep -q "^\[.*\] DONE" runs/logs/04_train_memory_wtm_aux2_seed0.log || { echo "wtm_aux2 retrain did not end with DONE"; exit 1; }
scripts/jobs/run_cmaes.sh wtm wtm_aux2 configs/experiment_pilot.yaml 80
echo "ALL DONE (errorbars + aux2) $(date -u)"
