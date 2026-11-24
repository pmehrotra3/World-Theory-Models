#!/bin/sh
# The final pilot chain (user deadline 2026-11-23 afternoon). Runs unattended on faistos after the [z, a] WTM's
# CMA-ES job (PID given as $1) has finished. Steps:
#   A. changed-environment check: the three Phase 1 agents in all 8 changed envs, no adaptation (100 episodes each)
#   B. Phase 2 (repair rounds) for WM (wm_cmaes) and the [z, a] WTM (wtm_actmem) on SwapPedals and WeakGas,
#      plus the WTM with re-link first on SwapPedals
#   C. figures
#   D. error bars: a second CMA-ES seed for WM and the [z, a] WTM (long; last)
cd ~/world_theory_models
C=configs/experiment_pilot.yaml
while kill -0 $1 2>/dev/null; do sleep 30; done
echo "chain start $(date -u)"
# A
for env in SwapPedals WeakGas NoBrake NoGas FlipSteer WeakSteer LowGrip SwapPedalsWeakSteer; do
  .venv/bin/python scripts/06_evaluate.py --algo wm  --seed 0 --run-name wm_cmaes   --env-id CarRacingWM-$env-v0 --workers 80 > runs/logs/sweep_wm_cmaes_$env.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_actmem --env-id CarRacingWM-$env-v0 --workers 80 > runs/logs/sweep_wtm_actmem_$env.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_cmaes  --env-id CarRacingWM-$env-v0 --workers 80 > runs/logs/sweep_wtm_cmaes_$env.log 2>&1
done
echo "sweep done $(date -u)"
# B (two at a time, 40 eval workers each)
.venv/bin/python scripts/07_adapt.py --algo wm  --seed 0 --run-name wm_cmaes   --change SwapPedals > runs/logs/final_07_wm_cmaes_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change SwapPedals > runs/logs/final_07_wtm_actmem_SwapPedals.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wm  --seed 0 --run-name wm_cmaes   --change WeakGas > runs/logs/final_07_wm_cmaes_WeakGas.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change WeakGas > runs/logs/final_07_wtm_actmem_WeakGas.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change SwapPedals --relink-first > runs/logs/final_07_wtm_actmem_SwapPedals_relink_first.log 2>&1
echo "phase2 done $(date -u)"
# C
.venv/bin/python scripts/08_figures.py --wm-run wm_cmaes --wtm-run wtm_actmem > runs/logs/final_08_figures.log 2>&1
echo "figures done $(date -u)"
# D
mkdir -p runs/pilot/wm_cmaes_s1/0 runs/pilot/wtm_actmem_s1/0
cp runs/pilot/wm_cmaes/0/memory.pt runs/pilot/wm_cmaes_s1/0/memory.pt
cp runs/pilot/wtm_actmem/0/memory.pt runs/pilot/wtm_actmem_s1/0/memory.pt
.venv/bin/python scripts/05_train_controller.py --algo wm  --method cmaes --seed 0 --run-name wm_cmaes_s1   --cma-seed 1 --workers 40 > runs/logs/cmaes_05_wm_cmaes_s1.log 2>&1 &
.venv/bin/python scripts/05_train_controller.py --algo wtm --method cmaes --seed 0 --run-name wtm_actmem_s1 --cma-seed 1 --workers 40 > runs/logs/cmaes_05_wtm_actmem_s1.log 2>&1 &
wait
.venv/bin/python scripts/06_evaluate.py --algo wm  --seed 0 --run-name wm_cmaes_s1   --workers 80 > runs/logs/cmaes_06_wm_cmaes_s1.log 2>&1
.venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_actmem_s1 --workers 80 > runs/logs/cmaes_06_wtm_actmem_s1.log 2>&1
echo "ALL DONE $(date -u)"
