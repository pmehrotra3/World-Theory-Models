#!/bin/sh
# The [z, a] + auxiliary-MDN WTM (wtm_aux): after its memory retrain (PID $1) is DONE and the final chain has
# written its figures, stop the error-bar CMA-ES seeds (lower priority) and give wtm_aux the cores:
# CMA-ES (80 workers) -> 100-episode eval -> Phase 2 on both changes -> figures with wtm_aux -> ALL DONE.
cd ~/world_theory_models
while kill -0 $1 2>/dev/null; do sleep 30; done
grep -q "^\[.*\] DONE" runs/logs/04_train_memory_wtm_aux_seed0.log || { echo "wtm_aux retrain did not end with DONE"; exit 1; }
while ! grep -q "figures done" runs/logs/final_chain.log 2>/dev/null; do sleep 60; done
for p in $(pgrep -f "run-name wm_cmaes_s[1]") $(pgrep -f "run-name wtm_actmem_s[1]"); do kill $p; done
sleep 5
echo "aux chain start $(date -u)"
scripts/jobs/run_cmaes.sh wtm wtm_aux configs/experiment_pilot.yaml 80
echo "aux cmaes done $(date -u)"
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change SwapPedals > runs/logs/final_07_wtm_aux_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change WeakGas > runs/logs/final_07_wtm_aux_WeakGas.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change SwapPedals --relink-first > runs/logs/final_07_wtm_aux_SwapPedals_relink_first.log 2>&1
.venv/bin/python scripts/08_figures.py --wm-run wm_cmaes --wtm-run wtm_aux > runs/logs/final_08_figures_aux.log 2>&1
echo "ALL DONE (aux) $(date -u)"
