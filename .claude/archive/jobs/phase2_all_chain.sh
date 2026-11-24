#!/bin/sh
# Corrected Phase 2 (W21 held-out acceptance, W22 fixed controller) for World Models and EVERY WTM version,
# then the figures with all versions on one plot, then the stronger-head variant wtm_aux2 (CMA-ES + eval +
# Phase 2 + figures again). It replaces the rest of errorbar_chain.sh, which is stopped before this starts.
# $1 $2 = PIDs of the two running error-bar CMA-ES seeds (wm_cmaes_s1, wtm_aux_s1): wait for them, then run
# their 100-episode evals first (80 workers), so the error bars are not lost.
cd ~/world_theory_models
while kill -0 $1 2>/dev/null || kill -0 $2 2>/dev/null; do sleep 60; done
echo "seeds done $(date -u)"
# (Each eval is skipped if its result file already exists, so the chain can be restarted.)
[ -f runs/pilot/wm_cmaes_s1/0/eval_CarRacingWM-v0.txt ] || .venv/bin/python scripts/06_evaluate.py --algo wm  --seed 0 --run-name wm_cmaes_s1 --workers 80 > runs/logs/cmaes_06_wm_cmaes_s1.log 2>&1
[ -f runs/pilot/wtm_aux_s1/0/eval_CarRacingWM-v0.txt ]  || .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name wtm_aux_s1  --workers 80 > runs/logs/cmaes_06_wtm_aux_s1.log 2>&1
echo "error bars done $(date -u)"
# Keep the first Phase 2 pass (buffer-only acceptance, dream controller adaptation): rename, never delete.
for r in wm_cmaes wtm_cmaes wtm_actmem wtm_aux; do
  if [ -d runs/pilot/$r/0/phase2 ] && [ ! -d runs/pilot/$r/0/phase2_v1_dream_adapt ]; then
    mv runs/pilot/$r/0/phase2 runs/pilot/$r/0/phase2_v1_dream_adapt
  fi
done
echo "phase2 all start $(date -u)"
# Two Phase 2 jobs at a time: 40 real-evaluation workers each = 80 cores.
.venv/bin/python scripts/07_adapt.py --algo wm --seed 0 --run-name wm_cmaes --change SwapPedals > runs/logs/phase2_07_wm_cmaes_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wm --seed 0 --run-name wm_cmaes --change WeakGas > runs/logs/phase2_07_wm_cmaes_WeakGas.log 2>&1 &
wait
echo "phase2 wm_cmaes done $(date -u)"
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_cmaes --change SwapPedals > runs/logs/phase2_07_wtm_cmaes_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_cmaes --change WeakGas > runs/logs/phase2_07_wtm_cmaes_WeakGas.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_cmaes --change SwapPedals --relink-first > runs/logs/phase2_07_wtm_cmaes_SwapPedals_relink_first.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change SwapPedals > runs/logs/phase2_07_wtm_actmem_SwapPedals.log 2>&1 &
wait
echo "phase2 wtm_cmaes done $(date -u)"
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change WeakGas > runs/logs/phase2_07_wtm_actmem_WeakGas.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_actmem --change SwapPedals --relink-first > runs/logs/phase2_07_wtm_actmem_SwapPedals_relink_first.log 2>&1 &
wait
echo "phase2 wtm_actmem done $(date -u)"
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change SwapPedals > runs/logs/phase2_07_wtm_aux_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change WeakGas > runs/logs/phase2_07_wtm_aux_WeakGas.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux --change SwapPedals --relink-first > runs/logs/phase2_07_wtm_aux_SwapPedals_relink_first.log 2>&1
echo "phase2 wtm_aux done $(date -u)"
# Figures: World Models against the three WTM versions (labels must not contain commas).
.venv/bin/python scripts/08_figures.py --wm-run wm_cmaes --wtm-runs "wtm_cmaes=WTM [z E],wtm_actmem=WTM [z a],wtm_aux=WTM [z a] + aux head" > runs/logs/phase2_08_figures_all.log 2>&1
echo "figures (3 WTM versions) done $(date -u)"
# The stronger-head variant: CMA-ES controller (80 workers) + 100-episode eval, then its Phase 2.
scripts/jobs/run_cmaes.sh wtm wtm_aux2 configs/experiment_pilot.yaml 80
echo "aux2 cmaes done $(date -u)"
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux2 --change SwapPedals > runs/logs/phase2_07_wtm_aux2_SwapPedals.log 2>&1 &
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux2 --change WeakGas > runs/logs/phase2_07_wtm_aux2_WeakGas.log 2>&1 &
wait
.venv/bin/python scripts/07_adapt.py --algo wtm --seed 0 --run-name wtm_aux2 --change SwapPedals --relink-first > runs/logs/phase2_07_wtm_aux2_SwapPedals_relink_first.log 2>&1
# Figures again, now with four WTM versions.
.venv/bin/python scripts/08_figures.py --wm-run wm_cmaes --wtm-runs "wtm_cmaes=WTM [z E],wtm_actmem=WTM [z a],wtm_aux=WTM [z a] + aux head,wtm_aux2=WTM [z a] + strong aux head" > runs/logs/phase2_08_figures_all4.log 2>&1
echo "ALL DONE (phase2 all) $(date -u)"
