#!/bin/bash
# Cheetah search, step 2: the two winners of step 1 (normal-world error only): WTM with 8-number settings and World Models
# with 10 mixture parts. Controllers (one at a time, 60 workers), scores in the normal and the 5 massive worlds, then
# adaptation (after cheetah_v2 has ended) and the fair test of these runs. Log runs/logs/sweep2.log, end "ALL DONE (sweep2)".
cd ~/world_theory_models
# Render only on GPUs with memory to spare (EGL device 1 = physical GPU 2 was full and broke rendering on 2026-11-26).
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
ctrl() { # $1 algo $2 run
  for k in 1 2; do
    $P scripts/05_train_controller.py --env $E --algo $1 --run-name $2 --workers 60 > $L/05_$2.log 2>&1
    tail -n 1 $L/05_$2.log | grep -q DONE && { echo "$2 controller done $(date -u)"; break; }
    echo "$2 controller try $k FAILED $(date -u)"; tail -n 3 $L/05_$2.log; sleep 120
  done
  $P scripts/06_evaluate.py --env $E --algo $1 --run-name $2 --workers 16 > $L/06_$2.log 2>&1 || echo "FAILED 06 $2"
  for c in DisableHalf WeakAll SwapSides FlipAll HeavyGravity; do
    $P scripts/06_evaluate.py --env $E --algo $1 --run-name $2 --workers 16 --env-id CheetahRunWM-$c-v0 > $L/06_$2_$c.log 2>&1 || echo "FAILED 06 $2 $c"
  done
  echo "$2 evaluated $(date -u)"
}
ctrl world_theory_model world_theory_model_theta8
ctrl world_models world_models_mix10
until grep -q "ALL DONE (cheetah_v2)" runs/logs/cheetah_v2.log; do sleep 120; done
run() { # $1 algo $2 run $3 change $4 extra
  n=$L/07_$2_$3$(echo "$4" | tr -d ' -').log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $E --algo $1 --run-name $2 --change $3 $4 > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "$2 $3 $4 adapted $(date -u)"; return; }
    echo "$2 $3 $4 try $k FAILED $(date -u)"; tail -n 3 $n; sleep 60
  done
}
for c in DisableHalf WeakAll SwapSides FlipAll HeavyGravity; do
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done; run world_models world_models_mix10 $c "" & sleep 20
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done; run world_theory_model world_theory_model_theta8 $c "" & sleep 20
done
while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done; run world_theory_model world_theory_model_theta8 SwapSides "--relink-first" &
wait
for c in DisableHalf WeakAll SwapSides FlipAll HeavyGravity; do
  $P scripts/11_matched_heldout.py --env $E --change $c --workers 10 --extra-runs world_models_mix10:world_models,world_theory_model_theta8:world_theory_model > $L/11_$c.log 2>&1 && echo "$c matched done $(date -u)" || echo "FAILED 11 $c"
done
echo "ALL DONE (sweep2) $(date -u)"
