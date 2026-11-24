#!/bin/bash
# Adaptation ONLY in the massive altered worlds (3 jobs at once, 8 evaluation workers each), then figures and the matched
# retest (10 workers). Log: adapt2.log.
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2,3
P=.venv/bin/python
run() { # $1 env $2 algo $3 change $4 extra
  n=runs/logs/$1/07_$2_$3$(echo "$4" | tr -d ' -').log
  until [ -f runs/$1/shared/0/series_heldout_$3.npz ]; do grep -q "ALL DONE (heldout2)" runs/logs/heldout2.log && { echo "FAILED $1 $3 has no held-out set"; return; }; sleep 60; done
  for k in 1 2; do
    $P scripts/07_adapt.py --env $1 --algo $2 --change $3 $4 > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "$1 $2 $3 $4 adapted $(date -u)"; return; }
    echo "$1 $2 $3 $4 try $k FAILED $(date -u)"; sleep 120
  done
}
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
  for a in world_models world_theory_model world_theory_model_aux; do
    until grep -q "^$e $a controller2 done" runs/logs/controller2.log; do grep -q "ALL CONTROLLERS DONE" runs/logs/controller2.log && break; sleep 60; done
    grep -q "^$e $a controller2 done" runs/logs/controller2.log || { echo "$e $a has no controller, skipped"; continue; }
    for c in $changes; do
      while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done
      run $e $a $c "" & sleep 20
      if [ $c = SwapSides ] && [ $a != world_models ]; then while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done; run $e $a $c "--relink-first" & sleep 20; fi
    done
  done
  wait
  $P scripts/08_figures.py --env $e > runs/logs/$e/08_figures.log 2>&1 || echo "FAILED 08 $e"
  for c in $changes; do for k in 1 2 3; do $P scripts/11_matched_heldout.py --env $e --change $c --workers 10 > runs/logs/$e/11_$c.log 2>&1 && break; sleep 60; done; done
  echo "$e adaptation2 done $(date -u)"
done
echo "ALL DONE (adapt2) $(date -u)"
