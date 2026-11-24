#!/bin/bash
# Adaptation stage (4 jobs at once, 8 evaluation workers each): per environment, when an algorithm's controller is done,
# 07_adapt for every altered world, and for the WTMs the swap also with the re-link edit first. Then the figures.
# Log: adapt_chain.log
cd ~/world_theory_models
export RENDER_DEVICES=${RENDER_DEVICES:-0,1,2}
P=.venv/bin/python
run() { # $1 env $2 algo $3 change $4 extra
  n=runs/logs/$1/07_$2_$3$(echo "$4" | tr -d ' -').log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $1 --algo $2 --change $3 $4 > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "$1 $2 $3 $4 adapted $(date -u)"; return; }
    echo "$1 $2 $3 $4 try $k FAILED $(date -u)"; sleep 120
  done
}
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
  for a in world_models world_theory_model world_theory_model_aux; do
    until grep -q "^$e $a controller done" runs/logs/controller_chain.log 2>/dev/null; do grep -q "ALL DONE (controllers)" runs/logs/controller_chain.log 2>/dev/null && break; sleep 60; done
    grep -q "^$e $a controller done" runs/logs/controller_chain.log || { echo "$e $a has no controller, skipped"; continue; }
    for c in $changes; do
      while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 20; done
      run $e $a $c "" & sleep 20
      case "$a-$c" in world_theory*-Swap*) while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 20; done; run $e $a $c "--relink-first" & sleep 20;; esac
    done
  done
  wait
  $P scripts/08_figures.py --env $e > runs/logs/$e/08_figures.log 2>&1 || echo "FAILED 08 $e"
  echo "$e adaptation done $(date -u)"
done
echo "ALL DONE (adaptation) $(date -u)"
