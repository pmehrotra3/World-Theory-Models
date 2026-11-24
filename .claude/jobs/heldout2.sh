#!/bin/bash
# Held-out episodes of the MASSIVE altered worlds (collect + encode) for one environment after the other. reacher waits
# for its redo. Log: heldout2.log; markers "<env> heldout2 done".
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2,3
P=.venv/bin/python
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  [ $e = reacher_easy ] && until grep -q "^data done" runs/logs/redo_reacher.log; do sleep 60; done
  for c in $($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))"); do
    [ -f runs/$e/shared/0/series_heldout_$c.npz ] && continue
    $P scripts/01_collect.py --env $e --num-workers 20 --heldout-change $c > runs/logs/$e/01_collect_heldout_$c.log 2>&1
    $P scripts/03_encode.py --env $e --heldout-change $c > runs/logs/$e/03_encode_heldout_$c.log 2>&1 || echo "FAILED heldout2 $e $c"
  done
  echo "$e heldout2 done $(date -u)"
done
echo "ALL DONE (heldout2)"
