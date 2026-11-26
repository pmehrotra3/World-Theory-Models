#!/bin/bash
# Walker SwapHipKnee with the re-link repair tried first, for both World Theory Models. The adaptation chain (adapt2.sh)
# only does this for SwapSides, which is not a massive change on walker. Log: walker_relink.log.
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2,3
P=.venv/bin/python
run() { # $1 algo
  n=runs/logs/walker_walk/07_$1_SwapHipKneerelinkfirst.log
  for k in 1 2; do
    $P scripts/07_adapt.py --env walker_walk --algo $1 --change SwapHipKnee --relink-first > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "walker_walk $1 SwapHipKnee --relink-first adapted $(date -u)"; return; }
    echo "walker_walk $1 try $k FAILED $(date -u)"; sleep 120
  done
}
run world_theory_model & sleep 20
run world_theory_model_aux &
wait
echo "ALL DONE (walker_relink) $(date -u)"
