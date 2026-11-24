#!/bin/bash
# Fair retest (scripts/11_matched_heldout.py) of every saved adaptation round: per environment, after "<env> adaptation
# done" in adapt_chain.log. 10 workers. Log: matched_chain.log
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2
P=.venv/bin/python
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  until grep -q "^$e adaptation done" runs/logs/adapt_chain.log; do grep -q "ALL DONE (adaptation)" runs/logs/adapt_chain.log && break; sleep 120; done
  for c in $($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))"); do
    for k in 1 2 3; do $P scripts/11_matched_heldout.py --env $e --change $c --workers 10 > runs/logs/$e/11_$c.log 2>&1 && break; sleep 120; done
    tail -1 runs/logs/$e/11_$c.log | grep -q DONE && echo "$e $c retested $(date -u)" || echo "FAILED 11 $e $c"
  done
done
echo "ALL DONE (matched) $(date -u)"
