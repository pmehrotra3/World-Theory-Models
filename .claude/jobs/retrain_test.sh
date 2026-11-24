#!/bin/bash
# Does a controller retrain better on a REPAIRED memory? Cheetah, SwapSides and DisableHalf: for World Models and the WTM,
# retraining in the real altered world (20 generations, sigma 0.05, 256 episodes per generation, evaluated on 64 episodes
# every 2 generations) starting from the normal-world controller, with the memory "original", after 1 episode (round_500)
# and after 5 episodes (round_2500). 16 workers, drawn on GPU 0. Log: retrain_test.log
cd ~/world_theory_models
export RENDER_DEVICES=3
P=.venv/bin/python; L=runs/logs/cheetah_run
for c in SwapSides DisableHalf; do
  for a in world_theory_model world_models; do
    for m in original r500 r2500; do
      opt=""; [ $m != original ] && { f=runs/cheetah_run/$a/0/phase2/$c/round_${m#r}/memory.pt; until [ -f $f ]; do sleep 120; done; opt="--memory-file $f"; }
      log=$L/05_retraintest_${a}_${c}_$m.log
      tail -n 1 $log 2>/dev/null | grep -q DONE && continue
      $P scripts/05_train_controller.py --env cheetah_run --algo $a --method cmaes --workers 16 --change $c --tag $m $opt --generations 20 --eval-every 2 --sigma 0.05 > $log 2>&1 || echo "FAILED $a $c $m"
      echo "$a $c $m $(grep -oE 'EVAL generation [0-9]+: mean solution on 64 episodes = [0-9.-]+' $log | sed 's/EVAL generation //;s/: mean solution on 64 episodes =/:/' | tr '\n' ' ')"
    done
  done
done
echo "ALL DONE (retrain_test) $(date -u)"
