#!/bin/bash
# Controllers (60 workers), normal-world evaluation and evaluation in the MASSIVE altered worlds, per environment; then,
# after all of them, the retraining in SwapSides and DisableHalf. Finished trainings are skipped. $1 = PID of a 05 job
# (hopper, normal WTM) that was already running when this started. Log: controller2.log.
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2,3
P=.venv/bin/python
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  L=runs/logs/$e
  prefix=$($P -c "import yaml;print(yaml.safe_load(open('configs/$e/experiment.yaml'))['environment']['id_prefix'])")
  changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
  for a in world_models world_theory_model world_theory_model_aux; do
    until tail -1 $L/04_train_memory_$a.log 2>/dev/null | grep -q "DONE"; do
      [ $e = reacher_easy ] && { grep -q "redo finished" runs/logs/redo_reacher.log && break; } || { grep -q "ALL DONE (memory)" runs/logs/memory_chain.log && break; }
      sleep 60
    done
    tail -1 $L/04_train_memory_$a.log 2>/dev/null | grep -q "DONE" || { echo "$e $a has no memory, skipped"; continue; }
    if [ $e = hopper_stand ] && [ $a = world_theory_model ]; then while kill -0 $1 2>/dev/null; do sleep 30; done; fi
    tail -1 $L/05_$a.log 2>/dev/null | grep -q "DONE" || $P scripts/05_train_controller.py --env $e --algo $a --method cmaes --workers 60 > $L/05_$a.log 2>&1 || { echo "FAILED 05 $e $a"; continue; }
    R=runs/$e/$a/0
    [ -f $R/eval_$prefix-v0.txt ] || $P scripts/06_evaluate.py --env $e --algo $a --workers 16 > $L/06_$a.log 2>&1 || echo "FAILED 06 $e $a"
    for c in $changes; do
      [ -f $R/eval_$prefix-$c-v0.txt ] || $P scripts/06_evaluate.py --env $e --algo $a --workers 16 --env-id $prefix-$c-v0 > $L/06_${a}_$c.log 2>&1 || echo "FAILED 06 $e $a $c"
    done
    echo "$e $a controller2 done $(date -u)"
  done
done
echo "ALL CONTROLLERS DONE $(date -u)"
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  for a in world_models world_theory_model world_theory_model_aux; do
    for c in SwapSides DisableHalf; do
      [ -f runs/$e/$a/0/policy.pt ] || continue
      $P scripts/05_train_controller.py --env $e --algo $a --method cmaes --workers 60 --change $c --generations 10 --eval-every 2 --sigma 0.05 > runs/logs/$e/05_retrain_${a}_$c.log 2>&1 || echo "FAILED retrain $e $a $c"
    done
  done
  echo "$e retraining2 done $(date -u)"
done
echo "ALL DONE (controller2) $(date -u)"
