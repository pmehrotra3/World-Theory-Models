#!/bin/bash
# Controller stage (60 workers): per environment, when its three memories are done: CMA-ES + 100-episode evaluation in
# the normal world and in every altered world, for each algorithm; then retraining in two altered worlds.
# Log: controller_chain.log
cd ~/world_theory_models
export RENDER_DEVICES=${RENDER_DEVICES:-0,1,2}
P=.venv/bin/python
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  L=runs/logs/$e
  altered=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['environment']['evaluation_changes']))")
  for a in world_models world_theory_model world_theory_model_aux; do
    until tail -1 $L/04_train_memory_$a.log 2>/dev/null | grep -q "DONE"; do grep -q "ALL DONE (memory)" runs/logs/memory_chain.log 2>/dev/null && break; sleep 60; done
    tail -1 $L/04_train_memory_$a.log 2>/dev/null | grep -q "DONE" || { echo "$e $a has no memory, skipped"; continue; }
    tail -1 $L/05_$a.log 2>/dev/null | grep -q "DONE" || $P scripts/05_train_controller.py --env $e --algo $a --method cmaes --workers 60 > $L/05_$a.log 2>&1 || { echo "FAILED 05 $e $a"; continue; }
    $P scripts/06_evaluate.py --env $e --algo $a --workers 60 > $L/06_$a.log 2>&1 || echo "FAILED 06 $e $a"
    prefix=$($P -c "import yaml;print(yaml.safe_load(open('configs/$e/experiment.yaml'))['environment']['id_prefix'])")
    for c in $altered; do $P scripts/06_evaluate.py --env $e --algo $a --workers 60 --env-id $prefix-$c-v0 > $L/06_${a}_$c.log 2>&1 || echo "FAILED 06 $e $a $c"; done
    echo "$e $a controller done $(date -u)"
  done
  echo "$e controllers done $(date -u)"
  for a in world_models world_theory_model world_theory_model_aux; do
    for c in Disable0 $(echo $altered | tr ' ' '\n' | grep Swap); do
      $P scripts/05_train_controller.py --env $e --algo $a --method cmaes --workers 60 --change $c --generations 10 --eval-every 2 --sigma 0.05 > $L/05_retrain_${a}_$c.log 2>&1 || echo "FAILED retrain $e $a $c"
    done
  done
  echo "$e retraining done $(date -u)"
done
echo "ALL DONE (controllers) $(date -u)"
