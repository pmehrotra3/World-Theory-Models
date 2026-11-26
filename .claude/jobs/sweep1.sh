#!/bin/bash
# Cheetah search, step 1: settings size of the WTM (theta 4 and 8, the main one has 2) and the number of mixture
# components of World Models (3 and 10, the main one has 5): the same number of new trials for each. Chosen by the
# normal-world prediction error only. Log: runs/logs/sweep1.log. End marker "ALL DONE (sweep1)".
cd ~/world_theory_models
P=.venv/bin/python; L=runs/logs/cheetah_run
train() { # $1 algo, $2 run name, $3 option, $4 config
  for k in 1 2; do
    $P scripts/04_train_memory.py --env cheetah_run --algo $1 --run-name $2 $3 $4 > $L/04_train_memory_$2.log 2>&1
    tail -n 1 $L/04_train_memory_$2.log | grep -q DONE && { echo "$2 memory done $(date -u)"; return; }
    echo "$2 try $k FAILED $(date -u)"; tail -n 3 $L/04_train_memory_$2.log; sleep 120
  done
}
train world_theory_model world_theory_model_theta4 --wtm-config configs/cheetah_run/sweep/world_theory_model_theta4.yaml & sleep 90
train world_theory_model world_theory_model_theta8 --wtm-config configs/cheetah_run/sweep/world_theory_model_theta8.yaml & sleep 90
train world_models world_models_mix3 --wm-config configs/cheetah_run/sweep/world_models_mix3.yaml & sleep 90
train world_models world_models_mix10 --wm-config configs/cheetah_run/sweep/world_models_mix10.yaml &
wait
$P .claude/jobs/sweep_errors.py > runs/logs/sweep1_errors.log 2>&1 && cat runs/logs/sweep1_errors.log
echo "ALL DONE (sweep1) $(date -u)"
