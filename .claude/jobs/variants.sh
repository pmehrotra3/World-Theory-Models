#!/bin/bash
# Cheetah memory variants, trained from scratch like the originals: A = 10-step loss (World Models, WTM, WTM aux),
# B = direct prediction (WTM, WTM aux). Started 90 s apart on the GPU with the most free memory. Log: variants.log
cd ~/world_theory_models
P=.venv/bin/python; L=runs/logs/cheetah_run
train() { # $1 algo, $2 variant, $3 option
  for k in 1 2 3; do
    $P scripts/04_train_memory.py --env cheetah_run --algo $1 --run-name $1_$2 $3 configs/cheetah_run/$2/$1.yaml > $L/04_train_memory_$1_$2.log 2>&1
    tail -n 1 $L/04_train_memory_$1_$2.log | grep -q DONE && { echo "$1_$2 memory done $(date -u)"; return; }
    echo "$1_$2 try $k FAILED $(date -u)"; sleep 200
  done
}
train world_models rollout --wm-config & sleep 90
train world_theory_model rollout --wtm-config & sleep 90
train world_theory_model_aux rollout --wtm-config & sleep 90
train world_theory_model direct --wtm-config & sleep 90
train world_theory_model_aux direct --wtm-config &
wait
echo "ALL DONE (variants) $(date -u)"
