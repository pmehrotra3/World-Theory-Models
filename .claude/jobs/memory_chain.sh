#!/bin/bash
# Memory stage: as soon as an environment's data is done, train its three memory models on the GPUs. At most 6 trainings
# run at once; they start 90 s apart so each picks the GPU with the most free memory. A failed training (for example a
# full GPU) is tried up to 3 times. Log: memory_chain.log
cd ~/world_theory_models
P=.venv/bin/python
train() { # $1 env, $2 algo
  for k in 1 2 3; do
    $P scripts/04_train_memory.py --env $1 --algo $2 > runs/logs/$1/04_train_memory_$2.log 2>&1
    tail -1 runs/logs/$1/04_train_memory_$2.log | grep -q "DONE" && { echo "$1 $2 memory done $(date -u)"; return; }
    cp runs/logs/$1/04_train_memory_$2.log runs/logs/$1/04_train_memory_$2.failed$k.log; echo "$1 $2 try $k FAILED $(date -u)"; sleep 300
  done
}
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  while ! grep -q "^$e data done" runs/logs/data_chain.log; do grep -q "ALL DONE (data)" runs/logs/data_chain.log && break; sleep 30; done
  grep -q "^$e data done" runs/logs/data_chain.log || { echo "$e has no data, skipped"; continue; }
  for a in world_models world_theory_model world_theory_model_aux; do
    grep -q "DONE" <(tail -1 runs/logs/$e/04_train_memory_$a.log 2>/dev/null) && continue
    while [ $(jobs -rp | wc -l) -ge 6 ]; do sleep 30; done
    train $e $a &
    sleep 90
  done
done
wait
echo "ALL DONE (memory) $(date -u)"
