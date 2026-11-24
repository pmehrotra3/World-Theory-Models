#!/bin/sh
# One chain = a list of "run_name config policy_seed" jobs, run one after another (05 on a GPU, 06 with 40 workers).
cd ~/world_theory_models
while read name cfg k; do
  .venv/bin/python scripts/05_train_controller.py --algo wtm --seed 0 --run-name $name --policy-seed $k --experiment-config $cfg > runs/logs/05_${name}_s$k.log 2>&1
  .venv/bin/python scripts/06_evaluate.py --algo wtm --seed 0 --run-name $name --policy-seed $k --workers 40 --experiment-config $cfg > runs/logs/06_${name}_s$k.log 2>&1
done
