#!/bin/bash
# Runs ON FAISTOS: the second half of the baseline smoke test on the CPU (the GPUs were full): the two official models'
# 20-step trainings, the official TD-MPC2 smoke adaptation, and the fair test over both smoke adaptations.
# Log: runs/logs/smoke_baselines2.log, ends with "ALL DONE (smoke_baselines2)".
cd ~/world_theory_models
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=""
PY=.venv/bin/python
for A in dreamerv3_official tdmpc2_official; do
  echo "== train $A on cpu ($(date +%H:%M:%S))"
  taskset -c 0-31 $PY scripts/04_train_memory.py --env cheetah_run --algo $A --run-name smoke_$A \
    --series series_normal1000.npz --num-steps 20 --eval-every 10 --keep-best 2>&1 | grep "held-out\|SPEED\|saved\|DONE\|FAILED\|Error\|error" | tail -n 6
done
echo "== adapt tdmpc2_official ($(date +%H:%M:%S))"
taskset -c 0-31 $PY scripts/07_adapt.py --env cheetah_run --algo tdmpc2_official --run-name smoke_tdmpc2_official --change Swap03 \
  --experiment-config .claude/jobs/experiment_smoke_cheetah_run.yaml --skip-returns 2>&1 | grep "ROUND\|DONE\|FAILED\|Error\|error" | tail -n 8
echo "== fair test ($(date +%H:%M:%S))"
taskset -c 0-31 $PY scripts/08_fair_test.py --env cheetah_run --change Swap03 --workers 8 \
  --extra-runs smoke_dreamer_style:dreamer_style,smoke_tdmpc2_official:tdmpc2_official --output-folder smoke_baselines 2>&1 | tail -n 2
grep "smoke\|algo" runs/cheetah_run/smoke_baselines/Swap03.csv 2>/dev/null | cut -d, -f1-6
echo "ALL DONE (smoke_baselines2)"
