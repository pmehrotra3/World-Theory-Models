#!/bin/bash
# Runs ON FAISTOS: a smoke test of the five baselines through the real scripts, on cheetah: 20 training steps each
# (scripts/04_train_memory.py), one adaptation of the DreamerV3-style and the official TD-MPC2 model in Swap03 with the
# short smoke experiment config (scripts/07_adapt.py), and the fair test over them (scripts/08_fair_test.py).
# Log: runs/logs/smoke_baselines.log, ends with "ALL DONE (smoke_baselines)".
cd ~/world_theory_models
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0
PY=.venv/bin/python
for A in dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official; do
  echo "== train $A ($(date +%H:%M:%S))"
  taskset -c 0-15 $PY scripts/04_train_memory.py --env cheetah_run --algo $A --run-name smoke_$A \
    --series series_normal1000.npz --num-steps 20 --eval-every 10 --keep-best 2>&1 | grep "held-out\|SPEED\|saved\|DONE\|FAILED\|Error\|error" | tail -n 6
done
for A in dreamer_style tdmpc2_official; do
  echo "== adapt $A ($(date +%H:%M:%S))"
  taskset -c 0-15 $PY scripts/07_adapt.py --env cheetah_run --algo $A --run-name smoke_$A --change Swap03 \
    --experiment-config .claude/jobs/experiment_smoke_cheetah_run.yaml --skip-returns 2>&1 | grep "round\|fine-tune\|DONE\|FAILED\|Error\|error" | tail -n 12
done
echo "== fair test ($(date +%H:%M:%S))"
taskset -c 0-15 $PY scripts/08_fair_test.py --env cheetah_run --change Swap03 --workers 8 \
  --extra-runs smoke_dreamer_style:dreamer_style,smoke_tdmpc2_official:tdmpc2_official --output-folder smoke_baselines 2>&1 | tail -n 3
cat runs/cheetah_run/smoke_baselines/Swap03.csv 2>/dev/null | grep "smoke\|algo" | cut -d, -f1-6
echo "ALL DONE (smoke_baselines)"
