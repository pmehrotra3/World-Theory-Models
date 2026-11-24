#!/bin/sh
# Wait for the WTM training (PID 81163) to exit, then run the reward refit only if it ended with DONE.
cd ~/world_theory_models
while kill -0 81163 2>/dev/null; do sleep 15; done
if grep -q "^\[.*\] DONE" runs/logs/04_train_memory_wtm_seed0.log; then
  cp runs/pilot/wtm/0/memory.pt runs/pilot/wtm/0/memory_before_reward_refit.pt
  .venv/bin/python scripts/04_train_memory.py --algo wtm --seed 0 --refit-reward-only > runs/logs/04_refit_reward_wtm_seed0.log 2>&1
else
  echo "training did not end with DONE; refit not started" > runs/logs/04_refit_reward_wtm_seed0.log
fi
