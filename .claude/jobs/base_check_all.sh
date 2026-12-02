#!/bin/bash
# Runs on faistos: the normal-world base check (scripts/10_base_check.py) for every task with EVERY trained memory:
# World Models, the WTM, the five rivals (their trained memories staged from the CHTC training outputs) and, on hopper
# and walker, the multi-step and early-stopped memories. One process per task, all six at once, CPU cores 0-99 only.
# Usage (on faistos, from ~/world_theory_models):  bash .claude/jobs/base_check_all.sh [task ...]  (default: all six)
# Output: runs/<task>/base_check/Normal.csv and runs/<task>/base_check/base_check.log (ends with DONE or FAILED).
cd ~/world_theory_models
source .venv/bin/activate
# faistos renders MuJoCo with EGL (osmesa is not installed there).
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=2
# The least busy GPU at launch time.
export CUDA_VISIBLE_DEVICES=2
RIVALS="dreamer_style_normal:dreamer_style,tdmpc2_style_normal:tdmpc2_style,rim_style_normal:rim_style,dreamerv3_official_normal:dreamerv3_official,tdmpc2_official_normal:tdmpc2_official"
TASKS="$@"
if [ -z "$TASKS" ]; then
  TASKS="cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing"
fi
for TASK in $TASKS; do
  EXTRA="$RIVALS"
  POLICY="uniform"
  if [ "$TASK" = "walker_walk" ] || [ "$TASK" = "hopper_stand" ]; then
    EXTRA="$RIVALS,wtm_ms:world_theory_model,wm_ms:world_models,wtm_kb:world_theory_model"
  fi
  if [ "$TASK" = "carracing" ]; then
    # The car's matched episodes use the official data-collection controller, as its fair test does.
    POLICY="official"
  fi
  mkdir -p runs/$TASK/base_check
  nohup taskset -c 0-99 python scripts/10_base_check.py --env $TASK --workers 8 --extra-runs "$EXTRA" \
    --matched-policy $POLICY > runs/$TASK/base_check/base_check.log 2>&1 &
  echo "started $TASK pid $!"
done
