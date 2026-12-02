#!/bin/bash
# Runs ON FAISTOS: the filmstrips of the seven main CarRacing worlds from the redone adaptations (official random policy
# as exploration), each model after n = 0, 20 and 100, no error rows. Needs the round memories under
# runs/carracing/<run>/0/phase2/<world>/ (staged from the cluster). Output: runs/carracing/figures_official/.
# Log: runs/logs/strips_car_official.log, ends with "ALL STRIPS DONE (strips_car_official)".
cd ~/world_theory_models
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
RUNS="world_models_normal:world_models,world_theory_model_normal:world_theory_model"
LABELS="World Models,World Theory Model"
COMMON="--episode 0 --start 120 --horizon 60 --every 10 --scale 4"
while read -r change push; do
  echo "== carracing $change push $push ($(date +%H:%M))"
  taskset -c 0-99 .venv/bin/python scripts/11_filmstrip.py --env carracing --change $change --n 20 --rounds 0,20,100 \
    --push "$push" $COMMON --runs "$RUNS" --labels "$LABELS" --out runs/carracing/figures_official || echo "FAILED $change"
done <<'LIST'
SwapPedals 1:1
NoGas 1:1
FlipSteer 0:1,1:1
StuckRight 1:1
StuckLeft 1:1
AlwaysGas 0:1
NoSteer 0:1,1:1
LIST
echo "ALL STRIPS DONE (strips_car_official)"
