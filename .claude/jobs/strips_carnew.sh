#!/bin/bash
# Runs ON FAISTOS: the filmstrips of the three new CarRacing worlds (StuckRight, AlwaysGas, NoSteer), each model after
# n = 0, 20 and 100 transitions, no error rows, same settings as strips_rounds.sh. Needs the round 0/20/100 memories of
# both main runs under runs/carracing/<run>/0/phase2/<world>/ (staged from the cluster) and the held-out episodes.
# Output: runs/carracing/figures_rounds/. Log: runs/logs/strips_carnew.log, ends with "ALL STRIPS DONE (strips_carnew)".
cd ~/world_theory_models
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
RUNS="world_models_normal:world_models,world_theory_model_normal:world_theory_model"
LABELS="World Models,World Theory Model"
COMMON="--episode 0 --start 120 --horizon 60 --every 10 --scale 4"
# world push: the stuck steering is shown with the gas pressed (so the car moves and turns), the stuck gas with the
# steering pressed (it accelerates whatever is asked), the dead steering with steering and gas pressed.
while read -r change push; do
  echo "== carracing $change push $push ($(date +%H:%M))"
  taskset -c 0-99 .venv/bin/python scripts/11_filmstrip.py --env carracing --change $change --n 20 --rounds 0,20,100 \
    --push "$push" $COMMON --runs "$RUNS" --labels "$LABELS" --out runs/carracing/figures_rounds || echo "FAILED $change"
done <<'LIST'
StuckRight 1:1
AlwaysGas 0:1
NoSteer 0:1,1:1
LIST
echo "ALL STRIPS DONE (strips_carnew)"
