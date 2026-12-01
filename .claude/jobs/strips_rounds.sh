#!/bin/bash
# Runs ON FAISTOS: the filmstrips for the results page, one strip per world for EVERY task and world, each model shown
# after n = 0, 20 and 500 transitions (CarRacing: 0, 20, 100), no error rows (the user's request of 1 December). Same
# episode (0), same start frame (120), 60 steps, every tenth frame, 4x size. The pushed command is the changed motor
# (all motors for the massive and background changes). Output: runs/<task>/figures_rounds/.
# Log: runs/logs/strips_rounds.log. Needs the adapted memories of rounds 0/20/500 under runs/<task>/<run>/0/phase2/.
cd ~/world_theory_models
export MUJOCO_GL=egl
RUNS="world_models_normal:world_models,world_theory_model_normal:world_theory_model"
LABELS="World Models,World Theory Model"
COMMON="--episode 0 --start 120 --horizon 60 --every 10 --scale 4"
ALL6="0:1,1:1,2:1,3:1,4:1,5:1"
ALL4="0:1,1:1,2:1,3:1"
ALL2="0:1,1:1"
# task change push rounds
while read -r task change push rounds; do
  push=${push//ALL6/$ALL6}; push=${push//ALL4/$ALL4}; push=${push//ALL2/$ALL2}
  echo "== $task $change push $push rounds $rounds  ($(date +%H:%M))"
  taskset -c 0-99 .venv/bin/python scripts/11_filmstrip.py --env $task --change $change --n 20 --rounds $rounds \
    --push "$push" $COMMON --runs "$RUNS" --labels "$LABELS" --out runs/$task/figures_rounds || echo "FAILED $task $change"
done <<'LIST'
cheetah_run Swap03 0:1 0,20,500
cheetah_run Weak3 3:1 0,20,500
cheetah_run Disable0 0:1 0,20,500
cheetah_run Flip0 0:1 0,20,500
cheetah_run LowFriction ALL6 0,20,500
cheetah_run DisableHalf ALL6 0,20,500
cheetah_run WeakAll ALL6 0,20,500
cheetah_run SwapSides ALL6 0,20,500
cheetah_run FlipAll ALL6 0,20,500
cheetah_run HeavyGravity ALL6 0,20,500
walker_walk Swap03 0:1 0,20,500
walker_walk Weak3 3:1 0,20,500
walker_walk Disable0 0:1 0,20,500
walker_walk Flip0 0:1 0,20,500
walker_walk LowFriction ALL6 0,20,500
walker_walk DisableHalf ALL6 0,20,500
walker_walk WeakAll ALL6 0,20,500
walker_walk SwapSides ALL6 0,20,500
walker_walk FlipAll ALL6 0,20,500
walker_walk HeavyGravity ALL6 0,20,500
hopper_stand Swap02 0:1 0,20,500
hopper_stand Weak2 2:1 0,20,500
hopper_stand Disable0 0:1 0,20,500
hopper_stand Flip0 0:1 0,20,500
hopper_stand LowFriction ALL4 0,20,500
hopper_stand DisableHalf ALL4 0,20,500
hopper_stand WeakAll ALL4 0,20,500
hopper_stand SwapSides ALL4 0,20,500
hopper_stand FlipAll ALL4 0,20,500
hopper_stand HeavyGravity ALL4 0,20,500
finger_spin Swap01 0:1 0,20,500
finger_spin Weak1 1:1 0,20,500
finger_spin Disable0 0:1 0,20,500
finger_spin Flip0 0:1 0,20,500
finger_spin LowFriction ALL2 0,20,500
finger_spin DisableHalf ALL2 0,20,500
finger_spin WeakAll ALL2 0,20,500
finger_spin SwapSides ALL2 0,20,500
finger_spin FlipAll ALL2 0,20,500
finger_spin HugeDamping ALL2 0,20,500
reacher_easy Swap01 0:1 0,20,500
reacher_easy Weak1 1:1 0,20,500
reacher_easy Disable0 0:1 0,20,500
reacher_easy Flip0 0:1 0,20,500
reacher_easy HighDamping ALL2 0,20,500
reacher_easy DisableHalf ALL2 0,20,500
reacher_easy WeakAll ALL2 0,20,500
reacher_easy SwapSides ALL2 0,20,500
reacher_easy FlipAll ALL2 0,20,500
reacher_easy HugeDamping ALL2 0,20,500
carracing SwapPedals 1:1 0,20,100
carracing WeakGas 1:1 0,20,100
carracing NoBrake 1:1,2:1 0,20,100
carracing NoGas 1:1 0,20,100
carracing FlipSteer 0:1,1:1 0,20,100
carracing WeakSteer 0:1,1:1 0,20,100
carracing LowGrip 0:1,1:1 0,20,100
carracing SwapPedalsWeakSteer 0:1,1:1 0,20,100
LIST
echo "ALL STRIPS DONE (strips_rounds)"
