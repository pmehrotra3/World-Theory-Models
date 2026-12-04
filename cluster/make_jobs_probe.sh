#!/bin/bash
# Writes the job list and submit file of the probe jobs (scripts/14_motion_score.py + the strips with the VAE
# reconstruction row) for one task: one job per world, over the World Models and WTM runs with their 3 repeats (hopper
# and walker also the multi-step memories). The held command of each strip is the changed motor (all motors for the
# massive and background changes), the same as .claude/jobs/strips_rounds.sh.
# Lists inside a column use ";" instead of "," (a comma would split the submit file's queue line); run_probe.sh turns them back.
# Usage: bash make_jobs_probe.sh <env>      (then: condor_submit probe_<env>.sub)
ENV=$1
ALL6="0:1;1:1;2:1;3:1;4:1;5:1"; ALL4="0:1;1:1;2:1;3:1"; ALL2="0:1;1:1"
# world  push  (one line per world)
case $ENV in
  cheetah_run)  LIST="Swap03 0:1
Weak3 3:1
Disable0 0:1
Flip0 0:1
LowFriction $ALL6
DisableHalf $ALL6
WeakAll $ALL6
SwapSides $ALL6
FlipAll $ALL6
HeavyGravity $ALL6"; ROUNDS="0;20;500" ;;
  walker_walk)  LIST="Swap03 0:1
Weak3 3:1
Disable0 0:1
Flip0 0:1
LowFriction $ALL6
DisableHalf $ALL6
WeakAll $ALL6
SwapSides $ALL6
FlipAll $ALL6
HeavyGravity $ALL6"; ROUNDS="0;20;500" ;;
  hopper_stand) LIST="Swap02 0:1
Weak2 2:1
Disable0 0:1
Flip0 0:1
LowFriction $ALL4
DisableHalf $ALL4
WeakAll $ALL4
SwapSides $ALL4
FlipAll $ALL4
HeavyGravity $ALL4"; ROUNDS="0;20;500" ;;
  finger_spin)  LIST="Swap01 0:1
Weak1 1:1
Disable0 0:1
Flip0 0:1
LowFriction $ALL2
DisableHalf $ALL2
WeakAll $ALL2
SwapSides $ALL2
FlipAll $ALL2
HugeDamping $ALL2"; ROUNDS="0;20;500" ;;
  reacher_easy) LIST="Swap01 0:1
Weak1 1:1
Disable0 0:1
Flip0 0:1
HighDamping $ALL2
DisableHalf $ALL2
WeakAll $ALL2
SwapSides $ALL2
FlipAll $ALL2
HugeDamping $ALL2"; ROUNDS="0;20;500" ;;
  carracing)    LIST="SwapPedals 1:1
NoGas 1:1
FlipSteer 0:1;1:1
StuckRight 1:1
StuckLeft 1:1
AlwaysGas 0:1
NoSteer 0:1;1:1
WeakGas 1:1
NoBrake 1:1;2:1
WeakSteer 0:1;1:1
LowGrip 0:1;1:1
SwapPedalsWeakSteer 0:1;1:1"; ROUNDS="0;20;100" ;;
  *) echo "unknown task $ENV"; exit 1 ;;
esac
# The runs: the two main memories with their repeats; hopper and walker add the multi-step memories.
EXTRA=""
for k in "" _r1 _r2; do EXTRA="$EXTRA;world_models_normal$k:world_models;world_theory_model_normal$k:world_theory_model"; done
if [ "$ENV" = "hopper_stand" ] || [ "$ENV" = "walker_walk" ]; then
  for k in "" _r1 _r2; do EXTRA="$EXTRA;wm_ms$k:world_models;wtm_ms$k:world_theory_model"; done
fi
MORE="-"
if [ "$ENV" = "carracing" ]; then MORE="--matched-policy official"; fi
J=probe_jobs_$ENV.txt; rm -f $J
echo "$LIST" | while read -r change push; do
  echo "$ENV, $change, ${EXTRA#;}, $push, $ROUNDS, $MORE" >> $J
done
wc -l $J
sed "s/probe_jobs.txt/$J/" probe.sub > probe_$ENV.sub
if [ "$ENV" = "carracing" ]; then sed -i "s#../wtm-cpu.sif#../wtm-car.sif#" probe_$ENV.sub; fi
