#!/bin/bash
# Writes the job lists of the CHTC submit files for one task, strict setting (normal-world-only runs):
#   adapt_jobs.txt  10 worlds x 3 repeats x 3 runs: World Models, WTM with the motor knobs, WTM without (same memory,
#                   stages/world_theory_model_noknobs.yaml)
#   fair_jobs.txt   one fair test per world, all three runs with their repeats, into matched_<tag>
# Usage: bash make_jobs.sh <env> <tag>     (for example: bash make_jobs.sh cheetah_run normal)
ENV=$1; TAG=$2
# The 10 worlds of each task (5 one-motor, 5 massive); the motor numbers and the background change differ by task
# (hopper has 4 motors, finger and reacher 2; finger and reacher have no gravity world, reacher no friction world).
case $ENV in
  cheetah_run)  WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  walker_walk)  WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  hopper_stand) WORLDS="Swap02 Weak2 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  finger_spin)  WORLDS="Swap01 Weak1 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HugeDamping" ;;
  reacher_easy) WORLDS="Swap01 Weak1 Disable0 Flip0 HighDamping DisableHalf WeakAll SwapSides FlipAll HugeDamping" ;;
  carracing)    WORLDS="SwapPedals WeakGas NoBrake NoGas FlipSteer WeakSteer LowGrip SwapPedalsWeakSteer StuckRight StuckLeft AlwaysGas NoSteer" ;;
  *) echo "unknown task $ENV"; exit 1 ;;
esac
WM=world_models_$TAG; WTM=world_theory_model_$TAG; NOK=world_theory_model_${TAG}_noknobs
NOKCFG=configs/$ENV/stages/world_theory_model_noknobs.yaml
A=adapt_jobs_$ENV.txt; F=fair_jobs_$ENV.txt
rm -f $A $F
EXTRA=""
for c in $WORLDS; do
  for k in 0 1 2; do
    suffix=""; if [ $k -gt 0 ]; then suffix=_r$k; fi
    echo "$ENV, $WM$suffix, $WM, world_models, $c, $k, -" >> $A
    echo "$ENV, $WTM$suffix, $WTM, world_theory_model, $c, $k, -" >> $A
    echo "$ENV, $NOK$suffix, $WTM, world_theory_model, $c, $k, $NOKCFG" >> $A
  done
done
# The run list is written with ";" between runs (a comma would split the submit file's queue line); run_fair.sh turns it back.
for k in "" _r1 _r2; do EXTRA="$EXTRA;$WM$k:world_models;$WTM$k:world_theory_model;$NOK$k:world_theory_model"; done
for c in $WORLDS; do echo "$ENV, $c, ${EXTRA#;}, matched_$TAG" >> $F; done
wc -l $A $F
# The matching submit files (one pair per task).
sed "s/adapt_jobs.txt/$A/" adapt.sub > adapt_$ENV.sub
sed "s/fair_jobs.txt/$F/" fair.sub > fair_$ENV.sub
# The car task needs the image with Box2D.
if [ "$ENV" = "carracing" ]; then sed -i "s#../wtm-cpu.sif#../wtm-car.sif#" adapt_$ENV.sub fair_$ENV.sub; fi
