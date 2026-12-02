#!/bin/bash
# Writes the job lists for the runs added after the main comparison, one task at a time:
#   baselines  adapt_jobs_baselines_<task>.txt: the five baselines (dreamer_style, tdmpc2_style, rim_style,
#              dreamerv3_official, tdmpc2_official), 10 worlds x 3 repeats, adapting by fine-tuning (no repair config)
#   kb         adapt_jobs_kb_<task>.txt: the early-stopping World Theory Model memory (run wtm_kb; hopper and walker),
#              10 worlds x 3 repeats, the main repair config
#   fair       fair_jobs_all_<task>.txt: one fair test per world over EVERY run of the task (the main three, the
#              baselines and, when its memory exists, wtm_kb), 3 repeats each, written into matched_normal (the fair
#              test re-scores the main runs too, which gives the same numbers, so one CSV per world holds everything)
# Usage: bash make_jobs_extra.sh <task> baselines|kb|fair
ENV=$1; KIND=$2
case $ENV in
  cheetah_run)  WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  walker_walk)  WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  hopper_stand) WORLDS="Swap02 Weak2 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity" ;;
  finger_spin)  WORLDS="Swap01 Weak1 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HugeDamping" ;;
  reacher_easy) WORLDS="Swap01 Weak1 Disable0 Flip0 HighDamping DisableHalf WeakAll SwapSides FlipAll HugeDamping" ;;
  carracing)    WORLDS="SwapPedals WeakGas NoBrake NoGas FlipSteer WeakSteer LowGrip SwapPedalsWeakSteer StuckRight StuckLeft AlwaysGas NoSteer" ;;
  *) echo "unknown task $ENV"; exit 1 ;;
esac
BASELINES="dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official"
IMAGE=../wtm-cpu.sif
if [ "$ENV" = "carracing" ]; then IMAGE=../wtm-car.sif; fi
case $KIND in
  baselines)
    A=adapt_jobs_baselines_$ENV.txt; rm -f $A
    for b in $BASELINES; do
      for c in $WORLDS; do
        for k in 0 1 2; do
          suffix=""; if [ $k -gt 0 ]; then suffix=_r$k; fi
          echo "$ENV, ${b}_normal$suffix, ${b}_normal, $b, $c, $k, -" >> $A
        done
      done
    done
    sed "s/adapt_jobs.txt/$A/; s#../wtm-cpu.sif#$IMAGE#" adapt.sub > adapt_baselines_$ENV.sub
    wc -l $A ;;
  kb)
    A=adapt_jobs_kb_$ENV.txt; rm -f $A
    for c in $WORLDS; do
      for k in 0 1 2; do
        suffix=""; if [ $k -gt 0 ]; then suffix=_r$k; fi
        echo "$ENV, wtm_kb$suffix, wtm_kb, world_theory_model, $c, $k, -" >> $A
      done
    done
    sed "s/adapt_jobs.txt/$A/; s#../wtm-cpu.sif#$IMAGE#" adapt.sub > adapt_kb_$ENV.sub
    wc -l $A ;;
  fair)
    F=fair_jobs_all_$ENV.txt; rm -f $F
    EXTRA=""
    for k in "" _r1 _r2; do
      EXTRA="$EXTRA;world_models_normal$k:world_models;world_theory_model_normal$k:world_theory_model;world_theory_model_normal_noknobs$k:world_theory_model"
      for b in $BASELINES; do EXTRA="$EXTRA;${b}_normal$k:$b"; done
      if [ -f ../inputs/run_${ENV}_wtm_kb.tar.gz ]; then EXTRA="$EXTRA;wtm_kb$k:world_theory_model"; fi
    done
    for c in $WORLDS; do echo "$ENV, $c, ${EXTRA#;}, matched_normal" >> $F; done
    sed "s/fair_jobs.txt/$F/; s#../wtm-cpu.sif#$IMAGE#" fair.sub > fair_all_$ENV.sub
    wc -l $F ;;
  *) echo "kind must be baselines, kb or fair"; exit 1 ;;
esac
