#!/bin/bash
# Writes the job lists for the runs added after the main comparison, one task at a time:
#   baselines  adapt_jobs_baselines_<task>.txt: the five baselines (dreamer_style, tdmpc2_style, rim_style,
#              dreamerv3_official, tdmpc2_official), 10 worlds x 3 repeats, adapting by fine-tuning (no repair config)
#   ms         adapt_jobs_ms_<task>.txt: the multi-step-loss memories of both models (wtm_ms, wm_ms; hopper and walker),
#              10 worlds x 3 repeats
#   kb         adapt_jobs_kb_<task>.txt: the early-stopping World Theory Model memory (run wtm_kb; hopper and walker),
#              10 worlds x 3 repeats, the main repair config
#   fair       fair_jobs_all_<task>.txt: one fair test per world over EVERY run of the task (the main three, the
#              baselines and, when its memory exists, wtm_kb), 3 repeats each, written into matched_normal (the fair
#              test re-scores the main runs too, which gives the same numbers, so one CSV per world holds everything)
# Usage: bash make_jobs_extra.sh <task> baselines|kb|ms|fair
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
  ms)
    # The multi-step-loss memories of BOTH models (hopper, walker): the same adaptation as the main runs.
    A=adapt_jobs_ms_$ENV.txt; rm -f $A
    for c in $WORLDS; do
      for k in 0 1 2; do
        suffix=""; if [ $k -gt 0 ]; then suffix=_r$k; fi
        echo "$ENV, wtm_ms$suffix, wtm_ms, world_theory_model, $c, $k, -" >> $A
        echo "$ENV, wm_ms$suffix, wm_ms, world_models, $c, $k, -" >> $A
      done
    done
    sed "s/adapt_jobs.txt/$A/; s#../wtm-cpu.sif#$IMAGE#" adapt.sub > adapt_ms_$ENV.sub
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
      if [ -f ../inputs/run_${ENV}_wtm_ms.tar.gz ]; then EXTRA="$EXTRA;wtm_ms$k:world_theory_model;wm_ms$k:world_models"; fi
    done
    FOLDER=matched_normal
    # CarRacing is scored on matched episodes of the data-collection policy (see scripts/08_fair_test.py).
    if [ "$ENV" = "carracing" ]; then FOLDER=matched_official; fi
    for c in $WORLDS; do echo "$ENV, $c, ${EXTRA#;}, $FOLDER" >> $F; done
    sed "s/fair_jobs.txt/$F/; s#../wtm-cpu.sif#$IMAGE#" fair.sub > fair_all_$ENV.sub
    if [ "$ENV" = "carracing" ]; then sed -i "s/arguments = \$(task) \$(change) \$(extra_runs) \$(output_folder) 8$/arguments = \$(task) \$(change) \$(extra_runs) \$(output_folder) 8 --matched-policy official/" fair_all_$ENV.sub; fi
    wc -l $F ;;
  *) echo "kind must be baselines, kb, ms or fair"; exit 1 ;;
esac
