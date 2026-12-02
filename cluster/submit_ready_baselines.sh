#!/bin/bash
# Runs on the CHTC access point (from ~/wtm/jobs): for every task whose five baseline memories are trained, copies them
# to inputs/ and submits its adaptation jobs (adapt_baselines_<task>.sub) once; a marker in markers/ stops a second
# submission. Usage: bash submit_ready_baselines.sh
cd ~/wtm/jobs
mkdir -p markers
for t in cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing; do
  if [ -f markers/adapt_baselines_$t ]; then continue; fi
  n=0
  for b in dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official; do
    if [ -f ../outputs/train/run_${t}_${b}_normal.tar.gz ]; then n=$((n+1)); fi
  done
  if [ $n -eq 5 ]; then
    for b in dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official; do
      cp ../outputs/train/run_${t}_${b}_normal.tar.gz ../inputs/
    done
    condor_submit adapt_baselines_$t.sub | tail -n 1 && touch markers/adapt_baselines_$t
    echo "$(date) submitted the baseline adaptations of $t"
  else
    echo "$t: $n of 5 baselines trained"
  fi
done
