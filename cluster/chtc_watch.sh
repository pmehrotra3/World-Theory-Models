#!/bin/bash
# Runs on the CHTC access point (nohup, from ~/wtm/jobs): every 2 minutes it moves the pipeline of each task forward.
#   1. When both trained memories of a task (outputs/train/run_<task>_world_models_normal.tar.gz and
#      ..._world_theory_model_normal.tar.gz) exist, they are copied to inputs/ and the task's 90 adaptation jobs are
#      submitted (adapt_<task>.sub; the cheetah memories come from faistos, so cheetah is handled by its own two lists:
#      the World Models lines were submitted by hand, the WTM lines are submitted when its run file appears).
#   2. A result file whose 07 log ends with FAILED is deleted (it is our own job's output, not data), so that only real
#      results are counted; when all 90 results of a task are in outputs/adapt/<task>/<world>/ for the task's own
#      worlds (those in adapt_jobs_<task>.txt), its 10 fair-test jobs are submitted.
# Marker files in markers/ stop anything being submitted twice. Log: watch.log. Stop it with kill <PID> (cat watch.pid).
cd ~/wtm/jobs
mkdir -p markers
echo $$ > watch.pid
TASKS="cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing"
while true; do
  # A job held for going over its memory limit gets 6 GB more and is released (the long rounds with 10,000 transitions
  # need more than the 10 GB first asked for).
  for id in $(condor_q -hold -constraint 'HoldReasonCode == 34' -af ClusterId ProcId 2>/dev/null | tr " " "."); do
    old_mb=$(condor_q $id -af RequestMemory 2>/dev/null | head -n 1)
    condor_qedit $id RequestMemory $((old_mb + 6144)) > /dev/null 2>&1 && condor_release $id > /dev/null 2>&1
    echo "$(date -u) released $id with $((old_mb + 6144)) MB (was held for memory)" >> watch.log
  done
  for T in $TASKS; do
    WM=../outputs/train/run_${T}_world_models_normal.tar.gz
    WTM=../outputs/train/run_${T}_world_theory_model_normal.tar.gz
    if [ "$T" = "cheetah_run" ]; then
      # Cheetah: the WTM run file is copied into inputs/ by hand; submit its 60 WTM lines once it is there.
      if [ -f ../inputs/run_cheetah_run_world_theory_model_normal.tar.gz ] && [ ! -f markers/adapt_cheetah_wtm ]; then
        grep -v ", world_models_normal, world_models," adapt_jobs_cheetah_run.txt > adapt_jobs_cheetah_run_wtm.txt
        sed "s/adapt_jobs.txt/adapt_jobs_cheetah_run_wtm.txt/" adapt.sub > adapt_cheetah_run_wtm.sub
        condor_submit adapt_cheetah_run_wtm.sub >> watch.log 2>&1 && touch markers/adapt_cheetah_wtm
        echo "$(date -u) submitted cheetah WTM adaptation" >> watch.log
      fi
    elif [ -f $WM ] && [ -f $WTM ] && [ ! -f markers/adapt_$T ]; then
      cp $WM $WTM ../inputs/
      condor_submit adapt_$T.sub >> watch.log 2>&1 && touch markers/adapt_$T
      echo "$(date -u) submitted $T adaptation (90 jobs)" >> watch.log
    fi
    # The fair tests, once every real result of the task is back (failed stubs are deleted, other folders ignored).
    [ -f adapt_jobs_$T.txt ] || continue
    done_count=0
    for c in $(awk -F", " '{print $5}' adapt_jobs_$T.txt | sort -u); do
      for f in ../outputs/adapt/$T/$c/out_*.tar.gz; do
        [ -f "$f" ] || continue
        # (The FAILED line is followed by the traceback, so the whole log is searched, not only its last line.)
        if tar xzf "$f" -O --wildcards "07_*.log" 2>/dev/null | grep -q "] FAILED"; then
          rm -f "$f"; echo "$(date -u) removed failed result $f" >> watch.log
        else
          done_count=$((done_count + 1))
        fi
      done
    done
    wanted=$(wc -l < adapt_jobs_$T.txt)
    if [ "$done_count" -ge "$wanted" ] && [ ! -f markers/fair_$T ]; then
      condor_submit fair_$T.sub >> watch.log 2>&1 && touch markers/fair_$T
      echo "$(date -u) submitted $T fair tests ($done_count results)" >> watch.log
    fi
  done
  sleep 120
done
