#!/bin/bash
# Runs on the CHTC access point from ~/wtm/jobs: for one task, deletes the result files of FAILED adaptation jobs, then
# submits every line of adapt_jobs_<task>.txt whose result is not back yet (after make_jobs.sh made the correct list).
# Usage: bash resubmit_missing.sh <task>
T=$1
cd ~/wtm/jobs
# 1. Results whose 07 log says FAILED are not results: remove them (they are our own job outputs, not data).
for f in ../outputs/adapt/$T/*/out_*.tar.gz; do
  [ -f "$f" ] || continue
  if tar xzf "$f" -O --wildcards "07_*.log" 2>/dev/null | grep -q "] FAILED"; then rm -f "$f"; fi
done
# 2. The lines still missing a result.
rm -f adapt_jobs_${T}_missing.txt
while IFS= read -r line; do
  name=$(echo "$line" | cut -d, -f2 | tr -d " "); change=$(echo "$line" | cut -d, -f5 | tr -d " "); k=$(echo "$line" | cut -d, -f6 | tr -d " ")
  if [ ! -f ../outputs/adapt/$T/$change/out_${T}_${name}_${change}_r${k}.tar.gz ]; then echo "$line" >> adapt_jobs_${T}_missing.txt; fi
done < adapt_jobs_$T.txt
if [ -f adapt_jobs_${T}_missing.txt ]; then
  # The task's own submit file carries its image (the car task needs the one with Box2D); fall back to the generic one.
  BASE=adapt.sub
  if [ -f adapt_$T.sub ]; then BASE=adapt_$T.sub; fi
  sed "s/adapt_jobs_$T.txt/adapt_jobs_${T}_missing.txt/; s/adapt_jobs.txt/adapt_jobs_${T}_missing.txt/" $BASE > adapt_${T}_missing.sub
  echo "$T: $(wc -l < adapt_jobs_${T}_missing.txt) jobs to (re)submit"
  condor_submit adapt_${T}_missing.sub | tail -n 1
else
  echo "$T: nothing missing"
fi
