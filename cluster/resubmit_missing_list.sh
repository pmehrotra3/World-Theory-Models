#!/bin/bash
# Runs on the CHTC access point (from ~/wtm/jobs): resubmits the adaptation jobs of a job list whose result file is
# missing (for example after jobs were held on output transfer when the disk quota was full and completed without
# delivering their result). It writes <list>.missing and a submit file that reads it, and submits it.
# Usage: bash resubmit_missing_list.sh <job list> <submit file>     (for example adapt_jobs_baselines_cheetah_run.txt adapt_baselines_cheetah_run.sub)
LIST=$1; SUB=$2
MISSING=${LIST%.txt}.missing.txt
rm -f $MISSING
while IFS=, read -r task name base algo change repeat repair; do
  task=$(echo $task | tr -d " "); name=$(echo $name | tr -d " "); change=$(echo $change | tr -d " "); repeat=$(echo $repeat | tr -d " ")
  if [ ! -f ../outputs/adapt/$task/$change/out_${task}_${name}_${change}_r${repeat}.tar.gz ]; then
    echo "$task, $name, $base, $algo, $change, $repeat, $repair" >> $MISSING
  fi
done < $LIST
if [ ! -f $MISSING ]; then echo "$LIST: nothing missing"; exit 0; fi
MISSING_SUB=${SUB%.sub}_missing.sub
sed "s#$LIST#$MISSING#" $SUB > $MISSING_SUB
echo "$LIST: $(wc -l < $MISSING) missing"
condor_submit $MISSING_SUB | tail -n 1
