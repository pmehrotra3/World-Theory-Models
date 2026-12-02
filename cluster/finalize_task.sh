#!/bin/bash
# Runs on the CHTC access point (from ~/wtm/jobs): when every adaptation run of a task is in, writes the all-runs fair
# test list (make_jobs_extra.sh <task> fair: the main three, the baselines and, where they exist, the early-stopping and
# multi-step memories, 3 repeats each) and submits it; a marker stops a second submission.
# Usage: bash finalize_task.sh <task> <expected number of adaptation result files>
T=$1; EXPECTED=$2
mkdir -p markers
if [ -f markers/fair_all_$T ]; then echo "$T: fair-all already submitted"; exit 0; fi
HAVE=$(ls ../outputs/adapt/$T/*/out_*.tar.gz 2>/dev/null | wc -l)
if [ "$HAVE" -lt "$EXPECTED" ]; then echo "$T: $HAVE of $EXPECTED results, waiting"; exit 0; fi
bash make_jobs_extra.sh $T fair | tail -n 1
condor_submit fair_all_$T.sub | tail -n 1 && touch markers/fair_all_$T
echo "$(date) $T: fair-all submitted"
