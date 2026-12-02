#!/bin/bash
# One fair-test job on CHTC: unpack the code, the shared files of the task and every adaptation result of this changed
# world (the out_*.tar.gz files of outputs/adapt/<task>/<change>, given to the job as the folder <change>/), run
# scripts/08_fair_test.py for that world, and pack its CSV.
# Arguments: ENV CHANGE EXTRA_RUNS OUTPUT_FOLDER WORKERS [MORE OPTIONS OF 08...]
#   EXTRA_RUNS: the --extra-runs list of 08 (name:algo,name:algo,...).   OUTPUT_FOLDER: for example matched_normal.
set -e
ENV=$1; CHANGE=$2; OUTPUT_FOLDER=$4; WORKERS=$5
# The run list arrives with ";" between runs (a comma would break the submit file); 08 wants commas.
EXTRA_RUNS=$(echo "$3" | tr ";" ",")
# Anything after the fifth argument is passed to 08 as it is (for example --matched-policy driving).
shift 5
MORE="$@"
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
for f in $CHANGE/out_*.tar.gz; do tar xzf $f; done
export MUJOCO_GL=osmesa
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=1
LOG=08_${OUTPUT_FOLDER}_${CHANGE}.log
python scripts/08_fair_test.py --env $ENV --change $CHANGE --workers $WORKERS --extra-runs "$EXTRA_RUNS" \
  --output-folder $OUTPUT_FOLDER $MORE > $LOG 2>&1 || echo "08 FAILED (see $LOG)"
tail -n 1 $LOG
tar czf fair_${ENV}_${OUTPUT_FOLDER}_${CHANGE}.tar.gz runs/$ENV/$OUTPUT_FOLDER $LOG
