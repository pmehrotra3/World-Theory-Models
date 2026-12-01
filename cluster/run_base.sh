#!/bin/bash
# One base-check job on CHTC: unpack the code, the shared files of the task and its two trained memories, run
# scripts/10_base_check.py (the normal-world prediction error of both memories) and pack the CSV.
# Arguments: ENV WORKERS [EXTRA_RUNS]
#   EXTRA_RUNS: more run folders to score, name:algo;name:algo (';' because a comma breaks the submit file); their
#   run_<task>_<name>.tar.gz files must be among the job's inputs.
set -e
ENV=$1; WORKERS=$2
# A tag for the output name (4th argument), so a second check of the same task keeps its own result.
TAG=$4
EXTRA_RUNS=$(echo "$3" | tr ";" ",")
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
tar xzf run_${ENV}_world_models_normal.tar.gz
tar xzf run_${ENV}_world_theory_model_normal.tar.gz
for f in run_${ENV}_*.tar.gz; do tar xzf $f; done
export MUJOCO_GL=osmesa
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=1
LOG=base_${ENV}.log
python scripts/10_base_check.py --env $ENV --root . --workers $WORKERS --extra-runs "$EXTRA_RUNS" > $LOG 2>&1 || echo "base_check FAILED (see $LOG)"
tail -n 4 $LOG
tar czf base_${ENV}${TAG}.tar.gz runs/$ENV/base_check $LOG
