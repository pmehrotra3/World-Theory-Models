#!/bin/bash
# One base-check job on CHTC: unpack the code, the shared files of the task and its two trained memories, run
# scripts/10_base_check.py (the normal-world prediction error of both memories) and pack the CSV.
# Arguments: ENV WORKERS
set -e
ENV=$1; WORKERS=$2
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
tar xzf run_${ENV}_world_models_normal.tar.gz
tar xzf run_${ENV}_world_theory_model_normal.tar.gz
export MUJOCO_GL=osmesa
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=1
LOG=base_${ENV}.log
python scripts/10_base_check.py --env $ENV --root . --workers $WORKERS > $LOG 2>&1 || echo "base_check FAILED (see $LOG)"
tail -n 4 $LOG
tar czf base_${ENV}.tar.gz runs/$ENV/base_check $LOG
