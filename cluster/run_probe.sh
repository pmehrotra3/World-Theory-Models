#!/bin/bash
# One "probe" job on CHTC: for one task and one changed world, unpack the code, the shared files and the adaptation
# results of the runs given, then
#   1. scripts/14_motion_score.py: the pose, pixel and latent scores of every saved round (CSV + read-out report),
#   2. scripts/11_filmstrip.py: the filmstrip of the world with the VAE reconstruction row (one strip per run pair),
# and pack both. Arguments: ENV CHANGE EXTRA_RUNS PUSH ROUNDS WORKERS [MORE OPTIONS OF 14...]
#   EXTRA_RUNS: the --extra-runs list (name:algo;name:algo; ";" between runs, turned into commas here).
#   PUSH: the held command of the strip (dim:value,dim:value).   ROUNDS: the rounds shown in the strip (0,20,500).
set -e
ENV=$1; CHANGE=$2; WORKERS=$6
# Lists arrive with ";" instead of "," (a comma would split the submit file's queue line).
EXTRA_RUNS=$(echo "$3" | tr ";" ",")
PUSH=$(echo "$4" | tr ";" ",")
ROUNDS=$(echo "$5" | tr ";" ",")
shift 6
MORE="$@"
if [ "$MORE" = "-" ]; then MORE=""; fi
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
for f in $CHANGE/out_*.tar.gz; do tar xzf $f; done
export MUJOCO_GL=osmesa
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=$WORKERS
LOG=14_motion_${CHANGE}.log
python scripts/14_motion_score.py --env $ENV --change $CHANGE --workers $WORKERS --extra-runs "$EXTRA_RUNS" \
  --output-folder motion_normal $MORE > $LOG 2>&1 || echo "14 FAILED (see $LOG)"
tail -n 1 $LOG
# The strips: the main pair, and for hopper and walker also the multi-step pair.
STRIP_LOG=11_strips_${CHANGE}.log
COMMON="--episode 0 --start 120 --horizon 60 --every 10 --scale 4 --recon-row --n 20 --rounds $ROUNDS --push $PUSH"
python scripts/11_filmstrip.py --env $ENV --change $CHANGE $COMMON \
  --runs world_models_normal:world_models,world_theory_model_normal:world_theory_model \
  --labels "World Models,World Theory Model" --out runs/$ENV/figures_probe > $STRIP_LOG 2>&1 || echo "11 FAILED (see $STRIP_LOG)"
if [ -d runs/$ENV/wtm_ms ]; then
  python scripts/11_filmstrip.py --env $ENV --change $CHANGE $COMMON \
    --runs wm_ms:world_models,wtm_ms:world_theory_model \
    --labels "World Models (multi-step),World Theory Model (multi-step)" --out runs/$ENV/figures_probe_ms >> $STRIP_LOG 2>&1 || echo "11 ms FAILED (see $STRIP_LOG)"
fi
tail -n 2 $STRIP_LOG
tar czf probe_${ENV}_${CHANGE}.tar.gz runs/$ENV/motion_normal runs/$ENV/figures_probe* $LOG $STRIP_LOG
