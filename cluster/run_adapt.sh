#!/bin/bash
# One adaptation job on CHTC: unpack the code, the shared files of the task and the pre-change run, adapt in one changed
# world (scripts/07_adapt.py, prediction only), and pack the result folder.
# Arguments: ENV NAME BASE ALGO CHANGE REPEAT REPAIR
#   ENV: task (cheetah_run, ...).   NAME: the run name the result is written under (for example world_models_normal_r1).
#   BASE: the run whose memory.pt is adapted (run_BASE.tar.gz).   ALGO: world_models or world_theory_model.
#   CHANGE: the changed world.   REPEAT: 0, 1, 2 (other random numbers).   REPAIR: a repair config path, or "-" for none.
#   EXPCFG (optional): another experiment config file next to the script (the smoke test uses one with fewer rounds).
set -e
ENV=$1; NAME=$2; BASE=$3; ALGO=$4; CHANGE=$5; REPEAT=$6; REPAIR=$7; EXPCFG=$8
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
tar xzf run_${ENV}_$BASE.tar.gz
# A repeat uses the same pre-change run under its own name.
if [ "$NAME" != "$BASE" ]; then mkdir -p runs/$ENV/$NAME && cp -r runs/$ENV/$BASE/0 runs/$ENV/$NAME/; fi
# CPU-only machine: draw the frames with OSMesa, and keep PyTorch to the cores we asked for.
export MUJOCO_GL=osmesa
export SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
EXTRA=""
if [ "$REPAIR" != "-" ]; then EXTRA="--repair-config $REPAIR"; fi
if [ -n "$EXPCFG" ]; then EXTRA="$EXTRA --experiment-config $EXPCFG"; fi
LOG=07_${NAME}_${CHANGE}_r${REPEAT}.log
python scripts/07_adapt.py --env $ENV --algo $ALGO --run-name $NAME --change $CHANGE --repeat $REPEAT $EXTRA --skip-returns \
  > $LOG 2>&1 || echo "07 FAILED (see $LOG)"
tail -n 1 $LOG
# The result: the run's phase2 folder for this change, plus the log (named by task, run, change and repeat).
tar czf out_${ENV}_${NAME}_${CHANGE}_r${REPEAT}.tar.gz runs/$ENV/$NAME/0/phase2 $LOG
