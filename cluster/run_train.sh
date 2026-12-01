#!/bin/bash
# One memory-training job on CHTC (GPU): unpack the code and the shared files of the task, train one memory model on
# the given series (scripts/04_train_memory.py), and pack the run folder.
# Arguments: ENV ALGO NAME SERIES [EXTRA...]
#   ENV: task.   ALGO: world_models or world_theory_model.   NAME: the run name.   SERIES: the series file to train on
#   (series_normal1000.npz for the strict normal-world-only setting).   EXTRA: more options for 04 (for example
#   --keep-best --eval-every 250 --wtm-config configs/<task>/stages/world_theory_model_wd.yaml).
set -e
ENV=$1; ALGO=$2; NAME=$3; SERIES=$4
shift 4
EXTRA="$@"
tar xzf code.tar.gz
tar xzf shared_$ENV.tar.gz
nvidia-smi -L || true
# The public PyTorch image lacks the project's small packages: install them into the job's scratch folder.
export PYTHONUSERBASE=$PWD/pyuser
# (--break-system-packages: some copies of the image mark their Python as "externally managed"; inside a job's
# scratch folder that protection has no purpose.)
pip install --quiet --user --break-system-packages numpy cma pyyaml pandas matplotlib pillow \
  || pip install --quiet --user numpy cma pyyaml pandas matplotlib pillow || echo "pip install failed"
export PATH=$PYTHONUSERBASE/bin:$PATH
LOG=04_${NAME}.log
python scripts/04_train_memory.py --env $ENV --algo $ALGO --run-name $NAME --series $SERIES $EXTRA > $LOG 2>&1 || echo "04 FAILED (see $LOG)"
tail -n 1 $LOG
grep "held-out at step\|best held-out\|WTM after training\|SPEED PROBE" $LOG | tail -n 4
# The result: the run folder (memory.pt, configs, training log) and the log, named by task and run.
tar czf run_${ENV}_${NAME}.tar.gz runs/$ENV/$NAME $LOG
