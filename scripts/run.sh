#!/bin/bash
# What this file is for:
#   Runs the whole experiment for one task, or only some of its steps, by calling the numbered scripts in this folder
#   in order. Both algorithms (World Models and the World Theory Model) go through exactly the same steps.
#
#   The steps, in order:
#     data       collect random-policy episodes (training worlds, normal world, one held-out set per altered world)
#     vision     train the VAE that turns each 64x64 frame into 32 numbers
#     encode     turn every collected frame into those 32 numbers
#     memory     train the memory of both algorithms
#     controller train the linear controller of both algorithms with CMA-ES in the real environment
#     score      score both agents in the normal world and in every altered world
#     adapt      break the world in the middle of an episode and let both memories adapt
#     test       the fair test of every adapted memory, on new episodes of each altered world
#     figures    draw the figures
#
# How to run it (from the project root):
#   bash scripts/run.sh cheetah_run                         # every step
#   bash scripts/run.sh cheetah_run adapt test              # only these steps
#   bash scripts/run.sh cheetah_run --name first_try        # every step, in the folder runs/first_try/
#   bash scripts/run.sh cheetah_run --name first_try test   # one step of an earlier named run
#
# Everything of a run (data, trained models, results and logs) goes to runs/<name>/<task>/. Without --name the name is
# today's date, so runs on the same day share a folder. The logs are in runs/<name>/<task>/logs/. The run stops at the
# first command that fails.

# Stop at the first error, and treat a missing variable as an error.
set -eu
# Work from the project root (the folder above this one).
cd "$(dirname "$0")/.."

# The Python of the project's environment if there is one, else the system Python.
PYTHON=python
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi

# The task is the first argument; the steps are the rest (none = all of them).
if [ $# -lt 1 ]; then
  echo "usage: bash scripts/run.sh <task> [--name <name>] [steps...]"
  echo "tasks: carracing cheetah_run walker_walk hopper_stand finger_spin reacher_easy"
  echo "steps: data vision encode memory controller score adapt test figures"
  exit 1
fi
ENV=$1
shift
# The name of this run: --name <name>, or today's date.
NAME=$(date +%Y-%m-%d)
if [ $# -ge 2 ] && [ "$1" = "--name" ]; then
  NAME=$2
  shift 2
fi
STEPS="$*"
if [ -z "$STEPS" ]; then STEPS="data vision encode memory controller score adapt test figures"; fi

# The two algorithms, and this task's altered worlds and environment ID prefix (from its experiment config).
# The memories: the two main ones and the five baselines (set ALGORITHMS in the environment to run fewer).
ALGORITHMS=${ALGORITHMS:-"world_models world_theory_model dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official"}
# The controller steps exist for the two main memories only (the baselines are compared on prediction).
MAIN_ALGORITHMS="world_models world_theory_model"
CHANGES=$($PYTHON -c "import yaml; print(' '.join(yaml.safe_load(open('configs/$ENV/experiment.yaml'))['phase2']['changes']))")
PREFIX=$($PYTHON -c "import yaml; print(yaml.safe_load(open('configs/$ENV/experiment.yaml'))['environment']['id_prefix'])")
# This run's folder, and a copy of the task's experiment config that points every script at it.
OUT=runs/$NAME/$ENV
LOGS=$OUT/logs
mkdir -p $LOGS
EXPERIMENT=$OUT/experiment.yaml
$PYTHON -c "
import yaml
config = yaml.safe_load(open('configs/$ENV/experiment.yaml'))
config['experiment_name'] = '$NAME/$ENV'
yaml.safe_dump(config, open('$EXPERIMENT', 'w'), sort_keys=False)
"
echo "run folder: $OUT"

# What it does: runs one script with its arguments, writes its log, and says how long it took.
# Inputs: $1 the log name, then the script and its arguments.
run() {
  LOG=$1
  shift
  echo "   $*"
  START=$(date +%s)
  if ! $PYTHON "$@" --experiment-config $EXPERIMENT > $LOGS/$LOG.log 2>&1; then
    echo "   FAILED, see $LOGS/$LOG.log"
    exit 1
  fi
  echo "   done in $(( ($(date +%s) - START) / 60 )) min"
}

for STEP in $STEPS; do
  echo "== step $STEP"
  case $STEP in
    data)
      run 01_collect scripts/01_collect.py --env $ENV
      run 01_collect_normal scripts/01_collect.py --env $ENV --normal-world
      for C in $CHANGES; do run 01_collect_$C scripts/01_collect.py --env $ENV --heldout-change $C; done ;;
    vision)
      run 02_train_vae scripts/02_train_vae.py --env $ENV ;;
    encode)
      run 03_encode scripts/03_encode.py --env $ENV
      run 03_encode_normal scripts/03_encode.py --env $ENV --normal-world
      for C in $CHANGES; do run 03_encode_$C scripts/03_encode.py --env $ENV --heldout-change $C; done ;;
    memory)
      for A in $ALGORITHMS; do run 04_train_memory_$A scripts/04_train_memory.py --env $ENV --algo $A; done ;;
    controller)
      for A in $MAIN_ALGORITHMS; do run 05_$A scripts/05_train_controller.py --env $ENV --algo $A; done ;;
    score)
      for A in $MAIN_ALGORITHMS; do
        run 06_$A scripts/06_evaluate.py --env $ENV --algo $A
        for C in $CHANGES; do run 06_${A}_$C scripts/06_evaluate.py --env $ENV --algo $A --env-id $PREFIX-$C-v0; done
      done ;;
    adapt)
      for A in $ALGORITHMS; do
        for C in $CHANGES; do run 07_${A}_$C scripts/07_adapt.py --env $ENV --algo $A --change $C; done
      done ;;
    test)
      for C in $CHANGES; do run 08_fair_test_$C scripts/08_fair_test.py --env $ENV --change $C; done ;;
    figures)
      run 09_figures scripts/09_figures.py --env $ENV ;;
    *)
      echo "unknown step: $STEP"
      exit 1 ;;
  esac
done
echo "ALL DONE"
