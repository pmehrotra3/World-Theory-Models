#!/bin/bash
# What this file is for:
#   Runs the experiment of the report, for all six tasks or for one (--task), by calling the numbered scripts in this
#   folder in order. Every model goes through exactly the same stages.
#
#   The stages, in order (each reads the files of the one before):
#     data       collect random-policy episodes: the frames the VAE is trained on, 1,000 episodes of the normal world
#                (the training data of every memory), and one held-out set per changed world
#     vision     train the VAE that turns each 64x64 frame into 32 numbers
#     encode     turn every collected frame into those 32 numbers
#     memory     train the memory of every model on the 1,000 normal-world episodes
#     adapt      change the world and let every memory adapt to n = 0, 1, 5, ... transitions of it (3 repeats)
#     test       the evaluation: the 10-step prediction error of every adapted memory, on the same held-out episodes
#                -> runs/<name>/<task>/matched/<world>.csv   (the logged results, one table per changed world)
#     plot       collect those tables into runs/<name>/results.json, write runs/<name>/results.csv (the results as
#                one table) and draw runs/<name>/figures/curves.pdf
#
#   Two more stages exist but are not part of the reported study, so they only run when named:
#     controller train the linear controller of the two main models
#     score      score those controllers in the normal world and in every changed world
#
# How to run it (from the project root):
#   bash scripts/run.sh --name first_try                      # all six tasks, in the folder runs/first_try/
#   bash scripts/run.sh --name first_try --task cheetah_run   # one task
#   (To continue a run that stopped, add the names of the remaining stages at the end.)
#
# Settings read from the environment (all optional):
#   ALGORITHMS  the models to run (default: all seven)
#   REPEATS     the adaptation repeats (default "0 1 2", as in the report; "0" with QUICK=1)
#   PARALLEL    how many adaptation runs and evaluations to run at the same time (default 1)
#   DEVICE      auto (default: a GPU when the machine has one, else the CPU), gpu (stop if there is no GPU) or cpu
#   WORKERS     worker processes for collecting episodes (default: the number of CPU cores of this machine)
#   QUICK       QUICK=1 runs a small version of every stage to check that everything works (a few dozen episodes,
#               20 training steps, short fits after the change, 2 changed worlds, n up to 20, 1 repeat). Its numbers mean nothing.
#
# Everything of a run (data, trained models, results and logs) goes to runs/<name>/<task>/. The logs are in
# runs/<name>/<task>/logs/. The run stops at the first command that fails.

# Stop at the first error, and treat a missing variable as an error.
set -eu
# Work from the project root (the folder above this one).
cd "$(dirname "$0")/.."

# The Python of the project's environment if there is one, else the system Python.
PYTHON=python
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi

# The six tasks, in the order the study runs them.
TASKS="cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing"

# Special target (used when the report is made): rebuild the report's data file, tables and figures from the raw
# result CSVs in results/csv/, which are kept outside the repository. This runs no experiment.
if [ "${1:-}" = "report" ]; then
  if [ ! -d results/csv ]; then
    echo "results/csv/ is not here: the raw result CSVs of the study are not in the repository (see results/results.csv)."
    exit 1
  fi
  $PYTHON scripts/09_collect_results.py results/csv results/report_data.json
  $PYTHON scripts/10_results_tables.py results/report_data.json results/tables.md
  $PYTHON scripts/11_plot_results.py
  echo "ALL DONE (report)"
  exit 0
fi

# The arguments: --name <name> (required), --task <task> (optional: without it, all six tasks run), then, only to
# continue a run that stopped, the names of the stages still to run.
NAME=""
ENV=""
while [ $# -ge 1 ]; do
  case "$1" in
    --name) NAME=$2; shift 2 ;;
    --task) ENV=$2; shift 2 ;;
    *) break ;;
  esac
done
if [ -z "$NAME" ]; then
  echo "usage: bash scripts/run.sh --name <name> [--task <task>]"
  echo "tasks: $TASKS   (without --task, all six run one after the other)"
  exit 1
fi
# No task given: run every task under the same name, one after the other, and stop.
if [ -z "$ENV" ]; then
  for TASK in $TASKS; do
    echo ""
    echo "## TASK: $TASK"
    bash scripts/run.sh --name "$NAME" --task $TASK "$@"
  done
  echo ""
  echo "ALL TASKS DONE. The results are in runs/$NAME/results.csv and runs/$NAME/figures/."
  exit 0
fi
case " $TASKS " in
  *" $ENV "*) ;;
  *) echo "unknown task: $ENV   (tasks: $TASKS)"; exit 1 ;;
esac
STEPS="$*"
if [ -z "$STEPS" ]; then STEPS="data vision encode memory adapt test plot"; fi

# The memories: the two main ones and the five baselines (set ALGORITHMS in the environment to run fewer).
ALGORITHMS=${ALGORITHMS:-"world_models world_theory_model dreamer_style tdmpc2_style rim_style dreamerv3_official tdmpc2_official"}
# The controller stages exist for the two main memories only (the baselines are compared on prediction).
MAIN_ALGORITHMS="world_models world_theory_model"
# The adaptation repeats (different random seeds for the fitting after the change), and how many jobs at once.
# QUICK=1 uses one repeat unless REPEATS is set.
QUICK=${QUICK:-0}
DEFAULT_REPEATS="0 1 2"
if [ "$QUICK" = "1" ]; then DEFAULT_REPEATS="0"; fi
REPEATS=${REPEATS:-$DEFAULT_REPEATS}
PARALLEL=${PARALLEL:-1}
# The device for training and adapting: auto finds a GPU by itself and falls back to the CPU; gpu and cpu force one.
DEVICE=${DEVICE:-auto}
case $DEVICE in
  auto|gpu|cpu) ;;
  *) echo "DEVICE must be auto, gpu or cpu (got: $DEVICE)"; exit 1 ;;
esac
export WTM_DEVICE=$DEVICE
# Worker processes for collecting episodes: the CPU cores this process may use.
WORKERS=${WORKERS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}
# The sizes of the study; QUICK=1 replaces them with small ones (see the top of this file).
NORMAL_EPISODES=1000
MEMORY_MORE=""
TEST_MORE=""
CONTROLLER_MORE=""
SCORE_MORE=""
# QUICK=1 gives the World Theory Model its short config (written below) for training and for the repair.
WTM_TRAIN_MORE=""
WTM_ADAPT_MORE=""
if [ "$QUICK" = "1" ]; then
  NORMAL_EPISODES=40
  MEMORY_MORE="--num-steps 20"
  TEST_MORE="--episodes 4"
  CONTROLLER_MORE="--generations 1 --eval-every 1"
  SCORE_MORE="--episodes 8"
  WTM_TRAIN_MORE="--wtm-config runs/$NAME/$ENV/world_theory_model_quick.yaml"
  WTM_ADAPT_MORE="--repair-config runs/$NAME/$ENV/world_theory_model_quick.yaml"
fi
# Worker processes of one evaluation (several evaluations may run at the same time).
TEST_WORKERS=8
if [ "$WORKERS" -lt 8 ]; then TEST_WORKERS=$WORKERS; fi
# The evaluation's episodes: uniformly random actions, except CarRacing, which uses its data-collection policy.
MATCHED_POLICY=uniform
if [ "$ENV" = "carracing" ]; then MATCHED_POLICY=official; fi

# This run's folder, and a copy of the task's experiment config that points every script at it.
OUT=runs/$NAME/$ENV
LOGS=$OUT/logs
SHARED=$OUT/shared/0
mkdir -p $LOGS
EXPERIMENT=$OUT/experiment.yaml
# The same config for the stages that run $PARALLEL commands at once: each gets its share of the cores.
EXPERIMENT_PARALLEL=$OUT/experiment_parallel.yaml
$PYTHON -c "
import yaml
config = yaml.safe_load(open('configs/$ENV/experiment.yaml'))
config['experiment_name'] = '$NAME/$ENV'
config['compute']['num_workers'] = $WORKERS
# A training process never uses more threads than there are cores (more threads than cores is much slower).
config['compute']['train_threads'] = min(config['compute']['train_threads'], $WORKERS)
if '$QUICK' == '1':
    # The small version: few episodes, the first one-motor world and the first massive one, short rounds.
    config['collect']['num_episodes'] = 24
    config['normal_world']['num_episodes'] = 12
    config['phase2']['heldout_episodes'] = 4
    config['phase2']['changes'] = [config['phase2']['changes'][0], config['phase2']['changes'][5]]
    config['phase2']['rounds'] = [0, 1, 5, 20]
    config['phase2']['episode_rounds'] = []
    config['memory']['log_every_steps'] = 5
    # Short fine-tuning after the change: 20 steps with two of the learning rates.
    config['phase2']['wm_finetune_num_steps'] = 20
    config['phase2']['finetune_learning_rates'] = config['phase2']['finetune_learning_rates'][-2:]
    # The same for the World Theory Model: a copy of its config with short fits in its repair search.
    theory = yaml.safe_load(open('configs/$ENV/world_theory_model.yaml'))
    theory['fit_theta']['num_steps'] = 20
    theory['repair']['fine_tune_num_steps'] = 20
    theory['repair']['fine_tune_learning_rates'] = theory['repair']['fine_tune_learning_rates'][-2:]
    theory['repair']['theta_fit_steps'] = 10
    theory['repair']['new_rule_steps'] = 10
    yaml.safe_dump(theory, open('$OUT/world_theory_model_quick.yaml', 'w'), sort_keys=False)
yaml.safe_dump(config, open('$EXPERIMENT', 'w'), sort_keys=False)
config['compute']['train_threads'] = max(1, min(config['compute']['train_threads'], $WORKERS // $PARALLEL))
yaml.safe_dump(config, open('$EXPERIMENT_PARALLEL', 'w'), sort_keys=False)
"
# This run's changed worlds and environment ID prefix (from its experiment config).
CHANGES=$($PYTHON -c "import yaml; print(' '.join(yaml.safe_load(open('$EXPERIMENT'))['phase2']['changes']))")
PREFIX=$($PYTHON -c "import yaml; print(yaml.safe_load(open('$EXPERIMENT'))['environment']['id_prefix'])")
echo "run folder: $OUT"
if [ "$QUICK" = "1" ]; then echo "QUICK=1: a small check run; its numbers mean nothing"; fi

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

# What it does: runs the commands of a list file, $PARALLEL at a time; each line is "<log name> <script and arguments>".
# Inputs: $1 the list file.   Stops the run if any of them failed.
run_list() {
  LIST=$1
  echo "   $(wc -l < $LIST | tr -d ' ') runs, $PARALLEL at a time (logs in $LOGS/)"
  START=$(date +%s)
  FAILED_FILE=$LOGS/failed.txt
  rm -f $FAILED_FILE
  # xargs gives each line to one small shell: the first word is the log name, the rest is the command.
  xargs -P $PARALLEL -I{} bash -c '
    set -- {}
    LOG=$1
    shift
    if ! '"$PYTHON"' "$@" --experiment-config '"$EXPERIMENT_PARALLEL"' > '"$LOGS"'/$LOG.log 2>&1; then
      echo "$LOG" >> '"$FAILED_FILE"'
    fi
  ' < $LIST
  if [ -f $FAILED_FILE ]; then
    echo "   FAILED: $(tr '\n' ' ' < $FAILED_FILE)  (see the logs of these names in $LOGS/)"
    exit 1
  fi
  echo "   done in $(( ($(date +%s) - START) / 60 )) min"
}

for STEP in $STEPS; do
  echo "== stage $STEP"
  case $STEP in
    data)
      # The frames the VAE is trained on (the task's training worlds).
      run 01_collect scripts/01_collect.py --env $ENV
      # 100 normal-world episodes: the World Theory Model fits its settings table and its noise floor to them.
      run 01_collect_normal scripts/01_collect.py --env $ENV --normal-world
      # 1,000 normal-world episodes: the training data of every memory.
      run 01_collect_normal1000 scripts/01_collect.py --env $ENV --normal-world --num-episodes $NORMAL_EPISODES \
        --seed-offset 600000 --output-dir $SHARED/episodes_normal1000
      # One held-out set per changed world.
      for C in $CHANGES; do run 01_collect_$C scripts/01_collect.py --env $ENV --heldout-change $C; done ;;
    vision)
      run 02_train_vae scripts/02_train_vae.py --env $ENV ;;
    encode)
      run 03_encode scripts/03_encode.py --env $ENV
      run 03_encode_normal scripts/03_encode.py --env $ENV --normal-world
      run 03_encode_normal1000 scripts/03_encode.py --env $ENV --episodes-dir $SHARED/episodes_normal1000 \
        --output-name series_normal1000.npz --heldout-fraction 0.05
      for C in $CHANGES; do run 03_encode_$C scripts/03_encode.py --env $ENV --heldout-change $C; done ;;
    memory)
      for A in $ALGORITHMS; do
        # The five baselines keep their best held-out checkpoint, measured every 250 steps (as in the report).
        MORE=""
        case $A in
          world_models) ;;
          world_theory_model) MORE="$WTM_TRAIN_MORE" ;;
          *) MORE="--keep-best --eval-every 250" ;;
        esac
        run 04_train_memory_$A scripts/04_train_memory.py --env $ENV --algo $A --series series_normal1000.npz $MORE $MEMORY_MORE
      done ;;
    controller)
      for A in $MAIN_ALGORITHMS; do run 05_$A scripts/05_train_controller.py --env $ENV --algo $A $CONTROLLER_MORE; done ;;
    score)
      for A in $MAIN_ALGORITHMS; do
        run 06_$A scripts/06_evaluate_controller.py --env $ENV --algo $A $SCORE_MORE
        for C in $CHANGES; do run 06_${A}_$C scripts/06_evaluate_controller.py --env $ENV --algo $A --env-id $PREFIX-$C-v0 $SCORE_MORE; done
      done ;;
    adapt)
      # One adaptation run per model, changed world and repeat. Repeat k > 0 works in its own copy of the trained
      # memory (<model>_r<k>), so the repeats do not overwrite each other.
      LIST=$LOGS/adapt_list.txt
      rm -f $LIST
      for A in $ALGORITHMS; do
        for K in $REPEATS; do
          RUN=$A
          if [ "$K" != "0" ]; then
            RUN=${A}_r$K
            if [ ! -d $OUT/$RUN/0 ]; then
              mkdir -p $OUT/$RUN/0
              for F in $OUT/$A/0/*; do
                if [ "$(basename $F)" != "phase2" ]; then cp -r $F $OUT/$RUN/0/; fi
              done
            fi
          fi
          MORE=""
          if [ "$A" = "world_theory_model" ]; then MORE="$WTM_ADAPT_MORE"; fi
          for C in $CHANGES; do
            echo "07_${RUN}_$C scripts/07_adapt.py --env $ENV --algo $A --run-name $RUN --change $C --repeat $K --skip-returns $MORE" >> $LIST
          done
        done
      done
      run_list $LIST ;;
    test)
      # The evaluation scores every run (every model and repeat) of a changed world on the same held-out episodes.
      EXTRA=""
      for A in $ALGORITHMS; do
        for K in $REPEATS; do
          RUN=$A
          if [ "$K" != "0" ]; then RUN=${A}_r$K; fi
          # The two main models' repeat 0 is always tested; every other run is named here.
          if [ "$K" = "0" ] && { [ "$A" = "world_models" ] || [ "$A" = "world_theory_model" ]; }; then continue; fi
          EXTRA="$EXTRA,$RUN:$A"
        done
      done
      EXTRA=${EXTRA#,}
      LIST=$LOGS/test_list.txt
      rm -f $LIST
      for C in $CHANGES; do
        LINE="08_evaluate_prediction_$C scripts/08_evaluate_prediction.py --env $ENV --change $C --matched-policy $MATCHED_POLICY --workers $TEST_WORKERS $TEST_MORE"
        if [ -n "$EXTRA" ]; then LINE="$LINE --extra-runs $EXTRA"; fi
        echo "$LINE" >> $LIST
      done
      run_list $LIST ;;
    plot)
      # Collect the evaluation tables of every task of this run into one data file, then draw it.
      echo "   scripts/09_collect_results.py runs/$NAME runs/$NAME/results.json"
      $PYTHON scripts/09_collect_results.py runs/$NAME runs/$NAME/results.json > $LOGS/09_collect_results.log 2>&1 \
        || { echo "   FAILED, see $LOGS/09_collect_results.log"; exit 1; }
      echo "   scripts/11_plot_results.py --data runs/$NAME/results.json --out runs/$NAME/figures"
      $PYTHON scripts/11_plot_results.py --data runs/$NAME/results.json --out runs/$NAME/figures > $LOGS/11_plot_results.log 2>&1 \
        || { echo "   FAILED, see $LOGS/11_plot_results.log"; exit 1; }
      tail -n 2 $LOGS/11_plot_results.log ;;
    *)
      echo "unknown stage: $STEP"
      exit 1 ;;
  esac
done
echo "ALL DONE"
