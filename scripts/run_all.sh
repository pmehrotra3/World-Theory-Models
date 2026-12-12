#!/bin/bash
# What this file is for:
#   One command to run the WHOLE study, or one stage of it, across every task. It is a thin wrapper around
#   scripts/run.sh (which runs one task): it loops that over all six tasks, in the same order, with the same step
#   names, so the entire repository can be reproduced from a clean checkout with a single line.
#
#   It does NOT run the tests. Run those once, on their own, with:  bash scripts/run_tests.sh
#
# The stages, in order (each reads the previous stage's files and writes its own; see the table below):
#     data        collect random-policy episodes of the normal world, the training worlds and one held-out
#                 set per changed world
#     vision      train the VAE (the shared "eyes": a 64x64 frame -> 32 numbers)
#     encode      run every collected frame through the VAE and save the 32-number codes
#     memory      train the memory of EVERY model: World Models, the World Theory Model and the five rivals
#     adapt       change the world and let every memory adapt to n = 0,1,5,...,10000 transitions (3 repeats)
#     test        the evaluation: score every adapted memory on the same 20 held-out episodes of each changed world
#                 -> runs/<name>/<task>/matched/<world>.csv  (the logged results)
#     plot        collect those tables into runs/<name>/results.json and draw runs/<name>/figures/
#
#   Two optional stages, controller and score, are not part of the reported study and run only when named.
#   Inputs and outputs of each stage, and the file each one writes, are documented in the README under
#   "How to run it". Everything of a run lands in  runs/<name>/<task>/ .
#
# How to run it (from the project root):
#   bash scripts/run_all.sh                          # every task, every stage (the whole study)
#   bash scripts/run_all.sh --name run1              # the same, in runs/run1/<task>/
#   bash scripts/run_all.sh --name run1 vision       # only the VAE stage, every task
#   bash scripts/run_all.sh --name run1 memory adapt test   # only these stages, every task
#   bash scripts/run_all.sh --only cheetah_run       # every stage, this one task only
#   bash scripts/run_all.sh report                   # rebuild the report data, tables and figures from the CSVs
#
#   To run fewer models in the memory/adapt/test stages, set ALGORITHMS (default: all seven), e.g.
#   ALGORITHMS="world_models world_theory_model" bash scripts/run_all.sh --name run1 memory
#
# The run stops at the first task/stage that fails; re-run with the same --name and the remaining stages to continue.

# Stop at the first error, and treat a missing variable as an error.
set -eu
# Work from the project root (the folder above this one).
cd "$(dirname "$0")/.."

# The six tasks, in the order the study runs them (cheetah first: it is the development task).
TASKS="cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing"

# The Python of the project's environment if there is one, else the system Python.
PYTHON=python
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi

# Special target: rebuild the report's data file, Markdown tables and figures from the CSVs already on disk
# (the released copies in results/csv). This runs nothing on the GPU.
if [ "${1:-}" = "report" ]; then
  # The raw result CSVs of the study are kept outside the repository; without them there is nothing to rebuild.
  if [ ! -d results/csv ]; then
    echo "results/csv/ is not here: the raw result CSVs of the study are not in the repository (see results/results.csv)."
    exit 1
  fi
  echo "== rebuilding report data, tables and figures from the CSVs (no training) =="
  echo "   scripts/09_collect_results.py  -> results/report_data.json   (consolidates every evaluation CSV)"
  $PYTHON scripts/09_collect_results.py results/csv results/report_data.json
  echo "   scripts/10_results_tables.py -> results/tables.md          (the Markdown tables)"
  $PYTHON scripts/10_results_tables.py results/report_data.json results/tables.md
  echo "   scripts/11_plot_results.py      -> report/figures/, report/tables/     (the figures and LaTeX tables)"
  $PYTHON scripts/11_plot_results.py
  echo "ALL DONE (report)"
  exit 0
fi

# Parse: optional --name <name>, optional --only <task>, then the stage names (none = all stages).
NAME_ARGS=""
ONLY=""
while [ $# -ge 1 ]; do
  case "$1" in
    --name) NAME_ARGS="--name $2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    *) break ;;
  esac
done
STEPS="$*"   # the stages to run, passed straight through to run.sh (empty = all of them)

# Which tasks to loop over: all six, or just the one given by --only.
if [ -n "$ONLY" ]; then TASKS="$ONLY"; fi

for TASK in $TASKS; do
  echo ""
  echo "############################################################"
  echo "## TASK: $TASK   stages: ${STEPS:-all}"
  echo "############################################################"
  # run.sh takes:  <task> [--name <name>] [stages...]
  bash scripts/run.sh "$TASK" $NAME_ARGS $STEPS
done

echo ""
echo "ALL TASKS DONE. Rebuild the report tables and figures with:  bash scripts/run_all.sh report"
