#!/bin/bash
# What this file is for:
#   Runs every test file in tests/ and prints one line per file: PASS or FAIL, with pytest's summary.
#   Ends with a count, and exits with 1 if anything failed.
#
# How to run it (from the project root):
#   bash scripts/run_tests.sh
#
# Note: tests/test_port.py checks the port against the official World Models weights; the official CarRacing code and
# weights are the git submodule third_party/WorldModelsExperiments (the public repository; clone with
# --recurse-submodules, or run  git submodule update --init).

# Work from the project root (the folder above this one).
cd "$(dirname "$0")/.."
# The Python of the project's environment if there is one, else the system Python.
PYTHON=python
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi
# The tests never need a GPU, so they do not take one away from running jobs.
export CUDA_VISIBLE_DEVICES=""

TOTAL=0
FAILED=0
for FILE in tests/test_*.py; do
  TOTAL=$((TOTAL + 1))
  echo "running $FILE ..."
  # pytest's last line is its summary, for example "5 passed in 3.2s".
  OUTPUT=$($PYTHON -m pytest "$FILE" -q -p no:warnings 2>&1)
  STATUS=$?
  SUMMARY=$(echo "$OUTPUT" | tail -n 1 | tr -d '=')
  if [ $STATUS -eq 0 ]; then
    echo "PASS  $FILE  ($SUMMARY)"
  else
    echo "FAIL  $FILE  ($SUMMARY)"
    FAILED=$((FAILED + 1))
  fi
done
echo ""
echo "$((TOTAL - FAILED)) of $TOTAL test files passed"
if [ $FAILED -gt 0 ]; then exit 1; fi
