#!/bin/bash
# Runs on the laptop: fetches the fair-test results from CHTC and unpacks their CSVs into runs/<task>/<folder>/ of the
# local project (the same place the faistos fair tests write to), so the usual analysis works on them.
# Usage: bash collect_results.sh            (fetches outputs/fair/*.tar.gz; never deletes anything)
set -e
PROJECT="/Users/pranavmehrotra/Desktop/World Theory Models"
SCRATCH=/private/tmp/claude-501/-Users-pranavmehrotra-Desktop-World-Theory-Models/7b5e01ee-9f3f-441d-9d2a-5f31b9d6dd3e/scratchpad/chtc_outputs
mkdir -p $SCRATCH/fair
rsync -a chtc:~/wtm/outputs/fair/ $SCRATCH/fair/
cd "$PROJECT"
for f in $SCRATCH/fair/fair_*.tar.gz; do
  # Each tarball holds runs/<task>/<folder>/<change>.csv and the 08 log.
  tar xzf "$f" "runs/*/*/*.csv" 2>/dev/null || true
done
ls runs/*/matched_normal/*.csv 2>/dev/null | sed 's#runs/##' | sort
