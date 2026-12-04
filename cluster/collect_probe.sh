#!/bin/bash
# Runs on the laptop: fetches the probe results from CHTC (outputs/probe/probe_<task>_<world>.tar.gz) and unpacks
#   the score CSVs and read-out reports into runs/<task>/motion_normal/ and the filmstrips with the reconstruction row
#   into report_material/figures/probe/<task>/ (main memories) and report_material/figures/probe_ms/<task>/ (the hopper
#   and walker multi-step memories). Never deletes anything.
# Usage: bash collect_probe.sh
set -e
PROJECT="/Users/pranavmehrotra/Desktop/World Theory Models"
SCRATCH=/private/tmp/claude-501/-Users-pranavmehrotra-Desktop-World-Theory-Models/7b5e01ee-9f3f-441d-9d2a-5f31b9d6dd3e/scratchpad/chtc_outputs
mkdir -p $SCRATCH/probe $SCRATCH/probe_unpacked
rsync -a chtc:~/wtm/outputs/probe/ $SCRATCH/probe/
cd $SCRATCH/probe_unpacked
for f in $SCRATCH/probe/probe_*.tar.gz; do
  tar xzf "$f"
done
cd "$PROJECT"
for task in cheetah_run walker_walk hopper_stand finger_spin reacher_easy carracing; do
  if [ -d $SCRATCH/probe_unpacked/runs/$task/motion_normal ]; then
    mkdir -p runs/$task/motion_normal report_material/figures/probe/$task
    cp $SCRATCH/probe_unpacked/runs/$task/motion_normal/* runs/$task/motion_normal/
    cp $SCRATCH/probe_unpacked/runs/$task/figures_probe/*.png report_material/figures/probe/$task/ 2>/dev/null || true
    if [ -d $SCRATCH/probe_unpacked/runs/$task/figures_probe_ms ]; then
      mkdir -p report_material/figures/probe_ms/$task
      cp $SCRATCH/probe_unpacked/runs/$task/figures_probe_ms/*.png report_material/figures/probe_ms/$task/
    fi
  fi
done
echo "score files:"; ls runs/*/motion_normal/*.csv 2>/dev/null | sed 's#runs/##'
echo "strips: $(ls report_material/figures/probe/*/*.png 2>/dev/null | wc -l) main, $(ls report_material/figures/probe_ms/*/*.png 2>/dev/null | wc -l) multi-step"
