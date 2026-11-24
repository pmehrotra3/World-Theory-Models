#!/bin/bash
# Data stage of the MuJoCo tasks, one environment after the other: collect (random worlds, normal world, one held-out
# set per altered world) -> VAE -> encode everything. Every step is skipped when its output exists. Log: data_chain.log
cd ~/world_theory_models
export RENDER_DEVICES=${RENDER_DEVICES:-0,1,2}
P=.venv/bin/python
for e in cheetah_run walker_walk hopper_stand finger_spin reacher_easy; do
  L=runs/logs/$e; mkdir -p $L; S=runs/$e/shared/0
  changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
  echo "$e start $(date -u)"
  $P scripts/01_collect.py --env $e --num-workers 90 > $L/01_collect.log 2>&1 || { echo "FAILED 01 $e"; continue; }
  $P scripts/01_collect.py --env $e --num-workers 90 --normal-world > $L/01_collect_normal.log 2>&1 || { echo "FAILED 01n $e"; continue; }
  for c in $changes; do $P scripts/01_collect.py --env $e --num-workers 20 --heldout-change $c > $L/01_collect_heldout_$c.log 2>&1 || echo "FAILED 01h $e $c"; done
  echo "$e collected $(date -u)"
  [ -f $S/vae_reconstructions.png ] || $P scripts/02_train_vae.py --env $e > $L/02_train_vae.log 2>&1 || { echo "FAILED 02 $e"; continue; }
  [ -f $S/series.npz ] || $P scripts/03_encode.py --env $e > $L/03_encode.log 2>&1 || { echo "FAILED 03 $e"; continue; }
  [ -f $S/series_normal.npz ] || $P scripts/03_encode.py --env $e --normal-world > $L/03_encode_normal.log 2>&1
  for c in $changes; do [ -f $S/series_heldout_$c.npz ] || $P scripts/03_encode.py --env $e --heldout-change $c > $L/03_encode_heldout_$c.log 2>&1; done
  echo "$e data done $(date -u)"
done
echo "ALL DONE (data) $(date -u)"
