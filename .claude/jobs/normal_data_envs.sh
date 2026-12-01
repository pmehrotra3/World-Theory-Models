#!/bin/bash
# Strict setting, the other four tasks: 1000 NORMAL-world episodes each (random policy, seeds 600000+), encoded with the
# task's current VAE into series_normal1000.npz (the last 5% held out), ready for memory training on CHTC.
# Log runs/logs/normal_data_envs.log, end "ALL DONE (normal_data_envs)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python
for E in walker_walk hopper_stand finger_spin reacher_easy; do
  S=runs/$E/shared/0; L=runs/logs/$E; mkdir -p $L
  if [ ! -f $S/vae.pt ]; then echo "$E: NO VAE ($S/vae.pt), skipped"; continue; fi
  if [ -f $S/series_normal1000.npz ]; then echo "$E: series_normal1000.npz exists, skipped"; continue; fi
  $P scripts/01_collect.py --env $E --normal-world --num-episodes 1000 --seed-offset 600000 \
    --output-dir $S/episodes_normal1000 --num-workers 40 > $L/01_collect_normal1000.log 2>&1
  tail -1 $L/01_collect_normal1000.log | grep -q DONE || { echo "$E COLLECT FAILED"; tail -n 5 $L/01_collect_normal1000.log; continue; }
  CUDA_VISIBLE_DEVICES=0 $P scripts/03_encode.py --env $E --episodes-dir $S/episodes_normal1000 \
    --output-name series_normal1000.npz --heldout-fraction 0.05 > $L/03_encode_normal1000.log 2>&1
  tail -1 $L/03_encode_normal1000.log | grep -q DONE || { echo "$E ENCODE FAILED"; tail -n 5 $L/03_encode_normal1000.log; continue; }
  echo "$E normal-world data ready $(date -u): $(du -sh $S/series_normal1000.npz | cut -f1)"
  df -h ~ | tail -1 | awk '{print "disk free", $4}'
done
echo "ALL DONE (normal_data_envs) $(date -u)"
