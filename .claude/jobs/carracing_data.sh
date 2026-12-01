#!/bin/bash
# Strict setting, CarRacing (the sixth task): 1000 NORMAL-world episodes (random policy, seeds 600000+) encoded with the
# task's VAE into series_normal1000.npz, plus the held-out sets of the six changed worlds that have none yet.
# Log runs/logs/carracing_data.log, end "ALL DONE (carracing_data)".
cd ~/world_theory_models
P=.venv/bin/python; E=carracing; S=runs/$E/shared/0; L=runs/logs/$E; mkdir -p $L
if [ ! -f $S/series_normal1000.npz ]; then
  $P scripts/01_collect.py --env $E --normal-world --num-episodes 1000 --seed-offset 600000 \
    --output-dir $S/episodes_normal1000 --num-workers 40 > $L/01_collect_normal1000.log 2>&1
  tail -1 $L/01_collect_normal1000.log | grep -q DONE || { echo "COLLECT FAILED"; tail -n 5 $L/01_collect_normal1000.log; exit 1; }
  CUDA_VISIBLE_DEVICES=0 $P scripts/03_encode.py --env $E --episodes-dir $S/episodes_normal1000 \
    --output-name series_normal1000.npz --heldout-fraction 0.05 > $L/03_encode_normal1000.log 2>&1
  tail -1 $L/03_encode_normal1000.log | grep -q DONE || { echo "ENCODE FAILED"; tail -n 5 $L/03_encode_normal1000.log; exit 1; }
fi
echo "normal-world data ready $(date -u): $(du -sh $S/series_normal1000.npz | cut -f1)"
# The held-out sets of the changed worlds (20 episodes each, fixed seeds), where missing.
for c in NoBrake NoGas FlipSteer WeakSteer LowGrip SwapPedalsWeakSteer; do
  if [ -f $S/series_heldout_$c.npz ]; then echo "$c held-out set exists"; continue; fi
  $P scripts/01_collect.py --env $E --heldout-change $c --num-workers 20 > $L/01_collect_heldout_$c.log 2>&1
  tail -1 $L/01_collect_heldout_$c.log | grep -q DONE || { echo "$c COLLECT FAILED"; tail -n 3 $L/01_collect_heldout_$c.log; continue; }
  CUDA_VISIBLE_DEVICES=0 $P scripts/03_encode.py --env $E --heldout-change $c > $L/03_encode_heldout_$c.log 2>&1
  tail -1 $L/03_encode_heldout_$c.log | grep -q DONE || { echo "$c ENCODE FAILED"; tail -n 3 $L/03_encode_heldout_$c.log; continue; }
  echo "$c held-out set ready $(date -u)"
done
df -h ~ | tail -1 | awk '{print "disk free", $4}'
echo "ALL DONE (carracing_data) $(date -u)"
