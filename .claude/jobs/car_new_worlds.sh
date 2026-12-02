#!/bin/bash
# Runs ON FAISTOS: the held-out data of the three new CarRacing worlds (StuckRight, AlwaysGas, NoSteer): 20 held-out
# episodes each (scripts/01_collect.py --heldout-change), encoded with the car's VAE (scripts/03_encode.py), after the
# environment tests. Then packs runs/carracing/shared/0 for the cluster (~/chtc_inputs/shared_carracing.tar.gz).
# Log: runs/logs/car_new_worlds.log, ends with "ALL DONE (car_new_worlds)".
cd ~/world_theory_models
export CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy
PY=.venv/bin/python
echo "== env tests ($(date +%H:%M:%S))"
taskset -c 0-39 $PY -m pytest tests/test_envs.py -q -p no:warnings 2>&1 | tail -n 2
for C in StuckRight AlwaysGas NoSteer; do
  echo "== collect $C ($(date +%H:%M:%S))"
  taskset -c 0-39 $PY scripts/01_collect.py --env carracing --heldout-change $C --num-workers 20 2>&1 | tail -n 2
  echo "== encode $C ($(date +%H:%M:%S))"
  taskset -c 0-39 $PY scripts/03_encode.py --env carracing --heldout-change $C 2>&1 | tail -n 2
done
ls -la runs/carracing/shared/0/series_heldout_StuckRight.npz runs/carracing/shared/0/series_heldout_AlwaysGas.npz runs/carracing/shared/0/series_heldout_NoSteer.npz
S=runs/carracing/shared/0
tar czf ~/chtc_inputs/shared_carracing.tar.gz $S/vae.pt $S/series.npz $S/series_normal*.npz $S/series_heldout_*.npz $S/series_matched_*.npz
ls -la ~/chtc_inputs/shared_carracing.tar.gz
echo "ALL DONE (car_new_worlds)"
