#!/bin/bash
# Runs ON FAISTOS: the held-out data of the StuckLeft CarRacing world (20 episodes, encoded), the env tests, and the
# shared pack for the cluster. Log: runs/logs/car_left.log, ends with "ALL DONE (car_left)".
cd ~/world_theory_models
export CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy
PY=.venv/bin/python
taskset -c 0-39 $PY -m pytest tests/test_envs.py -q -p no:warnings 2>&1 | tail -n 1
taskset -c 0-39 $PY scripts/01_collect.py --env carracing --heldout-change StuckLeft --num-workers 20 2>&1 | tail -n 1
taskset -c 0-39 $PY scripts/03_encode.py --env carracing --heldout-change StuckLeft 2>&1 | tail -n 1
S=runs/carracing/shared/0
tar czf ~/chtc_inputs/shared_carracing.tar.gz $S/vae.pt $S/series.npz $S/series_normal*.npz $S/series_heldout_*.npz $S/series_matched_*.npz
tar czf ~/chtc_inputs/code.tar.gz --exclude __pycache__ algorithms configs envs scripts tests cluster
echo "ALL DONE (car_left)"
