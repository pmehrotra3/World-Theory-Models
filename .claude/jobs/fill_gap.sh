#!/bin/bash
# Uses the idle cores between cheetah's World Models controller and cheetah's WTM memories: trains walker's World Models
# controller. controller_chain.sh finds its log ending in DONE and skips that training.
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2
until grep -q "^cheetah_run world_models controller done" runs/logs/controller_chain.log; do sleep 20; done
.venv/bin/python scripts/05_train_controller.py --env walker_walk --algo world_models --method cmaes --workers 60 > runs/logs/walker_walk/05_world_models.log 2>&1
echo "fill_gap finished $(date -u)"
