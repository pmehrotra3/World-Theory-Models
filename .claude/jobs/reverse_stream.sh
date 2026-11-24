#!/bin/bash
# Second controller stream from the other end (24 workers, drawn on GPU 0): reacher's three controllers. controller_chain
# skips a controller whose log ends in DONE. It must be finished before the chain reaches reacher.
cd ~/world_theory_models
export RENDER_DEVICES=3
for a in world_models world_theory_model world_theory_model_aux; do
  .venv/bin/python scripts/05_train_controller.py --env reacher_easy --algo $a --method cmaes --workers 24 > runs/logs/reacher_easy/05_$a.log 2>&1
  echo "reacher $a $(tail -1 runs/logs/reacher_easy/05_$a.log | cut -c1-60) $(date -u)"
done
echo "reverse stream finished"
