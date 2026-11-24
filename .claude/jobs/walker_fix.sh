#!/bin/bash
# Walker's new re-link world (SwapHipKnee): held-out episodes, encoding, and the 100-episode evaluations (8 workers).
cd ~/world_theory_models
export RENDER_DEVICES=3
P=.venv/bin/python; L=runs/logs/walker_walk
$P scripts/01_collect.py --env walker_walk --num-workers 8 --heldout-change SwapHipKnee > $L/01_collect_heldout_SwapHipKnee.log 2>&1
$P scripts/03_encode.py --env walker_walk --heldout-change SwapHipKnee > $L/03_encode_heldout_SwapHipKnee.log 2>&1
for a in world_models world_theory_model world_theory_model_aux; do $P scripts/06_evaluate.py --env walker_walk --algo $a --workers 8 --env-id WalkerWalkWM-SwapHipKnee-v0 > $L/06_${a}_SwapHipKnee.log 2>&1; grep -h "EVAL RESULT" $L/06_${a}_SwapHipKnee.log | cut -c23-160; done
echo "walker_fix done $(date -u)"
