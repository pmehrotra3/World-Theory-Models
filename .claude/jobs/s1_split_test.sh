#!/bin/bash
# Fair test of the stage 1 parts (s1a, s1b, s1c) next to World Models, stage 0 and stage 1, written to
# runs/cheetah_run/matched_s1split/ so it does not clash with the stages123 fair test. Log runs/logs/s1_split_test.log,
# end "ALL DONE (s1_split_test)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
EXTRA=world_theory_model_s1:world_theory_model,world_theory_model_s1a:world_theory_model,world_theory_model_s1b:world_theory_model,world_theory_model_s1c:world_theory_model
for c in Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs $EXTRA --output-folder matched_s1split \
      > $L/08_fair_test_s1split_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (s1_split_test) $(date -u)"
