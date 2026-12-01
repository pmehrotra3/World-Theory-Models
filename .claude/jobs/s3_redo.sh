#!/bin/bash
# Reruns the stage 3 worlds that failed before the vote fix (empty buffer at n = 0), then, after stages123 has ended,
# redoes the fair test of those worlds so stage 3 is included. Log runs/logs/s3_redo.log, end "ALL DONE (s3_redo)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
for c in Swap03 Weak3 Disable0 Flip0; do
  ( n=$L/07_world_theory_model_s3_$c.log
    $P scripts/07_adapt.py --env $E --algo world_theory_model --run-name world_theory_model_s3 --change $c \
      --repair-config configs/$E/stages/world_theory_model_s3.yaml --skip-returns > $n 2>&1
    tail -1 $n | grep -q DONE && echo "s3 $c adapted $(date -u)" || echo "s3 $c FAILED $(date -u)" ) &
  sleep 15
done
wait
until grep -q "ALL DONE (stages123)" runs/logs/stages123.log; do sleep 120; done
for c in Swap03 Weak3 Disable0 Flip0; do
  $P scripts/08_fair_test.py --env $E --change $c --workers 10 \
    --extra-runs world_theory_model_s1:world_theory_model,world_theory_model_s2:world_theory_model,world_theory_model_s3:world_theory_model \
    > $L/08_fair_test_s3redo_$c.log 2>&1 && echo "$c matched done $(date -u)" || echo "FAILED fair test $c"
done
echo "ALL DONE (s3_redo) $(date -u)"
