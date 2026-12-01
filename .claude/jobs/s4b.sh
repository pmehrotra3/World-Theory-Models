#!/bin/bash
# Stage 4b of .claude/EXPERIMENT_PLAN.md on cheetah: stage 4 with a 10% margin for the programmer's proposal, in the
# 10 worlds, prediction only, then the fair test next to World Models and stages 0 and 4 (runs/cheetah_run/matched_s4b/).
# Waits for the programmer training. Log runs/logs/s4b.log, end "ALL DONE (s4b)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
until tail -1 $L/04_train_programmer.log | grep -q "DONE\|FAILED"; do sleep 60; done
tail -1 $L/04_train_programmer.log | grep -q DONE || { echo "PROGRAMMER TRAINING FAILED"; exit 1; }
grep "programmer step" $L/04_train_programmer.log | tail -2
R=runs/$E/world_theory_model_s4b/0; mkdir -p $R
for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml programmer.pt; do
  [ -f runs/$E/world_theory_model/0/$f ] && cp --update=none runs/$E/world_theory_model/0/$f $R/
done
run() { # $1 change
  n=$L/07_world_theory_model_s4b_$1.log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $E --algo world_theory_model --run-name world_theory_model_s4b --change $1 \
      --repair-config configs/$E/stages/world_theory_model_s4b.yaml --skip-returns > $n 2>&1
    tail -1 $n | grep -q DONE && { echo "s4b $1 adapted $(date -u)"; return; }
    echo "s4b $1 try $k FAILED $(date -u)"; tail -n 3 $n; sleep 60
  done
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do run $c & sleep 15; done
wait
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs world_theory_model_s4:world_theory_model,world_theory_model_s4b:world_theory_model \
      --output-folder matched_s4b > $L/08_fair_test_s4b_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (s4b) $(date -u)"
