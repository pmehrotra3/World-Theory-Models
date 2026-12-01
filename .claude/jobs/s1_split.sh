#!/bin/bash
# Stage 1 split into its parts (.claude/EXPERIMENT_PLAN.md): s1a spare rules + repeated new rules, s1b joint settings
# alone, s1c joint settings with the re-link edit first. Cheetah, 10 worlds, prediction only. Then, after stages123 and
# s3_redo are done (they write the same matched/<change>.csv), the fair test of every stage together.
# Log runs/logs/s1_split.log, end "ALL DONE (s1_split)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
STAGES="s1a s1b s1c"
# One run folder per part, with the main WTM's trained memory and controller.
for s in $STAGES; do
  R=runs/$E/world_theory_model_$s/0; mkdir -p $R
  for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do [ -f runs/$E/world_theory_model/0/$f ] && cp -n runs/$E/world_theory_model/0/$f $R/; done
done
run() { # $1 stage $2 change
  n=$L/07_world_theory_model_$1_$2.log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $E --algo world_theory_model --run-name world_theory_model_$1 --change $2 \
      --repair-config configs/$E/stages/world_theory_model_$1.yaml --skip-returns > $n 2>&1
    tail -1 $n | grep -q DONE && { echo "$1 $2 adapted $(date -u)"; return; }
    echo "$1 $2 try $k FAILED $(date -u)"; tail -n 3 $n; sleep 60
  done
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  for s in $STAGES; do
    while [ $(jobs -rp | wc -l) -ge 30 ]; do sleep 20; done; run $s $c & sleep 15
  done
done
wait
until grep -q "ALL DONE (stages123)" runs/logs/stages123.log && grep -q "ALL DONE (s3_redo)" runs/logs/s3_redo.log; do sleep 120; done
EXTRA=""
for s in s1 s2 s3 $STAGES; do EXTRA="$EXTRA,world_theory_model_$s:world_theory_model"; done
for c in $WORLDS; do
  $P scripts/08_fair_test.py --env $E --change $c --workers 10 --extra-runs ${EXTRA#,} \
    > $L/08_fair_test_all_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c"
done
echo "ALL DONE (s1_split) $(date -u)"
