#!/bin/bash
# NEO's use of the programmer (user, 2026-11-29: "do whatever neo done"): the jointly trained WTM and programmer
# (world_theory_model_joint) adapt with configs/cheetah_run/stages/world_theory_model_s4e.yaml: below 20 transitions
# the programmer's theory is used as it is; from 20 on it is one more start of the repair. 3 repeats x 10 worlds.
# After wm_fix.sh, one fair test of everything in runs/cheetah_run/matched_neo/. Log runs/logs/neo.log, end "ALL DONE (neo)".
cd ~/world_theory_models
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/test_wtm_programmer.py tests/test_wtm_repair.py -q > runs/logs/neo_pytest.log 2>&1 \
  || { echo "TESTS FAILED"; tail -n 30 runs/logs/neo_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/neo_pytest.log)"
for r in "" _r1 _r2; do
  mkdir -p runs/$E/world_theory_model_neo$r/0
  for f in memory.pt programmer.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do
    cp --update=none runs/$E/world_theory_model_joint/0/$f runs/$E/world_theory_model_neo$r/0/ 2>/dev/null
  done
done
run() { # $1 name $2 repeat $3 change
  n=$L/07_$1_$3.log
  $P scripts/07_adapt.py --env $E --algo world_theory_model --run-name $1 --change $3 --repeat $2 \
    --repair-config configs/$E/stages/world_theory_model_s4e.yaml --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $3 adapted $(date -u)" || { echo "$1 $3 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  for k in 0 1 2; do
    name=world_theory_model_neo; [ $k -gt 0 ] && name=world_theory_model_neo_r$k
    while [ $(jobs -rp | wc -l) -ge 30 ]; do sleep 20; done; run $name $k $c & sleep 5
  done
done
wait
echo "adaptation done $(date -u)"
until grep -q "ALL DONE (wm_fix)" runs/logs/wm_fix.log; do sleep 120; done
EXTRA=""
for base in world_models_practice:world_models world_models_physics2:world_models world_models_physics_nog:world_models \
  world_theory_model_practice:world_theory_model world_theory_model_joint:world_theory_model world_theory_model_neo:world_theory_model; do
  IFS=: read name algo <<< "$base"
  for r in "" _r1 _r2; do EXTRA="$EXTRA,$name$r:$algo"; done
done
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs ${EXTRA#,} --output-folder matched_neo \
      > $L/08_fair_test_neo_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (neo) $(date -u)"
