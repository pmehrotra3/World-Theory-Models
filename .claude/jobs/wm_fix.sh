#!/bin/bash
# World Models after physics practice, corrected (2026-11-29). world_models_physics grounded the MIXTURE MEAN and broke
# (10-step error worse than "nothing changes"), so it is not a fair rival. Two new runs, same data and steps:
#   world_models_physics2    = puzzles of training + practice-world episodes, grounding on the most likely Gaussian
#   world_models_physics_nog = the same without grounding
# Then 3 repeats x 10 worlds, and one fair test with the earlier runs in runs/cheetah_run/matched_wm_fix/.
# Log runs/logs/wm_fix.log, end "ALL DONE (wm_fix)".
cd ~/world_theory_models
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E; S=runs/$E/shared/0
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/test_wtm_programmer.py -q > runs/logs/wm_fix_pytest.log 2>&1 \
  || { echo "TESTS FAILED"; tail -n 30 runs/logs/wm_fix_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/wm_fix_pytest.log)"
for name in world_models_physics2 world_models_physics_nog; do
  for r in "" _r1 _r2; do
    mkdir -p runs/$E/$name$r/0
    for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do
      [ -f runs/$E/world_models/0/$f ] && cp --update=none runs/$E/world_models/0/$f runs/$E/$name$r/0/
    done
  done
done
CUDA_VISIBLE_DEVICES=3 $P scripts/04_train_memory.py --env $E --algo world_models --run-name world_models_physics2 \
  --init-from runs/$E/world_models/0/memory.pt --practice --grounding --extra-series $S/series_practice.npz \
  > $L/04_physics2_world_models.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P scripts/04_train_memory.py --env $E --algo world_models --run-name world_models_physics_nog \
  --init-from runs/$E/world_models/0/memory.pt --practice --extra-series $S/series_practice.npz \
  > $L/04_physics_nog_world_models.log 2>&1 &
wait
for name in physics2 physics_nog; do
  tail -1 $L/04_${name}_world_models.log | grep -q DONE || { echo "$name FAILED"; tail -n 5 $L/04_${name}_world_models.log; exit 1; }
  grep "held-out at step" $L/04_${name}_world_models.log | tail -1
done
for name in world_models_physics2 world_models_physics_nog; do
  for r in _r1 _r2; do cp runs/$E/$name/0/memory.pt runs/$E/$name$r/0/memory.pt; done
done
echo "training done $(date -u)"
run() { # $1 name $2 repeat $3 change
  n=$L/07_$1_$3.log
  $P scripts/07_adapt.py --env $E --algo world_models --run-name $1 --change $3 --repeat $2 --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $3 adapted $(date -u)" || { echo "$1 $3 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  for base in world_models_physics2 world_models_physics_nog; do
    for k in 0 1 2; do
      name=$base; [ $k -gt 0 ] && name=${base}_r$k
      while [ $(jobs -rp | wc -l) -ge 60 ]; do sleep 20; done; run $name $k $c & sleep 5
    done
  done
done
wait
echo "adaptation done $(date -u)"
EXTRA=""
for base in world_models_practice:world_models world_models_physics:world_models world_models_physics2:world_models \
  world_models_physics_nog:world_models world_theory_model_practice:world_theory_model world_theory_model_joint:world_theory_model; do
  IFS=: read name algo <<< "$base"
  for r in "" _r1 _r2; do EXTRA="$EXTRA,$name$r:$algo"; done
done
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs ${EXTRA#,} --output-folder matched_wm_fix \
      > $L/08_fair_test_wm_fix_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (wm_fix) $(date -u)"
