#!/bin/bash
# Both agents practise on the same puzzles (crossed, dead, weak, reversed commands made from the normal training
# episodes; the "practice" section of configs/cheetah_run/experiment.yaml), then both adapt in the 10 real broken
# cheetah worlds, 3 repeats each, and one fair test compares everything (runs/cheetah_run/matched_practice/).
#   World Models: its trained MDN-RNN trains 4000 more steps on the puzzles (04 --practice) -> world_models_practice.
#   WTM: its theory programmer trains on the puzzles (04 --train-programmer) -> world_theory_model_practice, repaired
#   with configs/cheetah_run/stages/world_theory_model_s4c.yaml.
# Waits for noise.sh (cores). Log runs/logs/practice.log, end "ALL DONE (practice)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/test_wtm_programmer.py tests/test_wtm_repair.py -q > runs/logs/practice_pytest.log 2>&1 \
  || { echo "TESTS FAILED"; tail -n 20 runs/logs/practice_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/practice_pytest.log)"
# The run folders, with the trained models and controllers of the normal runs.
for pair in world_models_practice:world_models world_theory_model_practice:world_theory_model; do
  IFS=: read name source <<< "$pair"
  for r in "" _r1 _r2; do
    mkdir -p runs/$E/$name$r/0
    for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do
      [ -f runs/$E/$source/0/$f ] && cp --update=none runs/$E/$source/0/$f runs/$E/$name$r/0/
    done
  done
done
# 1. Practice. World Models' memory.pt is replaced by the practised one (the copy above is only its start).
CUDA_VISIBLE_DEVICES=3 $P scripts/04_train_memory.py --env $E --algo world_models --run-name world_models_practice \
  --init-from runs/$E/world_models/0/memory.pt --practice > $L/04_practice_world_models.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P scripts/04_train_memory.py --env $E --algo world_theory_model --run-name world_theory_model_practice \
  --train-programmer > $L/04_practice_programmer.log 2>&1 &
wait
tail -1 $L/04_practice_world_models.log | grep -q DONE || { echo "WM PRACTICE FAILED"; tail -n 5 $L/04_practice_world_models.log; exit 1; }
tail -1 $L/04_practice_programmer.log | grep -q DONE || { echo "PROGRAMMER FAILED"; tail -n 5 $L/04_practice_programmer.log; exit 1; }
grep "held-out at step" $L/04_practice_world_models.log | tail -1
grep "programmer step" $L/04_practice_programmer.log | tail -1
for r in _r1 _r2; do
  cp runs/$E/world_models_practice/0/memory.pt runs/$E/world_models_practice$r/0/memory.pt
  cp runs/$E/world_theory_model_practice/0/programmer.pt runs/$E/world_theory_model_practice$r/0/
done
echo "practice done $(date -u)"
# 2. Adaptation, after noise.sh has freed the cores.
until grep -q "ALL DONE (noise)" runs/logs/noise.log; do sleep 120; done
run() { # $1 name $2 algo $3 repeat $4 change
  n=$L/07_$1_$4.log; extra=""
  [ "$2" = "world_theory_model" ] && extra="--repair-config configs/$E/stages/world_theory_model_s4c.yaml"
  $P scripts/07_adapt.py --env $E --algo $2 --run-name $1 --change $4 --repeat $3 $extra --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $4 adapted $(date -u)" || { echo "$1 $4 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  for algo in world_models world_theory_model; do
    for k in 0 1 2; do
      name=${algo}_practice; [ $k -gt 0 ] && name=${algo}_practice_r$k
      while [ $(jobs -rp | wc -l) -ge 60 ]; do sleep 20; done; run $name $algo $k $c & sleep 5
    done
  done
done
wait
# 3. One fair test of everything: normal runs (3 repeats), stage 4b (3 repeats) and the practised runs (3 repeats).
EXTRA=""
for name in world_models_r1:world_models world_models_r2:world_models world_theory_model_r1:world_theory_model \
  world_theory_model_r2:world_theory_model world_theory_model_s4b:world_theory_model world_theory_model_s4b_r1:world_theory_model \
  world_theory_model_s4b_r2:world_theory_model world_models_practice:world_models world_models_practice_r1:world_models \
  world_models_practice_r2:world_models world_theory_model_practice:world_theory_model \
  world_theory_model_practice_r1:world_theory_model world_theory_model_practice_r2:world_theory_model; do EXTRA="$EXTRA,$name"; done
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs ${EXTRA#,} --output-folder matched_practice \
      > $L/08_fair_test_practice_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (practice) $(date -u)"
