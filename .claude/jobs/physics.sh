#!/bin/bash
# The three NEO ideas, user's request of 2026-11-28 ("do all three"):
#   1. sample and choose (NEO-S): 64 theories from the programmer, the 3 best on the fitting part start repairs
#      (configs/cheetah_run/stages/world_theory_model_s4d.yaml);
#   2. joint training of the World Theory Model and its programmer with NEO's state grounding (memory/joint.py);
#   3. practice-world episodes with wider physics and gravity (envs/cheetah_run/practice_worlds.py), no test value inside.
# Runs (each 3 repeats in the 10 cheetah worlds, one fair test in runs/cheetah_run/matched_physics/):
#   world_theory_model_sample   = old WTM + practice programmer + sampling (idea 1 alone)
#   world_models_physics        = World Models: 4000 more steps on puzzles of the training AND practice-world episodes,
#                                 with grounding (the same data and grounding as the WTM gets)
#   world_theory_model_joint    = WTM + programmer trained jointly (4000 steps) on the same data, with grounding,
#                                 repaired with sampling (ideas 1+2+3)
# Log runs/logs/physics.log, end "ALL DONE (physics)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E; S=runs/$E/shared/0
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/test_wtm_programmer.py tests/test_wtm_repair.py -q > runs/logs/physics_pytest.log 2>&1 \
  || { echo "TESTS FAILED"; tail -n 30 runs/logs/physics_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/physics_pytest.log)"
CUDA_VISIBLE_DEVICES="" $P -c "import envs, gymnasium; e = gymnasium.make('CheetahRunWM-Practice-v0'); o, i = e.reset(seed=1); print('practice world', i['world'])" \
  || { echo "PRACTICE ENV FAILED"; exit 1; }
# The run folders, with the trained models and controllers of the normal runs.
for pair in world_theory_model_sample:world_theory_model world_models_physics:world_models world_theory_model_joint:world_theory_model; do
  IFS=: read name source <<< "$pair"
  for r in "" _r1 _r2; do
    mkdir -p runs/$E/$name$r/0
    for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do
      [ -f runs/$E/$source/0/$f ] && cp --update=none runs/$E/$source/0/$f runs/$E/$name$r/0/
    done
  done
done
for r in "" _r1 _r2; do cp runs/$E/world_theory_model_practice/0/programmer.pt runs/$E/world_theory_model_sample$r/0/; done
run() { # $1 name $2 algo $3 repeat $4 change
  n=$L/07_$1_$4.log; extra=""
  [ "$2" = "world_theory_model" ] && extra="--repair-config configs/$E/stages/world_theory_model_s4d.yaml"
  $P scripts/07_adapt.py --env $E --algo $2 --run-name $1 --change $4 --repeat $3 $extra --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $4 adapted $(date -u)" || { echo "$1 $4 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
# Idea 1 alone needs no training: start it now (30 jobs, in the background of this script).
(
  for c in $WORLDS; do
    for k in 0 1 2; do
      name=world_theory_model_sample; [ $k -gt 0 ] && name=world_theory_model_sample_r$k
      while [ $(jobs -rp | wc -l) -ge 30 ]; do sleep 20; done; run $name world_theory_model $k $c & sleep 5
    done
  done
  wait
  echo "sampling runs done $(date -u)"
) &
SAMPLE_PID=$!
# Idea 3: 500 practice-world episodes (random policy, seeds 700000+), encoded with the trained VAE.
if [ ! -f $S/series_practice.npz ]; then
  $P scripts/01_collect.py --env $E --env-id CheetahRunWM-Practice-v0 --output-dir $S/episodes_practice --seed-offset 700000 \
    --num-episodes 500 --num-workers 40 > $L/01_collect_practice.log 2>&1
  tail -1 $L/01_collect_practice.log | grep -q DONE || { echo "COLLECT FAILED"; tail -n 5 $L/01_collect_practice.log; exit 1; }
  CUDA_VISIBLE_DEVICES=2 $P scripts/03_encode.py --env $E --episodes-dir $S/episodes_practice --output-name series_practice.npz \
    > $L/03_encode_practice.log 2>&1
  tail -1 $L/03_encode_practice.log | grep -q DONE || { echo "ENCODE FAILED"; tail -n 5 $L/03_encode_practice.log; exit 1; }
fi
grep "saved" $L/03_encode_practice.log | tail -1
echo "practice worlds collected $(date -u)"
# Ideas 2+3: both agents practise on the same data with the same grounding.
CUDA_VISIBLE_DEVICES=3 $P scripts/04_train_memory.py --env $E --algo world_models --run-name world_models_physics \
  --init-from runs/$E/world_models/0/memory.pt --practice --grounding --extra-series $S/series_practice.npz \
  > $L/04_physics_world_models.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P scripts/04_train_memory.py --env $E --algo world_theory_model --run-name world_theory_model_joint \
  --train-joint --grounding --programmer-from runs/$E/world_theory_model_practice/0/programmer.pt \
  --practice-series $S/series_practice.npz > $L/04_joint_world_theory_model.log 2>&1 &
wait $(jobs -rp | grep -v "^$SAMPLE_PID$")
tail -1 $L/04_physics_world_models.log | grep -q DONE || { echo "WM PHYSICS FAILED"; tail -n 5 $L/04_physics_world_models.log; exit 1; }
tail -1 $L/04_joint_world_theory_model.log | grep -q DONE || { echo "JOINT FAILED"; tail -n 5 $L/04_joint_world_theory_model.log; exit 1; }
grep "held-out at step" $L/04_physics_world_models.log | tail -1
grep "joint step" $L/04_joint_world_theory_model.log | tail -1
for r in _r1 _r2; do
  cp runs/$E/world_models_physics/0/memory.pt runs/$E/world_models_physics$r/0/memory.pt
  cp runs/$E/world_theory_model_joint/0/memory.pt runs/$E/world_theory_model_joint/0/programmer.pt runs/$E/world_theory_model_joint$r/0/
done
echo "practice training done $(date -u)"
# Adaptation of the two practised agents (60 jobs; the sampling runs may still be going, so at most 40 here).
for c in $WORLDS; do
  for pair in world_models_physics:world_models world_theory_model_joint:world_theory_model; do
    IFS=: read base algo <<< "$pair"
    for k in 0 1 2; do
      name=$base; [ $k -gt 0 ] && name=${base}_r$k
      while [ $(jobs -rp | wc -l) -ge 41 ]; do sleep 20; done; run $name $algo $k $c & sleep 5
    done
  done
done
wait
echo "adaptation done $(date -u)"
# One fair test of everything (3 repeats each).
EXTRA=""
for base in world_models:world_models world_theory_model:world_theory_model world_models_practice:world_models \
  world_theory_model_practice:world_theory_model world_theory_model_sample:world_theory_model \
  world_models_physics:world_models world_theory_model_joint:world_theory_model; do
  IFS=: read name algo <<< "$base"
  for r in "" _r1 _r2; do
    [ "$name$r" = "world_models" ] || [ "$name$r" = "world_theory_model" ] || EXTRA="$EXTRA,$name$r:$algo"
  done
done
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs ${EXTRA#,} --output-folder matched_physics \
      > $L/08_fair_test_physics_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (physics) $(date -u)"
