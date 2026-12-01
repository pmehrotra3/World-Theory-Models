#!/bin/bash
# Quick confirmation of the strict setting (user, 2026-11-30): NO training on randomised worlds for either agent.
# Both memories are trained on 1000 NORMAL-world episodes only (random policy, seeds 600000+, the current VAE), then
# adapted in the 10 cheetah worlds (1 repeat, prediction only, random exploration actions) and fairly tested.
#   world_models_normal        = World Models trained on the normal world only
#   world_theory_model_normal  = World Theory Model trained on the normal world only, search-only repair
# Log runs/logs/normal.log, end "ALL DONE (normal)". Fair test in runs/cheetah_run/matched_normal/.
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E; S=runs/$E/shared/0
CUDA_VISIBLE_DEVICES="" $P -m pytest tests -q > runs/logs/normal_pytest.log 2>&1 \
  || { echo "TESTS FAILED"; tail -n 30 runs/logs/normal_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/normal_pytest.log)"
# 1. 1000 normal-world episodes (seeds 600000+, apart from the 100 of series_normal.npz at 500000+), encoded with the
#    current VAE; the last 5% held out, as in series.npz.
if [ ! -f $S/series_normal1000.npz ]; then
  $P scripts/01_collect.py --env $E --normal-world --num-episodes 1000 --seed-offset 600000 \
    --output-dir $S/episodes_normal1000 --num-workers 40 > $L/01_collect_normal1000.log 2>&1
  tail -1 $L/01_collect_normal1000.log | grep -q DONE || { echo "COLLECT FAILED"; tail -n 5 $L/01_collect_normal1000.log; exit 1; }
  CUDA_VISIBLE_DEVICES=2 $P scripts/03_encode.py --env $E --episodes-dir $S/episodes_normal1000 \
    --output-name series_normal1000.npz --heldout-fraction 0.05 > $L/03_encode_normal1000.log 2>&1
  tail -1 $L/03_encode_normal1000.log | grep -q DONE || { echo "ENCODE FAILED"; tail -n 5 $L/03_encode_normal1000.log; exit 1; }
fi
echo "normal-world data ready $(date -u)"
# 2. Both memories on the same data, the same budget (4000 steps), one GPU each.
CUDA_VISIBLE_DEVICES=3 $P scripts/04_train_memory.py --env $E --algo world_models --run-name world_models_normal \
  --series series_normal1000.npz > $L/04_normal_world_models.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P scripts/04_train_memory.py --env $E --algo world_theory_model --run-name world_theory_model_normal \
  --series series_normal1000.npz > $L/04_normal_world_theory_model.log 2>&1 &
wait
tail -1 $L/04_normal_world_models.log | grep -q DONE || { echo "WM TRAINING FAILED"; tail -n 5 $L/04_normal_world_models.log; exit 1; }
tail -1 $L/04_normal_world_theory_model.log | grep -q DONE || { echo "WTM TRAINING FAILED"; tail -n 5 $L/04_normal_world_theory_model.log; exit 1; }
grep "held-out at step" $L/04_normal_world_models.log | tail -1
grep "held-out at step\|WTM after training" $L/04_normal_world_theory_model.log | tail -2
echo "memories trained $(date -u)"
# 07 loads a controller file but drives the real episodes with random actions (buffer_actions: exploration), so the
# old controllers are copied only so that the file exists (returns are skipped).
for pair in world_models_normal:world_models world_theory_model_normal:world_theory_model; do
  IFS=: read name source <<< "$pair"
  for f in policy.pt controller_config_used.yaml; do cp --update=none runs/$E/$source/0/$f runs/$E/$name/0/; done
done
# 3. Adaptation in the 10 worlds, 1 repeat, prediction only (20 jobs at once).
run() { # $1 name $2 algo $3 change
  n=$L/07_$1_$3.log
  $P scripts/07_adapt.py --env $E --algo $2 --run-name $1 --change $3 --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $3 adapted $(date -u)" || { echo "$1 $3 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  run world_models_normal world_models $c & sleep 5
  run world_theory_model_normal world_theory_model $c & sleep 5
done
wait
echo "adaptation done $(date -u)"
# 4. The fair test (the old randomised-world runs world_models and world_theory_model are included for reference).
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 \
      --extra-runs world_models_normal:world_models,world_theory_model_normal:world_theory_model --output-folder matched_normal \
      > $L/08_fair_test_normal_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (normal) $(date -u)"
