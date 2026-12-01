#!/bin/bash
# Ablation for the strict setting: the normal-world-only World Theory Model (world_theory_model_normal, trained by
# normal.sh) adapted WITHOUT the motor knobs (stages/world_theory_model_noknobs.yaml), 10 worlds x 1 repeat, prediction
# only; then the fair test of all three normal-world runs again into runs/cheetah_run/matched_normal/.
# Waits for normal.sh ("ALL DONE (normal)"). Log runs/logs/normal_noknobs.log, end "ALL DONE (normal_noknobs)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
while ! grep -q "ALL DONE (normal)" runs/logs/normal.log 2>/dev/null; do sleep 120; done
echo "normal.sh finished, starting $(date -u)"
mkdir -p runs/$E/world_theory_model_normal_noknobs/0
for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml; do
  cp --update=none runs/$E/world_theory_model_normal/0/$f runs/$E/world_theory_model_normal_noknobs/0/
done
run() { # $1 change
  n=$L/07_world_theory_model_normal_noknobs_$1.log
  $P scripts/07_adapt.py --env $E --algo world_theory_model --run-name world_theory_model_normal_noknobs --change $1 \
    --repair-config configs/$E/stages/world_theory_model_noknobs.yaml --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "noknobs $1 adapted $(date -u)" || { echo "noknobs $1 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do run $c & sleep 5; done
wait
echo "adaptation done $(date -u)"
EXTRA="world_models_normal:world_models,world_theory_model_normal:world_theory_model,world_theory_model_normal_noknobs:world_theory_model"
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs $EXTRA --output-folder matched_normal \
      > $L/08_fair_test_normal2_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (normal_noknobs) $(date -u)"
