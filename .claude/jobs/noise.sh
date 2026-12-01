#!/bin/bash
# How much does the fair test move with the random numbers alone? Repeats 1 and 2 of World Models, stage 0 and stage 4b
# on cheetah (same trained models, world, warm-up, actions and held-out set; other sampled latents and fine-tuning
# batches), 10 worlds, prediction only, then one fair test of all of them (runs/cheetah_run/matched_noise/).
# Log runs/logs/noise.log, end "ALL DONE (noise)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
# name source-run algo repair-config(or -)
SETS="world_models_r1:world_models:world_models:- world_models_r2:world_models:world_models:-
world_theory_model_r1:world_theory_model:world_theory_model:- world_theory_model_r2:world_theory_model:world_theory_model:-
world_theory_model_s4b_r1:world_theory_model_s4b:world_theory_model:configs/$E/stages/world_theory_model_s4b.yaml
world_theory_model_s4b_r2:world_theory_model_s4b:world_theory_model:configs/$E/stages/world_theory_model_s4b.yaml"
for set in $SETS; do
  IFS=: read name source algo config <<< "$set"
  mkdir -p runs/$E/$name/0
  for f in memory.pt policy.pt memory_config_used.yaml controller_config_used.yaml programmer.pt; do
    [ -f runs/$E/$source/0/$f ] && cp --update=none runs/$E/$source/0/$f runs/$E/$name/0/
  done
done
run() { # $1 name $2 algo $3 config $4 change
  n=$L/07_$1_$4.log; extra=""; [ "$3" != "-" ] && extra="--repair-config $3"
  repeat=${1##*_r}
  $P scripts/07_adapt.py --env $E --algo $2 --run-name $1 --change $4 --repeat $repeat $extra --skip-returns > $n 2>&1
  tail -1 $n | grep -q DONE && echo "$1 $4 adapted $(date -u)" || { echo "$1 $4 FAILED $(date -u)"; tail -n 3 $n; }
}
WORLDS="Swap03 Weak3 Disable0 Flip0 LowFriction DisableHalf WeakAll SwapSides FlipAll HeavyGravity"
for c in $WORLDS; do
  for set in $SETS; do
    IFS=: read name source algo config <<< "$set"
    while [ $(jobs -rp | wc -l) -ge 60 ]; do sleep 20; done; run $name $algo $config $c & sleep 5
  done
done
wait
EXTRA=world_theory_model_s4b:world_theory_model
for set in $SETS; do IFS=: read name source algo config <<< "$set"; EXTRA="$EXTRA,$name:$algo"; done
for c in $WORLDS; do
  ( $P scripts/08_fair_test.py --env $E --change $c --workers 8 --extra-runs $EXTRA --output-folder matched_noise \
      > $L/08_fair_test_noise_$c.log 2>&1 && echo "$c fair test done $(date -u)" || echo "FAILED fair test $c" ) &
  sleep 10
done
wait
echo "ALL DONE (noise) $(date -u)"
