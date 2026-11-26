#!/bin/bash
# Stages 1-3 of .claude/EXPERIMENT_PLAN.md on cheetah: the main WTM memory with three repair configs, in the 5 one-motor
# and 5 massive worlds, prediction only (--skip-returns), then the fair test. Waits for mild_cheetah to end and for the
# file .claude/jobs/CODE_SYNCED_STAGES (made after the new code is copied here). Log runs/logs/stages123.log,
# end "ALL DONE (stages123)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
until grep -q "ALL DONE (mild_cheetah)" runs/logs/mild_cheetah.log && [ -f .claude/jobs/CODE_SYNCED_STAGES ]; do sleep 120; done
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/ -q > runs/logs/stages123_pytest.log 2>&1 || { echo "TESTS FAILED"; tail -n 20 runs/logs/stages123_pytest.log; exit 1; }
echo "tests: $(tail -n 1 runs/logs/stages123_pytest.log)"
# One run folder per stage, with the main WTM's trained memory and controller.
for s in s1 s2 s3; do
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
  for s in s1 s2 s3; do
    while [ $(jobs -rp | wc -l) -ge 6 ]; do sleep 20; done; run $s $c & sleep 15
  done
done
wait
for c in $WORLDS; do
  $P scripts/11_matched_heldout.py --env $E --change $c --workers 10 \
    --extra-runs world_theory_model_s1:world_theory_model,world_theory_model_s2:world_theory_model,world_theory_model_s3:world_theory_model \
    > $L/11_$c.log 2>&1 && echo "$c matched done $(date -u)" || echo "FAILED 11 $c"
done
echo "ALL DONE (stages123) $(date -u)"
