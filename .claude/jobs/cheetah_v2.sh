#!/bin/bash
# Cheetah rerun after the fixes of 2026-11-25: fix B is the main WTM, fair World Models adaptation, stricter repair,
# shared warm-up, both algorithms may continue from the previous round. Old results are archived, never deleted.
# Log: runs/logs/cheetah_v2.log.  End marker: "ALL DONE (cheetah_v2)".
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2,3
P=.venv/bin/python
E=cheetah_run
A=.claude/archive/cheetah_before_fixes_2026-11-25
# 1. Archive: the old adaptation results of every run, the old matched retest, and the old change-mode WTMs.
if [ ! -d $A ]; then
  mkdir -p $A
  for r in world_models world_theory_model world_theory_model_aux world_theory_model_direct world_theory_model_aux_direct world_theory_model_rollout world_theory_model_aux_rollout world_models_rollout; do
    [ -d runs/$E/$r/0/phase2 ] && { mkdir -p $A/phase2/$r; mv runs/$E/$r/0/phase2 $A/phase2/$r/; }
  done
  mv runs/$E/matched $A/matched
  mv runs/$E/world_theory_model $A/world_theory_model_change_mode
  mv runs/$E/world_theory_model_aux $A/world_theory_model_aux_change_mode
  mv runs/$E/world_theory_model_direct runs/$E/world_theory_model
  mv runs/$E/world_theory_model_aux_direct runs/$E/world_theory_model_aux
  echo "archived old cheetah results to $A $(date -u)"
fi
# 2. Tests must pass before anything runs.
CUDA_VISIBLE_DEVICES="" $P -m pytest tests/ -q > runs/logs/cheetah_v2_pytest.log 2>&1 || { echo "TESTS FAILED, stopping $(date -u)"; tail -n 20 runs/logs/cheetah_v2_pytest.log; exit 1; }
echo "tests passed: $(tail -n 1 runs/logs/cheetah_v2_pytest.log)"
# 3. Adaptation in the 5 massive worlds, 3 jobs at once (8 evaluation workers each).
run() { # $1 algo $2 change $3 extra
  n=runs/logs/$E/07_$1_$2$(echo "$3" | tr -d ' -').log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $E --algo $1 --change $2 $3 > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "$E $1 $2 $3 adapted $(date -u)"; return; }
    echo "$E $1 $2 $3 try $k FAILED $(date -u)"; tail -n 3 $n; sleep 60
  done
}
changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$E/experiment.yaml'))['phase2']['changes']))")
for a in world_models world_theory_model world_theory_model_aux; do
  for c in $changes; do
    while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done
    run $a $c "" & sleep 20
    if [ $c = SwapSides ] && [ $a != world_models ]; then
      while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done; run $a $c "--relink-first" & sleep 20
    fi
  done
done
wait
# 4. The fair retest of every adapted round.
for c in $changes; do
  $P scripts/11_matched_heldout.py --env $E --change $c --workers 10 > runs/logs/$E/11_$c.log 2>&1 && echo "$E $c matched done $(date -u)" || echo "FAILED 11 $c"
done
echo "ALL DONE (cheetah_v2) $(date -u)"
