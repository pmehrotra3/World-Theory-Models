#!/bin/bash
# Controllers (18 workers each, two at a time) and evaluations of the cheetah memory variants; then the massive-world
# adaptation (2 jobs at once) of the direct WTM. $1 = PID of the World Models + fix A controller that was already running.
# Log: variants2.log
cd ~/world_theory_models
export RENDER_DEVICES=3,0
P=.venv/bin/python; L=runs/logs/cheetah_run
changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/cheetah_run/experiment.yaml'))['phase2']['changes']))")
evals() { # $1 algo, $2 run
  $P scripts/06_evaluate.py --env cheetah_run --algo $1 --run-name $2 --workers 10 > $L/06_$2.log 2>&1
  for c in $changes; do $P scripts/06_evaluate.py --env cheetah_run --algo $1 --run-name $2 --workers 10 --env-id CheetahRunWM-$c-v0 > $L/06_${2}_$c.log 2>&1; done
  echo "$2 evaluated $(date -u)"
}
one() { # $1 algo, $2 run
  until tail -n 1 $L/04_train_memory_$2.log 2>/dev/null | grep -q DONE; do grep -q "ALL DONE (variants)" runs/logs/variants.log && break; sleep 60; done
  tail -n 1 $L/05_$2.log 2>/dev/null | grep -q DONE || $P scripts/05_train_controller.py --env cheetah_run --algo $1 --run-name $2 --method cmaes --workers 18 > $L/05_$2.log 2>&1 || { echo "FAILED 05 $2"; return; }
  evals $1 $2
}
( while kill -0 $1 2>/dev/null; do sleep 30; done; evals world_models world_models_rollout ) &
one world_theory_model world_theory_model_direct &
one world_theory_model world_theory_model_rollout &
wait
one world_theory_model_aux world_theory_model_aux_rollout &
one world_theory_model_aux world_theory_model_aux_direct &
wait
$P .claude/jobs/variants_errors.py > $L/variants_errors.log 2>&1
for c in $changes; do
  while [ $(jobs -rp | wc -l) -ge 2 ]; do sleep 30; done
  $P scripts/07_adapt.py --env cheetah_run --algo world_theory_model --run-name world_theory_model_direct --change $c > $L/07_world_theory_model_direct_$c.log 2>&1 &
  sleep 20
done
$P scripts/07_adapt.py --env cheetah_run --algo world_theory_model --run-name world_theory_model_direct --change SwapSides --relink-first > $L/07_world_theory_model_direct_SwapSidesrelinkfirst.log 2>&1
wait
echo "ALL DONE (variants2) $(date -u)"
