#!/bin/bash
# As each cheetah memory variant is done: the error table, then its controller (24 workers, drawn on GPU 0), then its
# evaluation in the normal world and in the massive worlds. Log: variants_controllers.log
cd ~/world_theory_models
export RENDER_DEVICES=3
P=.venv/bin/python; L=runs/logs/cheetah_run
changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/cheetah_run/experiment.yaml'))['phase2']['changes']))")
for v in world_models_rollout world_theory_model_rollout world_theory_model_aux_rollout world_theory_model_direct world_theory_model_aux_direct; do
  until tail -n 1 $L/04_train_memory_$v.log 2>/dev/null | grep -q DONE; do grep -q "ALL DONE (variants)" runs/logs/variants.log && break; sleep 60; done
  tail -n 1 $L/04_train_memory_$v.log | grep -q DONE || { echo "$v has no memory, skipped"; continue; }
  $P .claude/jobs/variants_errors.py > $L/variants_errors.log 2>&1
  a=$(echo $v | sed 's/_rollout$//; s/_direct$//')
  $P scripts/05_train_controller.py --env cheetah_run --algo $a --run-name $v --method cmaes --workers 14 > $L/05_$v.log 2>&1 || { echo "FAILED 05 $v"; continue; }
  $P scripts/06_evaluate.py --env cheetah_run --algo $a --run-name $v --workers 14 > $L/06_$v.log 2>&1
  for c in $changes; do $P scripts/06_evaluate.py --env cheetah_run --algo $a --run-name $v --workers 14 --env-id CheetahRunWM-$c-v0 > $L/06_${v}_$c.log 2>&1; done
  echo "$v controller and evaluations done $(date -u)"
done
$P .claude/jobs/variants_errors.py > $L/variants_errors.log 2>&1
echo "ALL DONE (variants controllers) $(date -u)"
