#!/bin/bash
# Redo of reacher_easy after the damping fix: data (30 workers) -> VAE -> encode -> three memories on the GPUs. The old
# data, models and logs were moved to .claude/archive. The controller chain picks reacher up when it gets there.
cd ~/world_theory_models
export RENDER_DEVICES=0,1,2
P=.venv/bin/python; e=reacher_easy; L=runs/logs/$e; S=runs/$e/shared/0; mkdir -p $L
changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
echo "start $(date -u)"
$P scripts/01_collect.py --env $e --num-workers 30 > $L/01_collect.log 2>&1 || { echo FAILED 01; exit 1; }
$P scripts/01_collect.py --env $e --num-workers 30 --normal-world > $L/01_collect_normal.log 2>&1 || { echo FAILED 01n; exit 1; }
for c in $changes; do $P scripts/01_collect.py --env $e --num-workers 20 --heldout-change $c > $L/01_collect_heldout_$c.log 2>&1; done
$P scripts/02_train_vae.py --env $e > $L/02_train_vae.log 2>&1 || { echo FAILED 02; exit 1; }
$P scripts/03_encode.py --env $e > $L/03_encode.log 2>&1; $P scripts/03_encode.py --env $e --normal-world > $L/03_encode_normal.log 2>&1
for c in $changes; do $P scripts/03_encode.py --env $e --heldout-change $c > $L/03_encode_heldout_$c.log 2>&1; done
echo "data done $(date -u)"
for a in world_models world_theory_model world_theory_model_aux; do
  ( for k in 1 2 3; do $P scripts/04_train_memory.py --env $e --algo $a > $L/04_train_memory_$a.log 2>&1; tail -1 $L/04_train_memory_$a.log | grep -q DONE && break; sleep 300; done; echo "$a memory $(tail -1 $L/04_train_memory_$a.log | cut -c1-60) $(date -u)" ) &
  sleep 90
done
wait
echo "redo finished $(date -u)"
