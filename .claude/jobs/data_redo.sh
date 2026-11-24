#!/bin/bash
# Redo the VAE and encoding of one environment ($1) whose data stage failed, then mark it done for the memory chain.
cd ~/world_theory_models
P=.venv/bin/python; e=$1; L=runs/logs/$e; S=runs/$e/shared/0
changes=$($P -c "import yaml;print(' '.join(yaml.safe_load(open('configs/$e/experiment.yaml'))['phase2']['changes']))")
[ -f $S/vae_reconstructions.png ] || $P scripts/02_train_vae.py --env $e > $L/02_train_vae.log 2>&1 || { echo "FAILED 02 $e (redo)" >> runs/logs/data_chain.log; exit 1; }
$P scripts/03_encode.py --env $e > $L/03_encode.log 2>&1 || { echo "FAILED 03 $e (redo)" >> runs/logs/data_chain.log; exit 1; }
$P scripts/03_encode.py --env $e --normal-world > $L/03_encode_normal.log 2>&1
for c in $changes; do $P scripts/03_encode.py --env $e --heldout-change $c > $L/03_encode_heldout_$c.log 2>&1; done
echo "$e data done (redo) $(date -u)" >> runs/logs/data_chain.log
