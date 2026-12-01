#!/bin/bash
# Runs ON FAISTOS: packs what the CHTC jobs need into ~/chtc_inputs/ (then rsync that folder to chtc:~/wtm/inputs/).
#   code.tar.gz           the code (no runs, no venv)
#   shared_<env>.tar.gz   runs/<env>/shared/0: vae.pt, series.npz (the error unit), series_normal*.npz, the held-out and
#                         matched series of every changed world (about 160 MB per task)
#   run_<env>_<name>.tar.gz   a pre-change run folder: memory.pt, policy.pt and the configs used (one per name given)
# Usage: bash stage_inputs.sh <env> [run names...]
set -e
cd ~/world_theory_models
ENV=$1; shift
OUT=~/chtc_inputs; mkdir -p $OUT
tar czf $OUT/code.tar.gz --exclude __pycache__ algorithms configs envs scripts tests
S=runs/$ENV/shared/0
tar czf $OUT/shared_$ENV.tar.gz $S/vae.pt $S/series.npz $S/series_normal*.npz $S/series_heldout_*.npz $S/series_matched_*.npz
for name in "$@"; do
  tar czf $OUT/run_${ENV}_$name.tar.gz runs/$ENV/$name/0/memory.pt runs/$ENV/$name/0/policy.pt runs/$ENV/$name/0/*config_used.yaml
done
ls -la $OUT
