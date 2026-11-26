#!/bin/bash
# The paper's setting: one-motor changes on cheetah (Disable0, Weak3, Swap03, Flip0) and LowFriction, with the fixed code,
# World Models and the main WTM (re-link first too for Swap03). Then the fair test. Log runs/logs/mild_cheetah.log,
# end "ALL DONE (mild_cheetah)".
cd ~/world_theory_models
export RENDER_DEVICES=0,2,3
P=.venv/bin/python; E=cheetah_run; L=runs/logs/$E
A=.claude/archive/cheetah_mild_before_fixes_2026-11-26
# Archive the old mild-world results (made with the old code) before they are replaced.
if [ ! -d $A ]; then
  for r in world_models world_theory_model; do
    for c in Disable0 Weak3 Swap03 Swap03_relink_first Flip0 LowFriction; do
      [ -d runs/$E/$r/0/phase2/$c ] && { mkdir -p $A/$r; mv runs/$E/$r/0/phase2/$c $A/$r/; }
    done
  done
  echo "archived old mild results to $A"
fi
run() { # $1 algo $2 change $3 extra
  n=$L/07_$1_$2$(echo "$3" | tr -d ' -').log
  for k in 1 2; do
    $P scripts/07_adapt.py --env $E --algo $1 --change $2 $3 > $n 2>&1
    tail -1 $n | grep -q "DONE" && { echo "$1 $2 $3 adapted $(date -u)"; return; }
    echo "$1 $2 $3 try $k FAILED $(date -u)"; tail -n 3 $n; sleep 60
  done
}
for c in Swap03 Weak3 Disable0 Flip0 LowFriction; do
  for a in world_models world_theory_model; do
    while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 20; done; run $a $c "" & sleep 20
  done
  if [ $c = Swap03 ]; then while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 20; done; run world_theory_model $c "--relink-first" & sleep 20; fi
done
wait
for c in Swap03 Weak3 Disable0 Flip0 LowFriction; do
  $P scripts/11_matched_heldout.py --env $E --change $c --workers 10 > $L/11_$c.log 2>&1 && echo "$c matched done $(date -u)" || echo "FAILED 11 $c"
done
echo "ALL DONE (mild_cheetah) $(date -u)"
