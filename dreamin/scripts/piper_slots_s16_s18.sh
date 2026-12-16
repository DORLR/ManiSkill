#!/bin/bash
# HANDOFF 16-L + 18 slot plan (Qingxin 2026-12-15 19:00), 32-thread cap = three 10-worker slots:
#   now:   Section 15 Cont s0 dev sweep / selection / final eval (10 workers), s16 Cont seeds 0 and 1 (10 each)
#   then:  slot 3 -> Section 18 Cont seed 0, started when the s15 evaluation is done AND runs_piper_s18/READY exists
#          (created after the Section 18 review / tests / offline check / smoke); its command is in
#          scripts/s18_train_eval.sh (read at launch time)
#   later: s16 seed 2 when the first of s16 s0 / s16 s1 / s18 s0 finishes training
#   end:   s16 dev sweep / selection / final eval once seeds 0, 1, 2 are trained (workers = 10 while s18 still runs)
set -u
R=/mnt/storage3/qingxin/dreamin_piper; D=$R/dreamin
source "$D/scripts/piper_s16_lib.sh"
( s15_eval; echo "s15 eval exit $? $(date +%T)" >> "$LOGS/pipeline.log" ) & P15=$!
( train 0 10 ) & P0=$!
sleep 60
( train 1 10 ) & P1=$!
wait $P15
until [[ -e $R/runs_piper_s18/READY ]]; do sleep 30; done
( bash "$D/scripts/s18_train_eval.sh" train; echo "s18 train exit $? $(date +%T)" >> "$LOGS/pipeline.log" ) & P18=$!
wait -n $P0 $P1 $P18
( train 2 10 ) & P2=$!
FAIL=0
for p in $P0 $P1 $P2; do wait "$p" || FAIL=1; done
[[ $FAIL -eq 0 ]] || { echo "[PIPE16] a s16 training run failed" >> "$LOGS/pipeline.log"; }
[[ $FAIL -eq 0 ]] && s16_eval
wait $P18
bash "$D/scripts/s18_train_eval.sh" eval
echo "[SLOTS] done $(date +%F_%T)" >> "$LOGS/pipeline.log"
