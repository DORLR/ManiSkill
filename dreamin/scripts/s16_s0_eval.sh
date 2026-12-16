#!/bin/bash
# HANDOFF 19: Section 16 seed 1 was stopped and seed 2 cancelled (user's decision), so the slot coordinator skips the
# Section 16 evaluation. This runs it for seed 0 alone, same protocol (odd rounds 3..23 + straight_push, v2_select_dev,
# locked suites), after seed 0's training has finished.
set -u
R=/mnt/storage3/qingxin/dreamin_piper
source "$R/dreamin/scripts/piper_s16_lib.sh"
until grep -q $'train_cont_mse_s0\tOK' "$STATUS"; do
    grep -q $'train_cont_mse_s0\tFAIL' "$STATUS" && { echo "s16 s0 training failed" >> "$LOGS/pipeline.log"; exit 1; }
    sleep 60
done
C=(--ctrl "straight_push@fixed=straight_push")
for r in 3 5 7 9 11 13 15 17 19 21 23; do C+=(--ctrl "cont_mse_s0@r$(printf %02d $r)=$RUNS/cont_mse_s0/ckpt_r$r.pt"); done
step "$STATUS" dev_sweep_s0 "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --suites dev dev_inj --seed $SEED_EVAL --workers 10 --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
step "$STATUS" dev_select "$RES/selected_dev.json" "$LOGS/dev_select.log" "$PY" scripts/v2_select_dev.py \
    --dev-json "$RES/dev_sweep.json" --out "$RES/selected_dev.json" || exit 1
mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
step "$STATUS" final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers 10 \
    --out "$RES/final_eval.json" "${F[@]}"
echo "[S16 s0] eval done $(date +%F_%T)" >> "$LOGS/pipeline.log"
